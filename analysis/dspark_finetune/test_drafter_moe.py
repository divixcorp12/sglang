from types import SimpleNamespace

import pytest
import torch
from drafter_moe import MoeShape, MoeWeights, draft_moe
from expert_provider import CachedExperts

from sglang.srt.layers.quantization.exl3.ops import exl3_moe_loop
from sglang.srt.multimodal.dsv41 import vl_routing

HIDDEN, INTER, EXPERTS, TOP_K = 8, 12, 6, 3
BATCH, BLOCK = 2, 3
LIMIT = 0.3


def _rand(*shape, seed, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator) * scale


def _weights():
    return MoeWeights(
        gate=_rand(EXPERTS, HIDDEN, seed=1),
        correction_bias=_rand(EXPERTS, seed=2),
        shared_gate=_rand(HIDDEN, INTER, seed=3),
        shared_down=_rand(INTER, HIDDEN, seed=4),
        shared_up=_rand(HIDDEN, INTER, seed=5),
    )


class _Experts:
    def __init__(self, *, stage, requires_grad=False):
        self.stage = stage
        self.requested = []
        self.matrices = [
            tuple(
                _rand(*shape, seed=10 + 3 * expert + part).half().requires_grad_(requires_grad)
                for part, shape in enumerate(
                    ((HIDDEN, INTER), (INTER, HIDDEN), (HIDDEN, INTER))
                )
            )
            for expert in range(EXPERTS)
        ]

    def get(self, *, stage, expert):
        assert stage == self.stage
        self.requested.append(expert)
        return self.matrices[expert]


def _serving_topk(*, x, weights, shape, monkeypatch):
    monkeypatch.setattr(vl_routing, "is_cuda", lambda: False)
    monkeypatch.setattr(
        vl_routing,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_megamoe=lambda: False),
    )
    monkeypatch.setattr(
        vl_routing,
        "_finish_vision_topk",
        lambda moe, logits, w, i, *args, **kwargs: (w, i),
    )
    config = SimpleNamespace(
        top_k=shape.top_k,
        num_fused_shared_experts=0,
        renormalize=shape.renormalize,
        routed_scaling_factor=shape.routed_scale,
        apply_routed_scaling_factor_on_output=True,
    )
    moe = SimpleNamespace(
        topk=SimpleNamespace(topk_config=config),
        gate=SimpleNamespace(e_score_correction_bias=weights.correction_bias),
    )
    out = vl_routing.vision_topk(moe, x @ weights.gate.t(), None)
    return out.topk_weights, out.topk_ids


def _dense_linear(x, matrix, dtype):
    return x.to(dtype) @ matrix.to(dtype)


def _swiglu(*, x, gate, down, up, limit):
    g = x @ gate.float()
    u = x @ up.float()
    if limit is not None:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return (torch.nn.functional.silu(g) * u) @ down.float()


@pytest.mark.parametrize(
    "shape",
    [
        MoeShape(top_k=TOP_K, renormalize=True, routed_scale=2.5, swiglu_limit=LIMIT),
        MoeShape(top_k=TOP_K, renormalize=False, routed_scale=1.0, swiglu_limit=None),
        MoeShape(top_k=1, renormalize=True, routed_scale=0.5, swiglu_limit=LIMIT),
    ],
)
def test_matches_serving_router_expert_loop_and_shared_expert(monkeypatch, shape):
    x = _rand(BATCH, BLOCK, HIDDEN, seed=0, scale=3.0)
    weights, experts = _weights(), _Experts(stage=1)
    flat = x.reshape(-1, HIDDEN)
    topk_weights, topk_ids = _serving_topk(
        x=flat, weights=weights, shape=shape, monkeypatch=monkeypatch
    )
    if shape.swiglu_limit is not None:
        first = experts.matrices[int(topk_ids[0, 0])]
        assert (flat @ first[2].float()).abs().max() > LIMIT
    routed = exl3_moe_loop(
        flat,
        topk_weights,
        topk_ids,
        [(gate, up) for gate, _, up in experts.matrices],
        [down for _, down, _ in experts.matrices],
        shape.swiglu_limit,
        linear=_dense_linear,
    )
    shared = _swiglu(
        x=flat,
        gate=weights.shared_gate,
        down=weights.shared_down,
        up=weights.shared_up,
        limit=shape.swiglu_limit,
    )

    out = draft_moe(x=x, stage=1, weights=weights, shape=shape, experts=experts)

    torch.testing.assert_close(out, (routed + shared).reshape(x.shape))
    assert sorted(experts.requested) == sorted(set(topk_ids.flatten().tolist()))


class _Cache:
    """What CachedExperts reads of an open dense cache."""

    def __init__(self):
        self.model = SimpleNamespace(moe_intermediate_size=INTER, hidden_size=HIDDEN)
        self.matrices = _Experts(stage=0).matrices

    def tensor(self, name):
        parts = name.split(".")
        return self.matrices[int(parts[4])][("gate_proj", "down_proj", "up_proj").index(parts[5])]


def _one_expert_provider(cache):
    budget = sum(matrix.nbytes for matrix in cache.matrices[0])
    return CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=budget)


def _moe_keeping_matrices(*, x, weights, shape, matrices):
    rows = x.reshape(-1, HIDDEN)
    scores = torch.nn.functional.softplus(rows @ weights.gate.t()).sqrt()
    ids = (scores + weights.correction_bias).topk(shape.top_k, dim=-1).indices
    picked = scores.gather(-1, ids)
    picked = picked / (picked.sum(-1, keepdim=True) + 1e-20) * shape.routed_scale
    routed = torch.zeros_like(rows)
    for expert in torch.unique(ids).tolist():
        gate, down, up = matrices[expert]
        token, slot = torch.where(ids == expert)
        out = _swiglu(x=rows[token], gate=gate, down=down, up=up, limit=shape.swiglu_limit)
        routed = routed.index_add(0, token, out * picked[token, slot].unsqueeze(-1))
    shared = _swiglu(
        x=rows,
        gate=weights.shared_gate,
        down=weights.shared_down,
        up=weights.shared_up,
        limit=shape.swiglu_limit,
    )
    return (routed + shared).reshape(x.shape), len(torch.unique(ids))


def _trainable(x, weights):
    return x.clone().requires_grad_(True), MoeWeights(*(w.clone().requires_grad_(True) for w in weights))


def test_recomputed_experts_give_the_values_and_gradients_of_kept_matrices():
    shape = MoeShape(top_k=TOP_K, renormalize=True, routed_scale=2.5, swiglu_limit=LIMIT)
    cache = _Cache()
    provider = _one_expert_provider(cache)
    x = _rand(BATCH, BLOCK, HIDDEN, seed=0, scale=3.0)
    target = _rand(BATCH, BLOCK, HIDDEN, seed=20)
    stored = [matrix.clone() for triple in cache.matrices for matrix in triple]

    kept_x, kept_weights = _trainable(x, _weights())
    kept, used = _moe_keeping_matrices(x=kept_x, weights=kept_weights, shape=shape, matrices=cache.matrices)
    (kept * target).sum().backward()

    got_x, got_weights = _trainable(x, _weights())
    got = draft_moe(x=got_x, stage=0, weights=got_weights, shape=shape, experts=provider)
    assert used > 1
    assert (provider.hits, provider.misses) == (0, used)

    (got * target).sum().backward()

    assert provider.hits + provider.misses == 2 * used
    assert provider.misses > used
    torch.testing.assert_close(got, kept)
    torch.testing.assert_close(got_x.grad, kept_x.grad)
    for name in ("gate", "shared_gate", "shared_down", "shared_up"):
        torch.testing.assert_close(getattr(got_weights, name).grad, getattr(kept_weights, name).grad, msg=name)
    after = [matrix for triple in cache.matrices for matrix in triple]
    assert all(torch.equal(a, b) for a, b in zip(after, stored))
    assert all(not matrix.requires_grad and matrix.grad is None for matrix in after)


def test_without_gradients_each_expert_is_fetched_once_per_call():
    shape = MoeShape(top_k=TOP_K, renormalize=True, routed_scale=1.0, swiglu_limit=LIMIT)
    experts = _Experts(stage=0)
    x, weights = _trainable(_rand(BATCH, BLOCK, HIDDEN, seed=0), _weights())

    with torch.no_grad():
        draft_moe(x=x, stage=0, weights=weights, shape=shape, experts=experts)

    assert len(experts.requested) > 1
    assert len(experts.requested) == len(set(experts.requested))



def test_gradients_reach_router_and_shared_weights_only():
    x = _rand(1, 2, HIDDEN, seed=0)
    weights = MoeWeights(*(w.clone().requires_grad_(True) for w in _weights()))
    experts = _Experts(stage=0, requires_grad=True)
    shape = MoeShape(
        top_k=TOP_K, renormalize=True, routed_scale=1.0, swiglu_limit=LIMIT
    )

    draft_moe(
        x=x, stage=0, weights=weights, shape=shape, experts=experts
    ).square().sum().backward()

    for name in ("gate", "shared_gate", "shared_down", "shared_up"):
        assert getattr(weights, name).grad.abs().sum() > 0, name
    assert weights.correction_bias.grad is None
    assert experts.requested
    assert all(m.grad is None for triple in experts.matrices for m in triple)
