from types import SimpleNamespace

import pytest
import torch
from drafter_moe import MoeShape, MoeWeights, draft_moe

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
