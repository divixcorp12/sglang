import math
from types import SimpleNamespace

import pytest
import torch
from drafter_attention import (
    AttentionShape,
    AttentionWeights,
    draft_attention,
    draft_keys,
    draft_queries,
    fp8_key_store,
    rotate_rope_tail,
)

from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention, apply_rotary_emb

HIDDEN = 12
HEADS = 4
HEAD_DIM = 8
ROPE_DIM = 4
Q_RANK = 10
GROUPS = 2
O_RANK = 6
EPS = 1e-6
BATCH, BLOCK, WINDOW = 2, 3, 5
# The served store keeps the values outside RoPE in tiles of 64.
TILE = 64


def _freqs_cis():
    return precompute_freqs_cis(
        dim=ROPE_DIM,
        seqlen=64,
        original_seq_len=0,
        base=10000.0,
        factor=1.0,
        beta_fast=32,
        beta_slow=1,
    )


def _shape(*, q_head_norm=False):
    return AttentionShape(
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_DIM,
        eps=EPS,
        q_head_norm=q_head_norm,
    )


def _weights():
    gen = torch.Generator().manual_seed(0)

    def rand(*size):
        return torch.randn(size, generator=gen) * 0.4

    return AttentionWeights(
        wkv=rand(HIDDEN, HEAD_DIM),
        wq_a=rand(HIDDEN, Q_RANK),
        wq_b=rand(Q_RANK, HEADS * HEAD_DIM),
        wo_a=tuple(rand(HEADS * HEAD_DIM // GROUPS, O_RANK) for _ in range(GROUPS)),
        wo_b=rand(GROUPS * O_RANK, HIDDEN),
        q_norm=1.0 + rand(Q_RANK),
        kv_norm=1.0 + rand(HEAD_DIM),
        attn_sink=rand(HEADS),
    )


def _inputs():
    gen = torch.Generator().manual_seed(1)
    anchors = torch.tensor([[7], [20]])
    valid = torch.ones(BATCH, WINDOW, dtype=torch.bool)
    # The second request has a short history: its first two rows are padding.
    valid[1, :2] = False
    return dict(
        x=torch.randn(BATCH, BLOCK, HIDDEN, generator=gen),
        positions=anchors + torch.arange(BLOCK),
        context=torch.randn(BATCH, WINDOW, HIDDEN, generator=gen),
        context_positions=anchors + torch.arange(-WINDOW, 0),
        context_valid=valid,
    )


def _attend(*, inputs, weights, shape=None):
    return draft_attention(
        **inputs,
        weights=weights,
        shape=shape or _shape(),
        freqs_cis=_freqs_cis(),
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_rope_matches_the_serving_in_place_rope(inverse):
    freqs_cis = _freqs_cis()
    x = torch.randn(1, 5, HEADS, HEAD_DIM)
    positions = torch.tensor([[0, 3, 9, 30, 63]])
    before = x.clone()
    expected = x[0].clone()
    apply_rotary_emb(
        expected[..., -ROPE_DIM:], freqs_cis[positions[0]], inverse=inverse
    )

    actual = rotate_rope_tail(
        x=x,
        positions=positions,
        freqs_cis=freqs_cis,
        rope_head_dim=ROPE_DIM,
        inverse=inverse,
    )

    torch.testing.assert_close(actual[0], expected)
    assert torch.equal(x, before)


@pytest.mark.parametrize("q_head_norm", [False, True])
def test_queries_match_the_serving_non_fast_path(q_head_norm):
    weights = _weights()
    freqs_cis = _freqs_cis()
    q_norm = RMSNorm(Q_RANK, eps=EPS)
    q_norm.weight.data = weights.q_norm.clone()
    serving = SimpleNamespace(
        wq_a=lambda x: (x @ weights.wq_a, None),
        q_norm=q_norm,
        wq_b=lambda x: (x @ weights.wq_b, None),
        n_local_heads=HEADS,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_DIM,
        q_head_norm=q_head_norm,
        eps=EPS,
        freqs_cis=freqs_cis,
        _use_fast_kernel=False,
    )
    x = torch.randn(1, BLOCK, HIDDEN)
    positions = torch.tensor([[11, 12, 13]])

    expected = DSparkAttention._compute_q(serving, x[0], positions[0])
    actual = draft_queries(
        x=x,
        positions=positions,
        weights=weights,
        shape=_shape(q_head_norm=q_head_norm),
        freqs_cis=freqs_cis,
    )

    torch.testing.assert_close(actual[0], expected)


def test_attention_matches_a_per_query_loop_with_the_sink():
    weights = _weights()
    inputs = _inputs()
    freqs_cis = _freqs_cis()

    def rms(*, v, weight):
        return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + EPS) * weight

    def rope(*, v, position, inverse=False):
        # v: [heads or 1, HEAD_DIM]
        out = v.clone().unsqueeze(0)
        apply_rotary_emb(
            out[..., -ROPE_DIM:], freqs_cis[position].view(1, -1), inverse=inverse
        )
        return out[0]

    expected = torch.empty(BATCH, BLOCK, HIDDEN)
    for b in range(BATCH):
        rows = [
            (inputs["context"][b, w], inputs["context_positions"][b, w])
            for w in range(WINDOW)
            if inputs["context_valid"][b, w]
        ] + [(inputs["x"][b, i], inputs["positions"][b, i]) for i in range(BLOCK)]
        keys = [
            rope(
                v=rms(v=row @ weights.wkv, weight=weights.kv_norm)[None],
                position=position,
            )[0]
            for row, position in rows
        ]
        for i in range(BLOCK):
            position = inputs["positions"][b, i]
            latent = rms(v=inputs["x"][b, i] @ weights.wq_a, weight=weights.q_norm)
            q = rope(
                v=(latent @ weights.wq_b).view(HEADS, HEAD_DIM), position=position
            )
            o = torch.empty(HEADS, HEAD_DIM)
            for h in range(HEADS):
                exps = [torch.exp(q[h] @ k / math.sqrt(HEAD_DIM)) for k in keys]
                denominator = sum(exps) + torch.exp(weights.attn_sink[h])
                o[h] = sum(e * k for e, k in zip(exps, keys)) / denominator
            o = rope(v=o, position=position, inverse=True).flatten()
            low_rank = torch.cat(
                [
                    group @ wo_a
                    for group, wo_a in zip(o.chunk(GROUPS), weights.wo_a)
                ]
            )
            expected[b, i] = low_rank @ weights.wo_b

    torch.testing.assert_close(
        _attend(inputs=inputs, weights=weights), expected, rtol=1e-5, atol=1e-5
    )


def test_attended_set_is_the_valid_context_and_the_whole_block():
    weights = _weights()
    inputs = _inputs()
    base = _attend(inputs=inputs, weights=weights)

    def changed(*, name, index):
        tensor = inputs[name].clone()
        tensor[index] += 3.0
        return _attend(inputs={**inputs, name: tensor}, weights=weights)

    assert torch.equal(changed(name="context", index=(1, 0)), base)
    assert not torch.allclose(changed(name="context", index=(1, 2))[1], base[1])
    later = changed(name="x", index=(0, BLOCK - 1))
    assert not torch.allclose(later[0, 0], base[0, 0])


def test_padding_positions_outside_the_rope_table_are_ignored():
    weights = _weights()
    inputs = _inputs()
    base = _attend(inputs=inputs, weights=weights)
    positions = inputs["context_positions"].clone()
    positions[1, :2] = 10_000

    actual = _attend(
        inputs={**inputs, "context_positions": positions}, weights=weights
    )

    assert torch.equal(actual, base)


def test_every_weight_gets_a_gradient():
    weights = _weights()
    leaves = [*weights.wo_a, *(t for t in weights if isinstance(t, torch.Tensor))]
    for leaf in leaves:
        leaf.requires_grad_(True)

    _attend(inputs=_inputs(), weights=weights).square().sum().backward()

    for leaf in leaves:
        assert leaf.grad is not None
        assert torch.isfinite(leaf.grad).all()
        assert leaf.grad.abs().sum() > 0


def _key_row(*tiles, tail=(0.0,) * ROPE_DIM):
    """One key row [1, 1, 64 * len(tiles) + ROPE_DIM]: each tile's leading values, the rest of it zero."""
    row = torch.zeros(TILE * len(tiles) + ROPE_DIM)
    for i, values in enumerate(tiles):
        row[TILE * i : TILE * i + len(values)] = torch.tensor(values)
    row[TILE * len(tiles) :] = torch.tensor(tail)
    return row.view(1, 1, -1)


def test_the_store_rounds_a_tile_onto_the_e4m3_grid():
    # The peak of 448 gives the scale 1. -100 is a tie between -96 and -104, which goes to the even code.
    keys = _key_row([448.0, 3.3, 0.3, -100.0])

    stored = fp8_key_store(keys=keys, rope_head_dim=ROPE_DIM)

    assert stored.shape == keys.shape
    assert stored[0, 0, :4].tolist() == [448.0, 3.25, 0.3125, -96.0]
    assert stored[0, 0, 4:].abs().sum() == 0


def test_the_scale_is_a_power_of_two_that_holds_the_peak():
    # 500 / 448 rounds up to the scale 2, so the peak is stored as 256 * 2 and is not cut at 448.
    stored = fp8_key_store(keys=_key_row([500.0, 3.3, -0.07]), rope_head_dim=ROPE_DIM)

    assert stored[0, 0, :3].tolist() == [512.0, 3.25, -0.0703125]


def test_each_tile_has_its_own_scale():
    # Next to 448 the small value is below half of the smallest code; alone in a tile it keeps three bits.
    stored = fp8_key_store(
        keys=_key_row([448.0, 0.0005], [0.0005], []), rope_head_dim=ROPE_DIM
    )

    assert stored[0, 0, 1].item() == 0.0
    assert stored[0, 0, TILE].item() == 2.0**-11
    assert stored[0, 0, 2 * TILE :].abs().sum() == 0
    assert torch.isfinite(stored).all()


def test_the_rope_tail_is_rounded_to_bf16_and_not_scaled():
    tail = [1000.0, 3.3, 1 + 2.0**-10, -(1 + 2.0**-7)]

    stored = fp8_key_store(keys=_key_row([448.0], tail=tail), rope_head_dim=ROPE_DIM)

    assert stored[0, 0, TILE:].tolist() == [1000.0, 3.296875, 1.0, -(1 + 2.0**-7)]


def test_keys_go_through_the_store_only_when_asked():
    head_dim = TILE + ROPE_DIM
    gen = torch.Generator().manual_seed(2)
    weights = _weights()._replace(
        wkv=torch.randn(HIDDEN, head_dim, generator=gen) * 0.4,
        kv_norm=1.0 + torch.randn(head_dim, generator=gen) * 0.4,
    )
    inputs = _inputs()
    exact_shape = _shape()._replace(head_dim=head_dim)

    def keys(shape):
        return draft_keys(
            rows=inputs["x"],
            positions=inputs["positions"],
            weights=weights,
            shape=shape,
            freqs_cis=_freqs_cis(),
        )

    exact = keys(exact_shape)
    stored = keys(exact_shape._replace(fp8_key_store=True))

    assert not exact_shape.fp8_key_store
    assert not torch.equal(stored, exact)
    # The store reads the rows after RoPE, as the serving kernel does.
    assert torch.equal(stored, fp8_key_store(keys=exact, rope_head_dim=ROPE_DIM))

