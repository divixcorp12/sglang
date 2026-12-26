"""One draft stage's attention of the DeepSeek V4 DSPARK drafter in differentiable fp32; weights are [in, out]."""

from typing import NamedTuple

import torch
from torch.nn.functional import rms_norm


class AttentionWeights(NamedTuple):
    wkv: torch.Tensor
    wq_a: torch.Tensor
    wq_b: torch.Tensor
    wo_a: tuple[torch.Tensor, ...]
    wo_b: torch.Tensor
    q_norm: torch.Tensor
    kv_norm: torch.Tensor
    attn_sink: torch.Tensor


class AttentionShape(NamedTuple):
    num_heads: int
    head_dim: int
    rope_head_dim: int
    eps: float
    q_head_norm: bool


def rotate_rope_tail(
    *,
    x: torch.Tensor,
    positions: torch.Tensor,
    freqs_cis: torch.Tensor,
    rope_head_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """RoPE on the last ``rope_head_dim`` dims of ``x`` [b, N, ..., d] at ``positions`` [b, N], out of place."""
    freqs = freqs_cis[positions]
    if inverse:
        freqs = freqs.conj()
    freqs = freqs.view(*positions.shape, *([1] * (x.ndim - 3)), freqs.shape[-1])
    head, tail = x.split([x.shape[-1] - rope_head_dim, rope_head_dim], dim=-1)
    pairs = torch.view_as_complex(tail.contiguous().unflatten(-1, (-1, 2)))
    rotated = torch.view_as_real(pairs * freqs).flatten(-2)
    return torch.cat([head, rotated], dim=-1)


def draft_keys(
    *,
    rows: torch.Tensor,
    positions: torch.Tensor,
    weights: AttentionWeights,
    shape: AttentionShape,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Key rows, which are also the value rows: [b, N, h] -> [b, N, head_dim]."""
    kv = rms_norm(rows @ weights.wkv, (shape.head_dim,), weights.kv_norm, shape.eps)
    return rotate_rope_tail(
        x=kv,
        positions=positions,
        freqs_cis=freqs_cis,
        rope_head_dim=shape.rope_head_dim,
    )


def draft_queries(
    *,
    x: torch.Tensor,
    positions: torch.Tensor,
    weights: AttentionWeights,
    shape: AttentionShape,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Block queries: [b, B, h] -> [b, B, num_heads, head_dim]."""
    latent = x @ weights.wq_a
    latent = rms_norm(latent, (latent.shape[-1],), weights.q_norm, shape.eps)
    q = (latent @ weights.wq_b).unflatten(-1, (shape.num_heads, shape.head_dim))
    if shape.q_head_norm:
        q = rms_norm(q, (shape.head_dim,), None, shape.eps)
    return rotate_rope_tail(
        x=q,
        positions=positions,
        freqs_cis=freqs_cis,
        rope_head_dim=shape.rope_head_dim,
    )


def draft_attention(
    *,
    x: torch.Tensor,
    positions: torch.Tensor,
    context: torch.Tensor,
    context_positions: torch.Tensor,
    context_valid: torch.Tensor,
    weights: AttentionWeights,
    shape: AttentionShape,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Every block query [b, B, h] attends to the valid context rows and all block rows; returns [b, B, h]."""
    # Padding rows may hold any position, so keep them inside the RoPE table.
    rows_positions = torch.cat(
        [context_positions.masked_fill(~context_valid, 0), positions], dim=1
    )
    kv = draft_keys(
        rows=torch.cat([context, x], dim=1),
        positions=rows_positions,
        weights=weights,
        shape=shape,
        freqs_cis=freqs_cis,
    )
    q = draft_queries(
        x=x,
        positions=positions,
        weights=weights,
        shape=shape,
        freqs_cis=freqs_cis,
    )
    valid = torch.cat(
        [context_valid, context_valid.new_ones(positions.shape)], dim=1
    )  # [b, W + B]
    scores = torch.einsum("bqhd,bkd->bqhk", q, kv) * shape.head_dim**-0.5
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    # The sink joins the softmax denominator and has no value row.
    sink = weights.attn_sink.view(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    o = torch.einsum("bqhk,bkd->bqhd", probs, kv)
    o = rotate_rope_tail(
        x=o,
        positions=positions,
        freqs_cis=freqs_cis,
        rope_head_dim=shape.rope_head_dim,
        inverse=True,
    )
    groups = o.flatten(2).chunk(len(weights.wo_a), dim=-1)
    low_rank = torch.cat(
        [group @ wo_a for group, wo_a in zip(groups, weights.wo_a)], dim=-1
    )
    return low_rank @ weights.wo_b
