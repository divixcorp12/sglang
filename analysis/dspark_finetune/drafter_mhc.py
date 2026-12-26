"""The draft stages' V4.1 hyper-connection, whose ``pre`` mix lags one sublayer, in fp32."""

from typing import Callable, NamedTuple, Optional

import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.mhc import _hc_split_sinkhorn_torch


class HcWeights(NamedTuple):
    """One sublayer's mix weight, its scales and bases, and its input norm weight."""

    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    norm: torch.Tensor


class HcShape(NamedTuple):
    mult: int
    sinkhorn_iters: int
    hc_eps: float
    rms_eps: float


def combine_streams(
    *, streams: torch.Tensor, pre: Optional[torch.Tensor]
) -> torch.Tensor:
    """``sum_k pre[k] * streams[k]``; stream 0 when no sublayer has produced a ``pre``."""
    if pre is None:
        return streams[..., 0, :]
    return (pre.unsqueeze(-1) * streams).sum(dim=-2)


def hc_coefficients(
    *, streams: torch.Tensor, weights: HcWeights, shape: HcShape
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pre, post, comb)`` from the RMS-scaled mix of the flattened streams."""
    flat = streams.flatten(-2)
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + shape.rms_eps)
    return _hc_split_sinkhorn_torch(
        mixes=F.linear(flat, weights.fn) * rsqrt,
        hc_scale=weights.scale,
        hc_base=weights.base,
        hc_mult=shape.mult,
        sinkhorn_iters=shape.sinkhorn_iters,
        eps=shape.hc_eps,
    )


def rebuild_streams(
    *,
    streams: torch.Tensor,
    output: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """``R'[k] = post[k] * output + sum_j comb[j, k] * R[j]``."""
    carried = (comb.unsqueeze(-1) * streams.unsqueeze(-2)).sum(dim=-3)
    return post.unsqueeze(-1) * output.unsqueeze(-2) + carried


def lagged_sublayer(
    *,
    streams: torch.Tensor,
    pre: Optional[torch.Tensor],
    weights: HcWeights,
    shape: HcShape,
    sublayer: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs ``sublayer`` on the previous ``pre``'s mix; returns the new streams and ``pre``."""
    mixed = combine_streams(streams=streams, pre=pre)
    rsqrt = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + shape.rms_eps)
    output = sublayer(mixed * rsqrt * weights.norm)
    next_pre, post, comb = hc_coefficients(
        streams=streams, weights=weights, shape=shape
    )
    streams = rebuild_streams(streams=streams, output=output, post=post, comb=comb)
    return streams, next_pre
