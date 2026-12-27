"""One draft stage's MoE in fp32, as serving computes it: routed experts plus the shared expert.

The gate weight is [experts, hidden]; every expert and shared matrix is [in, out].
"""

from functools import partial
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON


class MoeWeights(NamedTuple):
    gate: torch.Tensor
    correction_bias: torch.Tensor
    shared_gate: torch.Tensor
    shared_down: torch.Tensor
    shared_up: torch.Tensor


class MoeShape(NamedTuple):
    top_k: int
    renormalize: bool
    routed_scale: float
    swiglu_limit: Optional[float]


def draft_moe(
    *,
    x: torch.Tensor,
    stage: int,
    weights: MoeWeights,
    shape: MoeShape,
    experts,
) -> torch.Tensor:
    """x [b, B, h] -> [b, B, h]; `experts.get(stage=, expert=)` returns (gate, down, up).

    With gradients enabled, backward fetches each expert again and recomputes it, so the graph holds no expert.
    """
    rows = x.reshape(-1, x.shape[-1])
    route_weights, route_ids = _route(rows=rows, weights=weights, shape=shape)
    routed = torch.zeros_like(rows)
    for expert in torch.unique(route_ids).tolist():
        token, slot = torch.where(route_ids == expert)
        contribution = partial(_expert, experts=experts, stage=stage, expert=expert, limit=shape.swiglu_limit)
        inputs = {"x": rows[token], "scale": route_weights[token, slot].unsqueeze(-1)}
        if torch.is_grad_enabled():
            out = checkpoint(contribution, use_reentrant=False, **inputs)
        else:
            out = contribution(**inputs)
        routed.index_add_(0, token, out)
    shared = _swiglu(
        x=rows,
        gate=weights.shared_gate,
        down=weights.shared_down,
        up=weights.shared_up,
        limit=shape.swiglu_limit,
        scale=None,
    )
    return (routed + shared).reshape(x.shape)


def _expert(
    *,
    x: torch.Tensor,
    scale: torch.Tensor,
    experts,
    stage: int,
    expert: int,
    limit: Optional[float],
) -> torch.Tensor:
    gate, down, up = experts.get(stage=stage, expert=expert)
    # Routed experts are frozen, whatever the provider hands out.
    return _swiglu(x=x, gate=gate.detach(), down=down.detach(), up=up.detach(), limit=limit, scale=scale)



def _route(
    *, rows: torch.Tensor, weights: MoeWeights, shape: MoeShape
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = F.softplus(F.linear(rows, weights.gate.float())).sqrt()
    # The bias only picks the experts; the route weights are the unbiased scores.
    ids = (scores + weights.correction_bias.float()).topk(shape.top_k, dim=-1).indices
    picked = scores.gather(-1, ids)
    if shape.renormalize and shape.top_k > 1:
        picked = picked / (picked.sum(-1, keepdim=True) + _RENORMALIZE_SUM_EPSILON)
    return picked * shape.routed_scale, ids


def _swiglu(
    *,
    x: torch.Tensor,
    gate: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    limit: Optional[float],
    scale: Optional[torch.Tensor],
) -> torch.Tensor:
    g = x @ gate.float()
    u = x @ up.float()
    if limit is not None and limit > 0:
        g = g.clamp(max=limit)
        u = u.clamp(-limit, limit)
    hidden = F.silu(g) * u
    if scale is not None:
        hidden = hidden * scale
    return hidden @ down.float()
