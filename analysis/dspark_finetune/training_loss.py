"""The training loss of the drafter: 0.1 cross-entropy + 0.9 total variation + 1.0 confidence BCE.

Both distances are taken at temperature 1 over the target's K recorded ids plus one bucket for all other ids."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from parity_check import expected_acceptance

CE_WEIGHT = 0.1
TV_WEIGHT = 0.9
CONFIDENCE_WEIGHT = 1.0


class LossTerms(NamedTuple):
    total: torch.Tensor
    cross_entropy: torch.Tensor
    total_variation: torch.Tensor
    confidence: torch.Tensor


def position_weights(*, block_size: int, decay: float) -> torch.Tensor:
    """decay**k for position k from 0, scaled so the block's weights average 1: [B]."""
    weights = decay ** torch.arange(block_size, dtype=torch.float64)
    return weights / weights.mean()


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    return (values * weights * counted).sum() / counted.sum().clamp(min=1)


def training_loss(
    *,
    step_logits: torch.Tensor,
    raw_confidence: torch.Tensor,
    committed_tokens: torch.Tensor,
    sts_temperatures: torch.Tensor,
    has_sts: torch.Tensor,
    target_ids: torch.Tensor,
    target_logits: torch.Tensor,
    target_logsumexp: torch.Tensor,
    mask: torch.Tensor,
    temperatures: torch.Tensor,
    position_decay: float,
    tv_weight: float = TV_WEIGHT,
) -> LossTerms:
    """The three terms and their weighted sum over n rows of B draft positions.

    step_logits [n, B, V]; raw_confidence, committed_tokens, sts_temperatures, target_logsumexp and the boolean
    mask [n, B]; target_ids and target_logits [n, B, K]; has_sts and the request temperatures [n].
    Positions outside the mask may hold anything."""
    block = mask[..., None]
    counted_sts = mask & has_sts[:, None]
    # Replaced before any arithmetic: a zero factor on a non-finite value still gives a NaN gradient.
    step_logits = torch.where(block, step_logits, 0.0)
    raw_confidence = torch.where(counted_sts, raw_confidence, 0.0)
    sts_temperatures = torch.where(counted_sts, sts_temperatures, 1.0)
    committed_tokens = torch.where(mask, committed_tokens, 0).long()
    target_ids = torch.where(block, target_ids, 0).long()
    target_logits = torch.where(block, target_logits, 0.0)
    target_logsumexp = torch.where(mask, target_logsumexp, 0.0)

    log_q = F.log_softmax(step_logits, dim=-1)
    log_q_ids = log_q.gather(-1, target_ids)
    recorded = torch.zeros_like(log_q, dtype=torch.bool).scatter(-1, target_ids, True)
    has_rest = ~recorded.all(-1)
    # With nothing left over, keep every entry: a log-sum-exp of only -inf has a NaN gradient.
    others = torch.where(recorded & has_rest[..., None], float("-inf"), log_q)
    log_q_rest = torch.where(has_rest, torch.logsumexp(others, dim=-1), float("-inf"))
    p_ids = torch.exp(target_logits - target_logsumexp[..., None]).to(log_q.dtype)
    p_rest = torch.where(has_rest, (1 - p_ids.sum(-1)).clamp(min=0), 0.0)

    hit = target_ids == committed_tokens[..., None]
    log_q_committed = log_q.gather(-1, committed_tokens[..., None])[..., 0]
    cross_entropy = -torch.where(hit.any(-1), log_q_committed, log_q_rest)
    total_variation = 0.5 * ((log_q_ids.exp() - p_ids).abs().sum(-1) + (log_q_rest.exp() - p_rest).abs())

    label = expected_acceptance(
        step_logits=step_logits.detach(),
        target_ids=target_ids,
        target_logits=target_logits,
        temperature=temperatures,
    )
    confidence = F.binary_cross_entropy_with_logits(
        raw_confidence / sts_temperatures, label.to(raw_confidence.dtype), reduction="none"
    )

    weights = position_weights(block_size=mask.shape[1], decay=position_decay).to(log_q)
    cross_entropy = _weighted_mean(cross_entropy, weights, mask)
    total_variation = _weighted_mean(total_variation, weights, mask)
    confidence = _weighted_mean(confidence, weights, counted_sts)
    total = CE_WEIGHT * cross_entropy + tv_weight * total_variation + CONFIDENCE_WEIGHT * confidence
    return LossTerms(total, cross_entropy, total_variation, confidence)
