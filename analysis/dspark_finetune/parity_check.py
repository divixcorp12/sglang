"""Compare the offline drafter with what serving recorded: distances, their figures and the fixed bars.

Every comparison has one value per (verify, draft position), shape [n, B].
"""

from typing import NamedTuple

import numpy as np
import torch


class Bar(NamedTuple):
    name: str
    comparison: str
    statistic: str
    limit: float
    # True when the limit is a floor, False when it is a ceiling.
    is_floor: bool


# Fixed before any comparison; only the owner changes one, never after seeing a result.
BARS = (
    Bar("topk_distance_mean", "topk_distance", "mean", 0.02, False),
    Bar("topk_distance_p99", "topk_distance", "p99", 0.10, False),
    Bar("argmax_match_rate", "argmax_matches", "mean", 0.98, True),
    Bar("full_distance_mean", "full_distance", "mean", 0.02, False),
    Bar("full_distance_p99", "full_distance", "p99", 0.10, False),
    Bar("confidence_difference_mean", "confidence_difference", "mean", 0.02, False),
    Bar("confidence_difference_p99", "confidence_difference", "p99", 0.10, False),
)


def _probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.double(), dim=-1)


def topk_distance(
    *, step_logits: torch.Tensor, topk_ids: torch.Tensor, topk_probs: torch.Tensor
) -> torch.Tensor:
    """Total variation over the served K ids [n, B, K] plus one bucket for all other ids."""
    offline = _probs(step_logits).gather(-1, topk_ids.long())
    served = topk_probs.double()
    offline_rest = (1 - offline.sum(-1)).clamp(min=0)
    served_rest = (1 - served.sum(-1)).clamp(min=0)
    return 0.5 * ((offline - served).abs().sum(-1) + (offline_rest - served_rest).abs())


def full_distance(
    *, step_logits: torch.Tensor, served_logits: torch.Tensor
) -> torch.Tensor:
    return 0.5 * (_probs(step_logits) - _probs(served_logits)).abs().sum(-1)


def argmax_matches(
    *, step_logits: torch.Tensor, topk_ids: torch.Tensor
) -> torch.Tensor:
    return step_logits.argmax(-1) == topk_ids[..., 0]


def confidence_difference(
    *, confidence: torch.Tensor, served: torch.Tensor
) -> torch.Tensor:
    return (confidence.double() - served.double()).abs()


def _figures(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"count": 0, "mean": None, "p99": None}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "p99": float(np.percentile(values, 99)),
    }


def _as_array(values: torch.Tensor) -> np.ndarray:
    return values.detach().cpu().double().numpy()


def summarize(values: torch.Tensor) -> dict:
    """Pooled count, mean and linearly interpolated p99 of [n, B] values, and the same per position."""
    array = _as_array(values)
    return {
        **_figures(array),
        "per_position": [_figures(array[:, i]) for i in range(array.shape[1])],
    }


def _evaluate(*, bar: Bar, values: np.ndarray) -> dict:
    figures = _figures(values)
    value = figures[bar.statistic]
    if value is None:
        result = "not evaluated"
    else:
        within = value >= bar.limit if bar.is_floor else value <= bar.limit
        # A single non-finite value fails, also where the statistic itself stays finite.
        result = "passed" if within and np.isfinite(values).all() else "failed"
    return {
        "name": bar.name,
        "limit": bar.limit,
        "value": value,
        "count": figures["count"],
        "result": result,
    }


def evaluate_bars(comparisons: dict[str, torch.Tensor]) -> list[dict]:
    """Judge every bar; comparisons maps a distance function's name to its [n, B] values."""
    return [
        _evaluate(
            bar=bar,
            values=(
                _as_array(comparisons[bar.comparison])
                if bar.comparison in comparisons
                else np.empty(0)
            ),
        )
        for bar in BARS
    ]
