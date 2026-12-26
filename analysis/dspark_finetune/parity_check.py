"""Parity of the offline drafter with serving, one value per (verify, draft position), shape [n, B].
Exit 0: every evaluated bar passed; 1: a bar was missed; 2: nothing compared or an input refused."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from capture_reader import SessionError, iter_sessions
from dense_cache import CacheError, open_cache
from expert_provider import CachedExperts
from offline_drafter import OfflineDrafter
from verify_inputs import (
    InputRefused,
    batch_inputs,
    check_session,
    has_confidence,
    usable_verifies,
)

# Fixed, so two runs batch the same verifies together.
BATCH_VERIFIES = 8
EXPERT_BUDGET_BYTES = 8 << 30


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


def _compare_session(*, session, usable, drafter, device, values: dict) -> None:
    """Append the session's [n, B] values of every comparison to values."""
    topk = set(usable.topk)
    probe_rows = {verify: row for row, verify in enumerate(session.probed_verifies.tolist())}
    verifies = sorted(topk | set(usable.probed))
    for start in range(0, len(verifies), BATCH_VERIFIES):
        batch = verifies[start : start + BATCH_VERIFIES]
        output = drafter(**batch_inputs(session=session, verifies=batch, device=device))
        step_logits, confidence = output.step_logits.cpu(), output.confidence.cpu()

        rows = [i for i, verify in enumerate(batch) if verify in topk]
        if rows:
            selected = [batch[i] for i in rows]
            ids = torch.from_numpy(np.array(session.draft_topk_ids[selected]))
            probs = torch.from_numpy(np.array(session.draft_topk_probs[selected]))
            values["topk_distance"].append(
                topk_distance(step_logits=step_logits[rows], topk_ids=ids, topk_probs=probs)
            )
            values["argmax_matches"].append(argmax_matches(step_logits=step_logits[rows], topk_ids=ids))

        rows = [i for i, verify in enumerate(batch) if verify in probe_rows]
        if rows:
            selected = [probe_rows[batch[i]] for i in rows]
            served = torch.from_numpy(np.array(session.probe_step_logits[selected]))
            values["full_distance"].append(full_distance(step_logits=step_logits[rows], served_logits=served))
            if has_confidence(session):
                served = torch.from_numpy(np.array(session.probe_confidence[selected]))
                values["confidence_difference"].append(
                    confidence_difference(confidence=confidence[rows], served=served)
                )


def run(*, capture_dir, cache_path, device: torch.device, max_verifies=None) -> dict:
    """Compare every session of a capture with the offline drafter and return the report."""
    cache = open_cache(cache_path, check_digests=True)
    # Every session is checked before any is compared.
    sessions = list(iter_sessions(capture_dir))
    for session in sessions:
        check_session(session=session, cache=cache)
    usable = [usable_verifies(session=session, max_verifies=max_verifies) for session in sessions]
    skipped = {}
    for verifies in usable:
        for reason, count in verifies.skipped.items():
            skipped[reason] = skipped.get(reason, 0) + count
    compared = {
        "topk": sum(len(verifies.topk) for verifies in usable),
        "probe": sum(len(verifies.probed) for verifies in usable),
    }
    if not compared["topk"]:
        raise InputRefused(
            f"nothing to compare: {len(sessions)} sessions in {capture_dir} have no usable verify, skipped {skipped}"
        )

    experts = CachedExperts(cache=cache, device=device, budget_bytes=EXPERT_BUDGET_BYTES)
    drafter = OfflineDrafter(cache=cache, experts=experts, device=device)
    values = {bar.comparison: [] for bar in BARS}
    with torch.no_grad():
        for session, verifies in zip(sessions, usable):
            _compare_session(session=session, usable=verifies, drafter=drafter, device=device, values=values)
    comparisons = {name: torch.cat(parts) for name, parts in values.items() if parts}

    return {
        "bars": evaluate_bars(comparisons),
        "comparisons": {
            name: summarize(comparisons[name]) if name in comparisons else {"status": "not run"} for name in values
        },
        "verifies_compared": compared,
        "positions_compared": {name: count * cache.model.block_size for name, count in compared.items()},
        "max_verifies_per_session": max_verifies,
        "skipped": skipped,
        "cache": {"path": str(Path(cache_path).resolve()), "manifest_sha256": cache.manifest_sha256},
        "capture": {
            "path": str(Path(capture_dir).resolve()),
            "session_ids": [session.meta["session_id"] for session in sessions],
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare the offline drafter with a DSPARK capture.")
    parser.add_argument("--capture-dir", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-verifies-per-session", type=int)
    args = parser.parse_args(argv)
    try:
        report = run(
            capture_dir=args.capture_dir,
            cache_path=args.cache,
            device=torch.device(args.device),
            max_verifies=args.max_verifies_per_session,
        )
    except (CacheError, InputRefused, SessionError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    partial.write_text(json.dumps(report, indent=1))
    os.replace(partial, args.out)
    failed = [bar["name"] for bar in report["bars"] if bar["result"] == "failed"]
    if failed:
        print(f"failed bars: {', '.join(failed)}; report: {args.out}", file=sys.stderr)
        return 1
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

