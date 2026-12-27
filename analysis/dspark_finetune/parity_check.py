"""Parity of the offline drafter with serving, one value per (verify, draft position), shape [n, B].
The offline drafter reads its key rows through serving's FP8 store, as the server's drafter does.
Exit 0: every evaluated bar passed; 1: a bar was missed; 2: nothing compared or an input refused."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple, Union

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


# Serving clamps the request temperature here before it samples (resolve_draft_params).
MIN_TEMPERATURE = 1e-5

# Only the owner changes a bar. The two distance p99 limits were 0.10 for the first comparison, which missed them
# (README, "Results"); on 2026-12-27 the owner set 0.20 and added the acceptance bar.
BARS = (
    Bar("topk_distance_mean", "topk_distance", "mean", 0.02, False),
    Bar("topk_distance_p99", "topk_distance", "p99", 0.20, False),
    Bar("argmax_match_rate", "argmax_matches", "mean", 0.98, True),
    Bar("full_distance_mean", "full_distance", "mean", 0.02, False),
    Bar("full_distance_p99", "full_distance", "p99", 0.20, False),
    Bar("confidence_difference_mean", "confidence_difference", "mean", 0.02, False),
    Bar("confidence_difference_p99", "confidence_difference", "p99", 0.10, False),
    # The size of the mean of offline minus served: single positions differ either way, the capture must not.
    Bar("expected_acceptance_difference", "acceptance_difference", "abs_mean", 0.005, False),
)


class Acceptance(NamedTuple):
    """Expected acceptance, offline and served, of every counted draft position: three [m] tensors."""

    positions: torch.Tensor
    offline: torch.Tensor
    served: torch.Tensor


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


def expected_acceptance(
    *,
    step_logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_logits: torch.Tensor,
    temperature: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Chance [n, B] that the target accepts a token drawn from the drafter, both at the request temperature.

    The sum of min(target, drafter) over the target's recorded ids [n, B, Kt]; top_p and top_k are not applied.
    A tensor temperature holds one value per row [n]."""
    if isinstance(temperature, (int, float)):
        temperature = max(temperature, MIN_TEMPERATURE)
    else:
        # In double before the clamp: float32 would move the floor away from the float's.
        temperature = temperature.to(step_logits.device, torch.float64).clamp(min=MIN_TEMPERATURE)[:, None, None]
    target = _probs(target_logits.double() / temperature)
    drafter = _probs(step_logits.double() / temperature).gather(-1, target_ids.long())
    return torch.minimum(target, drafter).sum(-1)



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
    if bar.statistic == "abs_mean":
        value = None if figures["mean"] is None else abs(figures["mean"])
    else:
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


def _acceptance(*, session, verifies: list, offline: torch.Tensor, served: torch.Tensor) -> Acceptance:
    """Offline and served step logits [n, B, vocab] against the target, wherever the session holds the target's
    distribution of a draft position: each verify's accepted drafts and the first one it refused."""
    block = offline.shape[1]
    accepted = np.asarray(session.verify_num_correct_drafts)[verifies]
    counted = np.arange(block) <= accepted[:, None]
    # Draft position k is the generated token k + 1 places after the anchor; an uncounted position reads row 0.
    first = np.asarray(session.verify_anchor_positions)[verifies] - session.meta["prompt_len"] + 1
    rows = np.where(counted, first[:, None] + np.arange(block), 0)
    target = dict(
        target_ids=torch.from_numpy(np.array(session.target_topk_ids[rows])),
        target_logits=torch.from_numpy(np.array(session.target_topk_logits[rows])),
        temperature=float(session.meta["sampling"].get("temperature", 1.0)),
    )
    counted = torch.from_numpy(counted)
    return Acceptance(
        positions=counted.nonzero()[:, 1],
        offline=expected_acceptance(step_logits=offline, **target)[counted],
        served=expected_acceptance(step_logits=served, **target)[counted],
    )


def _acceptance_figures(*, acceptance: Acceptance, rows) -> dict:
    offline, served = _as_array(acceptance.offline[rows]), _as_array(acceptance.served[rows])
    if offline.size == 0:
        return {"count": 0, "offline": None, "served": None, "difference": None}
    return {
        "count": int(offline.size),
        "offline": float(offline.mean()),
        "served": float(served.mean()),
        "difference": float((offline - served).mean()),
    }


def summarize_acceptance(*, acceptance: Acceptance, block_size: int) -> dict:
    """Pooled mean expected acceptance offline and served and their difference, and the same per draft position."""
    return {
        **_acceptance_figures(acceptance=acceptance, rows=slice(None)),
        "per_position": [
            _acceptance_figures(acceptance=acceptance, rows=acceptance.positions == position)
            for position in range(block_size)
        ],
    }


def _compare_session(*, session, usable, drafter, device, values: dict, acceptance: list) -> None:
    """Append the session's [n, B] values of every comparison to values, and its acceptance to acceptance."""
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
            acceptance.append(
                _acceptance(
                    session=session, verifies=[batch[i] for i in rows], offline=step_logits[rows], served=served
                )
            )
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
    drafter = OfflineDrafter(cache=cache, experts=experts, device=device, fp8_key_store=True)
    values = {bar.comparison: [] for bar in BARS if bar.comparison != "acceptance_difference"}
    acceptance = []
    with torch.no_grad():
        for session, verifies in zip(sessions, usable):
            _compare_session(
                session=session, usable=verifies, drafter=drafter, device=device, values=values, acceptance=acceptance
            )
    comparisons = {name: torch.cat(parts) for name, parts in values.items() if parts}
    summaries = {
        name: summarize(comparisons[name]) if name in comparisons else {"status": "not run"} for name in values
    }
    summaries["expected_acceptance"] = {"status": "not run"}
    if acceptance:
        pooled = Acceptance(*(torch.cat(column) for column in zip(*acceptance)))
        comparisons["acceptance_difference"] = pooled.offline - pooled.served
        summaries["expected_acceptance"] = summarize_acceptance(acceptance=pooled, block_size=cache.model.block_size)

    return {
        "bars": evaluate_bars(comparisons),
        "comparisons": summaries,
        "fp8_key_store": True,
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

