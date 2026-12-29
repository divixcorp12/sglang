"""Expected acceptance and expected tokens per verify of the drafter on the dev sessions of capture directories.

The acceptance of a draft position is `parity_check.expected_acceptance` at the session's request temperature, with
the key rows read through the FP8 store. The expected tokens per verify of an anchor is 1 plus the sum over the draft
positions of the product of the acceptances up to that position.

A section, as `evaluate` returns it, is {"pooled": figures, "groups": {prompt-id group: figures}}, where figures is

    {"anchors": n,
     "positions": [{"count": n, "mean": x}, ...],    one per draft position, over the anchors with a target row there
     "tokens_per_verify": {"count": n, "mean": x}}   over the anchors with a target row at every position

and a mean over no anchor is null.

The report file is JSON:

- `cache`: its path and `manifest_sha256`.
- `captures`: per capture directory, in argument order, its path, prompt-list digest and fit and dev session digests.
- `max_anchors_per_session`: the cap, or null; a capped session contributes an evenly spaced subset of its anchors.
- `anchors`: the dev sessions' anchors `used`, `skipped` by reason and `masked_draft_positions`, before the cap.
- `start`: the section of the cache's weights.
- `checkpoint`, with --checkpoint only: its `path`, `step` and `record`, and its section on the same anchors.

Exit 0: the report is written; 2: an input was refused.
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
from capture_reader import SessionError
from command_inputs import check_new_output, device_or_refuse, refusing_os_errors
from dense_cache import CacheError, open_cache
from expert_provider import CachedExperts
from offline_drafter import OfflineDrafter
from parity_check import expected_acceptance
from training_batches import Anchor, build_batch
from training_checkpoint import CheckpointError, open_checkpoint, write_json
from training_data import SessionAnchors, read_training_data
from verify_inputs import InputRefused

# Fixed, so two runs batch the same anchors together.
BATCH_ANCHORS = 8
DEFAULT_EXPERT_BUDGET_GB = 8.0


def never() -> bool:
    return False


def _session_anchors(session: SessionAnchors, cap: Optional[int]) -> list:
    count = session.num_anchors
    taken = range(count) if cap is None or count <= cap else (i * count // cap for i in range(cap))
    return [Anchor(session, session.first_anchor + i) for i in taken]


def _mean(values: torch.Tensor) -> dict:
    return {"count": values.numel(), "mean": values.mean().item() if values.numel() else None}


def _figures(*, acceptance: torch.Tensor, mask: torch.Tensor) -> dict:
    """The figures of the anchors whose acceptance and target-row mask [n, B] are given."""
    full = mask.all(dim=1)
    return {
        "anchors": len(acceptance),
        "positions": [_mean(column[rows]) for column, rows in zip(acceptance.T, mask.T)],
        "tokens_per_verify": _mean(1 + acceptance[full].cumprod(dim=1).sum(dim=1)),
    }


def evaluate(
    *,
    drafter,
    sessions: Sequence[SessionAnchors],
    device,
    max_anchors_per_session: Optional[int],
    should_stop: Callable[[], bool] = never,
) -> Optional[dict]:
    """The section of the drafter's weights on the sessions' anchors, or None when should_stop says so."""
    anchors = [anchor for session in sessions for anchor in _session_anchors(session, max_anchors_per_session)]
    acceptances, masks = [], []
    for start in range(0, len(anchors), BATCH_ANCHORS):
        if should_stop():
            return None
        batch = build_batch(anchors=anchors[start : start + BATCH_ANCHORS], device=device)
        with torch.no_grad():
            output = drafter(**batch.inputs, fp8_key_store=True)
            acceptance = expected_acceptance(
                step_logits=output.step_logits,
                target_ids=batch.target_ids,
                target_logits=batch.target_logits,
                temperature=batch.temperatures,
            )
        acceptances.append(acceptance.cpu())
        masks.append(batch.mask.cpu())

    # Without anchors the number of draft positions is unknown, so there is none to list.
    acceptance = torch.cat(acceptances) if acceptances else torch.zeros((0, 0), dtype=torch.float64)
    mask = torch.cat(masks) if masks else torch.zeros((0, 0), dtype=torch.bool)
    groups = [anchor.session.group for anchor in anchors]
    rows = {name: torch.tensor([group == name for group in groups]) for name in sorted(set(groups))}
    return {
        "pooled": _figures(acceptance=acceptance, mask=mask),
        "groups": {name: _figures(acceptance=acceptance[take], mask=mask[take]) for name, take in rows.items()},
    }


@refusing_os_errors()
def _run(args) -> None:
    sources = (*args.capture_dir, args.cache, *([args.checkpoint] if args.checkpoint else []))
    check_new_output(out=args.out, sources=sources)
    device = device_or_refuse(args.device)
    if not math.isfinite(args.expert_budget_gb * (1 << 30)):
        raise InputRefused(f"--expert-budget-gb {args.expert_budget_gb} is not a finite number of bytes")
    cache = open_cache(args.cache, check_digests=True)
    # Opened before the start weights are evaluated, so that a refused checkpoint costs no evaluation.
    checkpoint = open_checkpoint(args.checkpoint, cache=cache) if args.checkpoint else None
    data = read_training_data(capture_dirs=args.capture_dir, cache=cache, require="dev")
    try:
        experts = CachedExperts(cache=cache, device=device, budget_bytes=int(args.expert_budget_gb * (1 << 30)))
    except ValueError as error:
        raise InputRefused(str(error)) from error
    drafter = OfflineDrafter(cache=cache, experts=experts, device=device, fp8_key_store=True)

    def section() -> dict:
        figures = evaluate(
            drafter=drafter, sessions=data.dev, device=device, max_anchors_per_session=args.max_anchors_per_session
        )
        assert figures is not None, "only should_stop ends an evaluation early"
        return figures

    report = {
        "cache": {"path": str(args.cache.resolve()), "manifest_sha256": cache.manifest_sha256},
        "captures": [
            {"path": str(path.resolve()), **digests} for path, digests in zip(args.capture_dir, data.captures)
        ],
        "max_anchors_per_session": args.max_anchors_per_session,
        "anchors": data.counts["dev"],
        "start": section(),
    }
    if checkpoint is not None:
        trainable = drafter.trainable_tensors()
        with torch.no_grad():
            for name, value in checkpoint.weights.items():
                trainable[name].copy_(value)
        report["checkpoint"] = {
            "path": str(checkpoint.path.resolve()),
            "step": checkpoint.step,
            "record": checkpoint.record,
            **section(),
        }
    write_json(path=args.out, value=report)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Expected acceptance of the drafter on dev sessions.")
    parser.add_argument("--capture-dir", required=True, action="append", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expert-budget-gb", type=float, default=DEFAULT_EXPERT_BUDGET_GB)
    parser.add_argument("--max-anchors-per-session", type=int)
    args = parser.parse_args(argv)
    if args.max_anchors_per_session is not None and args.max_anchors_per_session < 1:
        parser.error("--max-anchors-per-session must be at least 1")
    try:
        _run(args)
    except (CacheError, InputRefused, SessionError, CheckpointError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
