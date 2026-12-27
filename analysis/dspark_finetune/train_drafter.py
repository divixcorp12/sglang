"""Fit the chosen weight groups of the offline drafter on the fit sessions of capture directories.

The run directory --out is created by the trainer and must not exist. It holds

- `run.json`: the provenance record (see training_checkpoint) of the inputs and settings.
- `checkpoints/`: one checkpoint directory every --checkpoint-every steps and at the last step (see
  training_checkpoint).
- `metrics.jsonl`: one JSON object per line, told apart by `kind`. `step` is the number of steps taken.

The `data` line comes first:

    {"kind": "data",
     "sessions": {"fit": n, "dev": n},
     "fit": anchors, "dev": anchors,      where anchors is {"used": n, "skipped": {reason: n},
                                          "masked_draft_positions": n}
     "ignored_sessions": {reason: n}}

A `train` line comes every --log-every steps and at the last step:

    {"kind": "train", "step": n,
     "loss": {"total": x, "cross_entropy": x, "total_variation": x, "confidence": x},
                                          means over the steps since the previous train line
     "lr": x,                             the learning rate of the last of those steps
     "anchors_per_second": x,             anchors trained over the time of those steps alone
     "expert_hits": n, "expert_misses": n}

A `dev` line comes at step 0, every --dev-every steps and at the last step:

    {"kind": "dev", "step": n,
     "report": section,                   as dev_report.evaluate returns it; null without dev anchors
     "expert_hits": n, "expert_misses": n}

`expert_hits` and `expert_misses` count the routed-expert fetches since the previous line. On a step that has them,
the train line is written first, then the checkpoint, then the dev line.

Exit 0: the run reached --steps; 1: a loss or gradient norm was not finite, and the step it names changed no weight;
2: an input was refused.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from capture_reader import SessionError
from dense_cache import CacheError, check_outside, open_cache
from dev_report import DEFAULT_EXPERT_BUDGET_GB, evaluate
from expert_provider import CachedExperts
from offline_drafter import OfflineDrafter
from training_batches import AnchorList, build_batch, stream_indices
from training_checkpoint import CHECKPOINTS_DIR, CheckpointError, provenance_record, save_checkpoint, write_json
from training_data import TrainingData, read_training_data
from training_loop import GRAD_CLIP, NonFiniteStep, TrainingLoop, TrainSettings, learning_rate
from training_loss import CE_WEIGHT, CONFIDENCE_WEIGHT, TV_WEIGHT, LossTerms
from verify_inputs import InputRefused
from weight_groups import GROUPS, parse_groups

RUN_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"


class _Metrics:
    """Append lines to metrics.jsonl, adding to each but the first the expert fetches since the line before."""

    def __init__(self, *, path: Path, experts: CachedExperts):
        self._path = path
        self._experts = experts
        self._hits = 0
        self._misses = 0

    def data(self, *, data: TrainingData) -> None:
        sessions = {"fit": len(data.fit), "dev": len(data.dev)}
        self._append({"kind": "data", "sessions": sessions, **data.counts})

    def line(self, *, kind: str, step: int, **fields) -> None:
        hits, misses = self._experts.hits, self._experts.misses
        counts = {"expert_hits": hits - self._hits, "expert_misses": misses - self._misses}
        self._hits, self._misses = hits, misses
        self._append({"kind": kind, "step": step, **fields, **counts})

    def _append(self, line: dict) -> None:
        with open(self._path, "a") as file:
            file.write(json.dumps(line) + "\n")


class _Interval:
    """The loss terms and time of the steps since the previous train line."""

    def __init__(self):
        self.terms = []
        self.seconds = 0.0

    def add(self, *, terms: LossTerms, seconds: float) -> None:
        self.terms.append(terms)
        self.seconds += seconds

    def summary(self, *, batch_size: int) -> dict:
        means = {
            name: torch.stack(values).mean().item() for name, values in zip(LossTerms._fields, zip(*self.terms))
        }
        return {"loss": means, "anchors_per_second": len(self.terms) * batch_size / self.seconds}


def _experts(*, cache, device: torch.device, budget_gb: float) -> CachedExperts:
    try:
        return CachedExperts(cache=cache, device=device, budget_bytes=int(budget_gb * (1 << 30)))
    except ValueError as error:
        raise InputRefused(str(error)) from error


def _check_run_dir(*, out: Path, sources: tuple) -> None:
    check_outside(out=out, sources=sources)
    if out.exists() or out.is_symlink():
        raise InputRefused(f"--out {out} already exists")


def _record(*, args, settings: TrainSettings, cache, data: TrainingData, device: torch.device) -> dict:
    return provenance_record(
        cache_sha256=cache.manifest_sha256,
        captures=data.captures,
        groups=list(args.train),
        settings={
            **settings._asdict(),
            "batch_size": args.batch_size,
            "seed": args.seed,
            "grad_clip": GRAD_CLIP,
            "loss_weights": {
                "cross_entropy": CE_WEIGHT,
                "total_variation": TV_WEIGHT,
                "confidence": CONFIDENCE_WEIGHT,
            },
        },
        device_type=device.type,
    )


def _create_run_dir(*, out: Path, record: dict) -> None:
    out.mkdir(parents=True)
    (out / CHECKPOINTS_DIR).mkdir()
    write_json(path=out / RUN_FILE, value=record)


def _train(args) -> None:
    _check_run_dir(out=args.out, sources=(*args.capture_dir, args.cache))
    device = torch.device(args.device)
    cache = open_cache(args.cache, check_digests=True)
    data = read_training_data(capture_dirs=args.capture_dir, cache=cache, require="fit")
    experts = _experts(cache=cache, device=device, budget_gb=args.expert_budget_gb)
    drafter = OfflineDrafter(cache=cache, experts=experts, device=device)
    settings = TrainSettings(
        steps=args.steps, lr=args.lr, warmup_steps=args.warmup_steps, position_decay=args.position_decay
    )
    loop = TrainingLoop(drafter=drafter, groups=args.train, settings=settings)
    record = _record(args=args, settings=settings, cache=cache, data=data, device=device)
    _create_run_dir(out=args.out, record=record)
    metrics = _Metrics(path=args.out / METRICS_FILE, experts=experts)
    metrics.data(data=data)

    anchors = AnchorList(data.fit)

    def dev_section() -> Optional[dict]:
        if not data.counts["dev"]["used"]:
            return None
        return evaluate(
            drafter=drafter, sessions=data.dev, device=device, max_anchors_per_session=args.max_anchors_per_session
        )

    def checkpoint(step: int) -> None:
        save_checkpoint(
            run_dir=args.out,
            step=step,
            sampling_position=step * args.batch_size,
            weights=loop.weights(),
            optimizer_state=loop.optimizer_state(),
            schedule={"steps": settings.steps, "lr": settings.lr, "warmup_steps": settings.warmup_steps},
            record=record,
        )

    def due(step: int, every: int) -> bool:
        return step % every == 0 or step == settings.steps

    metrics.line(kind="dev", step=0, report=dev_section())
    interval = _Interval()
    for taken in range(settings.steps):
        started = time.perf_counter()
        indices = stream_indices(
            count=len(anchors), seed=args.seed, position=taken * args.batch_size, batch_size=args.batch_size
        )
        batch = build_batch(anchors=[anchors[i] for i in indices], device=device)
        terms = loop.run_step(batch=batch, step=taken)
        interval.add(terms=terms, seconds=time.perf_counter() - started)

        step = taken + 1
        if due(step, args.log_every):
            lr = learning_rate(step=taken, settings=settings)
            metrics.line(kind="train", step=step, lr=lr, **interval.summary(batch_size=args.batch_size))
            interval = _Interval()
        if due(step, args.checkpoint_every):
            checkpoint(step)
        if due(step, args.dev_every):
            metrics.line(kind="dev", step=step, report=dev_section())


def _parse(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit the drafter's chosen weight groups on capture sessions.")
    parser.add_argument("--capture-dir", required=True, action="append", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train", default=",".join(GROUPS), help="comma-separated weight groups")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expert-budget-gb", type=float, default=DEFAULT_EXPERT_BUDGET_GB)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, help="default: steps // 20")
    parser.add_argument("--position-decay", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-every", required=True, type=int)
    parser.add_argument("--dev-every", required=True, type=int)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-anchors-per-session", type=int, default=32, help="of the dev evaluation")
    args = parser.parse_args(argv)

    positive = (
        "batch_size",
        "steps",
        "checkpoint_every",
        "dev_every",
        "log_every",
        "max_anchors_per_session",
        "expert_budget_gb",
        "lr",
        "position_decay",
    )
    for name in positive:
        value = getattr(args, name)
        if not (value > 0 and math.isfinite(value)):
            parser.error(f"--{name.replace('_', '-')} must be positive, got {value}")
    if args.warmup_steps is None:
        args.warmup_steps = args.steps // 20
    if args.warmup_steps < 0:
        parser.error(f"--warmup-steps must not be negative, got {args.warmup_steps}")
    try:
        args.train = parse_groups(args.train)
    except ValueError as error:
        parser.error(f"--train: {error}")
    return args


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        _train(args)
    except (CacheError, InputRefused, SessionError, CheckpointError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    except NonFiniteStep as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
