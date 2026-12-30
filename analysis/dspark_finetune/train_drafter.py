"""Fit the chosen weight groups of the offline drafter on the fit sessions of capture directories.

The run directory --out is created by the trainer. It holds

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

A `train` line comes every --log-every steps and at the last step, and before a checkpoint of steps that no line has
reported yet, so that the lines of a stopped and resumed run cover every step once:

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

An existing --out is accepted only when its run.json equals this run's record. The run then continues from the latest
checkpoint, or from step 0 when there is none; metrics lines past that step and an unterminated line are dropped, and
a dev line due at that step but missing is made first.

SIGINT lets the current step finish, abandons a running dev evaluation between batches and writes a checkpoint.

Exit 0: the run reached --steps; 1: a loss or gradient norm was not finite, and the step it names changed no weight;
2: an input was refused (also a --device that cannot be used and a file or --out that cannot be read or written);
130: stopped by SIGINT.
"""

import argparse
import json
import math
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import torch
from capture_reader import SessionError
from command_inputs import device_or_refuse, refusing_os_errors
from dense_cache import CacheError, check_outside, open_cache
from dev_report import DEFAULT_EXPERT_BUDGET_GB, evaluate
from expert_provider import CachedExperts
from offline_drafter import OfflineDrafter
from training_batches import AnchorList, build_batch, stream_indices
from training_checkpoint import (
    CHECKPOINTS_DIR,
    CheckpointError,
    check_record,
    latest_checkpoint,
    load_optimizer_state,
    open_checkpoint,
    provenance_record,
    save_checkpoint,
    write_json,
)
from training_data import TrainingData, read_training_data
from training_loop import GRAD_CLIP, NonFiniteStep, TrainingLoop, TrainSettings, learning_rate
from training_loss import CE_WEIGHT, CONFIDENCE_WEIGHT, TV_WEIGHT, LossTerms
from verify_inputs import InputRefused
from weight_groups import GROUPS, parse_groups

RUN_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"
INTERRUPTED_STATUS = 130


class _Metrics:
    """Append lines to metrics.jsonl, adding to each but the first the expert fetches since the line before."""

    def __init__(self, *, path: Path, experts: CachedExperts):
        self._path = path
        self._experts = experts
        self._hits = 0
        self._misses = 0

    def resume(self, *, step: int) -> set:
        """Drop the lines past step and an unterminated line; return the (kind, step) of each line kept."""
        content = self._path.read_bytes() if self._path.exists() else b""
        kept, keys = [], set()
        for line in content.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            entry = json.loads(line)
            if entry.get("step", 0) <= step:
                kept.append(line)
                keys.add((entry["kind"], entry.get("step")))
        if b"".join(kept) != content:
            partial = self._path.with_name(self._path.name + ".partial")
            partial.write_bytes(b"".join(kept))
            os.replace(partial, self._path)
        return keys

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
        self.reset()

    def reset(self) -> None:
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
    except (ValueError, OverflowError) as error:  # OverflowError: the budget in bytes is not finite
        raise InputRefused(f"--expert-budget-gb {budget_gb}: {error}") from error


def _check_run_dir(*, out: Path, sources: tuple) -> Optional[dict]:
    """The record of the run directory at out, or None when there is nothing at out."""
    try:
        check_outside(out=out, sources=sources)
    except RuntimeError as error:  # a symlink loop, before Python 3.13
        raise InputRefused(f"--out {out}: {error}") from error
    if not (out.exists() or out.is_symlink()):
        return None
    try:
        return json.loads((out / RUN_FILE).read_bytes())
    except (OSError, ValueError) as error:
        raise InputRefused(f"--out {out} already exists and has no readable {RUN_FILE}: {error}") from error


def _record(*, args, settings: TrainSettings, cache, data: TrainingData, device: torch.device) -> dict:
    # Keep the existing checkpoint schema, with the TV coefficient only under loss_weights.
    values = settings._asdict()
    tv_weight = values.pop("tv_weight")
    return provenance_record(
        cache_sha256=cache.manifest_sha256,
        captures=data.captures,
        groups=list(args.train),
        settings={
            **values,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "grad_clip": GRAD_CLIP,
            "loss_weights": {
                "cross_entropy": CE_WEIGHT,
                "total_variation": tv_weight,
                "confidence": CONFIDENCE_WEIGHT,
            },
        },
        device_type=device.type,
    )


def _create_run_dir(*, out: Path, record: dict) -> None:
    out.mkdir(parents=True)
    (out / CHECKPOINTS_DIR).mkdir()
    write_json(path=out / RUN_FILE, value=record)


def _check_writable(*, run_dir: Path) -> None:
    """Fail before a step is trained when its metrics line or checkpoint could not be written."""
    with open(run_dir / METRICS_FILE, "a"):
        pass
    (run_dir / CHECKPOINTS_DIR).mkdir(exist_ok=True)
    with tempfile.TemporaryFile(dir=run_dir / CHECKPOINTS_DIR):
        pass


def _resume(*, run_dir: Path, cache, loop: TrainingLoop) -> Optional[int]:
    """Load the latest checkpoint into loop and return its step; None when the run has no checkpoint."""
    latest = latest_checkpoint(run_dir)
    if latest is None:
        return None
    checkpoint = open_checkpoint(latest, cache=cache)
    loop.restore(weights=checkpoint.weights, optimizer_state=load_optimizer_state(latest))
    return checkpoint.step


def _train(args, *, should_stop: Callable[[], bool]) -> Optional[int]:
    """Run to --steps and return None, or return the step of the checkpoint written when should_stop says so."""
    with refusing_os_errors():
        recorded = _check_run_dir(out=args.out, sources=(*args.capture_dir, args.cache))
        device = device_or_refuse(args.device)
        cache = open_cache(args.cache, check_digests=True)
        data = read_training_data(capture_dirs=args.capture_dir, cache=cache, require="fit")
    experts = _experts(cache=cache, device=device, budget_gb=args.expert_budget_gb)
    drafter = OfflineDrafter(cache=cache, experts=experts, device=device)
    settings = TrainSettings(
        steps=args.steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        position_decay=args.position_decay,
        tv_weight=args.tv_weight,
    )
    loop = TrainingLoop(drafter=drafter, groups=args.train, settings=settings)
    record = _record(args=args, settings=settings, cache=cache, data=data, device=device)
    with refusing_os_errors():
        if recorded is None:
            _create_run_dir(out=args.out, record=record)
        else:
            check_record(recorded=recorded, current=record)
        saved = _resume(run_dir=args.out, cache=cache, loop=loop)
    done = saved or 0
    if done == settings.steps:
        print(f"{args.out} is already complete at step {done}", file=sys.stderr)

    anchors = AnchorList(data.fit)
    metrics = _Metrics(path=args.out / METRICS_FILE, experts=experts)

    def dev_line(step: int) -> None:
        section = None
        if data.counts["dev"]["used"]:
            section = evaluate(
                drafter=drafter,
                sessions=data.dev,
                device=device,
                max_anchors_per_session=args.max_anchors_per_session,
                should_stop=should_stop,
            )
            # Stopped before the end: the resume finds the line missing and makes it.
            if section is None:
                return
        metrics.line(kind="dev", step=step, report=section)

    interval = _Interval()

    def train_line(step: int) -> None:
        if not interval.terms:
            return
        lr = learning_rate(step=step - 1, settings=settings)
        metrics.line(kind="train", step=step, lr=lr, **interval.summary(batch_size=args.batch_size))
        interval.reset()

    def checkpoint(step: int) -> None:
        # A resume starts here and never trains the earlier steps again, so their line comes first.
        train_line(step)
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

    with refusing_os_errors():
        if done < settings.steps:
            _check_writable(run_dir=args.out)
        written = metrics.resume(step=done)
        if ("data", None) not in written:
            metrics.data(data=data)
        if due(done, args.dev_every) and ("dev", done) not in written:
            dev_line(done)

    for taken in range(done, settings.steps):
        if should_stop():
            break
        started = time.perf_counter()
        indices = stream_indices(
            count=len(anchors), seed=args.seed, position=taken * args.batch_size, batch_size=args.batch_size
        )
        batch = build_batch(anchors=[anchors[i] for i in indices], device=device)
        terms = loop.run_step(batch=batch, step=taken)
        interval.add(terms=terms, seconds=time.perf_counter() - started)

        done = taken + 1
        if due(done, args.log_every):
            train_line(done)
        if due(done, args.checkpoint_every):
            checkpoint(done)
            saved = done
        if due(done, args.dev_every):
            dev_line(done)

    if not should_stop():
        return None
    if saved != done:
        checkpoint(done)
    return done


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
    parser.add_argument(
        "--tv-weight", type=float, default=TV_WEIGHT, help="total variation coefficient (default: %(default)s)"
    )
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
    if not math.isfinite(args.tv_weight) or args.tv_weight < 0:
        parser.error(f"--tv-weight must be finite and non-negative, got {args.tv_weight}")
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
    interrupted = False

    def on_sigint(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, on_sigint)
    try:
        stopped_at = _train(args, should_stop=lambda: interrupted)
    except (CacheError, InputRefused, SessionError, CheckpointError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    except NonFiniteStep as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
    if stopped_at is not None:
        print(f"train_drafter: stopped on SIGINT at step {stopped_at}", file=sys.stderr)
        return INTERRUPTED_STATUS
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
