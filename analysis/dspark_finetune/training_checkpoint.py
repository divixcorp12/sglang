"""Checkpoints of a training run, and the record of what the run was made from.

A checkpoint is the directory `<run_dir>/checkpoints/step-<8 digits>/`. It is written under the sibling name
`.step-<8 digits>.partial` and renamed once, so a directory with the final name is complete and the temporary name is
never read. It holds three files and no routed expert, embedding, output head or frozen tensor:

- `weights.safetensors`: the chosen groups' tensors under their cache names.
- `optimizer.safetensors`: the AdamW state, as `<cache name>/exp_avg`, `<cache name>/exp_avg_sq` and
  `<cache name>/step`. A tensor that has had no gradient yet has no entry.
- `checkpoint.json`: `format_version`, `step` (training steps done), `sampling_position` (index of the next anchor in
  the sampling stream), `schedule` (the learning-rate schedule settings) and `record`.

The record holds what decides the weights a run produces:

- `cache_sha256`: digest of the dense cache's manifest.
- `captures`: one entry per capture directory, in argument order, holding the digests the caller took of it: of its
  prompt list, and of the ordered ids and `meta.json` digests of its fit sessions and of its dev sessions.
- `groups`: the trained weight groups.
- `settings`: every training setting that changes the result.
- `device_type`: `cpu` or `cuda`.

Paths, logging, checkpoint and dev intervals and memory budgets are left out: they do not change the weights.
"""

import json
import os
import re
import shutil
from pathlib import Path
from typing import NamedTuple, Optional

from dense_cache import DenseCache
from safetensors.torch import load_file, save_file
from weight_groups import group_names

FORMAT_VERSION = 1
CHECKPOINTS_DIR = "checkpoints"
CHECKPOINT_FILE = "checkpoint.json"
WEIGHTS_FILE = "weights.safetensors"
OPTIMIZER_FILE = "optimizer.safetensors"

_STEP_DIR = re.compile(r"step-\d{8}")


class CheckpointError(ValueError):
    pass


class Checkpoint(NamedTuple):
    path: Path
    step: int
    sampling_position: int
    schedule: dict
    record: dict
    weights: dict


def write_json(*, path, value) -> None:
    """Write value to path so that a reader sees the old file or the whole new one."""
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1))
    os.replace(partial, path)


def provenance_record(*, cache_sha256: str, captures: list, groups, settings: dict, device_type: str) -> dict:
    record = {
        "cache_sha256": cache_sha256,
        "captures": captures,
        "groups": groups,
        "settings": settings,
        "device_type": device_type,
    }
    # Through JSON, so that a record compares equal to the one read back from a file.
    return json.loads(json.dumps(record))


def _first_difference(recorded, current, field: str) -> Optional[tuple]:
    if isinstance(recorded, dict) and isinstance(current, dict):
        for key in {**recorded, **current}:
            found = _first_difference(
                recorded.get(key, "absent"), current.get(key, "absent"), f"{field}.{key}" if field else key
            )
            if found:
                return found
        return None
    if isinstance(recorded, list) and isinstance(current, list) and len(recorded) == len(current):
        if all(isinstance(entry, dict) for entry in recorded + current):
            for position, (old, new) in enumerate(zip(recorded, current)):
                if found := _first_difference(old, new, f"{field}[{position}]"):
                    return found
            return None
    return None if recorded == current else (field, recorded, current)


def check_record(*, recorded: dict, current: dict) -> None:
    """Refuse a run whose record differs from the recorded one, naming the first differing field."""
    if found := _first_difference(recorded, current, ""):
        field, old, new = found
        raise CheckpointError(f"{field} differs: recorded {old!r}, this run has {new!r}")


def _to_file(tensors: dict, path: Path) -> None:
    save_file({name: value.detach().cpu().contiguous() for name, value in tensors.items()}, path)


def save_checkpoint(
    *, run_dir, step: int, sampling_position: int, weights: dict, optimizer_state: dict, schedule: dict, record: dict
) -> Path:
    directory = Path(run_dir) / CHECKPOINTS_DIR
    path = directory / f"step-{step:08d}"
    if path.exists():
        raise CheckpointError(f"checkpoint {path} already exists")
    partial = directory / f".{path.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)

    _to_file(weights, partial / WEIGHTS_FILE)
    moments = {f"{name}/{key}": value for name, state in optimizer_state.items() for key, value in state.items()}
    _to_file(moments, partial / OPTIMIZER_FILE)
    header = {
        "format_version": FORMAT_VERSION,
        "step": step,
        "sampling_position": sampling_position,
        "schedule": schedule,
        "record": record,
    }
    write_json(path=partial / CHECKPOINT_FILE, value=header)
    os.rename(partial, path)
    return path


def latest_checkpoint(run_dir) -> Optional[Path]:
    directory = Path(run_dir) / CHECKPOINTS_DIR
    if not directory.is_dir():
        return None
    # The names have a fixed width, so the last name is the highest step.
    return max((entry for entry in directory.iterdir() if _STEP_DIR.fullmatch(entry.name)), default=None)


def _check_weights(*, path: Path, weights: dict, groups: list, cache: DenseCache) -> None:
    expected = group_names(model=cache.model, groups=groups)
    if missing := sorted(set(expected) - set(weights)):
        raise CheckpointError(f"checkpoint {path} has missing tensors for its groups: {', '.join(missing)}")
    if unexpected := sorted(set(weights) - set(expected)):
        raise CheckpointError(f"checkpoint {path} has unexpected tensors for its groups: {', '.join(unexpected)}")
    for name in expected:
        shape, cached = list(weights[name].shape), cache.manifest["tensors"][name]["shape"]
        if shape != cached:
            raise CheckpointError(f"checkpoint {path}: tensor {name} has shape {shape}, the cache has {cached}")


def open_checkpoint(path, *, cache: DenseCache) -> Checkpoint:
    """Read a checkpoint's header and weights, refusing one that was not made from this cache."""
    path = Path(path)
    try:
        header = json.loads((path / CHECKPOINT_FILE).read_text())
    except FileNotFoundError:
        raise CheckpointError(f"{path} is not a checkpoint: it has no {CHECKPOINT_FILE}") from None
    if header.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format_version {header.get('format_version')}, this reader reads {FORMAT_VERSION}"
        )
    record = header["record"]
    if record["cache_sha256"] != cache.manifest_sha256:
        raise CheckpointError(
            f"checkpoint {path}: cache_sha256 is {record['cache_sha256']}, "
            f"the manifest of {cache.path} has {cache.manifest_sha256}"
        )
    weights = load_file(path / WEIGHTS_FILE)
    _check_weights(path=path, weights=weights, groups=record["groups"], cache=cache)
    return Checkpoint(
        path=path,
        step=header["step"],
        sampling_position=header["sampling_position"],
        schedule=header["schedule"],
        record=record,
        weights=weights,
    )


def load_optimizer_state(path) -> dict:
    state = {}
    for key, value in load_file(Path(path) / OPTIMIZER_FILE).items():
        name, _, moment = key.rpartition("/")
        state.setdefault(name, {})[moment] = value
    return state
