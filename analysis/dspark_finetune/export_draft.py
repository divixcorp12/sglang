"""Write a new draft directory from the source draft of a dense cache and a training checkpoint.

The tensors of the checkpoint's recorded groups are written in the source's form (see export_tensors), whether or not
their values moved; every other byte is the source's. EXL3 matrices are calibrated on fit sessions only.

The export is built in `<out>.partial` and renamed to --out once it has been read back and verified. A failed export
leaves `<out>.partial`, which the next run refuses. It holds `export-report.json`:

- `tensors`: one entry per written tensor or EXL3 matrix, each wo_a slice on its own (see export_tensors).
- `checkpoint`: its `step` and `record`.
- `source`: the source draft's `path` and `config_sha256`.
- `cache_sha256`: the digest of the cache's manifest.
- `calibration`: null without an EXL3 matrix, else the `anchors` used, the `limit`, the permutation `seed` and, per
  capture directory, its `path`, prompt-list digest and fit and dev session digests.
- `verified`: `copied_tensors`, the tensors found equal to the source, and `routed_expert_tensors` among them.

Exit 0: --out is written and verified; 1: verification failed; 2: an input was refused.
"""

import argparse
import math
import os
import sys
from pathlib import Path

import torch
from calibration import CALIBRATION_SEED, CalibrationError, calibration_indices, collect_hessians
from capture_reader import SessionError
from command_inputs import check_new_output, device_or_refuse, refusing_os_errors
from dense_cache import CacheError, check_source_draft, open_cache
from dev_report import DEFAULT_EXPERT_BUDGET_GB
from draft_files import (
    REPORT_FILE,
    VerificationError,
    copy_draft,
    overwrite_tensors,
    read_source_tensor,
    verify_draft,
)
from expert_provider import CachedExperts
from export_tensors import ExportError, encode_exl3, encode_plain, load_quantizers, source_bits
from offline_drafter import OfflineDrafter
from training_batches import AnchorList, build_batch
from training_checkpoint import CheckpointError, open_checkpoint, write_json
from training_data import read_training_data
from verify_inputs import InputRefused
from weight_groups import group_names

DEFAULT_CALIBRATION_ANCHORS = 4096
_BATCH_ANCHORS = 8


def _partial(out: Path) -> Path:
    return out.with_name(out.name + ".partial")


def _check_paths(*, out: Path, draft_dir, cache_path, checkpoint_path, capture_dirs) -> None:
    sources = tuple(Path(source) for source in (draft_dir, cache_path, checkpoint_path, *capture_dirs))
    check_new_output(out=out, sources=sources)
    check_new_output(out=_partial(out), sources=sources)


def _exl3_names(*, cache, checkpoint) -> list[str]:
    names = group_names(model=cache.model, groups=checkpoint.record["groups"])
    return [name for name in names if cache.layout(name) == "in_out"]


def _source_bit_rates(*, draft_dir, cache, names) -> dict[str, int]:
    rates = {}
    for name in names:
        trellis = f"{cache.manifest['tensors'][name]['source_name']}.trellis"
        try:
            rates[name] = source_bits(read_source_tensor(draft_dir=draft_dir, name=trellis).shape)
        except VerificationError as error:
            raise ExportError(str(error)) from error
    return rates


def _calibrate(*, cache, checkpoint, capture_dirs, names, device, calibration_anchors, expert_budget_bytes) -> tuple:
    """The input Hessians of the trained drafter by name, and the report's calibration sample."""
    data = read_training_data(capture_dirs=capture_dirs, cache=cache, require="fit")
    anchors = AnchorList(data.fit)
    indices = calibration_indices(count=len(anchors), limit=calibration_anchors)
    try:
        experts = CachedExperts(cache=cache, device=device, budget_bytes=expert_budget_bytes)
    except ValueError as error:
        raise ExportError(str(error)) from error
    drafter = OfflineDrafter(cache=cache, experts=experts, device=device, fp8_key_store=True)
    trainable = drafter.trainable_tensors()
    with torch.no_grad():
        for name, value in checkpoint.weights.items():
            trainable[name].copy_(value)

    batches = (
        build_batch(anchors=[anchors[i] for i in indices[start : start + _BATCH_ANCHORS]], device=device)
        for start in range(0, len(indices), _BATCH_ANCHORS)
    )
    hessians = collect_hessians(drafter=drafter, names=names, batches=batches)
    captures = zip(capture_dirs, data.captures)
    sample = {
        "anchors": len(indices),
        "limit": calibration_anchors,
        "seed": CALIBRATION_SEED,
        "captures": [{"path": str(Path(path).resolve()), **digests} for path, digests in captures],
    }
    return hessians, sample


@refusing_os_errors()
def export_draft(
    *,
    draft_dir,
    cache_path,
    checkpoint_path,
    capture_dirs,
    out,
    device,
    calibration_anchors: int,
    expert_budget_bytes: int,
    quantizers,
) -> Path:
    """Write and verify the new draft directory out; quantizers maps each source bit rate to its quantizer."""
    draft_dir, out = Path(draft_dir), Path(out)
    _check_paths(
        out=out,
        draft_dir=draft_dir,
        cache_path=cache_path,
        checkpoint_path=checkpoint_path,
        capture_dirs=capture_dirs,
    )
    if calibration_anchors < 1:
        raise ExportError(f"calibration needs at least one anchor, not {calibration_anchors}")
    cache = open_cache(cache_path, check_digests=True)
    checkpoint = open_checkpoint(checkpoint_path, cache=cache)
    check_source_draft(draft_dir=draft_dir, cache=cache)
    for name, value in checkpoint.weights.items():
        if not torch.isfinite(value).all():
            raise ExportError(f"checkpoint tensor {name} holds a value that is not finite")

    names = group_names(model=cache.model, groups=checkpoint.record["groups"])
    exl3_names = _exl3_names(cache=cache, checkpoint=checkpoint)
    bit_rates = _source_bit_rates(draft_dir=draft_dir, cache=cache, names=exl3_names)
    if missing := sorted(set(bit_rates.values()) - set(quantizers or {})):
        raise ExportError(f"no quantizer for the source bit rates {missing}")

    hessians, sample = {}, None
    if exl3_names:
        hessians, sample = _calibrate(
            cache=cache,
            checkpoint=checkpoint,
            capture_dirs=capture_dirs,
            names=exl3_names,
            device=device,
            calibration_anchors=calibration_anchors,
            expert_budget_bytes=expert_budget_bytes,
        )

    partial = _partial(out)
    copy_draft(source=draft_dir, out=partial)
    written, entries = {}, []
    for name in names:
        trained = checkpoint.weights[name]
        if name in bit_rates:
            encoded = encode_exl3(
                name=name,
                trained=trained,
                hessian=hessians[name],
                cache=cache,
                draft_dir=draft_dir,
                quantize=quantizers[bit_rates[name]],
            )
        else:
            encoded = encode_plain(name=name, trained=trained, cache=cache)
        written.update(overwrite_tensors(draft_dir=partial, tensors=encoded.tensors))
        entries.append(encoded.entry)

    verified = verify_draft(source=draft_dir, out=partial, written=written)
    report = {
        "tensors": entries,
        "checkpoint": {"step": checkpoint.step, "record": checkpoint.record},
        "source": {"path": str(draft_dir.resolve()), "config_sha256": cache.manifest["draft_config_sha256"]},
        "cache_sha256": cache.manifest_sha256,
        "calibration": sample,
        "verified": verified,
    }
    write_json(path=partial / REPORT_FILE, value=report)
    os.rename(partial, out)
    return out


@refusing_os_errors()
def _run(args) -> None:
    # Everything up to export_draft reads only headers and the checkpoint.
    _check_paths(
        out=args.out,
        draft_dir=args.draft_dir,
        cache_path=args.cache,
        checkpoint_path=args.checkpoint,
        capture_dirs=args.capture_dir,
    )
    device = device_or_refuse(args.device)
    if not math.isfinite(args.expert_budget_gb * (1 << 30)):
        raise ExportError(f"--expert-budget-gb {args.expert_budget_gb} is not a finite number of bytes")
    cache = open_cache(args.cache)
    checkpoint = open_checkpoint(args.checkpoint, cache=cache)
    exl3_names = _exl3_names(cache=cache, checkpoint=checkpoint)
    if not exl3_names and args.exllamav3_dir is not None:
        raise ExportError("--exllamav3-dir is given, but the checkpoint's groups hold no EXL3 matrix")

    quantizers = {}
    if exl3_names:
        if args.exllamav3_dir is None:
            raise ExportError(f"--exllamav3-dir is required: the checkpoint trained the EXL3 matrix {exl3_names[0]}")
        if not args.exllamav3_dir.is_dir():
            raise ExportError(f"--exllamav3-dir {args.exllamav3_dir} is not a directory")
        rates = _source_bit_rates(draft_dir=args.draft_dir, cache=cache, names=exl3_names)
        try:
            quantizers = load_quantizers(exllamav3_dir=args.exllamav3_dir, bits=set(rates.values()), device=device)
        except ImportError as error:
            raise ExportError(f"--exllamav3-dir {args.exllamav3_dir} is not a usable checkout: {error}") from error
    export_draft(
        draft_dir=args.draft_dir,
        cache_path=args.cache,
        checkpoint_path=args.checkpoint,
        capture_dirs=args.capture_dir,
        out=args.out,
        device=device,
        calibration_anchors=args.calibration_anchors,
        expert_budget_bytes=int(args.expert_budget_gb * (1 << 30)),
        quantizers=quantizers,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export a training checkpoint as a new DSPARK draft directory.")
    parser.add_argument("--draft-dir", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--capture-dir", required=True, action="append", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--exllamav3-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--calibration-anchors", type=int, default=DEFAULT_CALIBRATION_ANCHORS)
    parser.add_argument("--expert-budget-gb", type=float, default=DEFAULT_EXPERT_BUDGET_GB)
    args = parser.parse_args(argv)
    try:
        _run(args)
    except VerificationError as e:
        print(f"verification failed: {e}", file=sys.stderr)
        return 1
    except (CacheError, CalibrationError, CheckpointError, ExportError, InputRefused, SessionError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
