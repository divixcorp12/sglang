"""A draft directory that differs from its source in chosen tensors only: copy, overwrite, verify from disk.

A draft directory holds safetensors shards (named by model.safetensors.index.json, or every top-level
*.safetensors file without an index), the index, config.json and any other file. An export of it keeps every
file under its name. Only the byte ranges of written tensors differ: their names, dtypes, shapes and offsets,
and with them the shard headers, are the source's. REPORT_FILE belongs to one export and is not copied.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import torch
from dense_cache import cache_name, check_out, tensor_sha256
from safetensors import safe_open

from sglang.srt.layers.moe.exl3_expert_layout import read_safetensors_header

REPORT_FILE = "export-report.json"
_INDEX_FILE = "model.safetensors.index.json"
_CHUNK_BYTES = 1 << 22
_DTYPES = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}


class VerificationError(RuntimeError):
    """A tensor or file of a draft directory that is not what it has to be, by name."""


class _Span(NamedTuple):
    path: Path
    begin: int
    nbytes: int
    dtype: str
    shape: tuple


def copy_draft(*, source: Path, out: Path) -> None:
    """Copy every file of source to the new directory out, the content of symlinks included."""
    source, out = Path(source), Path(out)
    check_out(out=out, sources=(source,))

    def earlier_report(directory, names):
        return [REPORT_FILE] if Path(directory) == source and REPORT_FILE in names else []

    # copyfile leaves the modes behind: a read-only source file must still be writable in the copy.
    shutil.copytree(source, out, ignore=earlier_report, copy_function=shutil.copyfile)


def _shards(directory: Path) -> list:
    index = directory / _INDEX_FILE
    if index.exists():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return sorted(path.name for path in directory.glob("*.safetensors"))


def _shard_spans(path: Path) -> dict:
    data_start, header = read_safetensors_header(str(path))
    spans = {}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        spans[name] = _Span(path, data_start + begin, end - begin, entry["dtype"], tuple(entry["shape"]))
    return spans


def _spans(directory: Path) -> dict:
    spans = {}
    for shard in _shards(directory):
        spans.update(_shard_spans(directory / shard))
    return spans


def read_source_tensor(*, draft_dir, name: str) -> torch.Tensor:
    span = _spans(Path(draft_dir)).get(name)
    if span is None:
        raise VerificationError(f"{draft_dir} holds no tensor {name}")
    with safe_open(span.path, framework="pt") as handle:
        return handle.get_tensor(name)


def overwrite_tensors(*, draft_dir, tensors: dict) -> dict:
    """Write the tensors over their byte ranges, and return the sha256 of the intended bytes by name.

    Every tensor is checked against its shard header before the first byte is written.
    """
    spans = _spans(Path(draft_dir))
    for name, tensor in tensors.items():
        if name not in spans:
            raise VerificationError(f"{draft_dir} holds no tensor {name}")
        found = (_DTYPES.get(tensor.dtype, str(tensor.dtype)), tuple(tensor.shape))
        expected = (spans[name].dtype, spans[name].shape)
        if found != expected:
            raise VerificationError(f"tensor {name} is stored as {expected}, not {found}")

    written = {}
    for name, tensor in tensors.items():
        tensor = tensor.detach().cpu().contiguous()
        with open(spans[name].path, "r+b") as handle:
            handle.seek(spans[name].begin)
            handle.write(tensor.reshape(-1).view(torch.uint8).numpy())
        written[name] = tensor_sha256(tensor)
    return written


def _sha256(path: Path, *, begin: int = 0, nbytes: int = -1) -> str:
    """The digest of nbytes of a file from begin, or of all that follows begin when nbytes is negative."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        handle.seek(begin)
        while nbytes:
            chunk = handle.read(_CHUNK_BYTES if nbytes < 0 else min(nbytes, _CHUNK_BYTES))
            if not chunk:
                break
            digest.update(chunk)
            nbytes -= len(chunk)
    return digest.hexdigest()


def _files(directory: Path) -> set:
    return {
        (Path(parent) / name).relative_to(directory).as_posix()
        for parent, _, names in os.walk(directory, followlinks=True)
        for name in names
    }


def verify_draft(*, source, out, written: dict) -> dict:
    """Read out back and compare it with source, except that a written tensor must have its written digest.

    A routed expert is compared with the source even when it is named in written. Returns the number of
    tensors found equal to the source, and of the routed-expert tensors among them.
    """
    source, out = Path(source), Path(out)
    expected_files, found_files = _files(source) - {REPORT_FILE}, _files(out)
    if expected_files != found_files:
        raise VerificationError(
            f"missing files: {sorted(expected_files - found_files)}; "
            f"extra files: {sorted(found_files - expected_files)}"
        )

    shards = set(_shards(source))
    for relative in sorted(expected_files - shards):
        if _sha256(out / relative) != _sha256(source / relative):
            raise VerificationError(f"file {relative} differs from the source")

    copied, routed_experts, unseen = 0, 0, set(written)
    for shard in sorted(shards):
        spans = _shard_spans(source / shard)
        # The header is everything before the first tensor's bytes.
        header_bytes = read_safetensors_header(str(source / shard))[0]
        if (out / shard).stat().st_size != (source / shard).stat().st_size or _sha256(
            out / shard, nbytes=header_bytes
        ) != _sha256(source / shard, nbytes=header_bytes):
            raise VerificationError(f"the size or header of {shard} differs from the source")
        for name, span in spans.items():
            routed = ".mlp.experts." in (cache_name(name) or "")
            digest = _sha256(out / shard, begin=span.begin, nbytes=span.nbytes)
            unseen.discard(name)
            if name in written and not routed:
                if digest != written[name]:
                    raise VerificationError(f"written tensor {name} does not hold the intended bytes")
                continue
            if digest != _sha256(source / shard, begin=span.begin, nbytes=span.nbytes):
                raise VerificationError(f"tensor {name} differs from the source")
            copied += 1
            routed_experts += routed
    if unseen:
        raise VerificationError(f"written tensors that no shard holds: {sorted(unseen)}")
    return {"copied_tensors": copied, "routed_expert_tensors": routed_experts}
