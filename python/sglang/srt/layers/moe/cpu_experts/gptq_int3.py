"""Lossless GPTQ INT3 -> BesTLA planes for the typed CPU expert kernel.

This adapter accepts canonical, unshuffled GPTQ group128 symmetric tensors only. It never
requantizes, changes scale signs, writes a checkpoint, or enables a GPU serving backend.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import mmap
import os
import struct
import threading
from concurrent.futures import Executor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional

import msgspec
import torch

from sglang.srt.layers.moe.cpu_experts.trait import CpuExpertLayerSpec

SLAB_NAMES = ("w13_low2", "w13_high1", "w13_scales", "w2_low2", "w2_high1", "w2_scales")
POLICY = {
    "quant_method": "gptq",
    "bits": 3,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
}


@dataclass(frozen=True)
class Projection:
    low2: torch.Tensor
    high1: torch.Tensor
    scales: torch.Tensor


def _unpack(words: torch.Tensor, count: int, dim: int) -> torch.Tensor:
    """Canonical 32 codes in 3 words, including joins at codes10 and21."""
    w = words.to(torch.int64).bitwise_and(0xFFFFFFFF).movedim(dim, -1)
    pos = torch.arange(count, dtype=torch.int64) * 3
    index, shift = pos // 32, pos % 32
    # A padded zero word makes the final non-crossing read safe.
    padded = torch.cat((w, torch.zeros_like(w[..., :1])), dim=-1)
    code = (padded[..., index] >> shift) | (padded[..., index + 1] << (32 - shift))
    return (code & 7).to(torch.uint8).movedim(-1, dim)


def prepare_projection(
    tensors: Mapping[str, torch.Tensor],
    *,
    bits: int = 3,
    group_size: int = 128,
    symmetric: bool = True,
    desc_act: bool = False,
    repack: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
) -> Projection:
    """Validate policy and exact QDQ, then repack integer bits without rounding scales.

    Tensor names are local projection names, not checkpoint paths. Ownership/hash validation
    remains the checkpoint reader's responsibility; no inference from a filename is made here.
    """
    if (
        type(bits) is not int
        or type(group_size) is not int
        or bits != 3
        or group_size != 128
        or symmetric is not True
        or desc_act is not False
    ):
        raise ValueError("requires canonical symmetric INT3/group128 without act-order")
    if set(tensors) != {"qweight", "qzeros", "scales", "g_idx"}:
        raise ValueError("requires exactly qweight/qzeros/scales/g_idx")
    q, z, s, g = (tensors[n] for n in ("qweight", "qzeros", "scales", "g_idx"))
    for t in (q, z, s, g):
        if t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError("canonical tensors must be contiguous CPU tensors")
    if (
        q.dtype != torch.int32
        or z.dtype != torch.int32
        or g.dtype != torch.int32
        or s.dtype != torch.float16
    ):
        raise ValueError("requires int32 packed tensors/groups and FP16 scales")
    if q.ndim != 2 or s.ndim != 2 or g.ndim != 1 or z.ndim != 2:
        raise ValueError("invalid canonical ranks")
    k, n = g.numel(), q.shape[1]
    if not k or not n or k % 128 or n % 128 or q.shape != (k // 32 * 3, n):
        raise ValueError("invalid projection dimensions")
    if s.shape != (k // 128, n) or z.shape != (k // 128, n // 32 * 3):
        raise ValueError("invalid group scale/zero shapes")
    if not torch.equal(g, torch.arange(k, dtype=torch.int32) // 128):
        raise ValueError("g_idx must be contiguous group128 without permutations")
    if not bool(torch.isfinite(s).all()) or bool((s == 0).any()):
        raise ValueError("scales must be finite nonzero FP16; signed scales are valid")
    if not bool((_unpack(z, n, 1) == 3).all()):
        raise ValueError("symmetric INT3 requires packed zero3 plus GPTQ offset1")
    # All codes must have finite FP16 QDQ, even if a particular code is absent from this projection. Code -4 has the
    # largest magnitude, the float product is exact and rounding to FP16 is monotone, so it bounds every code.
    if not bool(torch.isfinite((s.float() * -4).half()).all()):
        raise ValueError("FP16 QDQ overflows")
    if repack is not None:
        # A native repacking of the same bits (GptqInt3Moe.adapt), held equal to the reference below by the tests.
        low, high = torch.empty((n, k // 4), dtype=torch.uint8), torch.empty((n, k // 8), dtype=torch.uint8)
        repack(q, low, high)
        return Projection(low, high, s.t().contiguous())
    code = _unpack(q, k, 0).t().contiguous()
    flat = code.flatten().to(torch.int16)
    low = ((flat.reshape(-1, 4) & 3) << torch.arange(0, 8, 2)).sum(-1).to(torch.uint8)
    high = ((flat.reshape(-1, 8) >> 2) << torch.arange(8)).sum(-1).to(torch.uint8)
    return Projection(
        low.reshape(n, k // 4), high.reshape(n, k // 8), s.t().contiguous()
    )


def prepare_expert(
    gate: Projection, up: Projection, down: Projection
) -> dict[str, torch.Tensor]:
    """One expert's six row tensors; concatenate only, with independent storage."""
    i, h4 = gate.low2.shape
    if up.low2.shape != (i, h4) or down.low2.shape != (h4 * 4, i // 4):
        raise ValueError("gate/up/down projection dimensions disagree")
    # Check all planes as callers can construct Projection directly.
    for p, n, k in ((gate, i, h4 * 4), (up, i, h4 * 4), (down, h4 * 4, i)):
        if k % 128 or n % 128:
            raise ValueError("projection dimensions must be multiples of128")
        for t, shape, dtype in (
            (p.low2, (n, k // 4), torch.uint8),
            (p.high1, (n, k // 8), torch.uint8),
            (p.scales, (n, k // 128), torch.float16),
        ):
            if (
                t.shape != shape
                or t.dtype != dtype
                or t.device.type != "cpu"
                or not t.is_contiguous()
            ):
                raise ValueError("invalid projection plane")
        if not bool(torch.isfinite(p.scales).all()) or bool((p.scales == 0).any()):
            raise ValueError("invalid scales")
    return dict(
        zip(
            SLAB_NAMES,
            (
                torch.cat((gate.low2, up.low2)),
                torch.cat((gate.high1, up.high1)),
                torch.cat((gate.scales, up.scales)),
                down.low2.clone(),
                down.high1.clone(),
                down.scales.clone(),
            ),
        )
    )


_PAGE_BYTES = 4096


def _page_buffer(size: int) -> mmap.mmap:
    """Anonymous memory of ``size`` rounded up to whole pages: page-aligned, as O_DIRECT reads require."""
    return mmap.mmap(-1, max(_PAGE_BYTES, -(-size // _PAGE_BYTES) * _PAGE_BYTES))


def _open_direct(path: Path) -> int:
    """Opens ``path`` for reading, with O_DIRECT where the filesystem takes it.

    A miss then re-reads its file from the drive instead of keeping a second copy of every expert in the page cache
    next to the slots.
    """
    try:
        return os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECT)
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise
        return os.open(path, os.O_RDONLY | os.O_CLOEXEC)


def _identity(st: os.stat_result) -> tuple[int, int, int, int]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _read_until(fd: int, view: memoryview, read: int, end: int) -> int:
    """Reads the file from ``read``, a page boundary, into the same offsets of ``view`` until the bytes before
    ``end`` are there, and returns where it stopped: ``end`` rounded up to a page, or the file's end."""
    stop = min(len(view), -(-end // _PAGE_BYTES) * _PAGE_BYTES)
    while read < end:
        # Every read but the file's last returns whole pages, so the next offset stays page-aligned.
        count = os.preadv(fd, [view[read:stop]], read)
        if count <= 0 or (read + count < end and count % _PAGE_BYTES):
            raise OSError("short read of an expert payload")
        read += count
    return read


def _read_whole(path: Path, buffer: mmap.mmap) -> tuple[int, tuple[int, int, int, int]]:
    """Reads the file at ``path`` into ``buffer`` and returns its size and identity (device, inode, size, mtime).

    The identity comes from the descriptor that was read.
    """
    fd = _open_direct(path)
    try:
        st = os.fstat(fd)
        if st.st_size > len(buffer):
            raise ValueError("expert payload SHA/size mismatch")
        _read_until(fd, memoryview(buffer), 0, st.st_size)
        return st.st_size, _identity(st)
    finally:
        os.close(fd)


class _StoredProjection(msgspec.Struct, frozen=True):
    """Where a payload keeps one projection's tensors, as byte offsets into the file."""

    name: str
    codes: int
    # [in_features // 32 * 3, out_features], int32 words.
    codes_shape: tuple[int, int]
    scales: int
    # [in_features // 128, out_features], float16.
    scales_shape: tuple[int, int]


class _ValidatedPayload(msgspec.Struct, frozen=True):
    """A payload that passed every check of ``ExportedExperts.load``, as a reload of it needs it."""

    path: Path
    # (device, inode, size, mtime) of the file that was checked.
    identity: tuple[int, int, int, int]
    # In the file's order.
    projections: tuple[_StoredProjection, ...]


def _stored_projections(raw: bytes, prefix: str) -> tuple[_StoredProjection, ...]:
    """Where a safetensors payload keeps the three projections named under ``prefix``, in the file's order."""
    (header_size,) = struct.unpack_from("<Q", raw, 0)
    base = 8 + header_size
    header = json.loads(raw[8:base])

    def stored(name: str) -> _StoredProjection:
        codes, scales = header[prefix + name + ".qweight"], header[prefix + name + ".scales"]
        return _StoredProjection(
            name=name,
            codes=base + codes["data_offsets"][0],
            codes_shape=tuple(codes["shape"]),
            scales=base + scales["data_offsets"][0],
            scales_shape=tuple(scales["shape"]),
        )

    return tuple(sorted((stored(name) for name in ("gate_proj", "up_proj", "down_proj")), key=lambda p: p.codes))


# Ranges of output rows a pooled repack cuts each projection into. Measured on a Xeon 8280 with 16 pool threads at
# MiMo V2.6 Pro's shapes: an expert's repack takes 4.2 ms whole, 2.1 ms in 2 ranges, 1.3 ms in 4 and 1.3 ms in 6.
_REPACK_PARTS = 4


def _read_repacked(
    fd: int,
    buffer: mmap.mmap,
    size: int,
    projections: tuple[_StoredProjection, ...],
    repack: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    planes: Mapping[str, torch.Tensor],
    pool: Optional[Executor] = None,
) -> None:
    """Reads a validated payload of ``size`` bytes from ``fd`` into ``buffer`` and writes ``prepare_expert``'s six
    planes of it into ``planes``.

    Each projection is repacked as soon as its codes are read, while the read goes on, so the repack adds little to
    the read's time. Output rows are written independently: with ``pool``, each projection is cut into
    ``_REPACK_PARTS`` ranges of them, which run on its threads.
    """
    view = memoryview(buffer)
    intermediate = planes["w13_low2"].shape[0] // 2
    targets = {
        name: (planes["w13_low2"][rows], planes["w13_high1"][rows], planes["w13_scales"][rows])
        for name, rows in (("gate_proj", slice(0, intermediate)), ("up_proj", slice(intermediate, 2 * intermediate)))
    }
    targets["down_proj"] = (planes["w2_low2"], planes["w2_high1"], planes["w2_scales"])

    def tensor_at(dtype: torch.dtype, at: int, shape: tuple[int, int]) -> torch.Tensor:
        return torch.frombuffer(buffer, dtype=dtype, count=math.prod(shape), offset=at).view(shape)

    def write(codes: torch.Tensor, low: torch.Tensor, high: torch.Tensor, rows: slice) -> None:
        repack(codes[:, rows], low[rows], high[rows])

    parts = 1 if pool is None else _REPACK_PARTS
    # Every view and range is made before the first is handed out: a torch call gives up the GIL, and between two
    # reads this thread would wait for it behind the pool's threads while the drive sits idle.
    handouts = []
    for projection in projections:
        low, high, _ = targets[projection.name]
        codes = tensor_at(torch.int32, projection.codes, projection.codes_shape)
        ranges = [slice(part * len(low) // parts, (part + 1) * len(low) // parts) for part in range(parts)]
        handouts.append((projection.codes + codes.numel() * codes.element_size(), codes, low, high, ranges))
    pending = []
    read = 0
    try:
        # In the file's order, so that each projection's codes are whole as early as the drive delivers them.
        for end, codes, low, high, ranges in handouts:
            read = _read_until(fd, view, read, end)
            for rows in ranges:
                if pool is None:
                    write(codes, low, high, rows)
                else:
                    pending.append(pool.submit(write, codes, low, high, rows))
        _read_until(fd, view, read, size)
        for projection in projections:
            scales = tensor_at(torch.float16, projection.scales, projection.scales_shape)
            targets[projection.name][2].copy_(scales.t())
    finally:
        # Also when a read fails: the pooled ranges read ``buffer``, which this thread uses again.
        wait(pending)
    for job in pending:
        job.result()


class ExportedExperts:
    """A sealed export's expert reader whose manifest is verified once, at construction.

    The manifest bytes must hash to the caller's trusted SHA and declare a completed export with exactly ``POLICY``.
    Each ``load`` then binds one payload to its manifest entry (size and SHA of the same bytes safetensors decodes),
    its owner keys and the export root. Nothing from the checkpoint is executed or modified.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        expected_manifest_sha256: str,
        repack: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
        repack_pool: Optional[Executor] = None,
    ):
        self.root = Path(root).resolve()
        self.repack = repack
        # Repacks a reloaded expert's projections, in ranges of rows, while the loading thread reads on
        # (``load_into``). Its threads must not be the ones that call ``load_into``: a caller waits for them.
        self.repack_pool = repack_pool
        raw = self._read("export-manifest.json")
        if hashlib.sha256(raw).hexdigest() != expected_manifest_sha256:
            raise ValueError("export manifest SHA mismatch")
        manifest = json.loads(raw)
        if (
            manifest.get("status") != "completed"
            or manifest.get("format") != "mimo-hybrid-gptq-v1"
            or manifest.get("expert_policy") != POLICY
            or any(
                type(manifest["expert_policy"][k]) is not type(v)
                for k, v in POLICY.items()
            )
        ):
            raise ValueError("export manifest policy/format/status mismatch")
        self.files: dict = manifest["files"]
        # Payloads whose SHA matched, by the identity of the file that was hashed (``_read_identified``).
        self._verified: dict[str, tuple[int, int, int, int]] = {}
        # Payloads that also passed every policy and shape check of ``load``, as ``load_into`` rereads them.
        self._validated: dict[str, _ValidatedPayload] = {}
        # Each loader thread's reusable read buffer.
        self._buffers = threading.local()

    def _read(self, relative: str) -> bytes:
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError("export path escapes root")
        return path.read_bytes()

    def _read_identified(self, relative: str) -> tuple[bytes, Path, tuple[int, int, int, int]]:
        """The payload, the resolved path of the file it came from and that file's identity (device, inode, size,
        mtime), taken from the open file."""
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError("export path escapes root")
        buffer = self._buffer(self.files[relative]["bytes"])
        size, identity = _read_whole(path, buffer)
        return buffer[:size], path, identity

    def load(self, layer: int, expert: int) -> dict[str, torch.Tensor]:
        from safetensors.torch import load

        if (
            type(layer) is not int
            or type(expert) is not int
            or not 1 <= layer <= 69
            or not 0 <= expert < 288
        ):
            raise ValueError("invalid expert owner")
        relative = f"experts/layer-{layer:02d}/expert-{expert:03d}/weights.safetensors"
        entry = self.files[relative]
        raw, path, identity = self._read_identified(relative)
        if len(raw) != entry["bytes"]:
            raise ValueError("expert payload SHA/size mismatch")
        # The SHA (~30 ms per expert) is checked on a file's first read; a cache eviction rereads the same file, which
        # is hashed again only if its identity changed. The sealed export is never rewritten in place.
        if self._verified.get(relative) != identity:
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("expert payload SHA/size mismatch")
            self._verified[relative] = identity
        tensors = load(raw)
        prefix = f"model.layers.{layer}.mlp.experts.{expert}."
        names = ("gate_proj", "up_proj", "down_proj")
        fields = ("qweight", "qzeros", "scales", "g_idx")
        if set(tensors) != {prefix + n + "." + f for n in names for f in fields}:
            raise ValueError("expert tensor ownership/key mismatch")
        row = prepare_expert(
            *(
                prepare_projection(
                    {f: tensors[prefix + n + "." + f] for f in fields}, repack=self.repack
                )
                for n in names
            )
        )
        self._validated[relative] = _ValidatedPayload(
            path=path, identity=identity, projections=_stored_projections(raw, prefix)
        )
        return row

    def load_into(self, layer: int, expert: int, planes: Mapping[str, torch.Tensor]) -> None:
        """Writes ``load(layer, expert)``'s six planes into ``planes``, one cache slot's views of the six slabs.

        A payload's first read goes through ``load`` and all of its checks. A later read of the same file (same
        identity, so the same bytes) repacks straight into ``planes`` while it reads (``_reload_into``), without the
        SHA, the policy checks, the header or intermediate tensors: the bytes are ``load``'s.
        """
        relative = f"experts/layer-{layer:02d}/expert-{expert:03d}/weights.safetensors"
        validated = self._validated.get(relative)
        repack = self.repack
        if repack is not None and validated is not None:
            if self._reload_into(validated, repack, planes):
                return
        row = self.load(layer, expert)
        for name in SLAB_NAMES:
            planes[name].copy_(row[name])

    def _reload_into(
        self,
        validated: _ValidatedPayload,
        repack: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
        planes: Mapping[str, torch.Tensor],
    ) -> bool:
        """Repacks a validated payload into ``planes`` while reading it through this thread's reused buffer.

        False, with ``planes`` untouched, when the file is no longer the validated one.
        """
        fd = _open_direct(validated.path)
        try:
            if _identity(os.fstat(fd)) != validated.identity:
                return False
            # The identity holds the size, which ``load`` checked against the manifest's.
            size = validated.identity[2]
            _read_repacked(fd, self._buffer(size), size, validated.projections, repack, planes, self.repack_pool)
            return True
        finally:
            os.close(fd)

    def _buffer(self, size: int) -> mmap.mmap:
        buffer = getattr(self._buffers, "data", None)
        if buffer is None or len(buffer) < size:
            buffer = self._buffers.data = _page_buffer(size)
        return buffer


def load_exported_expert(
    root: str | Path, layer: int, expert: int, *, expected_manifest_sha256: str
) -> dict[str, torch.Tensor]:
    """Read one original portable expert through an explicitly trusted manifest SHA (``ExportedExperts``).

    The caller supplies the SHA from its verified export receipt, rather than trusting an adjacent mutable seal alone.
    """
    return ExportedExperts(root, expected_manifest_sha256=expected_manifest_sha256).load(
        layer, expert
    )


class GptqInt3CpuTrait:
    name = "gptq_int3"
    slab_names = SLAB_NAMES
    x_dtype = torch.float16
    weights_dtype = out_dtype = torch.float32

    def __init__(self, act_limit: float | None = None):
        self.act_limit = act_limit

    def check_environment(self) -> None:
        import platform

        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("GPTQ INT3 CPU experts require x86-64 Linux")

    def attach_host(self, host) -> None:
        pass

    def hidden_size(self, slabs: Mapping[str, torch.Tensor]) -> int:
        tensor = slabs["w2_low2"]
        if tensor.ndim != 3:
            raise ValueError(
                "down slab must have shape [experts, hidden, intermediate/4]"
            )
        return int(tensor.shape[1])

    def layer_spec(
        self, slabs: Mapping[str, torch.Tensor], capacity: int
    ) -> CpuExpertLayerSpec:
        import math

        limit = 0.0 if self.act_limit is None else self.act_limit
        h = self.hidden_size(slabs)
        w13 = slabs["w13_low2"]
        if w13.ndim != 3 or w13.shape[1] % 2:
            raise ValueError("invalid gate/up slab")
        i = w13.shape[1] // 2
        if (
            capacity < 1
            or not 128 <= h <= 65536
            or not 128 <= i <= 65536
            or h % 128
            or i % 128
            or not math.isfinite(limit)
            or limit < 0
        ):
            raise ValueError("invalid capacity, dimensions or clamp")
        shapes = (
            (2 * i, h // 4),
            (2 * i, h // 8),
            (2 * i, h // 128),
            (h, i // 4),
            (h, i // 8),
            (h, i // 128),
        )
        keep = []
        for name, shape in zip(SLAB_NAMES, shapes):
            t = slabs[name]
            dtype = torch.float16 if name.endswith("scales") else torch.uint8
            if (
                t.device.type != "cpu"
                or t.dtype != dtype
                or not t.is_contiguous()
                or t.ndim != 3
                or t.shape[0] < capacity
                or tuple(t.shape[1:]) != shape
            ):
                raise ValueError(f"invalid CPU slab {name}")
            keep.append(t)
        return CpuExpertLayerSpec(
            capacity=capacity,
            hidden=h,
            intermediate=i,
            act_limit=limit,
            slabs=tuple((t.data_ptr(), t[0].numel() * t.element_size()) for t in keep),
            params=(128,),
            keep=tuple(keep),
            plan="bestla-int3-fp32-activation",
        )
