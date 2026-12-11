"""Build (or re-check) GPTQ INT3 row images of a sealed MiMo export.

An INT3 row image is one expert's six planes (``prepare_expert``'s repack of the export's GPTQ words) laid back to
back, so the engine's NVMe reader can ``readv`` it straight into the slabs; the layout, digests, manifest and checks
belong to ``python/sglang/srt/layers/moe/gptq_int3_row_image.py``, and this tool drives them over the export.

The export is opened through ``ExportedExperts`` with the caller's trusted manifest SHA-256, so its policy check and
every payload's size and SHA-256 check apply to every row written. A build, for the chosen layers:

1. Takes the disk lock (``--lock``), refuses a root inside the export, one holding a manifest of another format,
   layout or export, and (after step 2) one without room for what it must write.
2. Resumes: a layer whose ``layer-LLL.rows`` and sidecar (``layer-LLL.rows.digests.json``) exist on a root is
   re-read with O_DIRECT and kept only if every row's digest matches the sidecar.
3. Repacks every other layer's experts and writes each image at ``expert * row_stride`` of ``layer-LLL.rows.tmp`` on
   every root (O_DIRECT), then fsyncs, renames it into place and writes its sidecar.
4. Reads back every chosen layer (O_DIRECT): each row's digest on every root, and on the first root the round trip,
   that each image unpacks to the payload's codes and scales and equals ``ExportedExperts.load_into``'s planes. A
   layer whose sidecar already records a passed round trip is only digest-checked.
5. Only then writes ``manifest.json`` on each root (by rename), listing the chosen layers and every other layer an
   earlier run finished and verified on every root, and opens the set with ``open_gptq_int3_row_images``. A build
   removes an earlier manifest only just before its first write: a refused run leaves the set as it was, and a
   stopped or failed one leaves no manifest.

``--verify`` writes nothing: it opens the set and reads every row back, digests and round trip.

Exit status: 0 a finished build, or a --verify of every layer that passed; 2 a verification failure; 3 a --verify
that passed but covered only some layers; 1 a usage or configuration error.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import mmap
import os
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.layers.moe import exl3_row_image as ri
from sglang.srt.layers.moe import gptq_int3_row_image as gri
from sglang.srt.layers.moe.cpu_experts.gptq_int3 import ExportedExperts

FMT = gri.GPTQ_INT3_ROW_IMAGES
# Rows per task: one O_DIRECT write of 4 x 14.7 MB per root on MiMo.
CHUNK_ROWS = 4
DEFAULT_THREADS = 16
# Free space a root must keep beyond what the build writes to it.
SPACE_MARGIN = 1 << 30
SIDECAR_SUFFIX = ".digests.json"
TMP_SUFFIX = ".tmp"
SHOWN_MISMATCHES = 20
DEFAULT_LOCK = "/data/models/slang/nvfp4-work/rowimg-disk.lock"

EXIT_OK, EXIT_USAGE, EXIT_MISMATCH, EXIT_NOT_COMPLETE = 0, 1, 2, 3


class Source:
    """The verified export and everything derived from it."""

    def __init__(self, export_root: str, manifest_sha256: str) -> None:
        self.export = ExportedExperts(export_root, expected_manifest_sha256=manifest_sha256)
        experts = gri.export_experts(self.export.files)
        self.layers = list(experts)
        self.num_experts = next(iter(experts.values()))
        self.fingerprint = gri.gptq_int3_source_fingerprint(self.export)
        self.hidden_size = self.fingerprint["hidden_size"]
        self.intermediate_size = self.fingerprint["intermediate_size"]
        self.layout = gri.gptq_int3_row_image_layout(
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size
        )

    @property
    def layer_bytes(self) -> int:
        return self.num_experts * self.layout.row_stride

    def sidecar(self, layer: int, digests: Sequence[str], round_trip: bool) -> dict:
        return {
            "format": FMT.format,
            "version": FMT.version,
            "layer": layer,
            "file": ri.layer_file_name(layer),
            "layout": self.layout.to_json(),
            "source": self.fingerprint,
            "digests": list(digests),
            "round_trip": round_trip,
        }

    def verify(self, layer: int, expert: int, image: memoryview) -> list[str]:
        return gri.verify_expert_image(
            export=self.export,
            layout=self.layout,
            layer=layer,
            expert=expert,
            image=image,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
        )


class Mismatch(msgspec.Struct, frozen=True):
    root: str
    layer: int
    expert: int
    what: str


def layer_path(root: str, layer: int) -> str:
    return os.path.join(ri.row_image_dir(root, FMT), ri.layer_file_name(layer))


def sidecar_path(root: str, layer: int) -> str:
    return layer_path(root, layer) + SIDECAR_SUFFIX


def _fsync_dir(directory: str) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json_atomic(path: str, obj: dict) -> None:
    tmp = path + TMP_SUFFIX
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path))


def _remove(path: str) -> bool:
    try:
        os.remove(path)
    except FileNotFoundError:
        return False
    return True


def _read_all(fd: int, view: memoryview, offset: int) -> None:
    got = 0
    while got < len(view):
        n = os.preadv(fd, [view[got:]], offset + got)
        if n == 0:
            raise OSError(f"short read: {got} of {len(view)} B at offset {offset}")
        got += n


def _write_all(fd: int, view: memoryview, offset: int) -> None:
    done = 0
    while done < len(view):
        done += os.pwritev(fd, [view[done:]], offset + done)


class _Buffers(threading.local):
    """Page-aligned (mmap) buffers per thread, as O_DIRECT needs; grown on demand."""

    def get(self, name: str, nbytes: int) -> memoryview:
        buf = self.__dict__.get(name)
        if buf is None or len(buf) < nbytes:
            buf = mmap.mmap(-1, max(nbytes, ri.PAGE))
            self.__dict__[name] = buf
        return memoryview(buf)


_BUFFERS = _Buffers()


def _run(threads: int, tasks: Sequence[Callable[[], object]]) -> None:
    """Run ``tasks`` on a pool; on the first failure cancel the rest and raise it."""
    if not tasks:
        return
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(task) for task in tasks]
        _, pending = wait(futures, return_when=FIRST_EXCEPTION)
        for future in futures:
            if future.done() and future.exception() is not None:
                for other in pending:
                    other.cancel()
                raise future.exception()


def _chunks(num_experts: int) -> list[tuple[int, int]]:
    return [(first, min(CHUNK_ROWS, num_experts - first)) for first in range(0, num_experts, CHUNK_ROWS)]


def _gb(nbytes: float) -> str:
    return f"{nbytes / 1e9:.1f} GB"


class _LayerTasks:
    """Counts one layer's finished chunks, and times the layer from its first chunk."""

    def __init__(self, chunks: int) -> None:
        self.remaining = chunks
        self.started: Optional[float] = None
        self.lock = threading.Lock()

    def start(self) -> None:
        with self.lock:
            if self.started is None:
                self.started = time.monotonic()

    def chunk_done(self) -> Optional[float]:
        """The layer's seconds once its last chunk is done, None before."""
        with self.lock:
            self.remaining -= 1
            return time.monotonic() - self.started if self.remaining == 0 else None


# --- Reading images back ----------------------------------------------------------------------------------------


def _readback(
    src: Source,
    pairs: Sequence[tuple[int, str, Sequence[str], bool]],
    threads: int,
    log: Callable[[str], None],
    phase: str,
) -> dict[tuple[int, str], list[Mismatch]]:
    """Read back every (layer, root, expected digests, round trip?) of ``pairs``; the mismatches of each pair."""
    found = {(layer, root): [] for layer, root, _, _ in pairs}
    lock = threading.Lock()
    layers = {(layer, root): _LayerTasks(len(_chunks(src.num_experts))) for layer, root, _, _ in pairs}
    stride, image_bytes = src.layout.row_stride, src.layout.image_bytes

    def task(layer, root, expected, round_trip, first, count):
        def run():
            layers[(layer, root)].start()
            view = _BUFFERS.get("back", CHUNK_ROWS * stride)[: count * stride]
            fd = os.open(layer_path(root, layer), os.O_RDONLY | os.O_DIRECT)
            try:
                _read_all(fd, view, first * stride)
            finally:
                os.close(fd)
            bad = []
            for i in range(count):
                image = view[i * stride : i * stride + image_bytes]
                digest = ri.row_digest(image)
                if digest != expected[first + i]:
                    bad.append(Mismatch(root, layer, first + i, f"digest {digest}, expected {expected[first + i]}"))
                elif round_trip:
                    try:
                        found_here = src.verify(layer, first + i, image)
                    except ValueError as error:  # the payload no longer passes the export's size/SHA checks
                        found_here = [f"export check failed: {error}"]
                    bad += [Mismatch(root, layer, first + i, what) for what in found_here]
            with lock:
                found[(layer, root)] += bad
            seconds = layers[(layer, root)].chunk_done()
            if seconds is not None:
                kind = "digests + round trip" if round_trip else "digests"
                log(f"[{phase}] layer {layer} on {root}: {kind} in {seconds:.1f} s")

        return run

    _run(
        threads,
        [
            task(layer, root, expected, round_trip, first, count)
            for layer, root, expected, round_trip in pairs
            for first, count in _chunks(src.num_experts)
        ],
    )
    return found


# --- Building ---------------------------------------------------------------------------------------------------


class _LayerJob:
    """One layer's build: every expert repacked once, its image written to ``roots``."""

    def __init__(self, src: Source, layer: int, roots: Sequence[str]) -> None:
        self.src, self.layer, self.roots = src, layer, tuple(roots)
        self.digests: list[Optional[str]] = [None] * src.num_experts
        self.tasks = _LayerTasks(len(_chunks(src.num_experts)))
        self.fds: dict[str, int] = {}
        self.lock = threading.Lock()

    def open_files(self) -> None:
        """Create the tmp files (once): drop the old sidecar first, so an old one never vouches for a new file."""
        with self.lock:
            if self.fds:
                return
            for root in self.roots:
                _remove(sidecar_path(root, self.layer))
                _fsync_dir(ri.row_image_dir(root, FMT))
                fd = os.open(
                    layer_path(root, self.layer) + TMP_SUFFIX,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT,
                    0o644,
                )
                os.posix_fallocate(fd, 0, self.src.layer_bytes)
                self.fds[root] = fd


def _finish_layer(job: _LayerJob) -> None:
    """Make a fully written layer durable and visible: fsync, rename into place, then its sidecar."""
    for root in list(job.fds):
        fd = job.fds.pop(root)
        os.fsync(fd)
        os.close(fd)
        os.replace(layer_path(root, job.layer) + TMP_SUFFIX, layer_path(root, job.layer))
        _fsync_dir(ri.row_image_dir(root, FMT))
        _write_json_atomic(sidecar_path(root, job.layer), job.src.sidecar(job.layer, job.digests, round_trip=False))


def _build_chunk(job: _LayerJob, first: int, count: int, log: Callable[[str], None]) -> None:
    src, layout = job.src, job.src.layout
    stride, image_bytes = layout.row_stride, layout.image_bytes
    job.tasks.start()
    job.open_files()
    out = _BUFFERS.get("out", CHUNK_ROWS * stride)
    for i in range(count):
        image = gri.image_of_planes(layout, src.export.load(job.layer, first + i))
        job.digests[first + i] = ri.row_digest(image)
        out[i * stride : i * stride + image_bytes] = image
        out[i * stride + image_bytes : (i + 1) * stride] = bytes(stride - image_bytes)
    for fd in job.fds.values():
        _write_all(fd, out[: count * stride], first * stride)
    seconds = job.tasks.chunk_done()
    if seconds is not None:
        _finish_layer(job)
        log(f"[build] layer {job.layer} -> {len(job.roots)} root(s): {_gb(src.layer_bytes)} in {seconds:.1f} s")


def _build_layers(src: Source, todo: dict[int, list[str]], threads: int, log: Callable[[str], None]) -> list[int]:
    jobs = [_LayerJob(src, layer, roots) for layer, roots in sorted(todo.items()) if roots]
    try:
        _run(
            threads,
            [
                (lambda job=job, first=first, count=count: _build_chunk(job, first, count, log))
                for job in jobs
                for first, count in _chunks(src.num_experts)
            ],
        )
    finally:
        for job in jobs:
            for fd in job.fds.values():
                os.close(fd)
    return [job.layer for job in jobs]


# --- Checks -----------------------------------------------------------------------------------------------------


def check_roots(src: Source, roots: Sequence[str]) -> None:
    """Refuse a root the build must not write: inside the export, or holding images of another format or source."""
    export = os.path.realpath(src.export.root)
    for root in roots:
        real = os.path.realpath(root)
        if real == export or real.startswith(export + os.sep):
            raise ValueError(f"{root!r} is inside the export {export}; images go beside it, never into it")
        if not os.access(root, os.W_OK):
            raise ValueError(f"{root!r} is not writable")
        manifest = os.path.join(ri.row_image_dir(root, FMT), ri.MANIFEST)
        if not os.path.exists(manifest):
            continue
        try:
            m = ri.read_manifest(root, fmt=FMT)
        except json.JSONDecodeError as error:
            raise ValueError(f"{manifest} is not a readable manifest ({error}); remove it to rebuild") from None
        if (m.get("format"), m.get("version")) != (FMT.format, FMT.version) or any(
            form != src.layout.to_json() for form in m.get("layouts", [])
        ):
            raise ValueError(f"{manifest} describes another format or image layout; remove it to rebuild")
        if m.get("source") != src.fingerprint:
            raise ValueError(f"{manifest} holds images of a different export than {src.export.root}; remove it to rebuild")


def check_space(src: Source, todo: dict[int, list[str]], roots: Sequence[str]) -> None:
    for root in roots:
        need = sum(src.layer_bytes for layer_roots in todo.values() if root in layer_roots)
        if need == 0:
            continue
        free = shutil.disk_usage(ri.row_image_dir(root, FMT)).free
        if free < need + SPACE_MARGIN:
            raise ValueError(
                f"{root!r} has {_gb(free)} free; the build writes {_gb(need)} there and keeps {_gb(SPACE_MARGIN)} spare"
            )


def _valid_sidecar(src: Source, root: str, layer: int) -> Optional[tuple[list[str], bool]]:
    """The digests of a finished layer file on ``root`` and whether its round trip passed, if its sidecar describes
    this export and layout."""
    path, side = layer_path(root, layer), sidecar_path(root, layer)
    if not (os.path.exists(path) and os.path.exists(side)) or os.path.getsize(path) != src.layer_bytes:
        return None
    try:
        with open(side) as f:
            s = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    round_trip = s.get("round_trip") is True
    want = src.sidecar(layer, s.get("digests", []), round_trip)
    if s != want or len(want["digests"]) != src.num_experts:
        return None
    return want["digests"], round_trip


def _take_lock(path: str, log: Callable[[str], None]) -> int:
    """Hold ``path``'s exclusive flock for the life of the process, waiting for it if another job holds it."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"waiting for {path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


# --- Commands ---------------------------------------------------------------------------------------------------


def _report_mismatches(found: dict[tuple[int, str], list[Mismatch]], log: Callable[[str], None]) -> int:
    bad = [m for ms in found.values() for m in ms]
    for root in sorted({m.root for m in bad}):
        rows = sorted((m for m in bad if m.root == root), key=lambda m: (m.layer, m.expert))
        log(f"MISMATCH on {root}: {len(rows)} finding(s)")
        for m in rows[:SHOWN_MISMATCHES]:
            log(f"    layer {m.layer} expert {m.expert}: {m.what}")
    return len(bad)


def _make_dirs(roots: Sequence[str]) -> None:
    for root in roots:
        os.makedirs(ri.row_image_dir(root, FMT), exist_ok=True)


def _drop_manifests(roots: Sequence[str], log: Callable[[str], None]) -> None:
    """Make every root's set unreadable until this run's manifest lands; called only once the run will change it."""
    for root in roots:
        directory = ri.row_image_dir(root, FMT)
        if _remove(os.path.join(directory, ri.MANIFEST)):
            log(f"removed the existing manifest of {directory}; it is rewritten when this run completes")
        _remove(os.path.join(directory, ri.MANIFEST + TMP_SUFFIX))
        _fsync_dir(directory)


def _resume(src: Source, roots: Sequence[str], layers: Sequence[int], threads: int, log) -> dict:
    """The (layer, root) files a stopped build finished and whose rows still match their sidecar."""
    candidates = {(layer, root): s for layer in layers for root in roots if (s := _valid_sidecar(src, root, layer))}
    if not candidates:
        return {}
    log(f"resume: re-reading {len(candidates)} finished layer file(s) against their sidecars")
    pairs = [(layer, root, digests, False) for (layer, root), (digests, _) in candidates.items()]
    found = _readback(src, pairs, threads, log, "resume")
    kept = {}
    for key, value in candidates.items():
        if found[key]:
            log(f"resume: layer {key[0]} on {key[1]}: {len(found[key])} row(s) differ from its sidecar; rebuilding it")
        else:
            kept[key] = value
    return kept



def _agreed_digests(
    src: Source, roots: Sequence[str], layers: Sequence[int], log: Callable[[str], None]
) -> Optional[dict[int, list[str]]]:
    """Each layer's digests, which every root's sidecar must hold alike; None (after logging why) if one does not."""
    digests = {}
    for layer in layers:
        sidecars = [_valid_sidecar(src, root, layer) for root in roots]
        lists = {tuple(s[0]) if s is not None else None for s in sidecars}
        if len(lists) != 1 or None in lists:
            log(f"FAIL: layer {layer}'s row digests are missing or differ between roots; no manifest written")
            return None
        digests[layer] = list(lists.pop())
    return digests


def _carried_layers(
    src: Source, roots: Sequence[str], built: Sequence[int], log: Callable[[str], None]
) -> dict[int, list[str]]:
    """The export's other layers an earlier run finished on every root: same digests everywhere and a round trip
    passed on the first root. A subset build lists them in its manifest too, so it never orphans them."""
    carried = {}
    for layer in src.layers:
        if layer in built:
            continue
        sidecars = [_valid_sidecar(src, root, layer) for root in roots]
        if any(s is None for s in sidecars) or not sidecars[0][1]:
            continue
        if len({tuple(s[0]) for s in sidecars}) == 1:
            carried[layer] = sidecars[0][0]
    if carried:
        log(f"manifest: carrying {len(carried)} layer(s) an earlier run finished and verified: {sorted(carried)}")
    return carried


def build(src: Source, roots: Sequence[str], layers: Sequence[int], threads: int, log: Callable[[str], None]) -> int:
    t0 = time.monotonic()
    # Every refusal comes before the first change: a refused run leaves an existing set and its manifest as they were.
    check_roots(src, roots)
    _make_dirs(roots)
    log(
        f"export {src.export.root}: {len(src.layers)} MoE layers x {src.num_experts} experts, hidden "
        f"{src.hidden_size}, intermediate {src.intermediate_size}; image {src.layout.image_bytes} B, stride "
        f"{src.layout.row_stride} B, {_gb(src.layer_bytes)} per layer per root"
    )
    kept = _resume(src, roots, layers, threads, log)
    todo = {layer: [root for root in roots if (layer, root) not in kept] for layer in layers}
    check_space(src, todo, roots)
    log(f"build: {sum(len(r) for r in todo.values())} layer file(s) to write, {len(kept)} kept")
    if any(todo.values()):
        _drop_manifests(roots, log)
    build_start = time.monotonic()
    built = _build_layers(src, todo, threads, log)
    if built:
        seconds = time.monotonic() - build_start
        log(f"build: {len(built)} layer(s) in {seconds:.0f} s ({seconds / len(built):.1f} s per layer)")
    digests = _agreed_digests(src, roots, layers, log)
    if digests is None:
        return EXIT_MISMATCH
    # Every root's digests; the round trip on the first root, unless its sidecar records a passed one.
    passed = {key for key, (_, round_trip) in kept.items() if round_trip}
    pairs = [
        (layer, root, digests[layer], i == 0 and (layer, root) not in passed)
        for layer in layers
        for i, root in enumerate(roots)
    ]
    verify_start = time.monotonic()
    found = _readback(src, pairs, threads, log, "verify")
    log(f"verify: {len(pairs)} layer file(s) read back in {time.monotonic() - verify_start:.0f} s")
    if _report_mismatches(found, log):
        for (layer, root), ms in found.items():
            if ms:
                _remove(sidecar_path(root, layer))  # a rerun rebuilds it
        _drop_manifests(roots, log)
        log("FAIL: read-back mismatches; no manifest written")
        return EXIT_MISMATCH
    for layer in layers:
        _write_json_atomic(sidecar_path(roots[0], layer), src.sidecar(layer, digests[layer], round_trip=True))
    listed = {**_carried_layers(src, roots, layers, log), **digests}
    for root in roots:
        ri.write_manifest(root, ri.manifest_json(src.layout, src.fingerprint, listed, fmt=FMT), fmt=FMT)
    _open(src, roots, sorted(listed))
    for root in roots:
        log(f"manifest: {os.path.join(ri.row_image_dir(root, FMT), ri.MANIFEST)} ({len(listed)} layers)")
    log(f"done in {time.monotonic() - t0:.0f} s")
    return EXIT_OK


def _open(src: Source, roots: Sequence[str], layers: Sequence[int]) -> ri.RowImageSet:
    return gri.open_gptq_int3_row_images(roots, export=src.export, layer_ids=layers)


def verify(src: Source, roots: Sequence[str], layers: Sequence[int], threads: int, log: Callable[[str], None]) -> int:
    t0 = time.monotonic()
    try:
        _open(src, roots, layers)
    except ValueError as error:
        log(f"FAIL: {error}")
        return EXIT_MISMATCH
    pairs = []
    for i, root in enumerate(roots):
        m = ri.read_manifest(root, fmt=FMT)
        pairs += [(layer, root, m["layers"][str(layer)]["digests"], i == 0) for layer in layers]
    found = _readback(src, pairs, threads, log, "verify")
    log(f"verify: {len(pairs)} layer file(s) read back in {time.monotonic() - t0:.0f} s")
    if _report_mismatches(found, log):
        log("FAIL")
        return EXIT_MISMATCH
    if list(layers) != src.layers:
        log(f"PASS (PARTIAL): {len(layers)} of {len(src.layers)} layers on {len(roots)} root(s)")
        return EXIT_NOT_COMPLETE
    log(f"PASS: every row of all {len(layers)} layers on {len(roots)} root(s) round-trips to the export")
    return EXIT_OK


def parse_layers(spec: str, available: Sequence[int]) -> list[int]:
    """'all', or layers such as 1,3,10-12; each must be one of ``available``."""
    if spec == "all":
        return list(available)
    layers = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        layers.update(range(int(lo), int(hi or lo) + 1))
    bad = sorted(layers - set(available))
    if bad:
        raise ValueError(f"layers {bad} are not MoE layers of the export")
    return sorted(layers)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export-root", required=True, help="the sealed export (holds export-manifest.json)")
    parser.add_argument("--manifest-sha256", required=True, help="the export manifest's trusted SHA-256")
    parser.add_argument("--roots", required=True, help=f"{os.pathsep!r}-separated output roots")
    parser.add_argument("--layers", default="all", help="'all' (default), or layers such as 1,3,10-12")
    parser.add_argument("--verify", action="store_true", help="re-check an existing image set; write nothing")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help=f"worker threads (default {DEFAULT_THREADS})")
    parser.add_argument("--lock", default=DEFAULT_LOCK, help=f"the disk lock to hold (default {DEFAULT_LOCK})")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    log = lambda line: print(line, flush=True)  # noqa: E731
    try:
        roots = [root for root in args.roots.split(os.pathsep) if root]
        if not roots:
            raise ValueError("--roots names no root")
        if args.threads < 1:
            raise ValueError("--threads must be at least 1")
        torch_threads = torch.get_num_threads()
        lock = _take_lock(args.lock, log)
        try:
            # Workers run in parallel already; torch's own pool per op would oversubscribe the cores.
            torch.set_num_threads(1)
            src = Source(args.export_root, args.manifest_sha256)
            layers = parse_layers(args.layers, src.layers)
            run = verify if args.verify else build
            return run(src, roots, layers, args.threads, log)
        finally:
            torch.set_num_threads(torch_threads)
            os.close(lock)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
