"""NUMA placement for the pinned host expert tier.

A placement is an ordered list of (node, bytes). Each slab is one anonymous mapping, 2 MiB aligned, whose row
ranges are bound (``mbind(MPOL_BIND)``) to the nodes in that order before any page is touched. The slab stays one
contiguous range, so every reader that addresses a row as ``base + slot * row_bytes`` (the C++ RAM-miss service,
io_uring fixed buffers, the copy kernels) is unaffected by where its pages live.

The rows are divided in proportion to the nodes' bytes, but the binding is not exact to the row: every place where
the node changes is rounded to a 2 MiB boundary of the mapping (``plan_bindings``), so the rows around it lie partly
or wholly on the neighbouring node. With two nodes each node's bound bytes stay within 2 MiB of what its rows asked
for (with more nodes, within (nodes - 1) x 2 MiB), because each boundary is rounded in whichever direction keeps the
running per-node error smallest, not independently. The last binding runs past the slab to the next 2 MiB boundary
(bound to the last node, counted in its bound bytes, never touched), so the slab's last huge page is not split either.

Why 2 MiB: an ``mbind`` range splits the mapping's VMA at its ends, and a split that is not 2 MiB aligned leaves the
huge page around it backed by 4 KiB pages. An io_uring registered buffer that mixes 4 KiB and 2 MiB folios does not
coalesce, and the 6.12 kernel then charges its pin accounting against every page of every buffer registered before
it, so registering the tier grew quadratically (plan 2026-09-28-reader-crtp-uring-registration, Tasks 9 and 10).

Binding replaces first touch, which put the tier wherever the faulting thread ran and let an over-sized tier spill
onto a nearly full node, where the allocation stalled in reclaim instead of failing (arm_env's SERVER_CORES note).
``check_capacity`` refuses a placement a node cannot hold before anything is allocated.
"""

from __future__ import annotations

import ctypes
import errno
import math
import mmap
import os
import platform
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Mapping, Optional, Sequence

import torch

from sglang.srt.layers.moe.cpu_experts.threading_config import RESERVED_CORES, parse_cpu_list

PAGE_BYTES = mmap.PAGESIZE
MIB = 1 << 20
# Transparent huge page size: every mapping base and every node change in it sits on a multiple of this.
HUGE_BYTES = 2 << 20
# Left free on every node the tier uses: the server allocates after the tier (bounce buffers, the Engram slab,
# CUDA's host-side state) with the default local policy, so a node filled to the byte would push those elsewhere.
NODE_HEADROOM_BYTES = 4 << 30
_MPOL_BIND = 2
_MPOL_F_ADDR = 1 << 1
_SYSCALLS = {
    "x86_64": {"mbind": 237, "move_pages": 279, "get_mempolicy": 239},
    "aarch64": {"mbind": 235, "move_pages": 239, "get_mempolicy": 236},
}
_NODE_ROOT = "/sys/devices/system/node"
# Linux 5.14+ (include/uapi/asm-generic/mman-common.h); older kernels refuse it with EINVAL.
_MADV_POPULATE_WRITE = 23
_MADV_COLLAPSE = 25  # Linux 6.1+
# Measured on divix01 (2x Xeon 8280, 6.12, 16 GiB bound per node, two rounds): 1/2/4/8/12/16 threads per node
# fault 5.9/7.7/9.2-11.3/12.5-14.5/16.7-16.9/15.7-15.8 GB/s in all; 12 is where it stops scaling.
PREFAULT_THREADS_PER_NODE = 12

Placement = tuple[tuple[int, int], ...]  # ((node, bytes), ...), in binding order


def parse_placement(value: str) -> Placement:
    """``"0:65536,1:30720"`` (node:MiB, comma separated) as ((0, bytes), (1, bytes)); empty gives ()."""
    value = value.strip()
    if not value:
        return ()
    placement = []
    for entry in value.split(","):
        node, sep, mib = entry.strip().partition(":")
        if not sep or not node.strip().isdigit() or not mib.strip().isdigit():
            raise ValueError(f"NUMA placement {value!r}: {entry.strip()!r} is not node:MiB")
        if int(mib) == 0:
            raise ValueError(f"NUMA placement {value!r}: node {node.strip()} has 0 MiB; leave it out")
        placement.append((int(node), int(mib) * MIB))
    nodes = [node for node, _ in placement]
    if len(set(nodes)) != len(nodes):
        raise ValueError(f"NUMA placement {value!r} names a node twice")
    return tuple(placement)


def node_memory(node: int, root: str = _NODE_ROOT) -> dict[str, int]:
    """Bytes free and reclaimable (file-backed page cache) on ``node``, from sysfs."""
    path = os.path.join(root, f"node{node}", "meminfo")
    if not os.path.exists(path):
        raise ValueError(f"NUMA node {node} does not exist ({path} is missing)")
    fields = {}
    with open(path) as f:
        for line in f:
            # "Node 0 MemFree:   123456 kB"
            parts = line.split()
            if len(parts) >= 4 and parts[-1] == "kB":
                fields[parts[2].rstrip(":")] = int(parts[3]) * 1024
    return {
        "free": fields.get("MemFree", 0),
        "reclaimable": fields.get("Active(file)", 0) + fields.get("Inactive(file)", 0),
    }


def check_capacity(placement: Placement, *, headroom: int = NODE_HEADROOM_BYTES, root: str = _NODE_ROOT) -> None:
    """Refuse a placement some node cannot hold with ``headroom`` to spare, counting its page cache as reclaimable."""
    short = []
    for node, nbytes in placement:
        memory = node_memory(node, root)
        available = memory["free"] + memory["reclaimable"]
        if nbytes + headroom > available:
            short.append(
                f"node {node}: asked {nbytes / MIB:.0f} MiB + {headroom / MIB:.0f} MiB headroom, "
                f"{memory['free'] / MIB:.0f} MiB free + {memory['reclaimable'] / MIB:.0f} MiB page cache"
            )
    if short:
        raise ValueError("pinned host tier does not fit its NUMA placement: " + "; ".join(short))


def split_rows(rows: int, placement: Placement) -> list[tuple[int, int, int]]:
    """``rows`` as (node, first row, row count) runs in placement order, in proportion to each node's bytes.

    Largest remainder, ties to the earlier node, so the counts sum to ``rows`` exactly; a node whose share rounds to
    no rows gets no run.
    """
    total = sum(nbytes for _, nbytes in placement)
    exact = [rows * nbytes / total for _, nbytes in placement]
    counts = [math.floor(x) for x in exact]
    order = sorted(range(len(placement)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: rows - sum(counts)]:
        counts[i] += 1
    runs, start = [], 0
    for (node, _), count in zip(placement, counts):
        if count:
            runs.append((node, start, count))
            start += count
    return runs


def _syscall(name: str) -> int:
    numbers = _SYSCALLS.get(platform.machine())
    if numbers is None:
        raise RuntimeError(f"NUMA placement is not supported on {platform.machine()}")
    return numbers[name]


_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long


def _mbind(address: int, length: int, node: int) -> None:
    mask_words = node // 64 + 1
    mask = (ctypes.c_ulong * mask_words)()
    mask[node // 64] = 1 << (node % 64)
    rc = _libc.syscall(
        ctypes.c_long(_syscall("mbind")),
        ctypes.c_void_p(address),
        ctypes.c_ulong(length),
        ctypes.c_ulong(_MPOL_BIND),
        mask,
        ctypes.c_ulong(mask_words * 64 + 1),
        ctypes.c_uint(0),
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mbind to NUMA node {node} failed: {os.strerror(err)}")


def plan_bindings(nbytes: int, runs: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """The ``mbind`` ranges, as (node, start, end) byte offsets from a 2 MiB-aligned base, for byte ``runs``.

    ``runs`` are (node, start, end) byte ranges in address order, as the rows ask for them. The ranges returned tile
    ``[0, nbytes rounded up to HUGE_BYTES)`` with no gap or overlap, one range per change of node (adjacent runs on
    the same node merge, and so do the gaps between runs), and every range start but the first, and the last range's
    end, is a multiple of ``HUGE_BYTES``.

    The tail past ``nbytes``, up to the next 2 MiB boundary, is bound to the last run's node. The caller maps it as
    slack and never touches it; it exists so that the mapping's last huge page lies wholly inside one binding. Ending
    at the page-rounded ``nbytes`` instead split the VMA there and left that huge page on 4 KiB folios, so the last
    registered io_uring chunk of every mapping could not coalesce (plan 2026-09-28-reader-crtp-uring-registration,
    final review Important 1). The tail counts as bound to that node: in the totals the ranges give (so in
    ``_numa_bound_bytes``) and in the running error below, so the last node change shifts to compensate for it.

    Each node change goes to the multiple of ``HUGE_BYTES`` just below or just above its ideal place (the next run's
    start), whichever leaves the two nodes' running errors (bytes bound minus bytes asked, so far) smaller; the error
    is carried forward instead of each boundary rounding to its nearest, which would drift about 1 MiB per boundary
    over an arena's many slab joins. With two nodes each node's total, tail included, stays within ``HUGE_BYTES`` of
    its ask (plus the gaps between runs, which no run asks for). A range can round away to nothing: a run shorter
    than 2 MiB between two others is then bound to its neighbours' node.
    """
    end_all = -(-nbytes // HUGE_BYTES) * HUGE_BYTES
    segments: list[list[int]] = []  # [node, start, end, bytes asked], same-node runs merged
    for node, lo, hi in runs:
        hi = min(hi, nbytes)
        if hi <= lo:
            continue
        if segments and segments[-1][0] == node:
            segments[-1][2] = hi
            segments[-1][3] += hi - lo
        else:
            segments.append([node, lo, hi, hi - lo])
    if not segments:
        return []
    error: Counter = Counter()
    for node, lo, hi, asked in segments:
        error[node] += (hi - lo) - asked  # gaps inside a merged segment
    error[segments[0][0]] += segments[0][1]  # a gap before the first run
    error[segments[-1][0]] += end_all - segments[-1][2]  # the tail past the last run, up to the 2 MiB end
    bindings, start = [], 0
    for (node, _, hi, _), (following, ideal, _, _) in zip(segments, segments[1:]):
        error[node] += ideal - hi  # the gap up to the next run goes to this node
        down = max(start, min(end_all, ideal // HUGE_BYTES * HUGE_BYTES))
        up = max(start, min(end_all, -(-ideal // HUGE_BYTES) * HUGE_BYTES))
        end = min(
            (down, up),
            key=lambda r: (max(abs(error[node] + r - ideal), abs(error[following] - (r - ideal))), abs(r - ideal), r),
        )
        error[node] += end - ideal
        error[following] -= end - ideal
        if end > start:
            if bindings and bindings[-1][0] == node:
                bindings[-1] = (node, bindings[-1][1], end)
            else:
                bindings.append((node, start, end))
        start = end
    node = segments[-1][0]
    if end_all > start:
        if bindings and bindings[-1][0] == node:
            bindings[-1] = (node, bindings[-1][1], end_all)
        else:
            bindings.append((node, start, end_all))
    return bindings


def allocate_bound(nbytes: int, runs: Sequence[tuple[int, int, int]], row_bytes: int) -> torch.Tensor:
    """A fresh 2 MiB-aligned uint8 host tensor of ``nbytes`` whose (node, first row, row count) runs are bound.

    The binding follows ``plan_bindings``: node changes sit on 2 MiB boundaries of the tensor, so a row across one,
    and whole rows within 2 MiB of one, are bound to the neighbouring node, and the last binding runs past the tensor
    to the next 2 MiB boundary. The actual bytes bound per node, that tail included, are in the tensor's
    ``_numa_bound_bytes`` ({node: bytes}). The mapping is over-allocated for the alignment and the tail: nbytes
    rounded up to 2 MiB, plus 2 MiB. The tail is bound but never touched; the slack before the base and past the
    tail is neither bound nor touched. Nothing is touched here: pages land on their node when first written or
    registered. The ranges themselves, as (node, start, end) byte offsets from the tensor's base, are its
    ``_numa_bindings``: ``slot_nodes`` reads them, so a group's slots are exactly the pages bound to its node.
    """
    if nbytes == 0:
        tensor = torch.empty(0, dtype=torch.uint8)
        tensor._numa_bound_bytes = {}
        tensor._numa_bindings = []
        return tensor
    mapping = mmap.mmap(
        -1, -(-nbytes // HUGE_BYTES) * HUGE_BYTES + HUGE_BYTES, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    )
    if hasattr(mmap, "MADV_HUGEPAGE"):
        # THP "always" with defrag=madvise only gives a fault a huge page that is free without compaction; a madvised
        # mapping compacts for one. The CPU expert kernel touches a new 4 KiB page on nearly every weight load.
        mapping.madvise(mmap.MADV_HUGEPAGE)
    whole = torch.frombuffer(mapping, dtype=torch.uint8)
    offset = -whole.data_ptr() % HUGE_BYTES
    tensor = whole[offset : offset + nbytes]  # holds the mapping alive
    base = tensor.data_ptr()
    bound: Counter = Counter()
    applied: list[tuple[int, int, int]] = []
    byte_runs = [(node, first * row_bytes, (first + count) * row_bytes) for node, first, count in runs]
    for node, lo, hi in plan_bindings(nbytes, byte_runs):
        _mbind(base + lo, hi - lo, node)
        bound[node] += hi - lo
        applied.append((node, lo, hi))
    tensor._numa_bound_bytes = dict(bound)
    tensor._numa_bindings = applied
    return tensor


def node_cpus(node: int, root: str = _NODE_ROOT) -> frozenset[int]:
    """``node``'s CPUs from sysfs, less the cores kept free for NVMe interrupts (``RESERVED_CORES``)."""
    with open(os.path.join(root, f"node{node}", "cpulist")) as f:
        return frozenset(parse_cpu_list(f.read())) - RESERVED_CORES


def prefault_bound(tensor: torch.Tensor, *, threads_per_node: int = PREFAULT_THREADS_PER_NODE) -> None:
    """Fault in every page of an ``allocate_bound`` tensor without changing a byte, ``threads_per_node`` per node.

    Each node's bound bytes are cut into 2 MiB-aligned pieces, each faulted by a thread pinned to that node's CPUs
    (``node_cpus``), so the node's own cores zero its pages and do the reclaim and compaction its faults need. The
    pages follow the bindings, as a first touch would put them; ``MADV_POPULATE_WRITE`` faults them writable without
    writing (the call releases the GIL), and a kernel without it gets each page's first byte rewritten in place. Each
    piece's regions a fault left on 4 KiB pages are then collapsed into huge pages (``_collapse``).
    """
    nbytes = tensor.numel() * tensor.element_size()
    by_node: dict[int, list[tuple[int, int]]] = {}
    for node, lo, hi in tensor._numa_bindings:
        if lo < nbytes:
            by_node.setdefault(node, []).append((lo, min(hi, nbytes)))
    flat = tensor.view(-1).view(torch.uint8)
    tasks = [
        (flat[lo:hi], node_cpus(node))
        for node, ranges in by_node.items()
        for lo, hi in _prefault_pieces(ranges, parts=threads_per_node)
    ]
    if not tasks:
        return
    workers = min(len(tasks), threads_per_node * len(by_node))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tier-prefault") as pool:
        for future in [pool.submit(_populate, piece, cpus) for piece, cpus in tasks]:
            future.result()


def _prefault_pieces(ranges: Sequence[tuple[int, int]], *, parts: int) -> list[tuple[int, int]]:
    """``ranges`` (2 MiB-aligned starts) cut into about ``parts`` pieces of whole 2 MiB pages."""
    total = sum(hi - lo for lo, hi in ranges)
    step = -(-total // (max(parts, 1) * HUGE_BYTES)) * HUGE_BYTES
    return [(start, min(start + step, hi)) for lo, hi in ranges for start in range(lo, hi, step)]


def _populate(piece: torch.Tensor, cpus: frozenset[int]) -> None:
    try:
        os.sched_setaffinity(0, cpus)  # this pool thread only
    except OSError:
        # A cpuset without this node's CPUs: fault from where the thread runs; the pages still follow the binding.
        pass
    rc = _libc.madvise(
        ctypes.c_void_p(piece.data_ptr()), ctypes.c_size_t(piece.numel()), ctypes.c_int(_MADV_POPULATE_WRITE)
    )
    if rc != 0:
        err = ctypes.get_errno()
        if err != errno.EINVAL:
            raise OSError(err, f"MADV_POPULATE_WRITE of {piece.numel()} bytes failed: {os.strerror(err)}")
        piece[::PAGE_BYTES].add_(0)
    _collapse(piece)


def _collapse(piece: torch.Tensor) -> None:
    """Rebuild the 2 MiB regions of a faulted ``piece`` that a short node left on 4 KiB pages as huge pages.

    A registered buffer holding such a region does not coalesce, and registering the tier then goes quadratic (module
    docstring; run st2, F214). MADV_COLLAPSE (Linux 6.1+) copies a region's bytes into a huge page it allocates where
    the region's pages are, reclaiming and compacting for it; a region already huge is left alone. The range runs out
    to the 2 MiB boundary past the piece, inside the bound tail, so the last region collapses too. Best effort: a region
    it cannot collapse (EAGAIN, ENOMEM; EINVAL before 6.1) keeps its pages, as without this call.
    """
    length = -(-piece.numel() // HUGE_BYTES) * HUGE_BYTES
    _libc.madvise(ctypes.c_void_p(piece.data_ptr()), ctypes.c_size_t(length), ctypes.c_int(_MADV_COLLAPSE))


def node_free_mib(nodes: Iterable[int], root: str = _NODE_ROOT) -> dict[str, int]:
    """MiB free on each of ``nodes`` (sysfs), keyed by the node as a string for a JSON log."""
    return {str(node): node_memory(node, root)["free"] // MIB for node in nodes}


def vm_counters(
    names: Sequence[str] = (
        "compact_stall",
        "thp_fault_fallback",
        "pgsteal_direct",
        "thp_collapse_alloc",
        "thp_collapse_alloc_failed",
    ),
) -> dict[str, int]:
    """The named /proc/vmstat counters; empty where there is none."""
    if not os.path.exists("/proc/vmstat"):
        return {}
    with open("/proc/vmstat") as f:
        values = dict(line.split() for line in f)
    return {name: int(values[name]) for name in names if name in values}


# A slot belongs to a node holding this share of its bytes. Arbitrary: a layer's sign-vector slabs fit one 2 MiB page
# and so sit on one node, about 0.1% of a DeepSeek V4.1 slot; a slot across a seam holds far less on either node.
MIN_LOCAL = 0.99


def slot_nodes(slabs: Mapping[str, torch.Tensor], capacity: int, min_local: float = MIN_LOCAL) -> list[Optional[int]]:
    """Each of a layer's ``capacity`` slots' NUMA node, from the bindings ``allocate_bound`` applied to its slabs.

    A slot's bytes are its row of every named slab (an arena slab at its offset into the arena). It belongs to the
    node holding at least ``min_local`` of them; None, belonging to no NUMA group, when no node does. Raises ValueError
    for a slab allocated without a placement.
    """
    per_slot = [Counter() for _ in range(capacity)]
    for name, slab in slabs.items():
        owner = getattr(slab, "_expert_stream_slab_arena", slab)
        bindings = getattr(owner, "_numa_bindings", None)
        if bindings is None:
            raise ValueError(f"slab {name} has no NUMA bindings: it was allocated without a placement")
        if slab.shape[0] != capacity:
            raise ValueError(f"slab {name} has {slab.shape[0]} rows, not the layer's {capacity} slots")
        if capacity == 0 or slab.numel() == 0:
            continue
        row_bytes = slab.numel() * slab.element_size() // slab.shape[0]
        offset = slab.data_ptr() - owner.data_ptr()
        for slot in range(capacity):
            lo = offset + slot * row_bytes
            for node, start, end in bindings:
                overlap = min(lo + row_bytes, end) - max(lo, start)
                if overlap > 0:
                    per_slot[slot][node] += overlap
    owners: list[Optional[int]] = []
    for counts in per_slot:
        total = sum(counts.values())
        node, held = counts.most_common(1)[0] if counts else (None, 0)
        owners.append(node if total and held >= min_local * total else None)
    return owners


def group_ranges(rows: Sequence[Sequence[Optional[int]]], nodes: Sequence[int]) -> list[list[tuple[int, int]]]:
    """Per NUMA group (in ``nodes`` order), per row: the slot range [lo, hi) its node holds.

    ``rows[r]`` is ``slot_nodes``' answer for row r. Raises ValueError when a node's slots of a row are not one
    contiguous range, a slot names a node outside ``nodes``, or a group holds fewer than 2 slots of a row (it could
    not stage a miss and keep a hit at once).
    """
    ranges: list[list[tuple[int, int]]] = [[] for _ in nodes]
    for row, owners in enumerate(rows):
        stray = sorted({owner for owner in owners if owner is not None and owner not in nodes})
        if stray:
            raise ValueError(f"row {row}: slots on node {stray[0]}, which is not one of the tier's nodes {list(nodes)}")
        for group, node in enumerate(nodes):
            slots = [slot for slot, owner in enumerate(owners) if owner == node]
            if len(slots) < 2:
                raise ValueError(f"row {row}: node {node} holds {len(slots)} slots; a NUMA group needs at least 2")
            if slots[-1] + 1 - slots[0] != len(slots):
                raise ValueError(f"row {row}: node {node}'s slots are not one contiguous range")
            ranges[group].append((slots[0], slots[-1] + 1))
    return ranges


def address_policy(address: int) -> tuple[int, frozenset[int]]:
    """The memory policy governing ``address`` (mode, nodes), without faulting its page in."""
    mode = ctypes.c_int()
    mask = (ctypes.c_ulong * 16)()
    rc = _libc.syscall(
        ctypes.c_long(_syscall("get_mempolicy")),
        ctypes.byref(mode),
        mask,
        ctypes.c_ulong(16 * 64),
        ctypes.c_void_p(address),
        ctypes.c_ulong(_MPOL_F_ADDR),
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"get_mempolicy failed: {os.strerror(err)}")
    return mode.value, frozenset(i for i in range(16 * 64) if mask[i // 64] >> (i % 64) & 1)


def page_nodes(tensor: torch.Tensor, samples: int = 64) -> Counter:
    """Which NUMA node holds each of ``samples`` evenly spaced pages of ``tensor`` (negative: not resident)."""
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return Counter()
    first = tensor.data_ptr() // PAGE_BYTES * PAGE_BYTES
    last = (tensor.data_ptr() + nbytes - 1) // PAGE_BYTES * PAGE_BYTES
    n = max(1, min(samples, (last - first) // PAGE_BYTES + 1))
    pages = (ctypes.c_void_p * n)(*[first + (last - first) // PAGE_BYTES * i // max(n - 1, 1) * PAGE_BYTES for i in range(n)])
    status = (ctypes.c_int * n)()
    rc = _libc.syscall(
        ctypes.c_long(_syscall("move_pages")), ctypes.c_int(0), ctypes.c_ulong(n), pages, None, status, ctypes.c_int(0)
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"move_pages query failed: {os.strerror(err)}")
    return Counter(int(s) for s in status)
