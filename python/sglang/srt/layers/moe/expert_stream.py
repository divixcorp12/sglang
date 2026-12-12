"""Selected-expert streaming: stage only the routed experts' rows for the fused MoE.

A streamed MoE layer keeps its expert weights off the GPU (pageable or registered
host memory, or a file) and, per forward, gathers just the rows the router selected
into compact CUDA buffers that the fused-MoE kernel then reads.

  ExpertStreamer                 one layer's gather: eager (staging buffers, host
                                 syncs allowed) and graph (device-only, capturable)
  ExpertPinnedHostCache          bounded tier of pinned host rows that backs misses
  ExpertPinnedHostCacheManager   splits one global pinned-host budget across layers
  ExpertGatherStats              per-gather row and byte accounting

The hot cache (VRAM-resident rows) lives in ``expert_hot_cache.py``; row sources and
the host tier's slot tables live in ``expert_row_source.py`` and
``expert_host_tier.py``.

See MOE_EXPERT_TRANSFER.md, "Prefill staging and VRAM 2026-09-18".
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import json
import logging
import time
import weakref
from dataclasses import asdict, dataclass, fields, replace
from operator import index
from typing import TYPE_CHECKING, Callable, Dict, Iterable, Iterator, Mapping, Sequence, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.layers.moe import moe_side_stream
from sglang.srt.layers.moe.expert_dma import ExpertDMABackend, _aot_transfer_available
from sglang.srt.layers.moe.expert_engine.config import ExpertStreamConfig, stream_config
from sglang.srt.layers.moe.expert_format import (
    DenseLayerFormat,
    ExpertTensorSpec,
    graph_source_kind_of,
    iter_expert_streamers,
    pinned_tier_options_of,
    require_graph_gather_support,
    resolve_row_source_kind,
)
from sglang.srt.layers.moe.expert_host_tier import (
    HeldBackSlots,
    PinnedGatherResult,
    PinnedRowFills,
    PinnedSlotLRU,
    PinnedSlotTable,
    allocate_host_slab,
    allocate_host_slab_arena,
    quarantine_host_slabs,
    release_host_slabs,
    slab_startup_s,
)
from sglang.srt.layers.moe.expert_route_plan import NO_DEDUP_LIMIT as _NO_DEDUP_LIMIT
from sglang.srt.layers.moe.expert_route_plan import (
    plan_graph_routes_fused,
    should_dedup,
    supports_fused_graph_routes,
)
from sglang.srt.layers.moe.expert_row_plan import (
    ExpertRowPlan,
    ExpertRowPlanner,
    InGraphRowBackend,
    PinnedTierRowBackend,
)
from sglang.srt.layers.moe.expert_row_source import (
    ExpertRowSource,
    RowReadStats,
    TensorRowSource,
)
from sglang.srt.utils.cuda_host_registry import is_gpu_readable_host_tensor

if TYPE_CHECKING:
    from sglang.srt.layers.moe.expert_engine.formats import ExpertFormat
    from sglang.srt.layers.moe.host_numa import Placement

logger = logging.getLogger(__name__)

_STAGING: Dict[Tuple, torch.Tensor] = {}
_PINNED_STAGING: Dict[Tuple, torch.Tensor] = {}
_PINNED_INDEX: Dict[Tuple, torch.Tensor] = {}
_ARANGE_CACHE: Dict[Tuple, torch.Tensor] = {}
_LOGGED_SOURCE_SIGNATURES: set[Tuple] = set()
# The prefill fill reader lands rows in batches of this many (kBounceRows in
# kernels/jit/csrc/moe/expert_stream/host/reader_base.h); a split gather copies a
# chunk's filling rows at that grain.
_FILL_COPY_ROWS = 8

NVFP4_STREAM_TENSORS = (
    "w13_weight",
    "w2_weight",
    "w13_blockscale_swizzled",
    "w2_blockscale_swizzled",
    "g1_alphas",
    "g2_alphas",
)
# Sentinel for ExpertStreamer's row_source default: resolve it from
# tiers.row_source.
_DEFAULT_ROW_SOURCE = object()


@dataclass(frozen=True)
class ExpertGatherStats:
    """Rows and bytes one gather actually moved, after deduplication.

    ``ExpertStreamer.last_gather_stats`` holds the latest one. An all-hot gather only
    remaps slots and has no transfer bytes. ``source_bytes`` counts misses read from
    backing tensors, whether their source device is CPU or CUDA. ``routed_rows`` and
    ``routed_miss_rows`` count routes with multiplicity; ``unique_miss_rows`` counts
    the distinct missed experts actually gathered. The ``host_read_*`` fields sum the
    row sources' ``RowReadStats`` for the gather. ``host_fill_rows`` counts the rows
    ``prefill_fills`` read for the gather before it ran (the tier's ``row_fills``):
    the gather then finds them in the pinned tier, so they are among its
    ``pinned_host_hit_rows``, not its ``pinned_host_miss_rows`` or ``host_read_rows``.

    The stats are constructed positionally, so new fields must be trailing and
    defaulted.
    """

    requested_rows: int = 0
    hot_hit_rows: int = 0
    miss_rows: int = 0
    d2d_bytes: int = 0
    h2d_bytes: int = 0
    source_bytes: int = 0
    pinned_host_hit_rows: int = 0
    pinned_host_miss_rows: int = 0
    pinned_host_populated_bytes: int = 0

    transfer_wait_ns: int = 0
    gather_fallback_used: bool = False
    copy_engine_bytes: int = 0
    routed_rows: int = 0
    routed_miss_rows: int = 0
    unique_miss_rows: int = 0
    host_read_rows: int = 0
    host_read_file_bytes: int = 0
    host_read_split_bytes: int = 0
    host_read_ns: int = 0
    host_split_ns: int = 0
    host_fill_rows: int = 0
    # Hot-cache misses staged from a layer-major pass's residency buffer instead of being read.
    residency_hit_rows: int = 0


def _sum_gather_stats(stats: Sequence[ExpertGatherStats]) -> ExpertGatherStats:
    """Add gather stats field by field; a fallback in any gather marks the sum."""
    values = {}
    for field in fields(ExpertGatherStats):
        items = [getattr(item, field.name) for item in stats]
        values[field.name] = any(items) if isinstance(items[0], bool) else sum(items)
    return ExpertGatherStats(**values)


def host_row_of_source(
    slots: list[int], hits: list[bool], in_place: bool | None = None
) -> list[int]:
    """The staging row ``_gather_cached`` gives each source.

    ``slots`` and ``hits`` are its hot-cache lookup, read to the host. Returns the hot
    slot itself when every source hits, else misses first and then hits, each in
    source order. ``in_place`` (default: every source hits) is False when some hits
    are prefill-residency rows, which are staged like the hot hits are on a miss.
    """
    if all(hits) if in_place is None else in_place:
        return list(slots)
    order = [i for i, hit in enumerate(hits) if not hit] + [
        i for i, hit in enumerate(hits) if hit
    ]
    row_of_source = [0] * len(slots)
    for row, source in enumerate(order):
        row_of_source[source] = row
    return row_of_source


@dataclass
class PinnedHostCacheStats:
    """Cumulative counters of one ``ExpertPinnedHostCache``."""

    lookup_hits: int = 0
    lookup_misses: int = 0
    populated_rows: int = 0
    populated_bytes: int = 0
    evictions: int = 0


def _host_use(method):
    """Run a pinned-tier method inside ``self.host_use()``."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.host_use():
            return method(self, *args, **kwargs)

    return wrapper


class ExpertPinnedHostCache:
    """Bounded, on-demand pinned host rows of one streamed expert layer.

    Each host tensor gets one page-aligned slab, registered with CUDA and sized to
    exactly ``capacity`` rows (PyTorch's pinned allocator would round each slab up to
    a power of two). ``tiers.uring.slab_arena`` places all slabs in
    one registered allocation instead, keeping page-aligned starts and the same
    tensor layouts for fixed-buffer vectored I/O.

    ``device`` holds the expert-to-slot lookup. It defaults to the layer's CUDA
    source device, else the current CUDA device; a CPU ``device`` keeps the tier on
    the host with unregistered slabs, so it runs without a GPU.

    Eviction: ``is_pinned(expert_id)`` protects experts from eviction. ``slot_table``
    replaces the default ``PinnedSlotLRU``; such a table chooses its own victims, so
    ``is_pinned`` then only sizes requests (``evictable_rows``) and the table must
    protect the same experts itself.

    Reads: ``row_fills`` (the native slot table's fills) reads missing rows in
    place of the streamer's row source. ``ensure_rows`` reads through it, and
    ``prefetch_rows`` starts a layer's reads ahead of its chunked gather, which then
    waits per chunk for only its own rows. None keeps every read synchronous.

    Threading: every access to the slot map or the slabs from the host runs inside
    ``host_use()``, which lets the slot table's owner pause around it.
    """

    # Diagnostic only: an NVTX range around the host index sync (trace.sync_wait_nvtx).
    _sync_wait_nvtx = False

    def __init__(
        self,
        streamer: ExpertStreamer,
        capacity: int,
        *,
        device: torch.device | str | None = None,
        is_pinned: Callable[[int], bool] | None = None,
        slot_table: PinnedSlotTable | None = None,
        placement: Placement = (),
        row_fills: PinnedRowFills | None = None,
        config: ExpertStreamConfig | None = None,
    ):
        config = stream_config() if config is None else config
        capacity = index(capacity)
        # Past the expert count only for a table that holds slots back: the extra slots are what it holds.
        if capacity < 0 or (capacity > streamer.num_experts and not isinstance(slot_table, HeldBackSlots)):
            raise ValueError("pinned host cache capacity must be within expert count")
        self.streamer = streamer
        self.capacity = capacity
        self.cached_names = tuple(
            spec.name for spec in streamer.specs if spec.residence == "host"
        )
        if capacity and not self.cached_names:
            raise ValueError(
                "pinned host cache requires at least one CPU source tensor"
            )
        self.bytes_per_expert = streamer.host_bytes_per_expert
        self.residency_bytes = capacity * self.bytes_per_expert
        if device is None:
            devices = {
                streamer.source(spec.name).device
                for spec in streamer.specs
                if spec.residence == "device"
            }
            if len(devices) > 1:
                raise ValueError("pinned host cache CUDA sources must share one device")
            device = next(
                iter(devices), torch.device("cuda", torch.cuda.current_device())
            )
        self.device = torch.device(device)
        register = self.device.type == "cuda"
        self.tensors: dict[str, torch.Tensor] = {}
        registered: list[torch.Tensor] = []
        try:
            if config.tiers.uring.slab_arena:
                self.tensors = allocate_host_slab_arena(
                    capacity,
                    {
                        name: (streamer.spec(name).row_shape, streamer.spec(name).dtype)
                        for name in self.cached_names
                    },
                    register=register,
                    placement=placement,
                )
                if register:
                    registered.extend(
                        slab for slab in self.tensors.values() if slab.numel()
                    )
            else:
                for name in self.cached_names:
                    spec = streamer.spec(name)
                    slab = allocate_host_slab(
                        capacity,
                        spec.row_shape,
                        spec.dtype,
                        register=register,
                        placement=placement,
                    )
                    self.tensors[name] = slab
                    if register and slab.numel():
                        registered.append(slab)
        except BaseException:
            release_host_slabs(registered)
            raise
        # Unregisters the slabs when the cache is collected, at exit, or on close().
        self._release_slabs = weakref.finalize(self, release_host_slabs, registered)
        # Seconds per startup step, summed over this tier's allocations (expert_host_tier's _startup_s).
        self.startup_s = slab_startup_s(self.tensors.values())
        row_source = streamer.row_source
        if row_source is not None:
            began = time.perf_counter()
            row_source.register_destinations(self.tensors.values())
            self.startup_s["uring_register"] = time.perf_counter() - began
        self.expert_to_slot = torch.full(
            (streamer.num_experts,), -1, dtype=torch.long, device=self.device
        )
        self.is_pinned = is_pinned
        if slot_table is not None and hasattr(slot_table, "bind_capacity"):
            # A table built before the tier's size was known (a format's
            # pinned_tier_options) learns it here.
            slot_table.bind_capacity(capacity)
        if slot_table is not None and slot_table.capacity != capacity:
            raise ValueError(
                f"pinned slot table capacity {slot_table.capacity} does not match "
                f"the tier's {capacity} rows"
            )
        self._lru = (
            slot_table
            if slot_table is not None
            else PinnedSlotLRU(capacity, is_pinned=is_pinned)
        )
        self.stats = PinnedHostCacheStats()
        self.row_fills = row_fills
        self._sync_wait_nvtx = config.trace.sync_wait_nvtx
        # The running prefetch's claim order by expert (fill_wait counts rows in that
        # order); None when none runs.
        self._fill_order: dict[int, int] | None = None
        streamer.pinned_host_cache = self

    @staticmethod
    def capacity_for_budget(streamer: ExpertStreamer, budget_bytes: int) -> int:
        """Round a byte budget down to the number of complete expert rows."""
        budget_bytes = index(budget_bytes)
        if budget_bytes < 0:
            raise ValueError("pinned host cache byte budget cannot be negative")
        if streamer.host_bytes_per_expert == 0:
            return 0
        return min(streamer.num_experts, budget_bytes // streamer.host_bytes_per_expert)

    @property
    def slot_to_expert(self) -> list[int]:
        return self._lru.slot_to_expert

    @property
    def _expert_to_slot(self) -> dict[int, int]:
        # ExpertHotCache._prepare_promotion reads resident slots through this.
        return self._lru.expert_to_slot

    @contextlib.contextmanager
    def host_use(self) -> Iterator[None]:
        """Hold the slot table's use: ``before_host_use``, then ``after_host_use``.

        Every host read of the slot map or the slabs, and every copy that reads slots
        chosen here, belongs inside one. Host uses nest (``lookup``, ``ensure_rows``,
        ``copy_rows`` and ``gather_rows`` each open one) and both hooks run again per
        level, so a table whose owner must pause counts depth and acts only on the
        outermost pair.
        """
        self._lru.before_host_use(self)
        try:
            yield
        finally:
            self._lru.after_host_use(self)

    def close(self) -> None:
        """Unregister the slabs; the cache must not be used afterwards."""
        self._release_slabs()

    def quarantine(self) -> None:
        """Keep every slab registered and alive until the process ends.

        For when a GPU reader of unknown state may still run
        (analysis/dsv41-drive/LEASE_PROTOCOL.md, "Shutdown"). The finalizer that
        unregisters the slabs is detached, or it would undo this; ``close`` is then a
        no-op.
        """
        self._release_slabs.detach()
        quarantine_host_slabs(self.tensors.values())

    def evictable_rows(self) -> int:
        """Slots a request can use: capacity minus the table's reserved slots and the residents ``is_pinned`` protects.

        A native table reserves each row's staging slots for the in-graph miss lanes; no read admits an expert there.
        """
        room = self.capacity - getattr(self._lru, "reserved_rows", 0)
        if self.is_pinned is None:
            return room
        return room - sum(
            1 for expert_id in self._lru.expert_to_slot if self.is_pinned(expert_id)
        )

    def _refresh_mapping(self) -> None:
        """Push the slot table's expert-to-slot map to ``self.expert_to_slot``."""
        self.expert_to_slot.copy_(
            torch.tensor(
                self._lru.mapping(self.streamer.num_experts),
                dtype=torch.long,
                device=self.device,
            )
        )

    @_host_use
    def lookup(self, source_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return each expert's slot (-1 on a miss) and its hit mask.

        Touches the hits in the slot table and counts hit and miss rows.
        """
        if source_ids.device != self.device:
            raise ValueError(
                "selected expert IDs must use the pinned cache CUDA device"
            )
        slots = self.expert_to_slot[source_ids.long()]
        hit_mask = slots >= 0
        hit_ids = source_ids[hit_mask].tolist()
        for expert_id in hit_ids:
            self._lru.touch(int(expert_id))
        self.stats.lookup_hits += len(hit_ids)
        self.stats.lookup_misses += source_ids.numel() - len(hit_ids)
        return slots, hit_mask

    @_host_use
    def ensure_rows(
        self, source_ids: torch.Tensor, protected: Iterable[int] = ()
    ) -> None:
        """Read missing source rows into pinned slots, evicting the least recently used.

        The requested experts, and any others in ``protected`` (a caller's whole
        chunk), are evicted only when nothing else can be.
        """
        if not self.cached_names or self.capacity == 0 or source_ids.numel() == 0:
            return
        requested = list(dict.fromkeys(int(value) for value in source_ids.tolist()))
        missing = [expert_id for expert_id in requested if expert_id not in self._lru]
        if not missing:
            return
        protected = frozenset(requested).union(int(value) for value in protected)
        if self.row_fills is not None:
            self._fill_rows(missing, protected)
            return
        assignments = []
        evictions = 0
        # Assignment and read are one transaction: on failure every slot assigned here
        # is freed, so no expert stays mapped to a slot that was never read.
        try:
            for expert_id in missing:
                slot, evicted = self._lru.assign(expert_id, protected)
                evictions += evicted is not None
                assignments.append((expert_id, slot))
            # More misses than slots reassign a slot within this call. Read only the
            # slot's final expert: batched file reads complete in any order.
            final_slots = {slot: expert_id for expert_id, slot in assignments}
            source_ids_cpu = torch.tensor(list(final_slots.values()), dtype=torch.long)
            slots_cpu = torch.tensor(list(final_slots), dtype=torch.long)
            self.streamer.read_host_rows(
                source_ids_cpu,
                {name: self.tensors[name] for name in self.cached_names},
                slots_cpu,
            )
        except BaseException:
            for slot in dict.fromkeys(slot for _, slot in assignments):
                self._lru.release(slot)
            self._refresh_mapping()
            raise
        self._refresh_mapping()
        self.stats.evictions += evictions
        self.stats.populated_rows += len(final_slots)
        self.stats.populated_bytes += len(final_slots) * self.bytes_per_expert

    def _fill_rows(self, missing: list[int], protected: frozenset[int]) -> None:
        """``ensure_rows`` through ``row_fills``: claim and read ``missing`` now.

        Ends any running prefetch first.
        """
        self.finish_fills()
        began = time.perf_counter_ns()
        slots, evictions = self.row_fills.fill_begin(missing, protected, True)
        landed = self.row_fills.fill_end()
        # Counts as read time (the thread blocked reading); there is no split time.
        self.streamer._record_read(
            RowReadStats(rows=len(slots), read_ns=time.perf_counter_ns() - began)
        )
        self._refresh_mapping()
        if not landed:
            raise RuntimeError(
                f"reading pinned host rows of experts {missing[: len(slots)]} failed"
            )
        if len(slots) < len(missing):
            raise RuntimeError(
                "every pinned host slot holds a protected or leased expert"
            )
        self.stats.evictions += evictions
        self.stats.populated_rows += len(slots)
        self.stats.populated_bytes += len(slots) * self.bytes_per_expert

    @_host_use
    def holds(self, expert_id: int) -> bool:
        """Whether the tier holds ``expert_id``'s row now (host bookkeeping only)."""
        return int(expert_id) in self._lru

    def prefetch_rows(self, expert_ids: Sequence[int], protected: Iterable[int]) -> int:
        """Start reading the non-resident experts of ``expert_ids``, in that order.

        Returns how many were claimed. ``row_fills`` only, inside a host use the caller
        holds until ``finish_fills``: the reads run while the caller gathers, and
        ``gather_rows`` waits per chunk for only its own rows. Slots are claimed until
        one has no victim outside ``protected``; ``gather_rows`` admits the rest.
        """
        self.finish_fills()
        missing = [
            expert_id
            for expert_id in dict.fromkeys(int(e) for e in expert_ids)
            if expert_id not in self._lru
        ]
        if not missing:
            return 0
        slots, evictions = self.row_fills.fill_begin(
            missing, [int(e) for e in protected], False
        )
        self._fill_order = {
            expert_id: position
            for position, expert_id in enumerate(missing[: len(slots)])
        }
        self._refresh_mapping()
        self.stats.evictions += evictions
        self.stats.populated_rows += len(slots)
        self.stats.populated_bytes += len(slots) * self.bytes_per_expert
        return len(slots)

    def finish_fills(self) -> None:
        """Join the running prefetch, if any; raise if it failed.

        Rows that did not land were released.
        """
        if self._fill_order is None:
            return
        self._fill_order = None
        if not self.row_fills.fill_end():
            self._refresh_mapping()
            raise RuntimeError("a prefetch of pinned host rows failed")

    def _await_fills(self, expert_ids: Iterable[int]) -> None:
        """Wait until the prefetched rows among ``expert_ids`` are in their slabs."""
        order = self._fill_order
        if order is None:
            return
        self._wait_fill(
            max((order.get(expert_id, -1) for expert_id in expert_ids), default=-1) + 1
        )

    def _wait_fill(self, rows: int) -> None:
        """Wait until the first ``rows`` rows of the prefetch's claim order landed."""
        if rows:
            began = time.perf_counter_ns()
            self.row_fills.fill_wait(rows)
            # Only the wait is on this thread; the reads overlap the gather.
            self.streamer._record_read(
                RowReadStats(read_ns=time.perf_counter_ns() - began)
            )

    def _filling_positions(self, chunk_ids: list[int]) -> list[int]:
        """Positions in ``chunk_ids`` of prefetched rows not landed yet, in claim order.

        Empty when no prefetch runs.
        """
        order = self._fill_order
        if order is None:
            return []
        landed = self.row_fills.fill_landed()
        filling = [
            i
            for i, expert_id in enumerate(chunk_ids)
            if order.get(expert_id, -1) >= landed
        ]
        return sorted(filling, key=lambda i: order[chunk_ids[i]])

    def _copy_as_filled(
        self,
        chunk: torch.Tensor,
        chunk_ids: list[int],
        outputs: dict[str, torch.Tensor],
        filling: list[int],
    ) -> None:
        """Copy the chunk's landed rows now, then its ``filling`` rows as they land.

        Copies a batch at a time; the same bytes go to the same rows as one unsplit
        copy. The stream is idle here (``gather_rows``' ``.item()``), so the one
        row-index copy for the chunk costs no wait; each copy takes a slice of it.
        """
        filling_set = set(filling)
        ready = [i for i in range(len(chunk_ids)) if i not in filling_set]
        rows = torch.tensor(ready + filling, dtype=torch.int64, device=chunk.device)
        if ready:
            self.copy_rows(chunk, outputs, rows=rows[: len(ready)])
        claims = [self._fill_order[chunk_ids[i]] for i in filling]
        done = 0
        while done < len(filling):
            # The reader lands rows in claim order, _FILL_COPY_ROWS per batch: wait for
            # the next batch, then copy every row landed by then.
            self._wait_fill(claims[min(done + _FILL_COPY_ROWS, len(filling)) - 1] + 1)
            upto = bisect.bisect_left(claims, self.row_fills.fill_landed())
            if not ready and done == 0 and upto == len(filling):
                self.copy_rows(chunk, outputs)
            else:
                self.copy_rows(
                    chunk, outputs, rows=rows[len(ready) + done : len(ready) + upto]
                )
            done = upto

    def _splits(self, outputs: dict[str, torch.Tensor]) -> bool:
        """Whether ``copy_rows`` can copy named rows into ``outputs``.

        The non-contiguous fallback cannot.
        """
        return all(
            outputs[name].device.type == "cpu"
            or (self.tensors[name].is_contiguous() and outputs[name].is_contiguous())
            for name in self.cached_names
        )

    @_host_use
    def copy_rows(
        self,
        source_ids: torch.Tensor,
        outputs: dict[str, torch.Tensor],
        rows: torch.Tensor | None = None,
    ) -> bool:
        """Gather resident pinned rows into CUDA (on a CPU tier, CPU) ``outputs``.

        ``rows`` limits the copy to those output rows (int64, on ``source_ids``'
        device), each from ``source_ids`` at the same position; other rows are left
        as they are, and the non-contiguous fallback refuses it. Returns whether the
        fallback ran.
        """
        if source_ids.numel() == 0:
            return False
        slots = self.expert_to_slot[source_ids.long()]
        row_slots = None if rows is None else slots[rows]
        fallback_used = False
        for name in self.cached_names:
            source = self.tensors[name]
            output = outputs[name]
            if output.device.type == "cpu":
                if rows is None:
                    torch.index_select(source, 0, slots.cpu(), out=output)
                else:
                    output[rows.cpu()] = torch.index_select(source, 0, row_slots.cpu())
            elif source.is_contiguous() and output.is_contiguous():
                row_bytes = source.numel() * source.element_size() // self.capacity
                if rows is None:
                    _gather_host_rows_kernel[
                        (source_ids.numel(), triton.cdiv(row_bytes, 1024))
                    ](
                        source.view(torch.uint8),
                        slots,
                        output.view(torch.uint8),
                        row_bytes,
                        BLOCK=1024,
                    )
                else:
                    _gather_host_rows_to_kernel[
                        (rows.numel(), triton.cdiv(row_bytes, 1024))
                    ](
                        source.view(torch.uint8),
                        row_slots,
                        rows,
                        output.view(torch.uint8),
                        row_bytes,
                        BLOCK=1024,
                    )
            else:
                if rows is not None:
                    raise ValueError(
                        "a copy to named rows needs contiguous pinned rows and outputs"
                    )
                fallback_used = True
                slots_cpu = _copy_indices_to_cpu(slots, source_ids.numel(), self._sync_wait_nvtx)
                host_output = _pinned_staging_buffer(
                    ("pinned_host_cache_fallback", name),
                    source_ids.numel(),
                    max(source_ids.numel(), _NO_DEDUP_LIMIT),
                    tuple(source.shape[1:]),
                    source.dtype,
                )
                torch.index_select(source, 0, slots_cpu, out=host_output)
                output.copy_(host_output, non_blocking=True)
        return fallback_used

    @_host_use
    def gather_rows(
        self, source_ids: torch.Tensor, outputs: dict[str, torch.Tensor]
    ) -> PinnedGatherResult:
        """Copy the rows of ``source_ids`` into the leading rows of ``outputs``.

        Misses are admitted and copied chunk by chunk. Each chunk is sized when it
        starts, from ``evictable_rows()``: residents ``is_pinned`` protects never make
        room, and an admitted row may itself become protected (an inclusive hierarchy
        pins rows the hot cache reserves), so the room shrinks during a call. A chunk
        holds at most that many distinct experts, all protected while it is admitted,
        and its rows are checked resident before its copy, so no copy reads slot -1.

        A call that fits in one chunk is ``lookup``, ``ensure_rows``, ``copy_rows``,
        plus that residency check. With no evictable slot, a chunk with misses raises;
        an all-hit chunk is still copied. Each chunk's hit count (``.item()``) syncs
        the stream on the host, so the previous chunk's copy has run before its slots
        can be refilled.
        """
        if self.capacity == 0:
            raise ValueError("pinned host cache has no rows")
        hit_rows = 0
        miss_rows = 0
        populated_before = self.stats.populated_bytes
        fallback_used = False
        total = source_ids.numel()
        start = 0
        while start < total:
            evictable = self.evictable_rows()
            chunk_rows = total - start
            if (
                evictable >= 1
                and chunk_rows > evictable
                and torch.unique(source_ids[start:]).numel() > evictable
            ):
                chunk_rows = evictable
            chunk = source_ids[start : start + chunk_rows]
            _, hit_mask = self.lookup(chunk)
            chunk_hits = int(hit_mask.sum().item())
            hit_rows += chunk_hits
            miss_rows += chunk.numel() - chunk_hits
            chunk_ids = [int(value) for value in chunk.tolist()]
            if chunk_hits < chunk.numel():
                if evictable < 1:
                    raise RuntimeError(
                        "every pinned host slot holds a protected expert"
                    )
                self.ensure_rows(chunk[~hit_mask], protected=chunk_ids)
            lost = sorted(
                {expert_id for expert_id in chunk_ids if expert_id not in self._lru}
            )
            if lost:
                raise RuntimeError(
                    f"pinned host rows of experts {lost} were evicted before their copy"
                )
            chunk_outputs = {
                name: output[start : start + chunk_rows]
                for name, output in outputs.items()
            }
            filling = self._filling_positions(chunk_ids)
            if filling and self._splits(chunk_outputs):
                self._copy_as_filled(chunk, chunk_ids, chunk_outputs, filling)
            else:
                self._await_fills(chunk_ids)
                fallback_used = self.copy_rows(chunk, chunk_outputs) or fallback_used
            start += chunk_rows
        return PinnedGatherResult(
            hit_rows,
            miss_rows,
            self.stats.populated_bytes - populated_before,
            fallback_used,
        )


def pinned_host_placement(budget_bytes: int, *, config: ExpertStreamConfig | None = None) -> Placement:
    """Parse ``tiers.pinned_host_numa_mb`` and check it against the budget and nodes.

    Returns () when unset. ``config`` defaults to the process's ``stream_config()``.
    """
    from sglang.srt.layers.moe.host_numa import check_capacity, parse_placement

    config = stream_config() if config is None else config
    placement = parse_placement(config.tiers.pinned_host_numa_mb)
    if not placement:
        return ()
    placed = sum(nbytes for _, nbytes in placement)
    if placed != budget_bytes:
        raise ValueError(
            f"SGLANG_EXPERT_STREAM_PINNED_HOST_NUMA_MB places {placed >> 20} MiB but "
            f"SGLANG_EXPERT_STREAM_PINNED_HOST_MB is {budget_bytes >> 20} MiB; they must agree"
        )
    check_capacity(placement)
    return placement


def _placement_report(placement: Placement, caches) -> dict | None:
    """Report the tier's NUMA placement for the startup log.

    Returns the requested MiB per node, the bytes actually bound per node (node
    changes round to 2 MiB, see ``host_numa``) and how many sampled tier pages each
    node holds (-2: not yet resident). None when no placement was requested.
    """
    if not placement:
        return None
    from collections import Counter

    from sglang.srt.layers.moe.host_numa import page_nodes

    bound, owners = Counter(), {}
    for cache in caches:
        for slab in cache.tensors.values():
            owner = getattr(slab, "_expert_stream_slab_arena", slab)
            owners[id(owner)] = owner
    for owner in owners.values():
        bound.update(getattr(owner, "_numa_bound_bytes", {}))
    sampled = Counter()
    try:
        for cache in caches:
            for slab in cache.tensors.values():
                sampled.update(page_nodes(slab, samples=16))
    except OSError as error:  # diagnostic only; the tier is already bound
        sampled = Counter({f"unavailable: {error.strerror}": 0})
    return {
        "bound_bytes": {str(node): nbytes for node, nbytes in sorted(bound.items())},
        "mib": {str(node): nbytes >> 20 for node, nbytes in placement},
        "sampled_pages": {str(node): count for node, count in sorted(sampled.items())},
    }


# A slot across a NUMA seam belongs to no group (host_numa.slot_nodes). Each slab's node change rounds to 2 MiB, so a
# group loses at most one slot at its seam while every big slab's row is over 2 MiB; the second slot is margin.
_FULL_LAYER_SEAM_SLOTS = 2


def pinned_full_layers(*, config: ExpertStreamConfig | None = None) -> tuple[int, ...]:
    """``tiers.pinned_host_full_layers`` as sorted layer ids; raises ValueError for a negative or repeated id.

    The config already refused a non-integer id. ``config`` defaults to the process's ``stream_config()``.
    """
    config = stream_config() if config is None else config
    ids = list(config.tiers.pinned_host_full_layers)
    if len(set(ids)) != len(ids) or any(layer_id < 0 for layer_id in ids):
        raise ValueError(f"SGLANG_EXPERT_STREAM_PINNED_HOST_FULL_LAYERS lists distinct nonnegative layer ids, got {ids}")
    return tuple(sorted(ids))


# The streamed layer ids, recorded when the pinned tier is built (ExpertPinnedHostCacheManager.from_model); None
# before. The RAM prefetch's pool, its held-back slots and its cores are all decided after that build.
_streamed_layer_ids: frozenset[int] | None = None


def record_streamed_layers(layer_ids: Iterable[int] | None) -> None:
    global _streamed_layer_ids
    _streamed_layer_ids = None if layer_ids is None else frozenset(layer_ids)


def model_fully_pinned(*, config: ExpertStreamConfig | None = None) -> bool:
    """True when ``tiers.pinned_host_full_layers`` covers every streamed layer: every expert is mapped in RAM, so
    nothing is ever read from NVMe after startup. No RAM miss can happen, so the RAM-miss staging slots are off
    (the service's staging_width is 0), and the RAM prefetch has nothing to read and only costs its pool slots,
    its scoring and its cores (ram_prefetch_active). False until the tier records its streamed layers."""
    if not _streamed_layer_ids:
        return False
    return _streamed_layer_ids <= set(pinned_full_layers(config=config))


def ram_prefetch_active(*, config: ExpertStreamConfig | None = None) -> bool:
    """``prefetch.ram.enabled``, off when the model is fully pinned (model_fully_pinned): nothing is left to read."""
    config = stream_config() if config is None else config
    return config.prefetch.ram.enabled and not model_fully_pinned(config=config)


def ram_prefetch_spec_share(*, config: ExpertStreamConfig | None = None) -> int:
    """The RAM prefetch pool's slots per row and NUMA group: ``prefetch.ram.spec_share`` while it runs."""
    config = stream_config() if config is None else config
    return config.prefetch.ram.spec_share if ram_prefetch_active(config=config) else 0


def full_layer_group_rows(num_experts: int, *, groups: int, held_back: int) -> list[int]:
    """Slots per NUMA group of a tier that maps every expert at once.

    Group g holds the experts homed on it (expert % groups, as the RAM-miss wire homes them), plus the slots its
    table holds back, plus the seam margin when there are several groups.
    """
    seam = _FULL_LAYER_SEAM_SLOTS if groups > 1 else 0
    return [len(range(g, num_experts, groups)) + held_back + seam for g in range(groups)]


def _buy_full_layers(
    full: Mapping[int, tuple[list[int], int]], *, budget_bytes: int, placement: Placement
) -> tuple[dict[int, Placement], int, Placement]:
    """Buy each full layer's group rows out of the budget, group g's rows on the placement's g-th node.

    ``full`` maps a layer id to (rows per group, bytes per row). Returns each full layer's own placement (empty when
    the tier is unplaced), and the budget and placement left for the other layers. Raises ValueError when the
    budget, or a node's share of it, cannot buy them.
    """
    used = [0] * max(len(placement), 1)
    placements = {}
    for layer_id, (rows, row_bytes) in full.items():
        for group, count in enumerate(rows):
            used[group] += count * row_bytes
        placements[layer_id] = tuple((node, count * row_bytes) for (node, _), count in zip(placement, rows))
    if not placement:
        if used[0] > budget_bytes:
            raise ValueError(
                f"SGLANG_EXPERT_STREAM_PINNED_HOST_FULL_LAYERS needs {used[0] >> 20} MiB but "
                "SGLANG_EXPERT_STREAM_PINNED_HOST_MB is "
                f"{budget_bytes >> 20} MiB: raise the budget or list fewer layers"
            )
        return placements, budget_bytes - used[0], ()
    short = [
        f"node {node} needs {used[group] >> 20} MiB of its {nbytes >> 20} MiB"
        for group, (node, nbytes) in enumerate(placement)
        if used[group] > nbytes
    ]
    if short:
        raise ValueError(
            "SGLANG_EXPERT_STREAM_PINNED_HOST_FULL_LAYERS does not fit SGLANG_EXPERT_STREAM_PINNED_HOST_NUMA_MB: "
            + "; ".join(short)
            + ": raise those nodes' MiB or list fewer layers"
        )
    rest = tuple((node, nbytes - used[group]) for group, (node, nbytes) in enumerate(placement))
    return placements, budget_bytes - sum(used), rest


def _round_robin_capacities(streamers: Mapping[int, ExpertStreamer], budget_bytes: int) -> dict[int, int]:
    """Rows per layer: one complete expert row at a time, round-robin in ascending layer id, until the budget or the
    layer's expert count runs out."""
    capacities = {layer_id: 0 for layer_id in streamers}
    remaining = budget_bytes
    progress = True
    while progress:
        progress = False
        for layer_id in sorted(streamers):
            streamer = streamers[layer_id]
            if capacities[layer_id] >= streamer.num_experts:
                continue
            if streamer.host_bytes_per_expert > remaining:
                continue
            capacities[layer_id] += 1
            remaining -= streamer.host_bytes_per_expert
            progress = True
    return capacities


def _tier_options(streamer: ExpertStreamer) -> Mapping:
    return pinned_tier_options_of(streamer.format, streamer.layer)


def _held_back(options: Mapping) -> int:
    """Slots per NUMA group the layer's slot table holds back (HeldBackSlots); 0 for any other table."""
    table = options.get("slot_table")
    return table.held_back_per_group() if isinstance(table, HeldBackSlots) else 0


def _tier_memory(nodes: Sequence[int]) -> dict:
    """Each node's free MiB and the reclaim counters, to compare before and after the tier is built."""
    from sglang.srt.layers.moe.host_numa import node_free_mib, vm_counters

    return {"free_mib": node_free_mib(nodes), "vmstat": vm_counters()}


def _startup_phases(caches: Iterable[ExpertPinnedHostCache], *, nodes: Sequence[int], before: dict, wall_s: float) -> dict:
    """The tier's startup seconds per step, summed over its layers, with the memory state around it: a slow start
    says which step took the time and how short of free memory each node was."""
    seconds: dict[str, float] = {}
    for cache in caches:
        for step, value in cache.startup_s.items():
            seconds[step] = seconds.get(step, 0.0) + value
    after = _tier_memory(nodes)
    return {
        "seconds": {step: round(value, 2) for step, value in seconds.items()},
        "wall_s": round(wall_s, 2),
        "node_free_mib": {"before": before["free_mib"], "after": after["free_mib"]},
        "vmstat_delta": {
            name: value - before["vmstat"][name] for name, value in after["vmstat"].items() if name in before["vmstat"]
        },
    }


class ExpertPinnedHostCacheManager:
    """Splits one global pinned-host byte budget across a model's streamed layers.

    The layers in ``tiers.pinned_host_full_layers`` are bought first, each with a slot for every expert per NUMA
    group plus what its table holds back. The rest of the budget is handed out one complete expert row at a time,
    round-robin over the other layers in ascending layer id, so every layer's tier grows evenly until the budget or
    the layer's expert count runs out.
    """

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, budget_bytes: int, *, config: ExpertStreamConfig | None = None
    ) -> ExpertPinnedHostCacheManager | None:
        """Build one cache per streamed layer from ``budget_bytes``.

        Returns None when the budget is zero or buys no complete row. ``config`` defaults to the process's
        ``stream_config()``.
        """
        config = stream_config() if config is None else config
        budget_bytes = index(budget_bytes)
        if budget_bytes == 0:
            return None
        if budget_bytes < 0:
            raise ValueError("pinned host cache byte budget cannot be negative")
        streamers = {}
        for streamer in iter_expert_streamers(model):
            if streamer.host_bytes_per_expert == 0:
                continue
            layer_id = index(streamer.layer_id)
            if layer_id < 0 or layer_id in streamers:
                raise ValueError(
                    "pinned host cache requires unique nonnegative layer IDs"
                )
            streamers[layer_id] = streamer
        if not streamers:
            return None
        placement = pinned_host_placement(budget_bytes, config=config)
        full = pinned_full_layers(config=config)
        unknown = sorted(set(full) - set(streamers))
        if unknown:
            raise ValueError(
                f"SGLANG_EXPERT_STREAM_PINNED_HOST_FULL_LAYERS names layers {unknown}, which are not streamed layers "
                f"{sorted(streamers)}"
            )
        # Before the full layers' tables report what they hold back: it includes the RAM prefetch's pool.
        record_streamed_layers(streamers)
        # The format supplies tier options such as an is_pinned filter; the dense
        # format supplies none. A full layer's are read first: its table says what it holds back.
        options = {layer_id: _tier_options(streamers[layer_id]) for layer_id in full}
        full_rows = {
            layer_id: full_layer_group_rows(
                streamers[layer_id].num_experts,
                groups=len(placement) or 1,
                held_back=_held_back(options[layer_id]),
            )
            for layer_id in full
        }
        placements, rest_budget, rest_placement = _buy_full_layers(
            {layer_id: (rows, streamers[layer_id].host_bytes_per_expert) for layer_id, rows in full_rows.items()},
            budget_bytes=budget_bytes,
            placement=placement,
        )
        capacities = _round_robin_capacities(
            {layer_id: s for layer_id, s in streamers.items() if layer_id not in full}, rest_budget
        )
        capacities.update({layer_id: sum(rows) for layer_id, rows in full_rows.items()})
        if not any(capacities.values()):
            return None
        nodes = [node for node, _ in placement]
        memory_before = _tier_memory(nodes)
        began = time.perf_counter()
        manager = cls()
        manager.caches = {}
        for layer_id in sorted(capacities):
            if not capacities[layer_id]:
                continue
            layer_placement = placements.get(layer_id, rest_placement)
            manager.caches[layer_id] = ExpertPinnedHostCache(
                streamers[layer_id],
                capacities[layer_id],
                # Only when set, so an unplaced tier takes the constructor default.
                **({"placement": layer_placement} if layer_placement else {}),
                **(options[layer_id] if layer_id in options else _tier_options(streamers[layer_id])),
            )
        manager.streamers = streamers
        manager.requested_bytes = budget_bytes
        report = {
            "requested_bytes": budget_bytes,
            "residency_bytes": manager.residency_bytes,
            "rows": sum(cache.capacity for cache in manager.caches.values()),
            "layers": len(manager.caches),
            "numa": _placement_report(placement, manager.caches.values()),
        }
        if full:
            report["full_layers"] = list(full)
            report["rows_per_layer"] = {str(layer_id): cache.capacity for layer_id, cache in manager.caches.items()}
        logger.info("Pinned host expert cache startup %s", json.dumps(report, sort_keys=True))
        phases = _startup_phases(
            manager.caches.values(), nodes=nodes, before=memory_before, wall_s=time.perf_counter() - began
        )
        logger.info("Pinned host expert cache startup phases %s", json.dumps(phases, sort_keys=True))
        return manager

    @property
    def residency_bytes(self) -> int:
        """Bytes of pinned host rows across all layers."""
        return sum(cache.residency_bytes for cache in self.caches.values())

    def snapshot_stats(self) -> dict[str, dict[str, int]]:
        """Cumulative row and byte counters, keyed by layer id."""
        return {
            str(layer_id): {
                "capacity_rows": cache.capacity,
                "residency_bytes": cache.residency_bytes,
                **asdict(cache.stats),
            }
            for layer_id, cache in self.caches.items()
        }


def expert_streaming_enabled(*, config: ExpertStreamConfig | None = None) -> bool:
    """Whether expert streaming (``SGLANG_EXPERT_STREAM_ENABLE``) is on; ``config`` defaults to ``stream_config()``."""
    return (stream_config() if config is None else config).enabled


@triton.jit
def _gather_host_rows_kernel(
    src_ptr,
    index_ptr,
    output_ptr,
    row_bytes,
    BLOCK: tl.constexpr,
):
    source_row = tl.load(index_ptr + tl.program_id(0)).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < row_bytes
    values = tl.load(
        src_ptr + source_row * row_bytes + offsets,
        mask=mask,
        other=0,
    )
    output_row = tl.program_id(0).to(tl.int64)
    tl.store(output_ptr + output_row * row_bytes + offsets, values, mask=mask)


@triton.jit
def _gather_host_rows_to_kernel(
    src_ptr,
    index_ptr,
    rows_ptr,
    output_ptr,
    row_bytes,
    BLOCK: tl.constexpr,
):
    """``_gather_host_rows_kernel`` into chosen rows.

    Program i copies source row ``index[i]`` to output row ``rows[i]``.
    """
    source_row = tl.load(index_ptr + tl.program_id(0)).to(tl.int64)
    output_row = tl.load(rows_ptr + tl.program_id(0)).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < row_bytes
    values = tl.load(src_ptr + source_row * row_bytes + offsets, mask=mask, other=0)
    tl.store(output_ptr + output_row * row_bytes + offsets, values, mask=mask)


def _tensor_data(value: torch.Tensor) -> torch.Tensor:
    """The tensor behind a ``Parameter``, else ``value`` itself."""
    return value.data if isinstance(value, torch.nn.Parameter) else value


@triton.jit
def _scatter_hot_rows_kernel(
    src_ptr,
    source_ids,
    destination_ids,
    output_ptr,
    row_bytes,
    BLOCK: tl.constexpr,
):
    """Program i copies source row ``source_ids[i]`` to row ``destination_ids[i]``."""
    source_row = tl.load(source_ids + tl.program_id(0)).to(tl.int64)
    destination_row = tl.load(destination_ids + tl.program_id(0)).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        src_ptr + source_row * row_bytes + offsets, mask=offsets < row_bytes, other=0
    )
    tl.store(
        output_ptr + destination_row * row_bytes + offsets,
        values,
        mask=offsets < row_bytes,
    )


def _cached_arange(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """A shared ``arange(size)``; callers must not write to it."""
    key = (size, str(device), dtype)
    value = _ARANGE_CACHE.get(key)
    if value is None:
        value = torch.arange(size, device=device, dtype=dtype)
        _ARANGE_CACHE[key] = value
    return value


def _staging_buffer(
    name: str,
    rows: int,
    max_rows: int,
    row_shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the first ``rows`` rows of a reused CUDA buffer of >= ``max_rows``.

    Allocated zeroed: deduplicated eager gathers hand the fused-MoE kernel rows past
    the gathered ones, which no route selects and the CUTLASS kernel skips as
    token-less experts (flashinfer 0.6.18 ``cutlass_fused_moe_kernels.cuh:1452-1457``);
    zeros only keep it from reading uninitialised memory on first use.
    """
    key = (name, dtype, str(device), row_shape)
    buffer = _STAGING.get(key)
    if buffer is None or buffer.shape[0] < max_rows:
        buffer = torch.zeros(
            (max_rows,) + row_shape,
            dtype=dtype,
            device=device,
        )
        _STAGING[key] = buffer
        logger.info(
            "MoE expert staging buffer %s: shape=%s size=%.1f MiB",
            name,
            tuple(buffer.shape),
            buffer.numel() * buffer.element_size() / 1024**2,
        )
    return buffer[:rows]


def padded_gather_rows(max_gather_rows: int | None) -> int:
    """Rows a deduplicated eager gather pads its staging to: ``NO_DEDUP_LIMIT``, capped at a format's ``max_gather_rows``.

    No eager gather of a capped format stages more than its cap, so a floor above it only takes VRAM.
    """
    return _NO_DEDUP_LIMIT if max_gather_rows is None else min(_NO_DEDUP_LIMIT, max_gather_rows)


def _pinned_staging_buffer(
    name: str,
    rows: int,
    capacity: int,
    row_shape: Tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return the first ``rows`` rows of a reused pinned buffer of >= ``capacity``."""
    key = (name, dtype, row_shape)
    buffer = _PINNED_STAGING.get(key)
    if buffer is None or buffer.shape[0] < capacity:
        buffer = torch.empty(
            (capacity,) + row_shape,
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )
        _PINNED_STAGING[key] = buffer
        logger.info(
            "MoE expert pinned transfer buffer %s: shape=%s size=%.1f MiB",
            name,
            tuple(buffer.shape),
            buffer.numel() * buffer.element_size() / 1024**2,
        )
    return buffer[:rows]


def _copy_indices_to_cpu(source_ids: torch.Tensor, capacity: int, sync_wait_nvtx: bool = False) -> torch.Tensor:
    """Copy ``source_ids`` to a reused pinned buffer, syncing the current stream (in an NVTX range with
    ``sync_wait_nvtx``, the caller's ``trace.sync_wait_nvtx``)."""
    key = (str(source_ids.device),)
    buffer = _PINNED_INDEX.get(key)
    if buffer is None or buffer.numel() < capacity:
        buffer = torch.empty(capacity, dtype=torch.long, pin_memory=True)
        _PINNED_INDEX[key] = buffer
    indices = buffer[: source_ids.numel()]
    indices.copy_(source_ids, non_blocking=True)
    with (
        torch.cuda.nvtx.range("dsv41.expert_stream.copy_indices_stream_sync")
        if sync_wait_nvtx
        else contextlib.nullcontext()
    ):
        torch.cuda.current_stream(source_ids.device).synchronize()
    return indices


def _read_rows(
    source: ExpertRowSource,
    rows_cpu: torch.Tensor,
    destinations: dict[str, torch.Tensor],
    destination_rows: torch.Tensor | None,
) -> RowReadStats:
    """Call ``source.read``, passing ``destination_rows`` only when given."""
    # Row sources written for the pageable gather path take two arguments.
    if destination_rows is None:
        return source.read(rows_cpu, destinations)
    return source.read(rows_cpu, destinations, destination_rows)


class ExpertStreamer:
    """Gathers one layer's selected expert rows into compact, reusable CUDA buffers.

    The layer's ``ExpertFormat`` owns the row schema (names, shapes, dtypes and
    whether each tensor is host- or device-resident). Dense ``[experts, ...]`` sources
    are looked up dynamically through the format, because the host arena rebinds
    layer tensors after the streamer exists; names a row source covers are read by it.

    Two gather modes, chosen per call by ``gather``:

    - Graph (``enable_graph_gather``): at most ``graph_gather_rows`` routes, device
      only. Misses are pulled into the hot cache's scratch (or victim) slots by
      kernels that read the miss count on the device, so a CUDA graph can capture the
      gather and replay it for any routes.
    - Eager: the host reads the routes, deduplicates them, and fills staging buffers,
      through the hot cache, the pinned host cache, or straight from the sources.
      The staging buffers are shared by every layer, so a result is valid only until
      the next eager gather.

    Eager gathers record every route in the residency policy once per forward; the
    recording is skipped during CUDA stream capture. The attributes set to None in
    ``__init__`` are wired later by the hot cache, the residency policy, the pinned
    host cache and the expert-prediction runtime.

    ``config`` defaults to the process's ``stream_config()``.
    """

    # Diagnostic only: an NVTX range around the host index sync (trace.sync_wait_nvtx).
    _sync_wait_nvtx = False

    def __init__(
        self,
        layer: torch.nn.Module,
        tensor_names: Iterable[str],
        *,
        layer_id: int | None = None,
        format: ExpertFormat | None = None,
        row_source: ExpertRowSource | None | object = _DEFAULT_ROW_SOURCE,
        config: ExpertStreamConfig | None = None,
    ):
        config = stream_config() if config is None else config
        self._sync_wait_nvtx = config.trace.sync_wait_nvtx
        self.layer = layer
        self.layer_id = (
            getattr(layer, "layer_id", None) if layer_id is None else layer_id
        )
        self.tensor_names = tuple(tensor_names)
        if not self.tensor_names:
            raise ValueError("expert streamer requires at least one tensor")
        self.format = DenseLayerFormat(self.tensor_names) if format is None else format
        self.num_experts = self._validate_sources()
        if row_source is _DEFAULT_ROW_SOURCE:
            row_source = self.format.default_row_source(
                layer, self.specs, resolve_row_source_kind()
            )
        self._row_source: ExpertRowSource | None = None
        self.row_source = row_source  # validated against num_experts by the setter
        # Dense sources serve every name the row source does not cover.
        self._tensor_rows = TensorRowSource(
            self.source, self.tensor_names, self.num_experts
        )
        self.hot_cache = None
        self.expert_copy_backend = "gpu"
        self._dma_backend = ExpertDMABackend()
        self.pinned_host_cache = None
        self.residency_policy = None
        self.residency_update = None
        self.row_planner = None
        self.row_plan = None
        self.row_backend = None
        self._graph_pinned_tier = False
        self.row_tag = 0
        self.before_eager_gather = None
        # A layer-major pass's PrefillResidency while this layer is its active one (prefill_residency.py).
        self.prefill_residency = None
        # prefill_fills' split of its call's experts by source, for the stage trace; taken by its record.
        self.last_prefill_sources = None
        # Set by ExpertPredictionRuntime when prefetch.shadow.pull_mode is not off and
        # this layer is a scored prefetch target; see PrefetchPuller.join_target in
        # expert_prediction/serving/runtime.py.
        self.prefetch_puller = None
        self.graph_gather_rows = 0
        # Distinct misses a graph gather serves when below its routes (a verify); 0: one per route.
        self.graph_miss_lanes = 0
        # Set by ExpertHotCacheManager.suspend_graph_gather: an eager re-run of a verify whose graph gather
        # overflowed must not take the same narrowed gather again.
        self.graph_gather_suspended = False
        self.graph_counters: torch.Tensor | None = None
        self.last_gather_stats = ExpertGatherStats()
        # Row-source reads outside eager gathers (promotions, seeding, direct calls).
        self.background_read_stats = RowReadStats()
        self._gather_read_stats: RowReadStats | None = None
        # Rows prefill_fills claimed for the layer, not yet in a gather's host_fill_rows.
        self._pending_fill_rows = 0
        self.bytes_per_expert = sum(spec.row_bytes for spec in self.specs)
        self.host_bytes_per_expert = sum(
            spec.row_bytes for spec in self.specs if spec.residence == "host"
        )
        signature = tuple(
            (
                spec.name,
                (self.num_experts,) + spec.row_shape,
                str(spec.dtype),
                spec.residence,
            )
            for spec in self.specs
        )
        if signature not in _LOGGED_SOURCE_SIGNATURES:
            _LOGGED_SOURCE_SIGNATURES.add(signature)
            logger.info(
                "MoE selected-expert streaming active: experts=%d tensors=%s",
                self.num_experts,
                ",".join(self.tensor_names),
            )

    @property
    def specs(self) -> tuple[ExpertTensorSpec, ...]:
        """The format's row specs, in ``tensor_names`` order."""
        return tuple(self._specs.values())

    def spec(self, name: str) -> ExpertTensorSpec:
        """The format's row spec of tensor ``name``."""
        return self._specs[name]

    def source(self, name: str) -> torch.Tensor | None:
        """The dense ``[experts, ...]`` source of ``name`` now, or None."""
        return self.format.source(self.layer, name)

    @property
    def has_spec_only_tensors(self) -> bool:
        """Whether any streamed tensor lacks a dense source (a row source reads it)."""
        return any(self.source(name) is None for name in self.tensor_names)

    @property
    def row_source(self) -> ExpertRowSource | None:
        """Reads the rows of the names it covers; None when the layer has none."""
        return self._row_source

    @row_source.setter
    def row_source(self, value: ExpertRowSource | None) -> None:
        """Assign the row source; a non-None value must hold ``num_experts`` rows.

        None is always accepted, so the host arena can drop the source
        (``file_row_reader = None``).
        """
        if value is not None and value.num_experts != self.num_experts:
            raise ValueError(
                f"row source holds {value.num_experts} experts, but the layer "
                f"has {self.num_experts}"
            )
        self._row_source = value

    @property
    def file_row_reader(self) -> ExpertRowSource | None:
        """Alias of ``row_source``; the host arena drops it by assigning None."""
        return self.row_source

    @file_row_reader.setter
    def file_row_reader(self, value: ExpertRowSource | None) -> None:
        self.row_source = value

    @property
    def file_source_bytes_per_expert(self) -> int | None:
        """File bytes one expert row reads.

        None keeps eager gathers out of the pinned tier.
        """
        return self.format.file_source_bytes_per_expert(self.layer, self.row_source)

    def read_host_rows(
        self,
        rows_cpu: torch.Tensor,
        destinations: dict[str, torch.Tensor],
        destination_rows: torch.Tensor | None = None,
    ) -> RowReadStats:
        """Fill host ``destinations`` with expert ``rows_cpu``.

        Every name the row source covers is read in one call, so a source that reads
        a whole on-disk expert row per request pays for it once. The other names are
        read from their dense sources. Rows land in ``destination_rows`` of each
        destination, or in its leading rows. Records the read in the stats.
        """
        row_source = self.row_source
        covered = {
            name: destination
            for name, destination in destinations.items()
            if row_source is not None and row_source.covers(name)
        }
        uncovered = {
            name: destination
            for name, destination in destinations.items()
            if name not in covered
        }
        missing = [name for name in uncovered if not self._tensor_rows.covers(name)]
        if missing:
            raise ValueError(
                f"no row source covers expert tensors {missing} and they have "
                "no dense source"
            )
        stats = RowReadStats()
        if uncovered:
            stats = stats + _read_rows(
                self._tensor_rows, rows_cpu, uncovered, destination_rows
            )
        if covered:
            stats = stats + _read_rows(row_source, rows_cpu, covered, destination_rows)
        if stats.rows:
            stats = replace(stats, rows=rows_cpu.numel())
        self._record_read(stats)
        return stats

    def _record_read(self, stats: RowReadStats) -> None:
        """Add ``stats`` to the running gather's reads, else to the background reads."""
        if self._gather_read_stats is not None:
            self._gather_read_stats = self._gather_read_stats + stats
        else:
            self.background_read_stats = self.background_read_stats + stats

    def serves_graph_gather(self, topk_output) -> bool:
        """Whether ``topk_output`` fits the sync-free gather enabled at startup."""
        topk_ids = getattr(topk_output, "topk_ids", None)
        return (
            not self.graph_gather_suspended
            and self.graph_gather_rows > 0
            and isinstance(topk_ids, torch.Tensor)
            and 0 < topk_ids.numel() <= self.graph_gather_rows
        )

    @property
    def graph_miss_width(self) -> int:
        """Distinct misses one graph gather serves: ``graph_miss_lanes`` when narrowed, else one per route."""
        return self.graph_miss_lanes or self.graph_gather_rows

    def enable_graph_gather(
        self,
        max_rows: int,
        scratch_destinations: bool = True,
        miss_lanes: int = 0,
        *,
        config: ExpertStreamConfig | None = None,
    ) -> None:
        """Serve gathers of at most ``max_rows`` routes with device-only operations.

        Misses are pulled from registered host rows into the hot cache's scratch rows
        by a kernel that reads its row count on the device, and routes are remapped
        with ``torch.where``. Nothing reads a CUDA value on the host, so a CUDA graph
        can capture the gather and replay it for any routes. All host-backed tensors
        of the layer are pulled in one kernel launch.

        The plan holds the tensors it addresses. Capture and eager gathers raise if a
        layer tensor was rebound after this call; replays cannot check, and keep
        reading the tensors frozen here.

        ``scratch_destinations=False`` sends miss lanes to victim slots instead of
        scratch rows: the direct residency insert (``expert_residency_gpu.py``) writes
        them into ``_graph_destination_slots`` before each gather.

        ``miss_lanes`` > 0 serves at most that many distinct misses, below ``max_rows``
        routes (a verify). It needs ``scratch_destinations=False``: only DIRECT's victim
        slots know which misses found a row (see
        ``GpuResidencyUpdater.clamp_gather_misses``).

        ``config`` (default: the process's ``stream_config()``) gives ``copy.fused_plan``.
        """
        config = stream_config() if config is None else config
        if not 0 <= miss_lanes <= max_rows:
            raise ValueError(f"graph gather miss lanes must be 0-{max_rows}, got {miss_lanes}")
        if 0 < miss_lanes < max_rows and scratch_destinations:
            raise ValueError(
                "a graph gather that serves fewer misses than its routes needs DIRECT residency's victim slots"
            )
        pinned_tier = graph_source_kind_of(self.format) == "pinned_tier"
        require_graph_gather_support((self,), pinned_tier_ok=True)
        from sglang.kernels.ops.moe.expert_cache_transfer import (
            copy_expert_row_segments_gpu,
            expert_row_segments,
        )

        max_rows = index(max_rows)
        cache = self.hot_cache
        if max_rows < 1:
            raise ValueError("graph gather needs at least one route row")
        if cache is None:
            raise ValueError("graph gather needs a hot cache")
        if scratch_destinations and cache.scratch_rows < max_rows:
            raise ValueError("graph gather needs a hot cache scratch row per route")
        if self.pinned_host_cache is not None and not pinned_tier:
            raise ValueError(
                "graph gather cannot admit rows through the pinned host cache"
            )
        if (
            getattr(self, "prefetch_coordinator", None) is not None
            or getattr(self, "next_layer_prefetch", None) is not None
        ):
            raise ValueError("graph gather cannot run with expert prefetch")
        if pinned_tier:
            # PinnedTierRowBackend reads misses from the tier's registered slabs by
            # pinned slot, never from layer attributes.
            sources = dict(self.pinned_host_cache.tensors)
        else:
            sources = {
                name: _tensor_data(getattr(self.layer, name))
                for name in self.tensor_names
            }
        for name, source in sources.items():
            if source.device.type == "cpu" and not is_gpu_readable_host_tensor(source):
                raise ValueError(
                    f"graph gather needs registered host rows; {name!r} is pageable"
                )
        device = cache.device
        self._graph_sources = sources
        self._graph_pinned_tier = pinned_tier
        device_pairs = tuple(
            (source, cache.tensors[name])
            for name, source in self._graph_sources.items()
            if source.device.type == "cuda"
        )
        host_pairs = [
            (source, cache.tensors[name])
            for name, source in self._graph_sources.items()
            if source.device.type == "cpu"
        ]
        self._copy_row_segments_gpu = copy_expert_row_segments_gpu
        if scratch_destinations:
            # Device-source tensors take a separate fixed-shape index copy of every
            # route row; its padding lanes past the miss count land in spare scratch
            # rows, harmlessly.
            self._graph_device_pairs = device_pairs
            segment_pairs = host_pairs
        else:
            # Without scratch there is no harmless landing place for a padding lane, so
            # every pair goes through the segment kernel, which copies exactly
            # ``count`` rows (``_validate_row_pair`` accepts CUDA sources). One launch
            # replaces two.
            self._graph_device_pairs = ()
            segment_pairs = host_pairs + list(device_pairs)
        self._graph_row_segments = (
            expert_row_segments(segment_pairs) if segment_pairs else None
        )
        # Without scratch the device pairs are merged into the segment table, so the
        # table's existence no longer says whether anything is host-backed.
        self._graph_host_pair_count = len(host_pairs)
        self._graph_scratch_slots = (
            torch.arange(
                cache.capacity,
                cache.capacity + max_rows,
                dtype=torch.long,
                device=device,
            )
            if scratch_destinations
            # Overwritten with victim slots by every gather; zero is a valid row until
            # then.
            else torch.zeros(max_rows, dtype=torch.long, device=device)
        )
        self._graph_source_rows = torch.zeros(
            max_rows, dtype=torch.int64, device=device
        )
        self._graph_destination_slots = self._graph_scratch_slots.to(torch.int32)
        self._graph_miss_count = torch.zeros(1, dtype=torch.int32, device=device)
        # Read once here, not in `_gather_graph`: a later read could disagree with this
        # one and index a buffer that was never allocated.
        self._fused_plan_enabled = config.copy.fused_plan
        # int64 [num_experts]: the fused plan sorts its miss lanes by it, highest
        # first (CPU experts). None: off.
        self._plan_miss_keys = None
        # lane_head.LaneHeadGather when SGLANG_EXPERT_STREAM_LANE_HEAD_PATH is set: writes _plan_miss_keys at each
        # gather, right before the fused plan reads them. None: the keys are the residency ranking's.
        self.lane_head_hook = None
        # A verify's dead rows ([max_rows, 1] bool, layers/moe/verify_dead_rows.py) during Exl3MoEMethod._apply_graph's
        # gather: the fused plan leaves their routes out of the residency route counts. None: every row is live.
        self.verify_dead = None
        self._graph_fused_slots_scratch = (
            torch.empty(max_rows, dtype=torch.int32, device=device)
            if self._fused_plan_enabled
            else None
        )
        # The fused planner keeps the router's native id dtype (int32, or int64 for
        # some models) and writes into a stable remap; one buffer per dtype avoids a
        # conversion or allocation during replay.
        self._graph_fused_remaps = (
            {
                dtype: torch.empty(max_rows, dtype=dtype, device=device)
                for dtype in (torch.int32, torch.int64)
            }
            if self._fused_plan_enabled
            else None
        )
        self.row_planner = ExpertRowPlanner(cache, cache.capacity, max_rows)
        self.row_plan = ExpertRowPlan(
            expert_ids=self._graph_source_rows,
            slots=self._graph_destination_slots,
            count=self._graph_miss_count,
        )
        if pinned_tier:
            self.row_backend = PinnedTierRowBackend(
                {self.row_tag: self._graph_row_segments},
                self.pinned_host_cache.expert_to_slot,
                max_rows,
            )
        else:
            self.row_backend = (
                InGraphRowBackend({self.row_tag: self._graph_row_segments})
                if self._graph_row_segments is not None
                else None
            )
        self._graph_ones = torch.ones(max_rows, dtype=torch.float32, device=device)
        self.graph_counters = torch.zeros(2, dtype=torch.int64, device=device)
        self.graph_unique_counters = torch.zeros(2, dtype=torch.int64, device=device)
        self.graph_gather_rows = max_rows
        self.graph_miss_lanes = miss_lanes if miss_lanes < max_rows else 0

    def _gather_graph(
        self, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Capturable gather: plan the routes, issue the miss copies, remap the routes.

        Returns the remapped ``topk_ids`` and the hot cache's fixed slot tensors.
        """
        self._check_graph_sources()
        if self.residency_update is not None:
            self.residency_update.on_graph_forward(topk_ids.shape[0])
        cache = self.hot_cache
        expert_to_slot = self.row_planner.expert_to_slot
        fused = self._fused_plan_enabled and supports_fused_graph_routes(
            topk_ids, expert_to_slot, self.graph_gather_rows
        )
        # The JIT planner takes the router's native ids; the generic planner uses
        # index_select, which needs int64.
        if self._plan_miss_keys is not None and not fused:
            raise RuntimeError(
                f"layer {self.layer_id}: the sorted miss order needs the fused route plan "
                "(SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN; at most 32 routes of one token or 64 of several)"
            )
        flat = topk_ids.reshape(-1) if fused else topk_ids.reshape(-1).long()
        count = flat.numel()
        prefetch_puller = getattr(self, "prefetch_puller", None)
        # Read before planning: the planner needs the posted prediction to exclude
        # its covered row from the demand-scratch plan. Safe without the pull's
        # stream join; see `PrefetchPuller.predicted_expert_for`.
        prefetch_expert = (
            prefetch_puller.predicted_expert_for(self.layer_id)
            if prefetch_puller is not None
            else None
        )
        prefetch_slot = (
            prefetch_puller.slot_for(self.layer_id)
            if prefetch_expert is not None
            else -1
        )
        prefetch_count = (
            prefetch_puller.posted_count_for(self.layer_id)
            if prefetch_expert is not None
            else None
        )
        prefetch_outcomes = (
            prefetch_puller.outcome_counters_for(self.layer_id)
            if prefetch_expert is not None
            else None
        )
        if fused:
            route_counts = (
                self.residency_policy.pending_counts
                if self.residency_policy is not None
                else None
            )
            if self.lane_head_hook is not None:
                self.lane_head_hook(topk_ids)
            remap = plan_graph_routes_fused(
                flat,
                expert_to_slot,
                self.row_planner.scratch_base,
                topk_ids.dtype,
                self._graph_source_rows[:count],
                self._graph_fused_slots_scratch[:count],
                self._graph_miss_count,
                self.graph_counters,
                self.graph_unique_counters,
                route_counts,
                prefetch_expert=prefetch_expert,
                prefetch_slot=prefetch_slot,
                prefetch_count=prefetch_count,
                outcome_counters=prefetch_outcomes,
                remap_out=self._graph_fused_remaps[flat.dtype][:count],
                miss_keys=self._plan_miss_keys,
                dedup=topk_ids.shape[0] != 1,
                dead_rows=(
                    self.verify_dead
                    if self.verify_dead is not None and topk_ids.ndim == 2 and topk_ids.shape[0] != 1
                    else None
                ),
                row_top_k=topk_ids.shape[-1],
            )
            source_rows = self._graph_source_rows[:count]
            scratch = self._graph_scratch_slots[: source_rows.numel()]
        else:
            plan = self.row_planner.route_plan(
                flat,
                prefetch_expert=prefetch_expert,
                prefetch_slot=prefetch_slot,
                prefetch_count=prefetch_count,
            )
            scratch = self._graph_scratch_slots[: plan.source_rows.numel()]
            self.row_planner.fill_routes(plan, self.row_plan)
            remap = plan.remap
            source_rows = plan.source_rows
        direct = getattr(self, "residency_direct", None)
        if direct is not None:
            # Send the miss lanes into victim slots instead of scratch rows, in one
            # kernel. `expert_to_slot` is still this forward's pre-gather mapping, so
            # its slots are exactly the rows the gather is about to read. Without a
            # prefetch join it writes the router's own dtype, so the cast on return is
            # a no-op; with one it keeps int64.
            remap = direct.fused_gather_destinations(
                self.residency_row,
                remap,
                flat,
                expert_to_slot,
                self.row_planner.scratch_base,
                topk_ids.dtype if prefetch_puller is None else torch.int64,
            )
        if direct is not None and self.graph_miss_width < self.graph_gather_rows:
            # A verify: serve the misses that found a victim; the rest flag the forward.
            direct.clamp_gather_misses()
        if prefetch_puller is not None:
            # Join after the actual routing: `remap` and `expert_to_slot` are this
            # forward's real decision, not the prediction that posted the pull. The
            # pull's dedicated slot is never in `scratch`, so the demand copy below
            # cannot race it.
            remap = prefetch_puller.join_target(
                self.layer_id,
                flat_ids=flat,
                missed_mask=expert_to_slot[flat] < 0,
                demand_remap=remap,
                planner_owned=fused,
                clear_after_join=True,
            )
        calibration = getattr(self, "prefetch_calibration", None)
        if calibration is not None:
            calibration.record_target(
                self.layer_id,
                flat,
                expert_to_slot[flat] < 0,
                self.row_plan.count,
                expert_to_slot,
            )
        for source, destination in self._graph_device_pairs:
            destination.view(torch.uint8).reshape(destination.shape[0], -1).index_copy_(
                0,
                scratch,
                source.view(torch.uint8)
                .reshape(source.shape[0], -1)
                .index_select(0, source_rows),
            )
        if self.row_backend is not None:
            self.row_backend.post(self.row_tag, self.row_plan)
            delivery = self.row_backend.resolve(self.row_tag, self.row_plan)
            self.row_backend.copy_residual(self.row_tag, delivery)
        if direct is not None:
            # Strictly after the copies, on this stream: residency claims a row only
            # once the copy that fills it has been issued.
            if moe_side_stream.active():
                # The MoE layer joins the side stream before the next layer's gather.
                moe_side_stream.fork(
                    direct.commit_gather, inputs=direct.pending_commit_tensors()
                )
            else:
                direct.commit_gather()
        if not fused:
            self.graph_counters[0].add_(count)
            self.graph_counters[1].add_(plan.routed_miss_rows)
            self.graph_unique_counters[0].add_(plan.unique_hit_rows)
            self.graph_unique_counters[1].add_(plan.unique_miss_rows)
            if self.residency_policy is not None:
                self.residency_policy.pending_counts.index_add_(
                    0, flat, self._graph_ones[:count]
                )
        return remap.reshape(topk_ids.shape).to(topk_ids.dtype), cache.tensors

    def _check_graph_sources(self) -> None:
        """Raise if a layer tensor was rebound after the graph gather plan froze it."""
        for name, source in self._graph_sources.items():
            current = (
                self.pinned_host_cache.tensors[name]
                if self._graph_pinned_tier
                else _tensor_data(getattr(self.layer, name))
            )
            if (
                current.data_ptr() != source.data_ptr()
                or current.device != source.device
            ):
                raise RuntimeError(
                    f"expert tensor {name!r} moved after graph gather was enabled"
                )
        if self._graph_pinned_tier and (
            self.pinned_host_cache.expert_to_slot.data_ptr()
            != self.row_backend.host_row_map.data_ptr()
        ):
            raise RuntimeError(
                "the pinned host tier's slot map moved after graph gather was enabled"
            )

    def _read_pageable_rows(
        self,
        cpu_ids: torch.Tensor | None,
        outputs: dict[str, torch.Tensor],
        row_count: int,
        capacity: int,
    ) -> None:
        """Read ``outputs``' rows on the host in one batch into pinned staging, then
        copy them to the device."""
        assert cpu_ids is not None
        host_outputs = {
            name: _pinned_staging_buffer(
                name,
                row_count,
                capacity,
                self.spec(name).row_shape,
                self.spec(name).dtype,
            )
            for name in outputs
        }
        self.read_host_rows(cpu_ids, host_outputs)
        for name, output in outputs.items():
            output.copy_(host_outputs[name], non_blocking=True)

    def _validate_sources(self) -> int:
        """Check the format's specs against the streamer names and any dense sources."""
        specs = tuple(self.format.tensor_specs(self.layer))
        names = tuple(spec.name for spec in specs)
        if names != self.tensor_names:
            raise ValueError(
                f"expert format specs {names} do not match tensor names {self.tensor_names}"
            )
        expert_count = index(self.format.num_experts(self.layer))
        if expert_count < 1:
            raise ValueError("expert format has no expert rows")
        for spec in specs:
            source = self.format.source(self.layer, spec.name)
            if source is None:
                if spec.residence != "host":
                    raise ValueError(
                        f"expert tensor {spec.name!r} has no dense source, so its "
                        "rows must be host-resident"
                    )
                continue
            if (
                tuple(source.shape) != (expert_count,) + spec.row_shape
                or source.dtype != spec.dtype
            ):
                raise ValueError(
                    f"expert source tensor {spec.name!r} does not match its spec"
                )
            if (source.device.type == "cpu") != (spec.residence == "host"):
                raise ValueError(
                    f"expert source tensor {spec.name!r} on {source.device} does not "
                    f"match its spec's {spec.residence!r} residence"
                )
        self._specs = {spec.name: spec for spec in specs}
        return expert_count

    def _copy_source_rows(
        self, source_ids: torch.Tensor, outputs: dict[str, torch.Tensor]
    ) -> int:
        """Fill CUDA ``outputs`` with the rows ``source_ids`` from each tensor's source.

        With the ``dma`` copy backend, rows of registered or pinned host tensors go
        through the CUDA copy engine, merged into runs of consecutive rows; graph
        capture keeps the pull kernel. Rows of pageable host tensors, and of tensors
        without a dense source, are read by the row sources in one batch into pinned
        staging. Returns the bytes the copy engine moved (zero without it).
        """
        row_count = source_ids.numel()
        use_dma = (
            self.expert_copy_backend == "dma"
            and _aot_transfer_available()
            and not torch.cuda.is_current_stream_capturing()
        )
        dma_rows = None
        copy_engine_bytes = 0
        capacity = self._eager_capacity(row_count)
        sources = {name: self.source(name) for name in self.tensor_names}
        host_sources = {
            name: source
            for name, source in sources.items()
            if source is None or source.device.type == "cpu"
        }
        readable = {
            name: source is not None and is_gpu_readable_host_tensor(source)
            for name, source in host_sources.items()
        }
        pageable_source = not all(readable.values())
        cpu_ids = (
            _copy_indices_to_cpu(source_ids, capacity, self._sync_wait_nvtx) if pageable_source else None
        )
        pageable_outputs: dict[str, torch.Tensor] = {}
        for name, output in outputs.items():
            source = sources[name]
            if source is not None and source.device.type == "cuda":
                torch.index_select(source, 0, source_ids, out=output)
            elif readable[name] and use_dma and source.ndim >= 2:
                if dma_rows is None:
                    dma_rows = source_ids.tolist()
                self._dma_backend.copy_rows(source, output, dma_rows, range(row_count))
                copy_engine_bytes += (
                    row_count
                    * source.numel()
                    * source.element_size()
                    // self.num_experts
                )
            elif readable[name]:
                row_bytes = source.numel() * source.element_size() // self.num_experts
                _gather_host_rows_kernel[(row_count, triton.cdiv(row_bytes, 1024))](
                    source.view(torch.uint8),
                    source_ids,
                    output.view(torch.uint8),
                    row_bytes,
                    BLOCK=1024,
                )
            else:
                pageable_outputs[name] = output
        if pageable_outputs:
            self._read_pageable_rows(cpu_ids, pageable_outputs, row_count, capacity)
        return copy_engine_bytes

    def _staging_floor_rows(self) -> int:
        """Rows every eager staging buffer is allocated with from the first gather."""
        cap = self.format.max_gather_rows
        return self.num_experts if cap is None else min(self.num_experts, cap)

    def _eager_capacity(self, row_count: int) -> int:
        """Rows an eager gather of ``row_count`` experts stages, deduplicated padding included."""
        return max(row_count, padded_gather_rows(self.format.max_gather_rows))


    def preallocate_eager_staging(self, device: torch.device) -> None:
        """Allocate the shared eager staging at the most rows any eager gather of this layer requests.

        Run before the KV pool is sized, so memory profiling counts it and no eager gather allocates staging later.
        """
        cap = self.format.max_gather_rows
        if cap is None:
            raise ValueError(
                f"expert format {self.format.key!r} has no max_gather_rows, so its eager staging has no "
                "largest size to preallocate"
            )
        rows = max(padded_gather_rows(cap), self._staging_floor_rows())
        for name in self.tensor_names:
            spec = self.spec(name)
            _staging_buffer(name, 0, rows, spec.row_shape, spec.dtype, device)


    def _gather_cached(
        self,
        source_ids: torch.Tensor,
        compact_ids: torch.Tensor,
        topk_ids: torch.Tensor,
        hot_out: list | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Gather routed rows through the hot cache for the fused-MoE kernel.

        Hits are scattered out of the hot cache and misses are copied from their
        sources (through the pinned host cache when it applies). Misses take the
        staging buffer's first rows so their copies land in place, with no second
        buffer as large as a layer's experts.

        Leading-dimension rule, shared by every eager gather: when ``should_dedup``
        applies, rows are assembled into the first ``row_count`` rows of each staging
        buffer and the padded view of ``_eager_capacity(row_count)`` rows is
        returned, because a deduplicated gather has a different expert count on
        almost every call and that made the fused-MoE kernel 4x slower. A forward
        without dedup has a constant count and returns ``row_count`` rows.

        ``hot_out``, when given, receives the host lists (hot slots, hit flags) read
        with the chunk's one sync, for ``host_row_of_source``.
        """
        cache = self.hot_cache
        slots, hit_mask = cache.lookup(source_ids)
        row_count = source_ids.numel()
        routed_rows = compact_ids.numel()
        # A layer-major pass's resident experts count as hits, staged from the residency buffer (prefill_residency.py).
        residency = self.prefill_residency
        hot_mask = hit_mask
        resident_rows = 0
        if residency is not None:
            residency_rows = residency.lookup(source_ids)
            resident_mask = ~hot_mask & (residency_rows >= 0)
            hit_mask = hot_mask | resident_mask
        if hot_out is not None:
            if routed_rows != row_count:
                raise ValueError(
                    "hot_out needs one route per source, as _gather_experts_host gives"
                )
            # The chunk's one sync also hands the host every row's place, so no
            # readback is needed after the gather.
            if residency is None:
                slots_host, hits_host = torch.stack(
                    (slots.long(), hit_mask.long())
                ).tolist()
            else:
                slots_host, hits_host, resident_host = torch.stack(
                    (slots.long(), hit_mask.long(), resident_mask.long())
                ).tolist()
                resident_rows = sum(resident_host)
            # in_place: None reads every-source-hits off the hits; resident hits are staged, never read in place.
            hot_out.extend(
                (
                    slots_host,
                    [bool(hit) for hit in hits_host],
                    None if resident_rows == 0 else False,
                )
            )
            hit_rows = routed_hit_rows = sum(hot_out[1])
        elif routed_rows == row_count:
            if residency is None:
                hit_rows = routed_hit_rows = int(hit_mask.sum().item())
            else:
                hit_rows, resident_rows = torch.stack(
                    (hit_mask.sum(), resident_mask.sum())
                ).tolist()
                routed_hit_rows = hit_rows
        else:
            if residency is None:
                hit_rows, routed_hit_rows = torch.stack(
                    (hit_mask.sum(), hit_mask[compact_ids.long()].sum())
                ).tolist()
            else:
                hit_rows, routed_hit_rows, resident_rows = torch.stack(
                    (
                        hit_mask.sum(),
                        hit_mask[compact_ids.long()].sum(),
                        resident_mask.sum(),
                    )
                ).tolist()
        miss_rows = row_count - hit_rows
        if miss_rows == 0 and resident_rows == 0:
            self.last_gather_stats = ExpertGatherStats(
                row_count, hit_rows, routed_rows=routed_rows
            )
            return slots[compact_ids.long()].reshape(topk_ids.shape).to(
                topk_ids.dtype
            ), cache.tensors
        capacity = self._eager_capacity(row_count)
        kernel_rows = capacity if should_dedup(topk_ids) else row_count
        # Allocated at a whole layer's experts from the first gather: prefill chunks
        # climb to nearly all of them, and growing one step at a time left every
        # outgrown buffer in the allocator's cache at the prefill peak (see
        # MOE_EXPERT_TRANSFER.md, "Prefill staging and VRAM 2026-09-18"). A format
        # with large rows caps that floor at its max_gather_rows and gathers in
        # chunks (iter_gather_experts).
        padded = {
            name: _staging_buffer(
                name,
                kernel_rows,
                max(capacity, self._staging_floor_rows()),
                self.spec(name).row_shape,
                self.spec(name).dtype,
                topk_ids.device,
            )
            for name in self.tensor_names
        }
        gathered = {name: buffer[:row_count] for name, buffer in padded.items()}
        miss_source_ids = source_ids[~hit_mask]
        # Hits fill the rows after the misses.
        misses = {name: output[:miss_rows] for name, output in gathered.items()}
        assembly_bytes = hit_rows * self.bytes_per_expert
        if hit_rows:
            hot_slots = slots[hot_mask] if resident_rows else slots[hit_mask]
            order = torch.cat(
                ((~hit_mask).nonzero().flatten(), hit_mask.nonzero().flatten())
            )
            rows = _cached_arange(row_count, order.device, order.dtype)
            row_of_source = torch.empty_like(order)
            row_of_source[order] = rows
            compact_ids = row_of_source[compact_ids.long()]
            hit_positions = rows[miss_rows:]
            if resident_rows:
                # The hits' staging rows follow source order; split them by where each is copied from.
                hot_of_hit = hot_mask[hit_mask]
                resident_positions = hit_positions[~hot_of_hit]
                resident_sources = residency_rows[resident_mask]
                hit_positions = hit_positions[hot_of_hit]
        hot_rows = hit_rows - resident_rows
        pinned_hit_rows = 0
        pinned_miss_rows = 0
        pinned_populated_bytes = 0
        gather_fallback_used = False
        copy_engine_bytes = 0
        pinned_cache = self.pinned_host_cache
        source_bytes = miss_rows * self.bytes_per_expert
        if not miss_rows:
            pass  # every row is a hot or resident hit: nothing to read
        elif (
            pinned_cache is not None
            and pinned_cache.capacity
            and self.file_source_bytes_per_expert is not None
        ):
            pinned_outputs = {
                name: output
                for name, output in misses.items()
                if name in pinned_cache.cached_names
            }
            # Chunked, so misses beyond the pinned capacity are never copied from -1.
            pinned = pinned_cache.gather_rows(miss_source_ids, pinned_outputs)
            pinned_hit_rows = pinned.hit_rows
            pinned_miss_rows = pinned.miss_rows
            pinned_populated_bytes = pinned.populated_bytes
            gather_fallback_used = pinned.fallback_used
            source_bytes = pinned_miss_rows * self.host_bytes_per_expert + miss_rows * (
                self.bytes_per_expert - self.host_bytes_per_expert
            )
            uncached_outputs = {
                name: output
                for name, output in misses.items()
                if name not in pinned_cache.cached_names
            }
            if uncached_outputs:
                copy_engine_bytes = self._copy_source_rows(
                    miss_source_ids, uncached_outputs
                )
        else:
            copy_engine_bytes = self._copy_source_rows(miss_source_ids, misses)
        if hot_rows:
            for name, output in gathered.items():
                row_bytes = output.numel() * output.element_size() // row_count
                _scatter_hot_rows_kernel[(hot_rows, triton.cdiv(row_bytes, 1024))](
                    cache.tensors[name].view(torch.uint8),
                    hot_slots,
                    hit_positions,
                    output.view(torch.uint8),
                    row_bytes,
                    BLOCK=1024,
                )
        if resident_rows:
            residency.scatter(
                resident_sources, resident_positions, resident_rows, gathered
            )
        if residency is not None and miss_rows:
            # Kept for the layer's later chunks, which route to the same experts again.
            residency.adopt(miss_source_ids, gathered, miss_rows)
        self.last_gather_stats = ExpertGatherStats(
            row_count,
            hot_rows,
            miss_rows,
            assembly_bytes
            + miss_rows * (self.bytes_per_expert - self.host_bytes_per_expert),
            miss_rows * self.host_bytes_per_expert,
            source_bytes,
            pinned_hit_rows,
            pinned_miss_rows,
            pinned_populated_bytes,
            0,
            gather_fallback_used,
            copy_engine_bytes=copy_engine_bytes,
            routed_rows=routed_rows,
            routed_miss_rows=routed_rows - routed_hit_rows,
            unique_miss_rows=miss_rows,
            residency_hit_rows=resident_rows,
        )
        return compact_ids.reshape(topk_ids.shape).to(topk_ids.dtype), padded

    def _gather_pinned_host(
        self,
        source_ids: torch.Tensor,
        compact_ids: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Gather routed rows through the pinned host cache, with no hot cache.

        Returned tensors follow the leading-dimension rule of ``_gather_cached``.
        Pinned rows are copied straight into the one staging set of
        ``_eager_capacity(rows)`` rows by ``gather_rows``, which admits misses in
        chunks the tier can hold, so a format's ``max_gather_rows`` bounds this path's
        VRAM as it bounds ``_gather_cached``'s.
        """
        cache = self.pinned_host_cache
        assert cache is not None
        row_count = source_ids.numel()
        capacity = self._eager_capacity(row_count)
        kernel_rows = capacity if should_dedup(topk_ids) else row_count
        padded = {
            name: _staging_buffer(
                name,
                kernel_rows,
                capacity,
                self.spec(name).row_shape,
                self.spec(name).dtype,
                topk_ids.device,
            )
            for name in self.tensor_names
        }
        gathered = {name: buffer[:row_count] for name, buffer in padded.items()}
        pinned = cache.gather_rows(
            source_ids,
            {
                name: output
                for name, output in gathered.items()
                if name in cache.cached_names
            },
        )
        copy_engine_bytes = 0
        uncached = {
            name: output
            for name, output in gathered.items()
            if name not in cache.cached_names
        }
        if uncached:
            copy_engine_bytes = self._copy_source_rows(source_ids, uncached)
        self.last_gather_stats = ExpertGatherStats(
            row_count,
            0,
            row_count,
            0,
            row_count * self.host_bytes_per_expert,
            pinned.miss_rows * self.bytes_per_expert,
            pinned.hit_rows,
            pinned.miss_rows,
            pinned.populated_bytes,
            copy_engine_bytes=copy_engine_bytes,
            routed_rows=compact_ids.numel(),
            routed_miss_rows=compact_ids.numel(),
            unique_miss_rows=row_count,
        )
        return compact_ids.reshape(topk_ids.shape).to(topk_ids.dtype), padded

    @contextlib.contextmanager
    def prefill_fills(self, source_ids: torch.Tensor) -> Iterator[None]:
        """Prefill fills: read tier misses while chunks gather.

        ``source_ids`` are the layer's distinct routed experts, gathered inside this
        context. The pinned tier is held in one host use for the whole layer (one
        stream sync, one pause of its owner), the experts that miss VRAM and RAM are
        claimed in ascending order (the chunks' order) and read on the tier's fill
        thread, and each chunk's ``gather_rows`` waits only for its own rows. A no-op
        without the tier's ``row_fills``.
        """
        cache = self.pinned_host_cache
        if cache is None or cache.row_fills is None or source_ids.numel() == 0:
            yield
            return
        if self.before_eager_gather is not None:
            # The first gather would apply a pending residency boundary; apply it
            # before reading the hot set.
            self.before_eager_gather()
        ids = source_ids.long()
        with cache.host_use():
            hot = self.hot_cache
            residency = self.prefill_residency
            resident_rows = None
            if hot is not None and hot.capacity and residency is not None:
                experts, hot_slots, resident_rows = torch.stack(
                    (ids, hot.expert_to_slot[ids].long(), residency.lookup(ids))
                ).tolist()
            elif hot is not None and hot.capacity:
                experts, hot_slots = torch.stack(
                    (ids, hot.expert_to_slot[ids].long())
                ).tolist()
            else:
                experts = ids.tolist()
                hot_slots = [-1] * len(experts)
            # A resident expert is staged from the residency buffer, like a hot one: no fill.
            resident = (
                [e for e, s, r in zip(experts, hot_slots, resident_rows) if s < 0 <= r]
                if resident_rows is not None
                else []
            )
            unhot = sorted(
                expert for expert, slot in zip(experts, hot_slots) if slot < 0
            )
            taken = set(resident)
            unread = [expert for expert in unhot if expert not in taken]
            # Where each of this call's experts comes from, for the stage trace (host lists only, no sync): hot,
            # resident, read from NVMe (not in the pinned tier now), or else the pinned tier.
            self.last_prefill_sources = {
                "hot": sorted(e for e, s in zip(experts, hot_slots) if s >= 0),
                "resident": sorted(resident),
                "nvme": [e for e in unread if not cache.holds(e)],
            }
            # The layer's first gather reports the claimed rows as its host_fill_rows.
            self._pending_fill_rows = cache.prefetch_rows(unread, protected=experts)
            try:
                yield
            finally:
                self._pending_fill_rows = 0
                cache.finish_fills()

    def _plan_eager_routes(
        self, topk_ids: torch.Tensor, record: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the source IDs to gather and each route's index into them.

        Multi-token forwards gather one row per distinct expert; the residency policy
        still records every route (when ``record``), keeping routed multiplicity.
        """
        flat_ids = topk_ids.reshape(-1)
        if should_dedup(topk_ids):
            source_ids, compact_ids = torch.unique(
                flat_ids, sorted=True, return_inverse=True
            )
        else:
            source_ids = flat_ids
            compact_ids = _cached_arange(
                flat_ids.numel(), flat_ids.device, topk_ids.dtype
            )
        if record:
            self.record_routes(topk_ids)
        return source_ids, compact_ids

    def record_routes(self, topk_ids: torch.Tensor) -> None:
        """Count every route of a forward in the residency policy, once per forward.

        Every id in ``topk_ids`` must be in ``[0, num_experts)``, on the residency
        policy's device, with the forward's full multiplicity. A caller whose ids can
        be negative or sentinels (padding, masked routes) must filter them first:
        this does not, so NVFP4 prefill, which never has such ids, pays no extra
        masked select. ``ExpertResidencyPolicy.record_routes`` runs ``torch.bincount``
        and raises on a negative id or a device mismatch.

        Skipped during CUDA stream capture. ``gather`` calls it itself with ids it has
        already range-checked; a consumer of ``gather_experts`` calls it separately.
        """
        residency_policy = self.residency_policy
        flat_ids = topk_ids.reshape(-1)
        if residency_policy is not None and not (
            flat_ids.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            from sglang.srt.layers.moe.hot_cache_calibration import calibrating

            # The startup hot-cache calibration's dummy prefill must not move residency.
            if not calibrating():
                residency_policy.record_routes(flat_ids)

    def gather(
        self, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return compact route IDs and the expert rows they index.

        Routes of at most ``graph_gather_rows`` take the capturable graph gather.
        Eager results follow the leading-dimension rule of ``_gather_cached``; graph
        gathers return the fixed hot-cache tensors.
        """
        if topk_ids.device.type != "cuda":
            raise ValueError("selected expert IDs must be on CUDA")
        if not self.graph_gather_suspended and 0 < topk_ids.numel() <= self.graph_gather_rows:
            return self._gather_graph(topk_ids)
        # A source score may have forked a side pull for this target even though this
        # eager shape is outside graph-gather support. The pull is unusable here but
        # must join before its state is reused.
        prefetch_puller = getattr(self, "prefetch_puller", None)
        if prefetch_puller is not None:
            prefetch_puller.join_unsupported_target(self.layer_id)
        if self.before_eager_gather is not None:
            self.before_eager_gather()
        flat_ids = topk_ids.reshape(-1)
        prefetch_coordinator = getattr(self, "prefetch_coordinator", None)
        if flat_ids.numel() == 0:
            raise ValueError("selected expert IDs cannot be empty")
        if bool(((flat_ids < 0) | (flat_ids >= self.num_experts)).any().item()):
            raise ValueError(
                f"selected expert ID is outside [0, {self.num_experts - 1}]"
            )

        source_ids, compact_ids = self._plan_eager_routes(topk_ids, record=False)
        cap = self.format.max_gather_rows
        if cap is not None and source_ids.numel() > cap:
            raise ValueError(
                f"eager gather of {source_ids.numel()} experts exceeds the format's "
                f"max_gather_rows={cap}; gather in chunks with iter_gather_experts"
            )
        self.record_routes(topk_ids)
        if prefetch_coordinator is not None:
            prefetch_coordinator.synchronous_correction(
                source_ids.tolist(), lambda _: None
            )
        next_layer_prefetch = getattr(self, "next_layer_prefetch", None)
        if next_layer_prefetch is not None:
            next_layer_prefetch(source_ids)
        return self._gather_eager_rows(source_ids, compact_ids, topk_ids)

    def gather_experts(
        self, source_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Gather the rows of the distinct experts ``source_ids`` for an eager consumer.

        Returns ``(row_of_source, rows)``, where ``rows[name][row_of_source[i]]`` holds
        expert ``source_ids[i]``. ``rows`` are the hot cache's own slot tensors when
        every expert is resident, else staging buffers that the next eager gather of
        any layer reuses: enqueue the consuming work on the current stream before
        calling into this streamer again (``next()`` on an ``iter_gather_experts``
        iterator included), and clone any row to keep past that point.

        Routes are not recorded: call ``record_routes`` once with the forward's full
        ``topk_ids``. At most the format's ``max_gather_rows`` experts per call; see
        ``iter_gather_experts``. Validates ``source_ids`` itself (1-D, in range,
        distinct); a caller that already validated a larger id set should use the
        unvalidated ``_gather_experts`` per chunk.
        """
        if source_ids.ndim != 1:
            raise ValueError("gather_experts needs a 1-D tensor of expert IDs")
        count = source_ids.numel()
        if count == 0:
            raise ValueError("gather_experts needs a nonempty tensor of expert IDs")
        if bool(((source_ids < 0) | (source_ids >= self.num_experts)).any().item()):
            raise ValueError(
                f"selected expert ID is outside [0, {self.num_experts - 1}]"
            )
        if torch.unique(source_ids).numel() != count:
            raise ValueError("gather_experts needs distinct expert IDs")
        return self._gather_experts(source_ids)

    def _gather_experts(
        self, source_ids: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The unvalidated core of ``gather_experts``.

        ``source_ids`` must already be a 1-D, in-range, distinct tensor of expert IDs;
        ``gather_experts`` and ``iter_gather_experts`` validate once before any chunk
        reaches here. Still enforces the format's ``max_gather_rows`` cap and the
        prefetch refusal per call, since the cap can vary by chunk.
        """
        count = source_ids.numel()
        self._begin_eager_chunk(count)
        compact_ids = _cached_arange(count, source_ids.device, source_ids.dtype)
        row_of_source, rows = self._gather_eager_rows(
            source_ids, compact_ids, source_ids.reshape(1, -1)
        )
        return row_of_source.reshape(-1), rows

    def _begin_eager_chunk(self, count: int) -> None:
        """Per-chunk checks: the ``max_gather_rows`` cap and the prefetch refusal.

        Also applies a pending residency boundary.
        """
        cap = self.format.max_gather_rows
        if cap is not None and count > cap:
            raise ValueError(
                f"gather of {count} experts exceeds the format's max_gather_rows={cap}"
            )
        if (
            getattr(self, "prefetch_coordinator", None) is not None
            or getattr(self, "next_layer_prefetch", None) is not None
        ):
            raise ValueError("gather_experts does not drive expert prefetch")
        if self.before_eager_gather is not None:
            self.before_eager_gather()

    def _gather_experts_host(
        self, source_ids: torch.Tensor
    ) -> tuple[list[int], dict[str, torch.Tensor]]:
        """``_gather_experts`` returning ``row_of_source`` as a host list.

        The list is read with the chunk's pre-gather sync.
        """
        count = source_ids.numel()
        self._begin_eager_chunk(count)
        compact_ids = _cached_arange(count, source_ids.device, source_ids.dtype)
        hot: list = []
        _, rows = self._gather_eager_rows(
            source_ids, compact_ids, source_ids.reshape(1, -1), hot_out=hot
        )
        # Without a hot cache the other paths return compact_ids: source i is row i.
        return (host_row_of_source(*hot) if hot else list(range(count))), rows

    def iter_gather_experts(
        self, source_ids: torch.Tensor, chunk_rows: int | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]]:
        """Yield ``(chunk_ids, row_of_source, rows)`` over chunks of distinct experts.

        Each chunk is one gather of at most ``chunk_rows`` experts (default: the
        format's ``max_gather_rows``, else all at once). A chunk's rows share staging
        with the next chunk, so consume them (see ``gather_experts`` for the
        staging-reuse contract) before advancing. When the iteration ends,
        ``last_gather_stats`` holds the sum over its chunks, so observers count the
        forward once.

        Validates ``source_ids`` once, up front (1-D, in range, distinct), then
        dispatches every chunk through the unvalidated ``_gather_experts``, so a
        multi-chunk gather does not repeat the range and distinctness syncs.
        """
        if source_ids.ndim != 1:
            raise ValueError("iter_gather_experts needs a 1-D tensor of expert IDs")
        count = source_ids.numel()
        if count == 0:
            return
        if bool(((source_ids < 0) | (source_ids >= self.num_experts)).any().item()):
            raise ValueError(
                f"selected expert ID is outside [0, {self.num_experts - 1}]"
            )
        if torch.unique(source_ids).numel() != count:
            raise ValueError("iter_gather_experts needs distinct expert IDs")
        cap = self.format.max_gather_rows
        if chunk_rows is None:
            chunk_rows = cap if cap is not None else count
        chunk_rows = index(chunk_rows)
        if chunk_rows < 1:
            raise ValueError("gather chunks need at least one row")
        if cap is not None and chunk_rows > cap:
            raise ValueError(
                f"gather chunks of {chunk_rows} rows exceed the format's "
                f"max_gather_rows={cap}"
            )
        chunk_stats = []
        try:
            for start in range(0, count, chunk_rows):
                chunk = source_ids[start : start + chunk_rows]
                row_of_source, rows = self._gather_experts(chunk)
                chunk_stats.append(self.last_gather_stats)
                yield chunk, row_of_source, rows
        finally:
            if chunk_stats:
                self.last_gather_stats = _sum_gather_stats(chunk_stats)

    def iter_gather_experts_host(
        self,
        source_ids: torch.Tensor,
        experts: list[int],
        chunk_rows: int | None = None,
    ) -> Iterator[tuple[list[int], list[int], dict[str, torch.Tensor]]]:
        """``iter_gather_experts`` for a caller holding ``source_ids`` on the host.

        ``experts`` is the host copy of ``source_ids``. Yields each chunk's expert ids
        and ``row_of_source`` as lists, read with the chunk's own pre-gather sync, so
        consuming a chunk needs no readback and the host can run ahead of its gather.
        Validated on the host. The staging-reuse contract and ``last_gather_stats``
        are ``iter_gather_experts``'s.
        """
        count = len(experts)
        if source_ids.ndim != 1 or source_ids.numel() != count:
            raise ValueError(
                "iter_gather_experts_host needs a 1-D source_ids as long as experts"
            )
        if count == 0:
            return
        if min(experts) < 0 or max(experts) >= self.num_experts:
            raise ValueError(
                f"selected expert ID is outside [0, {self.num_experts - 1}]"
            )
        if len(set(experts)) != count:
            raise ValueError("iter_gather_experts_host needs distinct expert IDs")
        cap = self.format.max_gather_rows
        if chunk_rows is None:
            chunk_rows = cap if cap is not None else count
        chunk_rows = index(chunk_rows)
        if chunk_rows < 1:
            raise ValueError("gather chunks need at least one row")
        if cap is not None and chunk_rows > cap:
            raise ValueError(
                f"gather chunks of {chunk_rows} rows exceed the format's "
                f"max_gather_rows={cap}"
            )
        chunk_stats = []
        try:
            for start in range(0, count, chunk_rows):
                row_of_source, rows = self._gather_experts_host(
                    source_ids[start : start + chunk_rows]
                )
                chunk_stats.append(self.last_gather_stats)
                yield experts[start : start + chunk_rows], row_of_source, rows
        finally:
            if chunk_stats:
                self.last_gather_stats = _sum_gather_stats(chunk_stats)

    def _gather_eager_rows(
        self,
        source_ids: torch.Tensor,
        compact_ids: torch.Tensor,
        topk_ids: torch.Tensor,
        hot_out: list | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run one eager gather and add the host row reads it caused to its stats."""
        self._gather_read_stats = RowReadStats()
        try:
            result = self._dispatch_eager_rows(
                source_ids, compact_ids, topk_ids, hot_out=hot_out
            )
            read = self._gather_read_stats
        finally:
            self._gather_read_stats = None
        if read.rows:
            self.last_gather_stats = replace(
                self.last_gather_stats,
                host_read_rows=read.rows,
                host_read_file_bytes=read.file_bytes,
                host_read_split_bytes=read.split_bytes,
                host_read_ns=read.read_ns,
                host_split_ns=read.split_ns,
            )
        fill_rows, self._pending_fill_rows = self._pending_fill_rows, 0
        if fill_rows:
            self.last_gather_stats = replace(
                self.last_gather_stats, host_fill_rows=fill_rows
            )
        return result

    def _dispatch_eager_rows(
        self,
        source_ids: torch.Tensor,
        compact_ids: torch.Tensor,
        topk_ids: torch.Tensor,
        hot_out: list | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Pick the eager path: hot cache, else pinned host cache, else uncached."""
        if self.hot_cache is not None and self.hot_cache.capacity:
            return self._gather_cached(
                source_ids, compact_ids, topk_ids, hot_out=hot_out
            )
        if (
            self.pinned_host_cache is not None
            and self.pinned_host_cache.capacity
            and self.file_source_bytes_per_expert is not None
        ):
            return self._gather_pinned_host(source_ids, compact_ids, topk_ids)
        return self._gather_uncached(source_ids, compact_ids, topk_ids)

    def _gather_uncached(
        self,
        source_ids: torch.Tensor,
        compact_ids: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Gather rows straight from their sources, with no hot or pinned cache.

        Returned tensors follow the leading-dimension rule of ``_gather_cached``.
        """
        row_count = source_ids.numel()
        self.last_gather_stats = ExpertGatherStats(
            row_count,
            0,
            row_count,
            row_count * (self.bytes_per_expert - self.host_bytes_per_expert),
            row_count * self.host_bytes_per_expert,
            row_count * self.bytes_per_expert,
            routed_rows=compact_ids.numel(),
            routed_miss_rows=compact_ids.numel(),
            unique_miss_rows=row_count,
        )
        capacity = self._eager_capacity(row_count)
        sources = {name: self.source(name) for name in self.tensor_names}
        pageable_source = any(
            source is None
            or (source.device.type == "cpu" and not is_gpu_readable_host_tensor(source))
            for source in sources.values()
        )
        cpu_ids = (
            _copy_indices_to_cpu(source_ids, capacity, self._sync_wait_nvtx) if pageable_source else None
        )
        kernel_rows = capacity if should_dedup(topk_ids) else row_count
        padded: dict[str, torch.Tensor] = {}
        pageable_outputs: dict[str, torch.Tensor] = {}
        for name in self.tensor_names:
            source = sources[name]
            spec = self.spec(name)
            padded[name] = _staging_buffer(
                name,
                kernel_rows,
                capacity,
                spec.row_shape,
                spec.dtype,
                topk_ids.device,
            )
            output = padded[name][:row_count]
            if source is not None and source.device.type == "cuda":
                torch.index_select(source, 0, source_ids, out=output)
            elif source is not None and is_gpu_readable_host_tensor(source):
                source_bytes = source.view(torch.uint8)
                output_bytes = output.view(torch.uint8)
                row_bytes = source_bytes.numel() // self.num_experts
                block = 1024
                _gather_host_rows_kernel[(row_count, triton.cdiv(row_bytes, block))](
                    source_bytes,
                    source_ids,
                    output_bytes,
                    row_bytes,
                    BLOCK=block,
                )
            else:
                pageable_outputs[name] = output
        if pageable_outputs:
            self._read_pageable_rows(cpu_ids, pageable_outputs, row_count, capacity)
        return compact_ids.reshape(topk_ids.shape).to(topk_ids.dtype), padded
