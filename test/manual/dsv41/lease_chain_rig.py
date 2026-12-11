"""The slot-map chain on a real GPU against the real C++ service: a shared rig for the manual CUDA suites.

``Chain`` builds what the service's ``attach`` builds for each layer -- a host over row images read with O_DIRECT
into registered pinned slabs, every row attached with ``staging`` staging slots, one ``ExpertStreamDevice`` and one
production ``ExpertEngineRowBackend`` per row -- and drives a gather with ``backend.post``: post -> C1 -> S -> CW ->
stream wait -> CC, in one stream.
"""

from __future__ import annotations

import time

import torch

from sglang.kernels.ops.moe.expert_cache_transfer import expert_row_segments
from sglang.kernels.ops.moe.expert_lease_block import wire_layout
from sglang.kernels.ops.moe.expert_stream_transport import (
    ExpertStreamDevice,
    EXL3_BUILD,
    ExpertStreamHost,
    new_hot_page,
    new_page,
    stream_segment_map,
)
from sglang.srt.layers.moe.exl3_expert_layout import build_exl3_expert_layout
from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES, Exl3ExpertFormat
from sglang.srt.layers.moe.expert_engine.row_backend import ExpertEngineRowBackend, sm_copy_mask, sm_copy_table
from sglang.srt.layers.moe.exl3_shard_row_source import Exl3ShardRowSource
from sglang.srt.layers.moe.expert_host_tier import allocate_host_slab, release_host_slabs
from sglang.srt.layers.moe.expert_row_plan import ExpertRowPlan
from sglang.test.expert_stream_fake_exl3 import write_fake_exl3
from sglang.test.expert_stream_ram_miss_fixtures import ROW_IMAGE_DIM, image_tables, paused

# Fourteen slots per row, six of them staging (one per lane a post can miss): eight mappable rows.
LAYERS, EXPERTS, CAPACITY, TOP_K = 2, 16, 14, 6
STAGING = TOP_K
DST_ROWS = TOP_K
READY = 2  # slot_info's state of a resident slot


class Chain:
    def __init__(
        self, tmp_path, *, capacity=CAPACITY, staging=STAGING, mirror_weights=None, timeout_ms=2000, lease_pdl=False,
        copy_engine=False, sm_small_copies=False, copy_wait_ms=2000, start=True, variant="instr", hit_copy="ce",
        cpu_misses=False, gpu_hot=False, lanes=8, experts=EXPERTS, top_k=TOP_K, dst_rows=DST_ROWS, miss_cut=0,
        miss_cut_max=3, layers=LAYERS, spec_share=0, drip_slots=0, drip_chunk_bytes=1 << 20, build=EXL3_BUILD,
    ):
        """``build`` is the host and device build key (FAKE_BUILD for a test that runs the fake CPU kernel);
        ``lanes`` is the build's lane count; ``top_k`` is each row's plan width and ``dst_rows`` its destination
        rows (both at least the widest plan the test posts); ``layers`` is the number of streamed rows;
        ``spec_share`` the speculative pool's entries per row and group (0: no pool); ``drip_slots`` the GPU drip's
        scratch slots (0: off; needs ``copy_engine``), fed by ``host.drip_offer``."""
        self.lanes, self.experts, self.top_k, self.dst_rows = lanes, experts, top_k, dst_rows
        self.build = build
        self.layers = layers
        wire = wire_layout(lanes)
        write_fake_exl3(str(tmp_path), num_layers=layers, num_experts=experts, hidden=ROW_IMAGE_DIM,
                        inter=ROW_IMAGE_DIM, finite=True)
        self.layout = build_exl3_expert_layout(str(tmp_path))
        self.fmt = Exl3ExpertFormat(self.layout, 0, direct=False)
        self.specs = {s.name: s for s in self.fmt.tensor_specs(None)}
        self.names = EXL3_STREAMED_NAMES
        self.slabs = {row: {} for row in range(layers)}
        self.host = None
        try:
            for row in range(layers):
                for n in self.names:
                    spec = self.specs[n]
                    self.slabs[row][n] = allocate_host_slab(capacity, spec.row_shape, spec.dtype, register=True)
            self.tables, _ = image_tables(self.layout, self.slabs, tmp_path, mirror_weights)
            self.page = new_page(pin=True, wire=wire)
            self.hot_page = new_hot_page(experts, pin=True) if gpu_hot else None
            self.host = ExpertStreamHost(
                self.tables, page=self.page,
                slot_map=torch.full((layers, experts), -1, dtype=torch.int32).pin_memory(), variant=variant,
                hot_page=self.hot_page, lanes=lanes, layout=build,
            )
            self.host.reserve_staging(staging)
            if spec_share:
                self.host.reserve_spec_pool(spec_share)
            self.dest = {
                row: {n: torch.zeros((dst_rows,) + self.specs[n].row_shape, dtype=self.specs[n].dtype, device="cuda")
                      for n in self.names}
                for row in range(layers)
            }
            self.segments = {
                row: expert_row_segments([(self.slabs[row][n], self.dest[row][n]) for n in self.names])
                for row in range(layers)
            }
            sm_mask = sm_copy_mask(self.names, build=EXL3_BUILD) if sm_small_copies else 0
            self.scratch = None
            if copy_engine:
                self.host.enable_copy_engine(torch.cuda.current_device(), wait_timeout_ms=copy_wait_ms)
                if drip_slots:
                    self.host.enable_gpu_drip(drip_slots, picks=4, chunk_bytes=drip_chunk_bytes)
                    self.scratch = {
                        n: torch.zeros((drip_slots,) + self.specs[n].row_shape, dtype=self.specs[n].dtype,
                                       device="cuda")
                        for n in self.names
                    }
                    self.drip_table = torch.zeros(32, dtype=torch.int64, device="cuda")
                    self.host.set_drip_scratch([self.scratch[n] for n in self.names], self.drip_table)
                for row in range(layers):
                    self.host.set_copy_table(row, self.segments[row].table, dst_rows, sm_mask=sm_mask)
            if start:
                self.host.start_thread(fatal_wait_s=60.0)
            self.dev = ExpertStreamDevice(
                self.page, self.host.lease_block, device="cuda", layers=layers, experts=experts,
                timeout_ms=timeout_ms, piece_runs=self.host.piece_runs(),
                row_capacities=[int(c) for c in self.tables.capacity], lease_pdl=lease_pdl,
                hit_copy=hit_copy, cpu_misses=cpu_misses, hot_page=self.hot_page, lanes=lanes,
                miss_cut=miss_cut, miss_cut_max=miss_cut_max, layout=build,
            )
            if copy_engine:
                for row in range(layers):
                    self.dev.set_row_copy(row, dst_rows)
            if drip_slots:
                self.dev.enable_gpu_drip(drip_slots, table=self.drip_table)
            host_row_map = torch.full((experts,), -1, dtype=torch.int32, device="cuda")
            self.backends = {
                row: ExpertEngineRowBackend(
                    {0: self.segments[row]}, host_row_map, self.dev, row, top_k,
                    {0: stream_segment_map(self.segments[row], self.tables, row)},
                    copy_engine=copy_engine,
                    copy_sm_table=sm_copy_table(self.segments[row], sm_mask) if sm_mask else None,
                )
                for row in range(layers)
            }
            if drip_slots:
                for row in range(layers):
                    self.backends[row].drip_segments = expert_row_segments(
                        [(self.scratch[n], self.dest[row][n]) for n in self.names]
                    )
        except BaseException:
            self.close()
            raise
        self.plans = {
            row: ExpertRowPlan(
                torch.full((top_k,), -1, dtype=torch.int64, device="cuda"),
                torch.arange(top_k, dtype=torch.int32, device="cuda"),
                torch.zeros(1, dtype=torch.int32, device="cuda"),
            )
            for row in range(layers)
        }

    def close(self):
        try:
            torch.cuda.synchronize()
            if self.host is not None:
                self.host.stop()
        finally:
            release_host_slabs([slab for names in self.slabs.values() for slab in names.values()])

    def plan(self, experts, row=0):
        """Set ``row``'s plan (device copies, so a captured gather replays the new plan) and its protect routes."""
        plan, backend = self.plans[row], self.backends[row]
        ids = torch.full((self.top_k,), -1, dtype=torch.int64)
        ids[: len(experts)] = torch.tensor(experts, dtype=torch.int64)
        plan.expert_ids.copy_(ids)
        plan.count.fill_(len(experts))
        backend.routes.copy_(ids)

    def gather(self, row=0):
        """The production gather of ``row``'s current plan into its destination rows 0..count-1."""
        self.backends[row].post(0, self.plans[row])

    def chain(self, row=0, *, captured=False, before_c1=None, before_cw=None):
        """``backend.post``'s chain step by step, eagerly: ``captured`` sets the record flag an eager post never
        carries (so the post may type copy-engine and CPU lanes), and the hooks run on the stream between the steps."""
        from sglang.kernels.ops.moe.expert_cache_transfer import copy_expert_row_segments_gpu, device_copy_grid_blocks

        backend, plan, dev = self.backends[row], self.plans[row], self.dev
        backend._stage_planned(plan)
        dev.post(row, backend.planned, plan.count, backend.routes, plan.slots, captured=captured)
        if before_c1 is not None:
            before_c1()
        copy_expert_row_segments_gpu(backend.segments[0], dev.host_rows_1, dev.dst_slots_1, dev.go_1)
        if backend.drip_segments is not None:
            copy_expert_row_segments_gpu(
                backend.drip_segments,
                dev.scratch_rows_1,
                dev.scratch_dst_1,
                dev.scratch_go_1,
                grid_blocks=device_copy_grid_blocks(backend.drip_segments.table.device),
            )
        dev.stream(row, backend.planned, plan.count, plan.slots, backend.segments[0], backend.stream_maps[0])
        if before_cw is not None:
            before_cw()
        dev.copy_wait(plan.count, plan.slots, backend.copy_sm_table)

    def kinds(self, count):
        """The lane kinds the last post typed (ram_slot_map.LaneKind values)."""
        return self.dev.lane_kind[:count].tolist()

    def device_map(self, row=0):
        return self.dev.map_bank["ram_slot"][row].tolist()

    def device_staging(self, row=0):
        return self.dev.map_bank["staging"][row].tolist()

    def sync_bulk(self):
        """after_host_use: the host's bulk delta onto the device (paused, or no thread)."""
        torch.cuda.synchronize()
        self.host.pause(10.0)
        try:
            bulk = self.host.take_bulk_delta()
            if bulk.numel():
                self.dev.map_bulk_apply(bulk)
                torch.cuda.synchronize()
        finally:
            self.host.resume()

    def snapshot(self, row=0):
        """Every destination tensor, copied on the gather's stream before anything synchronizes the device."""
        return {n: t.clone() for n, t in self.dest[row].items()}

    def expected(self, experts, row=0):
        layer = int(self.tables.layer_ids[row])
        out = {n: torch.empty((len(experts),) + self.specs[n].row_shape, dtype=self.specs[n].dtype) for n in self.names}
        Exl3ShardRowSource.for_layer(self.layout, layer, self.fmt.segment_map(), direct=False).read(
            torch.tensor(experts), out
        )
        return out

    def check(self, experts, snapshot, row=0):
        want = self.expected(experts, row)
        for lane, expert in enumerate(experts):
            for n in self.names:
                got = snapshot[n][lane].cpu().contiguous().view(torch.uint8)
                assert torch.equal(got, want[n][lane].contiguous().view(torch.uint8)), (lane, expert, n)

    def resident(self, row=0):
        with paused(self.host):
            return {e for state, e, _ in self.host.slot_info(row) if state == READY and e >= 0}

    def handled(self, timeout_s=10.0):
        """The service has finished every record the device posted."""
        posted = int(self.dev.stats()["posted"]) & 0xFFFFFFFF
        return until(lambda: self.host.handled_through() == posted, timeout_s)


def until(predicate, timeout_s=10.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return False
