"""The copy engine's host half (CPU; LEASE_PROTOCOL.md, "Copy engine"): copy-engine lanes, CopyDone, the gate, and
pause.

The device types a resident lane of a captured post kHitCopy while the copy engine is armed, and the service hands the
copy to its copy thread at record time. The CPU test backend lands a job's bytes only when the test releases its mark,
so each test can hold a copy in flight and look at what the service has published meanwhile.
"""

import os
import time

import pytest
import torch

from sglang.kernels.ops.moe.expert_lease_block import wire_layout
from sglang.kernels.ops.moe import expert_lease_block as lease
from sglang.kernels.ops.moe.expert_stream_transport import (
    new_hot_page,
    new_page,
)
from sglang.srt.layers.moe.ram_slot_map import LaneKind
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.expert_stream_chain_sim import ChainSim
from sglang.test.expert_stream_ram_miss_fixtures import (
    assert_aborted,
    attached_host,
    ram_miss_setup,
    run_host_script,
)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

DEMAND_RECORDS = lease.wire_layout(8).demand_records

ROW = 1
DST_ROWS = 6


def _host(tmp_path, **host_kw):
    # Six slots, two staging: four mappable rows.
    s = ram_miss_setup(
        tmp_path, capacity=6, mirror_weights=(1.0, 1.0), hidden=256, inter=512
    )
    page = new_page(pin=False, wire=wire_layout(8))
    host = attached_host(s, page, k=2, **host_kw)
    return s, page, host, ChainSim(host, page, s.slabs)


def _copy_table(s, dst):
    return torch.tensor(
        [
            [
                slab.data_ptr(),
                dst[name].data_ptr(),
                slab[0].numel() * slab.element_size(),
            ]
            for name, slab in s.slabs[ROW].items()
        ],
        dtype=torch.int64,
    )


def _copy_engine(s, host, *, arm=True, wait_timeout_ms=2000):
    """The CPU backend, a copy table from the row's slabs to host "destination" tensors, and (by default) armed."""
    host.enable_copy_engine(-1, wait_timeout_ms=wait_timeout_ms)
    dst = {
        name: torch.zeros((DST_ROWS,) + tuple(slab.shape[1:]), dtype=slab.dtype)
        for name, slab in s.slabs[ROW].items()
    }
    host.set_copy_table(ROW, _copy_table(s, dst), DST_ROWS)
    # The table holds raw addresses of these tensors and the copy thread writes through them until host.stop(), so
    # they must outlive a caller that drops the return value (a freed destination is a heap-use-after-free that
    # corrupts the allocator and crashes a later test, or hangs the run in malloc).
    host._copy_destinations = dst
    if arm:
        host.arm_copy_engine()
    return dst


def test_the_copy_destinations_outlive_a_caller_that_drops_them(tmp_path):
    """The copy table points into the destination tensors, so the helper keeps them alive for the host's lifetime."""
    import gc
    import weakref

    s, page, host, sim = _host(tmp_path)
    try:
        refs = [weakref.ref(t) for t in _copy_engine(s, host).values()]
        gc.collect()
        assert all(ref() is not None for ref in refs)
    finally:
        host.stop()


def _load(sim, host, experts):
    """Make ``experts`` resident in row ROW through a plain (uncaptured) request of misses."""
    req = sim.post(ROW, experts)
    assert host.pump() == 1 and sim.wait_served(req)
    return req


def _slot_of(host, expert):
    return host.mapping(ROW)[expert]


def _rows_equal(dst, slabs, dst_row, host_slot):
    return all(
        torch.equal(
            dst[n][dst_row].view(torch.uint8), slabs[n][host_slot].view(torch.uint8)
        )
        for n in dst
    )


def _until(predicate, timeout_s=5.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return False


def test_a_copy_lane_completes_only_on_the_observed_completion(tmp_path):
    """Mutants: complete a job without querying its mark, or publish CopyDone at record time -- red on the CopyDone and
    byte checks made while the mark is held."""
    s, page, host, sim = _host(tmp_path)
    try:
        dst = _copy_engine(s, host)
        assert sim.copy_armed(), "arming publishes kCopyArmed for the device"
        _load(sim, host, [3])
        slot = _slot_of(host, 3)
        req = sim.post(ROW, [3], dst=[2], captured=True)
        assert req.kinds == [LaneKind.HIT_COPY] and req.slots == [slot]
        assert host.pump() == 1
        time.sleep(0.05)  # the copy thread has had every chance to publish early
        assert sim.copy_done(req) != req.gen, (
            "CopyDone published before the copy completed"
        )
        assert not any(dst[n][2].view(torch.uint8).any() for n in dst), (
            "bytes landed before the release"
        )
        host.copy_engine_release(1)
        assert host.copy_engine_idle(5.0)
        assert sim.copy_done(req) == req.gen
        assert _rows_equal(dst, s.slabs[ROW], 2, slot)
        counters = host.counters()
        assert counters["copy_jobs"] == 1 and counters["copy_lanes"] == 1
    finally:
        host.stop()


def test_the_record_carries_the_destination_slots_and_the_flag(tmp_path):
    """The service copies each lane to the destination the record names: two lanes posted with destinations 5 and 1
    land in those rows, not in rows 0 and 1; posted without CAPTURED, the device types them SM hits and the service
    copies nothing. Mutant: copy lane i to row i."""
    s, page, host, sim = _host(tmp_path)
    try:
        dst = _copy_engine(s, host)
        _load(sim, host, [3, 4])
        slots = [_slot_of(host, 3), _slot_of(host, 4)]
        plain = sim.post(ROW, [3, 4], dst=[5, 1])
        assert plain.kinds == [LaneKind.HIT_SM, LaneKind.HIT_SM] and host.pump() == 1
        assert host.copy_engine_marked() == 0
        req = sim.post(ROW, [3, 4], dst=[5, 1], captured=True)
        assert req.kinds == [LaneKind.HIT_COPY, LaneKind.HIT_COPY] and host.pump() == 1
        host.copy_engine_release(-1)
        assert host.copy_engine_idle(5.0) and sim.copy_done(req) == req.gen
        assert _rows_equal(dst, s.slabs[ROW], 5, slots[0]) and _rows_equal(
            dst, s.slabs[ROW], 1, slots[1]
        )
        assert not any(dst[n][0].view(torch.uint8).any() for n in dst), (
            "a lane was copied to its own index"
        )
    finally:
        host.stop()


def test_only_hit_lanes_are_copied(tmp_path):
    s, page, host, sim = _host(tmp_path)
    try:
        dst = _copy_engine(s, host)
        _load(sim, host, [2, 3])
        req = sim.post(ROW, [3, 5, 2], dst=[0, 1, 5], captured=True)
        assert req.kinds == [LaneKind.HIT_COPY, LaneKind.MISS_GPU, LaneKind.HIT_COPY]
        assert host.pump() == 1 and sim.wait_served(req)
        host.copy_engine_release(-1)
        assert host.copy_engine_idle(5.0)
        assert sim.copy_done(req) == req.gen
        assert _rows_equal(dst, s.slabs[ROW], 0, _slot_of(host, 3)) and _rows_equal(
            dst, s.slabs[ROW], 5, _slot_of(host, 2)
        )
        assert not any(dst[n][1].view(torch.uint8).any() for n in dst), (
            "the miss lane was copied by the copy engine"
        )
    finally:
        host.stop()


@pytest.mark.parametrize(
    "case", ["uncaptured", "unarmed", "no_slot", "slot_past_table"]
)
def test_a_lane_the_copy_engine_cannot_take_is_an_sm_hit(tmp_path, case):
    """The device types no copy lane for an eager post, an unarmed engine, or a destination outside the table (R1-4's
    dst_ok); the service then copies nothing."""
    s, page, host, sim = _host(tmp_path)
    try:
        _copy_engine(s, host, arm=case != "unarmed")
        _load(sim, host, [3])
        dst = {"no_slot": [-1], "slot_past_table": [DST_ROWS]}.get(case, [1])
        dst_ok = 0 <= dst[0] < DST_ROWS
        from sglang.srt.layers.moe.ram_slot_map import type_lanes

        assert sim.apply_pending(ROW)  # as the post does first
        kinds, slots = type_lanes(
            [3],
            sim.replica.ram_slot[ROW],
            sim.replica.staging[ROW],
            sim.split(),
            lanes=sim.wire.lanes,
            captured=case != "uncaptured",
            copy_armed=sim.copy_armed(),
            hit_copy="ce",
            cpu_on=False,
            cpu_misses=False,
            dst_ok=[dst_ok],
        )
        assert kinds == [LaneKind.HIT_SM]
        sim.post(
            ROW, [3], dst=dst, captured=case != "uncaptured", kinds=kinds, slots=slots
        )
        assert host.pump() == 1
        assert host.counters()["copy_jobs"] == 0 and host.copy_engine_marked() == 0
    finally:
        host.stop()


def test_a_copy_lane_on_an_ineligible_destination_aborts(tmp_path):
    """The host enforces what the device should have checked: a forged kHitCopy past the copy table fails stop."""
    result = run_host_script(
        tmp_path,
        _COPY_ENGINE_SCRIPT
        + """
slot = host.mapping(ROW)[3]
sim.post(ROW, [3], dst=[6], captured=True, kinds=[1], slots=[slot])
host.pump()
print("reached")
""",
        staging=2,
    )
    assert_aborted(result, "ineligible")


_COPY_ENGINE_SCRIPT = """
ROW = 1
dst = {n: torch.zeros((6,) + tuple(slab.shape[1:]), dtype=slab.dtype) for n, slab in s.slabs[ROW].items()}
table = torch.tensor(
    [[slab.data_ptr(), dst[n].data_ptr(), slab[0].numel() * slab.element_size()] for n, slab in s.slabs[ROW].items()],
    dtype=torch.int64,
)
host.enable_copy_engine(-1, wait_timeout_ms=50)
host.set_copy_table(ROW, table, 6)
host.arm_copy_engine()
req = sim.post(ROW, [3])
assert host.pump() == 1
"""


@pytest.mark.parametrize("fault", ["issue", "query"])
def test_a_copy_whose_completion_cannot_be_established_aborts_the_process(
    tmp_path, fault
):
    """CopyDone without an observed completion would let the device read a destination the copy has not filled."""
    result = run_host_script(
        tmp_path,
        _COPY_ENGINE_SCRIPT
        + f"""
host.copy_engine_fail(issue={fault == "issue"}, query={fault == "query"})
req = sim.post(ROW, [3], dst=[1], captured=True)
host.pump()
host.copy_engine_release(-1)
host.copy_engine_idle(5.0)
time.sleep(0.5)
print("reached")
""",
        staging=2,
    )
    assert_aborted(result, "RAM miss copy engine: copy of request")


def test_a_copy_wait_held_past_its_timeout_aborts_the_process(tmp_path):
    """A copy held forever (its mark never released) against a 50 ms copy-wait timeout: the watchdog aborts rather
    than leave the decode stream waiting on the gate."""
    result = run_host_script(
        tmp_path,
        _COPY_ENGINE_SCRIPT
        + """
req = sim.post(ROW, [3], dst=[2], captured=True)
assert host.pump() == 1
host.start_thread()
sim.close_copy_gate(req)
time.sleep(3.0)
print("reached")
""",
        staging=2,
    )
    assert_aborted(result, "a copy wait held the decode stream")


def test_arming_the_copy_engine_before_it_is_enabled_is_refused(tmp_path):
    s, page, host, sim = _host(tmp_path)
    try:
        with pytest.raises(Exception, match="not enabled"):
            host.arm_copy_engine()
    finally:
        host.stop()


def test_pause_refuses_while_a_copy_job_is_outstanding(tmp_path):
    """The caller of pause() must have synchronized the stream, so a copy still held is a refusal, not a wait forever.
    Once the copy completes, the pause is granted."""
    s, page, host, sim = _host(tmp_path)
    try:
        _copy_engine(s, host)
        _load(sim, host, [3])
        req = sim.post(ROW, [3], dst=[1], captured=True)
        assert host.pump() == 1
        host.start_thread(fatal_wait_s=60.0)
        with pytest.raises(RuntimeError, match="copy thread still has a job"):
            host.pause(0.2)
        host.copy_engine_release(-1)
        assert sim.copy_wait(req, 5.0)
        host.pause(5.0)
        host.resume()
    finally:
        host.stop()


def test_lapped_hit_only_records_do_not_stall(tmp_path):
    """R1-2: with GPU hot on, SM-hit-only records nothing waits for may lap the ring and their hot records. Each is
    skipped as an overrun, the map is untouched, and the next miss chain is served normally."""
    hot_page = new_hot_page(6, pin=False)
    s, page, host, sim = _host(tmp_path, hot_page=hot_page)
    try:
        _load(sim, host, [3])
        mapping = host.mapping(ROW)
        for _ in range(
            DEMAND_RECORDS + 8
        ):  # past the ring, with no host pass in between
            sim.post(ROW, [3])
        assert host.pump() == 1
        while host.pump():
            pass
        assert host.counters()["overruns"] > 0
        assert host.mapping(ROW) == mapping
        req = sim.post(ROW, [4])
        assert host.pump() == 1 and sim.wait_served(req)
    finally:
        host.stop()


def test_a_stale_hot_record_on_a_hit_only_record_is_an_overrun_not_fatal(tmp_path):
    """The hot record a later post overwrote: for a record of SM hits only the service skips it."""
    hot_page = new_hot_page(6, pin=False)
    s, page, host, sim = _host(tmp_path, hot_page=hot_page)
    try:
        _load(sim, host, [3])
        before = host.counters()["overruns"]
        req = sim.post(ROW, [3], hot_seq=1)
        assert req.kinds == [LaneKind.HIT_SM] and host.pump() == 1
        assert host.counters()["overruns"] == before + 1
    finally:
        host.stop()


# ---- SGLANG_EXPERT_STREAM_ENABLE_SM_SMALL_COPIES: CW reads the small tensors itself ----


def _sm_copy_engine(s, host):
    """As _copy_engine, with the row's small (non-trellis) entries left to CW's SM reads."""
    from sglang.kernels.ops.moe.expert_stream_transport import EXL3_BUILD
    from sglang.srt.layers.moe.expert_engine.row_backend import sm_copy_mask

    host.enable_copy_engine(-1)
    names = list(s.slabs[ROW])
    dst = {
        name: torch.zeros((DST_ROWS,) + tuple(slab.shape[1:]), dtype=slab.dtype)
        for name, slab in s.slabs[ROW].items()
    }
    mask = sm_copy_mask(names, build=EXL3_BUILD)
    host.set_copy_table(ROW, _copy_table(s, dst), DST_ROWS, sm_mask=mask)
    host.arm_copy_engine()
    sm_names = [n for i, n in enumerate(names) if mask >> i & 1]
    return dst, sm_names, [n for n in names if n not in sm_names]


def test_the_sm_mask_leaves_exactly_the_trellis_tensors_on_the_copy_engine():
    from sglang.kernels.ops.moe.expert_stream_transport import EXL3_BUILD
    from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES
    from sglang.srt.layers.moe.expert_engine.row_backend import sm_copy_mask

    assert list(EXL3_STREAMED_NAMES) == [
        "w13_trellis",
        "w13_suh",
        "w13_svh",
        "w2_trellis",
        "w2_suh",
        "w2_svh",
    ]
    assert sm_copy_mask(EXL3_STREAMED_NAMES, build=EXL3_BUILD) == 0b110110


def test_the_python_names_are_the_host_modules_layout():
    """EXL3_STREAMED_NAMES orders the slab table and the copy table; the C++ trait orders the SM mask. A reorder on
    one side would SM-copy a trellis and DMA a scale vector."""
    from sglang.kernels.ops.moe.expert_stream_transport import host_layout
    from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES

    names, small_mask = host_layout()
    assert names == EXL3_STREAMED_NAMES
    assert small_mask == 0b110110


def test_a_copy_table_sm_mask_naming_a_trellis_is_refused(tmp_path):
    """set_copy_table refuses an SM mask outside the layout's small tensors: SM-reading a 13 MB trellis in the copy
    wait would stall the chain instead of using the DMA engine."""
    s, _page, host, _sim = _host(tmp_path)
    try:
        host.enable_copy_engine(-1)
        table = torch.zeros((6, 3), dtype=torch.int64)
        with pytest.raises(RuntimeError, match="exl3 RAM miss: .*small"):
            host.set_copy_table(ROW, table, DST_ROWS, sm_mask=0b000001)
    finally:
        host.stop()


def test_sm_entries_skip_the_dma(tmp_path):
    """The DMA copies only the trellis tensors, and CopyDone is published on its completion; CW copies the small ones
    itself. Mutant: the copy thread issues the SM entries too -- red on the zeroed small tensors."""
    s, page, host, sim = _host(tmp_path)
    try:
        dst, sm_names, dma_names = _sm_copy_engine(s, host)
        assert len(sm_names) == 4 and len(dma_names) == 2
        _load(sim, host, [3])
        slot = _slot_of(host, 3)
        req = sim.post(ROW, [3], dst=[2], captured=True)
        assert req.kinds == [LaneKind.HIT_COPY] and host.pump() == 1
        host.copy_engine_release(-1)
        assert _until(lambda: sim.copy_done(req) == req.gen), "CopyDone never published"
        assert all(
            torch.equal(
                dst[n][2].view(torch.uint8), s.slabs[ROW][n][slot].view(torch.uint8)
            )
            for n in dma_names
        )
        assert not any(dst[n][2].view(torch.uint8).any() for n in sm_names), (
            "the copy engine copied an SM entry"
        )
        assert host.copy_engine_idle(5.0)
    finally:
        host.stop()


def test_sm_small_copies_are_refused_without_the_copy_engine():
    import msgspec

    from sglang.srt.layers.moe.expert_engine.config import CopyConfig, CopyMode
    from sglang.srt.layers.moe.expert_engine.row_backend import check_sm_small_copies

    base = CopyConfig()
    check_sm_small_copies(base)  # off: nothing to check
    with pytest.raises(RuntimeError, match="SGLANG_EXPERT_STREAM_COPY_MODE"):
        check_sm_small_copies(msgspec.structs.replace(base, sm_small_copies=True))
    check_sm_small_copies(
        msgspec.structs.replace(base, sm_small_copies=True, mode=CopyMode.COPY_ENGINE)
    )


def test_the_sm_table_refuses_a_small_tensor_off_16_byte_alignment():
    """CW reads 16-byte units only when both ends allow it and otherwise falls back to 1-byte loads: refuse that at
    bind time rather than run the slow path silently."""
    from types import SimpleNamespace

    from sglang.srt.layers.moe.expert_engine.row_backend import sm_copy_table

    table = torch.tensor(
        [
            [1 << 20, 2 << 20, 1 << 16],
            [(1 << 20) + 8, 2 << 20, 64],
            [1 << 20, (2 << 20) + 4, 64],
            [1 << 20, 2 << 20, 40],
        ],
        dtype=torch.int64,
    )
    segments = SimpleNamespace(table=table)
    assert sm_copy_table(segments, 0b0001).tolist() == [[1 << 20, 2 << 20, 1 << 16]]
    for bad in (0b0010, 0b0100, 0b1000):
        with pytest.raises(ValueError, match="16-byte"):
            sm_copy_table(segments, bad)


# ---- The copy wait's gate (LEASE_PROTOCOL.md, "Copy engine"): CW closes it, the host opens it ----


def test_the_gate_starts_open_so_a_copy_wait_that_closes_nothing_passes(tmp_path):
    s, page, host, sim = _host(tmp_path)
    try:
        _copy_engine(s, host)
        assert sim.copy_gate() == lease.gate_word(0, "open")
    finally:
        host.stop()


def test_the_copy_thread_opens_a_closed_gate_once_copydone_is_published(tmp_path):
    """CW closed the gate before the copy completed (and so found no CopyDone): the copy thread opens it right after
    CopyDone. Mutant: open on the grant, or before CopyDone -- red on the closed-gate check made while the mark is
    held."""
    s, page, host, sim = _host(tmp_path)
    try:
        _copy_engine(s, host)
        _load(sim, host, [3])
        req = sim.post(ROW, [3], dst=[2], captured=True)
        assert req.kinds == [LaneKind.HIT_COPY] and host.pump() == 1
        sim.close_copy_gate(req)
        host.pump()
        time.sleep(0.05)  # every releaser has had its chance to open early
        assert sim.copy_gate() == lease.gate_word(req.seq, "closed"), (
            "the gate opened before CopyDone"
        )
        host.copy_engine_release(1)
        assert _until(lambda: sim.copy_gate() == lease.gate_word(req.seq, "open")), (
            sim.copy_gate()
        )
        assert sim.copy_done(req) == req.gen
    finally:
        host.stop()


def test_a_copy_completion_for_g_leaves_the_next_requests_closed_gate_alone(tmp_path):
    """G's copy completes after CW of G + 1 already closed the gate for G + 1 (CW opened G's gate itself): the host
    changes the gate only by a CAS from G's exact closed word, so G + 1's closed gate stays. Mutant: a plain store of
    open(G) -- red on the gate word."""
    s, page, host, sim = _host(tmp_path)
    try:
        _copy_engine(s, host)
        _load(sim, host, [3])
        req = sim.post(ROW, [3], dst=[2], captured=True)
        assert host.pump() == 1
        next_closed = lease.gate_word(req.seq + 1, "closed")
        sim._set_gate(next_closed)
        host.copy_engine_release(1)
        assert _until(lambda: sim.copy_done(req) == req.gen)
        host.pump()
        assert sim.copy_gate() == next_closed
    finally:
        host.stop()


def test_stopping_the_service_thread_opens_a_closed_gate(tmp_path):
    """Teardown (ExpertStreamHost.stop, the atexit hook): with no copy thread to follow, a copy wait still closed would
    hold its stream forever, so stop_thread opens it. Mutant: no open in stop_thread -- red on the gate word."""
    s, page, host, sim = _host(tmp_path)
    try:
        _copy_engine(s, host)
        _load(sim, host, [3])
        req = sim.post(ROW, [3], dst=[2], captured=True)
        assert host.pump() == 1
        host.start_thread()
        sim.close_copy_gate(
            req
        )  # the mark is held: no CopyDone, nothing else would open it
        host._module.expert_stream_stop_thread(host.handle)
        host.threaded = False
        assert sim.copy_gate() == lease.gate_word(req.seq, "open")
    finally:
        host.copy_engine_release(-1)
        host.stop()


def test_the_host_changes_the_gate_only_by_a_cas_from_the_closed_word():
    """Source pin for the release above: no plain store to the gate is left in the host after its initialisation."""
    from pathlib import Path

    import sglang.kernels.ops.moe.expert_stream_transport as transport

    host = Path(transport.__file__).resolve().parents[2] / "jit/csrc/moe/expert_stream/host"
    # Whitespace-normalized, so clang-format may wrap a call's arguments without breaking the pin.
    # ram_tier.h's class body is split into the .inc.h fragments it includes (a pure move), and Tier into ram_tier_slots.h.
    tier = " ".join(
        " ".join((host / name).read_text().split())
        for name in (
            "ram_tier.h", "ram_tier_slots.h", "ram_tier_fill_copy_cpu.inc.h", "ram_tier_record_support.inc.h",
            "ram_tier_spec_serve.inc.h",
        )
    )
    assert "store_release(lease_ + Wire::kLeaseCopyGate" not in tier
    assert (
        tier.count("std::memcpy(lease_ + Wire::kLeaseCopyGate") == 1
    )  # init_lease_block, before any thread
    assert tier.count("kLeaseCopyGate") == 1, "the tier reaches the gate only through the lease channel"
    assert "channel::complete<TargetChannel>(" in tier and "channel::open_closed_gate<TargetChannel>(" in tier
    # The lease channel's host half (host/lease_channel.h) loads the gate and changes it only by a CAS.
    channel = " ".join((host / "lease_channel.h").read_text().split())
    assert channel.count("S::kGate") == 2, "gate(): one acquire load; cas_gate(): one compare-exchange"
    assert "reinterpret_cast<uint32_t*>(lease + S::kGate), &expected" in channel


def test_the_host_publishes_done_before_it_reads_the_gate():
    """The host half of the Dekker pair (host/lease_channel.h complete): done[G]'s release store, then a seq_cst fence,
    then the gate load and the CAS. Red if the store moves after the gate check or the fence goes: the race either
    leaves a closed gate nobody opens or opens one before done[G] is visible (LEASE_PROTOCOL.md "The lease channel")."""
    from pathlib import Path

    import sglang.kernels.ops.moe.expert_stream_transport as transport

    source = (
        Path(transport.__file__).resolve().parents[2] / "jit/csrc/moe/expert_stream/host/lease_channel.h"
    ).read_text()
    body = source[source.index("void complete(uint8_t* lease, uint32_t seq, uint64_t gen) {"):]
    body = body[: body.index("\n}\n")]
    store = body.index("store_release64(lease + S::kDone")
    fence = body.index("std::atomic_thread_fence(std::memory_order_seq_cst);")
    load = body.index("gate<S>(lease)")
    cas = body.index("cas_gate<S>(")
    assert store < fence < load < cas


def test_the_copy_thread_runs_on_the_cpus_it_is_given(tmp_path):
    """ThreadingConfig puts the copy thread on the GPU's node; enable_copy_engine's cpus are its affinity."""
    s, page, host, sim = _host(tmp_path)
    try:
        cpu = sorted(os.sched_getaffinity(0))[-1]
        host.enable_copy_engine(-1, cpus=[cpu])
        tids = [
            int(tid) for tid in os.listdir("/proc/self/task")
            if open(f"/proc/self/task/{tid}/comm").read().strip() == "exl3-copy-eng"
        ]
        assert len(tids) == 1 and os.sched_getaffinity(tids[0]) == {cpu}
    finally:
        host.stop()
