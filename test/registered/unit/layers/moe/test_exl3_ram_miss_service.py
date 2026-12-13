"""Option C wiring on the host: the native slot table under the pinned tier, the fail-stop
check, residency pushes and the per-step graph trace (CPU; the thread runs, no device)."""

import contextlib
import faulthandler
import json
import os
import shutil
import time
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe import expert_lease_block as lease
from sglang.srt.environ import envs
from sglang.srt.layers.moe.exl3_expert_layout import build_exl3_expert_layout
from sglang.srt.layers.moe.exl3_read_split import StaticSplitPolicy
from sglang.srt.layers.moe.expert_engine import row_backend
from sglang.srt.layers.moe.expert_engine.config import resolved_config
from sglang.srt.layers.moe.expert_engine import service as module
from sglang.srt.layers.moe.expert_engine.formats import get_format
from sglang.srt.layers.moe.expert_engine.formats.exl3 import Exl3ExpertFormat
from sglang.srt.layers.moe.expert_engine.profiles import get_profile_by_name
from sglang.srt.layers.moe.expert_stream import ExpertPinnedHostCache, ExpertStreamer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.expert_stream_fake_exl3 import write_fake_exl3
from sglang.test.expert_stream_chain_sim import ChainSim
from sglang.test.expert_stream_ram_miss_fixtures import (
    ROW_IMAGE_DIM,
    DirectUpdaterStandIn,
    dsv41_exl3_pairing,
    paused,
    service_row_images,
    write_row_images,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

LAYERS, EXPERTS, CAPACITY = 2, 6, 3


@pytest.fixture(autouse=True)
def hang_guard():
    # The service thread and its handshakes run in C++: a broken handshake or join hangs,
    # so dump every stack and exit instead (pytest-timeout could not interrupt it).
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def tiers(tmp_path, monkeypatch):
    """The service reads row images with O_DIRECT (service_row_images), as in production; a demand is posted as the
    device posts it (_demand)."""
    write_fake_exl3(str(tmp_path), num_layers=LAYERS, num_experts=EXPERTS, hidden=ROW_IMAGE_DIM, inter=ROW_IMAGE_DIM)
    layout = build_exl3_expert_layout(str(tmp_path))
    module.ExpertEngineService._instance = None
    module.ExpertEngineService.bind(**dsv41_exl3_pairing())
    streamers, caches = {}, {}
    with contextlib.ExitStack() as stack:
        stack.enter_context(service_row_images(tmp_path))
        with envs.SGLANG_EXPERT_STREAM_ROW_SOURCE.override("shards"), envs.SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER.override(True):
            for layer_id in range(LAYERS):
                layer = torch.nn.Module()
                layer.layer_id = layer_id
                # No ``direct`` with images: SGLANG_EXPERT_STREAM_FILE_READER=uring_direct decides it, as in production.
                fmt = Exl3ExpertFormat(layout, layer_id, source_root=str(tmp_path))
                streamer = ExpertStreamer(layer, fmt.names, layer_id=layer_id, format=fmt)
                layer._nvfp4_expert_streamer = streamer
                options = fmt.pinned_tier_options(layer)
                # One more than the mappable rows: the service stages one slot per row (the planned width of 1).
                caches[layer_id] = ExpertPinnedHostCache(streamer, CAPACITY + 1, device="cpu", **options)
                streamers[layer_id] = streamer
        service = module.ExpertEngineService.get()
        service.plan_gather_width(1)
        yield service, streamers, caches
        service.shutdown()
    module.ExpertEngineService._instance = None


def _reconfigure(service):
    """Give the service the config the current environment resolves to.

    A service resolves its config once, when it is built, and reads no env after that; a test that sets an env after
    the ``tiers`` fixture built the service calls this inside the override, as a launch that set it first would have
    built the service with it. The service has not started, so nothing was derived from the old config yet.
    """
    service.config = resolved_config()
    return service


def _holds(host, row, expert):
    """True once ``expert`` holds a slot of ``row`` (LOADING or READY), as ``contains`` says, read paused: ``contains``
    refuses while the service thread runs unpaused."""
    with paused(host):
        return expert in host.slot_to_expert(row)


def _sim(service):
    """The device stand-in for this service, over the staging slots it reserved at start."""
    sim = getattr(service, "_test_sim", None)
    if sim is None:
        sim = service._test_sim = ChainSim(service.host, service.page, {})
    return sim


def _demand(service, row, experts):
    """One demand for ``experts`` of ``row`` as the device posts it, after the eager changes reached the device's map
    (taken while paused, as after_host_use's bulk apply does), served."""
    sim = _sim(service)
    # The class's own pause, not an instance attribute a test may have wrapped to count the service's pauses.
    type(service.host).pause(service.host, 10.0)
    try:
        sim.sync_bulk()
    finally:
        type(service.host).resume(service.host)
    req = sim.post(row, experts)
    assert sim.wait_served(req, timeout_s=10.0) and sim.wait_handled(req, timeout_s=10.0)


def test_the_pinned_tier_runs_on_the_native_slot_table(tiers):
    service, streamers, caches = tiers
    cache = caches[1]
    assert isinstance(cache._lru, row_backend.NativePinnedSlotTable)
    cache.ensure_rows(torch.tensor([4, 2]))
    row = service.row_of(1)
    assert _holds(service.host, row, 4) and _holds(service.host, row, 2)
    assert cache.expert_to_slot[4].item() == service.host.mapping(row)[4]
    assert service.slot_map[row, 4].item() == cache.expert_to_slot[4].item()


def test_the_service_reads_through_the_mirror_roots_the_env_names(tiers, tmp_path):
    service, streamers, caches = tiers
    roots = [tmp_path.parent / f"{tmp_path.name}_mirror{i}" for i in range(2)]
    for root in roots:
        shutil.copytree(tmp_path, root)
    fmt = streamers[1].format
    write_row_images(fmt.layout, str(tmp_path), [str(root) for root in roots])
    mirror = {"dirs": os.pathsep.join(map(str, roots)), "weights": "3:1"}
    with envs.SGLANG_EXPERT_STREAM_MIRROR.override(json.dumps(mirror)):
        caches[1].ensure_rows(torch.tensor([4, 2]))
    tables = service.host.tables
    assert tables.parts == 2
    assert all(path.startswith(str(root)) for path, root in zip(tables.paths, roots * len(tables.paths)))
    # Every row's parts are what the eager policy plans for 3:1 over the page-rounded image, clipped at its end.
    image = int(tables.slot_bytes)
    split = StaticSplitPolicy((3.0, 1.0)).plan(-(-image // 4096) * 4096)
    planned = [min(lo + n, image) - min(lo, image) for lo, n in zip(split.starts, split.part_bytes)]
    assert bool((tables.extents[..., 2] == torch.tensor(planned)).all())
    row = service.row_of(1)
    assert _holds(service.host, row, 4) and _holds(service.host, row, 2)


def test_the_service_refuses_a_mirror_configuration_the_eager_source_refuses(tiers, tmp_path):
    service, streamers, caches = tiers
    with envs.SGLANG_EXPERT_STREAM_MIRROR.override(json.dumps({"dirs": str(tmp_path)})):  # the checkpoint itself
        with pytest.raises(ValueError, match="not a mirror of it"):
            caches[1].ensure_rows(torch.tensor([4]))


def _start_service_on_mirrors_without_images(tiers, tmp_path):
    """Start the ``tiers`` service over a mirror root that holds a copy of the checkpoint's shards and no
    exl3_row_images: a checkpoint nobody converted."""
    service, streamers, caches = tiers
    root = tmp_path.parent / f"{tmp_path.name}_mirror_without_images"
    shutil.copytree(tmp_path, root)
    assert not (root / "exl3_row_images").exists()
    with envs.SGLANG_EXPERT_STREAM_MIRROR.override(json.dumps({"dirs": str(root)})):
        service.ensure_started()


def test_the_service_refuses_a_checkpoint_without_row_images(tiers, tmp_path):
    """Row images are mandatory (D4): mirror roots without exl3_row_images refuse at startup, naming the converter."""
    service, streamers, caches = tiers
    with pytest.raises((RuntimeError, ValueError), match="build_row_images"):
        _start_service_on_mirrors_without_images(tiers, tmp_path)
    assert service.host is None, "a refused start left a host behind"


def test_rows_the_thread_loads_reach_the_eager_map_on_next_host_use(tiers):
    service, streamers, caches = tiers
    service.ensure_started()
    row = service.row_of(0)
    _demand(service, row, [5])
    caches[0].lookup(torch.tensor([5]))  # before_host_use refreshes the device-side copy
    assert caches[0].expert_to_slot[5].item() == service.host.mapping(row)[5] >= 0


@pytest.fixture
def reserved(monkeypatch):
    """The k each reserve_staging call receives."""
    from sglang.kernels.ops.moe.expert_stream_transport import ExpertStreamHost

    calls = []
    original = ExpertStreamHost.reserve_staging

    def recording(self, k=None):
        calls.append(k)
        return original(self, k) if k is not None else original(self)

    monkeypatch.setattr(ExpertStreamHost, "reserve_staging", recording)
    return calls


def test_a_planned_gather_width_sets_the_staging_slots_reserved_at_start(tiers, reserved):
    service, streamers, caches = tiers
    streamers[0].format.plan_graph_gather(streamers[0], 2)
    streamers[1].format.plan_graph_gather(streamers[1], 6)
    caches[1].ensure_rows(torch.tensor([4]))
    assert reserved == [6]
    assert service.lanes == 8 and service.host.wire.lanes == 8


def test_without_a_planned_gather_width_the_service_reserves_one_slot_per_post_lane(tiers, reserved):
    service, streamers, caches = tiers
    service._gather_planned = None
    caches[1].ensure_rows(torch.tensor([4]))
    assert reserved == [8]


@pytest.mark.parametrize("width, lanes", [(1, 8), (6, 8), (8, 8), (9, 16), (12, 16), (16, 16), (17, 24), (32, 32)])
def test_the_service_builds_for_the_widest_planned_gather(tiers, width, lanes):
    service, _, _ = tiers
    service.plan_gather_width(2)
    service.plan_gather_width(width)
    service.plan_gather_width(1)
    assert service.resolved_lanes() == lanes


def test_a_gather_wider_than_64_is_refused(tiers):
    service, _, _ = tiers
    with pytest.raises(ValueError, match="1..64"):
        service.plan_gather_width(65)
    assert service.resolved_lanes() == 8, "a refused width leaves the plan as it was"


@pytest.mark.parametrize("width, lanes", [(12, 16), (6, 8)])
def test_the_started_host_and_page_are_built_for_the_resolved_lanes(tiers, width, lanes):
    """The page, the lease block and the host's wire all follow the widest planned gather."""
    service, streamers, caches = tiers
    streamers[0].format.plan_graph_gather(streamers[0], width)
    service.ensure_started()
    wire = lease.wire_layout(lanes)
    assert service.lanes == lanes and service.host.wire == wire
    assert service.page.numel() == wire.page_bytes
    assert service.host.lease_block.numel() == lease.lease_block_bytes(LAYERS, wire=wire)


def test_the_eager_plan_pads_to_the_lane_width(tiers):
    """An eager post of 9-16 lanes at 16 must fit the planned tensor: it pads to max(capacity, lanes). Mutation:
    planned_padding returns the capacity."""
    service, _, _ = tiers
    service.plan_gather_width(12)
    assert service.planned_padding(capacity=5) == 16
    assert service.planned_padding(capacity=40) == 40


def test_staging_keeps_a_fill_slot_on_a_small_tier(tiers):
    """A width planned between 9 and 32 stages at most capacity - 1 slots, so a row always keeps a slot to fill: N
    staging slots never take a row's last one. Mutation: staging_for returns the planned width."""
    service, _, _ = tiers
    service.plan_gather_width(16)
    assert service.staging_for(capacity=10) == 9
    assert service.staging_for(capacity=40) == 16
    assert service.staging_for(capacity=2) == 1


def test_a_post_wider_than_the_staging_a_small_tier_keeps_traps_as_at_8_lanes(tiers, reserved):
    """16 lanes planned on a 4-slot row stage 3 slots (the host caps k at capacity - 1): the sim's post with 4 misses
    runs out of staging exactly as an 8-lane build's does."""
    service, streamers, caches = tiers
    streamers[0].format.plan_graph_gather(streamers[0], 16)
    caches[1].ensure_rows(torch.tensor([4]))
    assert reserved == [16] and service.lanes == 16
    row = service.row_of(0)
    with paused(service.host):
        staged = [s for s, (state, _, _) in enumerate(service.host.slot_info(row)) if state == 3]
    assert len(staged) == CAPACITY, "the row keeps a slot to fill"
    sim = _sim(service)
    with paused(service.host):
        sim.sync_bulk()
    with pytest.raises(ValueError, match="no staging slot"):
        sim.post(row, list(range(CAPACITY + 1)))


def test_a_gather_width_planned_after_the_service_started_is_refused(tiers):
    service, streamers, caches = tiers
    caches[1].ensure_rows(torch.tensor([4]))
    with pytest.raises(RuntimeError, match="planned after the service started"):
        service.plan_gather_width(6)


def test_nested_host_use_pauses_and_refreshes_only_at_the_outermost_level(tiers, monkeypatch):
    service, streamers, caches = tiers
    service.ensure_started()
    cache = caches[0]
    row = service.row_of(0)
    refreshes, pauses = [], []
    monkeypatch.setattr(cache, "_refresh_mapping", lambda: refreshes.append(service.host.version()))
    pause, resume = service.host.pause, service.host.resume
    monkeypatch.setattr(service.host, "pause", lambda timeout_s: (pauses.append("pause"), pause(timeout_s)))
    monkeypatch.setattr(service.host, "resume", lambda: (pauses.append("resume"), resume()))
    _demand(service, row, [1])
    with cache.host_use():
        with cache.host_use():  # nested: another version change must not refresh here
            service.host.assign(row, 3)
            with cache.host_use():
                pass
    assert len(refreshes) == 1 and pauses == ["pause", "resume"]
    with cache.host_use():  # the outer level sees the version the nested use left
        pass
    assert len(refreshes) == 2


def test_attach_registers_once_and_seeds_the_updaters_hot_set(tiers):
    service, streamers, caches = tiers
    checks = []
    updater = DirectUpdaterStandIn(LAYERS, CAPACITY, EXPERTS)
    updater.slot_to_expert[1, 0] = 3  # expert 3 is hot in layer 1, and in layer 1 only
    manager = SimpleNamespace(register_fail_stop_check=checks.append, gpu_residency=updater)
    for streamer in streamers.values():
        streamer.format.attach_hot_cache_manager(manager, streamer)
    assert len(checks) == 1
    for layer_id in (0, 1):
        # Capacity 3; 3 is loaded first, so plain LRU would evict it next.
        caches[layer_id].ensure_rows(torch.tensor([3]))
        caches[layer_id].ensure_rows(torch.tensor([0, 1]))
        caches[layer_id].ensure_rows(torch.tensor([2]))
    hot_row, cold_row = service.row_of(1), service.row_of(0)
    # The pushed hot map kept 3 in layer 1: the LRU-oldest non-hot row, 0, went instead.
    assert [_holds(service.host, hot_row, e) for e in (3, 0, 1, 2)] == [True, False, True, True]
    # Layer 0 got no push, so its LRU-oldest row, 3, went.
    assert [_holds(service.host, cold_row, e) for e in (3, 0, 1, 2)] == [False, True, True, True]


def test_gpu_hot_snapshot_handoff_keeps_seed_protection_then_uses_device_map(tiers):
    service, streamers, caches = tiers
    service.ensure_started()
    table = caches[0]._lru
    # The initial reassignment predates the updater: this path must use the
    # Python hot list until the GPU bank has been created.
    streamers[0].hot_cache = SimpleNamespace(slot_to_expert=[0, -1, -1])
    assert not service.gpu_hot_enabled
    table.before_host_use(caches[0])
    try:
        for expert in (0, 1, 2):
            service.host.assign(service.row_of(0), expert)
        assert service.host.victim_census(service.row_of(0)) == (0, 2)
    finally:
        table.after_host_use(caches[0])

    bank = torch.tensor([[4, -1, -1], [-1, -1, -1]], dtype=torch.int64)
    updater = SimpleNamespace(
        device=torch.device("cpu"), slot_to_expert=bank,
        layer_ids=[0, 1], caches=[SimpleNamespace(capacity=3), SimpleNamespace(capacity=3)],
    )
    service._enable_gpu_hot(updater)
    assert service.hot_experts(0) == [4]
    bank[0, 0] = 2  # the next eager handoff must use this, not stale Python [0]
    table.before_host_use(caches[0])
    try:
        assert service.hot_experts(0) == [2]
        assert service.host.victim_census(service.row_of(0)) == (0, 2)
        slot, evicted = service.host.assign(service.row_of(0), 3, protected_fallback=False)
        assert evicted == 0 and slot >= 0 and service.host.contains(service.row_of(0), 2)
    finally:
        table.after_host_use(caches[0])


def test_the_hot_seed_is_set_while_the_service_is_paused(tiers, monkeypatch):
    service, streamers, caches = tiers
    service.ensure_started()
    depths = []
    set_hot = service.host.set_hot
    monkeypatch.setattr(service.host, "set_hot", lambda row, experts: (depths.append(service._pause_depth), set_hot(row, experts))[1])
    bank = torch.tensor([[4, -1, -1], [-1, -1, -1]], dtype=torch.int64)
    updater = SimpleNamespace(
        device=torch.device("cpu"), slot_to_expert=bank,
        layer_ids=[0, 1], caches=[SimpleNamespace(capacity=3), SimpleNamespace(capacity=3)],
    )
    service._enable_gpu_hot(updater)
    assert len(depths) == 2 and all(depth > 0 for depth in depths)
    assert service._pause_depth == 0


def test_exl3_direct_startup_refuses_unsupported_modes_before_capture():
    from sglang.srt.layers.moe.expert_format import require_graph_gather_support
    from sglang.srt.layers.moe.expert_residency_gpu import GpuResidencyUpdater

    source = torch.zeros(8, dtype=torch.int64)
    count = torch.zeros(1, dtype=torch.int32)
    fmt = SimpleNamespace(
        key="exl3", engine_served=True, graph_source_kind="pinned_tier", supports_graph_gather=False
    )
    backend = object.__new__(row_backend.ExpertEngineRowBackend)
    streamer = SimpleNamespace(
        format=fmt, layer_id=0, pinned_host_cache=SimpleNamespace(capacity=16),
        has_spec_only_tensors=True, _graph_source_rows=source, _graph_miss_count=count,
        row_plan=SimpleNamespace(expert_ids=source, count=count), row_backend=backend,
    )
    # OFF/SCRATCH retain the original EXL3 GPU
    # update rejection. Only the DIRECT caller opts into pinned-tier support.
    for stage in (0, 1):
        with pytest.raises(ValueError, match="does not support graph gather"):
            require_graph_gather_support([streamer], engine_direct_ok=False)
    require_graph_gather_support([streamer], engine_direct_ok=True)
    updater = object.__new__(GpuResidencyUpdater)
    updater.insert_direct = True
    updater.streamers = [streamer]
    with envs.SGLANG_EXPERT_STREAM_SHADOW_PREFETCH.override(json.dumps({"pull_mode": "off"})):
        # Leases are unconditional (the RAM-miss service always runs in lease mode), so DIRECT needs no lease switch.
        updater.check_miss_plans()
        streamer.row_backend = SimpleNamespace(leased=False)
        with pytest.raises(ValueError, match="native EXL3 RAM-miss backend"):
            updater.check_miss_plans()
        streamer.row_backend = backend
        updater.check_miss_plans()
    # A pull mode needs a predictor (the config refuses one without), so the pull is configured with one.
    with envs.SGLANG_EXPERT_STREAM_SHADOW_PREFETCH.override(json.dumps({"pull_mode": "always", "predictor": "llapor"})):
        with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_SHADOW_PREFETCH pull_mode=off"):
            updater.check_miss_plans()


def test_a_later_promotion_chunk_never_evicts_an_expert_an_earlier_chunk_made_hot(tiers):
    """Minor 1: the hot cache reserves chunk 1's experts before _push_hot
    pushes them to C++. Chunk 2's admission (its own host use) must still protect them,
    exactly as ``is_pinned`` does when it sizes the chunk."""
    service, streamers, caches = tiers
    cache = caches[0]
    service.ensure_started()
    row = service.row_of(0)
    cache.ensure_rows(torch.tensor([0]))
    cache.ensure_rows(torch.tensor([1, 2]))  # full (capacity 3); 0 is the LRU-oldest row
    # Chunk 1 promoted 0 into VRAM: the hot cache holds it; no _push_hot has run yet.
    streamers[0].hot_cache = SimpleNamespace(slot_to_expert=[0, -1])
    assert cache.evictable_rows() == 2  # the tier's 4 slots, less its staging slot and 0, which is_pinned protects
    cache.ensure_rows(torch.tensor([4]))  # chunk 2's admission
    assert [_holds(service.host, row, e) for e in (0, 1, 2, 4)] == [True, False, True, True]


def test_expert_to_slot_is_rebuilt_only_when_the_slot_map_changes(tiers, monkeypatch):
    """Minor 7: promotions read ``_expert_to_slot`` once per promoted row."""
    service, streamers, caches = tiers
    cache = caches[0]
    cache.ensure_rows(torch.tensor([1, 2]))
    table = cache._lru
    builds = []
    mapping = service.host.mapping
    monkeypatch.setattr(service.host, "mapping", lambda row: (builds.append(row), mapping(row))[1])
    first = dict(cache._expert_to_slot)
    for _ in range(5):
        assert dict(cache._expert_to_slot) == first
    assert len(builds) == 1
    cache.ensure_rows(torch.tensor([4]))  # a version change: the next read rebuilds
    builds.clear()
    assert set(cache._expert_to_slot) == {1, 2, 4} and len(builds) == 1
    assert dict(table.expert_to_slot) == {e: s for e, s in enumerate(mapping(service.row_of(0))) if s >= 0}


def test_expert_to_slot_and_slot_to_expert_read_the_published_map_not_a_snapshot(tiers, monkeypatch):
    service, streamers, caches = tiers
    cache = caches[0]
    cache.ensure_rows(torch.tensor([1, 2]))
    table = cache._lru
    host = service.host
    snapshots = []
    for name in ("lru_order", "slot_to_expert", "slot_info", "victim_census"):
        monkeypatch.setattr(host, name, lambda *a, _n=name, **k: snapshots.append(_n))
    row = service.row_of(0)
    mapping = host.mapping(row)
    assert table.expert_to_slot == {e: s for e, s in enumerate(mapping) if s >= 0}
    inverse = table.slot_to_expert
    assert len(inverse) == table.capacity
    assert all(inverse[s] == e for e, s in enumerate(mapping) if s >= 0)
    assert sum(1 for e in inverse if e >= 0) == sum(1 for s in mapping if s >= 0)
    assert snapshots == []


def test_the_watchdog_wait_outlasts_the_wait_timeout_and_the_pause_bound(tiers, monkeypatch):
    """Minor 5: the watchdog's limit follows SGLANG_EXPERT_STREAM_RAM_MISS_TIMEOUT_MS, so a slow drive's
    demand fails stop through the device wait, not the watchdog's abort."""
    service, streamers, caches = tiers
    for timeout_ms in (50, 2000, 14_000, 40_000, 120_000):
        wait_s = module.watchdog_wait_s(timeout_ms)
        assert wait_s >= 30.0
        assert wait_s > 2 * timeout_ms / 1000 + 1.0  # the eager pause bound
    started = []
    start = module.ExpertStreamHost.start_thread
    monkeypatch.setattr(
        module.ExpertStreamHost, "start_thread", lambda self, **kw: (started.append(kw), start(self, **kw))[1]
    )
    with envs.SGLANG_EXPERT_STREAM_RAM_MISS_TIMEOUT_MS.override(40_000):
        _reconfigure(service).ensure_started()
    assert started == [{"fatal_wait_s": module.watchdog_wait_s(40_000), "spin_us": 5000}]
    assert started[0]["fatal_wait_s"] > 40.0 * 2 + 1.0


@pytest.mark.parametrize("spin_us", [-1, 0, 777])
def test_the_service_threads_idle_spin_follows_its_env(tiers, monkeypatch, spin_us):
    """SGLANG_EXPERT_STREAM_RAM_MISS_IDLE_SPIN_US reaches start_thread: -1 never sleeps, else the spin before the idle sleep."""
    service, streamers, caches = tiers
    started = []
    start = module.ExpertStreamHost.start_thread
    monkeypatch.setattr(
        module.ExpertStreamHost, "start_thread", lambda self, **kw: (started.append(kw), start(self, **kw))[1]
    )
    with envs.SGLANG_EXPERT_STREAM_RAM_MISS_IDLE_SPIN_US.override(spin_us):
        _reconfigure(service).ensure_started()
    assert [kw["spin_us"] for kw in started] == [spin_us]


def _attach_all(service, streamers, capacity=CAPACITY):
    manager = SimpleNamespace(
        register_fail_stop_check=lambda check: None, gpu_residency=DirectUpdaterStandIn(LAYERS, capacity, EXPERTS)
    )
    for streamer in streamers.values():
        streamer._graph_pinned_tier = True
        streamer.hot_cache = SimpleNamespace(device="cpu", capacity=capacity)
        streamer.graph_gather_rows = 6
        streamer.row_backend = SimpleNamespace(segments={0: None}, host_row_map=torch.full((EXPERTS,), -1, dtype=torch.int64))
        streamer.format.attach_hot_cache_manager(manager, streamer)


@pytest.fixture(autouse=True)
def _stub_piece_maps(monkeypatch):
    """_attach_all's copy tables are stubs, so their piece maps are too; _attach_with_copy_tables builds real ones."""
    real = module.stream_segment_map
    monkeypatch.setattr(
        module, "stream_segment_map", lambda segments, tables, row: None if segments is None else real(segments, tables, row)
    )


@pytest.mark.parametrize("traced", [False, True], ids=["trace_off", "trace_on"])
def test_graph_routes_are_logged_only_when_the_stage_trace_is_on(tiers, monkeypatch, tmp_path, traced):
    """Trace off: no route log exists, so no backend adds a copy to the captured graph, no per-batch
    check reads one back, and no eager forward reads the graph count (each would cost a sync or a
    kernel per layer in production). Trace on: one log shared by every layer, which the backend's post
    fills with the routes _apply_graph copied in and the plan's miss count."""
    from sglang.srt.layers.moe import exl3_stream_trace

    service, streamers, caches = tiers
    trace = exl3_stream_trace.Exl3StreamTrace(str(tmp_path / "trace.jsonl") if traced else "")
    monkeypatch.setattr(exl3_stream_trace, "get_exl3_stream_trace", lambda: trace)
    _attach_all(service, streamers, capacity=12)
    backends = [streamer.row_backend for streamer in streamers.values()]
    if not traced:
        assert service.route_log is None and trace.graph_seq_source is None
        assert all(backend.route_log is None for backend in backends)
        service.fail_stop_check()  # nothing to read back
        return
    log = service.route_log
    assert all(backend.route_log is log for backend in backends)
    assert log.layer_ids == sorted(streamers) and log.capacities == [12] * LAYERS
    assert trace.graph_seq_source == log.read_seq
    from sglang.srt.layers.moe import expert_row_plan

    monkeypatch.setattr(expert_row_plan, "copy_expert_row_segments_gpu", lambda *args: None)
    monkeypatch.setattr(row_backend, "copy_expert_row_segments_gpu", lambda *args: None)
    # The fixture's teardown shuts the service down, which reads the real device side's state: restore it first.
    real_sides = (service.device_side, [backend.device_side for backend in backends])
    service.device_side = SimpleNamespace(
        post=lambda *a, **kw: None, hit_wait=lambda *a: None, stream=lambda *a: None, copy_wait=lambda *a: None,
        host_rows_1=None, dst_slots_1=None, go_1=None, copy_engine_captured=False,
    )
    try:
        for backend in backends:
            backend.device_side = service.device_side
        for row, backend in enumerate(backends):  # one forward, as _apply_graph then the gather leave it
            backend.routes.copy_(torch.tensor([row, 3, 5, -1, -1, -1][: backend.routes.numel()]))
            backend.post(0, SimpleNamespace(expert_ids=torch.tensor([3]), slots=torch.zeros(1, dtype=torch.int32),
                                            count=torch.tensor([row + 1], dtype=torch.int32)))
    finally:
        service.device_side = real_sides[0]
        for backend, side in zip(backends, real_sides[1]):
            backend.device_side = side
    assert int(log.seq[0]) == 1
    log.poll(trace)
    trace.close()
    (forward,) = tier_sim_load_forwards(tmp_path / "trace.jsonl")["forwards"]
    assert (forward["kind"], forward["seq"]) == ("graph", 0)
    assert forward["routes"] == {layer: [row, 3, 5] for row, layer in enumerate(sorted(streamers))}
    assert forward["misses"] == {layer: row + 1 for row, layer in enumerate(sorted(streamers))}


def test_router_capture_is_refused_without_the_stage_trace(tiers, monkeypatch, tmp_path):
    """The router rings live in the route log, which exists only with the stage trace: a router path alone
    would capture nothing, so it is refused before the service builds anything."""
    from sglang.srt.layers.moe import exl3_stream_trace

    service, streamers, caches = tiers
    monkeypatch.setattr(exl3_stream_trace, "get_exl3_stream_trace", lambda: exl3_stream_trace.Exl3StreamTrace(""))
    with envs.SGLANG_EXPERT_STREAM_TRACE.override(json.dumps({"router_capture_path": str(tmp_path / "router")})):
        with pytest.raises(RuntimeError, match="SGLANG_EXPERT_STREAM_TRACE's router_capture_path needs its expert_path"):
            _reconfigure(service).ensure_started()
    assert service.host is None


@pytest.mark.parametrize("router", [False, True], ids=["router_off", "router_on"])
def test_router_capture_rides_the_route_log_only_when_its_path_is_set(tiers, monkeypatch, tmp_path, router):
    """Unset, the route log is exactly Track B's: 64 deep, no router rings. Set, the same log shared by every
    layer carries them, on a 32-deep ring so the router input costs ~13 MB of VRAM, not ~26."""
    from sglang.srt.layers.moe import exl3_stream_trace

    service, streamers, caches = tiers
    trace = exl3_stream_trace.Exl3StreamTrace(str(tmp_path / "trace.jsonl"))
    monkeypatch.setattr(exl3_stream_trace, "get_exl3_stream_trace", lambda: trace)
    prefix = str(tmp_path / "router")
    with envs.SGLANG_EXPERT_STREAM_TRACE.override(json.dumps({"router_capture_path": prefix if router else ""})):
        _reconfigure(service)
        _attach_all(service, streamers, capacity=12)
    log = service.route_log
    assert all(streamer.row_backend.route_log is log for streamer in streamers.values())
    if not router:
        assert log.router is None and log.depth == 64 and len(log._ring()) == 5  # the ring, and the updater's hot bank
        return
    assert log.router.prefix == prefix and log.depth == 32
    assert log.router_x is None  # sized by the first warmup forward's record_router


def _apply_graph_ops(monkeypatch, route_log):
    """Every aten op _apply_graph issues around a gather that itself issues none (its post is not under test)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from sglang.srt.layers.quantization.exl3 import fused_moe as exl3_fused_moe
    from sglang.srt.layers.quantization.exl3 import Exl3MoEMethod

    class Ops(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(str(func))
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(exl3_fused_moe, "exl3_fused_moe_for",
                        lambda layer, streamer: SimpleNamespace(
                            run=lambda x, w, remap, keep, limit, cpu=None: x.float()))
    backend = row_backend.ExpertEngineRowBackend(
        {0: None}, torch.full((EXPERTS,), -1, dtype=torch.int64), SimpleNamespace(wire=lease.wire_layout(8)), 0, 6, {0: None},
        route_log=route_log
    )
    remap = torch.zeros(6, dtype=torch.int32)
    streamer = SimpleNamespace(
        row_backend=backend, gather=lambda topk_ids: (remap, None), format=object.__new__(Exl3ExpertFormat)
    )
    x = torch.arange(16, dtype=torch.float32).to(torch.bfloat16).reshape(1, 16)
    weights = torch.full((1, 6), 0.25)
    with Ops() as mode:
        out = Exl3MoEMethod._apply_graph(SimpleNamespace(layer_id=0), streamer, x, weights,
                                         torch.arange(6).reshape(1, 6), 10.0)
    assert torch.equal(out, x)
    return mode.ops


def test_apply_graph_adds_nothing_unless_router_capture_is_on(monkeypatch, tmp_path):
    """Trace off (no route log) and trace on without router capture build the same captured chain; router
    capture adds exactly its three ring copies. A regression here puts kernels in the production graph."""
    from collections import Counter

    from sglang.srt.layers.moe.exl3_stream_trace import GraphRouteLog

    off = _apply_graph_ops(monkeypatch, None)
    routes_only = _apply_graph_ops(monkeypatch, GraphRouteLog(1, 8, "cpu"))
    assert routes_only == off
    log = GraphRouteLog(1, 8, "cpu", depth=32)
    log.enable_router(str(tmp_path / "router"))
    log.router_x = torch.zeros((32, 1, 1, 16), dtype=torch.bfloat16)  # as the warmup forward sizes them
    log.router_ids = torch.zeros((32, 1, 1, 6), dtype=torch.int64)
    log.router_w = torch.zeros((32, 1, 1, 6))
    captured = _apply_graph_ops(monkeypatch, log)
    added = Counter(captured) - Counter(off)
    assert added["aten.index_copy_.default"] == 3
    views = {"aten.select.int", "aten.slice.Tensor", "aten.view.default", "aten._unsafe_view.default",
             "aten.reshape.default", "aten.alias.default"}
    assert set(added) - {"aten.index_copy_.default"} <= views, added
    assert not Counter(off) - Counter(captured)
    assert log.router_x[0, 0, 0].tolist() == list(range(16)) and log.router_w[0, 0, 0].tolist() == [0.25] * 6
    assert log.router_ids[0, 0, 0].tolist() == list(range(6))


def tier_sim_load_forwards(path):
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "scripts", "dsv41"))
    import tier_sim

    return tier_sim.load_forwards(str(path))


@pytest.mark.parametrize("pdl", [False, True], ids=["pdl_off", "pdl_on"])
def test_the_lease_pdl_flag_reaches_the_device_side_and_is_read_once(tiers, monkeypatch, pdl):
    """The GPU's PDL support (sm_90+) -> the service -> ExpertStreamDevice(lease_pdl=...), which passes it to the six
    chain launchers (test_exl3_ram_miss_device_args.py)."""
    service, streamers, caches = tiers
    monkeypatch.setattr(module, "is_arch_support_pdl", lambda: pdl)
    _reconfigure(service)
    _attach_all(service, streamers)
    assert service.lease_pdl is pdl and service.device_side.lease_pdl is pdl
    monkeypatch.setattr(module, "is_arch_support_pdl", lambda: not pdl)
    service.ensure_started()  # read once at start: a later answer is not seen
    assert service.device_side.lease_pdl is pdl


def test_the_device_side_carries_the_hosts_lease_block_and_piece_table(tiers):
    """The device reads the block the host writes, not a second one, and cuts rows by the host's own piece table."""
    service, streamers, caches = tiers
    _attach_all(service, streamers)
    device = service.device_side
    assert device.lease_block is service.host.lease_block
    assert torch.equal(device.piece_runs, service.host.piece_runs())


def _attach_with_copy_tables(service, streamers, *, drop_name=None):
    """``_attach_all`` with a copy table per layer whose sources are that row's slabs, as a real graph gather's
    are: the stream kernel's segment map is built from them. ``drop_name`` leaves one streamed name out."""
    from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES

    service.ensure_started()
    tables = service.host.tables
    manager = SimpleNamespace(
        register_fail_stop_check=lambda check: None, gpu_residency=DirectUpdaterStandIn(LAYERS, CAPACITY, EXPERTS)
    )
    for layer_id, streamer in streamers.items():
        row = service.row_of(layer_id)
        entries = [
            [int(tables.slabs[row, n]), 4096 * (n + 1), int(tables.row_bytes[row, n])]
            for n in range(len(EXL3_STREAMED_NAMES))
            if n != drop_name
        ]
        streamer._graph_pinned_tier = True
        streamer.hot_cache = SimpleNamespace(device="cpu", capacity=CAPACITY)
        streamer.graph_gather_rows = 6
        streamer.row_backend = SimpleNamespace(
            segments={0: SimpleNamespace(table=torch.tensor(entries, dtype=torch.int64))},
            host_row_map=torch.full((EXPERTS,), -1, dtype=torch.int64),
        )
        streamer.format.attach_hot_cache_manager(manager, streamer)
    return tables


def test_every_backend_streams_with_a_segment_map_per_copy_table(tiers):
    """The device side carries the host's piece table, and every layer's backend streams, with a segment map per copy
    table naming each row segment's entry. (The chain's kernels and
    graph shape are the GPU tests' business: test/manual/dsv41/test_exl3_lease_kernels_cuda.py.)"""
    service, streamers, caches = tiers
    tables = _attach_with_copy_tables(service, streamers)
    dev = service.device_side
    assert torch.equal(dev.piece_runs, service.host.piece_runs())
    assert tuple(dev.piece_runs.shape) == (LAYERS, EXPERTS, 8, int(tables.segments.shape[1]), 2)
    assert dev.piece_runs.abs().sum() > 0, "the piece table must cut the rows, not be all empty"
    names = [int(n) for n in tables.segments[0, :, 0].tolist()]
    for streamer in streamers.values():
        backend = streamer.row_backend
        assert backend.stream_maps[0].tolist() == names + [0] * 6, "every entry is a named slab: none copied whole"


def test_a_copy_table_missing_a_streamed_name_is_refused(tiers):
    service, streamers, caches = tiers
    with pytest.raises(ValueError, match="no entry for streamed names"):
        _attach_with_copy_tables(service, streamers, drop_name=2)


def test_a_row_the_reader_cannot_cut_into_pieces_refuses_the_piece_table(tiers):
    """A refused row's runs are empty, so S would admit a READY hit of it, copy nothing and commit: the host must
    refuse the table rather than hand the device one with a hole."""
    service, streamers, caches = tiers
    service.ensure_started()
    host = service.host
    real = host._module

    class OneRowRefused:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def expert_stream_piece_runs(*args):
            real.expert_stream_piece_runs(*args)
            return 1

    host._module = OneRowRefused()
    try:
        with pytest.raises(RuntimeError, match="cannot cut 1"):
            host.piece_runs()
    finally:
        host._module = real
    assert host.piece_runs().abs().sum() > 0, "the real tables cut every row"


def test_ensure_started_refuses_a_host_module_whose_layout_disagrees_with_exl3_streamed_names(tiers, monkeypatch):
    """Review Focus 4 (final-review.md Minor 8) was tested only statically: nothing exercised the refusal at
    expert_engine/service.py with a reordered host layout. A host module built against a different name order
    than the Python EXL3_STREAMED_NAMES would stream bytes into the wrong tensor; ensure_started must refuse it
    rather than start."""
    from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES

    service, streamers, caches = tiers
    reordered = tuple(reversed(EXL3_STREAMED_NAMES))
    assert reordered != EXL3_STREAMED_NAMES, "the fixture's names must actually differ once reversed"
    monkeypatch.setattr(module, "host_layout", lambda **kwargs: (reordered, 0))
    with pytest.raises(RuntimeError, match="the host module's layout"):
        service.ensure_started()


def test_the_layout_is_read_from_the_module_the_launch_builds(tiers, monkeypatch):
    """A 16-lane launch reads the 16-lane host module's names; the 8-lane default would JIT-build a second host."""
    from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES

    service, streamers, caches = tiers
    asked = []
    monkeypatch.setattr(module, "host_layout", lambda **kwargs: asked.append(kwargs) or (EXL3_STREAMED_NAMES, 0))
    service.plan_gather_width(12)
    service.ensure_started()
    assert asked == [{"layout": ("exl3", "sqrt_softplus"), "lanes": 16}]


def test_the_wire_and_lanes_are_unreadable_before_the_service_starts(tiers):
    """An unstarted service has no lane count; reading one would silently report 8."""
    service, _, _ = tiers
    with pytest.raises(RuntimeError, match="before the service started"):
        service.wire
    with pytest.raises(RuntimeError, match="before the service started"):
        service.lanes


def test_shutdown_stops_the_thread_before_releasing_the_tiers_slabs(tiers, monkeypatch):
    service, streamers, caches = tiers
    service.ensure_started()
    order = []
    stop = service.host.stop
    monkeypatch.setattr(service.host, "stop", lambda: (order.append("stop"), stop()))
    for layer_id, cache in caches.items():
        close = cache.close
        monkeypatch.setattr(cache, "close", lambda close=close, layer_id=layer_id: (order.append(layer_id), close()))
    service.shutdown()
    assert order == ["stop", 0, 1]
    service.shutdown()  # idempotent: the fixture calls it again
    assert order == ["stop", 0, 1]
    # A started service refuses every later use with a clear error, not the C++
    # "unknown handle" of a closed host; the per-batch check has nothing left to check.
    with pytest.raises(RuntimeError, match="option C service was shut down"):
        caches[0].lookup(torch.tensor([1]))
    with pytest.raises(RuntimeError, match="option C service was shut down"):
        service.before_host_use()
    service.fail_stop_check()


def test_shutdown_freezes_native_reader_before_final_trace(monkeypatch):
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    order = []

    class Host:
        rows = 1

        def close_admission(self):
            order.append("close_admission")

        def pause(self, timeout_s):
            order.append("pause")
            self.rows = 2  # an in-flight demand completes before pause returns

        def layer_rows(self):
            return [self.rows]

        def stop(self):
            order.append("stop")

    host = Host()
    service.host = host
    service._stages_traced = True
    monkeypatch.setattr(service, "_establish_gpu_completion", lambda: order.append("gpu_barrier") or None)
    monkeypatch.setattr(
        service, "_trace_step", lambda *, final=False: order.append(("trace", host.layer_rows(), final))
    )
    service.shutdown()
    assert order == ["gpu_barrier", "close_admission", "pause", ("trace", [2], True), "stop"]


def test_shutdown_quarantines_after_native_stop_failure(monkeypatch):
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    service._stages_traced = True
    order = []

    class Host:
        def close_admission(self):
            order.append("close_admission")

        def pause(self, timeout_s):
            order.append("pause")

        def stop(self):
            order.append("stop")
            raise RuntimeError("join failed")

    service.host = Host()
    monkeypatch.setattr(service, "_establish_gpu_completion", lambda: None)
    monkeypatch.setattr(service, "_trace_step", lambda *, final=False: order.append("trace"))
    monkeypatch.setattr(service, "_quarantine", lambda reason: order.append(("quarantine", reason)))
    service.shutdown()
    assert order[:3] == ["close_admission", "pause", "trace"]
    assert order[3] == "stop"
    assert order[4][0] == "quarantine"
    assert "join failed" in order[4][1]


def test_the_quarantine_keeps_every_device_buffer_a_kernel_may_still_touch(monkeypatch):
    """A real ExpertStreamDevice's buffers, slot-map bank included, all reach quarantine_host_slabs. Mutation: the list
    names a buffer the device no longer has (AttributeError, so the shutdown frees nothing and reports nothing), or
    leaves out the map bank."""
    from sglang.kernels.ops.moe.expert_stream_transport import STAGE_PIECES, ExpertStreamDevice

    side = ExpertStreamDevice(
        torch.zeros(lease.wire_layout(8).page_bytes, dtype=torch.uint8),
        lease.new_lease_block(1, pin=False, wire=lease.wire_layout(8)), device="cpu", layers=1,
        experts=4, piece_runs=torch.zeros((1, 4, STAGE_PIECES, 1, 2), dtype=torch.int32), row_capacities=[5],
        timeout_ms=10,
    )
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    service.device_side = side
    kept = []
    monkeypatch.setattr(module, "quarantine_host_slabs", lambda owned: kept.extend(owned))
    service._quarantine("test")
    ids = {id(t) for t in kept}
    for tensor in (side.state, side.lane_kind, side.lane_slot, side.ce_mask, *side.map_bank.values()):
        assert id(tensor) in ids
    assert service._quarantined


def test_graph_steps_are_traced_and_read_back_by_tier_sim(tmp_path):
    import os
    import sys

    from sglang.srt.layers.moe.exl3_stream_trace import Exl3StreamTrace

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "scripts", "dsv41"))
    import tier_sim

    path = tmp_path / "trace.jsonl"
    trace = Exl3StreamTrace(str(path))
    assert trace.enabled and not Exl3StreamTrace().enabled
    trace.record_graph_step(layer_rows_delta=[1, 0, 2], routed_rows=18, routed_misses=5)
    trace.record_graph_step(
        layer_rows_delta=[0, 1, 0], routed_rows=18, routed_misses=3, thread={"rows_read": 4, "advisory_rows": 1}
    )
    # Under overlap scheduling a per-batch read can lag a step: one line then holds two.
    trace.record_graph_step(layer_rows_delta=[1, 1, 0], routed_rows=36, routed_misses=4, steps=2)
    trace.close()
    assert trace.decode_tokens == 4 and trace.decode_vram_misses == 12 and trace.decode_ram_misses == 6
    # The thread's cumulative counters ride on the line: an Engine's scheduler is
    # SIGKILLed at shutdown, so the atexit counters line is never written there.
    lines = tier_sim.load_trace(str(path))
    assert "thread" not in lines[0] and lines[1]["thread"] == {"rows_read": 4, "advisory_rows": 1}
    assert [line["steps"] for line in lines] == [1, 1, 2]
    live = tier_sim.live_summary(lines, warmup=0)
    assert live["decode_tokens"] == 4 and live["G"] == 3.0 and live["f"] == 0.5
    # Warmup counts steps too: only the two-step line is past a 2-token warmup.
    late = tier_sim.live_summary([{"forward": 0, "layer": 0, "tokens": 256, "vram_miss": 0, "ram_miss": 0}] + lines, warmup=2)
    assert late["decode_tokens"] == 4 and late["f_after_warmup"] == 2 / 4


def test_the_trace_step_reads_the_manager_registers_before_they_are_lost(monkeypatch):
    # The forward observer (_accumulate_registers) zeroes the streamers' graph counters
    # before the scheduler's per-batch check runs; the step must still be recorded.
    from sglang.srt.layers.moe import exl3_stream_trace
    from sglang.srt.layers.moe.expert_hot_cache import ExpertHotCacheManager

    manager = ExpertHotCacheManager.__new__(ExpertHotCacheManager)
    manager._layer_ids = [0, 1]
    manager._graph_counters = torch.zeros((2, 2), dtype=torch.int64)
    manager._graph_unique_counters = torch.zeros((2, 2), dtype=torch.int64)
    manager._registers = {}
    manager._layer_index = {}
    manager._gathered_zero_masks = {}
    manager._collect_route_history = False
    manager._collect_affinity = False
    lines = []
    trace = SimpleNamespace(enabled=True, record_graph_step=lambda **kw: lines.append(kw))
    monkeypatch.setattr(exl3_stream_trace, "get_exl3_stream_trace", lambda: trace)
    demand_rows = [[0, 0]]
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    service._manager = manager
    service.routed_rows_per_step = 12  # 6 routed rows in each of the two layers
    counters = {"rows_read": 0}
    service.host = SimpleNamespace(
        layer_rows=lambda: demand_rows[0], counters=lambda: dict(counters)
    )

    manager._accumulate_registers("decode", torch.zeros((2, 4)), [False, False])
    service.fail_stop_check()  # baseline: no line yet
    manager._graph_counters.copy_(torch.tensor([[6, 2], [6, 1]]))  # one replay's gathers
    manager._accumulate_registers("decode", torch.zeros((2, 4)), [False, False])  # the observer
    assert int(manager._graph_counters.sum()) == 0
    demand_rows[0] = [1, 1]
    counters["rows_read"] = 3  # demand plus advisory rows, cumulative
    service.fail_stop_check()
    assert lines == [dict(layer_rows_delta=[1, 1], routed_rows=12, routed_misses=3, thread={"rows_read": 3}, steps=1)]

    # discard_graph_capture_routes zeroes the registers: no line, a new baseline.
    for register in manager._registers["decode"].values():
        register.zero_()
    service.fail_stop_check()
    assert len(lines) == 1
    manager._graph_counters.copy_(torch.tensor([[6, 1], [6, 0]]))
    manager._accumulate_registers("decode", torch.zeros((2, 4)), [False, False])
    demand_rows[0] = [2, 1]
    service.fail_stop_check()
    assert lines[1:] == [dict(layer_rows_delta=[1, 0], routed_rows=12, routed_misses=1, thread={"rows_read": 3}, steps=1)]

    # Two replays before one check (the read lagged a step): one line, two steps.
    for _ in range(2):
        manager._graph_counters.copy_(torch.tensor([[6, 1], [6, 1]]))
        manager._accumulate_registers("decode", torch.zeros((2, 4)), [False, False])
    service.fail_stop_check()
    assert lines[2:] == [dict(layer_rows_delta=[0, 0], routed_rows=24, routed_misses=4, thread={"rows_read": 3}, steps=2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA snapshot needs a GPU")
def test_graph_trace_defers_cuda_readback_until_a_later_check(monkeypatch):
    from sglang.srt.layers.moe import exl3_stream_trace

    lines = []
    monkeypatch.setattr(
        exl3_stream_trace,
        "get_exl3_stream_trace",
        lambda: SimpleNamespace(enabled=True, record_graph_step=lambda **kw: lines.append(kw)),
    )
    graph_rows = torch.zeros((2, 2), dtype=torch.int64, device="cuda")
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    service._manager = SimpleNamespace(_registers={"decode": {"graph_rows": graph_rows}})
    service.routed_rows_per_step = 12
    demand_rows = [[0, 0]]
    service.host = SimpleNamespace(
        layer_rows=lambda: demand_rows[0], counters=lambda: {"rows_read": 3}
    )

    service.fail_stop_check()  # enqueue baseline; no device readback on this call
    torch.cuda.synchronize()
    graph_rows.copy_(torch.tensor([[6, 2], [6, 1]], device="cuda"))
    demand_rows[0] = [1, 1]
    service.fail_stop_check()  # consume baseline, enqueue a fresh snapshot
    assert lines == []
    torch.cuda.synchronize()
    service.fail_stop_check()
    assert lines == [
        dict(layer_rows_delta=[1, 1], routed_rows=12, routed_misses=3, thread={"rows_read": 3}, steps=1)
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA snapshot needs a GPU")
def test_graph_trace_coalesces_busy_slot_and_flushes_final_sample(monkeypatch):
    from sglang.srt.layers.moe import exl3_stream_trace

    lines = []
    monkeypatch.setattr(
        exl3_stream_trace,
        "get_exl3_stream_trace",
        lambda: SimpleNamespace(enabled=True, record_graph_step=lambda **kw: lines.append(kw)),
    )
    real_event = torch.cuda.Event

    class DelayedEvent:
        def __init__(self, **kwargs):
            self.event = real_event(**kwargs)
            self.allow_query = False

        def record(self, stream):
            self.event.record(stream)

        def query(self):
            return self.allow_query and self.event.query()

        def synchronize(self):
            self.event.synchronize()

    delayed = DelayedEvent(enable_timing=False)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: delayed)
    graph_rows = torch.zeros((2, 2), dtype=torch.int64, device="cuda")
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    service._manager = SimpleNamespace(_registers={"decode": {"graph_rows": graph_rows}})
    service.routed_rows_per_step = 12
    demand_rows = [[0, 0]]
    service.host = SimpleNamespace(layer_rows=lambda: demand_rows[0], counters=lambda: {"rows_read": 7})

    service._trace_step()  # baseline snapshot is in flight
    for step in (1, 2):
        graph_rows.copy_(torch.tensor([[6 * step, 2 * step], [6 * step, step]], device="cuda"))
        demand_rows[0] = [step, step]
        service._trace_step()
    assert lines == []

    delayed.allow_query = True
    torch.cuda.synchronize()
    service._trace_step()  # consume old baseline; queue current cumulative totals
    torch.cuda.synchronize()
    service._trace_step()
    assert lines == [
        dict(layer_rows_delta=[2, 2], routed_rows=24, routed_misses=6, thread={"rows_read": 7}, steps=2)
    ]

    graph_rows.copy_(torch.tensor([[18, 6], [18, 3]], device="cuda"))
    demand_rows[0] = [3, 3]
    torch.cuda.synchronize()  # orderly shutdown establishes GPU completion first
    service._trace_step(final=True)
    assert lines[-1] == dict(
        layer_rows_delta=[1, 1], routed_rows=12, routed_misses=3, thread={"rows_read": 7}, steps=1
    )


def test_apply_graph_pads_the_routes_past_the_routed_ids_with_minus_one():
    from sglang.srt.layers.quantization.exl3 import Exl3MoEMethod

    class Gathered(Exception):
        pass

    def gather(topk_ids):
        raise Gathered  # stop before the fused MoE: only the routes copy is under test

    backend = SimpleNamespace(routes=torch.full((6,), 7, dtype=torch.int64), keep=torch.ones(1), leased=False)
    streamer = SimpleNamespace(row_backend=backend, gather=gather)
    ids = torch.tensor([[5, 2, 9, 0]], dtype=torch.int32)
    with pytest.raises(Gathered):
        Exl3MoEMethod._apply_graph(SimpleNamespace(layer_id=0), streamer, torch.zeros((1, 8)), torch.ones((1, 4)), ids, 10.0)
    assert backend.routes.tolist() == [5, 2, 9, 0, -1, -1]


@pytest.mark.parametrize("lanes, plan_ids", [(8, [4, 2, 5, 0, 0, 0]), (16, [4, 2, 5, 0, 1, 3, 4, 2, 5, 0, 1, 3])])
def test_the_row_backend_hands_the_kernels_at_least_the_wires_planned_lanes(monkeypatch, lanes, plan_ids):
    """The post kernel reads planned for min(count, lanes) lanes and count lives on the device, so a plan narrower
    than the build's lanes (top-6 on an 8-lane build, 12 rows on a 16-lane one) is padded with -1, also on a row whose
    tier holds fewer slots than lanes (an eager post of 9-16 lanes at 16 must not read past the tensor)."""
    calls = []
    device_side = SimpleNamespace(
        post=lambda row, planned, *a, **kw: calls.append(("post", planned.clone())),
        stream=lambda row, planned, *a: calls.append(("stream", planned.clone())),
        copy_wait=lambda count, dst_slots, sm: calls.append(("copy_wait", None)),
        host_rows_1=None, dst_slots_1=None, go_1=None, copy_engine_captured=False, wire=lease.wire_layout(lanes),
    )
    monkeypatch.setattr(row_backend, "copy_expert_row_segments_gpu", lambda *a: calls.append(("c1", None)))
    backend = row_backend.ExpertEngineRowBackend(
        {0: None}, torch.full((EXPERTS,), -1, dtype=torch.int64), device_side, 0, 6, {0: None}
    )
    assert backend.planned.numel() >= lanes
    n = len(plan_ids)
    plan = SimpleNamespace(
        expert_ids=torch.tensor(plan_ids), count=torch.tensor([3], dtype=torch.int32),
        slots=torch.arange(n, dtype=torch.int32),
    )
    backend.post(0, plan)
    assert [name for name, _ in calls] == ["post", "c1", "stream", "copy_wait"]
    for name, planned in calls:
        if planned is not None:
            assert planned.numel() >= lanes, name
            assert planned.tolist() == plan_ids + [-1] * (planned.numel() - n), name
    assert backend.delivered_count is plan.count


def test_a_test_fault_spec_parses():
    assert module.parse_fault("") is None
    assert module.parse_fault("40:20") == (40, 20.0)


def test_apply_graph_refuses_the_p3_only_backend(tiers):
    from sglang.srt.layers.moe.expert_row_plan import PinnedTierRowBackend
    from sglang.srt.layers.quantization.exl3 import Exl3MoEMethod

    service, streamers, caches = tiers
    streamer = streamers[0]
    streamer.row_backend = PinnedTierRowBackend({0: None}, torch.full((6,), -1, dtype=torch.int64), 6)
    with pytest.raises(RuntimeError, match="option C"):
        Exl3MoEMethod._apply_graph(streamer.layer, streamer, torch.zeros((1, 8)), torch.ones((1, 6)), torch.zeros((1, 6), dtype=torch.long), 10.0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))


def test_stage_records_are_drained_into_the_trace_only_when_traced(monkeypatch):
    from sglang.srt.layers.moe import exl3_stream_trace

    sent = []
    trace = SimpleNamespace(enabled=True, record_ram_miss_requests=lambda records, layer_ids: sent.append((records, layer_ids)))
    monkeypatch.setattr(exl3_stream_trace, "get_exl3_stream_trace", lambda: trace)
    drained = []
    service = module.ExpertEngineService(**dsv41_exl3_pairing())
    service._rows = {7: 0, 3: 1}  # layer id -> row
    service.host = SimpleNamespace(
        drain_trace=lambda: drained.append(1) or [{"row": 1}], trace_dropped=lambda: 0
    )
    service._trace_stages()  # not enabled on the host: it must not even drain
    assert drained == [] and sent == []
    service._stages_traced = True
    service._trace_stages()
    assert sent == [([{"row": 1}], [7, 3])]


def _copy_engine_service(monkeypatch, pairing=None):
    """A service with only what the copy engine's arming and guards read (LEASE_PROTOCOL.md, "Copy engine"); the
    DSV4.1 EXL3 pairing unless ``pairing`` names another."""
    service = module.ExpertEngineService(**(pairing or dsv41_exl3_pairing()))
    service.copy_engine = True
    # No split model (an empty word tensor): the pause calibrates the table alone.
    service.device_side = SimpleNamespace(copy_engine_captured=True, split_model=torch.empty(0))
    armed = []
    service.host = SimpleNamespace(arm_copy_engine=lambda: armed.append(True))
    syncs = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: syncs.append(True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return service, armed, syncs


def _batch(decode: bool):
    return SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: decode, is_target_verify=lambda: False))


def test_the_copy_engine_arms_only_after_enough_decode_forwards_not_batches(monkeypatch):
    """Counting batches armed it inside the server's warm-up request, whose first decode steps then deadlocked;
    eager forwards must not count, and nothing counts before a copy-engine graph was captured."""
    service, armed, syncs = _copy_engine_service(monkeypatch)
    service.device_side.copy_engine_captured = False
    service._copy_engine_barrier(0, _batch(decode=True))
    assert service._copy_decodes == 0
    service.device_side.copy_engine_captured = True
    for _ in range(3 * module.COPY_ENGINE_ARM_DECODES):
        service._copy_engine_barrier(0, _batch(decode=False))
        service._arm_copy_engine()
    assert not armed and not syncs, "eager forwards armed the copy engine, or drained the device before arming"
    for _ in range(module.COPY_ENGINE_ARM_DECODES - 1):
        service._copy_engine_barrier(0, _batch(decode=True))
        service._arm_copy_engine()
    assert not armed
    service._copy_engine_barrier(0, _batch(decode=True))
    service._arm_copy_engine()
    service._arm_copy_engine()
    assert armed == [True] and service._copy_armed
    service._copy_engine_barrier(0, _batch(decode=True))
    assert not syncs, "a decode forward drained the device"
    service._copy_engine_barrier(0, _batch(decode=False))
    assert syncs == [True], "an eager forward did not drain the device once armed"


def test_the_arming_threshold_is_the_formats_and_dsv41_keeps_16(monkeypatch):
    """MiMo INT3 arms after the 3 decode forwards of the server's 8-token warm-up: its arm runs under
    CUDA_MODULE_LOADING=EAGER with the module-load guard, which cover the late kernel loads the 16 waits out. DSV4.1's
    EXL3 must keep 16."""
    service, armed, _ = _copy_engine_service(monkeypatch)
    assert service.copy_engine_arm_decodes == 16
    int3, armed, _ = _copy_engine_service(
        monkeypatch, pairing=dict(expert_format=get_format("gptq_int3"), profile=get_profile_by_name("mimo_v26"))
    )
    assert int3.copy_engine_arm_decodes == 3
    for _ in range(2):
        int3._copy_engine_barrier(0, _batch(decode=True))
        int3._arm_copy_engine()
    assert not armed
    int3._copy_engine_barrier(0, _batch(decode=True))
    int3._arm_copy_engine()
    assert armed == [True]



def _verify_batch():
    return SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True))


def test_a_graphed_verify_counts_toward_arming_and_its_eager_re_run_drains(monkeypatch):
    """A DSpark server's target forwards are all verifies: a graphed one counts like a decode, and the eager re-run
    of an overflowed one (the manager's graph gather suspended) drains the device once armed."""
    service, armed, syncs = _copy_engine_service(monkeypatch)
    service.device_side.copy_engine_captured = True
    service._manager = SimpleNamespace(graph_gather_suspended=False)
    for _ in range(module.COPY_ENGINE_ARM_DECODES):
        service._copy_engine_barrier(0, _verify_batch())
    service._arm_copy_engine()
    assert armed == [True] and not syncs
    service._copy_engine_barrier(0, _verify_batch())
    assert not syncs, "a graphed verify drained the device"
    service._manager = SimpleNamespace(graph_gather_suspended=True)
    service._copy_engine_barrier(0, _verify_batch())
    assert syncs == [True], "an eager re-run did not drain the device once armed"


@pytest.mark.parametrize("raises", [False, True])
def test_the_split_is_calibrated_once_paused_and_before_the_copy_engine_arms(monkeypatch, raises):
    """Calibration needs the tier (paused) and an unarmed copy engine: once armed, the device types CPU and copy lanes
    that would compete with its measurements. The pause is released even if calibration raises.

    The device drains before the pause: under the overlap scheduler the arm check runs while the next decode is still
    replaying on the forward stream, which the pause's current-stream sync does not cover. Parking the RAM thread under
    it left a miss lane unserved until its 2 s device deadline trapped (Xid 43)."""
    service, armed, _ = _copy_engine_service(monkeypatch)
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: events.append("device-sync"))

    def calibrate(device):
        events.append(("calibrate", device))
        if raises:
            raise ValueError("unexpected")

    service.cpu_experts = SimpleNamespace(calibrate=calibrate)
    service.host = SimpleNamespace(arm_copy_engine=lambda: events.append("arm"))
    monkeypatch.setattr(service, "before_host_use", lambda: events.append("pause"))
    monkeypatch.setattr(service, "after_host_use", lambda: events.append("resume"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    service._copy_decodes = module.COPY_ENGINE_ARM_DECODES
    if raises:
        with pytest.raises(ValueError):
            service._arm_copy_engine()
        assert events == ["device-sync", "pause", ("calibrate", 3), "resume"]
        return
    service._arm_copy_engine()
    service._arm_copy_engine()
    assert events == ["device-sync", "pause", ("calibrate", 3), "resume", "arm"]


def test_the_per_batch_fail_stop_check_no_longer_arms_the_copy_engine(monkeypatch):
    """Arming calibrates the CPU split and split model; from the per-batch hook it ran inside the startup warm-up
    (22:20:22, mid dsv41_prefill_shapes), with other traffic skewing the measured costs."""
    service, armed, syncs = _copy_engine_service(monkeypatch)
    service._copy_decodes = 10 * module.COPY_ENGINE_ARM_DECODES
    monkeypatch.setattr(service, "_trace_step", lambda: None)
    monkeypatch.setattr(service, "_trace_stages", lambda: None)
    service.fail_stop_check()
    assert not armed and not syncs and service.copy_engine_arm_pending


def _quiet_host(busy_polls: dict):
    """A host whose probes each report busy for the given number of polls, then idle."""
    left = dict(busy_polls)

    def busy(name):
        left[name] = left.get(name, 0) - 1
        return left[name] >= 0

    return SimpleNamespace(
        arm_copy_engine=lambda: None,
        busy_episode=lambda: 7 if busy("ram_miss_thread") else 0,
        copy_engine_idle=lambda timeout_s: not busy("copy_engine_jobs"),
        drive_load=lambda: {
            "roots": [{"demand_inflight_bytes": 0, "spec_inflight_bytes": 4096 if busy("tier_drive_reads") else 0}]
        },
    )


def test_the_quiet_probes_read_the_ram_thread_copy_engine_tier_reads_and_the_drives(monkeypatch, tmp_path):
    service, _, _ = _copy_engine_service(monkeypatch)
    service.host = _quiet_host({"ram_miss_thread": 1, "copy_engine_jobs": 1, "tier_drive_reads": 1})
    monkeypatch.setattr(module, "block_device_inflight_paths", lambda dirs: {"nvme9n1": "/x"} if list(dirs) else {})
    monkeypatch.setattr(module, "inflight_busy", lambda path: path == "/x")
    with envs.SGLANG_EXPERT_STREAM_MIRROR.override(json.dumps({"dirs": str(tmp_path)})), \
            envs.SGLANG_DSV41_ENGRAM_TABLE_DIR.override(""):
        probes = _reconfigure(service).quiet_probes()
    assert list(probes) == ["ram_miss_thread", "copy_engine_jobs", "tier_drive_reads", "nvme9n1_inflight"]
    assert [probe() for probe in probes.values()] == [True, True, True, True]
    assert [probe() for probe in probes.values()] == [False, False, False, True]


def test_arming_when_quiet_drains_waits_for_quiet_logs_then_calibrates_and_arms(monkeypatch, caplog):
    service, armed, syncs = _copy_engine_service(monkeypatch)
    events = []
    host = _quiet_host({"ram_miss_thread": 3})
    host.arm_copy_engine = lambda: events.append("arm")
    service.host = host
    service._copy_decodes = module.COPY_ENGINE_ARM_DECODES + 2
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("device-sync"))
    monkeypatch.setattr(service, "quiet_probes", lambda: {
        "ram_miss_thread": lambda: events.append("probe") or host.busy_episode() != 0
    })
    with caplog.at_level("INFO", logger=module.__name__):
        report = service.arm_copy_engine_when_quiet(
            deadline=time.monotonic() + 30.0, busy_s={"scheduler_requests": 0.5}, warmup_ended_s_ago=1.25
        )
    assert events == ["device-sync", "probe", "probe", "probe", "probe", "arm"]
    assert report.quiet and report.busy_s["scheduler_requests"] == 0.5 and "ram_miss_thread" in report.busy_s
    assert service._copy_armed and not service.copy_engine_arm_pending
    line = next(r.getMessage() for r in caplog.records if "calibration starts" in r.getMessage())
    assert line.startswith(
        f"exl3 RAM miss copy engine calibration starts 1.25 s after warm-up ended, "
        f"{module.COPY_ENGINE_ARM_DECODES + 2} decode forwards since capture, device drained; quiet after "
    )
    assert "scheduler_requests 0.50 s" in line and "checks: ram_miss_thread" in line


def test_arming_when_quiet_times_out_and_calibrates_anyway(monkeypatch, caplog):
    service, armed, _ = _copy_engine_service(monkeypatch)
    service._copy_decodes = module.COPY_ENGINE_ARM_DECODES
    monkeypatch.setattr(service, "quiet_probes", lambda: {"nvme0n1_inflight": lambda: True})
    with caplog.at_level("INFO", logger=module.__name__):
        report = service.arm_copy_engine_when_quiet(deadline=time.monotonic(), busy_s={}, warmup_ended_s_ago=None)
    assert not report.quiet and report.still_busy == ("nvme0n1_inflight",)
    assert armed == [True]
    record = next(r for r in caplog.records if "calibration starts" in r.getMessage())
    assert record.levelname == "WARNING"
    assert "starts with no startup warm-up," in record.getMessage()
    assert "NOT quiet after" in record.getMessage() and "calibrating anyway: still busy nvme0n1_inflight" in (
        record.getMessage()
    )


@pytest.mark.parametrize("value", [None, "", "LAZY", "eager", "DEFAULT"])
def test_the_copy_engine_refuses_any_module_loading_but_eager(value):
    """A kernel loaded lazily after arming fail-stopped the copy-engine soak on the same decode step every time, and
    never under EAGER. torch sets LAZY when the variable is unset, so unset is refused too."""
    environ = {} if value is None else {"CUDA_MODULE_LOADING": value}
    with pytest.raises(RuntimeError, match="CUDA_MODULE_LOADING=EAGER"):
        module.check_copy_engine_module_loading(environ)
    module.check_copy_engine_module_loading({"CUDA_MODULE_LOADING": "EAGER"})


class _CopyEngineReached(Exception):
    pass


@pytest.mark.parametrize("value", [None, "LAZY", "EAGER"])
def test_the_service_start_refuses_the_copy_engine_under_lazy_module_loading(tiers, monkeypatch, value):
    """The refusal must sit on the service's start path, not only in a helper nobody calls: a LAZY server whose copy
    engine arms fail-stops on a kernel's first launch (the soak's items 11 and 15). EAGER gets as far as enabling it."""
    service, streamers, caches = tiers
    if value is None:
        monkeypatch.delenv("CUDA_MODULE_LOADING", raising=False)
    else:
        monkeypatch.setenv("CUDA_MODULE_LOADING", value)

    def reached(self, device, **kwargs):
        raise _CopyEngineReached

    monkeypatch.setattr(module.ExpertStreamHost, "enable_copy_engine", reached)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # monkeypatch, not envs.override: override restores nothing when an exception leaves its block, so a mutant that
    # reaches enable_copy_engine here would leak the copy-engine config into every later test.
    monkeypatch.setenv("SGLANG_EXPERT_STREAM_COPY_MODE", "copy_engine")
    _reconfigure(service)
    if value == "EAGER":
        with pytest.raises(_CopyEngineReached):
            service.ensure_started()
    else:
        with pytest.raises(RuntimeError, match="CUDA_MODULE_LOADING=EAGER"):
            service.ensure_started()
    assert service.host is None, "a refused start left a host behind"


@pytest.mark.parametrize("spin_us", [None, -1, 321])
def test_the_copy_threads_idle_spin_follows_its_env(tiers, monkeypatch, spin_us):
    """SGLANG_EXPERT_STREAM_COPY_IDLE_SPIN_US reaches enable_copy_engine (default 5000 us; -1 never sleeps)."""
    service, streamers, caches = tiers
    monkeypatch.setenv("CUDA_MODULE_LOADING", "EAGER")
    seen = []

    def reached(self, device, **kwargs):
        seen.append(kwargs)
        raise _CopyEngineReached

    monkeypatch.setattr(module.ExpertStreamHost, "enable_copy_engine", reached)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("SGLANG_EXPERT_STREAM_COPY_MODE", "copy_engine")
    if spin_us is None:
        monkeypatch.delenv("SGLANG_EXPERT_STREAM_COPY_IDLE_SPIN_US", raising=False)
    else:
        monkeypatch.setenv("SGLANG_EXPERT_STREAM_COPY_IDLE_SPIN_US", str(spin_us))
    _reconfigure(service)
    with pytest.raises(_CopyEngineReached):
        service.ensure_started()
    assert [kw["spin_us"] for kw in seen] == [5000 if spin_us is None else spin_us]


def test_a_jit_library_load_drains_the_device_first_once_armed(monkeypatch):
    """Under EAGER, tvm-ffi's load_module (sglang's load_jit, flashinfer's JIT) loads a library's kernels at once: the
    same hazard as a Triton load, so the guard wraps it too."""
    import sys

    service, armed, syncs = _copy_engine_service(monkeypatch)
    order = []
    fake = SimpleNamespace(load_module=lambda path: order.append(("load", path)) or "module")
    monkeypatch.setitem(sys.modules, "tvm_ffi", fake)
    monkeypatch.setitem(sys.modules, "triton.runtime", None)  # no Triton: the guard must still wrap tvm-ffi
    service._install_copy_engine_module_load_guard()
    assert fake.load_module("a.so") == "module" and not syncs
    service._copy_armed = True
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: order.append("sync"))
    assert fake.load_module("b.so") == "module"
    assert order[-2:] == ["sync", ("load", "b.so")]
    assert service.copy_engine_module_loads == 1


def test_a_triton_module_load_drains_the_device_first_once_armed(monkeypatch):
    """cuModuleLoadData holds the driver lock the copy thread needs and waits for the device, which may spin in a copy
    wait for that very copy (diag arm1eager83-on). The guard drains before the load, and never inside a capture."""
    service, armed, syncs = _copy_engine_service(monkeypatch)
    order = []
    load = service._copy_engine_module_load_guard(lambda *a, **k: order.append(("load", a, k)) or "handle")
    assert load("name", b"cubin", shared=0) == "handle" and not syncs
    service._copy_armed = True
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: order.append("sync"))
    assert load("name", b"cubin") == "handle"
    assert order[-2:] == ["sync", ("load", ("name", b"cubin"), {})]
    assert service.copy_engine_module_loads == 1
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    order.clear()
    load("name", b"cubin")
    assert order == [("load", ("name", b"cubin"), {})], "the guard synchronized during a capture"


class _Recorder:
    """Stands in for the real expert distribution recorder: keeps the pre-forward observers it is given."""

    def __init__(self):
        self.observers = []

    def register_pre_forward_observer(self, callback):
        self.observers.append(callback)


def _mode(prefill: bool):
    return SimpleNamespace(forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: prefill))


def _prefill_share_service(tiers, monkeypatch, *, on, share=1):
    """Starts the service with the prefill share ``on``, forced to ``share`` rows (None: the size computed at start)."""
    from sglang.srt.eplb import expert_distribution

    service, _, caches = tiers
    recorder = _Recorder()
    monkeypatch.setattr(expert_distribution, "get_global_expert_distribution_recorder", lambda: recorder)
    with envs.SGLANG_EXPERT_STREAM_ENABLE_PREFILL_SHARE.override(on), envs.SGLANG_EXPERT_STREAM_FORCE_PREFILL_SHARE_ROWS.override(share):
        _reconfigure(service).ensure_started()
    return service, caches, recorder


def _gather(cache, expert):
    """One eager gather chunk of one miss, as _gather_cached hands it to the pinned tier."""
    outputs = {
        name: torch.empty((1, *cache.tensors[name].shape[1:]), dtype=cache.tensors[name].dtype)
        for name in cache.cached_names
    }
    cache.gather_rows(torch.tensor([expert]), outputs)


@pytest.mark.parametrize("on, survivors", [(False, [3, 4, 5]), (True, [1, 2, 5])], ids=["flag_off", "flag_on"])
def test_decode_rows_survive_a_prefills_admissions_under_the_prefill_share(tiers, monkeypatch, on, survivors):
    """The flag's purpose, through the real eager path: decode's rows (read by the thread) survive a prefill's
    admissions once it holds its share. Mutations: the observer is not registered, or sets no share for a prefill."""
    service, caches, recorder = _prefill_share_service(tiers, monkeypatch, on=on)
    assert len(recorder.observers) == int(on)
    row = service.row_of(1)
    for expert in (0, 1, 2):  # decode fills the tier (capacity 3); 0 is the LRU row
        _demand(service, row, [expert])
    for observer in recorder.observers:
        observer(7, _mode(prefill=True))
    for expert in (3, 4, 5):
        _gather(caches[1], expert)
    with paused(service.host):
        assert sorted(e for e in service.host.slot_to_expert(row) if e >= 0) == survivors


def test_only_a_prefill_forward_sets_the_share(tiers, monkeypatch):
    """Mutation: the observer sets the share for every forward (then decode's rows would be taken as prefill's)."""
    service, caches, recorder = _prefill_share_service(tiers, monkeypatch, on=True, share=5)
    shares = []
    monkeypatch.setattr(service.host, "set_prefill_share", shares.append)
    (observer,) = recorder.observers
    observer(1, _mode(prefill=True))
    observer(2, _mode(prefill=False))  # decode, and also idle, mixed or a speculative verify
    assert shares == [5, 0]


def test_the_share_sized_at_start_reaches_set_prefill_share(tiers, monkeypatch):
    """Unforced, a prefill's share is the size computed at start from the tier's usable rows. Mutations: the observer
    keeps a constant, or the size is computed from the raw capacity (staging and pool slots counted)."""
    sizes = []
    real = module.prefill_share_rows
    monkeypatch.setattr(module, "prefill_share_rows", lambda usable: sizes.append(list(usable)) or real(usable) + 6)
    service, _, recorder = _prefill_share_service(tiers, monkeypatch, on=True, share=None)
    (usable,) = sizes
    staging = service.staging_width()
    expected = [
        module.usable_rows([(0, int(service.host.tables.capacity[row]))], staging_width=staging, share=0)
        if service._node_ranges is None
        else module.usable_rows([g[row] for g in service._node_ranges], staging_width=staging, share=0)
        for row in range(len(service.host.tables.layer_ids))
    ]
    assert usable == expected
    shares = []
    monkeypatch.setattr(service.host, "set_prefill_share", shares.append)
    (observer,) = recorder.observers
    observer(1, _mode(prefill=True))
    observer(2, _mode(prefill=False))
    assert shares == [real(usable) + 6, 0]


def test_a_forced_share_below_one_is_refused(tiers, monkeypatch):
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_FORCE_PREFILL_SHARE_ROWS"):
        _prefill_share_service(tiers, monkeypatch, on=True, share=0)


def test_a_tier_of_only_full_layers_sizes_no_prefill_share():
    """Every layer full (production's whole-model tier): no layer admits, so the share is 0 and the start goes on."""
    tables = SimpleNamespace(layer_ids=[0, 1, 2])
    with envs.SGLANG_EXPERT_STREAM_PINNED_HOST_FULL_LAYERS.override("0,1,2"):
        service = SimpleNamespace(config=resolved_config())  # _size_prefill_share reads only the service's config here
        assert module.ExpertEngineService._size_prefill_share(service, tables, 2) == 0
    with envs.SGLANG_EXPERT_STREAM_PINNED_HOST_FULL_LAYERS.override("0,1,2"), envs.SGLANG_EXPERT_STREAM_FORCE_PREFILL_SHARE_ROWS.override(0):
        service = SimpleNamespace(config=resolved_config())
        with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_FORCE_PREFILL_SHARE_ROWS"):
            module.ExpertEngineService._size_prefill_share(service, tables, 2)


def test_the_prefill_share_refuses_the_no_op_recorder(tiers, monkeypatch):
    """The no-op recorder drops observers, so the flag would silently do nothing."""
    from sglang.srt.eplb import expert_distribution

    service, _, _ = tiers
    monkeypatch.setattr(
        expert_distribution,
        "get_global_expert_distribution_recorder",
        lambda: expert_distribution._ExpertDistributionRecorderNoop(),
    )
    with envs.SGLANG_EXPERT_STREAM_ENABLE_PREFILL_SHARE.override(True):
        with pytest.raises(RuntimeError, match="SGLANG_EXPERT_STREAM_ENABLE_PREFILL_SHARE"):
            _reconfigure(service).ensure_started()


def _place_tier_off_the_gpu_node(monkeypatch):
    """The tier's plans cover nodes the GPU's node (99 here, on no machine) is not among."""
    import dataclasses

    from_env = module.ThreadingConfig.from_env.__func__
    monkeypatch.setattr(
        module.ThreadingConfig,
        "from_env",
        classmethod(lambda cls, **kw: dataclasses.replace(from_env(cls, **kw), gpu_node=99)),
    )


def test_draft_host_starts_the_service_first(tiers, monkeypatch):
    """A draft prepared before the target's first gather reaches draft_host with the service unstarted."""
    service, _, _ = tiers
    started = []
    ensure_started = service.ensure_started
    monkeypatch.setattr(service, "ensure_started", lambda: (started.append(True), ensure_started())[1])
    with pytest.raises(RuntimeError, match="SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS is off"):
        service.draft_host([], fatal_wait_s=1.0)
    assert started == [True]
    assert service.host is not None


def test_draft_host_refuses_without_cpu_experts(tiers):
    service, _, _ = tiers
    service.ensure_started()
    assert service.cpu_experts is None
    with pytest.raises(RuntimeError, match="SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS is off"):
        service.draft_host([], fatal_wait_s=1.0)


def test_a_tier_placement_without_the_gpu_node_starts_without_a_draft(tiers, monkeypatch):
    """The GPU node's group is needed only by the DSpark draft: a launch whose SGLANG_EXPERT_STREAM_PINNED_HOST_NUMA_MB leaves the
    GPU's node out must still start (it did before the draft channel existed)."""
    service, _, _ = tiers
    _place_tier_off_the_gpu_node(monkeypatch)
    service.ensure_started()
    assert service.host is not None


def test_draft_host_names_the_placement_when_the_gpu_node_has_no_group(tiers, monkeypatch):
    service, _, _ = tiers
    _place_tier_off_the_gpu_node(monkeypatch)
    service.ensure_started()
    service.cpu_experts = object()  # as if the CPU experts had started
    try:
        with pytest.raises(RuntimeError, match=r"GPU's node 99.*SGLANG_EXPERT_STREAM_PINNED_HOST_NUMA_MB"):
            service.draft_host([], fatal_wait_s=1.0)
    finally:
        service.cpu_experts = None


def test_a_streamer_without_top_k_is_refused_by_name_under_cpu_experts(monkeypatch):
    """M3. Every real DSV4.1 streamer's layer has top_k; a stand-in without it must give a named RuntimeError at
    service start, not an AttributeError out of the token count."""
    from sglang.srt.layers.moe.cpu_experts import service as cpu_service

    sources = []
    monkeypatch.setattr(
        cpu_service,
        "cpu_trait_for",
        lambda key, *, source: sources.append(source) or SimpleNamespace(hidden_size=lambda slabs: 8),
    )
    streamers = {
        3: SimpleNamespace(
            pinned_host_cache=SimpleNamespace(tensors={}), layer=SimpleNamespace(layer_id=3), graph_gather_rows=36
        )
    }
    with envs.SGLANG_EXPERT_STREAM_COPY_MODE.override("copy_engine"), envs.SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN.override(True):
        with pytest.raises(RuntimeError, match="layer 3.*top_k"):
            module.ExpertEngineService._start_cpu_experts(
                object(), SimpleNamespace(key="exl3"), streamers, False, None, planned_routes=36,
                stream=resolved_config().stream,
            )
    assert sources == ["target"]


def test_ram_prefetch_without_cpu_experts_is_refused_at_start(tiers):
    service, _, _ = tiers
    with envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH.override(True):
        with pytest.raises(RuntimeError, match="SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH needs SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS"):
            _reconfigure(service).ensure_started()


def _prefetch_with_cpu_expert_stand_in(service, monkeypatch):
    """SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS on, with a stand-in engine (hidden ROW_IMAGE_DIM) and plans without CPU cores."""
    from sglang.srt.layers.moe.ram_prefetch import clear_router_gates

    clear_router_gates()
    from_env = module.ThreadingConfig.from_env.__func__
    monkeypatch.setattr(
        module.ThreadingConfig, "from_env", classmethod(lambda cls, **kw: from_env(cls, **{**kw, "cpu_experts": False}))
    )
    stand_in = SimpleNamespace(services=[SimpleNamespace(hidden=ROW_IMAGE_DIM)])
    monkeypatch.setattr(service, "_start_cpu_experts", lambda *a, **kw: stand_in)


def test_a_failed_ram_prefetch_enable_stops_the_host_and_leaves_the_service_unstarted(tiers, monkeypatch):
    """No gate is registered, so the enable step raises after the CPU experts started; closing the host joins them."""
    service, _, _ = tiers
    _prefetch_with_cpu_expert_stand_in(service, monkeypatch)
    stopped = []
    stop = module.ExpertStreamHost.stop
    monkeypatch.setattr(module.ExpertStreamHost, "stop", lambda host: (stopped.append(host), stop(host))[1])
    with envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH.override(True), envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_SPEC_SHARE.override(1):
        with envs.SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS.override(True):
            with pytest.raises(ValueError, match="no streamed row has a next layer"):
                _reconfigure(service).ensure_started()
    assert len(stopped) == 1 and not stopped[0]._close.alive
    assert service.host is None and service.cpu_experts is None and service.pool_slots() == 0


def test_a_ram_prefetch_share_that_leaves_a_row_too_few_slots_is_refused_at_start(tiers, monkeypatch):
    """CAPACITY + 1 slots, one staging: a share of 2 leaves one assignable slot, the host needs 2 per group."""
    service, _, _ = tiers
    _prefetch_with_cpu_expert_stand_in(service, monkeypatch)
    with envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH.override(True), envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_SPEC_SHARE.override(2):
        with envs.SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS.override(True):
            refused = r"SGLANG_EXPERT_STREAM_RAM_PREFETCH_SPEC_SHARE=2 leaves layer 0's group 0 slots \[0, 4\)"
            with pytest.raises(RuntimeError, match=refused):
                _reconfigure(service).ensure_started()
    assert service.host is None
