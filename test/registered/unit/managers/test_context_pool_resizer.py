"""GPU memory moves between the expert hot cache and the context pool while serving
(managers/context_pool_resizer.py, layers/moe/hot_cache_loan.py)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe.hot_cache_loan import HotCacheLoan, plan_release
from sglang.srt.layers.moe.hot_cache_retire import RetireRefused
from sglang.srt.layers.moe.hot_cache_vmm import HotCacheMapOutOfMemory
from sglang.srt.managers.context_pool_resizer import (
    ContextPoolResizer,
    context_pool_resizing_refusal,
)
from sglang.srt.managers.long_prefill import LongPrefill
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.turn_batch import TurnBatch

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

PAGE, REST, STEP, MAX = 10, 400, 100, 2000
SLOT_BYTES = 3
TOKEN_BYTES = 1


class _Backing:
    def __init__(self, cache):
        self.cache = cache

    def bytes_to_back(self, rows):
        return max(0, rows - self.cache.capacity) * SLOT_BYTES

    def bytes_to_release(self, rows):
        return max(0, self.cache.capacity - rows) * SLOT_BYTES


def _manager(*capacities, victim_lanes=1):
    caches = {}
    for layer, capacity in enumerate(capacities):
        caches[layer] = SimpleNamespace(capacity=capacity)
        caches[layer].vmm_backing = _Backing(caches[layer])
    return SimpleNamespace(
        caches=caches, gpu_residency=SimpleNamespace(victim_lanes=victim_lanes)
    )


class _Device:
    """Free memory, and a live expert resize on it."""

    def __init__(self, free=0):
        self.free = free
        self.refuse = False
        self.regrow_limit: int | None = None

    def resize_experts(self, manager, keep):
        if self.refuse:
            raise RetireRefused("busy")
        freed = 0
        for layer, k in keep.items():
            cache = manager.caches[layer]
            if k > cache.capacity and self.regrow_limit is not None:
                k = min(k, cache.capacity + self.regrow_limit)
            freed += (cache.capacity - k) * SLOT_BYTES
            cache.capacity = k
        self.free += freed
        assert self.free >= 0
        return SimpleNamespace(freed_bytes=freed)


class _Allocator:
    """The context pool: ``tail`` is the highest allocated token, held by a request or by the prefix cache."""

    page_size = PAGE

    def __init__(self, device):
        self.device = device
        self.size_full = REST
        self.fail = False
        self.locked_to = 0
        self.cached_to = 0
        self.kvcache = SimpleNamespace(
            reserve_full_size=MAX,
            bytes_to_back_full=lambda size: max(0, size - self.size_full) * TOKEN_BYTES,
        )

    def get_kvcache(self):
        return self.kvcache

    def full_available_size(self):
        return self.size_full - max(self.locked_to, self.cached_to)

    def resize_full(self, size):
        if size < max(self.locked_to, self.cached_to):
            return None
        added = (size - self.size_full) * TOKEN_BYTES
        if self.fail or added > self.device.free:
            raise HotCacheMapOutOfMemory("no memory")
        self.device.free -= added
        self.size_full = size
        return added

    def evict_for_alloc(self, params):
        evicted = min(params.num_tokens, self.cached_to)
        self.cached_to -= evicted
        return SimpleNamespace(num_tokens_evicted=evicted)


def _req(rid, tokens, *, out=0, max_new=0):
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[0] * tokens,
        output_ids=[0] * out,
        sampling_params=SimpleNamespace(max_new_tokens=max_new),
    )


class _ResizerCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.now = 1000.0
        self.device = _Device()
        self.manager = _manager(300, 290, 310)
        patcher = patch(
            "sglang.srt.layers.moe.hot_cache_loan.resize_hot_cache_live",
            self.device.resize_experts,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.allocator = _Allocator(self.device)
        self.loan = HotCacheLoan(self.manager)
        self.resizer = ContextPoolResizer(
            allocator=self.allocator,
            tree_cache=self.allocator,
            loan=self.loan,
            step_tokens=STEP,
            idle_seconds=30.0,
            clock=lambda: self.now,
        )

    def move(self, needed):
        target = self.resizer.next_size(needed)
        return target is not None and self.resizer.resize(target)


class TestLoan(CustomTestCase):
    def test_release_takes_from_the_fullest_layers_and_respects_the_floor(self):
        released = lambda layer, keep: ({0: 10, 1: 8}[layer] - keep) * 4
        self.assertEqual(plan_release({0: 10, 1: 8}, 9, 2, released), {0: 7, 1: 8})
        self.assertEqual(plan_release({0: 10, 1: 8}, 16, 2, released), {0: 7, 1: 7})
        self.assertIsNone(plan_release({0: 10, 1: 8}, 1000, 2, released))

    def test_release_counts_whole_granules(self):
        # Two slots share a granule: the first slot given up frees nothing.
        released = lambda layer, keep: (10 - keep) // 2 * 5
        self.assertEqual(plan_release({0: 10}, 5, 0, released), {0: 8})


class TestResizer(_ResizerCase):
    def test_grows_in_steps_and_takes_only_expert_memory(self):
        self.assertIsNone(self.resizer.next_size(REST))
        self.assertTrue(self.move(REST + 1))
        self.assertEqual(self.resizer.size, REST + STEP)
        self.assertEqual(self.device.free, self.loan.spare)
        self.assertLess(self.loan.spare, SLOT_BYTES)
        self.assertTrue(self.move(REST + 5 * STEP))
        self.assertEqual(self.resizer.size, REST + 5 * STEP)
        self.assertEqual(self.device.free, self.loan.spare)

    def test_growth_stops_at_the_maximum(self):
        self.assertTrue(self.move(MAX * 3))
        self.assertEqual(self.resizer.size, MAX)

    def test_returns_to_rest_only_after_the_idle_time(self):
        before = self.loan.slots
        self.move(REST + 3 * STEP)
        self.now += 20
        self.assertIsNone(self.resizer.next_size(REST))
        # Needed again: the idle time starts over.
        self.assertIsNone(self.resizer.next_size(REST + 3 * STEP))
        self.now += 29
        self.assertIsNone(self.resizer.next_size(REST))
        self.now += 1
        self.assertTrue(self.move(REST))
        self.assertEqual((self.resizer.size, self.loan.slots), (REST, before))
        self.assertEqual((self.device.free, self.loan.spare), (0, 0))
        self.assertIsNone(self.resizer.next_size(0))

    def test_shrink_evicts_cached_context(self):
        self.move(REST + 5 * STEP)
        self.allocator.cached_to = REST + 4 * STEP
        self.now += 30
        self.assertTrue(self.move(REST))
        self.assertLessEqual(self.allocator.cached_to, REST)
        self.assertTrue(self.loan.is_repaid)

    def test_shrink_waits_for_a_page_an_active_request_holds(self):
        self.move(REST + 2 * STEP)
        slots = self.loan.slots
        self.allocator.locked_to = REST + STEP
        self.now += 30
        self.assertFalse(self.move(0))
        self.assertEqual((self.resizer.size, self.loan.slots), (REST + 2 * STEP, slots))
        self.assertIsNone(self.resizer.next_size(0))  # not retried at every step
        self.allocator.locked_to = 0
        self.now += 30
        self.assertTrue(self.move(0))
        self.assertTrue(self.loan.is_repaid)

    def test_a_failed_attach_restores_both_sides(self):
        before = self.loan.slots
        self.allocator.fail = True
        self.assertFalse(self.move(REST + STEP))
        self.assertEqual((self.resizer.size, self.loan.slots), (REST, before))
        self.assertEqual(self.device.free, 0)
        self.assertIsNone(self.resizer.next_size(REST + STEP))
        self.allocator.fail = False
        self.now += 30
        self.assertTrue(self.move(REST + STEP))

    def test_a_refused_release_changes_nothing(self):
        before = self.loan.slots
        self.device.refuse = True
        self.assertFalse(self.move(REST + STEP))
        self.assertEqual((self.resizer.size, self.loan.slots), (REST, before))

    def test_an_expert_cache_too_small_to_lend_keeps_its_slots(self):
        self.manager = _manager(5, 5)
        self.loan = self.resizer._loan = HotCacheLoan(self.manager)
        self.assertFalse(self.move(MAX))
        self.assertEqual(self.loan.slots, 10)

    def test_slots_a_regrow_could_not_add_are_added_later(self):
        self.move(REST + 3 * STEP)
        self.device.regrow_limit = 1
        self.now += 30
        self.assertTrue(self.move(0))
        self.assertFalse(self.loan.is_repaid)
        self.device.regrow_limit = None
        self.assertFalse(self.move(0))  # the pool's size stays; the experts get their slots
        self.assertTrue(self.loan.is_repaid)
        self.assertEqual(self.device.free, 0)

    def test_tokens_needed(self):
        active = [_req("a", 100, out=5, max_new=50)]
        waiting = [_req("held", 500), _req("b", 200), _req("c", 300), _req("d", 400)]
        a, b, c = 150 + 2 * PAGE, 200 + 2 * PAGE, 300 + 2 * PAGE
        need = lambda **kw: self.resizer.tokens_needed(active, waiting, held={"held"}, **kw)
        self.assertEqual(need(free_slots=0), a)
        self.assertEqual(need(free_slots=2), a + b + c)
        waiting[2] = _req("c", MAX)  # does not fit: it and those behind it wait
        self.assertEqual(need(free_slots=7), a + b)

    def test_max_new_tokens_is_clipped(self):
        need = self.resizer.tokens_needed([_req("a", 10, max_new=10**6)], [], free_slots=0)
        self.assertEqual(need, 10 + 4096 + 2 * PAGE)


class TestRefusal(CustomTestCase):
    def test_refusals(self):
        draft = SimpleNamespace(compression_ratios=[0, 0])
        ok = dict(manager=_manager(5), draft_pools=[draft], tp_size=1)
        self.assertIsNone(context_pool_resizing_refusal(**ok))
        fixed = _manager(5)
        fixed.caches[0].vmm_backing = None
        for change in (
            dict(manager=None),
            dict(manager=fixed),
            dict(draft_pools=[SimpleNamespace(compression_ratios=[0, 1])]),
            dict(draft_pools=[SimpleNamespace()]),
            dict(tp_size=2),
        ):
            with self.subTest(**change):
                self.assertIsNotNone(context_pool_resizing_refusal(**{**ok, **change}))


class TestScheduler(_ResizerCase):
    def setUp(self):
        super().setUp()
        s = self.s = Scheduler.__new__(Scheduler)
        s.context_pool_resizer = self.resizer
        s.chunked_req = None
        s.waiting_queue = []
        s.max_running_requests = 8
        s.enable_overlap = False
        s.result_queue = []
        s.max_total_num_tokens = REST
        for name in (
            "pool_stats_observer",
            "invariant_checker",
            "load_inquirer",
            "kv_events_publisher",
        ):
            setattr(s, name, SimpleNamespace())
        s.emit_metrics_constants = Mock()
        self.running = TurnBatch()
        self.running.batch_is_full = True

    def test_a_queued_request_grows_the_pool_and_every_capacity(self):
        self.s.waiting_queue = [_req("a", 300), _req("b", 300)]
        self.assertFalse(self.s._resize_context_pool(self.running))
        size = self.resizer.size
        self.assertEqual(size, REST + 3 * STEP)
        self.assertFalse(self.running.batch_is_full)
        s = self.s
        for owner in (s, s.pool_stats_observer, s.invariant_checker):
            self.assertEqual(owner.max_total_num_tokens, size)
            self.assertEqual(owner.full_tokens_per_layer, size)
        self.assertEqual(s.load_inquirer.max_total_num_tokens, size)
        self.assertEqual(s.kv_events_publisher.max_total_num_tokens, size)

    def test_the_last_result_is_processed_first(self):
        self.s.waiting_queue = [_req("a", 300), _req("b", 300)]
        self.s.enable_overlap = True
        self.s.result_queue = ["result"]
        self.assertTrue(self.s._resize_context_pool(self.running))
        self.assertEqual(self.resizer.size, REST)

    def test_a_paused_long_prompt_counts_as_active(self):
        batch = SimpleNamespace(reqs=[_req("long", 390)])
        self.s.long_prefill = LongPrefill(batch, 2.0)
        self.s.waiting_queue = [_req("long2", 390), _req("b", 50)]
        self.s.long_prefill.held.add("long2")
        self.s._resize_context_pool(self.running)
        self.assertEqual(self.resizer.size, REST + STEP)


if __name__ == "__main__":
    unittest.main()
