"""A layer-major prefill shares the GPU with the other requests (managers/long_prefill.py, Scheduler)."""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.long_prefill import LongPrefill
from sglang.srt.managers.schedule_batch import FINISH_ABORT, NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.turn_batch import TurnBatch

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_STEP_S = 0.5
_TURN_S = 2.0


class _Req:
    def __init__(self, rid):
        self.rid = rid
        self.to_finish = None
        self.finished_reason = None
        self.beam_group = None
        self.session = None
        self.cache_request_handle = None
        self.release_mm_inputs_on_abort = Mock()
        self.extend_end, self.prefix_len = 1, 0

    def finished(self):
        return self.finished_reason is not None

    def next_output_finishes_by_length(self):
        return False


class _Batch:
    def __init__(self, req, ring_tokens=None):
        self.reqs = [req]
        self.layer_major_ring_tokens = ring_tokens
        self.extend = True
        self.forward_mode = SimpleNamespace(is_extend=lambda: self.extend)
        self.chunked_req = None
        self.is_prefill_only = False

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=None):
        self.reqs = [
            r
            for r in self.reqs
            if not r.finished() and r not in (reqs_to_exclude or [])
        ]

    def check_decode_mem(self):
        return True

    def prepare_for_decode(self):
        self.extend = False


class _Worker:
    """A pass of ``chunks`` chunks, ``_STEP_S`` each on the fake clock."""

    def __init__(self, test, chunks):
        self.test = test
        self.chunks = chunks
        self.on_chunk = {}
        self.abandoned = 0
        self.fail_at: int | None = None

    def advance_layer_major_prefill(self, batch, should_pause):
        while self.chunks:
            self.test.now += _STEP_S
            self.chunks -= 1
            self.test.log.append("L")
            if self.chunks == self.fail_at:
                raise RuntimeError("boom")
            if self.chunks in self.on_chunk:
                self.on_chunk.pop(self.chunks)()
            if self.chunks and should_pause():
                return False
        return True

    def abandon_layer_major_prefill(self):
        self.abandoned += 1


class TestLongPrefillTurns(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.now = 0.0
        self.log = []
        s = self.s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.metrics_reporter = Mock()
        s.disaggregation_mode = DisaggregationMode.NULL
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.enable_fpm = False
        s.enable_overlap = False
        s.enable_hisparse = False
        s.enable_hicache_storage = False
        s.require_mlp_sync = False
        s.dllm_config = None
        s.chunked_req = None
        s.prefill_decode_interval = 0
        s._prefill_decode_interval_remaining = 0
        s.enable_skip_finishing_decode = False
        s.forward_ct = 1
        s.result_queue = deque()
        s.waiting_queue = []
        s._deferred_input_requests = []
        s.gracefully_exit = False
        s.tree_cache = Mock()
        s.ipc_channels = SimpleNamespace(send_to_tokenizer=Mock())
        s.grammar_manager = Mock()
        s.grammar_manager.has_waiting_grammars.return_value = False
        s.new_token_ratio_tracker = Mock()
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda b, **_: b
        s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
        s.ingest_requests = Mock()
        s.get_new_batch_prefill = self._get_new_batch_prefill
        self.long = _Req("long")
        self.blocked = set()
        for target, value in (
            ("set_schedule_time_batch", Mock()),
            ("release_kv_cache", Mock()),
            ("_make_abort_req", lambda req, finished_reason=None: finished_reason),
        ):
            patcher = patch(f"sglang.srt.managers.scheduler.{target}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Real LongPrefill on the fake clock.
        patcher = patch(
            "sglang.srt.managers.scheduler.LongPrefill",
            lambda batch, _: LongPrefill(batch, _TURN_S, clock=lambda: self.now),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.running, self.last = TurnBatch(), None

    def _get_new_batch_prefill(self, running_batch):
        for req in self.s.waiting_queue:
            is_long = req is self.long or req.rid.startswith("long")
            if req.rid in self.blocked:
                continue
            if self.s.long_prefill is not None and is_long:
                self.s.long_prefill.held.add(req.rid)
                continue
            self.s.waiting_queue.remove(req)
            return NextBatchPlan(
                batch_to_run=_Batch(req, ring_tokens=1 if is_long else None),
                running_batch=running_batch,
            )
        return NextBatchPlan(batch_to_run=None, running_batch=running_batch)

    def start(self, chunks):
        worker = _Worker(self, chunks)
        self.s.model_worker = self.s.tp_worker = worker
        return worker

    def step(self):
        plan = self.s.get_next_batch_to_run(
            running_batch=self.running, last_batch=self.last
        )
        self.running, self.last = plan.running_batch, plan.batch_to_run
        if self.last is not None:
            self.now += _STEP_S
            kind = "P" if self.last.forward_mode.is_extend() else "D"
            self.log.append(f"{kind}:{self.last.reqs[0].rid}")

    def run_steps(self, n):
        for _ in range(n):
            self.step()
        return self.log

    def test_alone_the_pass_never_pauses(self):
        self.start(chunks=20)
        self.s.waiting_queue = [self.long]
        self.assertEqual(self.run_steps(3), ["L"] * 20 + ["P:long", "D:long"])
        self.assertIsNone(self.s.long_prefill)

    def test_equal_turns_with_an_answering_request(self):
        self.start(chunks=10)
        a = _Req("a")
        self.s.waiting_queue = [a, self.long]
        self.run_steps(2)
        self.assertEqual(self.log, ["P:a", "D:a"])
        self.log.clear()
        self.run_steps(30)
        # 2 s of the pass (4 chunks), 2 s of steps, ...; the last 2 chunks end in the pass's own forward.
        turn = ["L"] * 4 + ["D:a"] * 4
        self.assertEqual(self.log[:19], turn + turn + ["L"] * 2 + ["P:long"])
        self.assertEqual(self.log[19:23], ["D:a", "D:long", "D:a", "D:long"])

    def test_a_short_prompt_that_arrives_goes_in_at_the_next_chunk(self):
        worker = self.start(chunks=10)
        worker.on_chunk[7] = lambda: self.s.waiting_queue.append(_Req("b"))
        self.s.waiting_queue = [self.long]
        self.run_steps(12)
        self.assertEqual(self.log[:8], ["L"] * 3 + ["P:b"] + ["D:b"] * 3 + ["L"])

    def test_a_second_long_prompt_waits_without_pausing_the_first(self):
        worker = self.start(chunks=10)
        worker.on_chunk[7] = lambda: self.s.waiting_queue.append(_Req("long2"))
        self.s.waiting_queue = [self.long]
        self.run_steps(4)
        self.assertEqual(self.log, ["L"] * 10 + ["P:long"])
        self.assertEqual([r.rid for r in self.s.waiting_queue], ["long2"])
        worker.chunks = 2
        self.run_steps(6)
        self.assertIn("P:long2", self.log)

    def test_a_prompt_that_does_not_fit_stops_claiming_turns(self):
        self.start(chunks=10)
        self.blocked = {"b"}
        self.s.waiting_queue = [self.long, _Req("b")]
        self.run_steps(8)
        self.assertEqual(self.log[:11], ["L"] * 10 + ["P:long"])

    def test_a_prompt_waiting_for_its_storage_prefetch_is_not_put_off_until_the_end(self):
        worker = self.start(chunks=20)
        self.s.enable_hicache_storage = True
        self.blocked = {"b"}
        worker.on_chunk[10] = lambda: self.blocked.clear()
        self.s.waiting_queue = [self.long, _Req("b")]
        self.run_steps(12)
        self.assertIn("P:b", self.log)
        self.assertIn("L", self.log[self.log.index("P:b") :])

    def test_abort_while_paused_frees_the_request_and_the_next_long_prompt_runs(self):
        from sglang.srt.managers import scheduler as scheduler_mod

        worker = self.start(chunks=10)
        a = _Req("a")
        self.s.waiting_queue = [a, self.long]
        self.run_steps(5)
        self.assertIsNotNone(self.s.long_prefill)
        self.long.to_finish = FINISH_ABORT()
        self.log.clear()
        self.run_steps(2)
        self.assertEqual(self.log, ["D:a", "D:a"])
        self.assertIsNone(self.s.long_prefill)
        self.assertEqual(worker.abandoned, 1)
        scheduler_mod.release_kv_cache.assert_called_once_with(
            self.long, self.s.tree_cache, checkpoint=False
        )
        self.s.ipc_channels.send_to_tokenizer.send_output.assert_called_once()
        self.start(chunks=2)
        self.s.waiting_queue = [_Req("long2")]
        self.run_steps(10)
        self.assertIn("P:long2", self.log)

    def test_abort_while_alone_stops_at_the_next_chunk(self):
        worker = self.start(chunks=10)

        def abort():
            self.long.to_finish = FINISH_ABORT()

        worker.on_chunk[7] = abort
        self.s.waiting_queue = [self.long]
        self.run_steps(4)
        self.assertEqual(self.log, ["L"] * 3)
        self.assertEqual(worker.abandoned, 1)

    def test_a_failing_slice_ends_only_its_own_request(self):
        worker = self.start(chunks=10)
        worker.fail_at = 8
        a = _Req("a")
        self.s.waiting_queue = [a, self.long]
        self.run_steps(6)
        self.assertEqual(self.log, ["P:a", "D:a", "L", "L", "D:a", "D:a"])
        self.assertIsInstance(self.long.finished_reason, FINISH_ABORT)
        self.assertIsNone(self.s.long_prefill)

    def test_pending_results_go_out_before_a_slice(self):
        self.start(chunks=10)
        self.s.waiting_queue = [self.long]
        self.run_steps(1)
        self.s.enable_overlap = True
        self.s.result_queue.append("result")
        self.run_steps(1)
        self.assertEqual(self.log, [])


if __name__ == "__main__":
    unittest.main()
