"""Requests take turns: one-request batches, rotated one decode step at a time (SGLANG_ENABLE_REQUEST_TURNS)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.turn_batch import TurnBatch, request_turns_refusal

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _Req:
    def __init__(self, rid, output_len=1):
        self.rid = rid
        self.output_ids = [0] * output_len
        self.origin_input_ids = [0] * 8
        self.beam_group = None
        self.to_finish = None
        self.done = False
        self.finishing = False

    def finished(self):
        return self.done

    def next_output_finishes_by_length(self):
        return self.finishing

    def __repr__(self):
        return self.rid


class _OneReqBatch:
    """A one-request ScheduleBatch against a pool of ``_Pool`` pages: a step needs one free page."""

    def __init__(self, req, pool, extend=True):
        self.reqs = [req]
        self.pool = pool
        self.extend = extend
        self.forward_mode = SimpleNamespace(is_extend=lambda: self.extend)
        self.chunked_req = None
        self.layer_major_ring_tokens = None
        self.is_prefill_only = False
        self.prepared = 0

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=None):
        excluded = reqs_to_exclude or []
        self.reqs = [r for r in self.reqs if not r.finished() and r not in excluded]

    def check_decode_mem(self):
        return self.pool.free >= 1

    def release_req(self, idx, remaining, offload_kv=True):
        self.pool.released.append(self.reqs[idx])
        self.pool.free += 1
        return True

    def prepare_for_decode(self):
        self.extend = False
        self.prepared += 1


class TestWarmupShape(CustomTestCase):
    def test_warmup_forward_holds_one_request_under_turns(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        runner = object.__new__(EagerRunner)
        runner.model_runner = Mock()
        runner.model_runner.decode_num_tokens_per_req.return_value = 6
        runner._eager_max_bs = 8
        runner._alloc_dummy_decode_buffers = Mock()
        for turns, bs in ((True, 1), (False, 8)):
            with envs.SGLANG_ENABLE_REQUEST_TURNS.override(turns):
                self.assertEqual(runner._autotune_buffers()[1], bs)
            runner._alloc_dummy_decode_buffers.assert_called_with(bs, num_tokens_per_req=6)




def _pool(free=100):
    return SimpleNamespace(free=free, released=[])


def _turns(*reqs, pool=None):
    turns = TurnBatch()
    for req in reqs:
        turns.merge_batch(_OneReqBatch(req, pool or _pool()))
    return turns


class TestTurnBatch(CustomTestCase):
    def test_batches_are_kept_apart_and_rotate(self):
        a, b, c = (_Req(r) for r in "abc")
        turns = _turns(a, b)
        batches = list(turns.batches)
        served = [turns.take_turn() for _ in range(3)]
        self.assertEqual([x.reqs for x in served], [[a], [b], [a]])
        self.assertIs(served[0], batches[0])
        # A newcomer goes behind everyone already answering.
        turns.merge_batch(_OneReqBatch(c, _pool()))
        self.assertEqual([turns.take_turn().reqs[0] for _ in range(4)], [b, a, c, b])
        self.assertEqual(turns.batch_size(), 3)

    def test_two_request_batch_is_refused(self):
        two = _OneReqBatch(_Req("a"), _pool())
        two.reqs.append(_Req("b"))
        with self.assertRaises(AssertionError):
            TurnBatch().merge_batch(two)

    def test_filter_drops_finished_and_excluded_requests(self):
        a, b, c = (_Req(r) for r in "abc")
        turns = _turns(a, b, c)
        b.done = True
        turns.filter_batch()
        self.assertEqual(turns.reqs, [a, c])
        turns.filter_batch(reqs_to_exclude=[a])
        self.assertEqual(turns.reqs, [c])
        turns.reqs = []
        self.assertTrue(turns.is_empty())
        self.assertFalse(turns.is_prefill_only)

    @patch(
        "sglang.srt.managers.schedule_batch.get_schedule",
        lambda: SimpleNamespace(retraction_policy="length"),
    )
    @patch(
        "sglang.srt.managers.schedule_batch.NewTokenRatioTracker.estimate_new_token_ratio_after_retract",
        lambda reqs: 0.5,
    )
    def test_retraction_frees_the_shortest_answer_and_keeps_turn_order(self):
        pool = _pool(free=0)
        a, b, c = _Req("a", 5), _Req("b", 1), _Req("c", 9)
        turns = _turns(a, b, c, pool=pool)
        self.assertFalse(turns.check_decode_mem())
        retracted, ratio, aborted = turns.retract_decode()
        self.assertEqual((retracted, aborted, ratio), ([b], [], 0.5))
        self.assertEqual(pool.released, [b])
        self.assertEqual(turns.reqs, [a, c])
        self.assertTrue(turns.check_decode_mem())

    def test_refusals(self):
        ok = dict(
            enable_mixed_chunk=False,
            enable_hisparse=False,
            enable_dp_attention=False,
            pp_size=1,
            disaggregation_mode="null",
            is_dllm=False,
            lane_head_path=None,
            layer_major_prefill=True,
            tp_size=1,
        )
        self.assertIsNone(request_turns_refusal(**ok))
        for change in (
            dict(enable_mixed_chunk=True),
            dict(enable_hisparse=True),
            dict(enable_dp_attention=True),
            dict(pp_size=2),
            dict(disaggregation_mode="decode"),
            dict(is_dllm=True),
            dict(lane_head_path="/head.safetensors"),
            dict(tp_size=2),
        ):
            with self.subTest(**change):
                self.assertIn(
                    "cannot be combined", request_turns_refusal(**{**ok, **change})
                )


class TestSchedulerTurns(CustomTestCase):
    """``get_next_batch_to_run`` over a scripted prefill queue: the order requests are served in."""

    def setUp(self):
        super().setUp()
        self.pool = _pool()
        s = self.s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.disaggregation_mode = DisaggregationMode.NULL
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.enable_fpm = False
        s.dllm_config = None
        s.chunked_req = None
        s.enable_hisparse = False
        s.require_mlp_sync = False
        s.prefill_decode_interval = 0
        s._prefill_decode_interval_remaining = 0
        s.enable_skip_finishing_decode = True
        s.result_queue = []
        s.forward_ct = 1
        s.new_token_ratio_tracker = Mock()
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda b, **_: b
        s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
        s.stash_chunked_request = Mock()
        # (request, last chunk) in prefill order.
        self.prefills = []

        def get_new_batch_prefill(running_batch):
            batch = None
            if self.prefills:
                req, last = self.prefills.pop(0)
                req.extend_end, req.prefix_len = 1, 0
                batch = _OneReqBatch(req, self.pool)
                s.chunked_req = None if last else req
            return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

        s.get_new_batch_prefill = get_new_batch_prefill
        patcher = patch("sglang.srt.managers.scheduler.set_schedule_time_batch")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.running, self.last = TurnBatch(), None

    def step(self):
        plan = self.s.get_next_batch_to_run(
            running_batch=self.running, last_batch=self.last
        )
        self.assertIsInstance(plan.running_batch, TurnBatch)
        self.running, self.last = plan.running_batch, plan.batch_to_run
        if self.last is None:
            return None
        self.assertEqual(self.last.batch_size(), 1)
        kind = "P" if self.last.forward_mode.is_extend() else "D"
        return f"{kind}{self.last.reqs[0].rid}"

    def test_every_answering_request_steps_between_prefills(self):
        a, b, c = (_Req(r) for r in "abc")
        self.prefills = [(a, True), (b, False), (b, True), (c, True)]
        self.assertEqual(
            [self.step() for _ in range(12)],
            ["Pa", "Da", "Pb", "Da", "Pb", "Da", "Db", "Pc", "Da", "Db", "Dc", "Da"],
        )

    def test_one_request_decodes_every_step(self):
        a = _Req("a")
        self.prefills = [(a, True)]
        self.assertEqual([self.step() for _ in range(4)], ["Pa", "Da", "Da", "Da"])

    def test_finished_request_leaves_the_rotation(self):
        a, b = _Req("a"), _Req("b")
        self.prefills = [(a, True), (b, True)]
        for _ in range(5):
            self.step()
        a.done = True
        self.assertEqual([self.step() for _ in range(2)], ["Db", "Db"])
        b.done = True
        self.assertIsNone(self.step())
        # Nobody to wait for: the next prefill goes straight in.
        c = _Req("c")
        self.prefills = [(c, True)]
        self.assertEqual([self.step(), self.step()], ["Pc", "Dc"])

    def test_prefill_does_not_wait_for_requests_that_left(self):
        a, b, c = (_Req(r) for r in "abc")
        self.prefills = [(a, True), (b, True), (c, True)]
        self.assertEqual([self.step() for _ in range(3)], ["Pa", "Da", "Pb"])
        a.done = b.done = True
        self.assertEqual(self.step(), "Pc")

    def test_request_whose_queued_result_finishes_it_is_skipped(self):
        a, b = _Req("a"), _Req("b")
        self.prefills = [(a, True), (b, True)]
        self.assertEqual(
            [self.step() for _ in range(5)], ["Pa", "Da", "Pb", "Da", "Db"]
        )
        a.finishing = True
        self.s.result_queue = [(SimpleNamespace(reqs=[a]), None)]
        self.assertEqual([self.step(), self.step()], ["Db", "Db"])

    def test_merged_batches_keep_their_own_path(self):
        # Without turns the running batch is an ordinary ScheduleBatch and adopts the prefill batch itself.
        a = _Req("a")
        self.prefills = [(a, True)]
        plan = self.s.get_next_batch_to_run(
            running_batch=ScheduleBatch(reqs=[]), last_batch=None
        )
        prefill = plan.batch_to_run
        plan = self.s.get_next_batch_to_run(
            running_batch=plan.running_batch, last_batch=prefill
        )
        self.assertIs(plan.running_batch, prefill)


if __name__ == "__main__":
    unittest.main()
