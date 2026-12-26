import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    FINISH_MATCHED_TOKEN,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_MODULE = "sglang.srt.managers.scheduler_components.batch_result_processor"


class _Req:
    def __init__(self, *, reason_on_token=None, inflight_middle_chunks: int = 0):
        self.rid = "r0"
        self.inflight_middle_chunks = inflight_middle_chunks
        self.reason_on_token = reason_on_token
        self.finished_reason = None
        self.to_finish = None
        self.is_retracted = False
        self.output_ids = []
        self.time_stats = Mock()
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.require_reasoning = False
        self.customized_info = None
        self.beam_group = None
        self.discard_output_reason = None

    def finished(self):
        return self.finished_reason is not None

    def update_finish_state(self, new_accept_len: int = 1):
        self.finished_reason = self.to_finish or self.reason_on_token


def _spec_worker(*, req: _Req, notes_prefill_finish: bool):
    """A spec worker that logs each notice with the reason set at that time."""
    worker = Mock(spec=BaseSpecWorker)
    worker.notes_prefill_finish = notes_prefill_finish
    notices = []
    worker.note_request_finished.side_effect = lambda *, rid, natural_stop: (
        notices.append((rid, natural_stop, req.finished_reason))
    )
    return worker, notices


def _run_prefill(*, req: _Req, draft_worker) -> None:
    processor = SchedulerBatchResultProcessor(
        is_generation=True,
        disaggregation_mode=None,
        enable_overlap=False,
        enable_overlap_mlx=False,
        model_config=SimpleNamespace(think_end_ids=None),
        token_to_kv_pool_allocator=Mock(),
        tree_cache=None,
        hisparse_coordinator=None,
        req_to_token_pool=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=Mock(),
        draft_worker=draft_worker,
        model_worker=Mock(),
        logprob_result_processor=None,
        output_streamer=Mock(),
        beam_coordinator=Mock(),
        abort_request=lambda *args, **kwargs: None,
    )
    batch = SimpleNamespace(
        reqs=[req],
        decoding_reqs=[],
        return_logprob=False,
        return_hidden_states=False,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )
    result = SimpleNamespace(
        copy_done=None,
        auxiliary_host_output=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        logits_output=SimpleNamespace(
            hidden_states=None, customized_info=None, sampling_mask_output=None
        ),
        next_token_ids=torch.tensor([5]),
        extend_input_len_per_req=None,
        extend_logprob_start_len_per_req=None,
        grammar_advanced=False,
        can_run_cuda_graph=False,
        skipped_output_comm=False,
    )
    with (
        patch(f"{_MODULE}.release_kv_cache"),
        patch(f"{_MODULE}.checkpoint_kv_cache"),
        patch(
            f"{_MODULE}.get_server_return_hidden_states_mode",
            return_value=CaptureHiddenMode.NULL,
        ),
        patch(
            f"{_MODULE}.get_memory",
            return_value=SimpleNamespace(enable_hisparse=False),
        ),
        patch.object(SchedulerBatchResultProcessor, "_maybe_collect_routed_experts"),
        patch.object(SchedulerBatchResultProcessor, "_maybe_collect_indexer_topk"),
    ):
        processor.process_batch_result_prefill(batch, result)


class TestPrefillFinishNotice(CustomTestCase):
    def test_opted_in_worker_gets_one_notice_after_reason_is_set(self):
        length = FINISH_LENGTH(length=1)
        matched = FINISH_MATCHED_TOKEN(matched=5)
        abort = FINISH_ABORT("bad mask")
        discarded = _Req()
        discarded.discard_output_reason = abort
        cases = (
            ("length", _Req(reason_on_token=length), length, False),
            ("matched_token", _Req(reason_on_token=matched), matched, True),
            ("discard_abort", discarded, abort, False),
        )
        for name, req, reason, natural_stop in cases:
            with self.subTest(name):
                worker, notices = _spec_worker(req=req, notes_prefill_finish=True)

                _run_prefill(req=req, draft_worker=worker)

                self.assertEqual(notices, [("r0", natural_stop, reason)])

    def test_unfinished_requests_give_no_notice(self):
        cases = (
            (
                "middle_chunk",
                _Req(reason_on_token=FINISH_LENGTH(length=1), inflight_middle_chunks=1),
            ),
            ("goes_to_decode", _Req()),
        )
        for name, req in cases:
            with self.subTest(name):
                worker, notices = _spec_worker(req=req, notes_prefill_finish=True)

                _run_prefill(req=req, draft_worker=worker)

                self.assertEqual(notices, [])

    def test_worker_that_did_not_opt_in_gets_no_notice(self):
        self.assertFalse(BaseSpecWorker.notes_prefill_finish)
        req = _Req(reason_on_token=FINISH_LENGTH(length=1))
        worker, notices = _spec_worker(req=req, notes_prefill_finish=False)

        _run_prefill(req=req, draft_worker=worker)

        self.assertEqual(notices, [])

    def test_no_draft_worker_finishes_cleanly(self):
        req = _Req(reason_on_token=FINISH_LENGTH(length=1))

        _run_prefill(req=req, draft_worker=None)

        self.assertTrue(req.finished())


if __name__ == "__main__":
    unittest.main()
