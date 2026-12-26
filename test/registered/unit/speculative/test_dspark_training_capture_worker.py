"""How `DSparkWorkerV2` builds the training-capture recorder and calls it from prefill and the host hooks.

`DSparkWorkerV2` cannot be constructed on CPU, so its methods run unbound on stand-ins carrying the attributes they
read; only the stage that hosts no draft goes through the real constructor, which returns early.
"""

import contextlib
import sys
from types import MethodType, SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dspark_components import dspark_worker_v2 as dw
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

CAPTURE_DIR = envs.SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DIR


class _LoggingRecorder:
    def __init__(self, log):
        self.log = log

    def wrap_target_sample(self, sample):
        return ("wrapped", sample)

    def begin_prefill(self, **kwargs):
        self.log.append(("begin_prefill", kwargs))

    def take_prefill_rows(self, **kwargs):
        self.log.append(("take_prefill_rows", kwargs))

    def settle_verify(self, **kwargs):
        self.log.append(("settle_verify", kwargs))

    def finish_request(self, **kwargs):
        self.log.append(("finish_request", kwargs))


def _construction_worker():
    model_config = SimpleNamespace(vocab_size=129280, hidden_size=5120, model_path="/target")
    sample = object()
    runner = SimpleNamespace(
        model_config=model_config,
        sample=sample,
        spec_aux_config=SimpleNamespace(dflash_target_layer_ids=[37, 38, 39]),
    )
    attention = SimpleNamespace(window_size=128)
    worker = SimpleNamespace(
        _training_capture=None,
        notes_prefill_finish=False,
        model_runner=runner,
        target_worker=SimpleNamespace(model_runner=runner),
        draft_model_runner=SimpleNamespace(model_config=SimpleNamespace(model_path="/draft")),
        draft_model=SimpleNamespace(stages=[SimpleNamespace(self_attn=attention)], confidence_head=None),
        _draft_is_moe=True,
        _verify_planner=SimpleNamespace(mode_value="static"),
        _greedy_draft=False,
        _simulate_acc_len=0.0,
        gamma=5,
    )
    return worker, sample


class TestTrainingCaptureConstruction(CustomTestCase):
    def test_capture_off_builds_and_wraps_nothing(self):
        worker, sample = _construction_worker()
        with (
            CAPTURE_DIR.override(""),
            mock.patch.object(dw, "build_training_capture", side_effect=AssertionError("built with capture off")),
        ):
            dw.DSparkWorkerV2._init_training_capture(worker)
        self.assertIsNone(worker._training_capture)
        self.assertIs(worker.model_runner.sample, sample)
        self.assertFalse(worker.notes_prefill_finish)

    def _build(self, *, max_running_requests, confidence_head=None):
        worker, sample = _construction_worker()
        worker.draft_model.confidence_head = confidence_head
        recorder = _LoggingRecorder(log=[])
        with (
            CAPTURE_DIR.override("/capture"),
            get_parallel().override(tp_size=1, pp_size=1, dp_size=1),
            mock.patch.object(dw, "get_disagg", return_value=SimpleNamespace(disaggregation_mode="null")),
            mock.patch.object(
                dw, "get_schedule", return_value=SimpleNamespace(max_running_requests=max_running_requests)
            ),
            mock.patch.object(dw, "build_training_capture", return_value=recorder) as build,
        ):
            dw.DSparkWorkerV2._init_training_capture(worker)
        self.assertIs(worker._training_capture, recorder)
        self.assertEqual(worker.model_runner.sample, ("wrapped", sample))
        self.assertTrue(worker.notes_prefill_finish)
        return build.call_args.kwargs

    def test_capture_on_passes_the_launch_values_and_taps_the_target_sample(self):
        self.assertEqual(
            self._build(max_running_requests=8),
            dict(
                max_running_requests=8,
                draft_is_deepseek_v4=True,
                tp_size=1,
                pp_size=1,
                dp_size=1,
                verify_mode="static",
                disaggregation_mode="null",
                greedy_draft=False,
                simulate_acc_len=0.0,
                vocab_size=129280,
                window=128,
                block_size=5,
                target_layer_ids=(37, 38, 39),
                values_per_layer=5120,
                target_path="/target",
                draft_path="/draft",
                sts_temperatures=None,
            ),
        )

    def test_the_confidence_heads_temperatures_reach_the_builder_one_per_draft_position(self):
        for held, expected in (
            (torch.tensor([1.5, 1.25, 1.0, 0.75, 0.5]), (1.5, 1.25, 1.0, 0.75, 0.5)),
            # A head launched without an STS file holds one scalar for every position.
            (torch.ones(()), (1.0,) * 5),
        ):
            head = SimpleNamespace(sts_temperatures=held)
            built = self._build(max_running_requests=8, confidence_head=head)
            self.assertEqual(built["sts_temperatures"], expected)

    def test_a_request_limit_left_to_the_memory_pool_is_not_taken_as_one(self):
        self.assertEqual(self._build(max_running_requests=None)["max_running_requests"], sys.maxsize)

    def test_a_stage_without_a_draft_has_no_recorder_and_survives_the_accept_hook(self):
        target = SimpleNamespace(model_runner=SimpleNamespace(), device="cpu")
        with (
            get_parallel().override(pp_group=SimpleNamespace(is_last_rank=False)),
            mock.patch.object(dw, "get_schedule", return_value=SimpleNamespace(page_size=1)),
        ):
            worker = dw.DSparkWorkerV2(None, 0, 0, target)
        # __getattr__ forwards a missing attribute to the target worker, so the instance must hold it.
        self.assertIsNone(vars(worker)["_training_capture"])
        worker.on_verify_complete_cpu([2])
        worker.note_request_finished(rid="r0", natural_stop=True)


class TestProjectedFeaturesRefusal(CustomTestCase):
    def _init_backends(self, *, recorder):
        worker = SimpleNamespace(
            _training_capture=recorder,
            _hosts_draft=True,
            _draft_worker=SimpleNamespace(init_attention_backends=lambda: None),
            _draft_context=contextlib.nullcontext,
            _draft_is_moe=True,
            draft_model=None,
            target_worker=SimpleNamespace(model_runner=SimpleNamespace(model=None)),
            model_runner=SimpleNamespace(model_config=None, attn_backend=None),
        )
        # The V4 draft always configures projection off, so only a stub can turn it on.
        with (
            get_parallel().override(tp_rank=1),
            mock.patch.object(dw, "draft_pp_context", contextlib.nullcontext),
            mock.patch.object(dw, "mambaish_config", return_value=None),
            mock.patch.object(dw, "_configure_target_hidden_projection", return_value=True),
        ):
            dw.DSparkWorkerV2.init_attention_backends(worker)
        return worker

    def test_projected_features_are_refused_with_capture_on(self):
        with self.assertRaisesRegex(ValueError, "cannot record this launch: target features are projected"):
            self._init_backends(recorder=_LoggingRecorder(log=[]))

    def test_projected_features_launch_with_capture_off(self):
        self.assertTrue(self._init_backends(recorder=None)._target_hidden_projection_enabled)


def _prefill_worker(*, log, recorder):
    hidden_states = torch.arange(8.0).reshape(4, 2)
    logits_output = SimpleNamespace(
        hidden_states=hidden_states,
        hidden_states_token_indices=torch.tensor([1, 3]),
    )
    batch_output = SimpleNamespace(
        logits_output=logits_output,
        next_token_ids=torch.tensor([7]),
        kv_loc_plan=None,
    )

    def forward(batch, **kwargs):
        log.append(("target_forward", {}))
        return batch_output

    worker = SimpleNamespace(
        _training_capture=recorder,
        _target_hidden_projection_enabled=False,
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
        _kv_injector=SimpleNamespace(
            swa_ring_size=None,
            draft_model_runner=SimpleNamespace(token_to_kv_pool=SimpleNamespace()),
            ids_for=lambda plan: torch.arange(4),
            inject_target_hidden=lambda **kwargs: log.append(("inject", kwargs)),
        ),
        model_runner=SimpleNamespace(prefill_attention_backend_str="flashinfer"),
        target_worker=SimpleNamespace(forward_batch_generation=forward),
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        reqs=["req"],
        sampling_info="sampling",
        has_grammar=False,
        prefix_lens=[2],
        extend_lens=[4],
        seq_lens=torch.tensor([6]),
        out_cache_loc=torch.arange(4),
    )
    return worker, batch, hidden_states, batch_output


def _run_prefill(worker, batch):
    with (
        mock.patch.object(dw, "compute_position", return_value=(torch.arange(2, 6), None)),
        mock.patch.object(dw, "is_pin_memory_available", return_value=False),
        mock.patch.object(dw, "make_next_draft_input", return_value="next draft input"),
    ):
        return dw.DSparkWorkerV2._forward_prefill(worker, batch, None)


class TestTrainingCapturePrefill(CustomTestCase):
    def test_the_rows_are_taken_after_injection_with_the_injected_positions(self):
        log = []
        worker, batch, hidden_states, batch_output = _prefill_worker(log=log, recorder=_LoggingRecorder(log))
        _run_prefill(worker, batch)

        self.assertEqual(
            [name for name, _ in log], ["begin_prefill", "target_forward", "inject", "take_prefill_rows"]
        )
        begun, injected, taken = log[0][1], log[2][1], log[3][1]
        self.assertEqual(
            begun,
            dict(reqs=["req"], sampling_info="sampling", has_grammar=False, prefix_lens=[2], extend_lens=[4]),
        )
        self.assertIs(taken["hidden_states"], hidden_states)
        self.assertIs(taken["positions"], injected["positions"])
        self.assertEqual(taken["positions"].tolist(), [3, 5])
        self.assertFalse(taken["target_hidden_is_projected"])
        self.assertIsNone(batch_output.logits_output.hidden_states)

    def test_prefill_with_capture_off_only_injects(self):
        log = []
        worker, batch, _, batch_output = _prefill_worker(log=log, recorder=None)
        self.assertIs(_run_prefill(worker, batch), batch_output)
        self.assertEqual([name for name, _ in log], ["target_forward", "inject"])


def _hook_worker(recorder):
    observed = []
    worker = SimpleNamespace(
        _training_capture=recorder,
        _hosts_draft=True,
        model_runner=SimpleNamespace(),
        _observers=SimpleNamespace(note_request_finished=lambda **kwargs: observed.append(kwargs)),
    )
    worker.on_verify_complete_cpu = MethodType(dw.DSparkWorkerV2.on_verify_complete_cpu, worker)
    worker.note_request_finished = MethodType(dw.DSparkWorkerV2.note_request_finished, worker)
    return worker, observed


class TestTrainingCaptureHostHooks(CustomTestCase):
    def test_both_hooks_forward_their_values_to_the_recorder(self):
        log = []
        worker, observed = _hook_worker(_LoggingRecorder(log))
        worker.on_verify_complete_cpu([3], batch_size=1)
        worker.note_request_finished(rid="r0", natural_stop=False)
        self.assertEqual(
            log, [("settle_verify", dict(num_correct_drafts_per_req=[3])), ("finish_request", dict(rid="r0"))]
        )
        self.assertEqual(observed, [dict(rid="r0", natural_stop=False)])

    def test_both_hooks_work_with_capture_off(self):
        worker, observed = _hook_worker(None)
        worker.on_verify_complete_cpu([3], batch_size=1)
        worker.note_request_finished(rid="r0", natural_stop=True)
        self.assertEqual(observed, [dict(rid="r0", natural_stop=True)])


if __name__ == "__main__":
    import unittest

    unittest.main()
