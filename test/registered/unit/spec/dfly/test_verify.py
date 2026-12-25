"""The capture transaction around a target verify and its eager replacement.

The target forward, the capture and the expert cache are fakes; the executor and
the re-verify path are real. Each forward attempt fills its outputs with its own
number, so a row from a discarded attempt is visible.
"""

import inspect
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dfly_components.dfly_context import DFlyVerifyCompletion
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BS = 2
VERIFY_WIDTH = 3
ROWS = BS * VERIFY_WIDTH
CAPTURE_ROWS = ((0, 1, 2), (3, 4, 5))


class FakeCapture:
    def __init__(self, events: list):
        self.events = events
        self.generation = 0
        self.open_generation = None

    def begin_attempt(self, *, capture_rows):
        self.generation += 1
        self.open_generation = self.generation
        self.capture_rows = tuple(tuple(rows) for rows in capture_rows)
        self.events.append(("begin", self.generation))
        return self.generation

    def invalidate_attempt(self, *, generation):
        if generation == self.open_generation:
            self.open_generation = None
        self.events.append(("invalidate", generation))

    def complete_attempt(self, *, generation, target_hidden):
        if generation != self.open_generation:
            raise RuntimeError(f"attempt {generation} is not open")
        self.open_generation = None
        self.events.append(("complete", generation))
        return DFlyVerifyCompletion(
            generation=generation,
            capture_rows=self.capture_rows,
            target_hidden=target_hidden,
        )


class FakeExpertCache:
    narrow_graph_gather = True

    def __init__(self, overflows: list):
        self.overflows = list(overflows)
        self.discarded = 0

    def take_verify_overflow(self, *, graphed):
        return self.overflows.pop(0)

    def discard_overflowed_verify(self):
        self.discarded += 1

    def suspend_graph_gather(self):
        return nullcontext()


class VerifyHarness:
    """One executor over a scripted target. ``failures[n]`` raises on attempt n."""

    def __init__(self, *, overflows=(False,), failures=()):
        self.events = []
        self.attempts = 0
        self.failures = dict(failures)
        self.verify_inputs = []
        self.capture = FakeCapture(self.events)
        self.cache = FakeExpertCache(overflows)
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="deepseek_v41")
            ),
            attn_backend=object(),
            expert_hot_cache_manager=self.cache,
            decode_cuda_graph_runner=SimpleNamespace(eager_only=nullcontext),
        )
        target_worker = SimpleNamespace(
            model_runner=model_runner,
            device=None,
            forward_batch_generation=self.forward,
        )
        self.executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=VERIFY_WIDTH - 1,
            verify_num_draft_tokens=VERIFY_WIDTH,
            model_runner=model_runner,
            kv_injector=None,
            tp_sync=None,
        )

    def forward(self, **kwargs):
        self.attempts += 1
        self.events.append(("forward", self.attempts))
        if self.attempts in self.failures:
            raise self.failures[self.attempts]
        return SimpleNamespace(
            logits_output=SimpleNamespace(
                next_token_logits=torch.full((ROWS, 5), float(self.attempts)),
                hidden_states=torch.full((ROWS, 4), float(self.attempts)),
            ),
            can_run_cuda_graph=self.attempts == 1,
        )

    def run(self, **kwargs):
        harness = self

        def prepare_for_verify(verify_input, batch, target_worker):
            harness.verify_inputs.append(verify_input)
            return verify_input, None

        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([7, 9]),
            seq_lens_sum=16,
            req_pool_indices=torch.tensor([1, 0]),
            reqs=[],
        )
        verify_window = SimpleNamespace(
            positions_2d=torch.arange(ROWS).view(BS, VERIFY_WIDTH),
            verify_cache_loc=torch.arange(ROWS),
            kv_loc_plan=None,
        )
        with mock.patch.object(
            DFlashVerifyInput, "prepare_for_verify", prepare_for_verify
        ):
            return self.executor.run_non_compact(
                batch=batch,
                draft_input=SimpleNamespace(),
                verify_ids_2d=torch.zeros((BS, VERIFY_WIDTH), dtype=torch.int64),
                verify_window=verify_window,
                sampling_info=kwargs.pop("sampling_info", None),
                **kwargs,
            )


class CaptureTestCase(CustomTestCase):
    def require_capture_support(self):
        parameters = inspect.signature(
            TargetVerifyExecutor.run_non_compact
        ).parameters
        self.assertIn("attempt_capture", parameters)

    def run_captured(self, harness: VerifyHarness, **kwargs):
        self.require_capture_support()
        return harness.run(attempt_capture=harness.capture, **kwargs)


class TestCaptureTransaction(CaptureTestCase):
    def assert_completion_of(self, result, *, attempt: int):
        completion = getattr(result, "completion", None)
        assert completion is not None, "the verify returned no completion context"
        self.assertEqual(completion.generation, attempt)
        self.assertEqual(completion.capture_rows, CAPTURE_ROWS)
        torch.testing.assert_close(
            completion.target_hidden, torch.full((ROWS, 4), float(attempt))
        )

    def test_one_attempt_publishes_its_own_rows(self):
        harness = VerifyHarness()
        result = self.run_captured(harness)
        self.assertEqual(
            harness.events, [("begin", 1), ("forward", 1), ("complete", 1)]
        )
        self.assert_completion_of(result, attempt=1)

    def test_eager_replacement_after_overflow_is_the_only_one_published(self):
        harness = VerifyHarness(overflows=[True, False])
        result = self.run_captured(harness)
        kept = [event for event in harness.events if event[0] != "invalidate"]
        self.assertEqual(
            kept,
            [("begin", 1), ("forward", 1), ("begin", 2), ("forward", 2), ("complete", 2)],
        )
        self.assert_completion_of(result, attempt=2)
        self.assertEqual(harness.cache.discarded, 1)
        torch.testing.assert_close(
            result.logits_output.next_token_logits, torch.full((ROWS, 5), 2.0)
        )

    def test_a_failed_forward_publishes_nothing(self):
        harness = VerifyHarness(failures={1: RuntimeError("graph replay failed")})
        with self.assertRaisesRegex(RuntimeError, "graph replay failed"):
            self.run_captured(harness)
        self.assertEqual(
            harness.events, [("begin", 1), ("forward", 1), ("invalidate", 1)]
        )

    def test_a_failed_eager_replacement_publishes_nothing(self):
        harness = VerifyHarness(
            overflows=[True], failures={2: RuntimeError("eager verify failed")}
        )
        with self.assertRaisesRegex(RuntimeError, "eager verify failed"):
            self.run_captured(harness)
        self.assertNotIn("complete", [event[0] for event in harness.events])
        self.assertEqual(harness.events[-1], ("invalidate", 2))
        self.assertIsNone(harness.capture.open_generation)

    def test_each_step_gets_a_new_generation(self):
        harness = VerifyHarness(overflows=[False, False])
        first = self.run_captured(harness)
        second = self.run_captured(harness)
        self.assert_completion_of(first, attempt=1)
        self.assert_completion_of(second, attempt=2)

    def test_final_hidden_is_requested_only_with_a_capture(self):
        harness = VerifyHarness(overflows=[False, False])
        self.require_capture_support()
        harness.run()
        harness.run(attempt_capture=harness.capture)
        self.assertEqual(
            [
                getattr(verify_input, "return_final_hidden", None)
                for verify_input in harness.verify_inputs
            ],
            [False, True],
        )


class TestCallersWithoutCapture(CaptureTestCase):
    def test_overflow_is_still_replaced_eagerly(self):
        harness = VerifyHarness(overflows=[True, False])
        result = harness.run()
        self.assertEqual(harness.events, [("forward", 1), ("forward", 2)])
        torch.testing.assert_close(
            result.logits_output.hidden_states, torch.full((ROWS, 4), 2.0)
        )

    def test_no_completion_is_returned(self):
        result = VerifyHarness().run()
        self.assertIsNone(getattr(result, "completion", "no completion field"))


class TestReusedAcceptance(CaptureTestCase):
    def test_logit_adjustment_sees_only_the_final_attempt(self):
        harness = VerifyHarness(overflows=[True, False])
        sampling_info = SimpleNamespace(is_all_greedy=False)
        with mock.patch.object(
            dspark_verify, "apply_dflash_verify_logits_adjustments"
        ) as adjust:
            result = self.run_captured(harness, sampling_info=sampling_info)
        adjust.assert_called_once()
        self.assertIs(
            adjust.call_args.kwargs["next_token_logits"],
            result.logits_output.next_token_logits,
        )
        self.assertEqual(adjust.call_args.kwargs["draft_token_num"], VERIFY_WIDTH)

    def test_sampled_accept_is_eager_and_reads_the_replacement_logits(self):
        harness = VerifyHarness(overflows=[True, False])
        sampling_info = SimpleNamespace(is_all_greedy=False)
        with mock.patch.object(
            dspark_verify, "apply_dflash_verify_logits_adjustments"
        ):
            result = self.run_captured(harness, sampling_info=sampling_info)
        accept = (torch.zeros(BS), torch.zeros(BS), torch.zeros(BS))
        with (
            mock.patch.object(
                dspark_verify, "accept_draft_tokens", return_value=accept
            ) as accept_draft_tokens,
            mock.patch.object(dspark_verify, "build_accept_outs"),
        ):
            harness.executor.accept_and_finalize(
                folded_accept=False,
                bs=BS,
                verify_ids_2d=torch.zeros((BS, VERIFY_WIDTH), dtype=torch.int64),
                target_logits=result.logits_output.next_token_logits,
                draft_block=SimpleNamespace(),
                sampling_info=sampling_info,
                draft_input=SimpleNamespace(),
                layout=None,
                prefix_lens=torch.zeros(BS),
                draft_tokens=torch.zeros((BS, VERIFY_WIDTH - 1)),
            )
        kwargs = accept_draft_tokens.call_args.kwargs
        self.assertIs(kwargs["sampling_info"], sampling_info)
        torch.testing.assert_close(
            kwargs["target_logits"], torch.full((ROWS, 5), 2.0)
        )


if __name__ == "__main__":
    unittest.main()
