"""CPU tests for speculative residency boundaries in the expert hot cache."""

import random
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.expert_hot_cache import ExpertHotCacheManager
from sglang.srt.layers.moe.expert_residency_clock import (
    ForwardKind,
    ResidencyBoundaryClock,
    classify_forward,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _draft_input():
    return SimpleNamespace(is_draft_input=lambda: True)


def _verify_input(draft_token_num):
    return SimpleNamespace(
        is_draft_input=lambda: False, draft_token_num=draft_token_num
    )


def _batch(mode, *, tokens=0, batch_size=1, spec_info=None):
    return SimpleNamespace(
        forward_mode=mode,
        extend_num_tokens=tokens,
        batch_size=batch_size,
        spec_info=spec_info,
    )


def _draft_decode():
    return _batch(ForwardMode.DECODE, spec_info=_draft_input())


def _draft_extend():
    return _batch(ForwardMode.DRAFT_EXTEND_V2, tokens=4, spec_info=_draft_input())


def _verify(draft_token_num=4):
    return _batch(ForwardMode.TARGET_VERIFY, spec_info=_verify_input(draft_token_num))


def _draft_block_forward(draft_token_num=4, batch_size=1, *, mark_draft_block: bool):
    """A draft worker's own internal draft-block forward: ForwardMode.TARGET_VERIFY
    over a real ``DFlashVerifyInput`` built by the shared
    ``make_draft_block_spec_info`` helper (draft_worker_common.py), the exact
    shape both DSpark (dspark_draft.py) and DFlash (dflash_worker_v2.py) run
    it with. ``mark_draft_block=True`` mirrors what
    ``DSparkWorkerV2.__init__`` now does to its
    ``self._draft_block_spec_info`` (dspark_worker_v2.py); ``False`` mirrors
    DFlash's call site, which does not set it.
    """
    spec_info = make_draft_block_spec_info(
        draft_token_num=draft_token_num, device=torch.device("cpu")
    )
    if mark_draft_block:
        spec_info.is_draft_block = True
    return _batch(ForwardMode.TARGET_VERIFY, batch_size=batch_size, spec_info=spec_info)


def _observe(clock, batch):
    return clock.observe(*classify_forward(batch))


def _clock_state(clock):
    return (
        clock.forwards,
        clock.tokens_since_boundary,
        clock.decode_forwards_since_boundary,
        len(clock._provisional),
    )


class _LegacyBoundaryClock:
    """Boundary accounting of the hot cache observer before speculative awareness."""

    def __init__(self, update_prefill_tokens, update_decode_forwards, dynamic):
        self.update_prefill_tokens = update_prefill_tokens
        self.update_decode_forwards = update_decode_forwards
        self.dynamic = dynamic
        self.forwards = 0
        self.tokens = 0
        self.decode_forwards = 0

    def observe(self, forward_batch):
        self.forwards += 1
        mode = forward_batch.forward_mode
        prefill = mode.is_extend_without_speculative()
        extend_tokens = forward_batch.extend_num_tokens or 0
        self.tokens += extend_tokens if prefill else forward_batch.batch_size
        if not prefill and not mode.is_idle():
            self.decode_forwards += 1
        qualifying = self.dynamic and (
            (prefill and extend_tokens >= self.update_prefill_tokens)
            or (
                not prefill
                and self.update_decode_forwards > 0
                and self.decode_forwards >= self.update_decode_forwards
            )
        )
        if not qualifying:
            return None
        tokens, self.tokens, self.decode_forwards = self.tokens, 0, 0
        return tokens


class TestResidencyBoundaryClock(unittest.TestCase):
    def test_verify_forwards_reach_the_decode_forward_cadence(self):
        clock = ResidencyBoundaryClock(16, 2)

        self.assertIsNone(_observe(clock, _verify()))
        clock.commit(3)
        self.assertIsNotNone(_observe(clock, _verify()))
        self.assertEqual(clock.decode_forwards_since_boundary, 0)

    def test_draft_decode_leaves_every_counter_unchanged(self):
        clock = ResidencyBoundaryClock(16, 1)
        _observe(clock, _verify())
        before = _clock_state(clock)

        self.assertEqual(classify_forward(_draft_decode()), (ForwardKind.DRAFT, 0))
        for _ in range(8):
            self.assertIsNone(_observe(clock, _draft_decode()))

        self.assertEqual(_clock_state(clock), before)

    def test_draft_extend_v2_is_ignored(self):
        clock = ResidencyBoundaryClock(1, 1)
        extend_without_spec_info = _batch(ForwardMode.DRAFT_EXTEND_V2, tokens=40)

        for batch in (_draft_extend(), extend_without_spec_info):
            self.assertEqual(classify_forward(batch), (ForwardKind.DRAFT, 0))
            self.assertIsNone(_observe(clock, batch))

        self.assertEqual(_clock_state(clock), (0, 0, 0, 0))

    def test_draft_prefill_extend_and_draft_idle_are_ignored(self):
        clock = ResidencyBoundaryClock(1, 1)
        draft_prefill = _batch(ForwardMode.EXTEND, tokens=40, spec_info=_draft_input())
        draft_idle = _batch(ForwardMode.IDLE, batch_size=0, spec_info=_draft_input())

        for batch in (draft_prefill, draft_idle):
            self.assertEqual(classify_forward(batch), (ForwardKind.DRAFT, 0))
            self.assertIsNone(_observe(clock, batch))

        self.assertEqual(_clock_state(clock), (0, 0, 0, 0))
        target_prefill = _batch(ForwardMode.EXTEND, tokens=40)
        self.assertEqual(classify_forward(target_prefill), (ForwardKind.PREFILL, 40))

    def test_overlap_ordered_commits_never_advance_by_negative_tokens(self):
        clock = ResidencyBoundaryClock(16, 1)
        verify = _batch(
            ForwardMode.TARGET_VERIFY, batch_size=8, spec_info=_verify_input(4)
        )
        boundaries = [_observe(clock, verify), _observe(clock, verify)]
        clock.commit(8)
        self.assertGreaterEqual(clock.tokens_since_boundary, 0)
        clock.commit(8)
        self.assertGreaterEqual(clock.tokens_since_boundary, 0)
        boundaries.append(_observe(clock, verify))

        self.assertEqual(boundaries[:2], [0, 32])
        self.assertTrue(all(tokens >= 0 for tokens in boundaries), boundaries)

    def test_genuinely_missing_commits_warn_with_the_dropped_count(self):
        """Steady serving with no commit at all: the 17th verify drops one, the 26th is the 10th drop."""
        clock = ResidencyBoundaryClock(16, 0)
        with self.assertLogs(
            "sglang.srt.layers.moe.expert_residency_clock", level="WARNING"
        ) as logs:
            for _ in range(40):
                _observe(clock, _verify())

        self.assertEqual(clock.num_dropped_provisionals, 24)
        self.assertEqual(
            [record.getMessage().split(": ")[1].split(" ")[0] for record in logs.records],
            ["1", "10"],
        )
        self.assertNotIn("not reaching", logs.records[0].getMessage())

    def _warm_up_decode(self, clock, steps, *, discard_overflowed):
        """A cold-cache warm-up decode: every step's first verify overflows and is re-run, then one commit."""
        for _ in range(steps):
            _observe(clock, _verify())
            if discard_overflowed:
                clock.discard_last_verify()
            _observe(clock, _verify())
            clock.commit(1)

    def test_rerun_verifies_without_a_discard_overflow_the_queue(self):
        """The warm-up pattern before the fix: two provisionals per commit drop entries by the 16th step."""
        clock = ResidencyBoundaryClock(16, 0)
        with self.assertLogs(
            "sglang.srt.layers.moe.expert_residency_clock", level="WARNING"
        ):
            self._warm_up_decode(clock, 20, discard_overflowed=False)
        self.assertGreater(clock.num_dropped_provisionals, 0)

    def test_discarded_rerun_verifies_leave_no_uncommitted_count(self):
        clock = ResidencyBoundaryClock(16, 0)
        with self.assertNoLogs(
            "sglang.srt.layers.moe.expert_residency_clock", level="WARNING"
        ):
            self._warm_up_decode(clock, 200, discard_overflowed=True)
        self.assertEqual(clock.num_dropped_provisionals, 0)
        self.assertEqual(len(clock._provisional), 0)

    def test_discard_takes_the_verify_tokens_out_of_the_window(self):
        clock = ResidencyBoundaryClock(16, 0)
        _observe(clock, _verify(4))
        clock.discard_last_verify()
        self.assertEqual(clock.tokens_since_boundary, 0)
        self.assertEqual(clock.forwards, 1)
        clock.discard_last_verify()  # nothing outstanding: a no-op
        self.assertEqual(clock.tokens_since_boundary, 0)

    def test_manager_ignores_draft_forwards_before_touching_state(self):
        bare = ExpertHotCacheManager.__new__(ExpertHotCacheManager)
        # Every manager polls its trace telemetry first; that is not residency state.
        bare._trace_telemetry = {}
        counts = {"global_physical_count": object()}
        draft_prefill = _batch(ForwardMode.EXTEND, tokens=40, spec_info=_draft_input())

        for batch in (_draft_decode(), _draft_extend(), draft_prefill):
            self.assertIsNone(bare.on_expert_distribution(batch, counts))
        with self.assertRaises(AttributeError):
            bare.on_expert_distribution(_verify(), counts)

    def test_commit_replaces_provisional_verify_tokens_before_the_next_advance(self):
        clock = ResidencyBoundaryClock(16, 1)

        self.assertEqual(_observe(clock, _verify(4)), 0)
        clock.commit(3)
        self.assertEqual(_observe(clock, _verify(4)), 3)

        manager = ExpertHotCacheManager.__new__(ExpertHotCacheManager)
        manager._boundary_clock = clock
        manager.on_speculative_commit(2)
        self.assertEqual(_observe(clock, _verify(4)), 2)

    def test_worker_commits_accept_lengths_including_non_draft_tokens(self):
        from unittest.mock import patch

        from sglang.srt.managers.scheduler import GenerationBatchResult
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        commits = []
        worker = SimpleNamespace(
            adaptive_controller=None,
            _target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    expert_hot_cache_manager=SimpleNamespace(
                        on_speculative_commit=commits.append
                    )
                )
            ),
        )
        EAGLEWorkerV2.on_verify_complete_cpu(worker, [2, 0, 3], batch_size=3)
        with patch.object(GenerationBatchResult, "num_non_draft_tokens_per_req", 2):
            EAGLEWorkerV2.on_verify_complete_cpu(worker, [2, 0, 3], batch_size=3)

        self.assertEqual(commits, [8, 11])

    def test_multi_layer_eagle_commits_accept_lengths_and_needs_no_engine(self):
        """MiMo's --enable-multi-layer-eagle worker must commit like EAGLEWorkerV2, or the clock keeps drafted counts
        and drops a provisional every step past 16; without a hot cache the hook calls nothing."""
        from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
            MultiLayerEagleWorkerV2,
        )

        commits = []
        engine = SimpleNamespace(
            model_runner=SimpleNamespace(
                expert_hot_cache_manager=SimpleNamespace(
                    on_speculative_commit=commits.append
                )
            )
        )
        MultiLayerEagleWorkerV2.on_verify_complete_cpu(
            SimpleNamespace(_target_worker=engine), [3, 1], batch_size=2
        )
        self.assertEqual(commits, [6])

        # A model runner whose only attribute is a None manager: any other access raises.
        bare = SimpleNamespace(
            model_runner=SimpleNamespace(expert_hot_cache_manager=None)
        )
        MultiLayerEagleWorkerV2.on_verify_complete_cpu(
            SimpleNamespace(_target_worker=bare), [3, 1], batch_size=2
        )
        self.assertEqual(commits, [6])

    def test_verify_counts_drafted_tokens_per_request(self):
        batch = _batch(
            ForwardMode.TARGET_VERIFY, batch_size=3, spec_info=_verify_input(4)
        )
        self.assertEqual(classify_forward(batch), (ForwardKind.VERIFY, 12))

    def test_dspark_draft_block_forward_is_classified_as_draft(self):
        # Task 7b root-cause fix: DSpark's own draft-block forward
        # (ForwardMode.TARGET_VERIFY over a borrowed, is_draft_block-marked
        # DFlashVerifyInput -- see dspark_worker_v2.py's
        # self._draft_block_spec_info) must classify as DRAFT/0, not VERIFY,
        # so it never contributes provisional tokens to the residency clock.
        batch = _draft_block_forward(
            draft_token_num=6, batch_size=2, mark_draft_block=True
        )
        self.assertEqual(classify_forward(batch), (ForwardKind.DRAFT, 0))

    def test_dflash_draft_block_forward_without_the_flag_still_classifies_as_verify(
        self,
    ):
        # Regression guard for the "must not change DFlash" constraint:
        # DFlash's dflash_worker_v2.py builds this exact SpecInput shape via
        # the same shared make_draft_block_spec_info helper, but does not set
        # is_draft_block on it, so its classification is bit-for-bit
        # unchanged by this fix.
        batch = _draft_block_forward(
            draft_token_num=6, batch_size=2, mark_draft_block=False
        )
        self.assertEqual(classify_forward(batch), (ForwardKind.VERIFY, 12))

    def test_dspark_shaped_sequence_pushes_exactly_one_provisional_per_real_step(self):
        """Simulate DSpark's real per-step forward order: one internal
        draft-block forward (dspark_draft.py's DraftBlockProposer.propose),
        then one real target verify forward
        (dspark_verify.py's TargetVerifyExecutor), then one
        on_verify_complete_cpu -> commit_accept_to_hot_cache commit call
        (dspark_worker_v2.py). Before this fix, the draft-block forward was
        misclassified VERIFY and pushed a second, spurious provisional every
        step; with only one commit() call per step, the FIFO queue never
        drained and pairing free-ran out of phase after step 1 (see
        task-7-report.md, "The double-VERIFY interaction"). This asserts the
        queue drains back to empty every step, and that
        tokens_since_boundary tracks the running sum of accepted tokens
        exactly -- proof the drafted-token contribution cancels out cleanly
        instead of leaking across steps.
        """
        clock = ResidencyBoundaryClock(1_000_000, 0)
        draft_token_num = 4
        total_accepted = 0
        for step in range(6):
            self.assertEqual(len(clock._provisional), 0, f"step {step} start")

            draft_block = _draft_block_forward(draft_token_num, mark_draft_block=True)
            self.assertEqual(classify_forward(draft_block), (ForwardKind.DRAFT, 0))
            self.assertIsNone(_observe(clock, draft_block))
            self.assertEqual(
                len(clock._provisional), 0, f"step {step} after draft-block"
            )

            verify = _verify(draft_token_num)
            self.assertEqual(
                classify_forward(verify), (ForwardKind.VERIFY, draft_token_num)
            )
            self.assertIsNone(_observe(clock, verify))
            self.assertEqual(len(clock._provisional), 1, f"step {step} after verify")

            accepted = 2 + (step % 3)  # varies so a wrong pairing would show up
            total_accepted += accepted
            clock.commit(accepted)
            self.assertEqual(len(clock._provisional), 0, f"step {step} after commit")
            self.assertEqual(clock.tokens_since_boundary, total_accepted)

    def test_minimum_residence_counts_only_target_forwards(self):
        clock = ResidencyBoundaryClock(16, 0)
        for _ in range(5):
            for _ in range(3):
                _observe(clock, _draft_decode())
            _observe(clock, _verify())
            _observe(clock, _draft_extend())
            clock.commit(3)

        self.assertEqual(clock.forwards, 5)

    def test_boundary_cadence_per_committed_token_ignores_num_steps(self):
        schedules = {}
        for num_steps in (2, 3, 5):
            clock = ResidencyBoundaryClock(16, 2)
            boundaries = []
            for cycle in range(12):
                for _ in range(num_steps):
                    self.assertIsNone(_observe(clock, _draft_decode()))
                boundary = _observe(clock, _verify(num_steps + 1))
                if boundary is not None:
                    boundaries.append((cycle, boundary))
                self.assertIsNone(_observe(clock, _draft_extend()))
                clock.commit(3)
            schedules[num_steps] = boundaries
            self.assertEqual(
                sum(tokens for _, tokens in boundaries) + clock.tokens_since_boundary,
                12 * 3,
            )

        expected = [(1, 3)] + [(cycle, 6) for cycle in range(3, 12, 2)]
        self.assertEqual(schedules, {steps: expected for steps in (2, 3, 5)})

    def test_non_speculative_boundaries_match_the_legacy_observer(self):
        for seed in range(40):
            rng = random.Random(seed)
            prefill_tokens = rng.randint(1, 32)
            decode_forwards = rng.choice((0, 1, 2, 3, 8))
            dynamic = rng.random() < 0.8
            clock = ResidencyBoundaryClock(
                prefill_tokens, decode_forwards, enabled=dynamic
            )
            legacy = _LegacyBoundaryClock(prefill_tokens, decode_forwards, dynamic)
            for step in range(300):
                choice = rng.random()
                if choice < 0.15:
                    batch = _batch(ForwardMode.EXTEND, tokens=rng.randint(0, 40))
                elif choice < 0.25:
                    batch = _batch(ForwardMode.IDLE, batch_size=0)
                else:
                    batch = _batch(ForwardMode.DECODE, batch_size=rng.randint(1, 3))
                with self.subTest(seed=seed, step=step):
                    self.assertEqual(_observe(clock, batch), legacy.observe(batch))
                    self.assertEqual(clock.forwards, legacy.forwards)


if __name__ == "__main__":
    unittest.main()
