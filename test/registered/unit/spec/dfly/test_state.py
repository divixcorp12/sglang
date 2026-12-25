"""Unit tests for srt/speculative/dfly_components/dfly_state.py"""

import unittest

import torch

from sglang.srt.speculative.dfly_components.dfly_state import DFlyRequestState
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_ROWS = 4
HIDDEN_SIZE = 8
NUM_PAIRED_LAYERS = 3
TOPK_WIDTH = 128
NUM_VERIFY_ROWS = 12


def build_state() -> DFlyRequestState:
    return DFlyRequestState(
        num_rows=NUM_ROWS,
        hidden_size=HIDDEN_SIZE,
        num_paired_layers=NUM_PAIRED_LAYERS,
        topk_width=TOPK_WIDTH,
        hidden_dtype=torch.float32,
        device=torch.device("cpu"),
    )


class VerifyScratch:
    """Verify outputs whose values name their step, layer, verify row and column."""

    def __init__(self, *, step: int) -> None:
        verify_rows = torch.arange(NUM_VERIFY_ROWS)
        layers = torch.arange(NUM_PAIRED_LAYERS)
        self.target_hidden = (
            step * 100_000
            + verify_rows[:, None] * 100
            + torch.arange(HIDDEN_SIZE)[None, :]
        ).float()
        self.topk = (
            step * 1_000_000
            + layers[:, None, None] * 100_000
            + verify_rows[None, :, None] * 1000
            + torch.arange(TOPK_WIDTH)[None, None, :]
        ).int()
        # Within [1, TOPK_WIDTH] and distinct per step, layer and verify row.
        self.topk_lens = (
            1
            + (step % 2) * 36
            + layers[:, None] * NUM_VERIFY_ROWS
            + verify_rows[None, :]
        ).int()

    def publish(
        self,
        state: DFlyRequestState,
        *,
        rows: list[int],
        request_ids: list[str],
        anchors: list[int],
        new_anchors: list[int],
        capture_rows: list[int],
    ) -> list[bool]:
        return state.publish(
            rows=rows,
            request_ids=request_ids,
            anchors=anchors,
            new_anchors=new_anchors,
            capture_rows=capture_rows,
            target_hidden=self.target_hidden,
            topk=self.topk,
            topk_lens=self.topk_lens,
        )


class TestDFlyRequestState(CustomTestCase):
    def assert_row_holds(
        self, state: DFlyRequestState, *, row: int, step: int, capture_row: int
    ) -> None:
        expected = VerifyScratch(step=step)
        torch.testing.assert_close(
            state.target_hidden[row],
            expected.target_hidden[capture_row],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(state.topk[:, row], expected.topk[:, capture_row])
        torch.testing.assert_close(
            state.topk_lens[:, row], expected.topk_lens[:, capture_row]
        )

    def commit(
        self,
        state: DFlyRequestState,
        *,
        row: int,
        request_id: str,
        anchor: int,
        new_anchor: int,
        step: int,
        capture_row: int,
    ) -> list[bool]:
        state.claim(rows=[row], request_ids=[request_id], anchors=[anchor])
        return VerifyScratch(step=step).publish(
            state,
            rows=[row],
            request_ids=[request_id],
            anchors=[anchor],
            new_anchors=[new_anchor],
            capture_rows=[capture_row],
        )

    def claim_one(
        self, state: DFlyRequestState, *, row: int, request_id: str, anchor: int
    ) -> bool:
        (live,) = state.claim(rows=[row], request_ids=[request_id], anchors=[anchor])
        return live

    def test_first_step_is_warm_up_and_publish_makes_the_new_anchor_live(self):
        state = build_state()
        self.assertFalse(self.claim_one(state, row=1, request_id="a", anchor=10))
        published = VerifyScratch(step=1).publish(
            state,
            rows=[1],
            request_ids=["a"],
            anchors=[10],
            new_anchors=[13],
            capture_rows=[2],
        )
        self.assertEqual(published, [True])
        self.assertTrue(self.claim_one(state, row=1, request_id="a", anchor=13))
        self.assert_row_holds(state, row=1, step=1, capture_row=2)

    def test_other_request_or_other_anchor_invalidates_the_row(self):
        for request_id, anchor in (("b", 13), ("a", 12), ("a", 14)):
            with self.subTest(request_id=request_id, anchor=anchor):
                state = build_state()
                self.commit(
                    state,
                    row=0,
                    request_id="a",
                    anchor=10,
                    new_anchor=13,
                    step=1,
                    capture_row=2,
                )
                self.assertFalse(
                    self.claim_one(
                        state, row=0, request_id=request_id, anchor=anchor
                    )
                )
                self.assertFalse(
                    self.claim_one(state, row=0, request_id="a", anchor=13)
                )

    def test_state_survives_a_step_that_published_nothing(self):
        state = build_state()
        self.commit(
            state,
            row=0,
            request_id="a",
            anchor=10,
            new_anchor=13,
            step=1,
            capture_row=2,
        )
        self.assertTrue(self.claim_one(state, row=0, request_id="a", anchor=13))
        self.assertTrue(self.claim_one(state, row=0, request_id="a", anchor=13))
        self.assert_row_holds(state, row=0, step=1, capture_row=2)

    def test_permuted_batch_keeps_each_request_with_its_own_verify_row(self):
        state = build_state()
        state.claim(rows=[2, 0], request_ids=["a", "b"], anchors=[10, 20])
        VerifyScratch(step=1).publish(
            state,
            rows=[2, 0],
            request_ids=["a", "b"],
            anchors=[10, 20],
            new_anchors=[13, 25],
            # Entry 0 accepted two drafts, entry 1 four, of six verify rows each.
            capture_rows=[2, 10],
        )
        self.assertEqual(
            state.claim(rows=[0, 2], request_ids=["b", "a"], anchors=[25, 13]),
            [True, True],
        )
        self.assert_row_holds(state, row=2, step=1, capture_row=2)
        self.assert_row_holds(state, row=0, step=1, capture_row=10)

        VerifyScratch(step=2).publish(
            state,
            rows=[0, 2],
            request_ids=["b", "a"],
            anchors=[25, 13],
            new_anchors=[26, 19],
            capture_rows=[0, 11],
        )
        self.assert_row_holds(state, row=0, step=2, capture_row=0)
        self.assert_row_holds(state, row=2, step=2, capture_row=11)

    def test_mixed_batch_reports_warm_up_and_live_rows_separately(self):
        state = build_state()
        for row, request_id, capture_row in ((0, "a", 1), (3, "c", 9)):
            self.commit(
                state,
                row=row,
                request_id=request_id,
                anchor=10,
                new_anchor=13,
                step=1,
                capture_row=capture_row,
            )
        self.assertEqual(
            state.claim(
                rows=[0, 1, 3], request_ids=["a", "new", "c"], anchors=[13, 13, 13]
            ),
            [True, False, True],
        )
        self.assert_row_holds(state, row=0, step=1, capture_row=1)
        self.assert_row_holds(state, row=3, step=1, capture_row=9)

    def test_saved_state_does_not_alias_verify_scratch(self):
        state = build_state()
        scratch = VerifyScratch(step=1)
        state.claim(rows=[1], request_ids=["a"], anchors=[10])
        scratch.publish(
            state,
            rows=[1],
            request_ids=["a"],
            anchors=[10],
            new_anchors=[11],
            capture_rows=[0],
        )
        scratch.target_hidden.fill_(-1.0)
        scratch.topk.fill_(-1)
        scratch.topk_lens.fill_(-1)
        self.assert_row_holds(state, row=1, step=1, capture_row=0)

    def test_completion_after_finish_or_abort_publishes_nothing(self):
        state = build_state()
        self.commit(
            state,
            row=2,
            request_id="a",
            anchor=10,
            new_anchor=13,
            step=1,
            capture_row=2,
        )
        self.assertTrue(self.claim_one(state, row=2, request_id="a", anchor=13))
        state.note_request_finished(request_id="a")
        published = VerifyScratch(step=2).publish(
            state,
            rows=[2],
            request_ids=["a"],
            anchors=[13],
            new_anchors=[15],
            capture_rows=[1],
        )
        self.assertEqual(published, [False])
        for anchor in (13, 15):
            with self.subTest(anchor=anchor):
                self.assertFalse(
                    self.claim_one(state, row=2, request_id="a", anchor=anchor)
                )

    def test_old_completion_cannot_overwrite_a_recycled_row(self):
        state = build_state()
        state.claim(rows=[2], request_ids=["a"], anchors=[10])
        state.note_request_finished(request_id="a")
        self.commit(
            state,
            row=2,
            request_id="b",
            anchor=10,
            new_anchor=13,
            step=1,
            capture_row=2,
        )
        published = VerifyScratch(step=2).publish(
            state,
            rows=[2],
            request_ids=["a"],
            anchors=[10],
            new_anchors=[13],
            capture_rows=[5],
        )
        self.assertEqual(published, [False])
        self.assertTrue(self.claim_one(state, row=2, request_id="b", anchor=13))
        self.assert_row_holds(state, row=2, step=1, capture_row=2)

    def test_late_finish_does_not_clear_the_rows_next_owner(self):
        state = build_state()
        self.commit(
            state,
            row=2,
            request_id="a",
            anchor=10,
            new_anchor=13,
            step=1,
            capture_row=2,
        )
        self.commit(
            state,
            row=2,
            request_id="b",
            anchor=30,
            new_anchor=31,
            step=2,
            capture_row=0,
        )
        state.note_request_finished(request_id="a")
        self.assertTrue(self.claim_one(state, row=2, request_id="b", anchor=31))
        self.assert_row_holds(state, row=2, step=2, capture_row=0)

    def test_repeated_completion_of_an_earlier_step_is_dropped(self):
        state = build_state()
        self.commit(
            state,
            row=0,
            request_id="a",
            anchor=10,
            new_anchor=13,
            step=1,
            capture_row=2,
        )
        self.assertTrue(self.claim_one(state, row=0, request_id="a", anchor=13))
        published = VerifyScratch(step=2).publish(
            state,
            rows=[0],
            request_ids=["a"],
            anchors=[10],
            new_anchors=[13],
            capture_rows=[4],
        )
        self.assertEqual(published, [False])
        self.assert_row_holds(state, row=0, step=1, capture_row=2)

    def test_finished_entry_does_not_block_the_rest_of_its_batch(self):
        state = build_state()
        state.claim(rows=[0, 1], request_ids=["a", "b"], anchors=[10, 20])
        state.note_request_finished(request_id="a")
        published = VerifyScratch(step=1).publish(
            state,
            rows=[0, 1],
            request_ids=["a", "b"],
            anchors=[10, 20],
            new_anchors=[13, 22],
            capture_rows=[2, 7],
        )
        self.assertEqual(published, [False, True])
        self.assertEqual(
            state.claim(rows=[0, 1], request_ids=["a", "b"], anchors=[13, 22]),
            [False, True],
        )
        self.assert_row_holds(state, row=1, step=1, capture_row=7)


if __name__ == "__main__":
    unittest.main()
