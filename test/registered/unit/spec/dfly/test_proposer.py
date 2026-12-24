"""Unit tests for srt/speculative/dfly_components/dfly_proposer.py

The draft model and the context read are fakes; the request state, the draft
parameters and the accept rule are real.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.dfly_components.dfly_proposer import DFlyBlockProposer
from sglang.srt.speculative.dfly_components.dfly_state import DFlyRequestState
from sglang.srt.speculative.dspark_components.dspark_verify import (
    accept_draft_tokens,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BLOCK_SIZE = 6
NUM_DRAFTS = BLOCK_SIZE - 1
MASK_TOKEN_ID = 250
VOCAB_SIZE = 256
CONTEXT_LEN = 100
NUM_ROWS = 64
HIDDEN_SIZE = 4
NUM_LAYERS = 3
TOPK_WIDTH = 8
CPU = torch.device("cpu")


def peaked_logits(bonus_tokens: torch.Tensor, slot: int) -> torch.Tensor:
    logits = torch.zeros((len(bonus_tokens), VOCAB_SIZE))
    logits.scatter_(1, ((bonus_tokens + slot) % VOCAB_SIZE)[:, None], 1000.0)
    return logits


class FakeDraftModel:
    block_size = BLOCK_SIZE
    mask_token_id = MASK_TOKEN_ID

    def __init__(self, logits_fn=peaked_logits):
        self.logits_fn = logits_fn
        self.calls = []

    def draft_block(
        self,
        bonus_tokens,
        target_hidden,
        anchors,
        context_keys,
        context_mask,
        sample_fn,
    ):
        self.calls.append(
            SimpleNamespace(
                bonus_tokens=bonus_tokens.clone(),
                target_hidden=target_hidden.clone(),
                anchors=anchors.clone(),
                context_keys=context_keys.clone(),
            )
        )
        tokens, logits = [], []
        for slot in range(1, BLOCK_SIZE):
            logits.append(self.logits_fn(bonus_tokens, slot))
            tokens.append(sample_fn(logits=logits[-1], slot=slot))
        return torch.stack(tokens, dim=1), torch.stack(logits, dim=1)


class FakeContextReader:
    """Keys name the request pool row they were read for."""

    def __init__(self):
        self.calls = []

    def __call__(self, req_pool_indices, anchors, topk, topk_lens):
        self.calls.append(
            SimpleNamespace(
                rows=req_pool_indices.tolist(),
                anchors=anchors.tolist(),
                topk=topk.clone(),
                topk_lens=topk_lens.clone(),
            )
        )
        bs = len(req_pool_indices)
        keys = req_pool_indices.float().view(bs, 1, 1, 1).expand(bs, NUM_LAYERS, 2, 2)
        return keys.clone(), torch.ones((bs, NUM_LAYERS, 2), dtype=torch.bool)


class ProposerTestCase(CustomTestCase):
    def setUp(self):
        self.state = DFlyRequestState(
            num_rows=NUM_ROWS,
            hidden_size=HIDDEN_SIZE,
            num_paired_layers=NUM_LAYERS,
            topk_width=TOPK_WIDTH,
            hidden_dtype=torch.float32,
            device=CPU,
        )
        self.draft_model = FakeDraftModel()
        self.reader = FakeContextReader()

    def save(self, *, row: int, rid: str, anchor: int, marker: int) -> None:
        claim = dict(rows=[row], request_ids=[rid], anchors=[anchor - 1])
        self.state.claim(**claim)
        self.state.publish(
            **claim,
            new_anchors=[anchor],
            capture_rows=[0],
            target_hidden=torch.full((1, HIDDEN_SIZE), float(marker)),
            topk=torch.full((NUM_LAYERS, 1, TOPK_WIDTH), marker, dtype=torch.int32),
            topk_lens=torch.full((NUM_LAYERS, 1), marker % 8 + 1, dtype=torch.int32),
        )

    def propose(self, entries, *, sampling_info=None):
        """``entries`` are ``(rid, row, anchor, bonus)``."""
        rids, rows, anchors, bonus_tokens = zip(*entries)
        batch = SimpleNamespace(
            reqs=[SimpleNamespace(rid=rid) for rid in rids],
            req_pool_indices=torch.tensor(rows),
            req_pool_indices_cpu=torch.tensor(rows),
            seq_lens=torch.tensor(anchors),
            seq_lens_cpu=torch.tensor(anchors),
        )
        proposer = DFlyBlockProposer(
            draft_model=self.draft_model,
            state=self.state,
            gather_context=self.reader,
            context_len=CONTEXT_LEN,
            random_seed=7,
            device=CPU,
        )
        return proposer.propose(
            batch=batch,
            draft_input=SimpleNamespace(bonus_tokens=torch.tensor(bonus_tokens)),
            verify_window=SimpleNamespace(),
            bs=len(entries),
            device=CPU,
            sampling_info=sampling_info,
        )

    def expected_drafts(self, bonus: int) -> list[int]:
        return [bonus + slot for slot in range(1, BLOCK_SIZE)]

    def assert_drafts(self, proposal, expected: list[list[int]]) -> None:
        self.assertEqual(proposal.draft_block.draft_tokens.tolist(), expected)

    def accept(self, proposal, target_tokens: torch.Tensor):
        """Greedy accept of ``[bs, BLOCK_SIZE]`` target predictions."""
        candidates = torch.cat(
            [proposal.draft_block_ids[:, :1], proposal.draft_block.draft_tokens], dim=1
        )
        target_logits = torch.nn.functional.one_hot(
            target_tokens.reshape(-1), VOCAB_SIZE
        ).float()
        correct_len, bonus, _ = accept_draft_tokens(
            candidates=candidates,
            target_logits=target_logits,
            draft_block=proposal.draft_block,
            sampling_info=None,
            draft_input=None,
            gamma=NUM_DRAFTS,
            verify_num_draft_tokens=BLOCK_SIZE,
            cutoff_verify_lens=proposal.verify_lens,
        )
        return correct_len.tolist(), bonus.tolist()


class TestRowLiveness(ProposerTestCase):
    def test_live_rows_draft_from_their_own_saved_state(self):
        self.save(row=3, rid="a", anchor=10, marker=21)
        self.save(row=1, rid="b", anchor=30, marker=42)

        proposal = self.propose([("a", 3, 10, 5), ("b", 1, 30, 60)])

        self.assert_drafts(
            proposal, [self.expected_drafts(5), self.expected_drafts(60)]
        )
        self.assertEqual(proposal.draft_block_ids[:, 0].tolist(), [5, 60])
        self.assertIsNone(proposal.confidence)
        self.assertFalse(proposal.folded)
        (call,) = self.draft_model.calls
        self.assertEqual(call.bonus_tokens.tolist(), [5, 60])
        self.assertEqual(call.anchors.tolist(), [10, 30])
        self.assertEqual(call.target_hidden[:, 0].tolist(), [21.0, 42.0])
        self.assertEqual(call.context_keys[:, 0, 0, 0].tolist(), [3.0, 1.0])
        (read,) = self.reader.calls
        self.assertEqual(read.rows, [3, 1])
        self.assertEqual(read.anchors, [10, 30])
        self.assertEqual(read.topk[:, :, 0].tolist(), [[21, 42]] * NUM_LAYERS)
        self.assertEqual(
            read.topk_lens.tolist(), [[21 % 8 + 1, 42 % 8 + 1]] * NUM_LAYERS
        )

    def test_first_stale_and_reused_rows_are_masked_beside_a_live_one(self):
        self.save(row=0, rid="live", anchor=10, marker=1)
        self.save(row=1, rid="stale", anchor=10, marker=2)
        self.save(row=2, rid="previous-owner", anchor=10, marker=3)

        proposal = self.propose(
            [
                ("first", 3, 10, 5),
                ("live", 0, 10, 20),
                ("stale", 1, 11, 40),
                ("new-owner", 2, 10, 60),
            ]
        )

        masked = [MASK_TOKEN_ID] * NUM_DRAFTS
        self.assert_drafts(
            proposal, [masked, self.expected_drafts(20), masked, masked]
        )
        self.assertTrue(torch.isfinite(proposal.draft_block.corrected_logits).all())
        self.assertEqual(
            proposal.draft_block.corrected_logits.shape, (4, NUM_DRAFTS, VOCAB_SIZE)
        )
        self.assertEqual(self.state.anchor[[1, 2]].tolist(), [-1, -1])

    def test_block_reaching_past_the_context_length_is_warm_up(self):
        fits = CONTEXT_LEN - BLOCK_SIZE
        self.save(row=0, rid="fits", anchor=fits, marker=1)
        self.save(row=1, rid="overruns", anchor=fits + 1, marker=2)

        proposal = self.propose([("fits", 0, fits, 5), ("overruns", 1, fits + 1, 20)])

        self.assert_drafts(
            proposal, [self.expected_drafts(5), [MASK_TOKEN_ID] * NUM_DRAFTS]
        )


class TestWarmUpAcceptance(ProposerTestCase):
    def test_matching_mask_tokens_are_not_accepted(self):
        self.save(row=0, rid="live", anchor=10, marker=1)
        proposal = self.propose([("first", 1, 10, 5), ("live", 0, 10, 20)])
        target_tokens = torch.tensor(
            [
                [MASK_TOKEN_ID] * BLOCK_SIZE,
                self.expected_drafts(20) + [99],
            ]
        )

        correct_len, bonus = self.accept(proposal, target_tokens)

        self.assertEqual(correct_len, [0, NUM_DRAFTS])
        self.assertEqual(bonus, [MASK_TOKEN_ID, 99])


class TestSlotSampling(ProposerTestCase):
    def test_greedy_rows_take_the_argmax_and_sampled_rows_draw(self):
        def two_way_logits(bonus_tokens, slot):
            logits = torch.full((len(bonus_tokens), VOCAB_SIZE), -1000.0)
            logits[:, 7] = 0.0
            logits[:, 9] = 0.0
            return logits

        self.draft_model = FakeDraftModel(two_way_logits)
        entries = [(f"r{row}", row, 10, 1) for row in range(NUM_ROWS)]
        for rid, row, anchor, _ in entries:
            self.save(row=row, rid=rid, anchor=anchor, marker=1)
        half = NUM_ROWS // 2
        sampling_info = SimpleNamespace(
            temperatures=torch.full((NUM_ROWS,), 0.6),
            top_ks=torch.tensor([1] * half + [50] * half),
        )

        proposal = self.propose(entries, sampling_info=sampling_info)

        drafts = proposal.draft_block.draft_tokens
        self.assertEqual(drafts[:half].unique().tolist(), [7])
        self.assertEqual(drafts[half:].unique().tolist(), [7, 9])
        block = proposal.draft_block
        self.assertEqual(block.greedy_mask.tolist(), [True] * half + [False] * half)
        torch.testing.assert_close(block.temperatures, torch.full((NUM_ROWS,), 0.6))
        # The accept's draft distribution comes from the unsampled logits.
        torch.testing.assert_close(
            block.corrected_logits[:, 0], two_way_logits(drafts[:, 0], 1)
        )


if __name__ == "__main__":
    unittest.main()
