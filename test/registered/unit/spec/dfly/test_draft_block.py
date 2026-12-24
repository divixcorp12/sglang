"""The DFly2 backbone and slot-by-slot draft loop against the test-local reference."""

import unittest

import model_reference as ref
import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BATCH = 2
TOKENS = torch.tensor([[3, 7, 1, 9, 4], [11, 2, 15, 0, 8]])


class _Scripted:
    """Returns predetermined draft tokens and records the slots it was asked for."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.slots = []

    def __call__(self, *, logits, slot):
        self.slots.append(slot)
        return self.tokens[:, slot - 1]


class TestDFlyDraftBlock(CustomTestCase):
    def setUp(self):
        self.model, self.weights, self.experts = ref.build_model()
        generator = torch.Generator().manual_seed(1)
        self.embeddings = torch.randn(ref.VOCAB, ref.HIDDEN, generator=generator)
        self.head = torch.randn(ref.VOCAB, ref.HIDDEN, generator=generator)
        lm_head = nn.Linear(ref.HIDDEN, ref.VOCAB, bias=False)
        lm_head.weight.data = self.head.clone()
        self.shared = (nn.Embedding.from_pretrained(self.embeddings), lm_head)
        self.bonus = torch.tensor([5, 13])
        self.target_hidden = torch.randn(BATCH, ref.HIDDEN, generator=generator)
        self.anchors = torch.tensor([200, 70001])
        self.keys, self.mask = ref.random_context(generator, BATCH)

    def _draft(self, tokens):
        self.model.attach_shared_modules(*self.shared)
        sample_fn = _Scripted(tokens)
        drafts, logits = self.model.draft_block(
            self.bonus,
            self.target_hidden,
            self.anchors,
            self.keys,
            self.mask,
            sample_fn,
        )
        return drafts, logits, sample_fn.slots

    def test_backbone(self):
        """Turns red on a causal block mask, a wrong initial or carried pre-mix, a
        layer reading another layer's context, or a missing final norm."""
        block = torch.randn(
            BATCH, ref.BLOCK, ref.HIDDEN, generator=torch.Generator().manual_seed(2)
        )
        positions = self.anchors[:, None] + torch.arange(ref.BLOCK)
        ref.assert_close(
            self,
            "backbone",
            self.model.backbone(block, positions, self.keys, self.mask),
            ref.backbone(
                self.weights, self.experts, block, positions, self.keys, self.mask
            ),
            ref.COMPOSED_TOL,
        )

    def test_draft_loop(self):
        """Slot 0 only contributes its correction key: it is never sampled, and
        row k - 1 of the logits predicts position anchor + k."""
        drafts, logits, slots = self._draft(TOKENS)
        expected_drafts, expected_logits = ref.draft_block(
            self.weights,
            self.experts,
            embeddings=self.embeddings,
            lm_head=self.head,
            bonus_tokens=self.bonus,
            target_hidden=self.target_hidden,
            anchors=self.anchors,
            context_keys=self.keys,
            context_mask=self.mask,
            sample_fn=_Scripted(TOKENS),
        )
        self.assertEqual(slots, [1, 2, 3, 4, 5])
        self.assertEqual(drafts.tolist(), expected_drafts.tolist())
        ref.assert_close(
            self, "draft_logits", logits, expected_logits, ref.COMPOSED_TOL
        )

    def test_sampled_token_feeds_only_later_slots(self):
        """Turns red if a later slot takes the mask or a backbone embedding as its
        previous embedding instead of the preceding sample."""
        changed = TOKENS.clone()
        changed[:, 1] = (changed[:, 1] + 1) % ref.VOCAB
        _, base, _ = self._draft(TOKENS)
        _, other, _ = self._draft(changed)
        torch.testing.assert_close(other[:, :2], base[:, :2], rtol=0, atol=0)
        for row in range(BATCH):
            self.assertFalse(torch.allclose(other[row, 2], base[row, 2], atol=1e-3))


if __name__ == "__main__":
    unittest.main()
