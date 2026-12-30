import math

import pytest
import torch
from training_loss import (
    CE_WEIGHT,
    CONFIDENCE_WEIGHT,
    TV_WEIGHT,
    position_weights,
    training_loss,
)

VOCAB = 5
DRAFTER = [0.5, 0.2, 0.1, 0.1, 0.1]
# Per position: the recorded ids are 0 and 1, the rest holds the remaining mass.
TARGET = [[0.6, 0.3], [0.2, 0.2]]
# Position weights of two positions at decay 0.5, mean 1.
W0, W1 = 4 / 3, 2 / 3


def _batch():
    """Two rows of two positions; row 1's second position is masked and padded."""
    target = torch.tensor([TARGET, TARGET], dtype=torch.float64)
    return {
        "step_logits": torch.tensor(DRAFTER, dtype=torch.float64).log().repeat(2, 2, 1),
        "raw_confidence": torch.tensor([[0.4, -0.6], [1.2, 9.0]], dtype=torch.float64),
        # Token 3 is outside the recorded ids.
        "committed_tokens": torch.tensor([[0, 3], [1, -1]]),
        "sts_temperatures": torch.tensor([[2.0, 1.0], [0.5, 1.0]], dtype=torch.float64),
        "has_sts": torch.tensor([True, True]),
        "target_ids": torch.tensor([0, 1]).repeat(2, 2, 1),
        # The offset checks that the log-sum-exp is what normalises the logits.
        "target_logits": target.log() + 3.0,
        "target_logsumexp": torch.full((2, 2), 3.0, dtype=torch.float64),
        "mask": torch.tensor([[True, True], [True, False]]),
        "temperatures": torch.tensor([1.0, 0.5], dtype=torch.float64),
        "position_decay": 0.5,
    }


def _bce(raw, label):
    p = 1 / (1 + math.exp(-raw))
    return -(label * math.log(p) + (1 - label) * math.log(1 - p))


# Row 0 at temperature 1; row 1 at 0.5, where the target and the drafter are their squares, renormalised.
LABEL_00 = min(2 / 3, 0.5) + min(1 / 3, 0.2)
LABEL_01 = min(0.5, 0.5) + min(0.5, 0.2)
LABEL_10 = min(0.8, 0.25 / 0.32) + min(0.2, 0.04 / 0.32)


def test_position_weights_decay_and_average_one():
    weights = position_weights(block_size=2, decay=0.5)
    assert weights.tolist() == pytest.approx([W0, W1])
    assert position_weights(block_size=5, decay=0.8).mean().item() == pytest.approx(1.0)


def test_each_term_equals_the_hand_computed_value():
    terms = training_loss(**_batch())
    cross_entropy = (W0 * -math.log(0.5) + W1 * -math.log(0.3) + W0 * -math.log(0.2)) / 3
    # Position 0: |0.5 - 0.6| + |0.2 - 0.3| + |0.3 - 0.1|; position 1: |0.5 - 0.2| + 0 + |0.3 - 0.6|.
    total_variation = (W0 * 0.2 + W1 * 0.3 + W0 * 0.2) / 3
    confidence = (W0 * _bce(0.4 / 2.0, LABEL_00) + W1 * _bce(-0.6, LABEL_01) + W0 * _bce(1.2 / 0.5, LABEL_10)) / 3
    assert terms.cross_entropy.item() == pytest.approx(cross_entropy)
    assert terms.total_variation.item() == pytest.approx(total_variation)
    assert terms.confidence.item() == pytest.approx(confidence)
    assert (CE_WEIGHT, TV_WEIGHT, CONFIDENCE_WEIGHT) == (0.1, 0.9, 1.0)
    assert terms.total.item() == pytest.approx(0.1 * cross_entropy + 0.9 * total_variation + confidence)


def test_doubling_tv_weight_scales_only_the_tv_gradient():
    batch = _batch()
    logits = batch["step_logits"].requires_grad_()
    confidence = batch["raw_confidence"].requires_grad_()
    default = training_loss(**batch)
    doubled = training_loss(**batch, tv_weight=1.8)
    without = training_loss(**batch, tv_weight=0.0)

    torch.testing.assert_close(doubled[1:], default[1:])
    torch.testing.assert_close(doubled.total - default.total, 0.9 * default.total_variation)
    torch.testing.assert_close(without.total, 0.1 * default.cross_entropy + default.confidence)
    base_grad, base_conf = torch.autograd.grad(without.total, (logits, confidence))
    grad, conf = torch.autograd.grad(default.total, (logits, confidence))
    high_grad, high_conf = torch.autograd.grad(doubled.total, (logits, confidence))
    assert torch.count_nonzero(grad - base_grad) > 0
    torch.testing.assert_close(high_grad - base_grad, 2 * (grad - base_grad))
    torch.testing.assert_close(high_conf, conf)
    torch.testing.assert_close(high_conf, base_conf)
    assert torch.count_nonzero(high_grad[~batch["mask"]]) == 0


def test_a_committed_token_outside_the_recorded_ids_uses_the_bucket():
    batch = _batch()
    batch["mask"] = torch.tensor([[False, True], [False, False]])
    terms = training_loss(**batch)
    assert terms.cross_entropy.item() == pytest.approx(W1 * -math.log(0.3))


def test_ids_covering_the_vocabulary_give_a_zero_bucket_and_finite_gradients():
    step_logits = torch.tensor([[[0.5, 0.3, 0.2]]]).log().requires_grad_(True)
    raw_confidence = torch.zeros(1, 1, requires_grad=True)
    terms = training_loss(
        step_logits=step_logits,
        raw_confidence=raw_confidence,
        committed_tokens=torch.tensor([[2]]),
        sts_temperatures=torch.ones(1, 1),
        has_sts=torch.tensor([True]),
        target_ids=torch.tensor([[[0, 1, 2]]]),
        target_logits=torch.tensor([[[0.2, 0.3, 0.5]]]).log(),
        target_logsumexp=torch.zeros(1, 1),
        mask=torch.tensor([[True]]),
        temperatures=torch.ones(1),
        position_decay=0.8,
    )
    assert terms.total_variation.item() == pytest.approx(0.3)
    assert terms.cross_entropy.item() == pytest.approx(-math.log(0.2))
    terms.total.backward()
    assert torch.isfinite(step_logits.grad).all()
    assert torch.isfinite(raw_confidence.grad).all()


def test_rows_without_sts_temperatures_add_nothing_to_the_confidence_term():
    batch = _batch()
    batch["has_sts"] = torch.tensor([True, False])
    batch["sts_temperatures"][1] = 0.0
    terms = training_loss(**batch)
    confidence = (W0 * _bce(0.2, LABEL_00) + W1 * _bce(-0.6, LABEL_01)) / 2
    assert terms.confidence.item() == pytest.approx(confidence)
    assert terms.cross_entropy.item() == pytest.approx(training_loss(**_batch()).cross_entropy.item())


def test_a_batch_without_sts_temperatures_has_no_confidence_term():
    batch = _batch()
    batch["has_sts"] = torch.tensor([False, False])
    batch["sts_temperatures"][:] = float("nan")
    raw_confidence = batch["raw_confidence"].requires_grad_(True)
    terms = training_loss(**batch)
    assert terms.confidence.item() == 0.0
    terms.total.backward()
    assert raw_confidence.grad is None or not raw_confidence.grad.any()


def test_the_confidence_label_carries_no_gradient_and_the_raw_output_does():
    batch = _batch()
    step_logits = batch["step_logits"].requires_grad_(True)
    raw_confidence = batch["raw_confidence"].requires_grad_(True)
    training_loss(**batch).confidence.backward()
    assert step_logits.grad is None or not step_logits.grad.any()
    assert raw_confidence.grad[batch["mask"]].abs().min() > 0


@pytest.mark.parametrize("padding", [0.0, float("inf"), float("-inf"), float("nan")])
def test_a_masked_position_never_reaches_the_terms_or_the_gradients(padding):
    batch = _batch()
    expected = training_loss(**batch)
    masked = ~batch["mask"]
    for name in ("step_logits", "raw_confidence", "sts_temperatures", "target_logits", "target_logsumexp"):
        batch[name][masked] = padding
    batch["target_ids"][masked] = -1
    step_logits = batch["step_logits"].requires_grad_(True)
    raw_confidence = batch["raw_confidence"].requires_grad_(True)
    terms = training_loss(**batch)
    assert terms.total.item() == pytest.approx(expected.total.item())
    terms.total.backward()
    assert torch.isfinite(step_logits.grad).all()
    assert torch.isfinite(raw_confidence.grad).all()
    assert not step_logits.grad[masked].any()
    assert not raw_confidence.grad[masked].any()
