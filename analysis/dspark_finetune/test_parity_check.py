import math

import pytest
import torch
from parity_check import (
    argmax_matches,
    confidence_difference,
    evaluate_bars,
    full_distance,
    summarize,
    topk_distance,
)


def _logits(*rows):
    return torch.log(torch.tensor([list(rows)], dtype=torch.float64))


def _results(comparisons):
    return {bar["name"]: bar["result"] for bar in evaluate_bars(comparisons)}


def test_topk_distance_counts_the_rest_of_the_vocabulary():
    step_logits = _logits([0.5, 0.3, 0.1, 0.1], [0.5, 0.3, 0.1, 0.1])
    topk_ids = torch.tensor([[[1, 0], [0, 1]]], dtype=torch.int32)
    topk_probs = torch.tensor([[[0.6, 0.2], [0.5, 0.2]]], dtype=torch.float64)

    distance = topk_distance(
        step_logits=step_logits, topk_ids=topk_ids, topk_probs=topk_probs
    )

    # Without the rest bucket the second position would read 0.05.
    assert distance.tolist()[0] == pytest.approx([0.3, 0.1])


def test_full_distance_compares_both_softmaxes():
    step_logits = _logits([0.5, 0.3, 0.1, 0.1])
    served_logits = torch.full((1, 1, 4), 7.0)

    distance = full_distance(step_logits=step_logits, served_logits=served_logits)

    assert distance.item() == pytest.approx(0.3)


def test_argmax_and_confidence_values():
    step_logits = _logits([0.5, 0.3, 0.2], [0.2, 0.3, 0.5])
    topk_ids = torch.tensor([[[0, 1], [1, 2]]], dtype=torch.int32)

    assert argmax_matches(step_logits=step_logits, topk_ids=topk_ids).tolist() == [
        [True, False]
    ]
    assert confidence_difference(
        confidence=torch.tensor([[0.25, 0.75]]), served=torch.tensor([[0.5, 0.5]])
    ).tolist() == [[0.25, 0.25]]


def test_summary_interpolates_the_percentile_and_splits_positions():
    summary = summarize(torch.tensor([[0.0, 1.0], [2.0, 3.0]]))

    assert summary["count"] == 4
    assert summary["mean"] == pytest.approx(1.5)
    assert summary["p99"] == pytest.approx(2.97)
    assert [p["mean"] for p in summary["per_position"]] == pytest.approx([1.0, 2.0])
    assert [p["p99"] for p in summary["per_position"]] == pytest.approx([1.98, 2.98])


@pytest.mark.parametrize(
    "comparison, name, limit",
    [
        ("topk_distance", "topk_distance_mean", 0.02),
        ("topk_distance", "topk_distance_p99", 0.10),
        ("full_distance", "full_distance_mean", 0.02),
        ("full_distance", "full_distance_p99", 0.10),
        ("confidence_difference", "confidence_difference_mean", 0.02),
        ("confidence_difference", "confidence_difference_p99", 0.10),
    ],
)
def test_a_ceiling_passes_at_its_limit_and_fails_just_past_it(comparison, name, limit):
    at_limit = torch.full((2, 2), limit, dtype=torch.float64)
    past = torch.full((2, 2), math.nextafter(limit, 1.0), dtype=torch.float64)

    assert _results({comparison: at_limit})[name] == "passed"
    assert _results({comparison: past})[name] == "failed"


def test_the_argmax_rate_is_a_floor():
    matches = torch.ones((500, 2), dtype=torch.bool)
    matches[:20, 0] = False
    assert _results({"argmax_matches": matches})["argmax_match_rate"] == "passed"

    matches[20, 0] = False
    assert _results({"argmax_matches": matches})["argmax_match_rate"] == "failed"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_one_non_finite_value_fails_its_bars(bad):
    # One value in 1000 lies above the 99th percentile, which alone would stay finite.
    values = torch.zeros((500, 2), dtype=torch.float64)
    values[0, 0] = bad

    results = _results({"full_distance": values})

    assert results["full_distance_mean"] == "failed"
    assert results["full_distance_p99"] == "failed"


@pytest.mark.parametrize("comparisons", [{}, {"topk_distance": torch.empty((0, 6))}])
def test_no_data_is_not_evaluated(comparisons):
    bars = evaluate_bars(comparisons)

    assert {bar["result"] for bar in bars} == {"not evaluated"}
    assert {(bar["value"], bar["count"]) for bar in bars} == {(None, 0)}
