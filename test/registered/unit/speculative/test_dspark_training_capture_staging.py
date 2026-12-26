"""The training capture's device half: the logit reductions and the reusable staging buffers."""

import numpy as np
import pytest
import torch

from sglang.srt.speculative.dspark_components import dspark_training_capture as capture
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

VOCAB = 64
TOP_K = 5


def _logits(*, shape, dtype):
    """Distinct values per row, exact in BF16, so that the top-K order has no ties."""
    generator = torch.Generator().manual_seed(0)
    rows = [
        torch.randperm(VOCAB, generator=generator) for _ in range(int(np.prod(shape)))
    ]
    return (torch.stack(rows).reshape(*shape, VOCAB) * 0.25 - 7).to(dtype)


def _ranked(values):
    order = torch.argsort(values, dim=-1, descending=True)[..., :TOP_K]
    return order, torch.gather(values, -1, order)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_target_reduction_matches_the_reference(dtype):
    logits = _logits(shape=(3,), dtype=dtype)
    before = logits.clone()

    reduced = capture.reduce_target_logits(logits=logits, top_k=TOP_K)

    wide = logits.double()
    ids, values = _ranked(wide)
    assert torch.equal(reduced["target_topk_ids"], ids.int())
    assert torch.equal(reduced["target_topk_logits"], values.float())
    torch.testing.assert_close(
        reduced["target_logsumexp"], wide.exp().sum(dim=-1).log().float()
    )
    assert torch.equal(logits, before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_draft_reduction_is_the_temperature_one_softmax_per_position(dtype):
    logits = _logits(shape=(1, 4), dtype=dtype)
    before = logits.clone()

    reduced = capture.reduce_draft_probs(corrected_logits=logits, top_k=TOP_K)

    wide = logits.double()
    ids, probs = _ranked(wide.exp() / wide.exp().sum(dim=-1, keepdim=True))
    assert torch.equal(reduced["draft_topk_ids"], ids.int())
    assert reduced["draft_topk_probs"].dtype == torch.float32
    torch.testing.assert_close(reduced["draft_topk_probs"], probs.float())
    assert torch.equal(logits, before)


def test_staged_values_do_not_follow_the_source():
    source = torch.arange(6, dtype=torch.int32).reshape(2, 3)

    staged = capture.StagingPool().stage({"ids": source})
    source.zero_()

    taken = staged.take()["ids"]
    assert taken.dtype == np.int32
    np.testing.assert_array_equal(taken, np.arange(6).reshape(2, 3))


def test_every_bf16_bit_pattern_survives():
    bits = np.arange(1 << 16, dtype=np.uint16).reshape(16, 4096)
    rows = torch.from_numpy(bits.copy()).view(torch.bfloat16)

    taken = capture.StagingPool().stage({"features": rows}).take()["features"]

    assert taken.dtype == np.uint16
    np.testing.assert_array_equal(taken, bits)


def test_in_flight_entries_keep_their_buffers_and_taken_ones_are_reused(monkeypatch):
    allocations = []
    empty = torch.empty

    def counted(*args, **kwargs):
        allocations.append(args)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", counted)
    pool = capture.StagingPool()

    first = pool.stage({"ids": torch.full((4,), 1)})
    second = pool.stage({"ids": torch.full((4,), 2)})
    assert len(allocations) == 2
    taken = first.take()["ids"]
    np.testing.assert_array_equal(second.take()["ids"], [2] * 4)

    pool.stage({"ids": torch.full((4,), 3)})
    pool.stage({"ids": torch.full((3,), 4)})
    assert len(allocations) == 2
    # A taken array is the caller's own, not a view of the reused buffer.
    np.testing.assert_array_equal(taken, [1] * 4)


def test_the_event_is_recorded_after_the_last_copy(monkeypatch):
    log = []

    class Event:
        def record(self):
            log.append("record")

        def synchronize(self):
            log.append("synchronize")

    copy_ = torch.Tensor.copy_

    def logged(destination, *args, **kwargs):
        log.append("copy")
        return copy_(destination, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", logged)

    staged = capture.StagingPool(new_event=Event).stage(
        {"a": torch.zeros(2), "b": torch.ones(3)}
    )
    assert log == ["copy", "copy", "record"]
    staged.take()
    assert log == ["copy", "copy", "record", "synchronize"]


def test_taking_an_entry_twice_raises():
    staged = capture.StagingPool().stage({"ids": torch.zeros(2)})
    staged.take()

    with pytest.raises(RuntimeError, match="twice"):
        staged.take()


def test_feature_rows_that_are_not_bf16_raise():
    with pytest.raises(ValueError, match="BF16"):
        capture.StagingPool().stage({"features": torch.zeros(2, 4)})
