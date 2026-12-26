"""The training capture's refusals, aborts and retractions: no session and one recorded reason."""

import json
from types import SimpleNamespace

import pytest
from test_dspark_training_capture import _Harness, _Request

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX, WARMUP_RID_PREFIX
from sglang.srt.managers.schedule_batch import FINISH_ABORT
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _sampling_info(**adjustments):
    return SimpleNamespace(has_custom_logit_processor=False, **adjustments)


@pytest.fixture
def harness(tmp_path):
    harness = _Harness(tmp_path)
    yield harness
    harness.writer.close()


def _reasons(harness):
    """(session_id, reason) per recorded line, after the writer has written everything."""
    harness.writer.close()
    log = harness.capture_dir / "unrecorded.jsonl"
    lines = log.read_text().splitlines() if log.exists() else []
    return [(line["session_id"], line["reason"]) for line in map(json.loads, lines)]


def _assert_nothing_kept(harness):
    assert list((harness.capture_dir / "partial").iterdir()) == []
    assert list((harness.capture_dir / "sessions").iterdir()) == []
    assert harness.recorder._sessions == {}
    assert harness.recorder._unrecorded == {}


@pytest.mark.parametrize(
    "rid, sampling_info, has_grammar, on_disk, reason",
    [
        ("a", None, True, None, "grammar"),
        ("a", _sampling_info(acc_linear_penalties=1), False, None, "adjustments"),
        ("a", _sampling_info(logit_bias=1), False, None, "adjustments"),
        (
            "a",
            SimpleNamespace(has_custom_logit_processor=True),
            False,
            None,
            "adjustments",
        ),
        (f"{WARMUP_RID_PREFIX}-a", None, False, None, "warm-up"),
        (f"{HEALTH_CHECK_RID_PREFIX}-a", None, False, None, "health-check"),
        ("../a", None, False, None, "safe directory name"),
        (".a", None, False, None, "safe directory name"),
        ("a", None, False, "rejected", "already exists"),
    ],
    ids=[
        "grammar",
        "penalty",
        "logit_bias",
        "custom_processor",
        "warmup",
        "health_check",
        "path",
        "leading_dot",
        "id_on_disk",
    ],
)
def test_a_refused_request_records_one_reason_and_stages_nothing(
    harness, rid, sampling_info, has_grammar, on_disk, reason
):
    if on_disk is not None:
        (harness.capture_dir / on_disk / rid).mkdir(parents=True)
    request = _Request(harness, rid=rid, prompt_len=3)
    request.sampling_info = sampling_info
    request.has_grammar = has_grammar
    # Two chunks: the request is judged once.
    request.prefill(0, 2)
    request.prefill(2, 3)
    request.verify(accepted=1)
    request.settle(1)
    request.finish()

    assert harness.staging.num_staged == 0
    [(session_id, recorded)] = _reasons(harness)
    assert session_id == rid
    assert reason in recorded
    _assert_nothing_kept(harness)


@pytest.mark.parametrize(
    "sampling_info, has_grammar",
    [(_sampling_info(logit_bias=1), False), (None, True)],
    ids=["adjustment", "grammar"],
)
def test_a_decode_step_adjustment_drops_after_the_launched_verify(
    harness, sampling_info, has_grammar
):
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    request.verify(accepted=1)
    num_staged = harness.staging.num_staged
    request.sampling_info = sampling_info
    request.has_grammar = has_grammar
    request.verify(accepted=0)
    assert harness.staging.num_staged == num_staged
    assert "a" in harness.recorder._sessions

    request.settle(1)
    assert harness.recorder._sessions == {}
    request.settle(0)
    # A later abort of the dropped request adds no second line.
    request.req.finished_reason = FINISH_ABORT()
    harness.recorder.finish_request(rid="a")

    assert len(_reasons(harness)) == 1
    _assert_nothing_kept(harness)


def test_recorded_and_unrecorded_requests_stay_paired_under_overlap(harness):
    a = _Request(harness, rid="a", prompt_len=3)
    b = _Request(harness, rid="b", prompt_len=5, salt=1000)
    b.has_grammar = True
    a.prefill(0, 3)
    b.prefill(0, 5)
    a.verify(accepted=1)
    b.verify(accepted=2)
    a.verify(accepted=0)
    # A wrong pairing raises on the accepted count.
    a.settle(1)
    b.settle(2)
    b.verify(accepted=1)
    a.settle(0)
    b.settle(1)
    a.finish()
    b.finish()

    a.check(harness.sessions()["a"])
    assert [rid for rid, _ in _reasons(harness)] == ["b"]


def test_an_abort_during_decode_waits_for_the_launched_verify(harness):
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    request.verify(accepted=1)
    request.req.finished_reason = FINISH_ABORT()
    harness.recorder.finish_request(rid="a")
    assert "a" in harness.recorder._sessions

    request.settle(1)

    [(session_id, reason)] = _reasons(harness)
    assert session_id == "a" and reason.startswith("abort")
    _assert_nothing_kept(harness)


@pytest.mark.parametrize("sweep_at", ["open", "settle"])
def test_an_aborted_prefill_chunk_without_a_notice_is_swept(harness, sweep_at):
    a = _Request(harness, rid="a", prompt_len=5)
    refused = _Request(harness, rid="r", prompt_len=5)
    refused.has_grammar = True
    b = _Request(harness, rid="b", prompt_len=3, salt=1000)
    if sweep_at == "settle":
        b.prefill(0, 3)
        b.verify(accepted=1)
    a.prefill(0, 2)
    refused.prefill(0, 2)
    a.req.finished_reason = FINISH_ABORT()
    refused.req.finished_reason = FINISH_ABORT()

    if sweep_at == "settle":
        b.settle(1)
    else:
        b.prefill(0, 3)

    assert list(harness.recorder._sessions) == ["b"]
    assert harness.recorder._unrecorded == {}
    assert sorted(rid for rid, _ in _reasons(harness)) == ["a", "r"]


@pytest.mark.parametrize("launched", [False, True], ids=["settled", "launched"])
def test_a_retracted_request_is_dropped_and_not_recorded_again(harness, launched):
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    request.verify(accepted=1)
    if not launched:
        request.settle(1)
    request.req.retracted_stain = True
    num_staged = harness.staging.num_staged

    request.prefill(0, 3)
    assert ("a" in harness.recorder._sessions) == launched
    if launched:
        request.settle(1)
    request.verify(accepted=0)
    request.settle(0)
    request.finish()

    assert harness.staging.num_staged == num_staged
    assert _reasons(harness) == [("a", "retraction")]
    _assert_nothing_kept(harness)
