"""Accept-length accounting (FD6): committed tokens over logical verifies, pooled, on paired inputs only."""

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import measure  # noqa: E402

PROMPTS = (
    measure.PromptInput(prompt_id="memo", text="Write a memo."),
    measure.PromptInput(prompt_id="code", text="Write a parser."),
)


def _inputs(*, max_tokens=64, repeats=1):
    return measure.paired_inputs(prompts=PROMPTS, max_tokens=max_tokens, repeats=repeats)


def _record(*, algorithm, paired, committed, verifies):
    return measure.VerifyRecord(
        algorithm=algorithm,
        input=paired,
        committed_tokens=committed,
        logical_verifies=verifies,
        correct_drafts=committed - verifies,
    )


def _sampled():
    return [paired for paired in _inputs() if paired.mode == "sampled"]


def _records(algorithm, counts):
    return [
        _record(algorithm=algorithm, paired=paired, committed=committed, verifies=verifies)
        for paired, (committed, verifies) in zip(_sampled(), counts, strict=True)
    ]


def test_both_modes_are_frozen_with_their_sampling_for_every_prompt():
    inputs = _inputs(repeats=2)
    assert len(inputs) == 2 * 2 * 2
    assert len(set(inputs)) == len(inputs)
    assert {(i.mode, i.temperature, i.top_p) for i in inputs} == {("greedy", 0.0, 1.0), ("sampled", 0.6, 0.95)}
    with pytest.raises(AttributeError):
        inputs[0].max_tokens = 1
    body = measure.request_body(paired=_sampled()[0], text="Write a memo.")
    assert (body["temperature"], body["top_p"], body["max_tokens"]) == (0.6, 0.95, 64)
    assert body["return_meta_info"] is True
    assert body["messages"] == [{"role": "user", "content": "Write a memo."}]


def test_a_request_commits_every_output_token_but_the_prefill_one():
    meta_info = {"completion_tokens": 31, "spec_verify_ct": 10, "spec_num_correct_drafts": 20}
    record = measure.verify_record(algorithm="DFLY", paired=_sampled()[0], meta_info=meta_info)
    assert (record.committed_tokens, record.logical_verifies, record.correct_drafts) == (30, 10, 20)
    assert measure.pooled([record]).accept_length == 3.0


@pytest.mark.parametrize(
    "meta_info",
    [
        {"completion_tokens": 31},
        {"completion_tokens": 31, "spec_verify_ct": 0, "spec_num_correct_drafts": 0},
    ],
)
def test_a_request_without_verify_counts_is_refused(meta_info):
    with pytest.raises(ValueError, match="spec_verify_ct"):
        measure.verify_record(algorithm="DFLY", paired=_sampled()[0], meta_info=meta_info)


def test_the_gate_pools_tokens_over_verifies_rather_than_averaging_prompts():
    # DFLY pools to 110 / 15 = 7.33 and averages to 6.0; DSPARK sits at 7.0 either way.
    outcome = measure.gate_outcome(
        dfly=_records("DFLY", [(100, 10), (10, 5)]),
        dspark=_records("DSPARK", [(70, 10), (35, 5)]),
    )
    assert outcome.status == "passed"
    assert outcome.dfly_accept_length == pytest.approx(110 / 15)
    assert outcome.dspark_accept_length == pytest.approx(7.0)


@pytest.mark.parametrize(("dfly_committed", "status"), [(30, "passed"), (29, "failed")])
def test_the_gate_admits_equal_accept_length_and_nothing_below(dfly_committed, status):
    outcome = measure.gate_outcome(
        dfly=_records("DFLY", [(dfly_committed, 10), (30, 10)]),
        dspark=_records("DSPARK", [(30, 10), (30, 10)]),
    )
    assert outcome.status == status


def test_greedy_records_do_not_move_the_production_sampling_gate():
    greedy = [paired for paired in _inputs() if paired.mode == "greedy"]
    outcome = measure.gate_outcome(
        dfly=_records("DFLY", [(20, 10), (20, 10)])
        + [_record(algorithm="DFLY", paired=paired, committed=600, verifies=100) for paired in greedy],
        dspark=_records("DSPARK", [(30, 10), (30, 10)])
        + [_record(algorithm="DSPARK", paired=paired, committed=100, verifies=100) for paired in greedy],
    )
    assert outcome.status == "failed"
    assert outcome.dfly_accept_length == 2.0


def test_the_gate_stays_pending_until_both_algorithms_have_sampled_records():
    outcome = measure.gate_outcome(dfly=_records("DFLY", [(30, 10), (30, 10)]), dspark=[])
    assert (outcome.status, outcome.dfly_accept_length, outcome.dspark_accept_length) == ("pending", None, None)


def test_the_gate_refuses_records_of_different_inputs():
    other = [
        _record(algorithm="DSPARK", paired=paired, committed=30, verifies=10)
        for paired in _inputs(max_tokens=32)
        if paired.mode == "sampled"
    ]
    with pytest.raises(ValueError, match="paired"):
        measure.gate_outcome(dfly=_records("DFLY", [(30, 10), (30, 10)]), dspark=other)
    with pytest.raises(ValueError, match="paired"):
        measure.gate_outcome(
            dfly=_records("DFLY", [(30, 10), (30, 10)]),
            dspark=_records("DSPARK", [(30, 10), (30, 10)])[:1],
        )


def test_a_launch_on_exl3_with_the_pinned_pool_is_admitted():
    log = "Memory pool end. max_total_num_tokens=409600, available_gpu_mem=1.2 GB"
    assert measure.check_launch(expert_format="EXL3", server_log=log) == 409_600


@pytest.mark.parametrize(
    ("expert_format", "log", "cause"),
    [
        ("NVFP4", "max_total_num_tokens=409600", "EXL3"),
        ("EXL3", "max_total_num_tokens=156928", "409600"),
        ("EXL3", "server ready", "max_total_num_tokens"),
    ],
)
def test_a_launch_off_exl3_or_off_the_pin_is_a_failed_launch(expert_format, log, cause):
    with pytest.raises(ValueError, match=cause):
        measure.check_launch(expert_format=expert_format, server_log=log)


@pytest.mark.parametrize(
    ("dfly_score", "status", "points"),
    [(0.92, "passed", -3.0), (0.915, "failed", -3.5), (0.97, "passed", 2.0)],
)
def test_gsm8k_allows_three_points_below_dspark(dfly_score, status, points):
    outcome = measure.gsm8k_outcome(dfly_score=dfly_score, dspark_score=0.95)
    assert outcome.status == status
    assert outcome.difference_points == pytest.approx(points)


def _launch(algorithm, *, commit="abc"):
    return measure.arm.LaunchRecord(
        algorithm=algorithm,
        commit=commit,
        command=("serve", "--port", "30061"),
        env={},
        model_path="/model",
        model_config_sha256="m",
        draft_path=f"/draft/{algorithm}",
        draft_config_sha256="d",
        hot_gpu_mb="6144",
    )


def _eval_record(algorithm, *, commit="abc", effort="max", exit_status=0):
    return measure.Gsm8kRecord(
        launch=_launch(algorithm, commit=commit),
        command=(f"/venv/{algorithm}/sgl-eval", "run", "gsm8k", "--chat-template-kwarg", f"reasoning_effort={effort}"),
        exit_status=exit_status,
        log=f"/out/{algorithm}.log",
        evidence=measure.Evidence(
            expert_format="EXL3", kv_pool_tokens=409600, hot_cache_budget_mb="6144", hot_cache_log=(), free_vram_mib=1
        ),
    )


def test_the_gsm8k_verdict_names_both_runs_it_compared():
    dfly, dspark = _eval_record("DFLY"), _eval_record("DSPARK")
    verdict = measure.gsm8k_verdict(dfly=dfly, dspark=dspark, dfly_score=0.95, dspark_score=0.95)
    assert (verdict.dfly, verdict.dspark, verdict.outcome.status) == (dfly, dspark, "passed")


@pytest.mark.parametrize(
    ("changed", "cause"),
    [({"commit": "def"}, "commit"), ({"effort": "high"}, "settings"), ({"exit_status": 1}, "sgl-eval failed")],
)
def test_the_gsm8k_verdict_refuses_unpaired_or_failed_runs(changed, cause):
    with pytest.raises(ValueError, match=cause):
        measure.gsm8k_verdict(
            dfly=_eval_record("DFLY", **changed), dspark=_eval_record("DSPARK"), dfly_score=0.95, dspark_score=0.95
        )


def test_a_server_running_another_drafter_is_not_measured():
    launch = _launch("DFLY")
    measure.check_served(
        server_info={"speculative_algorithm": "DFLY", "speculative_draft_model_path": "/draft/DFLY"}, launch=launch
    )
    with pytest.raises(ValueError, match="DSPARK"):
        measure.check_served(
            server_info={"speculative_algorithm": "DSPARK", "speculative_draft_model_path": "/draft/DSPARK"},
            launch=launch,
        )
