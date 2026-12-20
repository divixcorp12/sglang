"""CPU-only tests for the DSV4.1 baseline harness: no network, no GPU, no server."""

import json
import os
import sys

import pytest

# provenance.py lives in scripts/dsv41/, shared with (and identical to) Task 1's harness.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "dsv41"))

import arm_env
import client_latency
import clock_ramp
import compile_watch
import concat_arms
import generations
import metrics
import nsys_capture
import paired
import provenance
import report_builder
import results_gate
import session_subset
import synthetic_corpus
import task1_verdict
import tenancy
import verdict


# --- tok/s computation (rule 1) ---


def test_decode_tokens_per_second_matches_the_driver_formula():
    assert metrics.decode_tokens_per_second(completion_tokens=5, ttft=1.0, total=3.0) == 2.0


def test_decode_tokens_per_second_none_below_two_completion_tokens():
    assert metrics.decode_tokens_per_second(completion_tokens=1, ttft=0.1, total=0.5) is None
    assert metrics.decode_tokens_per_second(completion_tokens=0, ttft=0.1, total=0.5) is None


def test_decode_tokens_per_second_none_for_nonpositive_decode_interval():
    assert metrics.decode_tokens_per_second(completion_tokens=5, ttft=3.0, total=3.0) is None


# --- median aggregation (descriptive only, never the arm-comparison statistic) ---


def test_median_tok_s_is_the_median_not_the_mean():
    values = [1.0, 2.0, 100.0]
    assert metrics.median_tok_s(values) == 2.0
    assert metrics.median_tok_s(values) != sum(values) / len(values)


def test_median_tok_s_rejects_empty_input():
    with pytest.raises(ValueError):
        metrics.median_tok_s([])


# --- sign test ---


def test_sign_test_clean_sweep_over_8_sessions():
    assert metrics.one_sided_sign_test(wins=8, n=8) == pytest.approx(1 / 256)


def test_sign_test_even_split_is_not_significant():
    assert metrics.one_sided_sign_test(wins=4, n=8) > 0.4


def test_sign_test_rejects_out_of_range_wins():
    with pytest.raises(ValueError):
        metrics.one_sided_sign_test(wins=9, n=8)


# --- session subset ---


def test_expected_session_ids_match_n_sessions():
    assert len(session_subset.EXPECTED_SESSION_IDS) == session_subset.N_SESSIONS == 2
    assert session_subset.EXPECTED_SESSION_IDS == session_subset.CORPUS_8_SESSION_IDS[:2]


def test_baseline_4_session_subset_is_the_first_4_and_unchanged():
    assert session_subset.BASELINE_4_SESSION_IDS == session_subset.CORPUS_8_SESSION_IDS[:4]


def test_warmup_session_is_not_one_of_the_timed_sessions():
    assert session_subset.WARMUP_SESSION_ID not in session_subset.EXPECTED_SESSION_IDS


def test_load_expected_sessions_matches_pinned_order(tmp_path):
    corpus = tmp_path / "sessions.jsonl"
    ids = ["s0", "s1", "s2", "s3"]
    with open(corpus, "w") as f:
        for sid in ids:
            f.write(json.dumps({"session_id": sid, "turns": ["x"]}) + "\n")
    assert session_subset.load_expected_sessions(str(corpus), n=3, skip=1) == ["s1", "s2", "s3"]


def test_verify_corpus_checksum_rejects_a_mismatch(tmp_path):
    corpus = tmp_path / "sessions.jsonl"
    corpus.write_text('{"session_id": "x"}\n')
    with pytest.raises(session_subset.CorpusChecksumError):
        session_subset.verify_corpus_checksum(str(corpus), expected="0" * 64)


def test_verify_corpus_checksum_accepts_a_match(tmp_path):
    corpus = tmp_path / "sessions.jsonl"
    corpus.write_bytes(b"hello\n")
    import hashlib

    expected = hashlib.sha256(b"hello\n").hexdigest()
    assert session_subset.verify_corpus_checksum(str(corpus), expected=expected) == expected


# --- synthetic corpus (real text, truncated, context-budget asserted) ---


def _word_tokenize(text):
    return text.split()


def _word_detokenize(tokens):
    return " ".join(tokens)


def test_build_synthetic_session_truncates_to_prompt_tokens():
    session = {"session_id": "s0", "split": "val", "turns": ["one two three four five"]}
    out = synthetic_corpus.build_synthetic_session(
        session, tokenize=_word_tokenize, detokenize=_word_detokenize, prompt_tokens=3, new_tokens=2, context_length=100
    )
    assert out["turns"] == ["one two three"]
    assert out["session_id"] == "s0"
    assert out["expected"] == [None]
    assert out["source_prompt_tokens"] == 3


def test_assert_fits_context_passes_within_budget():
    synthetic_corpus.assert_fits_context(256, new_tokens=128, context_length=4096)


def test_assert_fits_context_raises_over_budget():
    with pytest.raises(synthetic_corpus.ContextBudgetError):
        synthetic_corpus.assert_fits_context(4000, new_tokens=128, context_length=4096)


def test_build_synthetic_session_raises_before_sending_when_over_budget():
    session = {"session_id": "s0", "turns": ["one two three four five"]}
    with pytest.raises(synthetic_corpus.ContextBudgetError):
        synthetic_corpus.build_synthetic_session(
            session, tokenize=_word_tokenize, detokenize=_word_detokenize,
            prompt_tokens=5, new_tokens=10, context_length=10,
        )


def test_write_jsonl_round_trips(tmp_path):
    sessions = [{"session_id": "a", "turns": ["x"]}, {"session_id": "b", "turns": ["y"]}]
    path = tmp_path / "out.jsonl"
    synthetic_corpus.write_jsonl(str(path), sessions)
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert lines == sessions


# --- env verification (rule 4) ---


def test_verify_env_passes_when_actual_matches_expected():
    tenancy.verify_env(actual={"A": "1", "B": "2"}, expected={"A": "1"})


def test_verify_env_raises_on_a_silently_unset_flag():
    with pytest.raises(tenancy.EnvVerificationError):
        tenancy.verify_env(actual={}, expected={"SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": "1"})


def test_parse_proc_environ_splits_nul_separated_kv():
    raw = b"A=1\x00B=two=parts\x00\x00"
    assert tenancy.parse_proc_environ(raw) == {"A": "1", "B": "two=parts"}


# --- result gate (rule 5) ---


def test_result_gate_passes_on_exactly_2_clean_records(tmp_path):
    path = tmp_path / "results.jsonl"
    with open(path, "w") as f:
        for i in range(2):
            f.write(json.dumps({"session_id": f"s{i}"}) + "\n")
    results_gate.check_result_gate(results_gate.load_results(str(path)))


def test_result_gate_rejects_wrong_record_count(tmp_path):
    path = tmp_path / "results.jsonl"
    with open(path, "w") as f:
        for i in range(1):
            f.write(json.dumps({"session_id": f"s{i}"}) + "\n")
    with pytest.raises(results_gate.ResultGateError):
        results_gate.check_result_gate(results_gate.load_results(str(path)))


def test_result_gate_rejects_any_error_record(tmp_path):
    path = tmp_path / "results.jsonl"
    with open(path, "w") as f:
        for i in range(1):
            f.write(json.dumps({"session_id": f"s{i}"}) + "\n")
        f.write(json.dumps({"session_id": "s1", "error": "timeout"}) + "\n")
    with pytest.raises(results_gate.ResultGateError):
        results_gate.check_result_gate(results_gate.load_results(str(path)))


# --- tenancy refusal ---


def _tenancy(**overrides):
    base = dict(memory_used_mib=1000, production_running=False, sm_clock_mhz=2900, sm_clock_limit_mhz=3135)
    base.update(overrides)
    return tenancy.parse_tenancy(base)


def test_tenancy_compatible_when_identical():
    assert tenancy.tenancy_compatible(_tenancy(), _tenancy())


def test_tenancy_incompatible_on_production_state_change():
    assert not tenancy.tenancy_compatible(_tenancy(production_running=False), _tenancy(production_running=True))


def test_tenancy_incompatible_on_large_memory_delta():
    assert not tenancy.tenancy_compatible(
        _tenancy(memory_used_mib=1000), _tenancy(memory_used_mib=30000)
    )


def test_tenancy_tolerates_small_memory_noise():
    assert tenancy.tenancy_compatible(_tenancy(memory_used_mib=1000), _tenancy(memory_used_mib=1200))


# --- SM clock stability gate and cross-arm clock-profile refusal ---


def test_is_stable_false_with_fewer_than_2_samples():
    assert not clock_ramp.is_stable([])
    assert not clock_ramp.is_stable([2955])


def test_is_stable_true_when_samples_agree():
    assert clock_ramp.is_stable([2570, 2572, 2571])


def test_is_stable_false_across_the_idle_to_rest_swing():
    # The smoke's own observed spread: ~2572 under decode vs ~2947-2970 at rest.
    assert not clock_ramp.is_stable([2572, 2960])


def test_is_stable_only_considers_the_samples_given():
    # A caller passing just the last two rounds' samples, per run_arm.sh's window.
    assert clock_ramp.is_stable([2570, 2571])


def test_clock_profiles_compatible_when_close():
    assert clock_ramp.clock_profiles_compatible([2950, 2960, 2955], [2955, 2945, 2950])


def test_clock_profiles_incompatible_across_the_idle_to_ramped_swing():
    # 2570 (idle) vs 2955 (ramped): exactly the swing that invalidated a real run.
    assert not clock_ramp.clock_profiles_compatible([2570] * 8, [2955] * 8)


def test_clock_profiles_compatible_rejects_empty_input():
    with pytest.raises(ValueError):
        clock_ramp.clock_profiles_compatible([], [2955])


# --- compile-watch: detecting Triton/CUDA JIT compilation after the server is "ready" ---


def test_count_compile_events_matches_the_observed_log_line():
    text = (
        "[2026-09-21 19:32:45] Triton kernel '_hc_mix_reduce_sinkhorn_kernel' took 34.14 s "
        "to compile after serving started. Serving-time compilation can stall the engine."
    )
    assert compile_watch.count_compile_events(text) == 1


def test_count_compile_events_counts_multiple_occurrences():
    text = "took 1.0 s to compile after serving started\ntook 2.0 s to compile after serving started\n"
    assert compile_watch.count_compile_events(text) == 2


def test_count_compile_events_zero_on_clean_log():
    text = "[2026-09-21 19:33:23] The server is fired up and ready to roll!\n"
    assert compile_watch.count_compile_events(text) == 0


def test_compile_events_in_range_only_counts_the_window(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("before: took 1.0 s to compile after serving started\n")
    start = compile_watch.log_size(str(log))
    with open(log, "a") as f:
        f.write("during: took 2.0 s to compile after serving started\n")
    end = compile_watch.log_size(str(log))
    with open(log, "a") as f:
        f.write("after: took 3.0 s to compile after serving started\n")
    assert compile_watch.compile_events_in_range(str(log), start_byte=start, end_byte=end) == 1
    assert compile_watch.compile_events_in_range(str(log), start_byte=0) == 3
    assert compile_watch.compile_events_in_range(str(log), start_byte=0, end_byte=start) == 1


# --- paired comparison: per-session only, refuses tenancy, clock, or compile mismatch ---


def _write_arm(
    tmp_path, name, *, tok_s_by_session, tenancy_fields, clock_mhz=2955, session_ids=None, contaminated_ids=()
):
    arm_dir = tmp_path / name
    arm_dir.mkdir()
    ids = session_ids or list(session_subset.CORPUS_8_SESSION_IDS[: len(tok_s_by_session)])
    with open(arm_dir / "results.jsonl", "w") as f:
        for sid, tok_s in zip(ids, tok_s_by_session):
            f.write(json.dumps({"session_id": sid, "decode_tokens_per_sec": tok_s, "ttft": 60.0}) + "\n")
    with open(arm_dir / "clocks.jsonl", "w") as f:
        for sid in ids:
            f.write(json.dumps({"session_id": sid, "clock_sm_start_mhz": clock_mhz, "clock_sm_end_mhz": clock_mhz}) + "\n")
    with open(arm_dir / "compile.jsonl", "w") as f:
        for sid in ids:
            f.write(
                json.dumps(
                    {"session_id": sid, "compiled_during_session": sid in contaminated_ids, "compile_events": 0}
                )
                + "\n"
            )
    manifest = {"tenancy_start": tenancy_fields, "tenancy_end": tenancy_fields, "session_ids": ids}
    (arm_dir / "run-manifest.json").write_text(json.dumps(manifest))
    return str(arm_dir)


_TENANCY_FIELDS = {"memory_used_mib": 1000, "production_running": False, "sm_clock_mhz": 2900, "sm_clock_limit_mhz": 3135}


def test_paired_compare_refuses_mismatched_tenancy(tmp_path):
    tok_s = [2.0] * 8
    a = _write_arm(tmp_path, "a", tok_s_by_session=tok_s, tenancy_fields=_TENANCY_FIELDS)
    b = _write_arm(
        tmp_path, "b", tok_s_by_session=tok_s,
        tenancy_fields={**_TENANCY_FIELDS, "production_running": True},
    )
    with pytest.raises(paired.TenancyMismatchError):
        paired.compare(a, b)


def test_paired_compare_refuses_mismatched_clock_profile(tmp_path):
    tok_s = [2.0] * 8
    a = _write_arm(tmp_path, "a", tok_s_by_session=tok_s, tenancy_fields=_TENANCY_FIELDS, clock_mhz=2570)
    b = _write_arm(tmp_path, "b", tok_s_by_session=tok_s, tenancy_fields=_TENANCY_FIELDS, clock_mhz=2955)
    with pytest.raises(paired.ClockProfileMismatchError):
        paired.compare(a, b)


def test_paired_compare_reports_the_headline_statistics(tmp_path):
    a = _write_arm(tmp_path, "a", tok_s_by_session=[2.0] * 8, tenancy_fields=_TENANCY_FIELDS)
    b = _write_arm(tmp_path, "b", tok_s_by_session=[3.0] * 8, tenancy_fields=_TENANCY_FIELDS)
    result = paired.compare(a, b, a_name="A", b_name="B")
    assert result["paired_sessions"] == 8
    assert result["b_wins"] == 8
    assert result["sign_test_p_value"] == pytest.approx(1 / 256)
    assert result["delta_median"] == pytest.approx(1.0)
    assert result["ratio_median"] == pytest.approx(1.5)


def test_paired_compare_refuses_two_vs_eight_session_arms(tmp_path):
    a = _write_arm(tmp_path, "a", tok_s_by_session=[2.0] * 2, tenancy_fields=_TENANCY_FIELDS)
    b = _write_arm(tmp_path, "b", tok_s_by_session=[3.0] * 8, tenancy_fields=_TENANCY_FIELDS)
    with pytest.raises(ValueError, match="different timed session sets"):
        paired.compare(a, b)


def test_paired_load_refuses_results_not_matching_manifest(tmp_path):
    arm = _write_arm(tmp_path, "a", tok_s_by_session=[2.0] * 2, tenancy_fields=_TENANCY_FIELDS)
    manifest_path = os.path.join(arm, "run-manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["session_ids"] = list(reversed(manifest["session_ids"]))
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    with pytest.raises(ValueError, match="do not match the run manifest"):
        paired.load_arm(arm)


def test_paired_compare_raises_on_missing_clock_samples(tmp_path):
    a_dir = tmp_path / "a"
    a_dir.mkdir()
    with open(a_dir / "results.jsonl", "w") as f:
        for i in range(8):
            f.write(json.dumps({"session_id": f"s{i}", "decode_tokens_per_sec": 2.0}) + "\n")
    (a_dir / "clocks.jsonl").write_text("")
    (a_dir / "compile.jsonl").write_text("")
    (a_dir / "run-manifest.json").write_text(json.dumps({"tenancy_start": _TENANCY_FIELDS, "session_ids": [f"s{i}" for i in range(8)]}))
    b = _write_arm(tmp_path, "b", tok_s_by_session=[2.0] * 8, tenancy_fields=_TENANCY_FIELDS, session_ids=[f"s{i}" for i in range(8)])
    with pytest.raises(ValueError):
        paired.compare(str(a_dir), b)


def test_paired_compare_refuses_a_compile_contaminated_session(tmp_path):
    tok_s = [2.0] * 8
    ids = list(session_subset.CORPUS_8_SESSION_IDS)
    a = _write_arm(tmp_path, "a", tok_s_by_session=tok_s, tenancy_fields=_TENANCY_FIELDS, contaminated_ids=[ids[3]])
    b = _write_arm(tmp_path, "b", tok_s_by_session=tok_s, tenancy_fields=_TENANCY_FIELDS)
    with pytest.raises(paired.CompileContaminationError):
        paired.compare(a, b)


# --- per-arm session override (DSV41_SESSION_INDICES) and concatenating an arm's invocations ---


def test_timed_session_indices_default_is_the_shared_n_sessions():
    assert session_subset.timed_session_indices(None) == (0, 1)
    assert session_subset.timed_session_indices("") == (0, 1)
    assert session_subset.timed_session_ids((0, 1)) == session_subset.EXPECTED_SESSION_IDS


def test_timed_session_indices_override_picks_those_corpus_sessions():
    indices = session_subset.timed_session_indices("6,7")
    assert indices == (6, 7)
    assert session_subset.timed_session_ids(indices) == session_subset.CORPUS_8_SESSION_IDS[6:8]
    assert session_subset.N_SESSIONS == 2  # the override never touches the shared count


@pytest.mark.parametrize("spec", ["8", "-1", "1,1", "a", "1;2", "0,,1"])
def test_timed_session_indices_refuses_a_malformed_or_warmup_spec(spec):
    with pytest.raises(ValueError):
        session_subset.timed_session_indices(spec)


def test_run_arm_times_and_records_the_resolved_override():
    script = open(os.path.join(os.path.dirname(__file__), "run_arm.sh")).read()
    assert "ss.timed_session_indices(os.environ.get(ss.SESSION_INDICES_ENV))" in script
    assert "ss.EXPECTED_SESSION_IDS" not in script
    assert "'session_indices': timed['indices']" in script
    assert "check_result_gate(load_results('$run_dir/results.jsonl'), expected_count=n)" in script


def _write_member(tmp_path, name, *, indices, tok_s, env=None, commit="c0"):
    ids = [session_subset.CORPUS_8_SESSION_IDS[i] for i in indices]
    arm = _write_arm(tmp_path, name, tok_s_by_session=[tok_s] * len(ids), tenancy_fields=_TENANCY_FIELDS, session_ids=ids)
    path = os.path.join(arm, "run-manifest.json")
    manifest = json.load(open(path))
    manifest.update(commit=commit, env=env or {"SGLANG_X": "1"}, session_indices=list(indices))
    json.dump(manifest, open(path, "w"))
    return arm


def test_concat_arms_feeds_paired_the_interleaved_eight_sessions(tmp_path):
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    a_runs = [_write_member(tmp_path, f"a{k}", indices=p, tok_s=2.0) for k, p in enumerate(pairs)]
    b_runs = [_write_member(tmp_path, f"b{k}", indices=p, tok_s=3.0, env={"SGLANG_X": "2"}) for k, p in enumerate(pairs)]
    concat_arms.concat_arms(str(tmp_path / "A"), a_runs)
    manifest = concat_arms.concat_arms(str(tmp_path / "B"), b_runs)
    assert manifest["session_ids"] == list(session_subset.CORPUS_8_SESSION_IDS)
    assert len(manifest["sources"]) == 4
    result = paired.compare(str(tmp_path / "A"), str(tmp_path / "B"))
    assert result["paired_sessions"] == 8
    assert result["b_wins"] == 8
    assert result["sign_test_p_value"] == pytest.approx(1 / 256)


def test_concat_arms_refuses_members_with_different_server_env(tmp_path):
    a = _write_member(tmp_path, "a0", indices=(0, 1), tok_s=2.0)
    b = _write_member(tmp_path, "a1", indices=(2, 3), tok_s=2.0, env={"SGLANG_X": "2"})
    with pytest.raises(ValueError, match="SGLANG_X"):
        concat_arms.concat_arms(str(tmp_path / "A"), [a, b])


def test_concat_arms_refuses_members_at_different_commits(tmp_path):
    a = _write_member(tmp_path, "a0", indices=(0, 1), tok_s=2.0)
    b = _write_member(tmp_path, "a1", indices=(2, 3), tok_s=2.0, commit="c1")
    with pytest.raises(ValueError, match="commit"):
        concat_arms.concat_arms(str(tmp_path / "A"), [a, b])


def test_concat_arms_refuses_overlapping_sessions(tmp_path):
    a = _write_member(tmp_path, "a0", indices=(0, 1), tok_s=2.0)
    b = _write_member(tmp_path, "a1", indices=(1, 2), tok_s=2.0)
    with pytest.raises(ValueError, match="overlapping"):
        concat_arms.concat_arms(str(tmp_path / "A"), [a, b])


# --- provenance.py: the pid parameter added for sampling a separate server process ---


def test_process_tree_cpu_s_default_pid_matches_current_process():
    # Both should measure the same process (this one); loose bound, just confirms the plumbing.
    default = provenance.process_tree_cpu_s()
    explicit = provenance.process_tree_cpu_s(pid=os.getpid())
    assert default is not None and explicit is not None
    assert abs(default - explicit) < 1.0


def test_process_tree_cpu_s_returns_none_for_a_dead_pid():
    # A pid essentially guaranteed not to exist.
    assert provenance.process_tree_cpu_s(pid=2**30) is None


# --- task1_verdict: sha256-pinned import, no real network/filesystem access needed ---


def test_sha256_file_matches_known_content(tmp_path):
    path = tmp_path / "f.py"
    path.write_bytes(b"hello\n")
    import hashlib

    assert task1_verdict._sha256_file(str(path)) == hashlib.sha256(b"hello\n").hexdigest()


def test_load_task1_verdict_refuses_a_hash_mismatch(tmp_path):
    path = tmp_path / "task1_arm_verdict.py"
    path.write_text("X = 1\n")
    with pytest.raises(task1_verdict.Task1VerdictHashMismatchError):
        task1_verdict.load_task1_verdict(path=str(path), expected_sha256="0" * 64)


def test_load_task1_verdict_imports_on_a_hash_match(tmp_path):
    path = tmp_path / "task1_arm_verdict.py"
    path.write_text("X = 1\n")
    import hashlib

    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    module = task1_verdict.load_task1_verdict(path=str(path), expected_sha256=expected)
    assert module.X == 1


# --- generations.py: this campaign's code-generation registry ---


def test_check_registered_raises_for_an_unregistered_tree(tmp_path):
    path = tmp_path / "generations.json"
    with pytest.raises(generations.UnregisteredGenerationError):
        generations.check_registered("deadbeef", path=str(path))


def test_register_then_check_registered_round_trips(tmp_path):
    path = tmp_path / "generations.json"
    generations.register("deadbeef", "gen1", path=str(path))
    assert generations.check_registered("deadbeef", path=str(path)) == "gen1"


def test_register_persists_across_loads(tmp_path):
    path = tmp_path / "generations.json"
    generations.register("aaa", "gen1", path=str(path))
    generations.register("bbb", "gen2", path=str(path))
    manifest = generations.load(str(path))
    assert manifest["generations"] == {"aaa": "gen1", "bbb": "gen2"}


# --- report_builder: shaping HTTP results into Task 1's report schema ---


def test_merge_sessions_joins_by_session_id():
    results = [{"session_id": "s0", "decode_tokens_per_sec": 2.5, "ttft": 60.0}]
    clocks_by_id = {"s0": {"clock_sm_start_mhz": 2570, "clock_sm_end_mhz": 2580}}
    compile_by_id = {"s0": {"compiled_during_session": False, "compile_events": 0}}
    cpu_s_by_id = {"s0": 12.3}
    [merged] = report_builder.merge_sessions(
        results=results, clocks_by_id=clocks_by_id, compile_by_id=compile_by_id, cpu_s_by_id=cpu_s_by_id
    )
    assert merged["session_id"] == "s0"
    assert merged["decode_tok_s"] == 2.5
    assert merged["ttft_s"] == 60.0
    assert merged["cpu_s"] == 12.3
    assert merged["clock_sm_start_mhz"] == 2570
    assert merged["compiled_during_session"] is False
    assert "unavailable" in merged["step_latency"]


def test_merge_sessions_tolerates_missing_side_data():
    results = [{"session_id": "s0", "decode_tokens_per_sec": 2.5, "ttft": 60.0}]
    [merged] = report_builder.merge_sessions(
        results=results, clocks_by_id={}, compile_by_id={}, cpu_s_by_id={}
    )
    assert merged["clock_sm_start_mhz"] is None
    assert merged["compiled_during_session"] is None
    assert merged["cpu_s"] is None


SERVER_ENV = {
    "SGLANG_EXPERT_STREAM_FILE_READER": "uring_direct",
    "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": "1",
    "PYTHONPATH": "/x/python",
}


def _build(**kwargs):
    defaults = dict(
        harness_provenance={"git": {"head": "abc"}},
        server_env_actual=dict(SERVER_ENV),
        server_env_expected=dict(SERVER_ENV),
        boundary_samples=[{"label": "before_engine"}],
        residency={"dirs": [], "before": {}, "after": {}},
        sessions=[],
    )
    return report_builder.build_report(**{**defaults, **kwargs})


def test_build_report_names_the_server_provenance_ceiling():
    report = _build()
    assert report["provenance"]["git"]["head"] == "abc"
    assert "separate process" in report["provenance"]["server_provenance_ceiling"]
    assert report["boundary_samples"] == [{"label": "before_engine"}]


def test_build_report_puts_the_servers_env_where_check_arm_reads_it():
    """The bug this guards: check_arm read the harness's env tables as if they were the arm's.

    A leases-off, mirrors-on arm was graded with the harness's environment, which has none of
    these vars, and the verdict reported the reader as 'mmap' and the mirror dirs as unset for a
    server whose /proc/<pid>/environ had both set."""
    report = _build(
        harness_provenance={
            "git": {"head": "abc"},
            "sglang_env": {"SGLANG_EXPERT_STREAM_FILE_READER": "mmap"},
            "sglang_env_resolved": {"SGLANG_EXPERT_STREAM_FILE_READER": "mmap"},
            "sglang_file": "/harness/python/sglang/__init__.py",
        },
        server_env_actual={**SERVER_ENV, "SGLANG_EXPERT_STREAM_MIRROR": json.dumps({"dirs": "/mnt/nvme0/x:/mnt/nvme4/x"})},
    )
    prov = report["provenance"]
    assert prov["sglang_env"]["SGLANG_EXPERT_STREAM_FILE_READER"] == "uring_direct"
    assert json.loads(prov["sglang_env"]["SGLANG_EXPERT_STREAM_MIRROR"])["dirs"] == "/mnt/nvme0/x:/mnt/nvme4/x"
    # the harness's own values are kept, but not where they can be mistaken for the server's
    assert prov["harness_process"]["sglang_env"]["SGLANG_EXPERT_STREAM_FILE_READER"] == "mmap"
    assert prov["harness_process"]["sglang_file"] == "/harness/python/sglang/__init__.py"


def test_build_report_reports_resolved_values_as_unavailable_not_as_the_harnesss():
    report = _build(harness_provenance={"git": {"head": "abc"}, "sglang_env_resolved": {"X": "y"}})
    prov = report["provenance"]
    assert prov["sglang_env_resolved"] is None
    assert prov["sglang_file"] is None
    assert "sglang_env_resolved" in prov["unavailable"]
    assert "sglang_file" in prov["unavailable"]


def test_build_report_keeps_an_earlier_unavailable_entry():
    report = _build(harness_provenance={"git": None, "unavailable": {"git": "sglang did not import"}})
    assert report["provenance"]["unavailable"]["git"] == "sglang did not import"
    assert "sglang_env_resolved" in report["provenance"]["unavailable"]


def test_build_report_does_not_store_the_raw_environ():
    """/proc/<pid>/environ carries whatever the launching shell held; a report gets copied."""
    report = _build(server_env_actual={
        **SERVER_ENV,
        "HF_TOKEN": "hunter2",          # not a steering knob: dropped outright
        "HOME": "/home/x",              # not a steering knob either
        "SGLANG_REMOTE_API_KEY": "sk-1",  # a knob whose name says secret: kept, redacted
    })
    for table in ("sglang_env", "server_env_actual"):
        stored = report["provenance"][table]
        assert "HF_TOKEN" not in stored
        assert "HOME" not in stored
        assert stored["SGLANG_REMOTE_API_KEY"] == "<redacted>"


# --- verdict.py: orchestrates task1_arm_verdict's functions, adds two labeled checks ---


class _FakeTask1Verdict:
    """A stand-in with task1_arm_verdict's exact call shape, so these tests exercise this
    campaign's glue code without needing the real (uncommitted, divix01-only) file."""

    def __init__(self, *, problems=None, notes=None, contended=("not contended", []), outliers=None, gen=("gen1", "tree123")):
        self._problems = problems or []
        self._notes = notes or []
        self._contended = contended
        self._outliers = outliers or []
        self._gen = gen

    def check_arm(self, report, *, root, head, mirror, traced, sessions=4):
        return list(self._problems), list(self._notes)

    def check_timed_phase(self, phases):
        return []

    def boot_growth(self, phases):
        return {d: phases["ready"][d] - phases["before"][d] for d in phases["ready"]}

    def contention(self, report):
        return self._contended

    def session_outliers(self, report):
        return list(self._outliers)

    def generation(self, report, root, manifest):
        return self._gen

    def cross_arm_outliers(self, report, arm_path, references):
        return ["CROSS-ARM session_0: decode 2.0 tok/s is 10% below the 2-arm clean median 2.2"]


def _sample_report(*, compiled_during_session=(False, False)):
    return {
        "provenance": {"git": {"head": "abc"}, "sglang_env": dict(SERVER_ENV)},
        "residency": {"dir": "/d", "before_server": 1, "server_ready": 1,
                      "after_timed_set": 1},
        "per_session": [
            {"session_id": f"s{i}", "clock_sm_start_mhz": 2570, "compiled_during_session": c, "compile_events": int(c)}
            for i, c in enumerate(compiled_during_session)
        ],
    }


def test_is_acknowledged_step_latency_problem():
    assert verdict.is_acknowledged_step_latency_problem("session 0: no step latency (fewer than two chunks)")
    assert not verdict.is_acknowledged_step_latency_problem("git head 'abc' is not the expected 'def'")


def test_server_env_problems_is_silent_on_a_correctly_configured_server():
    assert verdict.server_env_problems(_sample_report(), root="/x") == []


def test_server_env_problems_catches_the_wrong_reader():
    report = _sample_report()
    report["provenance"]["sglang_env"]["SGLANG_EXPERT_STREAM_FILE_READER"] = "mmap"
    [problem] = verdict.server_env_problems(report, root="/x")
    assert "mmap" in problem and "page cache" in problem


def test_server_env_problems_separates_unset_from_wrong():
    """An unset knob is a default applied inside a process this harness cannot read. Reporting it
    as a wrong value would be the same mistake, one layer down."""
    report = _sample_report()
    del report["provenance"]["sglang_env"]["SGLANG_EXPERT_STREAM_FILE_READER"]
    [problem] = verdict.server_env_problems(report, root="/x")
    assert "is unset in the server" in problem


def test_server_env_problems_catches_a_falsy_graph_gather():
    report = _sample_report()
    report["provenance"]["sglang_env"]["SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER"] = "0"
    [problem] = verdict.server_env_problems(report, root="/x")
    assert "in-graph reader" in problem


def test_server_env_problems_accepts_the_other_true_spellings():
    for spelling in ("1", "true", "TRUE", "yes", "on"):
        report = _sample_report()
        report["provenance"]["sglang_env"]["SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER"] = spelling
        assert verdict.server_env_problems(report, root="/x") == [], spelling


def test_server_env_problems_checks_the_tree_the_server_could_import():
    report = _sample_report()
    report["provenance"]["sglang_env"]["PYTHONPATH"] = "/other/python"
    [problem] = verdict.server_env_problems(report, root="/x")
    assert "/other/python" in problem


def test_server_env_problems_refuses_to_pass_with_no_server_env_at_all():
    report = _sample_report()
    report["provenance"].pop("sglang_env")
    [problem] = verdict.server_env_problems(report, root="/x")
    assert "none of the env checks below were made" in problem


def test_judge_acknowledges_only_the_unknowable_form_of_each_server_check():
    """check_arm's four unanswerable-over-HTTP checks are acknowledged; the measured stand-ins
    are not, so a genuinely misconfigured server still reads unacknowledged-INVALID."""
    report = _sample_report()
    report["provenance"]["sglang_env"]["SGLANG_EXPERT_STREAM_FILE_READER"] = "mmap"
    fake = _FakeTask1Verdict(problems=[
        "imported sglang from None, not /x/python/sglang",
        "provenance fields unavailable: ['sglang_env_resolved', 'sglang_file']",
        "SGLANG_EXPERT_STREAM_FILE_READER resolved to None, not 'uring_direct': reads may fill the page cache",
        "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER did not resolve to true: this is not the in-graph reader",
    ])
    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False, task1_module=fake)
    assert len(result["acknowledged_problems"]) == 4
    [unacknowledged] = result["unacknowledged_problems"]
    assert "mmap" in unacknowledged
    assert result["valid_except_acknowledged_gaps"] is False


def test_judge_is_clean_when_the_server_env_answers_the_acknowledged_checks():
    fake = _FakeTask1Verdict(problems=[
        "SGLANG_EXPERT_STREAM_FILE_READER resolved to None, not 'uring_direct': reads may fill the page cache",
    ])
    result = verdict.judge(_sample_report(), root="/x", head="abc", mirror=False, traced=False, task1_module=fake)
    assert result["unacknowledged_problems"] == []
    assert result["valid_except_acknowledged_gaps"] is True


def test_compile_contamination_problems_flags_only_contaminated_sessions():
    report = _sample_report(compiled_during_session=(False, True))
    problems = verdict.compile_contamination_problems(report)
    assert len(problems) == 1
    assert "s1" in problems[0]


def test_judge_reports_step_latency_as_acknowledged_not_blocking_silently():
    report = _sample_report()
    for row in report["per_session"]:
        row["step_latency"] = {"unavailable": "no per-step timing: ..."}
    fake = _FakeTask1Verdict(problems=["session 0: no step latency (...)", "session 1: no step latency (...)"])
    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False, task1_module=fake)
    assert result["valid"] is False  # Task 1's own definition: any problem means INVALID
    assert result["valid_except_acknowledged_gaps"] is True  # nothing unacknowledged
    assert len(result["acknowledged_problems"]) == 2
    assert result["unacknowledged_problems"] == []


def test_judge_surfaces_a_real_problem_as_unacknowledged():
    report = _sample_report()
    fake = _FakeTask1Verdict(problems=["git head 'abc' is not the expected 'def'"])
    result = verdict.judge(report, root="/x", head="def", mirror=False, traced=False, task1_module=fake)
    assert result["valid"] is False
    assert result["valid_except_acknowledged_gaps"] is False
    assert result["unacknowledged_problems"] == ["git head 'abc' is not the expected 'def'"]


def test_judge_adds_compile_contamination_to_problems():
    report = _sample_report(compiled_during_session=(False, True))
    fake = _FakeTask1Verdict()
    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False, task1_module=fake)
    assert any("JIT compilation" in p for p in result["unacknowledged_problems"])


def test_judge_includes_generation_and_contention_notes():
    report = _sample_report()
    fake = _FakeTask1Verdict()
    result = verdict.judge(
        report, root="/x", head="abc", mirror=False, traced=False, task1_module=fake, manifest={"generations": {}}
    )
    assert any(n.startswith("GENERATION gen1") for n in result["notes"])
    assert any(n.startswith("CONTENDED not contended") for n in result["notes"])


def test_judge_includes_cross_arm_notes_when_references_given():
    report = _sample_report()
    fake = _FakeTask1Verdict()
    result = verdict.judge(
        report, root="/x", head="abc", mirror=False, traced=False, task1_module=fake,
        reference_arms=["/other/arm.json"], arm_json_path="/this/arm.json",
    )
    assert any(n.startswith("CROSS-ARM") for n in result["notes"])


# --- client_latency.py: the client-side proxy, explicitly not step_latency ---


def test_client_inter_token_latency_s_computes_percentiles():
    # 5 evenly-spaced arrivals -> 4 gaps of 0.1s each.
    times = [0.0, 0.1, 0.2, 0.3, 0.4]
    result = client_latency.client_inter_token_latency_s(times)
    assert result["n"] == 4
    assert result["p50"] == pytest.approx(0.1)
    assert result["max"] == pytest.approx(0.1)


def test_client_inter_token_latency_s_unavailable_below_two_chunks():
    assert "unavailable" in client_latency.client_inter_token_latency_s([])
    assert "unavailable" in client_latency.client_inter_token_latency_s([0.5])


def test_client_inter_token_latency_s_is_not_named_step_latency():
    # A structural guard: this module's public result must never carry the "step" name,
    # so nobody greps for step_latency and finds this by accident.
    result = client_latency.client_inter_token_latency_s([0.0, 0.1, 0.2])
    assert "step" not in "".join(result.keys()).lower()


# --- report_builder: client_inter_token_latency_s is wired in, separate from step_latency ---


def test_merge_sessions_computes_client_inter_token_latency_from_chunk_times():
    results = [
        {
            "session_id": "s0",
            "decode_tokens_per_sec": 2.5,
            "ttft": 60.0,
            "chunk_times": [60.0, 60.5, 61.0],
        }
    ]
    [merged] = report_builder.merge_sessions(
        results=results, clocks_by_id={}, compile_by_id={}, cpu_s_by_id={}
    )
    assert merged["client_inter_token_latency_s"]["n"] == 2
    assert merged["client_inter_token_latency_s"]["p50"] == pytest.approx(0.5)
    # step_latency stays the acknowledged-absent placeholder, never the client proxy.
    assert "unavailable" in merged["step_latency"]
    assert merged["step_latency"] != merged["client_inter_token_latency_s"]


def test_merge_sessions_tolerates_missing_chunk_times():
    results = [{"session_id": "s0", "decode_tokens_per_sec": 2.5, "ttft": 60.0}]
    [merged] = report_builder.merge_sessions(
        results=results, clocks_by_id={}, compile_by_id={}, cpu_s_by_id={}
    )
    assert "unavailable" in merged["client_inter_token_latency_s"]


# --- verdict.py: Task 1's timed-phase residency check wired in ---


def test_residency_cache_dict_reshapes_this_campaigns_residency_section():
    report = {"residency": {"dir": "/mnt/nvme2/x", "before_server": 100, "server_ready": 100, "after_timed_set": 105}}
    cache = verdict.residency_cache_dict(report)
    assert cache == {"before": {"/mnt/nvme2/x": 100},
                     "ready": {"/mnt/nvme2/x": 100},
                     "last": {"/mnt/nvme2/x": 105}}


def test_residency_cache_dict_none_when_no_residency_section():
    assert verdict.residency_cache_dict({}) is None
    assert verdict.residency_cache_dict({"residency": {"dir": None}}) is None
    assert verdict.residency_cache_dict({"residency": {"dir": "/d", "before_server": 1,
                                                       "after_timed_set": 2}}) is None


def test_judge_calls_task1_timed_phase_with_ready_and_last():
    report = _sample_report()
    report["residency"] = {"dir": "/d", "before_server": 1, "server_ready": 2, "after_timed_set": 2}
    calls = []

    class FakeWithCache(_FakeTask1Verdict):
        def check_timed_phase(self, phases):
            calls.append(phases)
            return []

    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False, task1_module=FakeWithCache())
    assert calls == [{"before": {"/d": 1}, "ready": {"/d": 2}, "last": {"/d": 2}}]
    assert not result["unacknowledged_problems"]
    assert any("startup" in note for note in result["notes"])


def test_judge_gates_timed_growth_not_startup_growth():
    report = _sample_report()
    report["residency"] = {"dir": "/d", "before_server": 1, "server_ready": 3 << 30,
                            "after_timed_set": 3 << 30}
    task1 = task1_verdict.load_task1_verdict(
        path=os.path.join(os.path.dirname(__file__), "..", "..", "analysis", "dsv41-drive",
                          "task1_arm_verdict.py")
    )

    class TimedGate(_FakeTask1Verdict):
        def check_timed_phase(self, phases):
            return task1.check_timed_phase(phases)

    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False, task1_module=TimedGate())
    assert not result["unacknowledged_problems"]

    report["residency"]["after_timed_set"] += 2 << 30
    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False, task1_module=TimedGate())
    assert any("during the timed sessions" in problem for problem in result["unacknowledged_problems"])


@pytest.mark.parametrize("residency", [
    None,
    {"before_server": 1, "server_ready": 2, "after_timed_set": 2},
    {"dir": "/d", "server_ready": 2, "after_timed_set": 2},
    {"dir": "/d", "before_server": 1, "after_timed_set": 2},
    {"dir": "/d", "before_server": 1, "server_ready": 2, "after_timed_set": None},
])
def test_judge_missing_residency_sample_is_unacknowledged_problem(residency):
    report = _sample_report()
    if residency is None:
        del report["residency"]
    else:
        report["residency"] = residency
    result = verdict.judge(report, root="/x", head="abc", mirror=False, traced=False,
                           task1_module=_FakeTask1Verdict())
    assert any("residency" in problem for problem in result["unacknowledged_problems"])
    assert not result["valid_except_acknowledged_gaps"]


# --- arm_env.ServerArgs: decode_log_interval is opt-in, off by default ---


def test_server_args_matches_current_context_and_prefix_cache_mode():
    argv = arm_env.ServerArgs(port=31050).argv()
    context_index = argv.index("--context-length")
    assert arm_env.CONTEXT_LENGTH == 131072
    assert argv[context_index + 1] == str(arm_env.CONTEXT_LENGTH)
    assert argv[argv.index("--chunked-prefill-size") + 1] == "4096"
    assert "--disable-radix-cache" not in argv
    assert session_subset.CONTEXT_LENGTH == arm_env.CONTEXT_LENGTH


def test_server_args_back_the_prefix_cache_with_host_memory():
    # Without it a 4k-token conversation's SWA tail is evicted from the 3584-slot pool and revisits reuse nothing.
    argv = arm_env.ServerArgs(port=31050).argv()
    assert "--enable-hierarchical-cache" in argv
    flags = {
        "--hicache-ratio": "14",
        "--hicache-io-backend": "kernel",
        "--hicache-write-policy": "write_through",
        "--hicache-mem-layout": "page_first_direct",
    }
    for flag, value in flags.items():
        assert argv[argv.index(flag) + 1] == value
    # DeepSeek V4 HiCache raises on --hicache-size at tree-cache init; the ratio sizes the host pool.
    assert "--hicache-size" not in argv


def test_server_args_binds_loopback_by_default():
    argv = arm_env.ServerArgs(port=31050).argv()
    assert argv[argv.index("--host") + 1] == "127.0.0.1"


def test_prod_server_args_serve_the_prod_mode_on_port_7867_on_all_interfaces():
    prod = arm_env.ServerArgs.prod().argv()
    # A benchmark arm on the same port with production's DSpark memory (PROD_DSPARK_*), which arms append themselves,
    # and production's decode warm-up.
    arm = arm_env.ServerArgs(
        port=arm_env.PROD_PORT,
        dspark=arm_env.PROD_DSPARK,
        mem_fraction_static=arm_env.PROD_DSPARK_MEM_FRACTION_STATIC,
        context_length=arm_env.PROD_DSPARK_CONTEXT_LENGTH,
        max_total_tokens=arm_env.PROD_DSPARK_MAX_TOTAL_TOKENS,
        drop_cache_after_load=True,
        decode_warmup=True,
        max_running_requests=arm_env.PROD_MULTI_REQUEST_ACTIVE,
        swa_prefix_tails=arm_env.PROD_MULTI_REQUEST_SWA_TAILS,
    ).argv()
    assert prod[prod.index("--host") + 1] == "0.0.0.0"
    assert prod[prod.index("--port") + 1] == "7867"
    # Everything but the bind address matches that arm.
    i = prod.index("--host") + 1
    assert prod[:i] + prod[i + 1 :] == arm[:i] + arm[i + 1 :]


def test_launch_prod_uses_the_base_recipe_without_overrides():
    script = open(os.path.join(os.path.dirname(__file__), "launch_prod.sh")).read()
    assert "arm_env.prod_env()" in script
    assert "arm_env.base_env()" not in script
    assert "arm_env.ServerArgs.prod().argv()" in script
    assert "overrides" not in script
    assert "flock --nonblock 9" in script
    # The dry run must exit before the lock is taken or anything is exec'd.
    assert script.index('DRY_RUN:-0') < script.index("flock --nonblock 9")


def test_server_args_omits_decode_log_interval_by_default():
    argv = arm_env.ServerArgs(port=31050).argv()
    assert "--decode-log-interval" not in argv


def test_server_args_includes_decode_log_interval_when_set():
    argv = arm_env.ServerArgs(port=31050, decode_log_interval=1).argv()
    i = argv.index("--decode-log-interval")
    assert argv[i + 1] == "1"


# --- arm_env: expert-row mirroring is on by default, and an arm turns it off by value ---


def test_base_env_sets_none_of_the_retired_always_on_knobs():
    env = arm_env.base_env()
    # These are no longer knobs: a set value only warns, so the recipe sets none of them.
    for removed in (
        "SGLANG_DSV41_ENABLE_RAM_MISS_LEASES",
        "SGLANG_DSV41_ENABLE_RAM_MISS_ROW_IMAGES",
        "SGLANG_DSV41_RAM_MISS_PACK_WORKERS",
        "SGLANG_DSV41_ENABLE_LAYER_FUSION",
        "SGLANG_DSV41_ENABLE_EXL3_CAST_FUSION",
        "SGLANG_EXPERT_STREAM_ENABLE_PREFILL_FILLS",
        "SGLANG_EXPERT_STREAM_ENABLE_PREFILL_ROUTE_PLAN",
        "SGLANG_EXPERT_STREAM_ENABLE_PREFILL_SPLIT_GATHER",
        "SGLANG_EXPERT_STREAM_ENABLE_LEASE_PDL",
    ):
        assert removed not in env, removed


def test_base_env_mirrors_expert_rows_by_default():
    mirror = json.loads(arm_env.base_env()["SGLANG_EXPERT_STREAM_MIRROR"])
    assert mirror["dirs"] == arm_env.EXPERT_MIRROR_DIRS


def test_base_env_enables_fused_expert_plan_with_direct_insertion():
    defaults = arm_env.base_env()
    assert defaults["SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN"] == "1"
    assert defaults["SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE"] == "2"
    assert arm_env.arm_env({"SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN": "0"})[
        "SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN"
    ] == "0"


def test_default_mirror_roots_are_three_absolute_paths_on_distinct_drives():
    roots = arm_env.EXPERT_MIRROR_DIRS.split(os.pathsep)
    assert len(roots) == 3, roots
    assert all(r.startswith("/mnt/") for r in roots), roots
    # Same drive twice would spread nothing; each root must be its own drive.
    assert len({r.split("/")[2] for r in roots}) == 3, roots


def test_an_arm_turns_mirroring_off_with_an_empty_override():
    # Not by dropping the key: base_env always supplies one, so the empty string is the
    # only way off, and expert_engine.formats.exl3.exl3_mirror_config reads it as off.
    env = arm_env.arm_env({"SGLANG_EXPERT_STREAM_MIRROR": json.dumps({"dirs": ""})})
    assert json.loads(env["SGLANG_EXPERT_STREAM_MIRROR"])["dirs"] == ""


def test_the_verdicts_mirror_flag_follows_the_value_not_the_key():
    # The expression under test is run_arm.sh's, kept in sync by hand; a key-presence
    # test would call an unmirrored arm mirrored now that base_env always sets the key.
    mirror = lambda env: bool(json.loads(env.get("SGLANG_EXPERT_STREAM_MIRROR", "{}")).get("dirs"))
    assert mirror(arm_env.base_env()) is True
    assert mirror(arm_env.arm_env({"SGLANG_EXPERT_STREAM_MIRROR": json.dumps({"dirs": ""})})) is False


# --- arm_env: the server's cores stay on NUMA node 0 (the 2026-09-22 startup hang) ---

# divix01's topology (2x Xeon Platinum 8280, 112 CPUs, cpu N's sibling is N + 56), from `numactl --hardware`. Node 1 is
# where the NVMe drives sit (and, on the old CPUs, the box's reth/nimbus stack with ~9 GB free), so a server thread that
# lands there first-touches memory into a node the pinned tier needs and the allocator can spin in direct compaction
# instead of failing over.
NODE0_CPUS = frozenset(range(0, 28)) | frozenset(range(56, 84))
NODE1_CPUS = frozenset(range(28, 56)) | frozenset(range(84, 112))
SIBLING_OFFSET = 56


def _cores(spec: str) -> set[int]:
    """Expand a taskset list like "0-7,16-17,36-53" into core numbers."""
    out: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def test_core_spec_expansion_handles_ranges_and_singletons():
    # _cores is the test's own parser, so prove it before trusting the assertions below.
    assert _cores("3") == {3}
    assert _cores("0-2,7") == {0, 1, 2, 7}


def test_server_cores_are_entirely_on_numa_node_0():
    cores = _cores(arm_env.SERVER_CORES)
    assert cores, arm_env.SERVER_CORES
    assert cores <= NODE0_CPUS, sorted(cores - NODE0_CPUS)


def test_server_cores_touch_no_node_1_core():
    # Stated separately from the subset check: this is the property that actually caused
    # the hang, and it must fail loudly if NODE0_CPUS is ever widened by mistake.
    assert not (_cores(arm_env.SERVER_CORES) & NODE1_CPUS)


def _divix01_topology(tc, root):
    """divix01's sysfs as ThreadingConfig reads it: nodes 0-27,56-83 and 28-55,84-111, siblings c and c + 56."""
    for node, cpus in {0: "0-27,56-83", 1: "28-55,84-111"}.items():
        node_dir = root / "node" / f"node{node}"
        node_dir.mkdir(parents=True)
        (node_dir / "cpulist").write_text(cpus)
        for cpu in _cores(cpus):
            topology = root / "cpu" / f"cpu{cpu}" / "topology"
            topology.mkdir(parents=True)
            low = cpu % SIBLING_OFFSET
            (topology / "thread_siblings_list").write_text(f"{low},{low + SIBLING_OFFSET}")
    return tc.Topology.from_sysfs(str(root))


def _recipe_nodes():
    return [int(entry.split(":")[0]) for entry in arm_env.PINNED_HOST_NUMA_MB.split(",")]


def test_the_ram_miss_spin_core_has_its_physical_core_to_itself(tmp_path):
    # ThreadingConfig is the one copy of the rule (busy-polling core: no SMT sibling in the server's affinity).
    tc = pytest.importorskip("sglang.srt.layers.moe.cpu_experts.threading_config")
    topology = _divix01_topology(tc, tmp_path)
    config = tc.ThreadingConfig.resolve(
        nodes=_recipe_nodes(), gpu_node=0, affinity=_cores(arm_env.SERVER_CORES),
        topology=topology, settings=tc.CoreSettings(numa_cores=arm_env.base_env()["SGLANG_EXPERT_STREAM_NUMA_CORES"]),
    )
    assert config.plans[0].ram == arm_env.SPIN_CORE and config.plans[0].busy_poll
    taken = _cores(arm_env.SERVER_CORES) | _cores(arm_env.DRIVER_CORES)
    for plan in config.plans:
        assert not (topology.siblings[plan.ram] & taken), (plan.ram, sorted(topology.siblings[plan.ram] & taken))
    # Neither node's RAM core, nor its sibling, is a FREE core.
    for plan in config.plans:
        ram = topology.siblings[plan.ram]
        assert not (ram & _cores(arm_env.FREE_CORES)), (plan.ram, sorted(ram & _cores(arm_env.FREE_CORES)))
    assert f"ram={arm_env.SPIN_CORE}" in arm_env.base_env()["SGLANG_EXPERT_STREAM_NUMA_CORES"]


def test_the_recipes_cpu_experts_get_their_cores_on_every_node_clear_of_the_server_and_driver(tmp_path):
    # The recipe runs CPU experts on both nodes: each node's engine gets CPU_EXPERTS_THREADS cores, and no
    # expert-stream thread (engine, RAM, copy) shares a physical core with the server or the benchmark driver.
    tc = pytest.importorskip("sglang.srt.layers.moe.cpu_experts.threading_config")
    env = arm_env.base_env()
    assert env["SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS"] == "1" and env["SGLANG_EXL3_MOE_CPU_PIN"] == "0"
    threads = int(env["SGLANG_EXPERT_STREAM_CPU_EXPERTS_THREADS"])
    topology = _divix01_topology(tc, tmp_path)
    config = tc.ThreadingConfig.resolve(
        nodes=_recipe_nodes(), gpu_node=0, affinity=_cores(arm_env.SERVER_CORES), topology=topology,
        settings=tc.CoreSettings(
            cpu_experts=True, threads=threads, numa_cores=env["SGLANG_EXPERT_STREAM_NUMA_CORES"]
        ),
    )
    assert [plan.threads for plan in config.plans] == [threads] * len(_recipe_nodes())
    busy = {c for plan in config.plans for c in plan.cores()} | set(config.copy_cpus)
    physical = lambda cores: {c % SIBLING_OFFSET for c in cores}  # noqa: E731
    others = physical(_cores(arm_env.SERVER_CORES) | _cores(arm_env.DRIVER_CORES))
    assert not (physical(busy) & others), sorted(physical(busy) & others)
    # Each plan's threads are on the plan's node, and nothing the stream runs (or its siblings) is a FREE core.
    for plan in config.plans:
        assert set(plan.cores()) <= (NODE0_CPUS, NODE1_CPUS)[plan.node], plan.log_line()
    assert set(config.copy_cpus) <= NODE0_CPUS, "the copy thread belongs on the GPU's node"
    assert not (physical(busy) & physical(_cores(arm_env.FREE_CORES))), sorted(
        physical(busy) & physical(_cores(arm_env.FREE_CORES))
    )


@pytest.mark.parametrize("smt", [False, True], ids=["cores", "smt"])
def test_the_recipes_expert_pools_with_or_without_siblings_leave_the_driver_helpers_server_and_free_cores(tmp_path, smt):
    # The recipe's 16 experts per node (6-21, 28-43), and with SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS_SMT their siblings
    # (62-77, 84-99): no CPU of a pool, the RAM or copy thread, or a sibling of one, is the server's, the driver's, a
    # helper's or a FREE core. Mutant: DRIVER_CORES back at 18-21 -- red (experts 18-21).
    tc = pytest.importorskip("sglang.srt.layers.moe.cpu_experts.threading_config")
    topology = _divix01_topology(tc, tmp_path)
    config = tc.ThreadingConfig.resolve(
        nodes=_recipe_nodes(), gpu_node=0, affinity=_cores(arm_env.SERVER_CORES), topology=topology,
        settings=tc.CoreSettings(
            cpu_experts=True, threads=arm_env.CPU_EXPERTS_THREADS, smt=smt,
            numa_cores=arm_env.base_env()["SGLANG_EXPERT_STREAM_NUMA_CORES"],
        ),
    )
    assert [plan.threads for plan in config.plans] == [arm_env.CPU_EXPERTS_THREADS * (2 if smt else 1)] * 2
    stream = {c for plan in config.plans for c in plan.cores()} | set(config.copy_cpus)
    stream |= {s for c in stream for s in topology.siblings[c]}
    for name in ("SERVER_CORES", "DRIVER_CORES", "HELPER_CORES", "FREE_CORES"):
        cores = _cores(getattr(arm_env, name))
        assert not (stream & cores), (name, sorted(stream & cores))
    assert not (_cores(arm_env.DRIVER_CORES) & _cores(arm_env.HELPER_CORES))
    assert _cores(arm_env.HELPER_CORES) <= NODE0_CPUS


def test_every_jit_build_and_the_exl3_cpu_kernel_use_gcc_15():
    # The optimized EXL3 CPU kernel is validated on GCC 15 (cpu_kernel_build.py check_kernel_compiler) and built into the
    # host module with CXX, which moves sglang's JIT builds (host C++, and nvcc's host half through -ccbin) to it.
    env = arm_env.base_env()
    assert env["SGLANG_EXL3_CPU_CXX"] == "/opt/rh/gcc-toolset-15/root/usr/bin/g++"
    assert env["CXX"] == arm_env.EXL3_CPU_CXX


def test_server_cores_do_not_overlap_the_driver_or_the_reserved_cores():
    server = _cores(arm_env.SERVER_CORES)
    assert not (server & _cores(arm_env.DRIVER_CORES)), "server and driver share cores"
    # NVMe completion interrupts are to be pinned to FREE_CORES; they stay free for every job.
    assert not (server & _cores(arm_env.FREE_CORES)), "server touches the reserved cores"
    # The client sits on the GPU's node, away from node 1's experts; FREE_CORES are node 1's top physical cores.
    assert _cores(arm_env.DRIVER_CORES) <= NODE0_CPUS, "the driver belongs on node 0"
    assert _cores(arm_env.FREE_CORES) <= NODE1_CPUS
    assert not (_cores(arm_env.FREE_CORES) & _cores(arm_env.CPU_JOB_CORES)), "a CPU job may use a FREE core"
    assert _cores(arm_env.CPU_JOB_CORES) | _cores(arm_env.FREE_CORES) == NODE0_CPUS | NODE1_CPUS
    assert _cores(arm_env.GPU_JOB_CORES) == NODE0_CPUS


def test_free_cores_are_the_threading_configs_reserved_cores():
    # Two copies (arm_env, and the C++ check in core_topology.h is the third) that must agree.
    tc = pytest.importorskip("sglang.srt.layers.moe.cpu_experts.threading_config")
    assert set(tc.RESERVED_CORES) == _cores(arm_env.FREE_CORES)


def test_run_arm_pins_the_server_with_arm_envs_core_list_not_a_literal():
    # The launch line and arm_env.SERVER_CORES were two copies of "32-63" that drifted
    # apart silently; a literal core list here is the bug, not a style choice.
    script = open(os.path.join(os.path.dirname(__file__), "run_arm.sh")).read()
    launch = [l for l in script.splitlines() if "taskset" in l and "nsys_prefix" in l]
    assert len(launch) == 1, launch
    assert 'taskset -c "$server_cores"' in launch[0], launch[0]
    assert "arm_env.SERVER_CORES" in script


# --- arm_env: the pinned host buffer must fit in node 0, not in the whole box ---


def test_base_env_uses_the_declared_pinned_host_budget():
    assert arm_env.base_env()["SGLANG_EXPERT_STREAM_PINNED_HOST_MB"] == arm_env.PINNED_HOST_MB


def test_engram_host_node_defaults_on_while_async_scores_stay_off_in_gpu_residency_mode():
    defaults = arm_env.base_env()
    assert defaults["SGLANG_EXPERT_STREAM_ENABLE_ASYNC_RESIDENCY_SCORES"] == "0"
    assert defaults["SGLANG_DSV41_ENGRAM_HOST_NODE_CACHE_URING"] == "1"
    off_arm = arm_env.arm_env(
        {"SGLANG_DSV41_ENGRAM_HOST_NODE_CACHE_URING": "0"}
    )
    assert off_arm["SGLANG_EXPERT_STREAM_ENABLE_ASYNC_RESIDENCY_SCORES"] == "0"
    assert off_arm["SGLANG_DSV41_ENGRAM_HOST_NODE_CACHE_URING"] == "0"
    assert off_arm["SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE"] == "1"
    assert off_arm["SGLANG_EXPERT_STREAM_ENABLE_HOT_DYNAMIC"] == "1"


def _placement():
    return {
        int(node): int(mib)
        for node, mib in (entry.split(":") for entry in arm_env.PINNED_HOST_NUMA_MB.split(","))
    }


def test_pinned_buffer_share_and_weights_fit_in_node_0s_free_memory():
    # The arithmetic that was skipped on 2026-09-22: at 71680 MiB the pinned buffer
    # ALONE exceeded node 0's 66619 MiB free, so the arm could never have started. It
    # exhausted node 0 to 0.77 GB and spun in direct compaction for the full 900s.
    # With the tier placed, node 0 must hold its share plus the weights and the
    # loader's 4 GiB headroom.
    need = _placement()[0] + arm_env.WEIGHTS_AND_OVERHEAD_MIB + 4096
    assert need <= arm_env.NODE0_FREE_MIB, f"needs {need} MiB, node 0 has {arm_env.NODE0_FREE_MIB}"


def test_the_numa_placement_is_in_the_env_and_sums_to_the_budget():
    # The loader refuses a placement that disagrees with the budget, so a recipe
    # edit that changes one without the other could not start.
    assert arm_env.base_env()["SGLANG_EXPERT_STREAM_PINNED_HOST_NUMA_MB"] == arm_env.PINNED_HOST_NUMA_MB
    assert sum(_placement().values()) == int(arm_env.PINNED_HOST_MB)


# --- run_arm.sh's Nsight options (nsys_capture.py) ---


def _run_arm_script():
    return open(os.path.join(os.path.dirname(__file__), "run_arm.sh")).read()


def test_nsys_graph_trace_defaults_to_graph():
    assert nsys_capture.graph_trace_mode(None, {}) == "graph"
    off = arm_env.arm_env({"SGLANG_EXPERT_STREAM_COPY_MODE": "sm_copy"})
    assert nsys_capture.graph_trace_mode("", off) == "graph"


def test_nsys_graph_trace_default_is_refused_for_the_default_arm():
    # The copy engine is on in base_env, so tracing the default arm must name node mode explicitly.
    with pytest.raises(ValueError, match="deadlocks"):
        nsys_capture.graph_trace_mode(None, arm_env.base_env())


def test_nsys_graph_trace_accepts_node_with_or_without_the_copy_engine():
    on = arm_env.arm_env({"SGLANG_EXPERT_STREAM_COPY_MODE": "copy_engine"})
    assert nsys_capture.graph_trace_mode("node", on) == "node"
    assert nsys_capture.graph_trace_mode("node", arm_env.base_env()) == "node"


@pytest.mark.parametrize("value", ["copy_engine"])
def test_nsys_graph_trace_refuses_graph_with_the_copy_engine_on(value):
    env = arm_env.arm_env({"SGLANG_EXPERT_STREAM_COPY_MODE": value})
    with pytest.raises(ValueError, match="deadlocks"):
        nsys_capture.graph_trace_mode("graph", env)
    with pytest.raises(ValueError, match="deadlocks"):
        nsys_capture.graph_trace_mode(None, env)  # the default is graph, so it is refused too


def test_nsys_graph_trace_allows_graph_with_the_copy_engine_off():
    env = arm_env.arm_env({"SGLANG_EXPERT_STREAM_COPY_MODE": "sm_copy"})
    assert nsys_capture.graph_trace_mode("graph", env) == "graph"


@pytest.mark.parametrize("value", ["Graph", "nodes", "none", "graph,node"])
def test_nsys_graph_trace_refuses_an_unknown_mode(value):
    with pytest.raises(ValueError, match="must be one of"):
        nsys_capture.graph_trace_mode(value, {})


def test_nsys_report_dir_must_stay_on_nvme1():
    assert nsys_capture.check_report_dir("/mnt/nvme1/dsv41-nsys") == "/mnt/nvme1/dsv41-nsys"
    for bad in ["/tmp/nsys", "dsv41-nsys", "/mnt/nvme1", "/mnt/nvme1/../tmp", "/data/models/x"]:
        with pytest.raises(ValueError):
            nsys_capture.check_report_dir(bad)


def test_nsys_scratch_is_on_nvme1():
    assert nsys_capture.NSYS_TMPDIR.startswith(nsys_capture.REPORT_ROOT)


def test_run_arm_passes_the_chosen_graph_trace_mode_to_nsys():
    script = _run_arm_script()
    assert "--cuda-graph-trace=graph" not in script, "the mode is hard-wired again"
    assert '--cuda-graph-trace="$nsys_graph_trace"' in script
    # The check reads the arm's full resolved env, not just the KEY=VAL overrides.
    assert "nsys_capture.graph_trace_mode(sys.argv[1], json.load(open('$expected_env_path')))" in script
    assert "export NSYS_TMPDIR" in script
    assert "nsys_capture.check_report_dir" in script


def test_run_arm_writes_the_nsys_report_before_it_stops_the_server():
    lines = _run_arm_script().splitlines()
    stop = next(i for i, l in enumerate(lines) if l.strip().startswith('nsys stop --session="$nsys_session"'))
    wait = next(i for i, l in enumerate(lines) if 'stat -c %s "$nsys_report.nsys-rep"' in l)
    # The unindented stop_server that ends a successful arm (abort paths call it inside `{ ...; }` or a block).
    final_stop = next(i for i, l in enumerate(lines) if l == "stop_server")
    assert stop < wait < final_stop


# --- GPU metrics (PCIe RX/TX): a root metrics-only nsys session beside run_arm.sh's trace ---
_DIVIX01_NO_COUNTERS = (
    "GPU Metrics: None of the installed GPUs are supported:\n"
    "\tBlackwell GB202 | NVIDIA GeForce RTX 5090 PCI[0000:37:00.0] - Insufficient privilege, "
    "see https://developer.nvidia.com/ERR_NVGPUCTRPERM\n"
)
# What `sudo -n /usr/local/sbin/nsys-profile profile --gpu-metrics-devices=help` printed on divix01, 2026-09-25.
_DIVIX01_ROOT_DEVICES = (
    "Possible --gpu-metrics-devices values are:\n"
    "\t0: Blackwell GB202 | NVIDIA GeForce RTX 5090 PCI[0000:37:00.0]\n"
    "\tall: Select all supported GPUs\n"
)


def test_nsys_gpu_metrics_default_to_on_with_the_gb20x_set_on_every_gpu():
    args = nsys_capture.gpu_metrics_args(None)
    assert args == nsys_capture.gpu_metrics_args("") == nsys_capture.gpu_metrics_args("1")
    assert "--gpu-metrics-set=gb20x" in args
    # sudo resets the environment, so cuda-visible would not see CUDA_VISIBLE_DEVICES.
    assert "--gpu-metrics-devices=all" in args


def test_nsys_gpu_metrics_can_be_turned_off():
    assert nsys_capture.gpu_metrics_args("0") == []


@pytest.mark.parametrize("value", ["yes", "2", "true", "on"])
def test_nsys_gpu_metrics_refuses_an_unknown_value(value):
    with pytest.raises(ValueError, match="NSYS_GPU_METRICS"):
        nsys_capture.gpu_metrics_args(value)


@pytest.mark.parametrize(
    "output",
    [
        _DIVIX01_NO_COUNTERS,
        "sudo: a password is required\n",
        "Sorry, user x is not allowed to execute '/usr/local/sbin/nsys-profile' as root\n",
        "sudo: /usr/local/sbin/nsys-profile: command not found\n",
        "something nsys never printed\n",
    ],
)
def test_nsys_gpu_metrics_unavailable_names_the_fix(output):
    why = nsys_capture.gpu_metrics_unavailable(output)
    assert why is not None
    assert nsys_capture.NSYS_SUDO_WRAPPER in why
    assert "NSYS_GPU_METRICS=0" in why


def test_nsys_gpu_metrics_available_when_root_lists_the_gpu():
    assert nsys_capture.gpu_metrics_unavailable(_DIVIX01_ROOT_DEVICES) is None


def _line(lines, needle, start=0):
    return next(i for i in range(start, len(lines)) if needle in lines[i])


def test_run_arm_checks_gpu_metrics_through_sudo_before_the_server_starts():
    lines = _run_arm_script().splitlines()
    check = _line(lines, '"${nsys_sudo[@]}" profile --gpu-metrics-devices=help')
    launch = next(i for i, l in enumerate(lines) if l.startswith('taskset -c "$server_cores"'))
    assert check < launch
    assert any("sudo -n" in l and "NSYS_SUDO_WRAPPER" in l for l in lines)


def test_run_arm_starts_the_pcie_session_before_the_trace_and_stops_it_after():
    lines = _run_arm_script().splitlines()
    pcie_launch = _line(lines, '"${nsys_sudo[@]}" launch --session-new="$pcie_session" --trace=none')
    pcie_start = _line(lines, '"${nsys_sudo[@]}" start --session="$pcie_session" --output="$nsys_report-pcie"')
    trace_start = _line(lines, 'nsys start --session="$nsys_session"')
    trace_stop = _line(lines, 'nsys stop --session="$nsys_session"')
    pcie_stop = _line(lines, "stop_pcie_session stop", trace_stop)
    final_stop = next(i for i, l in enumerate(lines) if l == "stop_server")
    assert pcie_launch < pcie_start < trace_start < trace_stop < pcie_stop < final_stop
    assert '"${nsys_gpu_metrics[@]}"' in lines[pcie_start]
    # The user-level trace cannot read the counters; they belong only to the root session.
    assert "gpu-metrics" not in "".join(lines[trace_start : trace_start + 3])


def test_run_arm_cancels_and_shuts_down_the_pcie_session_on_abort():
    script = _run_arm_script()
    body = script[script.index("stop_server() {") :]
    body = body[: body.index("\n}\n")]
    assert "stop_pcie_session cancel" in body
    helper = script[script.index("stop_pcie_session() {") :]
    helper = helper[: helper.index("\n}\n")]
    assert 'shutdown --session="$pcie_session"' in helper


