"""The training capture's launch gate: nothing built when off, every violation named, one recorder otherwise."""

import hashlib
import threading

import pytest

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_training_capture as capture
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DIR = envs.SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DIR
TARGET_K = envs.SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_TARGET_TOP_K
DRAFT_K = envs.SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DRAFT_TOP_K
PROBES = envs.SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_PROBE_VERIFIES
TURNS = envs.SGLANG_ENABLE_REQUEST_TURNS
VOCAB = 1000


def _launch(tmp_path, **changes):
    for name in ("target", "draft"):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "config.json").write_text(f'{{"name": "{name}"}}')
    launch = dict(
        max_running_requests=8,
        draft_is_deepseek_v4=True,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        verify_mode="static",
        disaggregation_mode="null",
        greedy_draft=False,
        simulate_acc_len=-1.0,
        vocab_size=VOCAB,
        window=128,
        block_size=5,
        target_layer_ids=(37, 38, 39),
        values_per_layer=5120,
        target_path=str(tmp_path / "target"),
        draft_path=str(tmp_path / "draft"),
        sts_temperatures=None,
    )
    launch.update(changes)
    return launch


def test_default_settings(monkeypatch):
    for field in (DIR, TARGET_K, DRAFT_K, PROBES):
        monkeypatch.delenv(field.name, raising=False)
    assert (DIR.get(), TARGET_K.get(), DRAFT_K.get(), PROBES.get()) == ("", 128, 16, 0)


def test_unset_builds_nothing(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    threads = set(threading.enumerate())
    # A launch capture would refuse, with no model directories: off, none of it is looked at.
    launch = _launch(tmp_path, tp_size=2, target_path="/absent", draft_path="/absent")
    with DIR.override(""), TARGET_K.override(0):
        assert capture.build_training_capture(**launch) is None
    assert set(threading.enumerate()) == threads
    assert list(work.iterdir()) == []


def _refusal(tmp_path, *, turns=True, target_k=128, draft_k=16, probes=0, **changes):
    root = tmp_path / "capture"
    with DIR.override(str(root)), TURNS.override(turns), PROBES.override(probes):
        with TARGET_K.override(target_k), DRAFT_K.override(draft_k):
            with pytest.raises(ValueError) as error:
                capture.build_training_capture(**_launch(tmp_path, **changes))
    assert not root.exists()
    return str(error.value).split(": ", 1)[1].split("; ")


@pytest.mark.parametrize(
    "changes, named",
    [
        (dict(turns=False), "SGLANG_ENABLE_REQUEST_TURNS"),
        (dict(draft_is_deepseek_v4=False), "DeepSeek V4 DSPARK draft"),
        (dict(tp_size=2), "tp_size=2"),
        (dict(pp_size=2), "pp_size=2"),
        (dict(dp_size=2), "dp_size=2"),
        (dict(verify_mode="compact"), "compact"),
        (dict(disaggregation_mode="prefill"), "prefill"),
        (dict(disaggregation_mode="decode"), "decode"),
        (dict(greedy_draft=True), "SGLANG_DSPARK_USE_GREEDY_DRAFT"),
        (dict(simulate_acc_len=1.0), "SGLANG_SIMULATE_ACC_LEN"),
        (dict(target_k=0), TARGET_K.name),
        (dict(target_k=VOCAB + 1), TARGET_K.name),
        (dict(draft_k=0), DRAFT_K.name),
        (dict(draft_k=VOCAB + 1), DRAFT_K.name),
        (dict(probes=-1), PROBES.name),
    ],
)
def test_each_violation_is_refused_alone(tmp_path, changes, named):
    violations = _refusal(tmp_path, **changes)
    assert len(violations) == 1
    assert named in violations[0]


def test_all_violations_are_named_in_one_error(tmp_path):
    violations = _refusal(tmp_path, tp_size=2, greedy_draft=True)
    assert len(violations) == 2
    assert "tp_size=2" in violations[0]
    assert "SGLANG_DSPARK_USE_GREEDY_DRAFT" in violations[1]


@pytest.mark.parametrize(
    "max_running_requests, turns",
    [(8, True), (1, False)],
    ids=["production", "one-request"],
)
def test_accepted_launch_builds_the_recorder(tmp_path, max_running_requests, turns):
    root = tmp_path / "capture"
    temperatures = (1.5, 1.25, 1.0, 0.75, 0.5)
    launch = _launch(tmp_path, max_running_requests=max_running_requests, sts_temperatures=temperatures)
    with DIR.override(str(root)), TURNS.override(turns), PROBES.override(3):
        with TARGET_K.override(VOCAB), DRAFT_K.override(1):
            recorder = capture.build_training_capture(**launch)
    try:
        config = recorder._config
        assert (config.target_top_k, config.draft_top_k) == (VOCAB, 1)
        assert (config.probe_verifies, config.sts_temperatures) == (3, temperatures)
        assert (config.window, config.block_size) == (128, 5)
        assert config.target_layer_ids == (37, 38, 39)
        assert config.values_per_layer == 5120
        for name in ("target", "draft"):
            path = tmp_path / name
            assert getattr(config, f"{name}_path") == str(path)
            digest = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
            assert getattr(config, f"{name}_config_sha256") == digest
        assert (root / "sessions").is_dir()
    finally:
        recorder._writer.close()


@pytest.mark.parametrize("in_checkout", [True, False])
def test_server_commit(tmp_path, monkeypatch, in_checkout):
    if not in_checkout:
        # git stops looking for a repository here, so the module's own directory has none.
        monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-repository"))
    with DIR.override(str(tmp_path / "capture")), TURNS.override(True):
        recorder = capture.build_training_capture(**_launch(tmp_path))
    recorder._writer.close()
    commit = recorder._config.server_commit
    if in_checkout:
        assert len(commit) == 40 and int(commit, 16) >= 0
    else:
        assert commit == "unknown"
