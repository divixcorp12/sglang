"""The trainer command on the synthetic draft: its run directory, metrics, dev reports and checkpoints."""

import hashlib
import json
import math
import os
import shutil
import signal

import dev_report
import pytest
import torch
import train_drafter
import training_loop
from dense_cache import open_cache
from fake_capture import CaptureSession, build_training_cache, write_capture
from fake_sessions import Verify
from safetensors.torch import load_file
from train_drafter import main
from training_checkpoint import open_checkpoint

# Accepted drafts 3, 0, 2: nine generated tokens, so generated indices 0 to 7 are anchors.
VERIFIES = [Verify(3), Verify(0), Verify(2)]
CAP = 3


@pytest.fixture(scope="module")
def cache_path(tmp_path_factory):
    return build_training_cache(tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def cache(cache_path):
    return open_cache(cache_path)


def _sessions(*, dev_seed=7, dev=True):
    sessions = [
        CaptureSession("fit-py-1", VERIFIES, seed=1),
        # Tokens committed past the response of 7 are skipped.
        CaptureSession("fit-rs-1", VERIFIES, response_len=7, seed=2),
    ]
    return sessions + [CaptureSession("dev-py-1", VERIFIES, seed=dev_seed)] if dev else sessions


@pytest.fixture(scope="module")
def capture(tmp_path_factory, cache):
    return write_capture(tmp_path_factory.mktemp("capture"), cache=cache, sessions=_sessions())


def _train(out, cache_path, *captures, **options):
    values = {
        "steps": 3,
        "batch-size": 4,
        "lr": 1e-3,
        "checkpoint-every": 2,
        "dev-every": 2,
        "log-every": 2,
        "max-anchors-per-session": CAP,
        **{name.replace("_", "-"): value for name, value in options.items()},
    }
    arguments = [item for capture in captures for item in ("--capture-dir", str(capture))]
    arguments += [item for name, value in values.items() for item in (f"--{name}", str(value))]
    return main([*arguments, "--cache", str(cache_path), "--out", str(out)])


def _metrics(run):
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def _of_kind(run, kind):
    return [line for line in _metrics(run) if line["kind"] == kind]


def _checkpoints(run):
    return sorted(path.name for path in (run / "checkpoints").iterdir())


def _files(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module")
def finished(tmp_path_factory, cache_path, capture):
    """A run of 3 steps with checkpoints, dev reports and train lines every 2, and its inputs' files before it."""
    before = (_files(capture), _files(cache_path))
    run = tmp_path_factory.mktemp("runs") / "run"
    assert _train(run, cache_path, capture) == 0
    return run, before


def test_the_run_directory_records_what_it_was_made_from(finished, cache):
    run, _ = finished

    record = json.loads((run / "run.json").read_text())

    assert record["cache_sha256"] == cache.manifest_sha256
    assert record["groups"] == ["plain", "main_proj", "attention", "shared_experts"]
    assert record["device_type"] == "cpu"
    assert record["settings"]["steps"] == 3
    assert record["settings"]["batch_size"] == 4
    assert record["settings"]["warmup_steps"] == 0
    assert record["settings"]["loss_weights"]["total_variation"] == 0.9
    assert "tv_weight" not in record["settings"]
    assert record["settings"]["seed"] == 0
    assert _checkpoints(run) == ["step-00000002", "step-00000003"]
    checkpoint = open_checkpoint(run / "checkpoints" / "step-00000003", cache=cache)
    assert checkpoint.record == record
    assert checkpoint.sampling_position == 12


def test_the_first_line_has_the_anchor_counts_by_reason(finished):
    run, _ = finished

    first = _metrics(run)[0]

    assert first["kind"] == "data"
    assert first["sessions"] == {"fit": 2, "dev": 1}
    assert first["fit"] == {
        "used": 14,
        "skipped": {"past the response": 2, "context not fully stored": 0, "no target row": 2},
        "masked_draft_positions": 20,
    }
    assert first["dev"]["used"] == 8
    assert first["ignored_sessions"] == {"no manifest line": 0, "other prefix": 0}


def test_interval_lines_have_the_losses_rate_speed_and_expert_counts(finished):
    run, _ = finished

    lines = _of_kind(run, "train")

    assert [line["step"] for line in lines] == [2, 3]
    for line in lines:
        assert sorted(line["loss"]) == ["confidence", "cross_entropy", "total", "total_variation"]
        assert all(math.isfinite(value) for value in line["loss"].values())
        assert line["anchors_per_second"] > 0
        assert line["expert_hits"] > 0
    # Three warm-up steps are 3 // 20 = 0, so the cosine starts at once: the last step of the first line is step 1.
    assert lines[0]["lr"] == pytest.approx(1e-3 * 0.5 * (1 + math.cos(math.pi / 3)))


def test_expert_counts_are_those_since_the_previous_line(tmp_path, cache_path, capture, monkeypatch):
    providers = []

    class Recorded(train_drafter.CachedExperts):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            providers.append(self)

    monkeypatch.setattr(train_drafter, "CachedExperts", Recorded)

    assert _train(tmp_path / "run", cache_path, capture) == 0

    (provider,) = providers
    lines = _metrics(tmp_path / "run")[1:]
    assert sum(line["expert_hits"] for line in lines) == provider.hits
    assert sum(line["expert_misses"] for line in lines) == provider.misses > 0


def test_dev_reports_equal_the_dev_report_command(finished, tmp_path, cache_path, capture):
    run, _ = finished
    lines = _of_kind(run, "dev")

    assert [line["step"] for line in lines] == [0, 2, 3]
    for line in lines[1:]:
        out = tmp_path / f"{line['step']}.json"
        arguments = ["--capture-dir", str(capture), "--cache", str(cache_path), "--out", str(out)]
        checkpoint = str(run / "checkpoints" / f"step-{line['step']:08d}")
        assert dev_report.main([*arguments, "--checkpoint", checkpoint, "--max-anchors-per-session", str(CAP)]) == 0
        report = json.loads(out.read_text())
        assert line["report"] == {key: report["checkpoint"][key] for key in ("pooled", "groups")}
        assert lines[0]["report"] == report["start"]
    assert lines[0]["report"] != lines[-1]["report"]


def test_the_inputs_are_unchanged(finished, cache_path, capture):
    _, before = finished

    assert (_files(capture), _files(cache_path)) == before


def test_without_dev_anchors_the_dev_reports_are_null(tmp_path, cache, cache_path):
    capture = write_capture(tmp_path / "capture", cache=cache, sessions=_sessions(dev=False))

    assert _train(tmp_path / "run", cache_path, capture, steps=2) == 0

    lines = _of_kind(tmp_path / "run", "dev")
    assert [(line["step"], line["report"]) for line in lines] == [(0, None), (2, None)]


def test_the_checkpoint_of_a_step_is_written_before_its_dev_report(tmp_path, cache_path, capture, monkeypatch):
    run = tmp_path / "run"
    seen = []
    original = train_drafter.evaluate

    def spy(**kwargs):
        seen.append(_checkpoints(run))
        return original(**kwargs)

    monkeypatch.setattr(train_drafter, "evaluate", spy)

    assert _train(run, cache_path, capture) == 0

    assert seen == [[], ["step-00000002"], ["step-00000002", "step-00000003"]]


def test_a_dev_session_never_changes_the_trained_weights(finished, tmp_path, cache, cache_path):
    run, _ = finished
    other = write_capture(tmp_path / "capture", cache=cache, sessions=_sessions(dev_seed=8))

    assert _train(tmp_path / "run", cache_path, other) == 0

    step = "checkpoints/step-00000003/weights.safetensors"
    first, second = load_file(run / step), load_file(tmp_path / "run" / step)
    assert sorted(first) == sorted(second)
    for name, value in first.items():
        assert torch.equal(value.view(torch.uint8), second[name].view(torch.uint8)), name
    assert _of_kind(run, "dev")[0]["report"] != _of_kind(tmp_path / "run", "dev")[0]["report"]


def test_a_loss_that_is_not_finite_stops_the_run(tmp_path, cache_path, capture, monkeypatch, capsys):
    original = training_loop.training_loss
    calls = []

    def poisoned(**kwargs):
        calls.append(None)
        terms = original(**kwargs)
        return terms._replace(total=terms.total * float("nan")) if len(calls) == 3 else terms

    monkeypatch.setattr(training_loop, "training_loss", poisoned)

    code = _train(tmp_path / "run", cache_path, capture, checkpoint_every=1)

    assert code == 1
    assert "step 2" in capsys.readouterr().err
    assert _checkpoints(tmp_path / "run") == ["step-00000001", "step-00000002"]


def _refused(capsys, code, match):
    assert code == 2
    error = capsys.readouterr().err
    assert error.startswith("refused: ") and match in error


@pytest.mark.parametrize("tv_weight", [0.0, 1.8])
def test_tv_weight_controls_the_logged_loss_and_resume(tmp_path, cache_path, cache, capture, capsys, tv_weight):
    run = tmp_path / "run"
    assert _train(run, cache_path, capture, tv_weight=tv_weight) == 0
    record = json.loads((run / "run.json").read_text())
    assert record["settings"]["loss_weights"]["total_variation"] == tv_weight
    checkpoint = open_checkpoint(run / "checkpoints" / "step-00000003", cache=cache)
    assert checkpoint.record == record
    for line in _of_kind(run, "train"):
        loss = line["loss"]
        assert loss["total_variation"] > 0
        expected = 0.1 * loss["cross_entropy"] + tv_weight * loss["total_variation"] + loss["confidence"]
        assert loss["total"] == pytest.approx(expected)

    assert _train(run, cache_path, capture, tv_weight=tv_weight) == 0
    assert "already complete at step 3" in capsys.readouterr().err
    before = _files(run)
    _refused(capsys, _train(run, cache_path, capture), "settings.loss_weights.total_variation differs")
    assert _files(run) == before


@pytest.mark.parametrize("run_file", [None, "not json"])
def test_an_existing_directory_without_a_run_record_is_refused_and_kept(
    tmp_path, cache_path, capture, capsys, run_file
):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "notes").write_text("mine")
    if run_file is not None:
        (tmp_path / "run" / "run.json").write_text(run_file)
    before = _files(tmp_path / "run")

    code = _train(tmp_path / "run", cache_path, capture)

    _refused(capsys, code, "already exists")
    assert _files(tmp_path / "run") == before
    assert not (tmp_path / "run" / "checkpoints").exists()


# 14 fit anchors in batches of 4: the batch of the fourth step spans the first two epochs.
LONG = {"steps": 6, "checkpoint_every": 5}


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory, cache_path, capture):
    run = tmp_path_factory.mktemp("runs") / "uninterrupted"
    assert _train(run, cache_path, capture, **LONG) == 0
    return run


def _assert_same_checkpoint(first, second, step):
    directory = f"checkpoints/step-{step:08d}"
    for name in ("weights.safetensors", "optimizer.safetensors"):
        expected, found = load_file(first / directory / name), load_file(second / directory / name)
        assert sorted(found) == sorted(expected) and expected
        for key, value in expected.items():
            assert torch.equal(value.reshape(-1).view(torch.uint8), found[key].reshape(-1).view(torch.uint8)), key
    header = f"{directory}/checkpoint.json"
    assert json.loads((second / header).read_text()) == json.loads((first / header).read_text())


def _line_keys(run):
    return [(line["kind"], line.get("step")) for line in _metrics(run)]


def _reports(run):
    return {line["step"]: line["report"] for line in _of_kind(run, "dev")}


def _assert_resumes_to(run, uninterrupted, cache_path, capture):
    assert _train(run, cache_path, capture, **LONG) == 0

    _assert_same_checkpoint(uninterrupted, run, 6)
    assert _reports(run) == _reports(uninterrupted)
    keys = _line_keys(run)
    assert len(keys) == len(set(keys))
    assert [step for kind, step in keys if kind == "dev"] == [0, 2, 4, 6]


def test_a_run_interrupted_by_sigint_resumes_to_the_same_weights(
    tmp_path, uninterrupted, step_losses, cache_path, capture, monkeypatch
):
    run = tmp_path / "run"
    handler = signal.getsignal(signal.SIGINT)
    original = training_loop.TrainingLoop.run_step

    def interrupted(self, *, batch, step):
        terms = original(self, batch=batch, step=step)
        if step == 2:
            signal.raise_signal(signal.SIGINT)
        return terms

    with monkeypatch.context() as patch:
        patch.setattr(training_loop.TrainingLoop, "run_step", interrupted)
        assert _train(run, cache_path, capture, **LONG) == 130

    assert signal.getsignal(signal.SIGINT) is handler
    assert _checkpoints(run) == ["step-00000003"]
    _assert_resumes_to(run, uninterrupted, cache_path, capture)
    assert _checkpoints(run) == ["step-00000003", "step-00000005", "step-00000006"]
    _assert_train_lines_cover(run, step_losses, steps=[2, 3, 4, 5, 6])


@pytest.fixture(scope="module")
def step_losses(tmp_path_factory, cache_path, capture):
    """The total loss of each step of the uninterrupted run."""
    run = tmp_path_factory.mktemp("runs") / "every-step"
    assert _train(run, cache_path, capture, log_every=1, **LONG) == 0
    return [line["loss"]["total"] for line in _of_kind(run, "train")]


def _assert_train_lines_cover(run, step_losses, *, steps):
    """Each train line holds the mean loss of the steps since the one before it."""
    lines = _of_kind(run, "train")
    assert [line["step"] for line in lines] == steps
    for first, line in zip([0, *steps], lines):
        expected = step_losses[first : line["step"]]
        assert line["loss"]["total"] == pytest.approx(sum(expected) / len(expected), rel=1e-6)


def test_a_run_killed_after_a_checkpoint_between_log_steps_loses_no_step(
    tmp_path, step_losses, cache_path, capture, monkeypatch
):
    class Killed(BaseException):
        pass

    run = tmp_path / "run"
    options = {**LONG, "checkpoint_every": 3}
    original = train_drafter.save_checkpoint

    def killing(**kwargs):
        original(**kwargs)
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(train_drafter, "save_checkpoint", killing)
        with pytest.raises(Killed):
            _train(run, cache_path, capture, **options)

    assert _checkpoints(run) == ["step-00000003"]
    assert _train(run, cache_path, capture, **options) == 0
    _assert_train_lines_cover(run, step_losses, steps=[2, 3, 4, 6])


# The dev evaluations of steps 0 and 2 are the first and the second one of a run.
@pytest.mark.parametrize("evaluation, step", [(1, 0), (2, 2)])
def test_sigint_abandons_a_dev_evaluation_and_the_resume_makes_it(
    tmp_path, uninterrupted, cache_path, capture, monkeypatch, evaluation, step
):
    run = tmp_path / "run"
    original_evaluate = train_drafter.evaluate
    original_build_batch = dev_report.build_batch
    evaluations, batches = [], []

    def interrupted_batch(**kwargs):
        batches.append(None)
        signal.raise_signal(signal.SIGINT)
        return original_build_batch(**kwargs)

    with monkeypatch.context() as patch:
        def interrupted(**kwargs):
            evaluations.append(None)
            # Only the interrupted evaluation gets batches of one anchor: a report that the run keeps must be
            # batched as the uninterrupted run batches it, or its figures differ by rounding.
            if len(evaluations) == evaluation:
                patch.setattr(dev_report, "BATCH_ANCHORS", 1)
                patch.setattr(dev_report, "build_batch", interrupted_batch)
            return original_evaluate(**kwargs)

        patch.setattr(train_drafter, "evaluate", interrupted)
        assert _train(run, cache_path, capture, **LONG) == 130

    # The evaluation has 3 anchors, so a single batch of one anchor means it was abandoned.
    assert len(batches) == 1
    assert _checkpoints(run) == [f"step-{step:08d}"]
    assert step not in _reports(run)
    _assert_resumes_to(run, uninterrupted, cache_path, capture)


def _copy_run(finished, tmp_path, *, without_checkpoints=()):
    run = tmp_path / "run"
    shutil.copytree(finished[0], run)
    for step in without_checkpoints:
        shutil.rmtree(run / "checkpoints" / f"step-{step:08d}")
    return run


def _drop_dev_line(run, step):
    kept = [line for line in _metrics(run) if not (line["kind"] == "dev" and line["step"] == step)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in kept))


def test_a_resume_trims_the_metrics_and_makes_the_missing_dev_report(finished, tmp_path, cache_path, capture):
    run = _copy_run(finished, tmp_path, without_checkpoints=[3])
    _drop_dev_line(run, 2)
    with open(run / "metrics.jsonl", "a") as file:
        file.write('{"kind": "train", "st')

    assert _train(run, cache_path, capture) == 0

    assert _line_keys(run) == _line_keys(finished[0])
    assert _reports(run) == _reports(finished[0])
    _assert_same_checkpoint(finished[0], run, 3)


def test_a_run_without_a_checkpoint_starts_at_step_0(finished, tmp_path, cache_path, capture):
    run = _copy_run(finished, tmp_path, without_checkpoints=[2, 3])

    assert _train(run, cache_path, capture) == 0

    assert _line_keys(run) == _line_keys(finished[0])
    _assert_same_checkpoint(finished[0], run, 3)


def test_a_finished_run_is_reported_and_left_as_it_is(finished, tmp_path, cache_path, capture, capsys):
    run = _copy_run(finished, tmp_path)
    before = _files(run)

    assert _train(run, cache_path, capture) == 0

    assert "already complete" in capsys.readouterr().err
    assert _files(run) == before


def test_paths_intervals_and_memory_limits_may_change(finished, tmp_path, cache_path, capture):
    run = _copy_run(finished, tmp_path, without_checkpoints=[3])
    moved_cache = shutil.copytree(cache_path, tmp_path / "moved-cache")
    moved_capture = shutil.copytree(capture, tmp_path / "moved-capture")
    changed = {"checkpoint_every": 1, "dev_every": 1, "log_every": 1, "max_anchors_per_session": 2}

    assert _train(run, moved_cache, moved_capture, expert_budget_gb=4, **changed) == 0

    _assert_same_checkpoint(finished[0], run, 3)


@pytest.mark.parametrize(
    "change, field",
    [("setting", "settings.lr"), ("cache", "cache_sha256"), ("capture", "captures[0].fit_sessions_sha256")],
)
def test_a_resume_with_other_inputs_is_refused(
    finished, tmp_path, cache, cache_path, capture, capsys, change, field
):
    run = _copy_run(finished, tmp_path, without_checkpoints=[3])
    options = {}
    if change == "setting":
        options["lr"] = 2e-3
    elif change == "cache":
        cache_path = build_training_cache(tmp_path / "other")
    else:
        capture = shutil.copytree(capture, tmp_path / "grown")
        write_capture(capture, cache=cache, sessions=[CaptureSession("fit-py-2", VERIFIES, seed=3)])
    before = _files(run)

    code = _train(run, cache_path, capture, **options)

    _refused(capsys, code, f"{field} differs")
    assert _files(run) == before


@pytest.mark.parametrize("device", ["no-such-device", "cuda:99", "meta"])
def test_a_device_that_cannot_be_used_is_refused(tmp_path, cache_path, capture, capsys, device):
    code = _train(tmp_path / "run", cache_path, capture, device=device)

    _refused(capsys, code, f"--device {device}")
    assert not (tmp_path / "run").exists()


def test_a_budget_that_is_not_a_finite_number_of_bytes_is_refused(tmp_path, cache_path, capture, capsys):
    code = _train(tmp_path / "run", cache_path, capture, expert_budget_gb="1e300")

    _refused(capsys, code, "--expert-budget-gb")
    assert not (tmp_path / "run").exists()


@pytest.fixture
def read_only():
    """Take write permission from a path for the length of the test."""
    if os.geteuid() == 0:
        pytest.skip("root writes to read-only paths")
    changed = []

    def take(path):
        changed.append((path, path.stat().st_mode))
        path.chmod(path.stat().st_mode & ~0o222)

    yield take
    for path, mode in changed:
        path.chmod(mode)


@pytest.mark.parametrize("parent", ["file", "read-only", "symlink loop"])
def test_a_run_directory_that_cannot_be_created_is_refused(tmp_path, cache_path, capture, capsys, read_only, parent):
    path = tmp_path / "parent"
    if parent == "file":
        path.write_text("mine")
    elif parent == "read-only":
        path.mkdir()
        read_only(path)
    else:
        path.symlink_to(path)

    code = _train(path / "run", cache_path, capture)

    _refused(capsys, code, str(path))


@pytest.mark.parametrize("name", ["checkpoints", "metrics.jsonl"])
def test_a_resume_that_cannot_write_is_refused_before_a_step(
    finished, tmp_path, cache_path, capture, capsys, read_only, name
):
    run = _copy_run(finished, tmp_path, without_checkpoints=[3])
    before = _files(run)
    read_only(run / name)

    code = _train(run, cache_path, capture)

    _refused(capsys, code, name)
    assert _files(run) == before


def test_a_cache_that_is_a_file_is_refused(tmp_path, capture, capsys):
    (tmp_path / "cache").write_text("not a directory")

    code = _train(tmp_path / "run", tmp_path / "cache", capture)

    _refused(capsys, code, str(tmp_path / "cache"))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("inside", ["capture", "cache"])
def test_a_run_directory_inside_an_input_is_refused(cache_path, capture, capsys, inside):
    out = {"capture": capture, "cache": cache_path}[inside] / "run"

    code = _train(out, cache_path, capture)

    _refused(capsys, code, "inside")
    assert not out.exists()


def test_a_budget_below_one_expert_is_refused(tmp_path, cache_path, capture, capsys):
    code = _train(tmp_path / "run", cache_path, capture, expert_budget_gb=1e-9)

    _refused(capsys, code, "below one expert")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "option, value",
    [
        ("steps", 0),
        ("batch_size", 0),
        ("checkpoint_every", 0),
        ("dev_every", -1),
        ("log_every", 0),
        ("max_anchors_per_session", 0),
        ("expert_budget_gb", 0),
        ("expert_budget_gb", "nan"),
        ("lr", 0),
        ("position_decay", 0),
        ("tv_weight", -1),
        ("tv_weight", "nan"),
        ("tv_weight", "inf"),
        ("warmup_steps", -1),
        ("train", "plain,routed"),
    ],
)
def test_a_value_out_of_range_is_refused(tmp_path, cache_path, capture, capsys, option, value):
    with pytest.raises(SystemExit) as exit_info:
        _train(tmp_path / "run", cache_path, capture, **{option: value})

    assert exit_info.value.code == 2
    assert f"--{option.replace('_', '-')}" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
