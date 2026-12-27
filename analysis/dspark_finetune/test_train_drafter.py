"""The trainer command on the synthetic draft: its run directory, metrics, dev reports and checkpoints."""

import hashlib
import json
import math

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


def test_an_existing_run_directory_is_refused_and_kept(tmp_path, cache_path, capture, capsys):
    (tmp_path / "run").mkdir()

    code = _train(tmp_path / "run", cache_path, capture)

    _refused(capsys, code, "already exists")
    assert list((tmp_path / "run").iterdir()) == []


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
