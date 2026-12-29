"""The dev report: expected acceptance and tokens per verify on dev sessions, and its command."""

import json
import os
from types import SimpleNamespace

import dev_report
import drafter_attention
import numpy as np
import pytest
import torch
from dense_cache import open_cache
from dev_report import evaluate, main
from expert_provider import CachedExperts
from fake_capture import CaptureSession, build_training_cache, write_capture
from fake_sessions import Verify, write_session
from offline_drafter import OfflineDrafter
from training_checkpoint import provenance_record, save_checkpoint
from training_data import SessionAnchors, read_training_data
from weight_groups import group_names

PROMPT_LEN = 6
# Accepted drafts 3, 0, 2: G is 9, so generated indices 0 to 7 are anchors and only 0 to 3 have all five target rows.
VERIFIES = [Verify(3), Verify(0), Verify(2)]
GENERATED = 9
# The stub drafter's probability of each of the ids 0 to 3, per draft position; the ids 4 to 7 share the rest.
FULL_Q = (0.2, 0.15, 0.1, 0.05, 0.25)
UNIFORM_Q = 0.125
# Against a uniform target on the ids 0 to 3, and on the ids 4 to 7.
PY_ACCEPTANCE = (0.8, 0.6, 0.4, 0.2, 1.0)
RS_ACCEPTANCE = (0.2, 0.4, 0.6, 0.8, 0.0)
PY_TOKENS = 1 + 0.8 + 0.48 + 0.192 + 0.0384 + 0.0384
RS_TOKENS = 1 + 0.2 + 0.08 + 0.048 + 0.0384
PARTIAL_ACCEPTANCE = 0.5


class StubDrafter:
    """FULL_Q for the anchors with all target rows, UNIFORM_Q for the others; records what it is asked."""

    def __init__(self):
        self.anchor_positions = []
        self.fp8_key_store = []

    def __call__(self, *, anchor_positions, fp8_key_store=None, **inputs):
        self.anchor_positions.append(anchor_positions.tolist())
        self.fp8_key_store.append(fp8_key_store)
        full = (anchor_positions < PROMPT_LEN + 4)[:, None]
        q = torch.where(full, torch.tensor(FULL_Q, dtype=torch.float64), UNIFORM_Q)[..., None].expand(-1, -1, 4)
        return SimpleNamespace(step_logits=torch.cat([q, 0.25 - q], dim=-1).log())


def _session(root, *, session_id, group, first_id=0, temperature=1.0):
    """A published session whose target is uniform over the ids first_id to first_id + 3."""
    path = write_session(
        root,
        session_id=session_id,
        prompt_len=PROMPT_LEN,
        window=4,
        verifies=VERIFIES,
        response_len=GENERATED,
        arrays={
            "target_topk_ids.i32": np.tile(np.arange(first_id, first_id + 4, dtype=np.int32), (GENERATED, 1)),
            "target_topk_logits.f32": np.zeros((GENERATED, 4), dtype=np.float32),
        },
    )
    return SessionAnchors(
        path=path,
        session_id=session_id,
        group=group,
        prompt_len=PROMPT_LEN,
        response_len=GENERATED,
        window=4,
        temperature=temperature,
        sts_temperatures=None,
        first_anchor=0,
        num_anchors=GENERATED - 1,
    )


def _two_groups(root):
    return [_session(root, session_id="s0", group="py"), _session(root, session_id="s1", group="rs", first_id=4)]


def _position_means(full):
    # Position k has the 4 full anchors and the 4 - k partial anchors that still have a target row there.
    return [(4 * value + (4 - k) * PARTIAL_ACCEPTANCE) / (8 - k) for k, value in enumerate(full)]


def _means(figures):
    return [position["mean"] for position in figures["positions"]]


def _counts(figures):
    return [position["count"] for position in figures["positions"]]


def test_the_figures_of_every_group_match_the_hand_values(tmp_path):
    drafter = StubDrafter()

    section = evaluate(drafter=drafter, sessions=_two_groups(tmp_path), device="cpu", max_anchors_per_session=None)

    py, rs, pooled = section["groups"]["py"], section["groups"]["rs"], section["pooled"]
    assert sorted(section["groups"]) == ["py", "rs"]
    assert py["anchors"] == rs["anchors"] == 8 and pooled["anchors"] == 16
    assert _counts(py) == _counts(rs) == [8, 7, 6, 5, 4]
    assert _counts(pooled) == [16, 14, 12, 10, 8]
    assert _means(py) == pytest.approx(_position_means(PY_ACCEPTANCE))
    assert _means(rs) == pytest.approx(_position_means(RS_ACCEPTANCE))
    assert _means(pooled) == pytest.approx(
        [(a + b) / 2 for a, b in zip(_position_means(PY_ACCEPTANCE), _position_means(RS_ACCEPTANCE))]
    )
    assert py["tokens_per_verify"] == {"count": 4, "mean": pytest.approx(PY_TOKENS)}
    assert rs["tokens_per_verify"] == {"count": 4, "mean": pytest.approx(RS_TOKENS)}
    assert pooled["tokens_per_verify"] == {"count": 8, "mean": pytest.approx((PY_TOKENS + RS_TOKENS) / 2)}
    assert drafter.fp8_key_store and all(value is True for value in drafter.fp8_key_store)
    assert section == json.loads(json.dumps(section))


def test_acceptance_is_at_the_sessions_request_temperature(tmp_path):
    session = _session(tmp_path, session_id="s0", group="py", temperature=0.5)

    section = evaluate(drafter=StubDrafter(), sessions=[session], device="cpu", max_anchors_per_session=1)

    # At temperature 0.5 the drafter's probabilities are squared: 0.04 on each target id, 0.0025 on each other.
    assert _means(section["pooled"])[0] == pytest.approx(0.16 / 0.17)


def test_no_anchors_give_counts_of_zero():
    section = evaluate(drafter=StubDrafter(), sessions=[], device="cpu", max_anchors_per_session=None)

    assert section["groups"] == {}
    assert section["pooled"]["anchors"] == 0
    assert section["pooled"]["tokens_per_verify"] == {"count": 0, "mean": None}


def test_the_capped_subset_is_evenly_spaced_and_fixed(tmp_path):
    sessions = [_session(tmp_path, session_id="s0", group="py")]
    first, second = StubDrafter(), StubDrafter()

    sections = [
        evaluate(drafter=drafter, sessions=sessions, device="cpu", max_anchors_per_session=3)
        for drafter in (first, second)
    ]

    # Generated indices 0, 2 and 5 of the eight.
    assert first.anchor_positions == second.anchor_positions == [[6, 8, 11]]
    assert sections[0] == sections[1]
    assert sections[0]["pooled"]["anchors"] == 3


def test_a_stop_between_batches_returns_nothing(tmp_path):
    drafter = StubDrafter()
    answers = iter([False, True])

    section = evaluate(
        drafter=drafter,
        sessions=_two_groups(tmp_path),
        device="cpu",
        max_anchors_per_session=None,
        should_stop=lambda: next(answers),
    )

    assert section is None
    assert len(drafter.anchor_positions) == 1


@pytest.fixture(scope="module")
def cache_path(tmp_path_factory):
    return build_training_cache(tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def cache(cache_path):
    return open_cache(cache_path)


def _drafter(cache):
    experts = CachedExperts(cache=cache, device="cpu", budget_bytes=1 << 30)
    return OfflineDrafter(cache=cache, experts=experts, device="cpu")


def _dev_sessions():
    return [
        CaptureSession("dev-py-1", VERIFIES, seed=1),
        CaptureSession("dev-rs-1", VERIFIES, temperature=1.0, seed=2),
    ]


@pytest.fixture(scope="module")
def capture(tmp_path_factory, cache):
    return write_capture(tmp_path_factory.mktemp("capture"), cache=cache, sessions=_dev_sessions())


def test_the_fp8_store_is_used_and_no_gradient_is_recorded(cache, capture, monkeypatch):
    data = read_training_data(capture_dirs=[capture], cache=cache, require="dev")
    stored, outputs = [], []
    original = drafter_attention.fp8_key_store

    def counted(**kwargs):
        stored.append(kwargs["keys"].shape)
        return original(**kwargs)

    monkeypatch.setattr(drafter_attention, "fp8_key_store", counted)
    drafter = _drafter(cache)

    def spy(**kwargs):
        outputs.append(drafter(**kwargs))
        return outputs[-1]

    evaluate(drafter=spy, sessions=data.dev, device="cpu", max_anchors_per_session=2)

    assert len(stored) == cache.model.num_stages * len(outputs) > 0
    assert not any(output.step_logits.requires_grad for output in outputs)
    assert all(value.grad is None for value in drafter.trainable_tensors().values())


def _report(tmp_path, cache_path, *captures, extra=(), name="report.json"):
    out = tmp_path / name
    arguments = [item for capture in captures for item in ("--capture-dir", str(capture))]
    code = main([*arguments, "--cache", str(cache_path), "--out", str(out), *extra])
    return code, out


def test_fit_sessions_never_enter_the_figures(tmp_path, cache, cache_path, capture):
    fit = CaptureSession("fit-py-1", VERIFIES, seed=3)
    mixed = write_capture(tmp_path / "mixed", cache=cache, sessions=[fit, *_dev_sessions()])

    code, out = _report(tmp_path, cache_path, capture, name="dev.json")
    mixed_code, mixed_out = _report(tmp_path, cache_path, mixed, name="mixed.json")

    assert code == mixed_code == 0
    report, mixed_report = json.loads(out.read_text()), json.loads(mixed_out.read_text())
    assert report["start"] == mixed_report["start"]
    assert report["anchors"] == mixed_report["anchors"]
    assert report["anchors"]["used"] == report["start"]["pooled"]["anchors"] == 16
    assert report["cache"]["manifest_sha256"] == cache.manifest_sha256
    assert report["captures"][0]["path"] == str(capture.resolve())
    assert report["max_anchors_per_session"] is None
    assert "checkpoint" not in report


def _checkpoint(run_dir, cache, *, cache_sha256=None):
    """A checkpoint of the plain group with a changed Markov head; returns its path and the drafter that holds it."""
    drafter = _drafter(cache)
    trainable = drafter.trainable_tensors()
    name = "markov_head.markov_w2.weight"
    with torch.no_grad():
        trainable[name] += 3 * torch.randn(trainable[name].shape, generator=torch.Generator().manual_seed(0))
    record = provenance_record(
        cache_sha256=cache_sha256 or cache.manifest_sha256,
        captures=[],
        groups=["plain"],
        settings={},
        device_type="cpu",
    )
    path = save_checkpoint(
        run_dir=run_dir,
        step=3,
        sampling_position=24,
        weights={key: trainable[key] for key in group_names(model=cache.model, groups=["plain"])},
        optimizer_state={name: {"step": torch.tensor(3.0)}},
        schedule={},
        record=record,
    )
    return path, drafter


def test_a_checkpoint_is_reported_beside_the_start_on_the_same_anchors(tmp_path, cache, cache_path, capture):
    path, changed = _checkpoint(tmp_path / "run", cache)
    cap = ("--max-anchors-per-session", "3")

    code, out = _report(tmp_path, cache_path, capture, extra=(*cap, "--checkpoint", str(path)))
    _, start_out = _report(tmp_path, cache_path, capture, extra=cap, name="start.json")

    assert code == 0
    report = json.loads(out.read_text())
    data = read_training_data(capture_dirs=[capture], cache=cache, require="dev")
    expected = evaluate(drafter=changed, sessions=data.dev, device="cpu", max_anchors_per_session=3)
    assert report["start"] == json.loads(start_out.read_text())["start"]
    assert report["checkpoint"]["step"] == 3
    assert report["checkpoint"]["record"]["groups"] == ["plain"]
    assert report["checkpoint"]["pooled"] == expected["pooled"]
    assert report["checkpoint"]["groups"] == expected["groups"]
    assert report["checkpoint"]["pooled"]["anchors"] == report["start"]["pooled"]["anchors"] == 6
    assert report["checkpoint"]["pooled"] != report["start"]["pooled"]


def _refused(capsys, code, match):
    assert code == 2
    error = capsys.readouterr().err
    assert error.startswith("refused: ") and match in error


def test_an_existing_output_is_refused_and_kept(tmp_path, cache_path, capture, capsys):
    (tmp_path / "report.json").write_text("kept")

    code, out = _report(tmp_path, cache_path, capture)

    _refused(capsys, code, "report.json")
    assert out.read_text() == "kept"


def test_an_output_inside_an_input_is_refused(tmp_path, cache_path, capture, capsys):
    code, out = _report(capture, cache_path, capture)

    _refused(capsys, code, "report.json")
    assert not out.exists()


def test_a_capture_without_a_dev_anchor_is_refused(tmp_path, cache, cache_path, capsys):
    fit = write_capture(tmp_path / "fit", cache=cache, sessions=[CaptureSession("fit-py-1", VERIFIES)])

    code, out = _report(tmp_path, cache_path, fit)

    _refused(capsys, code, "no usable dev anchor")
    assert not out.exists()


def test_a_checkpoint_of_another_cache_is_refused(tmp_path, cache, cache_path, capture, capsys):
    path, _ = _checkpoint(tmp_path / "run", cache, cache_sha256="0" * 64)

    code, out = _report(tmp_path, cache_path, capture, extra=("--checkpoint", str(path)))

    _refused(capsys, code, "cache_sha256")
    assert not out.exists()


def test_an_expert_budget_below_one_expert_is_refused(tmp_path, cache_path, capture, capsys):
    code, out = _report(tmp_path, cache_path, capture, extra=("--expert-budget-gb", "0"))

    _refused(capsys, code, "budget")
    assert not out.exists()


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


def _never(*args, **kwargs):
    raise AssertionError("refused only after the capture was read")


@pytest.mark.parametrize("parent", ["file", "read-only", "symlink loop"])
def test_an_output_that_cannot_be_written_is_refused_before_the_capture_is_read(
    tmp_path, cache_path, capture, capsys, monkeypatch, read_only, parent
):
    monkeypatch.setattr(dev_report, "read_training_data", _never)
    path = tmp_path / "parent"
    if parent == "file":
        path.write_text("mine")
    elif parent == "read-only":
        path.mkdir()
        read_only(path)
    else:
        path.symlink_to(path)

    code, _ = _report(path, cache_path, capture)

    _refused(capsys, code, str(path))


@pytest.mark.parametrize("device", ["no-such-device", "cuda:99", "meta"])
def test_a_device_that_cannot_be_used_is_refused(tmp_path, cache_path, capture, capsys, monkeypatch, device):
    monkeypatch.setattr(dev_report, "read_training_data", _never)

    code, out = _report(tmp_path, cache_path, capture, extra=("--device", device))

    _refused(capsys, code, f"--device {device}")
    assert not out.exists()


@pytest.mark.parametrize("budget", ["nan", "inf", "1e300"])
def test_a_budget_that_is_not_a_finite_number_of_bytes_is_refused(tmp_path, cache_path, capture, capsys, budget):
    code, out = _report(tmp_path, cache_path, capture, extra=("--expert-budget-gb", budget))

    _refused(capsys, code, "--expert-budget-gb")
    assert not out.exists()


@pytest.mark.parametrize("option", ["--cache", "--checkpoint"])
def test_an_input_that_is_a_file_is_refused(tmp_path, cache_path, capture, capsys, option):
    path = tmp_path / "file"
    path.write_text("not a directory")

    # The later occurrence of an option wins.
    code, out = _report(tmp_path, cache_path, capture, extra=(option, str(path)))

    _refused(capsys, code, str(path))
    assert not out.exists()

