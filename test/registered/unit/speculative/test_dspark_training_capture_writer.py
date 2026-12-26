"""The training capture's session writer: bytes on disk, atomic publish, blocking and writer errors."""

import hashlib
import json
import threading

import numpy as np
import pytest

from sglang.srt.speculative.dspark_components import dspark_training_capture as capture
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOKENS = "tokens.i32"


@pytest.fixture
def writer(tmp_path):
    writer = capture.SessionWriter(capture_dir=str(tmp_path), queue_size=8)
    yield writer
    writer.close()


def _tokens(*values):
    return {TOKENS: np.array(values, dtype=np.int32)}


class _Stall:
    """Holds the writer thread inside its append until released, then fails if asked to."""

    def __init__(self, monkeypatch, error=None):
        self.entered = threading.Event()
        self.release = threading.Event()
        append = capture.SessionWriter._append

        def stalled(writer, *args, **kwargs):
            self.entered.set()
            assert self.release.wait(timeout=30)
            if error is not None:
                raise error
            append(writer, *args, **kwargs)

        monkeypatch.setattr(capture.SessionWriter, "_append", stalled)


def _fill_queue(writer, stall):
    """Leave the thread stalled on one append, the one-slot queue full and a third append blocked."""
    writer.open_session(session_id="s")
    writer.append(session_id="s", arrays=_tokens(1))
    assert stall.entered.wait(timeout=30)
    writer.append(session_id="s", arrays=_tokens(2))
    blocked = threading.Thread(
        target=writer.append,
        kwargs={"session_id": "s", "arrays": _tokens(3)},
        daemon=True,
    )
    blocked.start()
    blocked.join(timeout=0.2)
    assert blocked.is_alive()
    return blocked


def test_published_session_holds_the_appended_bytes_and_their_hashes(tmp_path, writer):
    bits = np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000
    logits = np.array([[1.5, -2.25], [np.inf, -0.0]], dtype=np.float32)
    writer.open_session(session_id="s")
    writer.append(session_id="s", arrays={"features.bf16": bits[:1]})
    # Big-endian and non-contiguous inputs still land as little-endian row-major.
    writer.append(
        session_id="s",
        arrays={
            "features.bf16": bits[1:].astype(">u2"),
            "target_topk_logits.f32": np.asfortranarray(logits),
        },
    )
    writer.publish(session_id="s", meta={"session_id": "s", "num_rows": 3})
    writer.close()

    session = tmp_path / "sessions" / "s"
    expected = {name: b"" for name in capture.SESSION_ARRAY_DTYPES}
    expected["features.bf16"] = bits.astype("<u2").tobytes()
    expected["target_topk_logits.f32"] = logits.astype("<f4").tobytes()
    on_disk = {p.name: p.read_bytes() for p in session.iterdir()}
    meta = json.loads(on_disk.pop("meta.json"))
    assert on_disk == expected
    assert meta == {
        "session_id": "s",
        "num_rows": 3,
        "files": {
            name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in expected.items()
        },
    }
    assert not (tmp_path / "partial" / "s").exists()


def test_probe_appends_publish_one_file_with_its_total_shape(tmp_path, writer):
    logits = np.arange(18, dtype=np.float32).reshape(3, 2, 3)
    confidence = np.array([[0.25, 0.5]], dtype=np.float32)
    writer.open_session(session_id="s")
    writer.append(session_id="s", arrays={"probe_step_logits.f32": logits[:1]})
    writer.append(
        session_id="s",
        arrays={
            "probe_step_logits.f32": logits[1:],
            "probe_confidence.f32": confidence,
        },
    )
    writer.publish(session_id="s", meta={})
    writer.close()

    session = tmp_path / "sessions" / "s"
    records = json.loads((session / "meta.json").read_text())["files"]
    for name, array in (
        ("probe_step_logits.f32", logits),
        ("probe_confidence.f32", confidence),
    ):
        data = array.tobytes()
        assert (session / name).read_bytes() == data
        assert records[name] == {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "shape": list(array.shape),
        }


def test_array_files_are_the_format_s_fifteen():
    assert {name: d.str for name, d in capture.SESSION_ARRAY_DTYPES.items()} == {
        "features.bf16": "<u2",
        "positions.i32": "<i4",
        "tokens.i32": "<i4",
        "generated_tokens.i32": "<i4",
        "target_topk_ids.i32": "<i4",
        "target_topk_logits.f32": "<f4",
        "target_logsumexp.f32": "<f4",
        "verify_anchor_positions.i32": "<i4",
        "verify_widths.i32": "<i4",
        "verify_num_correct_drafts.i32": "<i4",
        "verify_bonus_tokens.i32": "<i4",
        "verify_draft_probs_present.u8": "|u1",
        "verify_proposed_tokens.i32": "<i4",
        "draft_topk_ids.i32": "<i4",
        "draft_topk_probs.f32": "<f4",
    }


def test_a_stopped_writer_leaves_only_partial(tmp_path, writer):
    writer.open_session(session_id="s")
    writer.append(session_id="s", arrays=_tokens(1, 2))
    writer.close()

    assert list((tmp_path / "sessions").iterdir()) == []
    assert (tmp_path / "partial" / "s" / TOKENS).stat().st_size == 8
    assert not (tmp_path / "partial" / "s" / "meta.json").exists()


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_an_array_of_another_dtype_is_refused_not_cast(tmp_path, writer, dtype):
    writer.open_session(session_id="s")
    with pytest.raises(ValueError, match="tokens.i32"):
        writer.append(session_id="s", arrays={TOKENS: np.array([1], dtype=dtype)})
    writer.close()

    assert (tmp_path / "partial" / "s" / TOKENS).read_bytes() == b""


def test_a_probe_array_of_another_dtype_is_refused_not_cast(writer):
    writer.open_session(session_id="s")
    wide = np.zeros((1, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="probe_confidence.f32"):
        writer.append(session_id="s", arrays={"probe_confidence.f32": wide})


def test_a_full_queue_blocks_the_caller_and_loses_nothing(tmp_path, monkeypatch):
    stall = _Stall(monkeypatch)
    writer = capture.SessionWriter(capture_dir=str(tmp_path), queue_size=1)
    blocked = _fill_queue(writer, stall)

    stall.release.set()
    blocked.join(timeout=30)
    assert not blocked.is_alive()
    writer.publish(session_id="s", meta={})
    writer.close()

    data = (tmp_path / "sessions" / "s" / TOKENS).read_bytes()
    assert np.frombuffer(data, dtype="<i4").tolist() == [1, 2, 3]


def test_a_writer_error_wakes_a_blocked_put_and_is_raised_with_its_cause(
    tmp_path, monkeypatch
):
    error = OSError("disk full")
    stall = _Stall(monkeypatch, error=error)
    writer = capture.SessionWriter(capture_dir=str(tmp_path), queue_size=1)
    blocked = _fill_queue(writer, stall)

    stall.release.set()
    blocked.join(timeout=30)
    assert not blocked.is_alive()

    calls = [
        lambda: writer.open_session(session_id="t"),
        lambda: writer.append(session_id="s", arrays=_tokens(4)),
        lambda: writer.publish(session_id="s", meta={}),
        lambda: writer.drop(session_id="s", reason="abort"),
        lambda: writer.session_exists(session_id="s"),
        writer.raise_if_failed,
        writer.close,
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="disk full") as raised:
            call()
        assert raised.value.__cause__ is error
    assert list((tmp_path / "sessions").iterdir()) == []


def test_drop_removes_the_partial_directory_and_logs_each_reason(tmp_path, writer):
    writer.open_session(session_id="s")
    writer.append(session_id="s", arrays=_tokens(1))
    probe = np.zeros((1, 2), dtype=np.float32)
    writer.append(session_id="s", arrays={"probe_confidence.f32": probe})
    writer.drop(session_id="s", reason="abort")
    writer.drop(session_id="never-opened", reason="grammar")
    writer.close()

    assert list((tmp_path / "partial").iterdir()) == []
    lines = (tmp_path / "unrecorded.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"session_id": "s", "reason": "abort"},
        {"session_id": "never-opened", "reason": "grammar"},
    ]


def test_drop_of_an_id_it_did_not_open_removes_nothing(tmp_path, writer):
    leftover = tmp_path / "partial" / "old"
    leftover.mkdir()
    writer.drop(session_id="old", reason="already present")
    # An unsafe id is a reason to drop, and must not name a directory to delete.
    writer.drop(session_id="..", reason="unsafe id")
    writer.close()

    assert leftover.is_dir()


@pytest.mark.parametrize("folder", ["partial", "sessions", "rejected"])
def test_session_exists_looks_in_every_session_folder(tmp_path, writer, folder):
    assert not writer.session_exists(session_id="s")
    (tmp_path / folder / "s").mkdir(parents=True)
    assert writer.session_exists(session_id="s")


def test_a_queued_session_already_exists(tmp_path, monkeypatch):
    stall = _Stall(monkeypatch)
    writer = capture.SessionWriter(capture_dir=str(tmp_path), queue_size=8)
    writer.open_session(session_id="a")
    writer.append(session_id="a", arrays=_tokens(1))
    assert stall.entered.wait(timeout=30)
    writer.open_session(session_id="b")

    assert writer.session_exists(session_id="b")
    stall.release.set()
    writer.close()
