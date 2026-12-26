import hashlib
import json

import numpy as np
import pytest
from capture_reader import ARRAY_DTYPES, SessionError, iter_sessions, load_session
from fake_sessions import Verify, write_session

PROMPT_LEN = 20
WINDOW = 8
VERIFIES = [
    Verify(num_correct_drafts=5),
    Verify(num_correct_drafts=2, width=3, draft_probs_present=False),
    Verify(num_correct_drafts=0),
]
# 1 + sum(num_correct_drafts + 1)
GENERATED = 11
TEMPERATURES = [1.0, 1.5, 2.0, 1.0, 1.0]


def _write(*, capture_dir, session_id="p.a1", verifies=VERIFIES, **overrides):
    overrides.setdefault("response_len", GENERATED if verifies else 1)
    return write_session(
        capture_dir=capture_dir,
        session_id=session_id,
        prompt_len=PROMPT_LEN,
        window=WINDOW,
        verifies=verifies,
        **overrides,
    )


def _edit_meta(*, path, **changes):
    meta = json.loads((path / "meta.json").read_text())
    meta.update(changes)
    (path / "meta.json").write_text(json.dumps(meta))


def _corrupt(*, path, name, edit):
    """Change one array and refresh its record, so only a semantic check can fire."""
    array = np.fromfile(path / name, dtype=ARRAY_DTYPES[name])
    data = edit(array).tobytes()
    (path / name).write_bytes(data)
    meta = json.loads((path / "meta.json").read_text())
    meta["files"][name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (path / "meta.json").write_text(json.dumps(meta))


def _set(*, index, value):
    def edit(array):
        array[index] = value
        return array

    return edit


def _assert_rejected(*, path, check):
    with pytest.raises(SessionError) as info:
        load_session(path)
    assert (info.value.session, info.value.check) == (path.name, check)
    assert path.name in str(info.value) and check in str(info.value)


def _assert_same_bits(*, session, path):
    for name in ARRAY_DTYPES:
        array = getattr(session, name.split(".")[0])
        assert array.tobytes() == (path / name).read_bytes(), name


def test_valid_session_loads_with_the_same_bits(tmp_path):
    path = _write(capture_dir=tmp_path)
    session = load_session(path)

    _assert_same_bits(session=session, path=path)
    rows = WINDOW + GENERATED - 1
    assert session.features.shape == (rows, 3 * session.meta["values_per_layer"])
    assert not session.features.flags.writeable
    assert session.verify_proposed_tokens.shape == (len(VERIFIES), 5)
    assert session.draft_topk_probs.shape == (len(VERIFIES), 5, 2)
    assert session.target_topk_ids.shape == (GENERATED, 4)
    assert session.verify_num_correct_drafts.tolist() == [5, 2, 0]


def test_session_without_verifies_loads(tmp_path):
    path = _write(capture_dir=tmp_path, verifies=[])
    session = load_session(path)

    _assert_same_bits(session=session, path=path)
    assert session.verify_proposed_tokens.shape == (0, 5)
    assert session.generated_tokens.shape == (1,)
    assert session.positions.tolist() == list(range(PROMPT_LEN - WINDOW, PROMPT_LEN))


@pytest.mark.parametrize("absent", [3, WINDOW])
def test_session_with_absent_window_rows_loads(tmp_path, absent):
    path = _write(capture_dir=tmp_path, verifies=[], window_rows_absent=absent)
    session = load_session(path)

    _assert_same_bits(session=session, path=path)
    assert len(session.features) == WINDOW - absent


def _flip_byte(path):
    data = bytearray((path / "features.bf16").read_bytes())
    data[5] ^= 1
    (path / "features.bf16").write_bytes(bytes(data))


def _short_file(path):
    data = (path / "tokens.i32").read_bytes()
    (path / "tokens.i32").write_bytes(data[:-4])


@pytest.mark.parametrize(
    "damage, check",
    [
        (_flip_byte, "sha256"),
        (_short_file, "size"),
        (lambda path: (path / "positions.i32").unlink(), "file_set"),
        (lambda path: (path / "extra").write_bytes(b""), "file_set"),
        (lambda path: (path / "meta.json").write_text("{"), "meta"),
        (lambda path: _edit_meta(path=path, schema_version=3), "schema_version"),
        (lambda path: _edit_meta(path=path, num_generated_tokens=GENERATED - 1), "size"),
        (lambda path: _edit_meta(path=path, window_rows_absent=1), "counts"),
        (lambda path: _corrupt(path=path, name="positions.i32", edit=_set(index=3, value=99)), "positions"),
        (lambda path: _corrupt(path=path, name="positions.i32", edit=lambda a: a + 1), "positions"),
        (
            lambda path: _corrupt(
                path=path, name="verify_anchor_positions.i32", edit=_set(index=1, value=0)
            ),
            "anchors",
        ),
        (lambda path: _corrupt(path=path, name="verify_widths.i32", edit=_set(index=2, value=7)), "widths"),
        (lambda path: _corrupt(path=path, name="verify_widths.i32", edit=_set(index=1, value=2)), "widths"),
        (
            lambda path: _corrupt(
                path=path, name="verify_bonus_tokens.i32", edit=_set(index=1, value=7)
            ),
            "generated_tokens",
        ),
        (lambda path: _corrupt(path=path, name="tokens.i32", edit=_set(index=-1, value=7)), "feature_tokens"),
        (lambda path: _edit_meta(path=path, response_len=GENERATED + 1), "response_len"),
        (lambda path: _edit_meta(path=path, response_len=0), "response_len"),
        (
            lambda path: _edit_meta(path=path, verifies_without_draft_probs=0),
            "draft_probs_present",
        ),
    ],
)
def test_broken_session_is_rejected_by_name(tmp_path, damage, check):
    path = _write(capture_dir=tmp_path)
    damage(path)

    _assert_rejected(path=path, check=check)


@pytest.mark.parametrize(
    "changes",
    [
        {"files": []},
        {"files": {name: {} for name in ARRAY_DTYPES}},
        {"files": {name: 1 for name in ARRAY_DTYPES}},
        {"num_rows": "8"},
        {"response_len": 2.0},
        {"target_layer_ids": 3},
    ],
    ids=["files_list", "no_size", "record_int", "str_count", "float_count", "layers"],
)
def test_malformed_meta_is_rejected_by_name(tmp_path, changes):
    path = _write(capture_dir=tmp_path)
    _edit_meta(path=path, **changes)

    _assert_rejected(path=path, check="meta")


@pytest.mark.parametrize("block_size", [-1, 10**30], ids=["negative", "huge"])
def test_block_size_numpy_cannot_shape_is_rejected_by_name(tmp_path, block_size):
    # Without verifies the files stay empty, so the size check passes.
    path = _write(capture_dir=tmp_path, verifies=[])
    _edit_meta(path=path, block_size=block_size)

    _assert_rejected(path=path, check="meta")


def test_iter_sessions_walks_published_sessions_only(tmp_path):
    assert list(iter_sessions(tmp_path)) == []
    for session_id in ("b.a1", "a.a1"):
        _write(capture_dir=tmp_path, session_id=session_id)
    for folder in ("partial", "rejected"):
        stray = _write(capture_dir=tmp_path, session_id=f"{folder}.a1")
        (tmp_path / folder).mkdir(exist_ok=True)
        stray.rename(tmp_path / folder / stray.name)

    ids = [session.meta["session_id"] for session in iter_sessions(tmp_path)]

    assert ids == ["a.a1", "b.a1"]


def _probes(*, count, vocabulary=6):
    logits = np.arange(count * 5 * vocabulary, dtype=np.float32) / 7
    return {
        "schema_version": 2,
        "sts_temperatures": TEMPERATURES,
        "probe_step_logits": logits.reshape(count, 5, vocabulary),
        "probe_confidence": np.arange(count * 5, dtype=np.float32).reshape(count, 5),
    }


def test_version_1_session_has_no_probes(tmp_path):
    session = load_session(_write(capture_dir=tmp_path))

    assert session.probe_step_logits is None and session.probe_confidence is None
    assert session.probed_verifies.tolist() == []


@pytest.mark.parametrize("count, probed", [(1, [0]), (2, [0, 2])])
def test_probed_session_loads_read_only_with_the_same_bits(tmp_path, count, probed):
    # Verify 1 has no drafter probabilities, so no probe row belongs to it.
    path = _write(capture_dir=tmp_path, **_probes(count=count))
    session = load_session(path)

    _assert_same_bits(session=session, path=path)
    assert session.probed_verifies.tolist() == probed
    assert session.probe_step_logits.shape == (count, 5, 6)
    assert session.probe_confidence.shape == (count, 5)
    for name in ("probe_step_logits", "probe_confidence"):
        array = getattr(session, name)
        assert array.tobytes() == (path / f"{name}.f32").read_bytes(), name
        assert not array.flags.writeable, name


@pytest.mark.parametrize("temperatures", [None, TEMPERATURES])
def test_version_2_session_without_probes_loads(tmp_path, temperatures):
    path = _write(capture_dir=tmp_path, schema_version=2, sts_temperatures=temperatures)
    session = load_session(path)

    _assert_same_bits(session=session, path=path)
    assert session.meta["sts_temperatures"] == temperatures
    assert session.probe_step_logits is None and session.probe_confidence is None
    assert session.probed_verifies.tolist() == []


def test_probes_without_a_confidence_head_load_logits_only(tmp_path):
    probes = {**_probes(count=2), "sts_temperatures": None, "probe_confidence": None}
    session = load_session(_write(capture_dir=tmp_path, **probes))

    assert session.probe_step_logits.shape == (2, 5, 6)
    assert session.probe_confidence is None
    assert session.probed_verifies.tolist() == [0, 2]


def _flip_probe(path):
    data = bytearray((path / "probe_step_logits.f32").read_bytes())
    data[5] ^= 1
    (path / "probe_step_logits.f32").write_bytes(bytes(data))


def _short_probe(path):
    data = (path / "probe_confidence.f32").read_bytes()
    (path / "probe_confidence.f32").write_bytes(data[:-4])


def _bad_shape(*, name, shape):
    def damage(path):
        meta = json.loads((path / "meta.json").read_text())
        meta["files"][name]["shape"] = shape
        (path / "meta.json").write_text(json.dumps(meta))

    return damage


def _bad_meta(**changes):
    return lambda path: _edit_meta(path=path, **changes)


@pytest.mark.parametrize(
    "damage, check",
    [
        (_flip_probe, "sha256"),
        (_short_probe, "size"),
        (lambda path: (path / "probe_step_logits.f32").unlink(), "file_set"),
        (lambda path: (path / "probe_confidence.f32").unlink(), "file_set"),
        (_bad_meta(sts_temperatures=None), "file_set"),
        (_bad_meta(num_probed_verifies=0), "file_set"),
        (_bad_shape(name="probe_step_logits.f32", shape=[2, 6, 5]), "shape"),
        # Fewer values than the drafter top-K cannot be a vocabulary.
        (_bad_shape(name="probe_step_logits.f32", shape=[2, 5, 1]), "shape"),
        (_bad_shape(name="probe_step_logits.f32", shape=[2, 30]), "shape"),
        (_bad_shape(name="probe_confidence.f32", shape=[5, 2]), "shape"),
        (_bad_shape(name="probe_confidence.f32", shape=10), "shape"),
        (_bad_meta(sts_temperatures=TEMPERATURES[:4]), "sts_temperatures"),
        (_bad_meta(sts_temperatures=[0.0, 1, 1, 1, 1]), "sts_temperatures"),
        (_bad_meta(sts_temperatures=[float("nan"), 1, 1, 1, 1]), "sts_temperatures"),
        (_bad_meta(sts_temperatures=[float("inf"), 1, 1, 1, 1]), "sts_temperatures"),
        (_bad_meta(sts_temperatures=["1", 1, 1, 1, 1]), "sts_temperatures"),
        (_bad_meta(sts_temperatures=1.0), "sts_temperatures"),
        (_bad_meta(num_probed_verifies=-1), "num_probed_verifies"),
        (_bad_meta(num_probed_verifies=2.0), "num_probed_verifies"),
    ],
)
def test_broken_probed_session_is_rejected_by_name(tmp_path, damage, check):
    path = _write(capture_dir=tmp_path, **_probes(count=2))
    damage(path)

    _assert_rejected(path=path, check=check)


def test_more_probes_than_set_flags_is_rejected_by_name(tmp_path):
    path = _write(capture_dir=tmp_path, **_probes(count=3))

    _assert_rejected(path=path, check="num_probed_verifies")


@pytest.mark.parametrize("key", ["sts_temperatures", "num_probed_verifies"])
def test_version_2_session_without_its_keys_is_rejected(tmp_path, key):
    path = _write(capture_dir=tmp_path, schema_version=2)
    meta = json.loads((path / "meta.json").read_text())
    del meta[key]
    (path / "meta.json").write_text(json.dumps(meta))

    _assert_rejected(path=path, check="meta")

