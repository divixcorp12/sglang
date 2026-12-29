import hashlib
import json
from pathlib import Path

import pytest
from capture_driver import MANIFEST_FILE, PROMPTS_HASH_FILE
from capture_reader import META_FILE, SessionError
from dense_cache import open_cache
from fake_capture import PROMPT_LEN, STS_TEMPERATURES, CaptureSession, build_training_cache, write_capture
from fake_sessions import Verify
from training_data import read_training_data
from verify_inputs import InputRefused

# Token 0, then each verify's accepted drafts and its bonus token: G = 14. The synthetic window is 8, the block 5.
VERIFIES = [Verify(3), Verify(0), Verify(5), Verify(1)]
GENERATED = 14
PAST = "past the response"
NOT_STORED = "context not fully stored"
NO_TARGET = "no target row"


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    opened = open_cache(build_training_cache(tmp_path_factory.mktemp("training_data_cache")))
    assert (opened.model.window, opened.model.block_size) == (8, 5)
    return opened


def _session(prompt_id, **changes):
    return CaptureSession(prompt_id=prompt_id, verifies=VERIFIES, **changes)


def _write(root, cache, *sessions):
    return write_capture(root, cache=cache, sessions=sessions)


def _read(cache, *captures, require="fit"):
    return read_training_data(capture_dirs=captures, cache=cache, require=require)


def _files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _edit_meta(capture, session_id, **changes):
    path = capture / "sessions" / session_id / META_FILE
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def test_anchor_counts_of_a_session_that_runs_past_its_response(tmp_path, cache):
    # response_len 9 and 3 absent rows: 5 indices are past the response, 3 have no stored context, the last one of the
    # response has no target row, and the anchors 3 to 7 have 5, 4, 3, 2 and 1 targets left, so 0+1+2+3+4 are masked.
    capture = _write(tmp_path / "capture", cache, _session("fit-py-0", response_len=9, window_rows_absent=3))
    before = _files(capture)

    data = _read(cache, capture)

    (session,) = data.fit
    assert data.dev == ()
    assert (session.first_anchor, session.num_anchors) == (3, 5)
    assert session.path == capture / "sessions" / "fit-py-0.a1"
    assert (session.session_id, session.group) == ("fit-py-0.a1", "py")
    assert (session.prompt_len, session.response_len, session.window) == (PROMPT_LEN, 9, 8)
    assert session.temperature == 0.6
    assert session.sts_temperatures == STS_TEMPERATURES
    assert data.counts["fit"] == {
        "used": 5,
        "skipped": {PAST: 5, NOT_STORED: 3, NO_TARGET: 1},
        "masked_draft_positions": 10,
    }
    assert data.counts["dev"] == {
        "used": 0,
        "skipped": {PAST: 0, NOT_STORED: 0, NO_TARGET: 0},
        "masked_draft_positions": 0,
    }
    assert json.loads(json.dumps(data.counts)) == data.counts
    assert _files(capture) == before


@pytest.mark.parametrize(
    "response_len, absent, first, used, skipped",
    [
        (None, 0, 0, GENERATED - 1, {PAST: 0, NOT_STORED: 0, NO_TARGET: 1}),
        # The response's last index has no stored context either: the first reason wins.
        (3, 4, 3, 0, {PAST: 11, NOT_STORED: 3, NO_TARGET: 0}),
        # Indices past the response have no stored context either.
        (2, 8, 2, 0, {PAST: 12, NOT_STORED: 2, NO_TARGET: 0}),
        (1, 0, 0, 0, {PAST: 13, NOT_STORED: 0, NO_TARGET: 1}),
    ],
)
def test_each_generated_index_is_counted_once_under_the_first_reason(
    tmp_path, cache, response_len, absent, first, used, skipped
):
    capture = _write(
        tmp_path / "capture",
        cache,
        _session("fit-py-0", response_len=response_len, window_rows_absent=absent),
        _session("dev-py-0"),
    )

    data = _read(cache, capture, require="dev")

    (session,) = data.fit
    assert (session.num_anchors, data.counts["fit"]["used"]) == (used, used)
    if used:
        assert session.first_anchor == first
    assert data.counts["fit"]["skipped"] == skipped
    assert used + sum(skipped.values()) == GENERATED


def test_sessions_are_split_by_prefix_and_the_others_counted(tmp_path, cache):
    first = _write(
        tmp_path / "first",
        cache,
        _session("fit-rs-0"),
        _session("dev-chat-0", temperature=None, sts_temperatures=None),
        _session("heldout-py-0"),
        _session("fitting-py-0"),
        _session(None),
    )
    second = _write(tmp_path / "second", cache, _session("fit-py-0", schema_version=1), _session("dev-0"))

    data = _read(cache, first, second)

    assert [session.session_id for session in data.fit] == ["fit-rs-0.a1", "fit-py-0.a1"]
    assert [session.session_id for session in data.dev] == ["dev-chat-0.a1", "dev-0.a1"]
    assert [session.group for session in data.fit] == ["rs", "py"]
    assert [session.group for session in data.dev] == ["chat", "0"]
    assert (data.dev[0].temperature, data.dev[0].sts_temperatures) == (1.0, None)
    assert data.fit[1].sts_temperatures is None
    assert data.counts["ignored_sessions"] == {"no manifest line": 1, "other prefix": 2}
    assert data.counts["fit"]["used"] == data.counts["dev"]["used"] == 2 * (GENERATED - 1)


def test_an_id_without_a_group_is_under_other(tmp_path, cache):
    capture = _write(tmp_path / "capture", cache, _session("fit-"))

    (session,) = _read(cache, capture).fit

    assert session.group == "other"


def test_each_capture_has_its_digests_in_argument_order(tmp_path, cache):
    first = _write(tmp_path / "first", cache, _session("fit-py-0"), _session("dev-py-0"), _session("heldout-0"))
    second = _write(tmp_path / "second", cache, _session("fit-py-1", seed=1))

    def digest(capture, *session_ids):
        ids = [
            [name, hashlib.sha256((capture / "sessions" / name / META_FILE).read_bytes()).hexdigest()]
            for name in session_ids
        ]
        return hashlib.sha256(json.dumps(ids).encode()).hexdigest()

    data = _read(cache, second, first)

    assert data.captures == [
        {
            "prompts_sha256": (second / PROMPTS_HASH_FILE).read_text().strip(),
            "fit_sessions_sha256": digest(second, "fit-py-1.a1"),
            "dev_sessions_sha256": digest(second),
        },
        {
            "prompts_sha256": (first / PROMPTS_HASH_FILE).read_text().strip(),
            "fit_sessions_sha256": digest(first, "fit-py-0.a1"),
            "dev_sessions_sha256": digest(first, "dev-py-0.a1"),
        },
    ]


def _refused(cache, *captures, match, require="fit"):
    with pytest.raises(InputRefused, match=match):
        _read(cache, *captures, require=require)


def _good(tmp_path, cache):
    return _write(tmp_path / "capture", cache, _session("fit-py-0"), _session("dev-py-0"))


def test_a_broken_session_keeps_the_readers_error(tmp_path, cache):
    capture = _good(tmp_path, cache)
    (capture / "sessions" / "dev-py-0.a1" / "tokens.i32").unlink()

    with pytest.raises(SessionError, match="dev-py-0.a1 failed the file_set check"):
        _read(cache, capture)


def test_a_manifest_line_without_its_session_is_refused(tmp_path, cache):
    capture = _good(tmp_path, cache)
    with open(capture / MANIFEST_FILE, "a") as file:
        file.write(json.dumps({"prompt_id": "fit-py-9", "session_id": "fit-py-9.a1"}) + "\n")

    _refused(cache, capture, match="fit-py-9.a1.*absent")


def test_a_session_with_two_prompts_is_refused(tmp_path, cache):
    capture = _good(tmp_path, cache)
    with open(capture / MANIFEST_FILE, "a") as file:
        file.write(json.dumps({"prompt_id": "dev-py-9", "session_id": "fit-py-0.a1"}) + "\n")

    _refused(cache, capture, match="fit-py-0.a1.*two prompts.*fit-py-0.*dev-py-9")


def test_an_unterminated_manifest_line_is_not_read(tmp_path, cache):
    capture = _good(tmp_path, cache)
    with open(capture / MANIFEST_FILE, "a") as file:
        file.write('{"prompt_id": "fit-py-9", "sess')

    assert len(_read(cache, capture).fit) == 1


def test_a_capture_without_its_prompt_list_digest_is_refused(tmp_path, cache):
    capture = _good(tmp_path, cache)
    (capture / PROMPTS_HASH_FILE).unlink()

    _refused(cache, capture, match=PROMPTS_HASH_FILE)


def test_the_same_directory_twice_is_refused(tmp_path, cache):
    capture = _good(tmp_path, cache)
    link = tmp_path / "link"
    link.symlink_to(capture)

    _refused(cache, capture, link, match="given twice")


@pytest.mark.parametrize(
    "require, sessions",
    [
        ("fit", [_session("dev-py-0")]),
        ("fit", [_session("fit-py-0", response_len=1), _session("dev-py-0")]),
        ("dev", [_session("fit-py-0")]),
    ],
)
def test_a_split_without_a_usable_anchor_is_refused(tmp_path, cache, require, sessions):
    capture = _write(tmp_path / "capture", cache, *sessions)

    _refused(cache, capture, require=require, match=f"no usable {require} anchor")


def test_the_dev_split_does_not_need_fit_sessions(tmp_path, cache):
    capture = _write(tmp_path / "capture", cache, _session("dev-py-0"))

    data = _read(cache, capture, require="dev")

    assert data.fit == () and len(data.dev) == 1


def test_a_session_of_another_draft_is_refused(tmp_path, cache):
    capture = _good(tmp_path, cache)
    _edit_meta(capture, "fit-py-0.a1", draft_config_sha256="0" * 64)

    _refused(cache, capture, match="fit-py-0.a1: draft_config_sha256")


def test_a_wrong_window_is_refused(tmp_path, cache):
    capture = _good(tmp_path, cache)
    # The synthetic prompt is longer than both windows, so a wider one only adds absent rows.
    _edit_meta(capture, "fit-py-0.a1", window=9, window_rows_absent=1)

    _refused(cache, capture, match="fit-py-0.a1: window is 9 in the session and 8 in the cache")


def test_sessions_with_different_target_top_k_are_refused(tmp_path, cache):
    capture = _write(tmp_path / "capture", cache, _session("fit-py-0"), _session("dev-py-0", target_top_k=6))

    _refused(cache, capture, match="fit-py-0.a1: target_top_k is 4 .* 6")


def test_an_ignored_session_may_have_another_target_top_k(tmp_path, cache):
    capture = _write(tmp_path / "capture", cache, _session("fit-py-0"), _session("heldout-0", target_top_k=6))

    assert len(_read(cache, capture).fit) == 1


def test_paths_are_given_as_paths(tmp_path, cache):
    capture = _good(tmp_path, cache)

    (session,) = _read(cache, str(capture)).fit

    assert isinstance(session.path, Path) and session.path.is_dir()
