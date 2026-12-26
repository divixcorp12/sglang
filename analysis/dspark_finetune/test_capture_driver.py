import json
import signal
import threading

import pytest
from capture_driver import run
from fake_chat_server import FakeChatServer
from fake_sessions import Verify, write_session

PROMPT_LEN = 10
# G = 5 committed tokens, the last of them past the response.
VERIFIES = [Verify(num_correct_drafts=2), Verify(num_correct_drafts=0)]
RESPONSE_IDS = [1000, 1001, 1002, 1003]


def _write_list(*, tmp_path, ids, temperature=0.7):
    path = tmp_path / "prompts.jsonl"
    lines = [
        json.dumps(
            {
                "id": prompt_id,
                "messages": [{"role": "user", "content": prompt_id}],
                "sampling": {"temperature": temperature},
                "max_tokens": 4,
            }
        )
        for prompt_id in ids
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_session(*, capture_dir, session_id):
    return write_session(
        capture_dir=capture_dir,
        session_id=session_id,
        prompt_len=PROMPT_LEN,
        window=4,
        verifies=VERIFIES,
        response_len=len(RESPONSE_IDS),
    )


def _record_unrecorded(*, capture_dir, session_id, reason):
    capture_dir.mkdir(exist_ok=True)
    with open(capture_dir / "unrecorded.jsonl", "a") as file:
        file.write(json.dumps({"session_id": session_id, "reason": reason}) + "\n")


def _reply(response_ids=RESPONSE_IDS, prompt_tokens=PROMPT_LEN):
    return {
        "choices": [{"response_token_ids": response_ids, "meta_info": {"id": "x"}}],
        "usage": {"prompt_tokens": prompt_tokens},
    }


def _recording_arm(capture_dir):
    def on_chat(body):
        _write_session(capture_dir=capture_dir, session_id=body["rid"])
        return _reply()

    return on_chat


def _drive(*, server, capture_dir, prompts_path, session_timeout_s=5.0):
    return run(
        url=server.url,
        capture_dir=str(capture_dir),
        prompts_path=str(prompts_path),
        session_timeout_s=session_timeout_s,
    )


def _manifest(capture_dir):
    path = capture_dir / "manifest.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _names(path):
    return sorted(entry.name for entry in path.iterdir()) if path.exists() else []


def _rids(server):
    return [(request.body or {}).get("rid") for request in server.requests]


def test_sigint_then_rerun_gives_one_line_and_session_per_prompt(tmp_path):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1", "p2", "p3"])
    record = _recording_arm(capture_dir)
    handler = signal.getsignal(signal.SIGINT)

    def on_chat(body):
        if body["rid"] == "p1.a1":
            main_thread = threading.main_thread().ident
            assert main_thread is not None
            signal.pthread_kill(main_thread, signal.SIGINT)
        return record(body)

    with FakeChatServer(on_chat=on_chat) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) != 0
        assert _rids(server) == ["p1.a1"]
        assert [line["session_id"] for line in _manifest(capture_dir)] == ["p1.a1"]
        assert signal.getsignal(signal.SIGINT) is handler

        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        assert _rids(server) == ["p1.a1", "p2.a1", "p3.a1"]
        body = server.requests[0].body
        assert body is not None
        assert body["return_token_ids"] and body["return_meta_info"]
        assert not body["stream"]

    assert _names(capture_dir / "sessions") == ["p1.a1", "p2.a1", "p3.a1"]
    assert _manifest(capture_dir)[0] == {
        "prompt_id": "p1",
        "sampling": {"temperature": 0.7},
        "session_id": "p1.a1",
        "prompt_token_count": PROMPT_LEN,
        "generated_token_count": 5,
        "response_token_ids": RESPONSE_IDS,
    }
    assert [line["prompt_id"] for line in _manifest(capture_dir)] == ["p1", "p2", "p3"]


def test_recorded_reason_stops_the_run(tmp_path, capsys):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1", "p2"])

    def on_chat(body):
        # The writer thread records after the reply, and may be mid-append.
        def record():
            _record_unrecorded(
                capture_dir=capture_dir,
                session_id=body["rid"],
                reason="request uses a grammar",
            )
            with open(capture_dir / "unrecorded.jsonl", "a") as file:
                file.write('{"session_id": "oth')

        threading.Timer(0.3, record).start()
        return _reply()

    with FakeChatServer(on_chat=on_chat) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) != 0
        assert len(server.requests) == 1
    assert "request uses a grammar" in capsys.readouterr().err
    assert _manifest(capture_dir) == []


def test_missing_session_without_reason_stops_the_run(tmp_path, capsys):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1", "p2"])
    with FakeChatServer(on_chat=lambda body: _reply()) as server:
        assert _drive(
            server=server,
            capture_dir=capture_dir,
            prompts_path=prompts,
            session_timeout_s=0.2,
        ) != 0
        assert len(server.requests) == 1
    assert "no reason was recorded" in capsys.readouterr().err
    assert _manifest(capture_dir) == []


@pytest.mark.parametrize(
    "bad_reply",
    [
        _reply(response_ids=[1000, 7]),
        _reply(response_ids=RESPONSE_IDS[:-1]),
        _reply(response_ids=[]),
        # The fifth committed token is past the captured response.
        _reply(response_ids=RESPONSE_IDS + [1004]),
        _reply(prompt_tokens=PROMPT_LEN + 1),
    ],
    ids=["response_ids", "short", "empty", "long", "prompt_count"],
)
def test_mismatched_session_is_rejected_and_captured_again(tmp_path, bad_reply):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1"])
    record = _recording_arm(capture_dir)

    def on_chat(body):
        reply = record(body)
        return bad_reply if body["rid"] == "p1.a1" else reply

    with FakeChatServer(on_chat=on_chat) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) != 0
        assert _names(capture_dir / "sessions") == []
        assert _names(capture_dir / "rejected") == ["p1.a1"]
        assert _manifest(capture_dir) == []

        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        assert _rids(server) == ["p1.a1", "p1.a2"]
    assert [line["session_id"] for line in _manifest(capture_dir)] == ["p1.a2"]


@pytest.mark.parametrize("source", ["rejected", "partial", "unrecorded"])
def test_attempt_number_counts_every_earlier_attempt(tmp_path, source):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1"])
    if source == "unrecorded":
        _record_unrecorded(
            capture_dir=capture_dir, session_id="p1.a4", reason="aborted"
        )
    else:
        (capture_dir / source / "p1.a4").mkdir(parents=True)
    with FakeChatServer(on_chat=_recording_arm(capture_dir)) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        assert _rids(server) == ["p1.a5"]


def test_loadable_session_gets_its_line_back_without_a_request(tmp_path):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1"])
    _write_session(capture_dir=capture_dir, session_id="p1.a3")
    # A driver that died mid-append leaves a fragment behind.
    (capture_dir / "manifest.jsonl").write_text('{"prompt_id": "p')
    with FakeChatServer(on_chat=_recording_arm(capture_dir)) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        assert server.requests == []
    (line,) = _manifest(capture_dir)
    assert line["session_id"] == "p1.a3"
    assert line["response_token_ids"] == RESPONSE_IDS


def test_broken_session_is_rejected_and_its_line_replaced(tmp_path):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1"])
    with FakeChatServer(on_chat=_recording_arm(capture_dir)) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        (capture_dir / "sessions" / "p1.a1" / "tokens.i32").write_bytes(b"")
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        assert _rids(server) == ["p1.a1", "p1.a2"]
    assert _names(capture_dir / "rejected") == ["p1.a1"]
    assert [line["session_id"] for line in _manifest(capture_dir)] == ["p1.a2"]


def test_changed_prompt_list_is_refused(tmp_path):
    capture_dir = tmp_path / "capture"
    prompts = _write_list(tmp_path=tmp_path, ids=["p1"])
    with FakeChatServer(on_chat=_recording_arm(capture_dir)) as server:
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) == 0
        _write_list(tmp_path=tmp_path, ids=["p1", "p2"])
        assert _drive(server=server, capture_dir=capture_dir, prompts_path=prompts) != 0
        assert len(server.requests) == 1
