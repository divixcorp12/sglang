import hashlib
import json
import urllib.error
import urllib.request

import pytest
from capture_client import (
    ClientError,
    Prompt,
    file_sha256,
    load_prompts,
    send_chat,
)
from fake_chat_server import FakeChatServer

PROMPT = Prompt(
    id="py-1",
    messages=[{"role": "user", "content": "hi"}],
    sampling={"temperature": 0.7, "top_p": 0.95, "seed": 3},
    max_tokens=64,
)

REPLY = {
    "choices": [{"response_token_ids": [5, 6], "meta_info": {"e2e_latency": 1.5}}],
    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
}


def _write_list(*, tmp_path, ids, sampling=None):
    path = tmp_path / "prompts.jsonl"
    lines = [
        json.dumps(
            {
                "id": prompt_id,
                "messages": PROMPT.messages,
                "sampling": sampling or PROMPT.sampling,
                "max_tokens": PROMPT.max_tokens,
            }
        )
        for prompt_id in ids
    ]
    path.write_text("\n".join(lines) + "\n\n")
    return path


def test_list_loads_and_hashes(tmp_path):
    path = _write_list(tmp_path=tmp_path, ids=["py-1", "rs_2.a"])

    assert load_prompts(path) == [PROMPT, PROMPT._replace(id="rs_2.a")]
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_duplicate_id_is_refused_by_name(tmp_path):
    with pytest.raises(ClientError, match="duplicate.*'py-1'"):
        load_prompts(_write_list(tmp_path=tmp_path, ids=["py-1", "py-1"]))


@pytest.mark.parametrize("prompt_id", [".hidden", "a/b", "a b", "", "a\n"])
def test_unsafe_id_is_refused_by_name(tmp_path, prompt_id):
    with pytest.raises(ClientError) as error:
        load_prompts(_write_list(tmp_path=tmp_path, ids=[prompt_id]))
    assert repr(prompt_id) in str(error.value)


def test_sampling_cannot_override_client_fields(tmp_path):
    with pytest.raises(ClientError, match="stream"):
        load_prompts(
            _write_list(tmp_path=tmp_path, ids=["py-1"], sampling={"stream": True})
        )


def test_request_carries_settings_unchanged_without_streaming():
    with FakeChatServer(on_chat=lambda body: REPLY) as server:
        reply = send_chat(
            url=server.url,
            prompt=PROMPT,
            max_tokens=PROMPT.max_tokens,
            rid="py-1-a0",
            return_token_ids=True,
            timeout_s=10,
        )

    (request,) = server.requests
    assert request.path == "/v1/chat/completions"
    assert request.body == {
        **PROMPT.sampling,
        "messages": PROMPT.messages,
        "max_tokens": 64,
        "stream": False,
        "return_meta_info": True,
        "return_token_ids": True,
        "rid": "py-1-a0",
    }
    assert reply.response_token_ids == [5, 6]
    assert reply.meta_info == {"e2e_latency": 1.5}
    assert reply.usage == {"prompt_tokens": 4, "completion_tokens": 2}


def test_http_error_names_status_and_cause():
    def fail(body):
        raise RuntimeError("context too long")

    with FakeChatServer(on_chat=fail) as server:
        with pytest.raises(ClientError, match="500.*context too long"):
            send_chat(url=server.url, prompt=PROMPT, max_tokens=1, timeout_s=10)


@pytest.mark.parametrize(
    "reply, missing",
    [
        ({"usage": {}}, "choices"),
        ({"choices": [{"response_token_ids": [1]}], "usage": {}}, "meta_info"),
        ({"choices": [{"meta_info": {}}], "usage": {}}, "response_token_ids"),
        ({"choices": [{"response_token_ids": [1], "meta_info": {}}]}, "usage"),
    ],
)
def test_reply_without_requested_field_names_it(reply, missing):
    with FakeChatServer(on_chat=lambda body: reply) as server:
        with pytest.raises(ClientError, match=missing):
            send_chat(
                url=server.url,
                prompt=PROMPT,
                max_tokens=1,
                return_token_ids=True,
                timeout_s=10,
            )


def test_fake_server_records_order_and_flush_outcome():
    outcomes = iter([True, False])
    with FakeChatServer(
        on_chat=lambda body: REPLY, on_flush=lambda: next(outcomes)
    ) as server:
        urllib.request.urlopen(f"{server.url}/flush_cache?timeout=5", data=b"")
        send_chat(url=server.url, prompt=PROMPT, max_tokens=1, timeout_s=10)
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{server.url}/flush_cache")

    assert [(r.path, r.query) for r in server.requests] == [
        ("/flush_cache", "timeout=5"),
        ("/v1/chat/completions", ""),
        ("/flush_cache", ""),
    ]
