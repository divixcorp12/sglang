import json

import capture_timing
import pytest
from fake_chat_server import FakeChatServer

FULL_MAX_TOKENS = 256

# Per prompt: e2e of the 1-token and full requests, generated tokens, verifies.
# a: 2 s decode, 50 tok/s, 5 per verify. b: 10 s decode, 20 tok/s, 2.5 per verify.
COUNTERS = {
    "a": (1.0, 3.0, 100, 20),
    "b": (0.5, 10.5, 200, 80),
}


def _replies(change=None):
    """on_chat from COUNTERS; change() may alter a meta_info."""

    def on_chat(body):
        prompt_id = body["messages"][0]["content"]
        one_token_e2e, full_e2e, tokens, verifies = COUNTERS[prompt_id]
        one_token = body["max_tokens"] == 1
        if one_token:
            meta_info = {"e2e_latency": one_token_e2e, "completion_tokens": 1}
        else:
            meta_info = {
                "e2e_latency": full_e2e,
                "completion_tokens": tokens,
                "spec_verify_ct": verifies,
            }
        if change is not None:
            change(prompt_id=prompt_id, one_token=one_token, meta_info=meta_info)
        return {"choices": [{"meta_info": meta_info}], "usage": {}}

    return on_chat


def _run(*, tmp_path, server):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(
            json.dumps(
                {
                    "id": prompt_id,
                    "messages": [{"role": "user", "content": prompt_id}],
                    "sampling": {"temperature": 0.0},
                    "max_tokens": FULL_MAX_TOKENS,
                }
            )
            + "\n"
            for prompt_id in COUNTERS
        )
    )
    out = tmp_path / "results.jsonl"
    code = capture_timing.main(
        ["--url", server.url, "--prompts", str(prompts), "--out", str(out)]
    )
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    return code, lines


def test_each_prompt_is_flush_one_token_flush_full(tmp_path):
    with FakeChatServer(on_chat=_replies()) as server:
        code, _ = _run(tmp_path=tmp_path, server=server)

    assert code == 0
    order = [
        (
            (request.path, request.query)
            if request.body is None
            else (request.body["messages"][0]["content"], request.body["max_tokens"])
        )
        for request in server.requests
    ]
    flush = ("/flush_cache", f"timeout={capture_timing.FLUSH_TIMEOUT_S}")
    assert order == [
        flush,
        ("a", 1),
        flush,
        ("a", FULL_MAX_TOKENS),
        flush,
        ("b", 1),
        flush,
        ("b", FULL_MAX_TOKENS),
    ]
    assert not any(r.body["stream"] for r in server.requests if r.body is not None)


def test_result_lines_and_pooled_summary_are_sums_over_sums(tmp_path):
    with FakeChatServer(on_chat=_replies()) as server:
        code, lines = _run(tmp_path=tmp_path, server=server)

    assert code == 0
    assert lines == [
        {
            "prompt_id": "a",
            "one_token_e2e_latency_s": 1.0,
            "e2e_latency_s": 3.0,
            "decode_s": 2.0,
            "completion_tokens": 100,
            "verify_count": 20,
            "decode_tok_s": 50.0,
            "tokens_per_verify": 5.0,
        },
        {
            "prompt_id": "b",
            "one_token_e2e_latency_s": 0.5,
            "e2e_latency_s": 10.5,
            "decode_s": 10.0,
            "completion_tokens": 200,
            "verify_count": 80,
            "decode_tok_s": 20.0,
            "tokens_per_verify": 2.5,
        },
        {
            "summary": True,
            "prompts": 2,
            "decode_s": 12.0,
            "completion_tokens": 300,
            "verify_count": 100,
            "decode_tok_s": 25.0,
            "tokens_per_verify": 3.0,
        },
    ]


@pytest.mark.parametrize("failing_flush", [3, 4])
def test_failed_flush_stops_with_the_prompt_named(tmp_path, capsys, failing_flush):
    outcomes = iter([True] * (failing_flush - 1) + [False])
    with FakeChatServer(on_chat=_replies(), on_flush=lambda: next(outcomes)) as server:
        code, lines = _run(tmp_path=tmp_path, server=server)

    assert code != 0
    assert "prompt b: flush" in capsys.readouterr().err
    assert [line["prompt_id"] for line in lines] == ["a"]
    assert server.requests[-1].path == "/flush_cache"


@pytest.mark.parametrize("full_e2e", [0.5, 0.25])
def test_non_positive_latency_difference_is_an_error(tmp_path, capsys, full_e2e):
    def change(*, prompt_id, one_token, meta_info):
        if prompt_id == "b" and not one_token:
            meta_info["e2e_latency"] = full_e2e

    with FakeChatServer(on_chat=_replies(change)) as server:
        code, lines = _run(tmp_path=tmp_path, server=server)

    assert code != 0
    assert "prompt b: non-positive" in capsys.readouterr().err
    assert [line["prompt_id"] for line in lines] == ["a"]


@pytest.mark.parametrize(
    "in_one_token, key",
    [
        (True, "e2e_latency"),
        (False, "e2e_latency"),
        (False, "completion_tokens"),
        (False, "spec_verify_ct"),
    ],
)
def test_missing_counter_names_the_prompt_and_key(tmp_path, capsys, in_one_token, key):
    def change(*, prompt_id, one_token, meta_info):
        if prompt_id == "b" and one_token == in_one_token:
            del meta_info[key]

    with FakeChatServer(on_chat=_replies(change)) as server:
        code, lines = _run(tmp_path=tmp_path, server=server)

    assert code != 0
    assert f"prompt b: meta_info lacks {key}" in capsys.readouterr().err
    assert [line["prompt_id"] for line in lines] == ["a"]
