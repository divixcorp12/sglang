"""Decode tok/s of a running server on a frozen prompt list, from its own counters.

Each prompt is sent as a 1-token request and then in full, each after a cache flush
so both prefill; the 1-token e2e latency stands for the wait before decoding. The
output has one JSON line per prompt and a last line pooling them as sums over sums.
On a capture-on arm these requests publish sessions too: use a separate directory.
"""

import argparse
import http.client
import json
import sys
import urllib.error
import urllib.request
from typing import Any

from capture_client import ClientError, Prompt, load_prompts, send_chat

FLUSH_TIMEOUT_S = 60
_REQUEST_TIMEOUT_S = 3600


def _flush_cache(*, url: str, prompt_id: str) -> None:
    request = urllib.request.Request(
        f"{url.rstrip('/')}/flush_cache?timeout={FLUSH_TIMEOUT_S}", method="POST"
    )
    try:
        # The server waits up to FLUSH_TIMEOUT_S for idle before it answers.
        with urllib.request.urlopen(request, timeout=FLUSH_TIMEOUT_S + 30) as reply:
            status = reply.status
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        raise ClientError(f"prompt {prompt_id}: flush failed: {error}") from error
    if status != 200:
        raise ClientError(f"prompt {prompt_id}: flush failed: HTTP {status}")


def _flushed_request(*, url: str, prompt: Prompt, max_tokens: int) -> dict[str, Any]:
    _flush_cache(url=url, prompt_id=prompt.id)
    try:
        reply = send_chat(
            url=url, prompt=prompt, max_tokens=max_tokens, timeout_s=_REQUEST_TIMEOUT_S
        )
    except ClientError as error:
        raise ClientError(f"prompt {prompt.id}: {error}") from error
    return reply.meta_info


def _counter(*, meta_info: dict[str, Any], key: str, prompt_id: str) -> Any:
    # spec_verify_ct is present only for a speculative request with a verify.
    if key not in meta_info:
        raise ClientError(f"prompt {prompt_id}: meta_info lacks {key}")
    return meta_info[key]


def _rates(*, completion_tokens: int, verify_count: int, decode_s: float) -> dict:
    return {
        "decode_s": decode_s,
        "completion_tokens": completion_tokens,
        "verify_count": verify_count,
        "decode_tok_s": completion_tokens / decode_s,
        "tokens_per_verify": completion_tokens / verify_count,
    }


def _time_prompt(*, url: str, prompt: Prompt) -> dict[str, Any]:
    first = _flushed_request(url=url, prompt=prompt, max_tokens=1)
    wait_s = _counter(meta_info=first, key="e2e_latency", prompt_id=prompt.id)
    full = _flushed_request(url=url, prompt=prompt, max_tokens=prompt.max_tokens)
    e2e_s = _counter(meta_info=full, key="e2e_latency", prompt_id=prompt.id)
    tokens = _counter(meta_info=full, key="completion_tokens", prompt_id=prompt.id)
    verifies = _counter(meta_info=full, key="spec_verify_ct", prompt_id=prompt.id)
    if e2e_s <= wait_s:
        raise ClientError(
            f"prompt {prompt.id}: non-positive decode time: "
            f"e2e {e2e_s} s minus 1-token e2e {wait_s} s"
        )
    return {
        "prompt_id": prompt.id,
        "one_token_e2e_latency_s": wait_s,
        "e2e_latency_s": e2e_s,
        **_rates(
            completion_tokens=tokens, verify_count=verifies, decode_s=e2e_s - wait_s
        ),
    }


def _pooled(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "summary": True,
        "prompts": len(results),
        **_rates(
            completion_tokens=sum(r["completion_tokens"] for r in results),
            verify_count=sum(r["verify_count"] for r in results),
            decode_s=sum(r["decode_s"] for r in results),
        ),
    }


def _run(*, url: str, prompts_path: str, out_path: str) -> None:
    prompts = load_prompts(prompts_path)
    if not prompts:
        raise ClientError(f"{prompts_path}: no prompts")
    results = []
    with open(out_path, "w") as out:
        for prompt in prompts:
            results.append(_time_prompt(url=url, prompt=prompt))
            print(json.dumps(results[-1]), file=out, flush=True)
        print(json.dumps(_pooled(results)), file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time a prompt list on a running server.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        _run(url=args.url, prompts_path=args.prompts, out_path=args.out)
    except ClientError as error:
        print(f"capture_timing: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
