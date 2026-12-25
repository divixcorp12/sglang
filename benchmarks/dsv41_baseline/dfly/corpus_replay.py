"""Replay a token-id corpus against a served arm, one request per assistant turn, and pool its accept length."""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
import urllib.request
from pathlib import Path

import msgspec

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import arm  # noqa: E402

# The 1214 template's assistant marker: a prompt that ends on it asks for that turn.
ASSISTANT_TOKEN = 128804
REQUEST_TIMEOUT_S = 1800


class CorpusRequest(msgspec.Struct, frozen=True, kw_only=True):
    history_id: str
    split: str
    domain: str
    turn: int
    input_ids: tuple[int, ...]


class ReplayRecord(msgspec.Struct, frozen=True, kw_only=True):
    history_id: str
    split: str
    domain: str
    turn: int
    prompt_tokens: int
    committed_tokens: int
    logical_verifies: int
    correct_drafts: int
    seconds: float
    first_row: int | None = None
    end_row: int | None = None


def corpus_requests(*, corpus_dir, splits, prompt_cap, max_turns):
    """One request per assistant turn of each chosen history: the history up to and including the turn's marker.

    A history's turns come in order, so each request's prompt extends the one before it.
    """
    requests = []
    with open(Path(corpus_dir) / "manifest.jsonl") as manifest:
        rows = [json.loads(line) for line in manifest]
    for row in rows:
        if row["split"] not in splits:
            continue
        ids = json.loads((Path(corpus_dir) / f"{row['id']}.json").read_text())
        ends = [position + 1 for position, token in enumerate(ids) if token == ASSISTANT_TOKEN]
        ends = [end for end in ends if end <= prompt_cap][:max_turns]
        requests += [
            CorpusRequest(
                history_id=row["id"], split=row["split"], domain=row["domain"], turn=turn, input_ids=tuple(ids[:end])
            )
            for turn, end in enumerate(ends)
        ]
    return requests


def request_body(*, request, temperature, top_p, max_new_tokens):
    return {
        "input_ids": list(request.input_ids),
        "sampling_params": {"temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens},
    }


def read_records(path):
    if not Path(path).exists():
        return []
    with open(path, "rb") as lines:
        return [msgspec.json.decode(line, type=ReplayRecord) for line in lines if line.strip()]


def _record(request, meta_info, *, seconds, first_row, end_row):
    # The first output token comes from prefill, not from a verify.
    committed = meta_info["completion_tokens"] - 1
    verifies = meta_info.get("spec_verify_ct") or 0
    if committed and not verifies:
        raise ValueError(
            f"{request.history_id} turn {request.turn}: the response has "
            f"{meta_info['completion_tokens']} tokens but no spec_verify_ct: {meta_info}"
        )
    return ReplayRecord(
        history_id=request.history_id,
        split=request.split,
        domain=request.domain,
        turn=request.turn,
        prompt_tokens=len(request.input_ids),
        committed_tokens=committed,
        logical_verifies=verifies,
        correct_drafts=meta_info.get("spec_num_correct_drafts") or 0,
        seconds=seconds,
        first_row=first_row,
        end_row=end_row,
    )


def replay(*, requests, send, out, recorded_rows=None):
    """Send each request not yet in ``out`` and append its record there.

    Args:
        send: takes a request, returns the response's meta_info.
        recorded_rows: when the server records its draft inputs, the rows recorded so far; a record
            then names the rows its request added.
    """
    done = {(record.history_id, record.turn) for record in read_records(out)}
    with open(out, "ab") as stream:
        for request in requests:
            if (request.history_id, request.turn) in done:
                continue
            first_row = recorded_rows() if recorded_rows else None
            started = time.monotonic()
            meta_info = send(request)
            seconds = time.monotonic() - started
            end_row = recorded_rows() if recorded_rows else None
            record = _record(request, meta_info, seconds=seconds, first_row=first_row, end_row=end_row)
            stream.write(msgspec.json.encode(record) + b"\n")
            stream.flush()


def summary(records):
    """Pooled accept length (committed tokens over logical verifies) for all records and per domain."""
    groups = {"all": list(records)}
    for record in records:
        groups.setdefault(record.domain, []).append(record)
    pooled = {}
    for name, members in groups.items():
        committed = sum(record.committed_tokens for record in members)
        verifies = sum(record.logical_verifies for record in members)
        pooled[name] = {
            "requests": len(members),
            "committed_tokens": committed,
            "logical_verifies": verifies,
            "accept_length": committed / verifies if verifies else None,
        }
    return pooled


def recorded_rows(inputs_dir):
    from sglang.srt.speculative.dfly_components.dfly_routes import draft_input_rows

    return draft_input_rows(inputs_dir, 0)


def _send(request, *, base_url, temperature, top_p, max_new_tokens):
    body = request_body(request=request, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)
    http_request = urllib.request.Request(
        f"{base_url}/generate", data=msgspec.json.encode(body), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(http_request, timeout=REQUEST_TIMEOUT_S) as response:
        return msgspec.json.decode(response.read())["meta_info"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True, help="manifest.jsonl and one <id>.json token list per history")
    parser.add_argument("--splits", required=True, help="comma-separated manifest splits to replay, e.g. A,B,C")
    parser.add_argument("--out", required=True, type=Path, help="records file; a rerun continues it")
    parser.add_argument("--base-url", default=f"http://127.0.0.1:{arm.PORT}")
    parser.add_argument("--prompt-cap", type=int, default=8192, help="leave out turns whose prompt is longer")
    parser.add_argument("--max-turns", type=int, help="replay only each history's first turns")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--draft-inputs-dir", help="the served arm's --draft-inputs-dir; records then name their rows")
    args = parser.parse_args()

    requests = corpus_requests(
        corpus_dir=args.corpus_dir,
        splits=tuple(args.splits.split(",")),
        prompt_cap=args.prompt_cap,
        max_turns=args.max_turns,
    )
    print(f"{len(requests)} requests, {sum(len(r.input_ids) for r in requests)} prompt tokens", flush=True)
    replay(
        requests=requests,
        send=functools.partial(
            _send,
            base_url=args.base_url,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
        ),
        out=args.out,
        recorded_rows=functools.partial(recorded_rows, args.draft_inputs_dir) if args.draft_inputs_dir else None,
    )
    print(json.dumps(summary(read_records(args.out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

