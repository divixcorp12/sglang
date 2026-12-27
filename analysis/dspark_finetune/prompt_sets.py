"""Frozen prompt lists for the drafter's training capture and its held-out measurement.

    python prompt_sets.py --magicoder TRAIN.parquet --strandset TRAIN.parquet --chat-corpus CORPUS.jsonl \
        --heldout-seed PROMPTS.jsonl --out DIR [--seed N]

Sources, which are only read:
    --magicoder     ise-uiuc/Magicoder-OSS-Instruct-75K: columns lang and problem. A Python or Rust problem is
                    one prompt and its own family.
    --strandset     Fortytwo-Network/Strandset-Rust-v1: columns crate_name, task_category and input_data, a
                    Python dict literal. A task whose category has a template is one prompt; its family is its
                    crate.
    --chat-corpus   JSONL rows with domain, group and text: a conversation rendered with the DeepSeek V4 chat
                    markers, ending on the assistant marker. A row of domain "chat" is one prompt; its family is
                    its group.
    --heldout-seed  a prompt list in the capture client's format, copied to the head of heldout-code.jsonl.

Files written to --out, which must not exist:
    capture.jsonl       the dev prompts, then the fit prompts: the list a capture runs
    heldout-code.jsonl  the seed prompts, then the held-out code prompts
    heldout-chat.jsonl  the held-out chat prompts
    manifest.json       written last: seed, quotas, shares, caps, counts, and the path and sha256 of every input
                        and output

Every line is a capture client prompt (capture_client.load_prompts). A prompt id is <split>-<stratum>-<key>:
split is fit, dev or heldout; stratum is py-mc, rs-mc, rs-ss-<category> or chat; key is the first 12 hex digits
of the sha256 of the prompt's text.

A hash of the seed and the family fixes a family's split, so no family is on two sides: HELDOUT_SHARE of the code
families are held out and DEV_SHARE are dev; chat families are held out or dev. Within a split, a stratum's
prompts are taken in the order of a second hash, up to its quota. The dev and the fit prompts are each ordered so
that every prefix holds each stratum in proportion: a capture that stops early is a balanced sample.
"""

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple, Optional

from capture_client import ClientError, file_sha256, load_prompts

MAX_PROMPT_CHARS = 2400
MAX_CHAT_CHARS = 8000
CAPTURE_MAX_TOKENS = 1024
HELDOUT_MAX_TOKENS = 512
SAMPLED = {"temperature": 0.6, "top_p": 0.95}
GREEDY = {"temperature": 0.0}
GREEDY_SHARE = 0.25
HELDOUT_SHARE = 0.02
DEV_SHARE = 0.03
CHAT_HELDOUT_SHARE = 0.5
DEFAULT_SEED = 20261227

CHAT = "chat"
MAGICODER_STRATA = {"python": "py-mc", "rust": "rs-mc"}
STRANDSET_STRATUM = "rs-ss-"
SKIP_REASONS = (
    "other language or domain",
    "unreadable task",
    "no template",
    "over the length cap",
    "repeated",
)

# Strandset category: the instruction and the field that holds the code it is about.
_CODE_TASKS = {
    "code_refactoring": (
        "Refactor this Rust code to be more idiomatic and easier to read. Show the refactored code and explain "
        "what you changed.",
        "code_before",
    ),
    "code_optimization": (
        "Optimize this Rust code for speed without changing what it does. Show the optimized code and explain "
        "why it is faster.",
        "code_before",
    ),
    "bug_detection": ("This Rust code has a bug. Find it, explain it and show the fixed code.", "buggy_code"),
    "code_review": ("Review this Rust code and show an improved version.", "code_before"),
    "code_explanation": ("Explain what this Rust code does.", "code"),
    "test_generation": ("Write unit tests for this Rust code.", "code_to_test"),
}

_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_END = "<｜end▁of▁sentence｜>"
_THINK_END = "</think>"
_TURN = re.compile(f"({re.escape(_USER)}|{re.escape(_ASSISTANT)})")
# What follows the last assistant marker of a rendered conversation: nothing, or the opened reasoning.
_OPEN_ANSWERS = ("", "<think>")


class PromptSetError(ValueError):
    pass


class Quotas(NamedTuple):
    """Prompts wanted of each stratum, by split."""

    fit: dict
    dev: dict
    heldout: dict


class PromptSets(NamedTuple):
    capture: list
    heldout_code: list
    heldout_chat: list
    counts: dict


class _Candidate(NamedTuple):
    stratum: str
    family: str
    key: str
    messages: list


QUOTAS = Quotas(
    fit={
        "py-mc": 8000,
        "rs-mc": 3000,
        "rs-ss-code_generation": 2000,
        "rs-ss-code_refactoring": 700,
        "rs-ss-bug_detection": 700,
        "rs-ss-test_generation": 600,
        "rs-ss-code_optimization": 500,
        "rs-ss-code_review": 250,
        "rs-ss-code_explanation": 250,
    },
    dev={
        "py-mc": 60,
        "rs-mc": 22,
        "rs-ss-code_generation": 15,
        "rs-ss-code_refactoring": 5,
        "rs-ss-bug_detection": 5,
        "rs-ss-test_generation": 5,
        "rs-ss-code_optimization": 4,
        "rs-ss-code_review": 2,
        "rs-ss-code_explanation": 2,
        "chat": 14,
    },
    heldout={
        "py-mc": 20,
        "rs-mc": 8,
        "rs-ss-code_generation": 6,
        "rs-ss-code_refactoring": 2,
        "rs-ss-bug_detection": 2,
        "rs-ss-test_generation": 2,
        "chat": 14,
    },
)


def _field(*, fields: dict, name: str) -> Optional[str]:
    value = fields.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _block(code: str) -> str:
    return f"```rust\n{code}\n```"


def render_strandset(*, category: str, fields: dict) -> Optional[str]:
    """The prompt of one Strandset task; None for a category without a template or a task without its fields."""
    if category == "code_generation":
        description = _field(fields=fields, name="description")
        signature = _field(fields=fields, name="function_signature")
        if description is None or signature is None:
            return None
        parts = [description, "Implement it in Rust with this signature:", _block(signature)]
    elif category in _CODE_TASKS:
        instruction, name = _CODE_TASKS[category]
        code = _field(fields=fields, name=name)
        if code is None:
            return None
        parts = [instruction, _block(code)]
    else:
        return None
    context = _field(fields=fields, name="code_context")
    if context is not None:
        parts += ["It belongs with this code:", _block(context)]
    test_context = _field(fields=fields, name="test_context")
    if category == "test_generation" and test_context is not None:
        parts += ["The test module starts with:", _block(test_context)]
    return "\n\n".join(parts)


def parse_chat_text(*, text: str) -> Optional[list]:
    """The messages of a rendered conversation that ends on the assistant marker; None for any other text."""
    pieces = _TURN.split(text)[1:]
    messages = []
    for marker, content in zip(pieces[::2], pieces[1::2]):
        content = content.replace(_END, "")
        if marker == _USER:
            messages.append({"role": "user", "content": content.strip()})
        else:
            # A stored answer starts after its reasoning; the open last one has no closing marker.
            messages.append({"role": "assistant", "content": content.rpartition(_THINK_END)[2].strip()})
    if not messages or messages[-1]["role"] != "assistant" or messages[-1]["content"] not in _OPEN_ANSWERS:
        return None
    messages.pop()
    roles = [message["role"] for message in messages]
    if roles != ["user", "assistant"] * (len(messages) // 2) + ["user"]:
        return None
    if not all(message["content"] for message in messages):
        return None
    return messages


def _text(messages: list) -> str:
    return "\n".join(message["content"] for message in messages)


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _unit(*, seed: int, label: str) -> float:
    """A fixed number in [0, 1) for a seed and a label."""
    return int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:16], 16) / 16**16


def _user_prompt(text: str) -> list:
    return [{"role": "user", "content": text}]


def _magicoder_candidate(*, row: dict):
    lang = row.get("lang")
    stratum = MAGICODER_STRATA.get(lang) if isinstance(lang, str) else None
    if stratum is None:
        return "other language or domain"
    problem = row.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        return "unreadable task"
    text = problem.strip()
    return _Candidate(stratum=stratum, family=f"mc:{_key(text)}", key=_key(text), messages=_user_prompt(text))


def _strandset_candidate(*, row: dict):
    try:
        fields = ast.literal_eval(row["input_data"])
    except (KeyError, TypeError, ValueError, SyntaxError, RecursionError, MemoryError):
        return "unreadable task"
    category, crate = row.get("task_category"), row.get("crate_name")
    if not isinstance(fields, dict) or not isinstance(category, str) or not isinstance(crate, str):
        return "unreadable task"
    text = render_strandset(category=category, fields=fields)
    if text is None:
        return "no template"
    return _Candidate(
        stratum=STRANDSET_STRATUM + category, family=f"ss:{crate}", key=_key(text), messages=_user_prompt(text)
    )


def _chat_candidate(*, row: dict):
    if row.get("domain") != CHAT:
        return "other language or domain"
    text, group = row.get("text"), row.get("group")
    messages = parse_chat_text(text=text) if isinstance(text, str) else None
    if messages is None or not isinstance(group, str):
        return "unreadable task"
    return _Candidate(stratum=CHAT, family=f"chat:{group}", key=_key(_text(messages)), messages=messages)


def _split(*, candidate: _Candidate, seed: int) -> str:
    position = _unit(seed=seed, label=f"family:{candidate.family}")
    if candidate.stratum == CHAT:
        return "heldout" if position < CHAT_HELDOUT_SHARE else "dev"
    if position < HELDOUT_SHARE:
        return "heldout"
    return "dev" if position < HELDOUT_SHARE + DEV_SHARE else "fit"


def _in_proportion(*, chosen: dict) -> list:
    """Every stratum's prompts in their order, merged so that each prefix holds each stratum in proportion."""
    total = sum(len(prompts) for prompts in chosen.values())
    taken = {stratum: 0 for stratum in sorted(chosen)}
    merged = []
    for stop in range(1, total + 1):
        # The stratum furthest behind its share of a prefix this long; the first by name on a tie.
        stratum = max(
            (name for name in taken if taken[name] < len(chosen[name])),
            key=lambda name: stop * len(chosen[name]) / total - taken[name],
        )
        merged.append(chosen[stratum][taken[stratum]])
        taken[stratum] += 1
    return merged


def _prompt(*, split: str, candidate: _Candidate, sampling: dict, max_tokens: int) -> dict:
    return {
        "id": f"{split}-{candidate.stratum}-{candidate.key}",
        "messages": candidate.messages,
        "sampling": dict(sampling),
        "max_tokens": max_tokens,
    }


def _capture_prompt(*, split: str, candidate: _Candidate, seed: int) -> dict:
    greedy = _unit(seed=seed, label=f"sampling:{candidate.key}") < GREEDY_SHARE
    return _prompt(
        split=split, candidate=candidate, sampling=GREEDY if greedy else SAMPLED, max_tokens=CAPTURE_MAX_TOKENS
    )


def build_sets(
    *, magicoder_rows: list, strandset_rows: list, chat_rows: list, seed_prompts: list, quotas: Quotas, seed: int
) -> PromptSets:
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    # A seed prompt is held out as it is, so its text is taken before any source row.
    seen = {_key(_text(prompt["messages"])) for prompt in seed_prompts}
    pools = {split: {} for split in Quotas._fields}
    sources = (
        (_magicoder_candidate, magicoder_rows, MAX_PROMPT_CHARS),
        (_strandset_candidate, strandset_rows, MAX_PROMPT_CHARS),
        (_chat_candidate, chat_rows, MAX_CHAT_CHARS),
    )
    for read, rows, cap in sources:
        for row in rows:
            candidate = read(row=row)
            if isinstance(candidate, str):
                skipped[candidate] += 1
            elif len(_text(candidate.messages)) > cap:
                skipped["over the length cap"] += 1
            elif candidate.key in seen:
                skipped["repeated"] += 1
            else:
                seen.add(candidate.key)
                pools[_split(candidate=candidate, seed=seed)].setdefault(candidate.stratum, []).append(candidate)

    chosen = {}
    for split in Quotas._fields:
        chosen[split] = {}
        for stratum, wanted in getattr(quotas, split).items():
            pool = sorted(
                pools[split].get(stratum, []),
                key=lambda candidate: (_unit(seed=seed, label=f"pick:{candidate.key}"), candidate.key),
            )
            if len(pool) < wanted:
                raise PromptSetError(f"{split} {stratum}: {wanted} wanted, {len(pool)} available")
            chosen[split][stratum] = pool[:wanted]

    capture = [
        _capture_prompt(split=split, candidate=candidate, seed=seed)
        for split in ("dev", "fit")
        for candidate in _in_proportion(chosen=chosen[split])
    ]
    heldout_candidates = _in_proportion(chosen=chosen["heldout"])
    heldout = [
        _prompt(split="heldout", candidate=candidate, sampling=SAMPLED, max_tokens=HELDOUT_MAX_TOKENS)
        for candidate in heldout_candidates
    ]
    is_chat = [candidate.stratum == CHAT for candidate in heldout_candidates]
    counts: dict = {split: {stratum: len(prompts) for stratum, prompts in chosen[split].items()} for split in chosen}
    counts["available"] = {
        split: {stratum: len(pool) for stratum, pool in sorted(pools[split].items())} for split in pools
    }
    counts["skipped"] = skipped
    return PromptSets(
        capture=capture,
        heldout_code=list(seed_prompts) + [prompt for prompt, chat in zip(heldout, is_chat) if not chat],
        heldout_chat=[prompt for prompt, chat in zip(heldout, is_chat) if chat],
        counts=counts,
    )


def _read_parquet(*, path: str, columns: list) -> list:
    # Only the command reads parquet, so building lists from rows needs no pyarrow.
    import pyarrow.parquet as parquet

    return parquet.read_table(path, columns=columns).to_pylist()


def _read_jsonl(*, path: str) -> list:
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]


def _write_list(*, path: Path, prompts: list) -> dict:
    path.write_text("".join(json.dumps(prompt) + "\n" for prompt in prompts))
    return {"prompts": len(prompts), "sha256": file_sha256(path)}


def main(argv: Optional[list] = None, *, quotas: Quotas = QUOTAS) -> int:
    parser = argparse.ArgumentParser(description="Build the frozen prompt lists of a drafter training capture.")
    parser.add_argument("--magicoder", required=True, help="Magicoder-OSS-Instruct-75K parquet")
    parser.add_argument("--strandset", required=True, help="Strandset-Rust-v1 train parquet")
    parser.add_argument("--chat-corpus", required=True, help="JSONL of rendered conversations")
    parser.add_argument("--heldout-seed", required=True, help="prompt list that opens heldout-code.jsonl")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the lists")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    if args.out.exists():
        print(f"refused: {args.out} exists", file=sys.stderr)
        return 2
    inputs = {
        "magicoder": args.magicoder,
        "strandset": args.strandset,
        "chat_corpus": args.chat_corpus,
        "heldout_seed": args.heldout_seed,
    }
    try:
        sets = build_sets(
            magicoder_rows=_read_parquet(path=args.magicoder, columns=["lang", "problem"]),
            strandset_rows=_read_parquet(path=args.strandset, columns=["crate_name", "task_category", "input_data"]),
            chat_rows=_read_jsonl(path=args.chat_corpus),
            seed_prompts=[prompt._asdict() for prompt in load_prompts(args.heldout_seed)],
            quotas=quotas,
            seed=args.seed,
        )
        digests = {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in inputs.items()}
    except (OSError, ValueError, KeyError, ClientError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True)
    outputs = {
        "capture.jsonl": _write_list(path=args.out / "capture.jsonl", prompts=sets.capture),
        "heldout-code.jsonl": _write_list(path=args.out / "heldout-code.jsonl", prompts=sets.heldout_code),
        "heldout-chat.jsonl": _write_list(path=args.out / "heldout-chat.jsonl", prompts=sets.heldout_chat),
    }
    manifest = {
        "seed": args.seed,
        "quotas": quotas._asdict(),
        "shares": {
            "heldout": HELDOUT_SHARE,
            "dev": DEV_SHARE,
            "chat_heldout": CHAT_HELDOUT_SHARE,
            "greedy": GREEDY_SHARE,
        },
        "caps": {"prompt_chars": MAX_PROMPT_CHARS, "chat_chars": MAX_CHAT_CHARS},
        "max_tokens": {"capture": CAPTURE_MAX_TOKENS, "heldout": HELDOUT_MAX_TOKENS},
        "counts": sets.counts,
        "inputs": digests,
        "outputs": outputs,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
