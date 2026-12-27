"""Read capture directories into the fit and dev sessions that training and the dev report use.

A capture directory is the capture driver's: `sessions/<session-id>/` (see capture_reader), `manifest.jsonl` with one
line per listed session (`session_id`, `prompt_id`) and `prompts.sha256`. A prompt id reads `<split>-<group>-<rest>`.

The anchor at generated index g of a session is position prompt_len + g. A session's usable anchors are one range of
indices; every other generated index is skipped under the first reason that applies to it.
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from capture_driver import MANIFEST_FILE, PROMPTS_HASH_FILE
from capture_reader import META_FILE, load_session
from verify_inputs import CONTEXT_NOT_STORED, InputRefused, check_session, has_confidence

PAST_RESPONSE = "past the response"
NO_TARGET_ROW = "no target row"
SPLITS = ("fit", "dev")
NO_MANIFEST_LINE = "no manifest line"
OTHER_PREFIX = "other prefix"
NO_GROUP = "other"


class SessionAnchors(NamedTuple):
    path: Path
    session_id: str
    group: str
    prompt_len: int
    response_len: int
    window: int
    temperature: float
    sts_temperatures: Optional[tuple]
    # Generated indices first_anchor to first_anchor + num_anchors - 1 are anchors.
    first_anchor: int
    num_anchors: int


class TrainingData(NamedTuple):
    fit: tuple
    dev: tuple
    counts: dict
    captures: list


def read_training_data(*, capture_dirs: Sequence, cache, require: str) -> TrainingData:
    """Check every session of the capture directories; require names the split that must have a usable anchor."""
    assert require in SPLITS, require
    captures = [Path(capture) for capture in capture_dirs]
    resolved = [capture.resolve() for capture in captures]
    for index, directory in enumerate(resolved):
        if directory in resolved[:index]:
            raise InputRefused(f"capture directory {directory} is given twice")

    splits = {split: [] for split in SPLITS}
    counts = {
        split: {
            "used": 0,
            "skipped": dict.fromkeys((PAST_RESPONSE, CONTEXT_NOT_STORED, NO_TARGET_ROW), 0),
            "masked_draft_positions": 0,
        }
        for split in SPLITS
    }
    counts["ignored_sessions"] = {NO_MANIFEST_LINE: 0, OTHER_PREFIX: 0}
    digests = []
    top_k = None
    for capture in captures:
        hash_file = capture / PROMPTS_HASH_FILE
        if not hash_file.is_file():
            raise InputRefused(f"capture {capture} has no {PROMPTS_HASH_FILE}")
        prompts = _read_manifest(capture)
        sessions = capture / "sessions"
        paths = sorted(sessions.iterdir()) if sessions.is_dir() else []
        absent = sorted(prompts.keys() - {path.name for path in paths})
        if absent:
            raise InputRefused(f"capture {capture}: sessions {absent} of the manifest are absent")

        listed = {split: [] for split in SPLITS}
        for path in paths:
            prompt_id = prompts.get(path.name)
            # The session's arrays live only inside this call.
            anchors, generated, session_top_k = _read_session(path=path, prompt_id=prompt_id, cache=cache)
            if prompt_id is None:
                counts["ignored_sessions"][NO_MANIFEST_LINE] += 1
                continue
            split = prompt_id.split("-", 1)[0]
            if split not in SPLITS or "-" not in prompt_id:
                counts["ignored_sessions"][OTHER_PREFIX] += 1
                continue
            if top_k is None:
                top_k = (session_top_k, path.name)
            elif session_top_k != top_k[0]:
                raise InputRefused(
                    f"session {path.name}: target_top_k is {session_top_k} and session {top_k[1]} has {top_k[0]}; "
                    "they cannot share a batch"
                )
            _count(counts=counts[split], session=anchors, generated=generated, block_size=cache.model.block_size)
            splits[split].append(anchors)
            meta_sha256 = hashlib.sha256((path / META_FILE).read_bytes()).hexdigest()
            listed[split].append([path.name, meta_sha256])

        digests.append(
            {
                "prompts_sha256": hash_file.read_text().strip(),
                **{
                    f"{split}_sessions_sha256": hashlib.sha256(json.dumps(listed[split]).encode()).hexdigest()
                    for split in SPLITS
                },
            }
        )

    if not counts[require]["used"]:
        raise InputRefused(f"no usable {require} anchor in {[str(capture) for capture in captures]}")
    return TrainingData(fit=tuple(splits["fit"]), dev=tuple(splits["dev"]), counts=counts, captures=digests)


def _read_manifest(capture: Path) -> dict:
    """Session id to prompt id."""
    path = capture / MANIFEST_FILE
    # An unterminated last line is still being appended, or its writer died.
    lines = path.read_bytes().split(b"\n")[:-1] if path.exists() else []
    prompts = {}
    for number, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
            session_id, prompt_id = str(entry["session_id"]), str(entry["prompt_id"])
        except (ValueError, KeyError, TypeError) as error:
            raise InputRefused(f"{path} line {number}: {error!r}") from error
        if prompts.setdefault(session_id, prompt_id) != prompt_id:
            raise InputRefused(
                f"{path}: session {session_id} is mapped to two prompts, {prompts[session_id]} and {prompt_id}"
            )
    return prompts


def _read_session(*, path: Path, prompt_id: Optional[str], cache) -> tuple:
    """The session's anchors, its number of generated tokens and its target_top_k."""
    session = load_session(path)
    check_session(session=session, cache=cache)
    meta = session.meta
    window = meta["window"]
    if window != cache.model.window:
        raise InputRefused(
            f"session {path.name}: window is {window} in the session and {cache.model.window} in the cache"
        )

    prompt_len, response_len = meta["prompt_len"], meta["response_len"]
    first = 0
    if meta["window_rows_absent"]:
        first_stored = prompt_len - min(window, prompt_len) + meta["window_rows_absent"]
        first = min(max(0, first_stored + window - prompt_len), response_len)
    parts = (prompt_id or "").split("-")
    anchors = SessionAnchors(
        path=path,
        session_id=path.name,
        group=parts[1] if len(parts) > 1 and parts[1] else NO_GROUP,
        prompt_len=prompt_len,
        response_len=response_len,
        window=window,
        temperature=float(meta["sampling"].get("temperature", 1.0)),
        sts_temperatures=tuple(meta["sts_temperatures"]) if has_confidence(session) else None,
        first_anchor=first,
        # The response's last index has no target row.
        num_anchors=max(0, response_len - 1 - first),
    )
    return anchors, meta["num_generated_tokens"], meta["target_top_k"]


def _count(*, counts: dict, session: SessionAnchors, generated: int, block_size: int) -> None:
    used = session.num_anchors
    counts["used"] += used
    counts["skipped"][PAST_RESPONSE] += generated - session.response_len
    counts["skipped"][CONTEXT_NOT_STORED] += session.first_anchor
    counts["skipped"][NO_TARGET_ROW] += session.response_len - session.first_anchor - used
    # The anchor with r target rows left in the response, r from 1 to used, masks the other block_size - r.
    counts["masked_draft_positions"] += sum(max(0, block_size - rows) for rows in range(1, used + 1))
