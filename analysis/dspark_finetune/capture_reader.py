"""Load and check DSPARK training capture sessions (schema version 1).

A session is the directory <capture-dir>/sessions/<session-id>/, published by one rename from
<capture-dir>/partial/<session-id>/. It holds meta.json and exactly the array files below, each
little-endian, row-major, without a header. N is the number of feature rows, G the committed
generated tokens, V the verifies, B the block size, Kt and Kd the target and drafter top-K sizes,
R = len(target_layer_ids) * values_per_layer.

    file                            dtype   shape
    features.bf16                   uint16  N x R       BF16 bit patterns of the target features
    positions.i32                   int32   N           position of each feature row
    tokens.i32                      int32   N           token id of each feature row
    generated_tokens.i32            int32   G           the committed output tokens
    target_topk_ids.i32             int32   G x Kt      row i: distribution of generated token i
    target_topk_logits.f32          float32 G x Kt      raw logits, before any sampling setting
    target_logsumexp.f32            float32 G           over the whole vocabulary
    verify_anchor_positions.i32     int32   V
    verify_widths.i32               int32   V           1 to B + 1
    verify_num_correct_drafts.i32   int32   V           accepted drafts, bonus token excluded
    verify_bonus_tokens.i32         int32   V
    verify_draft_probs_present.u8   uint8   V           0: probabilities were not taken
    verify_proposed_tokens.i32      int32   V x B
    draft_topk_ids.i32              int32   V x B x Kd  -1 where the flag is 0
    draft_topk_probs.f32            float32 V x B x Kd  0 where the flag is 0

A width counts the anchor plus the drafts checked. Draft probabilities are the temperature-1
softmax of the corrected draft logits. Target and draft top-K entries are in descending order.

meta.json keys:

    schema_version                1
    session_id                    the request id
    num_rows                      N
    num_generated_tokens          G
    num_verifies                  V
    prompt_len                    prompt tokens; also the position of generated token 0
    response_len                  tokens in the response, 1 to G
    window                        the drafter's attention window in rows
    window_rows_absent            of the last min(window, prompt_len) prompt rows, those not stored
    verifies_without_draft_probs  verifies whose flag is 0
    block_size, target_top_k, draft_top_k       B, Kt, Kd
    target_layer_ids, values_per_layer          the layout of a feature row
    files                         {array file name: {"size": bytes, "sha256": hex digest}}
    sampling                      the request's sampling settings
    finish_reason                 why the request finished
    target_path, target_config_sha256           the target and the digest of its config.json
    draft_path, draft_config_sha256             the draft and the digest of its config.json
    server_commit                 the server's git commit, or "unknown"

So G = 1 + sum(num_correct_drafts + 1), and N is the stored prompt rows plus the same sum: the
last generated token has no feature row.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, NamedTuple, NoReturn

import numpy as np

SCHEMA_VERSION = 1
META_FILE = "meta.json"

ARRAY_DTYPES = {
    "features.bf16": np.dtype("<u2"),
    "positions.i32": np.dtype("<i4"),
    "tokens.i32": np.dtype("<i4"),
    "generated_tokens.i32": np.dtype("<i4"),
    "target_topk_ids.i32": np.dtype("<i4"),
    "target_topk_logits.f32": np.dtype("<f4"),
    "target_logsumexp.f32": np.dtype("<f4"),
    "verify_anchor_positions.i32": np.dtype("<i4"),
    "verify_widths.i32": np.dtype("<i4"),
    "verify_num_correct_drafts.i32": np.dtype("<i4"),
    "verify_bonus_tokens.i32": np.dtype("<i4"),
    "verify_draft_probs_present.u8": np.dtype("u1"),
    "verify_proposed_tokens.i32": np.dtype("<i4"),
    "draft_topk_ids.i32": np.dtype("<i4"),
    "draft_topk_probs.f32": np.dtype("<f4"),
}

META_KEYS = frozenset(
    (
        "schema_version",
        "session_id",
        "num_rows",
        "num_generated_tokens",
        "num_verifies",
        "prompt_len",
        "response_len",
        "window",
        "window_rows_absent",
        "verifies_without_draft_probs",
        "block_size",
        "target_top_k",
        "draft_top_k",
        "target_layer_ids",
        "values_per_layer",
        "files",
        "sampling",
        "finish_reason",
        "target_path",
        "target_config_sha256",
        "draft_path",
        "draft_config_sha256",
        "server_commit",
    )
)
# A float or a string here would pass some checks and fail in a reader's indexing.
_INTEGER_KEYS = (
    "num_rows",
    "num_generated_tokens",
    "num_verifies",
    "prompt_len",
    "response_len",
    "window",
    "window_rows_absent",
    "verifies_without_draft_probs",
    "block_size",
    "target_top_k",
    "draft_top_k",
    "values_per_layer",
)


class SessionError(ValueError):
    def __init__(self, *, session: str, check: str, detail: str):
        super().__init__(f"session {session} failed the {check} check: {detail}")
        self.session = session
        self.check = check


class Session(NamedTuple):
    meta: dict
    features: np.ndarray
    positions: np.ndarray
    tokens: np.ndarray
    generated_tokens: np.ndarray
    target_topk_ids: np.ndarray
    target_topk_logits: np.ndarray
    target_logsumexp: np.ndarray
    verify_anchor_positions: np.ndarray
    verify_widths: np.ndarray
    verify_num_correct_drafts: np.ndarray
    verify_bonus_tokens: np.ndarray
    verify_draft_probs_present: np.ndarray
    verify_proposed_tokens: np.ndarray
    draft_topk_ids: np.ndarray
    draft_topk_probs: np.ndarray


def array_shapes(meta: dict) -> dict:
    """The shape of every array file, from the counts in meta."""
    n, g, v = meta["num_rows"], meta["num_generated_tokens"], meta["num_verifies"]
    block, kt, kd = meta["block_size"], meta["target_top_k"], meta["draft_top_k"]
    values_per_row = len(meta["target_layer_ids"]) * meta["values_per_layer"]
    return {
        "features.bf16": (n, values_per_row),
        "positions.i32": (n,),
        "tokens.i32": (n,),
        "generated_tokens.i32": (g,),
        "target_topk_ids.i32": (g, kt),
        "target_topk_logits.f32": (g, kt),
        "target_logsumexp.f32": (g,),
        "verify_anchor_positions.i32": (v,),
        "verify_widths.i32": (v,),
        "verify_num_correct_drafts.i32": (v,),
        "verify_bonus_tokens.i32": (v,),
        "verify_draft_probs_present.u8": (v,),
        "verify_proposed_tokens.i32": (v, block),
        "draft_topk_ids.i32": (v, block, kd),
        "draft_topk_probs.f32": (v, block, kd),
    }


def load_session(path) -> Session:
    """Check a session and return its arrays; features is a read-only memory map."""
    path = Path(path)

    def fail(*, check: str, detail: str) -> NoReturn:
        raise SessionError(session=path.name, check=check, detail=detail)

    try:
        meta = json.loads((path / META_FILE).read_bytes())
    except (OSError, ValueError) as error:
        fail(check="meta", detail=str(error))
    if not isinstance(meta, dict):
        fail(check="meta", detail="not a JSON object")
    # Every shape, size and content check reads meta, so a malformed value can raise in any of them.
    try:
        return _load_checked(path=path, meta=meta, fail=fail)
    except SessionError:
        raise
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as error:
        fail(check="meta", detail=repr(error))


def _load_checked(*, path: Path, meta: dict, fail) -> Session:
    if meta.get("schema_version") != SCHEMA_VERSION:
        version = meta.get("schema_version")
        fail(check="schema_version", detail=f"unknown version {version!r}")
    missing = META_KEYS - meta.keys()
    missing |= ARRAY_DTYPES.keys() - meta.get("files", {}).keys()
    if missing:
        fail(check="meta", detail=f"missing keys {sorted(missing)}")
    wrong = [key for key in _INTEGER_KEYS if type(meta[key]) is not int]
    if wrong:
        fail(check="meta", detail=f"not integers: {wrong}")

    present = set(os.listdir(path))
    expected = {META_FILE, *ARRAY_DTYPES}
    if present != expected:
        fail(
            check="file_set",
            detail=f"missing {sorted(expected - present)}, extra {sorted(present - expected)}",
        )

    shapes = array_shapes(meta)
    for name, dtype in ARRAY_DTYPES.items():
        record = meta["files"][name]
        size = (path / name).stat().st_size
        wanted = int(np.prod(shapes[name])) * dtype.itemsize
        if not size == wanted == record["size"]:
            fail(
                check="size",
                detail=f"{name} has {size} bytes, counts give {wanted}, meta {record['size']}",
            )
        with open(path / name, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != record["sha256"]:
            fail(check="sha256", detail=name)

    arrays = {}
    for name, dtype in ARRAY_DTYPES.items():
        if name == "features.bf16" and meta["num_rows"]:
            array = np.memmap(path / name, dtype=dtype, mode="r", shape=shapes[name])
        else:
            array = np.fromfile(path / name, dtype=dtype).reshape(shapes[name])
        arrays[name.split(".")[0]] = array
    arrays["features"].flags.writeable = False
    session = Session(meta=meta, **arrays)
    _check_contents(session=session, fail=fail)
    return session


def _check_contents(*, session: Session, fail) -> None:
    meta = session.meta
    prompt_len, block = meta["prompt_len"], meta["block_size"]
    g, v = meta["num_generated_tokens"], meta["num_verifies"]
    accepted = session.verify_num_correct_drafts.astype(np.int64)
    committed = int((accepted + 1).sum())
    window_rows = min(meta["window"], prompt_len)
    absent = meta["window_rows_absent"]
    prompt_rows = window_rows - absent

    if not 0 <= absent <= window_rows:
        fail(check="counts", detail=f"{absent} absent rows of a window of {window_rows}")
    if g != 1 + committed:
        fail(check="counts", detail=f"G is {g}, the verifies give {1 + committed}")
    if meta["num_rows"] != prompt_rows + committed:
        fail(
            check="counts",
            detail=f"N is {meta['num_rows']}, expected {prompt_rows + committed}",
        )

    positions = session.positions.astype(np.int64)
    if len(positions):
        if np.any(np.diff(positions) != 1):
            fail(check="positions", detail="not contiguous")
        if positions[-1] != prompt_len + g - 2:
            end = prompt_len + g - 2
            fail(check="positions", detail=f"end at {positions[-1]}, not {end}")
    stored = int((positions < prompt_len).sum())
    if stored != prompt_rows:
        fail(check="positions", detail=f"{stored} prompt rows, expected {prompt_rows}")

    anchors = prompt_len + np.cumsum(accepted + 1) - (accepted + 1)
    if not np.array_equal(session.verify_anchor_positions, anchors):
        fail(check="anchors", detail="an anchor does not follow the previous verify")

    widths = session.verify_widths
    if np.any((widths < 1) | (widths > block + 1)):
        fail(check="widths", detail=f"outside 1 to {block + 1}")
    if np.any((accepted < 0) | (accepted >= widths)):
        fail(check="widths", detail="an accepted count is not below its width")

    generated = session.generated_tokens
    rebuilt = [generated[:1]]
    for i in range(v):
        rebuilt.append(session.verify_proposed_tokens[i, : accepted[i]])
        rebuilt.append(session.verify_bonus_tokens[i : i + 1])
    if not np.array_equal(np.concatenate(rebuilt), generated):
        fail(check="generated_tokens", detail="the verify records give a different stream")

    if not np.array_equal(session.tokens[positions >= prompt_len], generated[:-1]):
        fail(
            check="feature_tokens",
            detail="feature token ids differ from the generated stream",
        )

    if not 1 <= meta["response_len"] <= g:
        fail(check="response_len", detail=f"{meta['response_len']} is not within 1 to {g}")

    zero_flags = int((session.verify_draft_probs_present == 0).sum())
    if zero_flags != meta["verifies_without_draft_probs"]:
        fail(
            check="draft_probs_present",
            detail=f"{zero_flags} zero flags, meta says {meta['verifies_without_draft_probs']}",
        )


def iter_sessions(capture_dir) -> Iterator[Session]:
    """Yield the published sessions; partial/ and rejected/ are never read."""
    sessions = Path(capture_dir) / "sessions"
    if not sessions.is_dir():
        return
    for path in sorted(sessions.iterdir()):
        yield load_session(path)
