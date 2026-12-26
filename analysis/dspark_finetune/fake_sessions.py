"""Write small valid capture sessions for tests of the reader and the driver."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
from capture_reader import ARRAY_DTYPES, META_FILE, SCHEMA_VERSION, array_shapes


class Verify(NamedTuple):
    num_correct_drafts: int
    # None is the full width, block_size + 1.
    width: Optional[int] = None
    draft_probs_present: bool = True


def write_session(
    capture_dir,
    *,
    session_id: str,
    prompt_len: int,
    window: int,
    verifies: Sequence[Verify],
    response_len: int,
    **overrides,
) -> Path:
    """Publish a session. Overrides replace meta.json values, or generated_tokens (G ids)."""
    generated = overrides.pop("generated_tokens", None)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "prompt_len": prompt_len,
        "response_len": response_len,
        "window": window,
        "window_rows_absent": 0,
        "block_size": 5,
        "target_top_k": 4,
        "draft_top_k": 2,
        "target_layer_ids": [37, 38, 39],
        "values_per_layer": 4,
        "sampling": {},
        "finish_reason": "length",
        "target_path": "/fake/target",
        "target_config_sha256": "0" * 64,
        "draft_path": "/fake/draft",
        "draft_config_sha256": "0" * 64,
        "server_commit": "unknown",
        **overrides,
    }
    committed = sum(verify.num_correct_drafts + 1 for verify in verifies)
    window_rows = min(window, prompt_len)
    prompt_rows = window_rows - meta["window_rows_absent"]
    meta["num_rows"] = prompt_rows + committed
    meta["num_generated_tokens"] = 1 + committed
    meta["num_verifies"] = len(verifies)
    meta["verifies_without_draft_probs"] = sum(
        not verify.draft_probs_present for verify in verifies
    )
    if generated is None:
        generated = 1000 + np.arange(1 + committed)
    generated = np.asarray(generated, dtype=np.int32)
    assert len(generated) == 1 + committed, "generated_tokens must hold G ids"

    shapes = array_shapes(meta)
    block = meta["block_size"]
    arrays = {
        name: np.zeros(shapes[name], dtype=dtype)
        for name, dtype in ARRAY_DTYPES.items()
    }
    # Every uint16 pattern is a valid row value, BF16 NaNs included.
    arrays["features.bf16"].flat = np.arange(arrays["features.bf16"].size) * 4093 % 65536
    first = prompt_len - prompt_rows
    arrays["positions.i32"][:] = np.arange(first, first + meta["num_rows"])
    arrays["tokens.i32"][:prompt_rows] = 100 + np.arange(first, prompt_len)
    arrays["tokens.i32"][prompt_rows:] = generated[:-1]
    arrays["generated_tokens.i32"][:] = generated
    for name in ("target_topk_ids.i32", "target_topk_logits.f32"):
        arrays[name].flat = np.arange(arrays[name].size)
    arrays["target_logsumexp.f32"][:] = np.arange(len(generated)) + 0.5

    arrays["verify_proposed_tokens.i32"][:] = 7000 + np.arange(block)
    arrays["draft_topk_ids.i32"][:] = -1
    done = 1
    for i, verify in enumerate(verifies):
        accepted = verify.num_correct_drafts
        arrays["verify_anchor_positions.i32"][i] = prompt_len + done - 1
        arrays["verify_widths.i32"][i] = (
            block + 1 if verify.width is None else verify.width
        )
        arrays["verify_num_correct_drafts.i32"][i] = accepted
        arrays["verify_proposed_tokens.i32"][i, :accepted] = generated[
            done : done + accepted
        ]
        arrays["verify_bonus_tokens.i32"][i] = generated[done + accepted]
        arrays["verify_draft_probs_present.u8"][i] = verify.draft_probs_present
        if verify.draft_probs_present:
            arrays["draft_topk_ids.i32"][i] = np.arange(meta["draft_top_k"])
            arrays["draft_topk_probs.f32"][i] = 0.25
        done += accepted + 1

    root = Path(capture_dir)
    partial = root / "partial" / session_id
    partial.mkdir(parents=True)
    meta["files"] = {}
    for name, array in arrays.items():
        data = array.tobytes()
        (partial / name).write_bytes(data)
        meta["files"][name] = {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    (partial / META_FILE).write_text(json.dumps(meta))
    (root / "sessions").mkdir(exist_ok=True)
    return partial.rename(root / "sessions" / session_id)
