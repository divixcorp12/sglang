"""Write small valid capture sessions for tests of the reader and the driver."""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
from capture_reader import ARRAY_DTYPES, META_FILE, PROBE_DTYPES, array_shapes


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
    schema_version: int = 1,
    sts_temperatures: Optional[Sequence[float]] = None,
    probe_step_logits: Optional[np.ndarray] = None,
    probe_confidence: Optional[np.ndarray] = None,
    arrays: Optional[dict] = None,
    **overrides,
) -> Path:
    """Publish a session. Overrides replace meta.json values, or generated_tokens (G ids).

    arrays replaces whole array files by name; probe files are written when given."""
    generated = overrides.pop("generated_tokens", None)
    version_2 = {}
    if schema_version == 2:
        version_2 = {
            "sts_temperatures": sts_temperatures,
            "num_probed_verifies": (
                0 if probe_step_logits is None else len(probe_step_logits)
            ),
        }
    replaced = arrays or {}
    meta = {
        "schema_version": schema_version,
        **version_2,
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
    files = {
        name: np.zeros(shapes[name], dtype=dtype)
        for name, dtype in ARRAY_DTYPES.items()
    }
    # Every uint16 pattern is a valid row value, BF16 NaNs included.
    files["features.bf16"].flat = np.arange(files["features.bf16"].size) * 4093 % 65536
    first = prompt_len - prompt_rows
    files["positions.i32"][:] = np.arange(first, first + meta["num_rows"])
    files["tokens.i32"][:prompt_rows] = 100 + np.arange(first, prompt_len)
    files["tokens.i32"][prompt_rows:] = generated[:-1]
    files["generated_tokens.i32"][:] = generated
    for name in ("target_topk_ids.i32", "target_topk_logits.f32"):
        files[name].flat = np.arange(files[name].size)
    files["target_logsumexp.f32"][:] = np.arange(len(generated)) + 0.5

    files["verify_proposed_tokens.i32"][:] = 7000 + np.arange(block)
    files["draft_topk_ids.i32"][:] = -1
    done = 1
    for i, verify in enumerate(verifies):
        accepted = verify.num_correct_drafts
        files["verify_anchor_positions.i32"][i] = prompt_len + done - 1
        files["verify_widths.i32"][i] = (
            block + 1 if verify.width is None else verify.width
        )
        files["verify_num_correct_drafts.i32"][i] = accepted
        files["verify_proposed_tokens.i32"][i, :accepted] = generated[
            done : done + accepted
        ]
        files["verify_bonus_tokens.i32"][i] = generated[done + accepted]
        files["verify_draft_probs_present.u8"][i] = verify.draft_probs_present
        if verify.draft_probs_present:
            files["draft_topk_ids.i32"][i] = np.arange(meta["draft_top_k"])
            files["draft_topk_probs.f32"][i] = 0.25
        done += accepted + 1

    for name, array in replaced.items():
        array = np.asarray(array, dtype=ARRAY_DTYPES[name])
        assert array.shape == shapes[name], f"{name} must have shape {shapes[name]}"
        files[name] = array
    for name, probe in zip(PROBE_DTYPES, (probe_step_logits, probe_confidence)):
        if probe is not None:
            files[name] = np.asarray(probe, dtype=PROBE_DTYPES[name])

    root = Path(capture_dir)
    partial = root / "partial" / session_id
    partial.mkdir(parents=True)
    meta["files"] = {}
    for name, array in files.items():
        data = array.tobytes()
        (partial / name).write_bytes(data)
        meta["files"][name] = {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if name in PROBE_DTYPES:
            meta["files"][name]["shape"] = list(array.shape)
    (partial / META_FILE).write_text(json.dumps(meta))
    (root / "sessions").mkdir(exist_ok=True)
    return partial.rename(root / "sessions" / session_id)
