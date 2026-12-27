"""Write a dense cache of the synthetic draft and capture directories that belong to it, for tests.

A capture directory is the capture driver's: sessions/<session-id>/ (see capture_reader), manifest.jsonl with
one line per listed session, and prompts.sha256, the digest of the prompt list it was started with.
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
import torch
from capture_driver import MANIFEST_FILE, PROMPTS_HASH_FILE
from dense_cache import build_cache
from fake_draft import fake_decode, write_draft_and_target
from fake_sessions import Verify, write_session

PROMPT_LEN = 20
# One per draft position of the synthetic draft's block.
STS_TEMPERATURES = (0.7, 1.0, 1.3, 1.6, 1.9)


class CaptureSession(NamedTuple):
    # None writes the session without a manifest line.
    prompt_id: Optional[str]
    verifies: Sequence[Verify]
    # None is every committed token.
    response_len: Optional[int] = None
    window_rows_absent: int = 0
    # None records no temperature in the sampling settings.
    temperature: Optional[float] = 0.6
    schema_version: int = 2
    sts_temperatures: Optional[Sequence[float]] = STS_TEMPERATURES
    target_top_k: int = 4
    seed: int = 0


def build_training_cache(root, **config_overrides) -> Path:
    """Write root/draft, root/target and root/cache; the overrides are those of write_draft_and_target."""
    root = Path(root)
    # 64 values of each key lie outside RoPE: one tile of the served store, so the FP8 store can be turned on.
    overrides = {"head_dim": 80, "qk_rope_head_dim": 16, **config_overrides}
    draft_dir, target_dir = write_draft_and_target(root, **overrides)
    return build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode)


def write_capture(capture_dir, *, cache, sessions: Sequence[CaptureSession]) -> Path:
    """Publish the sessions into capture_dir, which may already hold some; cache is an open DenseCache."""
    capture_dir = Path(capture_dir)
    capture_dir.mkdir(parents=True, exist_ok=True)
    digest_file = capture_dir / PROMPTS_HASH_FILE
    if not digest_file.exists():
        prompts = "".join(f"{session.prompt_id}\n" for session in sessions)
        digest_file.write_text(hashlib.sha256(prompts.encode()).hexdigest() + "\n")
    for session in sessions:
        _write_one(capture_dir=capture_dir, cache=cache, session=session)
    return capture_dir


def _next_session_id(*, capture_dir: Path, prompt_id: Optional[str]) -> str:
    stem = "unlisted" if prompt_id is None else prompt_id
    attempt = 1
    while (capture_dir / "sessions" / f"{stem}.a{attempt}").exists():
        attempt += 1
    return f"{stem}.a{attempt}"


def _write_one(*, capture_dir: Path, cache, session: CaptureSession) -> None:
    model = cache.model
    generator = torch.Generator().manual_seed(session.seed)

    def tokens(*shape) -> np.ndarray:
        return torch.randint(model.vocab_size, shape, generator=generator, dtype=torch.int32).numpy()

    accepted = [verify.num_correct_drafts for verify in session.verifies]
    committed = sum(count + 1 for count in accepted)
    generated = tokens(1 + committed)
    proposed = tokens(len(session.verifies), model.block_size)
    done = 1
    for row, count in enumerate(accepted):
        proposed[row, :count] = generated[done : done + count]
        done += count + 1

    prompt_rows = min(model.window, PROMPT_LEN) - session.window_rows_absent
    values = model.num_target_layers * model.hidden_size
    features = torch.randn(prompt_rows + committed, values, generator=generator).bfloat16()

    logits = torch.randn(len(generated), model.vocab_size, generator=generator, dtype=torch.float64) * 3
    top = logits.topk(session.target_top_k)
    response_len = len(generated) if session.response_len is None else session.response_len
    sampling = {} if session.temperature is None else {"temperature": session.temperature}
    session_id = _next_session_id(capture_dir=capture_dir, prompt_id=session.prompt_id)

    write_session(
        capture_dir,
        session_id=session_id,
        prompt_len=PROMPT_LEN,
        window=model.window,
        verifies=session.verifies,
        response_len=response_len,
        schema_version=session.schema_version,
        sts_temperatures=None if session.sts_temperatures is None else list(session.sts_temperatures),
        window_rows_absent=session.window_rows_absent,
        block_size=model.block_size,
        values_per_layer=model.hidden_size,
        target_layer_ids=list(range(1, model.num_target_layers + 1)),
        target_top_k=session.target_top_k,
        sampling=sampling,
        generated_tokens=generated,
        draft_config_sha256=cache.manifest["draft_config_sha256"],
        target_config_sha256=cache.manifest["target_config_sha256"],
        arrays={
            "features.bf16": features.view(torch.int16).numpy().view(np.uint16),
            "tokens.i32": np.concatenate([tokens(prompt_rows), generated[:-1]]),
            "verify_proposed_tokens.i32": proposed,
            "target_topk_ids.i32": top.indices.numpy(),
            "target_topk_logits.f32": top.values.numpy(),
            "target_logsumexp.f32": torch.logsumexp(logits, dim=-1).numpy(),
        },
    )

    if session.prompt_id is None:
        return
    entry = {
        "prompt_id": session.prompt_id,
        "sampling": sampling,
        "session_id": session_id,
        "prompt_token_count": PROMPT_LEN,
        "generated_token_count": len(generated),
        "response_token_ids": generated[:response_len].tolist(),
    }
    with open(capture_dir / MANIFEST_FILE, "a") as file:
        file.write(json.dumps(entry) + "\n")
