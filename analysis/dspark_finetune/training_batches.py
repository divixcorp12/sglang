"""Turn anchors into drafter inputs and target rows, and fix the order the fit anchors are drawn in.

The anchor at generated index g is teacher-forced on generated tokens g + 1 to g + B and is scored against target
rows g + 1 to g + B; a draft position whose target row is at or past response_len is masked and its values are zero.
Epoch e of the sampling stream is a permutation of all anchors seeded with (seed, e); a sampling position is an index
into the epochs laid end to end.
"""

import hashlib
import json
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from typing import NamedTuple, Sequence

import numpy as np
import torch
from capture_reader import ARRAY_DTYPES, META_FILE, array_shapes
from training_data import SessionAnchors
from verify_inputs import context_rows


class Anchor(NamedTuple):
    session: SessionAnchors
    # The generated index the block is drafted from.
    index: int


class AnchorList:
    """The anchors of the sessions, in session order."""

    def __init__(self, sessions: Sequence[SessionAnchors]):
        self._sessions = tuple(sessions)
        self._ends = list(accumulate(session.num_anchors for session in self._sessions))

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, i: int) -> Anchor:
        if not 0 <= i < len(self):
            raise IndexError(i)
        # bisect_right passes over sessions without anchors.
        number = bisect_right(self._ends, i)
        session = self._sessions[number]
        return Anchor(session, session.first_anchor + i - (self._ends[number] - session.num_anchors))


class AnchorBatch(NamedTuple):
    # OfflineDrafter.forward's arguments; proposed_tokens are the teacher tokens [n, B].
    inputs: dict
    target_ids: torch.Tensor  # [n, B, K]
    target_logits: torch.Tensor  # [n, B, K]
    target_logsumexp: torch.Tensor  # [n, B]
    mask: torch.Tensor  # [n, B], bool
    temperatures: torch.Tensor  # [n], request temperatures
    has_sts: torch.Tensor  # [n], bool


def build_batch(*, anchors: Sequence[Anchor], device) -> AnchorBatch:
    """Row i belongs to anchors[i]; all sessions must share the window, block size and target_top_k."""
    rows_of = {}
    for row, anchor in enumerate(anchors):
        rows_of.setdefault(anchor.session.path, []).append(row)

    parts = []
    for rows in rows_of.values():
        indices = np.array([anchors[row].index for row in rows], dtype=np.int64)
        parts.append(_read_rows(session=anchors[rows[0]].session, indices=indices))

    # The parts are grouped by session; this puts the rows back in the anchors' order.
    order = np.argsort(np.concatenate(list(rows_of.values())))
    arrays = {name: torch.from_numpy(np.concatenate([part[name] for part in parts])[order]) for name in parts[0]}
    arrays["features"] = arrays["features"].view(torch.bfloat16)
    arrays = {name: tensor.to(device) for name, tensor in arrays.items()}
    targets = {name: arrays.pop(name) for name in AnchorBatch._fields[1:]}
    return AnchorBatch(inputs=arrays, **targets)


def _read_rows(*, session: SessionAnchors, indices: np.ndarray) -> dict:
    """Copies of the rows of one session's anchors; the memory maps are closed when this returns."""
    meta = json.loads((session.path / META_FILE).read_bytes())
    shapes = array_shapes(meta)

    def mapped(name: str) -> np.ndarray:
        return np.memmap(session.path / name, dtype=ARRAY_DTYPES[name], mode="r", shape=shapes[name])

    batch, block = len(indices), meta["block_size"]
    positions = session.prompt_len + indices
    features, feature_positions, feature_valid = context_rows(
        features=mapped("features.bf16"),
        positions=mapped("positions.i32"),
        anchors=positions,
        window=session.window,
    )

    target_rows = indices[:, None] + 1 + np.arange(block)
    mask = target_rows < session.response_len
    taken = target_rows[mask]

    def block_rows(name: str, dtype) -> np.ndarray:
        source = mapped(name)
        rows = np.zeros((batch, block, *source.shape[1:]), dtype=dtype)
        rows[mask] = source[taken]
        return rows

    has_sts = session.sts_temperatures is not None
    sts_temperatures = session.sts_temperatures if has_sts else (1.0,) * block
    return {
        "features": features,
        "feature_positions": feature_positions,
        "feature_valid": feature_valid,
        "anchor_tokens": mapped("generated_tokens.i32")[indices].astype(np.int64),
        "anchor_positions": positions,
        "proposed_tokens": block_rows("generated_tokens.i32", np.int64),
        "sts_temperatures": np.tile(np.array(sts_temperatures, dtype=np.float32), (batch, 1)),
        "target_ids": block_rows("target_topk_ids.i32", np.int64),
        "target_logits": block_rows("target_topk_logits.f32", np.float32),
        "target_logsumexp": block_rows("target_logsumexp.f32", np.float32),
        "mask": mask,
        "temperatures": np.full(batch, session.temperature, dtype=np.float32),
        "has_sts": np.full(batch, has_sts),
    }


def anchor_permutation(*, count: int, seed: int, epoch: int) -> torch.Tensor:
    digest = hashlib.sha256(f"{seed} {epoch}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
    return torch.randperm(count, generator=generator)


# A permutation of millions of anchors is too slow to draw again for every batch; one batch can touch two epochs.
@lru_cache(maxsize=2)
def _cached_permutation(count: int, seed: int, epoch: int) -> torch.Tensor:
    return anchor_permutation(count=count, seed=seed, epoch=epoch)


def stream_indices(*, count: int, seed: int, position: int, batch_size: int) -> list[int]:
    """The anchor indices at stream positions position to position + batch_size - 1."""
    assert count > 0, count
    indices = []
    while len(indices) < batch_size:
        epoch, offset = divmod(position + len(indices), count)
        take = batch_size - len(indices)
        indices += _cached_permutation(count, seed, epoch)[offset : offset + take].tolist()
    return indices
