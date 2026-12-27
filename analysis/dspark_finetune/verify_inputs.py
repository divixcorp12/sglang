"""Decide which verifies of a session parity can compare, and build the drafter's inputs for them."""

from typing import NamedTuple

import numpy as np
import torch

NO_DRAFT_PROBS = "no drafter probabilities"
CONTEXT_NOT_STORED = "context not fully stored"


class InputRefused(ValueError):
    """A session that does not belong to the cache, with the field and both values."""


class UsableVerifies(NamedTuple):
    topk: list
    probed: list
    skipped: dict


def check_session(*, session, cache) -> None:
    meta, model, manifest = session.meta, cache.model, cache.manifest
    fields = [
        ("draft_config_sha256", meta["draft_config_sha256"], manifest["draft_config_sha256"]),
        ("target_config_sha256", meta["target_config_sha256"], manifest["target_config_sha256"]),
        ("block_size", meta["block_size"], model.block_size),
        ("number of target_layer_ids", len(meta["target_layer_ids"]), model.num_target_layers),
        ("values_per_layer", meta["values_per_layer"], model.hidden_size),
    ]
    if session.probe_step_logits is not None:
        fields.append(("probe vocabulary size", session.probe_step_logits.shape[2], model.vocab_size))
    for field, recorded, cached in fields:
        if recorded != cached:
            raise InputRefused(
                f"session {meta['session_id']}: {field} is {recorded} in the session and {cached} in the cache"
            )


def usable_verifies(*, session, max_verifies=None) -> UsableVerifies:
    """The usable verifies; max_verifies thins the top-K ones only, evenly over the session."""
    meta = session.meta
    skipped = {NO_DRAFT_PROBS: 0, CONTEXT_NOT_STORED: 0}
    usable = []
    for verify, anchor in enumerate(session.verify_anchor_positions.tolist()):
        if not session.verify_draft_probs_present[verify]:
            skipped[NO_DRAFT_PROBS] += 1
        elif meta["window_rows_absent"] and anchor - meta["window"] < session.positions[0]:
            skipped[CONTEXT_NOT_STORED] += 1
        else:
            usable.append(verify)

    probes = set(session.probed_verifies.tolist())
    topk = usable
    if max_verifies is not None and len(usable) > max_verifies:
        topk = [usable[i * len(usable) // max_verifies] for i in range(max_verifies)]
    return UsableVerifies(topk=topk, probed=[v for v in usable if v in probes], skipped=skipped)


def has_confidence(session) -> bool:
    return session.meta["schema_version"] == 2 and session.meta["sts_temperatures"] is not None


def context_rows(*, features, positions, anchors, window) -> tuple:
    """Rows [n, window, values], their positions and validity for the stored rows of [anchor - window, anchor - 1]."""
    batch = len(anchors)
    # The rows are BF16 bit patterns, so they stay integers until torch views them.
    rows = np.zeros((batch, window, features.shape[1]), dtype=np.uint16)
    row_positions = np.zeros((batch, window), dtype=np.int64)
    valid = np.zeros((batch, window), dtype=bool)
    for row, anchor in enumerate(anchors.tolist()):
        start, stop = np.searchsorted(positions, [anchor - window, anchor])
        length = stop - start
        rows[row, :length] = features[start:stop]
        row_positions[row, :length] = positions[start:stop]
        valid[row, :length] = True
    return rows, row_positions, valid


def batch_inputs(*, session, verifies, device) -> dict:
    """OfflineDrafter.forward's arguments; short contexts are padded at the end and masked."""
    meta = session.meta
    batch = len(verifies)
    anchors = session.verify_anchor_positions[verifies].astype(np.int64)
    features, positions, valid = context_rows(
        features=session.features, positions=session.positions, anchors=anchors, window=meta["window"]
    )

    # Without recorded temperatures the confidence is not compared; ones keep the forward defined.
    temperatures = meta["sts_temperatures"] if has_confidence(session) else [1.0] * meta["block_size"]
    inputs = {
        "features": torch.from_numpy(features).view(torch.bfloat16),
        "feature_positions": torch.from_numpy(positions),
        "feature_valid": torch.from_numpy(valid),
        "anchor_tokens": torch.from_numpy(session.generated_tokens[anchors - meta["prompt_len"]].astype(np.int64)),
        "anchor_positions": torch.from_numpy(anchors),
        "proposed_tokens": torch.from_numpy(session.verify_proposed_tokens[verifies].astype(np.int64)),
        "sts_temperatures": torch.tensor(temperatures, dtype=torch.float32).repeat(batch, 1),
    }
    return {name: tensor.to(device) for name, tensor in inputs.items()}

