"""The drafter inputs and target rows of a batch of anchors, and the order the fit anchors are drawn in."""

import numpy as np
import pytest
import torch
from capture_reader import load_session
from fake_sessions import Verify, write_session
from training_batches import Anchor, AnchorList, anchor_permutation, build_batch, stream_indices
from training_data import SessionAnchors
from verify_inputs import batch_inputs

PROMPT_LEN = 6
WINDOW = 4
STS = (0.7, 1.0, 1.3, 1.6, 1.9)
# Accepted drafts 3, 0, 2: the verify anchors are generated indices 0, 4 and 5, and G is 9.
VERIFIES = [Verify(3), Verify(0), Verify(2)]
GENERATED = 9
TOP_K = 4


def _session(root, *, session_id="s0", response_len=GENERATED, temperature=0.6, sts=STS, offset=0):
    """A published session and the anchors a training run would list for it."""
    rows = np.arange(GENERATED * TOP_K).reshape(GENERATED, TOP_K) + offset
    path = write_session(
        root,
        session_id=session_id,
        prompt_len=PROMPT_LEN,
        window=WINDOW,
        verifies=VERIFIES,
        response_len=response_len,
        generated_tokens=offset + 1000 + np.arange(GENERATED),
        arrays={
            "target_topk_ids.i32": rows.astype(np.int32),
            "target_topk_logits.f32": (rows / 7).astype(np.float32),
            "target_logsumexp.f32": (offset + np.arange(GENERATED) / 3).astype(np.float32),
        },
    )
    return SessionAnchors(
        path=path,
        session_id=session_id,
        group="py",
        prompt_len=PROMPT_LEN,
        response_len=response_len,
        window=WINDOW,
        temperature=temperature,
        sts_temperatures=sts,
        first_anchor=0,
        num_anchors=response_len - 1,
    )


def _bits(features):
    return features.view(torch.int16)


def test_an_anchor_has_the_window_tokens_and_target_rows_of_its_session(tmp_path):
    session = _session(tmp_path, response_len=7)
    stored = load_session(session.path)

    batch = build_batch(anchors=[Anchor(session, 2)], device="cpu")

    # Position 8: the window is positions 4 to 7, which are rows 2 to 5 of the rows that start at position 2.
    inputs = batch.inputs
    assert inputs["features"].dtype == torch.bfloat16
    assert torch.equal(_bits(inputs["features"][0]), torch.from_numpy(np.array(stored.features[2:6]).view(np.int16)))
    assert inputs["feature_positions"].tolist() == [[4, 5, 6, 7]]
    assert inputs["feature_valid"].tolist() == [[True] * 4]
    assert inputs["anchor_positions"].tolist() == [8]
    assert inputs["anchor_tokens"].tolist() == [1002]
    # The response ends before generated index 7, so the fifth draft position has no target row.
    assert inputs["proposed_tokens"].tolist() == [[1003, 1004, 1005, 1006, 0]]
    assert batch.mask.tolist() == [[True, True, True, True, False]]
    assert batch.target_ids.tolist() == [stored.target_topk_ids[3:7].tolist() + [[0] * TOP_K]]
    assert batch.target_logits[0, :4].tolist() == stored.target_topk_logits[3:7].tolist()
    assert batch.target_logits[0, 4].tolist() == [0.0] * TOP_K
    assert batch.target_logsumexp[0].tolist() == stored.target_logsumexp[3:7].tolist() + [0.0]
    assert batch.target_ids.dtype == inputs["proposed_tokens"].dtype == torch.int64
    assert batch.mask.dtype == batch.has_sts.dtype == torch.bool


def test_a_batch_mixes_sessions_and_keeps_the_order_of_its_anchors(tmp_path):
    first = _session(tmp_path, session_id="s0", temperature=0.6, sts=STS)
    second = _session(tmp_path, session_id="s1", temperature=1.0, sts=None, offset=100)
    anchors = [Anchor(second, 1), Anchor(first, 3), Anchor(second, 4)]

    batch = build_batch(anchors=anchors, device="cpu")

    assert batch.inputs["anchor_tokens"].tolist() == [1101, 1003, 1104]
    assert batch.temperatures.tolist() == pytest.approx([1.0, 0.6, 1.0])
    assert batch.has_sts.tolist() == [False, True, False]
    assert batch.inputs["sts_temperatures"].tolist() == [[1.0] * 5, pytest.approx(list(STS)), [1.0] * 5]
    for row, anchor in enumerate(anchors):
        alone = build_batch(anchors=[anchor], device="cpu")
        for name, tensor in alone.inputs.items():
            if name == "features":
                assert torch.equal(_bits(batch.inputs[name][row]), _bits(tensor[0]))
            else:
                assert torch.equal(batch.inputs[name][row], tensor[0]), name
        for name in ("target_ids", "target_logits", "target_logsumexp", "mask"):
            assert torch.equal(getattr(batch, name)[row], getattr(alone, name)[0]), name


def test_anchors_at_verify_positions_have_the_feature_inputs_of_parity(tmp_path):
    session = _session(tmp_path)
    stored = load_session(session.path)

    batch = build_batch(anchors=[Anchor(session, index) for index in (0, 4, 5)], device="cpu")

    parity = batch_inputs(session=stored, verifies=[0, 1, 2], device="cpu")
    assert torch.equal(_bits(batch.inputs["features"]), _bits(parity["features"]))
    for name in ("feature_positions", "feature_valid", "anchor_tokens", "anchor_positions"):
        assert torch.equal(batch.inputs[name], parity[name]), name


def test_anchor_list_is_in_session_order_and_skips_sessions_without_anchors(tmp_path):
    session = _session(tmp_path)
    sessions = [
        session._replace(first_anchor=1, num_anchors=3),
        session._replace(num_anchors=0),
        session._replace(num_anchors=2),
    ]

    anchors = AnchorList(sessions)

    assert len(anchors) == 5
    assert list(anchors) == [Anchor(sessions[i], g) for i, g in ((0, 1), (0, 2), (0, 3), (2, 0), (2, 1))]
    with pytest.raises(IndexError):
        anchors[5]


def test_each_epoch_of_the_stream_visits_every_anchor_once():
    stream = stream_indices(count=7, seed=3, position=0, batch_size=21)

    epochs = [stream[start : start + 7] for start in (0, 7, 14)]
    assert all(sorted(epoch) == list(range(7)) for epoch in epochs)
    assert epochs == [anchor_permutation(count=7, seed=3, epoch=epoch).tolist() for epoch in range(3)]
    assert epochs[0] != epochs[1]
    assert stream_indices(count=7, seed=4, position=0, batch_size=21) != stream


@pytest.mark.parametrize("position, batch_size", [(0, 3), (5, 4), (13, 1), (6, 17)])
def test_a_batch_depends_only_on_its_stream_position_and_size(position, batch_size):
    stream = stream_indices(count=7, seed=3, position=0, batch_size=28)

    drawn = stream_indices(count=7, seed=3, position=position, batch_size=batch_size)

    assert drawn == stream[position : position + batch_size]
