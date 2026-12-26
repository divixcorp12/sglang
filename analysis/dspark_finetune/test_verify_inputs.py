"""Which verifies parity compares, and the drafter inputs built for them."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from capture_reader import load_session
from fake_sessions import Verify, write_session
from verify_inputs import (
    InputRefused,
    batch_inputs,
    check_session,
    has_confidence,
    usable_verifies,
)

NO_PROBS = "no drafter probabilities"
NOT_STORED = "context not fully stored"


def make_session(tmp_path, *, verifies, prompt_len=20, window=8, probed=0, vocab=16, **kwargs):
    if probed:
        kwargs.update(
            schema_version=2,
            probe_step_logits=np.zeros((probed, 5, vocab), dtype=np.float32),
        )
    accepted = sum(verify.num_correct_drafts + 1 for verify in verifies)
    path = write_session(
        tmp_path,
        session_id="s0",
        prompt_len=prompt_len,
        window=window,
        verifies=verifies,
        response_len=1 + accepted,
        **kwargs,
    )
    return load_session(path)


def make_cache(**changes):
    model = dict(block_size=5, num_target_layers=3, hidden_size=4, vocab_size=16)
    digests = dict(draft_config_sha256="0" * 64, target_config_sha256="0" * 64)
    for key, value in changes.items():
        (model if key in model else digests)[key] = value
    return SimpleNamespace(model=SimpleNamespace(**model), manifest=digests)


@pytest.mark.parametrize(
    "key, cache_value, field, session_value",
    [
        ("draft_config_sha256", "1" * 64, "draft_config_sha256", "0" * 64),
        ("target_config_sha256", "2" * 64, "target_config_sha256", "0" * 64),
        ("block_size", 6, "block_size", 5),
        ("num_target_layers", 2, "target_layer_ids", 3),
        ("hidden_size", 8, "values_per_layer", 4),
        ("vocab_size", 32, "probe vocabulary size", 16),
    ],
)
def test_each_mismatch_is_refused_by_name(tmp_path, key, cache_value, field, session_value):
    session = make_session(tmp_path, verifies=[Verify(1)], probed=1, sts_temperatures=None)

    check_session(session=session, cache=make_cache())
    with pytest.raises(InputRefused) as refused:
        check_session(session=session, cache=make_cache(**{key: cache_value}))

    message = str(refused.value)
    for part in ("s0", field, str(session_value), str(cache_value)):
        assert part in message


def test_the_context_may_start_at_the_first_stored_row_but_not_before(tmp_path):
    # Rows start at 15; the anchors are 20, 22 and 23, so the contexts start at 12, 14 and 15.
    session = make_session(
        tmp_path, verifies=[Verify(1), Verify(0), Verify(0)], window_rows_absent=3
    )

    usable = usable_verifies(session=session)

    assert usable.topk == [2]
    assert usable.skipped == {NO_PROBS: 0, NOT_STORED: 2}


def test_a_context_before_the_first_row_is_usable_when_no_rows_are_absent(tmp_path):
    session = make_session(tmp_path, verifies=[Verify(0)], prompt_len=4)

    assert usable_verifies(session=session).topk == [0]


def test_a_skipped_verify_counts_once_under_its_first_reason(tmp_path):
    # Verify 0 fails both rules; verify 1 is probed and only lacks stored rows.
    session = make_session(
        tmp_path,
        verifies=[Verify(0, draft_probs_present=False), Verify(1), Verify(0), Verify(0)],
        window_rows_absent=3,
        probed=2,
        sts_temperatures=None,
    )

    usable = usable_verifies(session=session)

    assert usable.skipped == {NO_PROBS: 1, NOT_STORED: 1}
    assert usable.topk == [2, 3]
    assert usable.probed == [2]


def test_the_cap_is_evenly_spaced_and_keeps_every_probed_verify(tmp_path):
    session = make_session(
        tmp_path, verifies=[Verify(0)] * 10, probed=6, sts_temperatures=None
    )

    first = usable_verifies(session=session, max_verifies=4)

    assert first.topk == [0, 2, 5, 7]
    assert first.probed == [0, 1, 2, 3, 4, 5]
    assert usable_verifies(session=session, max_verifies=4) == first
    assert usable_verifies(session=session, max_verifies=20).topk == list(range(10))


def test_batch_inputs_match_the_session_arrays(tmp_path):
    # Anchors 3 and 9: the first context is short, the second starts after the first row.
    session = make_session(tmp_path, verifies=[Verify(5), Verify(2)], prompt_len=3, window=4)

    inputs = batch_inputs(session=session, verifies=[0, 1], device="cpu")

    bits = torch.from_numpy(np.array(session.features).view(np.int16))
    features = inputs["features"]
    assert features.dtype == torch.bfloat16
    assert features.shape == (2, 4, 12)
    assert inputs["feature_valid"].tolist() == [[True, True, True, False], [True] * 4]
    assert torch.equal(features[0, :3].view(torch.int16), bits[0:3])
    assert torch.equal(features[1].view(torch.int16), bits[5:9])
    assert inputs["feature_positions"][0, :3].tolist() == [0, 1, 2]
    assert inputs["feature_positions"][1].tolist() == [5, 6, 7, 8]
    assert inputs["anchor_positions"].tolist() == [3, 9]
    assert inputs["anchor_tokens"].tolist() == [
        session.generated_tokens[0],
        session.generated_tokens[6],
    ]
    # Verify 1 accepted two drafts, so the last three proposals are past its cut.
    assert inputs["proposed_tokens"].tolist() == session.verify_proposed_tokens.tolist()


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(), None),
        (dict(schema_version=2, sts_temperatures=None), None),
        (dict(schema_version=2, sts_temperatures=[1.0, 1.5, 2.0, 2.5, 3.0]), [1.0, 1.5, 2.0, 2.5, 3.0]),
    ],
)
def test_confidence_is_comparable_only_with_recorded_temperatures(tmp_path, kwargs, expected):
    session = make_session(tmp_path, verifies=[Verify(1), Verify(0)], **kwargs)

    inputs = batch_inputs(session=session, verifies=[0, 1], device="cpu")

    assert has_confidence(session) is (expected is not None)
    assert inputs["sts_temperatures"].dtype == torch.float32
    assert inputs["sts_temperatures"].tolist() == [expected or [1.0] * 5] * 2
