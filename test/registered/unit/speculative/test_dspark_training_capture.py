"""The training capture's recorder: the worker's per-step calls become sessions the reader accepts."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.managers.schedule_batch import FINISH_LENGTH
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dspark_components import dspark_training_capture as capture
from sglang.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "analysis/dspark_finetune"))

import capture_reader  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

WINDOW = 4
BLOCK = 2
COLUMNS = BLOCK + 1
VALUES_PER_LAYER = 2
ROW = 3 * VALUES_PER_LAYER
VOCAB = 16
TARGET_K = 3
DRAFT_K = 2


class _CountingPool(capture.StagingPool):
    def __init__(self):
        super().__init__()
        self.num_staged = 0
        self.staged_names = set()

    def stage(self, tensors):
        self.num_staged += 1
        self.staged_names.update(tensors)
        return super().stage(tensors)


class _Harness:
    def __init__(self, capture_dir, *, sts_temperatures=None, probe_verifies=0):
        self.capture_dir = capture_dir
        self.writer = capture.SessionWriter(capture_dir=str(capture_dir), queue_size=64)
        self.staging = _CountingPool()
        self.recorder = capture.TrainingCaptureRecorder(
            config=capture.CaptureConfig(
                window=WINDOW,
                block_size=BLOCK,
                target_top_k=TARGET_K,
                draft_top_k=DRAFT_K,
                probe_verifies=probe_verifies,
                sts_temperatures=sts_temperatures,
                target_layer_ids=(37, 38, 39),
                values_per_layer=VALUES_PER_LAYER,
                target_path="/models/target",
                target_config_sha256="a" * 64,
                draft_path="/models/draft",
                draft_config_sha256="b" * 64,
                server_commit="unknown",
            ),
            writer=self.writer,
            staging=self.staging,
        )
        self.random = torch.Generator().manual_seed(0)

    def sessions(self):
        self.writer.close()
        return {
            s.meta["session_id"]: s
            for s in capture_reader.iter_sessions(self.capture_dir)
        }


class _Request:
    """One request's Req stand-in and what its session must hold."""

    def __init__(self, harness, *, rid, prompt_len, salt=0):
        self.harness = harness
        self.salt = salt
        self.req = SimpleNamespace(
            rid=rid,
            origin_input_ids=[salt + 100 + i for i in range(prompt_len)],
            output_ids=[],
            finished_reason=None,
            finished_len=None,
            retracted_stain=False,
            sampling_params=SamplingParams(temperature=0.5, stop_token_ids=[1]),
        )
        self.prompt_len = prompt_len
        self.sampling_info = None
        self.has_grammar = False
        self.generated = []
        self.features = {}
        self.target_rows = []
        self.draft_rows = []
        # The proposal's own values of each verify whose probabilities were taken.
        self.proposals = []

    def rows(self, start, end, salt=0):
        values = [
            [self.salt + salt + position * 10 + i for i in range(ROW)]
            for position in range(start, end)
        ]
        bits = torch.tensor(values, dtype=torch.int16).reshape(-1, ROW)
        return bits.view(torch.bfloat16)

    def logits(self, rows):
        return torch.randn(rows, VOCAB, generator=self.harness.random)

    def prefill(self, start, end):
        recorder = self.harness.recorder
        recorder.begin_prefill(
            reqs=[self.req],
            sampling_info=self.sampling_info,
            has_grammar=self.has_grammar,
            prefix_lens=[start],
            extend_lens=[end - start],
        )
        logits = self.logits(1)
        first_token = self.salt + 7

        def sample(logits_output, forward_batch):
            logits_output.next_token_logits.zero_()
            return torch.tensor([first_token])

        if end == self.prompt_len:
            self.target_rows.append(logits[0].clone())
            self.generated.append(first_token)
            self.req.output_ids.append(first_token)
        recorder.wrap_target_sample(sample)(
            SimpleNamespace(next_token_logits=logits), None
        )
        recorder.take_prefill_rows(
            hidden_states=self.rows(start, end),
            positions=torch.arange(start, end),
            target_hidden_is_projected=False,
        )
        for position, row in zip(range(start, end), self.rows(start, end)):
            if position >= self.prompt_len - WINDOW:
                self.features[position] = (row, self.req.origin_input_ids[position])

    def verify(self, *, accepted, width=None, draft=True):
        recorder = self.harness.recorder
        anchor = self.prompt_len + len(self.generated) - 1
        step = self.salt + 20 + 3 * len(self.generated)
        proposed = [step, step + 1]
        bonus = step + 2
        verify_ids = [self.generated[-1]] + proposed
        committed = proposed[:accepted] + [bonus]
        num_committed = len(committed)
        hidden = self.rows(anchor, anchor + COLUMNS)
        # Rows past the commit differ, so a stored one cannot match.
        hidden[num_committed:] = self.rows(anchor + num_committed, anchor + COLUMNS, salt=5)
        target_logits = self.logits(COLUMNS)
        if draft:
            corrected = self.logits(BLOCK)
            confidence = torch.rand(1, BLOCK, generator=self.harness.random)
            self.proposals.append((corrected.clone(), confidence[0].clone()))
            self.draft_rows.append(torch.softmax(corrected, dim=-1))
            recorder.take_draft_probs(
                reqs=[self.req],
                sampling_info=self.sampling_info,
                has_grammar=self.has_grammar,
                corrected_logits=corrected[None],
                confidence=confidence,
            )
            # Both can be views of the sampler's static buffers, which the next step overwrites.
            corrected.fill_(-1.0)
            confidence.fill_(-1.0)
        else:
            self.draft_rows.append(None)
        recorder.take_target_logits(
            reqs=[self.req],
            sampling_info=self.sampling_info,
            has_grammar=self.has_grammar,
            next_token_logits=target_logits,
        )
        recorder.take_verify(
            reqs=[self.req],
            hidden_states=hidden,
            verify_ids=torch.tensor([verify_ids]),
            prefix_lens=torch.tensor([anchor]),
            verify_lens=None if width is None else torch.tensor([width]),
            commit_lens=torch.tensor([num_committed]),
            out_tokens=torch.tensor([committed + [0] * (COLUMNS - num_committed)]),
            bonus_tokens=torch.tensor([bonus]),
        )
        for i in range(num_committed):
            self.features[anchor + i] = (hidden[i].clone(), verify_ids[i])
        self.target_rows.extend(target_logits[:num_committed])
        self.generated.extend(committed)
        return SimpleNamespace(
            anchor=anchor,
            width=COLUMNS if width is None else width,
            accepted=accepted,
            proposed=proposed,
            bonus=bonus,
        )

    def settle(self, accepted):
        self.harness.recorder.settle_verify(num_correct_drafts_per_req=[accepted])

    def finish(self, *, finished_len=None):
        self.req.finished_reason = FINISH_LENGTH(length=len(self.generated))
        self.req.output_ids = list(self.generated)
        self.req.finished_len = finished_len
        self.harness.recorder.finish_request(rid=self.req.rid)

    def check(self, session):
        positions = sorted(self.features)
        assert session.positions.tolist() == positions
        assert session.tokens.tolist() == [self.features[p][1] for p in positions]
        bits = torch.stack([self.features[p][0] for p in positions])
        np.testing.assert_array_equal(
            session.features, bits.view(torch.uint16).numpy()
        )
        assert session.generated_tokens.tolist() == self.generated
        target = torch.stack(self.target_rows)
        top, ids = torch.topk(target, TARGET_K, dim=-1)
        np.testing.assert_array_equal(session.target_topk_logits, top.numpy())
        np.testing.assert_array_equal(session.target_topk_ids, ids.numpy())
        np.testing.assert_array_equal(
            session.target_logsumexp, torch.logsumexp(target, dim=-1).numpy()
        )


@pytest.fixture
def harness(tmp_path):
    harness = _Harness(tmp_path)
    yield harness
    harness.writer.close()


def test_full_cut_and_zero_accept_verifies_return_the_committed_bits(harness):
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    verifies = []
    for accepted, width, draft in ((2, None, True), (1, 2, False), (0, None, True)):
        verifies.append(request.verify(accepted=accepted, width=width, draft=draft))
        request.settle(accepted)
    request.finish()

    session = harness.sessions()["a"]
    # The first target row also shows the logits were read before sample() changed them.
    request.check(session)
    assert session.verify_anchor_positions.tolist() == [v.anchor for v in verifies]
    assert session.verify_widths.tolist() == [3, 2, 3]
    assert session.verify_num_correct_drafts.tolist() == [2, 1, 0]
    assert session.verify_bonus_tokens.tolist() == [v.bonus for v in verifies]
    assert session.verify_proposed_tokens.tolist() == [v.proposed for v in verifies]
    assert session.verify_draft_probs_present.tolist() == [1, 0, 1]
    assert session.meta["verifies_without_draft_probs"] == 1
    assert np.all(session.draft_topk_ids[1] == -1)
    assert np.all(session.draft_topk_probs[1] == 0)
    for i in (0, 2):
        probs, ids = torch.topk(request.draft_rows[i], DRAFT_K, dim=-1)
        np.testing.assert_array_equal(session.draft_topk_probs[i], probs.numpy())
        np.testing.assert_array_equal(session.draft_topk_ids[i], ids.numpy())
    assert session.meta["finish_reason"] == {"type": "length", "length": 7}
    assert session.meta["sampling"]["temperature"] == 0.5
    assert session.meta["sampling"]["stop_token_ids"] == [1]
    assert session.meta["response_len"] == 7


@pytest.mark.parametrize(
    "chunks, absent, num_staged",
    [
        ([(0, 10)], 0, 2),
        # (0, 6) ends at the window's edge and queues nothing.
        ([(0, 6), (6, 8), (8, 10)], 0, 3),
        ([(8, 10)], 2, 2),
    ],
    ids=["one_chunk", "several_chunks", "prefix_cached"],
)
def test_prefill_keeps_the_window_rows(harness, chunks, absent, num_staged):
    request = _Request(harness, rid="a", prompt_len=10)
    for start, end in chunks:
        request.prefill(start, end)
    assert harness.staging.num_staged == num_staged
    # A finish at the first token publishes with no verifies.
    request.finish()

    session = harness.sessions()["a"]
    request.check(session)
    assert session.meta["window_rows_absent"] == absent
    assert session.meta["num_verifies"] == 0


def test_interleaved_requests_and_an_overlapped_verify_stay_paired(harness):
    a = _Request(harness, rid="a", prompt_len=3)
    b = _Request(harness, rid="b", prompt_len=5, salt=1000)
    a.prefill(0, 3)
    b.prefill(0, 5)
    a.verify(accepted=1)
    b.verify(accepted=2)
    a.settle(1)
    a.verify(accepted=0)
    # a finishes while its second verify is launched; that verify is still recorded.
    a.finish(finished_len=2)
    b.settle(2)
    a.settle(0)
    b.finish()

    sessions = harness.sessions()
    a.check(sessions["a"])
    b.check(sessions["b"])
    assert sessions["a"].meta["num_verifies"] == 2
    assert sessions["a"].meta["response_len"] == 2


@pytest.mark.parametrize(
    "temperatures",
    [(0.75, 1.25), (1.0, 1.0), None],
    ids=["sts_file", "no_sts_file", "no_head"],
)
def test_an_unprobed_session_records_the_temperatures(tmp_path, temperatures):
    harness = _Harness(tmp_path, sts_temperatures=temperatures)
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    request.verify(accepted=1)
    request.settle(1)
    request.finish()

    # The reader refuses a version 2 session with a probe file it should not have.
    session = harness.sessions()["a"]
    assert session.meta["schema_version"] == 2
    assert session.meta["sts_temperatures"] == (
        None if temperatures is None else list(temperatures)
    )
    assert session.meta["num_probed_verifies"] == 0
    # Two for the prefill and one for the verify.
    assert harness.staging.num_staged == 3
    assert not [name for name in harness.staging.staged_names if "probe" in name]


@pytest.mark.parametrize(
    "temperatures", [(0.75, 1.25), None], ids=["with_head", "no_head"]
)
def test_the_first_flagged_verifies_are_probed_with_the_proposals_values(
    tmp_path, temperatures
):
    harness = _Harness(tmp_path, sts_temperatures=temperatures, probe_verifies=2)
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    # An unflagged verify first uses up no probe.
    request.verify(accepted=1, draft=False)
    request.settle(1)
    # Two launched before either settles, then one past the probe count.
    request.verify(accepted=1)
    request.verify(accepted=0)
    request.settle(1)
    request.verify(accepted=2)
    request.settle(0)
    request.settle(2)
    request.finish()

    session = harness.sessions()["a"]
    logits, confidence = zip(*request.proposals[:2])
    assert session.probed_verifies.tolist() == [1, 2]
    np.testing.assert_array_equal(
        session.probe_step_logits, torch.stack(logits).numpy()
    )
    if temperatures is None:
        assert session.probe_confidence is None
    else:
        np.testing.assert_array_equal(
            session.probe_confidence, torch.stack(confidence).numpy()
        )


def test_a_due_probe_without_the_heads_confidence_raises(tmp_path):
    harness = _Harness(tmp_path, sts_temperatures=(1.0, 1.0), probe_verifies=1)
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    with pytest.raises(RuntimeError, match="no confidence"):
        harness.recorder.take_draft_probs(
            reqs=[request.req],
            sampling_info=None,
            has_grammar=False,
            corrected_logits=torch.zeros(1, BLOCK, VOCAB),
            confidence=None,
        )
    harness.writer.close()


def test_an_accepted_count_that_disagrees_raises(harness):
    request = _Request(harness, rid="a", prompt_len=3)
    request.prefill(0, 3)
    request.verify(accepted=1)
    with pytest.raises(RuntimeError, match="accepted"):
        request.settle(2)


def test_a_step_holding_two_requests_raises(harness):
    reqs = [
        _Request(harness, rid=rid, prompt_len=3).req for rid in ("a", "b")
    ]
    with pytest.raises(RuntimeError, match="one request"):
        harness.recorder.begin_prefill(
            reqs=reqs,
            sampling_info=None,
            has_grammar=False,
            prefix_lens=[0, 0],
            extend_lens=[3, 3],
        )
    with pytest.raises(RuntimeError, match="one request"):
        harness.recorder.take_target_logits(
            reqs=reqs,
            sampling_info=None,
            has_grammar=False,
            next_token_logits=torch.zeros(2 * COLUMNS, VOCAB),
        )


@pytest.mark.parametrize(
    "width, projected, match",
    [(ROW, True, "projected"), (ROW + 2, False, "values")],
    ids=["projected", "row_width"],
)
def test_feature_rows_that_are_not_the_target_features_raise(
    harness, width, projected, match
):
    request = _Request(harness, rid="a", prompt_len=3)
    harness.recorder.begin_prefill(
        reqs=[request.req],
        sampling_info=None,
        has_grammar=False,
        prefix_lens=[0],
        extend_lens=[3],
    )
    with pytest.raises(ValueError, match=match):
        harness.recorder.take_prefill_rows(
            hidden_states=torch.zeros(3, width, dtype=torch.bfloat16),
            positions=torch.arange(3),
            target_hidden_is_projected=projected,
        )
