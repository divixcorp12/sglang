"""The training-capture taps of ``DSparkWorkerV2._forward_decode`` against the confidence cut's timing brackets (CPU).

The worker's own decode step runs unbound on stand-ins with a real ``ConfidenceCut``; its fake events and the recorder's
calls append to one ordered log, so a tap moved inside a timed bracket shows up between the two events.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from sglang.srt.speculative.dspark_components import (
    dspark_training_capture as capture,
)
from sglang.srt.speculative.dspark_components import dspark_worker_v2 as dw
from sglang.srt.speculative.dspark_components.dspark_confidence_cut import (
    CALIBRATION_VERIFIES,
    COPY_ENGINE_ARMED,
    CalibrationGate,
    ConfidenceCut,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GAMMA, VOCAB, HIDDEN = 5, 13, 4
OPEN = CalibrationGate(engine_ready=True, copy_engine=COPY_ENGINE_ARMED, serving_request=True)


class _Events:
    """Fake CUDA events; ``record`` logs the cut method that made it, so only timed brackets reach the log."""

    def __init__(self, log):
        self.log = log
        self.ready = False
        self.phase = None
        self.cut: ConfidenceCut

    def new_event(self):
        events = self

        class Event:
            ms = 1.0

            def record(self):
                # Affine in the forced width, so the freeze fits a positive T(w).
                self.ms = 10.0 + (events.cut._timed_width or 1)
                events.log.append(events.phase)

            def query(self):
                return events.ready

            def elapsed_time(self, end):
                return end.ms

        return Event()

    def cut_with_brackets(self, **kwargs):
        cut = ConfidenceCut(gamma=GAMMA, device="cpu", new_event=self.new_event, **kwargs)
        for name in ("begin_draft", "begin_verify", "end_verify"):
            setattr(cut, name, self._named(name=name, method=getattr(cut, name)))
        self.cut = cut
        return cut

    def _named(self, *, name, method):
        def call():
            self.phase = name
            method()

        return call


class _Recorder:
    def __init__(self, log):
        self.log = log
        self.calls = {}

    def take_draft_probs(self, **kwargs):
        self._take("take_draft_probs", kwargs)

    def take_target_logits(self, **kwargs):
        kwargs["next_token_logits"] = kwargs["next_token_logits"].clone()
        self._take("take_target_logits", kwargs)

    def take_verify(self, **kwargs):
        self._take("take_verify", kwargs)

    def _take(self, name, kwargs):
        self.log.append(name)
        self.calls[name] = kwargs


class _SeqLens:
    def record_stream(self, stream):
        pass

    def __len__(self):
        return 1


class _DraftInput:
    nxt_kv_lens_cpu = None


@pytest.fixture(autouse=True)
def _stub_module(monkeypatch):
    monkeypatch.setattr(dw, "DFlashDraftInputV2", _DraftInput)
    monkeypatch.setattr(dw, "alloc_verify_window", lambda **kwargs: None)
    monkeypatch.setattr(dw, "prepare_mamba_track_for_verify", lambda batch: None)
    monkeypatch.setattr(dw, "make_next_draft_input", lambda **kwargs: None)
    monkeypatch.setattr(dw, "GenerationBatchResult", SimpleNamespace)
    monkeypatch.setattr(dw, "SpeculativeSamplingMaskCapture", SimpleNamespace(from_logits=lambda *a, **k: None))
    monkeypatch.setattr(dw, "GrammarTree", SimpleNamespace(from_linear_chain=lambda ids: None))
    mask = SimpleNamespace(apply=lambda logits: logits.fill_(float("-inf")))
    monkeypatch.setattr(dw, "build_grammar_vocab_mask", lambda **kwargs: mask)


class _Step:
    """One worker stand-in and its decode steps; ``log`` holds the current step's events and recorder calls."""

    def __init__(self, *, cut_kwargs=None, with_cut=True, with_recorder=True, has_grammar=False):
        self.log = []
        self.events = _Events(self.log)
        self.cut = self.events.cut_with_brackets(**(cut_kwargs or {})) if with_cut else None
        self.with_recorder = with_recorder
        self.recorder = _Recorder(self.log)
        self.has_grammar = has_grammar
        self.logits = torch.arange((GAMMA + 1) * VOCAB, dtype=torch.float32).reshape(GAMMA + 1, VOCAB)
        self.hidden = torch.arange((GAMMA + 1) * HIDDEN, dtype=torch.float32).reshape(GAMMA + 1, HIDDEN)
        self.corrected_logits = torch.zeros(1, GAMMA, VOCAB)
        self.accept = SimpleNamespace(
            commit_lens=torch.tensor([3]),
            cap_trim_lens=torch.tensor([0]),
            correct_len=torch.tensor([2]),
            bonus=torch.tensor([7]),
            out_tokens=torch.arange(GAMMA + 1).reshape(1, -1),
            new_seq_lens=torch.tensor([13]),
        )
        self.worker = self._worker()

    def _logged(self, name, result=None):
        self.log.append(name)
        return result

    def _verify(self, **kwargs):
        self.logits_output = SimpleNamespace(
            next_token_logits=self.logits.clone(), hidden_states=self.hidden.clone()
        )
        return self._logged("verify", SimpleNamespace(logits_output=self.logits_output, can_run_cuda_graph=False))

    def _propose(self, **kwargs):
        block = SimpleNamespace(
            draft_tokens=torch.ones(1, GAMMA, dtype=torch.int64),
            greedy_mask=None,
            corrected_logits=self.corrected_logits,
        )
        self.confidence = torch.full((1, GAMMA), 0.99)
        return self._logged(
            "propose",
            SimpleNamespace(
                draft_block_ids=torch.zeros(1, GAMMA + 1, dtype=torch.int64),
                draft_block=block,
                confidence=self.confidence,
                confidence_raw=None,
                confidence_features=None,
                draft_hidden=None,
                raw_hidden=None,
                folded=False,
            ),
        )

    def _worker(self):
        worker = SimpleNamespace(
            device="cpu",
            _draft_is_moe=False,
            _draft_dp_context_enabled=False,
            _simulate_acc_greedy=False,
            _draft_top_prob_log=None,
            _training_capture=self.recorder if self.with_recorder else None,
            _confidence_cut=self.cut,
            _confidence_cut_gate=lambda reqs: OPEN,
            _draft_context=nullcontext,
            _observers=SimpleNamespace(
                begin_step=lambda: None,
                segment=lambda segment: nullcontext(),
                records_head_hidden=False,
                observe_verify_step=lambda **kwargs: None,
            ),
            verify_num_draft_tokens=GAMMA + 1,
            _block_pos_offsets=None,
            model_runner=SimpleNamespace(
                ngram_embedding_manager=SimpleNamespace(update_after_verify=lambda **kwargs: None)
            ),
            target_worker=SimpleNamespace(model_runner=SimpleNamespace(model=None)),
            _proposer=SimpleNamespace(propose=self._propose),
            _gate_verify_lens=lambda **kwargs: None,
            _verify_planner=SimpleNamespace(
                resolve_verify_token_budget=lambda **kwargs: None,
                schedule_layout=lambda **kwargs: None,
                should_run_compact=lambda **kwargs: False,
                mode_value="static",
            ),
            _dp_verify_tier_num_tokens=lambda batch: 0,
            _verify_executor=SimpleNamespace(
                verify_epilogue=None,
                begin_simulated_step=lambda: None,
                run_non_compact=self._verify,
                accept_and_finalize=lambda **kwargs: self._logged("accept", self.accept),
                commit_hidden=lambda **kwargs: self._logged("commit_hidden"),
            ),
            _verify_epilogue=None,
            _verify_dead_rows=SimpleNamespace(set_live_rows=lambda lens: None, clear=lambda: None),
            _commit_target_mamba_states_after_verify=lambda **kwargs: None,
        )
        for name in ("_cut_confidence", "_cut_verify_lens"):
            method = getattr(dw.DSparkWorkerV2, name)
            setattr(worker, name, lambda *args, _method=method, **kwargs: _method(worker, *args, **kwargs))
        return worker

    def run(self):
        self.log.clear()
        batch = SimpleNamespace(
            spec_info=_DraftInput(),
            global_num_tokens=None,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            seq_lens=_SeqLens(),
            seq_lens_cpu=None,
            sampling_info=None,
            has_grammar=self.has_grammar,
            reqs=[SimpleNamespace(rid="0a1b2c")],
            req_pool_indices=None,
            forward_iter=0,
            return_logprob=False,
            spec_verify_tier_num_tokens=0,
        )
        self.result = dw.DSparkWorkerV2._forward_decode(self.worker, batch, on_publish=None)
        return list(self.log)


def _assert_no_recorder_call_in_a_bracket(log):
    # Red if tap 1 moves below begin_verify, or tap 2 or 3 above end_verify (both brackets), or tap 1 between a timed
    # begin_draft and begin_verify without the draft_timing_open test (the draft bracket).
    for start, end in (("begin_draft", "begin_verify"), ("begin_verify", "end_verify")):
        if start in log and end in log:
            inside = log[log.index(start) + 1 : log.index(end)]
            assert not [e for e in inside if e.startswith(("take_", "clone"))], log


def _calibrate(step):
    """The forced verifies with no timing read back yet, then the step that freezes T(w)."""
    cut = step.cut
    assert cut is not None
    logs = [step.run() for _ in range(CALIBRATION_VERIFIES)]
    assert not cut.calibrated
    step.events.ready = True
    logs.append(step.run())
    assert cut.calibrated
    return logs


def test_calibration_takes_no_draft_probabilities_and_keeps_every_recorder_call_outside_the_brackets():
    logs = _calibrate(_Step())
    for log in logs[:-1]:
        assert log.index("begin_draft") < log.index("begin_verify") < log.index("end_verify")
    for log in logs:
        # Red if the query is read after verify_lens: the freezing step (the last) would then take probabilities.
        assert "take_draft_probs" not in log
        assert log.count("take_target_logits") == 1 and log.count("take_verify") == 1
        _assert_no_recorder_call_in_a_bracket(log)


def test_after_t_w_freezes_the_draft_probabilities_are_taken_once_per_verify_before_it_is_timed():
    step = _Step(cut_kwargs={"live_fit_interval": 4})
    _calibrate(step)
    for _ in range(8):
        log = step.run()
        assert "begin_draft" not in log
        assert log.count("take_draft_probs") == 1
        # Red if tap 1 moves below begin_verify, into the live refit's verify bracket.
        assert log.index("propose") < log.index("take_draft_probs") < log.index("begin_verify")
        assert log.index("end_verify") < log.index("take_target_logits") < log.index("accept")
        # Red if tap 3 moves above accept_and_finalize or the commit injection.
        assert log.index("accept") < log.index("commit_hidden") < log.index("take_verify")
        _assert_no_recorder_call_in_a_bracket(log)


def test_without_a_cut_the_draft_probabilities_are_taken_on_every_verify():
    step = _Step(with_cut=False)
    for _ in range(3):
        assert step.run() == [
            "propose",
            "take_draft_probs",
            "verify",
            "take_target_logits",
            "accept",
            "commit_hidden",
            "take_verify",
        ]
    assert step.recorder.calls["take_draft_probs"]["corrected_logits"] is step.corrected_logits


class _ProbingRecorder(_Recorder):
    """The logging recorder, with the real one behind the draft-probabilities tap."""

    def __init__(self, log, *, real):
        super().__init__(log)
        self.real = real

    def take_draft_probs(self, **kwargs):
        super().take_draft_probs(**kwargs)
        self.real.take_draft_probs(**kwargs)


class _LoggedClones(TorchFunctionMode):
    """Logs each explicit copy of the latest proposal's logits or confidence."""

    def __init__(self, step):
        super().__init__()
        self.step = step

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if kwargs.get("copy"):
            if args[0] is self.step.corrected_logits:
                self.step.log.append("clone_logits")
            elif args[0] is self.step.confidence:
                self.step.log.append("clone_confidence")
        return func(*args, **kwargs)


def test_the_probe_clones_outside_both_brackets_and_calibration_uses_none_up(tmp_path):
    step = _Step(cut_kwargs={"live_fit_interval": 4})
    writer = capture.SessionWriter(capture_dir=str(tmp_path), queue_size=8)
    real = capture.TrainingCaptureRecorder(
        config=capture.CaptureConfig(
            window=4,
            block_size=GAMMA,
            target_top_k=3,
            draft_top_k=2,
            probe_verifies=2,
            sts_temperatures=(1.0,) * GAMMA,
            target_layer_ids=(37,),
            values_per_layer=HIDDEN,
            target_path="/models/target",
            target_config_sha256="a" * 64,
            draft_path="/models/draft",
            draft_config_sha256="b" * 64,
            server_commit="unknown",
        ),
        writer=writer,
        staging=capture.StagingPool(),
    )
    req = SimpleNamespace(
        rid="0a1b2c",
        origin_input_ids=[1, 2, 3],
        finished_reason=None,
        retracted_stain=False,
    )
    real.begin_prefill(
        reqs=[req],
        sampling_info=None,
        has_grammar=False,
        prefix_lens=[0],
        extend_lens=[3],
    )
    step.recorder = _ProbingRecorder(step.log, real=real)
    step.worker._training_capture = step.recorder

    with _LoggedClones(step):
        calibration = _calibrate(step)
        probed = [step.run() for _ in range(2)]
        assert step.recorder.calls["take_draft_probs"]["confidence"] is step.confidence
        later = step.run()
    writer.close()

    for log in calibration + [later]:
        assert not [entry for entry in log if entry.startswith("clone")], log
    for log in probed:
        assert log.count("clone_logits") == 1 and log.count("clone_confidence") == 1
        assert log.index("clone_confidence") < log.index("begin_verify")
        _assert_no_recorder_call_in_a_bracket(log)


def test_without_a_recorder_the_step_runs_and_records_nothing():
    step = _Step(with_recorder=False)
    log = step.run()
    assert "accept" in log and not [entry for entry in log if entry.startswith("take_")]


def test_the_target_logits_are_taken_before_the_grammar_mask_and_the_features_before_they_are_cleared():
    step = _Step(has_grammar=True)
    _calibrate(step)
    step.run()
    target = step.recorder.calls["take_target_logits"]
    # Red if tap 2 moves below the grammar mask.
    assert torch.equal(target["next_token_logits"], step.logits)
    assert torch.isinf(step.logits_output.next_token_logits).all()
    verify = step.recorder.calls["take_verify"]
    # Red if tap 3 moves below ``logits_output.hidden_states = None``.
    assert torch.equal(verify["hidden_states"], step.hidden)
    assert step.logits_output.hidden_states is None
    assert verify["verify_lens"].tolist() == [GAMMA + 1]
    assert verify["verify_ids"].shape == (1, GAMMA + 1) and len(verify["prefix_lens"]) == 1
    assert verify["commit_lens"] is step.accept.commit_lens
    assert verify["out_tokens"] is step.accept.out_tokens
    assert verify["bonus_tokens"] is step.accept.bonus


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
