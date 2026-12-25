"""Replaying a token-id corpus against a served arm: which prompts, in what order, and the accept length."""

import json
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import corpus_replay  # noqa: E402

ASSISTANT = corpus_replay.ASSISTANT_TOKEN


def _corpus(tmp_path: Path) -> Path:
    histories = {
        "h-code": ("A", "code", [0, 7, ASSISTANT, 8, 9, ASSISTANT, 5]),
        "h-tools": ("dev", "tools", [0, ASSISTANT, 4]),
        "h-long": ("B", "long", [0, 1, 2, 3, 4, 5, ASSISTANT, 6, ASSISTANT]),
    }
    with open(tmp_path / "manifest.jsonl", "w") as manifest:
        for history_id, (split, domain, ids) in histories.items():
            manifest.write(json.dumps({"id": history_id, "split": split, "domain": domain}) + "\n")
            (tmp_path / f"{history_id}.json").write_text(json.dumps(ids))
    return tmp_path


def _requests(tmp_path, **overrides):
    options = {"splits": ("A", "B"), "prompt_cap": 100, "max_turns": None}
    return corpus_replay.corpus_requests(corpus_dir=_corpus(tmp_path), **{**options, **overrides})


def test_a_history_gives_one_prompt_per_assistant_turn_ending_on_the_marker(tmp_path):
    prompts = [request.input_ids for request in _requests(tmp_path, splits=("A",))]

    assert prompts == [(0, 7, ASSISTANT), (0, 7, ASSISTANT, 8, 9, ASSISTANT)]


def test_requests_come_from_the_chosen_splits_only_and_name_their_history_and_turn(tmp_path):
    named = [(r.history_id, r.split, r.domain, r.turn) for r in _requests(tmp_path)]

    assert named == [
        ("h-code", "A", "code", 0),
        ("h-code", "A", "code", 1),
        ("h-long", "B", "long", 0),
        ("h-long", "B", "long", 1),
    ]


def test_a_prompt_longer_than_the_cap_is_left_out(tmp_path):
    turns = [(r.history_id, len(r.input_ids)) for r in _requests(tmp_path, prompt_cap=7)]

    assert turns == [("h-code", 3), ("h-code", 6), ("h-long", 7)]


def test_max_turns_keeps_a_historys_first_turns(tmp_path):
    turns = [(r.history_id, r.turn) for r in _requests(tmp_path, max_turns=1)]

    assert turns == [("h-code", 0), ("h-long", 0)]


def test_the_request_sends_the_token_ids_and_the_sampling_settings(tmp_path):
    request = _requests(tmp_path)[0]

    body = corpus_replay.request_body(request=request, temperature=0.6, top_p=0.95, max_new_tokens=128)

    assert body == {
        "input_ids": [0, 7, ASSISTANT],
        "sampling_params": {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 128},
    }


def _meta(*, completion_tokens, verifies, correct=0):
    return {"completion_tokens": completion_tokens, "spec_verify_ct": verifies, "spec_num_correct_drafts": correct}


def test_replay_writes_one_record_per_request_with_its_verify_counts(tmp_path):
    requests = _requests(tmp_path)
    out = tmp_path / "records.jsonl"

    corpus_replay.replay(requests=requests, send=lambda request: _meta(completion_tokens=11, verifies=4), out=out)

    records = corpus_replay.read_records(out)
    assert [(r.history_id, r.turn, r.committed_tokens, r.logical_verifies) for r in records] == [
        ("h-code", 0, 10, 4),
        ("h-code", 1, 10, 4),
        ("h-long", 0, 10, 4),
        ("h-long", 1, 10, 4),
    ]


def test_replay_skips_the_requests_an_earlier_run_already_recorded(tmp_path):
    requests = _requests(tmp_path)
    out = tmp_path / "records.jsonl"
    corpus_replay.replay(requests=requests[:3], send=lambda request: _meta(completion_tokens=11, verifies=4), out=out)
    sent = []

    def send(request):
        sent.append((request.history_id, request.turn))
        return _meta(completion_tokens=5, verifies=2)

    corpus_replay.replay(requests=requests, send=send, out=out)

    assert sent == [("h-long", 1)]
    assert len(corpus_replay.read_records(out)) == 4


def test_a_request_that_ends_on_its_first_token_counts_no_verify(tmp_path):
    out = tmp_path / "records.jsonl"

    corpus_replay.replay(requests=_requests(tmp_path)[:1], send=lambda request: {"completion_tokens": 1}, out=out)

    record = corpus_replay.read_records(out)[0]
    assert (record.committed_tokens, record.logical_verifies) == (0, 0)


def test_a_response_with_tokens_but_no_verify_count_is_refused(tmp_path):
    with pytest.raises(ValueError, match="h-code turn 0.*spec_verify_ct"):
        corpus_replay.replay(
            requests=_requests(tmp_path)[:1],
            send=lambda request: {"completion_tokens": 9},
            out=tmp_path / "records.jsonl",
        )


def test_replay_records_the_draft_input_rows_each_request_added(tmp_path):
    out = tmp_path / "records.jsonl"
    counts = iter([0, 12, 12, 30])

    corpus_replay.replay(
        requests=_requests(tmp_path)[:2],
        send=lambda request: _meta(completion_tokens=11, verifies=4),
        out=out,
        recorded_rows=lambda: next(counts),
    )

    assert [(r.first_row, r.end_row) for r in corpus_replay.read_records(out)] == [(0, 12), (12, 30)]


def test_the_summary_pools_committed_tokens_over_verifies_and_splits_by_domain(tmp_path):
    out = tmp_path / "records.jsonl"
    metas = iter([_meta(completion_tokens=11, verifies=4), _meta(completion_tokens=21, verifies=5)] * 2)
    corpus_replay.replay(requests=_requests(tmp_path), send=lambda request: next(metas), out=out)

    summary = corpus_replay.summary(corpus_replay.read_records(out))

    assert summary["all"] == {"requests": 4, "committed_tokens": 60, "logical_verifies": 18, "accept_length": 60 / 18}
    assert summary["code"]["accept_length"] == 30 / 9
    assert sorted(summary) == ["all", "code", "long"]


def test_recorded_rows_reads_the_row_count_from_layer_zeros_file(tmp_path):
    (tmp_path / "inputs.json").write_text(json.dumps({"hidden": 4, "top_k": 3}))
    (tmp_path / "layer-0.ids.i16").write_bytes(bytes(2 * 3 * 5))

    assert corpus_replay.recorded_rows(str(tmp_path)) == 5
    assert corpus_replay.recorded_rows(str(tmp_path / "absent")) == 0
