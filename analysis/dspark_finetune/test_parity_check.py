import json
import math
import shutil

import numpy as np
import pytest
import torch
from capture_reader import load_session
from dense_cache import MANIFEST_FILE, build_cache, open_cache, tensor_sha256
from expert_provider import CachedExperts
from fake_draft import fake_decode, write_draft_and_target
from fake_sessions import Verify, write_session
from offline_drafter import OfflineDrafter
from parity_check import (
    argmax_matches,
    confidence_difference,
    evaluate_bars,
    full_distance,
    main,
    summarize,
    topk_distance,
)
from safetensors.torch import load_file, save_file
from verify_inputs import batch_inputs


def _logits(*rows):
    return torch.log(torch.tensor([list(rows)], dtype=torch.float64))


def _results(comparisons):
    return {bar["name"]: bar["result"] for bar in evaluate_bars(comparisons)}


def test_topk_distance_counts_the_rest_of_the_vocabulary():
    step_logits = _logits([0.5, 0.3, 0.1, 0.1], [0.5, 0.3, 0.1, 0.1])
    topk_ids = torch.tensor([[[1, 0], [0, 1]]], dtype=torch.int32)
    topk_probs = torch.tensor([[[0.6, 0.2], [0.5, 0.2]]], dtype=torch.float64)

    distance = topk_distance(
        step_logits=step_logits, topk_ids=topk_ids, topk_probs=topk_probs
    )

    # Without the rest bucket the second position would read 0.05.
    assert distance.tolist()[0] == pytest.approx([0.3, 0.1])


def test_full_distance_compares_both_softmaxes():
    step_logits = _logits([0.5, 0.3, 0.1, 0.1])
    served_logits = torch.full((1, 1, 4), 7.0)

    distance = full_distance(step_logits=step_logits, served_logits=served_logits)

    assert distance.item() == pytest.approx(0.3)


def test_argmax_and_confidence_values():
    step_logits = _logits([0.5, 0.3, 0.2], [0.2, 0.3, 0.5])
    topk_ids = torch.tensor([[[0, 1], [1, 2]]], dtype=torch.int32)

    assert argmax_matches(step_logits=step_logits, topk_ids=topk_ids).tolist() == [
        [True, False]
    ]
    assert confidence_difference(
        confidence=torch.tensor([[0.25, 0.75]]), served=torch.tensor([[0.5, 0.5]])
    ).tolist() == [[0.25, 0.25]]


def test_summary_interpolates_the_percentile_and_splits_positions():
    summary = summarize(torch.tensor([[0.0, 1.0], [2.0, 3.0]]))

    assert summary["count"] == 4
    assert summary["mean"] == pytest.approx(1.5)
    assert summary["p99"] == pytest.approx(2.97)
    assert [p["mean"] for p in summary["per_position"]] == pytest.approx([1.0, 2.0])
    assert [p["p99"] for p in summary["per_position"]] == pytest.approx([1.98, 2.98])


@pytest.mark.parametrize(
    "comparison, name, limit",
    [
        ("topk_distance", "topk_distance_mean", 0.02),
        ("topk_distance", "topk_distance_p99", 0.10),
        ("full_distance", "full_distance_mean", 0.02),
        ("full_distance", "full_distance_p99", 0.10),
        ("confidence_difference", "confidence_difference_mean", 0.02),
        ("confidence_difference", "confidence_difference_p99", 0.10),
    ],
)
def test_a_ceiling_passes_at_its_limit_and_fails_just_past_it(comparison, name, limit):
    at_limit = torch.full((2, 2), limit, dtype=torch.float64)
    past = torch.full((2, 2), math.nextafter(limit, 1.0), dtype=torch.float64)

    assert _results({comparison: at_limit})[name] == "passed"
    assert _results({comparison: past})[name] == "failed"


def test_the_argmax_rate_is_a_floor():
    matches = torch.ones((500, 2), dtype=torch.bool)
    matches[:20, 0] = False
    assert _results({"argmax_matches": matches})["argmax_match_rate"] == "passed"

    matches[20, 0] = False
    assert _results({"argmax_matches": matches})["argmax_match_rate"] == "failed"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_one_non_finite_value_fails_its_bars(bad):
    # One value in 1000 lies above the 99th percentile, which alone would stay finite.
    values = torch.zeros((500, 2), dtype=torch.float64)
    values[0, 0] = bad

    results = _results({"full_distance": values})

    assert results["full_distance_mean"] == "failed"
    assert results["full_distance_p99"] == "failed"


@pytest.mark.parametrize("comparisons", [{}, {"topk_distance": torch.empty((0, 6))}])
def test_no_data_is_not_evaluated(comparisons):
    bars = evaluate_bars(comparisons)

    assert {bar["result"] for bar in bars} == {"not evaluated"}
    assert {(bar["value"], bar["count"]) for bar in bars} == {(None, 0)}


# With one absent row: the first context is not stored, the second verify has no probabilities.
VERIFIES = [Verify(1), Verify(0, draft_probs_present=False), Verify(2), Verify(0), Verify(3)]
PROBED = 3


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("parity_cache")
    draft_dir, target_dir = write_draft_and_target(root)
    return build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode)


def _record(root, *, cache_dir, session_id="s0", schema_version=2, verifies=VERIFIES, **overrides):
    """Write root/capture/sessions/<session_id> as if the offline drafter itself had served it."""
    cache = open_cache(cache_dir)
    model = cache.model
    block, prompt_len = model.block_size, 20
    accepted = [verify.num_correct_drafts for verify in verifies]
    generated = np.arange(1 + sum(n + 1 for n in accepted)) % model.vocab_size
    generator = torch.Generator().manual_seed(len(session_id))

    proposed = torch.randint(model.vocab_size, (len(verifies), block), generator=generator).numpy()
    done = 1
    for row, count in enumerate(accepted):
        proposed[row, :count] = generated[done : done + count]
        done += count + 1
    num_rows = model.window - 1 + done - 1
    values = model.num_target_layers * model.hidden_size
    features = torch.randn(num_rows, values, generator=generator).bfloat16()

    meta = dict(
        block_size=block,
        values_per_layer=model.hidden_size,
        window_rows_absent=1,
        generated_tokens=generated,
        draft_config_sha256=cache.manifest["draft_config_sha256"],
        target_config_sha256=cache.manifest["target_config_sha256"],
    )
    meta.update(overrides)
    arrays = {
        "features.bf16": features.view(torch.int16).numpy().view(np.uint16),
        "verify_proposed_tokens.i32": proposed,
    }
    temperatures = None
    if schema_version == 2:
        temperatures = torch.linspace(0.7, 1.9, block).tolist()

    def write(capture_dir, **kwargs):
        return write_session(
            capture_dir,
            session_id=session_id,
            prompt_len=prompt_len,
            window=model.window,
            verifies=verifies,
            response_len=done,
            schema_version=schema_version,
            sts_temperatures=temperatures,
            **meta,
            **kwargs,
        )

    session = load_session(write(root / f"inputs-{session_id}", arrays=arrays))
    drafter = OfflineDrafter(
        cache=cache,
        experts=CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=1 << 30),
        device=torch.device("cpu"),
    )
    every = list(range(len(verifies)))
    with torch.no_grad():
        output = drafter(**batch_inputs(session=session, verifies=every, device="cpu"))
    top = torch.softmax(output.step_logits.double(), dim=-1).topk(2)
    present = np.array([verify.draft_probs_present for verify in verifies])
    arrays["draft_topk_ids.i32"] = np.where(present[:, None, None], top.indices.numpy(), -1)
    arrays["draft_topk_probs.f32"] = np.where(present[:, None, None], top.values.numpy(), 0)

    probes = {}
    probed = np.flatnonzero(present)[:PROBED]
    if schema_version == 2 and probed.size:
        probes = dict(
            probe_step_logits=output.step_logits.numpy()[probed],
            probe_confidence=output.confidence.numpy()[probed],
        )
    write(root / "capture", arrays=arrays, **probes)
    return root / "capture"


def _run(*, capture, cache_dir, out, extra=()):
    return main(["--capture-dir", str(capture), "--cache", str(cache_dir), "--out", str(out), *extra])


def _bars(report):
    return {bar["name"]: bar for bar in report["bars"]}


def test_the_drafters_own_sessions_pass_at_zero_distance(tmp_path, cache_dir):
    for session_id in ("s0", "s01"):
        capture = _record(tmp_path, cache_dir=cache_dir, session_id=session_id)

    assert _run(capture=capture, cache_dir=cache_dir, out=tmp_path / "report.json") == 0

    report = json.loads((tmp_path / "report.json").read_text())
    block = open_cache(cache_dir).model.block_size
    for name, bar in _bars(report).items():
        assert bar["result"] == "passed", name
        if name != "argmax_match_rate":
            assert bar["value"] < 1e-5, name
    assert report["skipped"] == {"no drafter probabilities": 2, "context not fully stored": 2}
    assert report["verifies_compared"] == {"topk": 6, "probe": 4}
    assert report["positions_compared"] == {"topk": 6 * block, "probe": 4 * block}
    assert len(report["comparisons"]["topk_distance"]["per_position"]) == block
    assert report["capture"]["session_ids"] == ["s0", "s01"]
    assert report["cache"]["manifest_sha256"] == open_cache(cache_dir).manifest_sha256


def test_a_perturbed_weight_fails_with_the_report_written(tmp_path, cache_dir, capsys):
    capture = _record(tmp_path, cache_dir=cache_dir)
    perturbed = shutil.copytree(cache_dir, tmp_path / "perturbed")
    name = "markov_head.markov_w2.weight"
    manifest = json.loads((perturbed / MANIFEST_FILE).read_text())
    file = manifest["tensors"][name]["file"]
    # Cloned: the loaded tensors are views of the file that is about to be rewritten.
    tensors = {key: value.clone() for key, value in load_file(perturbed / file).items()}
    noise = torch.randn(tensors[name].shape, generator=torch.Generator().manual_seed(1))
    tensors[name] = (tensors[name].float() + 10 * noise).to(tensors[name].dtype)
    save_file(tensors, perturbed / file)
    manifest["tensors"][name]["sha256"] = tensor_sha256(tensors[name])
    manifest["files"][file] = (perturbed / file).stat().st_size
    (perturbed / MANIFEST_FILE).write_text(json.dumps(manifest))

    assert _run(capture=capture, cache_dir=perturbed, out=tmp_path / "report.json") == 1

    bars = _bars(json.loads((tmp_path / "report.json").read_text()))
    assert bars["full_distance_mean"]["result"] == "failed"
    assert "full_distance_mean" in capsys.readouterr().err


def test_a_version_1_capture_passes_with_the_probe_bars_not_evaluated(tmp_path, cache_dir):
    capture = _record(tmp_path, cache_dir=cache_dir, schema_version=1)

    assert _run(capture=capture, cache_dir=cache_dir, out=tmp_path / "report.json") == 0

    report = json.loads((tmp_path / "report.json").read_text())
    results = {name: bar["result"] for name, bar in _bars(report).items()}
    for name in ("full_distance_mean", "full_distance_p99", "confidence_difference_mean", "confidence_difference_p99"):
        assert results[name] == "not evaluated", name
    assert results["topk_distance_mean"] == "passed"
    assert report["comparisons"]["full_distance"] == {"status": "not run"}


def _another_draft(*, root, cache_dir):
    return _record(root, cache_dir=cache_dir, draft_config_sha256="1" * 64)


def _unreadable(*, root, cache_dir):
    capture = _record(root, cache_dir=cache_dir)
    (capture / "sessions" / "s0" / "positions.i32").write_bytes(b"")
    return capture


def _no_sessions(*, root, cache_dir):
    return root / "capture"


def _no_usable_verify(*, root, cache_dir):
    return _record(root, cache_dir=cache_dir, verifies=[Verify(0, draft_probs_present=False)] * 2)


@pytest.mark.parametrize(
    "make_capture, reason",
    [
        (_another_draft, "draft_config_sha256"),
        (_unreadable, "positions.i32"),
        (_no_sessions, "nothing to compare"),
        (_no_usable_verify, "nothing to compare"),
    ],
)
def test_refused_inputs_exit_2_with_the_reason(tmp_path, cache_dir, capsys, make_capture, reason):
    capture = make_capture(root=tmp_path, cache_dir=cache_dir)

    assert _run(capture=capture, cache_dir=cache_dir, out=tmp_path / "report.json") == 2

    assert reason in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()


def test_two_capped_runs_give_the_same_report(tmp_path, cache_dir):
    capture = _record(tmp_path, cache_dir=cache_dir)
    cap = ("--max-verifies-per-session", "2")

    for out in ("first.json", "second.json"):
        assert _run(capture=capture, cache_dir=cache_dir, out=tmp_path / out, extra=cap) == 0

    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
    report = json.loads((tmp_path / "first.json").read_text())
    # The cap thins the top-K comparison only.
    assert report["verifies_compared"] == {"topk": 2, "probe": 2}

