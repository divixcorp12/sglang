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
    MIN_TEMPERATURE,
    argmax_matches,
    confidence_difference,
    evaluate_bars,
    expected_acceptance,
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
        ("topk_distance", "topk_distance_p99", 0.20),
        ("full_distance", "full_distance_mean", 0.02),
        ("full_distance", "full_distance_p99", 0.20),
        ("confidence_difference", "confidence_difference_mean", 0.02),
        ("confidence_difference", "confidence_difference_p99", 0.10),
        ("acceptance_difference", "expected_acceptance_difference", 0.005),
    ],
)
def test_a_ceiling_passes_at_its_limit_and_fails_just_past_it(comparison, name, limit):
    at_limit = torch.full((2, 2), limit, dtype=torch.float64)
    past = torch.full((2, 2), math.nextafter(limit, 1.0), dtype=torch.float64)

    assert _results({comparison: at_limit})[name] == "passed"
    assert _results({comparison: past})[name] == "failed"


def test_the_acceptance_bar_is_on_the_mean_difference_in_either_direction():
    name = "expected_acceptance_difference"

    def result(values):
        return _results({"acceptance_difference": torch.tensor(values, dtype=torch.float64)})[name]

    assert result([-0.005] * 4) == "passed"
    assert result([math.nextafter(-0.005, -1.0)] * 4) == "failed"
    # Rows that differ in opposite directions cancel: the bar is on the capture's acceptance, not on each row.
    assert result([0.3, -0.3]) == "passed"

    bars = evaluate_bars({"acceptance_difference": torch.tensor([-0.005] * 4, dtype=torch.float64)})
    assert {bar["name"]: bar["value"] for bar in bars}[name] == pytest.approx(0.005)


@pytest.mark.parametrize(
    "temperature, expected",
    [
        # min(0.8, 0.3) + min(0.2, 0.1)
        (1.0, 0.4),
        # Both sharpened: the target to 16/17 and 1/17, the drafter's two ids to 9/36 and 1/36.
        (0.5, 10 / 36),
        # A greedy request: the drafter picks id 0, which the target did not record.
        (0.0, 0.0),
    ],
)
def test_expected_acceptance_is_the_overlap_at_the_request_temperature(temperature, expected):
    step_logits = _logits([0.5, 0.3, 0.1, 0.1])
    target_ids = torch.tensor([[[1, 3]]], dtype=torch.int32)
    target_logits = torch.log(torch.tensor([[[0.8, 0.2]]], dtype=torch.float64))

    acceptance = expected_acceptance(
        step_logits=step_logits, target_ids=target_ids, target_logits=target_logits, temperature=temperature
    )

    assert acceptance.shape == (1, 1)
    assert acceptance.item() == pytest.approx(expected)


def _acceptance_batch():
    """Three rows of two draft positions over six ids, the target recording three of them."""
    generator = torch.Generator().manual_seed(0)
    step_logits = 3 * torch.randn((3, 2, 6), generator=generator)
    target_logits = 3 * torch.randn((3, 2, 3), generator=generator)
    target_ids = torch.tensor([0, 2, 5], dtype=torch.int32).expand(3, 2, 3)
    return {"step_logits": step_logits, "target_ids": target_ids, "target_logits": target_logits}


def _acceptance_of_row(batch, row, temperature):
    one = {name: tensor[row : row + 1] for name, tensor in batch.items()}
    return expected_acceptance(**one, temperature=temperature)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_temperature_per_row_equals_the_rows_one_by_one(dtype):
    batch = _acceptance_batch()
    temperatures = torch.tensor([1.0, 0.25, 2.0], dtype=dtype)

    acceptance = expected_acceptance(**batch, temperature=temperatures)

    rows = [_acceptance_of_row(batch, row, value) for row, value in enumerate([1.0, 0.25, 2.0])]
    assert torch.equal(acceptance, torch.cat(rows))


def test_a_zero_temperature_in_a_row_is_clamped_like_the_float():
    batch = _acceptance_batch()
    # float32, where the clamp itself could round away from the float's.
    temperatures = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

    acceptance = expected_acceptance(**batch, temperature=temperatures)

    for row, value in enumerate([0.0, 1.0, 0.0]):
        assert torch.equal(acceptance[row : row + 1], _acceptance_of_row(batch, row, value))
    assert torch.isfinite(acceptance).all()
    assert torch.equal(_acceptance_of_row(batch, 0, 0.0), _acceptance_of_row(batch, 0, MIN_TEMPERATURE))


@pytest.mark.parametrize("temperature", [0.0, 0.7, 1.0])
def test_a_float_temperature_divides_every_row_by_the_same_number(temperature):
    batch = _acceptance_batch()
    clamped = max(temperature, MIN_TEMPERATURE)
    target = torch.softmax(batch["target_logits"].double() / clamped, dim=-1)
    drafter = torch.softmax(batch["step_logits"].double() / clamped, dim=-1)

    acceptance = expected_acceptance(**batch, temperature=temperature)

    assert torch.equal(acceptance, torch.minimum(target, drafter.gather(-1, batch["target_ids"].long())).sum(-1))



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
TEMPERATURE = 0.6
TARGET_TOP_K = 4


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("parity_cache")
    # 64 values of each key lie outside RoPE: one tile of the served store.
    draft_dir, target_dir = write_draft_and_target(root, head_dim=80, qk_rope_head_dim=16)
    return build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode)


def _record(
    root, *, cache_dir, session_id="s0", schema_version=2, verifies=VERIFIES, fp8_key_store=True, **overrides
):
    """Write root/capture/sessions/<session_id> as if the offline drafter had served it, FP8 key store included."""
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
    target_ids = torch.stack(
        [torch.randperm(model.vocab_size, generator=generator)[:TARGET_TOP_K] for _ in generated]
    )
    target_logits = torch.randn(len(generated), TARGET_TOP_K, generator=generator)

    meta = dict(
        block_size=block,
        values_per_layer=model.hidden_size,
        window_rows_absent=1,
        target_top_k=TARGET_TOP_K,
        sampling={"temperature": TEMPERATURE},
        generated_tokens=generated,
        draft_config_sha256=cache.manifest["draft_config_sha256"],
        target_config_sha256=cache.manifest["target_config_sha256"],
    )
    meta.update(overrides)
    arrays = {
        "features.bf16": features.view(torch.int16).numpy().view(np.uint16),
        "verify_proposed_tokens.i32": proposed,
        "target_topk_ids.i32": target_ids.numpy(),
        "target_topk_logits.f32": target_logits.numpy(),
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
        fp8_key_store=fp8_key_store,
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
    assert report["fp8_key_store"] is True
    assert report["skipped"] == {"no drafter probabilities": 2, "context not fully stored": 2}
    assert report["verifies_compared"] == {"topk": 6, "probe": 4}
    assert report["positions_compared"] == {"topk": 6 * block, "probe": 4 * block}
    assert len(report["comparisons"]["topk_distance"]["per_position"]) == block
    # Per session the probed verifies accepted 2 and 0 drafts: positions 0 to 2 of one and position 0 of the other.
    acceptance = report["comparisons"]["expected_acceptance"]
    assert acceptance["count"] == 8
    assert [position["count"] for position in acceptance["per_position"]] == [4, 2, 2, 0, 0]
    assert 0 < acceptance["served"] < 1
    assert acceptance["offline"] == pytest.approx(acceptance["served"], abs=1e-6)
    assert acceptance["per_position"][3] == {"count": 0, "offline": None, "served": None, "difference": None}
    assert report["capture"]["session_ids"] == ["s0", "s01"]
    assert report["cache"]["manifest_sha256"] == open_cache(cache_dir).manifest_sha256


def test_a_capture_recorded_without_the_fp8_store_is_at_a_distance(tmp_path, cache_dir):
    capture = _record(tmp_path, cache_dir=cache_dir, fp8_key_store=False)

    _run(capture=capture, cache_dir=cache_dir, out=tmp_path / "report.json")

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["fp8_key_store"] is True
    assert _bars(report)["full_distance_mean"]["value"] > 1e-4


def test_acceptance_is_read_at_the_target_rows_of_the_accepted_drafts_and_the_first_miss(tmp_path, cache_dir):
    capture = _record(tmp_path, cache_dir=cache_dir)

    assert _run(capture=capture, cache_dir=cache_dir, out=tmp_path / "report.json") == 0

    session = load_session(capture / "sessions" / "s0")
    probe_rows = {int(verify): row for row, verify in enumerate(session.probed_verifies)}
    assert session.probe_step_logits is not None

    def probs(logits):
        return torch.softmax(torch.tensor(np.array(logits)).double() / TEMPERATURE, dim=-1)

    expected = []
    # The usable probed verifies and the drafts each had accepted.
    for verify, accepted in ((2, 2), (3, 0)):
        first = int(session.verify_anchor_positions[verify]) - session.meta["prompt_len"] + 1
        for position in range(accepted + 1):
            row = first + position
            ids = torch.tensor(np.array(session.target_topk_ids[row])).long()
            drafter = probs(session.probe_step_logits[probe_rows[verify], position])
            expected.append(torch.minimum(probs(session.target_topk_logits[row]), drafter[ids]).sum().item())
    acceptance = json.loads((tmp_path / "report.json").read_text())["comparisons"]["expected_acceptance"]
    assert acceptance["count"] == len(expected)
    assert acceptance["served"] == pytest.approx(np.mean(expected))
    assert acceptance["difference"] == pytest.approx(0, abs=1e-6)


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
    for name in (
        "full_distance_mean",
        "full_distance_p99",
        "confidence_difference_mean",
        "confidence_difference_p99",
        "expected_acceptance_difference",
    ):
        assert results[name] == "not evaluated", name
    assert results["topk_distance_mean"] == "passed"
    assert report["comparisons"]["full_distance"] == {"status": "not run"}
    assert report["comparisons"]["expected_acceptance"] == {"status": "not run"}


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

