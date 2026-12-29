"""Train all groups, export, decode the export again: the drafter that comes back is the trained one."""

import json
from typing import NamedTuple

import dev_report
import pytest
import torch
import train_drafter
from dense_cache import DenseCache, build_cache, expert_file, open_cache
from expert_provider import CachedExperts
from export_draft import export_draft
from fake_capture import CaptureSession, build_training_cache, write_capture
from fake_draft import fake_decode
from fake_quantizer import fake_quantize
from fake_sessions import Verify
from offline_drafter import OfflineDrafter
from training_batches import AnchorList, build_batch
from training_checkpoint import open_checkpoint
from training_data import read_training_data
from weight_groups import GROUPS, group_names

VERIFIES = [Verify(3), Verify(0), Verify(2)]
STEPS = 3
CPU = torch.device("cpu")


class RoundTrip(NamedTuple):
    capture: object
    first: DenseCache
    decoded: DenseCache
    # The trained fp32 weights by cache name, and the export's report entries by source name.
    trained: dict
    entries: dict


@pytest.fixture(scope="module")
def trip(tmp_path_factory):
    root = tmp_path_factory.mktemp("round_trip")
    first = open_cache(build_training_cache(root))
    capture = write_capture(
        root / "capture",
        cache=first,
        sessions=[
            CaptureSession("fit-py-1", VERIFIES, seed=1),
            CaptureSession("fit-rs-1", VERIFIES, seed=2),
            CaptureSession("dev-py-1", VERIFIES, seed=3),
        ],
    )
    run = root / "run"
    options = {"steps": STEPS, "batch-size": 4, "lr": 1e-3, "checkpoint-every": STEPS, "dev-every": STEPS}
    arguments = [item for name, value in options.items() for item in (f"--{name}", str(value))]
    paths = ["--capture-dir", str(capture), "--cache", str(root / "cache"), "--out", str(run)]
    assert train_drafter.main([*paths, *arguments]) == 0

    checkpoint_path = run / "checkpoints" / f"step-{STEPS:08d}"
    out = export_draft(
        draft_dir=root / "draft",
        cache_path=root / "cache",
        checkpoint_path=checkpoint_path,
        capture_dirs=[capture],
        out=root / "exported",
        device=CPU,
        calibration_anchors=8,
        expert_budget_bytes=1 << 30,
        # The synthetic draft's trellis depth is 80.
        quantizers={5: fake_quantize},
    )
    decoded = build_cache(draft_dir=out, target_dir=root / "target", out=root / "decoded", decode=fake_decode)
    checkpoint = open_checkpoint(checkpoint_path, cache=first)
    report = json.loads((out / "export-report.json").read_text())
    return RoundTrip(
        capture=capture,
        first=first,
        decoded=open_cache(decoded, check_digests=True),
        trained=checkpoint.weights,
        entries={entry["source_name"]: entry for entry in report["tensors"]},
    )


def _names(cache, *, layout):
    return [name for name in group_names(model=cache.model, groups=GROUPS) if cache.layout(name) == layout]


def _drafter(cache):
    experts = CachedExperts(cache=cache, device=CPU, budget_bytes=1 << 30)
    return OfflineDrafter(cache=cache, experts=experts, device=CPU)


def test_every_group_is_trained_and_written(trip):
    assert set(trip.trained) == set(group_names(model=trip.first.model, groups=GROUPS))
    for group in GROUPS:
        names = group_names(model=trip.first.model, groups=[group])
        assert any(not torch.equal(trip.trained[name], trip.first.tensor(name).float()) for name in names), group
    source_names = {trip.first.manifest["tensors"][name]["source_name"] for name in trip.trained}
    assert set(trip.entries) == source_names


def test_plainly_stored_tensors_are_the_trained_ones_in_their_dtype(trip):
    names = _names(trip.first, layout="stored")
    assert names
    for name in names:
        dtype = getattr(torch, trip.first.manifest["tensors"][name]["dtype"])
        decoded = trip.decoded.tensor(name)
        assert decoded.dtype == dtype, name
        assert torch.equal(decoded, trip.trained[name].to(dtype)), name


def test_each_exl3_matrix_is_off_by_the_stand_ins_reported_error(trip):
    names = _names(trip.first, layout="in_out")
    assert names
    for name in names:
        entry = trip.entries[trip.first.manifest["tensors"][name]["source_name"]]
        trained = trip.trained[name].double()
        error = float((trip.decoded.tensor(name).double() - trained).norm() / trained.norm())
        assert error > 0, name
        assert error == entry["weight_rel_err"], name
        # The stand-in takes its norms in fp32.
        assert error == pytest.approx(entry["quantizer_err"], rel=1e-5), name


@pytest.mark.parametrize("fp8_key_store", [False, True])
def test_the_decoded_drafter_matches_the_rounded_trained_one(trip, fp8_key_store):
    rounded = _drafter(trip.first)
    parameters = rounded.trainable_tensors()
    with torch.no_grad():
        for name, value in trip.trained.items():
            if trip.first.layout(name) == "stored":
                value = value.to(getattr(torch, trip.first.manifest["tensors"][name]["dtype"]))
            else:
                value = fake_quantize(weight=value, hessian=None, rows=0, name=name).weight_q
            parameters[name].copy_(value)

    anchors = AnchorList(read_training_data(capture_dirs=[trip.capture], cache=trip.first, require="fit").fit)
    batch = build_batch(anchors=[anchors[i] for i in range(len(anchors))], device=CPU)
    with torch.no_grad():
        expected = rounded(**batch.inputs, fp8_key_store=fp8_key_store)
        got = _drafter(trip.decoded)(**batch.inputs, fp8_key_store=fp8_key_store)

    for field in ("step_logits", "raw_confidence", "confidence"):
        assert torch.equal(getattr(got, field), getattr(expected, field)), field


def test_everything_untrained_has_the_first_caches_digests(trip):
    first, decoded = trip.first.manifest["tensors"], trip.decoded.manifest["tensors"]
    assert set(first) == set(decoded)
    untrained = set(first) - set(trip.trained)
    routed_files = {expert_file(stage) for stage in range(trip.first.model.num_stages)}
    assert {entry["file"] for name, entry in first.items() if name in untrained} >= routed_files
    assert {"embed_tokens", "lm_head", "stages.0.mlp.gate.e_score_correction_bias"} <= untrained
    for name in untrained:
        assert decoded[name]["sha256"] == first[name]["sha256"], name


def test_the_dev_report_runs_on_the_decoded_cache(tmp_path, trip):
    out = tmp_path / "report.json"

    code = dev_report.main(["--capture-dir", str(trip.capture), "--cache", str(trip.decoded.path), "--out", str(out)])

    assert code == 0
    report = json.loads(out.read_text())
    assert "start" in report and "checkpoint" not in report
