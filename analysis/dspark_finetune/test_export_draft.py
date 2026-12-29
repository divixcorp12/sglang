"""The export command: a new draft directory from a source draft and a checkpoint, verified, with its report."""

import json
import os
import shutil

import export_draft as export_module
import pytest
import torch
from dense_cache import open_cache
from export_draft import export_draft, main
from fake_capture import CaptureSession, build_training_cache, write_capture
from fake_quantizer import fake_quantize
from fake_sessions import Verify
from safetensors import safe_open
from training_checkpoint import provenance_record, save_checkpoint
from weight_groups import GROUPS, group_names

from sglang.srt.layers.moe.exl3_expert_layout import read_safetensors_header

VERIFIES = [Verify(3), Verify(0), Verify(2)]
# The synthetic draft's trellis depth is 80.
QUANTIZERS = {5: fake_quantize}
REPORT = "export-report.json"


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """root/draft, root/target, root/cache and a capture with fit and dev sessions."""
    root = tmp_path_factory.mktemp("export_draft")
    cache = open_cache(build_training_cache(root))
    write_capture(
        root / "capture",
        cache=cache,
        sessions=[
            CaptureSession("fit-py-1", VERIFIES, seed=1),
            CaptureSession("dev-py-1", VERIFIES, seed=2),
            CaptureSession("fit-rs-1", VERIFIES, seed=3),
        ],
    )
    return root


def _checkpoint(run_dir, root, *, groups, moved=True, cache_sha256=None):
    cache = open_cache(root / "cache")
    generator = torch.Generator().manual_seed(0)
    weights = {}
    for name in group_names(model=cache.model, groups=groups):
        value = cache.tensor(name).float().clone()
        if moved:
            value += 0.05 * torch.randn(value.shape, generator=generator)
        weights[name] = value
    record = provenance_record(
        cache_sha256=cache_sha256 or cache.manifest_sha256,
        captures=[],
        groups=list(groups),
        settings={},
        device_type="cpu",
    )
    return save_checkpoint(
        run_dir=run_dir,
        step=3,
        sampling_position=24,
        weights=weights,
        optimizer_state={},
        schedule={},
        record=record,
    )


def _source_names(root, groups):
    cache = open_cache(root / "cache")
    return {
        cache.manifest["tensors"][name]["source_name"] for name in group_names(model=cache.model, groups=list(groups))
    }


def _raw_tensors(directory):
    with safe_open(directory / "model.safetensors", framework="pt") as handle:
        return {name: handle.get_tensor(name).reshape(-1).view(torch.uint8) for name in handle.keys()}


def _changed(source, out):
    before, after = _raw_tensors(source), _raw_tensors(out)
    assert before.keys() == after.keys()
    return {name for name in before if not torch.equal(before[name], after[name])}


def _export(root, checkpoint, out, *, quantizers, capture_dirs=None):
    return export_draft(
        draft_dir=root / "draft",
        cache_path=root / "cache",
        checkpoint_path=checkpoint,
        capture_dirs=[root / "capture"] if capture_dirs is None else capture_dirs,
        out=out,
        device=torch.device("cpu"),
        calibration_anchors=8,
        expert_budget_bytes=1 << 30,
        quantizers=quantizers,
    )


def _main(root, checkpoint, out, *extra, draft_dir=None):
    return main(
        [
            "--draft-dir",
            str(draft_dir or root / "draft"),
            "--cache",
            str(root / "cache"),
            "--checkpoint",
            str(checkpoint),
            "--capture-dir",
            str(root / "capture"),
            "--out",
            str(out),
            *extra,
        ]
    )


def _never(*args, **kwargs):
    raise AssertionError("a plain-only export needs neither calibration nor a quantizer")


def test_a_plain_only_export_changes_exactly_the_trained_tensors(tmp_path, root, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    for name in ("build_batch", "load_quantizers", "read_training_data"):
        monkeypatch.setattr(export_module, name, _never)
    out = tmp_path / "out"

    assert _main(root, checkpoint, out) == 0

    assert _changed(root / "draft", out) == _source_names(root, ["plain"])
    assert not (tmp_path / "out.partial").exists()
    for file in ("config.json", "model.safetensors.index.json"):
        assert (out / file).read_bytes() == (root / "draft" / file).read_bytes()
    report = json.loads((out / REPORT).read_text())
    assert report["calibration"] is None


def test_a_trained_group_that_did_not_move_is_written_and_reported(tmp_path, root):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"], moved=False)

    out = _export(root, checkpoint, tmp_path / "out", quantizers={})

    assert _changed(root / "draft", out) == set()
    entries = json.loads((out / REPORT).read_text())["tensors"]
    assert {entry["source_name"] for entry in entries} == _source_names(root, ["plain"])
    assert all(entry["weight_rel_err"] == 0.0 for entry in entries)


def test_the_report_has_one_entry_per_written_tensor_or_matrix(tmp_path, root):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=GROUPS)

    out = _export(root, checkpoint, tmp_path / "out", quantizers=QUANTIZERS)

    report = json.loads((out / REPORT).read_text())
    entries = report["tensors"]
    assert sorted(entry["source_name"] for entry in entries) == sorted(_source_names(root, GROUPS))
    assert any(".wo_a.slice.1" in entry["source_name"] for entry in entries)
    for entry in entries:
        if entry["form"] == "exl3":
            assert entry["bit_rate"] == 5 and entry["calibration_rows"] > 0 and entry["quantizer_err"] is not None
        else:
            assert entry["quantizer_err"] is None and entry["calibration_rows"] is None
    cache = open_cache(root / "cache")
    assert report["checkpoint"]["step"] == 3
    assert report["checkpoint"]["record"]["groups"] == list(GROUPS)
    assert report["source"] == {
        "path": str((root / "draft").resolve()),
        "config_sha256": cache.manifest["draft_config_sha256"],
    }
    assert report["cache_sha256"] == cache.manifest_sha256
    assert report["calibration"]["anchors"] == report["calibration"]["limit"] == 8
    assert report["calibration"]["seed"] == 0
    assert report["calibration"]["captures"][0]["path"] == str((root / "capture").resolve())
    assert report["verified"]["routed_expert_tensors"] > 0
    assert report["verified"]["copied_tensors"] > report["verified"]["routed_expert_tensors"]
    assert not any(".ffn.experts." in name for name in _changed(root / "draft", out))


def test_dev_sessions_never_reach_the_calibration(tmp_path, root, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["main_proj"])
    seen = []
    original = export_module.build_batch

    def spy(*, anchors, device):
        seen.extend(anchor.session.session_id for anchor in anchors)
        return original(anchors=anchors, device=device)

    monkeypatch.setattr(export_module, "build_batch", spy)

    _export(root, checkpoint, tmp_path / "out", quantizers=QUANTIZERS)

    assert len(seen) == 8
    assert all(session_id.startswith("fit-") for session_id in seen)


def _refused(capsys, code, match):
    assert code == 2
    error = capsys.readouterr().err
    assert error.startswith("refused: ") and match in error


@pytest.mark.parametrize("nested", [False, True])
def test_an_existing_or_nested_output_is_refused(tmp_path, root, capsys, nested):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    out = root / "draft" / "out" if nested else tmp_path / "out"
    if not nested:
        out.mkdir()

    _refused(capsys, _main(root, checkpoint, out), "inside the source directory" if nested else "already exists")

    assert not nested or not out.exists()
    assert nested or not list(out.iterdir())
    assert not out.with_name(out.name + ".partial").exists()


def test_a_leftover_partial_directory_is_refused(tmp_path, root, capsys):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    partial = tmp_path / "out.partial"
    partial.mkdir()

    _refused(capsys, _main(root, checkpoint, tmp_path / "out"), "out.partial already exists")

    assert not (tmp_path / "out").exists()
    assert not list(partial.iterdir())


def _nothing_written(tmp_path):
    return not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_another_source_is_refused(tmp_path, root, capsys):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    other = shutil.copytree(root / "draft", tmp_path / "other")

    _refused(capsys, _main(root, checkpoint, tmp_path / "out", draft_dir=other), "not the draft_dir")

    assert _nothing_written(tmp_path)


def test_a_checkpoint_of_another_cache_is_refused(tmp_path, root, capsys):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"], cache_sha256="0" * 64)

    _refused(capsys, _main(root, checkpoint, tmp_path / "out"), "cache_sha256")

    assert _nothing_written(tmp_path)


@pytest.fixture
def read_only():
    """Take write permission from a path for the length of the test."""
    if os.geteuid() == 0:
        pytest.skip("root writes to read-only paths")
    changed = []

    def take(path):
        changed.append((path, path.stat().st_mode))
        path.chmod(path.stat().st_mode & ~0o222)

    yield take
    for path, mode in changed:
        path.chmod(mode)


@pytest.mark.parametrize("parent", ["file", "read-only", "symlink loop"])
def test_an_output_that_cannot_be_written_is_refused_before_the_capture_is_read(
    tmp_path, root, capsys, monkeypatch, read_only, parent
):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["main_proj"])
    monkeypatch.setattr(export_module, "load_quantizers", lambda **kwargs: QUANTIZERS)
    monkeypatch.setattr(export_module, "read_training_data", _never)
    path = tmp_path / "parent"
    if parent == "file":
        path.write_text("mine")
    elif parent == "read-only":
        path.mkdir()
        read_only(path)
    else:
        path.symlink_to(path)

    code = _main(root, checkpoint, path / "out", "--exllamav3-dir", str(tmp_path))

    _refused(capsys, code, str(path))


@pytest.mark.parametrize("device", ["no-such-device", "cuda:99", "meta"])
def test_a_device_that_cannot_be_used_is_refused(tmp_path, root, capsys, monkeypatch, device):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    monkeypatch.setattr(export_module, "open_cache", _never)

    code = _main(root, checkpoint, tmp_path / "out", "--device", device)

    _refused(capsys, code, f"--device {device}")
    assert _nothing_written(tmp_path)


@pytest.mark.parametrize("budget", ["nan", "inf", "1e300"])
def test_a_budget_that_is_not_a_finite_number_of_bytes_is_refused(tmp_path, root, capsys, budget):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])

    code = _main(root, checkpoint, tmp_path / "out", "--expert-budget-gb", budget)

    _refused(capsys, code, "--expert-budget-gb")
    assert _nothing_written(tmp_path)


@pytest.mark.parametrize("option", ["--cache", "--checkpoint"])
def test_an_input_that_is_a_file_is_refused(tmp_path, root, capsys, option):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    path = tmp_path / "file"
    path.write_text("not a directory")

    # The later occurrence of an option wins.
    code = _main(root, checkpoint, tmp_path / "out", option, str(path))

    _refused(capsys, code, str(path))
    assert _nothing_written(tmp_path)


def test_an_exllamav3_directory_that_cannot_be_imported_is_refused(tmp_path, root, capsys, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["main_proj"])

    def load(**kwargs):
        raise ImportError("No module named 'exllamav3'")

    monkeypatch.setattr(export_module, "load_quantizers", load)

    code = _main(root, checkpoint, tmp_path / "out", "--exllamav3-dir", str(tmp_path))

    _refused(capsys, code, "No module named 'exllamav3'")
    assert _nothing_written(tmp_path)



@pytest.mark.parametrize("groups, extra", [(["main_proj"], False), (["plain"], True)])
def test_exllamav3_is_required_exactly_for_exl3_groups(tmp_path, root, capsys, monkeypatch, groups, extra):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=groups)
    monkeypatch.setattr(export_module, "load_quantizers", _never)
    arguments = ("--exllamav3-dir", str(tmp_path)) if extra else ()

    _refused(capsys, _main(root, checkpoint, tmp_path / "out", *arguments), "--exllamav3-dir")

    assert _nothing_written(tmp_path)


def test_the_command_loads_a_quantizer_for_each_source_bit_rate(tmp_path, root, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["main_proj"])
    asked = []

    def load(*, exllamav3_dir, bits, device):
        asked.append((exllamav3_dir, sorted(set(bits))))
        return QUANTIZERS

    monkeypatch.setattr(export_module, "load_quantizers", load)

    assert _main(root, checkpoint, tmp_path / "out", "--exllamav3-dir", str(tmp_path)) == 0

    assert asked == [(tmp_path, [5])]
    assert {name.rsplit(".", 1)[0] for name in _changed(root / "draft", tmp_path / "out")} == _source_names(
        root, ["main_proj"]
    )


def test_a_tampered_tensor_fails_verification_by_name(tmp_path, root, capsys, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "run", root, groups=["plain"])
    tensor = "mtp.0.ffn.experts.0.w1.trellis"
    original = export_module.verify_draft

    def tampered(*, source, out, written):
        shard = out / "model.safetensors"
        data_start, header = read_safetensors_header(str(shard))
        with open(shard, "r+b") as handle:
            handle.seek(data_start + header[tensor]["data_offsets"][0])
            byte = handle.read(1)
            handle.seek(-1, 1)
            handle.write(bytes([byte[0] ^ 1]))
        return original(source=source, out=out, written=written)

    monkeypatch.setattr(export_module, "verify_draft", tampered)

    assert _main(root, checkpoint, tmp_path / "out") == 1

    assert tensor in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
