import hashlib
import json
from pathlib import Path

import pytest
import torch
from dense_cache import CacheError, tensor_sha256
from draft_files import (
    REPORT_FILE,
    VerificationError,
    copy_draft,
    overwrite_tensors,
    read_source_tensor,
    verify_draft,
)
from fake_draft import write_draft_and_target
from safetensors.torch import load_file, save_file

from sglang.srt.layers.moe.exl3_expert_layout import read_safetensors_header

PLAIN = "mtp.0.main_norm.weight"
MATRIX = "mtp.1.attn.wq_a.trellis"
SCALAR = "mtp.1.attn.wq_a.mul1"
UNTOUCHED = "mtp.2.norm.weight"
EXPERT = "mtp.0.ffn.experts.1.w1.trellis"


@pytest.fixture
def source(tmp_path) -> Path:
    """The synthetic draft split over two shards, with another file, a subdirectory and an earlier report."""
    draft_dir, _ = write_draft_and_target(tmp_path)
    tensors = load_file(draft_dir / "model.safetensors")
    (draft_dir / "model.safetensors").unlink()
    names = sorted(tensors)
    weight_map = {}
    for shard, part in (("model-1.safetensors", names[::2]), ("model-2.safetensors", names[1::2])):
        save_file({name: tensors[name] for name in part}, draft_dir / shard, metadata={"format": "pt"})
        weight_map.update({name: shard for name in part})
    (draft_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (draft_dir / "extra").mkdir()
    (draft_dir / "extra" / "tokenizer.json").write_text("{}")
    (draft_dir / REPORT_FILE).write_text("an earlier report")
    return draft_dir


def _snapshot(directory: Path) -> dict:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


def _span(directory: Path, name: str):
    """(shard path, first byte, end byte) of a tensor."""
    shard = directory / json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"][name]
    data_start, header = read_safetensors_header(str(shard))
    begin, end = header[name]["data_offsets"]
    return shard, data_start + begin, data_start + end


def _new_values(source: Path) -> dict:
    return {name: read_source_tensor(draft_dir=source, name=name) + 1 for name in (PLAIN, MATRIX, SCALAR)}


def _exported(source: Path, out: Path):
    copy_draft(source=source, out=out)
    values = _new_values(source)
    return values, overwrite_tensors(draft_dir=out, tensors=values)


def _flip(path: Path, offset: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    path.write_bytes(data)


def test_only_the_given_byte_ranges_differ(source, tmp_path):
    out = tmp_path / "out"
    before = _snapshot(source)
    values, written = _exported(source, out)

    assert _snapshot(source) == before
    after = _snapshot(out)
    assert set(after) == set(before) - {REPORT_FILE}
    assert written == {name: tensor_sha256(value) for name, value in values.items()}
    for name, value in values.items():
        assert torch.equal(read_source_tensor(draft_dir=out, name=name), value)

    ranges = {}
    for name in values:
        shard, begin, end = _span(out, name)
        ranges.setdefault(shard.name, []).append((begin, end))
    for relative, digest in after.items():
        if relative not in ranges:
            assert digest == before[relative], relative
            continue
        original, changed = bytearray((source / relative).read_bytes()), bytearray((out / relative).read_bytes())
        assert original != changed
        for begin, end in ranges[relative]:
            changed[begin:end] = original[begin:end]
        assert original == changed, relative


def test_verification_counts_copied_and_routed_expert_tensors(source, tmp_path):
    out = tmp_path / "out"
    _, written = _exported(source, out)

    names = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    experts = sum(".ffn.experts." in name for name in names)
    assert experts > 0
    assert verify_draft(source=source, out=out, written=written) == {
        "copied_tensors": len(names) - len(written),
        "routed_expert_tensors": experts,
    }


def test_copy_refuses_an_existing_or_nested_output(source, tmp_path):
    (tmp_path / "taken").mkdir()
    with pytest.raises(CacheError, match="already exists"):
        copy_draft(source=source, out=tmp_path / "taken")
    with pytest.raises(CacheError, match="inside the source"):
        copy_draft(source=source, out=source / "out")
    assert not (source / "out").exists()


def test_copy_materializes_symlinked_files(source, tmp_path):
    blob = tmp_path / "blob"
    (source / "model-1.safetensors").rename(blob)
    (source / "model-1.safetensors").symlink_to(blob)
    before = blob.read_bytes()

    _, written = _exported(source, tmp_path / "out")

    assert blob.read_bytes() == before
    assert not (tmp_path / "out" / "model-1.safetensors").is_symlink()
    verify_draft(source=source, out=tmp_path / "out", written=written)


@pytest.mark.parametrize(
    "name, value",
    [
        ("mtp.0.absent.weight", torch.zeros(1)),
        (UNTOUCHED, torch.zeros(32, dtype=torch.float32)),
        (UNTOUCHED, torch.zeros(31, dtype=torch.bfloat16)),
    ],
    ids=["unknown name", "dtype", "shape"],
)
def test_overwrite_refuses_before_writing(source, tmp_path, name, value):
    out = tmp_path / "out"
    copy_draft(source=source, out=out)
    before = _snapshot(out)

    with pytest.raises(VerificationError, match=name):
        overwrite_tensors(draft_dir=out, tensors={**_new_values(source), name: value})

    assert _snapshot(out) == before


@pytest.mark.parametrize("name", [PLAIN, MATRIX, SCALAR, UNTOUCHED, EXPERT])
def test_a_flipped_tensor_byte_is_named(source, tmp_path, name):
    out = tmp_path / "out"
    _, written = _exported(source, out)
    shard, begin, _ = _span(out, name)
    _flip(shard, begin)

    with pytest.raises(VerificationError, match=name):
        verify_draft(source=source, out=out, written=written)


def test_a_written_routed_expert_is_named(source, tmp_path):
    out = tmp_path / "out"
    copy_draft(source=source, out=out)
    written = overwrite_tensors(
        draft_dir=out, tensors={EXPERT: read_source_tensor(draft_dir=source, name=EXPERT) + 1}
    )

    with pytest.raises(VerificationError, match=EXPERT):
        verify_draft(source=source, out=out, written=written)


@pytest.mark.parametrize(
    "relative", ["config.json", "model.safetensors.index.json", "extra/tokenizer.json", "model-2.safetensors"]
)
def test_a_flipped_byte_of_another_file_or_header_is_named(source, tmp_path, relative):
    out = tmp_path / "out"
    _, written = _exported(source, out)
    # Byte 8 of a shard is the first byte of its JSON header.
    _flip(out / relative, 8 if relative.endswith(".safetensors") else 0)

    with pytest.raises(VerificationError, match=relative):
        verify_draft(source=source, out=out, written=written)


@pytest.mark.parametrize("relative", ["config.json", "model-1.safetensors"])
def test_a_missing_file_fails(source, tmp_path, relative):
    out = tmp_path / "out"
    _, written = _exported(source, out)
    (out / relative).unlink()

    with pytest.raises(VerificationError, match=relative):
        verify_draft(source=source, out=out, written=written)


@pytest.mark.parametrize("relative", ["stray.safetensors", "extra/stray", REPORT_FILE])
def test_an_extra_file_fails(source, tmp_path, relative):
    out = tmp_path / "out"
    _, written = _exported(source, out)
    (out / relative).write_text("x")

    with pytest.raises(VerificationError, match=relative):
        verify_draft(source=source, out=out, written=written)


def test_a_written_name_that_no_shard_holds_fails(source, tmp_path):
    out = tmp_path / "out"
    _, written = _exported(source, out)

    with pytest.raises(VerificationError, match="mtp.0.absent.weight"):
        verify_draft(source=source, out=out, written={**written, "mtp.0.absent.weight": "0"})
