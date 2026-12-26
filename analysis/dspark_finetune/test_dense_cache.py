"""The dense cache's draft config, expected tensors and names, and the decode tool."""

import hashlib
import json
from types import SimpleNamespace

import dense_cache
import pytest
import torch
from dense_cache import (
    DRAFTER_FILE,
    MANIFEST_FILE,
    CacheError,
    build_cache,
    cache_name,
    expected_tensors,
    expert_file,
    read_draft_model,
)
from fake_draft import fake_decode, write_draft_and_target
from safetensors.torch import load_file, save_file

from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark


@pytest.fixture
def draft(tmp_path):
    draft_dir, _ = write_draft_and_target(tmp_path)
    return draft_dir, load_file(draft_dir / "model.safetensors")


def test_cache_name_agrees_with_the_serving_rename(draft):
    _, tensors = draft
    # The serving function reads only confidence_head from self.
    serving_self = SimpleNamespace(confidence_head=object())
    for source in tensors:
        served = DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name(serving_self, source)
        if served is not None and source.endswith((".trellis", ".suh", ".svh", ".mul1")):
            served = served.rpartition(".")[0]
        assert cache_name(source) == served, source


def test_the_draft_holds_exactly_the_expected_tensors(draft):
    draft_dir, tensors = draft
    specs = expected_tensors(read_draft_model(draft_dir))
    shapes = {}
    for source, tensor in tensors.items():
        name = cache_name(source)
        if name is None:
            continue
        if source.endswith(".trellis"):
            base = source.removesuffix(".trellis")
            group = {s: tensors[f"{base}.{s}"] for s in ("suh", "svh", "mul1")}
            shapes[name] = tuple(fake_decode(trellis=tensor, **group).t().shape)
        elif not source.endswith((".suh", ".svh", ".mul1")):
            shapes[name] = tuple(tensor.shape)

    drafter = {name: spec.shape for name, spec in specs.items() if name not in ("embed_tokens", "lm_head")}
    assert shapes == drafter
    # Four routed experts per stage (dspark_n_routed_experts), not the target's eight.
    for stage in range(3):
        routed = [name for name, spec in specs.items() if spec.file == expert_file(stage)]
        assert len(routed) == 4 * 3
        assert all(name.startswith(f"stages.{stage}.mlp.experts.") for name in routed)
    assert specs["stages.0.mlp.shared_experts.gate_proj"].file == DRAFTER_FILE


def test_read_draft_model_takes_the_dspark_keys_over_text_config(draft):
    model = read_draft_model(draft[0])
    assert (model.num_routed_experts, model.num_experts_per_tok) == (4, 2)
    assert (model.block_size, model.mask_token_id, model.window) == (5, 63, 8)


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"model_type": "qwen3"}, "not a DeepSeek V4 draft"),
        ({"dspark_block_size": None}, "no DSPARK block size"),
        ({"dspark_target_layer_ids": None}, "no target layer ids"),
        ({"dspark_noise_token_id": None}, "no mask token id"),
        ({"dspark_markov_rank": None}, "no Markov rank"),
        ({"dspark_markov_head_type": "gated"}, "markov_head_type"),
        ({"hc_pre_from_prev_sublayer": False}, "previous-sublayer lag"),
        ({"model_type": "deepseek_v4"}, "previous-sublayer lag"),
        ({"sample_from_anchor": False}, "sample_from_anchor"),
        ({"scoring_func": "sigmoid"}, "scoring_func"),
        ({"n_shared_experts": 2}, "n_shared_experts"),
        ({"routed_scaling_factor": None}, "no routed_scaling_factor"),
    ],
)
def test_a_config_the_offline_forward_cannot_run_is_refused_by_reason(tmp_path, overrides, reason):
    draft_dir, _ = write_draft_and_target(tmp_path, **overrides)
    with pytest.raises(CacheError, match=reason):
        read_draft_model(draft_dir)


def _rewrite(directory, mutate):
    tensors = load_file(directory / "model.safetensors")
    mutate(tensors)
    save_file(tensors, directory / "model.safetensors")
    index = {"weight_map": {name: "model.safetensors" for name in tensors}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _files_of(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_the_cache_holds_decoded_and_copied_tensors_with_their_digests(tmp_path):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    before = (_files_of(draft_dir), _files_of(target_dir))
    returned = []

    def decode(**group):
        returned.append(fake_decode(**group))
        return returned[-1]

    out = build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=decode)

    assert (_files_of(draft_dir), _files_of(target_dir)) == before
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    cached = {}
    for file, size in manifest["files"].items():
        assert (out / file).stat().st_size == size
        for name, tensor in load_file(out / file).items():
            assert manifest["tensors"][name]["file"] == file
            cached[name] = tensor
    assert {path.name for path in out.iterdir()} == {*manifest["files"], MANIFEST_FILE}
    specs = expected_tensors(read_draft_model(draft_dir))
    skipped = {f"mtp.{stage}.ffn.gate.bias_vl" for stage in range(3)}
    assert set(cached) == set(manifest["tensors"]) == set(specs) | skipped
    assert {name for name, entry in manifest["tensors"].items() if entry["unused_by_serving"]} == skipped

    sources = {**load_file(draft_dir / "model.safetensors"), **load_file(target_dir / "model.safetensors")}
    decoded = []
    for name, entry in manifest["tensors"].items():
        tensor = cached[name]
        assert entry["sha256"] == hashlib.sha256(_bytes(tensor)).hexdigest(), name
        assert (entry["shape"], f"torch.{entry['dtype']}") == (list(tensor.shape), str(tensor.dtype)), name
        if entry["layout"] == "in_out":
            decoded.append(_bytes(tensor))
        else:
            source = sources[entry["source_name"]]
            assert (tensor.dtype, tensor.shape, _bytes(tensor)) == (source.dtype, source.shape, _bytes(source)), name
    assert sorted(decoded) == sorted(_bytes(tensor) for tensor in returned)
    assert manifest["tensors"]["lm_head"]["layout"] == "in_out"


def test_the_target_is_read_under_mapped_names_from_the_needed_shards_only(tmp_path):
    draft_dir, target_dir = write_draft_and_target(tmp_path)

    def rename(tensors):
        tensors["model.embed_tokens.weight"] = tensors.pop("embed.weight")
        for suffix in ("trellis", "suh", "svh", "mul1"):
            tensors[f"lm_head.{suffix}"] = tensors.pop(f"head.{suffix}")

    _rewrite(target_dir, rename)
    index_path = target_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["norm.weight"] = "absent.safetensors"
    index_path.write_text(json.dumps(index))

    out = build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=fake_decode)

    entries = json.loads((out / MANIFEST_FILE).read_text())["tensors"]
    assert entries["embed_tokens"]["source_name"] == "model.embed_tokens.weight"
    assert entries["lm_head"]["source_name"] == "lm_head"


def _add_unknown(tensors):
    for stage in (0, 1):
        tensors[f"mtp.{stage}.attn.extra.weight"] = torch.zeros(2)


def _drop(tensors):
    del tensors["mtp.0.main_norm.weight"]
    del tensors["mtp.1.attn.attn_sink"]


def _break_groups(tensors):
    del tensors["mtp.0.attn.wkv.svh"]
    del tensors["mtp.1.attn.wq_a.mul1"]


def _misshape(tensors):
    tensors["mtp.0.main_norm.weight"] = torch.zeros(3)
    tensors["mtp.1.attn.wkv.suh"] = torch.zeros(3, dtype=torch.float16)


@pytest.mark.parametrize(
    "mutate, kind, names",
    [
        (_add_unknown, "unexpected", ("mtp.0.attn.extra.weight", "mtp.1.attn.extra.weight")),
        (_drop, "missing", ("stages.0.main_norm.weight", "stages.1.self_attn.attn_sink")),
        (_break_groups, "incomplete", ("mtp.0.attn.wkv (no svh)", "mtp.1.attn.wq_a (no mul1)")),
        (_misshape, "wrongly shaped", ("mtp.0.main_norm.weight", "mtp.1.attn.wkv")),
    ],
)
def test_a_draft_tensor_that_cannot_be_placed_is_refused_by_name(tmp_path, mutate, kind, names):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    _rewrite(draft_dir, mutate)

    with pytest.raises(CacheError) as refused:
        build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=fake_decode)

    message = str(refused.value)
    assert message.startswith(kind) and all(name in message for name in names), message
    assert not (tmp_path / "cache").exists()


def test_a_target_without_an_output_head_is_refused(tmp_path):
    draft_dir, target_dir = write_draft_and_target(tmp_path)

    def drop_head(tensors):
        for suffix in ("trellis", "suh", "svh", "mul1"):
            del tensors[f"head.{suffix}"]

    _rewrite(target_dir, drop_head)

    with pytest.raises(CacheError, match="missing tensors: lm_head"):
        build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=fake_decode)
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "out, reason",
    [("existing", "already exists"), ("to_draft/cache", "inside"), ("to_target", "inside")],
)
def test_an_out_that_exists_or_lies_in_a_source_is_refused_with_nothing_written(tmp_path, out, reason):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    (tmp_path / "existing").mkdir()
    (tmp_path / "to_draft").symlink_to(draft_dir)
    (tmp_path / "to_target").symlink_to(target_dir)
    before = (_files_of(draft_dir), _files_of(target_dir))

    with pytest.raises(CacheError, match=reason):
        build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / out, decode=fake_decode)

    assert (_files_of(draft_dir), _files_of(target_dir)) == before
    assert not list((tmp_path / "existing").iterdir())


def test_a_decoder_that_fails_midway_leaves_no_manifest(tmp_path):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    calls = []

    def decode(**group):
        calls.append(group)
        # Past the drafter file and the first stage of experts, so some files are already written.
        if len(calls) == 45:
            raise RuntimeError("decoder failed")
        return fake_decode(**group)

    with pytest.raises(RuntimeError, match="decoder failed"):
        build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=decode)
    assert not (tmp_path / "cache" / MANIFEST_FILE).exists()


def test_the_command_line_builds_the_cache_and_reports_a_refusal(tmp_path, monkeypatch, capsys):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    monkeypatch.setattr(dense_cache, "_decode_on_gpu", fake_decode)
    out = tmp_path / "cache"
    argv = ["--draft-dir", str(draft_dir), "--target-dir", str(target_dir), "--out", str(out)]

    assert dense_cache.main(argv) == 0
    assert (out / MANIFEST_FILE).exists()
    assert dense_cache.main(argv) != 0
    assert "already exists" in capsys.readouterr().err

