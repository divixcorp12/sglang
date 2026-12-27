"""The dense cache's draft config, expected tensors and names, the decode tool and the loader."""

import hashlib
import json
import shutil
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
    check_out,
    check_outside,
    check_source_draft,
    expected_tensors,
    expert_file,
    open_cache,
    read_draft_model,
)
from fake_draft import fake_decode, write_draft_and_target
from safetensors.torch import load_file, save_file

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
    build_dspark_v4_confidence_head,
)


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


@pytest.mark.parametrize("with_markov", [True, False])
def test_the_confidence_tensors_are_the_serving_heads_parameters(tmp_path, with_markov):
    draft_dir, _ = write_draft_and_target(tmp_path, confidence_head_with_markov=with_markov)
    model = read_draft_model(draft_dir)
    config = SimpleNamespace(
        hidden_size=model.hidden_size, enable_confidence_head=True, confidence_head_with_markov=with_markov
    )
    # A static launch builds the head only for the confidence cut.
    with envs.SGLANG_DSPARK_CONFIDENCE_CUT.override(True):
        head = build_dspark_v4_confidence_head(config=config, markov_rank=model.markov_rank)
    served = {f"confidence_head.{name}": tuple(p.shape) for name, p in head.named_parameters()}

    tensors = load_file(draft_dir / "model.safetensors")
    stored = {cache_name(source): tuple(t.shape) for source, t in tensors.items() if ".confidence_head." in source}
    cached = {n: spec.shape for n, spec in expected_tensors(model).items() if n.startswith("confidence_head.")}
    assert stored == served
    assert cached == served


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


EXPERT = "stages.1.mlp.experts.2.down_proj"


@pytest.fixture
def cache_dir(tmp_path):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    return build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=fake_decode)


def test_an_open_cache_hands_out_the_built_tensors_bit_for_bit(tmp_path, cache_dir):
    draft_dir, target_dir = tmp_path / "draft", tmp_path / "target"
    sources = {**load_file(draft_dir / "model.safetensors"), **load_file(target_dir / "model.safetensors")}
    cache = open_cache(cache_dir, check_digests=True)

    raw = (cache_dir / MANIFEST_FILE).read_bytes()
    assert (cache.path, cache.manifest) == (cache_dir, json.loads(raw))
    assert cache.manifest_sha256 == hashlib.sha256(raw).hexdigest()
    assert cache.model == read_draft_model(draft_dir)
    skipped = {f"mtp.{stage}.ffn.gate.bias_vl" for stage in range(3)}
    assert sorted(cache.names()) == sorted(set(expected_tensors(cache.model)) | skipped)
    for name in cache.names():
        source = cache.manifest["tensors"][name]["source_name"]
        if cache.layout(name) == "stored":
            expected = sources[source]
        else:
            group = {suffix: sources[f"{source}.{suffix}"] for suffix in ("trellis", "suh", "svh", "mul1")}
            expected = fake_decode(**group)
        tensor = cache.tensor(name)
        assert (tensor.device.type, tensor.dtype, tensor.shape) == ("cpu", expected.dtype, expected.shape), name
        assert _bytes(tensor) == _bytes(expected), name


def test_opening_a_cache_reads_no_tensor_until_one_is_asked_for(cache_dir, monkeypatch):
    read = []
    safe_open = dense_cache.safe_open

    def spy(path, **kwargs):
        handle = safe_open(path, **kwargs)

        def get_tensor(name):
            read.append(name)
            return handle.get_tensor(name)

        return SimpleNamespace(get_tensor=get_tensor)

    monkeypatch.setattr(dense_cache, "safe_open", spy)
    cache = open_cache(cache_dir)
    assert read == []
    cache.tensor(EXPERT)
    assert read == [EXPERT]


def _remove_manifest(cache_dir):
    (cache_dir / MANIFEST_FILE).unlink()


def _other_version(cache_dir):
    manifest = json.loads((cache_dir / MANIFEST_FILE).read_text())
    manifest["format_version"] += 1
    (cache_dir / MANIFEST_FILE).write_text(json.dumps(manifest))


def _remove_file(cache_dir):
    (cache_dir / expert_file(1)).unlink()


def _add_file(cache_dir):
    (cache_dir / expert_file(7)).write_bytes(b"")


def _grow_file(cache_dir):
    with open(cache_dir / DRAFTER_FILE, "ab") as handle:
        handle.write(b"\0")


@pytest.mark.parametrize(
    "damage, reason",
    [
        (_remove_manifest, "not a cache: it has no manifest.json"),
        (_other_version, "format_version 2"),
        (_remove_file, "missing file: experts.stage1.safetensors"),
        (_add_file, "extra file: experts.stage7.safetensors"),
        (_grow_file, "drafter.safetensors has a wrong size"),
    ],
)
def test_a_damaged_cache_is_refused_by_name(cache_dir, damage, reason):
    damage(cache_dir)
    with pytest.raises(CacheError, match=reason):
        open_cache(cache_dir)


def test_a_flipped_byte_is_refused_by_tensor_name_when_digests_are_checked(cache_dir):
    path = cache_dir / expert_file(1)
    data = bytearray(path.read_bytes())
    # safetensors: an 8-byte header length, the JSON header, then the tensors at their data_offsets.
    start = 8 + int.from_bytes(data[:8], "little")
    begin, _ = json.loads(data[8:start])[EXPERT]["data_offsets"]
    data[start + begin] ^= 1
    path.write_bytes(data)

    open_cache(cache_dir)
    with pytest.raises(CacheError, match=f"tensor {EXPERT} .* does not match its digest"):
        open_cache(cache_dir, check_digests=True)


@pytest.mark.parametrize("out", ["source", "source/new", "link", "link/new"])
def test_check_outside_refuses_a_path_at_or_inside_a_source(tmp_path, out):
    (tmp_path / "source").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "source")
    for check in (check_outside, check_out):
        with pytest.raises(CacheError, match="is inside the source directory"):
            check(out=tmp_path / out, sources=(tmp_path / "other", tmp_path / "source"))


@pytest.mark.parametrize("make", [lambda path: path.mkdir(), lambda path: path.symlink_to("nowhere")])
def test_only_check_out_refuses_an_existing_path_or_symlink(tmp_path, make):
    make(tmp_path / "out")
    check_outside(out=tmp_path / "out", sources=(tmp_path / "source",))
    with pytest.raises(CacheError, match="already exists"):
        check_out(out=tmp_path / "out", sources=(tmp_path / "source",))


def test_the_source_draft_of_a_cache_passes_and_is_not_written(tmp_path, cache_dir):
    draft_dir = tmp_path / "draft"
    (tmp_path / "link").symlink_to(draft_dir)
    cache = open_cache(cache_dir)
    before = _files_of(draft_dir)

    assert "mtp.0.ffn.gate.bias_vl" in cache.names()
    check_source_draft(draft_dir=draft_dir, cache=cache)
    check_source_draft(draft_dir=tmp_path / "link", cache=cache)

    assert _files_of(draft_dir) == before


def test_a_copy_of_the_source_draft_is_refused_by_its_path(tmp_path, cache_dir):
    shutil.copytree(tmp_path / "draft", tmp_path / "copy")
    with pytest.raises(CacheError, match="copy is not the draft_dir"):
        check_source_draft(draft_dir=tmp_path / "copy", cache=open_cache(cache_dir))


def test_a_changed_source_config_is_refused_by_field(tmp_path, cache_dir):
    with open(tmp_path / "draft" / "config.json", "a") as handle:
        handle.write("\n")
    with pytest.raises(CacheError, match="draft_config_sha256"):
        check_source_draft(draft_dir=tmp_path / "draft", cache=open_cache(cache_dir))


def _set(name, change):
    return lambda tensors: tensors.__setitem__(name, change(tensors[name]))


@pytest.mark.parametrize(
    "mutate, reason",
    [
        (lambda t: t.pop("mtp.0.main_norm.weight"), "missing tensors: mtp.0.main_norm.weight"),
        (lambda t: t.pop("mtp.2.ffn.gate.bias_vl"), "missing tensors: mtp.2.ffn.gate.bias_vl"),
        (lambda t: t.__setitem__("mtp.0.extra.weight", torch.zeros(2)), "unexpected tensors: mtp.0.extra.weight"),
        (lambda t: t.pop("mtp.1.attn.wkv.svh"), r"incomplete EXL3 groups: mtp.1.attn.wkv \(no svh\)"),
        (_set("mtp.0.main_norm.weight", lambda x: x[:-1].clone()), "wrongly shaped tensors: mtp.0.main_norm.weight"),
        (_set("mtp.2.ffn.gate.bias_vl", lambda x: x[:-1].clone()), "wrongly shaped tensors: mtp.2.ffn.gate.bias_vl"),
        (_set("mtp.1.attn.wkv.suh", lambda x: x[:-1].clone()), "wrongly shaped tensors: mtp.1.attn.wkv"),
        (_set("mtp.0.main_norm.weight", lambda x: x + 1), "mtp.0.main_norm.weight .*does not match"),
        (_set("mtp.2.ffn.gate.bias_vl", lambda x: x + 1), "mtp.2.ffn.gate.bias_vl .*does not match"),
    ],
)
def test_a_changed_source_tensor_is_refused_by_name(tmp_path, cache_dir, mutate, reason):
    _rewrite(tmp_path / "draft", mutate)
    with pytest.raises(CacheError, match=reason):
        check_source_draft(draft_dir=tmp_path / "draft", cache=open_cache(cache_dir))


def test_a_plain_tensor_stored_as_an_exl3_group_is_refused_by_name(tmp_path, cache_dir):
    def regroup(tensors):
        del tensors["mtp.0.main_norm.weight"]
        for suffix in ("trellis", "suh", "svh", "mul1"):
            tensors[f"mtp.0.main_norm.weight.{suffix}"] = tensors[f"mtp.1.attn.wkv.{suffix}"].clone()

    _rewrite(tmp_path / "draft", regroup)
    with pytest.raises(CacheError, match="stored in another form: mtp.0.main_norm.weight"):
        check_source_draft(draft_dir=tmp_path / "draft", cache=open_cache(cache_dir))


