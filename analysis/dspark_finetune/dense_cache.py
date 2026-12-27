"""The dense weight cache of a DeepSeek V4 DSPARK draft: format, decode tool, loader, draft config and names.

A cache is a directory; one without its manifest is not a cache. open_cache also refuses another
format_version, a missing or extra file, a wrong file size and, on request, a tensor digest mismatch.

Files:
    drafter.safetensors          every drafter tensor outside the routed experts
    shared.safetensors           the target's embed_tokens and lm_head
    experts.stage<i>.safetensors the routed experts of stage i
    manifest.json                written last, by rename

manifest.json fields:
    format_version        FORMAT_VERSION
    draft_dir, target_dir the source directories
    draft_config_sha256, target_config_sha256   digests of their config.json
    model                 the DraftModel fields
    files                 {file name: size in bytes}
    tensors               {cache name: {source_name, file, shape, dtype, layout, sha256,
                          unused_by_serving}}; dtype is the torch name without "torch.",
                          sha256 is tensor_sha256 (the raw bytes), and unused_by_serving is
                          true on a tensor the serving loader skips, cached under its source name

Tensor names are the serving module's parameter names. An EXL3 group (trellis, suh, svh, mul1 of
one base, the source_name) is one tensor under that base without a suffix; wo_a keeps one tensor
per slice (self_attn.wo_a.slice.<g>). Routed experts are
stages.<i>.mlp.experts.<e>.{gate_proj,down_proj,up_proj}.

Layouts:
    in_out  a decoded EXL3 group, fp16 [in, out], so that y = x @ W
    stored  a copied tensor, in its source dtype and layout ([out, in] for a matrix)
The manifest's shape is that of the cached tensor, so an in_out shape is the reverse of the
TensorSpec shape, which is always the stored orientation.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import NamedTuple, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.speculative.dspark_components.dspark_config import (
    get_dspark_sample_from_anchor,
    parse_dspark_draft_config,
)

FORMAT_VERSION = 1
MANIFEST_FILE = "manifest.json"
DRAFTER_FILE = "drafter.safetensors"
SHARED_FILE = "shared.safetensors"
EXL3_SUFFIXES = ("trellis", "suh", "svh", "mul1")


def expert_file(stage: int) -> str:
    return f"experts.stage{stage}.safetensors"


class CacheError(ValueError):
    """A draft, target or cache that cannot be used, with the reason."""


class DraftModel(NamedTuple):
    hidden_size: int
    vocab_size: int
    num_stages: int
    num_target_layers: int
    num_heads: int
    head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    q_head_norm: bool
    rms_norm_eps: float
    hc_mult: int
    hc_eps: float
    hc_sinkhorn_iters: int
    rope_dim: int
    rope_theta: float
    rope_scaling: Optional[dict]
    max_position_embeddings: int
    moe_intermediate_size: int
    num_routed_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool
    routed_scaling_factor: float
    swiglu_limit: Optional[float]
    markov_rank: int
    confidence_with_markov: bool
    window: int
    block_size: int
    mask_token_id: int


class TensorSpec(NamedTuple):
    file: str
    shape: tuple


def _require(*, config: dict, key: str):
    value = config.get(key)
    if value is None:
        raise CacheError(f"draft config has no {key}")
    return value


def read_draft_model(draft_dir) -> DraftModel:
    """The model numbers of the draft's config.json, refusing what the offline forward does not implement."""
    raw = json.loads((Path(draft_dir) / "config.json").read_text())
    # text_config fields are merged under the top-level ones, as serving's config does.
    text = raw.pop("text_config", None) or {}
    config = {**text, **raw}
    model_type = config.get("model_type")
    if model_type not in ("deepseek_v4", "deepseek_v41"):
        raise CacheError(f"not a DeepSeek V4 draft: model_type {model_type!r}")
    is_v41 = model_type == "deepseek_v41"
    try:
        dspark = parse_dspark_draft_config(draft_hf_config=config)
    except ValueError as e:
        raise CacheError(f"not a DeepSeek V4 DSPARK draft: {e}") from e

    if dspark.gamma is None:
        raise CacheError("not a DSPARK draft: no DSPARK block size")
    if dspark.target_layer_ids is None:
        raise CacheError("not a DSPARK draft: no target layer ids")
    if dspark.mask_token_id is None:
        raise CacheError("not a DSPARK draft: no mask token id")
    if not dspark.require_markov():
        raise CacheError("not a DSPARK draft: no Markov rank")

    if dspark.markov_head_type not in (None, "vanilla"):
        raise CacheError(f"unimplemented variant: markov_head_type {dspark.markov_head_type!r}")
    if not config.get("hc_pre_from_prev_sublayer", is_v41):
        raise CacheError("unimplemented variant: hyper-connections without the previous-sublayer lag")
    if not get_dspark_sample_from_anchor(config):
        raise CacheError("unimplemented variant: sample_from_anchor is off")
    if config.get("scoring_func", "sqrtsoftplus") != "sqrtsoftplus":
        raise CacheError(f"unimplemented variant: scoring_func {config['scoring_func']!r}")
    if config.get("topk_method", "noaux_tc") != "noaux_tc":
        raise CacheError(f"unimplemented variant: topk_method {config['topk_method']!r}")
    # V4.1 routes over all experts; V4 groups them, which only matters when groups are dropped.
    if not is_v41 and config.get("topk_group", 8) < config.get("n_group", 8):
        raise CacheError("unimplemented variant: grouped top-k that drops expert groups")
    if config.get("n_shared_experts", 1) != 1:
        raise CacheError(f"unimplemented variant: n_shared_experts {config['n_shared_experts']}")

    hidden_size = int(_require(config=config, key="hidden_size"))
    vocab_size = int(_require(config=config, key="vocab_size"))
    num_heads = int(_require(config=config, key="num_attention_heads"))
    head_dim = int(config.get("head_dim") or hidden_size // num_heads)
    o_groups = int(_require(config=config, key="o_groups"))
    if (num_heads * head_dim) % o_groups:
        raise CacheError(f"o_groups {o_groups} does not divide the attention output")
    if dspark.mask_token_id >= vocab_size:
        raise CacheError(f"mask token id {dspark.mask_token_id} is outside the vocabulary of {vocab_size}")

    rope_parameters = config.get("rope_parameters")
    rope_scaling = rope_parameters or config.get("rope_scaling")
    rope_theta = (rope_parameters or {}).get("rope_theta", config.get("rope_theta", 10000))
    with_markov = config.get("confidence_head_with_markov")
    swiglu_limit = config.get("swiglu_limit")
    return DraftModel(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_stages=len(dspark.target_layer_ids),
        num_target_layers=len(dspark.target_layer_ids),
        num_heads=num_heads,
        head_dim=head_dim,
        q_lora_rank=int(_require(config=config, key="q_lora_rank")),
        o_lora_rank=int(_require(config=config, key="o_lora_rank")),
        o_groups=o_groups,
        q_head_norm=bool(config.get("q_head_norm", not is_v41)),
        rms_norm_eps=float(_require(config=config, key="rms_norm_eps")),
        hc_mult=int(_require(config=config, key="hc_mult")),
        hc_eps=float(_require(config=config, key="hc_eps")),
        hc_sinkhorn_iters=int(_require(config=config, key="hc_sinkhorn_iters")),
        rope_dim=int(_require(config=config, key="qk_rope_head_dim")),
        rope_theta=float(rope_theta),
        rope_scaling=dict(rope_scaling) if rope_scaling else None,
        max_position_embeddings=int(_require(config=config, key="max_position_embeddings")),
        moe_intermediate_size=int(_require(config=config, key="moe_intermediate_size")),
        num_routed_experts=int(config.get("dspark_n_routed_experts") or _require(config=config, key="n_routed_experts")),
        num_experts_per_tok=int(config.get("dspark_num_experts_per_tok") or _require(config=config, key="num_experts_per_tok")),
        norm_topk_prob=bool(config.get("norm_topk_prob", True)),
        routed_scaling_factor=float(_require(config=config, key="routed_scaling_factor")),
        swiglu_limit=None if swiglu_limit is None else float(swiglu_limit),
        markov_rank=int(dspark.markov_rank),
        confidence_with_markov=True if with_markov is None else bool(with_markov),
        window=int(config.get("sliding_window") or _require(config=config, key="window_size")),
        block_size=int(dspark.gamma),
        mask_token_id=int(dspark.mask_token_id),
    )


def expected_tensors(model: DraftModel) -> dict:
    """Every tensor a cache of this model holds, by cache name."""
    hidden, vocab = model.hidden_size, model.vocab_size
    heads_dim = model.num_heads * model.head_dim
    mix = (2 + model.hc_mult) * model.hc_mult
    expert_shapes = {
        "gate_proj": (model.moe_intermediate_size, hidden),
        "down_proj": (hidden, model.moe_intermediate_size),
        "up_proj": (model.moe_intermediate_size, hidden),
    }
    drafter = {
        "stages.0.main_proj": (hidden, hidden * model.num_target_layers),
        "stages.0.main_norm.weight": (hidden,),
        f"stages.{model.num_stages - 1}.norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (vocab, model.markov_rank),
        "markov_head.markov_w2.weight": (vocab, model.markov_rank),
        # No bias: serving builds the V4 confidence head without one.
        "confidence_head.proj.weight": (1, hidden + (model.markov_rank if model.confidence_with_markov else 0)),
    }
    experts = {}
    for stage in range(model.num_stages):
        prefix = f"stages.{stage}."
        attn = prefix + "self_attn."
        drafter[attn + "attn_sink"] = (model.num_heads,)
        drafter[attn + "wkv"] = (model.head_dim, hidden)
        drafter[attn + "wq_a"] = (model.q_lora_rank, hidden)
        drafter[attn + "q_norm.weight"] = (model.q_lora_rank,)
        drafter[attn + "wq_b"] = (heads_dim, model.q_lora_rank)
        drafter[attn + "kv_norm.weight"] = (model.head_dim,)
        for group in range(model.o_groups):
            drafter[f"{attn}wo_a.slice.{group}"] = (model.o_lora_rank, heads_dim // model.o_groups)
        drafter[attn + "wo_b"] = (hidden, model.o_groups * model.o_lora_rank)
        drafter[prefix + "input_layernorm.weight"] = (hidden,)
        drafter[prefix + "post_attention_layernorm.weight"] = (hidden,)
        drafter[prefix + "mlp.gate.weight"] = (model.num_routed_experts, hidden)
        drafter[prefix + "mlp.gate.e_score_correction_bias"] = (model.num_routed_experts,)
        for part in ("attn", "ffn"):
            drafter[f"{prefix}hc_{part}_fn"] = (mix, model.hc_mult * hidden)
            drafter[f"{prefix}hc_{part}_base"] = (mix,)
            drafter[f"{prefix}hc_{part}_scale"] = (3,)
        for proj, shape in expert_shapes.items():
            drafter[f"{prefix}mlp.shared_experts.{proj}"] = shape
            for expert in range(model.num_routed_experts):
                experts[f"{prefix}mlp.experts.{expert}.{proj}"] = TensorSpec(file=expert_file(stage), shape=shape)
    specs = {name: TensorSpec(file=DRAFTER_FILE, shape=shape) for name, shape in drafter.items()}
    specs.update(experts)
    for name in ("embed_tokens", "lm_head"):
        specs[name] = TensorSpec(file=SHARED_FILE, shape=(vocab, hidden))
    return specs


def cache_name(source_name: str) -> Optional[str]:
    """The cache name of a draft checkpoint tensor, or None when serving skips it by rule.

    A copy of DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name, with the EXL3 suffix dropped.
    """
    if source_name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
        return None
    if "rotary_emb.inv_freq" in source_name or not source_name.startswith("mtp."):
        return None
    parts = source_name.split(".", 2)
    if len(parts) < 3:
        return None
    stage, rest = parts[1], parts[2]
    if rest.startswith("markov_head."):
        rest = rest.replace("markov_head.embed.", "markov_head.markov_w1.", 1)
        name = rest.replace("markov_head.head.", "markov_head.markov_w2.", 1)
    elif rest.startswith("confidence_head."):
        name = rest
    else:
        rest = rest.replace("attn.", "self_attn.", 1)
        rest = rest.replace("ffn.", "mlp.", 1)
        rest = rest.replace("attn_norm.", "input_layernorm.", 1)
        rest = rest.replace("ffn_norm.", "post_attention_layernorm.", 1)
        rest = rest.replace(".w1.", ".gate_proj.").replace(".w2.", ".down_proj.").replace(".w3.", ".up_proj.")
        rest = rest.replace(".gate.tid2eid", ".topk.tid2eid")
        if rest.endswith(".gate.bias_vl"):
            return None
        rest = rest.replace(".gate.bias", ".gate.e_score_correction_bias")
        name = f"stages.{stage}." + rest.replace(".scale", ".weight_scale_inv")
    base, _, suffix = name.rpartition(".")
    return base if suffix in EXL3_SUFFIXES else name


# The names the target loader maps to model.embed_tokens and lm_head, and those names themselves.
TARGET_PREFIXES = {
    "embed.": "embed_tokens",
    "model.embed_tokens.": "embed_tokens",
    "head.": "lm_head",
    "lm_head.": "lm_head",
}


class _Header(NamedTuple):
    path: Path
    shape: tuple


class _Source(NamedTuple):
    """One cache tensor and the source tensors it is made of, keyed by EXL3 suffix, or "" when copied."""

    name: str
    source_name: str
    file: str
    parts: dict
    unused: bool


class _Problems:
    def __init__(self):
        self.unexpected = []
        self.missing = []
        self.incomplete = []
        self.misshapen = []

    def check(self) -> None:
        kinds = (
            ("unexpected tensors", self.unexpected),
            ("missing tensors", self.missing),
            ("incomplete EXL3 groups", self.incomplete),
            ("wrongly shaped tensors", self.misshapen),
        )
        found = [f"{kind}: {', '.join(sorted(names))}" for kind, names in kinds if names]
        if found:
            raise CacheError("; ".join(found))


def _read_headers(paths) -> dict:
    headers = {}
    for path in paths:
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                headers[name] = _Header(path=path, shape=tuple(handle.get_slice(name).get_shape()))
    return headers


def _target_headers(target_dir: Path) -> dict:
    """The headers of the target's embedding and output head, opening only the shards that hold them."""
    index = target_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = {shard for name, shard in weight_map.items() if name.startswith(tuple(TARGET_PREFIXES))}
        paths = [target_dir / shard for shard in sorted(shards)]
    else:
        paths = sorted(target_dir.glob("*.safetensors"))
    headers = _read_headers(paths)
    return {name: header for name, header in headers.items() if name.startswith(tuple(TARGET_PREFIXES))}


def _group(headers: dict) -> dict:
    """{source name: {suffix: header}}: an EXL3 group under its base, any other tensor under ""."""
    groups = {}
    for source, header in headers.items():
        base, _, suffix = source.rpartition(".")
        if suffix in EXL3_SUFFIXES:
            groups.setdefault(base, {})[suffix] = header
        else:
            groups.setdefault(source, {})[""] = header
    return groups


def _has_shape(*, parts: dict, shape: tuple) -> bool:
    """Whether the source tensors hold a tensor of this stored ([out, in]) shape."""
    if "" in parts:
        return parts[""].shape == shape
    if len(shape) != 2:
        return False
    out_features, in_features = shape
    trellis = parts["trellis"].shape
    return (
        len(trellis) == 3
        and (trellis[0] * 16, trellis[1] * 16) == (in_features, out_features)
        and parts["suh"].shape == (in_features,)
        and parts["svh"].shape == (out_features,)
        and math.prod(parts["mul1"].shape) == 1
    )


def _place(*, name: str, source_name: str, parts: dict, specs: dict, placed: dict, problems: _Problems) -> None:
    if name not in specs or name in placed:
        problems.unexpected.append(source_name)
        return
    spec = specs[name]
    placed[name] = _Source(name=name, source_name=source_name, file=spec.file, parts=parts, unused=False)
    if "" not in parts and set(parts) != set(EXL3_SUFFIXES):
        absent = ", ".join(s for s in EXL3_SUFFIXES if s not in parts)
        problems.incomplete.append(f"{source_name} (no {absent})")
    elif "" in parts and len(parts) > 1:
        problems.unexpected.append(source_name)
    elif not _has_shape(parts=parts, shape=spec.shape):
        problems.misshapen.append(source_name)


def _place_sources(*, draft_dir: Path, target_dir: Path, specs: dict) -> list:
    """Every tensor of the cache with its sources; refuses all that is unplaceable or absent."""
    placed, problems = {}, _Problems()
    served, skipped = {}, {}
    for source, header in _read_headers(sorted(draft_dir.glob("*.safetensors"))).items():
        (skipped if cache_name(source) is None else served)[source] = header
    for source_name, parts in _group(served).items():
        suffix = next(iter(parts))
        # Never None for a served source; the fallback only narrows the type.
        name = cache_name(f"{source_name}.{suffix}" if suffix else source_name) or source_name
        # The shared tensors come from the target only.
        if name in ("embed_tokens", "lm_head"):
            problems.unexpected.append(source_name)
            continue
        _place(name=name, source_name=source_name, parts=parts, specs=specs, placed=placed, problems=problems)
    for source_name, parts in _group(_target_headers(target_dir)).items():
        prefix = next(p for p in TARGET_PREFIXES if f"{source_name}.".startswith(p))
        rest = f"{source_name}."[len(prefix) :]
        # Only the weight itself: "<prefix>weight", or the EXL3 group "<prefix without dot>".
        name = TARGET_PREFIXES[prefix] if rest == ("weight." if "" in parts else "") else source_name
        _place(name=name, source_name=source_name, parts=parts, specs=specs, placed=placed, problems=problems)
    problems.missing.extend(name for name in specs if name not in placed)
    problems.check()
    for source, header in skipped.items():
        placed[source] = _Source(name=source, source_name=source, file=DRAFTER_FILE, parts={"": header}, unused=True)
    return list(placed.values())


def _read_tensor(*, path: Path, name: str) -> torch.Tensor:
    with safe_open(path, framework="pt") as handle:
        # A copy, so no tensor keeps the source file mapped or shares storage with another.
        return handle.get_tensor(name).clone()


def _materialize(*, source: _Source, decode) -> torch.Tensor:
    if "" in source.parts:
        return _read_tensor(path=source.parts[""].path, name=source.source_name)
    group = {
        suffix: _read_tensor(path=header.path, name=f"{source.source_name}.{suffix}")
        for suffix, header in source.parts.items()
    }
    return decode(**group).cpu().contiguous()


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def check_outside(*, out: Path, sources: tuple) -> None:
    """Refuse an output path at or inside one of the sources, symlinks resolved."""
    resolved = out.resolve()
    for source in sources:
        if resolved.is_relative_to(source.resolve()):
            raise CacheError(f"--out {out} is inside the source directory {source}")


def check_out(*, out: Path, sources: tuple) -> None:
    """check_outside, and refuse a path or symlink that already exists."""
    check_outside(out=out, sources=sources)
    if out.exists() or out.is_symlink():
        raise CacheError(f"--out {out} already exists")


def _config_sha256(directory: Path) -> str:
    return hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()


def build_cache(*, draft_dir, target_dir, out, decode) -> Path:
    """Write the dense cache of a draft and its target to the new directory out."""
    draft_dir, target_dir, out = Path(draft_dir), Path(target_dir), Path(out)
    check_out(out=out, sources=(draft_dir, target_dir))
    model = read_draft_model(draft_dir)
    sources = _place_sources(draft_dir=draft_dir, target_dir=target_dir, specs=expected_tensors(model))
    manifest = {
        "format_version": FORMAT_VERSION,
        "draft_dir": str(draft_dir.resolve()),
        "target_dir": str(target_dir.resolve()),
        "draft_config_sha256": _config_sha256(draft_dir),
        "target_config_sha256": _config_sha256(target_dir),
        "model": model._asdict(),
        "files": {},
        "tensors": {},
    }

    out.mkdir(parents=True)
    # One file at a time, so host memory holds one stage of routed experts.
    for file in sorted({source.file for source in sources}):
        tensors = {}
        for source in sources:
            if source.file != file:
                continue
            tensor = _materialize(source=source, decode=decode)
            tensors[source.name] = tensor
            manifest["tensors"][source.name] = {
                "source_name": source.source_name,
                "file": file,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "layout": "stored" if "" in source.parts else "in_out",
                "sha256": tensor_sha256(tensor),
                "unused_by_serving": source.unused,
            }
        save_file(tensors, out / file)
        manifest["files"][file] = (out / file).stat().st_size

    partial = out / (MANIFEST_FILE + ".partial")
    partial.write_text(json.dumps(manifest, indent=1))
    os.replace(partial, out / MANIFEST_FILE)
    return out


class DenseCache:
    """An open cache. Its tensors are memory-mapped views of the cache files: read them, never write them."""

    def __init__(self, *, path: Path, manifest: dict, manifest_sha256: str):
        self.path = path
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha256
        self.model = DraftModel(**manifest["model"])
        # Opening a handle reads the file's header only.
        self._handles = {file: safe_open(path / file, framework="pt") for file in manifest["files"]}

    def names(self) -> list:
        return list(self.manifest["tensors"])

    def tensor(self, name: str) -> torch.Tensor:
        return self._handles[self.manifest["tensors"][name]["file"]].get_tensor(name)

    def layout(self, name: str) -> str:
        return self.manifest["tensors"][name]["layout"]


def _check_files(*, path: Path, files: dict) -> None:
    present = {entry.name for entry in path.iterdir()} - {MANIFEST_FILE}
    if missing := sorted(set(files) - present):
        raise CacheError(f"cache {path} has a missing file: {', '.join(missing)}")
    if extra := sorted(present - set(files)):
        raise CacheError(f"cache {path} has an extra file: {', '.join(extra)}")
    for file, size in files.items():
        actual = (path / file).stat().st_size
        if actual != size:
            raise CacheError(f"cache file {file} has a wrong size: {actual} bytes, the manifest says {size}")


def open_cache(path, *, check_digests: bool = False) -> DenseCache:
    """Open the cache at path; check_digests reads every tensor and compares it with the manifest."""
    path = Path(path)
    try:
        raw = (path / MANIFEST_FILE).read_bytes()
    except FileNotFoundError:
        raise CacheError(f"{path} is not a cache: it has no {MANIFEST_FILE}") from None
    manifest = json.loads(raw)
    version = manifest.get("format_version")
    if version != FORMAT_VERSION:
        raise CacheError(f"cache {path} has format_version {version}, this loader reads {FORMAT_VERSION}")
    _check_files(path=path, files=manifest["files"])
    cache = DenseCache(path=path, manifest=manifest, manifest_sha256=hashlib.sha256(raw).hexdigest())
    if check_digests:
        for name, entry in manifest["tensors"].items():
            if tensor_sha256(cache.tensor(name)) != entry["sha256"]:
                raise CacheError(f"tensor {name} in {entry['file']} does not match its digest")
    return cache


def check_source_draft(*, draft_dir: Path, cache: DenseCache) -> None:
    """Refuse a draft directory that is not the one the cache was decoded from.

    The values of an EXL3 group are not compared: the cache holds only their decoded form.
    """
    draft_dir, manifest = Path(draft_dir), cache.manifest
    if str(draft_dir.resolve()) != manifest["draft_dir"]:
        raise CacheError(f"{draft_dir} is not the draft_dir of the cache, {manifest['draft_dir']}")
    if _config_sha256(draft_dir) != manifest["draft_config_sha256"]:
        raise CacheError(f"{draft_dir}/config.json does not match the cache's draft_config_sha256")

    # The embedding and output head come from the target.
    entries = {e["source_name"]: (name, e) for name, e in manifest["tensors"].items() if e["file"] != SHARED_FILE}
    unused = {source_name for source_name, (_, entry) in entries.items() if entry["unused_by_serving"]}
    headers = _read_headers(sorted(draft_dir.glob("*.safetensors")))
    groups = _group({source: header for source, header in headers.items() if source not in unused})
    groups.update({source: {"": header} for source, header in headers.items() if source in unused})

    specs, problems, other_form = expected_tensors(cache.model), _Problems(), []
    problems.unexpected.extend(source for source in groups if source not in entries)
    for source_name, (name, entry) in entries.items():
        parts = groups.get(source_name)
        if parts is None:
            problems.missing.append(source_name)
        elif ("" in parts) != (entry["layout"] == "stored"):
            other_form.append(source_name)
        elif "" in parts and len(parts) > 1:
            problems.unexpected.append(source_name)
        elif "" not in parts and set(parts) != set(EXL3_SUFFIXES):
            absent = ", ".join(s for s in EXL3_SUFFIXES if s not in parts)
            problems.incomplete.append(f"{source_name} (no {absent})")
        elif not _has_shape(parts=parts, shape=specs[name].shape if name in specs else tuple(entry["shape"])):
            problems.misshapen.append(source_name)
    if other_form:
        raise CacheError(f"tensors stored in another form: {', '.join(sorted(other_form))}")
    problems.check()

    for source_name, (_, entry) in entries.items():
        if entry["layout"] != "stored":
            continue
        tensor = _read_tensor(path=groups[source_name][""].path, name=source_name)
        if tensor_sha256(tensor) != entry["sha256"]:
            raise CacheError(f"tensor {source_name} in {draft_dir} does not match the cache's digest")



def _decode_on_gpu(*, trellis, suh, svh, mul1) -> torch.Tensor:
    from sglang.srt.layers.quantization.exl3.ops import Exl3Tensors, exl3_dense_weight

    # Serving reads every group with the mul1 codebook, whatever the stored mul1 tensor holds.
    group = Exl3Tensors(trellis=trellis.cuda(), suh=suh.cuda(), svh=svh.cuda(), mul1=True)
    return exl3_dense_weight(group)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Decode a DSPARK draft and its target into a dense cache.")
    parser.add_argument("--draft-dir", required=True, type=Path)
    parser.add_argument("--target-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        build_cache(draft_dir=args.draft_dir, target_dir=args.target_dir, out=args.out, decode=_decode_on_gpu)
    except CacheError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

