"""The dense weight cache of a DeepSeek V4 DSPARK draft: format, draft config and tensor names.

A cache is a directory; one without its manifest is not a cache.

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
    tensors               {cache name: {source_name, file, shape, dtype, layout, sha256}};
                          unused_by_serving is true on a tensor the serving loader skips,
                          which is cached under its source name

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

import json
from pathlib import Path
from typing import NamedTuple, Optional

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
        "confidence_head.proj.weight": (1, hidden + (model.markov_rank if model.confidence_with_markov else 0)),
        "confidence_head.proj.bias": (1,),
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
