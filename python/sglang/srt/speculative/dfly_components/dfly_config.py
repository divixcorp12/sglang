from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple

# The checkpoint's text_config repeats the target's expert counts, which are
# wrong for the draft layers.
_DRAFT_NUM_EXPERTS = 128
_DRAFT_NUM_EXPERTS_PER_TOK = 3

_BLOCK_SIZE_RANGE = range(2, 17)

_SUPPORTED_MODES = (
    ("causal_block", False),
    ("mtp_fusion", "slot0"),
    ("attentive_source_layer", -1),
    ("attentive_block_keys", True),
    ("attentive_block_mode", "gated"),
    ("attentive_block_kv_in", "hidden_embed"),
)

# (DFlySpec field, target text_config field)
_SHARED_GEOMETRY = (
    ("hidden_size", "hidden_size"),
    ("num_attention_heads", "num_attention_heads"),
    # The draft's head is the target's cached latent; the target's own head_dim
    # attribute does not necessarily mean that width.
    ("head_dim", "kv_lora_rank"),
    ("qk_rope_head_dim", "qk_rope_head_dim"),
    ("q_lora_rank", "q_lora_rank"),
    ("o_groups", "o_groups"),
    ("o_lora_rank", "o_lora_rank"),
    ("hc_mult", "hc_mult"),
    ("vocab_size", "vocab_size"),
    ("moe_intermediate_size", "moe_intermediate_size"),
    ("window_size", "sliding_window"),
    ("index_topk", "index_topk"),
)


def _entry(section: Mapping[str, Any], section_name: str, key: str) -> Any:
    if key not in section:
        raise ValueError(f"DFLY draft {section_name} has no {key}")
    return section[key]


@dataclass(frozen=True, kw_only=True)
class DFlySpec:
    block_size: int
    causal_block: bool
    target_kv_layers: Tuple[int, ...]
    target_index_layers: Tuple[int, ...]
    index_topk: int
    window_size: int
    mask_token_id: int
    rope_theta: float
    rope_original_seq_len: int
    rope_factor: float
    rope_beta_fast: float
    rope_beta_slow: float
    mtp_fusion: str
    hidden_correction_intermediate_size: int
    attentive_source_layer: int
    attentive_block_keys: bool
    attentive_block_mode: str
    attentive_block_kv_in: str
    max_block_slots: int
    dense_dtype: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    head_dim: int
    qk_rope_head_dim: int
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    rms_norm_eps: float
    vocab_size: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    swiglu_limit: float

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> DFlySpec:
        """Parse a draft checkpoint's ``config.json`` contents."""
        dfly = _entry(config, "config", "dfly_config")
        text = _entry(config, "config", "text_config")
        rope = _entry(dfly, "dfly_config", "rope")
        correction = _entry(dfly, "dfly_config", "hidden_correction")
        attentive = _entry(dfly, "dfly_config", "attentive_correction")

        def draft(key: str) -> Any:
            return _entry(dfly, "dfly_config", key)

        def geometry(key: str) -> Any:
            return _entry(text, "text_config", key)

        def rope_entry(key: str) -> Any:
            return _entry(rope, "dfly_config.rope", key)

        def attentive_entry(key: str) -> Any:
            return _entry(attentive, "dfly_config.attentive_correction", key)

        return cls(
            block_size=draft("block_size"),
            causal_block=draft("causal_block"),
            target_kv_layers=tuple(draft("target_kv_layers")),
            target_index_layers=tuple(draft("target_index_layers")),
            index_topk=draft("index_topk"),
            window_size=geometry("sliding_window"),
            mask_token_id=draft("mask_token_id"),
            rope_theta=rope_entry("theta"),
            rope_original_seq_len=rope_entry("original_seq_len"),
            rope_factor=rope_entry("factor"),
            rope_beta_fast=rope_entry("beta_fast"),
            rope_beta_slow=rope_entry("beta_slow"),
            mtp_fusion=draft("mtp_fusion"),
            hidden_correction_intermediate_size=_entry(
                correction, "dfly_config.hidden_correction", "intermediate_size"
            ),
            attentive_source_layer=attentive_entry("source_layer"),
            attentive_block_keys=attentive_entry("block_keys"),
            attentive_block_mode=attentive_entry("block_mode"),
            attentive_block_kv_in=attentive_entry("block_kv_in"),
            max_block_slots=attentive_entry("max_block_slots"),
            dense_dtype=draft("dense_dtype"),
            num_layers=geometry("num_nextn_predict_layers"),
            hidden_size=geometry("hidden_size"),
            num_attention_heads=geometry("num_attention_heads"),
            head_dim=geometry("head_dim"),
            qk_rope_head_dim=geometry("qk_rope_head_dim"),
            q_lora_rank=geometry("q_lora_rank"),
            o_groups=geometry("o_groups"),
            o_lora_rank=geometry("o_lora_rank"),
            hc_mult=geometry("hc_mult"),
            hc_sinkhorn_iters=geometry("hc_sinkhorn_iters"),
            hc_eps=geometry("hc_eps"),
            rms_norm_eps=geometry("rms_norm_eps"),
            vocab_size=geometry("vocab_size"),
            moe_intermediate_size=geometry("moe_intermediate_size"),
            num_experts=_DRAFT_NUM_EXPERTS,
            num_experts_per_tok=_DRAFT_NUM_EXPERTS_PER_TOK,
            routed_scaling_factor=geometry("routed_scaling_factor"),
            swiglu_limit=geometry("swiglu_limit"),
        )


def _check_draft_modes(spec: DFlySpec) -> None:
    for field, supported in _SUPPORTED_MODES:
        value = getattr(spec, field)
        if value != supported:
            raise ValueError(f"DFLY needs {field}={supported!r}, got {value!r}")
    if spec.block_size not in _BLOCK_SIZE_RANGE:
        raise ValueError(f"DFLY needs block_size in 2..16, got {spec.block_size}")
    if spec.block_size > spec.max_block_slots:
        raise ValueError(
            f"DFLY block_size {spec.block_size} exceeds "
            f"max_block_slots {spec.max_block_slots}"
        )


def _target_value(target_hf_text_config: Any, field: str) -> Any:
    value = getattr(target_hf_text_config, field, None)
    if value is None:
        raise ValueError(f"DFLY target config has no {field}")
    return value


def _check_geometry(spec: DFlySpec, target_hf_text_config: Any) -> None:
    for field, target_field in _SHARED_GEOMETRY:
        value = getattr(spec, field)
        target_value = _target_value(target_hf_text_config, target_field)
        if value != target_value:
            raise ValueError(
                f"DFLY draft {field}={value} does not match "
                f"the target's {target_field}={target_value}"
            )


def _check_paired_layers(spec: DFlySpec, target_hf_text_config: Any) -> None:
    layers = spec.target_index_layers
    if spec.target_kv_layers != layers:
        raise ValueError(
            f"DFLY needs target_kv_layers {spec.target_kv_layers} to equal "
            f"target_index_layers {layers}"
        )
    if len(layers) != spec.num_layers:
        raise ValueError(
            f"DFLY needs one of target_index_layers {layers} for each of "
            f"the {spec.num_layers} draft layers"
        )

    num_target_layers = _target_value(target_hf_text_config, "num_hidden_layers")
    compress_ratios = _target_value(target_hf_text_config, "compress_ratios")
    index_sources = _target_value(target_hf_text_config, "index_source_layer_ids")
    for layer in layers:
        if not 0 <= layer < min(num_target_layers, len(compress_ratios)):
            raise ValueError(
                f"DFLY target_index_layers: layer {layer} is not one of the "
                f"target's {num_target_layers} layers"
            )
        if compress_ratios[layer] != 1:
            raise ValueError(
                f"DFLY target_index_layers: layer {layer} has compress_ratios "
                f"{compress_ratios[layer]}, not 1"
            )
        if layer not in index_sources:
            raise ValueError(
                f"DFLY target_index_layers: layer {layer} is not in the target's "
                f"index_source_layer_ids"
            )



def check_against_target(spec: DFlySpec, target_hf_text_config: Any) -> None:
    """Raise ``ValueError`` naming the field when the drafter does not fit."""
    _check_draft_modes(spec)
    _check_geometry(spec, target_hf_text_config)
    _check_paired_layers(spec, target_hf_text_config)
