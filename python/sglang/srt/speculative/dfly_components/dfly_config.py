from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple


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
        raise NotImplementedError("DFlySpec.from_config")


def check_against_target(spec: DFlySpec, target_hf_text_config: Any) -> None:
    """Raise ``ValueError`` naming the field when the drafter does not fit."""
    raise NotImplementedError("check_against_target")
