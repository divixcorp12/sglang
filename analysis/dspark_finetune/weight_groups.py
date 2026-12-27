"""The weight group of every non-routed drafter tensor, by cache name.

`--train` chooses among GROUPS. The group `fixed` cannot be chosen, and routed experts are in no group.
"""

import re

from dense_cache import DraftModel, expected_tensors, expert_file
from offline_drafter import OfflineDrafter
from torch import nn

GROUPS = ("plain", "main_proj", "attention", "shared_experts")

# Every name is spelled out, so that a tensor added to the draft raises instead of being trained as `plain`.
_RULES = {
    "plain": (
        r"stages\.0\.main_norm\.weight",
        r"stages\.\d+\.norm\.weight",
        r"stages\.\d+\.self_attn\.(attn_sink|q_norm\.weight|kv_norm\.weight)",
        r"stages\.\d+\.(input_layernorm|post_attention_layernorm)\.weight",
        r"stages\.\d+\.hc_(attn|ffn)_(fn|base|scale)",
        r"stages\.\d+\.mlp\.gate\.weight",
        r"markov_head\.markov_w[12]\.weight",
        r"confidence_head\.proj\.weight",
    ),
    "main_proj": (r"stages\.0\.main_proj",),
    "attention": (r"stages\.\d+\.self_attn\.(wkv|wq_a|wq_b|wo_a\.slice\.\d+|wo_b)",),
    "shared_experts": (r"stages\.\d+\.mlp\.shared_experts\.(gate_proj|down_proj|up_proj)",),
    "fixed": (r"stages\.\d+\.mlp\.gate\.e_score_correction_bias", r"embed_tokens", r"lm_head"),
}


def group_of(name: str) -> str:
    for group, patterns in _RULES.items():
        if any(re.fullmatch(pattern, name) for pattern in patterns):
            return group
    raise ValueError(f"no weight group for tensor {name}")


def _ordered(groups) -> tuple[str, ...]:
    unknown = [group for group in groups if group not in GROUPS]
    if unknown or not groups or len(set(groups)) != len(groups):
        raise ValueError(f"weight groups must be distinct names from {', '.join(GROUPS)}, got {list(groups)}")
    return tuple(group for group in GROUPS if group in groups)


def parse_groups(text: str) -> tuple[str, ...]:
    return _ordered(text.split(","))


def group_names(*, model: DraftModel, groups) -> list[str]:
    chosen = _ordered(groups)
    routed_files = {expert_file(stage) for stage in range(model.num_stages)}
    return [
        name
        for name, spec in expected_tensors(model).items()
        if spec.file not in routed_files and group_of(name) in chosen
    ]


def choose_groups(*, drafter: OfflineDrafter, groups) -> dict[str, nn.Parameter]:
    """Freeze every trainable tensor outside the groups and return the others."""
    names = set(group_names(model=drafter.model, groups=groups))
    chosen = {}
    for name, value in drafter.trainable_tensors().items():
        if name in names:
            chosen[name] = value
        else:
            value.requires_grad_(False)
    return chosen
