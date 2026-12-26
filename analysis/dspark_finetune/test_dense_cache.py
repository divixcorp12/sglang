"""The dense cache's draft config, expected tensors and names."""

from types import SimpleNamespace

import pytest
from dense_cache import (
    DRAFTER_FILE,
    CacheError,
    cache_name,
    expected_tensors,
    expert_file,
    read_draft_model,
)
from fake_draft import fake_decode, write_draft_and_target
from safetensors.torch import load_file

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
