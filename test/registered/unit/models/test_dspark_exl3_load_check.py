"""The tensors a V4 DSPARK draft stored as EXL3 must hold (CPU, no kernels).

The model is a small module tree whose EXL3 parameters come from the real linear and expert methods, and the
directory is the synthetic draft of ``fake_draft.write_draft_and_target``.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from sglang.srt.layers.quantization.exl3 import (
    Exl3Config,
    Exl3LinearMethod,
    Exl3MoEMethod,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
    _dspark_checkpoint_name,
    _dspark_exl3_expected_entries,
    _dspark_exl3_passes_over,
)
from sglang.srt.models.dspark import DSparkConfidenceHead
from sglang.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "analysis" / "dspark_finetune"))

from fake_draft import TEXT_CONFIG, TOP_CONFIG, write_draft_and_target  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CFG = {"quant_method": "exl3", "version": "1.4.2", "bits": 3.02, "head_bits": 6, "codebook": "mul1"}
_HIDDEN = TEXT_CONFIG["hidden_size"]
_INTER = TEXT_CONFIG["moe_intermediate_size"]
_VOCAB = TEXT_CONFIG["vocab_size"]
_RANK = TOP_CONFIG["dspark_markov_rank"]
_STAGES = len(TOP_CONFIG["dspark_target_layer_ids"])
_ROUTED = TOP_CONFIG["dspark_n_routed_experts"]


def _holder(**params):
    module = nn.Module()
    for name, shape in params.items():
        module.register_parameter(name, nn.Parameter(torch.zeros(shape), requires_grad=False))
    return module


def _linear(in_features, *out_parts):
    layer = nn.Module()
    method = Exl3LinearMethod(Exl3Config.from_config(_CFG))
    method.create_weights(layer, in_features, list(out_parts), in_features, sum(out_parts), torch.bfloat16)
    return layer


def _experts(num_experts):
    layer = nn.Module()
    method = Exl3MoEMethod(Exl3Config.from_config(_CFG), streamed=False, draft=True)
    method.create_weights(layer, num_experts, _HIDDEN, _INTER, torch.bfloat16)
    return layer


def _stage(stage_id, num_fused):
    heads = TEXT_CONFIG["num_attention_heads"]
    head_dim, q_rank, o_rank = (TEXT_CONFIG[key] for key in ("head_dim", "q_lora_rank", "o_lora_rank"))
    o_groups, hc_mult = TEXT_CONFIG["o_groups"], TEXT_CONFIG["hc_mult"]
    mix = (2 + hc_mult) * hc_mult
    stage = nn.Module()
    stage.self_attn = _holder(attn_sink=(heads,))
    stage.self_attn.q_norm = _holder(weight=(q_rank,))
    stage.self_attn.kv_norm = _holder(weight=(head_dim,))
    stage.self_attn.wkv = _linear(_HIDDEN, head_dim)
    stage.self_attn.wq_a = _linear(_HIDDEN, q_rank)
    stage.self_attn.wq_b = _linear(q_rank, heads * head_dim)
    stage.self_attn.wo_a = _holder(weight=(o_groups * o_rank, heads * head_dim // o_groups))
    stage.self_attn.wo_b = _linear(o_groups * o_rank, _HIDDEN)
    stage.input_layernorm = _holder(weight=(_HIDDEN,))
    stage.post_attention_layernorm = _holder(weight=(_HIDDEN,))
    for part in ("attn", "ffn"):
        stage.register_parameter(f"hc_{part}_fn", nn.Parameter(torch.zeros(mix, hc_mult * _HIDDEN)))
        stage.register_parameter(f"hc_{part}_base", nn.Parameter(torch.zeros(mix)))
        stage.register_parameter(f"hc_{part}_scale", nn.Parameter(torch.zeros(3)))
    stage.mlp = nn.Module()
    stage.mlp.gate = _holder(weight=(_ROUTED, _HIDDEN), e_score_correction_bias=(_ROUTED,))
    stage.mlp.experts = _experts(_ROUTED + num_fused)
    if not num_fused:
        stage.mlp.shared_experts = nn.Module()
        stage.mlp.shared_experts.gate_up_proj = _linear(_HIDDEN, _INTER, _INTER)
        stage.mlp.shared_experts.down_proj = _linear(_INTER, _HIDDEN)
    if stage_id == 0:
        stage.main_proj = _linear(_HIDDEN * _STAGES, _HIDDEN)
        stage.main_norm = _holder(weight=(_HIDDEN,))
    if stage_id == _STAGES - 1:
        stage.norm = _holder(weight=(_HIDDEN,))
    return stage


def _model(*, num_fused=0, head=True):
    model = nn.Module()
    model.config = SimpleNamespace(
        n_routed_experts=TEXT_CONFIG["n_routed_experts"],
        dspark_n_routed_experts=_ROUTED,
        o_groups=TEXT_CONFIG["o_groups"],
    )
    model.num_stages = _STAGES
    model.num_fused_shared_experts = num_fused
    model.stages = nn.ModuleList([_stage(stage_id, num_fused) for stage_id in range(_STAGES)])
    model.markov_head = nn.Module()
    model.markov_head.markov_w1 = VocabParallelEmbedding(_VOCAB, _RANK, enable_tp=False)
    model.markov_head.markov_w2 = nn.Linear(_RANK, _VOCAB, bias=False)
    model.confidence_head = (
        DSparkConfidenceHead(hidden_size=_HIDDEN, markov_rank=_RANK, bias=False) if head else None
    )
    model.embed_tokens = _holder(weight=(_VOCAB, _HIDDEN))
    model.lm_head = _linear(_HIDDEN, _VOCAB)
    return model


@pytest.fixture(scope="module")
def draft(tmp_path_factory):
    draft_dir, _ = write_draft_and_target(tmp_path_factory.mktemp("draft"))
    return load_file(draft_dir / "model.safetensors")


@pytest.mark.parametrize("num_fused", [0, 1])
@pytest.mark.parametrize("head", [True, False])
def test_entries_are_the_directory_minus_the_passed_over_names(draft, num_fused, head):
    model = _model(num_fused=num_fused, head=head)
    entries = _dspark_exl3_expected_entries(model)

    passed_over = {name for name in draft if _dspark_exl3_passes_over(model, name)}
    skipped = {f"mtp.{stage}.ffn.gate.bias_vl" for stage in range(_STAGES)}
    if not head:
        skipped.add(f"mtp.{_STAGES - 1}.confidence_head.proj.weight")
    assert passed_over == skipped
    assert set(entries) == set(draft) - skipped

    for name, entry in entries.items():
        found = draft[name].shape
        assert entry.name == name
        assert len(entry.shape) == len(found), (name, entry.shape, found)
        assert all(want is None or want == have for want, have in zip(entry.shape, found)), (name, entry.shape, found)


@pytest.mark.parametrize("num_fused", [0, 1])
def test_entries_say_where_each_tensor_goes(num_fused):
    entries = _dspark_exl3_expected_entries(_model(num_fused=num_fused))

    routed = {e.expert_id for name, e in entries.items() if ".ffn.experts." in name}
    assert routed == set(range(_ROUTED))

    up = entries["mtp.1.ffn.shared_experts.w3.trellis"]
    if num_fused:
        # The fused slot is addressed by the id the loader passes today: the text config's routed count.
        assert up[1:4] == ("stages.1.mlp.experts.w13_trellis", "w3", TEXT_CONFIG["n_routed_experts"])
    else:
        assert up[1:4] == ("stages.1.mlp.shared_experts.gate_up_proj.trellis", 1, None)
    assert entries["mtp.0.ffn.experts.3.w2.suh"][1:4] == ("stages.0.mlp.experts.w2_suh", "w2", 3)
    assert entries["mtp.2.attn.wo_a.slice.1.svh"].param_name == "stages.2.self_attn.wo_a.weight"


def test_reverse_name_undoes_the_forward_name(draft):
    model = _model()
    for name in draft:
        mapped = DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name(model, name)
        if mapped is not None:
            assert _dspark_checkpoint_name(model, mapped) == name


@pytest.mark.parametrize(
    "name, passed",
    [
        ("embed.weight", True),
        ("lm_head.trellis", True),
        ("mtp.0.attn.rotary_emb.inv_freq", True),
        ("mtp.0.confidence_head.proj.weight", False),
        ("norm.weight", False),
        ("mtp.0.attn.bogus.weight", False),
    ],
)
def test_only_listed_names_are_passed_over(name, passed):
    assert _dspark_exl3_passes_over(_model(head=False), name) is passed


def test_a_parameter_no_checkpoint_name_maps_to_is_an_error():
    model = _model()
    model.stray = _holder(weight=(2,))
    with pytest.raises(ValueError, match="stray.weight"):
        _dspark_exl3_expected_entries(model)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
