"""The tensors a V4 DSPARK draft stored as EXL3 must hold (CPU, no kernels).

The model is a small module tree whose EXL3 parameters come from the real linear and expert methods, and the
directory is the synthetic draft of ``fake_draft.write_draft_and_target``.
"""

import re
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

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
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.srt.models import deepseek_v4_exl3_weights as exl3_weights
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
    _dspark_checkpoint_name,
    _dspark_exl3_expected_entries,
    _dspark_exl3_passes_over,
)
from sglang.srt.models.dspark import DSparkConfidenceHead
from sglang.test.ci.ci_register import register_cpu_ci

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "analysis" / "dspark_finetune"))

from fake_draft import (  # noqa: E402
    TEXT_CONFIG,
    TOP_CONFIG,
    fake_decode,
    write_draft_and_target,
)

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


def _experts(num_experts, cpu_draft):
    layer = nn.Module()
    method = Exl3MoEMethod(
        Exl3Config.from_config(_CFG), streamed=False, draft=True, cpu_draft=cpu_draft
    )
    method.create_weights(layer, num_experts, _HIDDEN, _INTER, torch.bfloat16)
    return layer


def _stage(stage_id, num_fused, cpu_draft):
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
    stage.mlp.experts = _experts(_ROUTED + num_fused, cpu_draft)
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


def _model(*, num_fused=0, head=True, cpu_draft=False):
    model = nn.Module()
    model.config = SimpleNamespace(
        n_routed_experts=TEXT_CONFIG["n_routed_experts"],
        dspark_n_routed_experts=_ROUTED,
        o_groups=TEXT_CONFIG["o_groups"],
    )
    model.num_stages = _STAGES
    model.num_fused_shared_experts = num_fused
    model.stages = nn.ModuleList([_stage(stage_id, num_fused, cpu_draft) for stage_id in range(_STAGES)])
    model.markov_head = nn.Module()
    model.markov_head.markov_w1 = VocabParallelEmbedding(_VOCAB, _RANK, enable_tp=False)
    model.markov_head.markov_w2 = nn.Linear(_RANK, _VOCAB, bias=False)
    model.confidence_head = (
        DSparkConfidenceHead(hidden_size=_HIDDEN, markov_rank=_RANK, bias=False) if head else None
    )
    model.embed_tokens = _holder(weight=(_VOCAB, _HIDDEN))
    model.lm_head = _linear(_HIDDEN, _VOCAB)
    model.quant_config = SimpleNamespace(get_name=lambda: "exl3")
    for method in ("_remap_dspark_weight_name", "_assert_confidence_head_loaded"):
        setattr(model, method, MethodType(getattr(DeepseekV4ForCausalLMDSpark, method), model))
    return model


def _record_loads(model):
    """Every loader call as (parameter, tensor, positional rest, keywords); the real loaders still run."""
    calls = []
    for name, param in model.named_parameters():
        inner = getattr(param, "weight_loader", default_weight_loader)

        def record(target, tensor, *args, _name=name, _inner=inner, **kwargs):
            calls.append((_name, tensor, args, kwargs))
            return _inner(target, tensor, *args, **kwargs)

        param.weight_loader = record
    return calls


def _decode(t):
    return fake_decode(trellis=t.trellis, suh=t.suh, svh=t.svh, mul1=t.mul1)


def _load(model, weights):
    with patch.object(exl3_weights, "dense_on_device", _decode):
        DeepseekV4ForCausalLMDSpark.load_weights(model, iter(weights.items()))


def _refusal(weights, **model_kwargs):
    """The message of the refused load, and the tensors that reached a loader."""
    model = _model(**model_kwargs)
    calls = _record_loads(model)
    with pytest.raises(ValueError) as error:
        _load(model, weights)
    return str(error.value), [call[1] for call in calls]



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


@pytest.mark.parametrize("cpu_draft", [False, True])
@pytest.mark.parametrize("head", [True, False])
def test_complete_draft_fills_every_parameter(draft, head, cpu_draft):
    model = _model(head=head, cpu_draft=cpu_draft)
    _load(model, draft)

    for name, entry in _dspark_exl3_expected_entries(model).items():
        if entry.param_name.endswith(".wo_a.weight"):
            continue
        param = model.get_parameter(entry.param_name)
        if entry.expert_id is not None:
            loaded = param[entry.expert_id, 1 if entry.shard_id == "w3" else 0]
        elif name.rpartition(".")[2] in ("suh", "svh", "mul1", "trellis"):
            loaded = param[entry.shard_id or 0]
        else:
            loaded = param
        assert torch.equal(loaded, draft[name].to(loaded.dtype)), name

    for stage in range(_STAGES):
        slices = []
        for group in range(TEXT_CONFIG["o_groups"]):
            base = f"mtp.{stage}.attn.wo_a.slice.{group}."
            parts = {suffix: draft[base + suffix] for suffix in ("trellis", "suh", "svh", "mul1")}
            slices.append(fake_decode(**parts).t().to(torch.bfloat16))
        loaded = model.stages[stage].self_attn.wo_a.weight
        assert torch.equal(loaded, torch.cat(slices).to(loaded.dtype)), stage


@pytest.mark.parametrize("cpu_draft", [False, True])
def test_the_check_leaves_the_loader_calls_as_they_were(draft, cpu_draft, monkeypatch):
    def calls_of_a_load():
        model = _model(cpu_draft=cpu_draft)
        calls = _record_loads(model)
        _load(model, draft)
        return calls

    checked = calls_of_a_load()
    monkeypatch.setattr(dspark, "_dspark_exl3_checked_weights", lambda model, entries, weights: weights)
    monkeypatch.setattr(dspark, "_dspark_exl3_assert_handed_over", lambda entries, handed_over: None)
    unchecked = calls_of_a_load()

    assert [(c[0], c[2], c[3]) for c in checked] == [(c[0], c[2], c[3]) for c in unchecked]
    for got, want in zip(checked, unchecked):
        assert got[1].dtype == want[1].dtype and torch.equal(got[1], want[1]), got[0]


@pytest.mark.parametrize(
    "name",
    [
        "mtp.0.attn_norm.weight",
        "mtp.1.attn.wkv.svh",
        "mtp.1.ffn.shared_experts.w3.trellis",
        "mtp.2.ffn.experts.3.w2.mul1",
        "mtp.0.attn.wo_a.slice.1.trellis",
    ],
)
def test_a_missing_tensor_is_named(draft, name):
    message, _ = _refusal({key: value for key, value in draft.items() if key != name})
    assert f"missing tensors: ['{name}']" in message


@pytest.mark.parametrize(
    "name",
    [
        "mtp.0.attn.bogus.weight",
        "vision.patch.weight",
        f"mtp.0.ffn.experts.{_ROUTED}.w1.suh",
        "mtp.0.markov_head.embed.weight",
    ],
)
def test_an_extra_tensor_is_named_and_reaches_no_loader(draft, name):
    extra = torch.ones(_HIDDEN)
    message, loaded = _refusal({**draft, name: extra})
    assert "unexpected weights not found in the model:" in message
    assert f"'{name}'" in message
    assert not any(tensor is extra for tensor in loaded)


@pytest.mark.parametrize(
    "name, reshape",
    [
        ("mtp.0.attn.q_norm.weight", lambda t: t[:1]),
        ("mtp.1.attn_norm.weight", lambda t: torch.cat([t, t[:1]])),
        ("mtp.0.ffn.experts.0.w1.suh", lambda t: torch.cat([t, t[:16]])),
        ("mtp.0.ffn.experts.2.w3.trellis", lambda t: torch.cat([t, t[..., :16]], dim=-1)),
        ("mtp.0.attn.wo_a.slice.0.svh", lambda t: torch.cat([t, t])),
    ],
)
def test_a_misshapen_tensor_is_named_and_reaches_no_loader(draft, name, reshape):
    wrong = reshape(draft[name])
    message, loaded = _refusal({**draft, name: wrong})
    assert re.search(rf"tensors of the wrong shape: .*{re.escape(name)}: expected", message)
    assert "missing tensors" not in message
    assert not any(tensor is wrong for tensor in loaded)


def test_every_fault_is_listed_at_once(draft):
    weights = dict(draft)
    del weights["mtp.0.main_norm.weight"]
    del weights["mtp.1.attn.wo_a.slice.0.suh"]
    faulty = {
        "mtp.0.attn.bogus.weight": torch.ones(1),
        "mtp.1.norm2.weight": torch.ones(1),
        "mtp.2.norm.weight": torch.ones(1),
        "mtp.0.attn.wq_a.suh": torch.ones(1),
    }
    message, _ = _refusal({**weights, **faulty})
    for name in [*faulty, "mtp.0.main_norm.weight", "mtp.1.attn.wo_a.slice.0.suh"]:
        assert name in message


def test_the_passed_over_names_are_accepted(draft):
    extras = ("embed.weight", "head.trellis", "mtp.0.attn.rotary_emb.inv_freq")
    _load(_model(head=False), {**draft, **{name: torch.ones(1) for name in extras}})


def test_a_built_confidence_head_without_its_tensor_keeps_its_message(draft):
    weights = {name: tensor for name, tensor in draft.items() if ".confidence_head." not in name}
    message, _ = _refusal(weights)
    assert message.startswith("DSpark V4 confidence head is enabled but the checkpoint is missing")


def test_a_tensor_that_reaches_no_loader_is_named(draft):
    model = _model()
    remap = model._remap_dspark_weight_name
    model._remap_dspark_weight_name = lambda name: None if name == "mtp.0.attn_norm.weight" else remap(name)
    with pytest.raises(ValueError, match=r"reached no parameter's loader: \['mtp.0.attn_norm.weight'\]"):
        _load(model, draft)


def test_another_storage_format_only_warns(draft):
    model = _model()
    model.quant_config = None
    calls = _record_loads(model)
    weights = {
        "mtp.1.attn_norm.weight": draft["mtp.1.attn_norm.weight"],
        "mtp.0.attn.bogus.weight": torch.ones(1),
        "mtp.2.confidence_head.proj.weight": draft["mtp.2.confidence_head.proj.weight"],
    }
    with patch.object(dspark.logger, "warning") as warning:
        _load(model, weights)
    assert [call.args[1] for call in warning.call_args_list] == ["mtp.0.attn.bogus.weight"]
    assert [call[0] for call in calls] == ["stages.1.input_layernorm.weight", "confidence_head.proj.weight"]



if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
