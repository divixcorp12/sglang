"""MiMo's GPTQ INT3 experts on the expert engine (CPU): quant method selection, weight creation, row views, and the
model's routing of INT3 experts to the engine, the only path that serves them."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES
from sglang.srt.layers.moe.expert_engine.formats.gptq_int3_declared import HYBRID_FORMAT
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.gptq_int3 import (
    W13_PLANES,
    W2_PLANES,
    GptqInt3MoEMethod,
    GptqInt3RowViews,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

STREAMED = "model.layers.5.mlp.experts"
DENSE = "model.layers.0.mlp.experts"
INT3_MODEL = SimpleNamespace(experimental_quantization={"format": HYBRID_FORMAT})
MXFP4_MODEL = SimpleNamespace()


def _int3_export_config(*, int3: bool) -> Fp8Config:
    # The INT3 export's quantization_config also says store_dtype mxfp4, so the loader sets is_fp4_experts too.
    config = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128], is_fp4_experts=True)
    config.is_gptq_int3_experts = int3
    return config


def _fused_moe() -> FusedMoE:
    return FusedMoE.__new__(FusedMoE)


def test_fp8_config_returns_the_int3_method_for_moe_layers_only_when_the_loader_flags_int3():
    int3 = _int3_export_config(int3=True)
    method = int3.get_quant_method(_fused_moe(), STREAMED)
    assert isinstance(method, GptqInt3MoEMethod) and method.streamed
    assert not int3.get_quant_method(_fused_moe(), DENSE).streamed
    plain = _int3_export_config(int3=False).get_quant_method(_fused_moe(), STREAMED)
    assert isinstance(plain, Fp8MoEMethod) and not isinstance(plain, GptqInt3MoEMethod)


@pytest.mark.parametrize("streamed, enabled", [(True, False), (False, True)])
def test_create_weights_refuses_a_layer_the_engine_does_not_stream(streamed, enabled):
    method = GptqInt3MoEMethod(_int3_export_config(int3=True), streamed=streamed)
    with envs.SGLANG_EXPERT_STREAM_ENABLE.override(enabled):
        with pytest.raises(NotImplementedError, match="only by the expert engine"):
            method.create_weights(torch.nn.Module(), 288, 6144, 2048, torch.bfloat16)


def test_create_weights_on_a_streamed_layer_registers_nothing_and_records_the_dims():
    """The format reads int3_num_experts / int3_hidden / int3_inter; no parameter means load_weights skips them."""
    layer = torch.nn.Module()
    method = GptqInt3MoEMethod(_int3_export_config(int3=True), streamed=True)
    with envs.SGLANG_EXPERT_STREAM_ENABLE.override(True):
        method.create_weights(layer, 288, 6144, 2048, torch.bfloat16, moe_intermediate_size=2048)
    assert list(layer.parameters()) == []
    assert (layer.int3_num_experts, layer.int3_hidden, layer.int3_inter) == (288, 6144, 2048)


def _fake_rows(rows: int) -> dict[str, torch.Tensor]:
    return {name: torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 2, 2) + 1000 * i
            for i, name in enumerate(SLAB_NAMES)}


def test_row_views_give_each_expert_its_rows_planes_in_low2_high1_scales_order():
    views = GptqInt3RowViews()
    rows = _fake_rows(4)
    w13, w2 = views.select(rows=rows, experts=[7, 3], row_of_source=[2, 0])
    assert W13_PLANES + W2_PLANES == SLAB_NAMES
    for expert, row in ((7, 2), (3, 0)):
        assert [t.data_ptr() for t in w13[expert]] == [rows[n][row].data_ptr() for n in W13_PLANES]
        assert [t.data_ptr() for t in w2[expert]] == [rows[n][row].data_ptr() for n in W2_PLANES]
        assert all(t.shape == (2, 2) for t in w13[expert] + w2[expert])
    # A new staging set at other addresses must not be served the old buffers' cached views.
    moved = {name: t.clone() for name, t in rows.items()}
    w13_moved, _ = views.select(rows=moved, experts=[7], row_of_source=[2])
    assert w13_moved[7][0].data_ptr() == moved[W13_PLANES[0]][2].data_ptr()


@pytest.mark.parametrize(
    "model, int3_flag, enabled, prefix, is_nextn, path",
    [
        (INT3_MODEL, True, True, STREAMED, False, "gptq_int3_engine"),
        (INT3_MODEL, True, True, STREAMED, True, "fused_moe"),
        (MXFP4_MODEL, False, True, STREAMED, False, "fused_moe"),
        (MXFP4_MODEL, False, False, STREAMED, False, "fused_moe"),
    ],
)
def test_mimo_serves_int3_experts_on_the_engine_only_when_streaming(model, int3_flag, enabled, prefix, is_nextn, path):
    from sglang.srt.models.mimo_v2 import _routed_expert_path

    with envs.SGLANG_EXPERT_STREAM_ENABLE.override(enabled):
        got = _routed_expert_path(
            config=model, quant_config=_int3_export_config(int3=int3_flag), prefix=prefix, is_nextn=is_nextn
        )
    assert got == path


@pytest.mark.parametrize("int3_flag, enabled", [(True, False), (False, True)])
def test_mimo_refuses_int3_experts_the_engine_does_not_stream(int3_flag, enabled):
    """Nothing but the engine serves an INT3 export's routed experts: a target layer it does not stream (streaming
    off, or the loader's INT3 flag unset) must fail at model build naming the switch and the launch."""
    from sglang.srt.models.mimo_v2 import _routed_expert_path

    with envs.SGLANG_EXPERT_STREAM_ENABLE.override(enabled):
        with pytest.raises(ValueError, match=r"SGLANG_EXPERT_STREAM_ENABLE=1.*benchmarks/mimo_int3/recipe\.py"):
            _routed_expert_path(
                config=INT3_MODEL, quant_config=_int3_export_config(int3=int3_flag), prefix=STREAMED, is_nextn=False
            )


def test_mimo_skips_and_registers_int3_experts_as_int3_not_as_the_mxfp4_its_config_also_declares():
    from sglang.srt.layers.moe.expert_engine.formats.gptq_int3 import GptqInt3ExpertFormat
    from sglang.srt.layers.moe.expert_engine.formats.mxfp4 import Mxfp4ExpertFormat
    from sglang.srt.models.mimo_v2 import _streamed_expert_format

    with envs.SGLANG_EXPERT_STREAM_ENABLE.override(True):
        assert _streamed_expert_format(_int3_export_config(int3=True)) is GptqInt3ExpertFormat
        assert _streamed_expert_format(_int3_export_config(int3=False)) is Mxfp4ExpertFormat
    with envs.SGLANG_EXPERT_STREAM_ENABLE.override(False):
        assert _streamed_expert_format(_int3_export_config(int3=True)) is None
