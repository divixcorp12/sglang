"""GPTQ INT3 routed experts of MiMo V2.6 Pro's hybrid export, served by the expert-stream engine.

The export keeps every other tensor as FP8 (``Fp8Config``); the loader sets ``Fp8Config.is_gptq_int3_experts`` when
``config.json`` declares the INT3 experts, and ``Fp8Config.get_quant_method`` then returns ``GptqInt3MoEMethod`` for
each MoE layer. The routed experts stay on disk as row images; the engine gathers their six INT3 planes
(``cpu_experts.gptq_int3.SLAB_NAMES``) into staging rows or hot-cache slots.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from sglang.srt.layers.moe.exl3_stream_trace import (
    capturing_graphs,
    get_exl3_stream_trace,
)
from sglang.srt.layers.moe.expert_engine import quant_hook
from sglang.srt.layers.moe.expert_engine.config import stream_config
from sglang.srt.layers.moe.expert_format import expert_streamer_of
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan, assert_not_capturing

# One projection's planes, in the (low2, high1, scales) order gptq_int3_moe_accumulate_planned takes.
W13_PLANES = ("w13_low2", "w13_high1", "w13_scales")
W2_PLANES = ("w2_low2", "w2_high1", "w2_scales")

Int3Planes = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def streams_gptq_int3_experts(quant_config: Any, prefix: str) -> bool:
    """Whether the MoE layer whose experts module is at ``prefix`` serves its GPTQ INT3 experts through the engine.

    True when streaming is on, ``quant_config`` is an FP8 config whose loader set ``is_gptq_int3_experts``, and the
    module is a MiMo V2.6 target MoE layer (layers 1.., not the MTP draft). The MiMo model asks this to choose between
    the engine and the separate ``GptqInt3CpuExperts`` path.
    """
    from sglang.srt.layers.moe.expert_engine.profiles.mimo_v26 import MimoV26Profile
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    if not (isinstance(quant_config, Fp8Config) and quant_config.is_gptq_int3_experts):
        return False
    return stream_config().enabled and MimoV26Profile().is_streamed_module(prefix)


def gptq_int3_moe_method(config: Any, prefix: str) -> GptqInt3MoEMethod:
    """The quant method of the FusedMoE layer at ``prefix``, streamed when its profile streams that module."""
    from sglang.srt.layers.moe.expert_engine.profiles import get_profile_by_name

    profile = get_profile_by_name(GptqInt3MoEMethod.expert_profile_name)
    return GptqInt3MoEMethod(config, streamed=profile.is_streamed_module(prefix))


class GptqInt3RowViews:
    """Per-expert ``(low2, high1, scales)`` views of gathered rows, built once per buffer row and reused.

    Gathered rows live in a few stable buffers: the shared eager staging rows and each layer's hot-cache slots. Views
    are cached by the buffers' addresses and the row; a cached view keeps its buffer alive, so an address is never
    reused under it. ``max_buffers`` covers MiMo's 69 MoE layers' hot slots plus the staging set; a buffer that stops
    being used is dropped at the next overflow.
    """

    def __init__(self, max_buffers: int = 72) -> None:
        self.max_buffers = max_buffers
        self._buffers: dict[tuple[int, ...], dict[int, tuple[Int3Planes, Int3Planes]]] = {}

    def select(
        self,
        *,
        rows: Mapping[str, torch.Tensor],
        experts: Sequence[int],
        row_of_source: Sequence[int],
    ) -> tuple[dict[int, Int3Planes], dict[int, Int3Planes]]:
        """``(w13, w2)`` keyed by expert id: expert ``experts[i]`` is row ``row_of_source[i]`` of every slab."""
        key = tuple(rows[name].data_ptr() for name in W13_PLANES + W2_PLANES)
        cached = self._buffers.get(key)
        if cached is None:
            if len(self._buffers) >= self.max_buffers:
                self._buffers.clear()
            cached = self._buffers[key] = {}
        w13, w2 = {}, {}
        for expert, row in zip(experts, row_of_source):
            views = cached.get(row)
            if views is None:
                views = cached[row] = (
                    tuple(rows[name][row] for name in W13_PLANES),
                    tuple(rows[name][row] for name in W2_PLANES),
                )
            w13[expert], w2[expert] = views
        return w13, w2


GPTQ_INT3_ROW_VIEWS = GptqInt3RowViews()


class GptqInt3MoEMethod(FusedMoEMethodBase):
    """A MiMo MoE layer's GPTQ INT3 routed experts, streamed by the expert engine (no draft, no resident path)."""

    expert_format_name: str = "gptq_int3"
    expert_profile_name: str = "mimo_v26"

    def __init__(self, config, *, streamed: bool):
        self.config = config
        self.streamed = streamed
        self.moe_runner_config = None

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # FusedMoE passes the pre-shard size as `moe_intermediate_size`; a caller without it is TP=1 by construction.
        full_intermediate_size = extra_weight_attrs.get(
            "moe_intermediate_size", intermediate_size_per_partition
        )
        if full_intermediate_size != intermediate_size_per_partition:
            raise NotImplementedError("GPTQ INT3 experts support tensor-parallel size 1 only")
        if not (self.streamed and stream_config().enabled):
            raise NotImplementedError(
                "GPTQ INT3 FusedMoE experts are served only by the expert engine; "
                "with streaming off MiMo builds GptqInt3CpuExperts instead"
            )
        layer.int3_num_experts = num_experts
        layer.int3_hidden = hidden_size
        layer.int3_inter = intermediate_size_per_partition
        # Routed experts stay on disk: with no parameters, load_weights skips them, and
        # process_weights_after_loading attaches an expert streamer.

    def create_moe_runner(self, layer: nn.Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        quant_hook.attach(layer, self)

    def apply(self, layer: nn.Module, dispatch_output):
        from sglang.srt.layers.moe.hot_cache_calibration import calibration_routes
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        cfg = self.moe_runner_config
        if cfg.apply_router_weight_on_input:
            raise NotImplementedError("GPTQ INT3 MoE: apply_router_weight_on_input")
        topk = dispatch_output.topk_output
        if TopKOutputChecker.format_is_bypassed(topk):
            topk = topk.to_standard(layer_id=layer.layer_id)
        streamer = expert_streamer_of(layer)
        if streamer is None:
            raise RuntimeError(f"GPTQ INT3 MoE layer {layer.layer_id} has no expert streamer attached")
        # The startup hot-cache calibration's dummy prefill routes onto RAM-resident experts (no admissions).
        topk_ids = calibration_routes(topk.topk_ids, streamer)
        x = dispatch_output.hidden_states
        if streamer.serves_graph_gather(topk):
            # MiMo has no SwiGLU limit.
            out = quant_hook.apply(layer, streamer, x, topk.topk_weights, topk_ids, None)
        else:
            assert_not_capturing("GptqInt3MoEMethod.apply")
            out = self._apply_streamed(
                layer=layer,
                streamer=streamer,
                x=x,
                topk_weights=topk.topk_weights,
                topk_ids=topk_ids,
            )
        if cfg.routed_scaling_factor is not None and not layer.should_fuse_routed_scaling_factor_in_topk:
            out = out * cfg.routed_scaling_factor
        return StandardCombineInput(hidden_states=out)

    @staticmethod
    def _apply_streamed(*, layer, streamer, x, topk_weights, topk_ids) -> torch.Tensor:
        """Routed experts gathered in chunks of distinct experts by the streamer, accumulated in fp32.

        Routes are recorded once for the whole call; every chunk's experts run before the next chunk reuses the
        staging rows.
        """
        from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe_accumulate_planned

        flat = topk_ids.reshape(-1)
        if not capturing_graphs():
            # Warmup and capture forwards route dummy tokens; they must not move residency. -1 marks a dropped route.
            streamer.record_routes(flat[flat >= 0])
        # One readback before any gather of this layer, so the host queues each chunk's compute behind its gather.
        plan = Exl3RoutePlan.from_topk(topk_ids)
        # The CPU INT3 kernel's input dtypes.
        x16 = x.to(torch.float16)
        weights = topk_weights.to(torch.float32)
        out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        gathered = False
        with streamer.prefill_fills(plan.source_ids):
            for experts, row_of_source, rows in streamer.iter_gather_experts_host(
                plan.source_ids, plan.experts
            ):
                gathered = True
                copied = torch.cuda.Event() if x.is_cuda else None
                if copied is not None:
                    copied.record()
                w13, w2 = GPTQ_INT3_ROW_VIEWS.select(
                    rows=rows, experts=experts, row_of_source=row_of_source
                )
                gptq_int3_moe_accumulate_planned(out, x16, weights, plan, w13, w2, None, experts)
                if copied is not None:
                    # The gather reads pinned slabs the RAM-miss thread may reuse once the host use ends: wait
                    # for it (not for the compute just queued) before the next chunk or the host use can end.
                    copied.synchronize()
        sources = streamer.last_prefill_sources
        streamer.last_prefill_sources = None
        get_exl3_stream_trace().record(
            layer.layer_id,
            topk_ids,
            streamer.last_gather_stats if gathered else None,
            streamer.background_read_stats.rows,
            sources=sources,
        )
        return out.to(x.dtype)
