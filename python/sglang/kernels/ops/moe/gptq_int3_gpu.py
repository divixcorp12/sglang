"""GPU GPTQ INT3 MoE on the CPU kernel's row-major planes (``moe/gptq_int3/gptq_int3_*_gpu.cuh``).

``gptq_int3_moe`` is the in-graph decode over hot-cache slots: it runs after ``exl3_moe_route_tables`` and reads that
kernel's tables unchanged. ``gptq_int3_moe_accumulate_planned`` is prefill over gathered rows, with the signature of
``exl3_moe_accumulate_planned``. Both compute what the CPU INT3 kernel computes (FP16-rounded weights, gate, up, SwiGLU
output and down output; fp32 dots and sums), up to fp32 summation order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Mapping, Optional, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan

DECODE_MAX_TOKENS = 4
# Planes of one projection: low2 [rows, K / 4] uint8, high1 [rows, K / 8] uint8, scales [rows, K / 128] fp16.
INT3_PLANES = 3


@cache_once
def _decode_module() -> Module:
    return load_jit(
        "gptq_int3_moe_gpu_decode",
        cuda_files=["moe/gptq_int3/gptq_int3_moe_gpu.cuh"],
        cuda_wrappers=[("decode", "gptq_int3_gpu::gptq_int3_moe_decode")],
    )


@cache_once
def _prefill_module() -> Module:
    return load_jit(
        "gptq_int3_moe_gpu_prefill",
        cuda_files=["moe/gptq_int3/gptq_int3_prefill_gpu.cuh"],
        cuda_wrappers=[("prefill_expert", "gptq_int3_gpu::gptq_int3_moe_prefill_expert")],
    )


def gptq_int3_moe(
    x16: torch.Tensor,
    out: torch.Tensor,
    middle: torch.Tensor,
    down: torch.Tensor,
    arrivals: torch.Tensor,
    expert_count: torch.Tensor,
    det: torch.Tensor,
    remap64: torch.Tensor,
    inv_order: torch.Tensor,
    token_sorted: torch.Tensor,
    weight_sorted: torch.Tensor,
    tables: Sequence[torch.Tensor],
    act_limit: float,
) -> None:
    """Add the GPU routes' expert outputs into ``out`` [M, H] fp32, 1 <= M <= 4; capturable in a CUDA graph.

    ``x16``, ``out``, ``expert_count``, ``det``, ``remap64``, ``inv_order``, ``token_sorted`` and ``weight_sorted`` are
    what ``exl3_moe_route_tables`` wrote for these M tokens (``out`` seeded with zero or the CPU lanes' partials).
    ``middle`` [routes, inter] and ``down`` [routes, H] are fp32 scratch; ``arrivals`` is int32 [H], zero before the
    first call, and every call leaves it zero. ``tables`` are the six int64 ``[slots]`` slot pointer tables, in
    ``SLAB_NAMES`` order (``gptq_int3_slot_pointer_tables``). ``act_limit`` 0 means no SwiGLU clamp. The launcher
    checks every tensor and raises on any mismatch.
    """
    if len(tables) != 6:
        raise ValueError(f"gptq_int3_moe takes six slot pointer tables, got {len(tables)}")
    _decode_module().decode(
        x16,
        out,
        middle,
        down,
        arrivals,
        expert_count,
        det,
        remap64,
        inv_order,
        token_sorted,
        weight_sorted,
        *tables,
        float(act_limit),
    )


def gptq_int3_moe_accumulate_planned(
    out: torch.Tensor,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    plan: Exl3RoutePlan,
    w13: Mapping[int, Sequence[torch.Tensor]],
    w2: Mapping[int, Sequence[torch.Tensor]],
    swiglu_limit: Optional[float],
    experts: Iterable[int],
) -> None:
    """Add ``experts``' routed outputs into the fp32 ``out`` [T, H], one expert after another in ``experts``' order.

    ``x`` is fp16 [T, H] (the CPU kernel's input dtype) and ``topk_weights`` fp32 [T, top_k]. ``plan`` groups the
    routes by expert as for ``exl3_moe_accumulate_planned``. ``w13[e]`` is expert e's gathered gate/up planes
    (low2 [2I, H/4] uint8, high1 [2I, H/8] uint8, scales [2I, H/128] fp16, gate rows first) and ``w2[e]`` its down
    planes ([H, I/4], [H, I/8], [H, I/128]). Raises on any dtype or shape mismatch; queues work without a host sync.
    """
    if x.dtype != torch.float16:
        raise ValueError(f"x must be float16, as the CPU INT3 kernel takes it, got {x.dtype}")
    if topk_weights.dtype != torch.float32:
        raise ValueError(f"topk_weights must be float32, got {topk_weights.dtype}")
    experts = list(experts)
    if not experts:
        return
    first_w2 = _planes(w2, experts[0], "w2")
    inter = first_w2[0].shape[1] * 4
    routes = max(plan.offsets[i + 1] - plan.offsets[i] for i in map(plan.index_of.__getitem__, experts))
    middle = torch.empty((max(routes, 1), inter), dtype=torch.float32, device=out.device)
    limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
    module = _prefill_module()
    for expert in experts:
        tokens, kslots = plan.routes_of(expert)
        if tokens.numel() == 0:
            continue
        module.prefill_expert(
            out, x, topk_weights, tokens, kslots, middle, *_planes(w13, expert, "w13"), *_planes(w2, expert, "w2"), limit
        )


def _planes(rows: Mapping[int, Sequence[torch.Tensor]], expert: int, name: str) -> Sequence[torch.Tensor]:
    planes = rows[expert]
    if len(planes) != INT3_PLANES:
        raise ValueError(f"{name}[{expert}] must be (low2, high1, scales), got {len(planes)} tensors")
    return planes
