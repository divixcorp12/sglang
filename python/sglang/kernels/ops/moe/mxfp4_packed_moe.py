"""A SwiGLU MoE applied straight from packed MXFP4 experts (``moe/mxfp4_packed_moe.cuh``).

For the few tokens of a speculative draft block, whose cost is reading the picked experts' weights: they are streamed
once, decoded in registers, and never written out dense. Capturable in a CUDA graph; no launch waits for the host.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import get_jit_cuda_arch
from sglang.srt.utils.common import is_cuda

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# kMaxRoutes in the kernel: tokens * top_k of one call.
MAX_ROUTES = 256


@cache_once
def _mxfp4_packed_moe_module(dtype: torch.dtype) -> Module:
    if dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: float32, bfloat16")
    args = make_cpp_args(dtype)
    return load_jit(
        "mxfp4_packed_moe",
        *args,
        cuda_files=["moe/mxfp4_packed_moe.cuh"],
        cuda_wrappers=[("apply", f"mxfp4_packed_moe_apply<{args}>")],
    )


@cache_once
def _is_arch_supported() -> bool:
    return is_cuda() and get_jit_cuda_arch().major >= 10


def can_run_mxfp4_packed_moe(x: torch.Tensor, *, num_routes: int) -> bool:
    """Whether ``mxfp4_packed_moe`` takes ``x`` with ``num_routes`` = tokens * top_k."""
    return (
        x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and 0 < num_routes <= MAX_ROUTES
        and _is_arch_supported()
    )


def mxfp4_packed_moe(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w3: torch.Tensor,
    w3_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    """Each token's weighted sum of its experts w2(silu(min(w1 x, limit)) * clamp(w3 x, -limit, limit)).

    ``x`` is [tokens, hidden] FP32 or BF16; ``expert_ids`` int64 and ``weights`` FP32 are [tokens, top_k], the weights
    used as given. Weights are uint8 [experts, out, in / 2], two E2M1 codes per byte with the low nibble in the even
    column; scales are uint8 [experts, out, in / 32], one E8M0 byte per 32 columns. Returns [tokens, hidden] in the
    dtype of ``x``; the arithmetic is FP32. ``can_run_mxfp4_packed_moe`` says whether the shapes and the GPU fit.
    """
    routes = expert_ids.numel()
    hidden, inter = x.shape[1], w1.shape[1]
    out = torch.empty_like(x)
    plan = torch.empty(2 * routes + 2, dtype=torch.int32, device=x.device)
    middle = torch.empty((routes, inter), dtype=torch.float32, device=x.device)
    down = torch.empty((routes, hidden), dtype=torch.float32, device=x.device)
    _mxfp4_packed_moe_module(x.dtype).apply(
        x.contiguous(),
        expert_ids.contiguous(),
        weights.contiguous(),
        w1,
        w1_scale,
        w3,
        w3_scale,
        w2,
        w2_scale,
        out,
        plan,
        middle,
        down,
        float(swiglu_limit),
    )
    return out
