"""The CPU INT3 kernel as the GPU INT3 kernels' reference, and synthetic INT3 experts for their tests.

The reference is the engine's CPU kernel (``GptqInt3CpuKernel``, run through ``gptq_int3_cpu_bridge.cpp``), not a
re-derivation of its arithmetic, so a GPU result is held against what the CPU lanes compute.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import shutil
import tempfile
from pathlib import Path
from typing import Mapping

import torch

from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES
from sglang.srt.layers.moe.gptq_int3_fused_moe import gptq_int3_slab_shapes
from sglang.test.kernels.gptq_int3_cpu_bridge import NATIVE, build_bridge, invoke

# Part bit 0: group 0's CPU hits (exl3_route_tables.cuh).
PART_HITS = 1


def random_slabs(slots: int, hidden: int, inter: int, seed: int) -> dict[str, torch.Tensor]:
    """``slots`` random experts' six CPU planes [slots, ...]: any plane bytes are valid codes; scales are signed,
    nonzero FP16 of about the magnitude of real MiMo scales."""
    gen = torch.Generator().manual_seed(seed)
    slabs = {}
    for name, (shape, dtype) in gptq_int3_slab_shapes(hidden, inter).items():
        if dtype == torch.uint8:
            slabs[name] = torch.randint(0, 256, (slots, *shape), dtype=torch.uint8, generator=gen)
        else:
            magnitude = torch.rand((slots, *shape), generator=gen) * 0.025 + 0.005
            sign = torch.randint(0, 2, (slots, *shape), generator=gen) * 2 - 1
            slabs[name] = (magnitude * sign).half()
    return slabs


@functools.cache
def _bridge() -> ctypes.CDLL:
    """The bridge built once per process for this CPU's widest ISA, as the engine's host module builds the kernel."""
    if not NATIVE:
        raise RuntimeError("the CPU INT3 reference needs x86-64 Linux and a C++20 compiler (CXX or g++)")
    directory = tempfile.mkdtemp(prefix="gptq-int3-reference-")
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    return build_bridge(Path(directory) / "kernel.so", march="native")



class CpuInt3Reference:
    """One layer's experts on the CPU INT3 kernel: ``forward`` overwrites ``out`` with every row's sum of routes."""

    def __init__(self, slabs: Mapping[str, torch.Tensor], act_limit: float, threads: int = 4):
        self.slabs = {name: slabs[name].contiguous() for name in SLAB_NAMES}
        self.act_limit = act_limit
        self.threads = threads
        self.lib = _bridge()

    def forward(self, x: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """x [rows, H] (taken as FP16), slots [rows, k] (-1: no route), weights [rows, k]; returns fp32 [rows, H]."""
        x16 = x.detach().to("cpu", torch.float16).contiguous()
        out = torch.zeros(x16.shape, dtype=torch.float32)
        status, error = invoke(
            self.lib,
            self.slabs,
            x16,
            slots.detach().to("cpu", torch.int32).contiguous(),
            weights.detach().to("cpu", torch.float32).contiguous(),
            out,
            threads=self.threads,
            limit=float(self.act_limit),
        )
        if status:
            raise RuntimeError(f"GPTQ INT3 CPU kernel refused the call: {error}")
        return out


def relative_l2(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """Per row: ||got - want|| / ||want||, in float64."""
    got, want = got.detach().cpu().double(), want.detach().cpu().double()
    return (got - want).norm(dim=-1) / want.norm(dim=-1)


def router_weights(gen: torch.Generator, tokens: int, experts: int = 288, top_k: int = 8) -> torch.Tensor:
    """fp32 [tokens * top_k] route weights as MiMo's router gives them: sigmoid scores over ``experts``, the top
    ``top_k`` renormalized to sum to 1 per token. Unlike FP16-exact test weights, the route tables' FP16 rounding of
    these moves them."""
    scores = torch.sigmoid(torch.randn((tokens, experts), generator=gen))
    top = scores.topk(top_k, dim=1).values
    return (top / top.sum(dim=1, keepdim=True)).flatten()

