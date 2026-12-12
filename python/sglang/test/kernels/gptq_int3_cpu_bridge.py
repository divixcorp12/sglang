"""The engine's CPU INT3 kernel (``GptqInt3CpuKernel``, ``moe/gptq_int3/kernel.cpp``) through its test-only C ABI,
``test/registered/kernels/ops/moe/gptq_int3_cpu_bridge.cpp``, built with ``$CXX`` (or ``g++``) for one ``-march``."""

from __future__ import annotations

import ctypes as C
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Mapping

import torch

from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES, GptqInt3CpuTrait

_REPO = Path(__file__).resolve().parents[4]
CSRC = _REPO / "python/sglang/kernels/jit/csrc"
BRIDGE = _REPO / "test/registered/kernels/ops/moe/gptq_int3_cpu_bridge.cpp"
CXX = os.environ.get("CXX") or shutil.which("g++")
NATIVE = platform.system() == "Linux" and platform.machine() == "x86_64" and bool(CXX)


def build_bridge(out: Path, *, march: str) -> C.CDLL:
    """Compiles the bridge and the kernel into the shared library ``out`` with the kernel's own flags
    (``cpu_kernel_build._gptq_int3``) and loads it."""
    if CXX is None:
        raise RuntimeError(
            "the GPTQ INT3 CPU bridge needs a C++20 compiler: set CXX or install g++"
        )
    subprocess.run(
        [
            CXX,
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            "-pthread",
            "-shared",
            "-fPIC",
            f"-march={march}",
            f"-I{CSRC}",
            str(BRIDGE),
            str(CSRC / "moe/gptq_int3/kernel.cpp"),
            "-o",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    lib = C.CDLL(str(out))
    ptr = C.c_void_p
    lib.forward.argtypes = (
        [C.c_int] * 5 + [ptr] * 6 + [C.c_int] * 2 + [C.c_float, C.c_int, ptr]
    )
    lib.forward.restype = C.c_int
    lib.unpack.argtypes = [ptr, ptr, ptr, C.c_int]
    lib.half_convert.argtypes = [ptr, ptr, C.c_int]
    lib.half_roundtrip.argtypes = [ptr]
    return lib


def invoke(
    lib: C.CDLL,
    slab: Mapping[str, torch.Tensor],
    x: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    *,
    threads: int = 3,
    mode: int = 0,
    window: int = 0,
    limit: float = 0,
) -> tuple[int, str]:
    """One job on a fresh Team: x fp16 [rows, H], slots int32 [rows, k] (-1: no route), weights fp32 [rows, k],
    out fp32 [rows, H], all contiguous CPU tensors. ``mode`` is ``OutMode`` (0 overwrite, 2 accumulate); ``window``
    0 runs the job through ``JobRunner``. Returns the bridge's status (0 ok, 2 refused) and its error text."""
    spec = GptqInt3CpuTrait(limit).layer_spec(slab, slab[SLAB_NAMES[0]].shape[0])
    pointers = (C.c_void_p * 6)(*(p for p, _ in spec.slabs))
    strides = (C.c_uint64 * 6)(*(b for _, b in spec.slabs))
    err = C.create_string_buffer(512)
    status = lib.forward(
        spec.hidden,
        spec.intermediate,
        spec.capacity,
        x.shape[0],
        slots.shape[1],
        pointers,
        strides,
        x.data_ptr(),
        slots.data_ptr(),
        weights.data_ptr(),
        out.data_ptr(),
        mode,
        threads,
        limit,
        window,
        err,
    )
    return status, err.value.decode()
