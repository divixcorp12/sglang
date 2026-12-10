"""Synchronous GPTQ INT3 CPU experts (``moe/gptq_int3/moe_ffi.cpp``) for a layer that holds no expert-stream engine."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_FFI, _KERNEL = "moe/gptq_int3/moe_ffi.cpp", "moe/gptq_int3/kernel.cpp"
# The kernel's own flags (cpu_kernel_build._gptq_int3): explicit FP16 boundaries, no contraction outside explicit FMAs.
_FLAGS = ("-std=c++20", "-O3", "-ffp-contract=off", "-pthread")


@cache_once
def gptq_int3_moe_type():
    """The FFI class ``GptqInt3Moe(threads, cores)``, cores int32 (empty: unpinned): ``forward(hidden, intermediate, capacity, act_limit, slab_ptrs,
    slab_bytes, x, slots, weights, out, late, ticket)`` runs one job on its Team, reading the slots marked in ``late``
    (uint8 per slot, or empty) only after ``land(ticket)``; ``max_rows()`` / ``max_routes()`` bound a call.
    ``reload(fd, size, layout, *six planes, workers)`` reads a payload and writes an expert's planes from it, through
    a buffer ``reserve_reload_buffers(count, bytes)`` made earlier or one it makes; ``reload_buffers()`` counts both."""
    import tvm_ffi

    module = load_jit(
        "gptq_int3_moe",
        cpp_files=[_FFI, _KERNEL],
        header_only=False,
        source_cflags={_FFI: list(_FLAGS), _KERNEL: list(_FLAGS)},
    )
    module.register_once()

    @tvm_ffi.register_object("sgl.GptqInt3Moe")
    class GptqInt3MoeFFI(tvm_ffi.Object):
        __slots__ = ("__dict__",)

        def __init__(self, threads: int, cores: torch.Tensor) -> None:
            self.__ffi_init__(threads, cores)

    return GptqInt3MoeFFI
