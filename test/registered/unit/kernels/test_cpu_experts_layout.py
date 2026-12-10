"""Every CPU expert quant has the standard file set and exposes its kernel only as a hidden concrete type declared in
entry.h, which its format names, so a new quant is a new directory filling in the same files."""

from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CSRC = Path(__file__).resolve().parents[4] / "python/sglang/kernels/jit/csrc"
QUANTS = ["exl3", "nvfp4"]
STANDARD = {"entry.h","quant.hpp", "math.hpp", "math_scalar.hpp", "math_avx2.hpp", "shapes.hpp", "forward_plan.hpp",
            "kernel.cpp"}
FRAMEWORK = CSRC / "moe/expert_stream/host/cpu_experts"


def test_every_quant_has_the_standard_files():
    for quant in QUANTS:
        present = {p.name for p in (CSRC / quant / "optimized").iterdir()}
        assert STANDARD <= present, (quant, sorted(STANDARD - present))


# Since a714a2126a a quant exposes a concrete kernel type, not a CpuExpertKernel accessor: (namespace, type).
KERNEL_TYPES = {"exl3": ("exl3_cpu", "Exl3CpuKernel"), "nvfp4": ("nvfp4_cpu", "Nvfp4CpuKernel")}


def test_every_quant_declares_its_hidden_kernel_type_and_its_format_names_it():
    for quant, (namespace, kernel) in KERNEL_TYPES.items():
        header = (CSRC / quant / "optimized/entry.h").read_text()
        assert f'struct __attribute__((visibility("hidden"))) {kernel} {{' in header, quant
        fmt = (CSRC / "moe/formats" / quant / "format.h").read_text()
        assert f'#include "../../../{quant}/optimized/entry.h"' in fmt, quant
        assert f"using CpuKernel = ::sglang::{namespace}::{kernel};" in fmt, quant


def test_no_cpu_expert_library_exports_a_c_function():
    """The C ABI is gone: no quant source and no framework header declares an extern "C" function."""
    sources = [p for quant in QUANTS for p in (CSRC / quant / "optimized").iterdir()] + list(FRAMEWORK.iterdir())
    offenders = [p.name for p in sources if p.is_file() and 'extern "C"' in p.read_text()]
    assert not offenders, offenders
    assert not (CSRC / "moe/expert_stream/host/cpu_experts_abi.h").exists()
