"""The EXL3 CPU kernel's gated SiLU is right when ``exp(-gate)`` overflows fp32 (Linux, GCC, x86).

``exl3_cpu_silu_check.cpp`` calls ``silu_mul`` (``exl3/optimized/phases.hpp``), built with the kernel's ``-Ofast`` at
each tier the CPU runs, and compares it with an fp64 reference built ``-O2``. Gates run from the everyday range down
to -2000: below about -88.72 ``exp(-gate)`` is infinite in fp32, and ``-Ofast`` divides through an approximate
reciprocal, which turns a division by infinity into NaN.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "exl3_cpu_silu_check.cpp"
CXX = os.environ.get("CXX") or shutil.which("g++")

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or platform.machine() not in ("x86_64", "AMD64") or CXX is None,
    reason="the EXL3 CPU kernel needs Linux on x86, OpenMP and a C++20 compiler",
)

AVX2 = {"avx2", "fma", "f16c", "bmi1", "bmi2"}
AVX512 = AVX2 | {"avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512cd"}


def _cpu_flags() -> set[str]:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def _tier(march: str, needs: set[str]):
    return pytest.param(march, marks=pytest.mark.skipif(not needs <= _cpu_flags(), reason=f"the CPU lacks {march}"))


@pytest.mark.parametrize(
    "march", ["x86-64", _tier("x86-64-v3", AVX2), _tier("x86-64-v4", AVX512)], ids=["scalar", "avx2", "avx512"]
)
def test_the_gated_silu_matches_an_fp64_reference_where_exp_overflows(tmp_path, march):
    assert CXX is not None
    kernel_object = tmp_path / "silu_kernel.o"
    harness_object = tmp_path / "silu_harness.o"
    exe = tmp_path / "exl3_cpu_silu_check"
    kernel_flags = ["-std=c++20", "-Ofast", f"-march={march}", "-fopenmp", "-DSILU_CHECK_KERNEL"]
    subprocess.run([CXX, *kernel_flags, "-c", str(HARNESS), "-o", str(kernel_object)], check=True)
    subprocess.run([CXX, "-std=c++20", "-O2", "-c", str(HARNESS), "-o", str(harness_object)], check=True)
    subprocess.run([CXX, "-fopenmp", str(kernel_object), str(harness_object), "-o", str(exe)], check=True)
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("ok "), result.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
