// Standalone harness for the EXL3 CPU kernel's gated SiLU (silu_mul, exl3/optimized/phases.hpp): its outputs against an
// fp64 reference, for gates on both sides of fp32 exp's overflow (exp(-gate) is infinite below about -88.72). Built by
// test_exl3_cpu_silu.py in two parts. With -DSILU_CHECK_KERNEL and the kernel's flags this file is the function under
// test; without it, at -O2, it is the reference and main. The reference is never built -Ofast: finite-math-only lets a
// compiler drop the cases this checks.
#if defined(SILU_CHECK_KERNEL)

#include "../../../../python/sglang/kernels/jit/csrc/exl3/optimized/entry.h"
#include "../../../../python/sglang/kernels/jit/csrc/exl3/optimized/quant.hpp"
#include "../../../../python/sglang/kernels/jit/csrc/exl3/optimized/phases.hpp"

extern "C" void exl3_cpu_silu_mul(float* g, const float* u, size_t count, float act_limit)
{
    sglang::exl3_cpu::silu_mul(g, u, count, act_limit);
}

#else

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void exl3_cpu_silu_mul(float* g, const float* u, size_t count, float act_limit);

namespace {
// act(g) * u as the kernel defines it, with the SiLU in the form that cannot overflow.
double reference(double g, double u, double limit)
{
    const double silu = g >= 0 ? g / (1 + std::exp(-g)) : g * std::exp(g) / (1 + std::exp(g));
    return limit == 0 ? silu * u : std::min(silu, limit) * std::clamp(u, -limit, limit);
}

bool finite_bits(float v)
{
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return ((b >> 23) & 0xff) != 0xff;
}
}  // namespace

int main()
{
    // Around fp32 exp's overflow, far below it, the clamp's edge, and the everyday range.
    const float edge[] = {-2000.f, -1000.f, -387.2f, -100.f, -89.f,  -88.73f, -88.72f, -88.7f, -88.f, -87.f, -80.f, -50.f,
                          -20.f,   -10.f,   -1.f,    -0.5f,  0.f,    0.5f,    1.f,     5.f,    9.9f,  10.f,  10.5f, 20.f,
                          40.f};
    const float ups[] = {-3000.f, -10.5f, -10.f, -1.f, 0.25f, 1.f, 10.f, 37.f, 3000.f};
    const size_t counts[] = {1, 7, 128, 384, 1000};  // the kernel calls it on 128-wide blocks and on whole chunks
    const float limits[] = {10.f, 3.f, 0.f};
    std::mt19937 rng(20261225);
    std::uniform_real_distribution<float> spread(-200.f, 20.f);
    long checked = 0;
    for (const float limit : limits) {
        for (const size_t count : counts) {
            for (size_t round = 0; round < std::size(edge) + 15; ++round) {
                std::vector<float> g(count), u(count);
                for (size_t i = 0; i < count; ++i) {
                    // One edge value across the whole call, so every vector lane takes it; then edges among random gates.
                    if (round < std::size(edge)) g[i] = edge[round];
                    else g[i] = i % 3 == 0 ? edge[rng() % std::size(edge)] : spread(rng);
                    u[i] = ups[(i + round) % std::size(ups)];
                }
                std::vector<float> out = g;
                exl3_cpu_silu_mul(out.data(), u.data(), count, limit);
                for (size_t i = 0; i < count; ++i) {
                    const double want = reference(g[i], u[i], limit);
                    const bool close = finite_bits(out[i]) &&
                                       std::fabs(double(out[i]) - want) <= 1e-4 * std::max(1.0, std::fabs(want));
                    if (!close) {
                        std::fprintf(stderr,
                                     "FAIL silu_mul: gate %g up %g act_limit %g (count %zu, index %zu): got %g, want %g\n",
                                     g[i], u[i], limit, count, i, out[i], want);
                        return 1;
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("ok %ld values within 1e-4 of the fp64 reference\n", checked);
    return 0;
}

#endif
