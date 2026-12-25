// A job's state (ForwardCtx and its scratch, both in ForwardJob) and the work of its phases short of the
// GEMVs: input preparation, the output transform, the gated SiLU and the down input. forward_plan.hpp lays them out as
// tasks.
// Derived from exllamav3 02aef45cd681b960a00afcd0749a4ab99e6c1bfe. MIT License, Copyright (c) 2025 Turboderp;
// see ../LICENSE.exllamav3.
#pragma once
#include "shapes.hpp"
#include "tiles.hpp"
#include "../../moe/expert_stream/host/cpu_experts/scratch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace sglang::exl3_cpu {
namespace {

// A job's phases, in order: a phase's tasks all finish before the next phase's start. The values are the job interface's
// phase numbers (Exl3CpuKernel::kPhases, kGatePhase, kOutPhase name Middle and DownOut).
enum class Phase : int
{
    PrepareGateUp = 0,  // quantize gate/up inputs
    GateUp = 1,         // gate/up GEMVs
    Middle = 2,         // gate/up output transform, activation, down input
    DownTiles = 3,      // down GEMVs, into tout_d, each block transformed once its tiles are done
    DownOut = 4,        // routing-weighted sum into out
};
constexpr int kPhaseCount = 5;

// One projection's quantized activations for all of a job's chunks, in the job's scratch: per chunk at a fixed stride
// of MAX_M rows, the compact rows packed at each chunk's Chunk::row0. A pointer the build or plan does not use is null.
struct Activations
{
    float* tin;          // the scalar tier only
    int32_t* splat32;
    int32_t* splat_dup;
    int16_t* compact;
    float* bq;
    int32_t* bsum;
    int k;

    // Chunk j's view, as the phases and tiles read it.
    PreparedIn chunk(int j, const Chunk& ch) const
    {
        const size_t rows = size_t(j) * MAX_M * k, scales = size_t(j) * MAX_M * (k / kActBlock);
        const auto at = [](auto* base, size_t offset) { return base ? base + offset : nullptr; };
        return {at(tin, rows), at(splat32, rows), at(splat_dup, rows), at(compact, size_t(ch.row0) * k),
                bq + scales, bsum + scales, {}, {}};
    }
};

struct ForwardCtx
{
    const ExpertLayer* layer;
    const Fp16* x;
    float* out;
    int m_total;
    // Overwrite (OutMode::kOverwrite): DownOut zeroes each of its units' columns before it sums into them, so a job that
    // never runs leaves out untouched.
    bool zero_first;
    // Overwrite by store (OutMode::kOverwriteByStore): no zeroing; DownOut stores each token's first sum (Chunk::first)
    // and zeroes the `unrouted` tokens' columns of its units.
    bool store_first;
    std::vector<int> unrouted;  // store_first: the tokens no chunk row writes
    std::vector<Chunk> chunks;

    // Everything below points into the job's scratch (ForwardJob::scratch).
    // Down tiles finished per (chunk, 128-output block): the worker that finishes a block's eighth tile transforms it.
    int* down_tiles_done;
    // Per chunk, MAX_M rows each.
    float* tout_g;  // [chunks][MAX_M][I]: quant space, then transformed in place
    float* tout_u;
    float* tout_d;  // [chunks][MAX_M][H]: quant space, then transformed in place by DownTiles
    Activations act_g, act_u, act_d;
};

// One slot's state for the job interface (Exl3CpuKernel::Job). Its scratch persists with the slot: fresh allocations per
// job cost more in first-touch page faults than the small phases do work.
struct ForwardJob
{
    ForwardCtx ctx{};
    ::sglang::cpu_experts::Scratch scratch;
};

// The output transform of m rows: Hadamard per 128 outputs, then * kHadScale * svh (+ bias).
__attribute__((noipa)) void transform_out(const Exl3Projection& mat, float* tout, int m)
{
    for (int r = 0; r < m; ++r)
        for (int block = 0; block < mat.n; block += 128) {
            float* v = tout + size_t(r) * mat.n + block;
#if defined(SGLANG_CPU_EXPERTS_AVX2)
            hadamard_128(v);
            const __m256 hs = _mm256_set1_ps(kHadScale);
            for (int i = 0; i < 128; i += 8) {
                const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.svh + block + i)));
                __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i), hs), s);
                if (mat.bias)
                    x = _mm256_add_ps(
                        x, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.bias + block + i))));
                _mm256_storeu_ps(v + i, x);
            }
#else
            hadamard_128_scalar(v);
            if (mat.bias)
                for (int i = 0; i < 128; ++i)
                    v[i] = v[i] * kHadScale * fp16_to_float(mat.svh[block + i]) + fp16_to_float(mat.bias[block + i]);
            else
                for (int i = 0; i < 128; ++i) v[i] *= kHadScale * fp16_to_float(mat.svh[block + i]);
#endif
        }
}

// The output transform of one 128-output block of a projection's m rows.
void transform_block(Exl3Projection mat, float* tout, int block)
{
    mat.n = 128;
    mat.svh += block;
    if (mat.bias) mat.bias += block;
    transform_out(mat, tout, 1);
}

// The output transform of the 128-output block at column `block` of m rows (row stride mat.n).
void transform_rows_block(const Exl3Projection& mat, float* out, int m, int block)
{
    for (int r = 0; r < m; ++r) transform_block(mat, out + size_t(r) * mat.n + block, block);
}

// The gated SiLU, into g: act(g) * u. A nonzero act_limit clamps the up path symmetrically and the activated gate from
// above, BEFORE the multiply (matching the GPU act_mul kernels). DS4 ships swiglu_limit = 10 with plain silu: hidden
// states deep into a long context push |u| into the thousands, and skipping the clamp here made offloaded experts
// diverge arbitrarily far from their GPU-resident twins.
inline void silu_mul(float* g, const float* u, size_t count, float act_limit)
{
    const float lim = act_limit != 0.0f ? act_limit : std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < count; ++i) {
        const float gv = g[i];
        // The exponent is capped at 87: fp32 exp overflows past 88.72, and under -Ofast, which divides through an
        // approximate reciprocal, gv / inf is NaN and the min below returns lim for it (a gate that should contribute
        // nothing contributes lim * u). At 87 the denominator's reciprocal is still a normal fp32 (1.6e-38), so gates
        // below -87 give gv * 1.6e-38; gates above keep the bits of the uncapped form.
        const float av = std::min(gv / (1.0f + std::exp(-std::max(gv, -87.0f))), lim);
        g[i] = av * std::clamp(u[i], -lim, lim);
    }
}

#if defined(SGLANG_CPU_EXPERTS_AVX2)
// PrepareGateUp on the vector tiers: tasks over (chunk, gate | up, 128-input block), each its rows' transform and
// quantization. A task writes only its own block of its own projection's input; the transformed block and its
// residual are staged on the task's stack.
template <class Shape, bool Wide>
void prepare_gate_up_blocks(ForwardCtx& c, const Experts<Shape>& E, int first, int last)
{
    const int K = Shape::hidden(*c.layer), nb = K / 128;
    alignas(64) float staged[kActRows][kActBlock];
    for (int task = first; task < last; ++task) {
        const int j = task / nb, b = task % nb;
        const Chunk& ch = c.chunks[j / 2];
        const bool up = j % 2;
        const Exl3Projection& mat = up ? E.up(ch.expert) : E.gate(ch.expert);
        const PreparedIn p = (up ? c.act_u : c.act_g).chunk(j / 2, ch);
        for (int r = 0; r < ch.m; ++r) {
            prepare_block(c.x + size_t(ch.token[r]) * K + b * 128, true, mat.suh + b * 128, staged[0]);
            quantize_block<Wide>(p, r, ch.m, b, staged[0], staged[1]);
        }
    }
}

// Middle on the vector tiers: tasks over (chunk, 128-intermediate block), each its rows' gate/up output transform,
// gated SiLU and down input (transform and quantization). A task writes only its own blocks.
template <class Shape, bool Wide>
void middle_blocks(ForwardCtx& c, const Experts<Shape>& E, int first, int last)
{
    const int I_ = Shape::intermediate(*c.layer), nb = I_ / 128;
    alignas(64) float staged[kActRows][kActBlock];
    for (int task = first; task < last; ++task) {
        const int j = task / nb, b = task % nb, block = b * 128;
        const Chunk& ch = c.chunks[j];
        const PreparedIn p = c.act_d.chunk(j, ch);
        for (int r = 0; r < ch.m; ++r) {
            float* g = c.tout_g + size_t(j) * MAX_M * I_ + size_t(r) * I_ + block;
            float* u = c.tout_u + size_t(j) * MAX_M * I_ + size_t(r) * I_ + block;
            transform_block(E.gate(ch.expert), g, block);
            transform_block(E.up(ch.expert), u, block);
            silu_mul(g, u, 128, Shape::act_limit(*c.layer));
            prepare_block(g, false, E.down(ch.expert).suh + block, staged[0]);
            quantize_block<Wide>(p, r, ch.m, b, staged[0], staged[1]);
        }
    }
}
#endif  // SGLANG_CPU_EXPERTS_AVX2

// A chunk's down input row r is its gate output row r: the identity over MAX_M rows (prepare_rows_scalar's token_idx).
constexpr std::array<int, MAX_M> kRowIndex = [] {
    std::array<int, MAX_M> rows{};
    for (int i = 0; i < MAX_M; ++i) rows[i] = i;
    return rows;
}();

// PrepareGateUp on the scalar tier: tasks over (chunk, gate | up).
template <class Shape>
void prepare_gate_up_scalar(ForwardCtx& c, const Experts<Shape>& E, int first, int last)
{
    const int H = Shape::hidden(*c.layer);
    for (int j = first; j < last; ++j) {
        const Chunk& ch = c.chunks[j / 2];
        const bool up = j % 2;
        PreparedIn p = (up ? c.act_u : c.act_g).chunk(j / 2, ch);
        prepare_rows_scalar(up ? E.up(ch.expert) : E.gate(ch.expert), c.x, nullptr, H, ch.token, ch.m, p);
    }
}

// Middle on the scalar tier: tasks over chunks.
template <class Shape>
void middle_scalar(ForwardCtx& c, const Experts<Shape>& E, int first, int last)
{
    const int I_ = Shape::intermediate(*c.layer);
    for (int j = first; j < last; ++j) {
        const Chunk& ch = c.chunks[j];
        float* g = c.tout_g + size_t(j) * MAX_M * I_;
        float* u = c.tout_u + size_t(j) * MAX_M * I_;
        transform_out(E.gate(ch.expert), g, ch.m);
        transform_out(E.up(ch.expert), u, ch.m);
        silu_mul(g, u, size_t(ch.m) * I_, Shape::act_limit(*c.layer));
        PreparedIn p = c.act_d.chunk(j, ch);
        prepare_rows_scalar(E.down(ch.expert), nullptr, g, I_, kRowIndex.data(), ch.m, p);
    }
}

}  // namespace
}  // namespace sglang::exl3_cpu
