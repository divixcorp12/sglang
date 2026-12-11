// REQUIRED BUILD FLAG: none; never -use_fast_math. The FP16 boundaries below mirror the CPU kernel's round_half, and
// -ftz would flush the subnormal weights and activations that it keeps.
// Device arithmetic shared by the GPU INT3 decode and prefill kernels (gptq_int3_moe_gpu.cuh,
// gptq_int3_prefill_gpu.cuh), on the CPU kernel's row-major planes (formats/gptq_int3/row_layout.h): per output row,
// low2 [K / 4] (weight j's low two bits at bits 2 (j % 4) of byte j / 4), high1 [K / 8] (its high bit at bit j % 8 of
// byte j / 8) and FP16 scales [K / 128]. A weight is round_half((v - 4) * scale) for its 3-bit value v.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cuda_fp16.h>
#include <stdint.h>

namespace sglang::gptq_int3_gpu {

SGL_DEVICE __half2 bits_as_half2(uint32_t bits) {
  __half2 h;
  static_assert(sizeof(h) == sizeof(bits));
  memcpy(&h, &bits, sizeof(bits));
  return h;
}

SGL_DEVICE float round_half(float x) {
  return __half2float(__float2half_rn(x));
}

/// \brief 16 consecutive weights of one row, FP16-rounded exactly as the CPU kernel's decode_group gives them.
///
/// \param low2   The 16 weights' low-2-bit plane: weight j at bits 2j, 2j + 1.
/// \param high16 Their high-bit plane: weight j at bit j.
/// \param scale  The group's FP16 scale in both halves.
/// \param w      Receives weight j in w[j].
SGL_DEVICE void decode16(uint32_t low2, uint32_t high16, __half2 scale, float (&w)[16]) {
  // A pair (i, i + 8) is decoded in one half2: low half weight i, high half weight i + 8. `high` holds weights 0-7's
  // high bits at bits 2-9 and weights 8-15's at bits 18-25, so shifting it by i puts both at bit 2 of their half.
  const uint32_t high = __byte_perm(high16, 0u, 0x4140u) << 2;
  // 0x6400 | v is the half 1024 + v; subtracting 1028 gives the code v - 4 exactly.
  const __half2 bias = bits_as_half2(0x64046404u);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t v = ((low2 >> (2 * i)) & 0x00030003u) | ((high >> i) & 0x00040004u) | 0x64006400u;
    // The code times the scale is exact in fp32, so the CPU's round_half(float(code) * scale) is this one rounding.
    const float2 pair = __half22float2(__hmul2_rn(__hsub2(bits_as_half2(v), bias), scale));
    w[i] = pair.x;
    w[i + 8] = pair.y;
  }
}

/// \brief Adds the dots of 16 consecutive weights of one row with `C` inputs' matching 16 values to `acc`.
template <int C>
SGL_DEVICE void dot16(uint32_t low2, uint32_t high16, __half2 scale, const float (&x)[C][16], float (&acc)[C]) {
  float w[16];
  decode16(low2, high16, scale, w);
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int c = 0; c < C; ++c)
      acc[c] = __fmaf_rn(w[j], x[c][j], acc[c]);
}

/// \brief The CPU kernel's SwiGLU of one output (kernel.cpp, the gate/up phase): FP16 gate and up, the optional clamp,
/// then round_half(round_half(silu(gate)) * up). `act_limit` 0 means no clamp.
SGL_DEVICE float swiglu(float gate_dot, float up_dot, float act_limit) {
  float gate = round_half(gate_dot), up = round_half(up_dot);
  if (act_limit > 0.0f) {
    // std::min(gate, limit) and std::clamp(up, -limit, limit), NaN handling included.
    gate = round_half(act_limit < gate ? act_limit : gate);
    up = round_half(up < -act_limit ? -act_limit : (act_limit < up ? act_limit : up));
  }
  return round_half(__fmul_rn(round_half(__fdiv_rn(gate, __fadd_rn(1.0f, expf(-gate)))), up));
}

SGL_DEVICE float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

}  // namespace sglang::gptq_int3_gpu
