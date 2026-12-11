// REQUIRED BUILD FLAG: none; never -use_fast_math (gpu_decode16.cuh).
// The GPTQ INT3 in-graph decode MoE: 1-4 tokens over hot-cache slots, after exl3_moe_route_tables
// (moe/exl3/exl3_route_tables.cuh), whose tables it reads unchanged and whose seeded output (zero, or the CPU lanes'
// partials) it adds to. Two launches, no host sync: gate/up into a [routes, inter] scratch, then down summed per token.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "../expert_stream/tensor_checks.h"
#include "gpu_decode16.cuh"
#include <cmath>
#include <cuda_fp16.h>
#include <stdint.h>

namespace sglang::gptq_int3_gpu {

inline constexpr int kDecodeMaxTokens = 4;
inline constexpr int kDecodeMaxRoutes = 32;
inline constexpr int kDecodeWarps = 4;
// Output rows per warp: gate/up computes kGateUpOutputs outputs (twice as many weight rows), down kDownRows.
inline constexpr int kGateUpOutputs = 2;
inline constexpr int kDownRows = 4;
// A lane reads 16 weights of a row per step (a 4-byte low2 word), so a warp covers 512.
inline constexpr int kWarpStep = 512;

struct DecodeParams {
  const __half* x16;          // [tokens, hidden]
  float* out;                 // [tokens, hidden], seeded by the route tables
  float* middle;              // [routes, inter], by rank
  const int64_t* expert_count;  // [slots + 1]
  const int64_t* start;       // det[0]: each slot's first rank
  const int64_t* remap;       // [routes], token-major
  const int64_t* inv_order;   // [routes]: each route's rank
  const int64_t* token_sorted;  // [routes]: each rank's token
  const __half* weight_sorted;  // [routes]: each rank's weight times keep
  const int64_t* tables[6];   // each slot's slab address, in row_layout.h's order
  int32_t routes, slots, tokens, hidden, inter;
  float act_limit;
};

// A slot's route counts and starts make a route a GPU route only when its slot is real and counted: the route tables
// count 0 for a CPU lane's slot and for every slot when keep is 0.
SGL_DEVICE bool gpu_route(const DecodeParams& p, int64_t slot) {
  return slot >= 0 && slot < p.slots && p.expert_count[slot] > 0;
}

template <int C>
SGL_DEVICE void load_x16(const __half* x16, const int64_t (&token)[C], int hidden, int k0, float (&x)[C][16]) {
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const uint4* src = reinterpret_cast<const uint4*>(x16 + token[c] * hidden + k0);
    const uint4 raw[2] = {__ldg(src), __ldg(src + 1)};
    const __half2* h = reinterpret_cast<const __half2*>(raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 f = __half22float2(h[j]);
      x[c][2 * j] = f.x;
      x[c][2 * j + 1] = f.y;
    }
  }
}

template <int C>
SGL_DEVICE void load_middle(const float* middle, int64_t rank, int inter, int k0, float (&x)[C][16]) {
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const float4* src = reinterpret_cast<const float4*>(middle + (rank + c) * inter + k0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 f = src[j];
      x[c][4 * j] = f.x;
      x[c][4 * j + 1] = f.y;
      x[c][4 * j + 2] = f.z;
      x[c][4 * j + 3] = f.w;
    }
  }
}

// Rows `rows` (row indices into the slot's projection, `width` weights each) against C inputs, from k0 on.
template <int C, int R>
SGL_DEVICE void dot_rows(
    const uint8_t* low2, const uint8_t* high1, const __half* scales, const int (&rows)[R], int width, int k0,
    const float (&x)[C][16], float (&acc)[R][C]) {
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int64_t row = rows[j];
    const uint32_t lo = __ldg(reinterpret_cast<const uint32_t*>(low2 + row * (width / 4) + k0 / 4));
    const uint32_t hi = __ldg(reinterpret_cast<const uint16_t*>(high1 + row * (width / 8) + k0 / 8));
    const __half s = __ldg(scales + row * (width / 128) + k0 / 128);
    dot16<C>(lo, hi, __half2half2(s), x, acc[j]);
  }
}

// C ranks from `rank`, all routes of `slot`: gate and up for this warp's outputs, SwiGLU into `middle`.
template <int C>
SGL_DEVICE void gate_up_ranks(const DecodeParams& p, int64_t slot, int64_t rank, int n0, int lane) {
  const auto* low2 = reinterpret_cast<const uint8_t*>(p.tables[0][slot]);
  const auto* high1 = reinterpret_cast<const uint8_t*>(p.tables[1][slot]);
  const auto* scales = reinterpret_cast<const __half*>(p.tables[2][slot]);
  int64_t token[C];
#pragma unroll
  for (int c = 0; c < C; ++c)
    token[c] = p.token_sorted[rank + c];
  // Gate rows n0.., then their up rows, which follow the inter gate rows.
  int rows[2 * kGateUpOutputs];
#pragma unroll
  for (int j = 0; j < kGateUpOutputs; ++j) {
    rows[j] = n0 + j;
    rows[kGateUpOutputs + j] = p.inter + n0 + j;
  }
  float acc[2 * kGateUpOutputs][C] = {};
#pragma unroll 2
  for (int k0 = lane * 16; k0 < p.hidden; k0 += kWarpStep) {
    float x[C][16];
    load_x16<C>(p.x16, token, p.hidden, k0, x);
    dot_rows<C, 2 * kGateUpOutputs>(low2, high1, scales, rows, p.hidden, k0, x, acc);
  }
#pragma unroll
  for (int j = 0; j < kGateUpOutputs; ++j)
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float v = swiglu(warp_sum(acc[j][c]), warp_sum(acc[kGateUpOutputs + j][c]), p.act_limit);
      if (lane == j * C + c) p.middle[(rank + c) * p.inter + n0 + j] = v;
    }
}

/// \brief Gate/up of every GPU route, grouped by slot: block (x, y) computes outputs
/// [x * kDecodeWarps * kGateUpOutputs, +kDecodeWarps * kGateUpOutputs) for route y's slot when y is its first route.
__global__ __launch_bounds__(kDecodeWarps * 32) void gptq_int3_moe_gate_up_kernel(const DecodeParams __grid_constant__ p) {
  const int route = blockIdx.y;
  const int64_t slot = p.remap[route];
  if (!gpu_route(p, slot)) return;
  const int64_t first = p.start[slot];
  if (p.inv_order[route] != first) return;
  const int64_t last = first + p.expert_count[slot];
  const int lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kDecodeWarps + threadIdx.x / 32) * kGateUpOutputs;
  // A slot's ranks are consecutive; tokens sharing it share each decoded weight.
  for (int64_t rank = first; rank < last; rank += kDecodeMaxTokens) {
    switch (last - rank) {
      case 1: gate_up_ranks<1>(p, slot, rank, n0, lane); break;
      case 2: gate_up_ranks<2>(p, slot, rank, n0, lane); break;
      case 3: gate_up_ranks<3>(p, slot, rank, n0, lane); break;
      default: gate_up_ranks<4>(p, slot, rank, n0, lane); break;
    }
  }
}

// C ranks from `rank` of `slot`: down rows n0.. into each rank's token's sum, weighted.
template <int C>
SGL_DEVICE void down_ranks(
    const DecodeParams& p, int64_t slot, int rank, int n0, int lane, const int32_t* rank_token,
    const float* rank_weight, float (&sum)[kDownRows][kDecodeMaxTokens]) {
  const auto* low2 = reinterpret_cast<const uint8_t*>(p.tables[3][slot]);
  const auto* high1 = reinterpret_cast<const uint8_t*>(p.tables[4][slot]);
  const auto* scales = reinterpret_cast<const __half*>(p.tables[5][slot]);
  int rows[kDownRows];
#pragma unroll
  for (int j = 0; j < kDownRows; ++j)
    rows[j] = n0 + j;
  float acc[kDownRows][C] = {};
#pragma unroll 2
  for (int k0 = lane * 16; k0 < p.inter; k0 += kWarpStep) {
    float x[C][16];
    load_middle<C>(p.middle, rank, p.inter, k0, x);
    dot_rows<C, kDownRows>(low2, high1, scales, rows, p.inter, k0, x, acc);
  }
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int token = rank_token[rank + c];
    const float weight = rank_weight[rank + c];
#pragma unroll
    for (int j = 0; j < kDownRows; ++j) {
      // The CPU kernel's FP16 down output, times the route weight, into its token's fp32 sum.
      const float routed = __fmul_rn(round_half(warp_sum(acc[j][c])), weight);
#pragma unroll
      for (int t = 0; t < kDecodeMaxTokens; ++t)
        if (t == token) sum[j][t] = __fadd_rn(sum[j][t], routed);
    }
  }
}

/// \brief Down of every GPU route plus the per-token sum: block x computes outputs
/// [x * kDecodeWarps * kDownRows, +kDecodeWarps * kDownRows) over all GPU slots in rank order, then adds each token's
/// sum to the seeded output once. One writer per output element, so the result is deterministic.
__global__ __launch_bounds__(kDecodeWarps * 32) void gptq_int3_moe_down_kernel(const DecodeParams __grid_constant__ p) {
  __shared__ int64_t rank_slot[kDecodeMaxRoutes];
  __shared__ int32_t rank_token[kDecodeMaxRoutes];
  __shared__ float rank_weight[kDecodeMaxRoutes];
  const int top_k = p.routes / p.tokens;
  for (int route = threadIdx.x; route < p.routes; route += blockDim.x) {
    const int64_t slot = p.remap[route];
    const int64_t rank = p.inv_order[route];
    rank_slot[rank] = gpu_route(p, slot) ? slot : -1;
    rank_token[rank] = route / top_k;
    rank_weight[rank] = __half2float(p.weight_sorted[rank]);
  }
  __syncthreads();
  const int lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * kDecodeWarps + threadIdx.x / 32) * kDownRows;
  float sum[kDownRows][kDecodeMaxTokens] = {};
  for (int rank = 0; rank < p.routes;) {
    const int64_t slot = rank_slot[rank];
    int end = rank + 1;
    while (end < p.routes && end - rank < kDecodeMaxTokens && rank_slot[end] == slot)
      ++end;
    if (slot >= 0) {
      switch (end - rank) {
        case 1: down_ranks<1>(p, slot, rank, n0, lane, rank_token, rank_weight, sum); break;
        case 2: down_ranks<2>(p, slot, rank, n0, lane, rank_token, rank_weight, sum); break;
        case 3: down_ranks<3>(p, slot, rank, n0, lane, rank_token, rank_weight, sum); break;
        default: down_ranks<4>(p, slot, rank, n0, lane, rank_token, rank_weight, sum); break;
      }
    }
    rank = end;
  }
#pragma unroll
  for (int j = 0; j < kDownRows; ++j)
#pragma unroll
    for (int t = 0; t < kDecodeMaxTokens; ++t)
      if (lane == j * kDecodeMaxTokens + t && t < p.tokens) {
        float* dst = p.out + static_cast<int64_t>(t) * p.hidden + n0 + j;
        // The CPU kernel adds its seed last: sum of the routes, then plus the output it accumulates into.
        *dst = __fadd_rn(sum[j][t], *dst);
      }
}

/// \brief Checked launcher of the GPTQ INT3 in-graph decode MoE over hot-cache slots.
///
/// Every argument but the six slab tables and `middle` is what exl3_moe_route_tables wrote for these tokens.
/// \param x16           [tokens, hidden] fp16, the staged input; 1 <= tokens <= 4.
/// \param out           [tokens, hidden] fp32, seeded by the route tables; the GPU routes' sums are added.
/// \param middle        [routes, inter] fp32 scratch.
/// \param expert_count  [slots + 1] int64 route count per slot.
/// \param det           [3, slots + 1] int64; row 0 holds each slot's first rank.
/// \param remap64       [routes] int64 slots, token-major; routes = tokens * top_k <= 32.
/// \param inv_order     [routes] int64, each route's rank.
/// \param token_sorted  [routes] int64, each rank's token.
/// \param weight_sorted [routes] fp16, each rank's weight times keep.
/// \param w13_low2 ... w2_scales  [slots] int64: each slot's slab address, row-major [rows][K / 4], [rows][K / 8],
///                      fp16 [rows][K / 128], gate rows then up rows for w13.
/// \param act_limit     SwiGLU clamp, 0 for none.
inline void gptq_int3_moe_decode(
    tvm::ffi::TensorView x16,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView middle,
    tvm::ffi::TensorView expert_count,
    tvm::ffi::TensorView det,
    tvm::ffi::TensorView remap64,
    tvm::ffi::TensorView inv_order,
    tvm::ffi::TensorView token_sorted,
    tvm::ffi::TensorView weight_sorted,
    tvm::ffi::TensorView w13_low2,
    tvm::ffi::TensorView w13_high1,
    tvm::ffi::TensorView w13_scales,
    tvm::ffi::TensorView w2_low2,
    tvm::ffi::TensorView w2_high1,
    tvm::ffi::TensorView w2_scales,
    double act_limit) {
  using namespace host;
  using expert_stream::verify_named;
  auto M = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"hidden"};
  auto I = SymbolicSize{"inter"};
  auto R = SymbolicSize{"routes"};
  auto S = SymbolicSize{"slots"};
  auto C = SymbolicSize{"slots + 1"};
  auto device = SymbolicDevice{};
  verify_named("x16", TensorMatcher({M, H}).with_dtype<fp16_t>().with_device<kDLCUDA>(device), x16);
  verify_named("out", TensorMatcher({M, H}).with_dtype<float>().with_device<kDLCUDA>(device), out);
  verify_named("middle", TensorMatcher({R, I}).with_dtype<float>().with_device<kDLCUDA>(device), middle);
  verify_named("expert_count", TensorMatcher({C}).with_dtype<int64_t>().with_device<kDLCUDA>(device), expert_count);
  verify_named("det", TensorMatcher({3, C}).with_dtype<int64_t>().with_device<kDLCUDA>(device), det);
  verify_named("remap64", TensorMatcher({R}).with_dtype<int64_t>().with_device<kDLCUDA>(device), remap64);
  verify_named("inv_order", TensorMatcher({R}).with_dtype<int64_t>().with_device<kDLCUDA>(device), inv_order);
  verify_named("token_sorted", TensorMatcher({R}).with_dtype<int64_t>().with_device<kDLCUDA>(device), token_sorted);
  verify_named("weight_sorted", TensorMatcher({R}).with_dtype<fp16_t>().with_device<kDLCUDA>(device), weight_sorted);
  const tvm::ffi::TensorView tables[6] = {w13_low2, w13_high1, w13_scales, w2_low2, w2_high1, w2_scales};
  const char* names[6] = {"w13_low2", "w13_high1", "w13_scales", "w2_low2", "w2_high1", "w2_scales"};
  for (int k = 0; k < 6; ++k)
    verify_named(names[k], TensorMatcher({S}).with_dtype<int64_t>().with_device<kDLCUDA>(device), tables[k]);
  const int64_t tokens = M.unwrap(), hidden = H.unwrap(), inter = I.unwrap(), routes = R.unwrap();
  CHECK_HOST(C.unwrap() == S.unwrap() + 1) << "expert_count and det have slots + 1 columns, got " << C.unwrap()
                                           << " for " << S.unwrap() << " slots";
  CHECK_HOST(1 <= tokens && tokens <= kDecodeMaxTokens) << "decode takes 1-4 tokens, got " << tokens;
  CHECK_HOST(routes % tokens == 0 && routes <= kDecodeMaxRoutes)
      << "routes must be tokens * top_k and at most 32, got " << routes << " for " << tokens << " tokens";
  CHECK_HOST(hidden > 0 && inter > 0 && hidden % kWarpStep == 0 && inter % kWarpStep == 0)
      << "hidden and inter must be positive multiples of 512, got " << hidden << " and " << inter;
  CHECK_HOST(std::isfinite(act_limit) && act_limit >= 0) << "act_limit must be finite and >= 0, got " << act_limit;
  DecodeParams p{};
  p.x16 = static_cast<const __half*>(x16.data_ptr());
  p.out = static_cast<float*>(out.data_ptr());
  p.middle = static_cast<float*>(middle.data_ptr());
  p.expert_count = static_cast<const int64_t*>(expert_count.data_ptr());
  p.start = static_cast<const int64_t*>(det.data_ptr());
  p.remap = static_cast<const int64_t*>(remap64.data_ptr());
  p.inv_order = static_cast<const int64_t*>(inv_order.data_ptr());
  p.token_sorted = static_cast<const int64_t*>(token_sorted.data_ptr());
  p.weight_sorted = static_cast<const __half*>(weight_sorted.data_ptr());
  for (int k = 0; k < 6; ++k)
    p.tables[k] = static_cast<const int64_t*>(tables[k].data_ptr());
  p.routes = static_cast<int32_t>(routes);
  p.slots = static_cast<int32_t>(S.unwrap());
  p.tokens = static_cast<int32_t>(tokens);
  p.hidden = static_cast<int32_t>(hidden);
  p.inter = static_cast<int32_t>(inter);
  p.act_limit = static_cast<float>(act_limit);
  const DLDevice dev = device.unwrap();
  const dim3 gate_up_grid(static_cast<uint32_t>(inter / (kDecodeWarps * kGateUpOutputs)), static_cast<uint32_t>(routes));
  LaunchKernel(gate_up_grid, kDecodeWarps * 32, dev)(gptq_int3_moe_gate_up_kernel, p);
  LaunchKernel(static_cast<uint32_t>(hidden / (kDecodeWarps * kDownRows)), kDecodeWarps * 32, dev)(
      gptq_int3_moe_down_kernel, p);
}

}  // namespace sglang::gptq_int3_gpu
