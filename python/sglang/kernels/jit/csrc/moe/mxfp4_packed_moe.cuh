// REQUIRED BUILD FLAG: none; never -use_fast_math, whose -ftz would flush the products of the smallest scales.
// A SwiGLU MoE over experts resident in packed MXFP4 (OCP E2M1 codes, one E8M0 scale per 32 input columns), for the
// few tokens of a speculative draft block. The weights are read as they are stored: no dense copy is written.
//
// Such a batch is bound by reading weights: a (5120, 2304) expert is 18.8 MB, and most tokens pick their own experts.
// So one lane streams whole 16-byte blocks (32 columns, one scale) straight into registers, and the tokens that share
// an expert share its decode. Four launches, none of which needs the host to know which experts were picked.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang {

namespace mxfp4_packed_moe {

inline constexpr uint32_t kMaxRoutes = 256;
inline constexpr uint32_t kNumWarps = 4;
inline constexpr uint32_t kNumThreads = kNumWarps * 32;
/// Outputs a warp computes at a time; a gate/up output takes two weight rows.
inline constexpr uint32_t kGateUpOutputs = 2;
inline constexpr uint32_t kDownOutputs = 4;
/// Input columns under one scale: the 16 bytes a lane loads at a time.
inline constexpr uint32_t kScaleColumns = 32;
/// The most routes that share one pass over an expert's weights; more registers would cost occupancy.
inline constexpr uint32_t kMaxShared = 4;

template <typename T>
struct Params {
  const T* x;                  // [tokens, hidden]
  const int64_t* expert_ids;   // [routes], token-major
  const float* route_weights;  // [routes]
  const uint8_t* w1;           // [experts, inter, hidden / 2]
  const uint8_t* w1_scale;     // [experts, inter, hidden / 32]
  const uint8_t* w3;
  const uint8_t* w3_scale;
  const uint8_t* w2;  // [experts, hidden, inter / 2]
  const uint8_t* w2_scale;
  T* out;                  // [tokens, hidden]
  int32_t* num_groups;     // [1]
  int32_t* group_start;    // [routes + 1]: a group's first rank; a group is the routes to one expert
  int32_t* rank_to_route;  // [routes]
  float* middle;           // [routes, inter]
  float* down;             // [routes, hidden]
  uint32_t tokens, top_k, routes, hidden, inter;
  float limit;
};

/// \brief Group the routes by expert: a stable sort of at most kMaxRoutes ids, one thread per route.
template <typename T>
__global__ __launch_bounds__(kMaxRoutes) void plan_kernel(const Params<T> __grid_constant__ p) {
  __shared__ int64_t key[kMaxRoutes];
  __shared__ int32_t order[kMaxRoutes];
  const uint32_t route = threadIdx.x;
  const bool active = route < p.routes;
  if (active) key[route] = p.expert_ids[route];
  __syncthreads();
  if (active) {
    const int64_t own = key[route];
    uint32_t rank = 0;
    for (uint32_t other = 0; other < p.routes; ++other)
      rank += key[other] < own || (key[other] == own && other < route);
    order[rank] = static_cast<int32_t>(route);
  }
  __syncthreads();
  if (!active) return;
  const uint32_t rank = threadIdx.x;
  const auto starts_group = [&](uint32_t at) { return at == 0 || key[order[at]] != key[order[at - 1]]; };
  uint32_t groups_before = 0;
  for (uint32_t at = 0; at < rank; ++at)
    groups_before += starts_group(at);
  const bool starts = starts_group(rank);
  p.rank_to_route[rank] = order[rank];
  if (starts) p.group_start[groups_before] = static_cast<int32_t>(rank);
  if (rank == p.routes - 1) {
    const uint32_t groups = groups_before + starts;
    p.group_start[groups] = static_cast<int32_t>(p.routes);
    *p.num_groups = static_cast<int32_t>(groups);
  }
}

/// \brief The eight E2M1 codes of `word`, low nibble first, as floats.
SGL_DEVICE void decode_word(uint32_t word, float (&w)[8]) {
  uint32_t half2[4];
  // The hardware conversion: one instruction per pair of codes.
  asm("{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
      "}"
      : "=r"(half2[0]), "=r"(half2[1]), "=r"(half2[2]), "=r"(half2[3])
      : "r"(word));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __half2 pair;
    memcpy(&pair, &half2[i], sizeof(pair));
    const float2 f = __half22float2(pair);
    w[2 * i] = f.x;
    w[2 * i + 1] = f.y;
  }
}

/// \brief 2 ** (e - 127) for an E8M0 byte; byte 0 is the subnormal 2 ** -127, which has no exponent-only bit pattern.
SGL_DEVICE float decode_scale(uint8_t e) {
  return __uint_as_float(e == 0 ? 0x00400000u : static_cast<uint32_t>(e) << 23);
}

SGL_DEVICE void load8(const float* __restrict__ src, float (&x)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(src));
  const float4 b = __ldg(reinterpret_cast<const float4*>(src) + 1);
  x[0] = a.x, x[1] = a.y, x[2] = a.z, x[3] = a.w;
  x[4] = b.x, x[5] = b.y, x[6] = b.z, x[7] = b.w;
}

SGL_DEVICE void load8(const bf16_t* __restrict__ src, float (&x)[8]) {
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(words[i] << 16);
    x[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
  }
}

/// \brief This lane's share of the dots of kRows weight rows with C input rows of `columns` values.
///
/// \param weight Each row's packed codes.
/// \param scale  Each row's E8M0 bytes.
/// \param input  Each input row.
/// \param acc    Receives the lane's partial dots.
template <uint32_t kRows, uint32_t C, typename X>
SGL_DEVICE void dot_rows(
    const uint8_t* const (&weight)[kRows],
    const uint8_t* const (&scale)[kRows],
    const X* const (&input)[C],
    uint32_t columns,
    uint32_t lane,
    float (&acc)[kRows][C]) {
  for (uint32_t block = lane; block < columns / kScaleColumns; block += 32) {
    uint4 codes[kRows];
    float factor[kRows];
    float partial[kRows][C];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      codes[r] = __ldg(reinterpret_cast<const uint4*>(weight[r]) + block);
      factor[r] = decode_scale(__ldg(scale[r] + block));
#pragma unroll
      for (uint32_t c = 0; c < C; ++c)
        partial[r][c] = 0.0f;
    }
#pragma unroll
    for (uint32_t word = 0; word < 4; ++word) {
      float x[C][8];
#pragma unroll
      for (uint32_t c = 0; c < C; ++c)
        load8(input[c] + block * kScaleColumns + word * 8, x[c]);
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        float w[8];
        decode_word(reinterpret_cast<const uint32_t*>(&codes[r])[word], w);
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i)
#pragma unroll
          for (uint32_t c = 0; c < C; ++c)
            partial[r][c] = __fmaf_rn(w[i], x[c][i], partial[r][c]);
      }
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r)
#pragma unroll
      for (uint32_t c = 0; c < C; ++c)
        acc[r][c] = __fmaf_rn(partial[r][c], factor[r], acc[r][c]);
  }
}

SGL_DEVICE float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

/// \brief silu(min(gate, limit)) * clamp(value, -limit, limit), with torch's silu.
SGL_DEVICE float swiglu(float gate, float value, float limit) {
  gate = gate > limit ? limit : gate;
  value = value > limit ? limit : (value < -limit ? -limit : value);
  return gate / (1.0f + expf(-gate)) * value;
}

template <uint32_t C, typename T>
SGL_DEVICE void gate_up(const Params<T>& p, const int32_t* routes, int64_t expert, uint32_t row, uint32_t lane) {
  const uint8_t* weight[2 * kGateUpOutputs];
  const uint8_t* scale[2 * kGateUpOutputs];
#pragma unroll
  for (uint32_t j = 0; j < kGateUpOutputs; ++j) {
    const int64_t at = expert * p.inter + row + j;
    weight[j] = p.w1 + at * (p.hidden / 2);
    scale[j] = p.w1_scale + at * (p.hidden / kScaleColumns);
    weight[kGateUpOutputs + j] = p.w3 + at * (p.hidden / 2);
    scale[kGateUpOutputs + j] = p.w3_scale + at * (p.hidden / kScaleColumns);
  }
  const T* input[C];
#pragma unroll
  for (uint32_t c = 0; c < C; ++c)
    input[c] = p.x + static_cast<int64_t>(routes[c] / p.top_k) * p.hidden;
  float acc[2 * kGateUpOutputs][C] = {};
  dot_rows<2 * kGateUpOutputs, C>(weight, scale, input, p.hidden, lane, acc);
#pragma unroll
  for (uint32_t j = 0; j < kGateUpOutputs; ++j)
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) {
      const float v = swiglu(warp_sum(acc[j][c]), warp_sum(acc[kGateUpOutputs + j][c]), p.limit);
      if (lane == j * C + c) p.middle[static_cast<int64_t>(routes[c]) * p.inter + row + j] = v;
    }
}

template <uint32_t C, typename T>
SGL_DEVICE void down(const Params<T>& p, const int32_t* routes, int64_t expert, uint32_t row, uint32_t lane) {
  const uint8_t* weight[kDownOutputs];
  const uint8_t* scale[kDownOutputs];
#pragma unroll
  for (uint32_t j = 0; j < kDownOutputs; ++j) {
    const int64_t at = expert * p.hidden + row + j;
    weight[j] = p.w2 + at * (p.inter / 2);
    scale[j] = p.w2_scale + at * (p.inter / kScaleColumns);
  }
  const float* input[C];
#pragma unroll
  for (uint32_t c = 0; c < C; ++c)
    input[c] = p.middle + static_cast<int64_t>(routes[c]) * p.inter;
  float acc[kDownOutputs][C] = {};
  dot_rows<kDownOutputs, C>(weight, scale, input, p.inter, lane, acc);
#pragma unroll
  for (uint32_t j = 0; j < kDownOutputs; ++j)
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) {
      const float v = warp_sum(acc[j][c]);
      if (lane == j * C + c) p.down[static_cast<int64_t>(routes[c]) * p.hidden + row + j] = v;
    }
}

/// Calls f(integral_constant<C>, rank) over [rank, last), C = kMax at a time and then the remainder at once.
template <uint32_t kMax, typename F>
SGL_DEVICE void for_shared(int32_t rank, int32_t last, const F& f) {
  for (; last - rank >= static_cast<int32_t>(kMax); rank += kMax)
    f(std::integral_constant<uint32_t, kMax>{}, rank);
  if constexpr (kMax > 1)
    if (rank < last) for_shared<kMax - 1>(rank, last, f);
}

/// \brief The two weight passes. The blocks stride over (group, output column) items, because only the GPU knows how
/// many experts were picked: a grid sized for all of them would be mostly empty blocks.
///
/// \tparam kDown False for gate/up into `middle`, true for w2 into `down`.
template <bool kDown, typename T>
__global__ __launch_bounds__(kNumThreads) void weight_pass_kernel(const Params<T> __grid_constant__ p) {
  constexpr uint32_t kOutputs = kDown ? kDownOutputs : kGateUpOutputs;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t columns = (kDown ? p.hidden : p.inter) / (kNumWarps * kOutputs);
  const uint32_t items = static_cast<uint32_t>(*p.num_groups) * columns;
  for (uint32_t item = blockIdx.x; item < items; item += gridDim.x) {
    const uint32_t group = item / columns;
    const uint32_t row = (item % columns * kNumWarps + warp) * kOutputs;
    const int32_t first = p.group_start[group], last = p.group_start[group + 1];
    const int64_t expert = p.expert_ids[p.rank_to_route[first]];
    for_shared<kMaxShared>(first, last, [&](auto shared, int32_t rank) {
      constexpr uint32_t C = decltype(shared)::value;
      int32_t routes[C];
#pragma unroll
      for (uint32_t c = 0; c < C; ++c)
        routes[c] = p.rank_to_route[rank + c];
      if constexpr (kDown) {
        down<C>(p, routes, expert, row, lane);
      } else {
        gate_up<C>(p, routes, expert, row, lane);
      }
    });
  }
}

/// \brief Each token's weighted sum over its routes, in slot order, so the result does not depend on the grouping.
template <typename T>
__global__ __launch_bounds__(kNumThreads) void combine_kernel(const Params<T> __grid_constant__ p) {
  const uint32_t at = blockIdx.x * kNumThreads + threadIdx.x;
  if (at >= p.tokens * p.hidden) return;
  const uint32_t token = at / p.hidden;
  const uint32_t column = at % p.hidden;
  float sum = 0.0f;
  for (uint32_t route = token * p.top_k; route < (token + 1) * p.top_k; ++route)
    sum = __fmaf_rn(p.down[static_cast<int64_t>(route) * p.hidden + column], p.route_weights[route], sum);
  p.out[at] = device::cast<T>(sum);
}

template <typename T>
inline void
launch_weight_pass(void (*kernel)(const Params<T>), uint32_t max_items, const Params<T>& p, const DLDevice& device) {
  const uint32_t resident =
      host::runtime::get_blocks_per_sm(kernel, kNumThreads) * host::runtime::get_sm_count(device.device_id);
  host::LaunchKernel(std::max(1u, std::min(max_items, resident)), kNumThreads, device)(kernel, p);
}

}  // namespace mxfp4_packed_moe

/// \brief out[t] = sum over k of weights[t, k] * w2(silu(min(w1 x, limit)) * clamp(w3 x, -limit, limit)), with expert
/// expert_ids[t, k]'s packed weights.
///
/// \tparam T            fp32_t | bf16_t, the dtype of `x` and `out`; the arithmetic is FP32.
/// \param x             [tokens, hidden].
/// \param expert_ids    [tokens, top_k] int64 in [0, experts); like any index tensor on the GPU, it is not checked.
/// \param weights       [tokens, top_k] FP32, used as given.
/// \param w1, w3        [experts, inter, hidden / 2] uint8, the low nibble in the even column.
/// \param w1_scale, w3_scale [experts, inter, hidden / 32] uint8 E8M0.
/// \param w2, w2_scale  [experts, hidden, inter / 2] and [experts, hidden, inter / 32].
/// \param out           [tokens, hidden].
/// \param plan          [2 * routes + 2] int32 scratch, routes = tokens * top_k <= kMaxRoutes.
/// \param middle, down  [routes, inter] and [routes, hidden] FP32 scratch.
/// \param limit         The SwiGLU clamp.
template <typename T>
void mxfp4_packed_moe_apply(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w1_scale,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView w3_scale,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView plan,
    tvm::ffi::TensorView middle,
    tvm::ffi::TensorView down,
    double limit) {
  using namespace host;
  using namespace mxfp4_packed_moe;
  static_assert(SGL_CUDA_ARCH >= 1000, "the E2M1 conversion needs a Blackwell GPU");

  auto M = SymbolicSize{"tokens"};
  auto K = SymbolicSize{"top_k"};
  auto H = SymbolicSize{"hidden"};
  auto E = SymbolicSize{"experts"};
  auto I = SymbolicSize{"inter"};
  auto half_hidden = SymbolicSize{"hidden / 2"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, H}).with_dtype<T>().template with_device<kDLCUDA>(device).ensure_alignment(16).verify(x).verify(
      out);
  TensorMatcher({M, K}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(expert_ids);
  TensorMatcher({M, K}).with_dtype<float>().with_device<kDLCUDA>(device).verify(weights);
  TensorMatcher({E, I, half_hidden})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(w1)
      .verify(w3);
  const int64_t tokens = M.unwrap(), top_k = K.unwrap(), hidden = H.unwrap(), inter = I.unwrap();
  const int64_t routes = tokens * top_k;
  CHECK_HOST(0 < routes && routes <= kMaxRoutes) << "tokens * top_k must be 1.." << kMaxRoutes << ", got " << routes;
  CHECK_HOST(hidden % kScaleColumns == 0 && inter % kScaleColumns == 0)
      << "hidden and inter must be multiples of 32, got " << hidden << " and " << inter;
  CHECK_HOST(half_hidden.unwrap() * 2 == hidden)
      << "w1 packs " << half_hidden.unwrap() * 2 << " columns, x has " << hidden;
  CHECK_HOST(std::isfinite(limit) && limit > 0) << "limit must be finite and positive, got " << limit;
  const int64_t hidden_scales = hidden / kScaleColumns, inter_scales = inter / kScaleColumns, half_inter = inter / 2;
  TensorMatcher({E, I, hidden_scales})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .verify(w1_scale)
      .verify(w3_scale);
  TensorMatcher({E, H, half_inter}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(w2);
  TensorMatcher({E, H, inter_scales}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w2_scale);
  const int64_t plan_size = 2 * routes + 2;
  TensorMatcher({plan_size}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(plan);
  TensorMatcher({routes, inter}).with_dtype<float>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(middle);
  TensorMatcher({routes, hidden}).with_dtype<float>().with_device<kDLCUDA>(device).verify(down);

  Params<T> p{};
  p.x = static_cast<const T*>(x.data_ptr());
  p.expert_ids = static_cast<const int64_t*>(expert_ids.data_ptr());
  p.route_weights = static_cast<const float*>(weights.data_ptr());
  p.w1 = static_cast<const uint8_t*>(w1.data_ptr());
  p.w1_scale = static_cast<const uint8_t*>(w1_scale.data_ptr());
  p.w3 = static_cast<const uint8_t*>(w3.data_ptr());
  p.w3_scale = static_cast<const uint8_t*>(w3_scale.data_ptr());
  p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
  p.w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr());
  p.out = static_cast<T*>(out.data_ptr());
  p.num_groups = static_cast<int32_t*>(plan.data_ptr());
  p.group_start = p.num_groups + 1;
  p.rank_to_route = p.group_start + routes + 1;
  p.middle = static_cast<float*>(middle.data_ptr());
  p.down = static_cast<float*>(down.data_ptr());
  p.tokens = static_cast<uint32_t>(tokens);
  p.top_k = static_cast<uint32_t>(top_k);
  p.routes = static_cast<uint32_t>(routes);
  p.hidden = static_cast<uint32_t>(hidden);
  p.inter = static_cast<uint32_t>(inter);
  p.limit = static_cast<float>(limit);

  const DLDevice dev = device.unwrap();
  // The warps' outputs tile a row dimension: 8 and 16 a block, both divisors of 32.
  static_assert(kScaleColumns % (kNumWarps * kGateUpOutputs) == 0 && kScaleColumns % (kNumWarps * kDownOutputs) == 0);
  LaunchKernel(1, kMaxRoutes, dev)(plan_kernel<T>, p);
  launch_weight_pass<T>(weight_pass_kernel<false, T>, p.routes * (p.inter / (kNumWarps * kGateUpOutputs)), p, dev);
  launch_weight_pass<T>(weight_pass_kernel<true, T>, p.routes * (p.hidden / (kNumWarps * kDownOutputs)), p, dev);
  LaunchKernel(div_ceil(p.tokens * p.hidden, kNumThreads), kNumThreads, dev)(combine_kernel<T>, p);
}

}  // namespace sglang
