// REQUIRED BUILD FLAG: none; never -use_fast_math (gpu_decode16.cuh).
// The GPTQ INT3 prefill MoE over gathered rows: one expert's routes per call, gate/up into a scratch, then down added
// into the fp32 output. A token routes an expert at most once, so one expert's down has one writer per output element,
// and calls in stream order add experts in the caller's order.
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
#include <mutex>
#include <stdint.h>
#include <utility>

namespace sglang::gptq_int3_gpu {

// A block decodes kTileRows weight rows a 128-weight group at a time into shared memory and dots them with
// kTileRoutes routes' inputs; each thread owns 4 rows x 2 routes.
inline constexpr int kTileRows = 64;
inline constexpr int kTileRoutes = 32;
inline constexpr int kGroup = 128;
inline constexpr int kPrefillThreads = 256;
// The odd row stride keeps a warp's reads of 16 rows at one k on distinct banks. Past the 48 KiB static limit.
inline constexpr size_t kPrefillSmemBytes = (kTileRows + kTileRoutes) * (kGroup + 1) * sizeof(float);

struct PrefillParams {
  const __half* x16;          // [tokens, hidden]
  float* out;                 // [tokens, hidden]
  float* middle;              // [>= routes, inter]
  const int64_t* tokens;      // [routes]
  const int64_t* kslots;      // [routes]: the route's top-k position
  const float* topk_weights;  // [tokens, top_k]
  const uint8_t* low2;        // the projection's planes: w13's for gate/up, w2's for down
  const uint8_t* high1;
  const __half* scales;
  int32_t routes, top_k, hidden, inter;
  float act_limit;
};

// Tile row s (0..63) as a weight row: gate/up tiles take 32 outputs, gate rows then their up rows.
template <bool kGateUp>
SGL_DEVICE int64_t tile_row(const PrefillParams& p, int s) {
  if constexpr (kGateUp)
    return s < kTileRows / 2 ? blockIdx.x * (kTileRows / 2) + s : p.inter + blockIdx.x * (kTileRows / 2) + s - 32;
  else
    return static_cast<int64_t>(blockIdx.x) * kTileRows + s;
}

template <bool kGateUp>
SGL_DEVICE void load_group(
    const PrefillParams& p, int g, int width, float (*ws)[kGroup + 1], float (*xs)[kGroup + 1]) {
  // Weights: kTileRows rows x 8 runs of 16.
  for (int q = threadIdx.x; q < kTileRows * (kGroup / 16); q += kPrefillThreads) {
    const int s = q / (kGroup / 16), run = q % (kGroup / 16);
    const int64_t row = tile_row<kGateUp>(p, s);
    const int64_t k = static_cast<int64_t>(g) * kGroup + run * 16;
    const uint32_t lo = *reinterpret_cast<const uint32_t*>(p.low2 + row * (width / 4) + k / 4);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p.high1 + row * (width / 8) + k / 8);
    float w[16];
    decode16(lo, hi, __half2half2(p.scales[row * (width / kGroup) + g]), w);
#pragma unroll
    for (int j = 0; j < 16; ++j)
      ws[s][run * 16 + j] = w[j];
  }
  // Inputs: x for gate/up, the route's FP16-rounded middle for down; zero past the last route.
  const int r0 = blockIdx.y * kTileRoutes;
  for (int q = threadIdx.x; q < kTileRoutes * kGroup; q += kPrefillThreads) {
    const int r = q / kGroup, k = q % kGroup;
    float v = 0.0f;
    if (r0 + r < p.routes) {
      if constexpr (kGateUp)
        v = __half2float(p.x16[p.tokens[r0 + r] * p.hidden + static_cast<int64_t>(g) * kGroup + k]);
      else
        v = p.middle[static_cast<int64_t>(r0 + r) * p.inter + static_cast<int64_t>(g) * kGroup + k];
    }
    xs[r][k] = v;
  }
}

/// \brief One expert's gate/up (kGateUp) or down over its routes; see gptq_int3_moe_prefill_expert.
template <bool kGateUp>
__global__ __launch_bounds__(kPrefillThreads) void gptq_int3_prefill_kernel(const PrefillParams __grid_constant__ p) {
  extern __shared__ float smem[];
  auto* ws = reinterpret_cast<float(*)[kGroup + 1]>(smem);
  auto* xs = ws + kTileRows;
  const int width = kGateUp ? p.hidden : p.inter;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  // Rows 2tx, 2tx + 1 and the same two of the tile's second half: for gate/up, a gate output and its up row.
  const int s[4] = {2 * tx, 2 * tx + 1, kTileRows / 2 + 2 * tx, kTileRows / 2 + 2 * tx + 1};
  float acc[4][2] = {};
  for (int g = 0; g < width / kGroup; ++g) {
    load_group<kGateUp>(p, g, width, ws, xs);
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < kGroup; ++k) {
      const float x0 = xs[2 * ty][k], x1 = xs[2 * ty + 1][k];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w = ws[s[j]][k];
        acc[j][0] = __fmaf_rn(w, x0, acc[j][0]);
        acc[j][1] = __fmaf_rn(w, x1, acc[j][1]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int route = blockIdx.y * kTileRoutes + 2 * ty + c;
    if (route >= p.routes) continue;
    if constexpr (kGateUp) {
      float* middle = p.middle + static_cast<int64_t>(route) * p.inter + blockIdx.x * (kTileRows / 2);
      middle[s[0]] = swiglu(acc[0][c], acc[2][c], p.act_limit);
      middle[s[1]] = swiglu(acc[1][c], acc[3][c], p.act_limit);
    } else {
      const int64_t token = p.tokens[route];
      const float weight = p.topk_weights[token * p.top_k + p.kslots[route]];
      float* out = p.out + token * p.hidden + static_cast<int64_t>(blockIdx.x) * kTileRows;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        out[s[j]] = __fadd_rn(out[s[j]], __fmul_rn(round_half(acc[j][c]), weight));
    }
  }
}

inline constexpr int kMaxDevices = 64;

/// \brief Lets both prefill kernels take kPrefillSmemBytes of dynamic shared memory on `device`, once per device: the
/// attribute is per device, so a process-wide flag would leave every device but the first refusing the launch.
inline void enable_prefill_smem(int32_t device) {
  CHECK_HOST(0 <= device && device < kMaxDevices) << "CUDA device ordinal " << device << " is out of range";
  static std::once_flag configured[kMaxDevices];
  std::call_once(configured[device], [device] {
    int current = 0;
    CHECK_CUDA(cudaGetDevice(&current));
    cudaError_t status = cudaSetDevice(device);
    if (status == cudaSuccess)
      status = cudaFuncSetAttribute(
          gptq_int3_prefill_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int{kPrefillSmemBytes});
    if (status == cudaSuccess)
      status = cudaFuncSetAttribute(
          gptq_int3_prefill_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int{kPrefillSmemBytes});
    CHECK_CUDA(cudaSetDevice(current));
    // A throw leaves the flag unset, so the next launch on this device tries again.
    CHECK_CUDA(status) << "setting the prefill kernels' shared memory on device " << device;
  });
}

/// \brief Checked launcher: one expert's routes over its gathered rows, added into `out` (the CPU kernel's math).
///
/// \param out          [tokens, hidden] fp32; each route adds weight * its FP16 down output.
/// \param x16          [tokens, hidden] fp16.
/// \param topk_weights [tokens, top_k] fp32.
/// \param route_tokens [routes] int64, the expert's routes' tokens, each at most once; routes >= 1.
/// \param route_kslots [routes] int64, their top-k positions.
/// \param middle       [>= routes, inter] fp32 scratch.
/// \param w13_low2, w13_high1, w13_scales  [2 * inter, hidden / 4] uint8, [2 * inter, hidden / 8] uint8,
///                     [2 * inter, hidden / 128] fp16: gate rows then up rows.
/// \param w2_low2, w2_high1, w2_scales     [hidden, inter / 4] uint8, [hidden, inter / 8] uint8,
///                     [hidden, inter / 128] fp16.
/// \param act_limit    SwiGLU clamp, 0 for none.
inline void gptq_int3_moe_prefill_expert(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x16,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView route_tokens,
    tvm::ffi::TensorView route_kslots,
    tvm::ffi::TensorView middle,
    tvm::ffi::TensorView w13_low2,
    tvm::ffi::TensorView w13_high1,
    tvm::ffi::TensorView w13_scales,
    tvm::ffi::TensorView w2_low2,
    tvm::ffi::TensorView w2_high1,
    tvm::ffi::TensorView w2_scales,
    double act_limit) {
  using namespace host;
  using expert_stream::verify_named;
  auto T = SymbolicSize{"tokens"};
  auto H = SymbolicSize{"hidden"};
  auto K = SymbolicSize{"top_k"};
  auto R = SymbolicSize{"routes"};
  auto MR = SymbolicSize{"middle rows"};
  auto I = SymbolicSize{"inter"};
  auto device = SymbolicDevice{};
  verify_named("out", TensorMatcher({T, H}).with_dtype<float>().with_device<kDLCUDA>(device), out);
  verify_named("x16", TensorMatcher({T, H}).with_dtype<fp16_t>().with_device<kDLCUDA>(device), x16);
  verify_named("topk_weights", TensorMatcher({T, K}).with_dtype<float>().with_device<kDLCUDA>(device), topk_weights);
  verify_named("route_tokens", TensorMatcher({R}).with_dtype<int64_t>().with_device<kDLCUDA>(device), route_tokens);
  verify_named("route_kslots", TensorMatcher({R}).with_dtype<int64_t>().with_device<kDLCUDA>(device), route_kslots);
  verify_named("middle", TensorMatcher({MR, I}).with_dtype<float>().with_device<kDLCUDA>(device), middle);
  const int64_t hidden = H.unwrap(), inter = I.unwrap(), routes = R.unwrap();
  CHECK_HOST(hidden > 0 && inter > 0 && hidden % kTileRows == 0 && inter % kTileRows == 0 && hidden % kGroup == 0 &&
             inter % kGroup == 0)
      << "hidden and inter must be positive multiples of 128, got " << hidden << " and " << inter;
  CHECK_HOST(routes >= 1 && MR.unwrap() >= routes) << "middle holds " << MR.unwrap() << " rows for " << routes
                                                   << " routes";
  verify_named(
      "w13_low2", TensorMatcher({2 * inter, hidden / 4}).with_dtype<uint8_t>().with_device<kDLCUDA>(device), w13_low2);
  verify_named(
      "w13_high1", TensorMatcher({2 * inter, hidden / 8}).with_dtype<uint8_t>().with_device<kDLCUDA>(device), w13_high1);
  verify_named(
      "w13_scales",
      TensorMatcher({2 * inter, hidden / kGroup}).with_dtype<fp16_t>().with_device<kDLCUDA>(device),
      w13_scales);
  verify_named(
      "w2_low2", TensorMatcher({hidden, inter / 4}).with_dtype<uint8_t>().with_device<kDLCUDA>(device), w2_low2);
  verify_named(
      "w2_high1", TensorMatcher({hidden, inter / 8}).with_dtype<uint8_t>().with_device<kDLCUDA>(device), w2_high1);
  verify_named(
      "w2_scales", TensorMatcher({hidden, inter / kGroup}).with_dtype<fp16_t>().with_device<kDLCUDA>(device), w2_scales);
  for (auto [name, plane] : {std::pair{"w13_low2", w13_low2}, std::pair{"w2_low2", w2_low2}})
    CHECK_HOST(reinterpret_cast<uintptr_t>(plane.data_ptr()) % 4 == 0) << name << " must be 4-byte aligned";
  for (auto [name, plane] :
       {std::pair{"w13_high1", w13_high1}, std::pair{"w13_scales", w13_scales}, std::pair{"w2_high1", w2_high1},
        std::pair{"w2_scales", w2_scales}})
    CHECK_HOST(reinterpret_cast<uintptr_t>(plane.data_ptr()) % 2 == 0) << name << " must be 2-byte aligned";
  CHECK_HOST(std::isfinite(act_limit) && act_limit >= 0) << "act_limit must be finite and >= 0, got " << act_limit;
  PrefillParams p{};
  p.x16 = static_cast<const __half*>(x16.data_ptr());
  p.out = static_cast<float*>(out.data_ptr());
  p.middle = static_cast<float*>(middle.data_ptr());
  p.tokens = static_cast<const int64_t*>(route_tokens.data_ptr());
  p.kslots = static_cast<const int64_t*>(route_kslots.data_ptr());
  p.topk_weights = static_cast<const float*>(topk_weights.data_ptr());
  p.routes = static_cast<int32_t>(routes);
  p.top_k = static_cast<int32_t>(K.unwrap());
  p.hidden = static_cast<int32_t>(hidden);
  p.inter = static_cast<int32_t>(inter);
  p.act_limit = static_cast<float>(act_limit);
  const DLDevice dev = device.unwrap();
  enable_prefill_smem(dev.device_id);
  const auto route_tiles = static_cast<uint32_t>(div_ceil(routes, int64_t{kTileRoutes}));
  p.low2 = static_cast<const uint8_t*>(w13_low2.data_ptr());
  p.high1 = static_cast<const uint8_t*>(w13_high1.data_ptr());
  p.scales = static_cast<const __half*>(w13_scales.data_ptr());
  LaunchKernel(dim3(static_cast<uint32_t>(inter / (kTileRows / 2)), route_tiles), kPrefillThreads, dev, kPrefillSmemBytes)(
      gptq_int3_prefill_kernel<true>, p);
  p.low2 = static_cast<const uint8_t*>(w2_low2.data_ptr());
  p.high1 = static_cast<const uint8_t*>(w2_high1.data_ptr());
  p.scales = static_cast<const __half*>(w2_scales.data_ptr());
  LaunchKernel(dim3(static_cast<uint32_t>(hidden / kTileRows), route_tiles), kPrefillThreads, dev, kPrefillSmemBytes)(
      gptq_int3_prefill_kernel<false>, p);
}

}  // namespace sglang::gptq_int3_gpu
