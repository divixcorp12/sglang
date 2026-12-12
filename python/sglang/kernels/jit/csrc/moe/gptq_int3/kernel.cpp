#include "../expert_stream/host/cpu_experts/expert_forward.hpp"
#include "bestla_int3.h"
#include "entry.h"
#include "half.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

namespace sglang::gptq_int3 {
namespace ce = ::sglang::cpu_experts;
namespace {
using Layer = GptqInt3CpuKernel::Layer;
struct Quant {
  using Params = ::sglang::gptq_int3::Params;
  static constexpr const char* kName = "gptq_int3";
  // kMaxRoutes: a job's lanes, up to the engine wire's 64 (the host refuses a kernel below its lanes); prepare sizes
  // everything from k.
  static constexpr int kSlabs = 6, kOptionalSlabs = 0, kMaxRoutes = 64, kMaxRows = 4096;
  static constexpr auto kTopIsa = ce::Isa::Bw;
  static const char* validate(const Layer& l, Params& p) {
    if (p.group_size != 128 || l.hidden < 128 || l.intermediate < 128 || l.hidden % 128 || l.intermediate % 128 ||
        l.hidden > 65536 || l.intermediate > 65536)
      return "requires group128 and dimensions divisible by128 in [128,65536]";
    if (l.activation != 0 || !finite(l.act_limit) || l.act_limit < 0)
      return "requires SwiGLU (activation0) and a finite nonnegative clamp";
    return nullptr;
  }
  static std::array<uint64_t, 6> row_bytes(const Layer& l, const Params&) {
    const uint64_t h = l.hidden, i = l.intermediate;
    return {2 * i * h / 4, 2 * i * h / 8, 2 * i * h / 128 * 2, h * i / 4, h * i / 8, h * i / 128 * 2};
  }
  // Do not touch down slabs here: a staged job's gate may still be closed.
  static bool usable(const Layer&, const Params&, int) {
    return true;
  }
};
using Common = ce::ExpertForward<Quant>;
uint16_t half_at(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return h;
}

// Routes of one expert a task serves together: each decoded weight group is applied to all of them.
constexpr int kRun = 32;

// Tile-local decode, never an FP16 copy of the full layer. Rounding each weight before the dot is intentional;
// moving scale multiplication outside the dot would change the exported FP16 QDQ weights.
// A group's 128 weights of one row, rounded to FP16 as the export's QDQ does; false for a non-finite weight or scale.
bool decode_group(const uint8_t* lo, const uint8_t* hi, const uint8_t* scales, int row, int width, int g, float* w) {
  lo += size_t(row) * width / 4;
  hi += size_t(row) * width / 8;
  scales += size_t(row) * (width / 128) * 2;
  const float scale = from_half(half_at(scales + g * 2));
  if (!finite(scale) || scale == 0) return false;
  {
    alignas(64) int8_t codes[128];
#ifdef SGLANG_CPU_EXPERTS_AVX512
    bestla::avx512(lo + g * 32, hi + g * 16, codes);
    bestla::avx512(lo + g * 32 + 16, hi + g * 16 + 8, codes + 64);
#elif defined(SGLANG_CPU_EXPERTS_AVX2)
    for (int j = 0; j < 128; j += 32)
      bestla::avx2(lo + g * 32 + j / 4, hi + g * 16 + j / 8, codes + j);
#else
    bestla::scalar(lo + g * 32, hi + g * 16, codes, 128);
#endif
#ifdef SGLANG_CPU_EXPERTS_AVX512
    for (int j = 0; j < 128; j += 16) {
      auto v = _mm512_mul_ps(
          _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(codes + j)))),
          _mm512_set1_ps(scale));
      _mm512_store_ps(w + j, _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    }
#elif defined(SGLANG_CPU_EXPERTS_AVX2)
    for (int j = 0; j < 128; j += 8) {
      auto v = _mm256_mul_ps(
          _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + j)))),
          _mm256_set1_ps(scale));
      _mm256_store_ps(w + j, _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    }
#else
    for (int j = 0; j < 128; ++j)
      w[j] = round_half(float(codes[j]) * scale);
#endif
  }
  for (int j = 0; j < 128; ++j)
    if (!finite(w[j])) return false;
  return true;
}

// Adds one group's dot of a decoded row and an input slice to `total`, in a whole-row dot's per-group order.
void group_dot(float& total, const float* w, const float* x) {
#ifdef SGLANG_CPU_EXPERTS_AVX512
  auto sum = _mm512_setzero_ps();
  for (int j = 0; j < 128; j += 16)
    sum = _mm512_fmadd_ps(_mm512_load_ps(w + j), _mm512_loadu_ps(x + j), sum);
  total += _mm512_reduce_add_ps(sum);
#elif defined(SGLANG_CPU_EXPERTS_AVX2)
  auto sum = _mm256_setzero_ps();
  for (int j = 0; j < 128; j += 8)
    sum = _mm256_fmadd_ps(_mm256_load_ps(w + j), _mm256_loadu_ps(x + j), sum);
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, sum);
  for (float v : lanes)
    total += v;
#else
  for (int j = 0; j < 128; ++j)
    total += w[j] * x[j];
#endif
}

#ifdef SGLANG_CPU_EXPERTS_AVX512
// A group has 8 distinct weights, round_half((v - 4) * scale) for value v: `table` holds decode_group's exact weights
// twice, in elements 0..7 and 8..15. False for a scale or an entry that decode_group has to judge: a non-finite entry
// fails a row only when its code is present.
inline bool group_table(const uint8_t* row_scales, int g, __m512& table) {
  const uint16_t half = half_at(row_scales + g * 2);
  table = _mm512_cvtph_ps(_mm512_cvtps_ph(
      _mm512_mul_ps(_mm512_set_ps(3, 2, 1, 0, -1, -2, -3, -4, 3, 2, 1, 0, -1, -2, -3, -4),
                    _mm512_cvtph_ps(_mm256_set1_epi16(int16_t(half)))),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const auto inf = _mm512_set1_ps(std::bit_cast<float>(0x7f800000u));
  // The scale's bits say whether it is zero or non-finite.
  return (half & 0x7fff) != 0 && (half & 0x7c00) != 0x7c00 &&
         (_mm512_cmp_ps_mask(_mm512_abs_ps(table), inf, _CMP_LT_OQ) & 0xff) == 0xff;
}

// weights16's lane constants. Lane j shifts its value's low 2 bits down to bits 1:0, and rotates its high bit, bit j
// or 16 + j of a 32-bit word of the high plane, to bit 2.
struct Lanes {
  __m512i shifts = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
  __m512i turns[2] = {_mm512_set_epi32(13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 31, 30),
                      _mm512_set_epi32(29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14)};
};

// Vector j (0..7) of a group's 128 weights from its two bit planes: `low2` is the group's 32 bytes of low-2-bit pairs,
// `high1` its 16 bytes of high bits. A lane's index holds its value in bits 2:0 and a neighbour's bit in bit 3, which
// group_table's repeated table makes harmless. One permute and no mask register: both are port-5 work on Skylake-X.
inline __m512 weights16(const uint8_t* low2, const uint8_t* high1, int j, const Lanes& lanes, __m512 table) {
  uint32_t low, high;
  std::memcpy(&low, low2 + 4 * j, 4);
  std::memcpy(&high, high1 + 4 * (j / 2), 4);
  // 0xCA takes the middle operand's bit where the first operand has one, and the last operand's elsewhere.
  const auto index = _mm512_ternarylogic_epi32(
      _mm512_set1_epi32(4), _mm512_rorv_epi32(_mm512_set1_epi32(int32_t(high)), lanes.turns[j % 2]),
      _mm512_srlv_epi32(_mm512_set1_epi32(int32_t(low)), lanes.shifts), 0xCA);
  return _mm512_permutexvar_ps(index, table);
}

// One weight row against `count` inputs through decode_group, row_totals[r] for input r; NaN for an invalid row.
void dot_row_decoded(const uint8_t* lo, const uint8_t* hi, const uint8_t* scales, int row, int width,
                     const float* const* xs, int count, float* row_totals) {
  std::fill(row_totals, row_totals + kRun, 0.f);
  alignas(64) float w[128];
  for (int g = 0; g < width / 128; ++g) {
    if (!decode_group(lo, hi, scales, row, width, g, w)) {
      std::fill(row_totals, row_totals + kRun, std::bit_cast<float>(0x7fc00000u));
      return;
    }
    for (int r = 0; r < count; ++r)
      group_dot(row_totals[r], w, xs[r] + g * 128);
  }
}
#endif

constexpr int kTile = 16;

#ifdef SGLANG_CPU_EXPERTS_AVX512
// S groups, from group g, of R consecutive weight rows against C inputs. A weight vector goes from its decode straight
// into every input's FMA chain, and an input vector is loaded once for the R rows. Each chain is group_dot's, and
// total[k][r] (row k, input r) takes its groups' reductions in order. False for a group group_table does not take.
template <int C, int S, int R>
inline bool dot_block(const uint8_t* low, const uint8_t* high, const uint8_t* row_scales, int width, int g,
                      const float* const* xs, const Lanes& lanes, float (*total)[C]) {
  const int groups = width / 128;
  __m512 table[R][S], sum[R][S][C];
  bool valid = true;
  // Unrolled by pragma: left to itself GCC keeps the loop over 8 groups, and the sums it indexes stay in memory.
#pragma GCC unroll 8
  for (int k = 0; k < R; ++k)
#pragma GCC unroll 8
    for (int q = 0; q < S; ++q) {
      valid &= group_table(row_scales + size_t(k) * groups * 2, g + q, table[k][q]);
#pragma GCC unroll 8
      for (int r = 0; r < C; ++r)
        sum[k][q][r] = _mm512_setzero_ps();
    }
  for (int j = 0; j < 8; ++j)
#pragma GCC unroll 8
    for (int q = 0; q < S; ++q) {
      __m512 w[R];
#pragma GCC unroll 8
      for (int k = 0; k < R; ++k)
        w[k] = weights16(low + size_t(k) * width / 4 + (g + q) * 32, high + size_t(k) * width / 8 + (g + q) * 16, j,
                         lanes, table[k][q]);
#pragma GCC unroll 8
      for (int r = 0; r < C; ++r) {
        const auto x = _mm512_loadu_ps(xs[r] + (g + q) * 128 + 16 * j);
#pragma GCC unroll 8
        for (int k = 0; k < R; ++k)
          sum[k][q][r] = _mm512_fmadd_ps(w[k], x, sum[k][q][r]);
      }
    }
#pragma GCC unroll 8
  for (int k = 0; k < R; ++k)
#pragma GCC unroll 8
    for (int q = 0; q < S; ++q)
#pragma GCC unroll 8
      for (int r = 0; r < C; ++r)
        total[k][r] += _mm512_reduce_add_ps(sum[k][q][r]);
  return valid;
}

// dot_tile for C inputs: the tile's weight rows R at a time, each walked front to back S groups at a time.
template <int C, int S, int R>
void dot_rows(const uint8_t* lo, const uint8_t* hi, const uint8_t* scales, int row, int width, const float* const* xs,
              float* totals) {
  const Lanes lanes;
  const int groups = width / 128;
  for (int i = 0; i < kTile; i += R) {
    const uint8_t* low = lo + size_t(row + i) * width / 4;
    const uint8_t* high = hi + size_t(row + i) * width / 8;
    const uint8_t* row_scales = scales + size_t(row + i) * groups * 2;
    float total[R][C] = {};
    bool valid = true;
    int g = 0;
    for (; valid && g + S <= groups; g += S)
      valid = dot_block<C, S, R>(low, high, row_scales, width, g, xs, lanes, total);
    for (; valid && g < groups; ++g)
      valid = dot_block<C, 1, R>(low, high, row_scales, width, g, xs, lanes, total);
    for (int k = 0; k < R; ++k)
      if (valid)
        std::copy(total[k], total[k] + C, totals + (i + k) * kRun);
      else
        dot_row_decoded(lo, hi, scales, row + i + k, width, xs, C, totals + (i + k) * kRun);
  }
}
#endif

// kTile weight rows from `row` against `count` inputs, totals[i * kRun + r] for row + i and input r. Each weight group
// is decoded once and reused by every input; each total still adds its groups in order, so it is bitwise what one row
// against one input gives, whatever `count` is.
void dot_tile(const uint8_t* lo, const uint8_t* hi, const uint8_t* scales, int row, int width, const float* const* xs,
              int count, float* totals) {
#ifdef SGLANG_CPU_EXPERTS_AVX512
  // Rows and groups side by side per input count, as measured on a Xeon 8280 with 24 threads; re-tune when the loop or
  // the CPU changes. More FMA chains in flight can cost more clock than they save cycles: one and two inputs in these
  // shapes keep the core's lighter AVX-512 licence, about 2.9 GHz against 2.4.
  switch (count) {
    case 1: return dot_rows<1, 8, 1>(lo, hi, scales, row, width, xs, totals);
    case 2: return dot_rows<2, 1, 2>(lo, hi, scales, row, width, xs, totals);
    case 3: return dot_rows<3, 2, 2>(lo, hi, scales, row, width, xs, totals);
    case 4: return dot_rows<4, 2, 2>(lo, hi, scales, row, width, xs, totals);
    case 5: return dot_rows<5, 1, 2>(lo, hi, scales, row, width, xs, totals);
    case 6: return dot_rows<6, 1, 2>(lo, hi, scales, row, width, xs, totals);
    case 7: return dot_rows<7, 1, 2>(lo, hi, scales, row, width, xs, totals);
    case 8: return dot_rows<8, 1, 2>(lo, hi, scales, row, width, xs, totals);
  }
  // More inputs than the registers hold chains for: two weight rows side by side, each group decoded into a buffer
  // that every input reads.
  const Lanes lanes;
  const int groups = width / 128;
  for (int i = 0; i < kTile; i += 2) {
    const uint8_t* lo0 = lo + size_t(row + i) * width / 4;
    const uint8_t* hi0 = hi + size_t(row + i) * width / 8;
    const uint8_t* scales0 = scales + size_t(row + i) * groups * 2;
    const uint8_t* lo1 = lo0 + width / 4;
    const uint8_t* hi1 = hi0 + width / 8;
    const uint8_t* scales1 = scales0 + groups * 2;
    float* pair_totals = totals + i * kRun;
    std::fill(pair_totals, pair_totals + 2 * kRun, 0.f);
    int g = 0;
    for (; g < groups; ++g) {
      __m512 table0, table1;
      if (!group_table(scales0, g, table0) || !group_table(scales1, g, table1)) break;
      alignas(64) float w[2][128];
      for (int j = 0; j < 8; ++j) {
        _mm512_store_ps(w[0] + 16 * j, weights16(lo0 + g * 32, hi0 + g * 16, j, lanes, table0));
        _mm512_store_ps(w[1] + 16 * j, weights16(lo1 + g * 32, hi1 + g * 16, j, lanes, table1));
      }
      for (int r = 0; r < count; ++r) {
        const float* x = xs[r] + g * 128;
        auto first = _mm512_setzero_ps(), second = _mm512_setzero_ps();
        for (int j = 0; j < 8; ++j) {
          const auto xj = _mm512_loadu_ps(x + 16 * j);
          first = _mm512_fmadd_ps(_mm512_load_ps(w[0] + 16 * j), xj, first);
          second = _mm512_fmadd_ps(_mm512_load_ps(w[1] + 16 * j), xj, second);
        }
        pair_totals[r] += _mm512_reduce_add_ps(first);
        pair_totals[kRun + r] += _mm512_reduce_add_ps(second);
      }
    }
    if (g < groups) {
      dot_row_decoded(lo, hi, scales, row + i, width, xs, count, pair_totals);
      dot_row_decoded(lo, hi, scales, row + i + 1, width, xs, count, pair_totals + kRun);
    }
  }
#else
  std::fill(totals, totals + kTile * kRun, 0.f);
  bool valid[kTile];
  std::fill(valid, valid + kTile, true);
  alignas(64) float w[kTile][128];
  for (int g = 0; g < width / 128; ++g) {
    for (int i = 0; i < kTile; ++i)
      valid[i] = valid[i] && decode_group(lo, hi, scales, row + i, width, g, w[i]);
    for (int r = 0; r < count; ++r)
      for (int i = 0; i < kTile; ++i)
        if (valid[i]) group_dot(totals[i * kRun + r], w[i], xs[r] + g * 128);
  }
  for (int i = 0; i < kTile; ++i)
    if (!valid[i]) std::fill(totals + i * kRun, totals + (i + 1) * kRun, std::bit_cast<float>(0x7fc00000u));
#endif
}
}  // namespace
const char* GptqInt3CpuKernel::name() noexcept {
  return Common::name();
}
Params GptqInt3CpuKernel::params(std::span<const int64_t> p) {
  if (p.size() > 1 || (!p.empty() && p[0] != 128)) throw std::invalid_argument("gptq_int3 requires group128");
  return {};
}
GptqInt3CpuKernel::Layer GptqInt3CpuKernel::make_layer(const Layer& l) {
  return Common::make_layer(l);
}
int32_t GptqInt3CpuKernel::max_routes() noexcept {
  return Common::max_routes();
}
int32_t GptqInt3CpuKernel::max_rows() noexcept {
  return Common::max_rows();
}
void GptqInt3CpuKernel::check(const Layer& l, const ce::ForwardCall& c) {
  Common::check(l, c);
  if (c.out_mode != ce::OutMode::kOverwrite && c.out_mode != ce::OutMode::kOverwriteByStore &&
      c.out_mode != ce::OutMode::kAccumulate)
    throw std::invalid_argument("invalid GPTQ INT3 output mode");
}
int32_t GptqInt3CpuKernel::warm(const uint32_t* w, uint32_t s, int64_t d) {
  return Common::warm(w, s, d);
}
void GptqInt3CpuKernel::calibration_slot(const Layer& l, int32_t slot) {
  if (slot < 0 || slot >= l.capacity) throw std::out_of_range("gptq_int3 calibration slot out of range");
  constexpr uint16_t kOne = 0x3c00;  // FP16 1.0
  for (const int plane : {2, 5}) {  // the gate/up and down scales (entry.h)
    auto* scales = const_cast<uint8_t*>(l[slot].slab[plane]);
    for (uint64_t at = 0; at + 2 <= l.slot_bytes[plane]; at += 2)
      std::memcpy(scales + at, &kOne, 2);
  }
}

struct GptqInt3CpuKernel::Job::Impl {
  Layer layer;
  ce::ForwardCall call;
  struct Route {
    int token, slot;
    float weight;
  };
  std::vector<Route> routes;
  // Route indices sorted by slot, the late slots' after the others, cut into runs of at most kRun routes of one expert:
  // [first, last) into `order`. When the job is admitted, runs [0, ready[0]) have their gate/up planes and
  // [0, ready[1]) their down planes; the rest of each kind is read behind the gate.
  std::vector<int> order;
  std::vector<std::pair<int, int>> runs;
  int ready[2] = {0, 0};
  std::vector<size_t> offsets;
  std::vector<float> scratch;
  std::span<float> x, middle, down, result;
  std::atomic<int> error{0};
  // The four dot phases cut their tasks into one contiguous share per worker (run): tasks [next, end) of a share are
  // not taken yet. A cache line each, so workers moving their own shares do not write one line.
  struct alignas(64) Share {
    std::atomic<int> next{0};
    int end = 0;
  };
  std::unique_ptr<Share[]> shares[4];
  int workers = 0;

  // A dot phase's tasks, 16 output rows of one run each: phases 0 (gate/up) and 1 (down) over the runs whose planes
  // are ready, 2 and 3 over the rest.
  int tiles(int phase) const {
    const size_t count = phase < 2 ? size_t(ready[phase % 2]) : runs.size() - size_t(ready[phase % 2]);
    return int(count * size_t(phase % 2 == 0 ? layer.intermediate : layer.hidden) / 16);
  }
};
GptqInt3CpuKernel::Job::Job() : impl(std::make_unique<Impl>()) {}
GptqInt3CpuKernel::Job::~Job() = default;
void GptqInt3CpuKernel::prepare(Job& j, const Layer& l, const ce::ForwardCall& c) {
  check(l, c);
  auto& p = *j.impl;
  p.layer = l;
  p.call = c;
  p.error.store(0);
  p.routes.clear();
  p.offsets.resize(c.rows + 1);
  for (int t = 0; t < c.rows; ++t) {
    p.offsets[t] = p.routes.size();
    for (int r = 0; r < c.k; ++r) {
      const int n = t * c.k + r;
      if (c.slots[n] >= 0 && c.weights[n] != 0) p.routes.push_back({t, c.slots[n], c.weights[n]});
    }
  }
  p.offsets[c.rows] = p.routes.size();
  p.order.resize(p.routes.size());
  std::iota(p.order.begin(), p.order.end(), 0);
  // A staged job without `late` is the expert-stream host's: every slot's gate/up planes are there and its down planes
  // land behind the gate. With `late`, a slot is all there or all late.
  const bool by_slot = c.staged && l.params.late != nullptr;
  const auto late = [&](int route) { return by_slot && l.params.late[p.routes[route].slot] != 0; };
  std::stable_sort(p.order.begin(), p.order.end(), [&](int a, int b) {
    return std::pair(late(a), p.routes[a].slot) < std::pair(late(b), p.routes[b].slot);
  });
  p.runs.clear();
  int early = 0;
  for (int first = 0, last; first < int(p.order.size()); first = last) {
    for (last = first + 1; last < int(p.order.size()) && last - first < kRun &&
                           p.routes[p.order[last]].slot == p.routes[p.order[first]].slot;)
      ++last;
    p.runs.emplace_back(first, last);
    if (!late(p.order[first])) early = int(p.runs.size());
  }
  p.ready[0] = early;
  p.ready[1] = c.staged && !by_slot ? 0 : early;
  if (const int workers = std::max(c.team_workers, 1); workers != p.workers) {
    for (auto& shares : p.shares)
      shares = std::make_unique<Job::Impl::Share[]>(workers);
    p.workers = workers;
  }
  for (int phase = 0; phase < 4; ++phase)
    for (int w = 0; w < p.workers; ++w) {
      p.shares[phase][w].next.store(int(int64_t(p.tiles(phase)) * w / p.workers), std::memory_order_relaxed);
      p.shares[phase][w].end = int(int64_t(p.tiles(phase)) * (w + 1) / p.workers);
    }
  const uint64_t values = uint64_t(c.rows) * l.hidden * 2 + uint64_t(p.routes.size()) * (l.hidden + l.intermediate);
  if (values > 512ull * 1024 * 1024 / sizeof(float)) throw std::invalid_argument("gptq_int3 job scratch exceeds512MiB");
  // One allocation prevents unrelated high-water marks in four vectors from adding up across reused jobs.
  // Grow exactly, rather than vector's geometric growth crossing the scratch budget.
  // 15 spare floats put `base` on a 64-byte line: every row of x, middle and down then starts on one (dimensions are
  // multiples of 128), and dot_tile's 16-float loads never split a line.
  if (values + 15 > p.scratch.capacity())
    std::vector<float>(values + 15).swap(p.scratch);
  else
    p.scratch.resize(values + 15);
  const size_t nx = size_t(c.rows) * l.hidden, nm = p.routes.size() * l.intermediate, nd = p.routes.size() * l.hidden;
  auto* base = p.scratch.data();
  base += (64 - reinterpret_cast<uintptr_t>(base) % 64) % 64 / sizeof(float);
  p.x = {base, nx};
  p.middle = {base + nx, nm};
  p.down = {base + nx + nm, nd};
  p.result = {base + nx + nm + nd, nx};
  const auto* x = static_cast<const uint8_t*>(c.x);
  for (size_t i = 0; i < p.x.size(); ++i) {
    p.x[i] = from_half(half_at(x + i * 2));
    if (!finite(p.x[i])) p.error.store(2);
  }
}
ce::Tasks GptqInt3CpuKernel::tasks(const Job& j, int phase) {
  const auto& p = *j.impl;
  if (p.error.load()) return {};
  if (phase == 5) return {1, 1};
  const int count = phase < 4 ? p.tiles(phase) : int(size_t(p.call.rows) * size_t(p.layer.hidden) / 16);
  // Claims of about kClaimWeights weights (~0.1 ms) instead of the static split: a decode call is a few ms over
  // dozens of workers, and a worker the OS shares with another thread would hold its whole share up. Phase 4 tasks
  // are a few adds each and keep the split.
  constexpr int64_t kClaimWeights = 512 * 1024;
  const int64_t task_weights = phase % 2 == 0 ? 2 * 16 * int64_t(p.layer.hidden) : 16 * int64_t(p.layer.intermediate);
  return {count, 1, phase < 4 ? int(std::max<int64_t>(1, kClaimWeights / task_weights)) : 0};
}
void GptqInt3CpuKernel::run(Job& j, int phase, int t0, int t1, int worker) {
  auto& p = *j.impl;
  const auto& l = p.layer;
  const auto& c = p.call;
  if (phase == 5) {
    // One transactional output task. Both reading an accumulation destination and publishing it must happen
    // inside kOutPhase: the window releases same-output successors when this phase ends, not at job completion.
    if (c.accumulate())
      for (size_t pos = 0; pos < p.result.size(); ++pos) {
        p.result[pos] += c.out[pos];
        if (!finite(p.result[pos])) p.error.store(2);
      }
    if (!p.error.load()) std::copy(p.result.begin(), p.result.end(), c.out);
    return;
  }
  // Phases 0 and 2 are gate/up and 1 and 3 down; 2 and 3 take the runs whose planes were not ready, which come last.
  const bool dots = phase < 4, gate_up = dots && phase % 2 == 0;
  const int width = gate_up ? l.intermediate : l.hidden, tiles = width / 16;
  const int first_run = phase < 2 ? 0 : p.ready[phase % 2];
  const auto run_tasks = [&](int begin, int end) {
    for (int task = begin; task < end; ++task) {
      const int idx = task / tiles, start = (task % tiles) * 16;
      if (dots) {
        // A run: up to kRun routes of one expert share every decoded weight group.
        const auto [first, last] = p.runs[first_run + idx];
        const int count = last - first;
        const auto row = l[p.routes[p.order[first]].slot];
        const float* xs[kRun];
        for (int k = 0; k < count; ++k) {
          const int r = p.order[first + k];
          xs[k] = gate_up ? p.x.data() + size_t(p.routes[r].token) * l.hidden
                          : p.middle.data() + size_t(r) * l.intermediate;
        }
        float first_tile[kTile * kRun], second_tile[kTile * kRun];
        if (gate_up) {
          dot_tile(row.slab[0], row.slab[1], row.slab[2], start, l.hidden, xs, count, first_tile);
          dot_tile(row.slab[0], row.slab[1], row.slab[2], start + l.intermediate, l.hidden, xs, count, second_tile);
        } else {
          dot_tile(row.slab[3], row.slab[4], row.slab[5], start, l.intermediate, xs, count, first_tile);
        }
        for (int n = start; n < start + kTile; ++n) {
          const float* first_dot = first_tile + (n - start) * kRun;
          const float* second_dot = second_tile + (n - start) * kRun;
          for (int k = 0; k < count; ++k) {
            const size_t r = p.order[first + k];
            float v;
            if (gate_up) {
              float gate = round_half(first_dot[k]), up = round_half(second_dot[k]);
              if (!finite(gate) || !finite(up)) p.error.store(2);
              if (l.act_limit > 0) {
                gate = round_half(std::min(gate, l.act_limit));
                up = round_half(std::clamp(up, -l.act_limit, l.act_limit));
              }
              v = round_half(round_half(gate / (1.f + std::exp(-gate))) * up);
              p.middle[r * l.intermediate + n] = v;
            } else {
              v = round_half(first_dot[k]);
              p.down[r * l.hidden + n] = v;
            }
            if (!finite(v)) p.error.store(2);
          }
        }
      } else
        for (int n = start; n < start + 16; ++n) {
          const size_t pos = size_t(idx) * l.hidden + n;
          float sum = 0;
          for (size_t r = p.offsets[idx]; r < p.offsets[idx + 1]; ++r)
            sum += p.down[r * l.hidden + n] * p.routes[r].weight;
          p.result[pos] = sum;
          if (!finite(p.result[pos])) p.error.store(2);
        }
    }
  };
  if (!dots) return run_tasks(t0, t1);
  // [t0, t1) only says how many tasks to run. They come from this worker's share while it has any and from the other
  // shares after it, so a worker walks one contiguous stretch of an expert's rows and a slow worker's share still gets
  // done. The window hands out as many tasks as the shares hold, so one pass over the shares finds `owed` of them.
  int owed = t1 - t0;
  for (int k = 0; owed > 0 && k < p.workers; ++k) {
    auto& share = p.shares[phase][(worker + k) % p.workers];
    for (int next = share.next.load(std::memory_order_relaxed); next < share.end;) {
      const int take = std::min(owed, share.end - next);
      if (!share.next.compare_exchange_weak(next, next + take, std::memory_order_relaxed)) continue;
      run_tasks(next, next + take);
      owed -= take;
      break;
    }
  }
}
int GptqInt3CpuKernel::status(const Job& j) {
  return j.impl->error.load();
}
}  // namespace sglang::gptq_int3
