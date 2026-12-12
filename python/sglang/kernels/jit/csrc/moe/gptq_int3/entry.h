#pragma once
#include "../expert_stream/host/cpu_experts/kernel.hpp"
#include <memory>
#include <span>

namespace sglang::gptq_int3 {
struct Params {
  int32_t group_size = 128;
  // A staged job's late slots, uint8 [capacity], nonzero: the slot's planes are still landing when the job is admitted
  // and are read only behind its gate. Null: every slot's down planes are, as the expert-stream host stages a job.
  // An unstaged job ignores it.
  const uint8_t* late = nullptr;
};
// Six slabs per slot: gate/up low2, high1, FP16 scales, then down low2, high1, FP16 scales.
// Projections are row-major [output][input]; gate rows precede up rows. No requantization.
struct __attribute__((visibility("hidden"))) GptqInt3CpuKernel {
  using Params = ::sglang::gptq_int3::Params;
  using Layer = ::sglang::cpu_experts::ExpertLayer<Params>;
  static constexpr bool usable() noexcept {
    return true;
  }
  static const char* name() noexcept;
  static Params params(std::span<const int64_t>);
  static Layer make_layer(const Layer&);
  static int32_t max_routes() noexcept;
  static int32_t max_rows() noexcept;
  static void check(const Layer&, const ::sglang::cpu_experts::ForwardCall&);
  static int32_t warm(const uint32_t*, uint32_t, int64_t);
  // Calibration only: sets every FP16 scale of slot `slot` to 1.0, so a slot that holds no expert decodes to finite
  // weights. A job refuses a zero or non-finite scale (status 2).
  static void calibration_slot(const Layer&, int32_t slot);
  struct Job {
    struct Impl;
    std::unique_ptr<Impl> impl;
    Job();
    ~Job();
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;
  };
  // Gate/up then down from the planes that are there, the same two from the late ones behind the gate, each row's sum,
  // out.
  static constexpr int kPhases = 6, kGatePhase = 2, kOutPhase = 5;
  static void prepare(Job&, const Layer&, const ::sglang::cpu_experts::ForwardCall&);
  static ::sglang::cpu_experts::Tasks tasks(const Job&, int);
  static void run(Job&, int, int, int, int);
  static int status(const Job&);
};
}  // namespace sglang::gptq_int3
