// Synchronous GPTQ INT3 CPU experts for a model layer that holds no expert-stream engine (the experimental MiMo
// hybrid checkpoint). One job at a time through the same typed kernel, Team and JobWindow the engine uses.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <tvm/ffi/reflection/registry.h>

#include <immintrin.h>
#include <linux/aio_abi.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../expert_stream/host/cpu_experts/single_job.hpp"
#include "entry.h"

namespace sglang::gptq_int3 {
namespace {

namespace ce = ::sglang::cpu_experts;
using K = GptqInt3CpuKernel;

void check_cpu(const tvm::ffi::TensorView& t, const char* name, int64_t ndim, DLDataTypeCode code, int bits,
               bool contiguous = true) {
  if (t.device().device_type != kDLCPU || t.ndim() != ndim || t.dtype().code != code || t.dtype().bits != bits ||
      (contiguous && !t.IsContiguous()))
    throw std::invalid_argument(std::string("GPTQ INT3 MoE: invalid ") + name);
}

// Bits of a 3-bit code stream: `low` the positions holding a code's bits 0-1, `high` its bit 2, from stream position
// `first` on. 32 codes take 96 bits, words w01 (positions 0-63) and w2 (64-95).
constexpr uint64_t code_bits(int first, int count, bool high) {
  uint64_t mask = 0;
  for (int b = 0; b < count; ++b)
    if (((first + b) % 3 == 2) == high) mask |= uint64_t{1} << b;
  return mask;
}

// One column's 32 codes as the low2 word (code j's bits 0-1 at bits 2j, 2j+1) and the high1 word (its bit 2 at bit j).
inline void split_codes(uint64_t w01, uint32_t w2, uint64_t& low, uint32_t& high) {
#ifdef __BMI2__
  // pext keeps the selected bits in stream order: w01 holds codes 0-20 and bit 0 of code 21 (43 low, 21 high bits).
  low = _pext_u64(w01, code_bits(0, 64, false)) | (_pext_u64(w2, code_bits(64, 32, false)) << 43);
  high = uint32_t(_pext_u64(w01, code_bits(0, 64, true)) | (_pext_u64(w2, code_bits(64, 32, true)) << 21));
#else
  low = 0;
  high = 0;
  for (int j = 0; j < 32; ++j) {
    const int bit = 3 * j;
    // Code 21 (bit 63) spans the two words.
    const uint32_t v = bit > 63    ? (w2 >> (bit - 64)) & 7
                       : bit == 63 ? static_cast<uint32_t>((w01 >> 63) | (uint64_t{w2} << 1)) & 7
                                   : static_cast<uint32_t>(w01 >> bit) & 7;
    low |= uint64_t{v & 3} << (2 * j);
    high |= (v >> 2) << j;
  }
#endif
}

// One cache line of a plane written past the cache; `dst` and `src` are 64-byte aligned.
inline void stream_line(uint8_t* dst, const uint8_t* src) {
#ifdef __AVX512F__
  _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), _mm512_load_si512(src));
#else
  for (int i = 0; i < 64; i += 16)
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), _mm_load_si128(reinterpret_cast<const __m128i*>(src + i)));
#endif
}

// The calling thread's staging buffer of at least `bytes` (a multiple of 64), 64-byte aligned, kept between calls.
uint8_t* stage_buffer(size_t bytes) {
  struct Free {
    void operator()(uint8_t* p) const { std::free(p); }
  };
  thread_local std::unique_ptr<uint8_t, Free> buffer;
  thread_local size_t size = 0;
  if (size < bytes) {
    size = 0;
    buffer.reset(static_cast<uint8_t*>(std::aligned_alloc(64, bytes)));
    if (!buffer) throw std::bad_alloc();
    size = bytes;
  }
  return buffer.get();
}

// Buffers for reloaded payloads, one per reload in flight: aligned and advised for 2 MiB pages, which a direct read
// pins and maps faster than 4 KiB ones (io_submit of a 14 MiB payload on a Xeon 8280: 0.07 ms against 0.45 ms, and
// 0.45 ms against 1.95 ms while the Team computes).
class PayloadBuffers {
 public:
  struct Buffer {
    uint8_t* data;
    size_t bytes;
  };

  ~PayloadBuffers() {
    for (const Buffer& buffer : free_) std::free(buffer.data);
  }

  // Makes `count` buffers of `bytes` and writes them, so their pages exist from now on. A buffer first written when
  // memory is short gets 4 KiB pages, after a compaction that stalls its thread and fails (a server with 1 GiB free
  // per node: 10 of 16 buffers without a huge page, 162 stalled compactions).
  void reserve(int count, size_t bytes) {
    for (int i = 0; i < count; ++i) {
      const Buffer buffer = make(bytes);
      std::memset(buffer.data, 0, buffer.bytes);
      give(buffer);
    }
  }

  // A buffer of at least `bytes` that no reload holds: a reserved one, or a new one when none is free.
  Buffer take(size_t bytes) {
    {
      std::lock_guard lock(mutex_);
      for (Buffer& buffer : free_)
        if (buffer.bytes >= bytes) {
          const Buffer taken = buffer;
          buffer = free_.back();
          free_.pop_back();
          return taken;
        }
    }
    return make(bytes);
  }

  void give(Buffer buffer) {
    std::lock_guard lock(mutex_);
    free_.push_back(buffer);
  }

  // How many buffers were made, free or taken.
  int64_t made() const { return made_.load(); }

 private:
  Buffer make(size_t bytes) {
    constexpr size_t kHuge = size_t{2} << 20;
    const size_t rounded = (bytes + kHuge - 1) / kHuge * kHuge;
    auto* data = static_cast<uint8_t*>(std::aligned_alloc(kHuge, rounded));
    if (data == nullptr) throw std::bad_alloc();
    // Advice only: without huge pages the buffer is ordinary memory.
    madvise(data, rounded, MADV_HUGEPAGE);
    ++made_;
    return {data, rounded};
  }

  std::mutex mutex_;
  std::vector<Buffer> free_;
  std::atomic<int64_t> made_{0};
};

// The adapter's repacking of groups [g0, g1), of 32 in features each, of `n` columns of a projection. Column c's codes
// of group g are the words q[(3 * g + j) * step + c], j < 3, and become bytes [8 * g, 8 * g + 8) of row c of the low2
// plane and [4 * g, 4 * g + 4) of row c of the high1 plane, whose rows are `low_stride` and `high_stride` bytes apart.
// Columns and groups are repacked independently, so threads can share one projection.
void repack_columns(const uint32_t* q, int64_t step, int64_t n, int64_t g0, int64_t g1, uint8_t* lo,
                    int64_t low_stride, uint8_t* hi, int64_t high_stride) {
  const int64_t low_bytes = (g1 - g0) * 8, high_bytes = (g1 - g0) * 4, row_bytes = low_bytes + high_bytes;
  lo += g0 * 8;
  hi += g0 * 4;
  // Whole cache lines of aligned rows are built in a buffer that stays in cache and leave it with non-temporal
  // stores: written in place, every line of a plane is first read in from memory.
  const bool staged = high_bytes % 64 == 0 && low_stride % 64 == 0 && high_stride % 64 == 0 &&
                      reinterpret_cast<uintptr_t>(lo) % 64 == 0 && reinterpret_cast<uintptr_t>(hi) % 64 == 0;
  // Column blocks keep the row-major reads contiguous and the block's output rows in cache. Staged: 128, measured on
  // a Xeon 8280 on whole projections of the MiMo shapes (64 to 256 are within 10%). In place: 64, arbitrary.
  const int64_t cols = staged ? 128 : 64;
  uint8_t* stage = staged ? stage_buffer(static_cast<size_t>(cols * row_bytes)) : nullptr;
  for (int64_t c0 = 0; c0 < n; c0 += cols) {
    const int64_t c1 = std::min(n, c0 + cols), c2 = std::min(n, c1 + cols);
    for (int64_t g = g0; g < g1; ++g) {
      const uint32_t* r0 = q + 3 * g * step;
      // The next block's stretch of these three rows: a block reads three short stretches per group, more streams
      // than the hardware prefetcher follows.
      for (int r = 0; r < 3 && c1 < c2; ++r) {
        for (int64_t c = c1; c < c2; c += 16)
          _mm_prefetch(reinterpret_cast<const char*>(r0 + r * step + c), _MM_HINT_T1);
        _mm_prefetch(reinterpret_cast<const char*>(r0 + r * step + c2 - 1), _MM_HINT_T1);
      }
      for (int64_t col = c0; col < c1; ++col) {
        uint64_t l;
        uint32_t h;
        split_codes(uint64_t{r0[col]} | (uint64_t{r0[step + col]} << 32), r0[2 * step + col], l, h);
        uint8_t* low_row = staged ? stage + (col - c0) * row_bytes : lo + col * low_stride;
        uint8_t* high_row = staged ? stage + (col - c0) * row_bytes + low_bytes : hi + col * high_stride;
        // Little-endian: low byte b holds codes 4b..4b+3, high byte b codes 8b..8b+7, lowest bits first.
        std::memcpy(low_row + (g - g0) * 8, &l, 8);
        std::memcpy(high_row + (g - g0) * 4, &h, 4);
      }
    }
    if (!staged) continue;
    for (int64_t col = c0; col < c1; ++col) {
      const uint8_t* row = stage + (col - c0) * row_bytes;
      for (int64_t b = 0; b < low_bytes; b += 64) stream_line(lo + col * low_stride + b, row + b);
      for (int64_t b = 0; b < high_bytes; b += 64) stream_line(hi + col * high_stride + b, row + low_bytes + b);
    }
  }
  // Non-temporal stores are weakly ordered: fenced before another thread reads the planes.
  if (staged) _mm_sfence();
}

// A payload's scales, fp16 [groups, n] at `stored`, as the plane's rows [n, groups]: the same bits.
void transpose_scales(const uint8_t* stored, int64_t groups, int64_t n, uint16_t* rows) {
  for (int64_t g = 0; g < groups; ++g)
    for (int64_t c = 0; c < n; ++c) std::memcpy(rows + c * groups + g, stored + (g * n + c) * 2, 2);
}

// Threads that repack reloaded experts while the rest of their files is read. They sleep between tasks, so a load
// costs the Team no core. Started by the first reload, on a loader thread, whose affinity they inherit.
class RepackPool {
 public:
  // One reload's tasks. Its fields belong to the pool, under the pool's mutex.
  struct Batch {
    int pending = 0;
    std::exception_ptr error;
  };

  ~RepackPool() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    work_.notify_all();
    for (auto& thread : threads_) thread.join();
  }

  void ensure(int threads) {
    std::lock_guard lock(mutex_);
    while (static_cast<int>(threads_.size()) < threads) threads_.emplace_back([this] { serve(); });
  }

  void submit(Batch& batch, std::function<void()> task) {
    {
      std::lock_guard lock(mutex_);
      ++batch.pending;
      tasks_.emplace_back(&batch, std::move(task));
    }
    work_.notify_one();
  }

  // Runs queued tasks on the calling thread until `batch`'s have all run, then rethrows the first failure of one.
  void wait(Batch& batch) {
    std::unique_lock lock(mutex_);
    while (batch.pending != 0) {
      if (tasks_.empty())
        done_.wait(lock);
      else
        run_one(lock);
    }
    if (batch.error) std::rethrow_exception(std::exchange(batch.error, nullptr));
  }

 private:
  void serve() {
    pthread_setname_np(pthread_self(), "int3-repack");
    std::unique_lock lock(mutex_);
    for (;;) {
      work_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
      if (tasks_.empty()) return;
      run_one(lock);
    }
  }

  // The oldest task, run with the mutex released.
  void run_one(std::unique_lock<std::mutex>& lock) {
    auto [batch, task] = std::move(tasks_.front());
    tasks_.pop_front();
    lock.unlock();
    std::exception_ptr error;
    try {
      task();
    } catch (...) {
      error = std::current_exception();
    }
    lock.lock();
    if (error && !batch->error) batch->error = error;
    if (--batch->pending == 0) done_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable work_, done_;
  std::deque<std::pair<Batch*, std::function<void()>>> tasks_;
  std::vector<std::thread> threads_;
  bool stopping_ = false;
};

constexpr int64_t kPage = 4096;
// A reload reads each projection's codes in at most this many bands of groups, a piece each, and repacks a band as
// soon as it is there. 12 makes a MiMo V2.6 Pro band 16 groups, the fewest that fill whole cache lines of both planes.
constexpr int kMaxBands = 12;
// Three projections' bands, then the rest of the payload (the scales).
constexpr int kMaxPieces = 3 * kMaxBands + 1;

// A thread's kernel AIO context; id 0 where the kernel gives none.
struct Aio {
  aio_context_t id = 0;
  Aio() {
    if (syscall(SYS_io_setup, kMaxPieces, &id) != 0) id = 0;
  }
  ~Aio() { close(); }
  // Returns once no read of the context is in flight.
  void close() {
    if (id != 0) syscall(SYS_io_destroy, id);
    id = 0;
  }
};

Aio& thread_aio() {
  thread_local Aio aio;
  return aio;
}

// Reads the file's [begin, end) into the same offsets of `data`: whole pages, fewer bytes only at the file's end.
void read_piece(int fd, uint8_t* data, int64_t begin, int64_t end, int64_t size) {
  const int64_t needed = std::min(end, size);
  while (begin < needed) {
    const ssize_t got = pread(fd, data + begin, static_cast<size_t>(end - begin), begin);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0 || (begin + got < needed && got % kPage != 0))
      throw std::runtime_error("GPTQ INT3 MoE: short read of an expert payload");
    begin += got;
  }
}

// Reads the file's first `size` bytes into `data` in `pieces` pieces that end at `ends` (page boundaries, ascending)
// and calls done(i), on this thread, once pieces 0..i are all there. With `aio`, every piece is queued before the
// first is waited for: the drive goes from one to the next without waiting for this thread. Without, one piece after
// another. No read is in flight when it returns or throws.
template <typename Done>
void read_pieces(Aio* aio, int fd, uint8_t* data, const int64_t* ends, int pieces, int64_t size, Done&& done) {
  const auto begin = [&](int piece) { return piece == 0 ? int64_t{0} : ends[piece - 1]; };
  bool there[kMaxPieces] = {};
  iocb blocks[kMaxPieces] = {};
  iocb* queue[kMaxPieces];
  int queued = 0;
  for (int piece = 0; piece < pieces; ++piece) {
    if (ends[piece] == begin(piece)) {
      there[piece] = true;
    } else if (aio != nullptr && aio->id != 0) {
      iocb& block = blocks[queued];
      block.aio_data = static_cast<uint64_t>(piece);
      block.aio_lio_opcode = IOCB_CMD_PREAD;
      block.aio_fildes = static_cast<uint32_t>(fd);
      block.aio_buf = reinterpret_cast<uint64_t>(data + begin(piece));
      block.aio_nbytes = static_cast<uint64_t>(ends[piece] - begin(piece));
      block.aio_offset = begin(piece);
      queue[queued++] = &block;
    }
  }
  int submitted = 0;
  while (submitted < queued) {
    const long taken = syscall(SYS_io_submit, aio->id, static_cast<long>(queued - submitted), queue + submitted);
    if (taken < 0 && errno == EINTR) continue;
    // The pieces the kernel did not take are read below, one after another.
    if (taken <= 0) break;
    submitted += static_cast<int>(taken);
  }
  std::exception_ptr failure;
  int reported = 0;
  const auto report = [&] {
    for (; reported < pieces && there[reported]; ++reported) {
      if (failure) continue;
      try {
        done(reported);
      } catch (...) {
        failure = std::current_exception();
      }
    }
  };
  for (int seen = 0; seen < submitted;) {
    io_event events[kMaxPieces];
    const long got = syscall(SYS_io_getevents, aio->id, 1L, static_cast<long>(submitted - seen), events, nullptr);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) {
      aio->close();
      throw std::runtime_error("GPTQ INT3 MoE: waiting for an expert payload's reads failed");
    }
    for (long event = 0; event < got; ++event) {
      const int piece = static_cast<int>(events[event].data);
      const int64_t read = events[event].res;
      try {
        if (read < 0)
          throw std::runtime_error(std::string("GPTQ INT3 MoE: reading an expert payload: ") +
                                   std::strerror(static_cast<int>(-read)));
        const int64_t at = begin(piece) + read;
        if (at < std::min(ends[piece], size)) {
          if (read % kPage != 0) throw std::runtime_error("GPTQ INT3 MoE: short read of an expert payload");
          read_piece(fd, data, at, ends[piece], size);
        }
        there[piece] = true;
      } catch (...) {
        if (!failure) failure = std::current_exception();
      }
    }
    seen += static_cast<int>(got);
    report();
  }
  for (int piece = 0; piece < pieces && !failure; ++piece) {
    if (!there[piece]) {
      try {
        read_piece(fd, data, begin(piece), ends[piece], size);
        there[piece] = true;
      } catch (...) {
        failure = std::current_exception();
      }
    }
    report();
  }
  if (failure) std::rethrow_exception(failure);
}

// Columns of a reload's last band that one pool task repacks. Arbitrary: such a task of a MiMo V2.6 Pro band takes
// about 0.1 ms.
constexpr int64_t kTaskColumns = 512;

struct GptqInt3MoeObj : public tvm::ffi::Object {
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("sgl.GptqInt3Moe", GptqInt3MoeObj, tvm::ffi::Object);

  /// cores int32 [n]: worker i on cores[i]; empty: unpinned. Worker 0 is the calling scheduler thread: `forward` holds
  /// it on cores[0] for the call only. Between calls it has its own affinity, which the threads it starts inherit
  /// (torch's intra-op threads, loader pools); the Team would leave it one core.
  GptqInt3MoeObj(int64_t threads, const tvm::ffi::TensorView cores)
      : caller_affinity_(current_affinity()),
        cores_(core_list(cores)),
        team_(std::make_unique<ce::Team>(std::span<const int>(cores_), static_cast<int>(threads), &K::warm, 0,
                                         "int3-moe")),
        runner_(std::make_unique<ce::JobRunner<K>>(*team_)) {
    if (!cores_.empty()) set_affinity(caller_affinity_);
  }

  ~GptqInt3MoeObj() {
    runner_.reset();
    team_.reset();
  }

  /// slab_ptrs/slab_bytes: int64 [6], each slab's address and its per-slot stride in bytes (CpuExpertLayerSpec.slabs).
  /// x fp16 [rows, hidden]; slots int32 [rows, k]; weights fp32 [rows, k]; out fp32 [rows, hidden], overwritten.
  /// late uint8 [capacity], or empty when every slot is ready: nonzero marks a slot whose planes are still being
  /// written. The call computes the other slots' routes meanwhile and reads the late ones once land(ticket) has been
  /// called; out is the same bits either way. ticket is nonzero and differs from the last one landed.
  void forward(int64_t hidden, int64_t intermediate, int64_t capacity, double act_limit,
               const tvm::ffi::TensorView slab_ptrs, const tvm::ffi::TensorView slab_bytes,
               const tvm::ffi::TensorView x, const tvm::ffi::TensorView slots, const tvm::ffi::TensorView weights,
               const tvm::ffi::TensorView out, const tvm::ffi::TensorView late, int64_t ticket) {
    check_cpu(late, "late slots", 1, kDLUInt, 8);
    if (late.size(0) != 0 && late.size(0) != capacity)
      throw std::invalid_argument("GPTQ INT3 MoE: the late slots are not one byte per slot");
    check_cpu(slab_ptrs, "slab pointers", 1, kDLInt, 64);
    check_cpu(slab_bytes, "slab strides", 1, kDLInt, 64);
    check_cpu(x, "x", 2, kDLFloat, 16);
    check_cpu(slots, "slots", 2, kDLInt, 32);
    check_cpu(weights, "weights", 2, kDLFloat, 32);
    check_cpu(out, "out", 2, kDLFloat, 32);
    const int64_t rows = x.size(0);
    if (slab_ptrs.size(0) != 6 || slab_bytes.size(0) != 6 || x.size(1) != hidden || slots.size(0) != rows ||
        weights.size(0) != rows || weights.size(1) != slots.size(1) || out.size(0) != rows || out.size(1) != hidden)
      throw std::invalid_argument("GPTQ INT3 MoE: inconsistent shapes");
    if (rows == 0) return;
    K::Layer shape;
    shape.capacity = static_cast<int32_t>(capacity);
    shape.hidden = static_cast<int32_t>(hidden);
    shape.intermediate = static_cast<int32_t>(intermediate);
    shape.slab_count = 6;
    shape.act_limit = static_cast<float>(act_limit);
    const auto* ptrs = static_cast<const int64_t*>(slab_ptrs.data_ptr());
    const auto* bytes = static_cast<const int64_t*>(slab_bytes.data_ptr());
    for (int s = 0; s < 6; ++s) {
      shape.slabs[s] = reinterpret_cast<const void*>(ptrs[s]);
      shape.slot_bytes[s] = static_cast<uint64_t>(bytes[s]);
    }
    const bool staged = late.size(0) != 0;
    if (staged) shape.params.late = static_cast<const uint8_t*>(late.data_ptr());
    const auto layer = K::make_layer(shape);
    ce::ForwardCall call;
    call.rows = static_cast<int32_t>(rows);
    call.k = static_cast<int32_t>(slots.size(1));
    call.x = x.data_ptr();
    call.slots = static_cast<const int32_t*>(slots.data_ptr());
    call.weights = static_cast<const float*>(weights.data_ptr());
    call.out = static_cast<float*>(out.data_ptr());
    call.out_mode = ce::OutMode::kOverwrite;
    ce::StageGate gate;
    gate.word = &landed_;
    gate.open = static_cast<uint32_t>(ticket);
    if (staged) call.stage_two = &gate;
    if (cores_.empty()) return runner_->run(layer, call);
    // The caller's share of the job runs on its own core, not wherever the OS has the scheduler thread: usually the
    // hyperthread sibling of a worker. The mask it had comes back with the call, also when the job throws.
    const cpu_set_t before = current_affinity();
    if (!ce::pin_thread(cores_[0])) throw std::runtime_error("GPTQ INT3 MoE: cannot pin the calling thread to its core");
    try {
      runner_->run(layer, call);
    } catch (...) {
      set_affinity(before);
      throw;
    }
    set_affinity(before);
  }

  /// Opens the gate of the forward call given `ticket`: its late slots' planes are written. From any thread.
  void land(int64_t ticket) { landed_.store(static_cast<uint32_t>(ticket)); }

  /// The lossless adapter's bit repacking (cpu_experts/gptq_int3.py prepare_projection): canonical qweight int32
  /// [K/32*3, N], each column a 3-bit code stream, into low2 uint8 [N, K/4] and high1 uint8 [N, K/8] planes.
  /// `qweight` may be a range of a wider tensor's columns, with the planes' rows of that range: columns are repacked
  /// independently, so threads can share one projection.
  void adapt(const tvm::ffi::TensorView qweight, const tvm::ffi::TensorView low, const tvm::ffi::TensorView high) {
    check_cpu(qweight, "qweight", 2, kDLInt, 32, false);
    check_cpu(low, "low2 plane", 2, kDLUInt, 8);
    check_cpu(high, "high1 plane", 2, kDLUInt, 8);
    const int64_t n = qweight.size(1), k = qweight.size(0) / 3 * 32;
    // Elements between two rows of qweight: a range of columns keeps the wider tensor's.
    const bool whole = qweight.IsContiguous();
    const int64_t step = whole ? n : qweight.stride(0);
    if (qweight.size(0) % 3 || k % 128 || low.size(0) != n || low.size(1) != k / 4 || high.size(0) != n ||
        high.size(1) != k / 8 || step < n || (!whole && qweight.stride(1) != 1))
      throw std::invalid_argument("GPTQ INT3 MoE: inconsistent adapter shapes");
    repack_columns(static_cast<const uint32_t*>(qweight.data_ptr()), step, n, 0, k / 32,
                   static_cast<uint8_t*>(low.data_ptr()), k / 4, static_cast<uint8_t*>(high.data_ptr()), k / 8);
  }

  /// A validated payload's reload (cpu_experts/gptq_int3.py load_into): reads the first `size` bytes of `fd` and
  /// writes the expert's six planes from them, the bits of prepare_expert's.
  /// layout int64 [3, 5], a projection per row in the order of their codes in the file: 0 gate_proj / 1 up_proj /
  /// 2 down_proj, the byte offset of its qweight, that tensor's two dimensions, the byte offset of its scales.
  /// w13_*: uint8 [2 * intermediate, hidden / 4] and [.., hidden / 8], fp16 [.., hidden / 128], gate rows then up
  /// rows; w2_*: the same of [hidden, intermediate / ..].
  /// workers > 0: the file's reads are queued together and each band of a projection's codes is repacked on that
  /// many pool threads as soon as it is there, while the rest is read. 0: the calling thread reads a band, repacks
  /// it, and reads the next.
  void reload(int64_t fd, int64_t size, const tvm::ffi::TensorView layout, const tvm::ffi::TensorView w13_low2,
              const tvm::ffi::TensorView w13_high1, const tvm::ffi::TensorView w13_scales,
              const tvm::ffi::TensorView w2_low2, const tvm::ffi::TensorView w2_high1,
              const tvm::ffi::TensorView w2_scales, int64_t workers) {
    check_cpu(layout, "payload layout", 2, kDLInt, 64);
    check_cpu(w13_low2, "low2 plane", 2, kDLUInt, 8);
    check_cpu(w13_high1, "high1 plane", 2, kDLUInt, 8);
    check_cpu(w13_scales, "scales plane", 2, kDLFloat, 16);
    check_cpu(w2_low2, "low2 plane", 2, kDLUInt, 8);
    check_cpu(w2_high1, "high1 plane", 2, kDLUInt, 8);
    check_cpu(w2_scales, "scales plane", 2, kDLFloat, 16);
    const int64_t hidden = w2_low2.size(0), intermediate = w13_low2.size(0) / 2;
    const auto shaped = [](const tvm::ffi::TensorView& t, int64_t rows, int64_t columns) {
      return t.size(0) == rows && t.size(1) == columns;
    };
    if (hidden <= 0 || intermediate <= 0 || hidden % 128 || intermediate % 128 ||
        !shaped(w13_low2, 2 * intermediate, hidden / 4) || !shaped(w13_high1, 2 * intermediate, hidden / 8) ||
        !shaped(w13_scales, 2 * intermediate, hidden / 128) || !shaped(w2_low2, hidden, intermediate / 4) ||
        !shaped(w2_high1, hidden, intermediate / 8) || !shaped(w2_scales, hidden, intermediate / 128) ||
        !shaped(layout, 3, 5) || size <= 0 || workers < 0)
      throw std::invalid_argument("GPTQ INT3 MoE: inconsistent reload shapes");
    struct Stored {
      int64_t codes, scales, k, n;
      uint8_t *low, *high;
      uint16_t* scale_rows;
    };
    struct Band {
      int projection;
      int64_t g0, g1;
    };
    Stored stored[3];
    Band bands[kMaxPieces];
    int64_t ends[kMaxPieces];
    int pieces = 0;
    const auto* rows = static_cast<const int64_t*>(layout.data_ptr());
    int64_t floor = 0;
    int seen = 0;
    for (int p = 0; p < 3; ++p) {
      const int64_t which = rows[5 * p], codes = rows[5 * p + 1], scales = rows[5 * p + 4];
      Stored& s = stored[p];
      if (which == 2) {
        s = {codes, scales, intermediate, hidden, static_cast<uint8_t*>(w2_low2.data_ptr()),
             static_cast<uint8_t*>(w2_high1.data_ptr()), static_cast<uint16_t*>(w2_scales.data_ptr())};
      } else if (which == 0 || which == 1) {
        const int64_t first = which * intermediate;
        s = {codes, scales, hidden, intermediate, static_cast<uint8_t*>(w13_low2.data_ptr()) + first * (hidden / 4),
             static_cast<uint8_t*>(w13_high1.data_ptr()) + first * (hidden / 8),
             static_cast<uint16_t*>(w13_scales.data_ptr()) + first * (hidden / 128)};
      } else {
        throw std::invalid_argument("GPTQ INT3 MoE: unknown projection in a reload's layout");
      }
      seen |= 1 << which;
      const int64_t groups = s.k / 32, codes_end = codes + groups * 3 * s.n * 4;
      if (rows[5 * p + 2] != groups * 3 || rows[5 * p + 3] != s.n || codes < floor || codes % 4 || codes_end > size ||
          scales < 0 || scales % 2 || scales + s.k / 128 * s.n * 2 > size)
        throw std::invalid_argument("GPTQ INT3 MoE: a reload's layout does not fit its payload and planes");
      floor = codes_end;
      // Bands of whole cache lines of both planes' rows (16 groups each), or else the projection in one band.
      const int64_t band = groups % 16 == 0 ? 16 * ((groups / 16 + kMaxBands - 1) / kMaxBands) : groups;
      for (int64_t g0 = 0; g0 < groups; g0 += band) {
        const int64_t g1 = std::min(groups, g0 + band);
        bands[pieces] = {p, g0, g1};
        ends[pieces++] = (codes + g1 * 3 * s.n * 4 + kPage - 1) / kPage * kPage;
      }
    }
    if (seen != 7) throw std::invalid_argument("GPTQ INT3 MoE: a reload's layout must name each projection once");
    ends[pieces++] = (size + kPage - 1) / kPage * kPage;
    if (workers > 0) pool_.ensure(static_cast<int>(workers));
    // Given back below: from here to there, nothing outside a try block throws.
    const PayloadBuffers::Buffer buffer = buffers_.take(static_cast<size_t>(ends[pieces - 1]));
    uint8_t* data = buffer.data;
    RepackPool::Batch batch;
    const auto hand_out = [&](std::function<void()> task) {
      if (workers == 0)
        task();
      else
        pool_.submit(batch, std::move(task));
    };
    const auto piece_there = [&](int piece) {
      if (piece == pieces - 1) {
        for (const Stored s : stored)
          hand_out([=] { transpose_scales(data + s.scales, s.k / 128, s.n, s.scale_rows); });
        return;
      }
      const Band band = bands[piece];
      const Stored s = stored[band.projection];
      const auto* q = reinterpret_cast<const uint32_t*>(data + s.codes);
      // One task per band: cut for more threads, a load slows the computing Team more (a one-load decode call on a
      // Xeon 8280: 7.5 ms against 7.1). The last band is cut all the same: the reload ends when it does.
      const int64_t parts = workers == 0 || piece + 2 < pieces ? 1 : std::max<int64_t>(1, s.n / kTaskColumns);
      for (int64_t part = 0; part < parts; ++part) {
        const int64_t c0 = s.n * part / parts, c1 = s.n * (part + 1) / parts;
        hand_out([=] {
          repack_columns(q + c0, s.n, c1 - c0, band.g0, band.g1, s.low + c0 * (s.k / 4), s.k / 4,
                         s.high + c0 * (s.k / 8), s.k / 8);
        });
      }
    };
    std::exception_ptr failure;
    try {
      read_pieces(workers == 0 ? nullptr : &thread_aio(), static_cast<int>(fd), data, ends, pieces, size, piece_there);
    } catch (...) {
      failure = std::current_exception();
    }
    // Also after a failed read: the tasks handed out read the buffer, which the next reload to take it fills again.
    try {
      pool_.wait(batch);
    } catch (...) {
      if (!failure) failure = std::current_exception();
    }
    buffers_.give(buffer);
    if (failure) std::rethrow_exception(failure);
  }

  /// Makes `count` reload buffers of `bytes` now. A caller with at most that many reloads in flight, of payloads no
  /// larger, then makes none later, when memory may be short of 2 MiB pages.
  void reserve_reload_buffers(int64_t count, int64_t bytes) {
    if (count < 0 || bytes <= 0) throw std::invalid_argument("GPTQ INT3 MoE: invalid reload buffer reservation");
    buffers_.reserve(static_cast<int>(count), static_cast<size_t>(bytes));
  }

  /// How many reload buffers exist: the reserved ones, and any a reload had to make.
  int64_t reload_buffers() const { return buffers_.made(); }

  int64_t max_rows() const { return K::max_rows(); }
  int64_t max_routes() const { return K::max_routes(); }

 private:
  static std::vector<int> core_list(const tvm::ffi::TensorView& cores) {
    check_cpu(cores, "cores", 1, kDLInt, 32);
    const auto* data = static_cast<const int32_t*>(cores.data_ptr());
    return std::vector<int>(data, data + cores.size(0));
  }

  static cpu_set_t current_affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set) != 0)
      throw std::runtime_error("GPTQ INT3 MoE: cannot read the calling thread's affinity");
    return set;
  }

  static void set_affinity(const cpu_set_t& set) {
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
      throw std::runtime_error("GPTQ INT3 MoE: cannot set the calling thread's affinity");
  }

  cpu_set_t caller_affinity_;
  // The Team keeps a span over it: declared, so constructed, before team_.
  std::vector<int> cores_;
  std::unique_ptr<ce::Team> team_;
  std::unique_ptr<ce::JobRunner<K>> runner_;
  // The last ticket landed: a staged call's gate word.
  std::atomic<uint32_t> landed_{0};
  // Before pool_, so destroyed after its threads have stopped.
  PayloadBuffers buffers_;
  RepackPool pool_;
};

void register_gptq_int3_moe() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<GptqInt3MoeObj>()
      .def(refl::init<int64_t, tvm::ffi::TensorView>(), "__init__")
      .def("forward", &GptqInt3MoeObj::forward)
      .def("land", &GptqInt3MoeObj::land)
      .def("adapt", &GptqInt3MoeObj::adapt)
      .def("reload", &GptqInt3MoeObj::reload)
      .def("reserve_reload_buffers", &GptqInt3MoeObj::reserve_reload_buffers)
      .def("reload_buffers", &GptqInt3MoeObj::reload_buffers)
      .def("max_rows", &GptqInt3MoeObj::max_rows)
      .def("max_routes", &GptqInt3MoeObj::max_routes);
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(register_once, register_gptq_int3_moe);

}  // namespace sglang::gptq_int3
