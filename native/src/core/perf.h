#pragma once

#include <atomic>
#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define TELA_HAS_NVTX 1
#define NVTX_AS_SYSTEM_HEADER
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace tela::perf {

struct Fusion {
  std::atomic<bool> seen{false};
  std::atomic<bool> off{false};
  std::atomic<bool> warn_off{false};
  std::atomic<const char*> reason{nullptr};

  Fusion() noexcept = default;
  Fusion(const Fusion& o) noexcept
      : seen(o.seen.load(std::memory_order_acquire)),
        off(o.off.load(std::memory_order_acquire)),
        warn_off(o.warn_off.load(std::memory_order_acquire)),
        reason(o.reason.load(std::memory_order_acquire)) {}
  Fusion& operator=(const Fusion& o) noexcept {
    if (this != &o) {
      reason.store(o.reason.load(std::memory_order_acquire), std::memory_order_relaxed);
      warn_off.store(o.warn_off.load(std::memory_order_acquire), std::memory_order_relaxed);
      off.store(o.off.load(std::memory_order_acquire), std::memory_order_relaxed);
      seen.store(o.seen.load(std::memory_order_acquire), std::memory_order_release);
    }
    return *this;
  }

  void reset() noexcept {
    seen.store(false, std::memory_order_relaxed);
    off.store(false, std::memory_order_relaxed);
    warn_off.store(false, std::memory_order_relaxed);
    reason.store(nullptr, std::memory_order_release);
  }

  void hit(bool active, const char* off_reason = nullptr, bool is_warn = true) noexcept {
    if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
    if (active) return;
    const bool was_off = off.load(std::memory_order_acquire);
    const bool was_warn = warn_off.load(std::memory_order_acquire);
    if (!was_off || (is_warn && !was_warn)) {
      reason.store(off_reason ? off_reason : "unknown", std::memory_order_relaxed);
      if (is_warn) warn_off.store(true, std::memory_order_release);
      off.store(true, std::memory_order_release);
    }
  }
};

struct CudaGraphStats {
  std::atomic<bool> seen{false};
  std::atomic<int> captures{0};
  std::atomic<int> replays{0};
  std::atomic<const char*> off_reason{nullptr};
  std::atomic<bool> warn_off{false};

  void reset() noexcept {
    seen.store(false, std::memory_order_relaxed);
    captures.store(0, std::memory_order_relaxed);
    replays.store(0, std::memory_order_relaxed);
    off_reason.store(nullptr, std::memory_order_relaxed);
    warn_off.store(false, std::memory_order_release);
  }

  void record_off(const char* reason, bool is_warn = false) noexcept {
    seen.store(true, std::memory_order_release);
    const char* cur = off_reason.load(std::memory_order_acquire);
    const bool was_warn = warn_off.load(std::memory_order_acquire);
    if (!cur || (is_warn && !was_warn)) {
      off_reason.store(reason ? reason : "unknown", std::memory_order_relaxed);
      if (is_warn) warn_off.store(true, std::memory_order_release);
    }
  }

  void record_capture() noexcept {
    seen.store(true, std::memory_order_release);
    captures.fetch_add(1, std::memory_order_relaxed);
  }

  void record_replay() noexcept {
    seen.store(true, std::memory_order_release);
    replays.fetch_add(1, std::memory_order_relaxed);
  }
};

struct RefCacheStats {
  bool active = false;
  std::string steps;
  int ref_pct = 0;
};

// GPU phase accumulators for the DiT block internals (linear vs attention).
// Each phase records a CUDA event pair on the compute stream; the totals are
// summed after the final sync. Events are cheap (~us) at 4 pairs per block.
struct CUstream;  // forward decl: cudaStream_t is a struct CUstream_st*

// GPU phase accumulators for the DiT block internals (linear vs attention).
// Each phase records a CUDA event pair on the compute stream; totals are
// summed after the final sync. Events are cheap (~us) at 4 pairs per block.
struct Phases {
  struct Pair {
    void* start = nullptr;  // cudaEvent_t
    void* end = nullptr;
    bool valid = false;
  };
  std::vector<Pair> linear;
  std::vector<Pair> attention;
  std::vector<void*> linear_pool_;     // pre-created cudaEvent_t slots (reused)
  std::vector<void*> attention_pool_;
  double linear_ms = -1.0;
  double attention_ms = -1.0;

  void begin_linear(CUstream* s);
  void end_linear(CUstream* s);
  void begin_attention(CUstream* s);
  void end_attention(CUstream* s);
  // Sums all recorded pairs; call once after the last stream sync.
  void finalize();
  void reset() noexcept;
};

struct State {
  Phases phases;
  Fusion qkv_chunk;
  Fusion quant_norm;
  Fusion attn_gate;
  Fusion swiglu_quant;
  Fusion mlp_gate;
  CudaGraphStats cuda_graph;
  RefCacheStats ref_cache;
  std::atomic<int> text_evictions{0};
  std::atomic<int> heap_parks{0};
  std::atomic<const char*> heap_park_reason{nullptr};
  std::atomic<bool> overlap_encode{false};
  std::atomic<int> gpu_limit{100};
  std::string vram_plan;
  mutable std::mutex notes_mu;
  std::unordered_map<std::string, std::pair<std::size_t, std::string>> notes;

  void reset();
  void record_heap_park(const char* reason);
  void set_ref_cache(RefCacheStats stats);
  void set_vram_plan(std::string plan);
  void note(const char* tag, const char* reason);
  std::string cuda_graph_summary() const;
  std::string ref_cache_summary() const;
  void emit(int streamed_blocks, int total_blocks, double enc_ms, double dit_ms, double vae_ms, double total_ms) const;
};

State& state();

struct Range {
#ifdef TELA_HAS_NVTX
  explicit Range(const char* name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
#else
  explicit Range(const char*) {}
#endif
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

}
