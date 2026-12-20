#include "core/perf.h"

#include <format>
#include <string>

#include <cuda_runtime.h>

#include "core/log.h"

namespace tela::perf {
namespace {

std::string format_fusion(const Fusion& f) {
  if (!f.seen.load(std::memory_order_acquire)) return "N/A";
  if (!f.off.load(std::memory_order_acquire)) return "ON";
  const char* reason = f.reason.load(std::memory_order_acquire);
  return std::format("OFF({})", reason ? reason : "unknown");
}

}


// ---- Phases (CUDA event based) ----
// cudaEventCreate is a synchronizing call: with 4 phases per block x 50 blocks
// x 4 steps it stalled the pipeline by ~20s. Reuse events from a fixed pool
// instead (events are re-recordable without re-creation); finalize only
// queries elapsed time and resets for the next render.

namespace {
cudaEvent_t pool_get(std::vector<void*>& pool, std::size_t i) {
  while (pool.size() <= i) {
    cudaEvent_t ev = nullptr;
    if (cudaEventCreate(&ev) != cudaSuccess) return nullptr;
    pool.push_back(static_cast<void*>(ev));
  }
  return static_cast<cudaEvent_t>(pool[i]);
}
}  // namespace

void Phases::begin_linear(CUstream* s) {
  Pair p;
  p.start = pool_get(linear_pool_, linear.size() * 2);
  p.end = pool_get(linear_pool_, linear.size() * 2 + 1);
  if (!p.start || !p.end) return;
  p.valid = true;
  cudaEventRecord(static_cast<cudaEvent_t>(p.start), reinterpret_cast<cudaStream_t>(s));
  linear.push_back(p);
}
void Phases::end_linear(CUstream* s) {
  if (linear.empty()) return;
  cudaEventRecord(static_cast<cudaEvent_t>(linear.back().end), reinterpret_cast<cudaStream_t>(s));
}
void Phases::begin_attention(CUstream* s) {
  Pair p;
  p.start = pool_get(attention_pool_, attention.size() * 2);
  p.end = pool_get(attention_pool_, attention.size() * 2 + 1);
  if (!p.start || !p.end) return;
  p.valid = true;
  cudaEventRecord(static_cast<cudaEvent_t>(p.start), reinterpret_cast<cudaStream_t>(s));
  attention.push_back(p);
}
void Phases::end_attention(CUstream* s) {
  if (attention.empty()) return;
  cudaEventRecord(static_cast<cudaEvent_t>(attention.back().end), reinterpret_cast<cudaStream_t>(s));
}
void Phases::finalize() {
  auto sum = [](std::vector<Pair>& v) {
    double total = 0.0;
    for (Pair& p : v) {
      if (!p.valid) continue;
      float ms = 0.f;
      if (cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(p.start), static_cast<cudaEvent_t>(p.end)) == cudaSuccess)
        total += ms;
      p.valid = false;  // slot reused next render; events stay in the pool
    }
    v.clear();
    return total;
  };
  linear_ms = sum(linear);
  attention_ms = sum(attention);
}
void Phases::reset() noexcept {
  linear.clear();
  attention.clear();
  linear_ms = -1.0;
  attention_ms = -1.0;
}

State& state() {
  static State s;
  return s;
}

void State::reset() {
  qkv_chunk.reset();
  quant_norm.reset();
  attn_gate.reset();
  swiglu_quant.reset();
  mlp_gate.reset();
  cuda_graph.reset();
  text_evictions.store(0, std::memory_order_relaxed);
  heap_parks.store(0, std::memory_order_relaxed);
  heap_park_reason.store(nullptr, std::memory_order_release);
  overlap_encode.store(false, std::memory_order_release);
  gpu_limit.store(100, std::memory_order_release);
  std::lock_guard<std::mutex> lk(notes_mu);
  ref_cache = {};
  vram_plan.clear();
  notes.clear();
}

void State::record_heap_park(const char* reason) {
  heap_parks.fetch_add(1, std::memory_order_relaxed);
  if (reason) {
    const char* expected = nullptr;
    heap_park_reason.compare_exchange_strong(expected, reason, std::memory_order_acq_rel, std::memory_order_acquire);
  }
}

void State::set_ref_cache(RefCacheStats stats) {
  std::lock_guard<std::mutex> lk(notes_mu);
  ref_cache = std::move(stats);
}

void State::set_vram_plan(std::string plan) {
  std::lock_guard<std::mutex> lk(notes_mu);
  vram_plan = std::move(plan);
}

void State::note(const char* tag, const char* reason) {
  std::lock_guard<std::mutex> lk(notes_mu);
  auto& entry = notes[tag ? tag : "unknown"];
  ++entry.first;
  if (entry.second.empty() && reason && *reason) entry.second = reason;
}

std::string State::cuda_graph_summary() const {
  if (!cuda_graph.seen.load(std::memory_order_acquire)) return "N/A";
  const int reps = cuda_graph.replays.load(std::memory_order_relaxed);
  const char* reason = cuda_graph.off_reason.load(std::memory_order_acquire);
  if (reps > 0) {
    if (reason) return std::format("ON(replays={},partial={})", reps, reason);
    return std::format("ON(replays={})", reps);
  }
  return std::format("OFF({})", reason ? reason : "disabled");
}

std::string State::ref_cache_summary() const {
  std::lock_guard<std::mutex> lk(notes_mu);
  if (!ref_cache.active) return "OFF";
  return std::format("ON(steps={},ref={}%)", ref_cache.steps, ref_cache.ref_pct);
}

void State::emit(int streamed_blocks, int total_blocks, double enc_ms, double dit_ms, double vae_ms,
                 double total_ms) const {
  const int text_ev = text_evictions.load(std::memory_order_relaxed);
  const int parks = heap_parks.load(std::memory_order_relaxed);
  const int limit = gpu_limit.load(std::memory_order_acquire);
  const bool overlap = overlap_encode.load(std::memory_order_acquire);
  const std::string limit_field = limit < 100 ? std::format(" gpu_limit={}%", limit) : std::string{};
  std::string vram_field;
  {
    std::lock_guard<std::mutex> lk(notes_mu);
    if (!vram_plan.empty()) vram_field = " vram_plan=" + vram_plan;
  }
  const double lin_s = phases.linear_ms / 1000.0;
  const double attn_s = phases.attention_ms / 1000.0;
  log(std::format(
      "[tela:perf] qkv_chunk={} quant_norm={} attn_gate={} swiglu_quant={} mlp_gate={} cuda_graph={} ref_cache={} "
      "text_evictions={} heap_parks={} streamed_blocks={}/{} overlap_encode={}{} "
      "enc={:.2f}s dit={:.2f}s vae={:.2f}s total={:.2f}s dit_phases(lin={:.1f}s attn={:.1f}s){}",
      format_fusion(qkv_chunk), format_fusion(quant_norm), format_fusion(attn_gate),
      format_fusion(swiglu_quant), format_fusion(mlp_gate), cuda_graph_summary(), ref_cache_summary(), text_ev, parks,
      streamed_blocks, total_blocks, overlap ? "ON" : "OFF", limit_field, enc_ms / 1000.0, dit_ms / 1000.0,
      vae_ms / 1000.0, total_ms / 1000.0,
      phases.linear_ms / 1000.0,
      phases.attention_ms / 1000.0,
      vram_field), {});

  std::string warns;
  auto add_warn = [&](std::string_view item) {
    if (!warns.empty()) warns += "; ";
    warns += item;
  };
  for (const auto& [name, f] : {std::pair{"qkv_chunk", &qkv_chunk}, std::pair{"quant_norm", &quant_norm},
                                std::pair{"attn_gate", &attn_gate}, std::pair{"swiglu_quant", &swiglu_quant},
                                std::pair{"mlp_gate", &mlp_gate}}) {
    if (f->warn_off.load(std::memory_order_acquire)) {
      const char* reason = f->reason.load(std::memory_order_acquire);
      add_warn(std::format("{}=OFF({})", name, reason ? reason : "unknown"));
    }
  }
  if (cuda_graph.warn_off.load(std::memory_order_acquire)) {
    const char* reason = cuda_graph.off_reason.load(std::memory_order_acquire);
    add_warn(std::format("cuda_graph=OFF({})", reason ? reason : "unknown"));
  }
  if (text_ev > 0) add_warn(std::format("text_evictions={} (text_encoder evicted after encode_prompt)", text_ev));
  if (parks > 0) {
    const char* reason = heap_park_reason.load(std::memory_order_acquire);
    add_warn(std::format("heap_parks={} ({})", parks, reason ? reason : "vram"));
  }
  {
    std::lock_guard<std::mutex> lk(notes_mu);
    for (const auto& [tag, info] : notes)
      add_warn(std::format("{}(x{}: {})", tag, info.first,
                           info.second.empty() ? std::string_view("fallback") : std::string_view(info.second)));
  }
  if (!warns.empty()) log("[tela:perf:warn] " + warns, {});
}

}
