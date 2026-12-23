#include "models/h3/dit_graph.h"
#include "models/h3/dit.h"
#include "models/h3/dit_liteca.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/controlnet.h"
#include "models/h3/hessian.h"
#include "models/h3/qkv.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/dit_sampler_internal.h"

#include <chrono>

#include "core/check.h"
#include "core/duty.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/reuse.h"
#include "models/h3/kernels/dit_embed.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

constexpr int k_inner = heads * head_dim;
constexpr float k_visual_pin = 0.999f;

// Host-side DiT profiler (TELA_DIT_PROFILE=1). Complements perf::Phases, which
// only covers the qkv/attention, out-proj and MLP regions with CUDA events.
// Everything else in a DiT step (weight streaming, block rebasing, adaln
// projection, embed, head, sampler math) was previously unaccounted for.
struct DitProfile {
  bool on = std::getenv("TELA_DIT_PROFILE") != nullptr;
  double mod_ms = 0, embed_ms = 0, blocks_ms = 0, head_ms = 0;
  double lease_ms = 0, pre_ms = 0, attn_ms = 0, out_ms = 0, mlp_ms = 0;
  double setup_ms = 0, pace_ms = 0;
  double loop_ms = 0, iter_ms = 0, gate_ms = 0;
  double release_ms = 0;
  double call_ms = 0;
  long evals = 0, blocks = 0;
  ~DitProfile() {
    if (!on || evals == 0) return;
    const double total = mod_ms + embed_ms + blocks_ms + head_ms;
    const double in_blocks = lease_ms + pre_ms + attn_ms + out_ms + mlp_ms;
    std::printf("[dit-profile] evals=%ld blocks=%ld  host total=%.2fs\n", evals, blocks, total / 1e3);
    std::printf("[dit-profile]   evaluate : mod=%.2fs embed=%.2fs blocks=%.2fs head=%.2fs\n", mod_ms / 1e3,
                embed_ms / 1e3, blocks_ms / 1e3, head_ms / 1e3);
    std::printf("[dit-profile]   in blocks: lease=%.2fs pre=%.2fs attn=%.2fs out=%.2fs mlp=%.2fs other=%.2fs\n",
                lease_ms / 1e3, pre_ms / 1e3, attn_ms / 1e3, out_ms / 1e3, mlp_ms / 1e3,
                (blocks_ms - in_blocks) / 1e3);
    std::printf("[dit-profile]   in blocks: setup(ring/prefetch)=%.2fs pace+progress=%.2fs\n", setup_ms / 1e3,
                pace_ms / 1e3);
    std::printf("[dit-profile]   loop=%.2fs iter_body=%.2fs (sum of the regions above should match)\n", loop_ms / 1e3,
                iter_ms / 1e3);
    std::printf("[dit-profile]   ring slot release (guard dtor)=%.2fs  run_block call=%.2fs\n", release_ms / 1e3,
                call_ms / 1e3);
    std::fflush(stdout);
  }
};

DitProfile& dit_profile() {
  static DitProfile p;
  return p;
}

struct DitClock {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  double lap() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
    t0 = now;
    return ms;
  }
};

// GPU-side breakdown of the DiT attention region (TELA_DIT_GPU_PROFILE=1).
// perf::Phases only times the whole region; this splits it into qkv GEMM,
// plan construction, the attention kernel itself and the plan epilogue.
struct DitGpuProfile {
  enum Slot { kQkv = 0, kPlanMake, kAttend, kPlanFinish, kSlotCount };
  struct Pair { int slot = 0; cudaEvent_t a = nullptr, b = nullptr; };
  bool on = std::getenv("TELA_DIT_GPU_PROFILE") != nullptr;
  double ms[kSlotCount] = {0, 0, 0, 0};
  int calls[kSlotCount] = {0, 0, 0, 0};
  std::vector<Pair> pairs;

  void begin(int slot, cudaStream_t s) {
    if (!on) return;
    Pair p;
    p.slot = slot;
    cudaEventCreate(&p.a);
    cudaEventCreate(&p.b);
    cudaEventRecord(p.a, s);
    pairs.push_back(p);
  }
  void end(cudaStream_t s) {
    if (!on || pairs.empty()) return;
    cudaEventRecord(pairs.back().b, s);
  }
  ~DitGpuProfile() {
    if (!on || pairs.empty()) return;
    for (const Pair& p : pairs) {
      float e = 0.f;
      if (p.a && p.b && cudaEventElapsedTime(&e, p.a, p.b) == cudaSuccess) {
        ms[p.slot] += e;
        ++calls[p.slot];
      }
      if (p.a) cudaEventDestroy(p.a);
      if (p.b) cudaEventDestroy(p.b);
    }
    std::printf("[dit-gpu] qkv_gemm=%.2fs(%d) plan_make=%.2fs(%d) attend=%.2fs(%d) plan_finish=%.2fs(%d)\n",
                ms[kQkv] / 1e3, calls[kQkv], ms[kPlanMake] / 1e3, calls[kPlanMake], ms[kAttend] / 1e3,
                calls[kAttend], ms[kPlanFinish] / 1e3, calls[kPlanFinish]);
    std::fflush(stdout);
  }
};

DitGpuProfile& dit_gpu_profile() {
  static DitGpuProfile p;
  return p;
}
constexpr float k_audio_pin = 1.f;
constexpr int k_mask_levels = 32;
constexpr std::size_t k_row_mod_threshold = 16;

void add_block_linears(std::vector<lora::Linear>& out, const std::string& prefix) {
  out.push_back({prefix + "attn.qkv_proj", 3 * k_inner, hidden});
  out.push_back({prefix + "attn.out_proj", hidden, k_inner});
  out.push_back({prefix + "mlp.fc1", 2 * ffn, hidden});
  out.push_back({prefix + "mlp.fc2", hidden, ffn});
}

void require_audio_stream(bool available) {
  if (!available)
    throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
}

int tag_of(layout::Kind kind) {
  switch (kind) {
    case layout::Kind::text: return 1;
    case layout::Kind::audio:
    case layout::Kind::cond_audio:
    case layout::Kind::ref_audio: return 2;
    case layout::Kind::video:
    case layout::Kind::cond:
    case layout::Kind::ref_img: return 0;
  }
  throw std::runtime_error("modulation: unknown segment kind");
}

std::vector<float> video_row_timesteps(std::span<const float> mask, int frames, int h, int w, float stream_t,
                                       float sigma, float pin, float diff_threshold) {
  if (frames <= 0 || h <= 0 || w <= 0 || (h % patch) != 0 || (w % patch) != 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t expected = std::size_t(latent_channels) * std::size_t(frames) * std::size_t(h) * std::size_t(w);
  if (mask.size() != expected) throw std::runtime_error("request: video mask shape does not match latent dimensions");

  const int ph = h / patch, pw = w / patch;
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t t_hw = std::size_t(frames) * hw;
  std::vector<float> out(std::size_t(frames) * ph * pw, stream_t);
  for (int t = 0; t < frames; ++t) {
    for (int py = 0; py < ph; ++py) {
      for (int px = 0; px < pw; ++px) {
        float m = 0.f;
        const std::size_t cell = std::size_t(t) * hw + std::size_t(2 * py) * w + std::size_t(2 * px);
        for (int c = 0; c < latent_channels; ++c) {
          const float* p = mask.data() + std::size_t(c) * t_hw + cell;
          m = std::max({m, p[0], p[1], p[w], p[w + 1]});
        }
        m = std::clamp(m, 0.f, 1.f);
        float t_row = stream_t;
        if (diff_threshold >= 0.f) {
          t_row = (m > 1e-6f && m > diff_threshold) ? stream_t : pin;
        } else if (m >= 1.f - 1e-3f) {
          t_row = stream_t;
        } else if (m <= 1e-6f) {
          t_row = pin;
        } else {
          const double q = std::ceil(double(m) * double(k_mask_levels)) / double(k_mask_levels);
          t_row = (q >= 1.0 - 1e-6) ? stream_t : float(std::min(1.0 - q * double(sigma), double(pin)));
        }
        out[(std::size_t(t) * ph + py) * pw + px] = t_row;
      }
    }
  }
  return out;
}

std::vector<float> frame_timesteps(std::span<const float> mask, int frames, std::size_t channels, float stream_t,
                                   float sigma, float pin) {
  if (frames <= 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t denom = channels * std::size_t(frames);
  if (denom == 0 || mask.size() % denom != 0)
    throw std::runtime_error("request: per-row denoise mask levels are not supported");
  const std::size_t spatial = mask.size() / denom;
  const auto label = [&](float m) { return m >= 1.f - 1e-3f ? stream_t : std::min(1.f - m * sigma, pin); };
  std::vector<float> out(std::size_t(frames), stream_t);
  for (int t = 0; t < frames; ++t) {
    const float first = label(mask[std::size_t(t) * spatial]);
    for (std::size_t c = 0; c < channels; ++c) {
      const std::size_t base = (c * std::size_t(frames) + std::size_t(t)) * spatial;
      for (std::size_t s = 0; s < spatial; ++s)
        if (label(mask[base + s]) != first)
          throw std::runtime_error("request: per-row denoise mask levels are not supported");
    }
    out[std::size_t(t)] = first;
  }
  return out;
}

float active_stream_timestep(std::span<const float> per_frame, float stream_t) {
  if (per_frame.empty()) return stream_t;
  for (float t : per_frame)
    if (t == stream_t) return stream_t;
  return per_frame.front();
}

int count_ranges(const Modulation& mod, int rows) {
  return int(std::count_if(mod.ranges.begin(), mod.ranges.end(), [&](const norm::Range& r) { return r.begin < rows; }));
}

bool should_fuse_gate(const gpu::Profile& profile) noexcept {
  return linear::is_quantized(profile.precision.weights);
}

// Layer identity bits for the TELA_F16_LAYERS bisect mask: bit0=other
// (condition/refiner/stage), bit1=qkv, bit2=out, bit3=fc1. fc2 is handled
// separately in make_mlp (its scale differs).
constexpr int k_f16_bit_other = 0x1;
constexpr int k_f16_bit_qkv = 0x2;
constexpr int k_f16_bit_out = 0x4;
constexpr int k_f16_bit_fc1 = 0x8;

// Scaled-domain factor shared by the fp16 chain: qkv input /16, swiglu up
// branch /16, gate unscale x16 (Sol-Attn _ATTN_FIXED_SCALE/_BS).
constexpr float k_f16_domain = 16.f;

linear::Path path_for(linear::Format format, linear::Path model_path) noexcept {
  return (format == linear::Format::int4 || format == linear::Format::nvfp4) ? model_path : linear::Path::base;
}

nn::Linear make_linear(const linear::Weight& w, linear::Format format, linear::Path path,
                       std::span<const lora::Factors> branch, int layer_bit = k_f16_bit_other,
                       bool allow_f16 = true) noexcept {
  // TELA_F16_SPILL=1: Sol-Attn style scaled-domain fp16 chain. Every DiT linear
  // layer routes its bf16 GEMM through cuBLASLt fp16 (Ring spill holds fp16
  // contents when TELA_F16_SPILL_W=1). Scale domains:
  //   qkv   scale=4: input h (O(34)) divided by 16 -> the fp16 D output (75k
  //         real / 16 = 4.7k) fits fp16; q/k are restored by RMSNorm homogeneity
  //         inside attention; v flows /16 into out_proj.
  //   out   scale=0: input is already the /16 domain; output = out_proj/16
  //         (39k/16 = 2.4k, fits fp16); unscaled at add_gated (Gate::y_scale).
  //   fc1   scale=0: input is the AdaNorm output in the real domain (O(34));
  //         fc1 output (585) is fp16-safe.
  //   fc2   scale=0: input is the scaled-swiglu act (/16); fc2 output (501k/16
  //         = 31k) fits fp16; unscaled at add_gated.
  // TELA_F16_LAYERS=<mask> bisect switch: bit0=other, bit1=qkv, bit2=out,
  // bit3=fc1. Default 0xF = all on.
  static const int layer_mask = [] {
    const char* m = std::getenv("TELA_F16_LAYERS");
    return m ? std::atoi(m) : 0xF;
  }();
  static const bool spill_f16 = [] {
    const char* v = std::getenv("TELA_F16_SPILL");
    return v && v[0] == '1';
  }();
  nn::Linear lin{.w = w, .format = format, .path = path, .branch = branch, .chunk_rows = 0};
  if (!allow_f16 || !spill_f16 || format != linear::Format::bf16 || !(layer_mask & layer_bit)) return lin;
  // Only the condition projection (other bit) needs a /16 output domain: its
  // input is the raw text embedding (15.9k) and its output reaches 75k. The
  // main-DiT qkv output is only ~O(30) (AdaNorm output O(4) x weight), so it
  // stays at scale 0 - keeping its LoRA branch (added in the real domain)
  // domain-consistent. out/fc1/fc2 consume real-domain activations and produce
  // real-domain outputs at scale 0.
  lin.f16_scale_bits = (layer_bit == k_f16_bit_other || layer_bit == k_f16_bit_qkv) ? 4 : 0;
  return lin;
}

nn::Mlp make_mlp(const linear::Weight& fc1, const linear::Weight& fc2, linear::Format format, linear::Path path,
                 std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
                 int fused_chunk_rows, bool swiglu_quant, bool allow_f16 = true) noexcept {
  auto fc2_lin = make_linear(fc2, format, path, fc2_branch, k_f16_bit_other, allow_f16);
  // fc2's gated-swiglu input (max ~21.4k) fits fp16, but its OUTPUT reaches
  // ~501k (8.5x input) - beyond fp16's 65504. Scale the input by /8 (bits=3):
  // the fp16 D output = fc2/8 = 62.6k fits, and the mlp gate unscales x8.
  static const bool spill_f16_mlp = [] {
    const char* v = std::getenv("TELA_F16_SPILL");
    return v && v[0] == '1';
  }();
  if (allow_f16 && format == linear::Format::bf16 && spill_f16_mlp) fc2_lin.f16_scale_bits = 3;
  // TELA_F16_FC2=<bits> overrides; -1 force-disables fc2's fp16 path (bisect).
  if (allow_f16) {
    if (const char* v = std::getenv("TELA_F16_FC2")) {
      const int bits = std::atoi(v);
      if (format == linear::Format::bf16) {
        if (bits < 0) fc2_lin.f16_scale_bits = -1;
        else if (bits >= 0) fc2_lin.f16_scale_bits = bits;
      }
    }
  }
  // The swiglu materialization keeps the up branch unscaled (the 21.4k product
  // fits fp16); fc2's GEMM prescale handles the output domain.
  return {.fc1 = make_linear(fc1, format, path, fc1_branch, k_f16_bit_fc1, allow_f16),
          .fc2 = fc2_lin,
          .act = nn::Activation::swiglu,
          .chunk_rows = mlp_rows,
          .fused_chunk_rows = fused_chunk_rows,
          .swiglu_quant = swiglu_quant,
          .swiglu_up_scale = (allow_f16 && spill_f16_mlp) ? k_f16_domain : 1.f};
}

linear::Weight sized_weight(const linear::Weight& w, int rows, int cols) noexcept {
  if (w.rows > 0 && w.cols > 0) return w;
  linear::Weight out = w;
  out.rows = rows;
  out.cols = cols;
  return out;
}

nn::AdaNorm refiner_norm(const __nv_bfloat16* weight, const Buffers& b, const float* shift = nullptr) noexcept {
  return {.weight = weight, .eps = eps, .shift = shift ? shift : b.zeros, .scale = b.zeros, .stride = 0,
          .ranges = b.text_range, .count = 1};
}

struct RefPostCtx {
  const RefLora* ref_lora = nullptr;
  const RefBlock* blk = nullptr;
  const nn::AdaNorm* norm = nullptr;
  const __nv_bfloat16* h = nullptr;
  void* scratch = nullptr;
};

void post_ref_qkv(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate*,
                  nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  r->ref_lora->add_qkv(*r->blk, r->norm->raw(), r->h, row_begin, row_begin + out.rows, out.data, r->scratch, stream,
                       row_begin);
}

void post_ref_out(void* raw, int, nn::Tensor<__nv_bfloat16> out, const nn::Gate* gate,
                  nn::Tensor<const __nv_bfloat16> in, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  if (gate) r->ref_lora->add_out_gate(*r->blk, in.data, 0, in.rows, gate->raw(), r->scratch, stream);
  else r->ref_lora->add_out(*r->blk, in.data, 0, in.rows, out.data, r->scratch, stream);
}

void post_ref_fc1(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate*,
                  nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  r->ref_lora->add_fc1(*r->blk, r->norm->raw(), r->h, row_begin, out.rows, row_begin, row_begin + out.rows, out.data,
                       r->scratch, stream);
}

void post_ref_fc2(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate* gate,
                  nn::Tensor<const __nv_bfloat16> in, linear::Input in_kind, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  if (gate)
    r->ref_lora->add_fc2_gate(*r->blk, in.data, row_begin, in.rows, row_begin, row_begin + in.rows, gate->raw(),
                              r->scratch, stream, in_kind);
  else
    r->ref_lora->add_fc2(*r->blk, in.data, row_begin, in.rows, row_begin, row_begin + in.rows, out.data, r->scratch,
                         stream, in_kind);
}

template <class T>
T* shift_ptr(T* ptr, std::intptr_t delta) noexcept {
  return ptr ? reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(ptr) + delta) : nullptr;
}

std::span<const lora::Factors> rebase_branch_span(std::span<const lora::Factors> src, std::uintptr_t old_base,
                                                  std::uintptr_t new_base, std::vector<lora::Factors>& dst) {
  if (src.empty()) return {};
  const std::size_t begin = dst.size();
  for (const lora::Factors& f : src) dst.push_back(lora::rebase(f, old_base, new_base));
  return {dst.data() + begin, src.size()};
}

void run_qkv_chunked_attn(Model& model, const Block& block, const plan::Position& at, const plan::Settings& attention,
                          const attn::Rows& rows, const nn::AdaNorm& norm1, nn::Tensor<__nv_bfloat16> h,
                          const nn::Linear& qkv_lin, const nn::LinearHooks& qkv_hooks, nn::Ctx& ac) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const cudaStream_t stream = ac.stream;
  const int n = rows.active_rows, total_rows = at.layout->rows;
  const int stat_slot = at.block * k_qkv_branches + b.qkv_cfg_branch;
  float* lagged_k_mean = b.qkv_stats + std::size_t(stat_slot) * attn::chunked::stats_floats_per_slot(heads);
  float* lagged_v_peak = lagged_k_mean + std::size_t(heads) * attn::head_dim;
  const bool has_lagged = b.qkv_stats_valid[stat_slot];
  const int tail_begin = plan::reusable_begin(*at.layout);
  const int G = std::max(1, b.head_groups);
  const int g_heads = heads / G;
  const int g_dim = g_heads * head_dim;
  const bool unaliased = G > 1;
  const bool is_dense = plan::is_dense_step(attention, at);

  __nv_bfloat16* reuse_store =
      rows.reuse == attn::Reuse::store ? model.plan.cache->acquire_store(at.block, stream) : nullptr;
  const __nv_bfloat16* reuse_load =
      rows.reuse == attn::Reuse::load ? model.plan.cache->acquire_load(at.block, stream) : nullptr;

  plan::SparkTables st{};
  std::int32_t *query_perm = nullptr, *key_perm = nullptr;
  plan::ReblockCache* rb_cache = nullptr;
  int warmup = 0, spark_idx = -1;
  bool want_reuse = false;
  if (!is_dense) {
    const void* spark_state = static_cast<const char*>(b.plan_state) + plan::dense_state_bytes(*at.layout, heads);
    st = plan::spark::tables(*at.layout, heads, spark_state);
    const std::size_t perm_stride = round_up(std::size_t(heads) * st.sparse_rows * 4, std::size_t(256));
    query_perm = static_cast<std::int32_t*>(b.plan_scratch);
    key_perm = reinterpret_cast<std::int32_t*>(static_cast<char*>(b.plan_scratch) + perm_stride);
    rb_cache = model.plan.reblock_cache.get();
    if (rb_cache) rb_cache->wait_d2h(stream);
    warmup = plan::warmup_steps(attention, at.steps);
    spark_idx = at.step - warmup;
    want_reuse = rb_cache && plan::spark::reuse_permutation(
                                 attention, at, warmup, rb_cache->can_reuse(at.block, at.step, st.sparse_rows, heads));
    if (want_reuse) {
      rb_cache->load_async(at.block, at.step, key_perm, stream);
      if (rows.reuse == attn::Reuse::load)
        attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, n, query_perm, stream);
      else
        query_perm = key_perm;
    }
  }

  perf::state().record_fusion("qkv_chunk", true);
  std::array<std::vector<lora::Factors>, 3> br_sub;
  const attn::Shape dense_shape = attn::pick_shape(precision.dense, gpu::device(model.profile.facts));
  const auto* dense_order = is_dense ? static_cast<const std::int32_t*>(b.plan_state) : nullptr;
  const auto* dense_inv = is_dense ? (dense_order + std::size_t(heads) * total_rows) : nullptr;

  const bool store_reblock = !is_dense && rb_cache && !want_reuse && attention.reblock_reuse &&
                             at.steps >= warmup + 2 && spark_idx >= 0 && at.step + 1 < at.steps;
  for (int g = 0; g < G; ++g) {
    const int h0 = g * g_heads, d0 = h0 * head_dim;
    nn::Ctx g_ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream, g == 0 ? ac.tap : nn::Tap{},
                                 g == 0 && ac.record_perf);
    auto attn_ws = g_ac.alloc_ws(b.attn_ws_bytes);
    float* g_k_mean = lagged_k_mean + std::size_t(h0) * attn::head_dim;
    float* g_v_peak = lagged_v_peak + std::size_t(h0) * attn::head_dim;
    float* g_v_next = b.qkv_v_peak_next + std::size_t(h0) * attn::head_dim;
    __nv_bfloat16* g_out = b.attn + std::size_t(h0) * attn::head_dim;

    QkvGroup qkv_sub{};
    if (G > 1) qkv_sub.slice(qkv_lin, d0, g_dim, br_sub);

    auto feed_chunks = [&](auto&& consume_chunk, auto&& consume_tail) {
      perf::Range nvtx_lin("linear");
      for (int r0 = 0; r0 < n; r0 += b.qkv_chunk) {
        auto cs = g_ac.scope();
        const int len = std::min(b.qkv_chunk, n - r0);
        attn::chunked::QkvChunkView view{};
        if (G == 1) {
          auto qkv = g_ac.alloc<__nv_bfloat16>(len, 3 * k_inner);
          qkv_lin.forward_slice(g_ac, norm1, h, r0, len, qkv, qkv_hooks);
          view = attn::chunked::QkvChunkView::interleaved(qkv.data, heads);
        } else {
          const nn::CodedTensor xq = qkv_lin.quantize_norm(g_ac, norm1, h, r0, len, qkv_hooks.tap_slot);
          const auto parts = qkv_sub.forward(g_ac, xq);
          view = attn::chunked::QkvChunkView::planar(parts[0].data, parts[1].data, parts[2].data, g_heads);
        }
        if (reuse_store)
          attn::chunked::extract_reuse_kv_chunk(view, block.k_norm, b.rope, eps, r0, len, tail_begin, total_rows,
                                                g_heads, reuse_store, stream, heads, h0);
        consume_chunk(view, r0, len);
      }
      if (reuse_load) consume_tail(reuse_load);
    };

    if (is_dense) {
      const attn::chunked::DenseCtx dctx = attn::chunked::dense_begin(
          precision.dense, total_rows, n, g_heads, has_lagged, attn_ws.data,
          dense_order + std::size_t(h0) * total_rows, dense_inv + std::size_t(h0) * total_rows, block.q_norm,
          block.k_norm, b.rope, eps, b.attn, g_k_mean, g_v_peak, g_v_next, stream, unaliased, heads, h0);
      feed_chunks([&](const attn::chunked::QkvChunkView& qkv, int r0, int len) {
                    attn::chunked::dense_consume_chunk(dctx, qkv, r0, len, stream);
                  },
                  [&](const __nv_bfloat16* tail) { attn::chunked::dense_consume_reuse_tail(dctx, tail, stream); });
      perf::Range nvtx_attn("attention");
      attn::chunked::dense_finish_and_run(dctx, dense_shape, g_out, stream, heads);
    } else {
      std::int32_t* g_key_perm = key_perm + std::size_t(h0) * st.sparse_rows;
      std::int32_t* g_query_perm =
          (want_reuse && rows.reuse != attn::Reuse::load) ? g_key_perm : (query_perm + std::size_t(h0) * st.sparse_rows);
      attn::chunked::SparkCtx sctx = attn::chunked::spark_begin(
          precision.sparse, total_rows, n, g_heads, st.sparse_rows, attention.topk, want_reuse, has_lagged,
          attn_ws.data, b.attn, st.order + std::size_t(h0) * total_rows, st.q_samples, st.sample_slot,
          st.sample_count, g_query_perm, g_key_perm, block.q_norm, block.k_norm, b.rope, eps, g_k_mean, g_v_peak,
          g_v_next, stream, unaliased, heads, h0);
      feed_chunks([&](const attn::chunked::QkvChunkView& qkv, int r0, int len) {
                    attn::chunked::spark_consume_chunk(sctx, qkv, r0, len, stream);
                  },
                  [&](const __nv_bfloat16* tail) { attn::chunked::spark_consume_reuse_tail(sctx, tail, stream); });
      perf::Range nvtx_attn("attention");
      if (!want_reuse) {
        attn::chunked::spark_even_reblock(sctx, stream);
        if (store_reblock && g == G - 1) rb_cache->store_async(at.block, at.step, key_perm, stream);
        if (rows.reuse == attn::Reuse::load)
          attn::compact_query_permutation(g_key_perm, st.order + std::size_t(h0) * total_rows, total_rows,
                                          st.sparse_rows, g_heads, n, g_query_perm, stream);
        else
          sctx.query_perm = g_key_perm;
      }
      attn::chunked::spark_finish_and_run(sctx, g_out, stream, heads);
    }
  }

  if (reuse_store) model.plan.cache->commit_store(at.block, stream);
  if (reuse_load)
    model.plan.cache->release_load(at.block, stream, at.block + 1 < plan::reuse_blocks_for_step(attention, at));
  if (!is_dense && rb_cache) rb_cache->wait_d2h(stream);
  b.qkv_stats_valid[stat_slot] = true;
}

void run_full_attn(Model& model, const Block& block, const plan::Position& at, const plan::Settings& attention,
                   const attn::Rows& rows, const nn::AdaNorm& norm1, nn::Tensor<__nv_bfloat16> h,
                   const nn::Linear& qkv_lin, const nn::LinearHooks& qkv_hooks, nn::Ctx& ac) {
  const gpu::Precision& precision = model.profile.precision;
  const Buffers& b = model.buffers;
  const cudaStream_t stream = ac.stream;
  const perf::OffReason qkv_off = !linear::is_quantized(qkv_lin.format) ? nn::k_off_bf16
                                  : attention.qkv_chunk == 0            ? perf::k_off_user
                                                                        : k_off_rows_le_32k;
  perf::state().record_fusion("qkv_chunk", false, qkv_off);

  auto qkv_full = ac.alloc<__nv_bfloat16>(at.layout->rows, 3 * k_inner);
  DitGpuProfile& gp = dit_gpu_profile();
  {
    perf::Range nvtx_lin("linear");
    gp.begin(DitGpuProfile::kQkv, stream);
    qkv_lin.forward_slice(ac, norm1, h, 0, rows.active_rows, qkv_full.slice(0, rows.active_rows), qkv_hooks);
    gp.end(stream);
  }
  auto attn_ws = ac.alloc_ws(b.attn_ws_bytes);
  attn::Args args{.qkv = qkv_full.data, .q_norm = block.q_norm, .k_norm = block.k_norm, .rope = b.rope, .eps = eps,
                  .rows = at.layout->rows, .heads = heads, .device = gpu::device(model.profile.facts),
                  .path = precision.dense, .workspace = attn_ws.data, .workspace_bytes = attn_ws.bytes, .out = b.attn};
  perf::Range nvtx_attn("attention");
  gp.begin(DitGpuProfile::kPlanMake, stream);
  const attn::Plan plan = plan::make(attention, at, rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
  gp.end(stream);
  if (plan.keys != attn::Keys::all) args.path = precision.sparse;
  gp.begin(DitGpuProfile::kAttend, stream);
  attn::attend(args, plan, stream);
  gp.end(stream);
  gp.begin(DitGpuProfile::kPlanFinish, stream);
  plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
  gp.end(stream);
}

void embed_layout_inputs(const Weights& w, const Buffers& b, const Request& request, const StepView& view,
                         const float* x_in, cudaStream_t stream) {
  const layout::Layout& layout = *view.layout;
  const bool drop_kf = &layout == &request.layout_no_kf;
  const float* x_audio = x_in + b.latents.video_floats;
  const float sigma_v = std::max(view.sigmas.audio, 1e-6f);
  const float carry =
      request.audio_scale == 1.f ? 1.f : shift_sigma(sigma_v, request.shift_video, request.shift_audio) / sigma_v;
  embed::patchify(x_in, request.video_t, view.video_h, view.video_w, b.video_rows, stream);
  if (request.audio_t > 0) embed::pack_audio(x_audio, request.audio_t, carry, b.audio_rows, stream);

  int cond_video = drop_kf ? request.cond_video_no_kf_rows : 0;
  int cond_audio = drop_kf ? request.cond_audio_no_kf_rows : 0;
  for (const layout::Segment& segment : layout.segments) {
    const int n = segment.end - segment.begin;
    __nv_bfloat16* to = b.h + std::size_t(layout.engine_row[segment.begin]) * hidden;
    switch (segment.kind) {
      case layout::Kind::text:
        CUDA_CHECK(cudaMemcpyAsync(to, b.text, std::size_t(n) * hidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   stream));
        break;
      case layout::Kind::cond:
      case layout::Kind::ref_img:
        embed::project(b.cond_video + std::size_t(cond_video) * video_in, n, video_in, w.io.video_patch,
                       w.io.video_patch_bias, to, stream);
        cond_video += n;
        break;
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio:
        require_audio_stream(w.io.audio_patch != nullptr);
        embed::project(b.cond_audio + std::size_t(cond_audio) * audio_in, n, audio_in, w.io.audio_patch,
                       w.io.audio_patch_bias, to, stream);
        cond_audio += n;
        break;
      case layout::Kind::audio:
        require_audio_stream(w.io.audio_patch != nullptr);
        embed::project(b.audio_rows, n, audio_in, w.io.audio_patch, w.io.audio_patch_bias, to, stream);
        break;
      case layout::Kind::video:
        embed::project(b.video_rows, n, video_in, w.io.video_patch, w.io.video_patch_bias, to, stream);
        break;
    }
  }
}

void run_block_impl(Model& model, const Block& block_in, const plan::Position& at, const Modulation& mod,
                    const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
                    const layout::Layout* h3_layout, Ring* linear_ring, int linear_p_base,
                    LiteCaPass* liteca = nullptr);
void run_block_f32res(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
                      const plan::Settings& attention, __nv_bfloat16* h_bf16, float* h32, cudaStream_t stream);
void run_block_fp16safe(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
                        const plan::Settings& attention, __nv_bfloat16* h_bf16, float* h32, cudaStream_t stream,
                        LiteCaPass* liteca = nullptr);

namespace {
constexpr std::size_t k_fp8_fold_ws_bytes = std::size_t(64) << 20;

bool block_has_fp8(const Block& blk) noexcept {
  return blk.qkv.codes_fp8 || blk.out.codes_fp8 || blk.fc1.codes_fp8 || blk.fc2.codes_fp8;
}

// Materialize a block's 1-byte FP8 linears into the shared per-block scratch
// (FP16 bit patterns for the FP16Safe chain, BF16 for generic paths).
// If deferred :fold LoRA factors exist for this block, dequantize to FP32,
// fold the factors in FP32 and convert to FP16/BF16 here so the stored base
// weights stay untouched and are not double-quantized.
Block materialize_fp8_block(const Model& model, const Block& src, int block_index, bool to_half,
                            cudaStream_t stream) {
  if (!block_has_fp8(src)) return src;
  const Buffers& b = model.buffers;
  std::byte* base = b.fp8_dequant;
  const std::size_t cap = b.fp8_dequant_bytes;
  if (!base || cap == 0) throw std::logic_error("fp8 block dequant scratch is not allocated");
  Block dst = src;
  std::size_t off = 0;
  auto convert = [&](linear::Weight& d, const linear::Weight& s, int slot) {
    if (!s.codes_fp8) return;
    off = round_up(off, std::size_t(256));
    const std::size_t bytes = round_up(linear::weight_bytes(linear::Format::bf16, s.rows, s.cols), std::size_t(256));
    if (off + bytes > cap)
      throw std::logic_error("fp8 block dequant scratch overflow for " + std::to_string(s.rows) + "x" +
                             std::to_string(s.cols));
    const std::size_t idx = std::size_t(block_index) * 4 + std::size_t(slot);
    const lora::HostFactors* hf =
        (block_index >= 0 && idx < model.fp8_fold.size() && !model.fp8_fold[idx].storage.empty())
            ? &model.fp8_fold[idx]
            : nullptr;
    const std::size_t count = std::size_t(s.rows) * std::size_t(s.cols);
    if (hf != nullptr) {
      if (!b.fp8_fold_values || !b.fp8_fold_factors || !b.fp8_fold_ws)
        throw std::logic_error("fp8 fold scratch is not allocated");
      if (round_up(hf->storage.size(), std::size_t(256)) > b.fp8_fold_factors_bytes ||
          count * sizeof(float) > b.fp8_fold_values_bytes)
        throw std::logic_error("fp8 fold scratch is too small");
      auto* values = reinterpret_cast<float*>(b.fp8_fold_values);
      CUDA_CHECK(cudaMemcpyAsync(b.fp8_fold_factors, hf->storage.data(), hf->storage.size(),
                                 cudaMemcpyHostToDevice, stream));
      std::vector<lora::Factors> factors;
      factors.reserve(hf->items.size());
      const auto host_base = reinterpret_cast<std::uintptr_t>(hf->storage.data());
      const auto dev_base = reinterpret_cast<std::uintptr_t>(b.fp8_fold_factors);
      for (const lora::Factors& f : hf->items) factors.push_back(lora::rebase(f, host_base, dev_base));
      const bool fast_ok = lora::fold_fp8_fast(
          static_cast<const std::uint8_t*>(s.codes), s.scale, s.rows, s.cols, factors, b.fp8_fold_factors,
          b.fp8_fold_factors_bytes, hf->storage.data(), hf->storage.size(), values, b.fp8_fold_values_bytes,
          b.fp8_fold_ws, k_fp8_fold_ws_bytes, base + off, to_half, stream);
      if (!fast_ok) {
        linear::fp8_dequantize_weight(s, values, stream);
        lora::fold(values, s.rows, s.cols, factors, stream, b.fp8_fold_ws, k_fp8_fold_ws_bytes);
        if (to_half)
          linear::convert_f32_to_f16(values, reinterpret_cast<__half*>(base + off), count, stream);
        else
          linear::convert_f32_to_bf16(values, reinterpret_cast<__nv_bfloat16*>(base + off), count, stream);
      }
    } else {
      if (to_half)
        linear::fp8_dequantize_weight_half(s, reinterpret_cast<__half*>(base + off), stream);
      else
        linear::fp8_dequantize_weight_bf16(s, reinterpret_cast<__nv_bfloat16*>(base + off), stream);
    }
    d = s;
    d.codes = base + off;
    d.scale = nullptr;
    d.codes_f16 = to_half;
    d.codes_fp8 = false;
    off += bytes;
  };
  convert(dst.qkv, src.qkv, 0);
  convert(dst.out, src.out, 1);
  convert(dst.fc1, src.fc1, 2);
  convert(dst.fc2, src.fc2, 3);
  return dst;
}
}

void run_dit_blocks_eager(Model& model, const Request& request, const StepView& view, int eval_idx, int eval_count,
                          float sigma, const Modulation& mod, const plan::Settings& attention, bool allow_block_progress,
                          cudaStream_t stream, std::uint64_t skip_block_mask = 0, LiteCaPass* liteca = nullptr) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const layout::Layout& layout = *view.layout;
  const bool control = controlnet::is_on(request, sigma);
  DitClock setup_clk;
  if (skip_block_mask != 0 && control)
    throw std::logic_error("evaluate: SLG layer skipping cannot be combined with ControlNet");
  // Avoid aliasing race: controlnet::begin writes b.video_rows, which aliases b.stream_ring.
  if (control) controlnet::begin(model, request, layout, stream);
  std::optional<Ring> ring;
  const bool linear_2slot = b.ring_mode == RingMode::linear_2slot;
  if (linear_2slot && (model.fp8_blocks || block_has_fp8(w.blocks[0])))
    throw std::logic_error("fp8 resident blocks require RingMode::block streaming");
  const std::size_t pieces_per_block = linear_2slot ? 4 : 1;
  if (model.resident_blocks < block_count) {
    const std::size_t expected_pieces = std::size_t(block_count - model.resident_blocks) * pieces_per_block;
    if (b.stream_ring == nullptr || model.stream_pieces.copies.size() != expected_pieces)
      throw std::logic_error("evaluate: stream_ring or stream_pieces not prepared for streamed blocks");
    PinnedUploader* ring_up = model.heap.stream_uploader() ? model.heap.stream_uploader() : model.branch_heap.stream_uploader();
    // DEBUG (TELA_DIT_RING_SLOTS=<n>): default 2. More slots let the copy stream run
    // further ahead of compute, at the cost of one extra slot of VRAM.
    static const int ring_slots = [] {
      const char* v = std::getenv("TELA_DIT_RING_SLOTS");
      const int n = v ? std::atoi(v) : 0;
      return n > 0 ? n : 2;
    }();
    ring.emplace(model.stream_pieces, ring_slots, static_cast<std::byte*>(b.stream_ring), stream, ring_up);
    ring->prefetch();
  }
  dit_profile().setup_ms += setup_clk.lap();
  gpu::PaceWindow pace_window;
  DitProfile& prof = dit_profile();
  const bool f32res_env = [] {
    const char* v = std::getenv("TELA_DIT_F32RES");
    return v && v[0] == '1';
  }();
  const bool fp16safe_env = [] {
    // Default on: the validated V100 path is full FP16Safe (fp32 residual +
    // fp16 Tensor Core math). TELA_DIT_FP16SAFE=0 restores the legacy path.
    const char* v = std::getenv("TELA_DIT_FP16SAFE");
    return !(v && (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N'));
  }();
  bool f32res = f32res_env && b.h32 != nullptr && b.qkv_chunk == 0 && !control && model.ref_lora == nullptr &&
                model.controlnet == nullptr && model.hessian_capture == nullptr && b.head_groups == 1 &&
                !b.branch_streamed && !linear_2slot && model.plan.cache == nullptr && liteca == nullptr &&
                model.profile.precision.weights == linear::Format::bf16;
  bool fp16safe = fp16safe_env && b.h32 != nullptr && b.qkv_chunk == 0 && !control && model.ref_lora == nullptr &&
                  model.controlnet == nullptr && model.hessian_capture == nullptr && b.head_groups == 1 &&
                  !b.branch_streamed && !linear_2slot && model.plan.cache == nullptr &&
                  model.profile.precision.weights == linear::Format::bf16;
  if (f32res || fp16safe) {
    for (int i = 0; i < block_count && (f32res || fp16safe); ++i) {
      const Block& blk = w.blocks[i];
      for (int j = 0; j < 4; ++j)
        if (!blk.branch[j].empty()) {
          f32res = false;
          fp16safe = false;
          break;
        }
      if (fp16safe && (blk.qkv.bias != nullptr || blk.out.bias != nullptr || blk.fc1.bias != nullptr ||
                       blk.fc2.bias != nullptr))
        fp16safe = false;
    }
  }
  if (f32res_env || fp16safe_env) {
    static bool printed = false;
    if (!printed) {
      printed = true;
      std::printf("[dit-f32res] active=%d rows=%d hidden=%d\n", int(f32res), layout.rows, hidden);
      std::printf("[dit-fp16safe] active=%d rows=%d hidden=%d\n", int(fp16safe), layout.rows, hidden);
      std::fflush(stdout);
    }
  }
  const bool fp16safe_on = fp16safe;
  const bool f32res_on = !fp16safe_on && f32res;
  if (fp16safe_on || f32res_on) norm::bf16_to_f32(b.h, b.h32, std::size_t(layout.rows) * hidden, stream);
  DitClock loop_clk;
  for (int block = 0; block < block_count; ++block) {
    DitClock iter_clk;
    const bool skip_blk = block < 64 && ((skip_block_mask >> block) & 1ULL) != 0;
    const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
    if (skip_blk) {
      if (block >= model.resident_blocks) {
        if (linear_2slot) {
          const int p_base = (block - model.resident_blocks) * 4;
          for (int k = 0; k < 4; ++k) (void)ring->lease(p_base + k);
        } else {
          (void)ring->lease(block - model.resident_blocks);
        }
      }
    } else if (block < model.resident_blocks) {
      Block mat;
      const Block* blk = &w.blocks[block];
      if (model.fp8_blocks) {
        mat = materialize_fp8_block(model, *blk, block, fp16safe_on, stream);
        blk = &mat;
      }
      if (fp16safe_on)
        run_block_fp16safe(model, *blk, at, mod, attention, b.h, b.h32, stream, liteca);
      else if (f32res_on)
        run_block_f32res(model, *blk, at, mod, attention, b.h, b.h32, stream);
      else
        run_block_impl(model, *blk, at, mod, attention, b.h, stream, &layout, nullptr, 0, liteca);
    } else if (linear_2slot) {
      const int p_base = (block - model.resident_blocks) * 4;
      run_block_impl(model, w.blocks[block], at, mod, attention, b.h, stream, &layout, &*ring, p_base, liteca);
    } else {
      DitClock clk;
      {
        auto guard = ring->lease(block - model.resident_blocks);
        Block local =
            rebase_block(w.blocks[block], model.heap.base_address() + w.block_offset[block], std::uintptr_t(guard.ptr));
        if (b.branch_streamed && w.branch_block_bytes[block] > 0) {
          model.branch_rebase_buf.clear();
          const std::uintptr_t br_old = model.branch_heap.base_address() + w.branch_block_offset[block];
          const std::uintptr_t br_new = std::uintptr_t(guard.ptr) + round_up(w.block_bytes[block], std::size_t(256));
          for (int j = 0; j < 4; ++j)
            local.branch[j] = rebase_branch_span(w.blocks[block].branch[j], br_old, br_new, model.branch_rebase_buf);
        }
        prof.lease_ms += clk.lap();
        Block mat;
        const Block* blk = &local;
        if (model.fp8_blocks) {
          mat = materialize_fp8_block(model, local, block, fp16safe_on, stream);
          blk = &mat;
        }
        if (fp16safe_on)
          run_block_fp16safe(model, *blk, at, mod, attention, b.h, b.h32, stream, liteca);
        else if (f32res_on)
          run_block_f32res(model, *blk, at, mod, attention, b.h, b.h32, stream);
        else
          run_block_impl(model, *blk, at, mod, attention, b.h, stream, &layout, nullptr, 0, liteca);
        prof.call_ms += clk.lap();
      }
      prof.release_ms += clk.lap();
    }
    if (control) controlnet::inject(model, request, block, at, mod, layout, stream);
    DitClock pace_clk;
    gpu::pace(stream);
    if (allow_block_progress && model.progress && model.progress->on_block &&
        (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, eval_idx, eval_count, block + 1, block_count, stream);
    }
    prof.pace_ms += pace_clk.lap();
    prof.iter_ms += iter_clk.lap();
  }
  if (fp16safe_on || f32res_on) norm::f32_to_bf16(b.h32, b.h, std::size_t(layout.rows) * hidden, stream);
  prof.loop_ms += loop_clk.lap();
}

void run_dit_blocks(Model& model, const Request& request, const StepView& view, int eval_idx, int eval_count,
                    float sigma, const Modulation& mod, const plan::Settings& attention, cudaStream_t stream,
                    std::uint64_t skip_block_mask = 0, LiteCaPass* liteca = nullptr) {
  struct EagerCtx {
    Model* model;
    const Request* request;
    const StepView* view;
    int eval_idx;
    int eval_count;
    float sigma;
    const Modulation* mod;
    const plan::Settings* attention;
    cudaStream_t stream;
    std::uint64_t skip_block_mask;
    LiteCaPass* liteca;
  };
  EagerCtx ctx{&model, &request, &view, eval_idx, eval_count, sigma, &mod, &attention, stream, skip_block_mask, liteca};
  dispatch_dit_blocks(
      model, request, eval_idx, eval_count, sigma, attention, stream,
      [](void* raw, bool allow_block_progress) {
        auto* c = static_cast<EagerCtx*>(raw);
        run_dit_blocks_eager(*c->model, *c->request, *c->view, c->eval_idx, c->eval_count, c->sigma, *c->mod, *c->attention,
                             allow_block_progress, c->stream, c->skip_block_mask, c->liteca);
      },
      &ctx, skip_block_mask, liteca);
}

void capture_head_outputs(const Weights& w, const Buffers& b, const Request& request, int eval_idx,
                          const StepView& view, const Modulation& mod, const float* x_in, float* denoised,
                          const DwdCapture* capture, cudaStream_t stream) {
  const layout::Layout& layout = *view.layout;
  const float sigma = view.sigmas.video;
  const auto video = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::video; });
  const float* curve = b.curve + std::size_t(eval_idx) * b.timesteps * curve_dim;
  if (capture != nullptr) {
    const int v_rows = video->end - video->begin;
    const __nv_bfloat16* vh = b.h + std::size_t(layout.engine_row[video->begin]) * hidden;
    if (capture->video_h)
      CUDA_CHECK(cudaMemcpyAsync(capture->video_h, vh, std::size_t(v_rows) * hidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    if (capture->t_emb)
      CUDA_CHECK(cudaMemcpyAsync(capture->t_emb, curve + std::size_t(mod.video_t) * curve_dim,
                                 std::size_t(curve_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  const bool f32_head = (w.head.kind == HeadKind::plain && w.head.pdd_steps <= 1 && w.head_norm_f32 != nullptr &&
                         w.head_adaln_f32 != nullptr && w.head_video_w_f32 != nullptr &&
                         w.head.video_w == w.head.base_video_w &&
                         (!w.has_audio || w.head.audio_w == w.head.base_audio_w) &&
                         w.io.head_adaln == w.base_io.head_adaln &&
                         w.io.head_adaln_bias == w.base_io.head_adaln_bias);
  if (f32_head)
    norm::project_adaln_f32(curve, int(mod.timesteps.size()), w.head_adaln_f32, w.io.head_adaln_bias, 2 * hidden,
                            b.head_adaln, stream);
  else
    norm::project_adaln(curve, int(mod.timesteps.size()), w.io.head_adaln, w.io.head_adaln_bias, 2 * hidden,
                        b.head_adaln, stream);
  if (b.video_locked) {
    CUDA_CHECK(cudaMemcpyAsync(denoised, x_in, b.latents.video_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  } else {
    const int v_rows = video->end - video->begin;
    const bool per_row_head = (b.video_head_t != nullptr && b.video_head_stride == v_rows);
    const float* shift = per_row_head ? b.head_adaln : (b.head_adaln + std::size_t(mod.video_t) * 2 * hidden);
    const std::int32_t* head_row_t = per_row_head ? (b.video_head_t + std::size_t(eval_idx) * b.video_head_stride) : nullptr;
    const StepInterval v_iv{sigma, view.sigmas.next_video, request.shift_video, request.shift_video};
    const HeadView vh = select_head(w.head, false, v_iv, b.head_scratch, stream);
    if (f32_head)
      embed::run_head_f32(b.h + std::size_t(layout.engine_row[video->begin]) * hidden, v_rows, w.head_norm_f32, eps,
                          shift, shift + hidden, w.head_video_w_f32, vh.bias, video_in, b.head_rows, stream, head_row_t);
    else
      embed::run_head(b.h + std::size_t(layout.engine_row[video->begin]) * hidden, v_rows, w.head_norm,
                      eps, shift, shift + hidden, vh.weight, vh.bias, video_in, b.head_rows, stream, head_row_t);
    const float* vel_mask = (!request.diff_diffusion && b.latents.mask != nullptr && !request.mask_video.empty())
                                ? b.latents.mask
                                : nullptr;
    embed::denoise(b.head_rows, request.video_t, view.video_h, view.video_w, x_in, sigma, denoised, stream, vel_mask);
  }
  if (request.audio_t <= 0) return;

  const float* x_audio = x_in + b.latents.video_floats;
  const bool audio_forced = !request.mask_audio.empty() &&
                            std::all_of(request.mask_audio.begin(), request.mask_audio.end(), [](float m) { return m == 0.f; });
  if (audio_forced) {
    CUDA_CHECK(cudaMemcpyAsync(denoised + b.latents.video_floats, x_audio,
                               (b.latents.floats - b.latents.video_floats) * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    return;
  }
  const auto audio = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::audio; });
  const int a_rows = audio->end - audio->begin;
  const bool per_row_ahead = (b.audio_head_t != nullptr && b.audio_head_stride == a_rows);
  const float* ashift = per_row_ahead ? b.head_adaln : (b.head_adaln + std::size_t(mod.audio_t) * 2 * hidden);
  const std::int32_t* ahead_row_t = per_row_ahead ? (b.audio_head_t + std::size_t(eval_idx) * b.audio_head_stride) : nullptr;
  const float audio_shift_to = request.audio_scale == 1.f ? request.shift_video : request.shift_audio;
  const StepInterval a_iv{view.sigmas.audio, view.sigmas.next_audio, request.shift_video, audio_shift_to};
  const HeadView ah = select_head(w.head, true, a_iv, b.head_scratch, stream);
  if (f32_head && w.head_audio_w_f32 != nullptr && ahead_row_t == nullptr)
    embed::run_head_f32(b.h + std::size_t(layout.engine_row[audio->begin]) * hidden, a_rows, w.head_norm_f32, eps,
                        ashift, ashift + hidden, w.head_audio_w_f32, ah.bias, audio_in, b.head_rows, stream);
  else
    embed::run_head(b.h + std::size_t(layout.engine_row[audio->begin]) * hidden, a_rows, w.head_norm, eps, ashift,
                    ashift + hidden, ah.weight, ah.bias, audio_in, b.head_rows, stream, ahead_row_t);
  const float sigma_v = std::max(view.sigmas.audio, 1e-6f);
  const float sigma_a =
      request.audio_scale == 1.f ? sigma_v : shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  const float* a_vel_mask = (b.latents.mask != nullptr && !request.mask_audio.empty())
                                ? (b.latents.mask + b.latents.video_floats)
                                : nullptr;
  embed::denoise_audio(b.head_rows, request.audio_t, x_audio, view.sigmas.audio, sigma_a, request.audio_scale,
                       denoised + b.latents.video_floats, stream, a_vel_mask);
}

}

std::size_t fp8_block_dequant_bytes(const Weights& w) noexcept {
  std::size_t best = 0;
  for (const Block& blk : w.blocks) {
    std::size_t off = 0;
    for (const linear::Weight* lw : {&blk.qkv, &blk.out, &blk.fc1, &blk.fc2}) {
      if (lw->rows <= 0 || lw->cols <= 0) continue;
      off = round_up(off, std::size_t(256));
      off += round_up(linear::weight_bytes(linear::Format::bf16, lw->rows, lw->cols), std::size_t(256));
    }
    best = std::max(best, off);
  }
  return best;
}

std::size_t fp8_fold_values_bytes(const Weights& w) noexcept {
  std::size_t best = 0;
  for (const Block& blk : w.blocks) {
    for (const linear::Weight* lw : {&blk.qkv, &blk.out, &blk.fc1, &blk.fc2}) {
      if (lw->rows > 0 && lw->cols > 0)
        best = std::max(best, round_up(std::size_t(lw->rows) * std::size_t(lw->cols) * sizeof(float),
                                       std::size_t(256)));
    }
  }
  return best;
}

std::size_t fp8_fold_factors_bytes(const Model& model) noexcept {
  std::size_t best = 0;
  for (const lora::HostFactors& hf : model.fp8_fold) best = std::max(best, round_up(hf.storage.size(), std::size_t(256)));
  return best;
}

namespace detail {

DitScratchBytes measure_dit_scratch(const Model& model, int rows, int text, int ref_rows,
                                    const plan::Settings& attention, int max_sparse_rows,
                                    const H3Mode& mode) {
  const gpu::Precision& precision = model.profile.precision;
  const linear::Format format = precision.weights;
  const linear::Path lin_path = precision.linear;
  const bool fused_quant = linear::is_quantized(format);
  const bool fuse_gate = should_fuse_gate(model.profile) && attention.step_cache != plan::StepCache::liteca;

  DitScratchBytes out;
  out.needs_full_y = !fuse_gate;
  out.qkv_chunk = fused_quant ? mode.qkv_chunk : 0;
  out.head_groups = (out.qkv_chunk > 0 && fused_quant) ? std::max(1, mode.head_groups) : 1;
  out.swiglu_chunk = fused_quant ? std::min(rows, model.profile.facts.l2 >= (32ull << 20) ? 6144 : 8192)
                                 : std::min(mlp_rows, rows);
  if (out.qkv_chunk > 0) out.swiglu_chunk = std::min(out.swiglu_chunk, out.qkv_chunk);
  out.swiglu_quant = attention.swiglu_quant;

  const int g_heads = heads / out.head_groups;
  const bool unaliased = out.head_groups > 1;
  if (out.qkv_chunk > 0) {
    out.attn_ws = attn::chunked::dense_workspace_bytes(precision.dense, rows, g_heads, unaliased);
    if (attention.variant == plan::Variant::spark)
      out.attn_ws =
          std::max(out.attn_ws, attn::chunked::spark_workspace_bytes(rows, max_sparse_rows, g_heads, unaliased));
  } else {
    out.attn_ws = attn::workspace_bytes(precision.dense, rows, heads);
    if (attention.variant == plan::Variant::spark)
      out.attn_ws = std::max(out.attn_ws, attn::workspace_bytes(precision.sparse, rows, heads));
    // Sol routes inside attend() on its own sm_70 kernels, so it needs the
    // prep/route/CSR scratch rather than the Spark reblock workspace.
    if (precision.dense == attn::Path::sol || precision.sparse == attn::Path::sol)
      out.attn_ws = std::max(out.attn_ws, attn::sol_workspace_bytes(rows, heads));
  }
  out.attn_ws = round_up(out.attn_ws, std::size_t(256));

  static constexpr __nv_bfloat16 k_dummy_bf16{};
  static constexpr float k_dummy_f32 = 0.f;
  static constexpr norm::Range k_dummy_range{0, 1, 0};
  const auto dummy_tap = +[](void*, int, const __nv_bfloat16*, int, int, cudaStream_t) {};
  const auto dummy_post = +[](void*, int, nn::Tensor<__nv_bfloat16>, const nn::Gate*,
                              nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t) {};

  const nn::AdaNorm ada{.weight = &k_dummy_bf16, .eps = eps, .shift = &k_dummy_f32, .scale = &k_dummy_f32,
                        .stride = 6 * hidden, .ranges = &k_dummy_range, .count = 1};
  const nn::Tensor<__nv_bfloat16> h_text{nullptr, text, hidden}, attn_text{nullptr, text, k_inner};
  const nn::Tensor<__nv_bfloat16> h_full{nullptr, rows, hidden}, attn_full{nullptr, rows, k_inner};
  const nn::Gate gate = nn::Gate::ranged(h_full, &k_dummy_f32, 6 * hidden, &k_dummy_range, 1);
  const Weights& w = model.weights;

  nn::Ctx ref_ac = nn::Ctx::measure(), ref_oc = nn::Ctx::measure(), ref_mc = nn::Ctx::measure();
  auto scoped = [](nn::Ctx& c, auto&& fn) { auto s = c.scope(); fn(); };

  if (text > 0) {
    const std::size_t ref_attn_ws = round_up(attn::workspace_bytes(precision.dense, text, heads), std::size_t(256));
    scoped(ref_ac, [&] {
      make_linear(sized_weight(w.condition, hidden, text_dim), linear::Format::bf16, lin_path, w.condition_branch)
          .forward(ref_ac, {nullptr, text, text_dim}, h_text);
    });
    for (const RefinerBlock& rb : w.refiner) {
      const linear::Weight fc1 = sized_weight(rb.fc1, 2 * ffn, hidden), fc2 = sized_weight(rb.fc2, hidden, ffn);
      scoped(ref_ac, [&] {
        auto qkv = ref_ac.alloc<__nv_bfloat16>(text, 3 * k_inner);
        make_linear(sized_weight(rb.qkv, 3 * k_inner, hidden), linear::Format::bf16, lin_path, rb.branch[0])
            .forward(ref_ac, ada, h_text, qkv);
        ref_ac.alloc_ws(ref_attn_ws);
      });
      scoped(ref_oc, [&] {
        make_linear(sized_weight(rb.out, hidden, k_inner), linear::Format::bf16, lin_path, rb.branch[1])
            .forward(ref_oc, attn_text, h_text);
      });
      scoped(ref_mc, [&] { make_mlp(fc1, fc2, linear::Format::bf16, lin_path, rb.branch[2], rb.branch[3], 0, out.swiglu_quant).forward(ref_mc, ada, h_text, h_text); });
      if (model.refiner_pinned != nullptr) {
        scoped(ref_mc, [&] {
          const int n = std::min(mlp_rows, text);
          auto fc1_buf = ref_mc.alloc<__nv_bfloat16>(n, 2 * ffn);
          make_linear(fc1, linear::Format::bf16, lin_path, rb.branch[2]).forward_slice(ref_mc, ada, h_text, 0, n, fc1_buf);
          const nn::Linear fc2_lin = make_linear(fc2, linear::Format::bf16, lin_path, rb.branch[3]);
          fc2_lin.forward_coded(ref_mc, fc2_lin.quantize(ref_mc, fc1_buf, linear::Input::swiglu), {nullptr, n, hidden});
        });
      }
    }
  }

  const nn::Tap dit_tap = model.hessian_capture ? nn::Tap{dummy_tap, nullptr, 0} : nn::Tap{};
  nn::Ctx ac = nn::Ctx::measure(dit_tap), oc = nn::Ctx::measure(dit_tap), mc = nn::Ctx::measure(dit_tap);
  for (int i = 0; rows > 0 && i < block_count; ++i) {
    const Block& blk = w.blocks[i];
    const linear::Format blk_fmt = blk.qkv.codes ? blk.format : format;
    const linear::Path blk_path = path_for(blk_fmt, lin_path);
    scoped(ac, [&] {
      const nn::Linear qkv_lin = make_linear(sized_weight(blk.qkv, 3 * k_inner, hidden), blk_fmt, blk_path, blk.branch[0], k_f16_bit_qkv);
      if (out.qkv_chunk > 0) {
        ac.alloc_ws(out.attn_ws);
        const int len = std::min(out.qkv_chunk, rows);
        if (out.head_groups == 1) {
          qkv_lin.forward_slice(ac, ada, h_full, 0, len, ac.alloc<__nv_bfloat16>(len, 3 * k_inner));
        } else {
          const int g_dim = g_heads * head_dim;
          const nn::CodedTensor xq = qkv_lin.quantize_norm(ac, ada, h_full, 0, len);
          QkvGroup::measure(ac, qkv_lin, xq, g_dim);
        }
      } else {
        qkv_lin.forward(ac, ada, h_full, ac.alloc<__nv_bfloat16>(rows, 3 * k_inner));
        ac.alloc_ws(out.attn_ws);
      }
    });
    scoped(oc, [&] {
      nn::Linear out_lin = make_linear(sized_weight(blk.out, hidden, k_inner), blk_fmt, blk_path, blk.branch[1], k_f16_bit_out);
      out_lin.chunk_rows = out.qkv_chunk;
      if (fuse_gate) out_lin.add_to(oc, attn_full, gate);
      else out_lin.forward(oc, attn_full, h_full);
    });
    const nn::Mlp mlp = make_mlp(sized_weight(blk.fc1, 2 * ffn, hidden), sized_weight(blk.fc2, hidden, ffn), blk_fmt,
                                 blk_path, blk.branch[2], blk.branch[3], out.swiglu_chunk, out.swiglu_quant);
    auto measure_mlp = [&](const nn::MlpHooks& hooks) {
      scoped(mc, [&] {
        if (fuse_gate) mlp.add_to(mc, ada, gate, hooks);
        else mlp.forward(mc, ada, h_full, h_full, hooks);
      });
    };
    measure_mlp(nn::MlpHooks{.tap_fc1_slot = 2});
    if (model.ref_lora != nullptr && ref_rows > 0) {
      const bool has_fc1 = model.ref_lora->has_fc1(i);
      const bool has_fc2 = model.ref_lora->has_fc2(i);
      if (has_fc1 || has_fc2) {
        measure_mlp(nn::MlpHooks{.tap_fc1_slot = 2,
                                 .post_fc1_pre_act = has_fc1 ? dummy_post : nullptr,
                                 .post_fc2 = has_fc2 ? dummy_post : nullptr,
                                 .post_begin = 0,
                                 .post_end = rows});
      }
    }
  }

  const std::size_t ref_ctx = std::max({ref_ac.total_bytes(), ref_oc.total_bytes(), ref_mc.total_bytes(), std::size_t(256)});
  if (text > 0) {
    Bump rm = Bump::measure();
    rm.alloc<__nv_bfloat16>(std::size_t(text) * hidden, 256);
    rm.alloc<__nv_bfloat16>(std::size_t(text) * k_inner, 256);
    rm.alloc<__nv_bfloat16>(std::size_t(text) * hidden, 256);
    rm.alloc<std::byte>(ref_ctx, 256);
    out.refiner_work = round_up(rm.bytes(), std::size_t(256));
  }
  out.attn_scratch = std::max(model.refiner_pinned ? std::size_t(0) : ref_ac.total_bytes(), ac.total_bytes());
  out.out_scratch = std::max(model.refiner_pinned ? std::size_t(0) : ref_oc.total_bytes(), oc.total_bytes());
  out.mlp_scratch = std::max(model.refiner_pinned ? std::size_t(0) : ref_mc.total_bytes(), mc.total_bytes());
  static const bool fp16safe_scratch = [] {
    const char* v = std::getenv("TELA_DIT_FP16SAFE");
    return !(v && (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N'));
  }();
  if (fp16safe_scratch) {
    const std::size_t qkv_b = round_up(std::size_t(std::max(rows, 1)) * 3 * k_inner * sizeof(__half), 256);
    const std::size_t n1_b = round_up(std::size_t(std::max(rows, 1)) * hidden * sizeof(__half), 256);
    out.attn_scratch = std::max(out.attn_scratch, n1_b + qkv_b + out.attn_ws + 1024);
    const int mchunk = std::min(std::max(out.swiglu_chunk, 1), std::max(rows, 1));
    const std::size_t gu_b = round_up(std::size_t(mchunk) * 2 * ffn * sizeof(__half), 256);
    const std::size_t n2_b = round_up(std::size_t(mchunk) * hidden * sizeof(__half), 256);
    out.mlp_scratch = std::max(out.mlp_scratch, n2_b + gu_b + 1024);
    out.out_scratch = std::max(out.out_scratch, std::size_t(256));
  }
  return out;
}

}

H3Linears linears_for(bool has_audio, int pdd_steps, int pdd_audio_steps) {
  H3Linears h{};
  h.all.reserve(264);
  h.block_gemms_begin = 0;
  for (int block = 0; block < block_count; ++block)
    add_block_linears(h.all, "diffusion_model.blocks." + std::to_string(block) + ".");
  h.block_gemms_count = h.all.size() - h.block_gemms_begin;

  h.block_adalns_begin = h.all.size();
  for (int block = 0; block < block_count; ++block) {
    h.all.push_back({"diffusion_model.blocks." + std::to_string(block) + ".adaln_proj.linear",
                     6 * modalities * hidden, curve_dim, 0, lora::BranchKind::shadow_fold, true, k_time_out_dim});
  }
  h.block_adalns_count = h.all.size() - h.block_adalns_begin;

  h.refiner_gemms_begin = h.all.size();
  for (int block = 0; block < refiner_block_count; ++block)
    add_block_linears(h.all, "diffusion_model.token_refiner.blocks." + std::to_string(block) + ".");
  h.refiner_gemms_count = h.all.size() - h.refiner_gemms_begin;

  h.condition_idx = h.all.size();
  h.all.push_back({"diffusion_model.condition_proj", hidden, text_dim, 0, lora::BranchKind::kernel, true});

  h.head_io_begin = h.all.size();
  h.all.push_back({"diffusion_model.video_patch_proj", hidden, video_in, 0, lora::BranchKind::shadow_fold, true});
  if (has_audio)
    h.all.push_back({"diffusion_model.audio_patch_proj", hidden, audio_in, 0, lora::BranchKind::shadow_fold, true});
  h.all.push_back({"diffusion_model.final_layer.adaln_proj.linear", 2 * hidden, curve_dim, 0,
                   lora::BranchKind::shadow_fold, true, k_time_out_dim});
  const int v_steps = std::max(1, pdd_steps);
  h.all.push_back({"diffusion_model.final_layer.video_out", v_steps * video_in, hidden, video_in,
                   lora::BranchKind::shadow_fold, true});
  if (has_audio) {
    const int a_steps = std::max(1, pdd_audio_steps);
    h.all.push_back({"diffusion_model.final_layer.audio_out", a_steps * audio_in, hidden, audio_in,
                     lora::BranchKind::shadow_fold, true});
  }
  h.head_io_count = h.all.size() - h.head_io_begin;
  return h;
}

H3Linears linears_for(const Safetensors& ckpt) {
  bool has_audio = true;
  const PddConfig pdd = probe_checkpoint_pdd(ckpt, has_audio);
  return linears_for(has_audio, pdd.steps, has_audio ? pdd.audio_steps : 1);
}

H3Linears linears_for(const Weights& w) {
  return linears_for(w.has_audio, w.head.pdd_steps, w.has_audio ? w.head.pdd_audio_steps : 1);
}

std::vector<lora::Linear> linears() { return linears_for().all; }

std::vector<hessian::LayerSpec> default_dit_layers(int blocks) {
  static constexpr std::pair<const char*, int> k_kinds[4] = {
      {"attn.qkv_proj", hidden},
      {"attn.out_proj", k_inner},
      {"mlp.fc1", hidden},
      {"mlp.fc2", ffn},
  };
  std::vector<hessian::LayerSpec> out;
  out.reserve(std::size_t(blocks) * 4);
  for (int b = 0; b < blocks; ++b)
    for (const auto& [suf, dim] : k_kinds)
      out.push_back(hessian::LayerSpec{.name = "blocks." + std::to_string(b) + "." + suf, .block = b, .dim = dim});
  return out;
}

StepView step_view(const Request& request, const EvalPoint& eval) {
  return {&request.active_layout(eval.sigma), request.video_h, request.video_w,
          {eval.sigma, eval.sigma, eval.sigma_next, eval.sigma_next}};
}

Modulation assign_modulation(const Request& request, float sigma, float diff_threshold) {
  const StepView view{&request.active_layout(sigma), request.video_h, request.video_w, {sigma, sigma, sigma, sigma}};
  return assign_modulation(request, view, diff_threshold);
}

Modulation assign_modulation(const Request& request, const StepView& view, float diff_threshold) {
  const float sigma_v = std::max(view.sigmas.video, 1e-6f);
  const float sigma_audio = std::max(view.sigmas.audio, 1e-6f);
  const float t_v = 1.f - sigma_v;
  const float t_a = 1.f - shift_sigma(sigma_audio, request.shift_video, request.shift_audio);
  const std::vector<float> video_rows_t =
      video_row_timesteps(request.mask_video, request.video_t, view.video_h, view.video_w, t_v, sigma_v,
                          std::max(t_v, k_visual_pin), diff_threshold);
  const std::vector<float> audio_frames_t =
      frame_timesteps(request.mask_audio, request.audio_t, std::size_t(audio_in) * audio_streams, t_a, 1.f - t_a,
                      std::max(t_a, k_audio_pin));
  const float video = active_stream_timestep(video_rows_t, t_v);
  const float audio = active_stream_timestep(audio_frames_t, t_a);

  const auto timestep_of = [&](layout::Kind kind) {
    switch (kind) {
      case layout::Kind::text: return t_v;
      case layout::Kind::video: return video;
      case layout::Kind::audio: return audio;
      case layout::Kind::cond:
      case layout::Kind::ref_img: return std::max(t_v, request.visual_aug);
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio: return std::max(t_a, request.audio_aug);
    }
    throw std::runtime_error("modulation: unknown segment kind");
  };

  const layout::Layout& layout = *view.layout;
  Modulation mod;
  mod.timesteps = {t_v, t_a};
  for (const layout::Segment& segment : layout.segments) mod.timesteps.push_back(timestep_of(segment.kind));
  mod.timesteps.insert(mod.timesteps.end(), video_rows_t.begin(), video_rows_t.end());
  mod.timesteps.insert(mod.timesteps.end(), audio_frames_t.begin(), audio_frames_t.end());
  std::sort(mod.timesteps.begin(), mod.timesteps.end());
  mod.timesteps.erase(std::unique(mod.timesteps.begin(), mod.timesteps.end()), mod.timesteps.end());
  const auto row_of = [&](float timestep) {
    return int(std::lower_bound(mod.timesteps.begin(), mod.timesteps.end(), timestep) - mod.timesteps.begin());
  };
  mod.video_t = row_of(video);
  mod.audio_t = row_of(audio);

  auto emit_frame_runs = [&](int first, int total_rows, std::span<const float> per_frame, int tag) {
    const int frames = int(per_frame.size()), rows_per_frame = total_rows / frames;
    for (int f = 0, run = 0; f < frames; ++f) {
      if (f + 1 == frames || per_frame[f + 1] != per_frame[run]) {
        mod.ranges.push_back({first + run * rows_per_frame, first + (f + 1) * rows_per_frame,
                              row_of(per_frame[run]) * modalities + tag});
        run = f + 1;
      }
    }
  };
  auto emit_row_runs = [&](int first, std::span<const float> per_row, int tag) {
    const int n = int(per_row.size());
    for (int r = 0, run = 0; r < n; ++r) {
      if (r + 1 == n || per_row[r + 1] != per_row[run]) {
        mod.ranges.push_back({first + run, first + r + 1, row_of(per_row[run]) * modalities + tag});
        run = r + 1;
      }
    }
  };
  for (const layout::Segment& segment : layout.segments) {
    const int first = layout.engine_row[segment.begin], count = segment.end - segment.begin;
    if (segment.kind == layout::Kind::video && !video_rows_t.empty()) {
      emit_row_runs(first, video_rows_t, tag_of(segment.kind));
      const bool uniform = std::all_of(video_rows_t.begin(), video_rows_t.end(),
                                       [&](float v) { return v == video_rows_t.front(); });
      if (!uniform) {
        mod.video_head_t.resize(video_rows_t.size());
        for (std::size_t i = 0; i < video_rows_t.size(); ++i) mod.video_head_t[i] = row_of(video_rows_t[i]);
      }
      continue;
    }
    if (segment.kind == layout::Kind::audio && !audio_frames_t.empty()) {
      const bool uniform = std::all_of(audio_frames_t.begin(), audio_frames_t.end(),
                                       [&](float v) { return v == audio_frames_t.front(); });
      if (uniform) {
        mod.ranges.push_back({first, first + count, row_of(audio_frames_t.front()) * modalities + tag_of(segment.kind)});
        continue;
      }
      const int frames = int(audio_frames_t.size());
      const int streams = (frames > 0 && count % frames == 0) ? (count / frames) : 1;
      mod.audio_head_t.resize(std::size_t(streams) * frames);
      for (int s = 0; s < streams; ++s) {
        emit_frame_runs(first + s * frames, frames, audio_frames_t, tag_of(segment.kind));
        for (int f = 0; f < frames; ++f) mod.audio_head_t[std::size_t(s) * frames + f] = row_of(audio_frames_t[f]);
      }
      continue;
    }
    const int base = row_of(timestep_of(segment.kind)) * modalities;
    if (segment.kind != layout::Kind::text) {
      mod.ranges.push_back({first, first + count, base + tag_of(segment.kind)});
      continue;
    }
    for (int row = 0, run = 0; row < count; ++row)
      if (row + 1 == count || layout.tags[row + 1] != layout.tags[run]) {
        mod.ranges.push_back({first + run, first + row + 1, base + layout.tags[run]});
        run = row + 1;
      }
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  mod.row_mod.assign(std::size_t(layout.rows), 0);
  for (const norm::Range& rng : mod.ranges) {
    const int lo = std::max(0, rng.begin), hi = std::min(layout.rows, rng.end);
    for (int r = lo; r < hi; ++r) mod.row_mod[std::size_t(r)] = rng.mod;
  }
  mod.use_row_mod = mod.ranges.size() > k_row_mod_threshold;
  return mod;
}

linear::Weight rebase_linear(linear::Weight w, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  w.codes = shift_ptr(w.codes, d); w.scale = shift_ptr(w.scale, d); w.bias = shift_ptr(w.bias, d);
  w.w_scale = shift_ptr(w.w_scale, d); w.block_scale = shift_ptr(w.block_scale, d);
  w.lora_up = shift_ptr(w.lora_up, d); w.lora_down = shift_ptr(w.lora_down, d);
  w.smooth_scale = shift_ptr(w.smooth_scale, d);
  return w;
}

Block rebase_block_header(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  Block dst = src;
  dst.norm1 = shift_ptr(src.norm1, d); dst.norm2 = shift_ptr(src.norm2, d);
  dst.q_norm = shift_ptr(src.q_norm, d); dst.k_norm = shift_ptr(src.k_norm, d);
  if (src.base_adaln == nullptr || src.adaln == src.base_adaln) dst.adaln = shift_ptr(src.adaln, d);
  if (src.base_adaln_bias == nullptr || src.adaln_bias == src.base_adaln_bias) dst.adaln_bias = shift_ptr(src.adaln_bias, d);
  return dst;
}

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  Block dst = rebase_block_header(src, old_base, new_base);
  dst.qkv = rebase_linear(src.qkv, old_base, new_base);
  dst.out = rebase_linear(src.out, old_base, new_base);
  dst.fc1 = rebase_linear(src.fc1, old_base, new_base);
  dst.fc2 = rebase_linear(src.fc2, old_base, new_base);
  return dst;
}

namespace {

void run_block_impl(Model& model, const Block& block_in, const plan::Position& at, const Modulation& mod,
                    const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
                    const layout::Layout* h3_layout, Ring* linear_ring, int linear_p_base, LiteCaPass* liteca) {
  Buffers& b = model.buffers;
  const Weights& w = model.weights;
  const gpu::Precision& precision = model.profile.precision;
  DitClock clk;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h, stream);
  const int n = rows.active_rows;
  const int count = b.use_step_staging ? b.range_count : count_ranges(mod, n);
  const int num_timesteps = b.use_step_staging ? b.timesteps : int(mod.timesteps.size());
  const int ref_begin = h3_layout ? h3_layout->ref_video_begin : 0;
  const int ref_end = h3_layout ? std::min(h3_layout->ref_video_end, n) : 0;
  const bool ref_active = model.ref_lora != nullptr && ref_end > ref_begin && model.ref_lora->has_block(at.block);
  const RefBlock ref_blk =
      ref_active ? model.ref_lora->acquire(at.block, b.ref_branch_scratch, stream) : RefBlock{};
  const norm::Range* ranges = b.use_step_staging ? b.step_ranges : (b.ranges + std::size_t(at.step) * b.range_count);
  const std::int32_t* row_mod =
      b.row_mod ? (b.use_step_staging ? b.step_row_mod : (b.row_mod + std::size_t(at.step) * b.row_mod_stride))
                : nullptr;
  const float* curve = b.use_step_staging ? b.step_curve : (b.curve + std::size_t(at.step) * b.timesteps * curve_dim);

  Block block = block_in;
  auto bind_slot = [&](int j, linear::Weight& dst, const linear::Weight& src, const std::byte* base,
                       std::size_t lin_off) {
    const BlockSpan& sp = w.block_span[at.block];
    dst = rebase_linear(src, model.heap.base_address() + w.block_offset[at.block] + sp.linear_offset[j],
                        std::uintptr_t(base) + lin_off);
    if (b.branch_streamed && sp.branch_bytes[j] > 0) {
      const std::size_t br_off = round_up(lin_off + sp.linear_bytes[j], std::size_t(256));
      block.branch[j] = rebase_branch_span(
          block_in.branch[j], model.branch_heap.base_address() + w.branch_block_offset[at.block] + sp.branch_offset[j],
          std::uintptr_t(base) + br_off, model.branch_rebase_buf);
    }
  };
  Ring::Guard g0;
  if (linear_ring) {
    if (at.block >= block_count) throw std::logic_error("run_block: only DiT blocks stream through the linear ring");
    if (!b.block_hdr_stage) throw std::logic_error("run_block: block_hdr_stage not prepared for linear_2slot");
    const std::size_t header_bytes = w.block_span[at.block].header_bytes;
    g0 = linear_ring->lease(linear_p_base + 0);
    CUDA_CHECK(cudaMemcpyAsync(b.block_hdr_stage, g0.ptr, header_bytes, cudaMemcpyDeviceToDevice, stream));
    block = rebase_block_header(block_in, model.heap.base_address() + w.block_offset[at.block],
                                std::uintptr_t(b.block_hdr_stage));
    model.branch_rebase_buf.clear();
    bind_slot(0, block.qkv, block_in.qkv, g0.ptr, round_up(header_bytes, std::size_t(256)));
  }

  constexpr int stride = 6 * hidden;
  norm::project_adaln(curve, num_timesteps, block.adaln, block.adaln_bias, modalities * stride, b.adaln, stream);
  const float* table = b.adaln;
  const linear::Format blk_fmt = block.format;
  const linear::Path blk_path = path_for(blk_fmt, precision.linear);
  const bool fused_quant = linear::is_quantized(blk_fmt);

  const nn::Tensor<__nv_bfloat16> h_t{h, n, hidden}, attn_t{b.attn, n, k_inner}, y_t{b.y, n, hidden};
  const nn::AdaNorm norm1{.weight = block.norm1, .eps = eps, .shift = table, .scale = table + hidden,
                          .stride = stride, .ranges = ranges, .count = count, .row_mod = row_mod};
  nn::AdaNorm norm2{.weight = block.norm2, .eps = eps, .shift = table + 3 * hidden, .scale = table + 4 * hidden,
                    .stride = stride, .ranges = ranges, .count = count, .row_mod = row_mod};
  // Scaled-domain fp16 chain: when TELA_F16_SPILL=1, out_proj and fc2 outputs
  // live in a /16 domain (their GEMM inputs are scaled); the gate unscales them
  // back into the real-domain residual stream (k_f16_domain). Each gate tracks
  // its own chain so bisect masks (TELA_F16_LAYERS) can run one chain in fp16
  // and the other in bf16 without domain mismatch.
  static const int layer_mask_gate = [] {
    const char* m = std::getenv("TELA_F16_LAYERS");
    return m ? std::atoi(m) : 0xF;
  }();
  static const bool f16_chain = [] {
    const char* v = std::getenv("TELA_F16_SPILL");
    return v && v[0] == '1';
  }();
  // Main-DiT attention chain: qkv runs at /16 (its fp16 D + the Sol kernel's
  // fp16 q/k/v conversion need the headroom), so its output is in a /16 domain
  // and the gate/residual unscale x16. The MLP chain: fc2 runs at /16 (its
  // output reaches ~501k), unscaled x16 by its gate.
  static const bool fc2_f16 = [] {
    const char* v = std::getenv("TELA_F16_FC2");
    const bool spill = [] { const char* s = std::getenv("TELA_F16_SPILL"); return s && s[0] == '1'; }();
    if (!spill) return false;
    if (v) return std::atoi(v) >= 0;  // -1 disables fc2's fp16 path
    return true;
  }();
  static const bool qkv_f16 = [] {
    const char* m = std::getenv("TELA_F16_LAYERS");
    const bool spill = [] { const char* s = std::getenv("TELA_F16_SPILL"); return s && s[0] == '1'; }();
    if (!spill) return false;
    const int mask = m ? std::atoi(m) : 0xF;
    return (mask & (k_f16_bit_qkv | k_f16_bit_out)) == (k_f16_bit_qkv | k_f16_bit_out);
  }();
  const float attn_y_scale = qkv_f16 ? k_f16_domain : 1.f;
  const float mlp_y_scale = fc2_f16 ? (k_f16_domain * 8.f) : 1.f;
  (void)layer_mask_gate;
  const nn::Gate attn_gate = nn::Gate::ranged(h_t, table + 2 * hidden, stride, ranges, count, 0, row_mod);
  nn::Gate attn_gate_s = attn_gate;
  attn_gate_s.y_scale = attn_y_scale;
  nn::Gate mlp_gate = nn::Gate::ranged(h_t, table + 5 * hidden, stride, ranges, count, 0, row_mod);
  mlp_gate.y_scale = mlp_y_scale;

  struct LayoutTap {
    hessian::Capture* capture = nullptr;
    const layout::Layout* layout = nullptr;
    static void emit(void* ctx, int slot, const __nv_bfloat16* x, int rows, int row_begin, cudaStream_t s) {
      auto* self = static_cast<LayoutTap*>(ctx);
      hessian::record_layout(*self->capture, slot, x, rows, row_begin, *self->layout, s);
    }
    nn::Tap tap(int slot_base) noexcept { return (capture && layout) ? nn::Tap{&emit, this, slot_base} : nn::Tap{}; }
  };
  LayoutTap htap{model.hessian_capture, h3_layout};
  const nn::Tap block_tap = htap.tap(at.block * 4);
  RefPostCtx ref_post{model.ref_lora.get(), &ref_blk, &norm1, h, b.ref_branch_scratch};

  const nn::Linear qkv_lin = make_linear(block.qkv, blk_fmt, blk_path, block.branch[0], k_f16_bit_qkv);
  const nn::LinearHooks qkv_hooks{.tap_slot = 0, .post = ref_active ? &post_ref_qkv : nullptr,
                                  .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end,
                                  .post_needs_input = false};
  const double t_pre = clk.lap();
  {
    nn::Ctx ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream, block_tap, true);
    if (b.qkv_chunk > 0 && fused_quant)
      run_qkv_chunked_attn(model, block, at, attention, rows, norm1, h_t, qkv_lin, qkv_hooks, ac);
    else
      run_full_attn(model, block, at, attention, rows, norm1, h_t, qkv_lin, qkv_hooks, ac);
  }
  const double t_attn = clk.lap();
  g0.release();

  const bool fuse_gate = should_fuse_gate(model.profile) && (liteca == nullptr);
  const perf::OffReason gate_off = !fused_quant ? nn::k_off_bf16
                                                : liteca != nullptr ? k_off_liteca : nn::k_off_small_l2;
  perf::state().record_fusion("attn_gate", fuse_gate, gate_off);
  perf::state().record_fusion("mlp_gate", fuse_gate, gate_off);

  {
    Ring::Guard g1;
    if (linear_ring) {
      g1 = linear_ring->lease(linear_p_base + 1);
      model.branch_rebase_buf.clear();
      bind_slot(1, block.out, block_in.out, g1.ptr, 0);
    }
    nn::Linear out_lin = make_linear(block.out, blk_fmt, blk_path, block.branch[1], k_f16_bit_out);
    out_lin.chunk_rows = b.qkv_chunk;
    const nn::LinearHooks out_hooks{.tap_slot = 1, .post = ref_active ? &post_ref_out : nullptr,
                                    .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end};
    perf::Range nvtx_lin("linear");
    nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream, block_tap, true);
    if (fuse_gate) out_lin.add_to(oc, attn_t, attn_gate_s, out_hooks);
    else {
      out_lin.forward(oc, attn_t, y_t, out_hooks);
      if (liteca != nullptr && liteca->cache->is_module_active(2 * at.block))
        liteca->cache->record_module(2 * at.block, liteca->va_slice(b.y), stream);
    }
    g1.release();
  }
  const double t_out = clk.lap();

  if (!fuse_gate) norm2.residual = linear::Residual{.y = b.y, .gate = table + 2 * hidden, .y_scale = attn_y_scale};
  ref_post.norm = &norm2;

  {
    Ring::DualGuard g23;
    if (linear_ring) {
      g23 = linear_ring->lease_pair(linear_p_base + 2, linear_p_base + 3);
      model.branch_rebase_buf.clear();
      bind_slot(2, block.fc1, block_in.fc1, g23.first, 0);
      bind_slot(3, block.fc2, block_in.fc2, g23.second, 0);
    }
    const nn::Mlp mlp = make_mlp(block.fc1, block.fc2, blk_fmt, blk_path, block.branch[2],
                                 block.branch[3], b.swiglu_chunk, b.swiglu_quant);
    const nn::MlpHooks mlp_hooks{.tap_fc1_slot = 2,
                                 .post_fc1_pre_act = (ref_active && ref_blk.fc1.out_rows > 0) ? &post_ref_fc1 : nullptr,
                                 .post_fc2 = (ref_active && ref_blk.fc2.out_rows > 0) ? &post_ref_fc2 : nullptr,
                                 .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end};
    perf::Range nvtx_lin("linear");
    nn::Ctx mc = nn::Ctx::over(b.mlp_scratch, b.mlp_scratch_bytes, stream, block_tap, true);
    if (fuse_gate) {
      mlp.add_to(mc, norm2, mlp_gate, mlp_hooks);
    } else {
      mlp.forward(mc, norm2, h_t, y_t, mlp_hooks);
      if (liteca != nullptr && liteca->cache->is_module_active(2 * at.block + 1)) {
        liteca_gate_add_accum(*liteca, 2 * at.block + 1, mlp_gate, b.y, stream);
      } else {
        nn::add_gated(mc, mlp_gate, y_t);
      }
    }
    g23.release();
  }
  const double t_mlp = clk.lap();
  if (ref_active) model.ref_lora->release(at.block, stream);
  DitProfile& prof = dit_profile();
  prof.pre_ms += t_pre, prof.attn_ms += t_attn, prof.out_ms += t_out, prof.mlp_ms += t_mlp, ++prof.blocks;
}

// FP16Safe-lite block path: keeps the DiT residual stream in float32 and
// computes AdaNorm/gate-add in float32, while linears/attention/MLP still use
// the existing bf16-storage fp16-GEMM chain. Used only for plain bf16 blocks
// (no branches/refiner hooks/taps/controlnet/chunked qkv/reuse cache).
void run_block_f32res(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
                      const plan::Settings& attention, __nv_bfloat16* h_bf16, float* h32, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const gpu::Precision& precision = model.profile.precision;
  DitClock clk;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h_bf16, stream);
  const int n = rows.active_rows;
  const int count = b.use_step_staging ? b.range_count : count_ranges(mod, n);
  const int num_timesteps = b.use_step_staging ? b.timesteps : int(mod.timesteps.size());
  const norm::Range* ranges =
      b.use_step_staging ? b.step_ranges : (b.ranges + std::size_t(at.step) * b.range_count);
  const std::int32_t* row_mod =
      b.row_mod ? (b.use_step_staging ? b.step_row_mod : (b.row_mod + std::size_t(at.step) * b.row_mod_stride))
                : nullptr;
  const float* curve =
      b.use_step_staging ? b.step_curve : (b.curve + std::size_t(at.step) * b.timesteps * curve_dim);
  constexpr int stride = 6 * hidden;
  norm::project_adaln(curve, num_timesteps, block.adaln, block.adaln_bias, modalities * stride, b.adaln, stream);
  const float* table = b.adaln;

  static const bool fc2_f16 = [] {
    const char* v = std::getenv("TELA_F16_FC2");
    const bool spill = [] {
      const char* s = std::getenv("TELA_F16_SPILL");
      return s && s[0] == '1';
    }();
    if (!spill) return false;
    if (v) return std::atoi(v) >= 0;
    return true;
  }();
  static const bool qkv_f16 = [] {
    const char* m = std::getenv("TELA_F16_LAYERS");
    const bool spill = [] {
      const char* s = std::getenv("TELA_F16_SPILL");
      return s && s[0] == '1';
    }();
    if (!spill) return false;
    const int mask = m ? std::atoi(m) : 0xF;
    return (mask & (k_f16_bit_qkv | k_f16_bit_out)) == (k_f16_bit_qkv | k_f16_bit_out);
  }();
  const float attn_y_scale = qkv_f16 ? k_f16_domain : 1.f;
  const float mlp_y_scale = fc2_f16 ? (k_f16_domain * 8.f) : 1.f;

  const double t_pre = clk.lap();
  {
    nn::Ctx ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream);
    // b.y is free during attention; use it for the norm1 activations so the
    // existing attn_scratch sizing stays valid.
    norm::ada_norm_f32res(b.y, h32, block.norm1, eps, table, table + hidden, stride, ranges, count, row_mod, 0, n,
                          hidden, false, stream);
    nn::Linear qkv_lin = make_linear(block.qkv, precision.weights, precision.linear, block.branch[0], k_f16_bit_qkv);
    auto qkv_full = ac.alloc<__nv_bfloat16>(at.layout->rows, 3 * k_inner);
    qkv_lin.forward(ac, nn::Tensor<const __nv_bfloat16>{b.y, n, hidden}, qkv_full.slice(0, n));
    auto attn_ws = ac.alloc_ws(b.attn_ws_bytes);
    attn::Args args{.qkv = qkv_full.data,
                    .q_norm = block.q_norm,
                    .k_norm = block.k_norm,
                    .rope = b.rope,
                    .eps = eps,
                    .rows = at.layout->rows,
                    .heads = heads,
                    .device = gpu::device(model.profile.facts),
                    .path = precision.dense,
                    .workspace = attn_ws.data,
                    .workspace_bytes = attn_ws.bytes,
                    .out = b.attn};
    const attn::Plan plan =
        plan::make(attention, at, rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
    if (plan.keys != attn::Keys::all) args.path = precision.sparse;
    attn::attend(args, plan, stream);
    plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
  }
  const double t_attn = clk.lap();

  {
    nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream);
    nn::Linear out_lin = make_linear(block.out, precision.weights, precision.linear, block.branch[1], k_f16_bit_out);
    nn::Tensor<const __nv_bfloat16> attn_t{b.attn, n, k_inner};
    nn::Tensor<__nv_bfloat16> y_t{b.y, n, hidden};
    out_lin.forward(oc, attn_t, y_t);
    norm::gate_add_f32(h32, y_t.data, table + 2 * hidden, stride, ranges, count, row_mod, 0, n, hidden,
                       attn_y_scale, stream);
  }
  const double t_out = clk.lap();

  {
    nn::Ctx mc = nn::Ctx::over(b.mlp_scratch, b.mlp_scratch_bytes, stream);
    // b.attn is free after out_proj; hold the norm2 activations there.
    norm::ada_norm_f32res(b.attn, h32, block.norm2, eps, table + 3 * hidden, table + 4 * hidden, stride, ranges,
                          count, row_mod, 0, n, hidden, false, stream);
    const nn::Mlp mlp = make_mlp(block.fc1, block.fc2, precision.weights, precision.linear, block.branch[2],
                                 block.branch[3], b.swiglu_chunk, b.swiglu_quant);
    nn::Tensor<const __nv_bfloat16> x_norm2_t{b.attn, n, hidden};
    nn::Tensor<__nv_bfloat16> y_t{b.y, n, hidden};
    mlp.forward(mc, x_norm2_t, y_t, nn::MlpHooks{});
    norm::gate_add_f32(h32, y_t.data, table + 5 * hidden, stride, ranges, count, row_mod, 0, n, hidden,
                       mlp_y_scale, stream);
  }
  const double t_mlp = clk.lap();
  DitProfile& prof = dit_profile();
  prof.pre_ms += t_pre, prof.attn_ms += t_attn, prof.out_ms += t_out, prof.mlp_ms += t_mlp, ++prof.blocks;
}

// Full FP16Safe-lite block path: fp32 residual stream + fp32 AdaNorm/gates,
// fp16 intermediate tensors (norm outputs, qkv, attention out, fc1/gate_up,
// swiglu/act, out/fc2 outputs) with the same /16, /16, /8 power-of-two scale
// domains as ComfyUI FP16Safe. Uses the Sol attention fp16 in/out path.
void run_block_fp16safe(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
                        const plan::Settings& attention, __nv_bfloat16* h_bf16, float* h32, cudaStream_t stream,
                        LiteCaPass* liteca) {
  Buffers& b = model.buffers;
  const gpu::Precision& precision = model.profile.precision;
  DitClock clk;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h_bf16, stream);
  const int n = rows.active_rows;
  const int count = b.use_step_staging ? b.range_count : count_ranges(mod, n);
  const int num_timesteps = b.use_step_staging ? b.timesteps : int(mod.timesteps.size());
  const norm::Range* ranges =
      b.use_step_staging ? b.step_ranges : (b.ranges + std::size_t(at.step) * b.range_count);
  const std::int32_t* row_mod =
      b.row_mod ? (b.use_step_staging ? b.step_row_mod : (b.row_mod + std::size_t(at.step) * b.row_mod_stride))
                : nullptr;
  const float* curve =
      b.use_step_staging ? b.step_curve : (b.curve + std::size_t(at.step) * b.timesteps * curve_dim);
  constexpr int stride = 6 * hidden;
  norm::project_adaln(curve, num_timesteps, block.adaln, block.adaln_bias, modalities * stride, b.adaln, stream);
  const float* table = b.adaln;
  constexpr float attn_scale = k_f16_domain;            // qkv input /16, out_proj /16
  constexpr float mlp_scale = k_f16_domain * 8.f;       // swiglu /16 and fc2 /8 folded to /128
  auto f16_gemm = [&](const linear::Weight& w, const __half* x, __half* y, int m, int out_cols, int in_cols,
                      std::int64_t ldx = 0) {
    if (!linear::f16_gemm_f16io(w.codes, w.codes_f16, x, y, m, out_cols, in_cols, ldx, stream))
      throw std::runtime_error("fp16safe: fp16 GEMM setup failed");
  };
  static const bool dbg = [] {
    const char* v = std::getenv("TELA_FP16SAFE_DEBUG");
    return v && v[0] == '1';
  }();
  if (dbg && at.block == 0 && at.step == 0) {
    std::printf("[fp16safe-dbg] weights codes_f16 qkv=%d out=%d fc1=%d fc2=%d codes=%p/%p/%p/%p\n",
                int(block.qkv.codes_f16), int(block.out.codes_f16), int(block.fc1.codes_f16),
                int(block.fc2.codes_f16), block.qkv.codes, block.out.codes, block.fc1.codes, block.fc2.codes);
    std::fflush(stdout);
    static bool once32 = false;
    if (!once32) {
      once32 = true;
      const std::size_t cnt = std::size_t(n) * hidden;
      std::vector<float> hf(cnt);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(hf.data(), h32, cnt * sizeof(float), cudaMemcpyDeviceToHost));
      std::size_t hbad = 0, hbig = 0;
      std::size_t fbad = cnt, fbig = cnt;
      float hmx = 0.f;
      for (std::size_t i = 0; i < cnt; ++i) {
        const float v = hf[i];
        if (!std::isfinite(v)) { if (fbad == cnt) fbad = i; ++hbad; continue; }
        const float a = std::fabs(v);
        if (fbad == cnt && a > 1e6f) fbad = i;
        if (fbig == cnt && a > 16.f) fbig = i;
        if (a > 1e6f) ++hbig;
        hmx = std::max(hmx, a);
      }
      std::printf("[fp16safe-dbg] h32 full bad=%zu big1e6=%zu max=%.2f first_bad=%zu first_big16=%zu\n", hbad, hbig,
                  hmx, fbad, fbig);
      std::fflush(stdout);
    }
  }
  auto check16 = [&](const char* tag, const __half* p, std::size_t count) {
    if (!dbg || p == nullptr) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::size_t bad = 0;
    float mx = 0.f;
    const std::size_t chunk = std::min<std::size_t>(count, 2048);
    std::vector<__half> buf(chunk);
    for (int part = 0; part < 4; ++part) {
      const std::size_t off = (count > chunk) ? (count - chunk) * std::size_t(part) / 3 : 0;
      CUDA_CHECK(cudaMemcpy(buf.data(), p + off, chunk * sizeof(__half), cudaMemcpyDeviceToHost));
      for (std::size_t i = 0; i < chunk; ++i) {
        const float f = __half2float(buf[i]);
        if (!std::isfinite(f))
          ++bad;
        else
          mx = std::max(mx, std::fabs(f));
      }
      if (count <= chunk) break;
    }
    if (bad || mx > 12000.f || (at.block == 0 && at.step == 0 && (tag[0] == 'n' || std::strcmp(tag, "qkv") == 0)))
      std::printf("[fp16safe-dbg] step=%d block=%d %s bad=%zu max=%.1f\n", at.step, at.block, tag, bad, mx);
  };

  const double t_pre = clk.lap();
  {
    nn::Ctx ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream);
    auto norm1_t = ac.alloc<__half>(n, hidden);
    auto qkv16 = ac.alloc<__half>(at.layout->rows, 3 * k_inner);
    auto attn_ws = ac.alloc_ws(b.attn_ws_bytes);
    __half* norm1 = norm1_t.data;
    norm::ada_norm_f32res_f16(norm1, h32, block.norm1, eps, table, table + hidden, stride, ranges, count, row_mod, 0,
                              n, hidden, false, 1.f / attn_scale, stream);
    check16("norm1", norm1, std::size_t(n) * hidden);
    if (dbg && at.block == 0 && at.step == 0) {
      static bool once_n = false;
      if (!once_n) {
        once_n = true;
        const std::size_t cnt = std::size_t(n) * hidden;
        std::vector<__half> nb(cnt);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(nb.data(), norm1, cnt * sizeof(__half), cudaMemcpyDeviceToHost));
        std::size_t bad = 0, first_bad = cnt, first_big = cnt;
        float mx = 0.f;
        for (std::size_t i = 0; i < cnt; ++i) {
          const float f = __half2float(nb[i]);
          if (!std::isfinite(f)) { if (first_bad == cnt) first_bad = i; ++bad; continue; }
          const float a = std::fabs(f);
          if (first_big == cnt && a > 100.f) first_big = i;
          mx = std::max(mx, a);
        }
        std::vector<float> tb(std::size_t(modalities) * stride);
        CUDA_CHECK(cudaMemcpy(tb.data(), table, tb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float tmx = 0.f; std::size_t tbig = tb.size();
        for (std::size_t i = 0; i < tb.size(); ++i) {
          const float a = std::fabs(tb[i]);
          if (tbig == tb.size() && a > 1e4f) tbig = i;
          tmx = std::max(tmx, a);
        }
        std::printf("[fp16safe-dbg] norm1 full bad=%zu max=%.2f first_bad=%zu(row=%zu) first_big100=%zu(row=%zu) "
                    "table_max=%.1f table_big=%zu(count=%d stride=%d)\n",
                    bad, mx, first_bad, first_bad / hidden, first_big, first_big / hidden, tmx, tbig, count, stride);
        std::fflush(stdout);
      }
    }
    f16_gemm(block.qkv, norm1, qkv16.data, n, 3 * k_inner, hidden);
    check16("qkv", qkv16.data, std::size_t(n) * 3 * k_inner);
    if (dbg && at.block == 0 && at.step == 0) {
      static bool once_qkv = false;
      if (!once_qkv) {
        once_qkv = true;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int cols = 3 * k_inner;
        const int chunk_rows = 32;
        std::vector<__half> qb(std::size_t(chunk_rows) * cols);
        bool found = false;
        float gmax = 0.f;
        for (int r0 = 0; r0 < n && !found; r0 += chunk_rows) {
          const int nr = std::min(chunk_rows, n - r0);
          CUDA_CHECK(cudaMemcpy(qb.data(), qkv16.data + std::size_t(r0) * cols, std::size_t(nr) * cols * sizeof(__half),
                                cudaMemcpyDeviceToHost));
          for (int r = 0; r < nr && !found; ++r) {
            for (int c = 0; c < cols; ++c) {
              const float f = __half2float(qb[std::size_t(r) * cols + c]);
              if (!std::isfinite(f)) {
                std::vector<__half> nrow(hidden);
                CUDA_CHECK(cudaMemcpy(nrow.data(), norm1 + std::size_t(r0 + r) * hidden, hidden * sizeof(__half),
                                      cudaMemcpyDeviceToHost));
                float nmx = 0.f;
                for (int cc = 0; cc < hidden; ++cc) nmx = std::max(nmx, std::fabs(__half2float(nrow[cc])));
                std::printf("[fp16safe-dbg] qkv first bad row=%d col=%d val=%f global_max=%.1f norm1row_max=%.3f\n",
                            r0 + r, c, f, gmax, nmx);
                std::fflush(stdout);
                found = true;
                break;
              }
              gmax = std::max(gmax, std::fabs(f));
            }
          }
        }
        if (!found) std::printf("[fp16safe-dbg] qkv scan all finite max=%.1f\n", gmax);
        std::fflush(stdout);
      }
    }
    attn::Args args{};
    args.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv16.data);
    args.q_norm = block.q_norm;
    args.k_norm = block.k_norm;
    args.rope = b.rope;
    args.eps = eps;
    args.rows = at.layout->rows;
    args.heads = heads;
    args.device = gpu::device(model.profile.facts);
    args.path = precision.dense;
    args.workspace = attn_ws.data;
    args.workspace_bytes = attn_ws.bytes;
    args.out = reinterpret_cast<__nv_bfloat16*>(b.attn);
    const attn::Plan plan =
        plan::make(attention, at, rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
    if (plan.keys != attn::Keys::all) args.path = precision.sparse;
    // Only the Sol kernel consumes fp16 qkv/out directly. Other attention paths
    // (Spark / dense / mma_int8) read qkv as bf16 and write bf16 out, so bridge
    // the dtype in place around the call instead of feeding them fp16 bytes.
    const bool sol_attn = args.path == attn::Path::sol;
    if (sol_attn) {
      args.qkv_fp16 = true;
      args.out_fp16 = true;
      attn::attend(args, plan, stream);
      plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
    } else {
      norm::f16_to_bf16_inplace(qkv16.data, std::size_t(n) * 3 * k_inner, stream);
      args.qkv_fp16 = false;
      args.out_fp16 = false;
      attn::attend(args, plan, stream);
      plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
      norm::bf16_to_f16_inplace(b.attn, std::size_t(n) * k_inner, stream);
    }
    check16("attn", reinterpret_cast<const __half*>(b.attn), std::size_t(n) * k_inner);
  }
  const double t_attn = clk.lap();

  {
    nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream);
    (void)oc;
    const __half* attn16 = reinterpret_cast<const __half*>(b.attn);
    __half* out16 = reinterpret_cast<__half*>(b.y);
    f16_gemm(block.out, attn16, out16, n, hidden, k_inner);
    check16("out16", out16, std::size_t(n) * hidden);
    norm::gate_add_f32_f16(h32, out16, table + 2 * hidden, stride, ranges, count, row_mod, 0, n, hidden, attn_scale,
                           stream);
    if (liteca != nullptr)
      liteca_record_module_f16(*liteca, 2 * at.block, out16, attn_scale, 0, n, stream);
  }
  const double t_out = clk.lap();

  // MLP in chunks of b.swiglu_chunk rows; b.attn holds norm2 (fp16), b.y holds
  // the fc2 fp16 output, and the mc scratch holds the in-place swiglu gate_up.
  const int m_chunk = std::max(1, (b.swiglu_chunk > 0) ? std::min(b.swiglu_chunk, n) : n);
  for (int begin = 0; begin < n; begin += m_chunk) {
    const int nc = std::min(m_chunk, n - begin);
    nn::Ctx mc = nn::Ctx::over(b.mlp_scratch, b.mlp_scratch_bytes, stream);
    auto norm2_t = mc.alloc<__half>(nc, hidden);
    auto gate_up = mc.alloc<__half>(nc, 2 * ffn);
    __half* norm2 = norm2_t.data;
    norm::ada_norm_f32res_f16(norm2, h32, block.norm2, eps, table + 3 * hidden, table + 4 * hidden, stride, ranges,
                              count, row_mod, begin, nc, hidden, false, 1.f, stream);
    check16("norm2", norm2, std::size_t(nc) * hidden);
    f16_gemm(block.fc1, norm2, gate_up.data, nc, 2 * ffn, hidden);
    check16("fc1", gate_up.data, std::size_t(nc) * 2 * ffn);
    norm::swiglu_f16(gate_up.data, gate_up.data, nc, ffn, 2 * ffn, mlp_scale, stream);
    __half* out16 = reinterpret_cast<__half*>(b.y);
    f16_gemm(block.fc2, gate_up.data, out16, nc, hidden, ffn, std::int64_t(2) * ffn);
    check16("fc2", out16, std::size_t(nc) * hidden);
    norm::gate_add_f32_f16(h32 + std::size_t(begin) * hidden, out16, table + 5 * hidden, stride, ranges, count,
                           row_mod, begin, nc, hidden, mlp_scale, stream);
    if (liteca != nullptr)
      liteca_record_module_f16(*liteca, 2 * at.block + 1, out16, mlp_scale, begin, nc, stream);
  }
  const double t_mlp = clk.lap();
  DitProfile& prof = dit_profile();
  prof.pre_ms += t_pre, prof.attn_ms += t_attn, prof.out_ms += t_out, prof.mlp_ms += t_mlp, ++prof.blocks;
}

}

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
               const layout::Layout* h3_layout) {
  run_block_impl(model, block, at, mod, attention, h, stream, h3_layout, nullptr, 0);
}

void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream, const layout::Layout* h3_layout) {
  run_block(model, model.weights.blocks[at.block], at, mod, attention, h, stream, h3_layout);
}

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream,
                 bool apply_dial) {
  using bf16 = __nv_bfloat16;
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  constexpr linear::Format format = linear::Format::bf16;
  const linear::Path path = model.profile.precision.linear;

  const bool offloaded = model.refiner_pinned != nullptr;
  bf16 *d_norm1 = nullptr, *d_norm2 = nullptr, *d_q_norm = nullptr, *d_k_norm = nullptr;
  std::byte* d_lin = nullptr;
  std::size_t avail_lin = 0;
  bf16 *x_ptr = b.h, *attn_ptr = b.attn, *y_ptr = b.y;
  void *ac_ptr = b.attn_scratch, *oc_ptr = b.out_scratch, *mc_ptr = b.mlp_scratch;
  std::size_t ac_bytes = b.attn_scratch_bytes, oc_bytes = b.out_scratch_bytes, mc_bytes = b.mlp_scratch_bytes;

  if (offloaded) {
    const detail::RefinerStageLayout rl = detail::refiner_stage_layout(w);
    const std::size_t lin_b = round_up(rl.bytes_for(rows) - rl.norm_bytes, std::size_t(256));
    if (b.refiner_stage == nullptr || b.refiner_stage_bytes < rl.norm_bytes + lin_b)
      throw std::logic_error("run_refiner: arena refiner_stage not prepared for offloaded refiner");
    Bump rb = Bump::over(b.refiner_stage, b.refiner_stage_bytes);
    d_norm1 = rb.alloc<bf16>(hidden, 256);
    d_norm2 = rb.alloc<bf16>(hidden, 256);
    d_q_norm = rb.alloc<bf16>(head_dim, 256);
    d_k_norm = rb.alloc<bf16>(head_dim, 256);
    d_lin = rb.alloc<std::byte>(lin_b, 256);
    avail_lin = lin_b;
    x_ptr = rb.alloc<bf16>(std::size_t(rows) * hidden, 256);
    attn_ptr = rb.alloc<bf16>(std::size_t(rows) * k_inner, 256);
    y_ptr = rb.alloc<bf16>(std::size_t(rows) * hidden, 256);
    const std::size_t used_aligned = round_up(rb.bytes(), std::size_t(256));
    const std::size_t ctx_b = b.refiner_stage_bytes > used_aligned ? b.refiner_stage_bytes - used_aligned : 0;
    ac_ptr = oc_ptr = mc_ptr = rb.alloc<std::byte>(ctx_b, 256);
    ac_bytes = oc_bytes = mc_bytes = ctx_b;
  }

  const nn::Tensor<bf16> x{x_ptr, rows, hidden}, attn_t{attn_ptr, rows, k_inner}, y_t{y_ptr, rows, hidden};
  const nn::Gate g_one = nn::Gate::ranged(x, b.ones, 0, b.text_range, 1);
  // Scaled-domain fp16 chain (TELA_F16_SPILL=1) is only safe for the resident
  // refiner: the offloaded path stages every weight into the same d_lin buffer,
  // and the fp16 path's pointer-keyed WeightCache would return the first weight's
  // conversion for the next layer. Keep the offloaded (default) refiner in the
  // real-domain bf16 path; it only processes the few text rows, so the cost is
  // negligible. For the resident path the condition_proj output lives in a /16
  // domain (fp16 GEMM input/output prescale), so the gates keep the residual in
  // /16: out_proj is already /16 -> *1; fc2 is /128 (swiglu /16 x fc2 /8)
  // -> *8. The final refiner RMSNorm is scale-invariant, so the uniform /16
  // factor cancels.
  static const bool ref_f16_env = [] {
    const char* v = std::getenv("TELA_F16_SPILL");
    return v && v[0] == '1';
  }();
  const bool ref_f16 = ref_f16_env && !offloaded;
  nn::Gate g_one_attn = g_one;
  nn::Gate g_one_mlp = g_one;
  if (ref_f16) {
    g_one_attn.y_scale = 1.f;
    g_one_mlp.y_scale = 8.f;
  }
  nn::Ctx ac = nn::Ctx::over(ac_ptr, ac_bytes, stream);
  nn::Ctx oc = nn::Ctx::over(oc_ptr, oc_bytes, stream);
  nn::Ctx mc = nn::Ctx::over(mc_ptr, mc_bytes, stream);
  const attn::Plan plan{.keys = attn::Keys::all, .order = b.text_order, .inverse = b.text_order,
                        .rows = {rows, attn::Reuse::none}};
  const std::size_t attn_ws_bytes =
      round_up(attn::workspace_bytes(model.profile.precision.dense, rows, heads), std::size_t(256));

  auto stage_vec = [&](bf16* dst, const bf16* src, int count) -> const bf16* {
    if (!offloaded) return src;
    CUDA_CHECK(cudaMemcpyAsync(dst, src, std::size_t(count) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    return dst;
  };
  auto stage_w = [&](const linear::Weight& hw, std::byte* dst) {
    if (!offloaded) return hw;
    CUDA_CHECK(cudaMemcpyAsync(dst, hw.codes, linear::weight_bytes(format, hw.rows, hw.cols), cudaMemcpyHostToDevice, stream));
    linear::Weight dw = hw;
    dw.codes = dst;
    return dw;
  };
  {
    auto s = ac.scope();
    if (std::getenv("TELA_F16_DEBUG")) {
      gpu::sync_setup(stream);
      double smax = 0;
      std::size_t sc = std::size_t(rows) * text_dim;
      std::vector<bf16> probe((std::min<std::size_t>)(sc, 65536));
      CUDA_CHECK(cudaMemcpy(probe.data(), states, probe.size() * 2, cudaMemcpyDeviceToHost));
      std::size_t snan = 0, sinf = 0;
      for (std::size_t j = 0; j < probe.size(); ++j) {
        const float f = __bfloat162float(probe[j]);
        if (std::isnan(f)) ++snan;
        else if (std::isinf(f)) ++sinf;
        else smax = (std::max)(smax, std::abs(double(f)));
      }
      std::printf("[states-dbg] rows=%d max=%.2f nan=%zu inf=%zu\n", rows, smax, snan, sinf);
      std::fflush(stdout);
    }
    make_linear(stage_w(w.condition, d_lin), format, path, w.condition_branch, k_f16_bit_other, ref_f16)
        .forward(ac, {states, rows, text_dim}, x);
  }

  for (const RefinerBlock& block : w.refiner) {
    const nn::AdaNorm n1 = refiner_norm(stage_vec(d_norm1, block.norm1, hidden), b);
    const nn::AdaNorm n2 = refiner_norm(stage_vec(d_norm2, block.norm2, hidden), b);
    const bf16* q_norm = stage_vec(d_q_norm, block.q_norm, head_dim);
    const bf16* k_norm = stage_vec(d_k_norm, block.k_norm, head_dim);

    {
      auto s = ac.scope();
      auto qkv = ac.alloc<bf16>(rows, 3 * k_inner);
      make_linear(stage_w(block.qkv, d_lin), format, path, block.branch[0], k_f16_bit_qkv, ref_f16)
          .forward(ac, n1, x, qkv);
      auto ws = ac.alloc_ws(attn_ws_bytes);
      const attn::Args args{.qkv = qkv.data, .q_norm = q_norm, .k_norm = k_norm, .rope = b.text_rope, .eps = eps,
                            .rows = rows, .heads = heads, .device = gpu::device(model.profile.facts),
                            .path = model.profile.precision.dense, .workspace = ws.data, .workspace_bytes = ws.bytes,
                            .out = attn_ptr};
      attn::attend(args, plan, stream);
    }
    {
      auto s = oc.scope();
      make_linear(stage_w(block.out, d_lin), format, path, block.branch[1], k_f16_bit_out, ref_f16)
          .forward(oc, attn_t, y_t);
      nn::add_gated(oc, g_one_attn, y_t);
    }

    const std::size_t fc1_b = round_up(linear::weight_bytes(format, block.fc1.rows, block.fc1.cols), std::size_t(256));
    const std::size_t fc2_b = round_up(linear::weight_bytes(format, block.fc2.rows, block.fc2.cols), std::size_t(256));
    if (!offloaded || avail_lin >= fc1_b + fc2_b) {
      auto s = mc.scope();
      make_mlp(stage_w(block.fc1, d_lin), stage_w(block.fc2, d_lin + fc1_b), format, path, block.branch[2],
               block.branch[3], 0, b.swiglu_quant, ref_f16)
          .forward(mc, n2, x, y_t);
    } else {
      for (int begin = 0; begin < rows; begin += mlp_rows) {
        auto s = mc.scope();
        const int n = std::min(mlp_rows, rows - begin);
        auto fc1_buf = mc.alloc<bf16>(n, 2 * ffn);
        make_linear(stage_w(block.fc1, d_lin), format, path, block.branch[2], k_f16_bit_fc1, ref_f16)
            .forward_slice(mc, n2, x, begin, n, fc1_buf);
        const nn::Linear fc2_lin =
            make_linear(stage_w(block.fc2, d_lin), format, path, block.branch[3], k_f16_bit_other, ref_f16);
        if (g_one_mlp.y_scale != 1.f && format == linear::Format::bf16) {
          auto ws = mc.alloc_ws(linear::bf16::coded_bytes(linear::Input::swiglu, n, fc2_lin.in_features()));
          const linear::Coded raw = linear::bf16::quantize_scaled(
              linear::Input::swiglu, fc1_buf.data, n, fc2_lin.in_features(), ws.data, stream, k_f16_domain);
          const nn::CodedTensor fc2_in{.codes = const_cast<void*>(raw.codes),
                                       .format = linear::Format::bf16,
                                       .path = linear::Path::base,
                                       .rows = raw.rows,
                                       .cols = raw.cols,
                                       .plain = fc1_buf,
                                       .plain_kind = linear::Input::swiglu};
          fc2_lin.forward_coded(mc, fc2_in, y_t.slice(begin, n));
        } else {
          fc2_lin.forward_coded(mc, fc2_lin.quantize(mc, fc1_buf, linear::Input::swiglu), y_t.slice(begin, n));
        }
      }
    }
    nn::add_gated(mc, g_one_mlp, y_t);
  }
  refiner_norm(w.refiner_norm, b, (apply_dial && b.dial_shift) ? b.dial_shift : b.zeros).forward(ac, x, {text, rows, hidden});
}

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream, const StepView* view) {
  if (step < 0 || std::size_t(step) >= request.sigmas.size())
    throw std::runtime_error("evaluate: step out of range for request.sigmas");
  const int steps = std::max(1, int(request.sigmas.size()) - 1);
  const float sigma = request.sigmas[step];
  const float sigma_next = request.sigmas[std::min(step + 1, int(request.sigmas.size()) - 1)];
  evaluate_with_capture(model, request, step, steps, {step, 0, sigma, sigma_next}, attention, x_in, denoised, nullptr,
                        stream, 0, view);
}

void evaluate_with_capture(Model& model, const Request& request, int eval_idx, int eval_count,
                           const EvalPoint& eval, const plan::Settings& attention, const float* x_in,
                           float* denoised, const DwdCapture* capture, cudaStream_t stream,
                           std::uint64_t skip_block_mask, const StepView* view_override, LiteCaPass* liteca) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  if (eval_idx < 0 || eval_idx >= eval_count || eval.step < 0 || std::size_t(eval.step) >= request.sigmas.size())
    throw std::runtime_error("evaluate: step out of range for request.sigmas");
  if (request.audio_t > 0 || !request.cond_audio.empty()) require_audio_stream(w.has_audio);
  DitProfile& prof = dit_profile();
  ++prof.evals;
  DitClock clk;
  const StepView view = view_override ? *view_override : step_view(request, eval);
  const Modulation mod =
      assign_modulation(request, view, diff_threshold_for_step(request.sigmas, eval.step, request.diff_diffusion));
  const double t_mod = clk.lap();
  embed_layout_inputs(w, b, request, view, x_in, stream);
  const double t_embed = clk.lap();
  LiteCaPass* active_liteca = (skip_block_mask == 0) ? liteca : nullptr;
  if (active_liteca != nullptr && active_liteca->skip) {
    active_liteca->cache->reconstruct_skip(active_liteca->branch, active_liteca->step, active_liteca->va_slice(b.h),
                                           stream);
  } else {
    if (active_liteca != nullptr) active_liteca->cache->begin_anchor(active_liteca->va_slice(b.h), stream);
    run_dit_blocks(model, request, view, eval_idx, eval_count, eval.sigma, mod, attention, stream, skip_block_mask,
                   active_liteca);
    if (active_liteca != nullptr)
      active_liteca->session->finish_anchor(*active_liteca, model, request, eval_idx, view, mod, b.h, stream);
  }
  const double t_blocks = clk.lap();
  capture_head_outputs(w, b, request, eval_idx, view, mod, x_in, denoised, capture, stream);
  const double t_head = clk.lap();
  prof.mod_ms += t_mod, prof.embed_ms += t_embed, prof.blocks_ms += t_blocks, prof.head_ms += t_head;
}

}
