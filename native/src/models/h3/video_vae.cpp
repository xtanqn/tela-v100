#include <chrono>
#include <cstddef>

#include "models/h3/video_vae_config.h"
#if defined(TELA_HAVE_VAE_FA2SM70)
#include "flash_attn_sm70.h"
#endif
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae.h"
#include "models/h3/video_vae_sol.h"
#include "models/common/vram.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <library_types.h>

#include <algorithm>
#include <array>
#include <map>
#include <cstring>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::vae {
namespace {

#if defined(TELA_HAVE_VAE_FA2SM70)
constexpr int k_sol_max_attn_batch = 64;
constexpr int k_sol_frame_trim = 3;
constexpr int k_sol_block_tokens = 5;
constexpr int k_sol_layers = 24;
#endif
constexpr int k_tile_overlap = 32;
constexpr int k_frame_pre_padding = 3;
constexpr int k_tokens_chunk_size = 5;
// Temporal overlap between decode chunks:
// - 36-layer official VAE: overlap=2 (upstream default) + temporal blend removes
//   the visible 17-frame chunk-boundary steps.
// - 24-layer SolVAE checkpoint: overlap=2 makes every 17th output frame flash
//   dark at the chunk seam, so it stays at 0.
// The default is chosen from the loaded checkpoint's layer count via the
// thread-local guard below. TELA_VAE_TOKEN_OVERLAP=<n> still overrides it for
// A/B measurement.
constexpr int k_token_overlap_standard = 2;
constexpr int k_token_overlap_sol = 0;
thread_local int g_decode_layers = k_dec_layers;
struct DecodeOverlapGuard {
  int prev;
  explicit DecodeOverlapGuard(int layers) : prev(g_decode_layers) { g_decode_layers = layers; }
  ~DecodeOverlapGuard() { g_decode_layers = prev; }
  DecodeOverlapGuard(const DecodeOverlapGuard&) = delete;
  DecodeOverlapGuard& operator=(const DecodeOverlapGuard&) = delete;
};
int token_overlap() {
  static const int env = [] {
    const char* e = std::getenv("TELA_VAE_TOKEN_OVERLAP");
    return e ? std::atoi(e) : -1;
  }();
  if (env >= 0) return env;
  return g_decode_layers == 24 ? k_token_overlap_sol : k_token_overlap_standard;
}
int frame_overlap() { return (std::max)(0, token_overlap() * k_vae_ratio_t - k_frame_pre_padding); }
constexpr int k_chunk_dec = k_tokens_chunk_size * k_vae_ratio_t;
constexpr int k_max_tile_batch = 24, k_ff_tile_slice = 24;
constexpr int k_w4_group = 128, k_w4_out_group = 64;

// Optional per-phase GPU timing for the decoder. Events are allocated once and
// reused; the flag only records timestamps, so the normal path stays unchanged.
struct VaePhaseTimer {
  enum Slot { kEmbed = 0, kAttn, kAttnOut, kMlp, kOutput, kSlotCount };
  struct Bucket {
    double ms = 0.0;
    int calls = 0;
  };
  static constexpr int kMaxCalls = 4096;
  bool enabled = false;
  struct Pair { cudaEvent_t begin{}, end{}; };
  Pair pairs[kSlotCount][kMaxCalls]{};
  int counts[kSlotCount]{};
  int active[kSlotCount]{};
  double host_start[kSlotCount]{};
  Bucket host[kSlotCount]{};

  VaePhaseTimer() {
    const char* v = std::getenv("TELA_VAE_PHASES");
    enabled = v && v[0] == '1';
    if (!enabled) return;
    for (int s = 0; s < kSlotCount; ++s)
      for (int i = 0; i < kMaxCalls; ++i) {
        cudaEventCreate(&pairs[s][i].begin);
        cudaEventCreate(&pairs[s][i].end);
      }
  }

  void begin(Slot s, cudaStream_t stream) {
    if (!enabled) return;
    host_start[s] = now_ms();
    if (counts[s] >= kMaxCalls) return;
    active[s] = counts[s];
    cudaEventRecord(pairs[s][active[s]].begin, stream);
  }
  void finish(Slot s, cudaStream_t stream) {
    if (!enabled) return;
    cudaEventRecord(pairs[s][active[s]].end, stream);
    ++counts[s];
    active[s] = -1;
    host[s].ms += now_ms() - host_start[s];
    ++host[s].calls;
  }

  void report() {
    if (!enabled) return;
    Bucket device[kSlotCount]{};
    double gpu_total = 0.0, host_total = 0.0;
    for (int s = 0; s < kSlotCount; ++s) {
      for (int i = 0; i < counts[s]; ++i) {
        cudaEventSynchronize(pairs[s][i].begin);
        cudaEventSynchronize(pairs[s][i].end);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, pairs[s][i].begin, pairs[s][i].end);
        device[s].ms += ms;
      }
      device[s].calls = counts[s];
      gpu_total += device[s].ms;
      host_total += host[s].ms;
    }
    std::printf("[vae-phase] gpu: embed=%.1fms(%d) attn=%.1fms(%d) attn_out=%.1fms(%d) mlp=%.1fms(%d) output=%.1fms(%d) total=%.1fms | host: embed=%.1fms attn=%.1fms attn_out=%.1fms mlp=%.1fms output=%.1fms total=%.1fms\n",
                device[kEmbed].ms, device[kEmbed].calls, device[kAttn].ms, device[kAttn].calls,
                device[kAttnOut].ms, device[kAttnOut].calls, device[kMlp].ms, device[kMlp].calls,
                device[kOutput].ms, device[kOutput].calls, gpu_total,
                host[kEmbed].ms, host[kAttn].ms, host[kAttnOut].ms, host[kMlp].ms, host[kOutput].ms, host_total);
    std::fflush(stdout);
  }

 private:
  static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
};

VaePhaseTimer& vae_phase_timer() {
  static VaePhaseTimer timer;
  return timer;
}

// DEBUG EXPERIMENT ONLY (TELA_VAE_WINDOW=1): split each tile's attention into
// 16x16 spatial windows instead of one full-tile attention. Default off; the
// standard VAE and SolVAE paths are unchanged unless the flag is set.
bool vae_windowed_attn() {
  static const bool on = [] {
    const char* v = std::getenv("TELA_VAE_WINDOW");
    return v && v[0] == '1';
  }();
  return on;
}

// sm_70-native FA2 attention for the VAE. Default ON; set TELA_VAE_FA2SM70=0 to
// fall back to the sm_75 flash kernel (emulated by volta-forever on V100).
bool vae_fa2_sm70() {
#if defined(TELA_HAVE_VAE_FA2SM70)
  static const bool on = [] {
    const char* v = std::getenv("TELA_VAE_FA2SM70");
    return !v || v[0] != '0';
  }();
  return on;
#else
  return false;
#endif
}

bool vae_whole_decode() {
  static const bool on = [] {
    const char* v = std::getenv("TELA_VAE_WHOLE");
    return v && v[0] == '1';
  }();
  return on;
}

bool vae_fa2_diff_layers() {
  static const bool on = [] {
    const char* v = std::getenv("TELA_FA2_DIFF");
    return v && v[0] == '1';
  }();
  return on;
}

// Debug: allocate the FA2 scratch buffers but keep attention on the flash path.
// Isolates "extra arena allocations" from "FA2 attention itself".
bool vae_fa2_alloc_only() {
  static const bool on = [] {
    const char* v = std::getenv("TELA_FA2_ALLOC_ONLY");
    return v && v[0] == '1';
  }();
  return on;
}

// Debug: with TELA_FA2_DIFF=1, feed the flash reference into the network instead
// of the FA2 result, so FA2 still runs but its output is discarded.
bool vae_fa2_use_ref() {
  static const bool on = [] {
    const char* v = std::getenv("TELA_FA2_USE_REF");
    return v && v[0] == '1';
  }();
  return on;
}

bool vae_sol_decode() {
#if defined(TELA_HAVE_VAE_FA2SM70)
  static const bool on = [] {
    const char* v = std::getenv("TELA_VAE_SOL");
    // Whole-clip Sol VAE decode is the default for the 24-layer SolVAE;
    // set TELA_VAE_SOL=0 to force the tiled/chunked fallback.
    return !v || !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
#else
  return false;
#endif
}

int sol_output_frames(int latent_t) {
  const int blocks = (latent_t + 4) / 5;
  return latent_t * k_vae_ratio_t - 3 * blocks;
}

int vae_window_segs_per_tile(int T) {
  return T + 1;
}

// Build contiguous segment boundaries for one attention batch: each latent
// time slice (plus suffix tokens in the last slice) is one segment. The flash
// kernel expects segs[s]..segs[s+1], so a tile's end boundary doubles as the
// next tile's start boundary.
void build_vae_window_segs(int B, int T, int H, int W, std::int32_t* dev_dst, cudaStream_t stream) {
  const int rows_per_tile = T * H * W + k_dec_suffix_tokens;
  std::vector<std::int32_t> segs;
  segs.reserve(std::size_t(B) * T + 1);
  segs.push_back(0);
  for (int b = 0; b < B; ++b) {
    const int base = b * rows_per_tile;
    for (int t = 0; t < T; ++t) {
      const int end = (t + 1 < T) ? (base + (t + 1) * H * W) : (base + rows_per_tile);
      segs.push_back(static_cast<std::int32_t>(end));
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(dev_dst, segs.data(), segs.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
}

constexpr std::size_t k_pinned_io_bytes = 128 * 1024 * 1024;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;

int attn_micro_batch(int b_max) {
  return linear::device_l2_bytes() >= (std::size_t(32) << 20) ? std::min(4, b_max) : b_max;
}

const TensorView& expect_scale_float(const Safetensors& st, std::string_view name, int rows) {
  return st.at(name).shape.size() == 2 ? expect_float(st, name, {rows, 1}) : expect_float(st, name, {rows});
}

nn::Linear carve_linear(Bump& b, int rows, int cols, DecodePrecision precision, int group) {
  linear::Weight w{};
  w.rows = rows;
  w.cols = cols;
  if (precision == DecodePrecision::bf16) {
    w.codes = b.alloc<__nv_bfloat16>(std::size_t(rows) * cols, 128);
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows), 128);
  } else if (precision == DecodePrecision::fp16) {
    w.codes = b.alloc<__half>(std::size_t(rows) * cols, 128);
    w.bias = reinterpret_cast<const __nv_bfloat16*>(b.alloc<__half>(std::size_t(rows), 128));
  } else if (precision == DecodePrecision::int4) {
    w.codes = b.alloc<std::uint8_t>(std::size_t(rows) * (cols / 2), 128);
    w.w_scale = b.alloc<__half>(std::size_t(cols / group) * rows, 128);
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows), 128);
    w.group_size = group;
  } else {
    w.codes = b.alloc<std::int8_t>(std::size_t(rows) * cols);
    w.scale = b.alloc<float>(std::size_t(rows));
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows));
  }
  const linear::Format format = (precision == DecodePrecision::bf16 || precision == DecodePrecision::fp16)
                                    ? linear::Format::bf16
                               : precision == DecodePrecision::int4  ? linear::Format::int4
                                                                    : linear::Format::int8;
  return {.w = w, .format = format, .path = linear::Path::base, .branch = {}, .chunk_rows = 0};
}

struct Layer {
  nn::Linear qkv{}, out{}, w1{}, w2{};

  static Layer carve(Bump& b, DecodePrecision precision) {
    return {.qkv = carve_linear(b, k_dec_qkv_dim, k_dec_dim, precision, k_w4_group),
            .out = carve_linear(b, k_dec_dim, k_dec_dim, precision, k_w4_out_group),
            .w1 = carve_linear(b, k_dec_ff_w1_dim, k_dec_dim, precision, k_w4_group),
            .w2 = carve_linear(b, k_dec_dim, k_dec_ff_dim, precision, k_w4_group)};
  }
};

StaticWeights carve_video_static(Bump& b, int layers = k_dec_layers) {
  StaticWeights sw{};
  carve_vit_static(b, sw, {layers, k_dec_dim, k_dec_reg_tokens, k_dec_proj_out_dim});
  return sw;
}

std::size_t static_weights_bytes(int layers = k_dec_layers) {
  Bump b = Bump::measure();
  carve_video_static(b, layers);
  return b.bytes();
}
std::size_t layer_slot_bytes(DecodePrecision precision) {
  Bump b = Bump::measure();
  Layer::carve(b, precision);
  return b.bytes();
}

std::size_t coded_bytes(bool is_int4, int rows, int cols, int group = k_w4_group) {
  return is_int4 ? linear::int4::coded_bytes(linear::Input::plain, rows, cols, 0, group)
                 : linear::int8::coded_bytes(linear::Input::plain, rows, cols);
}

nn::CodedTensor coded_view(bool is_int4, void* mem, int rows, int cols, int group = k_w4_group) {
  return nn::CodedTensor::at(is_int4 ? linear::Format::int4 : linear::Format::int8,
                             linear::Path::base, mem, rows, cols, group);
}

struct W4WeightConverter {
  std::vector<float> host_s8;
  Arena arena;
  gpu::Stream stream = gpu::Stream::create(true, true);
  std::int8_t* dev_i8 = nullptr;
  float *dev_s8 = nullptr, *dev_f32 = nullptr;
  std::uint8_t* dev_q4 = nullptr;
  __half* dev_s4 = nullptr;

  void carve(nn::Ctx& c) {
    dev_i8 = c.alloc<std::int8_t>(k_dec_ff_w1_dim, k_dec_dim).data;
    dev_s8 = c.alloc<float>(k_dec_ff_w1_dim, 1).data;
    dev_f32 = c.alloc<float>(k_dec_ff_w1_dim, k_dec_dim).data;
    dev_q4 = c.alloc<std::uint8_t>(k_dec_ff_w1_dim, k_dec_dim / 2).data;
    dev_s4 = c.alloc<__half>(k_dec_dim / k_w4_out_group, k_dec_ff_w1_dim).data;
  }

  W4WeightConverter() : host_s8(k_dec_ff_w1_dim) {
    nn::Ctx m = nn::Ctx::measure();
    carve(m);
    arena.resize(m.total_bytes());
    nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity(), stream);
    carve(c);
  }

  void load(const Safetensors& st, const std::string& key_prefix, const linear::Weight& w,
            PinnedUploader& uploader) {
    const std::size_t elems = std::size_t(w.rows) * w.cols;
    const TensorView& wv = expect_tensor(st, key_prefix + ".weight", Dtype::i8, {w.rows, w.cols});
    expect_scale_float(st, key_prefix + ".weight_scale", w.rows);
    read_into(st, key_prefix + ".weight_scale", host_s8.data(), w.rows);
    uploader.upload(dev_i8, st.slice(wv), stream);
    CUDA_CHECK(cudaMemcpyAsync(dev_s8, host_s8.data(), std::size_t(w.rows) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    linear::int8::dequantize_weight({.codes = dev_i8, .scale = dev_s8, .rows = w.rows, .cols = w.cols},
                                    dev_f32, stream);
    launch_quantize_weight_w4a4(dev_f32, w.rows, w.cols, w.group_size, dev_q4, dev_s4, stream);
    CUDA_CHECK(cudaMemcpyAsync(w.codes, dev_q4, elems / 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__half*>(w.w_scale), dev_s4,
                               std::size_t(w.cols / w.group_size) * w.rows * sizeof(__half),
                               cudaMemcpyDeviceToHost, stream));
    gpu::sync_setup(stream);
    uploader.drain();
  }
};

std::pair<int, int> decode_temporal_chunks(int z_len) {
  if (token_overlap() == 0) {
    const int chunks = (z_len + k_tokens_chunk_size - 1) / k_tokens_chunk_size;
    return {0, (std::max)(1, chunks)};
  }
  int pseudo = z_len + k_token_drop;
  int pad = (k_tokens_chunk_size - (pseudo % k_tokens_chunk_size)) % k_tokens_chunk_size;
  pseudo += pad;
  int num_chunks = pseudo / k_tokens_chunk_size - 1;
  if (num_chunks < 1) { pad += k_tokens_chunk_size; ++num_chunks; }
  return {pad, num_chunks};
}

int decode_temporal_pad_frames(int z_len_padded, int pad_tokens) {
  if (pad_tokens <= 0) return 0;
  const int intra_tail = k_clip_length % k_vae_ratio_t, z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k)
    total += ((z_before + k) % k_tokens_chunk_size == 0) ? intra_tail : k_vae_ratio_t;
  return total;
}

struct ChunkFrames { int t0_lat = 0, t1_lat = 0, part0 = 0, part1 = 0; };

ChunkFrames chunk_frames(int ch, int z_t) {
  if (token_overlap() == 0) {
    // Aligned 5-token temporal clips (the decoder's native block size): each full clip
    // decodes raw frames 0..19 and keeps 3..19 (17 frames); a partial tail clip keeps
    // 4*ct - 3 frames (e.g. 2 tokens -> 5 frames). No overlap tokens are appended.
    const int t0 = ch * k_tokens_chunk_size, t1 = std::min(t0 + k_tokens_chunk_size, z_t);
    const int ct = std::max(0, t1 - t0);
    return {t0, t1, std::max(0, ct * k_vae_ratio_t - k_frame_pre_padding), 0};
  }
  const int t0 = ch * k_tokens_chunk_size, t1 = std::min(t0 + k_tokens_chunk_size + token_overlap(), z_t);
  const int cf = std::max(0, t1 - t0) * k_vae_ratio_t;
  auto part = [&](int j) {
    const int f0 = j * k_chunk_dec, f1 = std::min(f0 + k_chunk_dec, cf);
    return std::max(0, f1 - f0 - k_frame_pre_padding);
  };
  return {t0, t1, part(0), part(1)};
}

struct DecodePlan {
  bool single_tile = false, still = false, blend_per_batch = false;
  int t = 0, h_lat = 0, w_lat = 0, H = 0, W = 0;
  Tiles ty, tx;
  int ny = 1, nx = 1, total_tiles = 1, th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int B_max = 1, ff_slice = 1, tile_groups = 1, pad_tokens = 0, num_chunks = 1, z_t = 0, T_chunk = 0, kept_max = 0;
  int rows_per_tile = 0, total_rows = 0, ff_rows = 0, max_oy = 1, max_ox = 1, attn_batch = 1;
};

DecodePlan make_decode_plan(int t, int h_lat, int w_lat, bool single_tile = false,
                            int tile_batch_max = k_max_tile_batch, int ff_slice_max = k_ff_tile_slice,
                            bool blend_per_batch = false) {
  if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("vae decoder: invalid latent shape");
  DecodePlan p;
  p.single_tile = single_tile;
  p.blend_per_batch = !single_tile && blend_per_batch;
  p.t = t;
  p.h_lat = h_lat;
  p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio;
  p.W = w_lat * k_vae_ratio;
  if (single_tile) {
    p.th = p.H;
    p.tw = p.W;
    p.th_lat = h_lat;
    p.tw_lat = w_lat;
    p.z_t = t;
    p.T_chunk = t;
    p.kept_max = t * k_vae_ratio_t;
  } else {
    p.ty = split_tiles(p.H, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.tx = split_tiles(p.W, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.ny = int(p.ty.start.size());
    p.nx = int(p.tx.start.size());
    p.total_tiles = p.ny * p.nx;
    p.th = p.ty.length[0];
    p.tw = p.tx.length[0];
    p.th_lat = p.th / k_vae_ratio;
    p.tw_lat = p.tw / k_vae_ratio;
    p.B_max = std::min({std::max(1, tile_batch_max), k_max_tile_batch, p.total_tiles});
    p.tile_groups = div_up(p.total_tiles, p.B_max);
    p.still = (t == 1);
    if (p.still) {
      p.z_t = p.T_chunk = k_tokens_chunk_size;
      p.kept_max = 1;
    } else if (token_overlap() == 0) {
      p.pad_tokens = 0;
      p.num_chunks = (std::max)(1, (t + k_tokens_chunk_size - 1) / k_tokens_chunk_size);
      p.z_t = t;
      p.T_chunk = k_tokens_chunk_size;  // always decode on the native 5-token window
      p.kept_max = k_clip_length;
    } else {
      const auto [pad, chunks] = decode_temporal_chunks(t);
      p.pad_tokens = pad;
      p.num_chunks = chunks;
      p.z_t = t + pad;
      p.T_chunk = std::min(p.z_t, k_tokens_chunk_size + token_overlap());
      p.kept_max = k_clip_length + frame_overlap();
    }
    p.max_oy = p.ty.overlap.empty() ? 1 : *std::max_element(p.ty.overlap.begin(), p.ty.overlap.end());
    p.max_ox = p.tx.overlap.empty() ? 1 : *std::max_element(p.tx.overlap.begin(), p.tx.overlap.end());
  }
  p.rows_per_tile = p.T_chunk * p.th_lat * p.tw_lat + k_dec_suffix_tokens;
  p.total_rows = p.B_max * p.rows_per_tile;
  p.ff_slice = std::min(std::max(1, ff_slice_max), p.B_max);
  p.ff_rows = p.ff_slice * p.rows_per_tile;
  p.attn_batch = attn_micro_batch(p.B_max);
  return p;
}

struct PersistentDecode {
  std::byte *dev_static = nullptr, *dev_ring = nullptr, *dev_layers = nullptr;
  void* dev_blas_ws = nullptr;
  __half *dev_prev_overlap = nullptr, *dev_tiles_px = nullptr;
  float2* buf_rope = nullptr;
  std::int32_t* buf_segs = nullptr;
  __half* fa2_q = nullptr;
  __half* fa2_k = nullptr;
  __half* fa2_v = nullptr;
  __half* fa2_out = nullptr;
  float* fa2_lse = nullptr;
  __nv_bfloat16* fa2_ref = nullptr;
  int *dev_kept = nullptr, *dev_tile_yx = nullptr;
  float *dev_z = nullptr, *dev_latent = nullptr, *dev_mean = nullptr, *dev_std = nullptr;
};

struct BlendBuffers {
  nn::Tensor<__half> canvas{}, strip_a{}, strip_b{}, left{};
};

PersistentDecode carve_persistent(nn::Ctx& c, const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes,
                                  bool resident_layers, bool is_bf16_attn, int dec_layers = k_dec_layers,
                                  bool is_bf16 = false) {
  PersistentDecode s;
  s.dev_static = static_cast<std::byte*>(c.alloc_ws(static_bytes).data);
  if (resident_layers) s.dev_layers = static_cast<std::byte*>(c.alloc_ws(std::size_t(dec_layers) * slot_bytes).data);
  else s.dev_ring = static_cast<std::byte*>(c.alloc_ws(std::size_t(k_ring_slots) * slot_bytes).data);
  s.dev_blas_ws = c.alloc_ws(k_blas_ws_bytes).data;
  if (!p.single_tile && frame_overlap() > 0)
    s.dev_prev_overlap = c.alloc<__half>(frame_overlap() * k_rgb_channels * p.H, p.W).data;
  // DEBUG (TELA_VAE_PAD_MB=<n>): allocate n MiB of unused arena to locate the
  // point where extra VAE scratch makes the decode collapse.
  if (const char* pad = std::getenv("TELA_VAE_PAD_MB")) {
    const std::size_t mb = std::strtoull(pad, nullptr, 10);
    if (mb > 0) c.alloc_ws(mb << 20);
  }
  s.buf_rope = c.alloc<float2>(is_bf16_attn ? p.total_rows : p.rows_per_tile, k_dec_rope_pairs).data;
  if (is_bf16_attn) {
    const int segs_per_tile = vae_window_segs_per_tile(p.T_chunk);
    s.buf_segs = c.alloc<std::int32_t>(p.B_max * segs_per_tile + 1, 1).data;
    if ((is_bf16_attn || is_bf16) && vae_fa2_sm70()) {
      // NOTE: nn::Ctx::alloc<T>(rows, cols, align) — the second argument is cols, not align.
      // These buffers used to be allocated as alloc<T>(elems, 256), i.e. 256x the intended
      // size (~7.5 GB at B=1, OOM at B=8). That single mistake is what made every earlier
      // FA2 attempt fail: it inflated the VAE scratch, pushed the decode plan onto the
      // broken non-resident path, and at forced plans landed the arena on host-mapped memory.
      const std::size_t fa2_elems = std::size_t(p.total_rows) * k_dec_heads * k_dec_head_dim;
      s.fa2_q = static_cast<__half*>(c.alloc_ws(fa2_elems * sizeof(__half)).data);
      s.fa2_k = static_cast<__half*>(c.alloc_ws(fa2_elems * sizeof(__half)).data);
      s.fa2_v = static_cast<__half*>(c.alloc_ws(fa2_elems * sizeof(__half)).data);
      s.fa2_out = static_cast<__half*>(c.alloc_ws(fa2_elems * sizeof(__half)).data);
      s.fa2_lse = static_cast<float*>(
          c.alloc_ws(std::size_t(p.B_max) * k_dec_heads * p.rows_per_tile * sizeof(float)).data);
      if (is_bf16)
        s.fa2_ref = static_cast<__nv_bfloat16*>(c.alloc_ws(fa2_elems * sizeof(__nv_bfloat16)).data);
    }
  }
  if (!p.single_tile) {
    s.dev_kept = c.alloc<int>(32, 1).data;
    s.dev_tile_yx = c.alloc<int>(p.total_tiles, 2).data;
    s.dev_mean = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_std = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_latent = c.alloc<float>(k_latent_channels * p.T_chunk, p.h_lat * p.w_lat).data;
    const int px_tiles = p.blend_per_batch ? p.B_max : p.total_tiles;
    s.dev_tiles_px = static_cast<__half*>(
        c.alloc_ws(std::size_t(px_tiles) * p.kept_max * k_rgb_channels * p.th * p.tw * sizeof(__half)).data);
  } else {
    // whole-clip debug path uses upload_decode_inputs and the chunk loop too
    s.dev_kept = c.alloc<int>((std::max)(32, p.kept_max), 1).data;
    s.dev_tile_yx = c.alloc<int>(1, 2).data;
    s.dev_mean = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_std = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_latent = c.alloc<float>(k_latent_channels * p.T_chunk, p.h_lat * p.w_lat).data;
    // Single-tile SolVAE output lives in carve_sol_buffers' pixels buffer; the
    // generic whole-clip debug path is disabled, so no per-frame tile buffer here.
  }
  s.dev_z = c.alloc<float>(p.B_max * k_latent_channels * p.T_chunk, p.th_lat * p.tw_lat).data;
  return s;
}

BlendBuffers carve_blend_buffers(nn::Ctx& c, const DecodePlan& p) {
  return {.canvas = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H, p.W),
          .strip_a = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy, p.W),
          .strip_b = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy, p.W),
          .left = c.alloc<__half>(p.kept_max * k_rgb_channels * p.th, p.max_ox)};
}

void proj_out(nn::Ctx& c, nn::Tensor<const __half> x, const __half* w, nn::Tensor<float> y, void* blas_ws) {
  nn::dense_gemm(c, {.w = w, .x = x.data, .y = y.data, .m = x.rows, .n = k_dec_proj_out_dim, .k = k_dec_dim,
                     .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
                     .workspace = blas_ws, .workspace_bytes = k_blas_ws_bytes});
}

void run_layer_int4_tail(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                         const nn::CodedTensor& cur4, const nn::CodedTensor& out4, const nn::CodedTensor& alt4,
                         int rows, int raw_ff, const float* next_n1) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  if (!c.is_measuring()) {
    launch_dec_w4a4_res(static_cast<const std::uint8_t*>(out4.codes), out4.group_scale, out4.scale_stride,
                        static_cast<const std::uint8_t*>(lw.out.w.codes), lw.out.w.w_scale, lw.out.w.bias,
                        sw.scale1 + vec_off, rows, k_dec_dim, k_dec_dim, k_w4_out_group, x_buf.data, c.stream);
    launch_rms_norm_quant_int4(rows, x_buf.data, sw.norm2 + vec_off,
                               static_cast<std::uint8_t*>(cur4.codes), cur4.group_scale, cur4.scale_stride, c.stream);
  }
  const int ff_cap = (raw_ff >= rows) ? rows : std::max(8, (raw_ff / 8) * 8);
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto w2_ws = c.alloc_ws(coded_bytes(true, sr, k_dec_ff_dim, k_w4_group));
    if (c.is_measuring()) continue;
    const auto w2_in = coded_view(true, w2_ws.data, sr, k_dec_ff_dim, k_w4_group);
    const auto x1 = cur4.slice(r0, sr);
    launch_dec_w4a4_swiglu_quant(static_cast<const std::uint8_t*>(x1.codes), x1.group_scale, x1.scale_stride,
                                 static_cast<const std::uint8_t*>(lw.w1.w.codes), lw.w1.w.w_scale, lw.w1.w.bias,
                                 sr, k_dec_ff_dim, k_dec_dim,
                                 static_cast<std::uint8_t*>(w2_in.codes), w2_in.group_scale, w2_in.scale_stride,
                                 c.stream);
    launch_dec_w4a4_res(static_cast<const std::uint8_t*>(w2_in.codes), w2_in.group_scale, w2_in.scale_stride,
                        static_cast<const std::uint8_t*>(lw.w2.w.codes), lw.w2.w.w_scale, lw.w2.w.bias,
                        sw.scale2 + vec_off, sr, k_dec_dim, k_dec_ff_dim, k_w4_group, x_buf.row(r0), c.stream);
    if (next_n1) {
      const auto dst4 = alt4.slice(r0, sr);
      launch_rms_norm_quant_int4(sr, x_buf.row(r0), next_n1,
                                 static_cast<std::uint8_t*>(dst4.codes), dst4.group_scale, dst4.scale_stride,
                                 c.stream);
    }
  }
}

void run_layer_int8_mlp(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                        const nn::CodedTensor& cur8, const nn::CodedTensor& alt8, int rows, int ff_cap,
                        const float* next_n1) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto w2_ws = c.alloc_ws(coded_bytes(false, sr, k_dec_ff_dim));
    const auto w2_in = coded_view(false, w2_ws.data, sr, k_dec_ff_dim);
    {
      auto h_scope = c.scope();
      auto h_ff = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
      if (!c.is_measuring()) {
        linear::int8::multiply_swiglu(cur8.slice(r0, sr).view(), lw.w1.w, h_ff.data, c.stream);
        linear::int8::quantize(linear::Input::plain, h_ff.data, sr, k_dec_ff_dim, w2_ws.data, c.stream);
      }
    }
    auto w2_y = c.alloc<__nv_bfloat16>(sr, k_dec_dim);
    lw.w2.forward_coded(c, w2_in, w2_y);
    if (!c.is_measuring()) {
      const auto dst8 = next_n1 ? alt8.slice(r0, sr) : nn::CodedTensor{};
      launch_add_scaled_norm_quant(sr, x_buf.row(r0), w2_y.data, sw.scale2 + vec_off, next_n1,
                                   next_n1 ? static_cast<std::int8_t*>(dst8.codes) : nullptr,
                                   next_n1 ? dst8.scale : nullptr, c.stream);
    }
  }
}

// Arena-backed scratch for the row-tiled fp16 GEMM. Keeping these inside the
// decode arena avoids the global weight_cache/Scratch cudaMalloc buffers; those
// bypass the VRAM budget and pushed decode into WDDM shared memory at 15GB.
struct F16GemmScratch {
  __half* w = nullptr;
  std::size_t w_bytes = 0;
  __half* x = nullptr;
  std::size_t x_bytes = 0;
  __half* b = nullptr;
  std::size_t b_bytes = 0;
  std::uint8_t* ws = nullptr;
  std::size_t ws_bytes = 0;
};

constexpr int k_f16_gemm_tile_rows = 2048;

F16GemmScratch alloc_f16_gemm_scratch(nn::Ctx& c) {
  auto w = c.alloc<__half>(std::size_t(k_dec_ff_w1_dim) * k_dec_dim, 1);
  auto x = c.alloc<__half>(std::size_t(k_f16_gemm_tile_rows) * k_dec_ff_dim, 1);
  auto b = c.alloc<__half>(k_dec_ff_w1_dim, 1);
  auto ws = c.alloc<std::uint8_t>(std::size_t(32) << 20, 1);
  return {.w = w.data, .w_bytes = w.bytes(), .x = x.data, .x_bytes = x.bytes(),
          .b = b.data, .b_bytes = b.bytes(), .ws = ws.data, .ws_bytes = ws.bytes()};
}

// bf16 layer: activations stay bf16, linear layers go through cuBLASLt (FP16 tensor cores on V100),
// attention goes through flash bf16. No ConvRot, no int8 quantization anywhere.
void layer_gemm(nn::Ctx& c, int rows, const void* x, const linear::Weight& w, __nv_bfloat16* y, int in_cols,
                const F16GemmScratch* scratch = nullptr) {
  static const bool vae_f16 = [] {
    const char* v = std::getenv("TELA_VAE_F16");
    return !v || v[0] != '0';
  }();
  if (!vae_f16 || w.codes_f16) {
    linear::bf16::multiply(linear::Coded{const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(x)),
                                         nullptr, rows, in_cols},
                           w, y, c.stream);
    return;
  }
  linear::DenseGemm g{.w = w.codes, .x = x, .y = y, .bias = w.bias,
              .m = rows, .n = w.rows, .k = in_cols,
              .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
              .min_align = 16,
              .workspace = scratch ? static_cast<void*>(scratch->ws) : nullptr,
              .workspace_bytes = scratch ? scratch->ws_bytes : 0,
              .trans_w = true};
  if (scratch) {
    if (linear::try_f16_dense_gemm_tiled(g, k_f16_gemm_tile_rows, scratch->w, scratch->w_bytes,
                                         scratch->x, scratch->x_bytes,
                                         scratch->b, scratch->b_bytes, c.stream))
      return;
  } else if (linear::try_f16_dense_gemm(g, c.stream)) {
    return;
  }
  linear::bf16::multiply(linear::Coded{const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(x)),
                                       nullptr, rows, in_cols},
                         w, y, c.stream);
}

template <class LaunchAttn>
void run_layer_bf16(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                    nn::Tensor<__nv_bfloat16> act_cur, nn::Tensor<__nv_bfloat16> act_alt, int rows,
                    const float* next_n1, LaunchAttn&& launch_attn, const F16GemmScratch& gemm) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  auto& phases = vae_phase_timer();
  {
    auto attn_scope = c.scope();
    auto attn_out = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
    phases.begin(VaePhaseTimer::kAttn, c.stream);
    {
      auto qkv_scope = c.scope();
      auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
      if (!c.is_measuring()) {
        layer_gemm(c, rows, act_cur.data, lw.qkv.w, qkv.data, k_dec_dim, &gemm);
      }
      launch_attn(qkv, attn_out);
      phases.finish(VaePhaseTimer::kAttn, c.stream);
    }
    auto out_y = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
    if (!c.is_measuring()) {
      phases.begin(VaePhaseTimer::kAttnOut, c.stream);
      layer_gemm(c, rows, attn_out.data, lw.out.w, out_y.data, k_dec_dim, &gemm);
      launch_add_scaled_norm_bf16(rows, x_buf.data, out_y.data, sw.scale1 + vec_off, sw.norm2 + vec_off,
                                  act_cur.data, c.stream);
      phases.finish(VaePhaseTimer::kAttnOut, c.stream);
    }
  }
  {
    auto ff_scope = c.scope();
    auto gate_up = c.alloc<__nv_bfloat16>(rows, k_dec_ff_w1_dim);
    auto gated = c.alloc<__nv_bfloat16>(rows, k_dec_ff_dim);
    auto w2_y = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
    if (!c.is_measuring()) {
      phases.begin(VaePhaseTimer::kMlp, c.stream);
      layer_gemm(c, rows, act_cur.data, lw.w1.w, gate_up.data, k_dec_dim, &gemm);
      norm::swiglu(gate_up.data, gated.data, rows, k_dec_ff_dim, c.stream);
      layer_gemm(c, rows, gated.data, lw.w2.w, w2_y.data, k_dec_ff_dim, &gemm);
      launch_add_scaled_norm_bf16(rows, x_buf.data, w2_y.data, sw.scale2 + vec_off, next_n1,
                                  next_n1 ? act_alt.data : nullptr, c.stream);
      phases.finish(VaePhaseTimer::kMlp, c.stream);
    }
  }
}

// Native fp16 layer: weights and activations are all half; linear layers call
// cuBLASLt FP16 directly (no bf16 round-trip), attention stays fp16, and
// RMSNorm/SwiGLU use the fp16 kernels.
void layer_gemm_f16(nn::Ctx& c, int rows, const __half* x, const linear::Weight& w, __half* y, int in_cols,
                    void* ws, std::size_t ws_bytes) {
  if (c.is_measuring()) return;
  if (ws && ws_bytes > 0) CUDA_CHECK(cudaMemsetAsync(ws, 0, ws_bytes, c.stream));
  linear::DenseGemm g{.w = w.codes,
                      .x = x,
                      .y = y,
                      .bias = reinterpret_cast<const __half*>(w.bias),
                      .m = rows,
                      .n = w.rows,
                      .k = in_cols,
                      .ab_type = CUDA_R_16F,
                      .cd_type = CUDA_R_16F,
                      .compute = CUBLAS_COMPUTE_32F,
                      .min_align = 16,
                      .workspace = ws,
                      .workspace_bytes = ws_bytes,
                      .trans_w = true};
  linear::dense_gemm(g, c.stream);
}

template <class LaunchAttn>
void run_layer_f16(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                   nn::Tensor<__half> act_cur, nn::Tensor<__half> act_alt, int rows, const float* next_n1,
                   LaunchAttn&& launch_attn, void* ws, std::size_t ws_bytes) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  auto& phases = vae_phase_timer();
  {
    auto attn_scope = c.scope();
    auto attn_out = c.alloc<__half>(rows, k_dec_dim);
    phases.begin(VaePhaseTimer::kAttn, c.stream);
    {
      auto qkv_scope = c.scope();
      auto qkv = c.alloc<__half>(rows, k_dec_qkv_dim);
      if (!c.is_measuring()) layer_gemm_f16(c, rows, act_cur.data, lw.qkv.w, qkv.data, k_dec_dim, ws, ws_bytes);
      if (!c.is_measuring()) launch_attn(qkv, attn_out);
      phases.finish(VaePhaseTimer::kAttn, c.stream);
    }
    auto out_y = c.alloc<__half>(rows, k_dec_dim);
    if (!c.is_measuring()) {
      phases.begin(VaePhaseTimer::kAttnOut, c.stream);
      layer_gemm_f16(c, rows, attn_out.data, lw.out.w, out_y.data, k_dec_dim, ws, ws_bytes);
      launch_add_scaled_norm_f16(rows, x_buf.data, out_y.data, sw.scale1 + vec_off, sw.norm2 + vec_off,
                                 act_cur.data, c.stream);
      phases.finish(VaePhaseTimer::kAttnOut, c.stream);
    }
  }
  {
    auto ff_scope = c.scope();
    auto gate_up = c.alloc<__half>(rows, k_dec_ff_w1_dim);
    auto gated = c.alloc<__half>(rows, k_dec_ff_dim);
    auto w2_y = c.alloc<__half>(rows, k_dec_dim);
    if (!c.is_measuring()) {
      phases.begin(VaePhaseTimer::kMlp, c.stream);
      layer_gemm_f16(c, rows, act_cur.data, lw.w1.w, gate_up.data, k_dec_dim, ws, ws_bytes);
      norm::swiglu_f16(gate_up.data, gated.data, rows, k_dec_ff_dim, 0, 1.f, c.stream);
      layer_gemm_f16(c, rows, gated.data, lw.w2.w, w2_y.data, k_dec_ff_dim, ws, ws_bytes);
      launch_add_scaled_norm_f16(rows, x_buf.data, w2_y.data, sw.scale2 + vec_off, next_n1,
                                 next_n1 ? act_alt.data : nullptr, c.stream);
      phases.finish(VaePhaseTimer::kMlp, c.stream);
    }
  }
}

template <bool IsInt4, class LaunchAttn>
void run_transformer_layer(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                           void* buf_cur, void* buf_alt, int rows, int ff_cap, const float* next_n1,
                           std::size_t attn_ws_bytes, LaunchAttn&& launch_attn) {
  const auto cur = coded_view(IsInt4, buf_cur, rows, k_dec_dim, k_w4_group);
  const auto alt = coded_view(IsInt4, buf_alt, rows, k_dec_dim, k_w4_group);
  if constexpr (IsInt4) {
    const auto out4 = coded_view(true, buf_cur, rows, k_dec_dim, k_w4_out_group);
    {
      auto attn_scope = c.scope();
      auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
      auto attn_ws = c.alloc_ws(attn_ws_bytes);
      lw.qkv.forward_coded(c, cur, qkv);
      launch_attn(qkv, attn_ws, out4, nn::Tensor<__nv_bfloat16>{});
    }
    run_layer_int4_tail(c, l, sw, lw, x_buf, cur, out4, alt, rows, ff_cap, next_n1);
  } else {
    {
      auto attn_scope = c.scope();
      auto attn_out = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
      {
        auto qkv_scope = c.scope();
        auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
        auto attn_ws = c.alloc_ws(attn_ws_bytes);
        lw.qkv.forward_coded(c, cur, qkv);
        launch_attn(qkv, attn_ws, nn::CodedTensor{}, attn_out);
      }
      auto out_y = lw.out(c, attn_out);
      if (!c.is_measuring()) {
        const std::size_t vec_off = std::size_t(l) * k_dec_dim;
        launch_add_scaled_norm_quant(rows, x_buf.data, out_y.data, sw.scale1 + vec_off, sw.norm2 + vec_off,
                                     static_cast<std::int8_t*>(cur.codes), cur.scale, c.stream);
      }
    }
    run_layer_int8_mlp(c, l, sw, lw, x_buf, cur, alt, rows, ff_cap, next_n1);
  }
}

template <bool IsInt4>
void run_layer(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, const PersistentDecode& pers,
               nn::Tensor<__half> x_buf, void* buf_cur, void* buf_alt, int B, int ff_slice, int rows_per_tile,
               int total_rows, int attn_batch, bool is_bf16_attn, int dec_layers = k_dec_layers) {
  const float* next_n1 = (l + 1 < dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const int ab = (attn_batch > 0) ? std::min(attn_batch, B) : B;
  run_transformer_layer<IsInt4>(
      c, l, sw, lw, x_buf, buf_cur, buf_alt, total_rows, std::min(ff_slice, B) * rows_per_tile, next_n1,
      is_bf16_attn ? 0 : dec_attn_workspace_bytes(ab, rows_per_tile),
      [&](nn::Tensor<__nv_bfloat16> qkv, nn::Workspace attn_ws, const nn::CodedTensor& out4,
          nn::Tensor<__nv_bfloat16> attn_out) {
        if (c.is_measuring()) return;
        if constexpr (IsInt4) {
          for (int t0 = 0; t0 < B; t0 += ab) {
            const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
            launch_dec_attend_quant(qkv.row(r0), pers.buf_rope, nb, rows_per_tile, attn_ws.data,
                                    static_cast<std::uint8_t*>(out4.codes) + std::size_t(r0) * (k_dec_dim / 2),
                                    out4.group_scale + r0, out4.scale_stride, c.stream);
          }
        } else if (is_bf16_attn) {
          auto& phases = vae_phase_timer();
          phases.begin(VaePhaseTimer::kAttn, c.stream);
          flash::Args a = nn::interleaved_qkv(qkv, attn_out, k_dec_heads, k_dec_head_dim,
                                              pers.buf_rope, k_dec_rope_pairs);
          a.norm = flash::Norm::rms;
          a.eps = k_dec_eps;
          a.segments = pers.buf_segs;
          a.segment_count = B;
          nn::attend(c, a);
        } else {
          for (int t0 = 0; t0 < B; t0 += ab) {
            const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
            launch_dec_attend_bf16(qkv.row(r0), pers.buf_rope, nb, rows_per_tile, attn_ws.data,
                                   attn_out.row(r0), c.stream);
          }
        }
      });
}

void embed_norm0_quant(bool is_int4, const float* dev_z, int B, int T, int H_lat, int W_lat,
                       bool apply_post_quant, const StaticWeights& sw, int total_rows, __half* x_out, void* coded_buf,
                       cudaStream_t stream) {
  const auto c0 = coded_view(is_int4, coded_buf, total_rows, k_dec_dim, k_w4_group);
  if (is_int4) {
    launch_embed_norm0_quant_int4(dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x_out,
                                  static_cast<std::uint8_t*>(c0.codes), c0.group_scale, c0.scale_stride, stream);
  } else {
    launch_embed_norm0_quant(dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x_out,
                             static_cast<std::int8_t*>(c0.codes), c0.scale, stream);
  }
}

struct AcquiredLayer {
  Ring::Guard lease;
  Layer weights{};
};

AcquiredLayer acquire_layer(Ring* ring, const gpu::Event* layer_ready, std::byte* dev_layers, std::size_t slot_bytes,
                            DecodePrecision precision, int l, int piece, bool wait_ready, cudaStream_t stream) {
  if (wait_ready && layer_ready) layer_ready[l].wait_on(stream);
  Ring::Guard lease = ring ? ring->lease(piece) : Ring::Guard{};
  std::byte* ptr = dev_layers ? (dev_layers + std::size_t(l) * slot_bytes) : const_cast<std::byte*>(lease.ptr);
  Bump lb = Bump::over(ptr, slot_bytes);
  return {std::move(lease), Layer::carve(lb, precision)};
}

void run_vit_batch(nn::Ctx& c, Ring* ring, const gpu::Event* layer_ready, DecodePrecision precision, int pass_idx,
                   const PersistentDecode& pers, std::size_t static_bytes, std::size_t slot_bytes, int B, int ff_slice,
                   int attn_batch, int T, int H_lat, int W_lat, bool apply_post_quant, int kept_count,
                   __half* out_tiles_fp16, DecodeTap* tap, int dec_layers = k_dec_layers) {
  const bool is_int4 = (precision == DecodePrecision::int4);
  const bool is_bf16_attn = (precision == DecodePrecision::int8_bf16);
  const bool is_bf16 = (precision == DecodePrecision::bf16);
  const bool is_fp16 = (precision == DecodePrecision::fp16);
  const int num_patches = T * H_lat * W_lat, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int total_rows = B * rows_per_tile;
  auto& phases = vae_phase_timer();
  StaticWeights sw{};
  if (!c.is_measuring()) {
    if (is_bf16_attn && vae_windowed_attn())
      build_vae_window_segs(B, T, H_lat, W_lat, pers.buf_segs, c.stream);
    else
      launch_build_rope((is_bf16_attn || is_bf16 || is_fp16) ? B : 1, T, H_lat, W_lat, pers.buf_rope, pers.buf_segs,
                        c.stream);
    Bump sb = Bump::over(pers.dev_static, static_bytes);
    sw = carve_video_static(sb, dec_layers);
  }

  auto batch_scope = c.scope();
  auto x = c.alloc<__half>(total_rows, k_dec_dim);

  {
    auto layers_scope = c.scope();
    const std::size_t coded_b = coded_bytes(is_int4, total_rows, k_dec_dim, k_w4_out_group);
    auto coded_a = c.alloc_ws((is_bf16 || is_fp16) ? std::size_t(total_rows) * k_dec_dim * sizeof(__nv_bfloat16)
                                                   : coded_b);
    auto coded_b_ws = is_int4 ? c.alloc_ws(coded_b) : coded_a;
    void *buf_cur = coded_a.data, *buf_alt = coded_b_ws.data;

    if (c.is_measuring()) {
      Bump lb = Bump::measure();
      const Layer lw = Layer::carve(lb, precision);
      if (is_bf16) {
        auto act_a = c.alloc<__nv_bfloat16>(total_rows, k_dec_dim);
        auto act_b = c.alloc<__nv_bfloat16>(total_rows, k_dec_dim);
        const F16GemmScratch gemm = alloc_f16_gemm_scratch(c);
        run_layer_bf16(c, 0, sw, lw, x, act_a, act_b, total_rows, nullptr,
                       [](nn::Tensor<__nv_bfloat16>, nn::Tensor<__nv_bfloat16>) {}, gemm);
      } else if (is_fp16) {
        auto act_a = c.alloc<__half>(total_rows, k_dec_dim);
        auto act_b = c.alloc<__half>(total_rows, k_dec_dim);
        auto gemm_ws = c.alloc<std::uint8_t>(std::size_t(32) << 20, 1);
        run_layer_f16(c, 0, sw, lw, x, act_a, act_b, total_rows, nullptr,
                      [](nn::Tensor<__half>, nn::Tensor<__half>) {}, gemm_ws.data, gemm_ws.bytes());
      } else if (is_int4)
        run_layer<true>(c, 0, sw, lw, pers, x, nullptr, nullptr, B, ff_slice, rows_per_tile, total_rows, attn_batch,
                        false);
      else
        run_layer<false>(c, 0, sw, lw, pers, x, nullptr, nullptr, B, ff_slice, rows_per_tile, total_rows, attn_batch,
                         is_bf16_attn);
    } else if (is_bf16) {
      auto act_a = c.alloc<__nv_bfloat16>(total_rows, k_dec_dim);
      auto act_b = c.alloc<__nv_bfloat16>(total_rows, k_dec_dim);
      const F16GemmScratch gemm = alloc_f16_gemm_scratch(c);
      auto& timer = vae_phase_timer();
  timer.begin(VaePhaseTimer::kEmbed, c.stream);
  launch_embed_norm0_bf16(pers.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x.data, act_a.data, c.stream);
  timer.finish(VaePhaseTimer::kEmbed, c.stream);

      gpu::PaceWindow pace_window;
      for (int l = 0; l < dec_layers; ++l) {
        {
          auto acq = acquire_layer(ring, layer_ready, pers.dev_layers, slot_bytes, precision, l,
                                   pass_idx * dec_layers + l, pass_idx == 0, c.stream);
          const Layer& lw = acq.weights;
          const float* next_n1 = (l + 1 < dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
          run_layer_bf16(c, l, sw, lw, x, act_a, act_b, total_rows, next_n1,
                         [&](nn::Tensor<__nv_bfloat16> qkv, nn::Tensor<__nv_bfloat16> attn_out) {
                           if (c.is_measuring()) return;
                           flash::Args a = nn::interleaved_qkv(qkv, attn_out, k_dec_heads, k_dec_head_dim,
                                                               pers.buf_rope, k_dec_rope_pairs);
                           a.norm = flash::Norm::rms;
                           a.eps = k_dec_eps;
                           const int segs_per_tile = vae_window_segs_per_tile(T);
                           a.segments = pers.buf_segs;
                           a.segment_count = vae_windowed_attn() ? B * (segs_per_tile - 1) : B;
#if defined(TELA_HAVE_VAE_FA2SM70)
                           if (vae_fa2_sm70() && pers.fa2_q != nullptr && !vae_fa2_alloc_only()) {
                             const bool diff_this_layer = vae_fa2_diff_layers() && pass_idx == 0;
                             auto flash_out = diff_this_layer ? c.alloc<__nv_bfloat16>(total_rows, k_dec_dim) : attn_out;
                             auto qkv_backup = diff_this_layer
                                                   ? c.alloc<__nv_bfloat16>(qkv.rows, qkv.cols)
                                                   : nn::Tensor<__nv_bfloat16>{};
                             if (diff_this_layer) {
                               CUDA_CHECK(cudaMemcpyAsync(qkv_backup.data, qkv.data, qkv.bytes(),
                                                          cudaMemcpyDeviceToDevice, c.stream));
                               flash::Args ref = a;
                               ref.out = flash_out.data;
                               // Keep the same segmentation as the FA2 path. The previous
                               // version forced segment_count=1, i.e. cross-tile attention
                               // over all rows, which is a different math and cannot be used
                               // as an equivalence reference.
                               nn::attend(c, ref);
                               CUDA_CHECK(cudaMemcpyAsync(qkv.data, qkv_backup.data, qkv.bytes(),
                                                          cudaMemcpyDeviceToDevice, c.stream));
                             }
                             launch_fa2_prepare_qkv(qkv.data, pers.buf_rope, total_rows,
                                                    pers.fa2_q, pers.fa2_k, pers.fa2_v, c.stream);
                             flashattn_sm70::attend_fp16_bthd(pers.fa2_q, pers.fa2_k, pers.fa2_v, pers.fa2_out,
                                                               pers.fa2_lse,
                                                               B, T * H_lat * W_lat + k_dec_suffix_tokens,
                                                               T * H_lat * W_lat + k_dec_suffix_tokens,
                                                               k_dec_heads, 1.f / std::sqrt(float(k_dec_head_dim)),
                                                               c.stream);
                             launch_fa2_finish_out(pers.fa2_out, attn_out.data,
                                                   std::size_t(total_rows) * k_dec_dim, c.stream);
                             if (diff_this_layer) {
                               const std::size_t tile_elems =
                                   std::size_t(T * H_lat * W_lat + k_dec_suffix_tokens) * k_dec_dim;
                               float* d_stats = c.alloc<float>(std::size_t(3 * B), 1).data;
                               launch_fa2_diff_full(flash_out.data, attn_out.data, tile_elems, B, d_stats, c.stream);
                               std::vector<float> host_stats(std::size_t(3 * B));
                               CUDA_CHECK(cudaMemcpyAsync(host_stats.data(), d_stats,
                                                          host_stats.size() * sizeof(float),
                                                          cudaMemcpyDeviceToHost, c.stream));
                               cudaStreamSynchronize(c.stream);
                               double mx = 0, sum = 0, ref = 0;
                               for (int t = 0; t < B; ++t) {
                                 mx = (std::max)(mx, double(host_stats[3 * t]));
                                 sum += host_stats[3 * t + 1];
                                 ref += host_stats[3 * t + 2];
                               }
                               const double n = double(tile_elems) * B;
                               std::printf("[fa2-full] pass=%d layer=%2d tiles=%d max=%.6f mean_abs=%.3e mean_ref=%.3e rel=%.4f%%\n",
                                           pass_idx, l, B, mx, sum / n, ref / n, ref > 0 ? 100.0 * sum / ref : 0.0);
                               std::fflush(stdout);
                               if (vae_fa2_use_ref()) {
                                 CUDA_CHECK(cudaMemcpyAsync(attn_out.data, flash_out.data,
                                                            std::size_t(total_rows) * k_dec_dim * sizeof(__nv_bfloat16),
                                                            cudaMemcpyDeviceToDevice, c.stream));
                               }
                             }
                           } else
#endif
                           nn::attend(c, a);
                         }, gemm);
        }
        gpu::pace(c.stream);
        std::swap(act_a, act_b);
      }
    } else if (is_fp16) {
#if defined(TELA_HAVE_VAE_FA2SM70)
      auto act_a = c.alloc<__half>(total_rows, k_dec_dim);
      auto act_b = c.alloc<__half>(total_rows, k_dec_dim);
      auto gemm_ws = c.alloc<std::uint8_t>(std::size_t(32) << 20, 1);
      auto& timer = vae_phase_timer();
      timer.begin(VaePhaseTimer::kEmbed, c.stream);
      launch_embed_norm0_f16(pers.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x.data, act_a.data, c.stream);
      timer.finish(VaePhaseTimer::kEmbed, c.stream);
      if (!(vae_fa2_sm70() && pers.fa2_q != nullptr))
        throw std::runtime_error("vae fp16 decode requires the sm70 FA2 attention path");
      gpu::PaceWindow pace_window;
      for (int l = 0; l < dec_layers; ++l) {
        {
          auto acq = acquire_layer(ring, layer_ready, pers.dev_layers, slot_bytes, precision, l,
                                   pass_idx * dec_layers + l, pass_idx == 0, c.stream);
          const Layer& lw = acq.weights;
          const float* next_n1 = (l + 1 < dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
          run_layer_f16(c, l, sw, lw, x, act_a, act_b, total_rows, next_n1,
                        [&](nn::Tensor<__half> qkv, nn::Tensor<__half> attn_out) {
                          if (c.is_measuring()) return;
                          launch_fa2_prepare_qkv_f16(qkv.data, pers.buf_rope, total_rows, pers.fa2_q, pers.fa2_k,
                                                     pers.fa2_v, c.stream);
                          flashattn_sm70::attend_fp16_bthd(pers.fa2_q, pers.fa2_k, pers.fa2_v, pers.fa2_out,
                                                           pers.fa2_lse, B,
                                                           T * H_lat * W_lat + k_dec_suffix_tokens,
                                                           T * H_lat * W_lat + k_dec_suffix_tokens, k_dec_heads,
                                                           1.f / std::sqrt(float(k_dec_head_dim)), c.stream);
                          launch_fa2_finish_out_f16(pers.fa2_out, attn_out.data,
                                                    std::size_t(total_rows) * k_dec_dim, c.stream);
                        },
                        gemm_ws.data, gemm_ws.bytes());
        }
        gpu::pace(c.stream);
        std::swap(act_a, act_b);
      }
#else
      throw std::runtime_error("vae fp16 decode requires the sm70 FA2 attention path");
#endif
    } else {
      embed_norm0_quant(is_int4, pers.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, total_rows, x.data, buf_cur,
                        c.stream);

      std::vector<__half> tap_row_h;
      if (tap) {
        tap->blocks.resize(std::size_t(dec_layers) * rows_per_tile * k_dec_dim);
        tap_row_h.resize(std::size_t(rows_per_tile) * k_dec_dim);
      }

      gpu::PaceWindow pace_window;
      for (int l = 0; l < dec_layers; ++l) {
        {
          auto acq = acquire_layer(ring, layer_ready, pers.dev_layers, slot_bytes, precision, l,
                                   pass_idx * dec_layers + l, pass_idx == 0, c.stream);
          const Layer& lw = acq.weights;

          if (is_int4)
            run_layer<true>(c, l, sw, lw, pers, x, buf_cur, buf_alt, B, ff_slice, rows_per_tile, total_rows, attn_batch,
                            false);
          else
            run_layer<false>(c, l, sw, lw, pers, x, buf_cur, buf_alt, B, ff_slice, rows_per_tile, total_rows, attn_batch,
                             is_bf16_attn);
        }
        gpu::pace(c.stream);

        std::swap(buf_cur, buf_alt);

        if (tap) {
          CUDA_CHECK(cudaMemcpyAsync(tap_row_h.data(), x.data, tap_row_h.size() * sizeof(__half),
                                     cudaMemcpyDeviceToHost, c.stream));
          gpu::sync_diagnostic(c.stream);
          float* dst = tap->blocks.data() + std::size_t(l) * rows_per_tile * k_dec_dim;
          for (std::size_t i = 0; i < tap_row_h.size(); ++i) dst[i] = __half2float(tap_row_h[i]);
        }
      }
    }
  }

  const nn::LayerNorm<__half, float> norm_out{sw.norm_out_w, sw.norm_out_b, k_dec_eps};
  phases.begin(VaePhaseTimer::kOutput, c.stream);
  if (tap) {
    auto buf_proj = c.alloc<float>(num_patches, k_dec_proj_out_dim);
    {
      auto ln_scope = c.scope();
      auto buf_ln = norm_out(c, x.slice(0, num_patches));
      proj_out(c, buf_ln, sw.proj_out_w, buf_proj, pers.dev_blas_ws);
    }
    auto dev_px = c.alloc<float>(k_rgb_channels * (T * k_vae_ratio_t) * (H_lat * k_vae_ratio), W_lat * k_vae_ratio);
    if (!c.is_measuring()) {
      launch_unpatchify_tile_f32(buf_proj.data, sw.proj_out_b, T, H_lat, W_lat, dev_px.data, c.stream);
      tap->pixels.resize(dev_px.numel());
      CUDA_CHECK(cudaMemcpyAsync(tap->pixels.data(), dev_px.data, dev_px.bytes(), cudaMemcpyDeviceToHost, c.stream));
      gpu::sync_diagnostic(c.stream);
    }
    phases.finish(VaePhaseTimer::kOutput, c.stream);
    return;
  }

  auto buf_ln = c.alloc<__half>(B * num_patches, k_dec_dim);
  for (int bi = 0; bi < B; ++bi)
    norm_out.forward(c, x.slice(bi * rows_per_tile, num_patches), buf_ln.slice(bi * num_patches, num_patches));
  const int slice_tiles = std::min(ff_slice, B);
  auto buf_proj = c.alloc<float>(slice_tiles * num_patches, k_dec_proj_out_dim);
  const std::size_t tile_px_elems =
      std::size_t(kept_count) * k_rgb_channels * (H_lat * k_vae_ratio) * (W_lat * k_vae_ratio);
  for (int t0 = 0; t0 < B; t0 += slice_tiles) {
    const int nt = std::min(slice_tiles, B - t0);
    proj_out(c, buf_ln.slice(t0 * num_patches, nt * num_patches), sw.proj_out_w,
             buf_proj.slice(0, nt * num_patches), pers.dev_blas_ws);
    if (!c.is_measuring()) {
      launch_unpatchify_kept(buf_proj.data, sw.proj_out_b, pers.dev_kept, kept_count, nt, T, H_lat, W_lat,
                             out_tiles_fp16 + std::size_t(t0) * tile_px_elems, c.stream);
    }
  }
  phases.finish(VaePhaseTimer::kOutput, c.stream);
}

#if defined(TELA_HAVE_VAE_FA2SM70)
struct SolAttnGroup {
  int q_len = 0;
  int kv_len = 0;
  std::vector<int> windows;
};

std::vector<SolAttnGroup> sol_attn_groups(const SolGeometry& g, int shift) {
  std::map<std::pair<int, int>, std::vector<int>> by_shape;
  const auto& q_off = g.window_offsets[shift];
  const auto& kv_off = g.window_k_offsets[shift];
  for (int wi = 0; wi + 1 < int(q_off.size()); ++wi)
    by_shape[{q_off[wi + 1] - q_off[wi], kv_off[wi + 1] - kv_off[wi]}].push_back(wi);
  std::vector<SolAttnGroup> out;
  out.reserve(by_shape.size());
  for (auto& item : by_shape) out.push_back({item.first.first, item.first.second, std::move(item.second)});
  return out;
}

struct SolDecodeBuffers {
  nn::Tensor<float> ids[2]{};
  nn::Tensor<float2> rope[2]{};
  nn::Tensor<int> q_offsets[2]{}, q_rows[2]{}, kv_offsets[2]{}, kv_rows[2]{};
  nn::Tensor<int> tok_src{}, token_rows{}, global_slot{}, glob{}, frames{};
  nn::Tensor<__half> x{}, q{}, k{}, v{}, o{}, token{}, token_ln{}, pixels{};
  nn::Tensor<float> lse{};
  nn::Tensor<__nv_bfloat16> act_a{}, act_b{}, qkv{}, attn_out{}, tmp{}, gate_up{}, gated{};
  nn::Tensor<__half> w16{}, x16{}, b16{};
  nn::Tensor<std::uint8_t> gemm_ws{};
  nn::Tensor<float> proj{};
  nn::Tensor<std::uint8_t> out_u8{};
  nn::Tensor<float> out_f32{};
};

template <class T>
void upload_sol_table(const nn::Tensor<T>& dst, const std::vector<T>& src, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst.data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

// SolVAE decode is split into three allocation phases so the large layer
// scratch and the output projection buffers reuse the same arena instead of
// stacking: shared (kept across phases: row index table, x, gathered token),
// layer scratch (scope-freed after gather), and output (token_ln/proj/pixels).
void carve_sol_shared(nn::Ctx& c, SolDecodeBuffers& b, const SolGeometry& g) {
  const int rows = g.starts.back();
  const int tokens = int(g.tok.size());
  b.token_rows = c.alloc<int>(tokens, 1);
  b.frames = c.alloc<int>(sol_output_frames(g.t), 1);
  b.x = c.alloc<__half>(rows, k_dec_dim);
  b.token = c.alloc<__half>(tokens, k_dec_dim);
}

void carve_sol_layers(nn::Ctx& c, SolDecodeBuffers& b, const SolGeometry& g) {
  const int rows = g.starts.back();
  const int max_q = (std::max)((std::max)(g.max_window_q[0], g.max_window_q[1]), k_dec_suffix_tokens);
  const int max_kv = (std::max)((std::max)(g.max_window_k[0], g.max_window_k[1]), g.max_block_rows);
  for (int si = 0; si < 2; ++si) {
    b.ids[si] = c.alloc<float>(rows, 3);
    b.rope[si] = c.alloc<float2>(rows, k_dec_rope_pairs);
    b.q_offsets[si] = c.alloc<int>(g.window_offsets[si].size(), 1);
    b.q_rows[si] = c.alloc<int>(g.window_rows[si].size(), 1);
    b.kv_offsets[si] = c.alloc<int>(g.window_k_offsets[si].size(), 1);
    b.kv_rows[si] = c.alloc<int>(g.window_k_rows[si].size(), 1);
  }
  b.tok_src = c.alloc<int>(rows, 1);
  b.global_slot = c.alloc<int>(rows, 1);
  b.glob = c.alloc<int>(std::size_t(g.blocks) * k_dec_suffix_tokens, 1);
  b.act_a = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
  b.act_b = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
  b.qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
  b.attn_out = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
  // tmp is consumed strictly after qkv (out gemm + MLP writes happen after
  // attention reads qkv), so it aliases the first dim columns of qkv.
  b.tmp = nn::Tensor<__nv_bfloat16>{b.qkv.data, rows, k_dec_dim};
  // MLP intermediates are row-independent. Keep only one tile resident instead
  // of allocating them for the whole 167k-row 15s sequence (saving ~8GB).
  constexpr int kSolMlpTile = 2048;
  b.gate_up = c.alloc<__nv_bfloat16>(kSolMlpTile, k_dec_ff_w1_dim);
  b.gated = c.alloc<__nv_bfloat16>(kSolMlpTile, k_dec_ff_dim);
  constexpr int kSolGemmTile = 2048;
  b.w16 = c.alloc<__half>(std::size_t(k_dec_ff_w1_dim) * k_dec_dim, 1);
  b.x16 = c.alloc<__half>(std::size_t(kSolGemmTile) * k_dec_ff_dim, 1);
  b.b16 = c.alloc<__half>(k_dec_ff_w1_dim, 1);
  b.gemm_ws = c.alloc<std::uint8_t>(std::size_t(32) << 20, 1);
  // Batched temporal/spatial windows use max_window_kv per slot; the per-block
  // global attention only needs one slot but up to max_block_rows. Previously
  // k/v were allocated as batch*max_block_rows (several GB at 124f -> host spill).
  const int max_kv_batch = (std::max)({g.max_window_k[0], g.max_window_k[1], k_dec_suffix_tokens});
  const std::size_t kv_slots = (std::max)(std::size_t(k_sol_max_attn_batch) * std::size_t(max_kv_batch),
                                          std::size_t(max_kv));
  b.q = c.alloc<__half>(std::size_t(k_sol_max_attn_batch) * max_q, k_dec_dim);
  b.k = c.alloc<__half>(kv_slots, k_dec_dim);
  b.v = c.alloc<__half>(kv_slots, k_dec_dim);
  b.o = c.alloc<__half>(std::size_t(k_sol_max_attn_batch) * max_q, k_dec_dim);
  b.lse = c.alloc<float>(std::size_t(k_sol_max_attn_batch) * k_dec_heads, max_q);
}

void carve_sol_output(nn::Ctx& c, SolDecodeBuffers& b, const SolGeometry& g) {
  const int tokens = int(g.tok.size());
  const int F = sol_output_frames(g.t);
  b.token_ln = c.alloc<__half>(tokens, k_dec_dim);
  b.proj = c.alloc<float>(tokens, k_dec_proj_out_dim);
  b.pixels = c.alloc<__half>(std::size_t(F) * k_rgb_channels * g.h * k_vae_ratio, g.w * k_vae_ratio);
  b.out_u8 = c.alloc<std::uint8_t>(std::size_t(F) * g.h * k_vae_ratio * g.w * k_vae_ratio * k_rgb_channels, 1);
}

void upload_sol_buffers(const SolDecodeBuffers& b, const SolGeometry& g, const std::vector<int>& frames,
                        cudaStream_t stream) {
  for (int si = 0; si < 2; ++si) {
    upload_sol_table(b.ids[si], g.shifts[si].ids, stream);
    upload_sol_table(b.q_offsets[si], g.window_offsets[si], stream);
    upload_sol_table(b.q_rows[si], g.window_rows[si], stream);
    upload_sol_table(b.kv_offsets[si], g.window_k_offsets[si], stream);
    upload_sol_table(b.kv_rows[si], g.window_k_rows[si], stream);
  }
  upload_sol_table(b.tok_src, g.tok_src, stream);
  upload_sol_table(b.token_rows, g.tok, stream); // token-row indices
  upload_sol_table(b.global_slot, g.global_slot, stream);
  upload_sol_table(b.glob, g.glob, stream);
}

void sol_attention(nn::Ctx& c, const SolGeometry& g, const SolDecodeBuffers& b, int shift,
                   nn::Tensor<__nv_bfloat16> qkv, nn::Tensor<__nv_bfloat16> attn_out, bool fp16,
                   cudaStream_t stream) {
  launch_sol_build_rope(b.ids[shift].data, g.starts.back(), b.rope[shift].data, stream);
  const float scale = 1.f / std::sqrt(float(k_dec_head_dim));
  const auto& groups = sol_attn_groups(g, shift);
  for (const SolAttnGroup& group : groups) {
    for (std::size_t base = 0; base < group.windows.size(); base += k_sol_max_attn_batch) {
      const int batch = std::min(k_sol_max_attn_batch, int(group.windows.size()) - int(base));
      for (int wi = 0; wi < batch; ++wi) {
        const int window = group.windows[base + wi];
        __half* q = b.q.data + std::size_t(wi) * group.q_len * k_dec_dim;
        __half* k = b.k.data + std::size_t(wi) * group.kv_len * k_dec_dim;
        __half* v = b.v.data + std::size_t(wi) * group.kv_len * k_dec_dim;
        if (fp16)
          launch_sol_gather_window_f16(reinterpret_cast<const __half*>(qkv.data), b.rope[shift].data,
                                       b.q_offsets[shift].data, b.q_rows[shift].data, group.q_len,
                                       b.kv_offsets[shift].data, b.kv_rows[shift].data, group.kv_len, window, q, k,
                                       v, stream);
        else
          launch_sol_gather_window(qkv.data, b.rope[shift].data,
                                   b.q_offsets[shift].data, b.q_rows[shift].data, group.q_len,
                                   b.kv_offsets[shift].data, b.kv_rows[shift].data, group.kv_len,
                                   window, q, k, v, stream);
      }
      flashattn_sm70::attend_fp16_bthd(b.q.data, b.k.data, b.v.data, b.o.data, b.lse.data,
                                       batch, group.q_len, group.kv_len, k_dec_heads, scale, stream);
      for (int wi = 0; wi < batch; ++wi) {
        const int window = group.windows[base + wi];
        const int q0 = g.window_offsets[shift][window];
        if (fp16)
          launch_sol_scatter_window_f16(b.o.data + std::size_t(wi) * group.q_len * k_dec_dim,
                                        b.q_rows[shift].data + q0, group.q_len,
                                        reinterpret_cast<__half*>(attn_out.data), stream);
        else
          launch_sol_scatter_window(b.o.data + std::size_t(wi) * group.q_len * k_dec_dim,
                                    b.q_rows[shift].data + q0, group.q_len, attn_out.data, stream);
      }
    }
  }
  for (int blk = 0; blk < g.blocks; ++blk) {
    const int begin = g.starts[blk], rows = g.starts[blk + 1] - begin;
    if (fp16)
      launch_sol_gather_global_f16(reinterpret_cast<const __half*>(qkv.data), b.rope[shift].data, b.glob.data, blk,
                                   begin, rows, b.q.data, b.k.data, b.v.data, stream);
    else
      launch_sol_gather_global(qkv.data, b.rope[shift].data, b.glob.data, blk, begin, rows,
                               b.q.data, b.k.data, b.v.data, stream);
    flashattn_sm70::attend_fp16_bthd(b.q.data, b.k.data, b.v.data, b.o.data, b.lse.data,
                                     1, k_dec_suffix_tokens, rows, k_dec_heads, scale, stream);
    if (fp16)
      launch_sol_scatter_global_f16(b.o.data, b.glob.data, blk, reinterpret_cast<__half*>(attn_out.data), stream);
    else
      launch_sol_scatter_global(b.o.data, b.glob.data, blk, attn_out.data, stream);
  }
  (void)c;
}

void run_sol_decode(nn::Ctx& c, const PersistentDecode& pers, std::size_t static_bytes, std::size_t slot_bytes,
                    const float* latent, int t, int h_lat, int w_lat, int layers,
                    const float* host_static, const std::function<ByteSource(int)>& layer_source,
                    const float* host_mean, const float* host_std,
                    PinnedUploader& uploader, std::vector<std::uint8_t>& out_u8,
                    std::vector<float>* frames_f32, DecodePrecision precision, cudaStream_t stream) {
  const bool sol_prof = std::getenv("TELA_VAE_SOL_PROFILE") != nullptr;
  const auto wall_t0 = std::chrono::steady_clock::now();
  double wall_ms[8] = {0};
  auto wall = [&](int i) {
    if (sol_prof)
      wall_ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
  };
  const DecodePlan p = make_decode_plan(t, h_lat, w_lat, true);
  const SolGeometry g = build_sol_geometry(t, h_lat, w_lat);
  SolDecodeBuffers b;
  carve_sol_shared(c, b, g);
  const int rows = g.starts.back();
  const int tokens = int(g.tok.size());
  wall(0);
  constexpr int kSolGemmTile = 2048;
  constexpr int kSolMlpTile = 2048;
  Bump sb = Bump::over(pers.dev_static, static_bytes);
  const StaticWeights sw = carve_video_static(sb, layers);
  const nn::LayerNorm<__half, float> norm_out{sw.norm_out_w, sw.norm_out_b, k_dec_eps};
  std::vector<cudaEvent_t> pev;
  if (sol_prof) {
    pev.resize(std::size_t(layers + 2) * 4);
    for (auto& e : pev) CUDA_CHECK(cudaEventCreate(&e));
  }
  auto mark = [&](int l, int k) {
    if (sol_prof) CUDA_CHECK(cudaEventRecord(pev[std::size_t(l) * 4 + k], stream));
  };
  const int embed_ev = (layers + 1) * 4;

  std::vector<int> frames;
  frames.reserve(sol_output_frames(t));
  for (int blk = 0; blk < g.blocks; ++blk) {
    const int f0 = blk * k_sol_block_tokens * k_vae_ratio_t + k_sol_frame_trim;
    const int f1 = std::min(t * k_vae_ratio_t, (blk + 1) * k_sol_block_tokens * k_vae_ratio_t);
    for (int f = f0; f < f1; ++f) frames.push_back(f);
  }
  {
    auto layer_scope = c.scope();
    carve_sol_layers(c, b, g);
    upload_sol_buffers(b, g, frames, stream);
  wall(1);
  uploader.upload(pers.dev_static, host_static, static_bytes, stream);
  wall(2);
  for (int l = 0; l < layers; ++l)
    uploader.upload(pers.dev_layers + std::size_t(l) * slot_bytes, layer_source(l), stream);
  wall(3);
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_mean, host_mean, k_latent_channels * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_std, host_std, k_latent_channels * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  int tile_yx[2] = {0, 0};
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_tile_yx, tile_yx, sizeof(tile_yx), cudaMemcpyHostToDevice, stream));

  std::vector<float> lat_stage(std::size_t(k_latent_channels) * tokens);
  for (int ch = 0; ch < k_latent_channels; ++ch)
    std::memcpy(lat_stage.data() + std::size_t(ch) * tokens,
                latent + std::size_t(ch) * t * h_lat * w_lat,
                std::size_t(tokens) * sizeof(float));
  uploader.upload(pers.dev_z, lat_stage.data(), lat_stage.size() * sizeof(float), stream);
  launch_denorm_pack_tiles(pers.dev_z, pers.dev_mean, pers.dev_std, pers.dev_tile_yx, 1, t, 0, t,
                           h_lat, w_lat, h_lat, w_lat, pers.dev_z, stream);
  wall(4);

  static const bool sol_tiled = [] {
    const char* v = std::getenv("TELA_VAE_SOL_TILED");
    return !v || v[0] != '0';
  }();
  const bool fp16 = (precision == DecodePrecision::fp16);
  auto sol_gemm_n = [&](const void* xv, const linear::Weight& w, void* yv, int in_cols, int m) {
    if (m <= 0) return;
    if (fp16) {
      layer_gemm_f16(c, m, static_cast<const __half*>(xv), w, static_cast<__half*>(yv), in_cols, b.gemm_ws.data,
                     b.gemm_ws.bytes());
      return;
    }
    const auto* x = static_cast<const __nv_bfloat16*>(xv);
    auto* y = static_cast<__nv_bfloat16*>(yv);
    linear::DenseGemm dg{.w = w.codes, .x = x, .y = y, .bias = w.bias,
                         .m = m, .n = w.rows, .k = in_cols,
                         .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
                         .min_align = 16, .workspace = b.gemm_ws.data, .workspace_bytes = b.gemm_ws.bytes(),
                         .trans_w = true};
    if (!sol_tiled || !linear::try_f16_dense_gemm_tiled(dg, kSolGemmTile, b.w16.data, b.w16.bytes(),
                                                        b.x16.data, b.x16.bytes(),
                                                        b.b16.data, b.b16.bytes(), stream))
      layer_gemm(c, m, x, w, y, in_cols);
  };
  auto sol_gemm = [&](const void* x, const linear::Weight& w, void* y, int in_cols) {
    sol_gemm_n(x, w, y, in_cols, rows);
  };
  if (sol_prof) CUDA_CHECK(cudaEventRecord(pev[embed_ev], stream));
  if (fp16)
    launch_sol_embed_norm0_f16(pers.dev_z, tokens, b.tok_src.data, b.global_slot.data, rows, sw, true, b.x.data,
                               reinterpret_cast<__half*>(b.act_a.data), stream);
  else
    launch_sol_embed_norm0(pers.dev_z, tokens, b.tok_src.data, b.global_slot.data, rows, sw, true,
                           b.x.data, b.act_a.data, stream);
  if (sol_prof) CUDA_CHECK(cudaEventRecord(pev[embed_ev + 1], stream));

  auto* layer_ptr = static_cast<std::byte*>(pers.dev_layers);
  const bool dump_layers = std::getenv("TELA_VAE_SOL_DUMP") != nullptr;
  std::vector<__half> layer_dump;
  if (dump_layers) {
    layer_dump.resize(std::size_t(rows) * k_dec_dim);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(layer_dump.data(), b.x.data, layer_dump.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    FILE* f = std::fopen("sol_cpp_x_init.f16", "wb");
    if (f) { std::fwrite(layer_dump.data(), sizeof(__half), layer_dump.size(), f); std::fclose(f); }
  }
  for (int l = 0; l < layers; ++l) {
    Bump lb = Bump::over(layer_ptr + std::size_t(l) * slot_bytes, slot_bytes);
    const Layer lw = Layer::carve(lb, precision);
    mark(l, 0);
    sol_gemm(b.act_a.data, lw.qkv.w, b.qkv.data, k_dec_dim);
    mark(l, 1);
    if (dump_layers && l == 0) {
      layer_dump.resize(std::size_t(rows) * k_dec_qkv_dim);
      CUDA_CHECK(cudaMemcpy(layer_dump.data(), b.qkv.data, layer_dump.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      FILE* f = std::fopen("sol_cpp_qkv_00.f16", "wb");
      if (f) { std::fwrite(layer_dump.data(), sizeof(__half), layer_dump.size(), f); std::fclose(f); }
    }
    sol_attention(c, g, b, l & 1, b.qkv, b.attn_out, fp16, stream);
    mark(l, 2);
    if (dump_layers && l == 0) {
      layer_dump.resize(std::size_t(rows) * k_dec_dim);
      CUDA_CHECK(cudaMemcpy(layer_dump.data(), b.attn_out.data, layer_dump.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      FILE* f = std::fopen("sol_cpp_attn_00.f16", "wb");
      if (f) { std::fwrite(layer_dump.data(), sizeof(__half), layer_dump.size(), f); std::fclose(f); }
    }
    sol_gemm(b.attn_out.data, lw.out.w, b.tmp.data, k_dec_dim);
    if (fp16)
      launch_add_scaled_norm_f16(rows, b.x.data, reinterpret_cast<const __half*>(b.tmp.data),
                                 sw.scale1 + std::size_t(l) * k_dec_dim, sw.norm2 + std::size_t(l) * k_dec_dim,
                                 reinterpret_cast<__half*>(b.act_a.data), stream);
    else
      launch_add_scaled_norm_bf16(rows, b.x.data, b.tmp.data, sw.scale1 + std::size_t(l) * k_dec_dim,
                                  sw.norm2 + std::size_t(l) * k_dec_dim, b.act_a.data, stream);
    for (int r0 = 0; r0 < rows; r0 += kSolMlpTile) {
      const int nr = (std::min)(kSolMlpTile, rows - r0);
      if (fp16) {
        const auto* act_a = reinterpret_cast<const __half*>(b.act_a.data) + std::size_t(r0) * k_dec_dim;
        auto* tmp = reinterpret_cast<__half*>(b.tmp.data) + std::size_t(r0) * k_dec_dim;
        sol_gemm_n(act_a, lw.w1.w, b.gate_up.data, k_dec_dim, nr);
        norm::swiglu_f16(reinterpret_cast<__half*>(b.gate_up.data), reinterpret_cast<__half*>(b.gated.data), nr,
                         k_dec_ff_dim, 0, 1.f, stream);
        sol_gemm_n(b.gated.data, lw.w2.w, tmp, k_dec_ff_dim, nr);
      } else {
        sol_gemm_n(b.act_a.data + std::size_t(r0) * k_dec_dim, lw.w1.w, b.gate_up.data, k_dec_dim, nr);
        norm::swiglu(b.gate_up.data, b.gated.data, nr, k_dec_ff_dim, stream);
        sol_gemm_n(b.gated.data, lw.w2.w, b.tmp.data + std::size_t(r0) * k_dec_dim, k_dec_ff_dim, nr);
      }
    }
    const float* next_n1 = l + 1 < layers ? sw.norm1 + std::size_t(l + 1) * k_dec_dim : nullptr;
    if (fp16)
      launch_add_scaled_norm_f16(rows, b.x.data, reinterpret_cast<const __half*>(b.tmp.data),
                                 sw.scale2 + std::size_t(l) * k_dec_dim, next_n1,
                                 next_n1 ? reinterpret_cast<__half*>(b.act_b.data) : nullptr, stream);
    else
      launch_add_scaled_norm_bf16(rows, b.x.data, b.tmp.data, sw.scale2 + std::size_t(l) * k_dec_dim,
                                  next_n1, next_n1 ? b.act_b.data : nullptr, stream);
    mark(l, 3);
    if (dump_layers) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      layer_dump.resize(std::size_t(rows) * k_dec_dim);
      CUDA_CHECK(cudaMemcpy(layer_dump.data(), b.x.data, layer_dump.size() * sizeof(__half),
                            cudaMemcpyDeviceToHost));
      char name[64];
      std::snprintf(name, sizeof(name), "sol_cpp_x_%02d.f16", l);
      FILE* f = std::fopen(name, "wb");
      if (f) { std::fwrite(layer_dump.data(), sizeof(__half), layer_dump.size(), f); std::fclose(f); }
    }
    std::swap(b.act_a, b.act_b);
  }
  wall(5);
  mark(layers, 0);
  launch_sol_gather_rows(b.x.data, b.token_rows.data, tokens, b.token.data, stream);
  if (std::getenv("TELA_VAE_SOL_DUMP")) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> rows_host(tokens);
    CUDA_CHECK(cudaMemcpy(rows_host.data(), b.token_rows.data, rows_host.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    FILE* rf = std::fopen("sol_cpp_token_rows.i32", "wb");
    if (rf) { std::fwrite(rows_host.data(), sizeof(int), rows_host.size(), rf); std::fclose(rf); }
    std::vector<__half> host(tokens * k_dec_dim);
    CUDA_CHECK(cudaMemcpy(host.data(), b.token.data, host.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    FILE* f = std::fopen("sol_cpp_token.f16", "wb");
    if (f) { std::fwrite(host.data(), sizeof(__half), host.size(), f); std::fclose(f); }
  }
  }
  carve_sol_output(c, b, g);
  norm_out.forward(c, b.token, b.token_ln);
  proj_out(c, b.token_ln, sw.proj_out_w, b.proj, pers.dev_blas_ws);
  if (std::getenv("TELA_VAE_SOL_DUMP")) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> host(std::size_t(tokens) * k_dec_proj_out_dim);
    CUDA_CHECK(cudaMemcpy(host.data(), b.proj.data, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    FILE* f = std::fopen("sol_cpp_proj.f32", "wb");
    if (f) { std::fwrite(host.data(), sizeof(float), host.size(), f); std::fclose(f); }
  }
  CUDA_CHECK(cudaMemcpyAsync(b.frames.data, frames.data(), frames.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));
  launch_sol_unpatchify(b.proj.data, sw.proj_out_b, b.frames.data, sol_output_frames(t), 0,
                        h_lat, w_lat, b.pixels.data, stream);
  if (frames_f32) {
    auto out_f32 = c.alloc<float>(std::size_t(sol_output_frames(t)) * p.H * p.W * k_rgb_channels, 1);
    launch_finalize_frames(b.pixels.data, sol_output_frames(t), p.H, p.W, b.out_u8.data, out_f32.data, stream);
    CUDA_CHECK(cudaMemcpyAsync(frames_f32->data(), out_f32.data, out_f32.bytes(), cudaMemcpyDeviceToHost, stream));
  } else {
    launch_finalize_frames(b.pixels.data, sol_output_frames(t), p.H, p.W, b.out_u8.data, nullptr, stream);
  }
  mark(layers, 1);
  if (sol_prof) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto el = [&](int a, int b) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, pev[a], pev[b]));
      return ms;
    };
    double embed_ms = el(embed_ev, embed_ev + 1);
    double qkv_ms = 0, attn_ms = 0, rest_ms = 0;
    for (int l = 0; l < layers; ++l) {
      qkv_ms += el(l * 4 + 0, l * 4 + 1);
      attn_ms += el(l * 4 + 1, l * 4 + 2);
      rest_ms += el(l * 4 + 2, l * 4 + 3);
    }
    double out_ms = el(layers * 4 + 0, layers * 4 + 1);
    wall(6);
    std::printf("[vae-sol-profile] rows=%d tile=%d embed=%.1fms qkv=%.1fms attn=%.1fms rest(out+w1+w2)=%.1fms "
                "out=%.1fms total=%.1fms wall{carve=%.1f tables=%.1f static=%.1f layers_up=%.1f z=%.1f compute=%.1f}\n",
                rows, kSolGemmTile, embed_ms, qkv_ms, attn_ms, rest_ms, out_ms,
                embed_ms + qkv_ms + attn_ms + rest_ms + out_ms,
                wall_ms[0], wall_ms[1] - wall_ms[0], wall_ms[2] - wall_ms[1], wall_ms[3] - wall_ms[2],
                wall_ms[4] - wall_ms[3], wall_ms[6] - wall_ms[4]);
    std::fflush(stdout);
    for (auto e : pev) cudaEventDestroy(e);
  }
  out_u8.resize(b.out_u8.numel());
  CUDA_CHECK(cudaMemcpyAsync(out_u8.data(), b.out_u8.data, b.out_u8.bytes(), cudaMemcpyDeviceToHost, stream));
}

std::size_t measure_sol_decode(const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes,
                               int layers) {
  nn::Ctx c = nn::Ctx::measure();
  (void)carve_persistent(c, p, static_bytes, slot_bytes, true, false, layers, false);
  const SolGeometry g = build_sol_geometry(p.t, p.th_lat, p.tw_lat);
  SolDecodeBuffers b;
  carve_sol_shared(c, b, g);
  {
    auto layer_scope = c.scope();
    carve_sol_layers(c, b, g);
  }
  carve_sol_output(c, b, g);
  c.alloc_ws(std::size_t(1) << 30);
  return c.total_bytes();
}

// Temporal segmentation for whole-clip SolVAE decoding when the full latent
// does not fit the VRAM budget. Segments are aligned to the Sol 5-token blocks
// so each segment's kept-frame mapping matches the whole-clip mapping exactly:
// consecutive segments overlap by a few blocks and the overlapping output
// frames are cross-faded on the host. Each segment still runs run_sol_decode
// (no spatial tiling).
constexpr int k_sol_seg_default_overlap_blocks = 2;

bool sol_seg_decode_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("TELA_VAE_SOL_SEG");
    return !v || !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

int sol_seg_overlap_blocks() {
  static const int v = [] {
    const char* e = std::getenv("TELA_VAE_SOL_SEG_OVERLAP");
    const int n = e ? std::atoi(e) : k_sol_seg_default_overlap_blocks;
    return n < 0 ? 0 : n;
  }();
  return v;
}

int sol_seg_force_blocks() {
  static const int v = [] {
    const char* e = std::getenv("TELA_VAE_SOL_SEG_BLOCKS");
    const int n = e ? std::atoi(e) : 0;
    return n > 0 ? n : 0;
  }();
  return v;
}

int sol_block_frame_count(int total_t, int block) {
  const int f0 = block * k_sol_block_tokens * k_vae_ratio_t + k_sol_frame_trim;
  const int f1 = (std::min)(total_t * k_vae_ratio_t, (block + 1) * k_sol_block_tokens * k_vae_ratio_t);
  return (std::max)(0, f1 - f0);
}

int sol_block_frame_offset(int total_t, int block) {
  int sum = 0;
  for (int b = 0; b < block; ++b) sum += sol_block_frame_count(total_t, b);
  return sum;
}

struct SolSegmentPlan {
  bool valid = false;
  int max_blocks = 0;
  int overlap_blocks = 0;
  std::vector<std::pair<int, int>> segments;  // [start_block, end_block)
  std::size_t bytes = 0;                      // peak scratch for the largest segment
};

SolSegmentPlan plan_sol_segments(int t, int h_lat, int w_lat, DecodePrecision precision, int dec_layers,
                                 std::size_t limit) {
  SolSegmentPlan out;
  const int total_blocks = (t + k_sol_block_tokens - 1) / k_sol_block_tokens;
  if (total_blocks < 2) return out;
  const std::size_t static_b = static_weights_bytes(dec_layers);
  const std::size_t slot_b = layer_slot_bytes(precision);
  auto seg_bytes = [&](int tok) {
    return measure_sol_decode(make_decode_plan(tok, h_lat, w_lat, true), static_b, slot_b, dec_layers);
  };
  int max_blocks = 0;
  const int forced = sol_seg_force_blocks();
  if (forced > 0) {
    max_blocks = (std::min)(forced, total_blocks);
  } else {
    int lo = 1, hi = total_blocks - 1;
    while (lo <= hi) {
      const int mid = (lo + hi) / 2;
      const int tok = (std::min)(t, mid * k_sol_block_tokens);
      if (limit == 0 || seg_bytes(tok) <= limit) {
        max_blocks = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
  }
  if (max_blocks <= 0) return out;
  int overlap = sol_seg_overlap_blocks();
  if (overlap >= max_blocks) overlap = max_blocks - 1;
  if (max_blocks <= 1) overlap = 0;
  int start = 0;
  while (start < total_blocks) {
    const int end = (std::min)(start + max_blocks, total_blocks);
    out.segments.emplace_back(start, end);
    if (end >= total_blocks) break;
    int next = end - overlap;
    if (next <= start) next = start + 1;
    start = next;
  }
  if (out.segments.size() < 2) return out;
  std::size_t maxb = 0;
  for (const auto& [b0, b1] : out.segments) {
    const int tok = (std::min)(t, b1 * k_sol_block_tokens) - b0 * k_sol_block_tokens;
    if (tok <= 0) return out;
    const std::size_t bytes = seg_bytes(tok);
    if (forced == 0 && limit != 0 && bytes > limit) return out;
    maxb = (std::max)(maxb, bytes);
  }
  out.valid = true;
  out.max_blocks = max_blocks;
  out.overlap_blocks = overlap;
  out.bytes = maxb;
  return out;
}
#endif

std::size_t measure_decode(const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes, bool resident,
                           DecodePrecision precision, bool need_f32, int layers) {
  nn::Ctx c = nn::Ctx::measure();
  const PersistentDecode pers =
      carve_persistent(c, p, static_bytes, slot_bytes, resident,
                       precision == DecodePrecision::int8_bf16 || precision == DecodePrecision::bf16 ||
                           precision == DecodePrecision::fp16,
                       layers, precision == DecodePrecision::bf16);
  DecodeTap dummy_tap;
  auto measure_emit = [&] {
    auto emit_scope = c.scope();
    c.alloc<std::uint8_t>(k_clip_length * p.H, p.W * k_rgb_channels);
    if (need_f32) c.alloc<float>(k_clip_length * p.H, p.W * k_rgb_channels);
  };
  auto run_vit = [&] {
    run_vit_batch(c, nullptr, nullptr, precision, 0, pers, static_bytes, slot_bytes, p.B_max, p.ff_slice, p.attn_batch,
                  p.T_chunk, p.th_lat, p.tw_lat, !p.single_tile, p.kept_max, nullptr,
                  p.single_tile ? &dummy_tap : nullptr, layers);
  };
  if (!p.single_tile && p.blend_per_batch) {
    auto blend_scope = c.scope();
    carve_blend_buffers(c, p);
    run_vit();
    measure_emit();
  } else {
    run_vit();
    if (!p.single_tile) { auto blend_scope = c.scope(); carve_blend_buffers(c, p); measure_emit(); }
  }
  return c.total_bytes();
}

struct DecodeChoice {
  DecodePlan plan;
  bool resident = true;
  std::size_t bytes = 0;
};

std::size_t usable_decode_budget(std::size_t vram_budget, std::size_t owned_bytes = 0) noexcept {
  (void)owned_bytes;
  if (vram_budget == 0) return 0;
  // Deterministic budget from the configured --vram-budget only. Consulting live
  // cudaMemGetInfo here made the decode-plan choice flip on a few KiB of free-memory
  // jitter (e.g. a slightly larger kernel module), silently dropping into the broken
  // non-resident streaming path and producing corrupted output.
  return vram::budget_from_raw(vram::sat_sub(vram_budget, vram::k_ctx_overhead_bytes));
}

DecodeChoice select_decode_choice(int t, int h_lat, int w_lat, std::size_t static_bytes, std::size_t slot_bytes,
                                  DecodePrecision precision, std::size_t limit_bytes, bool need_f32,
                                  int dec_layers = k_dec_layers) {
  const bool is_int4 = (precision == DecodePrecision::int4);
  const DecodePlan full = make_decode_plan(t, h_lat, w_lat, false, k_max_tile_batch, k_ff_tile_slice);
  const std::size_t full_bytes = measure_decode(full, static_bytes, slot_bytes, true, precision, need_f32, dec_layers);
  if (std::getenv("TELA_VAE_DEBUG")) {
    std::printf("[vae-plan] limit=%.1fMiB full_resident=%.1fMiB\n", double(limit_bytes) / (1024.0 * 1024.0),
                double(full_bytes) / (1024.0 * 1024.0));
    std::fflush(stdout);
  }
  if (limit_bytes == 0 || full_bytes <= limit_bytes) return {full, true, full_bytes};

  const std::size_t cap_bytes = limit_bytes;
  std::vector<DecodeChoice> choices;
  std::vector<vram::Option> opts;
  auto add_cfg = [&](bool resident, int b_lim, int ff_lim, bool blend_per_batch) {
    const DecodePlan p = make_decode_plan(t, h_lat, w_lat, false, b_lim, ff_lim, blend_per_batch);
    const std::size_t bytes = measure_decode(p, static_bytes, slot_bytes, resident, precision, need_f32, dec_layers);
    opts.push_back({.workspace_bytes = bytes, .extra_ms = double(opts.size())});
    choices.push_back({p, resident, bytes});
  };
  for (int b_cand : {full.B_max, 8, 4}) {
    if (b_cand > full.B_max) continue;
    add_cfg(true, b_cand, k_ff_tile_slice, false);
  }
  for (int b_cand : {full.B_max, 8, 4, 2, 1}) {
    if (b_cand > full.B_max) continue;
    const int ff_lim = (!is_int4 && b_cand > 4) ? 4 : k_ff_tile_slice;
    add_cfg(false, b_cand, ff_lim, false);
    if (ff_lim > 4) add_cfg(false, b_cand, 4, false);
  }
  if (full.total_tiles > 1) {
    for (int b_cand : {2, 1}) {
      if (b_cand > full.B_max) continue;
      add_cfg(false, b_cand, 1, true);
    }
  } else {
    add_cfg(false, 1, 1, false);
  }
  const vram::Pick picked = vram::pick(cap_bytes, {}, opts, 22.0, 1.0);
  const std::size_t pi = picked.index >= 0 ? std::size_t(picked.index) : (choices.size() - 1);
  if (std::getenv("TELA_VAE_DEBUG")) {
    std::printf("[vae-plan] picked=%zu resident=%d bytes=%.1fMiB\n", pi, int(choices[pi].resident),
                double(choices[pi].bytes) / (1024.0 * 1024.0));
    std::fflush(stdout);
  }
  return choices[pi];
}

class D2hStager {
 public:
  explicit D2hStager(std::byte* pinned_base) : base_(pinned_base) {
    for (auto& slot : slots_) slot.ev = gpu::Event::create();
  }
  D2hStager(const D2hStager&) = delete;
  D2hStager& operator=(const D2hStager&) = delete;

  void copy_async(std::uint8_t* dst, const std::uint8_t* dev_src, std::size_t bytes, cudaStream_t stream) {
    if (bytes > k_half_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
      return;
    }
    flush(slot_);
    std::byte* stage = base_ + std::size_t(slot_) * k_half_bytes;
    CUDA_CHECK(cudaMemcpyAsync(stage, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
    slots_[slot_].ev.record(stream);
    slots_[slot_].dst = dst;
    slots_[slot_].src = stage;
    slots_[slot_].bytes = bytes;
    slots_[slot_].active = true;
    slot_ ^= 1;
  }

  void flush_all() { flush(0); flush(1); }

 private:
  static constexpr std::size_t k_half_bytes = k_pinned_io_bytes / 2;
  struct Pending {
    gpu::Event ev{};
    std::uint8_t* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t bytes = 0;
    bool active = false;
  };
  void flush(int idx) {
    if (!slots_[idx].active) return;
    slots_[idx].ev.sync();
    std::memcpy(slots_[idx].dst, slots_[idx].src, slots_[idx].bytes);
    slots_[idx].active = false;
  }
  std::byte* base_ = nullptr;
  Pending slots_[2];
  int slot_ = 0;
};

struct DecodeChunkState {
  const DecodePlan& p;
  const PersistentDecode& pers;
  Ring* ring = nullptr;
  const gpu::Event* layer_ready = nullptr;
  D2hStager& stager;
  std::vector<std::uint8_t>& out_u8;
  std::vector<float>* frames_f32 = nullptr;
  int out_f = 0;
  std::vector<float> lat_stage{};
  bool has_prev_overlap = false;
  int pass_idx = 0, write_pos = 0, prev_overlap_frames = 0;

  void ensure_out_u8() {
    if (!out_u8.empty()) return;
    const std::size_t n = std::size_t(out_f) * p.H * p.W * k_rgb_channels;
    out_u8.resize(n);
    if (frames_f32) frames_f32->resize(n);
  }
};

void emit_decode_frames(nn::Ctx& c, DecodeChunkState& st, const __half* dev_frames, int n_frames) {
  const int copy_f = std::min(n_frames, std::max(0, st.out_f - st.write_pos));
  if (copy_f <= 0) return;
  auto emit_scope = c.scope();
  auto dev_out_u8 = c.alloc<std::uint8_t>(copy_f * st.p.H, st.p.W * k_rgb_channels);
  auto dev_out_f32 = st.frames_f32 ? c.alloc<float>(copy_f * st.p.H, st.p.W * k_rgb_channels) : nn::Tensor<float>{};
  launch_finalize_frames(dev_frames, copy_f, st.p.H, st.p.W, dev_out_u8.data, dev_out_f32.data, c.stream);
  st.ensure_out_u8();
  const std::size_t byte_off = std::size_t(st.write_pos) * st.p.H * st.p.W * k_rgb_channels;
  st.stager.copy_async(st.out_u8.data() + byte_off, dev_out_u8.data, dev_out_u8.bytes(), c.stream);
  if (st.frames_f32) {
    CUDA_CHECK(cudaMemcpyAsync(st.frames_f32->data() + byte_off, dev_out_f32.data, dev_out_f32.bytes(),
                               cudaMemcpyDeviceToHost, c.stream));
  }
  st.write_pos += copy_f;
}

}

void blend_tiles_2d(const Tiles& ty, const Tiles& tx, int th, int tw, int H, int W, int fc,
                    __half* canvas, __half* left, __half*& strip, __half*& new_strip,
                    int& out_y, int& out_x, __half* tiles_px, int first_tile, int batch_tiles,
                    cudaStream_t stream) {
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  const std::size_t tile_elems = std::size_t(fc) * th * tw;
  for (int bi = 0; bi < batch_tiles; ++bi) {
    const int t_idx = first_tile + bi, i = t_idx / nx, j = t_idx % nx;
    if (j == 0) out_x = 0;
    const int oy_prev = i > 0 ? ty.overlap[i - 1] : 0, oy_next = i < ny - 1 ? ty.overlap[i] : 0;
    const int ox_prev = j > 0 ? tx.overlap[j - 1] : 0, ox_next = j < nx - 1 ? tx.overlap[j] : 0;
    const int keep_h = th - oy_next, keep_w = tw - ox_next;
    __half* tile = tiles_px + std::size_t(bi) * tile_elems;
    if (i > 0) launch_blend_strip_y(strip, tile, fc, th, tw, oy_prev, W, tx.start[j], stream);
    if (j > 0) launch_blend_left_x(left, tile, fc, th, tw, ox_prev, stream);
    if (j < nx - 1) launch_copy_rect(tile, th, tw, 0, keep_w, left, th, ox_next, 0, 0, fc, th, ox_next, stream);
    if (i < ny - 1)
      launch_copy_rect(tile, th, tw, keep_h, 0, new_strip, oy_next, W, 0, out_x, fc, oy_next, keep_w, stream);
    launch_copy_rect(tile, th, tw, 0, 0, canvas, H, W, out_y, out_x, fc, keep_h, keep_w, stream);
    out_x += keep_w;
    if (j == nx - 1) { std::swap(strip, new_strip); out_y += keep_h; }
  }
}

struct Decoder::Impl {
  DecodePrecision precision = DecodePrecision::int8;
  std::size_t vram_budget_bytes = 0;
  std::size_t static_bytes = static_weights_bytes(), slot_bytes = 0;
  std::array<float, k_latent_channels> latents_mean{}, latents_std{};
  std::unique_ptr<Pinned> static_buf;
  LayerTable layers;
  mutable std::unique_ptr<Pinned> pinned_io;
  mutable PinnedUploader uploader;
  // Transformer layer count: 36 for the standard VAE, 24 for the Sol variant
  // (identical per-block structure, just fewer blocks - measured from the
  // checkpoint's decoder.blocks.* prefix count).
  int dec_layers = k_dec_layers;

  explicit Impl(int threads = PinnedUploader::k_default_threads)
      : uploader("vae_dec_uploader", k_upload_slot_bytes, threads) {}

  void ensure_gpu_ready(bool resident) {
    const std::size_t headroom = os::host_pin_headroom_bytes();
    if (!pinned_io) pinned_io = try_pin(k_pinned_io_bytes, headroom);
    if (!resident) (void)layers.pin(headroom, "vae_dec_pin");
  }

  void upload_decode_inputs(const DecodePlan& p, const PersistentDecode& pers, bool resident, gpu::Stream& copy_stream,
                            gpu::Event& start_ev, std::vector<gpu::Event>& layer_ready,
                            cudaStream_t stream) const {
    uploader.upload(pers.dev_static, static_buf->data(), static_bytes, stream);
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_mean, latents_mean.data(), k_latent_channels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_std, latents_std.data(), k_latent_channels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    std::vector<int> tile_yx_host(std::size_t(p.total_tiles) * 2);
    for (int ti = 0; ti < p.ny; ++ti)
      for (int tj = 0; tj < p.nx; ++tj) {
        tile_yx_host[(ti * p.nx + tj) * 2] = p.ty.start[ti] / k_vae_ratio;
        tile_yx_host[(ti * p.nx + tj) * 2 + 1] = p.tx.start[tj] / k_vae_ratio;
      }
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_tile_yx, tile_yx_host.data(), tile_yx_host.size() * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    if (!resident) return;
    copy_stream = gpu::Stream::create(true, true);
    start_ev = gpu::Event::create();
    start_ev.record(stream);
    start_ev.wait_on(copy_stream);
    for (int l = 0; l < dec_layers; ++l) {
      layer_ready[l] = gpu::Event::create();
      uploader.upload(pers.dev_layers + std::size_t(l) * slot_bytes, layers.source(l), copy_stream);
      layer_ready[l].record(copy_stream);
    }
  }

  void emit_chunk_temporal(nn::Ctx& c, DecodeChunkState& st, int ch, const __half* canvas, int part0_len,
                           int part1_len) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    const std::size_t frame_elems = std::size_t(k_rgb_channels) * p.H * p.W;
    if (p.still) { emit_decode_frames(c, st, canvas, 1); return; }
    if (part0_len > 0) {
      if (st.has_prev_overlap) {
        launch_blend_temporal(pers.dev_prev_overlap, const_cast<__half*>(canvas),
                              std::min({st.prev_overlap_frames, part0_len, frame_overlap()}), int(frame_elems),
                              c.stream);
        st.has_prev_overlap = false;
      }
      emit_decode_frames(c, st, canvas, part0_len);
    }
    if (part1_len > 0) {
      CUDA_CHECK(cudaMemcpyAsync(pers.dev_prev_overlap, canvas + std::size_t(part0_len) * frame_elems,
                                 std::size_t(part1_len) * frame_elems * sizeof(__half), cudaMemcpyDeviceToDevice,
                                 c.stream));
      st.has_prev_overlap = true;
      st.prev_overlap_frames = part1_len;
    }
    if (ch == p.num_chunks - 1 && st.has_prev_overlap) {
      emit_decode_frames(c, st, pers.dev_prev_overlap, st.prev_overlap_frames);
      st.has_prev_overlap = false;
    }
  }

  void run_whole_decode(nn::Ctx& c, DecodeChunkState& st, const float* latent, int t, int h_lat, int w_lat) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    const int F = t * k_vae_ratio_t;
    const std::size_t lat_hw = std::size_t(h_lat) * w_lat;

    std::vector<float> lat_stage(std::size_t(k_latent_channels) * t * lat_hw);
    for (int c = 0; c < k_latent_channels; ++c)
      std::memcpy(lat_stage.data() + std::size_t(c) * t * lat_hw,
                  latent + std::size_t(c) * t * lat_hw, t * lat_hw * sizeof(float));
    uploader.upload(pers.dev_latent, lat_stage.data(), lat_stage.size() * sizeof(float), c.stream);
    int tile_yx[2] = {0, 0};
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_tile_yx, tile_yx, sizeof(tile_yx), cudaMemcpyHostToDevice, c.stream));
    std::vector<int> kept(F);
    for (int f = 0; f < F; ++f) kept[f] = f;
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_kept, kept.data(), kept.size() * sizeof(int),
                               cudaMemcpyHostToDevice, c.stream));

    launch_denorm_pack_tiles(pers.dev_latent, pers.dev_mean, pers.dev_std, pers.dev_tile_yx, 1, t, 0, t,
                             h_lat, w_lat, p.th_lat, p.tw_lat, pers.dev_z, c.stream);
    run_vit_batch(c, nullptr, nullptr, precision, 0, pers, static_bytes, slot_bytes, 1, 1, 1, t, p.th_lat, p.tw_lat,
                  false, F, pers.dev_tiles_px, nullptr, dec_layers);

    st.ensure_out_u8();
    auto out_scope = c.scope();
    auto tmp_u8 = c.alloc<std::uint8_t>(F, p.H * p.W * k_rgb_channels);
    auto tmp_f32 = st.frames_f32 ? c.alloc<float>(F, p.H * p.W * k_rgb_channels) : nn::Tensor<float>{};
    launch_finalize_frames(pers.dev_tiles_px, F, p.H, p.W, tmp_u8.data, tmp_f32.data, c.stream);
    st.stager.copy_async(st.out_u8.data(), tmp_u8.data, tmp_u8.bytes(), c.stream);
    if (st.frames_f32)
      CUDA_CHECK(cudaMemcpyAsync(st.frames_f32->data(), tmp_f32.data, tmp_f32.bytes(),
                                 cudaMemcpyDeviceToHost, c.stream));
  }

  void run_decode_chunk(nn::Ctx& c, DecodeChunkState& st, int ch, const float* latent, int t, int h_lat,
                        int w_lat) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    int kept_host[32], kept_count = 0, t0_lat = 0, ct = p.T_chunk, part0_len = 1, part1_len = 0;
    if (p.still) {
      kept_host[kept_count++] = k_frame_pre_padding;
    } else {
      const ChunkFrames cf = chunk_frames(ch, p.z_t);
      t0_lat = cf.t0_lat;
      ct = cf.t1_lat - cf.t0_lat;
      part0_len = cf.part0;
      part1_len = cf.part1;
      for (int k = 0; k < cf.part0; ++k) kept_host[kept_count++] = k_frame_pre_padding + k;
      for (int k = 0; k < cf.part1; ++k) kept_host[kept_count++] = k_chunk_dec + k_frame_pre_padding + k;
    }

    const std::size_t lat_hw = std::size_t(h_lat) * w_lat;
    const int t_start = std::min(t0_lat, t - 1), t_slice = std::min(ct, t - t_start);
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_kept, kept_host, std::size_t(kept_count) * sizeof(int),
                               cudaMemcpyHostToDevice, c.stream));
    // Decode every chunk on the native k_tokens_chunk_size-token window; partial tail chunks
    // are zero-padded so the temporal RoPE positions match the trained 5-token clip layout.
    const int T_dec = (!p.still && token_overlap() == 0) ? p.T_chunk : t_slice;
    const std::size_t slice_elems = std::size_t(t_slice) * lat_hw;
    const std::size_t dec_elems = std::size_t(T_dec) * lat_hw;
    st.lat_stage.resize(std::size_t(k_latent_channels) * dec_elems);
    for (int ch_c = 0; ch_c < k_latent_channels; ++ch_c) {
      float* dst = st.lat_stage.data() + std::size_t(ch_c) * dec_elems;
      std::memcpy(dst, latent + (std::size_t(ch_c) * t + t_start) * lat_hw, slice_elems * sizeof(float));
      if (dec_elems > slice_elems) std::memset(dst + slice_elems, 0, (dec_elems - slice_elems) * sizeof(float));
    }
    uploader.upload(pers.dev_latent, st.lat_stage.data(), st.lat_stage.size() * sizeof(float), c.stream);

    const std::size_t tile_px_elems = std::size_t(kept_count) * k_rgb_channels * p.th * p.tw;
    auto blend_scope = c.scope();
    BlendBuffers bb = p.blend_per_batch ? carve_blend_buffers(c, p) : BlendBuffers{};
    __half *strip = bb.strip_a.data, *new_strip = bb.strip_b.data;
    int out_y = 0, out_x = 0;
    for (int tg = 0; tg < p.total_tiles; tg += p.B_max, ++st.pass_idx) {
      const int B = std::min(p.B_max, p.total_tiles - tg);
      launch_denorm_pack_tiles(pers.dev_latent, pers.dev_mean, pers.dev_std, pers.dev_tile_yx + tg * 2, B, T_dec, 0,
                               T_dec, h_lat, w_lat, p.th_lat, p.tw_lat, pers.dev_z, c.stream);
      __half* tile_out = pers.dev_tiles_px + (p.blend_per_batch ? 0 : std::size_t(tg) * tile_px_elems);
      run_vit_batch(c, st.ring, st.layer_ready, precision, st.pass_idx, pers, static_bytes, slot_bytes, B, p.ff_slice,
                    p.attn_batch, T_dec, p.th_lat, p.tw_lat, true, kept_count, tile_out, nullptr, dec_layers);
      if (p.blend_per_batch)
        blend_tiles_2d(p.ty, p.tx, p.th, p.tw, p.H, p.W, kept_count * k_rgb_channels, bb.canvas.data, bb.left.data,
                       strip, new_strip, out_y, out_x, tile_out, tg, B, c.stream);
    }
    if (ch == 0) st.ensure_out_u8();
    if (!p.blend_per_batch) {
      bb = carve_blend_buffers(c, p);
      strip = bb.strip_a.data;
      new_strip = bb.strip_b.data;
      blend_tiles_2d(p.ty, p.tx, p.th, p.tw, p.H, p.W, kept_count * k_rgb_channels, bb.canvas.data, bb.left.data,
                     strip, new_strip, out_y, out_x, pers.dev_tiles_px, 0, p.total_tiles, c.stream);
    }
    emit_chunk_temporal(c, st, ch, bb.canvas.data, part0_len, part1_len);
  }

  bool populate_host(const std::filesystem::path& checkpoint, DecodePrecision prec,
                     const std::atomic<bool>* cancel, const std::filesystem::path& spill_dir) {
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (cancelled()) return false;
    precision = prec;
    const bool is_int4 = (precision == DecodePrecision::int4);
    // Layer count from the checkpoint: 36 for the standard VAE, 24 for the Sol
    // variant (identical per-block structure, fewer blocks - ~33% less decode
    // compute). Count the decoder.blocks.* prefix directly from the header.
    dec_layers = Decoder::checkpoint_layers(checkpoint);
    if (std::getenv("TELA_VAE_DEBUG"))
      std::printf("[vae] layers=%d\n", dec_layers), std::fflush(stdout);
    static_bytes = static_weights_bytes(dec_layers);
    slot_bytes = layer_slot_bytes(precision);
    static_buf = Pinned::unpinned(static_bytes);
    layers = LayerTable::open(slot_bytes, dec_layers, spill_dir);

    const Safetensors st(checkpoint);
    std::vector<HostCopy> batch;
    batch.reserve(96);
    queue_or_convert(st, "latents_mean", {k_latent_channels}, latents_mean.data(), batch);
    queue_or_convert(st, "latents_std", {k_latent_channels}, latents_std.data(), batch);

    Bump sb = Bump::over(static_buf->data(), static_bytes);
    const StaticWeights sw = carve_video_static(sb, dec_layers);
    queue_or_convert(st, "post_quant_conv.weight", {k_latent_channels, k_latent_channels, 1, 1, 1}, sw.post_q_w, batch);
    queue_or_convert(st, "post_quant_conv.bias", {k_latent_channels}, sw.post_q_b, batch);
    std::vector<float> tmp_emb(std::size_t(k_dec_dim) * k_latent_channels);
    queue_or_convert(st, "decoder.x_embedder.weight", {k_dec_dim, k_latent_channels}, tmp_emb.data(), batch);
    queue_or_convert(st, "decoder.x_embedder.bias", {k_dec_dim}, sw.x_emb_b, batch);
    queue_or_convert(st, "decoder.register_tokens", {1, k_dec_reg_tokens, k_dec_dim}, sw.reg_tokens, batch);
    queue_or_convert(st, "decoder.norm_out.weight", {k_dec_dim}, sw.norm_out_w, batch);
    queue_or_convert(st, "decoder.norm_out.bias", {k_dec_dim}, sw.norm_out_b, batch);
    queue_or_convert(st, "decoder.proj_out.weight", {k_dec_proj_out_dim, k_dec_dim}, sw.proj_out_w, batch);
    queue_or_convert(st, "decoder.proj_out.bias", {k_dec_proj_out_dim}, sw.proj_out_b, batch);
    if (!batch.empty()) {
      uploader.read_host_batch(batch);
      batch.clear();
    }
    for (int ch = 0; ch < k_dec_dim; ++ch)
      for (int c = 0; c < k_latent_channels; ++c)
        sw.x_emb_w[std::size_t(c) * k_dec_dim + ch] = tmp_emb[std::size_t(ch) * k_latent_channels + c];

    std::unique_ptr<W4WeightConverter> w4_conv;
    if (is_int4) w4_conv = std::make_unique<W4WeightConverter>();

    for (int l = 0; l < dec_layers; ++l) {
      if (cancelled()) return false;
      // Sol variant names its blocks decoder.blocks.N; the standard VAE uses
      // decoder.transformer_blocks.N (same per-block structure either way).
      const std::string p = st.has("decoder.blocks." + std::to_string(l) + ".norm1.weight")
                                ? "decoder.blocks." + std::to_string(l)
                                : "decoder.transformer_blocks." + std::to_string(l);
      queue_or_convert(st, p + ".norm1.weight", {k_dec_dim}, sw.norm1 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".norm2.weight", {k_dec_dim}, sw.norm2 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".scale1", {k_dec_dim}, sw.scale1 + std::size_t(l) * k_dec_dim, batch);
      queue_or_convert(st, p + ".scale2", {k_dec_dim}, sw.scale2 + std::size_t(l) * k_dec_dim, batch);

      Bump lb = Bump::over(layers.stage(l), slot_bytes);
      const Layer lw = Layer::carve(lb, precision);
      auto load_lin = [&](const char* sub, const nn::Linear& lin) {
        const linear::Weight& w = lin.w;
        const std::string key = p + sub;
        if (precision == DecodePrecision::fp16) {
          queue_or_convert(st, key + ".bias", {w.rows},
                           reinterpret_cast<__half*>(const_cast<__nv_bfloat16*>(w.bias)), batch);
        } else {
          queue_or_convert(st, key + ".bias", {w.rows}, const_cast<__nv_bfloat16*>(w.bias), batch);
        }
        if (w4_conv) {
          w4_conv->load(st, key, w, uploader);
        } else if (precision == DecodePrecision::bf16) {
          queue_or_convert(st, key + ".weight", {w.rows, w.cols}, static_cast<__nv_bfloat16*>(w.codes), batch);
        } else if (precision == DecodePrecision::fp16) {
          queue_or_convert(st, key + ".weight", {w.rows, w.cols}, reinterpret_cast<__half*>(w.codes), batch);
        } else {
          const TensorView& wv = expect_tensor(st, key + ".weight", Dtype::i8, {w.rows, w.cols});
          const TensorView& sv = expect_scale_float(st, key + ".weight_scale", w.rows);
          batch.push_back({w.codes, st.slice(wv)});
          if (sv.dtype == Dtype::f32) batch.push_back({w.scale, st.slice(sv)});
          else read_into(st, key + ".weight_scale", w.scale, static_cast<std::size_t>(w.rows));
        }
      };
      load_lin(".attn.to_qkv", lw.qkv);
      load_lin(".attn.to_out", lw.out);
      load_lin(".ff.w1", lw.w1);
      load_lin(".ff.w2", lw.w2);
      if (!batch.empty() && (layers.spilled() || (l + 1) % 4 == 0 || l + 1 == dec_layers)) {
        uploader.read_host_batch(batch);
        batch.clear();
      }
      layers.commit(l);
    }
    st.advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
    return !cancelled();
  }
};

Decoder::Decoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

std::unique_ptr<Decoder> Decoder::load(const std::filesystem::path& checkpoint, DecodePrecision precision, int threads,
                                       const std::atomic<bool>* cancel, const std::filesystem::path& spill_dir) {
  if (cancel && precision == DecodePrecision::int4)
    throw std::invalid_argument("vae::Decoder::load: int4 conversion requires GPU");
  auto impl = std::make_unique<Impl>(threads > 0 ? threads : PinnedUploader::k_default_threads);
  if (!impl->populate_host(checkpoint, precision, cancel, spill_dir)) return nullptr;
  return std::unique_ptr<Decoder>(new Decoder(std::move(impl)));
}

Decoder::~Decoder() = default;

void Decoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }
void Decoder::release_gpu() const noexcept {
  impl_->uploader.release_gpu();
  impl_->pinned_io.reset();
}

bool Decoder::is_float_checkpoint(const Safetensors& st) noexcept {
  // Standard 36-layer VAE checkpoints use decoder.transformer_blocks.*;
  // the 24-layer SolVAE checkpoints use decoder.blocks.*. Both layouts share
  // the same per-block tensors, so probe either key before rejecting auto-detect.
  constexpr std::string_view k_probe_keys[] = {
      "decoder.transformer_blocks.0.attn.to_qkv.weight",
      "decoder.blocks.0.attn.to_qkv.weight",
  };
  for (const std::string_view key : k_probe_keys) {
    if (!st.has(key)) continue;
    const Dtype dt = st.at(key).dtype;
    return dt == Dtype::f16 || dt == Dtype::bf16 || dt == Dtype::f32;
  }
  return false;
}

int Decoder::output_frames(int latent_t) {
  if (latent_t <= 0) throw std::invalid_argument("vae decoder: latent_t must be positive");
  if (latent_t == 1) return 1;
  if (token_overlap() == 0) {
    const int full = latent_t / k_tokens_chunk_size, rem = latent_t % k_tokens_chunk_size;
    return full * k_clip_length + (rem > 0 ? rem * k_vae_ratio_t - k_frame_pre_padding : 0);
  }
  const auto [pad, num_chunks] = decode_temporal_chunks(latent_t);
  const int z_len = latent_t + pad;
  int total = 0, final_overlap = 0;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const ChunkFrames cf = chunk_frames(ch, z_len);
    total += cf.part0;
    final_overlap = cf.part1;
  }
  return total + final_overlap - decode_temporal_pad_frames(z_len, pad);
}

int Decoder::output_frames_for(int latent_t) const {
  const DecodeOverlapGuard overlap_guard(impl_->dec_layers);
  if (vae_sol_decode() && impl_->dec_layers == k_sol_layers) return sol_output_frames(latent_t);
  return output_frames(latent_t);
}

int Decoder::checkpoint_layers(const std::filesystem::path& checkpoint) {
  const Safetensors probe(checkpoint);
  int found = 0;
  for (const std::string& name : probe.names()) {
    if (name.size() > 15 && name.compare(0, 15, "decoder.blocks.") == 0) {
      const std::size_t dot = name.find('.', 15);
      if (dot != std::string::npos) found = (std::max)(found, std::atoi(name.c_str() + 15));
    }
  }
  return found > 0 ? found + 1 : k_dec_layers;
}

std::size_t Decoder::host_bytes(DecodePrecision precision, int dec_layers) noexcept {
  const bool is_int4 = (precision == DecodePrecision::int4);
  return static_weights_bytes(dec_layers) + LayerTable::ram_bytes(layer_slot_bytes(precision), dec_layers);
}

std::size_t Decoder::scratch_bytes(int t, int h, int w, DecodePrecision precision, std::size_t vram_budget, int dec_layers) {
  const DecodeOverlapGuard overlap_guard(dec_layers);
#if defined(TELA_HAVE_VAE_FA2SM70)
  if (vae_sol_decode() && dec_layers == k_sol_layers) {
    const DecodePlan p = make_decode_plan(t, h, w, true);
    const std::size_t sol_bytes =
        measure_sol_decode(p, static_weights_bytes(dec_layers), layer_slot_bytes(precision), dec_layers);
    const std::size_t limit = usable_decode_budget(vram_budget);
    const bool forced_seg = sol_seg_force_blocks() > 0;
    if (!forced_seg && (limit == 0 || sol_bytes <= limit)) {
      if (std::getenv("TELA_VAE_DEBUG")) {
        std::printf("[vae-plan] sol=%.1fMiB limit=%.1fMiB\n", double(sol_bytes) / (1024.0 * 1024.0),
                    double(limit) / (1024.0 * 1024.0));
        std::fflush(stdout);
      }
      return sol_bytes;
    }
    if (sol_seg_decode_enabled()) {
      const SolSegmentPlan sp = plan_sol_segments(t, h, w, precision, dec_layers, limit);
      if (sp.valid && (forced_seg || limit == 0 || sp.bytes <= limit)) {
        if (std::getenv("TELA_VAE_DEBUG")) {
          std::printf("[vae-plan] sol=%.1fMiB sol_seg=%.1fMiB segments=%zu max_blocks=%d overlap_blocks=%d limit=%.1fMiB\n",
                      double(sol_bytes) / (1024.0 * 1024.0), double(sp.bytes) / (1024.0 * 1024.0),
                      sp.segments.size(), sp.max_blocks, sp.overlap_blocks, double(limit) / (1024.0 * 1024.0));
          std::fflush(stdout);
        }
        return sp.bytes;
      }
    }
    if (std::getenv("TELA_VAE_DEBUG")) {
      std::printf("[vae-plan] sol=%.1fMiB limit=%.1fMiB\n", double(sol_bytes) / (1024.0 * 1024.0),
                  double(limit) / (1024.0 * 1024.0));
      std::fflush(stdout);
    }
  }
#endif
  if (const char* force = std::getenv("TELA_VAE_FORCE_PLAN")) {
    int res = 1, b = 0;
    if (std::sscanf(force, "%d:%d", &res, &b) == 2) {
      const DecodePlan fp = make_decode_plan(t, h, w, false, b > 0 ? b : k_max_tile_batch, k_ff_tile_slice, false);
      return measure_decode(fp, static_weights_bytes(dec_layers), layer_slot_bytes(precision), res != 0, precision,
                            false, dec_layers);
    }
  }
  return select_decode_choice(t, h, w, static_weights_bytes(dec_layers), layer_slot_bytes(precision), precision, usable_decode_budget(vram_budget), false, dec_layers)
      .bytes;
}
std::size_t Decoder::scratch_bytes(int t, int h, int w) const {
  return Decoder::scratch_bytes(t, h, w, impl_->precision, impl_->vram_budget_bytes, impl_->dec_layers);
}

DecodeTap Decoder::decode_tile(const float* post_quant_z, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream) const {
  const DecodeOverlapGuard overlap_guard(impl_->dec_layers);
  const DecodePlan p = make_decode_plan(t, h, w, true);
  const std::size_t limit_bytes =
      impl_->vram_budget_bytes > 0 ? std::min(usable_decode_budget(impl_->vram_budget_bytes, scratch_bytes), scratch_bytes) : scratch_bytes;
  const bool resident =
      limit_bytes >= measure_decode(p, impl_->static_bytes, impl_->slot_bytes, true, impl_->precision, false, impl_->dec_layers);
  impl_->ensure_gpu_ready(resident);
  Pinned::UnpinGuard unpin_guard(!resident ? impl_->layers.ram() : nullptr);
  gpu::StreamSyncGuard stream_guard{stream};
  PinnedUploader::DrainGuard drain_guard(impl_->uploader);
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  const PersistentDecode pers = carve_persistent(c, p, impl_->static_bytes, impl_->slot_bytes, resident,
                                                 impl_->precision == DecodePrecision::int8_bf16 ||
                                                     impl_->precision == DecodePrecision::bf16 ||
                                                     impl_->precision == DecodePrecision::fp16,
                                                 impl_->dec_layers, impl_->precision == DecodePrecision::bf16);

  impl_->uploader.upload(pers.dev_static, impl_->static_buf->data(), impl_->static_bytes, stream);
  if (resident) {
    for (int l = 0; l < impl_->dec_layers; ++l)
      impl_->uploader.upload(pers.dev_layers + std::size_t(l) * impl_->slot_bytes, impl_->layers.source(l), stream);
  }
  const std::size_t z_bytes = std::size_t(k_latent_channels) * t * h * w * sizeof(float);
  impl_->uploader.upload(pers.dev_z, post_quant_z, z_bytes, stream);

  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (!resident) {
    ring_pieces = impl_->layers.pieces(1);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream, &impl_->uploader);
  }
  DecodeTap tap;
  run_vit_batch(c, ring.get(), nullptr, impl_->precision, 0, pers, impl_->static_bytes, impl_->slot_bytes, 1, 1, 1, t, h,
                w, false, 0, nullptr, &tap, impl_->dec_layers);
  impl_->uploader.drain();
  stream_guard.dismiss();
  return tap;
}

std::vector<std::uint8_t> Decoder::decode(const float* latent, int t, int h_lat, int w_lat, void* scratch,
                                          std::size_t scratch_bytes, cudaStream_t stream,
                                          std::vector<float>* frames_f32) const {
  const DecodeOverlapGuard overlap_guard(impl_->dec_layers);
  const bool need_f32 = (frames_f32 != nullptr);
  if (const char* dump = std::getenv("TELA_DUMP_LATENT")) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::size_t n = std::size_t(k_latent_channels) * t * h_lat * w_lat;
    FILE* f = std::fopen(dump, "wb");
    if (f) {
      std::fwrite(latent, sizeof(float), n, f);
      std::fclose(f);
      std::printf("[latent-dump] %s C=%d T=%d H=%d W=%d\n", dump, k_latent_channels, t, h_lat, w_lat);
      std::fflush(stdout);
    }
  }
  const std::size_t limit_bytes =
      impl_->vram_budget_bytes > 0 ? std::min(usable_decode_budget(impl_->vram_budget_bytes, scratch_bytes), scratch_bytes) : scratch_bytes;
#if defined(TELA_HAVE_VAE_FA2SM70)
  if (std::getenv("TELA_VAE_DEBUG")) {
    const char* sol_env = std::getenv("TELA_VAE_SOL");
    std::printf("[vae-dec] sol_env=%s sol_on=%d layers=%d expect=%d\n",
                sol_env ? sol_env : "(unset)", int(vae_sol_decode()), impl_->dec_layers, k_sol_layers);
    std::fflush(stdout);
  }
  bool use_sol = false;
  bool use_sol_seg = false;
  SolSegmentPlan seg_plan;
  if (vae_sol_decode() && impl_->dec_layers == k_sol_layers) {
    const std::size_t sol_bytes =
        measure_sol_decode(make_decode_plan(t, h_lat, w_lat, true), static_weights_bytes(impl_->dec_layers),
                           layer_slot_bytes(impl_->precision), impl_->dec_layers);
    const bool forced_seg = sol_seg_force_blocks() > 0;
    const std::size_t budget_limit =
        impl_->vram_budget_bytes > 0 ? usable_decode_budget(impl_->vram_budget_bytes, scratch_bytes) : 0;
    const std::size_t effective_limit =
        impl_->vram_budget_bytes > 0 ? (std::min)(budget_limit == 0 ? scratch_bytes : budget_limit, scratch_bytes)
                                     : scratch_bytes;
    if (!forced_seg && (effective_limit == 0 || sol_bytes <= effective_limit)) {
      use_sol = true;
    } else if (sol_seg_decode_enabled()) {
      seg_plan = plan_sol_segments(t, h_lat, w_lat, impl_->precision, impl_->dec_layers,
                                   impl_->vram_budget_bytes > 0 ? budget_limit : 0);
      if (seg_plan.valid &&
          (forced_seg || effective_limit == 0 || (seg_plan.bytes <= effective_limit && seg_plan.bytes <= scratch_bytes)))
        use_sol_seg = true;
    }
    if (std::getenv("TELA_VAE_DEBUG")) {
      if (use_sol_seg)
        std::printf("[vae-dec] sol_bytes=%.1fMiB limit=%.1fMiB use_sol=0 use_sol_seg=1 segments=%zu max_blocks=%d "
                    "overlap_blocks=%d seg_bytes=%.1fMiB\n",
                    double(sol_bytes) / (1024.0 * 1024.0), double(effective_limit) / (1024.0 * 1024.0),
                    seg_plan.segments.size(), seg_plan.max_blocks, seg_plan.overlap_blocks,
                    double(seg_plan.bytes) / (1024.0 * 1024.0));
      else
        std::printf("[vae-dec] sol_bytes=%.1fMiB limit=%.1fMiB use_sol=%d\n",
                    double(sol_bytes) / (1024.0 * 1024.0), double(effective_limit) / (1024.0 * 1024.0), int(use_sol));
      std::fflush(stdout);
    }
  }
  if (use_sol) {
    Pinned::UnpinGuard unpin_guard(nullptr);
    gpu::StreamSyncGuard stream_guard{stream};
    PinnedUploader::DrainGuard drain_guard(impl_->uploader);
    nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
    std::vector<std::uint8_t> out;
    const auto tr0 = std::chrono::steady_clock::now();
    run_sol_decode(c, carve_persistent(c, make_decode_plan(t, h_lat, w_lat, true), impl_->static_bytes,
                                       impl_->slot_bytes, true, false, impl_->dec_layers, false),
                   impl_->static_bytes, impl_->slot_bytes, latent, t, h_lat, w_lat, impl_->dec_layers,
                   reinterpret_cast<const float*>(impl_->static_buf->data()),
                   [this](int layer) { return impl_->layers.source(layer); },
                   impl_->latents_mean.data(), impl_->latents_std.data(),
                   impl_->uploader, out, frames_f32, impl_->precision, stream);
    const auto tr1 = std::chrono::steady_clock::now();
    impl_->uploader.drain();
    const auto tr2 = std::chrono::steady_clock::now();
    stream_guard.dismiss();
    gpu::sync_download(stream);
    const auto tr3 = std::chrono::steady_clock::now();
    if (std::getenv("TELA_VAE_SOL_PROFILE")) {
      const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      std::printf("[vae-sol-wall] run=%.1fms drain=%.1fms sync=%.1fms\n", ms(tr0, tr1), ms(tr1, tr2), ms(tr2, tr3));
      std::fflush(stdout);
    }
    return out;
  }
  if (use_sol_seg) {
    Pinned::UnpinGuard unpin_guard(nullptr);
    gpu::StreamSyncGuard stream_guard{stream};
    PinnedUploader::DrainGuard drain_guard(impl_->uploader);
    const int total_frames = sol_output_frames(t);
    const std::size_t frame_elems =
        std::size_t(k_rgb_channels) * h_lat * w_lat * k_vae_ratio * k_vae_ratio;
    std::vector<std::uint8_t> out;
    out.reserve(std::size_t(total_frames) * frame_elems);
    std::vector<float> out_f32;
    if (frames_f32) out_f32.reserve(std::size_t(total_frames) * frame_elems);
    std::vector<std::uint8_t> seg_out;
    std::vector<float> seg_f32;
    const int src_plane_rows = t * h_lat * w_lat;
    int prev_end_block = 0;
    int seg_index = 0;
    const auto wall_t0 = std::chrono::steady_clock::now();
    for (const auto& seg : seg_plan.segments) {
      const int b0 = seg.first, b1 = seg.second;
      const int tok0 = b0 * k_sol_block_tokens;
      const int t_seg = (std::min)(t, b1 * k_sol_block_tokens) - tok0;
      if (t_seg <= 0) throw std::runtime_error("vae sol decode: empty temporal segment");
      const int seg_frames = sol_block_frame_offset(t, b1) - sol_block_frame_offset(t, b0);
      const std::size_t dst_plane = std::size_t(t_seg) * h_lat * w_lat;
      std::vector<float> seg_lat(std::size_t(k_latent_channels) * dst_plane);
      for (int ch = 0; ch < k_latent_channels; ++ch)
        std::memcpy(seg_lat.data() + std::size_t(ch) * dst_plane,
                    latent + std::size_t(ch) * src_plane_rows + std::size_t(tok0) * h_lat * w_lat,
                    dst_plane * sizeof(float));
      if (frames_f32) seg_f32.assign(std::size_t(seg_frames) * frame_elems, 0.f);
      nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
      run_sol_decode(c, carve_persistent(c, make_decode_plan(t_seg, h_lat, w_lat, true), impl_->static_bytes,
                                         impl_->slot_bytes, true, false, impl_->dec_layers, false),
                     impl_->static_bytes, impl_->slot_bytes, seg_lat.data(), t_seg, h_lat, w_lat, impl_->dec_layers,
                     reinterpret_cast<const float*>(impl_->static_buf->data()),
                     [this](int layer) { return impl_->layers.source(layer); },
                     impl_->latents_mean.data(), impl_->latents_std.data(), impl_->uploader, seg_out,
                     frames_f32 ? &seg_f32 : nullptr, impl_->precision, stream);
      impl_->uploader.drain();
      gpu::sync_download(stream);
      if (seg_out.size() != std::size_t(seg_frames) * frame_elems)
        throw std::runtime_error("vae sol decode: segment frame size mismatch");
      if (frames_f32 && seg_f32.size() != std::size_t(seg_frames) * frame_elems)
        throw std::runtime_error("vae sol decode: segment f32 size mismatch");
      const int global_start = sol_block_frame_offset(t, b0);
      const int overlap_frames =
          (b0 > 0 && prev_end_block > b0) ? sol_block_frame_offset(t, prev_end_block) - global_start : 0;
      if (overlap_frames < 0 || overlap_frames > seg_frames)
        throw std::runtime_error("vae sol decode: invalid segment overlap");
      if (overlap_frames > 0) {
        const int out_frames = int(out.size() / frame_elems);
        if (global_start + overlap_frames > out_frames)
          throw std::runtime_error("vae sol decode: overlap exceeds output prefix");
        std::uint8_t* dst = out.data() + std::size_t(global_start) * frame_elems;
        const std::uint8_t* src = seg_out.data();
        for (int fi = 0; fi < overlap_frames; ++fi) {
          const double w = double(fi + 1) / double(overlap_frames + 1);
          const double wa = 1.0 - w;
          std::uint8_t* d = dst + std::size_t(fi) * frame_elems;
          const std::uint8_t* s = src + std::size_t(fi) * frame_elems;
          for (std::size_t j = 0; j < frame_elems; ++j)
            d[j] = static_cast<std::uint8_t>(std::lround(double(d[j]) * wa + double(s[j]) * w));
        }
        if (frames_f32) {
          float* fdst = out_f32.data() + std::size_t(global_start) * frame_elems;
          const float* fsrc = seg_f32.data();
          for (int fi = 0; fi < overlap_frames; ++fi) {
            const double w = double(fi + 1) / double(overlap_frames + 1);
            const double wa = 1.0 - w;
            float* d = fdst + std::size_t(fi) * frame_elems;
            const float* s = fsrc + std::size_t(fi) * frame_elems;
            for (std::size_t j = 0; j < frame_elems; ++j) d[j] = float(double(d[j]) * wa + double(s[j]) * w);
          }
        }
        out.insert(out.end(), seg_out.begin() + std::size_t(overlap_frames) * frame_elems, seg_out.end());
        if (frames_f32)
          out_f32.insert(out_f32.end(), seg_f32.begin() + std::size_t(overlap_frames) * frame_elems, seg_f32.end());
      } else {
        if (b0 != 0) throw std::runtime_error("vae sol decode: non-initial segment without overlap");
        out.insert(out.end(), seg_out.begin(), seg_out.end());
        if (frames_f32) out_f32.insert(out_f32.end(), seg_f32.begin(), seg_f32.end());
      }
      prev_end_block = b1;
      if (std::getenv("TELA_VAE_DEBUG") || std::getenv("TELA_VAE_SOL_PROFILE")) {
        std::printf("[vae-sol-seg] seg=%d blocks=[%d,%d) tokens=%d frames=%d global_start=%d overlap=%d\n", seg_index,
                    b0, b1, t_seg, seg_frames, global_start, overlap_frames);
        std::fflush(stdout);
      }
      ++seg_index;
    }
    if (out.size() != std::size_t(total_frames) * frame_elems)
      throw std::runtime_error("vae sol decode: segmented frame count mismatch");
    if (frames_f32) frames_f32->assign(out_f32.begin(), out_f32.end());
    stream_guard.dismiss();
    if (std::getenv("TELA_VAE_SOL_PROFILE")) {
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
      std::printf("[vae-sol-seg-wall] segments=%zu total=%.1fms\n", seg_plan.segments.size(), ms);
      std::fflush(stdout);
    }
    return out;
  }
#endif
  // DEBUG EXPERIMENT (TELA_VAE_SINGLE=1): decode the whole clip as one tile.
  // The SolVAE checkpoint is distilled for whole-clip decode; this removes the
  // 8 spatial tiles and 7 temporal overlap chunks from the default plan.
  static const bool whole_clip = [] {
    const char* v = std::getenv("TELA_VAE_WHOLE");
    return false && v && v[0] == '1';  // disabled: whole-loop still crashes
  }();
  DecodeChoice choice;
  if (whole_clip && impl_->dec_layers == 24) {
    DecodePlan p = make_decode_plan(t, h_lat, w_lat, true);
    const std::size_t bytes = measure_decode(p, impl_->static_bytes, impl_->slot_bytes, true, impl_->precision, need_f32, impl_->dec_layers);
    choice = {p, true, bytes};
  } else {
    choice = select_decode_choice(t, h_lat, w_lat, impl_->static_bytes, impl_->slot_bytes, impl_->precision,
                                  limit_bytes, need_f32, impl_->dec_layers);
  }
  // DEBUG (TELA_VAE_FORCE_PLAN="<resident>:<tile_batch>"): pin the decode plan so a
  // single code path can be tested without moving the VRAM budget.
  if (const char* force = std::getenv("TELA_VAE_FORCE_PLAN")) {
    int res = 1, b = 0;
    if (std::sscanf(force, "%d:%d", &res, &b) == 2) {
      const DecodePlan fp = make_decode_plan(t, h_lat, w_lat, false, b > 0 ? b : k_max_tile_batch, k_ff_tile_slice, false);
      choice = {fp, res != 0,
                measure_decode(fp, impl_->static_bytes, impl_->slot_bytes, res != 0, impl_->precision, need_f32,
                               impl_->dec_layers)};
    }
  }
  const DecodePlan& p = choice.plan;
  const bool resident = choice.resident;
  if (!resident && !std::getenv("TELA_VAE_ALLOW_BROKEN_NONRESIDENT"))
    throw std::runtime_error(
        "vae decoder: the non-resident layer streaming path is known to produce corrupt output. "
        "Raise --vram-budget so the VAE layers stay resident, or set TELA_VAE_ALLOW_BROKEN_NONRESIDENT=1 to bypass.");
  if (std::getenv("TELA_VAE_DEBUG")) {
    std::printf("[vae-dec] layers=%d resident=%d spilled=%d pinned=%d slot=%.1fMiB total=%.1fMiB B=%d tiles=%d chunks=%d rows=%d ff=%d\n",
                impl_->dec_layers, int(resident), int(impl_->layers.spilled()), int(impl_->layers.is_pinned()),
                double(impl_->slot_bytes) / (1024.0 * 1024.0), double(impl_->layers.total_bytes()) / (1024.0 * 1024.0),
                p.B_max, p.total_tiles, p.num_chunks, p.total_rows, p.ff_rows);
    std::fflush(stdout);
  }
  impl_->ensure_gpu_ready(resident);
  Pinned::UnpinGuard unpin_guard(!resident ? impl_->layers.ram() : nullptr);

  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  const PersistentDecode pers = carve_persistent(c, p, impl_->static_bytes, impl_->slot_bytes, resident,
                                                 impl_->precision == DecodePrecision::int8_bf16 ||
                                                     impl_->precision == DecodePrecision::bf16 ||
                                                     impl_->precision == DecodePrecision::fp16,
                                                 impl_->dec_layers, impl_->precision == DecodePrecision::bf16);

  gpu::Event start_ev;
  std::vector<gpu::Event> layer_ready(std::size_t(impl_->dec_layers));
  gpu::Stream copy_stream;
  std::vector<std::uint8_t> out_u8;
  gpu::StreamSyncGuard stream_guard{stream};
  PinnedUploader::DrainGuard drain_guard(impl_->uploader, &copy_stream);
  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  impl_->upload_decode_inputs(p, pers, resident, copy_stream, start_ev, layer_ready, stream);

  if (!resident) {
    ring_pieces = impl_->layers.pieces(p.num_chunks * p.tile_groups);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream, &impl_->uploader);
  }
  D2hStager stager(impl_->pinned_io->data());
  DecodeChunkState state{.p = p, .pers = pers, .ring = ring.get(),
                         .layer_ready = resident ? layer_ready.data() : nullptr,
                         .stager = stager, .out_u8 = out_u8, .frames_f32 = frames_f32,
                         .out_f = output_frames(t)};
  if (whole_clip && p.single_tile)
    impl_->run_whole_decode(c, state, latent, t, h_lat, w_lat);
  else
    for (int ch = 0; ch < p.num_chunks; ++ch) impl_->run_decode_chunk(c, state, ch, latent, t, h_lat, w_lat);

  stager.flush_all();
  gpu::sync_download(stream);
  vae_phase_timer().report();
  impl_->uploader.drain();
  stream_guard.dismiss();
  if (copy_stream) gpu::sync_download(copy_stream);
  return out_u8;
}

}
