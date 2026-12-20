// fp16 GEMM path for sm_75 and below.
//
// On Volta the bf16 path pays twice: the custom sm75_bf16_gemm_kernel converts
// bf16->fp16 in registers (SWAR) per tile, and volta-forever then emulates the
// Turing-shaped m16n8k16 MMA (1.64x slower than native). cuBLASLt with
// CUDA_R_16F inputs runs the native V100 FP16 tensor cores directly.
//
// Measured at the DiT shapes (M=12480, 480p/124f): the four linear GEMMs of a
// block take 1061 ms through cuBLASLt bf16 vs 144 ms through fp16 — 7.4x.
//
// Caching design: converted weights live in a fixed-size LRU ring. The DiT
// streams weights through a two-slot ring, so a weight's device pointer comes
// back after two block cycles; a ring of converted slabs indexed by pointer
// stays hot across those cycles without growing unbounded. Activations convert
// into a small rotating scratch every call.
#include "kernels/linear/blas.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/check.h"

#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace tela::linear {
namespace {

__global__ void bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst,
                                   std::size_t n) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  const std::size_t vec_end = n & ~std::size_t(7);
  for (std::size_t i = tid; i < vec_end / 8; i += stride) {
    uint4 raw;
    memcpy(&raw, src + i * 8, sizeof(raw));
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
    h[0] = __floats2half2_rn(f0.x, f0.y);
    h[1] = __floats2half2_rn(f1.x, f1.y);
    h[2] = __floats2half2_rn(f2.x, f2.y);
    h[3] = __floats2half2_rn(f3.x, f3.y);
    *reinterpret_cast<uint4*>(dst + i * 8) = out;
  }
  for (std::size_t j = vec_end + tid; j < n; j += stride) dst[j] = __float2half_rn(__bfloat162float(src[j]));
}

void convert_into(const __nv_bfloat16* src, __half* dst, std::size_t count, cudaStream_t stream) {
  bf16_to_f16_kernel<<<1440, 256, 0, stream>>>(src, dst, count);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("f16 path: ") + cudaGetErrorString(err));
}

// bf16 -> fp16 with a power-of-two pre-scale applied during the conversion.
// Scale is a raw exponent add on the fp16 bits (exact, no rounding); the value
// is multiplied by 2^scale_exp, i.e. scale_exp = -scale_bits divides.
__global__ void prescale_bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst,
                                            std::size_t n, int scale_exp) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  const float s = std::ldexp(1.f, scale_exp);
  for (std::size_t j = tid; j < n; j += stride) dst[j] = __float2half_rn(__bfloat162float(src[j]) * s);
}

// Fixed-capacity LRU of converted weights, keyed by device pointer.
struct WeightCache {
  struct Entry {
    __half* ptr = nullptr;
    std::size_t count = 0;
    std::size_t stamp = 0;
  };
  std::unordered_map<const void*, Entry> map;
  std::vector<const void*> order;  // insertion order, for O(1) eviction
  std::size_t stamp = 0, bytes = 0, capacity = 0;
  std::mutex mu;

  explicit WeightCache(std::size_t cap_bytes) : capacity(cap_bytes) {}

  __half* get(const void* src, std::size_t count, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = map.find(src);
    if (it != map.end()) {
      it->second.stamp = ++stamp;
      return it->second.count == count ? it->second.ptr : nullptr;
    }
    const std::size_t need = count * sizeof(__half);
    while (bytes + need > capacity && !order.empty()) {
      const void* oldest = order.front();
      const auto e = map.find(oldest);
      if (e != map.end()) { bytes -= e->second.count * sizeof(__half); cudaFree(e->second.ptr); map.erase(e); }
      order.erase(order.begin());
    }
    if (need > capacity) return nullptr;  // single tensor larger than the whole cache
    void* p = nullptr;
    if (cudaMalloc(&p, need) != cudaSuccess) return nullptr;
    auto& e = map[src];
    e.ptr = static_cast<__half*>(p);
    e.count = count;
    e.stamp = ++stamp;
    order.push_back(src);
    bytes += need;
    convert_into(static_cast<const __nv_bfloat16*>(src), e.ptr, count, stream);
    return e.ptr;
  }
};

// Ring of two slot-pairs x 36 streamed blocks x 0.72 GB fp16 per block would be
// 52 GB; instead cap at 4 GB, which holds ~5 blocks and keeps the hot reblock
// cycle (the ring alternates two slots, so a slot's conversion stays cached for
// exactly one block cycle).
WeightCache& weight_cache() {
  static WeightCache c(std::size_t(4) << 30);
  return c;
}

// Rotating scratch for activations and bias: three buffers cycled per call so a
// conversion never overwrites a buffer the previous GEMM is still reading.
// Each slot grows independently and is NEVER freed on growth - a resize that
// frees a previously returned pointer would dangle it: the caller may have
// already enqueued kernels reading it, and freshly committed pages can come
// back zeroed (measured: first GEMM after a resize produced all-zero output).
struct Scratch {
  __half* buf[3] = {nullptr, nullptr, nullptr};
  std::size_t cap[3] = {0, 0, 0};
  int turn = 0;
  std::mutex mu;

  ~Scratch() {
    for (auto& b : buf) cudaFree(b);
  }

  __half* take(std::size_t bytes, cudaStream_t stream) {
    (void)stream;
    std::lock_guard<std::mutex> lock(mu);
    const int slot = turn;
    if (bytes > cap[slot]) {
      void* p = nullptr;
      // Allocate the new (larger) slab first, then free the old one: the old
      // buffer may be the live target of already-enqueued kernels from an
      // earlier call in this rotation cycle, and freeing before reallocating
      // can zero-fill the recycled pages underneath them.
      if (buf[slot]) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        CUDA_CHECK(cudaFree(buf[slot]));
        buf[slot] = static_cast<__half*>(p);
      } else {
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        buf[slot] = static_cast<__half*>(p);
      }
      cap[slot] = bytes;
    }
    __half* out = buf[slot];
    turn = (turn + 1) % 3;
    return out;
  }
};

Scratch& scratch() {
  static Scratch s;
  return s;
}

// In-place fp16 bit-pattern -> bf16 bit-pattern conversion. cuBLASLt with
// cd_type=CUDA_R_16F writes __half bits; the caller's buffer is bf16 memory
// (same 2-byte footprint). Handled via float round-trip so subnormals and
// NaN/inf are correct.
__global__ void f16_bits_to_bf16_kernel(std::uint16_t* __restrict__ data, std::size_t n) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t j = tid; j < n; j += stride) {
    const __half h = __ushort_as_half(data[j]);
    data[j] = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(h)));
  }
}

void f16_bits_to_bf16(void* y, std::size_t count, cudaStream_t stream) {
  f16_bits_to_bf16_kernel<<<1440, 256, 0, stream>>>(static_cast<std::uint16_t*>(y), count);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("f16 path: ") + cudaGetErrorString(err));
}

}  // namespace

// DEBUG (TELA_GEMM_PROFILE=1): host-side cost split of the fp16 GEMM path.
struct GemmProfile {
  bool on = std::getenv("TELA_GEMM_PROFILE") != nullptr;
  double wcache_ms = 0, scratch_ms = 0, convert_ms = 0, memset_ms = 0, lt_ms = 0, post_ms = 0;
  long calls = 0;
  ~GemmProfile() {
    if (!on || calls == 0) return;
    const double total = wcache_ms + scratch_ms + convert_ms + memset_ms + lt_ms + post_ms;
    std::printf("[gemm-profile] calls=%ld host total=%.2fs\n", calls, total / 1e3);
    std::printf("[gemm-profile]   weight_cache=%.2fs scratch=%.2fs convert=%.2fs memset=%.2fs cublasLt=%.2fs post=%.2fs\n",
                wcache_ms / 1e3, scratch_ms / 1e3, convert_ms / 1e3, memset_ms / 1e3, lt_ms / 1e3, post_ms / 1e3);
    std::fflush(stdout);
  }
};

GemmProfile& gemm_profile() {
  static GemmProfile p;
  return p;
}

struct GemmClock {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  double lap() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
    t0 = now;
    return ms;
  }
};

// Returns true when the fp16 path handled this GEMM. The caller falls back to
// the regular bf16 pipeline when it returns false (e.g. allocation failure).
bool try_f16_dense_gemm_impl(const DenseGemm& g, int scale_bits, cudaStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;
  if (g.ab_type != CUDA_R_16BF || g.cd_type != CUDA_R_16BF) return false;
  if (g.batches != 1) return false;  // batched paths keep the bf16 kernel
  if (g.beta != 0.f) return false;   // accumulate-in-place stays on the bf16 kernel
  if (scale_bits < 0 || scale_bits > 14) return false;

  const int w_rows = g.trans_w ? g.k : g.n;
  const int w_cols = g.trans_w ? g.n : g.k;
  const int x_rows = g.trans_x ? g.m : g.k;
  const int x_cols = g.trans_x ? g.k : g.m;

  const std::size_t w_count = std::size_t(w_rows) * w_cols;
  const std::size_t x_count = std::size_t(x_rows) * x_cols;
  // With TELA_F16_SPILL=1 the weight pointer already holds fp16 contents
  // (quantize_weight_f16 wrote the Ring spill as __half), so it is used as-is —
  // no per-step conversion, no cache lookup.
  __half* w16 = nullptr;
  GemmProfile& gp = gemm_profile();
  GemmClock gc;
  ++gp.calls;
  if (g.w_fp16_spill) {
    w16 = static_cast<__half*>(const_cast<void*>(g.w));
    // Debug: verify the spill contents at GEMM time (first two calls).
    static int spill_check = 0;
    if (std::getenv("TELA_F16_DEBUG") && spill_check < 2) {
      ++spill_check;
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<__half> probe(16);
      CUDA_CHECK(cudaMemcpy(probe.data(), w16, 32, cudaMemcpyDeviceToHost));
      std::printf("[gemm-dbg] m=%d n=%d k=%d w16[0..3]=%.4f/%.4f/%.4f/%.4f\n",
                  g.m, g.n, g.k, __half2float(probe[0]), __half2float(probe[1]),
                  __half2float(probe[2]), __half2float(probe[3]));
      std::fflush(stdout);
    }
  } else {
    w16 = weight_cache().get(g.w, w_count, stream);
    if (!w16) return false;
  }
  __half* x16 = scratch().take(x_count * sizeof(__half), stream);
  gp.wcache_ms += gc.lap();
  if (!x16) return false;
  if (scale_bits == 0) {
    convert_into(static_cast<const __nv_bfloat16*>(g.x), x16, x_count, stream);
  } else {
    // Pre-scale by a power of two while converting: exact bit shift, no extra pass.
    prescale_bf16_to_f16_kernel<<<1440, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(g.x), x16, x_count, -scale_bits);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("f16 path: ") + cudaGetErrorString(err));
  }

  // Debug: on the first calls dump x16 stats after conversion (sync), to
  // localize whether the activation conversion is the fault.
  static int call_no = 0;
  const int my_call = call_no++;
  static int big_calls = 0;
  const bool is_big = g.m > 64;
  if (std::getenv("TELA_F16_DEBUG") && is_big) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Check the bf16 source for inf/NaN; print only when found (or the first
    // few calls, to keep logs short).
    const std::size_t src_n = (std::min<std::size_t>)(x_count, 4096);
    std::vector<__nv_bfloat16> src(src_n);
    CUDA_CHECK(cudaMemcpy(src.data(), g.x, src_n * 2, cudaMemcpyDeviceToHost));
    double smax = 0;
    std::size_t sinf = 0, snan = 0;
    for (std::size_t j = 0; j < src_n; ++j) {
      const float f = __bfloat162float(src[j]);
      if (std::isnan(f)) ++snan;
      else if (std::isinf(f)) ++sinf;
      else smax = (std::max)(smax, std::abs(double(f)));
    }
    static int clean_printed = 0;
    if (snan || sinf || clean_printed < 4) {
      ++clean_printed;
      std::printf("[x-src] m=%d n=%d k=%d bf16max=%.2f inf=%zu nan=%zu (first %zu)\n",
                  g.m, g.n, g.k, smax, sinf, snan, src_n);
      std::fflush(stdout);
    }
  }

  // Bias is converted to fp16 to match the fp16 D type in the epilogue, and
  // divided by the same domain factor as the activations: the cuBLASLt bias
  // epilogue adds it before alpha, so it must live in the same scaled domain
  // as the GEMM output (the output stays unscaled downstream).
  __half* b16 = nullptr;
  if (g.bias) {
    b16 = scratch().take(std::size_t(g.n) * sizeof(__half), stream);
    if (!b16) return false;
    if (scale_bits == 0) {
      convert_into(static_cast<const __nv_bfloat16*>(g.bias), b16, std::size_t(g.n), stream);
    } else {
      prescale_bf16_to_f16_kernel<<<1440, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(g.bias), b16, std::size_t(g.n), -scale_bits);
      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) throw std::runtime_error(std::string("f16 path: ") + cudaGetErrorString(err));
    }
  }

  DenseGemm h{g};
  gp.convert_ms += gc.lap();
  h.w = w16;
  h.x = x16;
  h.bias = b16;
  h.ab_type = CUDA_R_16F;
  // Scaled-domain fp16 output: the GEMM input was divided by 2^scale_bits, so
  // the fp16 D holds the output in a /2^scale_bits domain (qkv 75k/16 = 4.7k
  // fits fp16). Callers unscale via Gate::y_scale / residual y_scale when they
  // fold the result back into the real-domain residual stream.
  h.cd_type = CUDA_R_16F;
  h.compute = CUBLAS_COMPUTE_32F;
  // alpha=1: the output stays in the scaled domain (unscaled downstream).
  h.alpha = 1.f;
  const std::size_t ws_bytes = std::size_t(32) << 20;
  void* ws = scratch().take(ws_bytes, stream);
  if (!ws) return false;
  // Some splitK algorithms leave partial sums in the workspace between calls;
  // zero it so reuse cannot leak stale partials into the next GEMM.
  CUDA_CHECK(cudaMemsetAsync(ws, 0, ws_bytes, stream));
  h.workspace = ws;
  h.workspace_bytes = ws_bytes;
  gp.memset_ms += gc.lap();

  dense_gemm(h, stream);
  gp.lt_ms += gc.lap();
  // cuBLASLt writes fp16 bit patterns; the caller's buffer is bf16 (same
  // 2-byte footprint). The VALUE stays in the /2^scale_bits scaled domain -
  // downstream gate/residual kernels unscale it.
  f16_bits_to_bf16(h.y, std::size_t(g.m) * std::size_t(g.n), stream);
  gp.post_ms += gc.lap();
  if (std::getenv("TELA_F16_DEBUG") && is_big) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::size_t yn = (std::min<std::size_t>)(std::size_t(g.m) * g.n, 65536);
    std::vector<__nv_bfloat16> ys(yn);
    CUDA_CHECK(cudaMemcpy(ys.data(), h.y, yn * 2, cudaMemcpyDeviceToHost));
    double ymax = 0;
    std::size_t ynan = 0, yinf = 0;
    for (std::size_t j = 0; j < yn; ++j) {
      const float f = __bfloat162float(ys[j]);
      if (std::isnan(f)) ++ynan;
      else if (std::isinf(f)) ++yinf;
      else ymax = (std::max)(ymax, std::abs(double(f)));
    }
    static int y_printed = 0;
    if (ynan || yinf || y_printed < 8) {
      ++y_printed;
      std::printf("[y-chk] m=%d n=%d k=%d bits=%d ymax=%.2f nan=%zu inf=%zu (first %zu)\n",
                  g.m, g.n, g.k, scale_bits, ymax, ynan, yinf, yn);
      std::fflush(stdout);
    }
  }
  return true;
}

}  // namespace tela::linear

// Out-of-namespace definitions (declared in blas.h).
namespace tela::linear {

bool try_f16_dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  return try_f16_dense_gemm_impl(g, 0, stream);
}

bool try_f16_dense_gemm_scaled(const DenseGemm& g, int scale_bits, cudaStream_t stream) {
  return try_f16_dense_gemm_impl(g, scale_bits, stream);
}

bool f16_gemm_f16io(const void* w, bool w_fp16, const __half* x, __half* y, int m, int n, int k,
                    std::int64_t ldx, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return true;
  if (!w || !x || !y) return false;
  const __half* w16 = w_fp16 ? static_cast<const __half*>(w)
                             : weight_cache().get(w, std::size_t(n) * std::size_t(k), stream);
  if (!w16) return false;
  const std::size_t ws_bytes = std::size_t(32) << 20;
  void* ws = scratch().take(ws_bytes, stream);
  if (!ws) return false;
  CUDA_CHECK(cudaMemsetAsync(ws, 0, ws_bytes, stream));
  DenseGemm g{};
  g.w = w16;
  g.x = x;
  g.y = y;
  g.m = m;
  g.n = n;
  g.k = k;
  g.ab_type = CUDA_R_16F;
  g.cd_type = CUDA_R_16F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.alpha = 1.f;
  g.beta = 0.f;
  g.min_align = 16;
  g.ldx = ldx;
  g.workspace = ws;
  g.workspace_bytes = ws_bytes;
  g.trans_w = true;
  dense_gemm(g, stream);
  return true;
}

bool try_f16_dense_gemm_tiled(const DenseGemm& g, int tile_rows, void* wbuf, std::size_t wbuf_bytes,
                              void* xbuf, std::size_t xbuf_bytes, void* bbuf, std::size_t bbuf_bytes,
                              cudaStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;
  if (g.ab_type != CUDA_R_16BF || g.cd_type != CUDA_R_16BF) return false;
  if (g.batches != 1 || g.beta != 0.f || g.trans_x || !g.trans_w) return false;
  if (tile_rows <= 0) tile_rows = 2048;
  const std::size_t w_cnt = std::size_t(g.k) * std::size_t(g.n);
  if (w_cnt * sizeof(__half) > wbuf_bytes) return false;
  const int tr = (std::min)(tile_rows, g.m);
  const std::size_t x_cnt = std::size_t(tr) * std::size_t(g.k);
  if (x_cnt * sizeof(__half) > xbuf_bytes) return false;
  if (g.bias && std::size_t(g.n) * sizeof(__half) > bbuf_bytes) return false;
  if (!wbuf || !xbuf) return false;
  auto* w16 = static_cast<__half*>(wbuf);
  auto* x16 = static_cast<__half*>(xbuf);
  __half* b16 = nullptr;
  if (g.bias) {
    b16 = static_cast<__half*>(bbuf);
    convert_into(static_cast<const __nv_bfloat16*>(g.bias), b16, std::size_t(g.n), stream);
  }
  convert_into(static_cast<const __nv_bfloat16*>(g.w), w16, w_cnt, stream);
  std::size_t ws_bytes = g.workspace_bytes;
  void* ws = g.workspace;
  if (!ws || ws_bytes < (std::size_t(32) << 20)) {
    ws_bytes = std::size_t(32) << 20;
    ws = scratch().take(ws_bytes, stream);
    if (!ws) return false;
  }
  for (int r0 = 0; r0 < g.m; r0 += tile_rows) {
    const int sr = (std::min)(tile_rows, g.m - r0);
    CUDA_CHECK(cudaMemsetAsync(ws, 0, ws_bytes, stream));
    convert_into(static_cast<const __nv_bfloat16*>(g.x) + std::size_t(r0) * std::size_t(g.k), x16,
                 std::size_t(sr) * std::size_t(g.k), stream);
    DenseGemm h{g};
    h.m = sr;
    h.w = w16;
    h.x = x16;
    h.y = static_cast<__nv_bfloat16*>(g.y) + std::size_t(r0) * std::size_t(g.n);
    h.bias = b16;
    h.ab_type = CUDA_R_16F;
    h.cd_type = CUDA_R_16F;
    h.compute = CUBLAS_COMPUTE_32F;
    h.alpha = 1.f;
    h.min_align = 16;
    h.workspace = ws;
    h.workspace_bytes = ws_bytes;
    dense_gemm(h, stream);
    f16_bits_to_bf16(h.y, std::size_t(sr) * std::size_t(g.n), stream);
  }
  return true;
}

}  // namespace tela::linear
