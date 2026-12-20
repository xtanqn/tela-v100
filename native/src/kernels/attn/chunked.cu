#include "kernels/attn/chunked.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/attn/spark/reblock.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace tela::attn::chunked {
namespace {

struct ChunkedAttnProfile {
  enum Slot { kReblock = 0, kPrep, kRoute, kMha, kSlots };
  bool enabled = false;
  cudaEvent_t marks[kSlots + 1]{};
  std::size_t calls = 0;
  float ms[kSlots]{};

  ChunkedAttnProfile() {
    const char* value = std::getenv("TELA_ATTN_PROFILE");
    enabled = value && *value;
    if (!enabled) return;
    for (cudaEvent_t& event : marks) cudaEventCreate(&event);
  }
  ~ChunkedAttnProfile() {
    if (!enabled) return;
    for (cudaEvent_t event : marks)
      if (event) cudaEventDestroy(event);
    std::printf("[attn-phase] reblock=%.2fms prep=%.2fms route_build=%.2fms mha=%.2fms calls=%zu\n",
                ms[kReblock] / 1000.f, ms[kPrep] / 1000.f, ms[kRoute] / 1000.f, ms[kMha] / 1000.f, calls);
    std::fflush(stdout);
  }
  void begin(int slot, cudaStream_t stream, const SparkCtx& ctx) {
    if (enabled && ctx.head_offset == 0) cudaEventRecord(marks[slot], stream);
  }
  void end(int slot, cudaStream_t stream, const SparkCtx& ctx) {
    if (!enabled || ctx.head_offset != 0) return;
    cudaEventRecord(marks[slot + 1], stream);
    float elapsed = 0.f;
    cudaEventSynchronize(marks[slot + 1]);
    cudaEventElapsedTime(&elapsed, marks[slot], marks[slot + 1]);
    ms[slot] += elapsed;
    if (slot == kMha) ++calls;
  }
};

ChunkedAttnProfile& chunked_attn_profile() {
  static ChunkedAttnProfile profile;
  return profile;
}

constexpr int warps = 8, threads = warps * 32;
constexpr int vt_stride = tile / 4 + 1;  // 17 uint32 words per channel: bank-conflict-free 64x128 transpose

__host__ __device__ constexpr bool is_8bit(Path path) { return path != Path::mma_int8_f16; }
__host__ __device__ constexpr float dense_v_max(Path path) {
  return (path == Path::mma_fp8 || path == Path::mma_fp4) ? spark::k_fp8_v_max : 127.f;
}

__device__ __forceinline__ std::uint8_t dense_v_code(Path path, float x) {
  if (path == Path::mma_fp8 || path == Path::mma_fp4) {
    const float clamped = fmaxf(-spark::k_fp8_v_max, fminf(spark::k_fp8_v_max, x));
    return __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
  }
  return std::uint8_t(std::int8_t(max(-127, min(127, __float2int_rn(x)))));
}

__device__ __forceinline__ float e4m3_to_s8_unit(std::int8_t b) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(__half(hr)) * (127.0f / spark::k_fp8_v_max);
}

__device__ __forceinline__ void store_vt_tile(const uint32_t* vt, void* dst, int tid) {
  auto* out = static_cast<unsigned char*>(dst);
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const uint32_t* p = vt + ch * vt_stride + q4 * 4;
    *reinterpret_cast<uint4*>(out + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

__device__ __forceinline__ float reduce_max128(float* s, int tid) {
  for (int w = head_dim / 2; w; w >>= 1) {
    if (tid < w) s[tid] = fmaxf(s[tid], s[tid + w]);
    __syncthreads();
  }
  return s[0];
}

__device__ __forceinline__ uint32_t quantize_spark_row(const float (&x)[4], float& scale_out) {
  const float scale = fmaxf(warp_absmax4(x) / 127.0f, 1e-8f);
  scale_out = scale;
  return spark::pack_clamped_s8x4(x[0], x[1], x[2], x[3], 1.f / scale);
}

template <bool is_fp8_v>
__device__ __forceinline__ uint32_t pack_spark_v_word(const float (&v)[4], float inv0, float inv1, float inv2, float inv3) {
  uint32_t w = static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[0], inv0))) |
               (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[1], inv1))) << 8) |
               (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[2], inv2))) << 16) |
               (static_cast<uint32_t>(static_cast<std::uint8_t>(spark::to_int8(v[3], inv3))) << 24);
  if constexpr (is_fp8_v) w = spark::s8x4_to_e4m3x4(w);
  return w;
}

__device__ __forceinline__ void load_chunk_qk(const __nv_bfloat16* base, std::size_t row_stride, int local_r, int e,
                                              int h, const __nv_bfloat16* norm, const __nv_bfloat16* rope,
                                              float eps, int lane, float (&x)[4]) {
  const std::size_t off = std::size_t(local_r) * row_stride + std::size_t(h) * head_dim + 4 * lane;
  unpack_bf16x4(*reinterpret_cast<const uint2*>(base + off), x);
  apply_norm_rope(x, norm, rope, eps, e, lane);
}

__device__ __forceinline__ void reduce_vpeak_cta(float (&v_smem)[4][head_dim], const float (&top)[4],
                                                 float* dst, int tid, int warp, int lane) {
  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp - 4][4 * lane + c] = fmaxf(v_smem[warp - 4][4 * lane + c], top[c]);
  }
  __syncthreads();
  if (tid < head_dim) {
    const float pk = fmaxf(fmaxf(v_smem[0][tid], v_smem[1][tid]), fmaxf(v_smem[2][tid], v_smem[3][tid]));
    const unsigned int bits = __float_as_uint(pk);
    if (bits > 0u) atomicMax(reinterpret_cast<unsigned int*>(dst + tid), bits);
  }
}

__global__ void __launch_bounds__(warps * 32)
    extract_reuse_kv_chunk_kernel(QkvChunkView qkv, const __nv_bfloat16* k_norm,
                                  const __nv_bfloat16* rope, float eps, int chunk_r0, int e_begin, int active_rows,
                                  int heads, int total_heads, int head_offset, std::size_t rh, std::int8_t* base) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= heads) return;
  const int e = e_begin + r;
  const int local_r = e - chunk_r0;
  float kx[4], vx[4];
  load_chunk_qk(qkv.k, qkv.row_stride, local_r, e, h, k_norm, rope, eps, lane, kx);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv.v + std::size_t(local_r) * qkv.row_stride + std::size_t(h) * head_dim + 4 * lane), vx);
  store_reuse_kv_row(base, rh, std::size_t(e - active_rows) * total_heads + (head_offset + h), lane, kx, vx);
}

__global__ void __launch_bounds__(warps * 32)
    chunk0_k_tile_sum_kernel(QkvChunkView qkv, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                             float eps, int chunk_len, float* tile_sums, float* v_peak_out) {
  const int t = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float smem[warps][head_dim];
  __shared__ float vsmem[warps][head_dim];
  const int r0 = t * tile, len = min(tile, chunk_len - r0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float vtop[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = warp; i < len; i += warps) {
    const int e = r0 + i;
    float x[4];
    load_chunk_qk(qkv.k, qkv.row_stride, e, e, h, k_norm, rope, eps, lane, x);
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] += x[c];
    if (v_peak_out) {
      float v[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv.v + std::size_t(e) * qkv.row_stride + std::size_t(h) * head_dim + 4 * lane), v);
#pragma unroll
      for (int c = 0; c < 4; ++c) vtop[c] = fmaxf(vtop[c], fabsf(v[c]));
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    smem[warp][4 * lane + c] = acc[c];
    if (v_peak_out) vsmem[warp][4 * lane + c] = vtop[c];
  }
  __syncthreads();
  if (tid < head_dim) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w) sum += smem[w][tid];
    tile_sums[(std::size_t(h) * gridDim.x + t) * head_dim + tid] = sum;
    if (v_peak_out) {
      float mx = 0.f;
#pragma unroll
      for (int w = 0; w < warps; ++w) mx = fmaxf(mx, vsmem[w][tid]);
      atomicMax(reinterpret_cast<unsigned int*>(v_peak_out + h * head_dim + tid), __float_as_uint(mx));
    }
  }
}

__global__ void __launch_bounds__(head_dim)
    chunk0_k_reduce_kernel(const float* tile_sums, int n_tiles, int chunk_len, float* k_mean_out,
                           float* v_scale_out, const float* v_peak_in, float v_div, float mult) {
  const int h = blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  for (int t = 0; t < n_tiles; ++t) sum += tile_sums[(std::size_t(h) * n_tiles + t) * head_dim + d];
  k_mean_out[h * head_dim + d] = sum / float(chunk_len);
  if (v_scale_out && v_peak_in) {
    const float pk = fmaxf(v_peak_in[h * head_dim + d] * mult, 1e-6f);
    v_scale_out[h * head_dim + d] = pk / v_div;
  }
}

__global__ void __launch_bounds__(head_dim)
    init_stats_from_lagged_kernel(const float* lagged_k_mean, const float* lagged_v_peak, float* dst_k_mean,
                                  float* dst_v_scale, float v_div, float mult) {
  const int h = blockIdx.x, d = threadIdx.x;
  const int idx = h * head_dim + d;
  if (dst_k_mean) dst_k_mean[idx] = lagged_k_mean[idx];
  if (dst_v_scale) dst_v_scale[idx] = fmaxf(lagged_v_peak[idx] * mult, 1e-6f) / v_div;
}

template <Path path, bool reuse_v_scale, bool is_tail>
__global__ void __launch_bounds__(warps * 32)
    dense_scatter_kernel(QkvChunkView src, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                         const __nv_bfloat16* rope, float eps, int start_row, int count, int rows, int queries,
                         int heads, int total_heads, int head_offset, int tiles, const std::int32_t* dense_inv,
                         DenseOperands ops, __nv_bfloat16* v_bf16_tmp, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, count - blk_r0);
  const std::size_t tail_rh = std::size_t(count) * total_heads;
  const std::int8_t* tail_base = reinterpret_cast<const std::int8_t*>(src.q);
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);
  float4 inv_vs{};
  if constexpr (reuse_v_scale) {
    const float4 vs = *reinterpret_cast<const float4*>(ops.v_scale + h * head_dim + 4 * lane);
    inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  }
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = start_row + local_r;
    const int r = dense_inv[std::size_t(h) * rows + e];
    const int t = r / tile, key = r % tile;
    const int slot = is_8bit(path) ? slot_of(key) : key;

    if (!is_tail && e < queries) {
      float qx[4];
      load_chunk_qk(src.q, src.row_stride, local_r, e, h, q_norm, rope, eps, lane, qx);
      rotate(qx, lane);
      const float a = warp_absmax4(qx);
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<uint32_t*>(ops.q + (std::size_t(h) * rows + r) * head_dim + 4 * lane) =
          pack_s8x4(qx[0] * inv, qx[1] * inv, qx[2] * inv, qx[3] * inv);
      if (lane == 0) ops.q_scale[std::size_t(h) * rows + r] = a * (spark::k_scale_log2 / 127.f);
    } else if (lane == 0) {
      ops.q_scale[std::size_t(h) * rows + r] = -1.f;
    }

    const std::size_t tail_row = std::size_t(local_r) * total_heads + (head_offset + h);
    {
      float kx[4];
      if constexpr (is_tail) load_reuse_kv_part(tail_base, tail_rh, tail_row, 0, lane, kx);
      else load_chunk_qk(src.k, src.row_stride, local_r, e, h, k_norm, rope, eps, lane, kx);
      kx[0] -= mean.x, kx[1] -= mean.y, kx[2] -= mean.z, kx[3] -= mean.w;
      rotate(kx, lane);
      const float a = warp_absmax4(kx);
      const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
      const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
      *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) =
          pack_s8x4(kx[0] * inv, kx[1] * inv, kx[2] * inv, kx[3] * inv);
      if (lane == 0) ops.k_scale[at] = make_float2(scale, -12582912.f * scale);
    }

    float v[4];
    uint2 vraw;
    if constexpr (is_tail) {
      load_reuse_kv_part(tail_base, tail_rh, tail_row, 1, lane, v);
      vraw = pack_bf16x4(v);
    } else {
      vraw = *reinterpret_cast<const uint2*>(src.v + std::size_t(local_r) * src.row_stride + std::size_t(h) * head_dim + 4 * lane);
      unpack_bf16x4(vraw, v);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    if constexpr (reuse_v_scale) {
      const uint32_t w = static_cast<uint32_t>(dense_v_code(path, v[0] * inv_vs.x)) |
                         (static_cast<uint32_t>(dense_v_code(path, v[1] * inv_vs.y)) << 8) |
                         (static_cast<uint32_t>(dense_v_code(path, v[2] * inv_vs.z)) << 16) |
                         (static_cast<uint32_t>(dense_v_code(path, v[3] * inv_vs.w)) << 24);
      unsigned char* dst = static_cast<unsigned char*>(ops.v) + ((std::size_t(h) * tiles + t) * tile + key) * head_dim + 4 * lane;
      *reinterpret_cast<uint32_t*>(dst) = w;
    } else {
      *reinterpret_cast<uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane) = vraw;
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

__global__ void __launch_bounds__(head_dim)
    dense_save_stats_kernel(const float* src_k_mean, const float* v_peak_next, float* ops_v_scale,
                            float* lagged_k_mean, float* lagged_v_peak, bool write_ops_vscale, float v_div) {
  const int h = blockIdx.x, d = threadIdx.x;
  const int idx = h * head_dim + d;
  if (lagged_k_mean && src_k_mean) lagged_k_mean[idx] = src_k_mean[idx];
  const float pk = v_peak_next[idx];
  if (lagged_v_peak) lagged_v_peak[idx] = pk;
  if (write_ops_vscale && ops_v_scale) ops_v_scale[idx] = pk > 0.f ? pk / v_div : 1.f;
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    dense_pad_last_tile_kernel(int rows, int tiles, DenseOperands ops) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = tiles - 1;
  const int rem = rows - t * tile;
  for (int key = rem + warp; key < tile; key += warps) {
    const int slot = is_8bit(path) ? slot_of(key) : key;
    const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
    *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) = 0u;
    if (lane == 0) ops.k_scale[at] = make_float2(0.f, -3e38f);
  }
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    dense_quantize_v_from_bf16_kernel(const __nv_bfloat16* v_bf16_tmp, const std::int32_t* dense_order, int rows,
                                      int heads, int tiles, DenseOperands ops) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = t * tile, len = min(tile, rows - t0);
  if constexpr (path == Path::mma_int8_f16) {
    for (int key = warp; key < tile; key += warps) {
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (key < len) {
        const int e = dense_order[std::size_t(h) * rows + t0 + key];
        unpack_bf16x4(*reinterpret_cast<const uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane), v);
      }
      const __half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
      *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + (std::size_t(h) * tiles * tile + t0 + key) * head_dim + 4 * lane) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
    return;
  } else {
    __shared__ __align__(16) union {
      __nv_bfloat16 sv[tile * head_dim];
      uint32_t vt[head_dim * vt_stride];
    } smem;
    for (int key = warp; key < tile; key += warps) {
      uint2 vraw = make_uint2(0u, 0u);
      if (key < len) {
        const int e = dense_order[std::size_t(h) * rows + t0 + key];
        vraw = *reinterpret_cast<const uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane);
      }
      *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
    }
    __syncthreads();
    uint32_t vq[tile / 4];
    if (tid < head_dim) {
      float inv_v;
      if constexpr (path == Path::mma_fp8) {
        inv_v = 1.f / ops.v_scale[h * head_dim + tid];
      } else {
        float peak = 0.f;
        for (int i = 0; i < len; ++i) peak = fmaxf(peak, fabsf(__bfloat162float(smem.sv[i * head_dim + tid])));
        ops.v_peak[(std::size_t(h) * tiles + t) * head_dim + tid] = peak;
        inv_v = peak > 0.f ? 127.f / peak : 0.f;
      }
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) {
        uint32_t word = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = g * 4 + j;
          const float vf = i < len ? __bfloat162float(smem.sv[i * head_dim + tid]) : 0.f;
          const uint32_t q = static_cast<uint32_t>(dense_v_code(path, vf * inv_v));
          word |= q << (j * 8);
        }
        vq[g] = word;
      }
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) smem.vt[tid * vt_stride + g] = vq[g];
    }
    __syncthreads();
    store_vt_tile(smem.vt, static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile), tid);
  }
}

__global__ void __launch_bounds__(warps * 32)
    dense_transpose_v_inplace_kernel(unsigned char* v_buf, int rows, int tiles, float* tile_v_peak, const float* v_scale) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x;
  const int len = min(tile, rows - t * tile);
  __shared__ __align__(16) unsigned char s_in[tile * head_dim];
  __shared__ __align__(16) uint32_t s_vt[head_dim * vt_stride];

  unsigned char* tile_ptr = v_buf + (std::size_t(h) * tiles + t) * (tile * head_dim);
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int idx = rep * threads + tid;
    const int r = idx >> 3;
    const uint4 w = r < len ? reinterpret_cast<const uint4*>(tile_ptr)[idx] : make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(s_in)[idx] = w;
  }
  __syncthreads();
  if (tid < head_dim) {
    if (tile_v_peak) tile_v_peak[(std::size_t(h) * tiles + t) * head_dim + tid] = v_scale[h * head_dim + tid] * 127.f;
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      const uint32_t b0 = s_in[(g * 4 + 0) * head_dim + tid];
      const uint32_t b1 = s_in[(g * 4 + 1) * head_dim + tid];
      const uint32_t b2 = s_in[(g * 4 + 2) * head_dim + tid];
      const uint32_t b3 = s_in[(g * 4 + 3) * head_dim + tid];
      s_vt[tid * vt_stride + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }
  __syncthreads();
  store_vt_tile(s_vt, tile_ptr, tid);
}

__global__ void __launch_bounds__(256)
    build_spark_inv_perm_kernel(const std::int32_t* query_perm, const std::int32_t* key_perm, const std::int32_t* order,
                                int rows, int video_tokens, std::int32_t* inv_q, std::int32_t* inv_k) {
  const int h = blockIdx.y;
  const int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= rows) return;
  const int eq = spark::map_row(pos, query_perm, order, rows, video_tokens, h);
  inv_q[std::size_t(h) * rows + eq] = pos;
  if (inv_k) {
    const int ek = spark::map_row(pos, key_perm, order, rows, video_tokens, h);
    inv_k[std::size_t(h) * rows + ek] = pos;
  }
}

template <bool is_fp8_v, bool is_tail>
__global__ void __launch_bounds__(warps * 32)
    spark_odd_scatter_kernel(QkvChunkView src, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                             const __nv_bfloat16* rope, float eps, int start_row, int count, spark::Dims dims,
                             int total_heads, int head_offset, const std::int32_t* inv_q, const std::int32_t* inv_k,
                             spark::Buffers b, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, count - blk_r0);
  const std::size_t tail_rh = std::size_t(count) * total_heads;
  const std::int8_t* tail_base = reinterpret_cast<const std::int8_t*>(src.q);
  const float4 km = *reinterpret_cast<const float4*>(b.k_mean + h * head_dim + 4 * lane);
  const float4 vs = *reinterpret_cast<const float4*>(b.v_scale + h * head_dim + 4 * lane);
  const float4 inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = start_row + local_r;
    const int pos_q = inv_q[std::size_t(h) * dims.rows + e];
    const int pos_k = inv_k ? inv_k[std::size_t(h) * dims.rows + e] : pos_q;
    const std::size_t tail_row = std::size_t(local_r) * total_heads + (head_offset + h);

    if constexpr (is_tail) {
      if (lane == 0) b.q_scale[std::size_t(h) * dims.rows + pos_q] = 1e-8f;
      *reinterpret_cast<uint32_t*>(b.q + (std::size_t(h) * dims.rows + pos_q) * head_dim + spark::permute_dim(4 * lane)) = 0u;
    } else {
      float qx[4] = {0.f, 0.f, 0.f, 0.f};
      if (e < dims.queries) {
        load_chunk_qk(src.q, src.row_stride, local_r, e, h, q_norm, rope, eps, lane, qx);
        unpack_bf16x4(pack_bf16x4(qx), qx);
      }
      float qsc = 0.f;
      const uint32_t qw = quantize_spark_row(qx, qsc);
      if (lane == 0) b.q_scale[std::size_t(h) * dims.rows + pos_q] = qsc;
      *reinterpret_cast<uint32_t*>(b.q + (std::size_t(h) * dims.rows + pos_q) * head_dim + spark::permute_dim(4 * lane)) = qw;
    }

    {
      float kx[4];
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 0, lane, kx);
      } else {
        load_chunk_qk(src.k, src.row_stride, local_r, e, h, k_norm, rope, eps, lane, kx);
        unpack_bf16x4(pack_bf16x4(kx), kx);
      }
      float diff[4] = {kx[0] - km.x, kx[1] - km.y, kx[2] - km.z, kx[3] - km.w};
      float ksc = 0.f;
      const uint32_t kw = quantize_spark_row(diff, ksc);
      const int kb = pos_k / tile, p = slot_of(pos_k % tile);
      const std::size_t k_at = (std::size_t(h) * dims.tiles + kb) * tile + p;
      if (lane == 0) b.k_scale[k_at] = make_float2(ksc, 0.f);
      *reinterpret_cast<uint32_t*>(b.k + k_at * head_dim + spark::permute_dim(4 * lane)) = kw;
    }

    {
      float v[4];
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 1, lane, v);
      } else {
        const uint2 vraw = *reinterpret_cast<const uint2*>(src.v + std::size_t(local_r) * src.row_stride + std::size_t(h) * head_dim + 4 * lane);
        unpack_bf16x4(vraw, v);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      const int kb = pos_k / tile, s = pos_k % tile;
      std::int8_t* v_dst = b.v_t + ((std::size_t(h) * dims.tiles + kb) * tile + s) * head_dim + 4 * lane;
      *reinterpret_cast<uint32_t*>(v_dst) = pack_spark_v_word<is_fp8_v>(v, inv_vs.x, inv_vs.y, inv_vs.z, inv_vs.w);
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

__global__ void __launch_bounds__(head_dim)
    spark_centroid_from_q_kernel(spark::Dims dims, spark::Buffers b) {
  __shared__ __align__(16) float scratch[head_dim];
  const int qb = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int t0 = qb * tile, len = min(tile, dims.rows - t0);
  const int pd = spark::permute_dim(d);
  float c = 0.f;
#pragma unroll 4
  for (int t = 0; t < len; ++t) {
    const std::size_t row = std::size_t(h) * dims.rows + (t0 + t);
    c += float(b.q[row * head_dim + pd]) * b.q_scale[row];
  }
  c /= float(len);
  const float cscale = fmaxf(spark::max_of_block(fabsf(c), scratch) / 127.0f, 1e-8f);
  char* bytes = reinterpret_cast<char*>(scratch);
  bytes[pd] = static_cast<char>(spark::to_int8(c, 1.f / cscale));
  __syncthreads();
  const std::size_t tile_of_head = std::size_t(h) * dims.tiles + qb;
  if (d < head_dim / 16)
    reinterpret_cast<uint4*>(b.centroid + tile_of_head * head_dim)[d] = reinterpret_cast<const uint4*>(bytes)[d];
  if (d == 0) b.centroid_scale[tile_of_head] = cscale;
  b.centroid_mean[(std::size_t(h) * dims.padded + qb) * head_dim + d] = c;
}

__global__ void __launch_bounds__(head_dim)
    spark_reduce_anchor_kernel(spark::Dims dims, spark::Buffers b) {
  const int h = blockIdx.x, d = threadIdx.x;
  float qsum = 0.f, denom = 0.f;
  const int vtiles = (dims.video_tokens + tile - 1) / tile;
  for (int qb = 0; qb < vtiles; ++qb) {
    const int len = min(tile, dims.video_tokens - qb * tile);
    if (b.centroid_scale[std::size_t(h) * dims.tiles + qb] > 2e-8f) {
      qsum = fmaf(b.centroid_mean[(std::size_t(h) * dims.padded + qb) * head_dim + d], float(len), qsum);
      denom += float(len);
    }
  }
  b.anchor[h * head_dim + d] = qsum / fmaxf(denom, 1.f);
  for (int n = dims.tiles; n < dims.padded; ++n) {
    b.pool_k[(std::size_t(h) * dims.padded + n) * head_dim + d] = 0;
    if (d == 0) b.pool_scale[std::size_t(h) * dims.padded + n] = 0.f;
  }
}

template <bool is_fp8_v, bool is_even>
__global__ void __launch_bounds__(threads)
    spark_summarize_kv_kernel(const std::int8_t* k_eng, const float* k_scale_eng, const std::int8_t* v_eng,
                              const std::int32_t* key_perm, const std::int32_t* order, spark::Dims dims,
                              spark::Buffers b) {
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    unsigned char v_in[tile * head_dim];
    uint32_t vt[head_dim * vt_stride];
  } smem;
  __shared__ spark::SummaryScratch sc;

  const int kb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, dims.rows - t0);

  float km_d = 0.f, a_d = 0.f;
  if (tid < head_dim) {
    km_d = b.k_mean[h * head_dim + tid];
    a_d = b.anchor[h * head_dim + tid];
    sc.k_mean[tid] = km_d;
    sc.anchor[tid] = a_d;
  }
  __syncthreads();

  const std::size_t k_first = (std::size_t(h) * dims.tiles + kb) * tile;
  for (int p = warp; p < tile; p += warps) {
    const int s = key_of(p);
    if (s < len) {
      float x[4];
      if constexpr (is_even) {
        const int e = spark::map_row(t0 + s, key_perm, order, dims.rows, dims.video_tokens, h);
        if (lane == 0) sc.e_row[s] = e;
        const std::size_t src_row = std::size_t(e) * dims.heads + h;
        unpack_s8x4(*reinterpret_cast<const uint32_t*>(k_eng + src_row * head_dim + 4 * lane), k_scale_eng[src_row], x);
        *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = pack_bf16x4(x);
        float diff[4] = {x[0] - sc.k_mean[4 * lane + 0], x[1] - sc.k_mean[4 * lane + 1],
                         x[2] - sc.k_mean[4 * lane + 2], x[3] - sc.k_mean[4 * lane + 3]};
        float ksc = 0.f;
        const uint32_t kw = quantize_spark_row(diff, ksc);
        if (lane == 0) b.k_scale[k_first + p] = make_float2(ksc, 0.f);
        *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane)) = kw;
      } else {
        unpack_s8x4(*reinterpret_cast<const uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane)),
                    b.k_scale[k_first + p].x, x);
        for (int c = 0; c < 4; ++c) x[c] += sc.k_mean[4 * lane + c];
        *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = pack_bf16x4(x);
      }
    } else {
      if (lane == 0) b.k_scale[k_first + p] = make_float2(0.f, spark::k_neg);
      *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + spark::permute_dim(4 * lane)) = 0u;
    }
  }
  __syncthreads();

  float pm_acc = 0.f;
  __nv_bfloat16 sk_bf = __float2bfloat16(0.f);
  spark::summarize_tile_keys<warps, true>(smem.bf16, sc.anchor, sc.scores, sc.reduce, sc.smax, sc.sden, sc.slm, len,
                                          tid, warp, lane, a_d, sk_bf, pm_acc);
  if (tid < head_dim) b.pool_mean[(std::size_t(h) * dims.padded + kb) * head_dim + tid] = pm_acc / float(len);

  const float pscale = spark::quantize_row_s8_128(
      pm_acc / float(len) - km_d, sc.reduce, tid, 1e-12f, b.pool_k + (std::size_t(h) * dims.padded + kb) * head_dim);
  if (tid == 0) b.pool_scale[std::size_t(h) * dims.padded + kb] = pscale;
  __syncthreads();

  const int physical = (kb / tile) * tile + slot_of(kb % tile);
  const float k_scale = spark::quantize_row_s8_128(
      __bfloat162float(sk_bf) - km_d, sc.reduce, tid, 1e-8f,
      b.summary_k + (std::size_t(h) * dims.padded + physical) * head_dim);
  if (tid == 0) b.summary_scale[std::size_t(h) * dims.padded + physical] = make_float2(k_scale, sc.slm);
  __syncthreads();

  std::int8_t* v_tile = b.v_t + (std::size_t(h) * dims.tiles + kb) * (head_dim * tile);
  if constexpr (is_even) {
    for (int i = warp; i < len; i += warps) {
      const int e = sc.e_row[i];
      *reinterpret_cast<uint32_t*>(smem.v_in + i * head_dim + 4 * lane) =
          *reinterpret_cast<const uint32_t*>(v_eng + (std::size_t(e) * dims.heads + h) * head_dim + 4 * lane);
    }
  } else {
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int idx = rep * threads + tid;
      const int r = idx >> 3;
      const uint4 w = r < len ? reinterpret_cast<const uint4*>(v_tile)[idx] : make_uint4(0u, 0u, 0u, 0u);
      reinterpret_cast<uint4*>(smem.v_in)[idx] = w;
    }
  }
  __syncthreads();

  uint32_t vq[tile / 4];
  if (tid < head_dim) {
    float sv_unit = 0.f;
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = g * 4 + j;
        const std::int8_t vb = i < len ? static_cast<std::int8_t>(smem.v_in[i * head_dim + tid]) : std::int8_t(0);
        if (i < len) {
          const float vf_u = is_fp8_v ? e4m3_to_s8_unit(vb) : float(vb);
          sv_unit = fmaf(sc.scores[i], vf_u, sv_unit);
        }
        word |= static_cast<uint32_t>(static_cast<std::uint8_t>(vb)) << (j * 8);
      }
      vq[g] = word;
    }
    sv_unit /= sc.sden;
    std::int8_t sv_q = spark::to_int8(sv_unit, 1.f);
    if constexpr (is_fp8_v) sv_q = spark::s8_to_e4m3(sv_q);
    std::int8_t* sv_row = b.summary_v + ((std::size_t(h) * (dims.padded / tile) + (kb / tile)) * head_dim + tid) * tile;
    sv_row[kb % tile] = sv_q;
    if (kb == dims.tiles - 1) {
      const int rem = dims.tiles % tile;
      if (rem != 0) {
        for (int col = rem; col < tile; ++col) sv_row[col] = 0;
      }
    }
  }
  __syncthreads();
  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) smem.vt[tid * vt_stride + g] = vq[g];
  }
  __syncthreads();
  store_vt_tile(smem.vt, v_tile, tid);
}

__global__ void __launch_bounds__(head_dim)
    spark_update_lagged_stats_kernel(const float* pool_mean, int tiles, int padded, const float* v_peak_next,
                                     float* lagged_k_mean, float* lagged_v_peak) {
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int kb = 0; kb < tiles; ++kb) ksum += pool_mean[(std::size_t(h) * padded + kb) * head_dim + d];
  lagged_k_mean[h * head_dim + d] = ksum / float(tiles);
  lagged_v_peak[h * head_dim + d] = v_peak_next[h * head_dim + d];
}

template <bool is_fp8_v, bool is_tail>
__global__ void __launch_bounds__(warps * 32)
    spark_even_pack_kernel(QkvChunkView src, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                           const __nv_bfloat16* rope, float eps, int start_row, int count, int queries, int heads,
                           int total_heads, int head_offset, const std::int32_t* sample_slot,
                           const float* v_peak_lagged, std::int8_t* q_eng, float* q_scale_eng,
                           __nv_bfloat16* q_samples_bf16, std::int8_t* k_eng, float* k_scale_eng,
                           std::int8_t* v_eng, float* v_peak_next) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, count - blk_r0);
  const std::size_t tail_rh = std::size_t(count) * total_heads;
  const std::int8_t* tail_base = reinterpret_cast<const std::int8_t*>(src.q);
  const float4 vp = *reinterpret_cast<const float4*>(v_peak_lagged + h * head_dim + 4 * lane);
  const float inv0 = 127.f / fmaxf(vp.x * k_v_headroom, 1e-6f);
  const float inv1 = 127.f / fmaxf(vp.y * k_v_headroom, 1e-6f);
  const float inv2 = 127.f / fmaxf(vp.z * k_v_headroom, 1e-6f);
  const float inv3 = 127.f / fmaxf(vp.w * k_v_headroom, 1e-6f);
  float top[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = start_row + local_r;
    const std::size_t row_h = std::size_t(e) * heads + h;
    const std::size_t tail_row = std::size_t(local_r) * total_heads + (head_offset + h);

    if constexpr (is_tail) {
      if (lane == 0) q_scale_eng[row_h] = 1e-8f;
      *reinterpret_cast<uint32_t*>(q_eng + row_h * head_dim + spark::permute_dim(4 * lane)) = 0u;
      const int slot = sample_slot[e];
      if (slot >= 0) {
        *reinterpret_cast<uint2*>(q_samples_bf16 + (std::size_t(slot) * heads + h) * head_dim + 4 * lane) = make_uint2(0u, 0u);
      }
    } else {
      float qx[4] = {0.f, 0.f, 0.f, 0.f};
      uint2 packed = make_uint2(0u, 0u);
      if (e < queries) {
        load_chunk_qk(src.q, src.row_stride, local_r, e, h, q_norm, rope, eps, lane, qx);
        packed = pack_bf16x4(qx);
        unpack_bf16x4(packed, qx);
      }
      const int slot = sample_slot[e];
      if (slot >= 0) {
        *reinterpret_cast<uint2*>(q_samples_bf16 + (std::size_t(slot) * heads + h) * head_dim + 4 * lane) = packed;
      }
      float qsc = 0.f;
      const uint32_t qw = quantize_spark_row(qx, qsc);
      if (lane == 0) q_scale_eng[row_h] = qsc;
      *reinterpret_cast<uint32_t*>(q_eng + row_h * head_dim + spark::permute_dim(4 * lane)) = qw;
    }

    {
      float kx[4];
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 0, lane, kx);
      } else {
        load_chunk_qk(src.k, src.row_stride, local_r, e, h, k_norm, rope, eps, lane, kx);
        unpack_bf16x4(pack_bf16x4(kx), kx);
      }
      float ksc = 0.f;
      const uint32_t kw = quantize_spark_row(kx, ksc);
      if (lane == 0) k_scale_eng[row_h] = ksc;
      *reinterpret_cast<uint32_t*>(k_eng + row_h * head_dim + 4 * lane) = kw;
    }

    {
      float v[4];
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 1, lane, v);
      } else {
        const uint2 vraw = *reinterpret_cast<const uint2*>(src.v + std::size_t(local_r) * src.row_stride + std::size_t(h) * head_dim + 4 * lane);
        unpack_bf16x4(vraw, v);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      *reinterpret_cast<uint32_t*>(v_eng + row_h * head_dim + 4 * lane) =
          pack_spark_v_word<is_fp8_v>(v, inv0, inv1, inv2, inv3);
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
}

__global__ void __launch_bounds__(threads)
    spark_even_gather_q_kernel(const std::int8_t* q_eng, const float* q_scale_eng, const std::int32_t* query_perm,
                               const std::int32_t* order, spark::Dims dims, spark::Buffers b) {
  __shared__ __align__(16) __nv_bfloat16 staged[tile * head_dim];
  __shared__ __align__(16) float scratch[head_dim];
  const int qb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, dims.rows - t0);
  const int pd4 = spark::permute_dim(4 * lane);

  for (int t = warp; t < len; t += warps) {
    const int e = spark::map_row(t0 + t, query_perm, order, dims.rows, dims.video_tokens, h);
    const std::size_t dst_row = std::size_t(h) * dims.rows + (t0 + t);
    if (e < dims.queries) {
      const std::size_t src_row = std::size_t(e) * dims.heads + h;
      const float sc = q_scale_eng[src_row];
      const uint32_t w = *reinterpret_cast<const uint32_t*>(q_eng + src_row * head_dim + pd4);
      *reinterpret_cast<uint32_t*>(b.q + dst_row * head_dim + pd4) = w;
      if (lane == 0) b.q_scale[dst_row] = sc;
      float qx[4];
      unpack_s8x4(w, sc, qx);
      *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = pack_bf16x4(qx);
    } else {
      *reinterpret_cast<uint32_t*>(b.q + dst_row * head_dim + pd4) = 0u;
      if (lane == 0) b.q_scale[dst_row] = 1e-8f;
      *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();
  float c = 0.f;
  if (tid < head_dim) {
#pragma unroll 4
    for (int t = 0; t < len; ++t) c += __bfloat162float(staged[t * head_dim + tid]);
    c /= float(len);
    scratch[tid] = fabsf(c);
  }
  __syncthreads();
  const float cscale = fmaxf(reduce_max128(scratch, tid) / 127.0f, 1e-8f);
  __syncthreads();
  char* bytes = reinterpret_cast<char*>(scratch);
  if (tid < head_dim) bytes[spark::permute_dim(tid)] = static_cast<char>(spark::to_int8(c, 1.f / cscale));
  __syncthreads();
  const std::size_t tile_of_head = std::size_t(h) * dims.tiles + qb;
  if (tid < head_dim / 16)
    reinterpret_cast<uint4*>(b.centroid + tile_of_head * head_dim)[tid] = reinterpret_cast<const uint4*>(bytes)[tid];
  if (tid == 0) b.centroid_scale[tile_of_head] = cscale;
  if (tid < head_dim) b.centroid_mean[(std::size_t(h) * dims.padded + qb) * head_dim + tid] = c;
}

template <class Fn>
void dispatch_dense_path(Path path, Fn&& fn) {
  switch (path) {
    case Path::mma_fp8:
    case Path::mma_fp4: fn(std::integral_constant<Path, Path::mma_fp8>{}); return;
    case Path::mma_int8: fn(std::integral_constant<Path, Path::mma_int8>{}); return;
    case Path::mma_int8_f16: fn(std::integral_constant<Path, Path::mma_int8_f16>{}); return;
  }
}

template <class Fn>
void dispatch_bool(bool flag, Fn&& fn) {
  if (flag) fn(std::true_type{});
  else fn(std::false_type{});
}

template <bool is_tail>
void launch_dense_scatter(const DenseCtx& ctx, const QkvChunkView& src, int start_row, int count,
                          cudaStream_t stream) {
  const dim3 grid(div_up(count, tile), ctx.heads);
  dispatch_dense_path(ctx.path, [&](auto tag) {
    constexpr Path P = decltype(tag)::value;
    auto run = [&](auto reuse_v_scale) {
      dense_scatter_kernel<P, decltype(reuse_v_scale)::value, is_tail><<<grid, warps * 32, 0, stream>>>(
          src, is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
          is_tail ? 0.f : ctx.eps, start_row, count, ctx.rows, ctx.queries, ctx.heads, ctx.total_heads,
          ctx.head_offset, ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp, ctx.v_peak_next);
    };
    if constexpr (is_8bit(P)) dispatch_bool(ctx.reuse_kv_stats, run);
    else run(std::false_type{});
  });
  CUDA_CHECK(cudaGetLastError());
}

template <bool is_tail>
void launch_spark_consume(const SparkCtx& ctx, const QkvChunkView& src, int start_row, int count,
                          cudaStream_t stream) {
  const dim3 grid(div_up(count, tile), ctx.dims.heads);
  dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
    if (ctx.odd_cached) {
      spark_odd_scatter_kernel<decltype(fp8)::value, is_tail><<<grid, warps * 32, 0, stream>>>(
          src, is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
          is_tail ? 0.f : ctx.eps, start_row, count, ctx.dims, ctx.total_heads, ctx.head_offset, ctx.inv_q,
          ctx.inv_k, ctx.b, ctx.v_peak_next);
    } else {
      spark_even_pack_kernel<decltype(fp8)::value, is_tail><<<grid, warps * 32, 0, stream>>>(
          src, is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
          is_tail ? 0.f : ctx.eps, start_row, count, ctx.dims.queries, ctx.dims.heads, ctx.total_heads,
          ctx.head_offset, ctx.sample_slot, ctx.lagged_v_peak, ctx.q_eng, ctx.q_scale_eng, ctx.q_samples_bf16,
          ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.v_peak_next);
    }
  });
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t dense_workspace_bytes(Path path, int rows, int heads, bool unaliased) {
  const std::size_t base = round_up(dense_bytes(path, rows, heads), 256);
  const std::size_t q_bytes = round_up(std::size_t(heads) * rows * head_dim, 256);
  const std::size_t qs_bytes = round_up(std::size_t(heads) * rows * sizeof(float), 256);
  const std::size_t v_tmp = unaliased ? round_up(std::size_t(rows) * heads * head_dim * sizeof(__nv_bfloat16), 256) : 0;
  return base + q_bytes + qs_bytes + v_tmp;
}

std::size_t spark_workspace_bytes(int rows, int sparse_rows, int heads, bool unaliased) {
  const spark::Dims dims = spark::make_dims(rows, rows, heads, std::max(1, sparse_rows), 0.2f);
  const spark::Buffers b0 = spark::carve(nullptr, dims);
  const std::size_t inv_bytes = 2 * round_up(std::size_t(heads) * rows * sizeof(std::int32_t), 256);
  const std::size_t odd_total = round_up(b0.bytes, 256) + inv_bytes;

  const std::size_t rb_bytes = sparse_rows >= k_spark_min_sparse_rows ? round_up(reblock_bytes(sparse_rows, heads), 256) : 0;
  const std::size_t vt_off = reinterpret_cast<std::uintptr_t>(b0.v_t);
  const std::size_t even_q_off = std::max(rb_bytes, vt_off);
  const int sample_cnt = std::max(1, sparse_rows / tile);

  const std::size_t q_eng_b = round_up(std::size_t(dims.tiles) * tile * heads * head_dim, 256);
  const std::size_t sc_b = round_up(std::size_t(rows) * heads * sizeof(float), 256);
  const std::size_t qs_bf16_b = round_up(std::size_t(sample_cnt) * heads * head_dim * sizeof(__nv_bfloat16), 256);
  const std::size_t kv_eng_b = unaliased ? 2 * round_up(std::size_t(rows) * heads * head_dim, 256) : 0;
  const std::size_t even_total = even_q_off + q_eng_b + 2 * sc_b + qs_bf16_b + kv_eng_b;
  return std::max(odd_total, even_total);
}

void extract_reuse_kv_chunk(const QkvChunkView& qkv, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                            float eps, int chunk_r0, int chunk_len, int active_rows, int rows, int heads,
                            __nv_bfloat16* reuse_kv, cudaStream_t stream, int total_heads, int head_offset) {
  const int e0 = std::max(chunk_r0, active_rows);
  const int e1 = std::min(chunk_r0 + chunk_len, rows);
  if (e1 <= e0) return;
  const int eff_total = total_heads > 0 ? total_heads : heads;
  const int reusable = rows - active_rows;
  const std::size_t rh = std::size_t(reusable) * eff_total;
  extract_reuse_kv_chunk_kernel<<<dim3(e1 - e0, div_up(heads, warps)), warps * 32, 0, stream>>>(
      qkv, k_norm, rope, eps, chunk_r0, e0, active_rows, heads, eff_total, head_offset, rh,
      reinterpret_cast<std::int8_t*>(reuse_kv));
  CUDA_CHECK(cudaGetLastError());
}

DenseCtx dense_begin(Path path, int rows, int queries, int heads, bool has_lagged, void* workspace,
                     const std::int32_t* dense_order, const std::int32_t* dense_inv, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, __nv_bfloat16* attn_buf,
                     float* lagged_k_mean, float* lagged_v_peak, float* v_peak_next, cudaStream_t stream,
                     bool unaliased, int total_heads, int head_offset) {
  const bool reuse_kv_stats = has_lagged && is_8bit(path);
  const int eff_total = total_heads > 0 ? total_heads : heads;
  DenseCtx ctx{
      .path = path, .rows = rows, .queries = queries, .heads = heads, .total_heads = eff_total,
      .head_offset = head_offset, .tiles = div_up(rows, tile), .reuse_kv_stats = reuse_kv_stats,
      .ops = carve_dense(path, workspace, rows, heads), .dense_order = dense_order, .dense_inv = dense_inv,
      .q_norm = q_norm, .k_norm = k_norm, .rope = rope, .eps = eps, .v_bf16_tmp = attn_buf,
      .lagged_k_mean = lagged_k_mean, .lagged_v_peak = lagged_v_peak, .v_peak_next = v_peak_next,
  };
  char* tail = static_cast<char*>(workspace) + round_up(dense_bytes(path, rows, heads), 256);
  const std::size_t q_bytes = round_up(std::size_t(heads) * rows * head_dim, 256);
  const std::size_t qs_bytes = round_up(std::size_t(heads) * rows * sizeof(float), 256);
  ctx.ops.q = reinterpret_cast<std::int8_t*>(tail);
  ctx.ops.q_scale = reinterpret_cast<float*>(tail + q_bytes);
  if (unaliased) ctx.v_bf16_tmp = reinterpret_cast<__nv_bfloat16*>(tail + q_bytes + qs_bytes);

  CUDA_CHECK(cudaMemsetAsync(v_peak_next, 0, std::size_t(heads) * head_dim * sizeof(float), stream));
  if (reuse_kv_stats) {
    init_stats_from_lagged_kernel<<<heads, head_dim, 0, stream>>>(lagged_k_mean, lagged_v_peak, ctx.ops.k_mean,
                                                                  ctx.ops.v_scale, dense_v_max(path), k_v_headroom);
    CUDA_CHECK(cudaGetLastError());
  }
  return ctx;
}

void dense_consume_chunk(const DenseCtx& ctx, const QkvChunkView& qkv, int chunk_r0, int chunk_len,
                         cudaStream_t stream) {
  if (chunk_len <= 0) return;
  if (chunk_r0 == 0 && !ctx.reuse_kv_stats) {
    const int n_tiles = div_up(chunk_len, tile);
    chunk0_k_tile_sum_kernel<<<dim3(n_tiles, ctx.heads), warps * 32, 0, stream>>>(
        qkv, ctx.k_norm, ctx.rope, ctx.eps, chunk_len, ctx.ops.k_sum, nullptr);
    CUDA_CHECK(cudaGetLastError());
    chunk0_k_reduce_kernel<<<ctx.heads, head_dim, 0, stream>>>(ctx.ops.k_sum, n_tiles, chunk_len, ctx.ops.k_mean,
                                                               nullptr, nullptr, 1.f, 1.f);
    CUDA_CHECK(cudaGetLastError());
  }
  launch_dense_scatter<false>(ctx, qkv, chunk_r0, chunk_len, stream);
}

void dense_consume_reuse_tail(const DenseCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int reusable = ctx.rows - ctx.queries;
  if (reusable <= 0) return;
  launch_dense_scatter<true>(ctx, QkvChunkView{reuse_kv, nullptr, nullptr, 0}, ctx.queries, reusable, stream);
}

void dense_finish_and_run(const DenseCtx& ctx, Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads) {
  const int eff_out_heads = out_heads > 0 ? out_heads : ctx.total_heads;
  if (ctx.rows < ctx.tiles * tile) {
    dispatch_dense_path(ctx.path, [&](auto tag) {
      dense_pad_last_tile_kernel<decltype(tag)::value><<<ctx.heads, warps * 32, 0, stream>>>(ctx.rows, ctx.tiles, ctx.ops);
    });
    CUDA_CHECK(cudaGetLastError());
  }
  dense_save_stats_kernel<<<ctx.heads, head_dim, 0, stream>>>(
      ctx.ops.k_mean, ctx.v_peak_next, ctx.ops.v_scale, ctx.lagged_k_mean, ctx.lagged_v_peak,
      !ctx.reuse_kv_stats && (ctx.path == Path::mma_fp8 || ctx.path == Path::mma_fp4), dense_v_max(ctx.path));
  CUDA_CHECK(cudaGetLastError());

  if (ctx.reuse_kv_stats) {
    dense_transpose_v_inplace_kernel<<<dim3(ctx.heads, ctx.tiles), warps * 32, 0, stream>>>(
        static_cast<unsigned char*>(ctx.ops.v), ctx.rows, ctx.tiles,
        ctx.path == Path::mma_int8 ? ctx.ops.v_peak : nullptr, ctx.ops.v_scale);
  } else {
    const dim3 grid(ctx.heads, ctx.tiles);
    dispatch_dense_path(ctx.path, [&](auto tag) {
      dense_quantize_v_from_bf16_kernel<decltype(tag)::value><<<grid, warps * 32, 0, stream>>>(
          ctx.v_bf16_tmp, ctx.dense_order, ctx.rows, ctx.heads, ctx.tiles, ctx.ops);
    });
  }
  CUDA_CHECK(cudaGetLastError());

  Source src{};
  src.queries = ctx.queries;
  if (ctx.path == Path::mma_fp4) {
    repack_dense_int8_to_fp4_120a(ctx.ops, ctx.rows, ctx.heads, stream);
    run_dense_fp4_120a(src, ctx.dense_order, ctx.rows, ctx.heads, ctx.ops,
                       Shape{shape.warps > 8 ? 8 : shape.warps, 3}, Fp4PvMode::fp8, out, stream, eff_out_heads);
    return;
  }
  run_dense(ctx.path, src, ctx.dense_order, ctx.rows, ctx.heads, ctx.ops, shape, out, stream, eff_out_heads);
}

SparkCtx spark_begin(Path path, int rows, int queries, int heads, int video_tokens, float topk, bool odd_cached,
                     bool has_lagged, void* workspace, __nv_bfloat16* attn_buf, const std::int32_t* order,
                     const std::int32_t* q_samples, const std::int32_t* sample_slot, int sample_count,
                     std::int32_t* query_perm, std::int32_t* key_perm, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, float* lagged_k_mean,
                     float* lagged_v_peak, float* v_peak_next, cudaStream_t stream,
                     bool unaliased, int total_heads, int head_offset) {
  const spark::Dims dims = spark::make_dims(rows, queries, heads, video_tokens, topk);
  const int eff_total = total_heads > 0 ? total_heads : heads;
  SparkCtx ctx{
      .path = path, .is_fp8_v = (path == Path::mma_fp8 || path == Path::mma_fp4) && ptx::device_has_fp8(),
      .odd_cached = odd_cached, .has_lagged = has_lagged, .total_heads = eff_total, .head_offset = head_offset,
      .dims = dims, .b = spark::carve(workspace, dims), .workspace = workspace, .order = order, .q_samples = q_samples,
      .sample_slot = sample_slot, .sample_count = sample_count, .query_perm = query_perm, .key_perm = key_perm,
      .q_norm = q_norm, .k_norm = k_norm, .rope = rope, .eps = eps,
      .lagged_k_mean = lagged_k_mean, .lagged_v_peak = lagged_v_peak, .v_peak_next = v_peak_next,
  };
  CUDA_CHECK(cudaMemsetAsync(v_peak_next, 0, std::size_t(heads) * head_dim * sizeof(float), stream));

  if (odd_cached) {
    char* tail = static_cast<char*>(workspace) + round_up(ctx.b.bytes, 256);
    const std::size_t inv_b = round_up(std::size_t(heads) * rows * sizeof(std::int32_t), 256);
    ctx.inv_q = reinterpret_cast<std::int32_t*>(tail);
    ctx.inv_k = (query_perm != key_perm) ? reinterpret_cast<std::int32_t*>(tail + inv_b) : nullptr;
    build_spark_inv_perm_kernel<<<dim3(div_up(rows, 256), heads), 256, 0, stream>>>(
        query_perm, key_perm, order, rows, video_tokens, ctx.inv_q, ctx.inv_k);
    CUDA_CHECK(cudaGetLastError());
    if (has_lagged) {
      init_stats_from_lagged_kernel<<<heads, head_dim, 0, stream>>>(lagged_k_mean, lagged_v_peak, ctx.b.k_mean,
                                                                    ctx.b.v_scale, 127.0f, k_v_headroom);
      CUDA_CHECK(cudaGetLastError());
    }
  } else {
    const std::size_t rb_bytes = video_tokens >= k_spark_min_sparse_rows ? round_up(reblock_bytes(video_tokens, heads), 256) : 0;
    const std::size_t vt_off = reinterpret_cast<std::uintptr_t>(ctx.b.v_t) - reinterpret_cast<std::uintptr_t>(workspace);
    char* p = static_cast<char*>(workspace) + std::max(rb_bytes, vt_off);
    ctx.q_eng = reinterpret_cast<std::int8_t*>(p);
    p += round_up(std::size_t(ctx.dims.tiles) * tile * heads * head_dim, 256);
    ctx.q_scale_eng = reinterpret_cast<float*>(p);
    p += round_up(std::size_t(rows) * heads * sizeof(float), 256);
    ctx.k_scale_eng = reinterpret_cast<float*>(p);
    p += round_up(std::size_t(rows) * heads * sizeof(float), 256);
    ctx.q_samples_bf16 = reinterpret_cast<__nv_bfloat16*>(p);
    if (unaliased) {
      p += round_up(std::size_t(std::max(1, sample_count)) * heads * head_dim * sizeof(__nv_bfloat16), 256);
      ctx.k_eng = reinterpret_cast<std::int8_t*>(p);
      p += round_up(std::size_t(rows) * heads * head_dim, 256);
      ctx.v_eng = reinterpret_cast<std::int8_t*>(p);
    } else {
      ctx.k_eng = reinterpret_cast<std::int8_t*>(attn_buf);
      ctx.v_eng = ctx.k_eng + std::size_t(rows) * heads * head_dim;
    }
  }
  return ctx;
}

void spark_consume_chunk(const SparkCtx& ctx, const QkvChunkView& qkv, int chunk_r0, int chunk_len,
                         cudaStream_t stream) {
  if (chunk_len <= 0) return;
  if (chunk_r0 == 0 && !ctx.has_lagged) {
    const int n_tiles = div_up(chunk_len, tile);
    CUDA_CHECK(cudaMemsetAsync(ctx.lagged_v_peak, 0, std::size_t(ctx.dims.heads) * head_dim * sizeof(float), stream));
    chunk0_k_tile_sum_kernel<<<dim3(n_tiles, ctx.dims.heads), warps * 32, 0, stream>>>(
        qkv, ctx.k_norm, ctx.rope, ctx.eps, chunk_len, ctx.b.pool_mean, ctx.lagged_v_peak);
    CUDA_CHECK(cudaGetLastError());
    chunk0_k_reduce_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
        ctx.b.pool_mean, n_tiles, chunk_len, ctx.lagged_k_mean,
        ctx.odd_cached ? ctx.b.v_scale : nullptr, ctx.lagged_v_peak, 127.0f, 2.0f);
    CUDA_CHECK(cudaGetLastError());
    if (ctx.odd_cached) {
      CUDA_CHECK(cudaMemcpyAsync(ctx.b.k_mean, ctx.lagged_k_mean, std::size_t(ctx.dims.heads) * head_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
  }
  launch_spark_consume<false>(ctx, qkv, chunk_r0, chunk_len, stream);
}

void spark_consume_reuse_tail(const SparkCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int reusable = ctx.dims.rows - ctx.dims.queries;
  if (reusable <= 0) return;
  launch_spark_consume<true>(ctx, QkvChunkView{reuse_kv, nullptr, nullptr, 0}, ctx.dims.queries, reusable, stream);
}

void spark_even_reblock(const SparkCtx& ctx, cudaStream_t stream) {
  const Domain domain{.rows = ctx.order, .samples = ctx.q_samples, .video_tokens = ctx.dims.video_tokens,
                      .heads = ctx.dims.heads};
  ChunkedAttnProfile& profile = chunked_attn_profile();
  profile.begin(ChunkedAttnProfile::kReblock, stream, ctx);
  reblock_chunked(ctx.q_samples_bf16, ctx.k_eng, ctx.k_scale_eng, domain, ctx.workspace, ctx.key_perm, stream);
  profile.end(ChunkedAttnProfile::kReblock, stream, ctx);
}

void spark_finish_and_run(const SparkCtx& ctx, __nv_bfloat16* out, cudaStream_t stream, int out_heads) {
  const int eff_out_heads = out_heads > 0 ? out_heads : ctx.total_heads;
  const dim3 tile_grid(ctx.dims.tiles, ctx.dims.heads);
  ChunkedAttnProfile& profile = chunked_attn_profile();
  profile.begin(ChunkedAttnProfile::kPrep, stream, ctx);
  if (ctx.odd_cached) {
    spark_centroid_from_q_kernel<<<tile_grid, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    spark_reduce_anchor_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
      spark_summarize_kv_kernel<decltype(fp8)::value, false><<<tile_grid, threads, 0, stream>>>(
          nullptr, nullptr, nullptr, nullptr, nullptr, ctx.dims, ctx.b);
    });
    CUDA_CHECK(cudaGetLastError());
  } else {
    init_stats_from_lagged_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
        ctx.lagged_k_mean, ctx.lagged_v_peak, ctx.b.k_mean, ctx.b.v_scale, 127.0f, k_v_headroom);
    CUDA_CHECK(cudaGetLastError());
    spark_even_gather_q_kernel<<<tile_grid, threads, 0, stream>>>(
        ctx.q_eng, ctx.q_scale_eng, ctx.query_perm, ctx.order, ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    spark_reduce_anchor_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
      spark_summarize_kv_kernel<decltype(fp8)::value, true><<<tile_grid, threads, 0, stream>>>(
          ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.key_perm, ctx.order, ctx.dims, ctx.b);
    });
    CUDA_CHECK(cudaGetLastError());
  }

  spark_update_lagged_stats_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
      ctx.b.pool_mean, ctx.dims.tiles, ctx.dims.padded, ctx.v_peak_next, ctx.lagged_k_mean, ctx.lagged_v_peak);
  CUDA_CHECK(cudaGetLastError());
  profile.end(ChunkedAttnProfile::kPrep, stream, ctx);

  profile.begin(ChunkedAttnProfile::kRoute, stream, ctx);
  spark::route(ctx.dims, ctx.b, stream);
  profile.end(ChunkedAttnProfile::kRoute, stream, ctx);

  profile.begin(ChunkedAttnProfile::kMha, stream, ctx);
  spark::run_exact(ctx.dims, ctx.query_perm, ctx.order, ctx.b, out, ctx.path, stream, ctx.is_fp8_v, eff_out_heads);
  profile.end(ChunkedAttnProfile::kMha, stream, ctx);
}

}
