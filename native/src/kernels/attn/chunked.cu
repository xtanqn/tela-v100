#include "kernels/attn/chunked.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/attn/spark/reblock.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#if defined(TELA_HAVE_SOLATTN)
#include "kernels/attn/attn.h"
#include "solattn_route.h"
#include "solattn_sparse.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace tela::attn::chunked {
namespace {

constexpr int warps = 8, threads = warps * 32;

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
                             float eps, int chunk_len, float* tile_sums) {
  tela::kernels::pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float smem[warps][head_dim];
  const int r0 = t * tile, len = min(tile, chunk_len - r0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = warp; i < len; i += warps) {
    const int e = r0 + i;
    float x[4];
    load_chunk_qk(qkv.k, qkv.row_stride, e, e, h, k_norm, rope, eps, lane, x);
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] += x[c];
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) smem[warp][4 * lane + c] = acc[c];
  __syncthreads();
  if (tid < head_dim) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w) sum += smem[w][tid];
    tile_sums[(std::size_t(h) * gridDim.x + t) * head_dim + tid] = sum;
  }
  tela::kernels::pdl_launch_dependents();
}

__device__ __forceinline__ void reduce_ksum_cta(float (&smem)[4][head_dim], const float (&ksum)[4], float* dst,
                                                int tid, int warp, int lane) {
  __syncthreads();
  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) smem[warp][4 * lane + c] = ksum[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) smem[warp - 4][4 * lane + c] += ksum[c];
  }
  __syncthreads();
  if (tid < head_dim) {
    dst[tid] += smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
  }
}

__global__ void __launch_bounds__(head_dim)
    reduce_k_tiles_kernel(const float* tile_sums, int n_tiles, int row_count, float* k_mean_out) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  for (int t = 0; t < n_tiles; ++t) sum += tile_sums[(std::size_t(h) * n_tiles + t) * head_dim + d];
  k_mean_out[h * head_dim + d] = sum / float(row_count);
  tela::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(head_dim)
    init_stats_from_lagged_kernel(const float* lagged_k_mean, const float* lagged_v_peak, float* dst_k_mean,
                                  float* dst_v_scale, float v_div, float mult, float* tile_v_peak, int tiles) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  const int idx = h * head_dim + d;
  if (dst_k_mean) dst_k_mean[idx] = lagged_k_mean[idx];
  const float vp = fmaxf(lagged_v_peak[idx] * mult, 1e-6f);
  if (dst_v_scale) dst_v_scale[idx] = vp / v_div;
  if (tile_v_peak) {
    for (int t = 0; t < tiles; ++t) tile_v_peak[(std::size_t(h) * tiles + t) * head_dim + d] = vp;
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path, bool reuse_v_scale, bool is_tail>
__global__ void __launch_bounds__(warps * 32)
    dense_scatter_kernel(QkvChunkView src, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                         const __nv_bfloat16* rope, float eps, int start_row, int count, int rows, int queries,
                         int heads, int total_heads, int head_offset, int tiles, const std::int32_t* dense_inv,
                         DenseOperands ops, __nv_bfloat16* v_bf16_tmp, float* v_peak_next) {
  tela::kernels::pdl_wait();
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[(reuse_v_scale && path == Path::mma_int8) ? tile * head_dim : 8];
    unsigned char v_in[(reuse_v_scale && path != Path::mma_int8) ? tile * head_dim : 16];
    uint32_t vt[reuse_v_scale ? head_dim * k_vt8_stride : 4];
  } smem_v;
  __shared__ float v_smem[4][head_dim];
  __shared__ int tile_id_s;
  __shared__ int same_tile_s;

  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, count - blk_r0);
  const std::size_t tail_rh = std::size_t(count) * total_heads;
  const std::int8_t* tail_base = reinterpret_cast<const std::int8_t*>(src.q);
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);
  float4 inv_vs{};
  bool all_same = false;
  if constexpr (reuse_v_scale) {
    const float4 vs = *reinterpret_cast<const float4*>(ops.v_scale + h * head_dim + 4 * lane);
    inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
    all_same = detect_same_tile(dense_inv, h, rows, start_row, blk_r0, len, tid, tile_id_s, same_tile_s);
    if (all_same && len < tile) {
      if constexpr (path == Path::mma_int8) {
        for (int i = len + warp; i < tile; i += warps)
          *reinterpret_cast<uint2*>(smem_v.sv + i * head_dim + 4 * lane) = make_uint2(0u, 0u);
      } else {
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
          reinterpret_cast<uint4*>(smem_v.v_in)[rep * threads + tid] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
    }
  }
  float top[4] = {0.f, 0.f, 0.f, 0.f};
  float ksum[4] = {0.f, 0.f, 0.f, 0.f};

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
#pragma unroll
      for (int c = 0; c < 4; ++c) ksum[c] += kx[c];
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
    if constexpr (path == Path::mma_int8_f16) {
      const __half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
      *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + ((std::size_t(h) * tiles + t) * tile + key) * head_dim +
                                4 * lane) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    } else if constexpr (reuse_v_scale) {
      if constexpr (path == Path::mma_int8) {
        if (all_same) {
          *reinterpret_cast<uint2*>(smem_v.sv + key * head_dim + 4 * lane) = vraw;
        } else {
          const uint32_t w = static_cast<uint32_t>(dense_v_code(path, v[0] * inv_vs.x)) |
                             (static_cast<uint32_t>(dense_v_code(path, v[1] * inv_vs.y)) << 8) |
                             (static_cast<uint32_t>(dense_v_code(path, v[2] * inv_vs.z)) << 16) |
                             (static_cast<uint32_t>(dense_v_code(path, v[3] * inv_vs.w)) << 24);
          auto* v_tile = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
          v_tile[(4 * lane + 0) * tile + key] = static_cast<unsigned char>(w & 0xffu);
          v_tile[(4 * lane + 1) * tile + key] = static_cast<unsigned char>((w >> 8) & 0xffu);
          v_tile[(4 * lane + 2) * tile + key] = static_cast<unsigned char>((w >> 16) & 0xffu);
          v_tile[(4 * lane + 3) * tile + key] = static_cast<unsigned char>((w >> 24) & 0xffu);
        }
      } else {
        const uint32_t w = static_cast<uint32_t>(dense_v_code(path, v[0] * inv_vs.x)) |
                           (static_cast<uint32_t>(dense_v_code(path, v[1] * inv_vs.y)) << 8) |
                           (static_cast<uint32_t>(dense_v_code(path, v[2] * inv_vs.z)) << 16) |
                           (static_cast<uint32_t>(dense_v_code(path, v[3] * inv_vs.w)) << 24);
        if (all_same) {
          *reinterpret_cast<uint32_t*>(smem_v.v_in + key * head_dim + 4 * lane) = w;
        } else {
          auto* v_tile = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
          v_tile[(4 * lane + 0) * tile + key] = static_cast<unsigned char>(w & 0xffu);
          v_tile[(4 * lane + 1) * tile + key] = static_cast<unsigned char>((w >> 8) & 0xffu);
          v_tile[(4 * lane + 2) * tile + key] = static_cast<unsigned char>((w >> 16) & 0xffu);
          v_tile[(4 * lane + 3) * tile + key] = static_cast<unsigned char>((w >> 24) & 0xffu);
        }
      }
    } else {
      *reinterpret_cast<uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane) = vraw;
    }
  }
  if constexpr (reuse_v_scale) {
    if (all_same) {
      __syncthreads();
      if constexpr (path == Path::mma_int8) {
        constexpr int half_g = tile / 8;
        const int ch = tid & (head_dim - 1), half = tid >> 7;
        float pk_half = 0.f;
        const int i_end = min((half + 1) * 32, len);
        for (int i = half * 32; i < i_end; ++i)
          pk_half = fmaxf(pk_half, fabsf(__bfloat162float(smem_v.sv[i * head_dim + ch])));
        if (half) v_smem[0][ch] = pk_half;
        __syncthreads();
        if (!half) {
          const float peak = fmaxf(pk_half, v_smem[0][ch]);
          ops.v_peak[(std::size_t(h) * tiles + tile_id_s) * head_dim + ch] = peak;
          v_smem[0][ch] = peak > 0.f ? 127.f / peak : 0.f;
        }
        __syncthreads();
        const float inv_v = v_smem[0][ch];
        uint32_t vq[half_g];
#pragma unroll
        for (int g = 0; g < half_g; ++g) {
          const int base_i = (half * half_g + g) * 4;
          const float v0 = __bfloat162float(smem_v.sv[(base_i + 0) * head_dim + ch]) * inv_v;
          const float v1 = __bfloat162float(smem_v.sv[(base_i + 1) * head_dim + ch]) * inv_v;
          const float v2 = __bfloat162float(smem_v.sv[(base_i + 2) * head_dim + ch]) * inv_v;
          const float v3 = __bfloat162float(smem_v.sv[(base_i + 3) * head_dim + ch]) * inv_v;
          vq[g] = static_cast<uint32_t>(dense_v_code(Path::mma_int8, v0)) |
                  (static_cast<uint32_t>(dense_v_code(Path::mma_int8, v1)) << 8) |
                  (static_cast<uint32_t>(dense_v_code(Path::mma_int8, v2)) << 16) |
                  (static_cast<uint32_t>(dense_v_code(Path::mma_int8, v3)) << 24);
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < half_g; ++g) smem_v.vt[ch * k_vt8_stride + half * half_g + g] = vq[g];
        __syncthreads();
        store_vt8_tile(smem_v.vt,
                       static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + tile_id_s) * (head_dim * tile),
                       tid);
      } else {
        transpose_store_u8_tile(
            smem_v.v_in, smem_v.vt,
            static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + tile_id_s) * (head_dim * tile), tid);
      }
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
  const int t_slot = (start_row + blk_r0) / tile;
  reduce_ksum_cta(v_smem, ksum, ops.k_sum + (std::size_t(h) * tiles + t_slot) * head_dim, tid, warp, lane);
  tela::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(head_dim)
    dense_save_stats_kernel(const float* k_sum, int tiles, int rows, const float* v_peak_next, float* ops_v_scale,
                            float* lagged_k_mean, float* lagged_v_peak, bool write_ops_vscale, float v_div) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  const int idx = h * head_dim + d;
  if (lagged_k_mean && k_sum) {
    float sum = 0.f;
    for (int t = 0; t < tiles; ++t) sum += k_sum[(std::size_t(h) * tiles + t) * head_dim + d];
    lagged_k_mean[idx] = sum / float(rows);
  }
  const float pk = v_peak_next[idx];
  if (lagged_v_peak) lagged_v_peak[idx] = pk;
  if (write_ops_vscale && ops_v_scale) ops_v_scale[idx] = pk > 0.f ? pk / v_div : 1.f;
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    dense_pad_last_tile_kernel(int rows, int tiles, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = tiles - 1;
  const int rem = rows - t * tile;
  for (int key = rem + warp; key < tile; key += warps) {
    const int slot = is_8bit(path) ? slot_of(key) : key;
    const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
    *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) = 0u;
    if (lane == 0) ops.k_scale[at] = make_float2(0.f, -3e38f);
    if constexpr (path == Path::mma_int8_f16) {
      *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + ((std::size_t(h) * tiles + t) * tile + key) * head_dim +
                                4 * lane) = make_uint2(0u, 0u);
    } else {
      auto* v_tile = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
      v_tile[(4 * lane + 0) * tile + key] = 0u;
      v_tile[(4 * lane + 1) * tile + key] = 0u;
      v_tile[(4 * lane + 2) * tile + key] = 0u;
      v_tile[(4 * lane + 3) * tile + key] = 0u;
    }
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    dense_quantize_v_from_bf16_kernel(const __nv_bfloat16* v_bf16_tmp, const std::int32_t* dense_order, int rows,
                                      int heads, int tiles, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = t * tile, len = min(tile, rows - t0);
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[tile * head_dim];
    uint32_t vt[head_dim * k_vt8_stride];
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
    if constexpr (path == Path::mma_fp8 || path == Path::mma_fp4) {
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
    for (int g = 0; g < tile / 4; ++g) smem.vt[tid * k_vt8_stride + g] = vq[g];
  }
  __syncthreads();
  store_vt8_tile(smem.vt, static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile), tid);
  tela::kernels::pdl_launch_dependents();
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

template <bool is_fp8_v, bool is_even, bool from_bf16>
__global__ void __launch_bounds__(threads)
    spark_summarize_kv_kernel(const std::int8_t* k_eng, const float* k_scale_eng, const std::int8_t* v_eng,
                              const __nv_bfloat16* v_bf16, const std::int32_t* key_perm, const std::int32_t* order,
                              spark::Dims dims, spark::Buffers b) {
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    unsigned char v_in[tile * head_dim];
    uint32_t vt[head_dim * k_vt8_stride];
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
  if constexpr (from_bf16) {
    for (int i = warp; i < len; i += warps) {
      const int e = sc.e_row[i];
      *reinterpret_cast<uint2*>(smem.bf16 + i * head_dim + 4 * lane) =
          *reinterpret_cast<const uint2*>(v_bf16 + (std::size_t(e) * dims.heads + h) * head_dim + 4 * lane);
    }
  } else if constexpr (is_even) {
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
    const float inv_vs = from_bf16 ? (1.f / b.v_scale[h * head_dim + tid]) : 1.f;
    float sv_unit = 0.f;
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = g * 4 + j;
        std::int8_t vb = 0;
        if (i < len) {
          if constexpr (from_bf16) {
            const float vf = __bfloat162float(smem.bf16[i * head_dim + tid]);
            sv_unit = fmaf(sc.scores[i], vf, sv_unit);
            vb = spark::to_int8(vf, inv_vs);
          } else {
            vb = static_cast<std::int8_t>(smem.v_in[i * head_dim + tid]);
            const float vf_u = is_fp8_v ? e4m3_to_s8_unit(vb) : float(vb);
            sv_unit = fmaf(sc.scores[i], vf_u, sv_unit);
          }
        }
        word |= static_cast<uint32_t>(static_cast<std::uint8_t>(vb)) << (j * 8);
      }
      if constexpr (from_bf16 && is_fp8_v) word = spark::s8x4_to_e4m3x4(word);
      vq[g] = word;
    }
    sv_unit /= sc.sden;
    std::int8_t sv_q = spark::to_int8(sv_unit, inv_vs);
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
    for (int g = 0; g < tile / 4; ++g) smem.vt[tid * k_vt8_stride + g] = vq[g];
  }
  __syncthreads();
  store_vt8_tile(smem.vt, v_tile, tid);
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

template <bool is_fp8_v, bool is_tail, bool has_lagged>
__global__ void __launch_bounds__(warps * 32)
    spark_even_pack_kernel(QkvChunkView src, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                           const __nv_bfloat16* rope, float eps, int start_row, int count, int queries, int heads,
                           int total_heads, int head_offset, int tiles, const std::int32_t* sample_slot,
                           const float* v_peak_lagged, std::int8_t* q_eng, float* q_scale_eng,
                           __nv_bfloat16* q_samples_bf16, std::int8_t* k_eng, float* k_scale_eng,
                           std::int8_t* v_eng, __nv_bfloat16* v_bf16, float* v_peak_next, float* k_sum_out) {
  __shared__ float v_smem[4][head_dim];
  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, count - blk_r0);
  const std::size_t tail_rh = std::size_t(count) * total_heads;
  const std::int8_t* tail_base = reinterpret_cast<const std::int8_t*>(src.q);
  float inv0 = 0.f, inv1 = 0.f, inv2 = 0.f, inv3 = 0.f;
  if constexpr (has_lagged) {
    const float4 vp = *reinterpret_cast<const float4*>(v_peak_lagged + h * head_dim + 4 * lane);
    inv0 = 127.f / fmaxf(vp.x * k_v_headroom, 1e-6f);
    inv1 = 127.f / fmaxf(vp.y * k_v_headroom, 1e-6f);
    inv2 = 127.f / fmaxf(vp.z * k_v_headroom, 1e-6f);
    inv3 = 127.f / fmaxf(vp.w * k_v_headroom, 1e-6f);
  }
  float top[4] = {0.f, 0.f, 0.f, 0.f};
  float ksum[4] = {0.f, 0.f, 0.f, 0.f};

  for (int i = warp; i < len; i += warps) {
    const int local_r = blk_r0 + i;
    const int e = start_row + local_r;
    const std::size_t row_h = std::size_t(e) * heads + h;
    const std::size_t tail_row = std::size_t(local_r) * total_heads + (head_offset + h);

    if constexpr (is_tail) {
      if (lane == 0) q_scale_eng[row_h] = 1e-8f;
      *reinterpret_cast<uint32_t*>(q_eng + row_h * head_dim + spark::permute_dim(4 * lane)) = 0u;
      const int slot = sample_slot ? sample_slot[e] : -1;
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
      const int slot = sample_slot ? sample_slot[e] : -1;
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
      if constexpr (!has_lagged) {
#pragma unroll
        for (int c = 0; c < 4; ++c) ksum[c] += kx[c];
      }
      float ksc = 0.f;
      const uint32_t kw = quantize_spark_row(kx, ksc);
      if (lane == 0) k_scale_eng[row_h] = ksc;
      *reinterpret_cast<uint32_t*>(k_eng + row_h * head_dim + 4 * lane) = kw;
    }

    {
      float v[4];
      uint2 vraw;
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 1, lane, v);
        if constexpr (!has_lagged) vraw = pack_bf16x4(v);
      } else {
        vraw = *reinterpret_cast<const uint2*>(src.v + std::size_t(local_r) * src.row_stride + std::size_t(h) * head_dim + 4 * lane);
        unpack_bf16x4(vraw, v);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      if constexpr (has_lagged) {
        *reinterpret_cast<uint32_t*>(v_eng + row_h * head_dim + 4 * lane) =
            pack_spark_v_word<is_fp8_v>(v, inv0, inv1, inv2, inv3);
      } else {
        *reinterpret_cast<uint2*>(v_bf16 + row_h * head_dim + 4 * lane) = vraw;
      }
    }
  }
  reduce_vpeak_cta(v_smem, top, v_peak_next + h * head_dim, tid, warp, lane);
  if constexpr (!has_lagged) {
    const int t_slot = (start_row + blk_r0) / tile;
    reduce_ksum_cta(v_smem, ksum, k_sum_out + (std::size_t(h) * tiles + t_slot) * head_dim, tid, warp, lane);
  }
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

template <Path P, bool is_tail>
void launch_dense_scatter_path(const DenseCtx& ctx, const QkvChunkView& src, int start_row, int count, dim3 grid,
                               bool pdl, cudaStream_t stream) {
  auto run = [&](auto reuse_v_scale) {
    CUDA_CHECK(tela::kernels::pdl_launch(
        dense_scatter_kernel<P, decltype(reuse_v_scale)::value, is_tail>, grid, dim3(warps * 32), 0, stream, pdl, src,
        is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
        is_tail ? 0.f : ctx.eps, start_row, count, ctx.rows, ctx.queries, ctx.heads, ctx.total_heads,
        ctx.head_offset, ctx.tiles, ctx.dense_inv, ctx.ops, ctx.v_bf16_tmp, ctx.v_peak_next));
  };
  if constexpr (is_8bit(P)) tela::kernels::dispatch_bool(ctx.reuse_kv_stats, run);
  else run(std::false_type{});
}

template <bool is_tail>
void launch_dense_scatter(const DenseCtx& ctx, const QkvChunkView& src, int start_row, int count,
                          cudaStream_t stream) {
  const dim3 grid(div_up(count, tile), ctx.heads);
  const bool pdl = tela::kernels::device_supports_pdl();
  dispatch_dense_path(ctx.path, [&](auto tag) {
    launch_dense_scatter_path<decltype(tag)::value, is_tail>(ctx, src, start_row, count, grid, pdl, stream);
  });
}

template <bool is_tail>
void launch_spark_consume(const SparkCtx& ctx, const QkvChunkView& src, int start_row, int count,
                          cudaStream_t stream) {
  const dim3 grid(div_up(count, tile), ctx.dims.heads);
  switch (ctx.mode) {
    case SparkMode::odd_direct:
      tela::kernels::dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
        spark_odd_scatter_kernel<decltype(fp8)::value, is_tail><<<grid, warps * 32, 0, stream>>>(
            src, is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
            is_tail ? 0.f : ctx.eps, start_row, count, ctx.dims, ctx.total_heads, ctx.head_offset, ctx.inv_q,
            ctx.inv_k, ctx.b, ctx.v_peak_next);
      });
      break;
    case SparkMode::even_lagged:
      tela::kernels::dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
        spark_even_pack_kernel<decltype(fp8)::value, is_tail, true><<<grid, warps * 32, 0, stream>>>(
            src, is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
            is_tail ? 0.f : ctx.eps, start_row, count, ctx.dims.queries, ctx.dims.heads, ctx.total_heads,
            ctx.head_offset, ctx.dims.tiles, ctx.sample_slot, ctx.lagged_v_peak, ctx.q_eng, ctx.q_scale_eng,
            ctx.q_samples_bf16, ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, nullptr, ctx.v_peak_next, nullptr);
      });
      break;
    case SparkMode::cold_reblock:
    case SparkMode::cold_cached_perm:
      spark_even_pack_kernel<false, is_tail, false><<<grid, warps * 32, 0, stream>>>(
          src, is_tail ? nullptr : ctx.q_norm, is_tail ? nullptr : ctx.k_norm, is_tail ? nullptr : ctx.rope,
          is_tail ? 0.f : ctx.eps, start_row, count, ctx.dims.queries, ctx.dims.heads, ctx.total_heads,
          ctx.head_offset, ctx.dims.tiles, ctx.sample_slot, nullptr, ctx.q_eng, ctx.q_scale_eng, ctx.q_samples_bf16,
          ctx.k_eng, ctx.k_scale_eng, nullptr, ctx.v_bf16, ctx.v_peak_next, ctx.b.pool_mean);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

}

#if defined(TELA_HAVE_SOLATTN)
namespace {

enum class Sm70ChunkedAttnMode : std::uint8_t { off, dense, sparse };

Sm70ChunkedAttnMode sm70_chunked_attn_mode() {
  static const Sm70ChunkedAttnMode mode = [] {
    const char* s = std::getenv("TELA_SM70_ATTN");
    if (!s || !*s) return Sm70ChunkedAttnMode::sparse;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0)
      return Sm70ChunkedAttnMode::off;
    if (std::strcmp(s, "dense") == 0 || std::strcmp(s, "fa2") == 0) return Sm70ChunkedAttnMode::dense;
    return Sm70ChunkedAttnMode::sparse;
  }();
  return mode;
}

float sm70_sol_tau() {
  static const float val = [] {
    const char* s = std::getenv("TELA_SOL_TAU");
    if (!s || !*s) return 0.75f;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    return (end != s && std::isfinite(v) && v >= 0.f) ? v : 0.75f;
  }();
  return val;
}

int sm70_sol_topk() {
  static const int val = [] {
    const char* s = std::getenv("TELA_SOL_TOPK");
    if (!s || !*s) return 32;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return (end != s && v >= 1 && v <= 4096) ? int(v) : 32;
  }();
  return val;
}

bool sm70_chunked_enabled(int rows) {
  return tela::kernels::device_cc() == 70 && sm70_chunked_attn_mode() != Sm70ChunkedAttnMode::off &&
         rows > 0 && rows <= 524288;
}

// Our solattn sparse kernel uses BSHD [rows, heads, head_dim] with row_stride = heads * head_dim.
// Keep all heads in one contiguous slice so the stride matches exactly (no head slicing).
int sm70_o_slice_heads(int rows, int heads) {
  (void)rows;
  return heads;
}

__device__ __forceinline__ __half2 sm70_clamp_f2_to_h2(float a, float b) {
  a = isfinite(a) ? fmaxf(-65504.f, fminf(65504.f, a)) : 0.f;
  b = isfinite(b) ? fmaxf(-65504.f, fminf(65504.f, b)) : 0.f;
  return __floats2half2_rn(a, b);
}

__global__ void __launch_bounds__(128)
    sm70_chunked_consume_chunk_kernel(QkvChunkView qkv, const __nv_bfloat16* __restrict__ q_norm,
                                      const __nv_bfloat16* __restrict__ k_norm, const __nv_bfloat16* __restrict__ rope,
                                      float eps, int chunk_r0, int chunk_len, int rows, int queries, int heads,
                                      __half* __restrict__ q_f16, __half* __restrict__ k_f16,
                                      __half* __restrict__ v_f16) {
  const int warp_id = (int(blockIdx.x) << 2) + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  const int total = chunk_len * heads;
  if (warp_id >= total) return;
  const int h = warp_id / chunk_len;
  const int local_r = warp_id - h * chunk_len;
  const int e = chunk_r0 + local_r;
  if (e >= rows) return;
  const std::size_t dst_off = (std::size_t(e) * heads + h) * head_dim + 4 * lane;

  if (e < queries) {
    float qx[4];
    load_chunk_qk(qkv.q, qkv.row_stride, local_r, e, h, q_norm, rope, eps, lane, qx);
    *reinterpret_cast<__half2*>(q_f16 + dst_off + 0) = sm70_clamp_f2_to_h2(qx[0], qx[1]);
    *reinterpret_cast<__half2*>(q_f16 + dst_off + 2) = sm70_clamp_f2_to_h2(qx[2], qx[3]);
  }
  float kx[4], vx[4];
  load_chunk_qk(qkv.k, qkv.row_stride, local_r, e, h, k_norm, rope, eps, lane, kx);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv.v + std::size_t(local_r) * qkv.row_stride +
                                                std::size_t(h) * head_dim + 4 * lane),
                vx);
  *reinterpret_cast<__half2*>(k_f16 + dst_off + 0) = sm70_clamp_f2_to_h2(kx[0], kx[1]);
  *reinterpret_cast<__half2*>(k_f16 + dst_off + 2) = sm70_clamp_f2_to_h2(kx[2], kx[3]);
  *reinterpret_cast<__half2*>(v_f16 + dst_off + 0) = sm70_clamp_f2_to_h2(vx[0], vx[1]);
  *reinterpret_cast<__half2*>(v_f16 + dst_off + 2) = sm70_clamp_f2_to_h2(vx[2], vx[3]);
}

__global__ void __launch_bounds__(128)
    sm70_chunked_consume_tail_kernel(const std::int8_t* __restrict__ tail_base, int queries, int reusable, int rows,
                                     int heads, int total_heads, int head_offset, __half* __restrict__ k_f16,
                                     __half* __restrict__ v_f16) {
  const int warp_id = (int(blockIdx.x) << 2) + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  const int total = reusable * heads;
  if (warp_id >= total) return;
  const int h = warp_id / reusable;
  const int local_r = warp_id - h * reusable;
  const int e = queries + local_r;
  if (e >= rows) return;
  const std::size_t tail_rh = std::size_t(reusable) * total_heads;
  const std::size_t tail_row = std::size_t(local_r) * total_heads + (head_offset + h);
  float kx[4], vx[4];
  load_reuse_kv_part(tail_base, tail_rh, tail_row, 0, lane, kx);
  load_reuse_kv_part(tail_base, tail_rh, tail_row, 1, lane, vx);
  const std::size_t dst_off = (std::size_t(e) * heads + h) * head_dim + 4 * lane;
  *reinterpret_cast<__half2*>(k_f16 + dst_off + 0) = sm70_clamp_f2_to_h2(kx[0], kx[1]);
  *reinterpret_cast<__half2*>(k_f16 + dst_off + 2) = sm70_clamp_f2_to_h2(kx[2], kx[3]);
  *reinterpret_cast<__half2*>(v_f16 + dst_off + 0) = sm70_clamp_f2_to_h2(vx[0], vx[1]);
  *reinterpret_cast<__half2*>(v_f16 + dst_off + 2) = sm70_clamp_f2_to_h2(vx[2], vx[3]);
}

__global__ void __launch_bounds__(128)
    sm70_chunked_out_bhsd_f16_to_bf16(const __half* __restrict__ in_f16, __nv_bfloat16* __restrict__ out_bf16,
                                      int nq, int kv_rows, int hc, int h0, int eff_out_heads) {
  const int warp_id = (int(blockIdx.x) << 2) + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  const int total = nq * hc;
  if (warp_id >= total) return;
  const int h = warp_id / nq;
  const int e = warp_id - h * nq;
  const std::size_t in_off = (std::size_t(e) * eff_out_heads + (h0 + h)) * head_dim + 4 * lane;
  const std::size_t out_off = (std::size_t(e) * eff_out_heads + (h0 + h)) * head_dim + 4 * lane;
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(in_f16 + in_off + 0));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(in_f16 + in_off + 2));
  *reinterpret_cast<__nv_bfloat162*>(out_bf16 + out_off + 0) = __floats2bfloat162_rn(a.x, a.y);
  *reinterpret_cast<__nv_bfloat162*>(out_bf16 + out_off + 2) = __floats2bfloat162_rn(b.x, b.y);
}

__global__ void sm70_chunked_dense_csr_kernel(int* block_count, int* block_offset, int* column_count,
                                              int* column_index, int heads, int nb) {
  const int total = heads * nb;
  const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int h = idx / nb, j = idx - h * nb;
  block_count[idx] = nb;
  block_offset[idx * nb + j] = j * 64;
  column_count[idx] = 1;
  column_index[idx] = 0;
}

// Sparse Sol-Attn on already-prepared BHSD fp16 q/k/v slices (head-major, b=1).
// Mirrors attn_sol.cu::attend_sol from after prep_qkv, skipping duplicate prep.
void sm70_chunked_sol_fwd(const __half* q, const __half* k, const __half* v, __half* out, int hc, int queries,
                          int rows, void* route_ws, std::size_t route_ws_bytes, cudaStream_t stream) {
  const int nb = solattn::route_num_blocks(rows);
  const std::size_t width = std::size_t(rows) * hc * head_dim;
  const std::size_t h_nb = std::size_t(hc) * nb;
  char* base = static_cast<char*>(route_ws);
  int* block_count = reinterpret_cast<int*>(base);
  base += h_nb * sizeof(int);
  int* block_offset = reinterpret_cast<int*>(base);
  base += h_nb * nb * sizeof(int);
  int* column_count = reinterpret_cast<int*>(base);
  base += h_nb * sizeof(int);
  int* column_index = reinterpret_cast<int*>(base);
  base += h_nb * sizeof(int);
  float* lse = reinterpret_cast<float*>(base);
  base += std::size_t(hc) * rows * sizeof(float);
  int* dcu = reinterpret_cast<int*>(base);
  base += 2 * sizeof(int);
  void* scratch = base;
  const std::size_t scratch_bytes =
      route_ws_bytes - std::size_t(base - static_cast<char*>(route_ws));

  solattn::RouteParams rp{};
  rp.q = q;
  rp.k = k;
  rp.S = rows;
  rp.H = hc;
  rp.D = head_dim;
  rp.tau = sm70_sol_tau();
  rp.neighbor = 1;
  rp.sink_block_begin = 0;
  rp.sink_block_end = 0;
  rp.sink_tokens = 1024;
  rp.topk_k = sm70_sol_topk();
  rp.dense = false;
  solattn::RouteOutputs ro{};
  ro.block_count = block_count;
  ro.block_offset = block_offset;
  ro.column_count = column_count;
  ro.column_index = column_index;
  ro.num_rows = nb;
  ro.nnz_s = nb;
  ro.nnz_v = 1;
  solattn::route_build(rp, ro, scratch, scratch_bytes, stream);
  int cu[2] = {0, rows};
  if (cudaMemcpyAsync(dcu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream) != cudaSuccess)
    throw std::runtime_error("sm70 chunked sol: cu_seqlens upload failed");
  solattn::mha_varlen_fwd_sparse(q, k, v, out, lse, dcu, dcu, block_count, block_offset, column_count, column_index,
                                 1, hc, queries, rows, queries, rows, nb, nb, 1,
                                 1.f / std::sqrt(float(head_dim)), stream);
  CUDA_CHECK(cudaGetLastError());
  (void)width;
}

}  // namespace
#endif  // TELA_HAVE_SOLATTN

std::size_t dense_workspace_bytes(Path path, int rows, int heads, bool unaliased) {
#if defined(TELA_HAVE_SOLATTN)
  if (sm70_chunked_enabled(rows) && heads > 0) {
    const std::size_t q_bytes = round_up(std::size_t(heads) * rows * head_dim * sizeof(__half), 256);
    const std::size_t o_bytes = round_up(std::size_t(sm70_o_slice_heads(rows, heads)) * rows * head_dim * sizeof(__half), 256);
    const int nb = (rows + 63) / 64;
    const std::size_t route_bytes =
        solattn::route_scratch_bytes(rows, sm70_o_slice_heads(rows, heads), head_dim) + 16 +
        std::size_t(sm70_o_slice_heads(rows, heads)) * nb * (nb + 3) * sizeof(int) +
        std::size_t(sm70_o_slice_heads(rows, heads)) * rows * sizeof(float) + 2 * sizeof(int);
    return 3 * q_bytes + o_bytes + round_up(route_bytes, 256);
  }
#endif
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
  const std::size_t kv_eng_b = (unaliased ? 3 : 1) * round_up(std::size_t(rows) * heads * head_dim, 256);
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
#if defined(TELA_HAVE_SOLATTN)
  if (sm70_chunked_enabled(rows) && heads > 0 && (reinterpret_cast<std::uintptr_t>(workspace) & 15) == 0) {
    const std::size_t q_bytes = round_up(std::size_t(heads) * rows * head_dim * sizeof(__half), 256);
    char* ws = static_cast<char*>(workspace);
    DenseCtx ctx{};
    ctx.path = path;
    ctx.rows = rows;
    ctx.queries = queries;
    ctx.heads = heads;
    ctx.total_heads = total_heads > 0 ? total_heads : heads;
    ctx.head_offset = head_offset;
    ctx.q_norm = q_norm;
    ctx.k_norm = k_norm;
    ctx.rope = rope;
    ctx.eps = eps;
    ctx.sm70_f16 = true;
    ctx.q_f16 = reinterpret_cast<__half*>(ws);
    ctx.k_f16 = reinterpret_cast<__half*>(ws + q_bytes);
    ctx.v_f16 = reinterpret_cast<__half*>(ws + 2 * q_bytes);
    ctx.o_f16 = reinterpret_cast<__half*>(ws + 3 * q_bytes);
    ctx.o_f16_heads = sm70_o_slice_heads(rows, heads);
    return ctx;
  }
#endif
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
    CUDA_CHECK(cudaMemsetAsync(ctx.ops.k_sum, 0, std::size_t(heads) * ctx.tiles * head_dim * sizeof(float), stream));
    CUDA_CHECK(tela::kernels::pdl_launch(init_stats_from_lagged_kernel, dim3(heads), dim3(head_dim), 0, stream,
                                         tela::kernels::device_supports_pdl(), lagged_k_mean, lagged_v_peak,
                                         ctx.ops.k_mean, ctx.ops.v_scale, dense_v_max(path), k_v_headroom,
                                         path == Path::mma_int8 ? ctx.ops.v_peak : nullptr, ctx.tiles));
  }
  return ctx;
}

void dense_consume_chunk(const DenseCtx& ctx, const QkvChunkView& qkv, int chunk_r0, int chunk_len,
                         cudaStream_t stream) {
  if (chunk_len <= 0) return;
#if defined(TELA_HAVE_SOLATTN)
  if (ctx.sm70_f16) {
    const int warps_n = chunk_len * ctx.heads;
    sm70_chunked_consume_chunk_kernel<<<div_up(warps_n, 4), 128, 0, stream>>>(
        qkv, ctx.q_norm, ctx.k_norm, ctx.rope, ctx.eps, chunk_r0, chunk_len, ctx.rows, ctx.queries, ctx.heads,
        ctx.q_f16, ctx.k_f16, ctx.v_f16);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  if (chunk_r0 == 0 && !ctx.reuse_kv_stats) {
    const int n_tiles = div_up(chunk_len, tile);
    const bool pdl = tela::kernels::device_supports_pdl();
    CUDA_CHECK(tela::kernels::pdl_launch(chunk0_k_tile_sum_kernel, dim3(n_tiles, ctx.heads), dim3(warps * 32), 0,
                                         stream, pdl, qkv, ctx.k_norm, ctx.rope, ctx.eps, chunk_len, ctx.ops.k_sum));
    CUDA_CHECK(tela::kernels::pdl_launch(reduce_k_tiles_kernel, dim3(ctx.heads), dim3(head_dim), 0, stream, pdl,
                                         ctx.ops.k_sum, n_tiles, chunk_len, ctx.ops.k_mean));
    CUDA_CHECK(cudaMemsetAsync(ctx.ops.k_sum, 0, std::size_t(ctx.heads) * ctx.tiles * head_dim * sizeof(float), stream));
  }
  launch_dense_scatter<false>(ctx, qkv, chunk_r0, chunk_len, stream);
}

void dense_consume_reuse_tail(const DenseCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int reusable = ctx.rows - ctx.queries;
  if (reusable <= 0) return;
#if defined(TELA_HAVE_SOLATTN)
  if (ctx.sm70_f16) {
    const int warps_n = reusable * ctx.heads;
    sm70_chunked_consume_tail_kernel<<<div_up(warps_n, 4), 128, 0, stream>>>(
        reinterpret_cast<const std::int8_t*>(reuse_kv), ctx.queries, reusable, ctx.rows, ctx.heads, ctx.total_heads,
        ctx.head_offset, ctx.k_f16, ctx.v_f16);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  launch_dense_scatter<true>(ctx, QkvChunkView{reuse_kv, nullptr, nullptr, 0}, ctx.queries, reusable, stream);
}

void dense_finish_and_run(const DenseCtx& ctx, Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads) {
  const int eff_out_heads = out_heads > 0 ? out_heads : ctx.total_heads;
#if defined(TELA_HAVE_SOLATTN)
  if (ctx.sm70_f16) {
    if (ctx.queries <= 0 || ctx.rows <= 0) return;
    // Route workspace starts immediately after q/k/v/o fp16 slices (dense_workspace_bytes layout).
    const std::size_t q_bytes = round_up(std::size_t(ctx.heads) * ctx.rows * head_dim * sizeof(__half), 256);
    char* ws = reinterpret_cast<char*>(ctx.q_f16) + 4 * q_bytes;
    const std::size_t route_ws_bytes = dense_workspace_bytes(ctx.path, ctx.rows, ctx.heads, false) - 4 * q_bytes;
    const Sm70ChunkedAttnMode mode = sm70_chunked_attn_mode();
    const int topk = sm70_sol_topk();
    const int n_blocks = (ctx.rows + 63) / 64;
    const bool use_sparse = (mode == Sm70ChunkedAttnMode::sparse) && (ctx.queries == ctx.rows) && (n_blocks > topk);
    for (int h0 = 0; h0 < ctx.heads; h0 += ctx.o_f16_heads) {
      const int hc = std::min(ctx.o_f16_heads, ctx.heads - h0);
      const __half* q = ctx.q_f16 + std::size_t(h0) * head_dim;
      const __half* k = ctx.k_f16 + std::size_t(h0) * head_dim;
      const __half* v = ctx.v_f16 + std::size_t(h0) * head_dim;
      if (use_sparse) {
        sm70_chunked_sol_fwd(q, k, v, ctx.o_f16, hc, ctx.queries, ctx.rows, ws, route_ws_bytes, stream);
      } else {
        // Dense FP16 attention on already prepared BHSD slices via the same solattn sparse kernel
        // with a full-block CSR (every key block selected), avoiding a separate FA2 static library.
        const int nb = solattn::route_num_blocks(ctx.rows);
        const std::size_t h_nb = std::size_t(hc) * nb;
        int* block_count = reinterpret_cast<int*>(ws);
        int* block_offset = reinterpret_cast<int*>(ws + h_nb * sizeof(int));
        int* column_count = reinterpret_cast<int*>(ws + h_nb * sizeof(int) + h_nb * nb * sizeof(int));
        int* column_index = reinterpret_cast<int*>(ws + 2 * h_nb * sizeof(int) + h_nb * nb * sizeof(int));
        float* lse = reinterpret_cast<float*>(ws + 2 * h_nb * sizeof(int) + h_nb * nb * sizeof(int) +
                                              2 * h_nb * sizeof(int));
        int* dcu = reinterpret_cast<int*>(lse + std::size_t(hc) * ctx.rows);
        // Build dense CSR on device: block_count=nb, block_offset[j]=j*64, column_count=1, column_index=0.
        sm70_chunked_dense_csr_kernel<<<div_up(h_nb * nb, 128), 128, 0, stream>>>(block_count, block_offset,
                                                                                  column_count, column_index, hc, nb);
        int cu[2] = {0, ctx.rows};
        if (cudaMemcpyAsync(dcu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream) != cudaSuccess)
          throw std::runtime_error("sm70 chunked dense: cu_seqlens upload failed");
        solattn::mha_varlen_fwd_sparse(q, k, v, ctx.o_f16, lse, dcu, dcu,
                                       block_count, block_offset, column_count, column_index,
                                       1, hc, ctx.queries, ctx.rows, ctx.queries, ctx.rows, nb, nb, 1,
                                       1.f / std::sqrt(float(head_dim)), stream);
        CUDA_CHECK(cudaGetLastError());
      }
      const int out_warps = ctx.queries * hc;
      sm70_chunked_out_bhsd_f16_to_bf16<<<div_up(out_warps, 4), 128, 0, stream>>>(
          ctx.o_f16, out, ctx.queries, ctx.rows, hc, h0, eff_out_heads);
      CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
#endif
  const bool pdl = tela::kernels::device_supports_pdl();
  if (ctx.rows < ctx.tiles * tile) {
    dispatch_dense_path(ctx.path, [&](auto tag) {
      CUDA_CHECK(tela::kernels::pdl_launch(dense_pad_last_tile_kernel<decltype(tag)::value>, dim3(ctx.heads),
                                           dim3(warps * 32), 0, stream, pdl, ctx.rows, ctx.tiles, ctx.ops));
    });
  }
  CUDA_CHECK(tela::kernels::pdl_launch(
      dense_save_stats_kernel, dim3(ctx.heads), dim3(head_dim), 0, stream, pdl, ctx.ops.k_sum, ctx.tiles, ctx.rows,
      ctx.v_peak_next, ctx.ops.v_scale, ctx.lagged_k_mean, ctx.lagged_v_peak,
      !ctx.reuse_kv_stats && (ctx.path == Path::mma_fp8 || ctx.path == Path::mma_fp4), dense_v_max(ctx.path)));

  if (!ctx.reuse_kv_stats && ctx.path != Path::mma_int8_f16) {
    const dim3 grid(ctx.heads, ctx.tiles);
    dispatch_dense_path(ctx.path, [&](auto tag) {
      CUDA_CHECK(tela::kernels::pdl_launch(dense_quantize_v_from_bf16_kernel<decltype(tag)::value>, grid,
                                           dim3(warps * 32), 0, stream, pdl, ctx.v_bf16_tmp, ctx.dense_order, ctx.rows,
                                           ctx.heads, ctx.tiles, ctx.ops));
    });
  }

  Source src{};
  src.queries = ctx.queries;
  if (ctx.path == Path::mma_fp4) {
    repack_dense_int8_to_fp4_120a(ctx.ops, ctx.rows, ctx.heads, stream);
    const Shape fp4_shape = pick_fp4_shape_120a(
        Device{ptx::device_sm_count(), std::size_t(ptx::device_smem_per_block_optin()), 0}, Fp4PvMode::fp8);
    run_dense_fp4_120a(src, ctx.dense_order, ctx.rows, ctx.heads, ctx.ops, fp4_shape, Fp4PvMode::fp8, out, stream,
                       eff_out_heads);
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
  const SparkMode mode = has_lagged ? (odd_cached ? SparkMode::odd_direct : SparkMode::even_lagged)
                                    : (odd_cached ? SparkMode::cold_cached_perm : SparkMode::cold_reblock);
  SparkCtx ctx{
      .path = path, .is_fp8_v = (path == Path::mma_fp8 || path == Path::mma_fp4) && ptx::device_has_fp8(),
      .mode = mode, .total_heads = eff_total, .head_offset = head_offset,
      .dims = dims, .b = spark::carve(workspace, dims), .workspace = workspace, .order = order, .q_samples = q_samples,
      .sample_slot = sample_slot, .sample_count = sample_count, .query_perm = query_perm, .key_perm = key_perm,
      .q_norm = q_norm, .k_norm = k_norm, .rope = rope, .eps = eps,
      .lagged_k_mean = lagged_k_mean, .lagged_v_peak = lagged_v_peak, .v_peak_next = v_peak_next,
  };
  CUDA_CHECK(cudaMemsetAsync(v_peak_next, 0, std::size_t(heads) * head_dim * sizeof(float), stream));

  if (mode == SparkMode::odd_direct) {
    char* tail = static_cast<char*>(workspace) + round_up(ctx.b.bytes, 256);
    const std::size_t inv_b = round_up(std::size_t(heads) * rows * sizeof(std::int32_t), 256);
    ctx.inv_q = reinterpret_cast<std::int32_t*>(tail);
    ctx.inv_k = (query_perm != key_perm) ? reinterpret_cast<std::int32_t*>(tail + inv_b) : nullptr;
    build_spark_inv_perm_kernel<<<dim3(div_up(rows, 256), heads), 256, 0, stream>>>(
        query_perm, key_perm, order, rows, video_tokens, ctx.inv_q, ctx.inv_k);
    CUDA_CHECK(cudaGetLastError());
    init_stats_from_lagged_kernel<<<heads, head_dim, 0, stream>>>(lagged_k_mean, lagged_v_peak, ctx.b.k_mean,
                                                                  ctx.b.v_scale, 127.0f, k_v_headroom, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
  } else {
    if (!has_lagged) {
      CUDA_CHECK(cudaMemsetAsync(ctx.b.pool_mean, 0, std::size_t(heads) * dims.tiles * head_dim * sizeof(float), stream));
    }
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
    p += round_up(std::size_t(std::max(1, sample_count)) * heads * head_dim * sizeof(__nv_bfloat16), 256);
    if (unaliased) {
      ctx.k_eng = reinterpret_cast<std::int8_t*>(p);
      p += round_up(std::size_t(rows) * heads * head_dim, 256);
      if (has_lagged) ctx.v_eng = reinterpret_cast<std::int8_t*>(p);
      else ctx.v_bf16 = reinterpret_cast<__nv_bfloat16*>(p);
    } else if (has_lagged) {
      ctx.k_eng = reinterpret_cast<std::int8_t*>(attn_buf);
      ctx.v_eng = ctx.k_eng + std::size_t(rows) * heads * head_dim;
    } else {
      ctx.k_eng = reinterpret_cast<std::int8_t*>(p);
      ctx.v_bf16 = attn_buf;
    }
  }
  return ctx;
}

void spark_consume_chunk(const SparkCtx& ctx, const QkvChunkView& qkv, int chunk_r0, int chunk_len,
                         cudaStream_t stream) {
  if (chunk_len <= 0) return;
  launch_spark_consume<false>(ctx, qkv, chunk_r0, chunk_len, stream);
}

void spark_consume_reuse_tail(const SparkCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream) {
  const int reusable = ctx.dims.rows - ctx.dims.queries;
  if (reusable <= 0) return;
  launch_spark_consume<true>(ctx, QkvChunkView{reuse_kv, nullptr, nullptr, 0}, ctx.dims.queries, reusable, stream);
}

void spark_even_reblock(const SparkCtx& ctx, cudaStream_t stream) {
  if (ctx.mode == SparkMode::cold_reblock) {
    reduce_k_tiles_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
        ctx.b.pool_mean, ctx.dims.tiles, ctx.dims.rows, ctx.lagged_k_mean);
    CUDA_CHECK(cudaGetLastError());
  }
  const Domain domain{.rows = ctx.order, .samples = ctx.q_samples, .video_tokens = ctx.dims.video_tokens,
                      .heads = ctx.dims.heads};
  reblock_chunked(ctx.q_samples_bf16, ctx.k_eng, ctx.k_scale_eng, domain, ctx.workspace, ctx.key_perm, stream);
}

void spark_finish_and_run(const SparkCtx& ctx, __nv_bfloat16* out, cudaStream_t stream, int out_heads) {
  const int eff_out_heads = out_heads > 0 ? out_heads : ctx.total_heads;
  const dim3 tile_grid(ctx.dims.tiles, ctx.dims.heads);
  if (ctx.mode == SparkMode::odd_direct) {
    spark_centroid_from_q_kernel<<<tile_grid, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    spark_reduce_anchor_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    tela::kernels::dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
      spark_summarize_kv_kernel<decltype(fp8)::value, false, false><<<tile_grid, threads, 0, stream>>>(
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ctx.dims, ctx.b);
    });
    CUDA_CHECK(cudaGetLastError());
  } else {
    if (ctx.mode == SparkMode::cold_cached_perm) {
      reduce_k_tiles_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
          ctx.b.pool_mean, ctx.dims.tiles, ctx.dims.rows, ctx.lagged_k_mean);
      CUDA_CHECK(cudaGetLastError());
    }
    const bool from_bf16_v = ctx.mode != SparkMode::even_lagged;
    const float* v_peak_src = from_bf16_v ? ctx.v_peak_next : ctx.lagged_v_peak;
    const float v_headroom = from_bf16_v ? 1.0f : k_v_headroom;
    init_stats_from_lagged_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
        ctx.lagged_k_mean, v_peak_src, ctx.b.k_mean, ctx.b.v_scale, 127.0f, v_headroom, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
    spark_even_gather_q_kernel<<<tile_grid, threads, 0, stream>>>(
        ctx.q_eng, ctx.q_scale_eng, ctx.query_perm, ctx.order, ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    spark_reduce_anchor_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(ctx.dims, ctx.b);
    CUDA_CHECK(cudaGetLastError());
    tela::kernels::dispatch_bool(ctx.is_fp8_v, [&](auto fp8) {
      tela::kernels::dispatch_bool(from_bf16_v, [&](auto from_bf16) {
        spark_summarize_kv_kernel<decltype(fp8)::value, true, decltype(from_bf16)::value>
            <<<tile_grid, threads, 0, stream>>>(ctx.k_eng, ctx.k_scale_eng, ctx.v_eng, ctx.v_bf16,
                                                ctx.key_perm, ctx.order, ctx.dims, ctx.b);
      });
    });
    CUDA_CHECK(cudaGetLastError());
  }

  spark_update_lagged_stats_kernel<<<ctx.dims.heads, head_dim, 0, stream>>>(
      ctx.b.pool_mean, ctx.dims.tiles, ctx.dims.padded, ctx.v_peak_next, ctx.lagged_k_mean, ctx.lagged_v_peak);
  CUDA_CHECK(cudaGetLastError());

  spark::route(ctx.dims, ctx.b, stream);
  spark::run_exact(ctx.dims, ctx.query_perm, ctx.order, ctx.b, out, ctx.path, stream, ctx.is_fp8_v, eff_out_heads);
}

}
