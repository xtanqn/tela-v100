#include "models/common/liteca.h"
#include "models/common/liteca_device.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cstdint>

namespace tela::liteca {
namespace {

constexpr int k_block = 256;
constexpr int k_vec = detail::k_vec;
constexpr int k_warp = 32;
constexpr int k_max_gather_srcs = 4;

using detail::accum_vec8_banks;
using detail::is_aligned16;
using detail::modality_of_row;

__global__ void __launch_bounds__(k_block)
    accum_banks_vec_kernel(const uint4* __restrict__ y, const uint4* __restrict__ w_mod,
                           float4* __restrict__ accum_banks, int m_tokens, ModalityLayout mod_layout, int vecs_per_row,
                           int k_rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(m_tokens) * std::size_t(vecs_per_row);
  if (idx >= total) return;

  const int r = int(idx / std::size_t(vecs_per_row));
  const int v = int(idx % std::size_t(vecs_per_row));
  const int mod = modality_of_row(mod_layout, r);

  float yv[k_vec];
  kernels::unpack_bf16x8(y[idx], yv);
  accum_vec8_banks(yv, w_mod, accum_banks, idx, total, v, mod, mod_layout.num_modalities, vecs_per_row, k_rank);
}

__global__ void __launch_bounds__(k_block)
    accum_banks_scalar_kernel(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ w_mod,
                              float* __restrict__ accum_banks, int m_tokens, ModalityLayout mod_layout, int hidden,
                              int k_rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(m_tokens) * std::size_t(hidden);
  if (idx >= total) return;

  const int r = int(idx / std::size_t(hidden));
  const int d = int(idx % std::size_t(hidden));
  const int mod = modality_of_row(mod_layout, r);
  const float yv = __bfloat162float(y[idx]);

  for (int k = 0; k < k_rank; ++k) {
    const float wv = __bfloat162float(w_mod[std::size_t((k * mod_layout.num_modalities + mod) * hidden + d)]);
    accum_banks[std::size_t(k) * total + idx] = fmaf(yv, wv, accum_banks[std::size_t(k) * total + idx]);
  }
}

__global__ void __launch_bounds__(k_block)
    accum_banks_f16_scaled_vec_kernel(const uint4* __restrict__ y, float scale, const uint4* __restrict__ w_mod,
                                      float4* __restrict__ accum_banks, int row_begin, int rows, int va_begin,
                                      int m_tokens, ModalityLayout mod_layout, int vecs_per_row, int k_rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(vecs_per_row);
  if (idx >= total) return;
  const int local_r = int(idx / std::size_t(vecs_per_row));
  const int tok_r = row_begin + local_r - va_begin;
  if (tok_r < 0 || tok_r >= m_tokens) return;
  const int v = int(idx % std::size_t(vecs_per_row));
  const int mod = modality_of_row(mod_layout, tok_r);

  const uint4 raw = y[idx];
  float yv[k_vec];
  const auto* hp = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(hp[j]);
    yv[2 * j] = f.x * scale;
    yv[2 * j + 1] = f.y * scale;
  }
  const std::size_t tok_idx = std::size_t(tok_r) * std::size_t(vecs_per_row) + std::size_t(v);
  accum_vec8_banks(yv, w_mod, accum_banks, tok_idx, std::size_t(m_tokens) * std::size_t(vecs_per_row), v, mod,
                   mod_layout.num_modalities, vecs_per_row, k_rank);
}

__global__ void __launch_bounds__(k_block)
    accum_banks_f16_scaled_scalar_kernel(const __half* __restrict__ y, float scale,
                                         const __nv_bfloat16* __restrict__ w_mod, float* __restrict__ accum_banks,
                                         int row_begin, int rows, int va_begin, int m_tokens, ModalityLayout mod_layout,
                                         int hidden, int k_rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(hidden);
  if (idx >= total) return;
  const int local_r = int(idx / std::size_t(hidden));
  const int tok_r = row_begin + local_r - va_begin;
  if (tok_r < 0 || tok_r >= m_tokens) return;
  const int d = int(idx % std::size_t(hidden));
  const int mod = modality_of_row(mod_layout, tok_r);
  const float yv = __half2float(y[idx]) * scale;
  const std::size_t acc_elems = std::size_t(m_tokens) * std::size_t(hidden);
  const std::size_t tok_off = std::size_t(tok_r) * std::size_t(hidden) + std::size_t(d);
  for (int k = 0; k < k_rank; ++k) {
    const float wv = __bfloat162float(w_mod[std::size_t((k * mod_layout.num_modalities + mod) * hidden + d)]);
    accum_banks[std::size_t(k) * acc_elems + tok_off] =
        fmaf(yv, wv, accum_banks[std::size_t(k) * acc_elems + tok_off]);
  }
}

__global__ void __launch_bounds__(k_block)
    residual_diff_vec_kernel(const uint4* h_out, const uint4* h_in, uint4* res_out, std::size_t vectors) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= vectors) return;
  float o[k_vec], i_v[k_vec];
  kernels::unpack_bf16x8(h_out[idx], o);
  kernels::unpack_bf16x8(h_in[idx], i_v);
#pragma unroll
  for (int j = 0; j < k_vec; ++j) o[j] -= i_v[j];
  res_out[idx] = kernels::pack_bf16x8(o);
}

__global__ void __launch_bounds__(k_block)
    residual_diff_scalar_kernel(const __nv_bfloat16* h_out, const __nv_bfloat16* h_in, __nv_bfloat16* res_out,
                                std::size_t elems) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= elems) return;
  res_out[idx] = __float2bfloat16(__bfloat162float(h_out[idx]) - __bfloat162float(h_in[idx]));
}

__global__ void __launch_bounds__(k_block)
    reconstruct_skip_vec_kernel(const uint4* h_in, SkipArgs args, uint4* h_out, std::size_t vectors) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= vectors) return;

  float acc[k_vec];
  kernels::unpack_bf16x8(h_in[idx], acc);

#pragma unroll
  for (int h = 0; h < k_max_history; ++h) {
    if (h < args.history) {
      const float ah = args.a[h];
      if (ah != 0.f) {
        float rv[k_vec];
        kernels::unpack_bf16x8(reinterpret_cast<const uint4*>(args.res[h])[idx], rv);
#pragma unroll
        for (int j = 0; j < k_vec; ++j) acc[j] = fmaf(ah, rv[j], acc[j]);
      }
      const auto* bank_base = reinterpret_cast<const uint4*>(args.banks[h]);
#pragma unroll
      for (int k = 0; k < k_max_rank; ++k) {
        if (k < args.k_rank) {
          const float bhk = args.b[h][k];
          if (bhk != 0.f) {
            float bv[k_vec];
            kernels::unpack_bf16x8(bank_base[std::size_t(k) * vectors + idx], bv);
#pragma unroll
            for (int j = 0; j < k_vec; ++j) acc[j] = fmaf(bhk, bv[j], acc[j]);
          }
        }
      }
    }
  }
  h_out[idx] = kernels::pack_bf16x8(acc);
}

__global__ void __launch_bounds__(k_block)
    reconstruct_skip_scalar_kernel(const __nv_bfloat16* h_in, SkipArgs args, __nv_bfloat16* h_out, std::size_t elems) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= elems) return;

  float acc = __bfloat162float(h_in[idx]);
#pragma unroll
  for (int h = 0; h < k_max_history; ++h) {
    if (h < args.history) {
      const float ah = args.a[h];
      if (ah != 0.f) acc = fmaf(ah, __bfloat162float(args.res[h][idx]), acc);
#pragma unroll
      for (int k = 0; k < k_max_rank; ++k) {
        if (k < args.k_rank) {
          const float bhk = args.b[h][k];
          if (bhk != 0.f) acc = fmaf(bhk, __bfloat162float(args.banks[h][std::size_t(k) * elems + idx]), acc);
        }
      }
    }
  }
  h_out[idx] = __float2bfloat16(acc);
}

__global__ void __launch_bounds__(k_block)
    axpy_bf16_vec_kernel(const uint4* __restrict__ x, float alpha, float4* __restrict__ y, std::size_t vectors) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= vectors) return;
  float xv[k_vec];
  kernels::unpack_bf16x8(x[idx], xv);
  float4 y0 = y[idx * 2];
  float4 y1 = y[idx * 2 + 1];
  y0.x = fmaf(alpha, xv[0], y0.x);
  y0.y = fmaf(alpha, xv[1], y0.y);
  y0.z = fmaf(alpha, xv[2], y0.z);
  y0.w = fmaf(alpha, xv[3], y0.w);
  y1.x = fmaf(alpha, xv[4], y1.x);
  y1.y = fmaf(alpha, xv[5], y1.y);
  y1.z = fmaf(alpha, xv[6], y1.z);
  y1.w = fmaf(alpha, xv[7], y1.w);
  y[idx * 2] = y0;
  y[idx * 2 + 1] = y1;
}

__global__ void __launch_bounds__(k_block)
    axpy_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ x, float alpha, float* __restrict__ y,
                            std::size_t elems) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= elems) return;
  y[idx] = fmaf(alpha, __bfloat162float(x[idx]), y[idx]);
}

struct GatherPack {
  const __nv_bfloat16* srcs[k_max_gather_srcs] = {};
  float weights[k_max_gather_srcs] = {};
  int count = 0;
};

__global__ void __launch_bounds__(k_block)
    gather_linear_kernel(GatherPack pack, const std::int32_t* __restrict__ row_idx, float* __restrict__ dst, int n_rows,
                         int hidden) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(n_rows) * std::size_t(hidden);
  if (idx >= total) return;
  const int r = int(idx / std::size_t(hidden));
  const int d = int(idx % std::size_t(hidden));
  const std::size_t src_off = std::size_t(row_idx[r]) * std::size_t(hidden) + std::size_t(d);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < k_max_gather_srcs; ++i) {
    if (i < pack.count) acc = fmaf(pack.weights[i], __bfloat162float(pack.srcs[i][src_off]), acc);
  }
  dst[idx] = acc;
}

__global__ void __launch_bounds__(k_block)
    combine_host_target_kernel(const float* __restrict__ h_full_s, const __nv_bfloat16* __restrict__ h_in,
                               const std::int32_t* __restrict__ row_idx, float* __restrict__ target_in_out, int n_rows,
                               int hidden) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(n_rows) * std::size_t(hidden);
  if (idx >= total) return;
  const int r = int(idx / std::size_t(hidden));
  const int d = int(idx % std::size_t(hidden));
  const float h_i = __bfloat162float(h_in[std::size_t(row_idx[r]) * std::size_t(hidden) + std::size_t(d)]);
  target_in_out[idx] = h_full_s[idx] - h_i - target_in_out[idx];
}

__device__ __forceinline__ void block_reduce_pair(float& a, float& b, float (&sa)[k_block / k_warp],
                                                  float (&sb)[k_block / k_warp], int tid) {
  const int warp = tid / k_warp;
  const int lane = tid % k_warp;
#pragma unroll
  for (int off = 16; off > 0; off /= 2) {
    a += __shfl_xor_sync(0xffffffffu, a, off);
    b += __shfl_xor_sync(0xffffffffu, b, off);
  }
  if (lane == 0) {
    sa[warp] = a;
    sb[warp] = b;
  }
  __syncthreads();
  if (warp == 0) {
    float ba = (lane < k_block / k_warp) ? sa[lane] : 0.f;
    float bb = (lane < k_block / k_warp) ? sb[lane] : 0.f;
#pragma unroll
    for (int off = 4; off > 0; off /= 2) {
      ba += __shfl_xor_sync(0xffffffffu, ba, off);
      bb += __shfl_xor_sync(0xffffffffu, bb, off);
    }
    if (lane == 0) {
      sa[0] = ba;
      sb[0] = bb;
    }
  }
  __syncthreads();
  a = sa[0];
  b = sb[0];
}

template <bool LayerNorm>
__global__ void __launch_bounds__(k_block)
    norm_adaln_jvp_kernel(const float* __restrict__ h_s, float* __restrict__ v_in_out,
                          const __nv_bfloat16* __restrict__ norm_weight, const float* __restrict__ scale, float eps,
                          int hidden) {
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const float* h = h_s + std::size_t(row) * std::size_t(hidden);
  float* v = v_in_out + std::size_t(row) * std::size_t(hidden);
  __shared__ float sa[k_block / k_warp];
  __shared__ float sb[k_block / k_warp];

  float mean_h = 0.f;
  float mean_v = 0.f;
  if constexpr (LayerNorm) {
    float sum_h = 0.f, sum_v = 0.f;
    for (int d = tid; d < hidden; d += k_block) {
      sum_h += h[d];
      sum_v += v[d];
    }
    block_reduce_pair(sum_h, sum_v, sa, sb, tid);
    mean_h = sum_h / float(hidden);
    mean_v = sum_v / float(hidden);
  }

  float sum_uu = 0.f;
  float sum_uv = 0.f;
  for (int d = tid; d < hidden; d += k_block) {
    const float ud = h[d] - mean_h;
    const float vd = v[d] - mean_v;
    sum_uu = fmaf(ud, ud, sum_uu);
    sum_uv = fmaf(ud, vd, sum_uv);
  }
  block_reduce_pair(sum_uu, sum_uv, sa, sb, tid);

  const float s = rsqrtf(sum_uu / float(hidden) + eps);
  const float coeff = (s * s / float(hidden)) * sum_uv;
  for (int d = tid; d < hidden; d += k_block) {
    const float nw = norm_weight ? __bfloat162float(norm_weight[d]) : 1.f;
    const float sc = scale ? (1.f + scale[d]) : 1.f;
    const float ud = h[d] - mean_h;
    const float vd = v[d] - mean_v;
    v[d] = (nw * sc) * s * fmaf(-coeff, ud, vd);
  }
}

__global__ void __launch_bounds__(k_block)
    project_jvp_kernel(const float* __restrict__ z_s, const __nv_bfloat16* __restrict__ head_weight,
                       float* __restrict__ jvp_out, int n_rows, int hidden, int out_dim) {
  const int row = int(blockIdx.x);
  const int warp = int(threadIdx.x) / k_warp;
  const int lane = int(threadIdx.x) % k_warp;
  const int col = int(blockIdx.y) * (k_block / k_warp) + warp;
  if (row >= n_rows || col >= out_dim) return;

  const float* z = z_s + std::size_t(row) * std::size_t(hidden);
  const __nv_bfloat16* w = head_weight + std::size_t(col) * std::size_t(hidden);
  float sum = 0.f;
  for (int d = lane; d < hidden; d += k_warp) sum = fmaf(z[d], __bfloat162float(w[d]), sum);
#pragma unroll
  for (int off = 16; off > 0; off /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if (lane == 0) jvp_out[std::size_t(row) * std::size_t(out_dim) + std::size_t(col)] = sum;
}

__global__ void __launch_bounds__(k_block)
    accum_jvp_gram_kernel(const float* __restrict__ jvp_all, int n_elems, int k_rank, double* __restrict__ gram_out,
                          double* __restrict__ rhs_out) {
  const int tid = int(threadIdx.x);
  const int warp = tid / k_warp;
  const int lane = tid % k_warp;
  const std::size_t stride = std::size_t(n_elems);
  const float* target = jvp_all + std::size_t(k_rank) * stride;

  __shared__ double s_warp[k_block / k_warp];

  auto reduce_block = [&](double val) {
#pragma unroll
    for (int off = 16; off > 0; off /= 2) val += __shfl_xor_sync(0xffffffffu, val, off);
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
      double b = (lane < k_block / k_warp) ? s_warp[lane] : 0.0;
#pragma unroll
      for (int off = 4; off > 0; off /= 2) b += __shfl_xor_sync(0xffffffffu, b, off);
      if (lane == 0) s_warp[0] = b;
    }
    __syncthreads();
    return s_warp[0];
  };

  int g_idx = 0;
  for (int i = 0; i < k_rank; ++i) {
    const float* ji = jvp_all + std::size_t(i) * stride;
    double rhs_sum = 0.0;
    for (int e = tid; e < n_elems; e += k_block) rhs_sum += double(ji[e]) * double(target[e]);
    const double rhs_total = reduce_block(rhs_sum);
    if (tid == 0) rhs_out[i] += rhs_total;

    for (int j = i; j < k_rank; ++j) {
      const float* jj = jvp_all + std::size_t(j) * stride;
      double g_sum = 0.0;
      for (int e = tid; e < n_elems; e += k_block) g_sum += double(ji[e]) * double(jj[e]);
      const double g_total = reduce_block(g_sum);
      if (tid == 0) gram_out[g_idx] += g_total;
      ++g_idx;
    }
  }
}

}

void accum_banks_f32(const __nv_bfloat16* y, const __nv_bfloat16* w_mod, float* accum_banks, int m_tokens,
                     const ModalityLayout& mod_layout, int hidden, int k_rank, cudaStream_t stream) {
  if (m_tokens == 0 || hidden == 0 || k_rank == 0) return;
  TELA_CHECK(m_tokens > 0 && hidden > 0 && k_rank > 0 && k_rank <= k_max_rank && mod_layout.count >= 1 &&
                 mod_layout.count <= k_max_modalities && mod_layout.num_modalities >= 1,
             "liteca::accum_banks_f32: invalid dimensions");
  TELA_CHECK(y != nullptr && w_mod != nullptr && accum_banks != nullptr, "liteca::accum_banks_f32: null pointer");

  if ((hidden % k_vec) == 0 && is_aligned16(y) && is_aligned16(w_mod) && is_aligned16(accum_banks)) {
    const int vecs_per_row = hidden / k_vec;
    const std::size_t total = std::size_t(m_tokens) * std::size_t(vecs_per_row);
    accum_banks_vec_kernel<<<blocks_for(total, std::size_t(k_block)), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(w_mod),
        reinterpret_cast<float4*>(accum_banks), m_tokens, mod_layout, vecs_per_row, k_rank);
  } else {
    const std::size_t total = std::size_t(m_tokens) * std::size_t(hidden);
    accum_banks_scalar_kernel<<<blocks_for(total, std::size_t(k_block)), k_block, 0, stream>>>(
        y, w_mod, accum_banks, m_tokens, mod_layout, hidden, k_rank);
  }
  CUDA_CHECK(cudaGetLastError());
}

void accum_banks_f16_scaled(const __half* y, float scale, const __nv_bfloat16* w_mod, float* accum_banks,
                            int row_begin, int rows, int va_begin, int m_tokens, const ModalityLayout& mod_layout,
                            int hidden, int k_rank, cudaStream_t stream) {
  if (rows <= 0 || m_tokens == 0 || hidden == 0 || k_rank == 0) return;
  TELA_CHECK(m_tokens > 0 && hidden > 0 && k_rank > 0 && k_rank <= k_max_rank && mod_layout.count >= 1 &&
                 mod_layout.count <= k_max_modalities && mod_layout.num_modalities >= 1,
             "liteca::accum_banks_f16_scaled: invalid dimensions");
  TELA_CHECK(y != nullptr && w_mod != nullptr && accum_banks != nullptr,
             "liteca::accum_banks_f16_scaled: null pointer");
  if (row_begin + rows <= va_begin || row_begin >= va_begin + m_tokens) return;
  if ((hidden % k_vec) == 0 && is_aligned16(y) && is_aligned16(w_mod) && is_aligned16(accum_banks)) {
    const int vecs_per_row = hidden / k_vec;
    const std::size_t total = std::size_t(rows) * std::size_t(vecs_per_row);
    accum_banks_f16_scaled_vec_kernel<<<blocks_for(total, std::size_t(k_block)), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(y), scale, reinterpret_cast<const uint4*>(w_mod),
        reinterpret_cast<float4*>(accum_banks), row_begin, rows, va_begin, m_tokens, mod_layout, vecs_per_row,
        k_rank);
  } else {
    const std::size_t total = std::size_t(rows) * std::size_t(hidden);
    accum_banks_f16_scaled_scalar_kernel<<<blocks_for(total, std::size_t(k_block)), k_block, 0, stream>>>(
        y, scale, w_mod, accum_banks, row_begin, rows, va_begin, m_tokens, mod_layout, hidden, k_rank);
  }
  CUDA_CHECK(cudaGetLastError());
}

void residual_diff_bf16(const __nv_bfloat16* h_out, const __nv_bfloat16* h_in, __nv_bfloat16* res_out,
                        std::size_t elems, cudaStream_t stream) {
  if (elems == 0) return;
  TELA_CHECK(h_out != nullptr && h_in != nullptr && res_out != nullptr, "liteca::residual_diff_bf16: null pointer");
  if ((elems % k_vec) == 0 && is_aligned16(h_out) && is_aligned16(h_in) && is_aligned16(res_out)) {
    const std::size_t vecs = elems / k_vec;
    residual_diff_vec_kernel<<<blocks_for(vecs, std::size_t(k_block)), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(h_out), reinterpret_cast<const uint4*>(h_in), reinterpret_cast<uint4*>(res_out),
        vecs);
  } else {
    residual_diff_scalar_kernel<<<blocks_for(elems, std::size_t(k_block)), k_block, 0, stream>>>(h_out, h_in, res_out,
                                                                                                 elems);
  }
  CUDA_CHECK(cudaGetLastError());
}

void reconstruct_skip_bf16(const __nv_bfloat16* h_in, const SkipArgs& args, __nv_bfloat16* h_out, std::size_t elems,
                           cudaStream_t stream) {
  if (elems == 0) return;
  TELA_CHECK(h_in != nullptr && h_out != nullptr, "liteca::reconstruct_skip_bf16: null pointer");
  TELA_CHECK(args.history >= 1 && args.history <= k_max_history && args.k_rank >= 0 && args.k_rank <= k_max_rank,
             "liteca::reconstruct_skip_bf16: invalid history or k_rank");
  bool all_aligned = (elems % k_vec) == 0 && is_aligned16(h_in) && is_aligned16(h_out);
  for (int h = 0; h < args.history; ++h) {
    TELA_CHECK(args.res[h] != nullptr, "liteca::reconstruct_skip_bf16: null res pointer");
    if (args.k_rank > 0) TELA_CHECK(args.banks[h] != nullptr, "liteca::reconstruct_skip_bf16: null banks pointer");
    all_aligned = all_aligned && is_aligned16(args.res[h]) && (args.k_rank == 0 || is_aligned16(args.banks[h]));
  }
  if (all_aligned) {
    const std::size_t vecs = elems / k_vec;
    reconstruct_skip_vec_kernel<<<blocks_for(vecs, std::size_t(k_block)), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(h_in), args, reinterpret_cast<uint4*>(h_out), vecs);
  } else {
    reconstruct_skip_scalar_kernel<<<blocks_for(elems, std::size_t(k_block)), k_block, 0, stream>>>(h_in, args, h_out,
                                                                                                    elems);
  }
  CUDA_CHECK(cudaGetLastError());
}

void axpy_bf16_to_f32(const __nv_bfloat16* x, float alpha, float* y, std::size_t elems, cudaStream_t stream) {
  if (elems == 0 || alpha == 0.f) return;
  TELA_CHECK(x != nullptr && y != nullptr, "liteca::axpy_bf16_to_f32: null pointer");
  if ((elems % k_vec) == 0 && is_aligned16(x) && is_aligned16(y)) {
    const std::size_t vecs = elems / k_vec;
    axpy_bf16_vec_kernel<<<blocks_for(vecs, std::size_t(k_block)), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(x), alpha, reinterpret_cast<float4*>(y), vecs);
  } else {
    axpy_bf16_scalar_kernel<<<blocks_for(elems, std::size_t(k_block)), k_block, 0, stream>>>(x, alpha, y, elems);
  }
  CUDA_CHECK(cudaGetLastError());
}

void gather_rows_bf16_to_f32(const __nv_bfloat16* src, const std::int32_t* row_idx, float* dst, int n_rows, int hidden,
                             cudaStream_t stream) {
  const float w = 1.f;
  gather_linear_bf16_to_f32(&src, &w, 1, row_idx, dst, n_rows, hidden, stream);
}

void gather_linear_bf16_to_f32(const __nv_bfloat16* const* srcs, const float* weights, int n_srcs,
                               const std::int32_t* row_idx, float* dst, int n_rows, int hidden, cudaStream_t stream) {
  if (n_rows == 0 || hidden == 0) return;
  TELA_CHECK(n_rows > 0 && hidden > 0 && n_srcs >= 1 && n_srcs <= k_max_gather_srcs,
             "liteca::gather_linear_bf16_to_f32: invalid dims or source count");
  TELA_CHECK(srcs != nullptr && weights != nullptr && row_idx != nullptr && dst != nullptr,
             "liteca::gather_linear_bf16_to_f32: null pointer");
  GatherPack pack{};
  pack.count = n_srcs;
  for (int i = 0; i < n_srcs; ++i) {
    TELA_CHECK(srcs[i] != nullptr, "liteca::gather_linear_bf16_to_f32: null source tensor");
    pack.srcs[i] = srcs[i];
    pack.weights[i] = weights[i];
  }
  const std::size_t total = std::size_t(n_rows) * std::size_t(hidden);
  gather_linear_kernel<<<blocks_for(total, std::size_t(k_block)), k_block, 0, stream>>>(pack, row_idx, dst, n_rows,
                                                                                        hidden);
  CUDA_CHECK(cudaGetLastError());
}

void combine_host_target_f32(const float* h_full_s, const __nv_bfloat16* h_in, const std::int32_t* row_idx,
                             float* target_in_out, int n_rows, int hidden, cudaStream_t stream) {
  if (n_rows == 0 || hidden == 0) return;
  TELA_CHECK(h_full_s != nullptr && h_in != nullptr && row_idx != nullptr && target_in_out != nullptr,
             "liteca::combine_host_target_f32: null pointer");
  const std::size_t total = std::size_t(n_rows) * std::size_t(hidden);
  combine_host_target_kernel<<<blocks_for(total, std::size_t(k_block)), k_block, 0, stream>>>(
      h_full_s, h_in, row_idx, target_in_out, n_rows, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void norm_adaln_jvp_f32(HeadNorm norm, const float* h_s, float* v_in_out, const __nv_bfloat16* norm_weight,
                        const float* scale, float eps, int n_rows, int hidden, cudaStream_t stream) {
  if (n_rows == 0 || hidden == 0) return;
  TELA_CHECK(n_rows > 0 && hidden > 0 && h_s != nullptr && v_in_out != nullptr,
             "liteca::norm_adaln_jvp_f32: invalid args");
  if (norm == HeadNorm::layer) {
    norm_adaln_jvp_kernel<true><<<static_cast<unsigned int>(n_rows), k_block, 0, stream>>>(
        h_s, v_in_out, norm_weight, scale, eps, hidden);
  } else {
    norm_adaln_jvp_kernel<false><<<static_cast<unsigned int>(n_rows), k_block, 0, stream>>>(
        h_s, v_in_out, norm_weight, scale, eps, hidden);
  }
  CUDA_CHECK(cudaGetLastError());
}

void project_jvp_f32(const float* z_s, const __nv_bfloat16* head_weight, float* jvp_out, int n_rows, int hidden,
                     int out_dim, cudaStream_t stream) {
  if (n_rows == 0 || hidden == 0 || out_dim == 0) return;
  TELA_CHECK(n_rows > 0 && hidden > 0 && out_dim > 0 && z_s != nullptr && head_weight != nullptr && jvp_out != nullptr,
             "liteca::project_jvp_f32: invalid args");
  constexpr int k_warps = k_block / k_warp;
  const dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>((out_dim + k_warps - 1) / k_warps));
  project_jvp_kernel<<<grid, k_block, 0, stream>>>(z_s, head_weight, jvp_out, n_rows, hidden, out_dim);
  CUDA_CHECK(cudaGetLastError());
}

void accum_jvp_gram_f64(const float* jvp_all, int n_elems, int k_rank, double* gram_out, double* rhs_out,
                        cudaStream_t stream) {
  if (n_elems == 0 || k_rank == 0) return;
  TELA_CHECK(n_elems > 0 && k_rank > 0 && k_rank <= k_max_rank && jvp_all != nullptr && gram_out != nullptr &&
                 rhs_out != nullptr,
             "liteca::accum_jvp_gram_f64: invalid args");
  accum_jvp_gram_kernel<<<1, k_block, 0, stream>>>(jvp_all, n_elems, k_rank, gram_out, rhs_out);
  CUDA_CHECK(cudaGetLastError());
}

}
