#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::lora {
namespace {

constexpr int k_threads = 256;
constexpr std::size_t k_default_scratch_bytes = std::size_t(64) << 20;

__global__ void bf16_to_f16_inplace_kernel(__nv_bfloat16* data, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const __nv_bfloat16 src = data[i];
  reinterpret_cast<__half*>(data)[i] = __float2half_rn(__bfloat162float(src));
}

__device__ __forceinline__ float load_delta_value(const __nv_bfloat16* p, std::size_t i) {
  return __bfloat162float(p[i]);
}
__device__ __forceinline__ float load_delta_value(const float* p, std::size_t i) { return p[i]; }


__global__ void __launch_bounds__(k_threads)
mul_bf16_inplace_kernel(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) a[i] = __float2bfloat16_rn(__bfloat162float(a[i]) * __bfloat162float(b[i]));
}

__global__ void __launch_bounds__(k_threads)
kron_strip_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ w1,
                  const __nv_bfloat16* __restrict__ w2, int r0, int m, int eff_rows, int cols,
                  int c1, int r2, int c2, int row_shift) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(m) * std::size_t(cols)) return;
  const int row = r0 + int(i / std::size_t(cols)), col = int(i % std::size_t(cols));
  const int src_row = row < eff_rows - row_shift ? row + row_shift : row - (eff_rows - row_shift);
  const float v = __bfloat162float(w1[std::size_t(src_row / r2) * c1 + col / c2]) *
                  __bfloat162float(w2[std::size_t(src_row % r2) * c2 + col % c2]);
  out[i] = __float2bfloat16_rn(v);
}

__global__ void __launch_bounds__(k_threads)
apply_delta_kernel(float* __restrict__ w, const __nv_bfloat16* __restrict__ delta, std::size_t n, float scale,
                   bool aligned_vec4) {
  if (aligned_vec4) {
    const std::size_t idx4 = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t base = idx4 * 4;
    if (base + 3 < n) {
      float4 wv = reinterpret_cast<const float4*>(w)[idx4];
      const uint2 dv = reinterpret_cast<const uint2*>(delta)[idx4];
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
      const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
      wv.x = fmaf(scale, f01.x, wv.x);
      wv.y = fmaf(scale, f01.y, wv.y);
      wv.z = fmaf(scale, f23.x, wv.z);
      wv.w = fmaf(scale, f23.y, wv.w);
      reinterpret_cast<float4*>(w)[idx4] = wv;
    } else {
      for (std::size_t i = base; i < n; ++i) w[i] = fmaf(scale, __bfloat162float(delta[i]), w[i]);
    }
    return;
  }
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) w[i] = fmaf(scale, __bfloat162float(delta[i]), w[i]);
}

// LoRA factor delta in fp32: B (m x rank) * A (rank x cols).
__global__ void __launch_bounds__(k_threads)
lora_delta_f32_kernel(const __nv_bfloat16* __restrict__ b, int ldb, const __nv_bfloat16* __restrict__ a,
                      int cols, int rank, float* __restrict__ out, int m) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * std::size_t(cols)) return;
  const int r = int(idx / std::size_t(cols)), c = int(idx % std::size_t(cols));
  const __nv_bfloat16* br = b + std::size_t(r) * ldb;
  float acc = 0.f;
  for (int k = 0; k < rank; ++k)
    acc = fmaf(__bfloat162float(br[k]), __bfloat162float(a[std::size_t(k) * cols + c]), acc);
  out[idx] = acc;
}

__global__ void __launch_bounds__(k_threads)
apply_delta_f32_kernel(float* __restrict__ w, const float* __restrict__ delta, std::size_t n, float scale,
                       bool aligned_vec4) {
  if (aligned_vec4) {
    const std::size_t idx4 = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t base = idx4 * 4;
    if (base + 3 < n) {
      float4 wv = reinterpret_cast<const float4*>(w)[idx4];
      const float4 dv = reinterpret_cast<const float4*>(delta)[idx4];
      wv.x = fmaf(scale, dv.x, wv.x);
      wv.y = fmaf(scale, dv.y, wv.y);
      wv.z = fmaf(scale, dv.z, wv.z);
      wv.w = fmaf(scale, dv.w, wv.w);
      reinterpret_cast<float4*>(w)[idx4] = wv;
    } else {
      for (std::size_t i = base; i < n; ++i) w[i] = fmaf(scale, delta[i], w[i]);
    }
    return;
  }
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) w[i] = fmaf(scale, delta[i], w[i]);
}

template <typename DeltaT>
__global__ void __launch_bounds__(k_threads)
apply_dora_row_kernel(float* __restrict__ w, const DeltaT* __restrict__ delta,
                      const float* __restrict__ dora_scale, int r0, int m, int cols,
                      float alpha_scale, float strength) {
  const int r = int(blockIdx.x);
  if (r >= m) return;
  __shared__ float smem[k_threads / 32];
  float* wr = w + std::size_t(r) * cols;
  const DeltaT* dr = delta + std::size_t(r) * cols;
  float ss = 0.f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = fmaf(alpha_scale, load_delta_value(dr, std::size_t(c)), wr[c]);
    ss = fmaf(v, v, ss);
  }
  const float norm = sqrtf(kernels::block_reduce_sum<k_threads>(ss, smem));
  const float inv = (norm > 1e-12f) ? (dora_scale[r0 + r] / norm) : 0.f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float wv = wr[c];
    const float v = fmaf(alpha_scale, load_delta_value(dr, std::size_t(c)), wv);
    wr[c] = fmaf(strength, fmaf(v, inv, -wv), wv);
  }
}

template <typename DeltaT>
__global__ void __launch_bounds__(k_threads)
dora_col_norm_accum_kernel(const float* __restrict__ w, const DeltaT* __restrict__ delta,
                           float* __restrict__ col_sq, int m, int cols, float alpha_scale) {
  const int c = int(blockIdx.x);
  if (c >= cols) return;
  __shared__ float smem[k_threads / 32];
  float ss = 0.f;
  for (int r = int(threadIdx.x); r < m; r += k_threads) {
    const std::size_t idx = std::size_t(r) * cols + c;
    const float v = fmaf(alpha_scale, load_delta_value(delta, idx), w[idx]);
    ss = fmaf(v, v, ss);
  }
  const float total = kernels::block_reduce_sum<k_threads>(ss, smem);
  if (threadIdx.x == 0) col_sq[c] += total;
}

template <typename DeltaT>
__global__ void __launch_bounds__(k_threads)
apply_dora_col_kernel(float* __restrict__ w, const DeltaT* __restrict__ delta,
                      const float* __restrict__ col_sq, const float* __restrict__ dora_scale,
                      int m, int cols, float alpha_scale, float strength) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(m) * std::size_t(cols)) return;
  const int c = int(i % std::size_t(cols));
  const float norm = sqrtf(col_sq[c]);
  const float inv = (norm > 1e-12f) ? (dora_scale[c] / norm) : 0.f;
  const float wv = w[i];
  const float v = fmaf(alpha_scale, load_delta_value(delta, i), wv);
  w[i] = fmaf(strength, fmaf(v, inv, -wv), wv);
}

void validate_factor(const Factors& f, int eff_rows, int cols) {
  switch (f.kind) {
    case AdapterKind::lora:
      if (f.lora.rank < 1 || !f.lora.a || !f.lora.b)
        throw std::runtime_error("lora fold: invalid lora factor (rank=" + std::to_string(f.lora.rank) + ")");
      return;
    case AdapterKind::kron:
      if (!f.kron.w1 || !f.kron.w2 || f.kron.r1 < 1 || f.kron.c1 < 1 || f.kron.r2 < 1 || f.kron.c2 < 1 ||
          std::int64_t(f.kron.r1) * f.kron.r2 != eff_rows || std::int64_t(f.kron.c1) * f.kron.c2 != cols ||
          (f.kron.swap_halves && eff_rows % 2 != 0))
        throw std::runtime_error("lora fold: invalid kron factor shape");
      return;
    case AdapterKind::loha:
      if (!f.loha.w1_a || !f.loha.w1_b || !f.loha.w2_a || !f.loha.w2_b || f.loha.r1 < 1 || f.loha.r2 < 1)
        throw std::runtime_error("lora fold: invalid loha factor");
      return;
    case AdapterKind::diff:
      if (!f.diff.delta) throw std::runtime_error("lora fold: null diff delta pointer");
      return;
  }
  throw std::runtime_error("lora fold: unknown adapter kind");
}

const __nv_bfloat16* materialize_strip(const Factors& f, int r0, int m, int eff_rows, int cols,
                                       __nv_bfloat16* d1, __nv_bfloat16* d2, void* blas_ws,
                                       std::size_t blas_ws_bytes, cudaStream_t stream) {
  switch (f.kind) {
    case AdapterKind::lora:
      detail::bf16_gemm(f.lora.b + std::size_t(r0) * f.lora.rank, f.lora.a, d1, m, cols, f.lora.rank,
                        f.lora.rank, cols, 1.f, 0.f, blas_ws, blas_ws_bytes, stream, false);
      return d1;
    case AdapterKind::loha: {
      detail::bf16_gemm(f.loha.w1_a + std::size_t(r0) * f.loha.r1, f.loha.w1_b, d1, m, cols, f.loha.r1,
                        f.loha.r1, cols, 1.f, 0.f, blas_ws, blas_ws_bytes, stream, false);
      detail::bf16_gemm(f.loha.w2_a + std::size_t(r0) * f.loha.r2, f.loha.w2_b, d2, m, cols, f.loha.r2,
                        f.loha.r2, cols, 1.f, 0.f, blas_ws, blas_ws_bytes, stream, false);
      const std::size_t n = std::size_t(m) * cols;
      mul_bf16_inplace_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(d1, d2, n);
      CUDA_CHECK(cudaGetLastError());
      return d1;
    }
    case AdapterKind::kron: {
      const int row_shift = f.kron.swap_halves ? eff_rows / 2 : 0;
      const std::size_t n = std::size_t(m) * cols;
      kron_strip_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(
          d1, f.kron.w1, f.kron.w2, r0, m, eff_rows, cols, f.kron.c1, f.kron.r2, f.kron.c2, row_shift);
      CUDA_CHECK(cudaGetLastError());
      return d1;
    }
    case AdapterKind::diff:
      return f.diff.delta + std::size_t(r0) * cols;
  }
  return nullptr;
}

}

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream, void* scratch,
          std::size_t scratch_bytes) {
  if (factors.empty() || rows <= 0 || cols <= 0) return;

  const std::size_t bf16_row_bytes = std::size_t(cols) * sizeof(__nv_bfloat16);
  const std::size_t f32_row_bytes = std::size_t(cols) * sizeof(float);
  const std::size_t col_sq_bytes = round_up(std::size_t(cols) * sizeof(float), detail::k_align);
  std::size_t min_need = 0, ideal_need = 0;
  for (const Factors& f : factors) {
    if (f.strength == 0.f || (f.dora_scale == nullptr && f.scale == 0.f)) continue;
    const int eff_rows = f.out_rows > 0 ? f.out_rows : rows;
    const std::size_t row_bytes = f.kind == AdapterKind::lora ? f32_row_bytes : bf16_row_bytes;
    const std::size_t strips = (f.kind == AdapterKind::loha) ? 2 : (f.kind == AdapterKind::diff ? 0 : 1);
    const std::size_t ws = (f.kind == AdapterKind::loha) ? detail::k_blas_ws_bytes : 0;
    const std::size_t cs = (f.dora_scale && f.dora_input_axis) ? col_sq_bytes : 0;
    const std::size_t one_strip = strips > 0 ? (strips * round_up(row_bytes, detail::k_align)) : 0;
    const std::size_t full_strip =
        strips > 0 ? (strips * round_up(std::size_t(std::max(1, eff_rows)) * row_bytes, detail::k_align)) : 0;
    min_need = std::max(min_need, ws + cs + one_strip);
    ideal_need = std::max(ideal_need, ws + cs + full_strip);
  }

  Arena local_arena;
  auto* work = static_cast<std::byte*>(scratch);
  std::size_t work_bytes = scratch_bytes;
  if (min_need > 0 && (!work || work_bytes < min_need)) {
    const std::size_t alloc_bytes = std::max(min_need, std::min(k_default_scratch_bytes, ideal_need));
    local_arena.resize(alloc_bytes);
    work = local_arena.at(0);
    work_bytes = local_arena.capacity();
  }

  for (const Factors& f : factors) {
    if (f.strength == 0.f || (f.dora_scale == nullptr && f.scale == 0.f)) continue;
    const int eff_rows = f.out_rows > 0 ? f.out_rows : rows;
    const auto end = std::int64_t(f.row_offset) + eff_rows;
    if (f.row_offset < 0 || eff_rows <= 0 || end > rows)
      throw std::out_of_range("lora fold: row slice [" + std::to_string(f.row_offset) + ", " +
                              std::to_string(end) + ") exceeds rows " + std::to_string(rows));
    validate_factor(f, eff_rows, cols);

    const bool is_lora = (f.kind == AdapterKind::lora);
    const std::size_t row_bytes = is_lora ? f32_row_bytes : bf16_row_bytes;
    float* dst = w + std::size_t(f.row_offset) * cols;
    std::byte* cur = work;
    std::size_t rem = work_bytes;
    void* blas_ws = nullptr;
    std::size_t blas_ws_bytes = 0;
    if (f.kind == AdapterKind::loha && rem >= detail::k_blas_ws_bytes + row_bytes) {
      blas_ws = cur;
      blas_ws_bytes = detail::k_blas_ws_bytes;
      cur += detail::k_blas_ws_bytes;
      rem -= detail::k_blas_ws_bytes;
    }
    float* col_sq = nullptr;
    if (f.dora_scale && f.dora_input_axis) {
      col_sq = reinterpret_cast<float*>(cur);
      cur += col_sq_bytes;
      rem -= col_sq_bytes;
      CUDA_CHECK(cudaMemsetAsync(col_sq, 0, std::size_t(cols) * sizeof(float), stream));
    }

    int strip = eff_rows;
    __nv_bfloat16 *d1 = nullptr, *d2 = nullptr;
    float* df = nullptr;
    if (f.kind != AdapterKind::diff) {
      const std::size_t n_strips = (f.kind == AdapterKind::loha) ? 2 : 1;
      const std::size_t per_strip_bytes = (rem / n_strips) & ~(detail::k_align - 1);
      strip = int(std::min<std::size_t>(std::size_t(eff_rows), per_strip_bytes / row_bytes));
      if (strip < 1) throw std::runtime_error("lora fold: insufficient scratch for single row strip");
      if (is_lora) {
        df = reinterpret_cast<float*>(cur);
      } else {
        d1 = reinterpret_cast<__nv_bfloat16*>(cur);
        if (n_strips == 2) d2 = reinterpret_cast<__nv_bfloat16*>(cur + per_strip_bytes);
      }
    }

    auto lora_delta = [&](int r0, int m) -> float* {
      const std::size_t n = std::size_t(m) * cols;
      lora_delta_f32_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(
          f.lora.b + std::size_t(r0) * f.lora.rank, f.lora.rank, f.lora.a, cols, f.lora.rank, df, m);
      CUDA_CHECK(cudaGetLastError());
      return df;
    };

    if (f.dora_scale && f.dora_input_axis) {
      for (int r0 = 0; r0 < eff_rows; r0 += strip) {
        const int m = std::min(strip, eff_rows - r0);
        float* dst_r = dst + std::size_t(r0) * cols;
        if (is_lora) {
          const float* delta = lora_delta(r0, m);
          dora_col_norm_accum_kernel<float><<<cols, k_threads, 0, stream>>>(dst_r, delta, col_sq, m, cols,
                                                                           f.alpha_scale);
        } else {
          const __nv_bfloat16* delta =
              materialize_strip(f, r0, m, eff_rows, cols, d1, d2, blas_ws, blas_ws_bytes, stream);
          dora_col_norm_accum_kernel<__nv_bfloat16><<<cols, k_threads, 0, stream>>>(dst_r, delta, col_sq, m, cols,
                                                                                    f.alpha_scale);
        }
        CUDA_CHECK(cudaGetLastError());
      }
      for (int r0 = 0; r0 < eff_rows; r0 += strip) {
        const int m = std::min(strip, eff_rows - r0);
        float* dst_r = dst + std::size_t(r0) * cols;
        const std::size_t n = std::size_t(m) * cols;
        if (is_lora) {
          const float* delta = lora_delta(r0, m);
          apply_dora_col_kernel<float><<<blocks_for(n, k_threads), k_threads, 0, stream>>>(
              dst_r, delta, col_sq, f.dora_scale, m, cols, f.alpha_scale, f.strength);
        } else {
          const __nv_bfloat16* delta =
              materialize_strip(f, r0, m, eff_rows, cols, d1, d2, blas_ws, blas_ws_bytes, stream);
          apply_dora_col_kernel<__nv_bfloat16><<<blocks_for(n, k_threads), k_threads, 0, stream>>>(
              dst_r, delta, col_sq, f.dora_scale, m, cols, f.alpha_scale, f.strength);
        }
        CUDA_CHECK(cudaGetLastError());
      }
      continue;
    }

    for (int r0 = 0; r0 < eff_rows; r0 += strip) {
      const int m = std::min(strip, eff_rows - r0);
      float* dst_r = dst + std::size_t(r0) * cols;
      const std::size_t n = std::size_t(m) * cols;
      if (is_lora) {
        const float* delta = lora_delta(r0, m);
        if (f.dora_scale) {
          apply_dora_row_kernel<float><<<m, k_threads, 0, stream>>>(dst_r, delta, f.dora_scale, r0, m, cols,
                                                                    f.alpha_scale, f.strength);
        } else {
          const bool vec4 = ((reinterpret_cast<std::uintptr_t>(dst_r) & 15u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(delta) & 15u) == 0);
          const std::size_t count = vec4 ? div_up(n, std::size_t(4)) : n;
          apply_delta_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(dst_r, delta, n, f.scale, vec4);
        }
      } else {
        const __nv_bfloat16* delta =
            materialize_strip(f, r0, m, eff_rows, cols, d1, d2, blas_ws, blas_ws_bytes, stream);
        if (f.dora_scale) {
          apply_dora_row_kernel<__nv_bfloat16><<<m, k_threads, 0, stream>>>(dst_r, delta, f.dora_scale, r0, m, cols,
                                                                           f.alpha_scale, f.strength);
        } else {
          const bool vec4 = ((reinterpret_cast<std::uintptr_t>(dst_r) & 15u) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(delta) & 7u) == 0);
          const std::size_t count = vec4 ? div_up(n, std::size_t(4)) : n;
          apply_delta_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(dst_r, delta, n, f.scale, vec4);
        }
      }
      CUDA_CHECK(cudaGetLastError());
    }
  }
  if (local_arena.capacity() > 0) gpu::sync_setup(stream);
}

bool fold_fp8_fast(const std::uint8_t* codes, const float* row_scales, int rows, int cols,
                   std::span<const Factors> factors, std::byte* factor_dev, std::size_t factor_dev_bytes,
                   const std::byte* factor_host_backup, std::size_t factor_host_bytes, float* delta,
                   std::size_t delta_bytes, void* ws, std::size_t ws_bytes, void* out, bool out_half,
                   cudaStream_t stream) {
  static const bool enabled = [] {
    const char* v = std::getenv("TELA_FP8_FOLD_FAST");
    return !(v && (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N'));
  }();
  if (!enabled) return false;
  if (!codes || !row_scales || !out || !delta || !factor_dev || rows <= 0 || cols <= 0) return false;
  if (factors.empty()) return false;
  const std::size_t delta_need = std::size_t(rows) * std::size_t(cols) * sizeof(float);
  if (delta_bytes < delta_need) return false;

  struct FactorRange {
    std::uintptr_t begin = 0, end = 0;
  };
  std::vector<FactorRange> ranges;
  ranges.reserve(factors.size() * 2);
  for (const Factors& f : factors) {
    if (f.kind != AdapterKind::lora || f.dora_scale != nullptr || f.row_offset != 0 || f.out_rows != rows)
      return false;
    if (f.scale == 0.f || f.lora.rank <= 0 || !f.lora.a || !f.lora.b) return false;
    // cuBLASLt FP16 Tensor Core GEMM requires K (the LoRA rank) aligned to 8.
    if ((f.lora.rank & 7) != 0) return false;
    const std::size_t a_count = std::size_t(f.lora.rank) * std::size_t(cols);
    const std::size_t b_count = std::size_t(rows) * std::size_t(f.lora.rank);
    const auto dev_begin = reinterpret_cast<std::uintptr_t>(factor_dev);
    const auto dev_end = dev_begin + factor_dev_bytes;
    const auto a_ptr = reinterpret_cast<std::uintptr_t>(f.lora.a);
    const auto b_ptr = reinterpret_cast<std::uintptr_t>(f.lora.b);
    const std::size_t a_bytes = a_count * sizeof(__nv_bfloat16);
    const std::size_t b_bytes = b_count * sizeof(__nv_bfloat16);
    if (a_ptr < dev_begin || a_ptr + a_bytes > dev_end || b_ptr < dev_begin || b_ptr + b_bytes > dev_end)
      return false;
    ranges.push_back({a_ptr, a_ptr + a_bytes});
    ranges.push_back({b_ptr, b_ptr + b_bytes});
  }
  // In-place BF16 -> FP16 conversion below must never touch a range twice.
  std::sort(ranges.begin(), ranges.end(),
            [](const FactorRange& a, const FactorRange& b) { return a.begin < b.begin; });
  for (std::size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].begin < ranges[i - 1].end) return false;

  const auto to_f16 = [&](const auto* ptr, std::size_t count) {
    auto* mutable_ptr = const_cast<__nv_bfloat16*>(reinterpret_cast<const __nv_bfloat16*>(ptr));
    bf16_to_f16_inplace_kernel<<<static_cast<unsigned>((count + k_threads - 1) / k_threads), k_threads, 0, stream>>>(
        mutable_ptr, count);
    CUDA_CHECK(cudaGetLastError());
  };
  // BF16 -> FP16 is lossless for the normal LoRA magnitude range while letting
  // V100's native FP16 Tensor Cores compute B @ A with FP32 accumulation.
  for (const Factors& f : factors) {
    to_f16(f.lora.a, std::size_t(f.lora.rank) * std::size_t(cols));
    to_f16(f.lora.b, std::size_t(rows) * std::size_t(f.lora.rank));
  }

  // Row-major delta[rows, cols] = sum_i scale_i * B_i[rows, rank_i] * A_i[rank_i, cols].
  // DenseGemm expects column-major views:
  //   W = A_col [cols, rank] (trans_w=false),
  //   X = B_col [rank, rows] (trans_x=false),
  //   Y = delta_col [cols, rows] (same memory as row-major delta[rows, cols]).
  // Subsequent LoRA factors accumulate into the same FP32 delta buffer.
  bool first = true;
  for (const Factors& f : factors) {
    linear::DenseGemm g{};
    g.w = f.lora.a;
    g.x = f.lora.b;
    g.y = delta;
    g.m = rows;
    g.n = cols;
    g.k = f.lora.rank;
    g.ab_type = CUDA_R_16F;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.alpha = f.scale;
    g.beta = first ? 0.f : 1.f;
    g.ldw = cols;
    g.ldx = f.lora.rank;
    g.ldy = cols;
    g.min_align = 16;
    g.workspace = ws;
    g.workspace_bytes = ws_bytes;
    g.trans_w = false;
    g.trans_x = false;
    if (!linear::try_dense_gemm(g, stream)) {
      // Restore the original BF16 factor bytes so the caller's exact FP32 fold
      // fallback still works unchanged.
      if (factor_host_backup && factor_host_bytes > 0)
        CUDA_CHECK(cudaMemcpyAsync(factor_dev, factor_host_backup, factor_host_bytes, cudaMemcpyHostToDevice, stream));
      return false;
    }
    first = false;
  }

  linear::Weight fw{};
  fw.codes = const_cast<std::uint8_t*>(codes);
  fw.scale = const_cast<float*>(row_scales);
  fw.rows = rows;
  fw.cols = cols;
  fw.codes_fp8 = true;
  if (out_half)
    linear::fp8_dequantize_weight_add_half(fw, delta, reinterpret_cast<__half*>(out), stream);
  else
    linear::fp8_dequantize_weight_add_bf16(fw, delta, reinterpret_cast<__nv_bfloat16*>(out), stream);
  return true;
}

std::uint32_t seed_of(std::string_view key) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (const char byte : key) {
    crc ^= static_cast<unsigned char>(byte);
    for (int bit = 0; bit < 8; ++bit) crc = crc & 1 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
  }
  return crc ^ 0xFFFFFFFFu;
}

}
