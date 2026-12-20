#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tela::linear {
namespace {

constexpr int block = 256;
constexpr std::uint32_t alignment = 16;

template <Input In>
__global__ void __launch_bounds__(block)
act_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ out, int rows, int vec_cols) {
  const int vc = int(blockIdx.x) * block + threadIdx.x;
  if (vc >= vec_cols) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int row = int(blockIdx.y); row < rows; row += int(gridDim.y)) {
    uint4 dst;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&dst);
    if constexpr (In == Input::swiglu) {
      const uint4* r = x + std::size_t(row) * 2 * vec_cols;
      const uint4 g_raw = l2::ld_stream<l2::Evict::first>(r + vc, pol);
      const uint4 u_raw = l2::ld_stream<l2::Evict::first>(r + vec_cols + vc, pol);
      const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
      const auto* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 g = __bfloat1622float2(gp[k]);
        const float2 u = __bfloat1622float2(up[k]);
        op[k] = __floats2bfloat162_rn(swiglu(g.x, u.x), swiglu(g.y, u.y));
      }
    } else {
      const uint4 raw = l2::ld_stream<l2::Evict::first>(x + std::size_t(row) * vec_cols + vc, pol);
      const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 v = __bfloat1622float2(xp[k]);
        op[k] = __floats2bfloat162_rn(gelu_tanh_f32(v.x), gelu_tanh_f32(v.y));
      }
    }
    l2::st16<l2::Evict::first>(out + std::size_t(row) * vec_cols + vc, dst, pol);
  }
}

__global__ void __launch_bounds__(block)
swiglu_scaled_vec8_kernel(const uint4* __restrict__ x, uint4* __restrict__ out, int rows, int vec_cols,
                          float up_scale) {
  const int vc = int(blockIdx.x) * block + threadIdx.x;
  if (vc >= vec_cols) return;
  const float inv = 1.f / up_scale;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  for (int row = int(blockIdx.y); row < rows; row += int(gridDim.y)) {
    const uint4* r = x + std::size_t(row) * 2 * vec_cols;
    const uint4 g_raw = l2::ld_stream<l2::Evict::first>(r + vc, pol);
    const uint4 u_raw = l2::ld_stream<l2::Evict::first>(r + vec_cols + vc, pol);
    const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
    const auto* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
    uint4 dst;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&dst);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 g = __bfloat1622float2(gp[k]);
      const float2 u = __bfloat1622float2(up[k]);
      op[k] = __floats2bfloat162_rn(swiglu(g.x, u.x * inv), swiglu(g.y, u.y * inv));
    }
    l2::st16<l2::Evict::first>(out + std::size_t(row) * vec_cols + vc, dst, pol);
  }
}

__global__ void swiglu_scaled_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols,
                                     float up_scale) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i >= std::size_t(rows) * cols) return;
  const int c = int(i % cols), r = int(i / cols);
  const __nv_bfloat16 g = x[std::size_t(r) * 2 * cols + c];
  const __nv_bfloat16 u = x[std::size_t(r) * 2 * cols + cols + c];
  out[i] = __float2bfloat16_rn(swiglu(__bfloat162float(g), __bfloat162float(u) / up_scale));
}

__global__ void act_kernel(Input input, const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < std::size_t(rows) * cols) out[i] = __float2bfloat16_rn(load_elem(input, x, int(i / cols), int(i % cols), cols));
}

__global__ void round_kernel(const float* w, __nv_bfloat16* out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(w[i]);
}

__global__ void widen_kernel(const __nv_bfloat16* w, float* out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < n) out[i] = __bfloat162float(w[i]);
}

void require_aligned(const void* pointer, const char* what) {
  if (reinterpret_cast<std::uintptr_t>(pointer) % alignment != 0)
    throw std::invalid_argument(std::string("bf16 multiply: ") + what + " is not 16-byte aligned");
}

}

namespace bf16 {

std::size_t coded_bytes(Input input, int rows, int cols) {
  return input == Input::plain ? 0 : std::size_t(rows) * cols * sizeof(__nv_bfloat16);
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  return quantize_scaled(input, x, rows, cols, memory, stream, 1.f);
}

Coded quantize_scaled(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream,
                      float up_scale) {
  if (input == Input::plain) return {x, nullptr, rows, cols};
  auto* out = static_cast<__nv_bfloat16*>(memory);
  if (rows > 0 && cols > 0) {
    const bool aligned16 = (cols % 8 == 0) &&
                           (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
                           (reinterpret_cast<std::uintptr_t>(out) % 16 == 0);
    if (aligned16) {
      const int vec_cols = cols >> 3;
      const dim3 grid(static_cast<unsigned>(blocks_for(vec_cols, block)),
                      static_cast<unsigned>(std::min(rows, 65535)));
      if (input == Input::swiglu) {
        if (up_scale != 1.f)
          swiglu_scaled_vec8_kernel<<<grid, block, 0, stream>>>(reinterpret_cast<const uint4*>(x),
                                                                reinterpret_cast<uint4*>(out), rows, vec_cols, up_scale);
        else
          act_vec8_kernel<Input::swiglu><<<grid, block, 0, stream>>>(reinterpret_cast<const uint4*>(x),
                                                                     reinterpret_cast<uint4*>(out), rows, vec_cols);
      } else {
        act_vec8_kernel<Input::gelu_tanh><<<grid, block, 0, stream>>>(reinterpret_cast<const uint4*>(x),
                                                                      reinterpret_cast<uint4*>(out), rows, vec_cols);
      }
    } else if (input == Input::swiglu && up_scale != 1.f) {
      swiglu_scaled_kernel<<<blocks_for(std::size_t(rows) * cols, block), block, 0, stream>>>(x, out, rows, cols, up_scale);
    } else {
      act_kernel<<<blocks_for(std::size_t(rows) * cols, block), block, 0, stream>>>(input, x, out, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  return {out, nullptr, rows, cols};
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::invalid_argument("bf16 multiply: x has " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.codes_f16)
    throw std::invalid_argument("bf16 multiply: the weight spill holds fp16 bit patterns; route this GEMM through the fp16 path");
  if (x.rows == 0) return;
  require_aligned(x.codes, "x");
  require_aligned(w.codes, "the weight");
  require_aligned(y, "y");
  if (w.bias) require_aligned(w.bias, "the bias");
  dense_gemm({.w = w.codes, .x = x.codes, .y = y, .bias = w.bias, .m = x.rows, .n = w.rows, .k = w.cols,
              .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F, .min_align = alignment},
             stream);
}

void multiply_add(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::invalid_argument("bf16 multiply_add: x has " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.codes_f16)
    throw std::invalid_argument("bf16 multiply_add: the weight spill holds fp16 bit patterns; route this GEMM through the fp16 path");
  if (x.rows == 0) return;
  require_aligned(x.codes, "x");
  require_aligned(w.codes, "the weight");
  require_aligned(y, "y");
  if (w.bias) require_aligned(w.bias, "the bias");
  dense_gemm({.w = w.codes, .x = x.codes, .y = y, .bias = w.bias, .m = x.rows, .n = w.rows, .k = w.cols,
              .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F, .beta = 1.0f,
              .min_align = alignment},
             stream);
}

void quantize_weight(const float* w, const Weight& out, cudaStream_t stream) {
  const std::size_t n = std::size_t(out.rows) * out.cols;
  round_kernel<<<blocks_for(n, block), block, 0, stream>>>(w, static_cast<__nv_bfloat16*>(out.codes), n);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void round_f16_kernel(const float* w, __half* out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < n) out[i] = __float2half_rn(w[i]);
}

void quantize_weight_f16(const float* w, const Weight& out, cudaStream_t stream) {
  const std::size_t n = std::size_t(out.rows) * out.cols;
  round_f16_kernel<<<blocks_for(n, block), block, 0, stream>>>(w, reinterpret_cast<__half*>(out.codes), n);
  CUDA_CHECK(cudaGetLastError());
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(w.rows) * w.cols;
  widen_kernel<<<blocks_for(n, block), block, 0, stream>>>(static_cast<const __nv_bfloat16*>(w.codes), out, n);
  CUDA_CHECK(cudaGetLastError());
}

}
}
