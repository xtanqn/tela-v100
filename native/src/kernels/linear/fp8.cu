// FP8 e4m3 helpers for comfy_quant checkpoints.
// Weight layout follows the int8 family: codes = 1-byte e4m3 elements
// [rows, cols], scale = f32[rows] (a checkpoint scalar weight_scale is
// broadcast across rows at load time; LoRA-folded weights get per-row scales).
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace tela::linear {
namespace {

constexpr int k_threads = 256;
constexpr float k_e4m3_max = 448.f;

__device__ __forceinline__ float decode_e4m3(std::uint8_t code) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
  return __half2float(__half(hr));
}

template <class OutT>
__device__ __forceinline__ void store4(OutT* dst, float v0, float v1, float v2, float v3) {
  if constexpr (std::is_same_v<OutT, float>) {
    *reinterpret_cast<float4*>(dst) = {v0, v1, v2, v3};
  } else if constexpr (std::is_same_v<OutT, __half>) {
    const __half2 lo = __floats2half2_rn(v0, v1);
    const __half2 hi = __floats2half2_rn(v2, v3);
    uint2 pack;
    pack.x = *reinterpret_cast<const std::uint32_t*>(&lo);
    pack.y = *reinterpret_cast<const std::uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(dst) = pack;
  } else {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
    uint2 pack;
    pack.x = *reinterpret_cast<const std::uint32_t*>(&lo);
    pack.y = *reinterpret_cast<const std::uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(dst) = pack;
  }
}

template <class OutT>
__device__ __forceinline__ OutT to_out(float v) {
  if constexpr (std::is_same_v<OutT, float>) return v;
  else if constexpr (std::is_same_v<OutT, __half>) return __float2half_rn(v);
  else return __float2bfloat16_rn(v);
}

template <class OutT>
__global__ void __launch_bounds__(k_threads)
dequantize_fp8_rows(const std::uint8_t* __restrict__ codes, const float* __restrict__ scale,
                    OutT* __restrict__ out, int cols) {
  const int row = blockIdx.x;
  const std::size_t base = std::size_t(row) * cols;
  const float s = scale[row];
  if ((cols & 3) == 0) {
    const int vec = cols >> 2;
    const std::uint32_t* in4 = reinterpret_cast<const std::uint32_t*>(codes + base);
    for (int i = threadIdx.x; i < vec; i += blockDim.x) {
      const std::uint32_t raw = in4[i];
      const std::uint8_t b0 = static_cast<std::uint8_t>(raw & 0xffu);
      const std::uint8_t b1 = static_cast<std::uint8_t>((raw >> 8) & 0xffu);
      const std::uint8_t b2 = static_cast<std::uint8_t>((raw >> 16) & 0xffu);
      const std::uint8_t b3 = static_cast<std::uint8_t>(raw >> 24);
      store4(out + base + std::size_t(i) * 4, decode_e4m3(b0) * s, decode_e4m3(b1) * s,
             decode_e4m3(b2) * s, decode_e4m3(b3) * s);
    }
  } else {
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
      out[base + j] = to_out<OutT>(decode_e4m3(codes[base + j]) * s);
  }
}

// Fused equivalent of fp8_dequantize_weight + adding a pre-scaled FP32 LoRA
// delta + converting to the compute dtype. This is FP8-resident-only and
// removes the FP32 full-weight round trip used by the generic fold path.
template <class OutT>
__global__ void __launch_bounds__(k_threads)
dequantize_fp8_add_rows(const std::uint8_t* __restrict__ codes, const float* __restrict__ scale,
                        const float* __restrict__ delta, OutT* __restrict__ out, int cols) {
  const int row = blockIdx.x;
  const std::size_t base = std::size_t(row) * cols;
  const float s = scale[row];
  if ((cols & 3) == 0) {
    const int vec = cols >> 2;
    const std::uint32_t* in4 = reinterpret_cast<const std::uint32_t*>(codes + base);
    const float4* dv4 = reinterpret_cast<const float4*>(delta + base);
    for (int i = threadIdx.x; i < vec; i += blockDim.x) {
      const std::uint32_t raw = in4[i];
      const float4 dv = dv4[i];
      const std::uint8_t b0 = static_cast<std::uint8_t>(raw & 0xffu);
      const std::uint8_t b1 = static_cast<std::uint8_t>((raw >> 8) & 0xffu);
      const std::uint8_t b2 = static_cast<std::uint8_t>((raw >> 16) & 0xffu);
      const std::uint8_t b3 = static_cast<std::uint8_t>(raw >> 24);
      store4(out + base + std::size_t(i) * 4, decode_e4m3(b0) * s + dv.x, decode_e4m3(b1) * s + dv.y,
             decode_e4m3(b2) * s + dv.z, decode_e4m3(b3) * s + dv.w);
    }
  } else {
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
      out[base + j] = to_out<OutT>(decode_e4m3(codes[base + j]) * s + delta[base + j]);
  }
}

__global__ void __launch_bounds__(k_threads)
quantize_fp8_rows(const float* __restrict__ w, std::uint8_t* __restrict__ codes, float* __restrict__ scale,
                  int cols) {
  const int row = blockIdx.x;
  const float* wr = w + std::size_t(row) * cols;
  std::uint8_t* cr = codes + std::size_t(row) * cols;
  __shared__ float smem[k_threads];
  float mx = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) mx = fmaxf(mx, fabsf(wr[c]));
  smem[threadIdx.x] = mx;
  __syncthreads();
  for (int stride = k_threads >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float s = smem[0] > 0.f ? smem[0] / k_e4m3_max : 0.f;
    scale[row] = s;
    smem[0] = s > 0.f ? 1.f / s : 0.f;
  }
  __syncthreads();
  const float inv = smem[0];
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float q = wr[c] * inv;
    q = fminf(k_e4m3_max, fmaxf(-k_e4m3_max, q));
    cr[c] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
  }
}

template <class OutT>
__global__ void __launch_bounds__(k_threads)
convert_f32_rows(const float* __restrict__ src, OutT* __restrict__ dst, std::size_t n) {
  const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  const std::size_t vec = n >> 2;
  for (std::size_t i = tid; i < vec; i += stride) {
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    store4(dst + i * 4, v.x, v.y, v.z, v.w);
  }
  for (std::size_t j = (vec << 2) + tid; j < n; j += stride) dst[j] = to_out<OutT>(src[j]);
}

void convert_launch(const float* src, void* dst, std::size_t count, bool to_half, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = std::min<std::size_t>((count + k_threads * 4 - 1) / (k_threads * 4), 65535);
  if (to_half)
    convert_f32_rows<__half><<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(src, static_cast<__half*>(dst), count);
  else
    convert_f32_rows<__nv_bfloat16><<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(
        src, static_cast<__nv_bfloat16*>(dst), count);
  CUDA_CHECK(cudaGetLastError());
}

template <class OutT>
void launch_dequant(const Weight& w, OutT* out, cudaStream_t stream) {
  if (w.rows <= 0 || w.cols <= 0) return;
  dequantize_fp8_rows<OutT><<<w.rows, k_threads, 0, stream>>>(static_cast<const std::uint8_t*>(w.codes), w.scale, out,
                                                             w.cols);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void fp8_dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  launch_dequant<float>(w, out, stream);
}

void fp8_dequantize_weight_half(const Weight& w, __half* out, cudaStream_t stream) {
  launch_dequant<__half>(w, out, stream);
}

void fp8_dequantize_weight_bf16(const Weight& w, __nv_bfloat16* out, cudaStream_t stream) {
  launch_dequant<__nv_bfloat16>(w, out, stream);
}

template <class OutT>
void launch_dequant_add(const Weight& w, const float* delta, OutT* out, cudaStream_t stream) {
  if (w.rows <= 0 || w.cols <= 0) return;
  if (!w.codes || !w.scale || !delta || !out) throw std::runtime_error("fp8_dequantize_weight_add: null buffer");
  dequantize_fp8_add_rows<OutT><<<static_cast<unsigned>(w.rows), k_threads, 0, stream>>>(
      static_cast<const std::uint8_t*>(w.codes), w.scale, delta, out, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

void fp8_dequantize_weight_add_half(const Weight& w, const float* delta, __half* out, cudaStream_t stream) {
  launch_dequant_add<__half>(w, delta, out, stream);
}

void fp8_dequantize_weight_add_bf16(const Weight& w, const float* delta, __nv_bfloat16* out, cudaStream_t stream) {
  launch_dequant_add<__nv_bfloat16>(w, delta, out, stream);
}

void fp8_quantize_weight(const float* w, const Weight& out, cudaStream_t stream) {
  if (out.rows <= 0 || out.cols <= 0) return;
  quantize_fp8_rows<<<out.rows, k_threads, 0, stream>>>(w, static_cast<std::uint8_t*>(out.codes), out.scale, out.cols);
  CUDA_CHECK(cudaGetLastError());
}

void convert_f32_to_f16(const float* src, __half* dst, std::size_t count, cudaStream_t stream) {
  convert_launch(src, dst, count, true, stream);
}

void convert_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  convert_launch(src, dst, count, false, stream);
}

}  // namespace tela::linear
