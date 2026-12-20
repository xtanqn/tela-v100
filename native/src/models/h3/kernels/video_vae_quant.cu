#include "models/h3/kernels/video_vae_common.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cstddef>

namespace tela::vae {
namespace {

__global__ void __launch_bounds__(128)
add_scaled_rms_norm_quant_kernel(__half* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                 const float* __restrict__ scale, const float* __restrict__ next_norm,
                                 std::int8_t* __restrict__ q_codes, float* __restrict__ q_scale) {
  const int row = blockIdx.x, tid = threadIdx.x, col0 = tid * 16;
  uint4* x_vec = reinterpret_cast<uint4*>(x + std::size_t(row) * k_dec_dim + col0);
  const uint4* y_vec = reinterpret_cast<const uint4*>(y + std::size_t(row) * k_dec_dim + col0);
  const uint4 x0 = x_vec[0], x1 = x_vec[1], y0 = y_vec[0], y1 = y_vec[1];
  float sc[16];
  const float4* sc4 = reinterpret_cast<const float4*>(scale + col0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = sc4[i];
    sc[4 * i] = f.x, sc[4 * i + 1] = f.y, sc[4 * i + 2] = f.z, sc[4 * i + 3] = f.w;
  }

  float v[16], ss = 0.f;
  uint4 ox[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const __half2* xh = reinterpret_cast<const __half2*>(p == 0 ? &x0 : &x1);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(p == 0 ? &y0 : &y1);
    __half2* oh = reinterpret_cast<__half2*>(&ox[p]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]), yf = __bfloat1622float2(yb[i]);
      const int idx = p * 8 + 2 * i;
      const __half2 nh2 = __float22half2_rn({fmaf(yf.x, sc[idx], xf.x), fmaf(yf.y, sc[idx + 1], xf.y)});
      oh[i] = nh2;
      const float2 nf = __half22float2(nh2);
      v[idx] = nf.x, v[idx + 1] = nf.y;
      ss += nf.x * nf.x + nf.y * nf.y;
    }
  }
  x_vec[0] = ox[0];
  x_vec[1] = ox[1];
  if (!next_norm) return;
  rms_norm_convrot_quant_int8(v, ss, row, next_norm, q_codes, q_scale);
}

// bf16 variant: residual add + RMSNorm, writes bf16 activations (no ConvRot, no int8 quantization)
__global__ void __launch_bounds__(128)
add_scaled_rms_norm_bf16_kernel(__half* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                const float* __restrict__ scale, const float* __restrict__ next_norm,
                                __nv_bfloat16* __restrict__ out_bf16, int row_begin) {
  const int row = blockIdx.x + row_begin, tid = threadIdx.x, col0 = tid * 16;
  uint4* x_vec = reinterpret_cast<uint4*>(x + std::size_t(row) * k_dec_dim + col0);
  const uint4* y_vec = reinterpret_cast<const uint4*>(y + std::size_t(row) * k_dec_dim + col0);
  const uint4 x0 = x_vec[0], x1 = x_vec[1], y0 = y_vec[0], y1 = y_vec[1];
  float sc[16];
  const float4* sc4 = reinterpret_cast<const float4*>(scale + col0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = sc4[i];
    sc[4 * i] = f.x, sc[4 * i + 1] = f.y, sc[4 * i + 2] = f.z, sc[4 * i + 3] = f.w;
  }

  float v[16], ss = 0.f;
  uint4 ox[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const __half2* xh = reinterpret_cast<const __half2*>(p == 0 ? &x0 : &x1);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(p == 0 ? &y0 : &y1);
    __half2* oh = reinterpret_cast<__half2*>(&ox[p]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]), yf = __bfloat1622float2(yb[i]);
      const int idx = p * 8 + 2 * i;
      const __half2 nh2 = __float22half2_rn({fmaf(yf.x, sc[idx], xf.x), fmaf(yf.y, sc[idx + 1], xf.y)});
      oh[i] = nh2;
      const float2 nf = __half22float2(nh2);
      v[idx] = nf.x, v[idx + 1] = nf.y;
      ss += nf.x * nf.x + nf.y * nf.y;
    }
  }
  x_vec[0] = ox[0];
  x_vec[1] = ox[1];
  if (!next_norm) return;

  __shared__ float wbuf_ss[4];
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<128, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4* nw4 = reinterpret_cast<const float4*>(next_norm + col0);
  uint4 packed[2];
  auto* dst = reinterpret_cast<__nv_bfloat16*>(packed);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 nw = nw4[p * 4 + i];
      const int idx = p * 8 + 4 * i;
      dst[idx] = __float2bfloat16_rn(v[idx] * rstd * nw.x);
      dst[idx + 1] = __float2bfloat16_rn(v[idx + 1] * rstd * nw.y);
      dst[idx + 2] = __float2bfloat16_rn(v[idx + 2] * rstd * nw.z);
      dst[idx + 3] = __float2bfloat16_rn(v[idx + 3] * rstd * nw.w);
    }
  }
  reinterpret_cast<uint4*>(out_bf16 + std::size_t(row) * k_dec_dim + col0)[0] = packed[0];
  reinterpret_cast<uint4*>(out_bf16 + std::size_t(row) * k_dec_dim + col0)[1] = packed[1];
}

// Native fp16 variant: residual add + RMSNorm, no bf16 conversion anywhere.
__global__ void __launch_bounds__(128)
add_scaled_rms_norm_f16_kernel(__half* __restrict__ x, const __half* __restrict__ y,
                               const float* __restrict__ scale, const float* __restrict__ next_norm,
                               __half* __restrict__ out_f16) {
  const int row = blockIdx.x, tid = threadIdx.x, col0 = tid * 16;
  uint4* x_vec = reinterpret_cast<uint4*>(x + std::size_t(row) * k_dec_dim + col0);
  const uint4* y_vec = reinterpret_cast<const uint4*>(y + std::size_t(row) * k_dec_dim + col0);
  const uint4 x0 = x_vec[0], x1 = x_vec[1], y0 = y_vec[0], y1 = y_vec[1];
  float sc[16];
  const float4* sc4 = reinterpret_cast<const float4*>(scale + col0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = sc4[i];
    sc[4 * i] = f.x, sc[4 * i + 1] = f.y, sc[4 * i + 2] = f.z, sc[4 * i + 3] = f.w;
  }

  float v[16], ss = 0.f;
  uint4 ox[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const __half2* xh = reinterpret_cast<const __half2*>(p == 0 ? &x0 : &x1);
    const __half2* yh = reinterpret_cast<const __half2*>(p == 0 ? &y0 : &y1);
    __half2* oh = reinterpret_cast<__half2*>(&ox[p]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]), yf = __half22float2(yh[i]);
      const int idx = p * 8 + 2 * i;
      const __half2 nh2 = __float22half2_rn({fmaf(yf.x, sc[idx], xf.x), fmaf(yf.y, sc[idx + 1], xf.y)});
      oh[i] = nh2;
      const float2 nf = __half22float2(nh2);
      v[idx] = nf.x, v[idx + 1] = nf.y;
      ss += nf.x * nf.x + nf.y * nf.y;
    }
  }
  x_vec[0] = ox[0];
  x_vec[1] = ox[1];
  if (!next_norm) return;

  __shared__ float wbuf_ss[4];
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<128, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4* nw4 = reinterpret_cast<const float4*>(next_norm + col0);
  uint4 packed[2];
  auto* dst = reinterpret_cast<__half*>(packed);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 nw = nw4[p * 4 + i];
      const int idx = p * 8 + 4 * i;
      dst[idx] = __float2half_rn(v[idx] * rstd * nw.x);
      dst[idx + 1] = __float2half_rn(v[idx + 1] * rstd * nw.y);
      dst[idx + 2] = __float2half_rn(v[idx + 2] * rstd * nw.z);
      dst[idx + 3] = __float2half_rn(v[idx + 3] * rstd * nw.w);
    }
  }
  reinterpret_cast<uint4*>(out_f16 + std::size_t(row) * k_dec_dim + col0)[0] = packed[0];
  reinterpret_cast<uint4*>(out_f16 + std::size_t(row) * k_dec_dim + col0)[1] = packed[1];
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
quantize_weight_w4a4_kernel(const float* __restrict__ w, int rows, int cols, std::uint8_t* __restrict__ q_out,
                            __half* __restrict__ s_out_gn) {
  constexpr int kLanes = GroupSize / 8;
  constexpr int kGrpsPerBlock = 256 / kLanes;
  const int n_groups = cols / GroupSize;
  const int g_global = blockIdx.x * kGrpsPerBlock + (threadIdx.x / kLanes);
  if (g_global >= rows * n_groups) return;
  const int row = g_global / n_groups, g = g_global % n_groups, lane_in_grp = threadIdx.x & (kLanes - 1);
  const int col = g * GroupSize + lane_in_grp * 8;

  const float4 a = *reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
  const float4 b = *reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col + 4);
  float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  tela::linear::int4::detail::walsh_hadamard<GroupSize>(v, lane_in_grp);

  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned gm = tela::linear::int4::detail::subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 128) ? 8 : 4;
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(gm, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(gm, nmax, mask));
  }
  const float s_base = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f));

  constexpr float kClips[6] = {0.75f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f};
  float best_err = 1e38f;
  __half best_sh = __float2half_rn(fminf(fmaxf(s_base, 1e-7f), 65504.f));
#pragma unroll
  for (int ci = 0; ci < 6; ++ci) {
    const __half sh = __float2half_rn(fminf(fmaxf(s_base * kClips[ci], 1e-7f), 65504.f));
    const float sf = __half2float(sh), inv_s = 1.f / sf;
    float err = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float q = float(max(-8, min(7, __float2int_rn(v[j] * inv_s))));
      const float d = v[j] - q * sf;
      err += d * d;
    }
#pragma unroll
    for (int mask = 1; mask <= kMaxMask; mask <<= 1) err += __shfl_xor_sync(gm, err, mask);
    if (err < best_err) {
      best_err = err;
      best_sh = sh;
    }
  }
  const float inv_s = 1.f / __half2float(best_sh);
  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = max(-8, min(7, __float2int_rn(v[j] * inv_s)));
    packed |= (static_cast<std::uint32_t>(q & 0xF) << (4 * j));
  }
  *reinterpret_cast<std::uint32_t*>(q_out + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (lane_in_grp == 0) s_out_gn[std::size_t(g) * rows + row] = best_sh;
}

__global__ void __launch_bounds__(256)
rms_norm_quant_int4_kernel(const __half* __restrict__ x, const float* __restrict__ norm_w,
                           std::uint8_t* __restrict__ q_codes, __half* __restrict__ q_scale_gn, int scale_stride) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const uint4 xraw = reinterpret_cast<const uint4*>(x + std::size_t(row) * k_dec_dim)[tid];
  const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
  float v[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __half22float2(xh[i]);
    v[2 * i] = xf.x, v[2 * i + 1] = xf.y;
    ss += xf.x * xf.x + xf.y * xf.y;
  }
  rms_norm_quant_int4_128(v, ss, row, norm_w, q_codes, q_scale_gn, scale_stride);
}

}

void launch_add_scaled_norm_quant(int rows, __half* x, const __nv_bfloat16* y, const float* scale,
                                  const float* next_norm, std::int8_t* q_codes, float* q_scale, cudaStream_t stream) {
  add_scaled_rms_norm_quant_kernel<<<rows, 128, 0, stream>>>(x, y, scale, next_norm, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_add_scaled_norm_bf16(int rows, __half* x, const __nv_bfloat16* y, const float* scale,
                                 const float* next_norm, __nv_bfloat16* out_bf16, cudaStream_t stream,
                                 int row_begin) {
  add_scaled_rms_norm_bf16_kernel<<<rows, 128, 0, stream>>>(x, y, scale, next_norm, out_bf16, row_begin);
  CUDA_CHECK(cudaGetLastError());
}

void launch_add_scaled_norm_f16(int rows, __half* x, const __half* y, const float* scale,
                                const float* next_norm, __half* out_f16, cudaStream_t stream) {
  if (rows <= 0) return;
  add_scaled_rms_norm_f16_kernel<<<rows, 128, 0, stream>>>(x, y, scale, next_norm, out_f16);
  CUDA_CHECK(cudaGetLastError());
}

void launch_quantize_weight_w4a4(const float* w_f32, int rows, int cols, int group, std::uint8_t* q_out,
                                 __half* s_out_gn, cudaStream_t stream) {
  const int n_groups = rows * (cols / group);
  if (group == 128)
    quantize_weight_w4a4_kernel<128><<<blocks_for(n_groups, 16), 256, 0, stream>>>(w_f32, rows, cols, q_out, s_out_gn);
  else
    quantize_weight_w4a4_kernel<64><<<blocks_for(n_groups, 32), 256, 0, stream>>>(w_f32, rows, cols, q_out, s_out_gn);
  CUDA_CHECK(cudaGetLastError());
}

void launch_rms_norm_quant_int4(int rows, const __half* x, const float* norm_w,
                                std::uint8_t* q_codes, __half* q_scale_gn, int scale_stride, cudaStream_t stream) {
  rms_norm_quant_int4_kernel<<<rows, 256, 0, stream>>>(x, norm_w, q_codes, q_scale_gn, scale_stride);
  CUDA_CHECK(cudaGetLastError());
}

}
