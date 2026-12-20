#include "models/h3/kernels/video_vae_common.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace tela::vae {
namespace {

__device__ __forceinline__ void rotate_group_256(float (&x)[8]) {
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const float a0 = x[b], a1 = x[b + 2], a2 = x[b + 4], a3 = x[b + 6], s = (a0 + a1) + (a2 + a3);
    x[b] = s - 2.f * a3, x[b + 2] = s - 2.f * a2, x[b + 4] = s - 2.f * a1, x[b + 6] = s - 2.f * a0;
  }
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const float p = x[j] + x[j + 1], s = p + __shfl_xor_sync(k_all_lanes, p, 16);
    const float oj = __shfl_xor_sync(k_all_lanes, x[j], 16), on = __shfl_xor_sync(k_all_lanes, x[j + 1], 16);
    x[j] = s - 2.f * on, x[j + 1] = s - 2.f * oj;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t = x[j] + __shfl_xor_sync(k_all_lanes, x[j], 4), s = t + __shfl_xor_sync(k_all_lanes, t, 8);
    x[j] = s - 2.f * __shfl_xor_sync(k_all_lanes, x[j], 12);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t = x[j] + __shfl_xor_sync(k_all_lanes, x[j], 1), s = t + __shfl_xor_sync(k_all_lanes, t, 2);
    x[j] = (s - 2.f * __shfl_xor_sync(k_all_lanes, x[j], 3)) * 0.0625f;
  }
}

__device__ __forceinline__ void rms_norm_rotate_quantize(float (&v)[8], float ss, const float* __restrict__ norm_w,
                                                         std::int8_t* __restrict__ dst_row,
                                                         float* __restrict__ scale_out, float (&wbuf_ss)[8],
                                                         float (&wbuf_peak)[8]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float total_ss = kernels::block_reduce_sum<256, false>(ss, wbuf_ss);
  const float rstd = rsqrtf(total_ss * (1.f / float(k_dec_dim)) + k_dec_eps);

#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= rstd * norm_w[warp * 256 + lane + 32 * j];
  rotate_group_256(v);

  float peak = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(v[j]));
  const float top = fmaxf(kernels::block_reduce_max<256, false>(peak, wbuf_peak), 1e-30f), inv = 127.f / top;
  if (threadIdx.x == 0) *scale_out = top / 127.f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    dst_row[warp * 256 + lane + 32 * j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[j] * inv))));
}

__device__ __forceinline__ void load_latent_tok24(const float* __restrict__ z, int b, int local_r, int num_patches,
                                                  bool apply_post_quant, const StaticWeights& sw,
                                                  float (&tok24)[k_latent_channels]) {
  const int tid = threadIdx.x;
  if (local_r < num_patches && tid < k_latent_channels) {
    const std::size_t tile_base = std::size_t(b) * k_latent_channels * num_patches;
    if (apply_post_quant) {
      float acc = sw.post_q_b[tid];
      const float* wrow = sw.post_q_w + tid * k_latent_channels;
      for (int c = 0; c < k_latent_channels; ++c)
        acc = fmaf(z[tile_base + std::size_t(c) * num_patches + local_r], wrow[c], acc);
      tok24[tid] = __half2float(__float2half_rn(acc));
    } else {
      tok24[tid] = z[tile_base + std::size_t(tid) * num_patches + local_r];
    }
  }
  __syncthreads();
}

__global__ void build_rope_kernel(int B, int T, int H, int W, float2* __restrict__ rope,
                                  std::int32_t* __restrict__ segs) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (segs && row <= B) segs[row] = row * rows_per_tile;
  if (row >= B * rows_per_tile) return;

  const int local_r = row % rows_per_tile;
  float2* out = rope + std::size_t(row) * k_dec_rope_pairs;
  if (local_r >= num_patches) {
    for (int j = 0; j < k_dec_rope_pairs; ++j) out[j] = float2{1.f, 0.f};
    return;
  }
  const float coords[3] = {2.f * ((float(local_r / (H * W)) + 0.5f) / float(T)) - 1.f,
                           2.f * ((float((local_r / W) % H) + 0.5f) / float(H)) - 1.f,
                           2.f * ((float(local_r % W) + 0.5f) / float(W)) - 1.f};
  constexpr float two_pi = 6.2831853071795864769f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float inv_f = powf(k_dec_rope_theta, -float(k) * 0.125f);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      float s, c;
      sincosf(two_pi * coords[a] * inv_f, &s, &c);
      out[a * 8 + k] = float2{c, s};
    }
  }
}

__global__ void __launch_bounds__(256)
embed_and_norm0_quant_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                             StaticWeights sw, __half* __restrict__ x_out, std::int8_t* __restrict__ q_codes,
                             float* __restrict__ q_scale) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  __shared__ float tok24[k_latent_channels];
  load_latent_tok24(z, b, local_r, num_patches, apply_post_quant, sw, tok24);

  float v[8], ss = 0.f;
  __half* x_row = x_out + std::size_t(row) * k_dec_dim;
  if (local_r < num_patches) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      float acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c) acc = fmaf(tok24[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      const __half h = __float2half_rn(acc);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else if (local_r < num_patches + k_dec_reg_tokens) {
    const float* rt = sw.reg_tokens + std::size_t(local_r - num_patches) * k_dec_dim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      const __half h = __float2half_rn(rt[ch]);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_row[warp * 256 + lane + 32 * j] = __float2half_rn(0.f);
      v[j] = 0.f;
    }
  }

  __shared__ float wbuf_ss[8], wbuf_peak[8];
  rms_norm_rotate_quantize(v, ss, sw.norm1, q_codes + std::size_t(row) * k_dec_dim, q_scale + row, wbuf_ss, wbuf_peak);
}

// bf16 variant: same embedding, RMSNorm output written as bf16 (no ConvRot, no int8 quantization)
__global__ void __launch_bounds__(256)
embed_and_norm0_bf16_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                            StaticWeights sw, __half* __restrict__ x_out, __nv_bfloat16* __restrict__ out_bf16) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  __shared__ float tok24[k_latent_channels];
  load_latent_tok24(z, b, local_r, num_patches, apply_post_quant, sw, tok24);

  float v[8], ss = 0.f;
  __half* x_row = x_out + std::size_t(row) * k_dec_dim;
  if (local_r < num_patches) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      float acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c) acc = fmaf(tok24[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      const __half h = __float2half_rn(acc);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else if (local_r < num_patches + k_dec_reg_tokens) {
    const float* rt = sw.reg_tokens + std::size_t(local_r - num_patches) * k_dec_dim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      const __half h = __float2half_rn(rt[ch]);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_row[warp * 256 + lane + 32 * j] = __float2half_rn(0.f);
      v[j] = 0.f;
    }
  }

  __shared__ float wbuf_ss[8];
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<256, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
  __nv_bfloat16* out_row = out_bf16 + std::size_t(row) * k_dec_dim;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int ch = warp * 256 + lane + 32 * j;
    out_row[ch] = __float2bfloat16_rn(v[j] * rstd * sw.norm1[ch]);
  }
}

// Native fp16 variant: same embedding/RMSNorm but activation stays half.
__global__ void __launch_bounds__(256)
embed_and_norm0_f16_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                           StaticWeights sw, __half* __restrict__ x_out, __half* __restrict__ out_f16) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  __shared__ float tok24[k_latent_channels];
  load_latent_tok24(z, b, local_r, num_patches, apply_post_quant, sw, tok24);

  float v[8], ss = 0.f;
  __half* x_row = x_out + std::size_t(row) * k_dec_dim;
  if (local_r < num_patches) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      float acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c) acc = fmaf(tok24[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      const __half h = __float2half_rn(acc);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else if (local_r < num_patches + k_dec_reg_tokens) {
    const float* rt = sw.reg_tokens + std::size_t(local_r - num_patches) * k_dec_dim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      const __half h = __float2half_rn(rt[ch]);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_row[warp * 256 + lane + 32 * j] = __float2half_rn(0.f);
      v[j] = 0.f;
    }
  }

  __shared__ float wbuf_ss[8];
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<256, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
  __half* out_row = out_f16 + std::size_t(row) * k_dec_dim;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int ch = warp * 256 + lane + 32 * j;
    out_row[ch] = __float2half_rn(v[j] * rstd * sw.norm1[ch]);
  }
}

__global__ void __launch_bounds__(256)
embed_and_norm0_quant_int4_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                                  StaticWeights sw, __half* __restrict__ x_out, std::uint8_t* __restrict__ q_codes,
                                  __half* __restrict__ q_scale_gn, int scale_stride) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int tid = threadIdx.x, col0 = tid * 8;

  __shared__ float tok24[k_latent_channels];
  load_latent_tok24(z, b, local_r, num_patches, apply_post_quant, sw, tok24);

  float v[8], ss = 0.f;
  uint4 xvec;
  __half2* xh2 = reinterpret_cast<__half2*>(&xvec);
  if (local_r < num_patches) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = col0 + j;
      float acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c) acc = fmaf(tok24[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      v[j] = __half2float(__float2half_rn(acc));
      ss += v[j] * v[j];
    }
  } else if (local_r < num_patches + k_dec_reg_tokens) {
    const float* rt = sw.reg_tokens + std::size_t(local_r - num_patches) * k_dec_dim + col0;
    const float4 a = *reinterpret_cast<const float4*>(rt), c4 = *reinterpret_cast<const float4*>(rt + 4);
    const float tmp[8] = {a.x, a.y, a.z, a.w, c4.x, c4.y, c4.z, c4.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = __half2float(__float2half_rn(tmp[j]));
      ss += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) xh2[i] = __float22half2_rn({v[2 * i], v[2 * i + 1]});
  reinterpret_cast<uint4*>(x_out + std::size_t(row) * k_dec_dim)[tid] = xvec;
  rms_norm_quant_int4_128(v, ss, row, sw.norm1, q_codes, q_scale_gn, scale_stride);
}

__global__ void unpatchify_kept_fp16_kernel(const float* __restrict__ proj, const float* __restrict__ bias,
                                            const int* __restrict__ kept_frames, int kept_count, int n_tiles, int T,
                                            int H, int W, __half* __restrict__ out) {
  const int Hp = H * k_vae_ratio, Wp = W * k_vae_ratio;
  const std::size_t total = std::size_t(n_tiles) * kept_count * k_rgb_channels * Hp * Wp;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % Wp); rem /= Wp;
  const int y = int(rem % Hp); rem /= Hp;
  const int c = int(rem % k_rgb_channels); rem /= k_rgb_channels;
  const int f = kept_frames[int(rem % kept_count)], b = int(rem / kept_count);
  const int tok = ((f / k_vae_ratio_t) * H + (y / k_vae_ratio)) * W + (x / k_vae_ratio);
  const int col = ((c * k_vae_ratio_t + (f % k_vae_ratio_t)) * k_vae_ratio + (y % k_vae_ratio)) * k_vae_ratio + (x % k_vae_ratio);
  out[idx] = __float2half_rn(proj[(std::size_t(b) * (T * H * W) + tok) * k_dec_proj_out_dim + col] + bias[col]);
}

__global__ void unpatchify_tile_f32_kernel(const float* __restrict__ proj, const float* __restrict__ bias, int T,
                                           int H, int W, float* __restrict__ out) {
  const int F = T * k_vae_ratio_t, Hp = H * k_vae_ratio, Wp = W * k_vae_ratio;
  const std::size_t total = std::size_t(k_rgb_channels) * F * Hp * Wp;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % Wp); rem /= Wp;
  const int y = int(rem % Hp); rem /= Hp;
  const int f = int(rem % F), c = int(rem / F);
  const int tok = ((f / k_vae_ratio_t) * H + (y / k_vae_ratio)) * W + (x / k_vae_ratio);
  const int col = ((c * k_vae_ratio_t + (f % k_vae_ratio_t)) * k_vae_ratio + (y % k_vae_ratio)) * k_vae_ratio + (x % k_vae_ratio);
  out[idx] = proj[std::size_t(tok) * k_dec_proj_out_dim + col] + bias[col];
}

__device__ __forceinline__ uint4 blend_f16x8(uint4 a_raw, uint4 b_raw, float wa, float wb) {
  const auto* ap = reinterpret_cast<const __half2*>(&a_raw);
  const auto* bp = reinterpret_cast<const __half2*>(&b_raw);
  uint4 out;
  auto* op = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 a = __half22float2(ap[k]), b = __half22float2(bp[k]);
    op[k] = __float22half2_rn(make_float2(a.x * wa + b.x * wb, a.y * wa + b.y * wb));
  }
  return out;
}

__global__ void __launch_bounds__(256)
blend_strip_y_vec8_kernel(const uint4* __restrict__ strip, uint4* __restrict__ tile, int FC, int th, int tw_v, int oy,
                          int full_w_v, int x0_v) {
  const int vx = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vx >= tw_v) return;
  const int y = int(blockIdx.y), fc = int(blockIdx.z);
  const float wb = float(y) / float(oy), wa = 1.f - wb;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4 a = l2::ld_stream<l2::Evict::first>(strip + (std::size_t(fc) * oy + y) * full_w_v + (x0_v + vx), pol);
  uint4* dst = tile + (std::size_t(fc) * th + y) * tw_v + vx;
  l2::st16<l2::Evict::first>(dst, blend_f16x8(a, l2::ld_rw<l2::Evict::first>(dst, pol), wa, wb), pol);
}

__global__ void blend_strip_y_kernel(const __half* __restrict__ strip, __half* __restrict__ tile, int FC, int th,
                                     int tw, int oy, int full_w, int x0) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * oy * tw) return;
  const int x = int(idx % tw), y = int((idx / tw) % oy), fc = int((idx / tw) / oy);
  const float wb = float(y) / float(oy), wa = 1.f - wb;
  const float a = __half2float(strip[(std::size_t(fc) * oy + y) * full_w + (x0 + x)]);
  __half* dst = tile + (std::size_t(fc) * th + y) * tw + x;
  *dst = __float2half_rn(a * wa + __half2float(*dst) * wb);
}

__global__ void blend_left_x_kernel(const __half* __restrict__ left_tail, __half* __restrict__ tile, int FC, int th,
                                    int tw, int ox) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * th * ox) return;
  const int x = int(idx % ox), y = int((idx / ox) % th), fc = int((idx / ox) / th);
  const float wb = float(x) / float(ox), wa = 1.f - wb;
  const float a = __half2float(left_tail[(std::size_t(fc) * th + y) * ox + x]);
  __half* dst = tile + (std::size_t(fc) * th + y) * tw + x;
  *dst = __float2half_rn(a * wa + __half2float(*dst) * wb);
}

__global__ void __launch_bounds__(256)
copy_rect_vec8_kernel(const uint4* __restrict__ src, int sh, int sw_v, int sy0, int sx0_v, uint4* __restrict__ dst,
                      int dh, int dw_v, int dy0, int dx0_v, int FC, int h, int w_v) {
  const int vx = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vx >= w_v) return;
  const int y = int(blockIdx.y), fc = int(blockIdx.z);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4 v = l2::ld_stream<l2::Evict::first>(src + (std::size_t(fc) * sh + (sy0 + y)) * sw_v + (sx0_v + vx), pol);
  l2::st16<l2::Evict::first>(dst + (std::size_t(fc) * dh + (dy0 + y)) * dw_v + (dx0_v + vx), v, pol);
}

__global__ void copy_rect_kernel(const __half* __restrict__ src, int sh, int sw, int sy0, int sx0,
                                 __half* __restrict__ dst, int dh, int dw, int dy0, int dx0, int FC, int h, int w) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * h * w) return;
  const int x = int(idx % w), y = int((idx / w) % h), fc = int((idx / w) / h);
  dst[(std::size_t(fc) * dh + (dy0 + y)) * dw + (dx0 + x)] = src[(std::size_t(fc) * sh + (sy0 + y)) * sw + (sx0 + x)];
}

__global__ void __launch_bounds__(256)
blend_temporal_vec8_kernel(const uint4* __restrict__ prev, uint4* __restrict__ cur, int ext, int chw_v) {
  const int vc = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vc >= chw_v) return;
  const int e = int(blockIdx.y);
  const float wb = float(e) / float(ext), wa = 1.f - wb;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t idx = std::size_t(e) * chw_v + vc;
  const uint4 a = l2::ld_stream<l2::Evict::first>(prev + idx, pol);
  const uint4 b = l2::ld_rw<l2::Evict::first>(cur + idx, pol);
  l2::st16<l2::Evict::first>(cur + idx, blend_f16x8(a, b, wa, wb), pol);
}

__global__ void blend_temporal_kernel(const __half* __restrict__ prev, __half* __restrict__ cur, int ext, int CHW) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(ext) * CHW) return;
  const float wb = float(int(idx / CHW)) / float(ext), wa = 1.f - wb;
  cur[idx] = __float2half_rn(__half2float(prev[idx]) * wa + __half2float(cur[idx]) * wb);
}

__global__ void finalize_frames_kernel(const __half* __restrict__ src, int F, int H, int W,
                                       std::uint8_t* __restrict__ out_u8, float* __restrict__ out_f32) {
  constexpr float mean[3] = {k_imagenet_mean[0], k_imagenet_mean[1], k_imagenet_mean[2]};
  constexpr float stdv[3] = {k_imagenet_std[0], k_imagenet_std[1], k_imagenet_std[2]};
  const std::size_t HW = std::size_t(H) * W, idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(F) * HW) return;
  const std::size_t f_base = std::size_t(int(idx / HW)) * k_rgb_channels * HW + (idx % HW);
  std::uint8_t* u8 = out_u8 + idx * k_rgb_channels;
  float* f32 = out_f32 ? (out_f32 + idx * k_rgb_channels) : nullptr;
#pragma unroll
  for (int c = 0; c < k_rgb_channels; ++c) {
    const float v = fminf(fmaxf(__half2float(src[f_base + std::size_t(c) * HW]) * stdv[c] + mean[c], 0.f), 1.f);
    u8[c] = static_cast<std::uint8_t>(rintf(v * 255.f));
    if (f32) f32[c] = v;
  }
}

__global__ void denorm_pack_tiles_kernel(const float* __restrict__ latent, const float* __restrict__ mean,
                                         const float* __restrict__ stdv, const int* __restrict__ tile_yx, int B,
                                         int t_src, int t0_lat, int ct, int h_lat, int w_lat, int th_lat, int tw_lat,
                                         float* __restrict__ dev_z) {
  const std::size_t per_tile = std::size_t(k_latent_channels) * ct * th_lat * tw_lat;
  const std::size_t total = std::size_t(B) * per_tile;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % tw_lat); rem /= tw_lat;
  const int y = int(rem % th_lat); rem /= th_lat;
  const int dt = int(rem % ct); rem /= ct;
  const int c = int(rem % k_latent_channels);
  const int bi = int(rem / k_latent_channels);
  const int y0 = tile_yx[2 * bi], x0 = tile_yx[2 * bi + 1];
  const int ti = min(t0_lat + dt, t_src - 1);
  const float val = latent[((std::size_t(c) * t_src + ti) * h_lat + (y0 + y)) * w_lat + (x0 + x)];
  dev_z[idx] = fmaf(val, stdv[c], mean[c]);
}

__device__ __forceinline__ __half normalize_fp16(__half x, int c) {
  constexpr float mean[3] = {k_imagenet_mean[0], k_imagenet_mean[1], k_imagenet_mean[2]};
  constexpr float stdv[3] = {k_imagenet_std[0], k_imagenet_std[1], k_imagenet_std[2]};
  __half v = __hmul(__hadd(x, __float2half_rn(1.f)), __float2half_rn(0.5f));
  return __hdiv(__hsub(v, __float2half_rn(mean[c])), __float2half_rn(stdv[c]));
}

template <bool IsModelIn>
__global__ void extract_tiles_kernel(const void* __restrict__ raw_src, int valid_t, int height, int width,
                                     const TileCoord* __restrict__ coords, int count, int d, int th, int tw,
                                     __half* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(count) * d * th * tw) return;
  const int x = int(idx % tw);
  std::size_t rem = idx / tw;
  const int y = int(rem % th);
  rem /= th;
  const int t = int(rem % d), b = int(rem / d);
  const int src_t = t < valid_t ? t : (valid_t - 1), src_y = coords[b].y0 + y, src_x = coords[b].x0 + x;
  __half* dst = out + idx * k_rgb_channels;
  if constexpr (!IsModelIn) {
    const auto* p = static_cast<const std::uint8_t*>(raw_src) +
                    ((std::size_t(src_t) * height + src_y) * width + src_x) * k_rgb_channels;
    for (int c = 0; c < k_rgb_channels; ++c)
      dst[c] = normalize_fp16(__float2half_rn(float(p[c]) / 255.f * 2.f - 1.f), c);
  } else {
    const auto* src = static_cast<const __half*>(raw_src);
    const std::size_t plane = std::size_t(valid_t) * height * width;
    const std::size_t pos = (std::size_t(src_t) * height + src_y) * width + src_x;
    for (int c = 0; c < k_rgb_channels; ++c) dst[c] = normalize_fp16(src[c * plane + pos], c);
  }
}

}

// 5.25 upstream fp16 fused activation kernels (used by image VAE / fp16 decode).
template <int Dim>
__global__ void __launch_bounds__(256)
add_scaled_f16_vec8_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, const float4* __restrict__ scale,
                           std::size_t n_vecs) {
  constexpr int k_vecs = Dim / 8;
  static_assert(Dim % 8 == 0 && (k_vecs & (k_vecs - 1)) == 0);
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vecs) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const int vc = int(idx & std::size_t(k_vecs - 1));
  const uint4 x_raw = l2::ld_rw<l2::Evict::first>(x + idx, pol);
  const uint4 y_raw = l2::ld_stream<l2::Evict::first>(y + idx, pol);
  const float4 s0 = scale[vc * 2];
  const float4 s1 = scale[vc * 2 + 1];
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  const auto* xp = reinterpret_cast<const __half2*>(&x_raw);
  const auto* yp = reinterpret_cast<const __half2*>(&y_raw);
  uint4 dst;
  auto* op = reinterpret_cast<__half2*>(&dst);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 xv = __half22float2(xp[k]);
    const float2 yv = __half22float2(yp[k]);
    op[k] = __float22half2_rn(make_float2(fmaf(yv.x, sv[2 * k], xv.x), fmaf(yv.y, sv[2 * k + 1], xv.y)));
  }
  l2::st16<l2::Evict::first>(x + idx, dst, pol);
}

template <int FfDim>
__global__ void __launch_bounds__(256)
swiglu_f16_vec8_kernel(const uint4* __restrict__ in, std::size_t n_vecs, uint4* __restrict__ out) {
  constexpr std::size_t k_vecs = std::size_t(FfDim) / 8;
  static_assert(FfDim % 8 == 0 && (k_vecs & (k_vecs - 1)) == 0);
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vecs) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t row = idx / k_vecs;
  const std::size_t vc = idx & (k_vecs - 1);
  const uint4* r = in + row * (2 * k_vecs);
  const uint4 g_raw = l2::ld_stream<l2::Evict::first>(r + vc, pol);
  const uint4 u_raw = l2::ld_stream<l2::Evict::first>(r + k_vecs + vc, pol);
  const auto* gp = reinterpret_cast<const __half2*>(&g_raw);
  const auto* up = reinterpret_cast<const __half2*>(&u_raw);
  uint4 dst;
  auto* op = reinterpret_cast<__half2*>(&dst);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 g = __half22float2(gp[k]);
    const float2 u = __half22float2(up[k]);
    const float r0 = (g.x / (1.f + __expf(-g.x))) * u.x;
    const float r1 = (g.y / (1.f + __expf(-g.y))) * u.y;
    op[k] = __float22half2_rn(make_float2(r0, r1));
  }
  l2::st16<l2::Evict::first>(out + idx, dst, pol);
}

// Convert the VAE's interleaved bf16 qkv buffer into three contiguous BTHD
// fp16 buffers for the standalone FA2 sm_70 kernel. q/k get the same RMSNorm
// and split-half RoPE used by the existing flash prepare path; v is copied.
__global__ void fa2_prepare_qkv_kernel(__nv_bfloat16* __restrict__ qkv,
                                       const float2* __restrict__ rope, int rows,
                                       __half* __restrict__ q_out, __half* __restrict__ k_out,
                                       __half* __restrict__ v_out) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  constexpr int heads = 32, dim = 64, pairs = 24;
  if (row >= rows) return;
  // nn::interleaved_qkv uses per-head [q,k,v] slices, not Q/K/V planes.
  const std::size_t base = std::size_t(row) * (3 * heads * dim) + std::size_t(head) * (3 * dim);
  // One warp owns one head. The 32 lanes jointly stage all 64 dimensions;
  // split-half RoPE needs partner dims d+24/d-24, which are not owned by the
  // same lane, so the [32][64] staging buffer was reading uninitialized slots.
  __shared__ float sq[64];
  __shared__ float sk[64];
  const float2 q0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + base)[lane]);
  const float2 k0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + base + dim)[lane]);
  const float2 vf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + base + 2 * dim)[lane]);
  sq[2 * lane + 0] = q0.x; sq[2 * lane + 1] = q0.y;
  sk[2 * lane + 0] = k0.x; sk[2 * lane + 1] = k0.y;
  __syncwarp();

  float qss = q0.x * q0.x + q0.y * q0.y;
  float kss = k0.x * k0.x + k0.y * k0.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    qss += __shfl_xor_sync(0xffffffffu, qss, off);
    kss += __shfl_xor_sync(0xffffffffu, kss, off);
  }
  const float qinv = rsqrtf(qss * (1.f / dim) + 1e-5f);
  const float kinv = rsqrtf(kss * (1.f / dim) + 1e-5f);
  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < dim; ++d) { sq[d] *= qinv; sk[d] *= kinv; }
  }
  __syncwarp();

  // rope_elem: d in [0,24) rotates with d+24; d in [24,48) rotates with d-24.
  // d >= 48 is unchanged.
  float qo0 = sq[2 * lane + 0], qo1 = sq[2 * lane + 1];
  float ko0 = sk[2 * lane + 0], ko1 = sk[2 * lane + 1];
  const int d0 = 2 * lane + 0, d1 = 2 * lane + 1;
  if (d0 < 2 * pairs) {
    const bool first = d0 < pairs;
    const int ri = first ? d0 : d0 - pairs;
    const int partner0 = first ? d0 + pairs : d0 - pairs;
    const float2 cs0 = rope[std::size_t(row) * pairs + ri];
    qo0 = first ? fmaf(sq[d0], cs0.x, -(sq[partner0] * cs0.y))
                : fmaf(sq[partner0], cs0.y, sq[d0] * cs0.x);
    ko0 = first ? fmaf(sk[d0], cs0.x, -(sk[partner0] * cs0.y))
                : fmaf(sk[partner0], cs0.y, sk[d0] * cs0.x);
  }
  if (d1 < 2 * pairs) {
    const bool first = d1 < pairs;
    const int ri = first ? d1 : d1 - pairs;
    const int partner1 = first ? d1 + pairs : d1 - pairs;
    const float2 cs1 = rope[std::size_t(row) * pairs + ri];
    qo1 = first ? fmaf(sq[d1], cs1.x, -(sq[partner1] * cs1.y))
                : fmaf(sq[partner1], cs1.y, sq[d1] * cs1.x);
    ko1 = first ? fmaf(sk[d1], cs1.x, -(sk[partner1] * cs1.y))
                : fmaf(sk[partner1], cs1.y, sk[d1] * cs1.x);
  }
  const std::size_t dst2 = (std::size_t(row) * heads + head) * (dim / 2) + lane;
  reinterpret_cast<__half2*>(q_out)[dst2] = __floats2half2_rn(qo0, qo1);
  reinterpret_cast<__half2*>(k_out)[dst2] = __floats2half2_rn(ko0, ko1);
  reinterpret_cast<__half2*>(v_out)[dst2] = __floats2half2_rn(vf.x, vf.y);
}

__global__ void fa2_finish_out_kernel(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                      std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

// Native fp16 qkv prepare: identical math to fa2_prepare_qkv_kernel but reads
// an fp16 interleaved qkv buffer, skipping any bf16 round-trip.
__global__ void fa2_prepare_qkv_f16_kernel(const __half* __restrict__ qkv,
                                           const float2* __restrict__ rope, int rows,
                                           __half* __restrict__ q_out, __half* __restrict__ k_out,
                                           __half* __restrict__ v_out) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  constexpr int heads = 32, dim = 64, pairs = 24;
  if (row >= rows) return;
  const std::size_t base = std::size_t(row) * (3 * heads * dim) + std::size_t(head) * (3 * dim);
  __shared__ float sq[64];
  __shared__ float sk[64];
  const float2 q0 = __half22float2(reinterpret_cast<const __half2*>(qkv + base)[lane]);
  const float2 k0 = __half22float2(reinterpret_cast<const __half2*>(qkv + base + dim)[lane]);
  const float2 vf = __half22float2(reinterpret_cast<const __half2*>(qkv + base + 2 * dim)[lane]);
  sq[2 * lane + 0] = q0.x; sq[2 * lane + 1] = q0.y;
  sk[2 * lane + 0] = k0.x; sk[2 * lane + 1] = k0.y;
  __syncwarp();

  float qss = q0.x * q0.x + q0.y * q0.y;
  float kss = k0.x * k0.x + k0.y * k0.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    qss += __shfl_xor_sync(0xffffffffu, qss, off);
    kss += __shfl_xor_sync(0xffffffffu, kss, off);
  }
  const float qinv = rsqrtf(qss * (1.f / dim) + 1e-5f);
  const float kinv = rsqrtf(kss * (1.f / dim) + 1e-5f);
  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < dim; ++d) { sq[d] *= qinv; sk[d] *= kinv; }
  }
  __syncwarp();

  float qo0 = sq[2 * lane + 0], qo1 = sq[2 * lane + 1];
  float ko0 = sk[2 * lane + 0], ko1 = sk[2 * lane + 1];
  const int d0 = 2 * lane + 0, d1 = 2 * lane + 1;
  if (d0 < 2 * pairs) {
    const bool first = d0 < pairs;
    const int ri = first ? d0 : d0 - pairs;
    const int partner0 = first ? d0 + pairs : d0 - pairs;
    const float2 cs0 = rope[std::size_t(row) * pairs + ri];
    qo0 = first ? fmaf(sq[d0], cs0.x, -(sq[partner0] * cs0.y))
                : fmaf(sq[partner0], cs0.y, sq[d0] * cs0.x);
    ko0 = first ? fmaf(sk[d0], cs0.x, -(sk[partner0] * cs0.y))
                : fmaf(sk[partner0], cs0.y, sk[d0] * cs0.x);
  }
  if (d1 < 2 * pairs) {
    const bool first = d1 < pairs;
    const int ri = first ? d1 : d1 - pairs;
    const int partner1 = first ? d1 + pairs : d1 - pairs;
    const float2 cs1 = rope[std::size_t(row) * pairs + ri];
    qo1 = first ? fmaf(sq[d1], cs1.x, -(sq[partner1] * cs1.y))
                : fmaf(sq[partner1], cs1.y, sq[d1] * cs1.x);
    ko1 = first ? fmaf(sk[d1], cs1.x, -(sk[partner1] * cs1.y))
                : fmaf(sk[partner1], cs1.y, sk[d1] * cs1.x);
  }
  const std::size_t dst2 = (std::size_t(row) * heads + head) * (dim / 2) + lane;
  reinterpret_cast<__half2*>(q_out)[dst2] = __floats2half2_rn(qo0, qo1);
  reinterpret_cast<__half2*>(k_out)[dst2] = __floats2half2_rn(ko0, ko1);
  reinterpret_cast<__half2*>(v_out)[dst2] = __floats2half2_rn(vf.x, vf.y);
}

// Debug-only: store elementwise absolute differences for a small sample.
__global__ void fa2_diff_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
                                float* out, std::size_t sample_count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= sample_count) return;
  const std::size_t idx = (i * 7919) % count;
  out[i] = fabsf(__bfloat162float(a[idx]) - __bfloat162float(b[idx]));
}

// Debug-only: full-tensor |a-b|, reduced per tile. The old sampled variant above
// only reached the first ~243 rows (tile 0), which is why per-layer "equality"
// was reported while tiles 1..N were never compared.
// tile_stats holds 3 floats per tile: [max |a-b|, sum |a-b|, sum |a|].
__global__ void fa2_diff_full_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                                     std::size_t tile_elems, int tiles, float* __restrict__ tile_stats) {
  const int tile = blockIdx.x;
  if (tile >= tiles) return;
  const std::size_t base = std::size_t(tile) * tile_elems;
  const std::size_t stride = std::size_t(gridDim.y) * blockDim.x;
  float mx = 0.f, sum = 0.f, ref = 0.f;
  for (std::size_t i = base + std::size_t(blockIdx.y) * blockDim.x + threadIdx.x; i < base + tile_elems; i += stride) {
    const float va = __bfloat162float(a[i]);
    const float d = fabsf(va - __bfloat162float(b[i]));
    sum += d;
    ref += fabsf(va);
    mx = fmaxf(mx, d);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    ref += __shfl_xor_sync(0xffffffffu, ref, off);
  }
  if ((threadIdx.x & 31) == 0) {
    // abs diffs are non-negative, so the IEEE bit pattern orders like the value.
    atomicMax(reinterpret_cast<unsigned*>(tile_stats + 3 * tile), __float_as_uint(mx));
    atomicAdd(tile_stats + 3 * tile + 1, sum);
    atomicAdd(tile_stats + 3 * tile + 2, ref);
  }
}

void launch_fa2_diff_full(const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t tile_elems,
                          int tiles, float* dev_tile_stats, cudaStream_t stream) {
  if (tiles <= 0 || tile_elems == 0) return;
  CUDA_CHECK(cudaMemsetAsync(dev_tile_stats, 0, std::size_t(tiles) * 3 * sizeof(float), stream));
  const int threads = 256;
  const int per_tile = static_cast<int>((tile_elems + threads - 1) / threads);
  const dim3 grid(tiles, per_tile > 512 ? 512 : (per_tile < 1 ? 1 : per_tile));
  fa2_diff_full_kernel<<<grid, threads, 0, stream>>>(a, b, tile_elems, tiles, dev_tile_stats);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fa2_diff(const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
                     float* dev_out, std::size_t sample_count, cudaStream_t stream) {
  if (count == 0 || sample_count == 0) return;
  fa2_diff_kernel<<<blocks_for(sample_count, 256), 256, 0, stream>>>(a, b, count, dev_out, sample_count);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fa2_prepare_qkv(__nv_bfloat16* qkv, const float2* rope, int rows,
                            __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream) {
  if (rows <= 0) return;
  dim3 grid(rows, 32);
  fa2_prepare_qkv_kernel<<<grid, 32, 0, stream>>>(qkv, rope, rows, q_out, k_out, v_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fa2_prepare_qkv_f16(const __half* qkv, const float2* rope, int rows,
                                __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream) {
  if (rows <= 0) return;
  dim3 grid(rows, 32);
  fa2_prepare_qkv_f16_kernel<<<grid, 32, 0, stream>>>(qkv, rope, rows, q_out, k_out, v_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fa2_finish_out(const __half* fa2_out, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  fa2_finish_out_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(fa2_out, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void launch_fa2_finish_out_f16(const __half* fa2_out, __half* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  CUDA_CHECK(cudaMemcpyAsync(out, fa2_out, count * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
}

void launch_build_rope(int B, int T, int H, int W, float2* rope, std::int32_t* segs, cudaStream_t stream) {
  const std::size_t rows = std::size_t(B) * (std::size_t(T) * H * W + k_dec_suffix_tokens);
  build_rope_kernel<<<blocks_for(rows, 256), 256, 0, stream>>>(B, T, H, W, rope, segs);
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_norm0_quant(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                              const StaticWeights& sw, __half* x_out, std::int8_t* q_codes, float* q_scale,
                              cudaStream_t stream) {
  const int total_rows = B * (T * H * W + k_dec_suffix_tokens);
  embed_and_norm0_quant_kernel<<<total_rows, 256, 0, stream>>>(
      z, T, H, W, apply_post_quant, sw, x_out, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_norm0_bf16(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                             const StaticWeights& sw, __half* x_out, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  const int total_rows = B * (T * H * W + k_dec_suffix_tokens);
  embed_and_norm0_bf16_kernel<<<total_rows, 256, 0, stream>>>(z, T, H, W, apply_post_quant, sw, x_out, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_norm0_f16(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                            const StaticWeights& sw, __half* x_out, __half* out_f16, cudaStream_t stream) {
  const int total_rows = B * (T * H * W + k_dec_suffix_tokens);
  embed_and_norm0_f16_kernel<<<total_rows, 256, 0, stream>>>(z, T, H, W, apply_post_quant, sw, x_out, out_f16);
  CUDA_CHECK(cudaGetLastError());
}

void launch_add_scaled_f16(__half* x, const __half* y, const float* scale, int rows, int dim, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!aligned16(x) || !aligned16(y) || !aligned16(scale))
    throw std::invalid_argument("vae::add_scaled_f16: pointers must be 16-byte aligned");
  const std::size_t n_vecs = std::size_t(rows) * (std::size_t(dim) / 8);
  const unsigned grid = static_cast<unsigned>(blocks_for(n_vecs, 256));
  auto* xv = reinterpret_cast<uint4*>(x);
  const auto* yv = reinterpret_cast<const uint4*>(y);
  const auto* sv = reinterpret_cast<const float4*>(scale);
  if (dim == 1024)
    add_scaled_f16_vec8_kernel<1024><<<grid, 256, 0, stream>>>(xv, yv, sv, n_vecs);
  else if (dim == 2048)
    add_scaled_f16_vec8_kernel<2048><<<grid, 256, 0, stream>>>(xv, yv, sv, n_vecs);
  else
    throw std::invalid_argument("vae::add_scaled_f16: unsupported dim " + std::to_string(dim));
  CUDA_CHECK(cudaGetLastError());
}

void launch_swiglu_f16(const __half* in, int rows, int ff_dim, __half* out, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!aligned16(in) || !aligned16(out))
    throw std::invalid_argument("vae::swiglu_f16: pointers must be 16-byte aligned");
  const std::size_t n_vecs = std::size_t(rows) * (std::size_t(ff_dim) / 8);
  const unsigned grid = static_cast<unsigned>(blocks_for(n_vecs, 256));
  const auto* iv = reinterpret_cast<const uint4*>(in);
  auto* ov = reinterpret_cast<uint4*>(out);
  if (ff_dim == 4096)
    swiglu_f16_vec8_kernel<4096><<<grid, 256, 0, stream>>>(iv, n_vecs, ov);
  else if (ff_dim == 8192)
    swiglu_f16_vec8_kernel<8192><<<grid, 256, 0, stream>>>(iv, n_vecs, ov);
  else
    throw std::invalid_argument("vae::swiglu_f16: unsupported ff_dim " + std::to_string(ff_dim));
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_norm0_quant_int4(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                                   const StaticWeights& sw, __half* x_out, std::uint8_t* q_codes,
                                   __half* q_scale_gn, int scale_stride, cudaStream_t stream) {
  const int total_rows = B * (T * H * W + k_dec_suffix_tokens);
  embed_and_norm0_quant_int4_kernel<<<total_rows, 256, 0, stream>>>(
      z, T, H, W, apply_post_quant, sw, x_out, q_codes, q_scale_gn, scale_stride);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_kept(const float* proj, const float* bias, const int* kept_frames, int kept_count, int n_tiles,
                            int T, int H, int W, __half* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(n_tiles) * kept_count * k_rgb_channels * (H * k_vae_ratio) * (W * k_vae_ratio);
  unpatchify_kept_fp16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
      proj, bias, kept_frames, kept_count, n_tiles, T, H, W, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_tile_f32(const float* proj, const float* bias, int T, int H, int W, float* out,
                                cudaStream_t stream) {
  const std::size_t n = std::size_t(k_rgb_channels) * (T * k_vae_ratio_t) * (H * k_vae_ratio) * (W * k_vae_ratio);
  unpatchify_tile_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(proj, bias, T, H, W, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_strip_y(const __half* strip, __half* tile, int FC, int th, int tw, int oy, int full_w, int x0,
                          cudaStream_t stream) {
  const bool vec8 = (tw % 8 == 0) && (full_w % 8 == 0) && (x0 % 8 == 0) && (oy <= 65535) && (FC <= 65535) &&
                    (reinterpret_cast<std::uintptr_t>(strip) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(tile) % 16 == 0);
  if (vec8 && FC > 0 && oy > 0 && tw > 0) {
    const dim3 grid(static_cast<unsigned>(blocks_for(tw >> 3, 256)), static_cast<unsigned>(oy), static_cast<unsigned>(FC));
    blend_strip_y_vec8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(strip), reinterpret_cast<uint4*>(tile), FC, th, tw >> 3, oy, full_w >> 3, x0 >> 3);
  } else {
    blend_strip_y_kernel<<<blocks_for(std::size_t(FC) * oy * tw, 256), 256, 0, stream>>>(strip, tile, FC, th, tw, oy, full_w, x0);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_left_x(const __half* left_tail, __half* tile, int FC, int th, int tw, int ox, cudaStream_t stream) {
  blend_left_x_kernel<<<blocks_for(std::size_t(FC) * th * ox, 256), 256, 0, stream>>>(left_tail, tile, FC, th, tw, ox);
  CUDA_CHECK(cudaGetLastError());
}

void launch_copy_rect(const __half* src, int sh, int sw, int sy0, int sx0, __half* dst, int dh, int dw, int dy0,
                      int dx0, int FC, int h, int w, cudaStream_t stream) {
  const bool vec8 = (w % 8 == 0) && (sw % 8 == 0) && (sx0 % 8 == 0) && (dw % 8 == 0) && (dx0 % 8 == 0) &&
                    (h <= 65535) && (FC <= 65535) &&
                    (reinterpret_cast<std::uintptr_t>(src) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(dst) % 16 == 0);
  if (vec8 && FC > 0 && h > 0 && w > 0) {
    const dim3 grid(static_cast<unsigned>(blocks_for(w >> 3, 256)), static_cast<unsigned>(h), static_cast<unsigned>(FC));
    copy_rect_vec8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), sh, sw >> 3, sy0, sx0 >> 3, reinterpret_cast<uint4*>(dst), dh, dw >> 3, dy0,
        dx0 >> 3, FC, h, w >> 3);
  } else {
    copy_rect_kernel<<<blocks_for(std::size_t(FC) * h * w, 256), 256, 0, stream>>>(src, sh, sw, sy0, sx0, dst, dh, dw, dy0, dx0, FC, h, w);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_temporal(const __half* prev, __half* cur, int ext, int CHW, cudaStream_t stream) {
  const bool vec8 = (CHW % 8 == 0) && (ext <= 65535) &&
                    (reinterpret_cast<std::uintptr_t>(prev) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(cur) % 16 == 0);
  if (vec8 && ext > 0 && CHW > 0) {
    const dim3 grid(static_cast<unsigned>(blocks_for(CHW >> 3, 256)), static_cast<unsigned>(ext));
    blend_temporal_vec8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(prev), reinterpret_cast<uint4*>(cur), ext, CHW >> 3);
  } else {
    blend_temporal_kernel<<<blocks_for(std::size_t(ext) * CHW, 256), 256, 0, stream>>>(prev, cur, ext, CHW);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_finalize_frames(const __half* src, int F, int H, int W, std::uint8_t* out_u8, float* out_f32,
                            cudaStream_t stream) {
  finalize_frames_kernel<<<blocks_for(std::size_t(F) * H * W, 256), 256, 0, stream>>>(src, F, H, W, out_u8, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

void launch_denorm_pack_tiles(const float* latent, const float* mean, const float* stdv,
                              const int* tile_yx, int B, int t_src, int t0_lat, int ct,
                              int h_lat, int w_lat, int th_lat, int tw_lat, float* dev_z, cudaStream_t stream) {
  const std::size_t n = std::size_t(B) * k_latent_channels * ct * th_lat * tw_lat;
  denorm_pack_tiles_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
      latent, mean, stdv, tile_yx, B, t_src, t0_lat, ct, h_lat, w_lat, th_lat, tw_lat, dev_z);
  CUDA_CHECK(cudaGetLastError());
}

void launch_extract_tiles(const void* raw_src, bool is_model_in, int valid_t, int height, int width,
                          const TileCoord* coords, int count, int d, int th, int tw, __half* out,
                          cudaStream_t stream) {
  const std::size_t elems = std::size_t(count) * d * th * tw;
  if (is_model_in) {
    extract_tiles_kernel<true><<<blocks_for(elems, 256), 256, 0, stream>>>(
        raw_src, valid_t, height, width, coords, count, d, th, tw, out);
  } else {
    extract_tiles_kernel<false><<<blocks_for(elems, 256), 256, 0, stream>>>(
        raw_src, valid_t, height, width, coords, count, d, th, tw, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

}
