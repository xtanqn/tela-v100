// CUDA kernels for the SolVAE block-major decoder path.
#include "models/h3/kernels/video_vae_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace tela::vae {
namespace {

constexpr int kGlobals = 5;

// One block per block-major residual row. A token row embeds a denormalized
// latent token; a global row embeds register tokens 0..3 or zero for slot 4.
// Outputs match the standard bf16 VAE embed path: fp16 residual `x` and
// RMSNormed bf16 activation `act0` used by the first attention qkv projection.
__global__ void __launch_bounds__(256)
sol_embed_norm0_kernel(const float* __restrict__ z, int tokens,
                       const int* __restrict__ tok_src,
                       const int* __restrict__ global_slot,
                       const StaticWeights sw, bool apply_post_quant,
                       __half* __restrict__ x_out,
                       __nv_bfloat16* __restrict__ act_out) {
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int src = tok_src[row];
  const int gslot = global_slot[row];
  const std::size_t off = std::size_t(row) * k_dec_dim;

  __shared__ float tok[k_latent_channels];
  if (src >= 0 && threadIdx.x < k_latent_channels) {
    const int c = threadIdx.x;
    const float raw = z[std::size_t(c) * std::size_t(tokens) + src];
    if (apply_post_quant) {
      float acc = sw.post_q_b[c];
      const float* wrow = sw.post_q_w + std::size_t(c) * k_latent_channels;
      for (int k = 0; k < k_latent_channels; ++k)
        acc = fmaf(z[std::size_t(k) * std::size_t(tokens) + src], wrow[k], acc);
      tok[c] = __half2float(__float2half_rn(acc));
    } else {
      tok[c] = raw;
    }
  }
  __syncthreads();

  float v[8], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int ch = warp * 256 + lane + 32 * j;
    float acc = 0.f;
    if (src >= 0) {
      acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c)
        acc = fmaf(tok[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
    } else if (gslot >= 0 && gslot < k_dec_reg_tokens) {
      acc = sw.reg_tokens[std::size_t(gslot) * k_dec_dim + ch];
    }
    const __half h = __float2half_rn(acc);
    x_out[off + ch] = h;
    v[j] = __half2float(h);
    ss += v[j] * v[j];
  }

  __shared__ float wbuf_ss[8];
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<256, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int ch = warp * 256 + lane + 32 * j;
    act_out[off + ch] = __float2bfloat16_rn(v[j] * rstd * sw.norm1[ch]);
  }
}

}  // namespace

void launch_sol_embed_norm0(const float* z, int tokens,
                            const int* tok_src, const int* global_slot, int rows,
                            const StaticWeights& sw, bool apply_post_quant,
                            __half* x_out, __nv_bfloat16* act_out, cudaStream_t stream) {
  if (rows <= 0) return;
  sol_embed_norm0_kernel<<<rows, 256, 0, stream>>>(z, tokens, tok_src, global_slot, sw, apply_post_quant,
                                                  x_out, act_out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void sol_build_rope_kernel(const float* __restrict__ ids, int rows, float2* __restrict__ rope) {
  const int row = blockIdx.x;
  const int k = threadIdx.x;
  if (row >= rows || k >= k_dec_rope_pairs) return;
  // ids are 3 window-local coordinates in [-1,1]; each coordinate owns 8 pairs.
  const int axis = k >> 3, freq = k & 7;
  const float coord = ids[std::size_t(row) * 3 + axis];
  const float theta = powf(k_dec_rope_theta, -float(freq) / 8.f);
  float s, c;
  sincosf(6.2831853071795864769f * coord * theta, &s, &c);
  rope[std::size_t(row) * k_dec_rope_pairs + k] = make_float2(c, s);
}

// Gather q/k/v for one attention window from block-major qkv rows into packed
// BTHD fp16 buffers. q uses q_rows, k/v use k_rows. q/k receive RMSNorm +
// split-half RoPE; v is copied unchanged.
__global__ void sol_gather_window_kernel(const __nv_bfloat16* __restrict__ qkv,
                                         const float2* __restrict__ rope,
                                         const int* __restrict__ q_offsets,
                                         const int* __restrict__ q_rows,
                                         const int* __restrict__ k_offsets,
                                         const int* __restrict__ k_rows,
                                         int window_index,
                                         __half* __restrict__ q_out,
                                         __half* __restrict__ k_out,
                                         __half* __restrict__ v_out) {
  const int out_row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int q_begin = q_offsets[window_index], q_len = q_offsets[window_index + 1] - q_begin;
  const int k_begin = k_offsets[window_index], k_len = k_offsets[window_index + 1] - k_begin;
  const int rows = q_len > k_len ? q_len : k_len;
  if (out_row >= rows) return;

  constexpr int dim = 64, pairs = 24;
  const std::size_t dst2 = (std::size_t(out_row) * k_dec_heads + head) * (dim / 2) + lane;

  // One warp handles one (out_row, head) and owns all 64 dims as 32 float2s,
  // matching the existing flash prepare layout.
  __shared__ float sq[64], sk[64];
  auto load_vec = [&](int src_row, int which, float* dst) {
    const std::size_t src = std::size_t(src_row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim) + which * dim;
    const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + src)[lane]);
    dst[2 * lane] = v.x; dst[2 * lane + 1] = v.y;
  };

  if (out_row < q_len) load_vec(q_rows[q_begin + out_row], 0, sq);
  if (out_row < k_len) load_vec(k_rows[k_begin + out_row], 1, sk);
  __syncwarp();

  // RMSNorm over the full 64 dims; Q and K are independent heads.
  float qss = 0.f, kss = 0.f;
  const float2 qpair = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(
      qkv + std::size_t(q_rows[q_begin + (out_row < q_len ? out_row : 0)]) * k_dec_qkv_dim +
      std::size_t(head) * (3 * dim))[lane]);
  const float2 kpair = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(
      qkv + std::size_t(k_rows[k_begin + (out_row < k_len ? out_row : 0)]) * k_dec_qkv_dim +
      std::size_t(head) * (3 * dim) + dim)[lane]);
  qss = qpair.x * qpair.x + qpair.y * qpair.y;
  kss = kpair.x * kpair.x + kpair.y * kpair.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    qss += __shfl_xor_sync(0xffffffffu, qss, off);
    kss += __shfl_xor_sync(0xffffffffu, kss, off);
  }
  const float qinv = rsqrtf(qss * (1.f / float(dim)) + k_dec_eps);
  const float kinv = rsqrtf(kss * (1.f / float(dim)) + k_dec_eps);
  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < dim; ++d) { sq[d] *= qinv; sk[d] *= kinv; }
  }
  __syncwarp();

  // V is copied unchanged, K gets qk norm + split-half rope.
  if (out_row < k_len) {
    const int row = k_rows[k_begin + out_row];
    const std::size_t src = std::size_t(row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim);
    const float2 vraw = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + src + 2 * dim)[lane]);
    reinterpret_cast<__half2*>(v_out)[dst2] = __floats2half2_rn(vraw.x, vraw.y);
    float out[2] = {sk[2 * lane], sk[2 * lane + 1]};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = 2 * lane + j;
      if (d < 2 * pairs) {
        const bool first = d < pairs;
        const int partner = first ? d + pairs : d - pairs;
        const int ri = first ? d : d - pairs;
        const float2 cs = rope[std::size_t(row) * pairs + ri];
        out[j] = first ? fmaf(sk[d], cs.x, -(sk[partner] * cs.y))
                       : fmaf(sk[partner], cs.y, sk[d] * cs.x);
      }
    }
    reinterpret_cast<__half2*>(k_out)[dst2] = __floats2half2_rn(out[0], out[1]);
  }

  if (out_row < q_len) {
    const int row = q_rows[q_begin + out_row];
    float out[2] = {sq[2 * lane], sq[2 * lane + 1]};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = 2 * lane + j;
      if (d < 2 * pairs) {
        const bool first = d < pairs;
        const int partner = first ? d + pairs : d - pairs;
        const int ri = first ? d : d - pairs;
        const float2 cs = rope[std::size_t(row) * pairs + ri];
        out[j] = first ? fmaf(sq[d], cs.x, -(sq[partner] * cs.y))
                       : fmaf(sq[partner], cs.y, sq[d] * cs.x);
      }
    }
    reinterpret_cast<__half2*>(q_out)[dst2] = __floats2half2_rn(out[0], out[1]);
  }
}

__global__ void sol_scatter_window_kernel(const __half* __restrict__ attn_out,
                                          const int* __restrict__ q_rows,
                                          __nv_bfloat16* __restrict__ out) {
  const int out_row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int row = q_rows[out_row];
  const std::size_t src2 = (std::size_t(out_row) * k_dec_heads + head) * 32 + lane;
  const std::size_t dst = std::size_t(row) * k_dec_dim + std::size_t(head) * 64 + 2 * lane;
  const __half2 v = reinterpret_cast<const __half2*>(attn_out)[src2];
  const float2 f = __half22float2(v);
  reinterpret_cast<__nv_bfloat162*>(out + dst)[0] = __floats2bfloat162_rn(f.x, f.y);
}

void launch_sol_build_rope(const float* ids, int rows, float2* rope, cudaStream_t stream) {
  if (rows <= 0) return;
  sol_build_rope_kernel<<<rows, k_dec_rope_pairs, 0, stream>>>(ids, rows, rope);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_gather_window(const __nv_bfloat16* qkv, const float2* rope,
                              const int* q_offsets, const int* q_rows, int q_len,
                              const int* k_offsets, const int* k_rows, int k_len,
                              int window_index, __half* q, __half* k, __half* v, cudaStream_t stream) {
  const int rows = q_len > k_len ? q_len : k_len;
  if (rows <= 0) return;
  dim3 grid(rows, k_dec_heads);
  sol_gather_window_kernel<<<grid, 32, 0, stream>>>(
      qkv, rope, q_offsets, q_rows, k_offsets, k_rows, window_index, q, k, v);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_scatter_window(const __half* attn_out, const int* q_rows, int q_len,
                               __nv_bfloat16* out, cudaStream_t stream) {
  if (q_len <= 0) return;
  dim3 grid(q_len, k_dec_heads);
  sol_scatter_window_kernel<<<grid, 32, 0, stream>>>(attn_out, q_rows, out);
  CUDA_CHECK(cudaGetLastError());
}

// Global rows are only five queries. The first four are register tokens and
// the fifth is zero; ComfyUI intentionally keeps them free of rope.
__global__ void sol_gather_global_kernel(const __nv_bfloat16* __restrict__ qkv,
                                         const float2* __restrict__ rope,
                                         const int* __restrict__ glob,
                                         int block_index, int block_rows_begin, int block_rows,
                                         __half* __restrict__ q,
                                         __half* __restrict__ k,
                                         __half* __restrict__ v) {
  const int idx = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  constexpr int dim = 64, pairs = 24;
  __shared__ float sq[64], sk[64];

  auto load_vec = [&](int row, int which, float* dst) {
    const std::size_t src = std::size_t(row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim) + which * dim;
    const float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + src)[lane]);
    dst[2 * lane] = x.x;
    dst[2 * lane + 1] = x.y;
  };
  auto qk_norm_rope = [&](float* vals, int row, __half* dst) {
    float ss = vals[2 * lane] * vals[2 * lane] + vals[2 * lane + 1] * vals[2 * lane + 1];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss * (1.f / float(dim)) + k_dec_eps);
    if (lane == 0) {
#pragma unroll
      for (int d = 0; d < dim; ++d) vals[d] *= inv;
    }
    __syncwarp();
    float out[2] = {vals[2 * lane], vals[2 * lane + 1]};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = 2 * lane + j;
      if (d < 2 * pairs) {
        const bool first = d < pairs;
        const int partner = first ? d + pairs : d - pairs;
        const int ri = first ? d : d - pairs;
        const float2 cs = rope[std::size_t(row) * pairs + ri];
        out[j] = first ? fmaf(vals[d], cs.x, -(vals[partner] * cs.y))
                       : fmaf(vals[partner], cs.y, vals[d] * cs.x);
      }
    }
    const std::size_t dst2 = (std::size_t(idx) * k_dec_heads + head) * 32 + lane;
    reinterpret_cast<__half2*>(dst)[dst2] = __floats2half2_rn(out[0], out[1]);
  };

  if (idx < kGlobals) {
    const int row = glob[block_index * kGlobals + idx];
    load_vec(row, 0, sq);
    __syncwarp();
    qk_norm_rope(sq, row, q);
  }
  if (idx < block_rows) {
    const int row = block_rows_begin + idx;
    load_vec(row, 1, sk);
    const std::size_t src = std::size_t(row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim);
    const float2 vf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + src + 2 * dim)[lane]);
    __syncwarp();
    qk_norm_rope(sk, row, k);
    const std::size_t dst2 = (std::size_t(idx) * k_dec_heads + head) * 32 + lane;
    reinterpret_cast<__half2*>(v)[dst2] = __floats2half2_rn(vf.x, vf.y);
  }
}

__global__ void sol_scatter_global_kernel(const __half* __restrict__ attn_out,
                                          const int* __restrict__ glob,
                                          int block_index,
                                          __nv_bfloat16* __restrict__ out) {
  const int qrow = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  if (qrow >= kGlobals) return;
  const int row = glob[block_index * kGlobals + qrow];
  const std::size_t src2 = (std::size_t(qrow) * k_dec_heads + head) * 32 + lane;
  const std::size_t dst = std::size_t(row) * k_dec_dim + std::size_t(head) * 64 + 2 * lane;
  const float2 f = __half22float2(reinterpret_cast<const __half2*>(attn_out)[src2]);
  reinterpret_cast<__nv_bfloat162*>(out + dst)[0] = __floats2bfloat162_rn(f.x, f.y);
}

void launch_sol_gather_global(const __nv_bfloat16* qkv, const float2* rope,
                              const int* glob, int block_index, int block_rows_begin, int block_rows,
                              __half* q, __half* k, __half* v, cudaStream_t stream) {
  if (block_rows <= 0) return;
  dim3 grid(block_rows > kGlobals ? block_rows : kGlobals, k_dec_heads);
  sol_gather_global_kernel<<<grid, 32, 0, stream>>>(qkv, rope, glob, block_index, block_rows_begin, block_rows, q, k, v);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_scatter_global(const __half* attn_out, const int* glob, int block_index,
                               __nv_bfloat16* out, cudaStream_t stream) {
  dim3 grid(kGlobals, k_dec_heads);
  sol_scatter_global_kernel<<<grid, 32, 0, stream>>>(attn_out, glob, block_index, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void sol_gather_rows_kernel(const __half* __restrict__ src,
                                       const int* __restrict__ rows,
                                       int count,
                                       __half* __restrict__ dst) {
  const int i = int(blockIdx.x);
  if (i >= count) return;
  const int row = rows[i];
  constexpr int kVec = 8;  // 16 bytes = 8 half
  const uint4* s = reinterpret_cast<const uint4*>(src + std::size_t(row) * k_dec_dim);
  uint4* d = reinterpret_cast<uint4*>(dst + std::size_t(i) * k_dec_dim);
  for (int v = int(threadIdx.x); v < k_dec_dim / kVec; v += int(blockDim.x))
    d[v] = s[v];
}

void launch_sol_gather_rows(const __half* src, const int* rows, int count, __half* dst, cudaStream_t stream) {
  if (count <= 0) return;
  const int threads = 256;
  sol_gather_rows_kernel<<<count, threads, 0, stream>>>(src, rows, count, dst);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void sol_unpatchify_kernel(const float* __restrict__ proj, const float* __restrict__ bias,
                                      const int* __restrict__ src_frames, int F, int t0_lat, int H, int W,
                                      __half* __restrict__ out) {
  const int Hp = H * k_vae_ratio, Wp = W * k_vae_ratio;
  const std::size_t dst_idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(F) * k_rgb_channels * Hp * Wp;
  if (dst_idx >= total) return;
  std::size_t rem = dst_idx;
  const int x = int(rem % Wp); rem /= Wp;
  const int y = int(rem % Hp); rem /= Hp;
  const int c = int(rem % k_rgb_channels); rem /= k_rgb_channels;
  const int f = src_frames[int(rem)];
  const int lat_t = t0_lat + f / k_vae_ratio_t;
  const int tok = (lat_t * H + (y / k_vae_ratio)) * W + (x / k_vae_ratio);
  const int col = ((c * k_vae_ratio_t + (f % k_vae_ratio_t)) * k_vae_ratio + (y % k_vae_ratio)) * k_vae_ratio +
                  (x % k_vae_ratio);
  out[dst_idx] = __float2half_rn(proj[std::size_t(tok) * k_dec_proj_out_dim + col] + bias[col]);
}

void launch_sol_unpatchify(const float* proj, const float* bias, const int* src_frames, int F,
                           int t0_lat, int H, int W, __half* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(k_rgb_channels) * F * (H * k_vae_ratio) * (W * k_vae_ratio);
  const int threads = 256;
  const int blocks = int((n + threads - 1) / threads);
  sol_unpatchify_kernel<<<blocks, threads, 0, stream>>>(proj, bias, src_frames, F, t0_lat, H, W, out);
  CUDA_CHECK(cudaGetLastError());
}

// ---- Native fp16 variants of the SolVAE kernels ----

__global__ void __launch_bounds__(256)
sol_embed_norm0_f16_kernel(const float* __restrict__ z, int tokens,
                           const int* __restrict__ tok_src,
                           const int* __restrict__ global_slot,
                           const StaticWeights sw, bool apply_post_quant,
                           __half* __restrict__ x_out,
                           __half* __restrict__ act_out) {
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int src = tok_src[row];
  const int gslot = global_slot[row];
  const std::size_t off = std::size_t(row) * k_dec_dim;

  __shared__ float tok[k_latent_channels];
  if (src >= 0 && threadIdx.x < k_latent_channels) {
    const int c = threadIdx.x;
    const float raw = z[std::size_t(c) * std::size_t(tokens) + src];
    if (apply_post_quant) {
      float acc = sw.post_q_b[c];
      const float* wrow = sw.post_q_w + std::size_t(c) * k_latent_channels;
      for (int k = 0; k < k_latent_channels; ++k)
        acc = fmaf(z[std::size_t(k) * std::size_t(tokens) + src], wrow[k], acc);
      tok[c] = __half2float(__float2half_rn(acc));
    } else {
      tok[c] = raw;
    }
  }
  __syncthreads();

  float v[8], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int ch = warp * 256 + lane + 32 * j;
    float acc = 0.f;
    if (src >= 0) {
      acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c)
        acc = fmaf(tok[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
    } else if (gslot >= 0 && gslot < k_dec_reg_tokens) {
      acc = sw.reg_tokens[std::size_t(gslot) * k_dec_dim + ch];
    }
    const __half h = __float2half_rn(acc);
    x_out[off + ch] = h;
    v[j] = __half2float(h);
    ss += v[j] * v[j];
  }

  __shared__ float wbuf_ss[8];
  const float rstd =
      rsqrtf(kernels::block_reduce_sum<256, false>(ss, wbuf_ss) * (1.f / float(k_dec_dim)) + k_dec_eps);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int ch = warp * 256 + lane + 32 * j;
    act_out[off + ch] = __float2half_rn(v[j] * rstd * sw.norm1[ch]);
  }
}

__global__ void sol_gather_window_f16_kernel(const __half* __restrict__ qkv,
                                             const float2* __restrict__ rope,
                                             const int* __restrict__ q_offsets,
                                             const int* __restrict__ q_rows,
                                             const int* __restrict__ k_offsets,
                                             const int* __restrict__ k_rows,
                                             int window_index,
                                             __half* __restrict__ q_out,
                                             __half* __restrict__ k_out,
                                             __half* __restrict__ v_out) {
  const int out_row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int q_begin = q_offsets[window_index], q_len = q_offsets[window_index + 1] - q_begin;
  const int k_begin = k_offsets[window_index], k_len = k_offsets[window_index + 1] - k_begin;
  const int rows = q_len > k_len ? q_len : k_len;
  if (out_row >= rows) return;

  constexpr int dim = 64, pairs = 24;
  const std::size_t dst2 = (std::size_t(out_row) * k_dec_heads + head) * (dim / 2) + lane;

  __shared__ float sq[64], sk[64];
  auto load_vec = [&](int src_row, int which, float* dst) {
    const std::size_t src = std::size_t(src_row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim) + which * dim;
    const float2 v = __half22float2(reinterpret_cast<const __half2*>(qkv + src)[lane]);
    dst[2 * lane] = v.x; dst[2 * lane + 1] = v.y;
  };

  if (out_row < q_len) load_vec(q_rows[q_begin + out_row], 0, sq);
  if (out_row < k_len) load_vec(k_rows[k_begin + out_row], 1, sk);
  __syncwarp();

  float qss = 0.f, kss = 0.f;
  const float2 qpair = __half22float2(reinterpret_cast<const __half2*>(
      qkv + std::size_t(q_rows[q_begin + (out_row < q_len ? out_row : 0)]) * k_dec_qkv_dim +
      std::size_t(head) * (3 * dim))[lane]);
  const float2 kpair = __half22float2(reinterpret_cast<const __half2*>(
      qkv + std::size_t(k_rows[k_begin + (out_row < k_len ? out_row : 0)]) * k_dec_qkv_dim +
      std::size_t(head) * (3 * dim) + dim)[lane]);
  qss = qpair.x * qpair.x + qpair.y * qpair.y;
  kss = kpair.x * kpair.x + kpair.y * kpair.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    qss += __shfl_xor_sync(0xffffffffu, qss, off);
    kss += __shfl_xor_sync(0xffffffffu, kss, off);
  }
  const float qinv = rsqrtf(qss * (1.f / float(dim)) + k_dec_eps);
  const float kinv = rsqrtf(kss * (1.f / float(dim)) + k_dec_eps);
  if (lane == 0) {
#pragma unroll
    for (int d = 0; d < dim; ++d) { sq[d] *= qinv; sk[d] *= kinv; }
  }
  __syncwarp();

  if (out_row < k_len) {
    const int row = k_rows[k_begin + out_row];
    const std::size_t src = std::size_t(row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim);
    const float2 vraw = __half22float2(reinterpret_cast<const __half2*>(qkv + src + 2 * dim)[lane]);
    reinterpret_cast<__half2*>(v_out)[dst2] = __floats2half2_rn(vraw.x, vraw.y);
    float out[2] = {sk[2 * lane], sk[2 * lane + 1]};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = 2 * lane + j;
      if (d < 2 * pairs) {
        const bool first = d < pairs;
        const int partner = first ? d + pairs : d - pairs;
        const int ri = first ? d : d - pairs;
        const float2 cs = rope[std::size_t(row) * pairs + ri];
        out[j] = first ? fmaf(sk[d], cs.x, -(sk[partner] * cs.y))
                       : fmaf(sk[partner], cs.y, sk[d] * cs.x);
      }
    }
    reinterpret_cast<__half2*>(k_out)[dst2] = __floats2half2_rn(out[0], out[1]);
  }

  if (out_row < q_len) {
    const int row = q_rows[q_begin + out_row];
    float out[2] = {sq[2 * lane], sq[2 * lane + 1]};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = 2 * lane + j;
      if (d < 2 * pairs) {
        const bool first = d < pairs;
        const int partner = first ? d + pairs : d - pairs;
        const int ri = first ? d : d - pairs;
        const float2 cs = rope[std::size_t(row) * pairs + ri];
        out[j] = first ? fmaf(sq[d], cs.x, -(sq[partner] * cs.y))
                       : fmaf(sq[partner], cs.y, sq[d] * cs.x);
      }
    }
    reinterpret_cast<__half2*>(q_out)[dst2] = __floats2half2_rn(out[0], out[1]);
  }
}

__global__ void sol_scatter_window_f16_kernel(const __half* __restrict__ attn_out,
                                              const int* __restrict__ q_rows,
                                              __half* __restrict__ out) {
  const int out_row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int row = q_rows[out_row];
  const std::size_t src2 = (std::size_t(out_row) * k_dec_heads + head) * 32 + lane;
  const std::size_t dst = std::size_t(row) * k_dec_dim + std::size_t(head) * 64 + 2 * lane;
  reinterpret_cast<__half2*>(out + dst)[0] = reinterpret_cast<const __half2*>(attn_out)[src2];
}

__global__ void sol_gather_global_f16_kernel(const __half* __restrict__ qkv,
                                             const float2* __restrict__ rope,
                                             const int* __restrict__ glob,
                                             int block_index, int block_rows_begin, int block_rows,
                                             __half* __restrict__ q,
                                             __half* __restrict__ k,
                                             __half* __restrict__ v) {
  const int idx = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  constexpr int dim = 64, pairs = 24;
  __shared__ float sq[64], sk[64];

  auto load_vec = [&](int row, int which, float* dst) {
    const std::size_t src = std::size_t(row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim) + which * dim;
    const float2 x = __half22float2(reinterpret_cast<const __half2*>(qkv + src)[lane]);
    dst[2 * lane] = x.x;
    dst[2 * lane + 1] = x.y;
  };
  auto qk_norm_rope = [&](float* vals, int row, __half* dst) {
    float ss = vals[2 * lane] * vals[2 * lane] + vals[2 * lane + 1] * vals[2 * lane + 1];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss * (1.f / float(dim)) + k_dec_eps);
    if (lane == 0) {
#pragma unroll
      for (int d = 0; d < dim; ++d) vals[d] *= inv;
    }
    __syncwarp();
    float out[2] = {vals[2 * lane], vals[2 * lane + 1]};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int d = 2 * lane + j;
      if (d < 2 * pairs) {
        const bool first = d < pairs;
        const int partner = first ? d + pairs : d - pairs;
        const int ri = first ? d : d - pairs;
        const float2 cs = rope[std::size_t(row) * pairs + ri];
        out[j] = first ? fmaf(vals[d], cs.x, -(vals[partner] * cs.y))
                       : fmaf(vals[partner], cs.y, vals[d] * cs.x);
      }
    }
    const std::size_t dst2 = (std::size_t(idx) * k_dec_heads + head) * 32 + lane;
    reinterpret_cast<__half2*>(dst)[dst2] = __floats2half2_rn(out[0], out[1]);
  };

  if (idx < kGlobals) {
    const int row = glob[block_index * kGlobals + idx];
    load_vec(row, 0, sq);
    __syncwarp();
    qk_norm_rope(sq, row, q);
  }
  if (idx < block_rows) {
    const int row = block_rows_begin + idx;
    load_vec(row, 1, sk);
    const std::size_t src = std::size_t(row) * k_dec_qkv_dim + std::size_t(head) * (3 * dim);
    const float2 vf = __half22float2(reinterpret_cast<const __half2*>(qkv + src + 2 * dim)[lane]);
    __syncwarp();
    qk_norm_rope(sk, row, k);
    const std::size_t dst2 = (std::size_t(idx) * k_dec_heads + head) * 32 + lane;
    reinterpret_cast<__half2*>(v)[dst2] = __floats2half2_rn(vf.x, vf.y);
  }
}

__global__ void sol_scatter_global_f16_kernel(const __half* __restrict__ attn_out,
                                              const int* __restrict__ glob,
                                              int block_index,
                                              __half* __restrict__ out) {
  const int qrow = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  if (qrow >= kGlobals) return;
  const int row = glob[block_index * kGlobals + qrow];
  const std::size_t src2 = (std::size_t(qrow) * k_dec_heads + head) * 32 + lane;
  const std::size_t dst = std::size_t(row) * k_dec_dim + std::size_t(head) * 64 + 2 * lane;
  reinterpret_cast<__half2*>(out + dst)[0] = reinterpret_cast<const __half2*>(attn_out)[src2];
}

void launch_sol_embed_norm0_f16(const float* z, int tokens,
                                const int* tok_src, const int* global_slot, int rows,
                                const StaticWeights& sw, bool apply_post_quant,
                                __half* x_out, __half* act_out, cudaStream_t stream) {
  if (rows <= 0) return;
  sol_embed_norm0_f16_kernel<<<rows, 256, 0, stream>>>(z, tokens, tok_src, global_slot, sw, apply_post_quant,
                                                      x_out, act_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_gather_window_f16(const __half* qkv, const float2* rope,
                                  const int* q_offsets, const int* q_rows, int q_len,
                                  const int* k_offsets, const int* k_rows, int k_len,
                                  int window_index, __half* q, __half* k, __half* v, cudaStream_t stream) {
  const int rows = q_len > k_len ? q_len : k_len;
  if (rows <= 0) return;
  dim3 grid(rows, k_dec_heads);
  sol_gather_window_f16_kernel<<<grid, 32, 0, stream>>>(
      qkv, rope, q_offsets, q_rows, k_offsets, k_rows, window_index, q, k, v);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_scatter_window_f16(const __half* attn_out, const int* q_rows, int q_len,
                                   __half* out, cudaStream_t stream) {
  if (q_len <= 0) return;
  dim3 grid(q_len, k_dec_heads);
  sol_scatter_window_f16_kernel<<<grid, 32, 0, stream>>>(attn_out, q_rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_gather_global_f16(const __half* qkv, const float2* rope,
                                  const int* glob, int block_index, int block_rows_begin, int block_rows,
                                  __half* q, __half* k, __half* v, cudaStream_t stream) {
  if (block_rows <= 0) return;
  dim3 grid(block_rows > kGlobals ? block_rows : kGlobals, k_dec_heads);
  sol_gather_global_f16_kernel<<<grid, 32, 0, stream>>>(qkv, rope, glob, block_index, block_rows_begin, block_rows,
                                                        q, k, v);
  CUDA_CHECK(cudaGetLastError());
}

void launch_sol_scatter_global_f16(const __half* attn_out, const int* glob, int block_index,
                                   __half* out, cudaStream_t stream) {
  dim3 grid(kGlobals, k_dec_heads);
  sol_scatter_global_f16_kernel<<<grid, 32, 0, stream>>>(attn_out, glob, block_index, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::vae
