// Prep kernel for the Sol-Attn path — see prep.h.
#include "kernels/attn/sol/prep.h"

#include "kernels/attn/rows.cuh"

#include <stdexcept>

namespace tela::attn::sol {
namespace {

// One block per (row, head). Each lane owns 4 of the 128 head_dim elements,
// which is the lane geometry apply_norm_rope assumes (lanes 0..23 carry data,
// the rest are padding partners for the shuffle).


__global__ void __launch_bounds__(32)
prep_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, int heads,
                const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
                const __nv_bfloat16* __restrict__ rope, float eps,
                __half* __restrict__ q_out, __half* __restrict__ k_out, __half* __restrict__ v_out,
                int rows, int rows_per_block) {
  (void)rows_per_block;
  const int row = blockIdx.x, h = blockIdx.y;
  const int lane = threadIdx.x;
  const std::size_t width = std::size_t(heads) * head_dim;
  if (row >= rows) return;
  const std::size_t base = std::size_t(row) * 3 * width + std::size_t(h) * head_dim;
  const std::size_t dst = (std::size_t(row) * heads + h) * head_dim + 4 * lane;

  // q and k get qk_norm + RoPE; v is passed through unchanged.
  float qx[4], kx[4], vx[4];
  // All 32 lanes carry data: lane L owns head_dim elements 4L..4L+3, so lanes
  // 24..31 cover 96..127. apply_norm_rope's RMSNorm reduces across the whole
  // warp, so every lane must hold its real values.
  unpack_bf16x4(l2::load_u32x2_cs(qkv + base + 4 * lane), qx);
  unpack_bf16x4(l2::load_u32x2_cs(qkv + base + width + 4 * lane), kx);
  unpack_bf16x4(l2::load_u32x2_cs(qkv + base + 2 * width + 4 * lane), vx);

  if (q_norm || k_norm) {
    // Lanes 0..11 / 12..23 are rotation partners; 24..31 skip the rotation but
    // still get normalized, and their values still feed the warp-wide reduction.
    if (q_norm) apply_norm_rope(qx, q_norm, rope, eps, row, lane);
    if (k_norm) apply_norm_rope(kx, k_norm, rope, eps, row, lane);
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q_out[dst + i] = __float2half_rn(qx[i]);
    k_out[dst + i] = __float2half_rn(kx[i]);
    v_out[dst + i] = __float2half_rn(vx[i]);
  }
}

__global__ void __launch_bounds__(32)
prep_qkv_h_kernel(const __half* __restrict__ qkv, int heads,
                  const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
                  const __nv_bfloat16* __restrict__ rope, float eps,
                  __half* __restrict__ q_out, __half* __restrict__ k_out, __half* __restrict__ v_out,
                  int rows) {
  const int row = blockIdx.x, h = blockIdx.y;
  const int lane = threadIdx.x;
  const std::size_t width = std::size_t(heads) * head_dim;
  if (row >= rows) return;
  const std::size_t base = std::size_t(row) * 3 * width + std::size_t(h) * head_dim;
  const std::size_t dst = (std::size_t(row) * heads + h) * head_dim + 4 * lane;
  auto load4 = [&](std::size_t off, float (&dst4)[4]) {
    const __half2* h2 = reinterpret_cast<const __half2*>(qkv + base + off + 4 * lane);
    const float2 a = __half22float2(h2[0]);
    const float2 b = __half22float2(h2[1]);
    dst4[0] = a.x, dst4[1] = a.y, dst4[2] = b.x, dst4[3] = b.y;
  };
  float qx[4], kx[4], vx[4];
  load4(0, qx);
  load4(width, kx);
  load4(2 * width, vx);
  if (q_norm || k_norm) {
    if (q_norm) apply_norm_rope(qx, q_norm, rope, eps, row, lane);
    if (k_norm) apply_norm_rope(kx, k_norm, rope, eps, row, lane);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q_out[dst + i] = __float2half_rn(qx[i]);
    k_out[dst + i] = __float2half_rn(kx[i]);
    v_out[dst + i] = __float2half_rn(vx[i]);
  }
}

}  // namespace

void prep_qkv(const __nv_bfloat16* qkv, int rows, int heads,
              const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
              const __nv_bfloat16* rope, float eps,
              __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream) {
  if (rows <= 0 || heads <= 0) return;
  if (head_dim != 128) throw std::runtime_error("sol prep: head_dim must be 128");
  if (rope && !(q_norm || k_norm)) throw std::runtime_error("sol prep: rope needs a norm to carry it");
  const dim3 grid(rows, heads);
  prep_qkv_kernel<<<grid, 32, 0, stream>>>(qkv, heads, q_norm, k_norm, rope, eps, q_out, k_out, v_out,
                                           rows, 1);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("sol prep: ") + cudaGetErrorString(err));
}

void prep_qkv_h(const __half* qkv, int rows, int heads,
                const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                const __nv_bfloat16* rope, float eps,
                __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream) {
  if (rows <= 0 || heads <= 0) return;
  if (head_dim != 128) throw std::runtime_error("sol prep: head_dim must be 128");
  if (rope && !(q_norm || k_norm)) throw std::runtime_error("sol prep: rope needs a norm to carry it");
  const dim3 grid(rows, heads);
  prep_qkv_h_kernel<<<grid, 32, 0, stream>>>(qkv, heads, q_norm, k_norm, rope, eps, q_out, k_out, v_out, rows);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("sol prep: ") + cudaGetErrorString(err));
}

}  // namespace tela::attn::sol
