#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::kernels {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define TELA_MMA_FN __noinline__
#else
#define TELA_MMA_FN __forceinline__
#endif


__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t pack_f16x2_scaled(float2 f, float s) {
  const __half2 h = __floats2half2_rn(f.x * s, f.y * s);
  return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ TELA_MMA_FN void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
  // sm70: emulate m16n8k16 with two native m8n8k4 MMAs (4 lane-groups each) + warp shuffles.
  // m8n8k4 fragment layout (empirically verified, see scratch/m8n8_probe2.cu + sm70_prim_test.cu):
  //   group G = (lane>>2)&3; local idx = ((lane>>4)<<2) | (lane&3)  (0..7)
  //   A[local idx r] = halves A[r][k0..k3] in (a0.lo,a0.hi,a1.lo,a1.hi)
  //   B[local idx c] = halves B[k0..k3][c] in (b0.lo,b0.hi,b1.lo,b1.hi)
  //   D(r,c) sits at lane h_out*16 + G*4 + s_out, d-index i:
  //     h_out = r>>2; s_out = (((c>>1)&1)<<1) | (r&1);
  //     i = (((c>>2)&1)<<2) | (((r>>1)&1)<<1) | (c&1)
  // Each m8n8k4 call spreads 4 independent 8x8x4 tiles across the 4 lane-groups:
  //   G bit0 selects k-half (k0..7 vs k8..15), G bit1 selects row-half (rows 0..7 vs 8..15).
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t gl = (lane >> 2) & 3u;
  const uint32_t gb0 = gl & 1u, gb1 = (gl >> 1) & 1u;
  const uint32_t idx = ((lane >> 4) << 2) | (lane & 3u);
  const uint32_t areg = (gb0 << 1) | gb1;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t s0 = idx * 4u + static_cast<uint32_t>(2 * c);
    const uint32_t s1 = s0 + 1u;
    const uint32_t a00 = __shfl_sync(0xffffffffu, a[0], s0);
    const uint32_t a10 = __shfl_sync(0xffffffffu, a[1], s0);
    const uint32_t a20 = __shfl_sync(0xffffffffu, a[2], s0);
    const uint32_t a30 = __shfl_sync(0xffffffffu, a[3], s0);
    const uint32_t a01 = __shfl_sync(0xffffffffu, a[0], s1);
    const uint32_t a11 = __shfl_sync(0xffffffffu, a[1], s1);
    const uint32_t a21 = __shfl_sync(0xffffffffu, a[2], s1);
    const uint32_t a31 = __shfl_sync(0xffffffffu, a[3], s1);
    const uint32_t a_lo = (areg == 0u) ? a00 : (areg == 1u) ? a10 : (areg == 2u) ? a20 : a30;
    const uint32_t a_hi = (areg == 0u) ? a01 : (areg == 1u) ? a11 : (areg == 2u) ? a21 : a31;
    const uint32_t b00 = __shfl_sync(0xffffffffu, b0, s0);
    const uint32_t b10 = __shfl_sync(0xffffffffu, b1, s0);
    const uint32_t b01 = __shfl_sync(0xffffffffu, b0, s1);
    const uint32_t b11 = __shfl_sync(0xffffffffu, b1, s1);
    const uint32_t b_lo = gb0 ? b10 : b00;
    const uint32_t b_hi = gb0 ? b11 : b01;
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a_lo), "r"(a_hi), "r"(b_lo), "r"(b_hi));
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
  const uint32_t r = lane >> 2, t = lane & 3u;
  const uint32_t p_tl = ((r >= 4u) ? 16u : 0u) + (((t & 1u) << 1) | (r & 1u));
  const uint32_t p_th = p_tl + 8u;
  const uint32_t m = (((t >> 1) & 1u) << 1) | ((r >> 1) & 1u);
  float tl0[4], tl1[4], th0[4], th1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    tl0[j] = __shfl_sync(0xffffffffu, acc[2 * j], p_tl);
    tl1[j] = __shfl_sync(0xffffffffu, acc[2 * j + 1], p_tl);
    th0[j] = __shfl_sync(0xffffffffu, acc[2 * j], p_th);
    th1[j] = __shfl_sync(0xffffffffu, acc[2 * j + 1], p_th);
  }
  const float v0 = (m == 0u) ? tl0[0] : (m == 1u) ? tl0[1] : (m == 2u) ? tl0[2] : tl0[3];
  const float v1 = (m == 0u) ? tl1[0] : (m == 1u) ? tl1[1] : (m == 2u) ? tl1[2] : tl1[3];
  const float v2 = (m == 0u) ? th0[0] : (m == 1u) ? th0[1] : (m == 2u) ? th0[2] : th0[3];
  const float v3 = (m == 0u) ? th1[0] : (m == 1u) ? th1[1] : (m == 2u) ? th1[2] : th1[3];
  d[0] += v0; d[1] += v1; d[2] += v2; d[3] += v3;
#endif
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ TELA_MMA_FN void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  // Turing lacks BF16 MMA; warp-scale operands above 16384 so BF16->FP16 avoids Inf/NaN overflow (>65504).
  const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[0]));
  const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[1]));
  const float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[2]));
  const float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[3]));
  const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0));
  const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1));
  float amax_a = fmaxf(fmaxf(fmaxf(fabsf(fa0.x), fabsf(fa0.y)), fmaxf(fabsf(fa1.x), fabsf(fa1.y))),
                       fmaxf(fmaxf(fabsf(fa2.x), fabsf(fa2.y)), fmaxf(fabsf(fa3.x), fabsf(fa3.y))));
  float amax_b = fmaxf(fmaxf(fabsf(fb0.x), fabsf(fb0.y)), fmaxf(fabsf(fb1.x), fabsf(fb1.y)));
  if (__any_sync(0xffffffffu, amax_a > 16384.f || amax_b > 16384.f)) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, mask));
      amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, mask));
    }
    const bool sca = amax_a > 16384.f;
    const bool scb = amax_b > 16384.f;
    const float sa = sca ? (16384.f / amax_a) : 1.f;
    const float sb = scb ? (16384.f / amax_b) : 1.f;
    const float inv_a = sca ? (amax_a * (1.f / 16384.f)) : 1.f;
    const float inv_b = scb ? (amax_b * (1.f / 16384.f)) : 1.f;
    const uint32_t ha[4] = {pack_f16x2_scaled(fa0, sa), pack_f16x2_scaled(fa1, sa),
                            pack_f16x2_scaled(fa2, sa), pack_f16x2_scaled(fa3, sa)};
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k16_f16(t, ha, pack_f16x2_scaled(fb0, sb), pack_f16x2_scaled(fb1, sb));
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = fmaf(t[i] * inv_a, inv_b, d[i]);
    return;
  }
  const uint32_t ha[4] = {pack_f16x2_scaled(fa0, 1.f), pack_f16x2_scaled(fa1, 1.f),
                          pack_f16x2_scaled(fa2, 1.f), pack_f16x2_scaled(fa3, 1.f)};
  mma_m16n8k16_f16(d, ha, pack_f16x2_scaled(fb0, 1.f), pack_f16x2_scaled(fb1, 1.f));
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
template <bool ASigned>
__device__ TELA_MMA_FN void mma_m16n8k32_s8_emul(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                                       uint32_t b1) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, p = lane & 3u;
  int arow0[32], arow8[32], bcol[2][32];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t src = g * 4 + q;
    const uint32_t v0 = __shfl_sync(0xffffffffu, a[0], src);
    const uint32_t v1 = __shfl_sync(0xffffffffu, a[1], src);
    const uint32_t v2 = __shfl_sync(0xffffffffu, a[2], src);
    const uint32_t v3 = __shfl_sync(0xffffffffu, a[3], src);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t b0v = (v0 >> (8 * i)) & 0xffu, b1v = (v1 >> (8 * i)) & 0xffu;
      const uint32_t b2v = (v2 >> (8 * i)) & 0xffu, b3v = (v3 >> (8 * i)) & 0xffu;
      if constexpr (ASigned) {
        arow0[4 * q + i] = int8_t(uint8_t(b0v)); arow0[16 + 4 * q + i] = int8_t(uint8_t(b2v));
        arow8[4 * q + i] = int8_t(uint8_t(b1v)); arow8[16 + 4 * q + i] = int8_t(uint8_t(b3v));
      } else {
        arow0[4 * q + i] = int(b0v); arow0[16 + 4 * q + i] = int(b2v);
        arow8[4 * q + i] = int(b1v); arow8[16 + 4 * q + i] = int(b3v);
      }
    }
  }
#pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
    const uint32_t col = p * 2 + cc;
    for (int q = 0; q < 4; ++q) {
      const uint32_t src = col * 4 + q;
      const uint32_t u0 = __shfl_sync(0xffffffffu, b0, src);
      const uint32_t u1 = __shfl_sync(0xffffffffu, b1, src);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        bcol[cc][4 * q + i] = int8_t(uint8_t((u0 >> (8 * i)) & 0xffu));
        bcol[cc][16 + 4 * q + i] = int8_t(uint8_t((u1 >> (8 * i)) & 0xffu));
      }
    }
  }
#pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
    int s0 = d[cc], s8 = d[2 + cc];
    for (int k = 0; k < 32; ++k) { s0 += arow0[k] * bcol[cc][k]; s8 += arow8[k] * bcol[cc][k]; }
    d[cc] = s0; d[2 + cc] = s8;
  }
}
#endif

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); volatile stops sm_120 fragment hoisting spills.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  mma_m16n8k32_s8_emul<true>(d, a, b0, b1);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_sat(int32_t (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  mma_m16n8k32_s8_emul<true>(d, a, b0, b1);
#endif
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ uint32_t ldmatrix_smem_u16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr)
               : "memory");
#else
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = lane >> 2, colpair = lane & 3u;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t ra = __shfl_sync(0xffffffffu, addr, j * 8 + int(row));
    r[j] = ldmatrix_smem_u16(ra + colpair * 4) | (ldmatrix_smem_u16(ra + colpair * 4 + 2) << 16);
  }
#endif
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = lane >> 2, colpair = lane & 3u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t ra = __shfl_sync(0xffffffffu, addr, j * 8 + int(row));
    r[j] = ldmatrix_smem_u16(ra + colpair * 4) | (ldmatrix_smem_u16(ra + colpair * 4 + 2) << 16);
  }
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t col = lane >> 2, pair = lane & 3u;
  const uint32_t r0 = pair * 2, r1 = r0 + 1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t a0 = __shfl_sync(0xffffffffu, addr, j * 8 + int(r0));
    const uint32_t a1 = __shfl_sync(0xffffffffu, addr, j * 8 + int(r1));
    const uint32_t lo = ldmatrix_smem_u16(a0 + col * 2);
    const uint32_t hi = ldmatrix_smem_u16(a1 + col * 2);
    r[j] = lo | (hi << 16);
  }
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t load_u32_partial(const void* gmem_src, int off, int src_bytes) {
  const auto* s = static_cast<const uint8_t*>(gmem_src);
  uint32_t w = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (off + i < src_bytes) w |= static_cast<uint32_t>(s[off + i]) << (i * 8);
  }
  return w;
}
#endif

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (src_bytes >= 16) {
    v = *static_cast<const uint4*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint4(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes),
                   load_u32_partial(gmem_src, 8, src_bytes), load_u32_partial(gmem_src, 12, src_bytes));
  }
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
  cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes = 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint32_t v = 0u;
  if (src_bytes >= 4) v = *static_cast<const uint32_t*>(gmem_src);
  else if (src_bytes > 0) v = load_u32_partial(gmem_src, 0, src_bytes);
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_dst), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(uint32_t smem_dst, const void* gmem_src, int src_bytes = 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint2 v = make_uint2(0u, 0u);
  if (src_bytes >= 8) {
    v = *static_cast<const uint2*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint2(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes));
  }
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(smem_dst), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
               :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
               : "memory");
#else
  *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
#endif
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
  return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace tela::kernels
