// Prep kernel for the Sol-Attn path.
//
// tela's dense attention fuses qk_norm (per-head RMSNorm) and RoPE into the
// attention kernel (rows.cuh: apply_norm_rope). The Sol-Attn sparse kernel
// takes plain q/k/v, so those two steps have to happen here instead, followed by
// the bf16 -> fp16 conversion the sparse kernel requires (its Element is
// cutlass::half_t and its API rejects anything else).
//
// apply_norm_rope is reused verbatim so the prep matches the dense path
// bit-for-bit; only the output dtype and layout differ.
#pragma once

#include "kernels/attn/phases.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tela::attn::sol {

// qkv   : [rows, 3, heads, head_dim] bf16, packed (q at 0, k at 1, v at 2)
// q,k,v : [rows, heads, head_dim] fp16, written as three separate buffers
// q_norm/k_norm : [head_dim] bf16, or null to skip the norm
// rope  : [rows, 96] bf16 float2 pairs, or null to skip rotation
//
// One block per (row, head); 32 lanes each own 4 of the 128 head_dim elements,
// matching the lane geometry apply_norm_rope expects.
void prep_qkv(const __nv_bfloat16* qkv, int rows, int heads,
              const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
              const __nv_bfloat16* rope, float eps,
              __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream);

// Same with packed fp16 qkv input (FP16Safe path; skips the bf16->fp16 loss).
void prep_qkv_h(const __half* qkv, int rows, int heads,
                const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                const __nv_bfloat16* rope, float eps,
                __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream);

}  // namespace tela::attn::sol
