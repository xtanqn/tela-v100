#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace tela::flashattn_sm70 {

// BTHD fp16 forward attention for V100 (sm_70). q/k/v/out are contiguous
// [batch, seq, heads, 64] fp16. This backend is non-causal and dropout-free.
void attend_fp16_bthd(const __half* q, const __half* k, const __half* v, __half* out,
                      float* softmax_lse_scratch, int batch, int q_seq, int kv_seq, int heads,
                      float softmax_scale, cudaStream_t stream);

}  // namespace tela::flashattn_sm70
