// Pure-CUDA entry for the Sol-Attn sparse kernel.
// Replaces flash_api.cpp's torch wrapper: same Flash_fwd_params_sparse, but
// filled from raw device pointers instead of at::Tensor.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace solattn {

// All pointers are device pointers. Layout matches mha_varlen_fwd_sparse:
//   q, k, v : [total_q|total_k, h, 128] fp16, contiguous last dim
//   out      : [total_q, h, 128] fp16
//   lse      : [h, total_q] fp32
//   cu_seqlens_q/k : [b+1] int32
//   block_count  : [b*h, NUM_ROWS] int32
//   block_offset : [b*h, NUM_ROWS, NNZ_S] int32  (token start offsets)
//   column_count : [b*h, NUM_ROWS] int32
//   column_index : [b*h, NUM_ROWS, NNZ_V] int32
//
// NUM_ROWS must equal ceil(max_seqlen_q / 64); the kernel indexes
// (bidb * h + bidh) * NUM_ROWS + m_block, so rows are ordered head-major.
void mha_varlen_fwd_sparse(const __half* q, const __half* k, const __half* v, __half* out, float* lse,
                           const int* cu_seqlens_q, const int* cu_seqlens_k,
                           const int* block_count, const int* block_offset,
                           const int* column_count, const int* column_index,
                           int b, int h, int total_q, int total_k,
                           int max_seqlen_q, int max_seqlen_k,
                           int num_rows, int nnz_s, int nnz_v,
                           float softmax_scale, cudaStream_t stream);

}  // namespace solattn
