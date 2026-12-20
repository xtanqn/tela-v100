// CUDA port of routing.py (Sol-Attn sparse routing).
//
// Pipeline, matching build_sparse_csr():
//   1. pooled block means        qc [NQB,H,D] / kc [NB,H,D], fp32
//   2. diag threshold            th [NQB,H] in log2 domain
//   3. scores + selection        sel [NQB,H,NB] bool
//   4. CSR scatter               block_count / block_offset, head-major row order
//
// Row order is (head, query_block): the kernel indexes
// (bidb * h + bidh) * NUM_ROWS + m_block, so head is the outer dimension.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace solattn {

struct RouteParams {
  const __half* q = nullptr;  // [S, H, D] fp16
  const __half* k = nullptr;  // [S, H, D] fp16
  int S = 0, H = 0, D = 0;
  float tau = 1.0f;
  float scale = 0.f;  // softmax scale; <=0 means D^-0.5
  int neighbor = 1;
  int sink_block_begin = 0, sink_block_end = 0;
  int sink_tokens = 0;
  int topk_k = 0;  // per-row floor on selected blocks; 0 disables
  bool dense = false;  // select every block (dense attention fast path)
};

struct RouteOutputs {
  int* block_count = nullptr;   // [H*NQB]
  int* block_offset = nullptr;  // [H*NQB, NNZ_S]
  int* column_count = nullptr;  // [H*NQB]
  int* column_index = nullptr;  // [H*NQB, NNZ_V]
  int num_rows = 0;             // NQB
  int nnz_s = 0;
  int nnz_v = 1;
};

// Number of query/key blocks for a given sequence length.
inline int route_num_blocks(int S, int block = 64) { return (S + block - 1) / block; }

// Bytes of scratch the router needs: pooled means + threshold + scores.
// Caller allocates once and reuses across layers.
std::size_t route_scratch_bytes(int S, int H, int D, int block = 64);

// Runs the full route. scratch must hold route_scratch_bytes(S,H,D) bytes.
// Returns the selection density in [0,1] when density_out is non-null.
void route_build(const RouteParams& p, const RouteOutputs& out, void* scratch, std::size_t scratch_bytes,
                 cudaStream_t stream, float* density_out = nullptr);

}  // namespace solattn
