// Pure-CUDA entry for the Sol-Attn sparse kernel (see solattn_sparse.h).
#include "solattn_sparse.h"

#include "src/flash.h"
#include "src/flash_sparse.h"
#include "src/namespace_config.h"

#include <cmath>
#include <stdexcept>

namespace solattn {
namespace {

using flash::Flash_fwd_params_sparse;

constexpr int kBlockM = 64;  // matches flash_api.cpp: kBlockM for head_dim=128 sparse
constexpr float kLog2e = 1.4426950408889634f;  // M_LOG2E

inline int round_multiple(int x, int m) { return (x + m - 1) / m * m; }

}  // namespace

void mha_varlen_fwd_sparse(const __half* q, const __half* k, const __half* v, __half* out, float* lse,
                           const int* cu_seqlens_q, const int* cu_seqlens_k,
                           const int* block_count, const int* block_offset,
                           const int* column_count, const int* column_index,
                           int b, int h, int total_q, int total_k,
                           int max_seqlen_q, int max_seqlen_k,
                           int num_rows, int nnz_s, int nnz_v,
                           float softmax_scale, cudaStream_t stream) {
  constexpr int kHeadDim = 128;
  if (max_seqlen_k <= 0) return;

  Flash_fwd_params_sparse params{};

  // Data pointers; strides are in elements, matching at::Tensor::stride().
  params.q_ptr = const_cast<__half*>(q);
  params.k_ptr = const_cast<__half*>(k);
  params.v_ptr = const_cast<__half*>(v);
  params.o_ptr = out;
  params.q_row_stride = h * kHeadDim;
  params.k_row_stride = h * kHeadDim;
  params.v_row_stride = h * kHeadDim;
  params.o_row_stride = h * kHeadDim;
  params.q_head_stride = kHeadDim;
  params.k_head_stride = kHeadDim;
  params.v_head_stride = kHeadDim;
  params.o_head_stride = kHeadDim;

  // varlen: batch strides unused (cu_seqlens_q != nullptr)
  params.cu_seqlens_q = const_cast<int*>(cu_seqlens_q);
  params.cu_seqlens_k = const_cast<int*>(cu_seqlens_k);
  params.seqused_k = nullptr;
  params.p_ptr = nullptr;
  params.softmax_lse_ptr = lse;

  params.is_bf16 = false;

  params.b = b;
  params.h = h;
  params.h_k = h;
  params.h_h_k_ratio = 1;
  params.seqlen_q = max_seqlen_q;
  params.seqlen_k = max_seqlen_k;
  params.seqlen_q_rounded = round_multiple(max_seqlen_q, 128);
  params.seqlen_k_rounded = round_multiple(max_seqlen_k, 128);
  params.d = kHeadDim;
  params.d_rounded = round_multiple(kHeadDim, 32);

  // softcap disabled, matching flash_api.cpp's softcap=0.0 branch
  params.softcap = 0.0f;
  params.scale_softmax = softmax_scale;
  params.scale_softmax_log2 = softmax_scale * kLog2e;

  // p_dropout = 0: keep-probability 1.0, quantized to uint8
  params.p_dropout = 1.0f;
  params.p_dropout_in_uint8_t = uint8_t(std::floor(params.p_dropout * 255.0));
  params.philox_args = at::PhiloxCudaState{};
  params.rng_state = nullptr;

  params.window_size_left = -1;
  params.window_size_right = -1;
  params.is_causal = false;
  params.is_seqlens_k_cumulative = true;
  params.unpadded_lse = true;

  params.total_q = total_q;
  params.block_count = block_count;
  params.block_offset = block_offset;
  params.column_count = column_count;
  params.column_index = column_index;
  params.NUM_ROWS = num_rows;
  params.NNZ_S = nnz_s;
  params.NNZ_V = nnz_v;

  FLASH_NAMESPACE::run_mha_fwd_sparse_<128, false>(params, stream);
}

}  // namespace solattn
