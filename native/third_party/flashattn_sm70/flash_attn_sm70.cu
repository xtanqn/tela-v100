// Minimal C++ wrapper around the FA2 sm_70 forward kernel.
// Only VAE's non-causal fp16 head_dim=64 BTHD path is implemented.
#include "flash_attn_sm70.h"

#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// FLASH_NAMESPACE=fa2_tela_sm70 keeps these kernels isolated from tela's
// existing sm75 `flash` namespace when both are linked into one binary.
#define FLASH_NAMESPACE fa2_tela_sm70
#include "src/flash.h"
#include "src/flash_fwd_launch_template.h"

namespace tela::flashattn_sm70 {
namespace {

void check_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void attend_fp16_bthd(const __half* q, const __half* k, const __half* v, __half* out,
                      float* softmax_lse_scratch, int batch, int q_seq, int kv_seq, int heads,
                      float softmax_scale, cudaStream_t stream) {
  if (batch <= 0 || q_seq <= 0 || kv_seq <= 0 || heads <= 0) return;
  constexpr int kHeadDim = 64;
  FLASH_NAMESPACE::Flash_fwd_params p{};
  p.q_ptr = const_cast<__half*>(q);
  p.k_ptr = const_cast<__half*>(k);
  p.v_ptr = const_cast<__half*>(v);
  p.o_ptr = out;
  p.softmax_lse_ptr = softmax_lse_scratch;
  p.q_batch_stride = static_cast<long long>(q_seq) * heads * kHeadDim;
  p.k_batch_stride = static_cast<long long>(kv_seq) * heads * kHeadDim;
  p.v_batch_stride = p.k_batch_stride;
  p.o_batch_stride = p.q_batch_stride;
  p.q_row_stride = static_cast<long long>(heads) * kHeadDim;
  p.k_row_stride = p.q_row_stride;
  p.v_row_stride = p.q_row_stride;
  p.o_row_stride = p.q_row_stride;
  p.q_head_stride = kHeadDim;
  p.k_head_stride = kHeadDim;
  p.v_head_stride = kHeadDim;
  p.o_head_stride = kHeadDim;
  p.h = heads;
  p.h_k = heads;
  p.h_h_k_ratio = 1;
  p.b = batch;
  p.seqlen_q = q_seq;
  p.seqlen_k = kv_seq;
  p.d = kHeadDim;
  // hdim=64 + seq>=1024 uses FlashFwdKernelTraits<64,128,64,8>: blockM=128.
  // Official FA2 rounds each seqlen to the kernel tile size, not to 64.
  p.seqlen_q_rounded = ((q_seq + 127) / 128) * 128;
  p.seqlen_k_rounded = ((kv_seq + 127) / 128) * 128;
  p.d_rounded = kHeadDim;
  p.scale_softmax = softmax_scale;
  p.scale_softmax_log2 = softmax_scale * 1.4426950408889634f;
  p.p_dropout = 1.f;
  p.p_dropout_in_uint8_t = 255;
  p.rp_dropout = 1.f;
  p.scale_softmax_rp_dropout = p.scale_softmax;
  p.softcap = 0.f;
  p.is_causal = false;
  p.window_size_left = -1;
  p.window_size_right = -1;
  p.is_seqlens_k_cumulative = true;
  p.num_splits = 1;
  p.is_bf16 = false;
  p.is_rotary_interleaved = false;
  p.rotary_dim = 0;
  p.total_q = batch * q_seq;
  if (q_seq >= 1024) FLASH_NAMESPACE::run_mha_fwd_hdim64<false, true>(p, stream);
  else FLASH_NAMESPACE::run_mha_fwd_hdim64<false, false>(p, stream);
  check_cuda(cudaGetLastError(), "flashattn_sm70::attend_fp16_bthd");
}

}  // namespace tela::flashattn_sm70
