#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::linear {

std::size_t device_l2_bytes(int dev = -1);
int device_sm(int dev = -1);
int device_smem_optin_bytes(int dev = -1);

struct DenseGemm {
  const void* w = nullptr;
  const void* x = nullptr;
  void* y = nullptr;
  const void* bias = nullptr;
  // True when w already points to fp16 data (fp16 spill): the fp16 GEMM path
  // reads it directly instead of converting from bf16.
  bool w_fp16_spill = false;
  int m = 0, n = 0, k = 0;
  cudaDataType ab_type = CUDA_R_32F;
  cudaDataType cd_type = CUDA_R_32F;
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  std::int64_t ldx = 0, stride_x = 0;
  std::int64_t ldy = 0, stride_y = 0;
  int batches = 1;
  float alpha = 1.f;
  float beta = 0.f;
  std::uint32_t min_align = 0;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  std::int64_t ldw = 0;
  std::int64_t stride_w = 0;
  bool trans_w = true;
  bool trans_x = false;
};

bool try_dense_gemm(const DenseGemm& g, cudaStream_t stream);
void dense_gemm(const DenseGemm& g, cudaStream_t stream);
void sm75_bf16_dense_gemm(const DenseGemm& g, cudaStream_t stream);
// fp16 cuBLASLt path for sm_75/below: converts bf16 inputs and runs native FP16
// tensor cores. Returns false when the caller should use the bf16 pipeline.
bool try_f16_dense_gemm(const DenseGemm& g, cudaStream_t stream);
// Same, with a pre-scale on the activations and alpha un-scaling the output:
// the Sol-Attn trick that keeps every intermediate inside fp16's range.
// scale_bits must be a power of 2; activations are divided by 2^scale_bits and
// the output multiplied back through alpha.
bool try_f16_dense_gemm_scaled(const DenseGemm& g, int scale_bits, cudaStream_t stream);
// Row-tiled fp16 GEMM using caller-supplied fp16 workspace buffers (weights are
// converted once per call, activations/output per tile). Keeps peak scratch
// small for very large M (whole-clip Sol VAE decode). Returns false when the
// shape or buffers are unsuitable.
bool try_f16_dense_gemm_tiled(const DenseGemm& g, int tile_rows, void* wbuf, std::size_t wbuf_bytes,
                              void* xbuf, std::size_t xbuf_bytes, void* bbuf, std::size_t bbuf_bytes,
                              cudaStream_t stream);
// Direct fp16-in / fp16-out GEMM for the FP16Safe DiT chain. `w` is either
// already fp16 (w_fp16=true or Weight::codes_f16) or bf16 converted through the
// weight cache. No bias; ldx>0 allows a strided fp16 input (e.g. the fc2 input
// packed in the gate half of a [rows, 2*ffn] swiglu buffer).
bool f16_gemm_f16io(const void* w, bool w_fp16, const __half* x, __half* y, int m, int n, int k,
                    std::int64_t ldx, cudaStream_t stream);
void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
              int ldb, float beta, float* c, int ldc, bool use_tf32, void* ws, std::size_t ws_bytes,
              cudaStream_t stream);

}
