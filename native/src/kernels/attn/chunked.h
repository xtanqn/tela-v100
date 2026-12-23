#pragma once

#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::attn::chunked {

constexpr std::size_t stats_floats_per_slot(int heads) { return std::size_t(heads) * head_dim * 2; }
constexpr float k_v_headroom = 1.08f;

struct QkvChunkView {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  std::size_t row_stride = 0;

  static QkvChunkView interleaved(const __nv_bfloat16* qkv, int heads) noexcept {
    const std::size_t width = std::size_t(heads) * head_dim;
    return {qkv, qkv + width, qkv + 2 * width, 3 * width};
  }
  static QkvChunkView planar(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             int heads) noexcept {
    return {q, k, v, std::size_t(heads) * head_dim};
  }
};

std::size_t dense_workspace_bytes(Path path, int rows, int heads, bool unaliased = false);

std::size_t spark_workspace_bytes(int rows, int sparse_rows, int heads, bool unaliased = false);

void extract_reuse_kv_chunk(const QkvChunkView& qkv, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                            float eps, int chunk_r0, int chunk_len, int active_rows, int rows, int heads,
                            __nv_bfloat16* reuse_kv, cudaStream_t stream, int total_heads = 0, int head_offset = 0);

struct DenseCtx {
  Path path = Path::mma_fp8;
  int rows = 0, queries = 0, heads = 0, total_heads = 0, head_offset = 0, tiles = 0;
  bool reuse_kv_stats = false;
  DenseOperands ops{};
  const std::int32_t* dense_order = nullptr;
  const std::int32_t* dense_inv = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0.f;
  __nv_bfloat16* v_bf16_tmp = nullptr;
  float* lagged_k_mean = nullptr;
  float* lagged_v_peak = nullptr;
  float* v_peak_next = nullptr;
  // sm70 native FP16 chunked Sol-Attn path (requires TELA_SOLATTN and cc == 70).
  bool sm70_f16 = false;
  __half* q_f16 = nullptr;
  __half* k_f16 = nullptr;
  __half* v_f16 = nullptr;
  __half* o_f16 = nullptr;
  int o_f16_heads = 0;
};

DenseCtx dense_begin(Path path, int rows, int queries, int heads, bool has_lagged, void* workspace,
                     const std::int32_t* dense_order, const std::int32_t* dense_inv, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, __nv_bfloat16* attn_buf,
                     float* lagged_k_mean, float* lagged_v_peak, float* v_peak_next, cudaStream_t stream,
                     bool unaliased = false, int total_heads = 0, int head_offset = 0);

void dense_consume_chunk(const DenseCtx& ctx, const QkvChunkView& qkv, int chunk_r0, int chunk_len,
                         cudaStream_t stream);

void dense_consume_reuse_tail(const DenseCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream);

void dense_finish_and_run(const DenseCtx& ctx, Shape shape, __nv_bfloat16* out, cudaStream_t stream,
                          int out_heads = 0);

enum class SparkMode : std::uint8_t {
  odd_direct,
  even_lagged,
  cold_reblock,
  cold_cached_perm,
};

struct SparkCtx {
  Path path = Path::mma_fp8;
  bool is_fp8_v = false;
  SparkMode mode = SparkMode::cold_reblock;
  int total_heads = 0;
  int head_offset = 0;
  spark::Dims dims{};
  spark::Buffers b{};
  void* workspace = nullptr;
  const std::int32_t* order = nullptr;
  const std::int32_t* q_samples = nullptr;
  const std::int32_t* sample_slot = nullptr;
  int sample_count = 0;
  std::int32_t* query_perm = nullptr;
  std::int32_t* key_perm = nullptr;
  std::int32_t* inv_q = nullptr;
  std::int32_t* inv_k = nullptr;

  std::int8_t* q_eng = nullptr;
  float* q_scale_eng = nullptr;
  float* k_scale_eng = nullptr;
  __nv_bfloat16* q_samples_bf16 = nullptr;
  std::int8_t* k_eng = nullptr;
  std::int8_t* v_eng = nullptr;
  __nv_bfloat16* v_bf16 = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0.f;
  float* lagged_k_mean = nullptr;
  float* lagged_v_peak = nullptr;
  float* v_peak_next = nullptr;
};

SparkCtx spark_begin(Path path, int rows, int queries, int heads, int video_tokens, float topk, bool odd_cached,
                     bool has_lagged, void* workspace, __nv_bfloat16* attn_buf, const std::int32_t* order,
                     const std::int32_t* q_samples, const std::int32_t* sample_slot, int sample_count,
                     std::int32_t* query_perm, std::int32_t* key_perm, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, float* lagged_k_mean,
                     float* lagged_v_peak, float* v_peak_next, cudaStream_t stream,
                     bool unaliased = false, int total_heads = 0, int head_offset = 0);

void spark_consume_chunk(const SparkCtx& ctx, const QkvChunkView& qkv, int chunk_r0, int chunk_len,
                         cudaStream_t stream);

void spark_consume_reuse_tail(const SparkCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream);

void spark_even_reblock(const SparkCtx& ctx, cudaStream_t stream);

void spark_finish_and_run(const SparkCtx& ctx, __nv_bfloat16* out, cudaStream_t stream, int out_heads = 0);

}
