#pragma once

#include "models/h3/video_vae_config.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::vae {

inline constexpr int k_dec_layers = 36, k_dec_heads = 32, k_dec_head_dim = 64;
inline constexpr int k_dec_dim = k_dec_heads * k_dec_head_dim;
inline constexpr int k_dec_qkv_dim = k_dec_dim * 3;
inline constexpr int k_dec_ff_dim = k_dec_dim * 4;
inline constexpr int k_dec_ff_w1_dim = k_dec_ff_dim * 2;
inline constexpr int k_dec_proj_out_dim = k_rgb_channels * k_vae_ratio_t * k_vae_ratio * k_vae_ratio;
inline constexpr int k_dec_reg_tokens = 4, k_dec_suffix_tokens = k_dec_reg_tokens + 1;
inline constexpr int k_dec_rope_pairs = 24;
inline constexpr float k_dec_rope_theta = 100.f, k_dec_eps = 1e-5f;

struct StaticWeights {
  float *post_q_w = nullptr, *post_q_b = nullptr;
  float *x_emb_w = nullptr, *x_emb_b = nullptr, *reg_tokens = nullptr;
  float *norm_out_w = nullptr, *norm_out_b = nullptr, *proj_out_b = nullptr;
  __half* proj_out_w = nullptr;
  float *norm1 = nullptr, *norm2 = nullptr, *scale1 = nullptr, *scale2 = nullptr;
};

void launch_build_rope(int B, int T, int H, int W, float2* rope, std::int32_t* segs, cudaStream_t stream);
void launch_fa2_prepare_qkv(__nv_bfloat16* qkv, const float2* rope, int rows,
                            __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream);
void launch_fa2_prepare_qkv_f16(const __half* qkv, const float2* rope, int rows,
                                __half* q_out, __half* k_out, __half* v_out, cudaStream_t stream);
void launch_fa2_finish_out(const __half* fa2_out, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
void launch_fa2_finish_out_f16(const __half* fa2_out, __half* out, std::size_t count, cudaStream_t stream);
void launch_fa2_diff(const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
                     float* dev_out, std::size_t sample_count, cudaStream_t stream);
// Full-tensor diff, reported per tile. dev_tile_stats holds 2 floats per tile
// ([max, sum]) and is zeroed by the launcher. tile_elems is rows_per_tile * k_dec_dim.
void launch_fa2_diff_full(const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t tile_elems,
                          int tiles, float* dev_tile_stats, cudaStream_t stream);
void launch_embed_norm0_quant(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                              const StaticWeights& sw, __half* x_out, std::int8_t* q_codes, float* q_scale,
                              cudaStream_t stream);
void launch_add_scaled_norm_quant(int rows, __half* x, const __nv_bfloat16* y, const float* scale,
                                  const float* next_norm, std::int8_t* q_codes, float* q_scale, cudaStream_t stream);
void launch_add_scaled_norm_bf16(int rows, __half* x, const __nv_bfloat16* y, const float* scale,
                                 const float* next_norm, __nv_bfloat16* out_bf16, cudaStream_t stream,
                                 int row_begin = 0);
void launch_add_scaled_norm_f16(int rows, __half* x, const __half* y, const float* scale,
                                const float* next_norm, __half* out_f16, cudaStream_t stream);
void launch_embed_norm0_bf16(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                             const StaticWeights& sw, __half* x_out, __nv_bfloat16* out_bf16, cudaStream_t stream);
void launch_embed_norm0_f16(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                            const StaticWeights& sw, __half* x_out, __half* out_f16, cudaStream_t stream);
void launch_add_scaled_f16(__half* x, const __half* y, const float* scale, int rows, int dim, cudaStream_t stream);
void launch_swiglu_f16(const __half* in, int rows, int ff_dim, __half* out, cudaStream_t stream);
void launch_sol_embed_norm0(const float* z, int tokens,
                            const int* tok_src, const int* global_slot, int rows,
                            const StaticWeights& sw, bool apply_post_quant,
                            __half* x_out, __nv_bfloat16* act_out, cudaStream_t stream);
void launch_sol_embed_norm0_f16(const float* z, int tokens,
                                const int* tok_src, const int* global_slot, int rows,
                                const StaticWeights& sw, bool apply_post_quant,
                                __half* x_out, __half* act_out, cudaStream_t stream);
void launch_sol_build_rope(const float* ids, int rows, float2* rope, cudaStream_t stream);
void launch_sol_gather_window(const __nv_bfloat16* qkv, const float2* rope,
                              const int* q_offsets, const int* q_rows, int q_len,
                              const int* k_offsets, const int* k_rows, int k_len,
                              int window_index, __half* q, __half* k, __half* v, cudaStream_t stream);
void launch_sol_gather_window_f16(const __half* qkv, const float2* rope,
                                  const int* q_offsets, const int* q_rows, int q_len,
                                  const int* k_offsets, const int* k_rows, int k_len,
                                  int window_index, __half* q, __half* k, __half* v, cudaStream_t stream);
void launch_sol_scatter_window(const __half* attn_out, const int* q_rows, int q_len,
                               __nv_bfloat16* out, cudaStream_t stream);
void launch_sol_scatter_window_f16(const __half* attn_out, const int* q_rows, int q_len,
                                   __half* out, cudaStream_t stream);
void launch_sol_gather_global(const __nv_bfloat16* qkv, const float2* rope,
                              const int* glob, int block_index, int block_rows_begin, int block_rows,
                              __half* q, __half* k, __half* v, cudaStream_t stream);
void launch_sol_gather_global_f16(const __half* qkv, const float2* rope,
                                  const int* glob, int block_index, int block_rows_begin, int block_rows,
                                  __half* q, __half* k, __half* v, cudaStream_t stream);
void launch_sol_scatter_global(const __half* attn_out, const int* glob, int block_index,
                               __nv_bfloat16* out, cudaStream_t stream);
void launch_sol_scatter_global_f16(const __half* attn_out, const int* glob, int block_index,
                                   __half* out, cudaStream_t stream);
void launch_sol_gather_rows(const __half* src, const int* rows, int count, __half* dst, cudaStream_t stream);
void launch_sol_unpatchify(const float* proj, const float* bias, const int* src_frames, int F,
                           int t0_lat, int H, int W, __half* out, cudaStream_t stream);

void launch_quantize_weight_w4a4(const float* w_f32, int rows, int cols, int group, std::uint8_t* q_out,
                                 __half* s_out_gn, cudaStream_t stream);
void launch_embed_norm0_quant_int4(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                                   const StaticWeights& sw, __half* x_out, std::uint8_t* q_codes,
                                   __half* q_scale_gn, int scale_stride, cudaStream_t stream);

std::size_t dec_attn_workspace_bytes(int B, int S);

void launch_dec_attend_quant(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                             std::uint8_t* q_out, __half* s_out, int s_out_stride, cudaStream_t stream);
void launch_dec_attend_bf16(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                            __nv_bfloat16* out, cudaStream_t stream);

void launch_dec_w4a4_swiglu_quant(const std::uint8_t* q_x, const __half* s_x, int s_x_stride,
                                  const std::uint8_t* q_w, const __half* s_w, const __nv_bfloat16* bias,
                                  int M, int N_half, int K, std::uint8_t* q_out, __half* s_out, int s_out_stride,
                                  cudaStream_t stream);

void launch_dec_w4a4_res(const std::uint8_t* q_x, const __half* s_x, int s_x_stride,
                         const std::uint8_t* q_w, const __half* s_w, const __nv_bfloat16* bias,
                         const float* scale, int M, int N, int K, int group, __half* x_inout, cudaStream_t stream);

void launch_rms_norm_quant_int4(int rows, const __half* x, const float* norm_w,
                                std::uint8_t* q_codes, __half* q_scale_gn, int scale_stride, cudaStream_t stream);

void launch_denorm_pack_tiles(const float* latent, const float* mean, const float* stdv,
                              const int* tile_yx, int B, int t_src, int t0_lat, int ct,
                              int h_lat, int w_lat, int th_lat, int tw_lat, float* dev_z, cudaStream_t stream);
void launch_unpatchify_kept(const float* proj, const float* bias, const int* kept_frames, int kept_count, int n_tiles,
                            int T, int H, int W, __half* out, cudaStream_t stream);
void launch_unpatchify_tile_f32(const float* proj, const float* bias, int T, int H, int W, float* out,
                                cudaStream_t stream);
void launch_blend_strip_y(const __half* strip, __half* tile, int FC, int th, int tw, int oy, int full_w, int x0,
                          cudaStream_t stream);
void launch_blend_left_x(const __half* left_tail, __half* tile, int FC, int th, int tw, int ox, cudaStream_t stream);
void launch_copy_rect(const __half* src, int sh, int sw, int sy0, int sx0, __half* dst, int dh, int dw, int dy0,
                      int dx0, int FC, int h, int w, cudaStream_t stream);
void launch_blend_temporal(const __half* prev, __half* cur, int ext, int CHW, cudaStream_t stream);
void launch_finalize_frames(const __half* src, int F, int H, int W, std::uint8_t* out_u8, float* out_f32,
                            cudaStream_t stream);

struct TileCoord {
  int y0;
  int x0;
};

void launch_extract_tiles(const void* raw_src, bool is_model_in, int valid_t, int height, int width,
                          const TileCoord* coords, int count, int d, int th, int tw, __half* out,
                          cudaStream_t stream);

struct Tiles;

void blend_tiles_2d(const Tiles& ty, const Tiles& tx, int th, int tw, int H, int W, int fc,
                    __half* canvas, __half* left, __half*& strip, __half*& new_strip,
                    int& out_y, int& out_x, __half* tiles_px, int first_tile, int batch_tiles,
                    cudaStream_t stream);

}
