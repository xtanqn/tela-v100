#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::norm {

struct Range {
  int begin, end, mod;
};

void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream);
void project_adaln_f32(const float* curve, int n, const float* w, const float* bias, int outputs, float* out,
                       cudaStream_t stream);

void modulate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
              const float* scale, int stride, const Range* ranges, int count, int width, __nv_bfloat16* out,
              cudaStream_t stream);

void modulate_rows(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                   const float* scale, int stride, const std::int32_t* row_mod, int rows, int width,
                   __nv_bfloat16* out, cudaStream_t stream);

void gate(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count,
          int width, cudaStream_t stream);

// Scaled-domain variants: y holds values divided by y_scale (fp16-scaled GEMM
// chain); they are multiplied back by y_scale inside the kernel before the
// gate product and residual add.
void gate_scaled(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges,
                 int count, int width, float y_scale, cudaStream_t stream);

void gate_rows(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride,
               const std::int32_t* row_mod, int rows, int width, cudaStream_t stream);

void gate_rows_scaled(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride,
                      const std::int32_t* row_mod, int rows, int width, float y_scale, cudaStream_t stream);

void rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, int rows, int cols, float eps, __nv_bfloat16* out,
              cudaStream_t stream);
void rms_norm(const __half* x, const __half* weight, int rows, int cols, float eps, __half* out, cudaStream_t stream);
void rms_norm(const __nv_bfloat16* x, const float* weight, int rows, int cols, float eps, __nv_bfloat16* out,
              cudaStream_t stream);
void rms_norm(const __half* x, const float* weight, int rows, int cols, float eps, __half* out, cudaStream_t stream);

void layer_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols,
                float eps, __nv_bfloat16* out, cudaStream_t stream);
void layer_norm(const __nv_bfloat16* x, const __half* weight, const __half* bias, int rows, int cols, float eps,
                __nv_bfloat16* out, cudaStream_t stream);
void layer_norm(const __nv_bfloat16* x, const float* weight, const float* bias, int rows, int cols, float eps,
                __nv_bfloat16* out, cudaStream_t stream);
void layer_norm(const __half* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols, float eps,
                __half* out, cudaStream_t stream);
void layer_norm(const __half* x, const __half* weight, const __half* bias, int rows, int cols, float eps, __half* out,
                cudaStream_t stream);
void layer_norm(const __half* x, const float* weight, const float* bias, int rows, int cols, float eps, __half* out,
                cudaStream_t stream);
void layer_norm(const float* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols, float eps,
                float* out, cudaStream_t stream);
void layer_norm(const float* x, const __half* weight, const __half* bias, int rows, int cols, float eps, float* out,
                cudaStream_t stream);
void layer_norm(const float* x, const float* weight, const float* bias, int rows, int cols, float eps, float* out,
                cudaStream_t stream);

void add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);
// Scaled-domain add: src holds values divided by src_scale (fp16 chain).
void add_inplace_scaled(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, float src_scale,
                        cudaStream_t stream);

void rms_ada_broadcast(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                       const float* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream);

void layer_ada_broadcast(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift,
                         const float* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream);

void ada_norm_slice(__nv_bfloat16* h, const __nv_bfloat16* res_y, const float* res_gate, const __nv_bfloat16* weight,
                    float eps, const float* shift, const float* scale, int stride, const Range* ranges, int count,
                    int row_begin, int row_count, int cols, bool center_mean, __nv_bfloat16* out, cudaStream_t stream,
                    const std::int32_t* row_mod = nullptr, float res_y_scale = 1.f);

// AdaNorm reading a float32 residual stream and writing bf16 activations
// (FP16Safe-style fp32 residual + fp32 norm compute).
void ada_norm_f32res(__nv_bfloat16* out, const float* x, const __nv_bfloat16* weight, float eps,
                     const float* shift, const float* scale, int stride, const Range* ranges, int count,
                     const std::int32_t* row_mod, int row_begin, int row_count, int cols, bool center_mean,
                     cudaStream_t stream);

// Same, but fp16 output with an optional output scale (FP16Safe attention
// prescale /16 is folded into the norm output).
void ada_norm_f32res_f16(__half* out, const float* x, const __nv_bfloat16* weight, float eps,
                         const float* shift, const float* scale, int stride, const Range* ranges, int count,
                         const std::int32_t* row_mod, int row_begin, int row_count, int cols, bool center_mean,
                         float out_scale, cudaStream_t stream);

// y = bf16 GEMM output (scaled domain); adds gate * (f32(y) * y_scale) into a
// float32 residual stream.
void gate_add_f32(float* h, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count,
                  const std::int32_t* row_mod, int row_begin, int rows, int cols, float y_scale,
                  cudaStream_t stream);

// Same with an fp16 GEMM output.
void gate_add_f32_f16(float* h, const __half* y, const float* gate, int stride, const Range* ranges, int count,
                      const std::int32_t* row_mod, int row_begin, int rows, int cols, float y_scale,
                      cudaStream_t stream);

// fp16 gated-silu: out may alias gate_up (writes the gate half in place);
// out_row_stride lets the in-place result keep the [rows, 2*cols] stride.
void swiglu_f16(const __half* gate_up, __half* out, int rows, int cols, int out_row_stride, float up_scale,
                cudaStream_t stream);

void gate_broadcast(__nv_bfloat16* h, const __nv_bfloat16* y, const float* scale, int rows, int cols,
                    cudaStream_t stream, int stride = 0, const Range* ranges = nullptr, int count = 0,
                    int row_begin = 0, const std::int32_t* row_mod = nullptr);

void gate_broadcast_scaled(__nv_bfloat16* h, const __nv_bfloat16* y, const float* scale, int rows, int cols,
                           cudaStream_t stream, int stride, const Range* ranges, int count, int row_begin,
                           const std::int32_t* row_mod, float y_scale);

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream);

void gelu_tanh(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void gelu_tanh(float* x, std::size_t count, cudaStream_t stream);
void gelu_exact(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void gelu_exact(float* x, std::size_t count, cudaStream_t stream);
void silu(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void silu(float* x, std::size_t count, cudaStream_t stream);

void add_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t count, cudaStream_t stream);
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* x, float* out, std::size_t count, cudaStream_t stream);
void f16_to_f32(const __half* src, float* dst, std::size_t count, cudaStream_t stream);
void f16_to_bf16_inplace(void* data, std::size_t count, cudaStream_t stream);
void bf16_to_f16_inplace(void* data, std::size_t count, cudaStream_t stream);
void add_bias(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);
void geglu_tanh(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                cudaStream_t stream);
void swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream);

std::size_t group_norm_stats_workspace_bytes(int frames, int hw, int groups) noexcept;
std::size_t group_norm_workspace_bytes(int frames, int hw, int groups) noexcept;
void group_norm_stats_bf16(const __nv_bfloat16* x, float2* stats_out, void* workspace, int frames, int hw,
                           int channels, int groups, float eps, cudaStream_t stream);
void group_norm_apply_bf16(const __nv_bfloat16* x, const float2* stats, const float* weight, const float* bias,
                           __nv_bfloat16* out, int frames, int hw, int channels, int groups, bool silu,
                           cudaStream_t stream);
void group_norm_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out,
                     void* workspace, int frames, int hw, int channels, int groups, float eps, bool silu,
                     cudaStream_t stream);

}
