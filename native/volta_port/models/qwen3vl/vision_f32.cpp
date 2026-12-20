#include "models/qwen3vl/vision_f32.h"

#include "core/check.h"
#include "kernels/norm/f32.h"

#include <cmath>
#include <stdexcept>

namespace tela::text_encoder::vision {

void Fp32::observe(std::string_view name, int index, nn::Tensor<float> value) const {
  if (trace && trace->observe) trace->observe(name, index, value, execution.binding.stream);
  if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("text encode cancelled");
}

void Fp32::linear_into(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, nn::Tensor<float> y) const {
  nn::f32::Linear{w, linear::Format::bf16}.forward(c, x, y, execution);
}

void Fp32::attention(nn::Ctx& c, const Config& cfg, nn::Tensor<float> qkv, nn::Tensor<float> attended,
                     const float2* rope, const std::int32_t*, int span_count) {
  namespace ac = attn::compat;
  auto scope = c.scope();
  const int dim = cfg.vision_head_dim, heads = cfg.vision_heads, width = cfg.vision_hidden;
  const ac::Shape shape{qkv.rows, qkv.rows, heads, 1, heads, dim, dim};
  auto scratch = c.alloc_ws(ac::scratch_bytes(shape, execution.policy));
  auto lse = c.alloc<float>(heads, qkv.rows);
  if (c.is_measuring()) return;
  if (span_count != 1) throw std::invalid_argument("Qwen FP32: expected one full Vision segment");
  if (!plan) {
    const auto view = [&](int i) {
      return ac::View<const float>{qkv.data + i * width, qkv.cols, dim, std::int64_t(qkv.rows) * qkv.cols};
    };
    const ac::SplitRope rotation{rope, dim / 2, dim / 2, std::int64_t(qkv.rows) * (dim / 2)};
    const ac::Raw<float> raw{view(0), view(1), view(2), {{}, rotation}, {{}, rotation}};
    const ac::View<float> out{attended.data, width, dim, std::int64_t(qkv.rows) * width};
    plan.emplace(ac::plan(shape, {.input=raw, .output=out, .lse=lse.data, .admission=execution.operation,
                                  .scale=1.f/std::sqrt(float(dim)), .policy=execution.policy,
                                  .warnings=execution.diagnostic}, execution.binding.device, c.stream));
  }
  observe("qkv", -1, qkv);
  ac::attend(*plan, scratch.data, scratch.bytes, c.stream);
  observe("attended", -1, attended);
  norm::f32::accumulate(execution.fatal, execution.operation, c.stream);
  norm::f32::accumulate(execution.warnings, execution.diagnostic, c.stream);
}

void Fp32::store(nn::Tensor<float> y, float* out, cudaStream_t stream) {
  norm::f32::check_finite(y.data, y.numel(), execution.fatal, stream);
  CUDA_CHECK(cudaMemcpyAsync(out, y.data, y.bytes(), cudaMemcpyDeviceToDevice, stream));
  observe("merger", merger++, {out, y.rows, y.cols});
}

}
