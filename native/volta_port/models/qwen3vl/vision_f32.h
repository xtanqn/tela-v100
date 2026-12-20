#pragma once

#include "kernels/attn/compat.h"
#include "models/qwen3vl/f32.h"
#include "nn/f32/linear.h"

namespace tela::text_encoder::vision {

struct Fp32 {
  using Output = float;
  nn::f32::Execution execution{};
  const std::atomic<bool>* cancel = nullptr;
  const Fp32Trace* trace = nullptr;
  std::optional<attn::compat::Component> plan;
  int merger = 0;

  void reserve(nn::Ctx&, const Config&) const noexcept {}
  void observe(std::string_view name, int index, nn::Tensor<float> value) const;
  void linear_into(nn::Ctx& c, nn::Tensor<const float> x, const linear::Weight& w, nn::Tensor<float> y) const;
  void attention(nn::Ctx& c, const Config& cfg, nn::Tensor<float> qkv, nn::Tensor<float> attended,
                 const float2* rope, const std::int32_t* segs, int span_count);
  void store(nn::Tensor<float> y, float* out, cudaStream_t stream);
};

}
