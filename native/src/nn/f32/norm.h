#pragma once

#include "kernels/norm/f32.h"
#include "nn/ctx.h"

namespace tela::nn::f32 {

struct AdaNorm {
  const __nv_bfloat16* weight = nullptr;
  const float *shift = nullptr, *scale = nullptr;
  norm::f32::Rows map;
  float epsilon = 1e-6f;
  void forward(Ctx& c, Tensor<const float> x, Tensor<float> y, int begin, unsigned* status) const;
};

struct Gate {
  const float* scale = nullptr;
  norm::f32::Rows map;
  void add_to(Ctx& c, Tensor<float> h, Tensor<const float> y, int begin, unsigned* status) const;
};

}
