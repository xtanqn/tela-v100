#pragma once

#include "kernels/linear/compat/a16.h"
#include "nn/ctx.h"

namespace tela::nn::f32 {

struct Execution {
  linear::compat::a16::Binding binding;
  kernels::numeric::Policy policy = kernels::numeric::Policy::normal;
  unsigned *fatal = nullptr, *warnings = nullptr, *operation = nullptr, *diagnostic = nullptr;
};

struct Linear {
  linear::Weight weight;
  linear::Format storage = linear::Format::int8;
  int chunk_rows = 4096;
  std::size_t workspace_bytes = linear::compat::workspace_bytes;

  void forward(Ctx& c, Tensor<const float> x, Tensor<float> y, Execution e) const;
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> y, Execution e) const;
};

}
