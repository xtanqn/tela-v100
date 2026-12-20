#pragma once

#include "nn/f32/linear.h"
#include "nn/f32/norm.h"

namespace tela::nn::f32 {

struct Mlp {
  Linear fc1, fc2;
  int chunk_rows = 4096;
  void add_to(Ctx& c, const AdaNorm& norm, const Gate& gate, Tensor<float> h,
              Execution execution, unsigned* status) const;
};

}
