#include "nn/f32/norm.h"
#include "kernels/linear/compat/a16.h"

#include <stdexcept>

namespace tela::nn::f32 {

void AdaNorm::forward(Ctx& c, Tensor<const float> x, Tensor<float> y, int begin, unsigned* status) const {
  if (x.rows <= 0 || x.cols <= 0 || y.rows != x.rows || y.cols != x.cols)
    throw std::runtime_error("FP32 AdaNorm: shape mismatch");
  if (c.is_measuring()) return;
  linear::compat::a16::rms_norm(x.data, weight, y.data, x.rows, x.cols, epsilon, c.stream);
  norm::f32::modulate(y.data, shift, scale, map, begin, x.rows, x.cols, status, c.stream);
}

void Gate::add_to(Ctx& c, Tensor<float> h, Tensor<const float> y, int begin, unsigned* status) const {
  if (h.rows <= 0 || h.cols <= 0 || y.rows != h.rows || y.cols != h.cols)
    throw std::runtime_error("FP32 Gate: shape mismatch");
  if (!c.is_measuring()) norm::f32::gate(h.data, y.data, scale, map, begin, h.rows, h.cols, status, c.stream);
}

}
