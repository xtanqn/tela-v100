#include "nn/f32/mlp.h"

#include <algorithm>
#include <stdexcept>

namespace tela::nn::f32 {

void Mlp::add_to(Ctx& c, const AdaNorm& norm, const Gate& gate, Tensor<float> h,
                 Execution execution, unsigned* status) const {
  if (chunk_rows <= 0 || fc1.weight.cols != h.cols || fc1.weight.rows != 2 * fc2.weight.cols ||
      fc2.weight.rows != h.cols) throw std::runtime_error("FP32 Mlp: invalid topology");
  for (int begin = 0; begin < h.rows; begin += std::min(chunk_rows, h.rows - begin)) {
    auto scope = c.scope();
    const int rows = std::min(chunk_rows, h.rows - begin);
    const Tensor<float> hidden{h.data ? h.data + std::size_t(begin) * h.cols : nullptr, rows, h.cols};
    auto x = c.alloc<float>(rows, h.cols);
    auto dual = c.alloc<float>(rows, fc1.weight.rows);
    auto activated = c.alloc<float>(rows, fc2.weight.cols);
    auto out = c.alloc<float>(rows, h.cols);
    norm.forward(c, hidden, x, begin, status);
    fc1.forward(c, Tensor<const float>(x), dual, execution);
    if (!c.is_measuring()) norm::f32::swiglu(dual.data, activated.data, rows, activated.cols, status, c.stream);
    fc2.forward(c, Tensor<const float>(activated), out, execution);
    gate.add_to(c, hidden, out, begin, status);
  }
}

}
