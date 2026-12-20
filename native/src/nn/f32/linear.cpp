#include "nn/f32/linear.h"
#include "kernels/norm/f32.h"

#include <stdexcept>

namespace tela::nn::f32 {
namespace {

template<class T>
void run(const Linear& layer, Ctx& c, Tensor<const T> x, Tensor<float> y, Execution e) {
  namespace a16 = linear::compat::a16;
  if (x.rows <= 0 || x.cols != layer.weight.cols || y.rows != x.rows || y.cols != layer.weight.rows ||
      (layer.storage != linear::Format::int8 && layer.storage != linear::Format::bf16))
    throw std::runtime_error("FP32 Linear: shape or storage mismatch");
  const auto& w = layer.weight;
  if (w.rank || w.group_size || w.hadamard || w.w_scale || w.lora_up || w.lora_down ||
      w.smooth_scale || w.block_scale || w.scale_stride)
    throw std::runtime_error("FP32 Linear: unsupported weight metadata");
  auto scope = c.scope();
  const a16::Plan plan{{x.rows, y.cols, x.cols, layer.chunk_rows}, layer.workspace_bytes, false, e.policy, e.diagnostic};
  auto snapshot = c.alloc_ws(a16::weight_bytes(y.cols, x.cols));
  auto scratch = c.alloc_ws(a16::scratch_bytes(plan));
  if (c.is_measuring()) return;
  if (c.stream != e.binding.stream || !e.fatal || !e.warnings || !e.operation || !e.diagnostic)
    throw std::runtime_error("FP32 Linear: incomplete execution binding");
  const auto weight = layer.storage == linear::Format::int8 ?
      a16::prepare(layer.weight, e.binding, snapshot.data, snapshot.bytes) :
      a16::prepare(static_cast<const __nv_bfloat16*>(layer.weight.codes), layer.weight.bias,
                    y.cols, x.cols, e.binding, snapshot.data, snapshot.bytes);
  a16::multiply(plan, weight, e.binding, x.data, y.data, e.operation, scratch.data, scratch.bytes);
  norm::f32::accumulate(e.fatal, e.operation, c.stream);
  norm::f32::accumulate(e.warnings, e.diagnostic, c.stream);
}

}

void Linear::forward(Ctx& c, Tensor<const float> x, Tensor<float> y, Execution e) const { run(*this, c, x, y, e); }
void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> y, Execution e) const { run(*this, c, x, y, e); }

}
