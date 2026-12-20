#include "nn/norm.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace tela::nn {

namespace detail {

[[noreturn]] void throw_oob(const char* op, std::int64_t r0, std::int64_t n, int rows) {
  throw std::out_of_range(std::string(op) + ": [" + std::to_string(r0) + ", " +
                          std::to_string(r0 + n) + ") out of bounds for rows=" +
                          std::to_string(rows));
}

[[noreturn]] void throw_bad_view(std::size_t got_bytes, std::size_t want_bytes) {
  throw std::invalid_argument("Tensor::view_as: size mismatch (got " + std::to_string(got_bytes) +
                              " bytes, want " + std::to_string(want_bytes) + " bytes)");
}

[[noreturn]] void throw_bad_slice(const char* msg) { throw std::invalid_argument(msg); }

[[noreturn]] void throw_bad_scope(std::size_t off, std::size_t cur) {
  throw std::logic_error("Ctx::rewind_to: LIFO violation (target=" + std::to_string(off) +
                         " > current=" + std::to_string(cur) + ")");
}

void ada_norm_chunk(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0, int n,
                    Tensor<__nv_bfloat16> out) {
  if (n <= 0 || h.cols <= 0 || c.is_measuring()) return;
  norm::ada_norm_slice(h.data, norm.residual ? norm.residual->y : nullptr,
                       norm.residual ? norm.residual->gate : nullptr, norm.weight, norm.eps,
                       norm.shift, norm.scale, norm.stride, norm.ranges, norm.count, r0, n, h.cols,
                       norm.center_mean, out.data, c.stream, norm.row_mod,
                       norm.residual ? norm.residual->y_scale : 1.f);
}

}

template <class ActT, class WeightT>
void RmsNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("RmsNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  norm::rms_norm(x.data, weight, x.rows, x.cols, eps, out.data, c.stream);
}

template <class ActT, class WeightT>
void LayerNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("LayerNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  norm::layer_norm(x.data, weight, bias, x.rows, x.cols, eps, out.data, c.stream);
}

template struct RmsNorm<__nv_bfloat16, __nv_bfloat16>;
template struct RmsNorm<__nv_bfloat16, float>;
template struct RmsNorm<__half, __half>;
template struct RmsNorm<__half, float>;

template struct LayerNorm<__nv_bfloat16, float>;
template struct LayerNorm<__half, __half>;
template struct LayerNorm<__half, float>;
template struct LayerNorm<float, __nv_bfloat16>;
template struct LayerNorm<float, float>;

void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src) {
  if (dst.rows != src.rows || dst.cols != src.cols)
    throw std::invalid_argument("nn::add_inplace: shape mismatch");
  if (dst.empty() || c.is_measuring()) return;
  norm::add_inplace(dst.data, src.data, dst.numel(), c.stream);
}

void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src, float src_scale) {
  if (dst.rows != src.rows || dst.cols != src.cols)
    throw std::invalid_argument("nn::add_inplace: shape mismatch");
  if (dst.empty() || c.is_measuring()) return;
  if (src_scale == 1.f) {
    norm::add_inplace(dst.data, src.data, dst.numel(), c.stream);
  } else {
    norm::add_inplace_scaled(dst.data, src.data, dst.numel(), src_scale, c.stream);
  }
}

void add_gated(Ctx& c, const Gate& gate, Tensor<const __nv_bfloat16> y) {
  if (gate.h.cols != y.cols || gate.begin < 0 || gate.begin > gate.h.rows ||
      y.rows > gate.h.rows - gate.begin)
    throw std::invalid_argument("nn::add_gated: shape or range mismatch");
  if (y.empty() || c.is_measuring()) return;
  if (gate.is_ranged() && (y.cols % 8) == 0 && gate.begin == 0 && y.rows == gate.h.rows) {
    if (gate.y_scale != 1.f) {
      if (gate.row_mod)
        norm::gate_rows_scaled(gate.h.data, y.data, gate.scale, gate.stride, gate.row_mod, y.rows, y.cols,
                               gate.y_scale, c.stream);
      else
        norm::gate_scaled(gate.h.data, y.data, gate.scale, gate.stride, gate.ranges, gate.count, y.cols,
                          gate.y_scale, c.stream);
      return;
    }
    if (gate.row_mod)
      norm::gate_rows(gate.h.data, y.data, gate.scale, gate.stride, gate.row_mod, y.rows, y.cols, c.stream);
    else
      norm::gate(gate.h.data, y.data, gate.scale, gate.stride, gate.ranges, gate.count, y.cols, c.stream);
    return;
  }
  if (gate.y_scale != 1.f) {
    norm::gate_broadcast_scaled(gate.h.row(gate.begin), y.data, gate.scale, y.rows, y.cols, c.stream,
                                gate.stride, gate.ranges, gate.count, gate.begin, gate.row_mod, gate.y_scale);
    return;
  }
  norm::gate_broadcast(gate.h.row(gate.begin), y.data, gate.scale, y.rows, y.cols, c.stream,
                       gate.stride, gate.ranges, gate.count, gate.begin, gate.row_mod);
}

void AdaNorm::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> out) const {
  if (residual.has_value())
    throw std::invalid_argument("AdaNorm::forward: residual is not supported on const input");
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("AdaNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  if (can_fuse_quant() && x.cols <= 6144 && (x.cols % 8) == 0) {
    if (row_mod)
      norm::modulate_rows(x.data, weight, eps, shift, scale, stride, row_mod, x.rows, x.cols, out.data, c.stream);
    else
      norm::modulate(x.data, weight, eps, shift, scale, stride, ranges, count, x.cols, out.data, c.stream);
    return;
  }
  norm::ada_norm_slice(const_cast<__nv_bfloat16*>(x.data), nullptr, nullptr, weight, eps, shift,
                       scale, stride, ranges, count, 0, x.rows, x.cols, center_mean, out.data, c.stream, row_mod);
}

}
