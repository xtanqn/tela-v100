#pragma once

#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <optional>
#include <type_traits>

namespace tela::nn {

template <class ActT, class WeightT = ActT>
struct RmsNorm {
  static_assert((std::is_same_v<ActT, __nv_bfloat16> &&
                 (std::is_same_v<WeightT, __nv_bfloat16> || std::is_same_v<WeightT, float>)) ||
                (std::is_same_v<ActT, __half> &&
                 (std::is_same_v<WeightT, __half> || std::is_same_v<WeightT, float>)));
  const WeightT* weight = nullptr;
  float eps = 1e-6f;

  Tensor<ActT> operator()(Ctx& c, Tensor<const ActT> x) const {
    auto out = c.alloc<ActT>(x.rows, x.cols);
    forward(c, x, out);
    return out;
  }
  void forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const;
};

template <class ActT, class WeightT = ActT>
struct LayerNorm {
  static_assert(std::is_same_v<ActT, __nv_bfloat16> || std::is_same_v<ActT, __half> ||
                std::is_same_v<ActT, float>);
  static_assert(std::is_same_v<WeightT, __nv_bfloat16> || std::is_same_v<WeightT, __half> ||
                std::is_same_v<WeightT, float>);
  const WeightT* weight = nullptr;
  const WeightT* bias = nullptr;
  float eps = 1e-6f;

  Tensor<ActT> operator()(Ctx& c, Tensor<const ActT> x) const {
    auto out = c.alloc<ActT>(x.rows, x.cols);
    forward(c, x, out);
    return out;
  }
  void forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const;
};

void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src);
// Scaled-domain add: src holds values divided by src_scale (fp16 chain).
void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src, float src_scale);
void add_gated(Ctx& c, const Gate& gate, Tensor<const __nv_bfloat16> y);

struct Gate {
  Tensor<__nv_bfloat16> h{};
  const float* scale = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0;
  int begin = 0;
  const std::int32_t* row_mod = nullptr;
  // Scaled-domain (Sol-Attn fp16 chain): when > 1, y holds values divided by
  // y_scale; add_gated multiplies them back before the gate product. 1 = real
  // domain (default).
  float y_scale = 1.f;

  static constexpr Gate make(Tensor<__nv_bfloat16> h, const float* scale) noexcept {
    return {h, scale, 0, nullptr, 0, 0, nullptr, 1.f};
  }
  static constexpr Gate ranged(Tensor<__nv_bfloat16> h, const float* scale, int stride,
                               const norm::Range* ranges, int count, int begin = 0,
                               const std::int32_t* row_mod = nullptr) noexcept {
    return {h, scale, stride, ranges, count, begin, row_mod, 1.f};
  }

  constexpr bool is_ranged() const noexcept { return (ranges != nullptr && count > 0) || row_mod != nullptr; }

  Gate slice(int r0, int n) const {
    if (begin < 0 || begin > h.rows || r0 < 0 || n < 0 || r0 > h.rows - begin || n > h.rows - begin - r0) [[unlikely]]
      detail::throw_oob("Gate::slice", std::int64_t(begin) + r0, n, h.rows);
    return {h, scale, stride, ranges, count, begin + r0, row_mod, y_scale};
  }

  linear::Gate raw() const noexcept { return {h.data, scale, stride, ranges, count, begin, row_mod}; }
};

struct AdaNorm {
  const __nv_bfloat16* weight = nullptr;
  float eps = 1e-6f;
  const float* shift = nullptr;
  const float* scale = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0;
  bool center_mean = false;
  std::optional<linear::Residual> residual{};
  const std::int32_t* row_mod = nullptr;

  static constexpr AdaNorm layer(const __nv_bfloat16* weight, float eps, const float* shift,
                                 const float* scale) noexcept {
    return {weight, eps, shift, scale, 0, nullptr, 0, true, std::nullopt, nullptr};
  }

  constexpr bool is_ranged() const noexcept { return (ranges != nullptr && count > 0) || row_mod != nullptr; }
  constexpr bool can_fuse_quant() const noexcept {
    return !center_mean && weight != nullptr && shift != nullptr && scale != nullptr && is_ranged();
  }

  linear::Norm raw() const noexcept { return {weight, eps, shift, scale, stride, ranges, count, residual, row_mod}; }

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, x.cols);
    forward(c, x, out);
    return out;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> out) const;
};

namespace detail {
void ada_norm_chunk(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0, int n,
                    Tensor<__nv_bfloat16> out);
}

static_assert(std::is_trivially_copyable_v<RmsNorm<__nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<LayerNorm<float, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<Gate>);
#ifndef __CUDACC__
static_assert(std::is_trivially_copyable_v<AdaNorm>);
#endif

}
