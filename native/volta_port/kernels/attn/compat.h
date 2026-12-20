#pragma once

#include "kernels/common/numeric.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <variant>

namespace tela::attn::compat {

template<class T> struct View {
  T* data = nullptr;
  std::int64_t row_stride = 0, head_stride = 0, batch_stride = 0;
};

struct Shape {
  int queries = 0, keys = 0, heads = 0, batches = 1;
  int kv_heads = 0, dim = 0, value_dim = 0;
};

struct Segment {
  int query_begin = 0, query_end = 0, key_begin = 0, key_end = 0;
  int prefix_slot = -1, causal_offset = 0;
};

struct Prefix {
  View<const __nv_bfloat16> k, v;
  int rows = 0;
  const std::int32_t* lengths = nullptr;
  const float* weights = nullptr;
};

struct SplitRope {
  const float2* data = nullptr;
  int pairs = 0;
  std::int64_t row_stride = 0, batch_stride = 0;
};

struct MatrixRope {
  const __nv_bfloat16* data = nullptr;
  int pairs = 0;
  std::int64_t row_stride = 0, batch_stride = 0;
};

using Rope = std::variant<std::monostate, SplitRope, MatrixRope>;

struct Norm {
  float epsilon = 0;
  const __nv_bfloat16* weight = nullptr;
};

struct Transform {
  Norm norm;
  Rope rope;
};

template<class T> struct Raw {
  View<const T> q, k, v;
  Transform query, key;
};

struct Prepared {
  View<const __half> q, k, v;
};

using Input = std::variant<Prepared, Raw<float>, Raw<__nv_bfloat16>, Raw<__half>>;
using Output = std::variant<View<float>, View<__nv_bfloat16>, View<__half>>;

enum Admission : unsigned {
  success = 0,
  invalid_metadata = 1,
  invalid_weight = 2,
  nonfinite_input = 4,
  transform_overflow = 8,
  conversion_loss = 16,
  arithmetic_overflow = 32,
  precision_loss = 64,
};

using NumericPolicy = kernels::numeric::Policy;

struct Request {
  Input input;
  Output output;
  float* lse = nullptr;
  unsigned* admission = nullptr;
  float scale = 0;
  bool causal = false;
  std::span<const Segment> segments;
  std::span<const Prefix> prefixes;
  const std::int32_t* query_lengths = nullptr;
  const std::int32_t* key_lengths = nullptr;
  const float* weights = nullptr;
  bool reuse_staged_q = true;
  NumericPolicy policy = NumericPolicy::normal;
  unsigned* warnings = nullptr;
};

struct Trace {
  cudaEvent_t transformed = nullptr, prepared = nullptr, attended = nullptr, finished = nullptr;
  unsigned flags = 0;
  std::span<int> scales;
};

struct Binding;

class Component {
 public:
  Component(Component&&) noexcept;
  Component& operator=(Component&&) noexcept;
  Component(const Component&) = delete;
  Component& operator=(const Component&) = delete;
  ~Component();
  std::size_t scratch_bytes() const noexcept;

 private:
  explicit Component(std::unique_ptr<const Binding> binding);
  std::unique_ptr<const Binding> binding_;
  friend Component plan(Shape, const Request&, int, cudaStream_t);
  friend void attend(const Component&, void*, std::size_t, cudaStream_t, Trace);
};

Component plan(Shape shape, const Request& request, int device, cudaStream_t stream = nullptr);
std::size_t scratch_bytes(Shape shape, NumericPolicy policy);
void attend(const Component& component, void* scratch, std::size_t bytes, cudaStream_t stream, Trace trace = {});

}
