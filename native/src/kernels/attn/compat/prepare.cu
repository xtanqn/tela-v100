#include "kernels/attn/compat/component.h"
#include "kernels/attn/compat/numeric.cuh"
#include "kernels/common/reduce.cuh"
#include "core/check.h"

#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <type_traits>

namespace tela::attn::compat {
namespace {

template<class T>
__device__ float load(T value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(value);
  else if constexpr (std::is_same_v<T, __half>) return __half2float(value);
  else return value;
}

__device__ int length(const std::int32_t* values, int batch, int rows, unsigned* admission) {
  const int n = values ? values[batch] : rows;
  if (n < 0 || n > rows) atomicOr(admission, unsigned(invalid_metadata));
  return min(rows, max(n, 0));
}

__global__ void key_metadata(Execution e, int begin, int rows, const std::int32_t* lengths, const float* weights) {
  const int batch = blockIdx.y;
  const int valid = length(lengths, batch, rows, e.admission);
  for (int row = int(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += gridDim.x * blockDim.x) {
    const auto at = std::size_t(batch) * e.keys + begin + row;
    float bias = -CUDART_INF_F;
    if (row < valid) {
      const float weight = weights ? weights[std::size_t(batch) * rows + row] : 1.f;
      if (!isfinite(weight) || weight < 0) atomicOr(e.admission, unsigned(invalid_weight));
      else if (weight > 0) bias = logf(weight);
    }
    e.memory.bias[at] = bias;
    e.memory.active_k[at] = isfinite(bias) ? 1 : 0;
  }
}

__global__ void visibility(Execution e, Segment s, int prefix, int prefix_rows,
                           const std::int32_t* query_lengths, bool causal) {
  __shared__ float reduction[8];
  const int batch = blockIdx.x;
  const int end = min(length(query_lengths, batch, e.shape.queries, e.admission), s.query_end);
  if (end <= s.query_begin) return;
  float first = -CUDART_INF_F, has_prefix = 0;
  for (int row = s.key_begin + threadIdx.x; row < s.key_end; row += blockDim.x) {
    auto* active = e.memory.active_k + std::size_t(batch) * e.keys + row;
    if ((*active & 1) && (!causal || std::int64_t(row - s.key_begin) <= std::int64_t(end - 1 - s.query_begin) + s.causal_offset)) {
      first = fmaxf(first, -float(row - s.key_begin));
      atomicOr(active, 2u);
    }
  }
  for (int row = threadIdx.x; row < prefix_rows; row += blockDim.x) {
    auto* active = e.memory.active_k + std::size_t(batch) * e.keys + prefix + row;
    if (*active & 1) { has_prefix = 1.f; atomicOr(active, 2u); }
  }
  first = -kernels::block_reduce_max<256>(first, reduction);
  has_prefix = kernels::block_reduce_max<256>(has_prefix, reduction);
  for (int row = s.query_begin + threadIdx.x; row < end; row += blockDim.x)
    e.memory.active_q[std::size_t(batch) * e.shape.queries + row] = has_prefix > 0 ||
        (isfinite(first) && (!causal || std::int64_t(row - s.query_begin) + s.causal_offset >= std::int64_t(first)));
}

struct Rotation {
  SplitRope split;
  MatrixRope matrix;
};

template<class T>
__global__ void transform_rows(View<const T> source, float* __restrict__ target, Execution e,
                              int rows, int heads, int dim, int begin, bool query, Norm norm, Rotation rope) {
  __shared__ float values[128], reduction[4];
  const int d = threadIdx.x, head = blockIdx.x % heads, row = blockIdx.x / heads % rows;
  const int batch = blockIdx.x / heads / rows;
  const bool active = query ? e.memory.active_q[std::size_t(batch) * rows + row] != 0 :
      (e.memory.active_k[std::size_t(batch) * e.keys + begin + row] & 2) != 0;
  float value = active && d < dim ? load(source.data[batch * source.batch_stride + row * source.row_stride + head * source.head_stride + d]) : 0.f;
  if (!isfinite(value)) atomicOr(e.admission, unsigned(nonfinite_input));
  const float peak = fmaxf(kernels::block_reduce_max<128>(fabsf(value), reduction), sqrtf(norm.epsilon));
  if (active && norm.epsilon > 0) {
    value /= peak;
    const float sum = kernels::block_reduce_sum<128>(value * value, reduction);
    value *= rsqrtf(sum / dim + (norm.epsilon / peak) / peak);
    if (d < dim && norm.weight) {
      const float weight = load(norm.weight[d]);
      if (!isfinite(weight)) atomicOr(e.admission, unsigned(nonfinite_input));
      value *= weight;
    }
  }
  values[d] = value;
  __syncthreads();
  const int pairs = rope.split.data ? rope.split.pairs : rope.matrix.pairs;
  if (active && d < 2 * pairs) {
    const int pair = d % pairs;
    const float a = values[pair], b = values[pairs + pair];
    if (rope.split.data) {
      const float2 t = rope.split.data[batch * rope.split.batch_stride + row * rope.split.row_stride + pair];
      if (!isfinite(t.x) || !isfinite(t.y)) atomicOr(e.admission, unsigned(nonfinite_input));
      value = d < pairs ? t.x * a - t.y * b : t.y * a + t.x * b;
    } else {
      const auto* t = rope.matrix.data + batch * rope.matrix.batch_stride + row * rope.matrix.row_stride + 4 * pair;
      const float x = load(t[d < pairs ? 0 : 2]), y = load(t[d < pairs ? 1 : 3]);
      if (!isfinite(x) || !isfinite(y)) atomicOr(e.admission, unsigned(nonfinite_input));
      value = x * a + y * b;
    }
  }
  if (active && !isfinite(value)) atomicOr(e.admission, unsigned(transform_overflow));
  const auto at = ((std::size_t(batch) * (query ? rows : e.keys) + begin + row) * heads + head) * 128 + d;
  target[at] = active && d < dim ? value : 0.f;
}

__device__ int exponent(float peak) {
  int e = 0;
  if (isfinite(peak) && (peak > k_operand_peak || (peak > 0.f && peak < 0x1p-10f))) {
    frexpf(peak, &e);
    e -= k_operand_exponent;
  }
  return e;
}

template<bool diagnostics>
__device__ __half narrow(float value, int shift, Execution e, bool relative = true) {
  const auto half = __float2half_rn(ldexpf(value, -shift));
  const float restored = ldexpf(__half2float(half), shift);
  if (!isfinite(__half2float(half)) || !isfinite(restored)) atomicOr(e.admission, unsigned(arithmetic_overflow));
  if constexpr (diagnostics)
    if (isfinite(value) && value != 0 &&
        (!isfinite(restored) || (relative && fabs((double(restored) - double(value)) / double(value)) > 0x1p-10)))
      quality(e, conversion_loss);
  return half;
}

template<bool diagnostics>
__global__ void quantize_rows(Execution e, bool query) {
  __shared__ float reduction[4];
  __shared__ double errors[4];
  const auto row = std::size_t(blockIdx.x);
  const auto at = row * 128 + threadIdx.x;
  const float value = (query ? e.memory.q : e.memory.k)[at];
  const float peak = kernels::block_reduce_max<128>(fabsf(value), reduction);
  const int shift = exponent(peak);
  if (threadIdx.x == 0) {
    (query ? e.memory.qe : e.memory.ke)[row] = shift;
    const int heads = query ? e.shape.heads : e.shape.kv_heads;
    const int rows = query ? e.shape.queries : e.keys;
    const auto flag = (query ? 0 : e.shape.batches * e.shape.heads) + row / heads / rows * heads + row % heads;
    if (shift) {
      atomicOr(e.memory.scaled + flag, 1u);
      atomicOr(scale_summary(e), 1u);
    }
  }
  const auto half = narrow<diagnostics>(value, shift, e, false);
  (query ? e.memory.half_q : e.memory.half_k)[at] = half;
  if constexpr (diagnostics) {
    const double restored = ldexp(double(__half2float(half)), shift);
    const double difference = double(value) - restored;
    const double norm = sqrt(kernels::block_reduce_sum<128>(restored * restored, errors));
    const double error = sqrt(kernels::block_reduce_sum<128>(difference * difference, errors));
    if (threadIdx.x == 0) (query ? e.memory.q_error : e.memory.k_error)[row] = {norm, error};
  }
}

template<bool diagnostics>
__global__ void quantize_values(Execution e) {
  __shared__ float reduction[4];
  __shared__ double errors[4];
  const int head = blockIdx.x % e.shape.kv_heads, batch = blockIdx.x / e.shape.kv_heads;
  float peak = 0;
  for (int row = 0; row < e.keys; ++row)
    peak = fmaxf(peak, fabsf(e.memory.v[((std::size_t(batch) * e.keys + row) * e.shape.kv_heads + head) * 128 + threadIdx.x]));
  peak = kernels::block_reduce_max<128>(peak, reduction);
  const int shift = exponent(peak);
  if (threadIdx.x == 0) {
    e.memory.ve[blockIdx.x] = shift;
    if constexpr (diagnostics) e.memory.v_peak[blockIdx.x] = peak;
    if (shift) atomicOr(scale_summary(e) + 1, 1u);
  }
  double loss = 0;
  for (int row = 0; row < e.keys; ++row) {
    const auto at = ((std::size_t(batch) * e.keys + row) * e.shape.kv_heads + head) * 128 + threadIdx.x;
    const float value = e.memory.v[at];
    const auto half = narrow<diagnostics>(value, shift, e);
    e.memory.half_v[at] = half;
    if constexpr (diagnostics) loss = fmax(loss, fabs(double(value) - ldexp(double(__half2float(half)), shift)));
  }
  if constexpr (diagnostics)
    if (kernels::block_reduce_max<128>(loss, errors) > .001) quality(e, precision_loss);
}

__global__ void error_budget(Execution e) {
  __shared__ double reduction[4];
  const int head = blockIdx.x % e.shape.heads, batch = blockIdx.x / e.shape.heads;
  const int kv = head / (e.shape.heads / e.shape.kv_heads);
  double norm = 0, error = 0;
  for (int row = threadIdx.x; row < e.keys; row += blockDim.x) {
    const auto value = e.memory.k_error[(std::size_t(batch) * e.keys + row) * e.shape.kv_heads + kv];
    norm = fmax(norm, value.x + value.y);
    error = fmax(error, value.y);
  }
  norm = kernels::block_reduce_max<128>(norm, reduction);
  error = kernels::block_reduce_max<128>(error, reduction);
  for (int row = threadIdx.x; row < e.shape.queries; row += blockDim.x) {
    const auto value = e.memory.q_error[(std::size_t(batch) * e.shape.queries + row) * e.shape.heads + head];
    const double rounding = e.shape.dim * 0x1p-24 / (1. - e.shape.dim * 0x1p-24);
    const double logit_error = (value.y * norm + value.x * error + (rounding + 0x1p-22) * value.x * norm) * double(e.scale);
    if ((value.x + value.y) * norm * double(e.scale) > double(FLT_MAX)) {
      if (e.policy == NumericPolicy::strict) atomicOr(e.admission, unsigned(arithmetic_overflow));
      else quality(e, precision_loss);
    }
    else if (logit_error > .01 || logit_error * e.memory.v_peak[batch * e.shape.kv_heads + kv] > .05)
      quality(e, precision_loss);
  }
}

template<class T>
__global__ void check_output(Execution e) {
  if (*e.admission) return;
  const auto total = std::size_t(e.shape.batches) * e.shape.queries * e.shape.heads;
  const bool restore = e.fast && scale_summary(e)[1];
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total * 128; i += std::size_t(gridDim.x) * blockDim.x) {
    float value = e.memory.out[i];
    if (restore) {
      const auto item = i / 128, head = item % e.shape.heads;
      const auto batch = item / e.shape.heads / e.shape.queries;
      const int kv = head / (e.shape.heads / e.shape.kv_heads);
      const int shift = e.memory.ve[batch * e.shape.kv_heads + kv];
      if (shift && !scaled(e, int(batch), int(head))) {
        value = ldexpf(value, shift);
        e.memory.out[i] = value;
      }
    }
    if (!isfinite(value)) atomicOr(e.admission, unsigned(arithmetic_overflow));
    if constexpr (std::is_same_v<T, __nv_bfloat16>)
      if (!isfinite(__bfloat162float(__float2bfloat16_rn(value)))) atomicOr(e.admission, unsigned(arithmetic_overflow));
    if constexpr (std::is_same_v<T, __half>)
      if (!isfinite(__half2float(__float2half_rn(value)))) atomicOr(e.admission, unsigned(arithmetic_overflow));
  }
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += std::size_t(gridDim.x) * blockDim.x)
    if (isnan(e.lse[i]) || e.lse[i] == CUDART_INF_F) atomicOr(e.admission, unsigned(arithmetic_overflow));
}

template<class T>
__global__ void finish(Execution e, View<T> out) {
  const auto total = std::size_t(e.shape.batches) * e.shape.queries * e.shape.heads;
  const bool failed = *e.admission != success;
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total * e.shape.value_dim;
       i += std::size_t(gridDim.x) * blockDim.x) {
    const auto d = i % e.shape.value_dim, item = i / e.shape.value_dim;
    const auto head = item % e.shape.heads, row = item / e.shape.heads % e.shape.queries;
    const auto batch = item / e.shape.heads / e.shape.queries;
    const float value = failed ? CUDART_NAN_F : e.memory.out[item * 128 + d];
    if constexpr (std::is_same_v<T, __nv_bfloat16>)
      out.data[batch * out.batch_stride + row * out.row_stride + head * out.head_stride + d] = __float2bfloat16_rn(value);
    else if constexpr (std::is_same_v<T, __half>)
      out.data[batch * out.batch_stride + row * out.row_stride + head * out.head_stride + d] = __float2half_rn(value);
    else out.data[batch * out.batch_stride + row * out.row_stride + head * out.head_stride + d] = value;
  }
  if (failed)
    for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += std::size_t(gridDim.x) * blockDim.x)
      e.lse[i] = CUDART_NAN_F;
}

void event(cudaEvent_t value, cudaStream_t stream, unsigned flags) {
  if (value) CUDA_CHECK(cudaEventRecordWithFlags(value, stream, flags));
}

Rotation rotation(const Rope& rope) {
  Rotation result{};
  std::visit([&](auto value) {
    using T = decltype(value);
    if constexpr (std::is_same_v<T, SplitRope>) result.split = value;
    else if constexpr (std::is_same_v<T, MatrixRope>) result.matrix = value;
  }, rope);
  return result;
}

template<bool diagnostics>
void prepare(Execution e, cudaStream_t stream) {
  const auto s = e.shape;
  const auto q = std::size_t(s.batches) * s.queries * s.heads, k = std::size_t(s.batches) * e.keys * s.kv_heads;
  if (q) { quantize_rows<diagnostics><<<q, 128, 0, stream>>>(e, true); CUDA_CHECK(cudaGetLastError()); }
  if (k) { quantize_rows<diagnostics><<<k, 128, 0, stream>>>(e, false); CUDA_CHECK(cudaGetLastError()); }
  quantize_values<diagnostics><<<s.batches * s.kv_heads, 128, 0, stream>>>(e);
  CUDA_CHECK(cudaGetLastError());
  if constexpr (diagnostics) {
    error_budget<<<s.batches * s.heads, 128, 0, stream>>>(e);
    CUDA_CHECK(cudaGetLastError());
  }
}

template<class T>
void stage(View<const T> source, float* target, Execution e, int rows, int heads, int dim, int begin,
           bool query, Transform transform, cudaStream_t stream) {
  if (!rows) return;
  transform_rows<T><<<std::size_t(e.shape.batches) * rows * heads, 128, 0, stream>>>(
      source, target, e, rows, heads, dim, begin, query, transform.norm, rotation(transform.rope));
  CUDA_CHECK(cudaGetLastError());
}

}

void initialize_component(const Binding& b) {
  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, b.device));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, b.device));
  if (major != 7 || minor != 0) throw std::runtime_error("Volta attention component requires sm70");
  configure();
}

void execute_component(const Binding& b, Buffers m, cudaStream_t stream, Trace trace) {
  const auto& a = b.request;
  const auto s = b.shape;
  Execution e{s, m, a.lse, a.admission, b.total_keys, a.scale, b.fast, a.policy, a.warnings};
  CUDA_CHECK(cudaMemsetAsync(a.admission, 0, sizeof(unsigned), stream));
  if (a.warnings) CUDA_CHECK(cudaMemsetAsync(a.warnings, 0, sizeof(unsigned), stream));
  CUDA_CHECK(cudaMemsetAsync(m.scaled, 0, (std::size_t(s.batches) * (s.heads + s.kv_heads) + 2) * sizeof(unsigned), stream));
  CUDA_CHECK(cudaMemsetAsync(m.active_q, 0, std::size_t(s.batches) * s.queries * sizeof(unsigned), stream));
  key_metadata<<<dim3(std::max(1, (s.keys + 255) / 256), s.batches), 256, 0, stream>>>(e, 0, s.keys, a.key_lengths, a.weights);
  CUDA_CHECK(cudaGetLastError());
  for (std::size_t i = 0; i < b.prefixes.size(); ++i) {
    const auto& p = b.prefixes[i];
    key_metadata<<<dim3(std::max(1, (p.rows + 255) / 256), s.batches), 256, 0, stream>>>(e, b.prefix_offsets[i], p.rows, p.lengths, p.weights);
    CUDA_CHECK(cudaGetLastError());
  }
  for (const auto segment : b.segments) {
    const int slot = segment.prefix_slot;
    const int prefix = slot < 0 ? 0 : b.prefix_offsets[slot], rows = slot < 0 ? 0 : b.prefixes[slot].rows;
    visibility<<<s.batches, 256, 0, stream>>>(e, segment, prefix, rows, a.query_lengths, a.causal);
    CUDA_CHECK(cudaGetLastError());
  }
  std::visit([&](const auto& input) {
    Transform query{}, key{};
    if constexpr (!std::is_same_v<std::decay_t<decltype(input)>, Prepared>) {
      query = input.query;
      key = input.key;
    }
    stage(input.q, m.q, e, s.queries, s.heads, s.dim, 0, true, query, stream);
    stage(input.k, m.k, e, s.keys, s.kv_heads, s.dim, 0, false, key, stream);
    stage(input.v, m.v, e, s.keys, s.kv_heads, s.value_dim, 0, false, {}, stream);
  }, a.input);
  for (std::size_t i = 0; i < b.prefixes.size(); ++i) {
    const auto& p = b.prefixes[i];
    stage(p.k, m.k, e, p.rows, s.kv_heads, s.dim, b.prefix_offsets[i], false, {}, stream);
    stage(p.v, m.v, e, p.rows, s.kv_heads, s.value_dim, b.prefix_offsets[i], false, {}, stream);
  }
  event(trace.transformed, stream, trace.flags);
  if (a.policy == NumericPolicy::normal) prepare<false>(e, stream);
  else prepare<true>(e, stream);
  event(trace.prepared, stream, trace.flags);
  for (const auto segment : b.segments) {
    const int slot = segment.prefix_slot;
    dispatch(e, segment, slot < 0 ? 0 : b.prefix_offsets[slot], slot < 0 ? 0 : b.prefixes[slot].rows, a.causal, stream);
  }
  event(trace.attended, stream, trace.flags);
  std::visit([&](auto output) {
    using T = std::remove_pointer_t<decltype(output.data)>;
    check_output<T><<<512, 256, 0, stream>>>(e);
    CUDA_CHECK(cudaGetLastError());
    finish<<<512, 256, 0, stream>>>(e, output);
    CUDA_CHECK(cudaGetLastError());
  }, a.output);
  event(trace.finished, stream, trace.flags);
}

}
