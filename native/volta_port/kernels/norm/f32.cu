#include "kernels/norm/f32.h"
#include "kernels/norm/find_mod.cuh"
#include "core/check.h"
#include "kernels/common/regions.h"
#include <limits>

#include <cmath>

namespace tela::norm::f32 {
namespace {

constexpr int k_threads = 256;

int grid(std::size_t n) { return int(std::min<std::size_t>((n + k_threads - 1) / k_threads, 65535)); }

template<bool Gate>
__global__ void apply(float* __restrict__ x, const float* __restrict__ y, const float* shift,
                      const float* scale, Rows map, int begin, int rows, int cols,
                      unsigned* status) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < std::size_t(rows) * cols; i += std::size_t(gridDim.x) * blockDim.x) {
    const int mod = norm::find_mod(map.ranges, map.count, map.row_mod, begin + int(i / cols));
    if (mod < 0 || mod >= map.mods) { atomicOr(status, 1u); x[i] = NAN; continue; }
    const auto at = std::size_t(mod) * map.stride + i % cols;
    const float result = Gate ? fmaf(y[i], scale[at], x[i]) : fmaf(x[i], 1.f + scale[at], shift[at]);
    if (!isfinite(result)) atomicOr(status, 2u);
    x[i] = result;
  }
}

__global__ void activate(const float* __restrict__ dual, float* __restrict__ out,
                         int rows, int cols, unsigned* status) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < std::size_t(rows) * cols; i += std::size_t(gridDim.x) * blockDim.x) {
    const auto at = (i / cols) * (2 * std::size_t(cols)) + i % cols;
    const float gate = dual[at];
    const float result = (gate / (1.f + expf(-gate))) * dual[at + cols];
    if (!isfinite(result)) atomicOr(status, 2u);
    out[i] = result;
  }
}

__global__ void finite_values(const float* __restrict__ values, std::size_t count, unsigned* status) {
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += std::size_t(gridDim.x) * blockDim.x)
    if (!isfinite(values[i])) atomicOr(status, 2u);
}

__global__ void merge(unsigned* destination, const unsigned* source) { *destination |= *source; }

template<class T>
kernels::Region binding(const T* pointer, std::size_t count) {
  if (!count || count > std::numeric_limits<std::size_t>::max() / sizeof(T))
    throw std::runtime_error("FP32 binding: invalid count");
  kernels::aligned(pointer, alignof(T));
  const kernels::Region range{pointer, count * sizeof(T)};
  kernels::end(range);
  return range;
}

void validate(Rows map, int begin, int rows, int cols, unsigned* status, float* out) {
  if (rows <= 0 || cols <= 0 || begin < 0 || begin > std::numeric_limits<int>::max() - rows ||
      !status || map.count < 0 || map.mods <= 0 || map.stride < cols || (map.count && !map.ranges))
    throw std::runtime_error("FP32 modulation: invalid bounds");
  const auto result = binding(status, 1);
  const auto output = binding(out, std::size_t(rows) * cols);
  kernels::disjoint(output, result);
  if (map.count) {
    const auto metadata = binding(map.ranges, map.count);
    kernels::disjoint(result, metadata); kernels::disjoint(output, metadata);
  }
  if (map.row_mod) {
    const auto metadata = binding(map.row_mod, std::size_t(begin) + rows);
    kernels::disjoint(result, metadata); kernels::disjoint(output, metadata);
  }
}


}

void modulate(float* x, const float* shift, const float* scale, Rows map, int begin,
              int rows, int cols, unsigned* status, cudaStream_t stream) {
  validate(map, begin, rows, cols, status, x);
  if (!x || !shift || !scale || begin < 0) throw std::runtime_error("FP32 modulation: null binding");
  const auto values = binding(x, std::size_t(rows) * cols);
  for (const auto input : {binding(shift, std::size_t(map.mods - 1) * map.stride + cols),
                           binding(scale, std::size_t(map.mods - 1) * map.stride + cols)})
  {
    kernels::disjoint(values, input);
    kernels::disjoint(binding(status,1), input);
  }
  apply<false><<<grid(std::size_t(rows) * cols), k_threads, 0, stream>>>(x, nullptr, shift, scale, map, begin, rows, cols, status);
  CUDA_CHECK(cudaGetLastError());
}

void gate(float* h, const float* y, const float* scale, Rows map, int begin,
          int rows, int cols, unsigned* status, cudaStream_t stream) {
  validate(map, begin, rows, cols, status, h);
  if (!h || !y || !scale || begin < 0) throw std::runtime_error("FP32 gate: null binding");
  const auto values = binding(h, std::size_t(rows) * cols);
  for (const auto input : {binding(y, std::size_t(rows) * cols),
                           binding(scale, std::size_t(map.mods - 1) * map.stride + cols)})
  {
    kernels::disjoint(values, input);
    kernels::disjoint(binding(status,1), input);
  }
  apply<true><<<grid(std::size_t(rows) * cols), k_threads, 0, stream>>>(h, y, nullptr, scale, map, begin, rows, cols, status);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* dual, float* out, int rows, int cols, unsigned* status, cudaStream_t stream) {
  if (!dual || !out || !status || rows <= 0 || cols <= 0) throw std::runtime_error("FP32 SwiGLU: invalid binding");
  const auto values = binding(out, std::size_t(rows) * cols);
  kernels::disjoint(values, binding(dual, std::size_t(rows) * cols * 2));
  kernels::disjoint(values, binding(status, 1));
  kernels::disjoint(binding(dual, std::size_t(rows) * cols * 2), binding(status, 1));
  activate<<<grid(std::size_t(rows) * cols), k_threads, 0, stream>>>(dual, out, rows, cols, status);
  CUDA_CHECK(cudaGetLastError());
}

void check_finite(const float* values, std::size_t count, unsigned* status, cudaStream_t stream) {
  if (!values || !count || !status) throw std::runtime_error("FP32 finite scan: invalid binding");
  kernels::disjoint(binding(values, count), binding(status, 1));
  finite_values<<<grid(count), k_threads, 0, stream>>>(values, count, status);
  CUDA_CHECK(cudaGetLastError());
}

void accumulate(unsigned* destination, const unsigned* source, cudaStream_t stream) {
  kernels::disjoint(binding(destination, 1), binding(source, 1));
  merge<<<1, 1, 0, stream>>>(destination, source);
  CUDA_CHECK(cudaGetLastError());
}

}
