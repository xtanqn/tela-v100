#pragma once

#include "core/bump.h"
#include "core/check.h"
#include "kernels/linear/compat.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace tela::linear::compat {

inline void validate(Shape s) {
  if (s.m <= 0 || s.n <= 0 || s.k <= 0 || s.chunk_rows <= 0)
    throw std::runtime_error("compat GEMM: dimensions and chunk_rows must be positive");
  for (const auto count : {std::size_t(s.m) * s.k, std::size_t(s.n) * s.k, std::size_t(s.m) * s.n})
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t))
      throw std::runtime_error("compat GEMM: size overflow");
}

inline void validate_trace(Trace trace, Shape s) {
  if (!trace.weights && trace.chunks.empty()) return;
  if (!trace.weights || trace.chunks.size() != std::size_t(1 + (s.m - 1) / s.chunk_rows))
    throw std::runtime_error("compat: trace must contain one event triplet per chunk");
  for (const auto& chunk : trace.chunks)
    if (!chunk.input || !chunk.product || !chunk.output) throw std::runtime_error("compat: null trace event");
}

inline void record(cudaEvent_t event, cudaStream_t stream) {
  if (event) CUDA_CHECK(cudaEventRecord(event, stream));
}


}
