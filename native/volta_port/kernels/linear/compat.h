#pragma once

#include "kernels/linear/linear.h"

#include <cstddef>
#include <span>

namespace tela::linear::compat {

inline constexpr std::size_t workspace_bytes = 32 * 1024 * 1024;

struct Shape {
  int m = 0, n = 0, k = 0;
  int chunk_rows = 2048;
};

struct ChunkEvents {
  cudaEvent_t input = nullptr, product = nullptr, output = nullptr;
};

struct Trace {
  cudaEvent_t weights = nullptr;
  std::span<const ChunkEvents> chunks;
};


}
