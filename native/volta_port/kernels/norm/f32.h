#pragma once

#include "kernels/norm/norm.h"

namespace tela::norm::f32 {

struct Rows {
  const Range* ranges = nullptr;
  const std::int32_t* row_mod = nullptr;
  int count = 0, mods = 1, stride = 0;
};

void modulate(float* x, const float* shift, const float* scale, Rows map, int begin,
              int rows, int cols, unsigned* status, cudaStream_t stream);
void gate(float* h, const float* y, const float* scale, Rows map, int begin,
          int rows, int cols, unsigned* status, cudaStream_t stream);
void swiglu(const float* dual, float* out, int rows, int cols, unsigned* status, cudaStream_t stream);
void check_finite(const float* values, std::size_t count, unsigned* status, cudaStream_t stream);
void accumulate(unsigned* destination, const unsigned* source, cudaStream_t stream);

}
