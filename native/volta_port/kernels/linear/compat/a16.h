#pragma once

#include "kernels/linear/compat.h"
#include "kernels/common/numeric.h"

namespace tela::linear::compat::a16 {

enum Status : unsigned { nonfinite = 1, range_loss = 2, invalid_scale = 4, overflow = 8 };
using NumericPolicy = kernels::numeric::Policy;

struct Binding {
  std::uint64_t version = 0, generation = 0;
  int device = -1;
  cudaStream_t stream = nullptr;
  bool operator==(const Binding&) const = default;
};

struct Plan {
  Shape shape;
  std::size_t workspace_bytes = compat::workspace_bytes;
  bool bf16_output = false;
  NumericPolicy policy = NumericPolicy::normal;
  unsigned* warnings = nullptr;
};

struct Prepared {
  const __half* codes = nullptr;
  const int* exponent = nullptr;
  const unsigned* status = nullptr;
  const float *mantissa = nullptr, *bias = nullptr;
  int n = 0, k = 0;
  bool rotate = false;
  Binding binding;
  void* memory = nullptr;
  std::size_t bytes = 0;
};

std::size_t weight_bytes(int n, int k);
std::size_t scratch_bytes(Plan plan);
Prepared prepare(const Weight& source, Binding binding, void* memory, std::size_t bytes);
Prepared prepare(const __nv_bfloat16* source, const __nv_bfloat16* bias, int n, int k,
                 Binding binding, void* memory, std::size_t bytes);

void multiply(Plan plan, const Prepared& weight, Binding binding, const float* x, float* y,
              unsigned* status, void* scratch, std::size_t bytes, Trace trace = {});
void multiply(Plan plan, const Prepared& weight, Binding binding, const __nv_bfloat16* x, float* y,
              unsigned* status, void* scratch, std::size_t bytes, Trace trace = {});
void multiply(Plan plan, const Prepared& weight, Binding binding, const float* x, __nv_bfloat16* y,
              unsigned* status, void* scratch, std::size_t bytes, Trace trace = {});
void multiply(Plan plan, const Prepared& weight, Binding binding, const __nv_bfloat16* x, __nv_bfloat16* y,
              unsigned* status, void* scratch, std::size_t bytes, Trace trace = {});

void rms_norm(const float* x, const __nv_bfloat16* weight, float* y, int rows, int cols,
              float eps, cudaStream_t stream);

}
