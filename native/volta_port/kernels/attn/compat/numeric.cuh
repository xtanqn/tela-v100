#pragma once

#include "kernels/attn/compat/component.h"

namespace tela::attn::compat {

__device__ inline unsigned* scale_summary(Execution e) {
  return e.memory.scaled + e.shape.batches * (e.shape.heads + e.shape.kv_heads);
}

__device__ inline bool scaled(Execution e, int batch, int head) {
  const int kv = head / (e.shape.heads / e.shape.kv_heads);
  return e.memory.scaled[batch * e.shape.heads + head] ||
      e.memory.scaled[e.shape.batches * e.shape.heads + batch * e.shape.kv_heads + kv];
}

__device__ inline void quality(Execution e, Admission code) {
  if (e.policy == NumericPolicy::strict) atomicOr(e.admission, unsigned(code));
  else if (e.policy == NumericPolicy::diagnostic) atomicOr(e.warnings, unsigned(code));
}

}
