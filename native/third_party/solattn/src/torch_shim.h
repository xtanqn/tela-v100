// Minimal stand-ins for the ATen types the sparse kernel touches.
// Inference runs with p_dropout = 0, so the RNG state is never consumed:
// Is_dropout is false and every dropout branch is compiled out. These types only
// need to exist so the kernel's Dropout constructor compiles.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <cmath>
#include <optional>

#ifndef M_LOG2E
#define M_LOG2E 1.4426950408889634
#endif
#include <string>

namespace at {

// Same layout as at::PhiloxCudaState's seed_/offset_ pair.
struct PhiloxCudaState {
  uint64_t seed = 0;
  uint64_t offset = 0;
};

}  // namespace at

// --- c10 error macros used by the sparse launch template ---------------------
// The kernel launch path only needs a launch check and a status check; both map
// straight onto CUDA runtime error handling.

#ifndef C10_CUDA_CHECK
#define C10_CUDA_CHECK(EXPR)                                                  \
  do {                                                                        \
    cudaError_t __c10_err = (EXPR);                                           \
    if (__c10_err != cudaSuccess) {                                           \
      throw std::runtime_error(std::string("CUDA error: ") +                  \
                               cudaGetErrorString(__c10_err));                \
    }                                                                         \
  } while (0)
#endif

#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
#endif
