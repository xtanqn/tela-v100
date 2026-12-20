// Pure-CUDA replacement for ATen/cuda/detail/UnpackRaw.cuh.
// Inference runs with p_dropout = 0, so the RNG state is never consumed; the
// unpacked (seed, offset) pair only feeds the Dropout constructor, which is
// compiled out when Is_dropout is false.
#pragma once

#include "torch_shim.h"

#include <tuple>

namespace at {
namespace cuda {
namespace philox {

inline __device__ std::tuple<uint64_t, uint64_t> unpack(PhiloxCudaState args) {
  return {args.seed, args.offset};
}

}  // namespace philox
}  // namespace cuda
}  // namespace at
