// tela standalone build: this backend always runs with dropout disabled, so
// only stubs are needed for the unused RNG state.
#pragma once
#include <cuda_runtime.h>
#include "flash.h"
namespace at { namespace cuda { namespace philox {
template <class T>
__device__ __forceinline__ unsigned long long unpack_seed(const T&) { return 0ull; }
template <class T>
__device__ __forceinline__ unsigned long long unpack_offset(const T&) { return 0ull; }
}}}
