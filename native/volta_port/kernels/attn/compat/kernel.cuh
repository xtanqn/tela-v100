#pragma once

#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include "default_fmha.h"

namespace tela::attn::compat {

using Base = cutlass::gemm::kernel::H3FMHA<cutlass::half_t, cutlass::arch::Sm70, true, 64, 128, 128>;
static_assert(sizeof(cutlass::half_t) == sizeof(__half) && alignof(cutlass::half_t) == alignof(__half));
struct TileOutput : Base::MM1 {
  using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<
      Base::MM1::DefaultEpilogue::OutputTileIterator::ThreadMap, float>;
};
using Kernel = cutlass::gemm::kernel::H3FMHAKernel<Base::MM0, TileOutput, cutlass::half_t,
    float, float, float, true, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;
static_assert(Kernel::kAlignmentQ * sizeof(__half) <= 16 && Kernel::kAlignmentK * sizeof(__half) <= 16 &&
              Kernel::kAlignmentV * sizeof(__half) <= 16 && TileOutput::OutputTileIterator::kElementsPerAccess * sizeof(float) <= 16);

__device__ __forceinline__ void full_attention(Kernel::DirectParams params, float* lse, Kernel::SharedStorage& shared) {
  Kernel kernel;
  kernel(params, shared);
  const int row = int(blockIdx.x) * 64 + int(threadIdx.x);
  if (threadIdx.x < 64 && row < params.queries)
    lse[std::int64_t(blockIdx.y) * params.queries + row] =
        shared.mi[threadIdx.x] * 0.6931471805599453f + logf(shared.s_prime[threadIdx.x]);
}

}
