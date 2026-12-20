#include "kernels/attn/compat/component.h"
#include "kernels/attn/compat/kernel.cuh"
#include "kernels/attn/compat/numeric.cuh"
#include "core/check.h"

#include <math_constants.h>

namespace tela::attn::compat {
namespace {

using General = cutlass::gemm::kernel::H3FMHA<cutlass::half_t, cutlass::arch::Sm70, true, 64, 64, 128>;
using QK = General::MM0;
using PV = General::MM1;
using Storage = cutlass::gemm::kernel::H3FMHAKernel<QK, PV, cutlass::half_t, float, float, float, true,
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::SharedStorage;
using QueryIterator = QK::AccumLambdaIterator;
using ValueIterator = DefaultMmaAccumLambdaIterator<
    PV::Mma::Operator::IteratorC, float, 32>::Iterator;

template<bool diagnostics>
__device__ void softmax(QK::Mma::FragmentC& score, PV::Mma::FragmentC& output,
                       Storage& shared, float* probability_error, cutlass::MatrixCoord tile) {
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  auto offset = QueryIterator::get_lane_offset(lane, warp, tile);
  float value = 0;
  QueryIterator::iterateRows(offset, [&](int) { value = -CUDART_INF_F; },
      [&](int, int, int i) { value = fmaxf(value, score[i]); }, [&](int row) {
        if (QueryIterator::reduceSameRow(lane, value, [](float a, float b) { return fmaxf(a, b); }))
          shared.addition_storage[row + 64 * tile.column()] = value;
      });
  __syncthreads();
  if (tid < 64) {
    const float old = shared.mi[tid];
    float peak = old;
    for (int i = 0; i < QK::MmaCore::WarpCount::kN; ++i)
      peak = fmaxf(peak, shared.addition_storage[tid + 64 * i]);
    shared.mi[tid] = peak;
    shared.out_rescale[tid] = old == -CUDART_INF_F ? 0.f : expf(old - peak);
    shared.s_prime[tid] *= shared.out_rescale[tid];
    if constexpr (diagnostics) probability_error[tid] *= shared.out_rescale[tid];
  }
  __syncthreads();
  auto output_offset = ValueIterator::get_lane_offset(lane, warp, tile);
  ValueIterator::iterateRows(output_offset, [&](int row) { value = shared.out_rescale[row]; },
      [&](int, int, int i) { output[i] *= value; }, [&](int) {});
  static_assert(QK::Mma::FragmentC::kElements <= 64);
  std::uint64_t nonlinear = 0;
  QueryIterator::iterateRows(offset, [&](int row) { value = shared.mi[row]; },
      [&](int, int, int i) {
        const float delta = score[i] - value;
        score[i] = value == -CUDART_INF_F ? 0.f : expf(delta);
        if constexpr (diagnostics)
          if (isfinite(delta) && delta != 0 && score[i] > 0) nonlinear |= std::uint64_t(1) << i;
      }, [&](int) {});
  QueryIterator::iterateRows(offset, [&](int) { value = 0.f; },
      [&](int, int, int i) { value += score[i]; }, [&](int row) {
        if (QueryIterator::reduceSameRow(lane, value, [](float a, float b) { return a + b; }))
          shared.addition_storage[row + 64 * tile.column()] = value;
      });
  __syncthreads();
  if (tid < 64)
    for (int i = 0; i < QK::MmaCore::WarpCount::kN; ++i)
      shared.s_prime[tid] += shared.addition_storage[tid + 64 * i];
  __syncthreads();
  if constexpr (diagnostics) {
    QueryIterator::iterateRows(offset, [&](int) { value = 0.f; },
        [&](int, int, int i) {
          value += fabsf(score[i] - float(cutlass::half_t(score[i]))) +
              ((nonlinear & (std::uint64_t(1) << i)) ? score[i] * 0x1p-22f : 0.f);
        }, [&](int row) {
          if (QueryIterator::reduceSameRow(lane, value, [](float a, float b) { return a + b; }))
            shared.addition_storage[row + 64 * tile.column()] = value;
        });
    __syncthreads();
    if (tid < 64)
      for (int i = 0; i < QK::MmaCore::WarpCount::kN; ++i)
        probability_error[tid] += shared.addition_storage[tid + 64 * i];
    __syncthreads();
  }
}

__global__ __launch_bounds__(128, 1) void full(Kernel::DirectParams params, float* __restrict__ lse,
                                             const unsigned* admission, const unsigned* scaled) {
  if (*admission || *scaled) return;
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<Kernel::SharedStorage*>(storage);
  full_attention(params, lse, shared);
}

__global__ __launch_bounds__(128, 1) void mixed_full(Kernel::DirectParams params, float* __restrict__ lse,
    const unsigned* admission, const unsigned* query_scaled, const unsigned* key_scaled, const unsigned* any_scaled) {
  if (*admission || !*any_scaled || query_scaled[blockIdx.y] || key_scaled[blockIdx.y]) return;
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<Kernel::SharedStorage*>(storage);
  full_attention(params, lse, shared);
}

template<bool diagnostics>
__global__ __launch_bounds__(128, 1) void semantic(Execution e, Segment segment, int prefix, int prefix_rows, bool causal) {
  const int head = blockIdx.y % e.shape.heads, batch = blockIdx.y / e.shape.heads;
  const bool fast_head = e.fast && !scaled(e, batch, head);
  const bool diagnose = diagnostics && (scale_summary(e)[0] || scale_summary(e)[1]);
  if (__syncthreads_or(*e.admission || (fast_head && !diagnose))) return;
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<Storage*>(storage);
  __shared__ float probability_error[64];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int kv_head = head / (e.shape.heads / e.shape.kv_heads);
  const int q_begin = segment.query_begin + int(blockIdx.x) * 64;
  const int queries = min(64, segment.query_end - q_begin);
  const auto q_offset = (std::int64_t(batch) * e.shape.queries + q_begin) * e.shape.heads * 128 + head * 128;
  const int q_stride = e.shape.heads * 128, k_stride = e.shape.kv_heads * 128;
  const cutlass::MatrixCoord tile{warp % QK::Mma::WarpCount::kM, warp / QK::Mma::WarpCount::kM};
  if (tid < 64) { shared.mi[tid] = -CUDART_INF_F; shared.s_prime[tid] = 0.f; probability_error[tid] = 0.f; }
  __syncthreads();
  PV::Mma::FragmentC output;
  output.clear();
  for (int source = 0; source < 2; ++source) {
    const int begin = source ? segment.key_begin : prefix;
    const int end = source ? segment.key_end : prefix + prefix_rows;
    for (int first = begin; first < end; first += 64) {
      const int keys = min(64, end - first);
      const auto k_offset = (std::int64_t(batch) * e.keys + first) * k_stride + kv_head * 128;
      __syncthreads();
      QK::IteratorA q(QK::IteratorA::Params(QK::MmaCore::LayoutA(q_stride)),
          reinterpret_cast<cutlass::half_t*>(e.memory.half_q) + q_offset, {queries, 128}, tid, {0, 0});
      QK::IteratorB k(QK::IteratorB::Params(QK::MmaCore::LayoutB(k_stride)),
          reinterpret_cast<cutlass::half_t*>(e.memory.half_k) + k_offset, {128, keys}, tid, {0, 0});
      QK::Mma mma(shared.mm0, tid, warp, lane);
      QK::Mma::FragmentC score;
      score.clear();
      mma((128 + QK::Mma::Shape::kK - 1) / QK::Mma::Shape::kK, score, q, k, score);
      __syncthreads();
      auto offset = QueryIterator::get_lane_offset(lane, warp, tile);
      QueryIterator::iterateRows(offset, [&](int) {}, [&](int row, int col, int i) {
        const int query = q_begin + row, key = first + col;
        const auto q_item = (std::size_t(batch) * e.shape.queries + query) * e.shape.heads + head;
        const auto k_item = (std::size_t(batch) * e.keys + key) * e.shape.kv_heads + kv_head;
        const bool visible = row < queries && col < keys && e.memory.active_q[std::size_t(batch) * e.shape.queries + query] &&
            (e.memory.active_k[std::size_t(batch) * e.keys + key] & 2) &&
            (!source || !causal || std::int64_t(key - segment.key_begin) <= std::int64_t(query - segment.query_begin) + segment.causal_offset);
        if (visible) {
          int scale_e = 0;
          const float mantissa = frexpf(e.scale, &scale_e);
          float value = ldexpf(score[i] * mantissa, e.memory.qe[q_item] + e.memory.ke[k_item] + scale_e);
          value += e.memory.bias[std::size_t(batch) * e.keys + key];
          if (!isfinite(value)) atomicOr(e.admission, unsigned(arithmetic_overflow));
          score[i] = value;
        } else score[i] = -CUDART_INF_F;
      }, [&](int) {});
      softmax<diagnostics>(score, output, shared, probability_error, tile);
      QK::B2bGemm::accumToSmem(shared.after_mm0.si, score, lane, tile);
      __syncthreads();
      PV::Mma::IteratorB v(PV::Mma::IteratorB::Params(PV::LayoutB(k_stride)),
          reinterpret_cast<cutlass::half_t*>(e.memory.half_v) + k_offset, {keys, 128}, tid, {0, 0});
      PV::Mma pv(shared.after_mm0.si.accum_ref(), shared.after_mm0.mm1.operand_B_ref(), tid, warp, lane);
      pv.set_prologue_done(false);
      pv((keys + PV::Mma::Shape::kK - 1) / PV::Mma::Shape::kK, output, v, output);
      __syncthreads();
    }
  }
  auto offset = ValueIterator::get_lane_offset(lane, warp, tile);
  ValueIterator::iterateRows(offset, [&](int) {}, [&](int row, int col, int i) {
    if (row < queries && col < 128) {
      const float sum = shared.s_prime[row];
      const float value = sum == 0.f ? 0.f : ldexpf(output[i] / sum, e.memory.ve[batch * e.shape.kv_heads + kv_head]);
      if (!isfinite(value)) atomicOr(e.admission, unsigned(arithmetic_overflow));
      if (!fast_head) e.memory.out[q_offset + row * std::int64_t(q_stride) + col] = value;
    }
  }, [&](int) {});
  if (tid < queries) {
    const auto at = (std::size_t(batch) * e.shape.heads + head) * e.shape.queries + q_begin + tid;
    if (!fast_head) e.lse[at] = shared.s_prime[tid] == 0.f ? -CUDART_INF_F : shared.mi[tid] + logf(shared.s_prime[tid]);
    if constexpr (diagnostics)
      if (shared.s_prime[tid] > 0 && double(probability_error[tid]) / shared.s_prime[tid] * e.memory.v_peak[batch * e.shape.kv_heads + kv_head] > .01)
        quality(e, precision_loss);
  }
}

}

void configure() {
  CUDA_CHECK(cudaFuncSetAttribute(full, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  CUDA_CHECK(cudaFuncSetAttribute(mixed_full, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  CUDA_CHECK(cudaFuncSetAttribute(semantic<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  CUDA_CHECK(cudaFuncSetAttribute(semantic<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}

void dispatch(Execution e, Segment segment, int prefix, int prefix_rows, bool causal, cudaStream_t stream) {
  if (segment.query_begin == segment.query_end) return;
  const dim3 grid((segment.query_end - segment.query_begin + 63) / 64, e.shape.batches * e.shape.heads);
  if (e.fast) {
    Kernel::DirectParams params{reinterpret_cast<cutlass::half_t*>(e.memory.half_q),
        reinterpret_cast<cutlass::half_t*>(e.memory.half_k), reinterpret_cast<cutlass::half_t*>(e.memory.half_v),
        e.memory.out, e.shape.queries, e.shape.keys, e.shape.heads, e.scale};
    const auto* any_scaled = e.memory.scaled + e.shape.batches * (e.shape.heads + e.shape.kv_heads);
    full<<<grid, 128, sizeof(Kernel::SharedStorage), stream>>>(params, e.lse, e.admission, any_scaled);
    CUDA_CHECK(cudaGetLastError());
    mixed_full<<<grid, 128, sizeof(Kernel::SharedStorage), stream>>>(params, e.lse, e.admission,
        e.memory.scaled, e.memory.scaled + e.shape.batches * e.shape.heads, any_scaled);
    CUDA_CHECK(cudaGetLastError());
  }
  if (e.policy == NumericPolicy::normal)
    semantic<false><<<grid, 128, sizeof(Storage), stream>>>(e, segment, prefix, prefix_rows, causal);
  else semantic<true><<<grid, 128, sizeof(Storage), stream>>>(e, segment, prefix, prefix_rows, causal);
  CUDA_CHECK(cudaGetLastError());
}

}
