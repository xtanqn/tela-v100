// CUDA port of routing.py — see solattn_route.h.
#include "solattn_route.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

namespace solattn {
namespace {

constexpr int kBlock = 64;
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kThreads = 128;

// ---- 1. pooled block means -------------------------------------------------
// One block per (query block, head). Each thread walks a strided slice of D.
// The tail block (< kBlock rows) divides by its real row count, matching
// routing.py's "valid mean" branch.
__global__ void pool_blocks_kernel(const __half* __restrict__ src, int S, int H, int D, int n_blocks,
                                   float* __restrict__ dst) {
  const int nb = blockIdx.x, h = blockIdx.y;
  if (nb >= n_blocks) return;
  const int row0 = nb * kBlock;
  const int rows = (row0 + kBlock <= S) ? kBlock : (S - row0);
  if (rows <= 0) return;
  const float inv = 1.f / float(rows);
  float* out = dst + (std::size_t(nb) * H + h) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.f;
    for (int r = 0; r < rows; ++r) acc += __half2float(src[(std::size_t(row0 + r) * H + h) * D + d]);
    out[d] = acc * inv;
  }
}

// ---- 2. diag threshold -----------------------------------------------------
// kc_mean/kc_var are over the key-block axis; th[q,h] = (qc·kc_mean + tau*sqrt(qc²·kc_var)) * ls.
__global__ void kc_stats_kernel(const float* __restrict__ kc, int NB, int H, int D,
                                float* __restrict__ kc_mean, float* __restrict__ kc_var) {
  const int h = blockIdx.x, d = threadIdx.x;
  if (h >= H || d >= D) return;
  float s = 0.f, s2 = 0.f;
  for (int j = 0; j < NB; ++j) {
    const float v = kc[(std::size_t(j) * H + h) * D + d];
    s += v;
    s2 += v * v;
  }
  const float mean = s / float(NB);
  kc_mean[std::size_t(h) * D + d] = mean;
  kc_var[std::size_t(h) * D + d] = fmaxf(s2 / float(NB) - mean * mean, 0.f);
}

__global__ void threshold_kernel(const float* __restrict__ qc, const float* __restrict__ kc_mean,
                                 const float* __restrict__ kc_var, int NQB, int H, int D, float tau, float ls,
                                 float* __restrict__ th) {
  const int qb = blockIdx.x, h = blockIdx.y;
  if (qb >= NQB || h >= H) return;
  const float* qrow = qc + (std::size_t(qb) * H + h) * D;
  const float* mrow = kc_mean + std::size_t(h) * D;
  const float* vrow = kc_var + std::size_t(h) * D;
  float mean = 0.f, var = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float qv = qrow[d];
    mean += qv * mrow[d];
    var += qv * qv * vrow[d];
  }
  __shared__ float sm[2][kThreads / 32];
  for (int off = 16; off > 0; off >>= 1) {
    mean += __shfl_xor_sync(0xffffffffu, mean, off);
    var += __shfl_xor_sync(0xffffffffu, var, off);
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { sm[0][warp] = mean; sm[1][warp] = var; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = 0.f, v = 0.f;
    for (int i = 0; i < kThreads / 32; ++i) { m += sm[0][i]; v += sm[1][i]; }
    th[std::size_t(qb) * H + h] = m * ls + tau * sqrtf(fmaxf(v, 0.f) * ls * ls + 1e-6f);
  }
}

// ---- 3. scores + selection + CSR ------------------------------------------
// One block per (head, query block) so the CSR row index is the natural id.
// Row order: head outer, query block inner — matches the kernel's
// (bidb*h + bidh)*NUM_ROWS + m_block.
__global__ void dense_csr_kernel(int rows, int nb, int nnz_s, int* __restrict__ block_count,
                              int* __restrict__ block_offset) {
  const int row = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (row >= rows) return;
  const int cnt = nb < nnz_s ? nb : nnz_s;
  block_count[row] = cnt;
  int* off = block_offset + std::size_t(row) * std::size_t(nnz_s);
  for (int j = 0; j < cnt; ++j) off[j] = j * kBlock;
}

__global__ void route_csr_kernel(const float* __restrict__ qc, const float* __restrict__ kc,
                                 const float* __restrict__ th, int NQB, int NB, int H, int D, float ls,
                                 int neighbor, int sink_begin, int sink_end, int sink_tokens, int topk_k,
                                 int nnz_s, int* __restrict__ block_count, int* __restrict__ block_offset) {
  const int row = blockIdx.x;                 // = h * NQB + qb
  const int qb = row % NQB, h = row / NQB;
  if (h >= H) return;
  const float* qrow = qc + (std::size_t(qb) * H + h) * D;

  extern __shared__ float sdata[];
  float* scores = sdata;                      // [NB]
  const float thr = th[std::size_t(qb) * H + h];

  // Shared scratch: dots phase uses q[128]+tile[32][129] (padded stride 129
  // makes the per-row scalar reads bank-conflict free); topk phase reuses the
  // same bytes for the radix keys.
  __shared__ union {
    struct {
      float q[128];
      float tile[32][129];
    } dot;
    unsigned int keys[2048];
  } su;

  if (D == 128) {
    // Load qrow once, then stream kc rows in 32-row tiles with coalesced
    // float4 loads (the old per-thread krow walk was strided by H*D across
    // lanes). Each selected row is still accumulated strictly d=0..127 in
    // order so the fp32 scores match the previous kernel bit-for-bit.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int d = threadIdx.x; d < 128; d += blockDim.x) su.dot.q[d] = qrow[d];
    for (int j0 = 0; j0 < NB; j0 += 32) {
      for (int r = warp; r < 32; r += (kThreads / 32)) {
        const int j = j0 + r;
        if (j < NB) {
          const float* krow = kc + (std::size_t(j) * H + h) * D;
          const float4 v = *reinterpret_cast<const float4*>(krow + lane * 4);
          float* dst = su.dot.tile[r];
          dst[lane * 4 + 0] = v.x;
          dst[lane * 4 + 1] = v.y;
          dst[lane * 4 + 2] = v.z;
          dst[lane * 4 + 3] = v.w;
        }
      }
      __syncthreads();
      if (threadIdx.x < 32) {
        const int r = threadIdx.x;
        const int j = j0 + r;
        if (j < NB) {
          const float* kr = su.dot.tile[r];
          float acc = 0.f;
          for (int d = 0; d < 128; ++d) acc += su.dot.q[d] * kr[d];
          scores[j] = acc * ls;
        }
      }
      __syncthreads();
    }
  } else {
    for (int j = threadIdx.x; j < NB; j += blockDim.x) {
      const float* krow = kc + (std::size_t(j) * H + h) * D;
      float acc = 0.f;
      for (int d = 0; d < D; ++d) acc += qrow[d] * krow[d];
      scores[j] = acc * ls;
    }
    __syncthreads();
  }

  // Per-row floor: lower the threshold to the K-th largest score so at least
  // topk_k blocks survive. routing.py uses kthvalue(k = NB - topk_k + 1).
  float eff_thr = thr;
  if (topk_k > 0 && NB > topk_k) {
    unsigned int* s_keys = su.keys;
    __shared__ int warp_counts[kThreads / 32];
    __shared__ unsigned int s_key;
    __shared__ int s_prefix;
    const int n = NB < 2048 ? NB : 2048;
    const int target = NB - topk_k + 1;
    const int effective_target = target < n ? target : n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const unsigned int bits = __float_as_uint(scores[i]);
      s_keys[i] = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    }
    if (threadIdx.x == 0) { s_key = 0u; s_prefix = 0; }
    __syncthreads();

    for (int bit = 31; bit >= 0; --bit) {
      const unsigned int bit_mask = 1u << bit;
      const unsigned int higher_mask = bit == 31 ? 0u : (~0u << (bit + 1));
      const unsigned int key = s_key;
      int count0 = 0;
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if ((s_keys[i] & higher_mask) == (key & higher_mask) && !(s_keys[i] & bit_mask)) ++count0;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) count0 += __shfl_xor_sync(0xffffffffu, count0, off);
      const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
      if (lane == 0) warp_counts[warp] = count0;
      __syncthreads();
      if (warp == 0) {
        int total = lane < (kThreads / 32) ? warp_counts[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
        if (lane == 0 && s_prefix + total < effective_target) {
          s_key = s_key | bit_mask;
          s_prefix = s_prefix + total;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const unsigned int key = s_key;
      const unsigned int bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
      const float kth = __uint_as_float(bits);
      sdata[NB] = fminf(thr, kth);
    }
    __syncthreads();
    eff_thr = sdata[NB];
  }

  const int sink_blocks = (sink_tokens + kBlock - 1) / kBlock;
  // Compact selected columns into block_offset in ascending order, capped at nnz_s.
  if (threadIdx.x == 0) {
    int cnt = 0;
    for (int j = 0; j < NB && cnt < nnz_s; ++j) {
      bool sel = scores[j] >= eff_thr;
      if (!sel && neighbor > 0 && abs(j - qb) <= neighbor) sel = true;
      if (!sel && sink_end > sink_begin && j >= sink_begin && j < sink_end) sel = true;
      if (!sel && j < sink_blocks) sel = true;
      if (sel) block_offset[std::size_t(row) * nnz_s + cnt++] = j * kBlock;
    }
    block_count[row] = cnt;
  }
}

}  // namespace

std::size_t route_scratch_bytes(int S, int H, int D, int block) {
  const int n = route_num_blocks(S, block);
  // qc + kc (fp32), kc_mean + kc_var, threshold
  std::size_t bytes = std::size_t(n) * H * D * 2 * sizeof(float);
  bytes += std::size_t(H) * D * 2 * sizeof(float);
  bytes += std::size_t(n) * H * sizeof(float);
  // shared scores for the CSR kernel (NB + 1 floats per block, padded to 256B)
  bytes += std::size_t(H) * n * (((n + 1) * sizeof(float) + 255) & ~std::size_t(255));
  bytes += 16;  // alignment slack so kc is 16B-aligned for float4 loads
  return bytes;
}

void route_build(const RouteParams& p, const RouteOutputs& out, void* scratch, std::size_t scratch_bytes,
                 cudaStream_t stream, float* density_out) {
  const int S = p.S, H = p.H, D = p.D;
  const int NQB = route_num_blocks(S, kBlock), NB = NQB;
  const float scale = p.scale > 0.f ? p.scale : 1.f / std::sqrt(float(D));
  const float ls = scale * kLog2e;

  if (scratch_bytes < route_scratch_bytes(S, H, D, kBlock))
    throw std::invalid_argument("solattn::route_build: scratch too small");

  const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(scratch);
  char* base = static_cast<char*>(scratch) + ((16u - (raw_addr & 15u)) & 15u);
  float* qc = reinterpret_cast<float*>(base);
  base += std::size_t(NQB) * H * D * sizeof(float);
  float* kc = reinterpret_cast<float*>(base);
  base += std::size_t(NB) * H * D * sizeof(float);
  float* kc_mean = reinterpret_cast<float*>(base);
  base += std::size_t(H) * D * sizeof(float);
  float* kc_var = reinterpret_cast<float*>(base);
  base += std::size_t(H) * D * sizeof(float);
  float* th = reinterpret_cast<float*>(base);

  if (out.column_count != nullptr && p.S > 0 && p.H > 0) {
    cudaMemsetAsync(out.column_count, 0, std::size_t(H) * NQB * sizeof(int), stream);
  }
  static const bool rprof = std::getenv("TELA_ROUTE_PROFILE") != nullptr;
  cudaEvent_t ev[6]{};
  if (rprof) for (auto& e : ev) cudaEventCreate(&e);
  if (rprof) cudaEventRecord(ev[0], stream);
  const int nnz_s = out.nnz_s > 0 ? out.nnz_s : NB;
  if (p.dense) {
    const int rows = H * NQB;
    dense_csr_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(rows, NB, nnz_s, out.block_count, out.block_offset);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("solattn::route_build: ") + cudaGetErrorString(err));
    if (density_out) *density_out = 1.f;
    return;
  }
  const dim3 pool_grid(NQB, H);
  pool_blocks_kernel<<<pool_grid, kThreads, 0, stream>>>(p.q, S, H, D, NQB, qc);
  if (rprof) cudaEventRecord(ev[1], stream);
  pool_blocks_kernel<<<pool_grid, kThreads, 0, stream>>>(p.k, S, H, D, NB, kc);
  if (rprof) cudaEventRecord(ev[2], stream);
  kc_stats_kernel<<<H, D, 0, stream>>>(kc, NB, H, D, kc_mean, kc_var);
  if (rprof) cudaEventRecord(ev[3], stream);
  threshold_kernel<<<dim3(NQB, H), kThreads, 0, stream>>>(qc, kc_mean, kc_var, NQB, H, D, p.tau, ls, th);
  if (rprof) cudaEventRecord(ev[4], stream);

  const std::size_t smem = ((std::size_t(NB) + 1) * sizeof(float) + 255) & ~std::size_t(255);
  route_csr_kernel<<<H * NQB, kThreads, smem, stream>>>(
      qc, kc, th, NQB, NB, H, D, ls, p.neighbor, p.sink_block_begin, p.sink_block_end, p.sink_tokens, p.topk_k,
      nnz_s, out.block_count, out.block_offset);
  if (rprof) {
    cudaEventRecord(ev[5], stream);
    cudaEventSynchronize(ev[5]);
    float t[5];
    for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&t[i], ev[i], ev[i + 1]);
    std::printf("[route-prof] poolQ=%.3f poolK=%.3f stats=%.3f thr=%.3f csr=%.3f ms\n", t[0], t[1], t[2], t[3], t[4]);
    std::fflush(stdout);
    for (auto& e : ev) cudaEventDestroy(e);
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("solattn::route_build: ") + cudaGetErrorString(err));

  if (density_out) {
    // Density is only requested for diagnostics; keep it off the hot path by
    // reading the counts back asynchronously into a caller-owned buffer is not
    // possible here, so report -1 and let the caller measure if it needs to.
    *density_out = -1.f;
  }
}

}  // namespace solattn
