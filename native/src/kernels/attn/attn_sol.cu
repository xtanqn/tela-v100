// Sol-Attn dispatch for the sm_70 sparse attention path.
//
// Sequence, all on the caller's stream:
//   1. prep_qkv   : bf16 qkv -> fp16 q/k/v with qk_norm + RoPE applied
//   2. route_build: block statistics -> diag threshold -> CSR block mask
//   3. mha_varlen_fwd_sparse: keep-or-drop attention over the selected blocks
//
// The route and the sparse kernel are compiled for sm_70 only and run native on
// Volta, so nothing here goes through the sm_75 translation layer.
#include "kernels/attn/attn.h"
#include "kernels/attn/sol/prep.h"

#include <cstdio>
#include <cstdlib>
#include "kernels/norm/norm.h"

#if defined(TELA_HAVE_SOLATTN)
#include "solattn_route.h"
#include "solattn_sparse.h"
#endif

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::attn {

bool sol_available() noexcept {
#if defined(TELA_HAVE_SOLATTN)
  return true;
#else
  return false;
#endif
}

namespace {

#if defined(TELA_HAVE_SOLATTN)

struct SolAttnProfile {
  enum Slot { kPrep = 0, kRoute, kMha, kOut, kSlots };
  bool enabled = false;
  cudaEvent_t marks[kSlots + 1]{};
  std::size_t calls = 0;
  float ms[kSlots]{};

  SolAttnProfile() {
    const char* value = std::getenv("TELA_ATTN_PROFILE");
    enabled = value && *value;
    if (!enabled) return;
    for (cudaEvent_t& event : marks) cudaEventCreate(&event);
  }
  ~SolAttnProfile() {
    if (!enabled) return;
    for (cudaEvent_t event : marks)
      if (event) cudaEventDestroy(event);
    std::printf("[attn-phase] prep=%.2fms route_build=%.2fms mha=%.2fms out=%.2fms calls=%zu\n",
                ms[kPrep] / 1000.f, ms[kRoute] / 1000.f, ms[kMha] / 1000.f, ms[kOut] / 1000.f, calls);
    std::fflush(stdout);
  }
  void begin(cudaStream_t stream) {
    if (enabled) cudaEventRecord(marks[0], stream);
  }
  void end(int slot, cudaStream_t stream) {
    if (!enabled) return;
    cudaEventRecord(marks[slot + 1], stream);
    float elapsed = 0.f;
    cudaEventSynchronize(marks[slot + 1]);
    cudaEventElapsedTime(&elapsed, marks[slot], marks[slot + 1]);
    ms[slot] += elapsed;
    if (slot == kOut) ++calls;
  }
};

SolAttnProfile& sol_attn_profile() {
  static SolAttnProfile profile;
  return profile;
}

// Bytes the three stages need: fp16 q/k/v, the router's pooled means and
// threshold, the CSR mask, and the sparse kernel's softmax_lse.
std::size_t sol_stage_bytes(int rows, int heads) {
  const std::size_t width = std::size_t(rows) * heads * head_dim;
  const int nb = solattn::route_num_blocks(rows);
  std::size_t bytes = 3 * width * sizeof(__half);                    // q, k, v
  bytes += solattn::route_scratch_bytes(rows, heads, head_dim);      // pooled + threshold
  bytes += std::size_t(heads) * nb * sizeof(int);                    // block_count
  bytes += std::size_t(heads) * nb * nb * sizeof(int);               // block_offset
  bytes += std::size_t(heads) * nb * 2 * sizeof(int);                // column_count/index
  bytes += std::size_t(heads) * rows * sizeof(float);                // softmax_lse
  bytes += width * sizeof(__half);                                    // fp16 output before conversion
  return bytes;
}

void attend_sol(const Args& args, const Plan& plan, cudaStream_t stream) {
  const int rows = args.rows, heads = args.heads;
  if (args.qkv == nullptr) throw std::runtime_error("sol: needs packed qkv");
  if (args.kv_rows > 0 && args.kv_rows != rows)
    throw std::runtime_error("sol: the sparse kernel needs kv_rows == rows");
  const int nb = solattn::route_num_blocks(rows);
  const std::size_t width = std::size_t(rows) * heads * head_dim;

  char* base = static_cast<char*>(args.workspace);
  __half* q = reinterpret_cast<__half*>(base);
  base += width * sizeof(__half);
  __half* k = reinterpret_cast<__half*>(base);
  base += width * sizeof(__half);
  __half* v = reinterpret_cast<__half*>(base);
  base += width * sizeof(__half);
  __half* out_fp16 = reinterpret_cast<__half*>(base);
  base += width * sizeof(__half);
  int* block_count = reinterpret_cast<int*>(base);
  base += std::size_t(heads) * nb * sizeof(int);
  int* block_offset = reinterpret_cast<int*>(base);
  base += std::size_t(heads) * nb * nb * sizeof(int);
  int* column_count = reinterpret_cast<int*>(base);
  base += std::size_t(heads) * nb * sizeof(int);
  int* column_index = reinterpret_cast<int*>(base);
  base += std::size_t(heads) * nb * sizeof(int);
  float* lse = reinterpret_cast<float*>(base);
  base += std::size_t(heads) * rows * sizeof(float);
  int* dcu = reinterpret_cast<int*>(base);
  base += 2 * sizeof(int);
  void* route_scratch = base;

  SolAttnProfile& profile = sol_attn_profile();
  profile.begin(stream);
  if (args.qkv_fp16)
    sol::prep_qkv_h(reinterpret_cast<const __half*>(args.qkv), rows, heads, args.q_norm, args.k_norm, args.rope,
                    args.eps, q, k, v, stream);
  else
    sol::prep_qkv(args.qkv, rows, heads, args.q_norm, args.k_norm, args.rope, args.eps, q, k, v, stream);
  profile.end(SolAttnProfile::kPrep, stream);
  const bool fp16safe_dbg = std::getenv("TELA_FP16SAFE_DEBUG") != nullptr;
  static int fp16_dbg_calls = 0;
  const bool fp16_dbg_full = fp16safe_dbg && args.qkv_fp16 && fp16_dbg_calls++ == 0;
  auto dbg_scan = [&](const char* tag, const __half* ptr, std::size_t count) {
    if (!fp16_dbg_full) return;
    cudaStreamSynchronize(stream);
    std::vector<__half> buf(count);
    cudaMemcpy(buf.data(), ptr, count * sizeof(__half), cudaMemcpyDeviceToHost);
    std::size_t bad = 0;
    float mx = 0.f;
    std::size_t first_bad = count;
    for (std::size_t i = 0; i < count; ++i) {
      const float f = __half2float(buf[i]);
      if (!std::isfinite(f)) {
        if (first_bad == count) first_bad = i;
        ++bad;
      } else {
        mx = std::max(mx, std::fabs(f));
      }
    }
    const std::size_t row_len = std::size_t(heads) * head_dim;
    std::printf("[attn-sol-dbg] rows=%d qkv_fp16=%d out_fp16=%d %s bad=%zu max=%.2f first_bad=%zu(row=%zu col=%zu)\n",
                rows, int(args.qkv_fp16), int(args.out_fp16), tag, bad, mx, first_bad, first_bad / row_len,
                first_bad % row_len);
    std::fflush(stdout);
  };
  dbg_scan("after_prep_q", q, width);
  dbg_scan("after_prep_k", k, width);
  dbg_scan("after_prep_v", v, width);

  solattn::RouteParams rp;
  rp.q = q;
  rp.k = k;
  rp.S = rows;
  rp.H = heads;
  rp.D = head_dim;
  rp.tau = plan.sol.tau;
  rp.neighbor = plan.sol.neighbor;
  rp.sink_block_begin = plan.sol.sink_block_begin;
  rp.sink_block_end = plan.sol.sink_block_end;
  rp.sink_tokens = plan.sol.sink_tokens;
  rp.topk_k = plan.sol.topk_k;
  rp.dense = plan.sol.dense;
  solattn::RouteOutputs ro;
  ro.block_count = block_count;
  ro.block_offset = block_offset;
  ro.column_count = column_count;
  ro.column_index = column_index;
  ro.num_rows = nb;
  ro.nnz_s = nb;
  ro.nnz_v = 1;
  solattn::route_build(rp, ro, route_scratch, solattn::route_scratch_bytes(rows, heads, head_dim), stream);
  profile.end(SolAttnProfile::kRoute, stream);

  static int csr_dump_calls = 0;
  if (std::getenv("TELA_ROUTE_DUMP") && rows >= 8192 && csr_dump_calls < 2) {
    cudaStreamSynchronize(stream);
    std::vector<int> counts(std::size_t(heads) * nb);
    std::vector<int> offsets(std::size_t(heads) * nb * nb);
    cudaMemcpy(counts.data(), block_count, counts.size() * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(offsets.data(), block_offset, offsets.size() * sizeof(int), cudaMemcpyDeviceToHost);
    char name[64];
    const char* prefix = std::getenv("TELA_ROUTE_DUMP_PREFIX");
    std::snprintf(name, sizeof(name), "%s%02d.txt", prefix ? prefix : "route_csr_", csr_dump_calls);
    FILE* f = std::fopen(name, "w");
    if (f) {
      std::fprintf(f, "rows %d heads %d nb %d nnz_s %d\n", rows, heads, nb, nb);
      for (int h = 0; h < heads; ++h) {
        for (int qb = 0; qb < nb; ++qb) {
          const std::size_t row = std::size_t(h) * nb + qb;
          std::fprintf(f, "%d %d %d", h, qb, counts[row]);
          for (int k = 0; k < counts[row]; ++k)
            std::fprintf(f, " %d", offsets[row * nb + k]);
          std::fprintf(f, "\n");
        }
      }
      std::fclose(f);
    }
    ++csr_dump_calls;
  }

  // cu_seqlens for a single sequence spanning all rows.
  int cu[2] = {0, rows};
  if (cudaMemcpyAsync(dcu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream) != cudaSuccess)
    throw std::runtime_error("sol: cu_seqlens upload failed");

  // The sparse kernel writes fp16; the caller expects bf16. It writes into the
  // fp16 scratch above, which is then converted in place into out.
  solattn::mha_varlen_fwd_sparse(q, k, v, out_fp16, lse, dcu, dcu,
                                 block_count, block_offset, column_count, column_index,
                                 1, heads, rows, rows, rows, rows, nb, nb, 1,
                                 1.f / std::sqrt(float(head_dim)), stream);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("sol: ") + cudaGetErrorString(err));
  profile.end(SolAttnProfile::kMha, stream);
  if (args.qkv_fp16) dbg_scan("after_mha_out", out_fp16, width);

  if (cudaMemcpyAsync(args.out, out_fp16, width * sizeof(__half), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
    throw std::runtime_error("sol: output copy failed");
  if (!args.out_fp16) norm::f16_to_bf16_inplace(args.out, width, stream);
  profile.end(SolAttnProfile::kOut, stream);
}

#endif  // TELA_HAVE_SOLATTN

}  // namespace

std::size_t sol_workspace_bytes(int rows, int heads) {
#if defined(TELA_HAVE_SOLATTN)
  return sol_stage_bytes(rows, heads) + 2 * sizeof(int);
#else
  (void)rows;
  (void)heads;
  return 0;
#endif
}

void attend_sol_dispatch(const Args& args, const Plan& plan, cudaStream_t stream) {
#if defined(TELA_HAVE_SOLATTN)
  if (args.workspace == nullptr || args.workspace_bytes < sol_workspace_bytes(args.rows, args.heads))
    throw std::runtime_error("sol: workspace smaller than sol_workspace_bytes()");
  attend_sol(args, plan, stream);
#else
  (void)args;
  (void)plan;
  (void)stream;
  throw std::runtime_error("sol: this build has no Sol-Attn kernels (configure with -DTELA_SOLATTN=ON)");
#endif
}

}  // namespace tela::attn
