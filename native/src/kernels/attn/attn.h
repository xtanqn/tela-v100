#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace tela::attn {

inline constexpr int tile = 64;

enum class Path : std::uint8_t {
  mma_int8_f16,
  mma_fp8,
  mma_int8,
  mma_fp4,
  sol,
};
inline constexpr std::pair<std::string_view, Path> path_names[] = {
    {"mma_int8_f16", Path::mma_int8_f16},
    {"mma_fp8", Path::mma_fp8},
    {"mma_int8", Path::mma_int8},
    {"mma_fp4", Path::mma_fp4},
    {"sol", Path::sol}};

enum class Keys : std::uint8_t {
  all,
  routed,
  listed,
};

enum class Reuse : std::uint8_t {
  none,
  store,
  load,
};

struct Rows {
  int active_rows = 0;
  Reuse reuse = Reuse::none;
};

// Sol-Attn routing knobs. The route runs inside attend() on the sm_70 kernels,
// so the caller only supplies the tuning parameters and scratch.
struct SolRoute {
  float tau = 0.75f;
  int neighbor = 1;
  int sink_block_begin = 0, sink_block_end = 0;
  int sink_tokens = 1024;
  int topk_k = 32;
  bool dense = false;  // full attention (dense block or outside sparse sampling window)
};

struct Plan {
  Keys keys = Keys::all;
  const std::int32_t* order = nullptr;
  const std::int32_t* inverse = nullptr;
  int sparse_rows = 0;
  float topk = 0, tau = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
  std::int32_t* tile_offsets = nullptr;
  std::int32_t* tile_keys = nullptr;
  Rows rows;
  SolRoute sol;
};

struct Device {
  int sms = 0;
  std::size_t smem_per_sm = 0;
  std::size_t l2 = 0;
};

struct Args {
  const __nv_bfloat16* qkv = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0;
  int rows = 0, heads = 0;
  Device device;
  Path path;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  __nv_bfloat16* out = nullptr;
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long q_row_stride = 0, kv_row_stride = 0;
  int kv_rows = 0;
  // FP16Safe path: qkv is already fp16 (no bf16 round-trip) and out is written
  // as fp16 instead of bf16.
  bool qkv_fp16 = false;
  bool out_fp16 = false;
};

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows = 0);

void attend(const Args& args, const Plan& plan, cudaStream_t stream);

// True when the build has the sm_70 Sol-Attn kernels linked in (TELA_SOLATTN).
bool sol_available() noexcept;

// Workspace the Sol path needs for prep + route + sparse kernel.
std::size_t sol_workspace_bytes(int rows, int heads);

void attend_sol_dispatch(const Args& args, const Plan& plan, cudaStream_t stream);

}
