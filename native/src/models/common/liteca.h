#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/ring.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace tela::liteca {

inline constexpr int k_max_rank = 8;
inline constexpr int k_max_history = 2;
inline constexpr int k_max_modalities = 4;
inline constexpr int k_default_rank = 3;
inline constexpr int k_min_steps = 10;
inline constexpr int k_max_ttc_rows_per_mod = 256;
inline constexpr float k_active_module_tol = 1e-5f;

struct Schedule {
  int warmup = 8;
  int refresh = 5;
  int k_rank = k_default_rank;
};

Schedule default_schedule(int steps) noexcept;
bool is_anchor_step(int step, int steps, const Schedule& sched) noexcept;

struct ModalitySlice {
  int begin = 0;
  int end = 0;
  int mod = 0;
};

struct ModalityLayout {
  ModalitySlice slices[k_max_modalities]{};
  int count = 0;
  int num_modalities = 1;
};

enum class HeadNorm : std::uint8_t { rms, layer };

struct HeadSpec {
  HeadNorm norm = HeadNorm::rms;
  const __nv_bfloat16* norm_w = nullptr;
  const float* scale = nullptr;
  float eps = 1e-6f;
  const __nv_bfloat16* head_w = nullptr;
  int out_dim = 0;
  int row_begin = 0;
  int row_count = 0;
};

struct Config {
  int num_modules = 0;
  int num_modalities = 1;
  int hidden = 0;
  int steps = 0;
  int branches = 1;
  int max_out_dim = 0;
  Schedule schedule{};
  bool host_history = false;
};

struct SymmetricEigen {
  std::vector<double> values;
  std::vector<double> vectors;
};

SymmetricEigen jacobi_eigen_symmetric(std::vector<double> a, int n);

struct GramFactor {
  int steps = 0;
  int k_rank = 0;
  int live_rank = 0;
  std::vector<double> alpha;
  std::vector<double> proj;
};

GramFactor factor_gram_basis(std::vector<double> gram, int steps, int k_rank);

struct Basis {
  int steps = 0;
  int feature_dim = 0;
  int k_rank = 0;
  int live_rank = 0;
  std::vector<double> alpha;
  std::vector<float> weights;
  std::vector<__nv_bfloat16> weights_bf16;
  std::vector<std::uint8_t> active_modules;
};

Basis build_basis(std::span<const float> gates, int steps, int feature_dim, int k_rank, int num_modules = 0,
                  float active_tol = k_active_module_tol);

std::vector<std::uint8_t> compute_active_modules(std::span<const __nv_bfloat16> weights_bf16, int num_modules,
                                                 int k_rank, int num_modalities, int hidden,
                                                 float active_tol = k_active_module_tol);

struct BoxRidgeOptions {
  double ridge = 0.1;
  double lo = -5.0;
  double hi = 5.0;
  int max_iter = 10000;
  double tol = 1e-10;
};

struct BoxRidgeResult {
  std::array<double, k_max_rank> coeffs{};
  int k_rank = 0;
  double kkt_residual = 0.0;
  int iterations = 0;
  bool converged = false;
};

std::vector<double> unpack_upper_gram(std::span<const double> upper, int k_rank);

BoxRidgeResult solve_box_ridge(std::span<const double> gram, std::span<const double> rhs, int k_rank,
                               const BoxRidgeOptions& opts = {});

std::array<double, k_max_history> forecast_weights(std::span<const int> anchor_steps, int query_step);

struct ForecastScalars {
  std::array<float, k_max_history> a{};
  std::array<std::array<float, k_max_rank>, k_max_history> b{};
  int history = 0;
  int k_rank = 0;
};

ForecastScalars forecast_scalars(std::span<const int> anchor_steps, int query_step, std::span<const double> alpha,
                                 int k_rank, std::span<const double> coeffs);

struct Footprint {
  std::size_t basis_bytes = 0;
  std::size_t active_bytes = 0;
  std::size_t ttc_bytes = 0;
  std::size_t history_bytes = 0;
  bool host_history = false;

  std::size_t vram_bytes() const noexcept {
    return basis_bytes + active_bytes + ttc_bytes + (host_history ? 0 : history_bytes);
  }
  std::size_t host_bytes() const noexcept { return host_history ? history_bytes : 0; }
};

Footprint measure_footprint(const Config& cfg, int m_tokens) noexcept;

std::vector<std::int32_t> sample_even_rows(int begin, int count, int max_samples);

struct SkipArgs {
  const __nv_bfloat16* res[k_max_history] = {};
  const __nv_bfloat16* banks[k_max_history] = {};
  float a[k_max_history] = {};
  float b[k_max_history][k_max_rank] = {};
  int history = 0;
  int k_rank = 0;
};

void accum_banks_f32(const __nv_bfloat16* y, const __nv_bfloat16* w_mod, float* accum_banks, int m_tokens,
                     const ModalityLayout& mod_layout, int hidden, int k_rank, cudaStream_t stream);

// FP16Fast path: accumulate module banks directly from an fp16 output buffer.
// y holds `rows` rows in layout space starting at row_begin; values are scaled by `scale`
// to the real-domain activation expected by the bf16 basis weights.
void accum_banks_f16_scaled(const __half* y, float scale, const __nv_bfloat16* w_mod, float* accum_banks,
                            int row_begin, int rows, int va_begin, int m_tokens, const ModalityLayout& mod_layout,
                            int hidden, int k_rank, cudaStream_t stream);

void residual_diff_bf16(const __nv_bfloat16* h_out, const __nv_bfloat16* h_in, __nv_bfloat16* res_out,
                        std::size_t elems, cudaStream_t stream);

void reconstruct_skip_bf16(const __nv_bfloat16* h_in, const SkipArgs& args, __nv_bfloat16* h_out, std::size_t elems,
                           cudaStream_t stream);

void axpy_bf16_to_f32(const __nv_bfloat16* x, float alpha, float* y, std::size_t elems, cudaStream_t stream);

void gather_rows_bf16_to_f32(const __nv_bfloat16* src, const std::int32_t* row_idx, float* dst, int n_rows, int hidden,
                             cudaStream_t stream);

void gather_linear_bf16_to_f32(const __nv_bfloat16* const* srcs, const float* weights, int n_srcs,
                               const std::int32_t* row_idx, float* dst, int n_rows, int hidden, cudaStream_t stream);

void combine_host_target_f32(const float* h_full_s, const __nv_bfloat16* h_in, const std::int32_t* row_idx,
                             float* target_in_out, int n_rows, int hidden, cudaStream_t stream);

void norm_adaln_jvp_f32(HeadNorm norm, const float* h_s, float* v_in_out, const __nv_bfloat16* norm_weight,
                        const float* scale, float eps, int n_rows, int hidden, cudaStream_t stream);

void project_jvp_f32(const float* z_s, const __nv_bfloat16* head_weight, float* jvp_out, int n_rows, int hidden,
                     int out_dim, cudaStream_t stream);

void accum_jvp_gram_f64(const float* jvp_all, int n_elems, int k_rank, double* gram_out, double* rhs_out,
                        cudaStream_t stream);

struct HistorySlot {
  int step = -1;
  __nv_bfloat16* res = nullptr;
  __nv_bfloat16* banks = nullptr;
  gpu::Event copy_done;
  bool copy_busy = false;
};

class Cache {
 public:
  Cache() = default;
  ~Cache() noexcept;
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;
  Cache(Cache&&) = delete;
  Cache& operator=(Cache&&) = delete;

  void init(const Config& cfg, int m_tokens, const ModalityLayout& mod_layout, int live_rank,
            std::vector<double> alpha, std::span<const __nv_bfloat16> weights_bf16,
            std::vector<std::uint8_t> active_modules, int device, cudaStream_t stream);

  bool active() const noexcept { return active_; }
  const Config& config() const noexcept { return cfg_; }
  const ModalityLayout& modality_layout() const noexcept { return mod_layout_; }
  int m_tokens() const noexcept { return m_tokens_; }
  std::size_t vram_bytes() const noexcept { return arena_.capacity(); }
  std::size_t host_bytes() const noexcept { return host_history_pinned_ ? host_history_pinned_->size() : 0; }
  bool is_module_active(int module_idx) const noexcept;
  bool is_skip_step(int branch, int step) const noexcept;

  const __nv_bfloat16* module_weights_dev(int module_idx) const noexcept;
  float* accum_dev() noexcept { return accum_f32_; }
  std::uintptr_t w_ptr() const noexcept { return reinterpret_cast<std::uintptr_t>(w_dev_); }
  std::uintptr_t accum_ptr() const noexcept { return reinterpret_cast<std::uintptr_t>(accum_f32_); }
  std::uint64_t graph_hash() const noexcept { return graph_hash_; }

  void begin_anchor(const __nv_bfloat16* h_tokens, cudaStream_t stream);
  void record_module(int module_idx, const __nv_bfloat16* y_tokens, cudaStream_t stream);
  bool update_ttc(int branch, int step, const __nv_bfloat16* h_out_tokens, std::span<const HeadSpec> heads,
                  cudaStream_t stream);
  void commit_anchor(int branch, int step, const __nv_bfloat16* h_out_tokens, cudaStream_t stream);
  void reconstruct_skip(int branch, int step, __nv_bfloat16* h_tokens, cudaStream_t stream);
  void log_step(int step, double ms) const;

 private:
  struct BranchState {
    std::array<HistorySlot, k_max_history> slots{};
    int count = 0;
    int next = 0;
    std::array<double, k_max_rank> coeffs{};
  };

  struct OrderedHistory {
    std::array<int, k_max_history> steps{};
    std::array<HistorySlot*, k_max_history> slots{};
    int count = 0;
  };

  void drain_host() noexcept;
  OrderedHistory ordered_history(int branch) noexcept;
  void gather_host_weighted_rows(const __nv_bfloat16* const* srcs, const float* weights, int n_srcs,
                                 std::span<const std::int32_t> rows, float* dev_dst, cudaStream_t stream);

  bool active_ = false;
  int device_ = -1;
  int m_tokens_ = 0;
  int live_rank_ = 0;
  std::uint64_t graph_hash_ = 0;
  Config cfg_{};
  ModalityLayout mod_layout_{};
  std::vector<double> alpha_;
  std::vector<std::uint8_t> active_modules_;

  Arena arena_;
  std::unique_ptr<Pinned> host_history_pinned_;
  gpu::Event host_read_ev_;
  bool host_read_busy_ = false;

  __nv_bfloat16* w_dev_ = nullptr;
  float* accum_f32_ = nullptr;
  __nv_bfloat16* h_in_ = nullptr;
  float* ttc_h_s_ = nullptr;
  float* ttc_v_s_ = nullptr;
  float* ttc_jvp_ = nullptr;
  std::int32_t* ttc_idx_dev_ = nullptr;
  double* ttc_gram_dev_ = nullptr;
  double* ttc_rhs_dev_ = nullptr;

  std::vector<float> ttc_host_stage_;
  std::array<BranchState, 2> branches_{};
};

}
