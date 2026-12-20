#pragma once

#include "core/pinned_uploader.h"
#include "models/common/liteca.h"
#include "models/h3/dit.h"
#include "nn/norm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::model {

class LiteCaSession;

void read_model_tensor_to_host(const Model& model, const void* ptr, std::size_t bytes, void* host_dst,
                               PinnedUploader* uploader, cudaStream_t stream);

liteca::Basis build_h3_basis(const Model& model, const Request& request, int k_rank, bool has_audio,
                             cudaStream_t stream);

std::size_t liteca_vram_bytes(int m_va, int k_rank, bool has_cfg, bool host_history) noexcept;
std::size_t liteca_host_bytes(int m_va, int k_rank, bool has_cfg) noexcept;

struct LiteCaPass {
  liteca::Cache* cache = nullptr;
  LiteCaSession* session = nullptr;
  int branch = 0;
  int step = 0;
  int va_begin = 0;
  bool skip = false;

  __nv_bfloat16* va_slice(__nv_bfloat16* h) const noexcept { return h + std::size_t(va_begin) * hidden; }
  const __nv_bfloat16* va_slice(const __nv_bfloat16* h) const noexcept { return h + std::size_t(va_begin) * hidden; }
};

void liteca_gate_add_accum(const LiteCaPass& pass, int module_idx, const nn::Gate& gate, const __nv_bfloat16* y,
                           cudaStream_t stream);
void liteca_record_module_f16(const LiteCaPass& pass, int module_idx, const __half* y, float scale, int row_begin,
                              int rows, cudaStream_t stream);

class LiteCaSession {
 public:
  LiteCaSession() = default;

  void init(Model& model, const Request& request, bool has_cfg, bool host_history, cudaStream_t stream);
  bool active() const noexcept { return cache_ && cache_->active(); }
  LiteCaPass pass_for(int branch, int step, const layout::Layout& layout);
  void finish_anchor(const LiteCaPass& pass, const Model& model, const Request& request, int eval_idx,
                     const StepView& view, const Modulation& mod, const __nv_bfloat16* h, cudaStream_t stream);
  void log_step(int step, double ms) const {
    if (cache_) cache_->log_step(step, ms);
  }

 private:
  liteca::Cache* cache_ = nullptr;
  int a_rows_ = 0;
  int v_rows_ = 0;
  bool ttc_enabled_ = true;
  bool ttc_off_logged_ = false;
};

}
