#include "nn/mlp.h"

#include "core/check.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

namespace tela::nn {
namespace {

constexpr perf::OffReason swiglu_gate_off(linear::SwiGLUQuantGate gate) noexcept {
  switch (gate) {
    case linear::SwiGLUQuantGate::old_arch:           return k_off_cc_lt_80;
    case linear::SwiGLUQuantGate::small_smem:         return k_off_small_smem;
    case linear::SwiGLUQuantGate::unsupported_format: return k_off_format;
    case linear::SwiGLUQuantGate::ready:
    case linear::SwiGLUQuantGate::unknown:            return perf::k_off_fallback;
  }
  return perf::k_off_fallback;
}

int next_chunk_rows(int r0, int end_row, int base_chunk, int fused_step, const MlpHooks& hooks) noexcept {
  const int rem = end_row - r0;
  if (!hooks.post_fc1_pre_act || hooks.post_end <= hooks.post_begin || r0 >= hooks.post_end)
    return std::min(fused_step, rem);
  if (r0 < hooks.post_begin) return std::min({fused_step, hooks.post_begin - r0, rem});
  return std::min({base_chunk, hooks.post_end - r0, rem});
}

void run_activation_inplace(Activation act, Tensor<__nv_bfloat16> buf, cudaStream_t stream) {
  if (act == Activation::gelu_tanh) norm::gelu_tanh(buf.data, buf.numel(), stream);
  else if (act == Activation::gelu_exact) norm::gelu_exact(buf.data, buf.numel(), stream);
  else if (act == Activation::silu) norm::silu(buf.data, buf.numel(), stream);
}

void run_mlp(const Mlp& mlp, Ctx& c, detail::NormMode norm_mode, const RmsNorm<__nv_bfloat16>* rms,
             const AdaNorm* ada, Tensor<const __nv_bfloat16> x_in, Tensor<__nv_bfloat16> h_mut,
             detail::OutMode out_mode, Tensor<__nv_bfloat16> y_out, const Gate* gate_out,
             const MlpHooks& hooks) {
  const Linear& fc1 = mlp.fc1;
  const Linear& fc2 = mlp.fc2;
  const int in_cols = (norm_mode == detail::NormMode::none) ? x_in.cols : h_mut.cols;
  const int r0_base = (out_mode == detail::OutMode::add_gate) ? gate_out->begin : 0;
  const int total_rows = (norm_mode == detail::NormMode::none)
                             ? x_in.rows
                             : (out_mode == detail::OutMode::add_gate ? (h_mut.rows - r0_base) : h_mut.rows);

  if (in_cols != fc1.in_features()) throw std::invalid_argument("Mlp: input cols != fc1.in_features()");
  if (mlp.act == Activation::swiglu ? (fc1.out_features() != 2 * fc2.in_features())
                                    : (fc1.out_features() != fc2.in_features()))
    throw std::invalid_argument("Mlp: fc1/fc2 hidden width mismatch");
  if (out_mode == detail::OutMode::write_y && (y_out.rows != total_rows || y_out.cols != fc2.out_features()))
    throw std::invalid_argument("Mlp::forward: output shape mismatch");
  if (out_mode == detail::OutMode::add_h && h_mut.cols != fc2.out_features())
    throw std::invalid_argument("Mlp::add_to(RmsNorm): hidden cols != fc2.out_features()");
  if (out_mode == detail::OutMode::add_gate &&
      (gate_out->h.cols != fc2.out_features() || gate_out->begin < 0 || gate_out->begin > gate_out->h.rows))
    throw std::invalid_argument("Mlp::add_to(Gate): shape or range mismatch");
  if (total_rows <= 0 || in_cols <= 0) return;

  const bool swiglu_shape_ok =
      mlp.act == Activation::swiglu && linear::is_quantized(fc1.format) && fc1.format == fc2.format &&
      fc1.path == fc2.path && (fc2.in_features() % 128 == 0) &&
      (fc1.format == linear::Format::int8 || fc1.w.bias == nullptr);
  constexpr int k_max_fused_branches = 4;
  auto branch_fusable = [&](std::span<const lora::Factors> br) noexcept {
    if (!lora::can_branch_down(br, fc1.out_features())) return false;
    int n_active = 0;
    for (const lora::Factors& f : br) {
      if (f.scale == 0.f) continue;
      if (f.kind != lora::AdapterKind::lora || f.lora.rank <= 0) continue;
      if (f.lora.rank % 8 != 0 || ++n_active > k_max_fused_branches) return false;
    }
    return true;
  };
  const bool sq_128 = fc1.path != linear::Path::w4a8 && fc2.w.group_size == 128 && fc2.w.rank == 64 &&
                      (fc1.w.rank == 0 || fc1.w.rank == 64);
  const bool sq_256 = fc2.w.group_size == 256 && fc2.w.rank == 32 && (fc1.w.rank == 0 || fc1.w.rank == 32) &&
                      (fc2.w.cols % 256 == 0) && (fc1.w.cols % 256 == 0);
  const linear::SwiGLUQuantGate sq_gate = linear::swiglu_quant_gate(fc1.format, fc1.path, fc2.w.group_size);
  const bool sq_hw = sq_gate == linear::SwiGLUQuantGate::ready;
  const bool sq_int8 = swiglu_shape_ok && sq_hw && fc1.format == linear::Format::int8 && !fc1.has_branch() &&
                       (fc2.in_features() % 256 == 0) && (fc1.in_features() % 16 == 0);
  const bool sq_format_ok = swiglu_shape_ok && fc1.format == linear::Format::int4 &&
                            fc1.w.group_size == fc2.w.group_size && fc2.w.lora_down != nullptr &&
                            fc1.w.bias == nullptr;
  const bool sq_capable =
      mlp.swiglu_quant &&
      (sq_int8 ||
       (sq_format_ok && sq_hw && ((sq_128 && !fc1.has_branch()) || (sq_256 && branch_fusable(fc1.branch)))));
  const bool sq_fusable = sq_capable && !c.tap.active() && (sq_int8 || sq_256 || !fc2.has_branch());
  const bool nvfp4_br_swiglu =
      swiglu_shape_ok && fc1.format == linear::Format::nvfp4 && branch_fusable(fc1.branch);

  const int base_chunk = (mlp.chunk_rows > 0 && mlp.chunk_rows < total_rows) ? mlp.chunk_rows : total_rows;
  const int fused_step =
      (swiglu_shape_ok && (!fc1.has_branch() || sq_fusable || nvfp4_br_swiglu) && mlp.fused_chunk_rows > 0)
          ? std::min(mlp.fused_chunk_rows, total_rows)
          : base_chunk;
  const bool fuse_qnorm = norm_mode == detail::NormMode::ada && ada->can_fuse_quant() &&
                          linear::is_quantized(fc1.format) &&
                          (!fc1.has_branch() || detail::can_emit_qnorm(fc1.format, fc1.path, fc1.w)) &&
                          !c.tap.active() && !(hooks.post_fc1_pre_act && hooks.post_fc1_needs_input);
  const bool emit_norm = fuse_qnorm && fc1.has_branch();
  const bool need_norm_tmp =
      (norm_mode == detail::NormMode::rms) ||
      (norm_mode == detail::NormMode::ada &&
       (!fuse_qnorm || emit_norm || detail::needs_qnorm_tmp(fc1.format, fc1.path, fc1.w)));
  const bool fuse_fc2_gate =
      (out_mode == detail::OutMode::add_gate) && linear::is_quantized(fc2.format) && gate_out->is_ranged();
  const bool fuse_fc2_add_h =
      (out_mode == detail::OutMode::add_h) && (fc2.format == linear::Format::bf16) && !fc2.has_branch() &&
      fc2.f16_scale_bits < 0 && hooks.post_fc2 == nullptr;
  const bool need_y_tmp =
      (out_mode == detail::OutMode::add_h && !fuse_fc2_add_h) || (out_mode == detail::OutMode::add_gate && !fuse_fc2_gate);

  const int end_row = r0_base + total_rows;
  for (int r0 = r0_base; r0 < end_row;) {
    const int n = next_chunk_rows(r0, end_row, base_chunk, fused_step, hooks);
    const int local = r0 - r0_base;
    const int chunk_r0 = r0;
    r0 += n;
    auto tmp = c.scope();

    const bool chunk_post_fc1 =
        hooks.post_fc1_pre_act != nullptr && chunk_r0 < hooks.post_end && (chunk_r0 + n) > hooks.post_begin;
    const bool chunk_post_fc2 =
        hooks.post_fc2 != nullptr && chunk_r0 < hooks.post_end && (chunk_r0 + n) > hooks.post_begin;
    const bool use_fused_sq =
        sq_capable && !chunk_post_fc1 && !chunk_post_fc2 && !c.tap.active() && (sq_int8 || sq_256 || !fc2.has_branch());
    const bool use_fused_swiglu =
        use_fused_sq || (swiglu_shape_ok && (!fc1.has_branch() || nvfp4_br_swiglu) && !chunk_post_fc1);
    const bool sq_emit_act = use_fused_sq && fc2.has_branch();
    const bool need_sw_strip =
        mlp.act == Activation::swiglu && !use_fused_swiglu &&
        (c.tap.active() || fc2.format == linear::Format::int4 ||
         (fc2.format == linear::Format::nvfp4 && (fc2.has_branch() || chunk_post_fc2)));
    const bool fuse_gelu_tanh = mlp.act == Activation::gelu_tanh && fc2.format == linear::Format::int8 &&
                                !c.tap.active() && !fc2.has_branch() && !chunk_post_fc2;
    const linear::Input fc2_in_kind =
        (mlp.act == Activation::swiglu && !use_fused_swiglu && !need_sw_strip) ? linear::Input::swiglu
        : fuse_gelu_tanh                                                       ? linear::Input::gelu_tanh
                                                                               : linear::Input::plain;

    auto norm_tmp = need_norm_tmp ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
    auto fc1_ws = c.alloc_ws(detail::coded_bytes_for(fc1.format, fc1.path, linear::Input::plain, n, in_cols, fc1.w));
    auto fc1_br_ws =
        fc1.has_branch()
            ? c.alloc_ws((use_fused_sq || (use_fused_swiglu && nvfp4_br_swiglu))
                             ? lora::down_scratch_bytes(fc1.branch, n)
                             : lora::branch_scratch_bytes(fc1.branch, n, in_cols, linear::Input::plain, false,
                                                          fc1.out_features()))
            : Workspace{};
    auto fc1_out = (!use_fused_swiglu) ? c.alloc<__nv_bfloat16>(n, fc1.out_features()) : Tensor<__nv_bfloat16>{};
    auto act_buf = ((use_fused_swiglu && !use_fused_sq) || sq_emit_act || need_sw_strip)
                       ? c.alloc<__nv_bfloat16>(n, fc2.in_features())
                       : Tensor<__nv_bfloat16>{};
    Workspace sq_f32_ws{};
    if (use_fused_sq) {
      const std::size_t sq_bytes =
          sq_int8 ? linear::int8::swiglu_quant_scratch_bytes(n, fc2.in_features())
                  : linear::int4::swiglu_quant_scratch_bytes(n, fc2.in_features(), fc2.w.group_size, fc2.w.rank);
      sq_f32_ws = c.alloc_ws(sq_bytes);
    }
    auto fc2_ws = c.alloc_ws(detail::coded_bytes_for(fc2.format, fc2.path, fc2_in_kind, n, fc2.in_features(), fc2.w));
    auto fc2_y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, fc2.out_features()) : Tensor<__nv_bfloat16>{};
    auto fc2_br_ws =
        fc2.has_branch()
            ? c.alloc_ws(lora::branch_scratch_bytes(fc2.branch, n, fc2.in_features(), fc2_in_kind, fuse_fc2_gate,
                                                    fc2.out_features()))
            : Workspace{};
    if (c.is_measuring()) continue;

    const auto fc1_in = detail::prep_linear_in(fc1, c, norm_mode, rms, ada, x_in, h_mut, local,
                                               chunk_r0, n, fuse_qnorm, norm_tmp, fc1_ws, hooks.tap_fc1_slot);

    linear::Coded fc2_in{};
    Tensor<const __nv_bfloat16> fc2_plain{};
    if (use_fused_sq) {
      if (c.record_perf) perf::state().record_fusion("swiglu_quant", true);
      linear::SwiGLUBranch sq_branches[k_max_fused_branches]{};
      const int n_br = fc1.has_branch()
                           ? lora::branch_down(fc1.branch, fc1_in.plain.data, n, in_cols, fc1_br_ws.data, sq_branches,
                                               k_max_fused_branches, c.stream)
                           : 0;
      __nv_bfloat16* sq_act_out = sq_emit_act ? act_buf.data : nullptr;
      if (sq_int8) {
        fc2_in = linear::int8::multiply_swiglu_quantize(fc1_in.coded, fc1.w, fc2_ws.data, sq_f32_ws.data, c.stream,
                                                        sq_act_out);
      } else {
        fc2_in = (fc1.path == linear::Path::w4a8)
                     ? linear::w4a8::multiply_swiglu_quantize(fc1_in.coded, fc1.w, fc2.w, fc2_ws.data, sq_f32_ws.data,
                                                              c.stream, sq_branches, n_br, sq_act_out)
                     : linear::int4::multiply_swiglu_quantize(fc1_in.coded, fc1.w, fc2.w, fc2_ws.data, sq_f32_ws.data,
                                                              c.stream, sq_branches, n_br, sq_act_out);
      }
      if (sq_emit_act) fc2_plain = act_buf;
    } else if (use_fused_swiglu) {
      if (c.record_perf) {
        const perf::OffReason sq_reason = !mlp.swiglu_quant                      ? perf::k_off_user
                                          : c.tap.active()                       ? k_off_hessian_capture
                                          : fc2.has_branch()                     ? k_off_branch_lora
                                          : chunk_post_fc2                       ? k_off_post_input
                                          : !sq_hw                               ? swiglu_gate_off(sq_gate)
                                          : (fc1.format != linear::Format::int4) ? k_off_mode
                                                                                 : k_off_group_rank;
        perf::state().record_fusion("swiglu_quant", false, sq_reason);
      }
      if (fc1.format == linear::Format::nvfp4 && fc1.has_branch()) {
        linear::SwiGLUBranch br[k_max_fused_branches]{};
        const int n_br = lora::branch_down(fc1.branch, fc1_in.plain.data, n, in_cols, fc1_br_ws.data, br,
                                           k_max_fused_branches, c.stream);
        linear::nvfp4::multiply_swiglu(fc1_in.coded, fc1.w, act_buf.data, c.stream, fc1.path, br, n_br);
      } else {
        linear::multiply_swiglu(fc1.format, fc1.path, fc1_in.coded, fc1.w, act_buf.data, c.stream);
      }
      if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot + 1, act_buf, chunk_r0, c.stream);
      fc2_in = linear::quantize(fc2.format, fc2.path, linear::Input::plain, act_buf.data, n,
                                fc2.in_features(), fc2_ws.data, c.stream, &fc2.w);
      fc2_plain = act_buf;
    } else {
      if (mlp.act == Activation::swiglu && c.record_perf) {
        const perf::OffReason sq_reason = !linear::is_quantized(fc1.format) ? k_off_bf16
                                          : !swiglu_shape_ok                ? k_off_shape_unsupported
                                          : fc1.has_branch()                ? k_off_branch_lora
                                                                            : k_off_post_input;
        perf::state().record_fusion("swiglu_quant", false, sq_reason);
      }
      if (fc1.f16_scale_bits >= 0 && fc1.format == linear::Format::bf16) {
        // Sol-Attn fp16 GEMM on fc1: spilled weights (codes_f16) hold fp16 bit
        // patterns and are read directly; others convert through the LRU cache.
        // LoRA branches still work (added on top of the restored output).
        linear::DenseGemm g{.w = fc1.w.codes, .x = fc1_in.coded.codes, .y = fc1_out.data, .bias = fc1.w.bias,
                    .w_fp16_spill = fc1.w.codes_f16,
                    .m = n, .n = fc1.out_features(), .k = fc1.in_features(),
                    .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
                    .min_align = 16, .trans_w = true};
        if (const char* dbg = std::getenv("TELA_F16_PROBE"); dbg && fc1_out.has_data()) {
          // Diagnostic: run the fp16 GEMM, dump stats; then re-run bf16 into
          // the same buffer, dump stats. Sequential use of fc1_out - no extra
          // arena memory. PROBE=2 keeps the fp16 result for the render.
          static int call_no = 0;
          const int my_call = call_no++;
          // Only fully probe the first few calls and a window after step
          // transitions; beyond that just count calls.
          const bool full = my_call < 12;
          const std::size_t elems = std::size_t(n) * std::size_t(fc1.out_features());
          std::vector<__nv_bfloat16> a(elems);
          if (!linear::try_f16_dense_gemm_scaled(g, fc1.f16_scale_bits, c.stream))
            linear::multiply(fc1.format, fc1.path, fc1_in.coded, fc1.w, fc1_out.data, c.stream);
          gpu::sync_setup(c.stream);
          CUDA_CHECK(cudaMemcpy(a.data(), fc1_out.data, elems * 2, cudaMemcpyDeviceToHost));
          double mx = 0, sum = 0;
          std::size_t nan_a = 0;
          for (std::size_t j = 0; j < elems; ++j) {
            const float fa = __bfloat162float(a[j]);
            if (std::isnan(fa)) ++nan_a;
            else { mx = (std::max)(mx, std::abs(double(fa))); sum += std::abs(double(fa)); }
          }
          std::vector<__nv_bfloat16> c16 = a;
          linear::multiply(fc1.format, fc1.path, fc1_in.coded, fc1.w, fc1_out.data, c.stream);
          gpu::sync_setup(c.stream);
          CUDA_CHECK(cudaMemcpy(a.data(), fc1_out.data, elems * 2, cudaMemcpyDeviceToHost));
          double mxb = 0, sumb = 0;
          std::size_t nan_b = 0;
          for (std::size_t j = 0; j < elems; ++j) {
            const float fa = __bfloat162float(a[j]);
            if (std::isnan(fa)) ++nan_b;
            else { mxb = (std::max)(mxb, std::abs(double(fa))); sumb += std::abs(double(fa)); }
          }
          std::printf("[f16-probe] fc1 call=%d n=%d f16: max=%.2f mean=%.4f nan=%zu | bf16: max=%.2f mean=%.4f nan=%zu\n",
                      my_call, n, mx, sum / double(elems), nan_a, mxb, sumb / double(elems), nan_b);
          std::fflush(stdout);
          static bool dumped = false;
          if (!dumped) {
            dumped = true;
            FILE* ff = std::fopen("E:/Cindy/tela/_research/scratch/fc1_f16.bin", "wb");
            FILE* bf = std::fopen("E:/Cindy/tela/_research/scratch/fc1_bf16.bin", "wb");
            FILE* xf = std::fopen("E:/Cindy/tela/_research/scratch/fc1_x.bin", "wb");
            if (ff) { std::fwrite(c16.data(), 2, elems, ff); std::fclose(ff); }
            if (bf) { std::fwrite(a.data(), 2, elems, bf); std::fclose(bf); }
            if (xf) {
              const std::size_t xe = std::size_t(n) * std::size_t(fc1.in_features());
              std::vector<__nv_bfloat16> xd(xe);
              CUDA_CHECK(cudaMemcpy(xd.data(), fc1_in.coded.codes, xe * 2, cudaMemcpyDeviceToHost));
              std::fwrite(xd.data(), 2, xe, xf);
              std::fclose(xf);
            }
          }
          if (std::atoi(dbg) != 2) {
            (void)full; (void)my_call;
            // keep bf16 result for the render
          } else {
            CUDA_CHECK(cudaMemcpy(fc1_out.data, c16.data(), elems * 2, cudaMemcpyHostToDevice));
            gpu::sync_setup(c.stream);
            // Verify the restore landed intact: read back and compare.
            std::vector<__nv_bfloat16> rb(elems);
            CUDA_CHECK(cudaMemcpy(rb.data(), fc1_out.data, elems * 2, cudaMemcpyDeviceToHost));
            std::size_t bad = 0;
            for (std::size_t j = 0; j < elems; ++j) if (rb[j] != c16[j]) ++bad;
            std::printf("[f16-probe] fc1 restore verify: mismatch=%zu/%zu\n", bad, elems);
            std::fflush(stdout);
          }
        } else if (!linear::try_f16_dense_gemm_scaled(g, fc1.f16_scale_bits, c.stream)) {
          linear::multiply(fc1.format, fc1.path, fc1_in.coded, fc1.w, fc1_out.data, c.stream);
        }
      } else {
        linear::multiply(fc1.format, fc1.path, fc1_in.coded, fc1.w, fc1_out.data, c.stream);
      }
      const bool branch_act = need_sw_strip && !chunk_post_fc1 && fc1.has_branch() &&
                              lora::try_branch_swiglu(fc1.branch, fc1_in.plain.data, n, in_cols, fc1_out.data,
                                                      act_buf.data, fc1_br_ws.data, c.stream, fc1.out_features());
      if (fc1.has_branch() && !branch_act)
        lora::branch(fc1.branch, linear::Input::plain, fc1_in.plain.data, n, in_cols, fc1_out.data, fc1_br_ws.data,
                     c.stream, fc1.out_features());
      if (chunk_post_fc1)
        detail::emit_post(hooks.post_fc1_pre_act, hooks.post_ctx, hooks.post_begin, hooks.post_end,
                          chunk_r0, n, fc1_out, nullptr, fc1_in.plain, linear::Input::plain, c.stream);
      if (mlp.act == Activation::swiglu) {
        if (need_sw_strip) {
          if (!branch_act) norm::swiglu_strip(fc1_out.data, 0, n, fc2.in_features(), act_buf.data, c.stream);
          fc2_plain = act_buf;
        } else {
          fc2_plain = fc1_out;
        }
      } else {
        if (!fuse_gelu_tanh) run_activation_inplace(mlp.act, fc1_out, c.stream);
        fc2_plain = fc1_out;
      }
      if (c.tap.active() && fc2_in_kind == linear::Input::plain)
        c.tap.emit(hooks.tap_fc1_slot + 1, fc2_plain, chunk_r0, c.stream);
      if (mlp.swiglu_up_scale != 1.f && fc2_in_kind == linear::Input::swiglu && fc2.format == linear::Format::bf16) {
        // Scaled-domain fp16 chain: materialize swiglu with the up branch
        // divided by the domain factor, so the fc2 input lives in /16 and the
        // fc2 fp16 output stays inside fp16's range.
        fc2_in = linear::bf16::quantize_scaled(fc2_in_kind, fc2_plain.data, n, fc2.in_features(), fc2_ws.data,
                                               c.stream, mlp.swiglu_up_scale);
      } else {
        fc2_in = linear::quantize(fc2.format, fc2.path, fc2_in_kind, fc2_plain.data, n,
                                  fc2.in_features(), fc2_ws.data, c.stream, &fc2.w);
      }
    }

    detail::finish_linear_out(fc2, c, out_mode, fc2_in, fc2_plain, fc2_in_kind, fc2_br_ws, y_out,
                              h_mut, gate_out, fc2_y_tmp, fuse_fc2_gate,
                              chunk_post_fc2 ? hooks.post_fc2 : nullptr, hooks.post_ctx,
                              hooks.post_begin, hooks.post_end, local, chunk_r0, n);
  }
}

}

void Mlp::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                  const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::none, nullptr, nullptr, x, {}, detail::OutMode::write_y, y, nullptr, hooks);
}

void Mlp::forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
                  const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::ada, nullptr, &norm, {}, h, detail::OutMode::write_y, y, nullptr, hooks);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h,
                 const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::rms, &norm, nullptr, Tensor<const __nv_bfloat16>(h), h,
          detail::OutMode::add_h, {}, nullptr, hooks);
}

void Mlp::add_to(Ctx& c, const AdaNorm& norm, const Gate& gate, const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::ada, nullptr, &norm, {}, gate.h, detail::OutMode::add_gate,
          {}, &gate, hooks);
}

}
