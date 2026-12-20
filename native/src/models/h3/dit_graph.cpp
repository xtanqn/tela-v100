#include "models/h3/dit_graph.h"
#include "models/h3/controlnet.h"

#include "core/check.h"
#include "core/duty.h"
#include "core/perf.h"

#include <algorithm>
#include <bit>
#include <memory>

namespace tela::model {

Model::Model() = default;
Model::~Model() = default;

namespace {

std::uint64_t hash_weights(const Model& model) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  auto mix_ptr = [&](const void* p) { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };

  mix(static_cast<std::uint64_t>(model.heap.base_address()));
  mix(static_cast<std::uint64_t>(model.heap.mapped()));
  mix(static_cast<std::uint64_t>(model.branch_heap.base_address()));
  mix(static_cast<std::uint64_t>(model.branch_heap.mapped()));
  mix(model.fp8_blocks ? 1ull : 0ull);
  mix_ptr(model.buffers.fp8_dequant);
  mix(model.weights.branch_generation);
  mix_ptr(model.weights.io.video_patch);
  mix_ptr(model.weights.io.audio_patch);
  mix_ptr(model.weights.io.head_adaln);
  mix_ptr(model.weights.io.video_patch_bias);
  mix_ptr(model.weights.io.audio_patch_bias);
  mix_ptr(model.weights.io.head_adaln_bias);
  mix_ptr(model.weights.head.video_w);
  mix_ptr(model.weights.head.audio_w);
  mix_ptr(model.weights.head.video_b);
  mix_ptr(model.weights.head.audio_b);
  mix_ptr(model.weights.head_norm_f32);
  mix_ptr(model.weights.head_adaln_f32);
  mix_ptr(model.weights.head_video_w_f32);
  mix_ptr(model.weights.head_audio_w_f32);

  for (const Block& blk : model.weights.blocks) {
    mix_ptr(blk.qkv.codes);
    mix_ptr(blk.qkv.scale);
    mix_ptr(blk.qkv.lora_down);
    mix_ptr(blk.qkv.lora_up);
    mix((std::uint64_t(blk.qkv.group_size) << 16) | std::uint64_t(blk.qkv.rank));
    mix_ptr(blk.out.codes);
    mix_ptr(blk.fc1.codes);
    mix_ptr(blk.fc2.codes);
    mix_ptr(blk.norm1);
    mix_ptr(blk.norm2);
    mix_ptr(blk.q_norm);
    mix_ptr(blk.k_norm);
    mix_ptr(blk.adaln);
    mix_ptr(blk.adaln_bias);
    for (int j = 0; j < 4; ++j) {
      mix_ptr(blk.branch[j].data());
      mix(static_cast<std::uint64_t>(blk.branch[j].size()));
      for (const lora::Factors& f : blk.branch[j]) mix(lora::hash(f));
    }
  }
  return h;
}

int current_graph_device(const Model& model) {
  if (model.heap.device() >= 0) return model.heap.device();
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  return dev;
}

WarmShapeKey make_warm_shape_key(const Model& model, int rows) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {current_graph_device(model), rows, b.qkv_chunk, b.head_groups, b.swiglu_chunk,
          b.swiglu_quant, p.weights, p.linear, p.dense, p.sparse};
}

GraphKey make_graph_key(const Model& model, const layout::Layout& layout, bool has_lagged, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {
      .device = current_graph_device(model),
      .rows = layout.rows,
      .qkv_chunk = b.qkv_chunk,
      .head_groups = b.head_groups,
      .swiglu_chunk = b.swiglu_chunk,
      .swiglu_quant = b.swiglu_quant,
      .timesteps = b.timesteps,
      .range_count = b.range_count,
      .cfg_branch = b.qkv_cfg_branch,
      .has_lagged = has_lagged,
      .weights = p.weights,
      .linear = p.linear,
      .dense = p.dense,
      .sparse = p.sparse,
      .stream = reinterpret_cast<std::uintptr_t>(stream),
      .h_ptr = reinterpret_cast<std::uintptr_t>(b.h),
      .attn_ptr = reinterpret_cast<std::uintptr_t>(b.attn),
      .y_ptr = reinterpret_cast<std::uintptr_t>(b.y),
      .adaln_ptr = reinterpret_cast<std::uintptr_t>(b.adaln),
      .attn_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.attn_scratch),
      .out_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.out_scratch),
      .mlp_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.mlp_scratch),
      .attn_scratch_bytes = b.attn_scratch_bytes,
      .out_scratch_bytes = b.out_scratch_bytes,
      .mlp_scratch_bytes = b.mlp_scratch_bytes,
      .attn_ws_bytes = b.attn_ws_bytes,
      .rope_ptr = reinterpret_cast<std::uintptr_t>(b.rope),
      .plan_state_ptr = reinterpret_cast<std::uintptr_t>(b.plan_state),
      .step_curve_ptr = reinterpret_cast<std::uintptr_t>(b.step_curve),
      .step_ranges_ptr = reinterpret_cast<std::uintptr_t>(b.step_ranges),
      .step_row_mod_ptr = reinterpret_cast<std::uintptr_t>(b.row_mod ? b.step_row_mod : nullptr),
      .qkv_stats_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_stats),
      .qkv_v_peak_next_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_v_peak_next),
      .weights_hash = hash_weights(model),
  };
}

void stage_step_tables(const Buffers& b, int step, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(b.step_curve, b.curve + std::size_t(step) * b.timesteps * curve_dim,
                             std::size_t(b.timesteps) * curve_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(b.step_ranges, b.ranges + std::size_t(step) * b.range_count,
                             std::size_t(b.range_count) * sizeof(norm::Range), cudaMemcpyDeviceToDevice, stream));
  if (b.row_mod && b.step_row_mod && b.row_mod_stride > 0) {
    CUDA_CHECK(cudaMemcpyAsync(b.step_row_mod, b.row_mod + std::size_t(step) * b.row_mod_stride,
                               std::size_t(b.row_mod_stride) * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
  }
}

GraphPerfSnapshot take_perf_snapshot() {
  const perf::State& s = perf::state();
  return {s.qkv_chunk, s.quant_norm, s.attn_gate, s.swiglu_quant, s.mlp_gate};
}

void set_perf_fusions(const GraphPerfSnapshot& snap) {
  perf::State& s = perf::state();
  s.qkv_chunk = snap.qkv_chunk;
  s.quant_norm = snap.quant_norm;
  s.attn_gate = snap.attn_gate;
  s.swiglu_quant = snap.swiglu_quant;
  s.mlp_gate = snap.mlp_gate;
}

void merge_fusion(perf::Fusion& dst, const perf::Fusion& src) {
  if (!src.seen) return;
  if (!src.off) dst.hit(true);
  else dst.hit(false, src.reason, src.warn_off);
}

void merge_perf_snapshot(const GraphPerfSnapshot& snap) {
  perf::State& s = perf::state();
  merge_fusion(s.qkv_chunk, snap.qkv_chunk);
  merge_fusion(s.quant_norm, snap.quant_norm);
  merge_fusion(s.attn_gate, snap.attn_gate);
  merge_fusion(s.swiglu_quant, snap.swiglu_quant);
  merge_fusion(s.mlp_gate, snap.mlp_gate);
}

struct StagingGuard {
  bool& flag;
  explicit StagingGuard(bool& f) noexcept : flag(f) { flag = true; }
  ~StagingGuard() noexcept { flag = false; }
  StagingGuard(const StagingGuard&) = delete;
  StagingGuard& operator=(const StagingGuard&) = delete;
};

bool all_qkv_stats_valid(const Buffers& b) {
  for (int blk = 0; blk < block_count; ++blk)
    if (!b.qkv_stats_valid[blk * 2 + b.qkv_cfg_branch]) return false;
  return true;
}

}

void DitGraphCache::evict_branch(int cfg_branch) noexcept {
  evict_if([&](const GraphEntry& e) { return e.key.cfg_branch == cfg_branch; });
}

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps, float sigma,
                           const plan::Settings& attention, cudaStream_t stream) {
  if (attention.cuda_graph == plan::CudaGraph::off) return {false, "disabled"};
  if (gpu::is_paced()) return {false, "gpu_limit"};
  if (model.hessian_capture != nullptr) return {false, "hessian_capture"};
  if (stream == nullptr) return {false, "default_stream"};
  if (model.resident_blocks < block_count) return {false, "streamed_blocks"};
  if (model.buffers.branch_streamed) return {false, "streamed_branch"};
  if (request.layout_no_kf.rows > 0) return {false, "dynamic_layout"};
  if (controlnet::is_on(request, sigma)) return {false, "controlnet"};

  const layout::Layout& layout = request.layout;
  if (((plan::reuse_max_blocks(attention, block_count) > 0 && step >= attention.reuse_anchor) ||
       plan::ref_cache_active(attention, layout.plan)) &&
      plan::reusable_begin(layout.plan) < layout.rows) {
    return {false, "reuse_cache"};
  }

  const plan::Position at0{.step = step, .steps = steps, .block = 0, .blocks = block_count, .layout = &layout.plan};
  if (!plan::is_dense_step(attention, at0)) return {false, "spark_reblock"};

  const int ref_begin = layout.ref_video_begin;
  const int ref_end = std::min(layout.ref_video_end, layout.rows);
  if (model.ref_lora != nullptr && ref_end > ref_begin) return {false, "ref_lora"};

  const Buffers& b = model.buffers;
  if (b.step_curve == nullptr || b.step_ranges == nullptr || b.timesteps <= 0 || b.range_count <= 0 ||
      b.range_count > b.step_ranges_cap || (b.row_mod != nullptr && b.step_row_mod == nullptr)) {
    return {false, "no_staging"};
  }

  if (attention.cuda_graph == plan::CudaGraph::auto_ && layout.rows > k_auto_max_tokens)
    return {false, "tokens_above_auto"};

  return {true, nullptr};
}

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, float sigma,
                         const plan::Settings& attention, cudaStream_t stream, EagerBlocksFn run_eager, void* ctx) {
  const GraphGate gate = check_graph_gate(model, request, step, steps, sigma, attention, stream);
  if (!gate.eligible) {
    perf::state().cuda_graph.record_off(gate.reason);
    run_eager(ctx, true);
    return;
  }

  if (!model.graph_cache) model.graph_cache = std::make_unique<DitGraphCache>();
  DitGraphCache& cache = *model.graph_cache;
  Buffers& b = model.buffers;
  const layout::Layout& layout = request.layout;
  const WarmShapeKey shape = make_warm_shape_key(model, layout.rows);
  const bool chunked_qkv = b.qkv_chunk > 0 && linear::is_quantized(model.profile.precision.weights);
  const bool has_lagged = chunked_qkv && all_qkv_stats_valid(b);

  if (chunked_qkv && !has_lagged) {
    run_eager(ctx, true);
    cache.mark_warmed(shape);
    if (steps < 2) perf::state().cuda_graph.record_off("single_step");
    return;
  }

  const GraphKey key = make_graph_key(model, layout, has_lagged, stream);
  const bool cached = cache.contains(key);
  if (!cached) {
    if (!cache.is_warmed(shape)) {
      run_eager(ctx, true);
      cache.mark_warmed(shape);
      if (steps < 2) perf::state().cuda_graph.record_off("single_step");
      return;
    }
    if (attention.cuda_graph == plan::CudaGraph::auto_ && steps < 2) {
      perf::state().cuda_graph.record_off("single_step");
      run_eager(ctx, true);
      return;
    }
  }

  stage_step_tables(b, step, stream);
  GraphPerfSnapshot saved_perf{};
  if (!cached) {
    saved_perf = take_perf_snapshot();
    set_perf_fusions({});
  }

  GraphEntry* entry = nullptr;
  GraphCaptureResult res{};
  try {
    res = capture_or_replay(
        cache, key, stream,
        [&] {
          StagingGuard stage_guard(b.use_step_staging);
          run_eager(ctx, false);
        },
        [&] {
          const GraphPerfSnapshot snap = take_perf_snapshot();
          set_perf_fusions(saved_perf);
          return snap;
        },
        &entry);
  } catch (...) {
    if (!cached) set_perf_fusions(saved_perf);
    throw;
  }

  if (res.status == GraphReplay::fallback) {
    (void)cudaGetLastError();
    if (!cached) set_perf_fusions(saved_perf);
    const bool warn = attention.cuda_graph == plan::CudaGraph::on;
    perf::state().cuda_graph.record_off("capture_failed", warn);
    if (warn && res.error) perf::state().note("cuda_graph", res.error);
    run_eager(ctx, true);
    return;
  }

  merge_perf_snapshot(entry->payload);
  if (res.status == GraphReplay::captured) perf::state().cuda_graph.record_capture();
  perf::state().cuda_graph.record_replay();
}

}
