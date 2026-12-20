#include "models/h3/dense.h"

#include "core/perf.h"
#include "kernels/attn/compat.h"
#include "kernels/common/regions.h"
#include "models/common/vram.h"
#include "nn/f32/mlp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace tela::model::dense {
namespace {

namespace attention = attn::compat;
using Policy = kernels::numeric::Policy;

void validate(Shape s) {
  if (s.rows <= 0 || s.rows > 1000000 || s.hidden <= 0 || s.hidden > 65536 || s.heads <= 0 ||
      s.heads > 512 || s.heads % 2 || s.ffn <= 0 || s.ffn > 131072 || s.hidden % 256 || s.ffn % 256 || s.chunk_rows <= 0)
    throw std::runtime_error("Dense DiT block: invalid or unbounded shape");
}

attention::Shape attn_shape(Shape s) { return {s.rows, s.rows, s.heads, 1, s.heads, head_dim, head_dim}; }

struct AttentionBuffers { nn::Tensor<float> out, qkv; };
AttentionBuffers carve_attention(nn::Ctx& c, Shape s) {
  return {c.alloc<float>(s.rows, s.heads * head_dim), c.alloc<float>(s.rows, 3 * s.heads * head_dim)};
}

nn::f32::Linear layer(linear::Weight weight, gpu::BlockPolicy backend, Shape s) {
  return {weight, backend.storage, s.chunk_rows, s.workspace_bytes};
}

void record(cudaEvent_t event, cudaStream_t stream) { if (event) CUDA_CHECK(cudaEventRecord(event, stream)); }

void snapshot(Trace::Output destination, nn::Tensor<const float> source, cudaStream_t stream) {
  if (destination.data) CUDA_CHECK(cudaMemcpyAsync(destination.data, source.data, source.bytes(), cudaMemcpyDeviceToDevice, stream));
}

void forward(nn::Ctx& c, Shape s, const model::Block& w, gpu::BlockPolicy backend, Policy policy,
              Input input, int device, unsigned* status, const attention::Component* component, Trace trace) {
  const int width = s.heads * head_dim;
  const nn::Tensor<float> h{input.hidden, s.rows, s.hidden};
  const nn::f32::Execution execution{{input.version, input.generation, device, c.stream}, policy,
                                     status, status ? status + 3 : nullptr,
                                     status ? status + 4 : nullptr, status ? status + 5 : nullptr};
  const nn::f32::AdaNorm n1{w.norm1, input.modulation, input.modulation ? input.modulation + s.hidden : nullptr,
                            input.map, eps};
  const nn::f32::AdaNorm n2{w.norm2, input.modulation ? input.modulation + 3 * s.hidden : nullptr,
                            input.modulation ? input.modulation + 4 * s.hidden : nullptr, input.map, eps};
  auto out = c.alloc<float>(s.rows, width);
  {
    auto scope = c.scope();
    auto qkv = c.alloc<float>(s.rows, 3 * width);
    {
      auto norm_scope = c.scope();
      auto normalized = c.alloc<float>(s.rows, s.hidden);
      n1.forward(c, h, normalized, 0, status ? status + 2 : nullptr);
      if (!c.is_measuring()) snapshot(trace.values[0], normalized, c.stream);
      if (!c.is_measuring()) record(trace.normalized, c.stream);
      layer(w.qkv, backend, s).forward(c, nn::Tensor<const float>(normalized), qkv, execution);
    }
    if (!c.is_measuring()) record(trace.qkv, c.stream);
    if (!c.is_measuring()) snapshot(trace.values[1], qkv, c.stream);
    c.alloc<float>(s.rows, s.heads);
    auto scratch = c.alloc_ws(attention::scratch_bytes(attn_shape(s), policy));
    if (!c.is_measuring()) {
      attention::attend(*component, scratch.data, scratch.bytes, c.stream, {.scales = trace.scales});
      norm::f32::accumulate(status + 1, status + 4, c.stream);
      norm::f32::accumulate(status + 3, status + 5, c.stream);
      snapshot(trace.values[2], out, c.stream);
      record(trace.attention, c.stream);
    }
  }
  {
    auto scope = c.scope();
    auto y = c.alloc<float>(s.rows, s.hidden);
    layer(w.out, backend, s).forward(c, nn::Tensor<const float>(out), y, execution);
    if (!c.is_measuring()) snapshot(trace.values[4], y, c.stream);
    nn::f32::Gate{input.modulation ? input.modulation + 2 * s.hidden : nullptr, input.map}
        .add_to(c, h, y, 0, status ? status + 2 : nullptr);
    if (!c.is_measuring()) snapshot(trace.values[3], h, c.stream);
    if (!c.is_measuring()) record(trace.out, c.stream);
  }
  c.rewind_to(0);
  const nn::f32::Mlp mlp{layer(w.fc1, backend, s), layer(w.fc2, backend, s), s.chunk_rows};
  mlp.add_to(c, n2, {input.modulation ? input.modulation + 5 * s.hidden : nullptr, input.map}, h, execution,
             status ? status + 2 : nullptr);
  if (!c.is_measuring()) record(trace.mlp, c.stream);
}

model::Block dimensions(Shape s) {
  model::Block w;
  w.qkv.rows = 3 * s.heads * head_dim; w.qkv.cols = s.hidden;
  w.out.rows = s.hidden; w.out.cols = s.heads * head_dim;
  w.fc1.rows = 2 * s.ffn; w.fc1.cols = s.hidden;
  w.fc2.rows = s.hidden; w.fc2.cols = s.ffn;
  return w;
}

}

std::size_t scratch_bytes(Shape shape, Policy policy) {
  validate(shape);
  auto c = nn::Ctx::measure();
  forward(c, shape, dimensions(shape), {}, policy, {}, -1, nullptr, nullptr, {});
  return c.total_bytes();
}

struct Workspace::Impl {
  Arena arena;
  Policy policy;
  int device;
  cudaStream_t stream;
  ~Impl() {
    int previous = -1;
    const bool switched = cudaGetDevice(&previous) == cudaSuccess && previous != device;
    if (switched) (void)cudaSetDevice(device);
    gpu::drain_stream(stream);
    arena.release();
    if (switched) (void)cudaSetDevice(previous);
  }
};

Workspace::Workspace(Shape shape, Policy policy, int device, cudaStream_t stream, std::size_t budget_bytes) {
  gpu::DeviceGuard guard(device);
  const auto bytes = 256 + scratch_bytes(shape, policy);
  const auto available = vram::usable_bytes(device, 0, 0);
  const auto limit = budget_bytes ? std::min(available, budget_bytes) : available;
  if (bytes > limit) throw std::runtime_error("Dense DiT workspace: insufficient budget before execution");
  auto state = std::make_unique<Impl>();
  state->policy = policy; state->device = device; state->stream = stream;
  state->arena.resize(bytes);
  impl_ = std::move(state);
  reset();
}
Workspace::~Workspace() = default;
void Workspace::reset() {
  gpu::DeviceGuard guard(impl_->device);
  CUDA_CHECK(cudaMemsetAsync(status(), 0, 6 * sizeof(unsigned), impl_->stream));
}
Status Workspace::finish() {
  gpu::DeviceGuard guard(impl_->device);
  Status result;
  CUDA_CHECK(cudaMemcpyAsync(&result, status(), sizeof(result), cudaMemcpyDeviceToHost, impl_->stream));
  gpu::sync_download(impl_->stream);
  return result;
}
std::size_t Workspace::allocated_bytes() const noexcept { return impl_->arena.capacity(); }
nn::Ctx Workspace::context() const {
  return nn::Ctx::over(impl_->arena.at(256), impl_->arena.capacity() - 256, impl_->stream);
}
unsigned* Workspace::status() const noexcept { return reinterpret_cast<unsigned*>(impl_->arena.at(0)); }

struct Block::Impl {
  Shape shape;
  model::Block weights;
  gpu::BlockPolicy backend;
  Policy policy;
  Input input;
  int device;
  cudaStream_t stream;
  std::shared_ptr<Workspace> workspace;
  unsigned* status = nullptr;
  std::optional<attention::Component> attention;
  std::vector<kernels::Region> reads;
  GraphCache<std::uint64_t> graphs;
  bool warmed = false;

  ~Impl() {
    int previous = -1;
    const bool switched = cudaGetDevice(&previous) == cudaSuccess && previous != device;
    if (switched) (void)cudaSetDevice(device);
    gpu::drain_stream(stream);
    graphs.clear();
    if (switched) (void)cudaSetDevice(previous);
  }

  void forward(Trace trace) {
    auto c = workspace->context();
    dense::forward(c, shape, weights, backend, policy, input, device, status, &*attention, trace);
  }
};

Block::Block(Shape shape, const model::Block& weights, gpu::BlockPolicy backend, Policy policy,
              Input input, int device, cudaStream_t stream, std::size_t budget_bytes)
    : Block(shape, weights, backend, policy, input, device, stream,
            std::make_shared<Workspace>(shape, policy, device, stream, budget_bytes)) {}

Block::Block(Shape shape, const model::Block& weights, gpu::BlockPolicy backend, Policy policy,
              Input input, int device, cudaStream_t stream, std::shared_ptr<Workspace> workspace) {
  validate(shape);
  if (!workspace || workspace->impl_->device != device || workspace->impl_->stream != stream ||
      workspace->impl_->policy != policy || workspace->allocated_bytes() < 256 + scratch_bytes(shape, policy))
    throw std::runtime_error("Dense DiT block: incompatible workspace lease");
  gpu::DeviceGuard guard(device);
  const auto selected = gpu::pick_block(gpu::read(device), gpu::compiled_backends(), {.storage = backend.storage});
  if (selected != backend || !input.hidden || !input.modulation || !input.source || !input.version || !input.generation ||
      input.map.mods <= 0 || input.map.mods > 65535 || input.map.count < 0 || input.map.count > shape.rows ||
      (input.map.count && !input.map.ranges) || input.map.stride != 6 * shape.hidden)
    throw std::runtime_error("Dense DiT block: incomplete source, policy or modulation binding");
  const auto expected = dimensions(shape);
  const std::array actual{weights.qkv, weights.out, weights.fc1, weights.fc2};
  const std::array want{expected.qkv, expected.out, expected.fc1, expected.fc2};
  const kernels::Region hidden{input.hidden, std::size_t(shape.rows) * shape.hidden * sizeof(float)};
  std::vector<kernels::Region> reads;
  gpu::require_device_pointer(input.hidden, device);
  const auto read = [&](const void* pointer, std::size_t bytes) {
    gpu::require_device_pointer(pointer, device);
    kernels::disjoint(hidden, {pointer, bytes});
    reads.push_back({pointer, bytes});
  };
  read(input.modulation, std::size_t(input.map.mods) * input.map.stride * sizeof(float));
  if (input.map.row_mod) read(input.map.row_mod, std::size_t(shape.rows) * sizeof(std::int32_t));
  if (input.map.ranges) read(input.map.ranges, std::size_t(input.map.count) * sizeof(norm::Range));
  if (input.rope) read(input.rope, std::size_t(shape.rows) * 4 * 3 * rope_freqs * sizeof(__nv_bfloat16));
  read(weights.norm1, std::size_t(shape.hidden) * sizeof(__nv_bfloat16));
  read(weights.norm2, std::size_t(shape.hidden) * sizeof(__nv_bfloat16));
  read(weights.q_norm, std::size_t(head_dim) * sizeof(__nv_bfloat16));
  read(weights.k_norm, std::size_t(head_dim) * sizeof(__nv_bfloat16));
  for (int i = 0; i < 4; ++i) {
    const auto& w = actual[i];
    if (w.rows != want[i].rows || w.cols != want[i].cols || !weights.branch[i].empty() ||
        w.rank || w.group_size || w.hadamard || w.w_scale || w.lora_up || w.lora_down ||
        w.smooth_scale || w.block_scale || w.scale_stride)
      throw std::runtime_error("Dense DiT block: weight topology or LoRA unavailable");
    read(actual[i].codes, std::size_t(actual[i].rows) * actual[i].cols *
                        (backend.storage == linear::Format::int8 ? 1 : sizeof(__nv_bfloat16)));
    if (backend.storage == linear::Format::int8) read(actual[i].scale, std::size_t(actual[i].rows) * sizeof(float));
    if (actual[i].bias) read(actual[i].bias, std::size_t(actual[i].rows) * sizeof(__nv_bfloat16));
  }
  const kernels::Region scratch{workspace->impl_->arena.at(0), workspace->allocated_bytes()};
  kernels::disjoint(scratch, hidden);
  for (const auto region : reads) kernels::disjoint(scratch, region);
  auto state = std::make_unique<Impl>();
  state->shape = shape; state->weights = weights; state->backend = backend; state->policy = policy;
  state->input = input; state->device = device; state->stream = stream;
  state->reads = std::move(reads);
  state->workspace = std::move(workspace);
  state->status = state->workspace->status();
  auto c = state->workspace->context();
  const auto buffers = carve_attention(c, shape);
  const int width = shape.heads * head_dim;
  const auto raw = [&](int offset) { return attention::View<const float>{buffers.qkv.data + offset, 3LL * width,
                                      head_dim, std::int64_t(shape.rows) * 3 * width}; };
  attention::Rope rope;
  if (input.rope) rope = attention::MatrixRope{input.rope, 3 * rope_freqs, 4 * 3 * rope_freqs,
                                                        std::int64_t(shape.rows) * 4 * 3 * rope_freqs};
  attention::Request request;
  request.input = attention::Raw<float>{raw(0), raw(width), raw(2 * width),
      {{eps, weights.q_norm}, rope}, {{eps, weights.k_norm}, rope}};
  request.output = attention::View<float>{buffers.out.data, width, head_dim, std::int64_t(shape.rows) * width};
  request.lse = static_cast<float*>(c.alloc_ws(std::size_t(shape.rows) * shape.heads * sizeof(float)).data);
  request.admission = state->status + 4; request.warnings = state->status + 5;
  request.scale = 1.f / std::sqrt(float(head_dim)); request.policy = policy;
  state->attention.emplace(attention::plan(attn_shape(shape), request, device, stream));
  impl_ = std::move(state);
}

Block::~Block() = default;
Block::Block(Block&&) noexcept = default;
Block& Block::operator=(Block&&) noexcept = default;

void Block::reset() {
  impl_->workspace->reset();
}

GraphReplay Block::run(std::uint64_t source, std::uint64_t version, std::uint64_t generation, bool graph, Trace trace) {
  auto& s = *impl_;
  gpu::DeviceGuard guard(s.device);
  if (source != s.input.source || version != s.input.version || generation != s.input.generation)
    throw std::runtime_error("Dense DiT block: stale source version/generation; drain and rebuild plan");
  const std::array widths{s.shape.hidden, 3 * s.shape.heads * head_dim, s.shape.heads * head_dim, s.shape.hidden, s.shape.hidden};
  for (std::size_t i = 0; i < trace.values.size(); ++i) {
    const auto output = trace.values[i];
    if (!output.data && !output.bytes) continue;
    const auto need = std::size_t(s.shape.rows) * widths[i] * sizeof(float);
    if (!output.data || output.bytes < need) throw std::runtime_error("Dense DiT trace: incomplete output span");
    gpu::require_device_pointer(output.data, s.device);
    const kernels::Region destination{output.data, output.bytes};
    kernels::disjoint(destination, {s.input.hidden, std::size_t(s.shape.rows) * s.shape.hidden * sizeof(float)});
    kernels::disjoint(destination, {s.workspace->impl_->arena.at(0), s.workspace->allocated_bytes()});
    for (const auto read : s.reads) kernels::disjoint(destination, read);
    for (std::size_t j = 0; j < i; ++j)
      if (trace.values[j].data) kernels::disjoint(destination, {trace.values[j].data, trace.values[j].bytes});
  }
  if (!trace.scales.empty()) {
    if (trace.scales.size() < std::size_t(3 * s.shape.heads))
      throw std::runtime_error("Dense DiT trace: undersized scale output");
    const kernels::Region destination{trace.scales.data(), trace.scales.size_bytes()};
    gpu::require_device_pointer(trace.scales.data(), s.device);
    kernels::disjoint(destination, {s.workspace->impl_->arena.at(0), s.workspace->allocated_bytes()});
    kernels::disjoint(destination, {s.input.hidden, std::size_t(s.shape.rows) * s.shape.hidden * sizeof(float)});
    for (const auto region : s.reads) kernels::disjoint(destination, region);
    for (const auto value : trace.values)
      if (value.data) kernels::disjoint(destination, {value.data, value.bytes});
  }
  if (!graph) { s.forward(trace); s.warmed = true; return GraphReplay::fallback; }
  if (!trace.scales.empty() || trace.normalized || trace.qkv || trace.attention || trace.out || trace.mlp ||
      std::any_of(trace.values.begin(), trace.values.end(), [](auto value) { return value.data != nullptr; }))
    throw std::runtime_error("Dense DiT block: stage traces are available in eager execution only");
  if (!s.stream) throw std::runtime_error("Dense DiT block: capture requires an explicit non-default stream");
  if (!s.warmed) throw std::runtime_error("Dense DiT block: eager warm required before capture");
  const auto result = capture_or_replay(s.graphs, version, s.stream, [&] { s.forward({}); });
  if (result.status == GraphReplay::fallback) throw std::runtime_error(std::string("Dense DiT block: CUDA Graph capture failed: ") +
                                                                       (result.error ? result.error : "unknown"));
  return result.status;
}

Status Block::finish() { return impl_->workspace->finish(); }

std::size_t Block::allocated_bytes() const noexcept { return impl_->workspace->allocated_bytes(); }

}
