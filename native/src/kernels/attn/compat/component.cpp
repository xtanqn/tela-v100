#include "kernels/attn/compat/component.h"
#include "kernels/attn/compat/layout.h"
#include "core/check.h"
#include "core/cuda_raii.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace tela::attn::compat {
namespace {

void shape(Shape s) {
  const auto supported = [](int d) { return d == 64 || d == 72 || d == 128; };
  const auto limit = std::numeric_limits<std::int32_t>::max() / 128;
  if (s.queries < 0 || s.keys < 0 || s.queries > limit || s.keys > limit ||
      s.heads <= 0 || s.kv_heads <= 0 || s.heads % s.kv_heads || s.batches <= 0 ||
      std::int64_t(s.batches) * s.heads > 65535 || !supported(s.dim) || !supported(s.value_dim))
    throw std::runtime_error("Volta attention: invalid or unsupported shape (D/Dv must be 64, 72 or 128)");
  if (std::int64_t(s.batches) * s.heads * s.queries > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error("Volta attention: query grid overflow");
}

template<class T>
void region(std::vector<Region>& regions, const T* data, std::size_t count) {
  if (!count) return;
  if (!data || std::uintptr_t(data) % alignof(T) || count > std::numeric_limits<std::size_t>::max() / sizeof(T))
    throw std::runtime_error("Volta attention: null, misaligned or oversized binding");
  const auto bytes = count * sizeof(T);
  if (std::uintptr_t(data) > std::numeric_limits<std::uintptr_t>::max() - bytes)
    throw std::runtime_error("Volta attention: binding span overflow");
  regions.push_back({data, bytes});
}

template<class T>
void view(std::vector<Region>& regions, View<T> value, int rows, int heads, int dim, int batches) {
  const auto count = span(value, rows, {rows, rows, heads, batches, heads, dim, dim});
  if (count) regions.push_back({value.data, count});
}

void transform(Binding& b, const Transform& t, int rows) {
  if (!std::isfinite(t.norm.epsilon) || t.norm.epsilon < 0 || (t.norm.weight && t.norm.epsilon == 0))
    throw std::runtime_error("Volta attention: weighted RMSNorm requires positive finite epsilon");
  if (t.norm.weight) region(b.reads, t.norm.weight, b.shape.dim);
  std::visit([&](auto rope) {
    using T = decltype(rope);
    if constexpr (!std::is_same_v<T, std::monostate>) {
      const int width = std::is_same_v<T, MatrixRope> ? 4 : 1;
      if (rope.pairs <= 0 || rope.pairs > b.shape.dim / 2 || rope.row_stride < width * rope.pairs ||
          rope.row_stride > std::numeric_limits<std::int64_t>::max() / std::max(rows, 1) ||
          rope.batch_stride < std::int64_t(std::max(rows, 1)) * rope.row_stride)
        throw std::runtime_error("Volta attention: invalid split-half RoPE layout");
      view(b.reads, View{rope.data, rope.row_stride, std::int64_t(width * rope.pairs), rope.batch_stride},
          rows, 1, width * rope.pairs, b.shape.batches);
    }
  }, t.rope);
}

void aliases(const Binding& b) {
  for (std::size_t i = 0; i < b.writes.size(); ++i) {
    const auto w = b.writes[i];
    for (const auto r : b.reads)
      if (overlaps(w.data, w.bytes, r.data, r.bytes))
        throw std::runtime_error("Volta attention: read/write alias");
    for (std::size_t j = 0; j < i; ++j)
      if (overlaps(w.data, w.bytes, b.writes[j].data, b.writes[j].bytes))
        throw std::runtime_error("Volta attention: output/status/LSE alias");
  }
}

void topology(Binding& b) {
  const auto& a = b.request;
  if (a.segments.size() > std::size_t(b.shape.queries) + 1 || a.prefixes.size() > 65535)
    throw std::runtime_error("Volta attention: metadata count exceeds plan bounds");
  b.segments.assign(a.segments.begin(), a.segments.end());
  b.prefixes.assign(a.prefixes.begin(), a.prefixes.end());
  if (b.segments.empty()) b.segments.push_back({0, b.shape.queries, 0, b.shape.keys});
  int end = 0, key_end = 0;
  for (const auto s : b.segments) {
    if (s.query_begin != end || s.query_end < end || s.query_end > b.shape.queries ||
        s.key_begin < key_end || s.key_end < s.key_begin || s.key_end > b.shape.keys ||
        s.prefix_slot < -1 || s.prefix_slot >= std::int64_t(b.prefixes.size()) ||
        std::abs(std::int64_t(s.causal_offset)) > std::numeric_limits<int>::max() / 2)
      throw std::runtime_error("Volta attention: invalid segment partition, prefix slot or causal offset");
    end = s.query_end;
    key_end = s.key_end;
  }
  if (end != b.shape.queries) throw std::runtime_error("Volta attention: segments must partition queries");
  b.total_keys = b.shape.keys;
  for (const auto& p : b.prefixes) {
    if (p.rows < 0 || p.rows > std::numeric_limits<std::int32_t>::max() / 128 - b.total_keys)
      throw std::runtime_error("Volta attention: prefix length overflow");
    b.prefix_offsets.push_back(b.total_keys);
    b.total_keys += p.rows;
    view(b.reads, p.k, p.rows, b.shape.kv_heads, b.shape.dim, b.shape.batches);
    view(b.reads, p.v, p.rows, b.shape.kv_heads, b.shape.value_dim, b.shape.batches);
    if (p.lengths) region(b.reads, p.lengths, b.shape.batches);
    if (p.weights) region(b.reads, p.weights, std::size_t(b.shape.batches) * p.rows);
  }
  if (std::int64_t(b.shape.batches) * b.shape.kv_heads * b.total_keys > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error("Volta attention: key grid overflow");
}

}

Component::Component(std::unique_ptr<const Binding> binding) : binding_(std::move(binding)) {}
Component::Component(Component&&) noexcept = default;
Component& Component::operator=(Component&&) noexcept = default;
Component::~Component() = default;
std::size_t Component::scratch_bytes() const noexcept { return binding_ ? binding_->bytes : 0; }

std::size_t scratch_bytes(Shape s, NumericPolicy policy) {
  shape(s);
  auto b = Bump::measure();
  carve_buffers(b, s, s.keys, true, policy != NumericPolicy::normal);
  return b.bytes();
}

Component plan(Shape s, const Request& request, int device, cudaStream_t stream) {
  shape(s);
  if (!std::isfinite(request.scale) || request.scale <= 0)
    throw std::runtime_error("Volta attention: scale must be positive and finite");
  switch (request.policy) {
    case NumericPolicy::normal: case NumericPolicy::strict: break;
    case NumericPolicy::diagnostic:
      if (!request.warnings) throw std::runtime_error("Volta attention: diagnostic policy requires warnings");
      break;
    default: throw std::runtime_error("Volta attention: invalid numeric policy");
  }
  auto b = std::make_unique<Binding>();
  b->shape = s;
  b->request = request;
  b->device = device;
  b->stream = stream;
  topology(*b);
  std::visit([&](const auto& input) {
    view(b->reads, input.q, s.queries, s.heads, s.dim, s.batches);
    view(b->reads, input.k, s.keys, s.kv_heads, s.dim, s.batches);
    view(b->reads, input.v, s.keys, s.kv_heads, s.value_dim, s.batches);
    if constexpr (!std::is_same_v<std::decay_t<decltype(input)>, Prepared>) {
      transform(*b, input.query, s.queries);
      transform(*b, input.key, s.keys);
    }
  }, request.input);
  std::visit([&](auto output) { view(b->writes, output, s.queries, s.heads, s.value_dim, s.batches); }, request.output);
  region(b->writes, request.lse, std::size_t(s.batches) * s.heads * s.queries);
  region(b->writes, request.admission, 1);
  if (request.warnings) region(b->writes, request.warnings, 1);
  if (request.query_lengths) region(b->reads, request.query_lengths, s.batches);
  if (request.key_lengths) region(b->reads, request.key_lengths, s.batches);
  if (request.weights) region(b->reads, request.weights, std::size_t(s.batches) * s.keys);
  aliases(*b);
  gpu::DeviceGuard guard(device);
  if (stream) {
    int owner = -1;
    CUDA_CHECK(cudaStreamGetDevice(stream, &owner));
    if (owner != device) throw std::runtime_error("Volta attention: stream device mismatch");
  }
  for (const auto r : b->reads) gpu::require_device_pointer(r.data, device);
  for (const auto r : b->writes) gpu::require_device_pointer(r.data, device);
  auto measure = Bump::measure();
  carve_buffers(measure, s, b->total_keys, request.reuse_staged_q, request.policy != NumericPolicy::normal);
  b->bytes = measure.bytes();
  b->fast = s.heads == s.kv_heads && s.keys > 0 && !request.causal && b->prefixes.empty() &&
      !request.query_lengths && !request.key_lengths && !request.weights && b->segments.size() == 1 &&
      b->segments[0].key_begin == 0 && b->segments[0].key_end == s.keys &&
      request.scale <= std::numeric_limits<float>::max() / (2.f * 128.f * k_operand_peak * k_operand_peak);
  b->request.segments = {};
  b->request.prefixes = {};
  initialize_component(*b);
  return Component(std::move(b));
}

void attend(const Component& component, void* scratch, std::size_t bytes, cudaStream_t stream, Trace trace) {
  if (!component.binding_) throw std::runtime_error("Volta attention: moved-from component");
  const auto& b = *component.binding_;
  if (!scratch || std::uintptr_t(scratch) % 256 || bytes < b.bytes ||
      std::uintptr_t(scratch) > std::numeric_limits<std::uintptr_t>::max() - bytes)
    throw std::runtime_error("Volta attention: invalid scratch");
  for (const auto& regions : {std::span(b.reads), std::span(b.writes)})
    for (const auto r : regions)
      if (overlaps(r.data, r.bytes, scratch, bytes)) throw std::runtime_error("Volta attention: scratch alias");
  gpu::DeviceGuard guard(b.device);
  gpu::require_device_pointer(scratch, b.device);
  if (stream != b.stream) throw std::runtime_error("Volta attention: stream binding changed");
  auto bump = Bump::over(scratch, bytes);
  if (!trace.scales.empty()) {
    const auto count = std::size_t(b.shape.batches) * (b.shape.heads + 2 * b.shape.kv_heads);
    if (trace.scales.size() < count) throw std::runtime_error("Volta attention: undersized scale trace");
    gpu::require_device_pointer(trace.scales.data(), b.device);
    if (overlaps(trace.scales.data(), trace.scales.size_bytes(), scratch, bytes))
      throw std::runtime_error("Volta attention: scale trace aliases scratch");
    for (const auto& regions : {std::span(b.reads), std::span(b.writes)})
      for (const auto r : regions)
        if (overlaps(trace.scales.data(), trace.scales.size_bytes(), r.data, r.bytes))
          throw std::runtime_error("Volta attention: scale trace aliases binding");
  }
  const auto memory = carve_buffers(bump, b.shape, b.total_keys, b.request.reuse_staged_q,
      b.request.policy != NumericPolicy::normal);
  execute_component(b, memory, stream, trace);
  if (!trace.scales.empty()) {
    const auto flags = std::size_t(b.shape.batches) * (b.shape.heads + b.shape.kv_heads);
    CUDA_CHECK(cudaMemcpyAsync(trace.scales.data(), memory.scaled, flags * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(trace.scales.data() + flags, memory.ve,
                               std::size_t(b.shape.batches) * b.shape.kv_heads * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    if (b.shape.heads == b.shape.kv_heads && b.shape.queries > 0 && b.total_keys > 0 &&
        trace.scales.size() >= std::size_t(b.shape.batches) * 9 * b.shape.heads) {
      for (int batch = 0; batch < b.shape.batches; ++batch) for (int sample = 0; sample < 3; ++sample) {
        const auto h = std::size_t(b.shape.heads), all = h * b.shape.batches;
        const auto q = (std::size_t(batch) * b.shape.queries + std::size_t(sample) * (b.shape.queries - 1) / 2) * h;
        const auto k = (std::size_t(batch) * b.total_keys + std::size_t(sample) * (b.total_keys - 1) / 2) * h;
        CUDA_CHECK(cudaMemcpyAsync(trace.scales.data() + (3 + sample) * all + batch * h,
                                   memory.qe + q, h * sizeof(int), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(trace.scales.data() + (6 + sample) * all + batch * h,
                                   memory.ke + k, h * sizeof(int), cudaMemcpyDeviceToDevice, stream));
      }
    }
  }
}

}
