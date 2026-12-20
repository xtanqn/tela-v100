#include "kernels/linear/compat/a16.h"
#include "kernels/linear/compat/layout.h"
#include "kernels/common/regions.h"

#include "core/check.h"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.cuh"

#include <math_constants.h>
#include <cmath>

namespace tela::linear::compat::a16 {
using kernels::Region;
using kernels::aligned;
using kernels::disjoint;
using kernels::buffers;
namespace {

constexpr int threads = 256;

struct Snapshot {
  __half* codes;
  int* exponent;
  unsigned* status;
  float *mantissa, *bias;
};

Snapshot carve_weight(Bump& b, int n, int k) {
  validate({1, n, k, 1});
  return {b.alloc<__half>(std::size_t(n) * k), b.alloc<int>(n), b.alloc<unsigned>(n),
          b.alloc<float>(n), b.alloc<float>(n)};
}

struct Scratch {
  __half* x;
  int* exponent;
  unsigned* status;
  void* workspace;
};

Scratch carve_scratch(Bump& b, Plan p) {
  validate(p.shape);
  const int rows = std::min(p.shape.m, p.shape.chunk_rows);
  return {b.alloc<__half>(std::size_t(rows) * p.shape.k), b.alloc<int>(rows),
          b.alloc<unsigned>(rows), b.alloc(p.workspace_bytes)};
}

void validate_binding(Binding b, bool preparing = false) {
  int device = -1;
  CUDA_CHECK(cudaGetDevice(&device));
  if (!b.version || !b.generation || device != b.device)
    throw std::runtime_error("A16: source version, arena generation and current device must match binding");
  if (preparing && b.stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(b.stream, &capture));
    if (capture == cudaStreamCaptureStatusNone) {
      int owner = -1;
      CUDA_CHECK(cudaStreamGetDevice(b.stream, &owner));
      if (owner != device) throw std::runtime_error("A16: foreign-device stream");
    }
  }
}

int grid(std::size_t count) { return int(std::min<std::size_t>((count + threads - 1) / threads, 65535)); }

template<class T> __device__ float value(T x) { return float(x); }
template<> __device__ float value(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ float power_scale(float value, int exponent) {
  if (exponent >= -126 && exponent <= 127)
    return __fmul_rn(value, __uint_as_float(std::uint32_t(exponent + 127) << 23));
  return scalbnf(value, exponent);
}

template<class T, bool Rotate, bool diagnostics>
__global__ void pack(const T* x, __half* y, int* exponent, unsigned* status, int cols) {
  __shared__ float peaks[threads / 32];
  __shared__ float rotation[Rotate ? 16 * k_convrot_group16_smem_stride : 1];
  __shared__ unsigned flags[threads / 32];
  const int tid = threadIdx.x;
  const auto offset = std::size_t(blockIdx.x) * cols;
  float peak = 0.f;
  unsigned bad = 0;
  for (int c = tid; c < cols; c += threads) {
    const float v = value(x[offset + c]);
    if (!isfinite(v)) bad |= nonfinite;
    peak = fmaxf(peak, fabsf(v));
  }
  peak = kernels::block_reduce_max<threads>(peak, peaks);
  int exp = 0;
  if (isfinite(peak) && peak > 0.f) frexpf(peak, &exp);
  exp -= 11;
  if (!tid) exponent[blockIdx.x] = exp;
  if constexpr (Rotate) {
    const int lane = tid % 16, group = tid / 16;
    for (int tile = group; tile < cols / 256; tile += 16) {
      float v[16];
      const auto at = offset + tile * 256 + lane * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float original = value(x[at + j]);
        v[j] = power_scale(original, -exp);
        if (!isfinite(v[j])) bad |= overflow;
        if constexpr (diagnostics) if (original != 0.f && v[j] == 0.f) bad |= range_loss;
      }
      rotate_group16(v, rotation + group * k_convrot_group16_smem_stride,
                     lane, group % 2 ? 0xffff0000u : 0x0000ffffu);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        y[at + j] = __float2half_rn(v[j]);
        const float back = __half2float(y[at + j]);
        if (!isfinite(v[j]) || !isfinite(back)) bad |= overflow;
        if constexpr (diagnostics)
          if (isfinite(v[j]) && (!isfinite(back) || (v[j] != 0.f && fabsf(back - v[j]) > fabsf(v[j]) * 0.001f)))
            bad |= range_loss;
      }
    }
  } else {
    for (int c = tid; c < cols; c += threads) {
      const float original = value(x[offset + c]);
      const float v = power_scale(original, -exp);
      y[offset + c] = __float2half_rn(v);
      const float back = __half2float(y[offset + c]);
      if (!isfinite(v) || !isfinite(back)) bad |= overflow;
      if constexpr (diagnostics)
        if ((original != 0.f && v == 0.f) || (isfinite(v) && (!isfinite(back) ||
            (v != 0.f && fabsf(back - v) > fabsf(v) * 0.001f)))) bad |= range_loss;
    }
  }
  for (int d = 16; d; d /= 2) bad |= __shfl_xor_sync(0xffffffffu, bad, d);
  if (tid % 32 == 0) flags[tid / 32] = bad;
  __syncthreads();
  if (!tid) {
    unsigned row = 0;
    for (int w = 0; w < threads / 32; ++w) row |= flags[w];
    status[blockIdx.x] = row;
  }
}

__global__ void decode(const std::int8_t* source, __half* out, std::size_t count) {
  for (auto i = std::size_t(blockIdx.x) * threads + threadIdx.x; i < count; i += std::size_t(gridDim.x) * threads)
    out[i] = __int2half_rn(source[i]);
}

__global__ void metadata(const float* scale, const __nv_bfloat16* bias, Snapshot out, int n, bool coded) {
  for (int c = blockIdx.x * threads + threadIdx.x; c < n; c += gridDim.x * threads) {
    unsigned bad = coded ? 0 : out.status[c];
    const float s = coded ? scale[c] : 1.f;
    const float b = bias ? __bfloat162float(bias[c]) : 0.f;
    if (!isfinite(s) || s <= 0.f) bad |= invalid_scale;
    if (!isfinite(b)) bad |= nonfinite;
    int exponent = 0;
    out.mantissa[c] = frexpf(s, &exponent);
    out.bias[c] = b;
    out.exponent[c] = (coded ? 0 : out.exponent[c]) + exponent;
    out.status[c] = bad;
  }
}

template<class Out>
__global__ void finish(const float* product, Out* y, const int* xe, const unsigned* xs,
                       Prepared w, unsigned* status, std::size_t count, int n, NumericPolicy policy, unsigned* warnings) {
  for (auto i = std::size_t(blockIdx.x) * threads + threadIdx.x; i < count; i += std::size_t(gridDim.x) * threads) {
    const int r = i / n, c = i % n;
    unsigned bad = xs[r] | w.status[c];
    const unsigned approximate = bad & range_loss;
    if (policy == NumericPolicy::diagnostic && approximate) atomicOr(warnings, approximate);
    if (policy != NumericPolicy::strict) bad &= ~unsigned(range_loss);
    float z = __fadd_rn(power_scale(__fmul_rn(product[i], w.mantissa[c]), xe[r] + w.exponent[c]), w.bias[c]);
    if (!isfinite(z)) bad |= overflow;
    if constexpr (std::is_same_v<Out, __nv_bfloat16>) {
      const auto rounded = __float2bfloat16_rn(z);
      if (!isfinite(__bfloat162float(rounded))) bad |= overflow;
      y[i] = bad ? __float2bfloat16_rn(CUDART_NAN_F) : rounded;
    } else y[i] = bad ? CUDART_NAN_F : z;
    if (bad) atomicOr(status, bad);
  }
}

Prepared prepared(Snapshot w, int n, int k, bool rotate, Binding b, void* memory, std::size_t bytes) {
  return {w.codes, w.exponent, w.status, w.mantissa, w.bias, n, k, rotate, b, memory, bytes};
}

template<class In, bool diagnostics>
void pack_rows(const In* x, Scratch b, int rows, int cols, bool rotate, cudaStream_t stream) {
  if (rotate) pack<In, true, diagnostics><<<rows, threads, 0, stream>>>(x, b.x, b.exponent, b.status, cols);
  else pack<In, false, diagnostics><<<rows, threads, 0, stream>>>(x, b.x, b.exponent, b.status, cols);
  CUDA_CHECK(cudaGetLastError());
}

template<class In, class Out>
void run(Plan p, const Prepared& w, Binding binding, const In* x, Out* y,
          unsigned* status, void* scratch, std::size_t bytes, Trace trace) {
  const auto need = scratch_bytes(p);
  const auto s = p.shape;
  validate_trace(trace, s);
  validate_binding(binding);
  if (binding != w.binding || s.n != w.n || s.k != w.k || bytes < need || (w.rotate && s.k % 256) ||
      p.bf16_output != std::is_same_v<Out, __nv_bfloat16> || w.bytes != weight_bytes(w.n, w.k))
    throw std::runtime_error("A16: stale binding, incompatible shape or insufficient scratch");
  aligned(w.memory, 256);
  auto snapshot_bump = Bump::over(w.memory, w.bytes);
  const auto expected = carve_weight(snapshot_bump, w.n, w.k);
  if (w.codes != expected.codes || w.exponent != expected.exponent || w.status != expected.status ||
      w.mantissa != expected.mantissa || w.bias != expected.bias)
    throw std::runtime_error("A16: corrupt snapshot layout");
  const Region input{x, std::size_t(s.m) * s.k * sizeof(In)}, output{y, std::size_t(s.m) * s.n * sizeof(Out)};
  const Region arena{scratch, need}, snapshot{w.memory, w.bytes}, result{status, sizeof(unsigned)};
  switch (p.policy) {
    case NumericPolicy::normal: case NumericPolicy::strict: break;
    case NumericPolicy::diagnostic:
      if (!p.warnings) throw std::runtime_error("A16: diagnostic policy requires warnings");
      break;
    default: throw std::runtime_error("A16: invalid numeric policy");
  }
  if (p.warnings) {
    aligned(p.warnings, alignof(unsigned));
    for (Region r : {input, output, arena, snapshot, result}) disjoint({p.warnings, sizeof(unsigned)}, r);
    gpu::require_device_pointer(p.warnings, binding.device);
  }
  buffers(output, arena, {input, snapshot, result}, alignof(Out));
  aligned(x, alignof(In));
  aligned(status, alignof(unsigned));
  for (Region r : {input, output, arena, snapshot}) disjoint(result, r);
  for (Region r : {input, output, arena, snapshot, result}) gpu::require_device_pointer(r.pointer, binding.device);
  auto bump = Bump::over(scratch, bytes);
  const auto b = carve_scratch(bump, p);
  CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(unsigned), binding.stream));
  if (p.warnings) CUDA_CHECK(cudaMemsetAsync(p.warnings, 0, sizeof(unsigned), binding.stream));
  record(trace.weights, binding.stream);
  for (int row = 0; row < s.m;) {
    const auto events = trace.chunks.empty() ? ChunkEvents{} : trace.chunks[row / s.chunk_rows];
    const int rows = std::min(s.chunk_rows, s.m - row);
    if (p.policy == NumericPolicy::normal) pack_rows<In, false>(x + std::size_t(row) * s.k, b, rows, s.k, w.rotate, binding.stream);
    else pack_rows<In, true>(x + std::size_t(row) * s.k, b, rows, s.k, w.rotate, binding.stream);
    record(events.input, binding.stream);
    if constexpr (std::is_same_v<Out, float>) {
      auto* product = y + std::size_t(row) * s.n;
      dense_gemm({.w = w.codes, .x = b.x, .y = product, .m = rows, .n = s.n, .k = s.k,
                  .ab_type = CUDA_R_16F, .workspace = b.workspace, .workspace_bytes = p.workspace_bytes}, binding.stream);
      record(events.product, binding.stream);
      finish<<<grid(std::size_t(rows) * s.n), threads, 0, binding.stream>>>(product, product, b.exponent, b.status, w,
                                                                         status, std::size_t(rows) * s.n, s.n, p.policy, p.warnings);
    } else {
      auto product_bump = bump.fork();
      auto* product = product_bump.alloc<float>(std::size_t(std::min(s.chunk_rows, s.m)) * s.n);
      dense_gemm({.w = w.codes, .x = b.x, .y = product, .m = rows, .n = s.n, .k = s.k,
                  .ab_type = CUDA_R_16F, .workspace = b.workspace, .workspace_bytes = p.workspace_bytes}, binding.stream);
      record(events.product, binding.stream);
      finish<<<grid(std::size_t(rows) * s.n), threads, 0, binding.stream>>>(product, y + std::size_t(row) * s.n,
          b.exponent, b.status, w, status, std::size_t(rows) * s.n, s.n, p.policy, p.warnings);
    }
    CUDA_CHECK(cudaGetLastError());
    record(events.output, binding.stream);
    row += rows;
  }
}

__global__ void rms(const float* x, const __nv_bfloat16* weight, float* y, int cols, float eps) {
  __shared__ float scratch[threads / 32];
  const auto offset = std::size_t(blockIdx.x) * cols;
  float peak = sqrtf(eps);
  for (int c = threadIdx.x; c < cols; c += threads) {
    const float v = x[offset + c];
    peak = fmaxf(peak, isfinite(v) ? fabsf(v) : CUDART_INF_F);
  }
  peak = kernels::block_reduce_max<threads>(peak, scratch);
  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += threads) {
    const float z = x[offset + c] / peak;
    ss = fmaf(z, z, ss);
  }
  const float inverse = rsqrtf(kernels::block_reduce_sum<threads>(ss, scratch) / cols + (eps / peak) / peak);
  for (int c = threadIdx.x; c < cols; c += threads)
    y[offset + c] = isfinite(peak) ? (x[offset + c] / peak) * inverse * (weight ? __bfloat162float(weight[c]) : 1.f) : CUDART_NAN_F;
}

}

std::size_t weight_bytes(int n, int k) {
  auto b = Bump::measure();
  carve_weight(b, n, k);
  return b.bytes();
}

std::size_t scratch_bytes(Plan p) {
  auto b = Bump::measure();
  carve_scratch(b, p);
  if (p.bf16_output) b.alloc<float>(std::size_t(std::min(p.shape.m, p.shape.chunk_rows)) * p.shape.n);
  return b.bytes();
}

Prepared prepare(const Weight& s, Binding binding, void* memory, std::size_t bytes) {
  const auto need = weight_bytes(s.rows, s.cols);
  validate_binding(binding, true);
  if (bytes < need || s.cols % 256 || s.rank || s.group_size || s.hadamard || s.w_scale || s.lora_up ||
      s.lora_down || s.smooth_scale || s.block_scale || s.scale_stride)
    throw std::runtime_error("A16: insufficient snapshot or unsupported ConvRot metadata");
  aligned(memory, 256);
  aligned(s.scale, 4);
  aligned(s.bias, 2);
  disjoint({memory, need}, {s.codes, std::size_t(s.rows) * s.cols});
  disjoint({memory, need}, {s.scale, std::size_t(s.rows) * 4});
  if (s.bias) disjoint({memory, need}, {s.bias, std::size_t(s.rows) * 2});
  for (const void* pointer : std::initializer_list<const void*>{memory, s.codes, s.scale})
    gpu::require_device_pointer(pointer, binding.device);
  if (s.bias) gpu::require_device_pointer(s.bias, binding.device);
  auto b = Bump::over(memory, bytes);
  const auto w = carve_weight(b, s.rows, s.cols);
  decode<<<grid(std::size_t(s.rows) * s.cols), threads, 0, binding.stream>>>(
      static_cast<const std::int8_t*>(s.codes), w.codes, std::size_t(s.rows) * s.cols);
  CUDA_CHECK(cudaGetLastError());
  metadata<<<grid(s.rows), threads, 0, binding.stream>>>(s.scale, s.bias, w, s.rows, true);
  CUDA_CHECK(cudaGetLastError());
  return prepared(w, s.rows, s.cols, true, binding, memory, need);
}

Prepared prepare(const __nv_bfloat16* source, const __nv_bfloat16* bias, int n, int k,
                 Binding binding, void* memory, std::size_t bytes) {
  const auto need = weight_bytes(n, k);
  validate_binding(binding, true);
  if (bytes < need) throw std::runtime_error("A16: insufficient snapshot");
  aligned(memory, 256);
  aligned(source, 2);
  disjoint({memory, need}, {source, std::size_t(n) * k * 2});
  if (bias) { aligned(bias, 2); disjoint({memory, need}, {bias, std::size_t(n) * 2}); }
  gpu::require_device_pointer(memory, binding.device);
  gpu::require_device_pointer(source, binding.device);
  if (bias) gpu::require_device_pointer(bias, binding.device);
  auto b = Bump::over(memory, bytes);
  const auto w = carve_weight(b, n, k);
  pack<__nv_bfloat16, false, true><<<n, threads, 0, binding.stream>>>(source, w.codes, w.exponent, w.status, k);
  CUDA_CHECK(cudaGetLastError());
  metadata<<<grid(n), threads, 0, binding.stream>>>(nullptr, bias, w, n, false);
  CUDA_CHECK(cudaGetLastError());
  return prepared(w, n, k, false, binding, memory, need);
}

void multiply(Plan p, const Prepared& w, Binding b, const float* x, float* y, unsigned* status, void* scratch, std::size_t bytes, Trace trace) {
  run(p, w, b, x, y, status, scratch, bytes, trace);
}
void multiply(Plan p, const Prepared& w, Binding b, const __nv_bfloat16* x, float* y, unsigned* status, void* scratch, std::size_t bytes, Trace trace) {
  run(p, w, b, x, y, status, scratch, bytes, trace);
}
void multiply(Plan p, const Prepared& w, Binding b, const float* x, __nv_bfloat16* y, unsigned* status, void* scratch, std::size_t bytes, Trace trace) {
  run(p, w, b, x, y, status, scratch, bytes, trace);
}
void multiply(Plan p, const Prepared& w, Binding b, const __nv_bfloat16* x, __nv_bfloat16* y, unsigned* status, void* scratch, std::size_t bytes, Trace trace) {
  run(p, w, b, x, y, status, scratch, bytes, trace);
}

void rms_norm(const float* x, const __nv_bfloat16* weight, float* y, int rows, int cols, float eps, cudaStream_t stream) {
  validate({rows, cols, 1, 1});
  if (!std::isfinite(eps) || eps <= 0.f) throw std::runtime_error("A16 RMSNorm: invalid epsilon");
  aligned(x, 4);
  aligned(y, 4);
  disjoint({x, std::size_t(rows) * cols * 4}, {y, std::size_t(rows) * cols * 4});
  if (weight) { aligned(weight, 2); disjoint({y, std::size_t(rows) * cols * 4}, {weight, std::size_t(cols) * 2}); }
  int device = -1;
  CUDA_CHECK(cudaGetDevice(&device));
  gpu::require_device_pointer(x, device);
  gpu::require_device_pointer(y, device);
  if (weight) gpu::require_device_pointer(weight, device);
  rms<<<rows, threads, 0, stream>>>(x, weight, y, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

}
