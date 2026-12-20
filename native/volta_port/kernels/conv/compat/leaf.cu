#include "core/bump.h"
#include "core/check.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/regions.h"
#include "kernels/conv/conv.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace tela::conv {
namespace {

constexpr int k_chunk_rows = 1024;
constexpr std::size_t k_blas_bytes = std::size_t(4) << 20;

struct Buffers {
  unsigned* status;
  void* blas;
  __half* columns;
  float* sums;
};

Buffers carve(Bump& b, int rows, int inner, int channels, bool direct) {
  TELA_CHECK(rows > 0 && inner > 0 && channels > 0 && inner % 8 == 0 && channels % 8 == 0,
             "convolve: invalid matrix dimensions");
  const auto m = std::size_t(std::min(rows, k_chunk_rows));
  TELA_CHECK(m * inner <= std::numeric_limits<int>::max() && m * channels <= std::numeric_limits<int>::max(),
             "convolve: chunk too large");
  return {b.alloc<unsigned>(1), b.alloc(k_blas_bytes), direct ? nullptr : b.alloc<__half>(m * inner),
          b.alloc<float>(m * channels)};
}

}

std::size_t workspace_bytes(int rows, int inner, int channels, bool direct) {
  auto b = Bump::measure();
  carve(b, rows, inner, channels, direct);
  return b.bytes();
}

void validate_stream(cudaStream_t stream, int device) {
  int current = -1;
  CUDA_CHECK(cudaGetDevice(&current));
  cudaStreamCaptureStatus capture{};
  CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  TELA_CHECK(capture == cudaStreamCaptureStatusNone, "convolve: graph capture is unsupported");
  int owner = current;
  if (stream) CUDA_CHECK(cudaStreamGetDevice(stream, &owner));
  TELA_CHECK(device == current && owner == device && kernels::device_cc(device) == 70,
             "convolve: expected an SM70 stream on the current device");
}

Workspace bind_workspace(void* data, std::size_t bytes, cudaStream_t stream) {
  kernels::end({data, bytes});
  kernels::aligned(data, 256);
  TELA_CHECK(bytes >= 256 + k_blas_bytes, "convolve: invalid workspace");
  int device = -1;
  CUDA_CHECK(cudaGetDevice(&device));
  validate_stream(stream, device);
  gpu::require_device_pointer(data, device);
  CUDA_CHECK(cudaMemsetAsync(data, 0, sizeof(unsigned), stream));
  return {data, bytes, static_cast<unsigned*>(data), stream, device};
}

namespace {

__global__ void im2col_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int width, int channels,
                              int filter, int stride, int out_width, int first) {
  const int row = first + int(blockIdx.x);
  const int top = (row / out_width) * stride;
  const int left = (row % out_width) * stride;
  const int vectors = filter * filter * channels;
  for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
    const int tap = i / channels;
    const int index = (top + tap / filter) * width + left + tap % filter;
    dst[blockIdx.x * vectors + i] = src[index * channels + i % channels];
  }
}

__global__ void epilogue_kernel(const float* __restrict__ sums, const float* __restrict__ bias,
                                const __half* residual, __half* out, int channels, int count,
                                unsigned* __restrict__ status) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float value = sums[i] + bias[i % channels];
  if (residual) value += __half2float(residual[i]);
  const __half rounded = __float2half_rn(value);
  if (!isfinite(value)) atomicOr(status, 1u);
  else if (__hisinf(rounded)) atomicOr(status, 2u);
  out[i] = rounded;
}

int product(int a, int b) {
  TELA_CHECK(a > 0 && b > 0 && a <= std::numeric_limits<int>::max() / b, "convolve: invalid tensor extent");
  return a * b;
}

void validate_buffers(const Input& x, const Weight& w, int rows, int inner, const __half* residual, __half* y) {
  const auto& ws = x.workspace;
  const auto s = x.shape;
  const auto input = product(product(s.n, s.h), product(s.w, s.c)) * sizeof(__half);
  const auto output = product(product(s.n, rows), w.k) * sizeof(__half);
  const kernels::Region regions[] = {{x.codes, input}, {w.codes, product(w.k, inner) * sizeof(__half)},
                            {w.bias, std::size_t(w.k) * sizeof(float)}, {ws.data, ws.bytes},
                            {y, output}, {residual, output}};
  const int count = residual && residual != y ? 6 : 5;
  for (int i = 0; i < count; ++i) {
    const auto a = regions[i];
    kernels::end(a);
    kernels::aligned(a.pointer, 16);
    for (int j = 0; j < i; ++j) kernels::disjoint(a, regions[j]);
    gpu::require_device_pointer(a.pointer, ws.device);
  }
}

}

void convolve(Path path, Format format, const Input& x, const Weight& w, int stride_t, int stride_hw,
              const __half* residual, __half* y, cudaStream_t stream) {
  const Shape s = x.shape;
  const auto& ws = x.workspace;
  TELA_CHECK(path == Path::base && format == Format::fp16 && !x.scale && !w.scale && s.d == 1 && w.t == 1,
             "convolve: SM70 requires one frame, base path and FP16");
  TELA_CHECK((w.r == 1 || w.r == 3) && w.r == w.s && s.h >= w.r && s.w >= w.s &&
             s.c == w.c && (stride_t == 1 || stride_t == 2) && (stride_hw == 1 || stride_hw == 2),
             "convolve: unsupported filter, stride or input shape");
  const int width = (s.w - w.s) / stride_hw + 1;
  const int rows = product((s.h - w.r) / stride_hw + 1, width);
  const int inner = product(w.r * w.s, w.c);
  const bool direct = w.r == 1 && stride_hw == 1;
  TELA_CHECK(ws.data && ws.data == ws.status && reinterpret_cast<std::uintptr_t>(ws.data) % 256 == 0 &&
             ws.stream == stream && ws.bytes >= workspace_bytes(rows, inner, w.k, direct),
             "convolve: missing, insufficient or mismatched workspace");
  validate_stream(stream, ws.device);
  validate_buffers(x, w, rows, inner, residual, y);
  auto b = Bump::over(ws.data, ws.bytes);
  const auto buffers = carve(b, rows, inner, w.k, direct);
  const int pixels = s.h * s.w;
  for (int batch = 0; batch < s.n; ++batch) {
    const auto* src = static_cast<const __half*>(x.codes) + std::size_t(batch) * pixels * s.c;
    for (int first = 0; first < rows; first += k_chunk_rows) {
      const int m = std::min(k_chunk_rows, rows - first);
      if (!direct) {
        im2col_kernel<<<m, 128, 0, stream>>>(reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(buffers.columns),
                                             s.w, s.c / 8, w.r, stride_hw, width, first);
        CUDA_CHECK(cudaGetLastError());
      }
      linear::dense_gemm({.w = w.codes, .x = direct ? src + first * s.c : buffers.columns, .y = buffers.sums,
                          .m = m, .n = w.k, .k = inner, .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F,
                          .compute = CUBLAS_COMPUTE_32F, .min_align = 16, .workspace = buffers.blas,
                          .workspace_bytes = k_blas_bytes}, stream);
      const auto offset = std::size_t(batch * rows + first) * w.k;
      epilogue_kernel<<<blocks_for(m * w.k, 256), 256, 0, stream>>>(
          buffers.sums, w.bias, residual ? residual + offset : nullptr, y + offset, w.k, m * w.k, buffers.status);
      CUDA_CHECK(cudaGetLastError());
    }
  }
}

}
