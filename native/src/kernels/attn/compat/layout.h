#pragma once

#include "core/bump.h"
#include "kernels/attn/compat.h"

#include <limits>

namespace tela::attn::compat {

template<class T>
std::size_t span(View<T> view, int rows, Shape s) {
  if (rows == 0) return 0;
  if (!view.data || std::uintptr_t(view.data) % alignof(T))
    throw std::runtime_error("Dense full D128: null or misaligned view");
  const auto limit = std::numeric_limits<std::int64_t>::max() / std::int64_t(sizeof(T));
  const auto extent = [limit](std::int64_t stride, int count) {
    if (stride <= 0 || stride > limit / count)
      throw std::runtime_error("Dense full D128: stride overflow");
    return stride * (count - 1);
  };
  const auto row = extent(view.row_stride, rows), head = extent(view.head_stride, s.heads);
  const auto batch = extent(view.batch_stride, s.batches);
  if (row > limit - head - s.dim || batch > limit - row - head - s.dim)
    throw std::runtime_error("Dense full D128: span overflow");
  const bool by_row = view.head_stride >= s.dim && view.row_stride >= head + s.dim;
  const bool by_head = view.row_stride >= s.dim && view.head_stride >= row + s.dim;
  if ((!by_row && !by_head) || view.batch_stride < row + head + s.dim)
    throw std::runtime_error("Dense full D128: overlapping or unsupported strides");
  const auto bytes = std::size_t(batch + row + head + s.dim) * sizeof(T);
  if (std::uintptr_t(view.data) > std::numeric_limits<std::uintptr_t>::max() - bytes)
    throw std::runtime_error("Dense full D128: pointer span overflow");
  return bytes;
}

}
