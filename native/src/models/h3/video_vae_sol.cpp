#include "models/h3/video_vae_sol.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tela::vae {
namespace {

constexpr int kWindow = 16;
constexpr int kBlock = 5;
constexpr int kGlobals = 5;
constexpr int kRing = 2;
constexpr int kTimeShift = 2;
constexpr int kMaxWindows = 64;

std::vector<std::pair<int, int>> spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  for (int i = 0;; ++i) {
    const int lo = std::max(i * size - shift, 0);
    const int hi = std::min((i + 1) * size - shift, n);
    if (hi <= 0) break;
    if (lo < n && hi > lo) out.push_back({lo, hi});
    if (lo >= n) break;
  }
  return out;
}

SolShiftGeometry build_shift(const SolGeometry& g, int shift_space, int shift_time) {
  const int T = g.t, H = g.h, W = g.w, HW = g.hw, block = kBlock;
  SolShiftGeometry out;
  out.ids.assign(std::size_t(g.starts.back()) * 3, 0.f);
  for (int t = 0; t < T; ++t) {
    const int tb = t / block, local_t = t - tb * block;
    const int base = g.starts[tb] + local_t * HW;
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const float ct = 2.f * (float(((t + shift_time) % block) + 0.5f) / block) - 1.f;
        const float cy = 2.f * (float(((y + shift_space) % kWindow) + 0.5f) / kWindow) - 1.f;
        const float cx = 2.f * (float(((x + shift_space) % kWindow) + 0.5f) / kWindow) - 1.f;
        const std::size_t row = std::size_t(base + y * W + x) * 3;
        out.ids[row + 0] = ct;
        out.ids[row + 1] = cy;
        out.ids[row + 2] = cx;
      }
    }
  }

  out.windows_at.resize(std::size_t(g.blocks));
  out.blocks_at.assign(std::size_t(g.blocks), {});
  std::vector<int> done_at(std::size_t(g.blocks), 0);
  for (const auto [t_lo, t_hi] : spans(T, shift_time, block)) {
    std::vector<int> blocks;
    const int b0 = t_lo / block, b1 = (t_hi - 1) / block;
    blocks.push_back(b0);
    if (b1 != b0) blocks.push_back(b1);
    std::vector<int> gk;
    for (int b : blocks)
      for (int i = 0; i < kGlobals; ++i) gk.push_back(g.glob[b * kGlobals + i]);

    // Keep each spatial window independent. This first implementation stores
    // q/k/v for every block in clip-row space; the ring-slot mapping remains
    // available for the later memory-optimized version.
    for (const auto [y_lo, y_hi] : spans(H, shift_space, kWindow)) {
      for (const auto [x_lo, x_hi] : spans(W, shift_space, kWindow)) {
        std::vector<int> q;
        for (int t = t_lo; t < t_hi; ++t) {
          const int tb = t / block, local_t = t - tb * block;
          const int base = g.starts[tb] + local_t * HW;
          for (int y = y_lo; y < y_hi; ++y)
            for (int x = x_lo; x < x_hi; ++x) q.push_back(base + y * W + x);
        }
        std::vector<int> k = q;
        k.insert(k.end(), gk.begin(), gk.end());
        out.windows_at[b1].push_back({std::move(q), std::move(k)});
      }
    }
    for (int b : blocks) done_at[b] = std::max(done_at[b], b1);
  }
  for (int b = 0; b < g.blocks; ++b)
    for (int c = 0; c < g.blocks; ++c)
      if (done_at[c] == b) out.blocks_at[b].push_back(c);
  return out;
}

}  // namespace

SolGeometry build_sol_geometry(int latent_t, int latent_h, int latent_w) {
  SolGeometry g;
  g.t = latent_t; g.h = latent_h; g.w = latent_w; g.hw = latent_h * latent_w;
  g.blocks = (latent_t + kBlock - 1) / kBlock;
  g.globals = kGlobals;
  g.slot_rows = kBlock * g.hw + kGlobals;
  g.starts.resize(std::size_t(g.blocks) + 1);
  for (int b = 0; b <= g.blocks; ++b)
    g.starts[b] = std::min(b * kBlock, latent_t) * g.hw + b * kGlobals;

  g.tok.reserve(std::size_t(latent_t) * g.hw);
  for (int t = 0; t < latent_t; ++t) {
    const int tb = t / kBlock, local_t = t - tb * kBlock;
    const int base = g.starts[tb] + local_t * g.hw;
    for (int y = 0; y < latent_h; ++y)
      for (int x = 0; x < latent_w; ++x) g.tok.push_back(base + y * latent_w + x);
  }
  g.glob.reserve(std::size_t(g.blocks) * kGlobals);
  g.gslot.reserve(std::size_t(g.blocks) * kGlobals);
  for (int b = 0; b < g.blocks; ++b) {
    const int ring_offset = (b % kRing) * g.slot_rows;
    for (int i = 0; i < kGlobals; ++i) {
      const int row = g.starts[b + 1] - kGlobals + i;
      g.glob.push_back(row);
      g.gslot.push_back(row + ring_offset - g.starts[b]);
    }
  }

  // Host tables consumed by the CUDA embed kernel: for each block-major row,
  // which latent token to load (or -1) and which global slot to initialize.
  g.tok_src.assign(std::size_t(g.starts.back()), -1);
  g.global_slot.assign(std::size_t(g.starts.back()), -1);
  for (int i = 0; i < int(g.tok.size()); ++i) g.tok_src[g.tok[i]] = i;
  for (int b = 0; b < g.blocks; ++b)
    for (int i = 0; i < kGlobals; ++i) g.global_slot[g.glob[b * kGlobals + i]] = i;

  g.shifts[0] = build_shift(g, 0, 0);
  g.shifts[1] = build_shift(g, kWindow / 2, kTimeShift);
  for (int si = 0; si < 2; ++si) {
    auto& off = g.window_offsets[si];
    auto& rows = g.window_rows[si];
    auto& koff = g.window_k_offsets[si];
    auto& krows = g.window_k_rows[si];
    off.push_back(0);
    koff.push_back(0);
    for (const auto& by_block : g.shifts[si].windows_at)
      for (const auto& win : by_block) {
        rows.insert(rows.end(), win.q.begin(), win.q.end());
        off.push_back(int(rows.size()));
        g.max_window_q[si] = std::max(g.max_window_q[si], int(win.q.size()));
        krows.insert(krows.end(), win.k.begin(), win.k.end());
        koff.push_back(int(krows.size()));
        g.max_window_k[si] = std::max(g.max_window_k[si], int(win.k.size()));
      }
  }
  for (int b = 0; b < g.blocks; ++b)
    g.max_block_rows = std::max(g.max_block_rows, g.starts[b + 1] - g.starts[b]);
  return g;
}

}  // namespace tela::vae
