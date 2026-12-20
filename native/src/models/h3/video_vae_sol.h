#pragma once

#include <cstdint>
#include <vector>

namespace tela::vae {

// Mirrors ComfyUI NonCausalViT3DDecoder geometry. Indices are row indices into
// the block-major residual stream unless explicitly called a ring slot.
struct SolWindow {
  std::vector<int> q;  // query token rows
  std::vector<int> k;  // q rows + global rows of involved blocks
};

struct SolShiftGeometry {
  // 3 coordinates per residual row; global rows keep zeros (no rotation).
  std::vector<float> ids;
  // windows_at[b]: individual local windows that become ready when block b is processed.
  // Each window stays separate so tokens cannot attend across windows.
  std::vector<std::vector<SolWindow>> windows_at;
  // blocks_at[b]: residual blocks whose post-attention can run after block b.
  std::vector<std::vector<int>> blocks_at;
};

struct SolGeometry {
  int t = 0, h = 0, w = 0, hw = 0;
  int blocks = 0, globals = 0, slot_rows = 0;
  std::vector<int> starts;  // size blocks+1
  std::vector<int> tok;     // token rows in (t,y,x) order, clip-row space
  std::vector<int> glob;    // global rows, block by block, clip-row space
  std::vector<int> gslot;   // global rows mapped into ring-slot space
  std::vector<int> tok_src;        // size starts.back(); latent token index or -1 for global
  std::vector<int> global_slot;    // size starts.back(); 0..4 for global rows, -1 otherwise
  // Flattened window indices for CUDA: for each shift, window offsets and row lists.
  std::vector<int> window_offsets[2];  // size window_count+1
  std::vector<int> window_rows[2];     // concatenation of each window's q rows
  std::vector<int> window_k_offsets[2];
  std::vector<int> window_k_rows[2];
  int max_window_q[2] = {0, 0};
  int max_window_k[2] = {0, 0};
  int max_block_rows = 0;
  SolShiftGeometry shifts[2];
};

SolGeometry build_sol_geometry(int latent_t, int latent_h, int latent_w);

}  // namespace tela::vae
