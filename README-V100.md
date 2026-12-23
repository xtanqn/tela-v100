# tela-v100（非官方 V100 / sm70 分支）

本仓库是 [sfumato-ai/tela](https://github.com/sfumato-ai/tela) v0.5.25 的 **Tesla V100 / sm70 定制分支**，由个人维护，**非官方发布**。上游引擎版权与许可归 ScrapeGraphAI Inc. (Sfumato AI) 所有，沿用 **BUSL-1.1**，见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。

## 与上游的主要差异

- 原生 Volta `sm_70` 构建（CUDA 12.8，`-DCMAKE_CUDA_ARCHITECTURES=70`），集成 `TELA_SOLATTN=ON` 与 `TELA_VAE_FA2SM70=ON`；sm70 默认 `dense=sol, sparse=sol`，`--spark on` 在默认 Sol 下会被绕过并告警。
- FP8 检查点自动识别与 1-byte 常驻存储 + 按块 FP16 反量化；严格 FP8 路径增加 `fold_fp8_fast`（FP16 Tensor Core delta GEMM + 融合 FP8 反量化加法，支持多 LoRA delta 累加），INT8 与通用 `lora::fold` 默认行为不变；`TELA_FP8_FOLD_FAST=0` 可回退旧精确路径。
- SolVAE `is_float_checkpoint` 兼容 `decoder.blocks.*` 命名，FP16Safe FP16↔BF16 attention dtype 桥接，LiteCa FP16Safe 接入。
- **原生 INT8 / W8A16 与分块 Sol-Attn**：`--quant dit=int8` 保留 1-byte INT8 权重常驻显存（约 18.1 GiB），在线向量化 INT8→FP16 后由 `cuBLASLtMatmul(CUDA_R_16F, CUBLAS_COMPUTE_32F)` 走 Volta FP16 Tensor Core；`chunked.cu` 增加 BSHD 布局的 sm70 Sol-Attn / 稠密 CSR 分块注意力路径，修复 `dit=int8` 下 `qkv_chunk` 的画质崩坏。旧 `dit=bf16` 与 FP8 常驻路径逐位不变；`TELA_SM70_INT8_TC=0` 回退旧 `dp4a`，`TELA_SM70_ATTN=off` 回退旧分块路径。
- 配套客户端：[xtanqn/TelaDesktop-v100](https://github.com/xtanqn/TelaDesktop-v100)（应用版本 0.16.0），支持导入本仓库的官方布局 zip 或作为 `-EngineDir` 输入。

## 已知限制

- 不内置 CodecOPSD codec_gazer DLL，`doctor` 中 `codec_gazer=false`，`--ref-tokens codec` 不可用；未改动 `LICENSE.LGPL-2.1` 与 `THIRD_PARTY_NOTICES.txt` 合规声明。
- 不支持 ComfyUI `asym_w4a8_int8` 4-bit codebook 量化检查点。
- 仅针对 sm70 / CUDA 12.8 构建与验证；官方安装包与商业授权请见上游仓库。

## 构建

Windows x64，VS 2022 Community + CUDA 12.8 + CMake + Ninja：

```bat
cmake -S native -B build-sm70 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=70 ^
  -DCMAKE_C_COMPILER=cl ^
  -DCMAKE_CXX_COMPILER=cl ^
  -DTELA_SOLATTN=ON ^
  -DTELA_VAE_FA2SM70=ON ^
  -DTELA_TESTS=OFF ^
  -DTELA_ROOFLINE_BENCH=OFF
cmake --build build-sm70 --target tela-cli tela tela_w4a4 --parallel 8
cmake --install build-sm70 --prefix stage
```

Installation 产物布局对齐官方：`bin/`（`tela.exe`、`tela.dll`、`tela_w4a4.dll`、`cudart64_12.dll`、`cublasLt64_12.dll`）、`lib/`、`assets/`、`presets/`、`include/`，并附 `LICENSE`、`THIRD_PARTY_NOTICES.txt`、`LICENSE.LGPL-2.1`。

## 版本配套

| 本仓库 Release | 引擎版本 | 客户端 |
|---|---|---|
| `v0.5.25-v100.1` | `0.5.25` (abi v5) | `TelaDesktop-v100 v0.16.0-v100.1` |
| `v0.5.25-v100.2`（含 W8A16 / 分块修复） | `0.5.25` (abi v5) | `TelaDesktop-v100 v0.16.0-v100.2` |

详细构建、验证、发布流程见 `V100_UPGRADE.md` 与 `E:\Cindy\tela\tela-v100-开源发布文档.md`。
