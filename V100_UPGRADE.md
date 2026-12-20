# Tela V100 (sm_70) 升级与维护规范

本文件记录将上游 `sfumato-ai/tela` 升级到当前 V100 下游分支时的固定流程，目标是把 V100 优化保持在可追溯、可回退、可逐版本叠加的分层中，而不是继续在单个版本上累积分叉。

## 仓库与分支

- 上游：`https://github.com/sfumato-ai/tela.git`
- 工作区：`E:\Cindy\tela\_research\tela_src\tela-upgrade`
- 当前升级分支：`v100-5.25`（基于上游 tag `v0.5.25`）
- 当前稳定运行目录：`E:\Cindy\tela\_research\tela_src\tela-main`（升级验证通过前不切换）
- 每次官方发版：从新 tag 创建 `v100-<新版本>`，逐层回移 V100 改动；不要直接覆盖当前稳定目录。

## V100 改动分层（从底向上）

1. **SM70 编译与基础适配**
   - CMake：`CMAKE_CUDA_ARCHITECTURES=70`、`TELA_SOLATTN`、`TELA_VAE_FA2SM70`、sm70 源文件筛选
   - `mma.cuh` / `attn/common/ptx.cuh`：`__CUDA_ARCH__ < 750` 的 `m8n8k4` / `m16n8k8` 兼容路径
   - `gpu/profile.cpp`：允许 cc70，Sol attention 仅在 cc70 可用
   - `third_party/solattn`、`third_party/flashattn_sm70`

2. **V100 VAE 路径**
   - 自研原生 FP16 VAE、SolVAE fp16、FA2 sm70、时序分段、token overlap 修复
   - 与上游 5.24 的官方 FP16 VAE（#389）单独对比，不直接覆盖

3. **H3 主链优化**
   - FP16Safe / f32res
   - LoRA fold fp32
   - final head fp32

4. **FP8 路径**
   - FP8 自动识别与 1 字节常驻
   - 运行时 FP32 fold（禁止重新量化回 FP8）
   - `fp8.cu`、FP16/F32 转换内核

5. **Qwen3VL 与底层调度**
   - Qwen3VL f32 路径
   - ring / pinned_uploader / perf / norm / linear 的 V100 适配

6. **集成钩子与功能屏蔽**
   - 上游 CLI / serve / API / 新模型默认采用上游实现
   - V100 不支持的新内核路径给出明确错误或 fallback，不得静默劣化 H3 主链

## 每次上游更新 SOP

1. `git fetch origin --tags`
2. 查看 `git log --oneline <旧tag>..<新tag>` 与 `git diff --stat <旧tag>..<新tag>`，重点检查：
   - `models/h3/dit*`、`video_vae*`、`pipeline.cpp`、`pack.cpp`、`options.cpp`
   - `kernels/attn/*`、`kernels/linear/*`、`kernels/norm/*`
   - `CMakeLists.txt`、`engine/options.cpp`、`apps/tela/*`
3. 从新 tag 创建 `v100-<版本>`，按分层逐层回移
4. 构建 sm70 Release（CUDA 12.8，`CMAKE_CUDA_ARCHITECTURES=70`）
5. 跑回归门禁：
   - INT8 / FP8 `0.4mp/124f` 与基线对比
   - FP8 + LoRA 成片与基线对比
   - `0.6mp/360f`、`0.9mp/360f` 长片
   - `--quant vae-video-dec=fp16`、SolVAE 时序分段
   - 二采 `--latent-upscaler ...:5+1:x2`
   - 音频生成
   - `tela doctor` 在 sm70 显示正常
6. 通过后再更新 `tela-main`、开发文档和阶段备份

## Spark / Sol 注意事项

- `--quant attn-dense=sol` 会让 Sol 接管全部步骤（Sol 内部自带稀疏路由）；同时传 `--spark on` 时 banner 仍显示 Spark，但实际走 Sol，Spark 路由被旁路。
- 需要使用 Spark 时，不要设置 `attn-dense=sol`，并确保 `attn-sparse` 走 `mma_int8`（V100 默认）等 Spark 支持的路径。
- 上游 5.25 的 Spark 修复（#361 SMEM、#458 chunked audio/stats）需要合并，但必须在 V100 上单独验证。
