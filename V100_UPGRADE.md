# Tela V100 (sm_70) 升级与维护规范

本文件记录将上游 `sfumato-ai/tela` 升级到当前 V100 下游分支时的固定流程，目标是把 V100 优化保持在可追溯、可回退、可逐版本叠加的分层中，而不是继续在单个版本上累积分叉。

## 当前状态（2026-12-20）

- 升级分支：`v100-5.25`，基于上游 tag `v0.5.25`，已编译通过 `tela.exe`。
- 关键提交：
  - `c63cb54`：导入 5.20 上的 V100 改动
  - `9ea2e0d`：5.25 合并 WIP
  - `72655ff`：补齐 5.25 接口并首次链接 sm70 `tela-cli`
  - `d45eaf2`：LiteCa bank、非 Sol attention dtype 桥接、Sol banner/HUD 修复
  - 后续默认 Sol / Spark 告警提交见 `git log --oneline`
- 默认 attention：sm70 且链接了 Sol 时，`gpu::pick` 默认 `dense=sol, sparse=sol`，不需要再手动传 `--quant attn-dense=sol`。
- 稳定运行目录 `E:\Cindy\tela\_research\tela_src\tela-main` 尚未切换，切换前需确认收尾项。

### 已验证项

- INT8 / FP8 `0.4mp/124f` 冒烟通过；默认 Sol 成片与显式 `--quant attn-dense=sol` 一致。
- FP8 `0.6mp/360f`（总 483 s）、`0.9mp/360f`（总 816 s）长片通过。
- INT8 音频生成、二采 `--latent-upscaler ...:5+1:x2` 通过。
- Spectral：`0.4mp/124f --spectral on` 通过，渲染 66.4 s（DiT 35.1 s）。
- TAEH3 preview：sm70 原生 TAE 解码预览通过；模型位于 `E:/models/vae_approx/taeh3_decoder_int8.safetensors`（官方 HF 直连超时时可用 hf-mirror 下载）。
- LiteCa：已接入 FP16Safe，`accum_banks_f16_scaled` 直接读 fp16 输出并按缩放域累加到已有 f32 bank，无额外显存；12 步测试 `c` 系数正常，跳过步约 239 ms。
- `tela serve`：启动、`/health`、`/metrics`、`/v1/models`、`POST /v1/videos`、状态轮询、`/v1/videos/{id}/content` 下载通过；成片视频流与 CLI 一致。
  - 单次请求 `options` 不允许覆盖 `vram-budget` 等服务端全局选项，需在启动 serve 时配置。
  - 显式 checkpoint 不在模型根目录时，`/v1/models` 的 active fallback 条目 capability 为空；启动时加 `--models E:/models` 可补齐。
- FP8 + `:fold` LoRA 快速路径（2026-12-23）：严格限定在 `model.fp8_blocks` 且全部为标准 LoRA factor 的场景，使用 V100 FP16 Tensor Core 逐个计算 delta 并累加到同一个 FP32 缓冲（支持多 LoRA），再用融合 kernel 完成 FP8 反量化 + delta 相加 + FP16/BF16 写出；DoRA/LoHa/LoKr/diff 或含 row slice / GEMM 失败整体回退原精确 FP32 fold。`TELA_FP8_FOLD_FAST=0` 可退回旧路径。V100 0.4MP/124f 单 LoRA 实测 DiT 56.74s → 51.59s（-5.15s，-9.1%）；22f 双 LoRA（turbo_v4:0.75 + H3_Combat_V2:0.5）DiT 19.92s → 12.73s（-7.19s，-36.1%）；峰值显存不变；INT8 成片 MD5 与备份旧内核一致。改前全量备份：`E:\Cindy\tela\_backup\tela-v100-sm70-full-20261223-fp8fold`。后续计划（暂不实施）：delta 缓冲降为 FP16、方案二激活侧低秩旁路，详见 `tela-v100-优化开发文档.md` §4.11。
- Spark int8 路径：已修复 FP16Safe 下的 dtype 错误，成片不再输出噪点；但 V100 上慢于 Sol。

### 已知限制 / 未完成

- V100 Spark 只有 int8/fp8 实现，sm70 上没有原生 int8 MMA，走软件模拟 `mma_m16n8k32_s8_emul`，比 Sol 慢约 3 倍；sm70 选 Spark 时会输出告警。官方 Spark-H3 BF16 内核只支持 SM80/86/89/90/100/120，没有 SM70；若要 V100 fp16 Spark 需新写 Volta 原生 FP16 Tensor Core 内核。
- 5.25 新模型/入口（Ideogram4、TaoMate-RefVSR、extend/dub/guidance/SLG 等）尚未逐个做 V100 实机回归。
- 主树 `tela-main` 尚未切换到 5.25。

## 仓库与分支

- 上游：`https://github.com/sfumato-ai/tela.git`
- 工作区：`E:\Cindy\tela\_research\tela_src\tela-upgrade`
- 当前升级分支：`v100-5.25`（基于上游 tag `v0.5.25`）
- 当前稳定运行目录：`E:\Cindy\tela\_research\tela_src\tela-main`（升级验证通过前不切换）
- 每次官方发版：从新 tag 创建 `v100-<新版本>`，逐层回移 V100 改动；不要直接覆盖当前稳定目录。

## V100 改动分层（从底向上）

1. **SM70 编译与基础适配**
   - CMake：`CMAKE_CUDA_ARCHITECTURES=70`、`TELA_SOLATTN`、`TELA_VAE_FA2SM70`、sm70 源文件筛选
   - `mma.cuh` / `attn/common/ptx.cuh`：`__CUDA_ARCH__ < 750` 的 `m8n8k4` / `m16n8k8`/`m16n8k16` 兼容路径
   - `gpu/profile.cpp`：cc70 标记 tested，sm70 默认 Sol，Sol 仅在 cc70 可用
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

6. **5.25 新功能适配**
   - Spectral / TAE preview / LiteCa 已适配并在 V100 验证
   - FP16Safe 非 Sol attention 前后做原地 fp16↔bf16 桥接（仅 Sol 内核直接吃 fp16）
   - LiteCa 在 FP16Safe 中通过 fp16 直读 fp32 bank 累加，`×16`/`×128` 还原缩放域
   - `engine/banner.cpp` + HUD 不再把全局 Sol 误标为 Spark

7. **集成钩子与功能屏蔽**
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
   - Spectral `--spectral on`、LiteCa `--step-cache liteca`（>=10 步）、TAE preview
   - `tela serve`：`/health` + `/v1/videos` 任务创建/轮询/内容下载
   - `tela doctor` 在 sm70 显示 supported
6. 通过后再更新 `tela-main`、开发文档和阶段备份

## 5.25 合并经验（下次升级重点检查）

- `hessian_h3.h` 在 5.25 改名为 `hessian.h`。
- `perf::State` 移除了旧 `phases` / `qkv_chunk` / `attn_gate` / `mlp_gate` 字段，统一走 `record_fusion` / `OffReason`；合并时需同步旧 V100 profiling 代码。
- `video_vae.h` 新增 `Encoder::release_gpu/weights_bytes`、`Decoder::is_float_checkpoint`；官方 encoder 有 prepared-weight 缓存，V100 旧 VAE 需补接口。
- `ptx.cuh::mma_f16_f16` 为 sm70 补了 `mma_m16n8k16_f16` 模拟分支，解决 Ideogram4 sm70 编译错误。
- `plan::Settings` 增加 `Variant::spark`、`StepCache::liteca`、`format/StepView` 等；`dit.cpp` 使用三方合并后需重新检查所有 FP16Safe/f32res/FP8 分支是否覆盖新增字段。
- FP16Safe 的 `qkv_fp16/out_fp16` 只有 `attn_sol.cu` 认识；其他 attention 路径必须做原地 dtype 转换。
- LiteCa 的 module hook 在 `run_block_impl` 中，任何绕过它的快速路径（fp16safe/f32res）都必须补 hook 或禁用该路径。

## Spark / Sol 注意事项

- sm70 默认 `dense=sol, sparse=sol`；Sol 内部自带稀疏路由，接管全部步骤。
- 同时传 `--spark on` 时，若仍在 Sol 路径，会告警提示 `--spark` 被绕过；这不是故障。
- 真正走 Spark 需显式 `--quant attn-dense=int8 --quant attn-sparse=int8 --spark on`；V100 上会告警说明 int8 MMA 为软件模拟且明显慢于 Sol。
- 上游 5.25 的 Spark 修复（#361 SMEM、#458 chunked audio/stats）已合并；官方 Spark-H3 BF16 内核面向 SM80+，V100 若要 fp16 Spark 需单独开发 Volta 原生内核并重新评估相对 Sol 的收益。
