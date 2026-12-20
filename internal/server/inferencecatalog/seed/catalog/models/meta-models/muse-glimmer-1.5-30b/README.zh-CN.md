# Muse Glimmer 1.5 30B

Meta 开源的 29.6B 稠密多模态推理模型，支持文本与图像输入、最长 1M 上下文窗口、工具调用与思维链推理，采用 52 层混合滑动窗口与全局注意力架构，并官方提供 DFlash-2 块扩散投机解码草稿模型。

## 档位说明

| 档位 | 适用硬件 | 引擎 | 量化 | 说明 |
|---|---|---|---|---|
| `bf16-vllm-nvidia-general` | Ampere 及以上 NVIDIA GPU | vLLM 0.34.0 | BF16 | 默认多卡高并发方案，禁用默认视频预热以兼容 4 × 24 GiB 显存 |
| `q4k-llamacpp-nvidia-24g` | 单张 ≥24 GiB NVIDIA GPU | llama.cpp b13499 | Q4_K | 单卡启用 DFlash-2 投机解码与 Q8_0 KV 缓存，最低单流延迟 |
| `nvfp4-vllm-nvidia-blackwell` | Blackwell（SM100 / SM120） | vLLM 0.34.0 | NVFP4 | 单卡高并发吞吐方案 |
| `bf16-vllm-ascend-910b` | 华为昇腾 910B（CANN 9.3） | vLLM-Ascend 0.34.0rc1 | BF16 | 4 × 32 GiB 910B4 实测支持 ACL Graph、长文本预填充与视觉输入 |

## 实测性能

以下实测记录于 2026-12-19（UTC+8），使用同一评测脚本覆盖单流（chat / code / math）、并发吞吐（max_tokens=256）、长上下文 NIAH 预填充以及工具调用 / 视觉输入功能校验。

### 单卡 GeForce RTX 3090（24 GiB）· `q4k-llamacpp-nvidia-24g`

引擎 `llama.cpp` b13499（`Q4_K` + `mmproj` + `DFlash-2` `draft-n-max=15` + `-ctk q8_0 -ctv q8_0 -c 65536 -np 4`）：

- 单流解码：对话 **76.8 tok/s**、代码 **89.9 tok/s**，短推理题可达 **139–170 tok/s**（相对无投机基线 47.1 tok/s 提升 63%–91%）
- 并发吞吐：C=1 **89.1 tok/s**（TTFT P50 328 ms）；未开启 Q8_0 KV 时 4K 预填充仅 138 tok/s，开启 Q8_0 KV 后 4K 预填充恢复至 **854 tok/s**（6.2×），16K 预填充 **677 tok/s**，4K/16K NIAH 均 100% 命中
- 功能校验：工具调用通过、思维链解析正常

### 4 × GeForce RTX 3090（24 GiB/卡，TP=4）· `bf16-vllm-nvidia-general`

引擎 `vLLM 0.34.0`（`cuda13.0-vllm0.34.0-r1`，`--limit-mm-per-prompt '{"image":4,"video":0}'`）：

- 单流解码：对话 **42.0 tok/s**、代码 **41.8 tok/s**（TTFT 153–168 ms）
- 并发输出总吞吐：C=1 **41.4 tok/s** → C=4 **152.8 tok/s**（单用户 40.0 tok/s）→ C=8 **279.0 tok/s**（单用户 37.1 tok/s，TTFT P50 453 ms）
- 长文本预填充：4K **2,051 tok/s**、16K **2,230 tok/s**，4K/16K NIAH 100% 命中
- 功能校验：工具调用通过、视觉输入通过（TTFT 258 ms）

### 4 × 昇腾 910B4（32 GiB/卡，TP=4）· `bf16-vllm-ascend-910b`

引擎 `vLLM-Ascend 0.34.0rc1`（`cann9.3-910b-vllm0.34.0rc1-r1`，ACL Graph + `torch.compile`）：

- 单流解码：对话 **29.9 tok/s**、代码 **29.6 tok/s**（TTFT 205–249 ms）
- 并发输出总吞吐：C=1 **30.0 tok/s** → C=4 **113.3 tok/s**（单用户 29.2 tok/s）→ C=8 **214.1 tok/s**（单用户 27.8 tok/s，TTFT P50 372 ms）
- 长文本预填充：4K **3,169 tok/s**、16K **3,857 tok/s**，4K/16K NIAH 100% 命中
- 功能校验：工具调用通过、视觉输入通过（TTFT 375 ms）
- **DFlash-2 调优进阶**：搭配 `meta-models/Muse-Glimmer-1.5-30B-assistant`（`num_speculative_tokens=15`）并配置 `fuse_qknorm_rope=false`、`cudagraph_capture_sizes=[1,16,32,64]` 与 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 后，4 × 910B4 单流解码提升至 **chat 42.6 / code 71.8 (2.43×) / math 92.3 tok/s (3.18×)**，C=4 聚合吞吐达 **137.4 tok/s**，16K NIAH 解码达 **132.8 tok/s**。

### 单卡 RTX PRO 6000 Blackwell（96 GiB）· `nvfp4-vllm-nvidia-blackwell`

引擎 `vLLM 0.34.0`（`cuda13.0-vllm0.34.0-r1`，FP8 KV Cache）：

- 单流解码：**71.1–71.7 tok/s**
- 并发输出总吞吐：C=16 **1,013.7–1,029.7 tok/s**
- 长文本预填充：4K–64K **4,387–5,782 tok/s**，4K/16K/32K/64K NIAH 100% 命中
- 功能校验：工具调用通过、视觉输入通过

## 已知限制

- 4 × 24 GiB GPU 上运行 BF16 权重时显存余量紧凑，默认已通过 `--limit-mm-per-prompt '{"image":4,"video":0}'` 关闭视频输入预热；如需视频理解，请在单卡 ≥48 GiB 的硬件上移除该限制。
- 在昇腾 910B 上如需额外启用 DFlash-2 投机解码（`meta-models/Muse-Glimmer-1.5-30B-assistant`），需在 `additional-config` 中关闭 `fuse_qknorm_rope` 并合理配置 `cudagraph_capture_sizes` 以避免融合算子与显存越界。
