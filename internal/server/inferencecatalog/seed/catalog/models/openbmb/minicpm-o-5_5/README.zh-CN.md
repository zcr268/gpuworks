# MiniCPM-o 5.5

MiniCPM-o 5.5 是面壁智能开源的 35B-A3B 混合架构全模态模型（30 层 GDN 线性注意力 + 10 层全局注意力 + SigLIP2 视觉编码器 + Whisper 音频编码器 + CosyVoice2 流式语音合成），同时支持多模态对话（`/v1/chat/completions`）与实时全双工语音交互（`/v1/realtime`）。

## 实测性能

测试日期：2026-12-30/31（UTC+8），`max_model_len=16384`，`enable_thinking=false`，`downsample_mode=4x`。

| 档位 | 硬件 | 形态 | c=1 解码 | c=1 TTFT | c=4 聚合吞吐 | 图像 / 音频 |
|---|---|---|---:|---:|---:|---|
| `bf16-flagos-nvidia-realtime-1x` | 1× NVIDIA H20-3e（80 GiB+ 通用） | 全双工 `/v1/realtime` | 113.0–116.7 ms / 1s 音频单元（约 8.6–8.8× 实时），峰值显存 73.3 GiB (C1) / 74.5 GiB (C4) | — | — | 实测语音流式回复，单卡支持 4 并发全双工会话 |
| `bf16-vllm-ppu-810e` (TP1) | 1× PPU-ZW810E (96 GiB) | Chat (vLLM + PLA) | 175.1 tok/s | 0.039 s | 283.9 tok/s | 0.39 s / 0.20 s（预热后） |
| `bf16-vllm-ppu-810e` (TP2) | 2× PPU-ZW810E (96 GiB) | Chat (vLLM + PLA) | 217.7 tok/s | 0.036 s | 562.4 tok/s | 0.26 s / 0.15 s（预热后） |
| `bf16-flagos-ppu-810e-realtime-1x` | 1× PPU-ZW810E (96 GiB) | 全双工 `/v1/realtime` | 68.0–76.3 ms / 1s 音频单元（约 14× 实时），峰值显存 70.2 GiB | — | — | 实测语音回复与打断全通 |
| `bf16-vllm-ascend-910b-4x` | 4× 昇腾 910B4 (32 GiB) | Chat (vLLM TP4+EP4) | 55.0–58.7 tok/s | 0.203 s | 184.1 tok/s | 1.05 s / 0.57 s |
| `bf16-vllm-hygon-k100-2x` | 2× 海光 K100_AI (64 GiB) | Chat (vLLM TP2) | 50.6–51.3 tok/s | 0.089 s | 165.9–167.2 tok/s | 0.84 s / 0.24 s（预热后） |
| `q3-les-llama-omni-apple` | Apple 芯片 16 GB+（M1+，M4 Max 实测） | 对话 + 全双工 `/v1/realtime`（LES 2.0） | Chat 流式 ~65–70 tok/s，峰值 RSS 9.18–9.33 GiB（物理 6.63 GiB） | 0.53 s | — | 1s 音视频全双工帧 P50 296.8 ms / P95 422.0 ms，首音频 606–758 ms |
| `q3-llama-omni-apple` | Apple 芯片 32 GB+（M1+，M4 Max 实测） | 对话 + 全双工 `/v1/realtime`（全常驻） | `llama-bench` `tg128` 89.8 tok/s、`pp512` 1401.5 tok/s，峰值 RSS 19.7–20.2 GiB | 0.35 s | — | 1s 音视频全双工帧 P50 224.9 ms / P95 298.2 ms，首音频 P50 408 / P95 427 ms（TTS RTF 0.32） |
| `q4km-llama-omni-apple` | Apple 芯片 36 GB+（M1+，M4 Max 实测） | 对话 + 全双工 `/v1/realtime`（全常驻） | `llama-bench` `tg128` 96.5 tok/s、`pp512` 1443.5 tok/s，峰值 RSS 25.3–25.5 GiB | 0.30 s | — | 1s 音视频全双工帧 P50 219.9 ms / P95 307.9 ms，首音频 386–432 ms，实测 OpenAI `tools`/`tool_calls` 全通 |
| `q8-llama-omni-apple` | Apple 芯片 64 GB+（M1+，M4 Max 实测） | 对话 + 全双工 `/v1/realtime`（全常驻） | `llama-bench` `tg128` 80.2 tok/s、`pp512` 1494.1 tok/s，峰值 RSS 40.2 GiB | 0.36 s | — | 1s 音视频全双工帧 P50 220.6 ms / P95 321.3 ms，首音频 400–434 ms |

## 调优说明

- **Apple 芯片（M1–M5，macOS 15+）**：四个档位共用一套通用 `darwin/arm64` 原生 Metal 宿主环境包（`gpuworks/gpuworks-runner:metal15.0-llama-omni2026.12.30-r2`，仅 7.4 MB，内嵌 Metal 3/4 着色器与零依赖原生 Go 桥接 `gpuworks-llama-omni`），单实例同时提供多模态对话（`/v1/chat/completions`，含文本/图像/音频与 OpenAI `tools`/`tool_calls`）与全双工实时语音/视频（`/v1/realtime`，24 kHz PCM16 语音与打断）：
  - **Token2Wav 切 Metal GPU（`OMNI_VOC_DEVICE=gpu:0`）**：将 5 步 DiT + Causal HiFT 声码器从默认 CPU 迁至 Metal GPU，M4 Max 提速 **3.18×**（245.3 → 77.1 ms/s），M1 Max（macOS 15.4.1）提速 **3.46×**（12.73 s → 3.68 s），全双工首音频 P95 延迟从 536 ms 降至 427 ms。
  - **保留原生 `f16` KV cache**：MiniCPM-o 5.5 为混态架构，仅 10 层全局注意力 × 2 KV heads（20 KB/token，16K 上下文仅占 320 MiB）；不量化 KV 可使 `Q4_K_M` 解码吞吐提升 +5.9%（96.5 vs 91.2 tok/s）。
  - **四档统一内存梯度**：`q3-les-llama-omni-apple` 通过 LES 2.0 专家流式（`--moe-slot-bank 256 --moe-decode-window 48`，峰值 RSS 9.18 GiB）让 16–24 GB Mac 也能实时全双工运行；`q3-llama-omni-apple` 面向 32 GB Mac 零 SSD I/O 全常驻；`q4km-llama-omni-apple` 为 36 GB+ Mac 最快均衡档（Metal `Q4_K` SIMD-group 内核比混合 Q3 更快 7.5% 且质量更高）；`q8-llama-omni-apple` 面向 64 GB+ Mac 提供近无损实时体验。
  - **按需组件下载**：通过 `components` 仅下载当前档位对应的单一 LLM GGUF 及 4 个共享多模态辅助目录（约 3.5 GB）。
- **PPU-ZW810E 对话档位**：显式配置 `--mamba-ssm-cache-dtype float32` 激活硬件 PLA GDN 解码路径（`active=pla`），完整支持流式输出、图像和音频理解，单卡单路 175.1 tok/s，双卡 TP2 单路 217.7 tok/s、4 并发聚合 562.4 tok/s。
- **PPU-ZW810E 单卡全双工实时语音**：单张 96 GiB 卡即可常驻全链路（Thinker + Talker + Flow + HiFT + SigLIP + Whisper）并开启图捕获，通过内置轻量桥接直接暴露标准 OpenAI `/v1/realtime` 接口，可直接接入平台实时试验场。
- **昇腾 910B4**：启用 TP4+EP4 与 `FULL_DECODE_ONLY` ACLGraph 捕获（单卡权重 `17.24 GiB`、可用 KV `147,790 tokens`），4 并发聚合吞吐较纯 TP4 提升至 184.1 tok/s，平均 TTFT 降至 0.259 s。
- **海光 K100_AI**：基于 DTK 26.04 运行 BF16 TP2，配合 `--disable-custom-all-reduce` 规避 PCIe P2P 内存句柄异常并开启完整 HIP Decode 图捕获（单卡权重 `34.83 GiB`，显存占用 67%，16K 上下文支持 `28.69×` 并发），文本、图像、音频端到端全通。
