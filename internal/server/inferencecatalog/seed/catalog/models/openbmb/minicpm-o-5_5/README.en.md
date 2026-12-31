# MiniCPM-o 5.5

MiniCPM-o 5.5 is an open-source 35B-A3B MoE omni-modal model combining a hybrid Qwen3.5-MoE language backbone (30 Gated DeltaNet linear-attention layers + 10 full-attention layers), SigLIP2 vision encoder, Whisper audio encoder, and CosyVoice2 streaming speech talker for both multimodal chat (`/v1/chat/completions`) and real-time full-duplex voice interaction (`/v1/realtime`).

## Measured Performance

Measurement date: 2026-12-30/31 (UTC+8), `max_model_len=16384`, `enable_thinking=false`, `downsample_mode=4x`.

| Profile | Hardware | Mode | c=1 Decode | c=1 TTFT | c=4 Aggregate | Image / Audio |
|---|---|---|---:|---:|---:|---|
| `bf16-flagos-nvidia-realtime-1x` | 1x NVIDIA H20-3e (80 GiB+ GPU) | Full-Duplex `/v1/realtime` | 113.0–116.7 ms / 1 s audio unit (~8.6–8.8x RT), 73.3 GiB (C1) / 74.5 GiB (C4) | — | — | Live spoken reply (4 concurrent sessions on 1 GPU) |
| `bf16-vllm-ppu-810e` (TP1) | 1x PPU-ZW810E (96 GiB) | Chat (vLLM + PLA) | 175.1 tok/s | 0.039 s | 283.9 tok/s | 0.39 s / 0.20 s (warm) |
| `bf16-vllm-ppu-810e` (TP2) | 2x PPU-ZW810E (96 GiB) | Chat (vLLM + PLA) | 217.7 tok/s | 0.036 s | 562.4 tok/s | 0.26 s / 0.15 s (warm) |
| `bf16-flagos-ppu-810e-realtime-1x` | 1x PPU-ZW810E (96 GiB) | Full-Duplex `/v1/realtime` | 68.0–76.3 ms / 1 s audio unit (~14x real-time), 70.2 GiB peak VRAM | — | — | Live spoken reply + barge-in verified |
| `bf16-vllm-ascend-910b-4x` | 4x Ascend 910B4 (32 GiB) | Chat (vLLM TP4+EP4) | 55.0–58.7 tok/s | 0.203 s | 184.1 tok/s | 1.05 s / 0.57 s |
| `bf16-vllm-hygon-k100-2x` | 2x Hygon K100_AI (64 GiB) | Chat (vLLM TP2) | 50.6–51.3 tok/s | 0.089 s | 165.9–167.2 tok/s | 0.84 s / 0.24 s (warm) |
| `q3-les-llama-omni-apple` | Apple Silicon 16 GB+ (M1+, measured on M4 Max) | Chat + Full-Duplex `/v1/realtime` (LES 2.0) | ~65–70 tok/s (chat stream), 9.18–9.33 GiB peak RSS (6.63 GiB phys) | 0.53 s | — | 1s duplex unit P50 296.8 ms / P95 422.0 ms; first audio 606–758 ms |
| `q3-llama-omni-apple` | Apple Silicon 32 GB+ (M1+, measured on M4 Max) | Chat + Full-Duplex `/v1/realtime` (Resident) | 89.8 tok/s (`llama-bench` `tg128`), `pp512` 1401.5 tok/s, 19.7–20.2 GiB RSS | 0.35 s | — | 1s duplex unit P50 224.9 ms / P95 298.2 ms; first audio P50 408 ms / P95 427 ms (TTS RTF 0.32) |
| `q4km-llama-omni-apple` | Apple Silicon 36 GB+ (M1+, measured on M4 Max) | Chat + Full-Duplex `/v1/realtime` (Resident) | 96.5 tok/s (`llama-bench` `tg128`), `pp512` 1443.5 tok/s, 25.3–25.5 GiB RSS | 0.30 s | — | 1s duplex unit P50 219.9 ms / P95 307.9 ms; first audio 386–432 ms; OpenAI `tools`/`tool_calls` verified |
| `q8-llama-omni-apple` | Apple Silicon 64 GB+ (M1+, measured on M4 Max) | Chat + Full-Duplex `/v1/realtime` (Resident) | 80.2 tok/s (`llama-bench` `tg128`), `pp512` 1494.1 tok/s, 40.2 GiB RSS | 0.36 s | — | 1s duplex unit P50 220.6 ms / P95 321.3 ms; first audio 400–434 ms |

## Key Tuning Notes

- **Apple Silicon (M1–M5, macOS 15+)**: All four profiles run a single universal `darwin/arm64` native Metal package (`gpuworks/gpuworks-runner:metal15.0-llama-omni2026.12.30-r2`, 7.4 MB, embedded Metal 3/4 shaders + zero-dependency Go bridge `gpuworks-llama-omni`) exposing both `/v1/chat/completions` (text, image, audio, OpenAI `tools`/`tool_calls`) and full-duplex `/v1/realtime` (24 kHz PCM16 voice + video + barge-in) on one loaded instance. Key optimizations:
  - **Metal GPU Token2Wav (`OMNI_VOC_DEVICE=gpu:0`)**: Moves the 5-step DiT + Causal HiFT vocoder from CPU to Metal GPU, achieving **3.18x speedup on M4 Max** (245.3 -> 77.1 ms/s) and **3.46x speedup on M1 Max** (12.73 s -> 3.68 s), cutting full-duplex first-audio P95 latency from 536 ms to 427 ms.
  - **Native `f16` KV cache**: MiniCPM-o 5.5 has only 10 full-attention layers x 2 KV heads (20 KB/token; 320 MiB at 16K context). Keeping native `f16` KV instead of `q8_0` yields +5.9% higher `Q4_K_M` decode throughput (96.5 vs 91.2 tok/s).
  - **Four unified-memory tiers**: `q3-les-llama-omni-apple` streams MoE experts via LES 2.0 (`--moe-slot-bank 256 --moe-decode-window 48`, 9.18 GiB RSS) to unlock full-duplex real-time on 16–24 GB Macs; `q3-llama-omni-apple` fits 100% resident on 32 GB Macs; `q4km-llama-omni-apple` is the fastest balanced tier on 36 GB+ Macs (Metal `Q4_K` SIMD-group kernels run 7.5% faster than mixed Q3 while raising quality); `q8-llama-omni-apple` provides near-lossless real-time quality on 64 GB+ Macs.
  - **Selective component download**: Each profile downloads only its own LLM GGUF plus the 4 shared auxiliary subdirectories (~3.5 GB total) via `components`.
- **PPU-ZW810E Chat**: Passing `--mamba-ssm-cache-dtype float32` activates the hardware PLA GDN decode path (`active=pla`), delivering +39% higher single-stream speed and 2.25x higher concurrent throughput than non-batched chat servers, with full SSE streaming, image, and audio support.
- **PPU-ZW810E Full-Duplex Realtime**: Fits Thinker + Talker + Flow + HiFT + SigLIP + Whisper with CUDA graphs on a single 96 GiB PPU-ZW810E card and exposes standard OpenAI `/v1/realtime` via the bundled lightweight bridge for direct use in GPUWorks Realtime Playground.
- **Ascend 910B4**: TP4+EP4 with `FULL_DECODE_ONLY` ACLGraph capture (`17.24 GiB/NPU` weights, `147,790` KV tokens) improves c=4 throughput from 176.5 tok/s (plain TP4) to 184.1 tok/s and lowers average TTFT from 0.307 s to 0.259 s.
- **Hygon K100_AI**: Runs BF16 TP2 on DTK 26.04 with `--disable-custom-all-reduce` (avoiding PCIe P2P handle failures) and full HIP decode graph capture (`34.83 GiB/DCU` weights, 67% VRAM, `28.69x` concurrency at 16K context), supporting text, image, and audio end-to-end.
