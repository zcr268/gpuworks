# Muse Glimmer 1.5 30B

Meta's 29.6B dense multimodal reasoning model supporting text and image inputs, up to 1M context length, tool calling, and chain-of-thought reasoning. It uses 52 layers of interleaved sliding-window and full attention and ships with an official DFlash-2 block-diffusion draft model for speculative decoding.

## Profiles

| Profile | Target hardware | Engine | Quantization | Notes |
|---|---|---|---|---|
| `bf16-vllm-nvidia-general` | Ampere+ NVIDIA GPUs | vLLM 0.34.0 | BF16 | Balanced multi-GPU serving; disables video warmup by default for 4 × 24 GiB cards |
| `q4k-llamacpp-nvidia-24g` | Single 24 GiB+ NVIDIA GPU | llama.cpp b13499 | Q4_K | Single-GPU DFlash-2 speculative decoding with Q8_0 KV cache for lowest single-stream latency |
| `nvfp4-vllm-nvidia-blackwell` | Blackwell (SM100 / SM120) | vLLM 0.34.0 | NVFP4 | High-concurrency single-GPU serving |
| `bf16-vllm-ascend-910b` | Huawei Ascend 910B (CANN 9.3) | vLLM-Ascend 0.34.0rc1 | BF16 | Verified on 4 × 32 GiB Ascend 910B4 with ACL Graph, long-context prefill, and vision |

## Benchmark results

Recorded on 2026-12-19 (UTC+8) using a unified benchmark harness covering single-stream (chat / code / math), concurrent throughput (`max_tokens=256`), long-context NIAH prefill, and tool-calling / vision checks.

### Single GeForce RTX 3090 (24 GiB) · `q4k-llamacpp-nvidia-24g`

Engine `llama.cpp` b13499 (`Q4_K` + `mmproj` + `DFlash-2` `draft-n-max=15` + `-ctk q8_0 -ctv q8_0 -c 65536 -np 4`):

- Single-stream decode: **76.8 tok/s** (chat), **89.9 tok/s** (code), and **139–170 tok/s** on short reasoning prompts (+63%–91% over the 47.1 tok/s non-speculative baseline)
- Prefill & concurrency: C=1 **89.1 tok/s** (TTFT p50 328 ms); Q8_0 KV cache restores 4K prefill from 138 tok/s to **854 tok/s** (6.2×) and achieves **677 tok/s** at 16K with 100% NIAH pass at 4K/16K
- Functional checks: tool calling passed, reasoning parsing passed

### 4 × GeForce RTX 3090 (24 GiB per GPU, TP=4) · `bf16-vllm-nvidia-general`

Engine `vLLM 0.34.0` (`cuda13.0-vllm0.34.0-r1`, `--limit-mm-per-prompt '{"image":4,"video":0}'`):

- Single-stream decode: **42.0 tok/s** (chat), **41.8 tok/s** (code), TTFT **153–168 ms**
- Concurrent aggregate throughput: C=1 **41.4 tok/s** → C=4 **152.8 tok/s** (40.0 tok/s/user) → C=8 **279.0 tok/s** (37.1 tok/s/user, TTFT p50 453 ms)
- Prefill: 4K **2,051 tok/s**, 16K **2,230 tok/s**, 100% NIAH pass at 4K/16K
- Functional checks: tool calling passed, vision input passed (TTFT 258 ms)

### 4 × Ascend 910B4 (32 GiB per NPU, TP=4) · `bf16-vllm-ascend-910b`

Engine `vLLM-Ascend 0.34.0rc1` (`cann9.3-910b-vllm0.34.0rc1-r1`, ACL Graph + `torch.compile`):

- Single-stream decode: **29.9 tok/s** (chat), **29.6 tok/s** (code), TTFT **205–249 ms**
- Concurrent aggregate throughput: C=1 **30.0 tok/s** → C=4 **113.3 tok/s** (29.2 tok/s/user) → C=8 **214.1 tok/s** (27.8 tok/s/user, TTFT p50 372 ms)
- Prefill: 4K **3,169 tok/s**, 16K **3,857 tok/s**, 100% NIAH pass at 4K/16K
- Functional checks: tool calling passed, vision input passed (TTFT 375 ms)
- **DFlash-2 speculative tuning**: pairing with `meta-models/Muse-Glimmer-1.5-30B-assistant` (`num_speculative_tokens=15`), `fuse_qknorm_rope=false`, `cudagraph_capture_sizes=[1,16,32,64]`, and `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` lifts 4 × 910B4 single-stream decode to **42.6 (chat) / 71.8 (code, 2.43×) / 92.3 tok/s (math, 3.18×)**, C=4 aggregate to **137.4 tok/s**, and 16K NIAH decode to **132.8 tok/s**.

### Single RTX PRO 6000 Blackwell (96 GiB) · `nvfp4-vllm-nvidia-blackwell`

Engine `vLLM 0.34.0` (`cuda13.0-vllm0.34.0-r1`, FP8 KV cache):

- Single-stream decode: **71.1–71.7 tok/s**
- Concurrent aggregate throughput: C=16 **1,013.7–1,029.7 tok/s**
- Prefill: 4K–64K **4,387–5,782 tok/s**, 100% NIAH pass across 4K/16K/32K/64K
- Functional checks: tool calling passed, vision input passed

## Known limitations

- Running BF16 weights on 4 × 24 GiB GPUs leaves tight headroom; `--limit-mm-per-prompt '{"image":4,"video":0}'` is enabled by default to avoid startup OOM during video encoder warmup. Remove this flag on 48 GiB+ GPUs if video input is required.
- Enabling DFlash-2 speculative decoding (`meta-models/Muse-Glimmer-1.5-30B-assistant`) on Ascend 910B requires disabling `fuse_qknorm_rope` in `additional-config` and sizing `cudagraph_capture_sizes` appropriately for the 16-token verification batch.
