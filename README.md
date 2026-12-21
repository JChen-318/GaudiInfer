<div align="center">

# GaudiInfer

**A high-performance native C++ multimodal inference engine purpose-built for Intel® Gaudi®2**

Native C++ on SynapseAI · Direct MME + SRAM · Custom TPC kernels · LLM/VLM · Image & Video Diffusion · Unified Studio WebUI

[![Hardware](https://img.shields.io/badge/hardware-Intel%20Gaudi2-0071C5)](#requirements)
[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#build)
[![SDK](https://img.shields.io/badge/SynapseAI-1.24-6E40C9)](#requirements)
[![API](https://img.shields.io/badge/API-OpenAI%20%2F%20ComfyUI-10A37F)](#api)
[![Models](https://img.shields.io/badge/models-Muse--1.5--30B%20%7C%20Mistral5--95B%20%7C%20Qwen4--35B--A3B%20%7C%20Qwen3.8--Flash--Next%20%7C%20Qwen3.8--27B%20%7C%20H3-FF6A00)](#models)

**English** · [简体中文](README.zh-CN.md)

</div>

---

GaudiInfer (`g2e` in the code) runs native C++ LLM/VLM and multimodal diffusion inference engines on a **single Intel Gaudi2 (96 GiB HBM2E)** card — directly on SynapseAI + custom TPC-C kernels + Direct MME/SRAM execution, with zero PyTorch or Python on the inference path:

- **Muse-Glimmer-1.5-30B (FP8 + DFlash2-b16 + VeriCompact)** — **Direct-SCAL** prefill & decode (~5 s warm-up), up to **256K-token context** (FP8 KV + 3L NoPE VeriCompact default ON, eliminating long-context drafter cliff with `+40%–+180%` speedup), peak **`8,243 tok/s`** prefill (`8,197 tok/s` @ 16K, `5,038 tok/s` @ 128K), **`221.0 tok/s`** mean decode across 512–128K (**`152–312 tok/s`**, `250.5 tok/s` @ 32K, `162.6 tok/s` @ 128K, up to `370–650 tok/s` on structured/copy workloads), lossless hybrid in-HBM SWA-checkpoint LCP prefix reuse, and native `<atem:function_calls>` / reasoning parsing (`g2e_muse15_server`, default `:8007`).
- **NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano, 95.2B / 6.7B active MXFP4 512E MoE + 32L GDP + 8L Sparse MQA + Built-in MTP-3)** — **0-Synapse Direct-SCAL** prefill & decode (~3 s warm-up), up to **1M-token context** (only ~10 GiB KV at full 1M), **100% lossless** BF16 DSA indexer + BF16 `lm_head` + exact pure-VPU Top-2048, sustained **`5,115–5,230 tok/s`** prefill from 8K through 256K (`50.46 s` TTFT @ 256K), **`125–204 tok/s`** single-stream decode (`13.0–21.1 ms` ITL across 512–256K), lossless adaptive batching (**`320–366 tok/s`** @ `C=4`, **`478–500 tok/s`** @ `C=8`), and Tekken v15 `[THINK]` / tool-call parsing (`g2e_mistral5_server` / `g2e_server`).
- **Qwen4-35B-A3B-FP8 (40L MoE 256E top-8 + Hybrid-4/8 MTP+DFlash2 + Vision)** — up to **1M-token context**, Rolling-SRAM sparse QSA prefill (`25.8K tok/s` @ 256K, `24.6K tok/s` @ 512K, `352 MiB` Synapse workspace enabling 1M + 512K coexistence in HBM), lossless Hybrid-4/8 speculative decoding (`11.6–14.2 ms` ITL, `152–202 tok/s` across 512–512K over OpenAI API; up to `270–377 tok/s` on code/math), and 5s SSE prefill keep-alive (`g2e_server`).
- **Qwen3.8-Flash-Next (48L MoE 512E top-10 NVFP4 + Host-RAM PLE + DFlash2 + Vision)** — up to **256K-token context**, native NVFP4 Rolling-SRAM MoE with `12.4K tok/s` prefill and flat `134.4 tok/s` 6-workload average decode through 128K (`g2e_server`).
- **Qwen3.8-27B (FP8 + DSpeed / DSpine-b16 + Vision)** — 262K-context LLM/VLM with R=32 tree / DSpine speculative decoding and continuous batching (`g2e_server`).
- **Inkling-2-Mini (Looped NVFP4/MXFP8 MoE + DSpark + Vision)** — up to 1M-token context with configurable on-device BF16 caching (`g2e_server`, see [docs/inkling2.md](docs/inkling2.md)).
- **Qwen-Image-2.1-Turbo (FP8 DiT + BF16 VAE/VLM)** — 8-step text-to-image & 1–4 reference image editing (`g2e_qwen21_server`).
- **MiniMax-H3-Image (33.1B FP8 DiT + 2D VAE)** — 6-step PDD 2K / 4K (16 MP) text-to-image & 1–16 reference image editing (`g2e_h3_image_server`).
- **MiniMax-H3 Video + Stereo Audio (FP8 DiT + 3D VideoVAE + AudioVAE)** — T2VA / I2VA / FL2VA video-audio generation with runtime-swappable 4-step & 8-step Turbo LoRA (`g2e_h3_server`, `g2e_h3_cli`).
- **GaudiInfer Studio & Monitor WebUI (`:8002`)** — unified bilingual (中文 / English) workbench with real-time Gaudi2 hardware telemetry, live Host-RAM prefix-cache budget control, one-click single-card engine switching, persistent media gallery, and cross-model handoff.

## Highlights

| | |
|---|---|
| ⚡ **Fast single-stream decoding** | DSpine drafter proposes 16 tokens per round and the target verifies them in one forward pass. Greedy and sampled requests are both speculative; sampled requests use rejection sampling, so the output distribution is unchanged. |
| 🚀 **Continuous batching** | Dynamic slots share one KV budget. Each scheduler step runs decode rounds first, then prefill in FIFO order. Verification and drafting of up to 8 requests are batched into single forwards. |
| 📚 **Long context** | Up to **262,144 tokens**. FP8 SDPA prefill attention and a custom masked-softmax kernel for verification. Optional FP8 KV cache (`G2E_KV_FP8=1`) doubles capacity. |
| 🧠 **Prefix cache** | Host-memory LRU of KV chunks and GDN/drafter state snapshots, with a pinned-memory pool and background pinning. Multi-turn agent sessions skip almost all of the re-prefill. |
| 🔧 **Custom TPC kernels** | TPC-C kernels written for this model: GDN (gated delta-net) recurrence in WY form and single-token decode, fused RMSNorm + FP8 quantization, gated norm + quantization, SiLU-multiply + quantization, masked softmax, causal conv. |
| 🌐 **OpenAI-compatible server** | `/v1/chat/completions` and `/v1/completions` with streaming, a C++ tokenizer and Jinja chat template (identical to HF), the Qwen3 tool-call parser, an optional reasoning parser, usage stats with `cached_tokens`, and image input. |

## Performance

### Muse-Glimmer-1.5-30B (FP8 + DFlash2-b16 + VeriCompact, 512 to 128K, up to 256K Context)

Measured with **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** on a single Gaudi2 card over the OpenAI-compatible API (`Muse-Glimmer-1.5-30B` on `:8007`, Direct-SCAL FP8 target + FP8 KV + DFlash2-b16 + 3-layer NoPE **VeriCompact** enabled by default, concurrency 1, 9 prompt lengths from 512 to 131,072 tokens). **All 9 runs succeeded.** Raw CSV: [docs/benchmarks/muse15-30b_llm_speedtest_512-128k.csv](docs/benchmarks/muse15-30b_llm_speedtest_512-128k.csv).

| Peak prefill | 32K TTFT | 128K TTFT | Decode (512–128K) | Inter-token latency (mean) |
|:---:|:---:|:---:|:---:|:---:|
| **8,243 tok/s**<br><sub>8K prompt (`8,197` @ 16K)</sub> | **4.42 s**<br><sub>7,619 tok/s</sub> | **26.23 s**<br><sub>5,038 tok/s</sub> | **221.0 tok/s**<br><sub>152.3–312.1 across 512–128K</sub> | **25.4 ms**<br><sub>22.6–30.7 ms through 128K</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m15-prefill-dark.svg">
  <img alt="Muse-Glimmer-1.5-30B prefill throughput from 512 to 128K" src="docs/images/m15-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m15-decode-dark.svg">
  <img alt="Muse-Glimmer-1.5-30B decode throughput from 512 to 128K" src="docs/images/m15-decode-light.svg" width="760">
</picture>

- **VeriCompact lossless long-context speculation (default ON)**: Standard DFlash2-b16 loses distant context past its 2048-token sliding window. VeriCompact scores block-mean keys across 3 global NoPE guide layers (`[23, 31, 39]`) to compact `[0, cpos)` into `M=2048` (`sink=64 + dist=1024 + local=960`) on-device (`~5.0 GiB` HBM, zero target-distribution change), keeping single-stream decode at **`152.3–312.1 tok/s`** all the way to **128K** (`250.5 tok/s` @ 32K, `162.6 tok/s` @ 128K; **256K** also verified live at `150.5 tok/s`).
- **Direct-SCAL FP8 prefill + hybrid in-HBM SWA-checkpoint prefix reuse**: Sustained **`5,038–8,243 tok/s`** steady-state prefill from 2K through 128K (the 512 and 1,024 rows in the table below include one-time cold SDPA recipe compilation on first hit). Multi-turn agent/tool-call sessions reuse `[0, LCP)` in HBM with 39-layer SWA ring checkpoints (`78 MiB` D2D restore in `~0.1 ms`), hitting **99% prefix cache** and **`47–158 ms`** TTFT on follow-up turns.

| Prompt (tokens) | TTFT | Inter-token | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512* | 1,104 ms | 24.65 ms | 490.34 | 312.13 |
| 1,024* | 4,675 ms | 29.48 ms | 221.12 | 268.27 |
| 2,048 | 431 ms | 23.08 ms | 5,339.87 | 267.18 |
| 4,096 | 574 ms | 22.63 ms | 8,119.57 | 198.30 |
| 8,192 | 1,063 ms | 23.08 ms | 8,242.53 | 212.02 |
| 16,384 | 2,087 ms | 24.82 ms | 8,196.96 | 152.31 |
| 32,768 | 4,423 ms | 24.85 ms | 7,619.12 | 250.50 |
| 65,536 | 10.22 s | 25.12 ms | 6,541.20 | 165.56 |
| 131,072 | 26.23 s | 30.69 ms | 5,037.77 | 162.57 |

<sub>\* 512 and 1,024 runs reflect first-hit cold SDPA recipe compilation; warm steady-state TTFT at 512–1K is under 200 ms.</sub>

### NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano MXFP4 MoE, 512 to 256K, up to 1M Context)

Measured with **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** on a single Gaudi2 card over the OpenAI-compatible API (`mistral5-nano-95b`, 0-Synapse Direct-SCAL MXFP4 MoE, 100% lossless BF16 DSA indexer + BF16 `lm_head`, built-in MTP-3 speculation, concurrency 1, 10 prompt lengths from 512 to 262,144 tokens). **All 10 runs succeeded.** Raw CSV: [docs/benchmarks/mistral5-nano-95b_llm_speedtest_512-256k.csv](docs/benchmarks/mistral5-nano-95b_llm_speedtest_512-256k.csv).

| Peak prefill | 128K TTFT | 256K TTFT | Decode (512–256K) | Inter-token latency (mean) |
|:---:|:---:|:---:|:---:|:---:|
| **5,230 tok/s**<br><sub>8K prompt (`5,213` @ 256K)</sub> | **26.98 s**<br><sub>4,878 tok/s</sub> | **50.46 s**<br><sub>5,213 tok/s</sub> | **153.0 tok/s**<br><sub>125.0–203.5 across 512–256K</sub> | **17.3 ms**<br><sub>13.0–21.1 ms through 256K</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m5-prefill-dark.svg">
  <img alt="NemoChonk-Nano-95B-A7B prefill throughput from 512 to 256K" src="docs/images/m5-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m5-decode-dark.svg">
  <img alt="NemoChonk-Nano-95B-A7B decode throughput from 512 to 256K" src="docs/images/m5-decode-light.svg" width="760">
</picture>

- **0-Synapse Direct-SCAL & 100% lossless long context**: Rolling-SRAM MXFP4 Prefill MoE + BF16 DSA indexer + 6-stage pigeonhole-bracketed pure-VPU exact IEEE-754 Top-2048 sustains **5,115–5,230 tok/s** from 8K all the way to **256K** (`50.46 s` TTFT at 256K; **512K** also verified live at **4,412–4,474 tok/s** / `114–119 s` TTFT). Because only 8+1 MQA layers carry KV caches (`kv_heads=1`), a full **1M-token** context occupies only **~10 GiB** of HBM, leaving room for >3M tokens across concurrent slots.
- **Flat lossless decode & high-throughput concurrency**: Built-in MTP-3 keeps single-stream decode at **125.0–203.5 tok/s** (`13.0–21.1 ms` ITL across 512–256K, `125.0 tok/s` at 256K). Under concurrent load, lossless adaptive batching (`G2E_M5_MTP_MAX_BATCH=5`) delivers **320–366 tok/s** at `C=4` (batched MTP-3) and **478–500 tok/s** at `C=8` (`16.1–16.8 ms` ITL).
- **Fast host prefix cache**: Coalesced 32-layer GDP + MQA KV host snapshots with reusable 64 MiB pinned DMA staging skip redundant prefill on multi-turn sessions.

| Prompt (tokens) | TTFT | Inter-token | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 442 ms | 13.03 ms | 1,318.00 | 195.74 |
| 1,024 | 507 ms | 13.82 ms | 2,200.63 | 203.54 |
| 2,048 | 667 ms | 16.20 ms | 3,252.93 | 157.68 |
| 4,096 | 961 ms | 17.67 ms | 4,428.21 | 148.55 |
| 8,192 | 1,604 ms | 17.97 ms | 5,230.24 | 156.31 |
| 16,384 | 3,183 ms | 18.05 ms | 5,217.08 | 140.65 |
| 32,768 | 6,485 ms | 17.70 ms | 5,114.98 | 141.49 |
| 65,536 | 12.87 s | 18.07 ms | 5,127.86 | 130.86 |
| 131,072 | 26.98 s | 19.60 ms | 4,878.38 | 130.63 |
| 262,144 | 50.46 s | 21.11 ms | 5,213.29 | 124.97 |

### Qwen4-35B-A3B-FP8 (512 to 512K, up to 1M Context)

Measured with **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** on a single Gaudi2 card over the OpenAI-compatible API (`qwen4-35b-a3b`, Hybrid-4/8 MTP+DFlash2 adaptive speculation, Rolling-SRAM sparse QSA prefill, concurrency 1, 11 prompt lengths from 512 to 524,288 tokens). **All 11 runs succeeded.** Raw CSV: [docs/benchmarks/qwen4-35b-a3b_llm_speedtest_512-512k.csv](docs/benchmarks/qwen4-35b-a3b_llm_speedtest_512-512k.csv).

| Peak prefill | 128K TTFT | 512K TTFT | Decode (512–512K) | Inter-token latency (mean) |
|:---:|:---:|:---:|:---:|:---:|
| **25,830 tok/s**<br><sub>256K prompt</sub> | **5.26 s**<br><sub>25,656 tok/s</sub> | **22.28 s**<br><sub>24,560 tok/s</sub> | **179.5 tok/s**<br><sub>152.5–201.6 across 512–512K</sub> | **13.1 ms**<br><sub>11.6–14.2 ms through 512K</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4m-prefill-dark.svg">
  <img alt="Qwen4-35B-A3B prefill throughput from 512 to 512K" src="docs/images/q4m-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4m-decode-dark.svg">
  <img alt="Qwen4-35B-A3B decode throughput from 512 to 512K" src="docs/images/q4m-decode-light.svg" width="760">
</picture>

- **Ultra-flat long-context prefill**: Rolling-SRAM QSA indexing + VPU 128-bit lane-mask BF16 tile selection sustains **24.2K–25.8K tok/s** across 64K–512K over HTTP, while keeping the Synapse QSA workspace at **352 MiB** (enabling a 1M slot + 512K slot to coexist in 96 GiB HBM with zero evictions and 5/5 Passkey recall up to 1M tokens in `38.5 s` warm TTFT).
- **Consistent low-latency decoding**: Hybrid-4/8 joint draft tree (MTP root + DFlash2 long chain) keeps ITL within **11.6–14.2 ms** from 512 to 512K (`152.5 tok/s` at 512K) and reaches **246–270 tok/s** on code and **349–377 tok/s** on math reasoning.

| Prompt (tokens) | TTFT | Inter-token | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 499 ms | 12.14 ms | 1,039.53 | 198.32 |
| 1,024 | 511 ms | 11.58 ms | 2,046.53 | 201.62 |
| 2,048 | 538 ms | 13.06 ms | 3,876.15 | 193.86 |
| 4,096 | 612 ms | 13.08 ms | 6,834.18 | 172.74 |
| 8,192 | 749 ms | 13.36 ms | 11,231.15 | 181.24 |
| 16,384 | 995 ms | 12.76 ms | 17,004.32 | 176.07 |
| 32,768 | 1,621 ms | 12.82 ms | 21,381.08 | 161.13 |
| 65,536 | 2,795 ms | 12.87 ms | 24,186.24 | 187.72 |
| 131,072 | 5,258 ms | 13.53 ms | 25,655.62 | 177.76 |
| 262,144 | 10.66 s | 14.24 ms | 25,829.67 | 171.98 |
| 524,288 | 22.28 s | 14.23 ms | 24,559.69 | 152.48 |

### Qwen3.8-Flash-Next (NVFP4 MoE + DFlash2, 54-Run All-Workloads Suite)

Measured with the all-workloads sequence test of **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** on one Gaudi2 card (`qwen3.8-flash-next`, 48L 512E NVFP4 MoE + Host-RAM PLE + DFlash2 drafter, concurrency 1, 6 workloads × 9 prompt lengths from 512 to 131,072 tokens). **All 54 runs succeeded.** Raw CSV: [docs/benchmarks/qwen3.8-flash-next_llm_speedtest_54runs.csv](docs/benchmarks/qwen3.8-flash-next_llm_speedtest_54runs.csv).

| Decode, single stream | Inter-token latency (mean) | Peak prefill | 128K-token prompt, first token |
|:---:|:---:|:---:|:---:|
| **134.4 tok/s**<br><sub>6-workload average, 124–160 (peak 207)</sub> | **25.1 ms**<br><sub>24.8–25.5 across workloads</sub> | **12,390 tok/s**<br><sub>32K prompt</sub> | **11.8 s**<br><sub>General workload (11,276 tok/s)</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4e-prefill-dark.svg">
  <img alt="Qwen3.8-Flash-Next prefill throughput by prompt length" src="docs/images/q4e-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4e-decode-workload-dark.svg">
  <img alt="Qwen3.8-Flash-Next decode throughput by workload" src="docs/images/q4e-decode-workload-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4e-decode-length-dark.svg">
  <img alt="Qwen3.8-Flash-Next decode throughput by prompt length" src="docs/images/q4e-decode-length-light.svg" width="760">
</picture>

- **Flat long-context decoding**: sparse QSA attention + Direct MME/SRAM execution keeps median decode throughput flat at **137.8–145.2 tok/s** from 4K all the way to **128K** (`139.9 tok/s` median at 128K).
- **Fast long prefill**: tiled sparse QSA sustains **10.8K–12.0K tok/s** across 16K–128K (peaking at **12,390 tok/s** at 32K) — **2.2× faster** at 128K than dense 27B attention.

**By workload**

| Workload | Decode (tok/s) | vs General | TTFT mean | Inter-token mean |
|---|---:|---:|---:|---:|
| General | 131.21 | baseline | 2,585 ms | 25.04 ms |
| Code | 125.50 | -4.4% | 2,659 ms | 24.82 ms |
| Structured JSON | 160.49 | +22.3% | 2,663 ms | 25.47 ms |
| Prose & QA | 133.88 | +2.0% | 3,509 ms | 25.46 ms |
| Doc QA | 124.19 | -5.3% | 3,493 ms | 25.03 ms |
| Math & Logic | 130.98 | -0.2% | 2,662 ms | 24.99 ms |

**By prompt length** (mean of the 6 workloads; decode: median)

| Prompt (tokens) | TTFT | Inter-token | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 328 ms | 23.25 ms | 1,865 | 149.6 |
| 1,024 | 407 ms | 22.79 ms | 3,190 | 113.0 |
| 2,048 | 462 ms | 23.99 ms | 4,955 | 126.9 |
| 4,096 | 690 ms | 24.23 ms | 6,984 | 137.8 |
| 8,192 | 1,035 ms | 25.05 ms | 8,875 | 140.9 |
| 16,384 | 1,654 ms | 25.21 ms | 10,754 | 145.2 |
| 32,768 | 3,357 ms | 25.91 ms | 10,808 | 130.9 |
| 65,536 | 5,786 ms | 27.28 ms | 11,971 | 137.8 |
| 131,072 | 12.64 s | 28.48 ms | 10,931 | 139.9 |

<details>
<summary><b>All 54 runs (Qwen3.8-Flash-Next)</b></summary>

**General**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 245.79 | 23.22 | 2,133.07 | 141.48 |
| 1,024 | 221.56 | 23.67 | 4,771.00 | 145.36 |
| 2,048 | 347.61 | 24.12 | 6,044.15 | 129.50 |
| 4,096 | 443.07 | 24.57 | 9,527.58 | 129.34 |
| 8,192 | 788.18 | 24.97 | 10,530.92 | 129.39 |
| 16,384 | 1353.78 | 25.28 | 12,358.75 | 119.84 |
| 32,768 | 2697.20 | 24.92 | 12,390.30 | 125.71 |
| 65,536 | 5380.73 | 26.82 | 12,378.06 | 114.00 |
| 131,072 | 11783.44 | 27.76 | 11,276.41 | 146.27 |

**Code**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 332.03 | 22.42 | 1,703.22 | 104.15 |
| 1,024 | 298.98 | 23.39 | 3,653.02 | 129.77 |
| 2,048 | 437.80 | 24.11 | 4,875.71 | 124.36 |
| 4,096 | 550.42 | 22.82 | 7,679.03 | 81.28 |
| 8,192 | 871.57 | 23.69 | 9,641.76 | 125.66 |
| 16,384 | 1448.19 | 25.50 | 11,608.92 | 144.66 |
| 32,768 | 2813.18 | 25.93 | 11,995.63 | 157.38 |
| 65,536 | 5420.85 | 27.73 | 12,303.82 | 136.53 |
| 131,072 | 11755.35 | 27.76 | 11,308.98 | 125.72 |

**Structured JSON**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 302.36 | 24.09 | 2,011.69 | 207.04 |
| 1,024 | 363.81 | 22.25 | 3,459.35 | 119.88 |
| 2,048 | 439.19 | 24.64 | 4,861.48 | 142.18 |
| 4,096 | 532.89 | 24.85 | 7,971.18 | 205.78 |
| 8,192 | 894.53 | 25.76 | 9,418.90 | 181.58 |
| 16,384 | 1448.62 | 24.78 | 11,636.11 | 145.81 |
| 32,768 | 2796.38 | 26.41 | 12,000.12 | 136.12 |
| 65,536 | 5437.92 | 27.80 | 12,268.85 | 148.44 |
| 131,072 | 11752.79 | 28.64 | 11,263.20 | 157.55 |

**Prose & QA**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 384.44 | 23.32 | 1,721.41 | 157.79 |
| 1,024 | 669.12 | 22.33 | 1,778.10 | 106.17 |
| 2,048 | 555.19 | 24.34 | 4,329.25 | 129.50 |
| 4,096 | 1121.13 | 24.62 | 4,217.22 | 146.29 |
| 8,192 | 1182.74 | 25.39 | 7,924.73 | 161.17 |
| 16,384 | 2199.86 | 26.24 | 8,524.28 | 159.47 |
| 32,768 | 4736.56 | 25.96 | 7,897.69 | 107.43 |
| 65,536 | 6367.19 | 27.10 | 11,825.08 | 139.14 |
| 131,072 | 14363.15 | 29.80 | 10,400.62 | 97.99 |

**Doc QA**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 398.56 | 23.96 | 1,605.20 | 168.18 |
| 1,024 | 522.74 | 23.18 | 2,496.82 | 97.46 |
| 2,048 | 603.39 | 23.87 | 4,092.33 | 120.67 |
| 4,096 | 905.47 | 24.94 | 5,284.32 | 153.99 |
| 8,192 | 1651.12 | 25.32 | 5,433.07 | 118.68 |
| 16,384 | 1965.10 | 24.22 | 9,193.72 | 125.87 |
| 32,768 | 4362.14 | 25.49 | 8,245.94 | 102.76 |
| 65,536 | 6601.63 | 26.24 | 10,844.22 | 96.58 |
| 131,072 | 14427.69 | 28.01 | 9,975.96 | 133.53 |

**Math & Logic**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 301.88 | 22.47 | 2,015.26 | 99.93 |
| 1,024 | 364.00 | 21.92 | 2,983.23 | 102.48 |
| 2,048 | 387.54 | 22.86 | 5,528.05 | 102.54 |
| 4,096 | 587.17 | 23.61 | 7,225.07 | 80.78 |
| 8,192 | 823.83 | 25.15 | 10,300.94 | 152.46 |
| 16,384 | 1509.50 | 25.22 | 11,202.89 | 148.91 |
| 32,768 | 2734.12 | 26.77 | 12,319.34 | 178.46 |
| 65,536 | 5509.07 | 27.97 | 12,207.22 | 145.32 |
| 131,072 | 11743.05 | 28.92 | 11,360.39 | 167.97 |

</details>

### Qwen3.8-27B (FP8 + DSpine-b16, 54-Run All-Workloads Suite)

Measured with the all-workloads sequence test of **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** on one Gaudi2 card: Qwen3.8-27B FP8 with the DSpine-b16 drafter, one request at a time over the OpenAI-compatible API, 6 workloads × 9 prompt lengths from 512 to 131,072 tokens. **All 54 runs succeeded.**

| Decode, single stream | Inter-token latency (mean) | Peak prefill | 128K-token prompt, first token |
|:---:|:---:|:---:|:---:|
| **222 tok/s**<br><sub>6-workload average, 185–260</sub> | **23.0 ms**<br><sub>22.6–23.3 across workloads</sub> | **8,791 tok/s**<br><sub>4K prompt</sub> | **25.8 s**<br><sub>General workload</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-dark.svg">
  <img alt="Prefill throughput by prompt length" src="docs/images/prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-workload-dark.svg">
  <img alt="Decode throughput by workload" src="docs/images/decode-workload-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-length-dark.svg">
  <img alt="Decode throughput by prompt length" src="docs/images/decode-length-light.svg" width="760">
</picture>

- **Prefill** runs at 7.3–8.5K tok/s for prompts of 2K–32K tokens (peaking at 8,791 tok/s at 4K) and still 5.0K tok/s at 128K, where attention dominates.
- **Decoding** keeps a median of 228–272 tok/s up to 16K context and ~158 tok/s at 128K; the inter-token latency grows only from 21.3 ms to 29.4 ms over that range.
- **Workloads** differ by 1.41×: speculative decoding gains most on document QA and structured JSON, least on free-form prose.

**By workload**

| Workload | Decode (tok/s) | vs General | TTFT mean | Inter-token mean |
|---|---:|---:|---:|---:|
| General | 212.34 | baseline | 4,919 ms | 22.6 ms |
| Code | 222.97 | +5.0% | 4,972 ms | 23.3 ms |
| Structured JSON | 242.64 | +14.3% | 4,977 ms | 23.0 ms |
| Prose & QA | 184.83 | -13.0% | 5,796 ms | 23.2 ms |
| Doc QA | 259.71 | +22.3% | 5,570 ms | 23.2 ms |
| Math & Logic | 209.49 | -1.3% | 4,984 ms | 23.1 ms |

**By prompt length** (mean of the 6 workloads; decode: median)

| Prompt (tokens) | TTFT | Inter-token | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 107 ms | 22.1 ms | 5,308 | 272 |
| 1,024 | 172 ms | 22.0 ms | 6,434 | 272 |
| 2,048 | 278 ms | 21.4 ms | 7,813 | 249 |
| 4,096 | 506 ms | 21.3 ms | 8,462 | 228 |
| 8,192 | 1,050 ms | 21.7 ms | 8,125 | 251 |
| 16,384 | 2,167 ms | 21.5 ms | 7,850 | 228 |
| 32,768 | 4,652 ms | 22.6 ms | 7,300 | 179 |
| 65,536 | 10.7 s | 25.3 ms | 6,345 | 186 |
| 131,072 | 27.2 s | 29.4 ms | 4,997 | 158 |

<details>
<summary><b>All 54 runs</b></summary>


**General**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 97.31 | 20.89 | 5,370.56 | 306.20 |
| 1,024 | 147.16 | 21.45 | 7,055.63 | 248.57 |
| 2,048 | 248.08 | 21.78 | 8,321.33 | 244.79 |
| 4,096 | 467.93 | 21.74 | 8,790.80 | 226.40 |
| 8,192 | 965.52 | 20.83 | 8,502.18 | 276.93 |
| 16,384 | 2,004.41 | 20.86 | 8,182.12 | 125.19 |
| 32,768 | 4,413.45 | 22.07 | 7,427.94 | 161.10 |
| 65,536 | 10,165.83 | 24.74 | 6,447.95 | 191.59 |
| 131,072 | 25,757.95 | 28.89 | 5,088.99 | 130.27 |

**Code**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 103.90 | 22.21 | 5,400.95 | 230.44 |
| 1,024 | 170.33 | 23.18 | 6,316.38 | 275.99 |
| 2,048 | 271.33 | 20.62 | 7,750.63 | 248.21 |
| 4,096 | 491.74 | 21.54 | 8,444.48 | 185.62 |
| 8,192 | 1,017.48 | 23.00 | 8,106.35 | 252.75 |
| 16,384 | 2,091.24 | 21.77 | 7,861.18 | 226.06 |
| 32,768 | 4,472.60 | 23.17 | 7,338.59 | 197.25 |
| 65,536 | 10,268.78 | 24.89 | 6,387.21 | 205.62 |
| 131,072 | 25,859.74 | 28.85 | 5,070.53 | 184.77 |

**Structured JSON**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 104.91 | 22.66 | 5,364.04 | 268.88 |
| 1,024 | 171.05 | 21.02 | 6,295.07 | 276.70 |
| 2,048 | 272.16 | 21.99 | 7,729.04 | 306.18 |
| 4,096 | 492.90 | 21.29 | 8,425.29 | 300.47 |
| 8,192 | 1,020.51 | 21.06 | 8,082.52 | 209.52 |
| 16,384 | 2,094.99 | 21.46 | 7,847.33 | 229.30 |
| 32,768 | 4,503.81 | 23.40 | 7,287.83 | 248.44 |
| 65,536 | 10,265.41 | 25.30 | 6,389.38 | 180.68 |
| 131,072 | 25,866.77 | 28.98 | 5,069.18 | 163.57 |

**Prose & QA**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 113.11 | 23.26 | 5,332.78 | 305.59 |
| 1,024 | 189.13 | 21.54 | 6,368.41 | 269.92 |
| 2,048 | 311.05 | 20.88 | 7,623.37 | 226.99 |
| 4,096 | 545.15 | 21.45 | 8,479.07 | 229.50 |
| 8,192 | 1,160.54 | 21.93 | 7,997.51 | 208.38 |
| 16,384 | 2,391.38 | 21.43 | 7,740.80 | 104.76 |
| 32,768 | 5,102.73 | 22.25 | 7,225.41 | 100.93 |
| 65,536 | 11,840.41 | 24.89 | 6,208.61 | 104.92 |
| 131,072 | 30,509.85 | 30.74 | 4,830.31 | 112.52 |

**Doc QA**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 114.62 | 22.16 | 5,218.56 | 275.00 |
| 1,024 | 179.22 | 22.22 | 6,423.35 | 274.09 |
| 2,048 | 291.15 | 21.10 | 7,761.97 | 252.71 |
| 4,096 | 542.22 | 20.89 | 8,247.23 | 340.21 |
| 8,192 | 1,111.52 | 21.97 | 7,992.93 | 306.49 |
| 16,384 | 2,300.34 | 21.50 | 7,724.95 | 246.36 |
| 32,768 | 4,941.10 | 23.03 | 7,185.67 | 277.74 |
| 65,536 | 11,355.82 | 26.28 | 6,253.15 | 211.71 |
| 131,072 | 29,292.92 | 29.86 | 4,861.11 | 153.09 |

**Math & Logic**

| Prompt | TTFT (ms) | Inter-token (ms) | Prefill (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 108.24 | 21.57 | 5,160.14 | 247.13 |
| 1,024 | 174.60 | 22.58 | 6,148.08 | 226.68 |
| 2,048 | 273.43 | 22.24 | 7,689.91 | 250.13 |
| 4,096 | 495.19 | 20.86 | 8,383.07 | 211.54 |
| 8,192 | 1,021.91 | 21.18 | 8,068.93 | 249.72 |
| 16,384 | 2,122.59 | 22.24 | 7,744.83 | 273.92 |
| 32,768 | 4,476.08 | 21.92 | 7,332.66 | 85.88 |
| 65,536 | 10,277.36 | 25.81 | 6,381.69 | 177.09 |
| 131,072 | 25,902.46 | 29.01 | 5,062.09 | 163.36 |

</details>

### Versus vLLM-gaudi

Our previous tuned vLLM-gaudi deployment on the same card, same model:

| | vLLM-gaudi | **GaudiInfer** |
|---|---:|---:|
| Prefill, 8K / 32K / 64K prompt | 1.46 / 6.49 / 14.89 s | **0.97 / 4.41 / 10.17 s** |
| Single-stream decoding, chat prompt | ~180 tok/s | **~357 tok/s** (greedy) |
| Verification round at 105K context | 37.5 ms | **29.5 ms** |

**Concurrent serving.** On the earlier Synapse batched path (8 lanes of 11–18K-token contexts each generating 2048 tokens, default sampling), GaudiInfer delivered **~650 tok/s end to end** and **~800 tok/s while all 8 lanes decode** (`54 ms/round`); with the Unified Direct MME+24-TPC+48 MiB SRAM 8-lane batched verification path (`37.9 ms/round` at 13K, `+42%`), 8-lane aggregate decoding exceeds **1,000+ tok/s**. **Agent turns** at 90K context with 300 new tokens get their first token in **~285 ms** thanks to the prefix cache.

> Throughput in tokens/s depends on how many draft tokens the target accepts, so it varies with the content; per-round latencies are the steadier comparison.

### Multimodal Image & Video Diffusion (Single Gaudi2)

All diffusion servers expose OpenAI-compatible (`/v1/images/generations`, `/v1/images/edits`) and ComfyUI-compatible HTTP endpoints with zero Python on the inference path:

| Engine | Server Binary | HBM | Measured End-to-End HTTP Latency | Capabilities |
|---|---|---:|---|---|
| **Qwen-Image-2.1-Turbo** | `g2e_qwen21_server` (`:8098`) | 22.6 GiB | **2.34 s** (1024² T2I, 8 steps) · **4.2 s** (1–4 ref edit) | FP8 DiT + BF16 3D VAE + Qwen3.5-VL-4B |
| **MiniMax-H3-Image** | `g2e_h3_image_server` (`:8099`) | 56.9 GiB | **4.67 s** (2K T2I, 6-step PDD) · **22.4 s** (4K 16 MP) | 33.1B FP8 DiT + 2D VAE (0.91 s) + 1–16 ref edit |
| **MiniMax-H3 Video** | `g2e_h3_server` (`:8097`) | ~62 GiB | **~10–30 s** (480p/768p 5 s, 4/8-step Turbo LoRA) | DirectH3Attn + Streaming VideoVAE + Stereo AudioVAE, T2VA / I2VA / FL2VA |

### Unified Studio & Monitor WebUI

A zero-dependency Python 3 stdlib workbench (`monitor/server.py`, port `8002`) integrates all LLM/VLM and media engines with real-time `hl-smi` telemetry:

```bash
./monitor/studio_ctl.sh start   # opens on http://<host>:8002
```

- **Monitor-first landing page**: real-time Gaudi2 AIP utilization, HBM, 54V+12V power, temperature, SoC clock, live throughput charts, live Host-RAM prefix-cache budget control, engine logs, and one-click single-card engine switcher.
- **Multimodal creation workspaces**: Mistral 5 Nano / Qwen4 / Qwen3.8 / Inkling-2-Mini Chat + Vision, Qwen-Image-2.1 T2I/Edit, MiniMax-H3-Image 2K/4K & Multi-Ref Edit, MiniMax-H3 T2VA/I2VA/FL2VA Video+Audio, and a persistent Gallery with one-click cross-model handoff (image → edit / video first-frame / VLM vision analysis).
- **Bilingual UI & Light/Dark themes**: instant **中 / EN** toggle in the top bar.

## Architecture

```mermaid
flowchart LR
    C([OpenAI client]) -->|HTTP / SSE| S[g2e_server<br/>chat template · tokenizer<br/>tool & reasoning parsers]
    S --> Q[Scheduler<br/>decode-first, FIFO prefill<br/>dynamic KV slots]
    Q --> G[Generator<br/>speculative rounds<br/>rejection sampling]
    G --> D[DSpine drafter<br/>5-layer BF16 ring cache<br/>batched drafting]
    G --> T[Qwen3.8-27B target<br/>FP8 weights · hybrid GDN / attention<br/>batched verification]
    G <--> P[(Prefix cache<br/>host LRU · pinned pool)]
    D --> R
    T --> R[Synapse recipes<br/>disk-cached graphs]
    R --> K[Custom TPC kernels<br/>+ SynapseAI kernels]
    K --> HW[[Gaudi2: MME · TPC · HBM]]
```

One speculative round per request, batched across requests:

1. **Draft.** DSpine proposes 16 tokens from the target's captured hidden features.
2. **Verify.** The target scores all 16 positions in one forward pass. Attention and GDN state are kept per slot.
3. **Accept.** Greedy requests compare with the target's choices; sampled requests use rejection sampling. The accepted prefix is committed to the KV cache and GDN state, and the rest rolls back.

Everything above the Synapse layer is C++. Graphs are compiled once per shape (context buckets, batch sizes) and cached on disk, so later starts take about 30 s.

## Requirements

- Intel **Gaudi2** card with the Habana driver.
- **SynapseAI 1.24** (headers, `libSynapse`, `libtpc_kernels`) and the TPC compiler `tpc-clang`.
- CMake ≥ 3.24, a C++20 compiler, Ninja (recommended).
- Python 3 with NumPy, for the weight converters only.
- Device memory: what the weights, drafter and workspaces leave of the 96 GiB HBM becomes the KV cache (auto budget ≈ 51 GiB ≈ 819K tokens).

## Build

```bash
git clone https://github.com/JChen-318/GaudiInfer.git
cd GaudiInfer
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This builds the isolated per-model engine libraries, per-model custom TPC kernel libraries (`libg2e_tpc_{qwen35,qwen4_moe,qwen4_exp,inkling,mistral5,h3}.so`), dedicated model servers (`build/g2e_mistral5_server`, `build/g2e_qwen35_server`, `build/g2e_qwen4_moe_server`, `build/g2e_qwen4_exp_server`, `build/g2e_inkling2_server`, `build/g2e_qwen21_server`, `build/g2e_h3_image_server`, `build/g2e_h3_server`), and the auto-dispatching wrapper `build/g2e_server`. You can also build a single model in isolation (e.g. `cmake --build build --target g2e_mistral5_server` or `g2e_qwen4_moe_server`) without rebuilding or invalidating other models' TPC libraries or recipe caches. Set `SYNAPSEAI_ROOT` if the SDK is not installed under `/usr`.

## Models

Convert the checkpoints into `.g2w` weight packs once:

```bash
# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano MXFP4 MoE, 1M context, built-in MTP-3) + Vision
python3 tools/convert_mistral5.py        /models/NemoChonk-Nano-95B-A7B-Preview  packs/nemochonk-nano-95b.g2w
python3 tools/convert_mistral5_vision.py /models/NemoChonk-Nano-95B-A7B-Preview  packs/nemochonk-nano-95b-vision.g2w

# Qwen4-35B-A3B-FP8 (40L MoE, 1M context) + DFlash2 + Vision
python3 tools/convert_qwen4_moe.py      /models/Qwen4-35B-A3B-FP8          packs/qwen4-35b-a3b-fp8.g2w
python3 tools/convert_qwen4_dflash2.py  /models/Qwen4-35B-A3B-DFlash2      packs/qwen4-35b-a3b-dflash2.g2w
python3 tools/convert_vision.py         /models/Qwen4-35B-A3B-FP8          packs/qwen4-35b-a3b-vision.g2w

# Qwen3.8-Flash-Next (48L NVFP4 MoE, 256K context) + DFlash2 + Vision
python3 tools/convert_qwen4_exp.py      /models/qwen3.8-flash-next-nvfp4   packs/qwen3.8-flash-next-nvfp4.g2w
python3 tools/convert_qwen4_dflash2.py  /models/qwen3.8-flash-next-dflash2 packs/qwen3.8-flash-next-dflash2.g2w

# Qwen3.8-27B FP8 + DSpeed / DSpine-b16 + Vision
python3 tools/convert_qwen35.py  /models/qwen3.8-27b-fp8         packs/qwen3.8-27b.g2w
python3 tools/convert_dspeed.py  /models/qwen3.8-27b-dspeed      packs/qwen3.8-dspeed.g2w
python3 tools/convert_dspine.py  /models/qwen3.8-27b-dspine-b16  packs/dspine-b16.g2w
python3 tools/convert_vision.py  /models/qwen3.8-27b-fp8         packs/vision.g2w
```

Keeping the packs on a RAM disk (for example `/dev/shm`) brings server start-up down to about 30 seconds.

### Inkling-2-Mini

`g2e_server` also serves [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (a looped MoE model: 24 stored layers, 48 layer applications per token, with native NVFP4 experts in layers 0-19 and MXFP8 experts in layers 20-23 stored without rounding in a 17.65 GiB pack) with up to 8 slots, batched decode, DSpark speculative decoding, image input, configurable on-device BF16 weight caching (`G2E_INK_BF16_CACHE`), and contexts up to 1M tokens. It has its own converters, pack verifier, SCAL config (`tools/scal-g2e-ink.json`), and engine switches: see [docs/inkling2.md](docs/inkling2.md).

## Run

```bash
# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano MXFP4, 0-Synapse Direct-SCAL, 1M context, built-in MTP-3 + optional Vision)
sudo ./build/g2e_mistral5_server \
    --model-dir    /models/NemoChonk-Nano-95B-A7B-Preview \
    --target-pack  packs/nemochonk-nano-95b.g2w \
    --vision-pack  packs/nemochonk-nano-95b-vision.g2w \
    --served-model-name mistral5-nano-95b \
    --port 8000 --max-model-len 1048576 --slots 8 \
    --spec-mode auto --mtp-k 3 --reasoning-parser mistral

# Qwen4-35B-A3B-FP8 (1M context, Hybrid-4/8 MTP+DFlash2 auto speculation)
sudo ./build/g2e_server \
    --model-dir    /models/Qwen4-35B-A3B-FP8 \
    --target-pack  packs/qwen4-35b-a3b-fp8.g2w \
    --draft-pack   packs/qwen4-35b-a3b-dflash2.g2w \
    --vision-pack  packs/qwen4-35b-a3b-vision.g2w \
    --served-model-name qwen4-35b-a3b \
    --port 8000 --max-model-len 1048576 --slots 8 \
    --spec-mode auto --reasoning-parser qwen3

# Qwen3.8-27B FP8 (262K context, DSpeed / DSpine speculation)
sudo ./build/g2e_server \
    --model-dir    /models/qwen3.8-27b-fp8 \
    --target-pack  packs/qwen3.8-27b.g2w \
    --draft-pack   packs/dspine-b16.g2w \
    --vision-pack  packs/vision.g2w \
    --served-model-name qwen3.8-27b \
    --port 8000 --max-model-len 262144 --slots 8 \
    --reasoning-parser qwen3
```

Set `G2E_RECIPE_CACHE=/path/to/dir` to keep compiled graphs across restarts. The first start compiles them, which takes about 10 minutes. `tools/server_ctl.sh start|stop|restart` wraps this command as a background service.

### Docker

A multi-stage `Dockerfile` (pure C++ Ubuntu 24.04 + SynapseAI runtime, no PyTorch) and `docker-compose.yml` are included:

```bash
docker compose build
docker compose up -d
```

Override host paths or serving options via environment variables (`G2E_HOST_MODEL_DIR`, `G2E_HOST_PACKS_DIR`, `G2E_HOST_RECIPES_DIR`, `G2E_PORT`, `G2E_MAX_MODEL_LEN`, `G2E_SLOTS`, `HABANA_VERSION`). When `/dev/shm/g2e/*.g2w` is present on the host (`ipc: host`), the entrypoint automatically loads the RAM-cached packs.

| Option | Default | Meaning |
|---|---|---|
| `--max-model-len` | 32768 | Longest prompt + completion (up to 1048576 on Mistral 5 Nano / Qwen4-35B-A3B / Inkling-2-Mini; 262144 on Qwen3.8-27B / Qwen3.8-Flash-Next) |
| `--slots` | 8 | Requests resident at once |
| `--kv-cache-gib` | 0 (auto) | KV budget shared by all slots |
| `--draft-pack` | none | Enables DFlash2 / DSpeed / DSpine / DSpark speculative decoding |
| `--vision-pack` | none | Enables image input (`data:` URLs) |
| `--reasoning-parser` | none | `qwen3`: splits `<think>` into `reasoning_content`; `mistral`: splits `[THINK]` & Tekken v15 tool calls |
| `--api-key` | none | Require `Authorization: Bearer <key>` |

## API

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
  "stream": true
}'
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming or not; tools; images; `stream_options.continuous_usage_stats` |
| `POST /v1/completions` | Raw completions |
| `GET /v1/models`, `/health`, `/version` | Discovery and liveness |
| `GET /stats` | Slots, KV usage, prefix-cache hits, throughput |

Requests and responses follow vLLM's OpenAI-compatible server, so existing clients work unchanged.

## Configuration switches

| Variable | Effect |
|---|---|
| `G2E_RECIPE_CACHE=DIR` | On-disk cache of compiled Synapse graphs |
| `G2E_KV_FP8=1` | FP8 (E4M3) KV cache: 2× KV and prefix-cache capacity, same speed |
| `G2E_NO_BATCH=1` | Run requests' rounds one by one instead of batched |
| `G2E_BATCH_PROF=1`, `G2E_VERIFY_PROF=1` | Per-part timings of batched rounds |
| `G2E_PREFILL_LOG=1` | Timing of every prefill forward pass and state snapshot |
| `G2E_Q4M_QSA_LONG_STRIDE` | Qwen4 QSA prefill query stride (`1` default = full-resolution, zero subsampling; `auto`/`2`/`4`/`8` opt-in for extra 512K–1M prefill speed) |
| `G2E_Q4M_QSA_FAST_SM` | Qwen4 SDPA softmax mode (`0` default = standard `SDPA_DEFAULT_SOFTMAX`; `1` opt-in `SDPA_SOFTMAX_HF8_1C`) |
| `G2E_Q4M_QSA_QTILE`, `G2E_Q4M_QSA_MSEL` | Qwen4 QSA prefill tile size (`256` default, or `128`) and selected blocks per tile (`640` default, up to `1024`) |
| `G2E_M5_MTP_MAX_BATCH` | Mistral 5 Nano lossless adaptive batch threshold (`5` default: batched MTP-3 for `B ≤ 5`, batched `B×1` for `B ≥ 6`, reaching `478–500 tok/s` at `C=8`) |
| `G2E_M5_FP8_IK`, `G2E_M5_FP8_LM` | Mistral 5 Nano indexer-K / `lm_head` precision (`0` default = 100% lossless BF16; `1` opt-in FP8) |

## Repository layout

```
apps/                 per-model OpenAI servers (g2e_mistral5_server, g2e_qwen35_server, g2e_qwen4_moe_server,
                      g2e_qwen4_exp_server, g2e_inkling2_server) + shared HTTP frontend (apps/server/) + auto-dispatching
                      g2e_server, g2e_qwen21_server, g2e_h3_image_server, g2e_h3_server, g2e_h3_cli
include/g2e/, src/    isolated per-model SynapseAI + Direct MME/SRAM modules (g2e_base + g2e_mistral5, g2e_qwen35,
                      g2e_qwen4_moe, g2e_qwen4_exp, g2e_inkling2, g2e_h3, g2e_qwen21) with content-hashed recipe caching
tpc/flashinfer_gaudi/ per-model custom TPC-C kernel libraries (libg2e_tpc_{mistral5,qwen35,qwen4_moe,qwen4_exp,inkling,h3}.so)
monitor/              GaudiInfer Studio & Monitor WebUI (bilingual ZH/EN, zero pip deps)
docs/                 benchmark CSVs (docs/benchmarks/), SVG charts (docs/images/), model docs
tools/                weight converters (.g2w packs), MME descriptors, and launchers
third_party/          cpp-httplib, nlohmann/json, stb_image, llama.cpp unicode / jinja (vendored)
```

## Status and roadmap

GaudiInfer is under active development and targets single-card Gaudi2 deployments.

- [x] NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano MXFP4 MoE, 0-Synapse Direct-SCAL prefill & decode, 100% lossless BF16 DSA + exact pure-VPU Top-2048 + built-in MTP-3, 1M context, `5,230 tok/s` prefill through 256K, `125–204 tok/s` `C=1` / `478–500 tok/s` `C=8`)
- [x] Qwen4-35B-A3B-FP8 (1M context, Rolling-SRAM QSA prefill `25.8K tok/s`, Hybrid-4/8 MTP+DFlash2 lossless tree speculation, `352 MiB` QSA workspace, 5s SSE keep-alive)
- [x] Qwen3.8-Flash-Next (48L 512E NVFP4 MoE + Host-RAM PLE + DFlash2, `12.4K tok/s` prefill, flat `134–140 tok/s` through 128K)
- [x] Qwen3.8-27B FP8 target, DSpeed (R=32 Direct tree) & DSpine speculation (greedy and sampled), 262K context, continuous batching, prefix cache, vision input, optional FP8 KV cache
- [x] Inkling-2-Mini looped NVFP4/MXFP8 MoE + DSpark + 1M context
- [x] Fused long-context attention (Direct MME + SRAM engine, scores and probabilities kept in SRAM)
- [x] Native MiniMax-H3 Video + Stereo Audio engine (DirectH3Attn, streaming VideoVAE, runtime 4/8-step Turbo LoRA, FL2VA)
- [x] Native Qwen-Image-2.1-Turbo (1024² in 2.34 s) & MiniMax-H3-Image (2K in 4.67 s, 4K 16 MP in 22.4 s)
- [x] Unified bilingual (ZH/EN) Studio & Monitor WebUI with single-card engine switching, live Host-RAM prefix-cache control, and persistent gallery
- [x] Tree speculation (Hybrid-4/8 joint MTP+DFlash2, DFlash2 0Tr-FGCB-Tree, and DSpeed R=32 Direct tree)
- [x] ≥ 1000 tok/s aggregate decoding with 8 lanes (achieved on Qwen3.8-27B via 8-lane Direct MME+TPC+SRAM batched verification, `37.9 ms/round` at 13K)

## Acknowledgements

- [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [stb_image](https://github.com/nothings/stb), and the unicode and Jinja code of [llama.cpp](https://github.com/ggml-org/llama.cpp) (vendored under `third_party/` with their licenses).
- Mistral AI (`NemoChonk-Nano-95B-A7B-Preview`), the Qwen team (`Qwen4` / `Qwen3.8`), and the DSpine / DFlash2 authors.
- Intel Habana for the Gaudi2 SynapseAI SDK and the TPC toolchain.
