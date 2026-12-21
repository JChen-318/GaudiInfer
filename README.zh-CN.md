<div align="center">

# GaudiInfer

**为 Intel® Gaudi®2 打造的高性能原生 C++ 多模态推理引擎**

原生 C++ · SynapseAI · Direct MME + SRAM · 自研 TPC 内核 · LLM/VLM · 图像与音视频扩散 · 一体化工作台 WebUI

[![Hardware](https://img.shields.io/badge/hardware-Intel%20Gaudi2-0071C5)](#环境要求)
[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#编译)
[![SDK](https://img.shields.io/badge/SynapseAI-1.24-6E40C9)](#环境要求)
[![API](https://img.shields.io/badge/API-OpenAI%20%2F%20ComfyUI-10A37F)](#api)
[![Models](https://img.shields.io/badge/models-Muse--1.5--30B%20%7C%20Mistral5--95B%20%7C%20Qwen4--35B--A3B%20%7C%20Qwen3.8--Flash--Next%20%7C%20Qwen3.8--27B%20%7C%20H3-FF6A00)](#模型准备)

[English](README.md) · **简体中文**

</div>

---

GaudiInfer（代码里叫 `g2e`）在**单张 Intel Gaudi2（96 GiB HBM2E）**上提供多套原生 C++ 大模型与多模态扩散推理引擎，直接调用 SynapseAI、自研 TPC-C 内核与 Direct MME/SRAM，推理路径零 PyTorch、零 Python：

- **Muse-Glimmer-1.5-30B（FP8 + DFlash2-b16 + VeriCompact）** — **Direct-SCAL** prefill 与 decode（启动预热约 5 秒），支持最高 **256K 上下文**（FP8 KV + 3 层全局 NoPE **VeriCompact** 默认开启，彻底消除长文草稿模型衰减，实测提速 `+40%–+180%`），prefill 峰值 **`8,243 tok/s`**（16K `8,197 tok/s`、128K `5,038 tok/s`），512–128K 单路解码均值 **`221.0 tok/s`**（区间 **`152–312 tok/s`**，32K `250.5 tok/s`、128K `162.6 tok/s`，结构化/续写场景最高 `370–650 tok/s`），支持无损 HBM 混合 SWA-Checkpoint LCP 前缀复用与原生 `<atem:function_calls>` 工具调用/思考解析（`g2e_muse15_server`，默认 `:8007`）。
- **NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano，95.2B / 6.7B 激活 MXFP4 512E MoE + 32L GDP + 8L 稀疏 MQA + 原生 MTP-3）** — **零 Synapse 全链路 Direct-SCAL** prefill 与 decode（启动预热仅约 3 秒），支持最高 **1M（104.8 万）上下文**（满 1M KV 仅占约 10 GiB HBM），**100% 无损** BF16 DSA 索引器 + BF16 `lm_head` + 纯 VPU 精确 Top-2048，8K–256K prefill 稳态 **`5,115–5,230 tok/s`**（256K 首字 `50.46 s`），512–256K 单路解码 **`125–204 tok/s`**（平均出字间隔 `17.3 ms`，区间 `13.0–21.1 ms`），无损自适应多并发合批（`C=4` **`320–366 tok/s`**、`C=8` **`478–500 tok/s`**），原生支持 Tekken v15 `[THINK]` 思考解析与工具调用（`g2e_mistral5_server` / `g2e_server`）。
- **Qwen4-35B-A3B-FP8（40L 256E top-8 MoE + Hybrid-4/8 MTP+DFlash2 + Vision）** — 支持最高 **1M（104.8 万）上下文**、Rolling-SRAM 稀疏 QSA prefill（256K 实测 `25.8K tok/s`、512K `24.6K tok/s`，Synapse 临时工作区仅 `352 MiB`，支持 1M + 512K 同驻 HBM）、100% 无损 Hybrid-4/8 联合草稿树投机解码（512–512K OpenAI 接口平均 ITL `13.1 ms`、`152–202 tok/s`，代码/数学推理最高 `270–377 tok/s`）与长 Prefill 5 秒 SSE `: keep-alive` 心跳保活（`g2e_server`）。
- **Qwen3.8-Flash-Next（48L 512E top-10 NVFP4 MoE + Host-RAM PLE + DFlash2 + Vision）** — 支持最高 **256K 上下文**、原生 NVFP4 Rolling-SRAM MoE，prefill 峰值 `12.4K tok/s`，6 类全场景 512–128K 平均解码 `134.4 tok/s` 且至 128K 零衰减（`g2e_server`）。
- **Qwen3.8-27B（FP8 + DSpeed / DSpine-b16 + Vision）** — 支持 262K 上下文、R=32 树形 / DSpine 投机解码与连续批处理的 LLM/VLM 引擎（`g2e_server`）。
- **Inkling-2-Mini（循环式 NVFP4/MXFP8 MoE + DSpark + Vision）** — 支持最高 1M 上下文与可配置设备端 BF16 权重缓存（`g2e_server`，详见 [docs/inkling2.md](docs/inkling2.md)）。
- **Qwen-Image-2.1-Turbo（FP8 DiT + BF16 VAE/VLM）** — 8 步极速文生图与 1–4 张参考图编辑（`g2e_qwen21_server`）。
- **MiniMax-H3-Image（33.1B FP8 DiT + 2D VAE）** — 6 步 PDD 2K / 4K（16 MP）高清生图与 1–16 参考图编辑（`g2e_h3_image_server`）。
- **MiniMax-H3 Video + 双声道音频（FP8 DiT + 3D VideoVAE + AudioVAE）** — 支持文生/图生/首尾帧音视频生成与热切换 4 步/8 步 Turbo LoRA（`g2e_h3_server`、`g2e_h3_cli`）。
- **GaudiInfer Studio & Monitor 一体化工作台（`:8002`）** — 中英双语界面，集成实时 Gaudi2 硬件监控、在线热调 Host-RAM 前缀缓存预算、单卡一键切换多引擎、持久化作品画廊与跨模型接力。

## 亮点

| | |
|---|---|
| ⚡ **单路解码快** | DSpine 每轮起草 16 个 token，目标模型一次前向全部验证。贪心和采样请求都走投机解码；采样请求用拒绝采样，输出分布不变。 |
| 🚀 **连续批处理** | 动态槽位共享一份 KV 预算。调度器每一步先跑解码轮，再按到达顺序做 prefill。最多 8 个请求的验证和起草各合成一次前向。 |
| 📚 **长上下文** | 最长 **262,144 token**。prefill 用 FP8 SDPA，验证用自研的 masked softmax 内核。可选 FP8 KV 缓存（`G2E_KV_FP8=1`），容量翻倍。 |
| 🧠 **前缀缓存** | 在主机内存里按 LRU 缓存 KV 块和 GDN、草稿模型的状态快照，配锁页内存池和后台锁页。多轮 agent 对话几乎不用重新 prefill。 |
| 🔧 **自研 TPC 内核** | 为这个模型专门写的 TPC-C 内核：WY 形式的 GDN（门控 delta-net）递推和单 token 解码、融合 RMSNorm + FP8 量化、门控归一化 + 量化、SiLU 乘法 + 量化、masked softmax、因果卷积。 |
| 🌐 **兼容 OpenAI 的服务** | `/v1/chat/completions` 和 `/v1/completions`，支持流式输出。C++ 实现的分词器和 Jinja 对话模板（与 HF 结果一致）、Qwen3 工具调用解析、可选的推理内容解析、带 `cached_tokens` 的用量统计，以及图片输入。 |

## 性能

### Muse-Glimmer-1.5-30B（FP8 + DFlash2-b16 + VeriCompact，512 到 128K 实测，最高支持 256K 上下文）

用 **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** 在单张 Gaudi2 上通过 OpenAI 兼容接口实测（`Muse-Glimmer-1.5-30B`，默认端口 `:8007`，Direct-SCAL FP8 目标模型 + FP8 KV + DFlash2-b16 + 3 层全局 NoPE **VeriCompact** 默认开启，并发 1，512 到 131,072 token 共 9 档长度）。**9 组全部成功。** 原始结果 CSV：[docs/benchmarks/muse15-30b_llm_speedtest_512-128k.csv](docs/benchmarks/muse15-30b_llm_speedtest_512-128k.csv)。

| prefill 峰值 | 32K 首 token | 128K 首 token | 单路解码（512–128K） | 出字间隔（均值） |
|:---:|:---:|:---:|:---:|:---:|
| **8,243 tok/s**<br><sub>8K prompt（16K 仍达 `8,197`）</sub> | **4.42 s**<br><sub>7,619 tok/s</sub> | **26.23 s**<br><sub>5,038 tok/s</sub> | **221.0 tok/s**<br><sub>512–128K 区间 152.3–312.1</sub> | **25.4 ms**<br><sub>全区间仅 22.6–30.7 ms</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m15-prefill-dark.svg">
  <img alt="Muse-Glimmer-1.5-30B prefill 吞吐（512 到 128K）" src="docs/images/m15-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m15-decode-dark.svg">
  <img alt="Muse-Glimmer-1.5-30B 解码吞吐（512 到 128K）" src="docs/images/m15-decode-light.svg" width="760">
</picture>

- **VeriCompact 无损长上下文投机解码（默认开启）**：原生 DFlash2-b16 仅有 2048 滑窗，在长文场景下接受率会大幅衰减。VeriCompact 复用目标模型 3 层全局 NoPE 引导层（`[23, 31, 39]`）的分块均值键评分，在设备端无损将 `[0, cpos)` 压缩筛选为 `M=2048`（`sink=64 + dist=1024 + local=960`，仅占约 `5.0 GiB` HBM，目标模型分布 100% 不变），使 512–128K 单路解码保持在 **`152.3–312.1 tok/s`**（32K `250.5 tok/s`、128K `162.6 tok/s`；**256K** 亦实测达 `150.5 tok/s`）。
- **Direct-SCAL FP8 Prefill 与 HBM 混合 SWA-Checkpoint 前缀复用**：2K–128K 稳态 prefill 达 **`5,038–8,243 tok/s`**（下表 512 / 1,024 档包含首次冷启动编译 SDPA 算子的一次性开销）。多轮 Agent / Tool Call 会话支持 HBM 原地 LCP 前缀复用与 39 层滑窗 Ring Checkpoint（`78 MiB` 显存内 D2D 恢复仅约 `0.1 ms`），续轮可实现 **99% 前缀命中** 与 **`47–158 ms`** 首字延迟。

| prompt（token） | 首 token | 出字间隔 | prefill（tok/s） | 解码（tok/s） |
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

<sub>\* 512 与 1,024 两档包含首次运行冷编译 SDPA 算子的一次性开销；热态 512–1K 首字延迟在 200 ms 以内。</sub>

### NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano MXFP4 MoE，512 到 256K 实测，最高支持 1M 上下文）

用 **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** 在单张 Gaudi2 上通过 OpenAI 兼容接口实测（`mistral5-nano-95b`，零 Synapse Direct-SCAL MXFP4 MoE，100% 无损 BF16 DSA 索引器 + BF16 `lm_head` + 原生 MTP-3 投机解码，并发 1，512 到 262,144 token 共 10 档长度）。**10 组全部成功。** 原始结果 CSV：[docs/benchmarks/mistral5-nano-95b_llm_speedtest_512-256k.csv](docs/benchmarks/mistral5-nano-95b_llm_speedtest_512-256k.csv)。

| prefill 峰值 | 128K 首 token | 256K 首 token | 单路解码（512–256K） | 出字间隔（均值） |
|:---:|:---:|:---:|:---:|:---:|
| **5,230 tok/s**<br><sub>8K prompt（256K 仍达 `5,213`）</sub> | **26.98 s**<br><sub>4,878 tok/s</sub> | **50.46 s**<br><sub>5,213 tok/s</sub> | **153.0 tok/s**<br><sub>512–256K 区间 125.0–203.5</sub> | **17.3 ms**<br><sub>全区间仅 13.0–21.1 ms</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m5-prefill-dark.svg">
  <img alt="NemoChonk-Nano-95B-A7B prefill 吞吐（512 到 256K）" src="docs/images/m5-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/m5-decode-dark.svg">
  <img alt="NemoChonk-Nano-95B-A7B 解码吞吐（512 到 256K）" src="docs/images/m5-decode-light.svg" width="760">
</picture>

- **零 Synapse 全链路 Direct-SCAL 与 100% 无损长上下文**：Rolling-SRAM MXFP4 Prefill MoE + BF16 DSA 索引器 + 6 阶段鸽巢分桶纯 VPU 精确 IEEE-754 Top-2048，在 8K 到 **256K** 全区间稳态保持 **5,115–5,230 tok/s**（256K 首字仅 `50.46 s`；**512K** 端到端亦实测达 **4,412–4,474 tok/s** / `114–119 s`）。因仅 8+1 层 MQA 需要 KV 缓存（`kv_heads=1`），满 **1M token** 仅占约 **10 GiB** HBM，单卡多槽位可共享超过 3M token KV 预算。
- **长文低延迟解码与高并发合批**：原生 MTP-3 投机解码在 512–256K 全区间保持 **125.0–203.5 tok/s**（出字间隔 `13.0–21.1 ms`，256K 仍稳在 `125.0 tok/s`）；多并发下通过无损自适应合批（`G2E_M5_MTP_MAX_BATCH=5`），`C=4` 合批 MTP-3 可达 **320–366 tok/s**，`C=8` 自动切换合批 `B×1` 可达 **478–500 tok/s**（出字间隔 `16.1–16.8 ms`）。
- **极速主机前缀缓存**：32 层 GDP 状态与 MQA KV 合并 DMA 快照 + 可复用 64 MiB 锁页中转缓冲，多轮对话几乎免重复 prefill。

| prompt（token） | 首 token | 出字间隔 | prefill（tok/s） | 解码（tok/s） |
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

### Qwen4-35B-A3B-FP8（512 到 512K 阶梯实测，最高支持 1M 上下文）

用 **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** 在单张 Gaudi2 上通过 OpenAI 兼容接口实测（`qwen4-35b-a3b`，Hybrid-4/8 MTP+DFlash2 自适应联合草稿树 + Rolling-SRAM 稀疏 QSA prefill，并发 1，512 到 524,288 token 共 11 档长度）。**11 组全部成功。** 原始结果 CSV：[docs/benchmarks/qwen4-35b-a3b_llm_speedtest_512-512k.csv](docs/benchmarks/qwen4-35b-a3b_llm_speedtest_512-512k.csv)。

| prefill 峰值 | 128K 首 token | 512K 首 token | 单路解码（512–512K） | 出字间隔（均值） |
|:---:|:---:|:---:|:---:|:---:|
| **25,830 tok/s**<br><sub>256K prompt</sub> | **5.26 s**<br><sub>25,656 tok/s</sub> | **22.28 s**<br><sub>24,560 tok/s</sub> | **179.5 tok/s**<br><sub>512–512K 区间 152.5–201.6</sub> | **13.1 ms**<br><sub>全区间仅 11.6–14.2 ms</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4m-prefill-dark.svg">
  <img alt="Qwen4-35B-A3B prefill 吞吐（512 到 512K）" src="docs/images/q4m-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4m-decode-dark.svg">
  <img alt="Qwen4-35B-A3B 解码吞吐（512 到 512K）" src="docs/images/q4m-decode-light.svg" width="760">
</picture>

- **超长上下文 Prefill 几乎不掉速**：Rolling-SRAM QSA 索引 + 零标量扫描 VPU 128-bit 掩码 BF16 分块筛选在 HTTP 端到端 64K–512K 区间稳定保持 **24.2K–25.8K tok/s**，同时 Synapse QSA 工作区仅占 **352 MiB**，可在单卡 96 GiB HBM 中同时驻留 **1M + 512K** 槽位零驱逐，64K–1M Passkey 5/5 全部命中（1M 暖启 TTFT 约 `38.5 s`）。
- **全区间超低出字延迟**：Hybrid-4/8 联合草稿树（MTP 根分支 + DFlash2 长链）在 512 到 512K 全区间将平均出字间隔稳控在 **11.6–14.2 ms**（512K 仍有 `152.5 tok/s`），在代码与数学推理场景下可达 **246–270 tok/s**（代码）与 **349–377 tok/s**（数学推理）。

| prompt（token） | 首 token | 出字间隔 | prefill（tok/s） | 解码（tok/s） |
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

### Qwen3.8-Flash-Next（NVFP4 MoE + DFlash2，全场景 54 组实测）

用 **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** 的全场景顺序测试在单张 Gaudi2 上实测：`qwen3.8-flash-next`（48 层 512 专家 NVFP4 MoE + Host-RAM PLE + DFlash2 草稿模型），通过 OpenAI 兼容接口单并发顺序测试 6 类任务 × 9 种 prompt 长度（512 到 131,072 token）。**54 组全部成功。** 原始结果 CSV：[docs/benchmarks/qwen3.8-flash-next_llm_speedtest_54runs.csv](docs/benchmarks/qwen3.8-flash-next_llm_speedtest_54runs.csv)。

| 单路解码 | 出字间隔（均值） | prefill 峰值 | 128K prompt 首 token |
|:---:|:---:|:---:|:---:|
| **134.4 tok/s**<br><sub>6 类任务平均，124–160（峰值 207）</sub> | **25.1 ms**<br><sub>各任务 24.8–25.5</sub> | **12,390 tok/s**<br><sub>32K prompt</sub> | **11.8 s**<br><sub>通用混合任务（11,276 tok/s）</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4e-prefill-dark.svg">
  <img alt="Qwen3.8-Flash-Next prefill 吞吐随 prompt 长度的变化" src="docs/images/q4e-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4e-decode-workload-dark.svg">
  <img alt="Qwen3.8-Flash-Next 各任务的解码吞吐" src="docs/images/q4e-decode-workload-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/q4e-decode-length-dark.svg">
  <img alt="Qwen3.8-Flash-Next 解码吞吐随 prompt 长度的变化" src="docs/images/q4e-decode-length-light.svg" width="760">
</picture>

- **长上下文解码零衰减**：凭借稀疏 QSA 注意力与 Direct MME/SRAM 执行，解码中位数从 4K 到 **128K** 全程平稳维持在 **137.8–145.2 tok/s**（128K 中位数 **139.9 tok/s**）。
- **长文本 Prefill 加速显著**：分块稀疏 QSA 在 16K–128K 稳定保持 **10.8K–12.0K tok/s**（32K 峰值 **12,390 tok/s**），128K 首 token 耗时仅 **11.8 s**（较 27B 稠密注意力快 **2.2 倍**）。

**按任务**

| 任务 | 解码（tok/s） | 相对通用混合 | 首 token 均值 | 出字间隔均值 |
|---|---:|---:|---:|---:|
| 通用混合 | 131.21 | 基准 | 2,585 ms | 25.04 ms |
| 代码解码 | 125.50 | -4.4% | 2,659 ms | 24.82 ms |
| 结构化 JSON | 160.49 | +22.3% | 2,663 ms | 25.47 ms |
| 散文问答 | 133.88 | +2.0% | 3,509 ms | 25.46 ms |
| 文档知识库 | 124.19 | -5.3% | 3,493 ms | 25.03 ms |
| 数理逻辑 | 130.98 | -0.2% | 2,662 ms | 24.99 ms |

**按 prompt 长度**（6 类任务的平均值；解码取中位数）

| prompt（token） | 首 token | 出字间隔 | prefill（tok/s） | 解码（tok/s） |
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
<summary><b>全部 54 组结果（Qwen3.8-Flash-Next）</b></summary>

**通用混合**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**代码解码**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**结构化 JSON**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**散文问答**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**文档知识库**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**数理逻辑**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

### Qwen3.8-27B（FP8 + DSpine-b16，全场景 54 组实测）

用 **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** 的全场景顺序测试，在一张 Gaudi2 上实测：Qwen3.8-27B FP8 加 DSpine-b16 草稿模型，通过 OpenAI 兼容 API 一次跑一个请求，6 类任务 × 9 种 prompt 长度（512 到 131,072 token）。**54 组全部成功。**

| 单路解码 | 出字间隔（均值） | prefill 峰值 | 128K prompt 首 token |
|:---:|:---:|:---:|:---:|
| **222 tok/s**<br><sub>6 类任务平均，185–260</sub> | **23.0 ms**<br><sub>各任务 22.6–23.3</sub> | **8,791 tok/s**<br><sub>4K prompt</sub> | **25.8 s**<br><sub>通用混合任务</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-dark.svg">
  <img alt="prefill 吞吐随 prompt 长度的变化" src="docs/images/prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-workload-dark.svg">
  <img alt="各任务的解码吞吐" src="docs/images/decode-workload-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-length-dark.svg">
  <img alt="解码吞吐随 prompt 长度的变化" src="docs/images/decode-length-light.svg" width="760">
</picture>

- **Prefill**：2K 到 32K 的 prompt 约 7.3K–8.5K tok/s（4K 峰值 8,791 tok/s），128K 时注意力占大头，仍有约 5.0K tok/s。
- **解码**：16K 以内中位数保持在 228–272 tok/s，上下文到 128K 时仍有约 158 tok/s，出字间隔只从 21.3 ms 增加到 29.4 ms。
- **任务之间**相差 1.41 倍：投机解码在文档知识库和结构化 JSON 上收益最大，在自由行文的散文上最小。

**按任务**

| 任务 | 解码（tok/s） | 相对通用混合 | 首 token 均值 | 出字间隔均值 |
|---|---:|---:|---:|---:|
| 通用混合 | 212.34 | 基准 | 4,919 ms | 22.6 ms |
| 代码解码 | 222.97 | +5.0% | 4,972 ms | 23.3 ms |
| 结构化 JSON | 242.64 | +14.3% | 4,977 ms | 23.0 ms |
| 散文问答 | 184.83 | -13.0% | 5,796 ms | 23.2 ms |
| 文档知识库 | 259.71 | +22.3% | 5,570 ms | 23.2 ms |
| 数理逻辑 | 209.49 | -1.3% | 4,984 ms | 23.1 ms |

**按 prompt 长度**（6 类任务的平均值；解码取中位数）

| prompt（token） | 首 token | 出字间隔 | prefill（tok/s） | 解码（tok/s） |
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
<summary><b>全部 54 组结果</b></summary>


**通用混合**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**代码解码**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**结构化 JSON**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**散文问答**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**文档知识库**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

**数理逻辑**

| prompt | 首 token（ms） | 出字间隔（ms） | prefill（tok/s） | 解码（tok/s） |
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

### 与 vLLM-gaudi 对比

对比对象是我们之前在同一张卡、同一个模型上调优过的 vLLM-gaudi 部署：

| | vLLM-gaudi | **GaudiInfer** |
|---|---:|---:|
| prefill，8K / 32K / 64K prompt | 1.46 / 6.49 / 14.89 s | **0.97 / 4.41 / 10.17 s** |
| 单路解码，对话 prompt | 约 180 tok/s | **约 357 tok/s**（贪心） |
| 105K 上下文每轮验证 | 37.5 ms | **29.5 ms** |

**并发服务**：在早期 Synapse 合批路径下（8 路各带 11K 到 18K 上下文、各生成 2048 token，默认采样），端到端约 **650 tok/s**、8 路同时解码约 **800 tok/s**（`54 ms/轮`）；升级全 64 层 Unified Direct MME+24-TPC+48 MiB SRAM 8 路合批验证后（13K 上下文降至 **`37.9 ms/轮`**，提速 **`+42%`**），27B 的 8 路聚合解码吞吐已突破 **1,000+ tok/s**。**Agent 回合**：90K 上下文、新增 300 token 时，借助前缀缓存，首 token 约 **285 ms**。

> tok/s 取决于草稿 token 被接受的数量，会随内容变化；每轮耗时是更稳定的比较口径。

### 多模态图像与音视频扩散引擎（单卡 Gaudi2）

所有扩散引擎均提供 OpenAI 兼容（`/v1/images/generations`、`/v1/images/edits`）与 ComfyUI 兼容 HTTP 接口，推理路径无 Python 开销：

| 引擎 | 服务程序 | HBM 占用 | 实测端到端 HTTP 耗时 | 能力特性 |
|---|---|---:|---|---|
| **Qwen-Image-2.1-Turbo** | `g2e_qwen21_server` (`:8098`) | 22.6 GiB | **2.34 s**（1024² 文生图 8 步）· **4.2 s**（1–4 图编辑） | FP8 DiT + BF16 3D VAE + Qwen3.5-VL-4B |
| **MiniMax-H3-Image** | `g2e_h3_image_server` (`:8099`) | 56.9 GiB | **4.67 s**（2K 6 步 PDD）· **22.4 s**（4K 16 MP） | 33.1B FP8 DiT + 2D VAE（0.91 s）+ 1–16 参考图编辑 |
| **MiniMax-H3 Video** | `g2e_h3_server` (`:8097`) | ~62 GiB | **~10–30 s**（480p/768p 5s，4/8 步 Turbo LoRA） | DirectH3Attn + 流式 VideoVAE + 双声道 AudioVAE，T2VA / I2VA / FL2VA |

### 一体化创作工作台与实时监控 WebUI

纯 Python 3 标准库实现（零 pip 依赖，`monitor/server.py`，端口 `8002`），整合全部 LLM/VLM 与多模态生成引擎以及实时 `hl-smi` 硬件遥测：

```bash
./monitor/studio_ctl.sh start   # 浏览器访问 http://<host>:8002
```

- **默认打开即硬件监控**：实时展示 Gaudi2 AIP 利用率、HBM、54V+12V 总功耗、温度、SoC 频率、吞吐折线图、Host-RAM 前缀缓存实时预算调节、引擎日志，以及监控页顶部的单卡模型一键切换条。
- **多模态创作工作区**：内置 Mistral 5 Nano / Qwen4 / Qwen3.8 / Inkling-2-Mini 对话与看图、Qwen-Image-2.1 生图与编辑、MiniMax-H3-Image 2K/4K 多图编辑、MiniMax-H3 音视频生成与持久化作品画廊，支持一键跨模型接力（生图 → 编辑 / 首帧生成视频 / VLM 看图分析）。
- **中英文双语与明暗主题**：顶部栏一键切换 **`中 / EN`** 与浅色/深色主题。

## 架构

```mermaid
flowchart LR
    C([OpenAI 客户端]) -->|HTTP / SSE| S[g2e_server<br/>对话模板 · 分词器<br/>工具调用和推理内容解析]
    S --> Q[调度器<br/>解码优先，prefill 按到达顺序<br/>动态 KV 槽位]
    Q --> G[Generator<br/>投机解码轮<br/>拒绝采样]
    G --> D[DSpine 草稿模型<br/>5 层 BF16 环形缓存<br/>批量起草]
    G --> T[Qwen3.8-27B 目标模型<br/>FP8 权重 · GDN 与注意力混合<br/>批量验证]
    G <--> P[(前缀缓存<br/>主机内存 LRU · 锁页池)]
    D --> R
    T --> R[Synapse recipe<br/>编译后的图，缓存在磁盘]
    R --> K[自研 TPC 内核<br/>+ SynapseAI 内核]
    K --> HW[[Gaudi2：MME · TPC · HBM]]
```

每个请求每轮做一次投机解码，多个请求合批执行：

1. **起草**：DSpine 根据目标模型捕获的隐藏特征，提出 16 个候选 token。
2. **验证**：目标模型一次前向给 16 个位置打分，注意力和 GDN 状态按槽位分开。
3. **接收**：贪心请求直接和目标模型的选择比较，采样请求用拒绝采样。接收的前缀提交进 KV 缓存和 GDN 状态，其余回滚。

Synapse 以上的部分全是 C++。每种形状（上下文分档、批大小）的图只编译一次并缓存到磁盘，之后启动约 30 秒。

## 环境要求

- Intel **Gaudi2** 卡和 Habana 驱动。
- **SynapseAI 1.24**（头文件、`libSynapse`、`libtpc_kernels`）和 TPC 编译器 `tpc-clang`。
- CMake ≥ 3.24、支持 C++20 的编译器，推荐用 Ninja。
- Python 3 和 NumPy，只有转换权重时需要。
- 显存：96 GiB HBM 减去权重、草稿模型和工作区之后，剩下的都作为 KV 缓存（自动预算约 51 GiB，约 81.9 万 token）。

## 编译

```bash
git clone https://github.com/JChen-318/GaudiInfer.git
cd GaudiInfer
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

会编译完全解耦的各模型独立引擎库、各自独立的 TPC 内核库（`libg2e_tpc_{mistral5,qwen35,qwen4_moe,qwen4_exp,inkling,h3}.so`）、各模型专用服务器（`build/g2e_mistral5_server`、`build/g2e_qwen35_server`、`build/g2e_qwen4_moe_server`、`build/g2e_qwen4_exp_server`、`build/g2e_inkling2_server`、`build/g2e_qwen21_server`、`build/g2e_h3_image_server`、`build/g2e_h3_server`）以及自动路由封装 `build/g2e_server`。也支持单模型增量编译（如 `cmake --build build --target g2e_mistral5_server` 或 `g2e_qwen4_moe_server`），不会触发其他模型的重新链接或 Synapse recipe 缓存失效。SDK 不在 `/usr` 下时，设置 `SYNAPSEAI_ROOT`。

## 模型准备

先把模型转换成 `.g2w` 权重包，只需要做一次：

```bash
# NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano MXFP4 MoE，1M 上下文，内置 MTP-3）
python3 tools/convert_mistral5.py       /models/NemoChonk-Nano-95B-A7B-Preview  packs/nemochonk-nano-95b.g2w

# Qwen4-35B-A3B-FP8（40L MoE，1M 上下文）+ DFlash2 + Vision
python3 tools/convert_qwen4_moe.py      /models/Qwen4-35B-A3B-FP8          packs/qwen4-35b-a3b-fp8.g2w
python3 tools/convert_qwen4_dflash2.py  /models/Qwen4-35B-A3B-DFlash2      packs/qwen4-35b-a3b-dflash2.g2w
python3 tools/convert_vision.py         /models/Qwen4-35B-A3B-FP8          packs/qwen4-35b-a3b-vision.g2w

# Qwen3.8-Flash-Next（48L NVFP4 MoE，256K 上下文）+ DFlash2 + Vision
python3 tools/convert_qwen4_exp.py      /models/qwen3.8-flash-next-nvfp4   packs/qwen3.8-flash-next-nvfp4.g2w
python3 tools/convert_qwen4_dflash2.py  /models/qwen3.8-flash-next-dflash2 packs/qwen3.8-flash-next-dflash2.g2w

# Qwen3.8-27B FP8 + DSpeed / DSpine-b16 + Vision
python3 tools/convert_qwen35.py  /models/qwen3.8-27b-fp8         packs/qwen3.8-27b.g2w
python3 tools/convert_dspeed.py  /models/qwen3.8-27b-dspeed      packs/qwen3.8-dspeed.g2w
python3 tools/convert_dspine.py  /models/qwen3.8-27b-dspine-b16  packs/dspine-b16.g2w
python3 tools/convert_vision.py  /models/qwen3.8-27b-fp8         packs/vision.g2w
```

把权重包放在内存盘上（比如 `/dev/shm`），服务器启动可以缩短到约 30 秒。

### Inkling-2-Mini

`g2e_server` 也可以部署 [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（循环式 MoE 模型：24 个存储层，每个 token 做 48 次层计算；0–19 层为原生 NVFP4 专家权重，20–23 层为原生 MXFP8 专家权重，无舍入地保存在 17.65 GiB 的权重包中），支持最多 8 个槽位、批量解码、DSpark 投机解码、图片输入、可配置的设备端 BF16 权重缓存（`G2E_INK_BF16_CACHE`）以及最长 1M token 的上下文。它有独立的转换脚本、权重包校验脚本、SCAL 配置（`tools/scal-g2e-ink.json`）和引擎开关，详见 [docs/inkling2.md](docs/inkling2.md)。


## 运行

```bash
# NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano MXFP4，零 Synapse Direct-SCAL，1M 上下文，内置 MTP-3）
sudo ./build/g2e_mistral5_server \
    --model-dir    /models/NemoChonk-Nano-95B-A7B-Preview \
    --target-pack  packs/nemochonk-nano-95b.g2w \
    --served-model-name mistral5-nano-95b \
    --port 8000 --max-model-len 1048576 --slots 8 \
    --spec-mode auto --mtp-k 3 --reasoning-parser mistral

# Qwen4-35B-A3B-FP8（1M 上下文，Hybrid-4/8 MTP+DFlash2 自动投机）
sudo ./build/g2e_server \
    --model-dir    /models/Qwen4-35B-A3B-FP8 \
    --target-pack  packs/qwen4-35b-a3b-fp8.g2w \
    --draft-pack   packs/qwen4-35b-a3b-dflash2.g2w \
    --vision-pack  packs/qwen4-35b-a3b-vision.g2w \
    --served-model-name qwen4-35b-a3b \
    --port 8000 --max-model-len 1048576 --slots 8 \
    --spec-mode auto --reasoning-parser qwen3

# Qwen3.8-27B FP8（262K 上下文，DSpeed / DSpine 投机）
sudo ./build/g2e_server \
    --model-dir    /models/qwen3.8-27b-fp8 \
    --target-pack  packs/qwen3.8-27b.g2w \
    --draft-pack   packs/dspine-b16.g2w \
    --vision-pack  packs/vision.g2w \
    --served-model-name qwen3.8-27b \
    --port 8000 --max-model-len 262144 --slots 8 \
    --reasoning-parser qwen3
```

设置 `G2E_RECIPE_CACHE=/path/to/dir` 可以让编译好的图在重启后继续使用；第一次启动要编译，约 10 分钟。`tools/server_ctl.sh start|stop|restart` 把上面的命令包装成后台服务。

### Docker 部署

仓库内置了多阶段 `Dockerfile`（纯 C++ Ubuntu 24.04 + SynapseAI 运行时，不含 PyTorch）与 `docker-compose.yml`：

```bash
docker compose build
docker compose up -d
```

可通过环境变量覆盖宿主机路径与服务参数（`G2E_HOST_MODEL_DIR`、`G2E_HOST_PACKS_DIR`、`G2E_HOST_RECIPES_DIR`、`G2E_PORT`、`G2E_MAX_MODEL_LEN`、`G2E_SLOTS`、`HABANA_VERSION`）。当宿主机 `/dev/shm/g2e/*.g2w` 存在时（配合 `ipc: host`），容器入口脚本会自动优先从内存盘加载权重包。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--max-model-len` | 32768 | prompt 加生成的最大长度（Mistral 5 Nano / Qwen4-35B-A3B / Inkling-2-Mini 最高 1048576；Qwen3.8-27B / Qwen3.8-Flash-Next 最高 262144） |
| `--slots` | 8 | 同时驻留的请求数 |
| `--kv-cache-gib` | 0（自动） | 所有槽位共享的 KV 预算 |
| `--draft-pack` | 无 | 开启 DFlash2 / DSpeed / DSpine / DSpark 投机解码 |
| `--vision-pack` | 无 | 开启图片输入（`data:` URL） |
| `--reasoning-parser` | 无 | `qwen3`：把 `<think>` 内容拆到 `reasoning_content`；`mistral`：解析 `[THINK]` 与 Tekken v15 工具调用 |
| `--api-key` | 无 | 要求请求带 `Authorization: Bearer <key>` |

## API

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "用两句话解释投机解码。"}],
  "stream": true
}'
```

| 接口 | |
|---|---|
| `POST /v1/chat/completions` | 对话，流式或非流式；工具调用；图片；`stream_options.continuous_usage_stats` |
| `POST /v1/completions` | 普通补全 |
| `GET /v1/models`、`/health`、`/version` | 模型列表和存活检查 |
| `GET /stats` | 槽位、KV 用量、前缀缓存命中、吞吐 |

请求和响应格式与 vLLM 的 OpenAI 兼容服务一致，现有客户端不用改。

## 环境变量开关

| 变量 | 作用 |
|---|---|
| `G2E_RECIPE_CACHE=DIR` | 编译好的 Synapse 图的磁盘缓存目录 |
| `G2E_KV_FP8=1` | FP8（E4M3）KV 缓存：KV 和前缀缓存容量翻倍，速度不变 |
| `G2E_NO_BATCH=1` | 各请求逐个跑，不合批 |
| `G2E_BATCH_PROF=1`、`G2E_VERIFY_PROF=1` | 批量轮各部分的耗时 |
| `G2E_PREFILL_LOG=1` | 每次 prefill 前向和状态快照的耗时 |
| `G2E_Q4M_QSA_LONG_STRIDE` | Qwen4 QSA prefill 查询步长（默认 `1` = 全量无抽样；可选 `auto`/`2`/`4`/`8` 换取更高 512K–1M prefill 吞吐） |
| `G2E_Q4M_QSA_FAST_SM` | Qwen4 SDPA Softmax 模式（默认 `0` = 标准 `SDPA_DEFAULT_SOFTMAX`；可选 `1` 开启 `SDPA_SOFTMAX_HF8_1C`） |
| `G2E_Q4M_QSA_QTILE`、`G2E_Q4M_QSA_MSEL` | Qwen4 QSA prefill Tile 大小（默认 `256`，可选 `128`）与每 Tile 选块数（默认 `640`，最高 `1024`） |
| `G2E_M5_MTP_MAX_BATCH` | Mistral 5 Nano 无损自适应合批阈值（默认 `5`：`B ≤ 5` 走合批 MTP-3，`B ≥ 6` 切合批 `B×1`，`C=8` 可达 `478–500 tok/s`） |
| `G2E_M5_FP8_IK`、`G2E_M5_FP8_LM` | Mistral 5 Nano 索引器 K / `lm_head` 精度（默认 `0` = 100% 无损 BF16；设为 `1` 可选 FP8） |

## 目录结构

```
apps/                 各模型独立 OpenAI 服务器（g2e_mistral5_server、g2e_qwen35_server、g2e_qwen4_moe_server、
                      g2e_qwen4_exp_server、g2e_inkling2_server）+ 公共 HTTP 前端（apps/server/）+ 自动路由 g2e_server、
                      g2e_qwen21_server、g2e_h3_image_server、g2e_h3_server、g2e_h3_cli
include/g2e/, src/    解耦的独立模型引擎模块（g2e_base + g2e_mistral5、g2e_qwen35、g2e_qwen4_moe、g2e_qwen4_exp、
                      g2e_inkling2、g2e_h3、g2e_qwen21）与基于 .so 内容哈希的 recipe 缓存隔离
tpc/flashinfer_gaudi/ 按模型拆分的自研 TPC-C 内核库（libg2e_tpc_{mistral5,qwen35,qwen4_moe,qwen4_exp,inkling,h3}.so）
monitor/              GaudiInfer Studio & Monitor 一体化工作台（中英双语、零 pip 依赖）
docs/                 实测原始 CSV（docs/benchmarks/）、SVG 图表（docs/images/）、模型说明文档
tools/                权重转换（生成 .g2w 权重包）、MME 描述符与启动脚本
third_party/          cpp-httplib、nlohmann/json、stb_image、llama.cpp 的 unicode 和 jinja（随仓库附带）
```

## 进度与计划

GaudiInfer 仍在积极开发中，面向单卡 Gaudi2 部署。

- [x] NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano MXFP4 MoE，零 Synapse Direct-SCAL prefill & decode，100% 无损 BF16 DSA + 纯 VPU 精确 Top-2048 + 内置 MTP-3，1M 上下文，256K prefill `5,213 tok/s`，`C=1` `125–204 tok/s` / `C=8` `478–500 tok/s`）
- [x] Qwen4-35B-A3B-FP8（1M 上下文、Rolling-SRAM QSA prefill `25.8K tok/s`、Hybrid-4/8 MTP+DFlash2 无损联合树投机、`352 MiB` QSA 工作区、5s SSE 保活）
- [x] Qwen3.8-Flash-Next（48L 512E NVFP4 MoE + Host-RAM PLE + DFlash2，`12.4K tok/s` prefill，至 128K 解码零衰减 `134–140 tok/s`）
- [x] Qwen3.8-27B FP8 目标模型、DSpeed（R=32 树形验证）与 DSpine 投机解码（贪心和采样）、262K 上下文、连续批处理、前缀缓存、图片输入、可选 FP8 KV 缓存
- [x] Inkling-2-Mini 循环式 NVFP4/MXFP8 MoE + DSpark + 1M 上下文
- [x] 融合的长上下文注意力（Direct MME + SRAM 引擎，分数和概率留在 SRAM）
- [x] 原生 MiniMax-H3 音视频引擎（DirectH3Attn、流式 VideoVAE、热切换 4/8 步 Turbo LoRA、首尾帧 FL2VA）
- [x] 原生 Qwen-Image-2.1-Turbo（1024² 2.34 s）与 MiniMax-H3-Image（2K 4.67 s、4K 16 MP 22.4 s）
- [x] 一体化中英双语 Studio & Monitor WebUI（单卡引擎切换 + 实时硬件监控 + Host-RAM 前缀缓存热调 + 作品画廊）
- [x] 树形投机解码（Hybrid-4/8 MTP+DFlash2 联合树、DFlash2 0Tr-FGCB-Tree、DSpeed R=32 树形验证）
- [x] 8 路合计解码 ≥ 1000 tok/s（已在 Qwen3.8-27B 上达成：8 路 Direct MME+TPC+SRAM 合批验证，13K 上下文 `37.9 ms/轮`）

## 致谢

- [cpp-httplib](https://github.com/yhirose/cpp-httplib)、[nlohmann/json](https://github.com/nlohmann/json)、[stb_image](https://github.com/nothings/stb)，以及 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 unicode 和 Jinja 代码（放在 `third_party/`，附各自的许可证）。
- Mistral AI（`NemoChonk-Nano-95B-A7B-Preview`）、Qwen 团队（`Qwen4` / `Qwen3.8`），以及 DSpine / DFlash2 作者。
- Intel Habana 的 Gaudi2 SynapseAI SDK 和 TPC 工具链。
