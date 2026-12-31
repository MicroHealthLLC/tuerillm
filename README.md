# TueriLLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Releases](https://img.shields.io/github/v/release/MicroHealthLLC/tuerillm)](https://github.com/MicroHealthLLC/tuerillm/releases)
[![Pure Rust](https://img.shields.io/badge/Pure_Rust-Zero_Python_%7C_Zero_CUDA_Toolkit-orange.svg)](#workspace)

Fast, lean, pure-Rust LLM & multimodal inference engine — one standalone binary, **Apache-2.0**, zero Python, zero CUDA toolkit, zero cuBLAS/NCCL. Built to run everywhere from multi-GPU datacenter clusters (**Server Mode**, vLLM replacement) to single-developer laptops and workstations across **NVIDIA, Apple Silicon, AMD Radeon, Intel Arc/iGPU, and CPU** (**Desktop Mode**, native local runtime for **TueriDev**).

> **Multi-format & multimodal:** Native execution across **20 GGUF bit sizes** (`F32`, `BF16`, `F16`, `FP8`, `Q8_0/1/K`, `Q6_K`, `Q5_K/0/1`, `Q4_K/0/1`, `IQ4_NL/XS`, `Q3_K`, `Q2_K`, `TQ1_0`, `TQ2_0`, lossless `MXFP4`) plus Hugging Face **Safetensors**, **ONNX**, and **GGML** bundles — covering **Chat/Reasoning LLMs**, **Omni** (text + vision + audio), **STT** (`Whisper`, `Parakeet`, `Moonshine`), **TTS** (`Kokoro`, `Orpheus`, `Parler-TTS`, `Bark`), **Music** (`ACE-Step`, `MusicGen`, `Stable Audio`), **Video** (`Wan 2.1`, `LTX-Video`, `CogVideoX`, `HunyuanVideo`), and **BERT Encoders** (`/v1/embeddings`, `/v1/rerank`, `/v1/classify`). See [docs/VLLM_REPLACEMENT.md](docs/VLLM_REPLACEMENT.md).

---

## Two Operating Modes (CLI & TUI)

Switch instantaneously between **Server Mode** and **Desktop Mode** via CLI flags (`--mode server|desktop`, `tuerillm desktop`) or directly inside the interactive **TUI Control Center** (`tuerillm`).

| Capability | Server Mode (`--mode server`, default) | Desktop Mode (`--mode desktop` / `tuerillm desktop`) |
|---|---|---|
| **Target** | Multi-user datacenter & team serving (vLLM replacement) | Local developer workstation / laptop (native local runtime for **TueriDev**) |
| **UX** | CLI, TOML/env config, interactive TUI Control Center | TUI-only local workstation + zero-flag CLI (`tuerillm desktop`) |
| **Hugging Face Downloads** | **Unrestricted** — pull any GGUF, Safetensors, or ONNX repo | **Strict curated allowlist** — only verified **Strata**, **LocalMaxxer** & **Colibri** desktop models |
| **Hardware & Memory** | Multi-GPU TP / DP / EP / PP, Paged KV (`FP16`/`BF16`/`FP8`), CUDA graphs | Auto-detects CPU, RAM, VRAM/unified memory & disk; tiered **VRAM → RAM → SSD** placement |
| **Default Port & APIs** | `0.0.0.0:8080` — OpenAI/vLLM `/v1/*`, MCP `/mcp`, Prometheus `/metrics` | `127.0.0.1:8080` — native OpenAI `/v1/*`, MCP `/mcp`, `/healthz` |
| **Security** | Optional `sha256:` API keys, RBAC/model ACLs, RPM/TPM/daily quotas, native HTTPS/TLS (`--tls-self-signed`), SSRF guards | Localhost (`127.0.0.1:8080`) zero-key developer workflow by default |

### The TUI

Running `tuerillm` opens a full-screen terminal interface in the same style as TueriDev:

- **A menu bar on top.** Chat · Server · Models · Hardware · Config · View · Help. Open it with **F10**, **Alt+letter**, or a mouse click.
- **A chat window.** Chat with the model you start (**Server ▸ Start a model**) or connect to (`/connect <url>`). Replies stream in as formatted Markdown (headings, lists, code blocks, tables), with the reasoning trace and TTFT and tok/s for each reply.
- **Command output in the same window.** Menu items and `/commands` (`/hw`, `/models`, `/pull`, `/doctor`, `/bench`, `/status`, …) run there, colors and progress bars included. Type `/` to see the list.
- **Guided flows when needed.** Setup, security, TLS, engine tuning and updates open the step-by-step menus, then return to the full screen.

### Updates

Every push to `main` publishes a GitHub Release. TueriLLM checks for a new one at most once a day. The TUI shows a **⬆ available** badge, and interactive CLI commands print a one-line notice. `tuerillm update` (or **Help ▸ Update TueriLLM**) picks the download that matches how TueriLLM was installed: the standalone binary, AppImage, `.deb`, `.rpm`, or macOS `.pkg`. It checks the file's SHA-256 against `SHA256SUMS.txt` before installing, and uses `sudo` for package installs. Set `TLLM_NO_UPDATE_CHECK=1` to turn off the background check, for example on air-gapped hosts.

---

## Server Mode (Multi-User Datacenter Serving)

Designed as a pure-Rust drop-in replacement for vLLM on NVIDIA GPUs from **Turing (`sm_75`)** through **Ampere (`sm_80/86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_100/120`)** — dynamically loading only `libcuda` from the host driver.

### Tested Models & Live Benchmarks (vs. vLLM)

All numbers below are live, uncached measurements on our multi-GPU RKE2 cluster using the same models, prompts, and concurrency sweeps as vLLM (all throughput in **tok/s**; prefill measured with randomized uncached prompts):

| Model & Quant (Config) | Hardware | Single Decode | Prefill 8k / 32k | 5 Users / 32 Users | Live Tag | Status vs. vLLM |
|---|---|---:|---:|---:|---|---|
| **Gemma-4-E4B-IT**<br>(`Q8_0` + BF16 ViT, 128K ctx, DP1, FP8 KV) | 1× RTX 4090 (24 GB) | **125.5** *(vs 112.6, +11.5%)* | **20,651** *(vs 20,122, +2.6%)* / **18,649** *(vs 16,614, +12.2%)* | **556.6** *(vs 519.6, +7.1%)* / **2,722.0** *(vs 2,401.2, +13.4%)* | `sha-4d2887bd` | **5 / 5 ahead** |
| **Mistral NemoChonk Flash 422B-A24B**<br>(`MXFP4` + Q8_0 trunk, 1M ctx, TP8, MTP 3, FP8 KV) | 8× RTX 4090D (48 GB, dual-NUMA Gen4) | **170.9** *(vs 125.1, +36.6%)* | **5,267** *(vs 4,202, +25.3%)* / **4,620** *(vs 4,027, +14.7%)* | **354.3** *(vs 279.1, +26.9%)* / **829.8** *(vs 494.3, +67.9%)* | `sha-dae484f7` | **5 / 5 ahead** |
| **Mistral NemoChonk Nano 95B-A7B**<br>(`UD-Q8_K_XL` / Q8_0 ISQ, 1M ctx, TP8, MTP 3, FP8 KV) | 8× RTX A6000 (48 GB, dual-NUMA Gen4) | **155.6** *(vs 151.9, +2.4%)* | **7,610** *(vs 6,330, +20.2%)* / **6,412** *(vs 4,710, +36.1%)* | **485.9** *(vs 389.0, +24.9%)* / **1,283.2** *(vs 884.0, +45.2%)* | `sha-dae484f7` | **5 / 5 ahead** |
| **Muse Glimmer 1.5 30B (Ora 3.1bpw)**<br>(Ora 3.1bpw GGUF, 1M ctx, **DP2** (one copy per GPU), DFlash-2 k≤15, FP8 KV) | 2× RTX A6000 (48 GB) | **34–52** live per copy *(vLLM Q8 TP4 on 4× A5000: 123.8)* | — | 4 users: **93** total on one A5000 test copy (was 67) | `sha-19ab438b` | **Behind on single stream**: plain decode is limited by IQ2/IQ3 unpack arithmetic (llama.cpp: 37 tok/s on the same file and card); the plan is a cheaper drafter verify step, see `docs/WORK_IN_PROGRESS.md` |
| **Nemotron-Cascade-3-30B-A3B**<br>(`Q8_0`, TP2, FP8 KV, no spec) | 2× RTX A6000 (48 GB) | **161.9** *(vs 171.1 `llama.cpp` Q4_K_M, -5.4% at full Q8_0)* | **11,896** *(vs 4,388.9, 2.7×)* / **11,602** | **423.0** *(vs 219.8, 1.92×)* / **1,317.7** | `sha-01dc0c46` | **Live**, 0 errors |
| **Dory2.0-4B** *(K=4 loops)*<br>(`BF16`→`Q8_0`, 204,800 ctx, DP1, self-spec `k=6`) | 1× RTX 4090 (24 GB) | **100.9** *(vs 90–100 Q4/Q5_K_M target)* | **6,362** / **6,351** | **296.2** *(59.9/u)* / **878.2** | `sha-84d53922` | **Live**, at target at full `Q8_0` |
| **Mistral Multimodal Embed 1B**<br>(`BF16`, 128K ctx, DP1, dim 1024) | 1× RTX 4090 (24 GB) | **34.2 ms** median *(min 33.8 ms)* | — | — | `sha-31197e17` | **Live** |

\* *Glimmer's 5u/32u peak figures (`132.6 / 304.8 tok/s`) were measured on `sha-37b71483`; on `sha-dae484f7` the node carried continuous production load (`B=7`, 74–96% GPU util), so its idle single-stream probe (vs. 123.8 tok/s target) is pending a quiet window (`105.4 / 273.1 tok/s` under live `B=7` load).*

#### Additional Measured Server Benchmarks (RTX A5000 & Recent Models)

Measured live with uncached prompts and coherent output verification (all throughput in **tok/s**; `—` denotes unmeasured or capped by VRAM/context):

| Model | Hardware / Config | Quant / Build | Single Decode | Target (Single) | Prefill (~8k) | Target (Prefill) | 5 Users | Target (5u) | 32 Users | Startup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Inkling-2-Mini** | 1× RTX A5000 (24 GB) | `UD-Q4_K_M` GGUF / `v0.22.0` | 54.8 | 138.8–141 | 1,668 *(8,216 tok)* | — | 130.2 | — | 248.4 | 198s |
| **Inkling-2-Mini** | 1× RTX A5000 (24 GB) | HF `NVFP4`+`MXFP8` / **`v0.24.2`** (`e989887`) | **79.8** *(79.6–79.8)* | 138.8–141 | **1,962** *(8,300 tok)* | — | 145.3 *(30.2/u)* | — | 267.8 *(8.7/u)* | — |
| **Inkling-2-Mini** | 1× RTX A5000 (24 GB) | HF `NVFP4`+`MXFP8` / **`v0.24.3`** (`352ea8a`) | 79.4 *(79.2–79.4)* | 138.8–141 | 1,833 *(8,242 tok)* | — | **146.2** *(30.4/u)* | — | **272.1** *(8.8/u)* | — |
| **Ripple-65B-Preview** | 2× RTX A5000 (`tp2`, no spec) | `Q4_K_M` / `v0.22.1` | 24.3 | — | 698 *(6,709 tok)* | — | 94.5 | — | 383.2 | 264s |
| **Ripple-65B-Preview** | 4× RTX A5000 (`tp4` + DFlash-2 `k≤15`) | `Q4_K_M` / `v0.22.1` | **174.1** *(172.1–174.1)* | — | **784** *(6,692 tok)* | — | **138.1** | — | **476.3** | **66s** |
| **Nemotron-Cascade-3-30B-A3B** | 2× RTX A6000 (`tp2`, no spec) | `Q8_0` / **`v0.24.0`** (`sha-00bb6044`) | **160.8** *(160.4–160.8)* | 171.1 *(`llama.cpp` Q4_K_M)* | **8,151** *(6,303 tok)* | 4,388.9 | **415.7** *(84.5/u)* | 219.8 | **1,041.7** *(34.4/u, cold)* | — |
| **Dory2.0-4B** *(K=4)* | 1× RTX 4090 (`dp1`, self-spec `k=6`) | `BF16`→`Q8_0` / `sha-84d53922` | **98.1** *(96.1–98.1)* | 90–100 *(Q4/Q5_K_M)* | — | — | **297.1** *(60.6/u)* | — | — | — |
| **Dory2.0-4B** *(K=4)* | 1× RTX A5000 (`dp4a`) | `NVFP4` / `v0.22.1` | 38.8 *(34.3–38.8)* | — | 498 *(6,302 tok)* | — | 38.4 | — | 83.6 | 26s |

*Notes:*
- *`Nemotron-Cascade-3-30B-A3B` (`tp2 Q8_0`) also measured **8,516 tok/s** prefill at ~32k (25,208 tok, 2.96s TTFT) with **24.0 GiB/GPU** KV cache headroom. Its single-stream SSE decode trace confirmed a steady 6.23 ms median inter-token gap (`160.6 tok/s`).*
- *`Inkling-2-Mini` 32k prefill is capped at `max_model_len=16384` on 24 GB RTX A5000 (`—`).*

#### `Inkling-2-Mini` Optimization Progression (`1× RTX A5000`, HF `NVFP4`+`MXFP8`)

| Metric | `v0.23.1` (`cf6f614`) | `v0.24.1` (R1, `525ad2b`) | `v0.24.2` (R2, `e989887`) | `v0.24.3` (R3, `352ea8a`) | vs. `v0.23.1` |
|---|---:|---:|---:|---:|---:|
| **Single decode** | 56.1 tok/s | 76.1 tok/s | **79.8 tok/s** | 79.4 tok/s | **+42.2%** *(R2)* / +41.5% *(R3)* |
| **CUDA graph replay (b=1)** | 17.17 ms | 12.47 ms | **11.84 ms** | 11.90 ms | **-5.33 ms (-31.0%)** |
| **Prefill (~8k)** | 1,813 tok/s | 1,865 tok/s | **1,962 tok/s** | 1,833 tok/s | **+8.2%** *(R2)* |
| **5 users aggregate** | 129.6 tok/s | 141.1 tok/s | 145.3 tok/s | **146.2 tok/s** *(30.4/u)* | **+12.8%** |
| **32 users aggregate** | 247.6 tok/s | 265.5 tok/s | 267.8 tok/s | **272.1 tok/s** *(8.8/u)* | **+9.9%** |
| **Startup** | 100s | — | — | — | — |

*Current gap to `138.8–141 tok/s` (`~7.1 ms`): `v0.24.3`'s `U=2` split-down GEMV regressed `+0.071 ms` vs. `U=3` (`1.610 ms` vs. `1.539 ms`, to be reverted while keeping the faster `ink_route_w32_f32` router). More importantly, `Q8_0` dense projections (`1.25 GB`) + `lm_head` (`0.49 GB`) account for `1.74 GB/token` (46% of the `3.76 GB/token` active bytes); quantizing them to `Q4_K`/`NVFP4` is the remaining step to match 4-bit reference speeds.*

**Key optimizations driving these Server Mode results:**
- **Topology-aware TP All-Reduce:** unidirectional 4-slot warp-coalesced `p2p_ring_q8` (`bidir=0`) for `w > 4` dual-NUMA Gen4 nodes; pinned host Q8 ring for `w = 4` Gen3 switch nodes; `ll_allreduce_2stage_q8` & peer-VRAM push for decode/verify.
- **NemoChonk (95B & 422B):** Tensor-Core (`mma.sync.m16n8k16`) chunkwise WY Gated DeltaProduct prefill + `PREFILL_SUBCHUNK=4096`, spill-free register-resident GDP decode/verify scan (`tj8_ks16`), zero-replay GDP verify state snapshots, batched CUDA-graphed MTP (`B >= 2`), and folded MoE shared+routed all-reduce.
- **Nemotron-Cascade-3 (TP2/EP):** Mamba-2 head-group sharding, attention q/k/v sharding (`kv_replicated=false`), expert-parallel MoE (zero re-quant on `Q8_0`), rank-0 `out_norm`/`lm_head`, and lockstep CUDA-graph replay over P2P `TpGroup`.
- **Inkling-2-Mini:** native `BF16` fused loop controllers, direct `m=1` `Q8_0` MoE GEMV, hoisted NVFP4 `x` loads, 4-row/warp split-expert down GEMV, fused `sigmoid_mul`, and single-warp zero-barrier router (`ink_route_w32_f32`).
- **Gemma-4 & Muse-Glimmer:** Marlin-style in-place repacked `Q8_0` Tensor-Core GEMMs, `head_dim=512` FA2 prefill, exact on-device GPU sampling, `glim_sk` split-K tuning (`s=1` fast path), and 16-row `cp.async.cg` DFlash-2 attention.

**Exact Hugging Face GGUF references tested in Server Mode:**
- `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Q8_0` + DFlash-2 sidecar)
- `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q8_K_XL` + Q8_0 ISQ + MTP + Vision)
- `ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF` (`MXFP4` + MTP + Vision)
- `bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` (`Q8_0`, `tp2`)
- `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (`BF16`→`Q8_0`, `K=4`)
- Gemma-4-E4B-IT (`Q8_0` + BF16 ViT) & Mistral-Multimodal-Embed-1B (`BF16`)

### Why Server Mode Is Fast & Production-Ready

- **Pure-Rust PTX Kernels:** `dp4a` `Q8_1`-activation GEMV, Marlin-style in-register dequant Tensor-Core `mma.sync` GEMM, fused QKV/SwiGLU/GeGLU, GPU PagedAttention (`FP16`/`BF16`/`FP8` KV), bucketed CUDA graphs, on-GPU argmax, and lossless speculative decoding (`MTP`, `DFlash` EAGLE-3, `ngram`).
- **True Multi-User Fairness:** Continuous batching, chunked prefill, content-addressed prefix caching across tenants, per-key round-robin scheduling, and automatic Data / Tensor / Expert Parallelism.
- **Enterprise Security Built In:** Zero-friction local mode when `api_keys = []`; when enabled, supports `sha256:` hashed keys, SIGHUP live key reload, per-key model ACLs, role scopes (`inference`/`admin`), RPM + TPM + daily token budgets, IP/CIDR allowlists, SSRF-hardened multimodal image fetching, native `rustls` HTTPS/TLS (`--tls-cert`/`--tls-key` or 1-flag `--tls-self-signed`), and MCP AI Administration (`tuerillm mcp-serve` & `POST /mcp`).

---

## Desktop Mode (Strata + LocalMaxxer + Colibri Approach for TueriDev)

Desktop Mode turns TueriLLM into a fast, TUI-driven local model runtime for laptops and workstations — borrowing the **Strata** (`Niko1221/Strata`), **LocalMaxxer** (`LocalMaxxer/LocalMaxxer`), and **Colibri** (`JustVugg/colibri`) hierarchical **VRAM → Host RAM → NVMe/SSD** execution strategy so large sparse MoE models run smoothly even on 4–24 GB GPUs and 8–64+ GB workstations without OOMs, across **Apple Silicon (Metal)**, **AMD Radeon (Vulkan/DX12)**, **Intel Arc & iGPU (Vulkan/DX12)**, and **NVIDIA (CUDA/WGPU)**.

### Desktop Mode Benchmarks (one RTX A5000 over Vulkan, 2026-12-31)

Desktop Mode is GPU only. Models that do not fit in VRAM get their experts predicted and swapped in ahead of use; nothing is computed on the CPU. These are decode / prompt numbers in tok/s against llama.cpp (Vulkan for models that fit; its best CPU-offload setting for models that do not) on the same card and file.

| Model | TueriLLM decode | llama.cpp decode | TueriLLM prompt | llama.cpp prompt | Notes |
|---|---:|---:|---:|---:|---|
| Gemma-4 E4B Q8_0 | 77 | 97 | 1,873 | 7,459 | prompt 2x faster since the wgpu 29 / tensor-core upgrade |
| Nemotron Cascade-3 | 125 | — | — | — | was 26 |
| Qwen4-35B-A3B Ora | 77 | 125 | 857 | ~2,700 | was 17 |
| Inkling-2-Mini Ora | 59 | 92 | 427 | — | |
| Qwen3-Coder-Next (bigger than VRAM) | 31–43 | 29.6 | 30–116 | 50 | ahead; loads in about 22 s |
| NemoChonk-95B (bigger than VRAM) | 33.4 | 53–69 | 228 | 269–577 | was 16 |
| DeepSeek-V4.1 (bigger than VRAM, RTX 4090D) | 11.7 | 2.3–2.8 | — | — | 4x llama.cpp |
| Dory2.0-4B, 1 / 4 loops | 43.6 / 24.9 | — | — | — | target ~137 / 57 (llama.cpp cannot run Dory2) |

Work toward meeting or beating llama.cpp on every row is tracked in `docs/WORK_IN_PROGRESS.md`. Mac numbers come from owner testing on an M4 16 GB.

### Cross-Platform GPU, iGPU & CPU Support

| Platform / Vendor | Backend | Hardware Covered |
|---|---|---|
| **NVIDIA** (Linux & Windows) | Native Rust-to-PTX `tllm-cuda` (fallback to `tllm-wgpu`) | Turing (`RTX 20xx`/`T4`), Ampere (`RTX 30xx`/`A-series`), Ada (`RTX 40xx`/`L4`/`L40S`), Hopper (`H100`/`H200`), Blackwell (`RTX 50xx`/`B200`) |
| **Apple Silicon** (macOS `arm64`) | Pure-Rust `tllm-wgpu` (**Metal**) | M1, M2, M3, M4, M5 (Base, Pro, Max, Ultra) with unified-memory sizing |
| **AMD Radeon** (Linux & Windows) | Pure-Rust `tllm-wgpu` (**Vulkan** / **DX12**) | RX 6000/7000/9000 dGPUs, Strix Halo APUs, Radeon AI PRO & integrated iGPUs |
| **Intel Graphics** (Linux & Windows) | Pure-Rust `tllm-wgpu` (**Vulkan** / **DX12**) | Intel Arc A/B-series (Alchemist, Battlemage), Iris Xe & Lunar Lake iGPUs |
| **Any CPU** (Linux, macOS, Windows) | Multi-threaded pure-Rust `CpuGgufBackend` | Zero-GPU fallback with automatic mmap/SSD streaming |

### Automatic Hardware, RAM, VRAM & Storage Detection

Before downloading a single gigabyte, Desktop Mode probes your CPU, total & available system RAM, every discrete/integrated GPU (or Apple Silicon unified memory), and free disk space at the model cache directory — classifying each curated model as **Optimal (VRAM/Unified)**, **Tiered (VRAM + RAM)**, **SSD Streaming**, or **Insufficient RAM/Storage**:

```bash
tuerillm desktop hardware      # inspect OS, CPU, RAM, GPUs/iGPUs, unified memory & free disk
tuerillm desktop models        # list curated catalog with live fit tier & recommended quant for this machine
tuerillm desktop               # launch TUI Control Center directly in Desktop Mode (127.0.0.1:8080)
tuerillm serve --mode desktop qwen4-35b-a3b
```

### Curated Desktop Mode Model Catalog (Strict Allowlist)

> **Download Policy:** In **Desktop Mode**, Hugging Face downloads (`pull`, `serve`, `run`, and TUI downloads) are strictly restricted to the verified **Strata**, **LocalMaxxer**, and **Colibri** models below to guarantee predictable fit, speed, and quality on consumer hardware. Switch to **Server Mode** (`--mode server`) at any time to pull any Hugging Face repository.

| # | Model ID | Model & Family | Origin | Params (Active) | Min VRAM | Min RAM | Pack Sizes / Highlights |
|---:|---|---|---|---|---:|---:|---|
| 1 | `lfm2.5-8b-a1b` | **LFM2.5-8B-A1B** | LocalMaxxer | 8B (1B active) | 4 GiB | 8 GiB | `5.2–8.5 GiB` (`Q4_K_M`, `UD-Q4_K_XL`, `Q8_0`) — ~150 tok/s entry tier |
| 2 | `inkling-2-mini` | **Inkling 2 Mini** | Strata + Colibri | Mini MoE (2.5B) | 4 GiB | 12 GiB | `9.1–21.3 GiB` (GSQ-RCO `Q2_K_XL`/`IQ3_S`, `UD-IQ4_XS`/`UD-Q4_K_XL`/`UD-Q8_K_XL`) |
| 3 | `qwen4-35b-a3b` | **Qwen4-35B-A3B** | Strata + LocalMaxxer + Colibri | 35B (3B active) | 6 GiB | 16 GiB | `12.5–19.5 GiB` (ISTA-DASLab GSQ-RCO `IQ2_S`/`Q2_K_XL`/`IQ3_XXS`/`Q3_K_XXS`/`IQ3_S`/`Q3_K`/`Q3_K_XL`/`Q4_K_S`, plus the shared n-gram table) |
| 4 | `muse-glimmer-1.5-30b` | **Meta Muse-Glimmer 1.5 30B** | Strata | 28B dense | 6 GiB | 16 GiB | `10.2–27.6 GiB` (GSQ-RCO `IQ2/IQ3`, `UD-Q4_K_XL`, `INT4-Q4_K`, `Q8_0`) + DFlash-2 & Vision |
| 5 | `qwen3.6-35b-a3b` | **Qwen3.6-35B-A3B** | Strata + Colibri | 35B (3B active) | 8 GiB | 16 GiB | `21.5–37.5 GiB` (`UD-Q4_K_XL`, `UD-Q6_K_XL`, `Q8_0`) |
| 6 | `ornith-1.5-35b-a3b` | **Ornith-1.5-35B-A3B** | Strata | 35B (3B active) | 8 GiB | 16 GiB | `21.0–37.0 GiB` (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`) |
| 7 | `qwen3.8-flash-next` | **Qwen3.8-Flash-Next (+ Coder)** | Strata + Colibri | Flash-Next MoE (4B) | 8 GiB | 16 GiB | `54.4–103.7 GiB` (GSQ-RCO `Coder-IQ1_M`/`Q2_0`/`IQ2_XS`/`IQ3_*`, `UD-Q2_K_XL`/`UD-Q4_K_XL`) |
| 8 | `nemochonk-nano-95b` | **Mistral 5 NemoChonk Nano 95B-A7B** | Strata | 95B (7B active) | 8 GiB | 16 GiB | `24.9–54.0 GiB` (`UD-IQ2_XXS`/`UD-Q2_K_XL`/`UD-IQ3_XXS`/`UD-Q4_K_XL`/`UD-Q8_K_XL`) + MTP & Vision |
| 9 | `hy4-flash` | **Tencent Hy4-Flash** | Strata | Large MoE (8B) | 12 GiB | 32 GiB | `41.4–156.8 GiB` (GSQ-RCO `IQ2_XXS`/`IQ2_S`/`Q2_K_XL`/`Q3_K_S`, `Q4_K_M`) |
| 10 | `ling-3.2-air` | **Ling 3.2 Air** | Strata | Air MoE (9B) | 12 GiB | 32 GiB | `35.8–90.9 GiB` (bartowski `IQ2_XXS`/`IQ3_XXS`/`Q4_K_M`/`Q5_K_M`) long-horizon coding & reasoning |
| 11 | `deepseek-v4.1-flash` | **DeepSeek-V4.1-Flash-1214** | Strata + LocalMaxxer + Colibri | 700B+ MoE (14B) | 8 GiB | 32 GiB | `96.7–233.2 GiB` (GSQ-RCO `IQ1_S`/`IQ1_M`/`IQ2_XXS`, Unsloth `UD-IQ1_S`/`M` w/ Engram; NVMe streaming) |
| 12 | `qwen3-coder-30b-a3b` | **Qwen3-Coder-30B-A3B-Instruct** | Colibri | 30B (3B active) | 8 GiB | 24 GiB | `16.5–30.3 GiB` (`UD-Q4_K_XL`, `Q4_K_M`, `Q8_0`) — 256K coding MoE |
| 13 | `qwen3-coder-next` | **Qwen3-Coder-Next** | Colibri | 80B (3B active) | 8 GiB | 24 GiB | `26.5–46.2 GiB` (`UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `UD-Q4_K_XL`) |
| 14 | `glm-5.3-flash` | **GLM-5.3-Flash** | Colibri | 320B (18B active) | 8 GiB | 32 GiB | `86.7–186.0 GiB` (`UD-IQ1_S`/`IQ2_XXS`/`Q2_K_XL`/`Q4_K_XL`) + Vision `mmproj` |
| 14a | `nemotron-cascade-3-30b-a3b` | **Nemotron-Labs-Cascade-3-30B-A3B** | Community (bartowski, OpenMDW-1.1) | 30B hybrid Mamba-2/attention/MoE (3B active) | 8 GiB | 16 GiB | `17.0–31.3 GiB` (`Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q8_0`) — resident GPU graph with GPU-only SSM state |
| 14b | `nemotron-dory2-4b` | **Nemotron-Labs-Dory2.0-4B** | Community (NVIDIA official GGUFs, OpenMDW-1.1) | 4B dense looped (Gated DeltaProduct + attention + relu² MLP, 4 recurrent loops) | 6 GiB | 8 GiB | `4.32–7.68 GiB` (`NVFP4`, `BF16`) — resident GPU graph, all loops in one submit; `loops` 1–4 per request / `TLLM_LOOPS` |
| 15 | `mimo-v2.6-flash` | **MiMo-V2.6-Flash** | Colibri | 309B (15B active) | 12 GiB | 32 GiB | `117.3–172.3 GiB` (`Q2_K`, `Q4_K_M`, RL & MOPD) omnimodal MoE |
| 16 | `glm-5.2` | **GLM-5.2** | Colibri | 744B (40B active) | 12 GiB | 48 GiB | `202.1–222.6 GiB` (`UD-IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_M`) — 1M context |
| 17 | `glm-5.3` | **GLM-5.3** | Colibri | 744B (40B active) | 12 GiB | 48 GiB | `202.1–222.6 GiB` (`UD-IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_M`) — agentic MoE |
| 18 | `mistral-large-4-1t` | **Mistral Large 4 1T-A52B** | Colibri | 1T (52B active) | 16 GiB | 64 GiB | `217.0–352.0 GiB` (`UD-IQ1_S`/`IQ1_M`/`IQ2_XXS`/`Q2_K_XL`) |
| 19 | `mimo-v2.6-pro` | **MiMo-V2.6-Pro** | Colibri | 1.02T (42B active) | 16 GiB | 96 GiB | `390.2 GiB` (`Q2_K`, RL & MOPD) frontier MoE |
| 20 | `kimi-k3` | **Kimi-K3** | Colibri | 2.8T (104B active) | 24 GiB | 128 GiB | `553.2–802.1 GiB` (`UD-IQ1_S`/`IQ1_M`/`IQ2_XXS`/`Q2_K_XL`) multimodal MoE |
| 21 | `kimi-k3.1-pro` | **Kimi-K3.1-Pro** | Colibri | 2.8T (104B active) | 24 GiB | 128 GiB | `552.0–661.1 GiB` (`KLX-IQ1_S`/`IQ1_M`/`IQ2_XXS`) multimodal MoE |

### Native Local API for TueriDev (`127.0.0.1:8080`)

In Desktop Mode, TueriLLM binds to `127.0.0.1:8080` with zero-key local access and serves its native OpenAI-compatible `/v1/*` endpoints (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/tuerillm/status`, and `/healthz`) for direct **TueriDev** integration.

---

## Cross-Platform Downloads & Install

Every push to `main` automatically builds, verifies, and publishes versioned **Apache-2.0** artifacts on [**GitHub Releases**](https://github.com/MicroHealthLLC/tuerillm/releases) with a unified `SHA256SUMS.txt`.

| Platform | GPU / Compute Support | Release Artifacts |
|---|---|---|
| **Linux `x86_64`** | NVIDIA CUDA + AMD/Intel Vulkan + CPU | `tuerillm-linux-x86_64` · `tuerillm-<ver>-linux-x86_64.tar.gz` · `tuerillm_<ver>_amd64.deb` · `tuerillm-<ver>-1.x86_64.rpm` · `TueriLLM-<ver>-x86_64.AppImage` |
| **Linux `aarch64`** (ARM64, Grace, Jetson) | NVIDIA CUDA + AMD/Intel Vulkan + CPU | `tuerillm-linux-aarch64` · `tuerillm-<ver>-linux-aarch64.tar.gz` · `tuerillm_<ver>_arm64.deb` · `tuerillm-<ver>-1.aarch64.rpm` · `TueriLLM-<ver>-aarch64.AppImage` |
| **macOS universal** (Apple Silicon M1–M5 `arm64` + Intel `x86_64`, macOS 11+) | Native Metal (`tllm-wgpu`) + Unified Memory + CPU | `TueriLLM-<ver>-macos-universal.dmg` · `TueriLLM-<ver>-macos-universal.pkg` · `tuerillm-macos-universal` · `tuerillm-<ver>-macos-universal.tar.gz` |
| **Windows `x86_64`** | NVIDIA CUDA + AMD/Intel DX12 & Vulkan + CPU | `tuerillm-windows-x86_64.exe` · `tuerillm-<ver>-windows-x86_64.zip` |
| **Checksums** | All platforms | `SHA256SUMS.txt` |

### Quick Install

**One line (recommended).** This installs the `tuerillm` command and its short name `tllm` in your user bin folder and adds that folder to PATH. Then `tuerillm update` keeps it current.

```bash
# Linux and macOS
curl -fsSL https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.sh | sh
```
```powershell
# Windows (PowerShell)
irm https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.ps1 | iex
```

The installer downloads the standalone binary for your OS and CPU, checks it against `SHA256SUMS.txt`, and runs `tuerillm install`:

- **Linux and macOS:** copies it to `~/.local/bin` (`/usr/local/bin` as root), links `tllm`, and adds a marked block to `~/.bashrc`, `~/.zshrc`, `~/.profile` and fish.
- **Windows:** copies it to `%LOCALAPPDATA%\Programs\TueriLLM\bin`, writes `tllm.cmd` next to it, and adds that folder to your user Path.

Downloaded the app, AppImage, zip or tarball instead? TueriLLM registers itself the same way the first time you open its TUI. You can also run `tuerillm install` yourself. `tuerillm uninstall` removes it again (see [Uninstall](#uninstall)). The `.deb`, `.rpm` and macOS `.pkg` install `tuerillm` and `tllm` system-wide.

**Linux (Debian / Ubuntu `.deb` or RHEL / Fedora `.rpm`):**
```bash
# Verify downloaded artifact against SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt

# Debian / Ubuntu
sudo apt install ./tuerillm_*_amd64.deb        # or arm64.deb

# Fedora / RHEL / Rocky
sudo dnf install ./tuerillm-*.x86_64.rpm       # or aarch64.rpm

# Portable AppImage (no root required)
chmod +x TueriLLM-*-x86_64.AppImage && ./TueriLLM-*-x86_64.AppImage
```

**macOS (universal: Apple Silicon M1–M5 and Intel, macOS 11 or later):**

1. Download `TueriLLM-<ver>-macos-universal.dmg`, open it, and **drag `TueriLLM.app` into Applications**.
   The app is completely self-contained (it bundles the signed universal `arm64` + `x86_64` `tuerillm`
   binary with native Metal support) and opens Terminal running the TUI Control Center.
2. Open **TueriLLM** from Applications or Launchpad.

The first time it opens, the app registers `tuerillm` and `tllm` in `~/.local/bin` (see above). From then on, the app runs that copy, so `tuerillm update` keeps both current.

Optional CLI installer (adds `/usr/local/bin/tuerillm`, `/usr/local/bin/tllm` and zsh/bash/fish completions; also good for scripts/MDM):
```bash
sudo installer -pkg TueriLLM-*-macos-universal.pkg -target /
tuerillm desktop status
```

Or without an installer, from the tarball:
```bash
tar -xzf tuerillm-*-macos-universal.tar.gz
sudo install -m 0755 tuerillm-*-macos-universal/tuerillm /usr/local/bin/tuerillm
```

Uninstall with `tuerillm uninstall`, or double-click `Uninstall TueriLLM.command` (in the disk image
and in `/usr/local/tuerillm`); see [Uninstall](#uninstall). Dragging `TueriLLM.app` to the Trash alone
cannot run code and leaves everything else behind.

> **Unsigned builds:** release artifacts are notarized with an Apple Developer ID only when the
> signing secrets are configured for the release workflow; until then they are ad-hoc signed and
> Gatekeeper reports the package or app as coming from an unidentified developer. To install anyway,
> Control-click (right-click) **Install TueriLLM.pkg** or **TueriLLM.app** and choose **Open**
> (on macOS 15+, use **System Settings > Privacy & Security > Open Anyway** after the first attempt),
> or clear the download quarantine flag first:
> ```bash
> xattr -d com.apple.quarantine ~/Downloads/TueriLLM-*-macos-universal.dmg   # or the .pkg / bare binary
> ```

**Windows (PowerShell):**
```powershell
irm https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.ps1 | iex
tllm            # or: tuerillm (in a new terminal)
```
Or unzip `tuerillm-*-windows-x86_64.zip` and run `tuerillm.exe` once: it registers itself (`tuerillm install`).

**Build from source (all OSes — no Python, no CUDA toolkit required):**
```bash
cargo build --release -p tuerillm
./target/release/tuerillm                      # interactive TUI Control Center
```

---

## Quick Start

```bash
# 1. Interactive TUI Control Center (switch Server <-> Desktop Mode, browse models, AutoTune, TLS, serve)
tuerillm

# 2. Server Mode — pull & serve any Hugging Face model with 1-step AutoTune + self-signed HTTPS
tuerillm tune unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --apply
tuerillm serve unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --autotune --tls-self-signed

# 3. Desktop Mode — detect hardware, check Strata/LocalMaxxer model fit, and serve native /v1/* API locally
tuerillm desktop hardware
tuerillm desktop models
tuerillm serve --mode desktop qwen4-35b-a3b
```

`plan` reads only remote GGUF headers (a few MB), so you can size cluster GPUs before downloading:

```bash
tuerillm plan unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --simulate 2xL40S
```

## Uninstall

`tuerillm uninstall` (or `tllm uninstall`, or Help > Uninstall TueriLLM in the TUI) removes TueriLLM
completely, whichever way it was installed. It stops any running TueriLLM server of yours, lists every
item with its size, and asks once before deleting anything.

| Option | Effect |
|---|---|
| `--yes` | Do not ask. Without it, a non-interactive run only prints the list and exits with an error. |
| `--keep-models` | Keep downloaded models; remove everything else. |
| `--dry-run` | Only list what would be removed. |

What it removes: the `tuerillm` and `tllm` commands (every copy on PATH), the PATH block in your shell
rc files, shell completions, desktop entries, icons and app bundles, settings (`~/.config/tuerillm`,
including generated TLS certificates), the data folder `~/.tuerillm` (logs, desktop session and JWT
secret, update-check cache) and downloaded models (including a custom `hub.cache_dir`; there only
TueriLLM's own model folders), and on Windows the install folder, the user Path entry, shortcuts and
the Apps & features entry. TueriLLM does not use `~/.cache/huggingface`, so that is never touched. Only
paths named for TueriLLM are ever deleted; anything else is refused.

Per install kind:

- **`tuerillm install`, zip, tarball, AppImage:** user files are removed directly. The AppImage file and
  its menu entry and icon are removed too.
- **macOS `.pkg` / `.app`:** `/usr/local/tuerillm`, the `/usr/local/bin` links, `/Applications/TueriLLM.app`
  (and `~/Applications`) and the installer receipt are removed through `sudo` (it shows the command and
  asks for your password itself). Without the CLI, run `Uninstall TueriLLM.command` or
  `sudo /usr/local/tuerillm/uninstall.sh [--yes] [--keep-models] [--dry-run]`. Dragging the app to the
  Trash does not run any code, so it leaves the commands, settings and models behind.
- **Linux `.deb` / `.rpm`:** the package is removed with `apt-get purge` (`remove` with `--keep-models`)
  or `dnf remove`, again through `sudo`. Package scripts never delete files in home folders (Debian policy), so run
  `tuerillm uninstall --yes` as each user before, or instead of, `apt remove`; `apt remove` prints a
  reminder. `apt purge` also removes `/var/lib/tuerillm` and the `tuerillm` service account.
- **Windows:** removes the install folder (the running `tuerillm.exe` is deleted just after it exits),
  the user Path entry, Start menu and desktop shortcuts and `%APPDATA%` / `%LOCALAPPDATA%` data. The
  release ships a zip and a standalone exe (no installer); the zip contains `Uninstall TueriLLM.cmd`, and
  `tuerillm install` adds an Apps & features entry that runs `tuerillm uninstall`.

When it finishes, open a new terminal, or run `hash -r`, if your current shell still remembers `tuerillm`.

---

## CLI Reference

```
tuerillm                               full-screen TUI: menu bar, chat & command output (or `tuerillm ui`)
tuerillm classic                       the classic step-by-step menu Control Center
tuerillm update [--check] [--json] [-y]  update to the latest GitHub release (sha256-verified, in place)
tuerillm install                       add `tuerillm` and the short name `tllm` to your PATH
tuerillm uninstall [--yes] [--keep-models] [--dry-run]   remove TueriLLM completely
tuerillm desktop [hardware|models]     Desktop Mode TUI, hardware/RAM/VRAM/storage probe, and curated catalog
tuerillm serve [MODEL] [--mode server|desktop] [--autotune] [--tp N] [--dp N] [--gpu-memory-utilization F]
                       [--max-model-len N] [--kv-cache-dtype fp8] [--loops 1-4] [--isq q4_k] [--mcp-api-key KEY] [--tls-self-signed]
tuerillm tune [MODEL] [--apply]        1-step GPU + model Detect & AutoTune (max context & max users)
tuerillm catalog [-m chat|omni|stt|tts|music|video|bert] [--pull N]
tuerillm mcp-serve                     stdio MCP server so AI agents can configure & manage TueriLLM
tuerillm setup                         interactive setup wizard (quick start or full menu)
tuerillm search <query> [--all] [--modality stt|tts|music|video|bert]
tuerillm pull owner/repo[:QUANT]       resumable, sha256-verified, GGUF + Safetensors + ONNX + companion bundles
tuerillm list | rm | show <model> | inspect <model>
tuerillm plan <model> [--simulate 4xL4] [--context N] [--parallel tp|dp|ep|pp]
tuerillm bench [--concurrency 1,4,16]  concurrent SSE TTFT / ITL / tok/s benchmark
tuerillm ps | top                      live replica, KV usage, prefix hit & tok/s monitor
tuerillm gpus | doctor                 GPU/iGPU capability check, PTX JIT verification & diagnostics
tuerillm run [MODEL] [PROMPT]          chat with a running server (streams, --mcp, --show-reasoning)
tuerillm config path|show|list|keys|get|set|unset|validate|edit|init|key
tuerillm completions bash|zsh|fish|powershell
```

---

## Configuration

Settings are layered: defaults → config file → `TLLM_*` environment variables → CLI flags. Every key has one dotted name everywhere:

| File (`config.toml`) | CLI | Environment |
|---|---|---|
| `[server] mode = "desktop"` | `tuerillm config set server.mode desktop` | `TLLM_SERVER_MODE=desktop` |
| `[server] port = 8080` | `tuerillm config set server.port 8080` | `TLLM_SERVER_PORT=8080` |
| `[server] mcp_api_key = "sha256:..."` | `tuerillm config set server.mcp_api_key ...` | `TLLM_MCP_API_KEY=...` |
| `[engine] kv_cache_dtype = "fp8"` | `tuerillm config set engine.kv_cache_dtype fp8` | `TLLM_ENGINE_KV_CACHE_DTYPE=fp8` |

Run `tuerillm config keys` for the full list with descriptions, or `tuerillm config init` for a commented starter file. API keys are optional — configure inline (`server.api_keys`), via file (`server.api_keys_file`, reloaded on `SIGHUP`), hashed (`tuerillm config key generate --hash`), or via `TLLM_API_KEYS=team-a:sk-1,team-b:sk-2`.

---

## API Surface

- **OpenAI & Multimodal (`/v1/*`):**
  - Chat, Reasoning & Omni: `POST /v1/chat/completions` (streaming, native tool calls, MCP, `run_code`, `image_url`, `input_audio`, `modalities: ["text", "audio"]`, JSON-Schema grammar), `POST /v1/completions`, `POST /v1/responses`
  - Looped models (NVIDIA Dory2): the recurrent loop count K (1-4) is chosen per request, in priority order: (1) `loops` (integer) in the request body; (2) vLLM's `extra_body` form `"vllm_xargs": {"num_loops": K}` (chat, completions, responses); (3) a model-name routing alias `<model>:kK` (also `<model>@kK`, `<model>@loops=K`) that targets the same loaded model with K preset, listed in `GET /v1/models` as `<model>:k1` ... `<model>:k4` (`tuerillm.alias_of`, `tuerillm.loops`). When none is given the server default (`tuerillm serve --loops N` or `TLLM_LOOPS`) applies, otherwise the model default (4). Out-of-range values return a 400 `invalid_request_error`; non-looped models ignore `loops` and have no aliases. The effective K is reported in `usage.loops` and the `x-tuerillm-loops` response header. Requests with different K batch together; each keeps its own K through prefill, decode, and speculative verify, and the prefix cache is kept separate per K. With `loop_draft` self-speculation the draft runs at 1 loop and verifies at the request's K, so K=1 requests skip drafting.
    ```
    curl :8080/v1/chat/completions -d '{"model":"nemotron-dory2-4b:k2","messages":[...]}'
    curl :8080/v1/chat/completions -d '{"model":"nemotron-dory2-4b","vllm_xargs":{"num_loops":2},"messages":[...]}'
    curl :8080/v1/chat/completions -d '{"model":"nemotron-dory2-4b","loops":2,"messages":[...]}'
    ```
  - BERT Encoders: `POST /v1/embeddings` (Matryoshka `dimensions`), `POST /v1/rerank`, `POST /v1/classify`
  - Speech & Audio: `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`, `POST /v1/audio/speech`, `POST /v1/music/generations`, `POST /v1/audio/generations`
  - Video Generation: `POST /v1/videos/generations`
- **AI Administration (MCP):** `POST /mcp` (Streamable HTTP JSON-RPC 2.0; protect with a dedicated `server.mcp_api_key` / `--mcp-api-key` / `TLLM_MCP_API_KEY` — raw or `sha256:` — or an `admin` key policy, configurable directly in the TUI under `AI / MCP Setup & API Keys`). Outbound HTTP `[[mcp]]` servers also support a first-class `api_key` (literal or `env:VAR_NAME`, auto-sent as `Authorization: Bearer ...`) via `tuerillm config mcp add-http --api-key` / `set-key` or the TUI.
- **Operations:** `GET /v1/models`, `POST /v1/tokenize`, `POST /v1/detokenize`, `/healthz`, `/readyz`, `/metrics` (Prometheus), `/v1/tuerillm/status`.

**Native Tool Calls, MCP & Programmatic Tool Calls (`run_code`):** Add `{"type":"mcp","server_label":"fs"}` (or `"*"`) to `tools`. TueriLLM exposes the MCP server's tools (stdio or Streamable HTTP), executes multi-round tool loops server-side, and offers a sandboxed pure-Rust JS `run_code` engine (Boa, no filesystem/network access, strict CPU/memory/call budgets) so models can filter tool outputs in code before returning compact results to context.

```bash
curl localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{
  "model": "glimmer",
  "messages": [{"role": "user", "content": "Which files under /data changed today?"}],
  "tools": [{"type": "mcp", "server_label": "fs"}]
}'
```

---

## Deployment

- **Kubernetes:** `helm install llm deploy/helm/tuerillm` (GPU requests, model pre-pull init container, PVC, Secret API keys, health probes, graceful drain, streaming Ingress, ServiceMonitor).
- **Docker:** `deploy/docker/Dockerfile` (distroless non-root image requiring only the NVIDIA Container Toolkit) + `docker-compose.yml`.
- **Linux Systemd / Packages:** `.deb` / `.rpm` packages install `/usr/lib/systemd/system/tuerillm.service` and `/etc/tuerillm/config.toml` with live key reload on `SIGHUP`.

See [docs/DEPLOY.md](docs/DEPLOY.md) and [docs/MODELS.md](docs/MODELS.md).

---

## Workspace

| Crate | Purpose |
|---|---|
| `tllm-gguf` | Zero-copy mmap GGUF reader; split files; remote header-only views |
| `tllm-core` | Config, `RunMode` (Server/Desktop), Strata/LocalMaxxer/Colibri catalog & hardware fit planner, GPU matrix, planner, paged KV + prefix cache, scheduler, sampler, tokenizers, chat templates, tool-call parsers, grammar engine, engine loop |
| `tllm-hub` | Resumable SHA-256 Hugging Face resolver & puller (GGUF, Safetensors, ONNX, companion sidecars) |
| `tllm-kernels` | Pure-Rust `no_std` CUDA PTX GPU kernels (`sm_75`–`sm_120`) + CPU golden test harness |
| `tllm-cuda` | Runtime-loaded NVIDIA `libcuda` driver layer, multi-bit GGUF & frontier backends, multi-GPU TP/EP/DP |
| `tllm-wgpu` | Pure-Rust cross-platform Metal / Vulkan / DX12 GPU & iGPU backend + tiered CPU GGUF fallback |
| `tllm-tools` | MCP client/hub (stdio & Streamable HTTP) + Boa JS programmatic tool calling sandbox |
| `tllm-server` | OpenAI/vLLM `/v1/*`, MCP `/mcp`, TLS (`rustls`), RBAC/quotas & Prometheus HTTP server |
| `tuerillm` | CLI, interactive TUI Control Center, Desktop Mode, AutoTune & setup wizard |

"Pure Rust" means all TueriLLM code — including the CUDA PTX kernels and WGSL compute shaders — is Rust. The only non-Rust pieces are host GPU drivers loaded dynamically at runtime (`libcuda`, Metal, Vulkan/DX12) and `ring`'s crypto primitives used by `rustls`.

---

## License and Credits

Licensed under **Apache-2.0**. See [LICENSE](LICENSE).

Ideas and techniques are inspired by [Strata](https://github.com/Niko1221/Strata), [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer), [Colibri](https://github.com/JustVugg/colibri), vLLM, mistral.rs, candle, Unsloth, Marlin, and llama.cpp/ggml; see [THIRD_PARTY.md](THIRD_PARTY.md). Model weights retain their respective licenses.
