# TueriLLM

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Releases](https://img.shields.io/github/v/release/MicroHealthLLC/tuerillm)](https://github.com/MicroHealthLLC/tuerillm/releases)
[![Pure Rust](https://img.shields.io/badge/Pure_Rust-Zero_Python_%7C_Zero_CUDA_Toolkit-orange.svg)](#architecture)

One standalone **Apache-2.0** Rust binary for fast LLM and multimodal inference — **zero Python, zero CUDA toolkit, zero cuBLAS/NCCL**. Runs the same engine from multi-GPU datacenter servers (**Server Mode**) to laptops and workstations on **NVIDIA, Apple Silicon (Metal), AMD Radeon, Intel Arc/iGPU, and CPU** (**Desktop Mode**).

---

## Why TueriLLM

- **Single binary, zero dependencies:** Dynamically loads only the host GPU driver (`libcuda`, Metal, Vulkan/DX12).
- **Zero-config speed:** Auto-detects your GPU, RAM, and quant format and picks the fastest resident or tiered (**VRAM → pinned RAM → NVMe `io_uring`/CPU AVX2**) path automatically.
- **Built for sub-BF16 speed:** Native kernels across `FP8`, `NVFP4`, `MXFP4`, `Q8_0/K`, `Q6_K`, `Q5_K/0/1`, `Q4_K/0/1`, `Q3_K`, `Q2_K`, `IQ1–IQ4`, `TQ1/TQ2`, plus `BF16`/`F16`/`F32` when needed.
- **Server & Desktop in one CLI/TUI:** OpenAI-compatible `/v1/*`, continuous batching, prefix caching, Paged KV (`FP16`/`BF16`/`FP8`), CUDA graphs, Apple Silicon native Metal `ConcurrentEncoder` + `simdgroup_float8x8` MMA, and speculative decoding (`DFlash2`, `MTP`, `ngram`).
- **Enterprise-ready when you want it:** Optional `sha256:` API keys, RBAC/ACL quotas, live `SIGHUP` reload, native `rustls` HTTPS/TLS, Prometheus `/metrics`, and MCP administration (`/mcp`).

---

## What It Supports

- **Hardware:** NVIDIA (`sm_75`–`sm_120`: Turing, Ampere, Ada, Hopper, Blackwell), Apple Silicon (M1–M5 Metal unified memory), AMD Radeon & Strix Halo (Vulkan/DX12), Intel Arc/iGPU (Vulkan/DX12), and any x86_64/ARM64 CPU.
- **Formats:** GGUF (`20+` quant types), Hugging Face Safetensors, ONNX, and GGML bundles.
- **Modalities:** Chat/Reasoning LLMs, Omni (text + vision + audio), STT (`Whisper`, `Parakeet`, `Moonshine`), TTS (`Kokoro`, `Orpheus`, `Parler-TTS`, `Bark`), Music (`ACE-Step`, `MusicGen`, `Stable Audio`), Video (`Wan 2.1`, `LTX-Video`, `CogVideoX`, `HunyuanVideo`), and BERT encoders (`/v1/embeddings`, `/v1/rerank`, `/v1/classify`).
- **Priority LLM roster:** `Dory2 4B`, `Gemma 4`, `Nemotron Cascade-3`, `Qwen4-35B`, `Ripple-65B`, `Inkling2 Small`, `Inkling2 Mini`, `NemoChonk 95B`, `NemoChonk 422B`, `Muse Glimmer 1.5`, `GLM-5.3-Flash`, `Ling-3.3-Flash`, `DeepSeek-V4.1-Flash`, `Hy4.1-Flash`, `MiniMax-M3.1-Flash`, `Agnes-3.1-Flash`, and `Agnes-3.1-Pro`.

---

## Benchmarks (Live Measured tok/s)

All numbers below are live, uncached measurements with coherent output verification. `% Peak` is measured `1-user` decode throughput relative to theoretical GPU DRAM/UMA memory bandwidth for active bytes per token *(values >100% occur with lossless speculative decoding)*.

### Apple Silicon Mac Studio M2 Ultra (`192 GB` UMA, `763 GB/s` measured STREAM, Metal)

| Model & Quant | 1 User (`%` Peak) | 5 Users | 32 Users | Notes |
|---|---:|---:|---:|---|
| **Gemma 4 E4B `Q4_K_M`** | **111.7** *(~125 GPU)* (`50.9%` / `73.7%`*) | **250.6** | **569.5** *(579 peak)* | Native Metal `ConcurrentEncoder` + `simdgroup_half8x8` MMA + cross-TG Split-K |
| **Gemma 4 E4B `Q8_0`** | **86.8** *(~95 GPU)* (`69.2%` / `95.0%`*) | **257.6** | **580.2** *(584 peak)* | Native Metal `ConcurrentEncoder` + `v4_r4_s2` + `simdgroup_half8x8` MMA + Split-K |
| **Nemotron Cascade-3 `Q4_K_S`** | **143.5** *(144.5 peak)* | **212.0** | **321.7** | Native Metal `gpu_nemh_metal.rs` + `Q5_0`/`Q5_1` `r4_sg` + parallel Top-K + `f16` SSM (**`2.95×` B=1, `10.5×` B=32** vs `wgpu`!) |

*\*First `%` uses exact active bytes/tok excluding the 1-row `per_layer_token_embd` lookup (`Q4_K_M`: `3.024 GB`, `Q8_0`: `5.182 GB` at `763 GB/s` STREAM); second `%` uses full GPU weight bytes at `800 GB/s`. Additional priority models (`Qwen4-35B`, `Agnes-3.1-Flash`, `Ripple-65B`) are next to land on Metal using the new 14-format `metal_matvec.rs` library.*

### NVIDIA RTX A5000 (`24 GB`, `768 GB/s`/GPU, CUDA PTX)

| Model & Quant | Config | 1 User (`%` Peak) | 5 Users | 32 Users |
|---|---|---:|---:|---:|
| **Gemma 4 E4B `Q8_0`** | `TP1` (Wave 12A SMEM norm + fused GeGLU/PLE) | **101.5** (`98.6%`*) | **359.1** | **1,767.0** |
| **Gemma 4 E4B `Q4_K_M`** | `TP1` (Wave 12A fused Q+K + PLE + Split-KV) | **136.9** (`53.9%` / `81.7%`*) | **552.3** | **1,903.6** |
| **Ripple-65B `Q4_K_M`** | `TP4 + DFlash2` | **90.6** (`113.5%`†) | **150.3** | **402.3** |
| **Ripple-65B `Q4_K_M`** | `TP2` / `DP2×TP2` | **26.6–27.0** (`67.7%`) | **108.4** / **111.1** | **356.7** / **521.3** |
| **Dory2 4B `NVFP4`** (`K=4`) | `TP1` | **82.0** (`64.0%`) | **176.7** | **676.9** |
| **Nemotron Cascade-3 `Q4_K_S`** | `EP2` (Wave 12C native `Q5_1` + fused `sqrelu_q8` + `m1x4_q8_0`) | **212.6–225.7** (`60.0%`) | **560.7** | **1,772.5** |
| **Nemotron Cascade-3 `Q4_K_S`** | `EP2 + DFlash2` (Wave 12C) | **252.4** (`67.1%`†) | — | **1,751.8** |
| **Qwen4-35B-A3B `Q3_K`** | `TP1 + DFlash2` (draft+verify graph + `m=1..8` fused HC) | **153.2–193.9** code / **129.3–152.6** synth (`73.4%`†) | **240.7** | **483.5** |
| **Qwen4-35B-A3B `Q3_K`** | `DP2` (no spec) | **107.6** (`40.8%`) | **279.8** | **811.8** |
| **NemoChonk 95B `IQ2_XXS`** | `EP2 + MTP` | **175.9** (`73.5%`†) | **458.5** | **975.6** |
| **NemoChonk 95B `IQ2_XXS`** | `EP4 + MTP` | **207.6** | **472.1** | **1,144.3** |
| **Agnes-3.1-Flash `IQ2_XXS`** | `DP2` / `DP4` | **93.3** | **264.9** | **1,042.0** |
| **Ling-3.2-air `IQ2_XXS`** | `EP4` | **89.4** (`33.4%`) | **229.3** | **626.8** |
| **Inkling2 Mini `Q4_K_M`** | `TP1` (A6000 `768 GB/s`, Wave 12E `Q8_0` shadow + `split_norm`) | **93.7** *(+17.6%)* | **223.7** | **708.0** |
| **Hy4.1-Flash `IQ2_XXS`** | `EP4` (CUDA graph) | **40.0** (`34.9%`) | **99.4** | **244.5** |
| **Ling-3.3-Flash `IQ1_M`** | Tiered `4×` (Wave 12B zero-config auto-hybrid) | **13.5–17.6** | **33.6** *(+53%)* | **105.2** *(**2.51×**)* |
| **MiniMax-M3.1-Flash `UD-IQ1_M`** | Tiered `4×` (Wave 12B `IQ3_XXS`/`IQ4_XS` AVX2+H2D) | **10.6** *(+43%)* | **19.3** *(**2.05×**)* | **37.5** *(**2.95×**)* |
| **DeepSeek-V4.1-Flash `IQ1_S`** | Tiered `4×` (Wave 12B zero-config auto-hybrid) | **11.4–16.3** *(+36%)* | **27.0** | **47.5** |
| **GLM-5.3-Flash `Q2_K_S`** | Tiered `4×` (Wave 12B OOM-fixed, auto-hybrid) | **11.1–17.5** | **30.4–33.2** | **32.8–43.0** |

#### Apples-to-Apples vs `llama-bench` CUDA (Identical A5000 GPUs & GGUFs — **5/5 Faster!**)

| Model & Quant | GPUs | `llama-bench` CUDA | TueriLLM (`B=1`) | Speedup |
|---|---|---:|---:|---:|
| **Ripple-65B `Q4_K_M`** | `2× A5000` | `16.82 tok/s` | **26.6–27.0** *(90.6 on 4×+DF2)* | **1.61× faster** |
| **Qwen4-35B `Q3_K`** | `1× A5000` | `89.34 tok/s` | **152.6** synth / **153.2–193.9** code | **1.71×–2.17× faster** |
| **Cascade-3 `Q4_K_S`** | `2× A5000` | `187.81 tok/s` | **225.7** *(252.4 w/ DF2)* | **1.20×–1.34× faster** |
| **Gemma 4 E4B `Q8_0`** | `1× A5000` | `100.95 tok/s` | **101.5** *(142.7 JSON ngram)* | **1.01×–1.41× faster** |
| **Gemma 4 E4B `Q4_K_M`** | `1× A5000` | `135.97 tok/s` | **136.9** | **1.01× faster** |

*†With lossless speculative decoding (`DFlash2` / `MTP`). `Gemma 4 E4B Q8_0` with `--speculative ngram` hits **142.7 tok/s** (`138.7%` BW) on repetitive JSON and **99.8 tok/s** on code. \*For `Gemma 4 E4B Q4_K_M`: `53.9%` against `3.024 GB` active bytes/tok (`253.9 tok/s` ceiling), `81.7%` against the full `4.57 GB` GPU weight ceiling (`167.5 tok/s`).*

### Additional Cluster GPUs (RTX 4090 / 4090D / A6000)

| Model & Quant | GPU / Config | 1 User | 5 Users | 32 Users |
|---|---|---:|---:|---:|
| **Gemma 4 E4B `Q4_K_M`** | `1× RTX 4090` (`DP1`, Wave 12A) | **188.7** | **823.0** | **3,720.9** |
| **Gemma 4 E4B `Q8_0`** | `1× RTX 4090` (`DP1`, Wave 12A) | **136.1** *(vs 112.6 vLLM)* | **596.8** | **2,836.7** |
| **Muse Glimmer 1.5 `Ora 3.1bpw`** | `1× RTX 4090D` (`DP1` plain / `+ DFlash2`) | **55.2** / **188.8**† | **261.7** | **1,168.4** |
| **Qwen4-35B-A3B `Ora 3.5bpw`** | `1× RTX 4090D` (`DP1`, plain) | **182.4** | **401.5** | **750.8** |
| **Inkling-2-Mini `Ora 2.6bpw`** | `1× RTX 4090D` (`DP1`, Wave 12E) | **151.3** *(+17.4%)* | **427.8** | **1,388.1** |
| **Dory2 4B `Q8_0`** (`K=4`) | `1× RTX 4090` (`DP1`, self-spec) | **100.9** | **296.2** | **878.2** |
| **Dory2 4B `NVFP4`** (`K=4`) | `1× RTX A6000` (`DP1`) | **90.5** | **208.2** | **827.3** |
| **Ripple-65B `Q4_K_M`** | `2× RTX A6000` (`TP2 + DFlash2`) | **121.4**† | **114.4** | **424.1** |
| **Cascade-3 30B `Q8_0`** | `2× RTX A6000` (`TP2`, FP8 KV) | **182.1** *(+12.5%)* | **480.6** | **1,526.7** |
| **NemoChonk 422B `MXFP4`** | `8× RTX 4090D` (`TP8 + MTP`, FP8 KV) | **170.9** *(vs 125.1 vLLM)* | **354.3** | **829.8** |
| **NemoChonk 95B `Q8_0`** | `8× RTX A6000` (`TP8 + MTP`, FP8 KV) | **155.6** *(vs 151.9 vLLM)* | **485.9** | **1,283.2** |
| **DeepSeek-V4.1-Flash `IQ1_S`** | `4× RTX 4090D` (`TP4` 100% resident, `12.3s` load) | **19.7** | **35.5** | **70.0** |

---

## Install & Quick Start

**One-line install (Linux & macOS):**
```bash
curl -fsSL https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.sh | sh
```

**Windows (PowerShell):**
```powershell
irm https://github.com/MicroHealthLLC/tuerillm/releases/latest/download/install.ps1 | iex
```

Also published as `.deb`, `.rpm`, `.AppImage`, macOS universal `.dmg`/`.pkg`, and `.zip`/`.tar.gz` on [**GitHub Releases**](https://github.com/MicroHealthLLC/tuerillm/releases) with `SHA256SUMS.txt`. Build from source with:
```bash
cargo build --release -p tuerillm
```

**Run it:**
```bash
tuerillm                                               # Interactive TUI Control Center
tuerillm desktop hardware                              # Inspect GPU, RAM, UMA & free disk
tuerillm desktop models                                # List curated desktop catalog with fit tiers
tuerillm serve --mode desktop qwen4-35b-a3b            # Local API on 127.0.0.1:8080 (no key needed)
tuerillm serve owner/repo --tp 2 --max-model-len 8192  # Multi-GPU Server Mode on 0.0.0.0:8080
tuerillm serve model.gguf --speculative dflash         # Speculative decoding (auto-discovers sidecar)
tuerillm plan owner/repo --simulate 4xL40S             # Size GPUs from remote GGUF headers only
tuerillm update                                        # Self-update (SHA-256 verified)
tuerillm uninstall [--keep-models] [--dry-run]         # Clean full removal
```

### Modes & APIs

- **Server Mode (`--mode server`, default):** Binds `0.0.0.0:8080`, unrestricted Hugging Face pulls, TP/DP/EP/PP multi-GPU serving, optional API keys/RBAC/quotas/TLS.
- **Desktop Mode (`--mode desktop` / `tuerillm desktop`):** Binds `127.0.0.1:8080`, curated desktop allowlist, zero-key localhost workflow for TueriDev, tiered **VRAM → RAM → SSD** placement.
- **Endpoints:** `/v1/chat/completions` (streaming, tools, MCP, `run_code`, vision/audio, JSON schema), `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/classify`, `/v1/audio/*`, `/v1/videos/generations`, `/mcp`, `/metrics`, `/healthz`.
- **Looped models (`Dory2`):** Control recurrent loop count `K` (`1–4`) per request via `"loops": K`, `"vllm_xargs": {"num_loops": K}`, or model alias `<model>:kK`.

Configuration layers: defaults → `~/.config/tuerillm/config.toml` → `TLLM_*` env vars → CLI flags (`tuerillm config keys` for the full list).

For deployment (Kubernetes Helm, Docker, systemd), see [docs/DEPLOY.md](docs/DEPLOY.md). For full model notes, see [docs/MODELS.md](docs/MODELS.md).

---

## Architecture

| Crate | Purpose |
|---|---|
| `tllm-gguf` | Zero-copy mmap GGUF reader, split files, remote header-only planning |
| `tllm-core` | Config, Server/Desktop modes, hardware fit planner, Paged KV, prefix cache, scheduler, sampler, tokenizers, tool parsers, grammar |
| `tllm-hub` | Resumable SHA-256 Hugging Face downloader (GGUF, Safetensors, ONNX, sidecars) |
| `tllm-kernels` | Pure-Rust `no_std` CUDA PTX kernels (`sm_75`–`sm_120`) + golden CPU tests |
| `tllm-cuda` | Runtime-loaded `libcuda` backends, `UnifiedMoeExecutor` + tiered VRAM/RAM/`io_uring` + AVX2 CPU overlap, TP/EP/DP, `DFlash2`/`MTP` |
| `tllm-wgpu` | Pure-Rust Metal / Vulkan / DX12 backend, native Metal `ConcurrentEncoder` + `simdgroup_float8x8` MMA, 14-format `metal_matvec.rs`, CPU fallback |
| `tllm-tools` | MCP client/hub + Boa JS `run_code` sandbox |
| `tllm-server` | OpenAI/vLLM `/v1/*`, MCP `/mcp`, `rustls` TLS, RBAC/quotas, Prometheus |
| `tuerillm` | CLI, TUI Control Center, Desktop Mode, AutoTune, installer/updater |

---

## Credits & Acknowledgments

TueriLLM stands on the shoulders of excellent open-source inference work. We gratefully credit the projects whose techniques, formats, kernels, and engineering ideas helped us get here:

- [**llama.cpp / ggml**](https://github.com/ggml-org/llama.cpp) (MIT) — GGUF format, K-quant & IQ layouts, `mul_mv` / `mul_mm` Metal kernel designs, `mmvq` / `dp4a` patterns.
- [**Strata**](https://github.com/Niko1221/Strata) (MIT) — tiered VRAM/RAM/SSD MoE offloading, branchless `NVFP4`/`E2M1` PRMT unpacking, `sub32_bytes` integer tricks, `SuffixDrafter` n-gram drafting, and desktop model sizing.
- [**Magnitude**](https://github.com/magnitudedev/magnitude) (Apache-2.0) — Apple Silicon native `MTLDispatchType::Concurrent` encoder patterns, `MTLResidencySet` handling, safe-math MSL compilation, and `byte_floats` matvec unpacking.
- [**LocalMaxxer**](https://github.com/LocalMaxxer/LocalMaxxer) (MIT) — predicted-layer lookahead, decay/hysteresis slot policies, and desktop MoE execution patterns.
- [**tandem.cpp**](https://github.com/ewhacc/tandem.cpp) (MIT) — hybrid CPU/GPU miss splitting (`L / (L + 2.25 * R)`), stochastic admission rounding, `probe_link` calibration, dynamic eviction margins, and Linux `MAP_PRIVATE|MAP_ANONYMOUS` `kcompactd` freeze fix.
- [**Basalt**](https://github.com/jesdga95/basalt) (MIT) — smart miss fetch ordering (`shared tokens → promotion → blob bytes`), double-buffered non-evicting `fetch_scratch` + D2D swap, doorbell peer concepts, and Engram/PLE overlap scheduling.
- [**Colibri**](https://github.com/JustVugg/colibri) — curated desktop frontier MoE catalog and quantization guidance.
- [**vLLM**](https://github.com/vllm-project/vllm) & [**SGLang**](https://github.com/sgl-project/sglang) — PagedAttention, continuous batching, prefix caching, and OpenAI-compatible serving/speculative API conventions.
- [**Marlin**](https://github.com/IST-DASLab/marlin), [**Unsloth**](https://github.com/unslothai/unsloth), [**mistral.rs**](https://github.com/EricLBuehler/mistral.rs), and [**candle**](https://github.com/huggingface/candle) — weight repacking inspiration, dynamic quantizations, and Rust ML ecosystem foundations.

Model weights retain their respective licenses. See [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE](LICENSE) (Apache-2.0).
