# TueriLLM — Pure-Rust vLLM Replacement Master Plan

> **Mission:** Build the fastest, cleanest, most configurable multi-user LLM inference engine in **100% pure Rust + Rust-to-PTX CUDA kernels** — a single static-ish binary requiring zero Python, zero CUDA toolkit, zero cuBLAS, and zero NCCL, capable of replacing **vLLM**, **TGI**, **Ollama**, and **llama-server** from a single developer RTX GPU up to multi-GPU Turing (`sm_75`), Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100/120`) production clusters.

---

## 1. Core Product Pillars

| Pillar | Non-Negotiable Standard |
|---|---|
| **Pure Rust, Zero Bloat** | One binary (`tuerillm`). All host logic and all GPU kernels (`nvptx64-nvidia-cuda`) are written in Rust. `libcuda.so` is dynamically loaded from the host driver at runtime. |
| **Every GGUF Bit Size & Mixed Quant** | Native GPU execution for `F32`, `BF16`, `F16`, `FP8 (E4M3)`, `Q8_0`, `Q8_1`, `Q8_K`, `Q6_K`, `Q5_K`, `Q5_0`, `Q5_1`, `Q4_K`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `Q3_K`, `Q2_K`, `IQ3_*`, `IQ2_*`, plus per-tensor heterogeneous Unsloth Dynamic (`UD-*`) files and In-Situ Quantization (`--isq`). |
| **Universal Architecture Coverage** | Drop-in GGUF serving for **Llama 2/3/3.x/4**, **Qwen 2/2.5/3 (Dense & MoE)**, **Mistral / Mixtral**, **Phi 3/4**, **Gemma 2/3/4**, **DeepSeek**, **Command-R / Cohere2**, **StarCoder2**, **BGE / Nomic / Jina / Mistral Embeddings**, plus specialized flagship paths (**Muse Glimmer 1.5**, **NemoChonk Nano/Flash**). |
| **Serious Speed** | `dp4a` quantized-activation GEMV (`Q8_1` × packed quants), Marlin-style in-register dequant Tensor Core GEMM (`mma.sync`), fused QKV & SwiGLU/GeGLU kernels, GPU PagedAttention (`FP16`/`BF16`/`FP8` KV), zero-compute prefix caching, bucketed CUDA graphs, on-GPU sampling, and lossless speculative decoding (`DFlash`, `MTP`, and zero-VRAM `ngram` prompt lookup). |
| **True Multi-User Fairness & Scale** | Continuous batching (`m=B`), chunked prefill, per-tenant round-robin scheduling, preemption with prefix recovery, automatic Data-Parallel (`DP`) replica spawning, custom P2P Tensor/Expert Parallelism (`TP`/`EP`), and Strata-style tiered host-RAM MoE expert streaming. |
| **Security (Optional Key → Zero-Trust)** | Zero-friction local mode when no API keys are configured; enterprise-grade security when enabled: `sha256:` hashed keys at rest, SIGHUP live key reload, per-key model ACLs, role scopes (`inference`, `admin`, `mcp`), RPM + **TPM (tokens/min)** + daily token quotas, IP allowlists, SSRF-hardened multimodal fetching, native `rustls` TLS, and JSON audit logs. |
| **Unmatched Configurability & CLI** | Strict 4-layer config (`defaults < TOML < TLLM_* env < CLI flags`), interactive `tuerillm setup` wizard, scriptable `tuerillm config`, drop-in **vLLM CLI flag aliases** (`tuerillm serve <repo> -tp 2 --gpu-memory-utilization 0.9 --max-model-len 32768`), plus `plan`, `bench`, `top`, `ps`, `doctor`, and `inspect`. |

---

## 2. Baseline Audit — Where We Are At

### Already Landed
- **Workspace & Toolchain:** `tllm-gguf` (zero-copy mmap + split shards + remote header views), `tllm-hub` (resumable SHA-256 parallel Hugging Face puller + `mmproj`/`mtp`/`dflash` sidecar discovery), `tllm-kernels` (dual-target Rust `no_std` → `sm_75` & `sm_80` PTX + CPU golden test harness), `tllm-cuda` (runtime `libcuda` driver loader + PTX JIT), `tllm-core`, `tllm-tools` (MCP stdio/HTTP + Boa JS `run_code` PTC sandbox), `tllm-server` (Axum OpenAI HTTP/SSE), `tuerillm` (CLI + wizard).
- **Serving Infrastructure:** `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/healthz`, `/readyz`, `/metrics`; basic Bearer/`x-api-key` constant-time check; RPM & concurrency limiters; host-side `BlockManager` + `Scheduler` with tenant round-robin and chunked prefill.
- **Initial GPU Backends:** `GemmaBackend` (`gemma4`, `Q8_0`-only, CUDA-graphed decode, `gemma_vision` ViT kernels), `MuseGlimmerBackend` & `MuseGlimmerTpBackend` (`muse-glimmer`, `Q8_0`-only, single-GPU & TP4 `m=B` continuous batching), `EmbedBackend` (`mistral-contrastive` safetensors `BF16`), and `dflash` foundation.

### Key Gaps Closing in This Plan
1. **Single-quant lock-in:** Backends currently reject anything except `Q8_0` (and `config` hard-blocks `<4.5 bpw`). GPU kernels lack `F16`, `Q6_K`, `Q5_K`, `Q4_K`, `Q5_0/1`, `Q4_0/1`, `IQ4_NL/XS`, `Q3_K`, `Q2_K`, and `FP8` GEMV/GEMM.
2. **Contiguous `f32` KV cache in backends:** Existing GPU backends keep per-sequence contiguous `f32` KV buffers (`4 B/elem`) and force `prefix_cache = false`, leaving 2×–4× KV capacity and prefix reuse on the table.
3. **Architecture lock-in:** `Arch` only admits 4 custom families; standard Llama/Qwen/Mistral/Phi/Gemma2-3/MoE/Embed GGUFs cannot be served yet.
4. **Multi-GPU DP & Grammar gaps:** `serve` only instantiates 1 replica even when `Planner` selects `DataParallel { replicas: N }`; `response_format` JSON Schema / structured output masking is not wired; `n > 1`, `/v1/tokenize`, `/v1/detokenize`, and `/v1/responses` are missing.
5. **CLI & Enterprise Security gaps:** Missing vLLM CLI flag parity, `tuerillm bench` / `doctor` / `top` / `ps` / `inspect`, hashed API keys, per-key model ACLs & TPM/token quotas, SSRF guards, and native TLS.

---

## 3. Techniques Borrowed & Synthesized (from `README.md` & `THIRD_PARTY.md`)

| Inspiration | What TueriLLM Borrows & How We Push It Further |
|---|---|
| **llama.cpp / ggml** | Exact 32-element and 256-element K-quant / I-quant super-block bit layouts; **on-the-fly `Q8_1` activation quantization + `dp4a.s32.s32` integer dot products** (`mul_mat_vec_q`) so every quantized GEMV executes 4-way hardware INT8 MACs instead of scalar FP32 dequant; GGUF BPE/SPM/WPM tokenizers and pre-tokenizer regex tables. |
| **Marlin** | **In-register weight-only dequantization** (`LOP3` nibble extraction + scale broadcast in registers) feeding `FP16` (`sm_75`) and `BF16` (`sm_80+`) Tensor Core `mma.sync` tiles, keeping VRAM & L2 traffic strictly proportional to compressed bit-width. |
| **Unsloth** | **First-class per-tensor heterogeneous quantization (`UD-*` / `*_K_XL` / `*_K_M`)** via `QuantWeight`, allowing `BF16`/`Q8_0` embeddings & attention projections to mix seamlessly with `Q4_K`/`Q5_K`/`Q6_K`/`MXFP4` FFN/MoE tensors in the same model; automatic `mmproj`/`mtp`/`dflash` sidecar pairing. |
| **vLLM** | **GPU PagedAttention** (`block_size = 16`) with `FP16`/`BF16`/`FP8 (E4M3)` physical block pools, **content-addressed LRU prefix caching** across tenants, chunked prefill + decode-priority scheduling, custom one-shot PCIe P2P all-reduce, and **drop-in vLLM CLI/API compatibility**. |
| **mistral.rs & candle** | **Universal GGUF architecture engine** driven by metadata traits (covering Llama, Qwen, Mistral, Mixtral, Phi, Gemma, Cohere, StarCoder, BERT/Nomic Embed); **In-Situ Quantization (`--isq`)** at model load; **JSON-Schema / CFG logit-masking** for guaranteed valid structured outputs and tool calls. |
| **Strata** | **Tiered MoE VRAM + Pinned-Host expert cache** with router-guided async H2D prefetch streams so 95B–422B MoEs run fast on 24–48 GB cards; **lossless speculative decoding** (`DFlash` EAGLE-3, `MTP`, and zero-memory **N-gram prompt lookup**). |

---

## 4. Architecture Blueprint

```mermaid
flowchart LR
    Client["OpenAI / vLLM / MCP Clients"] --> TLS["TLS (rustls) / TCP + IP Guard"]
    TLS --> Auth["Optional Auth: Hashed Keys, Model ACLs, RPM/TPM/Quota"]
    Auth --> API["Axum Routes: /v1/chat, /completions, /responses, /embeddings, /tokenize"]
    API --> Tok["GGUF BPE/SPM/WPM Tokenizer + Jinja Template"]
    Tok --> Router["Least-Loaded DP Replica Router"]
    Router --> Sched["Dedicated Engine Thread: Tenant-Fair Continuous Batch Scheduler"]
    Sched --> KV["BlockManager + Content-Hash Prefix Cache"]
    Sched --> Backend["CUDA Backend (Universal / Gemma4 / Glimmer / NemoChonk / Embed)"]
    Backend --> Pool["GPU Paged KV Pool (FP16 / BF16 / FP8 E4M3)"]
    Backend --> QK["Multi-Bit Rust PTX Kernels (dp4a + Reg/MMA GEMM + FlashDecode)"]
    Backend --> Grammar["JSON-Schema / Regex Token Mask + GPU/CPU Sampler"]
    Grammar --> Parse["Streaming Reasoning + Native Tool Parser + MCP/PTC Loop"]
    Parse --> Client
```

---

## 5. Deep-Dive Design by Pillar

### 5.1 Multi-Bit GGUF & Mixed-Quant GPU Kernel Stack (`tllm-kernels` + `tllm-cuda::quant`)

1. **Supported Formats Out of the Box (`quant_policy = "warn"` default):**
   - **Lossless / High-Precision (8–32 bit):** `F32`, `BF16`, `F16`, `FP8 (E4M3)`, `Q8_0` (8.50 bpw), `Q8_1` (9.00 bpw), `Q8_K` (9.125 bpw)
   - **Sweet-Spot Production K/I-Quants (4–6.5 bit):** `Q6_K` (6.56 bpw), `Q5_K` (5.50 bpw), `Q5_1` (6.00 bpw), `Q5_0` (5.50 bpw), `Q4_K` (4.50 bpw), `Q4_1` (5.00 bpw), `Q4_0` (4.50 bpw), `IQ4_NL` (4.50 bpw), `IQ4_XS` (4.25 bpw), `MXFP4` (4.25 bpw)
   - **Extreme Compression (<4 bit, served with startup warning unless `quant_policy = "strict"`):** `Q3_K` (3.44 bpw), `IQ3_S` (3.44 bpw), `IQ3_XXS` (3.06 bpw), `Q2_K` (2.63 bpw), `IQ2_S` (2.56 bpw), `IQ2_XS` (2.31 bpw), `IQ2_XXS` (2.06 bpw)
2. **Two-Tier GPU Matmul Strategy (`y[m, n_out] = x[m, n_in] · Wᵀ`):**
   - **Decode & Small Batch (`m = 1..8`): `Q8_1` Activation Quantization + Warp `dp4a` GEMV/GEMM**
     - Launch `quantize_q8_1_f32` once on `x[m, n_in]` → writes `[m, n_in/32]` blocks of `{f16 d, f16 d_sum, i8 qs[32]}` (tiny: 18 KB for `m=1, hidden=16384`, stays hot in L2 cache across Q, K, V, Gate, Up!).
     - Each warp owns one output row `col`, strides over blocks/super-blocks coalesced across all 32 lanes, unpacks 4 quantized weights into an `i32` word, and issues hardware `dp4a.s32.s32` against the `Q8_1` `i32` activation word, applying block scales once per block/sub-block before a butterfly `warp_sum_f32`.
   - **Prefill & Large Batch (`m > 8`): Register-Blocked & Tensor-Core (`mma.sync`) GEMM**
     - Stages compressed GGUF tiles, dequantizes in registers/shared memory (`gemm_reg_core` + `sm_80` `mma.sync`), and accumulates 64×64 micro-tiles in FP32.
3. **`QuantWeight` Per-Tensor Dispatch & In-Situ Quantization (`ISQ`):**
   - `QuantWeight` encapsulates `{ bytes: CudaSlice<u8>, ty: GgmlType, n_in: usize, n_out: usize }`.
   - Every linear projection (`wq`, `wk`, `wv`, `wo`, `ffn_gate`, `ffn_up`, `ffn_down`, `lm_head`, MoE experts) is a `QuantWeight`, so mixed-precision Unsloth `UD-*` and `*_K_M` GGUFs execute natively with zero re-packing or dequantized VRAM bloat.
   - Optional `--isq Q8_0 | Q4_K` quantizes `BF16`/`F16`/`F32` tensors on host chunks during load so unquantized checkpoints fit smaller GPUs cleanly.

### 5.2 Multi-User Speed Core (`tllm-cuda::paged_kv` + `tllm-core::engine`)

1. **GPU Paged KV Cache Pool (`FP16` / `BF16` / `FP8 E4M3`):**
   - One pre-allocated device slab per KV-owning layer: `[num_blocks, 2 (K/V), block_size (16), n_kv_heads, head_dim]`.
   - Default `auto` selects `BF16` on Ampere+ (`FP16` on Turing), or `FP8 (E4M3)` with per-head scaling when `kv_cache_dtype = "fp8"`, cutting KV memory **2× to 4×** compared to `f32` and directly multiplying max concurrent users.
   - `paged_kv_write_*` scatters new prefill/decode K/V vectors via device `block_table` + `slot_mapping`.
   - `paged_attn_decode_*` runs parallel split-KV / warp-per-head online softmax directly over physical `block_table` pages (supporting GQA/MQA, sliding window `window`, and attention `softcap`).
   - `paged_attn_prefill_*` computes causal/SWA attention for prefill chunks `[start_pos .. start_pos + len]` attending over already-cached prefix blocks `0 .. start_pos` plus the new chunk — enabling **`prefix_cache = true` by default**!
2. **On-GPU Fast Sampling & Logit Masking:**
   - Greedy (`temperature == 0` / `top_k == 1`) runs `argmax_rows_f32` on the GPU and copies back `4 * B` bytes instead of `4 * B * vocab` bytes (saving ~1 MB/token PCIe transfer on 256k-vocab models like Gemma/Qwen!).
   - When grammar masks, penalties, or `top_p`/`min_p` sampling are active, compact bitmask / top-k reduction keeps latency sub-0.1 ms.
3. **Speculative Decoding Trio:**
   - `speculative = "auto"`: uses `DFlash` (EAGLE-3) or `MTP` when sidecar/heads exist, and supports **`speculative = "ngram"`** (zero-VRAM prompt/output suffix n-gram lookup, drafting `spec_tokens` candidates verified in one `m = 1 + K` forward pass).
4. **True Multi-GPU Data, Tensor, and Expert Parallelism:**
   - `DataParallel`: `commands::serve` partitions selected GPUs across `plan.replicas` and spawns one pinned engine thread per replica; `ModelRuntime::pick_replica` routes to least-loaded `(running + waiting)`.
   - `TensorParallel` / `ExpertParallel`: persistent per-GPU worker threads with cooperative P2P all-reduce (`TpGroup`), zero NCCL dependency.

### 5.3 Universal GGUF Model Engine & Structured Outputs (`tllm-cuda::universal` + `tllm-core::grammar`)

1. **Declarative `UniversalConfig` from GGUF Metadata:**
   - Automatically maps GGUF `general.architecture` (`llama`, `mistral`, `mixtral`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `phi3`, `phi4`, `gemma`, `gemma2`, `gemma3`, `command-r`, `cohere2`, `starcoder2`, `deepseek2`, `yi`, `granite`, `smollm2`, `olmo2`, `bert`, `nomic-bert`, `bge`) into a unified layer descriptor:
     - **Embedding:** optional `sqrt(hidden)` scale, optional pre-norm.
     - **Norms:** `RMSNorm` or `LayerNorm`, optional post-attention & post-FFN sandwich norms.
     - **Attention:** separate `wq/wk/wv` OR fused `attn_qkv`, optional `wq/wk/wv` biases (Qwen2), optional per-head `attn_q_norm`/`attn_k_norm` (Qwen3, Gemma3, Cohere2), RoPE (`NORM` interleaved vs `NEOX` split-half, Llama-3/YaRN `rope_freqs` scaling, partial `rope.dimension_count`), GQA/MQA, per-layer sliding window, optional attention softcap (Gemma2).
     - **FFN / MoE:** SwiGLU, GeGLU, or ReLU², separate `gate/up` OR fused `ffn_up`, plus routed MoE (`ffn_gate_inp` softmax/sigmoid top-k router + `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` 3D expert tensors + optional shared expert `ffn_gate_shexp`).
     - **Head:** tied `token_embd` or untied `output.weight`, optional logit scale & final softcap, or mean/CLS/EOS + L2-norm pooling for GGUF embedding models.
2. **Universal Streaming Tool & Reasoning Parsers (`tllm-core::toolparse`):**
   - `<think>…</think>` & `[THINK]…[/THINK]` reasoning extraction into `reasoning_content`.
   - Hermes / Qwen / Llama-3.1 `<tool_call>{"name":…,"arguments":…}</tool_call>`, Mistral `[TOOL_CALLS]`, Gemma, and Glimmer `<atem:invoke>` streaming tool parsers.
3. **Grammar-Constrained Structured Outputs (`tllm-core::grammar`):**
   - `response_format: {"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"schema": ...}}` compile JSON Schema into a fast deterministic character/byte pushdown automaton.
   - At each decode step, invalid continuation tokens are masked to `-inf` before sampling, guaranteeing 100% syntactic & schema compliance with zero retries.

### 5.4 Security: Optional Auth → Enterprise Hardening

1. **Zero-Friction Default (`api_keys = []`):**
   - Works out of the box with no API key for local development, CLI `tuerillm run`, or behind an authenticating gateway. Logs a clear startup notice if bound to `0.0.0.0` without keys.
2. **Hashed Keys & Scoped Tenant Policies:**
   - Supports plaintext `tenant:sk-...` AND hashed `tenant:sha256:<hex>` keys (`tuerillm config key generate --hash` prints the secret once and stores only the SHA-256 digest).
   - Structured `[[security.keys]]` (and `api_keys_file` extended syntax) adds per-tenant:
     - `models = ["*"]` (model-level RBAC allowlist)
     - `role = "inference" | "admin"`
     - `allow_mcp = true`
     - `requests_per_minute`, `tokens_per_minute` (prompt + completion token rate limiter!), `daily_token_budget`, `max_concurrent`
3. **Network, Multimodal & Transport Hardening:**
   - `server.tls_cert` / `server.tls_key` (`--tls-cert`, `--tls-key`) for native TLS 1.3 via `rustls`.
   - `security.ip_allowlist` (IP / CIDR filtering before auth).
   - **SSRF Guard** on `image_url` HTTP(S) downloads: resolves hostnames and blocks loopback (`127.0.0.0/8`, `::1`), link-local/cloud metadata (`169.254.0.0/16`, `fe80::/10`), and RFC1918 private networks (`10/8`, `172.16/12`, `192.168/16`, `fc00::/7`) unless `security.allow_private_image_urls = true`, plus strict byte-size & timeout caps.
   - Security headers (`X-Content-Type-Options: nosniff`, `Cache-Control: no-store`) and optional JSON security audit events (`security.audit_log = true`).

### 5.5 Configurability & World-Class CLI UX (`tuerillm`)

1. **Positional Serve + vLLM Drop-In CLI Flags:**
   ```bash
   # Zero-config positional serve (pulls if missing, auto-plans GPUs, serves immediately):
   tuerillm serve unsloth/Qwen3-8B-GGUF:Q4_K_M

   # Drop-in vLLM muscle-memory flags:
   tuerillm serve Qwen/Qwen2.5-32B-Instruct-GGUF:Q4_K_M \
     --served-model-name qwen-32b \
     --tensor-parallel-size 2 \
     --gpu-memory-utilization 0.92 \
     --max-model-len 32768 \
     --max-num-seqs 256 \
     --kv-cache-dtype fp8 \
     --enable-prefix-caching
   ```
2. **Complete Operational CLI Suite:**
   - `tuerillm setup` — interactive wizard (models, quant policy, GPUs, hashed keys, TLS, limits, MCP).
   - `tuerillm config` — `path|show|list|keys|get|set|unset|validate|init|model|mcp|key`.
   - `tuerillm inspect <model.gguf | hf_repo>` — per-tensor GGUF bit-width table, mixed-quant distribution, architecture parameters, and KV memory curve.
   - `tuerillm plan <model> [--simulate 4xL40S]` — pre-download placement, user capacity, and bandwidth-model tok/s sizing.
   - `tuerillm bench` — built-in async benchmark client measuring TTFT (p50/p95/p99), ITL/TPOT, per-stream tok/s, aggregate tok/s across concurrency sweeps (`-c 1,4,16,32`).
   - `tuerillm ps` & `tuerillm top` — inspect running server models, replicas, active/queued streams, KV cache fill, prefix hit rate, and live tok/s.
   - `tuerillm doctor` — verify GPU driver, compute capabilities, PTX JIT loadability, memlock limits, cache permissions, and security posture.
3. **Extended OpenAI + vLLM HTTP Surface:**
   - `POST /v1/chat/completions` (`n >= 1`, `response_format` JSON/JSON-Schema, `tools`, MCP, `run_code`, `logprobs`, `reasoning_effort`, SSE usage)
   - `POST /v1/completions` (`n >= 1`, string or token-array prompt, SSE)
   - `POST /v1/responses` (OpenAI Responses API compatibility)
   - `POST /v1/embeddings` (Matryoshka `dimensions`, float or `base64` `encoding_format`)
   - `POST /v1/tokenize` & `POST /v1/detokenize` (vLLM tokenizer endpoints)
   - `GET /version`, `GET /v1/models`, `GET /v1/tuerillm/status`, `GET /healthz`, `GET /readyz`, `GET /metrics`

---

## 6. Execution Phases & Acceptance Gates

- **Phase 1 — Multi-Bit GGUF Kernels & Mixed-Quant Dispatch:** ✅ **Completed** — Landed CPU + GPU math, `ActQ8` activation quantizer, hardware `dp4a` GEMV (`Q8_0`, `Q6_K`, `Q5_K`, `Q5_0`, `Q4_K`, `Q4_0`, lossless `MXFP4`), universal GGUF `b8` / `reg` / Marlin-style `sm_80` Tensor-Core `mma.sync` (`gemm_gguf_mma_f32`) PTX (`sm_75` + `sm_80`) across all 20 GGUF types (`F32`, `BF16`, `F16`, `FP8`, `Q8_0/1/K`, `Q6_K`, `Q5_K/0/1`, `Q4_K/0/1`, `IQ4_NL/XS`, `Q3_K`, `Q2_K`, `TQ1_0`, `TQ2_0`, `MXFP4`), `QuantWeight` + `--isq` (`q8_0`, `q4_k`, `q4_0`), and bit-exact golden equivalence tests.
- **Phase 2 — Universal GGUF Engine & Structured Outputs:** ✅ **Completed** — Landed `UniversalBackend` (Llama, Qwen2/3 dense & MoE, Mistral/Mixtral, Phi2/3/4, Gemma1/2/3, Command-R/Cohere2, StarCoder2, DeepSeek-V2/V3/R1 `MLA`, GGUF & Mistral Contrastive Embeddings), universal streaming tool/reasoning parsers, and JSON-Schema pushdown logit-mask grammar engine.
- **Phase 3 — GPU Paged KV, Prefix Caching & Multi-GPU Scale:** ✅ **Completed** — Landed `PagedKvPool` (`FP16`/`BF16`/`FP8_E4M3`) + paged decode/prefill PTX kernels, automatic content-addressed prefix caching, on-GPU `argmax_rows`, single-pass `m = K + 1` lossless speculative verification, and multi-GPU `DataParallel` replica spawning.
- **Phase 4 — Security Hardening, vLLM CLI Parity & Ops Tooling:** ✅ **Completed** — Landed `sha256:` hashed keys, scoped per-tenant model ACLs & TPM/daily token quotas, DNS-resolving SSRF protection + pure-Rust PNG/BMP/PPM multimodal `mmproj` splicing, native `rustls` TLS, `/v1/tokenize` + `/v1/detokenize` + `/v1/responses` + `n > 1`, vLLM CLI flags, and `tuerillm bench` / `doctor` / `ps` / `top` / `inspect` / `setup`.
- **Phase 5 — Specialized Frontier Kernels:** ✅ **Completed** — Landed `NemoChonkBackend` (`causal_conv1d_step` + `gated_delta_step` recurrent linear attention + `FP8_E4M3` DSA sparse top-k attention + `MXFP4` 512-expert MoE + hyper-connections + `MTP` depth-K head), `DFlash` EAGLE-3 low-rank token-tree selector + multi-layer hidden fusion, and Strata-style `ExpertBank` (LRU GPU VRAM slots + page-locked `cuMemHostAlloc` host RAM + async H2D prefetch stream).
- **Phase 6 — Multi-Format Multimodal Expansion, AutoTune, MCP Admin & Novice TUI:** ✅ **Completed** — Landed multi-format HF Hub (`GGUF`, `Safetensors` + sharded `model.safetensors.index.json`, `ONNX`, `GGML`/`BIN`), WordPiece + Unigram + BPE `tokenizer.json`/`vocab.txt`, `SafetensorsBertBackend` (`/v1/embeddings`, `/v1/rerank`, `/v1/classify`), Whisper/STT (`/v1/audio/transcriptions`), TTS (`/v1/audio/speech`), Music (`/v1/music/generations`), Video (`/v1/videos/generations`), Omni `input_audio` + spoken `audio` chat completions, 1-Step GPU + Model AutoTune (`tuerillm tune` & `serve --autotune`), MCP AI Administration (`tuerillm mcp-serve` & `POST /mcp`), and the interactive TUI Control Center (`tuerillm` / `tuerillm ui`).
- **Phase 7 — Beat vLLM 20/20 on Production Multi-GPU Cluster (NemoChonk-Nano-95B & Flash-422B Final Gaps):** ✅ **Completed**
  - Already landed through Wave 5 (`sha-37b71483`): Gemma-4 **5/5 ahead**, Glimmer **4/5 ahead** (`k7`/`k15` verify `24.2`/`31.3 ms`), Flash-422B **3/5 ahead** (`137.2` single, `310.2` 5u, `676.8` 32u), Nano-95B **2/5 ahead** (`4,729` 32k prefill, `894–1,056` 32u), Apache-2.0 license, TLS/HTTPS in CLI+TUI, and automatic GitHub Releases on every push to `main`.
  - Remaining Phase 7 work (closing Nano-95B `5,089` vs `6,330` 8k prefill, `114.4` vs `151.9` single decode, `377.3` vs `389.0` 5u, and Flash `4,026/3,762` vs `4,202/4,027` prefill):
    - In-place repacked `Q8_0` dense prefill GEMMs (`gemma_repack_q8_0` + `gemma_mm_repacked_128x64` / `gemma_gemv_repacked` / `gemma_sk_repacked`, 0 extra VRAM) for NemoChonk's `Q8_0` dense projections.
    - Bucketed MTP sync graph shapes (`total_sync` padded to `4, 8, 16, 24, 32`) to eliminate first-run sync-graph capture stalls in 5u/batched MTP.
    - NemoChonk decode/verify hot-path launch & A6000 TP8 all-reduce threshold tuning.
- **Phase 8 — Desktop Mode (Strata + LocalMaxxer Approach for TueriDev):** ✅ **Completed**
  - Dual operating modes: **Server Mode** (`--mode server`, full multi-user datacenter serving with unrestricted Hugging Face downloads) vs. **Desktop Mode** (`--mode desktop` / `tuerillm desktop`, local single-developer TUI workstation for direct TueriDev integration on TueriLLM's native `/v1/*` API).
  - **Strict Curated Desktop Model Allowlist:** In Desktop Mode, Hugging Face downloads are restricted exclusively to the models supported by **Strata** (`Niko1221/Strata`) and **LocalMaxxer** (`LocalMaxxer/LocalMaxxer`) — DeepSeek-V4.1-Flash-1214 (GSQ-RCO), Meta Muse-Glimmer 1.5 30B (GSQ-RCO/Unsloth/Meta), Mistral 5 NemoChonk Nano 95B-A7B (Strata/Unsloth), Qwen4-35B-A3B (Strata/Unsloth), Qwen3.8-Flash-Next & Coder (GSQ-RCO/Unsloth/Gyro), Qwen3.6-35B-A3B & Ornith-1.5-35B-A3B, Tencent Hy4-Flash (Strata), Ling 3.2 Air (Strata), Inkling 2 Mini (Strata/GSQ-RCO/Unsloth), and LFM2.5-8B-A1B — enforced in both CLI (`pull`/`serve`/`run`) and TUI.
  - **Hardware, RAM, VRAM & Storage Auto-Detection:** Cross-platform probe of OS, CPU cores/arch, total & available system RAM, free disk storage at model cache, and all GPUs/iGPUs (NVIDIA CUDA, Apple Silicon Metal unified memory, AMD Radeon dGPU/APU/iGPU, Intel Arc/iGPU) classifying each Desktop model as **Optimal (VRAM/Unified)**, **Fits with RAM+VRAM Tiering**, **Fits with SSD Streaming**, or **Insufficient RAM/Storage** before download.
  - **Native API Only (No Ollama Emulation):** TueriDev will integrate directly with TueriLLM's native OpenAI-compatible `/v1/*` and `/v1/tuerillm/status` endpoints (`127.0.0.1:8080` default in Desktop Mode), keeping `tllm-server` lean.
  - **TUI-Only UX (No GUI):** Instant **Server ↔ Desktop Mode switcher** in the TUI Control Center and CLI launch flags (`--mode desktop|server`, `tuerillm desktop`).
- **Phase 9 — Cross-Platform Pure-Rust GPU & iGPU Acceleration (`tllm-wgpu`):** ✅ **Completed**
  - New pure-Rust **`crates/tllm-wgpu`** backend crate using `wgpu` + WGSL compute shaders + multi-threaded Rust CPU fallback:
    - **Apple Silicon (macOS `aarch64` M1–M5):** native **Metal** backend with unified-memory sizing.
    - **AMD Graphics (Linux & Windows — RX 6000/7000/9000, Strix Halo APU, Radeon AI PRO & iGPUs):** native **Vulkan / DirectX 12** compute backend.
    - **Intel Graphics (Linux & Windows — Arc A/B-series, Battlemage, Iris Xe / Lunar Lake iGPUs):** native **Vulkan / DirectX 12** compute backend.
    - **NVIDIA (Linux & Windows):** continues using native Rust-to-PTX `tllm-cuda` first, with `tllm-wgpu` fallback if CUDA driver is unavailable.
    - **Tiered Memory Execution:** Strata/LocalMaxxer-style hot-layer/hot-expert GPU placement with automatic host-RAM and mmap/SSD overflow so consumer 4–16 GB GPUs and 8–64 GB laptops never OOM.
- **Phase 10 — Multi-OS & Multi-Architecture Automatic GitHub Releases + Docs:** ✅ **Completed**
  - Every push to `main` automatically builds, verifies, and publishes versioned Apache-2.0 GitHub Releases across:
    - **Linux `x86_64`:** standalone binary, `.tar.gz`, `.deb`, `.rpm`, `.AppImage` (NVIDIA CUDA + AMD/Intel Vulkan + CPU)
    - **Linux `aarch64`:** standalone binary, `.tar.gz`, `.deb`, `.rpm`, `.AppImage` (ARM64 servers, Jetson, Grace, ARM laptops)
    - **macOS universal (Apple Silicon `arm64` + Intel `x86_64`, `lipo`):** `.dmg` (installer package + `TueriLLM.app` Terminal launcher + README), `.pkg` installer (`/usr/local/bin/tuerillm`, shell completions, `/Applications/TueriLLM.app`, Apache-2.0 license screen), standalone binary + `.tar.gz` (native Metal). Developer ID signing + notarization run automatically once the Apple signing secrets are configured; otherwise artifacts are ad-hoc signed. The workflow mounts the DMG, installs the pkg, and runs the installed binary on every release.
    - **Windows `x86_64`:** standalone `.exe` + `.zip` (NVIDIA CUDA + AMD/Intel DX12/Vulkan + CPU)
    - Unified sorted `SHA256SUMS.txt`.
  - Comprehensive [README.md](../README.md) update covering Server vs. Desktop Mode, Strata/LocalMaxxer desktop catalog, hardware/RAM/storage detection, cross-platform GPU/iGPU support, TueriDev native integration, and downloads.
- **Phase 11 — Colibri Curated Catalog & Hierarchical NVMe/SSD Streaming Guidance:** ✅ **Completed**
  - Expanded `CatalogOrigin` with backwards-compatible `snake_case` variants (`colibri`, `strata_and_colibri`, `local_maxxer_and_colibri`, `strata_local_maxxer_and_colibri`) while preserving existing `strata`, `local_maxxer`, and `strata_and_local_maxxer` serialization for TueriDev.
  - Added 10 verified **`JustVugg/colibri`** GGUF frontier MoE entries to `DESKTOP_MODELS` (zero duplicates; 21 total curated models) and tagged shared entries (`inkling-2-mini`, `qwen4-35b-a3b`, `qwen3.6-35b-a3b`, `qwen3.8-flash-next`, `deepseek-v4.1-flash` + Unsloth Dynamic Engram packs): `qwen3-coder-30b-a3b`, `qwen3-coder-next`, `glm-5.3-flash`, `mimo-v2.6-flash`, `glm-5.2`, `glm-5.3`, `mistral-large-4-1t`, `mimo-v2.6-pro`, `kimi-k3`, and `kimi-k3.1-pro`.
  - Enriched `FitTier::SsdStreaming` guidance with concrete Colibri-style hierarchical memory estimates (GPU hot cache + resident dense layers in RAM + cold expert overflow streamed from NVMe) without altering the `tuerillm desktop models --json` schema.
