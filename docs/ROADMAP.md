# Roadmap

## Done (v0.1)

- OpenAI-compatible server: chat, completions, embeddings, SSE streaming, logprobs, stop strings, per-key auth, rate and concurrency limits, queue cap, CORS, request IDs, Prometheus metrics, health and readiness probes, graceful SIGTERM drain, SIGHUP key reload
- Tool calls with model-native parsers (NemoChonk `[TOOL_CALLS]`, Glimmer `<atem:invoke>` channels), server-side MCP execution loop, programmatic tool calls (`run_code`, Boa sandbox)
- MCP client: stdio and Streamable HTTP, pagination, session ids, timeouts, multi-server hub with namespacing
- Engine loop: continuous batching, chunked prefill, paged KV cache with automatic prefix caching, preemption, per-tenant round-robin fairness, data-parallel replicas
- Sampler: temperature, top-k, top-p, min-p, presence/frequency/repetition penalties, logit bias, seeds, top logprobs
- GGUF: zero-copy mmap, split files, header-only remote views; BPE tokenizer from GGUF; Jinja chat templates (verified against the real NemoChonk and Glimmer templates)
- Hugging Face: resolve variants, quality floor, resumable sha256-verified parallel downloads, MTP/draft and vision-projector detection, offline mode
- Planner: DP / TP / EP / PP / tiered-expert placement for Turing through Blackwell, capacity and speed estimates, `plan --simulate`
- CLI and setup wizard; Docker, Helm, systemd packaging; CI

## Next: kernels (milestone 1)

Order is chosen so each step ships a servable model:

1. **Kernel toolchain.** `tllm-kernels` crate compiled to PTX with `nvptx64-nvidia-cuda` (nightly Rust, inline-PTX `mma.sync`), embedded in the binary, JIT-compiled per GPU. Golden tests compare every kernel with the `tllm_core::ops` CPU references.
2. **Common ops.** RMSNorm, RoPE, QK-norm, SiLU-gate, softcap, embedding gather, on-device sampling, paged-KV write.
3. **GEMV/GEMM** for BF16/FP16 (FP16 on Turing), Q8_0 (INT8 mma), Q6_K/Q5_K/Q4_K (in-register dequant). Split-K GEMV for decode.
4. **Attention.** Paged decode (GQA/MQA, sliding window) and flash-style prefill: m16n8k8 FP16 on sm_75; m16n8k16 + cp.async on sm_80+.
5. **Muse Glimmer 1.5 30B** end to end, plus the dflash draft model for speculative decoding. Validate perplexity and token-level agreement with llama.cpp.
6. **Mistral Multimodal Embed 1B** (text tower first, then vision).
7. **NemoChonk.** Gated-delta-product scan (chunked prefill, recurrent decode, Householder), DSA indexer with FP8 keys and top-k gather, router (sigmoid + bias), MXFP4 grouped expert GEMM, hyper-connection mixing, MTP head. Nano first, then Flash.
8. **Multi-GPU.** P2P one-shot all-reduce and all-to-all through the driver API (no NCCL), tensor/expert parallel, then Strata-style tiered experts with a pinned-host cache and predictive prefetch.
9. **CUDA graphs** for decode batch sizes, and `tuerillm bench` for measured tokens/s and users.

## After

- Grammar-constrained decoding (JSON schema, `tool_choice: required`)
- Vision inputs (mmproj) for Glimmer and NemoChonk
- `n > 1`, Responses API, batch API
- Dynamic KV versus expert VRAM pooling under load (BigRabbit-style)
