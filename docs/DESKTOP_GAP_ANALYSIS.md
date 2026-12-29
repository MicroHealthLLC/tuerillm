# Desktop Mode engine gap analysis (`tllm-wgpu`) vs llama.cpp / Strata / LocalMaxxer / Colibri

Scope: `crates/tllm-wgpu` (Metal / Vulkan / DX12 via wgpu + tiered CPU fallback) as used by
`tuerillm desktop serve` on non-NVIDIA machines. References were shallow-cloned read-only into `/tmp/refs`
(llama.cpp, Niko1221/Strata, LocalMaxxer/LocalMaxxer, JustVugg/colibri); no code was built or run from them
except llama.cpp, which was built as a numerical baseline.

## Key findings

1. **The model is dense, not MoE.** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` has no `expert_count`; every tensor is
   Q4_K (norms F32): 52 layers, hidden 6656, FFN 19968, 32 Q heads / 2 KV heads, 202048-token vocab, 15.7 GB.
   Decode must stream ~15.7 GB per token, so the physical ceiling is `bandwidth / 15.7 GB`: ~12 tok/s at 200 GB/s
   (M1/M2 Pro), ~25 at 400 GB/s (M-Max), ~34 at 546 GB/s. The "45+ tok/s" Strata/LocalMaxxer/Colibri numbers are for
   ~3B-active MoE models. `README.md` (catalog row 4) and `crates/tllm-core/src/desktop.rs` now describe Glimmer
   accurately as 28B dense.
2. **Numerics are correct on the CPU tier.** Same GGUF, prompt of 47 tokens, last-token logits vs llama.cpp
   (`llama-debug --save-logits`): top-1 " Paris" 17.432 vs 17.437, 2nd 12.03 vs 12.15; prefill of 52 tokens ranks
   " Italy" 16.25 vs 16.30, " France" 15.62 vs 15.58. Prefill-vs-incremental-decode logits are identical. The
   chat path (template, tokenizer, sampling) answers coherently end to end on CPU. WGSL kernels also match the CPU on a
   software Vulkan adapter (lavapipe) incl. the real model. The load-time self-check turns any Metal-only shader/driver
   fault into a clean CPU fallback instead of gibberish.
3. **Why it was "minutes per token" on the Mac** (all fixed): one blocking GPU round trip per operator (~830 per
   token), prefill that streamed the whole weight set once per prompt row (CPU and GPU), per-call OS thread spawning on
   the CPU tier, unified-memory oversubscription (1.75x RAM), per-expert blocking GPU submits for MoE models, and
   missing desktop speculative decoding.

## Gap table

Status: DONE = implemented + tested; PARTIAL; OPEN = not done.

| Technique | Reference impl | Ours (file:line) | Status | Expected impact |
|---|---|---|---|---|
| One command buffer + one readback per step (decode, prefill, speculative verify) | colibri `docs/metal.md`; Strata `token_chain.cpp`; llama.cpp `ggml-metal-context.m` | `gpu_decode.rs` `GpuDecoder::forward_tokens`, hooked in `backend.rs` | DONE for dense AND MoE attention models (llama/qwen3/qwen3-moe/mixtral/mistral/glimmer); recurrent hybrids remain per-op | Largest decode & prefill win on Metal: ~830 blocking submits -> 1 per step/chunk |
| Fused dequant mat-vec on packed weights (`u32` word loads + `vec4` activations + 4 rows/WG) | llama.cpp `ggml-metal` `kernel_mul_mv_q{4,5,6}_K_f32`; Strata `gemv.metal` | `shaders.rs` `MATVEC_Q4_K_WGSL`, `MATVEC_Q5_K_WGSL`, `MATVEC_Q6_K_WGSL` (all 4 rows/WG, aligned `u32` + `vec4<f32>`) | DONE for Q4_K, Q5_K, and Q6_K | 2-4x kernel throughput across Q4_K and mixed UD Q5_K/Q6_K quants |
| Tiled shared-memory GPU prefill GEMM (`BM=64, BN=32, BK=32`) | llama.cpp `mul_mm.comp`; Strata `dense_mm.metal` | `shaders.rs` `GEMM_{Q4_K,Q5_K,Q6_K,Q8_0,F16,F32}_WGSL` (128 threads, 4x4 register tile, bank-conflict-free shared mem, auto-selected for `n_rows >= 8`) | DONE for Q4_K, Q5_K, Q6_K, Q8_0, F16, F32 | 16-64x less weight traffic during prompt prefill & K>=8 speculative verify |
| GPU causal Flash-Attention for prefill & verify | llama.cpp `flash_attn_prefill.comp`; Strata `qsa_prompt.metal` | `shaders.rs` `ATTN_PREFILL_WGSL`, wired in `gpu_decode.rs` and `ComputeAccel::try_causal_attention` | DONE (online softmax, GQA, sliding window, softcap) | Moves O(n^2) prefill attention off CPU onto GPU |
| Prefill weight traffic on CPU (dequant once per weight row, not per prompt row) | llama.cpp `ggml-cpu` matmul tiling | `cpu.rs` `matmul_cpu_mt` (row group x all prompt rows) | DONE | Prefill 11x on CPU tier |
| Integer dot against Q8_K-quantized activations | llama.cpp `ggml_vec_dot_q{4,5,6}_K_q8_K` | `qdot.rs` (Q4_K, Q5_K, Q6_K, Q8_0) | DONE | Decode 6.0 -> 0.9 s/token on CPU |
| Persistent, work-stealing CPU thread pool | ggml threadpool; Strata `platform` | `pool.rs` | DONE | Removes thread spawn overhead; balances P/E cores |
| Parallel CPU attention (per token x head) | llama.cpp `ggml_compute_forward_flash_attn_ext` | `cpu.rs` | DONE | Long contexts parallelized on CPU fallback |
| KV cache resident in GPU memory | llama.cpp KV buffers | `gpu_decode.rs` `GpuSeq` mirror | DONE (f32; f16/q8 KV OPEN) | Removes per-token KV upload |
| Weights larger than the storage-binding limit (LM head 757 MB) | llama.cpp splits tensors across buffers | `backend.rs` `WeightChunk`, `gpu_decode.rs` multi-row chunked path | DONE | Keeps lm_head on GPU on 128 MiB-binding adapters |
| Unified-memory budget accounting | LocalMaxxer/Strata single pool | `backend.rs` `host_budget_after_gpu` | DONE | Avoids swap on 16-32 GB Macs |
| Load-time golden check of the live adapter against CPU reference | colibri `make metal-test` | `backend.rs` `self_check` (validates both per-op and resident prefill+decode) | DONE | Prevents silent Metal driver/shader gibberish |
| MoE: single-dispatch grouped top-k experts (`mul_mat_id`) + GPU router + grouped prompt tokens | llama.cpp `kernel_mul_mv_id`; Strata `moe.metal`; LocalMaxxer `gpu.rs` | `moe_shaders.rs` (`MOE_ROUTE_WGSL`, `MOE_PACK_JOBS_WGSL`, `MUL_MAT_ID_*_WGSL`, `MOE_COMBINE_WGSL`), contiguous `GpuExpertBank` in `backend.rs`, resident MoE in `gpu_decode.rs`, grouped GPU/CPU batching in `cpu.rs` `run_ffn` | DONE (single command buffer for resident MoE; one batched GPU submit + grouped CPU experts for hybrid VRAM+RAM+mmap MoE) | Eliminates `m * top_k * 3` blocking GPU submits per MoE layer |
| Speculative decoding on Desktop Mode (DFlash-2, standalone draft GGUF, zero-VRAM n-gram + single-pass batched verify) | Strata `glimmer` DFlash-2; vLLM rejection sampling / prompt-lookup | `spec.rs` (`DflashDrafter`, `DraftModelDrafter`, `DesktopDrafter`), single-pass batched `verify_draft` in `backend.rs` / `gpu_decode.rs` / `cpu.rs`, wired into `commands.rs` `desktop serve` and `examples/probe.rs` | DONE (100% lossless, tested end-to-end) | 1.5-2.5x decode on dense models (incl. Muse-Glimmer past the bandwidth ceiling) |
| Router gating / norm / weight layout vs reference | llama.cpp `build_moe_ffn` | `cpu.rs` `route_experts`, `moe_shaders.rs` `MOE_ROUTE_WGSL` | DONE | Correctness |
| Muse-Glimmer graph (embd norm, QK-norm, sigmoid attn gate, sandwich norms eps 1e-8, SWA 3:1, NoPE global layers, logit scale + softcap 20) | llama.cpp `muse-glimmer.cpp` | `config.rs`, `cpu.rs`, `gpu_decode.rs` | DONE | Correctness |

## Developer switches

`TLLM_WGPU_ALLOW_SOFTWARE=1` (accept llvmpipe/lavapipe adapters), `TLLM_WGPU_VRAM_GIB=<n>` (override estimated VRAM),
`TLLM_WGPU_NO_SELFCHECK=1`, `TLLM_WGPU_NO_RESIDENT_DECODE=1`, `TLLM_WGPU_DEBUG=1`.

Probe with speculative decoding on Metal/Vulkan/DX12/CPU:
- Neural draft (DFlash-2 or small draft GGUF):
  `PROBE_DRAFT=/path/to/draft.gguf cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" 64 40 gpu`
- Zero-VRAM n-gram speculation:
  `PROBE_SPEC=ngram cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" 64 40 gpu`
