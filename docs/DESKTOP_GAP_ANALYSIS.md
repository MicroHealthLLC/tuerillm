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
   ~3B-active MoE models. `README.md` (catalog row 4) and `crates/tllm-core/src/desktop.rs` call Glimmer "30B MoE
   (3B active)"; that is wrong and sets the wrong speed expectation.
2. **Numerics are correct on the CPU tier.** Same GGUF, prompt of 47 tokens, last-token logits vs llama.cpp
   (`llama-debug --save-logits`): top-1 " Paris" 17.432 vs 17.437, 2nd 12.03 vs 12.15; prefill of 52 tokens ranks
   " Italy" 16.25 vs 16.30, " France" 15.62 vs 15.58. Prefill-vs-incremental-decode logits are identical. The
   chat path (template, tokenizer, sampling) answers coherently end to end on CPU. WGSL kernels also match the CPU on a
   software Vulkan adapter (lavapipe) incl. the real model. A Metal-only shader/driver fault could not be reproduced
   here; the load-time self-check below turns such a fault into a CPU fallback instead of gibberish.
3. **Why it was "minutes per token" on the Mac** (all fixed or mitigated, see table): one blocking GPU round trip per
   operator (~830 per token; Colibri measured ~5 ms Metal submit latency, `docs/metal.md`), prefill that streamed the
   whole weight set once *per prompt row* (CPU and GPU), per-call OS thread spawning on the CPU tier, a unified-memory
   budget that counted the GPU copy and the host copy of the weights in the same RAM (1.75x RAM), and no check that the
   adapter's results agree with the CPU.

## Gap table

Status: DONE = implemented + tested here; PARTIAL; OPEN = not done.

| Technique | Reference impl | Ours (file:line) | Status | Expected impact |
|---|---|---|---|---|
| One command buffer + one readback per token (no per-op sync) | colibri `docs/metal.md` ("everything is batched into few command buffers"); Strata `engine/metal/tests/token_chain.cpp`; llama.cpp `ggml-metal-context.m` graph compute | `gpu_decode.rs:622` `GpuDecoder::step`, hooked in `backend.rs` `forward` | DONE for dense attention models (llama/qwen3/mistral/glimmer); MoE and recurrent hybrids OPEN | Largest decode win on Metal: ~830 blocking submits -> 1 per token; decode becomes bandwidth-bound |
| Fused dequant mat-vec on packed weights (no f32 expansion) | llama.cpp `ggml-metal` `kernel_mul_mv_q4_K_f32`; Strata `metal/kernels/gemv.metal`, `q4m_mm.metal` | `shaders.rs:717` Q4_K (now `u32` weight words + `vec4` activations, 8 loads/32 weights instead of ~70) | DONE for Q4_K; Q5_K/Q6_K/Q8_0/IQ* still byte-wise loads (`shaders.rs:836`, `:947`) | 2-3x kernel throughput for Q4_K; same rewrite for Q5_K/Q6_K is the next cheapest win for mixed UD quants |
| Weight reuse across prompt rows on GPU (GEMM tiling) | llama.cpp `kernel_mul_mm` (simdgroup_matrix); Strata `dense_mm.metal`, `mma.metal`; ggml-vulkan `mul_mm.comp` | `shaders.rs:717` 4 rows per workgroup (`Q4K_ROWS_PER_WG`) | PARTIAL: 4x less weight traffic than before; no shared-memory / simdgroup-matrix tiles | Prefill: 4x now; a real tiled GEMM is another 5-10x. HIGH remaining for long prompts |
| Prefill weight traffic on CPU (dequant once per weight row, not per prompt row) | llama.cpp `ggml-cpu` matmul tiling | `cpu.rs:729` `matmul_cpu_mt` (row group x all prompt rows) | DONE | Prefill 11x (269 s -> 24 s for 47 tokens, 32 threads) |
| Integer dot against Q8_K-quantized activations | llama.cpp `ggml-cpu/quants.c` `ggml_vec_dot_q{4,5,6}_K_q8_K`, `quantize_row_q8_K` | `qdot.rs:196` (Q4_K), `:228` (Q5_K), `:262` (Q6_K), Q8_0; AVX2/dotprod multiversioned autovectorized loops | DONE (scalar-autovec port; unit-tested vs dequant+f32 dot) | Decode 6.0 -> 0.9 s/token here; hand-written AVX2/NEON + repacked interleaved weights (llama.cpp `repack.cpp`) would give ~5x more prefill (llama.cpp 9 tok/s vs ours ~2 on this box) |
| Persistent, work-stealing CPU thread pool | ggml threadpool; Strata `engine/src/platform` | `pool.rs:37` (replaces `thread::scope` spawn per matmul per row, ~12k spawns/token) | DONE | Removes ~0.4 s/token spawn overhead; load-balances P/E cores |
| Parallel CPU attention (per token x head) | llama.cpp `ggml_compute_forward_flash_attn_ext` | `cpu.rs:2105` | DONE | Long contexts / long prefill no longer single-threaded |
| GPU decode attention with online softmax, GQA, SWA window, softcap | ggml-vulkan `flash_attn_decode_phase_1/2.comp`; Strata `qsa.metal` | `gpu_decode.rs:29` `ATTN_DECODE_WGSL` (1 workgroup per head) | DONE (matches CPU in tests); split-K over positions OPEN | Fine to a few K tokens of context; needs split-K for 32K+ |
| GPU prefill attention (flash-attn) | llama.cpp `flash_attn*.comp`; Strata `qsa_prompt.metal`; colibri `COLI_METAL_PREFILL` | prefill attention stays on CPU (`cpu.rs:2105`) | OPEN | Medium: prefill attention is O(n^2) on CPU |
| KV cache resident in GPU memory | llama.cpp KV buffers | `gpu_decode.rs` `GpuSeq` mirror (host copy stays authoritative; K/V of each token read back with the logits, ~106 KB) | DONE (f32; sliding-window layers still store the full context; f16/q8 KV OPEN) | Removes per-token KV upload; f16 KV would halve memory |
| Weights larger than the storage-binding limit (LM head 757 MB) | llama.cpp splits tensors across buffers | `backend.rs:37` `WeightChunk`, planner `cpu.rs:285` `chunkable` | DONE | Keeps lm_head on GPU on 128 MiB-binding adapters (previously silently CPU) |
| Unified-memory budget accounting | LocalMaxxer/Strata size GPU pool and host pool from one budget | `backend.rs:198` + `host_budget_after_gpu` (was 0.75 x RAM GPU + all available RAM host) | DONE | Avoids swap on 16-32 GB Macs |
| Load-time golden check of the live adapter against the CPU reference | colibri `make metal-test` (offline) | `backend.rs:394` `self_check` (disables GPU compute / resident decode on mismatch, cos < 0.95 or top-1 outside top-3; `TLLM_WGPU_NO_SELFCHECK=1` skips) | DONE | Turns a Metal-only numeric fault into a CPU fallback |
| MoE: single-dispatch top-k experts (`mul_mat_id`), group prompt tokens by expert | llama.cpp `kernel_mul_mv_id`, `kernel_mul_mm_id`; Strata `moe.metal`, `moe_mm.metal`; LocalMaxxer `engine/src/gpu.rs` | `cpu.rs:1864` `run_ffn` Moe branch: per row, per expert, one `matmul_expert` call each (GPU: one sync per expert, `backend.rs:106`) | OPEN | HIGH for MoE models (Qwen3-MoE, LFM2-MoE, ...); not relevant to dense Glimmer |
| Hot-expert VRAM pool + CPU/GPU computing different experts concurrently | LocalMaxxer README "Expert cache" / "GPU and CPU together" | `cpu.rs:258` planner (static per-layer prefix) + `ExpertLruCache` | PARTIAL: static placement only, no activation-frequency pinning, no concurrency | HIGH for MoE |
| Overlap expert I/O with compute | colibri `docs/metal.md` (resident experts submitted before missed-expert reads) | none | OPEN | MEDIUM for mmap-streamed MoE |
| Speculative decoding / MTP / DFlash drafts | Strata `engine/src/glimmer` DFlash-2 | server engine supports it for CUDA only; not wired to the wgpu backend | OPEN | 1.5-2.5x decode on dense models; the only way past the bandwidth ceiling for dense Glimmer |
| Router gating / norm / weight layout vs reference | llama.cpp `llm_graph_context::build_moe_ffn` | `cpu.rs:2516` `route_experts`, test `route_experts_matches_llama_cpp_softmax_and_sigmoid_semantics` | DONE (pre-existing) | Correctness |
| Muse-Glimmer graph (embd norm, QK-norm, sigmoid attn gate, sandwich norms eps 1e-8, SWA 3:1, NoPE global layers, logit scale + softcap 20) | llama.cpp `src/models/muse-glimmer.cpp` | `config.rs`, `cpu.rs` `forward_one`, resident path `gpu_decode.rs` | DONE, verified against llama.cpp logits (finding 2) | Correctness |

## Measured on this machine (Linux x86_64, 32 cores, no GPU; shared/noisy host, load average 5-28)

Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, CPU tier (`probe` example, greedy):

| | prefill 47 tokens | decode |
|---|---|---|
| before | 269 s (0.17 tok/s) | 6.0 s/token (0.17 tok/s) |
| after  | 24 s (2.0 tok/s) | 0.85-1.0 s/token (~1.1 tok/s) |
| llama.cpp (same box, `-t 32`) | 5.2 s (9 tok/s) | 3.2 s/token (spin-wait threads suffer on the loaded host; not a clean comparison) |

The wgpu path was exercised through software Vulkan (lavapipe) only: it verifies correctness (logits agree with the
CPU, resident-decode and chunked-LM-head paths active) but its speed says nothing about Metal. **Metal tok/s must be
measured by the user**: `cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" 32 40 gpu`
(prints adapter, whether resident decode and GPU compute are active, per-step timings); set `TLLM_WGPU_DEBUG=1` to see
the self-check cosines, `TLLM_WGPU_NO_RESIDENT_DECODE=1` to compare against the old per-op path.

## Developer switches added

`TLLM_WGPU_ALLOW_SOFTWARE=1` (accept llvmpipe/lavapipe adapters), `TLLM_WGPU_VRAM_GIB=<n>` (override estimated VRAM),
`TLLM_WGPU_NO_SELFCHECK=1`, `TLLM_WGPU_NO_RESIDENT_DECODE=1`, `TLLM_WGPU_DEBUG=1`.

## Recommended next steps (by impact for Mac users)

1. Measure on Metal with the probe; confirm the self-check passes (cosine printed) and resident decode is active.
2. Tiled simdgroup GEMM for prefill (Q4_K first), then Q5_K/Q6_K mat-vec rewrite with `u32`/`vec4` loads.
3. MoE `mul_mat_id`-style grouped expert dispatch inside the resident decode graph (benefits the 3B-active models).
4. Wire DFlash/MTP speculative decoding to the wgpu backend (dense Glimmer is bandwidth-bound).
5. ~~Correct the catalog description of Muse-Glimmer~~ DONE: `desktop.rs` / README now say 28B dense, `base_tps` 16
   (at the 360 GB/s reference bandwidth), so the fit table no longer promises MoE speeds.
