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

## Round 3 (2026-12-29): memory budget, expert paging, visibility

A second code-level survey of Strata (`engine/metal`), LocalMaxxer (`engine/src`), colibri and llama.cpp
(ggml-metal / ggml-vulkan) against `tllm-wgpu` for two user-reported cases on a 16 GB M4: models that fit
running ~1 tok/s, and a 10.6 GB MoE that does not fit running 0.5 tok/s with 2.3 GiB on the GPU.

| # | Technique | Reference | Ours | Status |
|---|---|---|---|---|
| 1 | Real GPU budget: Apple `recommendedMaxWorkingSetSize` (2/3 RAM < 36 GiB, else 3/4) less a 2 GiB reserve under 32 GiB; OS-detected VRAM on discrete GPUs, not wgpu `max_buffer_size` (a per-buffer limit: Metal `maxBufferLength`, 2 GiB on Mesa, `u64::MAX` on NVIDIA) | Strata `arena_budget.h`, LocalMaxxer `hw/gpu.rs`, llama.cpp `ggml-metal-device.m` | `commands.rs` `build_desktop_tiered_budget`, `device.rs` `named_vram_bytes`, `backend.rs` load | DONE (Metal formula + OS-detected VRAM); OPEN: `VK_EXT_memory_budget` / DXGI live budget, OOM shrink-and-retry |
| 2 | Expert paging I/O: no `MADV_SEQUENTIAL` on random expert reads; `WILLNEED` read-ahead of every missed expert before copying | llama.cpp `llama-mmap.cpp`, LocalMaxxer `posix.rs` | `tllm-gguf` `Advice::Normal` + `Gguf::prefetch`; `gpu_decode.rs` `arena_route` | DONE; OPEN: parallel `pread` I/O threads with `F_NOCACHE` (Strata `stream.cpp`), RAM-sized copy cache |
| 3 | Dynamic VRAM expert arena: slots whose owner follows use (LRU), missed experts copied into the least recently used slot and run on the GPU; CPU only when every slot is needed in the same step | Strata `stream.h` / `moe.metal` `smap`, LocalMaxxer `gmodel.rs` `trade` | `gpu_decode.rs` `ExpertSlots`, `MoeCache`, `arena_route` (both the standard and the Inkling-2 graph) | DONE (host-side remap at the split readback); OPEN: decayed-count policy with hysteresis, persisted usage profile |
| 4 | Next-layer expert prediction + read-ahead | Strata `expert_source.cpp` `ahead()` | `expert_arena.rs`, `expert_predict.rs` (multi-layer, see "Expert prediction") | DONE |
| 5 | Overlap CPU cold experts with GPU hot experts | colibri `docs/metal.md`, LocalMaxxer relay | split layer is serial | OPEN |
| 6 | Subgroup multi-row decode matvec (`subgroupAdd`, 2-4 rows per subgroup, no barrier tree) | llama.cpp `mul_mv.metal`, `mul_mat_vec_base.glsl`; Strata `gemv.metal` | `shaders.rs` 1 row / 64-thread WG + 7 barriers | OPEN |
| 7 | Cache-biased routing (opt-in, lossy) | LocalMaxxer `model.rs` `route_biased` | none | OPEN |
| 8 | Host overhead: cached bind groups, GPU argmax/top-k instead of full-vocab readback, skip per-token KV mirror | Strata `sample.metal`, llama.cpp `argmax.comp` | per-dispatch bind group, full logits readback | OPEN |
| 9 | No silent fallbacks: engine report (device, GPU/RAM/SSD bytes, decode path, why the GPU graph is off, expert hit rate) in `/v1/tuerillm/status` and the TUI monitor; a failed per-op self-check no longer disables the resident graph | Strata report, LocalMaxxer load line | `tllm-core` `engine::set_engine_report`, `backend.rs` `publish_report`, `screen/monitor.rs` | DONE |
| 10 | Apple no-copy `MTLBuffer` over mmap + residency set / `mlock` | colibri `backend_metal.mm`, llama.cpp `ggml_metal_buffer_map` | copy upload | OPEN |
| - | GPU kernels for Q2_K / Q3_K (dense tensors in these types turn the whole GPU graph off) | llama.cpp `kernel_mul_mv_q{2,3}_K_f32` | none | OPEN |

## Expert prediction (2026-12-29)

Goal: when a MoE model does not fit VRAM, which experts sit in VRAM / RAM before a layer runs decides speed (every
miss is a PCIe copy or an SSD read). This section compares what the references do, what we had, and what the
`expert_trace` harness measured on real routing.

### What the references do

Read from source in `/tmp/refs` (Strata, LocalMaxxer) and from the papers (not re-run here; numbers in the papers are
theirs, on their models).

| System | Prediction | Residency / prefetch policy | Source |
|---|---|---|---|
| **Strata** | Layer `l+1`'s router applied to layer `l`'s FFN input (`ExpertStream::ahead()`); top `pre_k` (about 1.5 x top_k) experts, each with a confidence | Read-ahead workers with a per-window byte budget that shrinks x0.7 / grows x1.1 on the used-share of what was read ahead; each job carries a layer-clock deadline and is dropped if late; confidence bar rises with queue fill | `engine/src/core/expert_source.cpp` `warm_scored`, `io_window_tick`, `io_budget_now` |
| **LocalMaxxer** | None (no lookahead). Residency only: decayed use counts (`0.995` per token), top candidates swapped in when `count > victim * times + plus` (`times` 1.5, hysteresis) | `maintain_n` / `trade(sure, most, ...)`; opt-in lossy cache-biased routing `route_biased` (adds a bonus to resident experts) | `engine/src/gmodel.rs:2361-2425`, `engine/src/model.rs:453` |
| **Pre-gated MoE** (Hwang et al., ISCA 2024) | Architecture change: block `l`'s gate chooses block `l+1`'s experts, so migration overlaps compute exactly | Needs retraining; cannot be applied to an existing GGUF. Its lesson that survives: the routing for a later layer is already knowable one layer earlier | paper |
| **ProMoE** (Song et al., 2024) | Learned per-layer predictors on hidden states, predicting `stride` layers ahead; chunked, pipelined GPU/CPU loads | Stride prefetch; the predictor is trained per model (offline), which we do not have for arbitrary GGUFs | paper |
| **AdapMoE** (Zhong et al., ICCAD 2024) | Next-layer gate on the current hidden state (same as Strata) plus sensitivity-based adaptive gating (skip low-impact experts) | Adaptive prefetch width by prediction confidence, DP cache allocation across layers by hit rate | paper |
| **HOBBIT** (Tang et al., 2024) | Next-layer gate; token-level load of low-precision experts for non-critical picks | Sequence-level multi-signal cache (LRU + LFU + recency of high-precision use) | paper |
| **MoE-Infinity** (Xue et al., 2024) | Request-level activation tracing: an expert-activation matrix per request, matched to earlier traces | Prefetch/cache priority by activation ratio, per request; works with batch 1 | paper |
| **fMoE / ExpertFlow** (Yu et al. 2025; He et al. 2024) | Trajectory (earlier layers' routing) and semantic (prompt embedding) similarity to stored "expert maps", multi-layer lookahead | Prefetch width follows map confidence | papers |
| **llama.cpp** | None. Static `--n-cpu-moe` / `-ot` tensor placement; mmap page cache does the rest | OS LRU | `ggml`/`llama-mmap.cpp` |
| **ktransformers** | None for decode: hot experts pinned by offline profile, the rest run on CPU (AMX/AVX512), never moved | Static | repo docs |
| **PowerInfer / PowerInfer-2** | Offline-profiled neuron hotness plus small online predictors (dense FFN neurons, not routed experts); PowerInfer-2 overlaps SSD reads with compute via neuron clusters | Static hot set plus I/O pipeline | papers |

Techniques that need training (Pre-gated MoE, ProMoE's predictors) are out; the rest share three ingredients that we
can port without any model-specific training: (1) apply a *later* layer's own router to the *current* residual
(Strata, AdapMoE, HOBBIT, and the Pre-gated/ProMoE observation that the residual changes slowly), (2) per-request
history (MoE-Infinity activation matrices, LocalMaxxer decayed counts) and cross-layer trajectory (fMoE/ExpertFlow),
(3) confidence-driven prefetch width (AdapMoE, Strata's `conf` and byte budget).

### What we had (before this change)

`expert_arena.rs` copied Strata's `ahead()` shape and LocalMaxxer's slot policy: only layer `il+1` was predicted, only
if it was itself a split MoE layer (so hybrid models such as Nemotron-H, Inkling-2 and LFM2 with dense layers got no
prediction at certain layers), always from the current layer's already-normed FFN input, a fixed `1.5 x top_k` set,
a single layer of lead (too little to hide an SSD read), decode-sized steps only, fixed caps.

### Harness (`crates/tllm-wgpu/examples/expert_trace.rs`)

`capture` runs a real GGUF on the CPU reference path (decode-shaped, one token per step) over six diverse prompts
(code, chat, math, long prose, JSON, translation; ChatML template, greedy) and records per token and MoE layer the
true top-k plus, for each lead 1..4 MoE layers ahead, the top 3 x top_k gate candidates of the future layer when its
router is applied to (a) the current normed FFN input (what Strata does) and (b) the current residual passed through
the target layer's own pre-FFN norm. `replay` runs candidate predictors over that trace through the production
`ExpertSlots` slot policy and `ExpertPredictor` (same code as the engine), and a simple RAM tier (50% of experts per
layer, LRU) with an SSD model: a read-ahead hides the read only if it was issued at least 2 layers earlier
(`>=2` column; `>=1` assumes one layer is enough). `pareto` sweeps slot-policy knobs, `tune` grids the prior weights.

Models (real, CPU reference path, decode and 16-token prefill chunks):
Qwen3-30B-A3B IQ2_XS (48 MoE layers, 128 experts, top-8, 798 tokens) and LFM2-8B-A1B Q4_K_M (22 MoE layers of 24,
32 experts, top-4, sigmoid gate with selection bias, 1153 tokens). Traces: `/tmp/moe-traces/*.trace` (not committed).
Slot budget = VRAM slots per layer as a fraction of experts (the rest run on the CPU or are copied in).

### Results (decode, 25% VRAM slots per layer)

"recall" = share of the truly routed experts that were in the staged set (d = MoE layers of lead); "sel" = staged
experts per layer and lead; "hit" = routed experts already in VRAM when the layer routes; "copies" = expert copies
into VRAM per token (sync + early); "SSD stalls" = routed non-VRAM experts per token that are neither RAM-cached nor
read ahead early enough (`>=2`: a read-ahead needs 2 layers of lead to hide an SSD read; `>=1`: one layer is enough);
"lead" = mean layers of lead of correct predictions.

| Model | Predictor | recall d=1 / 2 / 3 | sel | VRAM hit | copies/tok | SSD stalls/tok (>=2 / >=1) | lead |
|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | LocalMaxxer (counts) | - | 0 | 59.7% | 5.8 | 27.7 / 27.7 | - |
| | Strata (next layer, gate) | 96.5% / - / - | 12.0 | 61.2% | 6.9 | 32.2 / 3.9 | 1.0 |
| | oracle next layer (bound) | 100% / - / - | 8.0 | 61.4% | 6.2 | 26.8 / 1.6 | 1.0 |
| | **ours**, staging only (`EARLY_MARGIN=-1`) | 97.0 / 95.1 / 93.1% | 12.6 | 61.2% | 7.3 | **6.0 / 3.3** | 2.9 |
| | **ours** (default, + confidence VRAM copies) | 97.0 / 95.1 / 93.1% | 12.6 | **75.6%** | 36.0 | **6.0 / 3.4** | 2.9 |
| LFM2-8B-A1B | LocalMaxxer (counts) | - | 0 | 40.7% | 0.59 | 13.2 / 13.2 | - |
| | Strata (next layer, gate) | 85.2% / - / - | 6.0 | 41.4% | 0.72 | 16.5 / 4.1 | 1.0 |
| | oracle next layer (bound) | 100% / - / - | 4.0 | 41.6% | 0.62 | 13.4 / 1.0 | 1.0 |
| | **ours**, staging only (`EARLY_MARGIN=-1`) | 91.9 / 88.4 / 86.7% | 7.4 | 41.4% | 0.78 | **4.6 / 2.5** | 2.7 |
| | **ours** (default, + confidence VRAM copies) | 91.9 / 88.4 / 86.7% | 7.4 | **57.0%** | 7.4 | **4.8 / 2.7** | 2.7 |

At 50% slots: Qwen3 hit 86.6% (LocalMaxxer) / 88.4% (Strata) / 91.2% (ours), SSD stalls (>=2 / >=1) 18.3 / 18.3,
16.9 / 2.4, 3.5 / 2.0 per token; LFM2 hit 67.9% / 68.6% / 77.1%, stalls 8.5 / 8.5, 9.2 / 2.5, 2.7 / 1.6.
Prefill-shaped steps (16-token chunks, 25% slots): coverage of the chunk's expert union rises from 27-28% (Strata) to
69% (Qwen3) / 75% (LFM2), SSD stalls per chunk step (>=2) fall 493 -> 290 (Qwen3) and 151 -> 96 (LFM2).

What the data says (and what it does not):

1. **Next-layer gating is already near the ceiling for one layer of lead on a strong router** (Qwen3: 96.5% recall),
   so the win is not a better one-layer predictor but *lead time*. If one layer of lead hides an SSD read (`>=1`
   column), Strata is within 15% of ours on stalls on Qwen3 (3.9 vs 3.4) but 50% above on LFM2 (4.1 vs 2.7), whose gate is weaker. If
   it does not (`>=2`), Strata's late staging is worse than no prediction at all (32.2 vs 27.7 stalls/token on
   Qwen3, 16.5 vs 13.2 on LFM2: it pollutes the RAM tier), while predicting 3 MoE layers ahead keeps recall at 93%
   (Qwen3) / 87% (LFM2) and cuts stalls 3-5x vs counts-only.
2. **Residual through the target layer's own norm beats the normed FFN input** (Pre-gated MoE's observation) at every
   lead: recall d=1/2/3 96.8/94.0/91.1% vs 96.5/93.6/90.4% on Qwen3, 87.8/82.3/78.9% vs 85.2/78.7/75.2% on LFM2.
   Default is `resid` (`TLLM_EXPERT_PRED_SRC=xn` restores Strata's choice).
3. **Per-sequence frequency priors did not help** on either model (any weight lowered or left recall unchanged;
   default 0). **Cross-layer co-activation** did, at equal staged size (1.5 x top_k): recall d=1/2/3 87.8/82.3/78.9% ->
   88.6/84.0/81.6% on LFM2, 96.8/94.0/91.1% -> 96.9/94.4/91.8% on Qwen3, so it is on with a small weight that grows
   with the lead (`w_co` 0.05 / 0.10 / 0.15 / 0.20, grid-tuned with `expert_trace tune`; small sample, six prompts per model).
   Confidence-sized staging (`tau` 0.7, between top_k and 2 x top_k) spends 12.6 / 7.4 experts on average and
   covers 95.9% / 90.6% of the routed experts.
4. **The VRAM hit rate is bounded by the slot policy, not by the predictor**: even an oracle for the next layer moves
   the hit rate by under 2 points under the existing count-credit admission (61.4% vs 59.7% on Qwen3). A VRAM copy
   competes with the CPU running the expert from RAM, so it only pays when the expert is likely to be used now. New
   admission rule (expected benefit): an early copy takes the coldest unpredicted slot when its predicted use
   probability exceeds that slot owner's decayed per-token use rate by `TLLM_EXPERT_EARLY_MARGIN` (default 0.5; a
   negative value restores the count-credit rule; 1.0 never copies early, i.e. LocalMaxxer's hit rate with the SSD
   gains kept). Against sweeps of the counts-only policy (decay 0.98..0.999, hysteresis 1.0..2.5; `expert_trace
   pareto`) it is 3-4 points higher at equal copies per token (Qwen3 at about 15 copies/token: 68-69% vs about 65%;
   at about 20: 71% vs about 67%) and reaches hit rates counts-only does not (Qwen3: 75.6% at 36 copies/token, about
   80% at 40-60 with margin 0.25; LFM2: 63% at 8 copies/token vs counts-only's best 52% at 4.8). The extra copies are
   PCIe traffic (36 copies x 2.6 MB is about 90 MB per token on Qwen3 IQ2_XS): whether that beats running the
   experts on the CPU depends on the link. It is a knob; this is not a measured end-to-end speed-up (no GPU was used).

Not measured here: end-to-end tokens/s (needs a GPU), Nemotron-H / Inkling-2 interleaved layouts (no such model fits
the disk budget; the lookahead skips non-MoE layers by construction and is unit tested), a real NVMe latency model,
and the `xn` vs `resid` choice on Inkling-2's depth-mixed residual (it uses the same default).

### What was implemented

- `expert_predict.rs` (new): `ExpertPredictor` (online per-sequence frequency and cross-layer co-activation tables,
  gate fusion, confidence budget), `PredictParams` (env knobs below). Unit tested.
- `expert_arena.rs`: `MoeCache` now owns the predictor over split layers; `lookahead()` lists the next split layers
  (leads count split layers, so dense / Mamba / attention layers between are skipped); `arena_route` feeds routing to
  the predictor; `arena_ahead_plan` fuses GPU gate candidates, starts `madvise` read-ahead for every lead, and plans
  VRAM copies for leads <= `TLLM_EXPERT_VRAM_LEAD` (default 2) with `ExpertSlots::plan_ahead_conf`; `SlotPolicy`
  makes decay / hysteresis tunable. New stats in `ExpertArenaStats`.
- `gpu_decode.rs`, `gpu_inkling.rs`: at a split layer's existing readback, apply up to 3 later split layers' routers
  to the residual (rmsnorm with the target's `ffn_norm`, router matvec, route kernel returning raw top 3 x top_k gate
  probabilities); no extra host sync. Prefill chunks predict from their first 32 rows.
- `backend.rs`: engine report `expert_cache` gains `routings`, `routings_predicted`, `pred_covered`, `pred_lead_sum`,
  `pred_far`, `pred_recall`, `pred_mean_lead`.
- `cpu.rs`: trace hooks (`set_moe_trace`, `take_moe_trace`, `moe_router_scores`, `moe_ffn_norm`,
  `moe_layer_shapes`), and a fix found while capturing: LiquidAI LFM2 GGUFs name the final norm `token_embd_norm`
  (llama.cpp `tok_norm`); it was applied to the input embeddings instead, so real LFM2 models echoed the last token.

Knobs: `TLLM_EXPERT_PREFETCH` (0 = off; n caps staged experts per row at n), `TLLM_EXPERT_PREFETCH_LOADS` (early
copies per layer, default 4), `TLLM_EXPERT_LOOKAHEAD` (split layers ahead, default 3, 1 = Strata), `TLLM_EXPERT_VRAM_LEAD`
(default 2), `TLLM_EXPERT_TAU` (default 0.7), `TLLM_EXPERT_EARLY_MARGIN` (default 0.5, negative = count-credit rule),
`TLLM_EXPERT_PRED_SRC` (`resid` default, `xn`).

Reproduce: `expert_trace capture model.gguf out.trace 70 chatml`, then `expert_trace replay out.trace 0.25,0.5` (add `16`
for prefill chunks), `expert_trace pareto out.trace 0.25`, `expert_trace tune out.trace 0.25`.

## Developer switches

`TLLM_WGPU_ALLOW_SOFTWARE=1` (accept llvmpipe/lavapipe adapters), `TLLM_WGPU_VRAM_GIB=<n>` (override estimated VRAM),
`TLLM_WGPU_NO_SELFCHECK=1`, `TLLM_WGPU_NO_RESIDENT_DECODE=1`, `TLLM_WGPU_DEBUG=1`.

Probe with speculative decoding on Metal/Vulkan/DX12/CPU:
- Neural draft (DFlash-2 or small draft GGUF):
  `PROBE_DRAFT=/path/to/draft.gguf cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" 64 40 gpu`
- Zero-VRAM n-gram speculation:
  `PROBE_SPEC=ngram cargo run --release -p tllm-wgpu --example probe -- model.gguf "prompt" 64 40 gpu`
