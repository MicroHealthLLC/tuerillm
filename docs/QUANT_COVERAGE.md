# Quantization coverage matrix

Two sections: **Server (`tllm-cuda`)** and **Desktop** (written by the desktop agent; merge, do not overwrite).

<!-- BEGIN SERVER SECTION (tllm-cuda) -->
## Server (`tllm-cuda`)

Status of this section: static audit of the code at the commit that introduced it (`quant.rs`, `ptx.rs::gemm_gguf`,
`moe.rs`, `tllm-kernels`, every backend's weight loader). Kernel speed numbers are **not yet measured** (see
"Step 3 status"). "Native" = the weight stays in its compressed format on device and an in-register dequant kernel reads it.
"Requant" = converted at load to another compressed type (never BF16). "Dequant-BF16" = expanded to 16/32-bit (VRAM blowup).

### A. Dense kernels per GGUF type (shared by every backend that loads through `QuantWeight`)

| GGUF type | Loads (before) | Loads (after) | Decode GEMV (m=1) | Prefill GEMM (m>1) | Grouped MoE |
|---|---|---|---|---|---|
| Q8_0 | yes | yes | native dp4a (`gemv_q8_0_v4`) | native W8A8 int8 tensor cores | native grouped (`moe.rs`, frag layout) |
| MXFP4 | yes | yes | native dp4a (`gemv_mxfp4_v4`) | native W8A8 (FP4 LUT -> int8) | native grouped |
| Q5_0 | yes | yes | native dp4a | tiled mma, in-register dequant | native (frag only, `moe.rs`) |
| Q4_0 | yes | yes | native dp4a | tiled mma, in-register dequant | per-expert generic path |
| Q4_K | yes | yes | native dp4a | `gemm_pipe` (per-matrix BF16 scratch + cp.async GEMM) else tiled mma | per-expert generic path |
| Q6_K | yes | yes | native dp4a | `gemm_pipe` (as Q4_K) | per-expert generic path |
| Q5_K | yes | yes | native dp4a | tiled mma | native grouped in `inkling.rs` only |
| NVFP4 | yes | yes | generic in-register GEMV (`gemv_gguf`, ~2.5x slower than Q8_0 on Dory2) | tiled mma | native grouped in `inkling.rs` only |
| Q4_1, Q5_1, IQ4_NL, IQ4_XS, Q3_K, Q2_K, TQ1_0, TQ2_0 | yes | yes | generic in-register GEMV (`gemv_gguf`, one thread per element decode; slow, not tuned) | tiled mma / `gemm_gguf_b8`, in-register dequant | per-expert generic path |
| FP8 E4M3 (GGUF) | yes | yes | generic GEMV | tiled mma | per-expert generic path |
| IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M | **ERROR** (`does not have a GPU kernel yet`) in universal/gemma/glimmer/nemochonk/qwen4 dense; requant->Q8_0 only in inkling | yes, **requant -> Q8_0** at load (this change) | Q8_0 kernel | Q8_0 kernel | Q8_0 kernel (3-4x VRAM of the native 2-3 bit file; flagged below) |
| Q1_0 | **ERROR** (except inkling: Q8_0) | yes, requant -> Q8_0 | Q8_0 kernel | Q8_0 kernel | Q8_0 kernel |
| Q2_0 | **ERROR** (inkling: Q8_0; qwen4 experts: native raw bytes) | yes, requant -> Q8_0 | Q8_0 kernel | Q8_0 kernel | Q8_0 kernel (qwen4 keeps native expert kernel) |

**Update (native `mmvq` port, `tllm-kernels/src/kernels/mmvq.rs`):** IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S, Q1_0, Q2_0
(`has_gpu_kernel` is now true, no Q8_0 requant), Q4_1, Q5_1, IQ4_NL, IQ4_XS, Q2_K, Q3_K, TQ1_0, TQ2_0, NVFP4 and Q4_0/Q5_0/Q4_K/Q5_K/Q6_K
decode through one dp4a GEMV (`mmvq_<type>_m{1,2,4,8}`, port of llama.cpp `mmvq.cu`/`vecdotq.cuh`) plus FP8 E4M3 `gemv_fp8_e4m3_f32`. 4090D, m=1,
160 MB of weights: 950-962 GB/s for Q4_0..Q6_K, Q4_1, Q5_1, IQ4_*, Q3_K, Q2_K, TQ2_0, NVFP4, IQ3_*, Q2_0; 716-849 for IQ2_*, IQ1_*, Q1_0;
TQ1_0 589 and FP8 530. m=8 is decode-bound (loses to llama.cpp by 1.5-3x on IQ2/IQ1/Q2_K). Qwen4/Inkling expert kernels
use the same warp dot (`dot_row_warp`), `dory2` can keep quantized GGUF types native (opt-in `TLLM_D2_NATIVE=1`; default still Q8_0 because greedy output differed on 1 of 4 prompts). Legacy types (Q4_0/Q5_0/Q4_K/Q5_K/Q6_K) keep their older kernels by default; mmvq for them is opt-in `TLLM_MMVQ_LEGACY=1` (957-959 GB/s vs 655-787) pending explanation of a greedy divergence on Qwen3-Coder UD-Q4_K_XL (identical on Gemma-4 Q4_K_M).
Still open: native prefill GEMM (mmq-style) and grouped (per-expert-batched) prefill MoE for K/IQ types; NemoChonk `GroupedMoe`
(`mmvq_ids_*` exist, unwired); `expert_cache.rs` untested with the new types. Sections below describe the state before this update.

Grouped-MoE caveat: `GroupedMoe::supports` only accepts Q8_0/MXFP4 (Q5_0 with frag layout), so MoE layers stored in
any other type use per-expert dense launches (host sync, no CUDA graph). Not a load failure; a speed gap.

### B. Backend-specific behaviour

| Backend | Loads quantized GGUF | Unsupported/odd types | CUDA graphs | TP | Notes |
|---|---|---|---|---|---|
| `universal.rs` | all in A (via `QuantWeight`) | IQ1/2/3, Q1_0, Q2_0 now requant->Q8_0 | none (eager) | none (single GPU) | HF safetensors: not supported |
| `gemma.rs` | all in A | same | yes (decode buckets) | single GPU | embeddings dequantized per row on host (PLE tables), fine |
| `glimmer.rs` | all in A | same | none | single GPU | |
| `glimmer_tp.rs` (Ripple-65B always here) | all in A | same | yes (needs spin events when world>1) | yes (col/row shard; K-quant row shards via `window_mask`, others via Q8_0 requant) | |
| `inkling.rs` | all in A | IQ/Q1_0/Q2_0 -> Q8_0 (was already there); NVFP4/Q5_K/Q8_0 native grouped MoE | partial | yes | HF safetensors: BF16/F16/F32 only, ISQ->Q8_0 |
| `nemochonk.rs` | all in A | same (was error) | yes (`nc_graph`) | yes | MoE: w8a8 grouped for Q8_0/MXFP4 only |
| `nemotron_h.rs` | all in A | no-kernel types: Q8_0 (was F32 when `keep_native`: VRAM blowup, fixed) | yes | yes | HF safetensors BF16/F16/F32 only |
| `dory2.rs` | GGUF any type that `ops::dequant_gguf_row` supports, then **host-dequant -> Q8_0** (NVFP4 stays native unless `TLLM_D2_NVFP4_Q8=1`) | every quant is requantized to Q8_0: VRAM = 8.5 bpw regardless of file (K/IQ files grow) | yes | single GPU | HF safetensors BF16 only |
| `qwen4.rs` | all in A (`upload_native`) | Q2_0 stays raw for expert kernels | yes | single GPU | |

### C. HF safetensors quantization formats (all backends)

`tllm_core::safetensors` can read dtypes F32/F16/BF16/F8_E4M3/I8/U8/Bool and dequantizes F8 to f32 on the host. No backend parses
`quantization_config` (compressed-tensors, GPTQ, AWQ, modelopt) or the packed `qweight/qzeros/scales`, `weight_scale`,
`weight_packed`, `input_scale`, `weight_block_size` tensors. Only dory2 / nemotron_h / inkling open HF directories at all and
they accept only BF16/F16/F32 weights (BF16 -> Q8_0 "ISQ" works there). Everything below is therefore a **gap** (load error or
missing tensor name) on every backend.

| HF format | Loads | Kernel (decode / prefill / MoE) | Graphs / TP | Status |
|---|---|---|---|---|
| FP8 E4M3 per-tensor / per-channel / block-128 (compressed-tensors, native `quantization_config`) | no (scale tensors ignored; if the weights alone are read they are wrong without the scale) | W8A16 (sm_86) / native FP8 (sm_89+) missing; only a GGUF-FP8 generic GEMV exists | n/a | GAP |
| NVFP4 / MXFP4 (modelopt, compressed-tensors) | no (GGUF NVFP4/MXFP4 only) | GGUF-layout MXFP4/NVFP4 kernels exist; HF layout (`weight_packed` u8 + FP8 block scales + global scale) needs a repack at load into those formats | n/a | GAP (cheap: repack to GGUF NVFP4/MXFP4) |
| INT8 W8A8 (compressed-tensors, SmoothQuant) | no | Q8_0 W8A8 IMMA path exists; HF layout is per-channel int8 + per-token dynamic act. scale; load could repack to Q8_0 | n/a | GAP |
| INT4/INT8 weight-only GPTQ / AWQ / pack-quantized | no | no Marlin-GPTQ/AWQ kernel (`gemm_gguf_mma` is GGUF-format only) | n/a | GAP |
| BF16 -> ISQ | yes in dory2/nemotron_h/inkling (Q8_0); GGUF-BF16 -> Q8_0/Q4_K/Q4_0 via `--isq` everywhere else | native | per backend as in B | OK |

### D. Gaps found (priority order) and what this change closes

1. **IQ1/IQ2/IQ3 + Q1_0 + Q2_0 GGUFs refused to load** in universal, gemma, glimmer(_tp), nemochonk, qwen4 dense, expert_cache -> **fixed for all `QuantWeight` callers** (`QuantWeight::from_raw_slice`, `PreQuantizedHost::from_raw_slice`): requant to Q8_0 on load. Unit test `quant::tests::no_kernel_types_requant_to_q8_0_matches_cpu_dequant` (host reference). Still open: a native IQ-grid dequant kernel to avoid the 3-4x VRAM growth (needs the `iq*_grid` tables in `tllm-kernels`).
2. `nemotron_h::upload_weight` expanded no-kernel types to **F32** -> now Q8_0.
3. All HF quantized checkpoints (section C): no loader, no kernels.
4. Generic `gemv_gguf` for Q4_1/Q5_1/IQ4_NL/IQ4_XS/Q3_K/Q2_K/TQ/NVFP4/FP8: native but untuned (needs per-type dp4a GEMV like Q4_K).
5. Grouped MoE only for Q8_0/MXFP4 (+Q5_0 frag; Q5_K/NVFP4 in inkling): K-quant MoE (Q4_K/Q6_K/Q3_K/Q2_K, IQ4_XS) takes the per-expert path.
6. `expert_cache.rs` (host-resident experts) still bails on no-kernel types.
7. dory2 requantizes every file type to Q8_0 (VRAM growth for 4-bit files).

### Step 3 status (speed)

Not measured in this change. Requires on llmnode1 (GPU 1 via `~/gpu-4090d.sh 1`, window ends 10:45 UTC) a user-local CUDA
toolkit for llama.cpp `test-backend-ops perf`, which is not installed (`~/cuda` absent, no system toolkit), plus a
vLLM install. `~/tllm-marlin` on llmnode1 is only a Dec-27 snapshot of this repository (no git metadata); its only Marlin-related
code is `moe_marlin.rs`, which is not present in current main, and no GPTQ/AWQ/FP8 Marlin kernels.
<!-- END SERVER SECTION (tllm-cuda) -->

<!-- BEGIN DESKTOP SECTION (tllm-wgpu, Vulkan/Metal) -->
## Desktop (`tllm-wgpu`)

Desktop is GPU-only: a type that lacks a kernel makes the tensor (and for the resident graphs the whole model) fall
back to the CPU, which is a bug. Desktop loads **GGUF only** (no safetensors loader in `tllm-wgpu`), so FP8 means GGUF
`FP8E4M3` (id 43) and int8 means Q8_0 / Q8_K; HF W8A8 / compressed-tensors checkpoints are not loadable on desktop.
All GPU rows are verified against `tllm_core::ops::dequant_gguf_row` on lavapipe (tree and subgroup kernels):
`kquant_dense_matmul_matches_cpu_tree_and_subgroup` (matvec for 1..5 rows + GEMM for 8/17 rows),
`kquant_mul_mat_id_matches_cpu_dequant_dot_tree_and_subgroup`, `every_desktop_quant_has_matvec_gemm_and_mul_mat_id`.

Columns: CPU = `ops::dequant_*`; MV = decode matvec (tree + subgroup); GEMM = tiled prefill GEMM; MoE-d / MoE-p =
grouped `mul_mat_id` for decode / prefill (the grouped kernel serves both: up to 4 rows share one expert-weight read;
there is no separate tiled MoE GEMM, see Open gaps); Graph = passes the resident-graph gates (`check_kquant_align`,
`has_wgsl_matvec_for`) so `gpu_decode` / `gpu_inkling` / `gpu_qwen4` / nemh / Dory2 / MiMo keep the model on the GPU.
Format: before -> after.

| Type | CPU | MV | GEMM | MoE-d / MoE-p | Graph |
|---|---|---|---|---|---|
| Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, NVFP4 | ok | ok | ok | ok | ok (unchanged) |
| Q5_0, Q5_1, Q4_0, Q4_1 | ok | ok | none -> **ok** | ok (tree only for Q4_1/Q5_0/Q5_1) -> **ok, subgroup added** | ok |
| IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M | ok | ok | none -> **ok** | ok | ok |
| MXFP4, Q2_0 | ok | ok | none -> **ok** | ok | ok |
| Q8_K | ok | none -> **ok** | none -> **ok** | none -> **ok** | refused -> **ok** |
| TQ1_0, TQ2_0 | ok | none -> **ok** | none -> **ok** | none -> **ok** | refused -> **ok** |
| Q1_0 | ok | none -> **ok** | none -> **ok** | none -> **ok** | refused -> **ok** |
| FP8 E4M3 (GGUF) | ok | none -> **ok** | none -> **ok** | none -> **ok** | refused -> **ok** |
| int8 (HF W8A8) / FP8 safetensors | n/a | not loadable on desktop | | | |

Implementation: `kquant_shaders.rs` (`QKind::{Q8K,TQ1_0,TQ2_0,Q1_0,FP8}` item kernels shared by matvec, grouped
mul_mat_id, fused GLU and the Dory small-matvec), `gemm_shaders.rs` (20 types, in-tile dequant, lazily compiled on the
first prefill that needs the type), `shaders::XQ_TYPES` / `moe_shaders::xq` pipeline tables.

### Open gaps
- Grouped MoE prefill is the 4-rows-per-expert-read matvec, not a tiled GEMM (llama.cpp `mul_mm_id`). Correct and
  on-GPU, but weight traffic is `rows/4`x a real GEMM for large prompts.
- A (rare) FP8 NaN encoding (0x7f / 0xff) decodes as +-480 on the GPU, NaN on the CPU.

### Desktop speed (RTX 4090D, GPU 7, driver 615.71.09, 1008 GB/s peak, subgroup matvec, 1 activation row)
Measured with `cargo run --release -p tllm-wgpu --example quant_bench` (rotating weight buffers). "DRAM" = 8 x 64 MiB
matrices (n_in=4096); "L2" = one 4096x14336 matrix (`QB_NOUT=4096 QB_BUFS=1`, 72 MB L2, matches llama.cpp's
`test-backend-ops` shape, derived GB/s = weight bytes / time). llama.cpp = Vulkan `test-backend-ops -o MUL_MAT perf`
m=4096 k=14336 n=1 (L2-resident). The A5000 run did not complete (GPU 3 queue held by other jobs); only the early
pre-optimisation A5000 numbers exist and are not reproduced here.

| type | ours DRAM | ours L2 | llama.cpp (L2) |
|---|---|---|---|
| Q8_0 | 934 | 2631 | 2316 |
| Q8_K | 734 | 1582 | n/a |
| Q6_K | 843 | 1200 | 2030 |
| Q5_K | 899 | 1190 | 2000 |
| Q5_0 / Q5_1 | 916 / 939 | 1303 / 2031 | n/a |
| Q4_K | 940 | 1638 | 1970 |
| Q4_0 / Q4_1 | 922 / 923 | 1373 / 1769 | 2330 / n/a |
| IQ4_XS / IQ4_NL | 521 / 540 | 478 / 510 | 1370 / n/a |
| Q3_K | 647 | 561 | 1000 |
| IQ3_S / IQ3_XXS | 784 / 588 | 701 / 483 | 792 / 997 |
| Q2_K | 774 | 701 | 1560 |
| IQ2_S / IQ2_XS / IQ2_XXS | 307 / 437 / 431 | 318 / 344 / 338 | 756 / 820 / 736 |
| IQ1_S / IQ1_M | 264 / 305 | 203 / 240 | 231 / 287 |
| TQ1_0 / TQ2_0 | 202 / 520 | 167 / 452 | 347 / 800 |
| Q1_0 / Q2_0 | 464 / 854 | 326 / 690 | 550 / ~1130 |
| MXFP4 / NVFP4 | 820 / 816 | 691 / 764 | 1180 / 750 |
| FP8 E4M3 | 920 | 1494 | 3000 |

DRAM-bound (>=80% of 1008 GB/s) now: Q8_0, Q5_x, Q4_0/1, Q4_K, Q5_K, FP8. Prefill GEMM is ~15 TFLOPS for every type
(fp32 shared-memory SGEMM); llama.cpp's cooperative-matrix path reaches 120-167 TFLOPS, which wgpu 24 cannot express.
A 128x128 / 8x8-register-tile variant was tried: 22 TFLOPS (1.5x), not adopted. Not at llama.cpp parity: decode of the
L2-resident i-quants/K-quants (Q6_K, Q2_K, Q3_K, IQ4_*, IQ2_*, TQ*, FP8) and all prefill GEMMs. IQ1_S/IQ1_M/IQ3_S/NVFP4
are at or near parity.

Why each change helped:
- i-quant grids/LUTs as `var<workgroup>` filled once per workgroup: naga copies a module-level `const` array into
  per-invocation private memory on dynamic indexing; moving it to workgroup memory removed that (IQ2/IQ3 +40-7x,
  latency/ALU bound, independent of subgroup size).
- Lane-per-8-weights decode (IQ2_XXS/XS/S, IQ3_XXS, IQ1_S): in the 32-weight item mapping a subgroup's activation loads
  scatter over ~32 cache lines per instruction; letting consecutive lanes decode consecutive 8-weight slices makes weight
  and activation loads contiguous and loads x once for both rows (233->433, 251->441, 240->308, 341->558, 183->265
  GB/s). Latency/LSU bound, not DRAM bound. Not helpful for IQ1_M, Q6_K (neutral/worse). The Q2_K/Q3_K/Q4_K variants of
  this were superseded by the K-split 4-row kernels from the matvec-bandwidth branch (Q4_K 940, Q2_K 774, Q3_K 647).
- Matvec workgroup is 64 threads x 4 output rows; wave64 (AMD) degenerates to one subgroup with no workgroup reduction.
