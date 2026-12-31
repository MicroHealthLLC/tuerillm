# Ora GGUF models on the desktop wgpu backend

Three `oracomputing` repos are in the desktop catalog (`tllm-core/src/desktop.rs`). All file names and byte sizes below were read from the Hugging Face API (`/api/models/<repo>?blobs=true`); the tensor census was produced with HTTP range requests on the GGUF header only (no full downloads). Census script: header parser in this document's commit history (`/tmp/scripts/census.py` equivalent: read magic, kv, tensor infos).

## Files and downloads

| model | variant | files (exact) | download |
|---|---|---|---|
| Muse-Glimmer-1.5-30B | 2.5bpw | `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` 8,878,616,000 + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` 1,883,980,192 | 10.76 GB |
| Muse-Glimmer-1.5-30B | 3.1bpw | `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` 10,740,545,472 + drafter | 12.62 GB |
| Qwen4-35B-A3B | 2.6bpw | `...-2.6bpw-00001-of-00002.gguf` 11,868,602,656 + `...-2.6bpw-00002-of-00002.gguf` 11,520,258,240 (n-gram table) | 23.39 GB |
| Qwen4-35B-A3B | 3.5bpw | `...-3.5bpw-00001-of-00002.gguf` 15,487,172,896 + `...-3.5bpw-00002-of-00002.gguf` 11,520,258,240 | 27.01 GB |
| Inkling-2-Mini | 2.4bpw | `Inkling-2-Mini-Ora-2.4bpw.gguf` 7,764,270,688 + `dspark-Inkling-2-Mini-Q8_0.gguf` 404,128,384 | 8.17 GB |
| Inkling-2-Mini | 2.6bpw | `Inkling-2-Mini-Ora-2.6bpw.gguf` 8,449,059,776 + dspark | 8.85 GB |

Optional files not downloaded by desktop (the wgpu graphs have no vision path): `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,144), `mmproj-Inkling-2-Mini-BF16.gguf` (641,805,856). The two Qwen4 `-00002-of-00002` files have the same sha256 (`419b93856e79...`): the n-gram table is shared, but each variant ships its own copy under its own name, so pulling both variants downloads it twice.

Architectures: Glimmer `muse-glimmer` (dense, 52 layers, hidden 6656, ffn 19968, 32 q / 2 kv heads, SWA pattern), Qwen4 `qwen4exp` (41 layers, 256 experts top-8, hidden 2048, DeltaNet recurrent layers + indexer attention + hyper-connections + PLE n-gram layer), Inkling `inkling2_loop` (24 layers, 128 experts top-8, hidden 2304, loop layers 6..18 x3). Drafters are `general.architecture = dflash` (Glimmer: DFlash-2, 5 blocks, hidden 6656, block_size 16, 36x Q4_K + 13 BF16; Inkling dspark: 3 blocks, hidden 2304, block_size 8, `has_markov_context`, all Q8_0).

## Tensor-type census (tensor counts per type)

| file | bytes | F32 | BF16 | Q8_0 | Q6_K | Q5_K | Q4_K | IQ4_XS | IQ4_NL | IQ3_S | IQ3_XXS | IQ2_S | IQ2_XS | IQ2_XXS | IQ1_M | IQ1_S | Q2_0 | NVFP4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Glimmer 2.5bpw | 8,878,616,000 | 313 |  |  |  | 26 | 3 | 37 |  | 74 | 52 | 40 | 50 | 79 | 57 |  |  |  |
| Glimmer 3.1bpw | 10,740,545,472 | 313 |  |  | 4 | 36 | 22 | 58 |  | 132 | 59 | 61 | 31 | 15 |  |  |  |  |
| Qwen4 2.6bpw (shard 1) | 11,868,602,656 | 335 | 27 | 190 | 10 | 26 | 20 | 145 |  | 38 |  | 45 | 45 | 30 |  |  |  |  |
| Qwen4 3.5bpw (shard 1) | 15,487,172,896 | 335 | 28 | 198 | 45 | 135 | 17 | 33 |  | 45 | 31 | 38 | 6 |  |  |  |  |  |
| Inkling 2.4bpw | 7,764,270,688 | 479 | 32 | 85 | 26 | 16 | 14 | 2 |  |  | 3 |  | 3 | 18 |  | 3 | 23 | 1 |
| Inkling 2.6bpw | 8,449,059,776 | 485 | 32 | 85 | 26 | 16 | 14 | 2 |  |  | 3 | 3 |  | 18 | 3 |  | 17 | 7 |
| Qwen4 shard 2 (both variants, identical sha256) | 11,520,258,240 |  |  |  |  |  |  |  | 1 |  |  |  |  |  |  |  |  |  |
| Glimmer DFlash-2 drafter | 1,883,980,192 | 32 | 13 |  |  |  | 36 |  |  |  |  |  |  |  |  |  |  |  |
| Inkling dspark drafter | 404,128,384 | 27 |  | 31 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

`F32` are norms/biases/routers. Notes: Qwen4 shard 2 holds a single `IQ4_NL` tensor, the 160M-row n-gram (PLE) table. The Qwen4 file contains the MTP head: `blk.40.nextn.{eh_proj,enorm,hnorm,hc_head_*}` (Q4_K, `qwen4exp.nextn_predict_layers=1`), so MTP needs no extra download. Inkling `Q2_0`/`NVFP4` are the routed-expert down projections (`NVFP4` carries a per-bank `ffn_down_exps.scale` F32 tensor). Type ids: 40=NVFP4, 41=Q1_0, 42=Q2_0 (ggml.h).

### Glimmer 2.5bpw: quantized tensors by role

| tensor (layer index = N) | types |
|---|---|
| `token_embd.weight` | IQ3_XXS x1 |
| `blk.N.attn_q.weight` | IQ2_XXS x14, IQ3_XXS x14, IQ1_M x10, IQ2_S x7, IQ2_XS x7 |
| `blk.N.attn_k.weight` | IQ4_XS x20, IQ3_S x14, IQ3_XXS x12, IQ2_XS x4, IQ2_S x2 |
| `blk.N.attn_v.weight` | Q5_K x26, IQ4_XS x14, IQ3_S x9, Q4_K x3 |
| `blk.N.attn_output.weight` | IQ3_S x25, IQ2_XS x12, IQ2_XXS x5, IQ3_XXS x5, IQ4_XS x3, IQ2_S x2 |
| `blk.N.attn_gate.weight` | IQ1_M x24, IQ2_XXS x17, IQ2_XS x8, IQ2_S x3 |
| `blk.N.ffn_gate.weight` | IQ1_M x20, IQ2_S x19, IQ2_XS x7, IQ2_XXS x6 |
| `blk.N.ffn_up.weight` | IQ2_XXS x17, IQ3_XXS x12, IQ3_S x7, IQ2_S x7, IQ2_XS x6, IQ1_M x3 |
| `blk.N.ffn_down.weight` | IQ2_XXS x20, IQ3_S x19, IQ3_XXS x7, IQ2_XS x6 |
| `output.weight` | IQ3_XXS x1 |

### Glimmer 3.1bpw: quantized tensors by role

| tensor (layer index = N) | types |
|---|---|
| `token_embd.weight` | IQ3_XXS x1 |
| `blk.N.attn_q.weight` | IQ2_S x23, IQ3_XXS x19, IQ3_S x10 |
| `blk.N.attn_k.weight` | IQ3_S x18, Q4_K x17, IQ4_XS x11, Q5_K x6 |
| `blk.N.attn_v.weight` | Q5_K x30, IQ4_XS x13, Q4_K x5, Q6_K x4 |
| `blk.N.attn_output.weight` | IQ4_XS x28, IQ3_S x13, IQ3_XXS x11 |
| `blk.N.attn_gate.weight` | IQ2_S x24, IQ3_XXS x22, IQ3_S x6 |
| `blk.N.ffn_gate.weight` | IQ3_S x26, IQ2_XXS x13, IQ2_XS x7, IQ2_S x6 |
| `blk.N.ffn_up.weight` | IQ3_S x32, IQ2_XS x11, IQ2_S x7, IQ2_XXS x2 |
| `blk.N.ffn_down.weight` | IQ3_S x26, IQ2_XS x13, IQ3_XXS x6, IQ4_XS x6, IQ2_S x1 |
| `output.weight` | IQ3_S x1 |

### Qwen4 2.6bpw (shard 1): quantized tensors by role

| tensor (layer index = N) | types |
|---|---|
| `output.weight` | Q5_K x1 |
| `output_hc_down.weight` | BF16 x1 |
| `output_hc_up.weight` | BF16 x1 |
| `token_embd.weight` | Q4_K x1 |
| `blk.N.attn_qkv_gate.weight` | IQ4_XS x26, IQ3_S x4 |
| `blk.N.ffn_down_exps.weight` | IQ2_XS x20, IQ2_S x15, IQ2_XXS x5, Q4_K x1 |
| `blk.N.ffn_down_shexp.weight` | IQ4_XS x40, Q4_K x1 |
| `blk.N.ffn_gate_exps.weight` | IQ2_XXS x15, IQ2_S x15, IQ2_XS x10, Q4_K x1 |
| `blk.N.ffn_gate_shexp.weight` | IQ4_XS x30, IQ3_S x10, Q4_K x1 |
| `blk.N.ffn_up_exps.weight` | IQ2_XS x15, IQ2_S x15, IQ2_XXS x10, Q4_K x1 |
| `blk.N.ffn_up_shexp.weight` | IQ3_S x20, IQ4_XS x20, Q4_K x1 |
| `blk.N.hc_attn_down_inject.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.hc_attn_up.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.hc_ffn_down_inject.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.hc_ffn_up.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.ssm_beta_alpha.weight` | Q8_0 x30 |
| `blk.N.ssm_out.weight` | Q5_K x18, IQ4_XS x12 |
| `blk.N.ple_conv1d.weight` | BF16 x1 |
| `blk.N.ple_key.weight` | BF16 x1 |
| `blk.N.ple_value.weight` | BF16 x1 |
| `blk.N.attn_k.weight` | IQ4_XS x5, IQ3_S x3, Q4_K x3 |
| `blk.N.attn_output.weight` | Q5_K x7, IQ4_XS x3, Q4_K x1 |
| `blk.N.attn_q.weight` | IQ4_XS x9, IQ3_S x1, Q4_K x1 |
| `blk.N.attn_v.weight` | Q6_K x10, Q4_K x1 |
| `blk.N.indexer.k_proj.weight` | BF16 x11 |
| `blk.N.indexer.q_proj.weight` | BF16 x11 |
| `blk.N.nextn.eh_proj.weight` | Q4_K x1 |
| `blk.N.nextn.hc_head_down.weight` | Q4_K x1 |
| `blk.N.nextn.hc_head_up.weight` | Q4_K x1 |

### Qwen4 3.5bpw (shard 1): quantized tensors by role

| tensor (layer index = N) | types |
|---|---|
| `output.weight` | Q6_K x1 |
| `output_hc_down.weight` | BF16 x1 |
| `output_hc_up.weight` | BF16 x1 |
| `token_embd.weight` | BF16 x1 |
| `blk.N.attn_qkv_gate.weight` | Q5_K x16, IQ4_XS x14 |
| `blk.N.ffn_down_exps.weight` | IQ3_S x20, IQ3_XXS x16, IQ2_S x4, Q4_K x1 |
| `blk.N.ffn_down_shexp.weight` | Q6_K x24, Q5_K x16, Q4_K x1 |
| `blk.N.ffn_gate_exps.weight` | IQ2_S x15, IQ3_S x10, IQ3_XXS x10, IQ2_XS x5, Q4_K x1 |
| `blk.N.ffn_gate_shexp.weight` | Q5_K x39, Q6_K x1, Q4_K x1 |
| `blk.N.ffn_up_exps.weight` | IQ2_S x19, IQ3_S x15, IQ3_XXS x5, IQ2_XS x1, Q4_K x1 |
| `blk.N.ffn_up_shexp.weight` | Q5_K x25, IQ4_XS x15, Q4_K x1 |
| `blk.N.hc_attn_down_inject.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.hc_attn_up.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.hc_ffn_down_inject.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.hc_ffn_up.weight` | Q8_0 x40, Q4_K x1 |
| `blk.N.ssm_beta_alpha.weight` | Q8_0 x30 |
| `blk.N.ssm_out.weight` | Q5_K x26, Q6_K x4 |
| `blk.N.ple_conv1d.weight` | BF16 x1 |
| `blk.N.ple_key.weight` | BF16 x1 |
| `blk.N.ple_value.weight` | BF16 x1 |
| `blk.N.attn_k.weight` | Q6_K x9, Q5_K x1, Q4_K x1 |
| `blk.N.attn_output.weight` | Q5_K x6, Q6_K x4, Q4_K x1 |
| `blk.N.attn_q.weight` | Q5_K x6, IQ4_XS x4, Q4_K x1 |
| `blk.N.attn_v.weight` | Q8_0 x8, Q6_K x2, Q4_K x1 |
| `blk.N.indexer.k_proj.weight` | BF16 x11 |
| `blk.N.indexer.q_proj.weight` | BF16 x11 |
| `blk.N.nextn.eh_proj.weight` | Q4_K x1 |
| `blk.N.nextn.hc_head_down.weight` | Q4_K x1 |
| `blk.N.nextn.hc_head_up.weight` | Q4_K x1 |

### Inkling 2.4bpw: quantized tensors by role

| tensor (layer index = N) | types |
|---|---|
| `token_embd.weight` | IQ4_XS x1 |
| `blk.N.attn_sink_proj.weight` | BF16 x24 |
| `blk.N.attn_gate.weight` | Q8_0 x12, Q6_K x6, Q4_K x5, Q5_K x1 |
| `blk.N.attn_k.weight` | Q8_0 x15, Q6_K x3, Q5_K x3, Q4_K x3 |
| `blk.N.attn_output.weight` | Q8_0 x18, Q5_K x5, Q6_K x1 |
| `blk.N.attn_q.weight` | Q6_K x8, Q8_0 x8, Q4_K x3, IQ3_XXS x3, Q5_K x2 |
| `blk.N.attn_rel.weight` | Q8_0 x13, Q6_K x7, Q4_K x3, Q5_K x1 |
| `blk.N.attn_v.weight` | Q8_0 x19, Q5_K x4, Q6_K x1 |
| `blk.N.ffn_gate_up_exps.weight` | IQ2_XXS x18, IQ1_S x3, IQ2_XS x3 |
| `blk.N.ffn_down_exps.weight` | Q2_0 x23, NVFP4 x1 |
| `blk.N.attn_k_conv_proj.weight` | BF16 x4 |
| `blk.N.attn_v_conv_proj.weight` | BF16 x4 |
| `output.weight` | IQ4_XS x1 |

### Inkling 2.6bpw: quantized tensors by role

| tensor (layer index = N) | types |
|---|---|
| `token_embd.weight` | IQ4_XS x1 |
| `blk.N.attn_sink_proj.weight` | BF16 x24 |
| `blk.N.attn_gate.weight` | Q8_0 x12, Q6_K x6, Q4_K x5, Q5_K x1 |
| `blk.N.attn_k.weight` | Q8_0 x15, Q6_K x3, Q5_K x3, Q4_K x3 |
| `blk.N.attn_output.weight` | Q8_0 x18, Q5_K x5, Q6_K x1 |
| `blk.N.attn_q.weight` | Q6_K x8, Q8_0 x8, Q4_K x3, IQ3_XXS x3, Q5_K x2 |
| `blk.N.attn_rel.weight` | Q8_0 x13, Q6_K x7, Q4_K x3, Q5_K x1 |
| `blk.N.attn_v.weight` | Q8_0 x19, Q5_K x4, Q6_K x1 |
| `blk.N.ffn_gate_up_exps.weight` | IQ2_XXS x18, IQ1_M x3, IQ2_S x3 |
| `blk.N.ffn_down_exps.weight` | Q2_0 x17, NVFP4 x7 |
| `blk.N.attn_k_conv_proj.weight` | BF16 x4 |
| `blk.N.attn_v_conv_proj.weight` | BF16 x4 |
| `output.weight` | IQ4_XS x1 |

### Glimmer DFlash-2 drafter

| tensor | types |
|---|---|
| `selector_hidden.weight` | BF16 x1 |
| `selector_predecessor.weight` | BF16 x1 |
| `selector_successor.weight` | BF16 x1 |
| `fc.weight` | Q4_K x1 |
| `blk.N.attn_conv_proj.weight` | BF16 x5 |
| `blk.N.ffn_down.weight` | Q4_K x5 |
| `blk.N.ffn_gate.weight` | Q4_K x5 |
| `blk.N.ffn_up.weight` | Q4_K x5 |
| `blk.N.ffn_conv_proj.weight` | BF16 x5 |
| `blk.N.attn_k.weight` | Q4_K x5 |
| `blk.N.attn_output.weight` | Q4_K x5 |
| `blk.N.attn_q.weight` | Q4_K x5 |
| `blk.N.attn_v.weight` | Q4_K x5 |

### Inkling dspark drafter

| tensor | types |
|---|---|
| `joint_proj.weight` | Q8_0 x1 |
| `markov_w1.weight` | Q8_0 x1 |
| `markov_w2.weight` | Q8_0 x1 |
| `mask_embd.weight` | Q8_0 x1 |
| `blk.N.attn_k.weight` | Q8_0 x3 |
| `blk.N.attn_k_ctx.weight` | Q8_0 x3 |
| `blk.N.attn_output.weight` | Q8_0 x3 |
| `blk.N.attn_q.weight` | Q8_0 x3 |
| `blk.N.attn_v.weight` | Q8_0 x3 |
| `blk.N.attn_v_ctx.weight` | Q8_0 x3 |
| `blk.N.ffn_down.weight` | Q8_0 x3 |
| `blk.N.ffn_gate.weight` | Q8_0 x3 |
| `blk.N.ffn_up.weight` | Q8_0 x3 |

## Status and measurements (RTX 4090D, GPU 0 of llmnode1, Vulkan, 2026-12-31)

Kernel coverage: every type in the census (including IQ1_S/IQ1_M, IQ2_*, IQ3_*, IQ4_XS, Q2_0, NVFP4, Q4_K-Q6_K, Q8_0, BF16) has a GPU matvec, GEMM and (MoE) `mul_mat_id` kernel (contract test `every_desktop_quant_has_matvec_gemm_and_mul_mat_id`, added by the desktop-quant work). All three models load on the resident GPU graph (`resident graph true`) from the real Ora files.

Decode / pp512 (tok/s), `gen_bench` (TueriLLM) vs `llama-bench -ngl 999 -fa 1` (llama.cpp master 43f93ee, Vulkan, same GPU, same file, no drafter):

| model / variant | TueriLLM tg128 | TueriLLM pp512 | llama.cpp tg128 | llama.cpp pp512 |
|---|---|---|---|---|
| Glimmer 2.5bpw | 22.2 | 229 | 44.2 | 2114 (noisy) |
| Glimmer 3.1bpw | 23.2 | 227 | 42.6 | 1885 (noisy) |
| Qwen4 2.6bpw | 28.5 | 347 | 139.4 | 2409 |
| Qwen4 3.5bpw | 35.4 | 382 | 92.6 | 726 (noisy) |
| Inkling 2.4bpw | 40.8 | 288 | 88.1 | 2765 (noisy) |
| Inkling 2.6bpw | 40.9 | 209 | 86.4 | 4402 |

TueriLLM does not beat llama.cpp yet. Findings that explain the gap:
* Glimmer: before the workgroup-table fix the IQ matvecs ran at 5.9 tok/s (per-thread private grid arrays: IQ2_S 1.6 ms per FFN matvec). With tables in workgroup memory: 22-26 tok/s. Per-type effective bandwidth is still only 180-470 GB/s of ~1000 GB/s (IQ2_XXS worst at ~180, IQ3_S best at ~470). Next step: int8 activations + `dot4I8Packed` (what llama.cpp's mul_mat_vecq does) instead of f32 dequant+FMA.
* Inkling: wall 21 ms/token but only ~7 ms is GPU time; 11 ms is host command recording for 1533 dispatches (record-bound). Fewer/fused dispatches or recording the next token while the GPU runs is the fix.
* Qwen4 and prefill (pp512) GEMMs are far from llama.cpp's coopmat/int-dot paths.
* Drafters: the DFlash-2 drafter file loads and a chain runs, but acceptance is 0/1320 on Glimmer 3.1bpw and the drafter runs on the CPU (`spec.rs`), so spec decode is currently a net loss (1.9 tok/s). Tap-layer off-by-one (input vs output of `target_layers`) was tried and did not fix it; compare against `src/models/dflash2.cpp` in llama.cpp. dspark (Inkling) is architecture `dflash` with a Markov head and is not implemented in `spec.rs`. Qwen4's MTP head is in the file (`blk.40.nextn.*`, Q4_K) but not wired. None of the three drafters is on by default.
* llama.cpp tg here (Vulkan) is lower than the card's CUDA-era numbers (Glimmer 3.1bpw 68.9 on a 4090).

## Decode profile and drafter ceilings (RTX 4090D, 2026-12-31, second pass)

`gen_bench` pp512/tg128 vs `llama-bench -fa 1` (same GPU, same files, no drafter), after the Inkling conv-state change:

| model / variant | TueriLLM tg128 | TueriLLM pp512 | llama.cpp tg128 | llama.cpp pp512 |
|---|---|---|---|---|
| Glimmer 2.5bpw | 28.4 | 232 | 46.3 | 2935 |
| Glimmer 3.1bpw | 31.8 | 231 | 44.4 | 2743 |
| Qwen4 2.6bpw | 41.6 | 346 | 119.2 | 1303 |
| Qwen4 3.5bpw | 49.6 | 390 | 125.1 | 2869 |
| Inkling 2.4bpw | 61.6 | 261 | 91.8 | 4331 |
| Inkling 2.6bpw | 59.8 | 197 | 91.2 | 4282 |

Where the time goes (`TLLM_WGPU_PROFILE=1` / `=kernels`; `TLLM_WGPU_PROFILE_ROWS=N` prints more than 12 kernels):

* Glimmer is kernel bound: 679 dispatches, `gpu_wait` is 30 of 34 ms, host record/submit about 3 ms, and 95% of the kernel time is matvec (IQ2_XXS 8.1 ms, IQ2_S 5.6, IQ3_XXS 5.4, IQ2_XS 4.5, IQ1_M 3.6, IQ3_S 3.1 per token). 8.9 GB per token at 29 tok/s is about 260 GB/s, 26% of the 1008 GB/s peak; llama.cpp reaches about 410 GB/s on the same file. The graph has no unfused ops or readbacks to remove; the gap is the IQ matvec kernels (IQ2_XXS 102 us, IQ2_S 140 us per call on the big FFN matrices vs about 33 us at peak bandwidth).
* Inkling was host bound by 3 ms: every decode step read the 3.8 MB conv state back and cloned it into a CPU snapshot (`bookkeep` 3.2 ms of a 19 ms step). Plain decode steps now copy the conv state into a 16-entry GPU snapshot ring instead (rollback restores from the ring; the host mirror is refreshed only for prefill chunks and verify waves). 19.0 -> 15.1 ms per token. What remains is GPU time (1533 dispatches, 14.8 ms of serialized kernel time, of which `depth/mix` 2.4, expert gate/up IQ2_XXS 2.2, Q8_0 matvecs 1.9, small ctrl/conv/norm kernels about 3) and about 7 ms of host recording that overlaps it. Only 1.3 GB per token is active, about 9% of peak bandwidth: this model is dispatch-count bound, so further gains come from fusing the small ctrl/headnorm/conv kernels, not from faster weight reads.
* Qwen4 (before the pending recorder merge): single submit, `record` 4 ms serial before 20 ms of `gpu_wait`; kernel sum 21 ms (MoE `mul_mat_id` 7.3, matvec 8.2, `q4/route` 2.7, Q8_0 matvec 2.7).

Drafter ceilings measured with llama.cpp's own implementation (`llama-speculative-simple`, same GPU, greedy, creative prompt, 128 tokens):

| pair | drafted | accepted | rate |
|---|---|---|---|
| Glimmer 2.5bpw + DFlash-2 (draft 8) | 497 | 67 | 13.5% |
| Inkling 2.4bpw + dspark (draft 7) | 584 | 43 | 7.4% |
| Qwen4 2.6bpw + in-file MTP head (draft 3) | 158 | 78 | 49.4% |

The Glimmer and Inkling drafters were trained against the unquantized targets and accept very little on these 2-3 bpw files even in the reference implementation, and both ran slower than plain decode there. With about 1 accepted token per round, a 9-token verify plus a 2.8 B drafter pass cannot beat a 34 ms plain step, so neither is worth enabling or shipping. Our DFlash-2 path is at 0% rather than 13%, so it is still wrong somewhere (the selector walk in `spec.rs` uses `(z + pred) * succ` and a 0.05 blend, where llama.cpp scores `unary + sum(z * pred * succ)` over a top-k lattice and walks it), but fixing it does not change the decision. The Qwen4 MTP head is the only drafter with a useful ceiling (about 2.5 tokens per verify); it needs the `blk.40` layer run through the Qwen4 graph and recurrent-state rollback, and should be done after the Qwen4 recorder work lands.

### Re-measure after rebasing onto main e221fa5 (tiled GEMM, Q4Rec, lane-per-8 IQ matvecs), 4090D GPU 7

| model / variant | TueriLLM tg128 | TueriLLM pp512 | llama.cpp tg128 | llama.cpp pp512 |
|---|---|---|---|---|
| Glimmer 2.5bpw | 35.2 | 316 | 46.3 | 2935 |
| Glimmer 3.1bpw | 39.0 | 328 | 44.4 | 2743 |
| Qwen4 2.6bpw | 58.8 | 849 | 119.2 | 1303 |
| Qwen4 3.5bpw | 77.1 | 857 | 125.1 | 2869 |
| Inkling 2.4bpw | 59.4 | 427 | 91.8 | 4331 |
| Inkling 2.6bpw | 56.0 | 430 | 91.2 | 4282 |

Inkling rollback: plain decode steps keep conv-state snapshots in a GPU ring (16 entries) plus a checkpoint every 64 tokens (8 kept), and the graph stores the token ids it has run. `truncate_seq` to a position whose state is in the ring/checkpoints restores it on the GPU; to a position with a valid host snapshot uses that; otherwise it replays the stored tokens from the nearest earlier state (position 0 at worst). A stale host copy is never restored (test `inkling_deep_truncate_after_long_decode_matches_fresh_run`).

DFlash-2 on Glimmer 2.5bpw: the 0% was the drafter hidden being normed a second time with the target's output norm and scaled/softcapped before the LM head. With the raw LM head and the llama.cpp selector lattice walk the real pair accepts about 12% (llama.cpp: 13.5%); still a net loss, so it stays off.

## Qwen4 MTP (NextN) on the GPU

The in-file `blk.40` head runs inside the Qwen4 graph (`gpu_qwen4.rs`: `Gb::run_mtp`, its own KV, hidden-row export, KV catch-up, rollback through `truncate_seq`); the CPU path in `cpu/qwen4.rs` is only the test oracle. Tests (lavapipe): GPU-vs-CPU parity of the MTP layer (Q4_K and bf16 fixtures) and lossless speculation (output identical to plain greedy, with full, partial and zero acceptance). It is opt-in: `speculative = "mtp"` (or `TLLM_WGPU_MTP=1`); `auto` does not enable it (`QWEN4_MTP_AUTO = false`). Draft length: `TLLM_WGPU_MTP_DRAFT` (default 3).

Measured with `examples/mtp_bench` (256 tokens, greedy, creative prompt, RTX 4090D, the engine loop: propose, verify, truncate) against llama.cpp `llama-speculative-simple --spec-type draft-mtp` (n_max 3):

| file | ours plain | ours MTP k=3 | accept (ours) | llama.cpp MTP k=3 | accept (llama.cpp) |
|---|---|---|---|---|---|
| Ora 2.6bpw | 82.1 tok/s | 46.7 tok/s | 44.5% | 66.6 tok/s | 30.7% |
| Ora 2.6bpw, k=1 | 82.1 | 67.0 | 68.4% | | |
| Ora 3.5bpw | 89.1 | 52.5 | 45.8% | 42.0 | 35.8% |

Drafting is cheap (about 3.5 ms per round, one extra MoE layer), but verification is sequential m=1 graphs (the DeltaNet state cannot be advanced for several tokens at once), so a round costs k+1 plain steps and yields only about 2.3 tokens: always a net loss. It cannot win until verification is batched with per-token recurrent-state checkpoints; llama.cpp loses on the same file for the same reason. A standard Qwen4 Q4_K_M GGUF was not available on the test machines (only the GSQ-RCO Q3_K files), so it was not measured; the Ora result already rules out a default. Side fix found on the way: the batched-decode MoE shader for Q4_K expert banks referenced the vec4 weight binding (`w4`) that the kernel does not declare; it now uses the u32 item source.

# Ora GGUF census (server / `tllm-cuda`)

Generated with `python3 -I scripts/gguf_census.py <url-or-path>` (HTTP range reads of the GGUF header only).

## Muse-Glimmer-1.5-30B-Ora (arch `muse-glimmer`, 52 layers, hidden 6656, ffn 19968, 32 heads / 2 KV, dense)

| file | attention | FFN (MB per type) | embed / lm_head |
|---|---|---|---|
| 2.5bpw (8865 MB) | IQ3_S IQ2_XXS IQ2_XS IQ3_XXS IQ1_M IQ2_S IQ4_XS Q5_K Q4_K | IQ3_S 1485, IQ2_XXS 1473, IQ2_S 1107, IQ3_XXS 967, IQ2_XS 730, IQ1_M 669 | IQ3_XXS / IQ3_XXS |
| 3.1bpw (10727 MB) | IQ3_XXS IQ4_XS IQ2_S IQ3_S Q5_K Q4_K Q6_K | IQ3_S 4797, IQ2_XS 1191, IQ2_S 596, IQ2_XXS 514, IQ4_XS 424, IQ3_XXS 305 | IQ3_XXS / IQ3_S |

`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: arch `dflash`, 5 blocks, block_size 16, selector rank 256 / top-k 16,
taps [2,14,26,38,50]; Q4_K 1.87 GB.

## Qwen4-35B-A3B-Ora (arch `qwen4exp`, split in 2 files; file 2 = IQ4_NL n-gram table `per_layer_token_embd.weight` [128,160003584], 11520 MB, host RAM)

| file | experts (MB) | attention | embed / lm_head | shared expert | MTP |
|---|---|---|---|---|---|
| 2.6bpw (11858 MB) | IQ2_S 3869, IQ2_XS 3492, IQ2_XXS 2076, Q4_K 453 | IQ4_XS Q8_0 Q5_K IQ3_S Q4_K Q6_K | Q4_K / Q5_K | IQ4_XS IQ3_S | Q4_K `blk.40.nextn.*` |
| 3.5bpw (15476 MB) | IQ3_S 5190, IQ2_S 3267, IQ3_XXS 3186, IQ2_XS 466, Q4_K 453 | Q5_K IQ4_XS Q8_0 Q6_K Q4_K | BF16 (host) / Q6_K | Q5_K Q6_K IQ4_XS | Q4_K `blk.40.nextn.*` |

## Inkling-2-Mini-Ora (arch `inkling2_loop`, 24 layers, 128 experts / 8 used)

| file | experts | attention | embed / lm_head |
|---|---|---|---|
| 2.4bpw (~5.4 GB) | IQ2_XXS 3153 MB, IQ2_XS 589 MB, IQ1_S 398 MB | Q8_0 383 MB, Q6_K 100, Q5_K 51, Q4_K 37, IQ3_XXS 8 | IQ4_XS / IQ4_XS |
| 2.6bpw | IQ2_XXS 3153 MB, IQ2_S 653 MB, IQ1_M 446 MB | same | IQ4_XS / IQ4_XS |

Plus small NVFP4 and ggml-type-42 (Q2_0) tensors. `dspark-Inkling-2-Mini-Q8_0.gguf`: arch `dflash`, 3 blocks, block_size 8, Q8_0, 392 MB.

## Native kernels used (one per type, in `tllm-kernels`)

* decode GEMV: `mmvq_<type>_m{1,2,4,8}`, `mmvq_ids_<type>` (`kernels/mmvq.rs`); decode-once multi-column
  `mmvqm_<type>_m{2,4,8,16}` (`kernels/mmvq_mc.rs`); tensor-core `mmq_<type>_nt{1,2,4,8}` for m = 17..64 (`kernels/mmq_iq.rs`,
  `TLLM_MMQ_MIN`, `TLLM_MMQ_IQ=0` to disable).
* prefill: IQ -> Q8_0 scratch (`dequant_iq_q8_0_f32`) + W8A8 GEMM, or IQ -> bf16 (`dequant_iq_bf16_f32`) + `gemm_pipe`.
* Glimmer (`TLLM_GLIMMER_TP=1` forces one GPU): fused norm+quant gating accepts native IQ weights for m <= 16.

## Round-2 findings (A5000, Glimmer 3.1bpw shapes, `mmvq_bench`, `BENCH_RESERVE=1` enables the IQ->Q8_0 W8A8 path)

Weight-byte throughput in GB/s of the dense verify/batch kernels, IQ3_S ffn gate/up 6656->19968 (A5000 DRAM peak 768):
m1 487, m2 376, m4 252, m8 139, m12 71, m16 53 (multi-column `mmvqm`), m24 63, m32 57, m64 17 (`mmq`). The IQ
decode is ALU bound (grid lookups + sign expansion per weight, repeated per column group), so the A5000 (64 SMs at
1.7 GHz vs 114 at 2.5 GHz on the 4090D) is about 2.5x slower than the 4090D at verify sizes while only 1.3x slower
at m = 1: this is why the verify step is 51 ms against 20 ms. The IQ->Q8_0 requant + W8A8 route is not a fix:
the requant of one 57 MB matrix costs about 2 ms, so it tops out at 27 GB/s equivalent for any m. Needed: a
llama.cpp-style `mmq` (decode a weight tile to int8 once into shared memory and feed `mma.s8`), the current
`mmq_iq` reaches only ~5 TOPS. Note: `TLLM_MMQ_MIN` above 17 routes m > 16 into the m8 kernel and is not valid.
