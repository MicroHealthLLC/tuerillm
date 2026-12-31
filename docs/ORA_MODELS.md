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
