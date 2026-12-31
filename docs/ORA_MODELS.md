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
