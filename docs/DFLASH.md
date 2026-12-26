# DFlash — Muse Glimmer speculative-decoding draft (EAGLE-3 style)

The `dflash-*.gguf` sidecar (arch `dflash`) is Glimmer's **speculative-decoding draft
model**. Speculative decoding is **lossless** — the draft proposes a tree of candidate
future tokens, the main model verifies them in one batched forward, output is identical to
plain greedy/sampled decode — so it respects the "near-lossless" requirement while giving the
big single-stream speedup (Strata's 210 tok/s on a 16 GB card = low-bit quant **+ this**).

This is the single biggest **single-stream** lever (2–4× typical). It composes with
continuous batching: the verification step is an m=N forward (`gemm_q8_0_b8`).

## Files (unsloth/Muse-Glimmer-1.5-30B-GGUF)
`dflash/dflash-Muse-Glimmer-1.5-30B-{BF16(5.5G),Q8_0(3.0G),NVFP4(1.9G)}.gguf`. Our puller
already detects+downloads it (`select.rs` Kind::Dflash → `layout.drafts`). ~3B params Q8.

## Metadata (from the Q8 GGUF header)
- `general.architecture = dflash`, base_model = Muse Glimmer 1.5 30B, 81 tensors
- `dflash.block_count = 5`, `embedding_length = 6656`, `feed_forward_length = 19968` (same
  hidden/FFN as main Glimmer — shares its embedding space)
- `attention.head_count = 32`, `head_count_kv = 8`, `key/value_length = 128`,
  `rope.freq_base = 500000`, `rms_eps = 1e-5`, `sliding_window = 2048`, `causal = False`
- **`target_layers = [2, 14, 26, 38, 50]`** — the draft fuses the MAIN model's hidden states
  captured AFTER these 5 layers (EAGLE-3 multi-layer fusion)
- `block_size = 16` (tree/draft window), `conv_kernel_size = 2`, `conv_group_size = 16`
- `selector_rank = 256`, `selector_top_k = 16` (low-rank token-tree selector)

## Tensors
Top level:
- `fc.weight [33280→6656]` (33280 = 5×6656): projects the concatenated 5 target-layer hiddens
  → one 6656 feature. The draft's input.
- `enc.output_norm`, `output_norm` [6656]: RMS norms.
- `selector_hidden [6656→256]`, `selector_predecessor [256→202048]`,
  `selector_successor [256→202048]`: low-rank factorized **token-tree** builder — hidden→256,
  then predecessor/successor factors score token→token transitions over the 202048 vocab to
  grow the candidate tree; top_k=16 per node. Reuses the MAIN model's embedding + LM head
  (no token_embd/lm_head in the draft).

Per block `blk.N.` (N=0..4), Glimmer-like + short convs:
- `attn_norm`, `attn_q [6656→4096]` (32×128), `attn_k/attn_v [6656→1024]` (8×128),
  `attn_q_norm/attn_k_norm [128]` (per-head RMS), `attn_output [4096→6656]`
- `attn_conv_base [6656,2,2]` + `attn_conv_proj [6656→1664]`: depthwise short conv (kernel 2)
  on the attention path (causal conv over the last 2 positions, like Inkling AttnRes)
- `ffn_norm`, `ffn_gate/ffn_up [6656→19968]`, `ffn_down [19968→6656]` (SwiGLU),
  `ffn_conv_base [6656,2,2]` + `ffn_conv_proj [6656→1664]`: short conv on the FFN path

Weights are Q8_0 (t8) for matmuls, F32 (t0) for norms/conv_base.

## Decode loop (to implement)
1. **Main forward** with hidden-state capture: run Glimmer, tee the residual-stream hidden
   after layers 2,14,26,38,50 into 5 buffers.
2. **Draft**: concat the 5 hiddens → `fc` → 6656; run the 5 dflash blocks (attn+conv+FFN,
   RoPE500k, SWA2048, non-causal); `selector` builds a top_k=16 token tree of depth ~block_size.
3. **Verify**: feed the tree's candidate tokens through the MAIN model in ONE batched forward
   (m = #tree nodes; reuses `gemm_q8_0_b8`), compare each node's argmax/sampled token to the
   drafted child.
4. **Accept** the longest tree path whose tokens all match; commit those KV entries, roll back
   the rest. Emit the accepted tokens (1 + #accepted). Scheduler already supports recording
   multiple accepted tokens/step (`spec_tokens`, `record_tokens`).

## New kernels needed
- Depthwise causal short-conv (kernel 2) `conv_base`/`conv_proj`.
- Low-rank selector scoring (two [256→202048] matmuls + top-k tree build) — the top-k over
  202048 per node is the tricky part (partial sort / threshold).
- Tree/verify attention: main-model attention over a token TREE (mask by tree ancestry), not a
  linear sequence — or linearize accepted-path-only for a simpler first version (chain, not tree:
  draft a single best chain of N, verify as m=N, accept prefix — simpler, still ~2× typical).

## First-version simplification
Start with a **chain** draft (block_size tokens, greedy single path, no tree/selector branching):
run the 5 blocks autoregressively N steps to propose N tokens, verify as one m=N main forward,
accept the matching prefix. This needs only: fc, the 5 blocks (+short conv), and greedy argmax
off the shared LM head — no selector tree. Gets most of the win; add the top_k tree after.
