# Muse Glimmer 1.5 30B (`muse-glimmer`) — forward-pass spec

Reverse-engineered from llama.cpp `src/models/muse-glimmer.cpp` (build b13713, which
supports the arch) + the Q8_0 GGUF header. This is the authoritative build sheet for
`MuseGlimmerBackend`, the way `docs/GEMMA4.md` was for Gemma. Validate against the
`gemma_oracle`-style binary (it is arch-generic) built on node3's llama.cpp.

## Shape (from GGUF `muse-glimmer.*`)
- block_count 52, embedding_length (n_embd) 6656, feed_forward_length (n_ff) 19968
- attention.head_count 32, head_count_kv 2  → GQA 16:1
- attention.key_length = value_length = 128  → head_dim 128; **attn dim = 32*128 = 4096 ≠ n_embd 6656**
  - wq: 6656→4096, wk/wv: 6656→256, wo: 4096→6656, wqkv_gate: 6656→4096
- context_length 1048576; attention.sliding_window 2048; sliding_window_pattern = [52 bools]
- rope.freq_base 500000; attention.layer_norm_rms_epsilon 1e-5
- final_logit_softcapping 20.0; logit_scale 0.196116…
- tokenizer gpt2 (byte-level BPE); **untied** output (separate tok_embd and output tensors)
- size_label 28B (named 30B)

## Tensors per layer
attn_norm, attn_post_norm, ffn_norm, ffn_post_norm (all [n_embd]);
wq, wk, wv, wo; attn_q_norm, attn_k_norm ([head_dim=128]); wqkv_gate ([n_embd, 4096]);
ffn_gate, ffn_up ([n_embd, n_ff]), ffn_down ([n_ff, n_embd]).
Global: tok_embd, output_norm, output.

## Forward
```
x = tok_embd[tokens]
x = rms_norm(x, eps=1e-5)            # NO weight (normalize only) — "embd_norm"
for il in 0..52:
    inpSA = x
    h = rms_norm(x, 1e-5) * attn_norm[il]          # pre-attn (weight already +1-folded in GGUF)
    # --- attention ---
    attn_inp = h                                   # saved for the gate
    q = wq@h [4096]; k = wk@h [256]; v = wv@h [256]
    q = rms_norm_perhead(q, 1e-5) * attn_q_norm    # q_norm absorbs qk_scale_factor
    k = rms_norm_perhead(k, 1e-5) * attn_k_norm    # k_norm = ones
    q = rope_neox(q, pos, base=500000)
    k = rope_neox(k, pos, base=500000)
    a = SDPA(q,k,v, scale=1/sqrt(128), causal, window = 2048 if swa_pattern[il] else none)
    gate = sigmoid(wqkv_gate @ attn_inp) [4096]    # NEW: attention output gate
    a = a * gate
    o = wo @ a [n_embd]
    o = rms_norm(o, eps=1e-8) * attn_post_norm[il] # post-attn, eps 1e-8 (raw weight, no +1)
    ffn_inp = o + inpSA
    # --- FFN ---
    f = rms_norm(ffn_inp, 1e-5) * ffn_norm[il]
    f = ffn_down @ ( silu(ffn_gate @ f) * (ffn_up @ f) )   # SwiGLU
    f = rms_norm(f, eps=1e-8) * ffn_post_norm[il]  # post-FFN, eps 1e-8
    x = f + ffn_inp
x = rms_norm(x, 1e-5) * output_norm
logits = output @ x
logits *= 0.196116                                  # f_logit_scale
logits = tanh(logits / 20.0) * 20.0                 # final softcap
```

## Kernel coverage
Reuses: rms_norm (eps arg), rms_norm_inplace (per-head qk-norm), gemm_q8_0 (+GEMV m=1),
rope_neox + rope_neox_tables_range, attn_gqa_window_kv (window per-layer), silu, mul_assign,
add_assign, softcap, scale. Embedding input-norm: pass a ones weight (no learnable weight).
**New kernel needed: `sigmoid_f32`** (elementwise) for the attention output gate; combine
with the existing `mul_assign`.

## Notes / unknowns to confirm against the oracle
- RoPE type assumed NEOX (llama.cpp default; confirm vs oracle argmax). SWA-layer rope base
  defaults to the same 500000 unless `rope.freq_base_swa` is set (it is not in the header).
- swa_pattern: `load_swa_pattern(ml, 4)` → period-4 (3 sliding : 1 global) unless the explicit
  [52] array overrides; read the array from the GGUF.
- Post-norms use eps 1e-8 (not 1e-5). Pre-norm weights are (1+w)-folded at conversion, so use
  GGUF weights directly (do NOT add 1 like Gemma); post-norm weights are raw.
- Needs the 30GB Q8 on a 48GB GPU → free a node1 GPU (currently serving NemoChonk-422B).
