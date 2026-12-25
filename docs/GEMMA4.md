# Gemma 4 E2B — architecture spec for TueriLLM

Authoritative source: the GGUF metadata of `unsloth/gemma-4-E2B-it-GGUF` (`general.architecture = gemma4`)
plus llama.cpp's `src/models/gemma4.cpp` graph (the only runtime that converts/runs this file).
Gemma 4 is post the assistant's training cutoff — everything here was extracted from those two
sources, not recalled. Validate any uncertain point against a llama.cpp logit dump before trusting it.

**Gemma 4 E2B is NOT a vanilla transformer.** It is a Gemma-3n-descended design with six mechanisms
the embed model (and every other arch in TueriLLM so far) does not have. Implementing it is a real
project, not a kernel-reuse. This document is the complete forward pass so it can be built in one go.

## Shapes (E2B, from GGUF)

| key | value |
|---|---|
| `gemma4.block_count` | 35 |
| `gemma4.embedding_length` (n_embd) | 1536 |
| `gemma4.embedding_length_per_layer_input` (n_embd_ple) | 256 |
| `gemma4.feed_forward_length` | 6144 (all layers, dense — no experts in E2B) |
| `gemma4.attention.head_count` | 8 |
| `gemma4.attention.head_count_kv` | 1  (MQA) |
| `gemma4.attention.key_length` / `value_length` (global) | 512 |
| `gemma4.attention.key_length_swa` / `value_length_swa` (sliding) | 256 |
| `gemma4.attention.sliding_window` | 512 |
| `gemma4.attention.sliding_window_pattern` | per-layer `is_swa[]`, 35 entries, 4 sliding : 1 global (global at il = 4,9,14,19,24,29,34) |
| `gemma4.attention.shared_kv_layers` | 20 → `n_layer_kv_from_start = 35 - 20 = 15` |
| `gemma4.rope.freq_base` (global) | 1_000_000 |
| `gemma4.rope.freq_base_swa` (sliding) | 10_000 |
| `gemma4.rope.dimension_count` / `_swa` | 512 / 256 (= full head_dim; rotary over the whole head) |
| `gemma4.final_logit_softcapping` | 30.0 |
| `gemma4.attention.layer_norm_rms_epsilon` | 1e-6 |
| vocab | 262144 |
| tie_word_embeddings | true → `output` = `token_embd` |

No `attn_logit_softcapping` (Gemma 4 dropped it; qk-norm replaces it). `f_attention_scale = 1.0`
(llama.cpp: "Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)") — the softmax scale is **1.0**,
NOT 1/sqrt(head_dim).

## Weights per layer (tensor names)

Standard-ish: `attn_norm`, `attn_q` [1536, head*hd], `attn_k` [1536, hd], `attn_v` [1536, hd],
`attn_output` [head*hd, 1536], `attn_q_norm` [hd], `attn_k_norm` [hd], `ffn_norm`, `ffn_gate`/`ffn_up`
[1536,6144], `ffn_down` [6144,1536]. hd = 256 (sliding) or 512 (global); so q is [1536,2048] or
[1536,4096], k/v are [1536,256] or [1536,512].

Gemma double-norms: `attn_norm` (pre-attn), `post_attention_norm` (after attn, before residual add),
`ffn_norm` (pre-ffn), `post_ffw_norm` (after ffn, before residual add). Plus `post_norm` present but
see note below (llama.cpp names the post-attn one `attn_post_norm` and the post-ffn one
`ffn_post_norm`; the GGUF also carries `post_norm.weight` — treat the llama.cpp graph as truth).

Per-Layer-Embedding (PLE) tensors: `inp_gate` [1536,256] (`per_layer_inp_gate`), `proj` [256,1536]
(`per_layer_proj`), `post_norm` [1536] (`per_layer_post_norm`), `layer_output_scale` [1] (`out_scale`).

Model-level: `token_embd` [1536,262144] Q8_0, `output_norm` [1536], `per_layer_token_embd`
[8960,262144] Q8_0 (8960 = 256×35), `per_layer_model_proj` [1536,8960], `per_layer_proj_norm` [256],
`rope_freqs.weight` [256] (= head_dim/2 for global layers; proportional-rope per-dim scaling).

### `(1+w)` norm convention
`llm_graph_context::build_norm` does plain `rms_norm(x) * w` (no +1). Gemma stores norm weights with
`(1+w)` **folded in at conversion** (long-standing llama.cpp Gemma convention). So the TueriLLM kernel
does `normed * w` with the GGUF weight as-is — do NOT add 1. (Verify once against a known norm weight:
if values cluster near ~1.0, the fold is present; near ~0.0, add 1 yourself.)

## Forward pass (prefill), distilled from gemma4.cpp

Let `n_embd=1536`, `n_ple=256`, `L=35`, eps=1e-6.

### 0. Per-Layer-Embedding precompute (once, before the layer loop)
```
ple = per_layer_token_embd[token_ids]                 # [8960, T]  (gather Q8 rows)
ple *= sqrt(n_ple)/sqrt(2)                             # = 16/sqrt(2) ≈ 11.3137
ple = reshape(ple, [n_ple=256, L=35, T])
# project the (scaled) main embeddings into per-layer space:
proj = per_layer_model_proj @ inpL                    # inpL is the scaled token embd (step 1); [8960, T]
proj = reshape(proj, [256, 35, T])
proj = rms_norm(proj, eps * n_embd)  over the 256 dim # proj_eps = eps / (1/n_embd) = eps*n_embd
proj = proj * (per_layer_proj_norm * (1/sqrt(2)))     # broadcast [256]; NOTE raw weight, no (1+w)
ple  = proj + ple                                      # [256, 35, T]
# ple[:, il, :] is layer il's 256-d per-layer input
```

### 1. Input embedding
```
inpL = token_embd[token_ids] * sqrt(n_embd)           # sqrt(1536) ≈ 39.1918
```

### 2. For il in 0..35:
```
hd   = 512 if global(il) else 256                      # global(il) = !is_swa[il]
cur  = rms_norm(inpL, eps) * attn_norm[il]             # (1+w) folded

# --- attention ---
Q = attn_q[il] @ cur                 # [8*hd, T]  -> reshape [hd, 8, T]
Q = rms_norm_perhead(Q, eps) * attn_q_norm[il]         # qk-norm over hd, weight [hd]
Q = rope_neox(Q, pos, base, hd, rope_freqs if global)  # NEOX style (rotate halves)

if has_own_kv(il):   # il < 15
    K = attn_k[il] @ cur             # [hd, T] (1 kv head) -> [hd,1,T]
    V = attn_v[il] @ cur
    K = rms_norm_perhead(K, eps) * attn_k_norm[il]
    V = rms_norm_perhead(V, eps)                        # NOTE: V is RMS-normed too, with NO weight
    K = rope_neox(K, pos, base, hd, rope_freqs if global)
    store K,V in this layer's cache
else:                # il >= 15: reuse KV from source layer
    # source = 15 - (is_swa(il) ? 2 : 1)  -> sliding layers read layer 13's KV, global read layer 14's
    K,V = cache[source]
scores = Q·K * 1.0                   # scale = 1.0 (NOT 1/sqrt(hd))
mask: causal; if is_swa(il), also mask keys older than sliding_window=512
A = softmax(scores) @ V              # [hd,8,T]
cur = attn_output[il] @ A            # [1536, T]
cur = rms_norm(cur, eps) * post_attention_norm[il]
attn_out = cur + inpL                # residual

# --- ffn (dense GeGLU, tanh-approx gelu) ---
cur = rms_norm(attn_out, eps) * ffn_norm[il]
cur = ffn_down[il] @ ( gelu_tanh(ffn_gate[il] @ cur) * (ffn_up[il] @ cur) )
cur = rms_norm(cur, eps) * post_ffw_norm[il]
cur = cur + attn_out                 # residual

# --- per-layer embedding injection ---
pe_in = cur
g = gelu_exact( per_layer_inp_gate[il] @ cur )         # [256, T]; NOTE ggml_gelu (tanh-approx) here too
g = g * ple[:, il, :]                                  # elementwise [256, T]
g = per_layer_proj[il] @ g                             # [1536, T]
g = rms_norm(g, eps) * per_layer_post_norm[il]
cur = pe_in + g                                        # residual

cur = cur * out_scale[il]            # scalar
inpL = cur
```

### 3. Head
```
cur = rms_norm(inpL, eps) * output_norm
logits = token_embd @ cur            # tied; [262144, T]
logits = tanh(logits/30) * 30        # final softcap
```

## New kernels / math needed (none exist for these yet; keep additive to not collide with the speed pass)
1. **rope_neox** — rotate-halves RoPE (pair i with i+hd/2), per-layer base (1e6 global / 1e4 sliding),
   with optional per-dim `rope_freqs` multiplier on global layers (proportional rope). The existing
   `rope_interleaved` is a different pairing — this is a new kernel.
2. **rms_norm_perhead** (qk-norm / v-norm) — RMS over the last `hd` dim of a [hd, heads, T] tensor,
   optional weight. V-norm has no weight.
3. **geglu_tanh** — `gelu_tanh(gate) * up` fused (or reuse silu-style + a gelu elementwise). `silu`
   exists; add `gelu_tanh` elementwise. (The FFN uses tanh-approx gelu; the PLE gate uses ggml_gelu
   which is also tanh-approx in ggml — confirm both are tanh-approx.)
4. **attention with scale=1.0 + per-layer head_dim (256/512) + sliding-window mask + MQA(1 kv head)
   + KV-sharing** — the existing `attn_causal` assumes head_dim≤128 and scale=1/sqrt(d). Gemma needs
   head_dim up to 512, scale 1.0, a sliding-window variant, and attending to another layer's K/V.
5. **PLE path** — reuses GEMM (per_layer_model_proj, per_layer_inp_gate, per_layer_proj are F32/Q8
   matmuls) + rms_norm + a Q8 row-gather over a [8960,262144] table. Gather exists (embed_gather);
   extend for the per-layer table width.
6. **final logit softcap over the full 262144 vocab** — `softcap` exists; just apply to logits.

## Validation plan
Reference = llama.cpp on the node (`~/tllm-gemma/llama.cpp`, CPU build). Greedy continuation of a fixed
prompt gives top-token ground truth; `--logits`/eval-callback can dump the full logit vector for a KL /
cosine check. TueriLLM must (a) greedy-decode the same continuation, and (b) match the logit vector of
the last prompt token within tolerance. See `scripts/gemma_reference.sh`.

## KV-cache / serving notes
- Sliding layers cost only `min(T, 512)` KV; global layers cost full T. Shared layers (il≥15) add **0**
  KV (they reuse layers 13/14). So steady-state KV per token = (global own-KV layers only) × 2 × hd × kv_dtype.
  Own-KV global layers in 0..14 with the 4:1 pattern: il=4,9,14 → 3 layers × 512 × 2 heads-dims.
- `head_count_kv = 1` (MQA): one K and one V head shared across all 8 query heads.
