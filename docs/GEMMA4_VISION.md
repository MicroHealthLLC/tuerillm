# Gemma 4 vision (mmproj) — architecture spec for TueriLLM

Authoritative sources (Gemma 4 is post the assistant's training cutoff — nothing here is recalled):
- The GGUF metadata of `unsloth/gemma-4-E4B-it-GGUF/mmproj-BF16.gguf` (`general.architecture = clip`,
  `clip.vision.projector_type = "gemma4v"`). Dump with `cargo run --example dump_meta -p tllm-gguf -- mmproj-BF16.gguf`.
- llama.cpp b13713 (`~/tllm-gemma/llama.cpp` on node3), the only runtime that converts/runs this file:
  `tools/mtmd/models/gemma4v.cpp` (the vision graph), `tools/mtmd/mtmd-graph.cpp::build_vit` (the shared
  ViT loop), `tools/mtmd/mtmd-model.cpp` (hparams + tensor load), `tools/mtmd/mtmd-image.cpp` (preprocess).

This file is the complete multimodal forward so the vision tower can be built in one go, the way
`docs/GEMMA4.md` enabled the text build. Validate every uncertain point against a `llama-mtmd-cli`
dump before trusting it.

> Status: NOT yet implemented in TueriLLM. The E4B **text** tower is served by `crates/tllm-cuda/src/gemma.rs`.
> This document is the spec for the vision addition (`GemmaBackend` + a new `vision` module + the
> `image_url` path in `tllm-server`). The mmproj also carries an **audio** encoder (`a.blk.*`,
> `projector_type=gemma4a`) — out of scope here; this spec is vision-only.

## mmproj shapes (from GGUF)

| key | value |
|---|---|
| `clip.vision.projector_type` | `gemma4v` |
| `clip.vision.block_count` | 16 |
| `clip.vision.embedding_length` (n_embd) | 768 |
| `clip.vision.feed_forward_length` | 3072 (GeGLU) |
| `clip.vision.attention.head_count` | 12 → head_dim = 768/12 = **64** |
| `clip.vision.attention.layer_norm_epsilon` | 1e-6 |
| `clip.vision.image_size` (warmup/default) | 224 |
| `clip.vision.patch_size` | 16 |
| `clip.vision.image_mean` / `image_std` | [0,0,0] / [1,1,1] (identity — the *graph* does the scaling, below) |
| `clip.vision.projection_dim` | 2560 (= text E4B hidden) |
| gemma4v hparams (llama.cpp, not in GGUF) | `rope_theta=100.0`, `ffn_op=GELU`, `n_merge=3` (avg-pool kernel), resize **bicubic**, pad none, image-token budget `[70, 1120]`, `max_soft_tokens=280` |

`n_merge` may be overridden by GGUF key `clip.vision.projector.scale_factor` (`KEY_PROJ_SCALE_FACTOR`);
default 3. There is **no** `v.pre_ln` / `v.post_ln` tensor, so the ViT pre- and post-layernorms are
skipped for gemma4v (only the per-block sandwich norms run).

### Vision tensors (per block `v.blk.{il}`, il in 0..16; BF16 weights, F32 norms)
`attn_q`/`attn_k`/`attn_v`/`attn_out` [768,768]; `attn_q_norm`/`attn_k_norm` [64] (per-head qk-norm);
`attn_post_norm` [768]; `ln1` [768] (pre-attn), `ln2` [768] (pre-ffn); `ffn_gate`/`ffn_up` [768,3072],
`ffn_down` [3072,768]; `ffn_post_norm` [768]. Each linear also carries scalar
`input_min`/`input_max`/`output_min`/`output_max` [1] F32 — the **clamp** of a "Gemma4ClippableLinear"
(see §Clamp).

### Model-level tensors
- `v.patch_embd.weight` [16,16,3,768] F32 — patch conv (kernel 16, stride 16, **no bias**).
- `v.position_embd.weight` [768, 10240, 2] F32 — two absolute position lookup tables packed on the last
  dim: `tbl_x = [:, :, 0]`, `tbl_y = [:, :, 1]`, each `[768, 10240]`. 10240 = max positions per axis.
- `mm.input_projection.weight` [768, 2560] BF16 — the multimodal projector (vision → text hidden).
  (`mm.a.input_projection` [1536,2560] is the audio projector — ignore.)

## Image preprocessing (mtmd-image.cpp, gemma4v)

Dynamic resolution, **not** a fixed 224×224. Per image:
1. Choose an output size whose patch grid `(W/16)·(H/16)` after `n_merge`-pooling yields a soft-token
   count within `[70, 1120]` patch-tokens and `≤ 280` soft tokens, grid sides a multiple of
   `patch_size·n_merge = 48`. (llama.cpp `set_limit_image_tokens` / UHD sizing.)
2. **Bicubic** resize to that size, no padding.
3. To float: `pixel/255` per channel (image_mean=0, image_std=1 ⇒ no further shift here).
4. Channels in RGB, layout `[C=3, H, W]` as the conv input `inp_raw`.

The graph then applies `inp_raw = 2·inp_raw − 1` (ggml_scale_bias 2,−1) → pixels in [−1,1].

## Vision forward (gemma4v.cpp + build_vit)

Let `n_embd=768`, `d_head=64`, `n_head=12`, `L=16`, `eps=1e-6`, grid `n_patches_x × n_patches_y`,
`n_patches = n_patches_x·n_patches_y`.

### 0. Patch embed + absolute position
```
inp_raw = 2*pixels - 1                              # [3, H, W]
x = conv2d(patch_embd, inp_raw, stride=16)          # -> [n_px, n_py, 768], no bias
x = reshape(x, [n_patches, 768]); x = transpose -> [768, n_patches]
pos_x[i] = i % n_patches_x ; pos_y[i] = i / n_patches_x     # patch grid coords
x += tbl_x[:, pos_x] + tbl_y[:, pos_y]              # absolute 2-D position (lookup)
```

### 1. For il in 0..16 (Gemma "sandwich" ViT block, RMS norms)
```
cur = rms_norm(x, eps) * ln1[il]                    # pre-attn
Q = attn_q[il] @ cur ; K = attn_k[il] @ cur ; V = attn_v[il] @ cur     # [768, n_patches] each
# reshape to [d_head=64, n_head=12, n_patches]; qk-norm is PER-HEAD (weight dim 64):
Q = rms_norm_perhead(Q, eps) * attn_q_norm[il]
K = rms_norm_perhead(K, eps) * attn_k_norm[il]
# 2-D NEOX RoPE (rope_theta=100): first 32 dims rotate by pos_x, last 32 by pos_y
Q = rope2d_neox(Q, pos_x, pos_y, theta=100) ; K = rope2d_neox(K, pos_x, pos_y, theta=100)
V = rms_norm(V, eps)                                # V-norm, NO weight (gemma4v-specific)
# full (non-causal) attention, scale = 1.0 (kq_scale), 12 heads, no KV sharing:
A = softmax(Qᵀ·K * 1.0) · V
cur = attn_out[il] @ A                              # [768, n_patches]
cur = rms_norm(cur, eps) * attn_post_norm[il]       # post-attn norm
x = cur + x                                         # residual

cur = rms_norm(x, eps) * ln2[il]                    # pre-ffn
cur = ffn_down[il] @ ( gelu(ffn_gate[il] @ cur) * (ffn_up[il] @ cur) )   # GeGLU, tanh-approx gelu
cur = rms_norm(cur, eps) * ffn_post_norm[il]        # post-ffn norm
x = x + cur                                         # residual
```
No pre_ln/post_ln for gemma4v. `kq_scale = 1.0` (NOT 1/sqrt(d_head)).

### 2. Pooler (Gemma4VisionPooler) → soft tokens
```
x = reshape(x, [n_patches_x, n_patches_y, 768])
x = avg_pool_2d(x, kernel=n_merge=3, stride=3)      # -> [n_px/3, n_py/3, 768]
n_soft = (n_px/3)*(n_py/3)
x = reshape(x, [768, n_soft])
x = x * sqrt(768)                                   # scale
```

### 3. Multimodal embedder (projector)
```
# optional: if mm std_bias/std_scale present (NOT in this mmproj): x = (x - std_bias)*std_scale
x = rms_norm(x, eps)                                # embedding_pre_projection_norm (no weight)
tokens = clip_linear(mm.input_projection, x)        # [2560, n_soft]  (see Clamp)
```
`tokens` are the image **soft tokens**: n_soft vectors of dim 2560 (text hidden), spliced into the
token-embedding stream at the image placeholder positions (below).

## Clamp (Gemma4ClippableLinear / build_mm)
Each clippable linear with name `w` and stored scalars does:
`y = clamp( W · clamp(x, input_min, input_max), output_min, output_max )`.
The mm projector and (per llama.cpp) the ViT q/k/v/out/ffn linears carry these. For a first
correctness pass the clamps can be omitted and added if the logit check is off; they matter for
bit-exactness.

## Splicing into the text stream (OpenAI chat API)
Gemma 4 marks image slots in the chat text with the image-token sentinel (`<image_soft_token>` /
`<start_of_image>…<end_of_image>`; confirm the exact id from the tokenizer / chat template). The
server must:
1. Parse OpenAI `content` parts: `{"type":"image_url","image_url":{"url": "data:image/...;base64,…" | "http…"}}`.
2. Decode the image (base64 or fetch), preprocess (§preprocess), run the vision forward → `n_soft`
   soft-token vectors of dim 2560.
3. Expand the image placeholder into `n_soft` placeholder token ids in the prompt, and in
   `GemmaBackend` **overwrite** those positions' input embeddings (step 1 of the text forward,
   `inpL = token_embd[tok]*sqrt(hidden)`) with the projected soft tokens — BEFORE the PLE precompute
   and the layer loop. Everything else in the text forward is unchanged.
Keep text-only requests on the existing fast path (no vision work).

## Kernels needed (reuse text ones where possible)
- `conv2d` patch embed (new): stride-16 non-overlapping — equivalently a reshape + GEMM of each 16×16×3
  patch (768-in) against `patch_embd` reshaped to [768, 768]. Cheapest as im2col + `gemm`.
- `rms_norm`, `rms_norm_perhead`, GeGLU (`gelu_tanh`), `gemm` (BF16 weights — `gemm_bf16` exists),
  all already in the kernel set.
- 2-D NEOX RoPE (new): like `rope_neox` but two position streams (x for dims [0,32), y for [32,64)),
  theta 100. A small variant of the existing `rope_neox`.
- full (non-causal, no-window, no-KV-sharing) attention, scale 1.0 — a simpler case of
  `attn_gqa_window` with window 0 and a non-causal mask; add a non-causal flag or a dedicated kernel.
- `avg_pool_2d` (new, tiny), elementwise `clamp` (new, tiny), `scale` (exists).
- absolute position gather: `embed_gather`-style row lookup from tbl_x/tbl_y (exists for Q8; here F32).

## Validation plan
Reference = `~/tllm-gemma/llama.cpp` `llama-mtmd-cli` (build b13713 supports gemma vision) with
`gemma-4-E4B-it-Q8_0.gguf` + `mmproj-BF16.gguf` on a real text+image prompt. Compare (a) the greedy
continuation and (b) the last-token logit vector / top-k, exactly as the text path is checked against
`gemma_oracle`. Intermediate check: dump the projector output (`projected`) from llama.cpp's
eval-callback and compare the soft-token vectors directly before wiring the splice.
```
~/tllm-gemma/llama.cpp/build/bin/llama-mtmd-cli -m gemma-4-E4B-it-Q8_0.gguf \
    --mmproj mmproj-BF16.gguf --image <img> -p "<prompt>" --temp 0
```
