//! Tensor-parallel Muse Glimmer forward (Megatron layout) across a `TpGroup`.
//!
//! Runs the 30B Q8 model split over N GPUs (N=2 for 2×24 GB, the origin cards). Per layer:
//! column-parallel QKV / attn_gate / ffn_gate / ffn_up (each GPU owns a slice of the output
//! heads/channels), row-parallel o-proj / ffn-down (each GPU owns a slice of the input), with
//! a P2P all-reduce after the o-proj and after ffn-down so every GPU holds the full hidden
//! state. Norms/residuals are replicated; the LM head is column-parallel over vocab and the
//! final logits are gathered on the host. Same numerics as the single-GPU `glimmer.rs`
//! (validated against the llama.cpp oracle), just sharded.

use anyhow::{bail, Context, Result};
use cudarc::driver::CudaSlice;
use half::f16;
use tllm_gguf::{GgmlType, Gguf};

use crate::glimmer::GlimmerConfig;
use crate::ptx::rope_neox_tables_range;
use crate::tp::TpGroup;

/// Per-GPU shard of one layer's weights.
struct LayerShard {
    attn_norm: CudaSlice<f32>, // replicated
    wq: CudaSlice<u8>,         // col-parallel [n_q_heads/W * hd, hidden]
    wk: CudaSlice<u8>,         // col-parallel [n_kv_heads/W * hd, hidden]
    wv: CudaSlice<u8>,
    wo: CudaSlice<u8>,        // row-parallel [hidden, n_q_heads/W * hd]
    q_norm: CudaSlice<f32>,   // replicated [hd]
    k_norm: CudaSlice<f32>,   // replicated [hd]
    attn_gate: CudaSlice<u8>, // col-parallel [n_q_heads/W * hd, hidden]
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: CudaSlice<u8>, // col-parallel [n_ff/W, hidden]
    ffn_up: CudaSlice<u8>,   // col-parallel [n_ff/W, hidden]
    ffn_down: CudaSlice<u8>, // row-parallel [hidden, n_ff/W]
    post_ffn_norm: CudaSlice<f32>,
}

struct KvCache {
    len: usize,
    cap: usize,
    k: Vec<CudaSlice<f32>>, // per layer [cap, n_kv_heads/W, hd]
    v: Vec<CudaSlice<f32>>,
}

pub struct MuseGlimmerTpBackend {
    cfg: GlimmerConfig,
    tp: TpGroup,
    world: usize,
    nqh_sh: usize,                    // n_q_heads per GPU
    nkvh_sh: usize,                   // n_kv_heads per GPU
    nff_sh: usize,                    // n_ff per GPU
    vocab_sh: usize,                  // vocab per GPU
    layers: Vec<Vec<LayerShard>>,     // [gpu][layer]
    output_norm: Vec<CudaSlice<f32>>, // replicated per gpu
    output: Vec<CudaSlice<u8>>,       // col-parallel LM head [vocab/W, hidden]
    ones_hidden: Vec<CudaSlice<f32>>,
    g: Gguf,
    max_context: usize,
    caches: std::collections::HashMap<tllm_core::kv::SeqId, Vec<KvCache>>, // per gpu
}

fn dequant_q8_0_row(bytes: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for b in 0..n / 32 {
        let blk = &bytes[b * 34..b * 34 + 34];
        let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for i in 0..32 {
            out[b * 32 + i] = scale * (blk[2 + i] as i8 as f32);
        }
    }
    out
}

impl MuseGlimmerTpBackend {
    pub fn load(
        path: impl AsRef<std::path::Path>,
        ordinals: &[usize],
        cfg: GlimmerConfig,
    ) -> Result<MuseGlimmerTpBackend> {
        let world = ordinals.len();
        let tp = TpGroup::new(ordinals)?;
        let g = Gguf::open(&path)?;
        let hd = cfg.head_dim;
        // GQA tensor-parallel: Q heads, FFN channels and vocab split evenly across the world.
        // KV heads split too when world <= n_kv_heads; when world > n_kv_heads (e.g. TP4 with
        // Glimmer's 2 KV heads) each KV head is *replicated* across a group of world/n_kv_heads
        // GPUs — the standard GQA-TP layout (vLLM does the same). GPU gi then owns the single
        // KV head `gi*n_kv_heads/world`, computed/cached redundantly within its group, while its
        // n_q_heads/world query heads attend it. Requires world | n_kv_heads OR n_kv_heads | world.
        let kv_ok = cfg.n_kv_heads.is_multiple_of(world) || world.is_multiple_of(cfg.n_kv_heads);
        if !cfg.n_q_heads.is_multiple_of(world)
            || !kv_ok
            || !cfg.n_ff.is_multiple_of(world)
            || !cfg.vocab.is_multiple_of(world)
        {
            bail!(
                "world {world}: need world | n_q_heads {} ({}), (world | n_kv_heads {} or n_kv_heads | world) ({}), \
                 world | n_ff {} ({}), world | vocab {} ({})",
                cfg.n_q_heads,
                cfg.n_q_heads.is_multiple_of(world),
                cfg.n_kv_heads,
                kv_ok,
                cfg.n_ff,
                cfg.n_ff.is_multiple_of(world),
                cfg.vocab,
                cfg.vocab.is_multiple_of(world),
            );
        }
        let nkvh_sh = (cfg.n_kv_heads / world).max(1);
        let (nqh_sh, nff_sh, vocab_sh) = (cfg.n_q_heads / world, cfg.n_ff / world, cfg.vocab / world);

        // Raw Q8 tensor as bytes + its [n_out, n_in] (ne1, ne0) dims.
        let q8_raw = |name: &str| -> Result<(Vec<u8>, usize, usize)> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::Q8_0 {
                bail!("{name}: expected Q8_0, got {:?}", t.ty);
            }
            let n_in = t.dims.first().copied().context("dim0")? as usize;
            let n_out = t.dims.get(1).copied().unwrap_or(1) as usize;
            Ok((g.tensor_bytes(t)?.to_vec(), n_out, n_in))
        };
        // Column-parallel: output rows [g*n_out/W, ..) — a contiguous byte range (rows are
        // contiguous Q8). Returns this gpu's shard bytes.
        let col = |name: &str, gi: usize| -> Result<CudaSlice<u8>> {
            let (bytes, n_out, n_in) = q8_raw(name)?;
            let row_bytes = (n_in / 32) * 34;
            let rows = n_out / world;
            let start = gi * rows * row_bytes;
            Ok(tp.streams[gi].clone_htod(&bytes[start..start + rows * row_bytes])?)
        };
        // KV column shard with replication: GPU gi owns `nkvh_sh` KV head(s) starting at head
        // `gi*n_kv_heads/world`. When world>n_kv_heads this maps several GPUs to the same head
        // (replicated); when world<=n_kv_heads it's the plain contiguous split. n_out = n_kv_heads*hd.
        let kv_col = |name: &str, gi: usize| -> Result<CudaSlice<u8>> {
            let (bytes, n_out, n_in) = q8_raw(name)?;
            let row_bytes = (n_in / 32) * 34;
            let head_start = gi * cfg.n_kv_heads / world;
            let start_row = head_start * hd;
            let rows = nkvh_sh * hd;
            if start_row + rows > n_out {
                bail!("{name}: kv shard [{start_row}..{}] exceeds n_out {n_out}", start_row + rows);
            }
            let start = start_row * row_bytes;
            Ok(tp.streams[gi].clone_htod(&bytes[start..start + rows * row_bytes])?)
        };
        // Row-parallel: input columns [g*n_in/W, ..) — per output row, take that block sub-range
        // and repack into a dense [n_out, n_in/W] Q8 tensor for this gpu.
        let row = |name: &str, gi: usize| -> Result<CudaSlice<u8>> {
            let (bytes, n_out, n_in) = q8_raw(name)?;
            let row_bytes = (n_in / 32) * 34;
            let sh_blocks = (n_in / world) / 32;
            let sh_row_bytes = sh_blocks * 34;
            let off = gi * sh_row_bytes;
            let mut out = Vec::with_capacity(n_out * sh_row_bytes);
            for r in 0..n_out {
                let base = r * row_bytes + off;
                out.extend_from_slice(&bytes[base..base + sh_row_bytes]);
            }
            Ok(tp.streams[gi].clone_htod(&out)?)
        };
        // Replicated F32 tensor on every gpu.
        let f32_rep = |name: &str| -> Result<Vec<CudaSlice<f32>>> {
            let t = g.tensor(name)?;
            if t.ty != GgmlType::F32 {
                bail!("{name}: expected F32, got {:?}", t.ty);
            }
            let v: Vec<f32> = g
                .tensor_bytes(t)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&v)?)).collect()
        };

        let mut layers: Vec<Vec<LayerShard>> = (0..world).map(|_| Vec::with_capacity(cfg.n_layers)).collect();
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let an = f32_rep(&format!("{p}.attn_norm.weight"))?;
            let qn = f32_rep(&format!("{p}.attn_q_norm.weight"))?;
            let kn = f32_rep(&format!("{p}.attn_k_norm.weight"))?;
            let pan = f32_rep(&format!("{p}.post_attention_norm.weight"))?;
            let fn_ = f32_rep(&format!("{p}.ffn_norm.weight"))?;
            let pfn = f32_rep(&format!("{p}.post_ffw_norm.weight"))?;
            for (gi, lv) in layers.iter_mut().enumerate() {
                lv.push(LayerShard {
                    attn_norm: an[gi].clone(),
                    wq: col(&format!("{p}.attn_q.weight"), gi)?,
                    wk: kv_col(&format!("{p}.attn_k.weight"), gi)?,
                    wv: kv_col(&format!("{p}.attn_v.weight"), gi)?,
                    wo: row(&format!("{p}.attn_output.weight"), gi)?,
                    q_norm: qn[gi].clone(),
                    k_norm: kn[gi].clone(),
                    attn_gate: col(&format!("{p}.attn_gate.weight"), gi)?,
                    post_attn_norm: pan[gi].clone(),
                    ffn_norm: fn_[gi].clone(),
                    ffn_gate: col(&format!("{p}.ffn_gate.weight"), gi)?,
                    ffn_up: col(&format!("{p}.ffn_up.weight"), gi)?,
                    ffn_down: row(&format!("{p}.ffn_down.weight"), gi)?,
                    post_ffn_norm: pfn[gi].clone(),
                });
            }
        }
        let output_norm = f32_rep("output_norm.weight")?;
        let output: Vec<CudaSlice<u8>> = (0..world).map(|gi| col("output.weight", gi)).collect::<Result<_>>()?;
        let ones_hidden: Vec<CudaSlice<f32>> =
            (0..world).map(|gi| Ok(tp.streams[gi].clone_htod(&vec![1f32; cfg.hidden])?)).collect::<Result<_>>()?;
        let max_context = g.arch_key("context_length").and_then(|v| v.as_u64()).unwrap_or(8192) as usize;

        Ok(MuseGlimmerTpBackend {
            cfg,
            tp,
            world,
            nqh_sh,
            nkvh_sh,
            nff_sh,
            vocab_sh,
            layers,
            output_norm,
            output,
            ones_hidden,
            g,
            max_context,
            caches: std::collections::HashMap::new(),
        })
    }

    pub fn prefill_last_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut caches = self.alloc_caches(tokens.len().max(16))?;
        let r = self.step(&mut caches, 0, tokens, true)?;
        r.context("need_logits")
    }

    fn alloc_caches(&self, cap: usize) -> Result<Vec<KvCache>> {
        let c = &self.cfg;
        let per = self.nkvh_sh * c.head_dim;
        (0..self.world)
            .map(|gi| {
                let mut k = Vec::with_capacity(c.n_layers);
                let mut v = Vec::with_capacity(c.n_layers);
                for _ in 0..c.n_layers {
                    k.push(self.tp.streams[gi].alloc_zeros::<f32>(cap * per)?);
                    v.push(self.tp.streams[gi].alloc_zeros::<f32>(cap * per)?);
                }
                Ok(KvCache { len: 0, cap, k, v })
            })
            .collect()
    }

    fn ensure_cap(&self, caches: &mut [KvCache], needed: usize) -> Result<()> {
        if needed <= caches[0].cap {
            return Ok(());
        }
        let c = &self.cfg;
        let per = self.nkvh_sh * c.head_dim;
        let newcap = needed.next_power_of_two().max(256).min(self.max_context.max(needed));
        for gi in 0..self.world {
            for il in 0..c.n_layers {
                let mut nk = self.tp.streams[gi].alloc_zeros::<f32>(newcap * per)?;
                let mut nv = self.tp.streams[gi].alloc_zeros::<f32>(newcap * per)?;
                if caches[gi].len > 0 {
                    let n = caches[gi].len * per;
                    self.tp.streams[gi].memcpy_dtod(&caches[gi].k[il].slice(0..n), &mut nk.slice_mut(0..n))?;
                    self.tp.streams[gi].memcpy_dtod(&caches[gi].v[il].slice(0..n), &mut nv.slice_mut(0..n))?;
                }
                caches[gi].k[il] = nk;
                caches[gi].v[il] = nv;
            }
            caches[gi].cap = newcap;
        }
        Ok(())
    }

    // `W` is the tensor-parallel world size, named to match the Megatron sharding math.
    #[allow(non_snake_case)]
    fn step(
        &self,
        caches: &mut [KvCache],
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        if new_tokens.is_empty() {
            return Ok(None);
        }
        if pos0 < caches[0].len {
            for cc in caches.iter_mut() {
                cc.len = pos0;
            }
        } else if pos0 > caches[0].len {
            bail!("kv cache gap: pos0 {pos0} > len {}", caches[0].len);
        }
        let (h, hd) = (c.hidden, c.head_dim);
        let t_n = new_tokens.len();
        let total = pos0 + t_n;
        self.ensure_cap(caches, total)?;
        let (m, hu) = (t_n as u32, h as u32);
        let W = self.world;
        let q_cols = (self.nqh_sh * hd) as u32;
        let kv_cols = (self.nkvh_sh * hd) as u32;
        let per = self.nkvh_sh * hd;
        let n_kv_tokens = total as u32;

        // input embedding (host Q8 gather + RMS-norm with ones), replicated to every gpu
        let embd = self.g.tensor("token_embd.weight")?;
        let embd_bytes = self.g.tensor_bytes(embd)?;
        let row_q8 = (h / 32) * 34;
        let mut x_host = vec![0f32; t_n * h];
        for (ti, &tok) in new_tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                bail!("token {tok} >= vocab {}", c.vocab);
            }
            let d = dequant_q8_0_row(&embd_bytes[tok as usize * row_q8..(tok as usize + 1) * row_q8], h);
            x_host[ti * h..(ti + 1) * h].copy_from_slice(&d);
        }
        // rope tables (replicated)
        let (cos_h, sin_h) = rope_neox_tables_range(pos0, t_n, hd, c.rope_base, None);

        // Per-GPU buffers, allocated ONCE and reused across all 52 layers (sizes are constant
        // per layer for Glimmer). Parallel Vecs indexed by gpu so no two aliased &mut collide.
        // Hoisting these out of the layer loop removes ~11 cudaMalloc+memset per layer per GPU
        // (~570/token/GPU) that otherwise serialize the decode stream.
        let qsz = t_n * self.nqh_sh * hd;
        let kvsz = t_n * self.nkvh_sh * hd;
        let ffsz = t_n * self.nff_sh;
        let mut x: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut cos = Vec::with_capacity(W);
        let mut sin = Vec::with_capacity(W);
        let mut normed_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut q_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut kbuf_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut vbuf_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut attn_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut gatev_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut gatef_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut up_b: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut o_part: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        let mut down_part: Vec<CudaSlice<f32>> = Vec::with_capacity(W);
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let mut xi = s.clone_htod(&x_host)?;
            self.tp.kernels[gi].rms_norm_inplace(&mut xi, &self.ones_hidden[gi], c.eps, m, hu)?;
            x.push(xi);
            cos.push(s.clone_htod(&cos_h)?);
            sin.push(s.clone_htod(&sin_h)?);
            normed_b.push(s.alloc_zeros::<f32>(t_n * h)?);
            q_b.push(s.alloc_zeros::<f32>(qsz)?);
            kbuf_b.push(s.alloc_zeros::<f32>(kvsz)?);
            vbuf_b.push(s.alloc_zeros::<f32>(kvsz)?);
            attn_b.push(s.alloc_zeros::<f32>(qsz)?);
            gatev_b.push(s.alloc_zeros::<f32>(qsz)?);
            gatef_b.push(s.alloc_zeros::<f32>(ffsz)?);
            up_b.push(s.alloc_zeros::<f32>(ffsz)?);
            o_part.push(s.alloc_zeros::<f32>(t_n * h)?);
            down_part.push(s.alloc_zeros::<f32>(t_n * h)?);
        }

        for il in 0..c.n_layers {
            let swa = c.is_swa[il];
            let window = if swa { c.sliding_window } else { 0 };
            let scale = 1.0 / (hd as f32).sqrt();

            // --- attention (per-gpu partials, reusing hoisted buffers) ---
            for gi in 0..W {
                let s = &self.tp.streams[gi];
                let k = &self.tp.kernels[gi];
                let lw = &self.layers[gi][il];
                k.rms_norm(&mut normed_b[gi], &x[gi], &lw.attn_norm, c.eps, m, hu)?;
                k.gemm_q8_0(&mut q_b[gi], &lw.wq, &normed_b[gi], m, hu, q_cols)?;
                k.gemm_q8_0(&mut kbuf_b[gi], &lw.wk, &normed_b[gi], m, hu, kv_cols)?;
                k.gemm_q8_0(&mut vbuf_b[gi], &lw.wv, &normed_b[gi], m, hu, kv_cols)?;
                k.rms_norm_inplace(&mut q_b[gi], &lw.q_norm, c.eps, (t_n * self.nqh_sh) as u32, hd as u32)?;
                k.rms_norm_inplace(&mut kbuf_b[gi], &lw.k_norm, c.eps, (t_n * self.nkvh_sh) as u32, hd as u32)?;
                k.rope_neox(&mut q_b[gi], &cos[gi], &sin[gi], m, self.nqh_sh as u32, hd as u32)?;
                k.rope_neox(&mut kbuf_b[gi], &cos[gi], &sin[gi], m, self.nkvh_sh as u32, hd as u32)?;
                let off = pos0 * per;
                let n = t_n * per;
                s.memcpy_dtod(&kbuf_b[gi].slice(0..n), &mut caches[gi].k[il].slice_mut(off..off + n))?;
                s.memcpy_dtod(&vbuf_b[gi].slice(0..n), &mut caches[gi].v[il].slice_mut(off..off + n))?;
                if m == 1 {
                    // Flash-style parallel decode attention (replaces the serial per-head scan).
                    k.attn_decode(
                        &mut attn_b[gi],
                        &q_b[gi],
                        &caches[gi].k[il],
                        &caches[gi].v[il],
                        pos0 as u32,
                        self.nqh_sh as u32,
                        self.nkvh_sh as u32,
                        hd as u32,
                        scale,
                        window,
                    )?;
                } else {
                    k.attn_gqa_window_kv(
                        &mut attn_b[gi],
                        &q_b[gi],
                        &caches[gi].k[il],
                        &caches[gi].v[il],
                        m,
                        n_kv_tokens,
                        pos0 as u32,
                        self.nqh_sh as u32,
                        self.nkvh_sh as u32,
                        hd as u32,
                        scale,
                        window,
                    )?;
                }
                // gate = sigmoid(attn_gate @ normed) * attn
                k.gemm_q8_0(&mut gatev_b[gi], &lw.attn_gate, &normed_b[gi], m, hu, q_cols)?;
                k.sigmoid_inplace(&mut gatev_b[gi], qsz as u32)?;
                k.mul_assign(&mut attn_b[gi], &gatev_b[gi], qsz as u32)?;
                // row-parallel o-proj -> partial hidden
                k.gemm_q8_0(&mut o_part[gi], &lw.wo, &attn_b[gi], m, q_cols, hu)?;
            }
            // all-reduce the o-projection partials
            self.tp.all_reduce_sum(&mut o_part, (t_n * h) as u32)?;
            // post-attn norm + residual (replicated)
            for gi in 0..W {
                let k = &self.tp.kernels[gi];
                k.rms_norm_inplace(&mut o_part[gi], &self.layers[gi][il].post_attn_norm, c.post_eps, m, hu)?;
                k.add_assign(&mut x[gi], &o_part[gi], (t_n * h) as u32)?;
            }

            // --- FFN (per-gpu partials) ---
            for gi in 0..W {
                let k = &self.tp.kernels[gi];
                let lw = &self.layers[gi][il];
                k.rms_norm(&mut normed_b[gi], &x[gi], &lw.ffn_norm, c.eps, m, hu)?;
                if m == 1 {
                    // Fused: ffn_gate GEMV + ffn_up GEMV + silu + mul -> one kernel.
                    k.ffn_gate_up_silu_q8(
                        &mut gatef_b[gi],
                        &lw.ffn_gate,
                        &lw.ffn_up,
                        &normed_b[gi],
                        hu,
                        self.nff_sh as u32,
                    )?;
                } else {
                    k.gemm_q8_0(&mut gatef_b[gi], &lw.ffn_gate, &normed_b[gi], m, hu, self.nff_sh as u32)?;
                    k.gemm_q8_0(&mut up_b[gi], &lw.ffn_up, &normed_b[gi], m, hu, self.nff_sh as u32)?;
                    k.silu_inplace(&mut gatef_b[gi], ffsz as u32)?;
                    k.mul_assign(&mut gatef_b[gi], &up_b[gi], ffsz as u32)?;
                }
                k.gemm_q8_0(&mut down_part[gi], &lw.ffn_down, &gatef_b[gi], m, self.nff_sh as u32, hu)?;
            }
            self.tp.all_reduce_sum(&mut down_part, (t_n * h) as u32)?;
            for gi in 0..W {
                let k = &self.tp.kernels[gi];
                k.rms_norm_inplace(&mut down_part[gi], &self.layers[gi][il].post_ffn_norm, c.post_eps, m, hu)?;
                k.add_assign(&mut x[gi], &down_part[gi], (t_n * h) as u32)?;
            }
        }

        for cc in caches.iter_mut() {
            cc.len = total;
        }
        if !need_logits {
            for gi in 0..W {
                self.tp.streams[gi].synchronize()?;
            }
            return Ok(None);
        }

        // --- head: output_norm (replicated), col-parallel LM head, gather last-token logits ---
        let last = t_n - 1;
        let mut full = vec![0f32; c.vocab];
        for gi in 0..W {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
            k.rms_norm(&mut normed, &x[gi], &self.output_norm[gi], c.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(t_n * self.vocab_sh)?;
            k.gemm_q8_0(&mut logits, &self.output[gi], &normed, m, hu, self.vocab_sh as u32)?;
            if (c.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, c.logit_scale, (t_n * self.vocab_sh) as u32)?;
            }
            if c.final_softcap > 0.0 {
                k.softcap(&mut logits, c.final_softcap, (t_n * self.vocab_sh) as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            // this gpu owns vocab slice [gi*vocab_sh, (gi+1)*vocab_sh)
            full[gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                .copy_from_slice(&part[last * self.vocab_sh..(last + 1) * self.vocab_sh]);
        }
        Ok(Some(full))
    }

    fn forward_cached(
        &mut self,
        seq: tllm_core::kv::SeqId,
        pos0: usize,
        new_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut caches = match self.caches.remove(&seq) {
            Some(c) => c,
            None => self.alloc_caches((pos0 + new_tokens.len()).max(256))?,
        };
        let r = self.step(&mut caches, pos0, new_tokens, need_logits);
        self.caches.insert(seq, caches);
        r
    }
}

impl tllm_core::engine::Backend for MuseGlimmerTpBackend {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        let block_size = 16;
        let num_kv_blocks = (self.max_context / block_size + 1) * 16;
        tllm_core::engine::BackendInfo {
            num_kv_blocks,
            block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[tllm_core::engine::ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for it in items {
            let logits = self.forward_cached(it.seq, it.start_pos, &it.tokens, it.need_logits)?;
            if it.need_logits {
                out.push(logits.expect("need_logits step must return logits"));
            }
        }
        Ok(out)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Muse Glimmer is a chat model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: tllm_core::kv::SeqId) {
        self.caches.remove(&seq);
    }
}
