//! Gemma 4 (`gemma4`: E2B / E4B) reference forward pass for Desktop Mode.
//!
//! Ported from llama.cpp `src/models/gemma4.cpp` and the server implementation (`tllm-cuda/src/gemma.rs`,
//! `docs/GEMMA4.md`). Differences from a vanilla transformer:
//!
//! * **Per-Layer Embeddings (PLE)**: `per_layer_token_embd[token]` (`n_ple * L` floats, scaled by
//!   `sqrt(n_ple) / sqrt(2)`) plus `rms_norm(per_layer_model_proj @ embd) * proj_norm / sqrt(2)` give every layer a
//!   `n_ple`-wide input that gates a residual injection after the FFN (`inp_gate` -> gelu -> `* ple` -> `proj` ->
//!   `post_norm`).
//! * **Per-layer head dimension**: sliding layers use `key_length_swa` (256) with `rope.freq_base_swa`, global
//!   layers `key_length` (512) with `freq_base` and the proportional-RoPE `rope_freqs` factors.
//! * **QK-norm + V-norm** (weighted per-head RMS on Q and K, unweighted on V), attention scale `1.0`, sliding window.
//! * **KV sharing**: layers `>= n_layer - shared_kv_layers` own no K/V and read the cache of the last owning layer of
//!   the same attention type (`n_own - (swa ? 2 : 1)`).
//! * Sandwich norms (post-attention / post-FFN), MatFormer per-layer FFN width (read from the tensor shapes),
//!   a per-layer scalar output scale and a final logit softcap.
//!
//! The K/V cache of an owning layer holds `[pos][n_kv * hd]` (K and V alike), so `truncate_seq` needs no extra state.

use super::*;

struct G4Ple {
    inp_gate: HostWeight,
    proj: HostWeight,
    post_norm: Vec<f32>,
}

struct G4Layer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    wq: HostWeight,
    wk: HostWeight,
    wv: Option<HostWeight>,
    wo: HostWeight,
    gate: HostWeight,
    up: HostWeight,
    down: HostWeight,
    ple: Option<G4Ple>,
    out_scale: f32,
    hd: usize,
    n_head: usize,
    n_kv: usize,
    swa: bool,
    has_kv: bool,
    /// Layer whose K/V this layer attends to (itself when it owns them).
    kv_src: usize,
    n_rot: usize,
}

pub(crate) struct Gemma4Model {
    layers: Vec<G4Layer>,
    ple_tok: Option<HostWeight>,
    ple_model_proj: Option<HostWeight>,
    ple_proj_norm: Vec<f32>,
    n_ple: usize,
    window: usize,
    pub(crate) kv_dims: Vec<usize>,
}

impl Gemma4Model {
    pub(crate) fn load(gguf: &Gguf, cfg: &DesktopModelConfig, plan: &TieredPlan) -> Result<Self> {
        let n_layers = cfg.n_layers;
        let gu = |k: &str| gguf.arch_key(k).and_then(tllm_gguf::Value::as_u64);
        let shared = gu("attention.shared_kv_layers").unwrap_or(0) as usize;
        let n_own = n_layers.saturating_sub(shared);
        anyhow::ensure!(n_own >= 2, "gemma4: shared_kv_layers {shared} leaves fewer than 2 own-KV layers");
        let n_ple = gu("embedding_length_per_layer_input").unwrap_or(0) as usize;
        let rot_global = gu("rope.dimension_count").map(|v| v as usize);
        let rot_swa = gu("rope.dimension_count_swa").map(|v| v as usize);

        let (ple_tok, ple_model_proj, ple_proj_norm) = if n_ple > 0 {
            let tok = HostWeight::load(gguf, "per_layer_token_embd.weight", plan)?;
            anyhow::ensure!(tok.n_in == n_ple * n_layers, "gemma4: per_layer_token_embd width {} != n_ple*L", tok.n_in);
            let mp = HostWeight::load(gguf, "per_layer_model_proj.weight", plan)?;
            anyhow::ensure!(mp.n_in == cfg.hidden && mp.n_out == n_ple * n_layers, "gemma4: bad per_layer_model_proj");
            (Some(tok), Some(mp), load_f32_vec(gguf, "per_layer_proj_norm.weight")?)
        } else {
            (None, None, Vec::new())
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut kv_dims = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let p = format!("blk.{il}");
            let swa = cfg.is_swa.get(il).copied().unwrap_or(false);
            let q_norm = load_f32_vec(gguf, &format!("{p}.attn_q_norm.weight"))?;
            let hd = q_norm.len();
            let wq = HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?;
            anyhow::ensure!(
                wq.n_out.is_multiple_of(hd),
                "gemma4 layer {il}: q width {} not a multiple of {hd}",
                wq.n_out
            );
            let n_head = wq.n_out / hd;
            let has_kv = il < n_own;
            let wk = HostWeight::load(gguf, &format!("{p}.attn_k.weight"), plan)?;
            let n_kv = (wk.n_out / hd).max(1);
            let wv = gguf
                .has_tensor(&format!("{p}.attn_v.weight"))
                .then(|| HostWeight::load(gguf, &format!("{p}.attn_v.weight"), plan))
                .transpose()?;
            let kv_src = if has_kv { il } else { n_own - if swa { 2 } else { 1 } };
            let ple = if n_ple > 0 {
                Some(G4Ple {
                    inp_gate: HostWeight::load(gguf, &format!("{p}.inp_gate.weight"), plan)?,
                    proj: HostWeight::load(gguf, &format!("{p}.proj.weight"), plan)?,
                    post_norm: load_f32_vec(gguf, &format!("{p}.post_norm.weight"))?,
                })
            } else {
                None
            };
            let out_scale = load_opt_f32_vec(gguf, &format!("{p}.layer_output_scale.weight"))?
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0);
            let n_rot = if swa { rot_swa } else { rot_global }.unwrap_or(hd).min(hd);
            kv_dims.push(if has_kv { n_kv * hd } else { 0 });
            layers.push(G4Layer {
                attn_norm: load_f32_vec(gguf, &format!("{p}.attn_norm.weight"))?,
                q_norm,
                k_norm: load_f32_vec(gguf, &format!("{p}.attn_k_norm.weight"))?,
                post_attn_norm: load_f32_vec(gguf, &format!("{p}.post_attention_norm.weight"))?,
                ffn_norm: load_f32_vec(gguf, &format!("{p}.ffn_norm.weight"))?,
                post_ffn_norm: load_f32_vec(gguf, &format!("{p}.post_ffw_norm.weight"))?,
                wq,
                wk,
                wv,
                wo: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                gate: HostWeight::load(gguf, &format!("{p}.ffn_gate.weight"), plan)?,
                up: HostWeight::load(gguf, &format!("{p}.ffn_up.weight"), plan)?,
                down: HostWeight::load(gguf, &format!("{p}.ffn_down.weight"), plan)?,
                ple,
                out_scale,
                hd,
                n_head,
                n_kv,
                swa,
                has_kv,
                kv_src,
                n_rot,
            });
        }
        Ok(Self { layers, ple_tok, ple_model_proj, ple_proj_norm, n_ple, window: cfg.sliding_window, kv_dims })
    }
}

/// Unweighted RMS norm of one head vector.
fn rms_unit(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// NEOX RoPE over the first `n_rot` dims of every `hd`-wide head of `[t_n][n_heads * hd]`; `freq_factors` divide the
/// per-pair frequency (proportional RoPE of the global layers).
#[allow(clippy::too_many_arguments)]
fn rope_neox_heads(
    x: &mut [f32],
    start: usize,
    t_n: usize,
    n_heads: usize,
    hd: usize,
    n_rot: usize,
    base: f64,
    freq_factors: Option<&[f32]>,
) {
    let half = n_rot / 2;
    for t in 0..t_n {
        let pos = (start + t) as f64;
        for k in 0..half {
            let mut inv = 1.0 / base.powf((2 * k) as f64 / n_rot as f64);
            if let Some(&f) = freq_factors.and_then(|ff| ff.get(k)) {
                if f != 0.0 {
                    inv /= f as f64;
                }
            }
            let (s, c) = (pos * inv).sin_cos();
            let (s, c) = (s as f32, c as f32);
            for h in 0..n_heads {
                let o = (t * n_heads + h) * hd;
                let (a, b) = (x[o + k], x[o + k + half]);
                x[o + k] = a * c - b * s;
                x[o + k + half] = b * c + a * s;
            }
        }
    }
}

impl CpuGgufBackend {
    pub(crate) fn forward_gemma4(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let g = self.gemma4.take().context("missing Gemma4Model")?;
        let n_layers = g.layers.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        let r = self.gemma4_forward_inner(&g, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.gemma4 = Some(g);
        r
    }

    fn gemma4_forward_inner(
        &self,
        g: &Gemma4Model,
        cache: &mut SeqState,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let h = self.cfg.hidden;
        let eps = self.cfg.eps;
        let start = it.start_pos;
        let n_layers = g.layers.len();
        if cache.len > start {
            cache.truncate(start, &self.kv_dims, false, &self.initial_recurrent);
        }
        let target = start + t_n;
        for (l, &kvd) in self.kv_dims.iter().enumerate() {
            if kvd > 0 && cache.k[l].len() < target * kvd {
                cache.k[l].resize(target * kvd, 0.0);
                cache.v[l].resize(target * kvd, 0.0);
            }
        }

        // Embeddings. Soft-token overrides (images / audio) are used as given and read PLE row 0.
        let mut x = vec![0.0f32; t_n * h];
        let mut overridden = vec![false; t_n];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        let sc = (h as f32).sqrt();
        for v in &mut x {
            *v *= sc;
        }
        for (off, flat) in &it.embed_overrides {
            for s in 0..flat.len() / h.max(1) {
                if off + s < t_n {
                    x[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                    overridden[off + s] = true;
                }
            }
        }

        // Per-layer inputs `[t][layer][n_ple]`.
        let n_ple = g.n_ple;
        let ple_in: Option<Vec<f32>> = match (&g.ple_tok, &g.ple_model_proj) {
            (Some(tok), Some(mp)) => {
                let row = n_ple * n_layers;
                let mut raw = vec![0.0f32; t_n * row];
                let tok_scale = (n_ple as f32).sqrt() / std::f32::consts::SQRT_2;
                for (ti, &t) in it.tokens.iter().enumerate() {
                    let id = if overridden[ti] { 0 } else { t as usize };
                    tok.gather_row(&self.gguf, id, &mut raw[ti * row..(ti + 1) * row])?;
                }
                raw.iter_mut().for_each(|v| *v *= tok_scale);
                let mut proj = mp.matmul(&self.gguf, accel, &x, t_n, self.n_threads)?;
                let w: Vec<f32> = g.ple_proj_norm.iter().map(|v| v / std::f32::consts::SQRT_2).collect();
                for slot in proj.chunks_exact_mut(n_ple) {
                    rms_norm(slot, &w, eps * h as f32);
                }
                for (r, p) in raw.iter_mut().zip(&proj) {
                    *r += *p;
                }
                Some(raw)
            }
            _ => None,
        };

        for (il, l) in g.layers.iter().enumerate() {
            let (hd, n_head) = (l.hd, l.n_head);
            let xn = self.apply_norm(accel, &x, &l.attn_norm, None, t_n, h, eps)?;
            let mut q = l.wq.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
            for hv in q.chunks_exact_mut(hd) {
                rms_norm(hv, &l.q_norm, eps);
            }
            let base = if l.swa { self.cfg.rope_base_swa } else { self.cfg.rope_base };
            let ff = if l.swa { None } else { self.rope_freqs.as_deref() };
            rope_neox_heads(&mut q, start, t_n, n_head, hd, l.n_rot, base, ff);
            if l.has_kv {
                let mut k = l.wk.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                let mut v = match &l.wv {
                    Some(wv) => wv.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?,
                    None => k.clone(),
                };
                for kv in k.chunks_exact_mut(hd) {
                    rms_norm(kv, &l.k_norm, eps);
                }
                for vv in v.chunks_exact_mut(hd) {
                    rms_unit(vv, eps);
                }
                rope_neox_heads(&mut k, start, t_n, l.n_kv, hd, l.n_rot, base, ff);
                let kvd = l.n_kv * hd;
                cache.k[il][start * kvd..target * kvd].copy_from_slice(&k);
                cache.v[il][start * kvd..target * kvd].copy_from_slice(&v);
            }

            // Attention (scale 1.0; sliding layers see the last `window` keys).
            let src = &g.layers[l.kv_src];
            let kvd = src.n_kv * hd;
            let (kc, vc) = (&cache.k[l.kv_src], &cache.v[l.kv_src]);
            let group = (n_head / src.n_kv).max(1);
            let mut attn = vec![0.0f32; t_n * n_head * hd];
            let mut scores: Vec<f32> = Vec::new();
            for t in 0..t_n {
                let pos = start + t;
                let lo = if l.swa && g.window > 0 { (pos + 1).saturating_sub(g.window) } else { 0 };
                for hh in 0..n_head {
                    let kvh = (hh / group).min(src.n_kv - 1);
                    let qv = &q[(t * n_head + hh) * hd..(t * n_head + hh + 1) * hd];
                    scores.clear();
                    for j in lo..=pos {
                        let kr = &kc[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                        scores.push(qv.iter().zip(kr).map(|(a, b)| a * b).sum());
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let out = &mut attn[(t * n_head + hh) * hd..(t * n_head + hh + 1) * hd];
                    for (si, j) in (lo..=pos).enumerate() {
                        let w = scores[si] / sum;
                        let vr = &vc[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                        for d in 0..hd {
                            out[d] += w * vr[d];
                        }
                    }
                }
            }
            let o = l.wo.matmul(&self.gguf, accel, &attn, t_n, self.n_threads)?;
            let o = self.apply_norm(accel, &o, &l.post_attn_norm, None, t_n, h, eps)?;
            add_assign(&mut x, &o);

            // Dense GeGLU FFN.
            let xn = self.apply_norm(accel, &x, &l.ffn_norm, None, t_n, h, eps)?;
            let gate = l.gate.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
            let up = l.up.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
            let act = self.apply_gated_act(accel, &gate, &up)?;
            let f = l.down.matmul(&self.gguf, accel, &act, t_n, self.n_threads)?;
            let f = self.apply_norm(accel, &f, &l.post_ffn_norm, None, t_n, h, eps)?;
            add_assign(&mut x, &f);

            // Per-layer embedding injection.
            if let (Some(p), Some(ple)) = (&l.ple, &ple_in) {
                let mut gt = p.inp_gate.matmul(&self.gguf, accel, &x, t_n, self.n_threads)?;
                for t in 0..t_n {
                    let pe = &ple[(t * n_layers + il) * n_ple..(t * n_layers + il + 1) * n_ple];
                    for (v, &e) in gt[t * n_ple..(t + 1) * n_ple].iter_mut().zip(pe) {
                        *v = gelu_tanh(*v) * e;
                    }
                }
                let pj = p.proj.matmul(&self.gguf, accel, &gt, t_n, self.n_threads)?;
                let pj = self.apply_norm(accel, &pj, &p.post_norm, None, t_n, h, eps)?;
                add_assign(&mut x, &pj);
            }
            if l.out_scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= l.out_scale);
            }
        }

        cache.len = target;
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows_in = if all_logits { &x[..] } else { &x[(t_n - 1) * h..t_n * h] };
        let n_rows = if all_logits { t_n } else { 1 };
        let flat = self.score_lm_head(accel, rows_in, n_rows)?;
        Ok((flat.chunks_exact(self.cfg.vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description (`gpu_gemma4.rs`)
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) struct G4PleDesc {
    pub inp_gate: InkWRef,
    pub proj: InkWRef,
    pub post_norm: Vec<f32>,
}

pub(crate) struct G4LayerDesc {
    pub attn_norm: Vec<f32>,
    /// `[q_norm | k_norm]`, `2 * hd` floats.
    pub qk_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub post_ffn_norm: Vec<f32>,
    pub wq: InkWRef,
    pub wk: InkWRef,
    pub wv: Option<InkWRef>,
    pub wo: InkWRef,
    pub gate: InkWRef,
    pub up: InkWRef,
    pub down: InkWRef,
    pub ple: Option<G4PleDesc>,
    pub out_scale: f32,
    pub hd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub swa: bool,
    pub has_kv: bool,
    pub kv_src: usize,
    pub n_rot: usize,
    pub ff: usize,
}

pub(crate) struct Gemma4Desc {
    pub layers: Vec<G4LayerDesc>,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub ple_model_proj: Option<InkWRef>,
    /// `per_layer_proj_norm / sqrt(2)`.
    pub ple_proj_norm: Vec<f32>,
    pub n_ple: usize,
    pub hidden: usize,
    pub eps: f32,
    pub window: usize,
    pub rope_base: f64,
    pub rope_base_swa: f64,
    pub rope_freqs: Option<Vec<f32>>,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    pub logit_scale: f32,
    pub final_softcap: f32,
}

impl CpuGgufBackend {
    pub(crate) fn gemma4_desc(&self) -> Option<Gemma4Desc> {
        let g = self.gemma4.as_ref()?;
        let cfg = &self.cfg;
        let output_norm = self.output_norm_w.clone()?;
        let mut layers = Vec::with_capacity(g.layers.len());
        for l in &g.layers {
            if l.wq.scale != 1.0 || l.wk.scale != 1.0 || l.gate.scale != 1.0 || l.down.scale != 1.0 {
                return None;
            }
            layers.push(G4LayerDesc {
                attn_norm: l.attn_norm.clone(),
                qk_norm: l.q_norm.iter().chain(&l.k_norm).copied().collect(),
                post_attn_norm: l.post_attn_norm.clone(),
                ffn_norm: l.ffn_norm.clone(),
                post_ffn_norm: l.post_ffn_norm.clone(),
                wq: wref(&l.wq),
                wk: wref(&l.wk),
                wv: l.wv.as_ref().map(wref),
                wo: wref(&l.wo),
                gate: wref(&l.gate),
                up: wref(&l.up),
                down: wref(&l.down),
                ple: l.ple.as_ref().map(|p| G4PleDesc {
                    inp_gate: wref(&p.inp_gate),
                    proj: wref(&p.proj),
                    post_norm: p.post_norm.clone(),
                }),
                out_scale: l.out_scale,
                hd: l.hd,
                n_head: l.n_head,
                n_kv: l.n_kv,
                swa: l.swa,
                has_kv: l.has_kv,
                kv_src: l.kv_src,
                n_rot: l.n_rot,
                ff: l.gate.n_out,
            });
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(Gemma4Desc {
            layers,
            output_norm,
            lm_head: wref(lm),
            ple_model_proj: g.ple_model_proj.as_ref().map(wref),
            ple_proj_norm: g.ple_proj_norm.iter().map(|v| v / std::f32::consts::SQRT_2).collect(),
            n_ple: g.n_ple,
            hidden: cfg.hidden,
            eps: cfg.eps,
            window: g.window,
            rope_base: cfg.rope_base,
            rope_base_swa: cfg.rope_base_swa,
            rope_freqs: self.rope_freqs.clone(),
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
            logit_scale: cfg.logit_scale,
            final_softcap: cfg.final_softcap,
        })
    }

    /// Host row gathers of one GPU batch: the scaled token embeddings `[t][hidden]` (soft-token overrides applied as
    /// given) and the scaled per-layer token embeddings `[t][layer * n_ple]` (empty without PLE; overridden rows read
    /// table row 0).
    pub(crate) fn gemma4_prepare(
        &self,
        tokens: &[u32],
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = self.gemma4.as_ref().context("missing Gemma4Model")?;
        let h = self.cfg.hidden;
        let t_n = tokens.len();
        let mut x = vec![0.0f32; t_n * h];
        let mut overridden = vec![false; t_n];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        let sc = (h as f32).sqrt();
        x.iter_mut().for_each(|v| *v *= sc);
        for (off, flat) in overrides {
            for s in 0..flat.len() / h.max(1) {
                if off + s < t_n {
                    x[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                    overridden[off + s] = true;
                }
            }
        }
        let mut raw = Vec::new();
        if let Some(tok) = &g.ple_tok {
            let row = g.n_ple * g.layers.len();
            raw = vec![0.0f32; t_n * row];
            let tok_scale = (g.n_ple as f32).sqrt() / std::f32::consts::SQRT_2;
            for (ti, &t) in tokens.iter().enumerate() {
                let id = if overridden[ti] { 0 } else { t as usize };
                tok.gather_row(&self.gguf, id, &mut raw[ti * row..(ti + 1) * row])?;
            }
            raw.iter_mut().for_each(|v| *v *= tok_scale);
        }
        Ok((x, raw))
    }

    /// `(cos, sin)` rotary tables `[t_n][n_rot / 2]` for positions `start..start + t_n` (`freq_factors` divide the
    /// per-pair frequency, as in [`rope_neox_heads`]).
    pub(crate) fn gemma4_rope_tables(
        start: usize,
        t_n: usize,
        n_rot: usize,
        base: f64,
        freq_factors: Option<&[f32]>,
    ) -> (Vec<f32>, Vec<f32>) {
        let half = n_rot / 2;
        let mut c = vec![0.0f32; t_n * half];
        let mut s = vec![0.0f32; t_n * half];
        for t in 0..t_n {
            let pos = (start + t) as f64;
            for k in 0..half {
                let mut inv = 1.0 / base.powf((2 * k) as f64 / n_rot as f64);
                if let Some(&f) = freq_factors.and_then(|ff| ff.get(k)) {
                    if f != 0.0 {
                        inv /= f as f64;
                    }
                }
                let (sn, cs) = (pos * inv).sin_cos();
                c[t * half + k] = cs as f32;
                s[t * half + k] = sn as f32;
            }
        }
        (c, s)
    }
}
