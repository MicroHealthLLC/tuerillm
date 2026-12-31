//! Inkling-2 & Inkling-2-Mini (`inkling2` / `inkling2_loop`) forward pass for Desktop Mode.
//!
//! Ported directly from `llama.cpp`'s `src/models/inkling2.cpp` and `src/models/inkling2-loop.cpp`:
//! - Depth-attention residuals (`mix` over block history with learned queries),
//! - Looped core passes (`inkling2_loop`) with shared physical weights, per-pass KV + conv slots,
//!   and low-rank `control` gates (`(1 - tanh(forget)) * cur + tanh(gain) * msg`),
//! - Causal short convolutions on K, V, attention output, and FFN output (plus input-dependent
//!   per-head dynamic taps on full-attention K and V),
//! - NoPE relative-position bias attention with L2 Q/K/R clipping, log-scaled full-attention `tau`,
//!   and per-query sink logit,
//! - Fused `ffn_gate_up_exps` + `ffn_down_exps` sigmoid-routed MoE with SiTU-GLU activation
//!   (GPU-accelerated via `HostWeight::matmul` and grouped `HostExpertBank::matmul_expert`).

use super::*;

pub(crate) struct Inkling2LoopLayer {
    /// `[4 * hidden]` (queries for Q, K, V, FFN controllers).
    msg_query: Vec<f32>,
    ctrl_down: [HostWeight; 4],
    ctrl_gain: [HostWeight; 4],
    ctrl_forget: [HostWeight; 4],
}

pub(crate) struct Inkling2PhysLayer {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    n_expert_used: usize,
    n_extent: usize,
    wq: HostWeight,
    wk: HostWeight,
    wv: HostWeight,
    wo: HostWeight,
    w_gate: HostWeight,
    attn_q_clip: Vec<f32>,
    attn_sink_proj: HostWeight,
    attn_rel: HostWeight,
    attn_rel_bias: Vec<f32>,
    attn_rel_clip: Vec<f32>,
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    // SWA layer uses `attn_norm`; full-attention uses separate Q/K/V norms + dynamic K/V conv proj.
    attn_norm: Option<Vec<f32>>,
    attn_q_inp_norm: Option<Vec<f32>>,
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    attn_k_conv_proj: Option<HostWeight>,
    attn_v_conv_proj: Option<HostWeight>,
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: HostWeight,
    router_bias: Option<Vec<f32>>,
    gate_up_exps: HostExpertBank,
    down_exps: HostExpertBank,
}

pub(crate) struct Inkling2Model {
    tok_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    phys_layers: Vec<Inkling2PhysLayer>,
    loop_layers: Vec<Inkling2LoopLayer>,
    n_phys: usize,
    core_start: usize,
    core_end: usize,
    n_passes: usize,
    n_slots: usize,
    /// Per cache slot: KV width `n_head_kv * head_dim`.
    slot_kv_dims: Vec<usize>,
    /// Per cache slot: initial conv history `(n_conv - 1) * (2 * kv_dim + 2 * hidden)`.
    initial_conv: Vec<Option<LayerRecurrentState>>,
    snapshot_bytes: usize,
}

impl Inkling2Model {
    pub(crate) fn load(gguf: &Gguf, cfg: &DesktopModelConfig, plan: &TieredPlan) -> Result<Self> {
        let n_phys = cfg.n_layers;
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let n_conv = cfg.shortconv_l_cache.max(2);
        let tok_norm = load_opt_f32_vec(gguf, "token_embd_norm.weight")?
            .or(load_opt_f32_vec(gguf, "blk.0.token_embd_norm.weight")?)
            .unwrap_or_else(|| vec![1.0f32; h]);
        let output_res_query = load_f32_vec(gguf, "output_res_query.weight")?;

        let mut phys_layers = Vec::with_capacity(n_phys);
        let mut next_bank_id = 0usize;
        for i in 0..n_phys {
            let p = format!("blk.{i}");
            let is_swa = cfg.is_swa.get(i).copied().unwrap_or(false);
            let n_head = cfg.n_q_heads_per_layer.get(i).copied().unwrap_or(cfg.n_q_heads);
            let n_head_kv = cfg.n_kv_heads_per_layer.get(i).copied().unwrap_or(cfg.n_kv_heads);
            let n_expert_used = cfg.n_experts_used_per_layer.get(i).copied().unwrap_or(cfg.n_experts_used).max(1);
            let n_extent = if is_swa { cfg.sliding_window } else { cfg.n_relative_extent };

            let (attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm, attn_k_conv_proj, attn_v_conv_proj) =
                if is_swa {
                    (Some(load_f32_vec(gguf, &format!("{p}.attn_norm.weight"))?), None, None, None, None, None)
                } else {
                    (
                        None,
                        Some(load_f32_vec(gguf, &format!("{p}.attn_q_inp_norm.weight"))?),
                        Some(load_f32_vec(gguf, &format!("{p}.attn_k_inp_norm.weight"))?),
                        Some(load_f32_vec(gguf, &format!("{p}.attn_v_inp_norm.weight"))?),
                        Some(HostWeight::load(gguf, &format!("{p}.attn_k_conv_proj.weight"), plan)?),
                        Some(HostWeight::load(gguf, &format!("{p}.attn_v_conv_proj.weight"), plan)?),
                    )
                };

            let gu_name = format!("{p}.ffn_gate_up_exps.weight");
            let dn_name = format!("{p}.ffn_down_exps.weight");
            let gate_up_exps = HostExpertBank::load(
                gguf,
                &gu_name,
                next_bank_id,
                plan.vram_experts_for(&gu_name, i),
                plan.ram_experts_for(&gu_name, i),
            )?;
            next_bank_id += 1;
            let down_exps = HostExpertBank::load(
                gguf,
                &dn_name,
                next_bank_id,
                plan.vram_experts_for(&dn_name, i),
                plan.ram_experts_for(&dn_name, i),
            )?;
            next_bank_id += 1;

            phys_layers.push(Inkling2PhysLayer {
                is_swa,
                n_head,
                n_head_kv,
                n_expert_used,
                n_extent,
                wq: HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?,
                wk: HostWeight::load(gguf, &format!("{p}.attn_k.weight"), plan)?,
                wv: HostWeight::load(gguf, &format!("{p}.attn_v.weight"), plan)?,
                wo: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                w_gate: HostWeight::load(gguf, &format!("{p}.attn_gate.weight"), plan)?,
                attn_q_clip: load_f32_vec(gguf, &format!("{p}.attn_q_clip.weight"))?,
                attn_sink_proj: HostWeight::load(gguf, &format!("{p}.attn_sink_proj.weight"), plan)?,
                attn_rel: HostWeight::load(gguf, &format!("{p}.attn_rel.weight"), plan)?,
                attn_rel_bias: load_f32_vec(gguf, &format!("{p}.attn_rel_bias.weight"))?,
                attn_rel_clip: load_f32_vec(gguf, &format!("{p}.attn_rel_clip.weight"))?,
                attn_k_conv: load_f32_vec(gguf, &format!("{p}.attn_k_conv.weight"))?,
                attn_v_conv: load_f32_vec(gguf, &format!("{p}.attn_v_conv.weight"))?,
                attn_post_conv: load_f32_vec(gguf, &format!("{p}.attn_post_conv.weight"))?,
                ffn_post_conv: load_f32_vec(gguf, &format!("{p}.ffn_post_conv.weight"))?,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_res_query: if i > 0 {
                    Some(load_f32_vec(gguf, &format!("{p}.attn_res_query.weight"))?)
                } else {
                    None
                },
                ffn_res_query: load_f32_vec(gguf, &format!("{p}.ffn_res_query.weight"))?,
                ffn_norm: load_f32_vec(gguf, &format!("{p}.ffn_norm.weight"))?,
                router: HostWeight::load(gguf, &format!("{p}.ffn_gate_inp.weight"), plan)?,
                router_bias: load_opt_f32_vec(gguf, &format!("{p}.exp_probs_b.bias"))?,
                gate_up_exps,
                down_exps,
            });
        }

        let is_loop = cfg.arch_raw == "inkling2_loop" && cfg.loop_end > cfg.loop_start && cfg.loop_count > 1;
        let (core_start, core_end, n_passes) =
            if is_loop { (cfg.loop_start, cfg.loop_end.min(n_phys), cfg.loop_count) } else { (0, 0, 1) };
        let mut loop_layers = Vec::new();
        if is_loop {
            let ctrls = ["q", "k", "v", "ffn"];
            for il in core_start..core_end {
                let p = format!("blk.{il}");
                let msg_query = load_f32_vec(gguf, &format!("{p}.loop_msg_query.weight"))?;
                let load_arr = |suffix: &str| -> Result<[HostWeight; 4]> {
                    Ok([
                        HostWeight::load(gguf, &format!("{p}.loop_{}_ctrl_{suffix}.weight", ctrls[0]), plan)?,
                        HostWeight::load(gguf, &format!("{p}.loop_{}_ctrl_{suffix}.weight", ctrls[1]), plan)?,
                        HostWeight::load(gguf, &format!("{p}.loop_{}_ctrl_{suffix}.weight", ctrls[2]), plan)?,
                        HostWeight::load(gguf, &format!("{p}.loop_{}_ctrl_{suffix}.weight", ctrls[3]), plan)?,
                    ])
                };
                loop_layers.push(Inkling2LoopLayer {
                    msg_query,
                    ctrl_down: load_arr("down")?,
                    ctrl_gain: load_arr("gain")?,
                    ctrl_forget: load_arr("forget")?,
                });
            }
        }

        let n_slots = n_phys + (n_passes - 1) * (core_end - core_start);
        let mut slot_kv_dims = Vec::with_capacity(n_slots);
        let mut initial_conv = Vec::with_capacity(n_slots);
        let mut snapshot_bytes = 0usize;
        for slot in 0..n_slots {
            let ip = if slot < n_phys { slot } else { core_start + (slot - n_phys) % (core_end - core_start) };
            let kv_dim = phys_layers[ip].n_head_kv * hd;
            let conv_ch = 2 * kv_dim + 2 * h;
            let conv_len = (n_conv - 1) * conv_ch;
            snapshot_bytes += conv_len * 4;
            slot_kv_dims.push(kv_dim);
            initial_conv.push(Some(LayerRecurrentState { conv: vec![0.0f32; conv_len], delta_s: Vec::new() }));
        }

        Ok(Self {
            tok_norm,
            output_res_query,
            phys_layers,
            loop_layers,
            n_phys,
            core_start,
            core_end,
            n_passes,
            n_slots,
            slot_kv_dims,
            initial_conv,
            snapshot_bytes,
        })
    }

    pub(crate) fn slot_kv_dims(&self) -> &[usize] {
        &self.slot_kv_dims
    }

    pub(crate) fn initial_recurrent(&self) -> &[Option<LayerRecurrentState>] {
        &self.initial_conv
    }

    pub(crate) fn snapshot_bytes(&self) -> usize {
        self.snapshot_bytes
    }
}

/// Name + shape of a resident weight used by the GPU Inkling-2 graph.
#[derive(Clone)]
pub(crate) struct InkWRef {
    pub name: String,
    pub n_in: usize,
    pub n_out: usize,
}

impl InkWRef {
    fn of(w: &HostWeight) -> Self {
        Self { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
    }
}

/// Per physical layer data for the GPU graph (tensor names + the small host-side vectors).
pub(crate) struct InkLayerDesc {
    pub is_swa: bool,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub top_k: usize,
    pub n_extent: usize,
    pub wq: InkWRef,
    pub wk: InkWRef,
    pub wv: InkWRef,
    pub wo: InkWRef,
    pub w_gate: InkWRef,
    pub sink_proj: InkWRef,
    pub rel: InkWRef,
    pub k_conv_proj: Option<InkWRef>,
    pub v_conv_proj: Option<InkWRef>,
    pub q_clip: Vec<f32>,
    pub rel_bias: Vec<f32>,
    pub rel_clip: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    pub attn_norm: Option<Vec<f32>>,
    pub q_inp_norm: Option<Vec<f32>>,
    pub k_inp_norm: Option<Vec<f32>>,
    pub v_inp_norm: Option<Vec<f32>>,
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub router: InkWRef,
    pub router_bias: Option<Vec<f32>>,
    pub gate_up: String,
    pub down: String,
    pub n_ff: usize,
}

/// Looped-core control data of one core layer (`q`, `k`, `v`, `ffn` controllers).
pub(crate) struct InkLoopDesc {
    pub msg_query: Vec<f32>,
    pub down: [InkWRef; 4],
    pub gain: [InkWRef; 4],
    pub forget: [InkWRef; 4],
}

/// Data-only view of an Inkling-2 model for the GPU-resident graph ([`crate::gpu_inkling`]).
pub(crate) struct InkDesc {
    pub layers: Vec<InkLayerDesc>,
    pub loops: Vec<InkLoopDesc>,
    pub tok_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub head_dim: usize,
    pub n_conv: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub n_rel: usize,
    pub attn_res_block_size: usize,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub weights_scale: f32,
    pub n_experts: usize,
    pub sliding_window: usize,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub logit_scale: f32,
    pub final_softcap: f32,
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub n_slots: usize,
    pub slot_kv_dims: Vec<usize>,
}

impl CpuGgufBackend {
    /// `Some` for a loaded Inkling-2 / Inkling-2-Mini model (see [`InkDesc`]).
    pub(crate) fn ink_desc(&self) -> Option<InkDesc> {
        let ink = self.inkling2.as_ref()?;
        let cfg = &self.cfg;
        if self.output_norm_b.is_some() {
            return None;
        }
        let output_norm = self.output_norm_w.clone()?;
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        let layers = ink
            .phys_layers
            .iter()
            .map(|l| InkLayerDesc {
                is_swa: l.is_swa,
                n_head: l.n_head,
                n_head_kv: l.n_head_kv,
                top_k: l.n_expert_used.clamp(1, cfg.n_experts.max(1)),
                n_extent: l.n_extent,
                wq: InkWRef::of(&l.wq),
                wk: InkWRef::of(&l.wk),
                wv: InkWRef::of(&l.wv),
                wo: InkWRef::of(&l.wo),
                w_gate: InkWRef::of(&l.w_gate),
                sink_proj: InkWRef::of(&l.attn_sink_proj),
                rel: InkWRef::of(&l.attn_rel),
                k_conv_proj: l.attn_k_conv_proj.as_ref().map(InkWRef::of),
                v_conv_proj: l.attn_v_conv_proj.as_ref().map(InkWRef::of),
                q_clip: l.attn_q_clip.clone(),
                rel_bias: l.attn_rel_bias.clone(),
                rel_clip: l.attn_rel_clip.clone(),
                k_conv: l.attn_k_conv.clone(),
                v_conv: l.attn_v_conv.clone(),
                attn_post_conv: l.attn_post_conv.clone(),
                ffn_post_conv: l.ffn_post_conv.clone(),
                attn_norm: l.attn_norm.clone(),
                q_inp_norm: l.attn_q_inp_norm.clone(),
                k_inp_norm: l.attn_k_inp_norm.clone(),
                v_inp_norm: l.attn_v_inp_norm.clone(),
                attn_res_query: l.attn_res_query.clone(),
                ffn_res_query: l.ffn_res_query.clone(),
                ffn_norm: l.ffn_norm.clone(),
                router: InkWRef::of(&l.router),
                router_bias: l.router_bias.clone(),
                gate_up: l.gate_up_exps.name.clone(),
                down: l.down_exps.name.clone(),
                n_ff: l.down_exps.n_in,
            })
            .collect();
        let arr =
            |a: &[HostWeight; 4]| [InkWRef::of(&a[0]), InkWRef::of(&a[1]), InkWRef::of(&a[2]), InkWRef::of(&a[3])];
        let loops = ink
            .loop_layers
            .iter()
            .map(|l| InkLoopDesc {
                msg_query: l.msg_query.clone(),
                down: arr(&l.ctrl_down),
                gain: arr(&l.ctrl_gain),
                forget: arr(&l.ctrl_forget),
            })
            .collect();
        Some(InkDesc {
            layers,
            loops,
            tok_norm: ink.tok_norm.clone(),
            output_res_query: ink.output_res_query.clone(),
            output_norm,
            lm_head: InkWRef::of(lm),
            hidden: cfg.hidden,
            head_dim: cfg.head_dim,
            n_conv: cfg.shortconv_l_cache.max(2),
            eps: cfg.eps,
            qk_clip: cfg.qk_clip,
            rel_clip: cfg.relative_clip,
            n_rel: cfg.n_relative,
            attn_res_block_size: cfg.attn_res_block_size,
            log_scale_floor: cfg.log_scale_floor,
            log_scale_alpha: cfg.log_scale_alpha,
            situ_beta: cfg.situ_beta,
            situ_linear_beta: cfg.situ_linear_beta,
            weights_scale: cfg.expert_weights_scale,
            n_experts: cfg.n_experts.max(1),
            sliding_window: cfg.sliding_window,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            logit_scale: cfg.logit_scale,
            final_softcap: cfg.final_softcap,
            n_phys: ink.n_phys,
            core_start: ink.core_start,
            core_end: ink.core_end,
            n_passes: ink.n_passes,
            n_slots: ink.n_slots,
            slot_kv_dims: ink.slot_kv_dims.clone(),
        })
    }

    /// Host side of one GPU batch: raw (un-normalized) token embeddings `[tokens.len(), hidden]`, and a host
    /// cache that is consistent with `start_pos` (rolled back / grown exactly like the CPU path).
    pub(crate) fn ink_begin_batch(&mut self, seq: SeqId, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        let n_slots = self.inkling2.as_ref().context("missing Inkling2Model")?.n_slots;
        let cache = self.kv_caches.entry(seq).or_insert_with(|| SeqState::new(n_slots, &self.initial_recurrent));
        if cache.len > start_pos {
            cache.truncate(start_pos, &self.kv_dims, true, &self.initial_recurrent);
        }
        if cache.len != start_pos {
            bail!("ink_begin_batch: KV length {} != start_pos {}", cache.len, start_pos);
        }
        let target = start_pos + tokens.len();
        for (slot, &kv_dim) in self.kv_dims.iter().enumerate() {
            if kv_dim > 0 && cache.k[slot].len() < target * kv_dim {
                cache.k[slot].resize(target * kv_dim, 0.0);
                cache.v[slot].resize(target * kv_dim, 0.0);
            }
        }
        Ok(x)
    }

    /// Routed experts of physical layer `ip` that are not resident in VRAM, computed on the CPU for the
    /// GPU graph's split MoE segment: `inp` is the normed FFN input `[m, hidden]`, `assigns` are
    /// `(row, expert, weight)`. Returns the weighted sum `[m, hidden]` (before the FFN post-conv).
    pub(crate) fn ink_moe_cold_experts(
        &self,
        ip: usize,
        inp: &[f32],
        m: usize,
        assigns: &[(usize, usize, f32)],
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let l = &self.inkling2.as_ref().context("missing Inkling2Model")?.phys_layers[ip];
        let (beta, lb, n_ff) = (self.cfg.situ_beta, self.cfg.situ_linear_beta, l.down_exps.n_in);
        let accel = &CpuOnlyAccel;
        let mut out = vec![0.0f32; m * h];
        let mut by_exp: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = std::collections::BTreeMap::new();
        for &(r, e, w) in assigns {
            by_exp.entry(e).or_default().push((r, w));
        }
        for (exp_id, rows) in by_exp {
            let gm = rows.len();
            let mut gx = Vec::with_capacity(gm * h);
            for &(r, _) in &rows {
                gx.extend_from_slice(&inp[r * h..(r + 1) * h]);
            }
            let gu =
                l.gate_up_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &gx, gm, self.n_threads)?;
            let mut mid = vec![0.0f32; gm * n_ff];
            for gi in 0..gm {
                let g_slice = &gu[gi * 2 * n_ff..gi * 2 * n_ff + n_ff];
                let u_slice = &gu[gi * 2 * n_ff + n_ff..(gi + 1) * 2 * n_ff];
                for i in 0..n_ff {
                    let gv = g_slice[i];
                    let act = beta * (gv / beta).tanh() * sigmoid_f32(gv);
                    let uv = if lb > 0.0 { lb * (u_slice[i] / lb).tanh() } else { u_slice[i] };
                    mid[gi * n_ff + i] = act * uv;
                }
            }
            let dn =
                l.down_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &mid, gm, self.n_threads)?;
            for (gi, &(r, w)) in rows.iter().enumerate() {
                for (o, &dv) in out[r * h..(r + 1) * h].iter_mut().zip(&dn[gi * h..(gi + 1) * h]) {
                    *o += w * dv;
                }
            }
        }
        Ok(out)
    }

    /// Host KV rows `[from, to)` of `slot` (to mirror the host cache onto the GPU).
    pub(crate) fn ink_kv_range(&self, seq: SeqId, slot: usize, from: usize, to: usize) -> Option<(&[f32], &[f32])> {
        let c = self.kv_caches.get(&seq)?;
        let d = self.kv_dims[slot];
        Some((&c.k[slot][from * d..to * d], &c.v[slot][from * d..to * d]))
    }

    /// Host conv history of `slot` (`(n_conv - 1) * (2 * kv_dim + 2 * hidden)` floats).
    pub(crate) fn ink_conv_state(&self, seq: SeqId, slot: usize) -> Option<&[f32]> {
        self.kv_caches.get(&seq)?.recurrent.get(slot)?.as_ref().map(|r| r.conv.as_slice())
    }

    /// Store GPU-computed K/V rows of `n` tokens from `start_pos`; `kv_rows` is slot-major
    /// `[k_slot (n * kv_dim), v_slot (n * kv_dim)]`.
    pub(crate) fn ink_store_kv(&mut self, seq: SeqId, start_pos: usize, n: usize, kv_rows: &[f32]) {
        let Some(cache) = self.kv_caches.get_mut(&seq) else { return };
        let mut off = 0usize;
        for (slot, &d) in self.kv_dims.iter().enumerate() {
            let span = n * d;
            cache.k[slot][start_pos * d..start_pos * d + span].copy_from_slice(&kv_rows[off..off + span]);
            cache.v[slot][start_pos * d..start_pos * d + span].copy_from_slice(&kv_rows[off + span..off + 2 * span]);
            off += 2 * span;
        }
    }

    /// Record the conv state after position `len - 1` (concatenated per slot) and snapshot it for rollback.
    pub(crate) fn ink_commit_conv(&mut self, seq: SeqId, len: usize, conv_rows: &[f32]) {
        let Some(cache) = self.kv_caches.get_mut(&seq) else { return };
        let mut off = 0usize;
        for rec in cache.recurrent.iter_mut().flatten() {
            let n = rec.conv.len();
            rec.conv.copy_from_slice(&conv_rows[off..off + n]);
            off += n;
        }
        cache.len = len;
        cache.recurrent_gpu_ahead = false;
        cache.save_snapshot(len, self.max_recurrent_snapshots);
    }

    /// The host recurrent state of `seq` is the true state at the host cache length (not behind the GPU's copy).
    pub(crate) fn ink_host_recurrent_valid(&self, seq: SeqId) -> bool {
        self.kv_caches.get(&seq).is_none_or(|c| !c.recurrent_gpu_ahead)
    }

    /// A plain GPU decode step advanced the sequence to `len` without a host recurrent-state readback.
    pub(crate) fn ink_advance_gpu_only(&mut self, seq: SeqId, len: usize) {
        if let Some(cache) = self.kv_caches.get_mut(&seq) {
            cache.len = len;
            cache.recurrent_gpu_ahead = true;
        }
    }
}

/// Unweighted RMSNorm on each row of `x` (`[m, dim]`).
fn rms_norm_unit(x: &[f32], m: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * dim];
    for r in 0..m {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let ms = src.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * inv;
        }
    }
    out
}

/// Per-row L2 clip: optionally multiplies by `scale` (`[n_heads * vec_dim]`, broadcast over tokens),
/// then scales each `[vec_dim]` row so its L2 norm is at most `threshold`.
fn l2_clip_heads(
    data: &mut [f32],
    scale: Option<&[f32]>,
    n_tokens: usize,
    n_heads: usize,
    vec_dim: usize,
    threshold: f32,
) {
    let head_stride = n_heads * vec_dim;
    for t in 0..n_tokens {
        for h in 0..n_heads {
            let row = &mut data[t * head_stride + h * vec_dim..t * head_stride + (h + 1) * vec_dim];
            if let Some(sc) = scale {
                let s_row = &sc[h * vec_dim..(h + 1) * vec_dim];
                for (v, &s) in row.iter_mut().zip(s_row) {
                    *v *= s;
                }
            }
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > threshold {
                let f = threshold / norm;
                for v in row.iter_mut() {
                    *v *= f;
                }
            }
        }
    }
}

/// Depth-attention mix (`inkling2.cpp::mix`): computes RMS-normalized states `[norm(blocks[..]), norm(cur)]`,
/// scores them against `n_queries` learned queries (`[n_queries * hidden]`), applies softmax with
/// `1 / sqrt(hidden)`, and returns `n_queries` mixed `[m, hidden]` tensors.
fn inkling2_mix(
    blocks: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    m: usize,
    h: usize,
) -> Vec<Vec<f32>> {
    // States order: [norm(blocks[last]), ..., norm(blocks[0]), norm(cur)]
    let n_states = blocks.len() + 1;
    let mut norm_states: Vec<Vec<f32>> = Vec::with_capacity(n_states);
    for b in blocks.iter().rev() {
        norm_states.push(rms_norm_unit(b, m, h, 1e-6));
    }
    norm_states.push(rms_norm_unit(cur, m, h, 1e-6));

    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let mut outputs = vec![vec![0.0f32; m * h]; n_queries];
    let mut scores = vec![0.0f32; n_states];
    for q in 0..n_queries {
        let qv = &query[q * h..(q + 1) * h];
        let dst = &mut outputs[q];
        for r in 0..m {
            let mut mx = f32::NEG_INFINITY;
            for (si, st) in norm_states.iter().enumerate() {
                let sv = &st[r * h..(r + 1) * h];
                let dot: f32 = sv.iter().zip(qv).map(|(&a, &b)| a * b).sum();
                let sc = dot * inv_sqrt_h;
                scores[si] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum_e += *s;
            }
            let inv = 1.0 / sum_e.max(1e-12);
            let out_row = &mut dst[r * h..(r + 1) * h];
            for (si, st) in norm_states.iter().enumerate() {
                let p = scores[si] * inv;
                let sv = &st[r * h..(r + 1) * h];
                for d in 0..h {
                    out_row[d] += p * sv[d];
                }
            }
        }
    }
    outputs
}

/// Causal short convolution with residual + optional input-dependent per-head dynamic taps
/// (`inkling2.cpp::convolve`). History slice stores `(n_conv - 1) * n_ch` floats in channel-major
/// order `[ch * (n_conv - 1) + lag_oldest_first]`.
#[allow(clippy::too_many_arguments)]
fn inkling2_convolve(
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<(&[f32], usize)>,
    hist: &mut [f32],
    m: usize,
    n_ch: usize,
    n_conv: usize,
) -> Vec<f32> {
    let past_len = n_conv - 1;
    let total_t = past_len + m;
    let mut out = vec![0.0f32; m * n_ch];
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();

    for c in 0..n_ch {
        let h_slice = &mut hist[c * past_len..(c + 1) * past_len];
        let w_row = &weight[c * n_conv..(c + 1) * n_conv];
        // Build contiguous time series for channel c: [past (oldest..newest), cur[0..m]].
        let mut x = Vec::with_capacity(total_t);
        x.extend_from_slice(h_slice);
        for t in 0..m {
            x.push(cur[t * n_ch + c]);
        }
        // Store the newest `past_len` values back into `hist`.
        h_slice.copy_from_slice(&x[total_t - past_len..total_t]);

        for t in 0..m {
            let mut acc = 0.0f32;
            for k in 0..n_conv {
                acc += w_row[k] * x[t + k];
            }
            if let Some((dyn_buf, n_heads)) = dynamic {
                let head_dim = n_ch / n_heads;
                let head = c / head_dim;
                let d_base = (t * n_heads + head) * n_conv;
                for lag in 0..n_conv {
                    let tap = dyn_buf[d_base + lag];
                    acc += tap * x[t + (n_conv - 1 - lag)];
                }
            }
            out[t * n_ch + c] = (cur[t * n_ch + c] + acc) * scale;
        }
    }
    out
}

impl CpuGgufBackend {
    pub(crate) fn forward_inkling2(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        if t_n == 0 {
            return Ok((vec![], None));
        }
        let h = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let n_conv = self.cfg.shortconv_l_cache.max(2);
        let past_len = n_conv - 1;
        let eps = self.cfg.eps;

        // 1. Token embeddings + token_embd_norm.
        let mut x = vec![0.0f32; t_n * h];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        for (off, flat) in &it.embed_overrides {
            let n_soft = flat.len() / h.max(1);
            for s in 0..n_soft {
                if off + s < t_n {
                    x[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                }
            }
        }
        let ink = self.inkling2.as_ref().context("missing Inkling2Model")?;
        if it.embed_overrides.is_empty() {
            x = self.apply_norm(accel, &x, &ink.tok_norm, None, t_n, h, eps)?;
        }

        // Log-scaled position multiplier `tau[t] = 1 + alpha * ln(max(1, (pos + 1) / floor))`.
        let tau: Vec<f32> = (0..t_n)
            .map(|ti| {
                let p = (it.start_pos + ti + 1) as f32;
                let ratio = (p / self.cfg.log_scale_floor.max(1e-6)).max(1.0);
                1.0 + self.cfg.log_scale_alpha * ratio.ln()
            })
            .collect();

        // Ensure KV cache + recurrent conv state for all `n_slots`.
        let n_slots = ink.n_slots;
        let cache = self.kv_caches.entry(it.seq).or_insert_with(|| SeqState::new(n_slots, &self.initial_recurrent));
        if cache.len > it.start_pos {
            cache.truncate(it.start_pos, &self.kv_dims, true, &self.initial_recurrent);
        }
        let target_len = it.start_pos + t_n;
        for (slot, &kv_dim) in self.kv_dims.iter().enumerate() {
            if kv_dim > 0 && cache.k[slot].len() < target_len * kv_dim {
                cache.k[slot].resize(target_len * kv_dim, 0.0);
                cache.v[slot].resize(target_len * kv_dim, 0.0);
            }
        }

        let is_loop = !ink.loop_layers.is_empty();
        let (core_start, core_end, n_phys, n_passes) = (ink.core_start, ink.core_end, ink.n_phys, ink.n_passes);

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut cur = x;

        if !is_loop {
            for il in 0..n_phys {
                cur = self.run_inkling2_layer(
                    it.seq,
                    it.start_pos,
                    il,
                    il,
                    &cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    accel,
                    t_n,
                    hd,
                    n_conv,
                    past_len,
                )?;
            }
        } else {
            for il in 0..core_start {
                cur = self.run_inkling2_layer(
                    it.seq,
                    it.start_pos,
                    il,
                    il,
                    &cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    accel,
                    t_n,
                    hd,
                    n_conv,
                    past_len,
                )?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            for pass in 0..n_passes {
                let mut bank: Vec<Vec<f32>> = Vec::new();
                let mut bank_out: Vec<f32> = Vec::new();
                if pass > 0 {
                    bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    bank_out = cur;
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                }
                for ip in core_start..core_end {
                    let slot =
                        if pass == 0 { ip } else { n_phys + (pass - 1) * (core_end - core_start) + (ip - core_start) };
                    if pass == 0 {
                        cur = self.run_inkling2_layer(
                            it.seq,
                            it.start_pos,
                            slot,
                            ip,
                            &cur,
                            &mut blocks,
                            None,
                            None,
                            &tau,
                            accel,
                            t_n,
                            hd,
                            n_conv,
                            past_len,
                        )?;
                    } else {
                        let loop_idx = ip - core_start;
                        let msgs = {
                            let ink = self.inkling2.as_ref().unwrap();
                            inkling2_mix(&bank, &bank_out, &ink.loop_layers[loop_idx].msg_query, 4, t_n, h)
                        };
                        cur = self.run_inkling2_layer(
                            it.seq,
                            it.start_pos,
                            slot,
                            ip,
                            &cur,
                            &mut blocks,
                            Some(&msgs),
                            Some(loop_idx),
                            &tau,
                            accel,
                            t_n,
                            hd,
                            n_conv,
                            past_len,
                        )?;
                    }
                }
            }
            for il in core_end..n_phys {
                cur = self.run_inkling2_layer(
                    it.seq,
                    it.start_pos,
                    il,
                    il,
                    &cur,
                    &mut blocks,
                    None,
                    None,
                    &tau,
                    accel,
                    t_n,
                    hd,
                    n_conv,
                    past_len,
                )?;
            }
        }

        // Output depth-attention mix + output norm + LM head + optional softcap + unpadded vocab slice.
        let ink = self.inkling2.as_ref().unwrap();
        let mixed_out = inkling2_mix(&blocks, &cur, &ink.output_res_query, 1, t_n, h).pop().unwrap();

        if let Some(cache) = self.kv_caches.get_mut(&it.seq) {
            cache.len = target_len;
            cache.save_snapshot(target_len, self.max_recurrent_snapshots);
        }

        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows_in = if all_logits { &mixed_out[..] } else { &mixed_out[(t_n - 1) * h..t_n * h] };
        let n_logit_rows = if all_logits { t_n } else { 1 };
        let padded_vocab = self.cfg.vocab;
        let unpadded_vocab = self.cfg.vocab_unpadded;
        let flat_logits = self.score_lm_head(accel, rows_in, n_logit_rows)?;
        let out_rows = flat_logits.chunks_exact(padded_vocab).map(|row| row[..unpadded_vocab].to_vec()).collect();
        Ok((out_rows, None))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inkling2_control(
        &self,
        cur: &[f32],
        msg: &[f32],
        loop_idx: usize,
        ctrl: usize,
        accel: &dyn ComputeAccel,
        m: usize,
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let ll = &self.inkling2.as_ref().unwrap().loop_layers[loop_idx];
        let nc = rms_norm_unit(cur, m, h, 1e-6);
        let nm = rms_norm_unit(msg, m, h, 1e-6);
        let mut concat = vec![0.0f32; m * 2 * h];
        for r in 0..m {
            concat[r * 2 * h..r * 2 * h + h].copy_from_slice(&nc[r * h..(r + 1) * h]);
            concat[r * 2 * h + h..(r + 1) * 2 * h].copy_from_slice(&nm[r * h..(r + 1) * h]);
        }
        let gate = ll.ctrl_down[ctrl].matmul(&self.gguf, accel, &concat, m, self.n_threads)?;
        let mut gain = ll.ctrl_gain[ctrl].matmul(&self.gguf, accel, &gate, m, self.n_threads)?;
        let mut forget = ll.ctrl_forget[ctrl].matmul(&self.gguf, accel, &gate, m, self.n_threads)?;
        for v in &mut gain {
            *v = v.tanh();
        }
        for v in &mut forget {
            *v = v.tanh();
        }
        let mut out = vec![0.0f32; m * h];
        for i in 0..(m * h) {
            out[i] = cur[i] - forget[i] * cur[i] + gain[i] * msg[i];
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inkling2_layer(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        slot: usize,
        ip: usize,
        cur_in: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        loop_idx: Option<usize>,
        tau: &[f32],
        accel: &dyn ComputeAccel,
        m: usize,
        hd: usize,
        n_conv: usize,
        past_len: usize,
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let eps = self.cfg.eps;
        let n_rel = self.cfg.n_relative;
        let qk_clip = self.cfg.qk_clip;
        let rel_clip = self.cfg.relative_clip;

        // Pull out this slot's recurrent conv buffer temporarily to satisfy borrow checker cleanly.
        let mut conv_state =
            self.kv_caches.get_mut(&seq).unwrap().recurrent[slot].take().context("missing inkling2 conv state")?;

        let (is_swa, n_qh, n_kvh, n_extent, top_k) = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            (l.is_swa, l.n_head, l.n_head_kv, l.n_extent, l.n_expert_used)
        };
        let q_dim = n_qh * hd;
        let kv_dim = n_kvh * hd;
        let gqa_group = (n_qh / n_kvh.max(1)).max(1);
        let k_off = 0usize;
        let v_off = kv_dim * past_len;
        let attn_post_off = 2 * kv_dim * past_len;
        let ffn_post_off = (2 * kv_dim + h) * past_len;

        // 1. Attention inputs (depth mix + optional loop control + RMSNorm).
        let mut inputs: [Vec<f32>; 3] = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            if let Some(q_w) = &l.attn_res_query {
                if is_swa {
                    let m0 = inkling2_mix(blocks, cur_in, q_w, 1, m, h).pop().unwrap();
                    [m0.clone(), m0.clone(), m0]
                } else {
                    let mut ms = inkling2_mix(blocks, cur_in, q_w, 3, m, h);
                    let i2 = ms.pop().unwrap();
                    let i1 = ms.pop().unwrap();
                    let i0 = ms.pop().unwrap();
                    [i0, i1, i2]
                }
            } else {
                [cur_in.to_vec(), cur_in.to_vec(), cur_in.to_vec()]
            }
        };
        if let (Some(msgs), Some(li)) = (messages, loop_idx) {
            for j in 0..3 {
                inputs[j] = self.run_inkling2_control(&inputs[j], &msgs[j], li, j, accel, m)?;
            }
        }
        {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            if is_swa {
                let nw = l.attn_norm.as_ref().unwrap();
                if messages.is_some() {
                    for inp in &mut inputs {
                        *inp = self.apply_norm(accel, inp, nw, None, m, h, eps)?;
                    }
                } else {
                    let n0 = self.apply_norm(accel, &inputs[0], nw, None, m, h, eps)?;
                    inputs = [n0.clone(), n0.clone(), n0];
                }
            } else {
                inputs[0] = self.apply_norm(accel, &inputs[0], l.attn_q_inp_norm.as_ref().unwrap(), None, m, h, eps)?;
                inputs[1] = self.apply_norm(accel, &inputs[1], l.attn_k_inp_norm.as_ref().unwrap(), None, m, h, eps)?;
                inputs[2] = self.apply_norm(accel, &inputs[2], l.attn_v_inp_norm.as_ref().unwrap(), None, m, h, eps)?;
            }
        }

        // 2. Q, K (+conv), V (+conv), R, sinks and output-gate projections.
        let attn_gate: Vec<f32>;
        let (mut q, mut k, mut v, mut r_cur, sinks) = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            // Every projection of this layer in one GPU submit (one sync instead of up to 8).
            let mut jobs: Vec<(&HostWeight, &[f32])> = vec![
                (&l.wq, &inputs[0]),
                (&l.wk, &inputs[1]),
                (&l.wv, &inputs[2]),
                (&l.attn_rel, &inputs[0]),
                (&l.attn_sink_proj, &inputs[0]),
                (&l.w_gate, &inputs[0]),
            ];
            if !is_swa {
                jobs.push((l.attn_k_conv_proj.as_ref().unwrap(), &inputs[1]));
                jobs.push((l.attn_v_conv_proj.as_ref().unwrap(), &inputs[2]));
            }
            let mut outs = HostWeight::matmul_multi(&self.gguf, accel, &jobs, m, self.n_threads)?.into_iter();
            let q = outs.next().unwrap();
            let k_raw = outs.next().unwrap();
            let v_raw = outs.next().unwrap();
            let r_cur = outs.next().unwrap();
            let sinks = outs.next().unwrap();
            attn_gate = outs.next().unwrap();
            let k_dyn = outs.next();
            let v_dyn = outs.next();
            let k = inkling2_convolve(
                &k_raw,
                &l.attn_k_conv,
                k_dyn.as_deref().map(|b| (b, n_kvh)),
                &mut conv_state.conv[k_off..k_off + kv_dim * past_len],
                m,
                kv_dim,
                n_conv,
            );
            let v = inkling2_convolve(
                &v_raw,
                &l.attn_v_conv,
                v_dyn.as_deref().map(|b| (b, n_kvh)),
                &mut conv_state.conv[v_off..v_off + kv_dim * past_len],
                m,
                kv_dim,
                n_conv,
            );
            (q, k, v, r_cur, sinks)
        };

        {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            l2_clip_heads(&mut q, Some(&l.attn_q_clip), m, n_qh, hd, qk_clip);
            l2_clip_heads(&mut k, None, m, n_kvh, hd, qk_clip);
            v = rms_norm_unit(&v, m * n_kvh, hd, eps);
            l2_clip_heads(&mut r_cur, Some(&l.attn_rel_clip), m, n_qh, n_rel, rel_clip);
            if !is_swa {
                for ti in 0..m {
                    let t_s = tau[ti];
                    for val in &mut q[ti * q_dim..(ti + 1) * q_dim] {
                        *val *= t_s;
                    }
                    for val in &mut r_cur[ti * n_qh * n_rel..(ti + 1) * n_qh * n_rel] {
                        *val *= t_s;
                    }
                }
            }
        }

        // Write K, V to slot KV cache.
        {
            let cache = self.kv_caches.get_mut(&seq).unwrap();
            let dst_off = start_pos * kv_dim;
            cache.k[slot][dst_off..dst_off + m * kv_dim].copy_from_slice(&k);
            cache.v[slot][dst_off..dst_off + m * kv_dim].copy_from_slice(&v);
        }

        // 3. Relative-position bias causal GQA attention with sink logit 0.
        let mut attn_out = vec![0.0f32; m * q_dim];
        {
            let cache = self.kv_caches.get(&seq).unwrap();
            let k_hist = &cache.k[slot];
            let v_hist = &cache.v[slot];
            let rel_bias = &self.inkling2.as_ref().unwrap().phys_layers[ip].attn_rel_bias;
            let scale = 1.0 / (hd as f32).sqrt();
            let window = if is_swa { Some(self.cfg.sliding_window) } else { None };
            let out_ptr = crate::pool::SyncMutPtr(attn_out.as_mut_ptr());
            let q_ref = &q;
            let r_ref = &r_cur;
            let s_ref = &sinks;
            let task = |idx: usize| {
                let (ti, qh) = (idx / n_qh, idx % n_qh);
                let abs_pos = start_pos + ti;
                let k_start = window.map_or(0, |w| abs_pos.saturating_sub(w.saturating_sub(1)));
                let k_end = abs_pos + 1;
                let span = k_end - k_start;
                let kvh = (qh / gqa_group).min(n_kvh - 1);
                let qv = &q_ref[(ti * n_qh + qh) * hd..(ti * n_qh + qh + 1) * hd];
                let rv = &r_ref[(ti * n_qh + qh) * n_rel..(ti * n_qh + qh + 1) * n_rel];
                let sink_t = s_ref[ti * n_qh + qh];

                let mut scores = vec![0.0f32; span];
                // Sink logit is 0.0 -> include 0.0 in max_s and exp(0.0 - max_s) in denominator!
                let mut max_s = 0.0f32;
                for (si, kp) in (k_start..k_end).enumerate() {
                    let kv = &k_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                    let dot: f32 = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum();
                    let dist = abs_pos - kp;
                    let rb = if dist < n_extent {
                        let brow = &rel_bias[dist * n_rel..(dist + 1) * n_rel];
                        brow.iter().zip(rv).map(|(&a, &b)| a * b).sum::<f32>()
                    } else {
                        0.0
                    };
                    let sc = dot * scale + rb - sink_t;
                    scores[si] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = (-max_s).exp();
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv = 1.0 / sum_exp.max(1e-12);
                // SAFETY: disjoint `hd`-sized slices per `(ti, qh)`.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — disjoint per-(token, head) output slice in parallel CPU attention
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(idx * hd), hd) };
                for (si, kp) in (k_start..k_end).enumerate() {
                    let p = scores[si] * inv;
                    let vv = &v_hist[(kp * n_kvh + kvh) * hd..(kp * n_kvh + kvh + 1) * hd];
                    for d in 0..hd {
                        dst[d] += p * vv[d];
                    }
                }
            };
            let n_tasks = m * n_qh;
            if n_tasks * hd * (start_pos + m) < 200_000 {
                (0..n_tasks).for_each(task);
            } else {
                crate::pool::global_pool().run(n_tasks, task);
            }
        }

        // 4. Attention sigmoid gate + wo + attn_post_conv.
        let attn_o = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            for (a, &g) in attn_out.iter_mut().zip(&attn_gate) {
                *a *= sigmoid_f32(g);
            }
            let wo_out = l.wo.matmul(&self.gguf, accel, &attn_out, m, self.n_threads)?;
            inkling2_convolve(
                &wo_out,
                &l.attn_post_conv,
                None,
                &mut conv_state.conv[attn_post_off..attn_post_off + h * past_len],
                m,
                h,
                n_conv,
            )
        };

        // 5. Block attention residual boundary.
        let mut cur = if ip.is_multiple_of(self.cfg.attn_res_block_size) {
            blocks.push(cur_in.to_vec());
            attn_o
        } else {
            let mut sum = cur_in.to_vec();
            add_assign(&mut sum, &attn_o);
            sum
        };
        let ffn_inp = cur.clone();

        // 6. MoE FFN (depth mix + optional loop control + ffn_norm + sigmoid router + SiTU-GLU fused gate_up + down + post_conv).
        let mut ffn_x = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            inkling2_mix(blocks, &cur, &l.ffn_res_query, 1, m, h).pop().unwrap()
        };
        if let (Some(msgs), Some(li)) = (messages, loop_idx) {
            ffn_x = self.run_inkling2_control(&ffn_x, &msgs[3], li, 3, accel, m)?;
        }
        let ffn_normed = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            self.apply_norm(accel, &ffn_x, &l.ffn_norm, None, m, h, eps)?
        };
        let moe_out = {
            let l = &self.inkling2.as_ref().unwrap().phys_layers[ip];
            let n_exp = self.cfg.n_experts.max(1);
            let r_logits = l.router.matmul(&self.gguf, accel, &ffn_normed, m, self.n_threads)?;
            let mut by_exp: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = std::collections::BTreeMap::new();
            for r in 0..m {
                let selected = route_experts_eps(
                    &r_logits[r * n_exp..(r + 1) * n_exp],
                    l.router_bias.as_deref(),
                    top_k,
                    true,
                    true,
                    1e-20,
                    self.cfg.expert_weights_scale,
                );
                for (exp_id, w) in selected {
                    by_exp.entry(exp_id).or_default().push((r, w));
                }
            }
            let beta = self.cfg.situ_beta;
            let lb = self.cfg.situ_linear_beta;
            let n_ff = l.down_exps.n_in;
            let mut out = vec![0.0f32; m * h];
            // All VRAM-resident experts of this layer in ONE command buffer (gate_up, SiTU, down).
            let assignments: Vec<(usize, usize, f32)> =
                by_exp.iter().flat_map(|(&e, rows)| rows.iter().map(move |&(r, w)| (r, e, w))).collect();
            if accel.try_moe_situ_batch(
                &l.gate_up_exps.name,
                &l.down_exps.name,
                &ffn_normed,
                h,
                n_ff,
                beta,
                lb,
                &assignments,
                &mut out,
            )? {
                by_exp.clear();
            }
            for (exp_id, rows) in by_exp {
                let gm = rows.len();
                let mut gx = Vec::with_capacity(gm * h);
                for &(r, _) in &rows {
                    gx.extend_from_slice(&ffn_normed[r * h..(r + 1) * h]);
                }
                let gu = l.gate_up_exps.matmul_expert(
                    &self.gguf,
                    accel,
                    &self.expert_lru,
                    exp_id,
                    &gx,
                    gm,
                    self.n_threads,
                )?;
                let mut mid = vec![0.0f32; gm * n_ff];
                for gi in 0..gm {
                    let g_slice = &gu[gi * 2 * n_ff..gi * 2 * n_ff + n_ff];
                    let u_slice = &gu[gi * 2 * n_ff + n_ff..(gi + 1) * 2 * n_ff];
                    let dst = &mut mid[gi * n_ff..(gi + 1) * n_ff];
                    for i in 0..n_ff {
                        let gv = g_slice[i];
                        let act = beta * (gv / beta).tanh() * sigmoid_f32(gv);
                        let uv = if lb > 0.0 { lb * (u_slice[i] / lb).tanh() } else { u_slice[i] };
                        dst[i] = act * uv;
                    }
                }
                let dn =
                    l.down_exps.matmul_expert(&self.gguf, accel, &self.expert_lru, exp_id, &mid, gm, self.n_threads)?;
                for (gi, &(r, w)) in rows.iter().enumerate() {
                    let dst = &mut out[r * h..(r + 1) * h];
                    let src = &dn[gi * h..(gi + 1) * h];
                    for (o, &dv) in dst.iter_mut().zip(src) {
                        *o += w * dv;
                    }
                }
            }
            inkling2_convolve(
                &out,
                &l.ffn_post_conv,
                None,
                &mut conv_state.conv[ffn_post_off..ffn_post_off + h * past_len],
                m,
                h,
                n_conv,
            )
        };

        // Put updated conv state back into this slot.
        self.kv_caches.get_mut(&seq).unwrap().recurrent[slot] = Some(conv_state);

        cur = ffn_inp;
        add_assign(&mut cur, &moe_out);
        Ok(cur)
    }
}

fn route_experts_eps(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    use_sigmoid: bool,
    norm_weights: bool,
    norm_eps: f32,
    weights_scale: f32,
) -> Vec<(usize, f32)> {
    let base_probs: Vec<f32> = if use_sigmoid {
        logits.iter().map(|&l| sigmoid_f32(l)).collect()
    } else {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
        let sum = exps.iter().sum::<f32>().max(norm_eps);
        exps.into_iter().map(|e| e / sum).collect()
    };
    let mut scored: Vec<(usize, f32, f32)> = base_probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0), p))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    if norm_weights {
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>() + norm_eps;
        for (_, w) in &mut out {
            *w /= sum;
        }
    }
    if weights_scale != 0.0 {
        for (_, w) in &mut out {
            *w *= weights_scale;
        }
    }
    out
}

/// Synthetic `inkling2_loop` GGUF (3 physical layers, SWA + full attention, looped core `[1, 2)` x 2
/// passes, Q2_0 gate_up + IQ3_S down experts, padded/unpadded vocab). Returns the written path.
/// Public (hidden) so other backends' parity tests (`tllm-cuda`) can compare against the CPU reference.
#[doc(hidden)]
pub fn build_synthetic_inkling2_loop_gguf(tag: &str) -> std::path::PathBuf {
    build_synthetic_inkling2_loop_gguf_with(tag, false, false)
}

/// [`build_synthetic_inkling2_loop_gguf`] with NVFP4 (ggml id 40) routed experts and per-expert F32
/// `.scale` tensors (`blk.N.ffn_gate_up_exps.scale` / `ffn_down_exps.scale`), the unsloth Inkling-2 layout.
#[doc(hidden)]
pub fn build_synthetic_inkling2_nvfp4_gguf(tag: &str) -> std::path::PathBuf {
    build_synthetic_inkling2_loop_gguf_with(tag, true, false)
}

/// [`build_synthetic_inkling2_nvfp4_gguf`] with the dense attention / loop-controller projections stored as BF16
/// (the Q8_K_XL layout), so the BF16 decode matvec, BF16 packing and widened fused controllers run.
#[doc(hidden)]
pub fn build_synthetic_inkling2_bf16_gguf(tag: &str) -> std::path::PathBuf {
    build_synthetic_inkling2_loop_gguf_with(tag, true, true)
}

fn build_synthetic_inkling2_loop_gguf_with(tag: &str, nvfp4: bool, bf16: bool) -> std::path::PathBuf {
    use tllm_gguf::write::Builder;
    use tllm_gguf::Value;
    let hidden = 64usize; // multiple of 64 for Q2_0
    let n_ff_exp = 256usize; // multiple of 256 for IQ3_S
    let n_experts = 4usize;
    let top_k = 2usize;
    let vocab_pad = 16usize;
    let vocab_unpad = 12usize;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let head_dim = 32usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let n_rel = 4usize;
    let n_swa = 4usize;
    let n_rel_ext = 8usize;
    let n_conv = 3usize;
    let rank = 8usize;
    let is_swa = [true, false, true]; // 3 phys layers, loop core [1, 2) with 2 passes!

    let f32b = |len: usize, seed: f32| -> Vec<u8> {
        let v: Vec<f32> = (0..len).map(|i| (((i as f32 + seed) * 0.17).sin()) * 0.15).collect();
        bytemuck::cast_slice(&v).to_vec()
    };
    // Dense projections: F32, or (BF16 variant, the Q8_K_XL layout) bf16-rounded values stored as BF16.
    let dty = if bf16 { GgmlType::BF16 } else { GgmlType::F32 };
    let dense = |len: usize, seed: f32| -> Vec<u8> {
        let v: Vec<f32> = (0..len).map(|i| (((i as f32 + seed) * 0.17).sin()) * 0.15).collect();
        if bf16 {
            v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
        } else {
            bytemuck::cast_slice(&v).to_vec()
        }
    };
    let ones = |len: usize| -> Vec<u8> { bytemuck::cast_slice(&vec![1.0f32; len]).to_vec() };
    let q2_0_bytes = |n_in: usize, n_out: usize, n_exp: usize, seed: usize| -> Vec<u8> {
        let nb = (n_in / 64) * n_out * n_exp;
        let mut out = vec![0u8; nb * 18];
        for b in 0..nb {
            let d = half::f16::from_f32(0.05 + ((b + seed) % 5) as f32 * 0.01).to_le_bytes();
            out[b * 18] = d[0];
            out[b * 18 + 1] = d[1];
            for j in 0..16 {
                out[b * 18 + 2 + j] = ((b * 19 + j * 13 + seed * 7) & 0xff) as u8;
            }
        }
        out
    };
    let iq3_s_bytes = |n_in: usize, n_out: usize, n_exp: usize, seed: usize| -> Vec<u8> {
        let nb = (n_in / 256) * n_out * n_exp;
        let mut out = vec![0u8; nb * 110];
        for b in 0..nb {
            let d = half::f16::from_f32(0.005 + ((b + seed) % 3) as f32 * 0.002).to_le_bytes();
            out[b * 110] = d[0];
            out[b * 110 + 1] = d[1];
            for j in 2..110 {
                out[b * 110 + j] = ((b * 23 + j * 11 + seed * 5) & 0xff) as u8;
            }
        }
        out
    };

    let nvfp4_bytes = |n_in: usize, n_out: usize, n_exp: usize, seed: usize| -> Vec<u8> {
        let nb = (n_in / 64) * n_out * n_exp;
        let mut out = vec![0u8; nb * 36];
        for b in 0..nb {
            for s in 0..4 {
                // UE4M3 scales 0x20..0x27 (2^-4 .. 2^-3 before the 0.5 factor).
                out[b * 36 + s] = 0x20 + ((b + s + seed) % 8) as u8;
            }
            for j in 0..32 {
                out[b * 36 + 4 + j] = ((b * 29 + j * 17 + seed * 11) & 0xff) as u8;
            }
        }
        out
    };
    let scale_bytes = |n_exp: usize, seed: usize| -> Vec<u8> {
        let v: Vec<f32> = (0..n_exp).map(|e| 0.5 + ((e * 7 + seed * 3) % 11) as f32 * 0.25).collect();
        bytemuck::cast_slice(&v).to_vec()
    };

    let mut b = Builder::new()
        .kv("general.architecture", Value::String("inkling2_loop".into()))
        .kv("inkling2_loop.block_count", Value::U32(3))
        .kv("inkling2_loop.embedding_length", Value::U32(hidden as u32))
        .kv("inkling2_loop.attention.head_count", Value::U32(n_head as u32))
        .kv("inkling2_loop.attention.head_count_kv", Value::U32(n_head_kv as u32))
        .kv("inkling2_loop.attention.key_length", Value::U32(head_dim as u32))
        .kv("inkling2_loop.expert_feed_forward_length", Value::U32(n_ff_exp as u32))
        .kv("inkling2_loop.expert_count", Value::U32(n_experts as u32))
        .kv("inkling2_loop.expert_used_count", Value::U32(top_k as u32))
        .kv("inkling2_loop.vocab_size", Value::U32(vocab_pad as u32))
        .kv("inkling2_loop.vocab_size_unpadded", Value::U32(vocab_unpad as u32))
        .kv("inkling2_loop.context_length", Value::U32(64))
        .kv("inkling2_loop.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
        .kv("inkling2_loop.attention.qk_clip", Value::F32(10.0))
        .kv("inkling2_loop.attn_res.block_size", Value::U32(1))
        .kv("inkling2_loop.shortconv.l_cache", Value::U32(n_conv as u32))
        .kv("inkling2_loop.attention.relative_length", Value::U32(n_rel as u32))
        .kv("inkling2_loop.attention.relative_extent", Value::U32(n_rel_ext as u32))
        .kv("inkling2_loop.attention.relative_clip", Value::F32(5.0))
        .kv("inkling2_loop.attention.log_scale_floor", Value::U32(4))
        .kv("inkling2_loop.attention.log_scale_alpha", Value::F32(0.1))
        .kv("inkling2_loop.activation.situ_beta", Value::F32(4.0))
        .kv("inkling2_loop.activation.situ_linear_beta", Value::F32(25.0))
        .kv("inkling2_loop.expert_weights_scale", Value::F32(1.0))
        .kv("inkling2_loop.attention.sliding_window", Value::U32(n_swa as u32))
        .kv(
            "inkling2_loop.attention.sliding_window_pattern",
            Value::Array(is_swa.iter().map(|&v| Value::Bool(v)).collect()),
        )
        .kv("inkling2_loop.loop.start", Value::U32(1))
        .kv("inkling2_loop.loop.end", Value::U32(2))
        .kv("inkling2_loop.loop.count", Value::U32(2))
        .kv("inkling2_loop.loop.gate_rank", Value::U32(rank as u32))
        .tensor("token_embd.weight", &[hidden as u64, vocab_pad as u64], GgmlType::F32, f32b(hidden * vocab_pad, 1.0))
        .tensor("token_embd_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden))
        .tensor("output_res_query.weight", &[hidden as u64], GgmlType::F32, f32b(hidden, 2.0))
        .tensor("output_norm.weight", &[hidden as u64], GgmlType::F32, ones(hidden))
        .tensor("output.weight", &[hidden as u64, vocab_pad as u64], GgmlType::F32, f32b(hidden * vocab_pad, 3.0));

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = format!("blk.{i}");
        let s = (i + 1) as f32 * 10.0;
        let ext = if swa { n_swa } else { n_rel_ext };
        b = b
            .tensor(&format!("{p}.attn_q.weight"), &[hidden as u64, q_dim as u64], dty, dense(hidden * q_dim, s + 1.0))
            .tensor(
                &format!("{p}.attn_k.weight"),
                &[hidden as u64, kv_dim as u64],
                dty,
                dense(hidden * kv_dim, s + 2.0),
            )
            .tensor(
                &format!("{p}.attn_v.weight"),
                &[hidden as u64, kv_dim as u64],
                dty,
                dense(hidden * kv_dim, s + 3.0),
            )
            .tensor(
                &format!("{p}.attn_output.weight"),
                &[q_dim as u64, hidden as u64],
                dty,
                dense(q_dim * hidden, s + 4.0),
            )
            .tensor(
                &format!("{p}.attn_gate.weight"),
                &[hidden as u64, q_dim as u64],
                dty,
                dense(hidden * q_dim, s + 5.0),
            )
            .tensor(&format!("{p}.attn_q_clip.weight"), &[head_dim as u64, n_head as u64], GgmlType::F32, ones(q_dim))
            .tensor(
                &format!("{p}.attn_sink_proj.weight"),
                &[hidden as u64, n_head as u64],
                dty,
                dense(hidden * n_head, s + 6.0),
            )
            .tensor(
                &format!("{p}.attn_rel.weight"),
                &[hidden as u64, (n_rel * n_head) as u64],
                dty,
                dense(hidden * n_rel * n_head, s + 7.0),
            )
            .tensor(
                &format!("{p}.attn_rel_bias.weight"),
                &[n_rel as u64, ext as u64],
                GgmlType::F32,
                f32b(n_rel * ext, s + 8.0),
            )
            .tensor(
                &format!("{p}.attn_rel_clip.weight"),
                &[n_rel as u64, n_head as u64],
                GgmlType::F32,
                ones(n_rel * n_head),
            )
            .tensor(
                &format!("{p}.attn_k_conv.weight"),
                &[n_conv as u64, kv_dim as u64],
                GgmlType::F32,
                f32b(n_conv * kv_dim, s + 9.0),
            )
            .tensor(
                &format!("{p}.attn_v_conv.weight"),
                &[n_conv as u64, kv_dim as u64],
                GgmlType::F32,
                f32b(n_conv * kv_dim, s + 10.0),
            )
            .tensor(
                &format!("{p}.attn_post_conv.weight"),
                &[n_conv as u64, hidden as u64],
                GgmlType::F32,
                f32b(n_conv * hidden, s + 11.0),
            )
            .tensor(
                &format!("{p}.ffn_post_conv.weight"),
                &[n_conv as u64, hidden as u64],
                GgmlType::F32,
                f32b(n_conv * hidden, s + 12.0),
            )
            .tensor(&format!("{p}.ffn_res_query.weight"), &[hidden as u64], GgmlType::F32, f32b(hidden, s + 13.0))
            .tensor(&format!("{p}.ffn_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden))
            .tensor(
                &format!("{p}.ffn_gate_inp.weight"),
                &[hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32b(hidden * n_experts, s + 14.0),
            );
        if nvfp4 {
            b = b
                .tensor(
                    &format!("{p}.ffn_gate_up_exps.weight"),
                    &[hidden as u64, (2 * n_ff_exp) as u64, n_experts as u64],
                    GgmlType::NVFP4,
                    nvfp4_bytes(hidden, 2 * n_ff_exp, n_experts, i + 1),
                )
                .tensor(
                    &format!("{p}.ffn_down_exps.weight"),
                    &[n_ff_exp as u64, hidden as u64, n_experts as u64],
                    GgmlType::NVFP4,
                    nvfp4_bytes(n_ff_exp, hidden, n_experts, i + 3),
                )
                .tensor(
                    &format!("{p}.ffn_gate_up_exps.scale"),
                    &[n_experts as u64],
                    GgmlType::F32,
                    scale_bytes(n_experts, i + 1),
                )
                .tensor(
                    &format!("{p}.ffn_down_exps.scale"),
                    &[n_experts as u64],
                    GgmlType::F32,
                    scale_bytes(n_experts, i + 5),
                );
        } else {
            // Mix Q2_0 (ggml type 42!) and IQ3_S (ggml type 21!) directly inside MoE experts!
            b = b
                .tensor(
                    &format!("{p}.ffn_gate_up_exps.weight"),
                    &[hidden as u64, (2 * n_ff_exp) as u64, n_experts as u64],
                    GgmlType::Q2_0,
                    q2_0_bytes(hidden, 2 * n_ff_exp, n_experts, i + 1),
                )
                .tensor(
                    &format!("{p}.ffn_down_exps.weight"),
                    &[n_ff_exp as u64, hidden as u64, n_experts as u64],
                    GgmlType::IQ3S,
                    iq3_s_bytes(n_ff_exp, hidden, n_experts, i + 1),
                );
        }
        if swa {
            b = b.tensor(&format!("{p}.attn_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden));
        } else {
            b = b
                .tensor(&format!("{p}.attn_q_inp_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden))
                .tensor(&format!("{p}.attn_k_inp_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden))
                .tensor(&format!("{p}.attn_v_inp_norm.weight"), &[hidden as u64], GgmlType::F32, ones(hidden))
                .tensor(
                    &format!("{p}.attn_k_conv_proj.weight"),
                    &[hidden as u64, (n_conv * n_head_kv) as u64],
                    dty,
                    dense(hidden * n_conv * n_head_kv, s + 15.0),
                )
                .tensor(
                    &format!("{p}.attn_v_conv_proj.weight"),
                    &[hidden as u64, (n_conv * n_head_kv) as u64],
                    dty,
                    dense(hidden * n_conv * n_head_kv, s + 16.0),
                );
        }
        if i > 0 {
            let nq = if swa { 1 } else { 3 };
            b = b.tensor(
                &format!("{p}.attn_res_query.weight"),
                &[hidden as u64, nq as u64],
                GgmlType::F32,
                f32b(hidden * nq, s + 17.0),
            );
        }
        if i == 1 {
            b = b.tensor(
                &format!("{p}.loop_msg_query.weight"),
                &[hidden as u64, 4],
                GgmlType::F32,
                f32b(hidden * 4, s + 18.0),
            );
            for (ci, cn) in ["q", "k", "v", "ffn"].iter().enumerate() {
                let cs = s + 20.0 + ci as f32 * 3.0;
                b = b
                    .tensor(
                        &format!("{p}.loop_{cn}_ctrl_down.weight"),
                        &[(2 * hidden) as u64, rank as u64],
                        dty,
                        dense(2 * hidden * rank, cs),
                    )
                    .tensor(
                        &format!("{p}.loop_{cn}_ctrl_gain.weight"),
                        &[rank as u64, hidden as u64],
                        dty,
                        dense(rank * hidden, cs + 1.0),
                    )
                    .tensor(
                        &format!("{p}.loop_{cn}_ctrl_forget.weight"),
                        &[rank as u64, hidden as u64],
                        dty,
                        dense(rank * hidden, cs + 2.0),
                    );
            }
        }
    }

    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-inkling2-loop-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("inkling2_loop.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic `inkling2_loop` GGUF with Q2_0 (type 42) + IQ3_S (type 21) MoE experts, looped
    /// core pass, SWA + full attention, and padded/unpadded vocab. Verifies loading, prefill vs
    /// incremental decode parity, and snapshot rollback via `truncate_seq`.
    #[test]
    fn synthetic_inkling2_loop_q2_0_and_iq3_s_prefill_decode_truncate_parity() {
        let vocab_unpad = 12usize;
        let path = build_synthetic_inkling2_loop_gguf("cpu");
        let dir = path.parent().unwrap().to_path_buf();

        let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        assert_eq!(be.info().vocab, vocab_unpad);

        let prompt = vec![1u32, 3, 5, 7, 2];
        let full = be
            .forward(&[ForwardItem {
                seq: 1,
                tokens: prompt.clone(),
                start_pos: 0,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        assert_eq!(full[0].len(), vocab_unpad);
        assert!(full[0].iter().all(|v| v.is_finite()));

        // Incremental 1-by-1 decode must match full prefill!
        let mut inc_last = vec![];
        for (pos, &tok) in prompt.iter().enumerate() {
            let r = be
                .forward(&[ForwardItem {
                    seq: 2,
                    tokens: vec![tok],
                    start_pos: pos,
                    block_table: vec![],
                    need_logits: pos + 1 == prompt.len(),
                    embed_overrides: vec![],
                }])
                .unwrap();
            if let Some(l) = r.into_iter().next() {
                inc_last = l;
            }
        }
        for (a, b) in full[0].iter().zip(&inc_last) {
            assert!((a - b).abs() < 1e-4, "inkling2_loop prefill vs decode mismatch: {a} vs {b}");
        }

        // Snapshot rollback via `truncate_seq` must reproduce the exact same logits when re-decoded!
        be.truncate_seq(2, 3);
        let _ = be
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![prompt[3]],
                start_pos: 3,
                block_table: vec![],
                need_logits: false,
                embed_overrides: vec![],
            }])
            .unwrap();
        let after_trunc = be
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![prompt[4]],
                start_pos: 4,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        for (a, b) in full[0].iter().zip(&after_trunc[0]) {
            assert!((a - b).abs() < 1e-4, "inkling2_loop truncate rollback mismatch: {a} vs {b}");
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
