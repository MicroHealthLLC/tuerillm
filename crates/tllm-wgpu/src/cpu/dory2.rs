//! NVIDIA Nemotron-Labs Dory2.0 (`dory2`) CPU reference: a looped hybrid of Gated DeltaProduct, NoPE GQA attention
//! and squared-ReLU MLP sublayers. Ported from llama.cpp's `src/models/dory2.cpp` (ggml-org/llama.cpp#32766) and
//! the vLLM `Dory2` model (`dory2.py`, `gated_delta_product.py`), arXiv 2610.12582.
//!
//! The 52 physical sublayers split into an input block (14), a recurrent block (24) that runs `K` times and an
//! output block (14). Every sublayer is one pre-norm residual block `x += gate * mixer(film(rms_norm(x)))` where
//! `film`/`gate` exist only for the recurrent and output blocks (loop conditioning):
//!
//! ```text
//! c_k      = cond_down(silu(cond_up([sincos(progress_k), sincos(budget)])))   progress_k = (k+1)/K, budget = K/max_loops
//! film(y)  = (1 + gamma_i(c)) * y + beta_i(c);  y += adapter_up(adapter_gate_i(c) * adapter_down(y))
//! gate     = 1 + gate_i(c)
//! loop k   : inp = state + input_h
//!            cur = inp                                        (k = 0)
//!            cur = (1 + entry_gamma(c)) * rms_norm(inp) + entry_beta(c) + input_mix(c) * input_h    (k > 0)
//!            cur = recurrent block(cur; c_k)
//!            new = state + sigmoid(state_update(inp)) * softplus(state_alpha) * (cur - state)
//!            state += (new - state) * ([k == 0] + exit_gate(c))
//! out      = output block(state; c_{K-1}) -> output_norm -> lm head
//! ```
//!
//! Gated DeltaProduct: each token carries `m` (= 3) key/value/beta triples that are applied as `m` sequential
//! delta-rule steps, the decay `exp(g)` acting on the first step only, the query reading the state after the last:
//!
//! ```text
//! [v_0..v_{m-1} | k_0..k_{m-1} | q] = silu(causal_conv1d([wv x | wk x | wq x]))    (k, q: L2-normalized; q * 1/sqrt(dk))
//! g = a_neg * softplus(alpha(x) + dt_bias);   beta_s = sigmoid(beta(x)_s)
//! S <- exp(g) S;  for s in 0..m:  S <- S + k_s (beta_s (v_s - S^T k_s))^T;      y = S^T q
//! out = ssm_out(rms_norm_group(y * silu(z)) * ssm_norm)            (z = attn_gate(x); groups = key heads)
//! ```
//!
//! State layout (shared with the GPU kernels): conv `[(d_conv - 1), conv_dim]` oldest row first with
//! `conv_dim = m*value_dim + (m+1)*key_dim`; delta state `[n_v_heads, dk, dv]` with `dv` fastest.
//!
//! The graph runs over *virtual layers*: input block, then the recurrent block once per loop, then the output
//! block, so the per-loop KV caches and recurrent states are ordinary per-layer slots of [`SeqState`].

use super::*;
use crate::config::DoryCfg;

/// `y = W x + b`.
pub(super) struct Lin {
    pub w: HostWeight,
    pub b: Vec<f32>,
}

impl Lin {
    fn load(g: &Gguf, plan: &TieredPlan, base: &str) -> Result<Self> {
        Ok(Self {
            w: HostWeight::load(g, &format!("{base}.weight"), plan)?,
            b: load_f32_vec(g, &format!("{base}.bias")).with_context(|| format!("{base}.bias"))?,
        })
    }

    fn apply(&self, g: &Gguf, x: &[f32], threads: usize) -> Result<Vec<f32>> {
        let mut y = self.w.matmul(g, &CpuOnlyAccel, x, 1, threads)?;
        anyhow::ensure!(y.len() == self.b.len(), "{}: bias length {} != {}", self.w.name, self.b.len(), y.len());
        y.iter_mut().zip(&self.b).for_each(|(v, b)| *v += b);
        Ok(y)
    }
}

/// Gated DeltaProduct sequence mixer of one physical layer.
pub(super) struct DeltaProductMixer {
    pub wq: HostWeight,
    pub wk: HostWeight,
    pub wv: HostWeight,
    /// `attn_gate.weight`: the output gate `z`.
    pub wz: HostWeight,
    pub w_alpha: HostWeight,
    pub w_beta: HostWeight,
    pub w_out: HostWeight,
    /// `-exp(A_log)` per value head.
    pub a_neg: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// Depthwise causal conv kernel `[conv_dim, d_conv]` row-major.
    pub conv_w: Vec<f32>,
    /// Gated group RMS-norm weight `[value_dim]`.
    pub norm_w: Vec<f32>,
    pub d_conv: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub householder: usize,
}

impl DeltaProductMixer {
    pub(super) fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_v_dim
    }
    pub(super) fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_k_dim
    }
    pub(super) fn conv_dim(&self) -> usize {
        self.householder * self.value_dim() + (self.householder + 1) * self.key_dim()
    }
    pub(super) fn conv_state_len(&self) -> usize {
        self.d_conv.saturating_sub(1) * self.conv_dim()
    }
    pub(super) fn state_len(&self) -> usize {
        self.n_v_heads * self.head_k_dim * self.head_v_dim
    }
}

/// Loop-conditioning heads of one recurrent / output block layer.
pub(super) struct LayerCond {
    pub gamma: Lin,
    pub beta: Lin,
    pub gate: Lin,
    /// `(adapter_gate, adapter_up, adapter_down)` when `loop_adapter_rank > 0`.
    pub adapter: Option<(Lin, HostWeight, HostWeight)>,
}

/// Conditioning vectors for one loop count `K` (all derived from the tiny conditioning MLP, so they are computed
/// once per `K` and shared by the CPU reference and the GPU graph).
pub(crate) struct DoryTable {
    /// Floats per layer row: `scale | shift | gate | adapter_gate` = `3 * hidden + rank`.
    pub row_len: usize,
    /// Rows `[loop 0: recurrent layers 0..n_rec | loop 1: ... | output layers]`.
    pub layer_rows: Vec<f32>,
    /// Per loop `[entry_scale | entry_shift | input_mix | exit_gate]` (`4 * hidden`; `input_mix` zeros when disabled).
    pub seam: Vec<f32>,
}

impl DoryTable {
    pub(crate) fn layer_row(&self, row: usize) -> &[f32] {
        &self.layer_rows[row * self.row_len..(row + 1) * self.row_len]
    }
    pub(crate) fn seam_row(&self, k: usize, hidden: usize) -> &[f32] {
        &self.seam[k * 4 * hidden..(k + 1) * 4 * hidden]
    }
}

pub(crate) struct Dory2Model {
    pub cfg: DoryCfg,
    cond_up: Lin,
    cond_down: Lin,
    entry_gamma: Lin,
    entry_beta: Lin,
    exit_gate: Lin,
    input_mix: Option<Lin>,
    pub(super) state_update: Lin,
    pub(crate) entry_norm: Vec<f32>,
    /// `softplus(state_alpha)`.
    pub(crate) alpha_sp: Vec<f32>,
    /// Per physical layer; `None` for the (unconditioned) input block.
    pub(super) layer_cond: Vec<Option<LayerCond>>,
    tables: Mutex<HashMap<usize, Arc<DoryTable>>>,
}

fn loop_embed(value: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let args: Vec<f32> = (0..half).map(|i| 100.0 * value * (-(100.0f32).ln() * i as f32 / half as f32).exp()).collect();
    args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).collect()
}

impl Dory2Model {
    fn load(gguf: &Gguf, cfg: &DesktopModelConfig, plan: &TieredPlan) -> Result<Self> {
        let d = cfg.dory.clone().context("dory2 metadata missing")?;
        let h = cfg.hidden;
        let lin = |n: &str| Lin::load(gguf, plan, n);
        let mut layer_cond = Vec::with_capacity(cfg.n_layers);
        for p in 0..cfg.n_layers {
            if p < d.n_input {
                layer_cond.push(None);
                continue;
            }
            let b = format!("blk.{p}");
            let adapter = if d.adapter_rank > 0 {
                Some((
                    lin(&format!("{b}.loop_adapter_gate"))?,
                    HostWeight::load(gguf, &format!("{b}.loop_adapter_up.weight"), plan)?,
                    HostWeight::load(gguf, &format!("{b}.loop_adapter_down.weight"), plan)?,
                ))
            } else {
                None
            };
            layer_cond.push(Some(LayerCond {
                gamma: lin(&format!("{b}.loop_gamma"))?,
                beta: lin(&format!("{b}.loop_beta"))?,
                gate: lin(&format!("{b}.loop_gate"))?,
                adapter,
            }));
        }
        let alpha_raw = load_f32_vec(gguf, "state_alpha.weight")?;
        anyhow::ensure!(alpha_raw.len() == h, "state_alpha.weight has {} entries, expected {h}", alpha_raw.len());
        Ok(Self {
            cond_up: lin("loop_cond_up")?,
            cond_down: lin("loop_cond_down")?,
            entry_gamma: lin("loop_entry_gamma")?,
            entry_beta: lin("loop_entry_beta")?,
            exit_gate: lin("loop_exit_gate")?,
            input_mix: if d.input_mixing { Some(lin("loop_input_mix")?) } else { None },
            state_update: lin("state_update")?,
            entry_norm: load_f32_vec(gguf, "loop_entry_norm.weight")?,
            alpha_sp: alpha_raw.iter().map(|&v| softplus_f32(v)).collect(),
            layer_cond,
            cfg: d,
            tables: Mutex::new(HashMap::new()),
        })
    }

    /// Loop-conditioning vectors for a `k`-loop forward (cached).
    pub(crate) fn table(&self, gguf: &Gguf, threads: usize, k: usize) -> Result<Arc<DoryTable>> {
        if let Some(t) = self.tables.lock().unwrap_or_else(|e| e.into_inner()).get(&k) {
            return Ok(t.clone());
        }
        let t = Arc::new(self.build_table(gguf, threads, k)?);
        self.tables.lock().unwrap_or_else(|e| e.into_inner()).insert(k, t.clone());
        Ok(t)
    }

    fn build_table(&self, g: &Gguf, th: usize, k_loops: usize) -> Result<DoryTable> {
        let d = &self.cfg;
        let h = self.entry_norm.len();
        let budget = k_loops.min(d.max_loops) as f32 / d.max_loops as f32;
        let conds: Vec<Vec<f32>> = (0..k_loops)
            .map(|k| {
                let mut e = loop_embed((k + 1) as f32 / k_loops as f32, d.n_cond);
                e.extend(loop_embed(budget, d.n_cond));
                let mut c = self.cond_up.apply(g, &e, th)?;
                c.iter_mut().for_each(|v| *v = silu(*v));
                self.cond_down.apply(g, &c, th)
            })
            .collect::<Result<_>>()?;
        let row_len = 3 * h + d.adapter_rank;
        let mut layer_rows = Vec::with_capacity((k_loops * d.n_recurrent + d.n_output) * row_len);
        let mut push_row = |lc: &LayerCond, c: &[f32]| -> Result<()> {
            layer_rows.extend(lc.gamma.apply(g, c, th)?.iter().map(|v| 1.0 + v));
            layer_rows.extend(lc.beta.apply(g, c, th)?);
            layer_rows.extend(lc.gate.apply(g, c, th)?.iter().map(|v| 1.0 + v));
            if let Some((ag, _, _)) = &lc.adapter {
                layer_rows.extend(ag.apply(g, c, th)?);
            }
            Ok(())
        };
        for c in &conds {
            for i in 0..d.n_recurrent {
                push_row(self.layer_cond[d.n_input + i].as_ref().context("missing loop conditioning")?, c)?;
            }
        }
        for j in 0..d.n_output {
            let lc = self.layer_cond[d.n_input + d.n_recurrent + j].as_ref().context("missing loop conditioning")?;
            push_row(lc, &conds[k_loops - 1])?;
        }
        let mut seam = Vec::with_capacity(k_loops * 4 * h);
        for (k, c) in conds.iter().enumerate() {
            seam.extend(self.entry_gamma.apply(g, c, th)?.iter().map(|v| 1.0 + v));
            seam.extend(self.entry_beta.apply(g, c, th)?);
            match &self.input_mix {
                Some(im) => seam.extend(im.apply(g, c, th)?),
                None => seam.extend(std::iter::repeat_n(0.0, h)),
            }
            let prior = if k == 0 { 1.0 } else { 0.0 };
            seam.extend(self.exit_gate.apply(g, c, th)?.iter().map(|v| prior + v));
        }
        Ok(DoryTable { row_len, layer_rows, seam })
    }
}

/// Physical layers, the Dory2 model, virtual KV widths, virtual initial recurrent states and snapshot bytes.
type Dory2Loaded = (Vec<DesktopLayer>, Dory2Model, Vec<usize>, Vec<Option<LayerRecurrentState>>, usize);

/// Load the 52 physical layers plus the loop machinery. Returns `(layers, model, kv_dims, initial_recurrent, snapshot_bytes)`
/// with the per-virtual-layer tables sized for the model's native loop count.
pub(super) fn load(gguf: &Gguf, cfg: &DesktopModelConfig, plan: &TieredPlan) -> Result<Dory2Loaded> {
    let d = cfg.dory.as_ref().context("dory2 metadata missing")?;
    let model = Dory2Model::load(gguf, cfg, plan)?;
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for p in 0..cfg.n_layers {
        let b = format!("blk.{p}");
        let norm = load_f32_vec(gguf, &format!("{b}.attn_norm.weight"))
            .with_context(|| format!("missing attn_norm on Dory2 layer {p}"))?;
        let mut layer = DesktopLayer {
            has_pre_attn_norm: true,
            attn_norm_w: norm.clone(),
            attn_norm_b: None,
            mixer: MixerProj::None,
            post_attn_norm_w: None,
            post_attn_norm_b: None,
            ffn_norm_w: None,
            ffn_norm_b: None,
            ffn: FfnProj::None,
            post_ffn_norm_w: None,
            post_ffn_norm_b: None,
        };
        match d.pattern[p] {
            'M' => {
                let m = d.householder;
                let (nk, nv) = (cfg.ssm_n_group, cfg.ssm_dt_rank);
                let (dk, dv) = (cfg.ssm_d_state, cfg.ssm_d_inner / nv.max(1));
                anyhow::ensure!(
                    nk > 0 && nv.is_multiple_of(nk) && cfg.ssm_d_inner.is_multiple_of(nv) && cfg.ssm_d_conv >= 2,
                    "layer {p}: inconsistent Gated DeltaProduct geometry"
                );
                let mx = DeltaProductMixer {
                    wq: HostWeight::load(gguf, &format!("{b}.attn_q.weight"), plan)?,
                    wk: HostWeight::load(gguf, &format!("{b}.attn_k.weight"), plan)?,
                    wv: HostWeight::load(gguf, &format!("{b}.attn_v.weight"), plan)?,
                    wz: HostWeight::load(gguf, &format!("{b}.attn_gate.weight"), plan)?,
                    w_alpha: HostWeight::load(gguf, &format!("{b}.ssm_alpha.weight"), plan)?,
                    w_beta: HostWeight::load(gguf, &format!("{b}.ssm_beta.weight"), plan)?,
                    w_out: HostWeight::load(gguf, &format!("{b}.ssm_out.weight"), plan)?,
                    a_neg: load_f32_vec(gguf, &format!("{b}.ssm_a"))?,
                    dt_bias: load_f32_vec(gguf, &format!("{b}.ssm_dt.bias"))?,
                    conv_w: load_f32_vec(gguf, &format!("{b}.ssm_conv1d.weight"))?,
                    norm_w: load_f32_vec(gguf, &format!("{b}.ssm_norm.weight"))?,
                    d_conv: cfg.ssm_d_conv,
                    n_k_heads: nk,
                    n_v_heads: nv,
                    head_k_dim: dk,
                    head_v_dim: dv,
                    householder: m,
                };
                let (vd, kd, cd) = (mx.value_dim(), mx.key_dim(), mx.conv_dim());
                anyhow::ensure!(
                    mx.wq.n_out == kd
                        && mx.wk.n_out == m * kd
                        && mx.wv.n_out == m * vd
                        && mx.wz.n_out == vd
                        && mx.w_alpha.n_out == nv
                        && mx.w_beta.n_out == m * nv
                        && mx.w_out.n_in == vd
                        && mx.w_out.n_out == cfg.hidden
                        && mx.a_neg.len() == nv
                        && mx.dt_bias.len() == nv
                        && mx.conv_w.len() == cd * mx.d_conv
                        && mx.norm_w.len() == vd,
                    "layer {p}: Gated DeltaProduct tensor shapes do not match the metadata"
                );
                layer.mixer = MixerProj::DeltaProduct(mx);
            }
            '*' => {
                let n_kv = cfg.n_kv_heads_per_layer.get(p).copied().unwrap_or(cfg.n_kv_heads).max(1);
                layer.mixer = MixerProj::Attention(AttentionMixer {
                    n_kv_heads: n_kv,
                    qkv: QkvProj::Separate {
                        wq: HostWeight::load(gguf, &format!("{b}.attn_q.weight"), plan)?,
                        wk: HostWeight::load(gguf, &format!("{b}.attn_k.weight"), plan)?,
                        wv: HostWeight::load(gguf, &format!("{b}.attn_v.weight"), plan)?,
                        bq: None,
                        bk: None,
                        bv: None,
                    },
                    q_norm: None,
                    k_norm: None,
                    attn_gate: None,
                    wo: HostWeight::load(gguf, &format!("{b}.attn_output.weight"), plan)?,
                    bo: None,
                    vres_blend: None,
                    mimo: None,
                });
            }
            _ => {
                // Squared-ReLU MLP: the block's single pre-norm is the FFN norm and there is no mixer.
                layer.has_pre_attn_norm = false;
                layer.ffn_norm_w = Some(norm);
                layer.ffn = FfnProj::Dense {
                    gate: None,
                    up: HostWeight::load(gguf, &format!("{b}.ffn_up.weight"), plan)?,
                    down: HostWeight::load(gguf, &format!("{b}.ffn_down.weight"), plan)?,
                    b_up: None,
                    b_down: None,
                    fused_gate_up: false,
                };
            }
        }
        layers.push(layer);
    }

    let (mut kv_dims, mut initial, mut snap) = (Vec::new(), Vec::new(), 0usize);
    for v in 0..d.n_virtual() {
        let p = d.physical(v);
        match &layers[p].mixer {
            MixerProj::Attention(a) => {
                kv_dims.push(if d.cache_slot(v) == v { a.n_kv_heads * cfg.head_dim } else { 0 });
                initial.push(None);
            }
            MixerProj::DeltaProduct(mx) => {
                kv_dims.push(0);
                snap += (mx.conv_state_len() + mx.state_len()) * std::mem::size_of::<f32>();
                initial.push(Some(LayerRecurrentState {
                    conv: vec![0.0; mx.conv_state_len()],
                    delta_s: vec![0.0; mx.state_len()],
                }));
            }
            _ => {
                kv_dims.push(0);
                initial.push(None);
            }
        }
    }
    Ok((layers, model, kv_dims, initial, snap))
}

impl CpuGgufBackend {
    /// Whether this is a Dory2.0 (looped) model.
    pub(crate) fn is_dory2(&self) -> bool {
        self.dory2.is_some()
    }

    /// The engine-wide default loop count: `TLLM_LOOPS` (clamped to `1..=num_loops`) or the model's native count.
    pub(crate) fn dory_default_loops(&self) -> usize {
        let native = self.dory2.as_ref().map_or(1, |m| m.cfg.n_loops);
        std::env::var("TLLM_LOOPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(native, |k| k.clamp(1, native))
    }

    /// Loop count of `seq` (its override, else the default).
    pub(crate) fn dory_seq_loops(&self, seq: SeqId) -> usize {
        self.seq_loops.get(&seq).copied().unwrap_or_else(|| self.dory_default_loops())
    }

    /// Set the loop count (`1..=num_loops`) of a sequence that has not started computing yet; later calls are ignored
    /// because the per-loop caches and recurrent states of a running sequence are specific to its `K`.
    pub(crate) fn dory_set_seq_loops(&mut self, seq: SeqId, loops: usize) {
        let Some(m) = self.dory2.as_ref() else { return };
        let started = self.kv_caches.get(&seq).is_some_and(|c| c.len > 0);
        if !started {
            self.seq_loops.insert(seq, loops.clamp(1, m.cfg.n_loops));
        }
    }

    pub(crate) fn dory_table(&self, loops: usize) -> Result<Arc<DoryTable>> {
        let m = self.dory2.as_ref().context("not a Dory2 model")?;
        m.table(&self.gguf, self.n_threads, loops)
    }

    /// Gated DeltaProduct mixer over `t_n` tokens (`inp` = pre-normed rows `[t_n, hidden]`); returns `[t_n, hidden]`.
    pub(super) fn run_delta_product(
        &self,
        dp: &DeltaProductMixer,
        state: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let (m, nk, nv, dk, dv) = (dp.householder, dp.n_k_heads, dp.n_v_heads, dp.head_k_dim, dp.head_v_dim);
        let (vd, kd, cd) = (dp.value_dim(), dp.key_dim(), dp.conv_dim());
        let hist = dp.d_conv - 1;
        let group = nv / nk;
        let q_scale = 1.0 / (dk as f32).sqrt();
        let th = self.n_threads;
        let v_all = dp.wv.matmul(&self.gguf, accel, inp, t_n, th)?;
        let k_all = dp.wk.matmul(&self.gguf, accel, inp, t_n, th)?;
        let q_all = dp.wq.matmul(&self.gguf, accel, inp, t_n, th)?;
        let z_all = dp.wz.matmul(&self.gguf, accel, inp, t_n, th)?;
        let a_all = dp.w_alpha.matmul(&self.gguf, accel, inp, t_n, th)?;
        let b_all = dp.w_beta.matmul(&self.gguf, accel, inp, t_n, th)?;

        let mut y_all = vec![0.0f32; t_n * vd];
        let mut mixed = vec![0.0f32; cd];
        let mut conv_out = vec![0.0f32; cd];
        let mut kvm = vec![0.0f32; dv];
        let mut yh = vec![0.0f32; dv];
        for t in 0..t_n {
            mixed[..m * vd].copy_from_slice(&v_all[t * m * vd..(t + 1) * m * vd]);
            mixed[m * vd..m * vd + m * kd].copy_from_slice(&k_all[t * m * kd..(t + 1) * m * kd]);
            mixed[m * vd + m * kd..].copy_from_slice(&q_all[t * kd..(t + 1) * kd]);
            for c in 0..cd {
                let w = &dp.conv_w[c * dp.d_conv..(c + 1) * dp.d_conv];
                let mut acc = 0.0f32;
                for j in 0..hist {
                    acc += w[j] * state.conv[j * cd + c];
                }
                acc += w[hist] * mixed[c];
                conv_out[c] = silu(acc);
                for j in 0..hist.saturating_sub(1) {
                    state.conv[j * cd + c] = state.conv[(j + 1) * cd + c];
                }
                if hist > 0 {
                    state.conv[(hist - 1) * cd + c] = mixed[c];
                }
            }
            // L2-normalize the m key blocks and the query per key head (eps clamp 1e-6); query scaled by 1/sqrt(dk).
            for hh in 0..(m + 1) * nk {
                let off = m * vd + hh * dk;
                let blk = &mut conv_out[off..off + dk];
                let n = blk.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
                let inv = if hh >= m * nk { q_scale / n } else { 1.0 / n };
                blk.iter_mut().for_each(|v| *v *= inv);
            }
            let q_off = m * vd + m * kd;
            for vh in 0..nv {
                let kh = (vh / group).min(nk - 1);
                let dt_in = a_all[t * nv + vh] + dp.dt_bias[vh];
                let decay = (dp.a_neg[vh] * softplus_f32(dt_in)).exp();
                let s_mat = &mut state.delta_s[vh * dk * dv..(vh + 1) * dk * dv];
                for s in 0..m {
                    if s == 0 {
                        s_mat.iter_mut().for_each(|v| *v *= decay);
                    }
                    let beta = sigmoid_f32(b_all[t * m * nv + s * nv + vh]);
                    let k_h = &conv_out[m * vd + s * kd + kh * dk..m * vd + s * kd + (kh + 1) * dk];
                    let v_h = &conv_out[s * vd + vh * dv..s * vd + (vh + 1) * dv];
                    kvm.fill(0.0);
                    for i in 0..dk {
                        let kv = k_h[i];
                        for j in 0..dv {
                            kvm[j] += s_mat[i * dv + j] * kv;
                        }
                    }
                    for i in 0..dk {
                        let kv = k_h[i];
                        for j in 0..dv {
                            s_mat[i * dv + j] += kv * (beta * (v_h[j] - kvm[j]));
                        }
                    }
                }
                let q_h = &conv_out[q_off + kh * dk..q_off + (kh + 1) * dk];
                yh.fill(0.0);
                for i in 0..dk {
                    let qv = q_h[i];
                    for j in 0..dv {
                        yh[j] += s_mat[i * dv + j] * qv;
                    }
                }
                y_all[t * vd + vh * dv..t * vd + (vh + 1) * dv].copy_from_slice(&yh);
            }
            // Gate then group RMS norm: groups are the key heads (`value_dim / n_k_heads` channels each).
            let gs = vd / nk;
            let row = &mut y_all[t * vd..(t + 1) * vd];
            for (i, v) in row.iter_mut().enumerate() {
                *v *= silu(z_all[t * vd + i]);
            }
            for g in 0..nk {
                let seg = &mut row[g * gs..(g + 1) * gs];
                rms_norm(seg, &dp.norm_w[g * gs..(g + 1) * gs], self.cfg.eps);
            }
        }
        dp.w_out.matmul(&self.gguf, accel, &y_all, t_n, th)
    }

    /// One Dory2 sublayer (`v` = virtual index) on `x` `[t_n, hidden]`; `cond` is the conditioning row of the
    /// recurrent / output block layers.
    #[allow(clippy::too_many_arguments)]
    fn dory_layer(
        &self,
        cache: &mut SeqState,
        accel: &dyn ComputeAccel,
        v: usize,
        x: &mut [f32],
        t_n: usize,
        start_pos: usize,
        cond: Option<&[f32]>,
    ) -> Result<()> {
        let m = self.dory2.as_ref().context("not a Dory2 model")?;
        let d = &m.cfg;
        let h = self.cfg.hidden;
        let p = d.physical(v);
        let lw = &self.layers[p];
        let norm_w = lw.ffn_norm_w.as_deref().unwrap_or(&lw.attn_norm_w);
        let mut xn = self.apply_norm(accel, x, norm_w, None, t_n, h, self.cfg.eps)?;
        let lc = m.layer_cond[p].as_ref();
        if let (Some(c), Some(lc)) = (cond, lc) {
            let (scale, rest) = c.split_at(h);
            let (shift, rest) = rest.split_at(h);
            let (_gate, agate) = rest.split_at(h);
            for r in 0..t_n {
                for i in 0..h {
                    xn[r * h + i] = xn[r * h + i] * scale[i] + shift[i];
                }
            }
            if let Some((_, up, down)) = &lc.adapter {
                let rank = d.adapter_rank;
                let mut a = down.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                for r in 0..t_n {
                    for i in 0..rank {
                        a[r * rank + i] *= agate[i];
                    }
                }
                let u = up.matmul(&self.gguf, accel, &a, t_n, self.n_threads)?;
                xn.iter_mut().zip(&u).for_each(|(a, b)| *a += b);
            }
        }
        let mut o = match &lw.mixer {
            MixerProj::Attention(attn) => {
                let (n_qh, hd) = (self.cfg.n_q_heads, self.cfg.head_dim);
                let n_kvh = attn.n_kv_heads;
                let kv_dim = n_kvh * hd;
                let (q, _, k, vv) = self.project_qkv(attn, accel, &xn, t_n, None)?;
                let slot = d.cache_slot(v);
                let need = (start_pos + t_n) * kv_dim;
                if cache.k[slot].len() < need {
                    cache.k[slot].resize(need, 0.0);
                    cache.v[slot].resize(need, 0.0);
                }
                cache.k[slot][start_pos * kv_dim..need].copy_from_slice(&k);
                cache.v[slot][start_pos * kv_dim..need].copy_from_slice(&vv);
                let ao = Self::causal_attention(
                    &self.cfg,
                    accel,
                    &q,
                    &cache.k[slot],
                    &cache.v[slot],
                    t_n,
                    start_pos,
                    n_qh,
                    n_kvh,
                    None,
                )?;
                attn.wo.matmul(&self.gguf, accel, &ao, t_n, self.n_threads)?
            }
            MixerProj::DeltaProduct(dp) => {
                let mut rec = cache.recurrent[v].take().context("missing DeltaProduct state")?;
                let res = self.run_delta_product(dp, &mut rec, accel, &xn, t_n);
                cache.recurrent[v] = Some(rec);
                res?
            }
            _ => self.run_ffn(lw, accel, &xn, t_n)?,
        };
        if let Some(c) = cond {
            let gate = &c[2 * h..3 * h];
            for r in 0..t_n {
                for i in 0..h {
                    o[r * h + i] *= gate[i];
                }
            }
        }
        add_assign(x, &o);
        Ok(())
    }

    /// Dory2 forward of one chunk: prefill, decode, or (with `all_logits`) verify. Recurrent layers keep one state
    /// snapshot per call (the caller steps verify chunks one token at a time, see `forward_one_with_opts`).
    pub(crate) fn forward_dory2(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let h = self.cfg.hidden;
        let default_loops = self.dory_default_loops();
        let k_loops = *self.seq_loops.entry(it.seq).or_insert(default_loops);
        let table = self.dory_table(k_loops)?;
        let mut x = vec![0.0f32; t_n * h];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        for (off, flat) in &it.embed_overrides {
            for s in 0..flat.len() / h.max(1) {
                if off + s < t_n {
                    x[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                }
            }
        }
        let n_virtual = self.kv_dims.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_virtual, &self.initial_recurrent));
        if cache.len > it.start_pos {
            cache.truncate(it.start_pos, &self.kv_dims, self.has_recurrent, &self.initial_recurrent);
        }
        let res = self.dory_forward_layers(&mut cache, accel, it, &table, x, k_loops, all_logits);
        if res.is_ok() {
            cache.len = it.start_pos + t_n;
            if self.has_recurrent {
                cache.save_snapshot(cache.len, self.max_recurrent_snapshots);
            }
        }
        self.kv_caches.insert(it.seq, cache);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn dory_forward_layers(
        &self,
        cache: &mut SeqState,
        accel: &dyn ComputeAccel,
        it: &ForwardItem,
        table: &DoryTable,
        mut x: Vec<f32>,
        k_loops: usize,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let m = self.dory2.as_ref().context("not a Dory2 model")?;
        let d = &m.cfg;
        let (t_n, h) = (it.tokens.len(), self.cfg.hidden);
        let sp = it.start_pos;
        for v in 0..d.n_input {
            self.dory_layer(cache, accel, v, &mut x, t_n, sp, None)?;
        }
        let input_h = x.clone();
        let mut state = x.clone();
        for k in 0..k_loops {
            let seam = table.seam_row(k, h);
            let (e_scale, rest) = seam.split_at(h);
            let (e_shift, rest) = rest.split_at(h);
            let (mix, exit_gate) = rest.split_at(h);
            let loop_input: Vec<f32> = state.iter().zip(&input_h).map(|(a, b)| a + b).collect();
            let mut cur = loop_input.clone();
            if k > 0 {
                cur = self.apply_norm(accel, &loop_input, &m.entry_norm, None, t_n, h, self.cfg.eps)?;
                for r in 0..t_n {
                    for i in 0..h {
                        let j = r * h + i;
                        cur[j] = cur[j] * e_scale[i] + e_shift[i];
                        if d.input_mixing {
                            cur[j] += input_h[j] * mix[i];
                        }
                    }
                }
            }
            for i in 0..d.n_recurrent {
                let v = d.n_input + k * d.n_recurrent + i;
                self.dory_layer(cache, accel, v, &mut cur, t_n, sp, Some(table.layer_row(k * d.n_recurrent + i)))?;
            }
            let lin = m.state_update.apply_rows(&self.gguf, accel, &loop_input, t_n, self.n_threads)?;
            for r in 0..t_n {
                for i in 0..h {
                    let j = r * h + i;
                    let beta = sigmoid_f32(lin[j]) * m.alpha_sp[i];
                    let new_state = state[j] + beta * (cur[j] - state[j]);
                    state[j] += (new_state - state[j]) * exit_gate[i];
                }
            }
        }
        let mut x = state;
        let out0 = d.n_input + d.n_loops * d.n_recurrent;
        for j in 0..d.n_output {
            let row = table.layer_row(k_loops * d.n_recurrent + j);
            self.dory_layer(cache, accel, out0 + j, &mut x, t_n, sp, Some(row))?;
        }
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let vocab = self.cfg.vocab;
        let rows_in = if all_logits { &x[..] } else { &x[(t_n - 1) * h..t_n * h] };
        let flat = self.score_lm_head(accel, rows_in, if all_logits { t_n } else { 1 })?;
        Ok((flat.chunks_exact(vocab).map(|c| c.to_vec()).collect(), None))
    }
}

impl Lin {
    fn apply_rows(
        &self,
        g: &Gguf,
        accel: &dyn ComputeAccel,
        x: &[f32],
        rows: usize,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let mut y = self.w.matmul(g, accel, x, rows, threads)?;
        let n = self.b.len();
        for r in 0..rows {
            y[r * n..(r + 1) * n].iter_mut().zip(&self.b).for_each(|(v, b)| *v += b);
        }
        Ok(y)
    }
}
