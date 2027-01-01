//! GLM-5.3-Flash (`Arch::Glm5`, `glm5-next` / `glm5_next`) reference forward pass and GPU descriptor.
//!
//! Matches `crates/tllm-cuda/src/glm5.rs`:
//! - Excludes `nextn_predict_layers` from `block_count` (45 trunk layers on `GLM-5.3-Flash`).
//! - Layer mix: `attention.recurrent_layers` bool array, or `attention.head_count_kv` (`0` = KDA),
//!   else 3:1 fallback (every 4th layer is MLA).
//! - 4-stream Sinkhorn hyper-connections (`HcMode::Immediate`, `HcHeadMode::Mean`,
//!   `hyper_connection.count == 4`, `sinkhorn_iterations == 20`, `epsilon == 1e-6`), matching
//!   `gpu_dsv4_shaders::{DS_RMS_WGSL, DS_HC_SPLIT_WGSL, DS_PRE_NORM_WGSL, DS_HC_POST_WGSL}`.
//! - KDA (Kimi-Delta-Attention) with optional low-rank `ssm_f_b.weight` / `ssm_g_b.weight` adapters
//!   and `ssm_a` sign normalization (negate when all values are negative, `glm5.rs:1405-1419`).
//! - Absorbed MLA with NoPE (`rope.dimension_count == 0`) or norm-pair RoPE, optional `attn_gate.weight`
//!   (dense causal attention over latent KV cache matching `glm5.rs:2548-2550`).
//! - Leading dense SwiGLU layers + group-limited MoE (`expert_gating_func`: `1` = softmax,
//!   `2` = sigmoid, `4` = sqrt-softplus), optional `exp_probs_b.bias`, `expert_weights_norm`,
//!   `expert_weights_scale`, per-layer `swiglu_clamp_exp` / `swiglu_clamp_shexp`, and optional
//!   shared expert.

use super::*;
use tllm_gguf::Value;

/// Normalize KDA `ssm_a`: `glm5-next` GGUFs store `-exp(A_log)` (all negative), while `bailingmoe3`
/// and `LING_KDA_STEP_WGSL` expect `+exp(A_log)` in `exp(lower_bound * sigmoid((f + dt) * a[h]))`.
/// Matches `crates/tllm-cuda/src/glm5.rs:1405-1419`. Returns `(normalized, was_negated)`.
pub(crate) fn normalize_ssm_a(a: Vec<f32>) -> (Vec<f32>, bool) {
    if a.iter().copied().fold(f32::NEG_INFINITY, f32::max) < 0.0 {
        (a.into_iter().map(|v| -v).collect(), true)
    } else {
        (a, false)
    }
}

#[inline]
fn swiglu_clamped_vec(gate: &[f32], up: &[f32], clamp: f32) -> Vec<f32> {
    if clamp > 0.0 {
        gate.iter().zip(up).map(|(&g, &u)| silu(g.min(clamp)) * u.clamp(-clamp, clamp)).collect()
    } else {
        gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
    }
}

fn l2_unit(v: &mut [f32], eps: f32) {
    let ss = v.iter().map(|x| x * x).sum::<f32>();
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v {
        *x *= inv;
    }
}

/// Consecutive-pair ("norm") RoPE over the first `n_rot` entries (no-op when `n_rot == 0`).
fn rope_norm_pairs(v: &mut [f32], pos: usize, n_rot: usize, base: f64) {
    let half = n_rot / 2;
    for i in 0..half {
        let inv = 1.0 / base.powf((2 * i) as f64 / n_rot as f64);
        let ang = pos as f64 * inv;
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let (x0, x1) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

/// `hc_split` + Sinkhorn matching `gpu_dsv4_shaders::DS_HC_SPLIT_WGSL` and `dsv4_hc_split_f32`.
/// `mm` is `[24]` raw linear outputs, `hcw` is `base[24] | scale[3]`.
/// Returns `mix[24] = pre[4] | post[4] | comb[16]` with `comb[dst + 4 * src]`.
pub(crate) fn hc_split_sinkhorn(mm: &[f32], hcw: &[f32], iters: usize, eps: f32) -> [f32; 24] {
    let mut mix = [0.0f32; 24];
    for i in 0..4 {
        mix[i] = sigmoid_f32(mm[i] * hcw[24] + hcw[i]) + eps;
        mix[4 + i] = 2.0 * sigmoid_f32(mm[4 + i] * hcw[25] + hcw[4 + i]);
    }
    let mut c = [0.0f32; 16];
    for i in 0..16 {
        c[i] = mm[8 + i] * hcw[26] + hcw[8 + i];
    }
    for s in 0..4 {
        let mx = (0..4).map(|d| c[s * 4 + d]).fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for d in 0..4 {
            let e = (c[s * 4 + d] - mx).exp();
            c[s * 4 + d] = e;
            sum += e;
        }
        for d in 0..4 {
            c[s * 4 + d] = c[s * 4 + d] / sum + eps;
        }
    }
    for it in 0..iters {
        if it > 0 {
            for s in 0..4 {
                let mut sm = eps;
                for d in 0..4 {
                    sm += c[d + 4 * s];
                }
                for d in 0..4 {
                    c[d + 4 * s] /= sm;
                }
            }
        }
        for d in 0..4 {
            let mut sm = eps;
            for s in 0..4 {
                sm += c[d + 4 * s];
            }
            for s in 0..4 {
                c[d + 4 * s] /= sm;
            }
        }
    }
    mix[8..24].copy_from_slice(&c);
    mix
}

/// Group-limited MoE router supporting `gating_func`:
/// - `1` = softmax
/// - `2` = sigmoid
/// - `4` = `sqrt(softplus(logit))` (exact match to `MOE_ROUTE_WGSL` when `use_sigmoid == 2`)
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_experts_glm5(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    gating_func: u64,
    groups: usize,
    groups_used: usize,
    norm_weights: bool,
    weights_scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let probs: Vec<f32> = match gating_func {
        1 => {
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
            let sum = exps.iter().sum::<f32>().max(1e-12);
            for e in &mut exps {
                *e /= sum;
            }
            exps
        }
        4 => logits
            .iter()
            .map(|&lg| {
                let sp = if lg > 20.0 { lg } else { (1.0 + lg.exp()).ln() };
                sp.sqrt()
            })
            .collect(),
        _ => logits.iter().map(|&lg| sigmoid_f32(lg)).collect(),
    };
    let rank: Vec<f32> = probs.iter().enumerate().map(|(i, &p)| p + bias.get(i).copied().unwrap_or(0.0)).collect();
    let per = n / groups.max(1);
    let mut keep = vec![true; n];
    if groups > 1 && per >= 2 {
        let mut gs: Vec<(usize, f32)> = (0..groups)
            .map(|g| {
                let mut top = [f32::NEG_INFINITY; 2];
                for &r in &rank[g * per..(g + 1) * per] {
                    if r > top[0] {
                        top[1] = top[0];
                        top[0] = r;
                    } else if r > top[1] {
                        top[1] = r;
                    }
                }
                (g, top[0] + top[1])
            })
            .collect();
        gs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        keep.fill(false);
        for &(g, _) in gs.iter().take(groups_used.max(1).min(groups)) {
            keep[g * per..(g + 1) * per].fill(true);
        }
    }
    let mut scored: Vec<(usize, f32, f32)> = (0..n).filter(|&i| keep[i]).map(|i| (i, rank[i], probs[i])).collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(top_k.min(n));
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    if norm_weights {
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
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

struct HcW {
    fn_w: HostWeight,
    /// `base[24] | scale[3]` (27 floats).
    hcw: Vec<f32>,
}

enum QProj {
    Plain(HostWeight),
    Lora { a: HostWeight, norm: Vec<f32>, b: HostWeight },
}

struct KdaW {
    q: HostWeight,
    k: HostWeight,
    v: HostWeight,
    conv_q: Vec<f32>,
    conv_k: Vec<f32>,
    conv_v: Vec<f32>,
    f_a: HostWeight,
    f_b: Option<HostWeight>,
    g_a: HostWeight,
    g_b: Option<HostWeight>,
    beta: HostWeight,
    a: Vec<f32>,
    dt_b: Vec<f32>,
    o_norm: Vec<f32>,
    out: HostWeight,
}

struct MlaW {
    q: QProj,
    kv_a: HostWeight,
    kv_norm: Vec<f32>,
    /// `[head][latent][nope]`.
    k_b: Vec<f32>,
    /// `[head][v][latent]`.
    v_b: Vec<f32>,
    gate: Option<HostWeight>,
    out: HostWeight,
}

#[allow(clippy::large_enum_variant)]
enum Glm5Mix {
    Kda(KdaW),
    Mla(MlaW),
}

#[allow(clippy::large_enum_variant)]
enum Glm5Ffn {
    Dense {
        gate: HostWeight,
        up: HostWeight,
        down: HostWeight,
    },
    Moe {
        router: HostWeight,
        bias: Vec<f32>,
        has_bias: bool,
        gate_exps: HostExpertBank,
        up_exps: HostExpertBank,
        down_exps: HostExpertBank,
        shared: Option<(HostWeight, HostWeight, HostWeight)>,
        n_ff: usize,
        n_ff_shared: usize,
    },
}

struct Glm5Layer {
    attn_norm: Vec<f32>,
    hc_attn: HcW,
    mix: Glm5Mix,
    ffn_norm: Vec<f32>,
    hc_ffn: HcW,
    ffn: Glm5Ffn,
    clamp_exp: f32,
    clamp_shared: f32,
}

pub(crate) struct Glm5Model {
    layers: Vec<Glm5Layer>,
    pub(crate) hc: usize,
    pub(crate) sinkhorn: usize,
    pub(crate) hc_eps: f32,
    pub(crate) n_head: usize,
    pub(crate) kda_dim: usize,
    pub(crate) d_conv: usize,
    pub(crate) lower_bound: f32,
    pub(crate) qk_nope: usize,
    pub(crate) qk_rope: usize,
    pub(crate) v_head: usize,
    pub(crate) kv_lora: usize,
    pub(crate) rope_base: f64,
    pub(crate) n_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) n_groups: usize,
    pub(crate) groups_used: usize,
    pub(crate) gating_func: u64,
    pub(crate) norm_weights: bool,
    pub(crate) weights_scale: f32,
    pub(crate) kv_dims: Vec<usize>,
    pub(crate) initial: Vec<Option<LayerRecurrentState>>,
    pub(crate) snapshot_bytes: usize,
}

impl Glm5Model {
    fn d_inner(&self) -> usize {
        self.n_head * self.kda_dim
    }
    fn kv_row(&self) -> usize {
        self.kv_lora + self.qk_rope
    }

    pub(crate) fn load(
        gguf: &Gguf,
        cfg: &DesktopModelConfig,
        plan: &TieredPlan,
        next_bank_id: &mut usize,
        defer_ram: bool,
    ) -> Result<Self> {
        let gu = |k: &str| gguf.arch_key(k).and_then(Value::as_u64);
        let gf = |k: &str| gguf.arch_key(k).and_then(Value::as_f64);

        let block_count = gu("block_count").context("glm5: missing block_count")? as usize;
        let n_layers = cfg.n_layers;
        let n = cfg.hidden;
        let arr_f = |k: &str| -> Vec<f32> {
            match gguf.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
                Some(v) => vec![v.as_f64().unwrap_or(0.0) as f32; block_count],
                _ => vec![],
            }
        };

        let hc = gu("hyper_connection.count").unwrap_or(4) as usize;
        anyhow::ensure!(hc == 4, "glm5: only 4 hyper-connection streams are supported (got {hc})");
        let sinkhorn = gu("hyper_connection.sinkhorn_iterations").unwrap_or(20) as usize;
        let hc_eps = gf("hyper_connection.epsilon").unwrap_or(1e-6) as f32;

        let n_head = cfg.n_q_heads;
        let kda_dim = gu("kda.head_dim").unwrap_or(128) as usize;
        let d_conv = cfg.ssm_d_conv;
        let lower_bound = gf("kda.gate_lower_bound").unwrap_or(-5.0) as f32;
        anyhow::ensure!(lower_bound < 0.0, "glm5: kda.gate_lower_bound must be negative");
        let d_inner = n_head * kda_dim;

        let kv_lora = gu("attention.kv_lora_rank").unwrap_or(512) as usize;
        let qk_rope = gu("rope.dimension_count").unwrap_or(64) as usize;
        let qk_head = gu("attention.key_length_mla").unwrap_or((128 + qk_rope) as u64) as usize;
        anyhow::ensure!(
            qk_head > qk_rope,
            "glm5: key_length_mla ({qk_head}) must exceed rope.dimension_count ({qk_rope})"
        );
        let qk_nope = qk_head - qk_rope;
        let v_head = gu("attention.value_length_mla").unwrap_or(128) as usize;
        let q_lora = gu("attention.q_lora_rank").unwrap_or(0) as usize;

        let n_dense = gu("leading_dense_block_count").unwrap_or(0) as usize;
        let n_experts = cfg.n_experts;
        let top_k = cfg.n_experts_used;
        let n_shared = gu("expert_shared_count").unwrap_or(1) as usize;
        let n_groups = cfg.expert_groups.max(1);
        let groups_used = cfg.expert_groups_used.max(1).min(n_groups);
        let gating_func = gu("expert_gating_func").unwrap_or(2);
        let norm_weights = gguf.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true);
        let weights_scale = gf("expert_weights_scale").unwrap_or(1.0) as f32;
        if n_layers > n_dense {
            anyhow::ensure!(
                top_k > 0 && top_k <= n_experts && n_experts.is_multiple_of(n_groups),
                "glm5: invalid MoE config (experts={n_experts}, top_k={top_k}, groups={n_groups})"
            );
        }

        let mut clamp_exp = arr_f("swiglu_clamp_exp");
        let mut clamp_shared = arr_f("swiglu_clamp_shexp");
        clamp_exp.resize(block_count, 0.0);
        clamp_shared.resize(block_count, 0.0);

        let mut layers = Vec::with_capacity(n_layers);
        let mut kv_dims = Vec::with_capacity(n_layers);
        let mut initial = Vec::with_capacity(n_layers);
        let mut snapshot_bytes = 0usize;

        for il in 0..n_layers {
            let p = format!("blk.{il}");
            let load_hc = |kind: &str| -> Result<HcW> {
                let fn_w = HostWeight::load(gguf, &format!("{p}.hc_{kind}_fn.weight"), plan)?;
                anyhow::ensure!(
                    fn_w.n_in == hc * n && fn_w.n_out == (2 + hc) * hc,
                    "glm5: layer {il} bad hc_{kind}_fn shape ([{}, {}])",
                    fn_w.n_in,
                    fn_w.n_out
                );
                let base = load_f32_vec(gguf, &format!("{p}.hc_{kind}_base.weight"))?;
                let scale = load_f32_vec(gguf, &format!("{p}.hc_{kind}_scale.weight"))?;
                anyhow::ensure!(
                    base.len() == 24 && scale.len() == 3,
                    "glm5: layer {il} bad hc_{kind} base/scale ({}, {})",
                    base.len(),
                    scale.len()
                );
                let hcw: Vec<f32> = base.into_iter().chain(scale).collect();
                Ok(HcW { fn_w, hcw })
            };

            let is_rec = cfg.is_recurrent.get(il).copied().unwrap_or(false);
            let (mix, kvd, rec) = if is_rec {
                let f_a = HostWeight::load(gguf, &format!("{p}.ssm_f_a.weight"), plan)?;
                let fb_name = format!("{p}.ssm_f_b.weight");
                let f_b = if gguf.has_tensor(&fb_name) {
                    let fb = HostWeight::load(gguf, &fb_name, plan)?;
                    anyhow::ensure!(
                        f_a.n_in == n && f_a.n_out == fb.n_in && fb.n_out == d_inner,
                        "glm5: layer {il} bad ssm_f_a/ssm_f_b shapes"
                    );
                    Some(fb)
                } else {
                    anyhow::ensure!(f_a.n_in == n && f_a.n_out == d_inner, "glm5: layer {il} bad ssm_f_a shape");
                    None
                };
                let g_a = HostWeight::load(gguf, &format!("{p}.ssm_g_a.weight"), plan)?;
                let gb_name = format!("{p}.ssm_g_b.weight");
                let g_b = if gguf.has_tensor(&gb_name) {
                    let gb = HostWeight::load(gguf, &gb_name, plan)?;
                    anyhow::ensure!(
                        g_a.n_in == n && g_a.n_out == gb.n_in && gb.n_out == d_inner,
                        "glm5: layer {il} bad ssm_g_a/ssm_g_b shapes"
                    );
                    Some(gb)
                } else {
                    anyhow::ensure!(g_a.n_in == n && g_a.n_out == d_inner, "glm5: layer {il} bad ssm_g_a shape");
                    None
                };
                let a_raw = load_f32_vec(gguf, &format!("{p}.ssm_a"))?;
                let (a, negated) = normalize_ssm_a(a_raw);
                if negated && il == 0 {
                    tracing::info!("glm5: negating negative ssm_a (-exp(A_log)) to +exp(A_log)");
                }
                let w = KdaW {
                    q: HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?,
                    k: HostWeight::load(gguf, &format!("{p}.attn_k.weight"), plan)?,
                    v: HostWeight::load(gguf, &format!("{p}.attn_v.weight"), plan)?,
                    conv_q: load_f32_vec(gguf, &format!("{p}.ssm_conv1d_q.weight"))?,
                    conv_k: load_f32_vec(gguf, &format!("{p}.ssm_conv1d_k.weight"))?,
                    conv_v: load_f32_vec(gguf, &format!("{p}.ssm_conv1d_v.weight"))?,
                    f_a,
                    f_b,
                    g_a,
                    g_b,
                    beta: HostWeight::load(gguf, &format!("{p}.ssm_beta.weight"), plan)?,
                    a,
                    dt_b: load_f32_vec(gguf, &format!("{p}.ssm_dt.bias"))?,
                    o_norm: load_f32_vec(gguf, &format!("{p}.ssm_norm.weight"))?,
                    out: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                };
                anyhow::ensure!(
                    w.a.len() == n_head
                        && w.dt_b.len() == d_inner
                        && w.o_norm.len() == kda_dim
                        && w.conv_q.len() == d_inner * d_conv
                        && w.conv_k.len() == d_inner * d_conv
                        && w.conv_v.len() == d_inner * d_conv,
                    "glm5: bad KDA tensor shapes in layer {il}"
                );
                let conv_len = 3 * (d_conv - 1) * d_inner;
                let delta_len = n_head * kda_dim * kda_dim;
                snapshot_bytes += (conv_len + delta_len) * 4;
                (
                    Glm5Mix::Kda(w),
                    0usize,
                    Some(LayerRecurrentState { conv: vec![0.0; conv_len], delta_s: vec![0.0; delta_len] }),
                )
            } else {
                let q = if q_lora > 0 {
                    QProj::Lora {
                        a: HostWeight::load(gguf, &format!("{p}.attn_q_a.weight"), plan)?,
                        norm: load_f32_vec(gguf, &format!("{p}.attn_q_a_norm.weight"))?,
                        b: HostWeight::load(gguf, &format!("{p}.attn_q_b.weight"), plan)?,
                    }
                } else {
                    QProj::Plain(HostWeight::load(gguf, &format!("{p}.attn_q.weight"), plan)?)
                };
                let gate_name = format!("{p}.attn_gate.weight");
                let gate =
                    if gguf.has_tensor(&gate_name) { Some(HostWeight::load(gguf, &gate_name, plan)?) } else { None };
                let w = MlaW {
                    q,
                    kv_a: HostWeight::load(gguf, &format!("{p}.attn_kv_a_mqa.weight"), plan)?,
                    kv_norm: load_f32_vec(gguf, &format!("{p}.attn_kv_a_norm.weight"))?,
                    k_b: load_f32_vec(gguf, &format!("{p}.attn_k_b.weight"))?,
                    v_b: load_f32_vec(gguf, &format!("{p}.attn_v_b.weight"))?,
                    gate,
                    out: HostWeight::load(gguf, &format!("{p}.attn_output.weight"), plan)?,
                };
                anyhow::ensure!(
                    w.kv_norm.len() == kv_lora
                        && w.k_b.len() == n_head * kv_lora * qk_nope
                        && w.v_b.len() == n_head * kv_lora * v_head,
                    "glm5: bad MLA tensor shapes in layer {il}"
                );
                (Glm5Mix::Mla(w), kv_lora + qk_rope, None)
            };

            let ffn = if il < n_dense {
                Glm5Ffn::Dense {
                    gate: HostWeight::load(gguf, &format!("{p}.ffn_gate.weight"), plan)?,
                    up: HostWeight::load(gguf, &format!("{p}.ffn_up.weight"), plan)?,
                    down: HostWeight::load(gguf, &format!("{p}.ffn_down.weight"), plan)?,
                }
            } else {
                let router = HostWeight::load(gguf, &format!("{p}.ffn_gate_inp.weight"), plan)?;
                let bias_name = format!("{p}.exp_probs_b.bias");
                let (bias, has_bias) = if gguf.has_tensor(&bias_name) {
                    (load_f32_vec(gguf, &bias_name)?, true)
                } else {
                    (vec![0.0; n_experts], false)
                };
                let mut bank = |name: &str| -> Result<HostExpertBank> {
                    let bid = *next_bank_id;
                    *next_bank_id += 1;
                    HostExpertBank::load_opt(
                        gguf,
                        name,
                        bid,
                        plan.vram_experts_for(name, il),
                        plan.ram_experts_for(name, il),
                        defer_ram,
                    )
                };
                let gate_exps = bank(&format!("{p}.ffn_gate_exps.weight"))?;
                let up_exps = bank(&format!("{p}.ffn_up_exps.weight"))?;
                let down_exps = bank(&format!("{p}.ffn_down_exps.weight"))?;
                let n_ff = down_exps.n_in;
                let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
                let (shared, n_ff_shared) = if n_shared > 0 && gguf.has_tensor(&sh_g_name) {
                    let sg = HostWeight::load(gguf, &sh_g_name, plan)?;
                    let ns = sg.n_out;
                    (
                        Some((
                            sg,
                            HostWeight::load(gguf, &format!("{p}.ffn_up_shexp.weight"), plan)?,
                            HostWeight::load(gguf, &format!("{p}.ffn_down_shexp.weight"), plan)?,
                        )),
                        ns,
                    )
                } else {
                    (None, 0)
                };
                Glm5Ffn::Moe { router, bias, has_bias, gate_exps, up_exps, down_exps, shared, n_ff, n_ff_shared }
            };

            kv_dims.push(kvd);
            initial.push(rec);
            layers.push(Glm5Layer {
                attn_norm: load_f32_vec(gguf, &format!("{p}.attn_norm.weight"))?,
                hc_attn: load_hc("attn")?,
                mix,
                ffn_norm: load_f32_vec(gguf, &format!("{p}.ffn_norm.weight"))?,
                hc_ffn: load_hc("ffn")?,
                ffn,
                clamp_exp: clamp_exp.get(il).copied().unwrap_or(0.0),
                clamp_shared: clamp_shared.get(il).copied().unwrap_or(0.0),
            });
        }

        Ok(Self {
            layers,
            hc,
            sinkhorn,
            hc_eps,
            n_head,
            kda_dim,
            d_conv,
            lower_bound,
            qk_nope,
            qk_rope,
            v_head,
            kv_lora,
            rope_base: cfg.rope_base,
            n_experts,
            top_k,
            n_groups,
            groups_used,
            gating_func,
            norm_weights,
            weights_scale,
            kv_dims,
            initial,
            snapshot_bytes,
        })
    }
}

impl CpuGgufBackend {
    fn glm5_hc_mix(
        &self,
        m: &Glm5Model,
        hc: &HcW,
        res: &[f32],
        t_n: usize,
        accel: &dyn ComputeAccel,
    ) -> Result<Vec<f32>> {
        let n = self.cfg.hidden;
        let hcn = m.hc * n;
        let mut flat = res.to_vec();
        for t in 0..t_n {
            let row = &mut flat[t * hcn..(t + 1) * hcn];
            let ss = row.iter().map(|v| v * v).sum::<f32>();
            let inv = 1.0 / (ss / hcn as f32 + self.cfg.eps).sqrt();
            for v in row {
                *v *= inv;
            }
        }
        let mm = hc.fn_w.matmul(&self.gguf, accel, &flat, t_n, self.n_threads)?;
        let mut out = vec![0.0f32; t_n * 24];
        for t in 0..t_n {
            let mix = hc_split_sinkhorn(&mm[t * 24..(t + 1) * 24], &hc.hcw, m.sinkhorn, m.hc_eps);
            out[t * 24..(t + 1) * 24].copy_from_slice(&mix);
        }
        Ok(out)
    }

    fn glm5_pre_norm(&self, res: &[f32], mix: &[f32], w: &[f32], t_n: usize) -> Vec<f32> {
        let n = self.cfg.hidden;
        let mut out = vec![0.0f32; t_n * n];
        for t in 0..t_n {
            let dst = &mut out[t * n..(t + 1) * n];
            for d in 0..n {
                let mut acc = 0.0f32;
                for s in 0..4 {
                    acc += res[(t * 4 + s) * n + d] * mix[t * 24 + s];
                }
                dst[d] = acc;
            }
            rms_norm(dst, w, self.cfg.eps);
        }
        out
    }

    fn glm5_hc_post(&self, res: &mut [f32], x: &[f32], mix: &[f32], t_n: usize) {
        let n = self.cfg.hidden;
        for t in 0..t_n {
            for d in 0..n {
                let r = [
                    res[(t * 4) * n + d],
                    res[(t * 4 + 1) * n + d],
                    res[(t * 4 + 2) * n + d],
                    res[(t * 4 + 3) * n + d],
                ];
                let xv = x[t * n + d];
                for dst in 0..4 {
                    let mut acc = xv * mix[t * 24 + 4 + dst];
                    for (s, &rs) in r.iter().enumerate() {
                        acc += rs * mix[t * 24 + 8 + dst + 4 * s];
                    }
                    res[(t * 4 + dst) * n + d] = acc;
                }
            }
        }
    }

    fn glm5_run_kda(
        &self,
        m: &Glm5Model,
        w: &KdaW,
        st: &mut LayerRecurrentState,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
    ) -> Result<Vec<f32>> {
        let (nh, hd, d_conv) = (m.n_head, m.kda_dim, m.d_conv);
        let di = m.d_inner();
        let hist = d_conv - 1;
        let eps = self.cfg.eps;
        let q_all = w.q.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let k_all = w.k.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let v_all = w.v.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let f_all = if let Some(fb) = &w.f_b {
            let fa = w.f_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
            fb.matmul(&self.gguf, accel, &fa, t_n, self.n_threads)?
        } else {
            w.f_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?
        };
        let g_all = if let Some(gb) = &w.g_b {
            let ga = w.g_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
            gb.matmul(&self.gguf, accel, &ga, t_n, self.n_threads)?
        } else {
            w.g_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?
        };
        let b_all = w.beta.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut out = vec![0.0f32; t_n * di];
        let mut qc = vec![0.0f32; di];
        let mut kc = vec![0.0f32; di];
        let mut vc = vec![0.0f32; di];
        let mut decay = vec![0.0f32; hd];
        let mut delta = vec![0.0f32; hd];
        let mut o = vec![0.0f32; hd];
        for t in 0..t_n {
            for (part, (x, cw, dst)) in
                [(&q_all, &w.conv_q, &mut qc), (&k_all, &w.conv_k, &mut kc), (&v_all, &w.conv_v, &mut vc)]
                    .into_iter()
                    .enumerate()
            {
                let base = part * hist * di;
                let xr = &x[t * di..(t + 1) * di];
                for c in 0..di {
                    let wr = &cw[c * d_conv..(c + 1) * d_conv];
                    let mut acc = 0.0f32;
                    for j in 0..hist {
                        acc += wr[j] * st.conv[base + j * di + c];
                    }
                    acc += wr[hist] * xr[c];
                    dst[c] = silu(acc);
                    for j in 0..hist - 1 {
                        st.conv[base + j * di + c] = st.conv[base + (j + 1) * di + c];
                    }
                    st.conv[base + (hist - 1) * di + c] = xr[c];
                }
            }
            for h in 0..nh {
                l2_unit(&mut qc[h * hd..(h + 1) * hd], eps);
                l2_unit(&mut kc[h * hd..(h + 1) * hd], eps);
            }
            for h in 0..nh {
                let q_h = &qc[h * hd..(h + 1) * hd];
                let k_h = &kc[h * hd..(h + 1) * hd];
                let v_h = &vc[h * hd..(h + 1) * hd];
                let beta = sigmoid_f32(b_all[t * nh + h]);
                for i in 0..hd {
                    let gpre = f_all[t * di + h * hd + i] + w.dt_b[h * hd + i];
                    decay[i] = (m.lower_bound * sigmoid_f32(gpre * w.a[h])).exp();
                }
                let s = &mut st.delta_s[h * hd * hd..(h + 1) * hd * hd];
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    let mut kv = 0.0f32;
                    for i in 0..hd {
                        row[i] *= decay[i];
                        kv += row[i] * k_h[i];
                    }
                    delta[j] = (v_h[j] - kv) * beta;
                }
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    let mut acc = 0.0f32;
                    for i in 0..hd {
                        row[i] += k_h[i] * delta[j];
                        acc += row[i] * q_h[i];
                    }
                    o[j] = acc * scale;
                }
                rms_norm(&mut o, &w.o_norm, eps);
                let dst = &mut out[t * di + h * hd..t * di + (h + 1) * hd];
                for j in 0..hd {
                    dst[j] = o[j] * sigmoid_f32(g_all[t * di + h * hd + j]);
                }
            }
        }
        w.out.matmul(&self.gguf, accel, &out, t_n, self.n_threads)
    }

    #[allow(clippy::too_many_arguments)]
    fn glm5_run_mla(
        &self,
        m: &Glm5Model,
        w: &MlaW,
        cache: &mut SeqState,
        il: usize,
        accel: &dyn ComputeAccel,
        inp: &[f32],
        t_n: usize,
        start: usize,
    ) -> Result<Vec<f32>> {
        let nh = m.n_head;
        let (nope, rope, lat, vh) = (m.qk_nope, m.qk_rope, m.kv_lora, m.v_head);
        let qh = nope + rope;
        let row = m.kv_row();
        let eps = self.cfg.eps;
        let scale = 1.0 / (qh as f32).sqrt();
        let q_all = match &w.q {
            QProj::Plain(wq) => wq.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?,
            QProj::Lora { a, norm, b } => {
                let mut qa = a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
                let ql = a.n_out;
                for t in 0..t_n {
                    rms_norm(&mut qa[t * ql..(t + 1) * ql], norm, eps);
                }
                b.matmul(&self.gguf, accel, &qa, t_n, self.n_threads)?
            }
        };
        let kv_all = w.kv_a.matmul(&self.gguf, accel, inp, t_n, self.n_threads)?;
        let gate = w.gate.as_ref().map(|gw| gw.matmul(&self.gguf, accel, inp, t_n, self.n_threads)).transpose()?;
        for t in 0..t_n {
            let pos = start + t;
            let dst = &mut cache.k[il][pos * row..(pos + 1) * row];
            dst.copy_from_slice(&kv_all[t * row..(t + 1) * row]);
            rms_norm(&mut dst[..lat], &w.kv_norm, eps);
            if rope > 0 {
                rope_norm_pairs(&mut dst[lat..], pos, rope, m.rope_base);
            }
        }
        let mut ctx = vec![0.0f32; t_n * nh * vh];
        let mut qv = vec![0.0f32; lat + rope];
        let mut lat_o = vec![0.0f32; lat];
        for t in 0..t_n {
            let p = start + t;
            for h in 0..nh {
                let qrow = &q_all[(t * nh + h) * qh..(t * nh + h + 1) * qh];
                for r in 0..lat {
                    let kb = &w.k_b[(h * lat + r) * nope..(h * lat + r + 1) * nope];
                    qv[r] = kb.iter().zip(&qrow[..nope]).map(|(a, b)| a * b).sum();
                }
                if rope > 0 {
                    qv[lat..].copy_from_slice(&qrow[nope..]);
                    rope_norm_pairs(&mut qv[lat..], p, rope, m.rope_base);
                }
                let mut scores: Vec<f32> = (0..=p)
                    .map(|j| {
                        let k = &cache.k[il][j * row..(j + 1) * row];
                        qv.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum.max(1e-30);
                lat_o.fill(0.0);
                for (j, &s) in scores.iter().enumerate() {
                    let kvr = &cache.k[il][j * row..j * row + lat];
                    for r in 0..lat {
                        lat_o[r] += s * inv * kvr[r];
                    }
                }
                let g = gate.as_ref().map_or(1.0, |gt| sigmoid_f32(gt[t * nh + h]));
                let dst = &mut ctx[(t * nh + h) * vh..(t * nh + h + 1) * vh];
                for d in 0..vh {
                    let vb = &w.v_b[(h * vh + d) * lat..(h * vh + d + 1) * lat];
                    dst[d] = vb.iter().zip(&lat_o).map(|(a, b)| a * b).sum::<f32>() * g;
                }
            }
        }
        w.out.matmul(&self.gguf, accel, &ctx, t_n, self.n_threads)
    }

    pub(crate) fn forward_glm5(
        &mut self,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let mut m = self.glm5.take().context("missing Glm5Model")?;
        let n_layers = m.layers.len();
        let mut cache =
            self.kv_caches.remove(&it.seq).unwrap_or_else(|| SeqState::new(n_layers, &self.initial_recurrent));
        let r = self.glm5_forward_inner(&mut m, &mut cache, it, accel, all_logits);
        self.kv_caches.insert(it.seq, cache);
        self.glm5 = Some(m);
        r
    }

    fn glm5_forward_inner(
        &self,
        m: &mut Glm5Model,
        cache: &mut SeqState,
        it: &ForwardItem,
        accel: &dyn ComputeAccel,
        all_logits: bool,
    ) -> Result<ForwardOut> {
        let t_n = it.tokens.len();
        let n = self.cfg.hidden;
        let start = it.start_pos;
        let eps = self.cfg.eps;
        if cache.len > start {
            cache.truncate(start, &self.kv_dims, true, &self.initial_recurrent);
        }
        let target = start + t_n;
        for (l, &kvd) in self.kv_dims.iter().enumerate() {
            if kvd > 0 && cache.k[l].len() < target * kvd {
                cache.k[l].resize(target * kvd, 0.0);
            }
        }
        let mut x = vec![0.0f32; t_n * n];
        for (ti, &tok) in it.tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        for (off, flat) in &it.embed_overrides {
            for s in 0..flat.len() / n.max(1) {
                if off + s < t_n {
                    x[(off + s) * n..(off + s + 1) * n].copy_from_slice(&flat[s * n..(s + 1) * n]);
                }
            }
        }
        // Expand embeddings across 4 HC streams.
        let mut res = vec![0.0f32; t_n * 4 * n];
        for t in 0..t_n {
            for s in 0..4 {
                res[(t * 4 + s) * n..(t * 4 + s + 1) * n].copy_from_slice(&x[t * n..(t + 1) * n]);
            }
        }
        for (il, layer) in m.layers.iter().enumerate() {
            // Attention / KDA sublayer (HcMode::Immediate).
            let mix_a = self.glm5_hc_mix(m, &layer.hc_attn, &res, t_n, accel)?;
            let xn = self.glm5_pre_norm(&res, &mix_a, &layer.attn_norm, t_n);
            let mix_out = match &layer.mix {
                Glm5Mix::Kda(w) => {
                    let st = cache.recurrent[il].as_mut().context("missing KDA state")?;
                    self.glm5_run_kda(m, w, st, accel, &xn, t_n)?
                }
                Glm5Mix::Mla(w) => self.glm5_run_mla(m, w, cache, il, accel, &xn, t_n, start)?,
            };
            self.glm5_hc_post(&mut res, &mix_out, &mix_a, t_n);

            // FFN / MoE sublayer (HcMode::Immediate).
            let mix_f = self.glm5_hc_mix(m, &layer.hc_ffn, &res, t_n, accel)?;
            let xn = self.glm5_pre_norm(&res, &mix_f, &layer.ffn_norm, t_n);
            let ffn_out = match &layer.ffn {
                Glm5Ffn::Dense { gate, up, down } => {
                    let g = gate.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let u = up.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let mid = swiglu_clamped_vec(&g, &u, layer.clamp_shared);
                    down.matmul(&self.gguf, accel, &mid, t_n, self.n_threads)?
                }
                Glm5Ffn::Moe { router, bias, gate_exps, up_exps, down_exps, shared, .. } => {
                    let logits = router.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                    let mut out = vec![0.0f32; t_n * n];
                    for t in 0..t_n {
                        let row_in = &xn[t * n..(t + 1) * n];
                        let sel = route_experts_glm5(
                            &logits[t * m.n_experts..(t + 1) * m.n_experts],
                            bias,
                            m.top_k,
                            m.gating_func,
                            m.n_groups,
                            m.groups_used,
                            m.norm_weights,
                            m.weights_scale,
                        );
                        for (e, w) in sel {
                            let g = gate_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                row_in,
                                1,
                                self.n_threads,
                            )?;
                            let u = up_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                row_in,
                                1,
                                self.n_threads,
                            )?;
                            let mid = swiglu_clamped_vec(&g, &u, layer.clamp_exp);
                            let d = down_exps.matmul_expert(
                                &self.gguf,
                                accel,
                                &self.expert_lru,
                                e,
                                &mid,
                                1,
                                self.n_threads,
                            )?;
                            for i in 0..n {
                                out[t * n + i] += w * d[i];
                            }
                        }
                    }
                    if let Some((sg, su, sd)) = shared {
                        let g = sg.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        let u = su.matmul(&self.gguf, accel, &xn, t_n, self.n_threads)?;
                        let mid = swiglu_clamped_vec(&g, &u, layer.clamp_shared);
                        let sh = sd.matmul(&self.gguf, accel, &mid, t_n, self.n_threads)?;
                        add_assign(&mut out, &sh);
                    }
                    out
                }
            };
            self.glm5_hc_post(&mut res, &ffn_out, &mix_f, t_n);
        }
        cache.len = target;
        cache.save_snapshot(target, self.max_recurrent_snapshots);
        if !it.need_logits {
            return Ok((vec![], None));
        }
        let rows: Vec<usize> = if all_logits { (0..t_n).collect() } else { vec![t_n - 1] };
        let output_norm = self.output_norm_w.as_deref().context("missing output_norm")?;
        // HcHeadMode::Mean: mean across 4 streams, then RMSNorm with `output_norm`.
        let mut head = vec![0.0f32; rows.len() * n];
        for (ri, &r) in rows.iter().enumerate() {
            let dst = &mut head[ri * n..(ri + 1) * n];
            for d in 0..n {
                dst[d] = 0.25 * (0..4).map(|s| res[(r * 4 + s) * n + d]).sum::<f32>();
            }
            rms_norm(dst, output_norm, eps);
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        let flat = lm.matmul(&self.gguf, accel, &head, rows.len(), self.n_threads)?;
        let vocab = self.cfg.vocab;
        Ok((flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect(), None))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GPU graph description (consumed by `gpu_glm5.rs`).
// ---------------------------------------------------------------------------------------------------------------

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

pub(crate) struct Glm5HcDesc {
    pub fn_w: InkWRef,
    pub hcw: Vec<f32>,
}

pub(crate) enum Glm5QDesc {
    Plain(InkWRef),
    Lora { a: InkWRef, norm: Vec<f32>, b: InkWRef },
}

pub(crate) enum Glm5MixDesc {
    Kda {
        q: InkWRef,
        k: InkWRef,
        v: InkWRef,
        f_a: InkWRef,
        f_b: Option<InkWRef>,
        g_a: InkWRef,
        g_b: Option<InkWRef>,
        beta: InkWRef,
        out: InkWRef,
        conv: Vec<f32>,
        adt: Vec<f32>,
        o_norm: Vec<f32>,
    },
    Mla {
        q: Glm5QDesc,
        kv_a: InkWRef,
        kv_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        gate: Option<InkWRef>,
        out: InkWRef,
    },
}

pub(crate) enum Glm5FfnDesc {
    Dense {
        gate: InkWRef,
        up: InkWRef,
        down: InkWRef,
    },
    Moe {
        router: InkWRef,
        bias: Vec<f32>,
        has_bias: bool,
        gate: String,
        up: String,
        down: String,
        n_ff: usize,
        shared: Option<(InkWRef, InkWRef, InkWRef)>,
        #[allow(dead_code)]
        n_ff_shared: usize,
    },
}

pub(crate) struct Glm5LayerDesc {
    pub attn_norm: Vec<f32>,
    pub hc_attn: Glm5HcDesc,
    pub mix: Glm5MixDesc,
    pub ffn_norm: Vec<f32>,
    pub hc_ffn: Glm5HcDesc,
    pub ffn: Glm5FfnDesc,
    pub clamp_exp: f32,
    pub clamp_shared: f32,
}

pub(crate) struct Glm5Desc {
    pub layers: Vec<Glm5LayerDesc>,
    pub output_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub eps: f32,
    pub hc: usize,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    pub n_head: usize,
    pub kda_dim: usize,
    pub d_conv: usize,
    pub lower_bound: f32,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub kv_lora: usize,
    pub rope_base: f64,
    pub n_experts: usize,
    pub n_used: usize,
    pub groups: usize,
    pub groups_used: usize,
    pub gating_func: u64,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
}

impl CpuGgufBackend {
    pub(crate) fn glm5_desc(&self) -> Option<Glm5Desc> {
        let m = self.glm5.as_ref()?;
        let cfg = &self.cfg;
        let output_norm = self.output_norm_w.clone()?;
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let mix = match &l.mix {
                Glm5Mix::Kda(w) => Glm5MixDesc::Kda {
                    q: wref(&w.q),
                    k: wref(&w.k),
                    v: wref(&w.v),
                    f_a: wref(&w.f_a),
                    f_b: w.f_b.as_ref().map(wref),
                    g_a: wref(&w.g_a),
                    g_b: w.g_b.as_ref().map(wref),
                    beta: wref(&w.beta),
                    out: wref(&w.out),
                    conv: w.conv_q.iter().chain(&w.conv_k).chain(&w.conv_v).copied().collect(),
                    adt: w.a.iter().chain(&w.dt_b).copied().collect(),
                    o_norm: w.o_norm.clone(),
                },
                Glm5Mix::Mla(w) => Glm5MixDesc::Mla {
                    q: match &w.q {
                        QProj::Plain(q) => Glm5QDesc::Plain(wref(q)),
                        QProj::Lora { a, norm, b } => Glm5QDesc::Lora { a: wref(a), norm: norm.clone(), b: wref(b) },
                    },
                    kv_a: wref(&w.kv_a),
                    kv_norm: w.kv_norm.clone(),
                    k_b: w.k_b.clone(),
                    v_b: w.v_b.clone(),
                    gate: w.gate.as_ref().map(wref),
                    out: wref(&w.out),
                },
            };
            let ffn = match &l.ffn {
                Glm5Ffn::Dense { gate, up, down } => {
                    Glm5FfnDesc::Dense { gate: wref(gate), up: wref(up), down: wref(down) }
                }
                Glm5Ffn::Moe { router, bias, has_bias, gate_exps, up_exps, down_exps, shared, n_ff, n_ff_shared } => {
                    Glm5FfnDesc::Moe {
                        router: wref(router),
                        bias: bias.clone(),
                        has_bias: *has_bias,
                        gate: gate_exps.name.clone(),
                        up: up_exps.name.clone(),
                        down: down_exps.name.clone(),
                        n_ff: *n_ff,
                        shared: shared.as_ref().map(|(g, u, d)| (wref(g), wref(u), wref(d))),
                        n_ff_shared: *n_ff_shared,
                    }
                }
            };
            layers.push(Glm5LayerDesc {
                attn_norm: l.attn_norm.clone(),
                hc_attn: Glm5HcDesc { fn_w: wref(&l.hc_attn.fn_w), hcw: l.hc_attn.hcw.clone() },
                mix,
                ffn_norm: l.ffn_norm.clone(),
                hc_ffn: Glm5HcDesc { fn_w: wref(&l.hc_ffn.fn_w), hcw: l.hc_ffn.hcw.clone() },
                ffn,
                clamp_exp: l.clamp_exp,
                clamp_shared: l.clamp_shared,
            });
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(Glm5Desc {
            layers,
            output_norm,
            lm_head: wref(lm),
            hidden: cfg.hidden,
            eps: cfg.eps,
            hc: m.hc,
            sinkhorn: m.sinkhorn,
            hc_eps: m.hc_eps,
            n_head: m.n_head,
            kda_dim: m.kda_dim,
            d_conv: m.d_conv,
            lower_bound: m.lower_bound,
            qk_nope: m.qk_nope,
            qk_rope: m.qk_rope,
            v_head: m.v_head,
            kv_lora: m.kv_lora,
            rope_base: m.rope_base,
            n_experts: m.n_experts.max(1),
            n_used: m.top_k,
            groups: m.n_groups,
            groups_used: m.groups_used,
            gating_func: m.gating_func,
            norm_weights: m.norm_weights,
            weights_scale: m.weights_scale,
            vocab: cfg.vocab,
            vocab_unpadded: cfg.vocab_unpadded,
            max_context: cfg.max_context,
        })
    }

    /// Raw token embeddings `[tokens.len() * hidden]` for one GPU batch (with `embed_overrides` applied).
    pub(crate) fn glm5_prepare(
        &mut self,
        tokens: &[u32],
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<f32>> {
        let n = self.cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * n];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * n..(ti + 1) * n])?;
        }
        for (off, flat) in overrides {
            for s in 0..flat.len() / n.max(1) {
                if off + s < tokens.len() {
                    x[(off + s) * n..(off + s + 1) * n].copy_from_slice(&flat[s * n..(s + 1) * n]);
                }
            }
        }
        Ok(x)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tllm_gguf::write::Builder;

    pub(crate) const HIDDEN: usize = 32;
    pub(crate) const VOCAB: usize = 24;
    pub(crate) const NH: usize = 2;
    pub(crate) const KDA_DIM: usize = 8;
    pub(crate) const D_CONV: usize = 4;
    pub(crate) const KDA_RANK: usize = 4;
    pub(crate) const KV_LORA: usize = 16;
    pub(crate) const QK_NOPE: usize = 8;
    pub(crate) const QK_ROPE: usize = 0; // NoPE matching GLM-5.3-Flash
    pub(crate) const V_HEAD: usize = 8;
    pub(crate) const N_LAYERS: usize = 3; // [KDA, MLA, KDA]
    pub(crate) const N_NEXTN: usize = 1;
    pub(crate) const N_DENSE: usize = 1;
    pub(crate) const DENSE_FF: usize = 24;
    pub(crate) const EXP_FF: usize = 16;
    pub(crate) const N_EXP: usize = 8;
    pub(crate) const TOP_K: usize = 2;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    pub(crate) fn build_synthetic_glm5_gguf(
        tag: &str,
        with_low_rank_kda: bool,
        with_attn_gate: bool,
        neg_ssm_a: bool,
        gating_func: u32,
        qk_rope: usize,
    ) -> std::path::PathBuf {
        let pat = |len: usize, seed: f32| -> Vec<f32> {
            (0..len).map(|i| (((i as f32 + seed) * 0.31).cos()) * 0.14 + 0.02 * ((i as f32 * seed).sin())).collect()
        };
        let di = NH * KDA_DIM;
        let qk_head = QK_NOPE + qk_rope;
        let kv_row = KV_LORA + qk_rope;
        let mut b = Builder::new()
            .kv("general.architecture", Value::String("glm5-next".into()))
            .kv("glm5-next.block_count", Value::U32((N_LAYERS + N_NEXTN) as u32))
            .kv("glm5-next.nextn_predict_layers", Value::U32(N_NEXTN as u32))
            .kv("glm5-next.embedding_length", Value::U32(HIDDEN as u32))
            .kv("glm5-next.context_length", Value::U32(128))
            .kv("glm5-next.vocab_size", Value::U32(VOCAB as u32))
            .kv("glm5-next.hyper_connection.count", Value::U32(4))
            .kv("glm5-next.hyper_connection.sinkhorn_iterations", Value::U32(20))
            .kv("glm5-next.hyper_connection.epsilon", Value::F32(1e-6))
            .kv("glm5-next.attention.head_count", Value::U32(NH as u32))
            .kv(
                "glm5-next.attention.recurrent_layers",
                Value::Array(vec![Value::Bool(true), Value::Bool(false), Value::Bool(true), Value::Bool(false)]),
            )
            .kv("glm5-next.attention.layer_norm_rms_epsilon", Value::F32(1e-6))
            .kv("glm5-next.kda.head_dim", Value::U32(KDA_DIM as u32))
            .kv("glm5-next.ssm.conv_kernel", Value::U32(D_CONV as u32))
            .kv("glm5-next.kda.gate_lower_bound", Value::F32(-5.0))
            .kv("glm5-next.attention.kv_lora_rank", Value::U32(KV_LORA as u32))
            .kv("glm5-next.attention.key_length_mla", Value::U32(qk_head as u32))
            .kv("glm5-next.attention.value_length_mla", Value::U32(V_HEAD as u32))
            .kv("glm5-next.rope.dimension_count", Value::U32(qk_rope as u32))
            .kv("glm5-next.rope.freq_base", Value::F32(1_000_000.0))
            .kv("glm5-next.leading_dense_block_count", Value::U32(N_DENSE as u32))
            .kv("glm5-next.feed_forward_length", Value::U32(DENSE_FF as u32))
            .kv("glm5-next.expert_count", Value::U32(N_EXP as u32))
            .kv("glm5-next.expert_used_count", Value::U32(TOP_K as u32))
            .kv("glm5-next.expert_shared_count", Value::U32(1))
            .kv("glm5-next.expert_group_count", Value::U32(2))
            .kv("glm5-next.expert_group_used_count", Value::U32(1))
            .kv("glm5-next.expert_feed_forward_length", Value::U32(EXP_FF as u32))
            .kv("glm5-next.expert_gating_func", Value::U32(gating_func))
            .kv("glm5-next.expert_weights_norm", Value::Bool(true))
            .kv("glm5-next.expert_weights_scale", Value::F32(1.25))
            .kv("glm5-next.swiglu_clamp_exp", Value::F32(6.0))
            .kv("glm5-next.swiglu_clamp_shexp", Value::F32(6.0));

        let mut seed = 1.0f32;
        let mut w = |b: Builder, name: &str, dims: &[u64]| -> Builder {
            seed += 1.0;
            let n: usize = dims.iter().map(|&d| d as usize).product();
            b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)))
        };
        let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
        b = w(b, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
        b = w(b, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
        b = b.tensor("output_norm.weight", &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));

        for il in 0..N_LAYERS {
            let p = format!("blk.{il}");
            b = b.tensor(&format!("{p}.attn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            b = b.tensor(&format!("{p}.ffn_norm.weight"), &[HIDDEN as u64], GgmlType::F32, ones(HIDDEN));
            for kind in ["attn", "ffn"] {
                b = w(b, &format!("{p}.hc_{kind}_fn.weight"), &[(4 * HIDDEN) as u64, 24]);
                b = w(b, &format!("{p}.hc_{kind}_base.weight"), &[24]);
                b = b.tensor(
                    &format!("{p}.hc_{kind}_scale.weight"),
                    &[3],
                    GgmlType::F32,
                    f32_bytes(&[0.05, 0.05, 0.05]),
                );
            }
            if il != 1 {
                b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, di as u64]);
                b = w(b, &format!("{p}.attn_k.weight"), &[HIDDEN as u64, di as u64]);
                b = w(b, &format!("{p}.attn_v.weight"), &[HIDDEN as u64, di as u64]);
                b = w(b, &format!("{p}.ssm_conv1d_q.weight"), &[D_CONV as u64, di as u64]);
                b = w(b, &format!("{p}.ssm_conv1d_k.weight"), &[D_CONV as u64, di as u64]);
                b = w(b, &format!("{p}.ssm_conv1d_v.weight"), &[D_CONV as u64, di as u64]);
                if with_low_rank_kda {
                    b = w(b, &format!("{p}.ssm_f_a.weight"), &[HIDDEN as u64, KDA_RANK as u64]);
                    b = w(b, &format!("{p}.ssm_f_b.weight"), &[KDA_RANK as u64, di as u64]);
                    b = w(b, &format!("{p}.ssm_g_a.weight"), &[HIDDEN as u64, KDA_RANK as u64]);
                    b = w(b, &format!("{p}.ssm_g_b.weight"), &[KDA_RANK as u64, di as u64]);
                } else {
                    b = w(b, &format!("{p}.ssm_f_a.weight"), &[HIDDEN as u64, di as u64]);
                    b = w(b, &format!("{p}.ssm_g_a.weight"), &[HIDDEN as u64, di as u64]);
                }
                b = w(b, &format!("{p}.ssm_beta.weight"), &[HIDDEN as u64, NH as u64]);
                let a_vals: Vec<f32> = if neg_ssm_a { vec![-1.5, -0.7] } else { vec![1.5, 0.7] };
                b = b.tensor(&format!("{p}.ssm_a"), &[NH as u64], GgmlType::F32, f32_bytes(&a_vals));
                b = w(b, &format!("{p}.ssm_dt.bias"), &[di as u64]);
                b = b.tensor(&format!("{p}.ssm_norm.weight"), &[KDA_DIM as u64], GgmlType::F32, ones(KDA_DIM));
                b = w(b, &format!("{p}.attn_output.weight"), &[di as u64, HIDDEN as u64]);
            } else {
                b = w(b, &format!("{p}.attn_q.weight"), &[HIDDEN as u64, (NH * qk_head) as u64]);
                b = w(b, &format!("{p}.attn_kv_a_mqa.weight"), &[HIDDEN as u64, kv_row as u64]);
                b = b.tensor(&format!("{p}.attn_kv_a_norm.weight"), &[KV_LORA as u64], GgmlType::F32, ones(KV_LORA));
                b = w(b, &format!("{p}.attn_k_b.weight"), &[QK_NOPE as u64, KV_LORA as u64, NH as u64]);
                b = w(b, &format!("{p}.attn_v_b.weight"), &[KV_LORA as u64, V_HEAD as u64, NH as u64]);
                if with_attn_gate {
                    b = w(b, &format!("{p}.attn_gate.weight"), &[HIDDEN as u64, NH as u64]);
                }
                b = w(b, &format!("{p}.attn_output.weight"), &[(NH * V_HEAD) as u64, HIDDEN as u64]);
            }
            if il < N_DENSE {
                b = w(b, &format!("{p}.ffn_gate.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
                b = w(b, &format!("{p}.ffn_up.weight"), &[HIDDEN as u64, DENSE_FF as u64]);
                b = w(b, &format!("{p}.ffn_down.weight"), &[DENSE_FF as u64, HIDDEN as u64]);
            } else {
                b = w(b, &format!("{p}.ffn_gate_inp.weight"), &[HIDDEN as u64, N_EXP as u64]);
                b = b.tensor(
                    &format!("{p}.exp_probs_b.bias"),
                    &[N_EXP as u64],
                    GgmlType::F32,
                    f32_bytes(&pat(N_EXP, 9.0)),
                );
                b = w(b, &format!("{p}.ffn_gate_exps.weight"), &[HIDDEN as u64, EXP_FF as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_up_exps.weight"), &[HIDDEN as u64, EXP_FF as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_down_exps.weight"), &[EXP_FF as u64, HIDDEN as u64, N_EXP as u64]);
                b = w(b, &format!("{p}.ffn_gate_shexp.weight"), &[HIDDEN as u64, EXP_FF as u64]);
                b = w(b, &format!("{p}.ffn_up_shexp.weight"), &[HIDDEN as u64, EXP_FF as u64]);
                b = w(b, &format!("{p}.ffn_down_shexp.weight"), &[EXP_FF as u64, HIDDEN as u64]);
            }
        }
        let dir = std::env::temp_dir().join(format!("tllm-glm5-{tag}-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        std::fs::write(&path, b.build()).unwrap();
        path
    }

    #[test]
    fn glm5_ssm_a_sign_normalization() {
        let (pos, neg_flipped) = normalize_ssm_a(vec![-11.6, -1.04, -0.5]);
        assert!(neg_flipped);
        assert_eq!(pos, vec![11.6, 1.04, 0.5]);

        let (kept, neg_flipped2) = normalize_ssm_a(vec![2.5, 0.3, 1.1]);
        assert!(!neg_flipped2);
        assert_eq!(kept, vec![2.5, 0.3, 1.1]);

        let (mixed, neg_flipped3) = normalize_ssm_a(vec![-1.0, 0.5]);
        assert!(!neg_flipped3);
        assert_eq!(mixed, vec![-1.0, 0.5]);
    }

    #[test]
    fn glm5_cpu_config_and_sign_flip_equivalence() {
        let p_neg = build_synthetic_glm5_gguf("cfg-neg", true, false, true, 2, QK_ROPE);
        let p_pos = build_synthetic_glm5_gguf("cfg-pos", true, false, false, 2, QK_ROPE);

        let g = Gguf::open(&p_neg).unwrap();
        let cfg = DesktopModelConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.family, Family::Glm5);
        assert_eq!(cfg.n_layers, N_LAYERS);
        assert_eq!(cfg.is_recurrent, vec![true, false, true]);
        assert_eq!(cfg.rope_dim, 0);
        assert_eq!(cfg.moe_gating, MoeGating::Sigmoid);
        assert_eq!(cfg.expert_groups, 2);
        assert_eq!(cfg.expert_groups_used, 1);

        let mut c_neg = CpuGgufBackend::load(&p_neg, TieredBudget::default()).unwrap();
        let mut c_pos = CpuGgufBackend::load(&p_pos, TieredBudget::default()).unwrap();
        let item = ForwardItem {
            seq: 1,
            tokens: vec![1, 5, 9],
            start_pos: 0,
            block_table: vec![0],
            need_logits: true,
            embed_overrides: vec![],
        };
        let o_neg = c_neg.forward(std::slice::from_ref(&item)).unwrap();
        let o_pos = c_pos.forward(&[item]).unwrap();
        assert_eq!(o_neg[0].len(), VOCAB);
        for (a, b) in o_neg[0].iter().zip(&o_pos[0]) {
            assert!(a.is_finite() && (a - b).abs() < 1e-6, "ssm_a sign flip mismatch: {a} vs {b}");
        }

        // Verify sqrt-softplus (gating_func = 4) + attn_gate + non-zero RoPE runs cleanly.
        let p_sp = build_synthetic_glm5_gguf("cfg-sp", false, true, true, 4, 4);
        let mut c_sp = CpuGgufBackend::load(&p_sp, TieredBudget::default()).unwrap();
        let o_sp = c_sp
            .forward(&[ForwardItem {
                seq: 2,
                tokens: vec![2, 4],
                start_pos: 0,
                block_table: vec![0],
                need_logits: true,
                embed_overrides: vec![],
            }])
            .unwrap();
        assert!(o_sp[0].iter().all(|v| v.is_finite()));

        std::fs::remove_dir_all(p_neg.parent().unwrap()).ok();
        std::fs::remove_dir_all(p_pos.parent().unwrap()).ok();
        std::fs::remove_dir_all(p_sp.parent().unwrap()).ok();
    }
}
