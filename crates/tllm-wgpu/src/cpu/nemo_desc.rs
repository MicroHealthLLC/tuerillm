//! GPU graph description of NemoChonk (consumed by `gpu_decode/nemo.rs`): tensor names, shapes and the small host
//! vectors (hyper-connection weights, norms, conv kernels) the resident graph uploads once.

use super::nemochonk::{Hc, N_STREAM};
use super::*;
use crate::cpu::InkWRef;

fn wref(w: &HostWeight) -> InkWRef {
    InkWRef { name: w.name.clone(), n_in: w.n_in, n_out: w.n_out }
}

/// `[read (3) | write (3) | mix (3 x 3)]` of one hyper-connection, the layout the GPU kernels index.
pub(crate) const HC_FLOATS: usize = N_STREAM + N_STREAM + N_STREAM * N_STREAM;

fn pack_hc(read: &[f32], hc: &Hc) -> Vec<f32> {
    let mut v = Vec::with_capacity(HC_FLOATS);
    v.extend_from_slice(read);
    v.extend_from_slice(&hc.write);
    v.extend_from_slice(&hc.mix);
    v
}

pub(crate) struct NemoGdpDesc {
    pub wq: InkWRef,
    pub wk: InkWRef,
    pub wv: InkWRef,
    pub wz: InkWRef,
    pub alpha: InkWRef,
    pub beta: InkWRef,
    pub out: InkWRef,
    /// `[a_neg (nv) | dt_bias (nv)]`.
    pub adt: Vec<f32>,
    /// Conv kernel rows in the Dory2.0 channel order (`[v_0.. | k_0.. | q]`), already permuted at load.
    pub conv_w: Vec<f32>,
    pub norm_w: Vec<f32>,
    pub d_conv: usize,
    pub nk: usize,
    pub nv: usize,
    pub dk: usize,
    pub dv: usize,
}

pub(crate) struct NemoIdxDesc {
    pub q_b: InkWRef,
    pub attn_k: InkWRef,
    pub proj: InkWRef,
    pub q_norm_w: Vec<f32>,
    pub q_norm_b: Vec<f32>,
    pub k_norm_w: Vec<f32>,
    pub k_norm_b: Vec<f32>,
}

pub(crate) enum NemoMixDesc {
    Gdp(Box<NemoGdpDesc>),
    Attn { wq: InkWRef, wk: InkWRef, wv: InkWRef, wo: InkWRef, idx: Option<Box<NemoIdxDesc>> },
}

pub(crate) struct NemoMoeDesc {
    /// `hc_moe_read` (3 floats).
    pub hc_moe_read: Vec<f32>,
    pub pre_exp_norm: Vec<f32>,
    pub router: InkWRef,
    pub router_bias: Vec<f32>,
    pub latent_down: InkWRef,
    pub latent_up: InkWRef,
    pub routed_norm: Vec<f32>,
    pub up_exps: String,
    pub down_exps: String,
    pub n_experts: usize,
    pub top_k: usize,
    pub latent: usize,
    pub inter: usize,
    pub sh_up: InkWRef,
    pub sh_down: InkWRef,
}

pub(crate) enum NemoFfnDesc {
    None,
    Dense { up: InkWRef, down: InkWRef },
    Moe(Box<NemoMoeDesc>),
}

pub(crate) struct NemoLayerDesc {
    pub attn_norm: Vec<f32>,
    pub hc_attn: Vec<f32>,
    pub mix: NemoMixDesc,
    pub ffn_norm: Option<Vec<f32>>,
    pub hc_ffn: Option<Vec<f32>>,
    pub ffn: NemoFfnDesc,
}

pub(crate) struct NemoDesc {
    pub layers: Vec<NemoLayerDesc>,
    pub hc_head_read: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub lm_head: InkWRef,
    pub hidden: usize,
    pub eps: f32,
    pub vocab: usize,
    pub n_q: usize,
    pub head_dim: usize,
    pub attn_scale: f32,
    pub max_context: usize,
    pub idx_top_k: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_eps: f32,
    pub expert_weights_scale: f32,
}

impl CpuGgufBackend {
    /// Tensor names and small host vectors of the GPU-resident NemoChonk graph (`None` for other models).
    pub(crate) fn nemo_desc(&self) -> Option<NemoDesc> {
        let m = self.nemochonk.as_ref()?;
        let cfg = &self.cfg;
        if (cfg.logit_scale - 1.0).abs() > f32::EPSILON || cfg.final_softcap > 0.0 {
            return None;
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        for (lw, nl) in self.layers.iter().zip(&m.layers) {
            let mix = match &lw.mixer {
                MixerProj::DeltaProduct(dp) => NemoMixDesc::Gdp(Box::new(NemoGdpDesc {
                    wq: wref(&dp.wq),
                    wk: wref(&dp.wk),
                    wv: wref(&dp.wv),
                    wz: wref(&dp.wz),
                    alpha: wref(&dp.w_alpha),
                    beta: wref(&dp.w_beta),
                    out: wref(&dp.w_out),
                    adt: dp.a_neg.iter().chain(dp.dt_bias.iter()).copied().collect(),
                    conv_w: dp.conv_w.clone(),
                    norm_w: dp.norm_w.clone(),
                    d_conv: dp.d_conv,
                    nk: dp.n_k_heads,
                    nv: dp.n_v_heads,
                    dk: dp.head_k_dim,
                    dv: dp.head_v_dim,
                })),
                MixerProj::Attention(a) => {
                    let QkvProj::Separate { wq, wk, wv, .. } = &a.qkv else { return None };
                    NemoMixDesc::Attn {
                        wq: wref(wq),
                        wk: wref(wk),
                        wv: wref(wv),
                        wo: wref(&a.wo),
                        idx: nl.idx.as_ref().map(|i| {
                            Box::new(NemoIdxDesc {
                                q_b: wref(&i.q_b),
                                attn_k: wref(&i.attn_k),
                                proj: wref(&i.proj),
                                q_norm_w: i.q_norm_w.clone(),
                                q_norm_b: i.q_norm_b.clone(),
                                k_norm_w: i.k_norm_w.clone(),
                                k_norm_b: i.k_norm_b.clone(),
                            })
                        }),
                    }
                }
                _ => return None,
            };
            let ffn = match (&nl.moe, &lw.ffn) {
                (Some(mx), _) => NemoFfnDesc::Moe(Box::new(NemoMoeDesc {
                    hc_moe_read: mx.hc_moe_read.clone(),
                    pre_exp_norm: mx.pre_exp_norm.clone(),
                    router: wref(&mx.router),
                    router_bias: mx.router_bias.clone(),
                    latent_down: wref(&mx.latent_down),
                    latent_up: wref(&mx.latent_up),
                    routed_norm: mx.routed_norm.clone(),
                    up_exps: mx.up_exps.name.clone(),
                    down_exps: mx.down_exps.name.clone(),
                    n_experts: cfg.n_experts,
                    top_k: mx.top_k,
                    latent: mx.up_exps.n_in,
                    inter: mx.up_exps.n_out,
                    sh_up: wref(&mx.sh_up),
                    sh_down: wref(&mx.sh_down),
                })),
                (None, FfnProj::Dense { up, down, .. }) => NemoFfnDesc::Dense { up: wref(up), down: wref(down) },
                _ => NemoFfnDesc::None,
            };
            layers.push(NemoLayerDesc {
                attn_norm: lw.attn_norm_w.clone(),
                hc_attn: pack_hc(&nl.hc_attn.read, &nl.hc_attn),
                mix,
                ffn_norm: lw.ffn_norm_w.clone(),
                hc_ffn: nl.hc_ffn.as_ref().map(|h| pack_hc(&h.read, h)),
                ffn,
            });
        }
        let lm = self.output.as_ref().unwrap_or(&self.token_embd);
        Some(NemoDesc {
            layers,
            hc_head_read: m.hc_head_read.clone(),
            out_norm: self.output_norm_w.clone()?,
            lm_head: wref(lm),
            hidden: cfg.hidden,
            eps: cfg.eps,
            vocab: cfg.vocab,
            n_q: cfg.n_q_heads,
            head_dim: cfg.head_dim,
            attn_scale: cfg.attn_scale,
            max_context: cfg.max_context,
            idx_top_k: m.idx_top_k,
            idx_heads: m.idx_heads,
            idx_dim: m.idx_dim,
            idx_eps: m.idx_eps,
            expert_weights_scale: cfg.expert_weights_scale,
        })
    }

    /// Host side of one NemoChonk GPU batch: raw token embeddings with `embed_overrides` applied.
    pub(crate) fn nemo_embed(
        &self,
        tokens: &[u32],
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.token_embd.gather_row(&self.gguf, tok as usize, &mut x[ti * h..(ti + 1) * h])?;
        }
        for (off, flat) in overrides {
            for s in 0..flat.len() / h.max(1) {
                if off + s < tokens.len() {
                    x[(off + s) * h..(off + s + 1) * h].copy_from_slice(&flat[s * h..(s + 1) * h]);
                }
            }
        }
        Ok(x)
    }
}
