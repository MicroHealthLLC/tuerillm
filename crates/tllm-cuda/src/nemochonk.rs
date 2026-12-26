//! Frontier Multi-GPU `NemoChonk` Hybrid CUDA Backend (`nemochonk` — Nano 95B-A7B & Flash 422B-A24B).
//!
//! Exact, pure-Rust + PTX implementation of Mistral Large 5 (`NemoChonk`) with full multi-GPU
//! Tensor + Expert Parallelism (`TP1..TP8` / `EP8`), `FP8`/`BF16`/`F16` `PagedKvPool`, and
//! `m = B` multi-user continuous batching:
//! 1. **3-Stream Wide Residual Connections (`hc_count = 3`)**: exact per-sublayer `hc_*_read`,
//!    `3×3` `hc_*_mix`, `hc_*_write`, `hc_moe_read` shortcut readout, and `hc_head_read` final readout.
//! 2. **Gated DeltaProduct (`GDP`, `num_householder = 3`)**: head-parallel across `W` GPUs (`24 / 8 = 3`
//!    heads/GPU on Nano, `40 / 8 = 5` heads/GPU on Flash), fused `wqkv_gate` & `w_alpha_beta` GEMMs,
//!    depthwise causal short convolution (`kernel = 4`, SiLU) over `[q | k(0..3) | v(0..3)]`,
//!    exact `-exp(A_log)` bounded log-decay, 3 sequential Householder delta-rule steps per token,
//!    and grouped `RMSNormGated(group_size = 64, norm_before_gate = false, silu)`.
//! 3. **NoPE DSA Sparse MQA + Lightning Indexer**: head-parallel query projection across `W` GPUs
//!    with 1-KV-head MQA (`scale = 1/sqrt(256)`, NoPE), `MistralLarge5Indexer` (`LayerNorm` +
//!    `FP8_E4M3` self-addressed key pool + multi-head ReLU-weighted scoring), and `dsa.sharing`
//!    top-k reuse across layers without their own `indexer.*`.
//! 4. **Clamped Squared-ReLU (`limit = 16.0`) Dense FFN & Shortcut Latent MoE (512 MXFP4 Experts)**:
//!    sigmoid + bias top-10 routing (`"logit"` or `"score"` bias space, `routed_scale = 3.16`),
//!    expert-parallel sharding (`512 / W = 64` resident MXFP4 experts per GPU on `TP8` with
//!    expert-grouped batching, or `ExpertBank` Strata streaming on `W = 1`), tiny latent-space
//!    all-reduce (`768` or `1536` floats!), `ffn_routed_norm`, row-parallel `ffn_latent_up`, and
//!    tensor-parallel shared expert (`ffn_up_shexp` / `ffn_down_shexp`).
//! 5. **Companion Pixtral Vision (`mmproj-*.gguf`) & MTP Speculative Drafter (`mtp-*.gguf`)**.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{CudaSlice, CudaStream};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_gguf::{Gguf, Value};

use crate::expert_cache::ExpertBank;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::pixtral_vision::PixtralVisionTower;
use crate::ptx::Kernels;
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, QuantWeight};
use crate::tp::TpGroup;

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub max_context: usize,
    pub n_q_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub eps: f32,
    pub ln_eps: f32,
    pub kv_heads_per_layer: Vec<usize>,
    pub sliding_window: u32,
    pub is_swa: Vec<bool>,
    pub sparse_topk: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub ssm_heads: usize,
    pub ssm_state_dim: usize,
    pub ssm_inner_dim: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_decay_min: Option<f32>,
    pub hc_count: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub moe_latent_size: usize,
    pub moe_sigmoid: bool,
    pub moe_norm_weights: bool,
    pub expert_weights_scale: f32,
    pub router_bias_on_logits: bool,
    pub sqrelu_clamp: f32,
    pub final_softcap: f32,
    pub logit_scale: f32,
    pub mtp_depth: usize,
}

impl NemoChonkConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let b = |k: &str| g.arch_key(k).and_then(Value::as_bool);

        let n_layers = u("block_count").context("nemochonk: missing block_count")? as usize;
        let hidden = u("embedding_length").context("nemochonk: missing embedding_length")? as usize;
        let n_q_heads = u("attention.head_count").unwrap_or(32) as usize;
        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or_else(|| hidden / n_q_heads.max(1));
        // NemoChonk DSA attention is NoPE (`rope.dimension_count` absent -> 0).
        let rope_dim = u("rope.dimension_count").map(|x| x as usize).unwrap_or(0).min(head_dim);
        let rope_base = f("rope.freq_base").unwrap_or(10_000.0);
        let eps = f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let ln_eps = f("attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;

        let kv_heads_per_layer: Vec<usize> = match g.arch_key("attention.head_count_kv") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
            Some(v) => vec![v.as_u64().unwrap_or(1) as usize; n_layers],
            None => vec![1; n_layers],
        };
        let sliding_window = u("attention.sliding_window").unwrap_or(0) as u32;
        let is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![sliding_window > 0; n_layers],
        };

        let sparse_topk = u("attention.indexer.top_k").unwrap_or(0) as usize;
        let indexer_heads = u("attention.indexer.head_count").unwrap_or(0) as usize;
        let indexer_dim = u("attention.indexer.key_length").unwrap_or(0) as usize;

        let ssm_heads = u("ssm.time_step_rank").or_else(|| u("ssm.group_count")).unwrap_or(n_q_heads as u64) as usize;
        let ssm_state_dim = u("ssm.state_size").unwrap_or(128) as usize;
        let ssm_inner_dim = u("ssm.inner_size").unwrap_or(hidden as u64) as usize;
        let ssm_conv_kernel = u("ssm.conv_kernel").unwrap_or(4) as usize;
        let ssm_decay_min = f("ssm.decay_min").map(|x| x as f32);
        let hc_count = u("hyper_connection.count").unwrap_or(1).max(1) as usize;

        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let n_experts_used = u("expert_used_count").unwrap_or(0) as usize;
        let moe_latent_size = u("moe_latent_size").unwrap_or(0) as usize;
        let moe_sigmoid = u("expert_gating_func").unwrap_or(2) == 2;
        let moe_norm_weights = b("expert_weights_norm").unwrap_or(true);
        let expert_weights_scale = f("expert_weights_scale").unwrap_or(1.0) as f32;
        let router_bias_on_logits =
            g.arch_key("router_bias_space").and_then(Value::as_str).unwrap_or("score").eq_ignore_ascii_case("logit");
        // NemoChonk's non-gated squared-ReLU defaults to tanh clamp limit 16.0.
        let sqrelu_clamp = f("squared_relu_tanh_clamp_scale").unwrap_or(16.0) as f32;
        let final_softcap = f("final_logit_softcapping").unwrap_or(0.0) as f32;
        let logit_scale = f("logit_scale").unwrap_or(1.0) as f32;
        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .or_else(|| g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64))
            .context("nemochonk: missing vocab_size")? as usize;
        let max_context = u("context_length").unwrap_or(32768) as usize;
        let mtp_depth = u("mtp_depth").or_else(|| u("nextn_predict_layers")).unwrap_or(3) as usize;

        Ok(Self {
            hidden,
            n_layers,
            vocab,
            max_context,
            n_q_heads,
            head_dim,
            rope_dim,
            rope_base,
            eps,
            ln_eps,
            kv_heads_per_layer,
            sliding_window,
            is_swa,
            sparse_topk,
            indexer_heads,
            indexer_dim,
            ssm_heads,
            ssm_state_dim,
            ssm_inner_dim,
            ssm_conv_kernel,
            ssm_decay_min,
            hc_count,
            n_experts,
            n_experts_used,
            moe_latent_size,
            moe_sigmoid,
            moe_norm_weights,
            expert_weights_scale,
            router_bias_on_logits,
            sqrelu_clamp,
            final_softcap,
            logit_scale,
            mtp_depth,
        })
    }
}

#[derive(Clone)]
struct WideConn {
    read: Vec<f32>,  // [hc_count]
    mix: Vec<f32>,   // [hc_count * hc_count] (`in_s + out_s * hc_count`)
    write: Vec<f32>, // [hc_count]
}

impl WideConn {
    fn identity(hc_count: usize) -> Self {
        let mut mix = vec![0.0f32; hc_count * hc_count];
        for c in 0..hc_count {
            mix[c * hc_count + c] = 1.0;
        }
        let mut read = vec![0.0f32; hc_count];
        read[0] = 1.0;
        Self { read, mix, write: vec![1.0f32; hc_count] }
    }

    fn load(g: &Gguf, s: &Arc<CudaStream>, prefix: &str, hc_count: usize) -> Result<Self> {
        let r_name = format!("{prefix}_read.weight");
        if !g.has_tensor(&r_name) {
            return Ok(Self::identity(hc_count));
        }
        let read = load_f32_vec(g, s, &r_name)?.1;
        let mix = load_f32_vec(g, s, &format!("{prefix}_mix.weight"))?.1;
        let write = load_f32_vec(g, s, &format!("{prefix}_write.weight"))?.1;
        Ok(Self { read, mix, write })
    }
}

struct NcIndexer {
    idx_slot: usize,
    q_norm_w: CudaSlice<f32>,
    q_norm_b: Option<CudaSlice<f32>>,
    wq_b: QuantWeight,
    wk: QuantWeight,
    k_norm_w: CudaSlice<f32>,
    k_norm_b: Option<CudaSlice<f32>>,
    proj: QuantWeight,
}

#[allow(clippy::large_enum_variant)]
enum NcMixer {
    /// Exact Mistral Large 5 Gated DeltaProduct (`num_householder >= 1`, sharded over `nh_sh` heads).
    Gdp {
        linear_slot: usize,
        nh_sh: usize,
        num_hh: usize,
        head_k: usize,
        head_v: usize,
        wqkv_gate: QuantWeight, // `[nh_sh*hk + num_hh*nh_sh*hk + num_hh*nh_sh*hv + nh_sh*hv, hidden]`
        w_ab: QuantWeight,      // `[nh_sh + num_hh*nh_sh, hidden]`
        conv_w: Option<CudaSlice<f32>>,
        conv_b: Option<CudaSlice<f32>>,
        a_neg_exp: Vec<f32>, // `[nh_sh]`, negative `-exp(A_log)`
        dt_bias: Vec<f32>,   // `[nh_sh]`
        ssm_norm: Option<CudaSlice<f32>>,
        wo: QuantWeight, // row-parallel `[hidden, nh_sh * hv]`
    },
    /// Generic packed `ssm_in` / `attn_qkv` linear-attention fallback (synthetic tests).
    LinearFallback {
        linear_slot: usize,
        nh_sh: usize,
        in_proj: QuantWeight,
        conv_w: Option<CudaSlice<f32>>,
        conv_b: Option<CudaSlice<f32>>,
        a_neg_exp: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_w: Option<CudaSlice<f32>>,
        out_proj: QuantWeight,
    },
    /// DSA Sparse MQA / GQA Attention (`nqh_sh` query heads, `nkvh_sh` KV heads).
    Attention {
        attn_slot: usize,
        nqh_sh: usize,
        nkvh_sh: usize,
        wq: QuantWeight,
        wk: QuantWeight,
        wv: QuantWeight,
        wo: QuantWeight,
        q_norm: Option<CudaSlice<f32>>,
        k_norm: Option<CudaSlice<f32>>,
        indexer: Option<NcIndexer>,
    },
}

enum NcExperts {
    /// Expert-parallel resident shard owning global experts `[exp_start .. exp_start + up.len())`.
    Sharded { exp_start: usize, gate: Option<Vec<QuantWeight>>, up: Vec<QuantWeight>, down: Vec<QuantWeight> },
    /// Single-GPU Strata VRAM + Pinned-Host tiered expert bank.
    Tiered(ExpertBank),
}

impl NcExperts {
    fn expert_ff_dim(&self) -> usize {
        match self {
            Self::Sharded { up, .. } => up.first().map_or(1, |w| w.n_out),
            Self::Tiered(b) => b.expert_ff_dim(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum NcFfn {
    None,
    Dense {
        gate: Option<QuantWeight>,
        up: QuantWeight,   // col-parallel `[n_ff/W, hidden]`
        down: QuantWeight, // row-parallel `[hidden, n_ff/W]`
        act_kind: u32,
    },
    Moe {
        hc_moe_read: Option<Vec<f32>>,
        pre_exp_norm: Option<CudaSlice<f32>>,
        router: QuantWeight,
        router_bias: Option<Vec<f32>>,
        latent_down: Option<QuantWeight>, // replicated `[latent_dim, hidden]`
        routed_norm: Option<CudaSlice<f32>>,
        latent_up_sh: Option<QuantWeight>, // row-parallel `[hidden, latent_dim/W]`
        latent_col_start: usize,
        latent_col_count: usize,
        experts: NcExperts,
        shared: Option<(Option<QuantWeight>, QuantWeight, QuantWeight)>, // TP-sharded
        act_kind: u32,
    },
}

struct NcLayer {
    hc_attn: WideConn,
    mixer_norm: CudaSlice<f32>,
    mixer: NcMixer,
    hc_ffn: WideConn,
    ffn_norm: Option<CudaSlice<f32>>,
    ffn: NcFfn,
}

/// Companion sequential MTP block (`blk.{L}` from `mtp-*.gguf`), sharded across `W` GPUs.
struct MtpHead {
    enorm: Vec<Option<CudaSlice<f32>>>,
    hnorm: Vec<Option<CudaSlice<f32>>>,
    eh_proj: Vec<QuantWeight>, // replicated `[hidden, 2*hidden]` per GPU
    attn_norm: Vec<CudaSlice<f32>>,
    attn_wq: Vec<QuantWeight>,
    attn_wk: Vec<QuantWeight>,
    attn_wv: Vec<QuantWeight>,
    attn_wo: Vec<QuantWeight>,
    ffn_norm: Vec<CudaSlice<f32>>,
    ffn: Vec<NcFfn>,
    shared_head_norm: Vec<CudaSlice<f32>>,
    kv_pools: Vec<PagedKvPool>,
}

struct SyncCell(std::cell::UnsafeCell<CudaSlice<f32>>);
// SAFETY: Disjoint per-GPU writes separated from cross-GPU peer reads by `std::sync::Barrier`.
unsafe impl Sync for SyncCell {}
impl SyncCell {
    fn new(s: CudaSlice<f32>) -> Self {
        Self(std::cell::UnsafeCell::new(s))
    }
    fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

#[allow(clippy::too_many_arguments)]
fn all_reduce_coop(
    gi: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
) -> Result<()> {
    if w <= 1 {
        return Ok(());
    }
    let n = len as usize;
    s.synchronize()?;
    barrier.wait();
    {
        let own = unsafe { &*cells[gi].get() };
        s.memcpy_dtod(&own.slice(0..n), &mut acc.slice_mut(0..n))?;
    }
    for p in 0..w {
        if p == gi {
            continue;
        }
        let peer = unsafe { &*cells[p].get() };
        s.memcpy_dtod(&peer.slice(0..n), &mut recv.slice_mut(0..n))?;
        k.add_assign(acc, recv, len)?;
    }
    s.synchronize()?;
    barrier.wait();
    {
        let own = unsafe { &mut *cells[gi].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

type LinearCheckpoint = (usize, Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Per-GPU per-sequence recurrent GDP state (`conv_states` + `delta_states`).
struct GpuSeqLinearState {
    pos: usize,
    conv_states: Vec<CudaSlice<f32>>,
    delta_states: Vec<CudaSlice<f32>>,
    checkpoints: Vec<LinearCheckpoint>,
}

pub struct NemoChonkLoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub vram_expert_budget: Option<u64>,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub isq: IsqMode,
}

pub struct NemoChonkBackend {
    cfg: NemoChonkConfig,
    tp: TpGroup,
    world: usize,
    vocab_sh: usize,
    token_embd: Vec<QuantWeight>,                       // replicated per GPU for fast gather
    layers: Vec<Vec<NcLayer>>,                          // `[gpu][layer]`
    hc_head_read: Vec<f32>,                             // `[hc_count]`
    output_norm: Vec<CudaSlice<f32>>,                   // replicated per GPU
    output: Vec<QuantWeight>,                           // col-parallel `[vocab/W, hidden]`
    ones_head_v: Vec<CudaSlice<f32>>,                   // `[head_v]` (`64`) ones per GPU for grouped RMSNormGated
    kv_pools: Vec<PagedKvPool>,                         // `[gpu]`
    dsa_idx_pools: Vec<Vec<CudaSlice<u8>>>,             // `[gpu][idx_slot]`
    linear_conv_dims: Vec<usize>,                       // per `linear_slot` conv_dim on one GPU
    linear_state_elems: Vec<usize>,                     // per `linear_slot` delta_state len on one GPU
    seq_states: HashMap<SeqId, Vec<GpuSeqLinearState>>, // `seq -> [gpu]`
    fallback_tables: HashMap<SeqId, Vec<u32>>,
    next_fallback_block: u32,
    last_hidden: HashMap<SeqId, Vec<f32>>,
    vision: Option<PixtralVisionTower>,
    mtp: Option<MtpHead>,
}

impl NemoChonkBackend {
    pub fn load(path: impl AsRef<Path>, mut cfg: NemoChonkConfig, opts: NemoChonkLoadOpts) -> Result<Self> {
        let ordinals = if opts.ordinals.is_empty() { vec![0] } else { opts.ordinals.clone() };
        let g = Gguf::open(&path)?;
        let isq = opts.isq;

        // Pick largest power-of-two world size <= ordinals.len() that cleanly divides heads/experts/vocab.
        let mut world = ordinals.len();
        while world > 1 {
            let ok_q = cfg.n_q_heads.is_multiple_of(world);
            let ok_ssm = cfg.ssm_heads == 0 || cfg.ssm_heads.is_multiple_of(world);
            let ok_exp = cfg.n_experts == 0 || cfg.n_experts.is_multiple_of(world);
            let ok_lat = cfg.moe_latent_size == 0
                || (cfg.moe_latent_size.is_multiple_of(world) && (cfg.moe_latent_size / world).is_multiple_of(32));
            let ok_voc = cfg.vocab.is_multiple_of(world);
            if world.is_power_of_two() && ok_q && ok_ssm && ok_exp && ok_lat && ok_voc {
                break;
            }
            world -= 1;
        }
        let used_ords = &ordinals[..world];
        let tp = TpGroup::new(used_ords)?;
        let vocab_sh = cfg.vocab / world;

        let n_moe_layers = (0..cfg.n_layers).filter(|&i| g.has_tensor(&format!("blk.{i}.ffn_up_exps.weight"))).count();
        let hot_slots_per_layer = if let (Some(vram_b), true, 1) =
            (opts.vram_expert_budget, n_moe_layers > 0 && cfg.n_experts > 0, world)
        {
            let mut per_exp = 0usize;
            if let Some(first_moe) = (0..cfg.n_layers).find(|&i| g.has_tensor(&format!("blk.{i}.ffn_up_exps.weight"))) {
                for suffix in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    if let Ok(t) = g.tensor(&format!("blk.{first_moe}.{suffix}")) {
                        per_exp += t.n_bytes() / cfg.n_experts.max(1);
                    }
                }
            }
            let total_slots = (vram_b as usize) / per_exp.max(1);
            Some((total_slots / n_moe_layers).max(cfg.n_experts_used.max(4)))
        } else {
            None
        };

        let mut token_embd = Vec::with_capacity(world);
        for gi in 0..world {
            token_embd.push(QuantWeight::load_2d(&g, &tp.streams[gi], "token_embd.weight", IsqMode::None)?);
        }

        let mut layers: Vec<Vec<NcLayer>> = (0..world).map(|_| Vec::with_capacity(cfg.n_layers)).collect();
        let mut kv_dims = Vec::new();
        let mut linear_conv_dims = Vec::new();
        let mut linear_state_elems = Vec::new();
        let mut n_attn_layers = 0usize;
        let mut n_idx_layers = 0usize;

        let head_k = cfg.ssm_state_dim.max(1);
        let head_v = (cfg.ssm_inner_dim / cfg.ssm_heads.max(1)).max(1);

        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let hc_attn_0 = WideConn::load(&g, &tp.streams[0], &format!("{p}.hc_attn"), cfg.hc_count)?;
            let hc_ffn_0 = WideConn::load(&g, &tp.streams[0], &format!("{p}.hc_ffn"), cfg.hc_count)?;
            let kv_h = cfg.kv_heads_per_layer.get(il).copied().unwrap_or(0);

            if kv_h == 0 {
                let lin_slot = linear_conv_dims.len();
                let is_gdp = g.has_tensor(&format!("{p}.attn_q.weight"))
                    && g.has_tensor(&format!("{p}.attn_k.weight"))
                    && g.has_tensor(&format!("{p}.attn_v.weight"))
                    && g.has_tensor(&format!("{p}.attn_gate.weight"));

                if is_gdp {
                    let nh_sh = (cfg.ssm_heads / world).max(1);
                    let k_total = g.tensor(&format!("{p}.attn_k.weight"))?.dims[1] as usize;
                    let num_hh = (k_total / (cfg.ssm_heads * head_k).max(1)).max(1);
                    let conv_dim_sh = nh_sh * head_k + num_hh * nh_sh * head_k + num_hh * nh_sh * head_v;
                    linear_conv_dims.push(conv_dim_sh);
                    linear_state_elems.push(nh_sh * head_k * head_v);

                    let conv_host = g
                        .has_tensor(&format!("{p}.ssm_conv1d.weight"))
                        .then(|| load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_conv1d.weight")).map(|x| x.1))
                        .transpose()?;
                    let a_full = if g.has_tensor(&format!("{p}.ssm_a.weight")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_a.weight"))?.1
                    } else if g.has_tensor(&format!("{p}.ssm_a")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_a"))?
                            .1
                            .into_iter()
                            .map(|v| if v < 0.0 { v } else { -v.exp() })
                            .collect()
                    } else {
                        vec![-1.0f32; cfg.ssm_heads]
                    };
                    let dt_full = if g.has_tensor(&format!("{p}.ssm_dt.bias")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_dt.bias"))?.1
                    } else {
                        vec![0.0f32; cfg.ssm_heads]
                    };
                    let norm_full = g
                        .has_tensor(&format!("{p}.ssm_norm.weight"))
                        .then(|| load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_norm.weight")).map(|x| x.1))
                        .transpose()?;

                    let q_name = format!("{p}.attn_q.weight");
                    let k_name = format!("{p}.attn_k.weight");
                    let v_name = format!("{p}.attn_v.weight");
                    let g_name = format!("{p}.attn_gate.weight");
                    let al_name = format!("{p}.ssm_alpha.weight");
                    let be_name = format!("{p}.ssm_beta.weight");
                    let o_name = format!("{p}.attn_output.weight");

                    for gi in 0..world {
                        let s = &tp.streams[gi];
                        let h0 = gi * nh_sh;
                        let mut qkvg_parts: Vec<(&str, usize, usize)> = Vec::with_capacity(2 + 2 * num_hh);
                        qkvg_parts.push((&q_name, h0 * head_k, nh_sh * head_k));
                        for r in 0..num_hh {
                            qkvg_parts.push((&k_name, (r * cfg.ssm_heads + h0) * head_k, nh_sh * head_k));
                        }
                        for r in 0..num_hh {
                            qkvg_parts.push((&v_name, (r * cfg.ssm_heads + h0) * head_v, nh_sh * head_v));
                        }
                        qkvg_parts.push((&g_name, h0 * head_v, nh_sh * head_v));
                        let wqkv_gate = QuantWeight::concat_2d_col_shards(&g, s, &qkvg_parts, isq)?;

                        let mut ab_parts: Vec<(&str, usize, usize)> = Vec::with_capacity(1 + num_hh);
                        ab_parts.push((&al_name, h0, nh_sh));
                        for r in 0..num_hh {
                            ab_parts.push((&be_name, r * cfg.ssm_heads + h0, nh_sh));
                        }
                        let w_ab = QuantWeight::concat_2d_col_shards(&g, s, &ab_parts, IsqMode::None)?;

                        let conv_w = if let Some(ch) = &conv_host {
                            let ks = cfg.ssm_conv_kernel;
                            let mut c_sh = Vec::with_capacity(conv_dim_sh * ks);
                            let q_tot = cfg.ssm_heads * head_k;
                            let k_tot = num_hh * q_tot;
                            c_sh.extend_from_slice(&ch[h0 * head_k * ks..(h0 + nh_sh) * head_k * ks]);
                            for r in 0..num_hh {
                                let c0 = q_tot + (r * cfg.ssm_heads + h0) * head_k;
                                c_sh.extend_from_slice(&ch[c0 * ks..(c0 + nh_sh * head_k) * ks]);
                            }
                            for r in 0..num_hh {
                                let c0 = q_tot + k_tot + (r * cfg.ssm_heads + h0) * head_v;
                                c_sh.extend_from_slice(&ch[c0 * ks..(c0 + nh_sh * head_v) * ks]);
                            }
                            Some(s.clone_htod(&c_sh)?)
                        } else {
                            None
                        };
                        let conv_b = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.bias"))?;
                        let ssm_norm = norm_full
                            .as_ref()
                            .map(|nf| s.clone_htod(&nf[h0 * head_v..(h0 + nh_sh) * head_v]))
                            .transpose()?;
                        let wo = QuantWeight::load_2d_row_shard(&g, s, &o_name, isq, h0 * head_v, nh_sh * head_v)?;
                        let mixer_norm = load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0;
                        let (ffn_norm, ffn) =
                            Self::load_ffn_shard(&g, &tp, gi, world, &p, &cfg, isq, hot_slots_per_layer)?;
                        layers[gi].push(NcLayer {
                            hc_attn: hc_attn_0.clone(),
                            mixer_norm,
                            mixer: NcMixer::Gdp {
                                linear_slot: lin_slot,
                                nh_sh,
                                num_hh,
                                head_k,
                                head_v,
                                wqkv_gate,
                                w_ab,
                                conv_w,
                                conv_b,
                                a_neg_exp: a_full[h0..h0 + nh_sh].to_vec(),
                                dt_bias: dt_full[h0..h0 + nh_sh].to_vec(),
                                ssm_norm,
                                wo,
                            },
                            hc_ffn: hc_ffn_0.clone(),
                            ffn_norm,
                            ffn,
                        });
                    }
                } else {
                    // Synthetic / generic `ssm_in` fallback (`world == 1` or sharded).
                    let nh_sh = (cfg.ssm_heads / world).max(1);
                    linear_conv_dims.push(nh_sh * head_v + 2 * nh_sh * head_k);
                    linear_state_elems.push(nh_sh * head_k * head_v);
                    let in_name = if g.has_tensor(&format!("{p}.ssm_in.weight")) {
                        format!("{p}.ssm_in.weight")
                    } else {
                        format!("{p}.attn_qkv.weight")
                    };
                    let out_name = if g.has_tensor(&format!("{p}.ssm_out.weight")) {
                        format!("{p}.ssm_out.weight")
                    } else {
                        format!("{p}.attn_output.weight")
                    };
                    for gi in 0..world {
                        let s = &tp.streams[gi];
                        let mixer_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?
                            .or(load_opt_f32_vec(&g, s, &format!("{p}.ssm_norm.weight"))?)
                            .with_context(|| format!("nemochonk {p}: missing mixer norm"))?;
                        let in_proj = QuantWeight::load_2d(&g, s, &in_name, isq)?;
                        let out_proj = QuantWeight::load_2d(&g, s, &out_name, isq)?;
                        let conv_w = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.weight"))?;
                        let conv_b = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.bias"))?;
                        let a_neg_exp = vec![-2.0f32.exp(); nh_sh];
                        let dt_bias = vec![0.0f32; nh_sh];
                        let norm_w = load_opt_f32_vec(&g, s, &format!("{p}.ssm_out_norm.weight"))?;
                        let (ffn_norm, ffn) =
                            Self::load_ffn_shard(&g, &tp, gi, world, &p, &cfg, isq, hot_slots_per_layer)?;
                        layers[gi].push(NcLayer {
                            hc_attn: hc_attn_0.clone(),
                            mixer_norm,
                            mixer: NcMixer::LinearFallback {
                                linear_slot: lin_slot,
                                nh_sh,
                                in_proj,
                                conv_w,
                                conv_b,
                                a_neg_exp,
                                dt_bias,
                                norm_w,
                                out_proj,
                            },
                            hc_ffn: hc_ffn_0.clone(),
                            ffn_norm,
                            ffn,
                        });
                    }
                }
            } else {
                let attn_slot = n_attn_layers;
                n_attn_layers += 1;
                let nqh_sh = cfg.n_q_heads / world;
                let nkvh_sh = (kv_h / world).max(1);
                kv_dims.push(nkvh_sh * cfg.head_dim);

                let has_indexer = cfg.indexer_dim > 0 && g.has_tensor(&format!("{p}.indexer.attn_k.weight"));
                let cur_idx_slot = if has_indexer {
                    let sl = n_idx_layers;
                    n_idx_layers += 1;
                    Some(sl)
                } else {
                    None
                };

                for gi in 0..world {
                    let s = &tp.streams[gi];
                    let mixer_norm = load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0;
                    let q_start = gi * nqh_sh * cfg.head_dim;
                    let q_cnt = nqh_sh * cfg.head_dim;
                    let kv_head_start = (gi * kv_h / world) * cfg.head_dim;
                    let kv_cnt = nkvh_sh * cfg.head_dim;

                    let wq = QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_q.weight"), isq, q_start, q_cnt)?;
                    let wk = QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.attn_k.weight"),
                        isq,
                        kv_head_start,
                        kv_cnt,
                    )?;
                    let wv = QuantWeight::load_2d_col_shard(
                        &g,
                        s,
                        &format!("{p}.attn_v.weight"),
                        isq,
                        kv_head_start,
                        kv_cnt,
                    )?;
                    let wo =
                        QuantWeight::load_2d_row_shard(&g, s, &format!("{p}.attn_output.weight"), isq, q_start, q_cnt)?;
                    let q_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_q_norm.weight"))?;
                    let k_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_k_norm.weight"))?;

                    let indexer = if let Some(idx_slot) = cur_idx_slot {
                        Some(NcIndexer {
                            idx_slot,
                            q_norm_w: load_f32_vec(&g, s, &format!("{p}.indexer.q_norm.weight"))?.0,
                            q_norm_b: load_opt_f32_vec(&g, s, &format!("{p}.indexer.q_norm.bias"))?,
                            wq_b: QuantWeight::load_2d(&g, s, &format!("{p}.indexer.attn_q_b.weight"), isq)?,
                            wk: QuantWeight::load_2d(&g, s, &format!("{p}.indexer.attn_k.weight"), isq)?,
                            k_norm_w: load_f32_vec(&g, s, &format!("{p}.indexer.k_norm.weight"))?.0,
                            k_norm_b: load_opt_f32_vec(&g, s, &format!("{p}.indexer.k_norm.bias"))?,
                            proj: QuantWeight::load_2d(&g, s, &format!("{p}.indexer.proj.weight"), IsqMode::None)?,
                        })
                    } else {
                        None
                    };

                    let (ffn_norm, ffn) = Self::load_ffn_shard(&g, &tp, gi, world, &p, &cfg, isq, hot_slots_per_layer)?;
                    layers[gi].push(NcLayer {
                        hc_attn: hc_attn_0.clone(),
                        mixer_norm,
                        mixer: NcMixer::Attention {
                            attn_slot,
                            nqh_sh,
                            nkvh_sh,
                            wq,
                            wk,
                            wv,
                            wo,
                            q_norm,
                            k_norm,
                            indexer,
                        },
                        hc_ffn: hc_ffn_0.clone(),
                        ffn_norm,
                        ffn,
                    });
                }
            }
        }

        let hc_head_read = if g.has_tensor("hc_head_read.weight") {
            load_f32_vec(&g, &tp.streams[0], "hc_head_read.weight")?.1
        } else {
            let mut v = vec![0.0f32; cfg.hc_count];
            v[0] = 1.0;
            v
        };

        let mut output_norm = Vec::with_capacity(world);
        let mut output = Vec::with_capacity(world);
        let mut ones_head_v = Vec::with_capacity(world);
        let lm_name = if g.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        for gi in 0..world {
            let s = &tp.streams[gi];
            output_norm.push(load_f32_vec(&g, s, "output_norm.weight")?.0);
            output.push(QuantWeight::load_2d_col_shard(&g, s, lm_name, isq, gi * vocab_sh, vocab_sh)?);
            ones_head_v.push(s.clone_htod(&vec![1.0f32; head_v])?);
        }

        // Size per-GPU PagedKvPool + FP8 DSA indexer key pools from actual remaining GPU VRAM!
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(16);
        let kv_bytes_per_block_per_gpu: usize =
            (kv_dims.iter().map(|&d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>()
                + n_idx_layers * block_size * cfg.indexer_dim)
                .max(256);

        let min_free_vram = tp
            .ctxs
            .iter()
            .filter_map(|ctx| ctx.mem_get_info().ok().map(|(free, _)| free as u64))
            .min()
            .unwrap_or(8 << 30);
        // Reserve 15% of post-weight free VRAM (at least 2.5 GiB) for step activations, GDP states, and MTP/vision.
        let safe_vram_per_gpu = min_free_vram.saturating_sub((min_free_vram * 15 / 100).max(2560 << 20));
        let plan_per_gpu = if opts.kv_bytes_budget > 0 {
            (opts.kv_bytes_budget / world as u64).min(safe_vram_per_gpu)
        } else {
            safe_vram_per_gpu
        };
        let num_blocks = ((plan_per_gpu as usize) / kv_bytes_per_block_per_gpu).clamp(64, 524_288);

        let mut kv_pools = Vec::with_capacity(world);
        let mut dsa_idx_pools = Vec::with_capacity(world);
        for gi in 0..world {
            kv_pools.push(PagedKvPool::allocate(&tp.streams[gi], num_blocks, block_size, kv_dims.clone(), kv_dtype)?);
            let mut idx_p = Vec::with_capacity(n_idx_layers);
            for _ in 0..n_idx_layers {
                idx_p.push(tp.streams[gi].alloc_zeros::<u8>(num_blocks * block_size * cfg.indexer_dim.max(1))?);
            }
            dsa_idx_pools.push(idx_p);
        }

        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }
        tracing::info!(
            "NemoChonk loaded across {} GPU(s): {} layers ({} GDP, {} DSA, {} indexers), kv_blocks={} ({} tok capacity, {:?})",
            world,
            cfg.n_layers,
            linear_conv_dims.len(),
            n_attn_layers,
            n_idx_layers,
            num_blocks,
            num_blocks * block_size,
            kv_dtype
        );

        Ok(Self {
            cfg,
            tp,
            world,
            vocab_sh,
            token_embd,
            layers,
            hc_head_read,
            output_norm,
            output,
            ones_head_v,
            kv_pools,
            dsa_idx_pools,
            linear_conv_dims,
            linear_state_elems,
            seq_states: HashMap::new(),
            fallback_tables: HashMap::new(),
            next_fallback_block: 0,
            last_hidden: HashMap::new(),
            vision: None,
            mtp: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_ffn_shard(
        g: &Gguf,
        tp: &TpGroup,
        gi: usize,
        world: usize,
        p: &str,
        cfg: &NemoChonkConfig,
        isq: IsqMode,
        hot_slots_per_layer: Option<usize>,
    ) -> Result<(Option<CudaSlice<f32>>, NcFfn)> {
        let s = &tp.streams[gi];
        let ffn_norm = load_opt_f32_vec(g, s, &format!("{p}.ffn_norm.weight"))?;
        if g.has_tensor(&format!("{p}.ffn_up_exps.weight")) {
            let hc_moe_read = g
                .has_tensor(&format!("{p}.hc_moe_read.weight"))
                .then(|| load_f32_vec(g, s, &format!("{p}.hc_moe_read.weight")).map(|x| x.1))
                .transpose()?;
            let pre_exp_norm = load_opt_f32_vec(g, s, &format!("{p}.ffn_pre_exp_norm.weight"))?;
            let router = QuantWeight::load_2d(g, s, &format!("{p}.ffn_gate_inp.weight"), IsqMode::None)?;
            let router_bias = g
                .has_tensor(&format!("{p}.exp_probs_b.bias"))
                .then(|| load_f32_vec(g, s, &format!("{p}.exp_probs_b.bias")).map(|x| x.1))
                .transpose()?;
            let latent_down = g
                .has_tensor(&format!("{p}.ffn_latent_down.weight"))
                .then(|| QuantWeight::load_2d(g, s, &format!("{p}.ffn_latent_down.weight"), isq))
                .transpose()?;
            let routed_norm = load_opt_f32_vec(g, s, &format!("{p}.ffn_routed_norm.weight"))?;
            let (latent_up_sh, latent_col_start, latent_col_count) =
                if g.has_tensor(&format!("{p}.ffn_latent_up.weight")) {
                    let lat_in = g.tensor(&format!("{p}.ffn_latent_up.weight"))?.dims[0] as usize;
                    let sh = lat_in / world;
                    let c0 = gi * sh;
                    let lu = QuantWeight::load_2d_row_shard(g, s, &format!("{p}.ffn_latent_up.weight"), isq, c0, sh)?;
                    (Some(lu), c0, sh)
                } else {
                    (None, gi * (cfg.hidden / world), cfg.hidden / world)
                };

            let gate_exp_name = format!("{p}.ffn_gate_exps.weight");
            let has_gate_exp = g.has_tensor(&gate_exp_name);
            let act_kind = if has_gate_exp { 0 } else { 2 };
            let experts = if hot_slots_per_layer.is_some() && world == 1 {
                NcExperts::Tiered(ExpertBank::load(
                    &tp.ctxs[gi],
                    s,
                    g,
                    has_gate_exp.then_some(gate_exp_name.as_str()),
                    &format!("{p}.ffn_up_exps.weight"),
                    &format!("{p}.ffn_down_exps.weight"),
                    isq,
                    hot_slots_per_layer,
                    cfg.n_experts_used,
                )?)
            } else {
                let exp_per_gpu = cfg.n_experts / world;
                let exp_start = gi * exp_per_gpu;
                let gate = has_gate_exp
                    .then(|| QuantWeight::load_3d_expert_range(g, s, &gate_exp_name, isq, exp_start, exp_per_gpu))
                    .transpose()?;
                let up = QuantWeight::load_3d_expert_range(
                    g,
                    s,
                    &format!("{p}.ffn_up_exps.weight"),
                    isq,
                    exp_start,
                    exp_per_gpu,
                )?;
                let down = QuantWeight::load_3d_expert_range(
                    g,
                    s,
                    &format!("{p}.ffn_down_exps.weight"),
                    isq,
                    exp_start,
                    exp_per_gpu,
                )?;
                NcExperts::Sharded { exp_start, gate, up, down }
            };

            let shared = if g.has_tensor(&format!("{p}.ffn_up_shexp.weight")) {
                let s_tot = g.tensor(&format!("{p}.ffn_up_shexp.weight"))?.dims[1] as usize;
                let s_sh = s_tot / world;
                let r0 = gi * s_sh;
                let sg = g
                    .has_tensor(&format!("{p}.ffn_gate_shexp.weight"))
                    .then(|| QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_gate_shexp.weight"), isq, r0, s_sh))
                    .transpose()?;
                let su = QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_up_shexp.weight"), isq, r0, s_sh)?;
                let sd = QuantWeight::load_2d_row_shard(g, s, &format!("{p}.ffn_down_shexp.weight"), isq, r0, s_sh)?;
                Some((sg, su, sd))
            } else {
                None
            };

            Ok((
                ffn_norm,
                NcFfn::Moe {
                    hc_moe_read,
                    pre_exp_norm,
                    router,
                    router_bias,
                    latent_down,
                    routed_norm,
                    latent_up_sh,
                    latent_col_start,
                    latent_col_count,
                    experts,
                    shared,
                    act_kind,
                },
            ))
        } else if g.has_tensor(&format!("{p}.ffn_up.weight")) {
            let ff_tot = g.tensor(&format!("{p}.ffn_up.weight"))?.dims[1] as usize;
            let ff_sh = ff_tot / world;
            let r0 = gi * ff_sh;
            let gate = g
                .has_tensor(&format!("{p}.ffn_gate.weight"))
                .then(|| QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_gate.weight"), isq, r0, ff_sh))
                .transpose()?;
            let up = QuantWeight::load_2d_col_shard(g, s, &format!("{p}.ffn_up.weight"), isq, r0, ff_sh)?;
            let down = QuantWeight::load_2d_row_shard(g, s, &format!("{p}.ffn_down.weight"), isq, r0, ff_sh)?;
            let act_kind = if gate.is_some() { 0 } else { 2 };
            Ok((ffn_norm, NcFfn::Dense { gate, up, down, act_kind }))
        } else {
            Ok((ffn_norm, NcFfn::None))
        }
    }

    /// Attach a companion `mmproj-*.gguf` Pixtral vision tower on the first GPU of this replica.
    pub fn attach_vision(&mut self, mmproj_path: impl AsRef<Path>, ordinal: usize) -> Result<()> {
        let vt = PixtralVisionTower::load(mmproj_path, ordinal)?;
        self.vision = Some(vt);
        Ok(())
    }

    /// Attach a companion `mtp-*.gguf` sequential Multi-Token Prediction head across `self.tp`.
    pub fn attach_mtp(&mut self, mtp_path: impl AsRef<Path>, isq: IsqMode) -> Result<()> {
        let g = Gguf::open(&mtp_path)?;
        let mtp_il = self.cfg.n_layers;
        let p = format!("blk.{mtp_il}");
        if !g.has_tensor(&format!("{p}.nextn.eh_proj.weight")) {
            bail!("MTP GGUF missing {p}.nextn.eh_proj.weight");
        }
        let nqh_sh = self.cfg.n_q_heads / self.world;
        let kv_h = 1usize;
        let nkvh_sh = 1usize;
        let kv_dtype = self.kv_pools[0].dtype;
        let block_size = self.kv_pools[0].block_size;
        let mtp_blocks = (self.cfg.max_context / block_size + 4).clamp(64, 8192);

        let mut enorm = Vec::with_capacity(self.world);
        let mut hnorm = Vec::with_capacity(self.world);
        let mut eh_proj = Vec::with_capacity(self.world);
        let mut attn_norm = Vec::with_capacity(self.world);
        let mut attn_wq = Vec::with_capacity(self.world);
        let mut attn_wk = Vec::with_capacity(self.world);
        let mut attn_wv = Vec::with_capacity(self.world);
        let mut attn_wo = Vec::with_capacity(self.world);
        let mut ffn_norm = Vec::with_capacity(self.world);
        let mut ffn = Vec::with_capacity(self.world);
        let mut shared_head_norm = Vec::with_capacity(self.world);
        let mut kv_pools = Vec::with_capacity(self.world);

        for gi in 0..self.world {
            let s = &self.tp.streams[gi];
            enorm.push(load_opt_f32_vec(&g, s, &format!("{p}.nextn.enorm.weight"))?);
            hnorm.push(load_opt_f32_vec(&g, s, &format!("{p}.nextn.hnorm.weight"))?);
            eh_proj.push(QuantWeight::load_2d(&g, s, &format!("{p}.nextn.eh_proj.weight"), isq)?);
            attn_norm.push(load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0);
            let q0 = gi * nqh_sh * self.cfg.head_dim;
            let qc = nqh_sh * self.cfg.head_dim;
            let kv0 = (gi * kv_h / self.world) * self.cfg.head_dim;
            let kvc = nkvh_sh * self.cfg.head_dim;
            attn_wq.push(QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_q.weight"), isq, q0, qc)?);
            attn_wk.push(QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_k.weight"), isq, kv0, kvc)?);
            attn_wv.push(QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_v.weight"), isq, kv0, kvc)?);
            attn_wo.push(QuantWeight::load_2d_row_shard(&g, s, &format!("{p}.attn_output.weight"), isq, q0, qc)?);
            let (fn_w, ffn_sh) = Self::load_ffn_shard(&g, &self.tp, gi, self.world, &p, &self.cfg, isq, None)?;
            ffn_norm.push(fn_w.context("MTP missing ffn_norm")?);
            ffn.push(ffn_sh);
            shared_head_norm.push(load_f32_vec(&g, s, &format!("{p}.nextn.shared_head_norm.weight"))?.0);
            kv_pools.push(PagedKvPool::allocate(s, mtp_blocks, block_size, vec![kvc], kv_dtype)?);
        }

        self.mtp = Some(MtpHead {
            enorm,
            hnorm,
            eh_proj,
            attn_norm,
            attn_wq,
            attn_wk,
            attn_wv,
            attn_wo,
            ffn_norm,
            ffn,
            shared_head_norm,
            kv_pools,
        });
        Ok(())
    }

    fn ensure_seq_state(&mut self, seq: SeqId) -> Result<()> {
        if self.seq_states.contains_key(&seq) {
            return Ok(());
        }
        let conv_hist = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let n_lin = self.linear_conv_dims.len();
        let mut per_gpu = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            let s = &self.tp.streams[gi];
            let mut conv_states = Vec::with_capacity(n_lin);
            let mut delta_states = Vec::with_capacity(n_lin);
            for sl in 0..n_lin {
                conv_states.push(s.alloc_zeros::<f32>((conv_hist * self.linear_conv_dims[sl]).max(1))?);
                delta_states.push(s.alloc_zeros::<f32>(self.linear_state_elems[sl].max(1))?);
            }
            per_gpu.push(GpuSeqLinearState { pos: 0, conv_states, delta_states, checkpoints: Vec::new() });
        }
        self.seq_states.insert(seq, per_gpu);
        Ok(())
    }

    fn ensure_block_table(&mut self, seq: SeqId, needed_len: usize, provided: &[u32]) -> Result<Vec<u32>> {
        if !provided.is_empty() {
            return Ok(provided.to_vec());
        }
        let bs = self.kv_pools[0].block_size;
        let max_blks = self.kv_pools[0].num_blocks as u32;
        let needed_blks = needed_len.div_ceil(bs).max(1);
        let entry = self.fallback_tables.entry(seq).or_default();
        while entry.len() < needed_blks {
            let blk = self.next_fallback_block % max_blks.max(1);
            self.next_fallback_block = self.next_fallback_block.wrapping_add(1);
            entry.push(blk);
        }
        Ok(entry.clone())
    }

    fn record_seq_checkpoint(&mut self, seq: SeqId) -> Result<()> {
        let Some(per_gpu) = self.seq_states.get_mut(&seq) else {
            return Ok(());
        };
        for (gi, st) in per_gpu.iter_mut().enumerate() {
            let s = &self.tp.streams[gi];
            let mut c_snap = Vec::with_capacity(st.conv_states.len());
            let mut d_snap = Vec::with_capacity(st.delta_states.len());
            for cs in &st.conv_states {
                c_snap.push(s.clone_dtoh(cs)?);
            }
            for ds in &st.delta_states {
                d_snap.push(s.clone_dtoh(ds)?);
            }
            st.checkpoints.push((st.pos, c_snap, d_snap));
        }
        Ok(())
    }
}

/// GPU-side wide-residual readout: `out = sum_{c=0..C} read[c] * streams[c]`.
fn wide_read_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &[CudaSlice<f32>],
    read: &[f32],
    out: &mut CudaSlice<f32>,
    tmp: &mut CudaSlice<f32>,
    len: usize,
) -> Result<()> {
    let n = len as u32;
    let c0 = read.first().copied().unwrap_or(1.0);
    s.memcpy_dtod(&streams[0].slice(0..len), &mut out.slice_mut(0..len))?;
    if (c0 - 1.0).abs() > 1e-7 {
        k.scale(out, c0, n)?;
    }
    for (ci, st) in streams.iter().enumerate().skip(1) {
        let w = read.get(ci).copied().unwrap_or(0.0);
        if w.abs() <= 1e-9 {
            continue;
        }
        s.memcpy_dtod(&st.slice(0..len), &mut tmp.slice_mut(0..len))?;
        k.scale(tmp, w, n)?;
        k.add_assign(out, tmp, n)?;
    }
    Ok(())
}

/// GPU-side wide-residual write + retention mix:
/// `new_streams[out_c] = sum_{in_c} mix[in_c + out_c * C] * streams[in_c] + write[out_c] * branch`.
fn wide_write_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &mut [CudaSlice<f32>],
    next_streams: &mut [CudaSlice<f32>],
    branch: &CudaSlice<f32>,
    conn: &WideConn,
    tmp: &mut CudaSlice<f32>,
    len: usize,
) -> Result<()> {
    let c_cnt = streams.len();
    let n = len as u32;
    for out_c in 0..c_cnt {
        let mut initialized = false;
        for in_c in 0..c_cnt {
            let m_val = conn.mix.get(in_c + out_c * c_cnt).copied().unwrap_or(if in_c == out_c { 1.0 } else { 0.0 });
            if m_val.abs() <= 1e-9 {
                continue;
            }
            if !initialized {
                s.memcpy_dtod(&streams[in_c].slice(0..len), &mut next_streams[out_c].slice_mut(0..len))?;
                if (m_val - 1.0).abs() > 1e-7 {
                    k.scale(&mut next_streams[out_c], m_val, n)?;
                }
                initialized = true;
            } else {
                s.memcpy_dtod(&streams[in_c].slice(0..len), &mut tmp.slice_mut(0..len))?;
                k.scale(tmp, m_val, n)?;
                k.add_assign(&mut next_streams[out_c], tmp, n)?;
            }
        }
        if !initialized {
            s.memcpy_htod(&vec![0.0f32; len], &mut next_streams[out_c].slice_mut(0..len))?;
        }
        let w_val = conn.write.get(out_c).copied().unwrap_or(0.0);
        if w_val.abs() > 1e-9 {
            s.memcpy_dtod(&branch.slice(0..len), &mut tmp.slice_mut(0..len))?;
            if (w_val - 1.0).abs() > 1e-7 {
                k.scale(tmp, w_val, n)?;
            }
            k.add_assign(&mut next_streams[out_c], tmp, n)?;
        }
    }
    for c in 0..c_cnt {
        std::mem::swap(&mut streams[c], &mut next_streams[c]);
    }
    Ok(())
}

/// Compute GDP bounded log-decay `exp(max(a_neg_exp * softplus(alpha + dt_bias), decay_min))`.
#[inline]
pub(crate) fn compute_gdp_decay(a_neg_exp: f32, alpha: f32, dt_bias: f32, decay_min: Option<f32>) -> f32 {
    let x = alpha + dt_bias;
    let sp = if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    };
    let mut log_d = a_neg_exp * sp;
    if let Some(lo) = decay_min {
        if log_d < lo {
            log_d = lo;
        }
    }
    log_d.exp().clamp(0.0, 1.0)
}

/// Exact Mistral Large 5 sigmoid/softmax + load-balancing bias top-k routing (`"logit"` or `"score"` space).
pub(crate) fn route_nc_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    use_sigmoid: bool,
    norm_weights: bool,
    bias_on_logits: bool,
    routed_scale: f32,
) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let b = bias.and_then(|bv| bv.get(i).copied()).unwrap_or(0.0);
            let rank = if use_sigmoid {
                if bias_on_logits {
                    l + b // monotone with sigmoid(l + b), matching `_sigmoid_bias_topk_kernel`!
                } else {
                    1.0 / (1.0 + (-l).exp()) + b
                }
            } else {
                l + b
            };
            (i, rank, l)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    if use_sigmoid {
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, 1.0 / (1.0 + (-l).exp()))).collect();
        if norm_weights {
            let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
            for (_, w) in &mut out {
                *w = (*w / sum) * routed_scale;
            }
        } else if (routed_scale - 1.0).abs() > 1e-6 {
            for (_, w) in &mut out {
                *w *= routed_scale;
            }
        }
        out
    } else {
        let mx = scored.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max);
        let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, l)| (i, (l - mx).exp())).collect();
        let sum: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        for (_, w) in &mut out {
            *w = (*w / sum) * routed_scale;
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_gdp_tokens(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    ones_hv: &CudaSlice<f32>,
    seq_states: &mut [&mut GpuSeqLinearState], // len 1 for prefill/single, len B for batched decode
    linear_slot: usize,
    nh_sh: usize,
    num_hh: usize,
    head_k: usize,
    head_v: usize,
    wqkv_gate: &QuantWeight,
    w_ab: &QuantWeight,
    conv_w: Option<&CudaSlice<f32>>,
    conv_b: Option<&CudaSlice<f32>>,
    a_neg_exp: &[f32],
    dt_bias: &[f32],
    ssm_norm: Option<&CudaSlice<f32>>,
    wo: &QuantWeight,
    normed: &CudaSlice<f32>,
    o_part: &mut CudaSlice<f32>,
    t_n: usize,
) -> Result<()> {
    let m = t_n as u32;
    let q_dim = nh_sh * head_k;
    let k_dim = num_hh * q_dim;
    let v_dim = num_hh * nh_sh * head_v;
    let gate_dim = nh_sh * head_v;
    let conv_dim = q_dim + k_dim + v_dim;
    let total_qkvg = conv_dim + gate_dim;
    let ab_dim = nh_sh + num_hh * nh_sh;

    let mut qkvg_all = s.alloc_zeros::<f32>(t_n * total_qkvg)?;
    let mut ab_all = s.alloc_zeros::<f32>(t_n * ab_dim)?;
    wqkv_gate.matmul(k, &mut qkvg_all, normed, None, m)?;
    w_ab.matmul(k, &mut ab_all, normed, None, m)?;
    let ab_host = s.clone_dtoh(&ab_all)?;

    let mut qkv_row = s.alloc_zeros::<f32>(conv_dim)?;
    let mut conv_out = s.alloc_zeros::<f32>(conv_dim)?;
    let mut gate_row = s.alloc_zeros::<f32>(gate_dim)?;
    let zero_q = s.alloc_zeros::<f32>(q_dim)?;
    let mut q_buf = s.alloc_zeros::<f32>(q_dim)?;
    let mut k_buf = s.alloc_zeros::<f32>(q_dim)?;
    let mut v_buf = s.alloc_zeros::<f32>(gate_dim)?;
    let ones_decay = s.clone_htod(&vec![1.0f32; nh_sh])?;
    let mut step_out = s.alloc_zeros::<f32>(gate_dim)?;
    let mut all_v_out = s.alloc_zeros::<f32>(t_n * gate_dim)?;

    let batched_seqs = seq_states.len() == t_n && t_n > 1;

    for ti in 0..t_n {
        let st: &mut GpuSeqLinearState = if batched_seqs { &mut *seq_states[ti] } else { &mut *seq_states[0] };
        let row_base = ti * total_qkvg;
        s.memcpy_dtod(&qkvg_all.slice(row_base..row_base + conv_dim), &mut qkv_row)?;
        s.memcpy_dtod(&qkvg_all.slice(row_base + conv_dim..row_base + total_qkvg), &mut gate_row)?;

        if let Some(cw) = conv_w {
            k.causal_conv1d_step(
                &mut conv_out,
                &mut st.conv_states[linear_slot],
                &qkv_row,
                cw,
                conv_b,
                conv_dim as u32,
                cfg.ssm_conv_kernel as u32,
                true,
            )?;
        } else {
            s.memcpy_dtod(&qkv_row, &mut conv_out)?;
            k.silu_inplace(&mut conv_out, conv_dim as u32)?;
        }

        let ab_row = &ab_host[ti * ab_dim..(ti + 1) * ab_dim];
        let mut decay_vec = vec![1.0f32; nh_sh];
        for h in 0..nh_sh {
            decay_vec[h] = compute_gdp_decay(
                a_neg_exp.get(h).copied().unwrap_or(-1.0),
                ab_row[h],
                dt_bias.get(h).copied().unwrap_or(0.0),
                cfg.ssm_decay_min,
            );
        }
        let decay_dev = s.clone_htod(&decay_vec)?;

        s.memcpy_dtod(&conv_out.slice(0..q_dim), &mut q_buf)?;
        for r in 0..num_hh {
            let k_off = q_dim + r * q_dim;
            let v_off = q_dim + k_dim + r * gate_dim;
            s.memcpy_dtod(&conv_out.slice(k_off..k_off + q_dim), &mut k_buf)?;
            s.memcpy_dtod(&conv_out.slice(v_off..v_off + gate_dim), &mut v_buf)?;

            let mut beta_vec = vec![0.5f32; nh_sh];
            for h in 0..nh_sh {
                let raw_b = ab_row[nh_sh + r * nh_sh + h];
                beta_vec[h] = 1.0 / (1.0 + (-raw_b).exp());
            }
            let beta_dev = s.clone_htod(&beta_vec)?;
            let q_ref = if r + 1 == num_hh { &q_buf } else { &zero_q };
            let d_ref = if r == 0 { &decay_dev } else { &ones_decay };

            k.gated_delta_step(
                &mut step_out,
                &mut st.delta_states[linear_slot],
                q_ref,
                &k_buf,
                &v_buf,
                d_ref,
                &beta_dev,
                nh_sh as u32,
                head_k as u32,
                head_v as u32,
            )?;
        }

        // `RMSNormGated(group_size = head_v, norm_before_gate = False, activation = "silu")`:
        // `out = rms_norm_per_head(step_out * silu(gate_row)) * ssm_norm`
        k.silu_inplace(&mut gate_row, gate_dim as u32)?;
        k.mul_assign(&mut step_out, &gate_row, gate_dim as u32)?;
        k.rms_norm_inplace(&mut step_out, ones_hv, cfg.eps, nh_sh as u32, head_v as u32)?;
        if let Some(nw) = ssm_norm {
            k.mul_assign(&mut step_out, nw, gate_dim as u32)?;
        }
        s.memcpy_dtod(&step_out, &mut all_v_out.slice_mut(ti * gate_dim..(ti + 1) * gate_dim))?;
    }

    wo.matmul(k, o_part, &all_v_out, None, m)
}

#[allow(clippy::too_many_arguments)]
fn exec_linear_fallback(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    seq_state: &mut GpuSeqLinearState,
    linear_slot: usize,
    nh_sh: usize,
    in_proj: &QuantWeight,
    conv_w: Option<&CudaSlice<f32>>,
    conv_b: Option<&CudaSlice<f32>>,
    a_neg_exp: &[f32],
    dt_bias: &[f32],
    norm_w: Option<&CudaSlice<f32>>,
    out_proj: &QuantWeight,
    x_in: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    t_n: usize,
) -> Result<()> {
    let hk = cfg.ssm_state_dim.max(1);
    let hv = (cfg.ssm_inner_dim / cfg.ssm_heads.max(1)).max(1);
    let qk_dim = nh_sh * hk;
    let v_dim = nh_sh * hv;
    let proj_dim = in_proj.n_out;

    let mut proj_all = s.alloc_zeros::<f32>(t_n * proj_dim)?;
    in_proj.matmul(k, &mut proj_all, x_in, None, t_n as u32)?;
    let proj_host = s.clone_dtoh(&proj_all)?;

    let mut step_out = s.alloc_zeros::<f32>(v_dim)?;
    let mut all_v_out = s.alloc_zeros::<f32>(t_n * v_dim)?;

    for ti in 0..t_n {
        let row = &proj_host[ti * proj_dim..(ti + 1) * proj_dim];
        let mut q_vec = vec![0.0f32; qk_dim];
        let mut k_vec = vec![0.0f32; qk_dim];
        let mut v_vec = vec![0.0f32; v_dim];
        let mut z_vec = vec![1.0f32; v_dim];
        let mut decay_vec = vec![0.95f32; nh_sh];
        let mut beta_vec = vec![0.5f32; nh_sh];

        let mut cursor = 0usize;
        if proj_dim >= 2 * v_dim + 2 * qk_dim {
            z_vec.copy_from_slice(&row[0..v_dim]);
            cursor += v_dim;
        }
        let v_take = v_dim.min(proj_dim.saturating_sub(cursor));
        v_vec[..v_take].copy_from_slice(&row[cursor..cursor + v_take]);
        cursor += v_take;
        let q_take = qk_dim.min(proj_dim.saturating_sub(cursor));
        q_vec[..q_take].copy_from_slice(&row[cursor..cursor + q_take]);
        cursor += q_take;
        let k_take = qk_dim.min(proj_dim.saturating_sub(cursor));
        k_vec[..k_take].copy_from_slice(&row[cursor..cursor + k_take]);
        cursor += k_take;

        for h in 0..nh_sh {
            decay_vec[h] = compute_gdp_decay(
                a_neg_exp.get(h).copied().unwrap_or(-1.0),
                row.get(cursor + h).copied().unwrap_or(0.0),
                dt_bias.get(h).copied().unwrap_or(0.0),
                cfg.ssm_decay_min,
            );
            let raw_b = row.get(cursor + nh_sh + h).copied().unwrap_or(0.0);
            beta_vec[h] = 1.0 / (1.0 + (-raw_b).exp());
        }

        let mut q_dev = s.clone_htod(&q_vec)?;
        let mut k_dev = s.clone_htod(&k_vec)?;
        let mut v_dev = s.clone_htod(&v_vec)?;
        if let Some(cw) = conv_w {
            if cw.len() == v_dim * cfg.ssm_conv_kernel {
                let mut v_conv = s.alloc_zeros::<f32>(v_dim)?;
                k.causal_conv1d_step(
                    &mut v_conv,
                    &mut seq_state.conv_states[linear_slot],
                    &v_dev,
                    cw,
                    conv_b,
                    v_dim as u32,
                    cfg.ssm_conv_kernel as u32,
                    true,
                )?;
                v_dev = v_conv;
            } else {
                k.silu_inplace(&mut q_dev, qk_dim as u32)?;
                k.silu_inplace(&mut k_dev, qk_dim as u32)?;
                k.silu_inplace(&mut v_dev, v_dim as u32)?;
            }
        } else {
            k.silu_inplace(&mut q_dev, qk_dim as u32)?;
            k.silu_inplace(&mut k_dev, qk_dim as u32)?;
            k.silu_inplace(&mut v_dev, v_dim as u32)?;
        }

        let decay_dev = s.clone_htod(&decay_vec)?;
        let beta_dev = s.clone_htod(&beta_vec)?;
        k.gated_delta_step(
            &mut step_out,
            &mut seq_state.delta_states[linear_slot],
            &q_dev,
            &k_dev,
            &v_dev,
            &decay_dev,
            &beta_dev,
            nh_sh as u32,
            hk as u32,
            hv as u32,
        )?;

        if proj_dim >= 2 * v_dim + 2 * qk_dim {
            let mut z_dev = s.clone_htod(&z_vec)?;
            k.silu_inplace(&mut z_dev, v_dim as u32)?;
            k.mul_assign(&mut step_out, &z_dev, v_dim as u32)?;
        }
        if let Some(nw) = norm_w {
            if nw.len() == v_dim {
                k.rms_norm_inplace(&mut step_out, nw, cfg.eps, 1, v_dim as u32)?;
            }
        }
        s.memcpy_dtod(&step_out, &mut all_v_out.slice_mut(ti * v_dim..(ti + 1) * v_dim))?;
    }

    out_proj.matmul(k, out, &all_v_out, None, t_n as u32)
}

#[allow(clippy::too_many_arguments)]
fn exec_dsa_attention_single(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    kv_pool: &mut PagedKvPool,
    dsa_idx_pools: &mut [CudaSlice<u8>],
    shared_dsa_sel: &mut Option<CudaSlice<u32>>,
    shared_dsa_len: &mut u32,
    attn_slot: usize,
    nqh_sh: usize,
    nkvh_sh: usize,
    wq: &QuantWeight,
    wk: &QuantWeight,
    wv: &QuantWeight,
    wo: &QuantWeight,
    q_norm: Option<&CudaSlice<f32>>,
    k_norm: Option<&CudaSlice<f32>>,
    indexer: Option<&NcIndexer>,
    swa: bool,
    normed: &CudaSlice<f32>,
    o_part: &mut CudaSlice<f32>,
    start_pos: usize,
    t_n: usize,
    block_table: &[u32],
) -> Result<()> {
    let m = t_n as u32;
    let hd = cfg.head_dim;
    let q_dim = nqh_sh * hd;
    let kv_dim = nkvh_sh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let window = if swa { cfg.sliding_window } else { 0 };

    let mut q = s.alloc_zeros::<f32>(t_n * q_dim)?;
    let mut kbuf = s.alloc_zeros::<f32>(t_n * kv_dim)?;
    let mut vbuf = s.alloc_zeros::<f32>(t_n * kv_dim)?;
    wq.matmul(k, &mut q, normed, None, m)?;
    wk.matmul(k, &mut kbuf, normed, None, m)?;
    wv.matmul(k, &mut vbuf, normed, None, m)?;

    if let Some(qn) = q_norm {
        k.rms_norm_inplace(&mut q, qn, cfg.eps, (t_n * nqh_sh) as u32, hd as u32)?;
    }
    if let Some(kn) = k_norm {
        k.rms_norm_inplace(&mut kbuf, kn, cfg.eps, (t_n * nkvh_sh) as u32, hd as u32)?;
    }
    if cfg.rope_dim > 0 {
        let half = cfg.rope_dim / 2;
        let mut cos = vec![0.0f32; t_n * half];
        let mut sin = vec![0.0f32; t_n * half];
        for ti in 0..t_n {
            let p = (start_pos + ti) as f64;
            for pair in 0..half {
                let freq = 1.0 / cfg.rope_base.powf((2 * pair) as f64 / cfg.rope_dim as f64);
                let ang = p * freq;
                cos[ti * half + pair] = ang.cos() as f32;
                sin[ti * half + pair] = ang.sin() as f32;
            }
        }
        let cos_d = s.clone_htod(&cos)?;
        let sin_d = s.clone_htod(&sin)?;
        k.rope_partial(&mut q, &cos_d, &sin_d, m, nqh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
        k.rope_partial(&mut kbuf, &cos_d, &sin_d, m, nkvh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
    }

    let slots = kv_pool.build_slots(block_table, start_pos, t_n)?;
    let slots_dev = s.clone_htod(&slots)?;
    let btable_dev = s.clone_htod(block_table)?;
    kv_pool.write_layer(k, attn_slot, &kbuf, &vbuf, &slots_dev, m)?;

    let seq_len = start_pos + t_n;
    if let Some(idx) = indexer {
        let idx_dim = cfg.indexer_dim;
        let idx_heads = cfg.indexer_heads.max(1);
        let mut k_raw = s.alloc_zeros::<f32>(t_n * idx_dim)?;
        idx.wk.matmul(k, &mut k_raw, normed, None, m)?;
        let mut k_normed = s.alloc_zeros::<f32>(t_n * idx_dim)?;
        k.layer_norm(&mut k_normed, &k_raw, &idx.k_norm_w, idx.k_norm_b.as_ref(), cfg.ln_eps, m, idx_dim as u32)?;
        k.dsa_index_write_fp8(&mut dsa_idx_pools[idx.idx_slot], &k_normed, &slots_dev, m, idx_dim as u32)?;

        if t_n == 1 && cfg.sparse_topk > 0 && seq_len > cfg.sparse_topk {
            let mut q_in = s.alloc_zeros::<f32>(cfg.hidden)?;
            k.layer_norm(&mut q_in, normed, &idx.q_norm_w, idx.q_norm_b.as_ref(), cfg.ln_eps, 1, cfg.hidden as u32)?;
            let mut q_all = s.alloc_zeros::<f32>(idx_heads * idx_dim)?;
            idx.wq_b.matmul(k, &mut q_all, &q_in, None, 1)?;
            let mut w_dev = s.alloc_zeros::<f32>(idx_heads)?;
            idx.proj.matmul(k, &mut w_dev, normed, None, 1)?;
            let w_host = s.clone_dtoh(&w_dev)?;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();

            let mut total_scores = vec![0.0f32; seq_len];
            let mut q_head = s.alloc_zeros::<f32>(idx_dim)?;
            let mut scores_dev = s.alloc_zeros::<f32>(seq_len)?;
            for ih in 0..idx_heads {
                s.memcpy_dtod(&q_all.slice(ih * idx_dim..(ih + 1) * idx_dim), &mut q_head)?;
                k.dsa_index_score_fp8(
                    &mut scores_dev,
                    &q_head,
                    &dsa_idx_pools[idx.idx_slot],
                    &btable_dev,
                    seq_len as u32,
                    kv_pool.block_size as u32,
                    idx_dim as u32,
                    1.0,
                )?;
                let sh = s.clone_dtoh(&scores_dev)?;
                let wh = w_host[ih] * w_scale;
                for (dst, &sv) in total_scores.iter_mut().zip(&sh) {
                    if sv > 0.0 {
                        *dst += wh * sv;
                    }
                }
            }
            // Always retain attention sink 0 + local causal tail!
            total_scores[0] = f32::INFINITY;
            for j in seq_len.saturating_sub(16)..seq_len {
                total_scores[j] = f32::INFINITY;
            }
            let mut order: Vec<u32> = (0..seq_len as u32).collect();
            let topk = cfg.sparse_topk.min(seq_len);
            order.select_nth_unstable_by(topk - 1, |&a, &b| {
                total_scores[b as usize].total_cmp(&total_scores[a as usize])
            });
            order.truncate(topk);
            order.sort_unstable();
            *shared_dsa_len = order.len() as u32;
            *shared_dsa_sel = Some(s.clone_htod(&order)?);
        } else {
            *shared_dsa_sel = None;
            *shared_dsa_len = 0;
        }
    }

    let mut attn = s.alloc_zeros::<f32>(t_n * q_dim)?;
    if t_n == 1 && cfg.sparse_topk > 0 && seq_len > cfg.sparse_topk {
        if let Some(sel_dev) = shared_dsa_sel.as_ref() {
            k.paged_attn_dsa_sparse(
                &mut attn,
                &q,
                &kv_pool.k_pools[attn_slot],
                &kv_pool.v_pools[attn_slot],
                &btable_dev,
                sel_dev,
                *shared_dsa_len,
                kv_pool.block_size as u32,
                nqh_sh as u32,
                nkvh_sh as u32,
                hd as u32,
                scale,
                0.0,
                kv_pool.dtype.code(),
            )?;
            return wo.matmul(k, o_part, &attn, None, 1);
        }
    }

    k.paged_attn_prefill(
        &mut attn,
        &q,
        &kv_pool.k_pools[attn_slot],
        &kv_pool.v_pools[attn_slot],
        &btable_dev,
        start_pos as u32,
        m,
        kv_pool.block_size as u32,
        nqh_sh as u32,
        nkvh_sh as u32,
        hd as u32,
        scale,
        window,
        0.0,
        kv_pool.dtype.code(),
    )?;
    wo.matmul(k, o_part, &attn, None, m)
}

#[allow(clippy::too_many_arguments)]
fn exec_dsa_attention_batched(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    kv_pool: &mut PagedKvPool,
    dsa_idx_pools: &mut [CudaSlice<u8>],
    shared_dsa_sels: &mut [Option<(CudaSlice<u32>, u32)>],
    attn_slot: usize,
    nqh_sh: usize,
    nkvh_sh: usize,
    wq: &QuantWeight,
    wk: &QuantWeight,
    wv: &QuantWeight,
    wo: &QuantWeight,
    q_norm: Option<&CudaSlice<f32>>,
    k_norm: Option<&CudaSlice<f32>>,
    indexer: Option<&NcIndexer>,
    swa: bool,
    normed: &CudaSlice<f32>,
    o_part: &mut CudaSlice<f32>,
    positions: &[usize],
    block_tables: &[Vec<u32>],
) -> Result<()> {
    let b_n = positions.len();
    let m = b_n as u32;
    let hd = cfg.head_dim;
    let q_dim = nqh_sh * hd;
    let kv_dim = nkvh_sh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let window = if swa { cfg.sliding_window } else { 0 };

    // Batched `m = B` Q/K/V GEMMs read weights ONCE across all B users!
    let mut q = s.alloc_zeros::<f32>(b_n * q_dim)?;
    let mut kbuf = s.alloc_zeros::<f32>(b_n * kv_dim)?;
    let mut vbuf = s.alloc_zeros::<f32>(b_n * kv_dim)?;
    wq.matmul(k, &mut q, normed, None, m)?;
    wk.matmul(k, &mut kbuf, normed, None, m)?;
    wv.matmul(k, &mut vbuf, normed, None, m)?;

    if let Some(qn) = q_norm {
        k.rms_norm_inplace(&mut q, qn, cfg.eps, (b_n * nqh_sh) as u32, hd as u32)?;
    }
    if let Some(kn) = k_norm {
        k.rms_norm_inplace(&mut kbuf, kn, cfg.eps, (b_n * nkvh_sh) as u32, hd as u32)?;
    }

    let mut all_slots = Vec::with_capacity(b_n);
    for bi in 0..b_n {
        let sl = kv_pool.build_slots(&block_tables[bi], positions[bi], 1)?[0];
        all_slots.push(sl);
    }
    let slots_dev = s.clone_htod(&all_slots)?;
    kv_pool.write_layer(k, attn_slot, &kbuf, &vbuf, &slots_dev, m)?;

    if let Some(idx) = indexer {
        let idx_dim = cfg.indexer_dim;
        let idx_heads = cfg.indexer_heads.max(1);
        let mut k_raw = s.alloc_zeros::<f32>(b_n * idx_dim)?;
        idx.wk.matmul(k, &mut k_raw, normed, None, m)?;
        let mut k_normed = s.alloc_zeros::<f32>(b_n * idx_dim)?;
        k.layer_norm(&mut k_normed, &k_raw, &idx.k_norm_w, idx.k_norm_b.as_ref(), cfg.ln_eps, m, idx_dim as u32)?;
        k.dsa_index_write_fp8(&mut dsa_idx_pools[idx.idx_slot], &k_normed, &slots_dev, m, idx_dim as u32)?;

        let any_sparse = cfg.sparse_topk > 0 && positions.iter().any(|&p| p + 1 > cfg.sparse_topk);
        if any_sparse {
            let mut q_in = s.alloc_zeros::<f32>(b_n * cfg.hidden)?;
            k.layer_norm(&mut q_in, normed, &idx.q_norm_w, idx.q_norm_b.as_ref(), cfg.ln_eps, m, cfg.hidden as u32)?;
            let mut q_all = s.alloc_zeros::<f32>(b_n * idx_heads * idx_dim)?;
            idx.wq_b.matmul(k, &mut q_all, &q_in, None, m)?;
            let mut w_dev = s.alloc_zeros::<f32>(b_n * idx_heads)?;
            idx.proj.matmul(k, &mut w_dev, normed, None, m)?;
            let w_host = s.clone_dtoh(&w_dev)?;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();
            let mut q_head = s.alloc_zeros::<f32>(idx_dim)?;

            for bi in 0..b_n {
                let seq_len = positions[bi] + 1;
                if seq_len <= cfg.sparse_topk {
                    shared_dsa_sels[bi] = None;
                    continue;
                }
                let btable_dev = s.clone_htod(&block_tables[bi])?;
                let mut scores_dev = s.alloc_zeros::<f32>(seq_len)?;
                let mut total_scores = vec![0.0f32; seq_len];
                for ih in 0..idx_heads {
                    let q_off = (bi * idx_heads + ih) * idx_dim;
                    s.memcpy_dtod(&q_all.slice(q_off..q_off + idx_dim), &mut q_head)?;
                    k.dsa_index_score_fp8(
                        &mut scores_dev,
                        &q_head,
                        &dsa_idx_pools[idx.idx_slot],
                        &btable_dev,
                        seq_len as u32,
                        kv_pool.block_size as u32,
                        idx_dim as u32,
                        1.0,
                    )?;
                    let sh = s.clone_dtoh(&scores_dev)?;
                    let wh = w_host[bi * idx_heads + ih] * w_scale;
                    for (dst, &sv) in total_scores.iter_mut().zip(&sh) {
                        if sv > 0.0 {
                            *dst += wh * sv;
                        }
                    }
                }
                total_scores[0] = f32::INFINITY;
                for j in seq_len.saturating_sub(16)..seq_len {
                    total_scores[j] = f32::INFINITY;
                }
                let mut order: Vec<u32> = (0..seq_len as u32).collect();
                let topk = cfg.sparse_topk.min(seq_len);
                order.select_nth_unstable_by(topk - 1, |&a, &b| {
                    total_scores[b as usize].total_cmp(&total_scores[a as usize])
                });
                order.truncate(topk);
                order.sort_unstable();
                let n_sel = order.len() as u32;
                shared_dsa_sels[bi] = Some((s.clone_htod(&order)?, n_sel));
            }
        } else {
            for sel in shared_dsa_sels.iter_mut() {
                *sel = None;
            }
        }
    }

    let mut attn = s.alloc_zeros::<f32>(b_n * q_dim)?;
    let any_using_sparse = shared_dsa_sels.iter().any(|x| x.is_some());
    if !any_using_sparse {
        // Fast batched `paged_attn_decode` across all B sequences in ONE kernel launch!
        let max_blks = block_tables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let mut flat_bt = vec![0u32; b_n * max_blks];
        let mut seq_lens = Vec::with_capacity(b_n);
        for bi in 0..b_n {
            flat_bt[bi * max_blks..bi * max_blks + block_tables[bi].len()].copy_from_slice(&block_tables[bi]);
            seq_lens.push((positions[bi] + 1) as u32);
        }
        let bt_dev = s.clone_htod(&flat_bt)?;
        let sl_dev = s.clone_htod(&seq_lens)?;
        k.paged_attn_decode(
            &mut attn,
            &q,
            &kv_pool.k_pools[attn_slot],
            &kv_pool.v_pools[attn_slot],
            &bt_dev,
            &sl_dev,
            m,
            max_blks as u32,
            kv_pool.block_size as u32,
            nqh_sh as u32,
            nkvh_sh as u32,
            hd as u32,
            scale,
            window,
            0.0,
            kv_pool.dtype.code(),
        )?;
    } else {
        let mut q_one = s.alloc_zeros::<f32>(q_dim)?;
        let mut a_one = s.alloc_zeros::<f32>(q_dim)?;
        for bi in 0..b_n {
            s.memcpy_dtod(&q.slice(bi * q_dim..(bi + 1) * q_dim), &mut q_one)?;
            let btable_dev = s.clone_htod(&block_tables[bi])?;
            if let Some((sel_dev, n_sel)) = &shared_dsa_sels[bi] {
                k.paged_attn_dsa_sparse(
                    &mut a_one,
                    &q_one,
                    &kv_pool.k_pools[attn_slot],
                    &kv_pool.v_pools[attn_slot],
                    &btable_dev,
                    sel_dev,
                    *n_sel,
                    kv_pool.block_size as u32,
                    nqh_sh as u32,
                    nkvh_sh as u32,
                    hd as u32,
                    scale,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            } else {
                k.paged_attn_prefill(
                    &mut a_one,
                    &q_one,
                    &kv_pool.k_pools[attn_slot],
                    &kv_pool.v_pools[attn_slot],
                    &btable_dev,
                    positions[bi] as u32,
                    1,
                    kv_pool.block_size as u32,
                    nqh_sh as u32,
                    nkvh_sh as u32,
                    hd as u32,
                    scale,
                    window,
                    0.0,
                    kv_pool.dtype.code(),
                )?;
            }
            s.memcpy_dtod(&a_one, &mut attn.slice_mut(bi * q_dim..(bi + 1) * q_dim))?;
        }
    }

    wo.matmul(k, o_part, &attn, None, m)
}

#[allow(clippy::too_many_arguments)]
fn exec_ffn_shard(
    gi: usize,
    world: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    ffn: &NcFfn,
    normed_ffn: &CudaSlice<f32>,
    shortcut_in: &CudaSlice<f32>,
    d_part: &mut CudaSlice<f32>,
    lat_cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    barrier: &std::sync::Barrier,
    t_n: usize,
) -> Result<()> {
    let m = t_n as u32;
    let h = cfg.hidden;
    match ffn {
        NcFfn::None => {
            s.memcpy_htod(&vec![0.0f32; t_n * h], &mut d_part.slice_mut(0..t_n * h))?;
            Ok(())
        }
        NcFfn::Dense { gate, up, down, act_kind } => {
            let n_ff = up.n_out;
            let mut inter = s.alloc_zeros::<f32>(t_n * n_ff)?;
            if let Some(gw) = gate {
                let mut up_b = s.alloc_zeros::<f32>(t_n * n_ff)?;
                gw.matmul(k, &mut inter, normed_ffn, None, m)?;
                up.matmul(k, &mut up_b, normed_ffn, None, m)?;
                if *act_kind == 2 {
                    k.sqrelu_inplace(&mut inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                } else {
                    k.silu_inplace(&mut inter, (t_n * n_ff) as u32)?;
                }
                k.mul_assign(&mut inter, &up_b, (t_n * n_ff) as u32)?;
            } else {
                up.matmul(k, &mut inter, normed_ffn, None, m)?;
                if *act_kind == 2 {
                    k.sqrelu_inplace(&mut inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                } else {
                    k.silu_inplace(&mut inter, (t_n * n_ff) as u32)?;
                }
            }
            down.matmul(k, d_part, &inter, None, m)
        }
        NcFfn::Moe {
            router,
            router_bias,
            latent_down,
            routed_norm,
            latent_up_sh,
            latent_col_start,
            latent_col_count,
            experts,
            shared,
            act_kind,
            ..
        } => {
            let n_exp = cfg.n_experts.max(1);
            let top_k = cfg.n_experts_used.clamp(1, n_exp);

            // 1. Shared expert shard `normed_ffn -> d_part` (runs before routed MoE, accumulated later).
            if let Some((sg, su, sd)) = shared {
                let s_ff = su.n_out;
                let mut s_inter = s.alloc_zeros::<f32>(t_n * s_ff)?;
                if let Some(sgw) = sg {
                    let mut s_up = s.alloc_zeros::<f32>(t_n * s_ff)?;
                    sgw.matmul(k, &mut s_inter, normed_ffn, None, m)?;
                    su.matmul(k, &mut s_up, normed_ffn, None, m)?;
                    k.silu_inplace(&mut s_inter, (t_n * s_ff) as u32)?;
                    k.mul_assign(&mut s_inter, &s_up, (t_n * s_ff) as u32)?;
                } else {
                    su.matmul(k, &mut s_inter, normed_ffn, None, m)?;
                    k.sqrelu_inplace(&mut s_inter, cfg.sqrelu_clamp, (t_n * s_ff) as u32)?;
                }
                sd.matmul(k, d_part, &s_inter, None, m)?;
            } else {
                s.memcpy_htod(&vec![0.0f32; t_n * h], &mut d_part.slice_mut(0..t_n * h))?;
            }

            // 2. Shortcut router + latent down-projection.
            let mut r_logits = s.alloc_zeros::<f32>(t_n * n_exp)?;
            router.matmul(k, &mut r_logits, shortcut_in, None, m)?;
            let r_host = s.clone_dtoh(&r_logits)?;

            let exp_in_dim = latent_down.as_ref().map_or(h, |ld| ld.n_out);
            let mut z_lat = s.alloc_zeros::<f32>(t_n * exp_in_dim)?;
            if let Some(ld) = latent_down {
                ld.matmul(k, &mut z_lat, shortcut_in, None, m)?;
            } else {
                s.memcpy_dtod(&shortcut_in.slice(0..t_n * h), &mut z_lat)?;
            }

            // 3. Group token assignments by expert so multi-token batches & prefills execute each
            //    selected MXFP4 expert ONCE at `m = assigned_tokens.len()`!
            let mut exp_assignments: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
            let mut unique_exps = Vec::new();
            for ti in 0..t_n {
                let picks = route_nc_experts(
                    &r_host[ti * n_exp..(ti + 1) * n_exp],
                    router_bias.as_deref(),
                    top_k,
                    cfg.moe_sigmoid,
                    cfg.moe_norm_weights,
                    cfg.router_bias_on_logits,
                    cfg.expert_weights_scale,
                );
                for (e, w) in picks {
                    let list = exp_assignments.entry(e).or_default();
                    if list.is_empty() {
                        unique_exps.push(e);
                    }
                    list.push((ti, w));
                }
            }
            unique_exps.sort_unstable();

            // Zero this GPU's latent partial cell `[t_n * exp_in_dim]`.
            {
                let lat_own = unsafe { &mut *lat_cells[gi].get() };
                s.memcpy_htod(&vec![0.0f32; t_n * exp_in_dim], &mut lat_own.slice_mut(0..t_n * exp_in_dim))?;
            }

            let exp_ff = experts.expert_ff_dim();
            match experts {
                NcExperts::Sharded { exp_start, gate, up, down } => {
                    let exp_end = *exp_start + up.len();
                    let mut one_in = s.alloc_zeros::<f32>(exp_in_dim)?;
                    let mut one_inter = s.alloc_zeros::<f32>(exp_ff)?;
                    let mut one_up = s.alloc_zeros::<f32>(exp_ff)?;
                    let mut one_out = s.alloc_zeros::<f32>(exp_in_dim)?;
                    let mut dst_tok = s.alloc_zeros::<f32>(exp_in_dim)?;

                    for &e in &unique_exps {
                        if e < *exp_start || e >= exp_end {
                            continue;
                        }
                        let local_e = e - *exp_start;
                        let assigned = &exp_assignments[&e];
                        let cnt = assigned.len();
                        if cnt == 1 {
                            let (ti, weight) = assigned[0];
                            s.memcpy_dtod(&z_lat.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut one_in)?;
                            if let Some(gv) = gate {
                                gv[local_e].matmul(k, &mut one_inter, &one_in, None, 1)?;
                                up[local_e].matmul(k, &mut one_up, &one_in, None, 1)?;
                                if *act_kind == 2 {
                                    k.sqrelu_inplace(&mut one_inter, cfg.sqrelu_clamp, exp_ff as u32)?;
                                } else {
                                    k.silu_inplace(&mut one_inter, exp_ff as u32)?;
                                }
                                k.mul_assign(&mut one_inter, &one_up, exp_ff as u32)?;
                            } else {
                                up[local_e].matmul(k, &mut one_inter, &one_in, None, 1)?;
                                if *act_kind == 2 {
                                    k.sqrelu_inplace(&mut one_inter, cfg.sqrelu_clamp, exp_ff as u32)?;
                                } else {
                                    k.silu_inplace(&mut one_inter, exp_ff as u32)?;
                                }
                            }
                            down[local_e].matmul(k, &mut one_out, &one_inter, None, 1)?;
                            k.scale(&mut one_out, weight, exp_in_dim as u32)?;
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            s.memcpy_dtod(&lat_own.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut dst_tok)?;
                            k.add_assign(&mut dst_tok, &one_out, exp_in_dim as u32)?;
                            s.memcpy_dtod(&dst_tok, &mut lat_own.slice_mut(ti * exp_in_dim..(ti + 1) * exp_in_dim))?;
                        } else {
                            let mut grp_in = s.alloc_zeros::<f32>(cnt * exp_in_dim)?;
                            for (bi, &(ti, _)) in assigned.iter().enumerate() {
                                s.memcpy_dtod(
                                    &z_lat.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim),
                                    &mut grp_in.slice_mut(bi * exp_in_dim..(bi + 1) * exp_in_dim),
                                )?;
                            }
                            let mut grp_inter = s.alloc_zeros::<f32>(cnt * exp_ff)?;
                            if let Some(gv) = gate {
                                let mut grp_up = s.alloc_zeros::<f32>(cnt * exp_ff)?;
                                gv[local_e].matmul(k, &mut grp_inter, &grp_in, None, cnt as u32)?;
                                up[local_e].matmul(k, &mut grp_up, &grp_in, None, cnt as u32)?;
                                if *act_kind == 2 {
                                    k.sqrelu_inplace(&mut grp_inter, cfg.sqrelu_clamp, (cnt * exp_ff) as u32)?;
                                } else {
                                    k.silu_inplace(&mut grp_inter, (cnt * exp_ff) as u32)?;
                                }
                                k.mul_assign(&mut grp_inter, &grp_up, (cnt * exp_ff) as u32)?;
                            } else {
                                up[local_e].matmul(k, &mut grp_inter, &grp_in, None, cnt as u32)?;
                                if *act_kind == 2 {
                                    k.sqrelu_inplace(&mut grp_inter, cfg.sqrelu_clamp, (cnt * exp_ff) as u32)?;
                                } else {
                                    k.silu_inplace(&mut grp_inter, (cnt * exp_ff) as u32)?;
                                }
                            }
                            let mut grp_out = s.alloc_zeros::<f32>(cnt * exp_in_dim)?;
                            down[local_e].matmul(k, &mut grp_out, &grp_inter, None, cnt as u32)?;
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            for (bi, &(ti, weight)) in assigned.iter().enumerate() {
                                s.memcpy_dtod(&grp_out.slice(bi * exp_in_dim..(bi + 1) * exp_in_dim), &mut one_out)?;
                                k.scale(&mut one_out, weight, exp_in_dim as u32)?;
                                s.memcpy_dtod(&lat_own.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut dst_tok)?;
                                k.add_assign(&mut dst_tok, &one_out, exp_in_dim as u32)?;
                                s.memcpy_dtod(
                                    &dst_tok,
                                    &mut lat_own.slice_mut(ti * exp_in_dim..(ti + 1) * exp_in_dim),
                                )?;
                            }
                        }
                    }
                }
                NcExperts::Tiered(bank) => {
                    bank.prefetch(&unique_exps)?;
                    let mut one_in = s.alloc_zeros::<f32>(exp_in_dim)?;
                    let mut one_inter = s.alloc_zeros::<f32>(exp_ff)?;
                    let mut one_up = s.alloc_zeros::<f32>(exp_ff)?;
                    let mut one_out = s.alloc_zeros::<f32>(exp_in_dim)?;
                    let mut dst_tok = s.alloc_zeros::<f32>(exp_in_dim)?;
                    for &e in &unique_exps {
                        for &(ti, weight) in &exp_assignments[&e] {
                            s.memcpy_dtod(&z_lat.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut one_in)?;
                            bank.forward_expert(
                                e,
                                &unique_exps,
                                k,
                                &one_in,
                                &mut one_inter,
                                &mut one_up,
                                &mut one_out,
                                1,
                                *act_kind,
                                cfg.sqrelu_clamp,
                            )?;
                            k.scale(&mut one_out, weight, exp_in_dim as u32)?;
                            let lat_own = unsafe { &mut *lat_cells[gi].get() };
                            s.memcpy_dtod(&lat_own.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut dst_tok)?;
                            k.add_assign(&mut dst_tok, &one_out, exp_in_dim as u32)?;
                            s.memcpy_dtod(&dst_tok, &mut lat_own.slice_mut(ti * exp_in_dim..(ti + 1) * exp_in_dim))?;
                        }
                    }
                }
            }

            // 4. All-reduce the tiny latent routed sum `[t_n * exp_in_dim]` across GPUs!
            all_reduce_coop(gi, world, k, s, lat_cells, acc, recv, (t_n * exp_in_dim) as u32, barrier)?;

            // 5. `routed_norm` + row-parallel `latent_up_sh`, then add into `d_part` (`shared_part`)!
            let lat_reduced = unsafe { &mut *lat_cells[gi].get() };
            if let Some(rn) = routed_norm {
                k.rms_norm_inplace(lat_reduced, rn, cfg.eps, m, exp_in_dim as u32)?;
            }
            if let Some(lu_sh) = latent_up_sh {
                let sh_len = *latent_col_count;
                let mut lat_slice = s.alloc_zeros::<f32>(t_n * sh_len)?;
                if world == 1 {
                    s.memcpy_dtod(&lat_reduced.slice(0..t_n * sh_len), &mut lat_slice)?;
                } else {
                    for ti in 0..t_n {
                        let src0 = ti * exp_in_dim + *latent_col_start;
                        s.memcpy_dtod(
                            &lat_reduced.slice(src0..src0 + sh_len),
                            &mut lat_slice.slice_mut(ti * sh_len..(ti + 1) * sh_len),
                        )?;
                    }
                }
                let mut routed_part = s.alloc_zeros::<f32>(t_n * h)?;
                lu_sh.matmul(k, &mut routed_part, &lat_slice, None, m)?;
                k.add_assign(d_part, &routed_part, (t_n * h) as u32)?;
            } else if gi == 0 {
                // Non-latent MoE (`exp_in_dim == h`): add reduced expert output once on rank 0 before `d_part` all-reduce!
                k.add_assign(
                    d_part,
                    &lat_reduced.slice(0..t_n * h).try_into_slice_copy(s, t_n * h)?,
                    (t_n * h) as u32,
                )?;
            }
            Ok(())
        }
    }
}

trait SliceCopyExt {
    fn try_into_slice_copy(&self, s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<f32>>;
}

impl SliceCopyExt for cudarc::driver::CudaView<'_, f32> {
    fn try_into_slice_copy(&self, s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<f32>> {
        let mut out = s.alloc_zeros::<f32>(n)?;
        s.memcpy_dtod(self, &mut out)?;
        Ok(out)
    }
}

impl NemoChonkBackend {
    fn forward_item(&mut self, it: &ForwardItem, all_token_logits: bool) -> Result<Vec<Vec<f32>>> {
        let t_n = it.tokens.len();
        if t_n == 0 {
            return Ok(vec![]);
        }
        for &tok in &it.tokens {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        self.ensure_seq_state(it.seq)?;
        let btable = self.ensure_block_table(it.seq, it.start_pos + t_n, &it.block_table)?;

        let h = self.cfg.hidden;
        let hu = h as u32;
        let m = t_n as u32;
        let world = self.world;
        let hc_cnt = self.cfg.hc_count;
        let max_red = t_n * h.max(self.cfg.moe_latent_size);

        let mut o_cells = Vec::with_capacity(world);
        let mut d_cells = Vec::with_capacity(world);
        let mut lat_cells = Vec::with_capacity(world);
        let lat_dim = self.cfg.moe_latent_size.max(h);
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * lat_dim)?));
        }

        let mut seq_st_vec = self.seq_states.remove(&it.seq).unwrap();
        let barrier = std::sync::Barrier::new(world);

        let step_res: Result<Vec<CudaSlice<f32>>> = std::thread::scope(|sc| {
            let o_cells_ref = &o_cells;
            let d_cells_ref = &d_cells;
            let lat_cells_ref = &lat_cells;
            let barrier_ref = &barrier;
            let cfg_ref = &self.cfg;
            let hc_head_ref = &self.hc_head_read;
            let btable_ref = &btable;

            let handles: Vec<_> = self
                .tp
                .kernels
                .iter()
                .zip(self.tp.streams.iter())
                .zip(self.token_embd.iter())
                .zip(self.layers.iter())
                .zip(self.ones_head_v.iter())
                .zip(self.kv_pools.iter_mut())
                .zip(self.dsa_idx_pools.iter_mut())
                .zip(seq_st_vec.iter_mut())
                .enumerate()
                .map(|(gi, (((((((k_g, s_g), emb_g), layers_g), ones_hv), kv_g), idx_g), st_g))| {
                    sc.spawn(move || -> Result<CudaSlice<f32>> {
                        let ids_dev = s_g.clone_htod(&it.tokens)?;
                        let mut x0 = s_g.alloc_zeros::<f32>(t_n * h)?;
                        emb_g.gather(k_g, &mut x0, &ids_dev, m)?;
                        for (off, emb_ov) in &it.embed_overrides {
                            if *off < t_n && emb_ov.len() == h {
                                s_g.memcpy_htod(emb_ov.as_slice(), &mut x0.slice_mut(off * h..(off + 1) * h))?;
                            }
                        }

                        let mut streams: Vec<CudaSlice<f32>> = Vec::with_capacity(hc_cnt);
                        let mut next_streams: Vec<CudaSlice<f32>> = Vec::with_capacity(hc_cnt);
                        for _ in 0..hc_cnt {
                            let mut sc_buf = s_g.alloc_zeros::<f32>(t_n * h)?;
                            s_g.memcpy_dtod(&x0, &mut sc_buf)?;
                            streams.push(sc_buf);
                            next_streams.push(s_g.alloc_zeros::<f32>(t_n * h)?);
                        }

                        let mut tmp = s_g.alloc_zeros::<f32>(t_n * h)?;
                        let mut read_buf = s_g.alloc_zeros::<f32>(t_n * h)?;
                        let mut normed = s_g.alloc_zeros::<f32>(t_n * h)?;
                        let mut shortcut_buf = s_g.alloc_zeros::<f32>(t_n * h)?;
                        let mut acc = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut recv = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut shared_dsa_sel: Option<CudaSlice<u32>> = None;
                        let mut shared_dsa_len: u32 = 0;

                        for (il, lw) in layers_g.iter().enumerate() {
                            // Capture MoE shortcut BEFORE attention writes into `streams` (`shortcut_moe_pos1 = true`)!
                            let has_shortcut =
                                if let NcFfn::Moe { hc_moe_read: Some(mr), pre_exp_norm: Some(pn), .. } = &lw.ffn {
                                    wide_read_gpu(k_g, s_g, &streams, mr, &mut read_buf, &mut tmp, t_n * h)?;
                                    k_g.rms_norm(&mut shortcut_buf, &read_buf, pn, cfg_ref.eps, m, hu)?;
                                    true
                                } else {
                                    false
                                };

                            wide_read_gpu(k_g, s_g, &streams, &lw.hc_attn.read, &mut read_buf, &mut tmp, t_n * h)?;
                            k_g.rms_norm(&mut normed, &read_buf, &lw.mixer_norm, cfg_ref.eps, m, hu)?;

                            let o_part = unsafe { &mut *o_cells_ref[gi].get() };
                            let swa = cfg_ref.is_swa.get(il).copied().unwrap_or(false);
                            match &lw.mixer {
                                NcMixer::Gdp {
                                    linear_slot,
                                    nh_sh,
                                    num_hh,
                                    head_k,
                                    head_v,
                                    wqkv_gate,
                                    w_ab,
                                    conv_w,
                                    conv_b,
                                    a_neg_exp,
                                    dt_bias,
                                    ssm_norm,
                                    wo,
                                } => {
                                    let mut slice_st = [st_g as &mut GpuSeqLinearState];
                                    exec_gdp_tokens(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        ones_hv,
                                        &mut slice_st,
                                        *linear_slot,
                                        *nh_sh,
                                        *num_hh,
                                        *head_k,
                                        *head_v,
                                        wqkv_gate,
                                        w_ab,
                                        conv_w.as_ref(),
                                        conv_b.as_ref(),
                                        a_neg_exp,
                                        dt_bias,
                                        ssm_norm.as_ref(),
                                        wo,
                                        &normed,
                                        o_part,
                                        t_n,
                                    )?;
                                }
                                NcMixer::LinearFallback {
                                    linear_slot,
                                    nh_sh,
                                    in_proj,
                                    conv_w,
                                    conv_b,
                                    a_neg_exp,
                                    dt_bias,
                                    norm_w,
                                    out_proj,
                                } => {
                                    exec_linear_fallback(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        st_g,
                                        *linear_slot,
                                        *nh_sh,
                                        in_proj,
                                        conv_w.as_ref(),
                                        conv_b.as_ref(),
                                        a_neg_exp,
                                        dt_bias,
                                        norm_w.as_ref(),
                                        out_proj,
                                        &normed,
                                        o_part,
                                        t_n,
                                    )?;
                                }
                                NcMixer::Attention {
                                    attn_slot,
                                    nqh_sh,
                                    nkvh_sh,
                                    wq,
                                    wk,
                                    wv,
                                    wo,
                                    q_norm,
                                    k_norm,
                                    indexer,
                                } => {
                                    exec_dsa_attention_single(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        kv_g,
                                        idx_g,
                                        &mut shared_dsa_sel,
                                        &mut shared_dsa_len,
                                        *attn_slot,
                                        *nqh_sh,
                                        *nkvh_sh,
                                        wq,
                                        wk,
                                        wv,
                                        wo,
                                        q_norm.as_ref(),
                                        k_norm.as_ref(),
                                        indexer.as_ref(),
                                        swa,
                                        &normed,
                                        o_part,
                                        it.start_pos,
                                        t_n,
                                        btable_ref,
                                    )?;
                                }
                            }

                            all_reduce_coop(
                                gi,
                                world,
                                k_g,
                                s_g,
                                o_cells_ref,
                                &mut acc,
                                &mut recv,
                                (t_n * h) as u32,
                                barrier_ref,
                            )?;
                            let o_reduced = unsafe { &*o_cells_ref[gi].get() };
                            wide_write_gpu(
                                k_g,
                                s_g,
                                &mut streams,
                                &mut next_streams,
                                o_reduced,
                                &lw.hc_attn,
                                &mut tmp,
                                t_n * h,
                            )?;

                            if !matches!(lw.ffn, NcFfn::None) {
                                wide_read_gpu(k_g, s_g, &streams, &lw.hc_ffn.read, &mut read_buf, &mut tmp, t_n * h)?;
                                if let Some(fnw) = &lw.ffn_norm {
                                    k_g.rms_norm(&mut normed, &read_buf, fnw, cfg_ref.eps, m, hu)?;
                                } else {
                                    s_g.memcpy_dtod(&read_buf, &mut normed)?;
                                }
                                let sc_ref = if has_shortcut { &shortcut_buf } else { &normed };
                                let d_part = unsafe { &mut *d_cells_ref[gi].get() };
                                exec_ffn_shard(
                                    gi,
                                    world,
                                    k_g,
                                    s_g,
                                    cfg_ref,
                                    &lw.ffn,
                                    &normed,
                                    sc_ref,
                                    d_part,
                                    lat_cells_ref,
                                    &mut acc,
                                    &mut recv,
                                    barrier_ref,
                                    t_n,
                                )?;
                                all_reduce_coop(
                                    gi,
                                    world,
                                    k_g,
                                    s_g,
                                    d_cells_ref,
                                    &mut acc,
                                    &mut recv,
                                    (t_n * h) as u32,
                                    barrier_ref,
                                )?;
                                let d_reduced = unsafe { &*d_cells_ref[gi].get() };
                                wide_write_gpu(
                                    k_g,
                                    s_g,
                                    &mut streams,
                                    &mut next_streams,
                                    d_reduced,
                                    &lw.hc_ffn,
                                    &mut tmp,
                                    t_n * h,
                                )?;
                            }
                        }

                        st_g.pos = it.start_pos + t_n;
                        wide_read_gpu(k_g, s_g, &streams, hc_head_ref, &mut read_buf, &mut tmp, t_n * h)?;
                        Ok(read_buf)
                    })
                })
                .collect();

            let mut outs = Vec::with_capacity(world);
            for hdl in handles {
                outs.push(hdl.join().map_err(|_| anyhow!("NemoChonk worker panicked"))??);
            }
            Ok(outs)
        });

        self.seq_states.insert(it.seq, seq_st_vec);
        let final_xs = step_res?;

        if !it.need_logits && !all_token_logits {
            for s in &self.tp.streams {
                s.synchronize()?;
            }
            return Ok(vec![]);
        }

        // Save post-readout hidden state on GPU 0 for MTP speculative drafting if attached.
        if self.mtp.is_some() {
            let mut last_h = self.tp.streams[0].alloc_zeros::<f32>(h)?;
            self.tp.streams[0].memcpy_dtod(&final_xs[0].slice((t_n - 1) * h..t_n * h), &mut last_h)?;
            self.last_hidden.insert(it.seq, self.tp.streams[0].clone_dtoh(&last_h)?);
        }

        if all_token_logits {
            let mut full: Vec<Vec<f32>> = (0..t_n).map(|_| vec![0.0f32; self.cfg.vocab]).collect();
            for gi in 0..world {
                let s = &self.tp.streams[gi];
                let k = &self.tp.kernels[gi];
                let mut normed = s.alloc_zeros::<f32>(t_n * h)?;
                k.rms_norm(&mut normed, &final_xs[gi], &self.output_norm[gi], self.cfg.eps, m, hu)?;
                let mut logits = s.alloc_zeros::<f32>(t_n * self.vocab_sh)?;
                self.output[gi].matmul(k, &mut logits, &normed, None, m)?;
                if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
                    k.scale(&mut logits, self.cfg.logit_scale, (t_n * self.vocab_sh) as u32)?;
                }
                if self.cfg.final_softcap > 0.0 {
                    k.softcap(&mut logits, self.cfg.final_softcap, (t_n * self.vocab_sh) as u32)?;
                }
                s.synchronize()?;
                let part = s.clone_dtoh(&logits)?;
                for ti in 0..t_n {
                    full[ti][gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                        .copy_from_slice(&part[ti * self.vocab_sh..(ti + 1) * self.vocab_sh]);
                }
            }
            return Ok(full);
        }

        let mut full = vec![0.0f32; self.cfg.vocab];
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut last_x = s.alloc_zeros::<f32>(h)?;
            s.memcpy_dtod(&final_xs[gi].slice((t_n - 1) * h..t_n * h), &mut last_x)?;
            let mut last_n = s.alloc_zeros::<f32>(h)?;
            k.rms_norm(&mut last_n, &last_x, &self.output_norm[gi], self.cfg.eps, 1, hu)?;
            let mut logits = s.alloc_zeros::<f32>(self.vocab_sh)?;
            self.output[gi].matmul(k, &mut logits, &last_n, None, 1)?;
            if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, self.cfg.logit_scale, self.vocab_sh as u32)?;
            }
            if self.cfg.final_softcap > 0.0 {
                k.softcap(&mut logits, self.cfg.final_softcap, self.vocab_sh as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            full[gi * self.vocab_sh..(gi + 1) * self.vocab_sh].copy_from_slice(&part);
        }
        Ok(vec![full])
    }

    /// Multi-sequence continuous-batching decode (`m = B` single-token decodes across all `W` GPUs):
    /// reads all dense, attention, router, shared-expert, and grouped active routed-expert weights ONCE!
    fn forward_batched(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let b_n = items.len();
        let h = self.cfg.hidden;
        let hu = h as u32;
        let m = b_n as u32;
        let world = self.world;
        let hc_cnt = self.cfg.hc_count;
        let max_red = b_n * h.max(self.cfg.moe_latent_size);

        let mut tokens = Vec::with_capacity(b_n);
        let mut positions = Vec::with_capacity(b_n);
        let mut btables = Vec::with_capacity(b_n);
        for it in items {
            let tok = it.tokens[0];
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
            self.ensure_seq_state(it.seq)?;
            let bt = self.ensure_block_table(it.seq, it.start_pos + 1, &it.block_table)?;
            tokens.push(tok);
            positions.push(it.start_pos);
            btables.push(bt);
        }

        // Transpose `seq_states` from `[seq][gpu]` to `[gpu][seq]` so each GPU worker owns its slice!
        let mut per_gpu_states: Vec<Vec<GpuSeqLinearState>> = (0..world).map(|_| Vec::with_capacity(b_n)).collect();
        for it in items {
            let v = self.seq_states.remove(&it.seq).unwrap();
            for (gi, st) in v.into_iter().enumerate() {
                per_gpu_states[gi].push(st);
            }
        }

        let mut o_cells = Vec::with_capacity(world);
        let mut d_cells = Vec::with_capacity(world);
        let mut lat_cells = Vec::with_capacity(world);
        let lat_dim = self.cfg.moe_latent_size.max(h);
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * lat_dim)?));
        }

        let barrier = std::sync::Barrier::new(world);
        let step_res: Result<Vec<CudaSlice<f32>>> = std::thread::scope(|sc| {
            let o_cells_ref = &o_cells;
            let d_cells_ref = &d_cells;
            let lat_cells_ref = &lat_cells;
            let barrier_ref = &barrier;
            let cfg_ref = &self.cfg;
            let hc_head_ref = &self.hc_head_read;
            let toks_ref = &tokens;
            let pos_ref = &positions;
            let bt_ref = &btables;

            let handles: Vec<_> = self
                .tp
                .kernels
                .iter()
                .zip(self.tp.streams.iter())
                .zip(self.token_embd.iter())
                .zip(self.layers.iter())
                .zip(self.ones_head_v.iter())
                .zip(self.kv_pools.iter_mut())
                .zip(self.dsa_idx_pools.iter_mut())
                .zip(per_gpu_states.iter_mut())
                .enumerate()
                .map(|(gi, (((((((k_g, s_g), emb_g), layers_g), ones_hv), kv_g), idx_g), sts_g))| {
                    sc.spawn(move || -> Result<CudaSlice<f32>> {
                        let ids_dev = s_g.clone_htod(toks_ref)?;
                        let mut x0 = s_g.alloc_zeros::<f32>(b_n * h)?;
                        emb_g.gather(k_g, &mut x0, &ids_dev, m)?;

                        let mut streams: Vec<CudaSlice<f32>> = Vec::with_capacity(hc_cnt);
                        let mut next_streams: Vec<CudaSlice<f32>> = Vec::with_capacity(hc_cnt);
                        for _ in 0..hc_cnt {
                            let mut sc_buf = s_g.alloc_zeros::<f32>(b_n * h)?;
                            s_g.memcpy_dtod(&x0, &mut sc_buf)?;
                            streams.push(sc_buf);
                            next_streams.push(s_g.alloc_zeros::<f32>(b_n * h)?);
                        }

                        let mut tmp = s_g.alloc_zeros::<f32>(b_n * h)?;
                        let mut read_buf = s_g.alloc_zeros::<f32>(b_n * h)?;
                        let mut normed = s_g.alloc_zeros::<f32>(b_n * h)?;
                        let mut shortcut_buf = s_g.alloc_zeros::<f32>(b_n * h)?;
                        let mut acc = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut recv = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut shared_dsa_sels: Vec<Option<(CudaSlice<u32>, u32)>> = (0..b_n).map(|_| None).collect();

                        for (il, lw) in layers_g.iter().enumerate() {
                            let has_shortcut =
                                if let NcFfn::Moe { hc_moe_read: Some(mr), pre_exp_norm: Some(pn), .. } = &lw.ffn {
                                    wide_read_gpu(k_g, s_g, &streams, mr, &mut read_buf, &mut tmp, b_n * h)?;
                                    k_g.rms_norm(&mut shortcut_buf, &read_buf, pn, cfg_ref.eps, m, hu)?;
                                    true
                                } else {
                                    false
                                };

                            wide_read_gpu(k_g, s_g, &streams, &lw.hc_attn.read, &mut read_buf, &mut tmp, b_n * h)?;
                            k_g.rms_norm(&mut normed, &read_buf, &lw.mixer_norm, cfg_ref.eps, m, hu)?;

                            let o_part = unsafe { &mut *o_cells_ref[gi].get() };
                            let swa = cfg_ref.is_swa.get(il).copied().unwrap_or(false);
                            match &lw.mixer {
                                NcMixer::Gdp {
                                    linear_slot,
                                    nh_sh,
                                    num_hh,
                                    head_k,
                                    head_v,
                                    wqkv_gate,
                                    w_ab,
                                    conv_w,
                                    conv_b,
                                    a_neg_exp,
                                    dt_bias,
                                    ssm_norm,
                                    wo,
                                } => {
                                    let mut refs: Vec<&mut GpuSeqLinearState> = sts_g.iter_mut().collect();
                                    exec_gdp_tokens(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        ones_hv,
                                        &mut refs,
                                        *linear_slot,
                                        *nh_sh,
                                        *num_hh,
                                        *head_k,
                                        *head_v,
                                        wqkv_gate,
                                        w_ab,
                                        conv_w.as_ref(),
                                        conv_b.as_ref(),
                                        a_neg_exp,
                                        dt_bias,
                                        ssm_norm.as_ref(),
                                        wo,
                                        &normed,
                                        o_part,
                                        b_n,
                                    )?;
                                }
                                NcMixer::LinearFallback {
                                    linear_slot,
                                    nh_sh,
                                    in_proj,
                                    conv_w,
                                    conv_b,
                                    a_neg_exp,
                                    dt_bias,
                                    norm_w,
                                    out_proj,
                                } => {
                                    let mut one_in = s_g.alloc_zeros::<f32>(h)?;
                                    let mut one_out = s_g.alloc_zeros::<f32>(h)?;
                                    for bi in 0..b_n {
                                        s_g.memcpy_dtod(&normed.slice(bi * h..(bi + 1) * h), &mut one_in)?;
                                        exec_linear_fallback(
                                            k_g,
                                            s_g,
                                            cfg_ref,
                                            &mut sts_g[bi],
                                            *linear_slot,
                                            *nh_sh,
                                            in_proj,
                                            conv_w.as_ref(),
                                            conv_b.as_ref(),
                                            a_neg_exp,
                                            dt_bias,
                                            norm_w.as_ref(),
                                            out_proj,
                                            &one_in,
                                            &mut one_out,
                                            1,
                                        )?;
                                        s_g.memcpy_dtod(&one_out, &mut o_part.slice_mut(bi * h..(bi + 1) * h))?;
                                    }
                                }
                                NcMixer::Attention {
                                    attn_slot,
                                    nqh_sh,
                                    nkvh_sh,
                                    wq,
                                    wk,
                                    wv,
                                    wo,
                                    q_norm,
                                    k_norm,
                                    indexer,
                                } => {
                                    exec_dsa_attention_batched(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        kv_g,
                                        idx_g,
                                        &mut shared_dsa_sels,
                                        *attn_slot,
                                        *nqh_sh,
                                        *nkvh_sh,
                                        wq,
                                        wk,
                                        wv,
                                        wo,
                                        q_norm.as_ref(),
                                        k_norm.as_ref(),
                                        indexer.as_ref(),
                                        swa,
                                        &normed,
                                        o_part,
                                        pos_ref,
                                        bt_ref,
                                    )?;
                                }
                            }

                            all_reduce_coop(
                                gi,
                                world,
                                k_g,
                                s_g,
                                o_cells_ref,
                                &mut acc,
                                &mut recv,
                                (b_n * h) as u32,
                                barrier_ref,
                            )?;
                            let o_reduced = unsafe { &*o_cells_ref[gi].get() };
                            wide_write_gpu(
                                k_g,
                                s_g,
                                &mut streams,
                                &mut next_streams,
                                o_reduced,
                                &lw.hc_attn,
                                &mut tmp,
                                b_n * h,
                            )?;

                            if !matches!(lw.ffn, NcFfn::None) {
                                wide_read_gpu(k_g, s_g, &streams, &lw.hc_ffn.read, &mut read_buf, &mut tmp, b_n * h)?;
                                if let Some(fnw) = &lw.ffn_norm {
                                    k_g.rms_norm(&mut normed, &read_buf, fnw, cfg_ref.eps, m, hu)?;
                                } else {
                                    s_g.memcpy_dtod(&read_buf, &mut normed)?;
                                }
                                let sc_ref = if has_shortcut { &shortcut_buf } else { &normed };
                                let d_part = unsafe { &mut *d_cells_ref[gi].get() };
                                exec_ffn_shard(
                                    gi,
                                    world,
                                    k_g,
                                    s_g,
                                    cfg_ref,
                                    &lw.ffn,
                                    &normed,
                                    sc_ref,
                                    d_part,
                                    lat_cells_ref,
                                    &mut acc,
                                    &mut recv,
                                    barrier_ref,
                                    b_n,
                                )?;
                                all_reduce_coop(
                                    gi,
                                    world,
                                    k_g,
                                    s_g,
                                    d_cells_ref,
                                    &mut acc,
                                    &mut recv,
                                    (b_n * h) as u32,
                                    barrier_ref,
                                )?;
                                let d_reduced = unsafe { &*d_cells_ref[gi].get() };
                                wide_write_gpu(
                                    k_g,
                                    s_g,
                                    &mut streams,
                                    &mut next_streams,
                                    d_reduced,
                                    &lw.hc_ffn,
                                    &mut tmp,
                                    b_n * h,
                                )?;
                            }
                        }

                        for (bi, st) in sts_g.iter_mut().enumerate() {
                            st.pos = pos_ref[bi] + 1;
                        }
                        wide_read_gpu(k_g, s_g, &streams, hc_head_ref, &mut read_buf, &mut tmp, b_n * h)?;
                        Ok(read_buf)
                    })
                })
                .collect();

            let mut outs = Vec::with_capacity(world);
            for hdl in handles {
                outs.push(hdl.join().map_err(|_| anyhow!("NemoChonk batched worker panicked"))??);
            }
            Ok(outs)
        });

        // Restore `seq_states` `[seq][gpu]`.
        let mut gpu_iters: Vec<_> = per_gpu_states.into_iter().map(|v| v.into_iter()).collect();
        for it in items {
            let mut v = Vec::with_capacity(world);
            for g_it in &mut gpu_iters {
                v.push(g_it.next().unwrap());
            }
            self.seq_states.insert(it.seq, v);
        }

        let final_xs = step_res?;
        if self.mtp.is_some() {
            let host_x0 = self.tp.streams[0].clone_dtoh(&final_xs[0])?;
            for (bi, it) in items.iter().enumerate() {
                self.last_hidden.insert(it.seq, host_x0[bi * h..(bi + 1) * h].to_vec());
            }
        }

        let mut full: Vec<Vec<f32>> = (0..b_n).map(|_| vec![0.0f32; self.cfg.vocab]).collect();
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            let k = &self.tp.kernels[gi];
            let mut normed = s.alloc_zeros::<f32>(b_n * h)?;
            k.rms_norm(&mut normed, &final_xs[gi], &self.output_norm[gi], self.cfg.eps, m, hu)?;
            let mut logits = s.alloc_zeros::<f32>(b_n * self.vocab_sh)?;
            self.output[gi].matmul(k, &mut logits, &normed, None, m)?;
            if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
                k.scale(&mut logits, self.cfg.logit_scale, (b_n * self.vocab_sh) as u32)?;
            }
            if self.cfg.final_softcap > 0.0 {
                k.softcap(&mut logits, self.cfg.final_softcap, (b_n * self.vocab_sh) as u32)?;
            }
            s.synchronize()?;
            let part = s.clone_dtoh(&logits)?;
            for (bi, fv) in full.iter_mut().enumerate() {
                fv[gi * self.vocab_sh..(gi + 1) * self.vocab_sh]
                    .copy_from_slice(&part[bi * self.vocab_sh..(bi + 1) * self.vocab_sh]);
            }
        }
        Ok(full)
    }
}

impl Backend for NemoChonkBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.kv_pools[0].num_blocks,
            block_size: self.kv_pools[0].block_size,
            vocab: self.cfg.vocab,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if all_single_decode {
            return self.forward_batched(items);
        }
        let mut out = Vec::new();
        for it in items {
            let mut rows = self.forward_item(it, false)?;
            out.append(&mut rows);
        }
        Ok(out)
    }

    fn encode_image(&mut self, width: usize, height: usize, rgb: &[u8]) -> Result<Option<(usize, Vec<f32>)>> {
        let Some(vt) = &self.vision else {
            return Ok(None);
        };
        Ok(Some(vt.forward(width, height, rgb)?))
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("NemoChonk is a chat/completion model; use /v1/chat/completions")
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let depth = self.cfg.mtp_depth.min(max_draft);
        if depth == 0 || tokens.is_empty() || self.mtp.is_none() {
            return Ok(vec![]);
        }
        let Some(prev_h) = self.last_hidden.get(&seq).cloned() else {
            return Ok(vec![]);
        };
        let h = self.cfg.hidden;
        let hu = h as u32;
        let world = self.world;
        let nqh_sh = self.cfg.n_q_heads / world;
        let hd = self.cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let max_red = h.max(self.cfg.moe_latent_size);

        let mut cur_tok = *tokens.last().unwrap();
        let mut cur_h_host = prev_h;
        let mut drafted = Vec::with_capacity(depth);
        let mtp = self.mtp.as_mut().unwrap();

        let mut o_cells = Vec::with_capacity(world);
        let mut d_cells = Vec::with_capacity(world);
        let mut lat_cells = Vec::with_capacity(world);
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(h)?));
            lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(max_red)?));
        }

        for step_idx in 0..depth {
            let barrier = std::sync::Barrier::new(world);
            let next_h_per_gpu: Vec<CudaSlice<f32>> = std::thread::scope(|sc| -> Result<Vec<CudaSlice<f32>>> {
                let o_ref = &o_cells;
                let d_ref = &d_cells;
                let lat_ref = &lat_cells;
                let bar_ref = &barrier;
                let cfg_ref = &self.cfg;
                let h_host_ref = &cur_h_host;

                let handles: Vec<_> = self
                    .tp
                    .kernels
                    .iter()
                    .zip(self.tp.streams.iter())
                    .zip(self.token_embd.iter())
                    .zip(mtp.enorm.iter())
                    .zip(mtp.hnorm.iter())
                    .zip(mtp.eh_proj.iter())
                    .zip(mtp.attn_norm.iter())
                    .zip(
                        mtp.attn_wq
                            .iter()
                            .zip(mtp.attn_wk.iter())
                            .zip(mtp.attn_wv.iter())
                            .zip(mtp.attn_wo.iter())
                            .zip(mtp.ffn_norm.iter())
                            .zip(mtp.ffn.iter())
                            .zip(mtp.kv_pools.iter_mut()),
                    )
                    .enumerate()
                    .map(
                        |(
                            gi,
                            (
                                ((((((k_g, s_g), emb_g), en_g), hn_g), ehp_g), an_g),
                                ((((((wq_g, wk_g), wv_g), wo_g), fn_g), ffn_g), kv_g),
                            ),
                        )| {
                            sc.spawn(move || -> Result<CudaSlice<f32>> {
                                let ids_dev = s_g.clone_htod(&[cur_tok])?;
                                let mut e_buf = s_g.alloc_zeros::<f32>(h)?;
                                emb_g.gather(k_g, &mut e_buf, &ids_dev, 1)?;
                                if let Some(en) = en_g {
                                    k_g.rms_norm_inplace(&mut e_buf, en, cfg_ref.eps, 1, hu)?;
                                }
                                let mut h_buf = s_g.clone_htod(h_host_ref)?;
                                if let Some(hn) = hn_g {
                                    k_g.rms_norm_inplace(&mut h_buf, hn, cfg_ref.eps, 1, hu)?;
                                }
                                let mut fused = s_g.alloc_zeros::<f32>(2 * h)?;
                                s_g.memcpy_dtod(&e_buf, &mut fused.slice_mut(0..h))?;
                                s_g.memcpy_dtod(&h_buf, &mut fused.slice_mut(h..2 * h))?;

                                let mut x = s_g.alloc_zeros::<f32>(h)?;
                                ehp_g.matmul(k_g, &mut x, &fused, None, 1)?;

                                let mut normed = s_g.alloc_zeros::<f32>(h)?;
                                k_g.rms_norm(&mut normed, &x, an_g, cfg_ref.eps, 1, hu)?;

                                let mut q = s_g.alloc_zeros::<f32>(nqh_sh * hd)?;
                                let mut kb = s_g.alloc_zeros::<f32>(hd)?;
                                let mut vb = s_g.alloc_zeros::<f32>(hd)?;
                                wq_g.matmul(k_g, &mut q, &normed, None, 1)?;
                                wk_g.matmul(k_g, &mut kb, &normed, None, 1)?;
                                wv_g.matmul(k_g, &mut vb, &normed, None, 1)?;

                                let btable = vec![0u32];
                                let slots = kv_g.build_slots(&btable, step_idx, 1)?;
                                let slots_dev = s_g.clone_htod(&slots)?;
                                let bt_dev = s_g.clone_htod(&btable)?;
                                kv_g.write_layer(k_g, 0, &kb, &vb, &slots_dev, 1)?;

                                let mut attn = s_g.alloc_zeros::<f32>(nqh_sh * hd)?;
                                k_g.paged_attn_prefill(
                                    &mut attn,
                                    &q,
                                    &kv_g.k_pools[0],
                                    &kv_g.v_pools[0],
                                    &bt_dev,
                                    step_idx as u32,
                                    1,
                                    kv_g.block_size as u32,
                                    nqh_sh as u32,
                                    1,
                                    hd as u32,
                                    scale,
                                    0,
                                    0.0,
                                    kv_g.dtype.code(),
                                )?;
                                let o_part = unsafe { &mut *o_ref[gi].get() };
                                wo_g.matmul(k_g, o_part, &attn, None, 1)?;

                                let mut acc = s_g.alloc_zeros::<f32>(max_red)?;
                                let mut recv = s_g.alloc_zeros::<f32>(max_red)?;
                                all_reduce_coop(gi, world, k_g, s_g, o_ref, &mut acc, &mut recv, hu, bar_ref)?;
                                {
                                    let o_red = unsafe { &*o_ref[gi].get() };
                                    k_g.add_assign(&mut x, o_red, hu)?;
                                }

                                k_g.rms_norm(&mut normed, &x, fn_g, cfg_ref.eps, 1, hu)?;
                                let d_part = unsafe { &mut *d_ref[gi].get() };
                                exec_ffn_shard(
                                    gi, world, k_g, s_g, cfg_ref, ffn_g, &normed, &normed, d_part, lat_ref, &mut acc,
                                    &mut recv, bar_ref, 1,
                                )?;
                                all_reduce_coop(gi, world, k_g, s_g, d_ref, &mut acc, &mut recv, hu, bar_ref)?;
                                {
                                    let d_red = unsafe { &*d_ref[gi].get() };
                                    k_g.add_assign(&mut x, d_red, hu)?;
                                }
                                Ok(x)
                            })
                        },
                    )
                    .collect();
                let mut outs = Vec::with_capacity(world);
                for hdl in handles {
                    outs.push(hdl.join().map_err(|_| anyhow!("MTP worker panicked"))??);
                }
                Ok(outs)
            })?;

            cur_h_host = self.tp.streams[0].clone_dtoh(&next_h_per_gpu[0])?;

            // Column-parallel LM head argmax across all W GPUs!
            let mut best_val = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for gi in 0..world {
                let s = &self.tp.streams[gi];
                let k = &self.tp.kernels[gi];
                let mut normed = s.alloc_zeros::<f32>(h)?;
                k.rms_norm(&mut normed, &next_h_per_gpu[gi], &mtp.shared_head_norm[gi], self.cfg.eps, 1, hu)?;
                let mut logits = s.alloc_zeros::<f32>(self.vocab_sh)?;
                self.output[gi].matmul(k, &mut logits, &normed, None, 1)?;
                s.synchronize()?;
                let part = s.clone_dtoh(&logits)?;
                for (li, &lv) in part.iter().enumerate() {
                    if lv > best_val {
                        best_val = lv;
                        best_id = (gi * self.vocab_sh + li) as u32;
                    }
                }
            }
            cur_tok = best_id;
            drafted.push(cur_tok);
        }
        Ok(drafted)
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if let Some(per_gpu) = self.seq_states.get_mut(&seq) {
            for st in per_gpu {
                st.checkpoints.clear();
            }
        }
        self.record_seq_checkpoint(seq)?;
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            let it = ForwardItem {
                seq,
                tokens: vec![tok],
                start_pos: start_pos + i,
                block_table: block_table.to_vec(),
                need_logits: true,
                embed_overrides: vec![],
            };
            let mut rows = self.forward_item(&it, false)?;
            if let Some(r) = rows.pop() {
                out.push(r);
            }
            self.record_seq_checkpoint(seq)?;
        }
        Ok(out)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(per_gpu) = self.seq_states.get_mut(&seq) {
            for (gi, st) in per_gpu.iter_mut().enumerate() {
                let s = &self.tp.streams[gi];
                if let Some((_, c_snap, d_snap)) = st.checkpoints.iter().find(|(p, _, _)| *p == new_computed_len) {
                    for (dst, src) in st.conv_states.iter_mut().zip(c_snap) {
                        let _ = s.memcpy_htod(src, dst);
                    }
                    for (dst, src) in st.delta_states.iter_mut().zip(d_snap) {
                        let _ = s.memcpy_htod(src, dst);
                    }
                    st.pos = new_computed_len;
                }
                st.checkpoints.clear();
            }
        }
    }

    fn release(&mut self, seq: SeqId) {
        self.seq_states.remove(&seq);
        self.fallback_tables.remove(&seq);
        self.last_hidden.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdp_bounded_log_decay_matches_reference() {
        // Negative ssm_a = -10.0, alpha + dt_bias = 0.0 -> softplus(0) = ln(2), log_decay = -10*ln(2) = -6.93147
        let d = compute_gdp_decay(-10.0, 1.0, -1.0, Some(-20.0));
        let expected = (-10.0f32 * 2.0f32.ln()).exp();
        assert!((d - expected).abs() < 1e-6);

        // Lower-bound clamp at -20.0 triggers when a_neg_exp * softplus(...) < -20.0
        let d_clamped = compute_gdp_decay(-100.0, 5.0, 0.0, Some(-20.0));
        assert!((d_clamped - (-20.0f32).exp()).abs() < 1e-9);
    }

    #[test]
    fn sigmoid_bias_routing_logit_vs_score_space() {
        let logits = vec![0.0f32, 0.1, -0.2, 0.5];
        let bias = vec![2.0f32, -1.0, 0.0, 0.0];

        // In both "logit" and "score" space, bias[0] = +2.0 pushes expert 0 into top-2 alongside expert 3,
        // while the returned expert weights come from `sigmoid(logits)` (NOT biased logits!) scaled by 3.16!
        let picks_logit = route_nc_experts(&logits, Some(&bias), 2, true, true, true, 3.16);
        let picks_score = route_nc_experts(&logits, Some(&bias), 2, true, true, false, 3.16);
        assert_eq!(picks_logit.len(), 2);
        assert_eq!(picks_logit[0].0, 0);
        assert_eq!(picks_logit[1].0, 3);
        let sum_l: f32 = picks_logit.iter().map(|x| x.1).sum();
        let sum_s: f32 = picks_score.iter().map(|x| x.1).sum();
        assert!((sum_l - 3.16).abs() < 1e-5);
        assert!((sum_s - 3.16).abs() < 1e-5);
    }
}
