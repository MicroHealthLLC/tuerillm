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
use cudarc::driver::{sys as cu, CudaSlice, CudaStream, DevicePtr};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_gguf::{Gguf, Value};

use crate::expert_cache::ExpertBank;
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::pixtral_vision::PixtralVisionTower;
use crate::ptx::Kernels;
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, PreQuantizedHost, QuantWeight};
use crate::tp::{TpEventBarrier, TpGroup};

/// Maximum prefill sub-chunk size (`m <= 1024` hits peak `64x64x32` Tensor-Core GEMM efficiency
/// while bounding per-GPU activation scratch below ~450 MiB even on 422B).
const PREFILL_SUBCHUNK: usize = 1024;
/// Total paged ring capacity (`256` blocks of 16 = `4096` tokens, ~2 MiB/GPU in FP8) for MTP.
const MTP_RING_TOKENS: usize = 4096;
/// Concurrent sequence partitions inside the MTP paged KV ring (`1024` tokens per slot).
const MTP_SEQ_SLOTS: usize = 4;
/// Prompt-tail hidden states captured on prefill to warm MTP KV immediately before first draft.
const MTP_TAIL_WARMUP: usize = 64;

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
        a_neg_exp_dev: CudaSlice<f32>, // `[nh_sh]`, negative `-exp(A_log)` on GPU
        dt_bias_dev: CudaSlice<f32>,   // `[nh_sh]` on GPU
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
// SAFETY: Disjoint per-GPU writes separated from cross-GPU peer reads by `TpEventBarrier` + `std::sync::Barrier`.
unsafe impl Sync for SyncCell {}
impl SyncCell {
    fn new(s: CudaSlice<f32>) -> Self {
        Self(std::cell::UnsafeCell::new(s))
    }
    fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

#[inline]
fn dev_addr_f32(s: &CudaStream, sl: &CudaSlice<f32>) -> u64 {
    let (p, _guard) = sl.device_ptr(s);
    p
}

/// Quantize a single-row (`m == 1`) `f32` activation `[dim]` into `ActQ8` (`(dim / 32) * 40` bytes)
/// for hardware INT8 `dp4a` GEMV (`Q8_0`, `MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q5_0`).
#[inline]
fn quantize_act_row<'a>(
    k: &Kernels,
    s: &Arc<CudaStream>,
    buf: &'a mut Option<CudaSlice<u8>>,
    x: &CudaSlice<f32>,
    dim: usize,
) -> Result<Option<&'a CudaSlice<u8>>> {
    if dim == 0 || !dim.is_multiple_of(32) {
        return Ok(None);
    }
    let need = (dim / 32) * 40;
    if buf.as_ref().is_none_or(|b| b.len() < need) {
        *buf = Some(s.alloc_zeros::<u8>(need)?);
    }
    let slice = buf.as_mut().unwrap();
    k.quantize_act_q8(slice, x, (dim / 32) as u32)?;
    Ok(Some(&*slice))
}

#[allow(clippy::too_many_arguments)]
fn all_reduce_coop(
    gi: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    tp_events: &TpEventBarrier,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
) -> Result<()> {
    if w <= 1 || len == 0 {
        return Ok(());
    }
    let n = len as usize;
    tp_events.record_ready_stream(gi, s)?;
    barrier.wait();
    tp_events.wait_all_ready_stream(gi, s)?;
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
    tp_events.record_done_stream(gi, s)?;
    barrier.wait();
    tp_events.wait_all_done_stream(gi, s)?;
    {
        let own = unsafe { &mut *cells[gi].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

/// Per-GPU per-sequence recurrent GDP state (`conv_states` + `delta_states`) plus cached device pointers.
struct GpuSeqLinearState {
    pos: usize,
    conv_states: Vec<CudaSlice<f32>>,
    delta_states: Vec<CudaSlice<f32>>,
    conv_ptr_devs: Vec<CudaSlice<u64>>,
    delta_ptr_devs: Vec<CudaSlice<u64>>,
}

/// GPU-resident snapshot of `GpuSeqLinearState` captured before `verify_draft` (`< 0.02 ms` D2D copy).
struct GpuSavedLinearState {
    pos: usize,
    conv_states: Vec<CudaSlice<f32>>,
    delta_states: Vec<CudaSlice<f32>>,
}

/// Metadata recorded by `verify_draft` so `truncate_seq` can zero-cost accept or single-pass replay.
struct PendingVerify {
    start_pos: usize,
    tokens: Vec<u32>,
    block_table: Vec<u32>,
    hiddens_0: Vec<Vec<f32>>,
}

/// Per-sequence ring state inside `MtpHead::kv_pools`.
struct MtpSeqState {
    btable: Vec<u32>,
    kv_len: usize,
    next_pos: usize,
}

#[derive(Clone)]
pub struct NemoChonkLoadOpts {
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub vram_expert_budget: Option<u64>,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub isq: IsqMode,
    pub gpu_memory_fraction: f32,
}

pub struct NemoChonkBackend {
    cfg: NemoChonkConfig,
    tp: TpGroup,
    world: usize,
    vocab_sh: usize,
    kv_dtype: KvDtype,
    kv_block_size: usize,
    kv_dims: Vec<usize>,
    n_idx_layers: usize,
    pending_kv_opts: Option<NemoChonkLoadOpts>,
    img_break_emb: Option<Vec<f32>>,
    token_embd: Vec<QuantWeight>,                       // replicated per GPU for fast gather
    layers: Vec<Vec<NcLayer>>,                          // `[gpu][layer]`
    hc_head_read: Vec<f32>,                             // `[hc_count]`
    output_norm: Vec<CudaSlice<f32>>,                   // replicated per GPU
    output: Vec<QuantWeight>,                           // col-parallel `[vocab/W, hidden]`
    ones_head_v: Vec<CudaSlice<f32>>,                   // `[head_v]` (`64`) ones per GPU for grouped RMSNormGated
    kv_pools: Vec<PagedKvPool>,                         // `[gpu]` (sized AFTER vision + MTP load)
    dsa_idx_pools: Vec<Vec<CudaSlice<u8>>>,             // `[gpu][idx_slot]`
    linear_conv_dims: Vec<usize>,                       // per `linear_slot` conv_dim on one GPU
    linear_state_elems: Vec<usize>,                     // per `linear_slot` delta_state len on one GPU
    seq_states: HashMap<SeqId, Vec<GpuSeqLinearState>>, // `seq -> [gpu]`
    saved_gpu_states: HashMap<SeqId, Vec<GpuSavedLinearState>>,
    pending_verify: HashMap<SeqId, PendingVerify>,
    fallback_tables: HashMap<SeqId, Vec<u32>>,
    next_fallback_block: u32,
    mtp_hiddens: HashMap<SeqId, Vec<(usize, Vec<f32>)>>,
    mtp_states: HashMap<SeqId, MtpSeqState>,
    vision: Option<PixtralVisionTower>,
    mtp: Option<MtpHead>,
}

impl NemoChonkBackend {
    pub fn load(path: impl AsRef<Path>, mut cfg: NemoChonkConfig, opts: NemoChonkLoadOpts) -> Result<Self> {
        let ordinals = if opts.ordinals.is_empty() { vec![0] } else { opts.ordinals.clone() };
        let g = Gguf::open(&path)?;
        let isq = opts.isq;

        // Pick largest power-of-two world size <= ordinals.len() that cleanly divides heads/experts/vocab/shexp.
        let shexp_tot = (0..cfg.n_layers)
            .find_map(|i| g.tensor(&format!("blk.{i}.ffn_up_shexp.weight")).ok().and_then(|t| t.dims.get(1).copied()))
            .map(|d| d as usize);
        let mut world = ordinals.len();
        while world > 1 {
            let ok_q = cfg.n_q_heads.is_multiple_of(world);
            let ok_ssm = cfg.ssm_heads == 0 || cfg.ssm_heads.is_multiple_of(world);
            let ok_exp = cfg.n_experts == 0 || cfg.n_experts.is_multiple_of(world);
            let ok_lat = cfg.moe_latent_size == 0
                || (cfg.moe_latent_size.is_multiple_of(world) && (cfg.moe_latent_size / world).is_multiple_of(32));
            let ok_shexp =
                shexp_tot.is_none_or(|s_tot| s_tot.is_multiple_of(world) && (s_tot / world).is_multiple_of(32));
            let ok_voc = cfg.vocab.is_multiple_of(world);
            if world.is_power_of_two() && ok_q && ok_ssm && ok_exp && ok_lat && ok_shexp && ok_voc {
                break;
            }
            world -= 1;
        }
        if ordinals.len() > 1 && world < ordinals.len() {
            tracing::warn!(
                requested_tp = ordinals.len(),
                effective_tp = world,
                n_q_heads = cfg.n_q_heads,
                ssm_heads = cfg.ssm_heads,
                n_experts = cfg.n_experts,
                moe_latent_size = cfg.moe_latent_size,
                shexp_ff = ?shexp_tot,
                vocab = cfg.vocab,
                "requested TP={} cannot cleanly divide NemoChonk dimensions; falling back to TP={}",
                ordinals.len(),
                world
            );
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

        // Dequantize token 12 (`[IMG_BREAK]`) once on host before ISQ so Pixtral vision fallback is exact.
        let img_break_emb = if cfg.vocab > 12 {
            let t_emb = g.tensor("token_embd.weight")?;
            let row_bytes = t_emb.ty.bytes_for(cfg.hidden as u64);
            let raw = g.tensor_bytes(t_emb)?;
            if raw.len() >= 13 * row_bytes {
                let mut row12 = vec![0.0f32; cfg.hidden];
                tllm_core::ops::dequant_gguf_row(t_emb.ty, &raw[12 * row_bytes..13 * row_bytes], &mut row12)
                    .ok()
                    .map(|_| row12)
            } else {
                None
            }
        } else {
            None
        };

        // Quantize `token_embd.weight` ONCE on host when ISQ is enabled (saves 5.6 GiB across TP8 on Nano!).
        let embd_host = QuantWeight::prepare_2d_host(&g, "token_embd.weight", isq)?;
        let mut token_embd = Vec::with_capacity(world);
        for gi in 0..world {
            token_embd.push(embd_host.upload(&tp.streams[gi])?);
        }
        drop(embd_host);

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
            let lat_down_host = g
                .has_tensor(&format!("{p}.ffn_latent_down.weight"))
                .then(|| QuantWeight::prepare_2d_host(&g, &format!("{p}.ffn_latent_down.weight"), isq))
                .transpose()?;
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
                    let conv_b_host = g
                        .has_tensor(&format!("{p}.ssm_conv1d.bias"))
                        .then(|| load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_conv1d.bias")).map(|x| x.1))
                        .transpose()?;
                    let mut a_full = if g.has_tensor(&format!("{p}.ssm_a.weight")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_a.weight"))?.1
                    } else if g.has_tensor(&format!("{p}.ssm_a")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_a"))?
                            .1
                            .into_iter()
                            .map(|v| if v < 0.0 { v } else { -v.exp() })
                            .collect()
                    } else {
                        vec![-1.0f32; cfg.ssm_heads.max(world * nh_sh)]
                    };
                    if a_full.len() < world * nh_sh {
                        a_full.resize(world * nh_sh, -1.0);
                    }
                    let mut dt_full = if g.has_tensor(&format!("{p}.ssm_dt.bias")) {
                        load_f32_vec(&g, &tp.streams[0], &format!("{p}.ssm_dt.bias"))?.1
                    } else {
                        vec![0.0f32; cfg.ssm_heads.max(world * nh_sh)]
                    };
                    if dt_full.len() < world * nh_sh {
                        dt_full.resize(world * nh_sh, 0.0);
                    }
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

                        let q_tot = cfg.ssm_heads * head_k;
                        let k_tot = num_hh * q_tot;
                        let conv_w = if let Some(ch) = &conv_host {
                            let ks = cfg.ssm_conv_kernel;
                            let mut c_sh = Vec::with_capacity(conv_dim_sh * ks);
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
                        let conv_b = if let Some(cbh) = &conv_b_host {
                            let mut b_sh = Vec::with_capacity(conv_dim_sh);
                            b_sh.extend_from_slice(&cbh[h0 * head_k..(h0 + nh_sh) * head_k]);
                            for r in 0..num_hh {
                                let c0 = q_tot + (r * cfg.ssm_heads + h0) * head_k;
                                b_sh.extend_from_slice(&cbh[c0..c0 + nh_sh * head_k]);
                            }
                            for r in 0..num_hh {
                                let c0 = q_tot + k_tot + (r * cfg.ssm_heads + h0) * head_v;
                                b_sh.extend_from_slice(&cbh[c0..c0 + nh_sh * head_v]);
                            }
                            Some(s.clone_htod(&b_sh)?)
                        } else {
                            None
                        };
                        let ssm_norm = norm_full
                            .as_ref()
                            .map(|nf| {
                                if nf.len() >= (h0 + nh_sh) * head_v {
                                    s.clone_htod(&nf[h0 * head_v..(h0 + nh_sh) * head_v])
                                } else {
                                    s.clone_htod(&nf[..head_v.min(nf.len())])
                                }
                            })
                            .transpose()?;
                        let a_neg_exp_dev = s.clone_htod(&a_full[h0..h0 + nh_sh])?;
                        let dt_bias_dev = s.clone_htod(&dt_full[h0..h0 + nh_sh])?;
                        let wo = QuantWeight::load_2d_row_shard(&g, s, &o_name, isq, h0 * head_v, nh_sh * head_v)?;
                        let mixer_norm = load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0;
                        let (ffn_norm, ffn) = Self::load_ffn_shard(
                            &g,
                            &tp,
                            gi,
                            world,
                            &p,
                            &cfg,
                            isq,
                            hot_slots_per_layer,
                            lat_down_host.as_ref(),
                        )?;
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
                                a_neg_exp_dev,
                                dt_bias_dev,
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
                    let in_proj_host = QuantWeight::prepare_2d_host(&g, &in_name, isq)?;
                    let out_proj_host = QuantWeight::prepare_2d_host(&g, &out_name, isq)?;
                    for gi in 0..world {
                        let s = &tp.streams[gi];
                        let mixer_norm = load_opt_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?
                            .or(load_opt_f32_vec(&g, s, &format!("{p}.ssm_norm.weight"))?)
                            .with_context(|| format!("nemochonk {p}: missing mixer norm"))?;
                        let in_proj = in_proj_host.upload(s)?;
                        let out_proj = out_proj_host.upload(s)?;
                        let conv_w = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.weight"))?;
                        let conv_b = load_opt_f32_vec(&g, s, &format!("{p}.ssm_conv1d.bias"))?;
                        let a_neg_exp = vec![-2.0f32.exp(); nh_sh];
                        let dt_bias = vec![0.0f32; nh_sh];
                        let norm_w = load_opt_f32_vec(&g, s, &format!("{p}.ssm_out_norm.weight"))?;
                        let (ffn_norm, ffn) = Self::load_ffn_shard(
                            &g,
                            &tp,
                            gi,
                            world,
                            &p,
                            &cfg,
                            isq,
                            hot_slots_per_layer,
                            lat_down_host.as_ref(),
                        )?;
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
                let idx_hosts = if cur_idx_slot.is_some() {
                    Some((
                        QuantWeight::prepare_2d_host(&g, &format!("{p}.indexer.attn_q_b.weight"), isq)?,
                        QuantWeight::prepare_2d_host(&g, &format!("{p}.indexer.attn_k.weight"), isq)?,
                        QuantWeight::prepare_2d_host(&g, &format!("{p}.indexer.proj.weight"), IsqMode::None)?,
                    ))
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

                    let indexer = if let (Some(idx_slot), Some((wqb_h, wk_h, proj_h))) = (cur_idx_slot, &idx_hosts) {
                        Some(NcIndexer {
                            idx_slot,
                            q_norm_w: load_f32_vec(&g, s, &format!("{p}.indexer.q_norm.weight"))?.0,
                            q_norm_b: load_opt_f32_vec(&g, s, &format!("{p}.indexer.q_norm.bias"))?,
                            wq_b: wqb_h.upload(s)?,
                            wk: wk_h.upload(s)?,
                            k_norm_w: load_f32_vec(&g, s, &format!("{p}.indexer.k_norm.weight"))?.0,
                            k_norm_b: load_opt_f32_vec(&g, s, &format!("{p}.indexer.k_norm.bias"))?,
                            proj: proj_h.upload(s)?,
                        })
                    } else {
                        None
                    };

                    let (ffn_norm, ffn) = Self::load_ffn_shard(
                        &g,
                        &tp,
                        gi,
                        world,
                        &p,
                        &cfg,
                        isq,
                        hot_slots_per_layer,
                        lat_down_host.as_ref(),
                    )?;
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

        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let kv_block_size = opts.kv_block_size.max(16);
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }
        tracing::info!(
            "NemoChonk weights loaded across {} GPU(s): {} layers ({} GDP, {} DSA, {} indexers)",
            world,
            cfg.n_layers,
            linear_conv_dims.len(),
            n_attn_layers,
            n_idx_layers,
        );

        Ok(Self {
            cfg,
            tp,
            world,
            vocab_sh,
            kv_dtype,
            kv_block_size,
            kv_dims,
            n_idx_layers,
            pending_kv_opts: Some(opts),
            img_break_emb,
            token_embd,
            layers,
            hc_head_read,
            output_norm,
            output,
            ones_head_v,
            kv_pools: Vec::new(),
            dsa_idx_pools: Vec::new(),
            linear_conv_dims,
            linear_state_elems,
            seq_states: HashMap::new(),
            saved_gpu_states: HashMap::new(),
            pending_verify: HashMap::new(),
            fallback_tables: HashMap::new(),
            next_fallback_block: 0,
            mtp_hiddens: HashMap::new(),
            mtp_states: HashMap::new(),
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
        lat_down_host: Option<&PreQuantizedHost>,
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
            let latent_down = if let Some(ldh) = lat_down_host {
                Some(ldh.upload(s)?)
            } else if g.has_tensor(&format!("{p}.ffn_latent_down.weight")) {
                Some(QuantWeight::load_2d(g, s, &format!("{p}.ffn_latent_down.weight"), isq)?)
            } else {
                None
            };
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

    /// Attach a companion `mmproj-*.gguf` Pixtral vision tower sharing GPU 0's CUDA context & stream.
    pub fn attach_vision(&mut self, mmproj_path: impl AsRef<Path>, _ordinal: usize) -> Result<()> {
        let mut vt =
            PixtralVisionTower::load_with_context(mmproj_path, self.tp.ctxs[0].clone(), self.tp.streams[0].clone())?;
        if let Some(brk) = &self.img_break_emb {
            vt.set_fallback_img_break(brk.clone());
        }
        self.vision = Some(vt);
        Ok(())
    }

    /// Attach a companion `mtp-*.gguf` (or in-file `nextn`) sequential Multi-Token Prediction head across `self.tp`.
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
        let kv_dtype = self.kv_dtype;
        let block_size = self.kv_block_size;
        let mtp_blocks = (MTP_RING_TOKENS / block_size).max(16);

        let eh_proj_host = QuantWeight::prepare_2d_host(&g, &format!("{p}.nextn.eh_proj.weight"), isq)?;
        let mtp_lat_down_host = g
            .has_tensor(&format!("{p}.ffn_latent_down.weight"))
            .then(|| QuantWeight::prepare_2d_host(&g, &format!("{p}.ffn_latent_down.weight"), isq))
            .transpose()?;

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
            eh_proj.push(eh_proj_host.upload(s)?);
            attn_norm.push(load_f32_vec(&g, s, &format!("{p}.attn_norm.weight"))?.0);
            let q0 = gi * nqh_sh * self.cfg.head_dim;
            let qc = nqh_sh * self.cfg.head_dim;
            let kv0 = (gi * kv_h / self.world) * self.cfg.head_dim;
            let kvc = nkvh_sh * self.cfg.head_dim;
            attn_wq.push(QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_q.weight"), isq, q0, qc)?);
            attn_wk.push(QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_k.weight"), isq, kv0, kvc)?);
            attn_wv.push(QuantWeight::load_2d_col_shard(&g, s, &format!("{p}.attn_v.weight"), isq, kv0, kvc)?);
            attn_wo.push(QuantWeight::load_2d_row_shard(&g, s, &format!("{p}.attn_output.weight"), isq, q0, qc)?);
            let (fn_w, ffn_sh) = Self::load_ffn_shard(
                &g,
                &self.tp,
                gi,
                self.world,
                &p,
                &self.cfg,
                isq,
                None,
                mtp_lat_down_host.as_ref(),
            )?;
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

    /// Allocate `PagedKvPool` and `FP8_E4M3` DSA Lightning Indexer pools across all GPUs **AFTER**
    /// main weights, Pixtral vision (`mmproj` on GPU 0), and MTP weights are already resident in VRAM!
    pub fn allocate_kv_pools(&mut self, opts: &NemoChonkLoadOpts) -> Result<()> {
        self.pending_kv_opts = None;
        if !self.kv_pools.is_empty() {
            return Ok(());
        }
        for s in &self.tp.streams {
            s.synchronize()?;
        }

        let frac =
            if opts.gpu_memory_fraction > 0.0 { (opts.gpu_memory_fraction as f64).clamp(0.50, 0.98) } else { 0.92 };
        let scratch_reserve: u64 = 1408 << 20; // 1.375 GiB for <=1024-tok sub-chunk scratch + active GDP states

        let mut min_avail: Option<u64> = None;
        for ctx in &self.tp.ctxs {
            unsafe {
                let _ = cu::cuCtxSetCurrent(ctx.cu_ctx());
            }
            if let Ok((free_b, total_b)) = ctx.mem_get_info() {
                let free = free_b as u64;
                let total = total_b as u64;
                let used = total.saturating_sub(free);
                let max_allowed_used = (total as f64 * frac) as u64;
                let budget_from_util = max_allowed_used.saturating_sub(used).min(free);
                let avail = if budget_from_util > scratch_reserve + (64 << 20) {
                    budget_from_util - scratch_reserve
                } else {
                    free / 2
                };
                min_avail = Some(min_avail.map_or(avail, |cur| cur.min(avail)));
            }
        }
        let available_vram = min_avail.unwrap_or(4 << 30);

        let block_size = self.kv_block_size;
        let kv_dtype = self.kv_dtype;
        let kv_bytes_per_block_per_gpu: usize =
            (self.kv_dims.iter().map(|&d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>()
                + self.n_idx_layers * block_size * self.cfg.indexer_dim)
                .max(256);
        let max_blocks_cap = ((self.cfg.max_context.max(65_536) * 16) / block_size).clamp(4096, 524_288);
        let num_blocks = ((available_vram as usize) / kv_bytes_per_block_per_gpu).clamp(64, max_blocks_cap);

        let mut kv_pools = Vec::with_capacity(self.world);
        let mut dsa_idx_pools = Vec::with_capacity(self.world);
        for gi in 0..self.world {
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.tp.ctxs[gi].cu_ctx());
            }
            let s = &self.tp.streams[gi];
            kv_pools.push(PagedKvPool::allocate(s, num_blocks, block_size, self.kv_dims.clone(), kv_dtype)?);
            let mut idx_p = Vec::with_capacity(self.n_idx_layers);
            for _ in 0..self.n_idx_layers {
                idx_p.push(s.alloc_zeros::<u8>(num_blocks * block_size * self.cfg.indexer_dim.max(1))?);
            }
            dsa_idx_pools.push(idx_p);
        }
        self.kv_pools = kv_pools;
        self.dsa_idx_pools = dsa_idx_pools;

        tracing::info!(
            "NemoChonk KV pools allocated across {} GPU(s): kv_blocks={} ({} tok capacity, {:?}, vision={}, mtp={})",
            self.world,
            num_blocks,
            num_blocks * block_size,
            kv_dtype,
            self.vision.is_some(),
            self.mtp.is_some(),
        );
        Ok(())
    }

    fn ensure_kv_allocated(&mut self) -> Result<()> {
        if self.kv_pools.is_empty() {
            if let Some(opts) = self.pending_kv_opts.take() {
                self.allocate_kv_pools(&opts)?;
            } else {
                bail!("NemoChonkBackend KV pools have not been allocated");
            }
        }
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
            let mut conv_ptr_devs = Vec::with_capacity(n_lin);
            let mut delta_ptr_devs = Vec::with_capacity(n_lin);
            for sl in 0..n_lin {
                let cs = s.alloc_zeros::<f32>((conv_hist * self.linear_conv_dims[sl]).max(1))?;
                let ds = s.alloc_zeros::<f32>(self.linear_state_elems[sl].max(1))?;
                let c_ptr = dev_addr_f32(s, &cs);
                let d_ptr = dev_addr_f32(s, &ds);
                conv_ptr_devs.push(s.clone_htod(&[c_ptr])?);
                delta_ptr_devs.push(s.clone_htod(&[d_ptr])?);
                conv_states.push(cs);
                delta_states.push(ds);
            }
            per_gpu.push(GpuSeqLinearState { pos: 0, conv_states, delta_states, conv_ptr_devs, delta_ptr_devs });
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

    fn save_seq_gpu_snapshot(&mut self, seq: SeqId) -> Result<()> {
        let Some(per_gpu) = self.seq_states.get(&seq) else {
            return Ok(());
        };
        let world = self.world;
        let need_alloc = self.saved_gpu_states.get(&seq).is_none_or(|v| v.len() != world);
        if need_alloc {
            let mut snaps = Vec::with_capacity(world);
            for (gi, st) in per_gpu.iter().enumerate() {
                let s = &self.tp.streams[gi];
                let mut c_snap = Vec::with_capacity(st.conv_states.len());
                let mut d_snap = Vec::with_capacity(st.delta_states.len());
                for cs in &st.conv_states {
                    let mut dst = s.alloc_zeros::<f32>(cs.len())?;
                    s.memcpy_dtod(cs, &mut dst)?;
                    c_snap.push(dst);
                }
                for ds in &st.delta_states {
                    let mut dst = s.alloc_zeros::<f32>(ds.len())?;
                    s.memcpy_dtod(ds, &mut dst)?;
                    d_snap.push(dst);
                }
                snaps.push(GpuSavedLinearState { pos: st.pos, conv_states: c_snap, delta_states: d_snap });
            }
            self.saved_gpu_states.insert(seq, snaps);
        } else if let Some(snaps) = self.saved_gpu_states.get_mut(&seq) {
            for (gi, (st, snap)) in per_gpu.iter().zip(snaps.iter_mut()).enumerate() {
                let s = &self.tp.streams[gi];
                snap.pos = st.pos;
                for (src, dst) in st.conv_states.iter().zip(snap.conv_states.iter_mut()) {
                    s.memcpy_dtod(src, dst)?;
                }
                for (src, dst) in st.delta_states.iter().zip(snap.delta_states.iter_mut()) {
                    s.memcpy_dtod(src, dst)?;
                }
            }
        }
        Ok(())
    }

    fn record_mtp_hiddens(&mut self, seq: SeqId, start_pos: usize, rows: &[Vec<f32>]) {
        if rows.is_empty() {
            return;
        }
        let q = self.mtp_hiddens.entry(seq).or_default();
        q.retain(|(p, _)| *p < start_pos);
        for (i, r) in rows.iter().enumerate() {
            q.push((start_pos + i, r.clone()));
        }
        if q.len() > MTP_TAIL_WARMUP {
            let drain_n = q.len() - MTP_TAIL_WARMUP;
            q.drain(0..drain_n);
        }
    }
}

/// GPU-side wide-residual readout over slice `[offset..offset + len]`: `out = sum_{c=0..C} read[c] * streams[c][offset..offset+len]`.
fn wide_read_range_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &[CudaSlice<f32>],
    read: &[f32],
    out: &mut CudaSlice<f32>,
    tmp: &mut CudaSlice<f32>,
    offset: usize,
    len: usize,
) -> Result<()> {
    let n = len as u32;
    let c0 = read.first().copied().unwrap_or(1.0);
    s.memcpy_dtod(&streams[0].slice(offset..offset + len), &mut out.slice_mut(0..len))?;
    if (c0 - 1.0).abs() > 1e-7 {
        k.scale(out, c0, n)?;
    }
    for (ci, st) in streams.iter().enumerate().skip(1) {
        let w = read.get(ci).copied().unwrap_or(0.0);
        if w.abs() <= 1e-9 {
            continue;
        }
        s.memcpy_dtod(&st.slice(offset..offset + len), &mut tmp.slice_mut(0..len))?;
        k.scale(tmp, w, n)?;
        k.add_assign(out, tmp, n)?;
    }
    Ok(())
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
    wide_read_range_gpu(k, s, streams, read, out, tmp, 0, len)
}

/// GPU-side wide-residual write + retention mix:
/// `new_streams[out_c] = sum_{in_c} mix[in_c + out_c * C] * streams[in_c] + write[out_c] * branch`.
#[allow(clippy::too_many_arguments)]
fn wide_write_gpu(
    k: &Kernels,
    s: &Arc<CudaStream>,
    streams: &mut [CudaSlice<f32>],
    next_streams: &mut [CudaSlice<f32>],
    branch: &CudaSlice<f32>,
    conn: &WideConn,
    tmp: &mut CudaSlice<f32>,
    zero_buf: &CudaSlice<f32>,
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
            s.memcpy_dtod(&zero_buf.slice(0..len), &mut next_streams[out_c].slice_mut(0..len))?;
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
    conv_ptrs_dev: &CudaSlice<u64>,
    delta_ptrs_dev: &CudaSlice<u64>,
    batched_seqs: bool,
    nh_sh: usize,
    num_hh: usize,
    head_k: usize,
    head_v: usize,
    wqkv_gate: &QuantWeight,
    w_ab: &QuantWeight,
    conv_w: Option<&CudaSlice<f32>>,
    conv_b: Option<&CudaSlice<f32>>,
    a_neg_exp_dev: &CudaSlice<f32>,
    dt_bias_dev: &CudaSlice<f32>,
    ssm_norm: Option<&CudaSlice<f32>>,
    wo: &QuantWeight,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    act_scratch: &mut Option<CudaSlice<u8>>,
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
    wqkv_gate.matmul(k, &mut qkvg_all, normed, normed_act, m)?;
    w_ab.matmul(k, &mut ab_all, normed, normed_act, m)?;

    let mut all_v_out = s.alloc_zeros::<f32>(t_n * gate_dim)?;
    k.gdp_fused_tokens(
        &mut all_v_out,
        &qkvg_all,
        &ab_all,
        conv_w,
        conv_b,
        a_neg_exp_dev,
        dt_bias_dev,
        conv_ptrs_dev,
        delta_ptrs_dev,
        m,
        nh_sh as u32,
        num_hh as u32,
        head_k as u32,
        head_v as u32,
        cfg.ssm_conv_kernel as u32,
        cfg.ssm_decay_min,
        batched_seqs,
    )?;

    // Batched `RMSNormGated(group_size = head_v, norm_before_gate = False, activation = "silu")`
    // over all `t_n` rows in 3 kernel launches (`out = rms_norm_per_head(v_out * silu(gate)) * ssm_norm`).
    let mut gate_all = s.alloc_zeros::<f32>(t_n * gate_dim)?;
    for ti in 0..t_n {
        let src0 = ti * total_qkvg + conv_dim;
        s.memcpy_dtod(
            &qkvg_all.slice(src0..src0 + gate_dim),
            &mut gate_all.slice_mut(ti * gate_dim..(ti + 1) * gate_dim),
        )?;
    }
    k.silu_inplace(&mut gate_all, (t_n * gate_dim) as u32)?;
    k.mul_assign(&mut all_v_out, &gate_all, (t_n * gate_dim) as u32)?;
    if let Some(nw) = ssm_norm {
        if nw.len() == head_v {
            k.rms_norm_inplace(&mut all_v_out, nw, cfg.eps, (t_n * nh_sh) as u32, head_v as u32)?;
        } else {
            k.rms_norm_inplace(&mut all_v_out, ones_hv, cfg.eps, (t_n * nh_sh) as u32, head_v as u32)?;
            if t_n == 1 {
                k.mul_assign(&mut all_v_out, nw, gate_dim as u32)?;
            } else {
                let mut nw_tiled = s.alloc_zeros::<f32>(t_n * gate_dim)?;
                s.memcpy_dtod(&nw.slice(0..gate_dim), &mut nw_tiled.slice_mut(0..gate_dim))?;
                let mut filled = 1usize;
                while filled < t_n {
                    let copy_rows = filled.min(t_n - filled);
                    let mut dup_tmp = s.alloc_zeros::<f32>(copy_rows * gate_dim)?;
                    s.memcpy_dtod(&nw_tiled.slice(0..copy_rows * gate_dim), &mut dup_tmp)?;
                    s.memcpy_dtod(
                        &dup_tmp,
                        &mut nw_tiled.slice_mut(filled * gate_dim..(filled + copy_rows) * gate_dim),
                    )?;
                    filled += copy_rows;
                }
                k.mul_assign(&mut all_v_out, &nw_tiled, (t_n * gate_dim) as u32)?;
            }
        }
    } else {
        k.rms_norm_inplace(&mut all_v_out, ones_hv, cfg.eps, (t_n * nh_sh) as u32, head_v as u32)?;
    }

    let v_act =
        if t_n == 1 && wo.uses_dp4a() { quantize_act_row(k, s, act_scratch, &all_v_out, gate_dim)? } else { None };
    wo.matmul(k, o_part, &all_v_out, v_act, m)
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

/// Per-token GPU DSA top-k selection state shared across `dsa.sharing` layers.
type SharedDsaSingle = Vec<Option<(CudaSlice<u32>, u32)>>;

#[allow(clippy::too_many_arguments)]
fn exec_dsa_attention_single(
    k: &Kernels,
    s: &Arc<CudaStream>,
    cfg: &NemoChonkConfig,
    kv_pool: &mut PagedKvPool,
    dsa_idx_pools: &mut [CudaSlice<u8>],
    shared_dsa_sels: &mut SharedDsaSingle,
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
    normed_act: Option<&CudaSlice<u8>>,
    act_scratch: &mut Option<CudaSlice<u8>>,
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
    wq.matmul(k, &mut q, normed, normed_act, m)?;
    wk.matmul(k, &mut kbuf, normed, normed_act, m)?;
    wv.matmul(k, &mut vbuf, normed, normed_act, m)?;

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
    let use_sparse = cfg.sparse_topk > 0 && seq_len > cfg.sparse_topk && (t_n <= 16 || start_pos >= cfg.sparse_topk);

    if let Some(idx) = indexer {
        let idx_dim = cfg.indexer_dim;
        let idx_heads = cfg.indexer_heads.max(1);
        let mut k_raw = s.alloc_zeros::<f32>(t_n * idx_dim)?;
        idx.wk.matmul(k, &mut k_raw, normed, normed_act, m)?;
        let mut k_normed = s.alloc_zeros::<f32>(t_n * idx_dim)?;
        k.layer_norm(&mut k_normed, &k_raw, &idx.k_norm_w, idx.k_norm_b.as_ref(), cfg.ln_eps, m, idx_dim as u32)?;
        k.dsa_index_write_fp8(&mut dsa_idx_pools[idx.idx_slot], &k_normed, &slots_dev, m, idx_dim as u32)?;

        shared_dsa_sels.clear();
        if use_sparse {
            let mut q_in = s.alloc_zeros::<f32>(t_n * cfg.hidden)?;
            k.layer_norm(&mut q_in, normed, &idx.q_norm_w, idx.q_norm_b.as_ref(), cfg.ln_eps, m, cfg.hidden as u32)?;
            let mut q_all = s.alloc_zeros::<f32>(t_n * idx_heads * idx_dim)?;
            let q_in_act = if t_n == 1 && idx.wq_b.uses_dp4a() {
                quantize_act_row(k, s, act_scratch, &q_in, cfg.hidden)?
            } else {
                None
            };
            idx.wq_b.matmul(k, &mut q_all, &q_in, q_in_act, m)?;
            let mut w_dev = s.alloc_zeros::<f32>(t_n * idx_heads)?;
            idx.proj.matmul(k, &mut w_dev, normed, normed_act, m)?;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();

            let mut scores_dev = s.alloc_zeros::<f32>(seq_len)?;
            shared_dsa_sels.reserve(t_n);
            if t_n == 1 {
                let topk = cfg.sparse_topk.min(seq_len);
                let mut sel_dev = s.alloc_zeros::<u32>(topk)?;
                k.dsa_index_multihead_score_fp8(
                    &mut scores_dev,
                    &q_all,
                    &w_dev,
                    &dsa_idx_pools[idx.idx_slot],
                    &btable_dev,
                    seq_len as u32,
                    kv_pool.block_size as u32,
                    idx_heads as u32,
                    idx_dim as u32,
                    w_scale,
                    0,
                )?;
                k.dsa_topk_select(&mut sel_dev, &scores_dev, seq_len as u32, topk as u32)?;
                shared_dsa_sels.push(Some((sel_dev, topk as u32)));
            } else {
                for ti in 0..t_n {
                    let q_seq_len = start_pos + ti + 1;
                    if q_seq_len <= cfg.sparse_topk {
                        shared_dsa_sels.push(None);
                        continue;
                    }
                    let topk = cfg.sparse_topk.min(q_seq_len);
                    let mut sel_dev = s.alloc_zeros::<u32>(topk)?;
                    k.dsa_index_multihead_score_fp8_row(
                        &mut scores_dev,
                        &q_all,
                        &w_dev,
                        &dsa_idx_pools[idx.idx_slot],
                        &btable_dev,
                        q_seq_len as u32,
                        kv_pool.block_size as u32,
                        idx_heads as u32,
                        idx_dim as u32,
                        w_scale,
                        0,
                        ti as u32,
                    )?;
                    k.dsa_topk_select(&mut sel_dev, &scores_dev, q_seq_len as u32, topk as u32)?;
                    shared_dsa_sels.push(Some((sel_dev, topk as u32)));
                }
            }
        }
    }

    let mut attn = s.alloc_zeros::<f32>(t_n * q_dim)?;
    if use_sparse && shared_dsa_sels.len() == t_n {
        if t_n == 1 {
            if let Some((sel_dev, n_sel)) = &shared_dsa_sels[0] {
                k.paged_attn_dsa_sparse(
                    &mut attn,
                    &q,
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
                let attn_act = if wo.uses_dp4a() { quantize_act_row(k, s, act_scratch, &attn, q_dim)? } else { None };
                return wo.matmul(k, o_part, &attn, attn_act, 1);
            }
        } else {
            let mut q_one = s.alloc_zeros::<f32>(q_dim)?;
            let mut a_one = s.alloc_zeros::<f32>(q_dim)?;
            for ti in 0..t_n {
                s.memcpy_dtod(&q.slice(ti * q_dim..(ti + 1) * q_dim), &mut q_one)?;
                if let Some((sel_dev, n_sel)) = &shared_dsa_sels[ti] {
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
                        (start_pos + ti) as u32,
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
                s.memcpy_dtod(&a_one, &mut attn.slice_mut(ti * q_dim..(ti + 1) * q_dim))?;
            }
            return wo.matmul(k, o_part, &attn, None, m);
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
    let attn_act = if t_n == 1 && wo.uses_dp4a() { quantize_act_row(k, s, act_scratch, &attn, q_dim)? } else { None };
    wo.matmul(k, o_part, &attn, attn_act, m)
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
    if cfg.rope_dim > 0 {
        let half = cfg.rope_dim / 2;
        let mut cos = vec![0.0f32; b_n * half];
        let mut sin = vec![0.0f32; b_n * half];
        for (bi, &pos) in positions.iter().enumerate() {
            let p = pos as f64;
            for pair in 0..half {
                let freq = 1.0 / cfg.rope_base.powf((2 * pair) as f64 / cfg.rope_dim as f64);
                let ang = p * freq;
                cos[bi * half + pair] = ang.cos() as f32;
                sin[bi * half + pair] = ang.sin() as f32;
            }
        }
        let cos_d = s.clone_htod(&cos)?;
        let sin_d = s.clone_htod(&sin)?;
        k.rope_partial(&mut q, &cos_d, &sin_d, m, nqh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
        k.rope_partial(&mut kbuf, &cos_d, &sin_d, m, nkvh_sh as u32, hd as u32, cfg.rope_dim as u32, true)?;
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

        let max_sparse_len = if cfg.sparse_topk > 0 {
            positions.iter().map(|&p| p + 1).filter(|&l| l > cfg.sparse_topk).max().unwrap_or(0)
        } else {
            0
        };
        if max_sparse_len > 0 {
            let mut q_in = s.alloc_zeros::<f32>(b_n * cfg.hidden)?;
            k.layer_norm(&mut q_in, normed, &idx.q_norm_w, idx.q_norm_b.as_ref(), cfg.ln_eps, m, cfg.hidden as u32)?;
            let mut q_all = s.alloc_zeros::<f32>(b_n * idx_heads * idx_dim)?;
            idx.wq_b.matmul(k, &mut q_all, &q_in, None, m)?;
            let mut w_dev = s.alloc_zeros::<f32>(b_n * idx_heads)?;
            idx.proj.matmul(k, &mut w_dev, normed, None, m)?;
            let w_scale = ((idx_dim as f32).sqrt() * (idx_heads as f32).sqrt()).recip();
            let mut scores_dev = s.alloc_zeros::<f32>(max_sparse_len)?;

            for bi in 0..b_n {
                let seq_len = positions[bi] + 1;
                if seq_len <= cfg.sparse_topk {
                    shared_dsa_sels[bi] = None;
                    continue;
                }
                let btable_dev = s.clone_htod(&block_tables[bi])?;
                let topk = cfg.sparse_topk.min(seq_len);
                let mut sel_dev = s.alloc_zeros::<u32>(topk)?;
                k.dsa_index_multihead_score_fp8_row(
                    &mut scores_dev,
                    &q_all,
                    &w_dev,
                    &dsa_idx_pools[idx.idx_slot],
                    &btable_dev,
                    seq_len as u32,
                    kv_pool.block_size as u32,
                    idx_heads as u32,
                    idx_dim as u32,
                    w_scale,
                    0,
                    bi as u32,
                )?;
                k.dsa_topk_select(&mut sel_dev, &scores_dev, seq_len as u32, topk as u32)?;
                shared_dsa_sels[bi] = Some((sel_dev, topk as u32));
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
    tp_events: &TpEventBarrier,
    cfg: &NemoChonkConfig,
    ffn: &NcFfn,
    normed_ffn: &CudaSlice<f32>,
    shortcut_in: &CudaSlice<f32>,
    d_part: &mut CudaSlice<f32>,
    lat_cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    zero_buf: &CudaSlice<f32>,
    act_scratch_a: &mut Option<CudaSlice<u8>>,
    act_scratch_b: &mut Option<CudaSlice<u8>>,
    barrier: &std::sync::Barrier,
    t_n: usize,
) -> Result<()> {
    let m = t_n as u32;
    let h = cfg.hidden;
    match ffn {
        NcFfn::None => {
            s.memcpy_dtod(&zero_buf.slice(0..t_n * h), &mut d_part.slice_mut(0..t_n * h))?;
            Ok(())
        }
        NcFfn::Dense { gate, up, down, act_kind } => {
            let n_ff = up.n_out;
            let ffn_act =
                if t_n == 1 && up.uses_dp4a() { quantize_act_row(k, s, act_scratch_a, normed_ffn, h)? } else { None };
            let mut inter = s.alloc_zeros::<f32>(t_n * n_ff)?;
            if let Some(gw) = gate {
                let mut up_b = s.alloc_zeros::<f32>(t_n * n_ff)?;
                gw.matmul(k, &mut inter, normed_ffn, ffn_act, m)?;
                up.matmul(k, &mut up_b, normed_ffn, ffn_act, m)?;
                if *act_kind == 2 {
                    k.sqrelu_inplace(&mut inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                } else {
                    k.silu_inplace(&mut inter, (t_n * n_ff) as u32)?;
                }
                k.mul_assign(&mut inter, &up_b, (t_n * n_ff) as u32)?;
            } else {
                up.matmul(k, &mut inter, normed_ffn, ffn_act, m)?;
                if *act_kind == 2 {
                    k.sqrelu_inplace(&mut inter, cfg.sqrelu_clamp, (t_n * n_ff) as u32)?;
                } else {
                    k.silu_inplace(&mut inter, (t_n * n_ff) as u32)?;
                }
            }
            let down_act =
                if t_n == 1 && down.uses_dp4a() { quantize_act_row(k, s, act_scratch_b, &inter, n_ff)? } else { None };
            down.matmul(k, d_part, &inter, down_act, m)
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
                let sh_in_act = if t_n == 1 && su.uses_dp4a() {
                    quantize_act_row(k, s, act_scratch_a, normed_ffn, h)?
                } else {
                    None
                };
                let mut s_inter = s.alloc_zeros::<f32>(t_n * s_ff)?;
                if let Some(sgw) = sg {
                    let mut s_up = s.alloc_zeros::<f32>(t_n * s_ff)?;
                    sgw.matmul(k, &mut s_inter, normed_ffn, sh_in_act, m)?;
                    su.matmul(k, &mut s_up, normed_ffn, sh_in_act, m)?;
                    k.silu_inplace(&mut s_inter, (t_n * s_ff) as u32)?;
                    k.mul_assign(&mut s_inter, &s_up, (t_n * s_ff) as u32)?;
                } else {
                    su.matmul(k, &mut s_inter, normed_ffn, sh_in_act, m)?;
                    k.sqrelu_inplace(&mut s_inter, cfg.sqrelu_clamp, (t_n * s_ff) as u32)?;
                }
                let sh_down_act = if t_n == 1 && sd.uses_dp4a() {
                    quantize_act_row(k, s, act_scratch_b, &s_inter, s_ff)?
                } else {
                    None
                };
                sd.matmul(k, d_part, &s_inter, sh_down_act, m)?;
            } else {
                s.memcpy_dtod(&zero_buf.slice(0..t_n * h), &mut d_part.slice_mut(0..t_n * h))?;
            }

            // 2. Shortcut router + latent down-projection.
            let sc_act = if t_n == 1 { quantize_act_row(k, s, act_scratch_a, shortcut_in, h)? } else { None };
            let mut r_logits = s.alloc_zeros::<f32>(t_n * n_exp)?;
            router.matmul(k, &mut r_logits, shortcut_in, sc_act, m)?;

            let exp_in_dim = latent_down.as_ref().map_or(h, |ld| ld.n_out);
            let mut z_lat = s.alloc_zeros::<f32>(t_n * exp_in_dim)?;
            if let Some(ld) = latent_down {
                ld.matmul(k, &mut z_lat, shortcut_in, sc_act, m)?;
            } else {
                s.memcpy_dtod(&shortcut_in.slice(0..t_n * h), &mut z_lat)?;
            }
            let r_host = s.clone_dtoh(&r_logits)?;

            // 3. Group token assignments by expert so multi-token batches & prefills execute each
            //    selected MXFP4 expert ONCE at `m = assigned_tokens.len()`, and `cnt == 1` uses INT8 `dp4a`!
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
                s.memcpy_dtod(&zero_buf.slice(0..t_n * exp_in_dim), &mut lat_own.slice_mut(0..t_n * exp_in_dim))?;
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
                    let mut shared_t1_act = false;
                    if t_n == 1 && exp_in_dim.is_multiple_of(32) {
                        let _ = quantize_act_row(k, s, act_scratch_a, &z_lat, exp_in_dim)?;
                        shared_t1_act = true;
                    }

                    for &e in &unique_exps {
                        if e < *exp_start || e >= exp_end {
                            continue;
                        }
                        let local_e = e - *exp_start;
                        let assigned = &exp_assignments[&e];
                        let cnt = assigned.len();
                        if cnt == 1 {
                            let (ti, weight) = assigned[0];
                            let (in_ref, in_act_ref): (&CudaSlice<f32>, Option<&CudaSlice<u8>>) = if shared_t1_act {
                                (&z_lat, act_scratch_a.as_ref())
                            } else {
                                s.memcpy_dtod(&z_lat.slice(ti * exp_in_dim..(ti + 1) * exp_in_dim), &mut one_in)?;
                                let a_opt = quantize_act_row(k, s, act_scratch_a, &one_in, exp_in_dim)?;
                                (&one_in, a_opt)
                            };
                            if let Some(gv) = gate {
                                gv[local_e].matmul(k, &mut one_inter, in_ref, in_act_ref, 1)?;
                                up[local_e].matmul(k, &mut one_up, in_ref, in_act_ref, 1)?;
                                if *act_kind == 2 {
                                    k.sqrelu_inplace(&mut one_inter, cfg.sqrelu_clamp, exp_ff as u32)?;
                                } else {
                                    k.silu_inplace(&mut one_inter, exp_ff as u32)?;
                                }
                                k.mul_assign(&mut one_inter, &one_up, exp_ff as u32)?;
                            } else {
                                up[local_e].matmul(k, &mut one_inter, in_ref, in_act_ref, 1)?;
                                if *act_kind == 2 {
                                    k.sqrelu_inplace(&mut one_inter, cfg.sqrelu_clamp, exp_ff as u32)?;
                                } else {
                                    k.silu_inplace(&mut one_inter, exp_ff as u32)?;
                                }
                            }
                            let inter_act = if down[local_e].uses_dp4a() {
                                quantize_act_row(k, s, act_scratch_b, &one_inter, exp_ff)?
                            } else {
                                None
                            };
                            down[local_e].matmul(k, &mut one_out, &one_inter, inter_act, 1)?;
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
            all_reduce_coop(gi, world, k, s, tp_events, lat_cells, acc, recv, (t_n * exp_in_dim) as u32, barrier)?;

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
                let lu_act = if t_n == 1 && lu_sh.uses_dp4a() {
                    quantize_act_row(k, s, act_scratch_a, &lat_slice, sh_len)?
                } else {
                    None
                };
                let mut routed_part = s.alloc_zeros::<f32>(t_n * h)?;
                lu_sh.matmul(k, &mut routed_part, &lat_slice, lu_act, m)?;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    None,
    LastFull,
    LastGreedy,
    AllFull,
    AllGreedy,
}

enum WorkerHeadOut {
    None,
    LogitShard { rows: usize, data: Vec<f32> },
    GreedyShard(Vec<(u32, f32)>),
}

fn assemble_head_outputs(
    head_mode: HeadMode,
    vocab: usize,
    vocab_sh: usize,
    shards: Vec<WorkerHeadOut>,
) -> Vec<StepLogits> {
    match head_mode {
        HeadMode::None => Vec::new(),
        HeadMode::LastFull | HeadMode::AllFull => {
            let rows = shards
                .first()
                .map(|s| match s {
                    WorkerHeadOut::LogitShard { rows, .. } => *rows,
                    _ => 0,
                })
                .unwrap_or(0);
            let mut full: Vec<Vec<f32>> = (0..rows).map(|_| vec![0.0f32; vocab]).collect();
            for (gi, sh) in shards.into_iter().enumerate() {
                if let WorkerHeadOut::LogitShard { data, .. } = sh {
                    for (ri, fv) in full.iter_mut().enumerate() {
                        fv[gi * vocab_sh..(gi + 1) * vocab_sh]
                            .copy_from_slice(&data[ri * vocab_sh..(ri + 1) * vocab_sh]);
                    }
                }
            }
            full.into_iter().map(StepLogits::Full).collect()
        }
        HeadMode::LastGreedy | HeadMode::AllGreedy => {
            let rows = shards
                .first()
                .map(|s| match s {
                    WorkerHeadOut::GreedyShard(v) => v.len(),
                    _ => 0,
                })
                .unwrap_or(0);
            let mut best: Vec<(u32, f32)> = vec![(0u32, f32::NEG_INFINITY); rows];
            for sh in shards {
                if let WorkerHeadOut::GreedyShard(v) = sh {
                    for (ri, (gid, val)) in v.into_iter().enumerate() {
                        if val.total_cmp(&best[ri].1).is_gt() {
                            best[ri] = (gid, val);
                        }
                    }
                }
            }
            best.into_iter().map(|(gid, _)| StepLogits::GreedyToken(gid)).collect()
        }
    }
}

/// Slice `it.embed_overrides` onto sub-chunk `[c_start..c_end)`.
fn slice_overrides_for_subchunk(
    overrides: &[(usize, Arc<Vec<f32>>)],
    c_start: usize,
    c_end: usize,
    hidden: usize,
) -> Vec<(usize, Arc<Vec<f32>>)> {
    if overrides.is_empty() || hidden == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (off, emb) in overrides {
        if emb.len() == hidden {
            if *off >= c_start && *off < c_end {
                out.push((*off - c_start, emb.clone()));
            }
        } else if emb.len() > hidden && emb.len().is_multiple_of(hidden) {
            let n_soft = emb.len() / hidden;
            let s0 = (*off).max(c_start);
            let s1 = (*off + n_soft).min(c_end);
            for pos in s0..s1 {
                let src_idx = pos - *off;
                out.push((pos - c_start, Arc::new(emb[src_idx * hidden..(src_idx + 1) * hidden].to_vec())));
            }
        }
    }
    out
}

impl NemoChonkBackend {
    fn forward_subchunked(&mut self, it: &ForwardItem, want_greedy: bool) -> Result<Vec<StepLogits>> {
        let total = it.tokens.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let terminal_mode = if !it.need_logits {
            HeadMode::None
        } else if want_greedy {
            HeadMode::LastGreedy
        } else {
            HeadMode::LastFull
        };
        if total <= PREFILL_SUBCHUNK {
            let (out, h0) = self.forward_item_core(it, terminal_mode)?;
            if !h0.is_empty() {
                let tail_start = it.start_pos + total - h0.len();
                self.record_mtp_hiddens(it.seq, tail_start, &h0);
            }
            return Ok(out);
        }

        let mut out = Vec::new();
        let mut c_start = 0usize;
        while c_start < total {
            let mut c_end = (c_start + PREFILL_SUBCHUNK).min(total);
            if c_end < total && total - c_end < MTP_TAIL_WARMUP && total > MTP_TAIL_WARMUP {
                let adjusted = total - MTP_TAIL_WARMUP;
                if adjusted > c_start {
                    c_end = adjusted;
                }
            }
            let is_last = c_end == total;
            let sub_mode = if is_last { terminal_mode } else { HeadMode::None };
            let sub_it = ForwardItem {
                seq: it.seq,
                tokens: it.tokens[c_start..c_end].to_vec(),
                start_pos: it.start_pos + c_start,
                block_table: it.block_table.clone(),
                need_logits: is_last && it.need_logits,
                embed_overrides: slice_overrides_for_subchunk(&it.embed_overrides, c_start, c_end, self.cfg.hidden),
            };
            let (mut rows, h0) = self.forward_item_core(&sub_it, sub_mode)?;
            if !h0.is_empty() {
                let sub_len = c_end - c_start;
                let tail_start = sub_it.start_pos + sub_len - h0.len();
                self.record_mtp_hiddens(it.seq, tail_start, &h0);
            }
            out.append(&mut rows);
            c_start = c_end;
        }
        Ok(out)
    }

    fn forward_item_core(&mut self, it: &ForwardItem, head_mode: HeadMode) -> Result<(Vec<StepLogits>, Vec<Vec<f32>>)> {
        let t_n = it.tokens.len();
        if t_n == 0 {
            return Ok((vec![], vec![]));
        }
        self.ensure_kv_allocated()?;
        for &tok in &it.tokens {
            if tok as usize >= self.cfg.vocab {
                bail!("token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        if it.start_pos == 0 {
            self.seq_states.remove(&it.seq);
            self.saved_gpu_states.remove(&it.seq);
            self.pending_verify.remove(&it.seq);
            self.mtp_hiddens.remove(&it.seq);
            self.mtp_states.remove(&it.seq);
        }
        self.ensure_seq_state(it.seq)?;
        let btable = self.ensure_block_table(it.seq, it.start_pos + t_n, &it.block_table)?;

        let h = self.cfg.hidden;
        let hu = h as u32;
        let m = t_n as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let hc_cnt = self.cfg.hc_count;
        let lat_dim = self.cfg.moe_latent_size.max(h);
        let max_red = t_n * lat_dim;
        let capture_mtp = self.mtp.is_some() && head_mode != HeadMode::None;

        let mut o_cells = Vec::with_capacity(world);
        let mut d_cells = Vec::with_capacity(world);
        let mut lat_cells = Vec::with_capacity(world);
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * lat_dim)?));
        }

        let mut seq_st_vec = self.seq_states.remove(&it.seq).unwrap();
        let barrier = std::sync::Barrier::new(world);

        type WorkerItemRes = (WorkerHeadOut, Vec<Vec<f32>>);
        let step_res: Result<Vec<WorkerItemRes>> = std::thread::scope(|sc| {
            let o_cells_ref = &o_cells;
            let d_cells_ref = &d_cells;
            let lat_cells_ref = &lat_cells;
            let barrier_ref = &barrier;
            let tp_events_ref = &*self.tp.events;
            let ctxs_ref = &self.tp.ctxs;
            let kernels_ref = &self.tp.kernels;
            let streams_ref = &self.tp.streams;
            let embd_ref = &self.token_embd;
            let layers_ref = &self.layers;
            let ones_hv_ref = &self.ones_head_v;
            let out_norm_ref = &self.output_norm;
            let out_w_ref = &self.output;
            let cfg_ref = &self.cfg;
            let hc_head_ref = &self.hc_head_read;
            let btable_ref = &btable;

            let handles: Vec<_> = self
                .kv_pools
                .iter_mut()
                .zip(self.dsa_idx_pools.iter_mut())
                .zip(seq_st_vec.iter_mut())
                .enumerate()
                .map(|(gi, ((kv_g, idx_g), st_g))| {
                    sc.spawn(move || -> Result<WorkerItemRes> {
                        unsafe {
                            let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
                        }
                        let k_g = &kernels_ref[gi];
                        let s_g = &streams_ref[gi];
                        let emb_g = &embd_ref[gi];
                        let layers_g = &layers_ref[gi];
                        let ones_hv = &ones_hv_ref[gi];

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
                        let zero_buf = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut act_norm: Option<CudaSlice<u8>> = None;
                        let mut act_scratch_a: Option<CudaSlice<u8>> = None;
                        let mut act_scratch_b: Option<CudaSlice<u8>> = None;
                        let mut shared_dsa_sels: SharedDsaSingle = Vec::new();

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
                            let normed_act =
                                if t_n == 1 { quantize_act_row(k_g, s_g, &mut act_norm, &normed, h)? } else { None };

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
                                    a_neg_exp_dev,
                                    dt_bias_dev,
                                    ssm_norm,
                                    wo,
                                } => {
                                    exec_gdp_tokens(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        ones_hv,
                                        &st_g.conv_ptr_devs[*linear_slot],
                                        &st_g.delta_ptr_devs[*linear_slot],
                                        false,
                                        *nh_sh,
                                        *num_hh,
                                        *head_k,
                                        *head_v,
                                        wqkv_gate,
                                        w_ab,
                                        conv_w.as_ref(),
                                        conv_b.as_ref(),
                                        a_neg_exp_dev,
                                        dt_bias_dev,
                                        ssm_norm.as_ref(),
                                        wo,
                                        &normed,
                                        normed_act,
                                        &mut act_scratch_a,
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
                                        normed_act,
                                        &mut act_scratch_a,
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
                                tp_events_ref,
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
                                &zero_buf,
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
                                    tp_events_ref,
                                    cfg_ref,
                                    &lw.ffn,
                                    &normed,
                                    sc_ref,
                                    d_part,
                                    lat_cells_ref,
                                    &mut acc,
                                    &mut recv,
                                    &zero_buf,
                                    &mut act_scratch_a,
                                    &mut act_scratch_b,
                                    barrier_ref,
                                    t_n,
                                )?;
                                all_reduce_coop(
                                    gi,
                                    world,
                                    k_g,
                                    s_g,
                                    tp_events_ref,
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
                                    &zero_buf,
                                    t_n * h,
                                )?;
                            }
                        }

                        st_g.pos = it.start_pos + t_n;

                        if head_mode == HeadMode::None {
                            s_g.synchronize()?;
                            return Ok((WorkerHeadOut::None, Vec::new()));
                        }

                        let mut captured_h0 = Vec::new();
                        let head_out = match head_mode {
                            HeadMode::None => unreachable!(),
                            HeadMode::AllFull | HeadMode::AllGreedy => {
                                wide_read_gpu(k_g, s_g, &streams, hc_head_ref, &mut read_buf, &mut tmp, t_n * h)?;
                                if gi == 0 && capture_mtp {
                                    let host_all = s_g.clone_dtoh(&read_buf)?;
                                    captured_h0 = (0..t_n).map(|ti| host_all[ti * h..(ti + 1) * h].to_vec()).collect();
                                }
                                k_g.rms_norm(&mut normed, &read_buf, &out_norm_ref[gi], cfg_ref.eps, m, hu)?;
                                let lm_act = if t_n == 1 && out_w_ref[gi].uses_dp4a() {
                                    quantize_act_row(k_g, s_g, &mut act_norm, &normed, h)?
                                } else {
                                    None
                                };
                                let mut logits = s_g.alloc_zeros::<f32>(t_n * vocab_sh)?;
                                out_w_ref[gi].matmul(k_g, &mut logits, &normed, lm_act, m)?;
                                if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                                    k_g.scale(&mut logits, cfg_ref.logit_scale, (t_n * vocab_sh) as u32)?;
                                }
                                if cfg_ref.final_softcap > 0.0 {
                                    k_g.softcap(&mut logits, cfg_ref.final_softcap, (t_n * vocab_sh) as u32)?;
                                }
                                if head_mode == HeadMode::AllGreedy {
                                    let mut best_ids = s_g.alloc_zeros::<u32>(t_n)?;
                                    k_g.argmax_rows(&mut best_ids, &logits, m, vocab_sh as u32)?;
                                    let lids = s_g.clone_dtoh(&best_ids)?;
                                    let mut best_vals = s_g.alloc_zeros::<f32>(t_n)?;
                                    for (ri, &lid) in lids.iter().enumerate() {
                                        let off = ri * vocab_sh + (lid as usize);
                                        s_g.memcpy_dtod(
                                            &logits.slice(off..off + 1),
                                            &mut best_vals.slice_mut(ri..ri + 1),
                                        )?;
                                    }
                                    let vals = s_g.clone_dtoh(&best_vals)?;
                                    WorkerHeadOut::GreedyShard(
                                        (0..t_n)
                                            .map(|ri| ((gi * vocab_sh + lids[ri] as usize) as u32, vals[ri]))
                                            .collect(),
                                    )
                                } else {
                                    let part = s_g.clone_dtoh(&logits)?;
                                    WorkerHeadOut::LogitShard { rows: t_n, data: part }
                                }
                            }
                            HeadMode::LastFull | HeadMode::LastGreedy => {
                                if gi == 0 && capture_mtp {
                                    let tail_n = t_n.min(MTP_TAIL_WARMUP);
                                    let tail_off = (t_n - tail_n) * h;
                                    let mut tail_buf = s_g.alloc_zeros::<f32>(tail_n * h)?;
                                    let mut tail_tmp = s_g.alloc_zeros::<f32>(tail_n * h)?;
                                    wide_read_range_gpu(
                                        k_g,
                                        s_g,
                                        &streams,
                                        hc_head_ref,
                                        &mut tail_buf,
                                        &mut tail_tmp,
                                        tail_off,
                                        tail_n * h,
                                    )?;
                                    let host_tail = s_g.clone_dtoh(&tail_buf)?;
                                    captured_h0 =
                                        (0..tail_n).map(|ti| host_tail[ti * h..(ti + 1) * h].to_vec()).collect();
                                }
                                let mut last_x = s_g.alloc_zeros::<f32>(h)?;
                                let mut last_tmp = s_g.alloc_zeros::<f32>(h)?;
                                wide_read_range_gpu(
                                    k_g,
                                    s_g,
                                    &streams,
                                    hc_head_ref,
                                    &mut last_x,
                                    &mut last_tmp,
                                    (t_n - 1) * h,
                                    h,
                                )?;
                                let mut last_n = s_g.alloc_zeros::<f32>(h)?;
                                k_g.rms_norm(&mut last_n, &last_x, &out_norm_ref[gi], cfg_ref.eps, 1, hu)?;
                                let lm_act = if out_w_ref[gi].uses_dp4a() {
                                    quantize_act_row(k_g, s_g, &mut act_norm, &last_n, h)?
                                } else {
                                    None
                                };
                                let mut logits = s_g.alloc_zeros::<f32>(vocab_sh)?;
                                out_w_ref[gi].matmul(k_g, &mut logits, &last_n, lm_act, 1)?;
                                if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                                    k_g.scale(&mut logits, cfg_ref.logit_scale, vocab_sh as u32)?;
                                }
                                if cfg_ref.final_softcap > 0.0 {
                                    k_g.softcap(&mut logits, cfg_ref.final_softcap, vocab_sh as u32)?;
                                }
                                if head_mode == HeadMode::LastGreedy {
                                    let mut best_id = s_g.alloc_zeros::<u32>(1)?;
                                    k_g.argmax_rows(&mut best_id, &logits, 1, vocab_sh as u32)?;
                                    let lid = s_g.clone_dtoh(&best_id)?[0] as usize;
                                    let mut best_val = s_g.alloc_zeros::<f32>(1)?;
                                    s_g.memcpy_dtod(&logits.slice(lid..lid + 1), &mut best_val)?;
                                    let val = s_g.clone_dtoh(&best_val)?[0];
                                    WorkerHeadOut::GreedyShard(vec![((gi * vocab_sh + lid) as u32, val)])
                                } else {
                                    let part = s_g.clone_dtoh(&logits)?;
                                    WorkerHeadOut::LogitShard { rows: 1, data: part }
                                }
                            }
                        };
                        Ok((head_out, captured_h0))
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
        let worker_outs = step_res?;
        if head_mode == HeadMode::None {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut shards = Vec::with_capacity(world);
        let mut h0_rows = Vec::new();
        for (gi, (sh, h_cap)) in worker_outs.into_iter().enumerate() {
            if gi == 0 {
                h0_rows = h_cap;
            }
            shards.push(sh);
        }
        Ok((assemble_head_outputs(head_mode, self.cfg.vocab, vocab_sh, shards), h0_rows))
    }

    /// Multi-sequence continuous-batching decode (`m = B` single-token decodes across all `W` GPUs):
    /// reads all dense, attention, router, shared-expert, and grouped active routed-expert weights ONCE!
    fn forward_batched_impl(&mut self, items: &[ForwardItem], head_mode: HeadMode) -> Result<Vec<StepLogits>> {
        self.ensure_kv_allocated()?;
        let b_n = items.len();
        let h = self.cfg.hidden;
        let hu = h as u32;
        let m = b_n as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let hc_cnt = self.cfg.hc_count;
        let lat_dim = self.cfg.moe_latent_size.max(h);
        let max_red = b_n * lat_dim;
        let n_lin = self.linear_conv_dims.len();
        let capture_mtp = self.mtp.is_some();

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
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * h)?));
            lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(b_n * lat_dim)?));
        }

        let barrier = std::sync::Barrier::new(world);
        type WorkerBatchRes = (WorkerHeadOut, Option<Vec<f32>>);
        let step_res: Result<Vec<WorkerBatchRes>> = std::thread::scope(|sc| {
            let o_cells_ref = &o_cells;
            let d_cells_ref = &d_cells;
            let lat_cells_ref = &lat_cells;
            let barrier_ref = &barrier;
            let tp_events_ref = &*self.tp.events;
            let ctxs_ref = &self.tp.ctxs;
            let kernels_ref = &self.tp.kernels;
            let streams_ref = &self.tp.streams;
            let embd_ref = &self.token_embd;
            let layers_ref = &self.layers;
            let ones_hv_ref = &self.ones_head_v;
            let out_norm_ref = &self.output_norm;
            let out_w_ref = &self.output;
            let cfg_ref = &self.cfg;
            let hc_head_ref = &self.hc_head_read;
            let toks_ref = &tokens;
            let pos_ref = &positions;
            let bt_ref = &btables;

            let handles: Vec<_> = self
                .kv_pools
                .iter_mut()
                .zip(self.dsa_idx_pools.iter_mut())
                .zip(per_gpu_states.iter_mut())
                .enumerate()
                .map(|(gi, ((kv_g, idx_g), sts_g))| {
                    sc.spawn(move || -> Result<WorkerBatchRes> {
                        unsafe {
                            let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
                        }
                        let k_g = &kernels_ref[gi];
                        let s_g = &streams_ref[gi];
                        let emb_g = &embd_ref[gi];
                        let layers_g = &layers_ref[gi];
                        let ones_hv = &ones_hv_ref[gi];

                        let mut batch_conv_ptrs: Vec<CudaSlice<u64>> = Vec::with_capacity(n_lin);
                        let mut batch_delta_ptrs: Vec<CudaSlice<u64>> = Vec::with_capacity(n_lin);
                        for sl in 0..n_lin {
                            let cps: Vec<u64> = sts_g.iter().map(|st| dev_addr_f32(s_g, &st.conv_states[sl])).collect();
                            let dps: Vec<u64> =
                                sts_g.iter().map(|st| dev_addr_f32(s_g, &st.delta_states[sl])).collect();
                            batch_conv_ptrs.push(s_g.clone_htod(&cps)?);
                            batch_delta_ptrs.push(s_g.clone_htod(&dps)?);
                        }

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
                        let zero_buf = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut act_scratch_a: Option<CudaSlice<u8>> = None;
                        let mut act_scratch_b: Option<CudaSlice<u8>> = None;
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
                                    a_neg_exp_dev,
                                    dt_bias_dev,
                                    ssm_norm,
                                    wo,
                                } => {
                                    exec_gdp_tokens(
                                        k_g,
                                        s_g,
                                        cfg_ref,
                                        ones_hv,
                                        &batch_conv_ptrs[*linear_slot],
                                        &batch_delta_ptrs[*linear_slot],
                                        true,
                                        *nh_sh,
                                        *num_hh,
                                        *head_k,
                                        *head_v,
                                        wqkv_gate,
                                        w_ab,
                                        conv_w.as_ref(),
                                        conv_b.as_ref(),
                                        a_neg_exp_dev,
                                        dt_bias_dev,
                                        ssm_norm.as_ref(),
                                        wo,
                                        &normed,
                                        None,
                                        &mut act_scratch_a,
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
                                tp_events_ref,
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
                                &zero_buf,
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
                                    tp_events_ref,
                                    cfg_ref,
                                    &lw.ffn,
                                    &normed,
                                    sc_ref,
                                    d_part,
                                    lat_cells_ref,
                                    &mut acc,
                                    &mut recv,
                                    &zero_buf,
                                    &mut act_scratch_a,
                                    &mut act_scratch_b,
                                    barrier_ref,
                                    b_n,
                                )?;
                                all_reduce_coop(
                                    gi,
                                    world,
                                    k_g,
                                    s_g,
                                    tp_events_ref,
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
                                    &zero_buf,
                                    b_n * h,
                                )?;
                            }
                        }

                        for (bi, st) in sts_g.iter_mut().enumerate() {
                            st.pos = pos_ref[bi] + 1;
                        }
                        wide_read_gpu(k_g, s_g, &streams, hc_head_ref, &mut read_buf, &mut tmp, b_n * h)?;
                        let h0_host = if gi == 0 && capture_mtp { Some(s_g.clone_dtoh(&read_buf)?) } else { None };

                        k_g.rms_norm(&mut normed, &read_buf, &out_norm_ref[gi], cfg_ref.eps, m, hu)?;
                        let mut logits = s_g.alloc_zeros::<f32>(b_n * vocab_sh)?;
                        out_w_ref[gi].matmul(k_g, &mut logits, &normed, None, m)?;
                        if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                            k_g.scale(&mut logits, cfg_ref.logit_scale, (b_n * vocab_sh) as u32)?;
                        }
                        if cfg_ref.final_softcap > 0.0 {
                            k_g.softcap(&mut logits, cfg_ref.final_softcap, (b_n * vocab_sh) as u32)?;
                        }
                        let head_out = if head_mode == HeadMode::AllGreedy {
                            let mut best_ids = s_g.alloc_zeros::<u32>(b_n)?;
                            k_g.argmax_rows(&mut best_ids, &logits, m, vocab_sh as u32)?;
                            let lids = s_g.clone_dtoh(&best_ids)?;
                            let mut best_vals = s_g.alloc_zeros::<f32>(b_n)?;
                            for (bi, &lid) in lids.iter().enumerate() {
                                let off = bi * vocab_sh + (lid as usize);
                                s_g.memcpy_dtod(&logits.slice(off..off + 1), &mut best_vals.slice_mut(bi..bi + 1))?;
                            }
                            let vals = s_g.clone_dtoh(&best_vals)?;
                            WorkerHeadOut::GreedyShard(
                                (0..b_n).map(|bi| ((gi * vocab_sh + lids[bi] as usize) as u32, vals[bi])).collect(),
                            )
                        } else {
                            let part = s_g.clone_dtoh(&logits)?;
                            WorkerHeadOut::LogitShard { rows: b_n, data: part }
                        };
                        Ok((head_out, h0_host))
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

        let worker_outs = step_res?;
        let mut shards = Vec::with_capacity(world);
        for (gi, (sh, h0_opt)) in worker_outs.into_iter().enumerate() {
            if gi == 0 {
                if let Some(host_x0) = h0_opt {
                    for (bi, it) in items.iter().enumerate() {
                        self.record_mtp_hiddens(
                            it.seq,
                            positions[bi],
                            std::slice::from_ref(&host_x0[bi * h..(bi + 1) * h].to_vec()),
                        );
                    }
                }
            }
            shards.push(sh);
        }
        Ok(assemble_head_outputs(head_mode, self.cfg.vocab, vocab_sh, shards))
    }

    fn run_mtp_pass(
        &mut self,
        btable: &[u32],
        kv_pos0: usize,
        tok_in: &[u32],
        h_in: Option<&[f32]>,
        prev_gpu_h: Option<&[CudaSlice<f32>]>,
    ) -> Result<(u32, Vec<CudaSlice<f32>>)> {
        let t_n = tok_in.len();
        let m = t_n as u32;
        let h = self.cfg.hidden;
        let hu = h as u32;
        let world = self.world;
        let vocab_sh = self.vocab_sh;
        let nqh_sh = self.cfg.n_q_heads / world;
        let hd = self.cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let lat_dim = self.cfg.moe_latent_size.max(h);
        let max_red = t_n * lat_dim;

        let mtp = self.mtp.as_mut().unwrap();
        let mut o_cells = Vec::with_capacity(world);
        let mut d_cells = Vec::with_capacity(world);
        let mut lat_cells = Vec::with_capacity(world);
        for gi in 0..world {
            let s = &self.tp.streams[gi];
            o_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            d_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * h)?));
            lat_cells.push(SyncCell::new(s.alloc_zeros::<f32>(t_n * lat_dim)?));
        }

        let barrier = std::sync::Barrier::new(world);
        type MtpWorkerRes = (CudaSlice<f32>, u32, f32);
        let outs: Vec<MtpWorkerRes> = std::thread::scope(|sc| -> Result<Vec<MtpWorkerRes>> {
            let o_ref = &o_cells;
            let d_ref = &d_cells;
            let lat_ref = &lat_cells;
            let bar_ref = &barrier;
            let tp_events_ref = &*self.tp.events;
            let ctxs_ref = &self.tp.ctxs;
            let kernels_ref = &self.tp.kernels;
            let streams_ref = &self.tp.streams;
            let embd_ref = &self.token_embd;
            let out_w_ref = &self.output;
            let cfg_ref = &self.cfg;
            let en_ref = &mtp.enorm;
            let hn_ref = &mtp.hnorm;
            let ehp_ref = &mtp.eh_proj;
            let an_ref = &mtp.attn_norm;
            let wq_ref = &mtp.attn_wq;
            let wk_ref = &mtp.attn_wk;
            let wv_ref = &mtp.attn_wv;
            let wo_ref = &mtp.attn_wo;
            let fn_ref = &mtp.ffn_norm;
            let ffn_ref = &mtp.ffn;
            let shn_ref = &mtp.shared_head_norm;

            let handles: Vec<_> = mtp
                .kv_pools
                .iter_mut()
                .enumerate()
                .map(|(gi, kv_g)| {
                    sc.spawn(move || -> Result<MtpWorkerRes> {
                        unsafe {
                            let _ = cu::cuCtxSetCurrent(ctxs_ref[gi].cu_ctx());
                        }
                        let k_g = &kernels_ref[gi];
                        let s_g = &streams_ref[gi];

                        let ids_dev = s_g.clone_htod(tok_in)?;
                        let mut e_buf = s_g.alloc_zeros::<f32>(t_n * h)?;
                        embd_ref[gi].gather(k_g, &mut e_buf, &ids_dev, m)?;
                        if let Some(en) = &en_ref[gi] {
                            k_g.rms_norm_inplace(&mut e_buf, en, cfg_ref.eps, m, hu)?;
                        }
                        let mut h_buf = if let Some(host_h) = h_in {
                            s_g.clone_htod(host_h)?
                        } else if let Some(gpu_hs) = prev_gpu_h {
                            let mut cp = s_g.alloc_zeros::<f32>(t_n * h)?;
                            s_g.memcpy_dtod(&gpu_hs[gi].slice(0..t_n * h), &mut cp)?;
                            cp
                        } else {
                            bail!("MTP pass missing hidden input");
                        };
                        if let Some(hn) = &hn_ref[gi] {
                            k_g.rms_norm_inplace(&mut h_buf, hn, cfg_ref.eps, m, hu)?;
                        }
                        let mut fused = s_g.alloc_zeros::<f32>(t_n * 2 * h)?;
                        for ti in 0..t_n {
                            s_g.memcpy_dtod(
                                &e_buf.slice(ti * h..(ti + 1) * h),
                                &mut fused.slice_mut(ti * 2 * h..ti * 2 * h + h),
                            )?;
                            s_g.memcpy_dtod(
                                &h_buf.slice(ti * h..(ti + 1) * h),
                                &mut fused.slice_mut(ti * 2 * h + h..(ti + 1) * 2 * h),
                            )?;
                        }

                        let mut act_a: Option<CudaSlice<u8>> = None;
                        let mut act_b: Option<CudaSlice<u8>> = None;
                        let fused_act = if t_n == 1 && ehp_ref[gi].uses_dp4a() {
                            quantize_act_row(k_g, s_g, &mut act_a, &fused, 2 * h)?
                        } else {
                            None
                        };
                        let mut x = s_g.alloc_zeros::<f32>(t_n * h)?;
                        ehp_ref[gi].matmul(k_g, &mut x, &fused, fused_act, m)?;

                        let mut normed = s_g.alloc_zeros::<f32>(t_n * h)?;
                        k_g.rms_norm(&mut normed, &x, &an_ref[gi], cfg_ref.eps, m, hu)?;
                        let attn_act =
                            if t_n == 1 { quantize_act_row(k_g, s_g, &mut act_a, &normed, h)? } else { None };

                        let mut q = s_g.alloc_zeros::<f32>(t_n * nqh_sh * hd)?;
                        let mut kb = s_g.alloc_zeros::<f32>(t_n * hd)?;
                        let mut vb = s_g.alloc_zeros::<f32>(t_n * hd)?;
                        wq_ref[gi].matmul(k_g, &mut q, &normed, attn_act, m)?;
                        wk_ref[gi].matmul(k_g, &mut kb, &normed, attn_act, m)?;
                        wv_ref[gi].matmul(k_g, &mut vb, &normed, attn_act, m)?;

                        let slots = kv_g.build_slots(btable, kv_pos0, t_n)?;
                        let slots_dev = s_g.clone_htod(&slots)?;
                        let bt_dev = s_g.clone_htod(btable)?;
                        kv_g.write_layer(k_g, 0, &kb, &vb, &slots_dev, m)?;

                        let mut attn = s_g.alloc_zeros::<f32>(t_n * nqh_sh * hd)?;
                        k_g.paged_attn_prefill(
                            &mut attn,
                            &q,
                            &kv_g.k_pools[0],
                            &kv_g.v_pools[0],
                            &bt_dev,
                            kv_pos0 as u32,
                            m,
                            kv_g.block_size as u32,
                            nqh_sh as u32,
                            1,
                            hd as u32,
                            scale,
                            0,
                            0.0,
                            kv_g.dtype.code(),
                        )?;
                        let wo_act = if t_n == 1 && wo_ref[gi].uses_dp4a() {
                            quantize_act_row(k_g, s_g, &mut act_a, &attn, nqh_sh * hd)?
                        } else {
                            None
                        };
                        let o_part = unsafe { &mut *o_ref[gi].get() };
                        wo_ref[gi].matmul(k_g, o_part, &attn, wo_act, m)?;

                        let mut acc = s_g.alloc_zeros::<f32>(max_red)?;
                        let mut recv = s_g.alloc_zeros::<f32>(max_red)?;
                        let zero_buf = s_g.alloc_zeros::<f32>(max_red)?;
                        all_reduce_coop(
                            gi,
                            world,
                            k_g,
                            s_g,
                            tp_events_ref,
                            o_ref,
                            &mut acc,
                            &mut recv,
                            (t_n * h) as u32,
                            bar_ref,
                        )?;
                        {
                            let o_red = unsafe { &*o_ref[gi].get() };
                            k_g.add_assign(&mut x, o_red, (t_n * h) as u32)?;
                        }

                        let mut sc_buf = s_g.alloc_zeros::<f32>(t_n * h)?;
                        let has_sc = if let NcFfn::Moe { pre_exp_norm: Some(pn), .. } = &ffn_ref[gi] {
                            k_g.rms_norm(&mut sc_buf, &x, pn, cfg_ref.eps, m, hu)?;
                            true
                        } else {
                            false
                        };
                        k_g.rms_norm(&mut normed, &x, &fn_ref[gi], cfg_ref.eps, m, hu)?;
                        let sc_in = if has_sc { &sc_buf } else { &normed };
                        let d_part = unsafe { &mut *d_ref[gi].get() };
                        exec_ffn_shard(
                            gi,
                            world,
                            k_g,
                            s_g,
                            tp_events_ref,
                            cfg_ref,
                            &ffn_ref[gi],
                            &normed,
                            sc_in,
                            d_part,
                            lat_ref,
                            &mut acc,
                            &mut recv,
                            &zero_buf,
                            &mut act_a,
                            &mut act_b,
                            bar_ref,
                            t_n,
                        )?;
                        all_reduce_coop(
                            gi,
                            world,
                            k_g,
                            s_g,
                            tp_events_ref,
                            d_ref,
                            &mut acc,
                            &mut recv,
                            (t_n * h) as u32,
                            bar_ref,
                        )?;
                        {
                            let d_red = unsafe { &*d_ref[gi].get() };
                            k_g.add_assign(&mut x, d_red, (t_n * h) as u32)?;
                        }

                        let last_x = if t_n == 1 {
                            x
                        } else {
                            let mut lx = s_g.alloc_zeros::<f32>(h)?;
                            s_g.memcpy_dtod(&x.slice((t_n - 1) * h..t_n * h), &mut lx)?;
                            lx
                        };
                        let mut head_n = s_g.alloc_zeros::<f32>(h)?;
                        k_g.rms_norm(&mut head_n, &last_x, &shn_ref[gi], cfg_ref.eps, 1, hu)?;
                        let lm_act = if out_w_ref[gi].uses_dp4a() {
                            quantize_act_row(k_g, s_g, &mut act_a, &head_n, h)?
                        } else {
                            None
                        };
                        let mut logits = s_g.alloc_zeros::<f32>(vocab_sh)?;
                        out_w_ref[gi].matmul(k_g, &mut logits, &head_n, lm_act, 1)?;
                        if (cfg_ref.logit_scale - 1.0).abs() > f32::EPSILON {
                            k_g.scale(&mut logits, cfg_ref.logit_scale, vocab_sh as u32)?;
                        }
                        if cfg_ref.final_softcap > 0.0 {
                            k_g.softcap(&mut logits, cfg_ref.final_softcap, vocab_sh as u32)?;
                        }
                        let mut best_id = s_g.alloc_zeros::<u32>(1)?;
                        k_g.argmax_rows(&mut best_id, &logits, 1, vocab_sh as u32)?;
                        let lid = s_g.clone_dtoh(&best_id)?[0] as usize;
                        let mut best_val = s_g.alloc_zeros::<f32>(1)?;
                        s_g.memcpy_dtod(&logits.slice(lid..lid + 1), &mut best_val)?;
                        let val = s_g.clone_dtoh(&best_val)?[0];
                        Ok((last_x, (gi * vocab_sh + lid) as u32, val))
                    })
                })
                .collect();

            let mut res = Vec::with_capacity(world);
            for hdl in handles {
                res.push(hdl.join().map_err(|_| anyhow!("MTP worker panicked"))??);
            }
            Ok(res)
        })?;

        let mut best_tok = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        let mut next_h = Vec::with_capacity(world);
        for (lx, gid, val) in outs {
            if val.total_cmp(&best_val).is_gt() {
                best_val = val;
                best_tok = gid;
            }
            next_h.push(lx);
        }
        Ok((best_tok, next_h))
    }
}

impl Backend for NemoChonkBackend {
    fn info(&self) -> BackendInfo {
        let (num_kv_blocks, block_size) = if let Some(p0) = self.kv_pools.first() {
            (p0.num_blocks, p0.block_size)
        } else {
            (4096, self.kv_block_size)
        };
        BackendInfo { num_kv_blocks, block_size, vocab: self.cfg.vocab, max_context: self.cfg.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if all_single_decode {
            return self
                .forward_batched_impl(items, HeadMode::AllFull)?
                .into_iter()
                .map(|s| match s {
                    StepLogits::Full(r) => Ok(r),
                    StepLogits::GreedyToken(_) => bail!("unexpected GreedyToken in forward()"),
                })
                .collect();
        }
        let mut out = Vec::new();
        for it in items {
            for s in self.forward_subchunked(it, false)? {
                if let StepLogits::Full(r) = s {
                    out.push(r);
                }
            }
        }
        Ok(out)
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let all_single_decode = items.len() > 1
            && items
                .iter()
                .all(|it| it.tokens.len() == 1 && it.start_pos > 0 && it.need_logits && it.embed_overrides.is_empty());
        if all_single_decode {
            let all_greedy = fast_greedy.len() == items.len() && fast_greedy.iter().all(|&g| g);
            let mode = if all_greedy { HeadMode::AllGreedy } else { HeadMode::AllFull };
            return self.forward_batched_impl(items, mode);
        }
        let mut out = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            let want_greedy = fast_greedy.get(idx).copied().unwrap_or(false);
            let mut rows = self.forward_subchunked(it, want_greedy)?;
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
        if depth == 0 || tokens.len() < 2 || self.mtp.is_none() {
            return Ok(vec![]);
        }
        let target_pos = tokens.len() - 1; // index of newest committed token; needs main hidden at `target_pos - 1`
        let h = self.cfg.hidden;

        let (mtp_blocks, block_size) = {
            let mtp = self.mtp.as_ref().unwrap();
            (mtp.kv_pools[0].num_blocks, mtp.kv_pools[0].block_size)
        };
        let blocks_per_slot = (mtp_blocks / MTP_SEQ_SLOTS).max(4);
        let slot_cap = blocks_per_slot * block_size;

        self.mtp_states.entry(seq).or_insert_with(|| {
            let slot = (seq as usize) % MTP_SEQ_SLOTS;
            let b0 = (slot * blocks_per_slot) as u32;
            let btable: Vec<u32> = (b0..b0 + blocks_per_slot as u32).collect();
            MtpSeqState { btable, kv_len: 0, next_pos: 0 }
        });

        let (sync_toks, sync_h_flat, is_cold_long_prompt, btable_snapshot, kv_pos0) = {
            let Some(q) = self.mtp_hiddens.get_mut(&seq) else {
                return Ok(vec![]);
            };
            if q.last().is_none_or(|(p, _)| *p + 1 != target_pos) {
                return Ok(vec![]);
            }
            let st = self.mtp_states.get_mut(&seq).unwrap();
            let start_idx = q.iter().position(|(p, _)| *p >= st.next_pos).unwrap_or(q.len() - 1);
            let slice = &q[start_idx..];
            let m_sync = slice.len();
            if st.kv_len + m_sync + depth + 4 > slot_cap && st.kv_len >= (blocks_per_slot / 2) * block_size {
                let half_blks = blocks_per_slot / 2;
                st.btable.rotate_left(half_blks);
                st.kv_len -= half_blks * block_size;
            }
            let mut s_toks = Vec::with_capacity(m_sync);
            let mut s_h = Vec::with_capacity(m_sync * h);
            for (p, hv) in slice {
                if *p + 1 >= tokens.len() || hv.len() != h {
                    return Ok(vec![]);
                }
                s_toks.push(tokens[*p + 1]);
                s_h.extend_from_slice(hv);
            }
            let kv0 = st.kv_len;
            let was_empty = st.kv_len == 0;
            st.kv_len += m_sync;
            st.next_pos = target_pos;
            q.clear();
            let cold = was_empty && tokens.len() > MTP_TAIL_WARMUP && st.kv_len < 4;
            (s_toks, s_h, cold, st.btable.clone(), kv0)
        };

        let (first_tok, mut cur_h_gpu) =
            self.run_mtp_pass(&btable_snapshot, kv_pos0, &sync_toks, Some(&sync_h_flat), None)?;
        if is_cold_long_prompt {
            // Warmed 1 step into MTP KV; wait until >= 4 contextual tokens are populated before drafting.
            return Ok(vec![]);
        }

        let mut drafted = Vec::with_capacity(depth);
        drafted.push(first_tok);
        let mut cur_tok = first_tok;
        let base_kv_after_sync = kv_pos0 + sync_toks.len();

        for step_idx in 1..depth {
            let (next_tok, next_h_gpu) = self.run_mtp_pass(
                &btable_snapshot,
                base_kv_after_sync + (step_idx - 1),
                &[cur_tok],
                None,
                Some(&cur_h_gpu),
            )?;
            cur_tok = next_tok;
            cur_h_gpu = next_h_gpu;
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
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        self.ensure_kv_allocated()?;
        self.ensure_seq_state(seq)?;
        self.save_seq_gpu_snapshot(seq)?;
        let it = ForwardItem {
            seq,
            tokens: tokens.to_vec(),
            start_pos,
            block_table: block_table.to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let (step_out, hiddens_0) = self.forward_item_core(&it, HeadMode::AllFull)?;
        let rows: Vec<Vec<f32>> = step_out
            .into_iter()
            .map(|s| match s {
                StepLogits::Full(r) => Ok(r),
                StepLogits::GreedyToken(_) => bail!("unexpected GreedyToken in verify_draft()"),
            })
            .collect::<Result<_>>()?;
        self.pending_verify.insert(
            seq,
            PendingVerify { start_pos, tokens: tokens.to_vec(), block_table: block_table.to_vec(), hiddens_0 },
        );
        Ok(rows)
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let Some(pv) = self.pending_verify.remove(&seq) else {
            return;
        };
        let full_end = pv.start_pos + pv.tokens.len();
        if new_computed_len == full_end {
            // All K draft tokens matched + bonus token sampled: GDP state is ALREADY at `full_end`!
            self.record_mtp_hiddens(seq, pv.start_pos, &pv.hiddens_0);
            return;
        }

        // Restore GPU-resident pre-verification GDP snapshot at `pv.start_pos` via fast D2D copy.
        if let (Some(per_gpu), Some(snaps)) = (self.seq_states.get_mut(&seq), self.saved_gpu_states.get(&seq)) {
            for (gi, (st, snap)) in per_gpu.iter_mut().zip(snaps.iter()).enumerate() {
                let s = &self.tp.streams[gi];
                st.pos = snap.pos;
                for (dst, src) in st.conv_states.iter_mut().zip(snap.conv_states.iter()) {
                    let _ = s.memcpy_dtod(src, dst);
                }
                for (dst, src) in st.delta_states.iter_mut().zip(snap.delta_states.iter()) {
                    let _ = s.memcpy_dtod(src, dst);
                }
            }
        }

        if new_computed_len > pv.start_pos {
            let n_keep = (new_computed_len - pv.start_pos).min(pv.tokens.len());
            if n_keep > 0 {
                let replay_it = ForwardItem {
                    seq,
                    tokens: pv.tokens[..n_keep].to_vec(),
                    start_pos: pv.start_pos,
                    block_table: pv.block_table,
                    need_logits: false,
                    embed_overrides: vec![],
                };
                let _ = self.forward_item_core(&replay_it, HeadMode::None);
                if pv.hiddens_0.len() >= n_keep {
                    self.record_mtp_hiddens(seq, pv.start_pos, &pv.hiddens_0[..n_keep]);
                }
            }
        }
    }

    fn release(&mut self, seq: SeqId) {
        self.seq_states.remove(&seq);
        self.saved_gpu_states.remove(&seq);
        self.pending_verify.remove(&seq);
        self.fallback_tables.remove(&seq);
        self.mtp_hiddens.remove(&seq);
        self.mtp_states.remove(&seq);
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

    #[test]
    fn subchunk_override_slicing_and_greedy_merge() {
        let ov = vec![
            (10usize, Arc::new(vec![1.0f32; 4])),
            (1023usize, Arc::new(vec![2.0f32; 4])),
            (1024usize, Arc::new(vec![3.0f32; 8])),
        ];
        let c0 = slice_overrides_for_subchunk(&ov, 0, 1024, 4);
        assert_eq!(c0.len(), 2);
        assert_eq!(c0[0].0, 10);
        assert_eq!(c0[1].0, 1023);
        let c1 = slice_overrides_for_subchunk(&ov, 1024, 2048, 4);
        assert_eq!(c1.len(), 2);
        assert_eq!(c1[0].0, 0);
        assert_eq!(c1[1].0, 1);

        let merged = assemble_head_outputs(
            HeadMode::AllGreedy,
            32,
            16,
            vec![
                WorkerHeadOut::GreedyShard(vec![(3, 1.5), (12, 9.0)]),
                WorkerHeadOut::GreedyShard(vec![(21, 4.2), (18, 8.9)]),
            ],
        );
        assert!(matches!(merged[0], StepLogits::GreedyToken(21)));
        assert!(matches!(merged[1], StepLogits::GreedyToken(12)));
    }
}
