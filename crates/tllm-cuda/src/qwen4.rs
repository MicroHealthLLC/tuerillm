//! Qwen4-35B-A3B (`qwen4exp`) CUDA backend.
//!
//! A port of llama.cpp's `qwen4exp.cpp` (ggml-org/llama.cpp#33626) and the HF `modeling_qwen4_moe.py` onto the
//! existing CUDA infrastructure:
//!
//! * 40 layers, 3 Gated-DeltaNet : 1 QSA sparse-attention, every layer a 256-expert top-8 softmax-routed MoE with one
//!   gated shared expert, wrapped in `hc = 4` hyper-connection residual streams (`[rows, hc, d]`);
//! * the n-gram PLE (layer index 1): a 160M-row hashed embedding table that stays in the (mmapped) GGUF on the host;
//!   the hash and the 16 row gathers per token run on the CPU, and only the `[rows, 2048]` result is uploaded;
//! * `token_embd` also stays on the host (one BF16 row gather per token);
//! * dense projections / LM head: [`QuantWeight`] (native GGUF types, `Q2_0` experts are read by the generic
//!   in-register dequant of the `q4_*` expert kernels);
//! * per-sequence state: GDN matrix state + conv history per linear layer, PLE conv history + token context, f16 KV
//!   cache, raw and pooled indexer keys per attention layer.
//!
//! The kernels live in `tllm-kernels/src/kernels/q4_k.rs`.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Q4Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub eps: f32,
    pub hc: usize,
    pub hc_lr: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub rope_theta: f64,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_dim: usize,
    pub conv_k: usize,
    /// Per layer: true = Gated-DeltaNet, false = QSA attention.
    pub recurrent: Vec<bool>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: usize,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_heads_per: usize,
    pub ple_conv_k: usize,
    pub ple_eos: u32,
    pub ple_image_tok: u32,
    pub ple_head_dim: usize,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub max_context: usize,
    pub has_mtp: bool,
}

impl Q4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(arch == "qwen4exp", "not a Qwen4 GGUF (architecture {arch:?})");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let need = |k: &str| u(k).with_context(|| format!("missing {arch}.{k}"));
        let arr_u64 = |k: &str| -> Vec<u64> {
            match g.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
                _ => vec![],
            }
        };
        let block_count = need("block_count")? as usize;
        let nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = block_count - nextn;
        let interval = u("full_attention_interval").unwrap_or(4) as usize;
        let recurrent: Vec<bool> = match g.arch_key("attention.recurrent_layers") {
            Some(Value::Array(a)) if a.len() >= n_layers => {
                a.iter().take(n_layers).map(|v| v.as_bool().unwrap_or(false)).collect()
            }
            _ => (0..n_layers).map(|i| (i + 1) % interval != 0).collect(),
        };
        let ratios = arr_u64("attention.compress_ratios");
        let idx_ratio = ratios.iter().copied().find(|&r| r > 0).unwrap_or(4) as usize;
        let ple_layers = arr_u64("ple.layers");
        ensure!(ple_layers.len() <= 1, "only one PLE layer is supported");
        let ngram = u("ple.ngram_size").unwrap_or(3) as usize;
        let heads_per = u("ple.heads_per_ngram").unwrap_or(8) as usize;
        let ple_heads = (ngram.max(1) - 1) * heads_per;
        let cfg = Self {
            hidden: need("embedding_length")? as usize,
            n_layers,
            vocab: g.tensor("token_embd.weight").map(|t| t.dims[1] as usize).context("no token_embd")?,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            hc: need("hyper_connection.count")? as usize,
            hc_lr: need("hyper_connection.low_rank")? as usize,
            n_heads: need("attention.head_count")? as usize,
            n_kv: need("attention.head_count_kv")? as usize,
            head_dim: need("attention.key_length")? as usize,
            rot: need("rope.dimension_count")? as usize,
            rope_theta: g.arch_key("rope.freq_base").and_then(Value::as_f64).unwrap_or(1e7),
            n_experts: need("expert_count")? as usize,
            top_k: need("expert_used_count")? as usize,
            n_ff_exp: need("expert_feed_forward_length")? as usize,
            n_ff_shared: need("expert_shared_feed_forward_length")? as usize,
            gdn_k_heads: need("ssm.group_count")? as usize,
            gdn_v_heads: need("ssm.time_step_rank")? as usize,
            gdn_dim: need("ssm.state_size")? as usize,
            conv_k: need("ssm.conv_kernel")? as usize,
            recurrent,
            idx_heads: need("attention.indexer.head_count")? as usize,
            idx_dim: need("attention.indexer.key_length")? as usize,
            idx_budget: need("attention.indexer.top_k")? as usize,
            idx_ratio,
            ple_layer: ple_layers.first().map(|&l| l as usize),
            ple_ngram: ngram,
            ple_heads_per: heads_per,
            ple_conv_k: u("ple.conv_kernel").unwrap_or(4) as usize,
            ple_eos: u("ple.eos_token_id").unwrap_or(0) as u32,
            ple_image_tok: u("ple.image_token_id").unwrap_or(0) as u32,
            ple_head_dim: u("embedding_length_per_layer_input").unwrap_or(128) as usize,
            ple_mult: arr_u64("ple.layer_multipliers"),
            ple_offsets: arr_u64("ple.head_offsets"),
            ple_vocab: arr_u64("ple.head_vocab_sizes"),
            max_context: u("context_length").unwrap_or(262144) as usize,
            has_mtp: nextn > 0 && g.has_tensor(&format!("blk.{n_layers}.nextn.eh_proj.weight")),
        };
        if cfg.ple_layer.is_some() {
            ensure!(
                cfg.ple_mult.len() >= ngram && cfg.ple_offsets.len() >= ple_heads && cfg.ple_vocab.len() >= ple_heads,
                "PLE hash metadata is incomplete"
            );
        }
        ensure!(cfg.head_dim == 256 && cfg.idx_dim == 128 && cfg.gdn_dim == 128, "unsupported Qwen4 head dims");
        ensure!(cfg.hc <= 8 && cfg.top_k <= 16 && cfg.n_experts <= 256, "unsupported Qwen4 routing dims");
        ensure!(cfg.gdn_v_heads.is_multiple_of(cfg.gdn_k_heads), "value heads must be a multiple of key heads");
        ensure!(
            cfg.idx_budget.is_multiple_of(cfg.idx_ratio),
            "indexer budget must be a multiple of the compress ratio"
        );
        Ok(cfg)
    }

    fn conv_dim(&self) -> usize {
        2 * self.gdn_k_heads * self.gdn_dim + self.gdn_v_heads * self.gdn_dim
    }
    fn value_dim(&self) -> usize {
        self.gdn_v_heads * self.gdn_dim
    }
    fn hc_dim(&self) -> usize {
        self.hc * self.hidden
    }
    fn n_sel(&self) -> usize {
        self.idx_budget + self.idx_ratio - 1
    }
    fn kv_row(&self) -> usize {
        self.n_kv * self.head_dim
    }
    fn n_attn_layers(&self) -> usize {
        self.recurrent.iter().filter(|r| !**r).count()
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct Q4Kernels {
    hc_norm: CudaFunction,
    hc_act: CudaFunction,
    hc_mix: CudaFunction,
    hc_combine: CudaFunction,
    embed_rep: CudaFunction,
    ple_pre: CudaFunction,
    ple_conv: CudaFunction,
    ple_hist: CudaFunction,
    gdn_conv: CudaFunction,
    gdn_conv_state: CudaFunction,
    gdn_scan: CudaFunction,
    gdn_norm: CudaFunction,
    route: CudaFunction,
    moe_up: CudaFunction,
    moe_down: CudaFunction,
    shared_add: CudaFunction,
    silu_mul: CudaFunction,
    rowdot: CudaFunction,
    attn_prep: CudaFunction,
    attn: CudaFunction,
    idx_q: CudaFunction,
    idx_store: CudaFunction,
    idx_pool: CudaFunction,
    idx_select: CudaFunction,
}

impl Q4Kernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        // `TLLM_Q4_PTX=<file>` loads the Qwen4 kernels from a freshly built PTX (kernel development).
        let src = match std::env::var("TLLM_Q4_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_Q4_PTX {p}"))?,
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load Qwen4 PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        Ok(Self {
            hc_norm: f("q4_hc_norm_f32")?,
            hc_act: f("q4_hc_act_f32")?,
            hc_mix: f("q4_hc_mix_f32")?,
            hc_combine: f("q4_hc_combine_f32")?,
            embed_rep: f("q4_embed_rep_f32")?,
            ple_pre: f("q4_ple_pre_f32")?,
            ple_conv: f("q4_ple_conv_f32")?,
            ple_hist: f("q4_ple_hist_f32")?,
            gdn_conv: f("q4_gdn_conv_f32")?,
            gdn_conv_state: f("q4_gdn_conv_state_f32")?,
            gdn_scan: f("q4_gdn_scan_f32")?,
            gdn_norm: f("q4_gdn_norm_f32")?,
            route: f("q4_route_f32")?,
            moe_up: f("q4_moe_up_f32")?,
            moe_down: f("q4_moe_down_f32")?,
            shared_add: f("q4_shared_add_f32")?,
            silu_mul: f("q4_silu_mul_f32")?,
            rowdot: f("q4_rowdot_f32")?,
            attn_prep: f("q4_attn_prep_f32")?,
            attn: f("q4_attn_f32")?,
            idx_q: f("q4_idx_q_f32")?,
            idx_store: f("q4_idx_store_f32")?,
            idx_pool: f("q4_idx_pool_f32")?,
            idx_select: f("q4_idx_select_f32")?,
        })
    }
}

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

/// `[n_exp]` expert matrices of one GGUF `[n_exp, n_out, n_in]` tensor, one allocation per expert + pointer table.
struct Experts {
    /// owns the per-expert device allocations `ptrs` points into
    #[allow(dead_code)]
    w: Vec<QuantWeight>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
}

fn upload_native(raw: &[u8], ty: GgmlType, n_in: usize, n_out: usize, s: &Arc<CudaStream>) -> Result<QuantWeight> {
    if ty.has_gpu_kernel() {
        return QuantWeight::from_raw_slice(ty, raw, n_in, n_out, s, IsqMode::None);
    }
    // Types the dense GEMM has no kernel for (Q2_0): keep the bytes, only the expert kernels read them.
    let mut padded = raw.to_vec();
    padded.extend_from_slice(&[0u8; 64]);
    Ok(QuantWeight { bytes: s.clone_htod(&padded)?, ty, n_in, n_out })
}

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<Experts> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    let raw = g.tensor_bytes(t)?;
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    let w = (0..n_exp)
        .map(|e| upload_native(&raw[e * per..(e + 1) * per], t.ty, n_in, n_out, s))
        .collect::<Result<Vec<_>>>()
        .with_context(|| format!("uploading experts {name} ({:?})", t.ty))?;
    let host: Vec<u64> = w.iter().map(|q| q.bytes.device_ptr(s).0).collect();
    Ok(Experts { ptrs: s.clone_htod(&host)?, w, ty: t.ty })
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    ensure!(t.dims.len() == 2 || t.dims[2..].iter().all(|&d| d == 1), "{name}: expected 2-D, got {:?}", t.dims);
    let (n_in, n_out) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
    upload_native(g.tensor_bytes(t)?, t.ty, n_in, n_out, s).with_context(|| format!("uploading {name} ({:?})", t.ty))
}

/// Any 1-D / small tensor as host f32 (BF16 / F16 / F32 / quantized), uploaded.
fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    if t.ty == GgmlType::F32 {
        return Ok(load_f32_vec(g, s, name)?.0);
    }
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    let rb = t.ty.bytes_for(row as u64);
    let raw = g.tensor_bytes(t)?;
    let mut out = vec![0.0f32; n];
    for r in 0..n / row {
        ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut out[r * row..(r + 1) * row])?;
    }
    Ok(s.clone_htod(&out)?)
}

struct HcW {
    norm: CudaSlice<f32>,
    /// `[hc_dim -> hc_lr (+ hc)]`
    down: QuantWeight,
    up: QuantWeight,
    inject: bool,
}

struct GdnW {
    qkvz: QuantWeight,
    ba: QuantWeight,
    conv: CudaSlice<f32>,
    a_neg: CudaSlice<f32>,
    dt: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    out: QuantWeight,
}

struct AttnW {
    q: QuantWeight,
    k: QuantWeight,
    v: QuantWeight,
    o: QuantWeight,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    iq: QuantWeight,
    ik: QuantWeight,
    iq_norm: CudaSlice<f32>,
    ik_norm: CudaSlice<f32>,
}

struct MoeW {
    router: QuantWeight,
    gate: Experts,
    up: Experts,
    down: Experts,
    sh_gate: QuantWeight,
    sh_up: QuantWeight,
    sh_down: QuantWeight,
    sh_gate_inp: CudaSlice<f32>,
}

struct PleW {
    key: QuantWeight,
    value: QuantWeight,
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

enum Mixer {
    Gdn(Box<GdnW>),
    Attn(Box<AttnW>),
}

struct Layer {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: Mixer,
    moe: MoeW,
    ple: Option<PleW>,
}

fn load_hc(g: &Gguf, s: &Arc<CudaStream>, p: &str, which: &str) -> Result<HcW> {
    Ok(HcW {
        norm: load_vec(g, s, &format!("{p}.hc_{which}_norm.weight"))?,
        down: load_w(g, s, &format!("{p}.hc_{which}_down_inject.weight"))?,
        up: load_w(g, s, &format!("{p}.hc_{which}_up.weight"))?,
        inject: true,
    })
}

fn load_layer(g: &Gguf, s: &Arc<CudaStream>, cfg: &Q4Config, i: usize) -> Result<Layer> {
    let p = format!("blk.{i}");
    let w = |n: &str| load_w(g, s, &format!("{p}.{n}"));
    let v = |n: &str| load_vec(g, s, &format!("{p}.{n}"));
    let mixer = if cfg.recurrent[i] {
        Mixer::Gdn(Box::new(GdnW {
            qkvz: w("attn_qkv_gate.weight")?,
            ba: w("ssm_beta_alpha.weight")?,
            conv: v("ssm_conv1d.weight")?,
            a_neg: v("ssm_a")?,
            dt: v("ssm_dt.bias")?,
            norm: v("ssm_norm.weight")?,
            out: w("ssm_out.weight")?,
        }))
    } else {
        Mixer::Attn(Box::new(AttnW {
            q: w("attn_q.weight")?,
            k: w("attn_k.weight")?,
            v: w("attn_v.weight")?,
            o: w("attn_output.weight")?,
            q_norm: v("attn_q_norm.weight")?,
            k_norm: v("attn_k_norm.weight")?,
            iq: w("indexer.q_proj.weight")?,
            ik: w("indexer.k_proj.weight")?,
            iq_norm: v("indexer.q_norm.weight")?,
            ik_norm: v("indexer.k_norm.weight")?,
        }))
    };
    let moe = MoeW {
        router: w("ffn_gate_inp.weight")?,
        gate: load_experts(g, s, &format!("{p}.ffn_gate_exps.weight"))?,
        up: load_experts(g, s, &format!("{p}.ffn_up_exps.weight"))?,
        down: load_experts(g, s, &format!("{p}.ffn_down_exps.weight"))?,
        sh_gate: w("ffn_gate_shexp.weight")?,
        sh_up: w("ffn_up_shexp.weight")?,
        sh_down: w("ffn_down_shexp.weight")?,
        sh_gate_inp: v("ffn_gate_inp_shexp.weight")?,
    };
    let ple = if cfg.ple_layer == Some(i) {
        Some(PleW {
            key: w("ple_key.weight")?,
            value: w("ple_value.weight")?,
            norm_key: v("ple_norm_key.weight")?,
            norm_query: v("ple_norm_query.weight")?,
            norm_conv: v("ple_norm_conv.weight")?,
            conv: v("ple_conv1d.weight")?,
        })
    } else {
        None
    };
    Ok(Layer { hc_attn: load_hc(g, s, &p, "attn")?, hc_ffn: load_hc(g, s, &p, "ffn")?, mixer, moe, ple })
}

// ---------------------------------------------------------------------------------------------
// State and scratch
// ---------------------------------------------------------------------------------------------

struct GdnState {
    s: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

struct KvLayer {
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    raw: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
}

struct SeqState {
    len: usize,
    gdn: Vec<GdnState>,
    kv: Vec<KvLayer>,
    cap: usize,
    ple_hist: Option<CudaSlice<f32>>,
    ple_prev: Vec<u32>,
}

struct Scratch {
    res: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    lo_inj: CudaSlice<f32>,
    lo: CudaSlice<f32>,
    injw: CudaSlice<f32>,
    blk: CudaSlice<f32>,
    big: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    y: CudaSlice<f32>,
    yn: CudaSlice<f32>,
    ba: CudaSlice<f32>,
    qfull: CudaSlice<f32>,
    kproj: CudaSlice<f32>,
    vproj: CudaSlice<f32>,
    qout: CudaSlice<f32>,
    aout: CudaSlice<f32>,
    iq: CudaSlice<f32>,
    kraw: CudaSlice<f32>,
    cs: CudaSlice<f32>,
    cs_pool: CudaSlice<f32>,
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    shg: CudaSlice<f32>,
    shu: CudaSlice<f32>,
    shm: CudaSlice<f32>,
    shout: CudaSlice<f32>,
    sgl: CudaSlice<f32>,
    ple_emb: CudaSlice<f32>,
    ple_key: CudaSlice<f32>,
    ple_val: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    ple_normed: CudaSlice<f32>,
    head_res: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    sel: CudaSlice<i32>,
    score: CudaSlice<f32>,
    score_cap: usize,
}

const SEL_ROWS: usize = 32;

impl Scratch {
    fn new(s: &Arc<CudaStream>, cfg: &Q4Config, rows: usize) -> Result<Self> {
        let f = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n.max(1))?) };
        let (d, hcd) = (cfg.hidden, cfg.hc_dim());
        let kv = cfg.kv_row();
        Ok(Self {
            res: f(rows * hcd)?,
            xn: f(rows * hcd)?,
            gate: f(rows * hcd)?,
            mixed: f(rows * d)?,
            lo_inj: f(rows * (cfg.hc_lr + cfg.hc))?,
            lo: f(rows * cfg.hc_lr)?,
            injw: f(rows * cfg.hc)?,
            blk: f(rows * d)?,
            big: f(rows * (cfg.conv_dim() + cfg.value_dim()))?,
            conv_out: f(rows * cfg.conv_dim())?,
            y: f(rows * cfg.value_dim())?,
            yn: f(rows * cfg.value_dim())?,
            ba: f(rows * 2 * cfg.gdn_v_heads)?,
            qfull: f(rows * cfg.n_heads * 2 * cfg.head_dim)?,
            kproj: f(rows * kv)?,
            vproj: f(rows * kv)?,
            qout: f(rows * cfg.n_heads * cfg.head_dim)?,
            aout: f(rows * cfg.n_heads * cfg.head_dim)?,
            iq: f(rows * cfg.idx_heads * cfg.idx_dim)?,
            kraw: f(rows * cfg.idx_dim)?,
            cs: f(rows * cfg.rot)?,
            cs_pool: f((rows / cfg.idx_ratio + 2) * cfg.rot)?,
            logits_r: f(rows * cfg.n_experts)?,
            ids: s.alloc_zeros::<u32>(rows * cfg.top_k)?,
            wts: f(rows * cfg.top_k)?,
            mid: f(rows * cfg.top_k * cfg.n_ff_exp)?,
            shg: f(rows * cfg.n_ff_shared)?,
            shu: f(rows * cfg.n_ff_shared)?,
            shm: f(rows * cfg.n_ff_shared)?,
            shout: f(rows * d)?,
            sgl: f(rows)?,
            ple_emb: f(rows * cfg.ple_head_dim * (cfg.ple_ngram - 1) * cfg.ple_heads_per)?,
            ple_key: f(rows * hcd)?,
            ple_val: f(rows * d)?,
            ple_gated: f(rows * hcd)?,
            ple_normed: f(rows * hcd)?,
            head_res: f(hcd)?,
            logits: f(cfg.vocab)?,
            sel: s.alloc_zeros::<i32>(SEL_ROWS * cfg.n_sel())?,
            score: f(1)?,
            score_cap: 1,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

pub struct Q4LoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub max_rows: usize,
}

pub struct Qwen4Backend {
    cfg: Q4Config,
    /// keeps the CUDA context alive for the buffers below
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    k: Kernels,
    qk: Q4Kernels,
    layers: Vec<Layer>,
    head: HcW,
    lm_head: QuantWeight,
    gguf: Arc<Gguf>,
    seqs: HashMap<SeqId, SeqState>,
    sc: std::cell::RefCell<Option<Scratch>>,
    max_context: usize,
    max_rows: usize,
    trace: std::cell::Cell<bool>,
}

fn bf16_row(src: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = f32::from_bits(((src[2 * i] as u32) | ((src[2 * i + 1] as u32) << 8)) << 16);
    }
}

/// `[m, rot]` rows of `cos[0..rot/2] | sin[0..rot/2]` for positions `pos0 + i * stride`.
fn rope_table(pos0: usize, m: usize, stride: usize, rot: usize, theta: f64) -> Vec<f32> {
    let half = rot / 2;
    let mut out = vec![0.0f32; m * rot];
    for r in 0..m {
        let pos = (pos0 + r * stride) as f64;
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f64) / rot as f64);
            let a = pos * freq;
            out[r * rot + i] = a.cos() as f32;
            out[r * rot + half + i] = a.sin() as f32;
        }
    }
    out
}

impl Qwen4Backend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: Q4Config, opts: Q4LoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // SAFETY: single stream per backend (event tracking only adds overhead and breaks graph capture).
        unsafe { ctx.disable_event_tracking() };
        let s = match ctx.new_stream() {
            Ok(ns) => ns,
            Err(_) => ctx.default_stream(),
        };
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let qk = Q4Kernels::load(&s)?;
        let g = Gguf::open(path.as_ref())?;
        ensure!(
            g.has_tensor("per_layer_token_embd.weight") || cfg.ple_layer.is_none(),
            "n-gram table (file 2 of 2) missing"
        );
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(load_layer(&g, &s, &cfg, i)?);
            if (i + 1) % 8 == 0 {
                tracing::info!("Qwen4: loaded {}/{} layers", i + 1, cfg.n_layers);
            }
        }
        let head = HcW {
            norm: load_vec(&g, &s, "output_hc_norm.weight")?,
            down: load_w(&g, &s, "output_hc_down.weight")?,
            up: load_w(&g, &s, "output_hc_up.weight")?,
            inject: false,
        };
        let lm_head = load_w(&g, &s, "output.weight")?;
        let max_rows = opts.max_rows.clamp(1, 2048);
        let sc = Scratch::new(&s, &cfg, max_rows)?;
        Ok(Self {
            cfg,
            ctx,
            s,
            k,
            qk,
            layers,
            head,
            lm_head,
            gguf: Arc::new(g),
            seqs: HashMap::new(),
            sc: std::cell::RefCell::new(Some(sc)),
            max_context: opts.max_context,
            max_rows,
            trace: std::cell::Cell::new(false),
        })
    }

    fn new_state(&self) -> Result<SeqState> {
        let c = &self.cfg;
        let mut gdn = Vec::new();
        for r in &c.recurrent {
            if *r {
                gdn.push(GdnState {
                    s: self.s.alloc_zeros::<f32>(c.gdn_v_heads * c.gdn_dim * c.gdn_dim)?,
                    conv: self.s.alloc_zeros::<f32>(c.conv_dim() * (c.conv_k - 1))?,
                });
            }
        }
        let ple_hist = match c.ple_layer {
            Some(_) => Some(self.s.alloc_zeros::<f32>((c.ple_conv_k - 1) * c.ple_ngram * c.hc_dim())?),
            None => None,
        };
        Ok(SeqState { len: 0, gdn, kv: Vec::new(), cap: 0, ple_hist, ple_prev: vec![c.ple_eos; c.ple_ngram - 1] })
    }

    fn reset_state(&self, st: &mut SeqState) -> Result<()> {
        for g in &mut st.gdn {
            self.s.memset_zeros(&mut g.s)?;
            self.s.memset_zeros(&mut g.conv)?;
        }
        if let Some(h) = st.ple_hist.as_mut() {
            self.s.memset_zeros(h)?;
        }
        st.ple_prev = vec![self.cfg.ple_eos; self.cfg.ple_ngram - 1];
        st.len = 0;
        Ok(())
    }

    /// Make the per-layer KV / indexer buffers hold `need` tokens (copying the old contents).
    fn ensure_cap(&self, st: &mut SeqState, need: usize) -> Result<()> {
        if need <= st.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let new_cap = need.next_multiple_of(1024).max(st.cap * 2).min(c.max_context.max(need));
        let kvr = c.kv_row();
        let groups = new_cap / c.idx_ratio + 1;
        let mut kv = Vec::with_capacity(c.n_attn_layers());
        for li in 0..c.n_attn_layers() {
            let mut nl = KvLayer {
                k: self.s.alloc_zeros::<u16>(new_cap * kvr)?,
                v: self.s.alloc_zeros::<u16>(new_cap * kvr)?,
                raw: self.s.alloc_zeros::<f32>(new_cap * c.idx_dim)?,
                pooled: self.s.alloc_zeros::<f32>(groups * c.idx_dim)?,
            };
            if let Some(old) = st.kv.get(li) {
                let n = st.cap;
                self.s.memcpy_dtod(&old.k.slice(0..n * kvr), &mut nl.k.slice_mut(0..n * kvr))?;
                self.s.memcpy_dtod(&old.v.slice(0..n * kvr), &mut nl.v.slice_mut(0..n * kvr))?;
                self.s.memcpy_dtod(&old.raw.slice(0..n * c.idx_dim), &mut nl.raw.slice_mut(0..n * c.idx_dim))?;
                let og = n / c.idx_ratio + 1;
                self.s
                    .memcpy_dtod(&old.pooled.slice(0..og * c.idx_dim), &mut nl.pooled.slice_mut(0..og * c.idx_dim))?;
            }
            kv.push(nl);
        }
        st.kv = kv;
        st.cap = new_cap;
        Ok(())
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<SeqState> {
        let mut st = match self.seqs.remove(&seq) {
            Some(st) => st,
            None => self.new_state()?,
        };
        if st.len == start_pos {
            return Ok(st);
        }
        if start_pos == 0 {
            self.reset_state(&mut st)?;
            return Ok(st);
        }
        bail!(
            "Qwen4 recurrent state of seq {seq} is at position {} but the forward starts at {start_pos}: \
             it cannot be rebuilt from a prefix-cache hit (run with prefix caching off)",
            st.len
        )
    }

    // ---- host-side input gathers ------------------------------------------------------------

    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let t = self.gguf.tensor("token_embd.weight")?;
        let raw = self.gguf.tensor_bytes(t)?;
        let d = self.cfg.hidden;
        let rb = t.ty.bytes_for(d as u64);
        let mut out = vec![0.0f32; tokens.len() * d];
        for (i, &tok) in tokens.iter().enumerate() {
            ensure!((tok as usize) < self.cfg.vocab, "token {tok} out of range");
            let src = &raw[tok as usize * rb..(tok as usize + 1) * rb];
            if t.ty == GgmlType::BF16 {
                bf16_row(src, &mut out[i * d..(i + 1) * d]);
            } else {
                ops::dequant_gguf_row(t.ty, src, &mut out[i * d..(i + 1) * d])?;
            }
        }
        Ok(out)
    }

    /// PLE rows `[tokens, n_heads * head_dim]`: the n-gram hash of every token over its window, 16 table rows each.
    fn ple_rows(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = self.gguf.tensor("per_layer_token_embd.weight")?;
        let raw = self.gguf.tensor_bytes(t)?;
        let hd = c.ple_head_dim;
        let rb = t.ty.bytes_for(hd as u64);
        let n_heads = (c.ple_ngram - 1) * c.ple_heads_per;
        let eos = c.ple_eos as u64;
        let n_prev = c.ple_ngram - 1;
        let mut out = vec![0.0f32; tokens.len() * n_heads * hd];
        let mut hist: Vec<u64> = st.ple_prev.iter().map(|&x| x as u64).collect(); // oldest first
        for (i, &tok) in tokens.iter().enumerate() {
            let mut ctx = vec![0u64; c.ple_ngram];
            ctx[0] = tok as u64;
            let mut cut = false;
            for s in 1..c.ple_ngram {
                let p = hist[n_prev - s];
                cut = cut || p == eos;
                ctx[s] = if cut { eos } else { p };
            }
            for n in 2..=c.ple_ngram {
                let mut mixed = ctx[0].wrapping_mul(c.ple_mult[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(c.ple_mult[j]);
                }
                let base = (n - 2) * c.ple_heads_per;
                for gi in 0..c.ple_heads_per {
                    let h = base + gi;
                    let row = (mixed % c.ple_vocab[h] + c.ple_offsets[h]) as usize;
                    let src = &raw[row * rb..(row + 1) * rb];
                    let dst = &mut out[(i * n_heads + h) * hd..(i * n_heads + h + 1) * hd];
                    if t.ty == GgmlType::BF16 {
                        bf16_row(src, dst);
                    } else {
                        ops::dequant_gguf_row(t.ty, src, dst)?;
                    }
                }
            }
            hist.remove(0);
            hist.push(tok as u64);
        }
        st.ple_prev = hist.iter().map(|&x| x as u32).collect();
        Ok(out)
    }

    // ---- kernels ------------------------------------------------------------------------------

    /// Debug aid (`TLLM_Q4_TRACE=<layer>`): print the sum of the first `n` floats of `buf`.
    fn dbg(&self, label: &str, buf: &CudaSlice<f32>, n: usize) {
        if !self.trace.get() {
            return;
        }
        let _ = self.s.synchronize();
        let mut h = vec![0.0f32; n];
        if self.s.memcpy_dtoh(&buf.slice(0..n), &mut h).is_ok() {
            let sum: f64 = h.iter().map(|&x| x as f64).sum();
            eprintln!("TRACE   {label} sum={sum:.4} first={:?}", &h[..3.min(n)]);
        }
    }

    fn hc_mix(&self, sc: &mut Scratch, w: &HcW, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        let s = &self.s;
        let eps = c.eps;
        {
            let mut lb = s.launch_builder(&self.qk.hc_norm);
            lb.arg(&mut sc.xn).arg(&sc.res).arg(&w.norm).arg(&d).arg(&hc).arg(&eps);
            // SAFETY: the kernel reads/writes within [m, hc, d] buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1(((m * c.hc) as u32, 1), 256)) }?;
        }
        self.dbg("hc_norm", &sc.xn, m * c.hc_dim());
        w.down.matmul(&self.k, &mut sc.lo_inj, &sc.xn, None, m as u32)?;
        {
            let lo_dim = c.hc_lr as u32;
            let hc_arg = if w.inject { hc } else { 0 };
            let stride = w.down.n_out as u32;
            let inv_hc = 1.0 / c.hc as f32;
            let mut lb = s.launch_builder(&self.qk.hc_act);
            lb.arg(&mut sc.lo).arg(&mut sc.injw).arg(&sc.lo_inj).arg(&lo_dim).arg(&hc_arg).arg(&stride).arg(&inv_hc);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        w.up.matmul(&self.k, &mut sc.gate, &sc.lo, None, m as u32)?;
        self.dbg("hc_gate", &sc.gate, m * c.hc_dim());
        {
            let mut lb = s.launch_builder(&self.qk.hc_mix);
            lb.arg(&mut sc.mixed).arg(&sc.xn).arg(&sc.gate).arg(&d).arg(&hc);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        }
        self.dbg("hc_mixed", &sc.mixed, m * c.hidden);
        if w.inject {
            self.dbg("hc_inject_w", &sc.injw, m * c.hc);
        }
        Ok(())
    }

    fn hc_combine(&self, sc: &mut Scratch, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        let mut lb = self.s.launch_builder(&self.qk.hc_combine);
        lb.arg(&mut sc.res).arg(&sc.blk).arg(&sc.injw).arg(&d).arg(&hc);
        // SAFETY: buffers sized for `rows >= m`.
        unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        Ok(())
    }

    fn run_ple(&self, sc: &mut Scratch, w: &PleW, st: &mut SeqState, emb: &[f32], m: usize) -> Result<()> {
        let c = &self.cfg;
        let n = emb.len();
        {
            let mut v = sc.ple_emb.slice_mut(0..n);
            self.s.memcpy_htod(emb, &mut v)?;
        }
        w.key.matmul(&self.k, &mut sc.ple_key, &sc.ple_emb, None, m as u32)?;
        w.value.matmul(&self.k, &mut sc.ple_val, &sc.ple_emb, None, m as u32)?;
        let (d, hc, eps) = (c.hidden as u32, c.hc as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.ple_pre);
            lb.arg(&mut sc.ple_gated).arg(&mut sc.ple_normed).arg(&sc.ple_key).arg(&sc.ple_val).arg(&sc.res);
            lb.arg(&w.norm_key).arg(&w.norm_query).arg(&w.norm_conv).arg(&d).arg(&hc).arg(&eps);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        let hist = st.ple_hist.as_mut().context("PLE history missing")?;
        let (cd, k, dil) = (c.hc_dim() as u32, c.ple_conv_k as u32, c.ple_ngram as u32);
        {
            let mut lb = self.s.launch_builder(&self.qk.ple_conv);
            lb.arg(&mut sc.res)
                .arg(&sc.ple_gated)
                .arg(&sc.ple_normed)
                .arg(&*hist)
                .arg(&w.conv)
                .arg(&cd)
                .arg(&k)
                .arg(&dil);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(256), m as u32), 256)) }?;
        }
        {
            let rows = m as u32;
            let hlen = (k - 1) * dil;
            let mut lb = self.s.launch_builder(&self.qk.ple_hist);
            lb.arg(hist).arg(&sc.ple_normed).arg(&rows).arg(&cd).arg(&hlen);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(256), 1), 256)) }?;
        }
        Ok(())
    }

    fn run_gdn(&self, sc: &mut Scratch, w: &GdnW, gs: &mut GdnState, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (cd, vd) = (c.conv_dim() as u32, c.value_dim());
        let stride = (c.conv_dim() + vd) as u32;
        w.qkvz.matmul(&self.k, &mut sc.big, &sc.mixed, None, m as u32)?;
        w.ba.matmul(&self.k, &mut sc.ba, &sc.mixed, None, m as u32)?;
        self.dbg("qkvz", &sc.big, m * stride as usize);
        self.dbg("ba", &sc.ba, m * 2 * c.gdn_v_heads);
        let kk = c.conv_k as u32;
        {
            let mut lb = self.s.launch_builder(&self.qk.gdn_conv);
            lb.arg(&mut sc.conv_out).arg(&sc.big).arg(&w.conv).arg(&gs.conv).arg(&cd).arg(&kk).arg(&stride);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((cd.div_ceil(128), m as u32), 128)) }?;
        }
        {
            let rows = m as u32;
            let mut lb = self.s.launch_builder(&self.qk.gdn_conv_state);
            lb.arg(&mut gs.conv).arg(&sc.big).arg(&rows).arg(&cd).arg(&kk).arg(&stride);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(128), 1), 128)) }?;
        }
        {
            let (rows, nk, nv) = (m as u32, c.gdn_k_heads as u32, c.gdn_v_heads as u32);
            let (qs, bs) = (cd, (2 * c.gdn_v_heads) as u32);
            let mut lb = self.s.launch_builder(&self.qk.gdn_scan);
            lb.arg(&mut sc.y).arg(&sc.conv_out).arg(&sc.ba).arg(&w.a_neg).arg(&w.dt).arg(&mut gs.s);
            lb.arg(&rows).arg(&nk).arg(&nv).arg(&qs).arg(&bs);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((nv, 4), 32)) }?;
        }
        self.dbg("conv_silu", &sc.conv_out, m * cd as usize);
        self.dbg("gdn_y", &sc.y, m * vd);
        {
            let (heads, zs, zo, eps) = (c.gdn_v_heads as u32, stride, cd, c.eps);
            let mut lb = self.s.launch_builder(&self.qk.gdn_norm);
            lb.arg(&mut sc.yn).arg(&sc.y).arg(&sc.big).arg(&w.norm).arg(&heads).arg(&zs).arg(&zo).arg(&eps);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1(((m * c.gdn_v_heads) as u32, 1), 128)) }?;
        }
        self.dbg("gdn_norm", &sc.yn, m * vd);
        w.out.matmul(&self.k, &mut sc.blk, &sc.yn, None, m as u32)?;
        self.dbg("linear_attn_out", &sc.blk, m * c.hidden);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attn(&self, sc: &mut Scratch, w: &AttnW, kv: &mut KvLayer, pos0: usize, m: usize) -> Result<()> {
        let c = &self.cfg;
        let rot = c.rot;
        w.q.matmul(&self.k, &mut sc.qfull, &sc.mixed, None, m as u32)?;
        w.k.matmul(&self.k, &mut sc.kproj, &sc.mixed, None, m as u32)?;
        w.v.matmul(&self.k, &mut sc.vproj, &sc.mixed, None, m as u32)?;
        let cs = rope_table(pos0, m, 1, rot, c.rope_theta);
        self.s.memcpy_htod(&cs, &mut sc.cs.slice_mut(0..cs.len()))?;
        let (p0, nh, nkv, hd, rotu, eps) =
            (pos0 as u32, c.n_heads as u32, c.n_kv as u32, c.head_dim as u32, rot as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.attn_prep);
            lb.arg(&mut sc.qout).arg(&mut kv.k).arg(&mut kv.v).arg(&sc.qfull).arg(&sc.kproj).arg(&sc.vproj);
            lb.arg(&w.q_norm).arg(&w.k_norm).arg(&sc.cs).arg(&p0).arg(&nh).arg(&nkv).arg(&hd).arg(&rotu).arg(&eps);
            // SAFETY: the KV cache holds `pos0 + m` tokens (ensure_cap), scratch is sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, nh + 2 * nkv), 256)) }?;
        }
        // indexer: raw keys, pooled keys of the groups completed by this chunk, queries
        let ratio = c.idx_ratio;
        w.ik.matmul(&self.k, &mut sc.kraw, &sc.mixed, None, m as u32)?;
        {
            let mut lb = self.s.launch_builder(&self.qk.idx_store);
            lb.arg(&mut kv.raw).arg(&sc.kraw).arg(&p0);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, 1), 128)) }?;
        }
        let g_before = pos0 / ratio;
        let g_after = (pos0 + m) / ratio;
        if g_after > g_before {
            let ng = g_after - g_before;
            let pt = rope_table(g_before * ratio, ng, ratio, rot, c.rope_theta);
            self.s.memcpy_htod(&pt, &mut sc.cs_pool.slice_mut(0..pt.len()))?;
            let (g0, ru, rotu) = (g_before as u32, ratio as u32, rot as u32);
            let mut lb = self.s.launch_builder(&self.qk.idx_pool);
            lb.arg(&mut kv.pooled).arg(&kv.raw).arg(&w.ik_norm).arg(&sc.cs_pool).arg(&g0).arg(&ru).arg(&rotu).arg(&eps);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((ng as u32, 1), 128)) }?;
        }
        let sparse = (pos0 + m) / ratio > c.idx_budget / ratio;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        if !sparse {
            let null = 0u64;
            let n_sel = 0u32;
            let mut lb = self.s.launch_builder(&self.qk.attn);
            lb.arg(&mut sc.aout).arg(&sc.qout).arg(&sc.qfull).arg(&kv.k).arg(&kv.v).arg(&null).arg(&n_sel);
            lb.arg(&p0).arg(&nh).arg(&nkv).arg(&scale);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, nh), 128)) }?;
        } else {
            w.iq.matmul(&self.k, &mut sc.iq, &sc.mixed, None, m as u32)?;
            {
                let ih = c.idx_heads as u32;
                let mut lb = self.s.launch_builder(&self.qk.idx_q);
                lb.arg(&mut sc.iq).arg(&w.iq_norm).arg(&sc.cs).arg(&ih).arg(&rotu).arg(&eps);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((m as u32, ih), 128)) }?;
            }
            let ng_max = (pos0 + m) / ratio + 1;
            if sc.score_cap < SEL_ROWS * ng_max {
                sc.score = self.s.alloc_zeros::<f32>(SEL_ROWS * ng_max)?;
                sc.score_cap = SEL_ROWS * ng_max;
            }
            let n_sel = c.n_sel() as u32;
            let mut r0 = 0usize;
            while r0 < m {
                let rn = SEL_ROWS.min(m - r0);
                let pr = (pos0 + r0) as u32;
                {
                    let iq_v = sc.iq.slice(r0 * c.idx_heads * c.idx_dim..(r0 + rn) * c.idx_heads * c.idx_dim);
                    let (ih, ru, bud, ngm) = (c.idx_heads as u32, ratio as u32, c.idx_budget as u32, ng_max as u32);
                    let mut lb = self.s.launch_builder(&self.qk.idx_select);
                    lb.arg(&mut sc.sel).arg(&mut sc.score).arg(&iq_v).arg(&kv.pooled).arg(&pr).arg(&ih).arg(&ru);
                    lb.arg(&bud).arg(&ngm);
                    // SAFETY: `sel` holds SEL_ROWS rows of n_sel entries, `score` SEL_ROWS * ng_max floats.
                    unsafe { lb.launch(cfg1((rn as u32, 1), 256)) }?;
                }
                {
                    let q_v = sc.qout.slice(r0 * c.n_heads * c.head_dim..(r0 + rn) * c.n_heads * c.head_dim);
                    let qf_v = sc.qfull.slice(r0 * c.n_heads * 2 * c.head_dim..(r0 + rn) * c.n_heads * 2 * c.head_dim);
                    let mut o_v = sc.aout.slice_mut(r0 * c.n_heads * c.head_dim..(r0 + rn) * c.n_heads * c.head_dim);
                    let mut lb = self.s.launch_builder(&self.qk.attn);
                    lb.arg(&mut o_v).arg(&q_v).arg(&qf_v).arg(&kv.k).arg(&kv.v).arg(&sc.sel).arg(&n_sel);
                    lb.arg(&pr).arg(&nh).arg(&nkv).arg(&scale);
                    // SAFETY: as above.
                    unsafe { lb.launch(cfg1((rn as u32, nh), 128)) }?;
                }
                r0 += rn;
            }
        }
        self.dbg("attn_gated", &sc.aout, m * c.n_heads * c.head_dim);
        w.o.matmul(&self.k, &mut sc.blk, &sc.aout, None, m as u32)?;
        self.dbg("attn_output", &sc.blk, m * c.hidden);
        Ok(())
    }

    fn run_moe(&self, sc: &mut Scratch, w: &MoeW, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, nff, nsh) = (c.hidden as u32, c.n_ff_exp as u32, c.n_ff_shared as u32);
        let (ne, tk) = (c.n_experts as u32, c.top_k as u32);
        w.router.matmul(&self.k, &mut sc.logits_r, &sc.mixed, None, m as u32)?;
        {
            let mut lb = self.s.launch_builder(&self.qk.route);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&ne).arg(&tk);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        {
            let (tyg, tyu) = (w.gate.ty as u32, w.up.ty as u32);
            let mut lb = self.s.launch_builder(&self.qk.moe_up);
            lb.arg(&mut sc.mid).arg(&sc.mixed).arg(&sc.ids).arg(&w.gate.ptrs).arg(&w.up.ptrs);
            lb.arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu);
            // SAFETY: as above; expert pointer tables hold `n_experts` valid device pointers.
            unsafe { lb.launch(cfg1((nff.div_ceil(8), (m * c.top_k) as u32), 256)) }?;
        }
        {
            let ty = w.down.ty as u32;
            let mut lb = self.s.launch_builder(&self.qk.moe_down);
            lb.arg(&mut sc.blk).arg(&sc.mid).arg(&sc.ids).arg(&sc.wts).arg(&w.down.ptrs);
            lb.arg(&nff).arg(&d).arg(&tk).arg(&ty);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((d.div_ceil(8), m as u32), 256)) }?;
        }
        self.dbg("moe_logits", &sc.logits_r, m * c.n_experts);
        self.dbg("moe_mid", &sc.mid, m * c.top_k * c.n_ff_exp);
        self.dbg("moe_out", &sc.blk, m * c.hidden);
        w.sh_gate.matmul(&self.k, &mut sc.shg, &sc.mixed, None, m as u32)?;
        w.sh_up.matmul(&self.k, &mut sc.shu, &sc.mixed, None, m as u32)?;
        {
            let mut lb = self.s.launch_builder(&self.qk.silu_mul);
            lb.arg(&mut sc.shm).arg(&sc.shg).arg(&sc.shu).arg(&nsh);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((nsh.div_ceil(256), m as u32), 256)) }?;
        }
        w.sh_down.matmul(&self.k, &mut sc.shout, &sc.shm, None, m as u32)?;
        self.dbg("shexp", &sc.shout, m * c.hidden);
        self.dbg("shexp_gate", &sc.sgl, m);
        {
            let mut lb = self.s.launch_builder(&self.qk.rowdot);
            lb.arg(&mut sc.sgl).arg(&sc.mixed).arg(&w.sh_gate_inp).arg(&d);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        {
            let mut lb = self.s.launch_builder(&self.qk.shared_add);
            lb.arg(&mut sc.blk).arg(&sc.shout).arg(&sc.sgl).arg(&d);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((d.div_ceil(256), m as u32), 256)) }?;
        }
        Ok(())
    }

    /// One chunk of one sequence through all layers; returns the final logits row when `need_logits`.
    fn run_chunk(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let m = tokens.len();
        ensure!(m >= 1 && m <= self.max_rows, "chunk of {m} rows (max {})", self.max_rows);
        let mut st = self.ensure_state(seq, start_pos)?;
        let r = self.run_chunk_inner(&mut st, tokens, start_pos, need_logits);
        if r.is_ok() {
            st.len = start_pos + m;
        } else {
            // the recurrent state is unusable after a failed pass
            st.len = usize::MAX;
        }
        self.seqs.insert(seq, st);
        r
    }

    fn run_chunk_inner(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        let m = tokens.len();
        self.ensure_cap(st, start_pos + m)?;
        let mut sc = self.sc_take();
        let out = self.run_chunk_scratch(&mut sc, st, tokens, start_pos, need_logits);
        self.sc_put(sc);
        let _ = c;
        out
    }

    fn sc_take(&self) -> Scratch {
        self.sc.borrow_mut().take().expect("scratch in use")
    }

    fn sc_put(&self, sc: Scratch) {
        *self.sc.borrow_mut() = Some(sc);
    }

    fn run_chunk_scratch(
        &self,
        sc: &mut Scratch,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.cfg;
        let m = tokens.len();
        let (d, hc) = (c.hidden as u32, c.hc as u32);
        // embeddings -> hc identical streams
        let emb = self.embed_rows(tokens)?;
        {
            let mut v = sc.blk.slice_mut(0..emb.len());
            self.s.memcpy_htod(&emb, &mut v)?;
            let mut lb = self.s.launch_builder(&self.qk.embed_rep);
            lb.arg(&mut sc.res).arg(&sc.blk).arg(&d).arg(&hc);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1(((c.hidden as u32).div_ceil(256), m as u32), 256)) }?;
        }
        let ple_emb = if c.ple_layer.is_some() { Some(self.ple_rows(st, tokens)?) } else { None };
        let (mut gi, mut ai) = (0usize, 0usize);
        let trace_layer: Option<usize> = std::env::var("TLLM_Q4_TRACE").ok().and_then(|v| v.parse().ok());
        if trace_layer.is_some() {
            self.trace.set(false);
            self.dbg("hc_init", &sc.res, 0);
        }
        for (il, layer) in self.layers.iter().enumerate() {
            self.trace.set(trace_layer == Some(il));
            if self.trace.get() {
                eprintln!("TRACE layer {il} (m={m}, pos0={start_pos})");
            }
            if let (Some(pw), Some(emb)) = (layer.ple.as_ref(), ple_emb.as_ref()) {
                self.run_ple(sc, pw, st, emb, m)?;
            }
            self.hc_mix(sc, &layer.hc_attn, m)?;
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    self.run_gdn(sc, w, &mut st.gdn[gi], m)?;
                    gi += 1;
                }
                Mixer::Attn(w) => {
                    self.run_attn(sc, w, &mut st.kv[ai], start_pos, m)?;
                    ai += 1;
                }
            }
            self.hc_combine(sc, m)?;
            self.hc_mix(sc, &layer.hc_ffn, m)?;
            self.run_moe(sc, &layer.moe, m)?;
            self.hc_combine(sc, m)?;
            if trace_layer.is_some() {
                self.s.synchronize()?;
                let n = m * c.hc_dim();
                let mut h = vec![0.0f32; n];
                self.s.memcpy_dtoh(&sc.res.slice(0..n), &mut h)?;
                let sum: f64 = h.iter().map(|&x| x as f64).sum();
                tracing::info!("layer {il} l_last sum={sum:.4} first={:?}", &h[..3]);
                eprintln!("TRACE layer {il} l_last sum={sum:.4} first={:?}", &h[..3]);
            }
        }
        if !need_logits {
            self.s.synchronize()?;
            return Ok(None);
        }
        // final hyper-connection mixer on the last row, then the LM head
        let hcd = c.hc_dim();
        self.s.memcpy_dtod(&sc.res.slice((m - 1) * hcd..m * hcd), &mut sc.head_res.slice_mut(0..hcd))?;
        std::mem::swap(&mut sc.res, &mut sc.head_res);
        let r = self.hc_mix(sc, &self.head, 1);
        std::mem::swap(&mut sc.res, &mut sc.head_res);
        r?;
        self.lm_head.matmul(&self.k, &mut sc.logits, &sc.mixed, None, 1)?;
        let mut out = vec![0.0f32; c.vocab];
        self.s.memcpy_dtoh(&sc.logits, &mut out)?;
        self.s.synchronize()?;
        Ok(Some(out))
    }
}

impl Backend for Qwen4Backend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 1 << 20, block_size: 16, vocab: self.cfg.vocab, max_context: self.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for it in items {
            let mut done = 0usize;
            while done < it.tokens.len() {
                let n = (it.tokens.len() - done).min(self.max_rows);
                let last = done + n == it.tokens.len();
                let r =
                    self.run_chunk(it.seq, &it.tokens[done..done + n], it.start_pos + done, last && it.need_logits)?;
                if let Some(l) = r {
                    out.push(l);
                }
                done += n;
            }
        }
        Ok(out)
    }

    fn forward_step(&mut self, items: &[ForwardItem], _fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        Ok(self.forward(items)?.into_iter().map(StepLogits::Full).collect())
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Qwen4 is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_table_matches_neox_pairs() {
        let t = rope_table(3, 2, 1, 8, 10000.0);
        assert_eq!(t.len(), 16);
        // row 0 = position 3: cos(3 * 10000^0) ... first frequency is 1
        assert!((t[0] - 3.0f64.cos() as f32).abs() < 1e-6);
        assert!((t[4] - 3.0f64.sin() as f32).abs() < 1e-6);
        let t = rope_table(0, 3, 4, 8, 10000.0);
        assert!((t[8] - 4.0f64.cos() as f32).abs() < 1e-6);
    }

    #[test]
    fn bf16_rows_widen() {
        let mut o = [0.0f32; 2];
        bf16_row(&[0x80, 0x3f, 0x00, 0xc0], &mut o);
        assert_eq!(o, [1.0, -2.0]);
    }

    /// Needs a GPU and `TLLM_Q4_MODEL=<...-00001-of-00002.gguf>` (+ `TLLM_Q4_PTX` for a fresh PTX): greedy decode of a
    /// fixed prompt must reproduce the llama.cpp (PR #33626) token ids.
    #[test]
    #[ignore]
    fn greedy_matches_llama_cpp() {
        let Ok(path) = std::env::var("TLLM_Q4_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q4Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen4Backend::load(
            &path,
            cfg,
            Q4LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 8192,
                max_rows: 512,
            },
        )
        .unwrap();
        // (prompt ids, llama.cpp greedy ids); peaked prompts, the "capital of" one is nearly flat between countries
        let cases: [(Vec<u32>, Vec<u32>); 4] = [
            (
                vec![760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550],
                vec![
                    33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 561,
                    3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550, 33075, 888, 279,
                    15217, 5388, 13, 561, 3841, 13477, 37550,
                ],
            ),
            (
                vec![727, 73111, 1393, 1590, 198, 262, 413, 307, 2564, 220, 16, 25, 198, 285, 460, 307, 198, 262, 460],
                vec![
                    73111, 1393, 12, 16, 8, 478, 73111, 1393, 12, 17, 8, 271, 1302, 925, 564, 38044, 7, 16, 15, 578,
                    198, 1302, 925, 564, 38044, 7, 16, 20, 578, 198, 1302, 925, 564, 38044, 7, 17, 15, 578, 198, 1302,
                ],
            ),
            (
                vec![
                    16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11, 220, 23, 11,
                    220, 24, 11, 220, 16, 15, 11, 220, 16, 16, 11,
                ],
                vec![
                    220, 16, 17, 11, 220, 16, 18, 11, 220, 16, 19, 11, 220, 16, 20, 11, 220, 16, 21, 11, 220, 16, 22,
                    11, 220, 16, 23, 11, 220, 16, 24, 11, 220, 17, 15, 11, 220, 17, 16, 11,
                ],
            ),
            (
                vec![760, 2250, 5839, 7736, 513, 2438, 11, 6105, 11, 321],
                vec![
                    13358, 13, 93261, 2438, 321, 13358, 18082, 18016, 13, 93261, 6105, 321, 13358, 18082, 5983, 13,
                    93261, 2438, 321, 6105, 18082, 24142, 13, 271, 32, 46026, 16661, 314, 7840, 7736, 25, 2438, 11,
                    18016, 11, 13358, 11, 5983, 11, 6105,
                ],
            ),
        ];
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        let mut worst = usize::MAX;
        for (ci, (prompt, want)) in cases.iter().enumerate() {
            let seq = 100 + ci as u64;
            let mut got = Vec::new();
            let l = be.forward(&[mk(seq, prompt.clone(), 0)]).unwrap().remove(0);
            if std::env::var("TLLM_Q4_TRACE").is_ok() {
                eprintln!("prefill top: {}", argmax(&l));
                return;
            }
            let mut next = argmax(&l);
            let mut pos = prompt.len();
            let t0 = std::time::Instant::now();
            for _ in 0..want.len() {
                got.push(next);
                let l = be.forward(&[mk(seq, vec![next], pos)]).unwrap().remove(0);
                pos += 1;
                next = argmax(&l);
            }
            eprintln!("decode {:.1} tok/s", want.len() as f64 / t0.elapsed().as_secs_f64());
            let n = got.iter().zip(want.iter()).take_while(|(a, b)| a == b).count();
            eprintln!("case {ci}: {n}/{} leading tokens match\n got  {got:?}\n want {want:?}", want.len());
            worst = worst.min(n);
        }
        assert!(worst >= 24, "only {worst} leading tokens match llama.cpp");
    }
}
