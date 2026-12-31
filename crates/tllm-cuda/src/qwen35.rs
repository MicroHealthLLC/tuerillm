//! Qwen3.5 / 3.6 / Next family (`qwen35moe`, `qwen3next`; Ornith-1.5 is a `qwen35moe` finetune) CUDA backend.
//!
//! Gated-DeltaNet : gated full-attention hybrid (3 : 1), every layer a softmax-routed top-k MoE with one gated shared
//! expert, a plain residual stream and RMS pre-norms. It is the Qwen4 backend (`qwen4.rs`) without hyper-connections,
//! PLE and the QSA indexer, so the kernels are shared (`q4_*`; the single-stream `hc = 1` forms of the hyper-connection
//! norm / combine kernels are exactly "RMS norm + `ActQ8` quantize" and "residual add") plus one new kernel,
//! `q35_gdn_scan_f32`, with a selectable value-head -> key-head mapping.
//!
//! Reference: llama.cpp `qwen35moe.cpp` / `qwen3next.cpp` and the desktop CPU path (`tllm-wgpu/src/cpu.rs`,
//! `run_delta_net`). Per-sequence state is a contiguous f16 KV cache per attention layer plus the DeltaNet matrix state
//! and conv history per linear layer; it cannot be rebuilt from a prefix-cache hit, so prefix caching is off.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::device_sample::{DeviceSampling, SampleCandidates};
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::ptx::{parse_sample_row, Kernels, KERNELS_PTX, SAMPLE_OUT_STRIDE};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Q35Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub eps: f32,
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
    /// Per layer: true = Gated-DeltaNet, false = gated full attention.
    pub recurrent: Vec<bool>,
    /// Value heads are stored interleaved per key head (`hv / (nv / nk)`, Qwen3-Next) instead of tiled (`hv % nk`).
    pub blocked_heads: bool,
    /// The GGUF fuses `ssm_beta` / `ssm_alpha` into one per-key-head `ssm_ba` tensor (Qwen3-Next).
    pub fused_ba: bool,
    pub max_context: usize,
    /// Plain-attention families (`lfm2` / `lfm2moe` / `qwen3moe`): attention is ungated (any `head_dim` 64 / 128),
    /// LFM2's `recurrent` layers are gated short convs, the router is sigmoid (LFM2) or softmax (Qwen3-MoE), no shared
    /// expert. LFM2 details: `head_dim` 64
    /// (not 256), the FFN is dense for the first `n_dense_lead` layers and a sigmoid-routed MoE after (no shared expert).
    pub plain: bool,
    pub l_cache: usize,
    pub n_ff_dense: usize,
    pub n_dense_lead: usize,
    pub route_norm: bool,
    pub route_sigmoid: bool,
    pub route_scale: f32,
}

/// Layers `i` with `(i + 1) % interval == 0` are full attention, the rest Gated DeltaNet.
pub fn recurrent_layers(n_layers: usize, interval: usize) -> Vec<bool> {
    (0..n_layers).map(|i| !(i + 1).is_multiple_of(interval.max(1))).collect()
}

impl Q35Config {
    fn from_gguf_plain(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let need = |k: &str| u(k).with_context(|| format!("missing {arch}.{k}"));
        let n_layers = need("block_count")? as usize;
        let hidden = need("embedding_length")? as usize;
        let n_heads = need("attention.head_count")? as usize;
        let is_lfm = arch.starts_with("lfm2");
        let kv: Vec<u64> = match g.arch_key("attention.head_count_kv") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).collect(),
            Some(v) => vec![v.as_u64().unwrap_or(0); n_layers],
            None => bail!("missing {arch}.attention.head_count_kv"),
        };
        ensure!(kv.len() == n_layers, "head_count_kv has {} entries for {n_layers} layers", kv.len());
        let n_kv = kv.iter().copied().find(|&x| x > 0).unwrap_or(0) as usize;
        let head_dim = u("attention.key_length").map(|v| v as usize).unwrap_or(hidden / n_heads.max(1));
        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let cfg = Self {
            hidden,
            n_layers,
            vocab: g.tensor("token_embd.weight").map(|t| t.dims[1] as usize).context("no token_embd")?,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            n_heads,
            n_kv,
            head_dim,
            rot: u("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
            rope_theta: g.arch_key("rope.freq_base").and_then(Value::as_f64).unwrap_or(1e6),
            n_experts,
            top_k: u("expert_used_count").unwrap_or(0) as usize,
            n_ff_exp: u("expert_feed_forward_length").unwrap_or(0) as usize,
            n_ff_shared: 0,
            gdn_k_heads: 0,
            gdn_v_heads: 0,
            gdn_dim: 0,
            conv_k: 0,
            recurrent: if is_lfm { kv.iter().map(|&x| x == 0).collect() } else { vec![false; n_layers] },
            blocked_heads: false,
            fused_ba: false,
            max_context: u("context_length").unwrap_or(128000) as usize,
            plain: true,
            l_cache: if is_lfm { need("shortconv.l_cache")? as usize } else { 0 },
            n_ff_dense: if is_lfm { need("feed_forward_length")? as usize } else { 0 },
            n_dense_lead: if n_experts == 0 {
                n_layers
            } else if is_lfm {
                u("leading_dense_block_count").unwrap_or(0) as usize
            } else {
                0
            },
            route_norm: true,
            route_sigmoid: is_lfm,
            route_scale: g.arch_key("expert_weights_scale").and_then(Value::as_f64).unwrap_or(0.0) as f32,
        };
        ensure!(cfg.n_kv > 0 && cfg.n_heads.is_multiple_of(cfg.n_kv), "bad attention head counts");
        ensure!(
            matches!(cfg.head_dim, 64 | 128) && cfg.rot <= cfg.head_dim && cfg.rot.is_multiple_of(2),
            "unsupported head dim {}",
            cfg.head_dim
        );
        ensure!(!is_lfm || cfg.l_cache >= 2, "unsupported short-conv length {}", cfg.l_cache);
        ensure!(cfg.hidden.is_multiple_of(256) && cfg.n_ff_dense.is_multiple_of(32), "unsupported dims");
        ensure!(is_lfm || n_experts > 0, "dense {arch} checkpoints are not supported by this backend");
        ensure!(!is_lfm || cfg.head_dim == 64, "unsupported LFM2 head dim {}", cfg.head_dim);
        ensure!(
            is_lfm || (!g.has_tensor("blk.0.attn_q.bias") && u("expert_shared_feed_forward_length").unwrap_or(0) == 0),
            "{arch} with attention biases or a shared expert is not supported by this backend"
        );
        if cfg.n_experts > 0 {
            ensure!(
                cfg.top_k <= 16 && cfg.n_experts <= 256 && cfg.n_ff_exp.is_multiple_of(32),
                "unsupported LFM2 MoE dims"
            );
            ensure!(
                !is_lfm || u("expert_gating_func").unwrap_or(2) == 2,
                "LFM2 MoE with softmax gating is not supported (expected sigmoid)"
            );
        }
        Ok(cfg)
    }

    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        if matches!(arch, "lfm2" | "lfm2moe" | "qwen3moe") {
            return Self::from_gguf_plain(g);
        }
        ensure!(matches!(arch, "qwen35moe" | "qwen3next"), "not a Qwen3.5-family MoE GGUF (architecture {arch:?})");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let need = |k: &str| u(k).with_context(|| format!("missing {arch}.{k}"));
        let block_count = need("block_count")? as usize;
        let nextn = u("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = block_count - nextn;
        let interval = u("full_attention_interval").unwrap_or(4) as usize;
        let n_kv = match g.arch_key("attention.head_count_kv") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
            Some(v) => v.as_u64().unwrap_or(0),
            None => 0,
        } as usize;
        let n_ff_shared = match u("expert_shared_feed_forward_length") {
            Some(v) => v as usize,
            None => g.tensor("blk.0.ffn_up_shexp.weight").map(|t| t.dims[1] as usize).context("no shared expert")?,
        };
        let cfg = Self {
            hidden: need("embedding_length")? as usize,
            n_layers,
            vocab: g.tensor("token_embd.weight").map(|t| t.dims[1] as usize).context("no token_embd")?,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            n_heads: need("attention.head_count")? as usize,
            n_kv,
            head_dim: need("attention.key_length")? as usize,
            rot: need("rope.dimension_count")? as usize,
            rope_theta: g.arch_key("rope.freq_base").and_then(Value::as_f64).unwrap_or(1e7),
            n_experts: need("expert_count")? as usize,
            top_k: need("expert_used_count")? as usize,
            n_ff_exp: need("expert_feed_forward_length")? as usize,
            n_ff_shared,
            gdn_k_heads: need("ssm.group_count")? as usize,
            gdn_v_heads: need("ssm.time_step_rank")? as usize,
            gdn_dim: need("ssm.state_size")? as usize,
            conv_k: need("ssm.conv_kernel")? as usize,
            recurrent: recurrent_layers(n_layers, interval),
            // `TLLM_Q35_BLOCKED=0|1` overrides the head mapping (checkpoint bring-up).
            blocked_heads: match std::env::var("TLLM_Q35_BLOCKED").ok().as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => arch == "qwen3next",
            },
            fused_ba: g.has_tensor("blk.0.ssm_ba.weight"),
            max_context: u("context_length").unwrap_or(262144) as usize,
            plain: false,
            l_cache: 0,
            n_ff_dense: 0,
            n_dense_lead: 0,
            route_norm: true,
            route_sigmoid: false,
            route_scale: 0.0,
        };
        ensure!(cfg.head_dim == 256 && cfg.gdn_dim == 128, "unsupported Qwen3.5 head dims");
        ensure!(cfg.n_kv > 0 && cfg.n_heads.is_multiple_of(cfg.n_kv), "bad attention head counts");
        ensure!(cfg.top_k <= 16 && cfg.n_experts <= 256, "unsupported routing dims ({} experts)", cfg.n_experts);
        ensure!(
            cfg.top_k.is_multiple_of(2)
                && cfg.n_ff_exp.is_multiple_of(32)
                && cfg.n_ff_shared.is_multiple_of(32)
                && cfg.hidden.is_multiple_of(256)
                && cfg.n_experts.is_multiple_of(4),
            "unsupported Qwen3.5 MoE dims"
        );
        ensure!(cfg.gdn_v_heads.is_multiple_of(cfg.gdn_k_heads), "value heads must be a multiple of key heads");
        ensure!(g.has_tensor("blk.0.ffn_gate_inp.weight"), "dense-FFN Qwen3.5 checkpoints are not supported yet");
        Ok(cfg)
    }

    fn conv_dim(&self) -> usize {
        2 * self.gdn_k_heads * self.gdn_dim + self.gdn_v_heads * self.gdn_dim
    }
    fn value_dim(&self) -> usize {
        self.gdn_v_heads * self.gdn_dim
    }
    fn layer_is_dense(&self, i: usize) -> bool {
        self.plain && i < self.n_dense_lead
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

struct Q35Kernels {
    norm: CudaFunction,
    embed: CudaFunction,
    combine: CudaFunction,
    combine2: CudaFunction,
    gdn_conv: CudaFunction,
    gdn_conv_state: CudaFunction,
    gdn_scan: CudaFunction,
    gdn_prep: CudaFunction,
    gdn_scan_w: CudaFunction,
    gdn_norm: CudaFunction,
    route: CudaFunction,
    router: CudaFunction,
    moe_upq: CudaFunction,
    moe_down_q: CudaFunction,
    /// variants with the native `mmvq` row dots for non-K-quant experts (IQ*, Q8_0, ...); the K-quant ones are leaner
    moe_upq_nat: CudaFunction,
    moe_down_q_nat: CudaFunction,
    moe_sort: CudaFunction,
    moe_upq_grp: CudaFunction,
    moe_down_grp: CudaFunction,
    moe_sum: CudaFunction,
    /// int8 tensor-core grouped MoE (sm_80+): gate/up for 8 / 16 / 32 / 64-token tiles, then down for the same
    mma: Option<[CudaFunction; 8]>,
    sh_gu: CudaFunction,
    gemv_q8: CudaFunction,
    silu_mul: CudaFunction,
    attn_prep: CudaFunction,
    attn: CudaFunction,
    kq_to_q8: CudaFunction,
    kq_to_q8_sb: CudaFunction,
    attn_gate: CudaFunction,
    l2_conv: CudaFunction,
    l2_conv_state: CudaFunction,
    l2_attn_prep: CudaFunction,
    l2_route: CudaFunction,
    l2_attn: CudaFunction,
}

impl Q35Kernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        // `TLLM_Q35_PTX=<file>` loads the kernels from a freshly built PTX (kernel development).
        let ampere = s.context().compute_capability().map(|(major, _)| major >= 8).unwrap_or(false);
        let src = match std::env::var("TLLM_Q35_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_Q35_PTX {p}"))?,
            // the sm_80 module is a superset of the common one and also carries the tensor-core MoE
            Err(_) if ampere => crate::ptx::KERNELS_PTX_SM80.to_string(),
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load Qwen3.5 PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        let mma = (|| -> Option<[CudaFunction; 8]> {
            Some([
                module.load_function("q4_moe_upq_mma8_f32").ok()?,
                module.load_function("q4_moe_upq_mma16_f32").ok()?,
                module.load_function("q4_moe_upq_mma32_f32").ok()?,
                module.load_function("q4_moe_upq_mma64_f32").ok()?,
                module.load_function("q4_moe_down_mma8_f32").ok()?,
                module.load_function("q4_moe_down_mma16_f32").ok()?,
                module.load_function("q4_moe_down_mma32_f32").ok()?,
                module.load_function("q4_moe_down_mma64_f32").ok()?,
            ])
        })();
        Ok(Self {
            mma,
            moe_sort: f("q4_moe_sort_f32")?,
            moe_upq_grp: f("q4_moe_upq_grp_f32")?,
            moe_down_grp: f("q4_moe_down_grp_f32")?,
            moe_sum: f("q4_moe_sum_f32")?,
            norm: f("q4_hc_norm_f32")?,
            embed: f("q4_embed_rep_f32")?,
            combine: f("q4_hc_combine_f32")?,
            combine2: f("q4_hc_combine2_f32")?,
            gdn_conv: f("q4_gdn_conv_f32")?,
            gdn_conv_state: f("q4_gdn_conv_state_f32")?,
            gdn_scan: f("q35_gdn_scan_f32")?,
            gdn_prep: f("q35_gdn_prep_f32")?,
            gdn_scan_w: f("q35_gdn_scan_w_f32")?,
            gdn_norm: f("q35_gdn_norm_f32")?,
            route: f("q4_route_f32")?,
            router: f("q4_router_f32")?,
            moe_upq: f("q4_moe_upq_f32")?,
            moe_down_q: f("q4_moe_down_q_f32")?,
            moe_upq_nat: f("q4_moe_upq_nat_f32")?,
            moe_down_q_nat: f("q4_moe_down_q_nat_f32")?,
            sh_gu: f("q4_sh_gu_f32")?,
            gemv_q8: f("q4_gemv_q8_0_f32")?,
            silu_mul: f("q4_silu_mul_f32")?,
            attn_prep: f("q4_attn_prep_f32")?,
            attn: f("q4_attn_f32")?,
            kq_to_q8: f("q35_kq_to_q8_0")?,
            kq_to_q8_sb: f("q35_kq_to_q8_0_sb")?,
            attn_gate: f("q35_attn_gate_f32")?,
            l2_conv: f("l2_shortconv_f32")?,
            l2_conv_state: f("l2_shortconv_state_f32")?,
            l2_attn_prep: f("l2_attn_prep_f32")?,
            l2_route: f("l2_route_f32")?,
            l2_attn: f("l2_attn_f32")?,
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
    // Types the dense GEMM has no kernel for: keep the bytes, only the expert kernels read them (generic dequant).
    let mut padded = raw.to_vec();
    padded.extend_from_slice(&[0u8; 64]);
    Ok(QuantWeight { bytes: s.clone_htod(&padded)?, ty, n_in, n_out, out_scale: 1.0 })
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

/// Any tensor as host f32 (BF16 / F16 / F32 / quantized).
fn host_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    let n = t.n_elements() as usize;
    let row = t.dims[0] as usize;
    let rb = t.ty.bytes_for(row as u64);
    let raw = g.tensor_bytes(t)?;
    let mut out = vec![0.0f32; n];
    for r in 0..n / row {
        ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut out[r * row..(r + 1) * row])?;
    }
    Ok(out)
}

fn load_vec(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<CudaSlice<f32>> {
    let t = g.tensor(name).with_context(|| format!("tensor {name}"))?;
    if t.ty == GgmlType::F32 {
        return Ok(load_f32_vec(g, s, name)?.0);
    }
    Ok(s.clone_htod(&host_f32(g, name)?)?)
}

/// Host `[2 * nv, n_in]` f32 matrix: the `nv` beta rows then the `nv` alpha rows, both in value-head order. Qwen3.5
/// ships separate `ssm_beta` / `ssm_alpha`; Qwen3-Next one `ssm_ba` laid out per key head as `[beta(g) | alpha(g)]`
/// with `g = nv / nk` (llama.cpp `qwen3next.cpp`).
fn gather_ba(g: &Gguf, p: &str, cfg: &Q35Config) -> Result<(Vec<f32>, usize)> {
    let nv = cfg.gdn_v_heads;
    if cfg.fused_ba {
        let name = format!("{p}.ssm_ba.weight");
        let m = host_f32(g, &name)?;
        let n_in = g.tensor(&name)?.dims[0] as usize;
        ensure!(m.len() == 2 * nv * n_in, "{name}: unexpected size");
        let (nk, grp) = (cfg.gdn_k_heads, nv / cfg.gdn_k_heads);
        let mut out = vec![0.0f32; m.len()];
        for kh in 0..nk {
            for j in 0..grp {
                let b = (kh * 2 * grp + j) * n_in;
                let a = (kh * 2 * grp + grp + j) * n_in;
                let v = kh * grp + j;
                out[v * n_in..(v + 1) * n_in].copy_from_slice(&m[b..b + n_in]);
                out[(nv + v) * n_in..(nv + v + 1) * n_in].copy_from_slice(&m[a..a + n_in]);
            }
        }
        Ok((out, n_in))
    } else {
        let beta = host_f32(g, &format!("{p}.ssm_beta.weight"))?;
        let alpha = host_f32(g, &format!("{p}.ssm_alpha.weight"))?;
        let n_in = g.tensor(&format!("{p}.ssm_beta.weight"))?.dims[0] as usize;
        ensure!(beta.len() == nv * n_in && alpha.len() == nv * n_in, "{p}: ssm_beta / ssm_alpha size mismatch");
        let mut out = beta;
        out.extend_from_slice(&alpha);
        Ok((out, n_in))
    }
}

struct GdnW {
    qkv: QuantWeight,
    z: QuantWeight,
    /// `[beta | alpha]` as one f32 matrix `[2 * nv, hidden]`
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
}

struct SharedW {
    gate: QuantWeight,
    up: QuantWeight,
    down: QuantWeight,
    gate_inp: CudaSlice<f32>,
}

struct MoeW {
    router: QuantWeight,
    gate: Experts,
    up: Experts,
    down: Experts,
    shared: Option<SharedW>,
    /// selection bias of the sigmoid router (LFM2 `exp_probs_b`)
    bias: Option<CudaSlice<f32>>,
}

struct DenseW {
    gate: QuantWeight,
    up: QuantWeight,
    down: QuantWeight,
}

/// LFM2 gated short convolution (`in_proj` -> `[B | C | X]`, depthwise conv over `B * X`, `* C`, `out_proj`).
struct ConvW {
    in_proj: QuantWeight,
    /// `[hidden, l_cache]` (tap `l_cache - 1` is the current token)
    conv: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    out: QuantWeight,
}

enum Mixer {
    Gdn(Box<GdnW>),
    Attn(Box<AttnW>),
    Conv(Box<ConvW>),
}

enum Ffn {
    Moe(Box<MoeW>),
    Dense(Box<DenseW>),
}

struct Layer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    mixer: Mixer,
    ffn: Ffn,
}

fn load_layer(g: &Gguf, s: &Arc<CudaStream>, cfg: &Q35Config, i: usize) -> Result<Layer> {
    let p = format!("blk.{i}");
    let w = |n: &str| load_w(g, s, &format!("{p}.{n}"));
    let v = |n: &str| load_vec(g, s, &format!("{p}.{n}"));
    let attn_w = || -> Result<Mixer> {
        Ok(Mixer::Attn(Box::new(AttnW {
            q: w("attn_q.weight")?,
            k: w("attn_k.weight")?,
            v: w("attn_v.weight")?,
            o: w("attn_output.weight")?,
            q_norm: v("attn_q_norm.weight")?,
            k_norm: v("attn_k_norm.weight")?,
        })))
    };
    let mixer = if cfg.plain {
        if cfg.recurrent[i] {
            let hb = format!("{p}.shortconv.conv.bias");
            Mixer::Conv(Box::new(ConvW {
                in_proj: w("shortconv.in_proj.weight")?,
                conv: v("shortconv.conv.weight")?,
                bias: if g.has_tensor(&hb) { Some(load_vec(g, s, &hb)?) } else { None },
                out: w("shortconv.out_proj.weight")?,
            }))
        } else {
            attn_w()?
        }
    } else if cfg.recurrent[i] {
        let (ba, n_in) = gather_ba(g, &p, cfg)?;
        let bytes: Vec<u8> = ba.iter().flat_map(|x| x.to_le_bytes()).collect();
        let dt = if g.has_tensor(&format!("{p}.ssm_dt.bias")) {
            v("ssm_dt.bias")?
        } else {
            s.clone_htod(&vec![0.0f32; cfg.gdn_v_heads])?
        };
        Mixer::Gdn(Box::new(GdnW {
            qkv: w("attn_qkv.weight")?,
            z: w("attn_gate.weight")?,
            ba: QuantWeight::from_raw_slice(GgmlType::F32, &bytes, n_in, 2 * cfg.gdn_v_heads, s, IsqMode::None)?,
            conv: v("ssm_conv1d.weight")?,
            a_neg: v("ssm_a")?,
            dt,
            norm: v("ssm_norm.weight")?,
            out: w("ssm_out.weight")?,
        }))
    } else {
        attn_w()?
    };
    let ffn = if cfg.layer_is_dense(i) {
        Ffn::Dense(Box::new(DenseW {
            gate: w("ffn_gate.weight")?,
            up: w("ffn_up.weight")?,
            down: w("ffn_down.weight")?,
        }))
    } else {
        let shared = if cfg.n_ff_shared > 0 {
            Some(SharedW {
                gate: w("ffn_gate_shexp.weight")?,
                up: w("ffn_up_shexp.weight")?,
                down: w("ffn_down_shexp.weight")?,
                gate_inp: v("ffn_gate_inp_shexp.weight")?,
            })
        } else {
            None
        };
        let bn = format!("{p}.exp_probs_b.bias");
        Ffn::Moe(Box::new(MoeW {
            router: w("ffn_gate_inp.weight")?,
            gate: load_experts(g, s, &format!("{p}.ffn_gate_exps.weight"))?,
            up: load_experts(g, s, &format!("{p}.ffn_up_exps.weight"))?,
            down: load_experts(g, s, &format!("{p}.ffn_down_exps.weight"))?,
            shared,
            bias: if g.has_tensor(&bn) { Some(load_vec(g, s, &bn)?) } else { None },
        }))
    };
    let ffn_norm_name =
        if g.has_tensor(&format!("{p}.ffn_norm.weight")) { "ffn_norm.weight" } else { "post_attention_norm.weight" };
    Ok(Layer { attn_norm: v("attn_norm.weight")?, ffn_norm: v(ffn_norm_name)?, mixer, ffn })
}

// ---------------------------------------------------------------------------------------------
// State and scratch
// ---------------------------------------------------------------------------------------------

/// Per-expert `Q8_0` copies of one layer's gate / up / down matrices (rebuilt from the resident K-quant weights for every
/// prefill chunk that is routed through the int8 tensor-core grouped GEMM) and their pointer tables.
struct PfMoe {
    #[allow(dead_code)]
    bufs: Vec<CudaSlice<u8>>,
    gate: CudaSlice<u64>,
    up: CudaSlice<u64>,
    down: CudaSlice<u64>,
}

/// Prefill Q8_0 expert copies: one shared scratch set (rebuilt for every chunk) plus, while spare VRAM lasts (keeping
/// `TLLM_Q35_PF_RESERVE_GB`, default 10, free), a persistent per-layer copy that is converted once.
#[derive(Default)]
struct PfCache {
    shared: Option<PfMoe>,
    map: std::collections::HashMap<u64, PfMoe>,
    left: Option<usize>,
}

struct GdnState {
    s: CudaSlice<f32>,
    conv: CudaSlice<f32>,
}

/// f16 `[pos, n_kv, head_dim]` K / V caches (bytes; the kernels read them as `u16`)
struct KvLayer {
    k: CudaSlice<u8>,
    v: CudaSlice<u8>,
}

/// Tokens per tensor-core MoE tile (16 once experts see enough tokens, see `mma16_min`).
const GROUP_NT: usize = 8;

/// Buffers of the batched concurrent-decode step (one row per sequence).
struct BatchBufs {
    n_max: usize,
    /// per-row position (`attn_prep` / attention read it)
    dpos: CudaSlice<u32>,
    logits: CudaSlice<f32>,
    arg: CudaSlice<u32>,
    samp_out: CudaSlice<f32>,
    inv_t: CudaSlice<f32>,
    seed: CudaSlice<u64>,
}

struct SeqState {
    /// execution lane (stream + scratch) of this sequence's decode steps
    lane: usize,
    len: usize,
    gdn: Vec<GdnState>,
    kv: Vec<KvLayer>,
    cap: usize,
}

struct Scratch {
    rows: usize,
    res: CudaSlice<f32>,
    xn: CudaSlice<f32>,
    blk: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    z: CudaSlice<f32>,
    ba: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    qn: CudaSlice<f32>,
    kn: CudaSlice<f32>,
    bd: CudaSlice<f32>,
    y_raw: CudaSlice<f32>,
    yn: CudaSlice<f32>,
    qfull: CudaSlice<f32>,
    kproj: CudaSlice<f32>,
    vproj: CudaSlice<f32>,
    qout: CudaSlice<f32>,
    aout: CudaSlice<f32>,
    logits_r: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    shg: CudaSlice<f32>,
    shu: CudaSlice<f32>,
    shm: CudaSlice<f32>,
    shout: CudaSlice<f32>,
    sgl: CudaSlice<f32>,
    ones: CudaSlice<f32>,
    tbl0: CudaSlice<u32>,
    cs: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    dpos: CudaSlice<u32>,
    emb_in: CudaSlice<f32>,
    arg_out: CudaSlice<u32>,
    samp_out: CudaSlice<f32>,
    samp_inv_t: CudaSlice<f32>,
    samp_seed: CudaSlice<u64>,
    // `ActQ8` int8 activations (40 bytes per 32 floats) feeding the dp4a GEMVs
    a_xn: CudaSlice<u8>,
    a_v: CudaSlice<u8>,
    a_shm: CudaSlice<u8>,
    a_mid: CudaSlice<u8>,
    // LFM2: dense FFN activations, the sequence length (decode attention) and the identity block table (16-token blocks)
    dg: CudaSlice<f32>,
    du: CudaSlice<f32>,
    dm: CudaSlice<f32>,
    a_dm: CudaSlice<u8>,
    dlen: CudaSlice<u32>,
    tbl: CudaSlice<u32>,
    /// router last-block counters (one per row, zero between launches)
    counter: CudaSlice<u32>,
    // expert-grouped MoE: pair permutation, (expert, start, count) tiles, tile count, per-pair down outputs
    perm: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    tmeta: CudaSlice<u32>,
    pair_out: CudaSlice<f32>,
}

impl Scratch {
    fn new(s: &Arc<CudaStream>, cfg: &Q35Config, rows: usize) -> Result<Self> {
        let f = |n: usize| -> Result<CudaSlice<f32>> { Ok(s.alloc_zeros::<f32>(n.max(1))?) };
        let act = |n: usize| -> Result<CudaSlice<u8>> { Ok(s.alloc_zeros::<u8>((n / 32).max(1) * 40)?) };
        let d = cfg.hidden;
        let nh_hd = cfg.n_heads * cfg.head_dim;
        Ok(Self {
            rows,
            res: f(rows * d)?,
            xn: f(rows * d)?,
            blk: f(rows * d)?,
            qkv: f(rows * cfg.conv_dim().max(if cfg.plain { 3 * d } else { 0 }))?,
            z: f(rows * cfg.value_dim())?,
            ba: f(rows * 2 * cfg.gdn_v_heads)?,
            conv_out: f(rows * cfg.conv_dim())?,
            qn: f(rows * cfg.gdn_k_heads * 128)?,
            kn: f(rows * cfg.gdn_k_heads * 128)?,
            bd: f(rows * 2 * cfg.gdn_v_heads)?,
            y_raw: f(rows * cfg.value_dim())?,
            yn: f(rows * cfg.value_dim().max(if cfg.plain { d } else { 0 }))?,
            qfull: f(rows * 2 * nh_hd)?,
            kproj: f(rows * cfg.kv_row())?,
            vproj: f(rows * cfg.kv_row())?,
            qout: f(rows * nh_hd)?,
            aout: f(rows * nh_hd)?,
            logits_r: f(rows * cfg.n_experts)?,
            ids: s.alloc_zeros::<u32>(rows * cfg.top_k)?,
            wts: f(rows * cfg.top_k)?,
            mid: f(rows * cfg.top_k * cfg.n_ff_exp)?,
            shg: f(rows * cfg.n_ff_shared)?,
            shu: f(rows * cfg.n_ff_shared)?,
            shm: f(rows * cfg.n_ff_shared)?,
            shout: f(rows * d)?,
            sgl: f(rows)?,
            ones: s.clone_htod(&vec![1.0f32; rows.max(1)])?,
            tbl0: s.clone_htod(&[0u32])?,
            cs: f(rows * cfg.rot)?,
            logits: f(cfg.vocab)?,
            dpos: s.alloc_zeros::<u32>(1)?,
            emb_in: f(rows * d)?,
            arg_out: s.alloc_zeros::<u32>(1)?,
            samp_out: f(SAMPLE_OUT_STRIDE)?,
            samp_inv_t: f(1)?,
            samp_seed: s.alloc_zeros::<u64>(1)?,
            a_xn: act(rows * d)?,
            a_v: act(rows * cfg.value_dim().max(nh_hd).max(if cfg.plain { d } else { 0 }))?,
            a_shm: act(rows * cfg.n_ff_shared)?,
            a_mid: act(rows * cfg.top_k * cfg.n_ff_exp)?,
            dg: f(rows * cfg.n_ff_dense)?,
            du: f(rows * cfg.n_ff_dense)?,
            dm: f(rows * cfg.n_ff_dense)?,
            a_dm: act(rows * cfg.n_ff_dense)?,
            dlen: s.alloc_zeros::<u32>(1)?,
            tbl: s.clone_htod(&(0..(cfg.max_context / 16 + 2) as u32).collect::<Vec<_>>())?,
            counter: s.alloc_zeros::<u32>(rows.max(1))?,
            perm: s.alloc_zeros::<u32>(rows * cfg.top_k)?,
            tiles: s.alloc_zeros::<u32>((cfg.n_experts + (rows * cfg.top_k).div_ceil(GROUP_NT) + 1) * 3)?,
            tmeta: s.alloc_zeros::<u32>(1)?,
            pair_out: f(rows * cfg.top_k * d)?,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

pub struct Q35LoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub max_rows: usize,
}

/// A parked execution lane: its own stream pair and (decode-sized) scratch, so decode steps of different sequences can
/// run concurrently on the GPU. The active lane's parts live in the backend's `s` / `s2` / `sc` fields.
struct Lane {
    s: Arc<CudaStream>,
    s2: Arc<CudaStream>,
    sc: Option<Scratch>,
}

pub struct Qwen35Backend {
    cfg: Q35Config,
    /// keeps the CUDA context alive for the buffers below
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    /// second stream (forked inside decode graphs: shared expert ‖ routed experts)
    s2: Arc<CudaStream>,
    k: Kernels,
    qk: Q35Kernels,
    layers: Vec<Layer>,
    out_norm: CudaSlice<f32>,
    lm_head: QuantWeight,
    gguf: Arc<Gguf>,
    seqs: HashMap<SeqId, SeqState>,
    sc: std::cell::RefCell<Option<Scratch>>,
    max_context: usize,
    max_rows: usize,
    prof: Option<std::cell::RefCell<Prof>>,
    /// decode CUDA graphs keyed by `(seq, kv capacity)`
    graphs: std::cell::RefCell<HashMap<(SeqId, usize), SendGraph>>,
    capturing: std::cell::Cell<bool>,
    graphs_broken: std::cell::Cell<bool>,
    skip: Vec<String>,
    pf_moe: std::cell::RefCell<PfCache>,
    pf_min: usize,
    /// smallest concurrent-decode batch served by one batched step (`TLLM_Q35_BATCH_MIN`; 0 = lanes only)
    batch_min: usize,
    no_bmmvq: bool,
    rs: Vec<Arc<CudaStream>>,
    /// set while a batched decode step runs: every `ActQ8` buffer holds valid int8 rows for all `m` rows
    batch_acts: std::cell::Cell<bool>,
    bb: std::cell::RefCell<Option<BatchBufs>>,
    group_min: usize,
    mma16_min: usize,
    n_lanes: usize,
    active: usize,
    lanes: Vec<Option<Lane>>,
    next_lane: usize,
}

struct SendGraph(CudaGraph);
// SAFETY: a graph exec is only launched from the one thread that owns the backend at a time.
unsafe impl Send for SendGraph {}

/// `TLLM_Q35_PROF=1`: sync-after-every-stage wall-clock profile of the single-token decode step.
#[derive(Default)]
struct Prof {
    last: Option<std::time::Instant>,
    acc: Vec<(&'static str, f64, u32)>,
}

fn bf16_row(src: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = f32::from_bits(((src[2 * i] as u32) | ((src[2 * i + 1] as u32) << 8)) << 16);
    }
}

/// `[m, rot]` rows of `cos[0..rot/2] | sin[0..rot/2]` for positions `pos0 + i`.
fn rope_table(pos0: usize, m: usize, rot: usize, theta: f64) -> Vec<f32> {
    let half = rot / 2;
    let mut out = vec![0.0f32; m * rot];
    for r in 0..m {
        let pos = (pos0 + r) as f64;
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f64) / rot as f64);
            let a = pos * freq;
            out[r * rot + i] = a.cos() as f32;
            out[r * rot + half + i] = a.sin() as f32;
        }
    }
    out
}

impl Qwen35Backend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: Q35Config, opts: Q35LoadOpts) -> Result<Self> {
        // llama.cpp is the reference: K-quant dense projections run the int8-activation `mmvq` kernels at every row
        // count (single decode 91 -> 124 tok/s on Ornith Q4_K_M, A5000); also what the batched multi-row decode needs
        crate::ptx::prefer_native_mmvq();
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // SAFETY: single stream per backend (event tracking only adds overhead and breaks graph capture).
        unsafe { ctx.disable_event_tracking() };
        let s = match ctx.new_stream() {
            Ok(ns) => ns,
            Err(_) => ctx.default_stream(),
        };
        let s2 = ctx.new_stream()?;
        let ctx_rs = ctx.clone();
        let mut k = Kernels::load(&ctx)?;
        k.set_stream(s.clone());
        let qk = Q35Kernels::load(&s)?;
        let g = Arc::new(Gguf::open(path.as_ref())?);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(load_layer(&g, &s, &cfg, i)?);
            if (i + 1) % 8 == 0 {
                tracing::info!("Qwen3.5: loaded {}/{} layers", i + 1, cfg.n_layers);
            }
        }
        let out_norm = load_vec(
            &g,
            &s,
            if g.has_tensor("output_norm.weight") { "output_norm.weight" } else { "token_embd_norm.weight" },
        )?;
        let lm_head =
            load_w(&g, &s, if g.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" })?;
        let max_rows = opts.max_rows.clamp(1, 8192);
        let sc = Scratch::new(&s, &cfg, max_rows)?;
        // prefill dense projections (Q4_K / Q6_K): dequantize to bf16 scratch + pipelined tensor-core GEMM
        if std::env::var_os("TLLM_Q35_NO_PIPE").is_none() {
            let h = cfg.hidden;
            let nhd = cfg.n_heads * cfg.head_dim;
            let w_elems = [
                h * cfg.conv_dim(),
                h * cfg.value_dim(),
                h * 2 * nhd,
                h * nhd,
                h * cfg.n_ff_dense,
                h * cfg.n_ff_shared,
                h * 3 * h * usize::from(cfg.plain),
            ]
            .into_iter()
            .max()
            .unwrap_or(0);
            let max_in = [h, cfg.value_dim(), nhd, cfg.n_ff_dense, cfg.n_ff_shared].into_iter().max().unwrap_or(h);
            if let Err(e) = k.reserve_gemm_pipe(w_elems, max_rows * max_in) {
                tracing::warn!(
                    "Qwen3.5: bf16 GEMM scratch unavailable ({e}); prefill projections use the tiled kernel"
                );
            }
        }
        Ok(Self {
            cfg,
            ctx,
            s,
            s2,
            k,
            qk,
            layers,
            out_norm,
            lm_head,
            gguf: g,
            seqs: HashMap::new(),
            sc: std::cell::RefCell::new(Some(sc)),
            max_context: opts.max_context,
            max_rows,
            prof: std::env::var("TLLM_Q35_PROF").is_ok().then(Default::default),
            graphs: Default::default(),
            capturing: std::cell::Cell::new(false),
            graphs_broken: std::cell::Cell::new(false),
            pf_moe: Default::default(),
            n_lanes: std::env::var("TLLM_Q35_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize).max(1),
            active: 0,
            lanes: Vec::new(),
            next_lane: 0,
            batch_min: std::env::var("TLLM_Q35_BATCH_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            no_bmmvq: std::env::var_os("TLLM_Q35_NO_BMMVQ").is_some(),
            rs: (0..8).map(|_| ctx_rs.new_stream()).collect::<std::result::Result<Vec<_>, _>>()?,
            batch_acts: std::cell::Cell::new(false),
            bb: Default::default(),
            group_min: std::env::var("TLLM_Q35_GROUP_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
            mma16_min: std::env::var("TLLM_Q35_MMA16_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(16),
            pf_min: std::env::var("TLLM_Q35_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(48),
            skip: std::env::var("TLLM_Q35_SKIP").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default(),
        })
    }

    fn new_state(&self) -> Result<SeqState> {
        let c = &self.cfg;
        let mut gdn = Vec::new();
        for r in &c.recurrent {
            if *r && c.plain {
                gdn.push(GdnState {
                    s: self.s.alloc_zeros::<f32>(1)?,
                    conv: self.s.alloc_zeros::<f32>(c.hidden * (c.l_cache - 1))?,
                });
            } else if *r {
                gdn.push(GdnState {
                    s: self.s.alloc_zeros::<f32>(c.gdn_v_heads * c.gdn_dim * c.gdn_dim)?,
                    conv: self.s.alloc_zeros::<f32>(c.conv_dim() * (c.conv_k - 1))?,
                });
            }
        }
        Ok(SeqState { lane: 0, len: 0, gdn, kv: Vec::new(), cap: 0 })
    }

    fn reset_state(&self, st: &mut SeqState) -> Result<()> {
        for g in &mut st.gdn {
            self.s.memset_zeros(&mut g.s)?;
            self.s.memset_zeros(&mut g.conv)?;
        }
        st.len = 0;
        Ok(())
    }

    /// Make the per-layer KV buffers hold `need` tokens (copying the old contents).
    fn ensure_cap(&self, st: &mut SeqState, need: usize) -> Result<()> {
        if need <= st.cap {
            return Ok(());
        }
        let c = &self.cfg;
        let new_cap = need.next_multiple_of(1024).max(st.cap * 2).min(c.max_context.max(need));
        let kvr = c.kv_row();
        let mut kv = Vec::with_capacity(c.n_attn_layers());
        for li in 0..c.n_attn_layers() {
            let mut nl = KvLayer {
                k: self.s.alloc_zeros::<u8>(new_cap * kvr * 2)?,
                v: self.s.alloc_zeros::<u8>(new_cap * kvr * 2)?,
            };
            if let Some(old) = st.kv.get(li) {
                let n = st.cap;
                self.s.memcpy_dtod(&old.k.slice(0..n * kvr * 2), &mut nl.k.slice_mut(0..n * kvr * 2))?;
                self.s.memcpy_dtod(&old.v.slice(0..n * kvr * 2), &mut nl.v.slice_mut(0..n * kvr * 2))?;
            }
            kv.push(nl);
        }
        st.kv = kv;
        st.cap = new_cap;
        // the new buffers were zero-filled / copied on this stream; the sequence's lane stream must see them
        self.s.synchronize()?;
        Ok(())
    }

    /// Make `lane` the active execution lane (`s` / `s2` / scratch / kernel stream).
    fn activate(&mut self, lane: usize) -> Result<()> {
        if lane == self.active {
            return Ok(());
        }
        while self.lanes.len() <= lane.max(self.active) {
            self.lanes.push(None);
        }
        let target = match self.lanes[lane].take() {
            Some(l) => l,
            None => {
                let (s, s2) = (self.ctx.new_stream()?, self.ctx.new_stream()?);
                let sc = Scratch::new(&s, &self.cfg, 1)?;
                s.synchronize()?;
                Lane { s, s2, sc: Some(sc) }
            }
        };
        let cur = Lane {
            s: std::mem::replace(&mut self.s, target.s),
            s2: std::mem::replace(&mut self.s2, target.s2),
            sc: self.sc.borrow_mut().take(),
        };
        *self.sc.borrow_mut() = target.sc;
        self.lanes[self.active] = Some(cur);
        self.active = lane;
        self.k.set_stream(self.s.clone());
        Ok(())
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<SeqState> {
        let mut st = match self.seqs.remove(&seq) {
            Some(st) => st,
            None => {
                let mut st = self.new_state()?;
                st.lane = self.next_lane % self.n_lanes;
                self.next_lane += 1;
                // the zero-fill ran on the active stream; other lanes' streams must see it
                self.s.synchronize()?;
                st
            }
        };
        if st.len == start_pos {
            return Ok(st);
        }
        if start_pos == 0 {
            self.reset_state(&mut st)?;
            return Ok(st);
        }
        bail!(
            "Qwen3.5 recurrent state of seq {seq} is at position {} but the forward starts at {start_pos}: \
             it cannot be rebuilt from a prefix-cache hit (run with prefix caching off)",
            st.len
        )
    }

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

    /// `TLLM_Q35_DUMP=1`: print per-row residual norms after every layer (lanes vs batched step comparison).
    fn dump_res(&self, sc: &Scratch, layer: usize, tag: &str, m: usize) {
        if std::env::var_os("TLLM_Q35_DUMP").is_none() {
            return;
        }
        let d = self.cfg.hidden;
        let _ = self.s.synchronize();
        if let Ok(h) = self.s.clone_dtoh(&sc.res.slice(0..m * d)) {
            for r in 0..m {
                let row = &h[r * d..(r + 1) * d];
                let n2: f64 = row.iter().map(|x| (*x as f64) * (*x as f64)).sum();
                eprintln!("DBG {tag} L{layer} r{r} norm {:.6} v {:.5} {:.5} {:.5}", n2.sqrt(), row[0], row[1], row[2]);
            }
        }
    }

    fn dump_buf(&self, buf: &CudaSlice<f32>, row_len: usize, tag: &str, m: usize) {
        if std::env::var_os("TLLM_Q35_DUMP").is_none() {
            return;
        }
        let _ = self.s.synchronize();
        if let Ok(h) = self.s.clone_dtoh(&buf.slice(0..m * row_len)) {
            for r in 0..m {
                let row = &h[r * row_len..(r + 1) * row_len];
                let n2: f64 = row.iter().map(|x| (*x as f64) * (*x as f64)).sum();
                eprintln!("DBG {tag} r{r} norm {:.7}", n2.sqrt());
            }
        }
    }

    fn skip(&self, stage: &str) -> bool {
        self.skip.iter().any(|s| s == stage)
    }

    /// Quantize `n` floats of `x` into `ActQ8` blocks (the int8 operand of the dp4a GEMVs).
    fn quant(&self, a: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.k.quantize_act_q8(a, x, (n / 32) as u32)
    }

    /// `y = W x`; at `m == 1` the pre-quantized `act` of `x` feeds the dp4a GEMV paths.
    fn mm(
        &self,
        w: &QuantWeight,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        act: &CudaSlice<u8>,
        m: usize,
    ) -> Result<()> {
        let a = if (m == 1 || self.batch_acts.get()) && w.n_in.is_multiple_of(32) { Some(act) } else { None };
        // batched concurrent decode: K-quant weights through the multi-column int8 `mmvq` kernels (one weight pass per
        // 8 rows) instead of the generic dequantizing GEMM
        if m > 1 && self.batch_acts.get() && m <= 64 && w.out_scale == 1.0 && !self.no_bmmvq {
            if let Some(a) = a {
                if self.k.gemm_mmvq_rows(y, &w.bytes, a, m as u32, w.n_in as u32, w.n_out as u32, w.ty)? {
                    return Ok(());
                }
            }
        }
        // unquantized projections (the fused GDN `ba` gates): the multi-row small-m GEMM reduces in a different order than
        // the single-row kernel; per-row launches keep every batched row bit-identical to single-stream decode
        if m > 1 && self.batch_acts.get() && matches!(w.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            self.k.gemv_gguf_rows(y, &w.bytes, x, m as u32, w.n_in as u32, w.n_out as u32, w.ty)?;
            if w.out_scale != 1.0 {
                self.k.scale(y, w.out_scale, (m * w.n_out) as u32)?;
            }
            return Ok(());
        }
        w.matmul(&self.k, y, x, a, m as u32)
    }

    /// Profile mark: attribute the time since the previous mark to `label` (only with `TLLM_Q35_PROF`).
    fn mark(&self, label: &'static str) {
        let Some(p) = self.prof.as_ref() else { return };
        let _ = self.s.synchronize();
        let now = std::time::Instant::now();
        let mut p = p.borrow_mut();
        if let Some(l) = p.last {
            let dt = now.duration_since(l).as_secs_f64() * 1e3;
            match p.acc.iter_mut().find(|e| e.0 == label) {
                Some(e) => {
                    e.1 += dt;
                    e.2 += 1;
                }
                None => p.acc.push((label, dt, 1)),
            }
        }
        p.last = Some(std::time::Instant::now());
    }

    fn prof_report(&self) {
        if let Some(p) = self.prof.as_ref() {
            let mut p = p.borrow_mut();
            let tot: f64 = p.acc.iter().map(|e| e.1).sum();
            eprintln!("PROF total {tot:.2} ms");
            for (l, t, n) in &p.acc {
                eprintln!(
                    "PROF {l:>14} {t:8.2} ms  {n:5} calls  {:6.1} us/call  {:4.1}%",
                    t * 1e3 / *n as f64,
                    t / tot * 100.0
                );
            }
            p.acc.clear();
            p.last = None;
        }
    }

    /// `xn = rms(res[row]) * gamma` and its `ActQ8` quantization (the `hc = 1` form of the hyper-connection norm).
    fn norm(&self, sc: &mut Scratch, gamma: &CudaSlice<f32>, m: usize) -> Result<()> {
        let (d, hc, eps) = (self.cfg.hidden as u32, 1u32, self.cfg.eps);
        let mut lb = self.s.launch_builder(&self.qk.norm);
        lb.arg(&mut sc.xn).arg(&mut sc.a_xn).arg(&sc.res).arg(gamma).arg(&d).arg(&hc).arg(&eps);
        // SAFETY: the kernel reads/writes within [m, d] buffers sized for `rows >= m`.
        unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        Ok(())
    }

    fn run_gdn(&self, sc: &mut Scratch, w: &GdnW, gs: &mut GdnState, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (cd, vd) = (c.conv_dim() as u32, c.value_dim());
        self.mm(&w.qkv, &mut sc.qkv, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.z, &mut sc.z, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.ba, &mut sc.ba, &sc.xn, &sc.a_xn, m)?;
        self.mark("gdn_proj");
        let kk = c.conv_k as u32;
        {
            let mut lb = self.s.launch_builder(&self.qk.gdn_conv);
            let upd = u32::from(m == 1);
            lb.arg(&mut sc.conv_out).arg(&sc.qkv).arg(&w.conv).arg(&mut gs.conv).arg(&cd).arg(&kk).arg(&cd).arg(&upd);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((cd.div_ceil(128), m as u32), 128)) }?;
        }
        if m > 1 {
            // (a single-row step shifts the history inside the conv kernel)
            let rows = m as u32;
            let mut lb = self.s.launch_builder(&self.qk.gdn_conv_state);
            lb.arg(&mut gs.conv).arg(&sc.qkv).arg(&rows).arg(&cd).arg(&kk).arg(&cd);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((cd.div_ceil(128), 1), 128)) }?;
        }
        self.mark("k_gdn_conv");
        if m >= 8 {
            // prefill: parallel per-token prep, then one warp per state row (no block syncs in the recurrence)
            let (rows, nk, nv) = (m as u32, c.gdn_k_heads as u32, c.gdn_v_heads as u32);
            let (qs, bs, eps) = (cd, 2 * nv, c.eps);
            let blocked = u32::from(c.blocked_heads);
            {
                let mut lb = self.s.launch_builder(&self.qk.gdn_prep);
                lb.arg(&mut sc.qn).arg(&mut sc.kn).arg(&mut sc.bd).arg(&sc.conv_out).arg(&sc.ba);
                lb.arg(&w.a_neg).arg(&w.dt).arg(&nk).arg(&nv).arg(&qs).arg(&bs);
                // SAFETY: buffers sized for `rows >= m`.
                unsafe { lb.launch(cfg1((rows, nk + 1), 128)) }?;
            }
            {
                let mut lb = self.s.launch_builder(&self.qk.gdn_scan_w);
                lb.arg(&mut sc.y_raw).arg(&sc.qn).arg(&sc.kn).arg(&sc.bd).arg(&sc.conv_out).arg(&mut gs.s);
                lb.arg(&rows).arg(&nk).arg(&nv).arg(&qs).arg(&blocked);
                // SAFETY: as above; 128-thread blocks, 4 state rows each.
                unsafe { lb.launch(cfg1((nv, 32), 128)) }?;
            }
            {
                let zs = vd as u32;
                let mut lb = self.s.launch_builder(&self.qk.gdn_norm);
                lb.arg(&mut sc.yn).arg(&mut sc.a_v).arg(&sc.y_raw).arg(&sc.z).arg(&w.norm);
                lb.arg(&nv).arg(&zs).arg(&eps);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((rows * nv, 1), 128)) }?;
            }
        } else {
            let (rows, nk, nv) = (m as u32, c.gdn_k_heads as u32, c.gdn_v_heads as u32);
            let (qs, bs, zs, zo, eps) = (cd, 2 * nv, vd as u32, 0u32, c.eps);
            let blocked = u32::from(c.blocked_heads);
            let mut lb = self.s.launch_builder(&self.qk.gdn_scan);
            lb.arg(&mut sc.yn).arg(&mut sc.a_v).arg(&sc.conv_out).arg(&sc.ba).arg(&w.a_neg).arg(&w.dt);
            lb.arg(&mut gs.s).arg(&sc.z).arg(&w.norm);
            lb.arg(&rows).arg(&nk).arg(&nv).arg(&qs).arg(&bs).arg(&zs).arg(&zo).arg(&eps).arg(&blocked);
            // SAFETY: as above; one block (16 warps) per value head.
            unsafe { lb.launch(cfg1((nv, 1), 512)) }?;
        }
        self.mark("k_gdn_scan");
        self.mm(&w.out, &mut sc.blk, &sc.yn, &sc.a_v, m)?;
        self.mark("gdn_out");
        Ok(())
    }

    /// LFM2 gated short convolution mixer.
    fn run_conv(&self, sc: &mut Scratch, w: &ConvW, gs: &mut GdnState, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, lc, rows) = (c.hidden as u32, c.l_cache as u32, m as u32);
        self.mm(&w.in_proj, &mut sc.qkv, &sc.xn, &sc.a_xn, m)?;
        self.mark("gdn_proj");
        {
            let null = 0u64;
            let mut lb = self.s.launch_builder(&self.qk.l2_conv);
            lb.arg(&mut sc.yn).arg(&sc.qkv).arg(&w.conv);
            match &w.bias {
                Some(b) => lb.arg(b),
                None => lb.arg(&null),
            };
            lb.arg(&gs.conv).arg(&h).arg(&lc);
            // SAFETY: buffers sized for `rows >= m`; `conv` is `[hidden, l_cache]`, the state `[(l_cache - 1), hidden]`.
            unsafe { lb.launch(cfg1((h.div_ceil(256), rows), 256)) }?;
        }
        {
            let mut lb = self.s.launch_builder(&self.qk.l2_conv_state);
            lb.arg(&mut gs.conv).arg(&sc.qkv).arg(&rows).arg(&h).arg(&lc);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((h.div_ceil(256), 1), 256)) }?;
        }
        self.mark("k_gdn_conv");
        if m == 1 {
            self.quant(&mut sc.a_v, &sc.yn, c.hidden)?;
        }
        self.mm(&w.out, &mut sc.blk, &sc.yn, &sc.a_v, m)?;
        self.mark("gdn_out");
        Ok(())
    }

    /// LFM2 ungated GQA attention (`head_dim` 64): prep kernel + the generic paged attention kernels over the
    /// contiguous cache viewed as one identity-mapped run of 16-token blocks.
    fn run_attn_l2(&self, sc: &mut Scratch, w: &AttnW, kv: &mut KvLayer, m: usize, pos0: usize) -> Result<()> {
        let c = &self.cfg;
        self.mm(&w.q, &mut sc.qfull, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.k, &mut sc.kproj, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.v, &mut sc.vproj, &sc.xn, &sc.a_xn, m)?;
        let (nh, nkv, hd, rotu, eps) = (c.n_heads as u32, c.n_kv as u32, c.head_dim as u32, c.rot as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.l2_attn_prep);
            lb.arg(&mut sc.qout).arg(&mut kv.k).arg(&mut kv.v).arg(&sc.qfull).arg(&sc.kproj).arg(&sc.vproj);
            lb.arg(&w.q_norm).arg(&w.k_norm).arg(&sc.cs).arg(&sc.dpos).arg(&nh).arg(&nkv).arg(&hd).arg(&rotu).arg(&eps);
            // SAFETY: the KV cache holds `pos0 + m` tokens (ensure_cap), scratch is sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, nh + 2 * nkv), hd)) }?;
        }
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        if m == 1 {
            let mut lb = self.s.launch_builder(&self.qk.l2_attn);
            lb.arg(&mut sc.aout)
                .arg(&sc.qout)
                .arg(&kv.k)
                .arg(&kv.v)
                .arg(&sc.dpos)
                .arg(&nh)
                .arg(&nkv)
                .arg(&hd)
                .arg(&scale);
            // SAFETY: the cache holds `pos0 + 1` tokens; one block per head.
            unsafe { lb.launch(cfg1((1, nh), 128)) }?;
            self.quant(&mut sc.a_v, &sc.aout, c.n_heads * c.head_dim)?;
        } else {
            self.k.paged_attn_prefill(
                &mut sc.aout,
                &sc.qout,
                &kv.k,
                &kv.v,
                &sc.tbl,
                pos0 as u32,
                m as u32,
                16,
                nh,
                nkv,
                hd,
                scale,
                0,
                0.0,
                0,
            )?;
        }
        self.mark("attn_core");
        self.mm(&w.o, &mut sc.blk, &sc.aout, &sc.a_v, m)?;
        Ok(())
    }

    /// Dense SwiGLU FFN (LFM2 leading layers).
    fn run_dense(&self, sc: &mut Scratch, w: &DenseW, m: usize) -> Result<()> {
        let nff = self.cfg.n_ff_dense as u32;
        self.mm(&w.gate, &mut sc.dg, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.up, &mut sc.du, &sc.xn, &sc.a_xn, m)?;
        {
            let mut lb = self.s.launch_builder(&self.qk.silu_mul);
            lb.arg(&mut sc.dm).arg(&sc.dg).arg(&sc.du).arg(&nff);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((nff.div_ceil(256), m as u32), 256)) }?;
        }
        if m == 1 || self.batch_acts.get() {
            self.quant(&mut sc.a_dm, &sc.dm, m * self.cfg.n_ff_dense)?;
        }
        self.mm(&w.down, &mut sc.blk, &sc.dm, &sc.a_dm, m)?;
        self.mark("dense_ffn");
        Ok(())
    }

    fn run_attn(&self, sc: &mut Scratch, w: &AttnW, kv: &mut KvLayer, m: usize, pos0: usize) -> Result<()> {
        let c = &self.cfg;
        self.mm(&w.q, &mut sc.qfull, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.k, &mut sc.kproj, &sc.xn, &sc.a_xn, m)?;
        self.mm(&w.v, &mut sc.vproj, &sc.xn, &sc.a_xn, m)?;
        self.dump_buf(&sc.xn, c.hidden, "lx", m);
        self.dump_buf(&sc.qfull, w.q.n_out, "lqf", m);
        self.dump_buf(&sc.kproj, w.k.n_out, "lkp", m);
        self.dump_buf(&sc.cs, c.rot, "lcs", m);
        let (nh, nkv, hd, rotu, eps) = (c.n_heads as u32, c.n_kv as u32, c.head_dim as u32, c.rot as u32, c.eps);
        {
            let mut lb = self.s.launch_builder(&self.qk.attn_prep);
            lb.arg(&mut sc.qout).arg(&mut kv.k).arg(&mut kv.v).arg(&sc.qfull).arg(&sc.kproj).arg(&sc.vproj);
            lb.arg(&w.q_norm).arg(&w.k_norm).arg(&sc.cs).arg(&sc.dpos).arg(&nh).arg(&nkv).arg(&hd).arg(&rotu).arg(&eps);
            // SAFETY: the KV cache holds `pos0 + m` tokens (ensure_cap), scratch is sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, nh + 2 * nkv), 256)) }?;
        }
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let flash = m >= 16
            && std::env::var_os("TLLM_Q35_NO_FLASH").is_none()
            && self.k.flash_prefill_contig_f16(
                &mut sc.aout,
                &sc.qout,
                &kv.k,
                &kv.v,
                &sc.tbl0,
                pos0 as u32,
                m as u32,
                nh,
                nkv,
                hd,
                scale,
            )?;
        if flash {
            let mut lb = self.s.launch_builder(&self.qk.attn_gate);
            lb.arg(&mut sc.aout).arg(&sc.qfull).arg(&nh);
            // SAFETY: `aout`/`qfull` hold `m` rows of `nh * 256` / `nh * 512` floats.
            unsafe { lb.launch(cfg1((m as u32, nh), 256)) }?;
        } else {
            let null = 0u64;
            let (n_sel, row0) = (0u32, 0u32);
            let mut lb = self.s.launch_builder(&self.qk.attn);
            lb.arg(&mut sc.aout).arg(&sc.qout).arg(&sc.qfull).arg(&kv.k).arg(&kv.v).arg(&null).arg(&n_sel);
            lb.arg(&sc.dpos).arg(&row0).arg(&nh).arg(&nkv).arg(&scale);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((m as u32, nh), 128)) }?;
        }
        self.mark("attn_core");
        self.dump_buf(&sc.qout, c.n_heads * c.head_dim, "lq", m);
        self.dump_buf(&sc.aout, c.n_heads * c.head_dim, "la", m);
        if m == 1 {
            self.quant(&mut sc.a_v, &sc.aout, c.n_heads * c.head_dim)?;
        }
        self.mm(&w.o, &mut sc.blk, &sc.aout, &sc.a_v, m)?;
        Ok(())
    }

    fn run_moe(&self, sc: &mut Scratch, w: &MoeW, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, nff, nsh) = (c.hidden as u32, c.n_ff_exp as u32, c.n_ff_shared as u32);
        let (ne, tk) = (c.n_experts as u32, c.top_k as u32);
        // single token: the shared expert runs on a second stream, concurrently with the routed experts
        let sh = w.shared.as_ref();
        let shared_q8 =
            sh.is_some_and(|x| x.gate.ty == GgmlType::Q8_0 && x.up.ty == GgmlType::Q8_0 && x.down.ty == GgmlType::Q8_0);
        let fast_shared = m == 1 && shared_q8;
        let par = fast_shared && std::env::var_os("TLLM_Q35_NO_PAR").is_none();
        let ss = if par { &self.s2 } else { &self.s };
        if let (true, Some(sh)) = (fast_shared, sh) {
            if par {
                self.s2.join(&self.s)?;
            }
            {
                let mut lb = ss.launch_builder(&self.qk.sh_gu);
                lb.arg(&mut sc.a_shm).arg(&sh.gate.bytes).arg(&sh.up.bytes).arg(&sc.a_xn).arg(&d);
                // SAFETY: buffers sized for the shared expert; one block per 32 rows.
                unsafe {
                    lb.launch(LaunchConfig { grid_dim: (nsh / 32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })
                }?;
            }
            {
                let mut lb = ss.launch_builder(&self.qk.gemv_q8);
                lb.arg(&mut sc.shout).arg(&sh.down.bytes).arg(&sc.a_shm).arg(&nsh).arg(&d);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((d.div_ceil(4), 1), 128)) }?;
            }
        }
        if c.plain {
            w.router.matmul(&self.k, &mut sc.logits_r, &sc.xn, None, m as u32)?;
            let null = 0u64;
            let (norm, scale, sig) = (u32::from(c.route_norm), c.route_scale, u32::from(c.route_sigmoid));
            let mut lb = self.s.launch_builder(&self.qk.l2_route);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r);
            match &w.bias {
                Some(b) => lb.arg(b),
                None => lb.arg(&null),
            };
            lb.arg(&ne).arg(&tk).arg(&norm).arg(&scale).arg(&sig);
            // SAFETY: buffers sized for `rows >= m`, `n_experts <= 256`.
            unsafe { lb.launch(cfg1((m as u32, 1), 32)) }?;
        } else if let (true, true, Some(sh)) =
            (m == 1 || (self.batch_acts.get() && m <= 64), w.router.ty == GgmlType::F32, sh)
        {
            // fused router (one row per grid.y). The batched decode step uses it too so every row routes bit-exactly like
            // a single-token step: a differently ordered f32 router dot flips near-tied experts and moves the logits ~6%.
            let mut lb = self.s.launch_builder(&self.qk.router);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&mut sc.sgl).arg(&mut sc.logits_r).arg(&mut sc.counter);
            lb.arg(&sc.xn).arg(&w.router.bytes).arg(&sh.gate_inp).arg(&ne).arg(&tk).arg(&d);
            // SAFETY: `counter` is zero between launches (the last block resets it); one counter per row.
            unsafe { lb.launch(cfg1((ne / 4, m as u32), 128)) }?;
        } else {
            w.router.matmul(&self.k, &mut sc.logits_r, &sc.xn, None, m as u32)?;
            let sh = sh.context("shared expert")?;
            let mut lb = self.s.launch_builder(&self.qk.route);
            lb.arg(&mut sc.ids).arg(&mut sc.wts).arg(&sc.logits_r).arg(&ne).arg(&tk);
            lb.arg(&mut sc.sgl).arg(&sc.xn).arg(&sh.gate_inp).arg(&d);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((m as u32, 1), 256)) }?;
        }
        self.mark("k_route");
        let grp_ty = |t: GgmlType| {
            matches!(t, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
        };
        let grouped = m >= self.group_min
            && grp_ty(w.gate.ty)
            && grp_ty(w.up.ty)
            && grp_ty(w.down.ty)
            && nff.is_multiple_of(256)
            && d.is_multiple_of(256)
            && ne <= 256
            && std::env::var_os("TLLM_Q35_NO_GROUP").is_none();
        if grouped {
            self.run_moe_grouped(sc, w, m)?;
        } else if m >= self.pf_min && self.k.moe_w8a8_supports(&[GgmlType::Q8_0], c.hidden, c.n_ff_exp, c.n_experts) {
            self.run_moe_prefill(sc, w, m)?;
        } else {
            let (tyg, tyu) = (w.gate.ty as u32, w.up.ty as u32);
            let dp = |t: GgmlType| {
                matches!(t, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
            };
            let f_up = if dp(w.gate.ty) && dp(w.up.ty) { &self.qk.moe_upq } else { &self.qk.moe_upq_nat };
            let mut lb = self.s.launch_builder(f_up);
            lb.arg(&mut sc.mid).arg(&mut sc.a_mid).arg(&sc.a_xn).arg(&sc.xn).arg(&sc.ids);
            lb.arg(&w.gate.ptrs).arg(&w.up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu);
            // SAFETY: as above; expert pointer tables hold `n_experts` valid device pointers.
            unsafe { lb.launch(cfg1((nff / 32, (m * c.top_k) as u32), 512)) }?;
            self.mark("k_moe_up");
            let ty = w.down.ty as u32;
            let f_dn = if dp(w.down.ty) { &self.qk.moe_down_q } else { &self.qk.moe_down_q_nat };
            let mut lb = self.s.launch_builder(f_dn);
            lb.arg(&mut sc.blk).arg(&sc.a_mid).arg(&sc.mid).arg(&sc.ids).arg(&sc.wts).arg(&w.down.ptrs);
            lb.arg(&nff).arg(&d).arg(&tk).arg(&ty);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((d / 4, m as u32), 256)) }?;
        }
        self.mark("moe_experts");
        if let (false, Some(sh)) = (fast_shared, sh) {
            self.mm(&sh.gate, &mut sc.shg, &sc.xn, &sc.a_xn, m)?;
            self.mm(&sh.up, &mut sc.shu, &sc.xn, &sc.a_xn, m)?;
            {
                let mut lb = self.s.launch_builder(&self.qk.silu_mul);
                lb.arg(&mut sc.shm).arg(&sc.shg).arg(&sc.shu).arg(&nsh);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((nsh.div_ceil(256), m as u32), 256)) }?;
            }
            if m == 1 || self.batch_acts.get() {
                self.quant(&mut sc.a_shm, &sc.shm, m * c.n_ff_shared)?;
            }
            self.mm(&sh.down, &mut sc.shout, &sc.shm, &sc.a_shm, m)?;
        }
        if par {
            self.s.join(&self.s2)?;
        }
        self.mark("moe_shared");
        Ok(())
    }

    /// Expert-grouped routed MoE straight on the native GGUF quant blocks: pairs sorted by expert into tiles of 8 / 16
    /// tokens, gate+up+silu on int8 tensor cores (dp4a fallback pre-sm_80), then down and the routed-weight sum.
    /// Each expert weight row is decoded once per tile instead of once per token.
    fn run_moe_grouped(&self, sc: &mut Scratch, w: &MoeW, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, nff) = (c.hidden as u32, c.n_ff_exp as u32);
        let (ne, tk) = (c.n_experts as u32, c.top_k as u32);
        let pairs = (m * c.top_k) as u32;
        let mma = self.qk.mma.as_ref().filter(|_| std::env::var_os("TLLM_Q35_NO_MMA").is_none());
        // token tile: widest that experts still fill on average (every weight row is re-read once per tile)
        let avg = pairs as usize / c.n_experts.max(1);
        let forced: Option<usize> = std::env::var("TLLM_Q35_MMA_TI").ok().and_then(|v| v.parse().ok());
        let ti: usize = if mma.is_none() {
            0
        } else if let Some(t) = forced {
            t.min(3)
        } else if m < self.mma16_min {
            0
        } else if avg >= 48 {
            3
        } else if avg >= 24 {
            2
        } else {
            1
        };
        let nt: u32 = (GROUP_NT << ti) as u32;
        let bound = ne as usize + (pairs as usize).div_ceil(nt as usize) + 1;
        {
            let mut lb = self.s.launch_builder(&self.qk.moe_sort);
            lb.arg(&mut sc.perm).arg(&mut sc.tiles).arg(&mut sc.tmeta).arg(&sc.ids).arg(&ne).arg(&pairs).arg(&nt);
            // SAFETY: `ne <= 256`; tile table sized for `ne + pairs / nt + 1` tiles.
            unsafe { lb.launch(cfg1((1, 1), 1024)) }?;
        }
        self.mark("k_moe_sort");
        {
            let (tyg, tyu) = (w.gate.ty as u32, w.up.ty as u32);
            let (f, block, rows) = match mma {
                Some(f) => (&f[ti], 64, 32),
                None => (&self.qk.moe_upq_grp, 256, 32),
            };
            let mut lb = self.s.launch_builder(f);
            lb.arg(&mut sc.a_mid).arg(&sc.a_xn).arg(&sc.perm).arg(&sc.tiles).arg(&sc.tmeta);
            lb.arg(&w.gate.ptrs).arg(&w.up.ptrs).arg(&d).arg(&nff).arg(&tk).arg(&tyg).arg(&tyu);
            // SAFETY: tiles past `tmeta[0]` exit; activation / pointer tables sized as in the per-pair path.
            unsafe { lb.launch(cfg1((nff / rows, bound as u32), block)) }?;
        }
        self.mark("k_moe_up");
        {
            let ty = w.down.ty as u32;
            let (f, block, rows) = match mma {
                Some(f) => (&f[4 + ti], 128, 64),
                None => (&self.qk.moe_down_grp, 256, 16),
            };
            let mut lb = self.s.launch_builder(f);
            lb.arg(&mut sc.pair_out).arg(&sc.a_mid).arg(&sc.perm).arg(&sc.tiles).arg(&sc.tmeta);
            lb.arg(&w.down.ptrs).arg(&nff).arg(&d).arg(&ty);
            // SAFETY: as above.
            unsafe { lb.launch(cfg1((d / rows, bound as u32), block)) }?;
        }
        {
            let mut lb = self.s.launch_builder(&self.qk.moe_sum);
            lb.arg(&mut sc.blk).arg(&sc.pair_out).arg(&sc.wts).arg(&d).arg(&tk);
            // SAFETY: `pair_out` holds `m * top_k` rows of `d`.
            unsafe { lb.launch(cfg1((d.div_ceil(256), m as u32), 256)) }?;
        }
        Ok(())
    }

    /// Prefill MoE: re-encode the layer's experts as `Q8_0` and run the grouped int8 tensor-core GEMM (vLLM `fused_moe`
    /// style: pairs sorted by expert into 32-pair tiles, gate/up + silu + down, routed-weight sum in the epilogue).
    fn run_moe_prefill(&self, sc: &mut Scratch, w: &MoeW, m: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, nff, ne) = (c.hidden, c.n_ff_exp, c.n_experts);
        let q8 = |rows: usize, n_in: usize| rows * (n_in / 32) * 34 + 64;
        let need: usize = ne * (2 * q8(nff, d) + q8(d, nff));
        let alloc = || -> Result<PfMoe> {
            let mut bufs = Vec::with_capacity(3 * ne);
            let mut ptrs: [Vec<u64>; 3] = [vec![], vec![], vec![]];
            for (i, (rows, n_in)) in [(nff, d), (nff, d), (d, nff)].into_iter().enumerate() {
                for _ in 0..ne {
                    let b = self.s.alloc_zeros::<u8>(q8(rows, n_in))?;
                    ptrs[i].push(b.device_ptr(&self.s).0);
                    bufs.push(b);
                }
            }
            Ok(PfMoe {
                bufs,
                gate: self.s.clone_htod(&ptrs[0])?,
                up: self.s.clone_htod(&ptrs[1])?,
                down: self.s.clone_htod(&ptrs[2])?,
            })
        };
        let mut st = self.pf_moe.borrow_mut();
        let key = w.gate.ptrs.device_ptr(&self.s).0;
        let mut need_conv = true;
        if st.map.contains_key(&key) {
            need_conv = false;
        } else {
            if st.left.is_none() {
                let gb: f64 = std::env::var("TLLM_Q35_PF_RESERVE_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0);
                let free = self.s.context().mem_get_info().map(|(f, _)| f).unwrap_or(0);
                st.left = Some(free.saturating_sub((gb * (1u64 << 30) as f64) as usize));
            }
            if st.left.unwrap_or(0) >= need {
                let e = alloc()?;
                st.map.insert(key, e);
                st.left = st.left.map(|l| l - need);
            } else if st.shared.is_none() {
                st.shared = Some(alloc()?);
            }
        }
        let st = &*st;
        let pf = st.map.get(&key).or(st.shared.as_ref()).context("prefill buffers")?;
        let conv = |dst: &CudaSlice<u64>, e: &Experts, n_in: usize, rows: usize| -> Result<()> {
            let (ni, nr, ty) = (n_in as u32, rows as u32, e.ty as u32);
            let sb = matches!(e.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && n_in.is_multiple_of(256);
            let mut lb = self.s.launch_builder(if sb { &self.qk.kq_to_q8_sb } else { &self.qk.kq_to_q8 });
            lb.arg(dst).arg(&e.ptrs).arg(&ni).arg(&nr).arg(&ty);
            let gx = ((rows * (n_in / if sb { 256 } else { 32 })).div_ceil(8)) as u32;
            // SAFETY: every expert matrix of both tables holds `rows * n_in` elements of its type.
            unsafe { lb.launch(cfg1((gx, ne as u32), 256)) }?;
            Ok(())
        };
        let native = |e: &Experts| e.ty == GgmlType::Q8_0;
        let (gate_p, up_p, down_p) = (
            if native(&w.gate) { &w.gate.ptrs } else { &pf.gate },
            if native(&w.up) { &w.up.ptrs } else { &pf.up },
            if native(&w.down) { &w.down.ptrs } else { &pf.down },
        );
        if need_conv && !native(&w.gate) {
            conv(&pf.gate, &w.gate, d, nff)?;
        }
        if need_conv && !native(&w.up) {
            conv(&pf.up, &w.up, d, nff)?;
        }
        if need_conv && !native(&w.down) {
            conv(&pf.down, &w.down, nff, d)?;
        }
        self.mark("pf_convert");
        self.s.memset_zeros(&mut sc.blk.slice_mut(0..m * d))?;
        let q8 = GgmlType::Q8_0;
        self.k.moe_prefill_w8a8(
            &mut sc.blk,
            &sc.xn,
            &sc.ids,
            &sc.wts,
            up_p,
            Some(gate_p),
            down_p,
            0,
            ne as u32,
            m,
            c.top_k,
            d,
            nff,
            (q8, q8, q8),
            0,
            0.0,
        )?;
        self.mark("pf_moe");
        Ok(())
    }

    /// `res += blk` (mixer output).
    fn add_mixer(&self, sc: &mut Scratch, m: usize) -> Result<()> {
        let (d, hc) = (self.cfg.hidden as u32, 1u32);
        let mut lb = self.s.launch_builder(&self.qk.combine);
        lb.arg(&mut sc.res).arg(&sc.blk).arg(&sc.ones).arg(&d).arg(&hc);
        // SAFETY: buffers sized for `rows >= m`.
        unsafe { lb.launch(cfg1((d.div_ceil(256), m as u32), 256)) }?;
        Ok(())
    }

    /// `res += blk + sigmoid(sgl) * shout` (routed output plus the gated shared expert).
    fn add_ffn(&self, sc: &mut Scratch, m: usize) -> Result<()> {
        let (d, hc) = (self.cfg.hidden as u32, 1u32);
        let mut lb = self.s.launch_builder(&self.qk.combine2);
        lb.arg(&mut sc.res).arg(&sc.blk).arg(&sc.shout).arg(&sc.sgl).arg(&sc.ones).arg(&d).arg(&hc);
        // SAFETY: buffers sized for `rows >= m`.
        unsafe { lb.launch(cfg1((d.div_ceil(256), m as u32), 256)) }?;
        Ok(())
    }

    /// Upload everything a step reads from the host: embeddings, rope table, the chunk start position. After this the
    /// device step touches no host memory, so a decode step can be replayed as a CUDA graph.
    fn upload_inputs(&self, sc: &mut Scratch, tokens: &[u32], start_pos: usize) -> Result<()> {
        let c = &self.cfg;
        let emb = self.embed_rows(tokens)?;
        self.s.memcpy_htod(&emb, &mut sc.emb_in.slice_mut(0..emb.len()))?;
        let cs = rope_table(start_pos, tokens.len(), c.rot, c.rope_theta);
        self.s.memcpy_htod(&cs, &mut sc.cs.slice_mut(0..cs.len()))?;
        self.s.memcpy_htod(&[start_pos as u32], &mut sc.dpos)?;
        self.s.memcpy_htod(&[start_pos as u32 + 1], &mut sc.dlen)?;
        Ok(())
    }

    /// Every launch of one chunk (no host reads or allocations: capturable into a CUDA graph for `m == 1`).
    fn device_step(&self, sc: &mut Scratch, st: &mut SeqState, m: usize, need_logits: bool) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, 1u32);
        self.mark("start");
        {
            let mut lb = self.s.launch_builder(&self.qk.embed);
            lb.arg(&mut sc.res).arg(&sc.emb_in).arg(&d).arg(&hc);
            // SAFETY: buffers sized for `rows >= m`.
            unsafe { lb.launch(cfg1((d.div_ceil(256), m as u32), 256)) }?;
        }
        self.mark("host_embed");
        let (mut gi, mut ai) = (0usize, 0usize);
        for layer in self.layers.iter() {
            self.norm(sc, &layer.attn_norm, m)?;
            self.mark("norm");
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    if !self.skip("gdn") {
                        self.run_gdn(sc, w, &mut st.gdn[gi], m)?;
                    }
                    gi += 1;
                }
                Mixer::Attn(w) => {
                    if !self.skip("attn") {
                        if c.plain {
                            self.run_attn_l2(sc, w, &mut st.kv[ai], m, st.len)?;
                        } else {
                            self.run_attn(sc, w, &mut st.kv[ai], m, st.len)?;
                        }
                    }
                    ai += 1;
                }
                Mixer::Conv(w) => {
                    if !self.skip("gdn") {
                        self.run_conv(sc, w, &mut st.gdn[gi], m)?;
                    }
                    gi += 1;
                }
            }
            self.mark("mixer");
            self.add_mixer(sc, m)?;
            self.dump_res(sc, gi + ai, "l1", m);
            self.norm(sc, &layer.ffn_norm, m)?;
            self.mark("norm");
            match &layer.ffn {
                Ffn::Moe(w) => {
                    if !self.skip("moe") {
                        self.run_moe(sc, w, m)?;
                    }
                    if w.shared.is_some() {
                        self.add_ffn(sc, m)?;
                    } else {
                        self.add_mixer(sc, m)?;
                    }
                }
                Ffn::Dense(w) => {
                    self.run_dense(sc, w, m)?;
                    self.add_mixer(sc, m)?;
                }
            }
            self.mark("combine");
            self.dump_res(sc, gi + ai, "l", m);
        }
        if !need_logits {
            return Ok(());
        }
        // final norm on the last row, then the LM head
        {
            let (hcn, eps) = (1u32, c.eps);
            let last = sc.res.slice((m - 1) * c.hidden..m * c.hidden);
            let mut lb = self.s.launch_builder(&self.qk.norm);
            lb.arg(&mut sc.xn).arg(&mut sc.a_xn).arg(&last).arg(&self.out_norm).arg(&d).arg(&hcn).arg(&eps);
            // SAFETY: one row in, one row out.
            unsafe { lb.launch(cfg1((1, 1), 256)) }?;
        }
        self.mark("head_norm");
        self.mm(&self.lm_head, &mut sc.logits, &sc.xn, &sc.a_xn, 1)?;
        self.mark("lm_head");
        Ok(())
    }

    /// Replay (capturing first if needed) the decode graph of `seq` at the current KV capacity.
    fn decode_graph(&self, sc: &mut Scratch, seq: SeqId, st: &mut SeqState) -> Result<bool> {
        let key = (seq, st.cap);
        if !self.graphs.borrow().contains_key(&key) {
            self.capturing.set(true);
            let begin = self.s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
            let (rec, cap) = match begin {
                Ok(()) => {
                    let rec = self.device_step(sc, st, 1, true);
                    (rec, self.s.end_capture(sys::CUgraphInstantiate_flags(0)))
                }
                Err(e) => (Err(e.into()), Ok(None)),
            };
            self.capturing.set(false);
            let g = match (rec, cap) {
                (Ok(()), Ok(Some(g))) => {
                    g.upload()?;
                    g
                }
                (rec, cap) => {
                    tracing::warn!(
                        "Qwen3.5 decode graph capture failed ({:?} / {:?}); running eagerly",
                        rec.err(),
                        cap.err()
                    );
                    self.graphs_broken.set(true);
                    return Ok(false);
                }
            };
            let mut gr = self.graphs.borrow_mut();
            if gr.len() >= 16 {
                if let Some(k) = gr.keys().next().copied() {
                    gr.remove(&k);
                }
            }
            tracing::info!("Qwen3.5 decode graph captured (seq {seq}, cap {})", st.cap);
            gr.insert(key, SendGraph(g));
        }
        self.graphs.borrow().get(&key).context("graph vanished")?.0.launch()?;
        Ok(true)
    }

    /// One chunk of one sequence through all layers.
    fn run_chunk(&mut self, seq: SeqId, tokens: &[u32], start_pos: usize, want: &Want) -> Result<Out> {
        let m = tokens.len();
        ensure!(m >= 1 && m <= self.max_rows, "chunk of {m} rows (max {})", self.max_rows);
        let mut st = self.ensure_state(seq, start_pos)?;
        // chunks of several rows need the full-size scratch of lane 0; single-row decode steps use the sequence's lane
        self.activate(if m == 1 { st.lane } else { 0 })?;
        let r = self.run_chunk_inner(seq, &mut st, tokens, start_pos, want);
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
        seq: SeqId,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        want: &Want,
    ) -> Result<Out> {
        self.ensure_cap(st, start_pos + tokens.len())?;
        let mut sc = self.sc.borrow_mut().take().expect("scratch in use");
        let out = self.run_chunk_scratch(&mut sc, seq, st, tokens, start_pos, want);
        *self.sc.borrow_mut() = Some(sc);
        out
    }

    fn run_chunk_scratch(
        &self,
        sc: &mut Scratch,
        seq: SeqId,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        want: &Want,
    ) -> Result<Out> {
        self.launch_chunk(sc, seq, st, tokens, start_pos, want)?;
        self.collect_chunk(sc, want, tokens.len())
    }

    /// Enqueue everything of one chunk (inputs, the device step / decode graph, argmax / sampling kernels) without
    /// waiting for the GPU.
    fn launch_chunk(
        &self,
        sc: &mut Scratch,
        seq: SeqId,
        st: &mut SeqState,
        tokens: &[u32],
        start_pos: usize,
        want: &Want,
    ) -> Result<()> {
        let c = &self.cfg;
        let m = tokens.len();
        let need_logits = !matches!(want, Want::None);
        ensure!(m <= sc.rows, "chunk of {m} rows on a lane with {} rows of scratch", sc.rows);
        self.upload_inputs(sc, tokens, start_pos)?;
        let graphed = m == 1
            && need_logits
            && self.prof.is_none()
            && !self.graphs_broken.get()
            && std::env::var_os("TLLM_Q35_NO_GRAPH").is_none();
        let replayed = graphed && self.decode_graph(sc, seq, st)?;
        if !replayed {
            self.device_step(sc, st, m, need_logits)?;
        }
        if !need_logits {
            return Ok(());
        }
        let v = c.vocab;
        match want {
            Want::Greedy => self.k.argmax_rows(&mut sc.arg_out, &sc.logits, 1, v as u32)?,
            Want::Sample(rs) if self.k.has_sample_candidates() => {
                let inv_t = [rs.inv_temperature()];
                let seed = [rs.seed];
                self.s.memcpy_htod(&inv_t, &mut sc.samp_inv_t)?;
                self.s.memcpy_htod(&seed, &mut sc.samp_seed)?;
                self.k.sample_candidates(
                    &mut sc.samp_out,
                    &sc.logits,
                    &sc.samp_inv_t,
                    &sc.samp_seed,
                    1,
                    v as u32,
                    v as u32,
                    128,
                )?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Wait for the chunk launched by [`Self::launch_chunk`] and read its result back.
    fn collect_chunk(&self, sc: &mut Scratch, want: &Want, _m: usize) -> Result<Out> {
        if matches!(want, Want::None) {
            self.s.synchronize()?;
            return Ok(Out::None);
        }
        let v = self.cfg.vocab;
        let full = |sc: &Scratch| -> Result<Out> {
            let mut out = vec![0.0f32; v];
            self.s.memcpy_dtoh(&sc.logits, &mut out)?;
            self.s.synchronize()?;
            Ok(Out::Logits(out))
        };
        let out = match want {
            Want::Greedy => {
                let mut id = [0u32; 1];
                self.s.memcpy_dtoh(&sc.arg_out, &mut id)?;
                self.s.synchronize()?;
                Out::Greedy(id[0])
            }
            Want::Sample(rs) if self.k.has_sample_candidates() => {
                let mut row = vec![0.0f32; SAMPLE_OUT_STRIDE];
                self.s.memcpy_dtoh(&sc.samp_out.slice(0..SAMPLE_OUT_STRIDE), &mut row)?;
                self.s.synchronize()?;
                let cand = parse_sample_row(&row, v);
                if tllm_core::device_sample::plan(&cand, rs).is_some() {
                    Out::Cand(Box::new(cand))
                } else {
                    full(sc)?
                }
            }
            _ => full(sc)?,
        };
        self.mark("logits_dtoh");
        Ok(out)
    }

    /// One decode step (a single row) for every item, the sequences spread over the execution lanes so their kernels
    /// overlap on the GPU. Items that share a lane run in later rounds.
    fn forward_decode_batch(&mut self, items: &[ForwardItem], wants: &[Want]) -> Result<Vec<Out>> {
        let n = items.len();
        let mut res: Vec<Option<Out>> = (0..n).map(|_| None).collect();
        let mut pending: Vec<usize> = (0..n).collect();
        while !pending.is_empty() {
            let mut used = std::collections::HashSet::new();
            let (mut round, mut rest) = (Vec::new(), Vec::new());
            for &i in &pending {
                let lane = match self.seqs.get(&items[i].seq) {
                    Some(st) => st.lane,
                    None => self.next_lane % self.n_lanes,
                };
                if used.insert(lane) {
                    round.push(i);
                } else {
                    rest.push(i);
                }
            }
            let mut flight: Vec<(usize, SeqState)> = Vec::new();
            let mut failed: Option<anyhow::Error> = None;
            for &i in &round {
                let it = &items[i];
                let go = (|| -> Result<SeqState> {
                    let mut st = self.ensure_state(it.seq, it.start_pos)?;
                    self.activate(st.lane)?;
                    self.ensure_cap(&mut st, it.start_pos + 1)?;
                    let mut sc = self.sc.borrow_mut().take().expect("scratch in use");
                    let r = self.launch_chunk(&mut sc, it.seq, &mut st, &it.tokens, it.start_pos, &wants[i]);
                    *self.sc.borrow_mut() = Some(sc);
                    if let Err(e) = r {
                        st.len = usize::MAX;
                        self.seqs.insert(it.seq, st);
                        return Err(e);
                    }
                    Ok(st)
                })();
                match go {
                    Ok(st) => flight.push((i, st)),
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            for (i, mut st) in flight {
                let it = &items[i];
                self.activate(st.lane)?;
                let mut sc = self.sc.borrow_mut().take().expect("scratch in use");
                let r = self.collect_chunk(&mut sc, &wants[i], 1);
                *self.sc.borrow_mut() = Some(sc);
                match r {
                    Ok(o) => {
                        st.len = it.start_pos + 1;
                        res[i] = Some(o);
                    }
                    Err(e) => {
                        st.len = usize::MAX;
                        failed.get_or_insert(e);
                    }
                }
                self.seqs.insert(it.seq, st);
            }
            if let Some(e) = failed {
                return Err(e);
            }
            pending = rest;
        }
        Ok(res.into_iter().map(|o| o.expect("decode result")).collect())
    }

    // -------------------------------------------------------------------------------------------------------------
    // Batched concurrent decode: one row per sequence. Everything that reads weights (projections, the grouped MoE,
    // the shared expert, the LM head) runs once over all rows; only the per-sequence state kernels (conv / GDN scan /
    // KV attention) run per row on row views of the shared scratch.
    // -------------------------------------------------------------------------------------------------------------

    /// Side streams run the per-row state kernels of a batched step concurrently (tiny single-block launches).
    fn fork_rows(&self) -> Result<()> {
        for r in &self.rs {
            r.join(&self.s)?;
        }
        Ok(())
    }

    fn join_rows(&self) -> Result<()> {
        for r in &self.rs {
            self.s.join(r)?;
        }
        Ok(())
    }

    fn run_gdn_b(&self, sc: &mut Scratch, w: &GdnW, sts: &mut [SeqState], gi: usize, n: usize) -> Result<()> {
        let c = &self.cfg;
        let (cd, vd) = (c.conv_dim() as u32, c.value_dim());
        self.mm(&w.qkv, &mut sc.qkv, &sc.xn, &sc.a_xn, n)?;
        self.mm(&w.z, &mut sc.z, &sc.xn, &sc.a_xn, n)?;
        self.mm(&w.ba, &mut sc.ba, &sc.xn, &sc.a_xn, n)?;
        self.mark("b_gdn_proj");
        let (kk, one) = (c.conv_k as u32, 1u32);
        let (nk, nv) = (c.gdn_k_heads as u32, c.gdn_v_heads as u32);
        let (qs, bs, zs, zo, eps) = (cd, 2 * nv, vd as u32, 0u32, c.eps);
        let blocked = u32::from(c.blocked_heads);
        let (qkv_n, ba_n) = (w.qkv.n_out, w.ba.n_out);
        let av = vd / 32 * 40;
        self.fork_rows()?;
        for (r, st) in sts.iter_mut().enumerate().take(n) {
            let sr = &self.rs[r % self.rs.len()];
            let gs = &mut st.gdn[gi];
            {
                let mut co = sc.conv_out.slice_mut(r * cd as usize..(r + 1) * cd as usize);
                let qv = sc.qkv.slice(r * qkv_n..(r + 1) * qkv_n);
                let mut lb = sr.launch_builder(&self.qk.gdn_conv);
                lb.arg(&mut co).arg(&qv).arg(&w.conv).arg(&mut gs.conv).arg(&cd).arg(&kk).arg(&cd).arg(&one);
                // SAFETY: row views of buffers sized for `rows >= n`.
                unsafe { lb.launch(cfg1((cd.div_ceil(128), 1), 128)) }?;
            }
            {
                let mut yn = sc.yn.slice_mut(r * vd..(r + 1) * vd);
                let mut a_v = sc.a_v.slice_mut(r * av..(r + 1) * av);
                let co = sc.conv_out.slice(r * cd as usize..(r + 1) * cd as usize);
                let ba = sc.ba.slice(r * ba_n..(r + 1) * ba_n);
                let z = sc.z.slice(r * vd..(r + 1) * vd);
                let mut lb = sr.launch_builder(&self.qk.gdn_scan);
                lb.arg(&mut yn).arg(&mut a_v).arg(&co).arg(&ba).arg(&w.a_neg).arg(&w.dt);
                lb.arg(&mut gs.s).arg(&z).arg(&w.norm);
                lb.arg(&one).arg(&nk).arg(&nv).arg(&qs).arg(&bs).arg(&zs).arg(&zo).arg(&eps).arg(&blocked);
                // SAFETY: as above; one block (16 warps) per value head.
                unsafe { lb.launch(cfg1((nv, 1), 512)) }?;
            }
        }
        self.join_rows()?;
        self.mark("b_gdn_core");
        self.mm(&w.out, &mut sc.blk, &sc.yn, &sc.a_v, n)?;
        self.mark("b_gdn_out");
        Ok(())
    }

    fn run_conv_b(&self, sc: &mut Scratch, w: &ConvW, sts: &mut [SeqState], gi: usize, n: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, lc, one) = (c.hidden as u32, c.l_cache as u32, 1u32);
        let qn = w.in_proj.n_out;
        self.mm(&w.in_proj, &mut sc.qkv, &sc.xn, &sc.a_xn, n)?;
        let null = 0u64;
        self.fork_rows()?;
        for (r, st) in sts.iter_mut().enumerate().take(n) {
            let sr = &self.rs[r % self.rs.len()];
            let gs = &mut st.gdn[gi];
            let qv = sc.qkv.slice(r * qn..(r + 1) * qn);
            {
                let mut yn = sc.yn.slice_mut(r * c.hidden..(r + 1) * c.hidden);
                let mut lb = sr.launch_builder(&self.qk.l2_conv);
                lb.arg(&mut yn).arg(&qv).arg(&w.conv);
                match &w.bias {
                    Some(b) => lb.arg(b),
                    None => lb.arg(&null),
                };
                lb.arg(&gs.conv).arg(&h).arg(&lc);
                // SAFETY: row views; `conv` is `[hidden, l_cache]`, the state `[(l_cache - 1), hidden]`.
                unsafe { lb.launch(cfg1((h.div_ceil(256), 1), 256)) }?;
            }
            {
                let mut lb = sr.launch_builder(&self.qk.l2_conv_state);
                lb.arg(&mut gs.conv).arg(&qv).arg(&one).arg(&h).arg(&lc);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((h.div_ceil(256), 1), 256)) }?;
            }
        }
        self.join_rows()?;
        self.quant(&mut sc.a_v, &sc.yn, n * c.hidden)?;
        self.mm(&w.out, &mut sc.blk, &sc.yn, &sc.a_v, n)?;
        Ok(())
    }

    fn run_attn_b(
        &self,
        sc: &mut Scratch,
        bb: &BatchBufs,
        w: &AttnW,
        sts: &mut [SeqState],
        ai: usize,
        n: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        self.mm(&w.q, &mut sc.qfull, &sc.xn, &sc.a_xn, n)?;
        self.mm(&w.k, &mut sc.kproj, &sc.xn, &sc.a_xn, n)?;
        self.mm(&w.v, &mut sc.vproj, &sc.xn, &sc.a_xn, n)?;
        self.mark("b_attn_proj");
        self.dump_buf(&sc.xn, c.hidden, "bx", n);
        self.dump_buf(&sc.qfull, w.q.n_out, "bqf", n);
        self.dump_buf(&sc.kproj, w.k.n_out, "bkp", n);
        self.dump_buf(&sc.cs, c.rot, "bcs", n);
        let (nh, nkv, hd, rotu, eps) = (c.n_heads as u32, c.n_kv as u32, c.head_dim as u32, c.rot as u32, c.eps);
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let (qf_n, kp_n, vp_n, qo_n) = (w.q.n_out, w.k.n_out, w.v.n_out, c.n_heads * c.head_dim);
        let (null, n_sel, row0) = (0u64, 0u32, 0u32);
        self.fork_rows()?;
        for (r, st) in sts.iter_mut().enumerate().take(n) {
            let sr = &self.rs[r % self.rs.len()];
            let kv = &mut st.kv[ai];
            let dp = bb.dpos.slice(r..r + 1);
            let mut qo = sc.qout.slice_mut(r * qo_n..(r + 1) * qo_n);
            let qf = sc.qfull.slice(r * qf_n..(r + 1) * qf_n);
            let kp = sc.kproj.slice(r * kp_n..(r + 1) * kp_n);
            let vp = sc.vproj.slice(r * vp_n..(r + 1) * vp_n);
            let cs = sc.cs.slice(r * c.rot..(r + 1) * c.rot);
            {
                let mut lb = sr.launch_builder(if c.plain { &self.qk.l2_attn_prep } else { &self.qk.attn_prep });
                lb.arg(&mut qo).arg(&mut kv.k).arg(&mut kv.v).arg(&qf).arg(&kp).arg(&vp);
                lb.arg(&w.q_norm).arg(&w.k_norm).arg(&cs).arg(&dp).arg(&nh).arg(&nkv).arg(&hd).arg(&rotu).arg(&eps);
                let blk = if c.plain { hd } else { 256 };
                // SAFETY: the KV cache holds `pos + 1` tokens (ensure_cap); row views of `rows >= n` buffers.
                unsafe { lb.launch(cfg1((1, nh + 2 * nkv), blk)) }?;
            }
            let mut ao = sc.aout.slice_mut(r * qo_n..(r + 1) * qo_n);
            if c.plain {
                let mut lb = sr.launch_builder(&self.qk.l2_attn);
                lb.arg(&mut ao).arg(&mut qo).arg(&kv.k).arg(&kv.v).arg(&dp).arg(&nh).arg(&nkv).arg(&hd).arg(&scale);
                // SAFETY: as above; one block per head.
                unsafe { lb.launch(cfg1((1, nh), 128)) }?;
            } else {
                let mut lb = sr.launch_builder(&self.qk.attn);
                lb.arg(&mut ao).arg(&mut qo).arg(&qf).arg(&kv.k).arg(&kv.v).arg(&null).arg(&n_sel);
                lb.arg(&dp).arg(&row0).arg(&nh).arg(&nkv).arg(&scale);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((1, nh), 128)) }?;
            }
        }
        self.join_rows()?;
        self.mark("b_attn_core");
        self.dump_buf(&sc.qout, c.n_heads * c.head_dim, "bq", n);
        self.dump_buf(&sc.aout, c.n_heads * c.head_dim, "ba", n);
        self.quant(&mut sc.a_v, &sc.aout, n * qo_n)?;
        self.mm(&w.o, &mut sc.blk, &sc.aout, &sc.a_v, n)?;
        Ok(())
    }

    /// Every launch of one batched decode step: row `r` is the next token of sequence `sts[r]`.
    fn device_step_batch(&self, sc: &mut Scratch, bb: &mut BatchBufs, sts: &mut [SeqState], n: usize) -> Result<()> {
        let c = &self.cfg;
        let (d, hc) = (c.hidden as u32, 1u32);
        {
            let mut lb = self.s.launch_builder(&self.qk.embed);
            lb.arg(&mut sc.res).arg(&sc.emb_in).arg(&d).arg(&hc);
            // SAFETY: buffers sized for `rows >= n`.
            unsafe { lb.launch(cfg1((d.div_ceil(256), n as u32), 256)) }?;
        }
        let (mut gi, mut ai) = (0usize, 0usize);
        for layer in self.layers.iter() {
            self.norm(sc, &layer.attn_norm, n)?;
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    self.run_gdn_b(sc, w, sts, gi, n)?;
                    gi += 1;
                }
                Mixer::Attn(w) => {
                    self.run_attn_b(sc, bb, w, sts, ai, n)?;
                    ai += 1;
                }
                Mixer::Conv(w) => {
                    self.run_conv_b(sc, w, sts, gi, n)?;
                    gi += 1;
                }
            }
            self.mark("b_mixer");
            self.add_mixer(sc, n)?;
            self.dump_res(sc, gi + ai, "b1", n);
            self.norm(sc, &layer.ffn_norm, n)?;
            match &layer.ffn {
                Ffn::Moe(w) => {
                    self.run_moe(sc, w, n)?;
                    if w.shared.is_some() {
                        self.add_ffn(sc, n)?;
                    } else {
                        self.add_mixer(sc, n)?;
                    }
                }
                Ffn::Dense(w) => {
                    self.run_dense(sc, w, n)?;
                    self.add_mixer(sc, n)?;
                }
            }
            self.dump_res(sc, gi + ai, "b", n);
        }
        self.mark("b_layers");
        self.norm(sc, &self.out_norm, n)?;
        self.mm(&self.lm_head, &mut bb.logits, &sc.xn, &sc.a_xn, n)?;
        self.mark("b_head");
        Ok(())
    }

    /// One decode step for `items.len()` sequences as a single batched pass (see [`Self::device_step_batch`]).
    fn forward_decode_batched(&mut self, items: &[ForwardItem], wants: &[Want]) -> Result<Vec<Out>> {
        let n = items.len();
        self.activate(0)?;
        let mut sts: Vec<SeqState> = Vec::with_capacity(n);
        let mut err: Option<anyhow::Error> = None;
        for it in items {
            match self.ensure_state(it.seq, it.start_pos).and_then(|mut st| {
                self.ensure_cap(&mut st, it.start_pos + 1)?;
                Ok(st)
            }) {
                Ok(st) => sts.push(st),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        let r = match err {
            Some(e) => Err(e),
            None => self.run_batched(items, wants, &mut sts),
        };
        let ok = r.is_ok();
        for (i, mut st) in sts.into_iter().enumerate() {
            st.len = if ok { items[i].start_pos + 1 } else { usize::MAX };
            self.seqs.insert(items[i].seq, st);
        }
        r
    }

    fn run_batched(&self, items: &[ForwardItem], wants: &[Want], sts: &mut [SeqState]) -> Result<Vec<Out>> {
        let n = items.len();
        let c = &self.cfg;
        let mut bbm = self.bb.borrow_mut();
        if bbm.as_ref().is_none_or(|b| b.n_max < n) {
            let nm = n.max(32).min(self.max_rows);
            let s = &self.s;
            *bbm = Some(BatchBufs {
                n_max: nm,
                dpos: s.alloc_zeros::<u32>(nm)?,
                logits: s.alloc_zeros::<f32>(nm * c.vocab)?,
                arg: s.alloc_zeros::<u32>(nm)?,
                samp_out: s.alloc_zeros::<f32>(nm * SAMPLE_OUT_STRIDE)?,
                inv_t: s.alloc_zeros::<f32>(nm)?,
                seed: s.alloc_zeros::<u64>(nm)?,
            });
        }
        let bb = bbm.as_mut().unwrap();
        let mut sc = self.sc.borrow_mut().take().expect("scratch in use");
        let r = (|| -> Result<Vec<Out>> {
            ensure!(n <= sc.rows, "batch of {n} rows on {} rows of scratch", sc.rows);
            let toks: Vec<u32> = items.iter().map(|it| it.tokens[0]).collect();
            let emb = self.embed_rows(&toks)?;
            self.s.memcpy_htod(&emb, &mut sc.emb_in.slice_mut(0..emb.len()))?;
            let mut cs = Vec::with_capacity(n * c.rot);
            for it in items {
                cs.extend(rope_table(it.start_pos, 1, c.rot, c.rope_theta));
            }
            self.s.memcpy_htod(&cs, &mut sc.cs.slice_mut(0..cs.len()))?;
            let pos: Vec<u32> = items.iter().map(|it| it.start_pos as u32).collect();
            self.s.memcpy_htod(&pos, &mut bb.dpos.slice_mut(0..n))?;
            self.batch_acts.set(true);
            let st = self.device_step_batch(&mut sc, bb, sts, n);
            self.batch_acts.set(false);
            st?;
            let v = c.vocab as u32;
            let any_greedy = wants.iter().any(|w| matches!(w, Want::Greedy));
            let any_sample = wants.iter().any(|w| matches!(w, Want::Sample(_))) && self.k.has_sample_candidates();
            if any_greedy {
                self.k.argmax_rows(&mut bb.arg, &bb.logits, n as u32, v)?;
            }
            if any_sample {
                let inv: Vec<f32> =
                    wants.iter().map(|w| if let Want::Sample(rs) = w { rs.inv_temperature() } else { 1.0 }).collect();
                let seed: Vec<u64> = wants.iter().map(|w| if let Want::Sample(rs) = w { rs.seed } else { 0 }).collect();
                self.s.memcpy_htod(&inv, &mut bb.inv_t.slice_mut(0..n))?;
                self.s.memcpy_htod(&seed, &mut bb.seed.slice_mut(0..n))?;
                self.k.sample_candidates(&mut bb.samp_out, &bb.logits, &bb.inv_t, &bb.seed, n as u32, v, v, 128)?;
            }
            let mut ids = vec![0u32; n];
            if any_greedy {
                self.s.memcpy_dtoh(&bb.arg.slice(0..n), &mut ids)?;
            }
            self.s.synchronize()?;
            let mut outs = Vec::with_capacity(n);
            for (r, want) in wants.iter().enumerate() {
                let full = || -> Result<Out> {
                    let mut out = vec![0.0f32; c.vocab];
                    self.s.memcpy_dtoh(&bb.logits.slice(r * c.vocab..(r + 1) * c.vocab), &mut out)?;
                    self.s.synchronize()?;
                    Ok(Out::Logits(out))
                };
                outs.push(match want {
                    Want::Greedy => Out::Greedy(ids[r]),
                    Want::Sample(rs) if any_sample => {
                        let mut row = vec![0.0f32; SAMPLE_OUT_STRIDE];
                        let src = bb.samp_out.slice(r * SAMPLE_OUT_STRIDE..(r + 1) * SAMPLE_OUT_STRIDE);
                        self.s.memcpy_dtoh(&src, &mut row)?;
                        self.s.synchronize()?;
                        let cand = parse_sample_row(&row, c.vocab);
                        if tllm_core::device_sample::plan(&cand, rs).is_some() {
                            Out::Cand(Box::new(cand))
                        } else {
                            full()?
                        }
                    }
                    _ => full()?,
                });
            }
            Ok(outs)
        })();
        *self.sc.borrow_mut() = Some(sc);
        r
    }

    fn forward_wanted(&mut self, items: &[ForwardItem], wants: &[Want]) -> Result<Vec<Out>> {
        let decode_only =
            items.iter().zip(wants).all(|(it, w)| it.tokens.len() == 1 && it.need_logits && !matches!(w, Want::None));
        if items.len() > 1 && decode_only {
            let distinct = items.iter().map(|i| i.seq).collect::<std::collections::HashSet<_>>().len() == items.len();
            if self.batch_min > 0
                && items.len() >= self.batch_min
                && distinct
                && std::env::var_os("TLLM_Q35_NO_BATCH").is_none()
            {
                return self.forward_decode_batched(items, wants);
            }
            if self.n_lanes > 1 {
                return self.forward_decode_batch(items, wants);
            }
        }
        let mut out = Vec::new();
        for (it, want) in items.iter().zip(wants) {
            let mut done = 0usize;
            while done < it.tokens.len() {
                let n = (it.tokens.len() - done).min(self.max_rows);
                let last = done + n == it.tokens.len();
                let w = if last && it.need_logits { want } else { &Want::None };
                let r = self.run_chunk(it.seq, &it.tokens[done..done + n], it.start_pos + done, w)?;
                if !matches!(r, Out::None) {
                    out.push(r);
                }
                done += n;
            }
        }
        Ok(out)
    }
}

/// What a chunk should hand back.
enum Want {
    /// prefill chunk: nothing (no head, no logits)
    None,
    Logits,
    Greedy,
    Sample(DeviceSampling),
}

enum Out {
    None,
    Logits(Vec<f32>),
    Greedy(u32),
    Cand(Box<SampleCandidates>),
}

impl Backend for Qwen35Backend {
    fn info(&self) -> BackendInfo {
        BackendInfo { num_kv_blocks: 1 << 20, block_size: 16, vocab: self.cfg.vocab, max_context: self.max_context }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let wants: Vec<Want> = items.iter().map(|_| Want::Logits).collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => l,
                _ => unreachable!("full logits requested"),
            })
            .collect())
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let wants: Vec<Want> = items
            .iter()
            .enumerate()
            .map(|(i, _)| if fast_greedy.get(i).copied().unwrap_or(false) { Want::Greedy } else { Want::Logits })
            .collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => StepLogits::Full(l),
                Out::Greedy(t) => StepLogits::GreedyToken(t),
                _ => unreachable!(),
            })
            .collect())
    }

    fn device_sampling(&self) -> bool {
        self.k.has_sample_candidates() && std::env::var_os("TLLM_DEVICE_SAMPLE").is_none_or(|v| v != "0")
    }

    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let dev = self.device_sampling();
        let wants: Vec<Want> = items
            .iter()
            .enumerate()
            .map(|(i, _)| match (fast_greedy.get(i).copied().unwrap_or(false), sampling.get(i).copied().flatten()) {
                (true, _) => Want::Greedy,
                (false, Some(rs)) if dev => Want::Sample(rs),
                _ => Want::Logits,
            })
            .collect();
        Ok(self
            .forward_wanted(items, &wants)?
            .into_iter()
            .map(|o| match o {
                Out::Logits(l) => StepOutput::Logits(StepLogits::Full(l)),
                Out::Greedy(t) => StepOutput::Logits(StepLogits::GreedyToken(t)),
                Out::Cand(c) => StepOutput::Candidates(c),
                Out::None => unreachable!(),
            })
            .collect())
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Qwen3.5 is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        self.prof_report();
        self.seqs.remove(&seq);
        self.graphs.borrow_mut().retain(|k, _| k.0 != seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_pattern_is_three_to_one() {
        let r = recurrent_layers(8, 4);
        assert_eq!(r, vec![true, true, true, false, true, true, true, false]);
        assert_eq!(recurrent_layers(40, 4).iter().filter(|x| !**x).count(), 10);
        // an interval of 0 must not divide by zero
        assert!(recurrent_layers(2, 0).iter().all(|x| !x));
    }

    #[test]
    fn rope_table_matches_neox_pairs() {
        let t = rope_table(3, 2, 8, 10000.0);
        assert_eq!(t.len(), 16);
        assert!((t[0] - 3.0f64.cos() as f32).abs() < 1e-6);
        assert!((t[4] - 3.0f64.sin() as f32).abs() < 1e-6);
        // row 1 is position 4
        assert!((t[8] - 4.0f64.cos() as f32).abs() < 1e-6);
    }

    #[test]
    fn bf16_rows_widen() {
        let mut o = [0.0f32; 2];
        bf16_row(&[0x80, 0x3f, 0x00, 0xc0], &mut o);
        assert_eq!(o, [1.0, -2.0]);
    }

    /// GPU: the tensor-core hd64 flash prefill matches the CUDA-core reference kernel.
    #[test]
    #[ignore]
    fn flash_hd64_matches_reference() {
        if !crate::driver_present() {
            return;
        }
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.default_stream();
        let mut k = Kernels::load(&ctx).unwrap();
        k.set_stream(s.clone());
        if !k.has_flash_prefill_mma(64) {
            eprintln!("skip: no hd64 tensor-core kernel");
            return;
        }
        let (nq, nkv, hd, bs) = (32usize, 8usize, 64usize, 16u32);
        let (start, chunk) = (37usize, 211usize);
        let total = start + chunk;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) as f32 / (1u64 << 31) as f32 - 0.5
        };
        let pool: Vec<u8> = (0..total.next_multiple_of(16) * nkv * hd)
            .flat_map(|_| half::f16::from_f32(rnd() * 2.0).to_le_bytes())
            .collect();
        let vpool: Vec<u8> = (0..total.next_multiple_of(16) * nkv * hd)
            .flat_map(|_| half::f16::from_f32(rnd() * 2.0).to_le_bytes())
            .collect();
        let (kp, vp) = (s.clone_htod(&pool).unwrap(), s.clone_htod(&vpool).unwrap());
        let tbl: Vec<u32> = (0..(total / 16 + 2) as u32).collect();
        let tbl = s.clone_htod(&tbl).unwrap();
        let q: Vec<f32> = (0..chunk * nq * hd).map(|_| rnd() * 3.0).collect();
        let q = s.clone_htod(&q).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let run = |mma: bool| -> Vec<f32> {
            let mut out = s.alloc_zeros::<f32>(chunk * nq * hd).unwrap();
            k.paged_attn_prefill_impl(
                &mut out,
                &q,
                &kp,
                &vp,
                &tbl,
                start as u32,
                chunk as u32,
                bs,
                nq as u32,
                nkv as u32,
                hd as u32,
                scale,
                0,
                0.0,
                0,
                mma,
            )
            .unwrap();
            s.clone_dtoh(&out).unwrap()
        };
        let (a, b) = (run(true), run(false));
        let md = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(md < 2e-2, "max |mma - ref| = {md}");
    }

    /// `TLLM_Q35_MODEL=<gguf>`: decode (`tg`) and prefill throughput, llama-bench style.
    #[test]
    #[ignore]
    fn speed_bench() {
        let Ok(path) = std::env::var("TLLM_Q35_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q35Config::from_gguf(&g).unwrap();
        drop(g);
        let max_rows: usize = std::env::var("TLLM_Q35_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let mut be = Qwen35Backend::load(
            &path,
            cfg,
            Q35LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 16384,
                max_rows,
            },
        )
        .unwrap();
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize, logits: bool| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: logits,
            embed_overrides: vec![],
        };
        let toks = |n: usize| -> Vec<u32> { (0..n).map(|i| 1000 + ((i * 7919 + i * i * 31) % 50000) as u32).collect() };
        let pp: Vec<usize> = std::env::var("TLLM_Q35_PP")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or(vec![512, 2048]);
        for (i, &n) in pp.iter().enumerate() {
            let seq = 10 + i as u64;
            be.forward(&[mk(seq, toks(64), 0, true)]).unwrap();
            let t0 = std::time::Instant::now();
            be.forward(&[mk(seq, toks(n), 0, true)]).unwrap();
            eprintln!("BENCH pp{n} {:.1} tok/s", n as f64 / t0.elapsed().as_secs_f64());
            be.release(seq);
        }
        let seq = 50;
        let l = be.forward(&[mk(seq, toks(32), 0, true)]).unwrap().remove(0);
        let mut next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mut pos = 32;
        let mut t_start = std::time::Instant::now();
        let mut single_toks = vec![];
        for step in 0..136 {
            if step == 8 {
                t_start = std::time::Instant::now();
            }
            next = match be.forward_step(&[mk(seq, vec![next], pos, true)], &[true]).unwrap().remove(0) {
                StepLogits::GreedyToken(t) => t,
                StepLogits::Full(_) => 0,
            };
            single_toks.push(next);
            pos += 1;
        }
        eprintln!("BENCH tg128 {:.1} tok/s", 128.0 / t_start.elapsed().as_secs_f64());
        be.prof_report();
        // concurrent decode: N sequences, one greedy step each per forward (continuous-batching shape)
        for n in std::env::var("TLLM_Q35_USERS")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.parse::<usize>().ok()).collect::<Vec<_>>())
            .unwrap_or_default()
        {
            let seqs: Vec<u64> = (0..n as u64).map(|i| 100 + i).collect();
            let mut nexts = vec![0u32; n];
            for (i, &sq) in seqs.iter().enumerate() {
                let p: Vec<u32> = toks(32).into_iter().map(|t| t + i as u32).collect();
                let l = be.forward(&[mk(sq, p, 0, true)]).unwrap().remove(0);
                nexts[i] = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            }
            let mut pos = 32;
            be.prof_report();
            let mut t0 = std::time::Instant::now();
            let mut user0 = vec![];
            for step in 0..72 {
                if step == 8 {
                    t0 = std::time::Instant::now();
                }
                let items: Vec<ForwardItem> =
                    seqs.iter().enumerate().map(|(i, &sq)| mk(sq, vec![nexts[i]], pos, true)).collect();
                let fg = vec![true; n];
                for (i, r) in be.forward_step(&items, &fg).unwrap().into_iter().enumerate() {
                    if let StepLogits::GreedyToken(t) = r {
                        nexts[i] = t;
                    }
                }
                user0.push(nexts[0]);
                pos += 1;
            }
            // user 0 runs the same prompt as the single-stream pass above: its greedy tokens must be identical
            if let Some(i) = user0.iter().zip(&single_toks).position(|(a, b)| a != b) {
                eprintln!("BENCH {n}u first divergence at step {i}: batched {} vs single {}", user0[i], single_toks[i]);
            }
            if std::env::var_os("TLLM_Q35_STRICT").is_some() {
                // exact equality holds for the per-lane path; the batched step reorders int8 sums (near-tie flips)
                assert_eq!(&user0[..], &single_toks[..user0.len()], "concurrent decode diverged from single-stream");
            }
            let el = t0.elapsed().as_secs_f64();
            be.prof_report();
            eprintln!("BENCH {n}u aggregate {:.1} tok/s ({:.1} per user)", 64.0 * n as f64 / el, 64.0 / el);
            for sq in seqs {
                be.release(sq);
            }
        }
    }

    /// `TLLM_Q35_MODEL=<gguf>`: on identical random inputs, the expert-grouped MoE (dp4a tiles, tensor-core tiles of 8
    /// and 16 tokens) must reproduce the per-pair decode path for every layer (same `ActQ8` activations, so only the
    /// summation order differs).
    #[test]
    #[ignore]
    fn grouped_moe_matches_per_pair() {
        let Ok(path) = std::env::var("TLLM_Q35_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q35Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen35Backend::load(
            &path,
            cfg,
            Q35LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 2048,
                max_rows: 512,
            },
        )
        .unwrap();
        let d = be.cfg.hidden;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (0..4).map(|i| ((seed >> (11 + 9 * i)) & 0x1ff) as f32 / 511.0 - 0.5).sum::<f32>()
        };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
            (num / den).sqrt()
        };
        let only: Option<usize> = std::env::var("TLLM_Q35_LAYER").ok().and_then(|v| v.parse().ok());
        for m in [37usize, 512] {
            let x: Vec<f32> = (0..m * d).map(|_| rnd()).collect();
            for il in 0..be.cfg.n_layers {
                let Ffn::Moe(w) = &be.layers[il].ffn else { continue };
                if only.is_some_and(|o| o != il) {
                    continue;
                }
                let mut outs: Vec<(&str, Vec<f32>)> = Vec::new();
                for (label, group_min, no_mma, ti) in [
                    ("per-pair", usize::MAX, true, 0),
                    ("dp4a grouped", 1, true, 0),
                    ("mma8", 1, false, 0),
                    ("mma16", 1, false, 1),
                    ("mma32", 1, false, 2),
                    ("mma64", 1, false, 3),
                ] {
                    be.group_min = group_min;
                    be.pf_min = usize::MAX;
                    std::env::set_var("TLLM_Q35_MMA_TI", ti.to_string());
                    if no_mma {
                        std::env::set_var("TLLM_Q35_NO_MMA", "1");
                    } else {
                        std::env::remove_var("TLLM_Q35_NO_MMA");
                    }
                    let mut sc = be.sc.borrow_mut().take().unwrap();
                    be.s.memcpy_htod(&x, &mut sc.xn.slice_mut(0..m * d)).unwrap();
                    be.quant(&mut sc.a_xn, &sc.xn, m * d).unwrap();
                    be.run_moe(&mut sc, w, m).unwrap();
                    let mut out = vec![0.0f32; m * d];
                    be.s.memcpy_dtoh(&sc.blk.slice(0..m * d), &mut out).unwrap();
                    be.s.synchronize().unwrap();
                    *be.sc.borrow_mut() = Some(sc);
                    outs.push((label, out));
                }
                let r_dp = rel(&outs[1].1, &outs[0].1);
                let r_mma8 = rel(&outs[2].1, &outs[1].1);
                let r_mma16 = rel(&outs[3].1, &outs[1].1);
                eprintln!(
                    "m={m} layer {il} ({:?}/{:?}/{:?}): dp4a vs per-pair {r_dp:.2e}, mma8 vs dp4a {r_mma8:.2e}, mma16 vs dp4a {r_mma16:.2e}",
                    w.gate.ty, w.up.ty, w.down.ty
                );
                assert!(r_dp < 5e-4, "layer {il}: grouped dp4a drifts from per-pair ({r_dp})");
                assert!(r_mma8 < 5e-4, "layer {il}: mma8 drifts from dp4a grouped ({r_mma8})");
                assert!(r_mma16 < 5e-4, "layer {il}: mma16 drifts from dp4a grouped ({r_mma16})");
                let r_mma32 = rel(&outs[4].1, &outs[1].1);
                let r_mma64 = rel(&outs[5].1, &outs[1].1);
                eprintln!("    mma32 vs dp4a {r_mma32:.2e}, mma64 vs dp4a {r_mma64:.2e}");
                assert!(r_mma32 < 5e-4 && r_mma64 < 5e-4, "layer {il}: wide tiles drift ({r_mma32}, {r_mma64})");
            }
        }
    }

    /// `TLLM_Q35_MODEL=<gguf>`: the batched concurrent-decode step must reproduce the per-lane single-row step. Same
    /// prompts, `steps` greedy steps: compares full logits row by row (tolerating int8-activation summation-order noise)
    /// and requires the greedy token whenever the reference top-2 margin exceeds that noise.
    #[test]
    #[ignore]
    fn batched_decode_matches_lanes() {
        let Ok(path) = std::env::var("TLLM_Q35_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q35Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen35Backend::load(
            &path,
            cfg,
            Q35LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 4096,
                max_rows: 256,
            },
        )
        .unwrap();
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        let n: usize = std::env::var("TLLM_Q35_IDENT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        // prompt length of row `k` (TLLM_Q35_REV=1: longest prompt first; TLLM_Q35_PLEN_BASE shifts all lengths)
        let base: usize = std::env::var("TLLM_Q35_PLEN_BASE").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
        let rev = std::env::var_os("TLLM_Q35_REV").is_some();
        let plen = move |k: usize| base + 3 * if rev { n - 1 - k } else { k };
        let toks = |k: usize, len: usize| -> Vec<u32> {
            (0..len).map(|i| 1000 + ((i * 7919 + i * i * 31 + k * 104729) % 50000) as u32).collect()
        };
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        // two copies of every sequence: `a` steps through the batched path, `b` through the lanes
        let mut next_a = vec![0u32; n];
        let mut next_b = vec![0u32; n];
        for k in 0..n {
            let la = be.forward(&[mk(100 + k as u64, toks(k, plen(k)), 0)]).unwrap().remove(0);
            next_a[k] = argmax(&la) as u32;
            let l = be.forward(&[mk(200 + k as u64, toks(k, plen(k)), 0)]).unwrap().remove(0);
            next_b[k] = argmax(&l) as u32;
            let pd = la.iter().zip(&l).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
            eprintln!("PREFILL seq {k} ({} tokens): identical prompts, max|dlogit| {pd:.5}", plen(k));
        }
        let mut worst = 0.0f32;
        for step in 0..24 {
            be.batch_min = 2;
            let items_a: Vec<ForwardItem> =
                (0..n).map(|k| mk(100 + k as u64, vec![next_a[k]], plen(k) + step)).collect();
            let la = if std::env::var_os("TLLM_Q35_TEST_N1").is_some() {
                // one row per batched step: only the per-row pointer logic differs from the lane path
                let mut v = Vec::new();
                for it in &items_a {
                    let o = be.forward_decode_batched(std::slice::from_ref(it), &[Want::Logits]).unwrap().remove(0);
                    match o {
                        Out::Logits(l) => v.push(l),
                        _ => unreachable!(),
                    }
                }
                v
            } else {
                be.forward(&items_a).unwrap()
            };
            be.batch_min = 0;
            let items_b: Vec<ForwardItem> =
                (0..n).map(|k| mk(200 + k as u64, vec![next_b[k]], plen(k) + step)).collect();
            let lb = be.forward(&items_b).unwrap();
            for k in 0..n {
                let scale = lb[k].iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let d = la[k].iter().zip(&lb[k]).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                worst = worst.max(d / scale);
                let (ta, tb) = (argmax(&la[k]), argmax(&lb[k]));
                let mut sorted = lb[k].clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let margin = sorted[0] - sorted[1];
                eprintln!(
                    "STEP {step} seq {k}: max|dlogit| {d:.4} (scale {scale:.2}), margin {margin:.4}, top {ta} vs {tb}"
                );
                assert!(d / scale < 0.25, "batched logits drift");
                if ta != tb {
                    assert!(margin < 2.0 * d + 1e-3, "greedy token differs with a clear margin");
                }
                // follow the reference token on both so the states stay comparable
                next_a[k] = tb as u32;
                next_b[k] = tb as u32;
            }
        }
        eprintln!("BATCHED worst relative logit diff {worst:.4}");
    }

    /// `TLLM_Q35_MODEL=<gguf>` + `TLLM_Q35_PROMPT=<comma ids>`: prints the prefill top-8 logits (id:logit) and 16
    /// greedy ids, for comparison with llama.cpp (`/completion` with `n_probs`) and the desktop CPU path.
    /// `TLLM_Q35_MODEL=<gguf>`: `N` (default 5) identical prompts decoded greedily in one batched step per token: every
    /// row must produce exactly the same tokens as every other row (rows are independent; any difference is a row /
    /// stream mapping, race or state-mixing bug). Also reports where row 0 first leaves the single-stream tokens.
    #[test]
    #[ignore]
    fn batched_rows_identical() {
        let Ok(path) = std::env::var("TLLM_Q35_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let cfg = Q35Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen35Backend::load(
            &path,
            cfg,
            Q35LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 4096,
                max_rows: 256,
            },
        )
        .unwrap();
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        let n: usize = std::env::var("TLLM_Q35_IDENT_N").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let steps = 64usize;
        let prompt: Vec<u32> = (0..40).map(|i| 1000 + ((i * 7919 + i * i * 31) % 50000) as u32).collect();
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        // single-stream reference (lanes path)
        be.batch_min = 0;
        let l = be.forward(&[mk(1, prompt.clone(), 0)]).unwrap().remove(0);
        let mut nx = argmax(&l);
        let mut single = vec![];
        for st in 0..steps {
            single.push(nx);
            let l = be.forward(&[mk(1, vec![nx], prompt.len() + st)]).unwrap().remove(0);
            nx = argmax(&l);
        }
        be.batch_min = 2;
        let mut nexts = vec![0u32; n];
        for k in 0..n {
            let l = be.forward(&[mk(100 + k as u64, prompt.clone(), 0)]).unwrap().remove(0);
            nexts[k] = argmax(&l);
        }
        let mut rows: Vec<Vec<u32>> = vec![vec![]; n];
        for st in 0..steps {
            let items: Vec<ForwardItem> =
                (0..n).map(|k| mk(100 + k as u64, vec![nexts[k]], prompt.len() + st)).collect();
            let ls = be.forward(&items).unwrap();
            for k in 0..n {
                rows[k].push(nexts[k]);
                nexts[k] = argmax(&ls[k]);
            }
        }
        let first = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y);
        eprintln!("IDENT row0 vs single: first divergence {:?}", first(&rows[0], &single));
        for k in 1..n {
            eprintln!("IDENT row{k} vs row0: first divergence {:?}", first(&rows[k], &rows[0]));
        }
        for k in 1..n {
            assert_eq!(rows[k], rows[0], "row {k} differs from row 0 for an identical prompt");
        }
    }

    /// `TLLM_Q35_MODEL=<gguf>`: the multi-column int8 `mmvq` projections (`gemm_mmvq_rows`, `m` rows per weight pass) must
    /// give every row the same result as a one-row call on that row (`m = 1`, what single-stream decode runs).
    #[test]
    #[ignore]
    fn mmvq_rows_match_single_row() {
        let Ok(path) = std::env::var("TLLM_Q35_MODEL") else { return };
        let g = Gguf::open(&path).unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.new_stream().unwrap();
        let mut k = Kernels::load(&ctx).unwrap();
        k.set_stream(s.clone());
        crate::ptx::prefer_native_mmvq();
        let names: Vec<String> = g
            .tensors
            .iter()
            .map(|t| t.name.clone())
            .filter(|n| {
                (n.starts_with("blk.0.") || n.starts_with("blk.3.") || n == "output.weight")
                    && n.ends_with(".weight")
                    && !n.contains("exps")
            })
            .collect();
        let mut bad = 0;
        for name in names {
            let t = g.tensor(&name).unwrap();
            if t.dims.len() != 2 || !t.ty.has_gpu_kernel() {
                continue;
            }
            let w = load_w(&g, &s, &name).unwrap();
            if !w.n_in.is_multiple_of(32) {
                continue;
            }
            for m in [2usize, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32] {
                let x: Vec<f32> =
                    (0..m * w.n_in).map(|i| (((i * 2654435761usize) >> 7) % 2001) as f32 / 1000.0 - 1.0).collect();
                let xd = s.clone_htod(&x).unwrap();
                let mut act = s.alloc_zeros::<u8>(m * w.n_in / 32 * 40).unwrap();
                k.quantize_act_q8(&mut act, &xd, (m * w.n_in / 32) as u32).unwrap();
                let mut y = s.alloc_zeros::<f32>(m * w.n_out).unwrap();
                if !k.gemm_mmvq_rows(&mut y, &w.bytes, &act, m as u32, w.n_in as u32, w.n_out as u32, w.ty).unwrap() {
                    continue;
                }
                let yh = s.clone_dtoh(&y).unwrap();
                let mut worst = 0.0f32;
                let rb = w.n_in / 32 * 40;
                for r in 0..m {
                    let a1 = act.slice(r * rb..(r + 1) * rb);
                    let mut a1b = s.alloc_zeros::<u8>(rb).unwrap();
                    s.memcpy_dtod(&a1, &mut a1b).unwrap();
                    let mut y1 = s.alloc_zeros::<f32>(w.n_out).unwrap();
                    assert!(k.gemm_mmvq_rows(&mut y1, &w.bytes, &a1b, 1, w.n_in as u32, w.n_out as u32, w.ty).unwrap());
                    let y1h = s.clone_dtoh(&y1).unwrap();
                    for (a, b) in yh[r * w.n_out..(r + 1) * w.n_out].iter().zip(&y1h) {
                        worst = worst.max((a - b).abs());
                    }
                }
                eprintln!("MMVQROWS {name} {:?} m={m}: max |multi - single| = {worst:e}", w.ty);
                if worst > 0.0 {
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "multi-column mmvq rows differ from the single-row kernel");
    }

    /// F32 projections (the fused GDN `ba` gate weights): rows of an `m`-row call must equal one-row calls exactly.
    #[test]
    #[ignore]
    fn f32_rows_match_single_row() {
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.new_stream().unwrap();
        let mut k = Kernels::load(&ctx).unwrap();
        k.set_stream(s.clone());
        let (n_in, n_out) = (2048usize, 64usize);
        let wv: Vec<f32> =
            (0..n_in * n_out).map(|i| (((i * 2654435761usize) >> 9) % 2001) as f32 / 4000.0 - 0.25).collect();
        let w = s.clone_htod(&wv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        for m in [2usize, 3, 5, 8, 9] {
            let x: Vec<f32> =
                (0..m * n_in).map(|i| (((i * 40503usize + 7) >> 5) % 1999) as f32 / 1000.0 - 1.0).collect();
            let xd = s.clone_htod(&x).unwrap();
            let mut y = s.alloc_zeros::<f32>(m * n_out).unwrap();
            k.gemv_gguf_rows(&mut y, &w, &xd, m as u32, n_in as u32, n_out as u32, GgmlType::F32).unwrap();
            let yh = s.clone_dtoh(&y).unwrap();
            let mut diff = 0usize;
            for r in 0..m {
                let xr = s.clone_htod(&x[r * n_in..(r + 1) * n_in]).unwrap();
                let mut y1 = s.alloc_zeros::<f32>(n_out).unwrap();
                k.gemm_gguf(&mut y1, &w, &xr, None, 1, n_in as u32, n_out as u32, GgmlType::F32).unwrap();
                let y1h = s.clone_dtoh(&y1).unwrap();
                diff +=
                    yh[r * n_out..(r + 1) * n_out].iter().zip(&y1h).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
            eprintln!("F32ROWS m={m}: {diff} of {} outputs differ in bits", m * n_out);
            assert_eq!(diff, 0);
        }
    }

    #[test]
    #[ignore]
    fn dump_logits() {
        let (Ok(path), Ok(prompt)) = (std::env::var("TLLM_Q35_MODEL"), std::env::var("TLLM_Q35_PROMPT")) else {
            return;
        };
        let prompts: Vec<Vec<u32>> =
            prompt.split(';').map(|p| p.split(',').filter_map(|x| x.trim().parse().ok()).collect()).collect();
        let g = Gguf::open(&path).unwrap();
        let cfg = Q35Config::from_gguf(&g).unwrap();
        drop(g);
        let mut be = Qwen35Backend::load(
            &path,
            cfg,
            Q35LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 0,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 4096,
                max_rows: 512,
            },
        )
        .unwrap();
        let mk = |seq: u64, tokens: Vec<u32>, pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos: pos,
            block_table: vec![],
            need_logits: true,
            embed_overrides: vec![],
        };
        for (pi, prompt) in prompts.iter().enumerate() {
            let seq = 7 + pi as u64;
            let mut l = be.forward(&[mk(seq, prompt.clone(), 0)]).unwrap().remove(0);
            let top = |l: &[f32]| {
                let mut ix: Vec<usize> = (0..l.len()).collect();
                ix.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                ix.truncate(8);
                ix.iter().map(|&i| format!("{i}:{:.3}", l[i])).collect::<Vec<_>>().join(" ")
            };
            eprintln!("TOP {pi} {}", top(&l));
            if std::env::var_os("TLLM_Q35_DECODE_CHECK").is_some() {
                // the same prompt token by token (decode kernels, `ActQ8` dp4a GEMVs, CUDA graph)
                be.release(seq);
                let mut ld = Vec::new();
                for (i, &t) in prompt.iter().enumerate() {
                    ld = be.forward(&[mk(seq, vec![t], i)]).unwrap().remove(0);
                }
                eprintln!("TOPDEC {pi} {}", top(&ld));
                be.release(seq);
                be.forward(&[mk(seq, prompt.clone(), 0)]).unwrap();
            }
            let mut got = Vec::new();
            let mut pos = prompt.len();
            for _ in 0..16 {
                let next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                got.push(next);
                l = be.forward(&[mk(seq, vec![next], pos)]).unwrap().remove(0);
                pos += 1;
            }
            eprintln!("GREEDY {pi} {got:?}");
            be.release(seq);
        }
    }
}
