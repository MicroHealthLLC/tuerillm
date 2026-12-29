//! Inkling-2 / Inkling-2-Mini / Inkling-2-Small (`inkling2`, `inkling2_loop`) CUDA backend.
//!
//! A port of the verified CPU reference (`tllm-wgpu/src/cpu/inkling2.rs`, itself a port of
//! llama.cpp's `inkling2.cpp` / `inkling2-loop.cpp`) onto the existing CUDA infrastructure:
//!
//! * dense projections / LM head / embedding gather: [`QuantWeight`] (every GGUF quant with a GPU
//!   kernel; types without one, e.g. `Q2_0`, `IQ1/2/3_*`, are re-quantized to `Q8_0` at load),
//! * K/V of every cache slot (physical layers plus the extra looped-core passes) in a
//!   [`PagedKvPool`] addressed through the engine's block tables (chunked prefill, continuous
//!   batching of decode rows and prefill chunks in ONE forward),
//! * the Inkling-specific ops (depth-attention mix, causal short convolutions with dynamic taps, L2 clip,
//!   relative-position-bias sink attention, SiTU-GLU, loop control gates) as the portable kernels in
//!   `tllm-kernels/src/ink.rs` (host-emulator tested against the CPU reference),
//! * per-sequence recurrent conv state in device memory, with a snapshot / replay rollback around
//!   speculative verification (`verify_draft` + `truncate_seq`),
//! * routed experts: router logits are read back once per layer, routed on the host exactly like the
//!   CPU reference, then every active expert runs gather -> gate_up -> SiTU -> down -> weighted
//!   scatter-add on the device.
//!
//! Not implemented here (see the module tests / PR notes): CUDA-graph capture of the decode step,
//! tensor parallelism across GPUs, the grouped (`GroupedMoe`) expert kernels (they cover only
//! `MXFP4`/`Q8_0` experts with SiLU / squared-ReLU activations, not SiTU-GLU), and prefix caching.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::{load_f32_vec, load_opt_f32_vec, IsqMode, QuantWeight};

/// Longest causal-conv kernel the device conv keeps in registers (`tllm_kernels::ink::MAX_CONV`).
const MAX_CONV: usize = 8;
/// Largest head dim / relative width the attention kernel supports.
const MAX_HEAD_DIM: usize = 256;
const MAX_N_REL: usize = 64;
/// Most depth-attention states a mix can score (`tllm_kernels::ink::MAX_MIX_STATES`).
const MAX_MIX_STATES: usize = 512;
/// Capacity of the per-forward device pointer table (mix inputs/outputs).
const TAB_CAP: usize = 1 << 16;

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct InkConfig {
    pub hidden: usize,
    /// Physical layers (`block_count` minus any trailing MTP layers).
    pub n_layers: usize,
    pub head_dim: usize,
    pub n_q_heads: Vec<usize>,
    pub n_kv_heads: Vec<usize>,
    pub n_experts: usize,
    pub top_k: Vec<usize>,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub max_context: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub attn_res_block_size: usize,
    pub n_conv: usize,
    pub n_rel: usize,
    pub n_rel_extent: usize,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub weights_scale: f32,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    /// Looped core `[core_start, core_end)` run `n_passes` times (`core_end == core_start` = no loop).
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub logit_scale: f32,
    pub final_softcap: f32,
}

fn first_nonzero(v: &Value) -> Option<u64> {
    match v {
        Value::Array(a) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
        o => o.as_u64(),
    }
}

impl InkConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(matches!(arch, "inkling2" | "inkling2_loop"), "not an Inkling-2 GGUF (architecture {arch:?})");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let n_all = u("block_count").context("missing block_count")? as usize;
        let n_layers = n_all.saturating_sub(u("nextn_predict_layers").unwrap_or(0) as usize).max(1);
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let n_q = g.arch_key("attention.head_count").and_then(first_nonzero).context("missing head_count")? as usize;
        let per_layer = |key: &str, default: usize, n: usize| -> Vec<usize> {
            let mut v: Vec<usize> = match g.arch_key(key) {
                Some(Value::Array(a)) => a.iter().map(|x| x.as_u64().unwrap_or(default as u64) as usize).collect(),
                Some(o) => vec![o.as_u64().unwrap_or(default as u64) as usize; n],
                None => vec![default; n],
            };
            v.resize(n, default);
            v
        };
        let n_q_heads = per_layer("attention.head_count", n_q, n_layers);
        let mut n_kv_heads = per_layer("attention.head_count_kv", n_q, n_layers);
        for k in &mut n_kv_heads {
            if *k == 0 {
                *k = n_q;
            }
        }
        let head_dim = u("attention.key_length").map(|x| x as usize).unwrap_or(hidden / n_q.max(1));
        let n_experts = u("expert_count").unwrap_or(0) as usize;
        let top_default = g.arch_key("expert_used_count").and_then(first_nonzero).unwrap_or(0) as usize;
        let top_k: Vec<usize> = per_layer("expert_used_count", top_default, n_layers)
            .into_iter()
            .map(|k| k.clamp(1, n_experts.max(1)))
            .collect();
        let vocab = u("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
            .context("missing vocab_size")? as usize;
        let sliding_window = u("attention.sliding_window").unwrap_or(0) as usize;
        let mut is_swa: Vec<bool> = match g.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            _ => vec![sliding_window > 0; n_layers],
        };
        is_swa.resize(n_layers, false);
        let is_loop = arch == "inkling2_loop";
        let loop_start = if is_loop { u("loop.start").unwrap_or(0) as usize } else { 0 };
        let loop_end = if is_loop { u("loop.end").unwrap_or(0) as usize } else { 0 };
        let loop_count = if is_loop { u("loop.count").unwrap_or(1) as usize } else { 1 };
        let looped = is_loop && loop_end > loop_start && loop_count > 1;
        let (core_start, core_end, n_passes) =
            if looped { (loop_start, loop_end.min(n_layers), loop_count) } else { (0, 0, 1) };
        let cfg = Self {
            hidden,
            n_layers,
            head_dim,
            n_q_heads,
            n_kv_heads,
            n_experts,
            top_k,
            vocab,
            vocab_unpadded: u("vocab_size_unpadded").map(|v| v as usize).unwrap_or(vocab).min(vocab),
            max_context: u("context_length").unwrap_or(8192) as usize,
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            qk_clip: f("attention.qk_clip").unwrap_or(1.0) as f32,
            attn_res_block_size: u("attn_res.block_size").unwrap_or(1).max(1) as usize,
            n_conv: u("shortconv.l_cache").unwrap_or(3).max(2) as usize,
            n_rel: u("attention.relative_length").unwrap_or(0) as usize,
            n_rel_extent: u("attention.relative_extent").unwrap_or(0) as usize,
            rel_clip: f("attention.relative_clip").unwrap_or(1.0) as f32,
            log_scale_floor: f("attention.log_scale_floor").unwrap_or(1.0) as f32,
            log_scale_alpha: f("attention.log_scale_alpha").unwrap_or(0.0) as f32,
            situ_beta: f("activation.situ_beta").unwrap_or(4.0) as f32,
            situ_linear_beta: f("activation.situ_linear_beta").unwrap_or(25.0) as f32,
            weights_scale: f("expert_weights_scale").unwrap_or(0.0) as f32,
            sliding_window,
            is_swa,
            core_start,
            core_end,
            n_passes,
            logit_scale: f("logit_scale").unwrap_or(1.0) as f32,
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
        };
        ensure!(cfg.n_conv <= MAX_CONV, "shortconv.l_cache {} > {MAX_CONV}", cfg.n_conv);
        ensure!(cfg.head_dim <= MAX_HEAD_DIM, "head_dim {} > {MAX_HEAD_DIM}", cfg.head_dim);
        ensure!(cfg.n_rel <= MAX_N_REL, "relative_length {} > {MAX_N_REL}", cfg.n_rel);
        ensure!(cfg.n_experts > 0, "missing expert_count");
        Ok(cfg)
    }

    pub fn is_loop(&self) -> bool {
        self.core_end > self.core_start
    }

    /// KV / conv-state slots: one per physical layer, then one per core layer per extra pass.
    pub fn n_slots(&self) -> usize {
        self.n_layers + (self.n_passes - 1) * (self.core_end - self.core_start)
    }

    /// Physical layer whose weights slot `slot` uses.
    pub fn slot_layer(&self, slot: usize) -> usize {
        if slot < self.n_layers {
            slot
        } else {
            self.core_start + (slot - self.n_layers) % (self.core_end - self.core_start)
        }
    }

    pub fn slot_kv_dim(&self, slot: usize) -> usize {
        self.n_kv_heads[self.slot_layer(slot)] * self.head_dim
    }

    /// Floats of conv history of one slot: `(n_conv - 1) * (2 * kv_dim + 2 * hidden)`.
    pub fn slot_state_floats(&self, slot: usize) -> usize {
        (self.n_conv - 1) * (2 * self.slot_kv_dim(slot) + 2 * self.hidden)
    }

    /// Per-slot offsets into one sequence's conv state, and the total size.
    pub fn state_layout(&self) -> (Vec<usize>, usize) {
        let mut off = Vec::with_capacity(self.n_slots());
        let mut total = 0;
        for s in 0..self.n_slots() {
            off.push(total);
            total += self.slot_state_floats(s);
        }
        (off, total)
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

fn elem_cfg(n: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// Entry points of the Inkling-2 kernels (`tllm-kernels/src/ink.rs`), resolved from the common PTX
/// module. Loading fails with an actionable message when the checked-in PTX predates them.
pub struct InkKernels {
    s: Arc<CudaStream>,
    mix: CudaFunction,
    cat_norm2: CudaFunction,
    ctrl_apply: CudaFunction,
    situ: CudaFunction,
    gather_rows: CudaFunction,
    scatter_add_w: CudaFunction,
    convolve: CudaFunction,
    l2_clip: CudaFunction,
    attn: CudaFunction,
}

impl InkKernels {
    pub fn load(s: &Arc<CudaStream>) -> Result<Self> {
        let module = s.context().load_module(Ptx::from_src(KERNELS_PTX)).context("JIT-load common-ops PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with \
                     `crates/tllm-kernels/build-ptx.sh` (the Inkling-2 kernels live in tllm-kernels/src/ink.rs)"
                )
            })
        };
        Ok(Self {
            s: s.clone(),
            mix: f("ink_mix_f32")?,
            cat_norm2: f("ink_cat_norm2_f32")?,
            ctrl_apply: f("ink_ctrl_apply_f32")?,
            situ: f("ink_situ_f32")?,
            gather_rows: f("ink_gather_rows_f32")?,
            scatter_add_w: f("ink_scatter_add_w_f32")?,
            convolve: f("ink_convolve_f32")?,
            l2_clip: f("ink_l2_clip_f32")?,
            attn: f("ink_attn_f32")?,
        })
    }

    /// Depth-attention mix; `tab` = `n_q` output pointers then `n_blocks` block pointers.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        tab: &CudaView<u64>,
        n_q: u32,
        n_blocks: u32,
        cur: &CudaSlice<f32>,
        query: &CudaSlice<f32>,
        m: u32,
        h: u32,
        eps: f32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.mix);
        lb.arg(tab).arg(&n_q).arg(&n_blocks).arg(cur).arg(query).arg(&m).arg(&h).arg(&eps);
        let cfg = LaunchConfig { grid_dim: (m, n_q, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn cat_norm2(
        &self,
        out: &mut CudaSlice<f32>,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        m: u32,
        h: u32,
        eps: f32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.cat_norm2);
        lb.arg(out).arg(a).arg(b).arg(&m).arg(&h).arg(&eps);
        let cfg = LaunchConfig { grid_dim: (m, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn ctrl_apply(
        &self,
        out: &mut CudaSlice<f32>,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        gain: &CudaSlice<f32>,
        forget: &CudaSlice<f32>,
        n: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.ctrl_apply);
        lb.arg(out).arg(cur).arg(msg).arg(gain).arg(forget).arg(&n);
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    fn situ(
        &self,
        mid: &mut CudaSlice<f32>,
        gu: &CudaSlice<f32>,
        n: u32,
        n_ff: u32,
        beta: f32,
        lin_beta: f32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.situ);
        lb.arg(mid).arg(gu).arg(&n).arg(&n_ff).arg(&beta).arg(&lin_beta);
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    fn gather_rows(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        idx: &CudaView<u32>,
        n: u32,
        h: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.gather_rows);
        lb.arg(out).arg(x).arg(idx).arg(&n).arg(&h);
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    fn scatter_add_w(
        &self,
        out: &mut CudaSlice<f32>,
        y: &CudaSlice<f32>,
        idx: &CudaView<u32>,
        w: &CudaView<f32>,
        n: u32,
        h: u32,
    ) -> Result<()> {
        let mut lb = self.s.launch_builder(&self.scatter_add_w);
        lb.arg(out).arg(y).arg(idx).arg(w).arg(&n).arg(&h);
        unsafe { lb.launch(elem_cfg(n)) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        out: &mut CudaSlice<f32>,
        cur: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        dyn_taps: Option<&CudaSlice<f32>>,
        b: &Batch,
        hist_off: u32,
        n_ch: u32,
        n_conv: u32,
        n_heads_dyn: u32,
    ) -> Result<()> {
        let null = 0u64;
        let nd = if dyn_taps.is_some() { n_heads_dyn } else { 0 };
        let mut lb = self.s.launch_builder(&self.convolve);
        lb.arg(out).arg(cur).arg(weight);
        match dyn_taps {
            Some(d) => lb.arg(d),
            None => lb.arg(&null),
        };
        lb.arg(&b.state_ptrs).arg(&hist_off).arg(&b.item_start).arg(&b.item_len).arg(&n_ch).arg(&n_conv).arg(&nd);
        let cfg = LaunchConfig {
            grid_dim: (n_ch.div_ceil(128), b.n_items as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn l2_clip(
        &self,
        data: &mut CudaSlice<f32>,
        scale: Option<&CudaSlice<f32>>,
        tau: Option<&CudaSlice<f32>>,
        n_tokens: u32,
        n_heads: u32,
        vec_dim: u32,
        thr: f32,
    ) -> Result<()> {
        let null = 0u64;
        let mut lb = self.s.launch_builder(&self.l2_clip);
        lb.arg(data);
        match scale {
            Some(s) => lb.arg(s),
            None => lb.arg(&null),
        };
        match tau {
            Some(t) => lb.arg(t),
            None => lb.arg(&null),
        };
        lb.arg(&n_heads).arg(&vec_dim).arg(&thr);
        let cfg = LaunchConfig { grid_dim: (n_tokens * n_heads, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        r: &CudaSlice<f32>,
        sinks: &CudaSlice<f32>,
        rel_bias: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        b: &Batch,
        block_size: u32,
        dims: AttnDims,
        scale: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        let (max_blocks, n_tokens) = (b.max_blocks as u32, b.m as u32);
        let mut lb = self.s.launch_builder(&self.attn);
        lb.arg(out).arg(q).arg(r).arg(sinks).arg(rel_bias).arg(k_pool).arg(v_pool);
        lb.arg(&b.btables).arg(&b.tok_item).arg(&b.tok_pos).arg(&max_blocks).arg(&block_size);
        lb.arg(&dims.n_q).arg(&dims.n_kv).arg(&dims.head_dim).arg(&dims.n_rel).arg(&dims.n_extent).arg(&dims.window);
        lb.arg(&scale).arg(&kv_dtype);
        let cfg = LaunchConfig { grid_dim: (n_tokens, dims.n_q, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct AttnDims {
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
    n_rel: u32,
    n_extent: u32,
    window: u32,
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

/// Re-quantize `n_out` rows of `n_in` weights of a type without a GPU kernel to `Q8_0`.
pub fn requant_to_q8_0(ty: GgmlType, raw: &[u8], n_in: usize, n_out: usize) -> Result<Vec<u8>> {
    ensure!(n_in.is_multiple_of(32), "cannot re-quantize {ty:?} with n_in {n_in} (not a multiple of 32)");
    let row_src = ty.bytes_for(n_in as u64);
    ensure!(raw.len() >= row_src * n_out, "short tensor data for {ty:?} [{n_in}, {n_out}]");
    let mut row = vec![0.0f32; n_in];
    let mut packed = Vec::with_capacity(GgmlType::Q8_0.bytes_for((n_in * n_out) as u64));
    for r in 0..n_out {
        ops::dequant_gguf_row(ty, &raw[r * row_src..(r + 1) * row_src], &mut row)?;
        ops::quantize_q8_0(&row, &mut packed);
    }
    Ok(packed)
}

fn qw_from_raw(ty: GgmlType, raw: &[u8], n_in: usize, n_out: usize, s: &Arc<CudaStream>) -> Result<QuantWeight> {
    if ty.has_gpu_kernel() {
        return QuantWeight::from_raw_slice(ty, raw, n_in, n_out, s, IsqMode::None);
    }
    let packed = requant_to_q8_0(ty, raw, n_in, n_out)?;
    QuantWeight::from_raw_slice(GgmlType::Q8_0, &packed, n_in, n_out, s, IsqMode::None)
}

fn load_w(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<QuantWeight> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() >= 2 && t.dims[2..].iter().all(|&d| d == 1), "{name}: expected 2-D, got {:?}", t.dims);
    qw_from_raw(t.ty, g.tensor_bytes(t)?, t.dims[0] as usize, t.dims[1] as usize, s)
        .with_context(|| format!("uploading {name} ({:?})", t.ty))
}

fn load_experts(g: &Gguf, s: &Arc<CudaStream>, name: &str) -> Result<Vec<QuantWeight>> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 3, "{name}: expected 3-D expert tensor, got {:?}", t.dims);
    let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    let raw = g.tensor_bytes(t)?;
    let per = t.ty.bytes_for((n_in * n_out) as u64);
    ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
    (0..n_exp)
        .map(|e| qw_from_raw(t.ty, &raw[e * per..(e + 1) * per], n_in, n_out, s))
        .collect::<Result<Vec<_>>>()
        .with_context(|| format!("uploading experts {name} ({:?})", t.ty))
}

struct InkLayer {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    top_k: usize,
    n_extent: usize,
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    w_gate: QuantWeight,
    sink_proj: QuantWeight,
    rel: QuantWeight,
    k_conv_proj: Option<QuantWeight>,
    v_conv_proj: Option<QuantWeight>,
    q_clip: CudaSlice<f32>,
    rel_bias: CudaSlice<f32>,
    rel_clip: CudaSlice<f32>,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    attn_post_conv: CudaSlice<f32>,
    ffn_post_conv: CudaSlice<f32>,
    attn_norm: Option<CudaSlice<f32>>,
    q_inp_norm: Option<CudaSlice<f32>>,
    k_inp_norm: Option<CudaSlice<f32>>,
    v_inp_norm: Option<CudaSlice<f32>>,
    attn_res_query: Option<CudaSlice<f32>>,
    ffn_res_query: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    router: QuantWeight,
    router_bias: Option<Vec<f32>>,
    gate_up: Vec<QuantWeight>,
    down: Vec<QuantWeight>,
    n_ff: usize,
}

struct InkLoop {
    msg_query: CudaSlice<f32>,
    down: Vec<QuantWeight>,
    gain: Vec<QuantWeight>,
    forget: Vec<QuantWeight>,
}

pub struct InkLoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    /// Most token rows one forward pass handles (longer prefill chunks are split).
    pub max_rows: usize,
}

// ---------------------------------------------------------------------------------------------
// Batch + per-sequence state
// ---------------------------------------------------------------------------------------------

struct SeqState {
    /// Positions whose K/V and conv state are folded in.
    len: usize,
    conv: CudaSlice<f32>,
}

struct Pending {
    snap: CudaSlice<f32>,
    start_pos: usize,
    tokens: Vec<u32>,
    block_table: Vec<u32>,
}

/// Device-side description of one forward pass (rows of all items concatenated).
struct Batch {
    m: usize,
    n_items: usize,
    tok_item: CudaSlice<u32>,
    tok_pos: CudaSlice<u32>,
    item_start: CudaSlice<u32>,
    item_len: CudaSlice<u32>,
    state_ptrs: CudaSlice<u64>,
    slots: CudaSlice<u32>,
    btables: CudaSlice<u32>,
    max_blocks: usize,
    tau: CudaSlice<f32>,
    ids: CudaSlice<u32>,
}

type Blk = Arc<CudaSlice<f32>>;

/// Host routing identical to the CPU reference (`route_experts_eps`): sigmoid scores, selection on
/// `score + bias`, weights = scores renormalized (`+ 1e-20`) and scaled by `weights_scale`.
pub fn route_experts(logits: &[f32], bias: Option<&[f32]>, top_k: usize, weights_scale: f32) -> Vec<(usize, f32)> {
    let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
    let mut scored: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let p = sig(l);
            (i, p + bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0), p)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(top_k);
    let mut out: Vec<(usize, f32)> = scored.into_iter().map(|(i, _, p)| (i, p)).collect();
    let sum: f32 = out.iter().map(|x| x.1).sum::<f32>() + 1e-20;
    for (_, w) in &mut out {
        *w /= sum;
        if weights_scale != 0.0 {
            *w *= weights_scale;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

pub struct InklingBackend {
    cfg: InkConfig,
    s: Arc<CudaStream>,
    k: Kernels,
    ik: InkKernels,
    token_embd: QuantWeight,
    tok_norm: CudaSlice<f32>,
    output_res_query: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    lm_head: Option<QuantWeight>,
    layers: Vec<InkLayer>,
    loops: Vec<InkLoop>,
    ones: CudaSlice<f32>,
    kv_pool: RefCell<PagedKvPool>,
    state_off: Vec<usize>,
    state_floats: usize,
    states: HashMap<SeqId, SeqState>,
    pending: HashMap<SeqId, Pending>,
    pool: RefCell<HashMap<usize, Vec<CudaSlice<f32>>>>,
    rows_cap: Cell<usize>,
    tab: RefCell<CudaSlice<u64>>,
    tab_cursor: Cell<usize>,
    max_rows: usize,
}

impl InklingBackend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: InkConfig, opts: InkLoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let ik = InkKernels::load(&s)?;
        let g = Gguf::open(&path)?;
        let h = cfg.hidden;
        let fvec = |name: &str| -> Result<CudaSlice<f32>> { Ok(load_f32_vec(&g, &s, name)?.0) };
        let opt_vec = |name: &str| load_opt_f32_vec(&g, &s, name);

        let token_embd = load_w(&g, &s, "token_embd.weight")?;
        ensure!(token_embd.n_in == h, "token_embd width {} != hidden {h}", token_embd.n_in);
        let tok_norm = match opt_vec("token_embd_norm.weight")?.or(opt_vec("blk.0.token_embd_norm.weight")?) {
            Some(v) => v,
            None => s.clone_htod(&vec![1.0f32; h])?,
        };
        let output_res_query = fvec("output_res_query.weight")?;
        let output_norm = fvec("output_norm.weight")?;
        let lm_head = g.has_tensor("output.weight").then(|| load_w(&g, &s, "output.weight")).transpose()?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}");
            let is_swa = cfg.is_swa[i];
            let w = |suffix: &str| load_w(&g, &s, &format!("{p}.{suffix}"));
            let v = |suffix: &str| fvec(&format!("{p}.{suffix}"));
            let gate_up = load_experts(&g, &s, &format!("{p}.ffn_gate_up_exps.weight"))?;
            let down = load_experts(&g, &s, &format!("{p}.ffn_down_exps.weight"))?;
            ensure!(gate_up.len() == cfg.n_experts && down.len() == cfg.n_experts, "{p}: expert count mismatch");
            let n_ff = down[0].n_in;
            ensure!(gate_up[0].n_out == 2 * n_ff, "{p}: fused gate_up width {} != 2 * {n_ff}", gate_up[0].n_out);
            layers.push(InkLayer {
                is_swa,
                n_head: cfg.n_q_heads[i],
                n_head_kv: cfg.n_kv_heads[i],
                top_k: cfg.top_k[i],
                n_extent: if is_swa { cfg.sliding_window } else { cfg.n_rel_extent },
                wq: w("attn_q.weight")?,
                wk: w("attn_k.weight")?,
                wv: w("attn_v.weight")?,
                wo: w("attn_output.weight")?,
                w_gate: w("attn_gate.weight")?,
                sink_proj: w("attn_sink_proj.weight")?,
                rel: w("attn_rel.weight")?,
                k_conv_proj: (!is_swa).then(|| w("attn_k_conv_proj.weight")).transpose()?,
                v_conv_proj: (!is_swa).then(|| w("attn_v_conv_proj.weight")).transpose()?,
                q_clip: v("attn_q_clip.weight")?,
                rel_bias: v("attn_rel_bias.weight")?,
                rel_clip: v("attn_rel_clip.weight")?,
                k_conv: v("attn_k_conv.weight")?,
                v_conv: v("attn_v_conv.weight")?,
                attn_post_conv: v("attn_post_conv.weight")?,
                ffn_post_conv: v("ffn_post_conv.weight")?,
                attn_norm: is_swa.then(|| v("attn_norm.weight")).transpose()?,
                q_inp_norm: (!is_swa).then(|| v("attn_q_inp_norm.weight")).transpose()?,
                k_inp_norm: (!is_swa).then(|| v("attn_k_inp_norm.weight")).transpose()?,
                v_inp_norm: (!is_swa).then(|| v("attn_v_inp_norm.weight")).transpose()?,
                attn_res_query: (i > 0).then(|| v("attn_res_query.weight")).transpose()?,
                ffn_res_query: v("ffn_res_query.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                router: w("ffn_gate_inp.weight")?,
                router_bias: g
                    .has_tensor(&format!("{p}.exp_probs_b.bias"))
                    .then(|| load_f32_vec(&g, &s, &format!("{p}.exp_probs_b.bias")).map(|(_, h)| h))
                    .transpose()?,
                gate_up,
                down,
                n_ff,
            });
            if (i + 1) % 8 == 0 || i + 1 == cfg.n_layers {
                tracing::info!("Inkling-2: loaded {}/{} layers", i + 1, cfg.n_layers);
            }
        }

        let mut loops = Vec::new();
        if cfg.is_loop() {
            for il in cfg.core_start..cfg.core_end {
                let p = format!("blk.{il}");
                let arr = |suffix: &str| -> Result<Vec<QuantWeight>> {
                    ["q", "k", "v", "ffn"]
                        .iter()
                        .map(|c| load_w(&g, &s, &format!("{p}.loop_{c}_ctrl_{suffix}.weight")))
                        .collect()
                };
                loops.push(InkLoop {
                    msg_query: fvec(&format!("{p}.loop_msg_query.weight"))?,
                    down: arr("down")?,
                    gain: arr("gain")?,
                    forget: arr("forget")?,
                });
            }
        }

        let (state_off, state_floats) = cfg.state_layout();
        let n_slots = cfg.n_slots();
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(8);
        let kv_dims: Vec<usize> = (0..n_slots).map(|sl| cfg.slot_kv_dim(sl)).collect();
        let bytes_per_block: usize =
            kv_dims.iter().map(|d| 2 * block_size * d * kv_dtype.bytes_per_elem()).sum::<usize>().max(1);
        // Reserve room for the activation workspace; never trust the planner budget beyond free VRAM.
        let free_budget = ctx.mem_get_info().ok().map(|(f, _)| (f as f64 * 0.8) as u64);
        let budget = match (opts.kv_bytes_budget, free_budget) {
            (0, Some(f)) => f / 2,
            (b, Some(f)) => b.min(f),
            (b, None) => b,
        };
        let num_blocks = if budget == 0 {
            ((opts.max_context / block_size + 1) * 16).clamp(64, 32768)
        } else {
            ((budget as usize) / bytes_per_block).clamp(64, 65536)
        };
        let kv_pool = PagedKvPool::allocate(&s, num_blocks, block_size, kv_dims, kv_dtype)?;
        tracing::info!(
            "Inkling-2: {n_slots} KV/conv slots, {num_blocks} KV blocks x {block_size} tokens ({:.1} GiB), conv state {:.1} MiB/seq",
            (num_blocks * bytes_per_block) as f64 / (1u64 << 30) as f64,
            (state_floats * 4) as f64 / (1u64 << 20) as f64
        );
        let ones = s.clone_htod(&vec![1.0f32; cfg.head_dim.max(1)])?;
        let tab = s.alloc_zeros::<u64>(TAB_CAP)?;
        let mut cfg = cfg;
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }
        Ok(Self {
            cfg,
            s,
            k,
            ik,
            token_embd,
            tok_norm,
            output_res_query,
            output_norm,
            lm_head,
            layers,
            loops,
            ones,
            kv_pool: RefCell::new(kv_pool),
            state_off,
            state_floats,
            states: HashMap::new(),
            pending: HashMap::new(),
            pool: RefCell::new(HashMap::new()),
            rows_cap: Cell::new(0),
            tab: RefCell::new(tab),
            tab_cursor: Cell::new(0),
            max_rows: opts.max_rows.max(64),
        })
    }

    // ---- scratch buffers -------------------------------------------------------------------

    fn ensure_rows(&self, m: usize) {
        if m > self.rows_cap.get() {
            self.pool.borrow_mut().clear();
            self.rows_cap.set(m.max(64).next_power_of_two());
        }
    }

    /// A `[rows_cap, dim]` f32 scratch buffer (contents unspecified).
    fn buf(&self, dim: usize) -> Result<CudaSlice<f32>> {
        let len = self.rows_cap.get() * dim;
        if let Some(b) = self.pool.borrow_mut().get_mut(&len).and_then(|v| v.pop()) {
            return Ok(b);
        }
        Ok(self.s.alloc_zeros::<f32>(len)?)
    }

    fn give(&self, b: CudaSlice<f32>) {
        self.pool.borrow_mut().entry(b.len()).or_default().push(b);
    }

    fn copy_buf(&self, src: &CudaSlice<f32>, dim: usize) -> Result<CudaSlice<f32>> {
        let mut d = self.buf(dim)?;
        self.s.memcpy_dtod(src, &mut d)?;
        Ok(d)
    }

    fn ptr_of(&self, b: &CudaSlice<f32>) -> u64 {
        b.device_ptr(&self.s).0
    }

    // ---- building blocks -------------------------------------------------------------------

    /// Depth-attention mix of `blocks` + `cur` against `n_q` learned queries.
    fn mix(
        &self,
        b: &Batch,
        blocks: &[Blk],
        cur: &CudaSlice<f32>,
        query: &CudaSlice<f32>,
        n_q: usize,
    ) -> Result<Vec<CudaSlice<f32>>> {
        let h = self.cfg.hidden;
        ensure!(blocks.len() < MAX_MIX_STATES, "too many depth-attention states ({})", blocks.len() + 1);
        let mut outs = Vec::with_capacity(n_q);
        let mut host: Vec<u64> = Vec::with_capacity(n_q + blocks.len());
        for _ in 0..n_q {
            let o = self.buf(h)?;
            host.push(self.ptr_of(&o));
            outs.push(o);
        }
        host.extend(blocks.iter().map(|bl| self.ptr_of(bl)));
        let off = self.tab_cursor.get();
        ensure!(off + host.len() <= TAB_CAP, "device pointer table exhausted");
        self.tab_cursor.set(off + host.len());
        let mut tab = self.tab.borrow_mut();
        self.s.memcpy_htod(&host, &mut tab.slice_mut(off..off + host.len()))?;
        self.ik.mix(
            &tab.slice(off..off + host.len()),
            n_q as u32,
            blocks.len() as u32,
            cur,
            query,
            b.m as u32,
            h as u32,
            1e-6,
        )?;
        Ok(outs)
    }

    /// Loop control gate: `cur - tanh(forget) * cur + tanh(gain) * msg`.
    fn control(
        &self,
        b: &Batch,
        cur: &CudaSlice<f32>,
        msg: &CudaSlice<f32>,
        lp: &InkLoop,
        ctrl: usize,
    ) -> Result<CudaSlice<f32>> {
        let (h, m) = (self.cfg.hidden, b.m);
        let rank = lp.down[ctrl].n_out;
        let mut concat = self.buf(2 * h)?;
        self.ik.cat_norm2(&mut concat, cur, msg, m as u32, h as u32, 1e-6)?;
        let mut gate = self.buf(rank)?;
        lp.down[ctrl].matmul(&self.k, &mut gate, &concat, None, m as u32)?;
        self.give(concat);
        let mut gain = self.buf(h)?;
        let mut forget = self.buf(h)?;
        lp.gain[ctrl].matmul(&self.k, &mut gain, &gate, None, m as u32)?;
        lp.forget[ctrl].matmul(&self.k, &mut forget, &gate, None, m as u32)?;
        self.give(gate);
        let mut out = self.buf(h)?;
        self.ik.ctrl_apply(&mut out, cur, msg, &gain, &forget, (m * h) as u32)?;
        self.give(gain);
        self.give(forget);
        Ok(out)
    }

    fn norm(&self, b: &Batch, x: &CudaSlice<f32>, w: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let h = self.cfg.hidden;
        let mut out = self.buf(h)?;
        self.k.rms_norm(&mut out, x, w, self.cfg.eps, b.m as u32, h as u32)?;
        Ok(out)
    }

    fn proj(&self, b: &Batch, w: &QuantWeight, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let mut out = self.buf(w.n_out)?;
        w.matmul(&self.k, &mut out, x, None, b.m as u32)?;
        Ok(out)
    }

    /// Routed experts of one layer; returns `[m, hidden]` (before the FFN post-conv).
    fn run_moe(&self, b: &Batch, l: &InkLayer, ffn_normed: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let (m, h, n_exp, n_ff) = (b.m, self.cfg.hidden, self.cfg.n_experts, l.n_ff);
        let mut logits = self.buf(n_exp)?;
        l.router.matmul(&self.k, &mut logits, ffn_normed, None, m as u32)?;
        let mut host = vec![0.0f32; m * n_exp];
        self.s.memcpy_dtoh(&logits.slice(0..m * n_exp), &mut host)?;
        self.s.synchronize()?;
        self.give(logits);
        let mut by_exp: BTreeMap<usize, Vec<(u32, f32)>> = BTreeMap::new();
        for r in 0..m {
            for (e, w) in route_experts(
                &host[r * n_exp..(r + 1) * n_exp],
                l.router_bias.as_deref(),
                l.top_k,
                self.cfg.weights_scale,
            ) {
                by_exp.entry(e).or_default().push((r as u32, w));
            }
        }
        let mut out = self.buf(h)?;
        self.s.memset_zeros(&mut out)?;
        let (mut idx_all, mut w_all, mut spans) = (Vec::new(), Vec::new(), Vec::new());
        for (e, rows) in &by_exp {
            let a = idx_all.len();
            for &(r, w) in rows {
                idx_all.push(r);
                w_all.push(w);
            }
            spans.push((*e, a, idx_all.len()));
        }
        let idx_dev = self.s.clone_htod(&idx_all)?;
        let w_dev = self.s.clone_htod(&w_all)?;
        let (mut gx, mut gu, mut mid, mut dn) = (self.buf(h)?, self.buf(2 * n_ff)?, self.buf(n_ff)?, self.buf(h)?);
        for (e, a, z) in spans {
            let n = z - a;
            let (idx, w) = (idx_dev.slice(a..z), w_dev.slice(a..z));
            self.ik.gather_rows(&mut gx, ffn_normed, &idx, (n * h) as u32, h as u32)?;
            l.gate_up[e].matmul(&self.k, &mut gu, &gx, None, n as u32)?;
            self.ik.situ(
                &mut mid,
                &gu,
                (n * n_ff) as u32,
                n_ff as u32,
                self.cfg.situ_beta,
                self.cfg.situ_linear_beta,
            )?;
            l.down[e].matmul(&self.k, &mut dn, &mid, None, n as u32)?;
            self.ik.scatter_add_w(&mut out, &dn, &idx, &w, (n * h) as u32, h as u32)?;
        }
        for t in [gx, gu, mid, dn] {
            self.give(t);
        }
        Ok(out)
    }

    /// One physical layer applied at cache slot `slot` (`ip` = whose weights). Returns the new residual stream.
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        b: &Batch,
        slot: usize,
        ip: usize,
        cur_in: &CudaSlice<f32>,
        blocks: &mut Vec<Blk>,
        msgs: Option<&[CudaSlice<f32>]>,
        loop_idx: Option<usize>,
    ) -> Result<CudaSlice<f32>> {
        let cfg = &self.cfg;
        let l = &self.layers[ip];
        let (m, h, hd) = (b.m, cfg.hidden, cfg.head_dim);
        let (nqh, nkvh, n_rel) = (l.n_head, l.n_head_kv, cfg.n_rel);
        let (q_dim, kv_dim) = (nqh * hd, nkvh * hd);
        let past = cfg.n_conv - 1;
        let off = self.state_off[slot];
        let (k_off, v_off) = (off, off + kv_dim * past);
        let (attn_post_off, ffn_post_off) = (off + 2 * kv_dim * past, off + (2 * kv_dim + h) * past);
        let mu = m as u32;
        let lp = loop_idx.map(|i| &self.loops[i]);

        // 1. attention inputs: depth mix, optional loop control, RMSNorm.
        let mut raw: Vec<CudaSlice<f32>> = match &l.attn_res_query {
            Some(qw) if l.is_swa => self.mix(b, blocks, cur_in, qw, 1)?,
            Some(qw) => self.mix(b, blocks, cur_in, qw, 3)?,
            None => vec![self.copy_buf(cur_in, h)?],
        };
        if let (Some(msgs), Some(lp)) = (msgs, lp) {
            let base = if raw.len() == 1 { None } else { Some(()) };
            let mut ctl = Vec::with_capacity(3);
            for j in 0..3 {
                let src = if base.is_some() { &raw[j] } else { &raw[0] };
                ctl.push(self.control(b, src, &msgs[j], lp, j)?);
            }
            for r in raw.drain(..) {
                self.give(r);
            }
            raw = ctl;
        }
        let ins: Vec<CudaSlice<f32>> = if l.is_swa {
            let w = l.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
            let v: Vec<_> = raw.iter().map(|r| self.norm(b, r, w)).collect::<Result<_>>()?;
            v
        } else {
            let ws = [&l.q_inp_norm, &l.k_inp_norm, &l.v_inp_norm];
            if raw.len() == 1 {
                raw.push(self.copy_buf(&raw[0], h)?);
                raw.push(self.copy_buf(&raw[0], h)?);
            }
            (0..3)
                .map(|j| self.norm(b, &raw[j], ws[j].as_ref().context("full-attn layer missing input norm")?))
                .collect::<Result<_>>()?
        };
        for r in raw {
            self.give(r);
        }
        let inp = |j: usize| &ins[if ins.len() == 1 { 0 } else { j }];

        // 2. projections.
        let mut q = self.proj(b, &l.wq, inp(0))?;
        let k_raw = self.proj(b, &l.wk, inp(1))?;
        let v_raw = self.proj(b, &l.wv, inp(2))?;
        let mut r_cur = self.proj(b, &l.rel, inp(0))?;
        let sinks = self.proj(b, &l.sink_proj, inp(0))?;
        let mut attn_gate = self.proj(b, &l.w_gate, inp(0))?;
        let (k_dyn, v_dyn) = match (&l.k_conv_proj, &l.v_conv_proj) {
            (Some(kp), Some(vp)) => (Some(self.proj(b, kp, inp(1))?), Some(self.proj(b, vp, inp(2))?)),
            _ => (None, None),
        };
        for t in ins {
            self.give(t);
        }
        let n_conv = cfg.n_conv as u32;
        let mut k = self.buf(kv_dim)?;
        let mut v = self.buf(kv_dim)?;
        self.ik.convolve(
            &mut k,
            &k_raw,
            &l.k_conv,
            k_dyn.as_ref(),
            b,
            k_off as u32,
            kv_dim as u32,
            n_conv,
            nkvh as u32,
        )?;
        self.ik.convolve(
            &mut v,
            &v_raw,
            &l.v_conv,
            v_dyn.as_ref(),
            b,
            v_off as u32,
            kv_dim as u32,
            n_conv,
            nkvh as u32,
        )?;
        for t in [k_raw, v_raw].into_iter().chain(k_dyn).chain(v_dyn) {
            self.give(t);
        }

        // 3. clip / normalize; full-attention layers also apply the log-scaled position multiplier.
        let tau = (!l.is_swa).then_some(&b.tau);
        self.ik.l2_clip(&mut q, Some(&l.q_clip), tau, mu, nqh as u32, hd as u32, cfg.qk_clip)?;
        self.ik.l2_clip(&mut k, None, None, mu, nkvh as u32, hd as u32, cfg.qk_clip)?;
        self.k.rms_norm_inplace(&mut v, &self.ones, cfg.eps, (m * nkvh) as u32, hd as u32)?;
        self.ik.l2_clip(&mut r_cur, Some(&l.rel_clip), tau, mu, nqh as u32, n_rel as u32, cfg.rel_clip)?;

        // 4. K/V into the paged pool and relative-bias sink attention.
        let mut attn_out = self.buf(q_dim)?;
        {
            let mut pool = self.kv_pool.borrow_mut();
            pool.write_layer(&self.k, slot, &k, &v, &b.slots, mu)?;
            let bs = pool.block_size as u32;
            let dtype = pool.dtype.code();
            let dims = AttnDims {
                n_q: nqh as u32,
                n_kv: nkvh as u32,
                head_dim: hd as u32,
                n_rel: n_rel as u32,
                n_extent: l.n_extent as u32,
                window: if l.is_swa { cfg.sliding_window as u32 } else { 0 },
            };
            self.ik.attn(
                &mut attn_out,
                &q,
                &r_cur,
                &sinks,
                &l.rel_bias,
                &pool.k_pools[slot],
                &pool.v_pools[slot],
                b,
                bs,
                dims,
                1.0 / (hd as f32).sqrt(),
                dtype,
            )?;
        }
        for t in [q, k, v, r_cur, sinks] {
            self.give(t);
        }

        // 5. sigmoid output gate, wo, post-conv.
        self.k.sigmoid_inplace(&mut attn_gate, (m * q_dim) as u32)?;
        self.k.mul_assign(&mut attn_out, &attn_gate, (m * q_dim) as u32)?;
        self.give(attn_gate);
        let wo_out = self.proj(b, &l.wo, &attn_out)?;
        self.give(attn_out);
        let mut attn_o = self.buf(h)?;
        self.ik.convolve(
            &mut attn_o,
            &wo_out,
            &l.attn_post_conv,
            None,
            b,
            attn_post_off as u32,
            h as u32,
            n_conv,
            0,
        )?;
        self.give(wo_out);

        // 6. block attention residual boundary.
        let ffn_inp = if ip.is_multiple_of(cfg.attn_res_block_size) {
            blocks.push(Arc::new(self.copy_buf(cur_in, h)?));
            attn_o
        } else {
            self.k.add_assign(&mut attn_o, cur_in, (m * h) as u32)?;
            attn_o
        };

        // 7. MoE FFN: depth mix, optional loop control, norm, routed SiTU-GLU experts, post-conv.
        let mut ffn_x = self.mix(b, blocks, &ffn_inp, &l.ffn_res_query, 1)?.pop().context("mix returned no output")?;
        if let (Some(msgs), Some(lp)) = (msgs, lp) {
            let c = self.control(b, &ffn_x, &msgs[3], lp, 3)?;
            self.give(std::mem::replace(&mut ffn_x, c));
        }
        let ffn_normed = self.norm(b, &ffn_x, &l.ffn_norm)?;
        self.give(ffn_x);
        let moe = self.run_moe(b, l, &ffn_normed)?;
        self.give(ffn_normed);
        let mut moe_conv = self.buf(h)?;
        self.ik.convolve(&mut moe_conv, &moe, &l.ffn_post_conv, None, b, ffn_post_off as u32, h as u32, n_conv, 0)?;
        self.give(moe);
        let mut out = ffn_inp;
        self.k.add_assign(&mut out, &moe_conv, (m * h) as u32)?;
        self.give(moe_conv);
        Ok(out)
    }

    /// Embedding + `token_embd_norm`, all layers (with the looped core), output depth mix.
    fn run_layers(&self, b: &Batch, items: &[ForwardItem]) -> Result<CudaSlice<f32>> {
        let (m, h) = (b.m, self.cfg.hidden);
        let mut x = self.buf(h)?;
        self.token_embd.gather(&self.k, &mut x, &b.ids, m as u32)?;
        // Items with multimodal soft-token overrides skip the embedding norm (CPU-reference behavior).
        let normed = self.norm(b, &x, &self.tok_norm)?;
        let mut row0 = 0usize;
        for it in items {
            let n = it.tokens.len();
            if it.embed_overrides.is_empty() {
                self.s
                    .memcpy_dtod(&normed.slice(row0 * h..(row0 + n) * h), &mut x.slice_mut(row0 * h..(row0 + n) * h))?;
            } else {
                for (off, flat) in &it.embed_overrides {
                    let n_soft = flat.len() / h.max(1);
                    for s in 0..n_soft {
                        if off + s < n {
                            let r = row0 + off + s;
                            self.s.memcpy_htod(&flat[s * h..(s + 1) * h], &mut x.slice_mut(r * h..(r + 1) * h))?;
                        }
                    }
                }
            }
            row0 += n;
        }
        self.give(normed);

        let cfg = &self.cfg;
        let mut blocks: Vec<Blk> = Vec::new();
        let mut cur = x;
        let step = |cur: &mut CudaSlice<f32>,
                    slot: usize,
                    ip: usize,
                    blocks: &mut Vec<Blk>,
                    msgs: Option<&[CudaSlice<f32>]>,
                    li: Option<usize>|
         -> Result<()> {
            let nc = self.run_layer(b, slot, ip, cur, blocks, msgs, li)?;
            self.give(std::mem::replace(cur, nc));
            Ok(())
        };
        if !cfg.is_loop() {
            for il in 0..cfg.n_layers {
                step(&mut cur, il, il, &mut blocks, None, None)?;
            }
        } else {
            for il in 0..cfg.core_start {
                step(&mut cur, il, il, &mut blocks, None, None)?;
            }
            let prelude = self.copy_buf(&cur, h)?;
            let prelude_blocks = blocks.clone();
            let core_len = cfg.core_end - cfg.core_start;
            for pass in 0..cfg.n_passes {
                let mut bank: Vec<Blk> = Vec::new();
                let mut bank_out: Option<CudaSlice<f32>> = None;
                if pass > 0 {
                    bank = blocks.get(prelude_blocks.len() + 1..).map(|s| s.to_vec()).unwrap_or_default();
                    bank_out = Some(std::mem::replace(&mut cur, self.copy_buf(&prelude, h)?));
                    blocks = prelude_blocks.clone();
                }
                for ip in cfg.core_start..cfg.core_end {
                    if pass == 0 {
                        step(&mut cur, ip, ip, &mut blocks, None, None)?;
                    } else {
                        let slot = cfg.n_layers + (pass - 1) * core_len + (ip - cfg.core_start);
                        let li = ip - cfg.core_start;
                        let msgs =
                            self.mix(b, &bank, bank_out.as_ref().context("bank_out")?, &self.loops[li].msg_query, 4)?;
                        step(&mut cur, slot, ip, &mut blocks, Some(msgs.as_slice()), Some(li))?;
                        for t in msgs {
                            self.give(t);
                        }
                    }
                }
                if let Some(bo) = bank_out {
                    self.give(bo);
                }
            }
            self.give(prelude);
            for il in cfg.core_end..cfg.n_layers {
                step(&mut cur, il, il, &mut blocks, None, None)?;
            }
        }
        let mixed = self.mix(b, &blocks, &cur, &self.output_res_query, 1)?.pop().context("mix returned no output")?;
        self.give(cur);
        for bl in blocks {
            if let Ok(buf) = Arc::try_unwrap(bl) {
                self.give(buf);
            }
        }
        Ok(mixed)
    }

    /// Output norm + LM head (+ scale / softcap) for the selected hidden rows -> host logits (unpadded vocab).
    fn lm_rows(&self, mixed: &CudaSlice<f32>, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let (h, v) = (self.cfg.hidden, self.cfg.vocab);
        let n = rows.len();
        let mut sel = self.s.alloc_zeros::<f32>(n * h)?;
        for (i, &r) in rows.iter().enumerate() {
            self.s.memcpy_dtod(&mixed.slice(r * h..(r + 1) * h), &mut sel.slice_mut(i * h..(i + 1) * h))?;
        }
        let mut normed = self.s.alloc_zeros::<f32>(n * h)?;
        self.k.rms_norm(&mut normed, &sel, &self.output_norm, self.cfg.eps, n as u32, h as u32)?;
        let mut logits = self.s.alloc_zeros::<f32>(n * v)?;
        self.lm_head.as_ref().unwrap_or(&self.token_embd).matmul(&self.k, &mut logits, &normed, None, n as u32)?;
        if (self.cfg.logit_scale - 1.0).abs() > f32::EPSILON {
            self.k.scale(&mut logits, self.cfg.logit_scale, (n * v) as u32)?;
        }
        if self.cfg.final_softcap > 0.0 {
            self.k.softcap(&mut logits, self.cfg.final_softcap, (n * v) as u32)?;
        }
        self.s.synchronize()?;
        let all = self.s.clone_dtoh(&logits)?;
        Ok(all.chunks_exact(v).map(|r| r[..self.cfg.vocab_unpadded].to_vec()).collect())
    }

    // ---- sequence state --------------------------------------------------------------------

    fn zero_state(&self) -> Result<SeqState> {
        Ok(SeqState { len: 0, conv: self.s.alloc_zeros::<f32>(self.state_floats)? })
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<()> {
        if !self.states.contains_key(&seq) {
            let st = self.zero_state()?;
            self.states.insert(seq, st);
        }
        let st = self.states.get_mut(&seq).unwrap();
        if st.len == start_pos {
            return Ok(());
        }
        if start_pos == 0 {
            self.s.memset_zeros(&mut st.conv)?;
            st.len = 0;
            return Ok(());
        }
        bail!(
            "Inkling-2 conv state of seq {seq} is at position {} but the forward starts at {start_pos}: \
             the recurrent state cannot be rebuilt from a prefix-cache hit (run with prefix caching off)",
            st.len
        )
    }

    fn snapshot(&self, seq: SeqId) -> Result<CudaSlice<f32>> {
        let st = &self.states[&seq];
        let mut snap = self.s.alloc_zeros::<f32>(self.state_floats)?;
        self.s.memcpy_dtod(&st.conv, &mut snap)?;
        Ok(snap)
    }

    // ---- forward ---------------------------------------------------------------------------

    /// One forward over `items` (rows of all items run together). Returns, per item, the logits of its
    /// last row (`all_rows = false`) or of every row (`true`) when `need_logits`, else an empty vec.
    fn forward_group(
        &mut self,
        items: &[ForwardItem],
        all_rows: bool,
        record_pending: bool,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        ensure!(items.iter().all(|it| !it.tokens.is_empty()), "empty forward item");
        ensure!(m <= self.max_rows || all_rows, "forward group of {m} rows exceeds the {} row limit", self.max_rows);
        for (i, it) in items.iter().enumerate() {
            ensure!(items[..i].iter().all(|o| o.seq != it.seq), "sequence {} appears twice in one forward", it.seq);
            for &tok in &it.tokens {
                ensure!((tok as usize) < self.cfg.vocab, "token {tok} >= vocab {}", self.cfg.vocab);
            }
        }
        self.ensure_rows(m);
        self.tab_cursor.set(0);
        for it in items {
            if !record_pending {
                self.pending.remove(&it.seq);
            }
            self.ensure_state(it.seq, it.start_pos)?;
            if record_pending {
                let snap = self.snapshot(it.seq)?;
                self.pending.insert(
                    it.seq,
                    Pending {
                        snap,
                        start_pos: it.start_pos,
                        tokens: it.tokens.clone(),
                        block_table: it.block_table.clone(),
                    },
                );
            }
        }
        let res = self.run_group(items, all_rows);
        if res.is_err() {
            for it in items {
                self.states.remove(&it.seq);
                self.pending.remove(&it.seq);
            }
        } else {
            for it in items {
                if let Some(st) = self.states.get_mut(&it.seq) {
                    st.len = it.start_pos + it.tokens.len();
                }
            }
        }
        res
    }

    fn run_group(&self, items: &[ForwardItem], all_rows: bool) -> Result<Vec<Vec<Vec<f32>>>> {
        let cfg = &self.cfg;
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        let max_blocks = items.iter().map(|it| it.block_table.len()).max().unwrap_or(1).max(1);
        let (mut ids, mut tok_item, mut tok_pos, mut slots, mut tau) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut item_start, mut item_len, mut sptrs) = (vec![], vec![], vec![]);
        let mut btables = vec![0u32; items.len() * max_blocks];
        {
            let pool = self.kv_pool.borrow();
            let mut row = 0u32;
            for (i, it) in items.iter().enumerate() {
                ids.extend_from_slice(&it.tokens);
                slots.extend(pool.build_slots(&it.block_table, it.start_pos, it.tokens.len())?);
                btables[i * max_blocks..i * max_blocks + it.block_table.len()].copy_from_slice(&it.block_table);
                item_start.push(row);
                item_len.push(it.tokens.len() as u32);
                row += it.tokens.len() as u32;
                for t in 0..it.tokens.len() {
                    let pos = it.start_pos + t;
                    tok_item.push(i as u32);
                    tok_pos.push(pos as u32);
                    let ratio = ((pos + 1) as f32 / cfg.log_scale_floor.max(1e-6)).max(1.0);
                    tau.push(1.0 + cfg.log_scale_alpha * ratio.ln());
                }
                sptrs.push(self.states[&it.seq].conv.device_ptr(&self.s).0);
            }
        }
        let s = &self.s;
        let b = Batch {
            m,
            n_items: items.len(),
            tok_item: s.clone_htod(&tok_item)?,
            tok_pos: s.clone_htod(&tok_pos)?,
            item_start: s.clone_htod(&item_start)?,
            item_len: s.clone_htod(&item_len)?,
            state_ptrs: s.clone_htod(&sptrs)?,
            slots: s.clone_htod(&slots)?,
            btables: s.clone_htod(&btables)?,
            max_blocks,
            tau: s.clone_htod(&tau)?,
            ids: s.clone_htod(&ids)?,
        };
        let mixed = self.run_layers(&b, items)?;
        let mut sel = Vec::new();
        let mut row0 = 0usize;
        let mut counts = Vec::with_capacity(items.len());
        for it in items {
            let n = it.tokens.len();
            let mut c = 0;
            if it.need_logits {
                if all_rows {
                    sel.extend(row0..row0 + n);
                    c = n;
                } else {
                    sel.push(row0 + n - 1);
                    c = 1;
                }
            }
            counts.push(c);
            row0 += n;
        }
        let mut out = Vec::with_capacity(items.len());
        if sel.is_empty() {
            s.synchronize()?;
            out.resize(items.len(), vec![]);
        } else {
            let mut rows = self.lm_rows(&mixed, &sel)?.into_iter();
            for c in counts {
                out.push(rows.by_ref().take(c).collect());
            }
        }
        self.give(mixed);
        Ok(out)
    }

    /// Split an item into pieces of at most `max_rows` tokens (multimodal overrides re-based per piece).
    fn split_item(&self, it: &ForwardItem) -> Vec<ForwardItem> {
        let h = self.cfg.hidden.max(1);
        let n = it.tokens.len();
        let mut out = Vec::new();
        let mut c0 = 0;
        while c0 < n {
            let c1 = (c0 + self.max_rows).min(n);
            let mut overrides = Vec::new();
            for (off, flat) in &it.embed_overrides {
                for s in 0..flat.len() / h {
                    let p = off + s;
                    if p >= c0 && p < c1 {
                        overrides.push((p - c0, Arc::new(flat[s * h..(s + 1) * h].to_vec())));
                    }
                }
            }
            out.push(ForwardItem {
                seq: it.seq,
                tokens: it.tokens[c0..c1].to_vec(),
                start_pos: it.start_pos + c0,
                block_table: it.block_table.clone(),
                need_logits: it.need_logits && c1 == n,
                embed_overrides: overrides,
            });
            c0 = c1;
        }
        out
    }
}

impl Backend for InklingBackend {
    fn info(&self) -> BackendInfo {
        let pool = self.kv_pool.borrow();
        BackendInfo {
            num_kv_blocks: pool.num_blocks,
            block_size: pool.block_size,
            vocab: self.cfg.vocab_unpadded,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        // Pack items into groups of <= max_rows rows (long prefills are split into sequential pieces).
        let mut groups: Vec<Vec<ForwardItem>> = vec![vec![]];
        let mut rows = 0usize;
        let mut owner: Vec<usize> = Vec::new(); // for each piece: index of the originating item
        for (i, it) in items.iter().enumerate() {
            let pieces = if it.tokens.len() > self.max_rows { self.split_item(it) } else { vec![it.clone()] };
            for p in pieces {
                if rows + p.tokens.len() > self.max_rows && !groups.last().unwrap().is_empty() {
                    groups.push(vec![]);
                    rows = 0;
                }
                rows += p.tokens.len();
                groups.last_mut().unwrap().push(p);
                owner.push(i);
            }
        }
        // A sequence split over several groups must be fed in order; groups run sequentially.
        let mut per_item: Vec<Option<Vec<f32>>> = vec![None; items.len()];
        let mut piece = 0usize;
        for g in &groups {
            let res = self.forward_group(g, false, false)?;
            for r in res {
                if let Some(row) = r.into_iter().next() {
                    per_item[owner[piece]] = Some(row);
                }
                piece += 1;
            }
        }
        Ok(items.iter().zip(per_item).filter(|(it, _)| it.need_logits).map(|(_, r)| r.unwrap_or_default()).collect())
    }

    fn mixed_batch(&self) -> bool {
        true
    }

    fn batched_verify(&self) -> bool {
        true
    }

    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let it = ForwardItem {
            seq,
            tokens: tokens.to_vec(),
            start_pos,
            block_table: block_table.to_vec(),
            need_logits: true,
            embed_overrides: vec![],
        };
        Ok(self.forward_group(&[it], true, true)?.pop().unwrap_or_default())
    }

    fn verify_batch(&mut self, items: &[ForwardItem], _greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        let items: Vec<ForwardItem> = items
            .iter()
            .cloned()
            .map(|mut it| {
                it.need_logits = true;
                it
            })
            .collect();
        let rows = self.forward_group(&items, true, true)?;
        Ok(rows.into_iter().map(|r| r.into_iter().map(StepLogits::Full).collect()).collect())
    }

    /// Roll the recurrent state back after speculative rejection: restore the pre-verify snapshot and
    /// replay the accepted prefix. (K/V rows past `new_computed_len` are simply overwritten later.)
    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let Some(p) = self.pending.remove(&seq) else { return };
        let full_end = p.start_pos + p.tokens.len();
        if new_computed_len >= full_end {
            return;
        }
        let n_keep = new_computed_len.saturating_sub(p.start_pos);
        let restored = match self.states.get_mut(&seq) {
            Some(st) => match self.s.memcpy_dtod(&p.snap, &mut st.conv) {
                Ok(()) => {
                    st.len = p.start_pos;
                    true
                }
                Err(e) => {
                    tracing::warn!(seq, "Inkling-2 snapshot restore failed: {e:#}");
                    false
                }
            },
            None => false,
        };
        if !restored {
            self.states.remove(&seq);
            return;
        }
        if n_keep > 0 {
            let it = ForwardItem {
                seq,
                tokens: p.tokens[..n_keep].to_vec(),
                start_pos: p.start_pos,
                block_table: p.block_table,
                need_logits: false,
                embed_overrides: vec![],
            };
            if let Err(e) = self.forward_group(&[it], false, false) {
                tracing::warn!(seq, "Inkling-2 rollback replay failed: {e:#}");
            }
        }
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Inkling-2 is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        self.states.remove(&seq);
        self.pending.remove(&seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_matches_reference_semantics() {
        let logits = [0.5f32, -1.0, 2.0, 0.1, 1.5];
        let bias = [0.0f32, 0.0, -5.0, 0.0, 0.0];
        let r = route_experts(&logits, Some(&bias), 2, 2.0);
        // Expert 2 has the top sigmoid but a large negative bias: selection uses score + bias.
        let ids: Vec<usize> = r.iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![4, 0]);
        let sum: f32 = r.iter().map(|x| x.1).sum();
        assert!((sum - 2.0).abs() < 1e-4, "weights renormalize to weights_scale, got {sum}");
    }

    #[test]
    fn requant_fallback_is_close_for_kernel_less_types() {
        // Q2_0 has no GPU kernel: its dequantized values must survive the Q8_0 round trip.
        let (n_in, n_out) = (128usize, 3usize);
        let nb = n_in / 64 * n_out;
        let mut raw = vec![0u8; nb * 18];
        for b in 0..nb {
            let d = half::f16::from_f32(0.04 + (b % 3) as f32 * 0.01).to_le_bytes();
            raw[b * 18] = d[0];
            raw[b * 18 + 1] = d[1];
            for j in 0..16 {
                raw[b * 18 + 2 + j] = ((b * 19 + j * 13) & 0xff) as u8;
            }
        }
        assert!(!GgmlType::Q2_0.has_gpu_kernel());
        let packed = requant_to_q8_0(GgmlType::Q2_0, &raw, n_in, n_out).unwrap();
        assert_eq!(packed.len(), GgmlType::Q8_0.bytes_for((n_in * n_out) as u64));
        let (mut a, mut b) = (vec![0f32; n_in], vec![0f32; n_in]);
        let (rs, rq) = (GgmlType::Q2_0.bytes_for(n_in as u64), GgmlType::Q8_0.bytes_for(n_in as u64));
        for r in 0..n_out {
            ops::dequant_gguf_row(GgmlType::Q2_0, &raw[r * rs..(r + 1) * rs], &mut a).unwrap();
            ops::dequant_gguf_row(GgmlType::Q8_0, &packed[r * rq..(r + 1) * rq], &mut b).unwrap();
            let amax = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() <= amax / 127.0, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn config_and_state_layout_of_the_synthetic_loop_model() {
        let path = tllm_wgpu::build_synthetic_inkling2_loop_gguf("cuda-cfg");
        let g = Gguf::open(&path).unwrap();
        let cfg = InkConfig::from_gguf(&g).unwrap();
        assert_eq!((cfg.n_layers, cfg.core_start, cfg.core_end, cfg.n_passes), (3, 1, 2, 2));
        assert_eq!(cfg.n_slots(), 4); // 3 physical + 1 extra pass of the 1-layer core
        assert_eq!(cfg.slot_layer(3), 1);
        assert_eq!((cfg.hidden, cfg.head_dim, cfg.n_conv, cfg.vocab_unpadded, cfg.vocab), (64, 32, 3, 12, 16));
        let (off, total) = cfg.state_layout();
        // (n_conv - 1) * (2 * kv_dim + 2 * hidden) per slot, kv_dim = 32.
        let per = 2 * (2 * 32 + 2 * 64);
        assert_eq!(off, vec![0, per, 2 * per, 3 * per]);
        assert_eq!(total, 4 * per);
        assert_eq!(cfg.is_swa, vec![true, false, true]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn agree(c: &[f32], g: &[f32], what: &str) {
        assert_eq!(c.len(), g.len(), "{what}: logits length");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in c.iter().zip(g) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "{what}: non-finite logits");
        // F16 KV and the Q8_0 re-quantization of the Q2_0 / IQ3_S experts bound the agreement.
        assert!(cos >= 0.995, "{what}: cosine {cos}");
        let mut idx: Vec<usize> = (0..g.len()).collect();
        idx.sort_by(|&x, &y| g[y].total_cmp(&g[x]));
        assert!(idx.iter().take(3).any(|&i| i == am(c)), "{what}: CPU argmax {} not in CUDA top-3", am(c));
    }

    /// CUDA logits vs the CPU reference on the synthetic looped Inkling-2 model across prefill, decode,
    /// speculative verify + truncate (snapshot / replay) and a multi-token continuation, plus a
    /// two-sequence mixed batch. Skips cleanly without an NVIDIA driver.
    #[test]
    fn cuda_matches_cpu_reference_prefill_decode_verify_truncate() {
        if !crate::driver_present() {
            eprintln!("skip cuda_matches_cpu_reference_prefill_decode_verify_truncate: no NVIDIA driver on this host");
            return;
        }
        use tllm_wgpu::{CpuGgufBackend, TieredBudget};
        let path = tllm_wgpu::build_synthetic_inkling2_loop_gguf("cuda-parity");
        let budget = TieredBudget { vram_bytes: 0, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = CpuGgufBackend::load(&path, budget).unwrap();
        let g = Gguf::open(&path).unwrap();
        let cfg = InkConfig::from_gguf(&g).unwrap();
        let opts = InkLoadOpts {
            ordinal: 0,
            cc: ComputeCap::new(8, 0),
            kv_bytes_budget: 0,
            kv_cache_dtype: "f16".into(),
            kv_block_size: 8,
            max_context: 64,
            max_rows: 8,
        };
        let mut gpu = InklingBackend::load(&path, cfg, opts).unwrap();
        let bt: Vec<u32> = (0..8).collect();
        let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos,
            block_table: bt.clone(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let seq = 1u64;
        // Prompt longer than `max_rows` exercises the chunked-prefill split.
        let prompt = vec![1u32, 3, 5, 7, 2, 4, 6, 8, 9, 10];
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let o = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &o[0], "prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode pos {pos}"));
            pos += 1;
        }
        let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &bt).unwrap();
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &bt).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        pos += 1;
        cpu.truncate_seq(seq, pos);
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        // Mixed batch: a second sequence prefills while the first decodes.
        let c = cpu.forward(&[item(seq, vec![2], pos), item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        let o = gpu.forward(&[item(seq, vec![2], pos), item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        agree(&c[0], &o[0], "mixed batch decode row");
        agree(&c[1], &o[1], "mixed batch prefill row");
        gpu.release(seq);
        gpu.release(2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
