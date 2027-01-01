//! NVIDIA Dory2.0 (`dory2`, Dory2ForCausalLM) CUDA backend: a looped hybrid of Gated DeltaProduct (GDP),
//! full-attention and squared-ReLU MLP sublayers.
//!
//! Layer stack: `n_input` layers, then `n_recurrent` layers executed `K` times (K = 1..=4, chosen per
//! request), then `n_output` layers. Every sublayer is `x += mixer(rmsnorm(x))`; the recurrent and output
//! sublayers are additionally loop-conditioned (FiLM scale / shift on the normed input, a low-rank
//! adapter, a branch gate) and each loop re-enters through a conditioned norm plus the input block's
//! output and ends in a gated state blend. The conditioning vectors depend only on the weights and the
//! loop count, so they are precomputed on the host for every (K, step) into device tables at load time.
//!
//! Every recurrent layer keeps one recurrent state (GDP) / one KV cache (attention) PER LOOP (vLLM
//! `per_loop` mode). A forward pass runs the items of one loop count together; items with different loop
//! counts are grouped and run as separate passes.
//!
//! Weights come from the llama.cpp-layout GGUF (BF16 or per-matrix NVFP4/BF16) or the Hugging Face BF16
//! safetensors checkpoint. Dense weights run as `Q8_0` on the GPU (BF16 is re-quantized at load; quantized GGUF
//! types keep their native format only with `TLLM_D2_NATIVE=1`, see `keeps_native_quant`; NVFP4
//! stays native), through the same tuned GEMV / tensor-core GEMM paths as the Nemotron-H backend. The GDP
//! conv + gated norm reuse the Nemotron-H `nemh_*` kernels, the delta-rule recurrence and the loop
//! elementwise ops are the `dory_*` kernels (`tllm-kernels/src/kernels/dory_k.rs`).
//!
//! Self-speculative decoding (`loop_draft`): the same weights run at `draft_loops` (1) loops on their own
//! recurrent states / KV (a second state slab and KV pool) to draft; the engine verifies at the request's K
//! in one pass. The verify pass snapshots every GDP state after each token it computes, so a rejection
//! restores the exact accepted prefix state without replaying (see [`Dory2Backend::truncate_seq`]).
//!
//! Recurrent state cannot be rebuilt from a prefix-cache hit, so prefix caching is off for this model.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_core::safetensors::SafeTensorsBundle;
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::nemotron_h::{upload_weight, Raw2D, Src};
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::QuantWeight;

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D2Kind {
    Gdp,
    Attn,
    Mlp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    In,
    Rec,
    Out,
}

#[derive(Debug, Clone)]
pub struct Dory2Config {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub max_context: usize,
    pub kinds: Vec<D2Kind>,
    pub n_in: usize,
    pub n_rec: usize,
    pub n_out: usize,
    /// Loops of the checkpoint (`n_recurrent_loops`, also the largest a request may select).
    pub num_loops: usize,
    pub cond: usize,
    pub cond_max_loops: usize,
    pub rank: usize,
    pub input_mix: bool,
    pub v_heads: usize,
    pub v_dim: usize,
    pub k_heads: usize,
    pub k_dim: usize,
    pub hh: usize,
    pub conv_k: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub ff: usize,
    /// `recurrent_kv_cache_mode == last_loop`: every recurrent attention layer keeps ONE KV cache that each loop
    /// overwrites, so KV memory is the 1-loop size at any K. `per_loop` (default) keeps one cache per loop.
    pub last_loop_kv: bool,
}

impl Dory2Config {
    pub fn n_layers(&self) -> usize {
        self.kinds.len()
    }
    fn block(&self, i: usize) -> Block {
        if i < self.n_in {
            Block::In
        } else if i < self.n_in + self.n_rec {
            Block::Rec
        } else {
            Block::Out
        }
    }
    pub fn v_total(&self) -> usize {
        self.v_heads * self.v_dim
    }
    pub fn k_total(&self) -> usize {
        self.k_heads * self.k_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.hh * self.v_total() + (self.hh + 1) * self.k_total()
    }
    /// Columns of the GDP input projection `[z | v.. | k.. | q | b.. | a]`.
    pub fn proj_dim(&self) -> usize {
        self.v_total() + self.conv_dim() + self.hh * self.v_heads + self.v_heads
    }
    pub fn conv_floats(&self) -> usize {
        self.conv_dim() * (self.conv_k - 1)
    }
    pub fn ssm_floats(&self) -> usize {
        self.v_heads * self.v_dim * self.k_dim
    }
    /// f32 recurrent-state floats of one GDP layer-loop slot (`[conv | ssm]`).
    pub fn blk_floats(&self) -> usize {
        self.conv_floats() + self.ssm_floats()
    }
    fn count(&self, kind: D2Kind, blk: Block) -> usize {
        (0..self.n_layers()).filter(|&i| self.kinds[i] == kind && self.block(i) == blk).count()
    }
    /// Ordinal of layer `i` among the layers of its kind within its block.
    fn ord_in_block(&self, i: usize) -> usize {
        (0..i).filter(|&j| self.kinds[j] == self.kinds[i] && self.block(j) == self.block(i)).count()
    }
    /// Slot / cache index of layer `i` at loop `lp` for a state set of `cap` loops.
    fn slot(&self, kind: D2Kind, cap: usize, i: usize, lp: usize) -> usize {
        let (cap, lp) = if kind == D2Kind::Attn && self.last_loop_kv { (1, 0) } else { (cap, lp) };
        let o = self.ord_in_block(i);
        let (n_in, n_rec) = (self.count(kind, Block::In), self.count(kind, Block::Rec));
        match self.block(i) {
            Block::In => o,
            Block::Rec => n_in + lp.min(cap - 1) * n_rec + o,
            Block::Out => n_in + cap * n_rec + o,
        }
    }
    fn n_slots(&self, kind: D2Kind, cap: usize) -> usize {
        let cap = if kind == D2Kind::Attn && self.last_loop_kv { 1 } else { cap };
        self.count(kind, Block::In) + cap * self.count(kind, Block::Rec) + self.count(kind, Block::Out)
    }

    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(arch == "dory2", "not a Dory2 GGUF (architecture {arch:?})");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let pat = match g.arch_key("layer_pattern") {
            Some(Value::String(s)) => s.clone(),
            _ => bail!("missing layer_pattern"),
        };
        let kinds = pat
            .chars()
            .map(|c| match c {
                'M' => Ok(D2Kind::Gdp),
                '*' => Ok(D2Kind::Attn),
                '-' => Ok(D2Kind::Mlp),
                o => bail!("bad layer_pattern char {o:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        let vocab = g.tensor("token_embd.weight").map(|t| t.dims[1] as usize).context("no token_embd")?;
        let nh = u("attention.head_count").context("head_count")? as usize;
        let cfg = Self {
            hidden,
            vocab,
            eps: g.arch_key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            max_context: u("context_length").unwrap_or(262144) as usize,
            kinds,
            n_in: u("input_layer_count").context("input_layer_count")? as usize,
            n_rec: u("recurrent_layer_count").context("recurrent_layer_count")? as usize,
            n_out: u("output_layer_count").context("output_layer_count")? as usize,
            num_loops: u("num_loops").unwrap_or(4) as usize,
            cond: u("loop_conditioning.hidden_size").context("loop_conditioning.hidden_size")? as usize,
            cond_max_loops: u("loop_conditioning.max_loops").unwrap_or(4) as usize,
            rank: u("loop_adapter_rank").unwrap_or(0) as usize,
            input_mix: g.arch_key("loop_input_mixing").and_then(Value::as_bool).unwrap_or(true),
            v_heads: u("ssm.time_step_rank").context("ssm.time_step_rank")? as usize,
            v_dim: (u("ssm.inner_size").context("ssm.inner_size")? / u("ssm.time_step_rank").unwrap_or(1)) as usize,
            k_heads: u("ssm.group_count").context("ssm.group_count")? as usize,
            k_dim: u("ssm.state_size").context("ssm.state_size")? as usize,
            hh: u("ssm.householder_count").unwrap_or(3) as usize,
            conv_k: u("ssm.conv_kernel").unwrap_or(4) as usize,
            n_q: nh,
            n_kv: u("attention.head_count_kv").unwrap_or(nh as u64) as usize,
            hd: u("attention.key_length").unwrap_or((hidden / nh.max(1)) as u64) as usize,
            ff: u("feed_forward_length").context("feed_forward_length")? as usize,
            last_loop_kv: tllm_core::arch::dory2_last_loop_kv(
                g.arch_key("recurrent_kv_cache_mode").and_then(Value::as_str),
            ),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_hf_json(c: &serde_json::Value) -> Result<Self> {
        let u = |k: &str| c.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let req = |k: &str| u(k).with_context(|| format!("config.json: missing {k}"));
        let kinds = c
            .get("layer_types")
            .and_then(|v| v.as_array())
            .context("config.json: missing layer_types")?
            .iter()
            .map(|t| match t.as_str() {
                Some("linear_attention") => Ok(D2Kind::Gdp),
                Some("full_attention") => Ok(D2Kind::Attn),
                Some("mlp") => Ok(D2Kind::Mlp),
                o => bail!("bad layer type {o:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        let nh = req("num_attention_heads")?;
        let cfg = Self {
            hidden: req("hidden_size")?,
            vocab: req("vocab_size")?,
            eps: c.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32,
            max_context: u("max_position_embeddings").unwrap_or(262144),
            kinds,
            n_in: req("n_input_layers")?,
            n_rec: req("n_recurrent_layers")?,
            n_out: req("n_output_layers")?,
            num_loops: u("n_recurrent_loops").unwrap_or(4),
            cond: req("loop_conditioning_hidden_size")?,
            cond_max_loops: u("loop_conditioning_max_loops").unwrap_or(4),
            rank: u("loop_adapter_rank").unwrap_or(0),
            input_mix: c.get("loop_input_mixing").and_then(|v| v.as_bool()).unwrap_or(true),
            v_heads: req("linear_num_value_heads")?,
            v_dim: req("linear_value_head_dim")?,
            k_heads: req("linear_num_key_heads")?,
            k_dim: req("linear_key_head_dim")?,
            hh: u("linear_num_householder").unwrap_or(3),
            conv_k: u("linear_conv_kernel_dim").unwrap_or(4),
            n_q: nh,
            n_kv: u("num_key_value_heads").unwrap_or(nh),
            hd: u("head_dim").unwrap_or(req("hidden_size")? / nh.max(1)),
            ff: req("intermediate_size")?,
            last_loop_kv: tllm_core::arch::dory2_last_loop_kv(
                c.get("recurrent_kv_cache_mode").and_then(|v| v.as_str()),
            ),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.n_in + self.n_rec + self.n_out == self.kinds.len(), "layer counts do not add up");
        ensure!((1..=4).contains(&self.num_loops), "num_loops {} outside 1..=4", self.num_loops);
        ensure!((1..=3).contains(&self.hh), "householder count {} unsupported", self.hh);
        ensure!(self.v_dim <= 32, "GDP value head dim {} > 32 unsupported", self.v_dim);
        ensure!(matches!(self.k_dim, 16 | 32 | 64), "GDP key head dim {} unsupported", self.k_dim);
        ensure!(self.v_heads.is_multiple_of(self.k_heads), "value heads not a multiple of key groups");
        ensure!(
            self.conv_dim().is_multiple_of(4) && self.k_total().is_multiple_of(4),
            "GDP widths must be multiples of 4"
        );
        ensure!(self.conv_k >= 2, "conv kernel {} too small", self.conv_k);
        Ok(())
    }
}

/// Rows of the loop-conditioning tables for loop counts `1..=max`: `K + 1` rows per count.
fn table_row(k: usize, t: usize) -> usize {
    (k - 1) * (k + 2) / 2 + t
}
fn table_rows(max: usize) -> usize {
    max * (max + 3) / 2
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct DoryKernels {
    conv: CudaFunction,
    conv_state: CudaFunction,
    gate_norm: CudaFunction,
    scan: CudaFunction,
    prep: CudaFunction,
    conv_snap: CudaFunction,
    norm_film: CudaFunction,
    entry: CudaFunction,
    scale_add: CudaFunction,
    state_update: CudaFunction,
    mul_rows: CudaFunction,
    /// int8 activation quantization (per 16, shared with the Inkling NVFP4 kernels) and the dense NVFP4 dp4a GEMV
    /// variants for up to 1 / 2 / 4 / 8 activation rows.
    quant16: CudaFunction,
    nv_gemv: [CudaFunction; 4],
    /// Scalar `scale_f32` kernel from the same module so `m == 1` multi-part slices can be scaled in place.
    scale: CudaFunction,
    /// Direct `m == 1` NVFP4 `TLLM-INT8` kernels (`tllm_i8_m1x2_nvfp4`, `tllm_i8_m1_nvfp4`) so multi-part
    /// projections (`in_proj`/`qkv`) write directly into `out.slice_mut(col..col + n_out)` with zero copy.
    nv_i8_m1: Option<(CudaFunction, CudaFunction)>,
}

impl DoryKernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        // `TLLM_D2_PTX=<file>` loads the Dory2 / conv kernels from a freshly built PTX (kernel development).
        let src = match std::env::var("TLLM_D2_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_D2_PTX {p}"))?,
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load common-ops PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with \
                     `crates/tllm-kernels/build-ptx.sh` (the Dory2 kernels live in tllm-kernels/src/kernels/dory_k.rs)"
                )
            })
        };
        let nv_i8_m1 = if crate::w4_marlin::W4MarlinKernels::enabled()
            && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
            && s.context().compute_capability().unwrap_or((0, 0)).0 >= 8
        {
            let m_i8 = s
                .context()
                .load_module(Ptx::from_src(crate::w4_marlin::I8TC_PTX))
                .context("JIT-load tllm_int8_marlin PTX for Dory2")?;
            Some((m_i8.load_function("tllm_i8_m1x2_nvfp4")?, m_i8.load_function("tllm_i8_m1_nvfp4")?))
        } else {
            None
        };
        Ok(Self {
            conv: f("nemh_conv_silu_f32")?,
            conv_state: f("nemh_conv_state_f32")?,
            gate_norm: f("nemh_gate_norm_f32")?,
            scan: f("dory_gdp_scan_f32")?,
            prep: f("dory_gdp_prep_f32")?,
            conv_snap: f("dory_conv_snap_f32")?,
            norm_film: f("dory_norm_film_f32")?,
            entry: f("dory_entry_f32")?,
            scale_add: f("dory_scale_add_f32")?,
            state_update: f("dory_state_update_f32")?,
            mul_rows: f("dory_mul_rows_f32")?,
            quant16: f("ink_quant16_f32")?,
            nv_gemv: [f("d2_nvfp4_gemv_m1")?, f("d2_nvfp4_gemv_m2")?, f("d2_nvfp4_gemv_m4")?, f("d2_nvfp4_gemv_m8")?],
            scale: f("scale_f32")?,
            nv_i8_m1,
        })
    }
}

fn nh_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TLLM_NH_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(64).max(8))
}

/// Verify rows snapshotted per sequence (`TLLM_DORY_SNAP_ROWS`, default 4 = 3 draft tokens + 1).
fn snap_rows() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TLLM_DORY_SNAP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(2, 16))
}

/// Rows at or below which a pass runs its attention as row-expanded paged decode (graph capturable).
const SMALL_ITEM: usize = 8;

/// NVFP4 matrices stay in their 4.5-bit storage (exact; generic GEMV, ~2.5x slower decode than Q8_0).
/// `TLLM_D2_NVFP4_Q8=1` expands them to Q8_0 on load instead (fast int8 kernels, but one Q8 scale per 32
/// elements loses precision where the two 16-element NVFP4 scales differ a lot).
fn nvfp4_native() -> bool {
    !std::env::var("TLLM_D2_NVFP4_Q8").is_ok_and(|v| v != "0")
}

/// `TLLM_D2_NVFP4_DP4A=1` opts into the legacy dp4a decode GEMV for native NVFP4 matrices (default off: TLLM-INT8 TC wins cleanly at B=1/5/32).
fn nvfp4_dp4a() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TLLM_D2_NVFP4_DP4A").is_ok_and(|v| v != "0"))
}

fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_D2_PROF").is_ok_and(|v| v != "0"))
}

type ProfState = (Option<std::time::Instant>, std::collections::BTreeMap<&'static str, (f64, u32)>, u32, bool);
thread_local! {
    static PROF: RefCell<ProfState> = const { RefCell::new((None, std::collections::BTreeMap::new(), 0, false)) };
}

fn dory_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_DORY_GRAPH").map_or(true, |v| v != "0"))
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

/// A dense projection: one or more fused `QuantWeight`s (parts differing in type / tensor scale stay
/// separate and are gathered into one `[m, n_out]` buffer after their own GEMMs).
struct Proj {
    parts: Vec<(QuantWeight, f32)>,
    n_out: usize,
}

fn d2_names(i: usize, hf: bool, what: &str) -> String {
    if hf {
        let m = |s: &str| format!("model.layers.{i}.mixer.{s}");
        match what {
            "norm" => format!("model.layers.{i}.norm.weight"),
            "z" => m("z_proj.weight"),
            "v" => m("v_proj.weight"),
            "k" => m("k_proj.weight"),
            "q" => m("q_proj.weight"),
            "b" => m("b_proj.weight"),
            "a" => m("a_proj.weight"),
            "conv" => m("conv1d.weight"),
            "dt" => m("dt_bias"),
            "A" => m("A_log"),
            "gnorm" => m("norm.weight"),
            "out" => m("out_proj.weight"),
            "o" => m("o_proj.weight"),
            "up" => m("up_proj.weight"),
            "down" => m("down_proj.weight"),
            "gamma" => format!("model.layers.{i}.loop_conditioning.gamma_head.weight"),
            "beta" => format!("model.layers.{i}.loop_conditioning.beta_head.weight"),
            "gate" => format!("model.layers.{i}.loop_conditioning.gate_head.weight"),
            "agate" => format!("model.layers.{i}.loop_conditioning.adapter_gate.weight"),
            "aup" => format!("model.layers.{i}.loop_conditioning.up_proj.weight"),
            "adown" => format!("model.layers.{i}.loop_conditioning.down_proj.weight"),
            o => unreachable!("{o}"),
        }
    } else {
        let b = |s: &str| format!("blk.{i}.{s}");
        match what {
            "norm" => b("attn_norm.weight"),
            "z" => b("attn_gate.weight"),
            "v" => b("attn_v.weight"),
            "k" => b("attn_k.weight"),
            "q" => b("attn_q.weight"),
            "b" => b("ssm_beta.weight"),
            "a" => b("ssm_alpha.weight"),
            "conv" => b("ssm_conv1d.weight"),
            "dt" => b("ssm_dt.bias"),
            "A" => b("ssm_a"),
            "gnorm" => b("ssm_norm.weight"),
            "out" => b("ssm_out.weight"),
            "o" => b("attn_output.weight"),
            "up" => b("ffn_up.weight"),
            "down" => b("ffn_down.weight"),
            "gamma" => b("loop_gamma.weight"),
            "beta" => b("loop_beta.weight"),
            "gate" => b("loop_gate.weight"),
            "agate" => b("loop_adapter_gate.weight"),
            "aup" => b("loop_adapter_up.weight"),
            "adown" => b("loop_adapter_down.weight"),
            o => unreachable!("{o}"),
        }
    }
}

/// Global tensor names: `(gguf, hf)`.
fn g_name(src: &Src, what: &str) -> String {
    let hf = src.is_hf();
    match (what, hf) {
        ("embd", true) => "model.embed_tokens.weight",
        ("embd", false) => "token_embd.weight",
        ("norm", true) => "model.norm_f.weight",
        ("norm", false) => "output_norm.weight",
        ("out", true) => "lm_head.weight",
        ("out", false) => "output.weight",
        ("cond_up", true) => "model.loop_conditioner.mlp.0.weight",
        ("cond_up", false) => "loop_cond_up.weight",
        ("cond_down", true) => "model.loop_conditioner.mlp.2.weight",
        ("cond_down", false) => "loop_cond_down.weight",
        ("entry_norm", true) => "model.loop_seam.entry_norm.weight",
        ("entry_norm", false) => "loop_entry_norm.weight",
        ("entry_gamma", true) => "model.loop_seam.entry_gamma.weight",
        ("entry_gamma", false) => "loop_entry_gamma.weight",
        ("entry_beta", true) => "model.loop_seam.entry_beta.weight",
        ("entry_beta", false) => "loop_entry_beta.weight",
        ("exit_gate", true) => "model.loop_seam.exit_gate.weight",
        ("exit_gate", false) => "loop_exit_gate.weight",
        ("input_mix", true) => "model.loop_seam.input_mix.weight",
        ("input_mix", false) => "loop_input_mix.weight",
        ("su", true) => "model.state_update.proj.weight",
        ("su", false) => "state_update.weight",
        ("alpha", true) => "model.state_update.base_alpha_raw",
        ("alpha", false) => "state_alpha.weight",
        _ => unreachable!("{what}"),
    }
    .to_string()
}

/// `foo.weight` -> `foo.bias`.
fn bias_name(w: &str) -> String {
    w.strip_suffix(".weight").map(|b| format!("{b}.bias")).unwrap_or_else(|| format!("{w}.bias"))
}

/// Host f32 matrix `[n_out][n_in]` of a (possibly quantized) tensor, with its NVFP4 `.scale` applied.
fn mat_f32(src: &Src, name: &str) -> Result<(Vec<f32>, usize, usize)> {
    let raw = src.raw2d(name)?;
    let row_b = raw.ty.bytes_for(raw.n_in as u64);
    let mut out = vec![0.0f32; raw.n_in * raw.n_out];
    for r in 0..raw.n_out {
        ops::dequant_gguf_row(
            raw.ty,
            &raw.bytes[r * row_b..(r + 1) * row_b],
            &mut out[r * raw.n_in..(r + 1) * raw.n_in],
        )
        .with_context(|| format!("{name}: dequantizing {:?}", raw.ty))?;
    }
    let sc = tensor_scale(src, name)?;
    if sc != 1.0 {
        out.iter_mut().for_each(|v| *v *= sc);
    }
    Ok((out, raw.n_in, raw.n_out))
}

/// NVFP4 per-tensor scale (`foo.scale` next to `foo.weight` in llama.cpp GGUFs), 1.0 when absent.
fn tensor_scale(src: &Src, name: &str) -> Result<f32> {
    if src.is_hf() {
        return Ok(1.0);
    }
    let sn = name.strip_suffix(".weight").map(|b| format!("{b}.scale"));
    match sn {
        Some(sn) if src.has(&sn) => Ok(src.vec_f32(&sn)?.first().copied().unwrap_or(1.0)),
        _ => Ok(1.0),
    }
}

/// Concatenate row-major 2-D tensors of the same type and width into one.
fn concat_raw(parts: Vec<Raw2D<'_>>) -> Raw2D<'static> {
    let (ty, n_in) = (parts[0].ty, parts[0].n_in);
    let n_out = parts.iter().map(|p| p.n_out).sum();
    let mut bytes = Vec::with_capacity(parts.iter().map(|p| p.bytes.len()).sum());
    for p in &parts {
        bytes.extend_from_slice(&p.bytes);
    }
    Raw2D { ty, bytes: std::borrow::Cow::Owned(bytes), n_in, n_out }
}

/// Quantized GGUF types that stay in their file format on the GPU (native `mmvq` / tuned kernels) instead of
/// being re-quantized to `Q8_0` (which would grow a 4-bit file to 8.5 bits per weight). Opt-in with `TLLM_D2_NATIVE=1`
/// (default off: greedy output on a Q4_0 file differed from the Q8_0 path in 1 of 4 prompts at token 111). `NVFP4` has its own switch (`nvfp4_native`); float types (BF16/F16/F32) still become `Q8_0`.
fn keeps_native_quant(ty: GgmlType) -> bool {
    use GgmlType::*;
    std::env::var("TLLM_D2_NATIVE").is_ok_and(|v| v == "1")
        && !std::env::var("TLLM_D2_Q8").is_ok_and(|v| v == "1")
        && matches!(
            ty,
            Q4_0 | Q4_1
                | Q5_0
                | Q5_1
                | Q2K
                | Q3K
                | Q4K
                | Q5K
                | Q6K
                | IQ4NL
                | IQ4XS
                | IQ3S
                | IQ3XXS
                | IQ2S
                | IQ2XS
                | IQ2XXS
                | IQ1S
                | IQ1M
                | MXFP4
                | TQ1_0
                | TQ2_0
                | Q1_0
                | Q2_0
        )
}

fn load_proj(s: &Arc<CudaStream>, src: &Src, names: &[String]) -> Result<Proj> {
    // Group consecutive tensors of equal storage type and tensor scale (BF16 / F16 / F32 all become Q8_0).
    let mut groups: Vec<(Vec<Raw2D<'_>>, f32, bool)> = Vec::new();
    for n in names {
        let raw = src.raw2d(n).with_context(|| format!("tensor {n}"))?;
        let sc = tensor_scale(src, n)?;
        let native = (matches!(raw.ty, GgmlType::NVFP4) && nvfp4_native())
            || !raw.n_in.is_multiple_of(32)
            || keeps_native_quant(raw.ty);
        let same = groups.last().is_some_and(|(g, gs, gn)| {
            *gs == sc && *gn == native && g[0].n_in == raw.n_in && (!native || g[0].ty == raw.ty)
        });
        if same {
            groups.last_mut().unwrap().0.push(raw);
        } else {
            groups.push((vec![raw], sc, native));
        }
    }
    let mut parts = Vec::new();
    let mut n_out = 0;
    for (g, sc, native) in groups {
        let merged = if g.len() == 1 {
            g.into_iter().next().unwrap()
        } else if g.iter().all(|r| r.ty == g[0].ty) {
            concat_raw(g)
        } else {
            // Mixed storage types that all re-quantize to Q8_0: convert each, then stack the Q8_0 rows.
            let q: Vec<Raw2D<'static>> = g
                .iter()
                .map(|r| {
                    let b = crate::nemotron_h::to_q8_0(r, false)?.into_owned();
                    Ok(Raw2D { ty: GgmlType::Q8_0, bytes: std::borrow::Cow::Owned(b), n_in: r.n_in, n_out: r.n_out })
                })
                .collect::<Result<_>>()?;
            concat_raw(q)
        };
        n_out += merged.n_out;
        parts.push((upload_weight(s, &merged, native, false)?, sc));
    }
    Ok(Proj { parts, n_out })
}

struct GdpW {
    norm: CudaSlice<f32>,
    in_proj: Proj,
    conv_w: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    a_neg: CudaSlice<f32>,
    gnorm: CudaSlice<f32>,
    out_proj: Proj,
}
struct AttnW {
    norm: CudaSlice<f32>,
    qkv: Proj,
    o: Proj,
}
struct MlpW {
    norm: CudaSlice<f32>,
    up: Proj,
    down: Proj,
}
type GraphKey = (usize, usize, usize, usize, u8);

#[allow(clippy::large_enum_variant)]
enum Mixer {
    Gdp(GdpW),
    Attn(AttnW),
    Mlp(MlpW),
}
/// Per-layer loop conditioning: low-rank adapter weights and the `[rows][3 * hidden + rank]` table
/// (`scale | shift | gate | adapter_gate`).
struct CondW {
    down: Option<Proj>,
    up: Option<Proj>,
    tab: CudaSlice<f32>,
    stride: usize,
}
struct Layer {
    mixer: Mixer,
    cond: Option<CondW>,
}
struct SeamW {
    entry_norm: CudaSlice<f32>,
    /// `[rows][4 * hidden]`: `entry_scale | entry_shift | exit_gate | input_mix`.
    tab: CudaSlice<f32>,
    has_mix: bool,
}
struct SuW {
    w: Proj,
    bias: CudaSlice<f32>,
    alpha: CudaSlice<f32>,
}

// ---------------------------------------------------------------------------------------------
// Loop-conditioning tables (host)
// ---------------------------------------------------------------------------------------------

fn sinusoid(v: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; 2 * half];
    for i in 0..half {
        let freq = (-(100.0f32).ln() * i as f32 / half as f32).exp();
        let a = v * freq * 100.0;
        out[i] = a.cos();
        out[half + i] = a.sin();
    }
    out
}

struct Lin {
    w: Vec<f32>,
    n_in: usize,
    n_out: usize,
    b: Vec<f32>,
}

impl Lin {
    fn load(src: &Src, name: &str, bias: bool) -> Result<Self> {
        let (w, n_in, n_out) = mat_f32(src, name)?;
        let b = if bias { src.vec_f32(&bias_name(name))? } else { vec![0.0; n_out] };
        ensure!(b.len() == n_out, "{name}: bias length {} != {n_out}", b.len());
        Ok(Self { w, n_in, n_out, b })
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.n_in);
        (0..self.n_out)
            .map(|o| {
                self.b[o] + self.w[o * self.n_in..(o + 1) * self.n_in].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
            })
            .collect()
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------------------------
// Per-pass batch + sequence state
// ---------------------------------------------------------------------------------------------

/// Which recurrent-state set / KV cache set a pass runs on.
#[derive(Clone, Copy)]
struct Var {
    /// Loops of the state set (slab / KV capacity): the checkpoint loop count for the target, `draft_loops`
    /// for the drafter.
    cap: usize,
    /// Loops this pass executes.
    k: usize,
    draft: bool,
}

struct SeqState {
    /// Positions whose recurrent state is folded in.
    len: usize,
    slab: CudaSlice<f32>,
}

struct DraftSeq {
    slab: CudaSlice<f32>,
    /// Committed-prefix snapshot of the slab (state after `committed` tokens).
    snap: CudaSlice<f32>,
    /// Positions folded into `slab` / into `snap` (`len >= committed`).
    len: usize,
    committed: usize,
    /// First draft token produced when `committed` positions were folded in (valid while `len == committed`).
    first: Option<u32>,
    blocks: Vec<u32>,
}

/// A verify pass awaiting accept/reject: per-token state snapshots taken during the pass.
struct Pending {
    snap: CudaSlice<f32>,
    start_pos: usize,
    n_rows: usize,
    k: usize,
}

struct HostTables {
    ids: Vec<u32>,
    slots: Vec<u32>,
    item_start: Vec<u32>,
    item_len: Vec<u32>,
    row_seq_lens: Vec<u32>,
    row_tables: Vec<u32>,
    conv_ptrs: Vec<u64>,
    ssm_ptrs: Vec<u64>,
    snap_ptrs: Vec<u64>,
    ch_item: Vec<u32>,
    ch_t0: Vec<u32>,
    ch_len: Vec<u32>,
}

struct Batch {
    m: usize,
    n_items: usize,
    small: bool,
    snap: bool,
    item_start: CudaSlice<u32>,
    item_len: CudaSlice<u32>,
    n_chunks: usize,
    chunk_item: CudaSlice<u32>,
    chunk_t0: CudaSlice<u32>,
    chunk_len: CudaSlice<u32>,
    conv_ptrs: CudaSlice<u64>,
    ssm_ptrs: CudaSlice<u64>,
    snap_ptrs: CudaSlice<u64>,
    slots: CudaSlice<u32>,
    /// Small mode: one block table + sequence length per ROW (rows of an item share its table).
    row_tables: CudaSlice<u32>,
    row_seq_lens: CudaSlice<u32>,
    max_blocks: usize,
    ids: CudaSlice<u32>,
    start_pos: Vec<usize>,
    lens: Vec<usize>,
    tables: Vec<Vec<u32>>,
}

struct DecGraph {
    batch: Batch,
    x: CudaSlice<f32>,
    graph: SendGraph,
}
struct SendGraph(CudaGraph);
// SAFETY: a graph exec is launched only from the thread that owns the backend after binding the stream's
// context to it.
unsafe impl Send for SendGraph {}
enum GraphSlot {
    Warmed,
    Captured(Box<DecGraph>),
    Disabled,
}

#[derive(Clone)]
pub struct Dory2LoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    pub max_rows: usize,
    pub max_seqs: usize,
    /// Loops of the self-speculative drafter (`0` = no `loop_draft`); must be below `num_loops`.
    pub draft_loops: usize,
}

/// Drafter loop count for a speculative mode string: `loop_draft` (and `auto`/`on`) enable the
/// self-speculative drafter with `TLLM_DORY_DRAFT_LOOPS` (default 1) loops; `off`/`none`/`false` disable it.
pub fn draft_loops_for(mode: &str) -> usize {
    match mode.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "false" | "ngram" | "0" => 0,
        _ => std::env::var("TLLM_DORY_DRAFT_LOOPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
    }
}

pub fn default_max_seqs() -> usize {
    std::env::var("TLLM_DORY_MAX_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(64)
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

struct LmScratch {
    cap: usize,
    sel: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    ids_dev: CudaSlice<u32>,
}

impl LmScratch {
    fn alloc(s: &Arc<CudaStream>, cap: usize, hidden: usize, vocab: usize) -> Result<Self> {
        let cap = cap.max(1);
        Ok(Self {
            cap,
            sel: s.alloc_zeros::<f32>(cap * hidden)?,
            normed: s.alloc_zeros::<f32>(cap * hidden)?,
            logits: s.alloc_zeros::<f32>(cap * vocab)?,
            ids_dev: s.alloc_zeros::<u32>(cap)?,
        })
    }
}

pub struct Dory2Backend {
    cfg: Dory2Config,
    s: Arc<CudaStream>,
    k: Kernels,
    dk: DoryKernels,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    embd: QuantWeight,
    out_norm: CudaSlice<f32>,
    lm_head: Option<QuantWeight>,
    layers: Vec<Layer>,
    seam: SeamW,
    su: SuW,
    kv_pool: RefCell<PagedKvPool>,
    /// Drafter KV (own block allocator): layers of a `draft_loops` cache set.
    dkv_pool: Option<RefCell<PagedKvPool>>,
    dkv_free: Vec<u32>,
    draft_loops: usize,
    states: HashMap<SeqId, SeqState>,
    drafts: HashMap<SeqId, DraftSeq>,
    seq_loops: HashMap<SeqId, usize>,
    free_slabs: Vec<CudaSlice<f32>>,
    free_snaps: Vec<CudaSlice<f32>>,
    pending: HashMap<SeqId, Pending>,
    pool: RefCell<HashMap<usize, Vec<CudaSlice<f32>>>>,
    act_q8: RefCell<CudaSlice<u8>>,
    lm_scratch: RefCell<LmScratch>,
    rows_cap: Cell<usize>,
    dec_graphs: RefCell<HashMap<GraphKey, GraphSlot>>,
    max_rows: usize,
}

impl Dory2Backend {
    pub fn load_gguf(path: impl AsRef<Path>, cfg: Dory2Config, opts: Dory2LoadOpts) -> Result<Self> {
        Self::load_src(Src::Gguf(Gguf::open(&path)?), cfg, opts)
    }

    pub fn load_hf(dir: impl AsRef<Path>, cfg: Dory2Config, opts: Dory2LoadOpts) -> Result<Self> {
        Self::load_src(Src::Hf(SafeTensorsBundle::open(dir.as_ref())?), cfg, opts)
    }

    fn load_src(src: Src, cfg: Dory2Config, opts: Dory2LoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        // SAFETY: everything runs on the single stream below.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
        unsafe { ctx.disable_event_tracking() };
        let mut k = Kernels::load(&ctx)?;
        let s = ctx.new_stream()?;
        k.set_stream(s.clone());
        let dk = DoryKernels::load(&s)?;
        let canon = crate::w4_marlin::CanonicalLinear::load(&ctx).unwrap_or_else(|e| {
            tracing::warn!("Dory2: CanonicalLinear PTX failed to load ({e}); using legacy kernels");
            None
        });
        let hf = src.is_hf();
        let h = cfg.hidden;
        let fvec = |name: &str| -> Result<CudaSlice<f32>> { Ok(s.clone_htod(&src.vec_f32(name)?)?) };
        ensure!(
            opts.draft_loops < cfg.num_loops,
            "draft_loops {} must be below num_loops {}",
            opts.draft_loops,
            cfg.num_loops
        );

        let embd = upload_weight(&s, &src.raw2d(&g_name(&src, "embd"))?, false, false)?;
        ensure!(embd.n_in == h, "embedding width {} != hidden {h}", embd.n_in);
        let out_norm = fvec(&g_name(&src, "norm"))?;
        let mut lm_head = {
            let n = g_name(&src, "out");
            src.has(&n).then(|| src.raw2d(&n).and_then(|r| upload_weight(&s, &r, false, false))).transpose()?
        };

        // ---- loop conditioning tables ----
        let cond = cfg.cond;
        let max_k = cfg.num_loops;
        let cond_up = Lin::load(&src, &g_name(&src, "cond_up"), true)?;
        let cond_down = Lin::load(&src, &g_name(&src, "cond_down"), true)?;
        let mut conds: Vec<(Vec<f32>, usize)> = Vec::new();
        for kk in 1..=max_k {
            let budget = kk.min(cfg.cond_max_loops) as f32 / cfg.cond_max_loops as f32;
            for t in 0..=kk {
                let progress = if t < kk { (t + 1) as f32 / kk as f32 } else { 1.0 };
                let mut inp = sinusoid(progress, cond);
                inp.extend(sinusoid(budget, cond));
                let hid: Vec<f32> = cond_up.apply(&inp).into_iter().map(silu).collect();
                conds.push((cond_down.apply(&hid), t));
            }
        }
        let rows = conds.len();
        debug_assert_eq!(rows, table_rows(max_k));
        let seam = {
            let mut tab = vec![0.0f32; rows * 4 * h];
            let eg = Lin::load(&src, &g_name(&src, "entry_gamma"), true)?;
            let eb = Lin::load(&src, &g_name(&src, "entry_beta"), true)?;
            let xg = Lin::load(&src, &g_name(&src, "exit_gate"), true)?;
            let mix_name = g_name(&src, "input_mix");
            let has_mix = cfg.input_mix && src.has(&mix_name);
            let im = if has_mix { Some(Lin::load(&src, &mix_name, true)?) } else { None };
            for (r, (c, t)) in conds.iter().enumerate() {
                let row = &mut tab[r * 4 * h..(r + 1) * 4 * h];
                for (i, v) in eg.apply(c).into_iter().enumerate() {
                    row[i] = 1.0 + v;
                }
                row[h..2 * h].copy_from_slice(&eb.apply(c));
                let prior = if *t == 0 { 1.0 } else { 0.0 };
                for (i, v) in xg.apply(c).into_iter().enumerate() {
                    row[2 * h + i] = prior + v;
                }
                if let Some(im) = &im {
                    row[3 * h..].copy_from_slice(&im.apply(c));
                }
            }
            SeamW { entry_norm: fvec(&g_name(&src, "entry_norm"))?, tab: s.clone_htod(&tab)?, has_mix }
        };
        let mut su = SuW {
            w: load_proj(&s, &src, &[g_name(&src, "su")])?,
            bias: fvec(&bias_name(&g_name(&src, "su")))?,
            alpha: fvec(&g_name(&src, "alpha"))?,
        };

        // ---- layers ----
        let n = cfg.n_layers();
        let mut layers = Vec::with_capacity(n);
        let stride = 3 * h + cfg.rank;
        for i in 0..n {
            let nm = |w: &str| d2_names(i, hf, w);
            let norm = fvec(&nm("norm"))?;
            let mixer = match cfg.kinds[i] {
                D2Kind::Gdp => {
                    let mut a = src.vec_f32(&nm("A"))?;
                    if hf {
                        a.iter_mut().for_each(|x| *x = -x.exp());
                    }
                    let conv_w = src.vec_f32(&nm("conv"))?;
                    ensure!(conv_w.len() == cfg.conv_dim() * cfg.conv_k, "layer {i}: conv weight size mismatch");
                    let in_proj = load_proj(&s, &src, &["z", "v", "k", "q", "b", "a"].map(&nm))?;
                    ensure!(
                        in_proj.n_out == cfg.proj_dim(),
                        "layer {i}: in_proj width {} != {}",
                        in_proj.n_out,
                        cfg.proj_dim()
                    );
                    Mixer::Gdp(GdpW {
                        norm,
                        in_proj,
                        conv_w: s.clone_htod(&conv_w)?,
                        dt_bias: fvec(&nm("dt"))?,
                        a_neg: s.clone_htod(&a)?,
                        gnorm: fvec(&nm("gnorm"))?,
                        out_proj: load_proj(&s, &src, &[nm("out")])?,
                    })
                }
                D2Kind::Attn => Mixer::Attn(AttnW {
                    norm,
                    qkv: load_proj(&s, &src, &["q", "k", "v"].map(&nm))?,
                    o: load_proj(&s, &src, &[nm("o")])?,
                }),
                D2Kind::Mlp => Mixer::Mlp(MlpW {
                    norm,
                    up: load_proj(&s, &src, &[nm("up")])?,
                    down: load_proj(&s, &src, &[nm("down")])?,
                }),
            };
            let cond_w = if i >= cfg.n_in {
                let gm = Lin::load(&src, &nm("gamma"), true)?;
                let bt = Lin::load(&src, &nm("beta"), true)?;
                let gt = Lin::load(&src, &nm("gate"), true)?;
                let ag = if cfg.rank > 0 { Some(Lin::load(&src, &nm("agate"), true)?) } else { None };
                let mut tab = vec![0.0f32; rows * stride];
                std::thread::scope(|sc| {
                    let chunks: Vec<&mut [f32]> = tab.chunks_mut(stride).collect();
                    let per = rows.div_ceil(8);
                    let mut it = chunks.into_iter().zip(conds.iter()).collect::<Vec<_>>().into_iter();
                    let mut hs = Vec::new();
                    loop {
                        let part: Vec<_> = it.by_ref().take(per).collect();
                        if part.is_empty() {
                            break;
                        }
                        let (gm, bt, gt, ag) = (&gm, &bt, &gt, &ag);
                        hs.push(sc.spawn(move || {
                            for (row, (c, _)) in part {
                                for (j, v) in gm.apply(c).into_iter().enumerate() {
                                    row[j] = 1.0 + v;
                                }
                                row[h..2 * h].copy_from_slice(&bt.apply(c));
                                for (j, v) in gt.apply(c).into_iter().enumerate() {
                                    row[2 * h + j] = 1.0 + v;
                                }
                                if let Some(ag) = ag {
                                    row[3 * h..].copy_from_slice(&ag.apply(c));
                                }
                            }
                        }));
                    }
                    for hd in hs {
                        hd.join().expect("table thread panicked");
                    }
                });
                let (down, up) = if cfg.rank > 0 {
                    (Some(load_proj(&s, &src, &[nm("adown")])?), Some(load_proj(&s, &src, &[nm("aup")])?))
                } else {
                    (None, None)
                };
                Some(CondW { down, up, tab: s.clone_htod(&tab)?, stride })
            } else {
                None
            };
            layers.push(Layer { mixer, cond: cond_w });
            if (i + 1) % 13 == 0 || i + 1 == n {
                tracing::info!("Dory2: loaded {}/{n} layers", i + 1);
            }
        }

        // ---- canonical W4/W8/INT8 Tensor-Core repack (skip embeddings) ----
        if let Some(c) = &canon {
            fn for_each_dense(
                lm_head: &mut Option<QuantWeight>,
                su: &mut SuW,
                layers: &mut [Layer],
                mut f: impl FnMut(&mut QuantWeight) -> Result<()>,
            ) -> Result<()> {
                if let Some(w) = lm_head.as_mut() {
                    f(w)?;
                }
                for (w, _) in &mut su.w.parts {
                    f(w)?;
                }
                for lw in layers.iter_mut() {
                    match &mut lw.mixer {
                        Mixer::Gdp(g) => {
                            for (w, _) in g.in_proj.parts.iter_mut().chain(&mut g.out_proj.parts) {
                                f(w)?;
                            }
                        }
                        Mixer::Attn(a) => {
                            for (w, _) in a.qkv.parts.iter_mut().chain(&mut a.o.parts) {
                                f(w)?;
                            }
                        }
                        Mixer::Mlp(m) => {
                            for (w, _) in m.up.parts.iter_mut().chain(&mut m.down.parts) {
                                f(w)?;
                            }
                        }
                    }
                    if let Some(cw) = &mut lw.cond {
                        for p in [&mut cw.down, &mut cw.up].into_iter().flatten() {
                            for (w, _) in &mut p.parts {
                                f(w)?;
                            }
                        }
                    }
                }
                Ok(())
            }
            let mut extra = 0u64;
            let mut nvfp4_total = 0u64;
            for_each_dense(&mut lm_head, &mut su, &mut layers, |w| {
                if w.ty == GgmlType::NVFP4 {
                    // Companion TLLM-INT8 repack keeps raw `w.bytes` only when `TLLM_D2_NVFP4_DP4A=1`.
                    if w.i8tc.is_none() && w.n_in.is_multiple_of(64) {
                        nvfp4_total = nvfp4_total.saturating_add(crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                            GgmlType::NVFP4,
                            w.n_in,
                            w.n_out,
                        ) as u64);
                    }
                } else {
                    extra = extra.saturating_add(w.w4_extra_bytes() as u64);
                }
                Ok(())
            })?;
            let free = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
            if free > extra.saturating_add(2u64 << 30) {
                let mut n_rep = 0usize;
                let t0 = std::time::Instant::now();
                for_each_dense(&mut lm_head, &mut su, &mut layers, |w| {
                    if w.ty != GgmlType::NVFP4 && c.repack(&s, w)? {
                        n_rep += 1;
                    }
                    Ok(())
                })?;
                s.synchronize()?;
                if n_rep > 0 {
                    tracing::info!(
                        repacked = n_rep,
                        extra_mib = format_args!("{:.1}", extra as f64 / (1u64 << 20) as f64),
                        ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                        "Dory2: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                    );
                }
            } else {
                tracing::info!(
                    free_mib = free >> 20,
                    need_mib = extra.saturating_add(2u64 << 30) >> 20,
                    "Dory2: skipping canonical repack (insufficient VRAM headroom)"
                );
            }
            // Companion TLLM-INT8 repack for NVFP4 (stubs raw `w.bytes` unless `TLLM_D2_NVFP4_DP4A=1` is set).
            let nvfp4_i8tc_on = std::env::var("TLLM_I8TC_NVFP4").map_or(true, |v| v != "0")
                && crate::w4_marlin::W4MarlinKernels::i8tc_enabled();
            if nvfp4_total > 0 && nvfp4_i8tc_on {
                if !crate::w4_marlin::W4MarlinKernels::supports_i8tc(GgmlType::NVFP4, 64) {
                    tracing::info!(
                        "Dory2: skipping companion NVFP4 i8tc repack (W4MarlinKernels::supports_i8tc(NVFP4) is false; gated by TLLM_I8TC_NVFP4 in w4_marlin.rs)"
                    );
                } else {
                    let free_nv = ctx.mem_get_info().ok().map(|(f, _)| f as u64).unwrap_or(0);
                    let need_nv = nvfp4_total.saturating_add(3u64 << 30);
                    if free_nv > need_nv {
                        let mut n_nv = 0usize;
                        let keep_raw = nvfp4_dp4a();
                        let t0 = std::time::Instant::now();
                        for_each_dense(&mut lm_head, &mut su, &mut layers, |w| {
                            if w.ty == GgmlType::NVFP4 && w.i8tc.is_none() && w.n_in.is_multiple_of(64) {
                                let rep = c.k.repack_i8tc(&s, &w.bytes, GgmlType::NVFP4, w.n_in, w.n_out)?;
                                if !keep_raw {
                                    w.bytes = s.alloc_zeros::<u8>(16)?;
                                }
                                w.i8tc = Some(Box::new(rep));
                                n_nv += 1;
                            }
                            Ok(())
                        })?;
                        s.synchronize()?;
                        if n_nv > 0 {
                            tracing::info!(
                                repacked = n_nv,
                                extra_mib = format_args!("{:.1}", nvfp4_total as f64 / (1u64 << 20) as f64),
                                raw_kept = keep_raw,
                                ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                                "Dory2: companion NVFP4 TLLM-INT8 repack complete"
                            );
                        }
                    } else {
                        tracing::info!(
                            free_mib = free_nv >> 20,
                            need_mib = need_nv >> 20,
                            "Dory2: skipping companion NVFP4 i8tc repack (insufficient VRAM headroom)"
                        );
                    }
                }
            }
        }

        // ---- KV pools ----
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(8);
        let n_main_kv = cfg.n_slots(D2Kind::Attn, cfg.num_loops);
        let n_draft_kv = if opts.draft_loops > 0 { cfg.n_slots(D2Kind::Attn, opts.draft_loops) } else { 0 };
        let kv_dim = cfg.n_kv * cfg.hd;
        let per_layer_block = 2 * block_size * kv_dim * kv_dtype.bytes_per_elem();
        let slab_bytes = cfg.n_slots(D2Kind::Gdp, cfg.num_loops) * cfg.blk_floats() * 4;
        let draft_slab_bytes = if opts.draft_loops > 0 {
            2 * cfg.n_slots(D2Kind::Gdp, opts.draft_loops) * cfg.blk_floats() * 4
        } else {
            0
        };
        let snap_bytes = if opts.draft_loops > 0 {
            snap_rows() * cfg.n_slots(D2Kind::Gdp, cfg.num_loops) * cfg.blk_floats() * 4
        } else {
            0
        };
        let max_seqs = opts.max_seqs.max(1) as u64;
        let reserve =
            (slab_bytes + draft_slab_bytes) as u64 * max_seqs + snap_bytes as u64 * max_seqs.min(8) + (2u64 << 30);
        let free_budget = ctx.mem_get_info().ok().map(|(f, _)| (f as f64 * 0.92) as u64);
        let budget = match (opts.kv_bytes_budget, free_budget) {
            (0, Some(f)) => f.saturating_sub(reserve),
            (b, Some(f)) => b.min(f.saturating_sub(reserve)),
            (b, None) => b,
        };
        // Drafter KV gets a share proportional to its layer count (sequences hold both).
        let all_layers = (n_main_kv + n_draft_kv).max(1);
        let main_budget = budget * n_main_kv as u64 / all_layers as u64;
        let bpb = (per_layer_block * n_main_kv).max(1);
        let num_blocks = if budget == 0 {
            ((opts.max_context / block_size + 1) * 16).clamp(64, 32768)
        } else {
            ((main_budget as usize) / bpb).clamp(64, 1 << 20)
        };
        let kv_pool = PagedKvPool::allocate(&s, num_blocks, block_size, vec![kv_dim; n_main_kv], kv_dtype)?;
        let (dkv_pool, dkv_free) = if opts.draft_loops > 0 {
            let dn = ((budget - main_budget) as usize / (per_layer_block * n_draft_kv).max(1))
                .clamp(64, 1 << 20)
                .min(num_blocks);
            let p = PagedKvPool::allocate(&s, dn, block_size, vec![kv_dim; n_draft_kv], kv_dtype)?;
            (Some(RefCell::new(p)), (0..dn as u32).rev().collect())
        } else {
            (None, Vec::new())
        };
        tracing::info!(
            "Dory2: {} GDP + {} attention + {} MLP layers, K<={} loops, {num_blocks} KV blocks x {block_size} tokens \
             ({:.1} GiB, {} mode, {} KV bytes/token), recurrent state {:.1} MiB/seq, drafter loops {}",
            cfg.kinds.iter().filter(|k| **k == D2Kind::Gdp).count(),
            cfg.kinds.iter().filter(|k| **k == D2Kind::Attn).count(),
            cfg.kinds.iter().filter(|k| **k == D2Kind::Mlp).count(),
            cfg.num_loops,
            (num_blocks * bpb) as f64 / (1u64 << 30) as f64,
            if cfg.last_loop_kv { "last_loop" } else { "per_loop" },
            bpb / block_size,
            slab_bytes as f64 / (1u64 << 20) as f64,
            opts.draft_loops
        );

        let max_rows = opts.max_rows.max(64);
        let mut cfg = cfg;
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }
        let act_q8 = s.alloc_zeros::<u8>(4 * 1024 * 1024)?;
        let lm_scratch = LmScratch::alloc(&s, SMALL_ITEM, cfg.hidden, cfg.vocab)?;
        Ok(Self {
            cfg,
            s,
            k,
            dk,
            canon,
            embd,
            out_norm,
            lm_head,
            layers,
            seam,
            su,
            kv_pool: RefCell::new(kv_pool),
            dkv_pool,
            dkv_free,
            draft_loops: opts.draft_loops,
            states: HashMap::new(),
            drafts: HashMap::new(),
            seq_loops: HashMap::new(),
            free_slabs: Vec::new(),
            free_snaps: Vec::new(),
            pending: HashMap::new(),
            pool: RefCell::new(HashMap::new()),
            act_q8: RefCell::new(act_q8),
            lm_scratch: RefCell::new(lm_scratch),
            rows_cap: Cell::new(0),
            dec_graphs: RefCell::new(HashMap::new()),
            max_rows,
        })
    }

    // ---- scratch buffers -------------------------------------------------------------------

    /// `TLLM_D2_PROF=1`: attribute the time since the previous tick (device-synchronized) to `label`.
    fn tick(&self, label: &'static str) {
        if !prof_on() || !PROF.with(|p| p.borrow().3) {
            return;
        }
        let _ = self.s.synchronize();
        let now = std::time::Instant::now();
        PROF.with(|p| {
            let mut p = p.borrow_mut();
            if let Some(t0) = p.0 {
                let e = p.1.entry(label).or_insert((0.0, 0));
                e.0 += now.duration_since(t0).as_secs_f64() * 1e3;
                e.1 += 1;
            }
            p.0 = Some(now);
        });
    }

    /// Profile only forwards of at least 256 rows (`TLLM_D2_PROF=1`) or every forward (`TLLM_D2_PROF=2`).
    fn prof_begin(&self, m: usize) {
        if prof_on() {
            let all = std::env::var("TLLM_D2_PROF").is_ok_and(|v| v == "2");
            PROF.with(|p| p.borrow_mut().3 = all || m >= 256);
        }
    }

    fn prof_report(&self, m: usize) {
        if !prof_on() || !PROF.with(|p| p.borrow().3) {
            return;
        }
        PROF.with(|p| {
            let mut p = p.borrow_mut();
            p.2 += 1;
            if m < 256 && p.2 % 40 != 0 {
                p.0 = None;
                return;
            }
            let total: f64 = p.1.values().map(|v| v.0).sum();
            let mut v: Vec<_> = p.1.iter().collect();
            v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            let mut line = format!("D2PROF m={m} calls={} total={total:.1}ms:", p.2);
            for (k, (t, n)) in v {
                line += &format!(" {k}={t:.1}({n})");
            }
            eprintln!("{line}");
            p.1.clear();
            p.2 = 0;
            p.0 = None;
        });
    }

    fn ensure_rows(&self, m: usize) {
        if m > self.rows_cap.get() {
            self.dec_graphs.borrow_mut().clear();
            self.pool.borrow_mut().clear();
            self.rows_cap.set(m.max(64).next_power_of_two());
        }
    }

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

    fn ensure_act_q8(&self, need_bytes: usize) -> Result<std::cell::RefMut<'_, CudaSlice<u8>>> {
        let mut buf = self.act_q8.borrow_mut();
        if buf.len() < need_bytes {
            *buf = self.s.alloc_zeros::<u8>(need_bytes.next_power_of_two().max(4 * 1024 * 1024))?;
        }
        Ok(buf)
    }

    fn try_nvfp4_i8_m1_into(
        &self,
        w: &QuantWeight,
        sc: f32,
        out: &mut CudaSlice<f32>,
        col: usize,
        act: &CudaSlice<u8>,
    ) -> Result<bool> {
        let (Some((ref m1x2, ref m1)), Some(ref i8)) = (&self.dk.nv_i8_m1, &w.i8tc) else {
            return Ok(false);
        };
        if i8.is_sb || i8.kind != crate::w4_marlin::I8tcKind::Nvfp4 {
            return Ok(false);
        }
        static M1X_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        static M1X_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static M1_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let env = *M1X_ENV.get_or_init(|| std::env::var("TLLM_I8TC_M1X").ok().map(|v| v != "0"));
        let gx_m1x2 = i8.n_pad / 32;
        let gx_m1 = i8.n_pad / 64;
        let (f, cfg) = if env.unwrap_or(true)
            && (gx_m1x2 >= 48 || *M1X_ALL.get_or_init(|| std::env::var("TLLM_I8TC_M1X_ALL").is_ok_and(|v| v != "0")))
        {
            (
                m1x2,
                LaunchConfig { grid_dim: (gx_m1x2 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 7 * 32 * 4 },
            )
        } else if gx_m1 >= 80 || *M1_ALL.get_or_init(|| std::env::var("TLLM_I8TC_M1_ALL").is_ok_and(|v| v != "0")) {
            (m1, LaunchConfig { grid_dim: (gx_m1 as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 3 * 64 * 4 })
        } else {
            return Ok(false);
        };
        let mut part_out = out.slice_mut(col..col + w.n_out);
        let (k_i, n_i) = (i8.n_in as i32, i8.n_out as i32);
        let mut lb = self.s.launch_builder(f);
        lb.arg(&mut part_out).arg(act).arg(&i8.p0).arg(&i8.p1).arg(&k_i).arg(&n_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
        unsafe { lb.launch(cfg) }?;
        let eff_sc = sc * w.out_scale;
        if eff_sc != 1.0 {
            let n = w.n_out as u32;
            let mut lb = self.s.launch_builder(&self.dk.scale);
            lb.arg(&mut part_out).arg(&eff_sc).arg(&n);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(LaunchConfig::for_num_elems(n)) }?;
        }
        Ok(true)
    }

    // ---- ops -------------------------------------------------------------------------------

    /// Decode-sized projection of NVFP4 weights through the dp4a GEMV (int8 activations, native 4.5-bit weights).
    fn proj_nvfp4(&self, p: &Proj, x: &CudaSlice<f32>, m: usize) -> Result<CudaSlice<f32>> {
        let n_in = p.parts[0].0.n_in;
        let mut out = self.buf(p.n_out)?;
        let (mut xq, mut xd) = (self.buf(n_in / 4)?, self.buf(n_in / 16)?);
        let nb = (m * n_in / 16) as u32;
        let mut lb = self.s.launch_builder(&self.dk.quant16);
        lb.arg(&mut xq).arg(&mut xd).arg(x).arg(&nb);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
        unsafe { lb.launch(LaunchConfig::for_num_elems(nb)) }?;
        let f = &self.dk.nv_gemv[match m {
            1 => 0,
            2 => 1,
            3..=4 => 2,
            _ => 3,
        }];
        let (mu, ldy, mut col) = (m as u32, p.n_out as u32, 0usize);
        for (w, sc) in &p.parts {
            let (ni, no) = (w.n_in as u32, w.n_out as u32);
            let mut y = out.slice_mut(col..);
            let mut lb = self.s.launch_builder(f);
            lb.arg(&mut y).arg(&w.bytes).arg(&xq).arg(&xd).arg(&mu).arg(&ni).arg(&no).arg(&ldy).arg(sc);
            let grid = no.div_ceil(8);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }?;
            col += w.n_out;
        }
        self.give(xq);
        self.give(xd);
        Ok(out)
    }

    fn nvfp4_gemv_part(
        &self,
        w: &QuantWeight,
        sc: f32,
        y: &mut CudaSlice<f32>,
        xq: &CudaSlice<f32>,
        xd: &CudaSlice<f32>,
        m: usize,
        ldy: u32,
    ) -> Result<()> {
        let f = &self.dk.nv_gemv[match m {
            1 => 0,
            2 => 1,
            3..=4 => 2,
            _ => 3,
        }];
        let (mu, ni, no) = (m as u32, w.n_in as u32, w.n_out as u32);
        let mut lb = self.s.launch_builder(f);
        lb.arg(y).arg(&w.bytes).arg(xq).arg(xd).arg(&mu).arg(&ni).arg(&no).arg(&ldy).arg(&sc);
        let grid = no.div_ceil(8);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
        unsafe { lb.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }

    fn proj(&self, p: &Proj, x: &CudaSlice<f32>, m: usize) -> Result<CudaSlice<f32>> {
        if m == 1
            && nvfp4_dp4a()
            && p.parts.iter().all(|(w, _)| w.ty == GgmlType::NVFP4 && w.bytes.len() > 16 && w.n_in == p.parts[0].0.n_in)
            && p.parts[0].0.n_in.is_multiple_of(64)
        {
            return self.proj_nvfp4(p, x, m);
        }
        let mut out = self.buf(p.n_out)?;
        let use_dp4a = nvfp4_dp4a();
        if p.parts.len() == 1 {
            let (w, sc) = &p.parts[0];
            let can_canon = m > 1 || !use_dp4a || w.ty != GgmlType::NVFP4 || w.bytes.len() <= 16;
            let done = match &self.canon {
                Some(c) if can_canon => {
                    if w.i8tc.is_some() && w.n_in.is_multiple_of(32) && m > 0 {
                        let nb = (m * w.n_in / 32) as u32;
                        let mut act = self.ensure_act_q8((nb as usize) * 40)?;
                        self.k.quantize_act_q8(&mut act, x, nb)?;
                        c.try_matmul(&self.k, w, &mut out, x, Some(&act), m as u32)?
                    } else {
                        c.try_matmul(&self.k, w, &mut out, x, None, m as u32)?
                    }
                }
                _ => false,
            };
            if !done {
                w.matmul(&self.k, &mut out, x, None, m as u32)?;
            }
            if *sc != 1.0 {
                self.k.scale(&mut out, *sc, (m * p.n_out) as u32)?;
            }
            return Ok(out);
        }
        // Multi-part projection (`in_proj`/`qkv`): quantize `x` into `ActQ8` once and share across all parts.
        let n_in = p.parts[0].0.n_in;
        let same_in = n_in.is_multiple_of(32) && m > 0 && p.parts.iter().all(|(w, _)| w.n_in == n_in);
        let any_act = same_in
            && p.parts.iter().any(|(w, _)| {
                let part_dp4a =
                    m == 1 && use_dp4a && w.ty == GgmlType::NVFP4 && w.bytes.len() > 16 && n_in.is_multiple_of(64);
                if part_dp4a {
                    return false;
                }
                (self.canon.is_some() && w.i8tc.is_some())
                    || (m <= 16 && self.k.w4_b8_supports(w.ty, n_in as u32))
                    || (m == 1
                        && matches!(
                            w.ty,
                            GgmlType::Q8_0
                                | GgmlType::Q4_0
                                | GgmlType::Q5_0
                                | GgmlType::MXFP4
                                | GgmlType::Q4K
                                | GgmlType::Q5K
                                | GgmlType::Q6K
                        ))
                    || ((2..=16).contains(&m) && matches!(w.ty, GgmlType::Q8_0 | GgmlType::MXFP4))
            });
        let act_guard = if any_act {
            let nb = (m * n_in / 32) as u32;
            let mut act = self.ensure_act_q8((nb as usize) * 40)?;
            self.k.quantize_act_q8(&mut act, x, nb)?;
            Some(act)
        } else {
            None
        };
        let act_ref = act_guard.as_deref();
        let mut col = 0usize;
        for (w, sc) in &p.parts {
            let part_dp4a =
                m == 1 && use_dp4a && w.ty == GgmlType::NVFP4 && w.bytes.len() > 16 && w.n_in.is_multiple_of(64);
            if m == 1 && !part_dp4a {
                if let Some(act) = act_ref {
                    if self.try_nvfp4_i8_m1_into(w, *sc, &mut out, col, act)? {
                        col += w.n_out;
                        continue;
                    }
                }
            }
            let mut tmp = self.buf(w.n_out)?;
            let mut scaled = false;
            let done = if part_dp4a {
                let (mut xq, mut xd) = (self.buf(w.n_in / 4)?, self.buf(w.n_in / 16)?);
                let nb = (m * w.n_in / 16) as u32;
                let mut lb = self.s.launch_builder(&self.dk.quant16);
                lb.arg(&mut xq).arg(&mut xd).arg(x).arg(&nb);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                unsafe { lb.launch(LaunchConfig::for_num_elems(nb)) }?;
                self.nvfp4_gemv_part(w, *sc, &mut tmp, &xq, &xd, m, w.n_out as u32)?;
                self.give(xq);
                self.give(xd);
                scaled = true;
                true
            } else {
                let can_canon = m > 1 || !use_dp4a || w.ty != GgmlType::NVFP4 || w.bytes.len() <= 16;
                match &self.canon {
                    Some(c) if can_canon => {
                        let xa = if w.i8tc.is_some() { act_ref } else { None };
                        c.try_matmul(&self.k, w, &mut tmp, x, xa, m as u32)?
                    }
                    _ => false,
                }
            };
            if !done {
                w.matmul(&self.k, &mut tmp, x, act_ref, m as u32)?;
            }
            if !scaled && *sc != 1.0 {
                self.k.scale(&mut tmp, *sc, (m * w.n_out) as u32)?;
            }
            if m == 1 {
                self.s.memcpy_dtod(&tmp.slice(0..w.n_out), &mut out.slice_mut(col..col + w.n_out))?;
            } else {
                self.k.strided_copy_rows(
                    &mut out,
                    &tmp,
                    m as u32,
                    w.n_out as u32,
                    w.n_out as u32,
                    0,
                    p.n_out as u32,
                    col as u32,
                )?;
            }
            self.give(tmp);
            col += w.n_out;
        }
        Ok(out)
    }

    // ---- mixers ----------------------------------------------------------------------------

    fn run_gdp(
        &self,
        b: &Batch,
        v: Var,
        w: &GdpW,
        layer: usize,
        lp: usize,
        normed: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let c = &self.cfg;
        let (m, p_dim, cd) = (b.m, c.proj_dim(), c.conv_dim());
        let vt = c.v_total();
        let proj = self.proj(&w.in_proj, normed, m)?;
        self.tick("gdp.in");
        let ni = b.n_items;
        let j = c.slot(D2Kind::Gdp, v.cap, layer, lp);
        let conv_ptrs = b.conv_ptrs.slice(j * ni..(j + 1) * ni);
        let ssm_ptrs = b.ssm_ptrs.slice(j * ni..(j + 1) * ni);
        let snap_ptrs = b.snap_ptrs.slice(j * ni..(j + 1) * ni);
        let s = &self.s;
        let (cdu, ku, pu, xo) = (cd as u32, c.conv_k as u32, p_dim as u32, vt as u32);
        let mut xbc = self.buf(cd)?;
        {
            let null = 0u64;
            let mut lb = s.launch_builder(&self.dk.conv);
            lb.arg(&mut xbc).arg(&proj).arg(&w.conv_w).arg(&null).arg(&conv_ptrs);
            lb.arg(&b.chunk_item).arg(&b.chunk_t0).arg(&b.chunk_len).arg(&b.item_start);
            lb.arg(&cdu).arg(&ku).arg(&pu).arg(&xo);
            let cfg = LaunchConfig {
                grid_dim: ((cd as u32).div_ceil(128), b.n_chunks as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(cfg) }?;
            let cfg = LaunchConfig {
                grid_dim: ((cd as u32).div_ceil(128), ni as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let blk = c.blk_floats() as u32;
            if b.snap {
                let mut lb = s.launch_builder(&self.dk.conv_snap);
                lb.arg(&proj).arg(&conv_ptrs).arg(&snap_ptrs).arg(&b.item_start).arg(&b.item_len);
                lb.arg(&cdu).arg(&ku).arg(&pu).arg(&xo).arg(&blk);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                unsafe { lb.launch(cfg) }?;
            }
            let mut lb = s.launch_builder(&self.dk.conv_state);
            lb.arg(&proj).arg(&conv_ptrs).arg(&b.item_start).arg(&b.item_len).arg(&cdu).arg(&ku).arg(&pu).arg(&xo);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(cfg) }?;
        }
        self.tick("gdp.conv");
        let mut y = self.buf(vt)?;
        let mut gram = self.buf(c.k_heads * 16)?;
        let mut gate = self.buf(c.v_heads * 4)?;
        {
            let (hv, grp, vd, kd, hh) =
                (c.v_heads as u32, c.k_heads as u32, c.v_dim as u32, c.k_dim as u32, c.hh as u32);
            let b_off = (vt + cd) as u32;
            let a_off = b_off + (c.hh * c.v_heads) as u32;
            let (blk, snap_off) = (c.blk_floats() as u32, c.conv_floats() as u32);
            let v_all = (c.hh * c.v_heads * c.v_dim) as u32;
            let mut lb = s.launch_builder(&self.dk.prep);
            lb.arg(&mut xbc).arg(&mut gram).arg(&mut gate).arg(&proj).arg(&w.a_neg).arg(&w.dt_bias);
            lb.arg(&grp).arg(&kd).arg(&hh).arg(&v_all).arg(&cdu).arg(&hv).arg(&pu).arg(&b_off).arg(&a_off);
            let cfg = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(cfg) }?;
            let mut lb = s.launch_builder(&self.dk.scan);
            lb.arg(&mut y).arg(&xbc).arg(&gram).arg(&gate).arg(&ssm_ptrs).arg(&snap_ptrs);
            lb.arg(&b.item_start).arg(&b.item_len);
            lb.arg(&hv).arg(&grp).arg(&vd).arg(&kd).arg(&hh).arg(&cdu).arg(&blk).arg(&snap_off);
            let cfg = LaunchConfig { grid_dim: (hv, ni as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(cfg) }?;
        }
        self.give(gram);
        self.give(gate);
        self.tick("gdp.scan");
        self.give(xbc);
        let mut yn = self.buf(vt)?;
        {
            let (vtu, gs, zo, eps) = (vt as u32, (vt / c.k_heads) as u32, 0u32, c.eps);
            let mut lb = s.launch_builder(&self.dk.gate_norm);
            lb.arg(&mut yn).arg(&y).arg(&proj).arg(&w.gnorm).arg(&vtu).arg(&gs).arg(&pu).arg(&zo).arg(&eps);
            let cfg =
                LaunchConfig { grid_dim: (m as u32, c.k_heads as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
            unsafe { lb.launch(cfg) }?;
        }
        self.tick("gdp.gnorm");
        self.give(y);
        self.give(proj);
        let out = self.proj(&w.out_proj, &yn, m)?;
        self.tick("gdp.out");
        self.give(yn);
        Ok(out)
    }

    fn run_attn(
        &self,
        b: &Batch,
        v: Var,
        w: &AttnW,
        layer: usize,
        lp: usize,
        normed: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let c = &self.cfg;
        let (m, hd) = (b.m, c.hd);
        let (q_dim, kv_dim) = (c.n_q * hd, c.n_kv * hd);
        let a = c.slot(D2Kind::Attn, v.cap, layer, lp);
        let qkv = self.proj(&w.qkv, normed, m)?;
        self.tick("attn.qkv");
        let (mut q, mut kk, mut vv) = (self.buf(q_dim)?, self.buf(kv_dim)?, self.buf(kv_dim)?);
        self.k.split3_rows(&mut q, &mut kk, &mut vv, &qkv, m as u32, q_dim as u32, kv_dim as u32, kv_dim as u32)?;
        self.give(qkv);
        let mut attn = self.buf(q_dim)?;
        let scale = 1.0 / (hd as f32).sqrt();
        {
            let cell = if v.draft { self.dkv_pool.as_ref().context("no drafter KV pool")? } else { &self.kv_pool };
            let mut pool = cell.borrow_mut();
            self.tick("attn.split");
            pool.write_layer(&self.k, a, &kk, &vv, &b.slots, m as u32)?;
            self.tick("attn.kvw");
            let (bs, dt) = (pool.block_size as u32, pool.dtype.code());
            if b.small {
                self.k.paged_attn_decode(
                    &mut attn,
                    &q,
                    &pool.k_pools[a],
                    &pool.v_pools[a],
                    &b.row_tables,
                    &b.row_seq_lens,
                    m as u32,
                    b.max_blocks as u32,
                    bs,
                    c.n_q as u32,
                    c.n_kv as u32,
                    hd as u32,
                    scale,
                    0,
                    0.0,
                    dt,
                )?;
            } else {
                let mut row0 = 0usize;
                for i in 0..b.n_items {
                    let len = b.lens[i];
                    let table = self.s.clone_htod(&b.tables[i])?;
                    if b.n_items == 1 {
                        self.k.paged_attn_prefill(
                            &mut attn,
                            &q,
                            &pool.k_pools[a],
                            &pool.v_pools[a],
                            &table,
                            b.start_pos[i] as u32,
                            len as u32,
                            bs,
                            c.n_q as u32,
                            c.n_kv as u32,
                            hd as u32,
                            scale,
                            0,
                            0.0,
                            dt,
                        )?;
                    } else {
                        let mut qi = self.s.alloc_zeros::<f32>(len * q_dim)?;
                        let mut oi = self.s.alloc_zeros::<f32>(len * q_dim)?;
                        self.s.memcpy_dtod(&q.slice(row0 * q_dim..(row0 + len) * q_dim), &mut qi)?;
                        self.k.paged_attn_prefill(
                            &mut oi,
                            &qi,
                            &pool.k_pools[a],
                            &pool.v_pools[a],
                            &table,
                            b.start_pos[i] as u32,
                            len as u32,
                            bs,
                            c.n_q as u32,
                            c.n_kv as u32,
                            hd as u32,
                            scale,
                            0,
                            0.0,
                            dt,
                        )?;
                        self.s.memcpy_dtod(&oi, &mut attn.slice_mut(row0 * q_dim..(row0 + len) * q_dim))?;
                    }
                    row0 += len;
                }
            }
        }
        self.tick("attn.core");
        for t in [q, kk, vv] {
            self.give(t);
        }
        let out = self.proj(&w.o, &attn, m)?;
        self.tick("attn.o");
        self.give(attn);
        Ok(out)
    }

    fn run_mlp(&self, b: &Batch, w: &MlpW, normed: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let mut up = self.proj(&w.up, normed, b.m)?;
        self.tick("mlp.up");
        self.k.sqrelu_inplace(&mut up, 0.0, (b.m * w.up.n_out) as u32)?;
        self.tick("mlp.act");
        let out = self.proj(&w.down, &up, b.m)?;
        self.tick("mlp.down");
        self.give(up);
        Ok(out)
    }

    /// One sublayer: `x += gate * mixer(film(rmsnorm(x)))` (unconditioned when `row` is `None`).
    fn run_layer(
        &self,
        b: &Batch,
        v: Var,
        i: usize,
        lp: usize,
        x: &mut CudaSlice<f32>,
        row: Option<usize>,
    ) -> Result<()> {
        let c = &self.cfg;
        let (m, h) = (b.m, c.hidden);
        let layer = &self.layers[i];
        let norm_w = match &layer.mixer {
            Mixer::Gdp(w) => &w.norm,
            Mixer::Attn(w) => &w.norm,
            Mixer::Mlp(w) => &w.norm,
        };
        let mut normed = self.buf(h)?;
        let cw = layer.cond.as_ref().zip(row);
        match cw {
            None => self.k.rms_norm(&mut normed, x, norm_w, c.eps, m as u32, h as u32)?,
            Some((cond, r)) => {
                let base = r * cond.stride;
                let (sc, sh) = (cond.tab.slice(base..base + h), cond.tab.slice(base + h..base + 2 * h));
                let (hu, eps) = (h as u32, c.eps);
                let mut lb = self.s.launch_builder(&self.dk.norm_film);
                lb.arg(&mut normed).arg(&*x).arg(norm_w).arg(&sc).arg(&sh).arg(&hu).arg(&eps);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                unsafe {
                    lb.launch(LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                }?;
                self.tick("cond.film");
                if let (Some(down), Some(up)) = (&cond.down, &cond.up) {
                    let mut a = self.proj(down, &normed, m)?;
                    self.tick("cond.down");
                    let ag = cond.tab.slice(base + 3 * h..base + 3 * h + c.rank);
                    let (ru, n) = (c.rank as u32, (m * c.rank) as u32);
                    let mut lb = self.s.launch_builder(&self.dk.mul_rows);
                    lb.arg(&mut a).arg(&ag).arg(&ru).arg(&n);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                    unsafe { lb.launch(LaunchConfig::for_num_elems(n)) }?;
                    self.tick("cond.mul");
                    let u = self.proj(up, &a, m)?;
                    self.tick("cond.up");
                    self.give(a);
                    self.k.add_assign(&mut normed, &u, (m * h) as u32)?;
                    self.give(u);
                }
            }
        }
        self.tick("norm+cond");
        let out = match &layer.mixer {
            Mixer::Gdp(w) => self.run_gdp(b, v, w, i, lp, &normed)?,
            Mixer::Attn(w) => self.run_attn(b, v, w, i, lp, &normed)?,
            Mixer::Mlp(w) => self.run_mlp(b, w, &normed)?,
        };
        self.give(normed);
        match cw {
            None => self.k.add_assign(x, &out, (m * h) as u32)?,
            Some((cond, r)) => {
                let base = r * cond.stride;
                let g = cond.tab.slice(base + 2 * h..base + 3 * h);
                let (hu, n) = (h as u32, (m * h) as u32);
                let mut lb = self.s.launch_builder(&self.dk.scale_add);
                lb.arg(&mut *x).arg(&out).arg(&g).arg(&hu).arg(&n);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                unsafe { lb.launch(LaunchConfig::for_num_elems(n)) }?;
            }
        }
        self.tick("resid");
        self.give(out);
        Ok(())
    }

    /// Embedding gather, input block, `v.k` loops of the recurrent block, output block; returns the final
    /// (un-normed) hidden states `[m, hidden]`.
    fn run_layers(&self, b: &Batch, v: Var) -> Result<CudaSlice<f32>> {
        let c = &self.cfg;
        let (m, h) = (b.m, c.hidden);
        self.tick("start");
        let mut x = self.buf(h)?;
        self.embd.gather(&self.k, &mut x, &b.ids, m as u32)?;
        for i in 0..c.n_in {
            self.run_layer(b, v, i, 0, &mut x, None)?;
        }
        let n = (m * h) as u32;
        // input_h = x; state = x
        let mut input_h = self.buf(h)?;
        self.s.memcpy_dtod(&x, &mut input_h)?;
        let mut state = x;
        let mut loop_in = self.buf(h)?;
        for lp in 0..v.k {
            let row = table_row(v.k, lp);
            self.k.add(&mut loop_in, &state, &input_h, n)?;
            let mut x = self.buf(h)?;
            if lp == 0 {
                self.s.memcpy_dtod(&loop_in, &mut x)?;
            } else {
                let base = row * 4 * h;
                let t = &self.seam.tab;
                let (es, eb, im) =
                    (t.slice(base..base + h), t.slice(base + h..base + 2 * h), t.slice(base + 3 * h..base + 4 * h));
                let (hu, eps) = (h as u32, c.eps);
                let mut lb = self.s.launch_builder(&self.dk.entry);
                lb.arg(&mut x).arg(&loop_in).arg(&input_h).arg(&self.seam.entry_norm).arg(&es).arg(&eb);
                let nullp = 0u64;
                if self.seam.has_mix {
                    lb.arg(&im);
                } else {
                    lb.arg(&nullp);
                }
                lb.arg(&hu).arg(&eps);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                unsafe {
                    lb.launch(LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                }?;
            }
            for i in c.n_in..c.n_in + c.n_rec {
                self.run_layer(b, v, i, lp, &mut x, Some(row))?;
            }
            // loop state update
            let sp = self.proj(&self.su.w, &loop_in, m)?;
            {
                let base = row * 4 * h;
                let eg = self.seam.tab.slice(base + 2 * h..base + 3 * h);
                let hu = h as u32;
                let mut lb = self.s.launch_builder(&self.dk.state_update);
                lb.arg(&mut state).arg(&x).arg(&sp).arg(&self.su.bias).arg(&self.su.alpha).arg(&eg).arg(&hu).arg(&n);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver context/stream FFI or kernel launch for Dory2 inference
                unsafe { lb.launch(LaunchConfig::for_num_elems(n)) }?;
            }
            self.give(sp);
            self.give(x);
        }
        self.give(loop_in);
        self.give(input_h);
        let row = table_row(v.k, v.k);
        for i in c.n_in + c.n_rec..c.n_layers() {
            self.run_layer(b, v, i, 0, &mut state, Some(row))?;
        }
        self.tick("end");
        Ok(state)
    }

    /// Output norm + LM head for the selected rows (greedy rows return only the argmax token).
    fn lm_rows(&self, x: &CudaSlice<f32>, rows: &[usize], greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let (h, vsz) = (self.cfg.hidden, self.cfg.vocab);
        let n = rows.len();
        let mut sc = self.lm_scratch.borrow_mut();
        if sc.cap < n {
            *sc = LmScratch::alloc(&self.s, n, h, vsz)?;
        }
        let LmScratch { sel, normed, logits, ids_dev, .. } = &mut *sc;
        if rows.len() == 1 && rows[0] == 0 {
            self.k.rms_norm(normed, x, &self.out_norm, self.cfg.eps, 1, h as u32)?;
        } else {
            for (i, &r) in rows.iter().enumerate() {
                self.s.memcpy_dtod(&x.slice(r * h..(r + 1) * h), &mut sel.slice_mut(i * h..(i + 1) * h))?;
            }
            self.k.rms_norm(normed, sel, &self.out_norm, self.cfg.eps, n as u32, h as u32)?;
        }
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embd);
        let done = match &self.canon {
            Some(c) => {
                if lm_w.i8tc.is_some() && lm_w.n_in.is_multiple_of(32) && n > 0 {
                    let nb = (n * lm_w.n_in / 32) as u32;
                    let mut act = self.ensure_act_q8((nb as usize) * 40)?;
                    self.k.quantize_act_q8(&mut act, normed, nb)?;
                    c.try_matmul(&self.k, lm_w, logits, normed, Some(&act), n as u32)?
                } else {
                    c.try_matmul(&self.k, lm_w, logits, normed, None, n as u32)?
                }
            }
            None => false,
        };
        if !done {
            lm_w.matmul(&self.k, logits, normed, None, n as u32)?;
        }
        let any_greedy = greedy.iter().any(|&g| g);
        if any_greedy {
            self.k.argmax_rows(ids_dev, logits, n as u32, vsz as u32)?;
        }
        self.s.synchronize()?;
        let ids = if any_greedy { self.s.clone_dtoh(&ids_dev.slice(0..n))? } else { vec![] };
        let all_greedy = greedy.len() == n && greedy.iter().all(|&g| g);
        let host = if all_greedy { vec![] } else { self.s.clone_dtoh(&logits.slice(0..n * vsz))? };
        Ok((0..n)
            .map(|i| {
                if greedy.get(i).copied().unwrap_or(false) {
                    StepLogits::GreedyToken(ids[i])
                } else {
                    StepLogits::Full(host[i * vsz..(i + 1) * vsz].to_vec())
                }
            })
            .collect())
    }

    // ---- sequence state --------------------------------------------------------------------

    fn alloc_slab(&mut self) -> Result<CudaSlice<f32>> {
        if let Some(mut s) = self.free_slabs.pop() {
            self.s.memset_zeros(&mut s)?;
            return Ok(s);
        }
        let n = self.cfg.n_slots(D2Kind::Gdp, self.cfg.num_loops) * self.cfg.blk_floats();
        Ok(self.s.alloc_zeros::<f32>(n.max(1))?)
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<()> {
        if !self.states.contains_key(&seq) {
            let slab = self.alloc_slab()?;
            self.states.insert(seq, SeqState { len: 0, slab });
        }
        let st = self.states.get_mut(&seq).unwrap();
        if st.len == start_pos {
            return Ok(());
        }
        if start_pos == 0 {
            self.s.memset_zeros(&mut st.slab)?;
            st.len = 0;
            return Ok(());
        }
        bail!(
            "Dory2 recurrent state of seq {seq} is at position {} but the forward starts at {start_pos}: \
             it cannot be rebuilt from a prefix-cache hit (run with prefix caching off)",
            st.len
        )
    }

    fn loops_of(&self, seq: SeqId) -> usize {
        self.seq_loops.get(&seq).copied().unwrap_or(self.cfg.num_loops).clamp(1, self.cfg.num_loops)
    }

    // ---- forward ---------------------------------------------------------------------------

    /// Run a group of items sharing one loop count `k` on the target (`draft = false`) or the drafter.
    /// `verify`: snapshot every GDP state after each token (self-speculative verification).
    fn forward_group(
        &mut self,
        items: &[ForwardItem],
        k: usize,
        draft: bool,
        all_rows: bool,
        verify: bool,
        greedy: &[bool],
    ) -> Result<Vec<Vec<StepLogits>>> {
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
        let mut snaps: HashMap<SeqId, CudaSlice<f32>> = HashMap::new();
        if !draft {
            for it in items {
                self.pending.remove(&it.seq);
                self.ensure_state(it.seq, it.start_pos)?;
                if verify {
                    let need = snap_rows() * self.cfg.n_slots(D2Kind::Gdp, self.cfg.num_loops) * self.cfg.blk_floats();
                    ensure!(
                        it.tokens.len() <= snap_rows(),
                        "verify of {} rows exceeds TLLM_DORY_SNAP_ROWS {}",
                        it.tokens.len(),
                        snap_rows()
                    );
                    let sn = match self.free_snaps.pop() {
                        Some(s) => s,
                        None => self.s.alloc_zeros::<f32>(need)?,
                    };
                    snaps.insert(it.seq, sn);
                }
            }
        }
        let res = self.run_group(items, k, draft, all_rows, &snaps, greedy);
        if draft {
            return res;
        }
        if res.is_err() {
            for it in items {
                if let Some(st) = self.states.remove(&it.seq) {
                    self.free_slabs.push(st.slab);
                }
            }
            self.free_snaps.extend(snaps.into_values());
        } else {
            for it in items {
                if let Some(st) = self.states.get_mut(&it.seq) {
                    st.len = it.start_pos + it.tokens.len();
                }
            }
            for (seq, snap) in snaps {
                let it = items.iter().find(|i| i.seq == seq).unwrap();
                self.pending.insert(seq, Pending { snap, start_pos: it.start_pos, n_rows: it.tokens.len(), k });
            }
        }
        res
    }

    fn run_group(
        &self,
        items: &[ForwardItem],
        k: usize,
        draft: bool,
        all_rows: bool,
        snaps: &HashMap<SeqId, CudaSlice<f32>>,
        greedy: &[bool],
    ) -> Result<Vec<Vec<StepLogits>>> {
        let c = &self.cfg;
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        self.prof_begin(m);
        let n_items = items.len();
        let cap = if draft { self.draft_loops } else { c.num_loops };
        let v = Var { cap, k, draft };
        let small = items.iter().all(|it| it.tokens.len() <= SMALL_ITEM);
        let verify = !snaps.is_empty();
        let mut max_blocks = items.iter().map(|it| it.block_table.len()).max().unwrap_or(1).max(1);
        if small {
            max_blocks = max_blocks.next_power_of_two();
        }
        let n_gdp = c.n_slots(D2Kind::Gdp, cap);
        let blk = c.blk_floats();
        let (mut ids, mut slots) = (vec![], vec![]);
        let (mut item_start, mut item_len) = (vec![], vec![]);
        let (mut row_seq_lens, mut row_tables) = (vec![], vec![]);
        let mut conv_ptrs = vec![0u64; (n_gdp * n_items).max(1)];
        let mut ssm_ptrs = vec![0u64; (n_gdp * n_items).max(1)];
        let mut snap_ptrs = vec![0u64; (n_gdp * n_items).max(1)];
        {
            let pool = if draft {
                self.dkv_pool.as_ref().context("no drafter KV pool")?.borrow()
            } else {
                self.kv_pool.borrow()
            };
            let mut row = 0u32;
            for (i, it) in items.iter().enumerate() {
                ids.extend_from_slice(&it.tokens);
                slots.extend(pool.build_slots(&it.block_table, it.start_pos, it.tokens.len())?);
                if small {
                    for t in 0..it.tokens.len() {
                        row_seq_lens.push((it.start_pos + t + 1) as u32);
                        let base = row_tables.len();
                        row_tables.resize(base + max_blocks, 0);
                        row_tables[base..base + it.block_table.len()].copy_from_slice(&it.block_table);
                    }
                }
                item_start.push(row);
                item_len.push(it.tokens.len() as u32);
                row += it.tokens.len() as u32;
                let slab = if draft { &self.drafts[&it.seq].slab } else { &self.states[&it.seq].slab };
                let base = slab.device_ptr(&self.s).0;
                let snap_base = snaps.get(&it.seq).map(|sn| sn.device_ptr(&self.s).0);
                for j in 0..n_gdp {
                    let p = base + (j * blk) as u64 * 4;
                    conv_ptrs[j * n_items + i] = p;
                    ssm_ptrs[j * n_items + i] = p + c.conv_floats() as u64 * 4;
                    if let Some(sb) = snap_base {
                        snap_ptrs[j * n_items + i] = sb + (j * snap_rows() * blk) as u64 * 4;
                    }
                }
            }
        }
        let cl = nh_chunk();
        let (mut ch_item, mut ch_t0, mut ch_len) = (vec![], vec![], vec![]);
        for (i, it) in items.iter().enumerate() {
            let len = it.tokens.len();
            let mut t0 = 0usize;
            while t0 < len {
                ch_item.push(i as u32);
                ch_t0.push(t0 as u32);
                ch_len.push((len - t0).min(cl) as u32);
                t0 += cl;
            }
        }
        let n_chunks = ch_item.len();
        let host = HostTables {
            ids,
            slots,
            item_start,
            item_len,
            row_seq_lens,
            row_tables,
            conv_ptrs,
            ssm_ptrs,
            snap_ptrs,
            ch_item,
            ch_t0,
            ch_len,
        };
        let starts: Vec<usize> = items.iter().map(|it| it.start_pos).collect();
        let lens: Vec<usize> = items.iter().map(|it| it.tokens.len()).collect();
        let tables: Vec<Vec<u32>> =
            if small { vec![] } else { items.iter().map(|it| it.block_table.clone()).collect() };
        let s = &self.s;
        let mk = |h: &HostTables| -> Result<Batch> {
            Ok(Batch {
                m,
                n_items,
                small,
                snap: verify,
                item_start: s.clone_htod(&h.item_start)?,
                item_len: s.clone_htod(&h.item_len)?,
                n_chunks,
                chunk_item: s.clone_htod(&h.ch_item)?,
                chunk_t0: s.clone_htod(&h.ch_t0)?,
                chunk_len: s.clone_htod(&h.ch_len)?,
                conv_ptrs: s.clone_htod(&h.conv_ptrs)?,
                ssm_ptrs: s.clone_htod(&h.ssm_ptrs)?,
                snap_ptrs: s.clone_htod(&h.snap_ptrs)?,
                slots: s.clone_htod(&h.slots)?,
                row_tables: s.clone_htod(&if h.row_tables.is_empty() { vec![0u32] } else { h.row_tables.clone() })?,
                row_seq_lens: s.clone_htod(&if h.row_seq_lens.is_empty() {
                    vec![0u32]
                } else {
                    h.row_seq_lens.clone()
                })?,
                max_blocks,
                ids: s.clone_htod(&h.ids)?,
                start_pos: starts.clone(),
                lens: lens.clone(),
                tables: tables.clone(),
            })
        };
        let gkey =
            (small && dory_graph_enabled()).then_some((n_items, m, max_blocks, k, draft as u8 + 2 * verify as u8));
        let mut dg: Option<Box<DecGraph>> = None;
        let mut x_eager: Option<CudaSlice<f32>> = None;
        match gkey {
            None => {
                let b = mk(&host)?;
                x_eager = Some(self.run_layers(&b, v)?);
            }
            Some(key) => {
                let slot = self.dec_graphs.borrow_mut().remove(&key);
                match slot {
                    Some(GraphSlot::Captured(mut d)) => {
                        let h = &host;
                        s.memcpy_htod(&h.item_start, &mut d.batch.item_start)?;
                        s.memcpy_htod(&h.item_len, &mut d.batch.item_len)?;
                        s.memcpy_htod(&h.ch_item, &mut d.batch.chunk_item)?;
                        s.memcpy_htod(&h.ch_t0, &mut d.batch.chunk_t0)?;
                        s.memcpy_htod(&h.ch_len, &mut d.batch.chunk_len)?;
                        s.memcpy_htod(&h.conv_ptrs, &mut d.batch.conv_ptrs)?;
                        s.memcpy_htod(&h.ssm_ptrs, &mut d.batch.ssm_ptrs)?;
                        s.memcpy_htod(&h.snap_ptrs, &mut d.batch.snap_ptrs)?;
                        s.memcpy_htod(&h.slots, &mut d.batch.slots)?;
                        s.memcpy_htod(&h.row_tables, &mut d.batch.row_tables)?;
                        s.memcpy_htod(&h.row_seq_lens, &mut d.batch.row_seq_lens)?;
                        s.memcpy_htod(&h.ids, &mut d.batch.ids)?;
                        s.context().bind_to_thread()?;
                        d.graph.0.launch()?;
                        dg = Some(d);
                    }
                    Some(GraphSlot::Warmed) => {
                        let b = mk(&host)?;
                        s.synchronize()?;
                        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                        let rec = self.run_layers(&b, v);
                        let cap_r = s.end_capture(sys::CUgraphInstantiate_flags(0));
                        match (rec, cap_r) {
                            (Ok(xg), Ok(Some(gr))) => {
                                // The graph keeps its output buffer: replace it in the pool so later
                                // captures find every scratch buffer they need (no allocation inside a capture).
                                self.give(s.alloc_zeros::<f32>(xg.len())?);
                                s.context().bind_to_thread()?;
                                gr.launch()?;
                                dg = Some(Box::new(DecGraph { batch: b, x: xg, graph: SendGraph(gr) }));
                            }
                            (r, cr) => {
                                tracing::warn!("Dory2 graph {key:?} disabled: {:?} / {:?}", r.as_ref().err(), cr.err());
                                if let Ok(xg) = r {
                                    self.give(xg);
                                }
                                self.dec_graphs.borrow_mut().insert(key, GraphSlot::Disabled);
                                x_eager = Some(self.run_layers(&b, v)?);
                            }
                        }
                    }
                    other => {
                        let b = mk(&host)?;
                        x_eager = Some(self.run_layers(&b, v)?);
                        self.dec_graphs.borrow_mut().insert(key, other.unwrap_or(GraphSlot::Warmed));
                    }
                }
            }
        }
        let x: &CudaSlice<f32> = match (&dg, &x_eager) {
            (Some(d), _) => &d.x,
            (_, Some(x)) => x,
            _ => unreachable!("pass produced no hidden state"),
        };
        let mut sel = Vec::new();
        let mut sel_greedy = Vec::new();
        let mut row0 = 0usize;
        let mut counts = Vec::with_capacity(items.len());
        for (idx, it) in items.iter().enumerate() {
            let n = it.tokens.len();
            let mut cnt = 0;
            let g = !all_rows && greedy.get(idx).copied().unwrap_or(false);
            if it.need_logits {
                if all_rows {
                    sel.extend(row0..row0 + n);
                    sel_greedy.extend(std::iter::repeat_n(false, n));
                    cnt = n;
                } else {
                    sel.push(row0 + n - 1);
                    sel_greedy.push(g);
                    cnt = 1;
                }
            }
            counts.push(cnt);
            row0 += n;
        }
        let mut out = Vec::with_capacity(items.len());
        if sel.is_empty() {
            s.synchronize()?;
            out.resize(items.len(), vec![]);
        } else {
            let mut rows = self.lm_rows(x, &sel, &sel_greedy)?.into_iter();
            self.tick("lm_head");
            self.prof_report(m);
            for cnt in counts {
                out.push(rows.by_ref().take(cnt).collect());
            }
        }
        if let (Some(d), Some(key)) = (dg, gkey) {
            self.dec_graphs.borrow_mut().insert(key, GraphSlot::Captured(d));
        }
        if let Some(x) = x_eager {
            self.give(x);
        }
        Ok(out)
    }

    fn split_item(&self, it: &ForwardItem) -> Vec<ForwardItem> {
        let n = it.tokens.len();
        let mut out = Vec::new();
        let mut c0 = 0;
        while c0 < n {
            let c1 = (c0 + self.max_rows).min(n);
            out.push(ForwardItem {
                seq: it.seq,
                tokens: it.tokens[c0..c1].to_vec(),
                start_pos: it.start_pos + c0,
                block_table: it.block_table.clone(),
                need_logits: it.need_logits && c1 == n,
                embed_overrides: vec![],
            });
            c0 = c1;
        }
        out
    }

    /// Run `items` grouped by loop count (and chunked to `max_rows`), returning per-item rows in input order.
    fn forward_grouped(
        &mut self,
        items: &[ForwardItem],
        all_rows: bool,
        verify: bool,
        fast_greedy: &[bool],
    ) -> Result<Vec<Vec<StepLogits>>> {
        let mut per_item: Vec<Vec<StepLogits>> = vec![vec![]; items.len()];
        let ks: Vec<usize> = items.iter().map(|it| self.loops_of(it.seq)).collect();
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_by_key(|&i| ks[i]);
        let mut gi = 0;
        while gi < order.len() {
            let k = ks[order[gi]];
            let mut gj = gi;
            while gj < order.len() && ks[order[gj]] == k {
                gj += 1;
            }
            let idxs = &order[gi..gj];
            // Pack into passes of <= max_rows rows (long prefills are split; verify rows are never split).
            let mut groups: Vec<Vec<(usize, ForwardItem)>> = vec![vec![]];
            let mut rows = 0usize;
            for &i in idxs {
                let it = &items[i];
                let pieces =
                    if !all_rows && it.tokens.len() > self.max_rows { self.split_item(it) } else { vec![it.clone()] };
                for p in pieces {
                    if rows + p.tokens.len() > self.max_rows && !groups.last().unwrap().is_empty() && !all_rows {
                        groups.push(vec![]);
                        rows = 0;
                    }
                    rows += p.tokens.len();
                    groups.last_mut().unwrap().push((i, p));
                }
            }
            for g in groups {
                let its: Vec<ForwardItem> = g.iter().map(|(_, p)| p.clone()).collect();
                let greedy: Vec<bool> = g.iter().map(|(i, _)| fast_greedy.get(*i).copied().unwrap_or(false)).collect();
                let res = self.forward_group(&its, k, false, all_rows, verify, &greedy)?;
                for ((i, _), r) in g.iter().zip(res) {
                    if !r.is_empty() {
                        per_item[*i] = r;
                    }
                }
            }
            gi = gj;
        }
        Ok(per_item)
    }
}

fn full(r: StepLogits) -> Vec<f32> {
    match r {
        StepLogits::Full(v) => v,
        StepLogits::GreedyToken(_) => unreachable!("full logits requested"),
    }
}

impl Backend for Dory2Backend {
    fn info(&self) -> BackendInfo {
        let pool = self.kv_pool.borrow();
        BackendInfo {
            num_kv_blocks: pool.num_blocks,
            block_size: pool.block_size,
            vocab: self.cfg.vocab,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = self.forward_grouped(items, false, false, &[])?;
        Ok(items
            .iter()
            .zip(rows)
            .filter(|(it, _)| it.need_logits)
            .map(|(_, r)| r.into_iter().next().map(full).unwrap_or_default())
            .collect())
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let rows = self.forward_grouped(items, false, false, fast_greedy)?;
        Ok(items
            .iter()
            .zip(rows)
            .filter(|(it, _)| it.need_logits)
            .map(|(_, r)| r.into_iter().next().unwrap_or(StepLogits::Full(vec![])))
            .collect())
    }

    fn mixed_batch(&self) -> bool {
        true
    }

    fn batched_verify(&self) -> bool {
        true
    }

    fn set_seq_loops(&mut self, seq: SeqId, loops: u32) {
        self.seq_loops.insert(seq, (loops as usize).clamp(1, self.cfg.num_loops));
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
        let rows = self.forward_grouped(&[it], true, true, &[])?.pop().unwrap_or_default();
        Ok(rows.into_iter().map(full).collect())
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
        self.forward_grouped(&items, true, true, &[])
    }

    /// Roll the target recurrent state back after speculative rejection: copy the snapshot taken after the
    /// last accepted token of the verify pass over the live state (K/V rows past `new_computed_len` are
    /// overwritten later).
    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let Some(p) = self.pending.remove(&seq) else { return };
        let full_end = p.start_pos + p.n_rows;
        let c = self.cfg.clone();
        let restore = |this: &mut Self| -> Result<()> {
            let n_keep = new_computed_len.saturating_sub(p.start_pos);
            ensure!(n_keep >= 1, "cannot roll back before the first verified row");
            let blk = c.blk_floats();
            let st = this.states.get_mut(&seq).context("no state to roll back")?;
            let cap = c.num_loops;
            for i in 0..c.n_layers() {
                if c.kinds[i] != D2Kind::Gdp {
                    continue;
                }
                let loops: Vec<usize> = if c.block(i) == Block::Rec { (0..p.k).collect() } else { vec![0] };
                for lp in loops {
                    let j = c.slot(D2Kind::Gdp, cap, i, lp);
                    let src = p.snap.slice(((j * snap_rows()) + n_keep - 1) * blk..((j * snap_rows()) + n_keep) * blk);
                    let mut dst = st.slab.slice_mut(j * blk..(j + 1) * blk);
                    this.s.memcpy_dtod(&src, &mut dst)?;
                }
            }
            st.len = new_computed_len;
            Ok(())
        };
        if new_computed_len < full_end {
            if let Err(e) = restore(self) {
                tracing::warn!(seq, "Dory2 snapshot restore failed: {e:#}");
                if let Some(st) = self.states.remove(&seq) {
                    self.free_slabs.push(st.slab);
                }
            }
        }
        self.free_snaps.push(p.snap);
    }

    fn propose_draft_batch(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
        if self.draft_loops == 0 {
            return Ok(vec![vec![]; reqs.len()]);
        }
        self.propose_loop_draft(reqs)
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        Ok(self.propose_draft_batch(&[(seq, tokens, max_draft)])?.pop().unwrap_or_default())
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Dory2 is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(st) = self.states.remove(&seq) {
            self.free_slabs.push(st.slab);
        }
        if let Some(p) = self.pending.remove(&seq) {
            self.free_snaps.push(p.snap);
        }
        if let Some(d) = self.drafts.remove(&seq) {
            self.dkv_free.extend(d.blocks);
        }
        self.seq_loops.remove(&seq);
    }
}

impl Dory2Backend {
    /// `loop_draft`: draft up to `max_draft` greedy tokens per sequence with the drafter (`draft_loops` loops on
    /// its own state / KV). The drafter first catches up on the committed tokens (`ctx[len..n]`), snapshots
    /// that state, then extends it with its own drafts; the next call restores the snapshot.
    fn propose_loop_draft(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
        let bs = self.kv_pool.borrow().block_size;
        let blk_total = self.cfg.n_slots(D2Kind::Gdp, self.draft_loops) * self.cfg.blk_floats();
        let mut out: Vec<Vec<u32>> = vec![vec![]; reqs.len()];
        // Prepare each sequence's drafter state and KV blocks.
        let mut live: Vec<usize> = Vec::new();
        for (ri, &(seq, ctx, max_d)) in reqs.iter().enumerate() {
            let n = ctx.len();
            if n < 2 || max_d == 0 || !self.states.contains_key(&seq) {
                continue;
            }
            let max_d = max_d.min(snap_rows().saturating_sub(1)).max(1);
            if !self.drafts.contains_key(&seq) {
                let (slab, snap) = (self.s.alloc_zeros::<f32>(blk_total)?, self.s.alloc_zeros::<f32>(blk_total)?);
                self.drafts.insert(seq, DraftSeq { slab, snap, len: 0, committed: 0, first: None, blocks: Vec::new() });
            }
            let need_blocks = (n + max_d).div_ceil(bs);
            let ds = self.drafts.get_mut(&seq).unwrap();
            while ds.blocks.len() < need_blocks {
                match self.dkv_free.pop() {
                    Some(b) => ds.blocks.push(b),
                    None => break,
                }
            }
            if ds.blocks.len() < need_blocks {
                continue;
            }
            if ds.len > ds.committed {
                self.s.memcpy_dtod(&ds.snap, &mut ds.slab)?;
                ds.len = ds.committed;
            }
            if ds.len > n {
                self.s.memset_zeros(&mut ds.slab)?;
                ds.len = 0;
                ds.committed = 0;
                ds.first = None;
            }
            live.push(ri);
        }
        if live.is_empty() {
            return Ok(out);
        }
        // Catch-up pass(es): all live sequences, chunked to max_rows.
        let mut first: HashMap<usize, u32> = HashMap::new();
        for &ri in &live {
            let (seq, ctx, _) = reqs[ri];
            let ds = &self.drafts[&seq];
            if ds.len == ctx.len() {
                if let Some(t) = ds.first {
                    first.insert(ri, t);
                }
                continue;
            }
            let it = ForwardItem {
                seq,
                tokens: ctx[ds.len..].to_vec(),
                start_pos: ds.len,
                block_table: ds.blocks.clone(),
                need_logits: true,
                embed_overrides: vec![],
            };
            let pieces = if it.tokens.len() > self.max_rows { self.split_item(&it) } else { vec![it] };
            for p in pieces {
                let (pseq, plen, pstart, last) = (p.seq, p.tokens.len(), p.start_pos, p.need_logits);
                let r = self.forward_group(&[p], 1, true, false, false, &[true])?;
                let d = self.drafts.get_mut(&pseq).unwrap();
                d.len = pstart + plen;
                if last {
                    if let Some(StepLogits::GreedyToken(t)) = r.into_iter().next().and_then(|v| v.into_iter().next()) {
                        first.insert(ri, t);
                    }
                }
            }
        }
        // Snapshot the committed state; seqs whose catch-up produced no token are dropped.
        live.retain(|ri| first.contains_key(ri));
        for &ri in &live {
            let (seq, ctx, _) = reqs[ri];
            let ds = self.drafts.get_mut(&seq).unwrap();
            if ds.committed != ctx.len() || ds.first != Some(first[&ri]) {
                ds.committed = ctx.len();
                ds.first = Some(first[&ri]);
                self.s.memcpy_dtod(&ds.slab, &mut ds.snap)?;
            }
            out[ri].push(first[&ri]);
        }
        // Extend: one batched 1-token pass per further draft token.
        let max_steps = live.iter().map(|&ri| reqs[ri].2.min(snap_rows().saturating_sub(1)).max(1)).max().unwrap_or(0);
        for step in 1..max_steps {
            let active: Vec<usize> = live
                .iter()
                .copied()
                .filter(|&ri| out[ri].len() == step && step < reqs[ri].2.min(snap_rows() - 1).max(1))
                .collect();
            if active.is_empty() {
                break;
            }
            let items: Vec<ForwardItem> = active
                .iter()
                .map(|&ri| {
                    let (seq, ctx, _) = reqs[ri];
                    ForwardItem {
                        seq,
                        tokens: vec![*out[ri].last().unwrap()],
                        start_pos: ctx.len() + step - 1,
                        block_table: self.drafts[&seq].blocks.clone(),
                        need_logits: true,
                        embed_overrides: vec![],
                    }
                })
                .collect();
            let greedy = vec![true; items.len()];
            let res = self.forward_group(&items, 1, true, false, false, &greedy)?;
            for ((&ri, it), r) in active.iter().zip(&items).zip(res) {
                self.drafts.get_mut(&it.seq).unwrap().len = it.start_pos + 1;
                if let Some(StepLogits::GreedyToken(t)) = r.into_iter().next() {
                    out[ri].push(t);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_core::dory2_ref::{build_synthetic_dory2_gguf_mode, Dory2Ref};

    fn agree(c: &[f32], g: &[f32], what: &str) {
        assert_eq!(c.len(), g.len(), "{what}: logits length");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in c.iter().zip(g) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(g.iter().all(|v| v.is_finite()), "{what}: non-finite logits");
        assert!(cos >= 0.997, "{what}: cosine {cos}");
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
    }

    fn backend(tag: &str, draft_loops: usize) -> Option<(Dory2Backend, Dory2Ref)> {
        backend_mode(tag, draft_loops, false)
    }

    fn backend_mode(tag: &str, draft_loops: usize, last_loop: bool) -> Option<(Dory2Backend, Dory2Ref)> {
        if !crate::driver_present() || crate::discover().map(|g| g.is_empty()).unwrap_or(true) {
            eprintln!("no NVIDIA GPU: skipping");
            return None;
        }
        let path = build_synthetic_dory2_gguf_mode(tag, GgmlType::Q8_0, last_loop);
        let cfg = Dory2Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        let be = Dory2Backend::load_gguf(
            &path,
            cfg,
            Dory2LoadOpts {
                ordinal: 0,
                cc: ComputeCap::new(8, 6),
                kv_bytes_budget: 64 << 20,
                kv_cache_dtype: "f16".into(),
                kv_block_size: 16,
                max_context: 512,
                max_rows: 64,
                max_seqs: 4,
                draft_loops,
            },
        )
        .unwrap();
        Some((be, Dory2Ref::load(&path).unwrap()))
    }

    fn item(seq: SeqId, toks: &[u32], start: usize) -> ForwardItem {
        ForwardItem {
            seq,
            tokens: toks.to_vec(),
            start_pos: start,
            block_table: (0..32u32).map(|b| b + seq as u32 * 32).collect(),
            need_logits: true,
            embed_overrides: vec![],
        }
    }

    #[test]
    fn cuda_matches_reference_prefill_decode_all_loops() {
        prefill_decode_all_loops("d2-gpu-a", false);
    }

    /// `last_loop` KV mode: one cache per recurrent attention layer, overwritten by every loop (chunked prefill too).
    #[test]
    fn cuda_last_loop_kv_matches_reference() {
        prefill_decode_all_loops("d2-gpu-ll", true);
        let Some((mut be, rf)) = backend_mode("d2-gpu-ll2", 0, true) else { return };
        let prompt: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % 90).collect();
        be.set_seq_loops(1, 4);
        let mut st = rf.new_state(4);
        for (a, b) in [(0usize, 9usize), (9, 10), (10, 23)] {
            let cr = rf.forward(&mut st, &prompt[a..b], 4);
            let g = be.forward(&[item(1, &prompt[a..b], a)]).unwrap();
            agree(cr.last().unwrap(), &g[0], &format!("chunk {a}..{b}"));
        }
        assert_eq!(be.cfg.n_slots(D2Kind::Attn, 4), be.cfg.n_slots(D2Kind::Attn, 1));
    }

    fn prefill_decode_all_loops(tag: &str, last_loop: bool) {
        let Some((mut be, rf)) = backend_mode(tag, 0, last_loop) else { return };
        let prompt: Vec<u32> = (0..23).map(|i| (i * 7 + 3) % 90).collect();
        for k in 1..=4usize {
            let seq = k as SeqId;
            be.set_seq_loops(seq, k as u32);
            let mut st = rf.new_state(4);
            let cr = rf.forward(&mut st, &prompt, k);
            let g = be.forward(&[item(seq, &prompt, 0)]).unwrap();
            agree(cr.last().unwrap(), &g[0], &format!("prefill K={k}"));
            let mut next = argmax(&g[0]);
            for step in 0..5 {
                let cr = rf.forward(&mut st, &[next], k);
                let g = be.forward(&[item(seq, &[next], prompt.len() + step)]).unwrap();
                agree(&cr[0], &g[0], &format!("decode K={k} step {step}"));
                next = argmax(&g[0]);
            }
            be.release(seq);
        }
    }

    #[test]
    fn cuda_matches_reference_mixed_loop_batch() {
        let Some((mut be, rf)) = backend("d2-gpu-b", 0) else { return };
        let prompts: Vec<Vec<u32>> =
            (0..4).map(|s| (0..(9 + 3 * s)).map(|i| (i * 5 + s * 11 + 1) % 90).collect()).collect();
        let ks = [1usize, 4, 2, 3];
        let mut sts: Vec<_> = (0..4).map(|_| rf.new_state(4)).collect();
        let mut nexts = [0u32; 4];
        for s in 0..4 {
            be.set_seq_loops(s as SeqId + 1, ks[s] as u32);
        }
        let items: Vec<_> = (0..4).map(|s| item(s as SeqId + 1, &prompts[s], 0)).collect();
        let g = be.forward(&items).unwrap();
        for s in 0..4 {
            let cr = rf.forward(&mut sts[s], &prompts[s], ks[s]);
            agree(cr.last().unwrap(), &g[s], &format!("mixed prefill seq {s} K={}", ks[s]));
            nexts[s] = argmax(&g[s]);
        }
        for step in 0..4 {
            let items: Vec<_> = (0..4).map(|s| item(s as SeqId + 1, &[nexts[s]], prompts[s].len() + step)).collect();
            let g = be.forward(&items).unwrap();
            for s in 0..4 {
                let cr = rf.forward(&mut sts[s], &[nexts[s]], ks[s]);
                agree(&cr[0], &g[s], &format!("mixed decode seq {s} step {step}"));
                nexts[s] = argmax(&g[s]);
            }
        }
    }

    #[test]
    fn cuda_verify_rollback_and_loop_draft() {
        let Some((mut be, rf)) = backend("d2-gpu-c", 1) else { return };
        let k = 4usize;
        let prompt: Vec<u32> = (0..14).map(|i| (i * 3 + 5) % 90).collect();
        be.set_seq_loops(1, k as u32);
        let mut st = rf.new_state(4);
        let cr = rf.forward(&mut st, &prompt, k);
        let g = be.forward(&[item(1, &prompt, 0)]).unwrap();
        agree(cr.last().unwrap(), &g[0], "prefill");
        let t0 = argmax(&g[0]);
        // Verify 4 rows, accept only 2: the state must equal the reference after exactly 2 tokens.
        let cand = [t0, 11, 22, 33];
        let rows = be.verify_batch(&[item(1, &cand, prompt.len())], false).unwrap();
        let mut st_full = st.clone();
        let cr = rf.forward(&mut st_full, &cand, k);
        for (i, r) in rows[0].iter().enumerate() {
            let StepLogits::Full(r) = r else { panic!() };
            agree(&cr[i], r, &format!("verify row {i}"));
        }
        be.truncate_seq(1, prompt.len() + 2);
        let mut st2 = st.clone();
        let _ = rf.forward(&mut st2, &cand[..2], k);
        let nxt = 44u32;
        let cr = rf.forward(&mut st2, &[nxt], k);
        let g = be.forward(&[item(1, &[nxt], prompt.len() + 2)]).unwrap();
        agree(&cr[0], &g[0], "decode after rollback");
        // loop_draft: drafts are proposed and deterministic; verify at K accepts what the target agrees with.
        let mut ctx = prompt.clone();
        ctx.extend([t0, 11]);
        let d = be.propose_draft(1, &ctx, 3).unwrap();
        assert_eq!(d.len(), 3, "draft length");
        let d2 = be.propose_draft(1, &ctx, 3).unwrap();
        assert_eq!(d, d2, "drafting is repeatable from the committed state");
    }
}
