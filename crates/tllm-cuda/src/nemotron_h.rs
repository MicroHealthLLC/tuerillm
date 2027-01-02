//! Nemotron-H (`nemotron_h` / `nemotron_h_moe`) CUDA backend, e.g. NVIDIA Nemotron-Cascade-3-30B-A3B.
//!
//! A hybrid stack where every layer is `x += mixer(rmsnorm(x))` with exactly one mixer:
//! Mamba-2 (`M`), grouped-query attention without positional encoding (`*`), a sigmoid-routed
//! squared-ReLU MoE with one shared expert (`E`), or a plain squared-ReLU MLP (`-`).
//!
//! Weights come from the llama.cpp-layout GGUF (`nemotron_h_moe`, every quant type) or the original
//! Hugging Face safetensors checkpoint (BF16, sharded; names mapped in [`hf_name`]). Dense and expert
//! weights run as `Q8_0` on the GPU (re-quantized at load when stored in another type or in BF16) so
//! the tuned `Q8_0` GEMV / W8A8 tensor-core / grouped-MoE kernels serve every shape:
//!
//! * dense projections / LM head: [`QuantWeight`] (`gemm_gguf`),
//! * routed experts: device top-k router (`moe_route_topk`) + [`GroupedMoe`] (decode) /
//!   `moe_prefill_w8a8` (prefill), activation = squared ReLU, no gate,
//! * attention: paged KV pool (attention layers only) + `paged_attn_decode` / `paged_attn_prefill`,
//! * Mamba-2: the `nemh_*` kernels in `tllm-kernels/src/kernels/nemh_k.rs` (conv + SiLU with state, SSD
//!   recurrence, gated group RMSNorm) over per-sequence recurrent state slabs; speculative verification
//!   snapshots the slab and `truncate_seq` restores it and replays the accepted prefix.
//!
//! Recurrent state cannot be rebuilt from a prefix-cache hit, so prefix caching is off (see commands.rs).

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::kv::SeqId;
use tllm_core::ops;
use tllm_core::safetensors::{Dtype, SafeTensorsBundle};
use tllm_gguf::{GgmlType, Gguf, Value};

use crate::moe::{GroupedMoe, MoeBufs, MoeShape};
use crate::paged_kv::{KvDtype, PagedKvPool};
use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::QuantWeight;
use crate::tp::{PinnedHostArena, TpEventBarrier, TpGroup};
use crate::unified_moe::{PinnedPlane, SlotTracker, TieredSlotPolicy, UnifiedI8Matrix, UnifiedMoeLayer};

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NhKind {
    Mamba,
    Attn,
    Moe,
    Mlp,
}

#[derive(Debug, Clone)]
pub struct NhConfig {
    pub hidden: usize,
    pub kinds: Vec<NhKind>,
    pub vocab: usize,
    pub eps: f32,
    pub max_context: usize,
    // Mamba-2
    pub m_heads: usize,
    pub m_head_dim: usize,
    pub n_state: usize,
    pub groups: usize,
    pub conv_k: usize,
    // attention
    pub n_q: usize,
    pub n_kv: usize,
    pub attn_hd: usize,
    // MoE / MLP
    pub n_exp: usize,
    pub top_k: usize,
    pub moe_ff: usize,
    pub shared_ff: usize,
    pub mlp_ff: usize,
    pub route_scale: f32,
    pub route_norm: bool,
}

const MAX_K: usize = 8;

impl NhConfig {
    pub fn n_layers(&self) -> usize {
        self.kinds.len()
    }
    pub fn d_inner(&self) -> usize {
        self.m_heads * self.m_head_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.groups * self.n_state
    }
    pub fn proj_dim(&self) -> usize {
        self.d_inner() + self.conv_dim() + self.m_heads
    }
    pub fn n_mamba(&self) -> usize {
        self.kinds.iter().filter(|k| **k == NhKind::Mamba).count()
    }
    pub fn n_attn(&self) -> usize {
        self.kinds.iter().filter(|k| **k == NhKind::Attn).count()
    }
    /// f32 conv-state floats of one Mamba layer of one sequence.
    pub fn conv_floats(&self) -> usize {
        self.conv_dim() * (self.conv_k - 1)
    }
    /// f32 SSM-state floats of one Mamba layer of one sequence.
    pub fn ssm_floats(&self) -> usize {
        self.m_heads * self.m_head_dim * self.n_state
    }
    /// 4-byte words the stored SSM state of one Mamba layer occupies (two f16 per word when the state is f16).
    pub fn ssm_words(&self) -> usize {
        if nh_ssm_f16() {
            self.ssm_floats() / 2
        } else {
            self.ssm_floats()
        }
    }
    /// 4-byte words of recurrent state of one sequence (all Mamba layers).
    pub fn state_floats(&self) -> usize {
        self.n_mamba() * (self.conv_floats() + self.ssm_words())
    }

    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.architecture().unwrap_or("");
        ensure!(matches!(arch, "nemotron_h" | "nemotron_h_moe"), "not a Nemotron-H GGUF (architecture {arch:?})");
        let u = |k: &str| g.arch_key(k).and_then(Value::as_u64);
        let f = |k: &str| g.arch_key(k).and_then(Value::as_f64);
        let n = u("block_count").context("missing block_count")? as usize;
        let hidden = u("embedding_length").context("missing embedding_length")? as usize;
        let arr = |k: &str| -> Vec<u64> {
            match g.arch_key(k) {
                Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
                Some(v) => vec![v.as_u64().unwrap_or(0); n],
                None => vec![0; n],
            }
        };
        let kv = arr("attention.head_count_kv");
        let ff = arr("feed_forward_length");
        let n_exp = u("expert_count").unwrap_or(0) as usize;
        let kinds: Vec<NhKind> = (0..n)
            .map(|i| {
                if kv.get(i).copied().unwrap_or(0) > 0 {
                    NhKind::Attn
                } else if ff.get(i).copied().unwrap_or(0) > 0 {
                    if n_exp > 0 {
                        NhKind::Moe
                    } else {
                        NhKind::Mlp
                    }
                } else {
                    NhKind::Mamba
                }
            })
            .collect();
        let n_kv = kv.iter().copied().find(|&x| x > 0).unwrap_or(0) as usize;
        let n_q = match g.arch_key("attention.head_count") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0).unwrap_or(0),
            Some(v) => v.as_u64().unwrap_or(0),
            None => 0,
        } as usize;
        let m_heads = u("ssm.time_step_rank").context("missing ssm.time_step_rank")? as usize;
        let d_inner = u("ssm.inner_size").context("missing ssm.inner_size")? as usize;
        let cfg = Self {
            hidden,
            kinds,
            vocab: u("vocab_size")
                .or_else(|| g.tensor("token_embd.weight").ok().and_then(|t| t.dims.get(1).copied()))
                .context("missing vocab_size")? as usize,
            eps: f("attention.layer_norm_rms_epsilon").or(f("attention.layer_norm_epsilon")).unwrap_or(1e-5) as f32,
            max_context: u("context_length").unwrap_or(8192) as usize,
            m_heads,
            m_head_dim: d_inner / m_heads.max(1),
            n_state: u("ssm.state_size").context("missing ssm.state_size")? as usize,
            groups: u("ssm.group_count").unwrap_or(1).max(1) as usize,
            conv_k: u("ssm.conv_kernel").unwrap_or(4) as usize,
            n_q,
            n_kv,
            attn_hd: u("attention.key_length").map(|v| v as usize).unwrap_or(hidden / n_q.max(1)),
            n_exp,
            top_k: u("expert_used_count").unwrap_or(0) as usize,
            moe_ff: u("expert_feed_forward_length").unwrap_or(0) as usize,
            shared_ff: u("expert_shared_feed_forward_length").unwrap_or(0) as usize,
            mlp_ff: ff.iter().copied().find(|&x| x > 0).unwrap_or(0) as usize,
            route_scale: f("expert_weights_scale").unwrap_or(1.0) as f32,
            route_norm: g.arch_key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(true),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From an HF `config.json` (`model_type = nemotron_h`; `hybrid_override_pattern` of `M E * -`).
    pub fn from_hf_json(c: &serde_json::Value) -> Result<Self> {
        ensure!(c.get("model_type").and_then(|v| v.as_str()) == Some("nemotron_h"), "not a nemotron_h config");
        let u = |k: &str| c.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let f = |k: &str| c.get(k).and_then(|v| v.as_f64());
        let pat =
            c.get("hybrid_override_pattern").and_then(|v| v.as_str()).context("missing hybrid_override_pattern")?;
        let kinds = pat
            .chars()
            .map(|ch| match ch {
                'M' => Ok(NhKind::Mamba),
                '*' => Ok(NhKind::Attn),
                'E' => Ok(NhKind::Moe),
                '-' => Ok(NhKind::Mlp),
                o => bail!("unknown hybrid_override_pattern layer {o:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden = u("hidden_size").context("hidden_size")?;
        let n_q = u("num_attention_heads").unwrap_or(0);
        let cfg = Self {
            hidden,
            kinds,
            vocab: u("vocab_size").context("vocab_size")?,
            eps: f("layer_norm_epsilon").unwrap_or(1e-5) as f32,
            max_context: u("max_position_embeddings").unwrap_or(8192),
            m_heads: u("mamba_num_heads").context("mamba_num_heads")?,
            m_head_dim: u("mamba_head_dim").context("mamba_head_dim")?,
            n_state: u("ssm_state_size").context("ssm_state_size")?,
            groups: u("n_groups").unwrap_or(1),
            conv_k: u("conv_kernel").unwrap_or(4),
            n_q,
            n_kv: u("num_key_value_heads").unwrap_or(n_q),
            attn_hd: u("head_dim").unwrap_or(hidden / n_q.max(1)),
            n_exp: u("n_routed_experts").unwrap_or(0),
            top_k: u("num_experts_per_tok").unwrap_or(0),
            moe_ff: u("moe_intermediate_size").unwrap_or(0),
            shared_ff: u("moe_shared_expert_intermediate_size").unwrap_or(0),
            mlp_ff: u("intermediate_size").unwrap_or(0),
            route_scale: f("routed_scaling_factor").unwrap_or(1.0) as f32,
            route_norm: c.get("norm_topk_prob").and_then(|v| v.as_bool()).unwrap_or(true),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.n_layers() > 0 && self.hidden > 0 && self.vocab > 0, "empty Nemotron-H config");
        ensure!(self.conv_k >= 2 && self.conv_k <= MAX_K, "ssm conv kernel {} unsupported", self.conv_k);
        ensure!(
            self.m_heads > 0 && self.groups > 0 && self.m_heads.is_multiple_of(self.groups),
            "mamba heads {} not divisible by groups {}",
            self.m_heads,
            self.groups
        );
        ensure!(self.m_head_dim <= 128, "mamba head_dim {} > 128", self.m_head_dim);
        ensure!(
            matches!(self.n_state, 16 | 32 | 64 | 128),
            "ssm state size {} must be 16, 32, 64 or 128",
            self.n_state
        );
        ensure!(self.d_inner().is_multiple_of(self.groups), "d_inner not divisible by groups");
        ensure!(
            self.d_inner().is_multiple_of(4) && (self.conv_dim() * (self.conv_k - 1)).is_multiple_of(4),
            "SSM kernels need 16-byte aligned rows (d_inner and conv state multiples of 4)"
        );
        if self.kinds.contains(&NhKind::Attn) {
            ensure!(self.n_q > 0 && self.n_kv > 0 && self.n_q.is_multiple_of(self.n_kv), "bad attention heads");
        }
        if self.kinds.contains(&NhKind::Moe) {
            ensure!(self.n_exp > 0 && self.top_k > 0 && self.top_k <= self.n_exp && self.top_k <= 32, "bad MoE config");
        }
        Ok(())
    }
}

/// Per-rank tensor-parallel / expert-parallel sharding geometry for [`NemotronHBackend`].
///
/// * Mamba-2: contiguous head-group sharding (`m_heads / world`, `groups / world`).
/// * Attention: Q heads sharded (`n_q / world`); KV heads sharded when `n_kv % world == 0`,
///   otherwise replicated (`1` KV head per rank, serving `world / n_kv` ranks).
/// * MoE: expert-parallel sharding (`n_exp / world` full experts per rank, keeping `Q8_0`/`Q5_0`
///   fragment layouts untouched and avoiding intermediate-dim splits); shared expert sharded
///   along `shared_ff` when divisible by `world` (otherwise run in full on rank 0 only).
/// * Dense MLP: intermediate-dim sharding (`mlp_ff / world`).
/// * Embeddings / norms / router / LM head: replicated (LM head only uploaded/executed on rank 0
///   when untied).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NhShard {
    pub rank: usize,
    pub world: usize,
    // Mamba-2
    pub m_head_start: usize,
    pub m_heads: usize,
    pub m_group_start: usize,
    pub groups: usize,
    pub d_inner_start: usize,
    pub d_inner: usize,
    pub bc_start: usize,
    pub bc_dim: usize,
    pub conv_dim: usize,
    pub proj_dim: usize,
    // Attention
    pub q_head_start: usize,
    pub n_q: usize,
    pub kv_head_start: usize,
    pub n_kv: usize,
    pub q_dim_start: usize,
    pub q_dim: usize,
    pub kv_dim_start: usize,
    pub kv_dim: usize,
    pub kv_replicated: bool,
    // MoE / MLP
    pub exp_start: usize,
    pub local_exp: usize,
    pub shared_ff_start: usize,
    pub shared_ff: usize,
    pub mlp_ff_start: usize,
    pub mlp_ff: usize,
}

impl NhShard {
    pub fn new(cfg: &NhConfig, rank: usize, world: usize) -> Result<Self> {
        ensure!(world >= 1 && rank < world, "invalid TP rank {rank} for world {world}");
        let has_mamba = cfg.kinds.contains(&NhKind::Mamba);
        let has_attn = cfg.kinds.contains(&NhKind::Attn);
        let has_moe = cfg.kinds.contains(&NhKind::Moe);
        let has_mlp = cfg.kinds.contains(&NhKind::Mlp);

        let (
            m_head_start,
            m_heads,
            m_group_start,
            groups,
            d_inner_start,
            d_inner,
            bc_start,
            bc_dim,
            conv_dim,
            proj_dim,
        ) = if has_mamba {
            ensure!(
                cfg.m_heads.is_multiple_of(world),
                "Nemotron-H TP{world}: mamba heads {} not divisible by {world}",
                cfg.m_heads
            );
            ensure!(
                cfg.groups.is_multiple_of(world),
                "Nemotron-H TP{world}: mamba groups {} not divisible by {world}",
                cfg.groups
            );
            let mh = cfg.m_heads / world;
            let gr = cfg.groups / world;
            let di = mh * cfg.m_head_dim;
            let bc = gr * cfg.n_state;
            let cd = di + 2 * bc;
            let pd = di + cd + mh;
            ensure!(
                di.is_multiple_of(4) && (cd * (cfg.conv_k - 1)).is_multiple_of(4),
                "Nemotron-H TP{world}: SSM shard rows not 16-byte aligned (d_inner={di}, conv_state={})",
                cd * (cfg.conv_k - 1)
            );
            (rank * mh, mh, rank * gr, gr, rank * di, di, rank * bc, bc, cd, pd)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };

        let (q_head_start, n_q, kv_head_start, n_kv, q_dim_start, q_dim, kv_dim_start, kv_dim, kv_replicated) =
            if has_attn {
                ensure!(
                    cfg.n_q.is_multiple_of(world),
                    "Nemotron-H TP{world}: attention Q heads {} not divisible by {world}",
                    cfg.n_q
                );
                ensure!(
                    cfg.n_kv.is_multiple_of(world) || world.is_multiple_of(cfg.n_kv),
                    "Nemotron-H TP{world}: attention KV heads {} neither divisible by nor divide {world}",
                    cfg.n_kv
                );
                let lq = cfg.n_q / world;
                let (kvs, lkv, rep) = if cfg.n_kv.is_multiple_of(world) {
                    let lkv = cfg.n_kv / world;
                    (rank * lkv, lkv, false)
                } else {
                    let factor = world / cfg.n_kv;
                    (rank / factor, 1, true)
                };
                (
                    rank * lq,
                    lq,
                    kvs,
                    lkv,
                    rank * lq * cfg.attn_hd,
                    lq * cfg.attn_hd,
                    kvs * cfg.attn_hd,
                    lkv * cfg.attn_hd,
                    rep,
                )
            } else {
                (0, 0, 0, 0, 0, 0, 0, 0, false)
            };

        let (exp_start, local_exp, shared_ff_start, shared_ff) = if has_moe {
            ensure!(
                cfg.n_exp.is_multiple_of(world),
                "Nemotron-H TP{world}: routed experts {} not divisible by {world}",
                cfg.n_exp
            );
            let le = cfg.n_exp / world;
            let (s0, sf) = if cfg.shared_ff == 0 {
                (0, 0)
            } else if cfg.shared_ff.is_multiple_of(world) {
                let lsf = cfg.shared_ff / world;
                (rank * lsf, lsf)
            } else if rank == 0 {
                (0, cfg.shared_ff)
            } else {
                (0, 0)
            };
            (rank * le, le, s0, sf)
        } else {
            (0, 0, 0, 0)
        };

        let (mlp_ff_start, mlp_ff) = if has_mlp {
            ensure!(
                cfg.mlp_ff.is_multiple_of(world),
                "Nemotron-H TP{world}: dense MLP width {} not divisible by {world}",
                cfg.mlp_ff
            );
            let lm = cfg.mlp_ff / world;
            (rank * lm, lm)
        } else {
            (0, 0)
        };

        Ok(Self {
            rank,
            world,
            m_head_start,
            m_heads,
            m_group_start,
            groups,
            d_inner_start,
            d_inner,
            bc_start,
            bc_dim,
            conv_dim,
            proj_dim,
            q_head_start,
            n_q,
            kv_head_start,
            n_kv,
            q_dim_start,
            q_dim,
            kv_dim_start,
            kv_dim,
            kv_replicated,
            exp_start,
            local_exp,
            shared_ff_start,
            shared_ff,
            mlp_ff_start,
            mlp_ff,
        })
    }

    pub fn conv_floats(&self, cfg: &NhConfig) -> usize {
        self.conv_dim * (cfg.conv_k - 1)
    }

    pub fn ssm_floats(&self, cfg: &NhConfig) -> usize {
        self.m_heads * cfg.m_head_dim * cfg.n_state
    }

    pub fn ssm_words(&self, cfg: &NhConfig) -> usize {
        let f = self.ssm_floats(cfg);
        if nh_ssm_f16() {
            f / 2
        } else {
            f
        }
    }

    pub fn state_floats(&self, cfg: &NhConfig) -> usize {
        cfg.n_mamba() * (self.conv_floats(cfg) + self.ssm_words(cfg))
    }

    /// Row ranges for `in_proj` (`[z | x | B | C | dt]`).
    fn mamba_in_proj_ranges(&self, cfg: &NhConfig) -> [(usize, usize); 5] {
        let di = cfg.d_inner();
        let gn = cfg.groups * cfg.n_state;
        let x0 = di;
        let b0 = 2 * di;
        let c0 = b0 + gn;
        let dt0 = c0 + gn;
        [
            (self.d_inner_start, self.d_inner_start + self.d_inner),
            (x0 + self.d_inner_start, x0 + self.d_inner_start + self.d_inner),
            (b0 + self.bc_start, b0 + self.bc_start + self.bc_dim),
            (c0 + self.bc_start, c0 + self.bc_start + self.bc_dim),
            (dt0 + self.m_head_start, dt0 + self.m_head_start + self.m_heads),
        ]
    }

    /// Row ranges for `conv_w` / `conv_b` (`[x | B | C]`).
    fn mamba_conv_ranges(&self, cfg: &NhConfig) -> [(usize, usize); 3] {
        let di = cfg.d_inner();
        let gn = cfg.groups * cfg.n_state;
        [
            (self.d_inner_start, self.d_inner_start + self.d_inner),
            (di + self.bc_start, di + self.bc_start + self.bc_dim),
            (di + gn + self.bc_start, di + gn + self.bc_start + self.bc_dim),
        ]
    }
}

/// Concatenate contiguous row ranges `[r0, r1)` from a 2-D weight `[n_out, n_in]` with zero re-quantization.
fn slice_rows(raw: &Raw2D<'_>, ranges: &[(usize, usize)]) -> Result<Raw2D<'static>> {
    let rb = raw.ty.bytes_for(raw.n_in as u64);
    let total_rows: usize = ranges.iter().map(|&(r0, r1)| r1 - r0).sum();
    let mut out = Vec::with_capacity(total_rows * rb);
    for &(r0, r1) in ranges {
        ensure!(r0 <= r1 && r1 <= raw.n_out, "slice_rows [{r0}..{r1}) out of bounds for n_out={}", raw.n_out);
        out.extend_from_slice(&raw.bytes[r0 * rb..r1 * rb]);
    }
    Ok(Raw2D { ty: raw.ty, bytes: Cow::Owned(out), n_in: raw.n_in, n_out: total_rows })
}

/// Slice columns `[c0, c1)` from a 2-D weight `[n_out, n_in]`.
/// Block-aligned `Q8_0` / `MXFP4` and element-exact `F32` / `F16` / `BF16` slice raw bytes directly;
/// any other type or unaligned range dequantizes to `F32` before slicing.
fn slice_cols(raw: &Raw2D<'_>, c0: usize, c1: usize) -> Result<Raw2D<'static>> {
    ensure!(c0 <= c1 && c1 <= raw.n_in, "slice_cols [{c0}..{c1}) out of bounds for n_in={}", raw.n_in);
    let new_in = c1 - c0;
    if c0 == 0 && c1 == raw.n_in {
        return Ok(Raw2D {
            ty: raw.ty,
            bytes: Cow::Owned(raw.bytes.as_ref().to_vec()),
            n_in: raw.n_in,
            n_out: raw.n_out,
        });
    }
    let rb = raw.ty.bytes_for(raw.n_in as u64);
    // Exact byte-slice fast paths (zero dequant/requant loss).
    let block_copy: Option<(usize, usize, usize)> = match raw.ty {
        GgmlType::Q5_0 if c0.is_multiple_of(32) && new_in.is_multiple_of(32) => {
            Some((c0 / 32 * 22, c1 / 32 * 22, new_in / 32 * 22))
        }
        GgmlType::Q8_0 if c0.is_multiple_of(32) && new_in.is_multiple_of(32) => {
            Some((c0 / 32 * 34, c1 / 32 * 34, new_in / 32 * 34))
        }
        GgmlType::MXFP4 if c0.is_multiple_of(32) && new_in.is_multiple_of(32) => {
            Some((c0 / 32 * 17, c1 / 32 * 17, new_in / 32 * 17))
        }
        GgmlType::F32 => Some((c0 * 4, c1 * 4, new_in * 4)),
        GgmlType::F16 | GgmlType::BF16 => Some((c0 * 2, c1 * 2, new_in * 2)),
        _ => None,
    };
    if let Some((b0, b1, new_rb)) = block_copy {
        let mut out = Vec::with_capacity(raw.n_out * new_rb);
        for r in 0..raw.n_out {
            let row = &raw.bytes[r * rb..(r + 1) * rb];
            out.extend_from_slice(&row[b0..b1]);
        }
        return Ok(Raw2D { ty: raw.ty, bytes: Cow::Owned(out), n_in: new_in, n_out: raw.n_out });
    }
    // General fallback: dequantize each row to f32 and slice `[c0..c1]`.
    let mut row = vec![0.0f32; raw.n_in];
    let mut out = Vec::with_capacity(raw.n_out * new_in * 4);
    for r in 0..raw.n_out {
        ops::dequant_gguf_row(raw.ty, &raw.bytes[r * rb..(r + 1) * rb], &mut row)?;
        for &v in &row[c0..c1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(Raw2D { ty: GgmlType::F32, bytes: Cow::Owned(out), n_in: new_in, n_out: raw.n_out })
}

fn slice_vec(v: &[f32], stride: usize, ranges: &[(usize, usize)]) -> Vec<f32> {
    let total: usize = ranges.iter().map(|&(a, b)| (b - a) * stride).sum();
    let mut out = Vec::with_capacity(total);
    for &(a, b) in ranges {
        out.extend_from_slice(&v[a * stride..b * stride]);
    }
    out
}

/// Disjoint mutable-slice view so rank `gi` of `TpGroup::parallel_for` borrows `&mut slice[gi]`.
struct DisjointMut<'a, T> {
    ptr: *mut T,
    len: usize,
    _lt: std::marker::PhantomData<&'a mut [T]>,
}
// SAFETY: each concurrent worker rank accesses a distinct index `gi < len`.
unsafe impl<T: Send> Sync for DisjointMut<'_, T> {}
unsafe impl<T: Send> Send for DisjointMut<'_, T> {}
impl<'a, T> DisjointMut<'a, T> {
    fn new(slice: &'a mut [T]) -> Self {
        Self { ptr: slice.as_mut_ptr(), len: slice.len(), _lt: std::marker::PhantomData }
    }
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, idx: usize) -> &mut T {
        debug_assert!(idx < self.len);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        unsafe { &mut *self.ptr.add(idx) }
    }
}

/// Per-GPU all-reduce partial buffer shared across TP worker threads (reused for every mixer output).
struct SyncCell(std::cell::UnsafeCell<CudaSlice<f32>>);
// SAFETY: concurrent access is disjoint-by-index for writes and barrier-guarded for reads in `all_reduce_nh`.
unsafe impl Sync for SyncCell {}
unsafe impl Send for SyncCell {}
impl SyncCell {
    fn new(s: CudaSlice<f32>) -> Self {
        SyncCell(std::cell::UnsafeCell::new(s))
    }
    fn get(&self) -> *mut CudaSlice<f32> {
        self.0.get()
    }
}

/// In-place TP sum all-reduce on `cells[g][0..len]` using `TpEventBarrier`'s existing transports
/// (`p2p_ring` / `host_ar` / `ll` / `push_p2p` / `shm` + `CUevent` P2P fallback).
#[allow(clippy::too_many_arguments)]
fn all_reduce_nh(
    g: usize,
    w: usize,
    k: &Kernels,
    s: &Arc<CudaStream>,
    events: &TpEventBarrier,
    cells: &[SyncCell],
    acc: &mut CudaSlice<f32>,
    recv: &mut CudaSlice<f32>,
    len: u32,
    barrier: &std::sync::Barrier,
    in_graph: bool,
) -> Result<()> {
    if w <= 1 || len == 0 {
        return Ok(());
    }
    if in_graph {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        let own = unsafe { &mut *cells[g].get() };
        return events
            .all_reduce_gpu_spin(g, w, k, own, len)
            .ok_or_else(|| anyhow::anyhow!("Nemotron-H TP decode graph needs spin all-reduce transport"))?;
    }
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        let own = unsafe { &mut *cells[g].get() };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        let peer = |p: usize| -> &CudaSlice<f32> { unsafe { &*cells[p].get() } };
        if let Some(res) = events.all_reduce_seg(g, w, k, s, own, &peer, recv, len, barrier) {
            return res;
        }
        if let Some(res) = events.all_reduce_gpu_spin(g, w, k, own, len) {
            return res;
        }
        if let Some(res) = events.all_reduce_shm_coop(g, w, k, s, own, len, barrier) {
            return res;
        }
    }
    let n = len as usize;
    events.record_ready_stream(g, s)?;
    barrier.wait();
    events.wait_all_ready_stream(g, s)?;
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        let own = unsafe { &*cells[g].get() };
        s.memcpy_dtod(&own.slice(0..n), &mut acc.slice_mut(0..n))?;
    }
    for p in 0..w {
        if p == g {
            continue;
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        let peer = unsafe { &*cells[p].get() };
        s.memcpy_dtod(&peer.slice(0..n), &mut recv.slice_mut(0..n))?;
        k.add_assign(acc, recv, len)?;
    }
    events.record_done_stream(g, s)?;
    barrier.wait();
    events.wait_all_done_stream(g, s)?;
    {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
        let own = unsafe { &mut *cells[g].get() };
        s.memcpy_dtod(&acc.slice(0..n), &mut own.slice_mut(0..n))?;
    }
    Ok(())
}

/// `TLLM_NH_PROFILE=1`: synchronize after every layer and print the per-kind time of small batches.
fn nh_profile() -> bool {
    nh_profile_level() > 0
}

/// 1 = per-kind totals for decode-sized batches, 2 = also prefill batches plus per-op totals.
fn nh_profile_level() -> u32 {
    static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NH_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

type OpMap = std::collections::BTreeMap<&'static str, f64>;

thread_local! {
    static OP_MS: RefCell<OpMap> = const { RefCell::new(OpMap::new()) };
    static OP_T: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
}

impl NhRank {
    /// Profiling lap: synchronize and charge the time since the previous lap to `name`.
    fn lap(&self, name: &'static str) {
        if nh_profile_level() < 2 || self.rank != 0 {
            return;
        }
        let _ = self.s.synchronize();
        let now = std::time::Instant::now();
        if let Some(t) = OP_T.get() {
            OP_MS.with(|m| *m.borrow_mut().entry(name).or_default() += t.elapsed().as_secs_f64() * 1e3);
        }
        OP_T.set(Some(now));
    }
}

/// Sequences the recurrent-state reservation is sized for (`TLLM_NH_MAX_SEQS`, default 64).
pub fn default_max_seqs() -> usize {
    std::env::var("TLLM_NH_MAX_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(64)
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

/// Entry points of the Nemotron-H Mamba-2 kernels, resolved from the common PTX module.
pub struct NhKernels {
    s: Arc<CudaStream>,
    conv: CudaFunction,
    conv_state: CudaFunction,
    conv_state_ring: CudaFunction,
    conv_silu_state_m1: Option<CudaFunction>,
    ssm: CudaFunction,
    ssm_ring: CudaFunction,
    ssm_m1: Option<CudaFunction>,
    chunk_state: CudaFunction,
    chunk_combine: CudaFunction,
    chunk_scan: CudaFunction,
    /// Tensor-core SSD chunk kernels (sm_80+ PTX; `head_dim = 64`, `n_state = 128`, chunks of <= 64 tokens).
    ssd_state: Option<CudaFunction>,
    ssd_scan: Option<CudaFunction>,
    gate_norm: CudaFunction,
    gate_norm_q8: Option<CudaFunction>,
}

/// Max speculative verify length backed by the per-token Mamba-2 snapshot ring (covers `K=1..=7` drafts).
const NH_SNAP_RING_MAX_K: usize = 8;

/// Dynamic shared memory of `nemh_ssd_state_tc` / `nemh_ssd_scan_tc`.
const SSD_STATE_SMEM: u32 = (64 * 72 + 64 * 136 + 3 * 64 + 1) * 4;
const SSD_SCAN_SMEM: u32 = (64 * 132 * 2 + 64 * 72 + 3 * 64 + 1) * 4;

/// SSM recurrent state storage (`TLLM_NH_SSM_STATE=f16|f32`, default `f16` per Wave 11E A/B:
/// +7.1% B=1, +12.1% B=5, +1.3% B=32 on Cascade-3 EP2; halves decode state traffic like vLLM
/// `mamba_ssm_cache_dtype`, while the recurrence itself always runs in f32).
fn nh_ssm_f16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NH_SSM_STATE").is_ok_and(|v| v == "f32"))
}

/// `TLLM_NH_SSD=scalar` keeps the scalar chunk kernels.
fn nh_ssd_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NH_SSD").is_ok_and(|v| v == "scalar"))
}

/// Tokens per SSD chunk of long rows (`TLLM_NH_CHUNK`, default 64) and the row length above which the
/// chunked three-phase scan replaces the sequential recurrence.
fn nh_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TLLM_NH_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(64).max(8))
}
/// Rows longer than this take the chunked scan (`TLLM_NH_SEQ_SSM_MAX`, default 32).
fn seq_ssm_max() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TLLM_NH_SEQ_SSM_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

fn ssd_attr(f: CudaFunction, bytes: u32) -> Option<CudaFunction> {
    f.set_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        bytes as i32,
    )
    .ok()?;
    Some(f)
}

impl NhKernels {
    pub fn load(s: &Arc<CudaStream>) -> Result<Self> {
        let module = s.context().load_module(Ptx::from_src(KERNELS_PTX)).context("JIT-load common-ops PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with \
                     `crates/tllm-kernels/build-ptx.sh` (the Nemotron-H kernels live in tllm-kernels/src/kernels/nemh_k.rs)"
                )
            })
        };
        let m80 = if s.context().compute_capability().map(|c| c.0).unwrap_or(0) >= 8 {
            s.context().load_module(Ptx::from_src(crate::ptx::KERNELS_PTX_SM80)).ok()
        } else {
            None
        };
        Ok(Self {
            s: s.clone(),
            conv: f("nemh_conv_silu_f32")?,
            conv_state: f("nemh_conv_state_f32")?,
            conv_state_ring: f("nemh_conv_state_ring_f32")?,
            conv_silu_state_m1: module.load_function("nemh_conv_silu_state_m1_f32").ok(),
            ssm: f(if nh_ssm_f16() { "nemh_ssm_f16" } else { "nemh_ssm_f32" })?,
            ssm_ring: f(if nh_ssm_f16() { "nemh_ssm_ring_f16" } else { "nemh_ssm_ring_f32" })?,
            ssm_m1: module.load_function(if nh_ssm_f16() { "nemh_ssm_m1_f16" } else { "nemh_ssm_m1_f32" }).ok(),
            chunk_state: f("nemh_ssm_chunk_state_f32")?,
            chunk_combine: f(if nh_ssm_f16() { "nemh_ssm_chunk_combine_f16" } else { "nemh_ssm_chunk_combine_f32" })?,
            chunk_scan: f("nemh_ssm_chunk_scan_f32")?,
            ssd_state: m80
                .as_ref()
                .and_then(|m| m.load_function("nemh_ssd_state_tc").ok())
                .and_then(|f| ssd_attr(f, SSD_STATE_SMEM)),
            ssd_scan: m80
                .as_ref()
                .and_then(|m| m.load_function("nemh_ssd_scan_tc").ok())
                .and_then(|f| ssd_attr(f, SSD_SCAN_SMEM)),
            gate_norm: f("nemh_gate_norm_f32")?,
            gate_norm_q8: module.load_function("nemh_gate_norm_quant_q8_f32").ok(),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Weight sources
// ---------------------------------------------------------------------------------------------

/// Which logical tensor of a layer.
#[derive(Clone, Copy, Debug)]
enum K {
    Norm,
    SsmIn,
    ConvW,
    ConvB,
    DtBias,
    A,
    D,
    SsmNorm,
    SsmOut,
    Q,
    Kk,
    V,
    O,
    Router,
    RouterBias,
    UpSh,
    DownSh,
    Up,
    Down,
}

/// llama.cpp GGUF tensor name.
fn gguf_name(i: usize, k: K) -> String {
    let s = match k {
        K::Norm => "attn_norm.weight",
        K::SsmIn => "ssm_in.weight",
        K::ConvW => "ssm_conv1d.weight",
        K::ConvB => "ssm_conv1d.bias",
        K::DtBias => "ssm_dt.bias",
        K::A => "ssm_a",
        K::D => "ssm_d",
        K::SsmNorm => "ssm_norm.weight",
        K::SsmOut => "ssm_out.weight",
        K::Q => "attn_q.weight",
        K::Kk => "attn_k.weight",
        K::V => "attn_v.weight",
        K::O => "attn_output.weight",
        K::Router => "ffn_gate_inp.weight",
        K::RouterBias => "exp_probs_b.bias",
        K::UpSh => "ffn_up_shexp.weight",
        K::DownSh => "ffn_down_shexp.weight",
        K::Up => "ffn_up.weight",
        K::Down => "ffn_down.weight",
    };
    format!("blk.{i}.{s}")
}

/// Hugging Face `NemotronHForCausalLM` tensor name.
fn hf_name(i: usize, k: K) -> String {
    let s = match k {
        K::Norm => "norm.weight",
        K::SsmIn => "mixer.in_proj.weight",
        K::ConvW => "mixer.conv1d.weight",
        K::ConvB => "mixer.conv1d.bias",
        K::DtBias => "mixer.dt_bias",
        K::A => "mixer.A_log",
        K::D => "mixer.D",
        K::SsmNorm => "mixer.norm.weight",
        K::SsmOut => "mixer.out_proj.weight",
        K::Q => "mixer.q_proj.weight",
        K::Kk => "mixer.k_proj.weight",
        K::V => "mixer.v_proj.weight",
        K::O => "mixer.o_proj.weight",
        K::Router => "mixer.gate.weight",
        K::RouterBias => "mixer.gate.e_score_correction_bias",
        K::UpSh => "mixer.shared_experts.up_proj.weight",
        K::DownSh => "mixer.shared_experts.down_proj.weight",
        K::Up => "mixer.up_proj.weight",
        K::Down => "mixer.down_proj.weight",
    };
    format!("backbone.layers.{i}.{s}")
}

/// A 2-D weight as stored: `[n_out, n_in]` row-major in `ty`.
pub(crate) struct Raw2D<'a> {
    pub(crate) ty: GgmlType,
    pub(crate) bytes: Cow<'a, [u8]>,
    pub(crate) n_in: usize,
    pub(crate) n_out: usize,
}

pub(crate) enum Src {
    Gguf(Gguf),
    Hf(SafeTensorsBundle),
}

impl Src {
    pub(crate) fn is_hf(&self) -> bool {
        matches!(self, Src::Hf(_))
    }

    fn name(&self, i: usize, k: K) -> String {
        if self.is_hf() {
            hf_name(i, k)
        } else {
            gguf_name(i, k)
        }
    }

    fn global(&self, what: &str) -> String {
        match (self.is_hf(), what) {
            (true, "embd") => "backbone.embeddings.weight",
            (true, "norm") => "backbone.norm_f.weight",
            (true, "out") => "lm_head.weight",
            (false, "embd") => "token_embd.weight",
            (false, "norm") => "output_norm.weight",
            (false, "out") => "output.weight",
            _ => unreachable!(),
        }
        .to_string()
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        match self {
            Src::Gguf(g) => g.has_tensor(name),
            Src::Hf(b) => b.contains(name),
        }
    }

    /// A 1-D (or any) tensor as host f32.
    pub(crate) fn vec_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self {
            Src::Gguf(g) => {
                let t = g.tensor(name)?;
                let n: usize = t.dims.iter().product::<u64>() as usize;
                let mut host = vec![0.0f32; n];
                ops::dequant_gguf_row(t.ty, g.tensor_bytes(t)?, &mut host)
                    .with_context(|| format!("{name}: expected a float vector, got {:?}", t.ty))?;
                Ok(host)
            }
            Src::Hf(b) => Ok(b.tensor_f32(name)?.1),
        }
    }

    pub(crate) fn raw2d(&self, name: &str) -> Result<Raw2D<'_>> {
        match self {
            Src::Gguf(g) => {
                let t = g.tensor(name)?;
                ensure!(
                    t.dims.len() >= 2 && t.dims[2..].iter().all(|&d| d == 1),
                    "{name}: expected 2-D, got {:?}",
                    t.dims
                );
                Ok(Raw2D {
                    ty: t.ty,
                    bytes: Cow::Borrowed(g.tensor_bytes(t)?),
                    n_in: t.dims[0] as usize,
                    n_out: t.dims[1] as usize,
                })
            }
            Src::Hf(b) => {
                // Quantized HF checkpoints (FP8 / INT8 / GPTQ / AWQ / compressed-tensors / NVFP4 / MXFP4): shared loader.
                if let Some(prefix) = name.strip_suffix(".weight") {
                    if let Some(hw) = tllm_core::hfquant::HfQuant::default().load_linear(b, prefix)? {
                        let hw = hw.without_out_scale()?;
                        return Ok(Raw2D { ty: hw.ty, bytes: Cow::Owned(hw.bytes), n_in: hw.n_in, n_out: hw.n_out });
                    }
                }
                let tv = b.tensor(name)?;
                ensure!(tv.shape.len() == 2, "{name}: expected 2-D, got {:?}", tv.shape);
                let ty = match tv.dtype {
                    Dtype::BF16 => GgmlType::BF16,
                    Dtype::F16 => GgmlType::F16,
                    Dtype::F32 => GgmlType::F32,
                    d => bail!("{name}: unsupported safetensors dtype {d:?}"),
                };
                Ok(Raw2D { ty, bytes: Cow::Borrowed(tv.data), n_in: tv.shape[1], n_out: tv.shape[0] })
            }
        }
    }

    /// Expert `e` of the `up` / `down` projection of MoE layer `i`.
    fn expert(&self, i: usize, up: bool, e: usize) -> Result<Raw2D<'_>> {
        match self {
            Src::Gguf(g) => {
                let name = format!("blk.{i}.ffn_{}_exps.weight", if up { "up" } else { "down" });
                let t = g.tensor(&name)?;
                ensure!(
                    t.dims.len() >= 3 && t.dims[3..].iter().all(|&d| d == 1),
                    "{name}: expected 3-D expert tensor, got {:?}",
                    t.dims
                );
                let (n_in, n_out, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
                ensure!(e < n_exp, "{name}: expert {e} >= {n_exp}");
                let raw = g.tensor_bytes(t)?;
                let per = t.ty.bytes_for((n_in * n_out) as u64);
                ensure!(raw.len() == per * n_exp, "{name}: byte size {} != {per} * {n_exp}", raw.len());
                Ok(Raw2D { ty: t.ty, bytes: Cow::Borrowed(&raw[e * per..(e + 1) * per]), n_in, n_out })
            }
            Src::Hf(_) => self.raw2d(&format!(
                "backbone.layers.{i}.mixer.experts.{e}.{}_proj.weight",
                if up { "up" } else { "down" }
            )),
        }
    }
}

/// MXFP4 (OCP E8M0 scale + 32 x E2M1, ggml layout) of one row of f32 values; the block scale is the
/// better (lower squared error) of the two power-of-two candidates around `amax / 6`.
fn quantize_mxfp4(row: &[f32], out: &mut Vec<u8>) {
    for blk in row.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let base = if amax > 0.0 { (amax / 6.0).log2().ceil() as i32 } else { 0 };
        let mut best = (f32::INFINITY, 127u8, [0u8; 32]);
        for e in [base - 1, base] {
            let eb = (e + 127).clamp(1, 254) as u8;
            let d = ops::e8m0_to_f32(eb);
            let mut codes = [0u8; 32];
            let mut err = 0f32;
            for (j, &v) in blk.iter().enumerate() {
                let x = (v / d).abs();
                let (mut bi, mut be) = (0usize, f32::INFINITY);
                for (k, &c) in ops::MXFP4_VALUES[..8].iter().enumerate() {
                    let ee = (x - c).abs();
                    if ee < be {
                        be = ee;
                        bi = k;
                    }
                }
                codes[j] = bi as u8 | if v < 0.0 { 8 } else { 0 };
                let rec = ops::MXFP4_VALUES[bi] * d;
                err += (v.abs() - rec) * (v.abs() - rec);
            }
            if err < best.0 {
                best = (err, eb, codes);
            }
        }
        out.push(best.1);
        for j in 0..16 {
            out.push(best.2[j] | (best.2[j + 16] << 4));
        }
    }
}

/// `Q8_0` (or MXFP4 when `mx`) bytes of `raw` (borrowed when already `Q8_0`), converted on all cores.
pub(crate) fn to_q8_0<'a>(raw: &'a Raw2D<'a>, mx: bool) -> Result<Cow<'a, [u8]>> {
    if raw.ty == GgmlType::Q8_0 && !mx {
        return Ok(Cow::Borrowed(&raw.bytes));
    }
    ensure!(raw.n_in.is_multiple_of(32), "cannot re-quantize n_in {} (not a multiple of 32)", raw.n_in);
    let row_src = raw.ty.bytes_for(raw.n_in as u64);
    ensure!(raw.bytes.len() >= row_src * raw.n_out, "short tensor data for {:?}", raw.ty);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(raw.n_out.max(1));
    let per = raw.n_out.div_ceil(threads);
    let parts: Vec<Result<Vec<u8>>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                sc.spawn(move || -> Result<Vec<u8>> {
                    let (r0, r1) = ((t * per).min(raw.n_out), ((t + 1) * per).min(raw.n_out));
                    let mut row = vec![0.0f32; raw.n_in];
                    let mut out = Vec::with_capacity((r1 - r0) * raw.n_in / 32 * 34);
                    let _ = mx;
                    for r in r0..r1 {
                        ops::dequant_gguf_row(raw.ty, &raw.bytes[r * row_src..(r + 1) * row_src], &mut row)?;
                        if mx {
                            quantize_mxfp4(&row, &mut out);
                        } else {
                            ops::quantize_q8_0(&row, &mut out);
                        }
                    }
                    Ok(out)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("requant thread panicked")).collect()
    });
    let mut all = Vec::with_capacity(raw.n_out * raw.n_in / 32 * if mx { 17 } else { 34 });
    for p in parts {
        all.extend_from_slice(&p?);
    }
    Ok(Cow::Owned(all))
}

/// Pad (kernels read whole blocks / vector loads past the last row).
const PAD: usize = 4096;

pub(crate) fn upload_bytes(s: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u8>> {
    let mut dev = s.alloc_zeros::<u8>(bytes.len() + PAD)?;
    s.memcpy_htod(bytes, &mut dev.slice_mut(0..bytes.len()))?;
    Ok(dev)
}

/// Upload a dense weight: `Q8_0` when `n_in` allows it (the tuned path), else its native type.
pub(crate) fn upload_weight(s: &Arc<CudaStream>, raw: &Raw2D<'_>, keep_native: bool, mx: bool) -> Result<QuantWeight> {
    if keep_native || !raw.n_in.is_multiple_of(32) {
        let (ty, bytes): (GgmlType, Cow<[u8]>) = if raw.ty.has_gpu_kernel() {
            (raw.ty, Cow::Borrowed(&raw.bytes))
        } else {
            if raw.n_in.is_multiple_of(32) {
                // No GPU kernel for this type: Q8_0 (never F32/BF16) keeps VRAM at ~8.5 bits/weight.
                let q = crate::quant::requant_to_q8_0(raw.ty, &raw.bytes, raw.n_in, raw.n_out)?;
                return Ok(QuantWeight {
                    bytes: upload_bytes(s, &q)?,
                    ty: GgmlType::Q8_0,
                    n_in: raw.n_in,
                    n_out: raw.n_out,
                    out_scale: 1.0,
                    w4: None,
                    w8: None,
                    cu8: None,
                    i8tc: None,
                });
            }
            // No GPU kernel and a width Q8_0 cannot take: expand to F32.
            let mut f = vec![0.0f32; raw.n_in * raw.n_out];
            let rb = raw.ty.bytes_for(raw.n_in as u64);
            for r in 0..raw.n_out {
                ops::dequant_gguf_row(
                    raw.ty,
                    &raw.bytes[r * rb..(r + 1) * rb],
                    &mut f[r * raw.n_in..(r + 1) * raw.n_in],
                )?;
            }
            (GgmlType::F32, Cow::Owned(f.iter().flat_map(|v| v.to_le_bytes()).collect()))
        };
        return Ok(QuantWeight {
            bytes: upload_bytes(s, &bytes)?,
            ty,
            n_in: raw.n_in,
            n_out: raw.n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        });
    }
    let q = to_q8_0(raw, mx)?;
    let ty = if mx { GgmlType::MXFP4 } else { GgmlType::Q8_0 };
    Ok(QuantWeight {
        bytes: upload_bytes(s, &q)?,
        ty,
        n_in: raw.n_in,
        n_out: raw.n_out,
        out_scale: 1.0,
        w4: None,
        w8: None,
        cu8: None,
        i8tc: None,
    })
}

/// Widest dense projection input the fragment kernels take (sizes the shared activation scratch).
const DENSE_MAX_K: usize = 8192;

/// [`upload_weight`] for a dense projection; when `keep_q5_0` is set, native `Q5_0` weights are
/// uploaded verbatim so `CanonicalLinear` repacks them directly into `I8tcKind::Q5_0` (22 B vs 34 B
/// per 32 elems, zero re-quantization loss). `Q8_0` results also get a fragment-layout copy
/// registered in `frag` (keyed by the plain weight's device address) when `want_frag`.
fn upload_dense(
    s: &Arc<CudaStream>,
    raw: &Raw2D<'_>,
    mx: bool,
    want_frag: bool,
    keep_q5_0: bool,
    frag: &RefCell<HashMap<u64, FragDense>>,
) -> Result<QuantWeight> {
    let native_q5 = keep_q5_0 && !mx && raw.ty == GgmlType::Q5_0 && raw.n_in.is_multiple_of(32);
    let w = upload_weight(s, raw, native_q5, mx)?;
    if want_frag
        && w.ty == GgmlType::Q8_0
        && w.n_in.is_multiple_of(32)
        && w.n_out.is_multiple_of(32)
        && w.n_in <= DENSE_MAX_K
    {
        let q = to_q8_0(raw, false)?;
        let f = crate::moe::repack_q8_frag(&q, w.n_out, w.n_in);
        let bytes = upload_bytes(s, &f)?;
        let ptr = s.clone_htod(&[bytes.device_ptr(s).0])?;
        frag.borrow_mut().insert(w.bytes.device_ptr(s).0, FragDense { _bytes: bytes, ptr });
    }
    Ok(w)
}

/// One MoE projection of every expert: a single slab of `Q8_0` / `Q5_0` / `MXFP4` rows plus the device pointer table.
struct Bank {
    _bytes: CudaSlice<u8>,
    ptrs: CudaSlice<u64>,
    ty: GgmlType,
    /// Fragment-ordered `Q8_0` (`moe::repack_q8_frag`) for the tensor-core grouped kernels.
    frag: bool,
}

struct I8BankPlan {
    raw_ty: GgmlType,
    repack_ty: GgmlType,
    n_in: usize,
    n_out: usize,
    est_bytes: usize,
    stage_bytes: usize,
}

fn i8_bank_plan(
    src: &Src,
    layer: usize,
    up: bool,
    exp_start: usize,
    exp_cnt: usize,
    frag: bool,
) -> Result<Option<I8BankPlan>> {
    if exp_cnt == 0 {
        return Ok(None);
    }
    let raw = src.expert(layer, up, exp_start)?;
    if raw.n_in == 0 || raw.n_out == 0 {
        return Ok(None);
    }
    let repack_ty = if crate::w4_marlin::W4MarlinKernels::supports_i8_moe(raw.ty, raw.n_in) {
        raw.ty
    } else if !(raw.ty == GgmlType::Q5_0 && frag && nh_q5_native())
        && raw.n_in.is_multiple_of(32)
        && crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q8_0, raw.n_in)
    {
        GgmlType::Q8_0
    } else {
        return Ok(None);
    };
    let per_i8 = crate::w4_marlin::W4MarlinKernels::i8tc_bytes(repack_ty, raw.n_in, raw.n_out);
    let stage_payload =
        if repack_ty == raw.ty { raw.bytes.len() } else { GgmlType::Q8_0.bytes_for((raw.n_in * raw.n_out) as u64) };
    Ok(Some(I8BankPlan {
        raw_ty: raw.ty,
        repack_ty,
        n_in: raw.n_in,
        n_out: raw.n_out,
        est_bytes: per_i8.saturating_mul(exp_cnt),
        stage_bytes: stage_payload.saturating_add(PAD),
    }))
}

/// Exact VRAM bytes allocated by [`load_bank`] for one expert projection bank.
fn estimate_raw_bank_bytes(
    src: &Src,
    layer: usize,
    up: bool,
    exp_start: usize,
    exp_cnt: usize,
    mx: bool,
    frag: bool,
) -> Result<u64> {
    if exp_cnt == 0 {
        return Ok(0);
    }
    let raw = src.expert(layer, up, exp_start)?;
    let native_q5 = frag && !mx && raw.ty == GgmlType::Q5_0 && nh_q5_native();
    let per = if mx {
        GgmlType::MXFP4.bytes_for((raw.n_in * raw.n_out) as u64)
    } else if native_q5 {
        raw.bytes.len()
    } else {
        GgmlType::Q8_0.bytes_for((raw.n_in * raw.n_out) as u64)
    };
    Ok((per.saturating_mul(exp_cnt).saturating_add(PAD)) as u64
        + (exp_cnt.saturating_mul(std::mem::size_of::<u64>())) as u64)
}

/// Repack experts `[exp_start, exp_start + exp_cnt)` of one MoE projection directly into a
/// single-copy GPU-resident [`UnifiedI8Matrix`]. Peak temporary VRAM is bounded to one raw expert.
#[allow(clippy::too_many_arguments)]
fn load_resident_i8_matrix(
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    src: &Src,
    layer: usize,
    up: bool,
    exp_start: usize,
    exp_cnt: usize,
    n_exp_total: usize,
    plan: &I8BankPlan,
    stage: &mut CudaSlice<u8>,
) -> Result<UnifiedI8Matrix> {
    ensure!(stage.len() >= plan.stage_bytes, "expert staging buffer overflow");
    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut weights = Vec::with_capacity(exp_cnt);
    let mut global_indices = Vec::with_capacity(exp_cnt);
    for e in exp_start..exp_start + exp_cnt {
        let raw = src.expert(layer, up, e)?;
        ensure!(
            raw.ty == plan.raw_ty && raw.n_in == plan.n_in && raw.n_out == plan.n_out,
            "expert {e} of layer {layer} has a different type or shape"
        );
        let bytes: Cow<[u8]> = if plan.repack_ty == raw.ty { Cow::Borrowed(&raw.bytes) } else { to_q8_0(&raw, false)? };
        ensure!(bytes.len() + PAD <= stage.len(), "expert staging buffer overflow");
        s.memcpy_htod(&bytes[..], &mut stage.slice_mut(0..bytes.len()))?;
        let w = w4k.repack_i8tc(s, stage, plan.repack_ty, plan.n_in, plan.n_out)?;
        kind = w.kind;
        weights.push(w);
        global_indices.push(e);
    }
    s.synchronize()?;
    UnifiedI8Matrix::from_resident(s, kind, plan.n_in, plan.n_out, n_exp_total, weights, &global_indices)
}

/// Repack experts `[exp_start, exp_start + exp_cnt)` expert-by-expert directly into sharded
/// page-locked host `(p0, p1, p2)` planes (`exp_cnt * b{0,1,2}` bytes, zero duplicate copy) wrapped
/// in [`UnifiedI8Matrix::from_tiered_pinned_sharded`].
/// Peak VRAM is bounded to one expert (`stage` + one `I8tcWeight`).
#[allow(clippy::too_many_arguments)]
fn load_tiered_i8_matrix(
    ctx: &Arc<cudarc::driver::CudaContext>,
    s: &Arc<CudaStream>,
    w4k: &crate::w4_marlin::W4MarlinKernels,
    src: &Src,
    layer: usize,
    up: bool,
    exp_start: usize,
    exp_cnt: usize,
    n_exp_total: usize,
    n_slots: usize,
    plan: &I8BankPlan,
    stage: &mut CudaSlice<u8>,
) -> Result<UnifiedI8Matrix> {
    ensure!(stage.len() >= plan.stage_bytes, "expert staging buffer overflow");
    ensure!(
        exp_cnt > 0 && exp_start + exp_cnt <= n_exp_total,
        "layer {layer}: bad expert range {exp_start}..{} of {n_exp_total}",
        exp_start + exp_cnt
    );
    let mut kind = crate::w4_marlin::I8tcKind::Q8_0;
    let mut b0 = 0usize;
    let mut b1 = 0usize;
    let mut b2 = 0usize;
    let mut p0: Option<PinnedPlane> = None;
    let mut p1: Option<PinnedPlane> = None;
    let mut p2: Option<PinnedPlane> = None;

    for e in exp_start..exp_start + exp_cnt {
        let raw = src.expert(layer, up, e)?;
        ensure!(
            raw.ty == plan.raw_ty && raw.n_in == plan.n_in && raw.n_out == plan.n_out,
            "expert {e} of layer {layer} has a different type or shape"
        );
        let bytes: Cow<[u8]> = if plan.repack_ty == raw.ty { Cow::Borrowed(&raw.bytes) } else { to_q8_0(&raw, false)? };
        ensure!(bytes.len() + PAD <= stage.len(), "expert staging buffer overflow");
        s.memcpy_htod(&bytes[..], &mut stage.slice_mut(0..bytes.len()))?;
        let w = w4k.repack_i8tc(s, stage, plan.repack_ty, plan.n_in, plan.n_out)?;
        if e == exp_start {
            kind = w.kind;
            b0 = w.p0.len();
            b1 = w.p1.len();
            b2 = w.p2.as_ref().map_or(0, CudaSlice::len);
            p0 = Some(PinnedPlane::zeros(exp_cnt * b0));
            p1 = Some(PinnedPlane::zeros(exp_cnt * b1));
            p2 = (b2 > 0).then(|| PinnedPlane::zeros(exp_cnt * b2));
        } else {
            ensure!(
                w.p0.len() == b0 && w.p1.len() == b1 && w.p2.as_ref().map_or(0, CudaSlice::len) == b2,
                "layer {layer} expert {e}: repacked plane size mismatch"
            );
        }
        let local_e = e - exp_start;
        s.memcpy_dtoh(&w.p0, p0.as_mut().context("missing p0 plane")?.slice_mut(local_e * b0, b0))?;
        s.memcpy_dtoh(&w.p1, p1.as_mut().context("missing p1 plane")?.slice_mut(local_e * b1, b1))?;
        if let (Some(wp2), Some(dst2)) = (w.p2.as_ref(), p2.as_mut()) {
            s.memcpy_dtoh(wp2, dst2.slice_mut(local_e * b2, b2))?;
        }
    }
    s.synchronize()?;
    UnifiedI8Matrix::from_tiered_pinned_sharded(
        ctx,
        s,
        kind,
        plan.n_in,
        plan.n_out,
        n_exp_total,
        exp_start,
        exp_start + exp_cnt,
        n_slots,
        p0.context("missing p0 plane")?,
        p1.context("missing p1 plane")?,
        p2,
        b0,
        b1,
        b2,
    )
}

/// Exact VRAM bytes allocated by [`upload_dense`] for one sharded dense projection.
fn estimate_dense_proj_bytes(ty: GgmlType, n_in: usize, n_out: usize, mx: bool, want_dense_frag: bool) -> u64 {
    if n_in == 0 || n_out == 0 {
        return 0;
    }
    let elems = (n_in * n_out) as u64;
    let base = if !n_in.is_multiple_of(32) {
        if ty.has_gpu_kernel() {
            ty.bytes_for(elems)
        } else {
            n_in * n_out * 4
        }
    } else if mx {
        GgmlType::MXFP4.bytes_for(elems)
    } else {
        GgmlType::Q8_0.bytes_for(elems)
    } as u64
        + PAD as u64;
    let frag = if want_dense_frag && !mx && n_in.is_multiple_of(32) && n_out.is_multiple_of(32) && n_in <= DENSE_MAX_K {
        GgmlType::Q8_0.bytes_for(elems) as u64 + PAD as u64
    } else {
        0
    };
    base.saturating_add(frag)
}

/// VRAM headroom and slot-count plan computed when a MoE layer enters `UnifiedMoeLayer::Tiered`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TieredPlan {
    headroom: u64,
    reserved_seqs: usize,
    n_slots: usize,
}

/// Computes `UnifiedMoeLayer::Tiered` VRAM headroom and slot count without collapsing from
/// `max_seqs` straight to 1-seq whenever `cur_free` sits just below `full_headroom`.
///
/// Priority:
/// 1. Preserve the full `max_seqs` recurrent-state reservation when at least `min_slots`
///    (normally `top_k`) per remaining tiered layer still fits.
/// 2. Otherwise maximize `reserved_seqs` in `1..=max_seqs` while keeping `min_slots` per
///    remaining tiered layer (so e.g. `B=32` never gets starved down to 1-seq).
/// 3. Only if even `1-seq + min_slots` does not fit, keep `1-seq` and allow `n_slots < top_k`.
#[allow(clippy::too_many_arguments)]
fn plan_tiered_headroom(
    cur_free: u64,
    base_headroom: u64,
    state_bytes_rank: u64,
    max_seqs: usize,
    rem_tiered: usize,
    local_exp: usize,
    top_k: usize,
    slot_bytes: u64,
    slots_override: Option<usize>,
) -> Option<TieredPlan> {
    let max_seqs = max_seqs.max(1);
    let rem_tiered = rem_tiered.max(1);
    let local_exp = local_exp.max(1);
    let sb = slot_bytes.max(1);
    let min_slots = match slots_override {
        Some(ov) => ov.clamp(1, local_exp),
        None => top_k.max(1).min(local_exp),
    };
    let min_pool = sb.saturating_mul(min_slots as u64).saturating_mul(rem_tiered as u64);
    let abs_min_headroom = base_headroom.saturating_add(state_bytes_rank);
    if cur_free <= abs_min_headroom.saturating_add(slot_bytes) {
        return None;
    }

    let full_state = state_bytes_rank.saturating_mul(max_seqs as u64);
    let reserved_seqs =
        if state_bytes_rank == 0 || cur_free >= base_headroom.saturating_add(full_state).saturating_add(min_pool) {
            max_seqs
        } else {
            let avail_for_state = cur_free.saturating_sub(base_headroom.saturating_add(min_pool));
            ((avail_for_state / state_bytes_rank) as usize).clamp(1, max_seqs)
        };
    let headroom = base_headroom.saturating_add(state_bytes_rank.saturating_mul(reserved_seqs as u64));
    let pool_budget = cur_free.saturating_sub(headroom);
    let per_layer_budget = pool_budget / (rem_tiered as u64);
    let n_slots = match slots_override {
        Some(ov) => ov.clamp(1, local_exp),
        None => ((per_layer_budget / sb) as usize).clamp(1, local_exp),
    };
    Some(TieredPlan { headroom, reserved_seqs, n_slots })
}

/// Minimum free VRAM to preserve when keeping a MoE layer resident so subsequent layers can
/// still enter `Tiered` with full recurrent-state reservation and at least `top_k` slots/layer.
#[allow(clippy::too_many_arguments)]
fn tiered_res_reserve(
    reserve: u64,
    tiered_reserve: u64,
    i8_scratch_est: u64,
    state_reserve_est: u64,
    min_kv_reserve: u64,
    ptr_tbl_rem: u64,
    slot_bytes: u64,
    top_k: usize,
    local_exp: usize,
    rem_after_this: usize,
) -> u64 {
    let min_tier_slots = top_k.max(1).min(local_exp.max(1)) as u64;
    let slot_guard = slot_bytes
        .saturating_mul(min_tier_slots)
        .saturating_mul(rem_after_this.max(1) as u64)
        .max(slot_bytes.saturating_mul(2));
    reserve.max(
        tiered_reserve
            .saturating_add(i8_scratch_est)
            .saturating_add(state_reserve_est)
            .saturating_add(min_kv_reserve)
            .saturating_add(ptr_tbl_rem)
            .saturating_add(slot_guard),
    )
}

/// Estimate non-expert VRAM bytes allocated by a layer (matches `upload_dense`, including `Q8_0`
/// conversion, `PAD`, and optional fragment copies).
fn estimate_layer_dense_bytes(
    src: &Src,
    cfg: &NhConfig,
    sh: &NhShard,
    i: usize,
    mx_dense: bool,
    want_dense_frag: bool,
) -> u64 {
    let proj_bytes = |key: K, n_in: usize, n_out: usize, mx: bool| -> u64 {
        src.raw2d(&src.name(i, key)).map_or(0, |r| estimate_dense_proj_bytes(r.ty, n_in, n_out, mx, want_dense_frag))
    };
    let raw_bytes = |key: K| -> u64 { src.raw2d(&src.name(i, key)).map_or(0, |r| r.bytes.len() as u64 + PAD as u64) };
    let norm_bytes = cfg.hidden as u64 * 4;
    match cfg.kinds[i] {
        NhKind::Mamba => {
            norm_bytes
                + proj_bytes(K::SsmIn, cfg.hidden, sh.proj_dim, mx_dense)
                + proj_bytes(K::SsmOut, sh.d_inner, cfg.hidden, mx_dense)
                + (sh.conv_dim * cfg.conv_k + sh.conv_dim + sh.m_heads * 3 + sh.d_inner) as u64 * 4
        }
        NhKind::Attn => {
            norm_bytes
                + proj_bytes(K::Q, cfg.hidden, sh.q_dim, false)
                + proj_bytes(K::Kk, cfg.hidden, sh.kv_dim, false)
                + proj_bytes(K::V, cfg.hidden, sh.kv_dim, false)
                + proj_bytes(K::O, sh.q_dim, cfg.hidden, false)
        }
        NhKind::Moe => {
            let shared = if sh.shared_ff > 0 {
                proj_bytes(K::UpSh, cfg.hidden, sh.shared_ff, mx_dense)
                    + proj_bytes(K::DownSh, sh.shared_ff, cfg.hidden, mx_dense)
            } else {
                0
            };
            norm_bytes + raw_bytes(K::Router) + (cfg.n_exp as u64) * 4 + shared
        }
        NhKind::Mlp => {
            norm_bytes
                + proj_bytes(K::Up, cfg.hidden, sh.mlp_ff, mx_dense)
                + proj_bytes(K::Down, sh.mlp_ff, cfg.hidden, mx_dense)
        }
    }
}

/// `TLLM_NH_MOE=legacy` keeps the plain `Q8_0` expert layout (dp4a grouped GEMV / W8A8 prefill tiles).
fn nh_frag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NH_MOE").is_ok_and(|v| v == "legacy"))
}

/// `TLLM_NH_QUANT`: `q8_0` (default), `mxfp4` (routed experts in MXFP4, half the bytes) or `mxfp4-all`
/// (also the Mamba / shared-expert / MLP projections). Returns `(experts, dense)`.
fn nh_quant_mode() -> (bool, bool) {
    match std::env::var("TLLM_NH_QUANT").as_deref() {
        Ok("mxfp4") => (true, false),
        Ok("mxfp4-all") => (true, true),
        _ => (false, false),
    }
}

fn load_bank(
    s: &Arc<CudaStream>,
    src: &Src,
    layer: usize,
    up: bool,
    exp_start: usize,
    exp_cnt: usize,
    mx: bool,
    frag: bool,
) -> Result<Bank> {
    let mut slab: Vec<u8> = Vec::new();
    let mut per = 0usize;
    let mut q5_native = false;
    for (local_e, e) in (exp_start..exp_start + exp_cnt).enumerate() {
        let raw = src.expert(layer, up, e)?;
        ensure!(raw.n_in.is_multiple_of(32), "expert width {} must be a multiple of 32", raw.n_in);
        // Native Q5_0 fragment layout (a third fewer bytes than the Q8_0 re-encode); `TLLM_NH_Q5=0` re-encodes.
        let native = frag && !mx && raw.ty == GgmlType::Q5_0 && nh_q5_native();
        if local_e == 0 {
            q5_native = native;
        }
        ensure!(native == q5_native, "expert {e} of layer {layer} has a different type");
        let q: Cow<[u8]> = if native {
            Cow::Owned(crate::moe::repack_q5_frag(&raw.bytes, raw.n_out, raw.n_in))
        } else {
            let q = to_q8_0(&raw, mx)?;
            if frag {
                Cow::Owned(crate::moe::repack_q8_frag(&q, raw.n_out, raw.n_in))
            } else {
                q
            }
        };
        if local_e == 0 {
            per = q.len();
            slab.reserve(per * exp_cnt);
        }
        ensure!(q.len() == per, "expert {e} of layer {layer} has a different size");
        slab.extend_from_slice(&q);
    }
    let dev = upload_bytes(s, &slab)?;
    let base = dev.device_ptr(s).0;
    let ptrs: Vec<u64> = (0..exp_cnt).map(|e| base + (e * per) as u64).collect();
    let ty = if mx {
        GgmlType::MXFP4
    } else if q5_native {
        GgmlType::Q5_0
    } else {
        GgmlType::Q8_0
    };
    Ok(Bank { _bytes: dev, ptrs: s.clone_htod(&ptrs)?, ty, frag })
}

/// `TLLM_NH_Q5=0` re-encodes `Q5_0` experts to `Q8_0` instead of using the native 5-bit fragment layout.
fn nh_q5_native() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NH_Q5").is_ok_and(|v| v == "0"))
}

// ---------------------------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------------------------

struct MambaW {
    norm: CudaSlice<f32>,
    in_proj: QuantWeight,
    conv_w: CudaSlice<f32>,
    conv_b: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    a: CudaSlice<f32>,
    d: CudaSlice<f32>,
    gnorm: CudaSlice<f32>,
    out_proj: QuantWeight,
}

struct AttnW {
    norm: CudaSlice<f32>,
    q: QuantWeight,
    k: QuantWeight,
    v: QuantWeight,
    o: QuantWeight,
}

#[allow(clippy::large_enum_variant)]
enum MoeExperts {
    ResidentUnified(UnifiedMoeLayer),
    Tiered(Box<RefCell<UnifiedMoeLayer>>),
    ResidentRaw { up: Bank, down: Bank },
}

impl MoeExperts {
    #[inline]
    fn is_i8(&self) -> bool {
        matches!(self, Self::ResidentUnified(_) | Self::Tiered(_))
    }
}

type SingleExpertPtrs = (CudaSlice<u64>, CudaSlice<u64>, Option<CudaSlice<u64>>);

struct MoeW {
    norm: CudaSlice<f32>,
    router: QuantWeight,
    bias: CudaSlice<f32>,
    experts: MoeExperts,
    up_sh: Option<QuantWeight>,
    down_sh: Option<QuantWeight>,
    /// Single-expert `(p0, p1, p2)` pointer tables for `up_sh.i8tc` / `down_sh.i8tc` so `M=1`
    /// shared-expert `up` runs fused `sqrelu_q8` (`m1x2w16`) and `down_sh` (`Q5_1`) runs 16-col `m1x4`.
    up_sh_ptrs: Option<SingleExpertPtrs>,
    down_sh_ptrs: Option<SingleExpertPtrs>,
}

struct MlpW {
    norm: CudaSlice<f32>,
    up: QuantWeight,
    down: QuantWeight,
}

#[allow(clippy::large_enum_variant)]
enum LayerW {
    Mamba(MambaW),
    Attn(AttnW),
    Moe(MoeW),
    Mlp(MlpW),
}

#[derive(Clone)]
pub struct NhLoadOpts {
    /// Single-GPU ordinal (used when `ordinals` is empty).
    pub ordinal: usize,
    /// Ordered GPU ordinals for tensor-parallel execution (`len == 1` = single GPU, `len >= 2` = TP).
    pub ordinals: Vec<usize>,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    /// Most token rows one forward pass handles (longer prefill chunks are split).
    pub max_rows: usize,
    /// Sequences the recurrent-state reservation is sized for.
    pub max_seqs: usize,
    /// All-reduce strategy (`""` / `"auto"` keeps `TpEventBarrier`'s default transport selection).
    pub allreduce_strategy: String,
}

// ---------------------------------------------------------------------------------------------
// Batch + per-sequence state
// ---------------------------------------------------------------------------------------------

struct PendingMeta {
    start_pos: usize,
    tokens: Vec<u32>,
    block_table: Vec<u32>,
}

/// A captured pure-decode layer loop (`n_items` single-token rows) with its persistent batch tables
/// and output hidden-state buffer (all device addresses are baked into the graph).
struct DecGraph {
    batch: Batch,
    last: HostTables,
    x: CudaSlice<f32>,
    graph: SendGraph,
}

struct SendGraph(CudaGraph);
// SAFETY: a graph exec is launched only from the thread that owns the backend (`&self` methods run
// on the engine worker thread) after binding the stream's context to it.
unsafe impl Send for SendGraph {}

/// Lockstep graph-slot state kept on the coordinator so all TP ranks always take the same branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TpGraphState {
    Warmed,
    Captured,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphAction {
    Warm,
    Capture,
    Replay,
}

/// `TLLM_NH_GRAPH=0` disables CUDA-graph replay of the pure-decode layer loop.
fn nh_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NH_GRAPH").map_or(true, |v| v != "0"))
}

/// `TLLM_NH_VERIFY_GRAPH=0` disables CUDA-graph replay of single-sequence speculative verify.
fn nh_verify_graph_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_NH_VERIFY_GRAPH").map_or(true, |v| v != "0"))
}

/// Host-side per-step tables, uploaded into a fresh [`Batch`] or refilled into a captured one.
struct HostTables {
    ids: Vec<u32>,
    slots: Vec<u32>,
    item_start: Vec<u32>,
    item_len: Vec<u32>,
    seq_lens: Vec<u32>,
    btables: Vec<u32>,
    conv_ptrs: Vec<u64>,
    ssm_ptrs: Vec<u64>,
    ch_item: Vec<u32>,
    ch_t0: Vec<u32>,
    ch_row0: Vec<u32>,
    ch_len: Vec<u32>,
    first_chunk: Vec<u32>,
    n_chunks_item: Vec<u32>,
}

struct Batch {
    m: usize,
    n_items: usize,
    all_decode: bool,
    /// Single-sequence short speculative verify using per-token `paged_attn_decode` tables.
    verify_decode_attn: bool,
    item_start: CudaSlice<u32>,
    item_len: CudaSlice<u32>,
    /// SSD chunk table: per chunk its item, token offset in the item, first row and length.
    n_chunks: usize,
    chunk_item: CudaSlice<u32>,
    chunk_t0: CudaSlice<u32>,
    chunk_row0: CudaSlice<u32>,
    chunk_len: CudaSlice<u32>,
    item_first_chunk: CudaSlice<u32>,
    item_n_chunks: CudaSlice<u32>,
    /// Use the chunked three-phase SSD scan (some row is longer than [`seq_ssm_max`]).
    chunked_ssm: bool,
    /// Optional per-token Mamba-2 snapshot ring `[len, n_mamba, conv+ssm]` for O(1) speculative rollback.
    ring_base: Option<u64>,
    ring_stride_words: usize,
    /// `[n_mamba, n_items]` device addresses of each item's conv / SSM state.
    conv_ptrs: CudaSlice<u64>,
    ssm_ptrs: CudaSlice<u64>,
    slots: CudaSlice<u32>,
    btables: CudaSlice<u32>,
    seq_lens: CudaSlice<u32>,
    max_blocks: usize,
    ids: CudaSlice<u32>,
    /// Host copies of the per-item geometry (prefill attention launches per item).
    start_pos: Vec<usize>,
    lens: Vec<usize>,
    tables: Vec<Vec<u32>>,
}

// ---------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------

/// Fragment-layout copy of a dense `Q8_0` projection plus its one-entry device pointer table.
struct FragDense {
    _bytes: CudaSlice<u8>,
    ptr: CudaSlice<u64>,
}

/// `TLLM_NH_DENSE=<min rows>` (default 2; `0` off): decode batches of at least this many rows (<= 64) use
/// the fragment-layout split-K kernels for the dense projections.
fn nh_dense_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_NH_DENSE").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

/// `TLLM_NH_FUSE=0` disables the fused residual add + RMSNorm + ActQ8 kernel between layers (prefill only: for
/// decode-sized batches the separate small kernels measured faster).
fn nh_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TLLM_NH_FUSE").is_ok_and(|v| v == "0"))
}

struct MoeScratch {
    z_act: CudaSlice<u8>,
    counts: CudaSlice<u32>,
    pairs: CudaSlice<u32>,
    active: CudaSlice<u32>,
    n_active: CudaSlice<u32>,
    inter_act: CudaSlice<u8>,
    i8_perm: CudaSlice<u32>,
    i8_tiles: CudaSlice<u32>,
    i8_tmeta: CudaSlice<u32>,
    i8_inter: CudaSlice<f32>,
}

/// `TLLM_NH_W8A8_MIN`: batches of at least this many rows use the expert-sorted int8 tensor-core
/// kernels (`moe_prefill_w8a8`) instead of the grouped GEMV (default: only above `MAX_TOKENS`).
fn nh_w8a8_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_NH_W8A8_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

fn canon_repack_bytes(w: &QuantWeight) -> usize {
    if !w.n_in.is_multiple_of(32) {
        return 0;
    }
    if crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
        && crate::w4_marlin::W4MarlinKernels::supports_i8tc(w.ty, w.n_in)
    {
        return crate::w4_marlin::W4MarlinKernels::i8tc_bytes(w.ty, w.n_in, w.n_out);
    }
    if w.ty == GgmlType::Q8_0 && std::env::var("TLLM_W8").map_or(true, |v| v != "0") {
        return w.bytes.len();
    }
    if w.ty == GgmlType::Q4K && w.n_in.is_multiple_of(256) && std::env::var("TLLM_CU8_Q4K").map_or(true, |v| v != "0") {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + (w.n_in / 256) * (np / 64) * 16 * 16;
    }
    if crate::w4_marlin::W4MarlinKernels::supports_direct_repack(w.ty) {
        let np = w.n_out.div_ceil(64) * 64;
        return (w.n_in / 16) * (np / 64) * 32 * 16
            + (w.n_in / 32) * (np / 64) * 8 * 16
            + w.n_in.div_ceil(256) * (np / 64) * 16 * 16;
    }
    0
}

struct NhDflashStats {
    every: u64,
    drafts: u64,
    proposed: u64,
    scored: u64,
    accepted: u64,
    draft_ms: f64,
    verifies: u64,
    verify_rows: u64,
    verify_ms: f64,
    last: HashMap<SeqId, (usize, Vec<u32>)>,
}

impl Default for NhDflashStats {
    fn default() -> Self {
        Self {
            every: 0,
            drafts: 0,
            proposed: 0,
            scored: 0,
            accepted: 0,
            draft_ms: 0.0,
            verifies: 0,
            verify_rows: 0,
            verify_ms: 0.0,
            last: HashMap::new(),
        }
    }
}

impl NhDflashStats {
    fn score(&mut self, seq: SeqId, tokens: &[u32]) {
        if let Some((at, d)) = self.last.remove(&seq) {
            if tokens.len() > at {
                let acc = d.iter().zip(&tokens[at..]).take_while(|(a, b)| a == b).count();
                self.scored += d.len() as u64;
                self.accepted += acc as u64;
            }
        }
    }

    fn maybe_log(&self) {
        if self.every == 0 || self.drafts == 0 || !self.drafts.is_multiple_of(self.every) {
            return;
        }
        let d = self.drafts as f64;
        let v = self.verifies.max(1) as f64;
        tracing::info!(
            "nh-dflash: drafts {} proposed/draft {:.2} accepted/draft {:.2} (accept rate {:.1}%) draft {:.2} ms, verify {:.2} ms (avg {:.1} rows)",
            self.drafts,
            self.proposed as f64 / d,
            self.accepted as f64 / self.scored.max(1) as f64 * (self.proposed as f64 / d),
            100.0 * self.accepted as f64 / self.scored.max(1) as f64,
            self.draft_ms / d,
            self.verify_ms / v,
            self.verify_rows as f64 / v
        );
    }
}

struct NhDflashHead {
    split: usize,
    chunk: usize,
    lens: CudaSlice<u32>,
    idx: CudaSlice<u32>,
    flat: CudaSlice<u32>,
    vals: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    x_act: CudaSlice<u8>,
    logits: CudaSlice<f32>,
    spec_k: Option<crate::dflash::SpecK>,
    pk_ids: CudaSlice<u32>,
    pk_vals: CudaSlice<f32>,
    idx_host: crate::dflash::PinnedHostD2h,
    vals_host: crate::dflash::PinnedHostD2h,
}

struct NhDflash {
    draft: crate::dflash::Dflash2Draft,
    taps: Vec<Vec<usize>>,
    feat_width: usize,
    feats: CudaSlice<f32>,
    feats_cap: usize,
    head: NhDflashHead,
    stats: NhDflashStats,
}

fn nh_dflash_head_mm(
    k: &Kernels,
    canon: Option<&crate::w4_marlin::CanonicalLinear>,
    lm_head: &QuantWeight,
    out: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    x_act: Option<&CudaSlice<u8>>,
    m: usize,
) -> Result<()> {
    if let Some(c) = canon {
        if c.try_matmul(k, lm_head, out, x, x_act, m as u32)? {
            return Ok(());
        }
    }
    lm_head.matmul(k, out, x, x_act, m as u32)
}

#[allow(clippy::too_many_arguments)]
fn nh_dflash_head_host(
    s: &Arc<CudaStream>,
    k: &Kernels,
    canon: Option<&crate::w4_marlin::CanonicalLinear>,
    lm_head: &QuantWeight,
    hb: &mut NhDflashHead,
    vocab: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    rows: usize,
    top_k: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    if rows <= 1 {
        return Ok(vec![Vec::new(); rows]);
    }
    let n_eff = rows - 1;
    let n_floats = n_eff * h;
    s.memcpy_dtod(&normed.slice(h..rows * h), &mut hb.normed.slice_mut(0..n_floats))?;
    nh_dflash_head_mm(k, canon, lm_head, &mut hb.logits, &hb.normed, None, n_eff)?;
    let (split, chunk) = (hb.split, hb.chunk);
    let n = n_eff * split * top_k;
    k.dsa_topk_select_rows(
        &mut hb.idx,
        &hb.logits,
        (n_eff * split) as u32,
        chunk as u32,
        0,
        top_k as u32,
        top_k as u32,
        0,
        Some(&hb.lens),
    )?;
    let idx: Vec<u32> = if hb.idx_host.is_available() {
        hb.idx_host.copy_from_slice_async(s, &hb.idx, 0, n, 0)?;
        s.synchronize()?;
        // SAFETY: `s` was synchronized above before reading the pinned staging buffer.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — pinned D2H readback after synchronize
        unsafe { hb.idx_host.slice::<u32>(0, n) }.to_vec()
    } else {
        s.clone_dtoh(&hb.idx.slice(0..n))?
    };
    let flat: Vec<u32> = idx.iter().enumerate().map(|(i, &t)| ((i / top_k) * chunk) as u32 + t).collect();
    s.memcpy_htod(&flat, &mut hb.flat.slice_mut(0..n))?;
    k.embed_gather(&mut hb.vals, &hb.logits, &hb.flat, 1, n as u32)?;
    let vals: Vec<f32> = if hb.vals_host.is_available() {
        hb.vals_host.copy_from_slice_async(s, &hb.vals, 0, n, 0)?;
        s.synchronize()?;
        // SAFETY: `s` was synchronized above before reading the pinned staging buffer.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — pinned D2H readback after synchronize
        unsafe { hb.vals_host.slice::<f32>(0, n) }.to_vec()
    } else {
        s.clone_dtoh(&hb.vals.slice(0..n))?
    };
    let mut cand: Vec<Vec<(u32, f32)>> = Vec::with_capacity(rows);
    cand.push(Vec::new());
    for _ in 0..n_eff {
        cand.push(Vec::with_capacity(top_k * split));
    }
    for i in 0..n {
        let cr = i / top_k;
        let tok = (cr % split) * chunk + idx[i] as usize;
        if tok < vocab {
            cand[1 + cr / split].push((tok as u32, vals[i]));
        }
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    for row in cand.iter_mut().skip(1) {
        if row.len() > top_k {
            row.select_nth_unstable_by(top_k - 1, cmp);
            row.truncate(top_k);
        }
        row.sort_by(cmp);
    }
    Ok(cand)
}

#[allow(clippy::too_many_arguments)]
fn nh_dflash_head_dev(
    s: &Arc<CudaStream>,
    k: &Kernels,
    canon: Option<&crate::w4_marlin::CanonicalLinear>,
    lm_head: &QuantWeight,
    hb: &mut NhDflashHead,
    vocab: usize,
    h: usize,
    normed: &CudaSlice<f32>,
    normed_act: Option<&CudaSlice<u8>>,
    rows: usize,
    top_k: usize,
    cand_ids: &mut CudaSlice<u32>,
    cand_vals: &mut CudaSlice<f32>,
) -> Result<Option<usize>> {
    if rows <= 1 {
        return Ok(None);
    }
    let Some(sk) = hb.spec_k.as_ref() else {
        return Ok(None);
    };
    let n_eff = rows - 1;
    let list = n_eff * top_k;
    if cand_ids.len() < list || cand_vals.len() < list {
        return Ok(None);
    }
    let act_row_bytes = (h / 32) * 40;
    let use_act = normed_act.is_some_and(|a| a.len() >= rows * act_row_bytes)
        && hb.x_act.len() >= n_eff * act_row_bytes
        && h.is_multiple_of(32)
        && ((canon.is_some()
            && (lm_head.i8tc.is_some() || lm_head.w4.is_some() || lm_head.w8.is_some() || lm_head.cu8.is_some()))
            || matches!(lm_head.ty, GgmlType::Q8_0 | GgmlType::MXFP4));
    if use_act {
        let act = normed_act.unwrap();
        s.memcpy_dtod(
            &act.slice(act_row_bytes..rows * act_row_bytes),
            &mut hb.x_act.slice_mut(0..n_eff * act_row_bytes),
        )?;
        nh_dflash_head_mm(k, canon, lm_head, &mut hb.logits, &hb.normed, Some(&hb.x_act), n_eff)?;
    } else {
        let n_floats = n_eff * h;
        s.memcpy_dtod(&normed.slice(h..rows * h), &mut hb.normed.slice_mut(0..n_floats))?;
        nh_dflash_head_mm(k, canon, lm_head, &mut hb.logits, &hb.normed, None, n_eff)?;
    }
    let (split, chunk) = (hb.split, hb.chunk);
    k.dsa_topk_select_rows(
        &mut hb.idx,
        &hb.logits,
        (n_eff * split) as u32,
        chunk as u32,
        0,
        top_k as u32,
        top_k as u32,
        0,
        Some(&hb.lens),
    )?;
    sk.pack_topk(
        s,
        &mut hb.pk_ids,
        &mut hb.pk_vals,
        &hb.idx,
        &hb.logits,
        n_eff as u32,
        split as u32,
        chunk as u32,
        vocab as u32,
        top_k as u32,
        0,
    )?;
    s.memcpy_dtod(&hb.pk_ids.slice(0..list), &mut cand_ids.slice_mut(0..list))?;
    s.memcpy_dtod(&hb.pk_vals.slice(0..list), &mut cand_vals.slice_mut(0..list))?;
    Ok(Some(1))
}

impl NhDflash {
    fn load(
        path: &Path,
        ctx: &Arc<cudarc::driver::CudaContext>,
        s: &Arc<CudaStream>,
        cfg: &NhConfig,
        max_rows: usize,
    ) -> Result<Self> {
        // `allow_graph = false`: `TpGroup::new` calls `disable_event_tracking()`.
        let mut draft = crate::dflash::Dflash2Draft::load_with_opts(path, ctx, s.clone(), true)?;
        let dc = draft.config().clone();
        ensure!(dc.hidden == cfg.hidden, "dflash hidden {} != target hidden {}", dc.hidden, cfg.hidden);
        let nl = cfg.n_layers();
        let mut tl = dc.target_layers.clone();
        if let Ok(v) = std::env::var("TLLM_DFLASH_TARGET_LAYERS") {
            let o: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if o.len() == tl.len() {
                tl = o;
            } else {
                bail!("TLLM_DFLASH_TARGET_LAYERS needs {} entries, got {v:?}", tl.len());
            }
        }
        if tl.iter().any(|&t| t > nl) {
            tracing::warn!(
                "nh-dflash target_layers {tl:?} exceed the target's {nl} layers; clamping (drafts will be poor)"
            );
            tl.iter_mut().for_each(|t| *t = (*t).min(nl));
        }
        draft.set_target_layers(tl.clone());
        let mut taps = vec![Vec::new(); nl + 1];
        for (slot, &t) in tl.iter().enumerate() {
            taps[t].push(slot);
        }
        let feat_width = draft.feat_width();
        let feats_cap = max_rows.clamp(1, 2048);
        let blk = dc.block_size.max(2);
        let top_k = dc.selector_top_k;
        let feats = s.alloc_zeros::<f32>(feats_cap * feat_width)?;
        let max_split = std::env::var("TLLM_DFLASH_HEAD_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(1, 64);
        let split =
            (1..=max_split).rev().find(|&d| cfg.vocab.is_multiple_of(d) && cfg.vocab / d >= 4 * top_k).unwrap_or(1);
        let chunk = cfg.vocab / split;
        let max_n = blk * split * top_k;
        let spec_k = if draft.has_dev_walk() && split * top_k <= 1024 { crate::dflash::SpecK::load(ctx) } else { None };
        let head = NhDflashHead {
            split,
            chunk,
            lens: s.clone_htod(&vec![chunk as u32; blk * split])?,
            idx: s.alloc_zeros::<u32>(max_n)?,
            flat: s.alloc_zeros::<u32>(max_n)?,
            vals: s.alloc_zeros::<f32>(max_n)?,
            normed: s.alloc_zeros::<f32>(blk * cfg.hidden)?,
            x_act: s.alloc_zeros::<u8>(blk * cfg.hidden.div_ceil(32).max(1) * 40)?,
            logits: s.alloc_zeros::<f32>(blk * cfg.vocab)?,
            spec_k,
            pk_ids: s.alloc_zeros::<u32>(blk * top_k)?,
            pk_vals: s.alloc_zeros::<f32>(blk * top_k)?,
            idx_host: crate::dflash::PinnedHostD2h::new(ctx, max_n * 4),
            vals_host: crate::dflash::PinnedHostD2h::new(ctx, max_n * 4),
        };
        let every = std::env::var("TLLM_DFLASH_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stats = NhDflashStats { every, ..Default::default() };
        tracing::info!(
            target_layers = ?tl,
            block_size = blk,
            causal = dc.causal,
            dev_walk = head.spec_k.is_some(),
            head_split = split,
            feats_cap,
            "Nemotron-H: DFlash2 drafter attached on rank 0"
        );
        Ok(Self { draft, taps, feat_width, feats, feats_cap, head, stats })
    }
}

struct NhRank {
    rank: usize,
    world: usize,
    cfg: NhConfig,
    shard: NhShard,
    s: Arc<CudaStream>,
    k: Kernels,
    nk: NhKernels,
    gm: Arc<GroupedMoe>,
    canon: Option<crate::w4_marlin::CanonicalLinear>,
    i8_moe: Option<crate::w4_marlin::I8MoeKernels>,
    embd: QuantWeight,
    out_norm: Option<CudaSlice<f32>>,
    lm_head: Option<QuantWeight>,
    layers: Vec<LayerW>,
    /// Per layer: ordinal among the layers of its kind (Mamba / attention).
    ord: Vec<usize>,
    kv_pool: RefCell<PagedKvPool>,
    slabs: HashMap<SeqId, CudaSlice<f32>>,
    free_slabs: Vec<CudaSlice<f32>>,
    snaps: HashMap<SeqId, CudaSlice<f32>>,
    free_snaps: Vec<CudaSlice<f32>>,
    /// Reusable per-token Mamba-2 snapshot ring `[NH_SNAP_RING_MAX_K, state_floats]` for O(1)
    /// speculative verify rollback (eliminates 52-layer replay on partial rejection).
    verify_ring: Option<CudaSlice<f32>>,
    verify_ring_owner: Option<SeqId>,
    pool: RefCell<HashMap<usize, Vec<CudaSlice<f32>>>>,
    rows_cap: Cell<usize>,
    /// Captured CUDA graphs keyed by `(n_items, max_blocks, m, ring_active)`.
    dec_graphs: RefCell<HashMap<(usize, usize, usize, bool), DecGraph>>,
    top_ids: RefCell<CudaSlice<u32>>,
    top_w: RefCell<CudaSlice<f32>>,
    moe_bufs: RefCell<MoeScratch>,
    /// `ActQ8` of the normed hidden state (written by the fused add + RMSNorm kernel).
    x_act: RefCell<CudaSlice<u8>>,
    /// Fragment-ordered `Q8_0` copies of the dense projections keyed by the plain weight's device address
    /// (decode batches of 2..=64 rows run them on the split-K tensor-core kernels).
    dense_frag: HashMap<u64, FragDense>,
    zero_ids: CudaSlice<u32>,
    ones_w: CudaSlice<f32>,
    /// SSD chunk states `[n_chunks, shard_heads * head_dim * n_state]` and chunk decays `[n_chunks, shard_heads]`.
    ssd_s: RefCell<CudaSlice<f32>>,
    ssd_d: RefCell<CudaSlice<f32>>,
    /// Per-rank scratch buffers for the `CUevent` P2P copy-engine all-reduce fallback.
    ar_acc: RefCell<CudaSlice<f32>>,
    ar_recv: RefCell<CudaSlice<f32>>,
    /// Reusable output-head buffers (avoids per-token alloc + memset on `lm_rows`).
    lm_logits: RefCell<CudaSlice<f32>>,
    lm_ids: RefCell<CudaSlice<u32>>,
    /// Page-locked host arena for zero-sync async H2D uploads of decode graph tables.
    pinned: RefCell<PinnedHostArena>,
    /// Optional single-rank DFlash2 drafter (rank 0 only).
    dflash: Option<RefCell<NhDflash>>,
}

// SAFETY: `NhRank` is owned by `NemotronHBackend` and accessed either exclusively by its rank
// worker thread via `DisjointMut` or by `&mut self` on the single engine worker thread.
unsafe impl Send for NhRank {}

pub struct NemotronHBackend {
    cfg: NhConfig,
    tp: TpGroup,
    ranks: Vec<NhRank>,
    /// Per-rank fixed-address mixer-output / all-reduce buffers (`rows_cap * hidden` floats).
    ar_cells: Vec<SyncCell>,
    /// Authoritative sequence lengths (recurrent positions folded in), kept in lockstep across ranks.
    seq_len: HashMap<SeqId, usize>,
    /// Metadata for speculative verify rollback (paired with per-rank `snaps`).
    pending_meta: HashMap<SeqId, PendingMeta>,
    rows_cap: usize,
    /// Lockstep CUDA-graph slot states shared across all ranks, keyed by `(n_items, max_blocks, m, ring_active)`.
    dec_graph_states: HashMap<(usize, usize, usize, bool), TpGraphState>,
    /// True when any MoE layer uses tiered VRAM streaming (CUDA graphs disabled).
    has_tiered_moe: bool,
    max_rows: usize,
    num_kv_blocks: usize,
    kv_block_size: usize,
}

impl NemotronHBackend {
    /// Load from a GGUF file.
    pub fn load_gguf(path: impl AsRef<Path>, cfg: NhConfig, opts: NhLoadOpts) -> Result<Self> {
        let g = Gguf::open(&path)?;
        Self::load_src(Src::Gguf(g), cfg, opts)
    }

    /// Load from a Hugging Face directory (`config.json` + `model-*.safetensors`), quantizing BF16 to `Q8_0`.
    pub fn load_hf(dir: impl AsRef<Path>, cfg: NhConfig, opts: NhLoadOpts) -> Result<Self> {
        let b = SafeTensorsBundle::open(dir.as_ref())?;
        Self::load_src(Src::Hf(b), cfg, opts)
    }

    /// Tensor-parallel world size (`1` for single GPU, `>= 2` for TP).
    pub fn world(&self) -> usize {
        self.tp.world()
    }

    /// Sharding geometry for rank `gi`.
    pub fn shard(&self, gi: usize) -> &NhShard {
        &self.ranks[gi].shard
    }

    /// Attach a companion DFlash2 drafter on rank 0 (single-rank `SpecK` head; no TP broadcast).
    pub fn attach_dflash(&mut self, path: &Path) -> Result<()> {
        self.tp.ctxs[0].bind_to_thread()?;
        let df = NhDflash::load(path, &self.tp.ctxs[0], &self.ranks[0].s, &self.cfg, self.max_rows)?;
        self.dec_graph_states.clear();
        self.ranks[0].dec_graphs.borrow_mut().clear();
        self.ranks[0].dflash = Some(RefCell::new(df));
        Ok(())
    }

    fn load_src(src: Src, mut cfg: NhConfig, opts: NhLoadOpts) -> Result<Self> {
        let ords = if opts.ordinals.is_empty() { vec![opts.ordinal] } else { opts.ordinals.clone() };
        let world = ords.len();
        ensure!(world >= 1, "Nemotron-H requires at least 1 GPU");
        let shards: Vec<NhShard> = (0..world).map(|gi| NhShard::new(&cfg, gi, world)).collect::<Result<_>>()?;
        if opts.max_context > 0 {
            cfg.max_context = opts.max_context.min(cfg.max_context);
        }

        let tp = TpGroup::new(&ords).context("create TP group")?;
        if !opts.allreduce_strategy.is_empty() {
            tp.events.set_strategy(&opts.allreduce_strategy);
        }
        let h = cfg.hidden;
        let max_rows = opts.max_rows.max(64);
        let (mx_exp, mx_dense) = nh_quant_mode();
        let mut frag_exp = false;
        let mut ranks: Vec<NhRank> = Vec::with_capacity(world);
        let mut streams: Vec<Arc<CudaStream>> = Vec::with_capacity(world);
        let mut ks: Vec<Kernels> = Vec::with_capacity(world);
        let mut nks: Vec<NhKernels> = Vec::with_capacity(world);
        let mut gms: Vec<Arc<GroupedMoe>> = Vec::with_capacity(world);

        for gi in 0..world {
            let ctx = &tp.ctxs[gi];
            ctx.bind_to_thread()?;
            // A dedicated stream per rank (the legacy default stream cannot be captured into a CUDA graph).
            let s = ctx.new_stream()?;
            let mut k = Kernels::load(ctx)?;
            k.set_stream(s.clone());
            let nk = NhKernels::load(&s)?;
            let gm = GroupedMoe::for_stream(&s)?;
            if gi == 0 {
                frag_exp = !mx_exp
                    && nh_frag_enabled()
                    && gm.has_frag()
                    && cfg.kinds.contains(&NhKind::Moe)
                    && crate::moe::frag_shape_ok(cfg.hidden, cfg.moe_ff);
                if frag_exp {
                    tracing::info!(world, "Nemotron-H: fragment-ordered Q8_0 experts (int8 tensor-core grouped MoE)");
                }
                if mx_exp {
                    tracing::info!(
                        world,
                        "Nemotron-H: MXFP4 weights (experts{})",
                        if mx_dense { " + dense projections" } else { "" }
                    );
                }
            } else if frag_exp && !gm.has_frag() {
                bail!("Nemotron-H TP{world}: GPU ordinal {} lacks fragment MoE kernels", ords[gi]);
            }
            streams.push(s);
            ks.push(k);
            nks.push(nk);
            gms.push(gm);
        }

        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let block_size = opts.kv_block_size.max(8);
        let kv_dim_per_rank = shards[0].kv_dim;
        let bytes_per_block: usize =
            (cfg.n_attn() * 2 * block_size * kv_dim_per_rank * kv_dtype.bytes_per_elem()).max(1);
        let kv_replicated = shards[0].kv_replicated;
        let same_gpu = (0..world).any(|i| (0..i).any(|j| tp.ctxs[i].cu_device() == tp.ctxs[j].cu_device()));

        let mut ks_iter = ks.into_iter();
        let mut nks_iter = nks.into_iter();
        let mut any_tiered_moe = false;
        let mut min_tiered_seqs = opts.max_seqs.max(1);
        for gi in 0..world {
            let ctx = &tp.ctxs[gi];
            ctx.bind_to_thread()?;
            let s = streams[gi].clone();
            let k = ks_iter.next().unwrap();
            let nk = nks_iter.next().unwrap();
            let sh = shards[gi].clone();
            let fvec = |name: &str| -> Result<CudaSlice<f32>> { Ok(s.clone_htod(&src.vec_f32(name)?)?) };

            let embd = upload_weight(&s, &src.raw2d(&src.global("embd"))?, false, false)?;
            ensure!(embd.n_in == h, "embedding width {} != hidden {h}", embd.n_in);
            let canon = crate::w4_marlin::CanonicalLinear::load(ctx).unwrap_or_else(|e| {
                tracing::warn!(
                    "Nemotron-H [rank {gi}]: CanonicalLinear PTX failed to load ({e}); using legacy kernels"
                );
                None
            });
            let i8_moe = if canon.is_some()
                && nh_frag_enabled()
                && !mx_exp
                && crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                && cfg.n_exp <= 512
            {
                crate::w4_marlin::I8MoeKernels::load(ctx).unwrap_or_else(|e| {
                    tracing::warn!("Nemotron-H [rank {gi}]: I8MoeKernels PTX failed to load ({e}); using legacy MoE");
                    None
                })
            } else {
                None
            };
            let mut n_res_unified = 0usize;
            let mut n_tiered = 0usize;
            let mut n_res_raw = 0usize;
            let mut tiered_logged = false;
            let out_norm = (gi == 0).then(|| fvec(&src.global("norm"))).transpose()?;
            let will_i8tc_repack = canon.is_some() && crate::w4_marlin::W4MarlinKernels::i8tc_enabled();
            let mut lm_head = if gi == 0 {
                let n = src.global("out");
                src.has(&n)
                    .then(|| {
                        src.raw2d(&n).and_then(|r| {
                            let native_q5 = will_i8tc_repack && r.ty == GgmlType::Q5_0 && r.n_in.is_multiple_of(32);
                            upload_weight(&s, &r, native_q5, false)
                        })
                    })
                    .transpose()?
            } else {
                None
            };

            let will_canon_repack = canon.is_some()
                && (crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
                    || std::env::var("TLLM_W8").map_or(true, |v| v != "0"));
            let want_dense_frag = nh_dense_min() > 0 && gms[gi].has_frag() && !will_canon_repack;
            let dense_frag: RefCell<HashMap<u64, FragDense>> = RefCell::new(HashMap::new());
            let n = cfg.n_layers();

            // Pre-plan TLLM-INT8 MoE layers and remaining dense bytes for accurate VRAM budgeting & tiered sizing.
            let explicit_reserve =
                std::env::var("TLLM_NH_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20);
            let reserve = explicit_reserve.unwrap_or(3000 << 20);
            let explicit_exp_budget =
                std::env::var("TLLM_NH_EXPERT_VRAM_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20);
            let mut exp_budget = explicit_exp_budget.unwrap_or(0);
            let tiered_reserve =
                std::env::var("TLLM_NH_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512)
                    << 20;
            let tiered_slots_override =
                std::env::var("TLLM_NH_TIERED_SLOTS").ok().and_then(|v| v.parse::<usize>().ok());
            let min_kv_reserve = if cfg.n_attn() > 0 {
                let per_req = if opts.kv_bytes_budget == 0 || kv_replicated || world == 1 {
                    opts.kv_bytes_budget
                } else {
                    opts.kv_bytes_budget / world as u64
                };
                if per_req > 0 {
                    per_req.min(256u64 << 20)
                } else {
                    256u64 << 20
                }
            } else {
                0
            };
            let mut layer_i8_plans: Vec<Option<(I8BankPlan, I8BankPlan)>> = Vec::with_capacity(n);
            let mut layer_i8_fallback: Vec<Option<(I8BankPlan, I8BankPlan)>> = Vec::with_capacity(n);
            let mut layer_i8_need = vec![0u64; n];
            let mut layer_raw_need = vec![0u64; n];
            let mut layer_dense_est = vec![0u64; n];
            let mut peak_stage = 0usize;
            for i in 0..n {
                layer_dense_est[i] = estimate_layer_dense_bytes(&src, &cfg, &sh, i, mx_dense, want_dense_frag);
                if cfg.kinds[i] == NhKind::Moe
                    && i8_moe.is_some()
                    && canon.is_some()
                    && sh.local_exp > 0
                    && cfg.n_exp <= 512
                    && sh.exp_start + sh.local_exp <= cfg.n_exp
                {
                    if let (Some(up_plan), Some(dn_plan)) = (
                        i8_bank_plan(&src, i, true, sh.exp_start, sh.local_exp, frag_exp)?,
                        i8_bank_plan(&src, i, false, sh.exp_start, sh.local_exp, frag_exp)?,
                    ) {
                        peak_stage = peak_stage.max(up_plan.stage_bytes).max(dn_plan.stage_bytes);
                        let ptr_tbl = 2 * 3 * cfg.n_exp * std::mem::size_of::<u64>();
                        layer_i8_need[i] =
                            up_plan.est_bytes.saturating_add(dn_plan.est_bytes).saturating_add(ptr_tbl) as u64;
                        layer_i8_plans.push(Some((up_plan, dn_plan)));
                        layer_i8_fallback.push(None);
                        continue;
                    }
                    // Native Q5_0 fragment banks stay resident when they fit; if VRAM runs tight,
                    // fall back to Q8_0 UnifiedMoeLayer::Tiered instead of OOMing in `load_bank`.
                    layer_raw_need[i] =
                        estimate_raw_bank_bytes(&src, i, true, sh.exp_start, sh.local_exp, mx_exp, frag_exp)?
                            .saturating_add(estimate_raw_bank_bytes(
                                &src,
                                i,
                                false,
                                sh.exp_start,
                                sh.local_exp,
                                mx_exp,
                                frag_exp,
                            )?);
                    if let (Some(up_fb), Some(dn_fb)) = (
                        i8_bank_plan(&src, i, true, sh.exp_start, sh.local_exp, false)?,
                        i8_bank_plan(&src, i, false, sh.exp_start, sh.local_exp, false)?,
                    ) {
                        peak_stage = peak_stage.max(up_fb.stage_bytes).max(dn_fb.stage_bytes);
                        layer_i8_plans.push(None);
                        layer_i8_fallback.push(Some((up_fb, dn_fb)));
                        continue;
                    }
                }
                layer_i8_plans.push(None);
                layer_i8_fallback.push(None);
            }
            let mut rem_dense_after = vec![0u64; n];
            let mut rem_i8_from = vec![0usize; n];
            let mut acc_dense = 0u64;
            let mut acc_i8 = 0usize;
            for i in (0..n).rev() {
                rem_dense_after[i] = acc_dense;
                acc_dense = acc_dense.saturating_add(layer_dense_est[i]);
                if layer_i8_plans[i].is_some() || layer_i8_fallback[i].is_some() {
                    acc_i8 += 1;
                }
                rem_i8_from[i] = acc_i8;
            }
            let mut i8_stage = if i8_moe.is_some() && canon.is_some() && peak_stage > 0 {
                Some(s.alloc_zeros::<u8>(peak_stage)?)
            } else {
                None
            };
            let state_bytes_rank = sh.state_floats(&cfg) as u64 * 4;
            let max_seqs_est = opts.max_seqs.max(1);
            let state_reserve_est = state_bytes_rank.saturating_mul(max_seqs_est as u64);
            let mut rank_tiered_seqs = max_seqs_est;
            let i8_scratch_est = {
                let (ne, tk, moe_ff) = (cfg.n_exp.max(1), cfg.top_k.max(1), cfg.moe_ff.max(32));
                let dec_pairs = 64 * tk;
                let tiles = (ne + dec_pairs.div_ceil(16) + 1) * 4;
                ((tiles * 4) + (dec_pairs * moe_ff * 4) + (dec_pairs * moe_ff.div_ceil(32) * 40)) as u64
            };
            let mut layers = Vec::with_capacity(n);
            let mut ord = Vec::with_capacity(n);
            let (mut nm, mut na) = (0usize, 0usize);
            for i in 0..n {
                let w_rows = |key: K, ranges: &[(usize, usize)]| -> Result<QuantWeight> {
                    let raw = src.raw2d(&src.name(i, key))?;
                    let sub = if world == 1 { None } else { Some(slice_rows(&raw, ranges)?) };
                    let r = sub.as_ref().unwrap_or(&raw);
                    upload_dense(&s, r, false, want_dense_frag, will_i8tc_repack, &dense_frag)
                };
                let wd_rows = |key: K, ranges: &[(usize, usize)]| -> Result<QuantWeight> {
                    let raw = src.raw2d(&src.name(i, key))?;
                    let sub = if world == 1 { None } else { Some(slice_rows(&raw, ranges)?) };
                    let r = sub.as_ref().unwrap_or(&raw);
                    upload_dense(&s, r, mx_dense, want_dense_frag, will_i8tc_repack, &dense_frag)
                };
                let w_cols = |key: K, c0: usize, c1: usize| -> Result<QuantWeight> {
                    let raw = src.raw2d(&src.name(i, key))?;
                    let sub = if world == 1 { None } else { Some(slice_cols(&raw, c0, c1)?) };
                    let r = sub.as_ref().unwrap_or(&raw);
                    upload_dense(&s, r, false, want_dense_frag, will_i8tc_repack, &dense_frag)
                };
                let wd_cols = |key: K, c0: usize, c1: usize| -> Result<QuantWeight> {
                    let raw = src.raw2d(&src.name(i, key))?;
                    let sub = if world == 1 { None } else { Some(slice_cols(&raw, c0, c1)?) };
                    let r = sub.as_ref().unwrap_or(&raw);
                    upload_dense(&s, r, mx_dense, want_dense_frag, will_i8tc_repack, &dense_frag)
                };
                let v = |key: K| fvec(&src.name(i, key));
                let norm = v(K::Norm)?;
                let layer = match cfg.kinds[i] {
                    NhKind::Mamba => {
                        ord.push(nm);
                        nm += 1;
                        let mut a = src.vec_f32(&src.name(i, K::A))?;
                        if src.is_hf() {
                            for x in &mut a {
                                *x = -x.exp();
                            }
                        }
                        let conv_w_full = src.vec_f32(&src.name(i, K::ConvW))?;
                        ensure!(
                            conv_w_full.len() == cfg.conv_dim() * cfg.conv_k,
                            "layer {i}: conv weight size mismatch"
                        );
                        let in_ranges = sh.mamba_in_proj_ranges(&cfg);
                        let c_ranges = sh.mamba_conv_ranges(&cfg);
                        let h_range = [(sh.m_head_start, sh.m_head_start + sh.m_heads)];
                        let d_range = [(sh.d_inner_start, sh.d_inner_start + sh.d_inner)];
                        let conv_w =
                            if world == 1 { conv_w_full } else { slice_vec(&conv_w_full, cfg.conv_k, &c_ranges) };
                        let conv_b = slice_vec(&src.vec_f32(&src.name(i, K::ConvB))?, 1, &c_ranges);
                        let dt_bias = slice_vec(&src.vec_f32(&src.name(i, K::DtBias))?, 1, &h_range);
                        let a_sh = slice_vec(&a, 1, &h_range);
                        let d_sh = slice_vec(&src.vec_f32(&src.name(i, K::D))?, 1, &h_range);
                        let gnorm = slice_vec(&src.vec_f32(&src.name(i, K::SsmNorm))?, 1, &d_range);
                        LayerW::Mamba(MambaW {
                            norm,
                            in_proj: wd_rows(K::SsmIn, &in_ranges)?,
                            conv_w: s.clone_htod(&conv_w)?,
                            conv_b: s.clone_htod(&conv_b)?,
                            dt_bias: s.clone_htod(&dt_bias)?,
                            a: s.clone_htod(&a_sh)?,
                            d: s.clone_htod(&d_sh)?,
                            gnorm: s.clone_htod(&gnorm)?,
                            out_proj: wd_cols(K::SsmOut, sh.d_inner_start, sh.d_inner_start + sh.d_inner)?,
                        })
                    }
                    NhKind::Attn => {
                        ord.push(na);
                        na += 1;
                        let qr = [(sh.q_dim_start, sh.q_dim_start + sh.q_dim)];
                        let kvr = [(sh.kv_dim_start, sh.kv_dim_start + sh.kv_dim)];
                        LayerW::Attn(AttnW {
                            norm,
                            q: w_rows(K::Q, &qr)?,
                            k: w_rows(K::Kk, &kvr)?,
                            v: w_rows(K::V, &kvr)?,
                            o: w_cols(K::O, sh.q_dim_start, sh.q_dim_start + sh.q_dim)?,
                        })
                    }
                    NhKind::Moe => {
                        ord.push(0);
                        let router = upload_weight(&s, &src.raw2d(&src.name(i, K::Router))?, true, false)?;
                        let (up_sh, down_sh) = if sh.shared_ff > 0 {
                            (
                                Some(wd_rows(K::UpSh, &[(sh.shared_ff_start, sh.shared_ff_start + sh.shared_ff)])?),
                                Some(wd_cols(K::DownSh, sh.shared_ff_start, sh.shared_ff_start + sh.shared_ff)?),
                            )
                        } else {
                            (None, None)
                        };
                        let experts = {
                            let mut load_tiered = |cur_free: u64,
                                                   c: &crate::w4_marlin::CanonicalLinear,
                                                   up_plan: &I8BankPlan,
                                                   dn_plan: &I8BankPlan,
                                                   stage: &mut CudaSlice<u8>,
                                                   rem_tiered: usize|
                             -> Result<MoeExperts> {
                                let slot_bytes = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                    up_plan.repack_ty,
                                    up_plan.n_in,
                                    up_plan.n_out,
                                ) + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                    dn_plan.repack_ty,
                                    dn_plan.n_in,
                                    dn_plan.n_out,
                                )) as u64;
                                let ptr_table_bytes =
                                    (2 * 3 * cfg.n_exp * std::mem::size_of::<u64>() * rem_tiered.max(1)) as u64;
                                let base_headroom = tiered_reserve
                                    .saturating_add(i8_scratch_est)
                                    .saturating_add(rem_dense_after[i])
                                    .saturating_add(min_kv_reserve)
                                    .saturating_add(ptr_table_bytes)
                                    .saturating_add(slot_bytes);
                                let full_headroom = base_headroom.saturating_add(state_reserve_est);
                                let Some(plan) = plan_tiered_headroom(
                                    cur_free,
                                    base_headroom,
                                    state_bytes_rank,
                                    max_seqs_est,
                                    rem_tiered,
                                    sh.local_exp,
                                    cfg.top_k,
                                    slot_bytes,
                                    tiered_slots_override,
                                ) else {
                                    let min_headroom = base_headroom.saturating_add(state_bytes_rank);
                                    bail!(
                                        "Nemotron-H: rank {gi} layer {i} tiered experts need at least {:.1} MiB for \
                                             1 VRAM slot + {:.1} MiB headroom, but only {:.1} MiB VRAM is free",
                                        slot_bytes as f64 / (1u64 << 20) as f64,
                                        min_headroom as f64 / (1u64 << 20) as f64,
                                        cur_free as f64 / (1u64 << 20) as f64
                                    );
                                };
                                let headroom = plan.headroom;
                                let n_slots = plan.n_slots;
                                rank_tiered_seqs = rank_tiered_seqs.min(plan.reserved_seqs);
                                if !tiered_logged {
                                    tiered_logged = true;
                                    tracing::info!(
                                        rank = gi,
                                        first_layer = i,
                                        rem_tiered,
                                        n_slots,
                                        top_k = cfg.top_k,
                                        reserved_seqs = plan.reserved_seqs,
                                        slot_mib = format_args!("{:.2}", slot_bytes as f64 / (1u64 << 20) as f64),
                                        free_mib = format_args!("{:.1}", cur_free as f64 / (1u64 << 20) as f64),
                                        headroom_mib = format_args!("{:.1}", headroom as f64 / (1u64 << 20) as f64),
                                        "Nemotron-H: falling back to UnifiedMoeLayer::Tiered \
                                             (pinned host RAM + bounded VRAM slots)"
                                    );
                                    if headroom < full_headroom {
                                        tracing::warn!(
                                            rank = gi,
                                            reserved_seqs = plan.reserved_seqs,
                                            max_seqs = max_seqs_est,
                                            "Nemotron-H: reduced tiered state reservation from {:.1} MiB \
                                                 ({max_seqs_est} seqs) to {:.1} MiB ({} seqs) to fit in VRAM",
                                            state_reserve_est as f64 / (1u64 << 20) as f64,
                                            state_bytes_rank.saturating_mul(plan.reserved_seqs as u64) as f64
                                                / (1u64 << 20) as f64,
                                            plan.reserved_seqs
                                        );
                                    }
                                    if n_slots < cfg.top_k {
                                        tracing::warn!(
                                            rank = gi,
                                            n_slots,
                                            top_k = cfg.top_k,
                                            "Nemotron-H: tiered VRAM slots < top_k; single-token decode will split \
                                                 into waves"
                                        );
                                    }
                                }
                                let u_up = load_tiered_i8_matrix(
                                    ctx,
                                    &s,
                                    &c.k,
                                    &src,
                                    i,
                                    true,
                                    sh.exp_start,
                                    sh.local_exp,
                                    cfg.n_exp,
                                    n_slots,
                                    up_plan,
                                    stage,
                                )?;
                                let u_down = load_tiered_i8_matrix(
                                    ctx,
                                    &s,
                                    &c.k,
                                    &src,
                                    i,
                                    false,
                                    sh.exp_start,
                                    sh.local_exp,
                                    cfg.n_exp,
                                    n_slots,
                                    dn_plan,
                                    stage,
                                )?;
                                let tracker = SlotTracker::new(cfg.n_exp, n_slots, TieredSlotPolicy::default());
                                Ok(MoeExperts::Tiered(Box::new(RefCell::new(UnifiedMoeLayer::new(
                                    None, u_up, u_down, tracker,
                                )))))
                            };

                            if let (Some(_), Some(c), Some((up_plan, dn_plan)), Some(stage)) =
                                (&i8_moe, &canon, &layer_i8_plans[i], i8_stage.as_mut())
                            {
                                let need_i8 = layer_i8_need[i];
                                let cur_free = ctx.mem_get_info()?.0 as u64;
                                let ptr_tbl_rem =
                                    (2 * 3 * cfg.n_exp * std::mem::size_of::<u64>() * rem_i8_from[i].max(1)) as u64;
                                let slot_bytes = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                    up_plan.repack_ty,
                                    up_plan.n_in,
                                    up_plan.n_out,
                                ) + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                    dn_plan.repack_ty,
                                    dn_plan.n_in,
                                    dn_plan.n_out,
                                )) as u64;
                                let res_reserve = tiered_res_reserve(
                                    reserve,
                                    tiered_reserve,
                                    i8_scratch_est,
                                    state_reserve_est,
                                    min_kv_reserve,
                                    ptr_tbl_rem,
                                    slot_bytes,
                                    cfg.top_k,
                                    sh.local_exp,
                                    rem_i8_from[i].saturating_sub(1),
                                );
                                let fits_vram =
                                    cur_free > need_i8.saturating_add(rem_dense_after[i]).saturating_add(res_reserve);
                                let fits_res = if explicit_exp_budget.is_some() {
                                    need_i8 <= exp_budget && fits_vram
                                } else {
                                    fits_vram
                                };
                                if fits_res {
                                    if explicit_exp_budget.is_some() {
                                        exp_budget = exp_budget.saturating_sub(need_i8);
                                    }
                                    let u_up = load_resident_i8_matrix(
                                        &s,
                                        &c.k,
                                        &src,
                                        i,
                                        true,
                                        sh.exp_start,
                                        sh.local_exp,
                                        cfg.n_exp,
                                        up_plan,
                                        stage,
                                    )?;
                                    let u_down = load_resident_i8_matrix(
                                        &s,
                                        &c.k,
                                        &src,
                                        i,
                                        false,
                                        sh.exp_start,
                                        sh.local_exp,
                                        cfg.n_exp,
                                        dn_plan,
                                        stage,
                                    )?;
                                    let tracker = SlotTracker::new(cfg.n_exp, 0, TieredSlotPolicy::default());
                                    let um = UnifiedMoeLayer::new(None, u_up, u_down, tracker);
                                    n_res_unified += 1;
                                    MoeExperts::ResidentUnified(um)
                                } else {
                                    let rem_tiered = if explicit_exp_budget.is_some() && fits_vram {
                                        exp_budget = 0;
                                        layer_i8_need[i..].iter().filter(|&&b| b > 0).count().max(1)
                                    } else {
                                        rem_i8_from[i].max(1)
                                    };
                                    let m = load_tiered(cur_free, c, up_plan, dn_plan, stage, rem_tiered)?;
                                    n_tiered += 1;
                                    m
                                }
                            } else if let (Some(_), Some(c), Some((up_fb, dn_fb)), Some(stage)) =
                                (&i8_moe, &canon, &layer_i8_fallback[i], i8_stage.as_mut())
                            {
                                // Keep native Q5_0 fragment banks resident whenever they fit with runtime headroom
                                // (1.55x smaller than Q8_0: fits Cascade-3 Q4_K_S TP1 on a single 24 GiB GPU);
                                // otherwise fall back seamlessly to UnifiedMoeLayer::Tiered.
                                let raw_need = layer_raw_need[i];
                                let cur_free = ctx.mem_get_info()?.0 as u64;
                                let ptr_tbl_rem =
                                    (2 * 3 * cfg.n_exp * std::mem::size_of::<u64>() * rem_i8_from[i].max(1)) as u64;
                                let fb_slot_bytes = (crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                    up_fb.repack_ty,
                                    up_fb.n_in,
                                    up_fb.n_out,
                                ) + crate::w4_marlin::W4MarlinKernels::i8tc_bytes(
                                    dn_fb.repack_ty,
                                    dn_fb.n_in,
                                    dn_fb.n_out,
                                )) as u64;
                                let raw_reserve = explicit_reserve.unwrap_or_else(|| {
                                    tiered_res_reserve(
                                        reserve,
                                        tiered_reserve,
                                        i8_scratch_est,
                                        state_reserve_est,
                                        min_kv_reserve,
                                        ptr_tbl_rem,
                                        fb_slot_bytes,
                                        cfg.top_k,
                                        sh.local_exp,
                                        rem_i8_from[i].saturating_sub(1),
                                    )
                                });
                                let fits_vram =
                                    cur_free > raw_need.saturating_add(rem_dense_after[i]).saturating_add(raw_reserve);
                                let fits_raw = if explicit_exp_budget.is_some() {
                                    raw_need <= exp_budget && fits_vram
                                } else {
                                    fits_vram
                                };
                                if fits_raw {
                                    if explicit_exp_budget.is_some() {
                                        exp_budget = exp_budget.saturating_sub(raw_need);
                                    }
                                    n_res_raw += 1;
                                    MoeExperts::ResidentRaw {
                                        up: load_bank(&s, &src, i, true, sh.exp_start, sh.local_exp, mx_exp, frag_exp)?,
                                        down: load_bank(
                                            &s,
                                            &src,
                                            i,
                                            false,
                                            sh.exp_start,
                                            sh.local_exp,
                                            mx_exp,
                                            frag_exp,
                                        )?,
                                    }
                                } else {
                                    let m = load_tiered(cur_free, c, up_fb, dn_fb, stage, rem_i8_from[i].max(1))?;
                                    n_tiered += 1;
                                    m
                                }
                            } else {
                                n_res_raw += 1;
                                MoeExperts::ResidentRaw {
                                    up: load_bank(&s, &src, i, true, sh.exp_start, sh.local_exp, mx_exp, frag_exp)?,
                                    down: load_bank(&s, &src, i, false, sh.exp_start, sh.local_exp, mx_exp, frag_exp)?,
                                }
                            }
                        };
                        LayerW::Moe(MoeW {
                            norm,
                            router,
                            bias: v(K::RouterBias)?,
                            experts,
                            up_sh,
                            down_sh,
                            up_sh_ptrs: None,
                            down_sh_ptrs: None,
                        })
                    }
                    NhKind::Mlp => {
                        ord.push(0);
                        LayerW::Mlp(MlpW {
                            norm,
                            up: wd_rows(K::Up, &[(sh.mlp_ff_start, sh.mlp_ff_start + sh.mlp_ff)])?,
                            down: wd_cols(K::Down, sh.mlp_ff_start, sh.mlp_ff_start + sh.mlp_ff)?,
                        })
                    }
                };
                layers.push(layer);
                if (i + 1) % 8 == 0 || i + 1 == n {
                    tracing::info!("Nemotron-H [rank {gi}/{world}]: loaded {}/{n} layers", i + 1);
                }
            }
            drop(i8_stage);
            if n_tiered > 0 {
                any_tiered_moe = true;
                min_tiered_seqs = min_tiered_seqs.min(rank_tiered_seqs);
            }
            if n_res_unified > 0 || n_tiered > 0 {
                tracing::info!(
                    rank = gi,
                    resident_unified = n_res_unified,
                    tiered = n_tiered,
                    raw_fallback = n_res_raw,
                    "Nemotron-H: UnifiedMoeLayer expert setup complete"
                );
            }

            if let Some(c) = &canon {
                let mut net_extra = 0usize;
                let mut peak_one = 0usize;
                let mut account = |w: &QuantWeight| {
                    let est = canon_repack_bytes(w);
                    if est > 0 {
                        net_extra = net_extra.saturating_add(est.saturating_sub(w.bytes.len()));
                        peak_one = peak_one.max(est);
                    }
                };
                if let Some(lm) = lm_head.as_ref() {
                    account(lm);
                }
                for lw in &layers {
                    match lw {
                        LayerW::Mamba(mw) => {
                            account(&mw.in_proj);
                            account(&mw.out_proj);
                        }
                        LayerW::Attn(aw) => {
                            account(&aw.q);
                            account(&aw.k);
                            account(&aw.v);
                            account(&aw.o);
                        }
                        LayerW::Moe(mw) => {
                            if let Some(w) = mw.up_sh.as_ref() {
                                account(w);
                            }
                            if let Some(w) = mw.down_sh.as_ref() {
                                account(w);
                            }
                        }
                        LayerW::Mlp(mw) => {
                            account(&mw.up);
                            account(&mw.down);
                        }
                    }
                }
                let extra = net_extra.saturating_add(peak_one);
                let repack_guard = if n_tiered > 0 {
                    tiered_reserve
                        .saturating_add(state_bytes_rank.saturating_mul(rank_tiered_seqs as u64))
                        .saturating_add(min_kv_reserve)
                        .max(512u64 << 20)
                } else {
                    512u64 << 20
                };
                let fits = ctx
                    .mem_get_info()
                    .is_ok_and(|(free, _)| (free as u64) > (extra as u64).saturating_add(repack_guard));
                if fits {
                    let mut n_rep = 0usize;
                    let t0 = std::time::Instant::now();
                    let mut try_rep = |w: &mut QuantWeight| -> Result<()> {
                        if !w.n_in.is_multiple_of(32) {
                            return Ok(());
                        }
                        let old_ptr = w.bytes.device_ptr(&s).0;
                        if c.repack(&s, w)? {
                            dense_frag.borrow_mut().remove(&old_ptr);
                            n_rep += 1;
                        }
                        Ok(())
                    };
                    if let Some(lm) = lm_head.as_mut() {
                        try_rep(lm)?;
                    }
                    for lw in &mut layers {
                        match lw {
                            LayerW::Mamba(mw) => {
                                try_rep(&mut mw.in_proj)?;
                                try_rep(&mut mw.out_proj)?;
                            }
                            LayerW::Attn(aw) => {
                                try_rep(&mut aw.q)?;
                                try_rep(&mut aw.k)?;
                                try_rep(&mut aw.v)?;
                                try_rep(&mut aw.o)?;
                            }
                            LayerW::Moe(mw) => {
                                if let Some(w) = mw.up_sh.as_mut() {
                                    try_rep(w)?;
                                    if let Some(t) = w.i8tc.as_ref() {
                                        if !t.is_sb
                                            && !w.has_out_scale()
                                            && t.n_out > 0
                                            && t.n_out.is_multiple_of(64)
                                            && (t.kind as usize) < 21
                                        {
                                            let p0 = s.clone_htod(&[t.p0.device_ptr(&s).0])?;
                                            let p1 = s.clone_htod(&[t.p1.device_ptr(&s).0])?;
                                            let p2 = match t.p2.as_ref() {
                                                Some(b) => Some(s.clone_htod(&[b.device_ptr(&s).0])?),
                                                None => None,
                                            };
                                            mw.up_sh_ptrs = Some((p0, p1, p2));
                                        }
                                    }
                                }
                                if let Some(w) = mw.down_sh.as_mut() {
                                    try_rep(w)?;
                                    if let Some(t) = w.i8tc.as_ref() {
                                        if !t.is_sb
                                            && !w.has_out_scale()
                                            && t.n_out > 0
                                            && t.n_out.is_multiple_of(64)
                                            && matches!(
                                                t.kind,
                                                crate::w4_marlin::I8tcKind::Q4K
                                                    | crate::w4_marlin::I8tcKind::Q5_0
                                                    | crate::w4_marlin::I8tcKind::Q5_1
                                            )
                                        {
                                            let p0 = s.clone_htod(&[t.p0.device_ptr(&s).0])?;
                                            let p1 = s.clone_htod(&[t.p1.device_ptr(&s).0])?;
                                            let p2 = match t.p2.as_ref() {
                                                Some(b) => Some(s.clone_htod(&[b.device_ptr(&s).0])?),
                                                None => None,
                                            };
                                            mw.down_sh_ptrs = Some((p0, p1, p2));
                                        }
                                    }
                                }
                            }
                            LayerW::Mlp(mw) => {
                                try_rep(&mut mw.up)?;
                                try_rep(&mut mw.down)?;
                            }
                        }
                    }
                    if n_rep > 0 {
                        s.synchronize()?;
                        tracing::info!(
                            rank = gi,
                            repacked = n_rep,
                            ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1e3),
                            "Nemotron-H: canonical TLLM-INT8/W4/Compact-U8/W8 dense repack complete"
                        );
                    }
                }
            }

            let (ne, tk) = (cfg.n_exp.max(1), cfg.top_k.max(1));
            let moe_ff = cfg.moe_ff.max(32);
            let dec_pairs = 64 * tk;
            let moe_bufs = MoeScratch {
                z_act: s.alloc_zeros::<u8>(64 * DENSE_MAX_K.div_ceil(32).max(h.div_ceil(32)) * 40)?,
                counts: s.alloc_zeros::<u32>(ne.max(1024))?,
                pairs: s.alloc_zeros::<u32>(ne.max(1024) * 64)?,
                active: s.alloc_zeros::<u32>(ne.max(1024))?,
                n_active: s.alloc_zeros::<u32>(1)?,
                inter_act: s.alloc_zeros::<u8>(dec_pairs * moe_ff.div_ceil(32) * 40)?,
                i8_perm: s.alloc_zeros::<u32>(dec_pairs)?,
                i8_tiles: s.alloc_zeros::<u32>((ne + dec_pairs.div_ceil(16) + 1) * 4)?,
                i8_tmeta: s.alloc_zeros::<u32>(4)?,
                i8_inter: s.alloc_zeros::<f32>(dec_pairs * moe_ff)?,
            };
            // Placeholder 1-block pool replaced uniformly once every rank's free VRAM is known.
            let dummy_kv = PagedKvPool::allocate(&s, 1, block_size, vec![kv_dim_per_rank; cfg.n_attn()], kv_dtype)?;
            ranks.push(NhRank {
                rank: gi,
                world,
                cfg: cfg.clone(),
                shard: sh,
                top_ids: RefCell::new(s.alloc_zeros::<u32>(max_rows * tk)?),
                top_w: RefCell::new(s.alloc_zeros::<f32>(max_rows * tk)?),
                moe_bufs: RefCell::new(moe_bufs),
                x_act: RefCell::new(s.alloc_zeros::<u8>(64 * h.div_ceil(32) * 40)?),
                dense_frag: dense_frag.into_inner(),
                zero_ids: s.alloc_zeros::<u32>(64)?,
                ones_w: s.clone_htod(&[1.0f32; 64])?,
                ssd_s: RefCell::new(s.alloc_zeros::<f32>(1)?),
                ssd_d: RefCell::new(s.alloc_zeros::<f32>(1)?),
                ar_acc: RefCell::new(s.alloc_zeros::<f32>(1)?),
                ar_recv: RefCell::new(s.alloc_zeros::<f32>(1)?),
                lm_logits: RefCell::new(s.alloc_zeros::<f32>(1)?),
                lm_ids: RefCell::new(s.alloc_zeros::<u32>(1)?),
                pinned: RefCell::new(PinnedHostArena::with_capacity(ctx, 256 << 10)),
                s,
                k,
                nk,
                gm: gms[gi].clone(),
                canon,
                i8_moe,
                embd,
                out_norm,
                lm_head,
                layers,
                ord,
                kv_pool: RefCell::new(dummy_kv),
                slabs: HashMap::new(),
                free_slabs: Vec::new(),
                snaps: HashMap::new(),
                free_snaps: Vec::new(),
                verify_ring: None,
                verify_ring_owner: None,
                pool: RefCell::new(HashMap::new()),
                rows_cap: Cell::new(0),
                dec_graphs: RefCell::new(HashMap::new()),
                dflash: None,
            });
        }

        // Size one uniform paged KV pool across all ranks so `block_table` ids match everywhere.
        let mut min_budget = u64::MAX;
        let mut any_free = false;
        let req_per_gpu = if opts.kv_bytes_budget == 0 || kv_replicated || world == 1 {
            opts.kv_bytes_budget
        } else {
            opts.kv_bytes_budget / world as u64
        };
        let tiered_kv_overhead =
            std::env::var("TLLM_NH_TIERED_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20;
        for gi in 0..world {
            let state_bytes = shards[gi].state_floats(&cfg) * 4;
            let reserve = if any_tiered_moe {
                state_bytes as u64 * min_tiered_seqs.max(1) as u64 + tiered_kv_overhead
            } else {
                state_bytes as u64 * opts.max_seqs.max(1) as u64 + (2u64 << 30)
            };
            let free_budget = tp.ctxs[gi].mem_get_info().ok().map(|(f, _)| {
                let f = (f as f64 * 0.92) as u64;
                if same_gpu {
                    f / world as u64
                } else {
                    f
                }
            });
            if free_budget.is_some() {
                any_free = true;
            }
            let b = match (req_per_gpu, free_budget) {
                (0, Some(f)) => f.saturating_sub(reserve) / 2,
                (b, Some(f)) => b.min(f.saturating_sub(reserve)),
                (b, None) => b,
            };
            min_budget = min_budget.min(b);
        }
        let budget = if any_free || opts.kv_bytes_budget > 0 { min_budget } else { 0 };
        let num_blocks = if cfg.n_attn() == 0 {
            64
        } else if budget == 0 {
            if any_free {
                // Tight VRAM (`free <= reserve`, e.g. Cascade-3 TP1 with 64-seq recurrent state):
                // allocate a compact KV pool (~64 MiB, enough for 32+ concurrent decode prompts)
                // instead of falling back to 32,768 blocks (3.0 GiB) and OOMing at B=32.
                ((64usize << 20) / bytes_per_block.max(1)).clamp(64, 1024)
            } else {
                ((opts.max_context / block_size + 1) * 16).clamp(64, 32768)
            }
        } else {
            ((budget as usize) / bytes_per_block).clamp(64, 1 << 20)
        };
        let mut ar_cells = Vec::with_capacity(world);
        for (gi, r) in ranks.iter_mut().enumerate() {
            tp.ctxs[gi].bind_to_thread()?;
            let kv_dims = vec![r.shard.kv_dim; cfg.n_attn()];
            *r.kv_pool.borrow_mut() = PagedKvPool::allocate(&r.s, num_blocks, block_size, kv_dims, kv_dtype)?;
            ar_cells.push(SyncCell::new(r.s.alloc_zeros::<f32>(1)?));
        }
        let state_bytes_per_rank = shards[0].state_floats(&cfg) * 4;
        tracing::info!(
            "Nemotron-H TP{world}: {} Mamba + {} attention layers (kv_replicated={kv_replicated}), \
             {num_blocks} KV blocks x {block_size} tokens ({:.1} GiB/GPU), \
             recurrent state {:.1} MiB/seq/GPU",
            cfg.n_mamba(),
            cfg.n_attn(),
            (num_blocks * bytes_per_block) as f64 / (1u64 << 30) as f64,
            state_bytes_per_rank as f64 / (1u64 << 20) as f64
        );

        Ok(Self {
            cfg,
            tp,
            ranks,
            ar_cells,
            seq_len: HashMap::new(),
            pending_meta: HashMap::new(),
            rows_cap: 0,
            dec_graph_states: HashMap::new(),
            has_tiered_moe: any_tiered_moe,
            max_rows,
            num_kv_blocks: num_blocks,
            kv_block_size: block_size,
        })
    }

    // ---- scratch & state management --------------------------------------------------------

    fn ensure_rows(&mut self, m: usize) -> Result<()> {
        if m <= self.rows_cap {
            return Ok(());
        }
        let new_cap = m.max(64).next_power_of_two();
        self.dec_graph_states.clear();
        self.rows_cap = new_cap;
        let h = self.cfg.hidden;
        let w = self.tp.world();
        let ar_len = (new_cap * h).max(1);
        let recv_len = if w > 1 { ar_len.div_ceil(w).next_multiple_of(64) * (w - 1) } else { 1 };
        for (gi, r) in self.ranks.iter_mut().enumerate() {
            self.tp.ctxs[gi].bind_to_thread()?;
            r.dec_graphs.borrow_mut().clear();
            r.pool.borrow_mut().clear();
            r.rows_cap.set(new_cap);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
            *unsafe { &mut *self.ar_cells[gi].get() } = r.s.alloc_zeros::<f32>(ar_len)?;
            if w > 1 {
                *r.ar_acc.borrow_mut() = r.s.alloc_zeros::<f32>(ar_len)?;
                *r.ar_recv.borrow_mut() = r.s.alloc_zeros::<f32>(recv_len)?;
            }
        }
        Ok(())
    }

    fn ensure_routing_scratch(&mut self, m: usize) -> Result<()> {
        let tk = self.cfg.top_k.max(1);
        let need = m * tk;
        if self.ranks[0].top_ids.borrow().len() >= need {
            return Ok(());
        }
        self.dec_graph_states.clear();
        for (gi, r) in self.ranks.iter_mut().enumerate() {
            self.tp.ctxs[gi].bind_to_thread()?;
            r.dec_graphs.borrow_mut().clear();
            *r.top_ids.borrow_mut() = r.s.alloc_zeros::<u32>(need)?;
            *r.top_w.borrow_mut() = r.s.alloc_zeros::<f32>(need)?;
        }
        Ok(())
    }

    fn ensure_state(&mut self, seq: SeqId, start_pos: usize) -> Result<()> {
        let have = self.seq_len.contains_key(&seq);
        if !have {
            let state_floats = self.ranks[0].shard.state_floats(&self.cfg).max(1);
            for (gi, r) in self.ranks.iter_mut().enumerate() {
                self.tp.ctxs[gi].bind_to_thread()?;
                let slab = if let Some(mut s) = r.free_slabs.pop() {
                    r.s.memset_zeros(&mut s)?;
                    s
                } else {
                    r.s.alloc_zeros::<f32>(state_floats)?
                };
                r.slabs.insert(seq, slab);
            }
            self.seq_len.insert(seq, 0);
        }
        let cur = self.seq_len[&seq];
        if cur == start_pos {
            return Ok(());
        }
        if start_pos == 0 {
            for (gi, r) in self.ranks.iter_mut().enumerate() {
                self.tp.ctxs[gi].bind_to_thread()?;
                if let Some(slab) = r.slabs.get_mut(&seq) {
                    r.s.memset_zeros(slab)?;
                }
            }
            self.seq_len.insert(seq, 0);
            return Ok(());
        }
        bail!(
            "Nemotron-H recurrent state of seq {seq} is at position {cur} but the forward starts at {start_pos}: \
             it cannot be rebuilt from a prefix-cache hit (run with prefix caching off)"
        )
    }

    fn snapshot_all(&mut self, seq: SeqId) -> Result<()> {
        for (gi, r) in self.ranks.iter_mut().enumerate() {
            self.tp.ctxs[gi].bind_to_thread()?;
            let slab = &r.slabs[&seq];
            let slab_len = slab.len();
            let reuse_existing = r.snaps.get(&seq).is_some_and(|s| s.len() == slab_len);
            if reuse_existing {
                let snap = r.snaps.get_mut(&seq).unwrap();
                r.s.memcpy_dtod(slab, snap)?;
            } else {
                let mut snap = match r.free_snaps.pop() {
                    Some(s) if s.len() == slab_len => s,
                    _ => r.s.alloc_zeros::<f32>(slab_len)?,
                };
                r.s.memcpy_dtod(slab, &mut snap)?;
                if let Some(old) = r.snaps.insert(seq, snap) {
                    r.free_snaps.push(old);
                }
            }
        }
        Ok(())
    }

    fn remove_seq_state(&mut self, seq: SeqId) {
        self.seq_len.remove(&seq);
        self.pending_meta.remove(&seq);
        if let Some(df_cell) = self.ranks[0].dflash.as_ref() {
            df_cell.borrow_mut().draft.release(seq);
        }
        for r in &mut self.ranks {
            if let Some(slab) = r.slabs.remove(&seq) {
                r.free_slabs.push(slab);
            }
            if let Some(snap) = r.snaps.remove(&seq) {
                r.free_snaps.push(snap);
            }
            if r.verify_ring_owner == Some(seq) {
                r.verify_ring_owner = None;
            }
        }
    }
}

impl NhRank {
    // ---- scratch buffers -------------------------------------------------------------------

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

    fn norm(&self, b: &Batch, x: &CudaSlice<f32>, w: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let h = self.cfg.hidden;
        let mut out = self.buf(h)?;
        self.k.rms_norm(&mut out, x, w, self.cfg.eps, b.m as u32, h as u32)?;
        Ok(out)
    }

    fn proj(&self, b: &Batch, w: &QuantWeight, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.proj_a(b, w, x, None)
    }

    /// [`Self::proj`] reusing the `ActQ8` quantization `act` of `x` where the kernel takes one.
    fn proj_a(
        &self,
        b: &Batch,
        w: &QuantWeight,
        x: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
    ) -> Result<CudaSlice<f32>> {
        let mut out = self.buf(w.n_out)?;
        self.proj_into_a(b, w, x, act, &mut out)?;
        Ok(out)
    }

    /// Compute `out = x @ w^T` into a caller-supplied buffer (reusing `ActQ8` `act` when available).
    fn proj_into_a(
        &self,
        b: &Batch,
        w: &QuantWeight,
        x: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        if let Some(c) = &self.canon {
            if c.try_matmul(&self.k, w, out, x, act, b.m as u32)? {
                return Ok(());
            }
        }
        let dm = nh_dense_min();
        if dm > 0 && (dm..=crate::moe::MAX_TOKENS).contains(&b.m) && !self.dense_frag.is_empty() {
            if let Some(fd) = self.dense_frag.get(&w.bytes.device_ptr(&self.s).0) {
                let mut sc = self.moe_bufs.borrow_mut();
                let sc = &mut *sc;
                self.gm.dense(
                    &self.s,
                    out,
                    x,
                    &fd.ptr,
                    &self.zero_ids,
                    &self.ones_w,
                    w.n_out as u32,
                    w.n_in as u32,
                    GgmlType::Q8_0,
                    b.m,
                    crate::moe::MoeBufs {
                        z_act: &mut sc.z_act,
                        exp_counts: &mut sc.counts,
                        exp_pairs: &mut sc.pairs,
                        active: &mut sc.active,
                        n_active: &mut sc.n_active,
                        inter_act: &mut sc.inter_act,
                    },
                )?;
                return Ok(());
            }
        }
        w.matmul(&self.k, out, x, act, b.m as u32)?;
        Ok(())
    }

    // ---- mixers (each writes its partial/full output `[m, hidden]` into `out`) -------------

    fn run_mamba(
        &self,
        b: &Batch,
        w: &MambaW,
        j: usize,
        normed: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let c = &self.cfg;
        let sh = &self.shard;
        let (m, p_dim, cd, di) = (b.m, sh.proj_dim, sh.conv_dim, sh.d_inner);
        ensure!(w.in_proj.n_out == p_dim, "in_proj width {} != {p_dim}", w.in_proj.n_out);
        self.lap("pre");
        let proj = self.proj_a(b, &w.in_proj, normed, act)?;
        self.lap("in_proj");
        let ni = b.n_items;
        let conv_ptrs = b.conv_ptrs.slice(j * ni..(j + 1) * ni);
        let ssm_ptrs = b.ssm_ptrs.slice(j * ni..(j + 1) * ni);
        let s = &self.nk.s;

        let mut xbc = self.buf(cd)?;
        let all_len1 = b.m == ni && b.ring_base.is_none();
        {
            let (cdu, ku, pu, xo) = (cd as u32, c.conv_k as u32, p_dim as u32, di as u32);
            if let (true, Some(f_m1)) = (all_len1, self.nk.conv_silu_state_m1.as_ref()) {
                let mut lb = s.launch_builder(f_m1);
                lb.arg(&mut xbc).arg(&proj).arg(&w.conv_w).arg(&w.conv_b).arg(&conv_ptrs);
                lb.arg(&b.item_start).arg(&cdu).arg(&ku).arg(&pu).arg(&xo);
                let cfg = LaunchConfig {
                    grid_dim: ((cd as u32).div_ceil(128), ni as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                unsafe { lb.launch(cfg) }?;
            } else {
                let mut lb = s.launch_builder(&self.nk.conv);
                lb.arg(&mut xbc).arg(&proj).arg(&w.conv_w).arg(&w.conv_b).arg(&conv_ptrs);
                lb.arg(&b.chunk_item).arg(&b.chunk_t0).arg(&b.chunk_len).arg(&b.item_start);
                lb.arg(&cdu).arg(&ku).arg(&pu).arg(&xo);
                let cfg = LaunchConfig {
                    grid_dim: ((cd as u32).div_ceil(128), b.n_chunks as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                unsafe { lb.launch(cfg) }?;
                if let (Some(ring_base), 1) = (b.ring_base, ni) {
                    let per_layer_words = (sh.conv_floats(c) + sh.ssm_words(c)) as u64;
                    let layer_conv_ptr = ring_base + j as u64 * per_layer_words * 4;
                    let stride_w = b.ring_stride_words as u32;
                    let mut lb = s.launch_builder(&self.nk.conv_state_ring);
                    lb.arg(&proj)
                        .arg(&conv_ptrs)
                        .arg(&b.item_start)
                        .arg(&b.item_len)
                        .arg(&layer_conv_ptr)
                        .arg(&stride_w)
                        .arg(&cdu)
                        .arg(&ku)
                        .arg(&pu)
                        .arg(&xo);
                    let cfg = LaunchConfig {
                        grid_dim: ((cd as u32).div_ceil(128), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&self.nk.conv_state);
                    lb.arg(&proj)
                        .arg(&conv_ptrs)
                        .arg(&b.item_start)
                        .arg(&b.item_len)
                        .arg(&cdu)
                        .arg(&ku)
                        .arg(&pu)
                        .arg(&xo);
                    let cfg = LaunchConfig {
                        grid_dim: ((cd as u32).div_ceil(128), ni as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                }
            }
        }
        self.lap("conv");
        let mut y = self.buf(di)?;
        {
            let (hu, hdu, nsu, gu, cdu, pu, dto, diu) = (
                sh.m_heads as u32,
                c.m_head_dim as u32,
                c.n_state as u32,
                sh.groups as u32,
                cd as u32,
                p_dim as u32,
                (di + cd) as u32,
                di as u32,
            );
            let block = (c.m_head_dim as u32 * 2, 1, 1);
            if !b.chunked_ssm {
                if let (true, Some(f_m1)) =
                    (all_len1 && c.n_state == 128 && c.m_head_dim.is_multiple_of(4), self.nk.ssm_m1.as_ref())
                {
                    let mut lb = s.launch_builder(f_m1);
                    lb.arg(&mut y).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a).arg(&w.d).arg(&ssm_ptrs);
                    lb.arg(&b.item_start);
                    lb.arg(&hu).arg(&hdu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg = LaunchConfig {
                        grid_dim: (hu * (hdu >> 2), ni as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                } else if let (Some(ring_base), 1) = (b.ring_base, ni) {
                    let per_layer_words = (sh.conv_floats(c) + sh.ssm_words(c)) as u64;
                    let layer_ssm_ptr = ring_base + (j as u64 * per_layer_words + sh.conv_floats(c) as u64) * 4;
                    let stride_w = b.ring_stride_words as u32;
                    let mut lb = s.launch_builder(&self.nk.ssm_ring);
                    lb.arg(&mut y).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a).arg(&w.d).arg(&ssm_ptrs);
                    lb.arg(&b.item_start).arg(&b.item_len);
                    lb.arg(&layer_ssm_ptr).arg(&stride_w);
                    lb.arg(&hu).arg(&hdu).arg(&nsu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg = LaunchConfig { grid_dim: (hu, 1, 1), block_dim: block, shared_mem_bytes: 0 };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&self.nk.ssm);
                    lb.arg(&mut y).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a).arg(&w.d).arg(&ssm_ptrs);
                    lb.arg(&b.item_start).arg(&b.item_len);
                    lb.arg(&hu).arg(&hdu).arg(&nsu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg = LaunchConfig { grid_dim: (hu, ni as u32, 1), block_dim: block, shared_mem_bytes: 0 };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                }
            } else {
                let mut sb = self.ssd_s.borrow_mut();
                let mut db = self.ssd_d.borrow_mut();
                let nc = b.n_chunks as u32;
                let per_head = (c.m_head_dim * c.n_state) as u32;
                let tc = nh_ssd_tc()
                    && c.m_head_dim == 64
                    && c.n_state == 128
                    && nh_chunk() <= 64
                    && self.nk.ssd_state.is_some()
                    && self.nk.ssd_scan.is_some();
                // 1. per-chunk final state from a zero initial state (+ chunk decay)
                if let (true, Some(f)) = (tc, self.nk.ssd_state.as_ref()) {
                    let mut lb = s.launch_builder(f);
                    lb.arg(&mut *sb).arg(&mut *db).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a);
                    lb.arg(&b.chunk_row0).arg(&b.chunk_len);
                    lb.arg(&hu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg = LaunchConfig {
                        grid_dim: (hu, nc, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: SSD_STATE_SMEM,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&self.nk.chunk_state);
                    lb.arg(&mut *sb).arg(&mut *db).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a);
                    lb.arg(&b.chunk_row0).arg(&b.chunk_len);
                    lb.arg(&hu).arg(&hdu).arg(&nsu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg = LaunchConfig { grid_dim: (hu, nc, 1), block_dim: block, shared_mem_bytes: 0 };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                }
                // 2. carry the state across the chunks of every item (updates the item states)
                let mut lb = s.launch_builder(&self.nk.chunk_combine);
                lb.arg(&mut *sb).arg(&*db).arg(&ssm_ptrs).arg(&b.item_first_chunk).arg(&b.item_n_chunks);
                lb.arg(&hu).arg(&per_head);
                let cfg = LaunchConfig {
                    grid_dim: ((hu * per_head).div_ceil(256), ni as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                unsafe { lb.launch(cfg) }?;
                // 3. per-chunk outputs from the carried-in state
                if let (true, Some(f)) = (tc, self.nk.ssd_scan.as_ref()) {
                    let mut lb = s.launch_builder(f);
                    lb.arg(&mut y).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a).arg(&w.d).arg(&*sb);
                    lb.arg(&b.chunk_row0).arg(&b.chunk_len);
                    lb.arg(&hu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg =
                        LaunchConfig { grid_dim: (hu, nc, 1), block_dim: (256, 1, 1), shared_mem_bytes: SSD_SCAN_SMEM };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&self.nk.chunk_scan);
                    lb.arg(&mut y).arg(&xbc).arg(&proj).arg(&w.dt_bias).arg(&w.a).arg(&w.d).arg(&*sb);
                    lb.arg(&b.chunk_row0).arg(&b.chunk_len);
                    lb.arg(&hu).arg(&hdu).arg(&nsu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
                    let cfg = LaunchConfig { grid_dim: (hu, nc, 1), block_dim: block, shared_mem_bytes: 0 };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                    unsafe { lb.launch(cfg) }?;
                }
            }
        }
        self.lap("ssm");
        self.give(xbc);
        let gs_usize = di / sh.groups;
        let need_act = m * (di / 32) * 40;
        let out_uses_q8 = w.out_proj.uses_dp4a()
            && gs_usize <= 2048
            && gs_usize.is_multiple_of(32)
            && di.is_multiple_of(32)
            && self.nk.gate_norm_q8.is_some()
            && self.moe_bufs.borrow().z_act.len() >= need_act;
        if out_uses_q8 {
            let mut sc = self.moe_bufs.borrow_mut();
            let null_ptr: u64 = 0;
            {
                let (diu, gs, pu, zo, eps) = (di as u32, gs_usize as u32, p_dim as u32, 0u32, c.eps);
                let mut lb = s.launch_builder(self.nk.gate_norm_q8.as_ref().expect("checked"));
                lb.arg(&mut sc.z_act)
                    .arg(&null_ptr)
                    .arg(&y)
                    .arg(&proj)
                    .arg(&w.gnorm)
                    .arg(&diu)
                    .arg(&gs)
                    .arg(&pu)
                    .arg(&zo)
                    .arg(&eps);
                let cfg = LaunchConfig {
                    grid_dim: (m as u32, sh.groups as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                unsafe { lb.launch(cfg) }?;
            }
            self.lap("gate_norm");
            self.give(y);
            self.give(proj);
            let done = if let Some(can) = &self.canon {
                can.try_matmul(&self.k, &w.out_proj, out, normed, Some(&sc.z_act), b.m as u32)?
            } else {
                false
            };
            if !done {
                w.out_proj.matmul(&self.k, out, normed, Some(&sc.z_act), b.m as u32)?;
            }
            self.lap("out_proj");
        } else {
            let mut yn = self.buf(di)?;
            {
                let (diu, gs, pu, zo, eps) = (di as u32, gs_usize as u32, p_dim as u32, 0u32, c.eps);
                let mut lb = s.launch_builder(&self.nk.gate_norm);
                lb.arg(&mut yn).arg(&y).arg(&proj).arg(&w.gnorm).arg(&diu).arg(&gs).arg(&pu).arg(&zo).arg(&eps);
                let cfg = LaunchConfig {
                    grid_dim: (m as u32, sh.groups as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                unsafe { lb.launch(cfg) }?;
            }
            self.lap("gate_norm");
            self.give(y);
            self.give(proj);
            self.proj_into_a(b, &w.out_proj, &yn, None, out)?;
            self.lap("out_proj");
            self.give(yn);
        }
        Ok(())
    }

    fn run_attn(
        &self,
        b: &Batch,
        w: &AttnW,
        a: usize,
        normed: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let c = &self.cfg;
        let sh = &self.shard;
        let (m, hd) = (b.m, c.attn_hd);
        let q_dim = sh.q_dim;
        let q = self.proj_a(b, &w.q, normed, act)?;
        let kk = self.proj_a(b, &w.k, normed, act)?;
        let vv = self.proj_a(b, &w.v, normed, act)?;
        self.lap("attn_qkv");
        let mut attn = self.buf(q_dim)?;
        let scale = 1.0 / (hd as f32).sqrt();
        {
            let mut pool = self.kv_pool.borrow_mut();
            pool.write_layer(&self.k, a, &kk, &vv, &b.slots, m as u32)?;
            let (bs, dt) = (pool.block_size as u32, pool.dtype.code());
            if b.all_decode || b.verify_decode_attn {
                self.k.paged_attn_decode(
                    &mut attn,
                    &q,
                    &pool.k_pools[a],
                    &pool.v_pools[a],
                    &b.btables,
                    &b.seq_lens,
                    b.m as u32,
                    b.max_blocks as u32,
                    bs,
                    sh.n_q as u32,
                    sh.n_kv as u32,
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
                            sh.n_q as u32,
                            sh.n_kv as u32,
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
                            sh.n_q as u32,
                            sh.n_kv as u32,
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
        self.lap("attn_core");
        for t in [q, kk, vv] {
            self.give(t);
        }
        self.proj_into_a(b, &w.o, &attn, None, out)?;
        self.lap("attn_o");
        self.give(attn);
        Ok(())
    }

    fn run_moe(
        &self,
        b: &Batch,
        w: &MoeW,
        normed: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let c = &self.cfg;
        let sh = &self.shard;
        let (m, h, ne, tk) = (b.m, c.hidden, c.n_exp, c.top_k);
        self.lap("pre");
        let mut logits = self.buf(ne)?;
        w.router.matmul(&self.k, &mut logits, normed, None, m as u32)?;
        let mut ids = self.top_ids.borrow_mut();
        let mut tw = self.top_w.borrow_mut();
        self.k.moe_route_topk(
            &mut ids,
            &mut tw,
            &logits,
            Some(&w.bias),
            m as u32,
            ne as u32,
            tk as u32,
            true,
            c.route_norm,
            false,
            c.route_scale,
        )?;
        self.give(logits);
        self.lap("route");
        // Wave 11E: for ResidentUnified + shared expert, run shared expert FIRST directly into `out`,
        // eliminating `memset_zeros(out)` (23x) + `shd` buffer + `add_assign` (23x) per token!
        let shared_first =
            matches!(w.experts, MoeExperts::ResidentUnified(_)) && w.up_sh.is_some() && w.down_sh.is_some();
        if shared_first {
            let up_sh = w.up_sh.as_ref().expect("checked");
            let down_sh = w.down_sh.as_ref().expect("checked");
            let mut fused_sh = false;
            if m == 1
                && crate::w4_marlin::I8MoeKernels::sqrelu_q8_enabled()
                && down_sh.i8tc.is_some()
                && !down_sh.has_out_scale()
            {
                if let (Some(i8m), Some(t), Some((p0, p1, p2)), Some(act_in), Some(can)) =
                    (self.i8_moe.as_ref(), up_sh.i8tc.as_ref(), w.up_sh_ptrs.as_ref(), act, self.canon.as_ref())
                {
                    let need_z = (sh.shared_ff / 32) * 40;
                    {
                        let mut sc = self.moe_bufs.borrow_mut();
                        if sc.z_act.len() < need_z {
                            sc.z_act = self.s.alloc_zeros::<u8>(need_z)?;
                        }
                        i8m.launch_m1_sqrelu_q8(
                            &self.s,
                            t.kind,
                            &mut sc.z_act,
                            act_in,
                            &self.zero_ids,
                            p0,
                            p1,
                            p2.as_ref(),
                            t.n_in,
                            t.n_out,
                            1,
                            false,
                        )?;
                    }
                    let sc = self.moe_bufs.borrow();
                    if let (Some(dt), Some((dp0, dp1, dp2))) = (down_sh.i8tc.as_ref(), w.down_sh_ptrs.as_ref()) {
                        fused_sh = i8m.try_launch_m1x4(
                            &self.s,
                            dt.kind,
                            out,
                            &sc.z_act,
                            &self.zero_ids,
                            dp0,
                            dp1,
                            dp2.as_ref(),
                            None,
                            dt.n_in,
                            dt.n_out,
                            1,
                            false,
                            false,
                            1,
                        )?;
                    }
                    if !fused_sh {
                        fused_sh = can.try_matmul(&self.k, down_sh, out, normed, Some(&sc.z_act), 1)?;
                    }
                }
            }
            if !fused_sh {
                let mut sh_act = self.proj_a(b, up_sh, normed, act)?;
                self.k.sqrelu_inplace(&mut sh_act, 0.0, (m * sh.shared_ff) as u32)?;
                self.proj_into_a(b, down_sh, &sh_act, None, out)?;
                self.give(sh_act);
            }
            self.lap("shared");
        } else {
            self.s.memset_zeros(&mut out.slice_mut(0..m * h))?;
        }
        match &w.experts {
            MoeExperts::ResidentUnified(um) => {
                self.run_unified_resident_moe(um, &ids, &tw, normed, act, out, m)?;
            }
            MoeExperts::Tiered(unified) => {
                self.run_unified_tiered_moe(unified, &ids, &tw, normed, act, out, m)?;
            }
            MoeExperts::ResidentRaw { up, down } => {
                self.run_raw_moe(up, down, &ids, &tw, normed, act, out, m)?;
            }
        }
        drop((ids, tw));
        self.lap("experts");
        // Shared expert shard: out += down(relu(up(x))^2).
        if !shared_first {
            if let (Some(up_sh), Some(down_sh)) = (&w.up_sh, &w.down_sh) {
                let mut sh_act = self.proj_a(b, up_sh, normed, act)?;
                self.k.sqrelu_inplace(&mut sh_act, 0.0, (m * sh.shared_ff) as u32)?;
                let shd = self.proj(b, down_sh, &sh_act)?;
                self.give(sh_act);
                self.k.add_assign(out, &shd, (m * h) as u32)?;
                self.give(shd);
            }
            self.lap("shared");
        }
        Ok(())
    }

    /// Execute a single-copy GPU-resident [`UnifiedMoeLayer`]: `M=1` uses zero-sort `launch_m1`,
    /// `M>=2` uses `BM=16` `launch_grouped`. Zero cache lookup, zero `RefCell` borrow.
    #[allow(clippy::too_many_arguments)]
    fn run_unified_resident_moe(
        &self,
        um: &UnifiedMoeLayer,
        ids: &CudaSlice<u32>,
        tw: &CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let (h, ne, tk) = (c.hidden, c.n_exp, c.top_k);
        let i8m = self.i8_moe.as_ref().context("resident unified MoE requires I8MoeKernels")?;
        let n_pairs = m * tk;
        let mut sc = self.moe_bufs.borrow_mut();
        let sc = &mut *sc;
        if sc.i8_perm.len() < n_pairs {
            sc.i8_perm = self.s.alloc_zeros::<u32>(n_pairs)?;
        }
        let need_tiles = (ne + n_pairs.div_ceil(16) + 1) * 4;
        if sc.i8_tiles.len() < need_tiles {
            sc.i8_tiles = self.s.alloc_zeros::<u32>(need_tiles)?;
        }
        let need_inter = n_pairs * c.moe_ff;
        if sc.i8_inter.len() < need_inter {
            sc.i8_inter = self.s.alloc_zeros::<f32>(need_inter)?;
        }
        let need_inter_act = n_pairs * (c.moe_ff / 32) * 40;
        if sc.inter_act.len() < need_inter_act {
            sc.inter_act = self.s.alloc_zeros::<u8>(need_inter_act)?;
        }
        let act_in = if let Some(a) = act {
            a
        } else {
            let need_z = m * (h / 32) * 40;
            if sc.z_act.len() < need_z {
                sc.z_act = self.s.alloc_zeros::<u8>(need_z)?;
            }
            self.k.quantize_act_q8(&mut sc.z_act, normed, (m * h / 32) as u32)?;
            &sc.z_act
        };
        let (up_kind, up_in, up_out, up_p0, up_p1, up_p2) = um.up.active_ptrs();
        let (dn_kind, dn_in, dn_out, dn_p0, dn_p1, dn_p2) = um.down.active_ptrs();
        let use_zero_sort_multi = m >= 2
            && m <= crate::w4_marlin::I8MoeKernels::m1x2_max_m()
            && ne >= 64
            && crate::w4_marlin::I8MoeKernels::sqrelu_q8_enabled()
            && up_out > 0
            && up_out.is_multiple_of(64)
            && dn_out > 0
            && dn_out.is_multiple_of(64);
        if use_zero_sort_multi {
            i8m.launch_m1x2_sqrelu_q8_multi(
                &self.s,
                up_kind,
                &mut sc.inter_act,
                act_in,
                ids,
                up_p0,
                up_p1,
                up_p2,
                up_in,
                up_out,
                m,
                tk,
            )?;
            i8m.launch_m1x2_down_multi(
                &self.s,
                dn_kind,
                out,
                &sc.inter_act,
                ids,
                dn_p0,
                dn_p1,
                dn_p2,
                tw,
                dn_in,
                dn_out,
                m,
                tk,
            )?;
            return Ok(());
        }
        let max_tiles = if m == 1 {
            0
        } else {
            i8m.sort_pairs(&self.s, &mut sc.i8_perm, &mut sc.i8_tiles, &mut sc.i8_tmeta, ids, ne, n_pairs)?
        };
        let can_fuse_sqrelu = crate::w4_marlin::I8MoeKernels::sqrelu_q8_enabled()
            && ((m == 1 && up_out > 0 && up_out.is_multiple_of(64))
                || (m >= 2 && up_out > 0 && up_out.is_multiple_of(32)));
        if can_fuse_sqrelu {
            if m == 1 {
                i8m.launch_m1_sqrelu_q8(
                    &self.s,
                    up_kind,
                    &mut sc.inter_act,
                    act_in,
                    ids,
                    up_p0,
                    up_p1,
                    up_p2,
                    up_in,
                    up_out,
                    tk,
                    false,
                )?;
            } else {
                i8m.launch_grouped_sqrelu_q8(
                    &self.s,
                    up_kind,
                    &mut sc.inter_act,
                    act_in,
                    &sc.i8_tiles,
                    &sc.i8_tmeta,
                    &sc.i8_perm,
                    up_p0,
                    up_p1,
                    up_p2,
                    up_in,
                    up_out,
                    tk,
                    max_tiles,
                    false,
                )?;
            }
        } else {
            um.up.launch_with_world(
                i8m,
                &self.s,
                m,
                &mut sc.i8_inter,
                act_in,
                ids,
                &sc.i8_tiles,
                &sc.i8_tmeta,
                &sc.i8_perm,
                None,
                tk,
                max_tiles,
                false,
                false,
                self.world,
            )?;
            self.k.sqrelu_inplace(&mut sc.i8_inter, 0.0, need_inter as u32)?;
            self.k.quantize_act_q8(&mut sc.inter_act, &sc.i8_inter, (need_inter / 32) as u32)?;
        }
        um.down.launch_with_world(
            i8m,
            &self.s,
            m,
            out,
            &sc.inter_act,
            ids,
            &sc.i8_tiles,
            &sc.i8_tmeta,
            &sc.i8_perm,
            Some(tw),
            tk,
            max_tiles,
            true,
            true,
            self.world,
        )?;
        Ok(())
    }

    /// Execute a tiered [`UnifiedMoeLayer`] via [`UnifiedMoeLayer::run_waves`]: filters to experts
    /// owned by this rank (`exp_start..exp_start + local_exp`), uses zero-sort `launch_m1` at `M=1`
    /// and `BM=16` `launch_grouped` at `M>=2`, and splits cleanly into slot-sized waves when
    /// `active_unique > n_slots`.
    #[allow(clippy::too_many_arguments)]
    fn run_unified_tiered_moe(
        &self,
        unified: &RefCell<UnifiedMoeLayer>,
        ids: &CudaSlice<u32>,
        tw: &CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let sh = &self.shard;
        let (h, ne, tk) = (c.hidden, c.n_exp, c.top_k);
        let (e_lo, e_hi) = (sh.exp_start, sh.exp_start + sh.local_exp);
        let i8m = self.i8_moe.as_ref().context("tiered MoE requires I8MoeKernels")?;
        let n_pairs = m * tk;
        let need_tiles = (ne + n_pairs.div_ceil(16) + 1) * 4;
        let need_inter = n_pairs * c.moe_ff;
        let need_inter_act = n_pairs * (c.moe_ff / 32) * 40;
        {
            let mut sc = self.moe_bufs.borrow_mut();
            if sc.i8_perm.len() < n_pairs {
                sc.i8_perm = self.s.alloc_zeros::<u32>(n_pairs)?;
            }
            if sc.i8_tiles.len() < need_tiles {
                sc.i8_tiles = self.s.alloc_zeros::<u32>(need_tiles)?;
            }
            if sc.i8_inter.len() < need_inter {
                sc.i8_inter = self.s.alloc_zeros::<f32>(need_inter)?;
            }
            if sc.inter_act.len() < need_inter_act {
                sc.inter_act = self.s.alloc_zeros::<u8>(need_inter_act)?;
            }
            if act.is_none() {
                let need_z = m * (h / 32) * 40;
                if sc.z_act.len() < need_z {
                    sc.z_act = self.s.alloc_zeros::<u8>(need_z)?;
                }
                self.k.quantize_act_q8(&mut sc.z_act, normed, (m * h / 32) as u32)?;
            }
        }
        self.s.synchronize()?;
        let ids_u32 = self.s.clone_dtoh(&ids.slice(0..n_pairs))?;
        let active_eids: Vec<usize> =
            ids_u32.iter().map(|&e| e as usize).filter(|&e| (e_lo..e_hi).contains(&e)).collect();
        if active_eids.is_empty() {
            return Ok(());
        }
        let mut wts_host: Option<Vec<f32>> = None;
        let mut um = unified.borrow_mut();
        let mut first_wave = true;
        um.run_waves(&self.s, &active_eids, &[], |um_ref, plan| {
            let multi_wave = !first_wave || !plan.deferred_wave.is_empty();
            first_wave = false;
            let mut sc = self.moe_bufs.borrow_mut();
            let sc = &mut *sc;
            let act_in = act.unwrap_or(&sc.z_act);
            if m == 1 {
                if !multi_wave {
                    let (up_kind, up_in, up_out, up_p0, up_p1, up_p2) = um_ref.up.active_ptrs();
                    if crate::w4_marlin::I8MoeKernels::sqrelu_q8_enabled() && up_out > 0 && up_out.is_multiple_of(64) {
                        i8m.launch_m1_sqrelu_q8(
                            &self.s,
                            up_kind,
                            &mut sc.inter_act,
                            act_in,
                            ids,
                            up_p0,
                            up_p1,
                            up_p2,
                            up_in,
                            up_out,
                            tk,
                            false,
                        )?;
                    } else {
                        um_ref.up.launch(
                            i8m,
                            &self.s,
                            1,
                            &mut sc.i8_inter,
                            act_in,
                            ids,
                            &sc.i8_tiles,
                            &sc.i8_tmeta,
                            &sc.i8_perm,
                            None,
                            tk,
                            0,
                            false,
                            false,
                        )?;
                        self.k.sqrelu_inplace(&mut sc.i8_inter, 0.0, need_inter as u32)?;
                        self.k.quantize_act_q8(&mut sc.inter_act, &sc.i8_inter, (need_inter / 32) as u32)?;
                    }
                    um_ref.down.launch(
                        i8m,
                        &self.s,
                        1,
                        out,
                        &sc.inter_act,
                        ids,
                        &sc.i8_tiles,
                        &sc.i8_tmeta,
                        &sc.i8_perm,
                        Some(tw),
                        tk,
                        0,
                        true,
                        true,
                    )?;
                } else {
                    if wts_host.is_none() {
                        wts_host = Some(self.s.clone_dtoh(&tw.slice(0..n_pairs))?);
                    }
                    let w_all = wts_host.as_deref().unwrap_or(&[]);
                    let mut in_wave = vec![false; ne];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < ne {
                            in_wave[e] = true;
                        }
                    }
                    let mut wave_ids = Vec::with_capacity(n_pairs);
                    let mut wave_wts = Vec::with_capacity(n_pairs);
                    for (p, &eid) in ids_u32.iter().enumerate() {
                        let e = eid as usize;
                        if (e_lo..e_hi).contains(&e) && in_wave[e] {
                            wave_ids.push(eid);
                            wave_wts.push(w_all[p]);
                        }
                    }
                    if !wave_ids.is_empty() {
                        let wave_k = wave_ids.len();
                        let wave_ids_dev = self.s.clone_htod(&wave_ids)?;
                        let wave_wts_dev = self.s.clone_htod(&wave_wts)?;
                        let (up_kind, up_in, up_out, up_p0, up_p1, up_p2) = um_ref.up.active_ptrs();
                        if crate::w4_marlin::I8MoeKernels::sqrelu_q8_enabled()
                            && up_out > 0
                            && up_out.is_multiple_of(64)
                        {
                            i8m.launch_m1_sqrelu_q8(
                                &self.s,
                                up_kind,
                                &mut sc.inter_act,
                                act_in,
                                &wave_ids_dev,
                                up_p0,
                                up_p1,
                                up_p2,
                                up_in,
                                up_out,
                                wave_k,
                                false,
                            )?;
                        } else {
                            um_ref.up.launch(
                                i8m,
                                &self.s,
                                1,
                                &mut sc.i8_inter,
                                act_in,
                                &wave_ids_dev,
                                &sc.i8_tiles,
                                &sc.i8_tmeta,
                                &sc.i8_perm,
                                None,
                                wave_k,
                                0,
                                false,
                                false,
                            )?;
                            let wave_inter = wave_k * c.moe_ff;
                            self.k.sqrelu_inplace(&mut sc.i8_inter, 0.0, wave_inter as u32)?;
                            self.k.quantize_act_q8(&mut sc.inter_act, &sc.i8_inter, (wave_inter / 32) as u32)?;
                        }
                        um_ref.down.launch(
                            i8m,
                            &self.s,
                            1,
                            out,
                            &sc.inter_act,
                            &wave_ids_dev,
                            &sc.i8_tiles,
                            &sc.i8_tmeta,
                            &sc.i8_perm,
                            Some(&wave_wts_dev),
                            wave_k,
                            0,
                            true,
                            true,
                        )?;
                    }
                }
            } else {
                let max_tiles = if !multi_wave {
                    i8m.sort_pairs(&self.s, &mut sc.i8_perm, &mut sc.i8_tiles, &mut sc.i8_tmeta, ids, ne, n_pairs)?
                } else {
                    let mut in_wave = vec![false; ne];
                    for &(e, _) in plan.active_resident.iter().chain(&plan.load) {
                        if e < ne {
                            in_wave[e] = true;
                        }
                    }
                    let wave_ids: Vec<u32> = ids_u32
                        .iter()
                        .map(|&eid| {
                            let e = eid as usize;
                            if (e_lo..e_hi).contains(&e) && in_wave[e] {
                                eid
                            } else {
                                u32::MAX
                            }
                        })
                        .collect();
                    let wave_ids_dev = self.s.clone_htod(&wave_ids)?;
                    i8m.sort_pairs(
                        &self.s,
                        &mut sc.i8_perm,
                        &mut sc.i8_tiles,
                        &mut sc.i8_tmeta,
                        &wave_ids_dev,
                        ne,
                        n_pairs,
                    )?
                };
                let (up_kind, up_in, up_out, up_p0, up_p1, up_p2) = um_ref.up.active_ptrs();
                if crate::w4_marlin::I8MoeKernels::sqrelu_q8_enabled() && up_out > 0 && up_out.is_multiple_of(32) {
                    i8m.launch_grouped_sqrelu_q8(
                        &self.s,
                        up_kind,
                        &mut sc.inter_act,
                        act_in,
                        &sc.i8_tiles,
                        &sc.i8_tmeta,
                        &sc.i8_perm,
                        up_p0,
                        up_p1,
                        up_p2,
                        up_in,
                        up_out,
                        tk,
                        max_tiles,
                        false,
                    )?;
                } else {
                    um_ref.up.launch(
                        i8m,
                        &self.s,
                        m,
                        &mut sc.i8_inter,
                        act_in,
                        ids,
                        &sc.i8_tiles,
                        &sc.i8_tmeta,
                        &sc.i8_perm,
                        None,
                        tk,
                        max_tiles,
                        false,
                        false,
                    )?;
                    self.k.sqrelu_inplace(&mut sc.i8_inter, 0.0, need_inter as u32)?;
                    self.k.quantize_act_q8(&mut sc.inter_act, &sc.i8_inter, (need_inter / 32) as u32)?;
                }
                um_ref.down.launch(
                    i8m,
                    &self.s,
                    m,
                    out,
                    &sc.inter_act,
                    ids,
                    &sc.i8_tiles,
                    &sc.i8_tmeta,
                    &sc.i8_perm,
                    Some(tw),
                    tk,
                    max_tiles,
                    true,
                    true,
                )?;
            }
            if multi_wave {
                self.s.synchronize()?;
            }
            Ok(())
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_raw_moe(
        &self,
        up: &Bank,
        down: &Bank,
        ids: &CudaSlice<u32>,
        tw: &CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        _act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let sh = &self.shard;
        let (h, ne, tk) = (c.hidden, c.n_exp, c.top_k);
        let shape = MoeShape {
            exp_start: sh.exp_start as u32,
            exp_cnt: sh.local_exp as u32,
            n_exp_total: ne as u32,
            top_k: tk as u32,
            n_in: h as u32,
            n_ff: c.moe_ff as u32,
            up_ty: up.ty,
            gate_ty: up.ty,
            down_ty: down.ty,
            act_kind: 2,
            clamp: 0.0,
            frag: up.frag,
        };
        if up.frag {
            if m <= crate::moe::MAX_TOKENS {
                let mut sc = self.moe_bufs.borrow_mut();
                let sc = &mut *sc;
                self.gm.forward(
                    &self.s,
                    out,
                    normed,
                    ids,
                    tw,
                    &up.ptrs,
                    None,
                    &down.ptrs,
                    &shape,
                    m,
                    MoeBufs {
                        z_act: &mut sc.z_act,
                        exp_counts: &mut sc.counts,
                        exp_pairs: &mut sc.pairs,
                        active: &mut sc.active,
                        n_active: &mut sc.n_active,
                        inter_act: &mut sc.inter_act,
                    },
                )?;
            } else {
                self.gm.forward_prefill(&self.s, out, normed, ids, tw, &up.ptrs, None, &down.ptrs, &shape, m)?;
            }
        } else if m <= crate::moe::MAX_TOKENS && m < nh_w8a8_min() {
            let mut sc = self.moe_bufs.borrow_mut();
            let sc = &mut *sc;
            self.gm.forward(
                &self.s,
                out,
                normed,
                ids,
                tw,
                &up.ptrs,
                None,
                &down.ptrs,
                &shape,
                m,
                MoeBufs {
                    z_act: &mut sc.z_act,
                    exp_counts: &mut sc.counts,
                    exp_pairs: &mut sc.pairs,
                    active: &mut sc.active,
                    n_active: &mut sc.n_active,
                    inter_act: &mut sc.inter_act,
                },
            )?;
        } else if self.k.moe_w8a8_supports(&[up.ty, down.ty], h, c.moe_ff, sh.local_exp)
            && (m >= nh_w8a8_min() || !crate::moe::prefill_prefers_grouped(&shape, m))
        {
            self.k.moe_prefill_w8a8(
                out,
                normed,
                ids,
                tw,
                &up.ptrs,
                None,
                &down.ptrs,
                sh.exp_start as u32,
                sh.local_exp as u32,
                m,
                tk,
                h,
                c.moe_ff,
                (up.ty, up.ty, down.ty),
                2,
                0.0,
            )?;
        } else {
            self.gm.forward_prefill(&self.s, out, normed, ids, tw, &up.ptrs, None, &down.ptrs, &shape, m)?;
        }
        Ok(())
    }

    fn run_mlp(
        &self,
        b: &Batch,
        w: &MlpW,
        normed: &CudaSlice<f32>,
        act: Option<&CudaSlice<u8>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let mut up = self.proj_a(b, &w.up, normed, act)?;
        self.k.sqrelu_inplace(&mut up, 0.0, (b.m * w.up.n_out) as u32)?;
        self.proj_into_a(b, &w.down, &up, None, out)?;
        self.give(up);
        Ok(())
    }

    /// Embedding gather + all layers (with per-layer TP all-reduce); returns the final residual `[m, hidden]`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_layers(
        &self,
        b: &Batch,
        ar_cells: &[SyncCell],
        events: &TpEventBarrier,
        barrier: &std::sync::Barrier,
        in_graph: bool,
        mut dflash_cap: Option<(&[Vec<usize>], &mut CudaSlice<f32>, usize)>,
    ) -> Result<CudaSlice<f32>> {
        let (m, h) = (b.m, self.cfg.hidden);
        let mut x = self.buf(h)?;
        self.embd.gather(&self.k, &mut x, &b.ids, m as u32)?;
        if let Some((taps, feats, fw)) = dflash_cap.as_mut() {
            if let Some(slots) = taps.first() {
                for &slot in slots {
                    self.k.strided_copy_rows(
                        feats,
                        &x,
                        m as u32,
                        h as u32,
                        h as u32,
                        0,
                        *fw as u32,
                        (slot * h) as u32,
                    )?;
                }
            }
        }
        let prof = nh_profile();
        let mut t0 = std::time::Instant::now();
        let mut acc = [0f64; 4];
        // Residual add + next layer's RMSNorm + ActQ8 quantization in one kernel (`TLLM_NH_FUSE=0` keeps them apart).
        // Prefill (`m > MAX_TOKENS`) fuses every layer; decode fuses every layer that consumes `ActQ8` (i.e. `i8tc`
        // projections or `UnifiedMoeLayer`), turning 3 launches/layer (`add_assign` + `rms_norm` + `quantize_act_q8`)
        // into 1. Non-MoE layers whose input projections are all `i8tc` skip storing the unused f32 `norm_out`.
        let can_fuse = nh_fuse() && h.is_multiple_of(32);
        let fuse_all = can_fuse && m > crate::moe::MAX_TOKENS;
        let fuse_i8 = can_fuse && self.canon.is_some();
        fn norm_of(layer: &LayerW) -> &CudaSlice<f32> {
            match layer {
                LayerW::Mamba(w) => &w.norm,
                LayerW::Attn(w) => &w.norm,
                LayerW::Moe(w) => &w.norm,
                LayerW::Mlp(w) => &w.norm,
            }
        }
        fn layer_needs_act(layer: &LayerW) -> bool {
            match layer {
                LayerW::Mamba(w) => w.in_proj.i8tc.is_some(),
                LayerW::Attn(w) => w.q.i8tc.is_some() || w.k.i8tc.is_some() || w.v.i8tc.is_some(),
                LayerW::Moe(w) => w.experts.is_i8() || w.up_sh.as_ref().is_some_and(|u| u.i8tc.is_some()),
                LayerW::Mlp(w) => w.up.i8tc.is_some(),
            }
        }
        fn layer_needs_f32(layer: &LayerW) -> bool {
            match layer {
                LayerW::Mamba(w) => w.in_proj.i8tc.is_none(),
                LayerW::Attn(w) => w.q.i8tc.is_none() || w.k.i8tc.is_none() || w.v.i8tc.is_none(),
                LayerW::Moe(_) => true, // router reads f32 `normed`
                LayerW::Mlp(w) => w.up.i8tc.is_none(),
            }
        }
        let mut xact = self.x_act.borrow_mut();
        if fuse_all || self.canon.is_some() {
            let need = self.rows_cap.get() * h.div_ceil(32) * 40;
            if xact.len() < need {
                *xact = self.s.alloc_zeros::<u8>(need)?;
            }
        }
        let n_layers = self.layers.len();
        let (mut normed, mut have_act) = if fuse_i8 && layer_needs_act(&self.layers[0]) {
            let mut nn = self.buf(h)?;
            let out_f32 = layer_needs_f32(&self.layers[0]).then_some(&mut nn);
            self.k.rms_norm_quantize_q8(
                &mut xact,
                out_f32,
                &x,
                norm_of(&self.layers[0]),
                self.cfg.eps,
                m as u32,
                h as u32,
            )?;
            (nn, true)
        } else {
            (self.norm(b, &x, norm_of(&self.layers[0]))?, false)
        };
        let len_u = (m * h) as u32;
        for (i, layer) in self.layers.iter().enumerate() {
            let need_act = !have_act && self.canon.is_some() && h.is_multiple_of(32) && layer_needs_act(layer);
            if need_act {
                self.k.quantize_act_q8(&mut xact, &normed, (m * h / 32) as u32)?;
            }
            let act = (have_act || need_act).then_some(&*xact);
            {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
                let out = unsafe { &mut *ar_cells[self.rank].get() };
                match layer {
                    LayerW::Mamba(w) => self.run_mamba(b, w, self.ord[i], &normed, act, out)?,
                    LayerW::Attn(w) => self.run_attn(b, w, self.ord[i], &normed, act, out)?,
                    LayerW::Moe(w) => self.run_moe(b, w, &normed, act, out)?,
                    LayerW::Mlp(w) => self.run_mlp(b, w, &normed, act, out)?,
                }
            }
            self.give(normed);
            if self.world > 1 {
                let mut ar_acc = self.ar_acc.borrow_mut();
                let mut ar_recv = self.ar_recv.borrow_mut();
                all_reduce_nh(
                    self.rank,
                    self.world,
                    &self.k,
                    &self.s,
                    events,
                    ar_cells,
                    &mut ar_acc,
                    &mut ar_recv,
                    len_u,
                    barrier,
                    in_graph,
                )?;
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
            let out = unsafe { &*ar_cells[self.rank].get() };
            let fuse_next = i + 1 < n_layers && (fuse_all || (fuse_i8 && layer_needs_act(&self.layers[i + 1])));
            if fuse_next {
                let mut nn = self.buf(h)?;
                let want_f32 = fuse_all || layer_needs_f32(&self.layers[i + 1]);
                self.k.rms_norm_add_quantize_q8(
                    &mut xact,
                    want_f32.then_some(&mut nn),
                    &mut x,
                    out,
                    norm_of(&self.layers[i + 1]),
                    self.cfg.eps,
                    m as u32,
                    h as u32,
                )?;
                if let Some((taps, feats, fw)) = dflash_cap.as_mut() {
                    if let Some(slots) = taps.get(i + 1) {
                        for &slot in slots {
                            self.k.strided_copy_rows(
                                feats,
                                &x,
                                m as u32,
                                h as u32,
                                h as u32,
                                0,
                                *fw as u32,
                                (slot * h) as u32,
                            )?;
                        }
                    }
                }
                normed = nn;
                have_act = true;
            } else {
                self.k.add_assign(&mut x, out, len_u)?;
                if let Some((taps, feats, fw)) = dflash_cap.as_mut() {
                    if let Some(slots) = taps.get(i + 1) {
                        for &slot in slots {
                            self.k.strided_copy_rows(
                                feats,
                                &x,
                                m as u32,
                                h as u32,
                                h as u32,
                                0,
                                *fw as u32,
                                (slot * h) as u32,
                            )?;
                        }
                    }
                }
                normed = if i + 1 < n_layers { self.norm(b, &x, norm_of(&self.layers[i + 1]))? } else { self.buf(h)? };
                have_act = false;
            }
            if prof {
                self.s.synchronize()?;
                let kind = match layer {
                    LayerW::Mamba(_) => 0,
                    LayerW::Attn(_) => 1,
                    LayerW::Moe(_) => 2,
                    LayerW::Mlp(_) => 3,
                };
                acc[kind] += t0.elapsed().as_secs_f64() * 1e3;
                t0 = std::time::Instant::now();
            }
        }
        self.give(normed);
        if prof && self.rank == 0 && (m <= 64 || nh_profile_level() >= 2) {
            eprintln!(
                "NH_PROF tp={} m={m} mamba {:.2} ms attn {:.2} ms moe {:.2} ms mlp {:.2} ms",
                self.world, acc[0], acc[1], acc[2], acc[3]
            );
            if nh_profile_level() >= 2 {
                OP_MS.with(|o| {
                    let mut o = o.borrow_mut();
                    let line: Vec<String> = o.iter().map(|(k, v)| format!("{k} {v:.2}")).collect();
                    eprintln!("NH_OPS tp={} m={m} {}", self.world, line.join(" | "));
                    o.clear();
                });
                OP_T.set(None);
            }
        }
        Ok(x)
    }

    /// Output norm + LM head for the selected rows (rank 0 only); rows with `greedy[i]` return only the
    /// argmax token (device argmax: no vocab-sized readback), the rest return host logits.
    fn lm_rows(&self, x: &CudaSlice<f32>, rows: &[usize], greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let (h, v) = (self.cfg.hidden, self.cfg.vocab);
        let n = rows.len();
        let contiguous_prefix = rows.iter().enumerate().all(|(i, &r)| r == i);
        let sel_owned = if contiguous_prefix {
            None
        } else {
            let mut sel = self.s.alloc_zeros::<f32>(n * h)?;
            for (i, &r) in rows.iter().enumerate() {
                self.s.memcpy_dtod(&x.slice(r * h..(r + 1) * h), &mut sel.slice_mut(i * h..(i + 1) * h))?;
            }
            Some(sel)
        };
        let inp = sel_owned.as_ref().unwrap_or(x);
        let out_norm = self.out_norm.as_ref().context("missing out_norm on rank 0")?;
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embd);
        let mut logits = self.lm_logits.borrow_mut();
        if logits.len() < n * v {
            *logits = self.s.alloc_zeros::<f32>(n * v)?;
        }
        let mut lm_done = false;
        if let Some(c) = &self.canon {
            if nh_fuse() && lm_w.i8tc.is_some() && h.is_multiple_of(32) {
                let mut xact = self.x_act.borrow_mut();
                let need_act = n * (h / 32) * 40;
                if xact.len() < need_act {
                    *xact = self.s.alloc_zeros::<u8>(need_act)?;
                }
                self.k.rms_norm_quantize_q8(&mut xact, None, inp, out_norm, self.cfg.eps, n as u32, h as u32)?;
                lm_done = c.try_matmul(&self.k, lm_w, &mut logits, inp, Some(&*xact), n as u32)?;
            }
        }
        if !lm_done {
            let mut normed = self.s.alloc_zeros::<f32>(n * h)?;
            self.k.rms_norm(&mut normed, inp, out_norm, self.cfg.eps, n as u32, h as u32)?;
            if let Some(c) = &self.canon {
                lm_done = c.try_matmul(&self.k, lm_w, &mut logits, &normed, None, n as u32)?;
            }
            if !lm_done {
                lm_w.matmul(&self.k, &mut logits, &normed, None, n as u32)?;
            }
        }
        self.lap("lm_head");
        let any_greedy = greedy.iter().any(|&g| g);
        let mut ids_dev = self.lm_ids.borrow_mut();
        if any_greedy {
            if ids_dev.len() < n {
                *ids_dev = self.s.alloc_zeros::<u32>(n)?;
            }
            self.k.argmax_rows(&mut ids_dev, &logits, n as u32, v as u32)?;
        }
        self.s.synchronize()?;
        let ids = if any_greedy { self.s.clone_dtoh(&ids_dev.slice(0..n))? } else { vec![] };
        let all_greedy = greedy.len() == n && greedy.iter().all(|&g| g);
        let host = if all_greedy { vec![] } else { self.s.clone_dtoh(&logits.slice(0..n * v))? };
        let out = (0..n)
            .map(|i| {
                if greedy.get(i).copied().unwrap_or(false) {
                    StepLogits::GreedyToken(ids[i])
                } else {
                    StepLogits::Full(host[i * v..(i + 1) * v].to_vec())
                }
            })
            .collect();
        self.lap("logits_dtoh");
        Ok(out)
    }

    fn build_host_tables(
        &self,
        items: &[ForwardItem],
        max_blocks: usize,
        verify_decode_attn: bool,
    ) -> Result<HostTables> {
        let cfg = &self.cfg;
        let sh = &self.shard;
        let n_items = items.len();
        let (mut ids, mut slots) = (vec![], vec![]);
        let (mut item_start, mut item_len, mut seq_lens) = (vec![], vec![], vec![]);
        let bt_rows = if verify_decode_attn { items[0].tokens.len() } else { n_items };
        let mut btables = vec![0u32; bt_rows * max_blocks];
        let n_mamba = cfg.n_mamba();
        let mut conv_ptrs = vec![0u64; (n_mamba * n_items).max(1)];
        let mut ssm_ptrs = vec![0u64; (n_mamba * n_items).max(1)];
        {
            let pool = self.kv_pool.borrow();
            let mut row = 0u32;
            for (i, it) in items.iter().enumerate() {
                ids.extend_from_slice(&it.tokens);
                if cfg.n_attn() > 0 {
                    slots.extend(pool.build_slots(&it.block_table, it.start_pos, it.tokens.len())?);
                    if verify_decode_attn {
                        for r in 0..it.tokens.len() {
                            btables[r * max_blocks..r * max_blocks + it.block_table.len()]
                                .copy_from_slice(&it.block_table);
                        }
                    } else {
                        btables[i * max_blocks..i * max_blocks + it.block_table.len()].copy_from_slice(&it.block_table);
                    }
                } else {
                    slots.extend(std::iter::repeat_n(0u32, it.tokens.len()));
                }
                item_start.push(row);
                item_len.push(it.tokens.len() as u32);
                if verify_decode_attn {
                    seq_lens.extend((0..it.tokens.len()).map(|t| (it.start_pos + t + 1) as u32));
                } else {
                    seq_lens.push((it.start_pos + it.tokens.len()) as u32);
                }
                row += it.tokens.len() as u32;
                let slab = &self.slabs[&it.seq];
                let base = slab.device_ptr(&self.s).0;
                let per = (sh.conv_floats(cfg) + sh.ssm_words(cfg)) as u64 * 4;
                for j in 0..n_mamba {
                    conv_ptrs[j * n_items + i] = base + j as u64 * per;
                    ssm_ptrs[j * n_items + i] = base + j as u64 * per + sh.conv_floats(cfg) as u64 * 4;
                }
            }
        }
        let cl = nh_chunk();
        let (mut ch_item, mut ch_t0, mut ch_row0, mut ch_len) = (vec![], vec![], vec![], vec![]);
        let (mut first_chunk, mut n_chunks_item) = (vec![], vec![]);
        for (i, it) in items.iter().enumerate() {
            let len = it.tokens.len();
            first_chunk.push(ch_item.len() as u32);
            n_chunks_item.push(len.div_ceil(cl) as u32);
            let mut t0 = 0usize;
            while t0 < len {
                ch_item.push(i as u32);
                ch_t0.push(t0 as u32);
                ch_row0.push(item_start[i] + t0 as u32);
                ch_len.push((len - t0).min(cl) as u32);
                t0 += cl;
            }
        }
        Ok(HostTables {
            ids,
            slots,
            item_start,
            item_len,
            seq_lens,
            btables,
            conv_ptrs,
            ssm_ptrs,
            ch_item,
            ch_t0,
            ch_row0,
            ch_len,
            first_chunk,
            n_chunks_item,
        })
    }
}

impl NemotronHBackend {
    // ---- forward ---------------------------------------------------------------------------

    fn forward_group(
        &mut self,
        items: &[ForwardItem],
        all_rows: bool,
        record_pending: bool,
        capture_dflash: bool,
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
        self.ensure_rows(m)?;
        self.ensure_routing_scratch(m)?;
        if capture_dflash {
            let need_grow = self.ranks[0].dflash.as_ref().is_some_and(|c| m > c.borrow().feats_cap);
            if need_grow {
                self.tp.ctxs[0].bind_to_thread()?;
                self.dec_graph_states.clear();
                self.ranks[0].dec_graphs.borrow_mut().clear();
                let mut df = self.ranks[0].dflash.as_ref().unwrap().borrow_mut();
                df.feats = self.ranks[0].s.alloc_zeros::<f32>(m * df.feat_width)?;
                df.feats_cap = m;
            }
        }
        let use_ring = record_pending
            && items.len() == 1
            && items[0].tokens.len() <= NH_SNAP_RING_MAX_K
            && items[0].tokens.len() <= seq_ssm_max()
            && self.cfg.n_mamba() > 0
            && self.ranks.iter().all(|r| {
                let slab_len = r.slabs.get(&items[0].seq).map_or(0, |s| s.len());
                slab_len > 0
                    && slab_len.is_multiple_of(4)
                    && r.shard.conv_floats(&r.cfg).is_multiple_of(4)
                    && r.shard.ssm_words(&r.cfg).is_multiple_of(4)
            });
        for it in items {
            if !record_pending {
                self.pending_meta.remove(&it.seq);
                for r in &mut self.ranks {
                    if let Some(snap) = r.snaps.remove(&it.seq) {
                        r.free_snaps.push(snap);
                    }
                    if r.verify_ring_owner == Some(it.seq) {
                        r.verify_ring_owner = None;
                    }
                }
            }
            self.ensure_state(it.seq, it.start_pos)?;
            if record_pending {
                self.snapshot_all(it.seq)?;
                if use_ring {
                    let mut ring_realloc = false;
                    for (gi, r) in self.ranks.iter_mut().enumerate() {
                        self.tp.ctxs[gi].bind_to_thread()?;
                        let slab_len = r.slabs[&it.seq].len();
                        let need = NH_SNAP_RING_MAX_K * slab_len;
                        if r.verify_ring.as_ref().is_none_or(|b| b.len() < need) {
                            ring_realloc = true;
                            r.dec_graphs.borrow_mut().retain(|k, _| !k.3);
                            match r.s.alloc_zeros::<f32>(need) {
                                Ok(buf) => r.verify_ring = Some(buf),
                                Err(e) => {
                                    tracing::warn!(
                                        rank = gi,
                                        "Nemotron-H verify ring alloc ({} MiB) failed, falling back to replay: {e:#}",
                                        (need * 4) >> 20
                                    );
                                    r.verify_ring = None;
                                }
                            }
                        }
                        r.verify_ring_owner = r.verify_ring.is_some().then_some(it.seq);
                    }
                    if ring_realloc {
                        self.dec_graph_states.retain(|k, _| !k.3);
                    }
                }
                self.pending_meta.insert(
                    it.seq,
                    PendingMeta {
                        start_pos: it.start_pos,
                        tokens: it.tokens.clone(),
                        block_table: it.block_table.clone(),
                    },
                );
            }
        }
        let ring_active = use_ring && self.ranks.iter().all(|r| r.verify_ring_owner == Some(items[0].seq));
        let verify_t0 = record_pending.then(std::time::Instant::now);
        let res = self.run_group(items, all_rows, capture_dflash, greedy, ring_active);
        if res.is_err() {
            for it in items {
                self.remove_seq_state(it.seq);
            }
        } else {
            for it in items {
                self.seq_len.insert(it.seq, it.start_pos + it.tokens.len());
            }
            if let (Some(t0), Some(df_cell)) = (verify_t0, self.ranks[0].dflash.as_ref()) {
                let mut df = df_cell.borrow_mut();
                df.stats.verifies += 1;
                df.stats.verify_rows += m as u64;
                df.stats.verify_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        res
    }

    fn run_group(
        &mut self,
        items: &[ForwardItem],
        all_rows: bool,
        capture_dflash: bool,
        greedy: &[bool],
        ring_active: bool,
    ) -> Result<Vec<Vec<StepLogits>>> {
        let m: usize = items.iter().map(|it| it.tokens.len()).sum();
        let n_items = items.len();
        let mut max_blocks = items.iter().map(|it| it.block_table.len()).max().unwrap_or(1).max(1);
        let chunked_ssm = items.iter().any(|it| it.tokens.len() > seq_ssm_max());
        let all_decode = items.iter().all(|it| it.tokens.len() == 1);
        let verify_decode_attn = !all_decode && n_items == 1 && ring_active && !chunked_ssm && m <= NH_SNAP_RING_MAX_K;
        if all_decode || verify_decode_attn {
            max_blocks = max_blocks.next_power_of_two();
        }
        let starts: Vec<usize> = items.iter().map(|it| it.start_pos).collect();
        let lens: Vec<usize> = items.iter().map(|it| it.tokens.len()).collect();
        let tables: Vec<Vec<u32>> = items.iter().map(|it| it.block_table.clone()).collect();

        let mut sel = Vec::new();
        let mut sel_greedy = Vec::new();
        let mut row0 = 0usize;
        let mut counts = Vec::with_capacity(items.len());
        for (idx, it) in items.iter().enumerate() {
            let n = it.tokens.len();
            let mut c = 0;
            let g = !all_rows && greedy.get(idx).copied().unwrap_or(false);
            if it.need_logits {
                if all_rows {
                    sel.extend(row0..row0 + n);
                    sel_greedy.extend(std::iter::repeat_n(false, n));
                    c = n;
                } else {
                    sel.push(row0 + n - 1);
                    sel_greedy.push(g);
                    c = 1;
                }
            }
            counts.push(c);
            row0 += n;
        }

        let world = self.tp.world();
        let has_dflash = self.ranks[0].dflash.is_some();
        let df_segs: Vec<crate::dflash::IngestSeg> = if capture_dflash && has_dflash {
            items
                .iter()
                .scan(0usize, |r0, it| {
                    let row0 = *r0;
                    let n = it.tokens.len();
                    *r0 += n;
                    Some(crate::dflash::IngestSeg { seq: it.seq, pos0: it.start_pos, row0, n })
                })
                .collect()
        } else {
            Vec::new()
        };
        let ar_bytes_ok =
            world == 1 || (self.tp.events.spin_enabled() && m * self.cfg.hidden < TpEventBarrier::seg_min());
        let graph_shape_ok =
            if ring_active { nh_verify_graph_enabled() && (all_decode || verify_decode_attn) } else { all_decode };
        let gkey = (graph_shape_ok
            && nh_graph_enabled()
            && !nh_profile()
            && !chunked_ssm
            && ar_bytes_ok
            && !self.has_tiered_moe
            && (capture_dflash || !has_dflash))
            .then_some((n_items, max_blocks, m, ring_active));
        let gaction = gkey.and_then(|key| match self.dec_graph_states.get(&key).copied() {
            None => Some((key, GraphAction::Warm)),
            Some(TpGraphState::Warmed) => Some((key, GraphAction::Capture)),
            Some(TpGraphState::Captured) => {
                if self.ranks.iter().all(|r| r.dec_graphs.borrow().contains_key(&key)) {
                    Some((key, GraphAction::Replay))
                } else {
                    let kind = if key.3 { "verify" } else { "decode" };
                    tracing::warn!("Nemotron-H {kind} graph {key:?} missing on a rank; disabling");
                    self.dec_graph_states.insert(key, TpGraphState::Disabled);
                    for r in &self.ranks {
                        r.dec_graphs.borrow_mut().remove(&key);
                    }
                    None
                }
            }
            Some(TpGraphState::Disabled) => None,
        });

        let events = &*self.tp.events;
        let barrier = std::sync::Barrier::new(world);
        let all_cap_ok = std::sync::atomic::AtomicBool::new(true);
        let ar_cells = &self.ar_cells;
        let ranks_view = DisjointMut::new(&mut self.ranks);
        let sel_ref = &sel;
        let sel_greedy_ref = &sel_greedy;
        let counts_ref = &counts;
        let starts_ref = &starts;
        let lens_ref = &lens;
        let tables_ref = &tables;
        let df_segs_ref = &df_segs;

        let rank_outs_res = self.tp.parallel_for(|gi| -> Result<Vec<Vec<StepLogits>>> {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
            let r = unsafe { ranks_view.get(gi) };
            let host = r.build_host_tables(items, max_blocks, verify_decode_attn)?;
            let n_chunks = host.ch_item.len();
            if chunked_ssm {
                let need_s = n_chunks * r.shard.ssm_floats(&r.cfg);
                if r.ssd_s.borrow().len() < need_s {
                    *r.ssd_s.borrow_mut() = r.s.alloc_zeros::<f32>(need_s)?;
                    *r.ssd_d.borrow_mut() = r.s.alloc_zeros::<f32>(n_chunks * r.shard.m_heads)?;
                }
            }
            let s = &r.s;
            let expected_ring_base = ring_active.then(|| r.verify_ring.as_ref().map(|b| b.device_ptr(s).0)).flatten();
            let mk = |h: &HostTables| -> Result<Batch> {
                Ok(Batch {
                    m,
                    n_items,
                    all_decode,
                    verify_decode_attn,
                    item_start: s.clone_htod(&h.item_start)?,
                    item_len: s.clone_htod(&h.item_len)?,
                    n_chunks,
                    chunk_item: s.clone_htod(&h.ch_item)?,
                    chunk_t0: s.clone_htod(&h.ch_t0)?,
                    chunk_row0: s.clone_htod(&h.ch_row0)?,
                    chunk_len: s.clone_htod(&h.ch_len)?,
                    item_first_chunk: s.clone_htod(&h.first_chunk)?,
                    item_n_chunks: s.clone_htod(&h.n_chunks_item)?,
                    chunked_ssm,
                    ring_base: expected_ring_base,
                    ring_stride_words: if ring_active { r.shard.state_floats(&r.cfg) } else { 0 },
                    conv_ptrs: s.clone_htod(&h.conv_ptrs)?,
                    ssm_ptrs: s.clone_htod(&h.ssm_ptrs)?,
                    slots: s.clone_htod(&h.slots)?,
                    btables: s.clone_htod(&h.btables)?,
                    seq_lens: s.clone_htod(&h.seq_lens)?,
                    max_blocks,
                    ids: s.clone_htod(&h.ids)?,
                    start_pos: starts_ref.clone(),
                    lens: lens_ref.clone(),
                    tables: tables_ref.clone(),
                })
            };

            let mut dg: Option<DecGraph> = None;
            let mut x_eager: Option<CudaSlice<f32>> = None;
            let mut df_guard = (gi == 0 && capture_dflash).then(|| r.dflash.as_ref().map(|c| c.borrow_mut())).flatten();
            let run_with_df = |b: &Batch,
                               in_graph: bool,
                               df_g: &mut Option<std::cell::RefMut<'_, NhDflash>>|
             -> Result<CudaSlice<f32>> {
                if let Some(df) = df_g.as_deref_mut() {
                    let NhDflash { taps, feats, feat_width, .. } = df;
                    r.run_layers(b, ar_cells, events, &barrier, in_graph, Some((taps.as_slice(), feats, *feat_width)))
                } else {
                    r.run_layers(b, ar_cells, events, &barrier, in_graph, None)
                }
            };
            match gaction {
                None | Some((_, GraphAction::Warm)) => {
                    let b = mk(&host)?;
                    x_eager = Some(run_with_df(&b, false, &mut df_guard)?);
                }
                Some((key, GraphAction::Replay)) => {
                    s.context().bind_to_thread()?;
                    let mut d = r
                        .dec_graphs
                        .borrow_mut()
                        .remove(&key)
                        .with_context(|| format!("missing captured graph {key:?} on rank {gi}"))?;
                    let h = &host;
                    let replay_res = (|| -> Result<()> {
                        ensure!(d.batch.item_start.len() == h.item_start.len(), "graph item_start len mismatch");
                        ensure!(d.batch.chunk_item.len() == h.ch_item.len(), "graph chunk_item len mismatch");
                        ensure!(d.batch.conv_ptrs.len() == h.conv_ptrs.len(), "graph conv_ptrs len mismatch");
                        ensure!(d.batch.slots.len() == h.slots.len(), "graph slots len mismatch");
                        ensure!(d.batch.btables.len() == h.btables.len(), "graph btables len mismatch");
                        ensure!(d.batch.seq_lens.len() == h.seq_lens.len(), "graph seq_lens len mismatch");
                        ensure!(d.batch.ring_base == expected_ring_base, "graph ring_base mismatch");
                        {
                            let mut pin = r.pinned.borrow_mut();
                            macro_rules! sync_tbl {
                                ($src:expr, $prev:expr, $dst:expr) => {
                                    if $src.as_slice() != $prev.as_slice() {
                                        pin.upload_async(s, &$src, &mut $dst)?;
                                        $prev.copy_from_slice(&$src);
                                    }
                                };
                            }
                            sync_tbl!(h.item_start, d.last.item_start, d.batch.item_start);
                            sync_tbl!(h.item_len, d.last.item_len, d.batch.item_len);
                            sync_tbl!(h.ch_item, d.last.ch_item, d.batch.chunk_item);
                            sync_tbl!(h.ch_t0, d.last.ch_t0, d.batch.chunk_t0);
                            sync_tbl!(h.ch_row0, d.last.ch_row0, d.batch.chunk_row0);
                            sync_tbl!(h.ch_len, d.last.ch_len, d.batch.chunk_len);
                            sync_tbl!(h.first_chunk, d.last.first_chunk, d.batch.item_first_chunk);
                            sync_tbl!(h.n_chunks_item, d.last.n_chunks_item, d.batch.item_n_chunks);
                            sync_tbl!(h.conv_ptrs, d.last.conv_ptrs, d.batch.conv_ptrs);
                            sync_tbl!(h.ssm_ptrs, d.last.ssm_ptrs, d.batch.ssm_ptrs);
                            sync_tbl!(h.slots, d.last.slots, d.batch.slots);
                            sync_tbl!(h.btables, d.last.btables, d.batch.btables);
                            sync_tbl!(h.seq_lens, d.last.seq_lens, d.batch.seq_lens);
                            sync_tbl!(h.ids, d.last.ids, d.batch.ids);
                        }
                        d.graph.0.launch()?;
                        Ok(())
                    })();
                    if let Err(e) = replay_res {
                        r.dec_graphs.borrow_mut().insert(key, d);
                        return Err(e);
                    }
                    dg = Some(d);
                }
                Some((key, GraphAction::Capture)) => {
                    let b = mk(&host)?;
                    s.synchronize()?;
                    let cap_res = (|| -> Result<(CudaSlice<f32>, CudaGraph)> {
                        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
                        let rec = run_with_df(&b, true, &mut df_guard);
                        let cap = s.end_capture(sys::CUgraphInstantiate_flags(0));
                        match (rec, cap) {
                            (Ok(xg), Ok(Some(gr))) => Ok((xg, gr)),
                            (rec, cap) => {
                                let err = rec.as_ref().err().map(|e| format!("{e:#}"));
                                if let Ok(xg) = rec {
                                    r.give(xg);
                                }
                                bail!("capture failed: {:?} / {:?}", err, cap.err())
                            }
                        }
                    })();
                    let ok = cap_res.is_ok();
                    if !ok {
                        let kind = if key.3 { "verify" } else { "decode" };
                        tracing::warn!(
                            rank = gi,
                            "Nemotron-H {kind} graph (n_items={}, max_blocks={}, m={}) disabled, falling back to eager: {:?}",
                            key.0,
                            key.1,
                            key.2,
                            cap_res.as_ref().err()
                        );
                    }
                    all_cap_ok.fetch_and(ok, std::sync::atomic::Ordering::Relaxed);
                    // Wait until every rank finishes `end_capture` before anyone launches the graph or falls back.
                    barrier.wait();
                    if all_cap_ok.load(std::sync::atomic::Ordering::Relaxed) {
                        let (xg, gr) = cap_res.unwrap();
                        s.context().bind_to_thread()?;
                        gr.launch()?;
                        if gi == 0 && key.3 {
                            tracing::info!(
                                "Nemotron-H verify graph captured (n_items={}, max_blocks={}, m={})",
                                key.0,
                                key.1,
                                key.2
                            );
                        }
                        dg = Some(DecGraph { batch: b, last: host, x: xg, graph: SendGraph(gr) });
                    } else {
                        if let Ok((xg, _)) = cap_res {
                            r.give(xg);
                        }
                        x_eager = Some(run_with_df(&b, false, &mut df_guard)?);
                    }
                }
            }
            // Ingest captured target features on rank 0 outside the CUDA graph capture.
            // `Dflash2Draft::ingest` uses its zero-alloc workspace for `m <= 2048` and handles larger `m` directly.
            if let Some(df) = df_guard.as_deref_mut() {
                if !df_segs_ref.is_empty() {
                    let NhDflash { draft, feats, .. } = df;
                    draft.ingest(feats, m, df_segs_ref)?;
                }
            }
            drop(df_guard);

            let mut out = Vec::new();
            if gi == 0 {
                let x: &CudaSlice<f32> = match (&dg, &x_eager) {
                    (Some(d), _) => &d.x,
                    (_, Some(x)) => x,
                    _ => unreachable!("decode produced no hidden state"),
                };
                if sel_ref.is_empty() {
                    s.synchronize()?;
                    out.resize(items.len(), vec![]);
                } else {
                    let mut rows = r.lm_rows(x, sel_ref, sel_greedy_ref)?.into_iter();
                    out.reserve(items.len());
                    for &c in counts_ref {
                        out.push(rows.by_ref().take(c).collect());
                    }
                }
            } else {
                s.synchronize()?;
            }
            if let (Some(d), Some((key, action))) = (dg, gaction) {
                if action == GraphAction::Capture {
                    // The graph keeps its output buffer: replace it in the pool so later
                    // captures find every scratch buffer they need (no allocation inside a capture).
                    if let Ok(repl) = s.alloc_zeros::<f32>(d.x.len()) {
                        r.give(repl);
                    }
                }
                r.dec_graphs.borrow_mut().insert(key, d);
            }
            if let Some(x) = x_eager {
                r.give(x);
            }
            Ok(out)
        });

        let rank_outs = match rank_outs_res {
            Ok(outs) => outs,
            Err(e) => {
                if let Some((key, action @ (GraphAction::Replay | GraphAction::Capture))) = gaction {
                    let kind = if key.3 { "verify" } else { "decode" };
                    tracing::warn!(?key, ?action, "Nemotron-H {kind} graph failed; disabling: {e:#}");
                    self.dec_graph_states.insert(key, TpGraphState::Disabled);
                    for r in &self.ranks {
                        r.dec_graphs.borrow_mut().remove(&key);
                    }
                }
                return Err(e);
            }
        };

        if let Some((key, action)) = gaction {
            match action {
                GraphAction::Warm => {
                    self.dec_graph_states.insert(key, TpGraphState::Warmed);
                }
                GraphAction::Capture => {
                    let st = if all_cap_ok.load(std::sync::atomic::Ordering::Relaxed) {
                        TpGraphState::Captured
                    } else {
                        TpGraphState::Disabled
                    };
                    self.dec_graph_states.insert(key, st);
                }
                GraphAction::Replay => {}
            }
        }
        Ok(rank_outs.into_iter().next().unwrap_or_default())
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
}

impl Backend for NemotronHBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.num_kv_blocks,
            block_size: self.kv_block_size,
            vocab: self.cfg.vocab,
            max_context: self.cfg.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        Ok(self.forward_steps(items, &[])?.into_iter().map(full).collect())
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        self.forward_steps(items, fast_greedy)
    }

    fn mixed_batch(&self) -> bool {
        true
    }

    fn batched_verify(&self) -> bool {
        true
    }

    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let Some(df_cell) = self.ranks[0].dflash.as_ref() else {
            return Ok(vec![]);
        };
        let Some(&anchor) = tokens.last() else {
            return Ok(vec![]);
        };
        if max_draft == 0 {
            return Ok(vec![]);
        }
        self.tp.ctxs[0].bind_to_thread()?;
        let mut df = df_cell.borrow_mut();
        df.stats.score(seq, tokens);
        let t0 = std::time::Instant::now();
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab);
        let r0 = &self.ranks[0];
        let (s, k, canon, embd) = (&r0.s, &r0.k, r0.canon.as_ref(), &r0.embd);
        let lm_head = r0.lm_head.as_ref().unwrap_or(&r0.embd);
        let NhDflash { draft, head: hbuf, stats, .. } = &mut *df;
        let shared = RefCell::new(hbuf);
        // `ws.normed` from `Dflash2Draft` is already normalized by the drafter's `output_norm`.
        let mut head = |normed: &CudaSlice<f32>, rows: usize, top_k: usize| {
            let mut hb = shared.borrow_mut();
            nh_dflash_head_host(s, k, canon, lm_head, &mut hb, vocab, h, normed, rows, top_k)
        };
        let mut head_dev = |normed: &CudaSlice<f32>,
                            normed_act: Option<&CudaSlice<u8>>,
                            rows: usize,
                            top_k: usize,
                            ci: &mut CudaSlice<u32>,
                            cv: &mut CudaSlice<f32>| {
            let mut hb = shared.borrow_mut();
            nh_dflash_head_dev(s, k, canon, lm_head, &mut hb, vocab, h, normed, normed_act, rows, top_k, ci, cv)
        };
        let (out, _steady) = draft.draft_dev_tracked_act(
            seq,
            anchor,
            tokens.len() - 1,
            max_draft,
            embd,
            &mut head,
            Some(&mut head_dev),
        )?;
        if !out.is_empty() {
            stats.drafts += 1;
            stats.proposed += out.len() as u64;
            stats.draft_ms += t0.elapsed().as_secs_f64() * 1e3;
            stats.last.insert(seq, (tokens.len(), out.clone()));
            stats.maybe_log();
        }
        Ok(out)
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
        let rows = self.forward_group(&[it], true, true, true, &[])?.pop().unwrap_or_default();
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
        self.forward_group(&items, true, true, true, &[])
    }

    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        self.truncate(seq, new_computed_len)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("Nemotron-H is a chat/completion model; use /v1/chat/completions")
    }

    fn release(&mut self, seq: SeqId) {
        self.remove_seq_state(seq);
    }
}

fn full(r: StepLogits) -> Vec<f32> {
    match r {
        StepLogits::Full(v) => v,
        StepLogits::GreedyToken(_) => unreachable!("full logits requested"),
    }
}

impl NemotronHBackend {
    /// Pack items into groups of `<= max_rows` rows (long prefills are split) and run them in order.
    fn forward_steps(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let mut groups: Vec<Vec<ForwardItem>> = vec![vec![]];
        let mut rows = 0usize;
        let mut owner: Vec<usize> = Vec::new();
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
        let mut per_item: Vec<Option<StepLogits>> = vec![None; items.len()];
        let mut piece = 0usize;
        for g in &groups {
            let greedy: Vec<bool> =
                (0..g.len()).map(|j| fast_greedy.get(owner[piece + j]).copied().unwrap_or(false)).collect();
            let res = self.forward_group(g, false, false, true, &greedy)?;
            for r in res {
                if let Some(row) = r.into_iter().next() {
                    per_item[owner[piece]] = Some(row);
                }
                piece += 1;
            }
        }
        Ok(items
            .iter()
            .zip(per_item)
            .filter(|(it, _)| it.need_logits)
            .map(|(_, r)| r.unwrap_or(StepLogits::Full(vec![])))
            .collect())
    }

    /// Roll the recurrent state back across all ranks after speculative rejection: restore the
    /// pre-verify snapshot and replay the accepted prefix. (K/V rows past `new_computed_len` are
    /// overwritten later.)
    fn truncate(&mut self, seq: SeqId, new_computed_len: usize) {
        if let Some(df_cell) = self.ranks[0].dflash.as_ref() {
            df_cell.borrow_mut().draft.truncate(seq, new_computed_len);
        }
        let Some(p) = self.pending_meta.remove(&seq) else {
            for r in &mut self.ranks {
                if let Some(snap) = r.snaps.remove(&seq) {
                    r.free_snaps.push(snap);
                }
                if r.verify_ring_owner == Some(seq) {
                    r.verify_ring_owner = None;
                }
            }
            return;
        };
        let full_end = p.start_pos + p.tokens.len();
        if new_computed_len >= full_end {
            for r in &mut self.ranks {
                if let Some(snap) = r.snaps.remove(&seq) {
                    r.free_snaps.push(snap);
                }
                if r.verify_ring_owner == Some(seq) {
                    r.verify_ring_owner = None;
                }
            }
            return;
        }
        let n_keep = new_computed_len.saturating_sub(p.start_pos);
        let ring_ok = n_keep > 0
            && self.ranks.iter().all(|r| {
                let slab_len = r.slabs.get(&seq).map_or(0, |s| s.len());
                r.verify_ring_owner == Some(seq)
                    && slab_len > 0
                    && r.verify_ring.as_ref().is_some_and(|ring| ring.len() >= n_keep * slab_len)
            });
        let mut restored = true;
        for (gi, r) in self.ranks.iter_mut().enumerate() {
            let snap = r.snaps.remove(&seq);
            let was_ring = r.verify_ring_owner == Some(seq);
            if was_ring {
                r.verify_ring_owner = None;
            }
            if self.tp.ctxs[gi].bind_to_thread().is_err() {
                if let Some(snap) = snap {
                    r.free_snaps.push(snap);
                }
                restored = false;
                continue;
            }
            if ring_ok {
                if let (Some(ring), Some(slab)) = (r.verify_ring.as_ref(), r.slabs.get_mut(&seq)) {
                    let slab_len = slab.len();
                    let off = (n_keep - 1) * slab_len;
                    if let Err(e) = r.s.memcpy_dtod(&ring.slice(off..off + slab_len), slab) {
                        tracing::warn!(seq, rank = gi, "Nemotron-H verify ring restore failed: {e:#}");
                        restored = false;
                    }
                } else {
                    restored = false;
                }
                if let Some(snap) = snap {
                    r.free_snaps.push(snap);
                }
            } else {
                match (snap, r.slabs.get_mut(&seq)) {
                    (Some(snap), Some(slab)) => {
                        if let Err(e) = r.s.memcpy_dtod(&snap, slab) {
                            tracing::warn!(seq, rank = gi, "Nemotron-H snapshot restore failed: {e:#}");
                            restored = false;
                        }
                        r.free_snaps.push(snap);
                    }
                    (Some(snap), None) => {
                        r.free_snaps.push(snap);
                        restored = false;
                    }
                    (None, _) => restored = false,
                }
            }
        }
        if !restored {
            self.remove_seq_state(seq);
            return;
        }
        if ring_ok {
            self.seq_len.insert(seq, new_computed_len);
            return;
        }
        self.seq_len.insert(seq, p.start_pos);
        if n_keep > 0 {
            let it = ForwardItem {
                seq,
                tokens: p.tokens[..n_keep].to_vec(),
                start_pos: p.start_pos,
                block_table: p.block_table,
                need_logits: false,
                embed_overrides: vec![],
            };
            if let Err(e) = self.forward_group(&[it], false, false, false, &[]) {
                tracing::warn!(seq, "Nemotron-H rollback replay failed: {e:#}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_core::nemotron_h_ref::{build_synthetic_nemotron_h_gguf, NemotronHRef};

    /// Tensor-core SSD chunk kernels vs the scalar chunk kernels on random data (head_dim 64, n_state 128).
    #[test]
    fn ssd_tc_matches_scalar() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip ssd_tc_matches_scalar: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = cudarc::driver::CudaContext::new(0)?;
        let s = ctx.default_stream();
        let nk = NhKernels::load(&s)?;
        let (Some(f_state), Some(f_scan)) = (nk.ssd_state.as_ref(), nk.ssd_scan.as_ref()) else {
            eprintln!("skip ssd_tc_matches_scalar: no sm_80 kernels");
            return Ok(());
        };
        let (heads, groups, hd, ns) = (8usize, 2usize, 64usize, 128usize);
        let (di, rows) = (heads * hd, 150usize);
        let cd = di + 2 * groups * ns;
        let ps = di + cd + heads;
        let dt_off = di + cd;
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let xbc: Vec<f32> = (0..rows * cd).map(|_| rnd()).collect();
        let proj: Vec<f32> = (0..rows * ps).map(|_| rnd() * 2.0).collect();
        let dt_bias: Vec<f32> = (0..heads).map(|_| rnd() * 0.5 - 1.0).collect();
        let a: Vec<f32> = (0..heads).map(|h| -(0.2 + h as f32 * 0.3)).collect();
        let d: Vec<f32> = (0..heads).map(|_| rnd()).collect();
        let (row0, len): (Vec<u32>, Vec<u32>) = [(0u32, 64u32), (64, 64), (128, 22)].into_iter().unzip();
        let nc = row0.len();
        let (xbc_d, proj_d, dtb_d, a_d, d_d) =
            (s.clone_htod(&xbc)?, s.clone_htod(&proj)?, s.clone_htod(&dt_bias)?, s.clone_htod(&a)?, s.clone_htod(&d)?);
        let (r0_d, len_d) = (s.clone_htod(&row0)?, s.clone_htod(&len)?);
        let (hu, hdu, nsu, gu, cdu, pu, dto, diu) =
            (heads as u32, hd as u32, ns as u32, groups as u32, cd as u32, ps as u32, dt_off as u32, di as u32);
        let sb_len = nc * heads * hd * ns;
        let run = |tc: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let mut sb = s.alloc_zeros::<f32>(sb_len)?;
            let mut db = s.alloc_zeros::<f32>(nc * heads)?;
            let mut y = s.alloc_zeros::<f32>(rows * di)?;
            let grid = (hu, nc as u32, 1);
            let mut lb = s.launch_builder(if tc { f_state } else { &nk.chunk_state });
            lb.arg(&mut sb).arg(&mut db).arg(&xbc_d).arg(&proj_d).arg(&dtb_d).arg(&a_d).arg(&r0_d).arg(&len_d);
            if tc {
                lb.arg(&hu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
            } else {
                lb.arg(&hu).arg(&hdu).arg(&nsu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
            }
            let cfg = if tc {
                LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: SSD_STATE_SMEM }
            } else {
                LaunchConfig { grid_dim: grid, block_dim: (128, 1, 1), shared_mem_bytes: 0 }
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
            unsafe { lb.launch(cfg) }?;
            let (sb0, db0) = (s.clone_dtoh(&sb)?, s.clone_dtoh(&db)?);
            // Scan from a fixed (non-zero) carried-in state so both variants see identical inputs.
            let sin: Vec<f32> = (0..sb_len).map(|i| ((i * 2654435761usize % 1000) as f32 - 500.0) * 1e-3).collect();
            let sin_d = s.clone_htod(&sin)?;
            let mut lb = s.launch_builder(if tc { f_scan } else { &nk.chunk_scan });
            lb.arg(&mut y).arg(&xbc_d).arg(&proj_d).arg(&dtb_d).arg(&a_d).arg(&d_d).arg(&sin_d).arg(&r0_d).arg(&len_d);
            if tc {
                lb.arg(&hu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
            } else {
                lb.arg(&hu).arg(&hdu).arg(&nsu).arg(&gu).arg(&cdu).arg(&pu).arg(&dto).arg(&diu);
            }
            let cfg = if tc {
                LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: SSD_SCAN_SMEM }
            } else {
                LaunchConfig { grid_dim: grid, block_dim: (128, 1, 1), shared_mem_bytes: 0 }
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch or device buffer pointer for Nemotron-H inference
            unsafe { lb.launch(cfg) }?;
            Ok((sb0, db0, s.clone_dtoh(&y)?))
        };
        let (s_ref, d_ref, y_ref) = run(false)?;
        let (s_tc, d_tc, y_tc) = run(true)?;
        let rel = |a: &[f32], b: &[f32]| {
            let mag = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            diff / mag.max(1e-9)
        };
        let (rs, rd, ry) = (rel(&s_ref, &s_tc), rel(&d_ref, &d_tc), rel(&y_ref, &y_tc));
        eprintln!("ssd tc vs scalar: state {rs:.2e} decay {rd:.2e} y {ry:.2e}");
        assert!(rs < 5e-3 && rd < 1e-5 && ry < 5e-3, "tensor-core SSD differs: {rs} {rd} {ry}");
        Ok(())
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
        assert!(g.iter().all(|v| v.is_finite()), "{what}: non-finite logits");
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(cos >= 0.999, "{what}: cosine {cos}");
        let mut idx: Vec<usize> = (0..g.len()).collect();
        idx.sort_by(|&x, &y| g[y].total_cmp(&g[x]));
        assert!(idx.iter().take(3).any(|&i| i == am(c)), "{what}: CPU argmax {} not in GPU top-3", am(c));
    }

    #[test]
    fn mxfp4_requant_round_trips_within_tolerance() {
        let row: Vec<f32> = (0..128).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let mut q = Vec::new();
        quantize_mxfp4(&row, &mut q);
        assert_eq!(q.len(), 4 * 17);
        let mut back = vec![0f32; 128];
        ops::dequant_mxfp4(&q, &mut back);
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / 128.0).sqrt();
        let err = (row.iter().zip(&back).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / 128.0).sqrt();
        assert!(err < 0.2 * rms, "mxfp4 rms error {err} vs signal {rms}");
    }

    #[test]
    fn config_from_synthetic_gguf() {
        let path = build_synthetic_nemotron_h_gguf("cuda-nh-cfg");
        let g = Gguf::open(&path).unwrap();
        let cfg = NhConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.n_layers(), 8);
        assert_eq!((cfg.n_mamba(), cfg.n_attn()), (4, 1));
        assert_eq!((cfg.conv_dim(), cfg.proj_dim(), cfg.d_inner()), (128, 64 + 128 + 4, 64));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// GPU logits vs the naive f32 oracle on the synthetic model across prefill, decode, speculative
    /// verify + truncate (snapshot / replay), and a two-sequence mixed batch. Skips without a driver.
    #[test]
    fn cuda_matches_reference_prefill_decode_verify_truncate() {
        if !crate::driver_present() {
            eprintln!("skip cuda_matches_reference_prefill_decode_verify_truncate: no NVIDIA driver on this host");
            return;
        }
        // Tiny chunks so the 8-row prefill pieces take the multi-chunk three-phase SSD scan.
        std::env::set_var("TLLM_NH_CHUNK", "8");
        std::env::set_var("TLLM_NH_SEQ_SSM_MAX", "4");
        let path = build_synthetic_nemotron_h_gguf("cuda-nh-parity");
        let oracle = NemotronHRef::load(&path).unwrap();
        let g = Gguf::open(&path).unwrap();
        let cfg = NhConfig::from_gguf(&g).unwrap();
        drop(g);
        let opts = NhLoadOpts {
            ordinal: 0,
            ordinals: vec![0],
            cc: ComputeCap::new(8, 0),
            kv_bytes_budget: 0,
            kv_cache_dtype: "f16".into(),
            kv_block_size: 8,
            max_context: 64,
            max_rows: 12,
            max_seqs: 4,
            allreduce_strategy: String::new(),
        };
        let mut gpu = NemotronHBackend::load_gguf(&path, cfg, opts).unwrap();
        let bt: Vec<u32> = (0..8).collect();
        let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos,
            block_table: bt.clone(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let mut st = oracle.new_state();
        let seq = 1u64;
        let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 1) % 31 + 1).collect(); // > max_rows: split + multi-chunk scan
        let c = oracle.forward(&mut st, &prompt);
        let o = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(c.last().unwrap(), &o[0], "prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = oracle.forward(&mut st, &[tok]);
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode pos {pos}"));
            pos += 1;
        }
        // Verify 3 rows, accept 1 (reject the rest), then keep decoding.
        let snap = st.clone();
        let c_ver = oracle.forward(&mut st, &[5, 7, 9]);
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &bt).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        st = snap;
        let _ = oracle.forward(&mut st, &[5]);
        pos += 1;
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = oracle.forward(&mut st, &[tok]);
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        // Mixed batch: a second sequence prefills while the first decodes.
        let mut st2 = oracle.new_state();
        let c1 = oracle.forward(&mut st, &[2]);
        let c2 = oracle.forward(&mut st2, &[1, 2, 3, 4]);
        let o = gpu.forward(&[item(seq, vec![2], pos), item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        agree(&c1[0], &o[0], "mixed batch decode row");
        agree(c2.last().unwrap(), &o[1], "mixed batch prefill row");
        gpu.release(seq);
        gpu.release(2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn cascade3_cfg() -> NhConfig {
        let mut kinds = Vec::with_capacity(52);
        kinds.extend(std::iter::repeat_n(NhKind::Mamba, 23));
        kinds.extend(std::iter::repeat_n(NhKind::Moe, 23));
        kinds.extend(std::iter::repeat_n(NhKind::Attn, 6));
        NhConfig {
            hidden: 2688,
            kinds,
            vocab: 131_072,
            eps: 1e-5,
            max_context: 1_048_576,
            m_heads: 64,
            m_head_dim: 64,
            n_state: 128,
            groups: 8,
            conv_k: 4,
            n_q: 32,
            n_kv: 2,
            attn_hd: 128,
            n_exp: 128,
            top_k: 6,
            moe_ff: 1856,
            shared_ff: 3712,
            mlp_ff: 0,
            route_scale: 2.5,
            route_norm: true,
        }
    }

    #[test]
    fn tp_shard_math_cascade3_tp2_tp4_and_validation() {
        let cfg = cascade3_cfg();
        cfg.validate().unwrap();

        // TP2: exact even split across every layer kind, no KV replication.
        let s0 = NhShard::new(&cfg, 0, 2).unwrap();
        let s1 = NhShard::new(&cfg, 1, 2).unwrap();
        assert_eq!((s0.m_heads, s1.m_heads), (32, 32));
        assert_eq!((s0.groups, s1.groups), (4, 4));
        assert_eq!((s0.d_inner, s1.d_inner), (2048, 2048));
        assert_eq!((s0.bc_dim, s1.bc_dim), (512, 512));
        assert_eq!((s0.conv_dim, s1.conv_dim), (3072, 3072));
        assert_eq!((s0.proj_dim, s1.proj_dim), (5152, 5152));
        assert_eq!((s0.n_q, s1.n_q), (16, 16));
        assert_eq!((s0.n_kv, s1.n_kv), (1, 1));
        assert_eq!((s0.kv_head_start, s1.kv_head_start), (0, 1));
        assert!(!s0.kv_replicated && !s1.kv_replicated);
        assert_eq!((s0.exp_start, s0.local_exp), (0, 64));
        assert_eq!((s1.exp_start, s1.local_exp), (64, 64));
        assert_eq!((s0.shared_ff_start, s0.shared_ff), (0, 1856));
        assert_eq!((s1.shared_ff_start, s1.shared_ff), (1856, 1856));
        assert_eq!(s0.state_floats(&cfg) + s1.state_floats(&cfg), cfg.state_floats());
        // All Q8_0 sharded inner/outer dims stay 32-aligned for fast fragment & byte-sliced loads.
        assert!(s0.d_inner % 32 == 0 && s0.proj_dim % 32 == 0 && s0.q_dim % 32 == 0);
        assert!(s0.kv_dim % 32 == 0 && s0.shared_ff % 32 == 0 && cfg.moe_ff % 32 == 0);

        // TP2 Mamba row ranges cover [0..proj_dim) disjointly across ranks 0 and 1.
        let mut covered_in = vec![false; cfg.proj_dim()];
        for sh in [&s0, &s1] {
            for (a, b) in sh.mamba_in_proj_ranges(&cfg) {
                for slot in &mut covered_in[a..b] {
                    assert!(!*slot, "overlapping in_proj range");
                    *slot = true;
                }
            }
        }
        assert!(covered_in.iter().all(|&x| x), "in_proj range gap");

        let mut covered_conv = vec![false; cfg.conv_dim()];
        for sh in [&s0, &s1] {
            for (a, b) in sh.mamba_conv_ranges(&cfg) {
                for slot in &mut covered_conv[a..b] {
                    assert!(!*slot, "overlapping conv range");
                    *slot = true;
                }
            }
        }
        assert!(covered_conv.iter().all(|&x| x), "conv range gap");

        // TP4: n_kv=2 replicates each KV head across 2 ranks cleanly.
        let q4: Vec<NhShard> = (0..4).map(|r| NhShard::new(&cfg, r, 4).unwrap()).collect();
        assert!(q4.iter().all(|s| s.n_q == 8 && s.n_kv == 1 && s.kv_replicated));
        assert_eq!(q4.iter().map(|s| s.kv_head_start).collect::<Vec<_>>(), vec![0, 0, 1, 1]);
        assert_eq!(q4.iter().map(|s| s.exp_start).collect::<Vec<_>>(), vec![0, 32, 64, 96]);

        // Odd shared_ff falls back to rank 0 only (exact sum after all-reduce).
        let mut odd = cfg.clone();
        odd.shared_ff = 3713;
        let o0 = NhShard::new(&odd, 0, 2).unwrap();
        let o1 = NhShard::new(&odd, 1, 2).unwrap();
        assert_eq!((o0.shared_ff, o1.shared_ff), (3713, 0));

        // Dense MLP sharding + invalid divisibility errors.
        let mut mlp = cfg.clone();
        mlp.kinds = vec![NhKind::Mlp];
        mlp.mlp_ff = 4096;
        assert_eq!(NhShard::new(&mlp, 1, 2).unwrap().mlp_ff_start, 2048);
        mlp.mlp_ff = 4095;
        assert!(NhShard::new(&mlp, 0, 2).is_err());
        assert!(NhShard::new(&cfg, 0, 3).is_err());
        assert!(NhShard::new(&cfg, 2, 2).is_err());
        assert!(NhShard::new(&cfg, 0, 0).is_err());
    }

    #[test]
    fn slice_rows_and_cols_match_reference_matmul() {
        let (n_out, n_in) = (6usize, 64usize);
        let w_f32: Vec<f32> = (0..n_out * n_in).map(|i| ((i * 73 % 97) as f32 - 48.0) * 0.02).collect();
        let x: Vec<f32> = (0..n_in).map(|i| ((i * 29 % 53) as f32 - 26.0) * 0.05).collect();

        // F32 exact check.
        let raw_f32 = Raw2D {
            ty: GgmlType::F32,
            bytes: Cow::Owned(w_f32.iter().flat_map(|v| v.to_le_bytes()).collect()),
            n_in,
            n_out,
        };
        let rs = slice_rows(&raw_f32, &[(1, 3), (4, 6)]).unwrap();
        assert_eq!((rs.n_out, rs.n_in), (4, n_in));
        let c0 = slice_cols(&raw_f32, 0, 32).unwrap();
        let c1 = slice_cols(&raw_f32, 32, 64).unwrap();
        for r in 0..n_out {
            let full_dot: f32 = (0..n_in).map(|k| w_f32[r * n_in + k] * x[k]).sum();
            let mut sum = 0.0f32;
            for (c, off) in [(&c0, 0usize), (&c1, 32usize)] {
                let row = &c.bytes[r * 32 * 4..(r + 1) * 32 * 4];
                for k in 0..32 {
                    let v = f32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap());
                    sum += v * x[off + k];
                }
            }
            assert!((full_dot - sum).abs() < 1e-5, "f32 row {r}: {full_dot} vs {sum}");
        }

        // Q8_0 block-aligned column slice must be byte-exact with zero re-quantization.
        let mut q8_bytes = Vec::new();
        ops::quantize_q8_0(&w_f32, &mut q8_bytes);
        let raw_q8 = Raw2D { ty: GgmlType::Q8_0, bytes: Cow::Owned(q8_bytes.clone()), n_in, n_out };
        let q0 = slice_cols(&raw_q8, 0, 32).unwrap();
        let q1 = slice_cols(&raw_q8, 32, 64).unwrap();
        assert_eq!((q0.ty, q1.ty), (GgmlType::Q8_0, GgmlType::Q8_0));
        for r in 0..n_out {
            let mut rebuilt = Vec::with_capacity(68);
            rebuilt.extend_from_slice(&q0.bytes[r * 34..(r + 1) * 34]);
            rebuilt.extend_from_slice(&q1.bytes[r * 34..(r + 1) * 34]);
            assert_eq!(&rebuilt[..], &q8_bytes[r * 68..(r + 1) * 68]);
        }

        // Q5_0 block-aligned column slice must be byte-exact (22 bytes per 32-element block).
        let q5_bytes: Vec<u8> = (0..n_out * (n_in / 32) * 22).map(|i| (i * 31 % 251) as u8).collect();
        let raw_q5 = Raw2D { ty: GgmlType::Q5_0, bytes: Cow::Owned(q5_bytes.clone()), n_in, n_out };
        assert_eq!(GgmlType::Q5_0.bytes_for(32), 22);
        let p0 = slice_cols(&raw_q5, 0, 32).unwrap();
        let p1 = slice_cols(&raw_q5, 32, 64).unwrap();
        assert_eq!((p0.ty, p1.ty), (GgmlType::Q5_0, GgmlType::Q5_0));
        for r in 0..n_out {
            let mut rebuilt = Vec::with_capacity(44);
            rebuilt.extend_from_slice(&p0.bytes[r * 22..(r + 1) * 22]);
            rebuilt.extend_from_slice(&p1.bytes[r * 22..(r + 1) * 22]);
            assert_eq!(&rebuilt[..], &q5_bytes[r * 44..(r + 1) * 44]);
        }

        // Unaligned Q8_0 column slice falls back to exact F32 dequantized slice.
        let qu = slice_cols(&raw_q8, 16, 48).unwrap();
        assert_eq!((qu.ty, qu.n_in, qu.n_out), (GgmlType::F32, 32, n_out));
        let mut row0 = vec![0.0f32; n_in];
        ops::dequant_gguf_row(GgmlType::Q8_0, &q8_bytes[..68], &mut row0).unwrap();
        for k in 0..32 {
            let got = f32::from_le_bytes(qu.bytes[k * 4..k * 4 + 4].try_into().unwrap());
            assert_eq!(got, row0[16 + k]);
        }
    }

    /// Two-rank TP parity vs the f32 oracle (uses GPUs `[0, 1]` when >= 2 GPUs exist, else co-locates
    /// two ranks on GPU 0 via separate streams). Skips when no NVIDIA driver is present.
    #[test]
    fn cuda_tp2_matches_reference_prefill_decode_verify_truncate() {
        if !crate::driver_present() {
            eprintln!("skip cuda_tp2_matches_reference_prefill_decode_verify_truncate: no NVIDIA driver on this host");
            return;
        }
        let n_dev = cudarc::driver::result::device::get_count().unwrap_or(0);
        let ordinals = if n_dev >= 2 { vec![0, 1] } else { vec![0, 0] };
        std::env::set_var("TLLM_NH_CHUNK", "8");
        std::env::set_var("TLLM_NH_SEQ_SSM_MAX", "4");
        let path = build_synthetic_nemotron_h_gguf("cuda-nh-tp2-parity");
        let oracle = NemotronHRef::load(&path).unwrap();
        let g = Gguf::open(&path).unwrap();
        let cfg = NhConfig::from_gguf(&g).unwrap();
        drop(g);
        let opts = NhLoadOpts {
            ordinal: ordinals[0],
            ordinals,
            cc: ComputeCap::new(8, 0),
            kv_bytes_budget: 0,
            kv_cache_dtype: "f16".into(),
            kv_block_size: 8,
            max_context: 64,
            max_rows: 12,
            max_seqs: 4,
            allreduce_strategy: String::new(),
        };
        let mut gpu = NemotronHBackend::load_gguf(&path, cfg, opts).unwrap();
        assert_eq!(gpu.world(), 2);
        let bt: Vec<u32> = (0..8).collect();
        let item = |seq: u64, tokens: Vec<u32>, start_pos: usize| ForwardItem {
            seq,
            tokens,
            start_pos,
            block_table: bt.clone(),
            need_logits: true,
            embed_overrides: vec![],
        };
        let mut st = oracle.new_state();
        let seq = 1u64;
        let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 1) % 31 + 1).collect();
        let c = oracle.forward(&mut st, &prompt);
        let o = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(c.last().unwrap(), &o[0], "tp2 prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = oracle.forward(&mut st, &[tok]);
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("tp2 decode pos {pos}"));
            pos += 1;
        }
        let snap = st.clone();
        let c_ver = oracle.forward(&mut st, &[5, 7, 9]);
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &bt).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("tp2 verify row {i}"));
        }
        st = snap;
        let _ = oracle.forward(&mut st, &[5]);
        pos += 1;
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = oracle.forward(&mut st, &[tok]);
            let o = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &o[0], &format!("tp2 decode after truncate pos {pos}"));
            pos += 1;
        }
        let mut st2 = oracle.new_state();
        let c1 = oracle.forward(&mut st, &[2]);
        let c2 = oracle.forward(&mut st2, &[1, 2, 3, 4]);
        let o = gpu.forward(&[item(seq, vec![2], pos), item(2, vec![1, 2, 3, 4], 0)]).unwrap();
        agree(&c1[0], &o[0], "tp2 mixed batch decode row");
        agree(c2.last().unwrap(), &o[1], "tp2 mixed batch prefill row");
        gpu.release(seq);
        gpu.release(2);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn dense_and_bank_byte_estimates_match_upload_paths() {
        // Cascade-3 Q4_K_S dense projection converted to Q8_0 (with and without redundant frag copy).
        let (n_in, n_out) = (2688usize, 3712usize);
        let raw_q4k = GgmlType::Q4K.bytes_for((n_in * n_out) as u64) as u64;
        let q8_only = estimate_dense_proj_bytes(GgmlType::Q4K, n_in, n_out, false, false);
        let q8_plus_frag = estimate_dense_proj_bytes(GgmlType::Q4K, n_in, n_out, false, true);
        let exp_q8 = GgmlType::Q8_0.bytes_for((n_in * n_out) as u64) as u64 + PAD as u64;
        assert_eq!(q8_only, exp_q8);
        assert_eq!(q8_plus_frag, exp_q8 * 2);
        assert!(q8_only > raw_q4k && q8_plus_frag > raw_q4k * 3);
        // MXFP4 dense projection never allocates a fragment copy.
        assert_eq!(
            estimate_dense_proj_bytes(GgmlType::Q8_0, n_in, n_out, true, true),
            GgmlType::MXFP4.bytes_for((n_in * n_out) as u64) as u64 + PAD as u64
        );
        // Non-32-aligned weights stay native when a GPU kernel exists.
        assert_eq!(
            estimate_dense_proj_bytes(GgmlType::F32, 30, 16, false, true),
            GgmlType::F32.bytes_for(30 * 16) as u64 + PAD as u64
        );
        // Phase 18 added native Q5_K / Q6_K I8MoeKernels (21/21 sub-BF16 formats, 0 spills).
        assert!(crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q5K, 256));
        assert!(crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q6K, 256));
        assert!(!crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q4K, 2688));
        assert!(!crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q4K, 1856));
        assert!(crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q4K, 256));
        assert!(crate::w4_marlin::W4MarlinKernels::supports_i8_moe(GgmlType::Q8_0, 2688));
    }

    #[test]
    fn tiered_headroom_preserves_batch_state_instead_of_1seq_cliff() {
        let mib = 1u64 << 20;
        // Cascade-3 TP1 geometry: 47.62 MiB/seq, max_seqs=64, top_k=6, local_exp=128,
        // Q5_0 slot_bytes ~6.54 MiB, 4 remaining tiered layers.
        let state_bytes = 49_930_240u64;
        let slot_bytes = 6_859_776u64;
        let base_headroom = (512 + 6 + 256) * mib + slot_bytes;
        let max_seqs = 64;
        let rem_tiered = 4;
        let min_pool = slot_bytes * 6 * rem_tiered as u64;

        // 1. Just below full_headroom + min_pool: previously collapsed from 64 seqs to 1-seq;
        //    now preserves nearly all 64 sequences while keeping n_slots >= top_k.
        let just_short = base_headroom + state_bytes * max_seqs as u64 + min_pool - 10 * mib;
        let p = plan_tiered_headroom(
            just_short,
            base_headroom,
            state_bytes,
            max_seqs,
            rem_tiered,
            128,
            6,
            slot_bytes,
            None,
        )
        .unwrap();
        assert!(p.reserved_seqs >= 60, "expected >= 60 reserved seqs, got {}", p.reserved_seqs);
        assert!(p.n_slots >= 6, "expected n_slots >= top_k, got {}", p.n_slots);
        assert!(just_short - p.headroom >= min_pool);

        // 2. Tight 24 GiB GPU (~1.8 GiB above base_headroom): preserves >= 32 seqs for B=32 decode.
        let tight = base_headroom + 1800 * mib;
        let p = plan_tiered_headroom(tight, base_headroom, state_bytes, max_seqs, rem_tiered, 128, 6, slot_bytes, None)
            .unwrap();
        assert!(p.reserved_seqs >= 32, "expected >= 32 reserved seqs for B=32, got {}", p.reserved_seqs);
        assert!(p.n_slots >= 6, "expected n_slots >= top_k, got {}", p.n_slots);

        // 3. Ample headroom: keeps full max_seqs and grants surplus VRAM to slots (clamped to local_exp).
        let ample = base_headroom + state_bytes * max_seqs as u64 + 8000 * mib;
        let p = plan_tiered_headroom(ample, base_headroom, state_bytes, max_seqs, rem_tiered, 128, 6, slot_bytes, None)
            .unwrap();
        assert_eq!(p.reserved_seqs, max_seqs);
        assert_eq!(p.n_slots, 128);

        // 4. Extreme tight VRAM: still succeeds with 1-seq + reduced slots, and returns None below 1-seq + 1 slot.
        let extreme = base_headroom + state_bytes + 2 * slot_bytes;
        let p =
            plan_tiered_headroom(extreme, base_headroom, state_bytes, max_seqs, rem_tiered, 128, 6, slot_bytes, None)
                .unwrap();
        assert_eq!(p.reserved_seqs, 1);
        assert!(p.n_slots >= 1 && p.n_slots < 6);
        assert!(plan_tiered_headroom(
            base_headroom + state_bytes + slot_bytes,
            base_headroom,
            state_bytes,
            max_seqs,
            rem_tiered,
            128,
            6,
            slot_bytes,
            None
        )
        .is_none());

        // 5. Resident reserve factors in full state_reserve_est + top_k slots for remaining layers.
        let res = tiered_res_reserve(
            3000 * mib,
            512 * mib,
            6 * mib,
            state_bytes * max_seqs as u64,
            256 * mib,
            0,
            slot_bytes,
            6,
            128,
            4,
        );
        assert!(
            res >= 512 * mib + 6 * mib + state_bytes * max_seqs as u64 + 256 * mib + min_pool,
            "res_reserve {res} too small to protect full state + top_k slots"
        );
        // TP2 case (half state_bytes, half local_exp): stays well below ~12 GiB free headroom.
        let tp2_res = tiered_res_reserve(
            3000 * mib,
            512 * mib,
            6 * mib,
            (state_bytes / 2) * max_seqs as u64,
            256 * mib,
            0,
            slot_bytes,
            6,
            64,
            4,
        );
        assert!(tp2_res < 4000 * mib, "tp2_res unexpectedly large: {tp2_res}");
    }
}
