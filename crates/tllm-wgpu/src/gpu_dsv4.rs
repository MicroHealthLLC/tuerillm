//! GPU-resident forward pass for DeepSeek-V4.1-Flash (`deepseek41`), streaming-capable.
//!
//! One decode token, one prefill chunk or a speculative-verify batch is recorded into one command buffer per
//! segment: 4-stream hyper-connections (Sinkhorn mix kernels, lagged pre-mix), Engram gather + gate, MQA with a
//! sliding window and per-head sinks over raw rows plus indexer-selected compressed rows, the ratio-2 compressor,
//! the lightning indexer top-k, the grouped low-rank output projection and the sqrt-softplus MoE with a shared
//! expert. MoE layers whose routed experts do not all fit VRAM split the command buffer at the router: the routing
//! is read back, the experts are brought into the layer's VRAM arena ([`crate::expert_arena`], GPU only, in waves
//! when a step needs more experts than slots) and the layer's expert work then runs. The GPU copy of the KV state
//! is authoritative; `truncate_seq` only moves the length (every cached row is recomputed when re-run).

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use tllm_core::kv::SeqId;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, DsDesc, InkWRef};
use crate::expert_arena::{
    arena_ahead_copy, arena_ahead_plan, arena_route, arena_wave_load, pred_cands, read_seg, Ahead, PredTarget,
    PRED_ROWS,
};
use crate::expert_predict::MAX_LEAD;
use crate::gpu_decode::fused::{FusedPipes, GluAct};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, MoeCache, Pipes, Rec, PARAM_SLOT, PARAM_SLOTS,
};
use crate::gpu_dsv4_shaders::*;
use crate::gpu_qwen4_shaders::Q4_EXPAND_WGSL;
use crate::moe_shaders::{MoeCombineParams, MoePackJobsParams, MoeRouteParams, MulMatIdParams, MOE_JOB_STRIDE};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams};
use crate::wview::AsWeight;

/// Most keys one attention row may touch (`window + top_k`), bounded by the kernel's shared scores.
const MAX_KEYS: usize = 1024;
const MAX_WAVE_TOKENS: usize = 8;

struct Kern {
    pipe: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

fn kern(device: &wgpu::Device, label: &str, wgsl: &str, spec: &str) -> Kern {
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    for (i, c) in spec.chars().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: i as u32 + 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: c == 'r' },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries });
    let module = crate::device::create_module(
        device,
        wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
    );
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    Kern { pipe, layout }
}

struct DsPipes {
    expand: Kern,
    rms: Kern,
    hc_split: Kern,
    pre_norm: Kern,
    hc_post: Kern,
    engram: Kern,
    rope: Kern,
    comp_pool: Kern,
    idx_topk: Kern,
    attn: Kern,
    regroup: Kern,
    swiglu: Kern,
}

impl DsPipes {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            expand: kern(device, "ds-expand", Q4_EXPAND_WGSL, "rw"),
            rms: kern(device, "ds-rms", DS_RMS_WGSL, "rrw"),
            hc_split: kern(device, "ds-hc-split", DS_HC_SPLIT_WGSL, "rrw"),
            pre_norm: kern(device, "ds-pre-norm", DS_PRE_NORM_WGSL, "rrrw"),
            hc_post: kern(device, "ds-hc-post", DS_HC_POST_WGSL, "rrw"),
            engram: kern(device, "ds-engram", DS_ENGRAM_WGSL, "rrw"),
            rope: kern(device, "ds-rope", DS_ROPE_WGSL, "rrw"),
            comp_pool: kern(device, "ds-comp-pool", DS_COMP_POOL_WGSL, "rrrw"),
            idx_topk: kern(device, "ds-idx-topk", DS_IDX_TOPK_WGSL, "rrrww"),
            attn: kern(device, "ds-attn", DS_ATTN_WGSL, "rrrrrrrw"),
            regroup: kern(device, "ds-regroup", DS_REGROUP_WGSL, "rw"),
            swiglu: kern(device, "ds-swiglu", DS_SWIGLU_WGSL, "rrw"),
        }
    }
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    q_a_norm: wgpu::Buffer,
    kv_norm: wgpu::Buffer,
    sinks: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    hcw_attn: wgpu::Buffer,
    hcw_ffn: wgpu::Buffer,
    comp_norm: Option<wgpu::Buffer>,
    idx_k_norm: Option<wgpu::Buffer>,
    engram_gate: Option<wgpu::Buffer>,
    router_bias: wgpu::Buffer,
}

struct GpuSeq {
    /// Per layer: raw (RoPE'd) K = V rows `[cap][hd]`.
    raw: Vec<wgpu::Buffer>,
    /// Per kv-source layer: compressor state `[cap][hd]` (kv, then gate scores) and the compressed rows / indexer
    /// keys `[cap / ratio + 2][hd | idx_dim]`.
    ckv: Vec<Option<wgpu::Buffer>>,
    csc: Vec<Option<wgpu::Buffer>>,
    comp: Vec<Option<wgpu::Buffer>>,
    ik: Vec<Option<wgpu::Buffer>>,
    cap: usize,
    len: usize,
}

struct Scratch {
    m_cap: usize,
    emb: wgpu::Buffer,
    res: wgpu::Buffer,
    xnf: wgpu::Buffer,
    mm: wgpu::Buffer,
    mix_attn: wgpu::Buffer,
    mix_ffn: [wgpu::Buffer; 2],
    cur: wgpu::Buffer,
    qa: wgpu::Buffer,
    qan: wgpu::Buffer,
    q: wgpu::Buffer,
    kvt: wgpu::Buffer,
    ckv_t: wgpu::Buffer,
    csc_t: wgpu::Buffer,
    comp_tmp: wgpu::Buffer,
    ik_tmp: wgpu::Buffer,
    iq: wgpu::Buffer,
    iw: wgpu::Buffer,
    scores: wgpu::Buffer,
    sel: wgpu::Buffer,
    ao: wgpu::Buffer,
    oa: wgpu::Buffer,
    oa_rg: wgpu::Buffer,
    blk: wgpu::Buffer,
    eng_emb: Vec<wgpu::Buffer>,
    eng_kv: wgpu::Buffer,
    xn: wgpu::Buffer,
    moe_logits: wgpu::Buffer,
    moe_route: wgpu::Buffer,
    moe_jobs: wgpu::Buffer,
    moe_jobs_dn: wgpu::Buffer,
    moe_g: wgpu::Buffer,
    moe_u: wgpu::Buffer,
    moe_mid: wgpu::Buffer,
    moe_fd: wgpu::Buffer,
    fo: wgpu::Buffer,
    moe_cold: wgpu::Buffer,
    sh_g: wgpu::Buffer,
    sh_u: wgpu::Buffer,
    sh_mid: wgpu::Buffer,
    sh_out: wgpu::Buffer,
    moe_pred: wgpu::Buffer,
    moe_pred_route: Vec<wgpu::Buffer>,
    staging_seg: wgpu::Buffer,
    xf: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
}

struct Dims {
    n: usize,
    nh: usize,
    hd: usize,
    rd: usize,
    half: usize,
    qa: usize,
    nq: usize,
    groups: usize,
    hpg: usize,
    in_g: usize,
    lora: usize,
    ih: usize,
    id: usize,
    top_k: usize,
    window: usize,
    n_exp: usize,
    n_used: usize,
    max_ff: usize,
    max_sff: usize,
    e_in: usize,
    n_eng: usize,
    max_tokens: usize,
    /// Smallest compress ratio of any compressed layer (sizes the shared top-k score rows).
    min_ratio: usize,
}

pub(crate) struct DsGpuDecoder {
    desc: DsDesc,
    dims: Dims,
    base: Pipes,
    fused: FusedPipes,
    ip: DsPipes,
    layers: Vec<LayerBufs>,
    out_norm: wgpu::Buffer,
    dummy: wgpu::Buffer,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    chunk_cap: usize,
    wave_cap: usize,
    /// Plain / YaRN RoPE tables `[pos][half]`.
    ropes: [(wgpu::Buffer, wgpu::Buffer); 2],
    rope_cap: usize,
    /// `TLLM_DS_TRACE`: per-layer residual snapshots `[layer][rows * 4n]` (debug only) and their readback buffer.
    trace: Option<(wgpu::Buffer, wgpu::Buffer)>,
    moe_hot: Vec<usize>,
    moe_cache: std::sync::Mutex<MoeCache>,
}

fn rd_buf(device: &wgpu::Device, label: &str, floats: usize) -> wgpu::Buffer {
    scratch_buf(device, label, floats.max(4))
}

fn up64(v: usize) -> usize {
    v.div_ceil(64) * 64
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &DsDesc, dm: &Dims, m: usize, wave_cap: usize) -> Self {
        let n = dm.n;
        let hcn = 4 * n;
        let b = |label: &str, floats: usize| rd_buf(device, label, floats);
        let slots = m * dm.n_used;
        let nb = m / dm.min_ratio + 2;
        let max_vis = dm.max_tokens / dm.min_ratio + 2;
        let pc = pred_cands(dm.n_used, dm.n_exp).max(1);
        Self {
            m_cap: m,
            emb: b("ds_emb", m * n),
            res: b("ds_res", m * hcn),
            xnf: b("ds_xnf", m * hcn),
            mm: b("ds_mm", m * 24),
            mix_attn: b("ds_mix_attn", m * 24),
            mix_ffn: [b("ds_mix_ffn0", m * 24), b("ds_mix_ffn1", m * 24)],
            cur: b("ds_cur", m * n),
            qa: b("ds_qa", m * dm.qa),
            qan: b("ds_qan", m * dm.qa),
            q: b("ds_q", m * dm.nq),
            kvt: b("ds_kvt", m * dm.hd),
            ckv_t: b("ds_ckv_t", m * dm.hd),
            csc_t: b("ds_csc_t", m * dm.hd),
            comp_tmp: b("ds_comp_tmp", nb * dm.hd),
            ik_tmp: b("ds_ik_tmp", nb * dm.id),
            iq: b("ds_iq", m * dm.ih * dm.id),
            iw: b("ds_iw", m * dm.ih),
            scores: b("ds_scores", m * max_vis),
            sel: b("ds_sel", m * (dm.top_k + 1)),
            ao: b("ds_ao", dm.groups * up64(m * dm.in_g)),
            oa: b("ds_oa", dm.groups * up64(m * dm.lora)),
            oa_rg: b("ds_oa_rg", m * dm.groups * dm.lora),
            blk: b("ds_blk", m * n),
            eng_emb: (0..dm.n_eng).map(|_| b("ds_eng_emb", m * dm.e_in)).collect(),
            eng_kv: b("ds_eng_kv", m * 5 * n),
            xn: b("ds_xn", m * n),
            moe_logits: b("ds_moe_logits", m * dm.n_exp),
            moe_route: b("ds_moe_route", slots * 2),
            moe_jobs: b("ds_moe_jobs", slots * MOE_JOB_STRIDE),
            moe_jobs_dn: b("ds_moe_jobs_dn", slots * MOE_JOB_STRIDE),
            moe_g: b("ds_moe_g", slots * dm.max_ff),
            moe_u: b("ds_moe_u", slots * dm.max_ff),
            moe_mid: b("ds_moe_mid", slots * dm.max_ff),
            moe_fd: b("ds_moe_fd", slots * n),
            fo: b("ds_fo", m * n),
            moe_cold: b("ds_moe_cold", m * n),
            sh_g: b("ds_sh_g", m * dm.max_sff),
            sh_u: b("ds_sh_u", m * dm.max_sff),
            sh_mid: b("ds_sh_mid", m * dm.max_sff),
            sh_out: b("ds_sh_out", m * n),
            moe_pred: b("ds_moe_pred", PRED_ROWS * dm.n_exp),
            moe_pred_route: (0..MAX_LEAD).map(|_| b("ds_moe_pred_route", PRED_ROWS * 2 * pc)).collect(),
            staging_seg: staging_buf(device, "ds_staging_seg", slots * 2 + m * n + MAX_LEAD * PRED_ROWS * 2 * pc),
            xf: b("ds_xf", m * n),
            logits: b("ds_logits", wave_cap * d.vocab),
            staging_logits: staging_buf(device, "ds_staging_logits", wave_cap * d.vocab),
        }
    }
}

fn read_staging(device: &wgpu::Device, buf: &wgpu::Buffer, floats: usize) -> Result<Vec<f32>> {
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..(floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    crate::profile::wait(device);
    rx.recv().context("wgpu map channel closed")?.context("mapping deepseek41 readback")?;
    let v: Vec<f32> = bytemuck::cast_slice(&buf.slice(..(floats * 4) as u64).get_mapped_range()).to_vec();
    buf.unmap();
    Ok(v)
}

/// `[pos][half]` cos / sin tables of the layer's frequencies (`RopeTab`, f64 angles like the CPU reference).
fn rope_tables(freqs: &[f64], cap: usize) -> (Vec<f32>, Vec<f32>) {
    let half = freqs.len();
    let mut c = vec![0.0f32; cap * half.max(1)];
    let mut s = vec![0.0f32; cap * half.max(1)];
    for pos in 0..cap {
        for (i, &f) in freqs.iter().enumerate() {
            let ang = pos as f64 * f;
            c[pos * half + i] = ang.cos() as f32;
            s[pos * half + i] = ang.sin() as f32;
        }
    }
    (c, s)
}

impl DsGpuDecoder {
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_DS_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.ds_desc()?;
        let device = &accel.device;
        let reject = |why: &str| {
            tracing::info!("DeepSeek-V4.1 GPU graph disabled: {why}");
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[dsv4] disabled: {why}");
            }
        };
        let c = &desc.cfg;
        let n = desc.hidden;
        if c.hc != 4 || c.rope_dim == 0 || !c.rope_dim.is_multiple_of(2) || c.head_dim > 512 || c.rope_dim > c.head_dim
        {
            reject("unsupported geometry");
            return None;
        }
        if c.window + c.idx_top_k > MAX_KEYS || c.idx_heads * c.idx_dim > 4096 || c.idx_dim < c.rope_dim {
            reject("unsupported attention budget");
            return None;
        }
        if c.ratios.iter().any(|&r| r > 2) {
            reject("only compress ratios 1 and 2 are supported");
            return None;
        }
        let check_w = |w: &InkWRef, head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[dsv4] not resident: {}", w.name);
                }
                return false;
            };
            if !head && gw.chunks.len() != 1 {
                return false;
            }
            (gw.scale - 1.0).abs() < f32::EPSILON
                && accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some()
                && check_kquant_align(gw.ty, w.n_in)
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        let nq = c.n_head * c.head_dim;
        let in_g = c.n_head / c.o_groups * c.head_dim;
        let mut max_ff = 1usize;
        let mut max_sff = 1usize;
        let mut moe_hot = Vec::with_capacity(desc.layers.len());
        let qa = desc.layers[0].wq_a.n_out;
        let e_in = desc.engram.as_ref().map_or(0, |e| e.n_cols() * e.head_dim);
        for (il, l) in desc.layers.iter().enumerate() {
            let mut ok = l.wq_a.n_out == qa
                && l.wq_b.n_in == qa
                && l.wq_b.n_out == nq
                && l.wkv.n_out == c.head_dim
                && l.wo_a.n_in == in_g
                && l.wo_a.n_out == c.o_groups * c.o_lora
                && l.wo_b.n_in == c.o_groups * c.o_lora
                && l.wo_b.n_out == n
                && l.hc_attn.fn_w.n_in == 4 * n
                && l.hc_attn.fn_w.n_out == 24
                && l.hc_ffn.fn_w.n_in == 4 * n
                && l.hc_ffn.fn_w.n_out == 24
                && l.sinks.len() >= c.n_head
                && l.moe.router.n_out == l.moe.n_experts
                && l.moe.bias.len() >= l.moe.n_experts;
            let mut ws: Vec<&InkWRef> = vec![&l.wq_a, &l.wq_b, &l.wkv, &l.wo_a, &l.wo_b, &l.moe.router];
            ws.extend([&l.hc_attn.fn_w, &l.hc_ffn.fn_w]);
            if let Some(cp) = &l.comp {
                ok &= cp.wkv.n_out == c.head_dim
                    && cp.wgate.as_ref().is_none_or(|w| w.n_out == c.head_dim)
                    && cp.wgate.is_some() == (c.ratios[il] > 1)
                    && cp.idx_k.n_out == c.idx_dim;
                ws.extend([&cp.wkv, &cp.idx_k]);
                ws.extend(cp.wgate.as_ref());
            }
            if let Some((qb, pj)) = &l.idx {
                ok &= qb.n_out == c.idx_heads * c.idx_dim && pj.n_out == c.idx_heads;
                ws.extend([qb, pj]);
            }
            if let Some((kv, _)) = &l.engram {
                ok &= kv.n_in == e_in && kv.n_out == 5 * n;
                ws.push(kv);
            }
            if let Some((sg, su, sd)) = &l.moe.shared {
                ok &= sg.n_out == su.n_out && sd.n_in == sg.n_out;
                max_sff = max_sff.max(sg.n_out);
                ws.extend([sg, su, sd]);
            }
            if !ok || !ws.iter().all(|w| check_w(w, false)) {
                reject(&format!("layer {il} shape / weight check"));
                return None;
            }
            // Routed experts: `hot` VRAM slots per layer (all of them: resident).
            let mut hot = l.moe.n_experts;
            for name in [&l.moe.gate, &l.moe.up, &l.moe.down] {
                hot = match accel.expert_banks.get(name) {
                    Some(b)
                        if b.chunks.len() == 1
                            && accel.pipelines.moe.mul_mat_id_pipeline_for(b.ty, b.n_in).is_some()
                            && check_kquant_align(b.ty, b.n_in) =>
                    {
                        hot.min(b.n_vram_experts)
                    }
                    _ => 0,
                };
            }
            if hot == 0 {
                reject(&format!("layer {il}: no VRAM expert slots"));
                return None;
            }
            let (g, u, dn) =
                (&accel.expert_banks[&l.moe.gate], &accel.expert_banks[&l.moe.up], &accel.expert_banks[&l.moe.down]);
            if g.n_out != l.moe.n_ff || u.n_out != l.moe.n_ff || g.n_in != n || dn.n_in != l.moe.n_ff || dn.n_out != n {
                reject(&format!("layer {il}: expert shapes"));
                return None;
            }
            max_ff = max_ff.max(l.moe.n_ff);
            moe_hot.push(if hot >= l.moe.n_experts { usize::MAX } else { hot });
        }
        let n_exp = desc.layers[0].moe.n_experts;
        if desc.layers.iter().any(|l| l.moe.n_experts != n_exp) || n_exp > 1024 || desc.n_used == 0 {
            reject("expert counts");
            return None;
        }
        let ctx_env = std::env::var("TLLM_WGPU_DS_MAX_CTX").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let by_buf = accel.max_single_buf as usize / (c.head_dim * 4);
        // Layers at or after the candidate-block source would need the second selection level beyond
        // `block_size * top_k_blocks` compressed rows.
        let cand_limit = c.cand.map_or(usize::MAX, |(bs, kb)| {
            (c.cand_src..c.ratios.len())
                .filter(|&il| c.ratios[il] > 0)
                .map(|il| bs * kb * c.ratios[il])
                .min()
                .unwrap_or(usize::MAX)
        });
        let max_tokens =
            ctx_env.unwrap_or(32768).min(desc.max_context.max(256)).min(by_buf).min(1 << 20).min(cand_limit);
        let min_ratio = c.ratios.iter().copied().filter(|&r| r > 0).min().unwrap_or(2);
        if max_tokens < 64 {
            reject("KV buffer limit");
            return None;
        }
        let lim = accel.max_single_buf as usize;
        if desc.vocab * 4 > lim {
            reject("vocabulary exceeds the buffer limit");
            return None;
        }
        let dims = Dims {
            n,
            nh: c.n_head,
            hd: c.head_dim,
            rd: c.rope_dim,
            half: c.rope_dim / 2,
            qa,
            nq,
            groups: c.o_groups,
            hpg: c.n_head / c.o_groups,
            in_g,
            lora: c.o_lora,
            ih: c.idx_heads,
            id: c.idx_dim,
            top_k: c.idx_top_k,
            window: c.window,
            n_exp,
            n_used: desc.n_used,
            max_ff,
            max_sff,
            e_in,
            n_eng: desc.engram.as_ref().map_or(0, |e| e.layers.len()),
            max_tokens,
            min_ratio,
        };
        let per_tok = [
            (max_tokens / min_ratio + 2) * 4,
            4 * n * 4,
            desc.n_used * n * 4,
            desc.n_used * max_ff * 4,
            n_exp * 4,
            qa.max(nq) * 4,
        ]
        .into_iter()
        .max()
        .unwrap_or(4);
        let chunk_cap = crate::gpu_decode::prefill_chunk().min((lim / per_tok.max(1)).max(1)).min(512);
        let wave_cap = MAX_WAVE_TOKENS.min(chunk_cap).min((lim / (desc.vocab * 4)).max(1));

        let fb = |label: &str, v: &[f32]| f32_buf(device, label, v);
        let layers: Vec<LayerBufs> = desc
            .layers
            .iter()
            .map(|l| LayerBufs {
                attn_norm: fb("ds_attn_norm", &l.attn_norm),
                q_a_norm: fb("ds_q_a_norm", &l.q_a_norm),
                kv_norm: fb("ds_kv_norm", &l.kv_norm),
                sinks: fb("ds_sinks", &l.sinks),
                ffn_norm: fb("ds_ffn_norm", &l.ffn_norm),
                hcw_attn: fb("ds_hcw_attn", &l.hc_attn.hcw),
                hcw_ffn: fb("ds_hcw_ffn", &l.hc_ffn.hcw),
                comp_norm: l.comp.as_ref().map(|c| fb("ds_comp_norm", &c.norm)),
                idx_k_norm: l.comp.as_ref().map(|c| fb("ds_idx_k_norm", &c.idx_k_norm)),
                engram_gate: l.engram.as_ref().map(|e| fb("ds_engram_gate", &e.1)),
                router_bias: fb("ds_router_bias", &l.moe.bias),
            })
            .collect();
        let s = Scratch::allocate(device, &desc, &dims, 1, 1);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ds_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (r0, r1) = crate::cpu::ds_rope_freqs(&desc.cfg);
        let (c0, s0) = rope_tables(&r0, 64);
        let (c1, s1) = rope_tables(&r1, 64);
        let moe_cache = std::sync::Mutex::new(MoeCache::new(
            moe_hot
                .iter()
                .enumerate()
                .map(|(il, &h)| (h != usize::MAX).then(|| (desc.layers[il].moe.n_experts, h, desc.n_used))),
        ));
        Some(Self {
            dims,
            base: Pipes::new(device),
            fused: FusedPipes::new(device, &accel.pipelines),
            ip: DsPipes::new(device),
            layers,
            out_norm: fb("ds_out_norm", &desc.output_norm),
            dummy: fb("ds_dummy", &[0.0; 4]),
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            wave_cap,
            ropes: [(fb("ds_cos0", &c0), fb("ds_sin0", &s0)), (fb("ds_cos1", &c1), fb("ds_sin1", &s1))],
            rope_cap: 64,
            trace: None,
            moe_hot,
            moe_cache,
            desc,
        })
    }

    pub(crate) fn split_layers(&self) -> usize {
        self.moe_hot.iter().filter(|&&h| h != usize::MAX).count()
    }

    /// Smallest per-layer hot-slot count among split layers (0 when nothing is split).
    pub(crate) fn arena_slots(&self) -> usize {
        self.moe_hot.iter().copied().filter(|&h| h != usize::MAX).min().unwrap_or(0)
    }

    pub(crate) fn expert_arena_stats(&self) -> crate::expert_arena::ExpertArenaStats {
        self.moe_cache.lock().map(|g| g.stats).unwrap_or_default()
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    /// Cached rows past `new_len` are recomputed when their positions run again, so only the length moves.
    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        if let Some(gs) = self.seqs.get_mut(&seq) {
            gs.len = gs.len.min(new_len);
        }
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dims, new_m, self.wave_cap);
        Ok(())
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.dims.max_tokens {
            bail!("context {need} exceeds the GPU KV limit ({} tokens)", self.dims.max_tokens);
        }
        let device = &accel.device;
        let n_layers = self.desc.layers.len();
        let dm = &self.dims;
        let entry = self.seqs.entry(seq).or_insert_with(|| GpuSeq {
            raw: Vec::new(),
            ckv: vec![None; n_layers],
            csc: vec![None; n_layers],
            comp: vec![None; n_layers],
            ik: vec![None; n_layers],
            cap: 0,
            len: 0,
        });
        if entry.cap >= need && !entry.raw.is_empty() {
            return Ok(());
        }
        let new_cap = need.next_power_of_two().max(512).min(dm.max_tokens.max(need));
        let mkbuf = |floats: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ds_kv"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ds_kv_grow") });
        let mut copied = false;
        let old_cap = entry.cap;
        let old_len = entry.len;
        let mut grow = |old: Option<&wgpu::Buffer>, floats: usize, copy_floats: usize| -> wgpu::Buffer {
            let nb = mkbuf(floats);
            if let (Some(o), true) = (old, copy_floats > 0) {
                enc.copy_buffer_to_buffer(o, 0, &nb, 0, (copy_floats * 4) as u64);
                copied = true;
            }
            nb
        };
        let hd = dm.hd;
        let mut raw = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            raw.push(grow(entry.raw.get(il), new_cap * hd, if old_cap > 0 { old_len * hd } else { 0 }));
            if self.desc.layers[il].comp.is_some() {
                let ratio = self.desc.cfg.ratios[il].max(1);
                let nblk = new_cap / ratio + 2;
                let ob = old_len / ratio + 1;
                entry.ckv[il] =
                    Some(grow(entry.ckv[il].as_ref(), new_cap * hd, if old_cap > 0 { old_len * hd } else { 0 }));
                if ratio > 1 {
                    entry.csc[il] =
                        Some(grow(entry.csc[il].as_ref(), new_cap * hd, if old_cap > 0 { old_len * hd } else { 0 }));
                }
                entry.comp[il] = Some(grow(entry.comp[il].as_ref(), nblk * hd, if old_cap > 0 { ob * hd } else { 0 }));
                entry.ik[il] =
                    Some(grow(entry.ik[il].as_ref(), nblk * dm.id, if old_cap > 0 { ob * dm.id } else { 0 }));
            }
        }
        entry.raw = raw;
        if copied {
            crate::profile::submit(&accel.queue, enc.finish());
        }
        entry.cap = new_cap;
        if self.rope_cap < new_cap {
            let (r0, r1) = crate::cpu::ds_rope_freqs(&self.desc.cfg);
            let (c0, s0) = rope_tables(&r0, new_cap);
            let (c1, s1) = rope_tables(&r1, new_cap);
            self.ropes = [
                (f32_buf(device, "ds_cos0", &c0), f32_buf(device, "ds_sin0", &s0)),
                (f32_buf(device, "ds_cos1", &c1), f32_buf(device, "ds_sin1", &s1)),
            ];
            self.rope_cap = new_cap;
        }
        Ok(())
    }

    /// Forward `tokens`; returns the last token's logits row (`need_logits && !all_logits`) or one row per token.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        let per_token = all_logits && need_logits && tokens.len() > 1;
        let n_dim = self.desc.hidden;
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let cap = if per_token { self.wave_cap } else { self.chunk_cap };
            let n = (tokens.len() - off).min(cap);
            let is_last = off + n == tokens.len();
            let mut ov: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
            for (o, flat) in overrides {
                let rows = flat.len() / n_dim.max(1);
                for r in 0..rows {
                    let at = o + r;
                    if at >= off && at < off + n {
                        ov.push((at - off, std::sync::Arc::new(flat[r * n_dim..(r + 1) * n_dim].to_vec())));
                    }
                }
            }
            let rows = self.run_chunk(
                inner,
                accel,
                seq,
                &tokens[off..off + n],
                start_pos + off,
                need_logits && (per_token || is_last),
                per_token,
                &ov,
            )?;
            out.extend(rows);
            off += n;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        accel: &WgpuAccel,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_rows: bool,
        overrides: &[(usize, std::sync::Arc<Vec<f32>>)],
    ) -> Result<Vec<Vec<f32>>> {
        let m = tokens.len();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let (emb, eng) = inner.ds_prepare(seq, tokens, start_pos, overrides)?;
        self.ensure_scratch(accel, m)?;
        self.ensure_seq(accel, seq, start_pos + m)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            if gs.len != start_pos {
                bail!("DeepSeek-V4.1 GPU state is at {} but the batch starts at {start_pos}", gs.len);
            }
        }
        queue.write_buffer(&self.s.emb, 0, bytemuck::cast_slice(&emb));
        for (e, rows) in eng.iter().enumerate() {
            queue.write_buffer(&self.s.eng_emb[e], 0, bytemuck::cast_slice(rows));
        }
        drop(book);
        let vocab = self.desc.vocab;
        let n_rows = if !need_logits {
            0
        } else if all_rows {
            m
        } else {
            1
        };
        let trace_on = std::env::var_os("TLLM_DS_TRACE").is_some();
        if trace_on {
            let floats = self.desc.layers.len() * m * 4 * self.dims.n;
            if self.trace.as_ref().is_none_or(|t| (t.0.size() as usize) < floats * 4) {
                self.trace = Some((
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("ds_trace"),
                        size: (floats * 4) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    staging_buf(device, "ds_trace_staging", floats),
                ));
            }
        }
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ds_forward") });
        let gs = self.seqs.remove(&seq).unwrap();
        let res = {
            let _rec = crate::profile::scope(crate::profile::Bucket::Record);
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ds_forward_seg"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            let r = Rec {
                device,
                queue,
                params: &self.params,
                pass: Some(pass),
                slot: 0,
                max_wg: accel.pipelines.max_workgroups_per_dim,
                enc: Some(enc),
                timer: None,
            };
            let mut gb = Gb { d: self, accel, inner, r, m, pos0: start_pos };
            let run = gb.run(&gs, n_rows, all_rows);
            gb.r.pass = None;
            let enc = gb.r.enc.take();
            run.map(|()| enc.unwrap())
        };
        let mut enc = match res {
            Ok(e) => e,
            Err(e) => {
                self.seqs.insert(seq, gs);
                return Err(e);
            }
        };
        let s = &self.s;
        if n_rows > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (n_rows * vocab * 4) as u64);
        }
        if let Some((tb, ts)) = self.trace.as_ref().filter(|_| trace_on) {
            let floats = self.desc.layers.len() * m * 4 * self.dims.n;
            enc.copy_buffer_to_buffer(tb, 0, ts, 0, (floats * 4) as u64);
        }
        crate::profile::submit(queue, enc.finish());
        if let Some((_, ts)) = self.trace.as_ref().filter(|_| trace_on) {
            let per = m * 4 * self.dims.n;
            let all = read_staging(device, ts, self.desc.layers.len() * per)?;
            for (il, c) in all.chunks_exact(per).enumerate() {
                eprintln!("[dsgpu] l_out-{il} sum={:.4}", c.iter().map(|&x| f64::from(x)).sum::<f64>());
            }
        }
        let mut gs = gs;
        gs.len = start_pos + m;
        self.seqs.insert(seq, gs);
        if n_rows == 0 {
            return Ok(vec![]);
        }
        let raw = read_staging(device, &s.staging_logits, n_rows * vocab)?;
        Ok(raw.chunks_exact(vocab).map(|c| c[..self.desc.vocab_unpadded].to_vec()).collect())
    }
}

/// Graph builder: owns the dispatch recorder and the per-graph token count.
struct Gb<'a, 'r> {
    d: &'a DsGpuDecoder,
    accel: &'a WgpuAccel,
    inner: &'a CpuGgufBackend,
    r: Rec<'r>,
    m: usize,
    pos0: usize,
}

fn bind(b: &wgpu::Buffer, off: u64, size: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: off, size: NonZeroU64::new(size.max(4)) })
}

impl<'a, 'r> Gb<'a, 'r> {
    fn k(&mut self, k: &Kern, bufs: &[&wgpu::Buffer], prm: &[u32], groups: (u32, u32, u32)) -> Result<()> {
        let v: Vec<&dyn AsWeight> = bufs.iter().map(|b| *b as &dyn AsWeight).collect();
        self.r.dispatch(&k.pipe, &k.layout, &v, bytemuck::cast_slice(prm), groups)
    }

    fn copy(
        &mut self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        len: usize,
        src_off: usize,
        dst_off: usize,
    ) -> Result<()> {
        let d = self.d;
        let g = self.r.elem_groups(len);
        let prm = CopyParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, wg_x: g.0 };
        self.r.dispatch(&d.base.copy, &d.base.l_ro_rw, &[src, dst], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    fn add(&mut self, dst: &wgpu::Buffer, src: &wgpu::Buffer, len: usize) -> Result<()> {
        let d = self.d;
        let pl = &self.accel.pipelines;
        let g = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        let _ = pl;
        self.r.dispatch(&d.base.add, &d.base.l_rw_ro, &[dst, src], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// `out[rows][n_out] = x[rows][n_in] * W^T` with `x` / `out` read at byte offsets and the weight `w_extra` words in.
    fn mm_at(
        &mut self,
        w: &InkWRef,
        x: (&wgpu::Buffer, u64),
        out: (&wgpu::Buffer, u64),
        rows: usize,
        n_out: usize,
        w_extra: u32,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let n_in = w.n_in;
        let w_off = gw.chunks[0].buf.w_off() + w_extra;
        let xb = bind(x.0, x.1, (rows * n_in * 4) as u64);
        let ob = bind(out.0, out.1, (rows * n_out * 4) as u64);
        if rows >= crate::shaders::GEMM_MIN_ROWS {
            if let Some(gemm) = pl.gemm_pipeline_for(gw.ty, n_in, n_out, rows) {
                let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn_for(gw.ty, n_out, rows));
                let (gx, gy) = tiled_workgroups(n_tiles, max_wg);
                let gz = (rows as u32).div_ceil(pl.gemm_bm_for(gw.ty, n_out, rows));
                let prm =
                    MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: rows as u32, out_tile_x: gx, w_off };
                return self.r.dispatch_res(
                    gemm,
                    &pl.layout_ro_ro_rw,
                    vec![xb, gw.chunks[0].buf.binding(), ob],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, gz),
                );
            }
        }
        let (pipe, rpw) = pl.matvec_pipeline_for(gw.ty, n_in).context("no matvec kernel")?;
        let (gx, gy) = pl.matvec_groups_for(gw.ty, n_out, n_in);
        let prm = MatvecParams { n_in: n_in as u32, n_out: n_out as u32, n_rows: rows as u32, out_tile_x: gx, w_off };
        self.r.dispatch_res(
            pipe,
            &pl.layout_ro_ro_rw,
            vec![xb, gw.chunks[0].buf.binding(), ob],
            bytemuck::bytes_of(&prm),
            (gx, gy, (rows as u32).div_ceil(rpw)),
        )
    }

    fn mm(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        self.mm_at(w, (x, 0), (out, 0), rows, w.n_out, 0)
    }

    fn lm_head(&mut self, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let w = &self.d.desc.lm_head;
        let gw = self.accel.weights.get(&w.name).context("resident LM head missing")?;
        if gw.chunks.len() == 1 {
            return self.mm(w, x, out, rows);
        }
        if rows != 1 {
            bail!("chunked LM head supports one logits row per graph");
        }
        let (pipe, _) = pl.matvec_pipeline_for(gw.ty, w.n_in).context("no matvec kernel")?;
        let mut row_start = 0usize;
        for c in &gw.chunks {
            let (gx, gy) = pl.matvec_groups_for(gw.ty, c.rows, w.n_in);
            let prm = MatvecParams {
                n_in: w.n_in as u32,
                n_out: c.rows as u32,
                n_rows: 1,
                out_tile_x: gx,
                w_off: c.buf.w_off(),
            };
            let out_res = bind(out, (row_start * 4) as u64, (c.rows * 4) as u64);
            self.r.dispatch_res(
                pipe,
                &pl.layout_ro_ro_rw,
                vec![x.as_entire_binding(), c.buf.binding(), out_res],
                bytemuck::bytes_of(&prm),
                (gx, gy, 1),
            )?;
            row_start += c.rows;
        }
        Ok(())
    }

    fn rms(
        &mut self,
        x: &wgpu::Buffer,
        w: Option<&wgpu::Buffer>,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        out_row0: usize,
    ) -> Result<()> {
        let d = self.d;
        let prm =
            [dim as u32, d.desc.eps.to_bits(), u32::from(w.is_some()), dim as u32, dim as u32, 0, out_row0 as u32, 0];
        self.k(&d.ip.rms, &[x, w.unwrap_or(&d.dummy), out], &prm, (rows as u32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn rope(
        &mut self,
        buf: &wgpu::Buffer,
        table: usize,
        n_vec: usize,
        vec_len: usize,
        rot_off: usize,
        heads: usize,
        pos0: usize,
        pos_step: usize,
        inverse: bool,
        vec0: usize,
    ) -> Result<()> {
        let d = self.d;
        let half = d.dims.half;
        let g = self.r.elem_groups(n_vec * half);
        let prm = [
            n_vec as u32,
            vec_len as u32,
            rot_off as u32,
            half as u32,
            heads as u32,
            pos0 as u32,
            pos_step as u32,
            u32::from(inverse),
            vec0 as u32,
            g.0,
            0,
            0,
        ];
        let (c, s) = &d.ropes[table];
        self.k(&d.ip.rope, &[c, s, buf], &prm, (g.0, g.1, 1))
    }

    fn swiglu(&mut self, g: &wgpu::Buffer, u: &wgpu::Buffer, out: &wgpu::Buffer, len: usize) -> Result<()> {
        let d = self.d;
        let eg = self.r.elem_groups(len);
        let prm = [len as u32, eg.0, d.desc.swiglu_clamp.to_bits(), 0];
        self.k(&d.ip.swiglu, &[g, u, out], &prm, (eg.0, eg.1, 1))
    }

    fn mul_mat_id(
        &mut self,
        name: &str,
        x: &wgpu::Buffer,
        jobs: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_groups: usize,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let bank = self.accel.expert_banks.get(name).context("resident expert bank missing")?;
        let pipe = pl.moe.mul_mat_id_pipeline_for(bank.ty, bank.n_in).context("no mul_mat_id pipeline")?;
        let (gx, gy) = pl.moe.mul_mat_id_groups_for(bank.ty, bank.n_out, bank.n_in, self.r.max_wg);
        let prm = MulMatIdParams {
            n_in: bank.n_in as u32,
            n_out: bank.n_out as u32,
            n_groups: n_groups as u32,
            out_tile_x: gx,
            exp_stride_bytes: bank.exp_stride_bytes as u32,
            w_off: bank.chunks[0].w_off(),
            _p2: 0,
            _p3: 0,
        };
        self.r.dispatch(
            pipe,
            &pl.layout_ro3_rw,
            &[x, &bank.chunks[0], jobs, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, n_groups as u32),
        )
    }

    fn run(&mut self, gs: &GpuSeq, n_rows: usize, all_rows: bool) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let (n, m) = (d.dims.n, self.m);
        let hcn = 4 * n;
        if m * 4 > 65535 {
            bail!("too many rows for one graph");
        }
        {
            let g = self.r.elem_groups(m * hcn);
            let prm = [m as u32, n as u32, 4u32, g.0];
            self.k(&d.ip.expand, &[&s.emb, &s.res], &prm, (g.0, g.1, 1))?;
        }
        let mut pre_prev: Option<usize> = None;
        for il in 0..desc.layers.len() {
            let l = &desc.layers[il];
            let lb = &d.layers[il];
            // Engram: gated n-gram value added to every stream.
            if let (Some((ekv, _)), Some(gate), Some(ec)) = (&l.engram, &lb.engram_gate, &desc.engram) {
                let e = ec.index_of(il).context("engram layer index")?;
                self.mm(ekv, &s.eng_emb[e], &s.eng_kv, m)?;
                let prm = [n as u32, 4, desc.eps.to_bits(), 0];
                self.k(&d.ip.engram, &[&s.eng_kv, gate, &s.res], &prm, ((m * 4) as u32, 1, 1))?;
            }
            // Attention sublayer.
            self.hc_mix(&l.hc_attn.fn_w, &lb.hcw_attn, &s.mix_attn)?;
            let prev = pre_prev.map(|i| &s.mix_ffn[i]);
            self.pre_norm(prev, &lb.attn_norm, &s.cur, 0, m)?;
            self.attention(gs, il)?;
            self.hc_post(&s.blk, &s.mix_attn)?;
            // FFN sublayer.
            let fi = il % 2;
            self.hc_mix(&l.hc_ffn.fn_w, &lb.hcw_ffn, &s.mix_ffn[fi])?;
            self.pre_norm(Some(&s.mix_attn), &lb.ffn_norm, &s.xn, 0, m)?;
            self.moe(il)?;
            self.hc_post(&s.fo, &s.mix_ffn[fi])?;
            if let Some((tb, _)) = &d.trace {
                self.copy(&s.res, tb, m * hcn, 0, il * m * hcn)?;
            }
            pre_prev = Some(fi);
        }
        if n_rows > 0 {
            let pp = &s.mix_ffn[pre_prev.context("no layers")?];
            let (row0, rows) = if all_rows { (0, m) } else { (m - 1, 1) };
            self.pre_norm(Some(pp), &d.out_norm, &s.xf, row0, rows)?;
            self.lm_head(&s.xf, &s.logits, rows)?;
        }
        Ok(())
    }

    /// `mix[t]` (`pre | post | comb`) of every row of `res`.
    fn hc_mix(&mut self, fn_w: &InkWRef, hcw: &wgpu::Buffer, mix: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let (n, m) = (d.dims.n, self.m);
        self.rms(&s.res, None, &s.xnf, m, 4 * n, 0)?;
        self.mm(fn_w, &s.xnf, &s.mm, m)?;
        let prm = [m as u32, d.desc.cfg.sinkhorn as u32, d.desc.cfg.hc_eps.to_bits(), 0];
        self.k(&d.ip.hc_split, &[&s.mm, hcw, mix], &prm, ((m as u32).div_ceil(64), 1, 1))
    }

    fn pre_norm(
        &mut self,
        mix: Option<&wgpu::Buffer>,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        row0: usize,
        rows: usize,
    ) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let prm = [d.dims.n as u32, 4, d.desc.eps.to_bits(), u32::from(mix.is_some()), row0 as u32, 0, 0, 0];
        self.k(&d.ip.pre_norm, &[&s.res, mix.unwrap_or(&d.dummy), w, out], &prm, (rows as u32, 1, 1))
    }

    fn hc_post(&mut self, x: &wgpu::Buffer, mix: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let (n, m) = (d.dims.n, self.m);
        let g = self.r.elem_groups(m * n);
        let prm = [m as u32, n as u32, g.0, 0];
        self.k(&d.ip.hc_post, &[x, mix, &d.s.res], &prm, (g.0, g.1, 1))
    }

    fn attention(&mut self, gs: &GpuSeq, il: usize) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let c = &d.desc.cfg;
        let l = &d.desc.layers[il];
        let lb = &d.layers[il];
        let m = self.m;
        let (hd, rd) = (dm.hd, dm.rd);
        let nope = hd - rd;
        let ratio = c.ratios[il];
        let table = usize::from(ratio != 0);
        let pos0 = self.pos0;
        let eps = d.desc.eps.to_bits();

        self.mm(&l.wq_a, &s.cur, &s.qa, m)?;
        self.rms(&s.qa, Some(&lb.q_a_norm), &s.qan, m, dm.qa, 0)?;
        self.mm(&l.wq_b, &s.qan, &s.q, m)?;
        self.rope(&s.q, table, m * dm.nh, hd, nope, dm.nh, pos0, 1, false, 0)?;
        // Raw K = V rows, stored RoPE'd at their positions.
        self.mm(&l.wkv, &s.cur, &s.kvt, m)?;
        let raw = &gs.raw[il];
        self.rms(&s.kvt, Some(&lb.kv_norm), raw, m, hd, pos0)?;
        self.rope(raw, table, m, hd, nope, 1, pos0, 1, false, pos0)?;

        if let (Some(cp), Some(cn), Some(ikn)) = (&l.comp, &lb.comp_norm, &lb.idx_k_norm) {
            let ckv = gs.ckv[il].as_ref().context("ckv state")?;
            let csc = match &cp.wgate {
                Some(wg) => {
                    let csc = gs.csc[il].as_ref().context("csc state")?;
                    self.mm(wg, &s.cur, &s.csc_t, m)?;
                    self.copy(&s.csc_t, csc, m * hd, 0, pos0 * hd)?;
                    csc
                }
                None => &d.dummy,
            };
            self.mm(&cp.wkv, &s.cur, &s.ckv_t, m)?;
            self.copy(&s.ckv_t, ckv, m * hd, 0, pos0 * hd)?;
            let (b0, b1) = (pos0 / ratio, (pos0 + m) / ratio);
            if b1 > b0 {
                let nb = b1 - b0;
                let prm = [hd as u32, eps, b0 as u32, ratio as u32];
                self.k(&d.ip.comp_pool, &[ckv, csc, cn, &s.comp_tmp], &prm, (nb as u32, 1, 1))?;
                self.mm(&cp.idx_k, &s.comp_tmp, &s.ik_tmp, nb)?;
                let ik_rows = gs.ik[il].as_ref().context("indexer keys")?;
                self.rms(&s.ik_tmp, Some(ikn), ik_rows, nb, dm.id, b0)?;
                self.rope(ik_rows, 1, nb, dm.id, dm.id - rd, 1, ratio * b0, ratio, false, b0)?;
                self.rope(&s.comp_tmp, 1, nb, hd, nope, 1, ratio * b0, ratio, false, 0)?;
                let comp_rows = gs.comp[il].as_ref().context("compressed rows")?;
                self.copy(&s.comp_tmp, comp_rows, nb * hd, 0, b0 * hd)?;
            }
        }
        if ratio != 0 {
            let src = c.kv_src[il] as usize;
            if let Some((qb, pj)) = &l.idx {
                self.mm(qb, &s.qan, &s.iq, m)?;
                self.mm(pj, &s.cur, &s.iw, m)?;
                self.rope(&s.iq, 1, m * dm.ih, dm.id, dm.id - rd, dm.ih, pos0, 1, false, 0)?;
                let ik_rows = gs.ik[src].as_ref().context("indexer keys of the source layer")?;
                let max_vis = dm.max_tokens / dm.min_ratio + 2;
                let wscale = (1.0 / ((dm.id * dm.ih) as f32).sqrt()).to_bits();
                let prm =
                    [dm.top_k as u32, dm.ih as u32, dm.id as u32, pos0 as u32, max_vis as u32, wscale, ratio as u32, 0];
                self.k(&d.ip.idx_topk, &[&s.iq, &s.iw, ik_rows, &s.scores, &s.sel], &prm, (m as u32, 1, 1))?;
            }
        }
        {
            let src = if ratio != 0 { c.kv_src[il] as usize } else { il };
            let comp_rows = if ratio != 0 { gs.comp[src].as_ref().context("compressed rows")? } else { &d.dummy };
            let gstride = up64(m * dm.in_g);
            let prm = [
                hd as u32,
                rd as u32,
                dm.window as u32,
                dm.top_k as u32,
                pos0 as u32,
                (1.0 / (hd as f32).sqrt()).to_bits(),
                u32::from(ratio != 0),
                dm.hpg as u32,
                dm.nh as u32,
                m as u32,
                gstride as u32,
                dm.half as u32,
            ];
            let (cs, sn) = &d.ropes[table];
            self.k(
                &d.ip.attn,
                &[&s.q, raw, comp_rows, &s.sel, &lb.sinks, cs, sn, &s.ao],
                &prm,
                ((m * dm.nh) as u32, 1, 1),
            )?;
        }
        // Grouped low-rank output projection: group g reads its slice of `ao` and rows `g * lora..` of `wo_a`.
        let gw = self.accel.weights.get(&l.wo_a.name).context("wo_a missing")?;
        let row_words = (gw.ty.bytes_for(l.wo_a.n_in as u64) / 4) as u32;
        let gstride_x = up64(m * dm.in_g);
        let gstride_o = up64(m * dm.lora);
        for g in 0..dm.groups {
            self.mm_at(
                &l.wo_a,
                (&s.ao, (g * gstride_x * 4) as u64),
                (&s.oa, (g * gstride_o * 4) as u64),
                m,
                dm.lora,
                g as u32 * dm.lora as u32 * row_words,
            )?;
        }
        let eg = self.r.elem_groups(m * dm.groups * dm.lora);
        let prm = [m as u32, dm.groups as u32, dm.lora as u32, gstride_o as u32, eg.0, 0, 0, 0];
        self.k(&d.ip.regroup, &[&s.oa, &s.oa_rg], &prm, (eg.0, eg.1, 1))?;
        self.mm(&l.wo_b, &s.oa_rg, &s.blk, m)
    }

    /// Router, grouped routed experts (resident or through the layer's VRAM arena) and the shared expert -> `fo`.
    fn moe(&mut self, il: usize) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let l = &desc.layers[il].moe;
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.n_used;
        let n_slots = m * top_k;
        let accel = self.accel;
        self.mm(&l.router, &s.xn, &s.moe_logits, m)?;
        let prm = MoeRouteParams {
            n_tokens: m as u32,
            n_experts: d.dims.n_exp as u32,
            top_k: top_k as u32,
            use_sigmoid: 2,
            norm_weights: u32::from(desc.norm_weights),
            has_bias: 1,
            weights_scale: desc.weights_scale,
            _p: 0,
        };
        {
            let pl = &accel.pipelines;
            self.r.dispatch(
                &pl.moe.route,
                &pl.layout_ro_ro_rw,
                &[&s.moe_logits, &d.layers[il].router_bias, &s.moe_route],
                bytemuck::bytes_of(&prm),
                (m as u32, 1, 1),
            )?;
        }
        let hot = d.moe_hot[il];
        if hot == usize::MAX {
            return self.routed(il, true);
        }
        let device = &accel.device;
        let queue = &accel.queue;
        // Predict the next split layers' routing from this layer's FFN input.
        let mut pred_meta: Vec<(usize, usize, usize, Vec<&String>)> = Vec::new();
        let pm = m.min(PRED_ROWS);
        let pred_targets = if m == 1 && crate::expert_arena::skip_decode_lookahead() {
            Vec::new()
        } else {
            d.moe_cache.lock().unwrap_or_else(|e| e.into_inner()).lookahead(il)
        };
        for (il2, lead) in pred_targets {
            let l2 = &desc.layers[il2].moe;
            let kc = pred_cands(top_k, l2.n_experts);
            if kc == 0 {
                continue;
            }
            self.mm(&l2.router, &s.xn, &s.moe_pred, pm)?;
            let p_prm = MoeRouteParams {
                n_tokens: pm as u32,
                n_experts: l2.n_experts as u32,
                top_k: kc as u32,
                use_sigmoid: 2,
                norm_weights: 0,
                has_bias: 1,
                weights_scale: 0.0,
                _p: 0,
            };
            let pl = &accel.pipelines;
            self.r.dispatch(
                &pl.moe.route,
                &pl.layout_ro_ro_rw,
                &[&s.moe_pred, &d.layers[il2].router_bias, &s.moe_pred_route[lead - 1]],
                bytemuck::bytes_of(&p_prm),
                (pm as u32, 1, 1),
            )?;
            pred_meta.push((il2, lead, pm * kc * 2, vec![&l2.gate, &l2.up, &l2.down]));
        }
        self.r.pass = None;
        let route_words = n_slots * 2;
        let xn_words = m * n;
        let pred_words: usize = pred_meta.iter().map(|p| p.2).sum();
        self.r.enc().copy_buffer_to_buffer(&s.moe_route, 0, &s.staging_seg, 0, (route_words * 4) as u64);
        self.r.enc().copy_buffer_to_buffer(&s.xn, 0, &s.staging_seg, (route_words * 4) as u64, (xn_words * 4) as u64);
        let mut pred_off = route_words + xn_words;
        for (_, lead, words, _) in &pred_meta {
            self.r.enc().copy_buffer_to_buffer(
                &s.moe_pred_route[lead - 1],
                0,
                &s.staging_seg,
                (pred_off * 4) as u64,
                (words * 4) as u64,
            );
            pred_off += words;
        }
        let fresh = || device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ds_forward_seg") });
        let done = std::mem::replace(self.r.enc(), fresh());
        crate::profile::submit(queue, done.finish());
        let host_turn = crate::profile::scope(crate::profile::Bucket::HostTurn);
        let t_ph = std::time::Instant::now();
        let seg = read_seg(device, &s.staging_seg, route_words, xn_words, pred_words)?;
        crate::expert_arena::phase_add(0, t_ph);
        let mut route = seg.route.clone();
        let banks: Vec<&String> = vec![&l.gate, &l.up, &l.down];
        let t_ph = std::time::Instant::now();
        let ro = arena_route(&d.moe_cache, il, hot, &mut route, top_k, &banks, self.inner, accel)?;
        crate::expert_arena::phase_add(1, t_ph);
        if !ro.cold.is_empty() {
            bail!("DeepSeek-V4.1 runs experts on the GPU only (cold experts reported by the arena policy)");
        }
        queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&route));
        let t_ph = std::time::Instant::now();
        let ahead = if pred_meta.is_empty() {
            Ahead::none()
        } else {
            let mut at = 0;
            let mut targets = Vec::with_capacity(pred_meta.len());
            for (il2, lead, words, nb) in &pred_meta {
                targets.push(PredTarget {
                    il: *il2,
                    lead: *lead,
                    hot: d.moe_hot[*il2],
                    banks: nb.clone(),
                    words: &seg.pred[at..at + words],
                });
                at += words;
            }
            arena_ahead_plan(&d.moe_cache, &targets, m.min(PRED_ROWS), self.inner, accel)
        };
        crate::expert_arena::phase_add(2, t_ph);
        let begin = |enc: &mut wgpu::CommandEncoder| {
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ds_forward_seg"),
                timestamp_writes: None,
            })
            .forget_lifetime()
        };
        self.r.pass = Some(begin(self.r.enc()));
        self.routed(il, true)?;
        if !ro.waves.is_empty() {
            self.copy(&s.fo, &s.moe_cold, m * n, 0, 0)?;
            for wave in &ro.waves {
                self.r.pass = None;
                let done = std::mem::replace(self.r.enc(), fresh());
                queue.submit(Some(done.finish()));
                let t_ph = std::time::Instant::now();
                arena_wave_load(&d.moe_cache, wave, &banks, self.inner, accel)?;
                crate::expert_arena::phase_add(4, t_ph);
                queue.write_buffer(&s.moe_route, 0, bytemuck::cast_slice(&wave.route));
                self.r.pass = Some(begin(self.r.enc()));
                self.routed(il, false)?;
                self.add(&s.moe_cold, &s.fo, m * n)?;
            }
            self.copy(&s.moe_cold, &s.fo, m * n, 0, 0)?;
        }
        self.r.pass = None;
        if !ahead.is_empty() {
            let done = std::mem::replace(self.r.enc(), fresh());
            crate::profile::submit(queue, done.finish());
        }
        let t_ph = std::time::Instant::now();
        arena_ahead_copy(&d.moe_cache, &ahead, self.inner, accel)?;
        crate::expert_arena::phase_add(3, t_ph);
        drop(host_turn);
        self.r.pass = Some(begin(self.r.enc()));
        Ok(())
    }

    /// The routed experts the current `moe_route` selects (their slots) plus, optionally, the shared expert -> `fo`.
    fn routed(&mut self, il: usize, with_shared: bool) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let l = &desc.layers[il].moe;
        let (n, m) = (d.dims.n, self.m);
        let top_k = desc.n_used;
        let n_slots = m * top_k;
        let pl = &self.accel.pipelines;
        let pj0 = MoePackJobsParams { n_tokens: m as u32, top_k: top_k as u32, mode: 0, _p: 0 };
        self.r.dispatch(
            &pl.moe.pack_jobs,
            &pl.moe.layout_ro_rw,
            &[&s.moe_route, &s.moe_jobs],
            bytemuck::bytes_of(&pj0),
            ((n_slots as u32).div_ceil(64), 1, 1),
        )?;
        let act = GluAct::SiluClamp(desc.swiglu_clamp);
        let fused_moe = match (self.accel.expert_banks.get(&l.gate), self.accel.expert_banks.get(&l.up)) {
            (Some(gb), Some(ub)) => {
                self.d.fused.glu_moe(&mut self.r, pl, (gb, ub), &s.xn, &s.moe_jobs, &s.moe_mid, n_slots, act)?
            }
            _ => false,
        };
        if !fused_moe {
            self.mul_mat_id(&l.gate, &s.xn, &s.moe_jobs, &s.moe_g, n_slots)?;
            self.mul_mat_id(&l.up, &s.xn, &s.moe_jobs, &s.moe_u, n_slots)?;
            self.swiglu(&s.moe_g, &s.moe_u, &s.moe_mid, n_slots * l.n_ff)?;
        }
        let pj1 = MoePackJobsParams { n_tokens: m as u32, top_k: top_k as u32, mode: 1, _p: 0 };
        self.r.dispatch(
            &pl.moe.pack_jobs,
            &pl.moe.layout_ro_rw,
            &[&s.moe_route, &s.moe_jobs_dn],
            bytemuck::bytes_of(&pj1),
            ((n_slots as u32).div_ceil(64), 1, 1),
        )?;
        self.mul_mat_id(&l.down, &s.moe_mid, &s.moe_jobs_dn, &s.moe_fd, n_slots)?;
        let g = self.r.elem_groups(m * n);
        let prm = MoeCombineParams { n_tokens: m as u32, hidden: n as u32, top_k: top_k as u32, wg_x: g.0 };
        self.r.dispatch(
            &pl.moe.combine,
            &pl.layout_ro_ro_rw,
            &[&s.moe_fd, &s.moe_route, &s.fo],
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )?;
        if let (true, Some((sg, su, sd))) = (with_shared, &l.shared) {
            let fused_sh = if sg.n_in == su.n_in && sg.n_out == su.n_out {
                match (self.accel.weights.get(&sg.name), self.accel.weights.get(&su.name)) {
                    (Some(gw), Some(uw)) => self.d.fused.glu(
                        &mut self.r,
                        &self.accel.pipelines,
                        (gw, uw),
                        &s.xn,
                        &s.sh_mid,
                        (sg.n_in, sg.n_out, m),
                        act,
                    )?,
                    _ => false,
                }
            } else {
                false
            };
            if !fused_sh {
                self.mm(sg, &s.xn, &s.sh_g, m)?;
                self.mm(su, &s.xn, &s.sh_u, m)?;
                self.swiglu(&s.sh_g, &s.sh_u, &s.sh_mid, m * sg.n_out)?;
            }
            self.mm(sd, &s.sh_mid, &s.sh_out, m)?;
            self.add(&s.fo, &s.sh_out, m * n)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::WgpuBackend;
    use crate::cpu::deepseek41_test::{build_synthetic_deepseek41_gguf, item};
    use crate::cpu::TieredBudget;
    use tllm_core::engine::Backend;

    fn agree(c: &[f32], g: &[f32], what: &str) {
        assert_eq!(c.len(), g.len(), "{what}: logits length");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in c.iter().zip(g) {
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let md = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(cos >= 0.9999 && md < 5e-3, "{what}: cosine {cos}, max diff {md}");
        assert_eq!(am(c), am(g), "{what}: argmax");
    }

    fn dsv4_graph_parity(path: std::path::PathBuf) {
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        dsv4_graph_parity_at(path, budget, false);
    }

    /// Smallest VRAM budgets that keep the dense weights resident but only some routed experts, so every MoE layer
    /// streams its experts through the arena (slots, waves, read-ahead).
    fn dsv4_split_parity(path: std::path::PathBuf) {
        let mut found = false;
        for kib in [64usize, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512] {
            let budget =
                TieredBudget { vram_bytes: (kib * 1024) as u64, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
            if crate::device::probe_adapters().is_empty() {
                return;
            }
            // CPU-only plan: the budget must keep the dense weights resident but only part of every expert bank.
            let gguf = tllm_gguf::Gguf::open(&path).unwrap();
            let cfg = crate::config::DesktopModelConfig::from_gguf(&gguf).unwrap();
            let Ok(plan) = crate::cpu::plan_tiered_placement(&gguf, &cfg, budget, 128 << 20) else { continue };
            let all_dense_on_gpu = gguf
                .tensors
                .iter()
                .filter(|t| {
                    !t.name.contains("_exps") && !t.name.contains("per_layer_token_embd") && t.name.contains("blk.")
                })
                .all(|t| plan.tier_of(&t.name) == crate::cpu::Tier::GpuVram);
            let some_split = gguf.tensors.iter().filter(|t| t.name.contains("_exps")).any(|t| {
                let l = t.name.split('.').nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
                let hot = plan.vram_experts_for(&t.name, l);
                hot > 0 && hot < t.dims[2] as usize
            });
            if all_dense_on_gpu && some_split {
                dsv4_graph_parity_at(path.clone(), budget, true);
                found = true;
                break;
            }
        }
        assert!(found, "no VRAM budget produced a split MoE layer");
    }

    fn dsv4_graph_parity_at(path: std::path::PathBuf, gpu_budget: TieredBudget, split: bool) {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("deepseek41 resident graph test SKIPPED: no wgpu adapter");
            return;
        }
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        // This graph is compared with the f32 CPU reference at 5e-3: the f16 operands of the tensor-core GEMM
        // (coop_gemm, covered by its own parity tests) flip near-tied MoE routes of this random synthetic model
        // (verify row cosine 0.93 on an RTX A5000), so the FMA tile GEMM is used here.
        let mut gpu = crate::device::without_coopmat(|| WgpuBackend::load(&path, gpu_budget, None)).unwrap();
        assert!(gpu.deepseek41_decode_active(), "DeepSeek-V4.1 GPU graph must be active");
        if split {
            assert!(gpu.ds_decoder.as_ref().unwrap().split_layers() > 0, "expected split MoE layers");
        }
        // 14 tokens: the 3-row indexer budget selects once more than 6 tokens are visible.
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8, 23, 6, 2, 11, 13, 1, 5];
        let seq = 1u64;
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "prefill");
        let mut pos = prompt.len();
        for tok in [6u32, 8, 10, 9, 11, 3] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &g[0], &format!("decode pos {pos}"));
            pos += 1;
        }
        let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        pos += 1;
        cpu.truncate_seq(seq, pos);
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 12, 13] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &g[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        cpu.truncate_seq(seq, pos - 2);
        gpu.truncate_seq(seq, pos - 2);
        let c = cpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
        let g = gpu.forward(&[item(seq, vec![12, 13, 2], pos - 2)]).unwrap();
        agree(&c[0], &g[0], "chunk after truncate");
        gpu.forward(&[item(9, prompt[..9].to_vec(), 0)]).unwrap();
        let g2 = gpu.forward(&[item(9, prompt[9..].to_vec(), 9)]).unwrap();
        let c9 = cpu.forward(&[item(9, prompt.clone(), 0)]).unwrap();
        agree(&c9[0], &g2[0], "chunked prefill");
        gpu.truncate_seq(seq, 0);
        cpu.truncate_seq(seq, 0);
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "re-prefill after truncate(0)");
    }

    #[test]
    fn deepseek41_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        dsv4_graph_parity(build_synthetic_deepseek41_gguf("gpu", false));
    }

    #[test]
    fn deepseek41_bf16_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        dsv4_graph_parity(build_synthetic_deepseek41_gguf("gpu-bf16", true));
    }

    #[test]
    fn deepseek41_split_moe_layers_stream_experts_with_cpu_parity() {
        dsv4_split_parity(build_synthetic_deepseek41_gguf("gpu-split", false));
    }

    #[test]
    fn deepseek41_kernels_parse_and_validate_with_naga() {
        use crate::gpu_dsv4_shaders::*;
        for (name, src) in [
            ("DS_RMS_WGSL", DS_RMS_WGSL),
            ("DS_HC_SPLIT_WGSL", DS_HC_SPLIT_WGSL),
            ("DS_PRE_NORM_WGSL", DS_PRE_NORM_WGSL),
            ("DS_HC_POST_WGSL", DS_HC_POST_WGSL),
            ("DS_ENGRAM_WGSL", DS_ENGRAM_WGSL),
            ("DS_ROPE_WGSL", DS_ROPE_WGSL),
            ("DS_COMP_POOL_WGSL", DS_COMP_POOL_WGSL),
            ("DS_IDX_TOPK_WGSL", DS_IDX_TOPK_WGSL),
            ("DS_ATTN_WGSL", DS_ATTN_WGSL),
            ("DS_REGROUP_WGSL", DS_REGROUP_WGSL),
            ("DS_SWIGLU_WGSL", DS_SWIGLU_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }
}
