//! Native `objc2-metal` `ConcurrentEncoder` fast path for Nemotron-H / Cascade-3
//! (`nemotron_h`, `nemotron_h_moe`) on Apple Silicon.
//!
//! Adapted from Magnitude (`magnitudedev/magnitude`, Apache-2.0):
//! * `inference/seismic/backends/metal/src/direct.rs:546-630` — single `MTLDispatchType::Concurrent`
//!   encoder per forward step with lazy `MTLBarrierScope::Buffers` barriers only between dependent
//!   stages (concurrent `wq`/`wk`/`wv`, concurrent `router`+`shared_up_relu2`, concurrent
//!   `route_jobs`+`shared_down`, concurrent per-user SSM/attention in batched decode).
//! * Dual MSL libraries via [`crate::metal_matvec::compile_matvec_library`] (`MTLMathMode::Fast`
//!   for all linear GEMV, `R=2`, batch, and 3-D expert `mul_mat_id`+`relu2` kernels) plus a safe-math
//!   library (`MTLMathMode::Safe` + `Precise`) for Mamba-2 SSM scan/SSD, norms, attention, routing,
//!   and GPU sampling.
//!
//! `TLLM_NEMH_NO_METAL_CONCURRENT=1` disables this fast path and falls back to the `wgpu` graph.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice, MTLLibrary};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;
use tllm_gguf::GgmlType;

use crate::backend::{GpuExpertBank, GpuWeightBuffer, WgpuAccel};
use crate::cpu::{CpuGgufBackend, DecodeDesc, DecodeFfn, DecodeMixer};
use crate::gpu_decode::prefill_chunk;
use crate::gpu_gemma4::BatchOut;
use crate::gpu_sample::{
    parse_record, SampleReq, FLAG_GUMBEL, FLAG_SUMS, SAMPLE_CHUNK, SAMPLE_K, SAMPLE_MAX_PARTS, SAMPLE_STRIDE,
};
use crate::metal_concurrent::{
    compile_safe_msl_library, contents_f32, contents_f32_mut, create_compute_pipeline, new_command_queue, pooled,
    raw_device, ConcurrentEncoder,
};
use crate::metal_matvec::{
    compile_matvec_library, dispatch_matvec_batch_epilogue, dispatch_matvec_batch_splitk, dispatch_mul_mat_id,
    dispatch_mul_mat_id_indirect, is_supported_type, mul_mat_id_batch_gx, MatvecPipelines, MMI_JOB_STRIDE,
};
use crate::metal_mem::{alloc_shared, raw_buffer};

/// Maximum rows of the logits buffer (batched decode & speculative verify window).
const MAX_LOGIT_ROWS: usize = 32;
/// Split-KV partitions for long-context decode attention.
const MAX_SPLITS: usize = 16;
const SPLIT_MIN_LEN: usize = 512;
/// Prompts of at least this many tokens (without checkpoints) take the chunked SSD scan.
const SSD_MIN_TOKENS: usize = 24;
/// Chunk length `L` of the chunked SSD prefill scan.
const SSD_CHUNK_L: usize = 64;

struct MtlBuf(Retained<ProtocolObject<dyn MTLBuffer>>);

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal buffers are immutable handles synchronized by command encoding
unsafe impl Send for MtlBuf {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — Metal buffers are immutable handles synchronized by command encoding
unsafe impl Sync for MtlBuf {}

impl MtlBuf {
    #[inline]
    fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.0
    }
}

struct MtlDevice(Retained<ProtocolObject<dyn MTLDevice>>);

// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — MTLDevice is thread-safe per Apple Metal documentation
unsafe impl Send for MtlDevice {}
// noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — MTLDevice is thread-safe per Apple Metal documentation
unsafe impl Sync for MtlDevice {}

struct MtlWeightChunk {
    buf: MtlBuf,
    bind_off: usize,
    rem_off: u32,
    rows: usize,
}

struct MtlWeight {
    ty: GgmlType,
    n_in: usize,
    chunks: Vec<MtlWeightChunk>,
}

struct MtlExpertBank {
    ty: GgmlType,
    n_in: usize,
    n_out: usize,
    #[allow(dead_code)]
    n_experts: usize,
    exp_stride_bytes: usize,
    buf: MtlBuf,
    bind_off: usize,
    rem_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsMslParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyMslParams {
    len: u32,
    src_off: u32,
    dst_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvMslParams {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    in_stride: u32,
    in_off: u32,
    row_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanMslParams {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    row_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GnormMslParams {
    gsz: u32,
    ng: u32,
    d_inner: u32,
    zx_stride: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvWriteMslParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rot: u32,
    neox: u32,
    use_rope: u32,
    pos: u32,
    row_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnSplitMslParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    softcap: f32,
    n_splits: u32,
    chunk: u32,
    direct: u32,
    row_off: u32,
    part_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnPrefillMslParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_tokens: u32,
    start_pos: u32,
    window: u32,
    scale: f32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnCombineMslParams {
    n_qh: u32,
    hd: u32,
    n_splits: u32,
    row_off: u32,
    part_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RouteJobsMslParams {
    n_tokens: u32,
    n_experts: u32,
    top_k: u32,
    use_sigmoid: u32,
    norm_weights: u32,
    has_bias: u32,
    weights_scale: f32,
    write_jobs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroupJobsMslParams {
    n_slots: u32,
    top_k: u32,
    n_exp: u32,
    gx_up: u32,
    gx_dn: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeFinishMslParams {
    n_tokens: u32,
    hidden: u32,
    top_k: u32,
    has_shared: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleSoftcapMslParams {
    len: u32,
    scale: f32,
    cap: f32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxMslParams {
    vocab: u32,
    n_parts: u32,
    scale: f32,
    cap: f32,
    stride: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleRowMslParam {
    k: u32,
    inv_t: f32,
    seed_lo: u32,
    seed_hi: u32,
    flags: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleBatchMslParams {
    vocab: u32,
    stride: u32,
    n_parts: u32,
    n_rows: u32,
    scale: f32,
    cap: f32,
    _p0: u32,
    _p1: u32,
    rows: [SampleRowMslParam; MAX_LOGIT_ROWS],
}

struct NemhOpsPipes {
    all: Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    copy: usize,
    rms_norm: usize,
    add_rms: usize,
    add_rms4: usize,
    mamba_conv: usize,
    mamba_scan: usize,
    ssd_prep: usize,
    ssd_intra: usize,
    ssd_state: usize,
    mamba_gnorm: usize,
    kv_write: usize,
    attn_split: usize,
    attn_combine: usize,
    attn_prefill: usize,
    route_jobs: usize,
    group_jobs: usize,
    moe_finish: usize,
    moe_finish_rms: usize,
    scale_softcap: usize,
    argmax_part: usize,
    argmax_final: usize,
    sample_part: usize,
    sample_final: usize,
}

impl NemhOpsPipes {
    fn add_pipe(
        device: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn MTLLibrary>,
        all: &mut Vec<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        entry: &str,
    ) -> Result<usize> {
        let pipe = create_compute_pipeline(device, lib, entry)?;
        if pipe.threadExecutionWidth() != 32 {
            bail!("nemh_metal: unexpected threadExecutionWidth for '{entry}'");
        }
        let idx = all.len();
        all.push(pipe);
        Ok(idx)
    }

    fn compile(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let lib = compile_safe_msl_library(device, &build_nemh_ops_msl())?;
        let mut all = Vec::with_capacity(23);
        let mut add = |name: &str| Self::add_pipe(device, &lib, &mut all, name);
        let copy = add("nemh_copy")?;
        let rms_norm = add("nemh_rms_norm")?;
        let add_rms = add("nemh_add_rms")?;
        let add_rms4 = add("nemh_add_rms4")?;
        let mamba_conv = add("nemh_mamba_conv")?;
        let mamba_scan = add("nemh_mamba_scan")?;
        let ssd_prep = add("nemh_ssd_prep")?;
        let ssd_intra = add("nemh_ssd_intra")?;
        let ssd_state = add("nemh_ssd_state")?;
        let mamba_gnorm = add("nemh_mamba_gnorm")?;
        let kv_write = add("nemh_kv_write")?;
        let attn_split = add("nemh_attn_split")?;
        let attn_combine = add("nemh_attn_combine")?;
        let attn_prefill = add("nemh_attn_prefill")?;
        let route_jobs = add("nemh_route_jobs")?;
        let group_jobs = add("nemh_group_jobs")?;
        let moe_finish = add("nemh_moe_finish")?;
        let moe_finish_rms = add("nemh_moe_finish_rms")?;
        let scale_softcap = add("nemh_scale_softcap")?;
        let argmax_part = add("nemh_argmax_part")?;
        let argmax_final = add("nemh_argmax_final")?;
        let sample_part = add("nemh_sample_part")?;
        let sample_final = add("nemh_sample_final")?;
        Ok(Self {
            all,
            copy,
            rms_norm,
            add_rms,
            add_rms4,
            mamba_conv,
            mamba_scan,
            ssd_prep,
            ssd_intra,
            ssd_state,
            mamba_gnorm,
            kv_write,
            attn_split,
            attn_combine,
            attn_prefill,
            route_jobs,
            group_jobs,
            moe_finish,
            moe_finish_rms,
            scale_softcap,
            argmax_part,
            argmax_final,
            sample_part,
            sample_final,
        })
    }

    #[inline]
    fn get(&self, idx: usize) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.all[idx]
    }
}

fn upload_f32_shared(device: &ProtocolObject<dyn MTLDevice>, label: &str, data: &[f32]) -> Result<MtlBuf> {
    let bytes = std::mem::size_of_val(data).max(16);
    let buf = alloc_shared(device, bytes, label)?;
    if !data.is_empty() {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — freshly allocated StorageModeShared buffer
        let dst = unsafe { contents_f32_mut(&buf, data.len()) };
        dst.copy_from_slice(data);
    }
    Ok(MtlBuf(buf))
}

fn alloc_f32_shared(device: &ProtocolObject<dyn MTLDevice>, label: &str, floats: usize) -> Result<MtlBuf> {
    let buf = alloc_shared(device, floats.max(4) * 4, label)?;
    Ok(MtlBuf(buf))
}

fn alloc_f16_shared(device: &ProtocolObject<dyn MTLDevice>, label: &str, elems: usize) -> Result<MtlBuf> {
    let buf = alloc_shared(device, (elems.max(8) * 2).next_multiple_of(16), label)?;
    Ok(MtlBuf(buf))
}

fn zero_shared_bytes(buf: &MtlBuf, bytes: usize) {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — StorageModeShared buffer synchronized by caller
    let dst = unsafe { contents_f32_mut(buf.raw(), bytes.div_ceil(4)) };
    dst.fill(0.0);
}

fn zero_shared(buf: &MtlBuf, floats: usize) {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — StorageModeShared buffer synchronized by caller
    let dst = unsafe { contents_f32_mut(buf.raw(), floats) };
    dst.fill(0.0);
}

fn extract_weight(gw: &GpuWeightBuffer, n_in: usize) -> Option<MtlWeight> {
    if gw.scale != 1.0 || gw.chunks.is_empty() {
        return None;
    }
    let mut chunks = Vec::with_capacity(gw.chunks.len());
    for c in &gw.chunks {
        if !is_supported_type(gw.ty, n_in, c.buf.off) {
            return None;
        }
        let raw = raw_buffer(&c.buf.buf)?;
        let bind_off = (c.buf.off & !255u64) as usize;
        let rem_off = (c.buf.off - bind_off as u64) as u32;
        chunks.push(MtlWeightChunk { buf: MtlBuf(raw), bind_off, rem_off, rows: c.rows });
    }
    Some(MtlWeight { ty: gw.ty, n_in, chunks })
}

fn extract_expert_bank(bank: &GpuExpertBank, n_experts: usize) -> Option<MtlExpertBank> {
    if bank.chunks.len() != 1 || bank.n_vram_experts < n_experts || !bank.scales.is_empty() {
        return None;
    }
    let c = &bank.chunks[0];
    if !is_supported_type(bank.ty, bank.n_in, c.off) {
        return None;
    }
    let raw = raw_buffer(&c.buf)?;
    let bind_off = (c.off & !255u64) as usize;
    let rem_off = (c.off - bind_off as u64) as u32;
    Some(MtlExpertBank {
        ty: bank.ty,
        n_in: bank.n_in,
        n_out: bank.n_out,
        n_experts,
        exp_stride_bytes: bank.exp_stride_bytes,
        buf: MtlBuf(raw),
        bind_off,
        rem_off,
    })
}

enum NemhBlock {
    Mamba2 {
        norm_w: MtlBuf,
        in_proj: String,
        out_proj: String,
        conv_w: MtlBuf,
        conv_b: Option<MtlBuf>,
        adt: MtlBuf,
        ssm_norm_w: MtlBuf,
        d_conv: usize,
        d_inner: usize,
        d_state: usize,
        n_group: usize,
        n_head: usize,
    },
    Attention {
        norm_w: MtlBuf,
        wq: String,
        wk: String,
        wv: String,
        wo: String,
        n_kv_heads: usize,
        use_rope: bool,
        swa: bool,
        window: usize,
    },
    Moe {
        norm_w: MtlBuf,
        router: String,
        router_bias: Option<MtlBuf>,
        n_experts: usize,
        top_k: usize,
        up_exps: String,
        down_exps: String,
        #[allow(dead_code)]
        expert_inter: usize,
        shared: Option<(String, String, usize)>,
    },
    DenseFfn {
        norm_w: MtlBuf,
        up: String,
        down: String,
        #[allow(dead_code)]
        inter: usize,
    },
}

#[derive(Clone, Copy)]
struct SsmLayerDims {
    conv_dim: usize,
    d_conv: usize,
    state_floats: usize,
}

impl SsmLayerDims {
    fn conv_floats(&self) -> usize {
        (self.d_conv - 1) * self.conv_dim
    }
}

struct NemhSeq {
    k: Vec<Option<MtlBuf>>,
    v: Vec<Option<MtlBuf>>,
    kv_cap: usize,
    ssm_s: Vec<Option<MtlBuf>>,
    ssm_conv: Vec<Option<MtlBuf>>,
    ck_s: Vec<Option<MtlBuf>>,
    ck_conv: Vec<Option<MtlBuf>>,
    ck_cap: usize,
    ck: Option<(usize, usize)>,
    restore: Option<usize>,
    reset: bool,
    len: usize,
    hist: Vec<u32>,
}

struct NemhDims {
    hidden: usize,
    vocab: usize,
    n_q_heads: usize,
    head_dim: usize,
    q_dim: usize,
    max_kv: usize,
    rope_dim: usize,
    rope_neox: bool,
    half_rope: usize,
    max_d_in_proj: usize,
    max_conv_dim: usize,
    max_d_inner: usize,
    max_ssm_heads: usize,
    max_dense_inter: usize,
    max_expert_inter: usize,
    max_experts: usize,
    max_top_k: usize,
    max_tokens: usize,
    logit_rows: usize,
    attn_part_stride: usize,
}

struct NemhScratch {
    m_cap: usize,
    x: MtlBuf,
    xn: MtlBuf,
    xf: MtlBuf,
    o: MtlBuf,
    fo: MtlBuf,
    q: MtlBuf,
    k: MtlBuf,
    v: MtlBuf,
    attn: MtlBuf,
    zx: MtlBuf,
    cv: MtlBuf,
    ssm_y: MtlBuf,
    ssm_yn: MtlBuf,
    ssd_dt: MtlBuf,
    ssd_cum: MtlBuf,
    sh_mid: MtlBuf,
    sh_out: MtlBuf,
    moe_logits: MtlBuf,
    moe_route: MtlBuf,
    moe_jobs_up: MtlBuf,
    moe_jobs_dn: MtlBuf,
    moe_args: MtlBuf,
    moe_mid: MtlBuf,
    moe_fd: MtlBuf,
    cos_g: MtlBuf,
    sin_g: MtlBuf,
    cos_s: MtlBuf,
    sin_s: MtlBuf,
    logits: MtlBuf,
    argmax_part: MtlBuf,
    argmax_out: MtlBuf,
    splitk: MtlBuf,
    splitk_cap: usize,
}

impl NemhScratch {
    fn allocate(device: &ProtocolObject<dyn MTLDevice>, dm: &NemhDims, m: usize) -> Result<Self> {
        let b = |label: &str, floats: usize| alloc_f32_shared(device, label, floats);
        let h = dm.hidden;
        let slots = (m * dm.max_top_k).max(1);
        let splitk_cap = 8 * m * h.max(dm.max_dense_inter).max(4096);
        Ok(Self {
            m_cap: m,
            x: b("nemh_x", m * h)?,
            xn: b("nemh_xn", m * h)?,
            xf: b("nemh_xf", h)?,
            o: b("nemh_o", m * h)?,
            fo: b("nemh_fo", m * h)?,
            q: b("nemh_q", m * dm.q_dim.max(1))?,
            k: b("nemh_k", m * dm.max_kv.max(1))?,
            v: b("nemh_v", m * dm.max_kv.max(1))?,
            attn: b("nemh_attn", m * dm.q_dim.max(1))?,
            zx: b("nemh_zx", m * dm.max_d_in_proj.max(1))?,
            cv: b("nemh_cv", m * dm.max_conv_dim.max(1))?,
            ssm_y: b("nemh_ssm_y", m * dm.max_d_inner.max(1))?,
            ssm_yn: b("nemh_ssm_yn", m * dm.max_d_inner.max(1))?,
            ssd_dt: b("nemh_ssd_dt", m * dm.max_ssm_heads.max(1))?,
            ssd_cum: b("nemh_ssd_cum", m * dm.max_ssm_heads.max(1))?,
            sh_mid: b("nemh_sh_mid", m * dm.max_dense_inter.max(1))?,
            sh_out: b("nemh_sh_out", m * h)?,
            moe_logits: b("nemh_moe_logits", m * dm.max_experts.max(1))?,
            moe_route: b("nemh_moe_route", slots * 2)?,
            moe_jobs_up: b("nemh_moe_jobs_up", slots * MMI_JOB_STRIDE)?,
            moe_jobs_dn: b("nemh_moe_jobs_dn", slots * MMI_JOB_STRIDE)?,
            moe_args: b("nemh_moe_args", 8)?,
            moe_mid: b("nemh_moe_mid", slots * dm.max_expert_inter.max(1))?,
            moe_fd: b("nemh_moe_fd", slots * h)?,
            cos_g: b("nemh_cos_g", m * dm.half_rope)?,
            sin_g: b("nemh_sin_g", m * dm.half_rope)?,
            cos_s: b("nemh_cos_s", m * dm.half_rope)?,
            sin_s: b("nemh_sin_s", m * dm.half_rope)?,
            logits: b("nemh_logits", dm.logit_rows * dm.vocab)?,
            argmax_part: b("nemh_argmax_part", dm.logit_rows * SAMPLE_MAX_PARTS * 2)?,
            argmax_out: b("nemh_argmax_out", (dm.logit_rows * 2).max(4))?,
            splitk: b("nemh_splitk", splitk_cap)?,
            splitk_cap,
        })
    }
}

struct SectionProf<'a> {
    queue: &'a ProtocolObject<dyn MTLCommandQueue>,
    enabled: bool,
    totals: Vec<(&'static str, f64, usize)>,
}

impl<'a> SectionProf<'a> {
    fn new(queue: &'a ProtocolObject<dyn MTLCommandQueue>, enabled: bool) -> Self {
        Self { queue, enabled, totals: Vec::new() }
    }

    fn mark(&mut self, ce: &mut ConcurrentEncoder, name: &'static str) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let fresh = ConcurrentEncoder::begin(self.queue, Some(name))?;
        let old = std::mem::replace(ce, fresh);
        let cb = old.end_and_commit();
        pooled(|| cb.waitUntilCompleted());
        let (t0, t1): (f64, f64) =
            unsafe { (objc2::msg_send![&*cb, GPUStartTime], objc2::msg_send![&*cb, GPUEndTime]) };
        let ms = (t1 - t0) * 1e3;
        if let Some(entry) = self.totals.iter_mut().find(|e| e.0 == name) {
            entry.1 += ms;
            entry.2 += 1;
        } else {
            self.totals.push((name, ms, 1));
        }
        Ok(())
    }

    fn dump(&self, label: &str) {
        if !self.enabled || self.totals.is_empty() {
            return;
        }
        let sum: f64 = self.totals.iter().map(|e| e.1).sum();
        eprintln!("=== [nemh-prof] {label} sum={sum:.3}ms ===");
        for &(name, ms, cnt) in &self.totals {
            let pct = if sum > 0.0 { ms * 100.0 / sum } else { 0.0 };
            eprintln!("  {name:20}: {ms:7.3} ms ({pct:5.1}%) [{cnt}x, {:.3}ms/ea]", ms / cnt as f64);
        }
    }
}

/// Native Metal `ConcurrentEncoder` Nemotron-H / Cascade-3 executor (macOS Apple Silicon).
pub(crate) struct NemhMetal {
    device: MtlDevice,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    mv_pipes: MatvecPipelines,
    ops: NemhOpsPipes,
    dims: NemhDims,
    blocks: Vec<NemhBlock>,
    ssm_dims: Vec<Option<SsmLayerDims>>,
    kv_dims: Vec<usize>,
    weights: HashMap<String, MtlWeight>,
    expert_banks: HashMap<String, MtlExpertBank>,
    lm_head_name: String,
    out_norm: MtlBuf,
    dummy: MtlBuf,
    dummy_rw: MtlBuf,
    attn_part: MtlBuf,
    attn_part_rows: usize,
    sample_part: Option<MtlBuf>,
    sample_out: Option<MtlBuf>,
    sample_rows: usize,
    eps: f32,
    attn_scale: f32,
    attn_softcap: f32,
    logit_scale: f32,
    final_softcap: f32,
    moe_use_sigmoid: bool,
    moe_norm_weights: bool,
    expert_weights_scale: f32,
    scale_embd_sqrt: bool,
    embd_scale: f32,
    inv_freq_g: Vec<f64>,
    inv_freq_s: Vec<f64>,
    s: NemhScratch,
    seqs: HashMap<SeqId, NemhSeq>,
    sample_req: Option<SampleReq>,
    sample_out_cand: Option<SampleCandidates>,
    logits_unscaled: bool,
    no_metal_batch: bool,
    no_ssd: bool,
    f16_state: bool,
    prof_m1: std::sync::atomic::AtomicUsize,
    prof_b5: std::sync::atomic::AtomicUsize,
    prof_b32: std::sync::atomic::AtomicUsize,
}

impl NemhMetal {
    /// Attempt to build the native Metal fast path for a Nemotron-H / Cascade-3 model.
    ///
    /// Returns `None` (falling back to `GpuDecoder`) when disabled via
    /// `TLLM_NEMH_NO_METAL_CONCURRENT=1`, when the model is not a resident single-block Nemotron-H
    /// stack, or when any weight / expert bank lacks a retained `MTLBuffer` or supported quant type.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var("TLLM_NEMH_NO_METAL_CONCURRENT").is_ok_and(|v| v == "1") {
            return None;
        }
        let d: DecodeDesc = inner.decode_desc()?;
        if d.dory.is_some()
            || !d.layers.iter().any(|l| matches!(l.mixer, DecodeMixer::Mamba2 { .. }))
            || inner.gguf.has_tensor("token_embd_norm.weight")
        {
            return None;
        }
        // Require pure single-block Nemotron-H layers (no post-norms, ungated MoE/dense FFN).
        for l in &d.layers {
            if matches!(l.mixer, DecodeMixer::None) == matches!(l.ffn, DecodeFfn::None)
                || l.post_attn_norm.is_some()
                || l.post_ffn_norm.is_some()
            {
                return None;
            }
            match &l.mixer {
                DecodeMixer::Mamba2 { d_state, d_inner, n_head, .. } => {
                    if *d_state % 32 != 0 || *d_state > 256 || *n_head == 0 || (*d_inner / *n_head) % 4 != 0 {
                        return None;
                    }
                }
                DecodeMixer::Attention { q_norm, k_norm, w_attn_gate, gate_packed, vres_blend, mimo, .. } => {
                    if q_norm.is_some()
                        || k_norm.is_some()
                        || w_attn_gate.is_some()
                        || *gate_packed
                        || vres_blend.is_some()
                        || mimo.is_some()
                        || !d.head_dim.is_multiple_of(4)
                        || d.head_dim > 256
                    {
                        return None;
                    }
                }
                DecodeMixer::None => {}
                _ => return None,
            }
            match &l.ffn {
                DecodeFfn::None => {}
                DecodeFfn::Dense { gate, .. } if gate.is_empty() => {}
                DecodeFfn::Moe { gate_exps, shared, shared_gate, .. }
                    if gate_exps.is_empty()
                        && shared_gate.is_none()
                        && shared.as_ref().is_none_or(|(sg, ..)| sg.is_empty()) => {}
                _ => return None,
            }
        }

        let raw_dev = raw_device(&accel.device)?;
        let queue = match new_command_queue(&raw_dev) {
            Ok(q) => q,
            Err(err) => {
                tracing::warn!(%err, "NemhMetal disabled: command queue failed");
                return None;
            }
        };
        let mv_pipes = match compile_matvec_library(&raw_dev) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(%err, "NemhMetal disabled: metal_matvec MSL compile failed");
                return None;
            }
        };
        let ops = match NemhOpsPipes::compile(&raw_dev) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(%err, "NemhMetal disabled: NemhOps MSL compile failed");
                return None;
            }
        };

        let mut weights: HashMap<String, MtlWeight> = HashMap::new();
        let mut expert_banks: HashMap<String, MtlExpertBank> = HashMap::new();
        let mut grab_w = |name: &str, n_in: usize| -> bool {
            if weights.contains_key(name) {
                return true;
            }
            let Some(gw) = accel.weights.get(name) else {
                tracing::info!(tensor = name, "NemhMetal disabled: weight not resident in accel.weights");
                return false;
            };
            let Some(mw) = extract_weight(gw, n_in) else {
                tracing::info!(tensor = name, ty = ?gw.ty, n_in, "NemhMetal disabled: unsupported weight type/alignment");
                return false;
            };
            weights.insert(name.to_owned(), mw);
            true
        };
        let mut grab_bank = |name: &str, n_experts: usize| -> bool {
            if expert_banks.contains_key(name) {
                return true;
            }
            let Some(bank) = accel.expert_banks.get(name) else {
                tracing::info!(tensor = name, "NemhMetal disabled: expert bank missing");
                return false;
            };
            let Some(mb) = extract_expert_bank(bank, n_experts) else {
                tracing::info!(
                    tensor = name,
                    ty = ?bank.ty,
                    n_vram = bank.n_vram_experts,
                    n_experts,
                    "NemhMetal disabled: expert bank split or unsupported"
                );
                return false;
            };
            expert_banks.insert(name.to_owned(), mb);
            true
        };

        let hidden = d.hidden;
        if !grab_w(&d.lm_head, hidden) {
            return None;
        }

        let mut blocks = Vec::with_capacity(d.layers.len());
        let mut ssm_dims = Vec::with_capacity(d.layers.len());
        let mut kv_dims = Vec::with_capacity(d.layers.len());
        let (mut max_kv, mut max_d_in_proj, mut max_conv_dim, mut max_d_inner, mut max_ssm_heads) =
            (1usize, 1usize, 1usize, 1usize, 1usize);

        for l in &d.layers {
            match (&l.mixer, &l.ffn) {
                (
                    DecodeMixer::Mamba2 {
                        in_proj,
                        out_proj,
                        conv_w,
                        conv_b,
                        dt_bias,
                        a,
                        d: d_vec,
                        norm_w,
                        d_conv,
                        d_inner,
                        d_state,
                        n_group,
                        n_head,
                    },
                    DecodeFfn::None,
                ) => {
                    if !grab_w(in_proj, hidden) || !grab_w(out_proj, *d_inner) {
                        return None;
                    }
                    let conv_dim = *d_inner + 2 * *n_group * *d_state;
                    let d_in_proj = 2 * *d_inner + 2 * *n_group * *d_state + *n_head;
                    max_d_in_proj = max_d_in_proj.max(d_in_proj);
                    max_conv_dim = max_conv_dim.max(conv_dim);
                    max_d_inner = max_d_inner.max(*d_inner);
                    max_ssm_heads = max_ssm_heads.max(*n_head);
                    let adt_vec: Vec<f32> = a.iter().chain(dt_bias).chain(d_vec).copied().collect();
                    blocks.push(NemhBlock::Mamba2 {
                        norm_w: upload_f32_shared(&raw_dev, "nemh_norm", &l.attn_norm).ok()?,
                        in_proj: in_proj.clone(),
                        out_proj: out_proj.clone(),
                        conv_w: upload_f32_shared(&raw_dev, "nemh_conv_w", conv_w).ok()?,
                        conv_b: match conv_b {
                            Some(b) => Some(upload_f32_shared(&raw_dev, "nemh_conv_b", b).ok()?),
                            None => None,
                        },
                        adt: upload_f32_shared(&raw_dev, "nemh_adt", &adt_vec).ok()?,
                        ssm_norm_w: upload_f32_shared(&raw_dev, "nemh_ssm_norm", norm_w).ok()?,
                        d_conv: *d_conv,
                        d_inner: *d_inner,
                        d_state: *d_state,
                        n_group: *n_group,
                        n_head: *n_head,
                    });
                    ssm_dims.push(Some(SsmLayerDims { conv_dim, d_conv: *d_conv, state_floats: *d_inner * *d_state }));
                    kv_dims.push(0);
                }
                (DecodeMixer::Attention { wq, wk, wv, wo, n_kv_heads, use_rope, swa, window, .. }, DecodeFfn::None) => {
                    let q_dim = d.n_q_heads * d.head_dim;
                    if !grab_w(wq, hidden) || !grab_w(wk, hidden) || !grab_w(wv, hidden) || !grab_w(wo, q_dim) {
                        return None;
                    }
                    let kvd = *n_kv_heads * d.head_dim;
                    max_kv = max_kv.max(kvd);
                    blocks.push(NemhBlock::Attention {
                        norm_w: upload_f32_shared(&raw_dev, "nemh_norm", &l.attn_norm).ok()?,
                        wq: wq.clone(),
                        wk: wk.clone(),
                        wv: wv.clone(),
                        wo: wo.clone(),
                        n_kv_heads: *n_kv_heads,
                        use_rope: *use_rope,
                        swa: *swa,
                        window: window.unwrap_or(0),
                    });
                    ssm_dims.push(None);
                    kv_dims.push(kvd);
                }
                (
                    DecodeMixer::None,
                    DecodeFfn::Moe {
                        router,
                        router_bias,
                        n_experts,
                        top_k,
                        up_exps,
                        down_exps,
                        expert_inter,
                        shared,
                        ..
                    },
                ) => {
                    if !grab_w(router, hidden) || !grab_bank(up_exps, *n_experts) || !grab_bank(down_exps, *n_experts) {
                        return None;
                    }
                    let sh = match shared {
                        Some((_, su, sd, s_inter)) => {
                            if !grab_w(su, hidden) || !grab_w(sd, *s_inter) {
                                return None;
                            }
                            Some((su.clone(), sd.clone(), *s_inter))
                        }
                        None => None,
                    };
                    blocks.push(NemhBlock::Moe {
                        norm_w: upload_f32_shared(&raw_dev, "nemh_norm", &l.ffn_norm).ok()?,
                        router: router.clone(),
                        router_bias: match router_bias {
                            Some(b) => Some(upload_f32_shared(&raw_dev, "nemh_rbias", b).ok()?),
                            None => None,
                        },
                        n_experts: *n_experts,
                        top_k: *top_k,
                        up_exps: up_exps.clone(),
                        down_exps: down_exps.clone(),
                        expert_inter: *expert_inter,
                        shared: sh,
                    });
                    ssm_dims.push(None);
                    kv_dims.push(0);
                }
                (DecodeMixer::None, DecodeFfn::Dense { up, down, inter, .. }) => {
                    if !grab_w(up, hidden) || !grab_w(down, *inter) {
                        return None;
                    }
                    blocks.push(NemhBlock::DenseFfn {
                        norm_w: upload_f32_shared(&raw_dev, "nemh_norm", &l.ffn_norm).ok()?,
                        up: up.clone(),
                        down: down.clone(),
                        inter: *inter,
                    });
                    ssm_dims.push(None);
                    kv_dims.push(0);
                }
                _ => return None,
            }
        }

        let lim = accel.max_single_buf as usize;
        let max_tokens = (lim / (max_kv * 4)).max(1);
        let logit_rows = MAX_LOGIT_ROWS.min((lim / (d.vocab * 4)).max(1));
        let attn_part_stride = d.n_q_heads * MAX_SPLITS * (d.head_dim + 2);
        let dims = NemhDims {
            hidden,
            vocab: d.vocab,
            n_q_heads: d.n_q_heads,
            head_dim: d.head_dim,
            q_dim: d.n_q_heads * d.head_dim,
            max_kv,
            rope_dim: d.rope_dim,
            rope_neox: d.rope_neox,
            half_rope: (d.rope_dim / 2).max(1),
            max_d_in_proj,
            max_conv_dim,
            max_d_inner,
            max_ssm_heads,
            max_dense_inter: d.max_dense_inter,
            max_expert_inter: d.max_expert_inter,
            max_experts: d.max_experts,
            max_top_k: d.max_top_k,
            max_tokens,
            logit_rows,
            attn_part_stride,
        };

        let out_norm = upload_f32_shared(&raw_dev, "nemh_out_norm", &d.output_norm).ok()?;
        let dummy = upload_f32_shared(&raw_dev, "nemh_dummy", &[0.0; 4]).ok()?;
        let dummy_rw = alloc_f32_shared(&raw_dev, "nemh_dummy_rw", 4).ok()?;
        let attn_part = alloc_f32_shared(&raw_dev, "nemh_attn_part", attn_part_stride).ok()?;
        let s = NemhScratch::allocate(&raw_dev, &dims, 1).ok()?;

        let cfg = inner.config();
        let make_inv = |base: f64| -> Vec<f64> {
            let rd = d.rope_dim.max(2);
            (0..rd / 2).map(|k| 1.0 / base.powf((2 * k) as f64 / rd as f64)).collect()
        };
        let inv_freq_g = make_inv(cfg.rope_base);
        let inv_freq_s = make_inv(cfg.rope_base_swa);

        inner.set_gpu_recurrent_state(true);

        tracing::info!(
            layers = blocks.len(),
            weights = weights.len(),
            expert_banks = expert_banks.len(),
            "Nemotron-H native Metal ConcurrentEncoder fast path enabled"
        );
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!(
                "[nemh-metal] enabled ({} layers, {} weights, {} expert banks)",
                blocks.len(),
                weights.len(),
                expert_banks.len()
            );
        }

        Some(Self {
            device: MtlDevice(raw_dev),
            queue,
            mv_pipes,
            ops,
            dims,
            blocks,
            ssm_dims,
            kv_dims,
            weights,
            expert_banks,
            lm_head_name: d.lm_head,
            out_norm,
            dummy,
            dummy_rw,
            attn_part,
            attn_part_rows: 1,
            sample_part: None,
            sample_out: None,
            sample_rows: 0,
            eps: d.eps,
            attn_scale: d.attn_scale,
            attn_softcap: d.attn_softcap,
            logit_scale: d.logit_scale,
            final_softcap: d.final_softcap,
            moe_use_sigmoid: d.moe_use_sigmoid,
            moe_norm_weights: d.moe_norm_weights,
            expert_weights_scale: d.expert_weights_scale,
            scale_embd_sqrt: cfg.scale_embd_sqrt,
            embd_scale: cfg.embd_scale,
            inv_freq_g,
            inv_freq_s,
            s,
            seqs: HashMap::new(),
            sample_req: None,
            sample_out_cand: None,
            logits_unscaled: false,
            no_metal_batch: std::env::var("TLLM_NEMH_NO_METAL_BATCH").is_ok_and(|v| v == "1"),
            no_ssd: std::env::var("TLLM_WGPU_SSD_CHUNK").is_ok_and(|v| v.trim() == "0"),
            f16_state: !std::env::var("TLLM_NEMH_F32_STATE").is_ok_and(|v| v == "1"),
            prof_m1: std::sync::atomic::AtomicUsize::new(0),
            prof_b5: std::sync::atomic::AtomicUsize::new(0),
            prof_b32: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub(crate) fn can_sample(&self) -> bool {
        self.dims.vocab > 0
    }

    pub(crate) fn set_sample_request(&mut self, req: Option<SampleReq>) {
        self.sample_req = req;
        self.sample_out_cand = None;
    }

    pub(crate) fn take_sample_result(&mut self) -> Option<SampleCandidates> {
        self.sample_req = None;
        self.sample_out_cand.take()
    }

    pub(crate) fn read_logits_row(&self) -> Result<Vec<f32>> {
        self.read_logits_row_at(0)
    }

    pub(crate) fn read_logits_row_at(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.dims.logit_rows {
            bail!("nemh_metal: logits row {row} >= logit_rows {}", self.dims.logit_rows);
        }
        let vocab = self.dims.vocab;
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — previous command buffer completed synchronously
        let slice = unsafe { contents_f32(self.s.logits.raw(), (row + 1) * vocab) };
        let mut out = slice[row * vocab..(row + 1) * vocab].to_vec();
        if self.logits_unscaled {
            for v in &mut out {
                let mut x = *v * self.logit_scale;
                if self.final_softcap > 0.0 {
                    x = self.final_softcap * (x / self.final_softcap).clamp(-15.0, 15.0).tanh();
                }
                *v = x;
            }
        }
        Ok(out)
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        let Some(gs) = self.seqs.get_mut(&seq) else {
            return;
        };
        gs.hist.truncate(new_len);
        if new_len < gs.len {
            match gs.ck {
                Some((start, n)) if new_len >= start && new_len - start < n => {
                    gs.restore = Some(new_len - start);
                    gs.ck = Some((start, new_len - start + 1));
                    gs.len = new_len;
                }
                _ => {
                    gs.restore = None;
                    gs.ck = None;
                    gs.reset = true;
                    gs.len = 0;
                }
            }
        }
    }

    fn ensure_scratch(&mut self, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(prefill_chunk().max(m));
        self.s = NemhScratch::allocate(&self.device.0, &self.dims, new_m)?;
        Ok(())
    }

    fn ensure_attn_part(&mut self, rows: usize) -> Result<()> {
        if self.attn_part_rows >= rows {
            return Ok(());
        }
        let new_rows = rows.next_power_of_two().min(self.dims.logit_rows.max(rows));
        self.attn_part = alloc_f32_shared(&self.device.0, "nemh_attn_part", new_rows * self.dims.attn_part_stride)?;
        self.attn_part_rows = new_rows;
        Ok(())
    }

    fn ensure_sample_bufs(&mut self, rows: usize) -> Result<()> {
        if self.sample_rows >= rows && self.sample_part.is_some() && self.sample_out.is_some() {
            return Ok(());
        }
        let n_parts = self.dims.vocab.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
        let new_rows = rows.next_power_of_two().min(MAX_LOGIT_ROWS).max(rows);
        self.sample_part =
            Some(alloc_f32_shared(&self.device.0, "nemh_sample_part", new_rows * n_parts * SAMPLE_STRIDE)?);
        self.sample_out = Some(alloc_f32_shared(&self.device.0, "nemh_sample_out", new_rows * SAMPLE_STRIDE)?);
        self.sample_rows = new_rows;
        Ok(())
    }

    fn ensure_seq(&mut self, seq: SeqId, need_kv: usize) -> Result<()> {
        if need_kv > self.dims.max_tokens {
            bail!("nemh_metal: context {need_kv} exceeds KV limit ({})", self.dims.max_tokens);
        }
        let n_layers = self.blocks.len();
        if !self.seqs.contains_key(&seq) {
            let mut ssm_s = Vec::with_capacity(n_layers);
            let mut ssm_conv = Vec::with_capacity(n_layers);
            for sd in &self.ssm_dims {
                match sd {
                    Some(d) => {
                        let sb = if self.f16_state {
                            let b = alloc_f16_shared(&self.device.0, "nemh_ssm_s", d.state_floats)?;
                            zero_shared_bytes(&b, d.state_floats * 2);
                            b
                        } else {
                            let b = alloc_f32_shared(&self.device.0, "nemh_ssm_s", d.state_floats)?;
                            zero_shared(&b, d.state_floats);
                            b
                        };
                        let cb = alloc_f32_shared(&self.device.0, "nemh_ssm_conv", d.conv_floats())?;
                        zero_shared(&cb, d.conv_floats());
                        ssm_s.push(Some(sb));
                        ssm_conv.push(Some(cb));
                    }
                    None => {
                        ssm_s.push(None);
                        ssm_conv.push(None);
                    }
                }
            }
            self.seqs.insert(
                seq,
                NemhSeq {
                    k: (0..n_layers).map(|_| None).collect(),
                    v: (0..n_layers).map(|_| None).collect(),
                    kv_cap: 0,
                    ssm_s,
                    ssm_conv,
                    ck_s: (0..n_layers).map(|_| None).collect(),
                    ck_conv: (0..n_layers).map(|_| None).collect(),
                    ck_cap: 0,
                    ck: None,
                    restore: None,
                    reset: false,
                    len: 0,
                    hist: Vec::new(),
                },
            );
        }
        let gs = self.seqs.get_mut(&seq).unwrap();
        if need_kv <= gs.kv_cap {
            return Ok(());
        }
        let new_cap = need_kv.max(gs.kv_cap * 2).max(1024).min(self.dims.max_tokens).max(need_kv);
        let mut old_keep: Vec<MtlBuf> = Vec::new();
        let mut ce = if gs.len > 0 { Some(ConcurrentEncoder::begin(&self.queue, Some("nemh_kv_grow"))?) } else { None };
        for (il, &kvd) in self.kv_dims.iter().enumerate() {
            if kvd == 0 {
                continue;
            }
            for (slot, label) in [(&mut gs.k[il], "nemh_kc"), (&mut gs.v[il], "nemh_vc")] {
                let nb = alloc_f32_shared(&self.device.0, label, new_cap * kvd)?;
                if let (Some(old), Some(enc)) = (slot.as_ref(), ce.as_mut()) {
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — old kept alive until wait completes
                    unsafe {
                        enc.blit_copy(old.raw(), 0, nb.raw(), 0, gs.len * kvd * 4)?;
                    }
                }
                if let Some(old) = slot.replace(nb) {
                    old_keep.push(old);
                }
            }
        }
        if let Some(enc) = ce {
            enc.end_commit_and_wait()?;
        }
        drop(old_keep);
        gs.kv_cap = new_cap;
        Ok(())
    }

    fn ensure_ck(&mut self, seq: SeqId, slots: usize) -> bool {
        let s_elem_bytes = if self.f16_state { 2usize } else { 4usize };
        let per_slot_bytes: usize =
            self.ssm_dims.iter().flatten().map(|d| d.state_floats * s_elem_bytes + d.conv_floats() * 4).sum();
        if (slots * per_slot_bytes) as u64 > (1u64 << 30) {
            return false;
        }
        let Some(gs) = self.seqs.get_mut(&seq) else {
            return false;
        };
        if gs.ck_cap >= slots {
            return true;
        }
        let mut cks = Vec::with_capacity(self.ssm_dims.len());
        let mut ckc = Vec::with_capacity(self.ssm_dims.len());
        for sd in &self.ssm_dims {
            match sd {
                Some(d) => {
                    let Ok(sb) = (if self.f16_state {
                        alloc_f16_shared(&self.device.0, "nemh_ck_s", slots * d.state_floats)
                    } else {
                        alloc_f32_shared(&self.device.0, "nemh_ck_s", slots * d.state_floats)
                    }) else {
                        return false;
                    };
                    let Ok(cb) = alloc_f32_shared(&self.device.0, "nemh_ck_conv", slots * d.conv_floats()) else {
                        return false;
                    };
                    cks.push(Some(sb));
                    ckc.push(Some(cb));
                }
                None => {
                    cks.push(None);
                    ckc.push(None);
                }
            }
        }
        gs.ck_s = cks;
        gs.ck_conv = ckc;
        gs.ck_cap = slots;
        gs.ck = None;
        true
    }

    /// Zero-allocation host preparation: dequantize token embeddings directly into `self.s.x` and
    /// populate RoPE tables (if any attention layer uses RoPE).
    fn prepare_inputs(
        &mut self,
        inner: &CpuGgufBackend,
        tokens: &[u32],
        start_pos: usize,
        positions: Option<&[usize]>,
    ) -> Result<()> {
        let m = tokens.len();
        let h = self.dims.hidden;
        let vocab = self.dims.vocab;
        let emb_t = inner.gguf.tensor("token_embd.weight")?;
        let emb_bytes = inner.gguf.tensor_bytes(emb_t)?;
        let emb_rb = emb_t.ty.bytes_for(h as u64);
        let scale = (if self.scale_embd_sqrt { (h as f32).sqrt() } else { 1.0 }) * self.embd_scale;
        let any_rope = self.blocks.iter().any(|b| matches!(b, NemhBlock::Attention { use_rope: true, .. }));

        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — previous command buffer completed synchronously
        unsafe {
            let x_dst = contents_f32_mut(self.s.x.raw(), m * h);
            for (ti, &tok) in tokens.iter().enumerate() {
                if tok as usize >= vocab {
                    bail!("nemh_metal: token {tok} >= vocab {vocab}");
                }
                let src = &emb_bytes[tok as usize * emb_rb..(tok as usize + 1) * emb_rb];
                let row = &mut x_dst[ti * h..(ti + 1) * h];
                tllm_core::ops::dequant_gguf_row(emb_t.ty, src, row)?;
                if (scale - 1.0).abs() > f32::EPSILON {
                    for v in row.iter_mut() {
                        *v *= scale;
                    }
                }
            }
            if any_rope && self.dims.rope_dim > 0 {
                let half = self.dims.half_rope;
                let cg = contents_f32_mut(self.s.cos_g.raw(), m * half);
                let sg = contents_f32_mut(self.s.sin_g.raw(), m * half);
                let cs = contents_f32_mut(self.s.cos_s.raw(), m * half);
                let ss = contents_f32_mut(self.s.sin_s.raw(), m * half);
                for ti in 0..m {
                    let pos = positions.map_or(start_pos + ti, |p| p[ti]) as f64;
                    for (k, &inv) in self.inv_freq_g.iter().enumerate() {
                        let (sn, c) = (pos * inv).sin_cos();
                        cg[ti * half + k] = c as f32;
                        sg[ti * half + k] = sn as f32;
                    }
                    for (k, &inv) in self.inv_freq_s.iter().enumerate() {
                        let (sn, c) = (pos * inv).sin_cos();
                        cs[ti * half + k] = c as f32;
                        ss[ti * half + k] = sn as f32;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens(
        &mut self,
        inner: &mut CpuGgufBackend,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        // Bring SSM state to `start_pos` first (truncate or replay recorded tokens after rollback).
        let cur_len = self.seqs.get(&seq).map_or(0, |s| s.len);
        if start_pos < cur_len {
            self.truncate_seq(seq, start_pos);
        }
        let (ssm_len, replay) = match self.seqs.get(&seq) {
            Some(gs) if gs.len < start_pos => {
                if gs.hist.len() < start_pos {
                    bail!("nemh_metal: cannot rebuild seq {seq} at pos {start_pos} (hist={})", gs.hist.len());
                }
                (gs.len, gs.hist[gs.len..start_pos].to_vec())
            }
            Some(gs) => (gs.len, Vec::new()),
            None if start_pos == 0 => (0, Vec::new()),
            None => bail!("nemh_metal: seq {seq} starts at {start_pos} without state"),
        };
        let chunk_lim = prefill_chunk();
        let mut roff = 0usize;
        while roff < replay.len() {
            let n = (replay.len() - roff).min(chunk_lim);
            self.run_chunk(inner, seq, &replay[roff..roff + n], ssm_len + roff, false, false)?;
            roff += n;
        }

        let per_token = all_logits && need_logits && tokens.len() > 1;
        let cap = if per_token { chunk_lim.min(self.dims.logit_rows) } else { chunk_lim };
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let n = (tokens.len() - off).min(cap);
            let is_last = off + n == tokens.len();
            let rows = self.run_chunk(
                inner,
                seq,
                &tokens[off..off + n],
                start_pos + off,
                need_logits && (per_token || is_last),
                per_token,
            )?;
            out.extend(rows);
            off += n;
        }
        Ok(out)
    }

    fn run_chunk(
        &mut self,
        inner: &mut CpuGgufBackend,
        seq: SeqId,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        all_rows: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let m = tokens.len();
        let sample_req = if need_logits && !all_rows && m == 1 { self.sample_req.take() } else { None };
        let t_start = std::time::Instant::now();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        self.ensure_scratch(m)?;
        self.ensure_seq(seq, start_pos + m)?;
        let ck_on = all_rows && self.ensure_ck(seq, m + 1);
        let (do_reset, do_restore) = {
            let gs = self.seqs.get_mut(&seq).unwrap();
            let r = (gs.reset, gs.restore);
            gs.reset = false;
            gs.restore = None;
            r
        };
        self.prepare_inputs(inner, tokens, start_pos, None)?;
        let vocab = self.dims.vocab;
        let greedy_gpu = sample_req.as_ref().is_some_and(|r| r.k == 1 && !r.sums && !r.gumbel);
        let sample_gpu = sample_req.is_some() && !greedy_gpu && vocab.div_ceil(SAMPLE_CHUNK) <= SAMPLE_MAX_PARTS;
        if sample_gpu {
            self.ensure_sample_bufs(1)?;
        }
        drop(book);
        let t_prep = t_start.elapsed();

        let n_rows = if !need_logits {
            0
        } else if all_rows {
            m
        } else {
            1
        };
        let need_ss = n_rows > 0 && ((self.logit_scale - 1.0).abs() > f32::EPSILON || self.final_softcap > 0.0);
        let fold_ss = (greedy_gpu || sample_gpu) && need_ss;
        self.logits_unscaled = fold_ss;

        let gs = self.seqs.remove(&seq).unwrap();
        let s_elem_bytes = if self.f16_state { 2usize } else { 4usize };
        if do_reset {
            for (il, sd) in self.ssm_dims.iter().enumerate() {
                if let (Some(d), Some(sb), Some(cb)) = (sd, gs.ssm_s[il].as_ref(), gs.ssm_conv[il].as_ref()) {
                    zero_shared_bytes(sb, d.state_floats * s_elem_bytes);
                    zero_shared(cb, d.conv_floats());
                }
            }
        }

        let encode_res = pooled(|| -> Result<usize> {
            let _rec = crate::profile::scope(crate::profile::Bucket::Record);
            let mut ce = ConcurrentEncoder::begin(&self.queue, Some("nemh_forward"))?;
            if let Some(slot) = do_restore {
                for (il, sd) in self.ssm_dims.iter().enumerate() {
                    if let (Some(d), Some(sb), Some(cb), Some(cks), Some(ckc)) = (
                        sd,
                        gs.ssm_s[il].as_ref(),
                        gs.ssm_conv[il].as_ref(),
                        gs.ck_s[il].as_ref(),
                        gs.ck_conv[il].as_ref(),
                    ) {
                        let sbytes = d.state_floats * s_elem_bytes;
                        let cbytes = d.conv_floats() * 4;
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — buffers live in gs until wait completes
                        unsafe {
                            ce.blit_copy(cks.raw(), slot * sbytes, sb.raw(), 0, sbytes)?;
                            ce.blit_copy(ckc.raw(), slot * cbytes, cb.raw(), 0, cbytes)?;
                        }
                    }
                }
            }
            if ck_on {
                for (il, sd) in self.ssm_dims.iter().enumerate() {
                    if let (Some(d), Some(sb), Some(cb), Some(cks), Some(ckc)) = (
                        sd,
                        gs.ssm_s[il].as_ref(),
                        gs.ssm_conv[il].as_ref(),
                        gs.ck_s[il].as_ref(),
                        gs.ck_conv[il].as_ref(),
                    ) {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — buffers live in gs until wait completes
                        unsafe {
                            ce.blit_copy(sb.raw(), 0, cks.raw(), 0, d.state_floats * s_elem_bytes)?;
                            ce.blit_copy(cb.raw(), 0, ckc.raw(), 0, d.conv_floats() * 4)?;
                        }
                    }
                }
            }
            let prof_on = m == 1
                && std::env::var_os("TLLM_NEMH_PROFILE").is_some()
                && self.prof_m1.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 4;
            let mut prof = SectionProf::new(&self.queue, prof_on);
            self.encode_single_seq(&mut ce, &gs, m, start_pos, n_rows, ck_on, &mut prof)?;
            if !fold_ss && need_ss {
                ce.barrier();
                let len = n_rows * vocab;
                let prm =
                    ScaleSoftcapMslParams { len: len as u32, scale: self.logit_scale, cap: self.final_softcap, _p: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.scale_softcap),
                        &[(self.s.logits.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 1)),
                        (len.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            if greedy_gpu {
                ce.barrier();
                let n_parts = vocab.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                let prm = ArgmaxMslParams {
                    vocab: vocab as u32,
                    n_parts: n_parts as u32,
                    scale: self.logit_scale,
                    cap: self.final_softcap,
                    stride: vocab as u32,
                    _p: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.argmax_part),
                        &[(self.s.logits.raw(), 0), (self.s.argmax_part.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (n_parts, 1, 1),
                        (256, 1, 1),
                    )?;
                    ce.barrier();
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.argmax_final),
                        &[(self.s.argmax_part.raw(), 0), (self.s.argmax_out.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                }
            } else if let (true, Some(req), Some(sp), Some(so)) =
                (sample_gpu, sample_req.as_ref(), self.sample_part.as_ref(), self.sample_out.as_ref())
            {
                ce.barrier();
                let n_parts = vocab.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                let mut rows = [SampleRowMslParam::zeroed(); MAX_LOGIT_ROWS];
                rows[0] = SampleRowMslParam {
                    k: req.k.clamp(1, SAMPLE_K) as u32,
                    inv_t: req.inv_t,
                    seed_lo: req.seed as u32,
                    seed_hi: (req.seed >> 32) as u32,
                    flags: if req.sums { FLAG_SUMS } else { 0 } | if req.gumbel { FLAG_GUMBEL } else { 0 },
                    _p: 0,
                };
                let prm = SampleBatchMslParams {
                    vocab: vocab as u32,
                    stride: vocab as u32,
                    n_parts: n_parts as u32,
                    n_rows: 1,
                    scale: if fold_ss { self.logit_scale } else { 1.0 },
                    cap: if fold_ss { self.final_softcap } else { 0.0 },
                    _p0: 0,
                    _p1: 0,
                    rows,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.sample_part),
                        &[(self.s.logits.raw(), 0), (sp.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (n_parts, 1, 1),
                        (256, 1, 1),
                    )?;
                    ce.barrier();
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.sample_final),
                        &[(sp.raw(), 0), (so.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            let stats = ce.stats();
            crate::profile::note_dispatches(stats.dispatches);
            let t_rec = t_start.elapsed();
            if prof_on {
                prof.mark(&mut ce, "tail_sample")?;
                ce.end_commit_and_wait()?;
                prof.dump(&format!("m={m}"));
            } else {
                let cb = ce.end_and_commit();
                pooled(|| cb.waitUntilCompleted());
                if cb.status() == objc2_metal::MTLCommandBufferStatus::Error {
                    let detail = cb
                        .error()
                        .map(|e| e.localizedDescription().to_string())
                        .unwrap_or_else(|| "unknown Metal error".to_owned());
                    bail!("metal: concurrent command buffer failed: {detail}");
                }
                if std::env::var_os("TLLM_NEMH_TIMING").is_some() {
                    let (t0, t1): (f64, f64) =
                        unsafe { (objc2::msg_send![&*cb, GPUStartTime], objc2::msg_send![&*cb, GPUEndTime]) };
                    let gpu_ms = (t1 - t0) * 1e3;
                    eprintln!(
                        "[nemh-m] m={m} disp={} bar={} prep {:.2}ms rec {:.2}ms gpu {:.2}ms done {:.2}ms",
                        stats.dispatches,
                        stats.barriers,
                        t_prep.as_secs_f64() * 1e3,
                        t_rec.as_secs_f64() * 1e3,
                        gpu_ms,
                        t_start.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
            Ok(stats.dispatches)
        });

        let mut gs = gs;
        if let Err(e) = encode_res {
            self.seqs.insert(seq, gs);
            return Err(e);
        }
        gs.len = start_pos + m;
        if gs.hist.len() < start_pos {
            gs.hist.resize(start_pos, 0);
        }
        gs.hist.truncate(start_pos);
        gs.hist.extend_from_slice(tokens);
        gs.ck = if ck_on { Some((start_pos, m + 1)) } else { None };
        self.seqs.insert(seq, gs);

        if sample_req.is_some() {
            if greedy_gpu {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
                let words = unsafe { contents_f32(self.s.argmax_out.raw(), 2) };
                let best_val = words[0];
                let best_id = words[1].to_bits();
                self.sample_out_cand = Some(SampleCandidates {
                    vocab: vocab as u32,
                    max: best_val,
                    sum_exp_t: 0.0,
                    sum_exp_1: 0.0,
                    gumbel_token: 0,
                    gumbel_logit: 0.0,
                    ids: vec![best_id],
                    logits: vec![best_val],
                });
            } else if let (true, Some(so)) = (sample_gpu, self.sample_out.as_ref()) {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
                let fwords = unsafe { contents_f32(so.raw(), SAMPLE_STRIDE) };
                let uwords: &[u32] = bytemuck::cast_slice(fwords);
                self.sample_out_cand = Some(parse_record(uwords, vocab));
            }
            return Ok(vec![]);
        }

        if n_rows == 0 {
            return Ok(vec![]);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let raw = unsafe { contents_f32(self.s.logits.raw(), n_rows * vocab) };
        Ok(raw.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
    }

    /// Multi-user batched single-token decode: shares every dense weight (`ssm_in`, `ssm_out`,
    /// `wq/wk/wv/wo`, `router`, `shared_up/down`, `lm_head`) across up to 8 users per threadgroup
    /// AND groups all `B * top_k` MoE slots by expert (`1..=8` rows/job) while running per-user
    /// Mamba-2 conv/scan and attention concurrently inside ONE `ConcurrentEncoder`.
    pub(crate) fn forward_decode_batch(
        &mut self,
        inner: &mut CpuGgufBackend,
        items: &[(SeqId, u32, usize, Option<SampleReq>)],
    ) -> Result<Option<Vec<BatchOut>>> {
        let b_len = items.len();
        if b_len < 2 || b_len > self.dims.logit_rows || self.no_metal_batch {
            return Ok(None);
        }
        for (i, &(seq, _tok, pos, _req)) in items.iter().enumerate() {
            if pos + 1 > self.dims.max_tokens {
                return Ok(None);
            }
            let Some(gs) = self.seqs.get(&seq) else {
                return Ok(None);
            };
            if gs.kv_cap < pos + 1 || gs.len != pos || gs.reset || gs.restore.is_some() {
                return Ok(None);
            }
            if items[..i].iter().any(|&(prev, _, _, _)| prev == seq) {
                return Ok(None);
            }
        }
        self.sample_req = None;
        self.sample_out_cand = None;

        let t_start = std::time::Instant::now();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let mut tokens_arr = [0u32; MAX_LOGIT_ROWS];
        let mut pos_arr = [0usize; MAX_LOGIT_ROWS];
        for (i, &(_, tok, pos, _)) in items.iter().enumerate() {
            tokens_arr[i] = tok;
            pos_arr[i] = pos;
        }
        let tokens = &tokens_arr[..b_len];
        let positions = &pos_arr[..b_len];
        self.ensure_scratch(b_len)?;

        let need_part = positions.iter().any(|&pos| {
            let len = pos + 1;
            self.blocks.iter().any(|blk| match blk {
                NemhBlock::Attention { window, .. } => {
                    let ks = if *window > 0 { len.saturating_sub(*window) } else { 0 };
                    len - ks > SPLIT_MIN_LEN
                }
                _ => false,
            })
        });
        if need_part {
            self.ensure_attn_part(b_len)?;
        }
        self.prepare_inputs(inner, tokens, 0, Some(positions))?;

        let vocab = self.dims.vocab;
        let is_greedy = |r: &Option<SampleReq>| r.as_ref().is_some_and(|req| req.k == 1 && !req.sums && !req.gumbel);
        let is_sampled =
            |r: &Option<SampleReq>| r.as_ref().is_some_and(|req| !(req.k == 1 && !req.sums && !req.gumbel));
        let can_gpu_sample = vocab.div_ceil(SAMPLE_CHUNK) <= SAMPLE_MAX_PARTS;
        let any_sampled = can_gpu_sample && items.iter().any(|(_, _, _, r)| is_sampled(r));
        let any_greedy = items.iter().any(|(_, _, _, r)| is_greedy(r));
        let any_full = items.iter().any(|(_, _, _, r)| r.is_none() || (!can_gpu_sample && is_sampled(r)));
        if any_sampled {
            self.ensure_sample_bufs(b_len)?;
        }
        drop(book);
        let t_prep = t_start.elapsed();

        let need_ss = (self.logit_scale - 1.0).abs() > f32::EPSILON || self.final_softcap > 0.0;
        let apply_ss_buf = any_full && need_ss;
        self.logits_unscaled = !apply_ss_buf && need_ss;

        let mut batch_seqs: Vec<(SeqId, NemhSeq, usize, u32)> = Vec::with_capacity(b_len);
        for &(seq, tok, pos, _req) in items {
            let gs = self.seqs.remove(&seq).unwrap();
            batch_seqs.push((seq, gs, pos, tok));
        }

        let encode_res = pooled(|| -> Result<usize> {
            let _rec = crate::profile::scope(crate::profile::Bucket::Record);
            let mut ce = ConcurrentEncoder::begin(&self.queue, Some("nemh_decode_batch"))?;
            let prof_on = std::env::var_os("TLLM_NEMH_PROFILE").is_some()
                && ((b_len == 5 && self.prof_b5.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 4)
                    || (b_len == 32 && self.prof_b32.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 4));
            let mut prof = SectionProf::new(&self.queue, prof_on);
            self.encode_decode_batch(&mut ce, &batch_seqs, &mut prof)?;
            if apply_ss_buf {
                ce.barrier();
                let len = b_len * vocab;
                let prm =
                    ScaleSoftcapMslParams { len: len as u32, scale: self.logit_scale, cap: self.final_softcap, _p: 0 };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.scale_softcap),
                        &[(self.s.logits.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 1)),
                        (len.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            if any_sampled {
                if let (Some(sp), Some(so)) = (self.sample_part.as_ref(), self.sample_out.as_ref()) {
                    ce.barrier();
                    let n_parts = vocab.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                    let (scale, cap) = if apply_ss_buf { (1.0, 0.0) } else { (self.logit_scale, self.final_softcap) };
                    let mut rows = [SampleRowMslParam::zeroed(); MAX_LOGIT_ROWS];
                    for (b, &(_, _, _, req)) in items.iter().enumerate() {
                        if let Some(r) = req {
                            rows[b] = SampleRowMslParam {
                                k: r.k.clamp(1, SAMPLE_K) as u32,
                                inv_t: r.inv_t,
                                seed_lo: r.seed as u32,
                                seed_hi: (r.seed >> 32) as u32,
                                flags: if r.sums { FLAG_SUMS } else { 0 } | if r.gumbel { FLAG_GUMBEL } else { 0 },
                                _p: 0,
                            };
                        } else {
                            rows[b].k = 1;
                        }
                    }
                    let prm = SampleBatchMslParams {
                        vocab: vocab as u32,
                        stride: vocab as u32,
                        n_parts: n_parts as u32,
                        n_rows: b_len as u32,
                        scale,
                        cap,
                        _p0: 0,
                        _p1: 0,
                        rows,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.ops.get(self.ops.sample_part),
                            &[(self.s.logits.raw(), 0), (sp.raw(), 0)],
                            Some((bytemuck::bytes_of(&prm), 2)),
                            (n_parts, b_len, 1),
                            (256, 1, 1),
                        )?;
                        ce.barrier();
                        ce.dispatch_threadgroups(
                            self.ops.get(self.ops.sample_final),
                            &[(sp.raw(), 0), (so.raw(), 0)],
                            Some((bytemuck::bytes_of(&prm), 2)),
                            (b_len, 1, 1),
                            (256, 1, 1),
                        )?;
                    }
                }
            } else if any_greedy {
                ce.barrier();
                let n_parts = vocab.div_ceil(SAMPLE_CHUNK).clamp(1, SAMPLE_MAX_PARTS);
                let (scale, cap) = if apply_ss_buf { (1.0, 0.0) } else { (self.logit_scale, self.final_softcap) };
                let prm = ArgmaxMslParams {
                    vocab: vocab as u32,
                    n_parts: n_parts as u32,
                    scale,
                    cap,
                    stride: vocab as u32,
                    _p: 0,
                };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.argmax_part),
                        &[(self.s.logits.raw(), 0), (self.s.argmax_part.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (n_parts, b_len, 1),
                        (256, 1, 1),
                    )?;
                    ce.barrier();
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.argmax_final),
                        &[(self.s.argmax_part.raw(), 0), (self.s.argmax_out.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 2)),
                        (b_len, 1, 1),
                        (256, 1, 1),
                    )?;
                }
            }
            let stats = ce.stats();
            crate::profile::note_dispatches(stats.dispatches);
            let t_rec = t_start.elapsed();
            if prof_on {
                prof.mark(&mut ce, "tail_sample")?;
                ce.end_commit_and_wait()?;
                prof.dump(&format!("B={b_len}"));
            } else {
                let cb = ce.end_and_commit();
                pooled(|| cb.waitUntilCompleted());
                if cb.status() == objc2_metal::MTLCommandBufferStatus::Error {
                    let detail = cb
                        .error()
                        .map(|e| e.localizedDescription().to_string())
                        .unwrap_or_else(|| "unknown Metal error".to_owned());
                    bail!("metal: concurrent command buffer failed: {detail}");
                }
                if std::env::var_os("TLLM_NEMH_TIMING").is_some() {
                    let (t0, t1): (f64, f64) =
                        unsafe { (objc2::msg_send![&*cb, GPUStartTime], objc2::msg_send![&*cb, GPUEndTime]) };
                    let gpu_ms = (t1 - t0) * 1e3;
                    eprintln!(
                        "[nemh-m-batch] B={b_len} disp={} bar={} prep {:.2}ms rec {:.2}ms gpu {:.2}ms done {:.2}ms",
                        stats.dispatches,
                        stats.barriers,
                        t_prep.as_secs_f64() * 1e3,
                        t_rec.as_secs_f64() * 1e3,
                        gpu_ms,
                        t_start.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
            Ok(stats.dispatches)
        });

        let ok = encode_res.is_ok();
        for (seq, mut gs, pos, tok) in batch_seqs {
            if ok {
                gs.len = pos + 1;
                gs.hist.truncate(pos);
                gs.hist.push(tok);
                gs.ck = None;
            }
            self.seqs.insert(seq, gs);
        }
        encode_res?;

        let mut out = Vec::with_capacity(b_len);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let argmax_words =
            if !any_sampled && any_greedy { unsafe { contents_f32(self.s.argmax_out.raw(), b_len * 2) } } else { &[] };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let sample_words: &[u32] = if let (true, Some(so)) = (any_sampled, self.sample_out.as_ref()) {
            bytemuck::cast_slice(unsafe { contents_f32(so.raw(), b_len * SAMPLE_STRIDE) })
        } else {
            &[]
        };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — command buffer completed synchronously
        let logits_all = if any_full { unsafe { contents_f32(self.s.logits.raw(), b_len * vocab) } } else { &[] };
        for (b, &(_, _, _, req)) in items.iter().enumerate() {
            if any_sampled && req.is_some() {
                let rec = &sample_words[b * SAMPLE_STRIDE..(b + 1) * SAMPLE_STRIDE];
                out.push(BatchOut::Candidates(parse_record(rec, vocab)));
            } else if !any_sampled && is_greedy(&req) {
                let best_val = argmax_words[b * 2];
                let best_id = argmax_words[b * 2 + 1].to_bits();
                out.push(BatchOut::Candidates(SampleCandidates {
                    vocab: vocab as u32,
                    max: best_val,
                    sum_exp_t: 0.0,
                    sum_exp_1: 0.0,
                    gumbel_token: 0,
                    gumbel_logit: 0.0,
                    ids: vec![best_id],
                    logits: vec![best_val],
                }));
            } else {
                let row = &logits_all[b * vocab..(b + 1) * vocab];
                out.push(BatchOut::Full(row.to_vec()));
            }
        }
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_matmul_splitk(
        &self,
        ce: &mut ConcurrentEncoder,
        w_name: &str,
        x: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
        out_off: usize,
        epilogue: u32,
        use_splitk: bool,
    ) -> Result<()> {
        let mw = self.weights.get(w_name).context("nemh_metal: weight missing")?;
        if mw.chunks.len() == 1 {
            let c = &mw.chunks[0];
            let sk = if use_splitk && rows >= 2 { Some((self.s.splitk.raw(), self.s.splitk_cap)) } else { None };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal buffer lifetimes
            return unsafe {
                dispatch_matvec_batch_splitk(
                    ce,
                    &self.mv_pipes,
                    mw.ty,
                    c.buf.raw(),
                    c.bind_off,
                    c.rem_off,
                    x.raw(),
                    0,
                    out.raw(),
                    out_off,
                    mw.n_in,
                    c.rows,
                    rows,
                    epilogue,
                    sk.map(|(b, _)| b),
                    sk.map_or(0, |(_, cap)| cap),
                )
            };
        }
        let mut row_start = 0usize;
        for c in &mw.chunks {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal buffer lifetimes
            unsafe {
                dispatch_matvec_batch_epilogue(
                    ce,
                    &self.mv_pipes,
                    mw.ty,
                    c.buf.raw(),
                    c.bind_off,
                    c.rem_off,
                    x.raw(),
                    0,
                    out.raw(),
                    out_off + row_start,
                    mw.n_in,
                    c.rows,
                    rows,
                    epilogue,
                )?;
            }
            row_start += c.rows;
        }
        Ok(())
    }

    fn dispatch_matmul(
        &self,
        ce: &mut ConcurrentEncoder,
        w_name: &str,
        x: &MtlBuf,
        out: &MtlBuf,
        rows: usize,
        out_off: usize,
        epilogue: u32,
    ) -> Result<()> {
        self.dispatch_matmul_splitk(ce, w_name, x, out, rows, out_off, epilogue, false)
    }

    fn dispatch_norm_in(
        &self,
        ce: &mut ConcurrentEncoder,
        pending: &mut Option<&MtlBuf>,
        w: &MtlBuf,
        rows: usize,
    ) -> Result<()> {
        let dim = self.dims.hidden;
        let prm = RmsMslParams { n_rows: rows as u32, dim: dim as u32, eps: self.eps, _p: 0 };
        match pending.take() {
            Some(o) => {
                let pipe = if dim.is_multiple_of(4) && dim <= 8192 { self.ops.add_rms4 } else { self.ops.add_rms };
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(pipe),
                        &[(self.s.x.raw(), 0), (o.raw(), 0), (w.raw(), 0), (self.s.xn.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 4)),
                        (rows, 1, 1),
                        (256, 1, 1),
                    )
                }
            }
            None => {
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                unsafe {
                    ce.dispatch_threadgroups(
                        self.ops.get(self.ops.rms_norm),
                        &[(self.s.x.raw(), 0), (w.raw(), 0), (self.s.xn.raw(), 0)],
                        Some((bytemuck::bytes_of(&prm), 3)),
                        (rows, 1, 1),
                        (256, 1, 1),
                    )
                }
            }
        }
    }

    fn dispatch_copy(
        &self,
        ce: &mut ConcurrentEncoder,
        src: &MtlBuf,
        dst: &MtlBuf,
        len: usize,
        src_off: usize,
        dst_off: usize,
    ) -> Result<()> {
        let prm = CopyMslParams { len: len as u32, src_off: src_off as u32, dst_off: dst_off as u32, _p: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.ops.get(self.ops.copy),
                &[(src.raw(), 0), (dst.raw(), 0)],
                Some((bytemuck::bytes_of(&prm), 2)),
                (len.div_ceil(256), 1, 1),
                (256, 1, 1),
            )
        }
    }

    fn block_norm_w(&self, il: usize) -> Option<&MtlBuf> {
        self.blocks.get(il).map(|b| match b {
            NemhBlock::Mamba2 { norm_w, .. }
            | NemhBlock::Attention { norm_w, .. }
            | NemhBlock::Moe { norm_w, .. }
            | NemhBlock::DenseFfn { norm_w, .. } => norm_w,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_block(
        &self,
        ce: &mut ConcurrentEncoder,
        router: &str,
        router_bias: Option<&MtlBuf>,
        n_experts: usize,
        top_k: usize,
        up_exps: &str,
        down_exps: &str,
        shared: Option<&(String, String, usize)>,
        next_norm_w: Option<&MtlBuf>,
        m: usize,
        prof: &mut SectionProf<'_>,
    ) -> Result<bool> {
        let s = &self.s;
        let hidden = self.dims.hidden;
        let n_slots = m * top_k;
        let grouped = m > 1;

        // 1. Router + shared_up (with fused relu2!) both read `s.xn` -> CONCURRENT!
        self.dispatch_matmul(ce, router, &s.xn, &s.moe_logits, m, 0, 0)?;
        if let Some((su, _, _)) = shared {
            self.dispatch_matmul_splitk(ce, su, &s.xn, &s.sh_mid, m, 0, 1, true)?;
        }
        ce.barrier();
        prof.mark(ce, "moe_router+sh_up")?;

        // 2. Top-K routing (+ per-slot jobs for m == 1) CONCURRENT with `shared_down`!
        let r_prm = RouteJobsMslParams {
            n_tokens: m as u32,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            use_sigmoid: u32::from(self.moe_use_sigmoid),
            norm_weights: u32::from(self.moe_norm_weights),
            has_bias: u32::from(router_bias.is_some()),
            weights_scale: self.expert_weights_scale,
            write_jobs: u32::from(!grouped),
        };
        let bias_buf = router_bias.unwrap_or(&self.dummy);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.ops.get(self.ops.route_jobs),
                &[
                    (s.moe_logits.raw(), 0),
                    (bias_buf.raw(), 0),
                    (s.moe_route.raw(), 0),
                    (s.moe_jobs_up.raw(), 0),
                    (s.moe_jobs_dn.raw(), 0),
                ],
                Some((bytemuck::bytes_of(&r_prm), 5)),
                (m, 1, 1),
                (128, 1, 1),
            )?;
        }
        if let Some((_, sd, _)) = shared {
            self.dispatch_matmul_splitk(ce, sd, &s.sh_mid, &s.sh_out, m, 0, 0, true)?;
        }
        ce.barrier();
        prof.mark(ce, "moe_route+sh_dn")?;

        let ub = self.expert_banks.get(up_exps).context("nemh_metal: up_exps missing")?;
        let db = self.expert_banks.get(down_exps).context("nemh_metal: down_exps missing")?;

        if grouped {
            let gx_up = mul_mat_id_batch_gx(ub.ty, ub.n_in, ub.n_out, ub.bind_off as u64 + ub.rem_off as u64);
            let gx_dn = mul_mat_id_batch_gx(db.ty, db.n_in, db.n_out, db.bind_off as u64 + db.rem_off as u64);
            let g_prm = GroupJobsMslParams {
                n_slots: n_slots as u32,
                top_k: top_k as u32,
                n_exp: n_experts as u32,
                gx_up: gx_up as u32,
                gx_dn: gx_dn as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
            unsafe {
                ce.dispatch_threadgroups(
                    self.ops.get(self.ops.group_jobs),
                    &[
                        (s.moe_route.raw(), 0),
                        (s.moe_jobs_up.raw(), 0),
                        (s.moe_jobs_dn.raw(), 0),
                        (s.moe_args.raw(), 0),
                    ],
                    Some((bytemuck::bytes_of(&g_prm), 4)),
                    (1, 1, 1),
                    (256, 1, 1),
                )?;
            }
            ce.barrier();
            prof.mark(ce, "moe_group")?;
            // 3. Expert-grouped `up_exps` (fused relu2)!
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
            unsafe {
                dispatch_mul_mat_id_indirect(
                    ce,
                    &self.mv_pipes,
                    ub.ty,
                    ub.buf.raw(),
                    ub.bind_off,
                    ub.rem_off,
                    ub.exp_stride_bytes,
                    s.xn.raw(),
                    s.moe_jobs_up.raw(),
                    s.moe_mid.raw(),
                    s.moe_args.raw(),
                    0,
                    ub.n_in,
                    ub.n_out,
                    n_slots,
                    1,
                )?;
            }
            ce.barrier();
            prof.mark(ce, "moe_up_exps")?;
            // 4. Expert-grouped `down_exps`!
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
            unsafe {
                dispatch_mul_mat_id_indirect(
                    ce,
                    &self.mv_pipes,
                    db.ty,
                    db.buf.raw(),
                    db.bind_off,
                    db.rem_off,
                    db.exp_stride_bytes,
                    s.moe_mid.raw(),
                    s.moe_jobs_dn.raw(),
                    s.moe_fd.raw(),
                    s.moe_args.raw(),
                    16,
                    db.n_in,
                    db.n_out,
                    n_slots,
                    0,
                )?;
            }
            ce.barrier();
            prof.mark(ce, "moe_down_exps")?;
        } else {
            // 3. Direct `m == 1` R=2 `up_exps` (fused relu2)!
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
            unsafe {
                dispatch_mul_mat_id(
                    ce,
                    &self.mv_pipes,
                    ub.ty,
                    ub.buf.raw(),
                    ub.bind_off,
                    ub.rem_off,
                    ub.exp_stride_bytes,
                    s.xn.raw(),
                    s.moe_jobs_up.raw(),
                    s.moe_mid.raw(),
                    ub.n_in,
                    ub.n_out,
                    n_slots,
                    1,
                )?;
            }
            ce.barrier();
            prof.mark(ce, "moe_up_exps")?;
            // 4. Direct `m == 1` R=2 `down_exps`!
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
            unsafe {
                dispatch_mul_mat_id(
                    ce,
                    &self.mv_pipes,
                    db.ty,
                    db.buf.raw(),
                    db.bind_off,
                    db.rem_off,
                    db.exp_stride_bytes,
                    s.moe_mid.raw(),
                    s.moe_jobs_dn.raw(),
                    s.moe_fd.raw(),
                    db.n_in,
                    db.n_out,
                    n_slots,
                    0,
                )?;
            }
            ce.barrier();
            prof.mark(ce, "moe_down_exps")?;
        }

        // 5. Weighted routed combine + shared expert add, fused with residual add + NEXT RMSNorm
        //    whenever a next norm weight is provided (eliminates 23 barriers + 23 add_rms dispatches)!
        let f_prm = MoeFinishMslParams {
            n_tokens: m as u32,
            hidden: hidden as u32,
            top_k: top_k as u32,
            has_shared: u32::from(shared.is_some()),
            eps: self.eps,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let sh_buf = if shared.is_some() { &s.sh_out } else { &self.dummy };
        if let Some(nw) = next_norm_w {
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
            unsafe {
                ce.dispatch_threadgroups(
                    self.ops.get(self.ops.moe_finish_rms),
                    &[
                        (s.moe_fd.raw(), 0),
                        (s.moe_route.raw(), 0),
                        (sh_buf.raw(), 0),
                        (s.x.raw(), 0),
                        (nw.raw(), 0),
                        (s.xn.raw(), 0),
                    ],
                    Some((bytemuck::bytes_of(&f_prm), 6)),
                    (m, 1, 1),
                    (256, 1, 1),
                )?;
            }
            ce.barrier();
            prof.mark(ce, "moe_finish_rms")?;
            return Ok(true);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
        unsafe {
            ce.dispatch_threadgroups(
                self.ops.get(self.ops.moe_finish),
                &[(s.moe_fd.raw(), 0), (s.moe_route.raw(), 0), (sh_buf.raw(), 0), (s.fo.raw(), 0)],
                Some((bytemuck::bytes_of(&f_prm), 4)),
                ((m * hidden).div_ceil(256), 1, 1),
                (256, 1, 1),
            )?;
        }
        ce.barrier();
        prof.mark(ce, "moe_finish")?;
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_single_seq(
        &self,
        ce: &mut ConcurrentEncoder,
        gs: &NemhSeq,
        m: usize,
        pos0: usize,
        n_rows: usize,
        ck_on: bool,
        prof: &mut SectionProf<'_>,
    ) -> Result<()> {
        let s = &self.s;
        let dm = &self.dims;
        let mut pending: Option<&MtlBuf> = None;
        let mut xn_ready = false;

        for (il, blk) in self.blocks.iter().enumerate() {
            match blk {
                NemhBlock::Mamba2 {
                    norm_w,
                    in_proj,
                    out_proj,
                    conv_w,
                    conv_b,
                    adt,
                    ssm_norm_w,
                    d_conv,
                    d_inner,
                    d_state,
                    n_group,
                    n_head,
                } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, m)?;
                        ce.barrier();
                        prof.mark(ce, "norm_in")?;
                    }
                    xn_ready = false;
                    self.dispatch_matmul(ce, in_proj, &s.xn, &s.zx, m, 0, 0)?;
                    ce.barrier();
                    prof.mark(ce, "mamba_in_proj")?;

                    let conv_dim = *d_inner + 2 * *n_group * *d_state;
                    let d_in_proj = 2 * *d_inner + 2 * *n_group * *d_state + *n_head;
                    let hd = *d_inner / *n_head;
                    let st_conv = gs.ssm_conv[il].as_ref().context("nemh_metal: missing conv state")?;
                    let st_ssm = gs.ssm_s[il].as_ref().context("nemh_metal: missing ssm state")?;
                    let ck_conv = if ck_on { gs.ck_conv[il].as_ref() } else { None };
                    let ck_ssm = if ck_on { gs.ck_s[il].as_ref() } else { None };

                    let cprm = ConvMslParams {
                        ch: conv_dim as u32,
                        k: *d_conv as u32,
                        n_tok: m as u32,
                        has_bias: u32::from(conv_b.is_some()),
                        ck_on: u32::from(ck_conv.is_some()),
                        in_stride: d_in_proj as u32,
                        in_off: *d_inner as u32,
                        row_off: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.ops.get(self.ops.mamba_conv),
                            &[
                                (s.zx.raw(), 0),
                                (conv_w.raw(), 0),
                                (conv_b.as_ref().unwrap_or(&self.dummy).raw(), 0),
                                (st_conv.raw(), 0),
                                (s.cv.raw(), 0),
                                (ck_conv.unwrap_or(&self.dummy_rw).raw(), 0),
                            ],
                            Some((bytemuck::bytes_of(&cprm), 6)),
                            (conv_dim.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        )?;
                    }
                    ce.barrier();
                    prof.mark(ce, "mamba_conv")?;

                    let sprm = ScanMslParams {
                        n_head: *n_head as u32,
                        head_dim: hd as u32,
                        d_state: *d_state as u32,
                        n_group: *n_group as u32,
                        n_tok: m as u32,
                        d_inner: *d_inner as u32,
                        conv_dim: conv_dim as u32,
                        zx_stride: d_in_proj as u32,
                        dt_off: (2 * *d_inner + 2 * *n_group * *d_state) as u32,
                        ck_on: u32::from(ck_ssm.is_some()),
                        row_off: 0,
                        _p: u32::from(self.f16_state),
                    };
                    let use_ssd =
                        !self.no_ssd && !ck_on && m >= SSD_MIN_TOKENS && *d_state % 32 == 0 && *d_state <= 256;
                    if use_ssd {
                        let nchunk = m.div_ceil(SSD_CHUNK_L);
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.ssd_prep),
                                &[(s.zx.raw(), 0), (adt.raw(), 0), (s.ssd_dt.raw(), 0), (s.ssd_cum.raw(), 0)],
                                Some((bytemuck::bytes_of(&sprm), 4)),
                                ((nchunk * *n_head).div_ceil(64), 1, 1),
                                (64, 1, 1),
                            )?;
                            ce.barrier();
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.ssd_intra),
                                &[
                                    (s.cv.raw(), 0),
                                    (s.ssd_dt.raw(), 0),
                                    (s.ssd_cum.raw(), 0),
                                    (adt.raw(), 0),
                                    (s.ssm_y.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&sprm), 5)),
                                (SSD_CHUNK_L / 16, *n_group, nchunk),
                                (128, 1, 1),
                            )?;
                            ce.barrier();
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.ssd_state),
                                &[
                                    (s.cv.raw(), 0),
                                    (s.ssd_dt.raw(), 0),
                                    (s.ssd_cum.raw(), 0),
                                    (st_ssm.raw(), 0),
                                    (s.ssm_y.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&sprm), 5)),
                                (hd.div_ceil(8), *n_head, 1),
                                (128, 1, 1),
                            )?;
                        }
                    } else {
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.mamba_scan),
                                &[
                                    (s.zx.raw(), 0),
                                    (s.cv.raw(), 0),
                                    (adt.raw(), 0),
                                    (st_ssm.raw(), 0),
                                    (s.ssm_y.raw(), 0),
                                    (ck_ssm.unwrap_or(&self.dummy_rw).raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&sprm), 6)),
                                ((*n_head * hd) / 4, 1, 1),
                                (128, 1, 1),
                            )?;
                        }
                    }
                    ce.barrier();
                    prof.mark(ce, "mamba_scan")?;

                    let gprm = GnormMslParams {
                        gsz: (*d_inner / *n_group) as u32,
                        ng: *n_group as u32,
                        d_inner: *d_inner as u32,
                        zx_stride: d_in_proj as u32,
                        eps: self.eps,
                        _p0: u32::from(!use_ssd),
                        _p1: 0,
                        _p2: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.ops.get(self.ops.mamba_gnorm),
                            &[(s.ssm_y.raw(), 0), (s.zx.raw(), 0), (ssm_norm_w.raw(), 0), (s.ssm_yn.raw(), 0)],
                            Some((bytemuck::bytes_of(&gprm), 4)),
                            (m * *n_group, 1, 1),
                            (128, 1, 1),
                        )?;
                    }
                    ce.barrier();
                    prof.mark(ce, "mamba_gnorm")?;

                    self.dispatch_matmul_splitk(ce, out_proj, &s.ssm_yn, &s.o, m, 0, 0, true)?;
                    ce.barrier();
                    prof.mark(ce, "mamba_out_proj")?;
                    pending = Some(&s.o);
                }
                NemhBlock::Attention { norm_w, wq, wk, wv, wo, n_kv_heads, use_rope, swa, window } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, m)?;
                        ce.barrier();
                        prof.mark(ce, "norm_in")?;
                    }
                    xn_ready = false;
                    // Q, K, V projections are independent -> CONCURRENT!
                    self.dispatch_matmul(ce, wq, &s.xn, &s.q, m, 0, 0)?;
                    self.dispatch_matmul(ce, wk, &s.xn, &s.k, m, 0, 0)?;
                    self.dispatch_matmul(ce, wv, &s.xn, &s.v, m, 0, 0)?;
                    ce.barrier();
                    prof.mark(ce, "attn_qkv")?;

                    let kc = gs.k[il].as_ref().context("nemh_metal: missing K cache")?;
                    let vc = gs.v[il].as_ref().context("nemh_metal: missing V cache")?;
                    let (cos, sin) = if *swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
                    let q_slots = if *use_rope { dm.n_q_heads } else { 0 };
                    let kv_prm = KvWriteMslParams {
                        n_qh: q_slots as u32,
                        n_kvh: *n_kv_heads as u32,
                        hd: dm.head_dim as u32,
                        n_rot: dm.rope_dim as u32,
                        neox: u32::from(dm.rope_neox),
                        use_rope: u32::from(*use_rope),
                        pos: pos0 as u32,
                        row_off: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.ops.get(self.ops.kv_write),
                            &[
                                (s.q.raw(), 0),
                                (s.k.raw(), 0),
                                (s.v.raw(), 0),
                                (cos.raw(), 0),
                                (sin.raw(), 0),
                                (kc.raw(), 0),
                                (vc.raw(), 0),
                            ],
                            Some((bytemuck::bytes_of(&kv_prm), 7)),
                            (q_slots + 2 * *n_kv_heads, m, 1),
                            (128, 1, 1),
                        )?;
                    }
                    ce.barrier();
                    prof.mark(ce, "attn_kv_write")?;

                    if m == 1 {
                        let len = pos0 + 1;
                        let k_start = if *window > 0 { len.saturating_sub(*window) } else { 0 };
                        let span = len - k_start;
                        let (n_splits, chunk) = if span <= SPLIT_MIN_LEN {
                            (1, span.max(1))
                        } else {
                            let c = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
                            (span.div_ceil(c), c)
                        };
                        let ap = AttnSplitMslParams {
                            n_qh: dm.n_q_heads as u32,
                            n_kvh: *n_kv_heads as u32,
                            hd: dm.head_dim as u32,
                            len: len as u32,
                            k_start: k_start as u32,
                            scale: self.attn_scale,
                            softcap: self.attn_softcap,
                            n_splits: n_splits as u32,
                            chunk: chunk as u32,
                            direct: u32::from(n_splits == 1),
                            row_off: 0,
                            part_off: 0,
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.attn_split),
                                &[
                                    (s.q.raw(), 0),
                                    (kc.raw(), 0),
                                    (vc.raw(), 0),
                                    (s.attn.raw(), 0),
                                    (self.attn_part.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&ap), 5)),
                                (dm.n_q_heads, n_splits, 1),
                                (128, 1, 1),
                            )?;
                        }
                        if n_splits > 1 {
                            ce.barrier();
                            let cp = AttnCombineMslParams {
                                n_qh: dm.n_q_heads as u32,
                                hd: dm.head_dim as u32,
                                n_splits: n_splits as u32,
                                row_off: 0,
                                part_off: 0,
                                _p: 0,
                            };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                            unsafe {
                                ce.dispatch_threadgroups(
                                    self.ops.get(self.ops.attn_combine),
                                    &[(self.attn_part.raw(), 0), (s.attn.raw(), 0)],
                                    Some((bytemuck::bytes_of(&cp), 2)),
                                    (dm.n_q_heads, 1, 1),
                                    (128, 1, 1),
                                )?;
                            }
                        }
                    } else {
                        let ap = AttnPrefillMslParams {
                            n_qh: dm.n_q_heads as u32,
                            n_kvh: *n_kv_heads as u32,
                            hd: dm.head_dim as u32,
                            n_tokens: m as u32,
                            start_pos: pos0 as u32,
                            window: *window as u32,
                            scale: self.attn_scale,
                            softcap: self.attn_softcap,
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.attn_prefill),
                                &[(s.q.raw(), 0), (kc.raw(), 0), (vc.raw(), 0), (s.attn.raw(), 0)],
                                Some((bytemuck::bytes_of(&ap), 4)),
                                (dm.n_q_heads, m, 1),
                                (128, 1, 1),
                            )?;
                        }
                    }
                    ce.barrier();
                    prof.mark(ce, "attn_score")?;
                    self.dispatch_matmul_splitk(ce, wo, &s.attn, &s.o, m, 0, 0, true)?;
                    ce.barrier();
                    prof.mark(ce, "attn_wo")?;
                    pending = Some(&s.o);
                }
                NemhBlock::Moe {
                    norm_w, router, router_bias, n_experts, top_k, up_exps, down_exps, shared, ..
                } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, m)?;
                        ce.barrier();
                        prof.mark(ce, "norm_in")?;
                    }
                    xn_ready = false;
                    let next_nw = self.block_norm_w(il + 1).or_else(|| (n_rows > 0).then_some(&self.out_norm));
                    if self.encode_moe_block(
                        ce,
                        router,
                        router_bias.as_ref(),
                        *n_experts,
                        *top_k,
                        up_exps,
                        down_exps,
                        shared.as_ref(),
                        next_nw,
                        m,
                        prof,
                    )? {
                        pending = None;
                        xn_ready = true;
                    } else {
                        pending = Some(&s.fo);
                    }
                }
                NemhBlock::DenseFfn { norm_w, up, down, .. } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, m)?;
                        ce.barrier();
                    }
                    xn_ready = false;
                    self.dispatch_matmul(ce, up, &s.xn, &s.sh_mid, m, 0, 1)?;
                    ce.barrier();
                    self.dispatch_matmul(ce, down, &s.sh_mid, &s.fo, m, 0, 0)?;
                    ce.barrier();
                    pending = Some(&s.fo);
                }
            }
        }

        if n_rows > 0 {
            if !xn_ready {
                self.dispatch_norm_in(ce, &mut pending, &self.out_norm, m)?;
                ce.barrier();
            }
            if n_rows == 1 {
                if m == 1 {
                    self.dispatch_matmul(ce, &self.lm_head_name, &s.xn, &s.logits, 1, 0, 0)?;
                } else {
                    self.dispatch_copy(ce, &s.xn, &s.xf, dm.hidden, (m - 1) * dm.hidden, 0)?;
                    ce.barrier();
                    self.dispatch_matmul(ce, &self.lm_head_name, &s.xf, &s.logits, 1, 0, 0)?;
                }
                prof.mark(ce, "lm_head")?;
            } else {
                let lm = self.weights.get(&self.lm_head_name).context("nemh_metal: lm_head missing")?;
                if lm.chunks.len() == 1 {
                    self.dispatch_matmul(ce, &self.lm_head_name, &s.xn, &s.logits, n_rows, 0, 0)?;
                } else {
                    for ri in 0..n_rows {
                        self.dispatch_copy(ce, &s.xn, &s.xf, dm.hidden, ri * dm.hidden, 0)?;
                        ce.barrier();
                        self.dispatch_matmul(ce, &self.lm_head_name, &s.xf, &s.logits, 1, ri * dm.vocab, 0)?;
                        ce.barrier();
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_decode_batch(
        &self,
        ce: &mut ConcurrentEncoder,
        batch_seqs: &[(SeqId, NemhSeq, usize, u32)],
        prof: &mut SectionProf<'_>,
    ) -> Result<()> {
        let b_len = batch_seqs.len();
        let s = &self.s;
        let dm = &self.dims;
        let mut pending: Option<&MtlBuf> = None;
        let mut xn_ready = false;
        let mut split_info: Vec<usize> = Vec::with_capacity(b_len);

        for (il, blk) in self.blocks.iter().enumerate() {
            match blk {
                NemhBlock::Mamba2 {
                    norm_w,
                    in_proj,
                    out_proj,
                    conv_w,
                    conv_b,
                    adt,
                    ssm_norm_w,
                    d_conv,
                    d_inner,
                    d_state,
                    n_group,
                    n_head,
                } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, b_len)?;
                        ce.barrier();
                        prof.mark(ce, "norm_in")?;
                    }
                    xn_ready = false;
                    // Shared `in_proj` across all B users!
                    self.dispatch_matmul(ce, in_proj, &s.xn, &s.zx, b_len, 0, 0)?;
                    ce.barrier();
                    prof.mark(ce, "mamba_in_proj")?;

                    let conv_dim = *d_inner + 2 * *n_group * *d_state;
                    let d_in_proj = 2 * *d_inner + 2 * *n_group * *d_state + *n_head;
                    let hd = *d_inner / *n_head;
                    // Per-user conv1d dispatches run CONCURRENTLY with zero barriers between users!
                    for (b, (_, gs, _, _)) in batch_seqs.iter().enumerate() {
                        let st_conv = gs.ssm_conv[il].as_ref().context("nemh_metal: missing conv state")?;
                        let cprm = ConvMslParams {
                            ch: conv_dim as u32,
                            k: *d_conv as u32,
                            n_tok: 1,
                            has_bias: u32::from(conv_b.is_some()),
                            ck_on: 0,
                            in_stride: d_in_proj as u32,
                            in_off: *d_inner as u32,
                            row_off: b as u32,
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.mamba_conv),
                                &[
                                    (s.zx.raw(), 0),
                                    (conv_w.raw(), 0),
                                    (conv_b.as_ref().unwrap_or(&self.dummy).raw(), 0),
                                    (st_conv.raw(), 0),
                                    (s.cv.raw(), 0),
                                    (self.dummy_rw.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&cprm), 6)),
                                (conv_dim.div_ceil(256), 1, 1),
                                (256, 1, 1),
                            )?;
                        }
                    }
                    ce.barrier();
                    prof.mark(ce, "mamba_conv")?;

                    // Per-user zero-barrier `simd_sum` scans run CONCURRENTLY across all B users!
                    for (b, (_, gs, _, _)) in batch_seqs.iter().enumerate() {
                        let st_ssm = gs.ssm_s[il].as_ref().context("nemh_metal: missing ssm state")?;
                        let sprm = ScanMslParams {
                            n_head: *n_head as u32,
                            head_dim: hd as u32,
                            d_state: *d_state as u32,
                            n_group: *n_group as u32,
                            n_tok: 1,
                            d_inner: *d_inner as u32,
                            conv_dim: conv_dim as u32,
                            zx_stride: d_in_proj as u32,
                            dt_off: (2 * *d_inner + 2 * *n_group * *d_state) as u32,
                            ck_on: 0,
                            row_off: b as u32,
                            _p: u32::from(self.f16_state),
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.mamba_scan),
                                &[
                                    (s.zx.raw(), 0),
                                    (s.cv.raw(), 0),
                                    (adt.raw(), 0),
                                    (st_ssm.raw(), 0),
                                    (s.ssm_y.raw(), 0),
                                    (self.dummy_rw.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&sprm), 6)),
                                ((*n_head * hd) / 4, 1, 1),
                                (128, 1, 1),
                            )?;
                        }
                    }
                    ce.barrier();
                    prof.mark(ce, "mamba_scan")?;

                    let gprm = GnormMslParams {
                        gsz: (*d_inner / *n_group) as u32,
                        ng: *n_group as u32,
                        d_inner: *d_inner as u32,
                        zx_stride: d_in_proj as u32,
                        eps: self.eps,
                        _p0: 1,
                        _p1: 0,
                        _p2: 0,
                    };
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                    unsafe {
                        ce.dispatch_threadgroups(
                            self.ops.get(self.ops.mamba_gnorm),
                            &[(s.ssm_y.raw(), 0), (s.zx.raw(), 0), (ssm_norm_w.raw(), 0), (s.ssm_yn.raw(), 0)],
                            Some((bytemuck::bytes_of(&gprm), 4)),
                            (b_len * *n_group, 1, 1),
                            (128, 1, 1),
                        )?;
                    }
                    ce.barrier();
                    prof.mark(ce, "mamba_gnorm")?;

                    // Shared `out_proj` across all B users!
                    self.dispatch_matmul_splitk(ce, out_proj, &s.ssm_yn, &s.o, b_len, 0, 0, true)?;
                    ce.barrier();
                    prof.mark(ce, "mamba_out_proj")?;
                    pending = Some(&s.o);
                }
                NemhBlock::Attention { norm_w, wq, wk, wv, wo, n_kv_heads, use_rope, swa, window } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, b_len)?;
                        ce.barrier();
                        prof.mark(ce, "norm_in")?;
                    }
                    xn_ready = false;
                    self.dispatch_matmul(ce, wq, &s.xn, &s.q, b_len, 0, 0)?;
                    self.dispatch_matmul(ce, wk, &s.xn, &s.k, b_len, 0, 0)?;
                    self.dispatch_matmul(ce, wv, &s.xn, &s.v, b_len, 0, 0)?;
                    ce.barrier();
                    prof.mark(ce, "attn_qkv")?;

                    let (cos, sin) = if *swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
                    let q_slots = if *use_rope { dm.n_q_heads } else { 0 };
                    for (b, (_, gs, pos, _)) in batch_seqs.iter().enumerate() {
                        let kc = gs.k[il].as_ref().context("nemh_metal: missing K cache")?;
                        let vc = gs.v[il].as_ref().context("nemh_metal: missing V cache")?;
                        let kv_prm = KvWriteMslParams {
                            n_qh: q_slots as u32,
                            n_kvh: *n_kv_heads as u32,
                            hd: dm.head_dim as u32,
                            n_rot: dm.rope_dim as u32,
                            neox: u32::from(dm.rope_neox),
                            use_rope: u32::from(*use_rope),
                            pos: *pos as u32,
                            row_off: b as u32,
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.kv_write),
                                &[
                                    (s.q.raw(), 0),
                                    (s.k.raw(), 0),
                                    (s.v.raw(), 0),
                                    (cos.raw(), 0),
                                    (sin.raw(), 0),
                                    (kc.raw(), 0),
                                    (vc.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&kv_prm), 7)),
                                (q_slots + 2 * *n_kv_heads, 1, 1),
                                (128, 1, 1),
                            )?;
                        }
                    }
                    ce.barrier();

                    split_info.clear();
                    let mut any_split = false;
                    for (b, (_, gs, pos, _)) in batch_seqs.iter().enumerate() {
                        let kc = gs.k[il].as_ref().context("nemh_metal: missing K cache")?;
                        let vc = gs.v[il].as_ref().context("nemh_metal: missing V cache")?;
                        let len = *pos + 1;
                        let k_start = if *window > 0 { len.saturating_sub(*window) } else { 0 };
                        let span = len - k_start;
                        let (n_splits, chunk) = if span <= SPLIT_MIN_LEN {
                            (1, span.max(1))
                        } else {
                            let c = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
                            (span.div_ceil(c), c)
                        };
                        if n_splits > 1 {
                            any_split = true;
                        }
                        split_info.push(n_splits);
                        let ap = AttnSplitMslParams {
                            n_qh: dm.n_q_heads as u32,
                            n_kvh: *n_kv_heads as u32,
                            hd: dm.head_dim as u32,
                            len: len as u32,
                            k_start: k_start as u32,
                            scale: self.attn_scale,
                            softcap: self.attn_softcap,
                            n_splits: n_splits as u32,
                            chunk: chunk as u32,
                            direct: u32::from(n_splits == 1),
                            row_off: b as u32,
                            part_off: (b * dm.attn_part_stride) as u32,
                        };
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                        unsafe {
                            ce.dispatch_threadgroups(
                                self.ops.get(self.ops.attn_split),
                                &[
                                    (s.q.raw(), 0),
                                    (kc.raw(), 0),
                                    (vc.raw(), 0),
                                    (s.attn.raw(), 0),
                                    (self.attn_part.raw(), 0),
                                ],
                                Some((bytemuck::bytes_of(&ap), 5)),
                                (dm.n_q_heads, n_splits, 1),
                                (128, 1, 1),
                            )?;
                        }
                    }
                    if any_split {
                        ce.barrier();
                        for (b, &n_splits) in split_info.iter().enumerate() {
                            if n_splits <= 1 {
                                continue;
                            }
                            let cp = AttnCombineMslParams {
                                n_qh: dm.n_q_heads as u32,
                                hd: dm.head_dim as u32,
                                n_splits: n_splits as u32,
                                row_off: b as u32,
                                part_off: (b * dm.attn_part_stride) as u32,
                                _p: 0,
                            };
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — validated Metal slot bindings
                            unsafe {
                                ce.dispatch_threadgroups(
                                    self.ops.get(self.ops.attn_combine),
                                    &[(self.attn_part.raw(), 0), (s.attn.raw(), 0)],
                                    Some((bytemuck::bytes_of(&cp), 2)),
                                    (dm.n_q_heads, 1, 1),
                                    (128, 1, 1),
                                )?;
                            }
                        }
                    }
                    ce.barrier();
                    prof.mark(ce, "attn_score")?;
                    self.dispatch_matmul_splitk(ce, wo, &s.attn, &s.o, b_len, 0, 0, true)?;
                    ce.barrier();
                    prof.mark(ce, "attn_wo")?;
                    pending = Some(&s.o);
                }
                NemhBlock::Moe {
                    norm_w, router, router_bias, n_experts, top_k, up_exps, down_exps, shared, ..
                } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, b_len)?;
                        ce.barrier();
                        prof.mark(ce, "norm_in")?;
                    }
                    xn_ready = false;
                    let next_nw = self.block_norm_w(il + 1).or(Some(&self.out_norm));
                    if self.encode_moe_block(
                        ce,
                        router,
                        router_bias.as_ref(),
                        *n_experts,
                        *top_k,
                        up_exps,
                        down_exps,
                        shared.as_ref(),
                        next_nw,
                        b_len,
                        prof,
                    )? {
                        pending = None;
                        xn_ready = true;
                    } else {
                        pending = Some(&s.fo);
                    }
                }
                NemhBlock::DenseFfn { norm_w, up, down, .. } => {
                    if !xn_ready {
                        self.dispatch_norm_in(ce, &mut pending, norm_w, b_len)?;
                        ce.barrier();
                    }
                    xn_ready = false;
                    self.dispatch_matmul(ce, up, &s.xn, &s.sh_mid, b_len, 0, 1)?;
                    ce.barrier();
                    self.dispatch_matmul(ce, down, &s.sh_mid, &s.fo, b_len, 0, 0)?;
                    ce.barrier();
                    pending = Some(&s.fo);
                }
            }
        }

        if !xn_ready {
            self.dispatch_norm_in(ce, &mut pending, &self.out_norm, b_len)?;
            ce.barrier();
        }
        let lm = self.weights.get(&self.lm_head_name).context("nemh_metal: lm_head missing")?;
        if lm.chunks.len() == 1 {
            self.dispatch_matmul(ce, &self.lm_head_name, &s.xn, &s.logits, b_len, 0, 0)?;
        } else {
            for ri in 0..b_len {
                self.dispatch_copy(ce, &s.xn, &s.xf, dm.hidden, ri * dm.hidden, 0)?;
                ce.barrier();
                self.dispatch_matmul(ce, &self.lm_head_name, &s.xf, &s.logits, 1, ri * dm.vocab, 0)?;
                ce.barrier();
            }
        }
        prof.mark(ce, "lm_head")?;
        Ok(())
    }
}

fn build_nemh_ops_msl() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    s.push_str(NEMH_OPS_MSL);
    s
}

const NEMH_OPS_MSL: &str = r#"
struct RmsParams {
    uint n_rows;
    uint dim;
    float eps;
    uint _p;
};

struct CopyParams {
    uint len;
    uint src_off;
    uint dst_off;
    uint _p;
};

struct ConvParams {
    uint ch;
    uint k;
    uint n_tok;
    uint has_bias;
    uint ck_on;
    uint in_stride;
    uint in_off;
    uint row_off;
};

struct ScanParams {
    uint n_head;
    uint head_dim;
    uint d_state;
    uint n_group;
    uint n_tok;
    uint d_inner;
    uint conv_dim;
    uint zx_stride;
    uint dt_off;
    uint ck_on;
    uint row_off;
    uint _p;
};

struct GnormParams {
    uint gsz;
    uint ng;
    uint d_inner;
    uint zx_stride;
    float eps;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct KvWriteParams {
    uint n_qh;
    uint n_kvh;
    uint hd;
    uint n_rot;
    uint neox;
    uint use_rope;
    uint pos;
    uint row_off;
};

struct AttnSplitParams {
    uint n_qh;
    uint n_kvh;
    uint hd;
    uint len;
    uint k_start;
    float scale;
    float softcap;
    uint n_splits;
    uint chunk;
    uint direct;
    uint row_off;
    uint part_off;
};

struct AttnPrefillParams {
    uint n_qh;
    uint n_kvh;
    uint hd;
    uint n_tokens;
    uint start_pos;
    uint window;
    float scale;
    float softcap;
};

struct AttnCombineParams {
    uint n_qh;
    uint hd;
    uint n_splits;
    uint row_off;
    uint part_off;
    uint _p;
};

struct RouteJobsParams {
    uint n_tokens;
    uint n_experts;
    uint top_k;
    uint use_sigmoid;
    uint norm_weights;
    uint has_bias;
    float weights_scale;
    uint write_jobs;
};

struct GroupJobsParams {
    uint n_slots;
    uint top_k;
    uint n_exp;
    uint gx_up;
    uint gx_dn;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct MoeFinishParams {
    uint n_tokens;
    uint hidden;
    uint top_k;
    uint has_shared;
    float eps;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct ScaleSoftcapParams {
    uint len;
    float scale;
    float cap;
    uint _p;
};

struct ArgmaxParams {
    uint vocab;
    uint n_parts;
    float scale;
    float cap;
    uint stride;
    uint _p;
};

struct SampleRowParam {
    uint k;
    float inv_t;
    uint seed_lo;
    uint seed_hi;
    uint flags;
    uint _p;
};

struct SampleBatchParams {
    uint vocab;
    uint stride;
    uint n_parts;
    uint n_rows;
    float scale;
    float cap;
    uint _p0;
    uint _p1;
    SampleRowParam rows[32];
};

inline float tg_sum_256(float v, uint lane, uint sg, threadgroup float* smem) {
    float s = simd_sum(v);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float tg_sum_128(float v, uint lane, uint sg, threadgroup float* smem) {
    float s = simd_sum(v);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_sum((lane < 4u) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float tg_max_128(float v, uint lane, uint sg, threadgroup float* smem) {
    float m = simd_max(v);
    if (lane == 0u) smem[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = simd_max((lane < 4u) ? smem[lane] : -3.0e38f);
        if (lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

kernel void nemh_copy(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.len) return;
    dst[p.dst_off + gid] = src[p.src_off + gid];
}

kernel void nemh_rms_norm(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i];
        ss += v * v;
    }
    float inv = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) {
        out[base + i] = x[base + i] * inv * w[i];
    }
}

kernel void nemh_add_rms(
    device float* x [[buffer(0)]],
    const device float* o [[buffer(1)]],
    const device float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i] + o[base + i];
        x[base + i] = v;
        ss += v * v;
    }
    float inv = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) {
        out[base + i] = x[base + i] * inv * w[i];
    }
}

kernel void nemh_add_rms4(
    device float4* x [[buffer(0)]],
    const device float4* o [[buffer(1)]],
    const device float4* w [[buffer(2)]],
    device float4* out [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x;
    if (row >= p.n_rows) return;
    threadgroup float smem[8];
    uint d4 = p.dim >> 2u;
    uint b4 = row * d4;
    float4 xv[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = tid + k * 256u;
        if (idx < d4) {
            float4 v = x[b4 + idx] + o[b4 + idx];
            xv[k] = v;
            x[b4 + idx] = v;
            ss += dot(v, v);
        }
    }
    float inv = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(p.dim) + p.eps);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = tid + k * 256u;
        if (idx < d4) {
            out[b4 + idx] = xv[k] * inv * w[idx];
        }
    }
}

kernel void nemh_mamba_conv(
    const device float* inp [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* b [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* y [[buffer(4)]],
    device float* ck [[buffer(5)]],
    constant ConvParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint c = wg.x * 256u + tid;
    if (c >= p.ch) return;
    uint hist = p.k - 1u;
    uint st_sz = hist * p.ch;
    float bias = (p.has_bias != 0u) ? b[c] : 0.0f;
    for (uint t = 0u; t < p.n_tok; ++t) {
        uint rt = p.row_off + t;
        float cur = inp[rt * p.in_stride + p.in_off + c];
        float acc = bias;
        for (uint j = 0u; j < hist; ++j) {
            acc += w[c * p.k + j] * state[j * p.ch + c];
        }
        acc += w[c * p.k + hist] * cur;
        for (uint j = 0u; j + 1u < hist; ++j) {
            state[j * p.ch + c] = state[(j + 1u) * p.ch + c];
        }
        state[(hist - 1u) * p.ch + c] = cur;
        y[rt * p.ch + c] = acc / (1.0f + exp(-acc));
        if (p.ck_on != 0u) {
            for (uint j = 0u; j < hist; ++j) {
                ck[(t + 1u) * st_sz + j * p.ch + c] = state[j * p.ch + c];
            }
        }
    }
}

// Zero-barrier simd_sum Mamba-2 selective scan with coalesced float4/half4 state + fused silu(z).
// p._p != 0 selects half (f16) state storage (half bandwidth).
kernel void nemh_mamba_scan(
    const device float* zx [[buffer(0)]],
    const device float* cv [[buffer(1)]],
    const device float* adt [[buffer(2)]],
    device uchar* state_raw [[buffer(3)]],
    device float* y [[buffer(4)]],
    device uchar* ck_raw [[buffer(5)]],
    constant ScanParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = wg.x * 4u + sg;
    uint h = row / p.head_dim;
    uint g = h / max(p.n_head / p.n_group, 1u);
    uint ds = p.d_state;
    uint total4 = (p.n_head * p.head_dim * ds) >> 2u;
    float a_h = adt[h];
    float dtb = adt[p.n_head + h];
    float d_h = adt[2u * p.n_head + h];
    const device float4* cv4 = reinterpret_cast<const device float4*>(cv);

    if (ds == 128u) {
        device half4* st_h4 = reinterpret_cast<device half4*>(state_raw);
        device float4* st_f4 = reinterpret_cast<device float4*>(state_raw);
        device half4* ck_h4 = reinterpret_cast<device half4*>(ck_raw);
        device float4* ck_f4 = reinterpret_cast<device float4*>(ck_raw);
        uint s_idx = row * 32u + lane;
        float4 sv = (p._p != 0u) ? float4(st_h4[s_idx]) : st_f4[s_idx];
        for (uint t = 0u; t < p.n_tok; ++t) {
            uint rt = p.row_off + t;
            float dt_raw = zx[rt * p.zx_stride + p.dt_off + h] + dtb;
            float dt = (dt_raw > 20.0f) ? dt_raw : log(1.0f + exp(dt_raw));
            float da = exp(dt * a_h);
            uint cb = rt * p.conv_dim;
            float xv = cv[cb + row];
            float xdt = xv * dt;
            uint bb4 = (cb + p.d_inner + g * 128u) >> 2u;
            uint cc4 = (cb + p.d_inner + p.n_group * 128u + g * 128u) >> 2u;
            sv = sv * da + cv4[bb4 + lane] * xdt;
            float tot = simd_sum(dot(sv, cv4[cc4 + lane]));
            if (lane == 0u) {
                float zv = zx[rt * p.zx_stride + row];
                y[rt * p.d_inner + row] = (tot + d_h * xv) * (zv / (1.0f + exp(-zv)));
            }
            if (p.ck_on != 0u) {
                if (p._p != 0u) ck_h4[(t + 1u) * total4 + s_idx] = half4(clamp(sv, -65504.0f, 65504.0f));
                else ck_f4[(t + 1u) * total4 + s_idx] = sv;
            }
        }
        if (p._p != 0u) st_h4[s_idx] = half4(clamp(sv, -65504.0f, 65504.0f));
        else st_f4[s_idx] = sv;
        return;
    }

    device half* st_h = reinterpret_cast<device half*>(state_raw);
    device float* st_f = reinterpret_cast<device float*>(state_raw);
    device half* ck_h = reinterpret_cast<device half*>(ck_raw);
    device float* ck_f = reinterpret_cast<device float*>(ck_raw);
    uint npt = ds >> 5u;
    uint total = p.n_head * p.head_dim * ds;
    float st[8];
    for (uint q = 0u; q < npt; ++q) {
        uint idx = row * ds + lane + 32u * q;
        st[q] = (p._p != 0u) ? float(st_h[idx]) : st_f[idx];
    }
    for (uint t = 0u; t < p.n_tok; ++t) {
        uint rt = p.row_off + t;
        float dt_raw = zx[rt * p.zx_stride + p.dt_off + h] + dtb;
        float dt = (dt_raw > 20.0f) ? dt_raw : log(1.0f + exp(dt_raw));
        float da = exp(dt * a_h);
        uint cb = rt * p.conv_dim;
        float xv = cv[cb + row];
        float xdt = xv * dt;
        uint bb = cb + p.d_inner + g * ds;
        uint cc = cb + p.d_inner + p.n_group * ds + g * ds;
        float sum = 0.0f;
        for (uint q = 0u; q < npt; ++q) {
            uint n = lane + 32u * q;
            float s = st[q] * da + cv[bb + n] * xdt;
            st[q] = s;
            sum += s * cv[cc + n];
        }
        float tot = simd_sum(sum);
        if (lane == 0u) {
            float zv = zx[rt * p.zx_stride + row];
            y[rt * p.d_inner + row] = (tot + d_h * xv) * (zv / (1.0f + exp(-zv)));
        }
        if (p.ck_on != 0u) {
            for (uint q = 0u; q < npt; ++q) {
                uint idx = (t + 1u) * total + row * ds + lane + 32u * q;
                if (p._p != 0u) ck_h[idx] = half(clamp(st[q], -65504.0f, 65504.0f));
                else ck_f[idx] = st[q];
            }
        }
    }
    for (uint q = 0u; q < npt; ++q) {
        uint idx = row * ds + lane + 32u * q;
        if (p._p != 0u) st_h[idx] = half(clamp(st[q], -65504.0f, 65504.0f));
        else st_f[idx] = st[q];
    }
}

kernel void nemh_ssd_prep(
    const device float* zx [[buffer(0)]],
    const device float* adt [[buffer(1)]],
    device float* dtv [[buffer(2)]],
    device float* sv [[buffer(3)]],
    constant ScanParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    constexpr uint L = 64u;
    uint nchunk = (p.n_tok + L - 1u) / L;
    if (gid >= nchunk * p.n_head) return;
    uint c = gid / p.n_head;
    uint h = gid % p.n_head;
    float a_h = adt[h];
    float dtb = adt[p.n_head + h];
    float cum = 0.0f;
    for (uint j = 0u; j < L; ++j) {
        uint t = c * L + j;
        if (t >= p.n_tok) break;
        float dt_raw = zx[t * p.zx_stride + p.dt_off + h] + dtb;
        float dt = (dt_raw > 20.0f) ? dt_raw : log(1.0f + exp(dt_raw));
        cum += dt * a_h;
        dtv[t * p.n_head + h] = dt;
        sv[t * p.n_head + h] = cum;
    }
}

kernel void nemh_ssd_intra(
    const device float* cv [[buffer(0)]],
    const device float* dtv [[buffer(1)]],
    const device float* sv [[buffer(2)]],
    const device float* adt [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant ScanParams& p [[buffer(5)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    constexpr uint L = 64u;
    constexpr uint TT = 16u;
    constexpr uint NT = 32u;
    constexpr uint NG = 128u / L;
    constexpr uint TPG = TT / NG;
    constexpr uint NG2 = 2u;
    constexpr uint TPG2 = TT / NG2;

    uint ttile = wg.x;
    uint g = wg.y;
    uint c = wg.z;
    uint c0 = c * L;
    uint len = min(L, p.n_tok - c0);
    uint t0 = ttile * TT;
    if (t0 >= len) return;

    uint ds = p.d_state;
    uint hd = p.head_dim;
    uint hpg = max(p.n_head / p.n_group, 1u);
    uint b_off = p.d_inner + g * ds;
    uint c_off = p.d_inner + p.n_group * ds + g * ds;
    uint u_max = min(t0 + TT, len);

    threadgroup float g_sh[TT * L];
    threadgroup float tile[TT * NT + L * (NT + 1u)];
    threadgroup float s_sh[L];
    threadgroup float dt_sh[L];

    uint u = lid % L;
    uint tg = lid / L;
    float acc[TPG];
    for (uint j = 0u; j < TPG; ++j) acc[j] = 0.0f;

    for (uint n0 = 0u; n0 < ds; n0 += NT) {
        for (uint k = 0u; k < (TT * NT) / 128u; ++k) {
            uint e = lid + 128u * k;
            uint tl = e / NT, nn = e % NT;
            uint t = t0 + tl, n = n0 + nn;
            tile[e] = (t < len && n < ds) ? cv[(c0 + t) * p.conv_dim + c_off + n] : 0.0f;
        }
        for (uint k = 0u; k < (L * NT) / 128u; ++k) {
            uint e = lid + 128u * k;
            uint uu = e / NT, nn = e % NT;
            uint n = n0 + nn;
            tile[TT * NT + uu * (NT + 1u) + nn] = (uu < len && n < ds) ? cv[(c0 + uu) * p.conv_dim + b_off + n] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint nn = 0u; nn < NT; ++nn) {
            float bv = tile[TT * NT + u * (NT + 1u) + nn];
            for (uint j = 0u; j < TPG; ++j) {
                acc[j] += tile[(tg * TPG + j) * NT + nn] * bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0u; j < TPG; ++j) {
        g_sh[(tg * TPG + j) * L + u] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i_l = lid % 64u;
    uint tg2 = lid / 64u;
    for (uint hh = 0u; hh < hpg; ++hh) {
        uint h = g * hpg + hh;
        if (lid < L) {
            bool ok = (lid < len);
            s_sh[lid] = ok ? sv[(c0 + lid) * p.n_head + h] : 0.0f;
            dt_sh[lid] = ok ? dtv[(c0 + lid) * p.n_head + h] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lid; e < TT * L; e += 128u) {
            uint tl = e / L, uu = e % L;
            uint t = t0 + tl;
            tile[e] = (uu <= t && t < len) ? (g_sh[e] * exp(s_sh[t] - s_sh[uu])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d_h = adt[2u * p.n_head + h];
        for (uint i0 = 0u; i0 < hd; i0 += 64u) {
            uint i = i0 + i_l;
            if (i < hd) {
                float a2[TPG2];
                for (uint j = 0u; j < TPG2; ++j) a2[j] = 0.0f;
                uint row = h * hd + i;
                for (uint uu = 0u; uu < u_max; ++uu) {
                    float xv = cv[(c0 + uu) * p.conv_dim + row] * dt_sh[uu];
                    for (uint j = 0u; j < TPG2; ++j) {
                        a2[j] += tile[(tg2 * TPG2 + j) * L + uu] * xv;
                    }
                }
                for (uint j = 0u; j < TPG2; ++j) {
                    uint t = t0 + tg2 * TPG2 + j;
                    if (t < len) {
                        y[(c0 + t) * p.d_inner + row] = a2[j] + d_h * cv[(c0 + t) * p.conv_dim + row];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void nemh_ssd_state(
    const device float* cv [[buffer(0)]],
    const device float* dtv [[buffer(1)]],
    const device float* sv [[buffer(2)]],
    device uchar* state_raw [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant ScanParams& p [[buffer(5)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    constexpr uint L = 64u;
    constexpr uint R = 8u;
    constexpr uint NG = 128u / L;
    constexpr uint RPT = R / NG;

    uint h = wg.y;
    uint ds = p.d_state;
    uint hd = p.head_dim;
    uint g = h / max(p.n_head / p.n_group, 1u);
    uint r0 = wg.x * R;
    uint row0 = h * hd + r0;
    uint b_off = p.d_inner + g * ds;
    uint c_off = p.d_inner + p.n_group * ds + g * ds;
    uint nchunk = (p.n_tok + L - 1u) / L;

    device half* st_h = reinterpret_cast<device half*>(state_raw);
    device float* st_f = reinterpret_cast<device float*>(state_raw);

    threadgroup float s_sh[R * 256u];
    threadgroup float xw_sh[L * R];

    for (uint e = lid; e < R * ds; e += 128u) {
        uint r = e / ds;
        uint sidx = (row0 + r) * ds + (e % ds);
        s_sh[e] = (r0 + r < hd) ? ((p._p != 0u) ? float(st_h[sidx]) : st_f[sidx]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = lid % L;
    uint rg = lid / L;
    for (uint c = 0u; c < nchunk; ++c) {
        uint c0 = c * L;
        uint len = min(L, p.n_tok - c0);
        float s_last = sv[(c0 + len - 1u) * p.n_head + h];
        for (uint e = lid; e < L * R; e += 128u) {
            uint uu = e / R, r = e % R;
            float v = 0.0f;
            if (uu < len && r0 + r < hd) {
                float dtu = dtv[(c0 + uu) * p.n_head + h];
                float su = sv[(c0 + uu) * p.n_head + h];
                v = cv[(c0 + uu) * p.conv_dim + row0 + r] * dtu * exp(s_last - su);
            }
            xw_sh[e] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < len) {
            float a[RPT];
            for (uint j = 0u; j < RPT; ++j) a[j] = 0.0f;
            uint cb = (c0 + t) * p.conv_dim + c_off;
            for (uint n = 0u; n < ds; ++n) {
                float cc = cv[cb + n];
                for (uint j = 0u; j < RPT; ++j) {
                    a[j] += cc * s_sh[(rg * RPT + j) * ds + n];
                }
            }
            float ex = exp(sv[(c0 + t) * p.n_head + h]);
            for (uint j = 0u; j < RPT; ++j) {
                uint r = rg * RPT + j;
                if (r0 + r < hd) {
                    uint yi = (c0 + t) * p.d_inner + row0 + r;
                    y[yi] += ex * a[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dec = exp(s_last);
        for (uint n = lid; n < ds; n += 128u) {
            float a[R];
            for (uint r = 0u; r < R; ++r) a[r] = 0.0f;
            for (uint uu = 0u; uu < len; ++uu) {
                float bv = cv[(c0 + uu) * p.conv_dim + b_off + n];
                for (uint r = 0u; r < R; ++r) {
                    a[r] += bv * xw_sh[uu * R + r];
                }
            }
            for (uint r = 0u; r < R; ++r) {
                s_sh[r * ds + n] = s_sh[r * ds + n] * dec + a[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = lid; e < R * ds; e += 128u) {
        uint r = e / ds;
        if (r0 + r < hd) {
            uint sidx = (row0 + r) * ds + (e % ds);
            if (p._p != 0u) st_h[sidx] = half(clamp(s_sh[e], -65504.0f, 65504.0f));
            else st_f[sidx] = s_sh[e];
        }
    }
}

kernel void nemh_mamba_gnorm(
    const device float* y [[buffer(0)]],
    const device float* zx [[buffer(1)]],
    const device float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GnormParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float red[4];
    uint t = wg.x / p.ng;
    uint g = wg.x % p.ng;
    uint by = t * p.d_inner + g * p.gsz;
    uint bz = t * p.zx_stride + g * p.gsz;
    bool z_fused = (p._p0 != 0u);
    if (z_fused && p.gsz == 512u && (by & 3u) == 0u) {
        const device float4* y4 = reinterpret_cast<const device float4*>(y + by);
        const device float4* w4 = reinterpret_cast<const device float4*>(w + g * p.gsz);
        device float4* o4 = reinterpret_cast<device float4*>(out + by);
        float4 v = y4[tid];
        float inv = rsqrt(tg_sum_128(dot(v, v), lane, sg, red) / 512.0f + p.eps);
        o4[tid] = v * inv * w4[tid];
        return;
    }
    if (p.gsz <= 1024u) {
        float vv[8];
        float ss = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 128u;
            if (i < p.gsz) {
                float v = y[by + i];
                if (!z_fused) {
                    float zv = zx[bz + i];
                    v *= (zv / (1.0f + exp(-zv)));
                }
                vv[k] = v;
                ss += v * v;
            }
        }
        float inv = rsqrt(tg_sum_128(ss, lane, sg, red) / float(p.gsz) + p.eps);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint i = tid + k * 128u;
            if (i < p.gsz) {
                out[by + i] = vv[k] * inv * w[g * p.gsz + i];
            }
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < p.gsz; i += 128u) {
        float v = y[by + i];
        if (!z_fused) {
            float zv = zx[bz + i];
            v *= (zv / (1.0f + exp(-zv)));
        }
        ss += v * v;
    }
    float inv = rsqrt(tg_sum_128(ss, lane, sg, red) / float(p.gsz) + p.eps);
    for (uint i = tid; i < p.gsz; i += 128u) {
        float v = y[by + i];
        if (!z_fused) {
            float zv = zx[bz + i];
            v *= (zv / (1.0f + exp(-zv)));
        }
        out[by + i] = v * inv * w[g * p.gsz + i];
    }
}

kernel void nemh_kv_write(
    device float* q [[buffer(0)]],
    const device float* k [[buffer(1)]],
    const device float* v [[buffer(2)]],
    const device float* cos_tbl [[buffer(3)]],
    const device float* sin_tbl [[buffer(4)]],
    device float* kc [[buffer(5)]],
    device float* vc [[buffer(6)]],
    constant KvWriteParams& p [[buffer(7)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint slot = wg.x;
    uint t = wg.y;
    uint t_src = p.row_off + t;
    uint hd = p.hd;
    uint nq = p.n_qh;
    uint nk = p.n_kvh;
    uint kvd = nk * hd;
    uint q_dim = nq * hd;

    uint kind = 0u;
    uint h = slot;
    if (slot >= nq + nk) {
        kind = 2u;
        h = slot - nq - nk;
    } else if (slot >= nq) {
        kind = 1u;
        h = slot - nq;
    }

    if (p.use_rope == 0u || kind == 2u) {
        for (uint d = tid; d < hd; d += 128u) {
            if (kind == 1u) kc[(p.pos + t) * kvd + h * hd + d] = k[t_src * kvd + h * hd + d];
            else if (kind == 2u) vc[(p.pos + t) * kvd + h * hd + d] = v[t_src * kvd + h * hd + d];
        }
        return;
    }

    threadgroup float hs[256];
    for (uint d = tid; d < hd; d += 128u) {
        hs[d] = (kind == 0u) ? q[t_src * q_dim + h * hd + d] : k[t_src * kvd + h * hd + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_r = p.n_rot >> 1u;
    for (uint i = tid; i < half_r; i += 128u) {
        float c = cos_tbl[t_src * half_r + i];
        float sn = sin_tbl[t_src * half_r + i];
        if (p.neox != 0u) {
            float x0 = hs[i], x1 = hs[half_r + i];
            hs[i] = x0 * c - x1 * sn;
            hs[half_r + i] = x1 * c + x0 * sn;
        } else {
            float x0 = hs[2u * i], x1 = hs[2u * i + 1u];
            hs[2u * i] = x0 * c - x1 * sn;
            hs[2u * i + 1u] = x1 * c + x0 * sn;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < hd; d += 128u) {
        if (kind == 0u) q[t_src * q_dim + h * hd + d] = hs[d];
        else kc[(p.pos + t) * kvd + h * hd + d] = hs[d];
    }
}

kernel void nemh_attn_split(
    const device float4* q [[buffer(0)]],
    const device float4* kc [[buffer(1)]],
    const device float4* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnSplitParams& p [[buffer(5)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane_sg [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = wg.x;
    uint sp = wg.y;
    uint hd = p.hd;
    uint hd4 = hd >> 2u;
    uint group = max(p.n_qh / p.n_kvh, 1u);
    uint kvh = min(h / group, p.n_kvh - 1u);
    uint kvd4 = p.n_kvh * hd4;
    uint lo = p.k_start + sp * p.chunk;
    uint hi = min(lo + p.chunk, p.len);

    threadgroup float4 qs[64];
    threadgroup float pbuf[1024];
    threadgroup float pr[128];
    threadgroup float red[4];

    uint q_base4 = p.row_off * p.n_qh * hd4;
    if (t < hd4) qs[t] = q[q_base4 + h * hd4 + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ps = t >> 3u;
    uint lane = t & 7u;
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint start = lo; start < hi; start += 128u) {
        uint n = min(128u, hi - start);
        uint n_pb = (n + 15u) >> 4u;
        for (uint pb = 0u; pb < n_pb; ++pb) {
            uint pl = pb * 16u + ps;
            float partial = 0.0f;
            if (pl < n) {
                uint base = (start + pl) * kvd4 + kvh * hd4;
                uint d = lane;
                for (; d + 8u < hd4; d += 16u) {
                    partial += dot(qs[d], kc[base + d]) + dot(qs[d + 8u], kc[base + d + 8u]);
                }
                if (d < hd4) partial += dot(qs[d], kc[base + d]);
            }
            pbuf[pb * 128u + t] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = -3.0e38f;
        if (t < n) {
            uint b0 = (t >> 4u) * 128u + (t & 15u) * 8u;
            float sum = 0.0f;
            for (uint i = 0u; i < 8u; ++i) sum += pbuf[b0 + i];
            s = sum * p.scale;
            if (p.softcap > 0.0f) s = p.softcap * tanh(clamp(s / p.softcap, -15.0f, 15.0f));
        }
        float bm = max(m, tg_max_128(s, lane_sg, sg, red));
        float corr = exp(m - bm);
        float pv = (t < n) ? exp(s - bm) : 0.0f;
        pr[t] = pv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l = l * corr + tg_sum_128(pv, lane_sg, sg, red);
        acc *= corr;
        if (t < hd4) {
            uint j = 0u;
            for (; j + 4u <= n; j += 4u) {
                uint vb = (start + j) * kvd4 + kvh * hd4 + t;
                acc += (pr[j] * vc[vb] + pr[j + 1u] * vc[vb + kvd4])
                     + (pr[j + 2u] * vc[vb + 2u * kvd4] + pr[j + 3u] * vc[vb + 3u * kvd4]);
            }
            for (; j < n; ++j) {
                acc += pr[j] * vc[(start + j) * kvd4 + kvh * hd4 + t];
            }
        }
        m = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.direct != 0u) {
        float inv = 1.0f / max(l, 1.0e-30f);
        if (t < hd4) {
            float4 r = acc * inv;
            uint o = (p.row_off * p.n_qh + h) * hd + 4u * t;
            out[o] = r.x; out[o + 1u] = r.y; out[o + 2u] = r.z; out[o + 3u] = r.w;
        }
    } else {
        uint pb0 = p.part_off + (h * p.n_splits + sp) * (hd + 2u);
        if (t < hd4) {
            part[pb0 + 4u * t] = acc.x; part[pb0 + 4u * t + 1u] = acc.y;
            part[pb0 + 4u * t + 2u] = acc.z; part[pb0 + 4u * t + 3u] = acc.w;
        }
        if (t == 0u) {
            part[pb0 + hd] = m;
            part[pb0 + hd + 1u] = l;
        }
    }
}

kernel void nemh_attn_combine(
    const device float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant AttnCombineParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    uint h = wg.x;
    uint hd = p.hd;
    uint ns = p.n_splits;
    uint pb_base = p.part_off;
    uint o_base = p.row_off * p.n_qh * hd;
    float mx = -3.0e38f;
    for (uint s = 0u; s < ns; ++s) {
        mx = max(mx, part[pb_base + (h * ns + s) * (hd + 2u) + hd]);
    }
    float ltot = 0.0f;
    for (uint s = 0u; s < ns; ++s) {
        uint b = pb_base + (h * ns + s) * (hd + 2u);
        ltot += part[b + hd + 1u] * exp(part[b + hd] - mx);
    }
    float inv = 1.0f / max(ltot, 1.0e-30f);
    for (uint d = t; d < hd; d += 128u) {
        float a = 0.0f;
        for (uint s = 0u; s < ns; ++s) {
            uint b = pb_base + (h * ns + s) * (hd + 2u);
            a += part[b + d] * exp(part[b + hd] - mx);
        }
        out[o_base + h * hd + d] = a * inv;
    }
}

kernel void nemh_attn_prefill(
    const device float4* q [[buffer(0)]],
    const device float4* kc [[buffer(1)]],
    const device float4* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnPrefillParams& p [[buffer(4)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane_sg [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = wg.x;
    uint qt = wg.y;
    if (qt >= p.n_tokens) return;
    uint hd = p.hd;
    uint hd4 = hd >> 2u;
    uint group = max(p.n_qh / p.n_kvh, 1u);
    uint kvh = min(h / group, p.n_kvh - 1u);
    uint kvd4 = p.n_kvh * hd4;
    uint len = p.start_pos + qt + 1u;
    uint lo = (p.window > 0u && len > p.window) ? (len - p.window) : 0u;
    uint hi = len;

    threadgroup float4 qs[64];
    threadgroup float pbuf[1024];
    threadgroup float pr[128];
    threadgroup float red[4];

    if (t < hd4) qs[t] = q[(qt * p.n_qh + h) * hd4 + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ps = t >> 3u;
    uint lane = t & 7u;
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint start = lo; start < hi; start += 128u) {
        uint n = min(128u, hi - start);
        uint n_pb = (n + 15u) >> 4u;
        for (uint pb = 0u; pb < n_pb; ++pb) {
            uint pl = pb * 16u + ps;
            float partial = 0.0f;
            if (pl < n) {
                uint base = (start + pl) * kvd4 + kvh * hd4;
                uint d = lane;
                for (; d + 8u < hd4; d += 16u) {
                    partial += dot(qs[d], kc[base + d]) + dot(qs[d + 8u], kc[base + d + 8u]);
                }
                if (d < hd4) partial += dot(qs[d], kc[base + d]);
            }
            pbuf[pb * 128u + t] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = -3.0e38f;
        if (t < n) {
            uint b0 = (t >> 4u) * 128u + (t & 15u) * 8u;
            float sum = 0.0f;
            for (uint i = 0u; i < 8u; ++i) sum += pbuf[b0 + i];
            s = sum * p.scale;
            if (p.softcap > 0.0f) s = p.softcap * tanh(clamp(s / p.softcap, -15.0f, 15.0f));
        }
        float bm = max(m, tg_max_128(s, lane_sg, sg, red));
        float corr = exp(m - bm);
        float pv = (t < n) ? exp(s - bm) : 0.0f;
        pr[t] = pv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l = l * corr + tg_sum_128(pv, lane_sg, sg, red);
        acc *= corr;
        if (t < hd4) {
            uint j = 0u;
            for (; j + 4u <= n; j += 4u) {
                uint vb = (start + j) * kvd4 + kvh * hd4 + t;
                acc += (pr[j] * vc[vb] + pr[j + 1u] * vc[vb + kvd4])
                     + (pr[j + 2u] * vc[vb + 2u * kvd4] + pr[j + 3u] * vc[vb + 3u * kvd4]);
            }
            for (; j < n; ++j) {
                acc += pr[j] * vc[(start + j) * kvd4 + kvh * hd4 + t];
            }
        }
        m = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv = 1.0f / max(l, 1.0e-30f);
    if (t < hd4) {
        float4 r = acc * inv;
        uint o = (qt * p.n_qh + h) * hd + 4u * t;
        out[o] = r.x; out[o + 1u] = r.y; out[o + 2u] = r.z; out[o + 3u] = r.w;
    }
}

kernel void nemh_route_jobs(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* route_out [[buffer(2)]],
    device uint* jobs_up [[buffer(3)]],
    device uint* jobs_dn [[buffer(4)]],
    constant RouteJobsParams& p [[buffer(5)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r = wg.x;
    if (r >= p.n_tokens) return;
    uint n_exp = min(p.n_experts, 1024u);
    uint base = r * p.n_experts;

    threadgroup float probs[1024];
    threadgroup float ranks[1024];
    threadgroup float smem[4];
    threadgroup float sv[4];
    threadgroup uint si[4];

    if (p.use_sigmoid != 0u) {
        for (uint i = tid; i < n_exp; i += 128u) {
            float lg = logits[base + i];
            float pr = 1.0f / (1.0f + exp(-lg));
            probs[i] = pr;
            ranks[i] = pr + ((p.has_bias != 0u) ? bias[i] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float mx = -3.0e38f;
        for (uint i = tid; i < n_exp; i += 128u) mx = max(mx, logits[base + i]);
        float gmax = tg_max_128(mx, lane, sg, smem);
        float sum_e = 0.0f;
        for (uint i = tid; i < n_exp; i += 128u) {
            float e = exp(logits[base + i] - gmax);
            probs[i] = e;
            sum_e += e;
        }
        float inv = 1.0f / max(tg_sum_128(sum_e, lane, sg, smem), 1.0e-12f);
        for (uint i = tid; i < n_exp; i += 128u) {
            float pr = probs[i] * inv;
            probs[i] = pr;
            ranks[i] = pr + ((p.has_bias != 0u) ? bias[i] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint top_k = min(p.top_k, n_exp);
    uint out_base = r * p.top_k * 2u;
    float w_sum = 0.0f;
    for (uint k = 0u; k < top_k; ++k) {
        float bv = -3.0e38f;
        uint bi = 0xffffffffu;
        for (uint i = tid; i < n_exp; i += 128u) {
            float rv = ranks[i];
            if (rv > bv || (rv == bv && i < bi)) {
                bv = rv;
                bi = i;
            }
        }
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tv = (lane < 4u) ? sv[lane] : -3.0e38f;
            uint ti = (lane < 4u) ? si[lane] : 0xffffffffu;
            #pragma unroll
            for (ushort off = 2; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(tv, off);
                uint oi = simd_shuffle_xor(ti, off);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
            }
            if (lane == 0u) {
                uint best_i = ti;
                ranks[best_i] = -3.0e38f;
                float w = probs[best_i];
                w_sum += w;
                route_out[out_base + k * 2u] = best_i;
                route_out[out_base + k * 2u + 1u] = as_type<uint>(w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float norm_inv = (p.norm_weights != 0u) ? (1.0f / max(w_sum, 1.0e-12f)) : 1.0f;
        float sc = (p.weights_scale != 0.0f) ? p.weights_scale : 1.0f;
        float factor = norm_inv * sc;
        if (factor != 1.0f) {
            for (uint k = 0u; k < top_k; ++k) {
                float w = as_type<float>(route_out[out_base + k * 2u + 1u]) * factor;
                route_out[out_base + k * 2u + 1u] = as_type<uint>(w);
            }
        }
        if (p.write_jobs != 0u) {
            for (uint k = 0u; k < top_k; ++k) {
                uint slot = r * p.top_k + k;
                uint e = route_out[out_base + k * 2u];
                uint jb = slot * 18u;
                jobs_up[jb] = e;
                jobs_up[jb + 1u] = 1u;
                jobs_up[jb + 2u] = r;
                jobs_up[jb + 10u] = slot;
                jobs_dn[jb] = e;
                jobs_dn[jb + 1u] = 1u;
                jobs_dn[jb + 2u] = slot;
                jobs_dn[jb + 10u] = slot;
            }
        }
    }
}

// Pack slots by expert up to 8 rows/job into 18-word records and write two indirect dispatch records.
kernel void nemh_group_jobs(
    const device uint* route [[buffer(0)]],
    device uint* jobs_up [[buffer(1)]],
    device uint* jobs_dn [[buffer(2)]],
    device uint* args [[buffer(3)]],
    constant GroupJobsParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint cnt[1024];
    threadgroup atomic_uint fill[1024];
    threadgroup uint goff[1024];
    threadgroup uint total_g;

    uint n_exp = min(p.n_exp, 1024u);
    for (uint e = tid; e < n_exp; e += 256u) {
        atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&fill[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < p.n_slots; s += 256u) {
        uint e = min(route[s * 2u], 1023u);
        atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint g = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            goff[e] = g;
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            g += (c + 7u) >> 3u;
        }
        total_g = g;
        args[0] = p.gx_up; args[1] = 1u; args[2] = g; args[3] = 0u;
        args[4] = p.gx_dn; args[5] = 1u; args[6] = g; args[7] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g_tot = total_g;
    for (uint j = tid; j < g_tot; j += 256u) {
        for (uint z = 0u; z < 18u; ++z) {
            jobs_up[j * 18u + z] = 0u;
            jobs_dn[j * 18u + z] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint s = tid; s < p.n_slots; s += 256u) {
        uint e = min(route[s * 2u], 1023u);
        uint k = atomic_fetch_add_explicit(&fill[e], 1u, memory_order_relaxed);
        uint total_e = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        uint jb = (goff[e] + (k >> 3u)) * 18u;
        uint lane = k & 7u;
        uint nr = min(8u, total_e - ((k >> 3u) << 3u));
        jobs_up[jb] = e;
        jobs_up[jb + 1u] = nr;
        jobs_up[jb + 2u + lane] = s / p.top_k;
        jobs_up[jb + 10u + lane] = s;
        jobs_dn[jb] = e;
        jobs_dn[jb + 1u] = nr;
        jobs_dn[jb + 2u + lane] = s;
        jobs_dn[jb + 10u + lane] = s;
    }
}

kernel void nemh_moe_finish(
    const device float* expert_out [[buffer(0)]],
    const device uint* route_out [[buffer(1)]],
    const device float* shared_out [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MoeFinishParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.n_tokens * p.hidden;
    if (gid >= total) return;
    uint r = gid / p.hidden;
    uint d = gid - r * p.hidden;
    float acc = (p.has_shared != 0u) ? shared_out[gid] : 0.0f;
    uint slot_base = r * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = slot_base + k;
        float w = as_type<float>(route_out[slot * 2u + 1u]);
        acc += w * expert_out[slot * p.hidden + d];
    }
    out[gid] = acc;
}

kernel void nemh_moe_finish_rms(
    const device float* expert_out [[buffer(0)]],
    const device uint* route_out [[buffer(1)]],
    const device float* shared_out [[buffer(2)]],
    device float* x [[buffer(3)]],
    const device float* norm_w [[buffer(4)]],
    device float* xn [[buffer(5)]],
    constant MoeFinishParams& p [[buffer(6)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint r = wg.x;
    if (r >= p.n_tokens) return;
    threadgroup float smem[8];
    uint dim = p.hidden;
    uint slot_base = r * p.top_k;

    if ((dim & 3u) == 0u && dim <= 4096u && p.top_k <= 16u) {
        uint d4 = dim >> 2u;
        uint b4 = r * d4;
        const device float4* eo4 = reinterpret_cast<const device float4*>(expert_out);
        const device float4* sh4 = reinterpret_cast<const device float4*>(shared_out);
        device float4* x4 = reinterpret_cast<device float4*>(x);
        const device float4* nw4 = reinterpret_cast<const device float4*>(norm_w);
        device float4* xn4 = reinterpret_cast<device float4*>(xn);
        float wk[16];
        for (uint k = 0u; k < p.top_k; ++k) {
            wk[k] = as_type<float>(route_out[(slot_base + k) * 2u + 1u]);
        }
        float4 xv[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint idx = tid + j * 256u;
            if (idx < d4) {
                float4 acc = (p.has_shared != 0u) ? sh4[b4 + idx] : float4(0.0f);
                for (uint k = 0u; k < p.top_k; ++k) {
                    acc += wk[k] * eo4[(slot_base + k) * d4 + idx];
                }
                float4 v = x4[b4 + idx] + acc;
                xv[j] = v;
                x4[b4 + idx] = v;
                ss += dot(v, v);
            }
        }
        float inv = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(dim) + p.eps);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint idx = tid + j * 256u;
            if (idx < d4) {
                xn4[b4 + idx] = xv[j] * inv * nw4[idx];
            }
        }
        return;
    }

    uint base = r * dim;
    float ss = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float acc = (p.has_shared != 0u) ? shared_out[base + d] : 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint slot = slot_base + k;
            float w = as_type<float>(route_out[slot * 2u + 1u]);
            acc += w * expert_out[slot * dim + d];
        }
        float v = x[base + d] + acc;
        x[base + d] = v;
        ss += v * v;
    }
    float inv = rsqrt(tg_sum_256(ss, lane, sg, smem) / float(dim) + p.eps);
    for (uint d = tid; d < dim; d += 256u) {
        xn[base + d] = x[base + d] * inv * norm_w[d];
    }
}

kernel void nemh_scale_softcap(
    device float* a [[buffer(0)]],
    constant ScaleSoftcapParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.len) return;
    float v = a[gid] * p.scale;
    if (p.cap > 0.0f) v = p.cap * tanh(clamp(v / p.cap, -15.0f, 15.0f));
    a[gid] = v;
}

inline bool argmax_better(float av, uint ai, float bv, uint bi) {
    return av > bv || (av == bv && ai < bi);
}

kernel void nemh_argmax_part(
    const device float* logits [[buffer(0)]],
    device float* part [[buffer(1)]],
    constant ArgmaxParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = wg.y;
    uint lbase = b * p.stride;
    uint pbase = b * p.n_parts * 2u;
    float best_v = -3.0e38f;
    uint best_i = 0xffffffffu;
    uint stride = p.n_parts * 256u;
    if ((p.stride & 3u) == 0u) {
        uint n4 = p.vocab >> 2u;
        const device float4* logits4 = reinterpret_cast<const device float4*>(logits + lbase);
        for (uint i4 = wg.x * 256u + tid; i4 < n4; i4 += stride) {
            float4 v = logits4[i4];
            uint base_i = i4 << 2u;
            if (argmax_better(v.x, base_i,      best_v, best_i)) { best_v = v.x; best_i = base_i; }
            if (argmax_better(v.y, base_i + 1u, best_v, best_i)) { best_v = v.y; best_i = base_i + 1u; }
            if (argmax_better(v.z, base_i + 2u, best_v, best_i)) { best_v = v.z; best_i = base_i + 2u; }
            if (argmax_better(v.w, base_i + 3u, best_v, best_i)) { best_v = v.w; best_i = base_i + 3u; }
        }
        uint tail_base = n4 << 2u;
        if (wg.x == 0u && tid < (p.vocab - tail_base)) {
            uint i = tail_base + tid;
            float v = logits[lbase + i];
            if (argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (uint i = wg.x * 256u + tid; i < p.vocab; i += stride) {
            float v = logits[lbase + i];
            if (argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && argmax_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        part[pbase + wg.x * 2u] = sv[0];
        part[pbase + wg.x * 2u + 1u] = as_type<float>(si[0]);
    }
}

kernel void nemh_argmax_final(
    const device float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ArgmaxParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = wg.x;
    uint pbase = b * p.n_parts * 2u;
    float best_v = -3.0e38f;
    uint best_i = 0xffffffffu;
    for (uint i = tid; i < p.n_parts; i += 256u) {
        float v = part[pbase + i * 2u];
        uint id = as_type<uint>(part[pbase + i * 2u + 1u]);
        if (argmax_better(v, id, best_v, best_i)) { best_v = v; best_i = id; }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && argmax_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float v = sv[0];
        if (p.scale != 1.0f || p.cap > 0.0f) {
            v *= p.scale;
            if (p.cap > 0.0f) v = p.cap * tanh(clamp(v / p.cap, -15.0f, 15.0f));
        }
        out[b * 2u] = v;
        out[b * 2u + 1u] = as_type<float>(si[0]);
    }
}

inline uint sample_hash2(uint a, uint b) {
    uint x = (a * 0x9E3779B1u) ^ (b + 0x7F4A7C15u);
    x ^= (x >> 16u);
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13u);
    x *= 0xC2B2AE35u;
    x ^= (x >> 16u);
    return x;
}

inline float sample_gumbel_noise(uint idx, uint lo, uint hi) {
    uint h = sample_hash2(sample_hash2(idx, lo), hi);
    float u = (float(h >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    return -log(-log(u));
}

inline float sample_apply_ss(float v, float scale, float cap) {
    if (scale != 1.0f) v *= scale;
    if (cap > 0.0f) v = cap * tanh(clamp(v / cap, -15.0f, 15.0f));
    return v;
}

struct SampleBest3 { float v; uint i; uint e; };

inline SampleBest3 sample_reduce_best_256(
    float v, uint i, uint e, uint lane, uint sg,
    threadgroup float* sv, threadgroup uint* si, threadgroup uint* se)
{
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(v, off);
        uint oi = simd_shuffle_xor(i, off);
        uint oe = simd_shuffle_xor(e, off);
        if (argmax_better(ov, oi, v, i)) { v = ov; i = oi; e = oe; }
    }
    if (lane == 0u) { sv[sg] = v; si[sg] = i; se[sg] = e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sv[lane] : -3.0e38f;
        uint ti = (lane < 8u) ? si[lane] : 0xffffffffu;
        uint te = (lane < 8u) ? se[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(tv, off);
            uint oi = simd_shuffle_xor(ti, off);
            uint oe = simd_shuffle_xor(te, off);
            if (argmax_better(ov, oi, tv, ti)) { tv = ov; ti = oi; te = oe; }
        }
        if (lane == 0u) { sv[0] = tv; si[0] = ti; se[0] = te; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SampleBest3 res = { sv[0], si[0], se[0] };
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline SampleBest3 sample_reduce_best_256_db(
    float v, uint i, uint e, uint lane, uint sg,
    threadgroup float* sv, threadgroup uint* si, threadgroup uint* se)
{
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(v, off);
        uint oi = simd_shuffle_xor(i, off);
        uint oe = simd_shuffle_xor(e, off);
        if (argmax_better(ov, oi, v, i)) { v = ov; i = oi; e = oe; }
    }
    if (lane == 0u) { sv[sg] = v; si[sg] = i; se[sg] = e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tv = (lane < 8u) ? sv[lane] : -3.0e38f;
        uint ti = (lane < 8u) ? si[lane] : 0xffffffffu;
        uint te = (lane < 8u) ? se[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(tv, off);
            uint oi = simd_shuffle_xor(ti, off);
            uint oe = simd_shuffle_xor(te, off);
            if (argmax_better(ov, oi, tv, ti)) { tv = ov; ti = oi; te = oe; }
        }
        if (lane == 0u) { sv[0] = tv; si[0] = ti; se[0] = te; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return { sv[0], si[0], se[0] };
}

kernel void nemh_sample_part(
    const device float* logits [[buffer(0)]],
    device uint* part [[buffer(1)]],
    constant SampleBatchParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr float SENT = -3.0e38f;
    constexpr float VALID = -1.0e38f;
    constexpr uint STRIDE = 136u;
    constexpr uint KMAX = 64u;
    constexpr uint NONE = 0xffffffffu;

    uint b = wg.y;
    SampleRowParam rp = p.rows[b];
    uint lbase = b * p.stride;
    uint base = wg.x * 1024u;
    uint o = (b * p.n_parts + wg.x) * STRIDE;
    bool do_ss = (p.scale != 1.0f || p.cap > 0.0f);

    float v[4];
    float bv = SENT;
    uint bi = NONE;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint gi = base + j * 256u + tid;
        float x = SENT;
        if (gi < p.vocab) {
            x = logits[lbase + gi];
            if (do_ss) x = sample_apply_ss(x, p.scale, p.cap);
        }
        v[j] = x;
        if (x > bv) { bv = x; bi = gi; }
    }

    threadgroup float sv[16];
    threadgroup uint si[16];
    threadgroup uint se[16];

    for (uint r = 0u; r < rp.k; ++r) {
        uint db = (r & 1u) * 8u;
        SampleBest3 best = sample_reduce_best_256_db(bv, bi, 0u, lane, sg, sv + db, si + db, se + db);
        if (tid == 0u) {
            part[o + r] = as_type<uint>(best.v);
            part[o + KMAX + r] = best.i;
        }
        if (r == 0u) {
            float s1 = 0.0f, st = 0.0f;
            if ((rp.flags & 1u) != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (v[j] > VALID) {
                        float dl = v[j] - best.v;
                        s1 += exp(dl);
                        st += exp(dl * rp.inv_t);
                    }
                }
            }
            float p1 = simd_sum(s1);
            float pt = simd_sum(st);
            if (lane == 0u) { sv[8u + sg] = p1; si[8u + sg] = as_type<uint>(pt); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t1 = simd_sum((lane < 8u) ? sv[8u + lane] : 0.0f);
                float tt = simd_sum((lane < 8u) ? as_type<float>(si[8u + lane]) : 0.0f);
                if (lane == 0u) {
                    part[o + 2u * KMAX] = as_type<uint>(best.v);
                    part[o + 2u * KMAX + 1u] = as_type<uint>(tt);
                    part[o + 2u * KMAX + 2u] = as_type<uint>(t1);
                }
            }
            float gs = SENT;
            uint gi_best = NONE;
            if ((rp.flags & 2u) != 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (v[j] > VALID) {
                        uint id = base + j * 256u + tid;
                        float sc = v[j] * rp.inv_t + sample_gumbel_noise(id, rp.seed_lo, rp.seed_hi);
                        if (argmax_better(sc, id, gs, gi_best)) { gs = sc; gi_best = id; }
                    }
                }
            }
            SampleBest3 g = sample_reduce_best_256_db(gs, gi_best, 0u, lane, sg, sv, si, se);
            if (tid == 0u) {
                part[o + 2u * KMAX + 3u] = as_type<uint>(g.v);
                part[o + 2u * KMAX + 4u] = g.i;
                float gl = 0.0f;
                if (g.i != NONE) {
                    gl = logits[lbase + g.i];
                    if (do_ss) gl = sample_apply_ss(gl, p.scale, p.cap);
                }
                part[o + 2u * KMAX + 5u] = as_type<uint>(gl);
            }
        }
        if (bi == best.i) {
            bv = SENT;
            bi = NONE;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint gi = base + j * 256u + tid;
                if (gi == best.i) v[j] = SENT;
                if (v[j] > bv) { bv = v[j]; bi = gi; }
            }
        }
    }
}

kernel void nemh_sample_final(
    const device uint* part [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant SampleBatchParams& p [[buffer(2)]],
    uint3 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr float SENT = -3.0e38f;
    constexpr float VALID = -1.0e38f;
    constexpr uint STRIDE = 136u;
    constexpr uint KMAX = 64u;
    constexpr uint NONE = 0xffffffffu;

    uint b = wg.x;
    SampleRowParam rp = p.rows[b];
    uint np = p.n_parts;
    uint pbase = b * np * STRIDE;
    uint obase = b * STRIDE;

    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup uint se[8];

    float mx = SENT;
    for (uint w = tid; w < np; w += 256u) {
        mx = max(mx, as_type<float>(part[pbase + w * STRIDE + 2u * KMAX]));
    }
    float gmax = sample_reduce_best_256(mx, 0u, 0u, lane, sg, sv, si, se).v;

    float sum_t = 0.0f, sum_1 = 0.0f;
    if ((rp.flags & 1u) != 0u) {
        float a = 0.0f, bb = 0.0f;
        for (uint w = tid; w < np; w += 256u) {
            uint mo = pbase + w * STRIDE + 2u * KMAX;
            float dm = as_type<float>(part[mo]) - gmax;
            a += as_type<float>(part[mo + 1u]) * exp(dm * rp.inv_t);
            bb += as_type<float>(part[mo + 2u]) * exp(dm);
        }
        sum_t = tg_sum_256(a, lane, sg, sv);
        sum_1 = tg_sum_256(bb, lane, sg, sv);
    }

    float g_score = 0.0f, g_logit = 0.0f;
    uint g_id = 0u;
    if ((rp.flags & 2u) != 0u) {
        float gs = SENT; uint gi = NONE; uint ge = 0u;
        for (uint w = tid; w < np; w += 256u) {
            uint mo = pbase + w * STRIDE + 2u * KMAX;
            float sc = as_type<float>(part[mo + 3u]);
            uint id = part[mo + 4u];
            if (id != NONE && argmax_better(sc, id, gs, gi)) { gs = sc; gi = id; ge = w; }
        }
        SampleBest3 g = sample_reduce_best_256(gs, gi, ge, lane, sg, sv, si, se);
        g_score = g.v;
        g_id = g.i;
        if (g.i != NONE) {
            g_logit = as_type<float>(part[pbase + g.e * STRIDE + 2u * KMAX + 5u]);
        }
    }

    uint h0 = 0u, h1 = 0u;
    float v0 = SENT, v1 = SENT;
    uint i0 = NONE, i1 = NONE;
    if (tid < np) {
        uint po = pbase + tid * STRIDE;
        v0 = as_type<float>(part[po]);
        i0 = part[po + KMAX];
    }
    if (tid + 256u < np) {
        uint po = pbase + (tid + 256u) * STRIDE;
        v1 = as_type<float>(part[po]);
        i1 = part[po + KMAX];
    }
    uint n_out = 0u;
    for (uint r = 0u; r < rp.k; ++r) {
        float bv = SENT; uint bi = NONE; uint be = 0u;
        if (tid < np && h0 < rp.k && v0 > VALID) {
            bv = v0; bi = i0; be = tid;
        }
        if (tid + 256u < np && h1 < rp.k && v1 > VALID && argmax_better(v1, i1, bv, bi)) {
            bv = v1; bi = i1; be = tid + 256u;
        }
        SampleBest3 best = sample_reduce_best_256(bv, bi, be, lane, sg, sv, si, se);
        if (best.v > VALID) {
            if (tid == 0u) {
                out[obase + 8u + r] = best.i;
                out[obase + 8u + KMAX + r] = as_type<uint>(best.v);
            }
            if (best.e == tid) {
                h0 += 1u;
                if (h0 < rp.k) {
                    uint po = pbase + tid * STRIDE;
                    v0 = as_type<float>(part[po + h0]);
                    i0 = part[po + KMAX + h0];
                } else {
                    v0 = SENT; i0 = NONE;
                }
            } else if (best.e == tid + 256u) {
                h1 += 1u;
                if (h1 < rp.k) {
                    uint po = pbase + (tid + 256u) * STRIDE;
                    v1 = as_type<float>(part[po + h1]);
                    i1 = part[po + KMAX + h1];
                } else {
                    v1 = SENT; i1 = NONE;
                }
            }
            n_out = r + 1u;
        } else {
            break;
        }
    }

    if (tid == 0u) {
        out[obase + 0u] = as_type<uint>(gmax);
        out[obase + 1u] = as_type<uint>(sum_t);
        out[obase + 2u] = as_type<uint>(sum_1);
        out[obase + 3u] = g_id;
        out[obase + 4u] = as_type<uint>(g_logit);
        out[obase + 5u] = n_out;
        out[obase + 6u] = as_type<uint>(g_score);
        out[obase + 7u] = 0u;
    }
}
"#;
