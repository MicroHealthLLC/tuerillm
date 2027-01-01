//! GPU-resident single-command-buffer forward pass for Gemma 4 (`gemma4`: E2B / E4B).
//!
//! One decode token, one prefill chunk or a speculative-verify batch is recorded into one command buffer:
//!
//! - Per-Layer Embeddings: the per-layer token rows are gathered on the host (a cold row gather, like the token
//!   embeddings), the model projection, its per-slot RMS norm and every layer's gate / projection run on the GPU,
//! - per-layer head size (sliding 256 / global 512) with a fused Q/K norm + V norm + RoPE + cache-write kernel,
//! - sliding-window / global attention (split-KV decode, tiled prefill), shared-KV tail layers reading the cache of
//!   the last owning layer of their type,
//! - sandwich norms fused with the residual adds, per-layer FFN width (fused GeGLU matvec), the per-layer output
//!   scale, the output norm, LM head with final softcap and optional GPU sampling.
//!
//! The GPU K/V cache is authoritative (no host mirror); the model has no recurrent state, so `truncate_seq` only
//! moves the length.

use std::collections::HashMap;
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::device_sample::SampleCandidates;
use tllm_core::kv::SeqId;

use crate::backend::WgpuAccel;
use crate::cpu::{CpuGgufBackend, G4PleDesc, Gemma4Desc, InkWRef};
use crate::gpu_decode::fused::{FusedPipes, GluAct};
use crate::gpu_decode::{
    check_kquant_align, f32_buf, scratch_buf, staging_buf, CopyParams, Pipes, Rec, ScaleParams, PARAM_SLOT, PARAM_SLOTS,
};
use crate::gpu_gemma4_shaders::*;
use crate::gpu_sample::{GpuSampler, SampleReq};
use crate::shaders::{tiled_workgroups, ElemParams, MatvecParams, PrefillAttnParams, RmsNormParams, GEMM_MIN_ROWS};

/// Rows of the logits buffer (verify batch / prompt-logprob window).
const MAX_LOGIT_ROWS: usize = 32;
/// Split-KV partitions of one decode attention and the shortest attended span that is split.
const MAX_SPLITS: usize = 16;
const SPLIT_MIN_LEN: usize = 256;

macro_rules! gdbg {
    ($($t:tt)*) => {{
        if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
            eprintln!("[gemma4] {}", stringify!($($t)*));
        }
        tracing::info!($($t)*);
    }};
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkvParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    n_rot: u32,
    pos: u32,
    eps: f32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnSplitParams {
    n_qh: u32,
    n_kvh: u32,
    hd: u32,
    len: u32,
    k_start: u32,
    scale: f32,
    n_splits: u32,
    chunk: u32,
    direct: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnCombineParams {
    n_qh: u32,
    hd: u32,
    n_splits: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleGateParams {
    n_ple: u32,
    len: u32,
    row: u32,
    off: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleInParams {
    n_rows: u32,
    dim: u32,
    n_ple: u32,
    eps: f32,
    w_off: u32,
    ple_row: u32,
    ple_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddRmsParams {
    n_rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scale: f32,
    has_next: u32,
    wg_x: u32,
    _p: u32,
}

struct G4Pipes {
    qkv: wgpu::ComputePipeline,
    attn_split: wgpu::ComputePipeline,
    attn_combine: wgpu::ComputePipeline,
    ple_gate: wgpu::ComputePipeline,
    add_rms: wgpu::ComputePipeline,
    add_rms4: wgpu::ComputePipeline,
    ple_in: wgpu::ComputePipeline,
    add_rms2: wgpu::ComputePipeline,
    /// Tiled prefill attention for head sizes above 256 (only built when a layer needs it).
    prefill512: Option<wgpu::ComputePipeline>,
    l_qkv: wgpu::BindGroupLayout,
    l_attn_split: wgpu::BindGroupLayout,
    l_attn_combine: wgpu::BindGroupLayout,
    l_ple_gate: wgpu::BindGroupLayout,
    l_add_rms: wgpu::BindGroupLayout,
    l_ple_in: wgpu::BindGroupLayout,
    l_add_rms2: wgpu::BindGroupLayout,
}

impl G4Pipes {
    fn new(device: &wgpu::Device, need_512: bool, use_subgroups: bool) -> Self {
        // `spec`: one bool per storage binding (`true` = read-only); binding 0 is the uniform block.
        let layout = |label: &str, spec: &[bool]| {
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
            for (i, &ro) in spec.iter().enumerate() {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: i as u32 + 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: ro },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
        };
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
            );
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let (t, f) = (true, false);
        let l_qkv = layout("g4-qkv", &[f, t, t, t, t, t, f, f]);
        let l_attn_split = layout("g4-attn-split", &[t, t, t, f, f]);
        let l_attn_combine = layout("g4-attn-combine", &[t, f]);
        let l_ple_gate = layout("g4-ple-gate", &[t, t, f]);
        let l_add_rms = layout("g4-add-rms", &[f, t, t, t, f]);
        let l_ple_in = layout("g4-ple-in", &[t, t, t, t, t, f]);
        let l_add_rms2 = layout("g4-add-rms2", &[f, t, t, t, t, t, f]);
        // The 512-wide prefill kernel shares the (q, k, v ro; out rw) layout of the stock prefill attention.
        let l_p512 = layout("g4-prefill512", &[t, t, t, f]);
        let qkv_sg;
        let qkv_src: &str = if use_subgroups {
            qkv_sg = g4_qkv_sg_wgsl();
            &qkv_sg
        } else {
            G4_QKV_WGSL
        };
        Self {
            qkv: make("g4-qkv", qkv_src, &l_qkv),
            attn_split: make("g4-attn-split", G4_ATTN_SPLIT_WGSL, &l_attn_split),
            attn_combine: make("g4-attn-combine", G4_ATTN_COMBINE_WGSL, &l_attn_combine),
            ple_gate: make("g4-ple-gate", G4_PLE_GATE_WGSL, &l_ple_gate),
            add_rms: make("g4-add-rms", G4_ADD_RMS_WGSL, &l_add_rms),
            add_rms4: make("g4-add-rms4", G4_ADD_RMS4_WGSL, &l_add_rms),
            ple_in: make("g4-ple-in", G4_PLE_IN_WGSL, &l_ple_in),
            add_rms2: make("g4-add-rms2", G4_ADD_RMS2_WGSL, &l_add_rms2),
            prefill512: need_512.then(|| make("g4-prefill512", &g4_attn_prefill_512_wgsl(), &l_p512)),
            l_qkv,
            l_attn_split,
            l_attn_combine,
            l_ple_gate,
            l_add_rms,
            l_ple_in,
            l_add_rms2,
        }
    }
}

struct LayerBufs {
    attn_norm: wgpu::Buffer,
    qkw: wgpu::Buffer,
    post_attn: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    post_ffn: wgpu::Buffer,
    ple_post: Option<wgpu::Buffer>,
}

struct GpuSeq {
    /// Per KV-owning layer: `[cap][n_kv * hd]` rows.
    k: Vec<Option<wgpu::Buffer>>,
    v: Vec<Option<wgpu::Buffer>>,
    cap: usize,
    len: usize,
}

/// Activation scratch sized for `m_cap` tokens.
struct Scratch {
    m_cap: usize,
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    xf: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn: wgpu::Buffer,
    o: wgpu::Buffer,
    f: wgpu::Buffer,
    dg: wgpu::Buffer,
    du: wgpu::Buffer,
    dmid: wgpu::Buffer,
    ple_raw: wgpu::Buffer,
    ple_proj: wgpu::Buffer,
    ple_in: wgpu::Buffer,
    pgt: wgpu::Buffer,
    pg: wgpu::Buffer,
    pj: wgpu::Buffer,
    cos_s: wgpu::Buffer,
    sin_s: wgpu::Buffer,
    cos_g: wgpu::Buffer,
    sin_g: wgpu::Buffer,
    logits_one: wgpu::Buffer,
    logits: wgpu::Buffer,
    staging_logits: wgpu::Buffer,
}

/// Static sizes derived from the model description.
struct Dims {
    n: usize,
    n_layers: usize,
    n_ple: usize,
    max_q: usize,
    max_kv: usize,
    max_ff: usize,
    half_s: usize,
    half_g: usize,
    n_rot_s: usize,
    n_rot_g: usize,
    max_tokens: usize,
    logit_rows: usize,
}

/// Output for one row of a multi-user batched single-token decode step.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum BatchOut {
    /// Device-reduced greedy argmax token ID and logit value (or top-K candidate record).
    Candidates(SampleCandidates),
    /// Full unpadded logits row (when sampling was not requested or fell outside device reduction).
    Full(Vec<f32>),
}

pub(crate) struct Gemma4GpuDecoder {
    desc: Gemma4Desc,
    dims: Dims,
    base: Pipes,
    fused: FusedPipes,
    gp: G4Pipes,
    layers: Vec<LayerBufs>,
    out_norm: wgpu::Buffer,
    ple_norm: wgpu::Buffer,
    dummy: wgpu::Buffer,
    dummy_rw: wgpu::Buffer,
    attn_part: wgpu::Buffer,
    /// Fused gate/up GeGLU matvec (`TLLM_G4_GLU=1`); the separate matvecs are faster for Q8_0 on the A5000.
    use_glu: bool,
    s: Scratch,
    params: wgpu::Buffer,
    seqs: HashMap<SeqId, GpuSeq>,
    chunk_cap: usize,
    sampler: Option<GpuSampler>,
    sample_req: Option<SampleReq>,
    sample_out: Option<SampleCandidates>,
    #[cfg(target_os = "macos")]
    metal: Option<crate::gpu_gemma4_metal::MetalGemma4>,
}

fn check_buf_limit(bytes: usize, limit: u64, what: &str) -> Result<()> {
    if bytes as u64 > limit {
        bail!("Gemma4 GPU scratch {what} ({bytes} B) exceeds the adapter's max buffer ({limit} B)");
    }
    Ok(())
}

impl Scratch {
    fn allocate(device: &wgpu::Device, d: &Gemma4Desc, dm: &Dims, m: usize) -> Self {
        let n = dm.n;
        let b = |label: &str, floats: usize| scratch_buf(device, label, floats.max(4));
        let ple_row = dm.n_layers * dm.n_ple;
        Self {
            m_cap: m,
            x: b("g4_x", m * n),
            xn: b("g4_xn", m * n),
            xf: b("g4_xf", n),
            q: b("g4_q", m * dm.max_q),
            k: b("g4_k", m * dm.max_kv),
            v: b("g4_v", m * dm.max_kv),
            attn: b("g4_attn", m * dm.max_q),
            o: b("g4_o", m * n),
            f: b("g4_f", m * n),
            dg: b("g4_dg", m * dm.max_ff),
            du: b("g4_du", m * dm.max_ff),
            dmid: b("g4_dmid", m * dm.max_ff),
            ple_raw: b("g4_ple_raw", m * ple_row),
            ple_proj: b("g4_ple_proj", m * ple_row),
            ple_in: b("g4_ple_in", m * ple_row),
            pgt: b("g4_pgt", m * dm.n_ple),
            pg: b("g4_pg", m * dm.n_ple),
            pj: b("g4_pj", m * n),
            cos_s: b("g4_cos_s", m * dm.half_s),
            sin_s: b("g4_sin_s", m * dm.half_s),
            cos_g: b("g4_cos_g", m * dm.half_g),
            sin_g: b("g4_sin_g", m * dm.half_g),
            logits_one: b("g4_logits_one", d.vocab),
            logits: b("g4_logits", dm.logit_rows * d.vocab),
            staging_logits: staging_buf(device, "g4_staging_logits", dm.logit_rows * d.vocab),
        }
    }
}

fn read_staging(device: &wgpu::Device, buf: &wgpu::Buffer, floats: usize) -> Result<Vec<f32>> {
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..(floats * 4) as u64).map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    crate::profile::wait(device);
    rx.recv().context("wgpu map channel closed")?.context("mapping gemma4 logits readback")?;
    let v: Vec<f32> = bytemuck::cast_slice(&buf.slice(..(floats * 4) as u64).get_mapped_range()).to_vec();
    buf.unmap();
    Ok(v)
}

/// Page the host-side tables (token embeddings, per-layer token table) in from a background thread at load: their
/// rows are gathered on the CPU every token and a cold mmap page costs a disk read in the middle of decoding.
/// `TLLM_G4_PREFAULT=0` disables it.
fn prefault_mmap_tensors(inner: &CpuGgufBackend) {
    if std::env::var("TLLM_G4_PREFAULT").is_ok_and(|v| v == "0") {
        return;
    }
    let gguf = std::sync::Arc::clone(&inner.gguf);
    let _ = std::thread::Builder::new().name("g4-prefault".into()).spawn(move || {
        let t0 = std::time::Instant::now();
        let mut total = 0usize;
        let mut sink = 0u8;
        for name in ["token_embd.weight", "per_layer_token_embd.weight"] {
            let Ok(t) = gguf.tensor(name) else { continue };
            let Ok(bytes) = gguf.tensor_bytes(t) else { continue };
            gguf.prefetch(t, 0, bytes.len());
            for chunk in bytes.chunks(64 << 20) {
                for i in (0..chunk.len()).step_by(4096) {
                    sink = sink.wrapping_add(chunk[i]);
                }
            }
            total += bytes.len();
        }
        std::hint::black_box(sink);
        tracing::info!(mb = total >> 20, secs = t0.elapsed().as_secs_f32(), "Gemma4 host tables prefaulted");
    });
}

impl Gemma4GpuDecoder {
    /// Build the graph when every weight it needs is resident in VRAM as a single binding (the LM head may be
    /// chunked). Returns `None` (per-op path) otherwise.
    pub(crate) fn new(inner: &CpuGgufBackend, accel: &WgpuAccel) -> Option<Self> {
        if std::env::var_os("TLLM_WGPU_NO_RESIDENT_DECODE").is_some()
            || std::env::var_os("TLLM_WGPU_NO_GEMMA4_GRAPH").is_some()
        {
            return None;
        }
        let desc = inner.gemma4_desc()?;
        let device = &accel.device;
        let n = desc.hidden;
        let reject = |why: &str| {
            if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                eprintln!("[gemma4] disabled: {why}");
            }
            tracing::info!("Gemma4 GPU graph disabled: {why}");
        };
        let n_layers = desc.layers.len();
        let n_ple = desc.n_ple;
        if n_layers == 0 || n_layers * n_ple * 4 > accel.max_single_buf as usize {
            reject("unsupported geometry");
            return None;
        }
        let check_w = |w: &InkWRef, is_head: bool| -> bool {
            let Some(gw) = accel.weights.get(&w.name) else {
                if std::env::var_os("TLLM_WGPU_DEBUG").is_some() {
                    eprintln!("[gemma4] not resident: {}", w.name);
                }
                return false;
            };
            if gw.scale != 1.0 || (!is_head && gw.chunks.len() != 1) {
                gdbg!(tensor = %w.name, "Gemma4 GPU graph disabled: chunked or scaled weight");
                return false;
            }
            accel.pipelines.matvec_pipeline_for(gw.ty, w.n_in).is_some() && check_kquant_align(gw.ty, w.n_in)
        };
        if desc.lm_head.n_in != n || desc.lm_head.n_out != desc.vocab || !check_w(&desc.lm_head, true) {
            reject("LM head");
            return None;
        }
        if n_ple > 0 {
            let ok = desc.ple_model_proj.as_ref().is_some_and(|w| {
                w.n_in == n && w.n_out == n_layers * n_ple && check_w(w, false) && desc.ple_proj_norm.len() == n_ple
            });
            if !ok {
                reject("per-layer model projection");
                return None;
            }
        }
        let (mut max_q, mut max_kv, mut max_ff, mut max_hd, mut max_nh) = (1usize, 1usize, 1usize, 1usize, 1usize);
        let (mut rot_s, mut rot_g) = (0usize, 0usize);
        for (il, l) in desc.layers.iter().enumerate() {
            let (hd, nh, nkv) = (l.hd, l.n_head, l.n_kv);
            let mut ok = (8..=G4_MAX_HD).contains(&hd)
                && hd.is_multiple_of(8)
                && nkv > 0
                && nh.is_multiple_of(nkv)
                && l.n_rot >= 2
                && l.n_rot <= hd
                && l.n_rot.is_multiple_of(2)
                && l.attn_norm.len() == n
                && l.post_attn_norm.len() == n
                && l.ffn_norm.len() == n
                && l.post_ffn_norm.len() == n
                && l.qk_norm.len() == 2 * hd
                && l.wq.n_in == n
                && l.wq.n_out == nh * hd
                && l.wk.n_in == n
                && l.wk.n_out == nkv * hd
                && l.wo.n_in == nh * hd
                && l.wo.n_out == n
                && l.gate.n_in == n
                && l.up.n_in == n
                && l.up.n_out == l.ff
                && l.down.n_in == l.ff
                && l.down.n_out == n
                && check_w(&l.wq, false)
                && check_w(&l.wo, false)
                && check_w(&l.gate, false)
                && check_w(&l.up, false)
                && check_w(&l.down, false);
            if l.has_kv {
                ok &= check_w(&l.wk, false);
                if let Some(wv) = &l.wv {
                    ok &= wv.n_in == n && wv.n_out == nkv * hd && check_w(wv, false);
                }
            } else {
                let src = desc.layers.get(l.kv_src);
                ok &= l.kv_src < il && src.is_some_and(|s| s.has_kv && s.hd == hd && s.n_kv == nkv);
            }
            match (&l.ple, n_ple > 0) {
                (Some(p), true) => {
                    ok &= p.inp_gate.n_in == n
                        && p.inp_gate.n_out == n_ple
                        && p.proj.n_in == n_ple
                        && p.proj.n_out == n
                        && p.post_norm.len() == n
                        && check_w(&p.inp_gate, false)
                        && check_w(&p.proj, false);
                }
                (None, false) => {}
                _ => ok = false,
            }
            let rot = if l.swa { &mut rot_s } else { &mut rot_g };
            if *rot != 0 && *rot != l.n_rot {
                ok = false;
            }
            *rot = l.n_rot;
            if !ok {
                reject(&format!("layer {il} geometry or weights"));
                return None;
            }
            max_q = max_q.max(nh * hd);
            max_hd = max_hd.max(hd);
            max_nh = max_nh.max(nh);
            max_ff = max_ff.max(l.ff);
            if l.has_kv {
                max_kv = max_kv.max(nkv * hd);
            }
        }
        // The K scratch also holds the V projection of non-owning layers' (unused) shapes: K / V rows of owners only.
        let lim = accel.max_single_buf as usize;
        let max_tokens = (desc.max_context.max(512)).min(lim / (max_kv * 4)).max(1);
        if max_tokens < 64 || desc.vocab * 4 > lim {
            reject("KV buffer limit");
            return None;
        }
        // The 512-wide tiled prefill kernel needs ~31 KB of workgroup memory.
        let need_512 = max_hd > 256;
        if need_512 && accel.device.limits().max_compute_workgroup_storage_size < 32 * 1024 {
            reject("workgroup memory");
            return None;
        }
        prefault_mmap_tensors(inner);
        let per_tok = [n_layers * n_ple, max_ff, max_q, max_kv, n].into_iter().max().unwrap_or(1) * 4;
        let chunk_cap = crate::gpu_decode::prefill_chunk().min((lim / per_tok.max(1)).max(1)).min(512);
        let logit_rows = MAX_LOGIT_ROWS.min((lim / (desc.vocab * 4)).max(1));
        let dims = Dims {
            n,
            n_layers,
            n_ple,
            max_q,
            max_kv,
            max_ff,
            half_s: (rot_s / 2).max(1),
            half_g: (rot_g / 2).max(1),
            n_rot_s: rot_s,
            n_rot_g: rot_g,
            max_tokens,
            logit_rows,
        };

        let fb = |label: &str, v: &[f32]| f32_buf(device, label, v);
        let layers: Vec<LayerBufs> = desc
            .layers
            .iter()
            .map(|l| LayerBufs {
                attn_norm: fb("g4_attn_norm", &l.attn_norm),
                qkw: fb("g4_qkw", &l.qk_norm),
                post_attn: fb("g4_post_attn", &l.post_attn_norm),
                ffn_norm: fb("g4_ffn_norm", &l.ffn_norm),
                post_ffn: fb("g4_post_ffn", &l.post_ffn_norm),
                ple_post: l.ple.as_ref().map(|p| fb("g4_ple_post", &p.post_norm)),
            })
            .collect();
        let s = Scratch::allocate(device, &desc, &dims, 1);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g4_params"),
            size: PARAM_SLOT * PARAM_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[cfg(target_os = "macos")]
        let metal = crate::gpu_gemma4_metal::MetalGemma4::new(&desc, accel, chunk_cap);
        Some(Self {
            dims,
            base: Pipes::new(device),
            fused: FusedPipes::new(device, &accel.pipelines),
            gp: G4Pipes::new(device, need_512, accel.pipelines.sg.is_some()),
            layers,
            out_norm: fb("g4_out_norm", &desc.output_norm),
            ple_norm: fb("g4_ple_norm", &desc.ple_proj_norm),
            dummy: fb("g4_dummy", &[0.0; 4]),
            dummy_rw: scratch_buf(device, "g4_dummy_rw", 4),
            attn_part: scratch_buf(device, "g4_attn_part", max_nh * MAX_SPLITS * (max_hd + 2)),
            use_glu: std::env::var("TLLM_G4_GLU").is_ok_and(|v| v == "1"),
            s,
            params,
            seqs: HashMap::new(),
            chunk_cap,
            sampler: GpuSampler::supports(desc.vocab_unpadded, accel.max_single_buf)
                .then(|| GpuSampler::new(device, desc.vocab_unpadded)),
            sample_req: None,
            sample_out: None,
            #[cfg(target_os = "macos")]
            metal,
            desc,
        })
    }

    pub(crate) fn can_sample(&self) -> bool {
        #[cfg(target_os = "macos")]
        if let Some(m) = &self.metal {
            return m.can_sample();
        }
        self.sampler.is_some()
    }

    pub(crate) fn set_sample_request(&mut self, req: Option<SampleReq>) {
        #[cfg(target_os = "macos")]
        if let Some(m) = &mut self.metal {
            m.set_sample_request(req);
            return;
        }
        self.sample_req = req;
        self.sample_out = None;
    }

    pub(crate) fn take_sample_result(&mut self) -> Option<SampleCandidates> {
        #[cfg(target_os = "macos")]
        if let Some(m) = &mut self.metal {
            return m.take_sample_result();
        }
        self.sample_req = None;
        self.sample_out.take()
    }

    pub(crate) fn read_logits_row(&self, accel: &WgpuAccel) -> Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(m) = &self.metal {
            return m.read_logits_row();
        }
        let n = self.desc.vocab_unpadded;
        let mut enc =
            accel.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_logits_row") });
        enc.copy_buffer_to_buffer(&self.s.logits, 0, &self.s.staging_logits, 0, (n * 4) as u64);
        accel.queue.submit(Some(enc.finish()));
        read_staging(&accel.device, &self.s.staging_logits, n)
    }

    pub(crate) fn read_logits_row_at(&self, accel: &WgpuAccel, row: usize) -> Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(m) = &self.metal {
            return m.read_logits_row_at(row);
        }
        let _ = row;
        self.read_logits_row(accel)
    }

    /// Multi-user batched single-token decode on the native Metal `ConcurrentEncoder` fast path.
    ///
    /// Returns `Ok(None)` without mutating KV state when disabled via `TLLM_G4_NO_METAL_BATCH=1`,
    /// on non-Metal backends, when `items.len() < 2`, or when any item lacks an existing sequence
    /// with enough KV capacity (caller falls back cleanly to sequential execution).
    pub(crate) fn forward_decode_batch(
        &mut self,
        inner: &mut CpuGgufBackend,
        items: &[(SeqId, u32, usize, Option<SampleReq>)],
    ) -> Result<Option<Vec<BatchOut>>> {
        #[cfg(target_os = "macos")]
        if let Some(m) = &mut self.metal {
            return m.forward_decode_batch(inner, items);
        }
        let _ = (inner, items);
        Ok(None)
    }

    pub(crate) fn free_seq(&mut self, seq: SeqId) {
        #[cfg(target_os = "macos")]
        if let Some(m) = &mut self.metal {
            m.free_seq(seq);
            return;
        }
        self.seqs.remove(&seq);
    }

    /// The cache rows past `new_len` are simply overwritten by the next forward: only the length moves.
    pub(crate) fn truncate_seq(&mut self, seq: SeqId, new_len: usize) {
        #[cfg(target_os = "macos")]
        if let Some(m) = &mut self.metal {
            m.truncate_seq(seq, new_len);
            return;
        }
        if let Some(gs) = self.seqs.get_mut(&seq) {
            gs.len = gs.len.min(new_len);
        }
    }

    fn kernel_names(&self, accel: &WgpuAccel) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        self.base.names(&mut out);
        crate::gpu_decode::base_kernel_names(&accel.pipelines, &mut out);
        self.fused.names(&mut out);
        let gp = &self.gp;
        for (p, n) in [
            (&gp.qkv, "g4/qkv"),
            (&gp.attn_split, "g4/attn_split"),
            (&gp.attn_combine, "g4/attn_combine"),
            (&gp.ple_gate, "g4/ple_gate"),
            (&gp.add_rms, "g4/add_rms"),
            (&gp.add_rms4, "g4/add_rms4"),
            (&gp.ple_in, "g4/ple_in"),
            (&gp.add_rms2, "g4/add_rms2"),
        ] {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        }
        if let Some(p) = &gp.prefill512 {
            out.insert(p as *const wgpu::ComputePipeline as usize, "g4/prefill512".to_owned());
        }
        out
    }

    fn ensure_scratch(&mut self, accel: &WgpuAccel, m: usize) -> Result<()> {
        if self.s.m_cap >= m {
            return Ok(());
        }
        let new_m = m.next_power_of_two().min(self.chunk_cap.max(m));
        let lim = accel.max_single_buf;
        let dm = &self.dims;
        check_buf_limit(new_m * dm.n_layers * dm.n_ple * 4, lim, "per-layer inputs")?;
        check_buf_limit(new_m * dm.max_ff * 4, lim, "ffn activations")?;
        check_buf_limit(new_m * dm.max_q * 4, lim, "queries")?;
        self.s = Scratch::allocate(&accel.device, &self.desc, &self.dims, new_m);
        Ok(())
    }

    fn ensure_seq(&mut self, accel: &WgpuAccel, seq: SeqId, need: usize) -> Result<()> {
        if need > self.dims.max_tokens {
            bail!("context {need} exceeds the GPU KV buffer limit ({} tokens)", self.dims.max_tokens);
        }
        let device = &accel.device;
        let n_layers = self.desc.layers.len();
        let gs = self.seqs.entry(seq).or_insert_with(|| GpuSeq {
            k: (0..n_layers).map(|_| None).collect(),
            v: (0..n_layers).map(|_| None).collect(),
            cap: 0,
            len: 0,
        });
        if need <= gs.cap {
            return Ok(());
        }
        let new_cap = need.max(gs.cap * 2).max(1024).min(self.dims.max_tokens).max(need);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_kv_grow") });
        for (il, l) in self.desc.layers.iter().enumerate() {
            if !l.has_kv {
                continue;
            }
            let kvd = l.n_kv * l.hd;
            for (slot, label) in [(&mut gs.k[il], "g4_kc"), (&mut gs.v[il], "g4_vc")] {
                let nb = scratch_buf(device, label, new_cap * kvd);
                if let (Some(old), true) = (slot.as_ref(), gs.len > 0) {
                    enc.copy_buffer_to_buffer(old, 0, &nb, 0, (gs.len * kvd * 4) as u64);
                }
                *slot = Some(nb);
            }
        }
        gs.cap = new_cap;
        crate::profile::submit(&accel.queue, enc.finish());
        Ok(())
    }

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
        #[cfg(target_os = "macos")]
        if let Some(m) = &mut self.metal {
            return m.forward_tokens(inner, seq, tokens, start_pos, need_logits, all_logits, overrides);
        }
        let per_token = all_logits && need_logits && tokens.len() > 1;
        let cap = if per_token { self.chunk_cap.min(self.dims.logit_rows) } else { self.chunk_cap };
        let n_dim = self.desc.hidden;
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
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
        let sample_req =
            if need_logits && !all_rows && m == 1 && self.sampler.is_some() { self.sample_req.take() } else { None };
        let t_start = std::time::Instant::now();
        let book = crate::profile::scope(crate::profile::Bucket::Bookkeep);
        let (emb, ple_raw) = inner.gemma4_prepare(tokens, overrides)?;
        self.ensure_scratch(accel, m)?;
        self.ensure_seq(accel, seq, start_pos + m)?;
        let queue = &accel.queue;
        let device = &accel.device;
        {
            let gs = self.seqs.get_mut(&seq).unwrap();
            if gs.len < start_pos {
                bail!("Gemma4 GPU state is at {} but the batch starts at {start_pos}", gs.len);
            }
            // A batch starting before the stored length implicitly truncates (as the other graphs do).
            gs.len = start_pos;
        }
        let dm = &self.dims;
        let desc = &self.desc;
        queue.write_buffer(&self.s.x, 0, bytemuck::cast_slice(&emb));
        if !ple_raw.is_empty() {
            queue.write_buffer(&self.s.ple_raw, 0, bytemuck::cast_slice(&ple_raw));
        }
        let (cs, ss) = CpuGgufBackend::gemma4_rope_tables(start_pos, m, dm.n_rot_s.max(2), desc.rope_base_swa, None);
        let (cg, sg) = CpuGgufBackend::gemma4_rope_tables(
            start_pos,
            m,
            dm.n_rot_g.max(2),
            desc.rope_base,
            desc.rope_freqs.as_deref(),
        );
        queue.write_buffer(&self.s.cos_s, 0, bytemuck::cast_slice(&cs));
        queue.write_buffer(&self.s.sin_s, 0, bytemuck::cast_slice(&ss));
        queue.write_buffer(&self.s.cos_g, 0, bytemuck::cast_slice(&cg));
        queue.write_buffer(&self.s.sin_g, 0, bytemuck::cast_slice(&sg));
        drop(book);
        let t_prep = t_start.elapsed();

        let vocab = desc.vocab;
        let max_wg = accel.pipelines.max_workgroups_per_dim;
        let n_rows = if !need_logits {
            0
        } else if all_rows {
            m
        } else {
            1
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_forward") });
        let gs = self.seqs.remove(&seq).unwrap();
        let mut timer = if crate::profile::kernels_enabled() {
            crate::profile::GpuTimer::new(device, queue, self.kernel_names(accel))
        } else {
            None
        };
        let slot_used = {
            let _rec = crate::profile::scope(crate::profile::Bucket::Record);
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("g4_graph"), timestamp_writes: None })
                .forget_lifetime();
            let mut r =
                Rec { device, queue, params: &self.params, pass: Some(pass), slot: 0, max_wg, enc: None, timer: None };
            // The recorder owns the encoder so it can submit finished layers while the rest is still recorded.
            let fresh = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_idle") });
            r.enc = Some(std::mem::replace(&mut enc, fresh));
            r.timer = timer.take();
            let mut gb = Gb { d: self, accel, r, m, pos0: start_pos };
            let run = gb.run(&gs, n_rows);
            let slot = gb.r.slot;
            gb.r.pass = None;
            if let Some(e) = gb.r.enc.take() {
                enc = e;
            }
            timer = gb.r.timer.take();
            if let Err(e) = run {
                self.seqs.insert(seq, gs);
                return Err(e);
            }
            crate::profile::note_dispatches(slot);
            slot
        };
        let s = &self.s;
        if n_rows > 0 && ((desc.logit_scale - 1.0).abs() > f32::EPSILON || desc.final_softcap > 0.0) {
            let pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("g4_logit_fix"),
                    timestamp_writes: None,
                })
                .forget_lifetime();
            let mut r = Rec {
                device,
                queue,
                params: &self.params,
                pass: Some(pass),
                slot: slot_used,
                max_wg,
                enc: None,
                timer: None,
            };
            let len = n_rows * vocab;
            let g = r.elem_groups(len);
            let prm = ScaleParams { len: len as u32, wg_x: g.0, scale: desc.logit_scale, cap: desc.final_softcap };
            r.dispatch(
                &self.base.scale_softcap,
                &self.base.l_rw,
                &[&s.logits],
                bytemuck::bytes_of(&prm),
                (g.0, g.1, 1),
            )?;
        }
        if let (Some(req), Some(sampler)) = (&sample_req, &self.sampler) {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("g4_sample"), timestamp_writes: None })
                .forget_lifetime();
            sampler.encode(device, queue, &mut pass, &s.logits, req);
        }
        let read_rows = if sample_req.is_some() { 0 } else { n_rows };
        if read_rows > 0 {
            enc.copy_buffer_to_buffer(&s.logits, 0, &s.staging_logits, 0, (read_rows * vocab * 4) as u64);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.copy_out(&mut enc);
        }
        let prof_buf = timer.as_ref().and_then(|t| t.resolve(device, &mut enc));
        let t_rec = t_start.elapsed();
        crate::profile::submit(queue, enc.finish());
        let (stx, srx) = std::sync::mpsc::channel();
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            sampler.map_async(move |res| {
                let _ = stx.send(res);
            });
        }
        let mut gs = gs;
        gs.len = start_pos + m;
        let logits = if read_rows > 0 {
            match read_staging(device, &s.staging_logits, read_rows * vocab) {
                Ok(v) => Some(v),
                Err(e) => {
                    self.seqs.insert(seq, gs);
                    return Err(e);
                }
            }
        } else {
            None
        };
        if let (Some(t), Some(buf)) = (timer.take(), prof_buf) {
            t.collect(device, &buf);
        }
        if let (Some(_), Some(sampler)) = (&sample_req, &self.sampler) {
            // Nothing else read back this step: drive the map callback.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            srx.recv().context("wgpu map channel closed")?.context("mapping sample record")?;
            self.sample_out = Some(sampler.finish_read());
        }
        if std::env::var_os("TLLM_G4_TIMING").is_some() {
            eprintln!(
                "[g4] m={m} prep {:.2}ms record-end {:.2}ms done {:.2}ms",
                t_prep.as_secs_f64() * 1e3,
                t_rec.as_secs_f64() * 1e3,
                t_start.elapsed().as_secs_f64() * 1e3
            );
        }
        self.seqs.insert(seq, gs);
        let vu = desc.vocab_unpadded;
        Ok(logits.map(|raw| raw.chunks_exact(vocab).map(|c| c[..vu].to_vec()).collect()).unwrap_or_default())
    }
}

/// Graph builder: owns the dispatch recorder and the per-graph token count.
struct Gb<'a, 'r> {
    d: &'a Gemma4GpuDecoder,
    accel: &'a WgpuAccel,
    r: Rec<'r>,
    m: usize,
    pos0: usize,
}

impl Gb<'_, '_> {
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

    /// `a += b` over `len` floats.
    fn add(&mut self, a: &wgpu::Buffer, b: &wgpu::Buffer, len: usize) -> Result<()> {
        let d = self.d;
        let g = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        self.r.dispatch(&d.base.add, &d.base.l_rw_ro, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(
        &mut self,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let pl = &self.accel.pipelines;
        let (gx, gy) = tiled_workgroups(rows as u32, self.r.max_wg);
        let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps, wg_x: gx };
        self.r.dispatch(&pl.rms_norm, &pl.layout_ro_ro_rw, &[x, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    /// `x = (x + rms(o) * w_post) * scale`, then optionally `xn = rms(x) * w_next`.
    fn add_rms(
        &mut self,
        x: &wgpu::Buffer,
        o: &wgpu::Buffer,
        w_post: &wgpu::Buffer,
        scale: f32,
        next: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) -> Result<()> {
        let d = self.d;
        let (rows, dim) = (self.m, d.dims.n);
        let (gx, gy) = tiled_workgroups(rows as u32, self.r.max_wg);
        let eps = d.desc.eps;
        let prm = AddRmsParams {
            n_rows: rows as u32,
            dim: dim as u32,
            eps,
            post_eps: eps,
            scale,
            has_next: u32::from(next.is_some()),
            wg_x: gx,
            _p: 0,
        };
        let (wn, xn) = next.unwrap_or((&d.dummy, &d.dummy_rw));
        let pipe = if dim.is_multiple_of(4) && dim <= 8192 { &d.gp.add_rms4 } else { &d.gp.add_rms };
        self.r.dispatch(pipe, &d.gp.l_add_rms, &[x, o, w_post, wn, xn], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    fn matmul(&mut self, w: &InkWRef, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let pl = &self.accel.pipelines;
        let max_wg = self.r.max_wg;
        let gw = self.accel.weights.get(&w.name).context("resident weight missing")?;
        let (n_in, n_out) = (w.n_in, w.n_out);
        if rows >= GEMM_MIN_ROWS {
            if let Some(gemm) = pl.gemm_pipeline_for(gw.ty, n_in, n_out, rows) {
                let n_tiles = (n_out as u32).div_ceil(pl.gemm_bn_for(gw.ty, n_out, rows));
                let (gx, gy) = tiled_workgroups(n_tiles, max_wg);
                let gz = (rows as u32).div_ceil(pl.gemm_bm_for(gw.ty, n_out, rows));
                let prm = MatvecParams {
                    n_in: n_in as u32,
                    n_out: n_out as u32,
                    n_rows: rows as u32,
                    out_tile_x: gx,
                    w_off: gw.chunks[0].buf.w_off(),
                };
                return self.r.dispatch(
                    gemm,
                    &pl.layout_ro_ro_rw,
                    &[x, &gw.chunks[0].buf, out],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, gz),
                );
            }
        }
        let (pipe, rpw) = pl.matvec_pipeline_for(gw.ty, n_in).context("no matvec kernel")?;
        let (gx, gy) = pl.matvec_groups_for(gw.ty, n_out, n_in);
        let prm = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_rows: rows as u32,
            out_tile_x: gx,
            w_off: gw.chunks[0].buf.w_off(),
        };
        self.r.dispatch(
            pipe,
            &pl.layout_ro_ro_rw,
            &[x, &gw.chunks[0].buf, out],
            bytemuck::bytes_of(&prm),
            (gx, gy, (rows as u32).div_ceil(rpw)),
        )
    }

    /// LM head over `rows` normalised rows of `x` into `out` (`[row][vocab]`), chunk by chunk when the matrix exceeds
    /// one binding.
    fn lm_head(&mut self, x: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize) -> Result<()> {
        let d = self.d;
        let pl = &self.accel.pipelines;
        let w = &d.desc.lm_head;
        let gw = self.accel.weights.get(&w.name).context("resident LM head missing")?;
        if gw.chunks.len() == 1 {
            return self.matmul(&w.clone(), x, out, rows);
        }
        let (pipe, _) = pl.matvec_pipeline_for(gw.ty, w.n_in).context("no matvec kernel")?;
        for ri in 0..rows {
            self.copy(x, &d.s.xf, w.n_in, ri * w.n_in, 0)?;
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
                let out_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &d.s.logits_one,
                    offset: (row_start * 4) as u64,
                    size: NonZeroU64::new((c.rows * 4) as u64),
                });
                self.r.dispatch_res(
                    pipe,
                    &pl.layout_ro_ro_rw,
                    vec![d.s.xf.as_entire_binding(), c.buf.binding(), out_res],
                    bytemuck::bytes_of(&prm),
                    (gx, gy, 1),
                )?;
                row_start += c.rows;
            }
            self.copy(&d.s.logits_one, out, w.n_out, 0, ri * w.n_out)?;
        }
        Ok(())
    }

    /// `dmid = gelu(gate(xn)) * up(xn)` for layer weights `l`.
    fn ffn_act(&mut self, gate: &InkWRef, up: &InkWRef) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let pl = &self.accel.pipelines;
        let m = self.m;
        let (gw, uw) = (
            self.accel.weights.get(&gate.name).context("resident weight missing")?,
            self.accel.weights.get(&up.name).context("resident weight missing")?,
        );
        if d.use_glu
            && d.fused.glu(&mut self.r, pl, (gw, uw), &s.xn, &s.dmid, (gate.n_in, gate.n_out, m), GluAct::Gelu)?
        {
            return Ok(());
        }
        self.matmul(gate, &s.xn, &s.dg, m)?;
        self.matmul(up, &s.xn, &s.du, m)?;
        let len = m * gate.n_out;
        let eg = self.r.elem_groups(len);
        let prm = ElemParams { len: len as u32, wg_x: eg.0, _p1: 0, _p2: 0 };
        self.r.dispatch(
            &pl.gelu_mul,
            &pl.layout_ro_ro_rw,
            &[&s.dg, &s.du, &s.dmid],
            bytemuck::bytes_of(&prm),
            (eg.0, eg.1, 1),
        )
    }

    /// Fused Q/K/V norms + RoPE + cache write (owning layers) or Q norm + RoPE (shared layers).
    #[allow(clippy::too_many_arguments)]
    fn qkv(&mut self, il: usize, gs: &GpuSeq, v: &wgpu::Buffer, cos: &wgpu::Buffer, sin: &wgpu::Buffer) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let l = &d.desc.layers[il];
        let own = l.has_kv;
        let src = l.kv_src;
        let prm = QkvParams {
            n_qh: l.n_head as u32,
            n_kvh: if own { l.n_kv as u32 } else { 0 },
            hd: l.hd as u32,
            n_rot: l.n_rot as u32,
            pos: self.pos0 as u32,
            eps: d.desc.eps,
            _p1: 0,
            _p2: 0,
        };
        let kc = gs.k[src].as_ref().context("missing K cache")?;
        let vc = gs.v[src].as_ref().context("missing V cache")?;
        let slots = if own { l.n_head + 2 * l.n_kv } else { l.n_head };
        self.r.dispatch(
            &d.gp.qkv,
            &d.gp.l_qkv,
            &[&s.q, &s.k, v, &d.layers[il].qkw, cos, sin, kc, vc],
            bytemuck::bytes_of(&prm),
            (slots as u32, self.m as u32, 1),
        )
    }

    fn attention(&mut self, il: usize, gs: &GpuSeq) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let pl = &self.accel.pipelines;
        let l = &d.desc.layers[il];
        let (kc, vc) = (gs.k[l.kv_src].as_ref().context("K cache")?, gs.v[l.kv_src].as_ref().context("V cache")?);
        let window = if l.swa { d.desc.window } else { 0 };
        let (hd, nh, nkv) = (l.hd, l.n_head, l.n_kv);
        let m = self.m;
        if m == 1 {
            let len = self.pos0 + 1;
            let k_start = if window > 0 { len.saturating_sub(window) } else { 0 };
            let span = len - k_start;
            let (n_splits, chunk) = if span < SPLIT_MIN_LEN {
                (1, span.max(1))
            } else {
                let chunk = span.div_ceil(MAX_SPLITS).max(128).next_multiple_of(128);
                (span.div_ceil(chunk), chunk)
            };
            let prm = AttnSplitParams {
                n_qh: nh as u32,
                n_kvh: nkv as u32,
                hd: hd as u32,
                len: len as u32,
                k_start: k_start as u32,
                scale: 1.0,
                n_splits: n_splits as u32,
                chunk: chunk as u32,
                direct: u32::from(n_splits == 1),
                _p1: 0,
                _p2: 0,
                _p3: 0,
            };
            self.r.dispatch(
                &d.gp.attn_split,
                &d.gp.l_attn_split,
                &[&s.q, kc, vc, &s.attn, &d.attn_part],
                bytemuck::bytes_of(&prm),
                (nh as u32, n_splits as u32, 1),
            )?;
            if n_splits > 1 {
                let cp = AttnCombineParams { n_qh: nh as u32, hd: hd as u32, n_splits: n_splits as u32, _p: 0 };
                self.r.dispatch(
                    &d.gp.attn_combine,
                    &d.gp.l_attn_combine,
                    &[&d.attn_part, &s.attn],
                    bytemuck::bytes_of(&cp),
                    (nh as u32, 1, 1),
                )?;
            }
            return Ok(());
        }
        let prm = PrefillAttnParams {
            n_qh: nh as u32,
            n_kvh: nkv as u32,
            hd: hd as u32,
            n_tokens: m as u32,
            start_pos: self.pos0 as u32,
            window: window as u32,
            scale: 1.0,
            softcap: 0.0,
        };
        let (pipe, groups) = if hd > 256 {
            let p = d.gp.prefill512.as_ref().context("512-wide prefill attention not built")?;
            (p, (nh as u32, (m as u32).div_ceil(crate::attn_tiled::ATTN_BQ), 1))
        } else {
            pl.attn_prefill_for(hd, nh, m)
        };
        self.r.dispatch(pipe, &pl.layout_ro3_rw, &[&s.q, kc, vc, &s.attn], bytemuck::bytes_of(&prm), groups)
    }

    /// Decode-time PLE tail of a layer in three dispatches instead of five (`false` = not applicable, nothing
    /// recorded): the gate kernel recomputes the post-FFN residual itself and the closing kernel applies both
    /// sandwich norms, the per-layer scale and the next layer's input norm.
    fn ple_fused(
        &mut self,
        il: usize,
        p: &G4PleDesc,
        post: &wgpu::Buffer,
        post_ffn: &wgpu::Buffer,
        out_scale: f32,
        next: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) -> Result<bool> {
        let d = self.d;
        let s = &d.s;
        let dm = &d.dims;
        let (n, m, n_ple) = (dm.n, self.m, dm.n_ple);
        let gw = self.accel.weights.get(&p.inp_gate.name).context("resident weight missing")?;
        if m >= GEMM_MIN_ROWS
            || std::env::var_os("TLLM_G4_NO_PLE_FUSE").is_some()
            || gw.ty != tllm_gguf::GgmlType::F32
            || gw.chunks.len() != 1
            || !n_ple.is_multiple_of(4)
            || !n.is_multiple_of(4)
            || n > 8192
        {
            return Ok(false);
        }
        let prm = PleInParams {
            n_rows: m as u32,
            dim: n as u32,
            n_ple: n_ple as u32,
            eps: d.desc.eps,
            w_off: gw.chunks[0].buf.w_off(),
            ple_row: (dm.n_layers * n_ple) as u32,
            ple_off: (il * n_ple) as u32,
            _p: 0,
        };
        self.r.dispatch(
            &d.gp.ple_in,
            &d.gp.l_ple_in,
            &[&s.x, &s.f, post_ffn, &gw.chunks[0].buf, &s.ple_in, &s.pg],
            bytemuck::bytes_of(&prm),
            ((n_ple / 4) as u32, m as u32, 1),
        )?;
        self.matmul(&p.proj, &s.pg, &s.pj, m)?;
        let (gx, gy) = tiled_workgroups(m as u32, self.r.max_wg);
        let eps = d.desc.eps;
        let prm = AddRmsParams {
            n_rows: m as u32,
            dim: n as u32,
            eps,
            post_eps: eps,
            scale: out_scale,
            has_next: u32::from(next.is_some()),
            wg_x: gx,
            _p: 0,
        };
        let (wn, xn) = next.unwrap_or((&d.dummy, &d.dummy_rw));
        self.r.dispatch(
            &d.gp.add_rms2,
            &d.gp.l_add_rms2,
            &[&s.x, &s.f, post_ffn, &s.pj, post, wn, xn],
            bytemuck::bytes_of(&prm),
            (gx, gy, 1),
        )?;
        Ok(true)
    }

    fn run(&mut self, gs: &GpuSeq, n_rows: usize) -> Result<()> {
        let d = self.d;
        let s = &d.s;
        let desc = &d.desc;
        let dm = &d.dims;
        let (n, m) = (dm.n, self.m);
        let (n_layers, n_ple) = (dm.n_layers, dm.n_ple);
        if m * desc.layers.iter().map(|l| l.n_head).max().unwrap_or(1) > 65535 {
            bail!("too many rows for one graph");
        }
        if n_ple > 0 {
            // Per-layer inputs `[t][layer][n_ple]`: rms(model_proj(x)) * w / sqrt(2) + the gathered token rows.
            let mp = desc.ple_model_proj.as_ref().context("per-layer model projection")?;
            self.matmul(mp, &s.x, &s.ple_proj, m)?;
            self.rms(&s.ple_proj, &d.ple_norm, &s.ple_in, m * n_layers, n_ple, desc.eps * n as f32)?;
            self.add(&s.ple_in, &s.ple_raw, m * n_layers * n_ple)?;
        }
        self.rms(&s.x, &d.layers[0].attn_norm, &s.xn, m, n, desc.eps)?;
        let every = crate::gpu_decode::submit_every(self.r.device);
        for (il, l) in desc.layers.iter().enumerate() {
            let lb = &d.layers[il];
            self.matmul(&l.wq, &s.xn, &s.q, m)?;
            let (cos, sin) = if l.swa { (&s.cos_s, &s.sin_s) } else { (&s.cos_g, &s.sin_g) };
            if l.has_kv {
                self.matmul(&l.wk, &s.xn, &s.k, m)?;
                match &l.wv {
                    Some(wv) => {
                        self.matmul(wv, &s.xn, &s.v, m)?;
                        self.qkv(il, gs, &s.v, cos, sin)?;
                    }
                    // Global layers without a V projection take V from the raw K projection.
                    None => self.qkv(il, gs, &s.k, cos, sin)?,
                }
            } else {
                self.qkv(il, gs, &s.k, cos, sin)?;
            }
            self.attention(il, gs)?;
            self.matmul(&l.wo, &s.attn, &s.o, m)?;
            self.add_rms(&s.x, &s.o, &lb.post_attn, 1.0, Some((&lb.ffn_norm, &s.xn)))?;
            self.ffn_act(&l.gate, &l.up)?;
            self.matmul(&l.down, &s.dmid, &s.f, m)?;
            let next = Some(match d.layers.get(il + 1) {
                Some(nb) => (&nb.attn_norm, &s.xn),
                None => (&d.out_norm, &s.xn),
            });
            if let (Some(p), Some(post)) = (&l.ple, &lb.ple_post) {
                if self.ple_fused(il, p, post, &lb.post_ffn, l.out_scale, next)? {
                    if m == 1 && every > 0 && (il + 1) % every == 0 && il + 1 < n_layers {
                        self.r.flush_submit();
                    }
                    continue;
                }
                self.add_rms(&s.x, &s.f, &lb.post_ffn, 1.0, None)?;
                self.matmul(&p.inp_gate, &s.x, &s.pgt, m)?;
                let len = m * n_ple;
                let g = self.r.elem_groups(len);
                let prm = PleGateParams {
                    n_ple: n_ple as u32,
                    len: len as u32,
                    row: (n_layers * n_ple) as u32,
                    off: (il * n_ple) as u32,
                    wg_x: g.0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                self.r.dispatch(
                    &d.gp.ple_gate,
                    &d.gp.l_ple_gate,
                    &[&s.pgt, &s.ple_in, &s.pg],
                    bytemuck::bytes_of(&prm),
                    (g.0, g.1, 1),
                )?;
                self.matmul(&p.proj, &s.pg, &s.pj, m)?;
                self.add_rms(&s.x, &s.pj, post, l.out_scale, next)?;
            } else {
                self.add_rms(&s.x, &s.f, &lb.post_ffn, l.out_scale, next)?;
            }
            if m == 1 && every > 0 && (il + 1) % every == 0 && il + 1 < n_layers {
                self.r.flush_submit();
            }
        }
        // `xn` now holds the output-normed rows.
        if n_rows == 1 {
            self.copy(&s.xn, &s.xf, n, (m - 1) * n, 0)?;
            self.lm_head(&s.xf, &s.logits, 1)?;
        } else if n_rows > 1 {
            self.lm_head(&s.xn, &s.logits, n_rows)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::WgpuBackend;
    use crate::cpu::gemma4_test::build_synthetic_gemma4_gguf;
    use crate::cpu::TieredBudget;
    use tllm_core::engine::{Backend, ForwardItem};

    fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
        ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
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
        let md = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert!(cos >= 0.9999 && md < 5e-3, "{what}: cosine {cos}, max diff {md}");
        assert_eq!(am(c), am(g), "{what}: argmax");
    }

    /// The Gemma 4 resident graph (PLE, per-layer head size, shared-KV tail, sliding window, softcap) must reproduce
    /// the CPU reference across prefill -> decode -> verify -> truncate -> decode.
    #[test]
    fn gemma4_resident_graph_matches_cpu_prefill_decode_verify_truncate() {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("gemma4 resident graph test SKIPPED: no wgpu adapter");
            return;
        }
        let path = build_synthetic_gemma4_gguf("gpu-graph");
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.gemma4_decode_active(), "Gemma4 GPU graph must be active");
        let prompt = vec![1u32, 4, 7, 2, 9, 3, 8, 5, 10, 6, 0, 11];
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
        // Speculative verify of 3 tokens, accept 1 and roll back.
        let c_ver = cpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        let g_ver = gpu.verify_draft(seq, pos, &[5, 7, 9], &[0]).unwrap();
        assert_eq!(g_ver.len(), 3);
        for i in 0..3 {
            agree(&c_ver[i], &g_ver[i], &format!("verify row {i}"));
        }
        pos += 1;
        cpu.truncate_seq(seq, pos);
        gpu.truncate_seq(seq, pos);
        for tok in [4u32, 2, 7] {
            let c = cpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(seq, vec![tok], pos)]).unwrap();
            agree(&c[0], &g[0], &format!("decode after truncate pos {pos}"));
            pos += 1;
        }
        // Roll back two decode steps and replay them as one chunk.
        cpu.truncate_seq(seq, pos - 2);
        gpu.truncate_seq(seq, pos - 2);
        let c = cpu.forward(&[item(seq, vec![2, 7, 1], pos - 2)]).unwrap();
        let g = gpu.forward(&[item(seq, vec![2, 7, 1], pos - 2)]).unwrap();
        agree(&c[0], &g[0], "chunk after truncate");
        // A fresh sequence prefilled in two chunks equals the one-shot prefill.
        gpu.forward(&[item(9, prompt[..7].to_vec(), 0)]).unwrap();
        let g2 = gpu.forward(&[item(9, prompt[7..].to_vec(), 7)]).unwrap();
        let c9 = cpu.forward(&[item(9, prompt.clone(), 0)]).unwrap();
        agree(&c9[0], &g2[0], "chunked prefill");
        // Back to zero and re-prefill.
        gpu.truncate_seq(seq, 0);
        cpu.truncate_seq(seq, 0);
        let c = cpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(seq, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "re-prefill after truncate(0)");
        // GPU argmax through `forward_step` (what `desktop serve` and gen_bench use).
        let n = prompt.len();
        let want = gpu.forward(&[item(seq, vec![6], n)]).unwrap().remove(0);
        gpu.truncate_seq(seq, n);
        let top = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let out = gpu.forward_step(&[item(seq, vec![6], n)], &[true]).unwrap();
        let tllm_core::engine::StepLogits::GreedyToken(t) = &out[0] else { panic!("greedy: {out:?}") };
        assert!(want[*t as usize] >= top - 1e-4, "GPU argmax {t} is not the full-logits argmax");
    }

    /// Long contexts: multi-block and split-KV decode attention on the global layers, chunked prefill across the
    /// scratch cap, and the K/V buffer growth (copy) past the initial capacity.
    #[test]
    fn gemma4_resident_graph_long_context_matches_cpu() {
        if crate::device::probe_adapters().is_empty() {
            eprintln!("gemma4 long-context test SKIPPED: no wgpu adapter");
            return;
        }
        let path = build_synthetic_gemma4_gguf("gpu-graph-long");
        let budget =
            TieredBudget { vram_bytes: 512 * 1024 * 1024, ram_bytes: 512 * 1024 * 1024, allow_mmap_stream: true };
        let mut cpu = crate::cpu::CpuGgufBackend::load(&path, budget).unwrap();
        let mut gpu = WgpuBackend::load(&path, budget, None).unwrap();
        assert!(gpu.gemma4_decode_active());
        let prompt: Vec<u32> = (0..490u32).map(|i| (i * 7 + i / 5) % 12).collect();
        let c = cpu.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        let g = gpu.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        agree(&c[0], &g[0], "long prefill");
        let mut pos = prompt.len();
        for tok in [3u32, 8, 1, 10] {
            let c = cpu.forward(&[item(1, vec![tok], pos)]).unwrap();
            let g = gpu.forward(&[item(1, vec![tok], pos)]).unwrap();
            agree(&c[0], &g[0], &format!("long decode pos {pos}"));
            pos += 1;
        }
        let c_ver = cpu.verify_draft(1, pos, &[5, 7, 9, 2], &[0]).unwrap();
        let g_ver = gpu.verify_draft(1, pos, &[5, 7, 9, 2], &[0]).unwrap();
        for i in 0..4 {
            agree(&c_ver[i], &g_ver[i], &format!("long verify row {i}"));
        }
    }
}
