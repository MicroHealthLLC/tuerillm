//! Grouped MoE routed-expert FFN for multi-user decode (`t_n <= 64`): three launches per MoE
//! layer after routing, independent of the batch size and of how many experts are active.
//!
//! 1. `moe_mmvq_prep`: quantize the expert input to `ActQ8` and group the `(token, slot)` pairs
//!    by local expert into the compacted active-expert list (vLLM `moe_align_block_size`,
//!    csrc/moe/moe_align_sum_kernels.cu, with one 64-slot bucket per expert).
//! 2. `moe_mmvq_up_*`: every active expert's up (+gate) GEMV + activation in ONE launch
//!    (`blockIdx.y` walks the active list as llama.cpp's `mul_mat_vec_q` `ids` path does in
//!    ggml/src/ggml-cuda/mmvq.cu), quantizing the intermediate to `ActQ8` in the epilogue.
//! 3. `moe_mmvq_down_*`: every active expert's down GEMV in ONE launch, split-K when few
//!    experts are active, `out[token] += top_w · y` in the epilogue (vLLM's fused
//!    `MUL_ROUTED_WEIGHT` + `moe_sum`, vllm/model_executor/layers/fused_moe/fused_moe.py).
//!
//! The kernels live in `tllm-kernels/src/kernels/moe_grouped.rs`. They are resolved from their
//! own handle on the (driver-JIT-cached) common PTX module, one [`GroupedMoe`] per CUDA context
//! via [`GroupedMoe::for_stream`], so the existing [`Kernels`] registry stays untouched.
//! `TLLM_MOE_GROUPED=0` keeps the previous kernels.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_gguf::GgmlType;

use crate::ptx::{Kernels, KERNELS_PTX};

/// Largest token count per call (the grouping buffers hold 64 pairs per expert).
pub const MAX_TOKENS: usize = 64;

/// `TLLM_MOE_GROUPED` (default on): `0` keeps the previous per-pair / per-warp expert kernels.
pub fn grouped_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLLM_MOE_GROUPED").map_or(true, |v| v != "0" && v != "off"))
}

/// Whether a `t_n`-token prefill should take the grouped GEMV path over the int8 tensor-core
/// expert tiles: when the expected pairs per expert stay at or under `TLLM_MOE_GROUPED_PPE`
/// (default 8). Measured crossover on a 4090D at the Flash / Nano EP8 shards (top_k 10 of
/// 512): grouped 2x faster at 128 tokens (2.5 pairs per expert), equal at 512 (~10), 2.7x
/// slower at 2048 (40), where the tensor-core tiles' compute density wins.
pub fn prefill_prefers_grouped(shape: &MoeShape, t_n: usize) -> bool {
    static PPE: OnceLock<u64> = OnceLock::new();
    let ppe = *PPE.get_or_init(|| std::env::var("TLLM_MOE_GROUPED_PPE").ok().and_then(|v| v.parse().ok()).unwrap_or(8));
    let total = shape.n_exp_total.max(shape.exp_cnt).max(1) as u64;
    (t_n as u64) * (shape.top_k as u64) <= ppe * total
}

/// Routed-expert shapes for one MoE layer shard.
#[derive(Clone, Copy, Debug)]
pub struct MoeShape {
    /// First local expert id and local expert count (`[exp_start, exp_start + exp_cnt)`).
    pub exp_start: u32,
    pub exp_cnt: u32,
    /// Total routed experts of the model (sizes the split-K heuristic).
    pub n_exp_total: u32,
    pub top_k: u32,
    /// Expert input / output width (latent) and intermediate width.
    pub n_in: u32,
    pub n_ff: u32,
    pub up_ty: GgmlType,
    pub gate_ty: GgmlType,
    pub down_ty: GgmlType,
    /// `2` = clamped squared ReLU (`clamp > 0` softcaps), else SiLU (gate-activated when gated).
    pub act_kind: u32,
    pub clamp: f32,
    /// Expert weights are in the fragment-ordered `Q8_0` layout (`nemh_moe`, `repack_q8_frag`): the
    /// `m16n8k32` tensor-core kernels serve up / down (sqrelu experts, `Q8_0` only).
    pub frag: bool,
}

/// Caller-owned device buffers (the `NemoChonk` workspace already holds all of them).
pub struct MoeBufs<'a> {
    /// `ActQ8` expert input, `>= t_n * n_in / 32 * 40` bytes.
    pub z_act: &'a mut CudaSlice<u8>,
    /// `>= exp_cnt` / `>= exp_cnt * 64` / `>= exp_cnt` / `>= 1` entries.
    pub exp_counts: &'a mut CudaSlice<u32>,
    pub exp_pairs: &'a mut CudaSlice<u32>,
    pub active: &'a mut CudaSlice<u32>,
    pub n_active: &'a mut CudaSlice<u32>,
    /// `ActQ8` intermediate indexed by pair, `>= t_n * top_k * n_ff / 32 * 40` bytes.
    pub inter_act: &'a mut CudaSlice<u8>,
}

/// Resolved grouped-MoE kernels for one CUDA context.
pub struct GroupedMoe {
    prep: CudaFunction,
    /// `(mxfp4, gated, lanes per row, threads per CTA, kernel)`, mirroring `up_entry!`.
    up: Vec<(bool, bool, u32, u32, CudaFunction)>,
    down_mx: CudaFunction,
    down_q8: CudaFunction,
    align: CudaFunction,
    /// Gate + up for `Q2_K` experts (MiMo-V2): same contract as the `moe_mmvq_up_*_gate_l32` kernels.
    up_q2k: Option<CudaFunction>,
    /// `nemh_moe_*` (sm_80+ PTX only).
    frag_up: Option<CudaFunction>,
    frag_down: Option<CudaFunction>,
    /// Every fragment kernel by name (`nemh_moe_{up,down}{,4,8}{,5}_f32`: 16- / 32- / 64-pair, `Q8_0` / native `Q5_0`).
    frag_fns: HashMap<String, CudaFunction>,
    n_sm: u32,
    scratch: Mutex<Option<PrefillScratch>>,
}

/// Up-kernel variants: `(name, mxfp4, gated, lanes per row, rows per lane)`.
const UP_VARIANTS: [(&str, bool, bool, u32, u32); 8] = [
    ("moe_mmvq_up_mx_l32", true, false, 32, 4),
    ("moe_mmvq_up_mx_l16", true, false, 16, 4),
    ("moe_mmvq_up_mx_l8", true, false, 8, 2),
    ("moe_mmvq_up_q8_l32", false, false, 32, 4),
    ("moe_mmvq_up_q8_l16", false, false, 16, 2),
    ("moe_mmvq_up_q8_l8", false, false, 8, 2),
    ("moe_mmvq_up_mx_gate_l32", true, true, 32, 4),
    ("moe_mmvq_up_q8_gate_l32", false, true, 32, 4),
];
/// Down kernels: 32 lanes per row, 4 rows per lane -> 256 threads.
const DOWN_THREADS: u32 = 256;

/// Staged-activation bytes of the fragment kernels (16 pairs of `K + 16` quants plus their scales).
fn frag4_attr(f: CudaFunction) -> Option<CudaFunction> {
    f.set_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        frag_smem4(2688) as i32,
    )
    .ok()?;
    Some(f)
}

/// Dynamic shared memory of the 32-pair variants.
fn frag_smem4(k: u32) -> usize {
    32 * (k as usize + 16) + 32 * (k as usize / 32) * 4
}

/// CTAs along the pair-chunk axis: chunks of one expert run concurrently so they share the weight
/// tile through L2 (decode-sized batches keep one CTA that loops).
fn frag_chunk_ctas(n_pairs: u32, exp_cnt: u32, big: bool, chunk: u32) -> u32 {
    if !big {
        return 1;
    }
    let avg_chunks = (n_pairs / exp_cnt.max(1)).div_ceil(chunk);
    if let Some(g) = std::env::var("TLLM_NH_PF_GX").ok().and_then(|v| v.parse::<u32>().ok()) {
        return g;
    }
    (2 * avg_chunks).clamp(1, 16)
}

/// Dynamic shared memory of the 64-pair sliced-K prefill kernels (two stage buffers).
const PF_SMEM: u32 = 2 * (64 * (8 * 32 + 16) + 64 * 9 * 8);

/// Average pairs per expert from which the 64-pair prefill kernels beat the 32-pair ones
/// (`TLLM_NH_PF_MIN`; `0` selects them never).
fn pf_min() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TLLM_NH_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(40))
}

fn frag_smem(k: u32) -> usize {
    16 * (k as usize + 16) + 16 * (k as usize / 32) * 4
}

/// The fragment-layout kernels cover ungated squared-ReLU `Q8_0` experts whose widths are
/// multiples of 32 and whose staged activations fit the 48 KiB static shared memory.
fn frag_supported(shape: &MoeShape, has_gate: bool) -> bool {
    !has_gate
        && shape.act_kind == 2
        && matches!(shape.up_ty, GgmlType::Q8_0 | GgmlType::Q5_0)
        && matches!(shape.down_ty, GgmlType::Q8_0 | GgmlType::Q5_0)
        && frag_smem(shape.n_in) <= 49152
        && frag_smem(shape.n_ff) <= 49152
}

/// Whether an ungated sqrelu `Q8_0` expert block of this geometry can use the fragment kernels.
pub fn frag_shape_ok(n_in: usize, n_ff: usize) -> bool {
    n_in.is_multiple_of(32)
        && n_ff.is_multiple_of(32)
        && frag_smem(n_in as u32) <= 49152
        && frag_smem(n_ff as u32) <= 49152
}

/// Repack plain `Q8_0` rows (`n_rows x (n_in / 32)` blocks of 34 bytes) into the fragment order of
/// the `nemh_moe` kernels (see `nemh_moe.rs`). `n_rows` and `n_in` must be multiples of 32.
pub fn repack_q8_frag(src: &[u8], n_rows: usize, n_in: usize) -> Vec<u8> {
    assert!(n_rows.is_multiple_of(32) && n_in.is_multiple_of(32), "fragment repack needs 32-aligned shapes");
    let nkb = n_in / 32;
    let row_bytes = nkb * 34;
    assert!(src.len() >= n_rows * row_bytes, "short Q8_0 tensor");
    let mut out = vec![0u8; n_rows * row_bytes];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(n_rows / 32).max(1);
    let units = n_rows / 32;
    let per = units.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per * nkb * 1088).enumerate() {
            sc.spawn(move || {
                for (ui, unit) in chunk.chunks_mut(nkb * 1088).enumerate() {
                    let u = ci * per + ui;
                    for kb in 0..nkb {
                        let rec = &mut unit[kb * 1088..(kb + 1) * 1088];
                        let qs = |row: usize, k: usize| -> [u8; 4] {
                            let o = (u * 32 + row) * row_bytes + kb * 34 + 2 + k;
                            [src[o], src[o + 1], src[o + 2], src[o + 3]]
                        };
                        for t in 0..2 {
                            for lane in 0..32 {
                                let (g, q) = (lane / 4, lane % 4);
                                let (r0, r1) = (16 * t + g, 16 * t + g + 8);
                                let o = t * 512 + lane * 16;
                                rec[o..o + 4].copy_from_slice(&qs(r0, 4 * q));
                                rec[o + 4..o + 8].copy_from_slice(&qs(r1, 4 * q));
                                rec[o + 8..o + 12].copy_from_slice(&qs(r0, 16 + 4 * q));
                                rec[o + 12..o + 16].copy_from_slice(&qs(r1, 16 + 4 * q));
                            }
                            for g in 0..8 {
                                let so = |row: usize| (u * 32 + row) * row_bytes + kb * 34;
                                let o = 1024 + t * 32 + g * 4;
                                rec[o..o + 2].copy_from_slice(&src[so(16 * t + g)..so(16 * t + g) + 2]);
                                rec[o + 2..o + 4].copy_from_slice(&src[so(16 * t + g + 8)..so(16 * t + g + 8) + 2]);
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// Repack plain `Q5_0` rows (`n_rows x (n_in / 32)` blocks of 22 bytes: f16 `d`, `u32` high bits, 16 nibble
/// bytes) into the native-`Q5_0` fragment order of the `nemh_moe_*5` kernels: per 32-row unit and K-block a
/// 704-byte record `[tile0 nibbles 256 B][tile1 nibbles 256 B][inverted high bits 128 B][scales 64 B]`.
/// Lane `l` of a tile holds two words `N0` (bytes `lo4(a0[b]) | lo4(a1[b]) << 4`) and `N1` (same for `a2`,
/// `a3`) where `a0..a3` are the `m16n8k32` A registers of `repack_q8_frag`; the lane's high-bit word has, in
/// byte `b`, bit `4t + r` = NOT the 5th bit of register `r` byte `b` of tile `t`. Scales as in the `Q8_0` layout.
pub fn repack_q5_frag(src: &[u8], n_rows: usize, n_in: usize) -> Vec<u8> {
    assert!(n_rows.is_multiple_of(32) && n_in.is_multiple_of(32), "fragment repack needs 32-aligned shapes");
    let nkb = n_in / 32;
    let row_bytes = nkb * 22;
    assert!(src.len() >= n_rows * row_bytes, "short Q5_0 tensor");
    let mut out = vec![0u8; n_rows * nkb * 22];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(n_rows / 32).max(1);
    let units = n_rows / 32;
    let per = units.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per * nkb * 704).enumerate() {
            sc.spawn(move || {
                for (ui, unit) in chunk.chunks_mut(nkb * 704).enumerate() {
                    let u = ci * per + ui;
                    for kb in 0..nkb {
                        let rec = &mut unit[kb * 704..(kb + 1) * 704];
                        // 5-bit values of the 32 rows of this unit and block.
                        let mut u5 = [[0u8; 32]; 32];
                        for (row, v) in u5.iter_mut().enumerate() {
                            let o = (u * 32 + row) * row_bytes + kb * 22;
                            let qh = u32::from_le_bytes([src[o + 2], src[o + 3], src[o + 4], src[o + 5]]);
                            for (e, x) in v.iter_mut().enumerate() {
                                let lo = if e < 16 { src[o + 6 + e] & 0xF } else { src[o + 6 + e - 16] >> 4 };
                                *x = lo | (((qh >> e) & 1) as u8) << 4;
                            }
                        }
                        for lane in 0..32 {
                            let (g, q) = (lane / 4, lane % 4);
                            let mut h = [0u8; 4];
                            for t in 0..2 {
                                let (r0, r1) = (16 * t + g, 16 * t + g + 8);
                                let mut n = [[0u8; 4]; 2];
                                for b in 0..4 {
                                    let regs = [
                                        u5[r0][4 * q + b],
                                        u5[r1][4 * q + b],
                                        u5[r0][16 + 4 * q + b],
                                        u5[r1][16 + 4 * q + b],
                                    ];
                                    n[0][b] = (regs[0] & 0xF) | ((regs[1] & 0xF) << 4);
                                    n[1][b] = (regs[2] & 0xF) | ((regs[3] & 0xF) << 4);
                                    for (r, v) in regs.iter().enumerate() {
                                        h[b] |= (((v >> 4) & 1) ^ 1) << (4 * t + r);
                                    }
                                }
                                let o = t * 256 + lane * 8;
                                rec[o..o + 4].copy_from_slice(&n[0]);
                                rec[o + 4..o + 8].copy_from_slice(&n[1]);
                            }
                            rec[512 + lane * 4..512 + lane * 4 + 4].copy_from_slice(&h);
                        }
                        for t in 0..2 {
                            for g in 0..8 {
                                let so = |row: usize| (u * 32 + row) * row_bytes + kb * 22;
                                let o = 640 + t * 32 + g * 4;
                                rec[o..o + 2].copy_from_slice(&src[so(16 * t + g)..so(16 * t + g) + 2]);
                                rec[o + 2..o + 4].copy_from_slice(&src[so(16 * t + g + 8)..so(16 * t + g + 8) + 2]);
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// Exact `Q8_0` image of plain `Q5_0` rows (`(q5 - 16) * d` fits int8 with the same scale).
pub fn q5_to_q8(src: &[u8], n_rows: usize, n_in: usize) -> Vec<u8> {
    let nkb = n_in / 32;
    let mut out = Vec::with_capacity(n_rows * nkb * 34);
    for blk in src[..n_rows * nkb * 22].as_chunks::<22>().0 {
        out.extend_from_slice(&blk[..2]);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        for e in 0..32 {
            let lo = if e < 16 { blk[6 + e] & 0xF } else { blk[6 + e - 16] >> 4 };
            let v = (lo | (((qh >> e) & 1) as u8) << 4) as i32 - 16;
            out.push(v as i8 as u8);
        }
    }
    out
}

fn is_quant(t: GgmlType) -> bool {
    matches!(t, GgmlType::MXFP4 | GgmlType::Q8_0)
}

impl GroupedMoe {
    /// Resolve the kernels on `ctx` (a second handle on the common PTX module, which the driver
    /// serves from its JIT cache after [`Kernels::load`]).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(Ptx::from_src(KERNELS_PTX)).context("JIT-load common-ops PTX (grouped MoE)")?;
        let f = |n: &str| module.load_function(n).with_context(|| format!("kernel `{n}` missing from PTX"));
        let n_sm = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(80)
            .max(1) as u32;
        // The tensor-core fragment kernels live in the sm_80 artifact (Ampere+ only).
        let m80 = if ctx.compute_capability().map(|c| c.0).unwrap_or(0) >= 8 {
            ctx.load_module(Ptx::from_src(crate::ptx::KERNELS_PTX_SM80)).ok()
        } else {
            None
        };
        Ok(Self {
            prep: f("moe_mmvq_prep")?,
            up: UP_VARIANTS
                .iter()
                .map(|&(n, mx, g, lpr, rpl)| Ok((mx, g, lpr, 32 * lpr / rpl, f(n)?)))
                .collect::<Result<Vec<_>>>()?,
            down_mx: f("moe_mmvq_down_mx")?,
            down_q8: f("moe_mmvq_down_q8")?,
            align: f("moe_mmvq_align")?,
            up_q2k: f("moe_mmvq_up_q2k_gate").ok(),
            frag_up: m80.as_ref().and_then(|m| m.load_function("nemh_moe_up_f32").ok()),
            frag_down: m80.as_ref().and_then(|m| m.load_function("nemh_moe_down_f32").ok()),
            frag_fns: {
                let mut fns = HashMap::new();
                if let Some(m) = m80.as_ref() {
                    for kind in ["up", "down"] {
                        for sz in ["", "4", "8"] {
                            for q5 in ["", "5"] {
                                let name = format!("nemh_moe_{kind}{sz}{q5}_f32");
                                let f = m.load_function(&name).ok().and_then(|f| {
                                    if sz == "4" {
                                        frag4_attr(f)
                                    } else {
                                        Some(f)
                                    }
                                });
                                if let Some(f) = f {
                                    fns.insert(name, f);
                                }
                            }
                        }
                    }
                }
                fns
            },
            n_sm,
            scratch: Mutex::new(None),
        })
    }

    /// Whether the fragment-layout tensor-core kernels are present (sm_80+ PTX).
    fn ff(&self, kind: &str, sz: &str, q5: bool) -> Option<&CudaFunction> {
        self.frag_fns.get(&format!("nemh_moe_{kind}{sz}{}_f32", if q5 { "5" } else { "" }))
    }

    pub fn has_frag(&self) -> bool {
        self.frag_up.is_some() && self.frag_down.is_some()
    }

    /// The per-context instance for `stream` (loaded once per context, then shared).
    pub fn for_stream(stream: &Arc<CudaStream>) -> Result<Arc<Self>> {
        static REG: OnceLock<Mutex<HashMap<usize, Arc<GroupedMoe>>>> = OnceLock::new();
        let ctx = stream.context();
        let key = ctx.cu_ctx() as usize;
        let reg = REG.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(g) = reg.lock().unwrap().get(&key) {
            return Ok(g.clone());
        }
        let g = Arc::new(Self::load(ctx)?);
        reg.lock().unwrap().insert(key, g.clone());
        Ok(g)
    }

    /// `(kernel, registers/thread, CTAs/SM)` for the bench / diagnostics.
    pub fn info(&self) -> Vec<(&'static str, i32, u32)> {
        let one = |n: &'static str, f: &CudaFunction, thr: u32| {
            (n, f.num_regs().unwrap_or(-1), f.occupancy_max_active_blocks_per_multiprocessor(thr, 0, None).unwrap_or(0))
        };
        let mut v = vec![one("prep", &self.prep, 256)];
        for (i, (_, _, _, thr, f)) in self.up.iter().enumerate() {
            v.push(one(UP_VARIANTS[i].0, f, *thr));
        }
        v.push(one("moe_mmvq_down_mx", &self.down_mx, DOWN_THREADS));
        v.push(one("moe_mmvq_down_q8", &self.down_q8, DOWN_THREADS));
        v
    }

    /// Whether [`Self::forward`] serves this layer at `t_n` tokens (`t_n > 64` = prefill path).
    pub fn supports(shape: &MoeShape, has_gate: bool, t_n: usize) -> bool {
        (!shape.frag || frag_supported(shape, has_gate))
            && t_n >= 1
            && shape.n_in.is_multiple_of(32)
            && shape.n_ff.is_multiple_of(32)
            && shape.n_in > 0
            && shape.n_ff > 0
            && (1..=Kernels::MOE_ACTIVE_MAX_LOCAL).contains(&shape.exp_cnt)
            && (is_quant(shape.up_ty)
                || (shape.frag && shape.up_ty == GgmlType::Q5_0)
                || (shape.up_ty == GgmlType::Q2K && has_gate && shape.n_in.is_multiple_of(256)))
            && (is_quant(shape.down_ty) || (shape.frag && shape.down_ty == GgmlType::Q5_0))
            && (!has_gate || shape.gate_ty == shape.up_ty)
    }

    /// Up-kernel variant: the widest lane group (32/16/8 lanes per row) that tiles `n_in / 32`
    /// K-blocks without idle lanes (gated layers always use 32).
    fn up_variant(&self, mx: bool, gate: bool, n_in: u32) -> (&CudaFunction, u32) {
        let nblk = n_in / 32;
        let want = if gate || nblk.is_multiple_of(32) || nblk >= 96 {
            32
        } else if nblk.is_multiple_of(16) || nblk >= 48 {
            16
        } else {
            8
        };
        let v = self
            .up
            .iter()
            .find(|(m, g, l, _, _)| *m == mx && *g == gate && *l == want)
            .or_else(|| self.up.iter().find(|(m, g, _, _, _)| *m == mx && *g == gate))
            .expect("up variant table covers every (mxfp4, gated) pair");
        (&v.4, v.3)
    }

    /// Routed experts for `t_n <= 64` tokens: `out[t, 0..n_in] += sum_k top_w[t,k] · FFN_{e(t,k)}(z[t])`
    /// over the pairs routed to local experts (`out` must be zeroed or hold a partial sum).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        z: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        top_w: &CudaSlice<f32>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        down_ptrs: &CudaSlice<u64>,
        shape: &MoeShape,
        t_n: usize,
        bufs: MoeBufs<'_>,
    ) -> Result<()> {
        self.forward_stages(stream, out, z, top_ids, top_w, up_ptrs, gate_ptrs, down_ptrs, shape, t_n, bufs, 3)
    }

    /// [`Self::forward`] stopping after `stages` launches (bench hook: 1 = prep, 2 = + up).
    /// `t_n > 64` runs [`Self::forward_prefill`] (own scratch; `bufs` unused, `stages` ignored).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_stages(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        z: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        top_w: &CudaSlice<f32>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        down_ptrs: &CudaSlice<u64>,
        shape: &MoeShape,
        t_n: usize,
        bufs: MoeBufs<'_>,
        stages: u32,
    ) -> Result<()> {
        if t_n > MAX_TOKENS {
            return self.forward_prefill_stages(
                stream, out, z, top_ids, top_w, up_ptrs, gate_ptrs, down_ptrs, shape, t_n, stages,
            );
        }
        anyhow::ensure!(
            Self::supports(shape, gate_ptrs.is_some(), t_n),
            "grouped MoE: unsupported shape {shape:?} t_n {t_n}"
        );
        let n_pairs = (t_n as u32) * shape.top_k;
        if n_pairs == 0 {
            return Ok(());
        }
        let st = stream;
        let ptrs = Ptrs {
            out: dptr(out, st),
            z: dptr(z, st),
            top_ids: dptr(top_ids, st),
            top_w: dptr(top_w, st),
            up: dptr(up_ptrs, st),
            gate: gate_ptrs.map_or(0, |g| dptr(g, st)),
            down: dptr(down_ptrs, st),
            z_act: dptr(&*bufs.z_act, st),
            inter_act: dptr(&*bufs.inter_act, st),
            counts: dptr(&*bufs.exp_counts, st),
            pairs: dptr(&*bufs.exp_pairs, st),
            offs: 0,
            active: dptr(&*bufs.active, st),
            n_active: dptr(&*bufs.n_active, st),
        };
        // 1. Quantize z + group pairs by local expert (64-slot buckets).
        self.launch_prep(st, &ptrs, (t_n as u32) * shape.n_in / 32, n_pairs, shape.exp_start, shape.exp_cnt)?;
        if stages < 2 {
            return Ok(());
        }
        // 2. Up (+gate) + activation + ActQ8 quantization of the intermediate.
        self.launch_up(st, &ptrs, shape, n_pairs)?;
        if stages < 3 {
            return Ok(());
        }
        // 3. Down + routed-weight multiply + per-token sum.
        self.launch_down(st, &ptrs, shape, n_pairs)
    }

    /// Dense projection `out[m, n_out] = x[m, n_in] . W^T` (`m <= 64`) on the fragment kernels: the weight
    /// is one "expert" (`w_ptr` = a one-entry device pointer table), every token one pair (`zero_ids`: `>= 64`
    /// zeros, `ones_w`: `>= 64` ones), K split across CTAs. `out` is zeroed here. `bufs.z_act` must hold
    /// `m * n_in / 32 * 40` bytes. `ty`: `Q8_0` or native `Q5_0` fragment layout.
    #[allow(clippy::too_many_arguments)]
    pub fn dense(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w_ptr: &CudaSlice<u64>,
        zero_ids: &CudaSlice<u32>,
        ones_w: &CudaSlice<f32>,
        n_out: u32,
        n_in: u32,
        ty: GgmlType,
        m: usize,
        bufs: MoeBufs<'_>,
    ) -> Result<()> {
        anyhow::ensure!((1..=MAX_TOKENS).contains(&m) && n_out % 32 == 0 && n_in % 32 == 0, "dense frag: bad shape");
        let shape = MoeShape {
            exp_start: 0,
            exp_cnt: 1,
            n_exp_total: 1,
            top_k: 1,
            n_in: n_out,
            n_ff: n_in,
            up_ty: ty,
            gate_ty: ty,
            down_ty: ty,
            act_kind: 2,
            clamp: 0.0,
            frag: true,
        };
        let st = stream;
        stream.memset_zeros(&mut out.slice_mut(0..m * n_out as usize))?;
        let ptrs = Ptrs {
            out: dptr(out, st),
            z: dptr(x, st),
            top_ids: dptr(zero_ids, st),
            top_w: dptr(ones_w, st),
            up: 0,
            gate: 0,
            down: dptr(w_ptr, st),
            z_act: dptr(&*bufs.z_act, st),
            inter_act: dptr(&*bufs.z_act, st),
            counts: dptr(&*bufs.exp_counts, st),
            pairs: dptr(&*bufs.exp_pairs, st),
            offs: 0,
            active: dptr(&*bufs.active, st),
            n_active: dptr(&*bufs.n_active, st),
        };
        self.launch_prep(st, &ptrs, (m as u32) * n_in / 32, m as u32, 0, 1)?;
        self.launch_down(st, &ptrs, &shape, m as u32)
    }

    /// Prefill (`t_n > 64`): per `<= PREFILL_SLICE`-token slice, quantize z, expert-sort the
    /// pairs (`moe_mmvq_align`, vLLM `moe_align_block_size`), then the same grouped up / down
    /// kernels walking each expert's sorted pair list `TP` tokens per weight pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        z: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        top_w: &CudaSlice<f32>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        down_ptrs: &CudaSlice<u64>,
        shape: &MoeShape,
        t_n: usize,
    ) -> Result<()> {
        self.forward_prefill_stages(stream, out, z, top_ids, top_w, up_ptrs, gate_ptrs, down_ptrs, shape, t_n, 3)
    }

    /// [`Self::forward_prefill`] stopping after `stages` launches per slice (bench hook).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_stages(
        &self,
        stream: &Arc<CudaStream>,
        out: &mut CudaSlice<f32>,
        z: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        top_w: &CudaSlice<f32>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        down_ptrs: &CudaSlice<u64>,
        shape: &MoeShape,
        t_n: usize,
        stages: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            Self::supports(shape, gate_ptrs.is_some(), 1),
            "grouped MoE prefill: unsupported shape {shape:?}"
        );
        anyhow::ensure!(
            out.len() >= t_n * shape.n_in as usize
                && z.len() >= t_n * shape.n_in as usize
                && top_ids.len() >= t_n * shape.top_k as usize
                && top_w.len() >= t_n * shape.top_k as usize,
            "grouped MoE prefill: buffers shorter than t_n {t_n}"
        );
        let tk = shape.top_k as usize;
        let (ni, nf) = (shape.n_in as usize, shape.n_ff as usize);
        let sl = t_n.min(PREFILL_SLICE);
        let mut guard = self.scratch.lock().unwrap();
        let fits = guard.as_ref().is_some_and(|s| s.tokens >= sl && s.top_k >= tk && s.n_in >= ni && s.n_ff >= nf);
        if !fits {
            *guard = None; // free before allocating the larger set
            let tokens = sl.next_power_of_two().min(PREFILL_SLICE).max(sl);
            *guard = Some(PrefillScratch {
                tokens,
                top_k: tk,
                n_in: ni,
                n_ff: nf,
                z_act: stream.alloc_zeros::<u8>(tokens * ni / 32 * 40)?,
                counts: stream.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
                offs: stream.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
                sorted: stream.alloc_zeros::<u32>(tokens * tk)?,
                active: stream.alloc_zeros::<u32>(Kernels::MOE_ACTIVE_MAX_LOCAL as usize)?,
                n_active: stream.alloc_zeros::<u32>(1)?,
                inter_act: stream.alloc_zeros::<u8>(tokens * tk * nf / 32 * 40)?,
            });
        }
        let sc = guard.as_mut().unwrap();
        let st = stream;
        let base = Ptrs {
            out: dptr(out, st),
            z: dptr(z, st),
            top_ids: dptr(top_ids, st),
            top_w: dptr(top_w, st),
            up: dptr(up_ptrs, st),
            gate: gate_ptrs.map_or(0, |g| dptr(g, st)),
            down: dptr(down_ptrs, st),
            z_act: dptr(&sc.z_act, st),
            inter_act: dptr(&sc.inter_act, st),
            counts: dptr(&sc.counts, st),
            pairs: dptr(&sc.sorted, st),
            offs: dptr(&sc.offs, st),
            active: dptr(&sc.active, st),
            n_active: dptr(&sc.n_active, st),
        };
        let mut t0 = 0usize;
        while t0 < t_n {
            let cnt = (t_n - t0).min(PREFILL_SLICE);
            let n_pairs = (cnt * tk) as u32;
            let p = Ptrs {
                out: base.out + (t0 * ni * 4) as u64,
                z: base.z + (t0 * ni * 4) as u64,
                top_ids: base.top_ids + (t0 * tk * 4) as u64,
                top_w: base.top_w + (t0 * tk * 4) as u64,
                ..base
            };
            // Quantize only (`n_pairs = exp_count = 0`: CTA 0 touches no grouping state but
            // `n_active`, which the align kernel rewrites next).
            self.launch_prep(st, &p, (cnt * ni / 32) as u32, 0, 0, 0)?;
            {
                let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
                let mut lb = st.launch_builder(&self.align);
                lb.arg(&p.counts)
                    .arg(&p.offs)
                    .arg(&p.pairs)
                    .arg(&p.active)
                    .arg(&p.n_active)
                    .arg(&p.top_ids)
                    .arg(&n_pairs)
                    .arg(&shape.exp_start)
                    .arg(&shape.exp_cnt);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
                unsafe { lb.launch(cfg) }?;
            }
            if stages >= 2 {
                self.launch_up(st, &p, shape, n_pairs)?;
            }
            if stages >= 3 {
                self.launch_down(st, &p, shape, n_pairs)?;
            }
            t0 += cnt;
        }
        Ok(())
    }

    fn launch_prep(
        &self,
        st: &Arc<CudaStream>,
        p: &Ptrs,
        z_blocks: u32,
        n_pairs: u32,
        exp_start: u32,
        exp_cnt: u32,
    ) -> Result<()> {
        let cfg =
            LaunchConfig { grid_dim: (1 + z_blocks.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = st.launch_builder(&self.prep);
        lb.arg(&p.z_act)
            .arg(&p.z)
            .arg(&z_blocks)
            .arg(&p.counts)
            .arg(&p.pairs)
            .arg(&p.active)
            .arg(&p.n_active)
            .arg(&p.top_ids)
            .arg(&n_pairs)
            .arg(&exp_start)
            .arg(&exp_cnt);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch_up(&self, st: &Arc<CudaStream>, p: &Ptrs, shape: &MoeShape, n_pairs: u32) -> Result<()> {
        // Expert rows of the grid: no more than pairs or local experts (the rest exit at once).
        let rows_y = n_pairs.min(shape.exp_cnt).max(1);
        if shape.frag {
            let q5 = shape.up_ty == GgmlType::Q5_0;
            let cfg = LaunchConfig {
                grid_dim: (1, rows_y, (shape.n_ff / 32).div_ceil(4)),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let big = n_pairs as usize > 16 * shape.exp_cnt as usize
                && self.ff("up", "4", q5).is_some()
                && frag_smem4(shape.n_in) <= 99_000;
            let (f, smem) =
                if big { (self.ff("up", "4", q5), frag_smem4(shape.n_in) as u32) } else { (self.ff("up", "", q5), 0) };
            let pf = pf_min() > 0
                && (shape.n_in / 32) % 2 == 0
                && n_pairs / shape.exp_cnt.max(1) >= pf_min()
                && self.ff("up", "8", q5).is_some();
            let (f, smem) = if pf { (self.ff("up", "8", q5), PF_SMEM) } else { (f, smem) };
            let big = big || pf;
            let cfg = LaunchConfig {
                shared_mem_bytes: smem,
                grid_dim: (
                    frag_chunk_ctas(n_pairs, shape.exp_cnt, big, if pf { 64 } else { 32 }),
                    cfg.grid_dim.1,
                    cfg.grid_dim.2,
                ),
                ..cfg
            };
            let mut lb = st.launch_builder(f.context("fragment MoE kernels need the sm_80 PTX")?);
            lb.arg(&p.inter_act)
                .arg(&p.z_act)
                .arg(&p.up)
                .arg(&p.counts)
                .arg(&p.pairs)
                .arg(&p.offs)
                .arg(&p.active)
                .arg(&p.n_active)
                .arg(&shape.top_k)
                .arg(&shape.n_in)
                .arg(&shape.n_ff)
                .arg(&shape.clamp);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        if shape.up_ty == GgmlType::Q2K {
            let f = self.up_q2k.as_ref().context("moe_mmvq_up_q2k_gate missing from the PTX")?;
            let cfg =
                LaunchConfig { grid_dim: (shape.n_ff / 32, rows_y, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
            let mut lb = st.launch_builder(f);
            lb.arg(&p.inter_act)
                .arg(&p.z_act)
                .arg(&p.up)
                .arg(&p.gate)
                .arg(&p.counts)
                .arg(&p.pairs)
                .arg(&p.offs)
                .arg(&p.active)
                .arg(&p.n_active)
                .arg(&shape.top_k)
                .arg(&shape.n_in)
                .arg(&shape.n_ff)
                .arg(&shape.act_kind)
                .arg(&shape.clamp);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let mx = shape.up_ty == GgmlType::MXFP4;
        let (func, threads) = self.up_variant(mx, p.gate != 0, shape.n_in);
        let cfg =
            LaunchConfig { grid_dim: (shape.n_ff / 32, rows_y, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut lb = st.launch_builder(func);
        lb.arg(&p.inter_act)
            .arg(&p.z_act)
            .arg(&p.up)
            .arg(&p.gate)
            .arg(&p.counts)
            .arg(&p.pairs)
            .arg(&p.offs)
            .arg(&p.active)
            .arg(&p.n_active)
            .arg(&shape.top_k)
            .arg(&shape.n_in)
            .arg(&shape.n_ff)
            .arg(&shape.act_kind)
            .arg(&shape.clamp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch_down(&self, st: &Arc<CudaStream>, p: &Ptrs, shape: &MoeShape, n_pairs: u32) -> Result<()> {
        let rows_y = n_pairs.min(shape.exp_cnt).max(1);
        if shape.frag {
            let q5 = shape.down_ty == GgmlType::Q5_0;
            // Dense projection (one "expert", one pair per token): split K across CTAs so the grid fills the GPU.
            let dense = shape.exp_cnt == 1;
            let nkb = shape.n_ff / 32;
            let tiles = (shape.n_in / 32).div_ceil(4);
            let big_want = n_pairs as usize > 16 * shape.exp_cnt as usize && self.ff("down", "4", q5).is_some();
            let mut ks = if dense { (3 * self.n_sm).div_ceil(tiles).clamp(1, (nkb / 4).max(1)) } else { 1 };
            if dense {
                while ks < nkb
                    && if big_want {
                        frag_smem4(nkb.div_ceil(ks) * 32) > 99_000
                    } else {
                        frag_smem(nkb.div_ceil(ks) * 32) > 49152
                    }
                {
                    ks += 1;
                }
            }
            let kloc = nkb.div_ceil(ks) * 32;
            let cfg = LaunchConfig { grid_dim: (1, rows_y, tiles * ks), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let big = big_want && frag_smem4(kloc) <= 99_000;
            let (f, smem) =
                if big { (self.ff("down", "4", q5), frag_smem4(kloc) as u32) } else { (self.ff("down", "", q5), 0) };
            let pf = !dense
                && pf_min() > 0
                && (shape.n_ff / 32) % 2 == 0
                && n_pairs / shape.exp_cnt.max(1) >= pf_min()
                && self.ff("down", "8", q5).is_some();
            let (f, smem) = if pf { (self.ff("down", "8", q5), PF_SMEM) } else { (f, smem) };
            let big = big || pf;
            let cfg = LaunchConfig {
                shared_mem_bytes: smem,
                grid_dim: (
                    frag_chunk_ctas(n_pairs, shape.exp_cnt, big, if pf { 64 } else { 32 }),
                    cfg.grid_dim.1,
                    cfg.grid_dim.2,
                ),
                ..cfg
            };
            let mut lb = st.launch_builder(f.context("fragment MoE kernels need the sm_80 PTX")?);
            lb.arg(&p.out)
                .arg(&p.inter_act)
                .arg(&p.down)
                .arg(&p.counts)
                .arg(&p.pairs)
                .arg(&p.offs)
                .arg(&p.top_w)
                .arg(&p.active)
                .arg(&p.n_active)
                .arg(&shape.top_k)
                .arg(&shape.n_ff)
                .arg(&shape.n_in);
            if !pf {
                lb.arg(&ks);
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let func = if shape.down_ty == GgmlType::MXFP4 { &self.down_mx } else { &self.down_q8 };
        // Split K when few experts are active so the grid still fills the GPU.
        let tiles = shape.n_in.div_ceil(32);
        let nchunks = (shape.n_ff / 32).div_ceil(32).max(1);
        let total = shape.n_exp_total.max(shape.exp_cnt).max(1);
        let est_active = ((n_pairs as u64 * shape.exp_cnt as u64).div_ceil(total as u64) as u32).clamp(1, rows_y);
        let ks = (2 * self.n_sm).div_ceil(tiles * est_active).clamp(1, nchunks);
        let cfg = LaunchConfig { grid_dim: (tiles, rows_y, ks), block_dim: (DOWN_THREADS, 1, 1), shared_mem_bytes: 0 };
        let mut lb = st.launch_builder(func);
        lb.arg(&p.out)
            .arg(&p.inter_act)
            .arg(&p.down)
            .arg(&p.counts)
            .arg(&p.pairs)
            .arg(&p.offs)
            .arg(&p.top_w)
            .arg(&p.active)
            .arg(&p.n_active)
            .arg(&shape.top_k)
            .arg(&shape.n_ff)
            .arg(&shape.n_in);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch for MoE routing/GEMV
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// Raw device addresses of one call's buffers (`gate` / `offs` = 0 when absent). All launches
/// go to the one stream that owns every buffer, so cudarc's cross-stream tracking is not needed.
#[derive(Clone, Copy)]
struct Ptrs {
    out: u64,
    z: u64,
    top_ids: u64,
    top_w: u64,
    up: u64,
    gate: u64,
    down: u64,
    z_act: u64,
    inter_act: u64,
    counts: u64,
    pairs: u64,
    offs: u64,
    active: u64,
    n_active: u64,
}

fn dptr<T>(s: &CudaSlice<T>, st: &Arc<CudaStream>) -> u64 {
    s.device_ptr(st).0
}

/// Prefill slice length (tokens): bounds the pair-indexed `ActQ8` intermediate
/// (Flash shard: 1024 x 10 pairs x 7168 / 32 x 40 B = 92 MB).
const PREFILL_SLICE: usize = 1024;

/// Scratch owned by [`GroupedMoe::forward_prefill`].
struct PrefillScratch {
    tokens: usize,
    top_k: usize,
    n_in: usize,
    n_ff: usize,
    z_act: CudaSlice<u8>,
    counts: CudaSlice<u32>,
    offs: CudaSlice<u32>,
    sorted: CudaSlice<u32>,
    active: CudaSlice<u32>,
    n_active: CudaSlice<u32>,
    inter_act: CudaSlice<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    fn rand_weights(rng: &mut Lcg, rows: usize, n_in: usize, ty: GgmlType) -> Vec<u8> {
        let bb = if ty == GgmlType::MXFP4 { 17 } else { 34 };
        let mut v = vec![0u8; rows * (n_in / 32) * bb];
        for blk in v.chunks_mut(bb) {
            if ty == GgmlType::MXFP4 {
                blk[0] = 120 + (rng.next() % 4) as u8;
                for b in &mut blk[1..] {
                    *b = rng.next() as u8;
                }
            } else {
                let d = half::f16::from_f32(0.002 + 0.004 * rng.f().abs()).to_bits();
                blk[..2].copy_from_slice(&d.to_le_bytes());
                for b in &mut blk[2..] {
                    *b = ((rng.next() % 255) as i32 - 127) as i8 as u8;
                }
            }
        }
        v
    }

    /// Grouped prep/up/down vs the per-pair `moe_sharded_*` kernels on random weights/routing,
    /// across lane-group variants (n_in 256 / 512 / 1024), MXFP4 / Q8_0, gated SiLU / sqrelu,
    /// and batch sizes 1..64.
    #[test]
    fn grouped_moe_matches_sharded() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip grouped_moe_matches_sharded: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        let mut rng = Lcg(0x5eed);
        let (n_exp, exp_start, exp_cnt, top_k) = (32usize, 8usize, 16usize, 4usize);
        let cases: [(usize, usize, GgmlType, bool); 6] = [
            (256, 160, GgmlType::MXFP4, false),
            (512, 256, GgmlType::MXFP4, false),
            (1024, 96, GgmlType::MXFP4, false),
            (512, 160, GgmlType::Q8_0, false),
            (256, 128, GgmlType::MXFP4, true),
            (1024, 64, GgmlType::Q8_0, true),
        ];
        for &(n_in, n_ff, ty, gated) in &cases {
            let mut keep = Vec::new();
            let mut ptrs = |rows: usize, cols: usize, rng: &mut Lcg| -> Result<CudaSlice<u64>> {
                let mut p = Vec::new();
                for _ in 0..exp_cnt {
                    let b = s.clone_htod(&rand_weights(rng, rows, cols, ty))?;
                    p.push(b.device_ptr(&s).0);
                    keep.push(b);
                }
                Ok(s.clone_htod(&p)?)
            };
            let up = ptrs(n_ff, n_in, &mut rng)?;
            let gate = if gated { Some(ptrs(n_ff, n_in, &mut rng)?) } else { None };
            let down = ptrs(n_in, n_ff, &mut rng)?;
            let act_kind = if gated { 0 } else { 2 };
            let shape = MoeShape {
                exp_start: exp_start as u32,
                exp_cnt: exp_cnt as u32,
                n_exp_total: n_exp as u32,
                top_k: top_k as u32,
                n_in: n_in as u32,
                n_ff: n_ff as u32,
                up_ty: ty,
                gate_ty: ty,
                down_ty: ty,
                act_kind,
                clamp: 16.0,
                frag: false,
            };
            for &t_n in &[1usize, 5, 33, 64, 300] {
                let mut ids = Vec::new();
                for _ in 0..t_n {
                    let mut picked: Vec<u32> = Vec::new();
                    while picked.len() < top_k {
                        // Bias toward local experts so most pairs do work.
                        let e = if rng.next().is_multiple_of(4) {
                            rng.next() % n_exp as u32
                        } else {
                            (exp_start as u32) + rng.next() % exp_cnt as u32
                        };
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    ids.extend_from_slice(&picked);
                }
                let ws: Vec<f32> = (0..t_n * top_k).map(|_| 0.2 + 0.5 * rng.f().abs()).collect();
                let z: Vec<f32> = (0..t_n * n_in).map(|_| rng.f()).collect();
                let ids_d = s.clone_htod(&ids)?;
                let w_d = s.clone_htod(&ws)?;
                let z_d = s.clone_htod(&z)?;
                let pairs = t_n * top_k;
                let mut z_act = s.alloc_zeros::<u8>(t_n * n_in / 32 * 40)?;
                let mut inter = s.alloc_zeros::<f32>(pairs * n_ff)?;
                let mut inter_act = s.alloc_zeros::<u8>(pairs * n_ff / 32 * 40)?;
                // Reference: per-pair sharded kernels.
                let mut want = s.alloc_zeros::<f32>(t_n * n_in)?;
                k.quantize_act_q8(&mut z_act, &z_d, (t_n * n_in / 32) as u32)?;
                k.moe_sharded_up_act(
                    &mut inter,
                    &z_d,
                    Some(&z_act),
                    &up,
                    gate.as_ref(),
                    &ids_d,
                    exp_start as u32,
                    exp_cnt as u32,
                    t_n as u32,
                    top_k as u32,
                    n_in as u32,
                    n_ff as u32,
                    ty,
                    ty,
                    act_kind,
                    16.0,
                )?;
                k.moe_quantize_inter_q8(
                    &mut inter_act,
                    &inter,
                    &ids_d,
                    exp_start as u32,
                    exp_cnt as u32,
                    pairs as u32,
                    n_ff as u32,
                )?;
                k.moe_sharded_down_accum(
                    &mut want,
                    &inter,
                    Some(&inter_act),
                    &down,
                    &ids_d,
                    &w_d,
                    exp_start as u32,
                    exp_cnt as u32,
                    t_n as u32,
                    top_k as u32,
                    n_ff as u32,
                    n_in as u32,
                    ty,
                )?;
                let want = s.clone_dtoh(&want)?;
                // Grouped path.
                let mut got = s.alloc_zeros::<f32>(t_n * n_in)?;
                let mut exp_counts = s.alloc_zeros::<u32>(exp_cnt)?;
                let mut exp_pairs = s.alloc_zeros::<u32>(exp_cnt * 64)?;
                let mut active = s.alloc_zeros::<u32>(exp_cnt)?;
                let mut n_active = s.alloc_zeros::<u32>(1)?;
                let mut inter_act2 = s.alloc_zeros::<u8>(pairs * n_ff / 32 * 40)?;
                gm.forward(
                    &s,
                    &mut got,
                    &z_d,
                    &ids_d,
                    &w_d,
                    &up,
                    gate.as_ref(),
                    &down,
                    &shape,
                    t_n,
                    MoeBufs {
                        z_act: &mut z_act,
                        exp_counts: &mut exp_counts,
                        exp_pairs: &mut exp_pairs,
                        active: &mut active,
                        n_active: &mut n_active,
                        inter_act: &mut inter_act2,
                    },
                )?;
                let got = s.clone_dtoh(&got)?;
                let mag = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(
                    mag > 0.0 && got.iter().all(|v| v.is_finite()),
                    "n_in {n_in} ty {ty:?} t_n {t_n}: degenerate output"
                );
                assert!(
                    diff <= 5e-3 * mag,
                    "grouped MoE n_in {n_in} n_ff {n_ff} {ty:?} gated {gated} t_n {t_n}: max diff {diff} vs mag {mag}"
                );
                eprintln!(
                    "grouped MoE n_in {n_in} n_ff {n_ff} {ty:?} gated {gated} t_n {t_n}: rel diff {:.2e}",
                    diff / mag
                );
            }
        }
        Ok(())
    }

    /// Achieved bandwidth of the grouped decode kernels at the Nemotron-H shape (2688 -> 1856 sqrelu,
    /// 128 experts, top-6, Q8_0 or MXFP4): `cargo test --release -p tllm-cuda --lib bench_nemotron_moe -- --ignored --nocapture`.
    #[test]
    #[ignore = "GPU micro-benchmark"]
    fn bench_nemotron_moe() -> Result<()> {
        if !crate::driver_present() {
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        let (n_in, n_ff, n_exp, top_k) = (2688usize, 1856usize, 128usize, 6usize);
        let ty = if std::env::var("BENCH_TY").is_ok_and(|v| v == "mxfp4") { GgmlType::MXFP4 } else { GgmlType::Q8_0 };
        let mut rng = Lcg(7);
        let mut keep = Vec::new();
        let mut mk = |rows: usize, cols: usize, rng: &mut Lcg| -> Result<(CudaSlice<u64>, CudaSlice<u64>, usize)> {
            let bb = if ty == GgmlType::MXFP4 { 17 } else { 34 };
            let per = rows * (cols / 32) * bb;
            let mut blob = vec![0u8; per];
            for (i, b) in blob.iter_mut().enumerate() {
                *b = (rng.next() >> 3) as u8 ^ (i as u8);
            }
            // Keep scales sane: Q8_0 f16 scale / MXFP4 e8m0 at the block start.
            for blk in blob.chunks_mut(bb) {
                if ty == GgmlType::MXFP4 {
                    blk[0] = 120;
                } else {
                    blk[..2].copy_from_slice(&half::f16::from_f32(0.003).to_bits().to_le_bytes());
                }
            }
            let mut p = Vec::new();
            let mut pf = Vec::new();
            let fragged = if ty == GgmlType::Q8_0 { repack_q8_frag(&blob, rows, cols) } else { Vec::new() };
            let share = std::env::var("BENCH_SHARE").is_ok();
            for e in 0..n_exp {
                if share && e > 0 {
                    p.push(p[0]);
                    if !fragged.is_empty() {
                        pf.push(pf[0]);
                    }
                    continue;
                }
                let b = s.clone_htod(&blob)?;
                p.push(b.device_ptr(&s).0);
                keep.push(b);
                if !fragged.is_empty() {
                    let bf = s.clone_htod(&fragged)?;
                    pf.push(bf.device_ptr(&s).0);
                    keep.push(bf);
                }
            }
            let pf_d = if pf.is_empty() { s.clone_htod(&p)? } else { s.clone_htod(&pf)? };
            Ok((s.clone_htod(&p)?, pf_d, per))
        };
        let (up, up_f, up_b) = mk(n_ff, n_in, &mut rng)?;
        let (down, down_f, down_b) = mk(n_in, n_ff, &mut rng)?;
        let shape = MoeShape {
            exp_start: 0,
            exp_cnt: n_exp as u32,
            n_exp_total: n_exp as u32,
            top_k: top_k as u32,
            n_in: n_in as u32,
            n_ff: n_ff as u32,
            up_ty: ty,
            gate_ty: ty,
            down_ty: ty,
            act_kind: 2,
            clamp: 0.0,
            frag: false,
        };
        let mut shape_f = shape;
        shape_f.frag = ty == GgmlType::Q8_0;
        for (n, f) in [
            ("up8", gm.ff("up", "8", false)),
            ("down8", gm.ff("down", "8", false)),
            ("up45", gm.ff("up", "4", true)),
            ("up85", gm.ff("up", "8", true)),
            ("up5", gm.ff("up", "", true)),
            ("down5", gm.ff("down", "", true)),
        ] {
            if let Some(f) = f {
                eprintln!(
                    "{n}: regs {:?} local {:?} occ {:?}",
                    f.num_regs(),
                    f.local_size_bytes(),
                    f.occupancy_max_active_blocks_per_multiprocessor(128, PF_SMEM as usize, None)
                );
            }
        }
        let pool: usize = std::env::var("BENCH_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(n_exp);
        for &t_n in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048, 4096] {
            let mut ids = Vec::new();
            for _ in 0..t_n {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < top_k {
                    let e = rng.next() % pool.min(n_exp) as u32;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend_from_slice(&picked);
            }
            let touched = {
                let mut v = ids.clone();
                v.sort_unstable();
                v.dedup();
                v.len()
            };
            let ws: Vec<f32> = (0..t_n * top_k).map(|_| 0.3).collect();
            let z: Vec<f32> = (0..t_n * n_in).map(|_| rng.f()).collect();
            let (ids_d, w_d, z_d) = (s.clone_htod(&ids)?, s.clone_htod(&ws)?, s.clone_htod(&z)?);
            let mut out = s.alloc_zeros::<f32>(t_n * n_in)?;
            let mut z_act = s.alloc_zeros::<u8>(64 * n_in / 32 * 40)?;
            let mut counts = s.alloc_zeros::<u32>(1024)?;
            let mut pairs = s.alloc_zeros::<u32>(1024 * 64)?;
            let mut active = s.alloc_zeros::<u32>(1024)?;
            let mut n_active = s.alloc_zeros::<u32>(1)?;
            let mut inter_act = s.alloc_zeros::<u8>(64 * top_k * n_ff / 32 * 40)?;
            let mut time = |stages: u32, fragged: bool| -> Result<f64> {
                let mut run = |out: &mut CudaSlice<f32>| -> Result<()> {
                    gm.forward_stages(
                        &s,
                        out,
                        &z_d,
                        &ids_d,
                        &w_d,
                        if fragged { &up_f } else { &up },
                        None,
                        if fragged { &down_f } else { &down },
                        if fragged { &shape_f } else { &shape },
                        t_n,
                        MoeBufs {
                            z_act: &mut z_act,
                            exp_counts: &mut counts,
                            exp_pairs: &mut pairs,
                            active: &mut active,
                            n_active: &mut n_active,
                            inter_act: &mut inter_act,
                        },
                        stages,
                    )
                };
                for _ in 0..5 {
                    run(&mut out)?;
                }
                s.synchronize()?;
                let t0 = std::time::Instant::now();
                let n = 40;
                for _ in 0..n {
                    run(&mut out)?;
                }
                s.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3 / n as f64)
            };
            if ty == GgmlType::Q8_0 {
                let mut out2 = s.alloc_zeros::<f32>(t_n * n_in)?;
                let tm = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
                    for _ in 0..5 {
                        f()?;
                    }
                    s.synchronize()?;
                    let t0 = std::time::Instant::now();
                    for _ in 0..40 {
                        f()?;
                    }
                    s.synchronize()?;
                    Ok(t0.elapsed().as_secs_f64() * 1e3 / 40.0)
                };
                let ms = tm(&mut || {
                    k.moe_prefill_w8a8(
                        &mut out2,
                        &z_d,
                        &ids_d,
                        &w_d,
                        &up,
                        None,
                        &down,
                        0,
                        n_exp as u32,
                        t_n,
                        top_k,
                        n_in,
                        n_ff,
                        (ty, ty, ty),
                        2,
                        0.0,
                    )
                })?;
                eprintln!(
                    "    w8a8 tiled: {ms:.3} ms {:.0} GB/s",
                    touched as f64 * (up_b + down_b) as f64 / (ms * 1e-3) / 1e9
                );
            }
            if ty == GgmlType::Q8_0 && t_n > 64 {
                let (f1, f2, f3) = (time(1, true)?, time(2, true)?, time(3, true)?);
                eprintln!(
                    "t_n {t_n} (prefill) frag: prep+align {f1:.3} up {:.3} down {:.3} total {f3:.3} ms",
                    f2 - f1,
                    f3 - f2
                );
                continue;
            }
            if ty == GgmlType::Q8_0 {
                let (f1, f2, f3) = (time(1, true)?, time(2, true)?, time(3, true)?);
                let g = |bytes: usize, ms: f64| bytes as f64 / (ms * 1e-3) / 1e9;
                eprintln!(
                    "    frag: up {:.3} ms {:.0} GB/s | down {:.3} ms {:.0} GB/s | total {f3:.3} ms {:.0} GB/s",
                    f2 - f1,
                    g(touched * up_b, f2 - f1),
                    f3 - f2,
                    g(touched * down_b, f3 - f2),
                    g(touched * (up_b + down_b), f3)
                );
            }
            let (t1, t2, t3) = (time(1, false)?, time(2, false)?, time(3, false)?);
            let (tu, td) = (t2 - t1, t3 - t2);
            let gb = |bytes: usize, ms: f64| bytes as f64 / (ms * 1e-3) / 1e9;
            eprintln!(
                "t_n {t_n:3} touched {touched:3}: prep {t1:.3} ms | up {tu:.3} ms {:.0} GB/s | down {td:.3} ms {:.0} GB/s | total {t3:.3} ms {:.0} GB/s",
                gb(touched * up_b, tu),
                gb(touched * down_b, td),
                gb(touched * (up_b + down_b), t3),
            );
        }
        Ok(())
    }

    /// Native `Q5_0` fragment kernels vs the `Q8_0` fragment kernels on the exact `Q8_0` image of the same
    /// random `Q5_0` weights (identical integer dots and scales), incl. a mixed up-`Q5_0` / down-`Q8_0` layer.
    #[test]
    fn frag_q5_matches_q8_frag() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip frag_q5_matches_q8_frag: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        if gm.ff("up", "", true).is_none() {
            eprintln!("skip frag_q5_matches_q8_frag: no sm_80 kernels");
            return Ok(());
        }
        let mut rng = Lcg(0x5a5a);
        let (n_in, n_ff, n_exp, top_k) = (544usize, 288usize, 24usize, 4usize);
        let mut keep = Vec::new();
        // (q8 frag ptrs, q5 frag ptrs)
        let mut banks = |rows: usize, cols: usize, rng: &mut Lcg| -> Result<(CudaSlice<u64>, CudaSlice<u64>)> {
            let (mut p8, mut p5) = (Vec::new(), Vec::new());
            for _ in 0..n_exp {
                let mut w = vec![0u8; rows * (cols / 32) * 22];
                for blk in w.chunks_mut(22) {
                    let d = half::f16::from_f32(0.002 + 0.004 * rng.f().abs()).to_bits();
                    blk[..2].copy_from_slice(&d.to_le_bytes());
                    for b in &mut blk[2..] {
                        *b = rng.next() as u8;
                    }
                }
                let f8 = repack_q8_frag(&q5_to_q8(&w, rows, cols), rows, cols);
                let f5 = repack_q5_frag(&w, rows, cols);
                let (b8, b5) = (s.clone_htod(&f8)?, s.clone_htod(&f5)?);
                p8.push(b8.device_ptr(&s).0);
                p5.push(b5.device_ptr(&s).0);
                keep.push(b8);
                keep.push(b5);
            }
            Ok((s.clone_htod(&p8)?, s.clone_htod(&p5)?))
        };
        let (up8, up5) = banks(n_ff, n_in, &mut rng)?;
        let (down8, down5) = banks(n_in, n_ff, &mut rng)?;
        let mut shape = MoeShape {
            exp_start: 0,
            exp_cnt: n_exp as u32,
            n_exp_total: n_exp as u32,
            top_k: top_k as u32,
            n_in: n_in as u32,
            n_ff: n_ff as u32,
            up_ty: GgmlType::Q8_0,
            gate_ty: GgmlType::Q8_0,
            down_ty: GgmlType::Q8_0,
            act_kind: 2,
            clamp: 0.0,
            frag: true,
        };
        for &t_n in &[1usize, 3, 9, 33, 150, 1200, 2600] {
            let mut ids = Vec::new();
            for _ in 0..t_n {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < top_k {
                    let e = if rng.next().is_multiple_of(2) { rng.next() % 4 } else { rng.next() % n_exp as u32 };
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend_from_slice(&picked);
            }
            let ws: Vec<f32> = (0..t_n * top_k).map(|_| 0.2 + 0.5 * rng.f().abs()).collect();
            let z: Vec<f32> = (0..t_n * n_in).map(|_| rng.f()).collect();
            let (ids_d, w_d, z_d) = (s.clone_htod(&ids)?, s.clone_htod(&ws)?, s.clone_htod(&z)?);
            let mut run = |tys: (GgmlType, GgmlType), up: &CudaSlice<u64>, down: &CudaSlice<u64>| -> Result<Vec<f32>> {
                shape.up_ty = tys.0;
                shape.down_ty = tys.1;
                let mut out = s.alloc_zeros::<f32>(t_n * n_in)?;
                let mut z_act = s.alloc_zeros::<u8>(t_n * n_in / 32 * 40)?;
                let mut counts = s.alloc_zeros::<u32>(n_exp)?;
                let mut pairs = s.alloc_zeros::<u32>(n_exp * 64)?;
                let mut active = s.alloc_zeros::<u32>(n_exp)?;
                let mut n_active = s.alloc_zeros::<u32>(1)?;
                let mut inter_act = s.alloc_zeros::<u8>(t_n * top_k * n_ff / 32 * 40)?;
                gm.forward(
                    &s,
                    &mut out,
                    &z_d,
                    &ids_d,
                    &w_d,
                    up,
                    None,
                    down,
                    &shape,
                    t_n,
                    MoeBufs {
                        z_act: &mut z_act,
                        exp_counts: &mut counts,
                        exp_pairs: &mut pairs,
                        active: &mut active,
                        n_active: &mut n_active,
                        inter_act: &mut inter_act,
                    },
                )?;
                Ok(s.clone_dtoh(&out)?)
            };
            let (q8, q5) = (GgmlType::Q8_0, GgmlType::Q5_0);
            let want = run((q8, q8), &up8, &down8)?;
            for (name, tys, up, down) in [("q5/q5", (q5, q5), &up5, &down5), ("q5/q8", (q5, q8), &up5, &down8)] {
                let got = run(tys, up, down)?;
                let mag = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(mag > 0.0 && got.iter().all(|v| v.is_finite()), "t_n {t_n} {name}: degenerate output");
                assert!(diff <= 1e-4 * mag, "Q5 frag MoE t_n {t_n} {name}: max diff {diff} vs mag {mag}");
                eprintln!("Q5 frag MoE t_n {t_n} {name}: rel diff {:.2e}", diff / mag);
            }
        }
        Ok(())
    }

    /// Dense split-K fragment projection vs the regular `gemm_gguf` path on random `Q8_0` weights.
    #[test]
    fn dense_frag_matches_gemm() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip dense_frag_matches_gemm: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        if !gm.has_frag() {
            eprintln!("skip dense_frag_matches_gemm: no sm_80 kernels");
            return Ok(());
        }
        let mut rng = Lcg(0xd3a5);
        let zero_ids = s.alloc_zeros::<u32>(64)?;
        let ones_w = s.clone_htod(&[1.0f32; 64])?;
        for &(n_out, n_in) in &[(544usize, 1024usize), (96, 4096), (2688, 3712)] {
            let w = rand_weights(&mut rng, n_out, n_in, GgmlType::Q8_0);
            let wf = repack_q8_frag(&w, n_out, n_in);
            let (w_d, wf_d) = (s.clone_htod(&w)?, s.clone_htod(&wf)?);
            let ptr = s.clone_htod(&[wf_d.device_ptr(&s).0])?;
            for &m in &[2usize, 5, 16, 17, 40, 64] {
                let x: Vec<f32> = (0..m * n_in).map(|_| rng.f()).collect();
                let x_d = s.clone_htod(&x)?;
                let mut want = s.alloc_zeros::<f32>(m * n_out)?;
                k.gemm_gguf(&mut want, &w_d, &x_d, None, m as u32, n_in as u32, n_out as u32, GgmlType::Q8_0)?;
                let mut got = s.alloc_zeros::<f32>(m * n_out)?;
                let mut z_act = s.alloc_zeros::<u8>(64 * 4096 / 32 * 40)?;
                let mut counts = s.alloc_zeros::<u32>(8)?;
                let mut pairs = s.alloc_zeros::<u32>(8 * 64)?;
                let mut active = s.alloc_zeros::<u32>(8)?;
                let mut n_active = s.alloc_zeros::<u32>(1)?;
                let mut inter = s.alloc_zeros::<u8>(64)?;
                gm.dense(
                    &s,
                    &mut got,
                    &x_d,
                    &ptr,
                    &zero_ids,
                    &ones_w,
                    n_out as u32,
                    n_in as u32,
                    GgmlType::Q8_0,
                    m,
                    MoeBufs {
                        z_act: &mut z_act,
                        exp_counts: &mut counts,
                        exp_pairs: &mut pairs,
                        active: &mut active,
                        n_active: &mut n_active,
                        inter_act: &mut inter,
                    },
                )?;
                let (want, got) = (s.clone_dtoh(&want)?, s.clone_dtoh(&got)?);
                let mag = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(mag > 0.0 && got.iter().all(|v| v.is_finite()), "dense {n_out}x{n_in} m {m}: degenerate");
                assert!(diff <= 2e-3 * mag, "dense {n_out}x{n_in} m {m}: max diff {diff} vs mag {mag}");
                eprintln!("dense frag {n_out}x{n_in} m {m}: rel diff {:.2e}", diff / mag);
            }
        }
        Ok(())
    }

    /// Fragment-layout tensor-core experts (`nemh_moe_*`) vs the plain-layout dp4a grouped path on the
    /// same random `Q8_0` weights and routing: decode buckets (<= 64 tokens) and the sorted prefill path.
    #[test]
    fn frag_moe_matches_grouped() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip frag_moe_matches_grouped: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        let gm = GroupedMoe::for_stream(&s)?;
        let mut rng = Lcg(0xf4a9);
        let (n_in, n_ff, n_exp, top_k) = (544usize, 288usize, 24usize, 4usize);
        let mut keep = Vec::new();
        let mut banks = |rows: usize, cols: usize, rng: &mut Lcg| -> Result<(CudaSlice<u64>, CudaSlice<u64>)> {
            let (mut plain, mut frag) = (Vec::new(), Vec::new());
            for _ in 0..n_exp {
                let w = rand_weights(rng, rows, cols, GgmlType::Q8_0);
                let f = repack_q8_frag(&w, rows, cols);
                let (bw, bf) = (s.clone_htod(&w)?, s.clone_htod(&f)?);
                plain.push(bw.device_ptr(&s).0);
                frag.push(bf.device_ptr(&s).0);
                keep.push(bw);
                keep.push(bf);
            }
            Ok((s.clone_htod(&plain)?, s.clone_htod(&frag)?))
        };
        let (up_p, up_f) = banks(n_ff, n_in, &mut rng)?;
        let (down_p, down_f) = banks(n_in, n_ff, &mut rng)?;
        let mut shape = MoeShape {
            exp_start: 0,
            exp_cnt: n_exp as u32,
            n_exp_total: n_exp as u32,
            top_k: top_k as u32,
            n_in: n_in as u32,
            n_ff: n_ff as u32,
            up_ty: GgmlType::Q8_0,
            gate_ty: GgmlType::Q8_0,
            down_ty: GgmlType::Q8_0,
            act_kind: 2,
            clamp: 0.0,
            frag: false,
        };
        for &t_n in &[1usize, 3, 9, 33, 64, 150, 700, 1200, 2600] {
            let mut ids = Vec::new();
            for _ in 0..t_n {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < top_k {
                    // Skewed routing so some experts see more than one 16-pair chunk.
                    let e = if rng.next().is_multiple_of(2) { rng.next() % 4 } else { rng.next() % n_exp as u32 };
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend_from_slice(&picked);
            }
            let ws: Vec<f32> = (0..t_n * top_k).map(|_| 0.2 + 0.5 * rng.f().abs()).collect();
            let z: Vec<f32> = (0..t_n * n_in).map(|_| rng.f()).collect();
            let (ids_d, w_d, z_d) = (s.clone_htod(&ids)?, s.clone_htod(&ws)?, s.clone_htod(&z)?);
            let mut run = |frag: bool, up: &CudaSlice<u64>, down: &CudaSlice<u64>| -> Result<Vec<f32>> {
                shape.frag = frag;
                let mut out = s.alloc_zeros::<f32>(t_n * n_in)?;
                let mut z_act = s.alloc_zeros::<u8>(t_n * n_in / 32 * 40)?;
                let mut counts = s.alloc_zeros::<u32>(n_exp)?;
                let mut pairs = s.alloc_zeros::<u32>(n_exp * 64)?;
                let mut active = s.alloc_zeros::<u32>(n_exp)?;
                let mut n_active = s.alloc_zeros::<u32>(1)?;
                let mut inter_act = s.alloc_zeros::<u8>(t_n * top_k * n_ff / 32 * 40)?;
                gm.forward(
                    &s,
                    &mut out,
                    &z_d,
                    &ids_d,
                    &w_d,
                    up,
                    None,
                    down,
                    &shape,
                    t_n,
                    MoeBufs {
                        z_act: &mut z_act,
                        exp_counts: &mut counts,
                        exp_pairs: &mut pairs,
                        active: &mut active,
                        n_active: &mut n_active,
                        inter_act: &mut inter_act,
                    },
                )?;
                Ok(s.clone_dtoh(&out)?)
            };
            let want = run(false, &up_p, &down_p)?;
            let got = run(true, &up_f, &down_f)?;
            let mag = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(mag > 0.0 && got.iter().all(|v| v.is_finite()), "t_n {t_n}: degenerate output");
            assert!(diff <= 2e-3 * mag, "frag MoE t_n {t_n}: max diff {diff} vs mag {mag}");
            eprintln!("frag MoE t_n {t_n}: rel diff {:.2e}", diff / mag);
        }
        Ok(())
    }
}
