//! Host side of the kernels: JIT-load the embedded PTX through the CUDA **driver** API
//! (`cuModuleLoadData`, no nvrtc/toolkit at runtime) and launch the common ops.
//!
//! The PTX is built from `tllm-kernels` (`crates/tllm-kernels/build-ptx.sh`) and checked
//! in at `crates/tllm-kernels/ptx/`, so this crate builds with no nightly/nvptx toolchain
//! present. The committed PTX targets a virtual arch (sm_75); `cuModuleLoadData` JITs it
//! to the exact GPU (Turing→Blackwell) at load. GEMM/attention add per-arch PTX later.
//!
//! These kernels are correctness-first (one thread per row/block where a reduction would
//! otherwise be needed). Speed passes (block reductions, vectorized loads, CUDA graphs)
//! come after a model runs end to end — you cannot profile what does not yet produce a
//! token. Numeric equivalence to `tllm_core::ops` is proven on the CPU by
//! `tllm-kernels`' golden tests; `gpu_matches_cpu` re-checks it on real hardware.

use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

/// Common-ops PTX, embedded at build time. One virtual-arch module, JIT-specialized per GPU.
pub const KERNELS_PTX: &str = include_str!("../../tllm-kernels/ptx/kernels.sm_75.ptx");

/// sm_80 PTX: a superset that also carries the bf16 tensor-core GEMM (`mma.sync`), which
/// is illegal under `.target sm_75`. Loaded as a second module only on Ampere+ (CC ≥ 8.0);
/// older GPUs keep running the universal [`KERNELS_PTX`] alone.
pub const KERNELS_PTX_SM80: &str = include_str!("../../tllm-kernels/ptx/kernels.sm_80.ptx");

/// Most candidates per row of [`Kernels::sample_candidates`].
pub const SAMPLE_MAX_CANDIDATES: usize = 256;
/// f32 words per output row of [`Kernels::sample_candidates`].
pub const SAMPLE_OUT_STRIDE: usize = 8 + 2 * SAMPLE_MAX_CANDIDATES;

/// Decode one `sample_candidates_f32` output row (layout in `tllm-kernels/src/kernels/sample_k.rs`).
pub fn parse_sample_row(row: &[f32], vocab: usize) -> tllm_core::device_sample::SampleCandidates {
    let n = (row[5].to_bits() as usize).min(SAMPLE_MAX_CANDIDATES);
    let ids = &row[8..8 + SAMPLE_MAX_CANDIDATES];
    let logits = &row[8 + SAMPLE_MAX_CANDIDATES..8 + 2 * SAMPLE_MAX_CANDIDATES];
    tllm_core::device_sample::SampleCandidates {
        vocab: vocab as u32,
        max: row[0],
        sum_exp_t: row[1],
        sum_exp_1: row[2],
        gumbel_token: row[3].to_bits(),
        gumbel_logit: row[4],
        ids: ids[..n].iter().map(|x| x.to_bits()).collect(),
        logits: logits[..n].to_vec(),
    }
}

const THREADS: u32 = 256;
/// Persistent split-K / Split-KV partials scratch capacity (`32 * 16 * 520` `f32` = `1.04 MiB`).
const PARTIALS_CAP: usize = 266_240;

fn grid(n: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n.div_ceil(THREADS).max(1), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

/// Launch config for the register-blocked GEMMs: a 64×64 output tile per block, computed
/// by a 16×16 thread grid (each thread owns a 4×4 micro-tile). Static `.shared` in the
/// kernel, so `shared_mem_bytes` stays 0.
fn grid_gemm_reg(m: u32, n_out: u32) -> LaunchConfig {
    const TILE: u32 = 64;
    LaunchConfig { grid_dim: (n_out.div_ceil(TILE), m.div_ceil(TILE), 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 }
}

/// One block per row with a shared-memory reduction (rms_norm / l2norm). 256 (power-of-two)
/// threads cooperate over `dim`; the kernels stride, so `dim` need not be a multiple of it.
fn grid_rows(n_rows: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// Launch config for 4-warp zero-smem `llama.cpp` `mmvq`-style `dp4a` GEMV / small-batch kernels:
/// `block = (32, 4, 1)` (4 output rows per CTA, 1 warp per row, 0 shared memory, 0 `_syncthreads()`).
fn grid_dp4a_rows(n_out: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n_out.div_ceil(4).max(1), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 }
}

/// Launch config for the tensor-core GEMM: one warp per 16×8 output tile.
fn grid_gemm_mma(m: u32, n_out: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n_out.div_ceil(8), m.div_ceil(16), 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }
}

/// Launch config for the shared-memory tiled `64×64×32` `sm_80` tensor-core GEMM (`block = 128`).
fn grid_gemm_mma_tiled(m: u32, n_out: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n_out.div_ceil(64).max(1), m.div_ceil(64).max(1), 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Smallest `m` routed to the smem-staged W8A8 prefill/medium-batch kernels (`128x32` covers
/// `m = 17..48`, `128x64` covers `m = 49..127`, `128x128` covers `m >= 128`).
pub const W8A8_TILED_MIN_M: u32 = 17;

/// One W8A8 int8 tensor-core GEMM tile shape (see `w8a8_mma_core` in `tllm-kernels`).
pub struct W8a8Tile {
    pub name: &'static str,
    /// Output rows (weight rows) per CTA.
    pub rows: u32,
    /// Tokens per CTA.
    pub toks: u32,
}

/// Every compiled W8A8 tile, in kernel-handle order.
pub const W8A8_TILES: [W8a8Tile; 7] = [
    W8a8Tile { name: "gemm_w8a8_r16_t8", rows: 16, toks: 8 },
    W8a8Tile { name: "gemm_w8a8_r16_t16", rows: 16, toks: 16 },
    W8a8Tile { name: "gemm_w8a8_r16_t32", rows: 16, toks: 32 },
    W8a8Tile { name: "gemm_w8a8_r16_t64", rows: 16, toks: 64 },
    W8a8Tile { name: "gemm_w8a8_r32_t64", rows: 32, toks: 64 },
    W8a8Tile { name: "gemm_w8a8_r128_t64", rows: 128, toks: 64 },
    W8a8Tile { name: "gemm_w8a8_r256_t32", rows: 256, toks: 32 },
];

/// One smem-staged W8A8 prefill GEMM tile (see `kernels/w8a8_tiled.rs` in `tllm-kernels`).
pub struct W8a8TiledTile {
    pub name: &'static str,
    /// Output rows (weight rows) per CTA.
    pub rows: u32,
    /// Tokens per CTA.
    pub toks: u32,
    /// Dynamic shared memory per CTA: `ST·(rows + toks)·88`.
    pub smem: u32,
    /// Threads per CTA (8 consumer + 8 producer warps).
    pub threads: u32,
}

const fn w8t_smem(rows: u32, toks: u32, stages: u32) -> u32 {
    stages * (rows + toks) * 88
}

/// Dynamic shared memory for the all-consumer 8-warp (2 CTAs/SM) W8A8 prefill GEMMs (all `<= 43.5 KiB`!).
const W8AC_SMEM_Q8_64: u32 = 2 * (128 + 64) * 80 + 13_824; // 44,544 B (43.5 KiB)
const W8AC_SMEM_MX_64: u32 = 2 * (128 * 48 + 64 * 80) + 13_824; // 36,352 B (35.5 KiB)
const W8AC_SMEM_Q8_32: u32 = 2 * (128 + 32) * 80 + 11_520; // 37,120 B (36.25 KiB)
const W8AC_SMEM_MX_32: u32 = 2 * (128 * 48 + 32 * 80) + 11_520; // 28,928 B (28.25 KiB)
/// Dynamic shared memory for 1-barrier 2-stage `cp.async.cg` Split-ActQ8 MoE all-consumer 8-warp
/// (2 CTAs/SM) GEMMs (`2 × comp + 2 × warp-private raw_A`, all `<= 47.0 KiB`!).
const W8AC_SPLIT_SMEM_Q8_64: u32 = 2 * 13_824 + 2 * 128 * 80; // 48,128 B (47.0 KiB)
const W8AC_SPLIT_SMEM_MX_64: u32 = 2 * 13_824 + 2 * 128 * 48; // 39,936 B (39.0 KiB)
const W8AC_SPLIT_SMEM_Q8_32: u32 = 2 * 11_520 + 2 * 128 * 80; // 43,520 B (42.5 KiB)
const W8AC_SPLIT_SMEM_MX_32: u32 = 2 * 11_520 + 2 * 128 * 48; // 35,328 B (34.5 KiB)

/// In-place repacked `Q8_0` weight (`[n_out, n_in] i8` + `[n_in/64, n_out_al, 2] f16`):
/// zero extra VRAM vs raw 34-byte `Q8_0`, enabling 2-CTA/SM `cp.async.cg` prefill GEMM
/// (`gemma_mm_repacked_128x64`), Split-K medium-batch MMA (`gemma_sk_repacked_t*`), and
/// coalesced zero-SMEM decode GEMV (`gemma_gemv_repacked_m*`).
pub struct RepackedQ8 {
    pub qs: CudaSlice<u8>,
    pub scales: CudaSlice<u16>,
    pub n_in: usize,
    pub n_out: usize,
    pub n_out_al: usize,
}

const REPACK64_SMEM: u32 = 3 * 13_312; // 39,936 B (2 CTAs/SM!)
const RSK_SMEM: [u32; 3] = [71_424, 87_552, 79_872];

/// Repacked `Q8_0` dense GEMM/GEMV/Split-K kernel handles loaded from `KERNELS_PTX_SM80`.
struct RepackQ8Kernels {
    repack: CudaFunction,
    quant_split: CudaFunction,
    mm_64: CudaFunction,
    gemv: [CudaFunction; 4],
    sk_rp: [CudaFunction; 3],
    sk_red: CudaFunction,
}

/// Upgraded W8A8 prefill & MoE GEMM kernels (`w8a8_tiled.rs`).
struct W8a8AcKernels {
    dense_ws_q8_128: CudaFunction,
    dense_ws_mx_128: CudaFunction,
    dense_q8_64: CudaFunction,
    dense_mx_64: CudaFunction,
    dense_q8_32: CudaFunction,
    dense_mx_32: CudaFunction,
    moe_q8_64: CudaFunction,
    moe_mx_64: CudaFunction,
    moe_q8_32: CudaFunction,
    moe_mx_32: CudaFunction,
    moe_build_tiles_64: CudaFunction,
    quantize_split_q8: CudaFunction,
    moe_act_quant_split_q8_dev: CudaFunction,
}

fn patch_launch_bounds(ptx: &mut String, entry: &str, maxntid: u32, minctas: u32) {
    let key = format!(".visible .entry {entry}(");
    if let Some(p) = ptx.find(&key) {
        if let Some(close) = ptx[p..].find("\n)").map(|q| p + q + 2) {
            if let Some(eol) = ptx[close..].find('\n').map(|e| close + e + 1) {
                if !ptx[eol..].starts_with(".maxntid") {
                    ptx.insert_str(eol, &format!(".maxntid {maxntid}, 1, 1\n.minnctapersm {minctas}\n"));
                }
            }
        }
    }
}

/// Every compiled smem-staged W8A8 tile, in kernel-handle order.
pub const W8A8_TILED: [W8a8TiledTile; 3] = [
    W8a8TiledTile { name: "gemm_w8a8_tiled_128x128", rows: 128, toks: 128, smem: w8t_smem(128, 128, 4), threads: 512 },
    W8a8TiledTile { name: "gemm_w8a8_tiled_128x64", rows: 128, toks: 64, smem: w8t_smem(128, 64, 4), threads: 512 },
    W8a8TiledTile { name: "gemm_w8a8_tiled_128x32", rows: 128, toks: 32, smem: w8t_smem(128, 32, 4), threads: 512 },
];

/// Persistent activation storage inside [`MoePrefillScratch`]: Split-ActQ8 (10% smaller than
/// 40B `ActQ8`, 16B-aligned for direct `cp.async.cg`) for the all-consumer path, or packed 40B
/// `ActQ8` for the legacy fallback (`TLLM_W8A8_AC=0`).
enum MoeActScratch {
    Split { zq_qs: CudaSlice<u8>, zq_sc: CudaSlice<f32>, iq_qs: CudaSlice<u8>, iq_sc: CudaSlice<f32> },
    Packed { zq: CudaSlice<u8>, iq: CudaSlice<u8> },
}

/// Persistent per-GPU scratch for [`Kernels::moe_prefill_w8a8`] (`0` `cuMemAlloc`s after first call).
struct MoePrefillScratch {
    max_sl: usize,
    max_pairs: usize,
    max_tiles: u32,
    exp_in: usize,
    exp_ff: usize,
    has_gate: bool,
    need_ypair: bool,
    use_split: bool,
    act: MoeActScratch,
    sorted: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    n_local: CudaSlice<u32>,
    ubuf: CudaSlice<f32>,
    gbuf: Option<CudaSlice<f32>>,
    ypair: Option<CudaSlice<f32>>,
}

/// `ActQ8` scratch pre-sized for 64 rows × 131072 inputs (10 MB) — every decode batch.
const W8A8_ACT_INIT: usize = 64 * (131_072 / 32) * 40;

/// Packed coefficients of a fused wide-residual readout (`nc_hc_read_f32`): `v = s0 * c[0]`,
/// then `v = v + s_j * c[j]` for each `j >= 1` with bit `j` of `mask`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NcHcRead {
    pub mask: u32,
    pub c: [f32; 4],
}

/// Packed coefficients of a fused in-place wide-residual write (`nc_hc_write_f32`): output `o`
/// starts at its first active input `j` (bit `o * 4 + j` of `mask`) as `s_j * m[o][j]`, adds
/// `s_j * m[o][j]` for later active inputs (`0.0` if none), then `branch * w[o]` if bit `o` of
/// `wmask` is set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NcHcWrite {
    pub mask: u32,
    pub wmask: u32,
    pub m: [[f32; 4]; 4],
    pub w: [f32; 4],
}

/// Dynamic shared memory of `gemm_bf16_pipe_f32`: 3 stages x (128 + 128) rows x 80 B.
const GEMM_PIPE_SMEM: u32 = 3 * 256 * 80;
/// Dynamic shared memory of `gemm_bf16_pipe256_f32`: 3 stages x (128 + 256) rows x 80 B.
const GEMM_PIPE256_SMEM: u32 = 3 * 384 * 80;

/// Types the generic `dequant_iq_bf16_f32` kernel decodes (`n_in % 256 == 0`).
fn pipe_iq_type(ty: tllm_gguf::GgmlType) -> bool {
    use tllm_gguf::GgmlType::*;
    matches!(ty, IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S | IQ4XS | Q2K | Q3K)
}

/// Kernels of the large-`m` dequantize-to-bf16 + tensor-core GEMM path (`gemm_pipe.rs`).
struct GemmPipeFns {
    gemm: CudaFunction,
    /// 128x256 CTA tile variant (`TLLM_GEMM_PIPE256=0` disables).
    gemm256: Option<CudaFunction>,
    cvt: CudaFunction,
    /// FP16 twins of `gemm256` / `cvt` (F16 weights read in place), absent in older PTX.
    gemm256_f16: Option<CudaFunction>,
    cvt_f16: Option<CudaFunction>,
    deq_q4k: CudaFunction,
    deq_q6k: CudaFunction,
    /// `Q4_0` / `Q4_1` / `MXFP4` / `NVFP4` -> bf16 (HF int4 / FP4 checkpoints), absent in older PTX.
    deq_q4_0: Option<CudaFunction>,
    deq_q4_1: Option<CudaFunction>,
    deq_mxfp4: Option<CudaFunction>,
    deq_nvfp4: Option<CudaFunction>,
    /// Generic IQ/K dequant-to-bf16 (`dequant_iq.rs`); `None` when the PTX predates it.
    deq_iq: Option<CudaFunction>,
    /// IQ/IQ4_XS -> Q8_0 requant-to-scratch for the W8A8 prefill path (`dequant_iq_q8_0_f32`).
    deq_iq_q8: Option<CudaFunction>,
    min_m: u32,
}

/// Loaded common-ops kernels bound to one device/stream.
// Some handles (older GEMM/GEMV/attn variants) are kept loaded but superseded by
// faster paths on the hot routes; retained so every kernel stays reachable.
#[allow(dead_code)]
pub struct Kernels {
    stream: Arc<CudaStream>,
    add: CudaFunction,
    mul: CudaFunction,
    add_assign: CudaFunction,
    ar_seg_sum: CudaFunction,
    ar_f32_to_bf16: CudaFunction,
    ar_bf16_seg_sum: CudaFunction,
    ar_f32_to_q8: CudaFunction,
    ar_q8_seg_sum: CudaFunction,
    ar_q8_to_f32: CudaFunction,
    ar_bf16_to_f32: CudaFunction,
    mul_assign: CudaFunction,
    softcap: CudaFunction,
    silu: CudaFunction,
    sigmoid: CudaFunction,
    depthwise_conv2: CudaFunction,
    dflash2_conv: CudaFunction,
    sqrelu: CudaFunction,
    rms_norm: CudaFunction,
    embed_gather: CudaFunction,
    dequant_q8_0: CudaFunction,
    dequant_mxfp4: CudaFunction,
    gemm_q8_0: CudaFunction,
    gemm_q8_0_reg: CudaFunction,
    gemv_q8_0: CudaFunction,
    gemv_q8_0_warp: CudaFunction,
    gemv_q8_0_splitk: CudaFunction,
    gemm_q8_0_b8: CudaFunction,
    gemv_combine: CudaFunction,
    ffn_gate_up_gelu_q8: CudaFunction,
    ffn_gate_up_silu_q8: CudaFunction,
    ffn_gate_up_silu_q8_warp: CudaFunction,
    gemv_f32: CudaFunction,
    ple_gate: CudaFunction,
    rms_norm_add: CudaFunction,
    /// Persistent split-K partials scratch (fixed pointer, so it is CUDA-graph-capture safe).
    partials: CudaSlice<f32>,
    /// Persistent `ActQ8` scratch (`16 * (65536 / 32) * 40 = 1.28 MB`) for `1 <= m <= 16` `dp4a`/v4 GEMV.
    act_b8: CudaSlice<u8>,
    gemm_mxfp4: CudaFunction,
    gemm_bf16: CudaFunction,
    gemm_bf16_tiled: CudaFunction,
    gemm_bf16_reg: CudaFunction,
    /// bf16 tensor-core GEMM — present only when the GPU is Ampere+ (`mma.sync`).
    gemm_bf16_mma: Option<CudaFunction>,
    gemm_f32: CudaFunction,
    rope: CudaFunction,
    rope_neox: CudaFunction,
    gelu_tanh: CudaFunction,
    scale: CudaFunction,
    attn_causal: CudaFunction,
    attn_online: CudaFunction,
    attn_gqa_window: CudaFunction,
    attn_gqa_window_kv: CudaFunction,
    attn_gqa_window_kv_dyn: CudaFunction,
    attn_decode: CudaFunction,
    attn_decode_dyn: CudaFunction,
    attn_decode_batched: CudaFunction,
    kv_append_batched: CudaFunction,
    kv_append_dyn: CudaFunction,
    l2norm_rows: CudaFunction,
    // gemma4v vision tower (docs/GEMMA4_VISION.md)
    rope_2d_neox: CudaFunction,
    im2col_patch: CudaFunction,
    avg_pool_2d: CudaFunction,
    clamp: CudaFunction,
    attn_full: CudaFunction,
    // multi-bit GGUF + dp4a + universal arch + paged KV
    quantize_act_q8: CudaFunction,
    gemv_q8_0_dp4a: CudaFunction,
    /// Coalesced `Q8_0` GEMV for `m <= {1, 2, 4, 8, 16}` (`None` if absent or `TLLM_GEMV_V4=0`).
    gemv_q8_0_v4: Option<[CudaFunction; 5]>,
    /// Coalesced `MXFP4` GEMV for `m <= {1, 2, 4, 8, 16}` (`None` if absent or `TLLM_GEMV_V4=0`).
    gemv_mxfp4_v4: Option<[CudaFunction; 5]>,
    gemv_q4_0_dp4a: CudaFunction,
    /// Multi-row (`m <= 8`) `Q4_0` / `Q4_1` / `NVFP4` x `ActQ8` `dp4a` GEMV (`None` on older PTX or `TLLM_W4_B8=0`).
    gemv_w4_b8: Option<CudaFunction>,
    gemv_q5_0_dp4a: CudaFunction,
    gemv_mxfp4_dp4a: CudaFunction,
    gemv_q4_k_dp4a: CudaFunction,
    gemv_q5_k_dp4a: CudaFunction,
    gemv_q6_k_dp4a: CudaFunction,
    gemv_gguf: CudaFunction,
    gemm_gguf_b8: CudaFunction,
    gemm_gguf_reg: CudaFunction,
    gemm_gguf_mma: Option<CudaFunction>,
    gemm_gguf_mma_tiled: Option<CudaFunction>,
    gemm_int8_mma_tiled: Option<CudaFunction>,
    /// Dequantize-to-bf16 + pipelined bf16 tensor-core GEMM for K-quant prefill (`sm_80+`, `TLLM_GEMM_PIPE=0` off).
    gemm_pipe: Option<GemmPipeFns>,
    /// bf16 weight / activation scratch of [`Self::gemm_pipe`], reserved once per GPU by [`Self::reserve_gemm_pipe`].
    gemm_pipe_scratch: std::sync::OnceLock<(CudaSlice<u16>, CudaSlice<u16>)>,
    /// `Q8_0` weight scratch of the IQ -> W8A8 prefill path (see [`Self::gemm_iq_w8a8`]).
    iq_q8_scratch: std::sync::OnceLock<CudaSlice<u8>>,
    /// W8A8 int8 tensor-core GEMMs (`sm_80+`), indexed by [`W8a8Tile`].
    w8a8: Option<[CudaFunction; W8A8_TILES.len()]>,
    /// Smem-staged W8A8 prefill GEMMs (`sm_80+`), indexed by [`W8a8TiledTile`].
    w8a8_tiled: Option<[CudaFunction; W8A8_TILED.len()]>,
    /// All-consumer 8-warp (2 CTAs/SM) W8A8 prefill & MoE GEMMs (`sm_80+`, `TLLM_W8A8_AC=0` off).
    w8a8_ac: Option<W8a8AcKernels>,
    /// In-place repacked `Q8_0` dense GEMM/GEMV/Split-K kernels (`sm_80+`, zero extra JIT/VRAM).
    repack_q8: Option<RepackQ8Kernels>,
    /// Streaming multiprocessors on the device (tiled-W8A8 wave accounting).
    num_sms: u32,
    /// Growable `ActQ8` scratch for [`Self::gemm_w8a8`] (pre-sized for `m <= 64` decode so the
    /// hot path never reallocates; grows only for prefill chunks).
    act_w8a8: std::sync::Mutex<CudaSlice<u8>>,
    /// Bumped whenever a lazily grown internal scratch buffer (`act_w8a8`, `up_w8a8`) is reallocated.
    /// CUDA graphs that captured the old pointers must be dropped when it changes.
    scratch_epoch: std::sync::atomic::AtomicU64,
    /// `up` projection scratch for the W8A8 route of [`Self::ffn_gate_up_dp4a_b8`] (`8 × 65536`).
    up_w8a8: std::sync::Mutex<CudaSlice<f32>>,
    gated_act_mul: CudaFunction,
    /// Expert-tiled MoE W8A8 GEMM (sm_80 module) + smem-staged `128x32` variant + persistent scratch.
    moe_w8a8: Option<CudaFunction>,
    moe_w8a8_tiled: Option<CudaFunction>,
    moe_scratch: std::sync::Mutex<Option<MoePrefillScratch>>,
    moe_build_tiles: CudaFunction,
    moe_act: CudaFunction,
    moe_act_quant_q8_dev: CudaFunction,
    moe_pair_reduce: CudaFunction,
    gemm_fw_smallm: CudaFunction,
    /// GQA-packed split-KV paged decode attention for head_dim 128 / 256 / 512.
    paged_attn_decode_gqa: [CudaFunction; 3],
    embed_gather_gguf: CudaFunction,
    ffn_gate_up_gguf: CudaFunction,
    ffn_gate_up_dp4a_b8: CudaFunction,
    bias_add_rows: CudaFunction,
    layer_norm: CudaFunction,
    rope_partial: CudaFunction,
    argmax_rows: CudaFunction,
    paged_kv_write: CudaFunction,
    paged_attn_decode: CudaFunction,
    paged_attn_decode_part: CudaFunction,
    paged_attn_decode_reduce: CudaFunction,
    paged_attn_prefill: CudaFunction,
    paged_flash_prefill: CudaFunction,
    /// Tensor-core FA2 prefill (`flash_prefill_mma_hd{128,256,512}_f32`, sm_80 module only).
    flash_prefill_mma: [Option<CudaFunction>; 4],
    /// Tensor-core DSA sparse attention (`flash_sparse_mma_hd{128,256}_f32`, sm_80 module only;
    /// `TLLM_DSA_MMA=0` disables).
    flash_sparse_mma: [Option<CudaFunction>; 2],
    causal_conv1d_step: CudaFunction,
    gated_delta_step: CudaFunction,
    gdp_fused_tokens: CudaFunction,
    gdp_prep_tokens: CudaFunction,
    gdp_conv_state_commit: CudaFunction,
    gdp_scan_cols: CudaFunction,
    dsa_index_write_fp8: CudaFunction,
    dsa_index_score_fp8: CudaFunction,
    dsa_index_multihead_score_fp8: CudaFunction,
    dsa_topk_select: CudaFunction,
    dsa_topk_select_rows: CudaFunction,
    dsa_index_score_rows_fp8: CudaFunction,
    dsa_index_score_seqs_fp8: CudaFunction,
    paged_attn_dsa_sparse_rows: CudaFunction,
    paged_attn_dsa_sparse_reduce: CudaFunction,
    paged_attn_dsa_sparse: CudaFunction,
    hyper_connect_mix: CudaFunction,
    nc_hc_read: CudaFunction,
    nc_hc_read_norm: CudaFunction,
    nc_hc_read_norm_quant_q8: CudaFunction,
    nc_hc_write: CudaFunction,
    nc_moe_group_active: CudaFunction,
    nc_dsa_score_rows_dev: CudaFunction,
    gdp_gate_norm_quant_q8: CudaFunction,
    shm_write: CudaFunction,
    shm_allreduce_sum: CudaFunction,
    custom_allreduce_1stage: CudaFunction,
    custom_allreduce_1stage_bf16: CudaFunction,
    custom_allreduce_2stage_bf16: CudaFunction,
    custom_allreduce_push_1stage_bf16: CudaFunction,
    custom_allreduce_push_2stage_bf16: CudaFunction,
    rms_norm_quantize_q8: CudaFunction,
    rms_norm_add_quantize_q8: CudaFunction,
    gated_mlp_split: CudaFunction,
    gated_mlp_split_quant_q8: CudaFunction,
    split2_rows: CudaFunction,
    split3_rows: CudaFunction,
    split4_rows: CudaFunction,
    argmax_rows_val: CudaFunction,
    gumbel_max_rows: CudaFunction,
    /// Exact device sampling reduction (`sample_k.rs`); `None` on a PTX that predates it.
    sample_candidates: Option<CudaFunction>,
    gemm_dp4a_b8: CudaFunction,
    ple_extract_layer: CudaFunction,
    ple_transpose: CudaFunction,
    gdp_gate_silu_mul: CudaFunction,
    mul_rows: CudaFunction,
    strided_copy_rows: CudaFunction,
    moe_route_topk: CudaFunction,
    moe_sharded_up_act: CudaFunction,
    moe_quantize_inter_q8: CudaFunction,
    moe_sharded_down_accum: CudaFunction,
    moe_group_local_experts: CudaFunction,
    moe_grouped_up_act: CudaFunction,
    moe_grouped_down_accum: CudaFunction,
    moe_grouped_up_v4: CudaFunction,
    moe_grouped_down_v4: CudaFunction,
    mmvq: Option<MmvqFns>,
    /// Int8 tensor-core IQ/Q5_K GEMMs `mmq_<type>_nt{1,2,4,8}` per `MMVQ_TYPES` index (sm_80+ PTX; `TLLM_MMQ_IQ=0` disables).
    mmq_iq: Vec<Option<[CudaFunction; 4]>>,
}

/// Native `dp4a` decode-GEMV types (`tllm-kernels` `mmvq.rs`): (type, entry-name stem, block elements `QK`).
const MMVQ_TYPES: [(tllm_gguf::GgmlType, &str, u32); 24] = {
    use tllm_gguf::GgmlType::*;
    [
        (Q4_1, "q4_1", 32),
        (Q5_1, "q5_1", 32),
        (IQ4NL, "iq4_nl", 32),
        (IQ4XS, "iq4_xs", 256),
        (Q2K, "q2_k", 256),
        (Q3K, "q3_k", 256),
        (TQ1_0, "tq1_0", 256),
        (TQ2_0, "tq2_0", 256),
        (NVFP4, "nvfp4", 64),
        (IQ2XXS, "iq2_xxs", 256),
        (IQ2XS, "iq2_xs", 256),
        (IQ2S, "iq2_s", 256),
        (IQ3XXS, "iq3_xxs", 256),
        (IQ3S, "iq3_s", 256),
        (IQ1S, "iq1_s", 256),
        (IQ1M, "iq1_m", 256),
        (Q1_0, "q1_0", 128),
        (Q2_0, "q2_0", 64),
        // Q5_K: native only for backends that opt in ([`prefer_native_q5k`], Glimmer-class GGUFs with the multi-column
        // `mmvqm_q5_k_*` kernels), or with `TLLM_MMVQ_LEGACY=1` / [`prefer_native_mmvq`]; see `mmvq_index`.
        (Q5K, "q5_k", 256),
        (Q4_0, "q4_0", 32),
        (Q5_0, "q5_0", 32),
        (Q8_0, "q8_0", 32),
        (Q4K, "q4_k", 256),
        (Q6K, "q6_k", 256),
    ]
};

/// First `MMVQ_TYPES` entry that already had a dedicated tuned kernel before the `mmvq` port.
const MMVQ_LEGACY_FROM: usize = 19;

/// Routes the legacy types through `mmvq` regardless of the environment (unit tests; [`prefer_native_mmvq`]).
pub(crate) static MMVQ_LEGACY_FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Also quantise the activations to int8 for the legacy types when the caller supplies none (llama.cpp's mmvq).
static MMVQ_INT8_ACT_FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by [`prefer_native_q5k`]: Q5_K weights take the native `mmvq` / multi-column / `mmq` kernels.
static MMVQ_Q5K_NATIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Glimmer-class backends call this at load so their Q5_K weights use the native kernels. Other models keep the older
/// tuned Q5_K kernel by default (greedy A/B on Qwen3-Coder-30B-A3B UD-Q4_K_XL diverged; see `mmvq_index`).
/// `TLLM_MMVQ_LEGACY=0` opts out.
pub fn prefer_native_q5k() {
    if std::env::var("TLLM_MMVQ_LEGACY").is_ok_and(|v| v == "0") {
        return;
    }
    MMVQ_Q5K_NATIVE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Backends whose reference is llama.cpp (Ling) call this at load: the K-quant / legacy-quant dense projections then
/// run the `mmvq` dp4a kernels with int8 activations at every decode batch size 1..=8 (1.15x single decode, 1.7x at
/// 5 sequences on a 4090D versus the older f32-activation kernels). `TLLM_MMVQ_LEGACY=0` opts out.
pub fn prefer_native_mmvq() {
    if std::env::var("TLLM_MMVQ_LEGACY").is_ok_and(|v| v == "0") {
        return;
    }
    MMVQ_LEGACY_FORCE.store(true, std::sync::atomic::Ordering::Relaxed);
    MMVQ_INT8_ACT_FORCE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// `TLLM_MMVQ_LEGACY=2`: route the legacy types through `mmvq` even when the caller supplies no int8 activation.
fn mmvq_force_int8_act() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TLLM_MMVQ_LEGACY").is_ok_and(|v| v == "2"))
        || MMVQ_INT8_ACT_FORCE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Largest row count routed through the chunked `mmvq` kernels (8 rows per launch) for types without the multi-column
/// / `mmq` kernels: 32 for backends that opted into native mmvq ([`prefer_native_mmvq`], Ling; unit tests), else 8 (no
/// measured gain elsewhere yet). `TLLM_MMVQ_MAX_ROWS` overrides.
fn mmvq_max_rows() -> u32 {
    static F: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("TLLM_MMVQ_MAX_ROWS").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(if MMVQ_LEGACY_FORCE.load(std::sync::atomic::Ordering::Relaxed) { 32 } else { 8 })
}

/// Block width (elements) of `ty` when it has a native `mmvq` decode kernel.
pub fn mmvq_block_elems(ty: tllm_gguf::GgmlType) -> Option<u32> {
    MMVQ_TYPES.iter().find(|(t, _, _)| *t == ty).map(|(_, _, qk)| *qk)
}

/// Resolved `mmvq_<type>_m{1,2,4,8}` / `mmvq_ids_<type>` entry points.
struct MmvqFns {
    dense: Vec<[CudaFunction; 4]>,
    #[allow(dead_code)]
    ids: Vec<CudaFunction>,
    fp8: Option<CudaFunction>,
    /// Decode-once multi-column kernels `mmvqm_<type>_m{2,4,8,16}` per `MMVQ_TYPES` index (`None` for types
    /// without one, or when the PTX predates `mmvq_mc.rs`).
    mc: Vec<Option<[CudaFunction; 4]>>,
}

impl MmvqFns {
    fn load(module: &Arc<CudaModule>) -> Option<Self> {
        if std::env::var("TLLM_MMVQ").is_ok_and(|v| v == "0" || v == "off") {
            return None;
        }
        let mut dense = Vec::new();
        let mut ids = Vec::new();
        for (_, n, _) in MMVQ_TYPES {
            dense.push([
                module.load_function(&format!("mmvq_{n}_m1")).ok()?,
                module.load_function(&format!("mmvq_{n}_m2")).ok()?,
                module.load_function(&format!("mmvq_{n}_m4")).ok()?,
                module.load_function(&format!("mmvq_{n}_m8")).ok()?,
            ]);
            ids.push(module.load_function(&format!("mmvq_ids_{n}")).ok()?);
        }
        let mc_off = std::env::var("TLLM_MMVQ_MC").is_ok_and(|v| v == "0" || v == "off");
        let mc = MMVQ_TYPES
            .iter()
            .map(|(_, n, _)| {
                if mc_off {
                    return None;
                }
                Some([
                    module.load_function(&format!("mmvqm_{n}_m2")).ok()?,
                    module.load_function(&format!("mmvqm_{n}_m4")).ok()?,
                    module.load_function(&format!("mmvqm_{n}_m8")).ok()?,
                    module.load_function(&format!("mmvqm_{n}_m16")).ok()?,
                ])
            })
            .collect();
        Some(Self { dense, ids, fp8: module.load_function("gemv_fp8_e4m3_f32").ok(), mc })
    }
}

impl Kernels {
    /// Load the module on `ctx` and resolve every entry point. Fails loudly if the PTX
    /// and this host code have drifted out of sync (a renamed/removed kernel).
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module: Arc<CudaModule> = ctx.load_module(Ptx::from_src(KERNELS_PTX)).context("JIT-load common-ops PTX")?;
        let f = |name: &str| module.load_function(name).with_context(|| format!("kernel `{name}` missing from PTX"));

        // Ampere+ (CC ≥ 8.0) additionally gets the bf16 & int8 (`i8mm`) tensor-core GEMMs from
        // the sm_80 module. On Turing we skip it entirely and fall back cleanly.
        let (cc_major, _cc_minor) = ctx.compute_capability().unwrap_or((0, 0));
        let m80: Option<Arc<CudaModule>> = if cc_major >= 8 {
            let mut ptx_sm80 = KERNELS_PTX_SM80.to_string();
            for entry in ["gemm_w8a8_ws_q8_128x128", "gemm_w8a8_ws_mx_128x128"] {
                patch_launch_bounds(&mut ptx_sm80, entry, 512, 1);
            }
            for entry in [
                "gemm_w8a8_ac_q8_128x64",
                "gemm_w8a8_ac_mx_128x64",
                "gemm_w8a8_ac_q8_128x32",
                "gemm_w8a8_ac_mx_128x32",
                "moe_w8a8_ac_split_q8_128x64",
                "moe_w8a8_ac_split_mx_128x64",
                "moe_w8a8_ac_split_q8_128x32",
                "moe_w8a8_ac_split_mx_128x32",
                "gemma_mm_repacked_128x64",
            ] {
                patch_launch_bounds(&mut ptx_sm80, entry, 256, 2);
            }
            ctx.load_module(Ptx::from_src(ptx_sm80))
                .map_err(|e| tracing::warn!("sm_80 PTX module failed to load ({e}); tensor-core kernels disabled"))
                .ok()
        } else {
            None
        };
        let flash_prefill_mma = [
            "flash_prefill_mma_hd128_f32",
            "flash_prefill_mma_hd256_f32",
            "flash_prefill_mma_hd512_f32",
            "flash_prefill_mma_hd64_f32",
        ]
        .map(|n| m80.as_ref().and_then(|m| m.load_function(n).ok()));
        let gemm_pipe = if cc_major >= 8 && !std::env::var("TLLM_GEMM_PIPE").is_ok_and(|v| v == "0" || v == "off") {
            m80.as_ref().and_then(|m| {
                let gemm = m.load_function("gemm_bf16_pipe_f32").ok()?;
                gemm.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    GEMM_PIPE_SMEM as i32,
                )
                .ok()?;
                let gemm256 = if std::env::var("TLLM_GEMM_PIPE256").is_ok_and(|v| v == "0") {
                    None
                } else {
                    m.load_function("gemm_bf16_pipe256_f32").ok().filter(|f| {
                        f.set_attribute(
                            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            GEMM_PIPE256_SMEM as i32,
                        )
                        .is_ok()
                    })
                };
                let gemm256_f16 = gemm256.as_ref().and_then(|_| {
                    m.load_function("gemm_f16_pipe256_f32").ok().filter(|f| {
                        f.set_attribute(
                            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            GEMM_PIPE256_SMEM as i32,
                        )
                        .is_ok()
                    })
                });
                Some(GemmPipeFns {
                    gemm,
                    gemm256,
                    gemm256_f16,
                    cvt_f16: m.load_function("cvt_f32_f16_f32").ok(),
                    cvt: m.load_function("cvt_f32_bf16_f32").ok()?,
                    deq_q4k: m.load_function("dequant_q4_k_bf16_f32").ok()?,
                    deq_q6k: m.load_function("dequant_q6_k_bf16_f32").ok()?,
                    deq_q4_0: m.load_function("dequant_q4_0_bf16_f32").ok(),
                    deq_q4_1: m.load_function("dequant_q4_1_bf16_f32").ok(),
                    deq_mxfp4: m.load_function("dequant_mxfp4_bf16_f32").ok(),
                    deq_nvfp4: m.load_function("dequant_nvfp4_bf16_f32").ok(),
                    deq_iq: m.load_function("dequant_iq_bf16_f32").ok(),
                    deq_iq_q8: if std::env::var("TLLM_IQ_W8A8").is_ok_and(|v| v == "0") {
                        None
                    } else {
                        m.load_function("dequant_iq_q8_0_f32").ok()
                    },
                    min_m: std::env::var("TLLM_GEMM_PIPE_MIN_M").ok().and_then(|v| v.parse().ok()).unwrap_or(33),
                })
            })
        } else {
            None
        };
        let (gemm_bf16_mma, gemm_gguf_mma, gemm_gguf_mma_tiled, gemm_int8_mma_tiled, w8a8) = if cc_major >= 8 {
            match m80.clone() {
                Some(m80) => {
                    let w8a8: Option<Vec<CudaFunction>> =
                        W8A8_TILES.iter().map(|t| m80.load_function(t.name).ok()).collect();
                    (
                        m80.load_function("gemm_bf16_f32_mma").ok(),
                        m80.load_function("gemm_gguf_mma_f32").ok(),
                        m80.load_function("gemm_gguf_mma_tiled_f32").ok(),
                        m80.load_function("gemm_int8_mma_tiled_f32").ok(),
                        w8a8.and_then(|v| v.try_into().ok()),
                    )
                }
                None => (None, None, None, None, None),
            }
        } else {
            (None, None, None, None, None)
        };
        let flash_sparse_mma = if std::env::var("TLLM_DSA_MMA").is_ok_and(|v| v == "0" || v == "off") {
            [None, None]
        } else {
            ["flash_sparse_mma_hd128_f32", "flash_sparse_mma_hd256_f32"]
                .map(|n| m80.as_ref().and_then(|m| m.load_function(n).ok()))
        };
        let flash_prefill_mma = if std::env::var("TLLM_FLASH_MMA").is_ok_and(|v| v == "0" || v == "off") {
            [None, None, None, None]
        } else {
            flash_prefill_mma
        };
        let moe_w8a8 = if std::env::var("TLLM_MOE_W8A8").is_ok_and(|v| v == "0" || v == "off") {
            None
        } else {
            m80.as_ref().and_then(|m| m.load_function("moe_w8a8_r256_t32").ok())
        };
        let moe_w8a8_tiled =
            if moe_w8a8.is_none() || std::env::var("TLLM_MOE_W8A8_TILED").is_ok_and(|v| v == "0" || v == "off") {
                None
            } else {
                m80.as_ref().and_then(|m| {
                    let fn_t = m.load_function("moe_w8a8_tiled_128x32").ok()?;
                    fn_t.set_attribute(
                        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        w8t_smem(128, 32, 4) as i32,
                    )
                    .ok()?;
                    Some(fn_t)
                })
            };
        let w8a8 = if std::env::var("TLLM_W8A8").is_ok_and(|v| v == "0" || v == "off") { None } else { w8a8 };
        // The tiled prefill kernels need > 48 KB of dynamic shared memory (opt-in attribute).
        let w8a8_tiled: Option<[CudaFunction; W8A8_TILED.len()]> = match (&m80, &w8a8) {
            (Some(m80), Some(_)) if !std::env::var("TLLM_W8A8_TILED").is_ok_and(|v| v == "0" || v == "off") => {
                let v: Option<Vec<CudaFunction>> = W8A8_TILED
                    .iter()
                    .map(|t| {
                        let f = m80.load_function(t.name).ok()?;
                        f.set_attribute(
                            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            t.smem as i32,
                        )
                        .ok()?;
                        Some(f)
                    })
                    .collect();
                v.and_then(|v| v.try_into().ok())
            }
            _ => None,
        };
        let w8a8_ac: Option<W8a8AcKernels> = match (&m80, &w8a8) {
            (Some(m80), Some(_))
                if !std::env::var("TLLM_W8A8_AC").is_ok_and(|v| v == "0" || v == "off")
                    && !std::env::var("TLLM_W8A8_TILED").is_ok_and(|v| v == "0" || v == "off") =>
            {
                (|| {
                    let dense_ws_q8_128 = m80.load_function("gemm_w8a8_ws_q8_128x128").ok()?;
                    dense_ws_q8_128
                        .set_attribute(
                            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            w8t_smem(128, 128, 4) as i32,
                        )
                        .ok()?;
                    let dense_ws_mx_128 = m80.load_function("gemm_w8a8_ws_mx_128x128").ok()?;
                    dense_ws_mx_128
                        .set_attribute(
                            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            w8t_smem(128, 128, 4) as i32,
                        )
                        .ok()?;
                    Some(W8a8AcKernels {
                        dense_ws_q8_128,
                        dense_ws_mx_128,
                        dense_q8_64: m80.load_function("gemm_w8a8_ac_q8_128x64").ok()?,
                        dense_mx_64: m80.load_function("gemm_w8a8_ac_mx_128x64").ok()?,
                        dense_q8_32: m80.load_function("gemm_w8a8_ac_q8_128x32").ok()?,
                        dense_mx_32: m80.load_function("gemm_w8a8_ac_mx_128x32").ok()?,
                        moe_q8_64: m80.load_function("moe_w8a8_ac_split_q8_128x64").ok()?,
                        moe_mx_64: m80.load_function("moe_w8a8_ac_split_mx_128x64").ok()?,
                        moe_q8_32: m80.load_function("moe_w8a8_ac_split_q8_128x32").ok()?,
                        moe_mx_32: m80.load_function("moe_w8a8_ac_split_mx_128x32").ok()?,
                        moe_build_tiles_64: m80.load_function("moe_build_tiles_64_u32").ok()?,
                        quantize_split_q8: m80.load_function("quantize_split_q8_f32").ok()?,
                        moe_act_quant_split_q8_dev: m80.load_function("moe_act_quant_split_q8_dev_f32").ok()?,
                    })
                })()
            }
            _ => None,
        };
        let repack_q8: Option<RepackQ8Kernels> = m80.as_ref().and_then(|m80| {
            let mm_64 = m80.load_function("gemma_mm_repacked_128x64").ok()?;
            let sk_rp = [
                m80.load_function("gemma_sk_repacked_t16").ok()?,
                m80.load_function("gemma_sk_repacked_t32").ok()?,
                m80.load_function("gemma_sk_repacked_t64").ok()?,
            ];
            for (fun, smem) in
                [(&mm_64, REPACK64_SMEM), (&sk_rp[0], RSK_SMEM[0]), (&sk_rp[1], RSK_SMEM[1]), (&sk_rp[2], RSK_SMEM[2])]
            {
                fun.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                )
                .ok()?;
            }
            Some(RepackQ8Kernels {
                repack: m80.load_function("gemma_repack_q8_0").ok()?,
                quant_split: m80.load_function("gemma_quant_split_q8").ok()?,
                mm_64,
                gemv: [
                    m80.load_function("gemma_gemv_repacked_m1").ok()?,
                    m80.load_function("gemma_gemv_repacked_m2").ok()?,
                    m80.load_function("gemma_gemv_repacked_m4").ok()?,
                    m80.load_function("gemma_gemv_repacked_m8").ok()?,
                ],
                sk_rp,
                sk_red: m80.load_function("gemma_k_splitk_reduce").ok()?,
            })
        });

        let num_sms = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_or(1, |v| v.max(1) as u32);
        let stream = ctx.default_stream();
        // Persistent split-K / Split-KV partials scratch (fixed pointer, capture-safe).
        let partials = stream.alloc_zeros::<f32>(PARTIALS_CAP)?;
        let act_b8 = stream.alloc_zeros::<u8>(16 * (65536 / 32) * 40)?;
        let act_w8a8 = std::sync::Mutex::new(stream.alloc_zeros::<u8>(W8A8_ACT_INIT)?);
        let up_w8a8 = std::sync::Mutex::new(stream.alloc_zeros::<f32>(8 * 65536)?);

        Ok(Self {
            stream: stream.clone(),
            partials,
            act_b8,
            add: f("add_f32")?,
            mul: f("mul_f32")?,
            add_assign: f("add_assign_f32")?,
            ar_seg_sum: f("ar_seg_sum_f32")?,
            ar_f32_to_bf16: f("ar_f32_to_bf16")?,
            ar_bf16_seg_sum: f("ar_bf16_seg_sum")?,
            ar_f32_to_q8: f("ar_f32_to_q8")?,
            ar_q8_seg_sum: f("ar_q8_seg_sum")?,
            ar_q8_to_f32: f("ar_q8_to_f32")?,
            ar_bf16_to_f32: f("ar_bf16_to_f32")?,
            mul_assign: f("mul_assign_f32")?,
            softcap: f("softcap_f32")?,
            silu: f("silu_f32")?,
            sigmoid: f("sigmoid_f32")?,
            depthwise_conv2: f("depthwise_conv2_f32")?,
            dflash2_conv: f("dflash2_conv_f32")?,
            sqrelu: f("sqrelu_f32")?,
            rms_norm: f("rms_norm_f32")?,
            embed_gather: f("embed_gather_f32")?,
            dequant_q8_0: f("dequant_q8_0_f32")?,
            dequant_mxfp4: f("dequant_mxfp4_f32")?,
            gemm_q8_0: f("gemm_q8_0_f32")?,
            gemm_q8_0_reg: f("gemm_q8_0_f32_reg")?,
            gemv_q8_0: f("gemv_q8_0_f32")?,
            gemv_q8_0_warp: f("gemv_q8_0_warp_f32")?,
            gemv_q8_0_splitk: f("gemv_q8_0_splitk_f32")?,
            gemm_q8_0_b8: f("gemm_q8_0_b8_f32")?,
            gemv_combine: f("gemv_combine_f32")?,
            ffn_gate_up_gelu_q8: f("ffn_gate_up_gelu_q8_f32")?,
            ffn_gate_up_silu_q8: f("ffn_gate_up_silu_q8_f32")?,
            ffn_gate_up_silu_q8_warp: f("ffn_gate_up_silu_q8_warp_f32")?,
            gemv_f32: f("gemv_f32_f32")?,
            ple_gate: f("ple_gate_f32")?,
            rms_norm_add: f("rms_norm_add_f32")?,
            gemm_mxfp4: f("gemm_mxfp4_f32")?,
            gemm_bf16: f("gemm_bf16_f32")?,
            gemm_bf16_tiled: f("gemm_bf16_f32_tiled")?,
            gemm_bf16_reg: f("gemm_bf16_f32_reg")?,
            gemm_bf16_mma,
            gemm_f32: f("gemm_f32_f32")?,
            rope: f("rope_interleaved_f32")?,
            rope_neox: f("rope_neox_f32")?,
            gelu_tanh: f("gelu_tanh_f32")?,
            scale: f("scale_f32")?,
            attn_causal: f("attn_causal_f32")?,
            attn_online: f("attn_online_f32")?,
            attn_gqa_window: f("attn_gqa_window_f32")?,
            attn_gqa_window_kv: f("attn_gqa_window_kv_f32")?,
            attn_gqa_window_kv_dyn: f("attn_gqa_window_kv_dyn_f32")?,
            attn_decode: f("attn_decode_f32")?,
            attn_decode_dyn: f("attn_decode_dyn_f32")?,
            attn_decode_batched: f("attn_decode_batched_f32")?,
            kv_append_batched: f("kv_append_batched_f32")?,
            kv_append_dyn: f("kv_append_dyn_f32")?,
            l2norm_rows: f("l2norm_rows_f32")?,
            rope_2d_neox: f("rope_2d_neox_f32")?,
            im2col_patch: f("im2col_patch_f32")?,
            avg_pool_2d: f("avg_pool_2d_f32")?,
            clamp: f("clamp_f32")?,
            attn_full: f("attn_full_f32")?,
            quantize_act_q8: f("quantize_act_q8_f32")?,
            gemv_q8_0_dp4a: f("gemv_q8_0_dp4a_f32")?,
            gemv_q8_0_v4: if std::env::var("TLLM_GEMV_V4").is_ok_and(|v| v == "0") {
                None
            } else {
                (|| {
                    Some([
                        module.load_function("gemv_q8_0_v4_m1").ok()?,
                        module.load_function("gemv_q8_0_v4_m2").ok()?,
                        module.load_function("gemv_q8_0_v4_m4").ok()?,
                        module.load_function("gemv_q8_0_v4_m8").ok()?,
                        module.load_function("gemv_q8_0_v4_m16").ok()?,
                    ])
                })()
            },
            gemv_mxfp4_v4: if std::env::var("TLLM_GEMV_V4").is_ok_and(|v| v == "0") {
                None
            } else {
                (|| {
                    Some([
                        module.load_function("gemv_mxfp4_v4_m1").ok()?,
                        module.load_function("gemv_mxfp4_v4_m2").ok()?,
                        module.load_function("gemv_mxfp4_v4_m4").ok()?,
                        module.load_function("gemv_mxfp4_v4_m8").ok()?,
                        module.load_function("gemv_mxfp4_v4_m16").ok()?,
                    ])
                })()
            },
            gemv_q4_0_dp4a: f("gemv_q4_0_dp4a_f32")?,
            gemv_w4_b8: if std::env::var("TLLM_W4_B8").is_ok_and(|v| v == "0") {
                None
            } else {
                f("gemv_w4_b8_f32").ok()
            },
            gemv_q5_0_dp4a: f("gemv_q5_0_dp4a_f32")?,
            gemv_mxfp4_dp4a: f("gemv_mxfp4_dp4a_f32")?,
            gemv_q4_k_dp4a: f("gemv_q4_k_dp4a_f32")?,
            gemv_q5_k_dp4a: f("gemv_q5_k_dp4a_f32")?,
            gemv_q6_k_dp4a: f("gemv_q6_k_dp4a_f32")?,
            gemv_gguf: f("gemv_gguf_f32")?,
            gemm_gguf_b8: f("gemm_gguf_b8_f32")?,
            gemm_gguf_reg: f("gemm_gguf_reg_f32")?,
            gemm_gguf_mma,
            gemm_gguf_mma_tiled,
            gemm_int8_mma_tiled,
            gemm_pipe,
            gemm_pipe_scratch: std::sync::OnceLock::new(),
            iq_q8_scratch: std::sync::OnceLock::new(),
            w8a8,
            w8a8_tiled,
            w8a8_ac,
            repack_q8,
            num_sms,
            act_w8a8,
            scratch_epoch: std::sync::atomic::AtomicU64::new(0),
            up_w8a8,
            gated_act_mul: f("gated_act_mul_f32")?,
            moe_w8a8,
            moe_w8a8_tiled,
            moe_scratch: std::sync::Mutex::new(None),
            moe_build_tiles: f("moe_build_tiles_u32")?,
            moe_act: f("moe_act_f32")?,
            moe_act_quant_q8_dev: f("moe_act_quant_q8_dev_f32")?,
            moe_pair_reduce: f("moe_pair_reduce_f32")?,
            gemm_fw_smallm: f("gemm_fw_smallm_f32")?,
            paged_attn_decode_gqa: [
                f("paged_attn_decode_gqa_d128")?,
                f("paged_attn_decode_gqa_d256")?,
                f("paged_attn_decode_gqa_d512")?,
            ],
            embed_gather_gguf: f("embed_gather_gguf_f32")?,
            ffn_gate_up_gguf: f("ffn_gate_up_gguf_f32")?,
            ffn_gate_up_dp4a_b8: f("ffn_gate_up_dp4a_b8_f32")?,
            bias_add_rows: f("bias_add_rows_f32")?,
            layer_norm: f("layer_norm_f32")?,
            rope_partial: f("rope_partial_f32")?,
            argmax_rows: f("argmax_rows_f32")?,
            paged_kv_write: f("paged_kv_write_f32")?,
            paged_attn_decode: f("paged_attn_decode_f32")?,
            paged_attn_decode_part: f("paged_attn_decode_part_f32")?,
            paged_attn_decode_reduce: f("paged_attn_decode_reduce_f32")?,
            paged_attn_prefill: f("paged_attn_prefill_f32")?,
            paged_flash_prefill: f("paged_flash_prefill_f32")?,
            flash_prefill_mma,
            flash_sparse_mma,
            causal_conv1d_step: f("causal_conv1d_step_f32")?,
            gated_delta_step: f("gated_delta_step_f32")?,
            gdp_fused_tokens: f("gdp_fused_tokens_f32")?,
            gdp_prep_tokens: f("gdp_prep_tokens_f32")?,
            gdp_conv_state_commit: f("gdp_conv_state_commit_f32")?,
            gdp_scan_cols: f("gdp_scan_cols_f32")?,
            dsa_index_write_fp8: f("dsa_index_write_fp8_f32")?,
            dsa_index_score_fp8: f("dsa_index_score_fp8_f32")?,
            dsa_index_multihead_score_fp8: f("dsa_index_multihead_score_fp8_f32")?,
            dsa_topk_select: f("dsa_topk_select_u32")?,
            dsa_topk_select_rows: f("dsa_topk_select_rows_u32")?,
            dsa_index_score_rows_fp8: f("dsa_index_score_rows_fp8_f32")?,
            dsa_index_score_seqs_fp8: f("dsa_index_score_seqs_fp8_f32")?,
            paged_attn_dsa_sparse_rows: f("paged_attn_dsa_sparse_rows_f32")?,
            paged_attn_dsa_sparse_reduce: f("paged_attn_dsa_sparse_reduce_f32")?,
            paged_attn_dsa_sparse: f("paged_attn_dsa_sparse_f32")?,
            hyper_connect_mix: f("hyper_connect_mix_f32")?,
            nc_hc_read: f("nc_hc_read_f32")?,
            nc_hc_read_norm: f("nc_hc_read_norm_f32")?,
            nc_hc_read_norm_quant_q8: f("nc_hc_read_norm_quant_q8_f32")?,
            nc_hc_write: f("nc_hc_write_f32")?,
            nc_moe_group_active: f("nc_moe_group_active_u32")?,
            nc_dsa_score_rows_dev: f("nc_dsa_score_rows_dev_fp8_f32")?,
            gdp_gate_norm_quant_q8: f("gdp_gate_norm_quant_q8_f32")?,
            shm_write: f("shm_write_f32")?,
            shm_allreduce_sum: f("shm_allreduce_sum_f32")?,
            custom_allreduce_1stage: f("custom_allreduce_1stage_f32")?,
            custom_allreduce_1stage_bf16: f("custom_allreduce_1stage_bf16")?,
            custom_allreduce_2stage_bf16: f("custom_allreduce_2stage_bf16")?,
            custom_allreduce_push_1stage_bf16: f("custom_allreduce_push_1stage_bf16")?,
            custom_allreduce_push_2stage_bf16: f("custom_allreduce_push_2stage_bf16")?,
            rms_norm_quantize_q8: f("rms_norm_quantize_q8_f32")?,
            rms_norm_add_quantize_q8: f("rms_norm_add_quantize_q8_f32")?,
            gated_mlp_split: f("gated_mlp_split_f32")?,
            gated_mlp_split_quant_q8: f("gated_mlp_split_quant_q8_f32")?,
            split2_rows: f("split2_rows_f32")?,
            split3_rows: f("split3_rows_f32")?,
            split4_rows: f("split4_rows_f32")?,
            argmax_rows_val: f("argmax_rows_val_f32")?,
            gumbel_max_rows: f("gumbel_max_rows_f32")?,
            sample_candidates: module.load_function("sample_candidates_f32").ok(),
            gemm_dp4a_b8: f("gemm_dp4a_b8_f32")?,
            ple_extract_layer: f("ple_extract_layer_f32")?,
            ple_transpose: f("ple_transpose_f32")?,
            gdp_gate_silu_mul: f("gdp_gate_silu_mul_f32")?,
            mul_rows: f("mul_rows_f32")?,
            strided_copy_rows: f("strided_copy_rows_f32")?,
            moe_route_topk: f("moe_route_topk_f32")?,
            moe_sharded_up_act: f("moe_sharded_up_act_f32")?,
            moe_quantize_inter_q8: f("moe_quantize_inter_q8_f32")?,
            moe_sharded_down_accum: f("moe_sharded_down_accum_f32")?,
            moe_group_local_experts: f("moe_group_local_experts_u32")?,
            moe_grouped_up_act: f("moe_grouped_up_act_f32")?,
            moe_grouped_down_accum: f("moe_grouped_down_accum_f32")?,
            moe_grouped_up_v4: f("moe_grouped_up_v4_f32")?,
            moe_grouped_down_v4: f("moe_grouped_down_v4_f32")?,
            mmvq: MmvqFns::load(&module),
            mmq_iq: MMVQ_TYPES
                .iter()
                .map(|(_, n, _)| {
                    if std::env::var("TLLM_MMQ_IQ").is_ok_and(|v| v == "0" || v == "off") {
                        return None;
                    }
                    let m = m80.as_ref()?;
                    Some([
                        m.load_function(&format!("mmq_{n}_nt1")).ok()?,
                        m.load_function(&format!("mmq_{n}_nt2")).ok()?,
                        m.load_function(&format!("mmq_{n}_nt4")).ok()?,
                        m.load_function(&format!("mmq_{n}_nt8")).ok()?,
                    ])
                })
                .collect(),
        })
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Rebind these kernels to launch on `s` (same context). Used to put a decode on a
    /// dedicated, capturable stream for CUDA-graph replay (the null/default stream can't be
    /// captured).
    pub fn set_stream(&mut self, s: Arc<CudaStream>) {
        self.stream = s;
    }

    /// Generation counter of the internal scratch buffers: changes when one is reallocated, which
    /// invalidates any CUDA graph captured while it had the previous value.
    pub fn scratch_epoch(&self) -> u64 {
        self.scratch_epoch.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `out = a + b`, elementwise.
    pub fn add(&self, out: &mut CudaSlice<f32>, a: &CudaSlice<f32>, b: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.add);
        lb.arg(out).arg(a).arg(b).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `out = a * b`, elementwise.
    pub fn mul(&self, out: &mut CudaSlice<f32>, a: &CudaSlice<f32>, b: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.mul);
        lb.arg(out).arg(a).arg(b).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `x += y`, in place (residual add).
    pub fn add_assign(&self, x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.add_assign);
        lb.arg(x).arg(y).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `dst[dst_off + i] += sum_{j < nsrc} src[j * seg + i]` for `i < seg`.
    pub fn ar_seg_sum(
        &self,
        dst: &mut CudaSlice<f32>,
        dst_off: u32,
        src: &CudaSlice<f32>,
        nsrc: u32,
        seg: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_seg_sum);
        lb.arg(dst).arg(&dst_off).arg(src).arg(&nsrc).arg(&seg);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(seg)) }?;
        Ok(())
    }

    /// `dst[i] = bf16(src[src_off + i])`, `i < n`.
    pub fn ar_f32_to_bf16(&self, dst: &mut CudaSlice<u16>, src: &CudaSlice<f32>, src_off: u32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_f32_to_bf16);
        lb.arg(dst).arg(src).arg(&src_off).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Host-staged bf16 all-reduce segment sum (see `ar_bf16_seg_sum` kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn ar_bf16_seg_sum(
        &self,
        own: &mut CudaSlice<f32>,
        own_off: u32,
        recv: &CudaSlice<u16>,
        nsrc: u32,
        seg: u32,
        send: &mut CudaSlice<u16>,
        send_off: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_bf16_seg_sum);
        lb.arg(own).arg(&own_off).arg(recv).arg(&nsrc).arg(&seg).arg(send).arg(&send_off);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(seg)) }?;
        Ok(())
    }

    /// Int8 all-reduce wire format: `q[i] = q8(src[src_off + i])`, block scales at byte
    /// `scale_off` of `q` (see the `ar_f32_to_q8` kernel). `n % 32 == 0`.
    pub fn ar_f32_to_q8(
        &self,
        q: &mut CudaSlice<u16>,
        scale_off: u32,
        src: &CudaSlice<f32>,
        src_off: u32,
        n: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_f32_to_q8);
        lb.arg(q).arg(&scale_off).arg(src).arg(&src_off).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Int8 all-reduce segment sum (see the `ar_q8_seg_sum` kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn ar_q8_seg_sum(
        &self,
        own: &mut CudaSlice<f32>,
        own_off: u32,
        recv: &CudaSlice<u16>,
        recv_scale_off: u32,
        nsrc: u32,
        seg: u32,
        send: &mut CudaSlice<u16>,
        send_off: u32,
        send_scale_off: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_q8_seg_sum);
        lb.arg(own)
            .arg(&own_off)
            .arg(recv)
            .arg(&recv_scale_off)
            .arg(&nsrc)
            .arg(&seg)
            .arg(send)
            .arg(&send_off)
            .arg(&send_scale_off);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(seg)) }?;
        Ok(())
    }

    /// `dst[dst_off + i] = deq(q[i])`, `i < n` (int8 wire format, scales at byte `scale_off`).
    pub fn ar_q8_to_f32(
        &self,
        dst: &mut CudaSlice<f32>,
        dst_off: u32,
        q: &CudaSlice<u16>,
        scale_off: u32,
        n: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_q8_to_f32);
        lb.arg(dst).arg(&dst_off).arg(q).arg(&scale_off).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `dst[dst_off + i] = f32(src[i])`, `i < n`.
    pub fn ar_bf16_to_f32(&self, dst: &mut CudaSlice<f32>, dst_off: u32, src: &CudaSlice<u16>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ar_bf16_to_f32);
        lb.arg(dst).arg(&dst_off).arg(src).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `x *= y`, in place (SwiGLU gate·up).
    pub fn mul_assign(&self, x: &mut CudaSlice<f32>, y: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.mul_assign);
        lb.arg(x).arg(y).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// In-place soft-cap `cap * tanh(x / cap)`.
    pub fn softcap(&self, x: &mut CudaSlice<f32>, cap: f32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.softcap);
        lb.arg(x).arg(&cap).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// In-place `x[i] = silu(x[i])` (SwiGLU gate activation; aliases the kernel's in/out).
    pub fn silu_inplace(&self, x: &mut CudaSlice<f32>, n: u32) -> Result<()> {
        let xr: &CudaSlice<f32> = x;
        let mut lb = self.stream.launch_builder(&self.silu);
        lb.arg(xr).arg(xr).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// In-place `x[i] = relu(x[i])^2` with optional tanh clamp (`NemoChonk` FFN/MoE).
    pub fn sqrelu_inplace(&self, x: &mut CudaSlice<f32>, clamp: f32, n: u32) -> Result<()> {
        let xr: &CudaSlice<f32> = x;
        let mut lb = self.stream.launch_builder(&self.sqrelu);
        lb.arg(xr).arg(xr).arg(&clamp).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// In-place `x[i] = sigmoid(x[i])` (Muse Glimmer attention-output gate).
    pub fn sigmoid_inplace(&self, x: &mut CudaSlice<f32>, n: u32) -> Result<()> {
        let xr: &CudaSlice<f32> = x;
        let mut lb = self.stream.launch_builder(&self.sigmoid);
        lb.arg(xr).arg(xr).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Depthwise causal short conv (kernel 2) over `x[t_n, hidden]` with per-channel taps
    /// `w[hidden, 2]` and carried state `prev[hidden]`; writes `y[t_n, hidden]`. DFlash short conv.
    pub fn depthwise_conv2(
        &self,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        prev: &CudaSlice<f32>,
        t_n: u32,
        hidden: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.depthwise_conv2);
        lb.arg(y).arg(x).arg(w).arg(prev).arg(&t_n).arg(&hidden);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(t_n * hidden)) }?;
        Ok(())
    }

    /// DFlash2 dynamic grouped causal conv over `n_tokens / block` draft blocks (see the
    /// `dflash2_conv_f32` kernel). `dynamic` is `[n_tokens, 2 * kernel * hidden / group]`,
    /// `base` is `[2, kernel, hidden]`, `side` 0 (input conv) or 1 (output conv).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_conv(
        &self,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        dynamic: &CudaSlice<f32>,
        base: &CudaSlice<f32>,
        n_tokens: u32,
        hidden: u32,
        block: u32,
        kernel: u32,
        group: u32,
        side: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.dflash2_conv);
        lb.arg(y)
            .arg(x)
            .arg(dynamic)
            .arg(base)
            .arg(&n_tokens)
            .arg(&hidden)
            .arg(&block)
            .arg(&kernel)
            .arg(&group)
            .arg(&side);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * hidden)) }?;
        Ok(())
    }

    /// `out = silu(x)`.
    pub fn silu(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.silu);
        lb.arg(out).arg(x).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `out = relu(x)^2` with optional tanh clamp (`clamp <= 0` disables it).
    pub fn squared_relu(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, clamp: f32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.sqrelu);
        lb.arg(out).arg(x).arg(&clamp).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// RMSNorm each row of `x` (`n_rows × dim`) into `out`, scaled by `w` (`dim`).
    pub fn rms_norm(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.rms_norm);
        lb.arg(out).arg(x).arg(w).arg(&eps).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Gather `n_ids` rows of width `dim` from `table` by `ids` into `out`.
    pub fn embed_gather(
        &self,
        out: &mut CudaSlice<f32>,
        table: &CudaSlice<f32>,
        ids: &CudaSlice<u32>,
        dim: u32,
        n_ids: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.embed_gather);
        lb.arg(out).arg(table).arg(ids).arg(&dim).arg(&n_ids);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_ids * dim)) }?;
        Ok(())
    }

    /// Dequantize `n_blocks` Q8_0 blocks (34 B each) → `n_blocks*32` f32.
    pub fn dequant_q8_0(&self, out: &mut CudaSlice<f32>, blocks: &CudaSlice<u8>, n_blocks: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.dequant_q8_0);
        lb.arg(out).arg(blocks).arg(&n_blocks);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_blocks)) }?;
        Ok(())
    }

    /// Dequantize `n_blocks` MXFP4 blocks (17 B each) → `n_blocks*32` f32.
    pub fn dequant_mxfp4(&self, out: &mut CudaSlice<f32>, blocks: &CudaSlice<u8>, n_blocks: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.dequant_mxfp4);
        lb.arg(out).arg(blocks).arg(&n_blocks);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_blocks)) }?;
        Ok(())
    }

    /// `y[m, n_out] = x[m, n_in] · Wᵀ` with Q8_0 weights (`w`, row stride `(n_in/32)*34`
    /// bytes, output-major). `m == 1` is the decode GEMV.
    pub fn gemm_q8_0(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        // Decode (`m == 1`) with `n_in % 32 == 0`: use 4-warp zero-smem `dp4a`!
        if m == 1 {
            if n_in.is_multiple_of(32) && n_in <= 65536 {
                let n_blocks = n_in / 32;
                let q_cfg = LaunchConfig {
                    grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
                lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb_q.launch(q_cfg) }?;

                let mut lb = self.stream.launch_builder(&self.gemv_q8_0_dp4a);
                lb.arg(y).arg(w).arg(&self.act_b8).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
                return Ok(());
            }
            let mut lb = self.stream.launch_builder(&self.gemv_q8_0_warp);
            lb.arg(y).arg(w).arg(x).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_rows(n_out)) }?;
            return Ok(());
        }
        // Ampere+ (`sm_80+`): dispatch bank-conflict-free 8-lane-coalesced W8A16 BF16 Tensor-Core GEMM!
        if m > 8 {
            if let Some(fn_tiled) = &self.gemm_gguf_mma_tiled {
                let tid = tllm_gguf::GgmlType::Q8_0 as u32;
                let mut lb = self.stream.launch_builder(fn_tiled);
                lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(grid_gemm_mma_tiled(m, n_out)) }?;
                return Ok(());
            }
        }
        // Small-m batched decode (`2 <= m <= 8` with `n_in % 32 == 0`): 4-warp zero-smem `dp4a`!
        if (2..=8).contains(&m) && n_in.is_multiple_of(32) && n_in <= 65536 {
            let n_blocks = m * (n_in / 32);
            let q_cfg = LaunchConfig {
                grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
            lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_q.launch(q_cfg) }?;

            let tid = tllm_gguf::GgmlType::Q8_0 as u32;
            let mut lb = self.stream.launch_builder(&self.gemm_dp4a_b8);
            lb.arg(y).arg(w).arg(&self.act_b8).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
            return Ok(());
        }
        // Fallback small-m batched decode (`2 <= m <= 32` on `sm_75` or `n_in > 65536`):
        if (2..=32).contains(&m) {
            let mut row = 0u32;
            while row < m {
                let rows = (m - row).min(8);
                let mut lb = self.stream.launch_builder(&self.gemm_q8_0_b8);
                lb.arg(&mut *y).arg(w).arg(x).arg(&row).arg(&rows).arg(&n_in).arg(&n_out);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(grid_rows(n_out)) }?;
                row += rows;
            }
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.gemm_q8_0_reg);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_gemm_reg(m, n_out)) }?;
        Ok(())
    }

    /// Same as [`gemm_q8_0`](Self::gemm_q8_0) with MXFP4 weights (row stride `(n_in/32)*17`).
    pub fn gemm_mxfp4(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemm_mxfp4);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(m * n_out)) }?;
        Ok(())
    }

    /// Same as [`gemm_q8_0`](Self::gemm_q8_0) with BF16 weights (row stride `n_in*2`).
    pub fn gemm_bf16(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        // Decode (m=1) is a GEMV: use the coalesced 256-thread GGUF GEMV.
        if m == 1 {
            let tid = tllm_gguf::GgmlType::BF16 as u32;
            let mut lb = self.stream.launch_builder(&self.gemv_gguf);
            lb.arg(y).arg(w).arg(x).arg(&n_in).arg(&n_out).arg(&tid);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_rows(n_out)) }?;
            return Ok(());
        }
        // Register-blocked FP32-activation GEMM: preserves exact <1e-4 parity for BF16 embedding models!
        let mut lb = self.stream.launch_builder(&self.gemm_bf16_reg);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_gemm_reg(m, n_out)) }?;
        Ok(())
    }

    /// Is the bf16 tensor-core GEMM available (GPU is Ampere+)?
    pub fn has_mma(&self) -> bool {
        self.gemm_bf16_mma.is_some()
    }

    /// True when the W8A8 int8 tensor-core GEMM can run `ty` weights at this `n_in`.
    pub fn w8a8_supports(&self, ty: tllm_gguf::GgmlType, n_in: u32) -> bool {
        self.w8a8.is_some()
            && n_in.is_multiple_of(32)
            && matches!(ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4)
    }

    /// Pick the W8A8 tile for an `m × n_out` problem: maximise SM fill for small `m` (decode),
    /// maximise fragment reuse for large `m` (prefill). `TLLM_W8A8_TILE=<idx>` forces one.
    pub fn w8a8_pick_tile(&self, m: u32, n_out: u32) -> usize {
        if let Some(i) = std::env::var("TLLM_W8A8_TILE").ok().and_then(|v| v.parse::<usize>().ok()) {
            return i.min(W8A8_TILES.len() - 1);
        }
        match m {
            0..=8 => 0,
            9..=16 => 1,
            17..=32 => 2,
            33..=64 => 3,
            _ => {
                // Prefill: big tiles once there are enough CTAs to fill the GPU.
                let ctas_128 = n_out.div_ceil(128) * m.div_ceil(64);
                if ctas_128 >= 256 {
                    5
                } else {
                    4
                }
            }
        }
    }

    /// `y[m, n_out] = x[m, n_in] · Wᵀ` on int8 tensor cores (`Q8_0` / `MXFP4` weights).
    /// Quantizes `x` to `ActQ8` once (per-32 symmetric int8, like llama.cpp's MMQ), then runs the
    /// swapped-orientation `mma.m16n8k32.s8` kernel. Caller must check [`Self::w8a8_supports`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        if self.w8a8.is_none() {
            anyhow::bail!("W8A8 GEMM needs sm_80+");
        }
        let n_blocks = m * (n_in / 32);
        let need = n_blocks as usize * 40;
        let mut act = self.act_w8a8.lock().unwrap();
        if act.len() < need {
            *act = self.stream.alloc_zeros::<u8>(need.next_power_of_two())?;
            self.scratch_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let q_cfg =
            LaunchConfig { grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
        lb_q.arg(&*act).arg(x).arg(&n_blocks);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb_q.launch(q_cfg) }?;
        self.gemm_w8a8_auto(y, w, &act, m, n_in, n_out, ty)
    }

    /// Run the W8A8 GEMM on already-quantized `ActQ8` activations, picking the smem-staged
    /// prefill kernel for large `m` and the register-direct tiles otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_auto(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        if let Some(bn) = self.w8a8_ac_pick(m, n_in, n_out) {
            return self.gemm_w8a8_ac_act(y, w, x_act, m, n_in, n_out, ty, bn);
        }
        if let Some(t) = self.w8a8_tiled_pick(m, n_in, n_out) {
            return self.gemm_w8a8_tiled_act(y, w, x_act, m, n_in, n_out, ty, t);
        }
        self.gemm_w8a8_act(y, w, x_act, m, n_in, n_out, ty, self.w8a8_pick_tile(m, n_out))
    }

    /// `(name, registers/thread, local_bytes, resident CTAs/SM)` of each loaded upgraded W8A8 kernel.
    pub fn w8a8_ac_info(&self) -> Vec<(&'static str, i32, i32, u32)> {
        let Some(ac) = &self.w8a8_ac else { return Vec::new() };
        let items: [(&'static str, &CudaFunction, u32, u32); 10] = [
            ("gemm_w8a8_ws_q8_128x128", &ac.dense_ws_q8_128, 512, w8t_smem(128, 128, 4)),
            ("gemm_w8a8_ws_mx_128x128", &ac.dense_ws_mx_128, 512, w8t_smem(128, 128, 4)),
            ("gemm_w8a8_ac_q8_128x64", &ac.dense_q8_64, 256, W8AC_SMEM_Q8_64),
            ("gemm_w8a8_ac_mx_128x64", &ac.dense_mx_64, 256, W8AC_SMEM_MX_64),
            ("gemm_w8a8_ac_q8_128x32", &ac.dense_q8_32, 256, W8AC_SMEM_Q8_32),
            ("gemm_w8a8_ac_mx_128x32", &ac.dense_mx_32, 256, W8AC_SMEM_MX_32),
            ("moe_w8a8_ac_split_q8_128x64", &ac.moe_q8_64, 256, W8AC_SPLIT_SMEM_Q8_64),
            ("moe_w8a8_ac_split_mx_128x64", &ac.moe_mx_64, 256, W8AC_SPLIT_SMEM_MX_64),
            ("moe_w8a8_ac_split_q8_128x32", &ac.moe_q8_32, 256, W8AC_SPLIT_SMEM_Q8_32),
            ("moe_w8a8_ac_split_mx_128x32", &ac.moe_mx_32, 256, W8AC_SPLIT_SMEM_MX_32),
        ];
        items
            .iter()
            .map(|&(name, f, thr, smem)| {
                let regs = f.num_regs().unwrap_or(-1);
                let loc = f.local_size_bytes().unwrap_or(0);
                let occ = f.occupancy_max_active_blocks_per_multiprocessor(thr, smem as usize, None).unwrap_or(0);
                (name, regs, loc, occ)
            })
            .collect()
    }

    /// Pick the upgraded W8A8 prefill tile (`128` = `ws_128x128`, `64` = `ac_128x64`, `32` = `ac_128x32`),
    /// or `None` to fall back.
    pub fn w8a8_ac_pick(&self, m: u32, n_in: u32, n_out: u32) -> Option<u32> {
        self.w8a8_ac.as_ref()?;
        if !n_in.is_multiple_of(64) || m < W8A8_TILED_MIN_M {
            return None;
        }
        // Guard `u32` byte offsets used inside the precomputed producer descriptors.
        let nblk = (n_in as u64) >> 5;
        if (m as u64).saturating_mul(nblk * 40) > u32::MAX as u64
            || (n_out as u64).saturating_mul(nblk * 34) > u32::MAX as u64
        {
            return None;
        }
        // Respect explicit legacy tile override for A/B debugging.
        if std::env::var("TLLM_W8A8_TILED_TILE").is_ok() {
            return None;
        }
        if let Some(bn) = std::env::var("TLLM_W8A8_AC_TILE").ok().and_then(|v| v.parse::<u32>().ok()) {
            return Some(if bn >= 128 {
                128
            } else if bn <= 32 {
                32
            } else {
                64
            });
        }
        let ctas = |bn: u32| n_out.div_ceil(128) * m.div_ceil(bn);
        if m >= 128 && ctas(128) >= self.num_sms {
            return Some(128);
        }
        if m <= 48 {
            let c32 = ctas(32);
            return (2 * c32 >= self.num_sms).then_some(32);
        }
        let c64 = ctas(64);
        if 2 * c64 >= self.num_sms {
            return Some(64);
        }
        let c32 = ctas(32);
        (2 * c32 >= self.num_sms).then_some(32)
    }

    /// Upgraded W8A8 prefill GEMM on `ActQ8` activations (`bn` = `128`, `64`, or `32`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_ac_act(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
        bn: u32,
    ) -> Result<()> {
        let ac = self.w8a8_ac.as_ref().context("upgraded W8A8 GEMM unavailable")?;
        anyhow::ensure!(n_in.is_multiple_of(64), "upgraded W8A8 GEMM needs n_in % 64 == 0 (got {n_in})");
        let is_mx = match ty {
            tllm_gguf::GgmlType::Q8_0 => false,
            tllm_gguf::GgmlType::MXFP4 => true,
            _ => anyhow::bail!("upgraded W8A8 GEMM supports Q8_0 / MXFP4 only (got {ty:?})"),
        };
        let (func, thr, smem, rows, toks) = if bn >= 128 {
            if is_mx {
                (&ac.dense_ws_mx_128, 512u32, w8t_smem(128, 128, 4), 128u32, 128u32)
            } else {
                (&ac.dense_ws_q8_128, 512u32, w8t_smem(128, 128, 4), 128u32, 128u32)
            }
        } else if bn <= 32 {
            if is_mx {
                (&ac.dense_mx_32, 256u32, W8AC_SMEM_MX_32, 128u32, 32u32)
            } else {
                (&ac.dense_q8_32, 256u32, W8AC_SMEM_Q8_32, 128u32, 32u32)
            }
        } else if is_mx {
            (&ac.dense_mx_64, 256u32, W8AC_SMEM_MX_64, 128u32, 64u32)
        } else {
            (&ac.dense_q8_64, 256u32, W8AC_SMEM_Q8_64, 128u32, 64u32)
        };
        let cfg = LaunchConfig {
            grid_dim: (m.div_ceil(toks), n_out.div_ceil(rows), 1),
            block_dim: (thr, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut lb = self.stream.launch_builder(func);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// True when the `sm_80+` in-place repacked `Q8_0` dense GEMM/GEMV/Split-K kernels are loaded.
    #[inline]
    pub fn has_repack_q8(&self) -> bool {
        self.repack_q8.is_some()
    }

    /// Repack a raw GGUF `Q8_0` weight `[n_out, n_in]` into contiguous `(qs, scales)` on GPU
    /// (`n_in % 64 == 0`, zero extra persistent VRAM once the caller drops `w_raw`).
    pub fn repack_q8_0(&self, w_raw: &CudaSlice<u8>, n_in: usize, n_out: usize) -> Result<Option<RepackedQ8>> {
        let Some(rk) = &self.repack_q8 else { return Ok(None) };
        if !n_in.is_multiple_of(64) || n_in == 0 || n_out == 0 {
            return Ok(None);
        }
        let nblk = n_in / 32;
        let n_out_al = (n_out + 3) & !3;
        let mut qs = self.stream.alloc_zeros::<u8>(n_out * n_in)?;
        let mut scales = self.stream.alloc_zeros::<u16>((nblk / 2) * n_out_al * 2)?;
        let total_blks = (n_out * nblk) as u32;
        let cfg = LaunchConfig {
            grid_dim: (total_blks.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n_in_u, n_out_u, n_out_al_u) = (n_in as u32, n_out as u32, n_out_al as u32);
        let mut lb = self.stream.launch_builder(&rk.repack);
        lb.arg(&mut qs).arg(&mut scales).arg(w_raw).arg(&n_in_u).arg(&n_out_u).arg(&n_out_al_u);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(Some(RepackedQ8 { qs, scales, n_in, n_out, n_out_al }))
    }

    /// Quantize `x[m, n_in]` (`f32`) into Split-ActQ8 (`a_qs[m, n_in]`, `a_scales[n_in/64, m_al, 2]`)
    /// for [`Self::mm_repacked_q8`] (`n_in % 64 == 0`).
    pub fn quant_split_q8_repacked(
        &self,
        a_qs: &mut CudaSlice<u8>,
        a_scales: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
    ) -> Result<()> {
        let rk = self.repack_q8.as_ref().context("repacked Q8_0 kernels unavailable")?;
        if m == 0 || n_in == 0 {
            return Ok(());
        }
        anyhow::ensure!(n_in.is_multiple_of(64), "quant_split_q8_repacked needs n_in % 64 == 0 (got {n_in})");
        let m_al = (m + 3) & !3;
        let total_blks = m * (n_in / 32);
        let cfg = LaunchConfig {
            grid_dim: (total_blks.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.stream.launch_builder(&rk.quant_split);
        lb.arg(a_qs).arg(a_scales).arg(x).arg(&m).arg(&n_in).arg(&m_al);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// `y[m, n_out] = a_split[m, n_in] · W_repackedᵀ` (`128 × 64`, 2 CTAs/SM `cp.async.cg`, `n_in % 64 == 0`).
    pub fn mm_repacked_q8(
        &self,
        y: &mut CudaSlice<f32>,
        w: &RepackedQ8,
        a_qs: &CudaSlice<u8>,
        a_scales: &CudaSlice<f32>,
        m: u32,
    ) -> Result<()> {
        let rk = self.repack_q8.as_ref().context("repacked Q8_0 kernels unavailable")?;
        if m == 0 {
            return Ok(());
        }
        let (n_in, n_out, n_out_al) = (w.n_in as u32, w.n_out as u32, w.n_out_al as u32);
        let m_al = (m + 3) & !3;
        let cfg = LaunchConfig {
            grid_dim: (m.div_ceil(64).max(1), n_out.div_ceil(128).max(1), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: REPACK64_SMEM,
        };
        let mut lb = self.stream.launch_builder(&rk.mm_64);
        lb.arg(y)
            .arg(&w.qs)
            .arg(&w.scales)
            .arg(a_qs)
            .arg(a_scales)
            .arg(&m)
            .arg(&n_in)
            .arg(&n_out)
            .arg(&n_out_al)
            .arg(&m_al);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// `y[m, n_out] = x_act[m, n_in] · W_repackedᵀ` for `1 <= m <= 8` (zero-SMEM coalesced `dp4a` GEMV).
    pub fn gemv_repacked_q8(
        &self,
        y: &mut CudaSlice<f32>,
        w: &RepackedQ8,
        x_act: &CudaSlice<u8>,
        m: u32,
    ) -> Result<()> {
        let rk = self.repack_q8.as_ref().context("repacked Q8_0 kernels unavailable")?;
        if m == 0 {
            return Ok(());
        }
        anyhow::ensure!(m <= 8, "gemv_repacked_q8 supports 1 <= m <= 8 (got {m})");
        let vi = if m <= 1 {
            0
        } else if m <= 2 {
            1
        } else if m <= 4 {
            2
        } else {
            3
        };
        let (n_in, n_out, n_out_al) = (w.n_in as u32, w.n_out as u32, w.n_out_al as u32);
        let cfg =
            LaunchConfig { grid_dim: (n_out.div_ceil(8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&rk.gemv[vi]);
        lb.arg(y).arg(&w.qs).arg(&w.scales).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&n_out_al);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// `y[m, n_out] = x_act[m, n_in] · W_repackedᵀ` for `1 <= m <= 64` and `n_in % 256 == 0`
    /// (Split-K W8A8 MMA using caller-owned capture-safe `part` scratch).
    pub fn sk_repacked_q8(
        &self,
        y: &mut CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        w: &RepackedQ8,
        x_act: &CudaSlice<u8>,
        m: u32,
    ) -> Result<()> {
        let rk = self.repack_q8.as_ref().context("repacked Q8_0 kernels unavailable")?;
        if m == 0 {
            return Ok(());
        }
        anyhow::ensure!(m <= 64 && w.n_in.is_multiple_of(256), "sk_repacked_q8 needs 1<=m<=64 and n_in%256==0");
        let vi = if m <= 16 {
            0
        } else if m <= 32 {
            1
        } else {
            2
        };
        let (n_in, n_out, n_out_al) = (w.n_in as u32, w.n_out as u32, w.n_out_al as u32);
        let ctas = n_out.div_ceil(64).max(1);
        let chunks = n_in / 256;
        let mut n_splits = (2 * self.num_sms).div_ceil(ctas).min((chunks / 2).max(1)).clamp(1, 16);
        while n_splits > 1 && (n_splits * m * n_out) as usize > part.len() {
            n_splits -= 1;
        }
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(64).max(1), n_splits, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: RSK_SMEM[vi],
        };
        let mut lb = self.stream.launch_builder(&rk.sk_rp[vi]);
        lb.arg(&mut *y)
            .arg(&*part)
            .arg(&w.qs)
            .arg(&w.scales)
            .arg(x_act)
            .arg(&m)
            .arg(&n_in)
            .arg(&n_out)
            .arg(&n_out_al)
            .arg(&n_splits);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        if n_splits > 1 {
            let n = m * n_out;
            let cfg =
                LaunchConfig { grid_dim: (n.div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&rk.sk_red);
            lb.arg(y).arg(&*part).arg(&n).arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
        }
        Ok(())
    }

    /// `(name, registers/thread, resident CTAs/SM)` of each loaded smem-staged W8A8 kernel.
    pub fn w8a8_tiled_info(&self) -> Vec<(&'static str, i32, u32)> {
        let Some(fns) = &self.w8a8_tiled else { return Vec::new() };
        fns.iter()
            .zip(&W8A8_TILED)
            .map(|(f, t)| {
                let regs = f.num_regs().unwrap_or(-1);
                let occ =
                    f.occupancy_max_active_blocks_per_multiprocessor(t.threads, t.smem as usize, None).unwrap_or(0);
                (t.name, regs, occ)
            })
            .collect()
    }

    /// True when the smem-staged prefill kernels are loaded (sm_80+, `TLLM_W8A8_TILED` not `0`).
    pub fn has_w8a8_tiled(&self) -> bool {
        self.w8a8_tiled.is_some()
    }

    /// Pick the smem-staged prefill tile for an `m × n_out` problem, or `None` to use the
    /// register-direct W8A8 tiles (`m < W8A8_TILED_MIN_M`, `n_in % 64 != 0`, a grid under
    /// half a wave, or the kernels are absent). Both tiles run one CTA per SM and the 128×128
    /// one does ~1.4× the work per unit time of the 128×64 one, so pick by
    /// `waves × per-CTA time`. `TLLM_W8A8_TILED_TILE=<idx>` forces one (when eligible).
    pub fn w8a8_tiled_pick(&self, m: u32, n_in: u32, n_out: u32) -> Option<usize> {
        self.w8a8_tiled.as_ref()?;
        if !n_in.is_multiple_of(64) || m < W8A8_TILED_MIN_M {
            return None;
        }
        if let Some(i) = std::env::var("TLLM_W8A8_TILED_TILE").ok().and_then(|v| v.parse::<usize>().ok()) {
            return Some(i.min(W8A8_TILED.len() - 1));
        }
        let ctas = |t: &W8a8TiledTile| n_out.div_ceil(t.rows) * m.div_ceil(t.toks);
        let waves = |c: u32| c.div_ceil(self.num_sms);
        if m <= 48 {
            let c32 = ctas(&W8A8_TILED[2]);
            return (2 * c32 >= self.num_sms).then_some(2);
        }
        if m < 128 {
            let (c64, c32) = (ctas(&W8A8_TILED[1]), ctas(&W8A8_TILED[2]));
            if 2 * c64 >= self.num_sms {
                return Some(if 132 * waves(c64) <= 100 * waves(c32) { 1 } else { 2 });
            }
            return (2 * c32 >= self.num_sms).then_some(2);
        }
        let (big, small) = (ctas(&W8A8_TILED[0]), ctas(&W8A8_TILED[1]));
        if 2 * small < self.num_sms {
            let c32 = ctas(&W8A8_TILED[2]);
            return (2 * c32 >= self.num_sms).then_some(2);
        }
        // 128×128 per-CTA time ≈ 2 / 1.45 of the 128×64 one (measured on RTX 4090).
        Some(if 138 * waves(big) <= 100 * waves(small) { 0 } else { 1 })
    }

    /// Smem-staged W8A8 prefill GEMM on already-quantized `ActQ8` activations with an explicit
    /// tile. Needs `n_in % 64 == 0` and `Q8_0` / `MXFP4` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_tiled_act(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
        tile: usize,
    ) -> Result<()> {
        let fns = self.w8a8_tiled.as_ref().context("tiled W8A8 GEMM unavailable")?;
        anyhow::ensure!(n_in.is_multiple_of(64), "tiled W8A8 GEMM needs n_in % 64 == 0 (got {n_in})");
        anyhow::ensure!(
            matches!(ty, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4),
            "tiled W8A8 GEMM supports Q8_0 / MXFP4 weights only (got {ty:?})"
        );
        let t = &W8A8_TILED[tile];
        let cfg = LaunchConfig {
            grid_dim: (m.div_ceil(t.toks), n_out.div_ceil(t.rows), 1),
            block_dim: (t.threads, 1, 1),
            shared_mem_bytes: t.smem,
        };
        let tid = ty as u32;
        let mut lb = self.stream.launch_builder(&fns[tile]);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Run the W8A8 GEMM on already-quantized `ActQ8` activations with an explicit tile.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_w8a8_act(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
        tile: usize,
    ) -> Result<()> {
        let fns = self.w8a8.as_ref().context("W8A8 GEMM needs sm_80+")?;
        let t = &W8A8_TILES[tile];
        let cfg = LaunchConfig {
            grid_dim: (n_out.div_ceil(t.rows), m.div_ceil(t.toks), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let tid = ty as u32;
        let mut lb = self.stream.launch_builder(&fns[tile]);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// bf16 tensor-core GEMM (`y[m,n_out] = x[m,n_in]·Wᵀ`, same ABI as [`Self::gemm_bf16`]).
    /// Runs `mma.sync` on the bf16 tensor cores: activations are rounded to bf16, weights
    /// are already bf16, accumulation is f32. Errors on Turing, where the kernel is absent;
    /// call [`Self::has_mma`] first, or just use [`Self::gemm_bf16`] for a portable path.
    pub fn gemm_bf16_mma(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let func = self
            .gemm_bf16_mma
            .as_ref()
            .context("gemm_bf16_mma unavailable: this GPU is pre-Ampere (no bf16 tensor cores)")?;
        let mut lb = self.stream.launch_builder(func);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_gemm_mma(m, n_out)) }?;
        Ok(())
    }

    /// 16×16 shared-memory tiled BF16 GEMM (one output/thread) — the intermediate step
    /// kept for A/B comparison; [`Self::gemm_bf16`] uses the faster register-blocked path.
    pub fn gemm_bf16_tiled(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        const T: u32 = 16;
        let cfg =
            LaunchConfig { grid_dim: (n_out.div_ceil(T), m.div_ceil(T), 1), block_dim: (T, T, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.gemm_bf16_tiled);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Scalar one-thread-per-output BF16 GEMM (reference; the fast path is the tiled
    /// kernel used by [`Self::gemm_bf16`]).
    pub fn gemm_bf16_scalar(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemm_bf16);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(m * n_out)) }?;
        Ok(())
    }

    /// `y[m, n_out] = x[m, n_in] · Wᵀ` with F32 weights (`w = [n_out, n_in]` row-major,
    /// 4 bytes/elem). One thread per output. Used for Gemma's PLE gate/proj.
    pub fn gemm_f32(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemm_f32);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(m * n_out)) }?;
        Ok(())
    }

    /// In-place interleaved RoPE on `x` (`[n_tokens, n_heads, head_dim]`). `cos`/`sin` are
    /// `[n_tokens, head_dim/2]` (build with [`rope_tables`]).
    pub fn rope(
        &self,
        x: &mut CudaSlice<f32>,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.rope);
        lb.arg(x).arg(cos).arg(sin).arg(&n_tokens).arg(&n_heads).arg(&head_dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * n_heads * (head_dim / 2))) }?;
        Ok(())
    }

    /// In-place NEOX RoPE on `x` (`[n_tokens, n_heads, head_dim]`), pairing dim `kk` with
    /// `kk + head_dim/2`. `cos`/`sin` are `[n_tokens, head_dim/2]` (build with
    /// [`rope_neox_tables`]).
    pub fn rope_neox(
        &self,
        x: &mut CudaSlice<f32>,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.rope_neox);
        lb.arg(x).arg(cos).arg(sin).arg(&n_tokens).arg(&n_heads).arg(&head_dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * n_heads * (head_dim / 2))) }?;
        Ok(())
    }

    /// `out[i] = gelu_tanh(x[i])`.
    pub fn gelu_tanh(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gelu_tanh);
        lb.arg(out).arg(x).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// In-place `x = rms_norm(x) * w` (safe: each thread reads then writes its own row/elem).
    pub fn rms_norm_inplace(
        &self,
        x: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        let xr: &CudaSlice<f32> = x; // one reborrow to a shared (Copy) ref, used as both out and in
        let mut lb = self.stream.launch_builder(&self.rms_norm);
        lb.arg(xr).arg(xr).arg(w).arg(&eps).arg(&n_rows).arg(&dim);
        // Block-per-row (same as rms_norm); in-place is safe — each thread reads then writes
        // its own strided elements after the shared-memory reduction has consumed all of x.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// In-place `x[i] = gelu_tanh(x[i])`.
    pub fn gelu_tanh_inplace(&self, x: &mut CudaSlice<f32>, n: u32) -> Result<()> {
        let xr: &CudaSlice<f32> = x;
        let mut lb = self.stream.launch_builder(&self.gelu_tanh);
        lb.arg(xr).arg(xr).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// `x[i] *= s` in place.
    pub fn scale(&self, x: &mut CudaSlice<f32>, s: f32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.scale);
        lb.arg(x).arg(&s).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Causal GQA/MQA attention with an optional sliding `window` (0 = full) and a
    /// caller-supplied `scale`. `q` is `[n_tokens, n_q_heads, head_dim]`; `k`/`v` are
    /// `[n_tokens, n_kv_heads, head_dim]` (pass an earlier layer's k/v for KV sharing).
    /// `head_dim <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gqa_window(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.attn_gqa_window);
        lb.arg(out)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(&n_tokens)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * n_q_heads)) }?;
        Ok(())
    }

    /// Cached-KV causal GQA attention (incremental decode/prefill). `q`/`out` are the NEW
    /// tokens `[n_q_tokens, n_q_heads, head_dim]` at absolute positions `q_pos0 + i`;
    /// `k`/`v` are the full cache `[n_kv_tokens, n_kv_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gqa_window_kv(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        n_q_tokens: u32,
        n_kv_tokens: u32,
        q_pos0: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.attn_gqa_window_kv);
        lb.arg(out)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(&n_q_tokens)
            .arg(&n_kv_tokens)
            .arg(&q_pos0)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_q_tokens * n_q_heads)) }?;
        Ok(())
    }

    /// Device-meta attention for CUDA-graph decode: `meta` is a device `[n_kv_tokens, q_pos0]`
    /// (u32) read inside the kernel, so the launch is identical every step and can be captured.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gqa_window_kv_dyn(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        meta: &CudaSlice<u32>,
        n_q_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.attn_gqa_window_kv_dyn);
        lb.arg(out)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(meta)
            .arg(&n_q_tokens)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_q_tokens * n_q_heads)) }?;
        Ok(())
    }

    /// Fast parallel F32 GEMV (decode m=1): block-per-output shared-memory reduction. Replaces the
    /// serial one-thread-per-output `gemm_f32` for the PLE projection.
    pub fn gemv_f32(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_f32);
        lb.arg(y).arg(w).arg(x).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_out)) }?;
        Ok(())
    }

    /// Fused PLE gate (decode m=1): `out[j] = gelu_tanh(<w[j],x>) * tok[j]`. Replaces F32 GEMV +
    /// gelu + multiply.
    pub fn ple_gate(
        &self,
        out: &mut CudaSlice<f32>,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        tok: &CudaSlice<f32>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ple_gate);
        lb.arg(out).arg(w).arg(x).arg(tok).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_out)) }?;
        Ok(())
    }

    /// Fused RMSNorm + residual add (decode m=1, single row): `x[i] += rms_norm(src)[i]*w[i]`.
    pub fn rms_norm_add(
        &self,
        x: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        dim: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.rms_norm_add);
        lb.arg(x).arg(src).arg(w).arg(&eps).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused SwiGLU FFN first half (decode m=1): `out[j] = gelu_tanh(<wgate[j],x>) * <wup[j],x>`,
    /// one block per intermediate output. Replaces gate GEMV + up GEMV + gelu + mul (4 launches,
    /// 2 global round-trips) with one kernel. `n_out` = intermediate size.
    pub fn ffn_gate_up_gelu_q8(
        &self,
        out: &mut CudaSlice<f32>,
        wgate: &CudaSlice<u8>,
        wup: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ffn_gate_up_gelu_q8);
        lb.arg(out).arg(wgate).arg(wup).arg(x).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_out)) }?;
        Ok(())
    }

    /// Fused SwiGLU FFN first half with SiLU (decode m=1): `out[j]=silu(<wgate[j],x>)*<wup[j],x>`.
    /// For Glimmer / NemoChonk (hidden_activation = silu).
    pub fn ffn_gate_up_silu_q8(
        &self,
        out: &mut CudaSlice<f32>,
        wgate: &CudaSlice<u8>,
        wup: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.ffn_gate_up_silu_q8_warp);
        lb.arg(out).arg(wgate).arg(wup).arg(x).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_out)) }?;
        Ok(())
    }

    /// Flash-style parallel decode attention (one query token): one block per query head, 128
    /// threads split the KV range with a shared-memory online softmax. `q_pos0` is the query's
    /// absolute position. Much higher parallelism than the one-thread-per-head scan.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        q_pos0: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (n_q_heads, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.attn_decode);
        lb.arg(out)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(&q_pos0)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Batched KV append: write each sequence's new K/V row into its own cache at its own position
    /// in one launch. `src_k`/`src_v` are `[B, per]`; `per = n_kv_heads * head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_batched(
        &self,
        k_ptrs: &CudaSlice<u64>,
        v_ptrs: &CudaSlice<u64>,
        src_k: &CudaSlice<f32>,
        src_v: &CudaSlice<f32>,
        pos: &CudaSlice<u32>,
        batch: u32,
        per: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (2 * batch, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.kv_append_batched);
        lb.arg(k_ptrs).arg(v_ptrs).arg(src_k).arg(src_v).arg(pos).arg(&batch).arg(&per);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Batched flash decode attention for continuous batching: `B` sequences, token `b` attends its
    /// own cache `k_ptrs[b]`/`v_ptrs[b]` at position `pos[b]`. Grid = (B*n_q_heads). `out`/`q` are
    /// `[B, n_q_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_batched(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_ptrs: &CudaSlice<u64>,
        v_ptrs: &CudaSlice<u64>,
        pos: &CudaSlice<u32>,
        batch: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (batch * n_q_heads, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.attn_decode_batched);
        lb.arg(out)
            .arg(q)
            .arg(k_ptrs)
            .arg(v_ptrs)
            .arg(pos)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Flash decode attention with the position read from device `meta[1]` (CUDA-graph path).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_dyn(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        meta: &CudaSlice<u32>,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (n_q_heads, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.attn_decode_dyn);
        lb.arg(out)
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(meta)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Append one token's K/V row into `cache` at device position `meta[1]` (for graph decode).
    pub fn kv_append_dyn(
        &self,
        cache: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        meta: &CudaSlice<u32>,
        per: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.kv_append_dyn);
        lb.arg(cache).arg(src).arg(meta).arg(&per);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(per)) }?;
        Ok(())
    }

    /// Causal MHA for one sequence. `q`/`k`/`v`/`out` are `[n_tokens, n_heads, head_dim]`,
    /// `head_dim <= 128`.
    pub fn attn_causal(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<()> {
        // Parallel online-softmax: one block per (query, head), head_dim threads.
        let cfg = LaunchConfig { grid_dim: (n_tokens, n_heads, 1), block_dim: (head_dim, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.attn_online);
        lb.arg(out).arg(q).arg(k).arg(v).arg(&n_tokens).arg(&n_heads).arg(&head_dim).arg(&scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// L2-normalize each row of `x` (`n_rows × dim`) in place.
    pub fn l2norm_rows(&self, x: &mut CudaSlice<f32>, n_rows: u32, dim: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.l2norm_rows);
        lb.arg(x).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    // --- gemma4v vision tower launchers (docs/GEMMA4_VISION.md) --------------------------

    /// In-place 2-D NEOX RoPE on `x` (`[n_tokens, n_heads, head_dim]`). `cos`/`sin` are
    /// `[n_tokens, head_dim/2]` (build with [`rope_2d_tables`]). See `rope_2d_neox_f32`.
    pub fn rope_2d_neox(
        &self,
        x: &mut CudaSlice<f32>,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.rope_2d_neox);
        lb.arg(x).arg(cos).arg(sin).arg(&n_tokens).arg(&n_heads).arg(&head_dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * n_heads * (head_dim / 2))) }?;
        Ok(())
    }

    /// Patch-embed im2col: flatten `patch×patch` tiles of `inp[channels, h, w]` into
    /// `cols[n_patches, patch*patch*channels]`. `n_patches = n_px*n_py`.
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_patch(
        &self,
        cols: &mut CudaSlice<f32>,
        inp: &CudaSlice<f32>,
        channels: u32,
        h: u32,
        w: u32,
        patch: u32,
        n_px: u32,
        n_py: u32,
    ) -> Result<()> {
        let total = n_px * n_py * patch * patch * channels;
        let mut lb = self.stream.launch_builder(&self.im2col_patch);
        lb.arg(cols).arg(inp).arg(&channels).arg(&h).arg(&w).arg(&patch).arg(&n_px).arg(&n_py);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// 3×3 (`merge`) average pool over a patch grid `x[n_py, n_px, dim]` → `out[n_py/merge,
    /// n_px/merge, dim]`.
    pub fn avg_pool_2d(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        n_px: u32,
        n_py: u32,
        dim: u32,
        merge: u32,
    ) -> Result<()> {
        let total = (n_px / merge) * (n_py / merge) * dim;
        let mut lb = self.stream.launch_builder(&self.avg_pool_2d);
        lb.arg(out).arg(x).arg(&n_px).arg(&n_py).arg(&dim).arg(&merge);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// In-place elementwise clamp to `[lo, hi]` (clippable linears).
    pub fn clamp(&self, x: &mut CudaSlice<f32>, lo: f32, hi: f32, n: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.clamp);
        lb.arg(x).arg(&lo).arg(&hi).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Non-causal (full) attention for one sequence: every query attends every key, `scale`
    /// supplied by the caller (gemma4v ViT uses 1.0). `[n_tokens, n_heads, head_dim]`.
    pub fn attn_full(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.attn_full);
        lb.arg(out).arg(q).arg(k).arg(v).arg(&n_tokens).arg(&n_heads).arg(&head_dim).arg(&scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * n_heads)) }?;
        Ok(())
    }

    // --- Multi-bit GGUF, dp4a, Universal Arch & Paged KV launchers ----------------------

    /// Quantize `n_blocks` 32-element slices of `x` into 40-byte `ActQ8` blocks (`out_act`).
    pub fn quantize_act_q8(&self, out_act: &mut CudaSlice<u8>, x: &CudaSlice<f32>, n_blocks: u32) -> Result<()> {
        let cfg =
            LaunchConfig { grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.quantize_act_q8);
        lb.arg(out_act).arg(x).arg(&n_blocks);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Hardware `dp4a` GEMV for Q8_0 (`w`) against `ActQ8`-quantized `x_act`.
    pub fn gemv_q8_0_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_q8_0_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    /// Coalesced 16-byte-load `Q8_0` GEMV over `m <= 16` already-quantized `ActQ8` rows, or
    /// `Ok(false)` when ineligible (kernel absent, `m > max_m`, `n_in % 32 != 0`, unaligned `w`).
    pub fn gemv_q8_0_v4(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        static MAX_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let max_m =
            *MAX_M.get_or_init(|| std::env::var("TLLM_GEMV_V4_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16));
        let Some(fns) = &self.gemv_q8_0_v4 else { return Ok(false) };
        if m == 0 || m > max_m.min(16) || !n_in.is_multiple_of(32) {
            return Ok(false);
        }
        let aligned = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(w, &self.stream);
            p % 16 == 0
        };
        // Kernel performs bounded loads up to `rows_bytes`, so no tail over-read slack is required.
        let rows_bytes = n_out as usize * (n_in as usize / 32) * 34;
        if !aligned || w.len() < rows_bytes {
            return Ok(false);
        }
        let func = &fns[match m {
            1 => 0,
            2 => 1,
            3 | 4 => 2,
            5..=8 => 3,
            _ => 4,
        }];
        let cfg =
            LaunchConfig { grid_dim: (n_out.div_ceil(8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(func);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// Coalesced 16-byte-load `MXFP4` GEMV over `m <= 16` already-quantized `ActQ8` rows.
    pub fn gemv_mxfp4_v4(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        static MAX_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let max_m =
            *MAX_M.get_or_init(|| std::env::var("TLLM_GEMV_V4_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16));
        let Some(fns) = &self.gemv_mxfp4_v4 else { return Ok(false) };
        if m == 0 || m > max_m.min(16) || !n_in.is_multiple_of(32) {
            return Ok(false);
        }
        let aligned = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(w, &self.stream);
            p % 16 == 0
        };
        let rows_bytes = n_out as usize * (n_in as usize / 32) * 17;
        if !aligned || w.len() < rows_bytes {
            return Ok(false);
        }
        let func = &fns[match m {
            1 => 0,
            2 => 1,
            3 | 4 => 2,
            5..=8 => 3,
            _ => 4,
        }];
        let cfg =
            LaunchConfig { grid_dim: (n_out.div_ceil(8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(func);
        lb.arg(y).arg(w).arg(x_act).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// Hardware `dp4a` GEMV for Q4_0 (`w`) against `ActQ8`-quantized `x_act`.
    pub fn gemv_q4_0_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_q4_0_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    /// True when [`Self::gemv_w4_b8`] serves `(ty, n_in)` (`Q4_0` / `Q4_1` / `NVFP4`).
    pub fn w4_b8_supports(&self, ty: tllm_gguf::GgmlType, n_in: u32) -> bool {
        use tllm_gguf::GgmlType::*;
        self.gemv_w4_b8.is_some()
            && n_in <= 65536
            && match ty {
                Q4_0 | Q4_1 => n_in.is_multiple_of(32),
                NVFP4 => n_in.is_multiple_of(64),
                _ => false,
            }
    }

    /// Multi-row `dp4a` GEMV for 4-bit HF-repacked weights: `y[m, n_out] = x_act[m, n_in] . W^T`, `m` rows in
    /// chunks of 8 (one weight read per chunk). `x_act` holds `m * n_in / 32` `ActQ8` blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_w4_b8(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let f = self.gemv_w4_b8.as_ref().context("gemv_w4_b8 unavailable")?;
        let tid = ty as u32;
        let nblk = n_in as usize / 32;
        let mut r0 = 0u32;
        while r0 < m {
            let rows = (m - r0).min(8);
            let act_v = x_act.slice(r0 as usize * nblk * 40..);
            let mut y_v = y.slice_mut(r0 as usize * n_out as usize..);
            let mut lb = self.stream.launch_builder(f);
            lb.arg(&mut y_v).arg(w).arg(&act_v).arg(&rows).arg(&n_in).arg(&n_out).arg(&tid);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
            r0 += rows;
        }
        Ok(())
    }

    /// Hardware `dp4a` GEMV for Q4_K (`w`) against `ActQ8`-quantized `x_act`.
    pub fn gemv_q4_k_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_q4_k_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    pub fn gemv_q5_0_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_q5_0_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    pub fn gemv_mxfp4_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_mxfp4_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    pub fn gemv_q5_k_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_q5_k_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    pub fn gemv_q6_k_dp4a(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x_act: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.gemv_q6_k_dp4a);
        lb.arg(y).arg(w).arg(x_act).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    /// Index of `ty` in the native `mmvq` table when a kernel exists, `n_in` is a whole number of
    /// blocks and `w` is 4-byte aligned.
    fn mmvq_index(&self, ty: tllm_gguf::GgmlType, n_in: u32) -> Option<usize> {
        self.mmvq.as_ref()?;
        let i = MMVQ_TYPES.iter().position(|(t, _, _)| *t == ty)?;
        // Entries >= `MMVQ_LEGACY_FROM` also have older tuned kernels. The mmvq ports measured faster on a 4090D
        // (Q4_0 739 -> 957 GB/s, Q5_0 748 -> 959, Q4_K 655 -> 958, Q5_K 713 -> 959, Q6_K 787 -> 959 at m=1, and
        // 3-5x at m=8), so they are OPT-IN (`TLLM_MMVQ_LEGACY=1`): greedy A/B on Qwen3-Coder-30B-A3B UD-Q4_K_XL diverged from
        // the older kernels after 32-44 tokens on 2 of 4 prompts (Gemma-4 Q4_K_M identical), so production keeps the older kernels
        // by default until that is explained. Q8_0 keeps its kernel (faster at m=8).
        static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if i >= MMVQ_LEGACY_FROM
            && (ty == tllm_gguf::GgmlType::Q8_0
                || !*LEGACY.get_or_init(|| std::env::var("TLLM_MMVQ_LEGACY").is_ok_and(|v| v != "0"))
                    && !MMVQ_LEGACY_FORCE.load(std::sync::atomic::Ordering::Relaxed))
        {
            return None;
        }
        if ty == tllm_gguf::GgmlType::Q5K
            && !MMVQ_Q5K_NATIVE.load(std::sync::atomic::Ordering::Relaxed)
            && !MMVQ_LEGACY_FORCE.load(std::sync::atomic::Ordering::Relaxed)
            && !*LEGACY.get_or_init(|| std::env::var("TLLM_MMVQ_LEGACY").is_ok_and(|v| v != "0"))
        {
            return None;
        }
        n_in.is_multiple_of(MMVQ_TYPES[i].2).then_some(i)
    }

    /// True when [`Self::gemv_mmvq`] handles `(ty, n_in)`.
    pub fn mmvq_supports(&self, ty: tllm_gguf::GgmlType, n_in: u32) -> bool {
        self.mmvq_index(ty, n_in).is_some()
    }

    /// `y[m, n_out] = x_act[m, n_in] . W^T` for `1 <= m <= 8` on native-format weights `w` with the
    /// `mmvq` `dp4a` kernels. `x_act` holds `m` rows of `n_in / 32` `ActQ8` blocks; when `None` the
    /// f32 `x` is quantized into the shared scratch first. Returns `Ok(false)` when ineligible.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mmvq(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<bool> {
        let Some(idx) = self.mmvq_index(ty, n_in) else { return Ok(false) };
        let mc = self.mmvq.as_ref().and_then(|q| q.mc[idx].as_ref());
        let mmq = self.mmq_iq.get(idx).and_then(|f| f.as_ref()).filter(|_| n_in.is_multiple_of(256));
        static MMQ_MIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let mmq_min =
            *MMQ_MIN.get_or_init(|| std::env::var("TLLM_MMQ_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(17));
        let mmq_min = if mc.is_some() { mmq_min } else { mmq_min.min(9) };
        if m == 0
            || m > if mmq.is_some() {
                64
            } else if mc.is_some() {
                16
            } else {
                mmvq_max_rows()
            }
        {
            return Ok(false);
        }
        // Types with older dedicated kernels (Q4_0/Q5_0/Q4_K/Q5_K/Q6_K): without a caller-provided int8 activation the
        // old path read the f32 activation directly. Keep that (numerics unchanged for those callers) unless
        // `TLLM_MMVQ_LEGACY=2` forces int8 activations everywhere (what llama.cpp does).
        if idx >= MMVQ_LEGACY_FROM
            && x_act.is_none()
            && !(mmvq_force_int8_act() && (m >= 2 || !MMVQ_INT8_ACT_FORCE.load(std::sync::atomic::Ordering::Relaxed)))
        {
            return Ok(false);
        }
        let aligned = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(w, &self.stream);
            p % 4 == 0
        };
        if !aligned {
            return Ok(false);
        }
        let need_act = (m as usize) * (n_in as usize / 32) * 40;
        let act_ref = if let Some(act) = x_act.filter(|a| a.len() >= need_act) {
            act
        } else {
            if need_act > self.act_b8.len() {
                return Ok(false);
            }
            let n_blocks = m * (n_in / 32);
            let q_cfg = LaunchConfig {
                grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
            lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_q.launch(q_cfg) }?;
            &self.act_b8
        };
        if let Some(f) = mmq.filter(|_| m >= mmq_min) {
            let func = &f[match m {
                0..=8 => 0,
                9..=16 => 1,
                17..=32 => 2,
                _ => 3,
            }];
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(16).max(1), 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = self.stream.launch_builder(func);
            lb.arg(y).arg(w).arg(act_ref).arg(&m).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
            return Ok(true);
        }
        let fns = &self.mmvq.as_ref().expect("checked").dense[idx];
        if let (2..=16, Some(f)) = (m, mc) {
            let func = &f[match m {
                2 => 0,
                3 | 4 => 1,
                5..=8 => 2,
                _ => 3,
            }];
            let cfg = LaunchConfig { grid_dim: (n_out.max(1), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(func);
            lb.arg(y).arg(w).arg(act_ref).arg(&m).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
            return Ok(true);
        }
        let act_row_bytes = (n_in as usize / 32) * 40;
        let cfg = LaunchConfig { grid_dim: (n_out.max(1), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 };
        // Chunks of at most 8 activation rows: the weight tile is re-read per chunk (L2-resident for the small
        // quantized projections), which is far cheaper than dequantizing the whole weight to bf16 per call.
        let mut r0 = 0u32;
        while r0 < m {
            let mc = (m - r0).min(8);
            let func = &fns[match mc {
                1 => 0,
                2 => 1,
                3 | 4 => 2,
                _ => 3,
            }];
            let mut yv = y.slice_mut(r0 as usize * n_out as usize..);
            let av = act_ref.slice(r0 as usize * act_row_bytes..);
            let mut lb = self.stream.launch_builder(func);
            lb.arg(&mut yv).arg(w).arg(&av).arg(&mc).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
            r0 += mc;
        }
        Ok(true)
    }

    /// `y[m, n_out] = act[m, n_in] . W^T` for any `m >= 1` on a native-format weight with an `mmvq` kernel: the rows
    /// run in groups of up to 8 columns, each group one weight pass (llama.cpp `mmvq` `ncols_dst`). Unlike
    /// [`Self::gemv_mmvq`] this ignores the legacy-type opt-in: the caller asks for the int8-activation kernel by
    /// name (batched concurrent decode, where the older per-row kernels read every weight `m` times).
    /// `act` holds `m` rows of `n_in / 32` `ActQ8` blocks. `Ok(false)` when `(ty, n_in)` has no such kernel.
    pub fn gemm_mmvq_rows(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        act: &CudaSlice<u8>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<bool> {
        let Some(q) = self.mmvq.as_ref() else { return Ok(false) };
        let Some(idx) = MMVQ_TYPES.iter().position(|(t, _, qk)| *t == ty && n_in.is_multiple_of(*qk)) else {
            return Ok(false);
        };
        let row_act = n_in as usize / 32 * 40;
        if m == 0 || act.len() < m as usize * row_act {
            return Ok(false);
        }
        let aligned = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(w, &self.stream);
            p % 4 == 0
        };
        if !aligned {
            return Ok(false);
        }
        let mut c0 = 0u32;
        while c0 < m {
            let cm = (m - c0).min(8);
            let func = &q.dense[idx][match cm {
                1 => 0,
                2 => 1,
                3 | 4 => 2,
                _ => 3,
            }];
            let cfg = LaunchConfig { grid_dim: (n_out.max(1), 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 };
            let mut yv = y.slice_mut(c0 as usize * n_out as usize..(c0 + cm) as usize * n_out as usize);
            let av = act.slice(c0 as usize * row_act..(c0 + cm) as usize * row_act);
            let mut lb = self.stream.launch_builder(func);
            lb.arg(&mut yv).arg(w).arg(&av).arg(&cm).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
            c0 += cm;
        }
        Ok(true)
    }

    /// `y[m, n_out] = x[m, n_in] . W^T` on an unquantized (F32 / F16 / BF16) weight with the single-row `gemv_gguf`
    /// kernel launched once per row (grid.y): every row is bit-identical to a one-row call, which the multi-row
    /// small-m GEMM is not (a different reduction order). Used by batched decode.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_gguf_rows(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let tid = ty as u32;
        let mut cfg = grid_rows(n_out);
        cfg.grid_dim.1 = m.max(1);
        let mut lb = self.stream.launch_builder(&self.gemv_gguf);
        lb.arg(y).arg(w).arg(x).arg(&n_in).arg(&n_out).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// FP8 E4M3 GEMV for `1 <= m <= 4` f32 activation rows; `Ok(false)` when ineligible.
    pub fn gemv_fp8(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        let Some(f) = self.mmvq.as_ref().and_then(|q| q.fp8.as_ref()) else { return Ok(false) };
        if m == 0 || m > 4 || !n_in.is_multiple_of(16) {
            return Ok(false);
        }
        let aligned = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(w, &self.stream);
            p % 16 == 0
        };
        if !aligned {
            return Ok(false);
        }
        let cfg = LaunchConfig { grid_dim: (n_out.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(f);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// Universal multi-bit GGUF matmul `y[m, n_out] = x[m, n_in] · Wᵀ` for ANY `GgmlType`.
    /// Automatically dispatches to:
    /// - `dp4a` warp GEMV when `m == 1` and `x_act` (`ActQ8`) is provided (`Q8_0`/`Q6_K`/`Q5_K`/`Q5_0`/`Q4_K`/`Q4_0`/`MXFP4`),
    /// - dedicated Q8_0 / BF16 kernels where applicable,
    /// - 256-thread coalesced `gemv_gguf` at `m == 1`,
    /// - 8-row fan-out `gemm_gguf_b8` for continuous-batching `2 <= m <= 32`,
    /// - Marlin-style in-register dequant Tensor-Core `mma.sync` (`gemm_gguf_mma`, Ampere+ `sm_80+`)
    ///   or 64×64 register-blocked `gemm_gguf_reg` for prefill `m > 32`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_gguf(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        use tllm_gguf::GgmlType::*;
        if m == 0 {
            return Ok(());
        }
        // 4-bit HF-repacked weights (Q4_0 / Q4_1 / NVFP4): multi-row dp4a GEMV for the whole decode / verify range.
        if m <= 16 && self.w4_b8_supports(ty, n_in) && !(m == 1 && ty == Q4_0 && x_act.is_some()) {
            let need_act = (m as usize) * (n_in as usize / 32) * 40;
            if let Some(act) = x_act.filter(|a| a.len() >= need_act) {
                return self.gemv_w4_b8(y, w, act, m, n_in, n_out, ty);
            }
            let n_blocks = m * (n_in / 32);
            let q_cfg = LaunchConfig {
                grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
            lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_q.launch(q_cfg) }?;
            return self.gemv_w4_b8(y, w, &self.act_b8, m, n_in, n_out, ty);
        }
        if (1..=64).contains(&m) && self.gemv_mmvq(y, w, x, x_act, m, n_in, n_out, ty)? {
            return Ok(());
        }
        if ty == FP8E4M3 && self.gemv_fp8(y, w, x, m, n_in, n_out)? {
            return Ok(());
        }
        if m == 1 {
            if let Some(act) = x_act {
                if n_in.is_multiple_of(32) {
                    match ty {
                        Q8_0 => {
                            if self.gemv_q8_0_v4(y, w, act, 1, n_in, n_out)? {
                                return Ok(());
                            }
                            return self.gemv_q8_0_dp4a(y, w, act, n_in, n_out);
                        }
                        Q4_0 => return self.gemv_q4_0_dp4a(y, w, act, n_in, n_out),
                        Q5_0 => return self.gemv_q5_0_dp4a(y, w, act, n_in, n_out),
                        MXFP4 => {
                            if self.gemv_mxfp4_v4(y, w, act, 1, n_in, n_out)? {
                                return Ok(());
                            }
                            return self.gemv_mxfp4_dp4a(y, w, act, n_in, n_out);
                        }
                        Q4K if n_in.is_multiple_of(256) => return self.gemv_q4_k_dp4a(y, w, act, n_in, n_out),
                        Q5K if n_in.is_multiple_of(256) => return self.gemv_q5_k_dp4a(y, w, act, n_in, n_out),
                        Q6K if n_in.is_multiple_of(256) => return self.gemv_q6_k_dp4a(y, w, act, n_in, n_out),
                        _ => {}
                    }
                }
            }
            if matches!(ty, Q8_0 | MXFP4) && n_in.is_multiple_of(32) && n_in <= 65536 {
                let n_blocks = n_in / 32;
                let q_cfg = LaunchConfig {
                    grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
                lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb_q.launch(q_cfg) }?;
                if ty == Q8_0 && self.gemv_q8_0_v4(y, w, &self.act_b8, 1, n_in, n_out)? {
                    return Ok(());
                }
                if ty == MXFP4 && self.gemv_mxfp4_v4(y, w, &self.act_b8, 1, n_in, n_out)? {
                    return Ok(());
                }
                return match ty {
                    Q8_0 => self.gemv_q8_0_dp4a(y, w, &self.act_b8, n_in, n_out),
                    MXFP4 => self.gemv_mxfp4_dp4a(y, w, &self.act_b8, n_in, n_out),
                    _ => unreachable!(),
                };
            }
            let tid = ty as u32;
            let mut lb = self.stream.launch_builder(&self.gemv_gguf);
            lb.arg(y).arg(w).arg(x).arg(&n_in).arg(&n_out).arg(&tid);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_rows(n_out)) }?;
            return Ok(());
        }

        // Unquantized (F32 / F16 / BF16) weights at small batch: warp-per-row streaming GEMM
        // (the 64x64 tensor-core tile launches only n_out/64 CTAs for skinny projections).
        if m <= 128 && n_in.is_multiple_of(4) && matches!(ty, F32 | F16 | BF16) {
            let wty = match ty {
                F32 => 0u32,
                F16 => 1,
                _ => 30,
            };
            let cfg = LaunchConfig {
                grid_dim: (n_out.div_ceil(8), m.div_ceil(8), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = self.stream.launch_builder(&self.gemm_fw_smallm);
            lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out).arg(&wty);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }

        // Small batches (decode B <= 16, speculative verify K + 1 <= 16) are weight-bandwidth bound:
        // one coalesced weight read serves every row, so m = 2..16 costs ~the same as m = 1.
        if (2..=16).contains(&m)
            && matches!(ty, Q8_0 | MXFP4)
            && n_in.is_multiple_of(32)
            && ((ty == Q8_0 && self.gemv_q8_0_v4.is_some()) || (ty == MXFP4 && self.gemv_mxfp4_v4.is_some()))
            && (x_act.is_some() || n_in <= 65536)
        {
            let need_act = (m as usize) * (n_in as usize / 32) * 40;
            let act_ref = if let Some(act) = x_act.filter(|a| a.len() >= need_act) {
                act
            } else {
                let n_blocks = m * (n_in / 32);
                let q_cfg = LaunchConfig {
                    grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
                lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb_q.launch(q_cfg) }?;
                &self.act_b8
            };
            let ok = if ty == Q8_0 {
                self.gemv_q8_0_v4(y, w, act_ref, m, n_in, n_out)?
            } else {
                self.gemv_mxfp4_v4(y, w, act_ref, m, n_in, n_out)?
            };
            if ok {
                return Ok(());
            }
        }

        // W8A8 int8 tensor cores for every m >= 2 on Q8_0 / MXFP4: reuse caller's pre-quantized
        // `x_act` directly when supplied (eliminating redundant quantize launches + mutex locks!).
        if self.w8a8_supports(ty, n_in) {
            let need_act = (m as usize) * (n_in as usize / 32) * 40;
            if let Some(act) = x_act.filter(|a| a.len() >= need_act) {
                return self.gemm_w8a8_auto(y, w, act, m, n_in, n_out, ty);
            }
            return self.gemm_w8a8(y, w, x, m, n_in, n_out, ty);
        }

        if self.gemm_iq_w8a8_ok(ty, m, n_in, n_out) {
            return self.gemm_iq_w8a8(y, w, x, x_act, m, n_in, n_out, ty);
        }
        if self.gemm_pipe_ok(ty, m, n_in, n_out) {
            return self.gemm_pipe(y, w, x, m, n_in, n_out, ty);
        }

        let tid = ty as u32;
        if m > 8 {
            if let Some(fn_tiled) = &self.gemm_gguf_mma_tiled {
                let mut lb = self.stream.launch_builder(fn_tiled);
                lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(grid_gemm_mma_tiled(m, n_out)) }?;
                return Ok(());
            }
        }

        if (2..=8).contains(&m) && matches!(ty, Q8_0 | MXFP4) && n_in.is_multiple_of(32) && n_in <= 65536 {
            let n_blocks = m * (n_in / 32);
            let q_cfg = LaunchConfig {
                grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
            lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_q.launch(q_cfg) }?;

            let mut lb = self.stream.launch_builder(&self.gemm_dp4a_b8);
            lb.arg(y).arg(w).arg(&self.act_b8).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
            return Ok(());
        }

        if ty == Q8_0 && n_in.is_multiple_of(32) && m <= 32 {
            return self.gemm_q8_0(y, w, x, m, n_in, n_out);
        }
        if ty == BF16 {
            if m >= 32 && self.has_mma() {
                return self.gemm_bf16_mma(y, w, x, m, n_in, n_out);
            }
            return self.gemm_bf16(y, w, x, m, n_in, n_out);
        }

        if m <= 32 {
            let mut row = 0u32;
            while row < m {
                let rows = (m - row).min(8);
                let mut lb = self.stream.launch_builder(&self.gemm_gguf_b8);
                lb.arg(&mut *y).arg(w).arg(x).arg(&row).arg(&rows).arg(&n_in).arg(&n_out).arg(&tid);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(grid_rows(n_out)) }?;
                row += rows;
            }
            return Ok(());
        }

        if let Some(fn_mma) = &self.gemm_gguf_mma {
            let mut lb = self.stream.launch_builder(fn_mma);
            lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(grid_gemm_mma(m, n_out)) }?;
            return Ok(());
        }

        let mut lb = self.stream.launch_builder(&self.gemm_gguf_reg);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_gemm_reg(m, n_out)) }?;
        Ok(())
    }

    /// Reserve the bf16 scratch of the dequantize + pipelined-GEMM path: `w_elems` weight elements (`n_in * n_out`
    /// of the largest K-quant matrix) and `x_elems` activation elements (`m * n_in`). No-op when the path is
    /// unavailable or already reserved. Call before KV-pool sizing so the pool leaves room for it.
    pub fn reserve_gemm_pipe(&self, w_elems: usize, x_elems: usize) -> Result<()> {
        if self.gemm_pipe.is_none() || self.gemm_pipe_scratch.get().is_some() {
            return Ok(());
        }
        let w = self.stream.alloc_zeros::<u16>(w_elems.max(8))?;
        let x = self.stream.alloc_zeros::<u16>(x_elems.max(8))?;
        let _ = self.gemm_pipe_scratch.set((w, x));
        if self.w8a8.is_some() && self.gemm_pipe.as_ref().is_some_and(|p| p.deq_iq_q8.is_some()) {
            let q = self.stream.alloc_zeros::<u8>(w_elems.max(32) / 32 * 34 + 64)?;
            let _ = self.iq_q8_scratch.set(q);
        }
        Ok(())
    }

    /// True when [`Self::gemm_iq_w8a8`] serves `(ty, m, n_in, n_out)`: an IQ/IQ4_XS weight at prefill `m` whose
    /// `Q8_0` image fits the reserved scratch.
    pub fn gemm_iq_w8a8_ok(&self, ty: tllm_gguf::GgmlType, m: u32, n_in: u32, n_out: u32) -> bool {
        use tllm_gguf::GgmlType::*;
        let (Some(p), Some(q)) = (&self.gemm_pipe, self.iq_q8_scratch.get()) else { return false };
        p.deq_iq_q8.is_some()
            && m > 16
            && (matches!(ty, IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S | IQ4XS)
                || ty == Q5K && MMVQ_Q5K_NATIVE.load(std::sync::atomic::Ordering::Relaxed))
            && n_in.is_multiple_of(256)
            && (n_in as usize) * (n_out as usize) / 32 * 34 <= q.len()
    }

    /// Requantize the IQ/IQ4_XS/Q5_K weight `w` to the `Q8_0` scratch and return it.
    pub fn iq_to_q8_scratch(
        &self,
        w: &CudaSlice<u8>,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<&CudaSlice<u8>> {
        let (Some(p), Some(q)) = (&self.gemm_pipe, self.iq_q8_scratch.get()) else {
            anyhow::bail!("iq_to_q8_scratch: not available")
        };
        let f = p.deq_iq_q8.as_ref().context("iq_to_q8_scratch: kernel missing")?;
        let tid = ty as u32;
        let n_blk = n_in as u64 / 32 * n_out as u64;
        let mut lb = self.stream.launch_builder(f);
        lb.arg(q).arg(w).arg(&n_in).arg(&n_out).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig {
                grid_dim: (n_blk.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }?;
        Ok(q)
    }

    /// Prefill GEMM for IQ weights: requantize `w` to a `Q8_0` scratch, then the W8A8 int8 tensor-core GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_iq_w8a8(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let q = self.iq_to_q8_scratch(w, n_in, n_out, ty)?;
        let need_act = (m as usize) * (n_in as usize / 32) * 40;
        if let Some(act) = x_act.filter(|a| a.len() >= need_act) {
            self.gemm_w8a8_auto(y, q, act, m, n_in, n_out, tllm_gguf::GgmlType::Q8_0)
        } else {
            self.gemm_w8a8(y, q, x, m, n_in, n_out, tllm_gguf::GgmlType::Q8_0)
        }
    }

    /// True when `(ty, m, n_in, n_out)` is served by [`Self::gemm_pipe`].
    pub fn gemm_pipe_ok(&self, ty: tllm_gguf::GgmlType, m: u32, n_in: u32, n_out: u32) -> bool {
        use tllm_gguf::GgmlType::*;
        let (Some(p), Some((ws, xs))) = (&self.gemm_pipe, self.gemm_pipe_scratch.get()) else { return false };
        m >= (if matches!(ty, Q4_0 | Q4_1 | NVFP4) { p.min_m.min(17) } else { p.min_m })
            && match ty {
                Q4K | Q6K => n_in.is_multiple_of(256),
                Q4_0 | Q4_1 => p.deq_q4_0.is_some() && p.deq_q4_1.is_some() && n_in.is_multiple_of(32),
                MXFP4 => p.deq_mxfp4.is_some() && n_in.is_multiple_of(32),
                NVFP4 => p.deq_nvfp4.is_some() && n_in.is_multiple_of(64),
                _ => p.deq_iq.is_some() && pipe_iq_type(ty) && n_in.is_multiple_of(256),
            }
            && n_out.is_multiple_of(8)
            && (n_in as usize) * (n_out as usize) <= ws.len()
            && (m as usize) * (n_in as usize) <= xs.len()
    }

    /// `y[m, n_out] = x[m, n_in] · Wᵀ` for a `Q4_K` / `Q6_K` weight: dequantize `w` to a bf16 scratch, convert `x`
    /// to bf16, run the 128x128x32 3-stage `cp.async` bf16 tensor-core GEMM. See [`Self::gemm_pipe_ok`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_pipe(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let (Some(p), Some((ws, xs))) = (&self.gemm_pipe, self.gemm_pipe_scratch.get()) else {
            anyhow::bail!("gemm_pipe: not available")
        };
        let n_w8 = (n_in as u64 * n_out as u64 / 8).div_ceil(256) as u32;
        use tllm_gguf::GgmlType as G;
        let tid = ty as u32;
        let deq = match ty {
            G::Q4K => &p.deq_q4k,
            G::Q6K => &p.deq_q6k,
            G::Q4_0 => p.deq_q4_0.as_ref().context("deq_q4_0")?,
            G::Q4_1 => p.deq_q4_1.as_ref().context("deq_q4_1")?,
            G::MXFP4 => p.deq_mxfp4.as_ref().context("deq_mxfp4")?,
            G::NVFP4 => p.deq_nvfp4.as_ref().context("deq_nvfp4")?,
            o if pipe_iq_type(o) => p.deq_iq.as_ref().context("deq_iq")?,
            o => anyhow::bail!("gemm_pipe: unsupported type {o:?}"),
        };
        let mut lb = self.stream.launch_builder(deq);
        lb.arg(ws).arg(w).arg(&n_in).arg(&n_out);
        if pipe_iq_type(ty) {
            lb.arg(&tid);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(LaunchConfig { grid_dim: (n_w8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        let n_x = m * n_in;
        let mut lb = self.stream.launch_builder(&p.cvt);
        lb.arg(xs).arg(x).arg(&n_x);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (n_x.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        if let Some(g256) = p.gemm256.as_ref().filter(|_| n_out >= 256) {
            let mut lb = self.stream.launch_builder(g256);
            lb.arg(y).arg(xs).arg(ws).arg(&m).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (m.div_ceil(128), n_out.div_ceil(256), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: GEMM_PIPE256_SMEM,
                })
            }?;
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&p.gemm);
        lb.arg(y).arg(xs).arg(ws).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig {
                grid_dim: (m.div_ceil(128), n_out.div_ceil(128), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: GEMM_PIPE_SMEM,
            })
        }?;
        Ok(())
    }

    /// Smallest batch the pipelined bf16 GEMM serves (`None`: unavailable on this GPU / disabled).
    pub fn gemm_pipe_min_m(&self) -> Option<u32> {
        self.gemm_pipe.as_ref().map(|p| p.min_m)
    }

    /// `y[m, n_out] = x[m, n_in] . ws[n_out, n_in]^T` with an already dequantised bf16 weight `ws`: converts `x` to the
    /// bf16 scratch `xs` (`>= m * n_in`) and runs the 3-stage `cp.async` tensor-core GEMM. Returns `false` when the
    /// pipelined GEMM is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_dense_bf16_pipe(
        &self,
        y: &mut CudaSlice<f32>,
        ws: &CudaSlice<u16>,
        xs: &mut CudaSlice<u16>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) -> Result<bool> {
        let Some(p) = &self.gemm_pipe else { return Ok(false) };
        let n_x = m * n_in;
        let mut lb = self.stream.launch_builder(&p.cvt);
        lb.arg(&mut *xs).arg(x).arg(&n_x);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (n_x.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        if let Some(g256) = p.gemm256.as_ref().filter(|_| n_out >= 256) {
            let mut lb = self.stream.launch_builder(g256);
            lb.arg(y).arg(&*xs).arg(ws).arg(&m).arg(&n_in).arg(&n_out);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (m.div_ceil(128), n_out.div_ceil(256), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: GEMM_PIPE256_SMEM,
                })
            }?;
            return Ok(true);
        }
        let mut lb = self.stream.launch_builder(&p.gemm);
        lb.arg(y).arg(&*xs).arg(ws).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig {
                grid_dim: (m.div_ceil(128), n_out.div_ceil(128), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: GEMM_PIPE_SMEM,
            })
        }?;
        Ok(true)
    }

    /// `y[m, n_out] = x[m, n_in] . W^T` for an unquantized `BF16` (or `F16` with `f16 = true`) weight read in place
    /// (no dequantize pass): `x` is converted to the weight's 16-bit float type and the 3-stage `cp.async` tensor-core
    /// GEMM streams the weight once. `Ok(false)` when the kernel / activation scratch ([`Self::reserve_gemm_pipe`])
    /// is unavailable or the shape is unsupported.
    pub fn gemm_half_pipe(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
        f16: bool,
    ) -> Result<bool> {
        let (Some(p), Some((_, xs))) = (&self.gemm_pipe, self.gemm_pipe_scratch.get()) else { return Ok(false) };
        if m == 0
            || !n_in.is_multiple_of(32)
            || !n_out.is_multiple_of(8)
            || (m as usize) * (n_in as usize) > xs.len()
            || w.len() < n_in as usize * n_out as usize * 2
        {
            return Ok(false);
        }
        let (cvt, g256) =
            if f16 { (p.cvt_f16.as_ref(), p.gemm256_f16.as_ref()) } else { (Some(&p.cvt), p.gemm256.as_ref()) };
        let (Some(cvt), true) = (cvt, n_out >= 256) else { return Ok(false) };
        let n_x = m * n_in;
        let mut lb = self.stream.launch_builder(cvt);
        lb.arg(xs).arg(x).arg(&n_x);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (n_x.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        let Some(g256) = g256 else { return Ok(false) };
        let mut lb = self.stream.launch_builder(g256);
        lb.arg(y).arg(xs).arg(w).arg(&m).arg(&n_in).arg(&n_out);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe {
            lb.launch(LaunchConfig {
                grid_dim: (m.div_ceil(128), n_out.div_ceil(256), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: GEMM_PIPE256_SMEM,
            })
        }?;
        Ok(true)
    }

    /// Direct launcher for the `64×64×32` shared-memory tiled BF16 Tensor-Core GGUF GEMM (`sm_80+`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_gguf_mma_tiled(
        &self,
        y: &mut CudaSlice<f32>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let func = self
            .gemm_gguf_mma_tiled
            .as_ref()
            .context("gemm_gguf_mma_tiled unavailable: this GPU is pre-Ampere (no bf16 tensor cores)")?;
        let tid = ty as u32;
        let mut lb = self.stream.launch_builder(func);
        lb.arg(y).arg(w).arg(x).arg(&m).arg(&n_in).arg(&n_out).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_gemm_mma_tiled(m, n_out)) }?;
        Ok(())
    }

    /// Gather `n_ids` token rows of width `dim` directly from compressed GGUF `table` (`ty`).
    pub fn embed_gather_gguf(
        &self,
        out: &mut CudaSlice<f32>,
        table: &CudaSlice<u8>,
        ids: &CudaSlice<u32>,
        dim: u32,
        n_ids: u32,
        ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let tid = ty as u32;
        let mut lb = self.stream.launch_builder(&self.embed_gather_gguf);
        lb.arg(out).arg(table).arg(ids).arg(&dim).arg(&n_ids).arg(&tid);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_ids * dim)) }?;
        Ok(())
    }

    /// Fused (`1 <= rows <= 8`) 4-warp zero-smem `dp4a` gated FFN (`act(<wgate, x>) * <wup, x>`)
    /// for `Q8_0` / `MXFP4` weights (`act_kind`: `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu`).
    #[allow(clippy::too_many_arguments)]
    pub fn ffn_gate_up_dp4a_b8(
        &self,
        out: &mut CudaSlice<f32>,
        wgate: &CudaSlice<u8>,
        gate_ty: tllm_gguf::GgmlType,
        wup: &CudaSlice<u8>,
        up_ty: tllm_gguf::GgmlType,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        rows: u32,
        n_in: u32,
        n_out: u32,
        act_kind: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows >= 2 && self.w8a8_supports(gate_ty, n_in) && self.w8a8_supports(up_ty, n_in) {
            // Two int8 tensor-core GEMMs + one fused activation beat the fused dp4a kernel
            // ~3.5x at m = 8 (each weight is still read exactly once).
            let n_blocks = rows * (n_in / 32);
            let mut act_guard;
            let act_ref = if let Some(a) = x_act {
                a
            } else {
                act_guard = self.act_w8a8.lock().unwrap();
                let need = n_blocks as usize * 40;
                if act_guard.len() < need {
                    *act_guard = self.stream.alloc_zeros::<u8>(need.next_power_of_two())?;
                    self.scratch_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let q_cfg = LaunchConfig {
                    grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
                lb_q.arg(&*act_guard).arg(x).arg(&n_blocks);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb_q.launch(q_cfg) }?;
                &*act_guard
            };
            let mut up = self.up_w8a8.lock().unwrap();
            let n_el = rows as usize * n_out as usize;
            if up.len() < n_el {
                *up = self.stream.alloc_zeros::<f32>(n_el.next_power_of_two())?;
                self.scratch_epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.gemm_w8a8_auto(out, wgate, act_ref, rows, n_in, n_out, gate_ty)?;
            self.gemm_w8a8_auto(&mut up, wup, act_ref, rows, n_in, n_out, up_ty)?;
            let n = n_el as u32;
            let mut lb = self.stream.launch_builder(&self.gated_act_mul);
            lb.arg(out).arg(&*up).arg(&n).arg(&act_kind);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(LaunchConfig::for_num_elems(n)) }?;
            return Ok(());
        }
        let act_ref = if let Some(a) = x_act {
            a
        } else {
            let n_blocks = rows * (n_in / 32);
            let q_cfg = LaunchConfig {
                grid_dim: (n_blocks.div_ceil(8).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb_q = self.stream.launch_builder(&self.quantize_act_q8);
            lb_q.arg(&self.act_b8).arg(x).arg(&n_blocks);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_q.launch(q_cfg) }?;
            &self.act_b8
        };
        let gt = gate_ty as u32;
        let ut = up_ty as u32;
        let mut lb = self.stream.launch_builder(&self.ffn_gate_up_dp4a_b8);
        lb.arg(out).arg(wgate).arg(wup).arg(act_ref).arg(&rows).arg(&n_in).arg(&n_out).arg(&gt).arg(&ut).arg(&act_kind);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_dp4a_rows(n_out)) }?;
        Ok(())
    }

    /// Fused `m = 1` gated FFN (`act(<wgate, x>) * <wup, x>`) for arbitrary per-tensor GGUF types.
    /// `act_kind`: `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu`.
    #[allow(clippy::too_many_arguments)]
    pub fn ffn_gate_up_gguf(
        &self,
        out: &mut CudaSlice<f32>,
        wgate: &CudaSlice<u8>,
        gate_ty: tllm_gguf::GgmlType,
        wup: &CudaSlice<u8>,
        up_ty: tllm_gguf::GgmlType,
        x: &CudaSlice<f32>,
        n_in: u32,
        n_out: u32,
        act_kind: u32,
    ) -> Result<()> {
        use tllm_gguf::GgmlType::{MXFP4, Q8_0};
        if matches!(gate_ty, Q8_0 | MXFP4) && matches!(up_ty, Q8_0 | MXFP4) && n_in.is_multiple_of(32) && n_in <= 65536
        {
            return self.ffn_gate_up_dp4a_b8(out, wgate, gate_ty, wup, up_ty, x, None, 1, n_in, n_out, act_kind);
        }
        let gt = gate_ty as u32;
        let ut = up_ty as u32;
        let mut lb = self.stream.launch_builder(&self.ffn_gate_up_gguf);
        lb.arg(out).arg(wgate).arg(wup).arg(x).arg(&n_in).arg(&n_out).arg(&gt).arg(&ut).arg(&act_kind);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_out)) }?;
        Ok(())
    }

    /// Add `bias[0..dim]` to each of `n_rows` rows of `x[n_rows, dim]` in place.
    pub fn bias_add_rows(&self, x: &mut CudaSlice<f32>, bias: &CudaSlice<f32>, n_rows: u32, dim: u32) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.bias_add_rows);
        lb.arg(x).arg(bias).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_rows * dim)) }?;
        Ok(())
    }

    /// Standard LayerNorm (`mean` + `variance`) per row (`n_rows × dim`), with optional bias.
    pub fn layer_norm(
        &self,
        out: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        b: Option<&CudaSlice<f32>>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.layer_norm);
        lb.arg(out).arg(x).arg(w);
        if let Some(bias) = b {
            lb.arg(bias);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&eps).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Unified in-place partial-dimension RoPE (`rope_dim <= head_dim`, NORM or NEOX).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_partial(
        &self,
        x: &mut CudaSlice<f32>,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rope_dim: u32,
        neox: bool,
    ) -> Result<()> {
        let neox_u32 = u32::from(neox);
        let mut lb = self.stream.launch_builder(&self.rope_partial);
        lb.arg(x).arg(cos).arg(sin).arg(&n_tokens).arg(&n_heads).arg(&head_dim).arg(&rope_dim).arg(&neox_u32);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * n_heads * (rope_dim / 2))) }?;
        Ok(())
    }

    /// Parallel on-GPU greedy argmax per row (`logits: [n_rows, vocab] -> out_ids: [n_rows]`).
    pub fn argmax_rows(
        &self,
        out_ids: &mut CudaSlice<u32>,
        logits: &CudaSlice<f32>,
        n_rows: u32,
        vocab: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.argmax_rows);
        lb.arg(out_ids).arg(logits).arg(&n_rows).arg(&vocab);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Scatter `n_tokens` rows of `K` and `V` (`kv_dim` floats each) into physical paged KV pools
    /// (`kv_dtype`: `0 = F16`, `1 = BF16`, `2 = FP8_E4M3`).
    #[allow(clippy::too_many_arguments)]
    pub fn paged_kv_write(
        &self,
        k_pool: &mut CudaSlice<u8>,
        v_pool: &mut CudaSlice<u8>,
        src_k: &CudaSlice<f32>,
        src_v: &CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        n_tokens: u32,
        kv_dim: u32,
        kv_dtype: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.paged_kv_write);
        lb.arg(k_pool).arg(v_pool).arg(src_k).arg(src_v).arg(slots).arg(&n_tokens).arg(&kv_dim).arg(&kv_dtype);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * kv_dim)) }?;
        Ok(())
    }

    /// Batched PagedAttention decode (`batch` sequences, 1 query token each).
    /// Automatically dispatches **16-way Split-KV Decode** when `batch * n_q_heads <= 32`
    /// and `max_blocks_per_seq * block_size >= 1024` (`window == 0 || window >= 1024`) so all
    /// GPU SMs are saturated even for single-user `B = 1` at 32K–1M context!
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attn_decode(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_tables: &CudaSlice<u32>,
        seq_lens: &CudaSlice<u32>,
        batch: u32,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        let total_q = batch * n_q_heads;
        if total_q == 0 {
            return Ok(());
        }
        let max_seq_len = max_blocks_per_seq.saturating_mul(block_size);
        if self.decode_gqa_ok(n_q_heads, n_kv_heads, head_dim) {
            return self.decode_gqa_launch(
                out,
                q,
                k_pool,
                v_pool,
                block_tables,
                seq_lens,
                batch,
                max_blocks_per_seq,
                block_size,
                n_q_heads,
                n_kv_heads,
                head_dim,
                scale,
                window,
                softcap,
                kv_dtype,
            );
        }
        let n_parts = 16u32;
        let needed_partials = (total_q * n_parts) as usize * (2 + head_dim as usize);
        if total_q <= 32
            && max_seq_len >= 1024
            && (window == 0 || window >= 1024)
            && head_dim <= 512
            && needed_partials <= PARTIALS_CAP
        {
            let part_cfg = LaunchConfig {
                grid_dim: ((total_q * n_parts).max(1), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb_p = self.stream.launch_builder(&self.paged_attn_decode_part);
            lb_p.arg(&self.partials)
                .arg(q)
                .arg(k_pool)
                .arg(v_pool)
                .arg(block_tables)
                .arg(seq_lens)
                .arg(&max_blocks_per_seq)
                .arg(&block_size)
                .arg(&n_q_heads)
                .arg(&n_kv_heads)
                .arg(&head_dim)
                .arg(&scale)
                .arg(&window)
                .arg(&softcap)
                .arg(&kv_dtype)
                .arg(&n_parts);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_p.launch(part_cfg) }?;

            let red_cfg =
                LaunchConfig { grid_dim: (total_q.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut lb_r = self.stream.launch_builder(&self.paged_attn_decode_reduce);
            lb_r.arg(out).arg(&self.partials).arg(&total_q).arg(&n_parts).arg(&head_dim);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_r.launch(red_cfg) }?;
            return Ok(());
        }

        let cfg = LaunchConfig { grid_dim: (total_q.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.paged_attn_decode);
        lb.arg(out)
            .arg(q)
            .arg(k_pool)
            .arg(v_pool)
            .arg(block_tables)
            .arg(seq_lens)
            .arg(&max_blocks_per_seq)
            .arg(&block_size)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window)
            .arg(&softcap)
            .arg(&kv_dtype);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Whether the GQA-packed split-KV decode kernel serves this head geometry.
    fn decode_gqa_ok(&self, n_q_heads: u32, n_kv_heads: u32, head_dim: u32) -> bool {
        n_kv_heads > 0
            && n_q_heads.is_multiple_of(n_kv_heads)
            && head_dim.is_multiple_of(128)
            && head_dim <= 512
            && (n_q_heads / n_kv_heads) <= 16
            && (n_q_heads / n_kv_heads) * head_dim <= 4096
            && std::env::var("TLLM_DECODE_ATTN").map(|v| v != "legacy").unwrap_or(true)
    }

    /// GQA-packed decode: one CTA per (seq, kv head, split) serves the whole query group; KV is
    /// split so the grid covers ~2 waves of SMs (<= 64 splits, >= 128 keys each), then reduced.
    #[allow(clippy::too_many_arguments)]
    /// Split-KV count [`Self::paged_attn_decode`] picks on the GQA path (the only launch argument
    /// besides the block-table stride that depends on the sequence length; CUDA-graph keys).
    pub fn decode_gqa_splits(
        batch: u32,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        window: u32,
    ) -> u32 {
        let total_q = batch * n_q_heads;
        let max_seq_len = max_blocks_per_seq.saturating_mul(block_size);
        let ctas = batch * n_kv_heads;
        let eff_len = if window > 0 { max_seq_len.min(window) } else { max_seq_len };
        let mut n_splits = 256u32.div_ceil(ctas.max(1)).min(eff_len.div_ceil(128).max(1)).clamp(1, 64);
        while n_splits > 1 && (total_q * n_splits) as usize * (2 + head_dim as usize) > PARTIALS_CAP {
            n_splits -= 1;
        }
        n_splits
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_gqa_launch(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_tables: &CudaSlice<u32>,
        seq_lens: &CudaSlice<u32>,
        batch: u32,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        let total_q = batch * n_q_heads;
        let ctas = batch * n_kv_heads;
        let n_splits =
            Self::decode_gqa_splits(batch, max_blocks_per_seq, block_size, n_q_heads, n_kv_heads, head_dim, window);
        let f = &self.paged_attn_decode_gqa[(head_dim / 128).trailing_zeros() as usize];
        // Query-head groups per KV head (the kernel uses them only for short contexts, see the kernel docs).
        let g_tot = n_q_heads / n_kv_heads.max(1);
        let hgroups: u32 =
            if head_dim == 128 && g_tot >= 8 && !std::env::var("TLLM_ATTN_HG").is_ok_and(|v| v == "1") { 4 } else { 1 };
        let cfg = LaunchConfig { grid_dim: (ctas, n_splits, hgroups), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(f);
        lb.arg(&mut *out)
            .arg(&self.partials)
            .arg(q)
            .arg(k_pool)
            .arg(v_pool)
            .arg(block_tables)
            .arg(seq_lens)
            .arg(&max_blocks_per_seq)
            .arg(&block_size)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&scale)
            .arg(&window)
            .arg(&softcap)
            .arg(&kv_dtype)
            .arg(&n_splits);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        if n_splits > 1 {
            let red_cfg = LaunchConfig { grid_dim: (total_q, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut lb_r = self.stream.launch_builder(&self.paged_attn_decode_reduce);
            lb_r.arg(out).arg(&self.partials).arg(&total_q).arg(&n_splits).arg(&head_dim);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb_r.launch(red_cfg) }?;
        }
        Ok(())
    }

    /// Static-argument `m == 1` Split-KV PagedAttention decode (`n_parts = 8`) for CUDA-Graph capture:
    /// launch arguments are 100% invariant across all `seq_len = 1..max_context`!
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attn_decode_graph(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_tables: &CudaSlice<u32>,
        seq_lens: &CudaSlice<u32>,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        if self.decode_gqa_ok(n_q_heads, n_kv_heads, head_dim) {
            // Split count is fixed at capture from the static max length; each split's key range
            // is derived from the runtime `seq_lens`, and empty splits are skipped by the reduce.
            return self.decode_gqa_launch(
                out,
                q,
                k_pool,
                v_pool,
                block_tables,
                seq_lens,
                1,
                max_blocks_per_seq,
                block_size,
                n_q_heads,
                n_kv_heads,
                head_dim,
                scale,
                window,
                softcap,
                kv_dtype,
            );
        }
        let n_parts = 8u32;
        let total_q = n_q_heads;
        let part_cfg =
            LaunchConfig { grid_dim: ((total_q * n_parts).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb_p = self.stream.launch_builder(&self.paged_attn_decode_part);
        lb_p.arg(&self.partials)
            .arg(q)
            .arg(k_pool)
            .arg(v_pool)
            .arg(block_tables)
            .arg(seq_lens)
            .arg(&max_blocks_per_seq)
            .arg(&block_size)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window)
            .arg(&softcap)
            .arg(&kv_dtype)
            .arg(&n_parts);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb_p.launch(part_cfg) }?;

        let red_cfg = LaunchConfig { grid_dim: (total_q.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb_r = self.stream.launch_builder(&self.paged_attn_decode_reduce);
        lb_r.arg(out).arg(&self.partials).arg(&total_q).arg(&n_parts).arg(&head_dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb_r.launch(red_cfg) }?;
        Ok(())
    }

    /// Chunked-prefill & prefix-cache-aware PagedAttention (`chunk_len` query tokens starting at `start_pos`).
    /// On Ampere+ with head_dim 128/256/512 this runs the tensor-core FlashAttention-2 kernel
    /// (`flash_prefill_mma_hd*_f32`); otherwise the SRAM-tiled CUDA-core `paged_flash_prefill_f32`
    /// for GQA chunks `chunk_len >= 4`, and the per-row kernel for tiny chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attn_prefill(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        start_pos: u32,
        chunk_len: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        self.paged_attn_prefill_impl(
            out,
            q,
            k_pool,
            v_pool,
            block_table,
            start_pos,
            chunk_len,
            block_size,
            n_q_heads,
            n_kv_heads,
            head_dim,
            scale,
            window,
            softcap,
            kv_dtype,
            true,
        )
    }

    /// Whether [`Self::paged_attn_prefill`] has the tensor-core kernel for this head dim.
    pub fn has_flash_prefill_mma(&self, head_dim: u32) -> bool {
        Self::flash_mma_slot(head_dim).is_some_and(|i| self.flash_prefill_mma[i].is_some())
    }

    fn flash_mma_slot(head_dim: u32) -> Option<usize> {
        match head_dim {
            128 => Some(0),
            256 => Some(1),
            512 => Some(2),
            64 => Some(3),
            _ => None,
        }
    }

    /// Tensor-core flash prefill over a contiguous f16 `[cap, n_kv, hd]` KV cache (viewed as a single paged block;
    /// `hd` 128/256/512 with the `mma` PTX). `q`/`out` are `[chunk, n_q, hd]` f32; the chunk starts at `start_pos`.
    /// Returns `false` (and does nothing) when the kernel is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_prefill_contig_f16(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u8>,
        v: &CudaSlice<u8>,
        table0: &CudaSlice<u32>,
        start_pos: u32,
        chunk_len: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<bool> {
        let Some(slot) = Self::flash_mma_slot(head_dim) else { return Ok(false) };
        let Some(func) = &self.flash_prefill_mma[slot] else { return Ok(false) };
        if chunk_len < 4 || n_kv_heads == 0 || !n_q_heads.is_multiple_of(n_kv_heads) {
            return Ok(false);
        }
        let (rows, threads) = [(128u32, 256u32), (64, 256), (32, 256), (128, 256)][slot];
        let gqa = n_q_heads / n_kv_heads;
        let cfg = LaunchConfig {
            grid_dim: ((chunk_len * gqa).div_ceil(rows), n_kv_heads, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let (block_size, window, softcap, kv_dtype) = (1u32 << 30, 0u32, 0.0f32, 0u32);
        let mut lb = self.stream.launch_builder(func);
        lb.arg(out).arg(q).arg(k).arg(v).arg(table0).arg(&start_pos).arg(&chunk_len).arg(&block_size);
        lb.arg(&n_q_heads).arg(&n_kv_heads).arg(&scale).arg(&window).arg(&softcap).arg(&kv_dtype);
        // SAFETY: caller guarantees the cache holds `start_pos + chunk_len` tokens and the buffers are sized for the chunk.
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    /// [`Self::paged_attn_prefill`] with the tensor-core path switchable (`allow_mma = false`
    /// forces the CUDA-core kernels — used by `flash_prefill_bench` as the reference).
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attn_prefill_impl(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        start_pos: u32,
        chunk_len: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
        allow_mma: bool,
    ) -> Result<()> {
        if chunk_len == 0 {
            return Ok(());
        }
        let gqa_ok = n_kv_heads > 0 && n_q_heads >= n_kv_heads && n_q_heads.is_multiple_of(n_kv_heads);
        if let (true, true, Some(slot)) = (allow_mma && chunk_len >= 4, gqa_ok, Self::flash_mma_slot(head_dim)) {
            if let Some(func) = &self.flash_prefill_mma[slot] {
                // (rows per CTA, threads per CTA) — must match the `fa_entry!` configs in
                // tllm-kernels/src/kernels/flash_mma.rs.
                let (rows, threads) = [(128u32, 256u32), (64, 256), (32, 256), (128, 256)][slot];
                let gqa = n_q_heads / n_kv_heads;
                let cfg = LaunchConfig {
                    grid_dim: ((chunk_len * gqa).div_ceil(rows), n_kv_heads, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut lb = self.stream.launch_builder(func);
                lb.arg(out)
                    .arg(q)
                    .arg(k_pool)
                    .arg(v_pool)
                    .arg(block_table)
                    .arg(&start_pos)
                    .arg(&chunk_len)
                    .arg(&block_size)
                    .arg(&n_q_heads)
                    .arg(&n_kv_heads)
                    .arg(&scale)
                    .arg(&window)
                    .arg(&softcap)
                    .arg(&kv_dtype);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(cfg) }?;
                return Ok(());
            }
        }
        if chunk_len >= 4
            && head_dim <= 512
            && n_kv_heads > 0
            && n_q_heads >= n_kv_heads
            && n_q_heads.is_multiple_of(n_kv_heads)
        {
            let gqa = n_q_heads / n_kv_heads;
            let flash_cfg = LaunchConfig {
                grid_dim: ((chunk_len * gqa).div_ceil(8).max(1), n_kv_heads, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = self.stream.launch_builder(&self.paged_flash_prefill);
            lb.arg(out)
                .arg(q)
                .arg(k_pool)
                .arg(v_pool)
                .arg(block_table)
                .arg(&start_pos)
                .arg(&chunk_len)
                .arg(&block_size)
                .arg(&n_q_heads)
                .arg(&n_kv_heads)
                .arg(&head_dim)
                .arg(&scale)
                .arg(&window)
                .arg(&softcap)
                .arg(&kv_dtype);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(flash_cfg) }?;
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: ((chunk_len * n_q_heads).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.stream.launch_builder(&self.paged_attn_prefill);
        lb.arg(out)
            .arg(q)
            .arg(k_pool)
            .arg(v_pool)
            .arg(block_table)
            .arg(&start_pos)
            .arg(&chunk_len)
            .arg(&block_size)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&window)
            .arg(&softcap)
            .arg(&kv_dtype);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    // --- Phase 5 Frontier Kernel Launchers (`NemoChonk` / `DeepSeek` / `DFlash`) -----------

    /// Single-step per-channel causal short convolution (`kernel_size >= 2`), updating `conv_state`
    /// in place and optionally applying SiLU.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_step(
        &self,
        out: &mut CudaSlice<f32>,
        conv_state: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>,
        dim: u32,
        kernel_size: u32,
        apply_silu: bool,
    ) -> Result<()> {
        let null_ptr = 0u64;
        let silu_flag = u32::from(apply_silu);
        let mut lb = self.stream.launch_builder(&self.causal_conv1d_step);
        lb.arg(out).arg(conv_state).arg(x).arg(w);
        if let Some(bv) = bias {
            lb.arg(bv);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&dim).arg(&kernel_size).arg(&silu_flag);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(dim)) }?;
        Ok(())
    }

    /// Gated-DeltaNet / Mamba-2 recurrent linear-attention step (`NemoChonk`).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_step(
        &self,
        out: &mut CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        n_heads: u32,
        head_k: u32,
        head_v: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (n_heads.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.gated_delta_step);
        lb.arg(out).arg(state).arg(q).arg(k).arg(v).arg(decay).arg(beta).arg(&n_heads).arg(&head_k).arg(&head_v);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// GPU-fused `NemoChonk` Gated-DeltaProduct (`GDP`) multi-token / multi-sequence recurrence:
    /// fuses per-channel `causal_conv1d + SiLU`, `compute_gdp_decay`, `sigmoid(beta)`, L2 `q`/`k`
    /// normalization, and all `num_hh` Householder delta-rule steps into ONE kernel launch!
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_fused_tokens(
        &self,
        v_out: &mut CudaSlice<f32>,
        qkvg_all: &CudaSlice<f32>,
        ab_all: &CudaSlice<f32>,
        conv_w: Option<&CudaSlice<f32>>,
        conv_b: Option<&CudaSlice<f32>>,
        a_neg_exp: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        conv_state_ptrs: &CudaSlice<u64>,
        delta_state_ptrs: &CudaSlice<u64>,
        t_n: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        decay_min: Option<f32>,
        batched_seqs: bool,
    ) -> Result<()> {
        if t_n == 0 || nh_sh == 0 || num_hh == 0 {
            return Ok(());
        }
        let null_ptr = 0u64;
        let has_decay_min = u32::from(decay_min.is_some());
        let dmin_val = decay_min.unwrap_or(0.0);
        let batched_flag = u32::from(batched_seqs);
        let ctas = if batched_seqs { nh_sh * t_n } else { nh_sh };
        let cfg = LaunchConfig { grid_dim: (ctas.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.gdp_fused_tokens);
        lb.arg(v_out).arg(qkvg_all).arg(ab_all);
        if let Some(cw) = conv_w {
            lb.arg(cw);
        } else {
            lb.arg(&null_ptr);
        }
        if let Some(cb) = conv_b {
            lb.arg(cb);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(a_neg_exp)
            .arg(dt_bias)
            .arg(conv_state_ptrs)
            .arg(delta_state_ptrs)
            .arg(&t_n)
            .arg(&nh_sh)
            .arg(&num_hh)
            .arg(&head_k)
            .arg(&head_v)
            .arg(&kernel_size)
            .arg(&has_decay_min)
            .arg(&dmin_val)
            .arg(&batched_flag);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Whether [`Self::gdp_prefill_par`] supports this head geometry.
    pub fn gdp_par_supported(num_hh: u32, head_k: u32, kernel_size: u32) -> bool {
        (1..=4).contains(&num_hh) && head_k.is_multiple_of(32) && (32..=128).contains(&head_k) && kernel_size <= 9
    }

    /// Parallel single-sequence `GDP` prefill (`TLLM_GDP_PAR`): a token-parallel prologue
    /// (`conv + SiLU`, L2 norms, decay, `sigmoid(beta)` into `scratch`), a `conv_state` commit, and
    /// a column-parallel register-resident delta-rule scan. Same results as
    /// [`Self::gdp_fused_tokens`] with `batched_seqs = false` (up to fp32 dot-product order).
    /// `scratch` must hold `t_n * (conv_dim + ab_dim)` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_prefill_par(
        &self,
        v_out: &mut CudaSlice<f32>,
        scratch: &mut CudaSlice<f32>,
        qkvg_all: &CudaSlice<f32>,
        ab_all: &CudaSlice<f32>,
        conv_w: Option<&CudaSlice<f32>>,
        conv_b: Option<&CudaSlice<f32>>,
        a_neg_exp: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        conv_state_ptrs: &CudaSlice<u64>,
        delta_state_ptrs: &CudaSlice<u64>,
        t_n: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        decay_min: Option<f32>,
    ) -> Result<()> {
        self.gdp_prefill_par_ex(
            v_out,
            scratch,
            qkvg_all,
            ab_all,
            conv_w,
            conv_b,
            a_neg_exp,
            dt_bias,
            conv_state_ptrs,
            delta_state_ptrs,
            None,
            None,
            t_n,
            nh_sh,
            num_hh,
            head_k,
            head_v,
            kernel_size,
            decay_min,
            false,
        )
    }

    /// Extended parallel register-resident `GDP` runner supporting:
    /// - `batched_seqs = false` (1 sequence of `t_n` sequential tokens, with optional per-token
    ///   `save_conv` / `save_delta` checkpoints for zero-replay MTP verification!)
    /// - `batched_seqs = true` (`t_n` independent sequences of 1 token each, saturating all SMs!).
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_prefill_par_ex(
        &self,
        v_out: &mut CudaSlice<f32>,
        scratch: &mut CudaSlice<f32>,
        qkvg_all: &CudaSlice<f32>,
        ab_all: &CudaSlice<f32>,
        conv_w: Option<&CudaSlice<f32>>,
        conv_b: Option<&CudaSlice<f32>>,
        a_neg_exp: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        conv_state_ptrs: &CudaSlice<u64>,
        delta_state_ptrs: &CudaSlice<u64>,
        save_conv: Option<&mut CudaSlice<f32>>,
        save_delta: Option<&mut CudaSlice<f32>>,
        t_n: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        decay_min: Option<f32>,
        batched_seqs: bool,
    ) -> Result<()> {
        if t_n == 0 || nh_sh == 0 || num_hh == 0 {
            return Ok(());
        }
        let q_dim = nh_sh * head_k;
        let conv_dim = q_dim + num_hh * q_dim + num_hh * nh_sh * head_v;
        let total_qkvg = conv_dim + nh_sh * head_v;
        let ab_dim = nh_sh + num_hh * nh_sh;
        let conv_len = (t_n * conv_dim) as usize;
        if scratch.len() < conv_len + (t_n * ab_dim) as usize {
            anyhow::bail!("gdp_prefill_par_ex: scratch too small");
        }
        let null_ptr = 0u64;
        let has_decay_min = u32::from(decay_min.is_some());
        let dmin_val = decay_min.unwrap_or(0.0);
        let batched_flag = u32::from(batched_seqs);
        let (mut conv_out, mut ab_out) = scratch.split_at_mut(conv_len);
        {
            let cfg = LaunchConfig { grid_dim: (nh_sh, t_n, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&self.gdp_prep_tokens);
            lb.arg(&mut conv_out).arg(&mut ab_out).arg(qkvg_all).arg(ab_all);
            if let Some(cw) = conv_w {
                lb.arg(cw);
            } else {
                lb.arg(&null_ptr);
            }
            if let Some(cb) = conv_b {
                lb.arg(cb);
            } else {
                lb.arg(&null_ptr);
            }
            lb.arg(a_neg_exp)
                .arg(dt_bias)
                .arg(conv_state_ptrs)
                .arg(&nh_sh)
                .arg(&num_hh)
                .arg(&head_k)
                .arg(&head_v)
                .arg(&kernel_size)
                .arg(&has_decay_min)
                .arg(&dmin_val)
                .arg(&batched_flag);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
        }
        if conv_w.is_some() {
            let cfg_c = LaunchConfig {
                grid_dim: (conv_dim.div_ceil(THREADS).max(1), if batched_seqs { t_n } else { 1 }, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = self.stream.launch_builder(&self.gdp_conv_state_commit);
            lb.arg(conv_state_ptrs);
            if let Some(sc) = save_conv {
                lb.arg(sc);
            } else {
                lb.arg(&null_ptr);
            }
            lb.arg(qkvg_all).arg(&t_n).arg(&conv_dim).arg(&total_qkvg).arg(&kernel_size).arg(&batched_flag);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg_c) }?;
        }
        let gx = if batched_seqs { nh_sh * t_n } else { nh_sh };
        let cfg = LaunchConfig { grid_dim: (gx, head_v.div_ceil(4), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.gdp_scan_cols);
        lb.arg(v_out);
        if let Some(sd) = save_delta {
            lb.arg(sd);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&mut conv_out)
            .arg(&mut ab_out)
            .arg(delta_state_ptrs)
            .arg(&t_n)
            .arg(&nh_sh)
            .arg(&num_hh)
            .arg(&head_k)
            .arg(&head_v)
            .arg(&batched_flag);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Scatter `n_tokens × idx_dim` DSA indexer keys into a paged `FP8_E4M3` pool.
    pub fn dsa_index_write_fp8(
        &self,
        idx_pool: &mut CudaSlice<u8>,
        src_k_idx: &CudaSlice<f32>,
        slots: &CudaSlice<u32>,
        n_tokens: u32,
        idx_dim: u32,
    ) -> Result<()> {
        if n_tokens == 0 || idx_dim == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.dsa_index_write_fp8);
        lb.arg(idx_pool).arg(src_k_idx).arg(slots).arg(&n_tokens).arg(&idx_dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n_tokens * idx_dim)) }?;
        Ok(())
    }

    /// Score `seq_len` paged `FP8_E4M3` indexer keys against query indexer `q_idx[idx_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_index_score_fp8(
        &self,
        scores: &mut CudaSlice<f32>,
        q_idx: &CudaSlice<f32>,
        idx_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        seq_len: u32,
        block_size: u32,
        idx_dim: u32,
        scale: f32,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.dsa_index_score_fp8);
        lb.arg(scores)
            .arg(q_idx)
            .arg(idx_pool)
            .arg(block_table)
            .arg(&seq_len)
            .arg(&block_size)
            .arg(&idx_dim)
            .arg(&scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(seq_len)) }?;
        Ok(())
    }

    /// Multi-head ReLU-weighted `FP8_E4M3` DSA Lightning Indexer scorer on GPU:
    /// `scores[j] = sum_{ih=0..idx_heads} w_vec[ih] * max(0.0, dot(q_all[ih], k_idx[j])) * w_scale`
    /// (when `pin_tail > 0`, pins sink `0` and `seq_len - pin_tail .. seq_len` to `f32::INFINITY`).
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_index_multihead_score_fp8(
        &self,
        scores: &mut CudaSlice<f32>,
        q_all: &CudaSlice<f32>,
        w_vec: &CudaSlice<f32>,
        idx_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        seq_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
        pin_tail: u32,
    ) -> Result<()> {
        self.dsa_index_multihead_score_fp8_row(
            scores,
            q_all,
            w_vec,
            idx_pool,
            block_table,
            seq_len,
            block_size,
            idx_heads,
            idx_dim,
            w_scale,
            pin_tail,
            0,
        )
    }

    /// Batched-row variant of [`Self::dsa_index_multihead_score_fp8`]: reads `q_all` row `row_idx`
    /// (`offset = row_idx * idx_heads * idx_dim`) and `w_vec` row `row_idx` (`offset = row_idx * idx_heads`).
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_index_multihead_score_fp8_row(
        &self,
        scores: &mut CudaSlice<f32>,
        q_all: &CudaSlice<f32>,
        w_vec: &CudaSlice<f32>,
        idx_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        seq_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
        pin_tail: u32,
        row_idx: u32,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let cfg =
            LaunchConfig { grid_dim: (seq_len.div_ceil(4).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.dsa_index_multihead_score_fp8);
        lb.arg(scores)
            .arg(q_all)
            .arg(w_vec)
            .arg(idx_pool)
            .arg(block_table)
            .arg(&seq_len)
            .arg(&block_size)
            .arg(&idx_heads)
            .arg(&idx_dim)
            .arg(&w_scale)
            .arg(&pin_tail)
            .arg(&row_idx);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Exact on-GPU DSA Top-K selection: selects the top `topk` indices from `scores[0..seq_len]`
    /// and writes them **sorted ascending** into `out_indices[0..min(topk, seq_len)]`.
    pub fn dsa_topk_select(
        &self,
        out_indices: &mut CudaSlice<u32>,
        scores: &CudaSlice<f32>,
        seq_len: u32,
        topk: u32,
    ) -> Result<()> {
        if seq_len == 0 || topk == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.dsa_topk_select);
        lb.arg(out_indices).arg(scores).arg(&seq_len).arg(&topk);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Whether the row-batched DSA kernels (`TLLM_DSA_BATCHED`) support this geometry.
    pub fn dsa_rows_supported(idx_heads: u32, idx_dim: u32, n_q_heads: u32, n_kv_heads: u32, head_dim: u32) -> bool {
        (1..=16).contains(&idx_heads)
            && idx_dim > 0
            && idx_dim.is_multiple_of(32)
            && n_kv_heads > 0
            && n_q_heads.is_multiple_of(n_kv_heads)
            && head_dim.is_multiple_of(32)
            && (32..=256).contains(&head_dim)
    }

    /// Row-batched causal Lightning Indexer scores: local row `r` (global `row_off + r`) scores keys
    /// `0 .. len_base + r` into `scores[r * s_stride ..]` (see `dsa_index_score_rows_fp8_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_index_score_rows_fp8(
        &self,
        scores: &mut CudaSlice<f32>,
        q_all: &CudaSlice<f32>,
        w_vec: &CudaSlice<f32>,
        idx_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        n_rows: u32,
        s_stride: u32,
        len_base: u32,
        row_off: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let max_len = len_base + n_rows - 1;
        let cfg = LaunchConfig {
            grid_dim: (max_len.div_ceil(64), n_rows.div_ceil(16), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.stream.launch_builder(&self.dsa_index_score_rows_fp8);
        lb.arg(scores)
            .arg(q_all)
            .arg(w_vec)
            .arg(idx_pool)
            .arg(block_table)
            .arg(&n_rows)
            .arg(&s_stride)
            .arg(&len_base)
            .arg(&row_off)
            .arg(&block_size)
            .arg(&idx_heads)
            .arg(&idx_dim)
            .arg(&w_scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// CUDA-graph single-row Lightning Indexer scores: like [`Self::dsa_index_score_rows_fp8`] with
    /// `n_rows = 1`, `row_off = 0`, `len_base = lens[0]` read on device; the grid covers `cap_len`
    /// keys (`scores` must hold `cap_len` floats, keys `>= lens[0]` are skipped).
    #[allow(clippy::too_many_arguments)]
    pub fn nc_dsa_score_row_dev_fp8(
        &self,
        scores: &mut CudaSlice<f32>,
        q_all: &CudaSlice<f32>,
        w_vec: &CudaSlice<f32>,
        idx_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        lens: &CudaSlice<u32>,
        cap_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
    ) -> Result<()> {
        anyhow::ensure!(scores.len() >= cap_len as usize, "nc_dsa_score_row_dev_fp8: scores < cap_len");
        let (n_rows, row_off) = (1u32, 0u32);
        let cfg =
            LaunchConfig { grid_dim: (cap_len.div_ceil(64).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.nc_dsa_score_rows_dev);
        lb.arg(scores).arg(q_all).arg(w_vec).arg(idx_pool).arg(block_table).arg(&n_rows).arg(&cap_len).arg(lens);
        lb.arg(&row_off).arg(&block_size).arg(&idx_heads).arg(&idx_dim).arg(&w_scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Multi-sequence Lightning Indexer scores for batched decode: row `b` scores `seq_lens[b]` keys
    /// through `block_table[b * bt_stride ..]` into `scores[b * s_stride ..]` (skips rows with
    /// `seq_lens[b] <= min_len`).
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_index_score_seqs_fp8(
        &self,
        scores: &mut CudaSlice<f32>,
        q_all: &CudaSlice<f32>,
        w_vec: &CudaSlice<f32>,
        idx_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        seq_lens: &CudaSlice<u32>,
        n_seqs: u32,
        max_len: u32,
        bt_stride: u32,
        s_stride: u32,
        min_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
    ) -> Result<()> {
        if n_seqs == 0 || max_len == 0 {
            return Ok(());
        }
        let cfg =
            LaunchConfig { grid_dim: (max_len.div_ceil(4), n_seqs, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.dsa_index_score_seqs_fp8);
        lb.arg(scores)
            .arg(q_all)
            .arg(w_vec)
            .arg(idx_pool)
            .arg(block_table)
            .arg(seq_lens)
            .arg(&bt_stride)
            .arg(&s_stride)
            .arg(&min_len)
            .arg(&block_size)
            .arg(&idx_heads)
            .arg(&idx_dim)
            .arg(&w_scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Row-batched exact DSA top-k (one CTA per row, same algorithm as [`Self::dsa_topk_select`]).
    #[allow(clippy::too_many_arguments)]
    pub fn dsa_topk_select_rows(
        &self,
        out_indices: &mut CudaSlice<u32>,
        scores: &CudaSlice<f32>,
        n_rows: u32,
        s_stride: u32,
        len_base: u32,
        topk: u32,
        out_stride: u32,
        row_off: u32,
        lens: Option<&CudaSlice<u32>>,
    ) -> Result<()> {
        if n_rows == 0 || topk == 0 {
            return Ok(());
        }
        let null_ptr = 0u64;
        let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.dsa_topk_select_rows);
        lb.arg(out_indices).arg(scores).arg(&s_stride).arg(&len_base).arg(&topk).arg(&out_stride).arg(&row_off);
        if let Some(l) = lens {
            lb.arg(l);
        } else {
            lb.arg(&null_ptr);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Row-batched DSA sparse attention over per-row selection lists `sel[(row_off + r) * sel_stride ..]`
    /// (`n_sel` each). `n_splits > 1` splits each row's selection flash-decoding style through
    /// `part` (`>= n_rows * n_splits * n_q_heads * (head_dim + 2)` floats) plus a merge launch.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attn_dsa_sparse_rows(
        &self,
        out: &mut CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        sel: &CudaSlice<u32>,
        sel_stride: u32,
        n_sel: u32,
        n_rows: u32,
        row_off: u32,
        n_splits: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        softcap: f32,
        kv_dtype: u32,
        bt_stride: u32,
        lens: Option<&CudaSlice<u32>>,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let null_ptr = 0u64;
        let n_splits = n_splits.max(1);
        let mma_slot = match head_dim {
            128 => Some(0),
            256 => Some(1),
            _ => None,
        };
        let uniform = bt_stride == 0 && lens.is_none();
        if let (1, true, Some(func)) = (n_splits, uniform, mma_slot.and_then(|i| self.flash_sparse_mma[i].as_ref())) {
            let gqa = n_q_heads / n_kv_heads.max(1);
            let cfg = LaunchConfig {
                grid_dim: (n_rows * gqa.div_ceil(16), n_kv_heads.max(1), 1),
                block_dim: (head_dim / 64 * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = self.stream.launch_builder(func);
            lb.arg(out)
                .arg(q)
                .arg(k_pool)
                .arg(v_pool)
                .arg(block_table)
                .arg(sel)
                .arg(&sel_stride)
                .arg(&n_sel)
                .arg(&row_off)
                .arg(&block_size)
                .arg(&n_q_heads)
                .arg(&n_kv_heads)
                .arg(&scale)
                .arg(&softcap)
                .arg(&kv_dtype);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
            return Ok(());
        }
        let ml_len = (n_rows * n_splits * n_q_heads * 2) as usize;
        if n_splits > 1 && part.len() < ml_len + (n_rows * n_splits * n_q_heads * head_dim) as usize {
            anyhow::bail!("paged_attn_dsa_sparse_rows: partial scratch too small");
        }
        let g = n_q_heads / n_kv_heads.max(1);
        let cfg = LaunchConfig {
            grid_dim: (n_rows, n_splits, n_kv_heads.max(1) * g.div_ceil(16)),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let split_at = if n_splits > 1 { ml_len } else { part.len().min(1) };
        let (mut part_ml, mut part_acc) = part.split_at_mut(split_at);
        {
            let mut lb = self.stream.launch_builder(&self.paged_attn_dsa_sparse_rows);
            lb.arg(&mut *out)
                .arg(&mut part_ml)
                .arg(&mut part_acc)
                .arg(q)
                .arg(k_pool)
                .arg(v_pool)
                .arg(block_table)
                .arg(sel)
                .arg(&sel_stride)
                .arg(&n_sel)
                .arg(&row_off)
                .arg(&block_size)
                .arg(&n_q_heads)
                .arg(&n_kv_heads)
                .arg(&head_dim)
                .arg(&scale)
                .arg(&softcap)
                .arg(&kv_dtype)
                .arg(&n_splits)
                .arg(&bt_stride);
            if let Some(l) = lens {
                lb.arg(l);
            } else {
                lb.arg(&null_ptr);
            }
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
        }
        if n_splits > 1 {
            let cfg = LaunchConfig { grid_dim: (n_rows, n_q_heads, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut lb = self.stream.launch_builder(&self.paged_attn_dsa_sparse_reduce);
            lb.arg(out)
                .arg(&mut part_ml)
                .arg(&mut part_acc)
                .arg(&row_off)
                .arg(&n_q_heads)
                .arg(&head_dim)
                .arg(&n_splits);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg) }?;
        }
        Ok(())
    }

    /// DSA Sparse PagedAttention over `n_selected` top-k token positions `selected_pos[0..n_selected]`.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attn_dsa_sparse(
        &self,
        out: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k_pool: &CudaSlice<u8>,
        v_pool: &CudaSlice<u8>,
        block_table: &CudaSlice<u32>,
        selected_pos: &CudaSlice<u32>,
        n_selected: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        softcap: f32,
        kv_dtype: u32,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (n_q_heads.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.paged_attn_dsa_sparse);
        lb.arg(out)
            .arg(q)
            .arg(k_pool)
            .arg(v_pool)
            .arg(block_table)
            .arg(selected_pos)
            .arg(&n_selected)
            .arg(&block_size)
            .arg(&n_q_heads)
            .arg(&n_kv_heads)
            .arg(&head_dim)
            .arg(&scale)
            .arg(&softcap)
            .arg(&kv_dtype);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Hyper-connection residual mixing: `x[i] = alpha * x[i] + beta * branch[i]`.
    pub fn hyper_connect_mix(
        &self,
        x: &mut CudaSlice<f32>,
        branch: &CudaSlice<f32>,
        alpha: f32,
        beta: f32,
        n: u32,
    ) -> Result<()> {
        let mut lb = self.stream.launch_builder(&self.hyper_connect_mix);
        lb.arg(x).arg(branch).arg(&alpha).arg(&beta).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Raw device addresses of up to four wide-residual streams (unused slots alias stream 0 and
    /// are never read: the kernels bound every access by `n_streams` / the masks).
    fn hc_stream_ptrs(&self, streams: &[CudaSlice<f32>]) -> [u64; 4] {
        let mut p = [0u64; 4];
        for (i, st) in streams.iter().enumerate().take(4) {
            p[i] = st.device_ptr(&self.stream).0;
        }
        for i in streams.len().min(4)..4 {
            p[i] = p[0];
        }
        p
    }

    /// Fused wide-residual readout `out[i] = sum_j c_j * streams[j][off + i]` (`i < n`), see
    /// `nc_hc_read_f32` and [`NcHcRead`]. `streams.len() <= 4`.
    pub fn nc_hc_read(
        &self,
        out: &mut CudaSlice<f32>,
        streams: &[CudaSlice<f32>],
        coef: &NcHcRead,
        off: u32,
        n: u32,
    ) -> Result<()> {
        anyhow::ensure!(!streams.is_empty() && streams.len() <= 4, "nc_hc_read: 1..=4 streams");
        let p = self.hc_stream_ptrs(streams);
        let n_streams = streams.len() as u32;
        let mut lb = self.stream.launch_builder(&self.nc_hc_read);
        lb.arg(out).arg(&p[0]).arg(&p[1]).arg(&p[2]).arg(&p[3]).arg(&off).arg(&n).arg(&n_streams).arg(&coef.mask);
        lb.arg(&coef.c[0]).arg(&coef.c[1]).arg(&coef.c[2]).arg(&coef.c[3]);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Fused wide-residual readout + RMSNorm over `n_rows x dim` (bit-identical to
    /// [`Self::nc_hc_read`] followed by [`Self::rms_norm`]); also stores the readout in `read_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn nc_hc_read_norm(
        &self,
        norm_out: &mut CudaSlice<f32>,
        read_out: &mut CudaSlice<f32>,
        streams: &[CudaSlice<f32>],
        coef: &NcHcRead,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        anyhow::ensure!(!streams.is_empty() && streams.len() <= 4, "nc_hc_read_norm: 1..=4 streams");
        let p = self.hc_stream_ptrs(streams);
        let n_streams = streams.len() as u32;
        let mut lb = self.stream.launch_builder(&self.nc_hc_read_norm);
        lb.arg(norm_out).arg(read_out).arg(&p[0]).arg(&p[1]).arg(&p[2]).arg(&p[3]).arg(w).arg(&eps);
        lb.arg(&n_rows).arg(&dim).arg(&n_streams).arg(&coef.mask);
        lb.arg(&coef.c[0]).arg(&coef.c[1]).arg(&coef.c[2]).arg(&coef.c[3]);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Fused wide-residual readout + `RMSNorm` + `ActQ8` quantization (`dim % 32 == 0`).
    /// Both `norm_out` and `read_out` are optional (`None` skips writing them!).
    #[allow(clippy::too_many_arguments)]
    pub fn nc_hc_read_norm_quant_q8(
        &self,
        out_act: &mut CudaSlice<u8>,
        norm_out: Option<&mut CudaSlice<f32>>,
        read_out: Option<&mut CudaSlice<f32>>,
        streams: &[CudaSlice<f32>],
        coef: &NcHcRead,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        anyhow::ensure!(!streams.is_empty() && streams.len() <= 4, "nc_hc_read_norm_quant_q8: 1..=4 streams");
        anyhow::ensure!(dim.is_multiple_of(32), "nc_hc_read_norm_quant_q8: dim {dim} must be multiple of 32");
        let p = self.hc_stream_ptrs(streams);
        let n_streams = streams.len() as u32;
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.nc_hc_read_norm_quant_q8);
        lb.arg(out_act);
        if let Some(no) = norm_out {
            lb.arg(no);
        } else {
            lb.arg(&null_ptr);
        }
        if let Some(ro) = read_out {
            lb.arg(ro);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&p[0]).arg(&p[1]).arg(&p[2]).arg(&p[3]).arg(w).arg(&eps);
        lb.arg(&n_rows).arg(&dim).arg(&n_streams).arg(&coef.mask);
        lb.arg(&coef.c[0]).arg(&coef.c[1]).arg(&coef.c[2]).arg(&coef.c[3]);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Fused GDP output gate (`v_out *= silu(gate)`) + grouped `RMSNorm(head_v)` * `nw` + `ActQ8`
    /// quantization (`head_v % 32 == 0`). Replaces 4 kernel launches per GDP layer with 1!
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_gate_norm_quant_q8(
        &self,
        out_act: Option<&mut CudaSlice<u8>>,
        v_out: &mut CudaSlice<f32>,
        qkvg_all: &CudaSlice<f32>,
        nw: Option<&CudaSlice<f32>>,
        eps: f32,
        t_n: u32,
        nh_sh: u32,
        head_v: u32,
        total_qkvg: u32,
        conv_dim: u32,
    ) -> Result<()> {
        if t_n == 0 || nh_sh == 0 || head_v == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let nw_is_full = u32::from(nw.is_some_and(|w| w.len() > head_v as usize));
        let cfg = LaunchConfig { grid_dim: (t_n * nh_sh, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.gdp_gate_norm_quant_q8);
        if let Some(oa) = out_act {
            lb.arg(oa);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(v_out).arg(qkvg_all);
        if let Some(w) = nw {
            lb.arg(w);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&eps).arg(&t_n).arg(&nh_sh).arg(&head_v).arg(&total_qkvg).arg(&conv_dim).arg(&nw_is_full);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused in-place wide-residual write + retention mix of all streams (see `nc_hc_write_f32`
    /// and [`NcHcWrite`]). `streams.len() <= 4`.
    pub fn nc_hc_write(
        &self,
        streams: &mut [CudaSlice<f32>],
        branch: &CudaSlice<f32>,
        coef: &NcHcWrite,
        n: u32,
    ) -> Result<()> {
        anyhow::ensure!(!streams.is_empty() && streams.len() <= 4, "nc_hc_write: 1..=4 streams");
        let p = self.hc_stream_ptrs(streams);
        let n_streams = streams.len() as u32;
        let mut lb = self.stream.launch_builder(&self.nc_hc_write);
        lb.arg(&p[0]).arg(&p[1]).arg(&p[2]).arg(&p[3]).arg(branch).arg(&n).arg(&n_streams);
        lb.arg(&coef.mask).arg(&coef.wmask);
        for row in &coef.m {
            for v in row {
                lb.arg(v);
            }
        }
        for v in &coef.w {
            lb.arg(v);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Coalesced PCIe write from GPU `src[src_off .. src_off + n]` into device-mapped pinned host slot `dst_u64`.
    pub fn shm_write(&self, dst_u64: u64, src: &CudaSlice<f32>, src_off: u32, n: u32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.shm_write);
        lb.arg(&dst_u64).arg(src).arg(&src_off).arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Single-pass PCIe zero-copy all-reduce sum from `ptrs[0..w]` (`w <= 8`) into `dst[dst_off .. dst_off + n]`.
    pub fn shm_allreduce_sum(
        &self,
        dst: &mut CudaSlice<f32>,
        dst_off: u32,
        ptrs: &[u64; 8],
        w: u32,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.shm_allreduce_sum);
        lb.arg(dst)
            .arg(&dst_off)
            .arg(&ptrs[0])
            .arg(&ptrs[1])
            .arg(&ptrs[2])
            .arg(&ptrs[3])
            .arg(&ptrs[4])
            .arg(&ptrs[5])
            .arg(&ptrs[6])
            .arg(&ptrs[7])
            .arg(&w)
            .arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(n)) }?;
        Ok(())
    }

    /// Single-kernel `vLLM` `custom_all_reduce.cuh` 1-stage GPU-spinning PCIe all-reduce (`grid = (16, 1, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn custom_allreduce_1stage(
        &self,
        own_buf: &mut CudaSlice<f32>,
        buf_off: u32,
        ptrs: &[u64; 8],
        ready_flags_u64: u64,
        done_flags_u64: u64,
        rank: u32,
        w: u32,
        n: u32,
        seq: &CudaSlice<u32>,
        slot_stride: u32,
        flag_slot_stride: u32,
    ) -> Result<()> {
        if n == 0 || w <= 1 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (16, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.custom_allreduce_1stage);
        lb.arg(own_buf)
            .arg(&buf_off)
            .arg(&ptrs[0])
            .arg(&ptrs[1])
            .arg(&ptrs[2])
            .arg(&ptrs[3])
            .arg(&ptrs[4])
            .arg(&ptrs[5])
            .arg(&ptrs[6])
            .arg(&ptrs[7])
            .arg(&ready_flags_u64)
            .arg(&done_flags_u64)
            .arg(&rank)
            .arg(&w)
            .arg(&n)
            .arg(seq)
            .arg(&slot_stride)
            .arg(&flag_slot_stride);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Single-kernel 1-stage BF16 GPU-spinning PCIe all-reduce (`grid = (16, 1, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn custom_allreduce_1stage_bf16(
        &self,
        own_buf: &mut CudaSlice<f32>,
        buf_off: u32,
        ptrs: &[u64; 8],
        ready_flags_u64: u64,
        done_flags_u64: u64,
        rank: u32,
        w: u32,
        n: u32,
        seq: &CudaSlice<u32>,
        slot_stride: u32,
        flag_slot_stride: u32,
    ) -> Result<()> {
        if n == 0 || w <= 1 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (16, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.custom_allreduce_1stage_bf16);
        lb.arg(own_buf)
            .arg(&buf_off)
            .arg(&ptrs[0])
            .arg(&ptrs[1])
            .arg(&ptrs[2])
            .arg(&ptrs[3])
            .arg(&ptrs[4])
            .arg(&ptrs[5])
            .arg(&ptrs[6])
            .arg(&ptrs[7])
            .arg(&ready_flags_u64)
            .arg(&done_flags_u64)
            .arg(&rank)
            .arg(&w)
            .arg(&n)
            .arg(seq)
            .arg(&slot_stride)
            .arg(&flag_slot_stride);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Single-kernel 2-stage BF16 Reduce-Scatter + All-Gather PCIe all-reduce (`grid = (16, 1, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn custom_allreduce_2stage_bf16(
        &self,
        own_buf: &mut CudaSlice<f32>,
        buf_off: u32,
        ptrs: &[u64; 8],
        ready_flags_u64: u64,
        done_flags_u64: u64,
        rank: u32,
        w: u32,
        n: u32,
        seq: &CudaSlice<u32>,
        slot_stride: u32,
        flag_slot_stride: u32,
    ) -> Result<()> {
        if n == 0 || w <= 1 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (16, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.custom_allreduce_2stage_bf16);
        lb.arg(own_buf)
            .arg(&buf_off)
            .arg(&ptrs[0])
            .arg(&ptrs[1])
            .arg(&ptrs[2])
            .arg(&ptrs[3])
            .arg(&ptrs[4])
            .arg(&ptrs[5])
            .arg(&ptrs[6])
            .arg(&ptrs[7])
            .arg(&ready_flags_u64)
            .arg(&done_flags_u64)
            .arg(&rank)
            .arg(&w)
            .arg(&n)
            .arg(seq)
            .arg(&slot_stride)
            .arg(&flag_slot_stride);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// 1-stage Push-Only P2P BAR1 BF16 All-Reduce (`grid = (16, 1, 1)`, 0 PCIe reads!).
    pub fn custom_allreduce_push_1stage_bf16(
        &self,
        own_buf: &mut CudaSlice<f32>,
        buf_off: u32,
        ptrs: &[u64; 8],
        rank: u32,
        w: u32,
        n: u32,
    ) -> Result<()> {
        if n == 0 || w <= 1 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (16, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.custom_allreduce_push_1stage_bf16);
        lb.arg(own_buf)
            .arg(&buf_off)
            .arg(&ptrs[0])
            .arg(&ptrs[1])
            .arg(&ptrs[2])
            .arg(&ptrs[3])
            .arg(&ptrs[4])
            .arg(&ptrs[5])
            .arg(&ptrs[6])
            .arg(&ptrs[7])
            .arg(&rank)
            .arg(&w)
            .arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// 2-stage Push-Only P2P BAR1 BF16 Reduce-Scatter + All-Gather (`grid = (16, 1, 1)`, 0 PCIe reads!).
    pub fn custom_allreduce_push_2stage_bf16(
        &self,
        own_buf: &mut CudaSlice<f32>,
        buf_off: u32,
        ptrs: &[u64; 8],
        rank: u32,
        w: u32,
        n: u32,
    ) -> Result<()> {
        if n == 0 || w <= 1 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (16, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.custom_allreduce_push_2stage_bf16);
        lb.arg(own_buf)
            .arg(&buf_off)
            .arg(&ptrs[0])
            .arg(&ptrs[1])
            .arg(&ptrs[2])
            .arg(&ptrs[3])
            .arg(&ptrs[4])
            .arg(&ptrs[5])
            .arg(&ptrs[6])
            .arg(&ptrs[7])
            .arg(&rank)
            .arg(&w)
            .arg(&n);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused `RMSNorm` + `ActQ8` quantization (`dim % 32 == 0`). `norm_out` is optional (`None` skips `f32` store!).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_quantize_q8(
        &self,
        out_act: &mut CudaSlice<u8>,
        norm_out: Option<&mut CudaSlice<f32>>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        anyhow::ensure!(dim.is_multiple_of(32), "rms_norm_quantize_q8: dim {dim} must be multiple of 32");
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.rms_norm_quantize_q8);
        lb.arg(out_act);
        if let Some(no) = norm_out {
            lb.arg(no);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(x).arg(w).arg(&eps).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Fused in-place residual add (`x += r`) + `RMSNorm` + `ActQ8` quantization (`dim % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_add_quantize_q8(
        &self,
        out_act: &mut CudaSlice<u8>,
        norm_out: Option<&mut CudaSlice<f32>>,
        x: &mut CudaSlice<f32>,
        r: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) -> Result<()> {
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        anyhow::ensure!(dim.is_multiple_of(32), "rms_norm_add_quantize_q8: dim {dim} must be multiple of 32");
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.rms_norm_add_quantize_q8);
        lb.arg(out_act);
        if let Some(no) = norm_out {
            lb.arg(no);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(x).arg(r).arg(w).arg(&eps).arg(&n_rows).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }

    /// Fused `[gate; up]` activation + `ActQ8` quantization (`inter % 32 == 0`).
    pub fn gated_mlp_split_quant_q8(
        &self,
        out_act: &mut CudaSlice<u8>,
        out_f32: Option<&mut CudaSlice<f32>>,
        gate_up: &CudaSlice<f32>,
        m: u32,
        inter: u32,
        act_kind: u32,
        clamp: f32,
    ) -> Result<()> {
        if m == 0 || inter == 0 {
            return Ok(());
        }
        anyhow::ensure!(inter.is_multiple_of(32), "gated_mlp_split_quant_q8: inter {inter} must be multiple of 32");
        let total_blks = m * (inter / 32);
        let cfg = LaunchConfig {
            grid_dim: (total_blks.div_ceil(8).max(1), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.gated_mlp_split_quant_q8);
        lb.arg(out_act);
        if let Some(of) = out_f32 {
            lb.arg(of);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(gate_up).arg(&m).arg(&inter).arg(&act_kind).arg(&clamp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Fused `[gate; up]` activation (`out[r, c] = act(gate_up[r, c]) * gate_up[r, inter + c]`,
    /// `act_kind`: `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu` with `clamp`).
    pub fn gated_mlp_split(
        &self,
        out: &mut CudaSlice<f32>,
        gate_up: &CudaSlice<f32>,
        m: u32,
        inter: u32,
        act_kind: u32,
        clamp: f32,
    ) -> Result<()> {
        let total = m * inter;
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.gated_mlp_split);
        lb.arg(out).arg(gate_up).arg(&m).arg(&inter).arg(&act_kind).arg(&clamp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Deinterleave `src: [m, d0 + d1]` into `o0: [m, d0]` and `o1: [m, d1]` in one launch.
    pub fn split2_rows(
        &self,
        o0: &mut CudaSlice<f32>,
        o1: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        m: u32,
        d0: u32,
        d1: u32,
    ) -> Result<()> {
        let total = m * (d0 + d1);
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.split2_rows);
        lb.arg(o0).arg(o1).arg(src).arg(&m).arg(&d0).arg(&d1);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Deinterleave `src: [m, d0 + d1 + d2]` into `o0`, `o1`, `o2` in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn split3_rows(
        &self,
        o0: &mut CudaSlice<f32>,
        o1: &mut CudaSlice<f32>,
        o2: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        m: u32,
        d0: u32,
        d1: u32,
        d2: u32,
    ) -> Result<()> {
        let total = m * (d0 + d1 + d2);
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.split3_rows);
        lb.arg(o0).arg(o1).arg(o2).arg(src).arg(&m).arg(&d0).arg(&d1).arg(&d2);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Deinterleave `src: [m, d0 + d1 + d2 + d3]` into `o0..o3` in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn split4_rows(
        &self,
        o0: &mut CudaSlice<f32>,
        o1: &mut CudaSlice<f32>,
        o2: &mut CudaSlice<f32>,
        o3: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        m: u32,
        d0: u32,
        d1: u32,
        d2: u32,
        d3: u32,
    ) -> Result<()> {
        let total = m * (d0 + d1 + d2 + d3);
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.split4_rows);
        lb.arg(o0).arg(o1).arg(o2).arg(o3).arg(src).arg(&m).arg(&d0).arg(&d1).arg(&d2).arg(&d3);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Row-wise argmax emitting BOTH `out_ids[r] = vocab_offset + best_j` AND `out_vals[r] = best_v`
    /// in a single launch (zero `memcpy_dtod` / double sync on TP-sharded LM heads!).
    pub fn argmax_rows_val(
        &self,
        out_ids: &mut CudaSlice<u32>,
        out_vals: Option<&mut CudaSlice<f32>>,
        logits: &CudaSlice<f32>,
        n_rows: u32,
        vocab: u32,
        vocab_offset: u32,
    ) -> Result<()> {
        if n_rows == 0 || vocab == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.argmax_rows_val);
        lb.arg(out_ids);
        if let Some(vals) = out_vals {
            lb.arg(vals);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(logits).arg(&n_rows).arg(&vocab).arg(&vocab_offset);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        // Few rows (decode): one CTA per row, so use the widest block (kernel smem holds 1024 (value, index) pairs).
        let cfg = if n_rows <= 8 {
            LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }
        } else {
            grid_rows(n_rows)
        };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// On-GPU stochastic Gumbel-Max sampler (`logits[j] * inv_temp - ln(-ln(U_j))`), emitting
    /// global `out_ids[r]` and `out_vals[r]` for single-GPU or TP-sharded vocabularies.
    #[allow(clippy::too_many_arguments)]
    pub fn gumbel_max_rows(
        &self,
        out_ids: &mut CudaSlice<u32>,
        out_vals: Option<&mut CudaSlice<f32>>,
        logits: &CudaSlice<f32>,
        seeds: &CudaSlice<u64>,
        n_rows: u32,
        vocab: u32,
        vocab_offset: u32,
        inv_temp: f32,
    ) -> Result<()> {
        if n_rows == 0 || vocab == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let mut lb = self.stream.launch_builder(&self.gumbel_max_rows);
        lb.arg(out_ids);
        if let Some(vals) = out_vals {
            lb.arg(vals);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(logits).arg(seeds).arg(&n_rows).arg(&vocab).arg(&vocab_offset).arg(&inv_temp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid_rows(n_rows)) }?;
        Ok(())
    }
    /// True when [`Kernels::sample_candidates`] is available.
    pub fn has_sample_candidates(&self) -> bool {
        self.sample_candidates.is_some()
    }

    /// Exact device sampling reduction over `n_rows` logits rows (`ld` floats apart): per row the
    /// max, sum-exps at `inv_temp[r]` and at 1, a sorted complete top prefix of `>= kwant` (at most
    /// [`SAMPLE_MAX_CANDIDATES`]) logits and a Gumbel-max winner seeded by `seeds[r]`, written to
    /// `out[r * SAMPLE_OUT_STRIDE ..]` (layout in `tllm-kernels/src/kernels/sample_k.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_candidates(
        &self,
        out: &mut CudaSlice<f32>,
        logits: &CudaSlice<f32>,
        inv_temp: &CudaSlice<f32>,
        seeds: &CudaSlice<u64>,
        n_rows: u32,
        vocab: u32,
        ld: u32,
        kwant: u32,
    ) -> Result<()> {
        let f = self.sample_candidates.as_ref().context("sample_candidates_f32 missing from PTX")?;
        if n_rows == 0 || vocab == 0 {
            return Ok(());
        }
        anyhow::ensure!(out.len() >= n_rows as usize * SAMPLE_OUT_STRIDE, "sample_candidates: out too small");
        let kwant = kwant.clamp(1, SAMPLE_MAX_CANDIDATES as u32);
        let mut lb = self.stream.launch_builder(f);
        lb.arg(out).arg(logits).arg(inv_temp).arg(seeds).arg(&n_rows).arg(&vocab).arg(&ld).arg(&kwant);
        let cfg = LaunchConfig { grid_dim: (n_rows, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Single-launch PLE transpose `[t_n, n_layers, n_ple]` -> `[n_layers, t_n, n_ple]`.
    pub fn ple_transpose(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        t_n: u32,
        n_layers: u32,
        n_ple: u32,
    ) -> Result<()> {
        let total = t_n * n_layers * n_ple;
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.ple_transpose);
        lb.arg(dst).arg(src).arg(&t_n).arg(&n_layers).arg(&n_ple);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Extract layer `il` (`[t_n, n_ple]`) from `src` (`[t_n, n_layers, n_ple]`) on GPU.
    pub fn ple_extract_layer(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        t_n: u32,
        n_layers: u32,
        n_ple: u32,
        il: u32,
    ) -> Result<()> {
        let total = t_n * n_ple;
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.ple_extract_layer);
        lb.arg(dst).arg(src).arg(&t_n).arg(&n_layers).arg(&n_ple).arg(&il);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Fused GDP output gate extraction + SiLU multiply (`v_out *= silu(qkvg[:, conv_dim..])`).
    pub fn gdp_gate_silu_mul(
        &self,
        v_out: &mut CudaSlice<f32>,
        qkvg: &CudaSlice<f32>,
        t_n: u32,
        total_qkvg: u32,
        conv_dim: u32,
        gate_dim: u32,
    ) -> Result<()> {
        let total = t_n * gate_dim;
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.gdp_gate_silu_mul);
        lb.arg(v_out).arg(qkvg).arg(&t_n).arg(&total_qkvg).arg(&conv_dim).arg(&gate_dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Multiply each row of `x[t_n, dim]` in place by `w[0..dim]`.
    pub fn mul_rows(&self, x: &mut CudaSlice<f32>, w: &CudaSlice<f32>, t_n: u32, dim: u32) -> Result<()> {
        let total = t_n * dim;
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.mul_rows);
        lb.arg(x).arg(w).arg(&t_n).arg(&dim);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Copy strided sub-row `src[ti * src_stride + src_off .. + len]` -> `dst[ti * dst_stride + dst_off .. + len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn strided_copy_rows(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        t_n: u32,
        len: u32,
        src_stride: u32,
        src_off: u32,
        dst_stride: u32,
        dst_off: u32,
    ) -> Result<()> {
        let total = t_n * len;
        if total == 0 {
            return Ok(());
        }
        let mut lb = self.stream.launch_builder(&self.strided_copy_rows);
        lb.arg(dst).arg(src).arg(&t_n).arg(&len).arg(&src_stride).arg(&src_off).arg(&dst_stride).arg(&dst_off);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(grid(total)) }?;
        Ok(())
    }

    /// Whether [`Self::moe_prefill_w8a8`] serves these expert weight types / dims.
    pub fn moe_w8a8_supports(&self, tys: &[tllm_gguf::GgmlType], exp_in: usize, exp_ff: usize, exp_cnt: usize) -> bool {
        self.moe_w8a8.is_some()
            && exp_in.is_multiple_of(32)
            && exp_ff.is_multiple_of(32)
            && (1..=1024).contains(&exp_cnt)
            && tys.iter().all(|t| matches!(t, tllm_gguf::GgmlType::Q8_0 | tllm_gguf::GgmlType::MXFP4))
    }

    /// vLLM `fused_moe`-style MoE prefill on int8 tensor cores. Pairs (`token * top_k + slot`)
    /// routed to local experts `[exp_start, exp_start + exp_cnt)` are sorted by expert into
    /// <= 32-pair tiles; each tile runs the W8A8 GEMM against its expert's weights (up [+gate],
    /// activation, down), and `out[t] += sum_s top_w * y_pair` over local pairs.
    /// Processes `<= 512`-token slices to bound scratch (~210 MiB at top_k 10 / ff 4096).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_w8a8(
        &self,
        out: &mut CudaSlice<f32>,
        z: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        top_w: &CudaSlice<f32>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        down_ptrs: &CudaSlice<u64>,
        exp_start: u32,
        exp_cnt: u32,
        t_n: usize,
        top_k: usize,
        exp_in: usize,
        exp_ff: usize,
        tys: (tllm_gguf::GgmlType, tllm_gguf::GgmlType, tllm_gguf::GgmlType),
        act_kind: u32,
        clamp: f32,
    ) -> Result<()> {
        let func = self.moe_w8a8.as_ref().context("moe_w8a8 kernel not loaded")?;
        const SLICE: usize = 2048;
        let s = &self.stream;
        let sl = t_n.min(SLICE);
        let max_pairs = sl * top_k;
        let max_tiles = (max_pairs.div_ceil(32) + exp_cnt as usize) as u32;
        let use_ac = self.w8a8_ac.is_some()
            && self.moe_w8a8_tiled.is_some()
            && exp_in.is_multiple_of(64)
            && exp_ff.is_multiple_of(64);
        let use_tiled =
            use_ac || (self.moe_w8a8_tiled.is_some() && exp_in.is_multiple_of(64) && exp_ff.is_multiple_of(64));
        let ac_tile_n: u32 = if use_ac {
            if let Some(bn) = std::env::var("TLLM_MOE_W8A8_AC_TILE").ok().and_then(|v| v.parse::<u32>().ok()) {
                if bn <= 32 {
                    32
                } else {
                    64
                }
            } else if sl >= 1024 {
                64
            } else {
                32
            }
        } else {
            32
        };
        let has_gate = gate_ptrs.is_some();
        let need_ypair = !use_tiled;

        let mut guard = self.moe_scratch.lock().unwrap();
        let needs_alloc = match guard.as_ref() {
            Some(sc) => {
                sc.max_sl < sl
                    || sc.max_pairs < max_pairs
                    || sc.max_tiles < max_tiles
                    || sc.exp_in < exp_in
                    || sc.exp_ff < exp_ff
                    || (!sc.has_gate && has_gate)
                    || (!sc.need_ypair && need_ypair)
                    || sc.use_split != use_ac
            }
            None => true,
        };
        if needs_alloc {
            let alloc_sl = sl.max(SLICE);
            let alloc_pairs = alloc_sl * top_k;
            let alloc_tiles = (alloc_pairs.div_ceil(32) + exp_cnt as usize) as u32;
            let act = if use_ac {
                MoeActScratch::Split {
                    zq_qs: s.alloc_zeros::<u8>(alloc_sl * exp_in)?,
                    zq_sc: s.alloc_zeros::<f32>(alloc_sl * (exp_in / 32))?,
                    iq_qs: s.alloc_zeros::<u8>(alloc_pairs * exp_ff)?,
                    iq_sc: s.alloc_zeros::<f32>(alloc_pairs * (exp_ff / 32))?,
                }
            } else {
                MoeActScratch::Packed {
                    zq: s.alloc_zeros::<u8>(alloc_sl * exp_in / 32 * 40)?,
                    iq: s.alloc_zeros::<u8>(alloc_pairs * exp_ff / 32 * 40)?,
                }
            };
            *guard = Some(MoePrefillScratch {
                max_sl: alloc_sl,
                max_pairs: alloc_pairs,
                max_tiles: alloc_tiles,
                exp_in,
                exp_ff,
                has_gate,
                need_ypair,
                use_split: use_ac,
                act,
                sorted: s.alloc_zeros::<u32>(alloc_pairs)?,
                tiles: s.alloc_zeros::<u32>(3 * alloc_tiles as usize)?,
                n_local: s.alloc_zeros::<u32>(1)?,
                ubuf: s.alloc_zeros::<f32>(alloc_pairs * exp_ff)?,
                gbuf: if has_gate { Some(s.alloc_zeros::<f32>(alloc_pairs * exp_ff)?) } else { None },
                ypair: if need_ypair { Some(s.alloc_zeros::<f32>(alloc_pairs * exp_in)?) } else { None },
            });
        }
        let sc = guard.as_mut().unwrap();
        let (up_ty, gate_ty, down_ty) = (tys.0 as u32, tys.1 as u32, tys.2 as u32);
        let (ei, ef) = (exp_in as u32, exp_ff as u32);
        let tk = top_k as u32;
        let null_u64 = 0u64;

        let mut t0 = 0usize;
        while t0 < t_n {
            let cnt = (t_n - t0).min(SLICE);
            let n_pairs = (cnt * top_k) as u32;
            let cur_tiles = (n_pairs.div_ceil(ac_tile_n) + exp_cnt).min(sc.max_tiles);
            let ids_v = top_ids.slice(t0 * top_k..(t0 + cnt) * top_k);
            let w_v = top_w.slice(t0 * top_k..(t0 + cnt) * top_k);
            let z_v = z.slice(t0 * exp_in..(t0 + cnt) * exp_in);
            let zq_blks = (cnt * exp_in / 32) as u32;
            let q_cfg = LaunchConfig {
                grid_dim: (zq_blks.div_ceil(8).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };

            let cfg_b = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
            let build_fn = if use_ac && ac_tile_n == 64 {
                &self.w8a8_ac.as_ref().unwrap().moe_build_tiles_64
            } else {
                &self.moe_build_tiles
            };
            let mut lb = s.launch_builder(build_fn);
            lb.arg(&mut sc.sorted)
                .arg(&mut sc.tiles)
                .arg(&mut sc.n_local)
                .arg(&ids_v)
                .arg(&n_pairs)
                .arg(&exp_start)
                .arg(&exp_cnt)
                .arg(&cur_tiles);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
            unsafe { lb.launch(cfg_b) }?;

            if use_ac {
                let ac = self.w8a8_ac.as_ref().unwrap();
                let MoeActScratch::Split { zq_qs, zq_sc, iq_qs, iq_sc } = &mut sc.act else {
                    unreachable!("use_ac allocates Split scratch")
                };
                {
                    let mut lb_q = s.launch_builder(&ac.quantize_split_q8);
                    lb_q.arg(&mut *zq_qs).arg(&mut *zq_sc).arg(&z_v).arg(&zq_blks);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb_q.launch(q_cfg) }?;
                }
                let pick_fn = |ty: tllm_gguf::GgmlType| -> (&CudaFunction, u32) {
                    let is_mx = ty == tllm_gguf::GgmlType::MXFP4;
                    if ac_tile_n == 64 {
                        if is_mx {
                            (&ac.moe_mx_64, W8AC_SPLIT_SMEM_MX_64)
                        } else {
                            (&ac.moe_q8_64, W8AC_SPLIT_SMEM_Q8_64)
                        }
                    } else if is_mx {
                        (&ac.moe_mx_32, W8AC_SPLIT_SMEM_MX_32)
                    } else {
                        (&ac.moe_q8_32, W8AC_SPLIT_SMEM_Q8_32)
                    }
                };
                {
                    let (fn_up, smem_up) = pick_fn(tys.0);
                    let cfg_up = LaunchConfig {
                        grid_dim: (ef.div_ceil(128), cur_tiles, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: smem_up,
                    };
                    let mut lb = s.launch_builder(fn_up);
                    lb.arg(&mut sc.ubuf)
                        .arg(up_ptrs)
                        .arg(&*zq_qs)
                        .arg(&*zq_sc)
                        .arg(&sc.sorted)
                        .arg(&sc.tiles)
                        .arg(&null_u64)
                        .arg(&ei)
                        .arg(&ef)
                        .arg(&tk)
                        .arg(&0u32);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(cfg_up) }?;
                }
                let aq_cfg = LaunchConfig {
                    grid_dim: ((ef / 32).div_ceil(8).max(1), n_pairs.clamp(1, 2048), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                if let (Some(gp), Some(gb)) = (gate_ptrs, sc.gbuf.as_mut()) {
                    {
                        let (fn_g, smem_g) = pick_fn(tys.1);
                        let cfg_g = LaunchConfig {
                            grid_dim: (ef.div_ceil(128), cur_tiles, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: smem_g,
                        };
                        let mut lb = s.launch_builder(fn_g);
                        lb.arg(&mut *gb)
                            .arg(gp)
                            .arg(&*zq_qs)
                            .arg(&*zq_sc)
                            .arg(&sc.sorted)
                            .arg(&sc.tiles)
                            .arg(&null_u64)
                            .arg(&ei)
                            .arg(&ef)
                            .arg(&tk)
                            .arg(&0u32);
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                        unsafe { lb.launch(cfg_g) }?;
                    }
                    let mut lb = s.launch_builder(&ac.moe_act_quant_split_q8_dev);
                    lb.arg(&mut *iq_qs)
                        .arg(&mut *iq_sc)
                        .arg(&*gb)
                        .arg(&sc.ubuf)
                        .arg(&sc.n_local)
                        .arg(&ef)
                        .arg(&act_kind)
                        .arg(&clamp);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(aq_cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&ac.moe_act_quant_split_q8_dev);
                    lb.arg(&mut *iq_qs)
                        .arg(&mut *iq_sc)
                        .arg(&sc.ubuf)
                        .arg(&null_u64)
                        .arg(&sc.n_local)
                        .arg(&ef)
                        .arg(&act_kind)
                        .arg(&clamp);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(aq_cfg) }?;
                }

                let mut out_v = out.slice_mut(t0 * exp_in..(t0 + cnt) * exp_in);
                let (fn_dn, smem_dn) = pick_fn(tys.2);
                let cfg_dn = LaunchConfig {
                    grid_dim: (ei.div_ceil(128), cur_tiles, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem_dn,
                };
                let mut lb = s.launch_builder(fn_dn);
                lb.arg(&mut out_v)
                    .arg(down_ptrs)
                    .arg(&*iq_qs)
                    .arg(&*iq_sc)
                    .arg(&sc.sorted)
                    .arg(&sc.tiles)
                    .arg(&w_v)
                    .arg(&ef)
                    .arg(&ei)
                    .arg(&tk)
                    .arg(&1u32);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(cfg_dn) }?;
            } else if use_tiled {
                let MoeActScratch::Packed { zq, iq } = &mut sc.act else {
                    unreachable!("!use_ac allocates Packed scratch")
                };
                {
                    let mut lb_q = s.launch_builder(&self.quantize_act_q8);
                    lb_q.arg(&mut *zq).arg(&z_v).arg(&zq_blks);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb_q.launch(q_cfg) }?;
                }
                let fn_t = self.moe_w8a8_tiled.as_ref().unwrap();
                let smem = w8t_smem(128, 32, 4);
                let cfg_up = LaunchConfig {
                    grid_dim: (ef.div_ceil(128), cur_tiles, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: smem,
                };
                {
                    let mut lb = s.launch_builder(fn_t);
                    lb.arg(&mut sc.ubuf)
                        .arg(up_ptrs)
                        .arg(&*zq)
                        .arg(&sc.sorted)
                        .arg(&sc.tiles)
                        .arg(&null_u64)
                        .arg(&ei)
                        .arg(&ef)
                        .arg(&up_ty)
                        .arg(&tk)
                        .arg(&0u32);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(cfg_up) }?;
                }
                let aq_cfg = LaunchConfig {
                    grid_dim: ((ef / 32).div_ceil(8).max(1), n_pairs, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                if let (Some(gp), Some(gb)) = (gate_ptrs, sc.gbuf.as_mut()) {
                    {
                        let mut lb = s.launch_builder(fn_t);
                        lb.arg(&mut *gb)
                            .arg(gp)
                            .arg(&*zq)
                            .arg(&sc.sorted)
                            .arg(&sc.tiles)
                            .arg(&null_u64)
                            .arg(&ei)
                            .arg(&ef)
                            .arg(&gate_ty)
                            .arg(&tk)
                            .arg(&0u32);
                        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                        unsafe { lb.launch(cfg_up) }?;
                    }
                    let mut lb = s.launch_builder(&self.moe_act_quant_q8_dev);
                    lb.arg(&mut *iq).arg(&*gb).arg(&sc.ubuf).arg(&sc.n_local).arg(&ef).arg(&act_kind).arg(&clamp);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(aq_cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&self.moe_act_quant_q8_dev);
                    lb.arg(&mut *iq).arg(&sc.ubuf).arg(&null_u64).arg(&sc.n_local).arg(&ef).arg(&act_kind).arg(&clamp);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(aq_cfg) }?;
                }

                let mut out_v = out.slice_mut(t0 * exp_in..(t0 + cnt) * exp_in);
                let cfg_dn = LaunchConfig {
                    grid_dim: (ei.div_ceil(128), cur_tiles, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: smem,
                };
                let mut lb = s.launch_builder(fn_t);
                lb.arg(&mut out_v)
                    .arg(down_ptrs)
                    .arg(&*iq)
                    .arg(&sc.sorted)
                    .arg(&sc.tiles)
                    .arg(&w_v)
                    .arg(&ef)
                    .arg(&ei)
                    .arg(&down_ty)
                    .arg(&tk)
                    .arg(&1u32);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(cfg_dn) }?;
            } else {
                let MoeActScratch::Packed { zq, iq } = &mut sc.act else {
                    unreachable!("!use_ac allocates Packed scratch")
                };
                {
                    let mut lb_q = s.launch_builder(&self.quantize_act_q8);
                    lb_q.arg(&mut *zq).arg(&z_v).arg(&zq_blks);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb_q.launch(q_cfg) }?;
                }
                let gemm = |y: &mut CudaSlice<f32>,
                            ptrs: &CudaSlice<u64>,
                            x: &CudaSlice<u8>,
                            sorted: &CudaSlice<u32>,
                            tiles: &CudaSlice<u32>,
                            n_in: u32,
                            n_out: u32,
                            ty: u32,
                            act_div: u32,
                            mode: u32|
                 -> Result<()> {
                    let cfg = LaunchConfig {
                        grid_dim: (n_out.div_ceil(256), cur_tiles, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut lb = s.launch_builder(func);
                    lb.arg(y)
                        .arg(ptrs)
                        .arg(x)
                        .arg(sorted)
                        .arg(tiles)
                        .arg(&n_in)
                        .arg(&n_out)
                        .arg(&ty)
                        .arg(&act_div)
                        .arg(&mode);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(cfg) }?;
                    Ok(())
                };
                gemm(&mut sc.ubuf, up_ptrs, &*zq, &sc.sorted, &sc.tiles, ei, ef, up_ty, tk, 0)?;
                let aq_cfg = LaunchConfig {
                    grid_dim: ((ef / 32).div_ceil(8).max(1), n_pairs, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                if let (Some(gp), Some(gb)) = (gate_ptrs, sc.gbuf.as_mut()) {
                    gemm(gb, gp, &*zq, &sc.sorted, &sc.tiles, ei, ef, gate_ty, tk, 0)?;
                    let mut lb = s.launch_builder(&self.moe_act_quant_q8_dev);
                    lb.arg(&mut *iq).arg(&*gb).arg(&sc.ubuf).arg(&sc.n_local).arg(&ef).arg(&act_kind).arg(&clamp);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(aq_cfg) }?;
                } else {
                    let mut lb = s.launch_builder(&self.moe_act_quant_q8_dev);
                    lb.arg(&mut *iq).arg(&sc.ubuf).arg(&null_u64).arg(&sc.n_local).arg(&ef).arg(&act_kind).arg(&clamp);
                    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                    unsafe { lb.launch(aq_cfg) }?;
                }
                let yp = sc.ypair.as_mut().unwrap();
                gemm(yp, down_ptrs, &*iq, &sc.sorted, &sc.tiles, ef, ei, down_ty, 1, 1)?;
                let mut out_v = out.slice_mut(t0 * exp_in..(t0 + cnt) * exp_in);
                let red_cfg = LaunchConfig {
                    grid_dim: (ei.div_ceil(256), cnt as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut lb = s.launch_builder(&self.moe_pair_reduce);
                lb.arg(&mut out_v).arg(&*yp).arg(&ids_v).arg(&w_v).arg(&exp_start).arg(&exp_cnt).arg(&tk).arg(&ei);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
                unsafe { lb.launch(red_cfg) }?;
            }
            t0 += cnt;
        }
        Ok(())
    }

    /// On-GPU Mistral Large 5 (`NemoChonk`) MoE top-k router (`n_exp <= 1024`, `top_k <= 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_topk(
        &self,
        top_ids: &mut CudaSlice<u32>,
        top_weights: &mut CudaSlice<f32>,
        logits: &CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>,
        t_n: u32,
        n_exp: u32,
        top_k: u32,
        use_sigmoid: bool,
        norm_weights: bool,
        bias_on_logits: bool,
        routed_scale: f32,
    ) -> Result<()> {
        if t_n == 0 || top_k == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let us = u32::from(use_sigmoid);
        let nw = u32::from(norm_weights);
        let bol = u32::from(bias_on_logits);
        let cfg = LaunchConfig { grid_dim: (t_n, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.moe_route_topk);
        lb.arg(top_ids).arg(top_weights).arg(logits);
        if let Some(b) = bias {
            lb.arg(b);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(&t_n).arg(&n_exp).arg(&top_k).arg(&us).arg(&nw).arg(&bol).arg(&routed_scale);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// On-GPU sharded MoE stage 1 (`up` + optional `gate` + `silu`/`sqrelu`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_sharded_up_act(
        &self,
        inter_out: &mut CudaSlice<f32>,
        z_lat: &CudaSlice<f32>,
        z_lat_act: Option<&CudaSlice<u8>>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        top_ids: &CudaSlice<u32>,
        exp_start: u32,
        exp_count: u32,
        t_n: u32,
        top_k: u32,
        n_in: u32,
        n_ff: u32,
        up_ty: tllm_gguf::GgmlType,
        gate_ty: tllm_gguf::GgmlType,
        act_kind: u32,
        sqrelu_clamp: f32,
    ) -> Result<()> {
        let pairs = t_n * top_k;
        if pairs == 0 || n_ff == 0 || exp_count == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let ut = up_ty as u32;
        let gt = gate_ty as u32;
        let cfg = LaunchConfig { grid_dim: (n_ff, pairs, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.moe_sharded_up_act);
        lb.arg(inter_out).arg(z_lat);
        if let Some(act) = z_lat_act {
            lb.arg(act);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(up_ptrs);
        if let Some(gp) = gate_ptrs {
            lb.arg(gp);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(top_ids)
            .arg(&exp_start)
            .arg(&exp_count)
            .arg(&t_n)
            .arg(&top_k)
            .arg(&n_in)
            .arg(&n_ff)
            .arg(&ut)
            .arg(&gt)
            .arg(&act_kind)
            .arg(&sqrelu_clamp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Quantize `inter[pair, 0..n_ff]` to `ActQ8` ONLY for pairs whose `top_ids[pair]` is local!
    #[allow(clippy::too_many_arguments)]
    pub fn moe_quantize_inter_q8(
        &self,
        out_act: &mut CudaSlice<u8>,
        inter: &CudaSlice<f32>,
        top_ids: &CudaSlice<u32>,
        exp_start: u32,
        exp_count: u32,
        n_pairs: u32,
        n_ff: u32,
    ) -> Result<()> {
        if n_pairs == 0 || n_ff == 0 || exp_count == 0 {
            return Ok(());
        }
        let blks_per_row = n_ff / 32;
        let gx = blks_per_row.div_ceil(8).max(1);
        let cfg = LaunchConfig { grid_dim: (gx, n_pairs, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.moe_quantize_inter_q8);
        lb.arg(out_act).arg(inter).arg(top_ids).arg(&exp_start).arg(&exp_count).arg(&n_pairs).arg(&n_ff);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// On-GPU sharded MoE stage 2 (`down` projection + weighted `atom.global.add.f32` into `lat_out`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_sharded_down_accum(
        &self,
        lat_out: &mut CudaSlice<f32>,
        inter_in: &CudaSlice<f32>,
        inter_act: Option<&CudaSlice<u8>>,
        down_ptrs: &CudaSlice<u64>,
        top_ids: &CudaSlice<u32>,
        top_weights: &CudaSlice<f32>,
        exp_start: u32,
        exp_count: u32,
        t_n: u32,
        top_k: u32,
        n_ff: u32,
        n_out: u32,
        down_ty: tllm_gguf::GgmlType,
    ) -> Result<()> {
        let pairs = t_n * top_k;
        if pairs == 0 || n_out == 0 || exp_count == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let dt = down_ty as u32;
        let cfg = LaunchConfig { grid_dim: (n_out, pairs, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.moe_sharded_down_accum);
        lb.arg(lat_out).arg(inter_in);
        if let Some(act) = inter_act {
            lb.arg(act);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(down_ptrs)
            .arg(top_ids)
            .arg(top_weights)
            .arg(&exp_start)
            .arg(&exp_count)
            .arg(&t_n)
            .arg(&top_k)
            .arg(&n_ff)
            .arg(&n_out)
            .arg(&dt);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// `vLLM` `fused_moe`-style on-GPU local expert grouping (`slice_tokens <= 64`, `exp_count <= 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_group_local_experts(
        &self,
        exp_counts: &mut CudaSlice<u32>,
        exp_pairs: &mut CudaSlice<u32>,
        top_ids: &CudaSlice<u32>,
        pair_start: u32,
        n_slice_pairs: u32,
        exp_start: u32,
        exp_count: u32,
    ) -> Result<()> {
        if exp_count == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.moe_group_local_experts);
        lb.arg(exp_counts)
            .arg(exp_pairs)
            .arg(top_ids)
            .arg(&pair_start)
            .arg(&n_slice_pairs)
            .arg(&exp_start)
            .arg(&exp_count);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Most local experts [`Self::nc_moe_group_active`] supports.
    pub const MOE_ACTIVE_MAX_LOCAL: u32 = 1024;

    /// Group pairs `0..n_pairs` by local expert and build the compacted active-expert list
    /// (`active[..*n_active]`) consumed by the grouped stage kernels (`exp_count <= 1024`).
    #[allow(clippy::too_many_arguments)]
    pub fn nc_moe_group_active(
        &self,
        exp_counts: &mut CudaSlice<u32>,
        exp_pairs: &mut CudaSlice<u32>,
        active: &mut CudaSlice<u32>,
        n_active: &mut CudaSlice<u32>,
        top_ids: &CudaSlice<u32>,
        n_pairs: u32,
        exp_start: u32,
        exp_count: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            exp_count <= Self::MOE_ACTIVE_MAX_LOCAL && exp_counts.len() >= exp_count as usize,
            "nc_moe_group_active: exp_count {exp_count} over capacity"
        );
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.stream.launch_builder(&self.nc_moe_group_active);
        lb.arg(exp_counts).arg(exp_pairs).arg(active).arg(n_active).arg(top_ids).arg(&n_pairs);
        lb.arg(&exp_start).arg(&exp_count);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// `vLLM` `fused_moe`-style grouped local-expert stage 1 (`block = (32, 4, 1)`, `grid = (ceil(n_ff/4), exp_count, 1)`).
    /// With `active = Some((list, n_active, rows))` the grid has `rows` expert rows that walk the
    /// compacted active list (see [`Self::nc_moe_group_active`]).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_up_act(
        &self,
        inter_out: &mut CudaSlice<f32>,
        z_lat_act: &CudaSlice<u8>,
        up_ptrs: &CudaSlice<u64>,
        gate_ptrs: Option<&CudaSlice<u64>>,
        exp_counts: &CudaSlice<u32>,
        exp_pairs: &CudaSlice<u32>,
        exp_count: u32,
        top_k: u32,
        n_in: u32,
        n_ff: u32,
        up_ty: tllm_gguf::GgmlType,
        gate_ty: tllm_gguf::GgmlType,
        act_kind: u32,
        sqrelu_clamp: f32,
        active: Option<(&CudaSlice<u32>, &CudaSlice<u32>, u32)>,
    ) -> Result<()> {
        if exp_count == 0 || n_ff == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let ut = up_ty as u32;
        let gt = gate_ty as u32;
        let rows = active.map_or(exp_count, |a| a.2.clamp(1, exp_count));
        let use_v4 = n_in.is_multiple_of(32) && !std::env::var("TLLM_MOE_GROUPED_V4").is_ok_and(|v| v == "0");
        let (cfg, func) = if use_v4 {
            (
                LaunchConfig {
                    grid_dim: (n_ff.div_ceil(8).max(1), rows, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &self.moe_grouped_up_v4,
            )
        } else {
            (
                LaunchConfig {
                    grid_dim: (n_ff.div_ceil(4).max(1), rows, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                },
                &self.moe_grouped_up_act,
            )
        };
        let mut lb = self.stream.launch_builder(func);
        lb.arg(inter_out).arg(z_lat_act).arg(up_ptrs);
        if let Some(gp) = gate_ptrs {
            lb.arg(gp);
        } else {
            lb.arg(&null_ptr);
        }
        lb.arg(exp_counts)
            .arg(exp_pairs)
            .arg(&top_k)
            .arg(&n_in)
            .arg(&n_ff)
            .arg(&ut)
            .arg(&gt)
            .arg(&act_kind)
            .arg(&sqrelu_clamp);
        if let Some((list, na, _)) = active {
            lb.arg(list).arg(na);
        } else {
            lb.arg(&null_ptr).arg(&null_ptr);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// `vLLM` `fused_moe`-style grouped local-expert stage 2 (`block = (32, 4, 1)`, `grid = (ceil(n_out/4), exp_count, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_down_accum(
        &self,
        lat_out: &mut CudaSlice<f32>,
        inter_act: &CudaSlice<u8>,
        down_ptrs: &CudaSlice<u64>,
        exp_counts: &CudaSlice<u32>,
        exp_pairs: &CudaSlice<u32>,
        top_weights: &CudaSlice<f32>,
        exp_count: u32,
        top_k: u32,
        n_ff: u32,
        n_out: u32,
        down_ty: tllm_gguf::GgmlType,
        active: Option<(&CudaSlice<u32>, &CudaSlice<u32>, u32)>,
    ) -> Result<()> {
        if exp_count == 0 || n_out == 0 {
            return Ok(());
        }
        let null_ptr: u64 = 0;
        let dt = down_ty as u32;
        let rows = active.map_or(exp_count, |a| a.2.clamp(1, exp_count));
        let use_v4 = n_ff.is_multiple_of(32) && !std::env::var("TLLM_MOE_GROUPED_V4").is_ok_and(|v| v == "0");
        let (cfg, func) = if use_v4 {
            (
                LaunchConfig {
                    grid_dim: (n_out.div_ceil(8).max(1), rows, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &self.moe_grouped_down_v4,
            )
        } else {
            (
                LaunchConfig {
                    grid_dim: (n_out.div_ceil(4).max(1), rows, 1),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                },
                &self.moe_grouped_down_accum,
            )
        };
        let mut lb = self.stream.launch_builder(func);
        lb.arg(lat_out)
            .arg(inter_act)
            .arg(down_ptrs)
            .arg(exp_counts)
            .arg(exp_pairs)
            .arg(top_weights)
            .arg(&top_k)
            .arg(&n_ff)
            .arg(&n_out)
            .arg(&dt);
        if let Some((list, na, _)) = active {
            lb.arg(list).arg(na);
        } else {
            lb.arg(&null_ptr).arg(&null_ptr);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI via cudarc (dims/buffers validated by caller)
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }
}

/// Build interleaved-RoPE cos/sin tables `[n_tokens, head_dim/2]` on the host (f64 trig),
/// row-major by token. `head_dim` must be even. Matches `precompute_freqs_cis_1d`.
/// Build NEOX-RoPE cos/sin tables `[n_tokens, head_dim/2]` on the host (f64 trig). Pairs
/// dim `k` with `k + head_dim/2`; the angle for pair `k` at position `t` is
/// `t / base^(2k/head_dim) / freq_factors[k]`. `freq_factors` (the GGUF `rope_freqs`
/// tensor) implements Gemma's proportional/partial rope on global layers; pass `None`
/// (standard NEOX) for the sliding layers.
pub fn rope_neox_tables(
    n_tokens: usize,
    head_dim: usize,
    base: f64,
    freq_factors: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    rope_neox_tables_range(0, n_tokens, head_dim, base, freq_factors)
}

/// NEOX RoPE cos/sin for absolute positions `pos0 .. pos0 + n_tokens` (row `i` is for
/// position `pos0 + i`). Used by the KV-cache decode path, where the new tokens sit at an
/// offset in the sequence. `pos0 = 0` reproduces [`rope_neox_tables`].
pub fn rope_neox_tables_range(
    pos0: usize,
    n_tokens: usize,
    head_dim: usize,
    base: f64,
    freq_factors: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0f32; n_tokens * half];
    let mut sin = vec![0f32; n_tokens * half];
    for i in 0..n_tokens {
        let t = pos0 + i;
        for k in 0..half {
            let mut inv = 1.0 / base.powf((2 * k) as f64 / head_dim as f64);
            if let Some(ff) = freq_factors {
                inv /= ff[k] as f64;
            }
            let ang = t as f64 * inv;
            cos[i * half + k] = ang.cos() as f32;
            sin[i * half + k] = ang.sin() as f32;
        }
    }
    (cos, sin)
}

/// Like [`rope_neox_tables_range`] but for an arbitrary list of absolute positions (one per token),
/// as in batched decode where each sequence's token sits at a different position.
pub fn rope_neox_tables_at(
    positions: &[u32],
    head_dim: usize,
    base: f64,
    freq_factors: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0f32; positions.len() * half];
    let mut sin = vec![0f32; positions.len() * half];
    for (i, &t) in positions.iter().enumerate() {
        for k in 0..half {
            let mut inv = 1.0 / base.powf((2 * k) as f64 / head_dim as f64);
            if let Some(ff) = freq_factors {
                inv /= ff[k] as f64;
            }
            let ang = t as f64 * inv;
            cos[i * half + k] = ang.cos() as f32;
            sin[i * half + k] = ang.sin() as f32;
        }
    }
    (cos, sin)
}

/// Build **2-D NEOX RoPE** cos/sin tables `[n_tokens, head_dim/2]` for gemma4v's ViT, one
/// row per patch. `head_dim` splits into two sections of `head_dim/2`: the first `head_dim/4`
/// columns carry the x-position angles (section rotating dims `[0, head_dim/2)`), the next
/// `head_dim/4` the y-position angles (dims `[head_dim/2, head_dim)`). The per-section rope
/// dimension is `head_dim/2`, so pair `k`'s inverse frequency is `base^(-2k/(head_dim/2))`.
/// Consumed by [`Kernels::rope_2d_neox`]. `pos_x`/`pos_y` are the patch grid coordinates
/// (`pos_x[i] = i % n_px`, `pos_y[i] = i / n_px`).
///
/// NOTE (validate on GPU4): the 2-D rope frequency/sectioning convention is the main gemma4v
/// unknown. This uses section-dim = head_dim/2 for the denominator; if the oracle embeddings
/// disagree, this one function is where to adjust (e.g. denominator head_dim, or interleaved
/// frequencies) — the kernel is convention-agnostic.
pub fn rope_2d_tables(pos_x: &[u32], pos_y: &[u32], head_dim: usize, base: f64) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(pos_x.len(), pos_y.len());
    assert_eq!(head_dim % 4, 0, "2-D rope needs head_dim divisible by 4");
    let half = head_dim / 2; // columns per token
    let sec_pairs = head_dim / 4; // pairs per section
    let sec = head_dim / 2; // rope dim of a section
    let mut cos = vec![0f32; pos_x.len() * half];
    let mut sin = vec![0f32; pos_x.len() * half];
    for ti in 0..pos_x.len() {
        for k in 0..sec_pairs {
            let inv = 1.0 / base.powf((2 * k) as f64 / sec as f64);
            let ax = pos_x[ti] as f64 * inv;
            cos[ti * half + k] = ax.cos() as f32;
            sin[ti * half + k] = ax.sin() as f32;
            let ay = pos_y[ti] as f64 * inv;
            cos[ti * half + sec_pairs + k] = ay.cos() as f32;
            sin[ti * half + sec_pairs + k] = ay.sin() as f32;
        }
    }
    (cos, sin)
}

pub fn rope_tables(n_tokens: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0f32; n_tokens * half];
    let mut sin = vec![0f32; n_tokens * half];
    for t in 0..n_tokens {
        for k in 0..half {
            let freq = 1.0 / theta.powf((2 * k) as f64 / head_dim as f64);
            let ang = t as f64 * freq;
            cos[t * half + k] = ang.cos() as f32;
            sin[t * half + k] = ang.sin() as f32;
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use tllm_core::ops;

    /// On-device equivalence check. Runs only where an NVIDIA driver is present (the DSC,
    /// a GPU CI runner); a no-op on the dev box. Proves the JIT'd PTX computes what the
    /// CPU references — and the CPU-side golden tests in `tllm-kernels` — say it should.
    #[test]
    fn gpu_matches_cpu() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_matches_cpu: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream();

        // softcap
        let host: Vec<f32> = (-200..200).map(|i| i as f32 * 0.37).collect();
        let n = host.len() as u32;
        let mut d = s.clone_htod(&host)?;
        k.softcap(&mut d, 20.0, n)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&d)?;
        let mut want = host.clone();
        ops::softcap(&mut want, 20.0);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-3, "softcap gpu {g} vs cpu {w}");
        }

        // rms_norm, 3 rows × 320
        let dim = 320usize;
        let rows = 3usize;
        let x: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.013).sin()).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + i as f32 * 0.001).collect();
        let dx = s.clone_htod(&x)?;
        let dw = s.clone_htod(&w)?;
        let mut dout = s.alloc_zeros::<f32>(rows * dim)?;
        k.rms_norm(&mut dout, &dx, &dw, 1e-6, rows as u32, dim as u32)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&dout)?;
        for r in 0..rows {
            let mut row = x[r * dim..(r + 1) * dim].to_vec();
            ops::rms_norm(&mut row, &w, 1e-6);
            for (g, wv) in got[r * dim..(r + 1) * dim].iter().zip(&row) {
                assert!((g - wv).abs() < 1e-3, "rms gpu {g} vs cpu {wv}");
            }
        }

        // dequant_q8_0: build blocks, check bit-for-bit-ish (f16 scale → <1e-3)
        let mut blocks = Vec::new();
        for sidx in 0..8u32 {
            let d = half::f16::from_f32(0.02 + sidx as f32 * 0.1);
            blocks.extend_from_slice(&d.to_le_bytes());
            for j in 0..32 {
                blocks.push(((j * 5 - 64) as i8) as u8);
            }
        }
        let nb = (blocks.len() / 34) as u32;
        let db = s.clone_htod(&blocks)?;
        let mut dq = s.alloc_zeros::<f32>(nb as usize * 32)?;
        k.dequant_q8_0(&mut dq, &db, nb)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&dq)?;
        let mut want = vec![0f32; nb as usize * 32];
        ops::dequant_q8_0(&blocks, &mut want);
        for (g, wv) in got.iter().zip(&want) {
            assert!((g - wv).abs() < 1e-3, "q8_0 gpu {g} vs cpu {wv}");
        }

        // GEMV decode path: y = x · Wᵀ, BF16 weights, m=1.
        let n_in = 256usize;
        let n_out = 64usize;
        let xv: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.02).cos()).collect();
        let wf: Vec<f32> = (0..n_in * n_out).map(|i| (i as f32 * 0.001).sin() - 0.3).collect();
        let wb: Vec<u8> = wf.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        let dx = s.clone_htod(&xv)?;
        let dw = s.clone_htod(&wb)?;
        let mut dy = s.alloc_zeros::<f32>(n_out)?;
        k.gemm_bf16(&mut dy, &dw, &dx, 1, n_in as u32, n_out as u32)?;
        s.synchronize()?;
        let got = s.clone_dtoh(&dy)?;
        for o in 0..n_out {
            // reference: dequant row o (bf16→f32) then dot
            let mut wrow = vec![0f32; n_in];
            ops::bf16_to_f32(&wb[o * n_in * 2..(o + 1) * n_in * 2], &mut wrow);
            let want: f32 = wrow.iter().zip(&xv).map(|(a, b)| a * b).sum();
            assert!((got[o] - want).abs() <= 1e-2 * (1.0 + want.abs()), "gemv gpu {} vs cpu {want}", got[o]);
        }

        // GEMM prefill path with m>1 crossing the 64×64 tile and 16-wide K tiles, both
        // formats: exercises the register-blocked micro-tile and the Q8_0 staging dequant.
        let (gm, gk, gn) = (70usize, 160usize, 100usize); // not multiples of the tile
        let xm: Vec<f32> = (0..gm * gk).map(|i| ((i % 17) as f32 * 0.05 - 0.4).tanh()).collect();
        let wmf: Vec<f32> = (0..gn * gk).map(|i| (i as f32 * 0.0007).sin() * 0.5).collect();
        let dxm = s.clone_htod(&xm)?;
        // BF16
        let wmb: Vec<u8> = wmf.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        let dwm = s.clone_htod(&wmb)?;
        let mut dym = s.alloc_zeros::<f32>(gm * gn)?;
        k.gemm_bf16(&mut dym, &dwm, &dxm, gm as u32, gk as u32, gn as u32)?;
        // Q8_0 (gk divisible by 32): quantize each weight row in 32-blocks.
        assert!(gk % 32 == 0);
        let mut q8: Vec<u8> = Vec::with_capacity(gn * (gk / 32) * 34);
        for o in 0..gn {
            for b in 0..gk / 32 {
                let blk = &wmf[o * gk + b * 32..o * gk + b * 32 + 32];
                let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-9);
                let scale = amax / 127.0;
                q8.extend_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                for &v in blk {
                    q8.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
        }
        let dq8 = s.clone_htod(&q8)?;
        let mut dyq = s.alloc_zeros::<f32>(gm * gn)?;
        k.gemm_q8_0(&mut dyq, &dq8, &dxm, gm as u32, gk as u32, gn as u32)?;
        s.synchronize()?;
        let gotb = s.clone_dtoh(&dym)?;
        let gotq = s.clone_dtoh(&dyq)?;
        for r in 0..gm {
            for o in 0..gn {
                let want: f32 = (0..gk).map(|j| wmf[o * gk + j] * xm[r * gk + j]).sum();
                let g = gotb[r * gn + o];
                assert!((g - want).abs() <= 1e-2 * (1.0 + want.abs()), "bf16 gemm [{r},{o}] gpu {g} vs {want}");
                let gq = gotq[r * gn + o];
                // Q8_0 adds quantization error; looser tolerance.
                assert!((gq - want).abs() <= 2e-2 * (1.0 + want.abs()) + 0.02, "q8 gemm [{r},{o}] gpu {gq} vs {want}");
            }
        }

        // Tensor-core GEMM (Ampere+ only). Same dims — gm=70, gn=100, gk=160 cross the
        // 16-row / 8-col output tile and the 16-wide K step with ragged remainders. The
        // kernel rounds activations to bf16, so the reference rounds x AND W to bf16 too
        // (the register-blocked path above kept x in f32, hence its own reference differs).
        if k.has_mma() {
            let mut dymm = s.alloc_zeros::<f32>(gm * gn)?;
            k.gemm_bf16_mma(&mut dymm, &dwm, &dxm, gm as u32, gk as u32, gn as u32)?;
            s.synchronize()?;
            let gotm = s.clone_dtoh(&dymm)?;
            let bf = |v: f32| half::bf16::from_f32(v).to_f32();
            for r in 0..gm {
                for o in 0..gn {
                    let want: f32 = (0..gk).map(|j| bf(wmf[o * gk + j]) * bf(xm[r * gk + j])).sum();
                    let g = gotm[r * gn + o];
                    assert!((g - want).abs() <= 1e-2 * (1.0 + want.abs()), "mma gemm [{r},{o}] gpu {g} vs {want}");
                }
            }
        }

        // Causal attention: 6 tokens, 2 heads, head_dim 16, vs full-softmax CPU reference.
        let nt = 6usize;
        let nh = 2usize;
        let hd = 16usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let mk = |salt: f32| -> Vec<f32> { (0..nt * nh * hd).map(|i| ((i as f32) * 0.01 + salt).sin()).collect() };
        let (qh, kh, vh) = (mk(0.1), mk(0.2), mk(0.3));
        let dq = s.clone_htod(&qh)?;
        let dk = s.clone_htod(&kh)?;
        let dv = s.clone_htod(&vh)?;
        let mut dao = s.alloc_zeros::<f32>(nt * nh * hd)?;
        k.attn_causal(&mut dao, &dq, &dk, &dv, nt as u32, nh as u32, hd as u32, scale)?;
        s.synchronize()?;
        let gao = s.clone_dtoh(&dao)?;
        let idx = |t: usize, h: usize, d: usize| t * nh * hd + h * hd + d;
        for t in 0..nt {
            for h in 0..nh {
                let scores: Vec<f32> = (0..=t)
                    .map(|j| (0..hd).map(|d| qh[idx(t, h, d)] * kh[idx(j, h, d)]).sum::<f32>() * scale)
                    .collect();
                let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
                let exps: Vec<f32> = scores.iter().map(|x| (x - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hd {
                    let want: f32 = (0..=t).map(|j| exps[j] / sum * vh[idx(j, h, d)]).sum();
                    assert!((gao[idx(t, h, d)] - want).abs() < 1e-3, "attn gpu vs cpu");
                }
            }
        }

        // L2-normalize a row: [3,4,0] → [0.6,0.8,0].
        let mut dn = s.clone_htod(&[3.0f32, 4.0, 0.0])?;
        k.l2norm_rows(&mut dn, 1, 3)?;
        s.synchronize()?;
        let gn = s.clone_dtoh(&dn)?;
        assert!((gn[0] - 0.6).abs() < 1e-5 && (gn[1] - 0.8).abs() < 1e-5 && gn[2].abs() < 1e-6, "l2norm");
        Ok(())
    }

    /// `sample_candidates_f32`: max / sum-exps / complete sorted prefix match a CPU reference, and
    /// the Gumbel winner's frequencies match `softmax(l / T)` (chi-square).
    #[test]
    fn gpu_sample_candidates() -> Result<()> {
        if !crate::driver_present() {
            eprintln!("skip gpu_sample_candidates: no NVIDIA driver on this host");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream();
        let mut rng = tllm_core::sampler::Rng::new(11);
        // Reductions + prefix on a Gemma-sized vocab: random, peaked, all-tied, partly masked.
        let vocab = 262_144usize;
        let rows = 4usize;
        let mut host = vec![0f32; rows * vocab];
        for j in 0..vocab {
            // Exponential tails (sparse near the max, like real logits).
            host[j] = -(rng.next_f32().max(1e-30)).ln() * 2.0 - 20.0;
            host[vocab + j] = if j % 9973 == 0 { 25.0 - (j / 9973) as f32 * 0.37 } else { rng.next_f32() * 4.0 };
            host[2 * vocab + j] = 1.5;
            host[3 * vocab + j] = if j % 3 == 0 { f32::NEG_INFINITY } else { -(rng.next_f32().max(1e-30)).ln() * 1.5 };
        }
        let inv_t = [1.0f32 / 0.7, 1.0, 1.0, 1.0 / 1.3];
        let d_logits = s.clone_htod(&host)?;
        let d_inv = s.clone_htod(&inv_t)?;
        let d_seed = s.clone_htod(&[1u64, 2, 3, 4])?;
        let mut d_out = s.alloc_zeros::<f32>(rows * SAMPLE_OUT_STRIDE)?;
        k.sample_candidates(&mut d_out, &d_logits, &d_inv, &d_seed, rows as u32, vocab as u32, vocab as u32, 128)?;
        let out = s.clone_dtoh(&d_out)?;
        for r in 0..rows {
            let row = &host[r * vocab..(r + 1) * vocab];
            let got = parse_sample_row(&out[r * SAMPLE_OUT_STRIDE..(r + 1) * SAMPLE_OUT_STRIDE], vocab);
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(got.max, max, "row {r} max");
            let st: f64 = row.iter().map(|&l| (((l - max) * inv_t[r]) as f64).exp()).sum();
            let s1: f64 = row.iter().map(|&l| ((l - max) as f64).exp()).sum();
            assert!((got.sum_exp_t as f64 / st - 1.0).abs() < 1e-4, "row {r} sum_t {} vs {st}", got.sum_exp_t);
            assert!((got.sum_exp_1 as f64 / s1 - 1.0).abs() < 1e-4, "row {r} sum_1 {} vs {s1}", got.sum_exp_1);
            assert!(row[got.gumbel_token as usize] == got.gumbel_logit, "row {r} gumbel logit");
            if r == 2 {
                assert!(got.ids.is_empty(), "all-tied row must report no valid prefix");
                continue;
            }
            let mut idx: Vec<u32> = (0..vocab as u32).collect();
            idx.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            let n = got.ids.len();
            assert!((1..=SAMPLE_MAX_CANDIDATES).contains(&n), "row {r} n {n}");
            assert!(n >= 27, "row {r} prefix too short: {n}");
            assert_eq!(&got.ids[..], &idx[..n], "row {r} prefix ids");
            for (i, &id) in got.ids.iter().enumerate() {
                assert_eq!(got.logits[i], row[id as usize]);
            }
            // Complete: the next token is strictly below the prefix's last logit.
            if n < vocab {
                assert!(row[idx[n] as usize] < got.logits[n - 1], "row {r} prefix not complete");
            }
        }
        // Gumbel frequencies on a small vocab: 1024 rows per launch with distinct seeds.
        let v = 12usize;
        let logits: Vec<f32> = (0..v).map(|j| (j as f32 * 0.7).sin() * 2.0).collect();
        let t = 0.8f32;
        let nr = 1024usize;
        let d_l = s.clone_htod(&logits.repeat(nr))?;
        let d_inv = s.clone_htod(&vec![1.0 / t; nr])?;
        let mut d_out = s.alloc_zeros::<f32>(nr * SAMPLE_OUT_STRIDE)?;
        let mut counts = vec![0u64; v];
        for launch in 0..40u64 {
            let seeds: Vec<u64> =
                (0..nr as u64).map(|i| (launch << 32 | i).wrapping_mul(0x2545_f491_4f6c_dd1d)).collect();
            let d_seed = s.clone_htod(&seeds)?;
            k.sample_candidates(&mut d_out, &d_l, &d_inv, &d_seed, nr as u32, v as u32, v as u32, 128)?;
            let out = s.clone_dtoh(&d_out)?;
            for r in 0..nr {
                counts[out[r * SAMPLE_OUT_STRIDE + 3].to_bits() as usize] += 1;
            }
        }
        let total: u64 = counts.iter().sum();
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let w: Vec<f64> = logits.iter().map(|&l| (((l - m) / t) as f64).exp()).collect();
        let z: f64 = w.iter().sum();
        let mut chi2 = 0.0;
        for j in 0..v {
            let e = w[j] / z * total as f64;
            chi2 += (counts[j] as f64 - e).powi(2) / e;
        }
        // dof 11: p = 1e-4 critical value ~ 35.
        assert!(chi2 < 35.0, "gumbel chi2 {chi2:.1}: counts {counts:?}");
        Ok(())
    }

    /// GPU: the dequantize-to-bf16 + pipelined tensor-core GEMM (`gemm_pipe`) matches the in-register-dequant
    /// 64x64 tensor-core tile (`gemm_gguf_mma_tiled`) on random `Q4_K` / `Q6_K` weights, ragged `m` / `n_out`.
    #[test]
    fn gpu_gemm_pipe_matches_mma_tiled() -> Result<()> {
        use tllm_gguf::GgmlType;
        if !crate::driver_present() {
            eprintln!("skip gpu_gemm_pipe_matches_mma_tiled: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        k.reserve_gemm_pipe(1536 * 1024, 300 * 1536)?;
        if !k.gemm_pipe_ok(GgmlType::Q4K, 128, 1536, 1024) {
            eprintln!("skip: gemm_pipe kernels unavailable (sm < 80 or PTX predates gemm_pipe.rs)");
            return Ok(());
        }
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for (ty, blk_bytes, d_offs) in [(GgmlType::Q4K, 144usize, &[0usize, 2][..]), (GgmlType::Q6K, 210, &[208][..])] {
            for &(n_in, n_out, m) in &[(1536u32, 1024u32, 300u32), (512, 200, 77), (1536, 8, 130)] {
                let nsb = (n_in / 256) as usize;
                let mut wh = vec![0u8; n_out as usize * nsb * blk_bytes + 16];
                for b in 0..n_out as usize * nsb {
                    for i in 0..blk_bytes {
                        wh[b * blk_bytes + i] = rnd() as u8;
                    }
                    for &o in d_offs {
                        let d = half::f16::from_f32(0.002 + (rnd() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
                        wh[b * blk_bytes + o] = d[0];
                        wh[b * blk_bytes + o + 1] = d[1];
                    }
                }
                let w = s.clone_htod(&wh)?;
                let xh: Vec<f32> = (0..(m * n_in) as usize).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
                let x = s.clone_htod(&xh)?;
                let mut want = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                k.gemm_gguf_mma_tiled(&mut want, &w, &x, m, n_in, n_out, ty)?;
                let mut got = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                assert!(k.gemm_pipe_ok(ty, m, n_in, n_out), "{ty:?} {m}x{n_in}x{n_out} not covered");
                k.gemm_pipe(&mut got, &w, &x, m, n_in, n_out, ty)?;
                let (want, got) = (s.clone_dtoh(&want)?, s.clone_dtoh(&got)?);
                let scale = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-3);
                let (mut worst, mut at) = (0f32, 0usize);
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    if (a - b).abs() > worst {
                        (worst, at) = ((a - b).abs(), i);
                    }
                }
                assert!(
                    worst <= 5e-3 * scale,
                    "{ty:?} m={m} n_in={n_in} n_out={n_out}: max err {worst} at {at} (scale {scale}): got {} want {}",
                    got[at],
                    want[at]
                );
            }
        }
        Ok(())
    }

    /// GPU micro-benchmark (`--ignored --nocapture`): K-quant prefill GEMM, `gemm_pipe` vs `gemm_gguf_mma_tiled`, on the
    /// Ripple-65B TP2 FFN shapes (`TLLM_BENCH_M` rows, default 2048).
    #[test]
    #[ignore = "benchmark"]
    fn gpu_gemm_pipe_bench() -> Result<()> {
        use tllm_gguf::GgmlType;
        if !crate::driver_present() {
            return Ok(());
        }
        let m: u32 = std::env::var("TLLM_BENCH_M").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();
        k.reserve_gemm_pipe(5120 * 40960, m as usize * 20480)?;
        let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
            f()?;
            s.synchronize()?;
            let t = std::time::Instant::now();
            for _ in 0..5 {
                f()?;
            }
            s.synchronize()?;
            Ok(t.elapsed().as_secs_f64() * 1e3 / 5.0)
        };
        for (ty, blk_bytes) in [(GgmlType::Q4K, 144usize), (GgmlType::Q6K, 210)] {
            for &(n_in, n_out) in &[(5120u32, 40960u32), (20480, 5120)] {
                let wh = vec![0x37u8; n_out as usize * (n_in as usize / 256) * blk_bytes + 16];
                let w = s.clone_htod(&wh)?;
                let x = s.clone_htod(&vec![0.5f32; (m * n_in) as usize])?;
                let mut y = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                let flop = 2.0 * m as f64 * n_in as f64 * n_out as f64;
                let t_pipe = time(&mut || k.gemm_pipe(&mut y, &w, &x, m, n_in, n_out, ty))?;
                let t_old = time(&mut || k.gemm_gguf_mma_tiled(&mut y, &w, &x, m, n_in, n_out, ty))?;
                eprintln!(
                    "{ty:?} m={m} {n_in}x{n_out}: pipe {t_pipe:.2} ms ({:.1} TFLOP/s)  mma_tiled {t_old:.2} ms ({:.1} TFLOP/s)",
                    flop / t_pipe / 1e9,
                    flop / t_old / 1e9
                );
            }
        }
        Ok(())
    }

    /// GPU parity test: verify all-consumer 8-warp `128x64` and `128x32` W8A8 dense & MoE
    /// kernels match the reference warp-specialized `w8a8_tiled` kernels across aligned & tail
    /// shapes for both `Q8_0` and `MXFP4` (including unpadded weight buffers).
    #[test]
    fn gpu_w8a8_ac_matches_tiled() -> Result<()> {
        use tllm_gguf::GgmlType;

        if !crate::driver_present() {
            eprintln!("skip gpu_w8a8_ac_matches_tiled: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        if k.w8a8_ac.is_none() || k.w8a8_tiled.is_none() {
            eprintln!("skip gpu_w8a8_ac_matches_tiled: AC or tiled W8A8 unavailable");
            return Ok(());
        }
        let s = k.stream().clone();

        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let make_weights_exact = |n_in: u32, n_out: u32, ty: GgmlType, rng: &mut dyn FnMut() -> u32| -> Vec<u8> {
            let nblk = (n_in / 32) as usize;
            let blk_b = if ty == GgmlType::MXFP4 { 17 } else { 34 };
            // Exact byte size (NO trailing padding) to stress-test `ldg_v4_tail` bounds!
            let mut buf = vec![0u8; n_out as usize * nblk * blk_b];
            for b in 0..n_out as usize * nblk {
                let off = b * blk_b;
                if ty == GgmlType::MXFP4 {
                    buf[off] = 118 + (rng() % 14) as u8;
                    for i in 0..16 {
                        buf[off + 1 + i] = rng() as u8;
                    }
                } else {
                    let d = half::f16::from_f32(0.001 + (rng() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
                    buf[off] = d[0];
                    buf[off + 1] = d[1];
                    for i in 0..32 {
                        buf[off + 2 + i] = rng() as u8;
                    }
                }
            }
            buf
        };

        // Dense parity across aligned & tail shapes
        let dense_cases = [
            (32u32, 1024u32, 1024u32),
            (64, 1536, 1536),
            (100, 1024, 100),   // ragged M and ragged N_out!
            (100, 1536, 3584),  // Flash MoE dim with ragged M
            (512, 4096, 4096),  // Nano dense
            (2048, 4096, 4096), // Nano dense full chunk
            (64, 6144, 6144),   // Flash dense
            (64, 4096, 12288),  // Nano QKV/FFN
        ];
        for ty in [GgmlType::Q8_0, GgmlType::MXFP4] {
            for &(m, n_in, n_out) in &dense_cases {
                let wh = make_weights_exact(n_in, n_out, ty, &mut next_u32);
                let w = s.clone_htod(&wh)?;
                let xh: Vec<f32> = (0..(m * n_in) as usize).map(|i| (i % 89) as f32 * 0.02 - 0.9).collect();
                let x = s.clone_htod(&xh)?;
                let nblk = (n_in / 32) as usize;
                let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
                k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;

                let mut y_ref = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                k.gemm_w8a8_tiled_act(&mut y_ref, &w, &act, m, n_in, n_out, ty, 0)?;

                for bn in [128u32, 64, 32] {
                    let mut y_ac = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                    k.gemm_w8a8_ac_act(&mut y_ac, &w, &act, m, n_in, n_out, ty, bn)?;
                    s.synchronize()?;
                    let ref_h = s.clone_dtoh(&y_ref)?;
                    let got_h = s.clone_dtoh(&y_ac)?;
                    let mut max_err = 0.0f32;
                    for (&a, &b) in ref_h.iter().zip(&got_h) {
                        let e = (a - b).abs();
                        if e > max_err {
                            max_err = e;
                        }
                    }
                    assert!(max_err <= 1e-3, "dense {ty:?} bn={bn} ({m}x{n_in}->{n_out}): max_err={max_err}");
                }
                // Also verify `gemm_w8a8_auto` dispatch matches reference!
                {
                    let mut y_auto = s.alloc_zeros::<f32>((m * n_out) as usize)?;
                    k.gemm_w8a8_auto(&mut y_auto, &w, &act, m, n_in, n_out, ty)?;
                    s.synchronize()?;
                    let ref_h = s.clone_dtoh(&y_ref)?;
                    let got_h = s.clone_dtoh(&y_auto)?;
                    let max_err = ref_h.iter().zip(&got_h).fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
                    assert!(max_err <= 1e-3, "dense auto {ty:?} ({m}x{n_in}->{n_out}): max_err={max_err}");
                }
            }
        }

        // MoE parity + `TLLM_W8A8_AC=0` kill-switch verification: compare AC (bn=64 and bn=32) against legacy `moe_w8a8_tiled_128x32`
        let k_ref = {
            std::env::set_var("TLLM_W8A8_AC", "0");
            let kr = Kernels::load(&ctx)?;
            std::env::remove_var("TLLM_W8A8_AC");
            assert!(kr.w8a8_ac.is_none(), "TLLM_W8A8_AC=0 must disable upgraded W8A8 AC kernels");
            kr
        };
        let moe_cases = [
            (GgmlType::Q8_0, 1024usize, 1024usize, false, 2u32, 100usize),
            (GgmlType::Q8_0, 1024, 2048, true, 0, 512),
            (GgmlType::MXFP4, 1536, 3584, false, 2, 100),
            (GgmlType::MXFP4, 1536, 4096, true, 0, 512),
        ];
        for &(ty, exp_in, exp_ff, gated, act_kind, t_n) in &moe_cases {
            let top_k = 4usize;
            let exp_cnt = 8u32;
            let mut top_ids_h = vec![0u32; t_n * top_k];
            let mut top_w_h = vec![0.0f32; t_n * top_k];
            for tok in 0..t_n {
                for slot in 0..top_k {
                    // Skewed + varied counts across experts (some < 32, some 33..64, some > 64!)
                    let e = ((tok + slot * 3) as u32) % (exp_cnt * 2);
                    top_ids_h[tok * top_k + slot] = e;
                    top_w_h[tok * top_k + slot] = 0.1 + 0.05 * slot as f32;
                }
            }
            let top_ids = s.clone_htod(&top_ids_h)?;
            let top_w = s.clone_htod(&top_w_h)?;
            let z_h: Vec<f32> = (0..t_n * exp_in).map(|i| (i % 67) as f32 * 0.02 - 0.65).collect();
            let z = s.clone_htod(&z_h)?;

            let mut up_bufs = Vec::new();
            let mut gate_bufs = Vec::new();
            let mut dn_bufs = Vec::new();
            let mut up_ptrs_h = Vec::new();
            let mut gate_ptrs_h = Vec::new();
            let mut dn_ptrs_h = Vec::new();
            for _ in 0..exp_cnt {
                let u = s.clone_htod(&make_weights_exact(exp_in as u32, exp_ff as u32, ty, &mut next_u32))?;
                up_ptrs_h.push(u.device_ptr(&s).0);
                up_bufs.push(u);
                if gated {
                    let g = s.clone_htod(&make_weights_exact(exp_in as u32, exp_ff as u32, ty, &mut next_u32))?;
                    gate_ptrs_h.push(g.device_ptr(&s).0);
                    gate_bufs.push(g);
                }
                let d = s.clone_htod(&make_weights_exact(exp_ff as u32, exp_in as u32, ty, &mut next_u32))?;
                dn_ptrs_h.push(d.device_ptr(&s).0);
                dn_bufs.push(d);
            }
            let up_ptrs = s.clone_htod(&up_ptrs_h)?;
            let gate_ptrs = if gated { Some(s.clone_htod(&gate_ptrs_h)?) } else { None };
            let dn_ptrs = s.clone_htod(&dn_ptrs_h)?;

            let mut out_ref = s.alloc_zeros::<f32>(t_n * exp_in)?;
            k_ref.moe_prefill_w8a8(
                &mut out_ref,
                &z,
                &top_ids,
                &top_w,
                &up_ptrs,
                gate_ptrs.as_ref(),
                &dn_ptrs,
                0,
                exp_cnt,
                t_n,
                top_k,
                exp_in,
                exp_ff,
                (ty, ty, ty),
                act_kind,
                0.0,
            )?;
            s.synchronize()?;
            let ref_h = s.clone_dtoh(&out_ref)?;
            let amp = ref_h.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1.0);

            for tile_s in ["64", "32"] {
                std::env::set_var("TLLM_MOE_W8A8_AC_TILE", tile_s);
                let mut out_ac = s.alloc_zeros::<f32>(t_n * exp_in)?;
                let res = k.moe_prefill_w8a8(
                    &mut out_ac,
                    &z,
                    &top_ids,
                    &top_w,
                    &up_ptrs,
                    gate_ptrs.as_ref(),
                    &dn_ptrs,
                    0,
                    exp_cnt,
                    t_n,
                    top_k,
                    exp_in,
                    exp_ff,
                    (ty, ty, ty),
                    act_kind,
                    0.0,
                );
                std::env::remove_var("TLLM_MOE_W8A8_AC_TILE");
                res?;
                s.synchronize()?;
                let got_h = s.clone_dtoh(&out_ac)?;
                let mut max_err = 0.0f32;
                for (&a, &b) in ref_h.iter().zip(&got_h) {
                    let e = (a - b).abs();
                    if e > max_err {
                        max_err = e;
                    }
                }
                assert!(
                    max_err <= 1e-3 + 1e-5 * amp,
                    "moe {ty:?} tile={tile_s} gated={gated} ({t_n}x{exp_in}x{exp_ff}): max_err={max_err} (amp={amp})"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn bench_w8a8_prefill_shapes() -> Result<()> {
        use std::time::Instant;
        use tllm_gguf::GgmlType;

        if !crate::driver_present() {
            eprintln!("skip bench_w8a8_prefill_shapes: no NVIDIA driver");
            return Ok(());
        }
        let ctx = CudaContext::new(0)?;
        let k = Kernels::load(&ctx)?;
        let s = k.stream().clone();

        eprintln!("=== W8A8 Tiled (Old) JIT Info (num_sms={}) ===", k.num_sms);
        for (name, regs, occ) in k.w8a8_tiled_info() {
            eprintln!("  [jit] {name:28}: regs={regs:3} occ={occ} CTAs/SM");
        }
        if let Some(ref f) = k.moe_w8a8_tiled {
            let regs = f.num_regs().unwrap_or(-1);
            let loc = f.local_size_bytes().unwrap_or(0);
            let occ =
                f.occupancy_max_active_blocks_per_multiprocessor(512, w8t_smem(128, 32, 4) as usize, None).unwrap_or(0);
            eprintln!("  [jit] {:28}: regs={regs:3} loc={loc}B occ={occ} CTAs/SM", "moe_w8a8_tiled_128x32");
        }
        eprintln!("=== W8A8 All-Consumer (New) JIT Info ===");
        for (name, regs, loc, occ) in k.w8a8_ac_info() {
            eprintln!("  [jit] {name:28}: regs={regs:3} loc={loc:4}B occ={occ} CTAs/SM");
        }

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let make_weights = |n_in: u32, n_out: u32, ty: GgmlType, rng: &mut dyn FnMut() -> u32| -> Vec<u8> {
            let nblk = (n_in / 32) as usize;
            let blk_b = if ty == GgmlType::MXFP4 { 17 } else { 34 };
            let mut buf = vec![0u8; n_out as usize * nblk * blk_b + 16];
            for b in 0..n_out as usize * nblk {
                let off = b * blk_b;
                if ty == GgmlType::MXFP4 {
                    buf[off] = 120 + (rng() % 10) as u8;
                    for i in 0..16 {
                        buf[off + 1 + i] = rng() as u8;
                    }
                } else {
                    let d = half::f16::from_f32(0.002 + (rng() % 64) as f32 * 1e-4).to_bits().to_le_bytes();
                    buf[off] = d[0];
                    buf[off + 1] = d[1];
                    for i in 0..32 {
                        buf[off + 2 + i] = rng() as u8;
                    }
                }
            }
            buf
        };

        eprintln!("\n=== Dense Prefill (m=2048): Old 128x128 vs AC 128x64 vs AC 128x32 ===");
        let m = 2048u32;
        let dense_shapes = [(4096u32, 4096u32), (4096, 12288), (6144, 6144), (6144, 18432)];
        for ty in [GgmlType::Q8_0, GgmlType::MXFP4] {
            for &(n_in, n_out) in &dense_shapes {
                let wh = make_weights(n_in, n_out, ty, &mut next_u32);
                let w = s.clone_htod(&wh)?;
                let xh: Vec<f32> = (0..(m * n_in) as usize).map(|i| (i % 97) as f32 * 0.02 - 1.0).collect();
                let x = s.clone_htod(&xh)?;
                let nblk = (n_in / 32) as usize;
                let mut act = s.alloc_zeros::<u8>(m as usize * nblk * 40)?;
                k.quantize_act_q8(&mut act, &x, m * (n_in / 32))?;
                let mut y = s.alloc_zeros::<f32>((m * n_out) as usize)?;

                let flops = 2.0 * (m as f64) * (n_in as f64) * (n_out as f64);
                let iters = 30;
                let mut row_str = format!("  {ty:?} {n_in}->{n_out} (m={m}):");
                for (label, mode) in [("old_128", 0u32), ("new_128", 1), ("old_64", 2), ("ac_64", 3)] {
                    for _ in 0..5 {
                        match mode {
                            0 => k.gemm_w8a8_tiled_act(&mut y, &w, &act, m, n_in, n_out, ty, 0)?,
                            1 => k.gemm_w8a8_ac_act(&mut y, &w, &act, m, n_in, n_out, ty, 128)?,
                            2 => k.gemm_w8a8_tiled_act(&mut y, &w, &act, m, n_in, n_out, ty, 1)?,
                            _ => k.gemm_w8a8_ac_act(&mut y, &w, &act, m, n_in, n_out, ty, 64)?,
                        }
                    }
                    s.synchronize()?;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        match mode {
                            0 => k.gemm_w8a8_tiled_act(&mut y, &w, &act, m, n_in, n_out, ty, 0)?,
                            1 => k.gemm_w8a8_ac_act(&mut y, &w, &act, m, n_in, n_out, ty, 128)?,
                            2 => k.gemm_w8a8_tiled_act(&mut y, &w, &act, m, n_in, n_out, ty, 1)?,
                            _ => k.gemm_w8a8_ac_act(&mut y, &w, &act, m, n_in, n_out, ty, 64)?,
                        }
                    }
                    s.synchronize()?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let tops = flops / (ms * 1e9);
                    row_str.push_str(&format!("  {label}={ms:.3}ms ({tops:.1}T)"));
                }
                eprintln!("{row_str}");
            }
        }

        eprintln!("\n=== MoE Prefill (t_n=2048, top_k=10, n_exp=512, exp_cnt=64, ~40 pairs/exp) ===");
        let k_old = {
            std::env::set_var("TLLM_W8A8_AC", "0");
            let ko = Kernels::load(&ctx)?;
            std::env::remove_var("TLLM_W8A8_AC");
            ko
        };
        let t_n = 2048usize;
        let top_k = 10usize;
        let n_exp = 512u32;
        let exp_cnt = 64u32;
        let mut top_ids_h = vec![0u32; t_n * top_k];
        let mut top_w_h = vec![0.1f32; t_n * top_k];
        for tok in 0..t_n {
            for slot in 0..top_k {
                let e = ((tok * top_k + slot) * 7 + slot * 31) as u32 % n_exp;
                top_ids_h[tok * top_k + slot] = e;
                top_w_h[tok * top_k + slot] = 0.05 + (slot as f32) * 0.01;
            }
        }
        let top_ids = s.clone_htod(&top_ids_h)?;
        let top_w = s.clone_htod(&top_w_h)?;

        let moe_shapes = [
            ("Nano Q8_0 1024x1024 (no gate)", GgmlType::Q8_0, 1024usize, 1024usize, false, 2u32),
            ("Nano Q8_0 1024x2048 (no gate)", GgmlType::Q8_0, 1024, 2048, false, 2),
            ("Nano Q8_0 1024x1024 (gated)", GgmlType::Q8_0, 1024, 1024, true, 0),
            ("Flash MXFP4 1536x3584 (no gate)", GgmlType::MXFP4, 1536, 3584, false, 2),
            ("Flash MXFP4 1536x4096 (no gate)", GgmlType::MXFP4, 1536, 4096, false, 2),
            ("Flash MXFP4 1536x3584 (gated)", GgmlType::MXFP4, 1536, 3584, true, 0),
        ];
        for &(label, ty, exp_in, exp_ff, gated, act_kind) in &moe_shapes {
            let z_h: Vec<f32> = (0..t_n * exp_in).map(|i| (i % 73) as f32 * 0.02 - 0.7).collect();
            let z = s.clone_htod(&z_h)?;
            let mut out = s.alloc_zeros::<f32>(t_n * exp_in)?;

            let mut up_bufs = Vec::with_capacity(exp_cnt as usize);
            let mut gate_bufs = Vec::with_capacity(if gated { exp_cnt as usize } else { 0 });
            let mut dn_bufs = Vec::with_capacity(exp_cnt as usize);
            let mut up_ptrs_h = Vec::with_capacity(exp_cnt as usize);
            let mut gate_ptrs_h = Vec::with_capacity(if gated { exp_cnt as usize } else { 0 });
            let mut dn_ptrs_h = Vec::with_capacity(exp_cnt as usize);
            let n_uniq = exp_cnt as usize;
            for _ in 0..n_uniq {
                let u = s.clone_htod(&make_weights(exp_in as u32, exp_ff as u32, ty, &mut next_u32))?;
                up_bufs.push(u);
                if gated {
                    let g = s.clone_htod(&make_weights(exp_in as u32, exp_ff as u32, ty, &mut next_u32))?;
                    gate_bufs.push(g);
                }
                let d = s.clone_htod(&make_weights(exp_ff as u32, exp_in as u32, ty, &mut next_u32))?;
                dn_bufs.push(d);
            }
            for e in 0..exp_cnt as usize {
                up_ptrs_h.push(up_bufs[e % n_uniq].device_ptr(&s).0);
                if gated {
                    gate_ptrs_h.push(gate_bufs[e % n_uniq].device_ptr(&s).0);
                }
                dn_ptrs_h.push(dn_bufs[e % n_uniq].device_ptr(&s).0);
            }
            let up_ptrs = s.clone_htod(&up_ptrs_h)?;
            let gate_ptrs = if gated { Some(s.clone_htod(&gate_ptrs_h)?) } else { None };
            let dn_ptrs = s.clone_htod(&dn_ptrs_h)?;

            let local_pairs = top_ids_h.iter().filter(|&&e| e < exp_cnt).count() as f64;
            let n_gemms = if gated { 3.0 } else { 2.0 };
            let flops = n_gemms * 2.0 * local_pairs * (exp_in as f64) * (exp_ff as f64);

            let iters = 30;
            let mut row_str = format!("  {label:32}:");
            for (tag, use_old, tile_s) in [("old32", true, ""), ("ac32", false, "32"), ("ac64", false, "64")] {
                if !use_old {
                    std::env::set_var("TLLM_MOE_W8A8_AC_TILE", tile_s);
                }
                let kk = if use_old { &k_old } else { &k };
                for _ in 0..5 {
                    kk.moe_prefill_w8a8(
                        &mut out,
                        &z,
                        &top_ids,
                        &top_w,
                        &up_ptrs,
                        gate_ptrs.as_ref(),
                        &dn_ptrs,
                        0,
                        exp_cnt,
                        t_n,
                        top_k,
                        exp_in,
                        exp_ff,
                        (ty, ty, ty),
                        act_kind,
                        0.0,
                    )?;
                }
                s.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    kk.moe_prefill_w8a8(
                        &mut out,
                        &z,
                        &top_ids,
                        &top_w,
                        &up_ptrs,
                        gate_ptrs.as_ref(),
                        &dn_ptrs,
                        0,
                        exp_cnt,
                        t_n,
                        top_k,
                        exp_in,
                        exp_ff,
                        (ty, ty, ty),
                        act_kind,
                        0.0,
                    )?;
                }
                s.synchronize()?;
                if !use_old {
                    std::env::remove_var("TLLM_MOE_W8A8_AC_TILE");
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let tops = flops / (ms * 1e9);
                row_str.push_str(&format!("  {tag}={ms:.3}ms ({tops:.1}T)"));
            }
            eprintln!("{row_str}");
        }

        // Also check medium-m dense (m=64) where 2-CTA/SM all-consumer 128x64 runs!
        eprintln!("\n=== Medium-m Dense (m=64): Old 128x64 (1 CTA/SM) vs AC 128x64 (2 CTAs/SM) ===");
        let m64 = 64u32;
        for ty in [GgmlType::Q8_0, GgmlType::MXFP4] {
            for &(n_in, n_out) in &[(4096u32, 4096u32), (6144, 18432)] {
                let wh = make_weights(n_in, n_out, ty, &mut next_u32);
                let w = s.clone_htod(&wh)?;
                let xh: Vec<f32> = (0..(m64 * n_in) as usize).map(|i| (i % 97) as f32 * 0.02 - 1.0).collect();
                let x = s.clone_htod(&xh)?;
                let mut act = s.alloc_zeros::<u8>(m64 as usize * (n_in / 32) as usize * 40)?;
                k.quantize_act_q8(&mut act, &x, m64 * (n_in / 32))?;
                let mut y = s.alloc_zeros::<f32>((m64 * n_out) as usize)?;
                let flops = 2.0 * (m64 as f64) * (n_in as f64) * (n_out as f64);
                let iters = 40;
                let mut row_str = format!("  {ty:?} {n_in}->{n_out} (m={m64}):");
                for (label, is_new) in [("old_64", false), ("ac_64", true)] {
                    for _ in 0..5 {
                        if is_new {
                            k.gemm_w8a8_ac_act(&mut y, &w, &act, m64, n_in, n_out, ty, 64)?;
                        } else {
                            k.gemm_w8a8_tiled_act(&mut y, &w, &act, m64, n_in, n_out, ty, 1)?;
                        }
                    }
                    s.synchronize()?;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        if is_new {
                            k.gemm_w8a8_ac_act(&mut y, &w, &act, m64, n_in, n_out, ty, 64)?;
                        } else {
                            k.gemm_w8a8_tiled_act(&mut y, &w, &act, m64, n_in, n_out, ty, 1)?;
                        }
                    }
                    s.synchronize()?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let tops = flops / (ms * 1e9);
                    row_str.push_str(&format!("  {label}={ms:.3}ms ({tops:.1}T)"));
                }
                eprintln!("{row_str}");
            }
        }
        Ok(())
    }
}
