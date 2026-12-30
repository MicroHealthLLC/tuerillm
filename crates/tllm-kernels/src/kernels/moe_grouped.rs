//! Grouped MoE expert GEMV for multi-user decode (`t_n <= 64` tokens, MXFP4 / Q8_0 experts).
//!
//! Port of llama.cpp's `mul_mat_vec_q` with `ids` (ggml/src/ggml-cuda/mmvq.cu: one launch covers
//! every active expert, `blockIdx.y` = expert, up to 8 `ncols_dst` tokens per weight pass) on
//! top of vLLM's `moe_align_block_size` grouping (csrc/moe/moe_align_sum_kernels.cu: pairs sorted
//! by expert so each weight tile is streamed once for all of its tokens), with vLLM's fused
//! routed-weight multiply + `moe_sum` folded into the down projection's epilogue
//! (`MUL_ROUTED_WEIGHT` in vllm/model_executor/layers/fused_moe/fused_moe.py).
//!
//! What the earlier per-warp kernels (`moe_grouped_{up,down}_v4_f32`) got wrong, measured on a
//! 4090D at the Flash shape: they ran at the same speed for Q8_0 and MXFP4 (~350 GB/s), i.e. they
//! were bound by the per-row activation reloads and the short dependent chains of a one-row
//! warp, not by weight bytes. Here, as in mmvq, a lane owns K-blocks and keeps the activations
//! of its block for all tokens of the group in registers, while a lane walks `RPL` rows at once
//! with every weight load issued before any math (deep memory-level parallelism):
//! * weight blocks are read straight from global with aligned `ld.global.nc.u32` + funnel
//!   shifts (17-byte MXFP4 / 34-byte Q8_0 blocks are not vector-aligned), no smem staging;
//! * MXFP4 nibbles expand to exact `2·E2M1` int8 via `prmt` lookups (scale `e8m0 / 2`), then
//!   `dp4a` against the `ActQ8` activations (as in llama.cpp `vec_dot_mxfp4_q8_1`);
//! * the up kernel's CTA covers 32 consecutive `n_ff` rows, i.e. exactly one `ActQ8` block of
//!   the intermediate, so it applies the activation and quantizes the intermediate in its
//!   epilogue (no f32 round trip, no separate quantize launch);
//! * the down kernel splits K over `gridDim.z` so a handful of active experts still fills the
//!   GPU, and accumulates `top_w · y` atomically into the per-token output (fused `moe_sum`).
//!
//! `ActQ8` = 40 bytes `{f32 d, i32 sum, i8 qs[32]}`; grouping buffers follow
//! `nc_moe_group_active_u32` (`exp_pairs[le * 64 + slot]`, `active[..*n_active]`).

use crate::math;
use core::arch::nvptx::*;

/// Tokens (pairs) per weight pass: activations for this many tokens live in registers.
const TP: usize = 4;
/// Rows per CTA (= one `ActQ8` block of the intermediate in the up kernel).
const CTA_ROWS: usize = 32;

macro_rules! mg_unroll {
    ($i:ident < $lim:expr => $body:block) => {{
        const { assert!($lim <= 9) };
        mg_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8)
    }};
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        { $( { let $i: usize = $n; if $i < $lim $body } )* }
    };
}

#[inline(always)]
unsafe fn ldg_u32(addr: usize) -> u32 {
    let r: u32;
    core::arch::asm!(
        "ld.global.nc.u32 {r}, [{p}];",
        r = out(reg32) r, p = in(reg64) addr,
        options(pure, readonly, nostack),
    );
    r
}

#[inline(always)]
unsafe fn ldg_v2(addr: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.u32 {{{a},{b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, p = in(reg64) addr,
        options(pure, readonly, nostack),
    );
    [a, b]
}

#[inline(always)]
fn shf_r(a: u32, b: u32, sh: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "shf.r.clamp.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sh,
            options(pure, nomem, nostack),
        );
    }
    r
}

#[inline(always)]
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "prmt.b32 {r}, {a}, {b}, {s};",
            r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = in(reg32) sel,
            options(pure, nomem, nostack),
        );
    }
    r
}

/// 4 MXFP4 nibbles (low 16 bits of `q`) -> 4 int8 `2·E2M1` values.
#[inline(always)]
fn mxfp4_lut4(q: u32) -> u32 {
    const POS0: u32 = 0x0302_0100;
    const POS1: u32 = 0x0c08_0604;
    const NEG0: u32 = 0xfdfe_ff00;
    const NEG1: u32 = 0xf4f8_fafc;
    let sel = q & 0x7777;
    let pos = prmt(POS0, POS1, sel);
    let neg = prmt(NEG0, NEG1, sel);
    let mask = prmt(0x0000_ff00, 0, (q >> 3) & 0x1111);
    (pos & !mask) | (neg & mask)
}

#[inline(always)]
fn f16_to_f32(h: u32) -> f32 {
    let r: u32;
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
    unsafe {
        core::arch::asm!(
            "{{ .reg .b16 %h; .reg .f32 %f; cvt.u16.u32 %h, {i}; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
            o = out(reg32) r, i = in(reg32) h,
            options(pure, nomem, nostack),
        );
    }
    f32::from_bits(r)
}

/// Raw aligned words covering one weight block (`MX`: 17 B -> 5 words, Q8_0: 34 B -> 9 words).
#[derive(Clone, Copy)]
struct RawBlk {
    w: [u32; 9],
    sh: u32,
}

/// Load the block at absolute byte address `addr` (`end` = one past the expert's last byte).
#[inline(always)]
unsafe fn load_blk<const MX: bool>(addr: usize, end: usize) -> RawBlk {
    let base = addr & !3;
    let nw = if MX { 5 } else { 9 };
    let mut w = [0u32; 9];
    if base + 4 * nw <= end {
        mg_unroll!(i < 9 => {
            if i < nw {
                w[i] = ldg_u32(base + 4 * i);
            }
        });
    } else {
        // Last block of the buffer: never read past `end`.
        let mut b = base;
        while b < end {
            let byte = *((b) as *const u8) as u32;
            let k = b - base;
            w[k >> 2] |= byte << ((k & 3) * 8);
            b += 1;
        }
    }
    RawBlk { w, sh: (addr & 3) as u32 }
}

/// Decode to `(scale, 8 int8x4 words)` in `ActQ8` element order (word `i` = elements `4i..4i+3`).
#[inline(always)]
fn decode_blk<const MX: bool>(r: &RawBlk) -> (f32, [u32; 8]) {
    let mut q = [0u32; 8];
    if MX {
        let e = ((r.w[0] >> (8 * r.sh)) & 0xff) as u8;
        let d = 0.5 * math::e8m0_to_f32(e);
        let s = 8 * (r.sh + 1);
        mg_unroll!(i < 4 => {
            let raw = shf_r(r.w[i], r.w[i + 1], s);
            let a = mxfp4_lut4(raw);
            let b = mxfp4_lut4(raw >> 16);
            q[i] = prmt(a, b, 0x6420);
            q[4 + i] = prmt(a, b, 0x7531);
        });
        (d, q)
    } else {
        let d = f16_to_f32((r.w[0] >> (8 * r.sh)) & 0xffff);
        let s = 8 * (r.sh + 2);
        mg_unroll!(i < 8 => {
            q[i] = shf_r(r.w[i], r.w[i + 1], s);
        });
        (d, q)
    }
}

/// One `ActQ8` block in registers.
#[derive(Clone, Copy)]
struct ActBlk {
    d: f32,
    q: [u32; 8],
}

#[inline(always)]
unsafe fn load_act(addr: usize) -> ActBlk {
    let d = f32::from_bits(ldg_u32(addr));
    let mut q = [0u32; 8];
    mg_unroll!(i < 4 => {
        let v = ldg_v2(addr + 8 + 8 * i);
        q[2 * i] = v[0];
        q[2 * i + 1] = v[1];
    });
    ActBlk { d, q }
}

#[inline(always)]
fn dot_blk(q: &[u32; 8], x: &ActBlk) -> i32 {
    let mut s = 0i32;
    mg_unroll!(i < 8 => {
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — GPU device kernel NVPTX/pointer intrinsic (dp4a, MMA, shared/global memory)
        s = unsafe { super::dp4a_s32(q[i], x.q[i], s) };
    });
    s
}

#[inline(always)]
fn act_fn(v: f32, act_kind: u32, clamp: f32) -> f32 {
    if act_kind == 2 {
        let r = if v > 0.0 { v } else { 0.0 };
        let sq = r * r;
        if clamp > 0.0 {
            math::softcap_one(sq, clamp)
        } else {
            sq
        }
    } else {
        v / (1.0 + math::expf(-v))
    }
}

/// Pair list of local expert `le`: the 64-slot bucket `exp_pairs[le * 64..]` (decode prep), or
/// `exp_pairs[exp_offs[le]..]` when `exp_offs` is set (expert-sorted layout of `moe_mmvq_align`).
#[inline(always)]
unsafe fn pair_list(exp_pairs: *const u32, exp_offs: *const u32, le: usize) -> *const u32 {
    if exp_offs.is_null() {
        exp_pairs.add(le * 64)
    } else {
        exp_pairs.add(*exp_offs.add(le) as usize)
    }
}

/// Resolve the `y`-th expert this CTA row works on, walking the compacted active list.
#[inline(always)]
unsafe fn next_expert(active: *const u32, i: usize, n_active: usize) -> Option<usize> {
    if i < n_active {
        Some(*active.add(i) as usize)
    } else {
        None
    }
}

/// Sum over the `LPR` lanes of a lane group (butterfly within aligned groups of `LPR`).
#[inline(always)]
unsafe fn group_sum<const LPR: usize>(v: f32) -> f32 {
    let mut acc = v;
    let mut off = (LPR / 2) as u32;
    while off > 0 {
        let o: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
            o = out(reg32) o, a = in(reg32) acc.to_bits(), d = in(reg32) off,
        );
        acc += f32::from_bits(o);
        off >>= 1;
    }
    acc
}

/// One lane's share of a warp tile: rows `row0 .. row0 + RPL` (its lane group's rows), K-blocks
/// `kb0 + li, kb0 + li + LPR, ...` below `kb1` (`li` = lane within its `LPR`-lane group), for
/// `tc <= TP` tokens whose `ActQ8` rows start at `xs[t]`. All `RPL` weight loads of a step are
/// issued before any math; the token activations of the step's block stay in registers.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn lane_rows_dot<const MX: bool, const LPR: usize, const RPL: usize>(
    w: usize,
    w_end: usize,
    row_bytes: usize,
    row0: usize,
    n_rows: usize,
    xs: &[usize; TP],
    tc: usize,
    kb0: usize,
    kb1: usize,
    li: usize,
    acc: &mut [[f32; TP]; RPL],
) {
    let bb = if MX { 17usize } else { 34usize };
    let mut kb = kb0 + li;
    while kb < kb1 {
        let mut raw = [RawBlk { w: [0; 9], sh: 0 }; RPL];
        mg_unroll!(r < RPL => {
            if row0 + r < n_rows {
                raw[r] = load_blk::<MX>(w + (row0 + r) * row_bytes + kb * bb, w_end);
            }
        });
        let mut xa = [ActBlk { d: 0.0, q: [0; 8] }; TP];
        mg_unroll!(t < TP => {
            if t < tc {
                xa[t] = load_act(xs[t] + kb * 40);
            }
        });
        mg_unroll!(r < RPL => {
            let (dw, q) = decode_blk::<MX>(&raw[r]);
            mg_unroll!(t < TP => {
                if t < tc {
                    let s = dot_blk(&q, &xa[t]);
                    acc[r][t] += dw * xa[t].d * (s as f32);
                }
            });
        });
        kb += LPR;
    }
}

/// Up (+gate) projection + activation + `ActQ8` quantization of the intermediate.
/// A warp = `32 / LPR` lane groups x `RPL` rows; `LPR / RPL` warps cover the CTA's 32 rows.
/// `block = (32 * LPR / RPL, 1, 1)`, `grid = (n_ff / 32, rows_y, 1)`; `n_in % (32 * LPR) == 0`
/// is not required (tails are lane-masked), `n_ff % 32 == 0` is.
/// Writes `inter_act[pair * (n_ff / 32) + blockIdx.x]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn up_body<const MX: bool, const GATE: bool, const LPR: usize, const RPL: usize>(
    smem: u32,
    inter_act: *mut u8,
    z_act: *const u8,
    up_ptrs: *const u64,
    gate_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    exp_offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    act_kind: u32,
    clamp: f32,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let li = lane % LPR;
    // Row of this lane group within the CTA tile.
    let rloc = (warp * (32 / LPR) + lane / LPR) * RPL;
    let nblk = (n_in >> 5) as usize;
    let nblk_ff = (n_ff >> 5) as usize;
    let bb = if MX { 17usize } else { 34usize };
    let row_bytes = nblk * bb;
    let w_bytes = n_ff as usize * row_bytes;
    let bx = _block_idx_x() as usize;
    let row0 = bx * CTA_ROWS + rloc;
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let mut yi = _block_idx_y() as usize;
    while let Some(le) = next_expert(active, yi, na) {
        yi += gy;
        let cnt = *exp_counts.add(le) as usize;
        let u_w = *up_ptrs.add(le) as usize;
        let g_w = if GATE { *gate_ptrs.add(le) as usize } else { 0 };
        let pairs = pair_list(exp_pairs, exp_offs, le);
        let mut p0 = 0usize;
        while p0 < cnt {
            let tc = (cnt - p0).min(TP);
            let mut prs = [0u32; TP];
            let mut xs = [0usize; TP];
            mg_unroll!(t < TP => {
                if t < tc {
                    prs[t] = *pairs.add(p0 + t);
                    xs[t] = z_act as usize + (prs[t] / top_k) as usize * nblk * 40;
                }
            });
            let mut au = [[0.0f32; TP]; RPL];
            lane_rows_dot::<MX, LPR, RPL>(
                u_w,
                u_w + w_bytes,
                row_bytes,
                row0,
                n_ff as usize,
                &xs,
                tc,
                0,
                nblk,
                li,
                &mut au,
            );
            let mut ag = [[0.0f32; TP]; RPL];
            if GATE {
                lane_rows_dot::<MX, LPR, RPL>(
                    g_w,
                    g_w + w_bytes,
                    row_bytes,
                    row0,
                    n_ff as usize,
                    &xs,
                    tc,
                    0,
                    nblk,
                    li,
                    &mut ag,
                );
            }
            // Reduce over the lane group, activate, stage `[t][row]` in smem.
            mg_unroll!(r < RPL => {
                mg_unroll!(t < TP => {
                    if t < tc {
                        let u = group_sum::<LPR>(au[r][t]);
                        let f = if GATE {
                            let g = group_sum::<LPR>(ag[r][t]);
                            act_fn(g, act_kind, clamp) * u
                        } else {
                            act_fn(u, act_kind, clamp)
                        };
                        if li == 0 {
                            let a = smem + ((t * CTA_ROWS + rloc + r) * 4) as u32;
                            core::arch::asm!("st.shared.f32 [{a}], {v};", a = in(reg32) a, v = in(reg32) f.to_bits(), options(nostack));
                        }
                    }
                });
            });
            _syncthreads();
            // Warp `t` quantizes token `t`'s 32 values into one `ActQ8` block.
            if warp < tc {
                let a = smem + ((warp * CTA_ROWS + lane) * 4) as u32;
                let vb: u32;
                core::arch::asm!("ld.shared.f32 {v}, [{a}];", v = out(reg32) vb, a = in(reg32) a, options(nostack));
                let v = f32::from_bits(vb);
                let av = if v < 0.0 { -v } else { v };
                let amax = super::warp_max_f32(av);
                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let sc = v * id;
                let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
                qi = qi.clamp(-127, 127);
                let sum_q = super::warp_sum_i32(qi);
                let pr = match warp {
                    0 => prs[0],
                    1 => prs[1],
                    2 => prs[2],
                    _ => prs[3],
                };
                let dst = inter_act.add((pr as usize * nblk_ff + bx) * 40);
                if lane == 0 {
                    *(dst as *mut f32) = d;
                    *(dst.add(4) as *mut i32) = sum_q;
                }
                *dst.add(8 + lane) = (qi as i8) as u8;
            }
            _syncthreads();
            p0 += TP;
        }
    }
}

/// Down projection, `out[token] += top_w[pair] · (W_e · inter[pair])` (atomic, fused `moe_sum`).
/// Same warp tiling as [`up_body`]; `grid = (ceil(n_out / 32), rows_y, k_splits)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn down_body<const MX: bool, const LPR: usize, const RPL: usize>(
    out: *mut f32,
    inter_act: *const u8,
    down_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    exp_offs: *const u32,
    top_w: *const f32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_ff: u32,
    n_out: u32,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let li = lane % LPR;
    let rloc = (warp * (32 / LPR) + lane / LPR) * RPL;
    let nblk = (n_ff >> 5) as usize;
    let bb = if MX { 17usize } else { 34usize };
    let row_bytes = nblk * bb;
    let w_bytes = n_out as usize * row_bytes;
    let row0 = _block_idx_x() as usize * CTA_ROWS + rloc;
    // K split over `gridDim.z` in whole `LPR`-block lane strides.
    let ks = _grid_dim_z() as usize;
    let kz = _block_idx_z() as usize;
    let nchunks = nblk.div_ceil(LPR);
    let per = nchunks.div_ceil(ks.max(1));
    let kb0 = (kz * per * LPR).min(nblk);
    let kb1 = ((kz + 1) * per * LPR).min(nblk);
    if kb0 >= kb1 {
        return;
    }
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let mut yi = _block_idx_y() as usize;
    while let Some(le) = next_expert(active, yi, na) {
        yi += gy;
        let cnt = *exp_counts.add(le) as usize;
        let d_w = *down_ptrs.add(le) as usize;
        let pairs = pair_list(exp_pairs, exp_offs, le);
        let mut p0 = 0usize;
        while p0 < cnt {
            let tc = (cnt - p0).min(TP);
            let mut prs = [0u32; TP];
            let mut xs = [0usize; TP];
            mg_unroll!(t < TP => {
                if t < tc {
                    prs[t] = *pairs.add(p0 + t);
                    xs[t] = inter_act as usize + prs[t] as usize * nblk * 40;
                }
            });
            let mut acc = [[0.0f32; TP]; RPL];
            lane_rows_dot::<MX, LPR, RPL>(
                d_w,
                d_w + w_bytes,
                row_bytes,
                row0,
                n_out as usize,
                &xs,
                tc,
                kb0,
                kb1,
                li,
                &mut acc,
            );
            mg_unroll!(r < RPL => {
                mg_unroll!(t < TP => {
                    if t < tc {
                        let v = group_sum::<LPR>(acc[r][t]);
                        let o = row0 + r;
                        if li == (r * TP + t) % LPR && o < n_out as usize {
                            let pr = prs[t];
                            let contrib = v * *top_w.add(pr as usize);
                            let dst = out.add((pr / top_k) as usize * n_out as usize + o);
                            core::arch::asm!(
                                "red.global.add.f32 [{p}], {v};",
                                p = in(reg64) dst, v = in(reg32) contrib.to_bits(),
                                options(nostack),
                            );
                        }
                    }
                });
            });
            p0 += TP;
        }
    }
}

macro_rules! up_entry {
    ($name:ident, $mx:expr, $gate:expr, $lpr:expr, $rpl:expr, $sym:ident) => {
        /// Grouped MoE up projection (see [`up_body`]).
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            inter_act: *mut u8,
            z_act: *const u8,
            up_ptrs: *const u64,
            gate_ptrs: *const u64,
            exp_counts: *const u32,
            exp_pairs: *const u32,
            exp_offs: *const u32,
            active: *const u32,
            n_active: *const u32,
            top_k: u32,
            n_in: u32,
            n_ff: u32,
            act_kind: u32,
            clamp: f32,
        ) {
            let smem: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 ", stringify!($sym), "[512];"),
                concat!("mov.u32 {0}, ", stringify!($sym), ";"),
                out(reg32) smem,
            );
            up_body::<$mx, $gate, $lpr, $rpl>(
                smem, inter_act, z_act, up_ptrs, gate_ptrs, exp_counts, exp_pairs, exp_offs, active, n_active, top_k, n_in,
                n_ff, act_kind, clamp,
            );
        }
    };
}

// Naming: `l{LPR}` lanes per row; the host picks the largest `LPR` that divides `n_in / 32`
// (Flash up 48 blocks -> l16, Nano up 24 -> l8, downs 224 / 128 -> l32); gated layers always
// use l32. Threads per CTA = `32 * LPR / RPL` (mirrored by `moe.rs`).
up_entry!(moe_mmvq_up_mx_l32, true, false, 32, 4, moe_mmvq_up_mx_l32_smem);
up_entry!(moe_mmvq_up_mx_l16, true, false, 16, 4, moe_mmvq_up_mx_l16_smem);
up_entry!(moe_mmvq_up_mx_l8, true, false, 8, 2, moe_mmvq_up_mx_l8_smem);
up_entry!(moe_mmvq_up_q8_l32, false, false, 32, 4, moe_mmvq_up_q8_l32_smem);
up_entry!(moe_mmvq_up_q8_l16, false, false, 16, 2, moe_mmvq_up_q8_l16_smem);
up_entry!(moe_mmvq_up_q8_l8, false, false, 8, 2, moe_mmvq_up_q8_l8_smem);
up_entry!(moe_mmvq_up_mx_gate_l32, true, true, 32, 4, moe_mmvq_up_mx_gate_l32_smem);
up_entry!(moe_mmvq_up_q8_gate_l32, false, true, 32, 4, moe_mmvq_up_q8_gate_l32_smem);

macro_rules! down_entry {
    ($name:ident, $mx:expr, $lpr:expr, $rpl:expr) => {
        /// Grouped MoE down projection (see [`down_body`]).
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "ptx-kernel" fn $name(
            out: *mut f32,
            inter_act: *const u8,
            down_ptrs: *const u64,
            exp_counts: *const u32,
            exp_pairs: *const u32,
            exp_offs: *const u32,
            top_w: *const f32,
            active: *const u32,
            n_active: *const u32,
            top_k: u32,
            n_ff: u32,
            n_out: u32,
        ) {
            down_body::<$mx, $lpr, $rpl>(
                out, inter_act, down_ptrs, exp_counts, exp_pairs, exp_offs, top_w, active, n_active, top_k, n_ff, n_out,
            );
        }
    };
}

down_entry!(moe_mmvq_down_mx, true, 32, 4);
down_entry!(moe_mmvq_down_q8, false, 32, 4);

/// Fused prologue: CTA 0 groups pairs by local expert (vLLM `moe_align_block_size` with one
/// 64-slot bucket per expert, the `nc_moe_group_active_u32` contract); CTAs `1..` quantize the
/// expert input `z[n_blocks * 32]` to `ActQ8` (8 blocks per CTA, the `quantize_act_q8_f32` math).
/// `block = (256, 1, 1)`, `grid = (1 + ceil(n_blocks / 8), 1, 1)`, `exp_count <= 1024`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_mmvq_prep(
    z_act: *mut u8,
    z: *const f32,
    n_blocks: u32,
    exp_counts: *mut u32,
    exp_pairs: *mut u32,
    active: *mut u32,
    n_active: *mut u32,
    top_ids: *const u32,
    n_pairs: u32,
    exp_start: u32,
    exp_count: u32,
) {
    let smem: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 moe_mmvq_prep_smem[4112];",
        "cvta.shared.u64 {0}, moe_mmvq_prep_smem;",
        out(reg64) smem,
    );
    let t = _thread_idx_x() as usize;
    let bx = _block_idx_x() as usize;
    if bx > 0 {
        let wid = t >> 5;
        let lane = t & 31;
        let blk = (bx - 1) * 8 + wid;
        if blk >= n_blocks as usize {
            return;
        }
        let v = *z.add(blk * 32 + lane);
        let av = if v < 0.0 { -v } else { v };
        let amax = super::warp_max_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = v * id;
        let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        qi = qi.clamp(-127, 127);
        let sum_q = super::warp_sum_i32(qi);
        let dst = z_act.add(blk * 40);
        if lane == 0 {
            *(dst as *mut f32) = d;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane) = (qi as i8) as u8;
        return;
    }
    let ec = (exp_count as usize).min(1024);
    let sm = smem as *mut u32; // [1024] counts + [1] active counter
    let mut e = t;
    while e < ec {
        *sm.add(e) = 0;
        e += 256;
    }
    if t == 0 {
        *sm.add(1024) = 0;
    }
    _syncthreads();
    let mut p = t as u32;
    while p < n_pairs {
        let eid = *top_ids.add(p as usize);
        if eid >= exp_start && eid < exp_start + ec as u32 {
            let le = (eid - exp_start) as usize;
            let slot: u32;
            core::arch::asm!(
                "atom.add.u32 {old}, [{ptr}], 1;",
                old = out(reg32) slot,
                ptr = in(reg64) sm.add(le),
                options(nostack),
            );
            if slot < 64 {
                *exp_pairs.add(le * 64 + slot as usize) = p;
            }
        }
        p += 256;
    }
    _syncthreads();
    let mut e = t;
    while e < ec {
        let c = *sm.add(e);
        *exp_counts.add(e) = if c < 64 { c } else { 64 };
        if c > 0 {
            let pos: u32;
            core::arch::asm!(
                "atom.add.u32 {old}, [{ptr}], 1;",
                old = out(reg32) pos,
                ptr = in(reg64) sm.add(1024),
                options(nostack),
            );
            *active.add(pos as usize) = e as u32;
        }
        e += 256;
    }
    _syncthreads();
    if t == 0 {
        *n_active = *sm.add(1024);
    }
}

/// Expert-sorted grouping for any token count (vLLM `moe_align_block_size` without padding):
/// counts pairs per local expert, exclusive-scans them into `exp_offs`, scatters pair ids into
/// `sorted[exp_offs[le]..][..exp_counts[le]]`, and lists the active experts.
/// `block = (1024, 1, 1)`, `grid = (1, 1, 1)`, `exp_count <= 1024`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn moe_mmvq_align(
    exp_counts: *mut u32,
    exp_offs: *mut u32,
    sorted: *mut u32,
    active: *mut u32,
    n_active: *mut u32,
    top_ids: *const u32,
    n_pairs: u32,
    exp_start: u32,
    exp_count: u32,
) {
    let smem: u64;
    core::arch::asm!(
        ".shared .align 16 .b8 moe_mmvq_align_smem[8196];",
        "cvta.shared.u64 {0}, moe_mmvq_align_smem;",
        out(reg64) smem,
    );
    let cnt = smem as *mut u32; // [1024] counts, then [1024] cursors, then [1] active counter
    let cur = cnt.add(1024);
    let nact = cnt.add(2048);
    let t = _thread_idx_x() as usize;
    let ec = (exp_count as usize).min(1024);
    if t < 1024 {
        *cnt.add(t) = 0;
    }
    if t == 0 {
        *nact = 0;
    }
    _syncthreads();
    let mut p = t as u32;
    while p < n_pairs {
        let e = *top_ids.add(p as usize);
        if e >= exp_start && e - exp_start < ec as u32 {
            core::arch::asm!("red.add.u32 [{a}], 1;", a = in(reg64) cnt.add((e - exp_start) as usize), options(nostack));
        }
        p += 1024;
    }
    _syncthreads();
    if t == 0 {
        let mut off = 0u32;
        let mut e = 0usize;
        while e < ec {
            let c = *cnt.add(e);
            *cur.add(e) = off;
            *exp_offs.add(e) = off;
            *exp_counts.add(e) = c;
            off += c;
            e += 1;
        }
    }
    _syncthreads();
    if t < ec && *cnt.add(t) > 0 {
        let pos: u32;
        core::arch::asm!("atom.add.u32 {o}, [{a}], 1;", o = out(reg32) pos, a = in(reg64) nact, options(nostack));
        *active.add(pos as usize) = t as u32;
    }
    let mut p = t as u32;
    while p < n_pairs {
        let e = *top_ids.add(p as usize);
        if e >= exp_start && e - exp_start < ec as u32 {
            let slot: u32;
            core::arch::asm!(
                "atom.add.u32 {o}, [{a}], 1;",
                o = out(reg32) slot, a = in(reg64) cur.add((e - exp_start) as usize),
                options(nostack),
            );
            *sorted.add(slot as usize) = p;
        }
        p += 1024;
    }
    _syncthreads();
    if t == 0 {
        *n_active = *nact;
    }
}
