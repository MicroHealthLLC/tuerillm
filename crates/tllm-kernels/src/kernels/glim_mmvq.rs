//! Multi-row, multi-column `Q8_0` x `ActQ8` GEMV for the speculative-verify / draft regime
//! (`2 <= m <= 16` activation rows): `y[r, o] = sum_k x[r, k] * W[o, k]` (`glim_mmvq_m{M}_r{R}`).
//!
//! Port of llama.cpp `ggml/src/ggml-cuda/mmvq.cu` (`mul_mat_vec_q<type, ncols_dst,
//! rows_per_cuda_block>`): one weight read serves all `ncols_dst` activation columns and each
//! warp owns several output rows (`rows_per_cuda_block`), so every activation value pulled into
//! registers is reused across those rows. On top of the `gemv_q8_0_v4` streaming structure
//! (coalesced 16-byte weight loads into a per-row shared-memory slice, prefetched one 32-block
//! chunk ahead) the activation chunk is staged ONCE per CTA in shared memory as 9-word records
//! (`f32 d, 8 x int8x4`, odd word stride -> conflict-free lane reads). Why: `gemv_q8_0_v4_m16`
//! has lane `l` read `ActQ8` block `l` straight from global at a 40-byte stride, i.e. ~10 L1
//! wavefronts per load instruction x 5 loads x 16 rows per weight block, which is L1-bound at
//! `m = 16` (measured ~3-4x the DRAM floor on RTX A5000 for Glimmer's TP4 shards; the speculative
//! verify of 16 rows cost 2x a 1-row step).
//!
//! Bit-exactness: per output element the arithmetic is IDENTICAL to `gemv_q8_0_v4` (lane `l`
//! accumulates blocks `l, l + 32, ...` as `acc += (dw * dx) * (float)dot_i32`, `.rn` ops, then
//! the same xor-butterfly warp sum), so a verify row produces the same bits as the `m = 1`
//! decode of that token: greedy speculative decoding stays token-identical to plain decode.
//!
//! Launch: `block = (256, 1, 1)` (8 warps x `R` rows), `grid = (ceil(n_out / (8 R)), 1, 1)`,
//! static smem. `x_act` is `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum, 32 int8);
//! `y` is `[m][n_out]`. Preconditions (host): `n_in % 32 == 0`, `w` 16-byte aligned with
//! `n_out * n_in / 32 * 34` readable bytes, `1 <= m <= M`.

// `gm_unroll!` emits constant-index arms that are dead for small `M` / `R` (guarded by `if i < lim`).
#![allow(unconditional_panic)]

use core::arch::nvptx::*;

const CHUNK_BLOCKS: usize = 32;
/// Per-row weight smem slice: one 32-block chunk (1088 B) + up to 14 B row misalignment, rounded.
const SLICE_BYTES: usize = 1104;
const WARPS: usize = 8;
/// `ActQ8` block as staged in smem: `d` + 8 quant words (the `sum` word is not needed for `Q8_0`).
const XREC_WORDS: usize = 9;
const XCHUNK_BYTES_PER_ROW: usize = CHUNK_BLOCKS * XREC_WORDS * 4; // 1152

macro_rules! gm_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        gm_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

#[inline(always)]
unsafe fn ld_global_nc_v4(p: *const u8) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    core::arch::asm!(
        "ld.global.nc.v4.b32 {{{r0},{r1},{r2},{r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn ld_global_nc_u32(p: *const u8) -> u32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.b32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(readonly, nostack));
    r
}

#[inline(always)]
unsafe fn st_shared_v4(addr: u32, v: [u32; 4]) {
    core::arch::asm!(
        "st.shared.v4.b32 [{a}], {{{x},{y},{z},{w}}};",
        a = in(reg32) addr,
        x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn st_shared_u32(addr: u32, v: u32) {
    core::arch::asm!("st.shared.b32 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn ld_shared_u32(addr: u32) -> u32 {
    let r: u32;
    core::arch::asm!("ld.shared.b32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

/// 4 bytes at a 2-byte-aligned shared address (two `ld.shared.u16` + `bfi`).
#[inline(always)]
unsafe fn ld_shared_u32_b2(addr: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "{{ .reg .b32 %lo, %hi; ld.shared.u16 %lo, [{a}]; ld.shared.u16 %hi, [{a}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
        o = out(reg32) out,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    out
}

/// f16 at a 2-byte-aligned shared address, widened to f32.
#[inline(always)]
unsafe fn ld_shared_f16_as_f32(addr: u32) -> f32 {
    let bits: u32;
    core::arch::asm!(
        "{{ .reg .b16 %h; .reg .f32 %f; ld.shared.b16 %h, [{a}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
        o = out(reg32) bits,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    f32::from_bits(bits)
}

#[inline(always)]
unsafe fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let out: i32;
    core::arch::asm!("dp4a.s32.s32 {d}, {a}, {b}, {c};", d = out(reg32) out, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c);
    out
}

/// Same xor butterfly (16, 8, 4, 2, 1) as `gemv_v4::warp_sum` (bit-identical reduction order).
#[inline(always)]
unsafe fn warp_sum(v: f32) -> f32 {
    let mut acc = v;
    let mut off = 16u32;
    while off > 0 {
        let o: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
            o = out(reg32) o,
            a = in(reg32) acc.to_bits(),
            d = in(reg32) off,
        );
        acc += f32::from_bits(o);
        off >>= 1;
    }
    acc
}

#[inline(always)]
unsafe fn syncwarp() {
    core::arch::asm!("bar.warp.sync 0xffffffff;", options(nostack));
}

#[inline(always)]
unsafe fn ld_global_nc_v4_bounded(w: *const u8, byte_off: usize, w_end: usize) -> [u32; 4] {
    if byte_off + 16 <= w_end {
        ld_global_nc_v4(w.add(byte_off))
    } else if byte_off < w_end {
        let mut tmp = [0u32; 4];
        let mut b = 0usize;
        while b < 16 && byte_off + b < w_end {
            tmp[b >> 2] |= (*w.add(byte_off + b) as u32) << ((b & 3) * 8);
            b += 1;
        }
        tmp
    } else {
        [0; 4]
    }
}

/// Words of the activation chunk each thread stages: `ceil(M * 32 * 9 / 256)`.
const fn x_per_thread(m: usize) -> usize {
    (m * CHUNK_BLOCKS * XREC_WORDS).div_ceil(WARPS * 32)
}

/// Load this thread's share of activation chunk `c0` (`nb` blocks) into registers.
#[inline(always)]
unsafe fn x_load<const M: usize, const XP: usize>(
    x_act: *const u8,
    tid: usize,
    m: usize,
    nblk: usize,
    c0: usize,
    nb: usize,
) -> [u32; XP] {
    let mut v = [0u32; XP];
    gm_unroll!(j < XP => {
        let i = tid + j * WARPS * 32;
        let tok = i / (CHUNK_BLOCKS * XREC_WORDS);
        let rem = i - tok * (CHUNK_BLOCKS * XREC_WORDS);
        let blk = rem / XREC_WORDS;
        let wd = rem - blk * XREC_WORDS;
        if tok < m && blk < nb {
            // word 0 = f32 scale (byte 0); words 1..9 = quants (bytes 8..40); byte 4 = sum (skipped)
            let byte = if wd == 0 { 0 } else { 4 + wd * 4 };
            v[j] = ld_global_nc_u32(x_act.add((tok * nblk + c0 + blk) * 40 + byte));
        }
    });
    v
}

#[inline(always)]
unsafe fn x_store<const M: usize, const XP: usize>(xs: u32, tid: usize, v: &[u32; XP]) {
    gm_unroll!(j < XP => {
        let i = tid + j * WARPS * 32;
        if i < M * CHUNK_BLOCKS * XREC_WORDS {
            st_shared_u32(xs + (i * 4) as u32, v[j]);
        }
    });
}

#[inline(always)]
unsafe fn glim_mmvq_body<const M: usize, const R: usize, const XP: usize>(
    smem: u32,
    y: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
) {
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let no = n_out as usize;
    let row0 = (_block_idx_x() as usize * WARPS + warp) * R;
    let m = (m as usize).min(M);
    let nblk = (n_in >> 5) as usize;
    if nblk == 0 {
        return; // uniform across the CTA
    }
    let w_end = no * nblk * 34;
    let xs = smem + (WARPS * R * SLICE_BYTES) as u32;

    // Per-row stream state (row starts are 2-byte aligned; load from the 16-byte boundary below).
    let mut delta = [0usize; R];
    let mut base_off = [0usize; R];
    let mut valid = [false; R];
    gm_unroll!(rr < R => {
        let row = row0 + rr;
        valid[rr] = row < no;
        let row_off = if valid[rr] { row * nblk * 34 } else { 0 };
        delta[rr] = row_off & 15;
        base_off[rr] = row_off - delta[rr];
    });
    let mut acc = [[0.0f32; M]; R];

    let v0 = lane;
    let v1 = lane + 32;
    let v2 = lane + 64;
    let nb0 = if nblk < CHUNK_BLOCKS { nblk } else { CHUNK_BLOCKS };
    let mut pa = [[0u32; 4]; R];
    let mut pb = [[0u32; 4]; R];
    let mut pc = [[0u32; 4]; R];
    gm_unroll!(rr < R => {
        if valid[rr] {
            let nvec0 = (delta[rr] + nb0 * 34).div_ceil(16);
            if v0 < nvec0 {
                pa[rr] = ld_global_nc_v4_bounded(w, base_off[rr] + v0 * 16, w_end);
            }
            if v1 < nvec0 {
                pb[rr] = ld_global_nc_v4_bounded(w, base_off[rr] + v1 * 16, w_end);
            }
            if v2 < nvec0 {
                pc[rr] = ld_global_nc_v4_bounded(w, base_off[rr] + v2 * 16, w_end);
            }
        }
    });
    let mut px = x_load::<M, XP>(x_act, tid, m, nblk, 0, nb0);

    let mut c0 = 0usize;
    while c0 < nblk {
        let nb = if nblk - c0 < CHUNK_BLOCKS { nblk - c0 } else { CHUNK_BLOCKS };
        // Everyone is done reading the previous chunk's activations / weights.
        _syncthreads();
        x_store::<M, XP>(xs, tid, &px);
        gm_unroll!(rr < R => {
            let nvec = (delta[rr] + nb * 34).div_ceil(16);
            let sb = smem + ((warp * R + rr) * SLICE_BYTES) as u32;
            if v0 < nvec {
                st_shared_v4(sb + (v0 * 16) as u32, pa[rr]);
            }
            if v1 < nvec {
                st_shared_v4(sb + (v1 * 16) as u32, pb[rr]);
            }
            if v2 < nvec {
                st_shared_v4(sb + (v2 * 16) as u32, pc[rr]);
            }
        });
        _syncthreads();

        // Prefetch the next chunk (weights + activations) while this one is consumed.
        let next_c0 = c0 + nb;
        if next_c0 < nblk {
            let next_nb = if nblk - next_c0 < CHUNK_BLOCKS { nblk - next_c0 } else { CHUNK_BLOCKS };
            gm_unroll!(rr < R => {
                if valid[rr] {
                    let next_nvec = (delta[rr] + next_nb * 34).div_ceil(16);
                    let next_off = base_off[rr] + next_c0 * 34;
                    pa[rr] = if v0 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v0 * 16, w_end) } else { [0; 4] };
                    pb[rr] = if v1 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v1 * 16, w_end) } else { [0; 4] };
                    pc[rr] = if v2 < next_nvec { ld_global_nc_v4_bounded(w, next_off + v2 * 16, w_end) } else { [0; 4] };
                }
            });
            px = x_load::<M, XP>(x_act, tid, m, nblk, next_c0, next_nb);
        }

        if lane < nb {
            let mut dw = [0.0f32; R];
            let mut q = [[0u32; 8]; R];
            gm_unroll!(rr < R => {
                let sp = smem + ((warp * R + rr) * SLICE_BYTES + delta[rr] + lane * 34) as u32;
                dw[rr] = ld_shared_f16_as_f32(sp);
                gm_unroll!(j < 8 => {
                    q[rr][j] = ld_shared_u32_b2(sp + 2 + (j as u32) * 4);
                });
            });
            gm_unroll!(r < M => {
                if r < m {
                    let xa = xs + ((r * CHUNK_BLOCKS + lane) * XREC_WORDS * 4) as u32;
                    let dx = f32::from_bits(ld_shared_u32(xa));
                    let mut xq = [0u32; 8];
                    gm_unroll!(j < 8 => {
                        xq[j] = ld_shared_u32(xa + 4 + (j as u32) * 4);
                    });
                    gm_unroll!(rr < R => {
                        let mut s = dp4a(q[rr][0], xq[0], 0);
                        s = dp4a(q[rr][1], xq[1], s);
                        s = dp4a(q[rr][2], xq[2], s);
                        s = dp4a(q[rr][3], xq[3], s);
                        s = dp4a(q[rr][4], xq[4], s);
                        s = dp4a(q[rr][5], xq[5], s);
                        s = dp4a(q[rr][6], xq[6], s);
                        s = dp4a(q[rr][7], xq[7], s);
                        acc[rr][r] += dw[rr] * dx * (s as f32);
                    });
                }
            });
        }
        syncwarp();
        c0 = next_c0;
    }
    gm_unroll!(rr < R => {
        gm_unroll!(r < M => {
            if r < m {
                let t = warp_sum(acc[rr][r]);
                if lane == 0 && valid[rr] {
                    *y.add(r * no + row0 + rr) = t;
                }
            }
        });
    });
}

macro_rules! gm_entry {
    ($name:ident, $smem:ident, $m:literal, $r:literal) => {
        /// Multi-row `Q8_0` x `ActQ8` GEMV (llama.cpp `mul_mat_vec_q` port, see module docs):
        #[doc = concat!("up to ", stringify!($m), " activation rows, ", stringify!($r), " output rows per warp.")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            const SMEM: usize = WARPS * $r * SLICE_BYTES + $m * XCHUNK_BYTES_PER_ROW;
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 ", stringify!($smem), "[{n}];"),
                concat!("mov.u32 {0}, ", stringify!($smem), ";"),
                out(reg32) s,
                n = const SMEM,
            );
            glim_mmvq_body::<$m, $r, { x_per_thread($m) }>(s, y, w, x_act, m, n_in, n_out);
        }
    };
}

// static smem: 8 * R * 1104 + M * 1152  (m8_r2 26880, m16_r1 27264, m16_r2 36096, m8_r4 44544)
gm_entry!(glim_mmvq_m8_r2, glim_mmvq_smem_m8_r2, 8, 2);
gm_entry!(glim_mmvq_m16_r1, glim_mmvq_smem_m16_r1, 16, 1);
gm_entry!(glim_mmvq_m16_r2, glim_mmvq_smem_m16_r2, 16, 2);
gm_entry!(glim_mmvq_m8_r4, glim_mmvq_smem_m8_r4, 8, 4);

// =============================================================================================
// Tensor-core split-K small-batch GEMM (`glim_sk_t{8,16}_s{2,3}` + `glim_sk_reduce`).
//
// Port of llama.cpp `ggml/src/ggml-cuda/mmq.cuh` for the memory-bound `m <= 16` regime
// (`load_tiles_q8_0` / `vec_dot_q8_0_q8_1_mma` / `mul_mat_q_process_tile`, with the stream-k
// fixup as fixed split-K partials + a reduce), taken over from this repo's Gemma port
// (`gemma_k.rs` `w8a8_sk_core`, commit 09e5bcc) and generalized for Glimmer's shard shapes:
// - `n_in % 32 == 0` instead of `% 256` (TP4 `ffn_down` has `n_in = 4992 = 19.5 x 256`): the
//   last 8-block chunk is partial (its missing blocks are not consumed) and rows that do not
//   start 16-byte aligned are copied from the boundary below (`gemv_q8_0_v4`'s trick);
// - an 8-token tile (`t8`, `m <= 8`) next to the 16-token one, and the pipeline depth as a
//   parameter so 2 CTAs fit an SM on 100 KB-smem Ampere (`s2`).
// Why: on RTX A5000 (64 SMs, 1.7 GHz) the dp4a GEMVs are compute-bound at `m = 16` (8 dp4a +
// 4 FP ops per weight block per row); `mma.m16n8k32.s8` does 16 x 8 such block dots per
// instruction, so the kernel stays on the DRAM roofline for every `m <= 16`.
//
// CTA = 4 warps; warp `w` owns weight rows `16w..16w+16` of a 64-row tile and all `NT` token
// tiles. Smem stage: W `[64][304]` then A `[NT*8][336]` (8 `ActQ8` blocks + 16 B pad).
// Launch: `grid = (ceil(n_out / 64), n_splits)`, `block = 128`, dynamic smem `ST * stage`.
// Preconditions (host): `n_in % 32 == 0`, `w` 16-byte aligned (the copies of a row's last chunk
// may read up to 15 bytes past it: weights carry 16 B of slack), `x_act` 8-byte aligned,
// `m <= NT * 8`. `n_splits == 1` writes `y[m][n_out]`; else `part[split][m][n_out]`.
// =============================================================================================

#[cfg(feature = "mma")]
core::arch::global_asm!(".extern .shared .align 128 .b8 glim_sk_smem[];");

#[cfg(feature = "mma")]
const SK_ROWS: usize = 64;
#[cfg(feature = "mma")]
const SK_WROW: usize = 272; // 8 Q8_0 blocks (global chunk stride per row)
#[cfg(feature = "mma")]
const SK_WROW_S: usize = 288; // smem row: up to 14 B misalignment + 272 B = 286 B -> 288 B (47.6 KiB for t16_s2 -> 2 CTAs/SM on sm_86!)
#[cfg(feature = "mma")]
const SK_AROW: usize = 336; // 8 ActQ8 blocks (320 B) + 16 B pad

#[cfg(feature = "mma")]
#[inline(always)]
fn udiv(a: usize, b: usize) -> usize {
    a.checked_div(b).unwrap_or(0)
}

#[cfg(feature = "mma")]
#[inline(always)]
fn urem(a: usize, b: usize) -> usize {
    a.checked_rem(b).unwrap_or(0)
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async16(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.cg.shared.global [{d}], [{s}], 16;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async8(dst: u32, src: *const u8) {
    core::arch::asm!("cp.async.ca.shared.global [{d}], [{s}], 8;", d = in(reg32) dst, s = in(reg64) src, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async_commit() {
    core::arch::asm!("cp.async.commit_group;", options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn cp_async_wait<const N: u32>() {
    core::arch::asm!("cp.async.wait_group {n};", n = const N, options(nostack));
}

#[cfg(feature = "mma")]
#[inline(always)]
unsafe fn mma_s8(a: [u32; 4], b: [u32; 2]) -> [i32; 4] {
    let (d0, d1, d2, d3): (i32, i32, i32, i32);
    let z = 0i32;
    core::arch::asm!(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{{d0},{d1},{d2},{d3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{z},{z},{z},{z}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
        b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        z = in(reg32) z,
        options(pure, nomem, nostack),
    );
    [d0, d1, d2, d3]
}

#[cfg(feature = "mma")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn glim_sk_core<const NT: usize, const ST: usize>(
    y: *mut f32,
    part: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_splits: u32,
    sm_s: u32,
) {
    let ntok = NT * 8;
    let stage = SK_ROWS * SK_WROW_S + ntok * SK_AROW;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let group = lane >> 2;
    let tig = lane & 3;
    let row0 = _block_idx_x() as usize * SK_ROWS;
    let split = _block_idx_y() as usize;
    let nblk = (n_in >> 5) as usize;
    let n_chunks = (nblk + 7) >> 3;
    let per = udiv(n_chunks + n_splits as usize - 1, n_splits as usize);
    let c_begin = split * per;
    let c_end = if c_begin + per < n_chunks { c_begin + per } else { n_chunks };
    let n_my = c_end.saturating_sub(c_begin);
    let row_bytes = nblk * 34;
    let even_nblk = (nblk & 1) == 0;
    let a_stride = nblk * 40;
    let mm = m as usize;
    let no = n_out as usize;
    let t_u = t as u32;

    macro_rules! issue {
        ($ci:expr) => {{
            let ci: usize = $ci;
            if ci < n_my {
                let c = c_begin + ci;
                let nb = if nblk - c * 8 < 8 { nblk - c * 8 } else { 8 };
                let base = sm_s + (urem(ci, ST) * stage) as u32;
                let w_end_b = (nb * 34) as u32;
                // Each row's chunk is copied with 16-byte `cp.async` from the 16-byte boundary at
                // or below its start (`delta = row_off & 15`, constant across chunks since
                // 272 % 16 == 0). Computing `(r, col)` in `u32` keeps live regs low.
                gm_unroll!(j < 9 => {
                    let idx = t_u + (j * 128) as u32;
                    let r = idx / 18;
                    let col = idx - r * 18;
                    let row = row0 + r as usize;
                    if row < no {
                        let off = row * row_bytes + c * SK_WROW;
                        let d = off & 15;
                        let co = col * 16;
                        if co < d as u32 + w_end_b {
                            cp_async16(base + r * SK_WROW_S as u32 + co, w.add(off - d + co as usize));
                        }
                    }
                });
                let abase = base + (SK_ROWS * SK_WROW_S) as u32;
                let max_a = (ntok * 40) as u32;
                gm_unroll!(j < 5 => {
                    let idx = t_u + (j * 128) as u32;
                    if idx < max_a {
                        let tok = idx / 40;
                        let rem = idx - tok * 40;
                        let blk = rem / 5;
                        if (tok as usize) < mm && (blk as usize) < nb {
                            let piece = rem - blk * 5;
                            let a_off = blk * 40 + piece * 8;
                            cp_async8(
                                abase + tok * SK_AROW as u32 + a_off,
                                x_act.add(tok as usize * a_stride + c * 320 + a_off as usize),
                            );
                        }
                    }
                });
            }
            cp_async_commit();
        }};
    }

    let mut acc = [[0.0f32; 4]; NT];
    gm_unroll!(st < 8 => {
        if st + 1 < ST {
            issue!(st);
        }
    });
    let r_lo = row0 + wid * 16 + group;
    let d_lo = ((r_lo * row_bytes) & 15) as u32;
    let d_hi = if even_nblk { d_lo } else { (((r_lo + 8) * row_bytes) & 15) as u32 };
    let tig4 = (tig * 4) as u32;
    let wlo_rel = ((wid * 16 + group) * SK_WROW_S) as u32 + d_lo;
    let whi_rel = ((wid * 16 + group + 8) * SK_WROW_S) as u32 + d_hi;
    let mut ci = 0usize;
    while ci < n_my {
        issue!(ci + ST - 1);
        match ST {
            4 => cp_async_wait::<3>(),
            3 => cp_async_wait::<2>(),
            2 => cp_async_wait::<1>(),
            _ => cp_async_wait::<0>(),
        }
        _syncthreads();
        let c = c_begin + ci;
        let nb = if nblk - c * 8 < 8 { nblk - c * 8 } else { 8 };
        let base = sm_s + (urem(ci, ST) * stage) as u32;
        let wlo = base + wlo_rel;
        let whi = base + whi_rel;
        let abase = base + (SK_ROWS * SK_WROW_S) as u32;
        gm_unroll!(blk < 8 => {
            if blk < nb {
                let bo = (blk * 34) as u32;
                let a = if even_nblk && (blk & 1) == 1 {
                    [
                        ld_shared_u32(wlo + bo + 2 + tig4),
                        ld_shared_u32(whi + bo + 2 + tig4),
                        ld_shared_u32(wlo + bo + 18 + tig4),
                        ld_shared_u32(whi + bo + 18 + tig4),
                    ]
                } else {
                    [
                        ld_shared_u32_b2(wlo + bo + 2 + tig4),
                        ld_shared_u32_b2(whi + bo + 2 + tig4),
                        ld_shared_u32_b2(wlo + bo + 18 + tig4),
                        ld_shared_u32_b2(whi + bo + 18 + tig4),
                    ]
                };
                let sw0 = ld_shared_f16_as_f32(wlo + bo);
                let sw1 = ld_shared_f16_as_f32(whi + bo);
                gm_unroll!(nt < NT => {
                    let tb = abase + ((nt * 8 + group) * SK_AROW + blk * 40 + 8 + tig * 4) as u32;
                    let bfr = [ld_shared_u32(tb), ld_shared_u32(tb + 16)];
                    let ts = abase + ((nt * 8 + tig * 2) * SK_AROW + blk * 40) as u32;
                    let sx0 = f32::from_bits(ld_shared_u32(ts));
                    let sx1 = f32::from_bits(ld_shared_u32(ts + SK_AROW as u32));
                    let d = mma_s8(a, bfr);
                    acc[nt][0] += d[0] as f32 * (sw0 * sx0);
                    acc[nt][1] += d[1] as f32 * (sw0 * sx1);
                    acc[nt][2] += d[2] as f32 * (sw1 * sx0);
                    acc[nt][3] += d[3] as f32 * (sw1 * sx1);
                });
            }
        });
        _syncthreads();
        ci += 1;
    }
    cp_async_wait::<0>();

    let dst = if n_splits > 1 { part.add(split * mm * no) } else { y };
    gm_unroll!(nt < NT => {
        let t0 = nt * 8 + tig * 2;
        let v = acc[nt];
        if r_lo < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo) = v[0];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo) = v[1];
            }
        }
        if r_lo + 8 < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo + 8) = v[2];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo + 8) = v[3];
            }
        }
    });
}

macro_rules! glim_sk_kernel {
    ($name:ident, $nt:expr, $st:expr) => {
        /// Split-K small-batch W8A8 GEMM (llama.cpp mmq port); see the section comment above.
        #[cfg(feature = "mma")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            part: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
            n_splits: u32,
        ) {
            let sm_s: u32;
            core::arch::asm!("mov.u32 {0}, glim_sk_smem;", out(reg32) sm_s);
            glim_sk_core::<{ $nt }, { $st }>(y, part, w, x_act, m, n_in, n_out, n_splits, sm_s);
        }
    };
}
// dynamic smem = ST * (64*288 + NT*8*336): t8 stage 21120, t16 stage 23808
// t8_s2 42240, t8_s3 63360, t16_s2 47616 (< 48 KiB -> 2 CTAs/SM on sm_86!), t16_s3 71424
glim_sk_kernel!(glim_sk_t8_s2, 1, 2);
glim_sk_kernel!(glim_sk_t8_s3, 1, 3);
glim_sk_kernel!(glim_sk_t16_s2, 2, 2);
glim_sk_kernel!(glim_sk_t16_s3, 2, 3);

// ---------------------------------------------------------------------------------------------
// 8-block K-chunk (`272 B`, minimal over-fetch!) with 2-stage W + 1-stage A (`glim_sk_t32_s2_a1`):
// dynamic smem = 2 * (64 * 288) + 32 * 336 = 36,864 + 10,752 = 47,616 B (<= 48 KiB -> 2 CTAs/SM
// on sm_86 RTX A5000 AND sm_89 RTX 4090!), while prefetching W one chunk ahead from DRAM and
// loading L2-hot A into the single A buffer each iteration. Eliminates the `B=2, k15` (`m=32`)
// verify cliff across both L2-bound and DRAM-bound shapes.
// ---------------------------------------------------------------------------------------------
#[cfg(feature = "mma")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn glim_sk_a1_core<const NT: usize>(
    y: *mut f32,
    part: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_splits: u32,
    sm_s: u32,
) {
    let ntok = NT * 8;
    let w_stage = SK_ROWS * SK_WROW_S;
    let abase = sm_s + (2 * w_stage) as u32;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let wid = t >> 5;
    let group = lane >> 2;
    let tig = lane & 3;
    let row0 = _block_idx_x() as usize * SK_ROWS;
    let split = _block_idx_y() as usize;
    let nblk = (n_in >> 5) as usize;
    let n_chunks = (nblk + 7) >> 3;
    let per = udiv(n_chunks + n_splits as usize - 1, n_splits as usize);
    let c_begin = split * per;
    let c_end = if c_begin + per < n_chunks { c_begin + per } else { n_chunks };
    let n_my = c_end.saturating_sub(c_begin);
    let row_bytes = nblk * 34;
    let even_nblk = (nblk & 1) == 0;
    let a_stride = nblk * 40;
    let mm = m as usize;
    let no = n_out as usize;
    let t_u = t as u32;

    macro_rules! issue_w {
        ($ci:expr) => {{
            let ci: usize = $ci;
            if ci < n_my {
                let c = c_begin + ci;
                let nb = if nblk - c * 8 < 8 { nblk - c * 8 } else { 8 };
                let base = sm_s + ((ci & 1) * w_stage) as u32;
                let w_end_b = (nb * 34) as u32;
                gm_unroll!(j < 9 => {
                    let idx = t_u + (j * 128) as u32;
                    let r = idx / 18;
                    let col = idx - r * 18;
                    let row = row0 + r as usize;
                    if row < no {
                        let off = row * row_bytes + c * SK_WROW;
                        let d = off & 15;
                        let co = col * 16;
                        if co < d as u32 + w_end_b {
                            cp_async16(base + r * SK_WROW_S as u32 + co, w.add(off - d + co as usize));
                        }
                    }
                });
            }
            cp_async_commit();
        }};
    }

    macro_rules! issue_a {
        ($ci:expr) => {{
            let ci: usize = $ci;
            if ci < n_my {
                let c = c_begin + ci;
                let nb = if nblk - c * 8 < 8 { nblk - c * 8 } else { 8 };
                gm_unroll!(j < 10 => {
                    let idx = t_u + (j * 128) as u32;
                    let tok = idx / 40;
                    let rem = idx - tok * 40;
                    let blk = rem / 5;
                    if (tok as usize) < mm && (blk as usize) < nb {
                        let piece = rem - blk * 5;
                        let a_off = blk * 40 + piece * 8;
                        cp_async8(
                            abase + tok * SK_AROW as u32 + a_off,
                            x_act.add(tok as usize * a_stride + c * 320 + a_off as usize),
                        );
                    }
                });
            }
            cp_async_commit();
        }};
    }

    let mut acc = [[0.0f32; 4]; NT];
    issue_w!(0);
    let r_lo = row0 + wid * 16 + group;
    let d_lo = ((r_lo * row_bytes) & 15) as u32;
    let d_hi = if even_nblk { d_lo } else { (((r_lo + 8) * row_bytes) & 15) as u32 };
    let tig4 = (tig * 4) as u32;
    let wlo_rel = ((wid * 16 + group) * SK_WROW_S) as u32 + d_lo;
    let whi_rel = ((wid * 16 + group + 8) * SK_WROW_S) as u32 + d_hi;
    let mut ci = 0usize;
    while ci < n_my {
        issue_a!(ci);
        issue_w!(ci + 1);
        cp_async_wait::<1>();
        _syncthreads();
        let c = c_begin + ci;
        let nb = if nblk - c * 8 < 8 { nblk - c * 8 } else { 8 };
        let base = sm_s + ((ci & 1) * w_stage) as u32;
        let wlo = base + wlo_rel;
        let whi = base + whi_rel;
        gm_unroll!(blk < 8 => {
            if blk < nb {
                let bo = (blk * 34) as u32;
                let a = if even_nblk && (blk & 1) == 1 {
                    [
                        ld_shared_u32(wlo + bo + 2 + tig4),
                        ld_shared_u32(whi + bo + 2 + tig4),
                        ld_shared_u32(wlo + bo + 18 + tig4),
                        ld_shared_u32(whi + bo + 18 + tig4),
                    ]
                } else {
                    [
                        ld_shared_u32_b2(wlo + bo + 2 + tig4),
                        ld_shared_u32_b2(whi + bo + 2 + tig4),
                        ld_shared_u32_b2(wlo + bo + 18 + tig4),
                        ld_shared_u32_b2(whi + bo + 18 + tig4),
                    ]
                };
                let sw0 = ld_shared_f16_as_f32(wlo + bo);
                let sw1 = ld_shared_f16_as_f32(whi + bo);
                gm_unroll!(nt < NT => {
                    let tb = abase + ((nt * 8 + group) * SK_AROW + blk * 40 + 8 + tig * 4) as u32;
                    let bfr = [ld_shared_u32(tb), ld_shared_u32(tb + 16)];
                    let ts = abase + ((nt * 8 + tig * 2) * SK_AROW + blk * 40) as u32;
                    let sx0 = f32::from_bits(ld_shared_u32(ts));
                    let sx1 = f32::from_bits(ld_shared_u32(ts + SK_AROW as u32));
                    let d = mma_s8(a, bfr);
                    acc[nt][0] += d[0] as f32 * (sw0 * sx0);
                    acc[nt][1] += d[1] as f32 * (sw0 * sx1);
                    acc[nt][2] += d[2] as f32 * (sw1 * sx0);
                    acc[nt][3] += d[3] as f32 * (sw1 * sx1);
                });
            }
        });
        _syncthreads();
        ci += 1;
    }
    cp_async_wait::<0>();

    let dst = if n_splits > 1 { part.add(split * mm * no) } else { y };
    gm_unroll!(nt < NT => {
        let t0 = nt * 8 + tig * 2;
        let v = acc[nt];
        if r_lo < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo) = v[0];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo) = v[1];
            }
        }
        if r_lo + 8 < no {
            if t0 < mm {
                *dst.add(t0 * no + r_lo + 8) = v[2];
            }
            if t0 + 1 < mm {
                *dst.add((t0 + 1) * no + r_lo + 8) = v[3];
            }
        }
    });
}

/// Split-K `m <= 32` W8A8 GEMM with 2-stage W + 1-stage A (`47,616 B` smem -> 2 CTAs/SM on sm_86!).
#[cfg(feature = "mma")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn glim_sk_t32_s2_a1(
    y: *mut f32,
    part: *mut f32,
    w: *const u8,
    x_act: *const u8,
    m: u32,
    n_in: u32,
    n_out: u32,
    n_splits: u32,
) {
    let sm_s: u32;
    core::arch::asm!("mov.u32 {0}, glim_sk_smem;", out(reg32) sm_s);
    glim_sk_a1_core::<4>(y, part, w, x_act, m, n_in, n_out, n_splits, sm_s);
}

/// `y[i] = sum_s part[s * n + i]` for `i < n` (split-K reduction, vectorized `v4` fast path when
/// `n % 4 == 0`). Launch: `grid = ceil(n / 1024)` (for `v4`) or `ceil(n / 256)`, `block = 256`.
#[cfg(feature = "mma")]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn glim_sk_reduce(y: *mut f32, part: *const f32, n: u32, n_splits: u32) {
    let nu = n as usize;
    let ns = n_splits as usize;
    if (nu & 3) == 0 {
        let i4 = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
        let off = i4 * 4;
        if off >= nu {
            return;
        }
        let mut a = [0.0f32; 4];
        let mut s = 0usize;
        while s < ns {
            let v = ld_global_nc_v4_f32(part.add(s * nu + off));
            a[0] += v[0];
            a[1] += v[1];
            a[2] += v[2];
            a[3] += v[3];
            s += 1;
        }
        st_global_v4_f32(y.add(off), a);
        return;
    }
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= nu {
        return;
    }
    let mut a = 0.0f32;
    let mut s = 0usize;
    while s < ns {
        a += *part.add(s * nu + i);
        s += 1;
    }
    *y.add(i) = a;
}

// =============================================================================================
// Coalesced, GQA-packed, multi-row Split-KV FlashAttention for DFlash2 (`head_dim = 128`,
// `group = n_q_heads / n_kv_heads = 4`).
//
// Why: `attn_decode_batched_f32` launches 1 CTA per `(row, q_head)` with thread `t` striding
// across keys (`4096 B` between adjacent threads -> 100% uncoalesced!) and re-reading the entire
// 2048-token F32 KV cache 512x across 16 rows x 32 heads (~5.1 GB DRAM per draft -> 8 ms on
// RTX A5000!). Here each 256-thread CTA (8 warps) handles 8 block rows x all 4 Q heads of one
// KV head (= 32 query vectors sharing one coalesced `v4` K/V load), split across `n_splits` KV
// partitions, cutting DRAM traffic by >30x (to ~0.15 ms for all 5 blocks!).
//
// Launch: `grid = (n_kv_heads * ceil(blk / 8), n_splits, 1)`, `block = (256, 1, 1)`.
// `meta` holds `[kv_n, start_0, ..., start_{blk-1}]` (device-resident for CUDA-graph capture).
// Partials stride is `132` floats (`128` acc + `m` + `l` + `2` pad -> 16-byte aligned).
// =============================================================================================

const DF_ATTN_PART_STRIDE: usize = 132;

#[inline(always)]
unsafe fn ld_global_nc_v4_f32(p: *const f32) -> [f32; 4] {
    let (r0, r1, r2, r3): (f32, f32, f32, f32);
    core::arch::asm!(
        "ld.global.nc.v4.f32 {{{r0},{r1},{r2},{r3}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn st_global_v4_f32(p: *mut f32, v: [f32; 4]) {
    core::arch::asm!(
        "st.global.v4.f32 [{p}], {{{x},{y},{z},{w}}};",
        p = in(reg64) p,
        x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn st_shared_v4_f32(addr: u32, v: [f32; 4]) {
    core::arch::asm!(
        "st.shared.v4.f32 [{a}], {{{x},{y},{z},{w}}};",
        a = in(reg32) addr,
        x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3],
        options(nostack),
    );
}

#[inline(always)]
unsafe fn ld_shared_v4_f32(addr: u32) -> [f32; 4] {
    let (r0, r1, r2, r3): (f32, f32, f32, f32);
    core::arch::asm!(
        "ld.shared.v4.f32 {{{r0},{r1},{r2},{r3}}}, [{a}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
        a = in(reg32) addr,
        options(readonly, nostack),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
unsafe fn ex2_approx(x: f32) -> f32 {
    let y: f32;
    core::arch::asm!("ex2.approx.ftz.f32 {o}, {i};", o = out(reg32) y, i = in(reg32) x, options(pure, nomem, nostack));
    y
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflash_attn_g4_hd128_f32(
    out: *mut f32,
    part: *mut f32,
    q: *const f32,
    k_base_ptr: *const u64,
    v_base_ptr: *const u64,
    meta: *const u32,
    blk: u32,
    n_kv_heads: u32,
    scale: f32,
    n_splits: u32,
) {
    // 16 keys x 128 f32 x 2 (K, V) = 16,384 bytes static smem.
    let sm_k: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 dflash_attn_smem[16384];",
        "mov.u32 {0}, dflash_attn_smem;",
        out(reg32) sm_k,
    );
    let sm_v = sm_k + 8192;

    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let bx = _block_idx_x() as usize;
    let split = _block_idx_y() as usize;
    let nkv = n_kv_heads as usize;
    if nkv == 0 || blk == 0 {
        return;
    }
    let row_tile = bx.checked_div(nkv).unwrap_or(0);
    let kvh = bx.checked_rem(nkv).unwrap_or(0);
    let r = row_tile * 8 + warp;
    let valid_row = r < blk as usize;

    let nq = nkv * 4;
    let kv_stride = nkv * 128;
    let q_row_stride = nq * 128;
    let k_base = (*k_base_ptr) as *const f32;
    let v_base = (*v_base_ptr) as *const f32;
    let kv_n = (*meta) as usize;
    let min_start = (*meta.add(1)) as usize;
    let row_start = if valid_row { (*meta.add(1 + r)) as usize } else { kv_n };

    let ns = if n_splits == 0 { 1 } else { n_splits as usize };
    let eff = kv_n.saturating_sub(min_start);
    let per = eff.checked_add(ns - 1).unwrap_or(eff).checked_div(ns).unwrap_or(0);
    let j_begin = min_start + split * per;
    let j_end = if j_begin + per < kv_n { j_begin + per } else { kv_n };

    let mut qv = [[0.0f32; 4]; 4];
    if valid_row {
        let q_base = r * q_row_stride + kvh * 4 * 128 + lane * 4;
        gm_unroll!(g < 4 => {
            qv[g] = ld_global_nc_v4_f32(q.add(q_base + g * 128));
        });
    }
    let mut acc = [[0.0f32; 4]; 4];
    let mut m = [f32::NEG_INFINITY; 4];
    let mut l = [0.0f32; 4];

    let mut j0 = j_begin;
    while j0 < j_end {
        let tlen = if j_end - j0 < 16 { j_end - j0 } else { 16 };
        gm_unroll!(p < 2 => {
            let bj = warp * 2 + p;
            if bj < tlen {
                let off = (j0 + bj) * kv_stride + kvh * 128 + lane * 4;
                let kv = ld_global_nc_v4_f32(k_base.add(off));
                let vv = ld_global_nc_v4_f32(v_base.add(off));
                let soff = ((bj * 128 + lane * 4) * 4) as u32;
                st_shared_v4_f32(sm_k + soff, kv);
                st_shared_v4_f32(sm_v + soff, vv);
            }
        });
        _syncthreads();
        if valid_row {
            let mut bj = 0usize;
            while bj < tlen {
                let j = j0 + bj;
                if j >= row_start {
                    let soff = ((bj * 128 + lane * 4) * 4) as u32;
                    let kv = ld_shared_v4_f32(sm_k + soff);
                    let vv = ld_shared_v4_f32(sm_v + soff);
                    gm_unroll!(g < 4 => {
                        let dot = qv[g][0] * kv[0] + qv[g][1] * kv[1] + qv[g][2] * kv[2] + qv[g][3] * kv[3];
                        let sc = warp_sum(dot) * scale;
                        let old_m = m[g];
                        let new_m = if sc > old_m { sc } else { old_m };
                        let corr = if old_m == f32::NEG_INFINITY {
                            0.0
                        } else {
                            ex2_approx((old_m - new_m) * core::f32::consts::LOG2_E)
                        };
                        let pw = ex2_approx((sc - new_m) * core::f32::consts::LOG2_E);
                        l[g] = l[g] * corr + pw;
                        m[g] = new_m;
                        acc[g][0] = acc[g][0] * corr + pw * vv[0];
                        acc[g][1] = acc[g][1] * corr + pw * vv[1];
                        acc[g][2] = acc[g][2] * corr + pw * vv[2];
                        acc[g][3] = acc[g][3] * corr + pw * vv[3];
                    });
                }
                bj += 1;
            }
        }
        _syncthreads();
        j0 += 16;
    }

    if valid_row {
        if ns == 1 {
            let o_base = r * q_row_stride + kvh * 4 * 128 + lane * 4;
            gm_unroll!(g < 4 => {
                let inv_l = if l[g] > 0.0 { 1.0 / l[g] } else { 0.0 };
                st_global_v4_f32(
                    out.add(o_base + g * 128),
                    [acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l],
                );
            });
        } else {
            let total_q = blk as usize * nq;
            gm_unroll!(g < 4 => {
                let qidx = r * nq + kvh * 4 + g;
                let p_off = (split * total_q + qidx) * DF_ATTN_PART_STRIDE;
                st_global_v4_f32(part.add(p_off + lane * 4), acc[g]);
                if lane == 0 {
                    *part.add(p_off + 128) = m[g];
                    *part.add(p_off + 129) = l[g];
                }
            });
        }
    }
}

/// Split-KV reduction for [`dflash_attn_g4_hd128_f32`]. `grid = (total_q, 1, 1)`, `block = (32, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflash_attn_reduce_f32(out: *mut f32, part: *const f32, total_q: u32, n_splits: u32) {
    let qidx = _block_idx_x() as usize;
    if qidx >= total_q as usize {
        return;
    }
    let lane = _thread_idx_x() as usize;
    let tq = total_q as usize;
    let ns = n_splits as usize;

    let mut m_max = f32::NEG_INFINITY;
    let mut sp = 0usize;
    while sp < ns {
        let p_off = (sp * tq + qidx) * DF_ATTN_PART_STRIDE;
        let l_sp = *part.add(p_off + 129);
        if l_sp > 0.0 {
            let m_sp = *part.add(p_off + 128);
            if m_sp > m_max {
                m_max = m_sp;
            }
        }
        sp += 1;
    }

    let mut acc = [0.0f32; 4];
    let mut l_tot = 0.0f32;
    sp = 0;
    while sp < ns {
        let p_off = (sp * tq + qidx) * DF_ATTN_PART_STRIDE;
        let l_sp = *part.add(p_off + 129);
        if l_sp > 0.0 {
            let m_sp = *part.add(p_off + 128);
            let w = ex2_approx((m_sp - m_max) * core::f32::consts::LOG2_E);
            l_tot += l_sp * w;
            let pv = ld_global_nc_v4_f32(part.add(p_off + lane * 4));
            acc[0] += pv[0] * w;
            acc[1] += pv[1] * w;
            acc[2] += pv[2] * w;
            acc[3] += pv[3] * w;
        }
        sp += 1;
    }
    let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
    st_global_v4_f32(out.add(qidx * 128 + lane * 4), [acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l]);
}

// =============================================================================================
// Inline warp primitives & fused Glimmer / DFlash2 kernels (standalone PTX, zero `call.uni`).
// =============================================================================================

#[inline(always)]
unsafe fn gm_warp_max_f32(v: f32) -> f32 {
    let mut acc = v;
    let mut off = 16u32;
    while off > 0 {
        let o: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
            o = out(reg32) o,
            a = in(reg32) acc.to_bits(),
            d = in(reg32) off,
        );
        let ov = f32::from_bits(o);
        if ov > acc {
            acc = ov;
        }
        off >>= 1;
    }
    acc
}

#[inline(always)]
unsafe fn gm_warp_sum_i32(v: i32) -> i32 {
    let mut acc = v;
    let mut off = 16u32;
    while off > 0 {
        let o: i32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
            o = out(reg32) o,
            a = in(reg32) acc,
            d = in(reg32) off,
        );
        acc += o;
        off >>= 1;
    }
    acc
}

/// Exact match to `fused_ops::warp_quantize_q8_store`: quantize 32 lane values into a 40-byte
/// `ActQ8` block (`f32 d, i32 sum_q, 32 x i8`).
#[inline(always)]
unsafe fn gm_warp_quantize_q8_store(dst_blk: *mut u8, lane: u32, nv: f32) {
    let av = if nv < 0.0 { -nv } else { nv };
    let amax = gm_warp_max_f32(av);
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let sc = nv * id;
    let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
    if qi > 127 {
        qi = 127;
    } else if qi < -127 {
        qi = -127;
    }
    let sum_q = gm_warp_sum_i32(qi);
    if lane == 0 {
        *(dst_blk as *mut f32) = d;
        *(dst_blk.add(4) as *mut i32) = sum_q;
    }
    *dst_blk.add(8 + lane as usize) = (qi as i8) as u8;
}

#[inline(always)]
unsafe fn gm_rms_scale(sum_sq: f32, n: f32, eps: f32) -> f32 {
    let v = sum_sq / n + eps;
    let sq: f32;
    core::arch::asm!("sqrt.rn.f32 {o}, {i};", o = out(reg32) sq, i = in(reg32) v, options(pure, nomem, nostack));
    1.0 / sq
}

#[inline(always)]
unsafe fn gm_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let e = ex2_approx(-x * core::f32::consts::LOG2_E);
        1.0 / (1.0 + e)
    } else {
        let e = ex2_approx(x * core::f32::consts::LOG2_E);
        e / (1.0 + e)
    }
}

#[inline(always)]
unsafe fn ld_shared_f32(addr: u32) -> f32 {
    let r: f32;
    core::arch::asm!("ld.shared.f32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) addr, options(readonly, nostack));
    r
}

#[inline(always)]
unsafe fn st_shared_f32(addr: u32, v: f32) {
    core::arch::asm!("st.shared.f32 [{a}], {v};", a = in(reg32) addr, v = in(reg32) v, options(nostack));
}

/// Double-buffered `cp.async` 16-row CTA Split-KV FlashAttention (`2` rows/warp when `blk > 8`,
/// halving KV DRAM reads from 2x to 1x vs 8-row CTAs!), pre-scaled `q * scale * log2(e)`,
/// unmasked fast path, and optional fused `ActQ8` output quantization (`out_act` non-null; `out`
/// nullable when `out_act` is non-null to skip writing F32!).
/// Launch: `grid = (n_kv_heads, n_splits, 1)`, `block = (256, 1, 1)` for `blk <= 16`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflash_attn16_g4_hd128_f32(
    out: *mut f32,
    out_act: *mut u8,
    part: *mut f32,
    q: *const f32,
    k_base_ptr: *const u64,
    v_base_ptr: *const u64,
    meta: *const u32,
    blk: u32,
    n_kv_heads: u32,
    scale: f32,
    n_splits: u32,
) {
    // 2 stages x 8 keys x 128 f32 x 2 (K, V) = 16,384 bytes static smem.
    let sm_base: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 dflash_attn16_smem[16384];",
        "mov.u32 {0}, dflash_attn16_smem;",
        out(reg32) sm_base,
    );
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let bx = _block_idx_x() as usize;
    let split = _block_idx_y() as usize;
    let nkv = n_kv_heads as usize;
    let causal = (blk & 0x8000_0000) != 0;
    let blk_u = (blk & 0x7FFF_FFFF) as usize;
    if nkv == 0 || blk_u == 0 {
        return;
    }
    let row_tile = bx.checked_div(nkv).unwrap_or(0);
    let kvh = bx.checked_rem(nkv).unwrap_or(0);
    let two_rows = blk_u > 8;
    let r0 = if two_rows { warp } else { row_tile * 8 + warp };
    let r1 = warp + 8;
    let valid0 = r0 < blk_u;
    let valid1 = two_rows && r1 < blk_u;

    let nq = nkv * 4;
    let kv_stride = nkv * 128;
    let q_row_stride = nq * 128;
    let k_base = (*k_base_ptr) as *const f32;
    let v_base = (*v_base_ptr) as *const f32;
    let kv_n = (*meta) as usize;
    let ctx_len = kv_n.saturating_sub(blk_u);
    let min_start = (*meta.add(1)) as usize;
    let start0 = if valid0 { (*meta.add(1 + r0)) as usize } else { kv_n };
    let start1 = if valid1 { (*meta.add(1 + r1)) as usize } else { kv_n };
    let max_start = if valid1 && start1 > start0 { start1 } else { start0 };
    let end0 = if causal {
        let e = ctx_len + r0 + 1;
        if e < kv_n {
            e
        } else {
            kv_n
        }
    } else {
        kv_n
    };
    let end1 = if causal {
        let e = ctx_len + r1 + 1;
        if e < kv_n {
            e
        } else {
            kv_n
        }
    } else {
        kv_n
    };
    let min_end = if valid1 && end1 < end0 { end1 } else { end0 };

    let ns = if n_splits == 0 { 1 } else { n_splits as usize };
    let eff = kv_n.saturating_sub(min_start);
    let per = eff.checked_add(ns - 1).unwrap_or(eff).checked_div(ns).unwrap_or(0);
    let j_begin = min_start + split * per;
    let j_end = if j_begin + per < kv_n { j_begin + per } else { kv_n };
    let sc_log2 = scale * core::f32::consts::LOG2_E;

    let mut qv0 = [[0.0f32; 4]; 4];
    if valid0 {
        let q_base = r0 * q_row_stride + kvh * 4 * 128 + lane * 4;
        gm_unroll!(g < 4 => {
            let v = ld_global_nc_v4_f32(q.add(q_base + g * 128));
            qv0[g] = [v[0] * sc_log2, v[1] * sc_log2, v[2] * sc_log2, v[3] * sc_log2];
        });
    }
    let mut acc0 = [[0.0f32; 4]; 4];
    let mut m0 = [f32::NEG_INFINITY; 4];
    let mut l0 = [0.0f32; 4];

    let mut qv1 = [[0.0f32; 4]; 4];
    if valid1 {
        let q_base = r1 * q_row_stride + kvh * 4 * 128 + lane * 4;
        gm_unroll!(g < 4 => {
            let v = ld_global_nc_v4_f32(q.add(q_base + g * 128));
            qv1[g] = [v[0] * sc_log2, v[1] * sc_log2, v[2] * sc_log2, v[3] * sc_log2];
        });
    }
    let mut acc1 = [[0.0f32; 4]; 4];
    let mut m1 = [f32::NEG_INFINITY; 4];
    let mut l1 = [0.0f32; 4];

    // Stage layout: 8 keys x 128 f32 = 4096 B K, 4096 B V -> 8192 B per stage.
    let kv_off_lane = kvh * 128 + lane * 4;
    let soff_lane = ((warp * 128 + lane * 4) * 4) as u32;
    let n_tiles = if j_end > j_begin { (j_end - j_begin + 7) >> 3 } else { 0 };

    macro_rules! load_tile {
        ($ti:expr) => {{
            let ti: usize = $ti;
            if ti < n_tiles {
                let j0 = j_begin + ti * 8;
                let st_base = sm_base + ((ti & 1) * 8192) as u32;
                let bj = warp;
                if j0 + bj < j_end {
                    let off = (j0 + bj) * kv_stride + kv_off_lane;
                    #[cfg(feature = "mma")]
                    {
                        cp_async16(st_base + soff_lane, k_base.add(off) as *const u8);
                        cp_async16(st_base + 4096 + soff_lane, v_base.add(off) as *const u8);
                    }
                    #[cfg(not(feature = "mma"))]
                    {
                        st_shared_v4_f32(st_base + soff_lane, ld_global_nc_v4_f32(k_base.add(off)));
                        st_shared_v4_f32(st_base + 4096 + soff_lane, ld_global_nc_v4_f32(v_base.add(off)));
                    }
                }
            }
            #[cfg(feature = "mma")]
            cp_async_commit();
        }};
    }

    macro_rules! update_row {
        ($qv:ident, $acc:ident, $m:ident, $l:ident, $kv:ident, $vv:ident) => {
            gm_unroll!(g < 4 => {
                let dot = $qv[g][0] * $kv[0] + $qv[g][1] * $kv[1] + $qv[g][2] * $kv[2] + $qv[g][3] * $kv[3];
                let sc = warp_sum(dot);
                let old_m = $m[g];
                let new_m = if sc > old_m { sc } else { old_m };
                let corr = ex2_approx(old_m - new_m);
                let pw = ex2_approx(sc - new_m);
                $l[g] = $l[g] * corr + pw;
                $m[g] = new_m;
                $acc[g][0] = $acc[g][0] * corr + pw * $vv[0];
                $acc[g][1] = $acc[g][1] * corr + pw * $vv[1];
                $acc[g][2] = $acc[g][2] * corr + pw * $vv[2];
                $acc[g][3] = $acc[g][3] * corr + pw * $vv[3];
            });
        };
    }

    if n_tiles > 0 {
        load_tile!(0);
    }
    let mut ti = 0usize;
    while ti < n_tiles {
        load_tile!(ti + 1);
        #[cfg(feature = "mma")]
        cp_async_wait::<1>();
        _syncthreads();
        let j0 = j_begin + ti * 8;
        let tlen = if j_end - j0 < 8 { j_end - j0 } else { 8 };
        let st_base = sm_base + ((ti & 1) * 8192) as u32;
        if j0 >= max_start && j0 + tlen <= min_end {
            // Fast unmasked path: every key in this tile is visible to both rows.
            let mut bj = 0usize;
            while bj < tlen {
                let soff = ((bj * 128 + lane * 4) * 4) as u32;
                let kv = ld_shared_v4_f32(st_base + soff);
                let vv = ld_shared_v4_f32(st_base + 4096 + soff);
                if valid0 {
                    update_row!(qv0, acc0, m0, l0, kv, vv);
                }
                if valid1 {
                    update_row!(qv1, acc1, m1, l1, kv, vv);
                }
                bj += 1;
            }
        } else {
            let mut bj = 0usize;
            while bj < tlen {
                let j = j0 + bj;
                let soff = ((bj * 128 + lane * 4) * 4) as u32;
                let kv = ld_shared_v4_f32(st_base + soff);
                let vv = ld_shared_v4_f32(st_base + 4096 + soff);
                if valid0 && j >= start0 && j < end0 {
                    update_row!(qv0, acc0, m0, l0, kv, vv);
                }
                if valid1 && j >= start1 && j < end1 {
                    update_row!(qv1, acc1, m1, l1, kv, vv);
                }
                bj += 1;
            }
        }
        _syncthreads();
        ti += 1;
    }
    #[cfg(feature = "mma")]
    cp_async_wait::<0>();

    let total_q = blk_u * nq;
    let w_sm = sm_base + (warp * 512) as u32;
    macro_rules! emit_row {
        ($valid:ident, $r:ident, $acc:ident, $m:ident, $l:ident) => {
            if $valid {
                if ns == 1 {
                    let o_base = $r * q_row_stride + kvh * 4 * 128 + lane * 4;
                    gm_unroll!(g < 4 => {
                        let inv_l = if $l[g] > 0.0 { 1.0 / $l[g] } else { 0.0 };
                        let ov = [$acc[g][0] * inv_l, $acc[g][1] * inv_l, $acc[g][2] * inv_l, $acc[g][3] * inv_l];
                        if !out.is_null() {
                            st_global_v4_f32(out.add(o_base + g * 128), ov);
                        }
                        if !out_act.is_null() {
                            st_shared_v4_f32(w_sm + (lane * 16) as u32, ov);
                            syncwarp();
                            let qidx = $r * nq + kvh * 4 + g;
                            gm_unroll!(b < 4 => {
                                let val = ld_shared_f32(w_sm + ((b * 32 + lane) * 4) as u32);
                                gm_warp_quantize_q8_store(out_act.add((qidx * 4 + b) * 40), lane as u32, val);
                            });
                        }
                    });
                } else {
                    gm_unroll!(g < 4 => {
                        let qidx = $r * nq + kvh * 4 + g;
                        let p_off = (split * total_q + qidx) * DF_ATTN_PART_STRIDE;
                        st_global_v4_f32(part.add(p_off + lane * 4), $acc[g]);
                        if lane == 0 {
                            *part.add(p_off + 128) = $m[g];
                            *part.add(p_off + 129) = $l[g];
                        }
                    });
                }
            }
        };
    }
    emit_row!(valid0, r0, acc0, m0, l0);
    emit_row!(valid1, r1, acc1, m1, l1);
}

/// Split-KV reduction for [`dflash_attn16_g4_hd128_f32`] with `v4` loads and optional fused `ActQ8`
/// output quantization (`out_act` non-null; `out` nullable when `out_act` is non-null).
/// Launch: `grid = (total_q, 1, 1)`, `block = (32, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflash_attn16_reduce_f32(
    out: *mut f32,
    out_act: *mut u8,
    part: *const f32,
    total_q: u32,
    n_splits: u32,
) {
    let sm: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 dflash_attn16_red_smem[512];",
        "mov.u32 {0}, dflash_attn16_red_smem;",
        out(reg32) sm,
    );
    let qidx = _block_idx_x() as usize;
    if qidx >= total_q as usize {
        return;
    }
    let lane = _thread_idx_x() as usize;
    let tq = total_q as usize;
    let ns = n_splits as usize;

    let mut m_max = f32::NEG_INFINITY;
    let mut sp = 0usize;
    while sp < ns {
        let p_off = (sp * tq + qidx) * DF_ATTN_PART_STRIDE;
        let l_sp = *part.add(p_off + 129);
        if l_sp > 0.0 {
            let m_sp = *part.add(p_off + 128);
            if m_sp > m_max {
                m_max = m_sp;
            }
        }
        sp += 1;
    }

    let mut acc = [0.0f32; 4];
    let mut l_tot = 0.0f32;
    sp = 0;
    while sp < ns {
        let p_off = (sp * tq + qidx) * DF_ATTN_PART_STRIDE;
        let l_sp = *part.add(p_off + 129);
        if l_sp > 0.0 {
            let m_sp = *part.add(p_off + 128);
            // `dflash_attn16_g4_hd128_f32` stores `m` pre-scaled in base-2 (`scale * log2(e)`).
            let w = ex2_approx(m_sp - m_max);
            l_tot += l_sp * w;
            let pv = ld_global_nc_v4_f32(part.add(p_off + lane * 4));
            acc[0] += pv[0] * w;
            acc[1] += pv[1] * w;
            acc[2] += pv[2] * w;
            acc[3] += pv[3] * w;
        }
        sp += 1;
    }
    let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
    let ov = [acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l];
    if !out.is_null() {
        st_global_v4_f32(out.add(qidx * 128 + lane * 4), ov);
    }
    if !out_act.is_null() {
        st_shared_v4_f32(sm + (lane * 16) as u32, ov);
        syncwarp();
        gm_unroll!(b < 4 => {
            let val = ld_shared_f32(sm + ((b * 32 + lane) * 4) as u32);
            gm_warp_quantize_q8_store(out_act.add((qidx * 4 + b) * 40), lane as u32, val);
        });
    }
}

/// Fused Glimmer post-AR norm + residual add + next pre-norm + `ActQ8` quantize:
///   1. `x[row, c] += rms_norm(r[row], post_w, post_eps)[c]`
///   2. If `out_act != null && pre_w != null`: `out_act[row] = quant_q8(rms_norm(x[row], pre_w, pre_eps))`
/// Uses vectorized `v4` loads and single-barrier warp-butterfly reductions (`dim % 32 == 0`).
/// Replaces 3 launches (`rms_norm_inplace` + `add_assign` + `rms_norm_quantize_q8`) and 6 DRAM
/// passes with 1 launch. Launch: `grid = (n_rows, 1, 1)`, `block = (256, 1, 1)`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn glim_post_norm_add_pre_norm_quant_q8(
    out_act: *mut u8,
    x: *mut f32,
    r: *const f32,
    post_w: *const f32,
    post_eps: f32,
    pre_w: *const f32,
    pre_eps: f32,
    n_rows: u32,
    dim: u32,
) {
    let row = _block_idx_x() as usize;
    if row >= n_rows as usize {
        return;
    }
    let sm: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 glim_pnapn_smem[128];",
        "mov.u32 {0}, glim_pnapn_smem;",
        out(reg32) sm,
    );
    let tid = _thread_idx_x() as usize;
    let bd = _block_dim_x() as usize;
    let nw = bd >> 5;
    let wid = tid >> 5;
    let lane = tid & 31;
    let d = dim as usize;
    let d4 = d >> 2;
    let base = row * d;

    // Pass 1: sum of squares of `r[row]` (vectorized v4).
    let mut ss_post = 0.0f32;
    let mut j4 = tid;
    while j4 < d4 {
        let rv = ld_global_nc_v4_f32(r.add(base + j4 * 4));
        ss_post += rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2] + rv[3] * rv[3];
        j4 += bd;
    }
    let ws = warp_sum(ss_post);
    if lane == 0 {
        st_shared_f32(sm + (wid * 4) as u32, ws);
    }
    _syncthreads();
    let tot_post = warp_sum(if lane < nw { ld_shared_f32(sm + (lane * 4) as u32) } else { 0.0 });
    let sc_post = gm_rms_scale(tot_post, dim as f32, post_eps);

    // Pass 2: `x[row] += r[row] * sc_post * post_w`, accumulating `ss_pre` for next norm.
    let mut ss_pre = 0.0f32;
    let mut j4 = tid;
    while j4 < d4 {
        let off = j4 * 4;
        let rv = ld_global_nc_v4_f32(r.add(base + off));
        let pw = ld_global_nc_v4_f32(post_w.add(off));
        let xv = ld_global_nc_v4_f32(x.add(base + off));
        let xn = [
            xv[0] + rv[0] * sc_post * pw[0],
            xv[1] + rv[1] * sc_post * pw[1],
            xv[2] + rv[2] * sc_post * pw[2],
            xv[3] + rv[3] * sc_post * pw[3],
        ];
        st_global_v4_f32(x.add(base + off), xn);
        ss_pre += xn[0] * xn[0] + xn[1] * xn[1] + xn[2] * xn[2] + xn[3] * xn[3];
        j4 += bd;
    }
    if out_act.is_null() || pre_w.is_null() {
        return;
    }
    let ws2 = warp_sum(ss_pre);
    if lane == 0 {
        st_shared_f32(sm + (wid * 4) as u32, ws2);
    }
    _syncthreads();
    let tot_pre = warp_sum(if lane < nw { ld_shared_f32(sm + (lane * 4) as u32) } else { 0.0 });
    let sc_pre = gm_rms_scale(tot_pre, dim as f32, pre_eps);

    // Pass 3: warp-quantize `x[row] * sc_pre * pre_w` into `out_act[row]` (x is hot in L1).
    let n_blk_row = d >> 5;
    let mut blk = wid;
    while blk < n_blk_row {
        let col = blk * 32 + lane;
        let nv = *x.add(base + col) * sc_pre * *pre_w.add(col);
        gm_warp_quantize_q8_store(out_act.add((row * n_blk_row + blk) * 40), lane as u32, nv);
        blk += nw;
    }
}

/// Fused Glimmer attention output gate + `ActQ8` quantize:
///   `out_act[b] = quant_q8(attn[b*32..] * sigmoid(gate[b*32..]))`
/// Replaces `sigmoid_inplace` + `mul_assign` + `quantize_act_q8` (3 launches -> 1 launch) with
/// zero intermediate writes to `gate` or `attn`.
/// Launch: `grid = (ceil(n_blocks / 8), 1, 1)`, `block = (256, 1, 1)`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn glim_attn_gate_quant_q8(
    out_act: *mut u8,
    attn: *const f32,
    gate: *const f32,
    n_blocks: u32,
) {
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let blk = _block_idx_x() as usize * 8 + wid;
    if blk >= n_blocks as usize {
        return;
    }
    let idx = blk * 32 + lane;
    let a = *attn.add(idx);
    let g = *gate.add(idx);
    let v = a * gm_sigmoid(g);
    gm_warp_quantize_q8_store(out_act.add(blk * 40), lane as u32, v);
}

/// Fused QKV(G) split + per-head QK RMSNorm + RoPE (`head_dim == 128`).
/// Replaces `split4_rows` (or `split3_rows`) + `q_norm` + `k_norm` + `rope(q)` + `rope(k)`
/// (5 launches -> 1 launch on SWA/DFlash2, 3 launches -> 1 launch on global layers).
/// - `gate_out`: non-null = 4-way Glimmer `[q, k, v, gate]`; null = 3-way DFlash2 `[q, k, v]`.
/// - `rope_mode`: `0` = none, `1` = interleaved (`(2k, 2k+1)`), `2` = NEOX (`(k, k+64)`).
/// Launch: `grid = (m * total_heads, 1, 1)`, `block = (128, 1, 1)`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn glim_qkvg_split_norm_rope(
    q_out: *mut f32,
    k_out: *mut f32,
    v_out: *mut f32,
    gate_out: *mut f32,
    qkvg: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    cos: *const f32,
    sin: *const f32,
    eps: f32,
    m: u32,
    nq: u32,
    nkv: u32,
    rope_mode: u32,
) {
    let sm: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 glim_qkvg_smem[512];",
        "mov.u32 {0}, glim_qkvg_smem;",
        out(reg32) sm,
    );
    let has_gate = !gate_out.is_null();
    let total_heads = (nq + 2 * nkv + if has_gate { nq } else { 0 }) as usize;
    let bx = _block_idx_x() as usize;
    if total_heads == 0 || bx >= m as usize * total_heads {
        return;
    }
    let tok = bx.checked_div(total_heads).unwrap_or(0);
    let hidx = bx.checked_rem(total_heads).unwrap_or(0);
    let t = _thread_idx_x() as usize; // 0..128
    let wid = t >> 5;
    let lane = t & 31;
    let row_stride = total_heads * 128;
    let nq_u = nq as usize;
    let nkv_u = nkv as usize;

    let src_val = *qkvg.add(tok * row_stride + hidx * 128 + t);
    if hidx < nq_u + nkv_u {
        // Q head (`hidx < nq`) or K head (`nq <= hidx < nq + nkv`): RMSNorm + optional RoPE.
        let is_q = hidx < nq_u;
        let ws = warp_sum(src_val * src_val);
        if lane == 0 {
            st_shared_f32(sm + (wid * 4) as u32, ws);
        }
        _syncthreads();
        let tot = warp_sum(if lane < 4 { ld_shared_f32(sm + (lane * 4) as u32) } else { 0.0 });
        let sc = gm_rms_scale(tot, 128.0, eps);
        let nw = if is_q { *q_norm.add(t) } else { *k_norm.add(t) };
        let mut nv = src_val * sc * nw;
        if rope_mode == 1 {
            // Interleaved RoPE: pair `(2*kk, 2*kk+1)` inside same warp via butterfly xor 1.
            let partner_bits: u32;
            core::arch::asm!(
                "shfl.sync.bfly.b32 {o}, {a}, 1, 0x1f, 0xffffffff;",
                o = out(reg32) partner_bits,
                a = in(reg32) nv.to_bits(),
            );
            let partner = f32::from_bits(partner_bits);
            let kk = t >> 1;
            let c = *cos.add(tok * 64 + kk);
            let s = *sin.add(tok * 64 + kk);
            nv = if (t & 1) == 0 { nv * c - partner * s } else { partner * s + nv * c };
        } else if rope_mode == 2 {
            // NEOX RoPE: pair `(kk, kk + 64)` across warps via 512 B static smem.
            _syncthreads();
            st_shared_f32(sm + (t * 4) as u32, nv);
            _syncthreads();
            let kk = t & 63;
            let a = ld_shared_f32(sm + (kk * 4) as u32);
            let b = ld_shared_f32(sm + ((kk + 64) * 4) as u32);
            let c = *cos.add(tok * 64 + kk);
            let s = *sin.add(tok * 64 + kk);
            nv = if t < 64 { a * c - b * s } else { a * s + b * c };
        }
        if is_q {
            *q_out.add(tok * nq_u * 128 + hidx * 128 + t) = nv;
        } else {
            *k_out.add(tok * nkv_u * 128 + (hidx - nq_u) * 128 + t) = nv;
        }
    } else if hidx < nq_u + 2 * nkv_u {
        *v_out.add(tok * nkv_u * 128 + (hidx - nq_u - nkv_u) * 128 + t) = src_val;
    } else {
        *gate_out.add(tok * nq_u * 128 + (hidx - nq_u - 2 * nkv_u) * 128 + t) = src_val;
    }
}

/// Fused DFlash2 input conv (`side = 0`) + `ActQ8` quantize (`hidden % 32 == 0`).
/// Replaces `dflash2_conv(side=0)` + `quantize_act_q8` (2 launches -> 1 launch, skips F32 store
/// when `y_opt` is null!). Launch: `grid = (ceil(n_tokens * (hidden / 32) / 8), 1, 1)`, `block = 256`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflash2_conv_quant_q8(
    out_act: *mut u8,
    y_opt: *mut f32,
    x: *const f32,
    dynamic: *const f32,
    base: *const f32,
    n_tokens: u32,
    hidden: u32,
    block: u32,
    kernel: u32,
    group: u32,
) {
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let n_blk_row = (hidden >> 5) as usize;
    let gblk = _block_idx_x() as usize * 8 + wid;
    if n_blk_row == 0 || gblk >= n_tokens as usize * n_blk_row {
        return;
    }
    let t = gblk.checked_div(n_blk_row).unwrap_or(0) as u32;
    let blk_in_row = gblk.checked_rem(n_blk_row).unwrap_or(0);
    let c = (blk_in_row * 32 + lane) as u32;
    let bt = if block > 0 { t % block } else { 0 };
    let n_groups = hidden.checked_div(group).unwrap_or(1);
    let g = c.checked_div(group).unwrap_or(0);
    let dyn_row = dynamic.add((t * 2 * kernel * n_groups) as usize);
    let mut acc = 0.0f32;
    let mut tap = 0u32;
    while tap < kernel && tap <= bt {
        let w = *dyn_row.add((tap * n_groups + g) as usize) + *base.add((tap * hidden + c) as usize);
        acc += w * *x.add(((t - tap) * hidden + c) as usize);
        tap += 1;
    }
    if !y_opt.is_null() {
        *y_opt.add((t * hidden + c) as usize) = acc;
    }
    gm_warp_quantize_q8_store(out_act.add(gblk * 40), lane as u32, acc);
}

/// Fused DFlash2 output conv (`side = 1`) + residual add (`x += conv`) + next `RMSNorm` + `ActQ8`
/// quantize (and optional F32 `norm_out`). Replaces 3 launches (`dflash2_conv(side=1)` +
/// `add_assign` + `rms_norm_quantize_q8`) with 1 launch using single-barrier warp reduction.
/// Launch: `grid = (n_tokens, 1, 1)`, `block = (256, 1, 1)`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflash2_conv_add_rms_norm_quant_q8(
    out_act: *mut u8,
    norm_out: *mut f32,
    x: *mut f32,
    o: *const f32,
    dynamic: *const f32,
    base: *const f32,
    norm_w: *const f32,
    eps: f32,
    n_tokens: u32,
    hidden: u32,
    block: u32,
    kernel: u32,
    group: u32,
) {
    let t = _block_idx_x() as u32;
    if t >= n_tokens {
        return;
    }
    let sm: u32;
    core::arch::asm!(
        ".shared .align 16 .b8 dflash_carnq_smem[32];",
        "mov.u32 {0}, dflash_carnq_smem;",
        out(reg32) sm,
    );
    let tid = _thread_idx_x() as usize;
    let wid = tid >> 5;
    let lane = tid & 31;
    let bt = if block > 0 { t % block } else { 0 };
    let n_groups = hidden.checked_div(group).unwrap_or(1);
    let dyn_row = dynamic.add((t * 2 * kernel * n_groups + kernel * n_groups) as usize);
    let base_side = base.add((kernel * hidden) as usize);
    let row_base = (t * hidden) as usize;

    let mut ss = 0.0f32;
    if group >= 4 && (group & (group - 1)) == 0 {
        // Fast vectorized `v4` path for power-of-2 `group >= 4` (e.g. DFlash2 `group = 16`):
        // all 4 channels `c4*4 .. c4*4+4` share the same group `g = (c4 * 4) >> gshift` (0 divs!).
        let gshift = group.trailing_zeros();
        let d4 = (hidden >> 2) as usize;
        let h_u = hidden as usize;
        let mut c4 = tid;
        while c4 < d4 {
            let c = c4 * 4;
            let g = (c as u32 >> gshift) as usize;
            let mut cv = [0.0f32; 4];
            let mut tap = 0u32;
            while tap < kernel && tap <= bt {
                let dw = *dyn_row.add(tap as usize * n_groups as usize + g);
                let bw = ld_global_nc_v4_f32(base_side.add(tap as usize * h_u + c));
                let ov = ld_global_nc_v4_f32(o.add((t - tap) as usize * h_u + c));
                cv[0] += (dw + bw[0]) * ov[0];
                cv[1] += (dw + bw[1]) * ov[1];
                cv[2] += (dw + bw[2]) * ov[2];
                cv[3] += (dw + bw[3]) * ov[3];
                tap += 1;
            }
            let xv = ld_global_nc_v4_f32(x.add(row_base + c));
            let xn = [xv[0] + cv[0], xv[1] + cv[1], xv[2] + cv[2], xv[3] + cv[3]];
            st_global_v4_f32(x.add(row_base + c), xn);
            ss += xn[0] * xn[0] + xn[1] * xn[1] + xn[2] * xn[2] + xn[3] * xn[3];
            c4 += 256;
        }
    } else {
        let mut c = tid as u32;
        while c < hidden {
            let g = c.checked_div(group).unwrap_or(0);
            let mut cv = 0.0f32;
            let mut tap = 0u32;
            while tap < kernel && tap <= bt {
                let w = *dyn_row.add((tap * n_groups + g) as usize) + *base_side.add((tap * hidden + c) as usize);
                cv += w * *o.add(((t - tap) * hidden + c) as usize);
                tap += 1;
            }
            let idx = row_base + c as usize;
            let xn = *x.add(idx) + cv;
            *x.add(idx) = xn;
            ss += xn * xn;
            c += 256;
        }
    }
    let ws = warp_sum(ss);
    if lane == 0 {
        st_shared_f32(sm + (wid * 4) as u32, ws);
    }
    _syncthreads();
    let tot = warp_sum(if lane < 8 { ld_shared_f32(sm + (lane * 4) as u32) } else { 0.0 });
    let sc = gm_rms_scale(tot, hidden as f32, eps);

    let n_blk_row = (hidden >> 5) as usize;
    let mut blk = wid;
    while blk < n_blk_row {
        let col = blk * 32 + lane;
        let nv = *x.add(row_base + col) * sc * *norm_w.add(col);
        if !norm_out.is_null() {
            *norm_out.add(row_base + col) = nv;
        }
        if !out_act.is_null() {
            gm_warp_quantize_q8_store(out_act.add((t as usize * n_blk_row + blk) * 40), lane as u32, nv);
        }
        blk += 8;
    }
}
