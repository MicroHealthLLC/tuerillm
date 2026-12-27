//! Coalesced `Q8_0` GEMV for `1 <= m <= 8` activation rows (decode, batched decode, speculative
//! verify): `y[r, o] = sum_k x[r, k] * W[o, k]` with `W` in GGUF `Q8_0` and `x` in `ActQ8`.
//!
//! Why: a `Q8_0` block is 34 bytes (f16 scale + 32 int8), so the classic dp4a GEMV reads its
//! quants as pairs of 2-byte loads at a 34-byte stride and tops out near 40% of DRAM bandwidth
//! (measured 403 GB/s on a 1008 GB/s RTX 4090 for the 713 MB Gemma LM head). The format itself
//! is fine: when `n_in % 256 == 0` every row starts 16-byte aligned (`nblk * 34` is a multiple of
//! 272) and 32 blocks are exactly 1088 bytes = 68 `uint4`. So each warp streams its row in
//! 32-block chunks with perfectly coalesced 16-byte loads into its own shared-memory slice and
//! computes from there (shared memory has no coalescing rules, only 2-byte alignment for the
//! quants). One weight read serves all `m` activation rows, so `m = 2..8` costs about as much
//! as `m = 1` instead of 3-10x (what speculative verify and small-batch decode need).
//!
//! Launch: `block = (256, 1, 1)` (8 warps, one output row each), `grid = (ceil(n_out / 8), 1, 1)`.
//! `x_act` is `[m][n_in / 32]` `ActQ8` blocks (40 B: f32 scale, i32 sum, 32 int8); `y` is
//! `[m][n_out]`. Preconditions (checked by the host): `n_in % 32 == 0`, `w` 16-byte aligned,
//! `m <= M`. When `n_in % 256 != 0` rows start at a 2-byte offset; the warp loads from the
//! 16-byte boundary below (reading at most 15 bytes past the last row) and skips the offset.

// `gv_unroll!` emits constant-index arms that are dead for small `M` (guarded by `if r < M`).
#![allow(unconditional_panic)]

use core::arch::nvptx::*;

const CHUNK_BLOCKS: usize = 32;
const CHUNK_BYTES: usize = CHUNK_BLOCKS * 34; // 1088 = 68 * 16
/// Per-warp smem slice: one chunk plus up to 14 bytes of row-start misalignment, rounded to 16.
const SLICE_BYTES: usize = 1104;
const WARPS: usize = 8;

/// Expand `$body` for the constant indices `0..8` that are `< $lim`.
macro_rules! gv_unroll {
    ($i:ident < $lim:expr => $body:block) => {
        gv_unroll!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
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
unsafe fn ld_global_nc_v2(p: *const u8) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    core::arch::asm!(
        "ld.global.nc.v2.b32 {{{r0},{r1}}}, [{p}];",
        r0 = out(reg32) r0, r1 = out(reg32) r1,
        p = in(reg64) p,
        options(readonly, nostack),
    );
    [r0, r1]
}

#[inline(always)]
unsafe fn ld_global_nc_f32(p: *const u8) -> f32 {
    let r: u32;
    core::arch::asm!("ld.global.nc.b32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(readonly, nostack));
    f32::from_bits(r)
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
unsafe fn gemv_q8_0_v4_body<const M: usize>(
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
    let row = _block_idx_x() as usize * WARPS + warp;
    if row >= n_out as usize {
        return; // whole warp
    }
    let m = (m as usize).min(M);
    let nblk = (n_in >> 5) as usize;
    // Row starts are 2-byte aligned (`34 * nblk` is even); load from the 16-byte boundary below
    // and skip `delta` bytes in smem. `1088 % 16 == 0`, so `delta` is the same for every chunk.
    let row_off = row * nblk * 34;
    let delta = row_off & 15;
    let wrow = w.add(row_off - delta);
    let sbase = smem + (warp * SLICE_BYTES) as u32;
    let mut acc = [0.0f32; M];

    let mut c0 = 0usize;
    while c0 < nblk {
        let nb = if nblk - c0 < CHUNK_BLOCKS { nblk - c0 } else { CHUNK_BLOCKS };
        let nvec = (delta + nb * 34).div_ceil(16); // <= 69 (may read <= 15 B past the row)
        let src = wrow.add(c0 * 34);
        // 68 vectors per full chunk: lanes 0..31, 32..63, then lanes 0..3 take 64..67.
        let v0 = lane;
        let v1 = lane + 32;
        let v2 = lane + 64;
        let a = if v0 < nvec { ld_global_nc_v4(src.add(v0 * 16)) } else { [0; 4] };
        let b = if v1 < nvec { ld_global_nc_v4(src.add(v1 * 16)) } else { [0; 4] };
        let c = if v2 < nvec { ld_global_nc_v4(src.add(v2 * 16)) } else { [0; 4] };
        syncwarp(); // previous chunk's smem reads are done
        if v0 < nvec {
            st_shared_v4(sbase + (v0 * 16) as u32, a);
        }
        if v1 < nvec {
            st_shared_v4(sbase + (v1 * 16) as u32, b);
        }
        if v2 < nvec {
            st_shared_v4(sbase + (v2 * 16) as u32, c);
        }
        syncwarp();
        if lane < nb {
            let sp = sbase + (delta + lane * 34) as u32;
            let dw = ld_shared_f16_as_f32(sp);
            let mut q = [0u32; 8];
            gv_unroll!(j < 8 => {
                q[j] = ld_shared_u32_b2(sp + 2 + (j as u32) * 4);
            });
            let blk = c0 + lane;
            gv_unroll!(r < M => {
                if r < m {
                    let xa = x_act.add((r * nblk + blk) * 40);
                    let dx = ld_global_nc_f32(xa);
                    let x01 = ld_global_nc_v2(xa.add(8));
                    let x23 = ld_global_nc_v2(xa.add(16));
                    let x45 = ld_global_nc_v2(xa.add(24));
                    let x67 = ld_global_nc_v2(xa.add(32));
                    let mut s = dp4a(q[0], x01[0], 0);
                    s = dp4a(q[1], x01[1], s);
                    s = dp4a(q[2], x23[0], s);
                    s = dp4a(q[3], x23[1], s);
                    s = dp4a(q[4], x45[0], s);
                    s = dp4a(q[5], x45[1], s);
                    s = dp4a(q[6], x67[0], s);
                    s = dp4a(q[7], x67[1], s);
                    acc[r] += dw * dx * (s as f32);
                }
            });
        }
        c0 += nb;
    }
    gv_unroll!(r < M => {
        if r < m {
            let t = warp_sum(acc[r]);
            if lane == 0 {
                *y.add(r * n_out as usize + row) = t;
            }
        }
    });
}

macro_rules! gv_entry {
    ($name:ident, $smem:ident, $m:literal) => {
        /// Coalesced `Q8_0` x `ActQ8` GEMV for up to
        #[doc = concat!(stringify!($m), " activation rows (see module docs).")]
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            y: *mut f32,
            w: *const u8,
            x_act: *const u8,
            m: u32,
            n_in: u32,
            n_out: u32,
        ) {
            let s: u32;
            core::arch::asm!(
                concat!(".shared .align 16 .b8 ", stringify!($smem), "[8832];"),
                concat!("mov.u32 {0}, ", stringify!($smem), ";"),
                out(reg32) s,
            );
            gemv_q8_0_v4_body::<$m>(s, y, w, x_act, m, n_in, n_out);
        }
    };
}

gv_entry!(gemv_q8_0_v4_m1, gv_smem_m1, 1);
gv_entry!(gemv_q8_0_v4_m2, gv_smem_m2, 2);
gv_entry!(gemv_q8_0_v4_m4, gv_smem_m4, 4);
gv_entry!(gemv_q8_0_v4_m8, gv_smem_m8, 8);
