//! TueriLLM GPU kernels, written in Rust and compiled to PTX for `nvptx64-nvidia-cuda`.
//!
//! This crate has two faces:
//!   * Built for **`nvptx64`** it is `#![no_std]` and exposes `extern "ptx-kernel"`
//!     entry points; `cargo build --target nvptx64-nvidia-cuda -Zbuild-std=core` emits
//!     one `.ptx` the host JIT-loads (see `tllm-cuda`). `build-ptx.sh` drives this.
//!   * Built for the **host** it is an ordinary `std` lib exposing only [`math`], so the
//!     per-element numerics are unit-tested against `tllm_core::ops` on the CPU — the
//!     correctness gate for machines (like CI and the dev box) that have no GPU.
//!
//! Milestone 1, steps 1–2 (docs/ROADMAP.md): the toolchain and the common pointwise /
//! norm / dequant ops. GEMV/GEMM and attention land next; they reuse [`math`] for their
//! in-register dequant so the same golden tests cover them.
#![cfg_attr(target_arch = "nvptx64", no_std)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx, asm_experimental_arch))]

pub mod math;

// ----------------------------------------------------------------------------
// Host face: nothing but `math` (tested in tests/golden.rs). Everything below is
// GPU-only so the host build stays stable-friendly and dependency-light.
// ----------------------------------------------------------------------------

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use crate::math;
    use core::arch::nvptx::*;

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        // No unwinding on device; trap the thread.
        unsafe { trap() }
    }

    /// Global thread id along x (grid is launched 1-D).
    #[inline(always)]
    unsafe fn gid() -> u32 {
        _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32
    }

    /// Pointer to this block's static shared-memory scratch (generic address space).
    /// 8192 bytes = 2048 f32 — the register-blocked GEMM's two 64×16 staging tiles, and
    /// a superset of the 16×16 tiled GEMM's needs. Call once per kernel: the inline asm
    /// declares the `.shared` buffer in the kernel body, so a second inlined call would
    /// redeclare the symbol (a PTX error).
    #[inline(always)]
    unsafe fn smem_f32() -> *mut f32 {
        let p: u64;
        core::arch::asm!(
            ".shared .align 8 .b8 tllm_smem[8192];",
            "cvta.shared.u64 {0}, tllm_smem;",
            out(reg64) p,
        );
        p as *mut f32
    }

    /// Sum `v` across the 32 lanes of a warp; every lane returns the total (butterfly shuffle,
    /// sm_70+). The f32 bits ride a `b32` shuffle. All 32 lanes must call this converged.
    #[inline(always)]
    unsafe fn warp_sum_f32(v: f32) -> f32 {
        let mut acc = v;
        let mut off = 16u32;
        while off > 0 {
            let other_bits: u32;
            core::arch::asm!(
                "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
                o = out(reg32) other_bits,
                a = in(reg32) acc.to_bits(),
                d = in(reg32) off,
            );
            acc += f32::from_bits(other_bits);
            off >>= 1;
        }
        acc
    }

    /// Tile edge for [`gemm_bf16_f32_tiled`]; launch with a 16×16 block.
    const GEMM_TILE: u32 = 16;

    /// Shared-memory tiled `y[m,n_out] = x[m,n_in] · Wᵀ` with BF16 weights
    /// (`w` is `[n_out, n_in]` row-major, 2 bytes/elem). Launch: block = (16,16,1),
    /// grid = (ceil(n_out/16), ceil(m/16), 1). Each thread computes one output; each
    /// 16×16 tile reuses every loaded value 16× from shared memory and loads coalesced,
    /// versus the one-thread-per-output scalar path in [`gemm_bf16_f32`].
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_bf16_f32_tiled(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let t = GEMM_TILE;
        let tx = _thread_idx_x() as u32;
        let ty = _thread_idx_y() as u32;
        let col = _block_idx_x() as u32 * t + tx; // output column (0..n_out)
        let row = _block_idx_y() as u32 * t + ty; // output row (0..m)

        let a_tile = smem_f32(); // As[ty*t + k_local] = x[row][k0+k_local]
        let b_tile = a_tile.add((t * t) as usize); // Bs[k_local*t + tx] = W[col][k0+k_local]

        let mut acc = 0.0f32;
        let n_tiles = (n_in + t - 1) / t;
        let mut kt = 0u32;
        while kt < n_tiles {
            let k0 = kt * t;
            // Stage one A element (x[row][k0+tx]) and one B element (W[col][k0+ty]).
            let a_k = k0 + tx;
            *a_tile.add((ty * t + tx) as usize) =
                if row < m && a_k < n_in { *x.add((row * n_in + a_k) as usize) } else { 0.0 };
            let b_k = k0 + ty;
            *b_tile.add((ty * t + tx) as usize) = if col < n_out && b_k < n_in {
                let off = ((col * n_in + b_k) as usize) * 2;
                math::bf16_bits_to_f32(*w.add(off) as u16 | ((*w.add(off + 1) as u16) << 8))
            } else {
                0.0
            };
            _syncthreads();
            let mut kk = 0u32;
            while kk < t {
                acc += *a_tile.add((ty * t + kk) as usize) * *b_tile.add((kk * t + tx) as usize);
                kk += 1;
            }
            _syncthreads();
            kt += 1;
        }
        if row < m && col < n_out {
            *y.add((row * n_out + col) as usize) = acc;
        }
    }

    // --- Register-blocked GEMM (the fast path) ----------------------------------------
    //
    // `y[m,n_out] = x[m,n_in] · Wᵀ`. A 64×64 output tile per block; a 16×16 thread grid
    // where each thread owns a 4×4 micro-tile held in registers. Per K-step the block
    // stages a 64×16 slab of x and a 16×64 slab of (dequantized) W into shared memory,
    // then each thread does 4×4×16 MACs out of shared — so every value loaded from
    // global memory feeds many FMAs (high arithmetic intensity), unlike the scalar and
    // 16×16-tiled paths. Launch: block = (16,16,1), grid = (ceil(n_out/64), ceil(m/64)).
    const RB_BM: u32 = 64;
    const RB_BN: u32 = 64;
    const RB_BK: u32 = 16;
    const RB_TM: u32 = 4;
    const RB_TN: u32 = 4;

    /// Shared-memory staging + micro-tile accumulation common to every register-blocked
    /// GEMM; `load_b(sb, tid, k0, block_col)` fills the 16×64 weight slab (its dequant is
    /// the only thing that differs by weight format). Returns nothing; writes `y`.
    #[inline(always)]
    unsafe fn gemm_reg_core(
        y: *mut f32,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
        load_b: impl Fn(*mut f32, u32, u32, u32),
    ) {
        let tx = _thread_idx_x() as u32;
        let ty = _thread_idx_y() as u32;
        let tid = ty * 16 + tx;
        let block_row = _block_idx_y() as u32 * RB_BM;
        let block_col = _block_idx_x() as u32 * RB_BN;

        let sa = smem_f32(); // As[r*RB_BK + kk], 64×16
        let sb = sa.add((RB_BM * RB_BK) as usize); // Bs[kk*RB_BN + c], 16×64

        let mut acc = [[0.0f32; RB_TN as usize]; RB_TM as usize];
        let n_tiles = (n_in + RB_BK - 1) / RB_BK;
        let mut kt = 0u32;
        while kt < n_tiles {
            let k0 = kt * RB_BK;
            // Stage x: 64×16 = 1024 elems over 256 threads, 4 each.
            let mut i = 0u32;
            while i < 4 {
                let idx = tid + i * 256;
                let r = idx / RB_BK;
                let kk = idx % RB_BK;
                let gr = block_row + r;
                let gk = k0 + kk;
                *sa.add(idx as usize) = if gr < m && gk < n_in { *x.add((gr * n_in + gk) as usize) } else { 0.0 };
                i += 1;
            }
            // Stage W (format-specific dequant).
            load_b(sb, tid, k0, block_col);
            _syncthreads();
            // Accumulate the 4×4 micro-tile from shared.
            let mut kk = 0u32;
            while kk < RB_BK {
                let mut areg = [0.0f32; RB_TM as usize];
                let mut breg = [0.0f32; RB_TN as usize];
                let mut ii = 0u32;
                while ii < RB_TM {
                    areg[ii as usize] = *sa.add(((ty * RB_TM + ii) * RB_BK + kk) as usize);
                    ii += 1;
                }
                let mut jj = 0u32;
                while jj < RB_TN {
                    breg[jj as usize] = *sb.add((kk * RB_BN + tx * RB_TN + jj) as usize);
                    jj += 1;
                }
                let mut ii = 0u32;
                while ii < RB_TM {
                    let mut jj = 0u32;
                    while jj < RB_TN {
                        acc[ii as usize][jj as usize] += areg[ii as usize] * breg[jj as usize];
                        jj += 1;
                    }
                    ii += 1;
                }
                kk += 1;
            }
            _syncthreads();
            kt += 1;
        }
        let mut ii = 0u32;
        while ii < RB_TM {
            let gr = block_row + ty * RB_TM + ii;
            if gr < m {
                let mut jj = 0u32;
                while jj < RB_TN {
                    let gc = block_col + tx * RB_TN + jj;
                    if gc < n_out {
                        *y.add((gr * n_out + gc) as usize) = acc[ii as usize][jj as usize];
                    }
                    jj += 1;
                }
            }
            ii += 1;
        }
    }

    /// Register-blocked BF16 GEMM (`w` = `[n_out, n_in]` row-major, 2 bytes/elem).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_bf16_f32_reg(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        gemm_reg_core(y, x, m, n_in, n_out, |sb, tid, k0, block_col| {
            let mut i = 0u32;
            while i < 4 {
                let idx = tid + i * 256;
                let kk = idx / RB_BN;
                let c = idx % RB_BN;
                let gc = block_col + c;
                let gk = k0 + kk;
                *sb.add(idx as usize) = if gc < n_out && gk < n_in {
                    let off = ((gc * n_in + gk) as usize) * 2;
                    math::bf16_bits_to_f32(*w.add(off) as u16 | ((*w.add(off + 1) as u16) << 8))
                } else {
                    0.0
                };
                i += 1;
            }
        })
    }

    /// Register-blocked Q8_0 GEMM (`w` = `[n_out, n_in]`, row stride `(n_in/32)*34` bytes;
    /// each 32-value block is an f16 scale then 32 i8 quants). The scale is re-read per
    /// element (L1 absorbs it), keeping the dequant branch-free in the staging loop.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_q8_0_f32_reg(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let row_bytes = (n_in as usize / 32) * 34;
        gemm_reg_core(y, x, m, n_in, n_out, |sb, tid, k0, block_col| {
            let mut i = 0u32;
            while i < 4 {
                let idx = tid + i * 256;
                let kk = idx / RB_BN;
                let c = idx % RB_BN;
                let gc = block_col + c;
                let gk = k0 + kk;
                *sb.add(idx as usize) = if gc < n_out && gk < n_in {
                    let base = gc as usize * row_bytes + (gk as usize / 32) * 34;
                    let scale = math::f16_to_f32(*w.add(base), *w.add(base + 1));
                    let q = *w.add(base + 2 + (gk as usize % 32)) as i8 as f32;
                    scale * q
                } else {
                    0.0
                };
                i += 1;
            }
        })
    }

    // --- Tensor-core GEMM (mma.sync, sm_80+) ------------------------------------------
    //
    // `y[m,n_out] = x[m,n_in] · Wᵀ` on the bf16 tensor cores. One warp owns one 16×8
    // output tile and walks K in steps of 16, issuing `mma.sync.m16n8k16.f32.bf16.bf16`
    // per step with the 16×8 f32 accumulator live in registers. Activations `x` arrive
    // f32 and are rounded to bf16 (RNE) per element; `W` is already bf16 and stored
    // `[n_out,n_in]` row-major — which *is* the column-major B operand mma wants, so no
    // transpose. Turing (sm_75) has no bf16 tensor core, so this ships only in the sm_80
    // PTX; the host loads that artifact on Ampere+ (see `tllm-cuda::ptx`).

    /// One `m16n8k16` bf16 tensor-core multiply-accumulate. `a` packs 8 bf16 (2 per u32),
    /// `b` packs 4 bf16; `c` is the per-lane 16×8 f32 accumulator as raw bits (4 lanes'
    /// worth). nvptx inline asm has no f32 register class, so the `.f32` mma operands live
    /// in a `{ }`-scoped block (scoping lets loop-unrolled copies coexist without
    /// redeclaring the temporaries) bridged to the `reg32` carriers by `mov.b32`.
    #[cfg(feature = "mma")]
    #[inline(always)]
    unsafe fn mma_m16n8k16_bf16(c: &mut [u32; 4], a: [u32; 4], b: [u32; 2]) {
        core::arch::asm!(
            "{{",
            ".reg .f32 cf0,cf1,cf2,cf3;",
            "mov.b32 cf0, {c0};",
            "mov.b32 cf1, {c1};",
            "mov.b32 cf2, {c2};",
            "mov.b32 cf3, {c3};",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{cf0,cf1,cf2,cf3}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{cf0,cf1,cf2,cf3}};",
            "mov.b32 {c0}, cf0;",
            "mov.b32 {c1}, cf1;",
            "mov.b32 {c2}, cf2;",
            "mov.b32 {c3}, cf3;",
            "}}",
            c0 = inout(reg32) c[0], c1 = inout(reg32) c[1],
            c2 = inout(reg32) c[2], c3 = inout(reg32) c[3],
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1],
        );
    }

    /// Register-blocked tensor-core BF16 GEMM. Launch: block = (32,1,1) (one warp),
    /// grid = (ceil(n_out/8), ceil(m/16), 1). sm_80+ only.
    #[cfg(feature = "mma")]
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_bf16_f32_mma(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let lane = _thread_idx_x() as u32 & 31;
        let group = lane >> 2; // 0..7
        let tig = lane & 3; // 0..3
        let block_row = _block_idx_y() as u32 * 16;
        let block_col = _block_idx_x() as u32 * 8;

        // Fetch one A activation as bf16 bits (row within the 16-row tile, absolute k),
        // zero-padded past the matrix edge so partial tiles sum correctly.
        let a_bits = |r: u32, k: u32| -> u16 {
            let gr = block_row + r;
            if gr < m && k < n_in {
                math::f32_to_bf16_bits(*x.add((gr * n_in + k) as usize))
            } else {
                0
            }
        };
        // Fetch one W weight (bf16 bits) for output col `c` within the 8-col tile, abs k.
        let b_bits = |c: u32, k: u32| -> u16 {
            let gc = block_col + c;
            if gc < n_out && k < n_in {
                let off = ((gc * n_in + k) as usize) * 2;
                (*w.add(off) as u16) | ((*w.add(off + 1) as u16) << 8)
            } else {
                0
            }
        };
        let pack = |lo: u16, hi: u16| -> u32 { (lo as u32) | ((hi as u32) << 16) };

        let mut c = [0u32; 4];
        let kbase = tig * 2;
        let n_tiles = (n_in + 15) / 16;
        let mut kt = 0u32;
        while kt < n_tiles {
            let k0 = kt * 16;
            let a = [
                pack(a_bits(group, k0 + kbase), a_bits(group, k0 + kbase + 1)),
                pack(a_bits(group + 8, k0 + kbase), a_bits(group + 8, k0 + kbase + 1)),
                pack(a_bits(group, k0 + kbase + 8), a_bits(group, k0 + kbase + 9)),
                pack(a_bits(group + 8, k0 + kbase + 8), a_bits(group + 8, k0 + kbase + 9)),
            ];
            let b = [
                pack(b_bits(group, k0 + kbase), b_bits(group, k0 + kbase + 1)),
                pack(b_bits(group, k0 + kbase + 8), b_bits(group, k0 + kbase + 9)),
            ];
            mma_m16n8k16_bf16(&mut c, a, b);
            kt += 1;
        }

        let store = |ci: u32, r: u32, cc: u32| {
            let gr = block_row + r;
            let gc = block_col + cc;
            if gr < m && gc < n_out {
                *y.add((gr * n_out + gc) as usize) = f32::from_bits(ci);
            }
        };
        store(c[0], group, kbase);
        store(c[1], group, kbase + 1);
        store(c[2], group + 8, kbase);
        store(c[3], group + 8, kbase + 1);
    }

    /// `out[i] = a[i] + b[i]`
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn add_f32(out: *mut f32, a: *const f32, b: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *out.offset(i) = *a.offset(i) + *b.offset(i);
        }
    }

    /// `out[i] = a[i] * b[i]`
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn mul_f32(out: *mut f32, a: *const f32, b: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *out.offset(i) = *a.offset(i) * *b.offset(i);
        }
    }

    /// `x[i] += y[i]` (residual add, in place).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn add_assign_f32(x: *mut f32, y: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *x.offset(i) += *y.offset(i);
        }
    }

    /// `x[i] *= y[i]` (SwiGLU gate·up, in place).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn mul_assign_f32(x: *mut f32, y: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *x.offset(i) *= *y.offset(i);
        }
    }

    /// In-place logit/attention soft-cap `cap * tanh(x/cap)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn softcap_f32(x: *mut f32, cap: f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *x.offset(i) = math::softcap_one(*x.offset(i), cap);
        }
    }

    /// `out[i] = silu(x[i])`
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn silu_f32(out: *mut f32, x: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *out.offset(i) = math::silu_one(*x.offset(i));
        }
    }

    /// `out[i] = sigmoid(x[i])` (Muse Glimmer attention-output gate). In-place safe.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn sigmoid_f32(out: *mut f32, x: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *out.offset(i) = math::sigmoid_one(*x.offset(i));
        }
    }

    /// `x[i] *= s` in place (Gemma per-layer `layer_output_scale`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn scale_f32(x: *mut f32, s: f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *x.offset(i) = *x.offset(i) * s;
        }
    }

    /// Depthwise **causal** short conv, kernel size 2, over a sequence `x[t_n, hidden]`
    /// (row-major, time-major) with per-channel taps `w[hidden, 2]` = `[w_prev, w_cur]`.
    /// `prev[hidden]` is the carried conv state (the input at `t = -1`, e.g. the last token
    /// of the previous step during decode); pass zeros for a fresh sequence. One thread per
    /// `(t, c)` output element. DFlash attn/ffn short-conv (see `math::conv2_causal`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn depthwise_conv2_f32(
        y: *mut f32,
        x: *const f32,
        w: *const f32,
        prev: *const f32,
        t_n: u32,
        hidden: u32,
    ) {
        let i = gid();
        if i >= t_n * hidden {
            return;
        }
        let t = i / hidden;
        let c = i % hidden;
        let cur = *x.add(i as usize);
        let p = if t == 0 { *prev.add(c as usize) } else { *x.add((i - hidden) as usize) };
        let wb = (c * 2) as usize;
        *y.add(i as usize) = math::conv2_causal(*w.add(wb), *w.add(wb + 1), p, cur);
    }

    /// `out[i] = gelu_tanh(x[i])` (tanh-approx GELU; Gemma GeGLU + per-layer gate).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gelu_tanh_f32(out: *mut f32, x: *const f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *out.offset(i) = math::gelu_tanh_one(*x.offset(i));
        }
    }

    /// `out[i] = relu(x[i])^2` with optional tanh clamp (NemoChonk FFN).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn sqrelu_f32(out: *mut f32, x: *const f32, clamp: f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *out.offset(i) = math::squared_relu_clamped_one(*x.offset(i), clamp);
        }
    }

    /// RMSNorm, one thread per row of length `dim`: `out = x / rms(x) * w`.
    /// Simple two-pass-per-thread form (correctness first; a block-reduction version
    /// replaces it when we profile decode).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn rms_norm_f32(
        out: *mut f32,
        x: *const f32,
        w: *const f32,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) {
        // One block per row, blockDim (power-of-two) threads cooperating: a strided
        // sum-of-squares reduced in shared memory, vs the old one-thread-per-row serial
        // scan (which launched only n_rows threads — e.g. one per token).
        let row = _block_idx_x() as u32;
        if row >= n_rows {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let base = (row * dim) as usize;
        let mut ss = 0.0f32;
        let mut j = t;
        while j < dim {
            let v = *x.add(base + j as usize);
            ss += v * v;
            j += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = ss;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        let scale = math::rms_scale(*red.add(0), dim as f32, eps);
        let mut j = t;
        while j < dim {
            *out.add(base + j as usize) = *x.add(base + j as usize) * scale * *w.add(j as usize);
            j += bd;
        }
    }

    /// Gather embedding rows: `out[r*dim + k] = table[ids[r]*dim + k]`. One thread per
    /// output element.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn embed_gather_f32(
        out: *mut f32,
        table: *const f32,
        ids: *const u32,
        dim: u32,
        n_ids: u32,
    ) {
        let i = gid();
        let total = n_ids * dim;
        if i >= total {
            return;
        }
        let r = i / dim;
        let k = i % dim;
        let src = (*ids.offset(r as isize) * dim + k) as isize;
        *out.offset(i as isize) = *table.offset(src);
    }

    /// Dequantize Q8_0 weights: one thread per 32-value block. `blocks` is raw bytes
    /// (34 B/block), `out` holds `n_blocks * 32` f32.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dequant_q8_0_f32(out: *mut f32, blocks: *const u8, n_blocks: u32) {
        let b = gid();
        if b >= n_blocks {
            return;
        }
        let mut raw = [0u8; 34];
        let src = (b as isize) * 34;
        let mut k = 0isize;
        while k < 34 {
            raw[k as usize] = *blocks.offset(src + k);
            k += 1;
        }
        let vals = math::q8_0_block(&raw);
        let dst = (b * 32) as isize;
        let mut j = 0isize;
        while j < 32 {
            *out.offset(dst + j) = vals[j as usize];
            j += 1;
        }
    }

    /// Dequantize MXFP4 weights: one thread per 32-value block (17 B/block).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dequant_mxfp4_f32(out: *mut f32, blocks: *const u8, n_blocks: u32) {
        let b = gid();
        if b >= n_blocks {
            return;
        }
        let mut raw = [0u8; 17];
        let src = (b as isize) * 17;
        let mut k = 0isize;
        while k < 17 {
            raw[k as usize] = *blocks.offset(src + k);
            k += 1;
        }
        let vals = math::mxfp4_block(&raw);
        let dst = (b * 32) as isize;
        let mut j = 0isize;
        while j < 32 {
            *out.offset(dst + j) = vals[j as usize];
            j += 1;
        }
    }

    // --- GEMM: y[m, n_out] = x[m, n_in] · Wᵀ, W rows are weight-matrix outputs --------
    //
    // One thread per output element (m·n_out). `m == 1` is the decode GEMV. This form is
    // correctness-first: it re-reads a weight row per x-row, so it is bandwidth-bound and
    // leaves tensor cores (mma.sync) and shared-memory tiling for the speed pass once a
    // model runs. `n_in` is a multiple of 32 for the block formats.

    #[inline(always)]
    unsafe fn gemm_dims(m: u32, n_out: u32) -> Option<(usize, usize)> {
        let i = gid();
        if i >= m * n_out {
            return None;
        }
        Some(((i / n_out) as usize, (i % n_out) as usize))
    }

    /// Q8_0 weights (`w`, row stride `(n_in/32)*34` bytes).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_q8_0_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let Some((r, o)) = gemm_dims(m, n_out) else { return };
        let row_bytes = (n_in as usize / 32) * 34;
        let w_row = core::slice::from_raw_parts(w.add(o * row_bytes), row_bytes);
        let x_row = core::slice::from_raw_parts(x.add(r * n_in as usize), n_in as usize);
        *y.add(r * n_out as usize + o) = math::dot_q8_0_row(w_row, x_row);
    }

    /// Decode (m=1) GEMV: `y[o] = Σ_k dequant(W[o,k]) · x[k]`, one block per output row with
    /// a shared-memory reduction. The scalar `gemm_q8_0_f32` gives one thread a whole
    /// uncoalesced row (e.g. a 6144×2560 FFN weight → 6144 serial 2560-long dot products);
    /// here `blockDim` threads split the row's Q8 blocks and cooperate, so neighbouring
    /// threads read neighbouring weight bytes and the work is parallel. Launch grid=(n_out),
    /// block=(256) (`grid_rows`). `x` is one activation row of length `n_in`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q8_0_f32(y: *mut f32, w: *const u8, x: *const f32, n_in: u32, n_out: u32) {
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row_bytes = (n_in as usize / 32) * 34;
        let wbase = o as usize * row_bytes;
        // Thread-per-element (strided), so all 256 threads are active even when the row has few
        // Q8 blocks, and consecutive threads read consecutive quant bytes = coalesced. The f16
        // block scale is re-read per element but served from L1 (one per 32-lane group).
        let mut acc = 0.0f32;
        let mut e = t;
        while e < n_in {
            let bb = wbase + (e as usize / 32) * 34;
            let scale = math::f16_to_f32(*w.add(bb), *w.add(bb + 1));
            let q = *w.add(bb + 2 + (e as usize % 32)) as i8 as f32;
            acc += scale * q * *x.add(e as usize);
            e += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = acc;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            *y.add(o as usize) = *red.add(0);
        }
    }

    /// Warp-per-block-group Q8_0 GEMV: one thread block per output row `o`, its 256 threads as
    /// 8 warps. Warp `wid` strides the row's 32-element Q8 blocks (`blk = wid, wid+8, …`): the
    /// 32 lanes read the block's 32 int8 (coalesced) and matching `x`, warp-sum the 32 products,
    /// and the f16 scale is decoded ONCE per block (lane 0) instead of 32× as in
    /// [`gemv_q8_0_f32`] — removing the redundant f16 decode that capped that kernel's effective
    /// bandwidth. 8 warp partials combine through 8 shared slots. Launch block=256, grid=n_out.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q8_0_warp_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let lane = t & 31;
        let wid = t >> 5;
        let nblk = n_in / 32;
        let row = o as usize * nblk as usize * 34;
        let mut acc = 0.0f32;
        let mut blk = wid;
        while blk < nblk {
            let bb = row + blk as usize * 34;
            let q = *w.add(bb + 2 + lane as usize) as i8 as f32;
            let xv = *x.add(blk as usize * 32 + lane as usize);
            let s = warp_sum_f32(q * xv);
            if lane == 0 {
                let scale = math::f16_to_f32(*w.add(bb), *w.add(bb + 1));
                acc += scale * s;
            }
            blk += 8;
        }
        let red = smem_f32();
        if lane == 0 {
            *red.add(wid as usize) = acc;
        }
        _syncthreads();
        if t == 0 {
            let mut tot = 0.0f32;
            let mut i = 0usize;
            while i < 8 {
                tot += *red.add(i);
                i += 1;
            }
            *y.add(o as usize) = tot;
        }
    }

    /// Fused gate+up+SiLU Q8_0 GEMV, warp-per-block (see [`gemv_q8_0_warp_f32`]). One block per
    /// output `j`; reads `x` once and both weight rows coalesced, decodes each f16 scale once per
    /// block, writes `silu(gate_j) * up_j`. 16 shared slots (8 gate + 8 up). block=256, grid=n_out.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ffn_gate_up_silu_q8_warp_f32(
        out: *mut f32,
        wgate: *const u8,
        wup: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
    ) {
        let j = _block_idx_x() as u32;
        if j >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let lane = t & 31;
        let wid = t >> 5;
        let nblk = n_in / 32;
        let row = j as usize * nblk as usize * 34;
        let mut ag = 0.0f32;
        let mut au = 0.0f32;
        let mut blk = wid;
        while blk < nblk {
            let bb = row + blk as usize * 34;
            let off = bb + 2 + lane as usize;
            let xv = *x.add(blk as usize * 32 + lane as usize);
            let sg = warp_sum_f32(*wgate.add(off) as i8 as f32 * xv);
            let su = warp_sum_f32(*wup.add(off) as i8 as f32 * xv);
            if lane == 0 {
                ag += math::f16_to_f32(*wgate.add(bb), *wgate.add(bb + 1)) * sg;
                au += math::f16_to_f32(*wup.add(bb), *wup.add(bb + 1)) * su;
            }
            blk += 8;
        }
        let red = smem_f32();
        if lane == 0 {
            *red.add(wid as usize) = ag;
            *red.add(8 + wid as usize) = au;
        }
        _syncthreads();
        if t == 0 {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            let mut i = 0usize;
            while i < 8 {
                g += *red.add(i);
                u += *red.add(8 + i);
                i += 1;
            }
            *out.add(j as usize) = math::silu_one(g) * u;
        }
    }

    /// Split-K Q8 GEMV partial: `gridDim=(n_out, n_split)`. Block `(o, sp)` dots output row `o`
    /// with x over its K-slice `[sp*chunk, (sp+1)*chunk)` (`chunk = ceil(n_in/n_split)` rounded up
    /// to a multiple of 32 so Q8 blocks stay whole) and writes the partial to
    /// `partials[sp*n_out + o]`. Needed because small-`n_out` GEMVs (e.g. a 512-row KV proj) launch
    /// too few blocks to fill the GPU and run memory-latency-bound; split-K multiplies the block
    /// count so DRAM latency is hidden and the reads approach peak bandwidth. Combine with
    /// [`gemv_combine_f32`]. Launch block=256.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q8_0_splitk_f32(
        partials: *mut f32,
        w: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
        n_split: u32,
    ) {
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        let sp = _block_idx_y() as u32;
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let chunk = ((n_in + n_split - 1) / n_split + 31) / 32 * 32; // ceil, rounded to 32
        let k0 = sp * chunk;
        let k1 = core::cmp::min(k0 + chunk, n_in);
        let row_bytes = (n_in as usize / 32) * 34;
        let wbase = o as usize * row_bytes;
        let mut acc = 0.0f32;
        let mut e = k0 + t;
        while e < k1 {
            let bb = wbase + (e as usize / 32) * 34;
            let scale = math::f16_to_f32(*w.add(bb), *w.add(bb + 1));
            let q = *w.add(bb + 2 + (e as usize % 32)) as i8 as f32;
            acc += scale * q * *x.add(e as usize);
            e += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = acc;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            *partials.add((sp * n_out + o) as usize) = *red.add(0);
        }
    }

    /// Fused SwiGLU FFN first half for decode (m=1): one block per intermediate output `j`
    /// computes `gate_j = <wgate[j], x>` and `up_j = <wup[j], x>` from two Q8 weight matrices in a
    /// single pass, then writes `out[j] = gelu_tanh(gate_j) * up_j`. Replaces 4 launches (gate
    /// GEMV, up GEMV, activation, multiply) and two n_inter-sized global round-trips with one
    /// kernel — the per-layer dependent-kernel chain is what makes single-stream decode
    /// latency-bound, not weight bandwidth. Launch block=256, grid=(n_out).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ffn_gate_up_gelu_q8_f32(
        out: *mut f32,
        wgate: *const u8,
        wup: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
    ) {
        let j = _block_idx_x() as u32;
        if j >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row_bytes = (n_in as usize / 32) * 34;
        let base = j as usize * row_bytes;
        let mut ag = 0.0f32;
        let mut au = 0.0f32;
        let mut e = t;
        while e < n_in {
            let bb = base + (e as usize / 32) * 34;
            let off = bb + 2 + (e as usize % 32);
            let sg = math::f16_to_f32(*wgate.add(bb), *wgate.add(bb + 1));
            let su = math::f16_to_f32(*wup.add(bb), *wup.add(bb + 1));
            let xv = *x.add(e as usize);
            ag += sg * (*wgate.add(off) as i8 as f32) * xv;
            au += su * (*wup.add(off) as i8 as f32) * xv;
            e += bd;
        }
        let red = smem_f32();
        // reduce gate
        *red.add(t as usize) = ag;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        let gate = *red.add(0);
        _syncthreads();
        // reduce up
        *red.add(t as usize) = au;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            let up = *red.add(0);
            *out.add(j as usize) = math::gelu_tanh_one(gate) * up;
        }
    }

    /// Fused SwiGLU FFN first half with **SiLU** (decode m=1): `out[j] = silu(<wgate[j],x>) * <wup[j],x>`.
    /// SiLU variant of [`ffn_gate_up_gelu_q8_f32`] for Glimmer/NemoChonk (hidden_activation=silu).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ffn_gate_up_silu_q8_f32(
        out: *mut f32,
        wgate: *const u8,
        wup: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
    ) {
        let j = _block_idx_x() as u32;
        if j >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row_bytes = (n_in as usize / 32) * 34;
        let base = j as usize * row_bytes;
        let mut ag = 0.0f32;
        let mut au = 0.0f32;
        let mut e = t;
        while e < n_in {
            let bb = base + (e as usize / 32) * 34;
            let off = bb + 2 + (e as usize % 32);
            let sg = math::f16_to_f32(*wgate.add(bb), *wgate.add(bb + 1));
            let su = math::f16_to_f32(*wup.add(bb), *wup.add(bb + 1));
            let xv = *x.add(e as usize);
            ag += sg * (*wgate.add(off) as i8 as f32) * xv;
            au += su * (*wup.add(off) as i8 as f32) * xv;
            e += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = ag;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        let gate = *red.add(0);
        _syncthreads();
        *red.add(t as usize) = au;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            let up = *red.add(0);
            *out.add(j as usize) = math::silu_one(gate) * up;
        }
    }

    /// Fast parallel F32 GEMV for decode (m=1): one block per output, threads reduce the dot in
    /// shared memory with coalesced row reads. Replaces the one-thread-per-output serial
    /// `gemm_f32` path (used for Gemma's per-layer-embedding F32 projections, which were ~40% of
    /// decode time). Launch block=256, grid=(n_out).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_f32_f32(y: *mut f32, w: *const f32, x: *const f32, n_in: u32, n_out: u32) {
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let base = o as usize * n_in as usize;
        let mut acc = 0.0f32;
        let mut e = t;
        while e < n_in {
            acc += *w.add(base + e as usize) * *x.add(e as usize);
            e += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = acc;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            *y.add(o as usize) = *red.add(0);
        }
    }

    /// Fused PLE gate (decode m=1): `out[j] = gelu_tanh(<w[j], x>) * tok[j]`, one block per output.
    /// Replaces F32 GEMV + gelu + multiply (3 launches) for Gemma's per-layer input gate.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ple_gate_f32(
        out: *mut f32,
        w: *const f32,
        x: *const f32,
        tok: *const f32,
        n_in: u32,
        n_out: u32,
    ) {
        let j = _block_idx_x() as u32;
        if j >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let base = j as usize * n_in as usize;
        let mut acc = 0.0f32;
        let mut e = t;
        while e < n_in {
            acc += *w.add(base + e as usize) * *x.add(e as usize);
            e += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = acc;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            *out.add(j as usize) = math::gelu_tanh_one(*red.add(0)) * *tok.add(j as usize);
        }
    }

    /// Fused RMSNorm + residual add (decode m=1, single row): `x[i] += rms_norm(src)[i] * w[i]`.
    /// Replaces rms_norm_inplace + add_assign (2 launches). One block, blockDim threads.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn rms_norm_add_f32(
        x: *mut f32,
        src: *const f32,
        w: *const f32,
        eps: f32,
        dim: u32,
    ) {
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let mut ss = 0.0f32;
        let mut j = t;
        while j < dim {
            let v = *src.add(j as usize);
            ss += v * v;
            j += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = ss;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        let scale = math::rms_scale(*red.add(0), dim as f32, eps);
        _syncthreads();
        let mut j = t;
        while j < dim {
            *x.add(j as usize) += *src.add(j as usize) * scale * *w.add(j as usize);
            j += bd;
        }
    }

    /// Sum the `n_split` partials of each output into `y`. One thread per output (`grid(n_out)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_combine_f32(y: *mut f32, partials: *const f32, n_out: u32, n_split: u32) {
        let o = gid();
        if o >= n_out {
            return;
        }
        let mut s = 0.0f32;
        let mut sp = 0u32;
        while sp < n_split {
            s += *partials.add((sp * n_out + o) as usize);
            sp += 1;
        }
        *y.add(o as usize) = s;
    }

    /// MXFP4 weights (`w`, row stride `(n_in/32)*17` bytes).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_mxfp4_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let Some((r, o)) = gemm_dims(m, n_out) else { return };
        let row_bytes = (n_in as usize / 32) * 17;
        let w_row = core::slice::from_raw_parts(w.add(o * row_bytes), row_bytes);
        let x_row = core::slice::from_raw_parts(x.add(r * n_in as usize), n_in as usize);
        *y.add(r * n_out as usize + o) = math::dot_mxfp4_row(w_row, x_row);
    }

    /// BF16 weights (`w`, row stride `n_in*2` bytes).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_bf16_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let Some((r, o)) = gemm_dims(m, n_out) else { return };
        let row_bytes = n_in as usize * 2;
        let w_row = core::slice::from_raw_parts(w.add(o * row_bytes), row_bytes);
        let x_row = core::slice::from_raw_parts(x.add(r * n_in as usize), n_in as usize);
        *y.add(r * n_out as usize + o) = math::dot_bf16_row(w_row, x_row);
    }

    /// `y[m, n_out] = x[m, n_in] · Wᵀ` with F32 weights `w = [n_out, n_in]` row-major.
    /// One thread per output element. Used for Gemma's PLE gate/proj (stored F32).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_f32_f32(
        y: *mut f32,
        w: *const f32,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
    ) {
        let Some((r, o)) = gemm_dims(m, n_out) else { return };
        let w_row = core::slice::from_raw_parts(w.add(o * n_in as usize), n_in as usize);
        let x_row = core::slice::from_raw_parts(x.add(r * n_in as usize), n_in as usize);
        let mut acc = 0f32;
        let mut k = 0usize;
        while k < n_in as usize {
            acc += w_row[k] * x_row[k];
            k += 1;
        }
        *y.add(r * n_out as usize + o) = acc;
    }

    // --- RoPE + attention (roadmap step 4, dense/prefill form) ------------------------
    //
    // Correctness-first and single-sequence (no paged KV / GQA / sliding window yet — those
    // generalize this for the chat models). `x`, `q`, `k`, `v`, `out` are laid out
    // `[n_tokens, n_heads, head_dim]`, row-major. Interleaved RoPE matches the Mistral
    // family. Attention is causal with an online (numerically stable) softmax.

    /// In-place interleaved RoPE on a `[n_tokens, n_heads, head_dim]` tensor. `cos`/`sin`
    /// are `[n_tokens, head_dim/2]`, precomputed on the host. One thread per rotated pair.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn rope_interleaved_f32(
        x: *mut f32,
        cos: *const f32,
        sin: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
    ) {
        let i = gid();
        let half = head_dim / 2;
        if i >= n_tokens * n_heads * half {
            return;
        }
        let per_tok = n_heads * half;
        let t = i / per_tok;
        let rem = i % per_tok;
        let h = rem / half;
        let kk = rem % half;
        let base = (t * n_heads * head_dim + h * head_dim + 2 * kk) as isize;
        let cs = (t * half + kk) as isize;
        let c = *cos.offset(cs);
        let s = *sin.offset(cs);
        let (y0, y1) = math::rope_pair(*x.offset(base), *x.offset(base + 1), c, s);
        *x.offset(base) = y0;
        *x.offset(base + 1) = y1;
    }

    /// Causal multi-head attention for one sequence: `out[t,h] = softmax(q_t·K≤t * scale) V`.
    /// One thread per (query token, head). `head_dim <= 128`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_causal_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    ) {
        let i = gid();
        if i >= n_tokens * n_heads {
            return;
        }
        let t = i / n_heads;
        let h = i % n_heads;
        let hd = head_dim as usize;
        let stride = (n_heads * head_dim) as usize;
        let q_off = t as usize * stride + h as usize * head_dim as usize;

        let mut acc = [0.0f32; 128];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut j = 0u32;
        while j <= t {
            let kv_off = j as usize * stride + h as usize * head_dim as usize;
            let mut dot = 0.0f32;
            let mut d = 0usize;
            while d < hd {
                dot += *q.add(q_off + d) * *k.add(kv_off + d);
                d += 1;
            }
            let s = dot * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let p = math::expf(s - m_new);
            l = l * corr + p;
            let mut d = 0usize;
            while d < hd {
                acc[d] = acc[d] * corr + p * *v.add(kv_off + d);
                d += 1;
            }
            m = m_new;
            j += 1;
        }
        let inv = 1.0 / l;
        let mut d = 0usize;
        while d < hd {
            *out.add(q_off + d) = acc[d] * inv;
            d += 1;
        }
    }

    /// Parallel causal attention, one **block** per (query token, head) with `head_dim`
    /// threads (thread `d` owns output dim `d`), vs the one-thread-per-query scalar
    /// [`attn_causal_f32`]. Online (numerically stable) softmax: for each key `j ≤ t` the
    /// block reduces the q·k dot in shared memory, then every thread rescales its running
    /// accumulator — so the head_dim dot and the per-dim V accumulation are parallel and
    /// the many queries run as concurrent blocks. `head_dim` must be a power of two ≤ 1024
    /// and is the block width. Layout `[n_tokens, n_heads, head_dim]`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_online_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    ) {
        let t = _block_idx_x() as u32; // query token
        let h = _block_idx_y() as u32; // head
        let d = _thread_idx_x() as u32; // dim within head
        if t >= n_tokens || h >= n_heads || d >= head_dim {
            return;
        }
        let stride = (n_heads * head_dim) as usize;
        let q_off = t as usize * stride + h as usize * head_dim as usize;
        let qv = *q.add(q_off + d as usize);

        let red = smem_f32(); // head_dim-wide reduction scratch
        let mut acc = 0.0f32; // this thread's output dim
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;

        let mut j = 0u32;
        while j <= t {
            let kv_off = j as usize * stride + h as usize * head_dim as usize;
            *red.add(d as usize) = qv * *k.add(kv_off + d as usize);
            _syncthreads();
            // tree-reduce the dot into red[0] (head_dim is a power of two)
            let mut step = head_dim >> 1;
            while step > 0 {
                if d < step {
                    *red.add(d as usize) += *red.add((d + step) as usize);
                }
                _syncthreads();
                step >>= 1;
            }
            let s = *red.add(0) * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let p = math::expf(s - m_new);
            l = l * corr + p;
            acc = acc * corr + p * *v.add(kv_off + d as usize);
            m = m_new;
            _syncthreads(); // before the next key overwrites red[d]
            j += 1;
        }
        *out.add(q_off + d as usize) = acc / l;
    }

    /// In-place NEOX ("rotate-halves") RoPE on `[n_tokens, n_heads, head_dim]`: pairs dim
    /// `kk` with `kk + head_dim/2` (unlike [`rope_interleaved_f32`], which pairs `2kk`,
    /// `2kk+1`). `cos`/`sin` are `[n_tokens, head_dim/2]`, precomputed on the host (they
    /// already fold in the per-dim frequency, base, and any proportional-rope scaling, so
    /// this kernel is the same for sliding and global layers). One thread per rotated pair.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn rope_neox_f32(
        x: *mut f32,
        cos: *const f32,
        sin: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
    ) {
        let i = gid();
        let half = head_dim / 2;
        if i >= n_tokens * n_heads * half {
            return;
        }
        let per_tok = n_heads * half;
        let t = i / per_tok;
        let rem = i % per_tok;
        let h = rem / half;
        let kk = rem % half;
        let base = (t * n_heads * head_dim + h * head_dim) as isize;
        let cs = (t * half + kk) as isize;
        let c = *cos.offset(cs);
        let s = *sin.offset(cs);
        let a = *x.offset(base + kk as isize);
        let b = *x.offset(base + (kk + half) as isize);
        let (y0, y1) = math::rope_pair(a, b, c, s);
        *x.offset(base + kk as isize) = y0;
        *x.offset(base + (kk + half) as isize) = y1;
    }

    /// Causal GQA/MQA attention for one sequence, with an optional sliding window and a
    /// caller-supplied softmax `scale` (Gemma 4 uses 1.0). `q` is `[n_tokens, n_q_heads,
    /// head_dim]`; `k`/`v` are `[n_tokens, n_kv_heads, head_dim]` (query head `h` reads kv
    /// head `h * n_kv_heads / n_q_heads`). `window = 0` means full causal; otherwise a query
    /// at position `t` attends to keys in `[t+1-window, t]`. KV sharing is expressed by the
    /// caller passing an earlier layer's `k`/`v`. `head_dim <= 512`. One thread per (query
    /// token, query head); online (stable) softmax.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_gqa_window_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        let i = gid();
        if i >= n_tokens * n_q_heads {
            return;
        }
        let t = i / n_q_heads;
        let h = i % n_q_heads;
        let hd = head_dim as usize;
        let q_stride = (n_q_heads * head_dim) as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads; // GQA group → kv head
        let q_off = t as usize * q_stride + h as usize * hd;
        let kv_base = kv_h as usize * hd;

        let mut acc = [0.0f32; 512];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let start = if window > 0 && t + 1 > window { t + 1 - window } else { 0 };
        let mut j = start;
        while j <= t {
            let kv_off = j as usize * kv_stride + kv_base;
            let mut dot = 0.0f32;
            let mut d = 0usize;
            while d < hd {
                dot += *q.add(q_off + d) * *k.add(kv_off + d);
                d += 1;
            }
            let s = dot * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let p = math::expf(s - m_new);
            l = l * corr + p;
            let mut d = 0usize;
            while d < hd {
                acc[d] = acc[d] * corr + p * *v.add(kv_off + d);
                d += 1;
            }
            m = m_new;
            j += 1;
        }
        let inv = 1.0 / l;
        let mut d = 0usize;
        while d < hd {
            *out.add(q_off + d) = acc[d] * inv;
            d += 1;
        }
    }

    /// Cached-KV causal GQA attention, for incremental decode/prefill against a persistent
    /// KV cache. `q` is `[n_q_tokens, n_q_heads, head_dim]` for the NEW tokens, whose
    /// absolute positions are `q_pos0 + i`; `k`/`v` are the full cache
    /// `[n_kv_tokens, n_kv_heads, head_dim]` (positions `0..n_kv_tokens`, with
    /// `n_kv_tokens == q_pos0 + n_q_tokens`). Query `i` (absolute `p = q_pos0 + i`) attends
    /// keys `j` in `[max(0, p+1-window), p]` (`window = 0` = full causal). Generalizes
    /// [`attn_gqa_window_f32`] (the `q_pos0 = 0`, `n_q_tokens == n_kv_tokens` case). One
    /// thread per (new query token, query head); online (stable) softmax; `head_dim <= 512`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_gqa_window_kv_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        n_q_tokens: u32,
        n_kv_tokens: u32,
        q_pos0: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        let i = gid();
        if i >= n_q_tokens * n_q_heads {
            return;
        }
        let ti = i / n_q_heads;
        let h = i % n_q_heads;
        let p = q_pos0 + ti; // absolute position of this query
        if p >= n_kv_tokens {
            return;
        }
        let hd = head_dim as usize;
        let q_stride = (n_q_heads * head_dim) as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads; // GQA group → kv head
        let q_off = ti as usize * q_stride + h as usize * hd;
        let kv_base = kv_h as usize * hd;

        let mut acc = [0.0f32; 512];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let start = if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
        let mut j = start;
        while j <= p {
            let kv_off = j as usize * kv_stride + kv_base;
            let mut dot = 0.0f32;
            let mut d = 0usize;
            while d < hd {
                dot += *q.add(q_off + d) * *k.add(kv_off + d);
                d += 1;
            }
            let s = dot * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let pe = math::expf(s - m_new);
            l = l * corr + pe;
            let mut d = 0usize;
            while d < hd {
                acc[d] = acc[d] * corr + pe * *v.add(kv_off + d);
                d += 1;
            }
            m = m_new;
            j += 1;
        }
        let inv = 1.0 / l;
        let mut d = 0usize;
        while d < hd {
            *out.add(q_off + d) = acc[d] * inv;
            d += 1;
        }
    }

    /// Device-meta variant of [`attn_gqa_window_kv_f32`] for CUDA-graph decode: the two values
    /// that change every step — `n_kv_tokens` and `q_pos0` — are read from a device buffer
    /// `meta` (`meta[0]=n_kv_tokens`, `meta[1]=q_pos0`) instead of being launch arguments, so a
    /// graph captured once stays valid as the sequence grows. All other params are constant per
    /// capture. Decode is `n_q_tokens=1`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_gqa_window_kv_dyn_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        meta: *const u32,
        n_q_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        let n_kv_tokens = *meta.add(0);
        let q_pos0 = *meta.add(1);
        let i = gid();
        if i >= n_q_tokens * n_q_heads {
            return;
        }
        let ti = i / n_q_heads;
        let h = i % n_q_heads;
        let p = q_pos0 + ti;
        if p >= n_kv_tokens {
            return;
        }
        let hd = head_dim as usize;
        let q_stride = (n_q_heads * head_dim) as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = ti as usize * q_stride + h as usize * hd;
        let kv_base = kv_h as usize * hd;

        let mut acc = [0.0f32; 512];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let start = if window > 0 && p + 1 > window { p + 1 - window } else { 0 };
        let mut j = start;
        while j <= p {
            let kv_off = j as usize * kv_stride + kv_base;
            let mut dot = 0.0f32;
            let mut d = 0usize;
            while d < hd {
                dot += *q.add(q_off + d) * *k.add(kv_off + d);
                d += 1;
            }
            let s = dot * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let pe = math::expf(s - m_new);
            l = l * corr + pe;
            let mut d = 0usize;
            while d < hd {
                acc[d] = acc[d] * corr + pe * *v.add(kv_off + d);
                d += 1;
            }
            m = m_new;
            j += 1;
        }
        let inv = 1.0 / l;
        let mut d = 0usize;
        while d < hd {
            *out.add(q_off + d) = acc[d] * inv;
            d += 1;
        }
    }

    /// Flash-style parallel decode attention for ONE query token (`n_q_tokens = 1`). One block
    /// per query head; `blockDim` (power-of-two, launch 128) threads split the KV range and
    /// cooperate through a shared-memory online softmax, instead of one thread per head scanning
    /// all KV serially. `p` is the query's absolute position (attends KV `[start..=p]`, windowed).
    /// Shared layout: acc[head_dim] ‖ red[bd] ‖ wbuf[bd] ‖ m ‖ l  (≤ 2048 f32).
    #[inline(always)]
    unsafe fn attn_decode_core(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        p: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        let h = _block_idx_x() as u32;
        if h >= n_q_heads {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let hd = head_dim as usize;
        let q_stride = (n_q_heads * head_dim) as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = h as usize * hd; // single query token (ti = 0)
        let kv_base = kv_h as usize * hd;
        let start = if window > 0 && p + 1 > window { p + 1 - window } else { 0 };

        let sm = smem_f32();
        let acc = sm;
        let red = sm.add(hd);
        let wbuf = sm.add(hd + bd as usize);
        let mstate = sm.add(hd + 2 * bd as usize);
        let lstate = sm.add(hd + 2 * bd as usize + 1);
        let mut d = t as usize;
        while d < hd {
            *acc.add(d) = 0.0;
            d += bd as usize;
        }
        if t == 0 {
            *mstate = f32::NEG_INFINITY;
            *lstate = 0.0;
        }
        _syncthreads();

        let mut tile = start;
        while tile <= p {
            let j = tile + t;
            // score for this thread's KV token (−inf if out of range)
            let s = if j <= p {
                let kv_off = j as usize * kv_stride + kv_base;
                let mut dot = 0.0f32;
                let mut d = 0usize;
                while d < hd {
                    dot += *q.add(q_off + d) * *k.add(kv_off + d);
                    d += 1;
                }
                dot * scale
            } else {
                f32::NEG_INFINITY
            };
            // tile max
            *red.add(t as usize) = s;
            _syncthreads();
            let mut step = bd >> 1;
            while step > 0 {
                if t < step {
                    let a = *red.add(t as usize);
                    let b = *red.add((t + step) as usize);
                    *red.add(t as usize) = if a > b { a } else { b };
                }
                _syncthreads();
                step >>= 1;
            }
            let tile_max = *red.add(0);
            _syncthreads();
            let m_old = *mstate;
            let new_m = if m_old > tile_max { m_old } else { tile_max };
            let corr = math::expf(m_old - new_m);
            let w = if j <= p { math::expf(s - new_m) } else { 0.0 };
            *wbuf.add(t as usize) = w;
            *red.add(t as usize) = w;
            _syncthreads();
            let mut step = bd >> 1;
            while step > 0 {
                if t < step {
                    *red.add(t as usize) += *red.add((t + step) as usize);
                }
                _syncthreads();
                step >>= 1;
            }
            let tile_l = *red.add(0);
            _syncthreads();
            // acc[d] = acc[d]*corr + Σ_tt wbuf[tt] * v[(tile+tt)][d]
            let mut d = t as usize;
            while d < hd {
                let mut a = *acc.add(d) * corr;
                let mut tt = 0u32;
                while tile + tt <= p && tt < bd {
                    let jj = tile + tt;
                    a += *wbuf.add(tt as usize) * *v.add(jj as usize * kv_stride + kv_base + d);
                    tt += 1;
                }
                *acc.add(d) = a;
                d += bd as usize;
            }
            if t == 0 {
                *lstate = *lstate * corr + tile_l;
                *mstate = new_m;
            }
            _syncthreads();
            tile += bd;
        }

        let linv = 1.0 / *lstate;
        let mut d = t as usize;
        while d < hd {
            *out.add(q_off + d) = *acc.add(d) * linv;
            d += bd as usize;
        }
    }

    /// Small-m batched Q8_0 GEMM for **continuous-batching decode**. The register-blocked GEMM reads
    /// Q8 weights at only ~77 GB/s for small m (an 8x cliff vs the m=1 gemv's ~626 GB/s), which caps
    /// multi-user throughput. This reads each weight element ONCE — coalesced, exactly like
    /// `gemv_q8_0_f32` — and fans it into up to **8** batch rows (`rows <= 8`, at row offset
    /// `row_off`), so a group of users costs about the same as one gemv. 8 is the cap because the 8
    /// accumulators must stay in REGISTERS (more spill to local memory and collapse bandwidth); the
    /// host loops this over row-groups of 8. `y`/`x` are `[m, n_out]`/`[m, n_in]` row-major; the `b`
    /// loop has a constant bound (8) so it unrolls and the accumulators are promoted to registers.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_q8_0_b8_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        row_off: u32,
        rows: u32,
        n_in: u32,
        n_out: u32,
    ) {
        const M: usize = 8;
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row_bytes = (n_in as usize / 32) * 34;
        let wbase = o as usize * row_bytes;
        let ni = n_in as usize;
        let xoff = row_off as usize * ni;
        let mut acc = [0f32; M];
        let mut e = t;
        while e < n_in {
            let bb = wbase + (e as usize / 32) * 34;
            let scale = math::f16_to_f32(*w.add(bb), *w.add(bb + 1));
            let q = *w.add(bb + 2 + (e as usize % 32)) as i8 as f32;
            let wv = scale * q;
            let mut b = 0usize;
            while b < M {
                if (b as u32) < rows {
                    acc[b] += wv * *x.add(xoff + b * ni + e as usize);
                }
                b += 1;
            }
            e += bd;
        }
        // Reduce all M rows' partial sums TOGETHER in one tree pass (8 syncs, not M*8): shared
        // layout [M][bd] (row b contiguous = no bank conflicts), bd=256 so M*bd=2048 f32 = smem cap.
        let red = smem_f32();
        let bdu = bd as usize;
        let yoff = row_off as usize * n_out as usize;
        let mut b = 0usize;
        while b < M {
            *red.add(b * bdu + t as usize) = acc[b];
            b += 1;
        }
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                let mut b = 0usize;
                while b < M {
                    *red.add(b * bdu + t as usize) += *red.add(b * bdu + (t + step) as usize);
                    b += 1;
                }
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            let mut b = 0usize;
            while b < M {
                if (b as u32) < rows {
                    *y.add(yoff + b * n_out as usize + o as usize) = *red.add(b * bdu);
                }
                b += 1;
            }
        }
    }

    /// Batched KV append for continuous batching: write each sequence's new K and V row into its
    /// own cache at its own position, in ONE launch instead of 2·B host memcpys. Grid = `(2*B)`:
    /// block `g < B` appends seq `g`'s K row `src_k[g*per..]` → `k_ptrs[g]` at `pos[g]`; block
    /// `g >= B` does the same for V. `per = n_kv_heads * head_dim`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn kv_append_batched_f32(
        k_ptrs: *const u64,
        v_ptrs: *const u64,
        src_k: *const f32,
        src_v: *const f32,
        pos: *const u32,
        batch: u32,
        per: u32,
    ) {
        let g = _block_idx_x() as u32;
        let is_v = g >= batch;
        let b = if is_v { g - batch } else { g };
        let (base, src) = if is_v {
            (*v_ptrs.add(b as usize) as *mut f32, src_v)
        } else {
            (*k_ptrs.add(b as usize) as *mut f32, src_k)
        };
        let p = *pos.add(b as usize);
        let dst = (p * per) as usize;
        let soff = (b * per) as usize;
        let mut i = _thread_idx_x() as u32;
        while i < per {
            *base.add(dst + i as usize) = *src.add(soff + i as usize);
            i += _block_dim_x() as u32;
        }
    }

    /// Batched flash decode attention for **continuous batching**: `B` sequences each decode one
    /// token this step, and token `b` attends its OWN sequence's KV cache. This is the attention
    /// half of multi-user batching — the GEMMs become m=B (weights read once, amortized across all
    /// users), and this kernel keeps each user's attention separate. Grid = `(B * n_q_heads)`, 128
    /// threads/block; block `g` handles sequence `b = g / n_q_heads`, head `h = g % n_q_heads`.
    /// `k_ptrs[b]`/`v_ptrs[b]` are the device base addresses (as u64) of seq b's K/V cache
    /// (`[len_b, n_kv_heads, head_dim]`), `pos[b]` its query's absolute position. Same shared
    /// online-softmax layout as [`attn_decode_core`].
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_decode_batched_f32(
        out: *mut f32,
        q: *const f32,
        k_ptrs: *const u64,
        v_ptrs: *const u64,
        pos: *const u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        let g = _block_idx_x() as u32;
        let b = g / n_q_heads;
        let h = g % n_q_heads;
        let k = *k_ptrs.add(b as usize) as *const f32;
        let v = *v_ptrs.add(b as usize) as *const f32;
        let p = *pos.add(b as usize);
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let hd = head_dim as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = (b * n_q_heads + h) as usize * hd; // token b, head h
        let kv_base = kv_h as usize * hd;
        let start = if window > 0 && p + 1 > window { p + 1 - window } else { 0 };

        let sm = smem_f32();
        let acc = sm;
        let red = sm.add(hd);
        let wbuf = sm.add(hd + bd as usize);
        let mstate = sm.add(hd + 2 * bd as usize);
        let lstate = sm.add(hd + 2 * bd as usize + 1);
        let mut d = t as usize;
        while d < hd {
            *acc.add(d) = 0.0;
            d += bd as usize;
        }
        if t == 0 {
            *mstate = f32::NEG_INFINITY;
            *lstate = 0.0;
        }
        _syncthreads();

        let mut tile = start;
        while tile <= p {
            let j = tile + t;
            let s = if j <= p {
                let kv_off = j as usize * kv_stride + kv_base;
                let mut dot = 0.0f32;
                let mut d = 0usize;
                while d < hd {
                    dot += *q.add(q_off + d) * *k.add(kv_off + d);
                    d += 1;
                }
                dot * scale
            } else {
                f32::NEG_INFINITY
            };
            *red.add(t as usize) = s;
            _syncthreads();
            let mut step = bd >> 1;
            while step > 0 {
                if t < step {
                    let a = *red.add(t as usize);
                    let b2 = *red.add((t + step) as usize);
                    *red.add(t as usize) = if a > b2 { a } else { b2 };
                }
                _syncthreads();
                step >>= 1;
            }
            let tile_max = *red.add(0);
            _syncthreads();
            let m_old = *mstate;
            let new_m = if m_old > tile_max { m_old } else { tile_max };
            let corr = math::expf(m_old - new_m);
            let w = if j <= p { math::expf(s - new_m) } else { 0.0 };
            *wbuf.add(t as usize) = w;
            *red.add(t as usize) = w;
            _syncthreads();
            let mut step = bd >> 1;
            while step > 0 {
                if t < step {
                    *red.add(t as usize) += *red.add((t + step) as usize);
                }
                _syncthreads();
                step >>= 1;
            }
            let tile_l = *red.add(0);
            _syncthreads();
            let mut d = t as usize;
            while d < hd {
                let mut a = *acc.add(d) * corr;
                let mut tt = 0u32;
                while tile + tt <= p && tt < bd {
                    let jj = tile + tt;
                    a += *wbuf.add(tt as usize) * *v.add(jj as usize * kv_stride + kv_base + d);
                    tt += 1;
                }
                *acc.add(d) = a;
                d += bd as usize;
            }
            if t == 0 {
                *lstate = *lstate * corr + tile_l;
                *mstate = new_m;
            }
            _syncthreads();
            tile += bd;
        }
        let linv = 1.0 / *lstate;
        let mut d = t as usize;
        while d < hd {
            *out.add(q_off + d) = *acc.add(d) * linv;
            d += bd as usize;
        }
    }

    /// Flash decode attention, position as a launch arg (regular m=1 path). Launch grid=(n_q_heads),
    /// block=128.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_decode_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        q_pos0: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        attn_decode_core(out, q, k, v, q_pos0, n_q_heads, n_kv_heads, head_dim, scale, window);
    }

    /// Flash decode attention, position from device `meta[1]` (CUDA-graph path).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_decode_dyn_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        meta: *const u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
    ) {
        attn_decode_core(out, q, k, v, *meta.add(1), n_q_heads, n_kv_heads, head_dim, scale, window);
    }

    /// Append one new token's K (or V) row into the KV cache at a device-supplied position, for
    /// CUDA-graph decode: writes `src[0..per]` to `cache[meta[1]*per ..]`. `per = n_kv_heads *
    /// head_dim`. The destination offset is computed on-device from `meta` so the captured graph
    /// stays valid as the position advances. Launch one thread per element (`grid(per)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn kv_append_dyn_f32(cache: *mut f32, src: *const f32, meta: *const u32, per: u32) {
        let i = gid();
        if i >= per {
            return;
        }
        let pos = *meta.add(1);
        *cache.add((pos * per + i) as usize) = *src.add(i as usize);
    }

    /// L2-normalize each row of `x` (`n_rows × dim`) in place, one thread per row.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn l2norm_rows_f32(x: *mut f32, n_rows: u32, dim: u32) {
        // One block per row with a shared-memory reduction (see rms_norm_f32).
        let r = _block_idx_x() as u32;
        if r >= n_rows {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let base = (r * dim) as usize;
        let mut ss = 0.0f32;
        let mut j = t;
        while j < dim {
            let v = *x.add(base + j as usize);
            ss += v * v;
            j += bd;
        }
        let red = smem_f32();
        *red.add(t as usize) = ss;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                *red.add(t as usize) += *red.add((t + step) as usize);
            }
            _syncthreads();
            step >>= 1;
        }
        let norm = math::sqrtf(*red.add(0));
        let inv = 1.0 / if norm > 1e-12 { norm } else { 1e-12 };
        let mut j = t;
        while j < dim {
            *x.add(base + j as usize) *= inv;
            j += bd;
        }
    }

    // --- Vision (gemma4v SigLIP-style ViT) kernels ------------------------------------
    //
    // See docs/GEMMA4_VISION.md. These add the few ops the text tower lacks: a 2-D NEOX
    // RoPE (separate x/y position streams), a patch-embed im2col, 3×3 average pooling, an
    // elementwise clamp (clippable linears), and a non-causal (full) attention. Everything
    // else (gemm_bf16/gemm_f32, rms_norm, gelu_tanh, scale, add) is shared with the text path.

    /// In-place **2-D NEOX RoPE** on `[n_tokens, n_heads, head_dim]` (gemma4v, theta=100).
    /// `head_dim` is split into two equal sections: dims `[0, head_dim/2)` are rotated by the
    /// x position and `[head_dim/2, head_dim)` by the y position. Within each section the
    /// rotation is NEOX ("rotate halves"): local dim `k` pairs with `k + head_dim/4`. `cos`/
    /// `sin` are `[n_tokens, head_dim/2]`, built on the host by [`rope_2d_tables`]: for a token
    /// the first `head_dim/4` columns carry the x angles and the next `head_dim/4` the y angles,
    /// so this kernel is position/theta-agnostic (the convention lives in the host table). One
    /// thread per rotated pair (`n_tokens * n_heads * head_dim/2` of them).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn rope_2d_neox_f32(
        x: *mut f32,
        cos: *const f32,
        sin: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
    ) {
        let i = gid();
        let half = head_dim / 2; // pairs per (token, head)
        if i >= n_tokens * n_heads * half {
            return;
        }
        let sec_pairs = head_dim / 4; // pairs per section
        let sec = head_dim / 2; // dims per section
        let per_tok = n_heads * half;
        let t = i / per_tok;
        let rem = i % per_tok;
        let h = rem / half;
        let pp = rem % half; // pair index within the head
        let section = pp / sec_pairs; // 0 = x, 1 = y
        let k = pp % sec_pairs; // local pair within the section
        let base = (t * n_heads * head_dim + h * head_dim) as isize;
        let d0 = (section * sec + k) as isize;
        let d1 = (section * sec + k + sec_pairs) as isize;
        let cs = (t * half + pp) as isize;
        let c = *cos.offset(cs);
        let s = *sin.offset(cs);
        let (y0, y1) = math::rope_pair(*x.offset(base + d0), *x.offset(base + d1), c, s);
        *x.offset(base + d0) = y0;
        *x.offset(base + d1) = y1;
    }

    /// Patch-embed **im2col**: flatten each non-overlapping `patch×patch` tile of an image
    /// `inp[channels, h, w]` (row-major, channel-major) into a row of `cols[n_patches,
    /// patch*patch*channels]`, ready for a GEMM against the patch-conv weight reshaped to
    /// `[n_embd, patch*patch*channels]`. The flattened input index is `c*patch*patch +
    /// kh*patch + kw` — the layout of `v.patch_embd.weight` [patch,patch,channels,n_embd]
    /// read as `[n_embd, in]` (ne0=kw fastest). Patch `p` sits at grid `(px = p % n_px,
    /// py = p / n_px)`. One thread per output element.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn im2col_patch_f32(
        cols: *mut f32,
        inp: *const f32,
        channels: u32,
        h: u32,
        w: u32,
        patch: u32,
        n_px: u32,
        n_py: u32,
    ) {
        let inner = patch * patch * channels; // per-patch flattened length
        let n_patches = n_px * n_py;
        let i = gid();
        if i >= n_patches * inner {
            return;
        }
        let p = i / inner;
        let r = i % inner;
        let c = r / (patch * patch);
        let rem = r % (patch * patch);
        let kh = rem / patch;
        let kw = rem % patch;
        let px = p % n_px;
        let py = p / n_px;
        let src_row = py * patch + kh;
        let src_col = px * patch + kw;
        let src = (c * h * w + src_row * w + src_col) as usize;
        *cols.add(i as usize) = *inp.add(src);
    }

    /// **3×3 (n_merge) average pool** over a patch grid `x[n_py, n_px, dim]` (patch index
    /// `py*n_px + px`, matching the im2col/position ordering): output `[n_py/merge,
    /// n_px/merge, dim]`, each cell the mean of its `merge×merge` block of patches per channel
    /// (gemma4v pooler). One thread per output element.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn avg_pool_2d_f32(
        out: *mut f32,
        x: *const f32,
        n_px: u32,
        n_py: u32,
        dim: u32,
        merge: u32,
    ) {
        let out_px = n_px / merge;
        let out_py = n_py / merge;
        let i = gid();
        if i >= out_px * out_py * dim {
            return;
        }
        let d = i % dim;
        let cell = i / dim;
        let ox = cell % out_px;
        let oy = cell / out_px;
        let mut acc = 0.0f32;
        let mut dy = 0u32;
        while dy < merge {
            let py = oy * merge + dy;
            let mut dx = 0u32;
            while dx < merge {
                let px = ox * merge + dx;
                acc += *x.add(((py * n_px + px) * dim + d) as usize);
                dx += 1;
            }
            dy += 1;
        }
        *out.add(i as usize) = acc / (merge * merge) as f32;
    }

    /// Elementwise `x[i] = clamp(x[i], lo, hi)` in place (gemma4v clippable linears).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn clamp_f32(x: *mut f32, lo: f32, hi: f32, n: u32) {
        let i = gid();
        if i < n {
            let i = i as isize;
            *x.offset(i) = math::clamp_one(*x.offset(i), lo, hi);
        }
    }

    /// **Non-causal (full) attention** for one sequence: every query token attends every key
    /// (`A = softmax(Qᵀ·K * scale) · V`), one thread per (query token, head). gemma4v's ViT
    /// uses scale 1.0 with no mask/window/KV-sharing. Layout `[n_tokens, n_heads, head_dim]`,
    /// `head_dim <= 128`; online (numerically stable) softmax.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn attn_full_f32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    ) {
        let i = gid();
        if i >= n_tokens * n_heads {
            return;
        }
        let t = i / n_heads;
        let h = i % n_heads;
        let hd = head_dim as usize;
        let stride = (n_heads * head_dim) as usize;
        let q_off = t as usize * stride + h as usize * head_dim as usize;

        let mut acc = [0.0f32; 128];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut j = 0u32;
        while j < n_tokens {
            let kv_off = j as usize * stride + h as usize * head_dim as usize;
            let mut dot = 0.0f32;
            let mut d = 0usize;
            while d < hd {
                dot += *q.add(q_off + d) * *k.add(kv_off + d);
                d += 1;
            }
            let s = dot * scale;
            let m_new = if s > m { s } else { m };
            let corr = math::expf(m - m_new);
            let p = math::expf(s - m_new);
            l = l * corr + p;
            let mut d = 0usize;
            while d < hd {
                acc[d] = acc[d] * corr + p * *v.add(kv_off + d);
                d += 1;
            }
            m = m_new;
            j += 1;
        }
        let inv = 1.0 / l;
        let mut d = 0usize;
        while d < hd {
            *out.add(q_off + d) = acc[d] * inv;
            d += 1;
        }
    }
}
