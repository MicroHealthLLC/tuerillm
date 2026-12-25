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
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]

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
        let row = gid();
        if row >= n_rows {
            return;
        }
        let base = (row * dim) as isize;
        let mut ss = 0.0f32;
        let mut j = 0isize;
        while (j as u32) < dim {
            let v = *x.offset(base + j);
            ss += v * v;
            j += 1;
        }
        let scale = math::rms_scale(ss, dim as f32, eps);
        let mut j = 0isize;
        while (j as u32) < dim {
            *out.offset(base + j) = *x.offset(base + j) * scale * *w.offset(j);
            j += 1;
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
}
