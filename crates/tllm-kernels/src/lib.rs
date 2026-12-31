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

pub mod ink;
#[path = "../../tllm-core/src/iq_grids.rs"]
pub mod iq_grids;
pub mod math;
pub mod mimo;

// ----------------------------------------------------------------------------
// Host face: nothing but `math` (tested in tests/golden.rs). Everything below is
// GPU-only so the host build stays stable-friendly and dependency-light.
// ----------------------------------------------------------------------------

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use crate::math;
    use core::arch::nvptx::*;

    /// Native `dp4a` decode GEMV (`mmvq_<type>_m{1,2,4,8}`, `mmvq_ids_<type>`) for the non-Q4_K-family GGUF types.
    mod mmvq;

    /// Multi-column (`m = 2..16`) decode-once `mmvq` for the IQ1/IQ2/IQ3/IQ4_XS types (`mmvqm_<type>_m{2,4,8,16}`).
    mod mmvq_mc;

    /// Int8 tensor-core GEMM from native IQ/Q5_K weights for `m = 2..64` (`mmq_<type>_nt{1,2,4,8}`).
    #[cfg(feature = "mma")]
    mod mmq_iq;

    /// Whole-matrix IQ/K -> bf16 dequant for the large-`m` `gemm_pipe` path (`dequant_iq_bf16_f32`).
    mod dequant_iq;

    /// Coalesced 16-byte-load `Q8_0` GEMV for `m <= 8` (`gemv_q8_0_v4_m{1,2,4,8}`).
    mod gemv_v4;

    /// Multi-row `Q4_0` / `Q4_1` / `NVFP4` x `ActQ8` `dp4a` GEMV for `1 <= m <= 8` (`gemv_w4_b8_f32`).
    mod w4_gemv;

    /// Multi-row `Q4_K` / `Q6_K` x `ActQ8` `dp4a` GEMV for `2 <= m <= 16` (`gemv_{q4_k,q6_k}_dp4a_m{4,8,16}_f32`).
    mod gemv_kq_rows;

    /// Bandwidth-oriented `Q4_K` / `Q6_K` x `ActQ8` `dp4a` GEMV for `1 <= m <= 16` (`gemv_{q4_k,q6_k}_v2_m{1,4,8,16}_f32`).
    mod gemv_kq_v2;

    /// Int8 tensor-core `Q4_K` x `ActQ8` GEMV for `2 <= m <= 32` (`gemv_q4_k_mma_nt{1,2,4}_f32`).
    #[cfg(feature = "mma")]
    mod gemv_kq_mma;

    /// fp16 tensor-core `Q4_K` GEMV for `9 <= m <= 32` (`gemv_q4_k_f16_nt{1,2,4}_f32`) + `actq8_to_f16_frag_f32`.
    #[cfg(feature = "mma")]
    mod gemv_kq_f16;

    /// Dequantize-to-bf16 + `cp.async`-pipelined bf16 tensor-core GEMM for large `m` (`gemm_bf16_pipe_f32`).
    #[cfg(feature = "mma")]
    mod gemm_pipe;

    /// Tensor-core FlashAttention-2 paged prefill (`flash_prefill_mma_hd{128,256,512}_f32`).
    #[cfg(feature = "mma")]
    mod flash_mma;

    /// Smem-staged, `cp.async`-pipelined int8 tensor-core GEMM for large-`m` prefill
    /// (`gemm_w8a8_tiled_*`).
    #[cfg(feature = "mma")]
    mod w8a8_tiled;

    /// Post-all-reduce hyper-connection write fused with the next readout(s) + RMSNorm
    /// (`nc_hc_write_read2_norm_f32`; FlashInfer/SGLang/vLLM AR+add+RMSNorm fusion).
    mod nc_fuse2;

    /// Gemma prefill FFN `gate_up` GEMM with fused GeGLU + `ActQ8` epilogue (`gemma_mm_*`).
    #[cfg(feature = "mma")]
    mod gemma_mm;

    /// Fused `NemoChonk` wide-residual (hyper-connection) readout / readout+RMSNorm / write mix
    /// (`nc_hc_*`), bit-identical to the eager `memcpy` + `scale` + `add_assign` chains.
    mod nc_fused;

    /// Inkling-2 kernels (`ink_*`): depth mix, short conv, L2 clip, rel-bias attention, SiTU-GLU.
    mod ink_k;

    /// Inkling-2 on-device MoE: sigmoid top-k routing + warp-per-row grouped expert GEMVs (`ink_route_f32`,
    /// `ink_moe_up_f32` with fused SiTU-GLU, `ink_moe_down_f32` with fused routed-weight sum).
    mod ink_moe;

    /// MiMo-V2 kernels (`mimo_*`): fused QKV split + RoPE + KV write, sink / sliding-window attention, sigmoid router.
    mod mimo_k;

    /// Nemotron-H Mamba-2 kernels (`nemh_*`): conv + SiLU with state, SSD recurrence, gated group RMSNorm.
    mod nemh_k;
    /// Nemotron-H fragment-ordered Q8_0 grouped MoE experts on int8 tensor cores (`nemh_moe_up_f32`, `nemh_moe_down_f32`).
    #[cfg(feature = "mma")]
    mod nemh_moe;
    /// Nemotron-H tensor-core SSD chunk-state / chunk-scan kernels (`nemh_ssd_state_tc`, `nemh_ssd_scan_tc`).
    #[cfg(feature = "mma")]
    mod nemh_ssd;

    /// NVIDIA Dory2.0 kernels (`dory_*`): grouped-value-head Gated DeltaProduct recurrence with state
    /// snapshots, loop-conditioning FiLM norm / re-entry / gated residual / loop state update.
    mod dory_k;

    /// Qwen4-35B-A3B kernels (`q4_*`): hyper-connection mix / combine, n-gram PLE gate + dilated conv, Gated-DeltaNet
    /// conv / scan / gated norm, softmax top-k router, expert GEMVs, gated GQA attention with optional QSA key lists,
    /// QSA indexer (pooled keys, scoring, top-k selection).
    #[macro_use]
    mod q4_k;

    /// Ling (`bailingmoe3`) kernels (`ling_*`: KDA conv / scan, group-limited router, clamped expert GEMVs) and the
    /// reusable absorbed-MLA kernels over a paged latent pool (`mla_*`).
    mod ling_k;

    /// DeepSeek-V4.1-Flash kernels (`dsv4_*`): hyper-connection Sinkhorn mix / pre / post, YaRN RoPE rows, KV compressor,
    /// lightning-indexer scoring + exact top-k, sink attention over window + selected compressed rows, sqrt-softplus
    /// router, Engram gate.
    mod dsv4_k;
    /// Qwen4 expert-grouped prefill MoE on int8 tensor cores (`mma.sync.m16n8k16`).
    #[cfg(feature = "mma")]
    mod q4_mma;

    /// Fused BF16 1-stage & 2-stage PCIe all-reduce, row deinterleavers, `[gate; up]` split+act,
    /// `argmax_rows_val_f32`, and on-GPU Gumbel-Max sampling.
    mod fused_ops;
    /// NCCL-LL-protocol one-shot BF16 all-reduce over pinned host or peer VRAM (`ll_allreduce_bf16`).
    mod ll_allreduce;

    /// Gemma 4 decode kernels (`gemma_k_*`: FlashInfer-style split-KV decode attention, ...).
    mod gemma_k;
    /// Multi-row `Q8_0` GEMV for speculative verify / draft rows (`glim_mmvq_*`, llama.cpp mmvq port).
    mod glim_mmvq;
    /// Grouped MoE expert GEMV for multi-user decode (llama.cpp `mmvq` ids + vLLM `moe_align`).
    mod moe_grouped;
    /// Device-resident cross-rank greedy pick for the `NemoChonk` MTP draft chain (`nc_mtp_*`).
    mod nc_graph;
    /// Exact device sampling reduction: max / sum-exps / complete top prefix / Gumbel winner
    /// per row (`sample_candidates_f32`, FlashInfer `sampling.cuh` + vLLM v1 sampler port).
    mod sample_k;
    /// Speculative decoding: `DFlash2` draft-head top-K pack + on-device selector walk (`spec_k_*`).
    mod spec_k;

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        // No unwinding on device; trap the thread.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — NVPTX trap intrinsic for fatal GPU kernel invariant failure
        unsafe { trap() }
    }

    /// Global thread id along x (grid is launched 1-D).
    #[inline(always)]
    unsafe fn gid() -> u32 {
        _block_idx_x() as u32 * _block_dim_x() as u32 + _thread_idx_x() as u32
    }

    /// Fully unroll a `0..lim` loop (`lim <= 8`) with constant per-iteration indices.
    macro_rules! dec_unroll8 {
        ($v:ident, $lim:expr, $body:block) => {{
            { let $v: usize = 0; if $v < $lim $body }
            { let $v: usize = 1; if $v < $lim $body }
            { let $v: usize = 2; if $v < $lim $body }
            { let $v: usize = 3; if $v < $lim $body }
            { let $v: usize = 4; if $v < $lim $body }
            { let $v: usize = 5; if $v < $lim $body }
            { let $v: usize = 6; if $v < $lim $body }
            { let $v: usize = 7; if $v < $lim $body }
        }};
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

    /// Max `v` across the 32 lanes of a warp (for activation quantization `amax`).
    #[inline(always)]
    unsafe fn warp_max_f32(v: f32) -> f32 {
        let mut mx = v;
        let mut off = 16u32;
        while off > 0 {
            let other_bits: u32;
            core::arch::asm!(
                "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
                o = out(reg32) other_bits,
                a = in(reg32) mx.to_bits(),
                d = in(reg32) off,
            );
            let o = f32::from_bits(other_bits);
            if o > mx {
                mx = o;
            }
            off >>= 1;
        }
        mx
    }

    /// Sum `v` across the 32 lanes of a warp (i32).
    #[inline(always)]
    unsafe fn warp_sum_i32(v: i32) -> i32 {
        let mut acc = v;
        let mut off = 16u32;
        while off > 0 {
            let other: i32;
            core::arch::asm!(
                "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
                o = out(reg32) other,
                a = in(reg32) acc,
                d = in(reg32) off,
            );
            acc += other;
            off >>= 1;
        }
        acc
    }

    /// Sum `v` across an 8-lane sub-warp (`lane & 7` in `0..8`).
    #[inline(always)]
    unsafe fn subwarp8_sum_i32(v: i32) -> i32 {
        let mut acc = v;
        let mut off = 4u32;
        while off > 0 {
            let other: i32;
            core::arch::asm!(
                "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
                o = out(reg32) other,
                a = in(reg32) acc,
                d = in(reg32) off,
            );
            acc += other;
            off >>= 1;
        }
        acc
    }

    /// Hardware 4-way signed INT8 dot-product accumulate (`dp4a.s32.s32`, sm_61+ / Turing→Blackwell).
    #[inline(always)]
    unsafe fn dp4a_s32(a: u32, b: u32, c: i32) -> i32 {
        let out: i32;
        core::arch::asm!(
            "dp4a.s32.s32 {d}, {a}, {b}, {c};",
            d = out(reg32) out,
            a = in(reg32) a,
            b = in(reg32) b,
            c = in(reg32) c,
        );
        out
    }

    /// Alignment-safe 4-byte little-endian pack (fallback for arbitrary unaligned pointers).
    #[allow(dead_code)]
    #[inline(always)]
    unsafe fn pack4_u8(p: *const u8) -> u32 {
        (*p as u32) | ((*p.add(1) as u32) << 8) | ((*p.add(2) as u32) << 16) | ((*p.add(3) as u32) << 24)
    }

    /// Hardware 4-byte aligned read-only global load (`ld.global.nc.b32`) — 1 instruction instead of 4× `ld.global.b8`.
    #[inline(always)]
    unsafe fn ld_nc_u32(ptr: *const u8) -> u32 {
        let out: u32;
        core::arch::asm!(
            "ld.global.nc.b32 {o}, [{p}];",
            o = out(reg32) out,
            p = in(reg64) ptr,
            options(readonly, nostack),
        );
        out
    }

    #[inline(always)]
    unsafe fn ld_nc_f32(ptr: *const u8) -> f32 {
        f32::from_bits(ld_nc_u32(ptr))
    }

    #[inline(always)]
    unsafe fn ld_nc_i32(ptr: *const u8) -> i32 {
        ld_nc_u32(ptr) as i32
    }

    /// Hardware 2-byte aligned FP16 load + native `cvt.f32.f16` conversion (2 instructions vs 25-op software branch!).
    #[inline(always)]
    unsafe fn ld_nc_f16_as_f32(ptr: *const u8) -> f32 {
        let bits: u32;
        core::arch::asm!(
            "{{ .reg .b16 %h; .reg .f32 %f; ld.global.nc.b16 %h, [{p}]; cvt.f32.f16 %f, %h; mov.b32 {o}, %f; }}",
            o = out(reg32) bits,
            p = in(reg64) ptr,
            options(readonly, nostack),
        );
        f32::from_bits(bits)
    }

    /// `llama.cpp` `get_int_b2`: load 4 bytes at any 2-byte-aligned address (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`)
    /// using two `ld.global.nc.u16` + 1-cycle `bfi.b32`.
    #[inline(always)]
    unsafe fn ld_u32_b2_nc(ptr: *const u8) -> u32 {
        let out: u32;
        core::arch::asm!(
            "{{ .reg .b32 %lo, %hi; ld.global.nc.u16 %lo, [{p}]; ld.global.nc.u16 %hi, [{p}+2]; bfi.b32 {o}, %hi, %lo, 16, 16; }}",
            o = out(reg32) out,
            p = in(reg64) ptr,
            options(readonly, nostack),
        );
        out
    }

    /// Load 4 bytes at ANY byte alignment (`MXFP4` 17-byte blocks) using aligned `ld.global.nc.b32` +
    /// hardware funnel shift `shf.r.clamp.b32` (never crosses into a new 4-byte word when `rem == 0`).
    #[inline(always)]
    unsafe fn ld_u32_unaligned_nc(ptr: *const u8) -> u32 {
        let addr = ptr as usize;
        let base = (addr & !3usize) as *const u8;
        let rem = (addr & 3usize) as u32;
        let lo = ld_nc_u32(base);
        if rem == 0 {
            lo
        } else {
            let hi = ld_nc_u32(base.add(4));
            let shift = rem * 8;
            let out: u32;
            core::arch::asm!(
                "shf.r.clamp.b32 {o}, {lo}, {hi}, {sh};",
                o = out(reg32) out,
                lo = in(reg32) lo,
                hi = in(reg32) hi,
                sh = in(reg32) shift,
                options(pure, nomem, nostack),
            );
            out
        }
    }

    /// Pure-register `MXFP4` E2M1 × 2 lookup (`[-12..+12]`) for 4 packed nibbles (`n0, n1, n2, n3` in low 4 bits
    /// of each byte of `nibs4`), avoiding `.local` / `.const` table loads completely!
    #[inline(always)]
    fn mxfp4_pack4_x2_from_low_nibbles(nibs4: u32) -> u32 {
        const LUT_POS_X2: u64 = 0x0c08_0604_0302_0100;
        #[inline(always)]
        fn one(b: u32) -> u32 {
            let mag = ((LUT_POS_X2 >> ((b & 7) * 8)) & 0xff) as i32;
            let v = if (b & 8) != 0 { -mag } else { mag };
            (v as i8 as u8) as u32
        }
        one(nibs4) | (one(nibs4 >> 8) << 8) | (one(nibs4 >> 16) << 16) | (one(nibs4 >> 24) << 24)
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

    /// Ampere+ (`sm_80+`) `i8mm` INT8 Tensor-Core `m16n8k32` (`D = A · B`, `.s32.s8.s8.s32`).
    #[cfg(feature = "mma")]
    #[inline(always)]
    unsafe fn mma_m16n8k32_s8(a: [u32; 4], b: [u32; 2]) -> [i32; 4] {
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

    /// Fully unroll a `0..lim` loop (`lim <= 8`, a constant) so per-iteration array indices are
    /// compile-time constants and accumulator arrays stay in registers (LLVM's unroller gives up
    /// on the larger nested `RT × NT × 4` nests and spills them to local memory otherwise).
    #[cfg(feature = "mma")]
    macro_rules! unroll8 {
        ($v:ident, $lim:expr, $body:block) => {{
            { let $v: usize = 0; if $v < $lim $body }
            { let $v: usize = 1; if $v < $lim $body }
            { let $v: usize = 2; if $v < $lim $body }
            { let $v: usize = 3; if $v < $lim $body }
            { let $v: usize = 4; if $v < $lim $body }
            { let $v: usize = 5; if $v < $lim $body }
            { let $v: usize = 6; if $v < $lim $body }
            { let $v: usize = 7; if $v < $lim $body }
        }};
    }

    /// Load one `m16n8k32` int8 A-fragment pair for weight row `wrow` at K-block `blk`:
    /// returns `(k = tig*4..+3, k = 16 + tig*4..+3)` packed s8 words and the block's f32 scale.
    /// `Q8_0 (8)`: 34-byte blocks `{f16 d, i8[32]}`; `MXFP4 (39)`: 17-byte `{e8m0, nibbles[16]}`
    /// expanded to exact `2 × E2M1` int8 with scale `d / 2`.
    #[cfg(feature = "mma")]
    #[inline(always)]
    unsafe fn w8a8_load_a(wrow: *const u8, blk: usize, tig: u32, ty: u32) -> (u32, u32, f32) {
        if ty == 39 {
            let wb = wrow.add(blk * 17);
            let raw = ld_u32_unaligned_nc(wb.add(1 + (tig as usize) * 4));
            (
                mxfp4_pack4_x2_from_low_nibbles(raw & 0x0f0f_0f0f),
                mxfp4_pack4_x2_from_low_nibbles((raw >> 4) & 0x0f0f_0f0f),
                0.5 * math::e8m0_to_f32(*wb),
            )
        } else {
            let wb = wrow.add(blk * 34);
            (
                ld_u32_b2_nc(wb.add(2 + (tig as usize) * 4)),
                ld_u32_b2_nc(wb.add(18 + (tig as usize) * 4)),
                ld_nc_f16_as_f32(wb),
            )
        }
    }

    /// W8A8 int8 tensor-core GEMM core: `y[m, n_out] = x[m, n_in] · Wᵀ` with `Q8_0` / `MXFP4`
    /// weights and `ActQ8` (40-byte `{f32 d, i32 sum, i8[32]}`) pre-quantized activations.
    ///
    /// Orientation is swapped versus a classic GEMM: the WEIGHT rows are the `mma` M side
    /// (16 output features per tile) and the TOKENS are the N side (8 per tile), so one weight
    /// fragment, loaded straight from global memory exactly once, feeds `NT` token tiles. That
    /// makes small-batch decode (`m = 9..64`) read each weight once at near-GEMV bandwidth while
    /// the math runs on int8 tensor cores, and large `m` reuse each fragment `NT` times.
    ///
    /// CTA = 8 warps. Warp `w` owns row group `w % RG` (`RT` row tiles of 16) and K-split slice
    /// `w / RG` of `KS = 8 / RG` (interleaved by 32-wide block so neighbouring warps read
    /// neighbouring bytes); split-K partials are reduced through shared memory.
    /// Launch: `block = (256, 1, 1)`, `grid = (ceil(n_out / (RG*RT*16)), ceil(m / (NT*8)), 1)`.
    #[cfg(feature = "mma")]
    #[inline(always)]
    unsafe fn w8a8_mma_core<const RG: u32, const RT: usize, const NT: usize, const PF: bool>(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        m: u32,
        n_in: u32,
        n_out: u32,
        ty: u32,
        red: *mut f32,
        tok_base: u32,
        rows: *const u32,
        row_start: u32,
        act_div: u32,
        mode: u32,
    ) {
        // Token mapping. `rows == null`: token `t` (< m) reads activation row `t`, writes output
        // row `t`. Otherwise (MoE expert tile) `t` is a tile-local slot `j < m` at sorted position
        // `pos = row_start + j` holding pair `p = rows[pos]`: mode 0 reads activation row
        // `p / act_div` and writes row `pos`; mode 1 reads row `pos` and writes row `p`.
        let map_tok = |t: u32| -> (bool, usize, usize) {
            if t >= m {
                return (false, 0, 0);
            }
            if rows.is_null() {
                return (true, t as usize, t as usize);
            }
            let pos = row_start + t;
            let pr = *rows.add(pos as usize);
            if mode == 0 {
                (true, (pr / act_div) as usize, pos as usize)
            } else {
                (true, pos as usize, pr as usize)
            }
        };
        let ks_n: u32 = 8 / RG;
        let tid = _thread_idx_x() as u32;
        let wid = tid >> 5;
        let lane = tid & 31;
        let group = lane >> 2;
        let tig = lane & 3;
        let rg = wid % RG;
        let ks = wid / RG;
        let rows_cta = RG * (RT as u32) * 16;
        let row_base = _block_idx_x() as u32 * rows_cta + rg * (RT as u32) * 16;
        let nblk = (n_in >> 5) as usize;
        let row_bytes = if ty == 39 { nblk * 17 } else { nblk * 34 };

        // Per row-tile weight row pointers (clamped to row 0 when out of range; masked below).
        let mut wlo = [w; RT];
        let mut whi = [w; RT];
        let mut vlo = [false; RT];
        let mut vhi = [false; RT];
        unroll8!(rt, RT, {
            let r_lo = row_base + (rt as u32) * 16 + group;
            let r_hi = r_lo + 8;
            vlo[rt] = r_lo < n_out;
            vhi[rt] = r_hi < n_out;
            if vlo[rt] {
                wlo[rt] = w.add(r_lo as usize * row_bytes);
            }
            if vhi[rt] {
                whi[rt] = w.add(r_hi as usize * row_bytes);
            }
        });
        // Per token-tile activation row pointers: B operand row (`group`) + the two scale rows.
        let stride = nblk * 40;
        let mut xb = [x_act; NT];
        let mut vb = [false; NT];
        let mut xs0 = [x_act; NT];
        let mut xs1 = [x_act; NT];
        let mut vs0 = [false; NT];
        let mut vs1 = [false; NT];
        let mut o0 = [0usize; NT];
        let mut o1 = [0usize; NT];
        unroll8!(nt, NT, {
            let tb = tok_base + (nt as u32) * 8;
            let (v_b, a_b, _) = map_tok(tb + group);
            let (v_0, a_0, w_0) = map_tok(tb + tig * 2);
            let (v_1, a_1, w_1) = map_tok(tb + tig * 2 + 1);
            vb[nt] = v_b;
            vs0[nt] = v_0;
            vs1[nt] = v_1;
            o0[nt] = w_0;
            o1[nt] = w_1;
            if v_b {
                xb[nt] = x_act.add(a_b * stride);
            }
            if v_0 {
                xs0[nt] = x_act.add(a_0 * stride);
            }
            if v_1 {
                xs1[nt] = x_act.add(a_1 * stride);
            }
        });

        let mut acc = [[[0.0f32; 4]; NT]; RT];
        let mut blk = ks as usize;
        let kstep = ks_n as usize;
        // Load every fragment + scale of K-block `$blk` (weights for RT row tiles, activations for
        // NT token tiles) into registers.
        macro_rules! load_frags {
            ($blk:expr) => {{
                let blk_l: usize = $blk;
                let mut a = [[0u32; 4]; RT];
                let mut sw = [[0.0f32; 2]; RT];
                unroll8!(rt, RT, {
                    if vlo[rt] {
                        let (lo0, lo1, d) = w8a8_load_a(wlo[rt], blk_l, tig, ty);
                        a[rt][0] = lo0;
                        a[rt][2] = lo1;
                        sw[rt][0] = d;
                    }
                    if vhi[rt] {
                        let (hi0, hi1, d) = w8a8_load_a(whi[rt], blk_l, tig, ty);
                        a[rt][1] = hi0;
                        a[rt][3] = hi1;
                        sw[rt][1] = d;
                    }
                });
                let boff = blk_l * 40;
                let mut bf = [[0u32; 2]; NT];
                let mut sx = [[0.0f32; 2]; NT];
                unroll8!(nt, NT, {
                    if vb[nt] {
                        let p = xb[nt].add(boff + 8 + (tig as usize) * 4);
                        bf[nt] = [ld_nc_u32(p), ld_nc_u32(p.add(16))];
                    }
                    if vs0[nt] {
                        sx[nt][0] = ld_nc_f32(xs0[nt].add(boff));
                    }
                    if vs1[nt] {
                        sx[nt][1] = ld_nc_f32(xs1[nt].add(boff));
                    }
                });
                (a, sw, bf, sx)
            }};
        }
        macro_rules! mma_frags {
            ($f:expr) => {{
                let (a, sw, bf, sx) = $f;
                unroll8!(nt, NT, {
                    unroll8!(rt, RT, {
                        let d = mma_m16n8k32_s8(a[rt], bf[nt]);
                        let acc_t = &mut acc[rt][nt];
                        acc_t[0] += (d[0] as f32) * (sw[rt][0] * sx[nt][0]);
                        acc_t[1] += (d[1] as f32) * (sw[rt][0] * sx[nt][1]);
                        acc_t[2] += (d[2] as f32) * (sw[rt][1] * sx[nt][0]);
                        acc_t[3] += (d[3] as f32) * (sw[rt][1] * sx[nt][1]);
                    });
                });
            }};
        }
        if PF {
            // Software pipeline: block `blk + KS`'s loads are in flight while `blk`'s mmas issue.
            if blk < nblk {
                let mut cur = load_frags!(blk);
                while blk < nblk {
                    let nb = blk + kstep;
                    let nxt = if nb < nblk { load_frags!(nb) } else { cur };
                    mma_frags!(cur);
                    cur = nxt;
                    blk = nb;
                }
            }
        } else {
            while blk < nblk {
                mma_frags!(load_frags!(blk));
                blk += kstep;
            }
        }

        // Split-K reduction through shared memory: warps `ks >= 1` park partials, `ks == 0` sums.
        if ks_n > 1 {
            if ks > 0 {
                unroll8!(rt, RT, {
                    unroll8!(nt, NT, {
                        unroll8!(i, 4, {
                            let idx =
                                (((((ks - 1) * RG + rg) as usize * RT + rt) * NT + nt) * 4 + i) * 32 + lane as usize;
                            *red.add(idx) = acc[rt][nt][i];
                        });
                    });
                });
            }
            _syncthreads();
            if ks > 0 {
                return;
            }
            let mut kk = 1u32;
            while kk < ks_n {
                unroll8!(rt, RT, {
                    unroll8!(nt, NT, {
                        unroll8!(i, 4, {
                            let idx =
                                (((((kk - 1) * RG + rg) as usize * RT + rt) * NT + nt) * 4 + i) * 32 + lane as usize;
                            acc[rt][nt][i] += *red.add(idx);
                        });
                    });
                });
                kk += 1;
            }
        }

        unroll8!(rt, RT, {
            let r_lo = row_base + (rt as u32) * 16 + group;
            unroll8!(nt, NT, {
                let v = acc[rt][nt];
                let no = n_out as usize;
                if r_lo < n_out {
                    if vs0[nt] {
                        *y.add(o0[nt] * no + r_lo as usize) = v[0];
                    }
                    if vs1[nt] {
                        *y.add(o1[nt] * no + r_lo as usize) = v[1];
                    }
                }
                if r_lo + 8 < n_out {
                    if vs0[nt] {
                        *y.add(o0[nt] * no + (r_lo + 8) as usize) = v[2];
                    }
                    if vs1[nt] {
                        *y.add(o1[nt] * no + (r_lo + 8) as usize) = v[3];
                    }
                }
            });
        });
    }

    macro_rules! w8a8_kernel {
        ($name:ident, $rg:expr, $rt:expr, $nt:expr, $pf:expr) => {
            /// See [`w8a8_mma_core`]. Launch `block = 256`,
            /// `grid = (ceil(n_out / (RG*RT*16)), ceil(m / (NT*8)), 1)`.
            #[cfg(feature = "mma")]
            #[no_mangle]
            pub unsafe extern "ptx-kernel" fn $name(
                y: *mut f32,
                w: *const u8,
                x_act: *const u8,
                m: u32,
                n_in: u32,
                n_out: u32,
                ty: u32,
            ) {
                let sm_ptr: u64;
                core::arch::asm!(
                    ".shared .align 16 .b8 tllm_w8a8_smem[32768];",
                    "cvta.shared.u64 {0}, tllm_w8a8_smem;",
                    out(reg64) sm_ptr,
                );
                w8a8_mma_core::<{ $rg }, { $rt }, { $nt }, { $pf }>(
                    y,
                    w,
                    x_act,
                    m,
                    n_in,
                    n_out,
                    ty,
                    sm_ptr as *mut f32,
                    _block_idx_y() as u32 * ($nt as u32) * 8,
                    core::ptr::null(),
                    0,
                    1,
                    0,
                );
            }
        };
    }
    // Decode / small batch: 16 rows per CTA, K split 8 ways across the warps.
    w8a8_kernel!(gemm_w8a8_r16_t8, 1, 1, 1, true);
    w8a8_kernel!(gemm_w8a8_r16_t16, 1, 1, 2, true);
    w8a8_kernel!(gemm_w8a8_r16_t32, 1, 1, 4, true);
    w8a8_kernel!(gemm_w8a8_r16_t64, 1, 1, 8, true);
    // Medium: 32 rows (2 row groups × 1 tile), K split 4 ways.
    w8a8_kernel!(gemm_w8a8_r32_t64, 2, 1, 8, true);
    // Prefill: 128 rows (4 row groups × 2 tiles), K split 2 ways, 64 tokens per CTA.
    w8a8_kernel!(gemm_w8a8_r128_t64, 4, 2, 8, false);
    // Prefill, no split-K: 256 rows (8 row groups × 2 tiles), 32 tokens per CTA.
    w8a8_kernel!(gemm_w8a8_r256_t32, 8, 2, 4, false);

    /// MoE expert-tiled W8A8 GEMM (vLLM `fused_moe` style). Tile `blockIdx.y` covers up to 32
    /// pairs of one local expert: `tiles[3*t] = local expert` (`u32::MAX` = unused tile),
    /// `tiles[3*t+1]` = start in the expert-sorted pair list `sorted`, `tiles[3*t+2]` = count.
    /// `w_ptrs[e]` = expert `e`'s weight base. Mode 0 (up/gate): activation row = pair / `act_div`,
    /// output row = sorted position. Mode 1 (down): activation row = sorted position, output
    /// row = pair. Launch `block = 256`, `grid = (ceil(n_out / 256), max_tiles, 1)`.
    #[cfg(feature = "mma")]
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_w8a8_r256_t32(
        y: *mut f32,
        w_ptrs: *const u64,
        x_act: *const u8,
        sorted: *const u32,
        tiles: *const u32,
        n_in: u32,
        n_out: u32,
        ty: u32,
        act_div: u32,
        mode: u32,
    ) {
        let sm_ptr: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_moe_w8a8_smem[16];",
            "cvta.shared.u64 {0}, tllm_moe_w8a8_smem;",
            out(reg64) sm_ptr,
        );
        let t = _block_idx_y() as usize;
        let e = *tiles.add(3 * t);
        if e == u32::MAX {
            return;
        }
        let start = *tiles.add(3 * t + 1);
        let cnt = *tiles.add(3 * t + 2);
        let w = *w_ptrs.add(e as usize) as *const u8;
        w8a8_mma_core::<8, 2, 4, true>(
            y,
            w,
            x_act,
            cnt,
            n_in,
            n_out,
            ty,
            sm_ptr as *mut f32,
            0,
            sorted,
            start,
            act_div,
            mode,
        );
    }

    /// Build expert-sorted MoE tiles for [`moe_w8a8_r256_t32`] / `moe_w8a8_tiled_128x32` from
    /// `top_ids[n_pairs]` (pair = token * top_k + slot). Only experts in
    /// `[exp_start, exp_start + exp_count)` (`exp_count <= 1024`) are kept. Writes
    /// `sorted[0..local_pairs]` grouped by expert, `tiles[3 * max_tiles]` (unused tiles get
    /// expert `u32::MAX`), and optional `*n_local_out = local_pairs`. Launch `grid = 1`, `block = 1024`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_build_tiles_u32(
        sorted: *mut u32,
        tiles: *mut u32,
        n_local_out: *mut u32,
        top_ids: *const u32,
        n_pairs: u32,
        exp_start: u32,
        exp_count: u32,
        max_tiles: u32,
    ) {
        let sm_ptr: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_moe_tiles_smem[8192];",
            "cvta.shared.u64 {0}, tllm_moe_tiles_smem;",
            out(reg64) sm_ptr,
        );
        let counts = sm_ptr as *mut u32;
        let cursor = counts.add(1024);
        let tid = _thread_idx_x() as u32;
        let ec = if exp_count < 1024 { exp_count } else { 1024 };
        let mut i = tid;
        while i < ec {
            *counts.add(i as usize) = 0;
            i += 1024;
        }
        let mut i = tid;
        while i < max_tiles {
            *tiles.add(3 * i as usize) = u32::MAX;
            i += 1024;
        }
        _syncthreads();
        let mut p = tid;
        while p < n_pairs {
            let e = *top_ids.add(p as usize);
            if e >= exp_start && e - exp_start < ec {
                let c = counts.add((e - exp_start) as usize);
                core::arch::asm!("red.add.u32 [{ptr}], 1;", ptr = in(reg64) c, options(nostack));
            }
            p += 1024;
        }
        _syncthreads();
        if tid == 0 {
            let mut off = 0u32;
            let mut ti = 0u32;
            let mut e = 0u32;
            while e < ec {
                let c = *counts.add(e as usize);
                *cursor.add(e as usize) = off;
                let mut j = 0u32;
                while j < c && ti < max_tiles {
                    let n = if c - j < 32 { c - j } else { 32 };
                    *tiles.add(3 * ti as usize) = e;
                    *tiles.add(3 * ti as usize + 1) = off + j;
                    *tiles.add(3 * ti as usize + 2) = n;
                    ti += 1;
                    j += 32;
                }
                off += c;
                e += 1;
            }
            if !n_local_out.is_null() {
                *n_local_out = off;
            }
        }
        _syncthreads();
        let mut p = tid;
        while p < n_pairs {
            let e = *top_ids.add(p as usize);
            if e >= exp_start && e - exp_start < ec {
                let c = cursor.add((e - exp_start) as usize);
                let slot: u32;
                core::arch::asm!(
                    "atom.add.u32 {old}, [{ptr}], 1;",
                    old = out(reg32) slot,
                    ptr = in(reg64) c,
                    options(nostack),
                );
                *sorted.add(slot as usize) = p;
            }
            p += 1024;
        }
    }

    /// MoE expert activation over `n` elements: `x = act(x) * up` (`up != null`) or `x = act(x)`.
    /// `act_kind 2`: squared ReLU (soft-capped at `clamp` when `clamp > 0`), else SiLU.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_act_f32(x: *mut f32, up: *const f32, n: u32, act_kind: u32, clamp: f32) {
        let i = gid();
        if i >= n {
            return;
        }
        let g = *x.add(i as usize);
        let a = if act_kind == 2 {
            let rv = if g > 0.0 { g } else { 0.0 };
            let sq = rv * rv;
            if clamp > 0.0 {
                math::softcap_one(sq, clamp)
            } else {
                sq
            }
        } else {
            g / (1.0 + math::expf(-g))
        };
        *x.add(i as usize) = if up.is_null() { a } else { a * *up.add(i as usize) };
    }

    /// MoE combine: `out[t, d] += sum_s top_w[t*k+s] * ypair[(t*k+s), d]` over local-expert pairs.
    /// Launch `grid = (ceil(dim / 256), t_n, 1)`, `block = 256`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_pair_reduce_f32(
        out: *mut f32,
        ypair: *const f32,
        top_ids: *const u32,
        top_w: *const f32,
        exp_start: u32,
        exp_count: u32,
        top_k: u32,
        dim: u32,
    ) {
        let d = _block_idx_x() as u32 * 256 + _thread_idx_x() as u32;
        if d >= dim {
            return;
        }
        let t = _block_idx_y() as usize;
        let k = top_k as usize;
        let mut acc = 0.0f32;
        let mut s = 0usize;
        while s < k {
            let p = t * k + s;
            let e = *top_ids.add(p);
            if e >= exp_start && e - exp_start < exp_count {
                acc += *top_w.add(p) * *ypair.add(p * dim as usize + d as usize);
            }
            s += 1;
        }
        *out.add(t * dim as usize + d as usize) += acc;
    }

    /// Native Ampere/Ada (`sm_80+`) `i8mm` INT8 Tensor-Core `64×64×32` GEMM (`mma.sync.aligned.m16n8k32.s32.s8.s8.s32`)
    /// for `Q8_0 (8)` and `MXFP4 (39)` (`n_in % 32 == 0`).
    /// - Quantizes `x[64, 32]` to symmetric `s8` + `f32` scale on the fly in registers (zero extra launches or VRAM!).
    /// - Loads `W[64, 32]` with 8-lane coalesced 32-bit loads (`ld_u32_b2_nc` / `ld_u32_unaligned_nc`).
    /// - Stages into odd-stride (`9 u32` = `36 B`) shared memory with ZERO shared-memory bank conflicts!
    /// Launch: `block = (128, 1, 1)`, `grid = (ceil(n_out / 64), ceil(m / 64), 1)`.
    #[cfg(feature = "mma")]
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_int8_mma_tiled_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
        ggml_type: u32,
    ) {
        let sm_ptr: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_i8mma_smem[5120];",
            "cvta.shared.u64 {0}, tllm_i8mma_smem;",
            out(reg64) sm_ptr,
        );
        let smem_a_u32 = sm_ptr as *mut u32; // [64 * 9] = 576 u32
        let smem_b_u32 = smem_a_u32.add(576); // [64 * 9] = 576 u32
        let smem_sa = smem_b_u32.add(576) as *mut f32; // [64] f32
        let smem_sb = smem_sa.add(64); // [64] f32

        let tid = _thread_idx_x() as u32; // 0..128
        let wid = tid >> 5; // 0..4
        let lane = tid & 31; // 0..32
        let warp_m = wid >> 1; // 0..2
        let warp_n = wid & 1; // 0..2
        let group = lane >> 2; // 0..8
        let tig = lane & 3; // 0..4

        let row_grp = tid >> 3; // 0..16 (16 rows per pass, 8 lanes per row!)
        let sub_lane = tid & 7; // 0..8

        let block_row = _block_idx_y() as u32 * 64;
        let block_col = _block_idx_x() as u32 * 64;
        let nblk = n_in >> 5;

        let mut acc = [[[0.0f32; 4]; 4]; 2];

        let mut kt = 0u32;
        while kt < nblk {
            let k0 = kt * 32;

            // 1. Coalesced `x[64, 32]` load + on-the-fly warp symmetric int8 quantization!
            let gk_a = k0 + lane;
            let mut step = 0u32;
            while step < 16 {
                let r = wid + step * 4;
                let gr = block_row + r;
                let xv = if gr < m { *x.add(gr as usize * (n_in as usize) + gk_a as usize) } else { 0.0 };
                let av = if xv < 0.0 { -xv } else { xv };
                let amax = warp_max_f32(av);
                let dx = if amax > 0.0 { amax * (1.0 / 127.0) } else { 0.0 };
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let sc = xv * inv;
                let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
                if qi > 127 {
                    qi = 127;
                } else if qi < -127 {
                    qi = -127;
                }
                let byte_u = (qi as i8 as u8) as u32;
                // Pack 4 consecutive lanes (`tig = 0..4`) into 1 `u32` via butterfly shuffles:
                let b1: u32;
                let b2: u32;
                core::arch::asm!(
                    "shfl.sync.bfly.b32 {o1}, {iv}, 1, 0x1f, 0xffffffff;",
                    o1 = out(reg32) b1,
                    iv = in(reg32) byte_u,
                );
                let pair16 = byte_u | (b1 << 8);
                core::arch::asm!(
                    "shfl.sync.bfly.b32 {o2}, {iv}, 2, 0x1f, 0xffffffff;",
                    o2 = out(reg32) b2,
                    iv = in(reg32) pair16,
                );
                if tig == 0 {
                    *smem_a_u32.add((r * 9 + group) as usize) = (pair16 & 0xffff) | ((b2 & 0xffff) << 16);
                }
                if lane == 0 {
                    *smem_sa.add(r as usize) = dx;
                }
                step += 1;
            }

            // 2. Coalesced 8-lanes-per-row load of `W[64, 32]` -> `smem_b_u32[64, 9]` + `smem_sb[64]`.
            let mut s = 0u32;
            while s < 4 {
                let c_row = row_grp + s * 16;
                let gc = block_col + c_row;
                if gc < n_out {
                    if ggml_type == 39 {
                        let wblk = w.add((gc as usize * (nblk as usize) + kt as usize) * 17);
                        let raw4 = ld_u32_unaligned_nc(wblk.add(1 + ((sub_lane & 3) as usize) * 4));
                        let nibs = if sub_lane < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                        *smem_b_u32.add((c_row * 9 + sub_lane) as usize) = mxfp4_pack4_x2_from_low_nibbles(nibs);
                        if sub_lane == 0 {
                            *smem_sb.add(c_row as usize) = 0.5 * math::e8m0_to_f32(*wblk);
                        }
                    } else {
                        let wblk = w.add((gc as usize * (nblk as usize) + kt as usize) * 34);
                        *smem_b_u32.add((c_row * 9 + sub_lane) as usize) =
                            ld_u32_b2_nc(wblk.add(2 + (sub_lane as usize) * 4));
                        if sub_lane == 0 {
                            *smem_sb.add(c_row as usize) = ld_nc_f16_as_f32(wblk);
                        }
                    }
                } else {
                    *smem_b_u32.add((c_row * 9 + sub_lane) as usize) = 0;
                    if sub_lane == 0 {
                        *smem_sb.add(c_row as usize) = 0.0;
                    }
                }
                s += 1;
            }

            _syncthreads();

            // 3. Issue `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` across `2 × 4` warp sub-tiles!
            let mut im = 0usize;
            while im < 2 {
                let r0 = warp_m * 32 + (im as u32) * 16;
                let ar0 = (r0 + group) * 9;
                let ar1 = (r0 + group + 8) * 9;
                let a = [
                    *smem_a_u32.add((ar0 + tig) as usize),
                    *smem_a_u32.add((ar1 + tig) as usize),
                    *smem_a_u32.add((ar0 + tig + 4) as usize),
                    *smem_a_u32.add((ar1 + tig + 4) as usize),
                ];
                let sa0 = *smem_sa.add((r0 + group) as usize);
                let sa1 = *smem_sa.add((r0 + group + 8) as usize);

                let mut jn = 0usize;
                while jn < 4 {
                    let c0 = warp_n * 32 + (jn as u32) * 8;
                    let bc0 = (c0 + group) * 9;
                    let b = [*smem_b_u32.add((bc0 + tig) as usize), *smem_b_u32.add((bc0 + tig + 4) as usize)];
                    let d = mma_m16n8k32_s8(a, b);
                    let sb0 = *smem_sb.add((c0 + tig * 2) as usize);
                    let sb1 = *smem_sb.add((c0 + tig * 2 + 1) as usize);
                    acc[im][jn][0] += (d[0] as f32) * sa0 * sb0;
                    acc[im][jn][1] += (d[1] as f32) * sa0 * sb1;
                    acc[im][jn][2] += (d[2] as f32) * sa1 * sb0;
                    acc[im][jn][3] += (d[3] as f32) * sa1 * sb1;
                    jn += 1;
                }
                im += 1;
            }

            _syncthreads();
            kt += 1;
        }

        let kbase = tig * 2;
        let store = |val: f32, gr: u32, gc: u32| {
            if gr < m && gc < n_out {
                *y.add(gr as usize * (n_out as usize) + gc as usize) = val;
            }
        };
        let mut im = 0usize;
        while im < 2 {
            let gr0 = block_row + warp_m * 32 + (im as u32) * 16;
            let mut jn = 0usize;
            while jn < 4 {
                let gc0 = block_col + warp_n * 32 + (jn as u32) * 8;
                store(acc[im][jn][0], gr0 + group, gc0 + kbase);
                store(acc[im][jn][1], gr0 + group, gc0 + kbase + 1);
                store(acc[im][jn][2], gr0 + group + 8, gc0 + kbase);
                store(acc[im][jn][3], gr0 + group + 8, gc0 + kbase + 1);
                jn += 1;
            }
            im += 1;
        }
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

    /// Marlin-style in-register weight-only dequantization Tensor-Core GEMM (`sm_80+`):
    /// dequantizes ANY compressed GGUF weight format (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`,
    /// `MXFP4`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `FP8`, `F16`, `TQ1_0`, `TQ2_0`, etc.) directly in registers
    /// into BF16 operands and issues `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`!
    /// Launch: `block = (32, 1, 1)`, `grid = (ceil(n_out / 8), ceil(m / 16), 1)`.
    #[cfg(feature = "mma")]
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_gguf_mma_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
        ggml_type: u32,
    ) {
        let lane = _thread_idx_x() as u32 & 31;
        let group = lane >> 2; // 0..7
        let tig = lane & 3; // 0..3
        let block_row = _block_idx_y() as u32 * 16;
        let block_col = _block_idx_x() as u32 * 8;
        let row_bytes = math::gguf_row_bytes(n_in as usize, ggml_type);

        let a_bits = |r: u32, k: u32| -> u16 {
            let gr = block_row + r;
            if gr < m && k < n_in {
                math::f32_to_bf16_bits(*x.add((gr * n_in + k) as usize))
            } else {
                0
            }
        };
        let b_bits = |c: u32, k: u32| -> u16 {
            let gc = block_col + c;
            if gc < n_out && k < n_in {
                let wv = math::dequant_gguf_elem(w.add(gc as usize * row_bytes), k as usize, ggml_type);
                math::f32_to_bf16_bits(wv)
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

    /// Shared-memory tiled `64×64×32` BF16 Tensor-Core GEMM (`sm_80+`) for ANY compressed GGUF
    /// weight type (`Q8_0`, `MXFP4`, `Q4_K`, `BF16`, `F16`, `FP8_E4M3`, `Q5_K`, `Q6_K`, etc.).
    ///
    /// Stages `smem_a: u16 [64 * 32]` (`4,096 B`) and `smem_b: u16 [64 * 32]` (`4,096 B`) inside
    /// the static `8,192 B` shared-memory scratch so every dequantized weight and rounded activation
    /// is reused across the entire `64×64` CTA tile, feeding `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
    /// Launch: `block = (128, 1, 1)` (4 warps arranged `2×2`), `grid = (ceil(n_out / 64), ceil(m / 64), 1)`.
    #[cfg(feature = "mma")]
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_gguf_mma_tiled_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
        ggml_type: u32,
    ) {
        const SMEM_STRIDE: u32 = 36; // 32 u16 + 4 u16 pad -> zero shared-memory bank conflicts!
        let sm_ptr: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_bf16mma_smem[9216];",
            "cvta.shared.u64 {0}, tllm_bf16mma_smem;",
            out(reg64) sm_ptr,
        );
        let smem_a = sm_ptr as *mut u16; // [64 * 36] = 4,608 B
        let smem_b = smem_a.add(2304); // [64 * 36] = 4,608 B

        let tid = _thread_idx_x() as u32; // 0..128
        let wid = tid >> 5; // 0..4
        let lane = tid & 31; // 0..32
        let warp_m = wid >> 1; // 0..2 (32 rows each)
        let warp_n = wid & 1; // 0..2 (32 cols each)
        let group = lane >> 2; // 0..8
        let tig = lane & 3; // 0..4
        let kbase = tig * 2; // 0, 2, 4, 6

        // 8 lanes cooperate per weight row (`sub_lane = 0..8` -> 4 elements each, 16 rows per pass).
        let row_grp = tid >> 3; // 0..16
        let sub_lane = tid & 7; // 0..8

        let block_row = _block_idx_y() as u32 * 64;
        let block_col = _block_idx_x() as u32 * 64;
        let row_bytes = math::gguf_row_bytes(n_in as usize, ggml_type);

        // Each warp accumulates a 32×32 sub-tile = 2 M-tiles (16) × 4 N-tiles (8).
        let mut acc = [[[0u32; 4]; 4]; 2];
        let pack = |lo: u16, hi: u16| -> u32 { (lo as u32) | ((hi as u32) << 16) };

        let n_tiles = (n_in + 31) / 32;
        let mut kt = 0u32;
        while kt < n_tiles {
            let k0 = kt * 32;

            // 1. Coalesced load of `x[64, 32]` -> `smem_a[64 * 36]` (all 32 lanes read contiguous cols).
            let gk_a = k0 + lane;
            let mut step = 0u32;
            while step < 16 {
                let r = wid + step * 4;
                let gr = block_row + r;
                let av = if gr < m && gk_a < n_in {
                    math::f32_to_bf16_bits(*x.add(gr as usize * n_in as usize + gk_a as usize))
                } else {
                    0
                };
                *smem_a.add((r * SMEM_STRIDE + lane) as usize) = av;
                step += 1;
            }

            // 2. Coalesced 8-lanes-per-row block-dequant of `w[64, 32]` -> `smem_b[64 * 36]`.
            let j0 = sub_lane * 4;
            let gk_b0 = k0 + j0;
            let full_blk = k0 + 32 <= n_in;
            let mut s = 0u32;
            while s < 4 {
                let b_row = row_grp + s * 16;
                let gc_b = block_col + b_row;
                let dst_b = smem_b.add((b_row * SMEM_STRIDE + j0) as usize);
                if gc_b >= n_out {
                    *(dst_b as *mut u32) = 0;
                    *(dst_b.add(2) as *mut u32) = 0;
                } else {
                    let wrow_b = w.add(gc_b as usize * row_bytes);
                    if ggml_type == 30 && full_blk && (n_in & 1) == 0 {
                        // BF16 coalesced 64-bit load (`2 × ld.global.nc.b32`)!
                        let off = (gk_b0 as usize) * 2;
                        *(dst_b as *mut u32) = ld_nc_u32(wrow_b.add(off));
                        *(dst_b.add(2) as *mut u32) = ld_nc_u32(wrow_b.add(off + 4));
                    } else if ggml_type == 8 && full_blk {
                        let wblk = wrow_b.add((k0 as usize >> 5) * 34);
                        let d = ld_nc_f16_as_f32(wblk);
                        let q4 = ld_u32_b2_nc(wblk.add(2 + j0 as usize));
                        *dst_b = math::f32_to_bf16_bits(d * ((q4 & 0xff) as u8 as i8 as f32));
                        *dst_b.add(1) = math::f32_to_bf16_bits(d * (((q4 >> 8) & 0xff) as u8 as i8 as f32));
                        *dst_b.add(2) = math::f32_to_bf16_bits(d * (((q4 >> 16) & 0xff) as u8 as i8 as f32));
                        *dst_b.add(3) = math::f32_to_bf16_bits(d * (((q4 >> 24) & 0xff) as u8 as i8 as f32));
                    } else if ggml_type == 39 && full_blk {
                        let wblk = wrow_b.add((k0 as usize >> 5) * 17);
                        let d = 0.5 * math::e8m0_to_f32(*wblk);
                        let raw4 = ld_u32_unaligned_nc(wblk.add(1 + ((sub_lane & 3) as usize) * 4));
                        let nibs = if sub_lane < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                        let x2 = mxfp4_pack4_x2_from_low_nibbles(nibs);
                        *dst_b = math::f32_to_bf16_bits(d * ((x2 & 0xff) as u8 as i8 as f32));
                        *dst_b.add(1) = math::f32_to_bf16_bits(d * (((x2 >> 8) & 0xff) as u8 as i8 as f32));
                        *dst_b.add(2) = math::f32_to_bf16_bits(d * (((x2 >> 16) & 0xff) as u8 as i8 as f32));
                        *dst_b.add(3) = math::f32_to_bf16_bits(d * (((x2 >> 24) & 0xff) as u8 as i8 as f32));
                    } else if ggml_type == 12 && full_blk && (n_in & 255) == 0 {
                        let sb = (k0 as usize) >> 8;
                        let is = ((k0 as usize) >> 5) & 7;
                        let chunk = is >> 1;
                        let high = (is & 1) != 0;
                        let wsb = wrow_b.add(sb * 144);
                        let d = ld_nc_f16_as_f32(wsb);
                        let dmin = ld_nc_f16_as_f32(wsb.add(2));
                        let (sc, mn) = math::scale_min_k4_ptr(wsb.add(4), is);
                        let d_sub = d * (sc as f32);
                        let m_sub = dmin * (mn as f32);
                        let raw4 = ld_u32_b2_nc(wsb.add(16 + chunk * 32 + j0 as usize));
                        let nibs = if high { (raw4 >> 4) & 0x0f0f_0f0f } else { raw4 & 0x0f0f_0f0f };
                        *dst_b = math::f32_to_bf16_bits(d_sub * ((nibs & 0xff) as f32) - m_sub);
                        *dst_b.add(1) = math::f32_to_bf16_bits(d_sub * (((nibs >> 8) & 0xff) as f32) - m_sub);
                        *dst_b.add(2) = math::f32_to_bf16_bits(d_sub * (((nibs >> 16) & 0xff) as f32) - m_sub);
                        *dst_b.add(3) = math::f32_to_bf16_bits(d_sub * (((nibs >> 24) & 0xff) as f32) - m_sub);
                    } else if ggml_type == 1 && full_blk {
                        let off = (gk_b0 as usize) * 2;
                        *dst_b = math::f32_to_bf16_bits(ld_nc_f16_as_f32(wrow_b.add(off)));
                        *dst_b.add(1) = math::f32_to_bf16_bits(ld_nc_f16_as_f32(wrow_b.add(off + 2)));
                        *dst_b.add(2) = math::f32_to_bf16_bits(ld_nc_f16_as_f32(wrow_b.add(off + 4)));
                        *dst_b.add(3) = math::f32_to_bf16_bits(ld_nc_f16_as_f32(wrow_b.add(off + 6)));
                    } else {
                        let mut k = 0u32;
                        while k < 4 {
                            let gk = gk_b0 + k;
                            *dst_b.add(k as usize) = if gk < n_in {
                                math::f32_to_bf16_bits(math::dequant_gguf_elem(wrow_b, gk as usize, ggml_type))
                            } else {
                                0
                            };
                            k += 1;
                        }
                    }
                }
                s += 1;
            }

            _syncthreads();

            // 3. Issue `mma.sync.aligned.m16n8k16` across both `k_sub = 0, 16` halves (0 bank conflicts!).
            let mut ks_idx = 0u32;
            while ks_idx < 2 {
                let k_sub = ks_idx * 16 + kbase;
                let mut im = 0usize;
                while im < 2 {
                    let r0 = warp_m * 32 + (im as u32) * 16;
                    let a_r0 = (r0 + group) * SMEM_STRIDE + k_sub;
                    let a_r1 = (r0 + group + 8) * SMEM_STRIDE + k_sub;
                    let a = [
                        pack(*smem_a.add(a_r0 as usize), *smem_a.add((a_r0 + 1) as usize)),
                        pack(*smem_a.add(a_r1 as usize), *smem_a.add((a_r1 + 1) as usize)),
                        pack(*smem_a.add((a_r0 + 8) as usize), *smem_a.add((a_r0 + 9) as usize)),
                        pack(*smem_a.add((a_r1 + 8) as usize), *smem_a.add((a_r1 + 9) as usize)),
                    ];
                    let mut jn = 0usize;
                    while jn < 4 {
                        let c0 = warp_n * 32 + (jn as u32) * 8;
                        let b_c0 = (c0 + group) * SMEM_STRIDE + k_sub;
                        let b = [
                            pack(*smem_b.add(b_c0 as usize), *smem_b.add((b_c0 + 1) as usize)),
                            pack(*smem_b.add((b_c0 + 8) as usize), *smem_b.add((b_c0 + 9) as usize)),
                        ];
                        mma_m16n8k16_bf16(&mut acc[im][jn], a, b);
                        jn += 1;
                    }
                    im += 1;
                }
                ks_idx += 1;
            }

            _syncthreads();
            kt += 1;
        }

        let store = |ci: u32, gr: u32, gc: u32| {
            if gr < m && gc < n_out {
                *y.add(gr as usize * n_out as usize + gc as usize) = f32::from_bits(ci);
            }
        };
        let mut im = 0usize;
        while im < 2 {
            let gr0 = block_row + warp_m * 32 + (im as u32) * 16;
            let mut jn = 0usize;
            while jn < 4 {
                let gc0 = block_col + warp_n * 32 + (jn as u32) * 8;
                store(acc[im][jn][0], gr0 + group, gc0 + kbase);
                store(acc[im][jn][1], gr0 + group, gc0 + kbase + 1);
                store(acc[im][jn][2], gr0 + group + 8, gc0 + kbase);
                store(acc[im][jn][3], gr0 + group + 8, gc0 + kbase + 1);
                jn += 1;
            }
            im += 1;
        }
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

    /// `dst[i] = bf16(src[src_off + i])` (round-to-nearest-even), the wire format of the
    /// host-staged TP all-reduce.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ar_f32_to_bf16(dst: *mut u16, src: *const f32, src_off: u32, n: u32) {
        let i = gid();
        if i < n {
            *dst.add(i as usize) = math::f32_to_bf16_bits(*src.add((src_off + i) as usize));
        }
    }

    /// Reduce-scatter step of the host-staged bf16 all-reduce for one segment of `seg` elements:
    /// `r = bf16(bf16(own[own_off + i]) + sum_j recv[j * seg + i])`, then `own[own_off + i] = r`
    /// and `send[send_off + i] = r`. Every rank ends with bit-identical values.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ar_bf16_seg_sum(
        own: *mut f32,
        own_off: u32,
        recv: *const u16,
        nsrc: u32,
        seg: u32,
        send: *mut u16,
        send_off: u32,
    ) {
        let i = gid();
        if i < seg {
            let o = (own_off + i) as usize;
            let mut acc = math::bf16_bits_to_f32(math::f32_to_bf16_bits(*own.add(o)));
            let mut j = 0u32;
            while j < nsrc {
                acc += math::bf16_bits_to_f32(*recv.add((j as usize) * (seg as usize) + i as usize));
                j += 1;
            }
            let r = math::f32_to_bf16_bits(acc);
            *own.add(o) = math::bf16_bits_to_f32(r);
            *send.add((send_off + i) as usize) = r;
        }
    }

    /// Quantize one 32-element block per warp to symmetric int8 (Q8_0-style): returns the
    /// quant for this lane and writes nothing. `d` is the block scale (`amax / 127`).
    #[inline(always)]
    unsafe fn q8_lane(v: f32) -> (i8, f32) {
        let a = if v < 0.0 { -v } else { v };
        let amax = warp_max_f32(a);
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = v * id;
        let mut q = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        q = q.clamp(-127, 127);
        (q as i8, d)
    }

    /// Int8 wire format of the host-staged TP all-reduce (1.125 B/element vs bf16's 2): quants
    /// `q[i]` contiguous, f32 scale of block `i / 32` at byte `scale_off + (i / 32) * 4`.
    /// `q[i] = q8(src[src_off + i])`. One warp per block; `n % 32 == 0`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ar_f32_to_q8(q: *mut u8, scale_off: u32, src: *const f32, src_off: u32, n: u32) {
        let i = gid();
        if i >= n {
            return;
        }
        let (qi, d) = q8_lane(*src.add((src_off + i) as usize));
        *(q.add(i as usize) as *mut i8) = qi;
        if i & 31 == 0 {
            *(q.add((scale_off + (i >> 5) * 4) as usize) as *mut f32) = d;
        }
    }

    /// Reduce-scatter step of the int8 all-reduce for one segment of `seg` elements (`seg % 32 == 0`):
    /// `r = own[own_off + i] + sum_j deq(recv_j[i])` (recv quants at `j * seg + i`, scales at
    /// `recv_scale_off + (j * seg / 32 + i / 32) * 4`), then `send[send_off + i] = q8(r)` (scales at
    /// `send_scale_off + ((send_off + i) / 32) * 4`) and `own[own_off + i] = deq(q8(r))`, so every rank
    /// ends with bit-identical values.
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "ptx-kernel" fn ar_q8_seg_sum(
        own: *mut f32,
        own_off: u32,
        recv: *const u8,
        recv_scale_off: u32,
        nsrc: u32,
        seg: u32,
        send: *mut u8,
        send_off: u32,
        send_scale_off: u32,
    ) {
        let i = gid();
        if i >= seg {
            return;
        }
        let o = (own_off + i) as usize;
        let mut acc = *own.add(o);
        let mut j = 0u32;
        while j < nsrc {
            let qv = *(recv.add((j * seg + i) as usize) as *const i8) as f32;
            let d = *(recv.add((recv_scale_off + ((j * seg + i) >> 5) * 4) as usize) as *const f32);
            acc += qv * d;
            j += 1;
        }
        let (qi, d) = q8_lane(acc);
        let si = send_off + i;
        *(send.add(si as usize) as *mut i8) = qi;
        if si & 31 == 0 {
            *(send.add((send_scale_off + (si >> 5) * 4) as usize) as *mut f32) = d;
        }
        *own.add(o) = qi as f32 * d;
    }

    /// `dst[dst_off + i] = deq(q[i])` for the int8 wire format (scales at `scale_off`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ar_q8_to_f32(dst: *mut f32, dst_off: u32, q: *const u8, scale_off: u32, n: u32) {
        let i = gid();
        if i < n {
            let qv = *(q.add(i as usize) as *const i8) as f32;
            let d = *(q.add((scale_off + (i >> 5) * 4) as usize) as *const f32);
            *dst.add((dst_off + i) as usize) = qv * d;
        }
    }

    /// `dst[dst_off + i] = f32(src[i])` for bf16 `src`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ar_bf16_to_f32(dst: *mut f32, dst_off: u32, src: *const u16, n: u32) {
        let i = gid();
        if i < n {
            *dst.add((dst_off + i) as usize) = math::bf16_bits_to_f32(*src.add(i as usize));
        }
    }

    /// Segmented all-reduce partial sum: `dst[dst_off + i] += sum_j src[j * seg + i]` for
    /// `j < nsrc`, `i < seg` (reduce-scatter step of the copy-engine TP all-reduce).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ar_seg_sum_f32(
        dst: *mut f32,
        dst_off: u32,
        src: *const f32,
        nsrc: u32,
        seg: u32,
    ) {
        let i = gid();
        if i < seg {
            let mut acc = *dst.add((dst_off + i) as usize);
            let mut j = 0u32;
            while j < nsrc {
                acc += *src.add((j as usize) * (seg as usize) + i as usize);
                j += 1;
            }
            *dst.add((dst_off + i) as usize) = acc;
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

    /// DFlash2 dynamic grouped causal conv over draft blocks (llama.cpp `build_dflash2_conv`).
    /// `x[n_tokens, hidden]` holds consecutive blocks of `block` tokens; `dynamic[n_tokens, 2 *
    /// kernel * n_groups]` holds per-token coefficients laid out `[side][tap][group]`; `base[2,
    /// kernel, hidden]` the static taps. For token `t` (block position `bt`) and channel `c` in
    /// group `c / group`: `y = sum_{tap <= bt, tap < kernel} (dyn[t][side][tap][g] +
    /// base[side][tap][c]) * x[t - tap][c]` (taps before the block start read zero padding).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dflash2_conv_f32(
        y: *mut f32,
        x: *const f32,
        dynamic: *const f32,
        base: *const f32,
        n_tokens: u32,
        hidden: u32,
        block: u32,
        kernel: u32,
        group: u32,
        side: u32,
    ) {
        let i = gid();
        if i >= n_tokens * hidden {
            return;
        }
        let t = i / hidden;
        let c = i % hidden;
        let bt = t % block;
        let n_groups = hidden / group;
        let g = c / group;
        let dyn_row = dynamic.add((t * 2 * kernel * n_groups + side * kernel * n_groups) as usize);
        let base_side = base.add((side * kernel * hidden) as usize);
        let mut acc = 0.0f32;
        let mut tap = 0u32;
        while tap < kernel && tap <= bt {
            let w = *dyn_row.add((tap * n_groups + g) as usize) + *base_side.add((tap * hidden + c) as usize);
            acc += w * *x.add(((t - tap) * hidden + c) as usize);
            tap += 1;
        }
        *y.add(i as usize) = acc;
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

    // ==================================================================================
    // Multi-bit GGUF Kernels (`dp4a` + universal GGUF GEMV / batched b8 / reg GEMM / gather)
    // ==================================================================================

    /// Small-batch GEMM for unquantized weights (`F32` = 0, `F16` = 1, `BF16` = 30):
    /// `y[m, n_out] = x[m, n_in] · Wᵀ`. One warp per output row streams its weight row with
    /// 16-byte (F32) / 8-byte (F16/BF16) loads and fans each weight chunk into 8 token
    /// accumulators; token tiles of 8 go on `grid.y`, so even 256-output projections fill the GPU.
    /// Requires `n_in % 4 == 0`. Launch: `block = 256` (8 rows), `grid = (ceil(n_out/8), ceil(m/8))`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_fw_smallm_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
        wty: u32,
    ) {
        let t = _thread_idx_x() as u32;
        let wid = t >> 5;
        let lane = t & 31;
        let row = _block_idx_x() as u32 * 8 + wid;
        if row >= n_out {
            return;
        }
        let t0 = _block_idx_y() as u32 * 8;
        let mt = if m - t0 < 8 { m - t0 } else { 8 };
        let n = n_in as usize;
        let mut acc = [0.0f32; 8];
        let mut k = (lane * 4) as usize;
        while k < n {
            let wv: [f32; 4] = if wty == 0 {
                let p = w.add((row as usize * n + k) * 4);
                let q = ld_nc_v4_u32(p);
                [f32::from_bits(q[0]), f32::from_bits(q[1]), f32::from_bits(q[2]), f32::from_bits(q[3])]
            } else {
                let p = w.add((row as usize * n + k) * 2);
                let lo = ld_nc_u32(p);
                let hi = ld_nc_u32(p.add(4));
                if wty == 30 {
                    [
                        f32::from_bits(lo << 16),
                        f32::from_bits(lo & 0xffff_0000),
                        f32::from_bits(hi << 16),
                        f32::from_bits(hi & 0xffff_0000),
                    ]
                } else {
                    let (a, b) = f16x2_to_f32x2(lo);
                    let (c, d) = f16x2_to_f32x2(hi);
                    [a, b, c, d]
                }
            };
            dec_unroll8!(ti, mt as usize, {
                let xp = x.add((t0 as usize + ti) * n + k) as *const u8;
                let q = ld_nc_v4_u32(xp);
                acc[ti] += wv[0] * f32::from_bits(q[0])
                    + wv[1] * f32::from_bits(q[1])
                    + wv[2] * f32::from_bits(q[2])
                    + wv[3] * f32::from_bits(q[3]);
            });
            k += 128;
        }
        dec_unroll8!(ti, mt as usize, {
            let v = warp_sum_f32(acc[ti]);
            if lane == 0 {
                *y.add((t0 as usize + ti) * n_out as usize + row as usize) = v;
            }
        });
    }

    /// Gated FFN activation in place: `gate[i] = act(gate[i]) * up[i]` for `n` elements.
    /// `act_kind`: `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu` (same codes as the fused b8 kernel).
    /// Launch: 1-D, `block = 256`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gated_act_mul_f32(gate: *mut f32, up: *const f32, n: u32, act_kind: u32) {
        let i = gid();
        if i >= n {
            return;
        }
        let g = *gate.add(i as usize);
        let a = match act_kind {
            1 => math::gelu_tanh_one(g),
            2 => math::squared_relu_clamped_one(g, 0.0),
            _ => math::silu_one(g),
        };
        *gate.add(i as usize) = a * *up.add(i as usize);
    }

    /// Quantize `n_blocks` 32-element slices of `x` into 40-byte `ActQ8` blocks:
    /// `[d: f32 (0..4), sum_q: i32 (4..8), qs: [i8; 32] (8..40)]`.
    /// Launch: `block = (256, 1, 1)` (8 warps = 8 blocks/CTA), `grid = (ceil(n_blocks/8), 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn quantize_act_q8_f32(out_act: *mut u8, x: *const f32, n_blocks: u32) {
        let t = _thread_idx_x() as u32;
        let wid = t >> 5;
        let lane = t & 31;
        let blk = _block_idx_x() as u32 * 8 + wid;
        if blk >= n_blocks {
            return;
        }
        let v = *x.add((blk * 32 + lane) as usize);
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_max_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = v * id;
        let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        if qi > 127 {
            qi = 127;
        } else if qi < -127 {
            qi = -127;
        }
        let sum_q = warp_sum_i32(qi);
        let dst = out_act.add(blk as usize * 40);
        if lane == 0 {
            *(dst as *mut f32) = d;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane as usize) = (qi as i8) as u8;
    }

    /// Reduce the 4 sub-warp accumulators (`sub_lane == 0` on lanes `0, 8, 16, 24`) across a single warp
    /// in just 2 butterfly shuffles (`0` shared memory, `0` `_syncthreads()`)! Returns total on `lane == 0`.
    #[inline(always)]
    unsafe fn finish_dp4a_warp_val(acc: f32) -> f32 {
        let o16: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, 16, 0x1f, 0xffffffff;",
            o = out(reg32) o16,
            a = in(reg32) acc.to_bits(),
        );
        let s1 = acc + f32::from_bits(o16);
        let o8: u32;
        core::arch::asm!(
            "shfl.sync.bfly.b32 {o}, {a}, 8, 0x1f, 0xffffffff;",
            o = out(reg32) o8,
            a = in(reg32) s1.to_bits(),
        );
        s1 + f32::from_bits(o8)
    }

    #[inline(always)]
    unsafe fn finish_dp4a_warp_row(y: *mut f32, o: u32, lane: u32, acc: f32) {
        let tot = finish_dp4a_warp_val(acc);
        if lane == 0 {
            *y.add(o as usize) = tot;
        }
    }

    #[inline(always)]
    fn pack4_i8(b0: i8, b1: i8, b2: i8, b3: i8) -> u32 {
        (b0 as u8 as u32) | ((b1 as u8 as u32) << 8) | ((b2 as u8 as u32) << 16) | ((b3 as u8 as u32) << 24)
    }

    /// Coalesced hardware vector load of 4 packed `s8` weights + block `f32` scale (`sub_lane == 0`)
    /// for `Q8_0 (8)` (`ld_u32_b2_nc` + `cvt.f32.f16`) and `MXFP4 (39)` (`ld_u32_unaligned_nc` + register LUT).
    #[inline(always)]
    unsafe fn dp4a_load_w4_scale(wrow: *const u8, blk: usize, sub_lane: usize, ty: u32) -> (u32, f32) {
        if ty == 39 {
            let wblk = wrow.add(blk * 17);
            let raw4 = ld_u32_unaligned_nc(wblk.add(1 + (sub_lane & 3) * 4));
            let nibs = if sub_lane < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
            let d = if sub_lane == 0 { 0.5 * math::e8m0_to_f32(*wblk) } else { 0.0 };
            (mxfp4_pack4_x2_from_low_nibbles(nibs), d)
        } else {
            let wblk = wrow.add(blk * 34);
            let packed = ld_u32_b2_nc(wblk.add(2 + sub_lane * 4));
            let d = if sub_lane == 0 { ld_nc_f16_as_f32(wblk) } else { 0.0 };
            (packed, d)
        }
    }

    /// `llama.cpp` `mmvq`-style 4-warp zero-smem `dp4a` Q8_0 GEMV (`block = (32, 4, 1)`, `grid = (ceil(n_out/4), 1, 1)`):
    /// 4 rows per CTA, 1 warp per output row, `ld_u32_b2_nc` + `ld_nc_u32` + `cvt.f32.f16`, ZERO `_syncthreads()`!
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q8_0_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (nblk as usize) * 34);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        // 4× software-pipelined K-loop (`MLP = 4`, `2,176 B` in flight per CTA before first `dp4a`/`shfl`)!
        while base_blk + 16 <= nblk {
            let b0 = base_blk + sub;
            let b1 = base_blk + 4 + sub;
            let b2 = base_blk + 8 + sub;
            let b3 = base_blk + 12 + sub;
            let w0 = ld_u32_b2_nc(wrow.add(b0 as usize * 34 + 2 + sub_lane * 4));
            let x0 = ld_nc_u32(x_act.add(b0 as usize * 40 + 8 + sub_lane * 4));
            let w1 = ld_u32_b2_nc(wrow.add(b1 as usize * 34 + 2 + sub_lane * 4));
            let x1 = ld_nc_u32(x_act.add(b1 as usize * 40 + 8 + sub_lane * 4));
            let w2 = ld_u32_b2_nc(wrow.add(b2 as usize * 34 + 2 + sub_lane * 4));
            let x2 = ld_nc_u32(x_act.add(b2 as usize * 40 + 8 + sub_lane * 4));
            let w3 = ld_u32_b2_nc(wrow.add(b3 as usize * 34 + 2 + sub_lane * 4));
            let x3 = ld_nc_u32(x_act.add(b3 as usize * 40 + 8 + sub_lane * 4));
            let (dw0, dx0, dw1, dx1, dw2, dx2, dw3, dx3) = if sub_lane == 0 {
                (
                    ld_nc_f16_as_f32(wrow.add(b0 as usize * 34)),
                    ld_nc_f32(x_act.add(b0 as usize * 40)),
                    ld_nc_f16_as_f32(wrow.add(b1 as usize * 34)),
                    ld_nc_f32(x_act.add(b1 as usize * 40)),
                    ld_nc_f16_as_f32(wrow.add(b2 as usize * 34)),
                    ld_nc_f32(x_act.add(b2 as usize * 40)),
                    ld_nc_f16_as_f32(wrow.add(b3 as usize * 34)),
                    ld_nc_f32(x_act.add(b3 as usize * 40)),
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };
            let s0 = subwarp8_sum_i32(dp4a_s32(w0, x0, 0));
            let s1 = subwarp8_sum_i32(dp4a_s32(w1, x1, 0));
            let s2 = subwarp8_sum_i32(dp4a_s32(w2, x2, 0));
            let s3 = subwarp8_sum_i32(dp4a_s32(w3, x3, 0));
            if sub_lane == 0 {
                acc += dw0 * dx0 * (s0 as f32)
                    + dw1 * dx1 * (s1 as f32)
                    + dw2 * dx2 * (s2 as f32)
                    + dw3 * dx3 * (s3 as f32);
            }
            base_blk += 16;
        }
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp = if blk < nblk {
                let wblk = wrow.add(blk as usize * 34);
                let w4 = ld_u32_b2_nc(wblk.add(2 + sub_lane * 4));
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + sub_lane * 4));
                dp4a_s32(w4, x4, 0)
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp);
            if sub_lane == 0 && blk < nblk {
                let dw = ld_nc_f16_as_f32(wrow.add(blk as usize * 34));
                let dx = ld_nc_f32(x_act.add(blk as usize * 40));
                acc += dw * dx * (dp_blk as f32);
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// `llama.cpp` `mmvq`-style 4-warp zero-smem `dp4a` Q4_0 GEMV (`block = (32, 4, 1)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q4_0_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (nblk as usize) * 18);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp = if blk < nblk {
                let qs = wrow.add(blk as usize * 18 + 2);
                let raw4 = ld_u32_b2_nc(qs.add((sub_lane & 3) * 4));
                let w4 = if sub_lane < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + sub_lane * 4));
                dp4a_s32(w4, x4, 0)
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp);
            if sub_lane == 0 && blk < nblk {
                let wblk = wrow.add(blk as usize * 18);
                let xblk = x_act.add(blk as usize * 40);
                let dw = ld_nc_f16_as_f32(wblk);
                let dx = ld_nc_f32(xblk);
                let sum_q = ld_nc_i32(xblk.add(4));
                acc += dw * dx * ((dp_blk - 8 * sum_q) as f32);
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// `llama.cpp` `mmvq`-style 4-warp zero-smem `dp4a` Q4_K GEMV (`block = (32, 4, 1)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q4_k_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (n_in as usize >> 8) * 144);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp = if blk < nblk {
                let sb = (blk >> 3) as usize;
                let is = (blk & 7) as usize;
                let chunk = is >> 1;
                let high = (is & 1) != 0;
                let raw4 = ld_u32_b2_nc(wrow.add(sb * 144 + 16 + chunk * 32 + sub_lane * 4));
                let w4 = if high { (raw4 >> 4) & 0x0f0f_0f0f } else { raw4 & 0x0f0f_0f0f };
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + sub_lane * 4));
                dp4a_s32(w4, x4, 0)
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp);
            if sub_lane == 0 && blk < nblk {
                let sb = (blk >> 3) as usize;
                let is = (blk & 7) as usize;
                let wsb = wrow.add(sb * 144);
                let d = ld_nc_f16_as_f32(wsb);
                let dmin = ld_nc_f16_as_f32(wsb.add(2));
                let (sc, m) = math::scale_min_k4_ptr(wsb.add(4), is);
                let xblk = x_act.add(blk as usize * 40);
                let dx = ld_nc_f32(xblk);
                let sum_q = ld_nc_i32(xblk.add(4));
                acc += dx * (d * (sc as f32) * (dp_blk as f32) - dmin * (m as f32) * (sum_q as f32));
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// `llama.cpp` `mmvq`-style 4-warp zero-smem `dp4a` MXFP4 GEMV (`block = (32, 4, 1)`):
    /// `ld_u32_unaligned_nc` + pure-register E2M1×2 LUT + `ld_nc_u32` + ZERO `_syncthreads()`!
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_mxfp4_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (nblk as usize) * 17);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        // 4× software-pipelined K-loop (`MLP = 4` across MXFP4 17-byte blocks)!
        while base_blk + 16 <= nblk {
            let b0 = base_blk + sub;
            let b1 = base_blk + 4 + sub;
            let b2 = base_blk + 8 + sub;
            let b3 = base_blk + 12 + sub;
            let r0 = ld_u32_unaligned_nc(wrow.add(b0 as usize * 17 + 1 + (sub_lane & 3) * 4));
            let x0 = ld_nc_u32(x_act.add(b0 as usize * 40 + 8 + sub_lane * 4));
            let r1 = ld_u32_unaligned_nc(wrow.add(b1 as usize * 17 + 1 + (sub_lane & 3) * 4));
            let x1 = ld_nc_u32(x_act.add(b1 as usize * 40 + 8 + sub_lane * 4));
            let r2 = ld_u32_unaligned_nc(wrow.add(b2 as usize * 17 + 1 + (sub_lane & 3) * 4));
            let x2 = ld_nc_u32(x_act.add(b2 as usize * 40 + 8 + sub_lane * 4));
            let r3 = ld_u32_unaligned_nc(wrow.add(b3 as usize * 17 + 1 + (sub_lane & 3) * 4));
            let x3 = ld_nc_u32(x_act.add(b3 as usize * 40 + 8 + sub_lane * 4));
            let (e0, dx0, e1, dx1, e2, dx2, e3, dx3) = if sub_lane == 0 {
                (
                    *wrow.add(b0 as usize * 17),
                    ld_nc_f32(x_act.add(b0 as usize * 40)),
                    *wrow.add(b1 as usize * 17),
                    ld_nc_f32(x_act.add(b1 as usize * 40)),
                    *wrow.add(b2 as usize * 17),
                    ld_nc_f32(x_act.add(b2 as usize * 40)),
                    *wrow.add(b3 as usize * 17),
                    ld_nc_f32(x_act.add(b3 as usize * 40)),
                )
            } else {
                (0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0)
            };
            let sh = if sub_lane < 4 { 0 } else { 4 };
            let s0 = subwarp8_sum_i32(dp4a_s32(mxfp4_pack4_x2_from_low_nibbles((r0 >> sh) & 0x0f0f_0f0f), x0, 0));
            let s1 = subwarp8_sum_i32(dp4a_s32(mxfp4_pack4_x2_from_low_nibbles((r1 >> sh) & 0x0f0f_0f0f), x1, 0));
            let s2 = subwarp8_sum_i32(dp4a_s32(mxfp4_pack4_x2_from_low_nibbles((r2 >> sh) & 0x0f0f_0f0f), x2, 0));
            let s3 = subwarp8_sum_i32(dp4a_s32(mxfp4_pack4_x2_from_low_nibbles((r3 >> sh) & 0x0f0f_0f0f), x3, 0));
            if sub_lane == 0 {
                acc += 0.5
                    * (math::e8m0_to_f32(e0) * dx0 * (s0 as f32)
                        + math::e8m0_to_f32(e1) * dx1 * (s1 as f32)
                        + math::e8m0_to_f32(e2) * dx2 * (s2 as f32)
                        + math::e8m0_to_f32(e3) * dx3 * (s3 as f32));
            }
            base_blk += 16;
        }
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp = if blk < nblk {
                let wblk = wrow.add(blk as usize * 17);
                let raw4 = ld_u32_unaligned_nc(wblk.add(1 + (sub_lane & 3) * 4));
                let nibs = if sub_lane < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                let w4 = mxfp4_pack4_x2_from_low_nibbles(nibs);
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + sub_lane * 4));
                dp4a_s32(w4, x4, 0)
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp);
            if sub_lane == 0 && blk < nblk {
                let dw = 0.5 * math::e8m0_to_f32(*wrow.add(blk as usize * 17));
                let dx = ld_nc_f32(x_act.add(blk as usize * 40));
                acc += dw * dx * (dp_blk as f32);
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// 4-warp zero-smem `dp4a` Q5_0 GEMV (`block = (32, 4, 1)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q5_0_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (nblk as usize) * 22);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp = if blk < nblk {
                let wblk = wrow.add(blk as usize * 22);
                let qh = ld_u32_b2_nc(wblk.add(2));
                let qs = wblk.add(6);
                let j0 = sub_lane * 4;
                let raw4 = ld_u32_b2_nc(qs.add((sub_lane & 3) * 4));
                let nibs = if sub_lane < 4 { raw4 & 0x0f0f_0f0f } else { (raw4 >> 4) & 0x0f0f_0f0f };
                let mut q = [0i8; 4];
                let mut k = 0usize;
                while k < 4 {
                    let j = j0 + k;
                    let ql = ((nibs >> (k * 8)) & 0x0f) as u8;
                    let hb = (((qh >> j) & 1) as u8) << 4;
                    q[k] = ((ql | hb) as i32 - 16) as i8;
                    k += 1;
                }
                let w4 = pack4_i8(q[0], q[1], q[2], q[3]);
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + j0));
                dp4a_s32(w4, x4, 0)
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp);
            if sub_lane == 0 && blk < nblk {
                let dw = ld_nc_f16_as_f32(wrow.add(blk as usize * 22));
                let dx = ld_nc_f32(x_act.add(blk as usize * 40));
                acc += dw * dx * (dp_blk as f32);
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// 4-warp zero-smem `dp4a` Q5_K GEMV (`block = (32, 4, 1)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q5_k_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (n_in as usize >> 8) * 176);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp = if blk < nblk {
                let sb = (blk >> 3) as usize;
                let is = (blk & 7) as usize;
                let chunk = is >> 1;
                let high = (is & 1) != 0;
                let wsb = wrow.add(sb * 176);
                let l0 = sub_lane * 4;
                let hb4 = ld_u32_b2_nc(wsb.add(16 + l0));
                let raw4 = ld_u32_b2_nc(wsb.add(48 + chunk * 32 + l0));
                let nibs = if high { (raw4 >> 4) & 0x0f0f_0f0f } else { raw4 & 0x0f0f_0f0f };
                let mut q = [0i8; 4];
                let mut k = 0usize;
                while k < 4 {
                    let hb = (((hb4 >> (k * 8 + is)) & 1) as u8) << 4;
                    let ql = ((nibs >> (k * 8)) & 0x0f) as u8;
                    q[k] = (ql | hb) as i8;
                    k += 1;
                }
                let w4 = pack4_i8(q[0], q[1], q[2], q[3]);
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + l0));
                dp4a_s32(w4, x4, 0)
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp);
            if sub_lane == 0 && blk < nblk {
                let sb = (blk >> 3) as usize;
                let is = (blk & 7) as usize;
                let wsb = wrow.add(sb * 176);
                let d = ld_nc_f16_as_f32(wsb);
                let dmin = ld_nc_f16_as_f32(wsb.add(2));
                let (sc, m) = math::scale_min_k4_ptr(wsb.add(4), is);
                let xblk = x_act.add(blk as usize * 40);
                let dx = ld_nc_f32(xblk);
                let sum_q = ld_nc_i32(xblk.add(4));
                acc += dx * (d * (sc as f32) * (dp_blk as f32) - dmin * (m as f32) * (sum_q as f32));
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// 4-warp zero-smem `dp4a` Q6_K GEMV (`block = (32, 4, 1)`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_q6_k_dp4a_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        n_in: u32,
        n_out: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let wrow = w.add(o as usize * (n_in as usize >> 8) * 210);
        let mut acc = 0.0f32;
        let mut base_blk = 0u32;
        while base_blk < nblk {
            let blk = base_blk + sub;
            let dp_scaled = if blk < nblk {
                let sb = (blk >> 3) as usize;
                let is = (blk & 7) as usize;
                let half_idx = is >> 2;
                let q_grp = is & 3;
                let wsb = wrow.add(sb * 210);
                let l0 = sub_lane * 4;
                let ql4 = ld_u32_b2_nc(wsb.add(half_idx * 64 + (q_grp & 1) * 32 + l0));
                let qh4 = ld_u32_b2_nc(wsb.add(128 + half_idx * 32 + l0));
                let nibs = if q_grp < 2 { ql4 & 0x0f0f_0f0f } else { (ql4 >> 4) & 0x0f0f_0f0f };
                let mut q = [0i8; 4];
                let mut k = 0usize;
                while k < 4 {
                    let low4 = ((nibs >> (k * 8)) & 0x0f) as u8;
                    let high2 = (((qh4 >> (k * 8 + 2 * q_grp)) & 3) as u8) << 4;
                    q[k] = ((low4 | high2) as i32 - 32) as i8;
                    k += 1;
                }
                let w4 = pack4_i8(q[0], q[1], q[2], q[3]);
                let x4 = ld_nc_u32(x_act.add(blk as usize * 40 + 8 + l0));
                let dp = dp4a_s32(w4, x4, 0);
                let sc_idx = 2 * is + if sub_lane < 4 { 0 } else { 1 };
                let sc = *wsb.add(192 + sc_idx) as i8 as i32;
                dp * sc
            } else {
                0
            };
            let dp_blk = subwarp8_sum_i32(dp_scaled);
            if sub_lane == 0 && blk < nblk {
                let sb = (blk >> 3) as usize;
                let d = ld_nc_f16_as_f32(wrow.add(sb * 210 + 208));
                let dx = ld_nc_f32(x_act.add(blk as usize * 40));
                acc += d * dx * (dp_blk as f32);
            }
            base_blk += 4;
        }
        finish_dp4a_warp_row(y, o, lane, acc);
    }

    /// Universal multi-bit GGUF GEMV (`m = 1`): 256 threads cooperate per output row `o`
    /// (`grid = n_out, block = 256`), dequantizing in registers for ANY `ggml_type`
    /// (`F32`, `F16`, `BF16`, `FP8`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`,
    /// `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemv_gguf_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
        ggml_type: u32,
    ) {
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        // grid.y = activation row (`x [m, n_in]` -> `y [m, n_out]`); 0 for the plain single-row launch
        let by = _block_idx_y() as usize;
        let x = x.add(by * n_in as usize);
        let y = y.add(by * n_out as usize);
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row_bytes = math::gguf_row_bytes(n_in as usize, ggml_type);
        let wrow = w.add(o as usize * row_bytes);
        let mut acc = 0.0f32;
        let mut e = t;
        while e < n_in {
            acc += math::dequant_gguf_elem(wrow, e as usize, ggml_type) * *x.add(e as usize);
            e += bd;
        }
        let lane = t & 31;
        let wid = t >> 5;
        let wsum = warp_sum_f32(acc);
        let red = smem_f32();
        if lane == 0 {
            *red.add(wid as usize) = wsum;
        }
        _syncthreads();
        if t == 0 {
            let n_warps = (bd >> 5) as usize;
            let mut tot = 0.0f32;
            let mut i = 0usize;
            while i < n_warps {
                tot += *red.add(i);
                i += 1;
            }
            *y.add(o as usize) = tot;
        }
    }

    /// Universal continuous-batching small-m (`rows <= 8`) GGUF GEMM: reads each compressed
    /// weight element ONCE and fans it across up to 8 active user sequences in registers.
    /// Launch: `grid = n_out, block = 256`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_gguf_b8_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        row_off: u32,
        rows: u32,
        n_in: u32,
        n_out: u32,
        ggml_type: u32,
    ) {
        const M: usize = 8;
        let o = _block_idx_x() as u32;
        if o >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row_bytes = math::gguf_row_bytes(n_in as usize, ggml_type);
        let wrow = w.add(o as usize * row_bytes);
        let ni = n_in as usize;
        let xoff = row_off as usize * ni;
        let mut acc = [0.0f32; M];
        let mut e = t;
        while e < n_in {
            let wv = math::dequant_gguf_elem(wrow, e as usize, ggml_type);
            let mut b = 0usize;
            while b < M {
                if (b as u32) < rows {
                    acc[b] += wv * *x.add(xoff + b * ni + e as usize);
                }
                b += 1;
            }
            e += bd;
        }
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

    /// Universal 64×64 register-blocked prefill GEMM (`m > 8`) for ANY `ggml_type`: stages
    /// compressed weights into shared memory via in-register dequant and computes 4×4 micro-tiles.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_gguf_reg_f32(
        y: *mut f32,
        w: *const u8,
        x: *const f32,
        m: u32,
        n_in: u32,
        n_out: u32,
        ggml_type: u32,
    ) {
        let row_bytes = math::gguf_row_bytes(n_in as usize, ggml_type);
        gemm_reg_core(y, x, m, n_in, n_out, |sb, tid, k0, block_col| {
            let mut i = 0u32;
            while i < 4 {
                let idx = tid + i * 256;
                let kk = idx / RB_BN;
                let c = idx % RB_BN;
                let gc = block_col + c;
                let gk = k0 + kk;
                *sb.add(idx as usize) = if gc < n_out && gk < n_in {
                    math::dequant_gguf_elem(w.add(gc as usize * row_bytes), gk as usize, ggml_type)
                } else {
                    0.0
                };
                i += 1;
            }
        });
    }

    /// Gather `n_ids` token embedding rows (`dim` wide) directly from a compressed GGUF
    /// `token_embd.weight` table of ANY `ggml_type`. Launch `grid(n_ids * dim)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn embed_gather_gguf_f32(
        out: *mut f32,
        table: *const u8,
        ids: *const u32,
        dim: u32,
        n_ids: u32,
        ggml_type: u32,
    ) {
        let i = gid();
        if i >= n_ids * dim {
            return;
        }
        let r = (i / dim) as usize;
        let c = (i % dim) as usize;
        let id = *ids.add(r) as usize;
        let row_bytes = math::gguf_row_bytes(dim as usize, ggml_type);
        *out.add(i as usize) = math::dequant_gguf_elem(table.add(id * row_bytes), c, ggml_type);
    }

    /// Fused decode (`m = 1`) gated FFN (`out[j] = act(<wgate[j], x>) * <wup[j], x>`) supporting
    /// heterogeneous per-tensor GGUF quant types (`gate_type` and `up_type` may differ in `UD-*`!)
    /// and activation `act_kind`: `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ffn_gate_up_gguf_f32(
        out: *mut f32,
        wgate: *const u8,
        wup: *const u8,
        x: *const f32,
        n_in: u32,
        n_out: u32,
        gate_type: u32,
        up_type: u32,
        act_kind: u32,
    ) {
        let j = _block_idx_x() as u32;
        if j >= n_out {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let lane = t & 31;
        let wid = t >> 5;
        let g_row = wgate.add(j as usize * math::gguf_row_bytes(n_in as usize, gate_type));
        let u_row = wup.add(j as usize * math::gguf_row_bytes(n_in as usize, up_type));
        let mut ag = 0.0f32;
        let mut au = 0.0f32;
        let mut e = t;
        while e < n_in {
            let xv = *x.add(e as usize);
            ag += math::dequant_gguf_elem(g_row, e as usize, gate_type) * xv;
            au += math::dequant_gguf_elem(u_row, e as usize, up_type) * xv;
            e += bd;
        }
        let sg = warp_sum_f32(ag);
        let su = warp_sum_f32(au);
        let red = smem_f32();
        if lane == 0 {
            *red.add(wid as usize) = sg;
            *red.add(8 + wid as usize) = su;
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
            let act_g = match act_kind {
                1 => math::gelu_tanh_one(g),
                2 => math::squared_relu_clamped_one(g, 0.0),
                _ => math::silu_one(g),
            };
            *out.add(j as usize) = act_g * u;
        }
    }

    // ==================================================================================
    // Universal Architecture Kernels (Bias, LayerNorm, Partial NORM/NEOX RoPE, Argmax)
    // ==================================================================================

    /// Add 1-D bias `bias[0..dim]` across each of `n_rows` rows of `x[n_rows, dim]` in place.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn bias_add_rows_f32(x: *mut f32, bias: *const f32, n_rows: u32, dim: u32) {
        let i = gid();
        if i >= n_rows * dim {
            return;
        }
        let c = (i % dim) as usize;
        *x.add(i as usize) += *bias.add(c);
    }

    /// Standard mean+variance LayerNorm per row (`n_rows × dim`), with weight `w` and optional
    /// bias `b` (pass null pointer if no bias). Launch `grid_rows(n_rows)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn layer_norm_f32(
        out: *mut f32,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        eps: f32,
        n_rows: u32,
        dim: u32,
    ) {
        let r = _block_idx_x() as u32;
        if r >= n_rows {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let lane = t & 31;
        let wid = t >> 5;
        let base = (r * dim) as usize;
        let mut sum = 0.0f32;
        let mut j = t;
        while j < dim {
            sum += *x.add(base + j as usize);
            j += bd;
        }
        let wsum = warp_sum_f32(sum);
        let red = smem_f32();
        if lane == 0 {
            *red.add(wid as usize) = wsum;
        }
        _syncthreads();
        if t == 0 {
            let mut tot = 0.0f32;
            let mut i = 0usize;
            while i < 8 {
                tot += *red.add(i);
                i += 1;
            }
            *red.add(16) = tot / (dim as f32);
        }
        _syncthreads();
        let mean = *red.add(16);
        let mut vsum = 0.0f32;
        let mut j = t;
        while j < dim {
            let d = *x.add(base + j as usize) - mean;
            vsum += d * d;
            j += bd;
        }
        let wvar = warp_sum_f32(vsum);
        if lane == 0 {
            *red.add(wid as usize) = wvar;
        }
        _syncthreads();
        if t == 0 {
            let mut tot = 0.0f32;
            let mut i = 0usize;
            while i < 8 {
                tot += *red.add(i);
                i += 1;
            }
            *red.add(17) = math::rms_scale(tot, dim as f32, eps);
        }
        _syncthreads();
        let inv_std = *red.add(17);
        let has_b = !(b as usize == 0);
        let mut j = t;
        while j < dim {
            let ju = j as usize;
            let bias_v = if has_b { *b.add(ju) } else { 0.0 };
            *out.add(base + ju) = (*x.add(base + ju) - mean) * inv_std * *w.add(ju) + bias_v;
            j += bd;
        }
    }

    /// Unified in-place RoPE supporting partial rotary dimensions (`rope_dim <= head_dim`) and
    /// both NORM (`neox == 0`, pairs `(2k, 2k+1)`) and NEOX (`neox != 0`, pairs `(k, k + rope_dim/2)`).
    /// `cos`/`sin` have shape `[n_tokens, rope_dim/2]`. Launch `grid(n_tokens * n_heads * (rope_dim/2))`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn rope_partial_f32(
        x: *mut f32,
        cos: *const f32,
        sin: *const f32,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rope_dim: u32,
        neox: u32,
    ) {
        let half = rope_dim / 2;
        let i = gid();
        if i >= n_tokens * n_heads * half {
            return;
        }
        let per_tok = n_heads * half;
        let tok = i / per_tok;
        let rem = i % per_tok;
        let h = rem / half;
        let k = rem % half;
        let base = (tok * n_heads * head_dim + h * head_dim) as usize;
        let (d0, d1) = if neox != 0 {
            (base + k as usize, base + (k + half) as usize)
        } else {
            (base + (2 * k) as usize, base + (2 * k + 1) as usize)
        };
        let cs = (tok * half + k) as usize;
        let (y0, y1) = math::rope_pair(*x.add(d0), *x.add(d1), *cos.add(cs), *sin.add(cs));
        *x.add(d0) = y0;
        *x.add(d1) = y1;
    }

    /// Parallel on-GPU greedy argmax per row (`logits` is `[n_rows, vocab]`, writes `out_ids[n_rows]`).
    /// Eliminates multi-megabyte host logit transfers during greedy decoding. Launch `grid_rows(n_rows)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn argmax_rows_f32(out_ids: *mut u32, logits: *const f32, n_rows: u32, vocab: u32) {
        let r = _block_idx_x() as u32;
        if r >= n_rows {
            return;
        }
        let t = _thread_idx_x() as u32;
        let bd = _block_dim_x() as u32;
        let row = logits.add(r as usize * vocab as usize);
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        let mut j = t;
        while j < vocab {
            let v = *row.add(j as usize);
            if v > best_v {
                best_v = v;
                best_i = j;
            }
            j += bd;
        }
        let sm = smem_f32();
        let vals = sm;
        let idxs = sm.add(bd as usize) as *mut u32;
        *vals.add(t as usize) = best_v;
        *idxs.add(t as usize) = best_i;
        _syncthreads();
        let mut step = bd >> 1;
        while step > 0 {
            if t < step {
                let tu = t as usize;
                let su = (t + step) as usize;
                let va = *vals.add(tu);
                let vb = *vals.add(su);
                let ia = *idxs.add(tu);
                let ib = *idxs.add(su);
                if vb > va || (vb == va && ib < ia) {
                    *vals.add(tu) = vb;
                    *idxs.add(tu) = ib;
                }
            }
            _syncthreads();
            step >>= 1;
        }
        if t == 0 {
            *out_ids.add(r as usize) = *idxs.add(0);
        }
    }

    // ==================================================================================
    // GPU Paged KV Cache Kernels (`F16` = 0, `BF16` = 1, `FP8_E4M3` = 2)
    // ==================================================================================

    /// Scatter `n_tokens` newly computed `K` and `V` rows (`[n_tokens, kv_dim]`, `kv_dim = n_kv_heads * head_dim`)
    /// into physical paged KV pools `k_pool` / `v_pool` (`[num_blocks * block_size, kv_dim]`)
    /// at physical token slot indices `slots[0..n_tokens] = block_id * block_size + offset`.
    /// Launch `grid(n_tokens * kv_dim)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_kv_write_f32(
        k_pool: *mut u8,
        v_pool: *mut u8,
        src_k: *const f32,
        src_v: *const f32,
        slots: *const u32,
        n_tokens: u32,
        kv_dim: u32,
        kv_dtype: u32,
    ) {
        let i = gid();
        if i >= n_tokens * kv_dim {
            return;
        }
        let tok = (i / kv_dim) as usize;
        let d = (i % kv_dim) as usize;
        let slot = *slots.add(tok) as usize;
        let dst_idx = slot * kv_dim as usize + d;
        math::write_kv_elem(k_pool, dst_idx, *src_k.add(i as usize), kv_dtype);
        math::write_kv_elem(v_pool, dst_idx, *src_v.add(i as usize), kv_dtype);
    }

    /// Warp-collaborative coalesced online-softmax helper shared by `paged_attn_decode_f32`,
    /// `paged_attn_prefill_f32`, and `paged_attn_decode_part_f32` (`block = (128, 1, 1)` = 4 warps).
    ///
    /// Each lane `lane` (`0..32`) holds `q_reg[0..16]` and `acc_reg[0..16]` (`d = c*32 + lane`,
    /// `hd <= 512`) in registers while the 4 warps stride `j = p_start + wid, p_start + wid + 4, ... < p_end`
    /// with ZERO `_syncthreads()` inside the KV loop and 100% coalesced `k_pool` / `v_pool` reads,
    /// followed by one 4-warp log-sum-exp reduction in shared memory (`4,128 B <= 8,192 B`).
    /// When `write_partial` is true, writes `[m_part, l_part, unnormalized_out[0..hd]]` to `dst_ptr`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn paged_attn_warp_range(
        dst_ptr: *mut f32,
        q_row: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        btable: *const u32,
        p_start: usize,
        p_end: usize,
        bs: usize,
        kv_stride: usize,
        kv_base: usize,
        hd: usize,
        scale: f32,
        softcap: f32,
        kv_dtype: u32,
        write_partial: bool,
    ) {
        let t = _thread_idx_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;

        let mut q_reg = [0.0f32; 16];
        let mut c = 0usize;
        while c < 16 {
            let d = c * 32 + lane;
            if d < hd {
                q_reg[c] = *q_row.add(d);
            }
            c += 1;
        }

        let mut m_w = f32::NEG_INFINITY;
        let mut l_w = 0.0f32;
        let mut acc_reg = [0.0f32; 16];

        let mut j = p_start + wid;
        while j < p_end {
            let phys_blk = *btable.add(j / bs) as usize;
            let blk_off = j % bs;
            let kv_off = (phys_blk * bs + blk_off) * kv_stride + kv_base;

            let mut partial = 0.0f32;
            let mut c = 0usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    partial += q_reg[c] * math::read_kv_elem(k_pool, kv_off + d, kv_dtype);
                }
                c += 1;
            }
            let dot = warp_sum_f32(partial);
            let raw = dot * scale;
            let s = if softcap > 0.0 { math::softcap_one(raw, softcap) } else { raw };

            let m_new = if s > m_w { s } else { m_w };
            let corr = if l_w > 0.0 { math::expf(m_w - m_new) } else { 0.0 };
            let pv = if s.is_finite() { math::expf(s - m_new) } else { 0.0 };
            l_w = l_w * corr + pv;
            m_w = m_new;

            let mut c = 0usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    let vv = math::read_kv_elem(v_pool, kv_off + d, kv_dtype);
                    acc_reg[c] = acc_reg[c] * corr + pv * vv;
                }
                c += 1;
            }
            j += 4;
        }

        let sm = smem_f32();
        if lane == 0 {
            *sm.add(wid) = m_w;
            *sm.add(4 + wid) = l_w;
        }
        _syncthreads();

        let mut m_max = f32::NEG_INFINITY;
        let mut w = 0usize;
        while w < 4 {
            let mw = *sm.add(w);
            let lw = *sm.add(4 + w);
            if lw > 0.0 && mw > m_max {
                m_max = mw;
            }
            w += 1;
        }

        if !m_max.is_finite() {
            if write_partial {
                if t == 0 {
                    *dst_ptr = f32::NEG_INFINITY;
                    *dst_ptr.add(1) = 0.0;
                }
            } else {
                let mut d = t;
                while d < hd {
                    *dst_ptr.add(d) = 0.0;
                    d += 128;
                }
            }
            return;
        }

        let mut l_tot = 0.0f32;
        let mut w = 0usize;
        while w < 4 {
            let mw = *sm.add(w);
            let lw = *sm.add(4 + w);
            if lw > 0.0 {
                l_tot += lw * math::expf(mw - m_max);
            }
            w += 1;
        }
        let w_scale = if l_w > 0.0 { math::expf(m_w - m_max) } else { 0.0 };
        let out_vec = if write_partial {
            if t == 0 {
                *dst_ptr = m_max;
                *dst_ptr.add(1) = l_tot;
            }
            dst_ptr.add(2)
        } else {
            dst_ptr
        };
        let post_scale = if write_partial {
            1.0
        } else if l_tot > 0.0 {
            1.0 / l_tot
        } else {
            0.0
        };

        let buf = sm.add(8); // [4][256] = 1024 f32
        let mut c = 0usize;
        while c < 8 {
            let d = c * 32 + lane;
            if d < hd {
                *buf.add(wid * 256 + d) = acc_reg[c] * w_scale;
            }
            c += 1;
        }
        _syncthreads();
        let n0 = if hd < 256 { hd } else { 256 };
        let mut d = t;
        while d < n0 {
            let sum = *buf.add(d) + *buf.add(256 + d) + *buf.add(512 + d) + *buf.add(768 + d);
            *out_vec.add(d) = sum * post_scale;
            d += 128;
        }

        if hd > 256 {
            _syncthreads();
            let mut c = 8usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    *buf.add(wid * 256 + (d - 256)) = acc_reg[c] * w_scale;
                }
                c += 1;
            }
            _syncthreads();
            let rem = hd - 256;
            let mut d = t;
            while d < rem {
                let sum = *buf.add(d) + *buf.add(256 + d) + *buf.add(512 + d) + *buf.add(768 + d);
                *out_vec.add(256 + d) = sum * post_scale;
                d += 128;
            }
        }
    }

    /// Multi-sequence batched PagedAttention decode (`m = B` sequences, 1 query token each):
    /// `block_tables` has shape `[B, max_blocks_per_seq]`, `seq_lens[b]` is total valid KV length
    /// (including the new decode token at `pos = seq_lens[b] - 1`). Supports `F16`/`BF16`/`FP8` KV,
    /// GQA/MQA, sliding `window` (`0` = global), and attention logit `softcap` (`0.0` = none).
    /// Launch: `grid = (B * n_q_heads, 1, 1)`, `block = (128, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_decode_f32(
        out: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_tables: *const u32,
        seq_lens: *const u32,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
    ) {
        let g = _block_idx_x() as u32;
        let b = g / n_q_heads;
        let h = g % n_q_heads;
        let seq_len = *seq_lens.add(b as usize);
        if seq_len == 0 {
            return;
        }
        let hd = head_dim as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = (b * n_q_heads + h) as usize * hd;
        let kv_base = kv_h as usize * hd;
        let btable = block_tables.add(b as usize * max_blocks_per_seq as usize);
        let start = if window > 0 && seq_len > window { seq_len - window } else { 0 };

        paged_attn_warp_range(
            out.add(q_off),
            q.add(q_off),
            k_pool,
            v_pool,
            btable,
            start as usize,
            seq_len as usize,
            block_size as usize,
            kv_stride,
            kv_base,
            hd,
            scale,
            softcap,
            kv_dtype,
            false,
        );
    }

    /// Fully unroll a `0..lim` loop (`lim <= 16`) with constant per-iteration indices.
    macro_rules! dec_unroll_g {
        ($v:ident, $gm:expr, $lim:expr, $body:block) => {{
            { let $v: usize = 0; if 0 < $gm && $v < $lim $body }
            { let $v: usize = 1; if 1 < $gm && $v < $lim $body }
            { let $v: usize = 2; if 2 < $gm && $v < $lim $body }
            { let $v: usize = 3; if 3 < $gm && $v < $lim $body }
            { let $v: usize = 4; if 4 < $gm && $v < $lim $body }
            { let $v: usize = 5; if 5 < $gm && $v < $lim $body }
            { let $v: usize = 6; if 6 < $gm && $v < $lim $body }
            { let $v: usize = 7; if 7 < $gm && $v < $lim $body }
            { let $v: usize = 8; if 8 < $gm && $v < $lim $body }
            { let $v: usize = 9; if 9 < $gm && $v < $lim $body }
            { let $v: usize = 10; if 10 < $gm && $v < $lim $body }
            { let $v: usize = 11; if 11 < $gm && $v < $lim $body }
            { let $v: usize = 12; if 12 < $gm && $v < $lim $body }
            { let $v: usize = 13; if 13 < $gm && $v < $lim $body }
            { let $v: usize = 14; if 14 < $gm && $v < $lim $body }
            { let $v: usize = 15; if 15 < $gm && $v < $lim $body }
        }};
    }

    macro_rules! dec_unroll16 {
        ($v:ident, $lim:expr, $body:block) => {{
            { let $v: usize = 0; if $v < $lim $body }
            { let $v: usize = 1; if $v < $lim $body }
            { let $v: usize = 2; if $v < $lim $body }
            { let $v: usize = 3; if $v < $lim $body }
            { let $v: usize = 4; if $v < $lim $body }
            { let $v: usize = 5; if $v < $lim $body }
            { let $v: usize = 6; if $v < $lim $body }
            { let $v: usize = 7; if $v < $lim $body }
            { let $v: usize = 8; if $v < $lim $body }
            { let $v: usize = 9; if $v < $lim $body }
            { let $v: usize = 10; if $v < $lim $body }
            { let $v: usize = 11; if $v < $lim $body }
            { let $v: usize = 12; if $v < $lim $body }
            { let $v: usize = 13; if $v < $lim $body }
            { let $v: usize = 14; if $v < $lim $body }
            { let $v: usize = 15; if $v < $lim $body }
        }};
    }

    /// Fully unroll a `0..lim` loop (`lim <= 4`) with constant per-iteration indices.
    macro_rules! dec_unroll4 {
        ($v:ident, $lim:expr, $body:block) => {{
            { let $v: usize = 0; if $v < $lim $body }
            { let $v: usize = 1; if $v < $lim $body }
            { let $v: usize = 2; if $v < $lim $body }
            { let $v: usize = 3; if $v < $lim $body }
        }};
    }

    /// 16-byte read-only global vector load (`ld.global.nc.v4.u32`); `ptr` must be 16-byte aligned.
    #[inline(always)]
    unsafe fn ld_nc_v4_u32(ptr: *const u8) -> [u32; 4] {
        let (a, b, c, d): (u32, u32, u32, u32);
        core::arch::asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            p = in(reg64) ptr,
            options(readonly, nostack),
        );
        [a, b, c, d]
    }

    /// 16-byte shared-memory vector load through a generic pointer (`ptr` 16-byte aligned).
    #[inline(always)]
    unsafe fn ld_shared_v4_f32(ptr: *const f32) -> [f32; 4] {
        #[repr(C, align(16))]
        struct F4([f32; 4]);
        (*(ptr as *const F4)).0
    }

    /// Two packed f16 (low / high halves of `pair`) → two f32 via hardware `cvt.f32.f16`.
    #[inline(always)]
    unsafe fn f16x2_to_f32x2(pair: u32) -> (f32, f32) {
        let (lo, hi): (u32, u32);
        core::arch::asm!(
            "{{ .reg .b16 %l, %h; .reg .f32 %a, %b; mov.b32 {{%l, %h}}, {p}; cvt.f32.f16 %a, %l; cvt.f32.f16 %b, %h; mov.b32 {lo}, %a; mov.b32 {hi}, %b; }}",
            p = in(reg32) pair,
            lo = out(reg32) lo,
            hi = out(reg32) hi,
            options(pure, nomem, nostack),
        );
        (f32::from_bits(lo), f32::from_bits(hi))
    }

    /// Four packed KV elements from one 32-bit word, as f32. FP8 E4M3 (`kv_dtype == 2`) is decoded
    /// exactly but scaled by `2^-8` (E4M3 bits shifted into an f16 — bias 7 vs 15 — and widened
    /// with `cvt`); callers fold the `256` back in. F16/BF16 words hold only 2 elements, so for
    /// those dtypes `w` and `w2` are consecutive words.
    #[inline(always)]
    unsafe fn kv_word4_to_f32(w: u32, w2: u32, kv_dtype: u32) -> [f32; 4] {
        if kv_dtype == 2 {
            let p01 = ((w & 0x80) << 8) | ((w & 0x7f) << 7) | ((w & 0x8000) << 16) | ((w & 0x7f00) << 15);
            let w_hi = w >> 16;
            let p23 = ((w_hi & 0x80) << 8) | ((w_hi & 0x7f) << 7) | ((w_hi & 0x8000) << 16) | ((w_hi & 0x7f00) << 15);
            let (a, b) = f16x2_to_f32x2(p01);
            let (c, d) = f16x2_to_f32x2(p23);
            [a, b, c, d]
        } else if kv_dtype == 0 {
            let (a, b) = f16x2_to_f32x2(w);
            let (c, d) = f16x2_to_f32x2(w2);
            [a, b, c, d]
        } else {
            [
                f32::from_bits(w << 16),
                f32::from_bits(w & 0xffff_0000),
                f32::from_bits(w2 << 16),
                f32::from_bits(w2 & 0xffff_0000),
            ]
        }
    }

    /// GQA-packed split-KV PagedAttention decode (one query token per sequence).
    ///
    /// One CTA per `(sequence, kv_head, split)` serves ALL `G = n_q_heads / n_kv_heads` query heads
    /// of the group, so every K/V row is read from the pool once per group (the per-q-head kernel
    /// re-read it `G` times). Keys are processed in chunks of 128:
    ///   * QK: thread `t` owns key `t` of the chunk and dots it against all `G` queries held in
    ///     shared memory (broadcast reads, no per-key warp reductions);
    ///   * online softmax per chunk (warp max/sum shuffles, `G` at a time);
    ///   * PV: thread `t` owns head dims `t + 128·nd` (`ND = head_dim / 128`) for all `G` heads.
    /// FP8 keys/values are decoded with a 4-op bit trick (scaled by 2⁻⁸, folded back exactly).
    ///
    /// Requires `head_dim % 128 == 0`, `G <= 16`, `G * ND <= 32`.
    /// `n_splits == 1`: writes normalized `out[b, h, :]`. `n_splits > 1`: writes
    /// `partials[((b*n_q + h) * n_splits + split) * (2 + hd)] = [m, l, unnormalized acc]` for
    /// [`paged_attn_decode_reduce_f32`]. Launch: `grid = (batch * n_kv_heads, n_splits)`, `block = 128`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn paged_attn_decode_gqa_core<const ND: usize, const GM: usize>(
        out: *mut f32,
        partials: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_tables: *const u32,
        seq_lens: *const u32,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
        n_splits: u32,
        sm: *mut f32,
        g_off: usize,
        g_n: usize,
    ) {
        let hd = ND * 128;
        let g_tot = (n_q_heads / n_kv_heads) as usize;
        let t = _thread_idx_x() as usize;
        let lane = t & 31;
        let wid = t >> 5;
        let cta = _block_idx_x() as u32;
        let b = cta / n_kv_heads;
        let kvh = cta % n_kv_heads;
        let split = _block_idx_y() as u32;

        // smem: sq [G][hd] (<= 4096 f32) | ss [16][128] | red_m [16][4] | red_l [16][4]
        let sq = sm;
        let ss = sm.add(4096);
        let red_m = ss.add(16 * 128);
        let red_l = red_m.add(64);

        let seq_len = *seq_lens.add(b as usize);
        let start = if window > 0 && seq_len > window { seq_len - window } else { 0 };
        let total = seq_len.saturating_sub(start);
        // >= 128 keys per split so short contexts leave most splits empty (they exit early).
        let per0 = (total + n_splits - 1) / n_splits;
        let per = if per0 < 128 { 128 } else { per0 };
        let p_start = start + split * per;
        let p_end = if p_start + per < seq_len { p_start + per } else { seq_len };
        if n_splits > 1 && p_start >= p_end {
            if t < g_n {
                let bh = b as usize * n_q_heads as usize + kvh as usize * g_tot + g_off + t;
                let dst = partials.add((bh * n_splits as usize + split as usize) * (2 + hd));
                *dst = f32::NEG_INFINITY;
                *dst.add(1) = 0.0;
            }
            return;
        }

        // Stage the group's queries, pre-scaled by `scale * 256` (undoes the FP8 2⁻⁸ decode).
        let kscale = if kv_dtype == 2 { scale * 256.0 } else { scale };
        let q_base = q.add(((b * n_q_heads + kvh * g_tot as u32) as usize + g_off) * hd);
        let mut i = t;
        while i < g_n * hd {
            *sq.add(i) = *q_base.add(i) * kscale;
            i += 128;
        }
        _syncthreads();

        let kv_stride = (n_kv_heads as usize) * hd;
        let kv_base = kvh as usize * hd;
        let bs = block_size as usize;
        let btable = block_tables.add(b as usize * max_blocks_per_seq as usize);
        let esz = if kv_dtype == 2 { 1usize } else { 2usize };

        let mut m_run = [f32::NEG_INFINITY; 16];
        let mut l_run = [0.0f32; 16];
        // PV ownership: `QD = hd/4` threads cover one V row (4 dims each), `KG = 128/QD` key groups.
        let qd = hd / 4;
        let kg_n = 128 / qd;
        let kg = t / qd;
        let dq = t % qd;
        let mut acc = [[0.0f32; 4]; 16];

        let mut c0 = p_start as usize;
        while c0 < p_end as usize {
            // ---- QK: thread t scores key c0 + t against every query head of the group ----
            let j = c0 + t;
            let mut sc = [0.0f32; 16];
            let valid = j < p_end as usize;
            if valid {
                let phys = *btable.add(j / bs) as usize;
                let row = (phys * bs + j % bs) * kv_stride + kv_base;
                let kp = k_pool.add(row * esz);
                // 64 bytes (4 x 16-byte loads) in flight per step.
                let row_bytes = hd * esz;
                let mut off = 0usize;
                while off < row_bytes {
                    let w0 = ld_nc_v4_u32(kp.add(off));
                    let w1 = ld_nc_v4_u32(kp.add(off + 16));
                    let w2 = ld_nc_v4_u32(kp.add(off + 32));
                    let w3 = ld_nc_v4_u32(kp.add(off + 48));
                    let words = [w0, w1, w2, w3];
                    dec_unroll4!(wi, 4, {
                        let ws = words[wi];
                        if kv_dtype == 2 {
                            // 16 FP8 elements at element offset off + wi*16.
                            dec_unroll4!(u, 4, {
                                let kv = kv_word4_to_f32(ws[u], 0, 2);
                                let d = off + wi * 16 + u * 4;
                                dec_unroll_g!(g, GM, g_n, {
                                    let qv = ld_shared_v4_f32(sq.add(g * hd + d));
                                    sc[g] += qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3];
                                });
                            });
                        } else {
                            // 8 F16/BF16 elements at element offset (off + wi*16) / 2.
                            dec_unroll4!(u, 2, {
                                let kv = kv_word4_to_f32(ws[u * 2], ws[u * 2 + 1], kv_dtype);
                                let d = (off + wi * 16) / 2 + u * 4;
                                dec_unroll_g!(g, GM, g_n, {
                                    let qv = ld_shared_v4_f32(sq.add(g * hd + d));
                                    sc[g] += qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3];
                                });
                            });
                        }
                    });
                    off += 64;
                }
            }
            // ---- softcap + chunk max per head ----
            dec_unroll_g!(g, GM, g_n, {
                let mut sv = if valid { sc[g] } else { f32::NEG_INFINITY };
                if valid && softcap > 0.0 {
                    sv = math::softcap_one(sv, softcap);
                }
                sc[g] = sv;
                let mx = warp_max_f32(sv);
                if lane == 0 {
                    *red_m.add(g * 4 + wid) = mx;
                }
            });
            _syncthreads();
            let mut corr = [0.0f32; 16];
            dec_unroll_g!(g, GM, g_n, {
                let mut cm = *red_m.add(g * 4);
                let mut w = 1usize;
                while w < 4 {
                    let v = *red_m.add(g * 4 + w);
                    if v > cm {
                        cm = v;
                    }
                    w += 1;
                }
                let m_new = if cm > m_run[g] { cm } else { m_run[g] };
                corr[g] = if m_run[g] == f32::NEG_INFINITY { 0.0 } else { math::expf(m_run[g] - m_new) };
                m_run[g] = m_new;
                let pv = if valid { math::expf(sc[g] - m_new) } else { 0.0 };
                *ss.add(g * 128 + t) = pv;
                let sum = warp_sum_f32(pv);
                if lane == 0 {
                    *red_l.add(g * 4 + wid) = sum;
                }
            });
            _syncthreads();
            dec_unroll_g!(g, GM, g_n, {
                let lsum = *red_l.add(g * 4) + *red_l.add(g * 4 + 1) + *red_l.add(g * 4 + 2) + *red_l.add(g * 4 + 3);
                l_run[g] = l_run[g] * corr[g] + lsum;
                acc[g][0] *= corr[g];
                acc[g][1] *= corr[g];
                acc[g][2] *= corr[g];
                acc[g][3] *= corr[g];
            });
            // ---- PV: key group kg takes keys kg, kg+KG, ...; 4 keys of loads in flight ----
            let n_keys = if p_end as usize - c0 < 128 { p_end as usize - c0 } else { 128 };
            let mut jj = kg;
            while jj < n_keys {
                let mut vw = [[0.0f32; 4]; 4];
                let mut jv = [usize::MAX; 4];
                dec_unroll4!(u, 4, {
                    let jx = jj + u * kg_n;
                    if jx < n_keys {
                        let jk = c0 + jx;
                        let phys = *btable.add(jk / bs) as usize;
                        let row = (phys * bs + jk % bs) * kv_stride + kv_base + dq * 4;
                        vw[u] = if kv_dtype == 2 {
                            kv_word4_to_f32(ld_nc_u32(v_pool.add(row)), 0, 2)
                        } else {
                            let p2 = v_pool.add(row * 2);
                            kv_word4_to_f32(ld_nc_u32(p2), ld_nc_u32(p2.add(4)), kv_dtype)
                        };
                        jv[u] = jx;
                    }
                });
                dec_unroll4!(u, 4, {
                    if jv[u] != usize::MAX {
                        let v = vw[u];
                        let jx = jv[u];
                        dec_unroll_g!(g, GM, g_n, {
                            let pv = *ss.add(g * 128 + jx);
                            acc[g][0] += pv * v[0];
                            acc[g][1] += pv * v[1];
                            acc[g][2] += pv * v[2];
                            acc[g][3] += pv * v[3];
                        });
                    }
                });
                jj += 4 * kg_n;
            }
            _syncthreads();
            c0 += 128;
        }

        // ---- combine key groups through smem (reuses `ss`), then write ----
        let vscale = if kv_dtype == 2 { 256.0f32 } else { 1.0 };
        dec_unroll_g!(g, GM, g_n, {
            if kg > 0 {
                let dst = ss.add((kg - 1) * hd + dq * 4);
                *dst = acc[g][0];
                *dst.add(1) = acc[g][1];
                *dst.add(2) = acc[g][2];
                *dst.add(3) = acc[g][3];
            }
            _syncthreads();
            if kg == 0 {
                let mut a = acc[g];
                let mut k2 = 1usize;
                while k2 < kg_n {
                    let src = ss.add((k2 - 1) * hd + dq * 4);
                    a[0] += *src;
                    a[1] += *src.add(1);
                    a[2] += *src.add(2);
                    a[3] += *src.add(3);
                    k2 += 1;
                }
                let h = kvh as usize * g_tot + g_off + g;
                let bh = b as usize * n_q_heads as usize + h;
                if n_splits > 1 {
                    let dst = partials.add((bh * n_splits as usize + split as usize) * (2 + hd));
                    let empty = l_run[g] <= 0.0;
                    if t == 0 {
                        *dst = if empty { f32::NEG_INFINITY } else { m_run[g] };
                        *dst.add(1) = if empty { 0.0 } else { l_run[g] };
                    }
                    let o = dst.add(2 + dq * 4);
                    *o = a[0] * vscale;
                    *o.add(1) = a[1] * vscale;
                    *o.add(2) = a[2] * vscale;
                    *o.add(3) = a[3] * vscale;
                } else {
                    let inv = if l_run[g] > 0.0 { vscale / l_run[g] } else { 0.0 };
                    let o = out.add(bh * hd + dq * 4);
                    *o = a[0] * inv;
                    *o.add(1) = a[1] * inv;
                    *o.add(2) = a[2] * inv;
                    *o.add(3) = a[3] * inv;
                }
            }
            _syncthreads();
        });
    }

    macro_rules! decode_gqa_kernel {
        ($name:ident, $nd:expr) => {
            /// See [`paged_attn_decode_gqa_core`] (head_dim = 128 · ND).
            #[no_mangle]
            #[allow(clippy::too_many_arguments)]
            pub unsafe extern "ptx-kernel" fn $name(
                out: *mut f32,
                partials: *mut f32,
                q: *const f32,
                k_pool: *const u8,
                v_pool: *const u8,
                block_tables: *const u32,
                seq_lens: *const u32,
                max_blocks_per_seq: u32,
                block_size: u32,
                n_q_heads: u32,
                n_kv_heads: u32,
                scale: f32,
                window: u32,
                softcap: f32,
                kv_dtype: u32,
                n_splits: u32,
            ) {
                let sm_ptr: u64;
                core::arch::asm!(
                    ".shared .align 16 .b8 tllm_dec_gqa_smem[25600];",
                    "cvta.shared.u64 {0}, tllm_dec_gqa_smem;",
                    out(reg64) sm_ptr,
                );
                let g_tot = (n_q_heads / n_kv_heads) as usize;
                let hgroups = _grid_dim_z() as usize;
                let b = (_block_idx_x() as u32 / n_kv_heads) as usize;
                let zi = _block_idx_z() as usize;
                // Short contexts: split the query heads over `gridDim.z` CTAs (<= 4 heads each, a 4x smaller
                // unrolled body). Long contexts are bandwidth-bound: group 0 takes every head.
                if hgroups > 1 && g_tot.div_ceil(hgroups) <= 4 && *seq_lens.add(b) <= 1024 {
                    let ghs = g_tot.div_ceil(hgroups);
                    let g_off = zi * ghs;
                    if g_off >= g_tot {
                        return;
                    }
                    let g_n = if g_tot - g_off < ghs { g_tot - g_off } else { ghs };
                    paged_attn_decode_gqa_core::<{ $nd }, 4>(
                        out, partials, q, k_pool, v_pool, block_tables, seq_lens, max_blocks_per_seq, block_size,
                        n_q_heads, n_kv_heads, scale, window, softcap, kv_dtype, n_splits, sm_ptr as *mut f32,
                        g_off, g_n,
                    );
                } else if zi == 0 {
                    paged_attn_decode_gqa_core::<{ $nd }, 16>(
                        out, partials, q, k_pool, v_pool, block_tables, seq_lens, max_blocks_per_seq, block_size,
                        n_q_heads, n_kv_heads, scale, window, softcap, kv_dtype, n_splits, sm_ptr as *mut f32,
                        0, g_tot,
                    );
                }
            }
        };
    }
    decode_gqa_kernel!(paged_attn_decode_gqa_d128, 1);
    decode_gqa_kernel!(paged_attn_decode_gqa_d256, 2);
    decode_gqa_kernel!(paged_attn_decode_gqa_d512, 4);

    /// Split-KV PagedAttention decode stage 1: splits each `(b, q_head)` KV sequence across
    /// `n_parts` CTAs (`grid = (B * n_q_heads * n_parts, 1, 1)`, `block = (128, 1, 1)`), writing
    /// `[m_part, l_part, unnormalized_out[0..head_dim]]` into `partials`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_decode_part_f32(
        partials: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_tables: *const u32,
        seq_lens: *const u32,
        max_blocks_per_seq: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: u32,
        softcap: f32,
        kv_dtype: u32,
        n_parts: u32,
    ) {
        let g = _block_idx_x() as u32;
        let bh = g / n_parts;
        let part = g % n_parts;
        let b = bh / n_q_heads;
        let h = bh % n_q_heads;
        let hd = head_dim as usize;
        let slot_out = partials.add((g as usize) * (2 + hd));

        let seq_len = *seq_lens.add(b as usize);
        let start = if window > 0 && seq_len > window { seq_len - window } else { 0 };
        let total = seq_len.saturating_sub(start);
        let chunk = (total + n_parts - 1) / n_parts;
        let p_start = start + part * chunk;
        let p_end = if p_start + chunk < seq_len { p_start + chunk } else { seq_len };
        if chunk == 0 || p_start >= p_end {
            if _thread_idx_x() == 0 {
                *slot_out = f32::NEG_INFINITY;
                *slot_out.add(1) = 0.0;
            }
            return;
        }

        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = bh as usize * hd;
        let kv_base = kv_h as usize * hd;
        let btable = block_tables.add(b as usize * max_blocks_per_seq as usize);

        paged_attn_warp_range(
            slot_out,
            q.add(q_off),
            k_pool,
            v_pool,
            btable,
            p_start as usize,
            p_end as usize,
            block_size as usize,
            kv_stride,
            kv_base,
            hd,
            scale,
            softcap,
            kv_dtype,
            true,
        );
    }

    /// Split-KV PagedAttention decode stage 2: log-sum-exp reduction across `n_parts` (`<= 128`)
    /// partial tiles for each `(b, q_head)`. Launch: `grid = (B * n_q_heads, 1, 1)`, `block = (128, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_decode_reduce_f32(
        out: *mut f32,
        partials: *const f32,
        n_total_heads: u32,
        n_parts: u32,
        head_dim: u32,
    ) {
        let bh = _block_idx_x() as usize;
        if bh >= n_total_heads as usize {
            return;
        }
        // smem: m[128] | w[128] (n_parts <= 128; extra parts are ignored).
        let sm_ptr: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_dec_reduce_smem[1024];",
            "cvta.shared.u64 {0}, tllm_dec_reduce_smem;",
            out(reg64) sm_ptr,
        );
        let sm_m = sm_ptr as *mut f32;
        let sm_w = sm_m.add(128);
        let t = _thread_idx_x() as usize;
        let bd = _block_dim_x() as usize;
        let hd = head_dim as usize;
        let np = if n_parts > 128 { 128 } else { n_parts as usize };
        let part_stride = 2 + hd;
        let base = bh * (n_parts as usize) * part_stride;

        // Each thread stages one part's (m, l); empty parts (l == 0) get m = -inf.
        let mut p = t;
        while p < np {
            let mp = *partials.add(base + p * part_stride);
            let lp = *partials.add(base + p * part_stride + 1);
            let ok = lp > 0.0 && mp.is_finite();
            *sm_m.add(p) = if ok { mp } else { f32::NEG_INFINITY };
            *sm_w.add(p) = if ok { lp } else { 0.0 };
            p += bd;
        }
        _syncthreads();
        let mut m_max = f32::NEG_INFINITY;
        let mut p = 0usize;
        while p < np {
            let mp = *sm_m.add(p);
            if mp > m_max {
                m_max = mp;
            }
            p += 1;
        }
        if !m_max.is_finite() {
            let mut d = t;
            while d < hd {
                *out.add(bh * hd + d) = 0.0;
                d += bd;
            }
            return;
        }
        _syncthreads();
        // w[p] = exp(m_p - m_max); l_tot = sum l_p * w[p].
        let mut p = t;
        while p < np {
            let mp = *sm_m.add(p);
            let lp = *sm_w.add(p);
            let w = if lp > 0.0 { math::expf(mp - m_max) } else { 0.0 };
            *sm_m.add(p) = lp * w;
            *sm_w.add(p) = w;
            p += bd;
        }
        _syncthreads();
        let mut l_tot = 0.0f32;
        let mut p = 0usize;
        while p < np {
            l_tot += *sm_m.add(p);
            p += 1;
        }
        let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
        let mut d = t;
        while d < hd {
            let mut acc = 0.0f32;
            let mut p = 0usize;
            while p < np {
                let w = *sm_w.add(p);
                if w > 0.0 {
                    acc += w * *partials.add(base + p * part_stride + 2 + d);
                }
                p += 1;
            }
            *out.add(bh * hd + d) = acc * inv_l;
            d += bd;
        }
    }

    /// Chunked-prefill & prefix-cache-aware PagedAttention: `q` has `chunk_len` tokens starting
    /// at absolute sequence position `start_pos`; token `i` (`pos = start_pos + i`) attends causally
    /// over `0..=pos` in `block_table` (which seamlessly includes cached prefix blocks `0..start_pos`!).
    /// Launch: `grid = (chunk_len * n_q_heads, 1, 1)`, `block = (128, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_prefill_f32(
        out: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_table: *const u32,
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
    ) {
        let g = _block_idx_x() as u32;
        let qi = g / n_q_heads;
        if qi >= chunk_len {
            return;
        }
        let h = g % n_q_heads;
        let p = start_pos + qi;
        let seq_len = p + 1;
        let hd = head_dim as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = (qi * n_q_heads + h) as usize * hd;
        let kv_base = kv_h as usize * hd;
        let start = if window > 0 && seq_len > window { seq_len - window } else { 0 };

        paged_attn_warp_range(
            out.add(q_off),
            q.add(q_off),
            k_pool,
            v_pool,
            block_table,
            start as usize,
            seq_len as usize,
            block_size as usize,
            kv_stride,
            kv_base,
            hd,
            scale,
            softcap,
            kv_dtype,
            false,
        );
    }

    /// SRAM-tiled FlashInfer-style GQA Paged Prefill Attention (`head_dim <= 512`, `n_q_heads % n_kv_heads == 0`):
    /// Each CTA (`block = (32, 4, 1)` = 4 warps) computes **8 `(qi, q_head)` rows** that share the SAME
    /// `kv_head` (`grid = (ceil((chunk_len * gqa_ratio) / 8), n_kv_heads, 1)`), staging `KV_TILE = 8` KV vectors
    /// (`32 KB` `.shared`: `sm_k[8, 512]` + `sm_v[8, 512]`) ONCE from paged `FP8`/`BF16`/`F16` global memory
    /// and reusing them across all 8 queries in SRAM (`8×` DRAM read reduction + `8×` FP8 decode reduction!).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_flash_prefill_f32(
        out: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_table: *const u32,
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
    ) {
        const KV_TILE: usize = 8;
        let sm_ptr: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_flash_smem[32768];",
            "cvta.shared.u64 {0}, tllm_flash_smem;",
            out(reg64) sm_ptr,
        );
        let sm_k = sm_ptr as *mut f32; // [8 * 512] = 4,096 f32 (16 KB)
        let sm_v = sm_k.add(4096); // [8 * 512] = 4,096 f32 (16 KB)

        let kv_h = _block_idx_y() as u32;
        if kv_h >= n_kv_heads || chunk_len == 0 {
            return;
        }
        let gqa = n_q_heads / n_kv_heads;
        let tile_q_base = _block_idx_x() as u32 * 8;
        if tile_q_base >= chunk_len * gqa {
            return;
        }

        let wid = _thread_idx_y() as usize; // 0..4
        let lane = _thread_idx_x() as usize; // 0..32
        let hd = head_dim as usize;
        let bs = block_size as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_base = (kv_h * head_dim) as usize;

        // Compute CTA-wide `[tile_kv_start, tile_kv_end)` over the 8 queries in this CTA.
        let mut tile_kv_start = usize::MAX;
        let mut tile_kv_end = 0usize;
        let mut r = 0u32;
        while r < 8 {
            let lq = tile_q_base + r;
            if lq < chunk_len * gqa {
                let qi = lq / gqa;
                let seq_len = (start_pos + qi + 1) as usize;
                let st = if window > 0 && seq_len > window as usize { seq_len - window as usize } else { 0 };
                if st < tile_kv_start {
                    tile_kv_start = st;
                }
                if seq_len > tile_kv_end {
                    tile_kv_end = seq_len;
                }
            }
            r += 1;
        }
        if tile_kv_start >= tile_kv_end {
            return;
        }

        // Warp `wid` owns 2 queries: `r0 = 2 * wid` and `r1 = 2 * wid + 1`.
        let lq0 = tile_q_base + (wid as u32) * 2;
        let lq1 = lq0 + 1;
        let valid_q0 = lq0 < chunk_len * gqa;
        let valid_q1 = lq1 < chunk_len * gqa;

        let (qi0, qh0, p0, st0) = if valid_q0 {
            let qi = lq0 / gqa;
            let qh = kv_h * gqa + (lq0 % gqa);
            let p = (start_pos + qi) as usize;
            let seq_len = p + 1;
            let st = if window > 0 && seq_len > window as usize { seq_len - window as usize } else { 0 };
            (qi as usize, qh as usize, p, st)
        } else {
            (0, 0, 0, usize::MAX)
        };
        let (qi1, qh1, p1, st1) = if valid_q1 {
            let qi = lq1 / gqa;
            let qh = kv_h * gqa + (lq1 % gqa);
            let p = (start_pos + qi) as usize;
            let seq_len = p + 1;
            let st = if window > 0 && seq_len > window as usize { seq_len - window as usize } else { 0 };
            (qi as usize, qh as usize, p, st)
        } else {
            (0, 0, 0, usize::MAX)
        };

        let q0_ptr = q.add((qi0 * (n_q_heads as usize) + qh0) * hd);
        let q1_ptr = q.add((qi1 * (n_q_heads as usize) + qh1) * hd);
        let mut q0_reg = [0.0f32; 16];
        let mut q1_reg = [0.0f32; 16];
        let mut c = 0usize;
        while c < 16 {
            let d = c * 32 + lane;
            if d < hd {
                if valid_q0 {
                    q0_reg[c] = *q0_ptr.add(d);
                }
                if valid_q1 {
                    q1_reg[c] = *q1_ptr.add(d);
                }
            }
            c += 1;
        }

        let mut m0 = f32::NEG_INFINITY;
        let mut l0 = 0.0f32;
        let mut acc0 = [0.0f32; 16];

        let mut m1 = f32::NEG_INFINITY;
        let mut l1 = 0.0f32;
        let mut acc1 = [0.0f32; 16];

        let mut kv_t0 = tile_kv_start;
        while kv_t0 < tile_kv_end {
            // 1. Stage `KV_TILE = 8` KV vectors (`2` vectors per warp) into SRAM coalesced!
            let mut pass = 0usize;
            while pass < 2 {
                let ts = wid + pass * 4; // 0..8
                let j = kv_t0 + ts;
                if j < tile_kv_end {
                    let phys_blk = *block_table.add(j / bs) as usize;
                    let kv_off = (phys_blk * bs + (j % bs)) * kv_stride + kv_base;
                    let dst_k = sm_k.add(ts * hd);
                    let dst_v = sm_v.add(ts * hd);
                    let mut d = lane;
                    while d < hd {
                        *dst_k.add(d) = math::read_kv_elem(k_pool, kv_off + d, kv_dtype);
                        *dst_v.add(d) = math::read_kv_elem(v_pool, kv_off + d, kv_dtype);
                        d += 32;
                    }
                }
                pass += 1;
            }
            _syncthreads();

            // 2. Consume staged KV tile from SRAM across both queries `r0` and `r1` (`0..16` constant bound -> 0 spills)!
            let tile_lim = (tile_kv_end - kv_t0).min(KV_TILE);
            let mut ts = 0usize;
            while ts < tile_lim {
                let j = kv_t0 + ts;
                let src_k = sm_k.add(ts * hd);
                let src_v = sm_v.add(ts * hd);

                let mut part0 = 0.0f32;
                let mut part1 = 0.0f32;
                let mut c = 0usize;
                while c < 16 {
                    let d = c * 32 + lane;
                    if d < hd {
                        let kv = *src_k.add(d);
                        part0 += q0_reg[c] * kv;
                        part1 += q1_reg[c] * kv;
                    }
                    c += 1;
                }
                let dot0 = warp_sum_f32(part0);
                let dot1 = warp_sum_f32(part1);

                let act0 = valid_q0 && j >= st0 && j <= p0;
                let act1 = valid_q1 && j >= st1 && j <= p1;

                let (corr0, pv0) = if act0 {
                    let raw = dot0 * scale;
                    let s = if softcap > 0.0 { math::softcap_one(raw, softcap) } else { raw };
                    let mn = if s > m0 { s } else { m0 };
                    let cr = if l0 > 0.0 { math::expf(m0 - mn) } else { 0.0 };
                    let pv = if s.is_finite() { math::expf(s - mn) } else { 0.0 };
                    l0 = l0 * cr + pv;
                    m0 = mn;
                    (cr, pv)
                } else {
                    (1.0, 0.0)
                };

                let (corr1, pv1) = if act1 {
                    let raw = dot1 * scale;
                    let s = if softcap > 0.0 { math::softcap_one(raw, softcap) } else { raw };
                    let mn = if s > m1 { s } else { m1 };
                    let cr = if l1 > 0.0 { math::expf(m1 - mn) } else { 0.0 };
                    let pv = if s.is_finite() { math::expf(s - mn) } else { 0.0 };
                    l1 = l1 * cr + pv;
                    m1 = mn;
                    (cr, pv)
                } else {
                    (1.0, 0.0)
                };

                if act0 || act1 {
                    let mut c = 0usize;
                    while c < 16 {
                        let d = c * 32 + lane;
                        if d < hd {
                            let vv = *src_v.add(d);
                            if act0 {
                                acc0[c] = acc0[c] * corr0 + pv0 * vv;
                            }
                            if act1 {
                                acc1[c] = acc1[c] * corr1 + pv1 * vv;
                            }
                        }
                        c += 1;
                    }
                }

                ts += 1;
            }
            _syncthreads();
            kv_t0 += KV_TILE;
        }

        if valid_q0 {
            let out0 = out.add((qi0 * (n_q_heads as usize) + qh0) * hd);
            let inv0 = if l0 > 0.0 && m0.is_finite() { 1.0 / l0 } else { 0.0 };
            let mut c = 0usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    *out0.add(d) = acc0[c] * inv0;
                }
                c += 1;
            }
        }
        if valid_q1 {
            let out1 = out.add((qi1 * (n_q_heads as usize) + qh1) * hd);
            let inv1 = if l1 > 0.0 && m1.is_finite() { 1.0 / l1 } else { 0.0 };
            let mut c = 0usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    *out1.add(d) = acc1[c] * inv1;
                }
                c += 1;
            }
        }
    }

    // ==================================================================================
    // Phase 5 Frontier Kernels: Causal Conv1D, Gated-DeltaNet Scan, DSA Sparse Attention,
    // and Hyper-Connection Residual Mixing (`NemoChonk`, `DeepSeek`, `DFlash`)
    // ==================================================================================

    /// Single-step per-channel causal short convolution (`kernel_size >= 2`, e.g. 2 or 4):
    /// `conv_state` holds `(kernel_size - 1) * dim` values (oldest tap first), `w` is `[dim, kernel_size]`,
    /// `bias` is optional `[dim]` (null if none). Updates `conv_state` in place and optionally applies SiLU.
    /// Launch `grid(dim)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn causal_conv1d_step_f32(
        out: *mut f32,
        conv_state: *mut f32,
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        dim: u32,
        kernel_size: u32,
        apply_silu: u32,
    ) {
        let c = gid() as usize;
        let d = dim as usize;
        if c >= d {
            return;
        }
        let ks = kernel_size as usize;
        let hist = ks.saturating_sub(1);
        let has_b = !(bias as usize == 0);
        let mut acc = if has_b { *bias.add(c) } else { 0.0 };
        let mut t = 0usize;
        while t < hist {
            acc += *conv_state.add(t * d + c) * *w.add(c * ks + t);
            t += 1;
        }
        let xv = *x.add(c);
        acc += xv * *w.add(c * ks + hist);
        let mut s = 0usize;
        while s + 1 < hist {
            *conv_state.add(s * d + c) = *conv_state.add((s + 1) * d + c);
            s += 1;
        }
        if hist > 0 {
            *conv_state.add((hist - 1) * d + c) = xv;
        }
        *out.add(c) = if apply_silu != 0 { math::silu_one(acc) } else { acc };
    }

    /// Gated-DeltaNet / Mamba-2 recurrent linear-attention step (`NemoChonk`):
    /// One CTA (`block = 128`) per head `h` (`grid = n_heads`). Updates `state[h, head_k, head_v]`
    /// via Householder/Delta rank-1 rule `S = alpha * S + beta * k_hat ⊗ (v - S^T k_hat)` and
    /// emits `out[h, :] = S^T q_hat`. Matches `tllm_core::ops::gated_delta_step_cpu`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gated_delta_step_f32(
        out: *mut f32,
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        decay: *const f32,
        beta: *const f32,
        n_heads: u32,
        head_k: u32,
        head_v: u32,
    ) {
        let h = _block_idx_x() as usize;
        if h >= n_heads as usize {
            return;
        }
        let t = _thread_idx_x() as usize;
        let bd = _block_dim_x() as usize;
        let lane = t & 31;
        let wid = t >> 5;
        let hk = head_k as usize;
        let hv = head_v as usize;

        let qh = q.add(h * hk);
        let kh = k.add(h * hk);
        let vh = v.add(h * hv);

        let mut qs = 0.0f32;
        let mut ks = 0.0f32;
        let mut i = t;
        while i < hk {
            let qv = *qh.add(i);
            let kv = *kh.add(i);
            qs += qv * qv;
            ks += kv * kv;
            i += bd;
        }
        let q_wsum = warp_sum_f32(qs);
        let k_wsum = warp_sum_f32(ks);
        let sm = smem_f32();
        if lane == 0 {
            *sm.add(wid) = q_wsum;
            *sm.add(4 + wid) = k_wsum;
        }
        _syncthreads();
        if t == 0 {
            let n_warps = bd >> 5;
            let mut qt = 0.0f32;
            let mut kt = 0.0f32;
            let mut w = 0usize;
            while w < n_warps {
                qt += *sm.add(w);
                kt += *sm.add(4 + w);
                w += 1;
            }
            let qn = math::sqrtf(qt);
            let kn = math::sqrtf(kt);
            let scale = 1.0 / math::sqrtf(hk as f32);
            *sm.add(8) = scale / (if qn > 1e-6 { qn } else { 1e-6 });
            *sm.add(9) = 1.0 / (if kn > 1e-6 { kn } else { 1e-6 });
        }
        _syncthreads();
        let q_inv = *sm.add(8);
        let k_inv = *sm.add(9);
        let q_hat = sm.add(16);
        let k_hat = sm.add(16 + hk);
        let mut i = t;
        while i < hk {
            *q_hat.add(i) = *qh.add(i) * q_inv;
            *k_hat.add(i) = *kh.add(i) * k_inv;
            i += bd;
        }
        _syncthreads();

        let alpha = *decay.add(h);
        let b_val = *beta.add(h);
        let s_base = h * hk * hv;
        let mut j = t;
        while j < hv {
            let mut pred = 0.0f32;
            let mut ii = 0usize;
            while ii < hk {
                let idx = s_base + ii * hv + j;
                let sv = *state.add(idx) * alpha;
                *state.add(idx) = sv;
                pred += sv * *k_hat.add(ii);
                ii += 1;
            }
            let delta = b_val * (*vh.add(j) - pred);
            let mut o = 0.0f32;
            let mut ii2 = 0usize;
            while ii2 < hk {
                let idx = s_base + ii2 * hv + j;
                let sv = *state.add(idx) + *k_hat.add(ii2) * delta;
                *state.add(idx) = sv;
                o += sv * *q_hat.add(ii2);
                ii2 += 1;
            }
            *out.add(h * hv + j) = o;
            j += bd;
        }
    }

    /// Scatter `n_tokens × idx_dim` DSA indexer keys into a physical paged `FP8_E4M3` pool (`1 B/elem`).
    /// Launch `grid(n_tokens * idx_dim)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_index_write_fp8_f32(
        idx_pool: *mut u8,
        src_k_idx: *const f32,
        slots: *const u32,
        n_tokens: u32,
        idx_dim: u32,
    ) {
        let i = gid();
        if i >= n_tokens * idx_dim {
            return;
        }
        let tok = (i / idx_dim) as usize;
        let d = (i % idx_dim) as usize;
        let slot = *slots.add(tok) as usize;
        *idx_pool.add(slot * idx_dim as usize + d) = math::f32_to_e4m3(*src_k_idx.add(i as usize));
    }

    /// Score `seq_len` paged `FP8_E4M3` indexer keys against query indexer `q_idx[idx_dim]`.
    /// Launch `grid(seq_len)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_index_score_fp8_f32(
        scores: *mut f32,
        q_idx: *const f32,
        idx_pool: *const u8,
        block_table: *const u32,
        seq_len: u32,
        block_size: u32,
        idx_dim: u32,
        scale: f32,
    ) {
        let j = gid();
        if j >= seq_len {
            return;
        }
        let phys_blk = *block_table.add((j / block_size) as usize) as usize;
        let blk_off = (j % block_size) as usize;
        let slot = phys_blk * block_size as usize + blk_off;
        let base = slot * idx_dim as usize;
        let mut dot = 0.0f32;
        let mut d = 0usize;
        while d < idx_dim as usize {
            dot += *q_idx.add(d) * math::e4m3_to_f32(*idx_pool.add(base + d));
            d += 1;
        }
        *scores.add(j as usize) = dot * scale;
    }

    /// DSA Sparse PagedAttention over `n_selected` top-k token indices `selected_pos[0..n_selected]`:
    /// warp-collaborative coalesced online softmax (`4` warps stride `idx = wid, wid+4, ... < n_selected`
    /// with register-resident `q_reg`/`acc_reg` and zero `_syncthreads()` inside the KV loop).
    /// Launch: `grid = (n_q_heads, 1, 1)`, `block = (128, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_dsa_sparse_f32(
        out: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_table: *const u32,
        selected_pos: *const u32,
        n_selected: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        softcap: f32,
        kv_dtype: u32,
    ) {
        let h = _block_idx_x() as u32;
        if h >= n_q_heads || n_selected == 0 {
            return;
        }
        let t = _thread_idx_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;
        let hd = head_dim as usize;
        let bs = block_size as usize;
        let kv_stride = (n_kv_heads * head_dim) as usize;
        let kv_h = h * n_kv_heads / n_q_heads;
        let q_off = h as usize * hd;
        let kv_base = kv_h as usize * hd;
        let n_sel = n_selected as usize;

        let mut q_reg = [0.0f32; 16];
        let mut c = 0usize;
        while c < 16 {
            let d = c * 32 + lane;
            if d < hd {
                q_reg[c] = *q.add(q_off + d);
            }
            c += 1;
        }

        let mut m_w = f32::NEG_INFINITY;
        let mut l_w = 0.0f32;
        let mut acc_reg = [0.0f32; 16];

        let mut idx = wid;
        while idx < n_sel {
            let j = *selected_pos.add(idx) as usize;
            let phys_blk = *block_table.add(j / bs) as usize;
            let blk_off = j % bs;
            let kv_off = (phys_blk * bs + blk_off) * kv_stride + kv_base;

            let mut partial = 0.0f32;
            let mut c = 0usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    partial += q_reg[c] * math::read_kv_elem(k_pool, kv_off + d, kv_dtype);
                }
                c += 1;
            }
            let dot = warp_sum_f32(partial);
            let raw = dot * scale;
            let s = if softcap > 0.0 { math::softcap_one(raw, softcap) } else { raw };

            let m_new = if s > m_w { s } else { m_w };
            let corr = if l_w > 0.0 { math::expf(m_w - m_new) } else { 0.0 };
            let pv = if s.is_finite() { math::expf(s - m_new) } else { 0.0 };
            l_w = l_w * corr + pv;
            m_w = m_new;

            let mut c = 0usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    let vv = math::read_kv_elem(v_pool, kv_off + d, kv_dtype);
                    acc_reg[c] = acc_reg[c] * corr + pv * vv;
                }
                c += 1;
            }
            idx += 4;
        }

        let sm = smem_f32();
        if lane == 0 {
            *sm.add(wid) = m_w;
            *sm.add(4 + wid) = l_w;
        }
        _syncthreads();

        let mut m_max = f32::NEG_INFINITY;
        let mut w = 0usize;
        while w < 4 {
            let mw = *sm.add(w);
            let lw = *sm.add(4 + w);
            if lw > 0.0 && mw > m_max {
                m_max = mw;
            }
            w += 1;
        }

        if !m_max.is_finite() {
            let mut d = t;
            while d < hd {
                *out.add(q_off + d) = 0.0;
                d += 128;
            }
            return;
        }

        let mut l_tot = 0.0f32;
        let mut w = 0usize;
        while w < 4 {
            let mw = *sm.add(w);
            let lw = *sm.add(4 + w);
            if lw > 0.0 {
                l_tot += lw * math::expf(mw - m_max);
            }
            w += 1;
        }
        let w_scale = if l_w > 0.0 { math::expf(m_w - m_max) } else { 0.0 };
        let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };

        let buf = sm.add(8);
        let mut c = 0usize;
        while c < 8 {
            let d = c * 32 + lane;
            if d < hd {
                *buf.add(wid * 256 + d) = acc_reg[c] * w_scale;
            }
            c += 1;
        }
        _syncthreads();
        let n0 = if hd < 256 { hd } else { 256 };
        let mut d = t;
        while d < n0 {
            let sum = *buf.add(d) + *buf.add(256 + d) + *buf.add(512 + d) + *buf.add(768 + d);
            *out.add(q_off + d) = sum * inv_l;
            d += 128;
        }

        if hd > 256 {
            _syncthreads();
            let mut c = 8usize;
            while c < 16 {
                let d = c * 32 + lane;
                if d < hd {
                    *buf.add(wid * 256 + (d - 256)) = acc_reg[c] * w_scale;
                }
                c += 1;
            }
            _syncthreads();
            let rem = hd - 256;
            let mut d = t;
            while d < rem {
                let sum = *buf.add(d) + *buf.add(256 + d) + *buf.add(512 + d) + *buf.add(768 + d);
                *out.add(q_off + 256 + d) = sum * inv_l;
                d += 128;
            }
        }
    }

    /// GPU-fused `NemoChonk` Gated-DeltaProduct (`GDP`) token recurrence:
    /// fuses per-channel `causal_conv1d + SiLU`, `compute_gdp_decay`, `sigmoid(beta)`, `q`/`k` L2
    /// normalization, and all `num_hh` Householder delta-rule steps into a single device launch!
    ///
    /// - `batched_seqs != 0`: `t_n == B` independent sequences (`1` token each), `grid = (nh_sh * t_n, 1, 1)`,
    ///   `block = (128, 1, 1)` — CTA `g` handles `(seq = g / nh_sh, h = g % nh_sh)`.
    /// - `batched_seqs == 0`: `1` sequence of `t_n` sequential tokens, `grid = (nh_sh, 1, 1)`,
    ///   `block = (128, 1, 1)` — CTA `h` loops `ti = 0..t_n` on device.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gdp_fused_tokens_f32(
        v_out: *mut f32,
        qkvg_all: *const f32,
        ab_all: *const f32,
        conv_w: *const f32,
        conv_b: *const f32,
        a_neg_exp: *const f32,
        dt_bias: *const f32,
        conv_state_ptrs: *const u64,
        delta_state_ptrs: *const u64,
        t_n: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        has_decay_min: u32,
        decay_min: f32,
        batched_seqs: u32,
    ) {
        let nh = nh_sh as usize;
        let tn = t_n as usize;
        let nhh = num_hh as usize;
        if nh == 0 || tn == 0 || nhh == 0 {
            return;
        }
        let g = _block_idx_x() as usize;
        let (seq, h, ti_start, ti_end) = if batched_seqs != 0 {
            if g >= tn * nh {
                return;
            }
            let s_idx = g / nh;
            (s_idx, g % nh, s_idx, s_idx + 1)
        } else {
            if g >= nh {
                return;
            }
            (0usize, g, 0usize, tn)
        };

        let t = _thread_idx_x() as usize;
        let bd = _block_dim_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;
        let hk = head_k as usize;
        let hv = head_v as usize;

        let q_dim = nh * hk;
        let k_dim = nhh * q_dim;
        let v_dim = nhh * nh * hv;
        let gate_dim = nh * hv;
        let conv_dim = q_dim + k_dim + v_dim;
        let total_qkvg = conv_dim + gate_dim;
        let ab_dim = nh + nhh * nh;

        let ks = kernel_size as usize;
        let hist = ks.saturating_sub(1);
        let has_cw = !(conv_w as usize == 0);
        let has_cb = !(conv_b as usize == 0);
        let has_dmin = has_decay_min != 0;

        let conv_state = (*conv_state_ptrs.add(seq)) as *mut f32;
        let delta_state = (*delta_state_ptrs.add(seq)) as *mut f32;
        let a_val = *a_neg_exp.add(h);
        let dt_b = *dt_bias.add(h);
        let s_base = h * hk * hv;
        let q_scale = 1.0 / math::sqrtf(hk as f32);

        let sm = smem_f32();
        let q_sm = sm.add(16);
        let k_sm = q_sm.add(hk);
        let v_sm = k_sm.add(hk);

        let conv_chan = |c: usize, qkvg_row: *const f32| -> f32 {
            let xv = *qkvg_row.add(c);
            if has_cw {
                let mut acc = if has_cb { *conv_b.add(c) } else { 0.0 };
                let mut tap = 0usize;
                while tap < hist {
                    acc += *conv_state.add(tap * conv_dim + c) * *conv_w.add(c * ks + tap);
                    tap += 1;
                }
                acc += xv * *conv_w.add(c * ks + hist);
                let mut s = 0usize;
                while s + 1 < hist {
                    *conv_state.add(s * conv_dim + c) = *conv_state.add((s + 1) * conv_dim + c);
                    s += 1;
                }
                if hist > 0 {
                    *conv_state.add((hist - 1) * conv_dim + c) = xv;
                }
                math::silu_one(acc)
            } else {
                math::silu_one(xv)
            }
        };

        let mut ti = ti_start;
        while ti < ti_end {
            let qkvg_row = qkvg_all.add(ti * total_qkvg);
            let ab_row = ab_all.add(ti * ab_dim);

            // 1. Convolve & L2-normalize head `h`'s `q` channels (`q_hat = q * (1/sqrt(hk)) / max(||q||, 1e-6)`).
            let mut qs = 0.0f32;
            let mut i = t;
            while i < hk {
                let qv = conv_chan(h * hk + i, qkvg_row);
                *q_sm.add(i) = qv;
                qs += qv * qv;
                i += bd;
            }
            let q_wsum = warp_sum_f32(qs);
            if lane == 0 {
                *sm.add(wid) = q_wsum;
            }
            _syncthreads();
            if t == 0 {
                let qt = *sm.add(0) + *sm.add(1) + *sm.add(2) + *sm.add(3);
                let qn = math::sqrtf(qt);
                *sm.add(8) = q_scale / (if qn > 1e-6 { qn } else { 1e-6 });
                *sm.add(10) = math::compute_gdp_decay(a_val, *ab_row.add(h), dt_b, has_dmin, decay_min);
            }
            _syncthreads();
            let q_inv = *sm.add(8);
            let alpha_0 = *sm.add(10);
            let mut i = t;
            while i < hk {
                *q_sm.add(i) *= q_inv;
                i += bd;
            }
            _syncthreads();

            // 2. Execute all `num_hh` Householder delta-rule steps on `delta_state[h, :, :]`.
            let mut r = 0usize;
            while r < nhh {
                let k_chan0 = q_dim + (r * nh + h) * hk;
                let mut ks_sum = 0.0f32;
                let mut i = t;
                while i < hk {
                    let kv = conv_chan(k_chan0 + i, qkvg_row);
                    *k_sm.add(i) = kv;
                    ks_sum += kv * kv;
                    i += bd;
                }
                let v_chan0 = q_dim + k_dim + (r * nh + h) * hv;
                let mut j = t;
                while j < hv {
                    *v_sm.add(j) = conv_chan(v_chan0 + j, qkvg_row);
                    j += bd;
                }
                let k_wsum = warp_sum_f32(ks_sum);
                if lane == 0 {
                    *sm.add(4 + wid) = k_wsum;
                }
                _syncthreads();
                if t == 0 {
                    let kt = *sm.add(4) + *sm.add(5) + *sm.add(6) + *sm.add(7);
                    let kn = math::sqrtf(kt);
                    *sm.add(9) = 1.0 / (if kn > 1e-6 { kn } else { 1e-6 });
                    *sm.add(11) = math::sigmoid_one(*ab_row.add(nh + r * nh + h));
                }
                _syncthreads();
                let k_inv = *sm.add(9);
                let beta_r = *sm.add(11);
                let mut i = t;
                while i < hk {
                    *k_sm.add(i) *= k_inv;
                    i += bd;
                }
                _syncthreads();

                let is_last = r + 1 == nhh;
                let mut j = t;
                while j < hv {
                    let mut pred = 0.0f32;
                    let mut ii = 0usize;
                    while ii < hk {
                        let idx = s_base + ii * hv + j;
                        let sv = if r == 0 { *delta_state.add(idx) * alpha_0 } else { *delta_state.add(idx) };
                        pred += sv * *k_sm.add(ii);
                        ii += 1;
                    }
                    let delta = beta_r * (*v_sm.add(j) - pred);
                    let mut o = 0.0f32;
                    let mut ii2 = 0usize;
                    while ii2 < hk {
                        let idx = s_base + ii2 * hv + j;
                        let base_sv = if r == 0 { *delta_state.add(idx) * alpha_0 } else { *delta_state.add(idx) };
                        let sv = base_sv + *k_sm.add(ii2) * delta;
                        *delta_state.add(idx) = sv;
                        if is_last {
                            o += sv * *q_sm.add(ii2);
                        }
                        ii2 += 1;
                    }
                    if is_last {
                        *v_out.add(ti * gate_dim + h * hv + j) = o;
                    }
                    j += bd;
                }
                _syncthreads();
                r += 1;
            }

            ti += 1;
        }
    }

    /// Token-parallel `GDP` prologue (`TLLM_GDP_PAR`): supports BOTH single-sequence (`batched_seqs == 0`,
    /// `t_n` sequential tokens) AND multi-sequence batched decode (`batched_seqs != 0`, `t_n` independent
    /// sequences of 1 token each).
    /// Launch: `grid = (nh_sh, t_n, 1)`, `block = (128, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gdp_prep_tokens_f32(
        conv_out: *mut f32,
        ab_out: *mut f32,
        qkvg_all: *const f32,
        ab_all: *const f32,
        conv_w: *const f32,
        conv_b: *const f32,
        a_neg_exp: *const f32,
        dt_bias: *const f32,
        conv_state_ptrs: *const u64,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        kernel_size: u32,
        has_decay_min: u32,
        decay_min: f32,
        batched_seqs: u32,
    ) {
        let nh = nh_sh as usize;
        let nhh = num_hh as usize;
        let h = _block_idx_x() as usize;
        let ti = _block_idx_y() as usize;
        if h >= nh {
            return;
        }
        let t = _thread_idx_x() as usize;
        let bd = _block_dim_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;
        let hk = head_k as usize;
        let hv = head_v as usize;
        let q_dim = nh * hk;
        let k_dim = nhh * q_dim;
        let v_dim = nhh * nh * hv;
        let gate_dim = nh * hv;
        let conv_dim = q_dim + k_dim + v_dim;
        let total_qkvg = conv_dim + gate_dim;
        let ab_dim = nh + nhh * nh;
        let ks = kernel_size as usize;
        let hist = ks.saturating_sub(1);
        let has_cw = !(conv_w as usize == 0);
        let has_cb = !(conv_b as usize == 0);
        let conv_state =
            if batched_seqs != 0 { (*conv_state_ptrs.add(ti)) as *const f32 } else { (*conv_state_ptrs) as *const f32 };
        let q_scale = 1.0 / math::sqrtf(hk as f32);
        let sm = smem_f32();

        let conv_chan = |c: usize| -> f32 {
            let xv = *qkvg_all.add(ti * total_qkvg + c);
            if has_cw {
                let mut acc = if has_cb { *conv_b.add(c) } else { 0.0 };
                let mut tap = 0usize;
                while tap < hist {
                    let hvv = if batched_seqs != 0 {
                        *conv_state.add(tap * conv_dim + c)
                    } else {
                        let p = ti + tap;
                        if p < hist {
                            *conv_state.add(p * conv_dim + c)
                        } else {
                            *qkvg_all.add((p - hist) * total_qkvg + c)
                        }
                    };
                    acc += hvv * *conv_w.add(c * ks + tap);
                    tap += 1;
                }
                acc += xv * *conv_w.add(c * ks + hist);
                math::silu_one(acc)
            } else {
                math::silu_one(xv)
            }
        };

        let out_row = conv_out.add(ti * conv_dim);
        let ab_row = ab_all.add(ti * ab_dim);
        let ab_o = ab_out.add(ti * ab_dim);

        // q: convolve, L2-normalize (same 4-warp reduction order as `gdp_fused_tokens_f32`).
        let mut qs = 0.0f32;
        let mut i = t;
        while i < hk {
            let qv = conv_chan(h * hk + i);
            *out_row.add(h * hk + i) = qv;
            qs += qv * qv;
            i += bd;
        }
        let q_wsum = warp_sum_f32(qs);
        if lane == 0 {
            *sm.add(wid) = q_wsum;
        }
        _syncthreads();
        let qt = *sm.add(0) + *sm.add(1) + *sm.add(2) + *sm.add(3);
        let qn = math::sqrtf(qt);
        let q_inv = q_scale / (if qn > 1e-6 { qn } else { 1e-6 });
        let mut i = t;
        while i < hk {
            *out_row.add(h * hk + i) *= q_inv;
            i += bd;
        }
        if t == 0 {
            *ab_o.add(h) = math::compute_gdp_decay(
                *a_neg_exp.add(h),
                *ab_row.add(h),
                *dt_bias.add(h),
                has_decay_min != 0,
                decay_min,
            );
        }

        let mut r = 0usize;
        while r < nhh {
            let k_chan0 = q_dim + (r * nh + h) * hk;
            let mut ks_sum = 0.0f32;
            let mut i = t;
            while i < hk {
                let kv = conv_chan(k_chan0 + i);
                *out_row.add(k_chan0 + i) = kv;
                ks_sum += kv * kv;
                i += bd;
            }
            let v_chan0 = q_dim + k_dim + (r * nh + h) * hv;
            let mut j = t;
            while j < hv {
                *out_row.add(v_chan0 + j) = conv_chan(v_chan0 + j);
                j += bd;
            }
            let k_wsum = warp_sum_f32(ks_sum);
            if lane == 0 {
                *sm.add(4 + wid) = k_wsum;
            }
            _syncthreads();
            let kt = *sm.add(4) + *sm.add(5) + *sm.add(6) + *sm.add(7);
            let kn = math::sqrtf(kt);
            let k_inv = 1.0 / (if kn > 1e-6 { kn } else { 1e-6 });
            let mut i = t;
            while i < hk {
                *out_row.add(k_chan0 + i) *= k_inv;
                i += bd;
            }
            if t == 0 {
                *ab_o.add(nh + r * nh + h) = math::sigmoid_one(*ab_row.add(nh + r * nh + h));
            }
            _syncthreads();
            r += 1;
        }
    }

    /// Advance `conv_state` past `t_n` sequential tokens (`batched_seqs == 0`, with optional
    /// per-step checkpoint `save_conv_base[step * hist * conv_dim]` for zero-replay MTP truncation)
    /// OR 1 token across `t_n` independent sequences (`batched_seqs != 0`, `grid.y = t_n`).
    /// Launch `grid = (ceil(conv_dim / 256), if batched_seqs != 0 { t_n } else { 1 }, 1)`, `block = 256`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gdp_conv_state_commit_f32(
        conv_state_ptrs: *const u64,
        save_conv_base: *mut f32,
        qkvg_all: *const f32,
        t_n: u32,
        conv_dim: u32,
        total_qkvg: u32,
        kernel_size: u32,
        batched_seqs: u32,
    ) {
        let c = gid() as usize;
        if c >= conv_dim as usize {
            return;
        }
        let cd = conv_dim as usize;
        let tq = total_qkvg as usize;
        let hist = (kernel_size as usize).saturating_sub(1);
        if hist == 0 {
            return;
        }
        if batched_seqs != 0 {
            let seq = _block_idx_y() as usize;
            if seq >= t_n as usize {
                return;
            }
            let conv_state = (*conv_state_ptrs.add(seq)) as *mut f32;
            let mut nv = [0.0f32; 8];
            dec_unroll8!(tap, hist, {
                nv[tap] =
                    if tap + 1 < hist { *conv_state.add((tap + 1) * cd + c) } else { *qkvg_all.add(seq * tq + c) };
            });
            dec_unroll8!(tap, hist, {
                *conv_state.add(tap * cd + c) = nv[tap];
            });
            return;
        }
        let tn = t_n as usize;
        let conv_state = (*conv_state_ptrs) as *mut f32;
        if !save_conv_base.is_null() {
            let mut step = 0usize;
            while step < tn {
                let n_cons = step + 1;
                let dst = save_conv_base.add(step * hist * cd);
                dec_unroll8!(tap, hist, {
                    let p = n_cons + tap;
                    let v = if p < hist { *conv_state.add(p * cd + c) } else { *qkvg_all.add((p - hist) * tq + c) };
                    *dst.add(tap * cd + c) = v;
                });
                step += 1;
            }
        }
        let mut nv = [0.0f32; 8];
        dec_unroll8!(tap, hist, {
            let p = tn + tap;
            nv[tap] = if p < hist { *conv_state.add(p * cd + c) } else { *qkvg_all.add((p - hist) * tq + c) };
        });
        dec_unroll8!(tap, hist, {
            *conv_state.add(tap * cd + c) = nv[tap];
        });
    }

    /// Column-parallel register-resident `GDP` delta-rule scan over `t_n` sequential tokens of ONE
    /// sequence (`batched_seqs == 0`, with optional per-token checkpoint `save_delta_base` for
    /// zero-replay MTP verify!) OR `t_n` independent sequences (`batched_seqs != 0`).
    /// Launch: `grid = (if batched_seqs != 0 { nh_sh * t_n } else { nh_sh }, ceil(head_v / 4), 1)`,
    /// `block = (128, 1, 1)`; `num_hh <= 4`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gdp_scan_cols_f32(
        v_out: *mut f32,
        save_delta_base: *mut f32,
        conv_out: *const f32,
        ab_out: *const f32,
        delta_state_ptrs: *const u64,
        t_n: u32,
        nh_sh: u32,
        num_hh: u32,
        head_k: u32,
        head_v: u32,
        batched_seqs: u32,
    ) {
        let nh = nh_sh as usize;
        let nhh = num_hh as usize;
        let tn = t_n as usize;
        let g = _block_idx_x() as usize;
        let t = _thread_idx_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;
        let hk = head_k as usize;
        let hv = head_v as usize;
        let j = _block_idx_y() as usize * 4 + wid;
        let (seq, h, ti_start, ti_end) = if batched_seqs != 0 {
            if g >= tn * nh || j >= hv {
                return;
            }
            let s_idx = g / nh;
            (s_idx, g % nh, s_idx, s_idx + 1)
        } else {
            if g >= nh || j >= hv {
                return;
            }
            (0usize, g, 0usize, tn)
        };
        let nc = hk >> 5;
        let q_dim = nh * hk;
        let k_dim = nhh * q_dim;
        let conv_dim = q_dim + k_dim + nhh * nh * hv;
        let gate_dim = nh * hv;
        let ab_dim = nh + nhh * nh;
        let delta_state = (*delta_state_ptrs.add(seq)) as *mut f32;
        let s_base = h * hk * hv;
        let state_elems = nh * hk * hv;

        let mut s = [0.0f32; 4];
        dec_unroll4!(c, nc, {
            s[c] = *delta_state.add(s_base + (c * 32 + lane) * hv + j);
        });

        let mut ti = ti_start;
        while ti < ti_end {
            let row = conv_out.add(ti * conv_dim);
            let ab = ab_out.add(ti * ab_dim);
            let alpha = *ab.add(h);
            let mut qv = [0.0f32; 4];
            dec_unroll4!(c, nc, {
                qv[c] = *row.add(h * hk + c * 32 + lane);
            });
            let mut kv = [[0.0f32; 4]; 4];
            let mut vv = [0.0f32; 4];
            let mut bv = [0.0f32; 4];
            dec_unroll4!(r, nhh, {
                let k_chan0 = q_dim + (r * nh + h) * hk;
                dec_unroll4!(c, nc, {
                    kv[r][c] = *row.add(k_chan0 + c * 32 + lane);
                });
                vv[r] = *row.add(q_dim + k_dim + (r * nh + h) * hv + j);
                bv[r] = *ab.add(nh + r * nh + h);
            });

            dec_unroll4!(r, nhh, {
                if r == 0 {
                    dec_unroll4!(c, nc, {
                        s[c] *= alpha;
                    });
                }
                let mut p = 0.0f32;
                dec_unroll4!(c, nc, {
                    p += s[c] * kv[r][c];
                });
                let pred = warp_sum_f32(p);
                let delta = bv[r] * (vv[r] - pred);
                dec_unroll4!(c, nc, {
                    s[c] += kv[r][c] * delta;
                });
            });
            let mut o = 0.0f32;
            dec_unroll4!(c, nc, {
                o += s[c] * qv[c];
            });
            let o = warp_sum_f32(o);
            if lane == 0 {
                *v_out.add(ti * gate_dim + h * hv + j) = o;
            }
            if batched_seqs == 0 && !save_delta_base.is_null() {
                let snap = save_delta_base.add(ti * state_elems + s_base);
                dec_unroll4!(c, nc, {
                    *snap.add((c * 32 + lane) * hv + j) = s[c];
                });
            }
            ti += 1;
        }

        dec_unroll4!(c, nc, {
            *delta_state.add(s_base + (c * 32 + lane) * hv + j) = s[c];
        });
    }

    /// Static shared scratch for the DSA row kernels (`17 KiB`: two `64 x 33` f32 tiles).
    /// Call at most once per kernel (the asm declares the `.shared` symbol).
    #[inline(always)]
    unsafe fn smem_dsa_f32() -> *mut f32 {
        let p: u64;
        core::arch::asm!(
            ".shared .align 16 .b8 tllm_dsa_smem[16896];",
            "cvta.shared.u64 {0}, tllm_dsa_smem;",
            out(reg64) p,
        );
        p as *mut f32
    }

    /// Row-batched causal Lightning Indexer scorer (`TLLM_DSA_BATCHED`): an fp32 SIMT GEMM tile of
    /// `16 query rows x idx_heads (any; 4 per pass)` against `64` `FP8_E4M3` paged indexer keys, `idx_dim` in
    /// chunks of 32 staged through shared memory; thread `(tr, tk)` owns row `tr` x all heads x keys
    /// `tk + 16 i`, so the ReLU-weighted head sum is thread-local:
    /// `scores[r * s_stride + j] = sum_ih (w[row, ih] * w_scale) * max(0, q[row, ih] . k[j])`
    /// for `j < len_base + r` only (row `r` is local; global row `row_off + r` indexes `q_all`/`w_vec`).
    /// Launch: `grid = (ceil(max_len / 64), ceil(n_rows / 16), 1)`, `block = (256, 1, 1)`;
    /// `idx_dim % 32 == 0`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_index_score_rows_fp8_f32(
        scores: *mut f32,
        q_all: *const f32,
        w_vec: *const f32,
        idx_pool: *const u8,
        block_table: *const u32,
        n_rows: u32,
        s_stride: u32,
        len_base: u32,
        row_off: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
    ) {
        dsa_index_score_rows_core(
            scores,
            q_all,
            w_vec,
            idx_pool,
            block_table,
            n_rows,
            s_stride,
            len_base,
            row_off,
            block_size,
            idx_heads,
            idx_dim,
            w_scale,
        );
    }

    /// Body of [`dsa_index_score_rows_fp8_f32`] (also behind the CUDA-graph variant that reads
    /// `len_base` from device memory, `nc_dsa_score_rows_dev_fp8_f32`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dsa_index_score_rows_core(
        scores: *mut f32,
        q_all: *const f32,
        w_vec: *const f32,
        idx_pool: *const u8,
        block_table: *const u32,
        n_rows: u32,
        s_stride: u32,
        len_base: u32,
        row_off: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
    ) {
        let t = _thread_idx_x() as usize;
        let tr = t >> 4;
        let tk = t & 15;
        let nr = n_rows as usize;
        let row0 = _block_idx_y() as usize * 16;
        let key0 = _block_idx_x() as usize * 64;
        if row0 >= nr {
            return;
        }
        let last_row = if row0 + 15 < nr { row0 + 15 } else { nr - 1 };
        let max_len = len_base as usize + last_row;
        if key0 >= max_len {
            return;
        }
        let ih_n = idx_heads as usize;
        let id_n = idx_dim as usize;
        let q_tot = ih_n * id_n;
        let bs = block_size as usize;
        let sm = smem_dsa_f32();
        let q_s = sm; // [64][33]: (row * 4 + head) x d
        let k_s = sm.add(64 * 33); // [64][33]: key x d

        // Loader assignment: 4 threads x 8 contiguous elements per tile row.
        let ld_m = t >> 2;
        let ld_p = (t & 3) * 8;
        let ld_row = row0 + (ld_m >> 2);
        let ld_h = ld_m & 3;
        let ld_key = key0 + ld_m;
        let k_ok = ld_key < max_len;
        let k_src = if k_ok {
            let phys = *block_table.add(ld_key / bs) as usize;
            idx_pool.add((phys * bs + ld_key % bs) * id_n + ld_p)
        } else {
            idx_pool
        };

        // Heads are processed in groups of 4 (any `idx_heads`); per-head ReLU'd scores are
        // weighted and summed into `tot` across groups.
        let row = row0 + tr;
        let mut tot = [0.0f32; 4];
        let mut hg = 0usize;
        while hg < ih_n {
            let q_ok = ld_row < nr && hg + ld_h < ih_n;
            let q_src = q_all.add((row_off as usize + ld_row) * q_tot + (hg + ld_h) * id_n + ld_p);
            let mut acc = [[0.0f32; 4]; 4];
            let mut d0 = 0usize;
            while d0 < id_n {
                dec_unroll8!(e, 8, {
                    *q_s.add(ld_m * 33 + ld_p + e) = if q_ok { *q_src.add(d0 + e) } else { 0.0 };
                });
                if k_ok {
                    let w8 = *(k_src.add(d0) as *const u64);
                    dec_unroll8!(e, 8, {
                        *k_s.add(ld_m * 33 + ld_p + e) = math::e4m3_to_f32(((w8 >> (8 * e)) & 0xff) as u8);
                    });
                } else {
                    dec_unroll8!(e, 8, {
                        *k_s.add(ld_m * 33 + ld_p + e) = 0.0;
                    });
                }
                _syncthreads();
                let mut d = 0usize;
                while d < 32 {
                    let mut qv = [0.0f32; 4];
                    let mut kv = [0.0f32; 4];
                    dec_unroll4!(h, 4, {
                        qv[h] = *q_s.add((tr * 4 + h) * 33 + d);
                    });
                    dec_unroll4!(i, 4, {
                        kv[i] = *k_s.add((tk + 16 * i) * 33 + d);
                    });
                    dec_unroll4!(h, 4, {
                        dec_unroll4!(i, 4, {
                            acc[h][i] += qv[h] * kv[i];
                        });
                    });
                    d += 1;
                }
                _syncthreads();
                d0 += 32;
            }
            if row < nr {
                dec_unroll4!(h, 4, {
                    if hg + h < ih_n {
                        let wv = *w_vec.add((row_off as usize + row) * ih_n + hg + h) * w_scale;
                        dec_unroll4!(i, 4, {
                            if acc[h][i] > 0.0 {
                                tot[i] += wv * acc[h][i];
                            }
                        });
                    }
                });
            }
            hg += 4;
        }

        if row >= nr {
            return;
        }
        let len_r = len_base as usize + row;
        let out_row = scores.add(row * s_stride as usize);
        dec_unroll4!(i, 4, {
            let key = key0 + tk + 16 * i;
            if key < len_r {
                *out_row.add(key) = tot[i];
            }
        });
    }

    /// Row-batched DSA sparse MQA/GQA PagedAttention (`TLLM_DSA_BATCHED`): CTA
    /// `(r, split, head_group)` attends local row `r` (global `row_off + r`) over its slice of the
    /// `n_sel` selected positions `sel[(row_off + r) * sel_stride ..]`. Each of the 4 warps owns 4
    /// query heads of ONE kv head (lane `l` holds dims `l * hd/32 ..`), so every selected K/V row
    /// is read once per CTA for 16 heads, with 4 independent warp reductions per key.
    /// `n_splits == 1`: writes `out[(row_off + r), h, :]` directly; else writes flash-decoding
    /// partials (`part_ml[(r * n_splits + split) * nqh + h] = (m, l)`, `part_acc[.. * hd]`) for
    /// [`paged_attn_dsa_sparse_reduce_f32`].
    /// Launch: `grid = (n_rows, n_splits, n_kv_heads * ceil((nqh / n_kv_heads) / 16))`,
    /// `block = (128, 1, 1)`; `hd % 32 == 0`, `hd <= 256`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_dsa_sparse_rows_f32(
        out: *mut f32,
        part_ml: *mut f32,
        part_acc: *mut f32,
        q: *const f32,
        k_pool: *const u8,
        v_pool: *const u8,
        block_table: *const u32,
        sel: *const u32,
        sel_stride: u32,
        n_sel: u32,
        row_off: u32,
        block_size: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        softcap: f32,
        kv_dtype: u32,
        n_splits: u32,
        bt_stride: u32,
        lens: *const u32,
    ) {
        let r = _block_idx_x() as usize;
        let sp = _block_idx_y() as usize;
        let z = _block_idx_z() as usize;
        let t = _thread_idx_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;
        let nqh = n_q_heads as usize;
        let nkvh = n_kv_heads as usize;
        let g = nqh / nkvh;
        let hg_per_kv = g.div_ceil(16);
        let kv_h = z / hg_per_kv;
        let h_loc0 = (z % hg_per_kv) * 16 + wid * 4;
        if h_loc0 >= g {
            return;
        }
        let hd = head_dim as usize;
        let epl = hd >> 5;
        let bs = block_size as usize;
        let row = row_off as usize + r;
        let kv_stride = nkvh * hd;
        let kv_base = kv_h * hd + lane * epl;
        let h0 = kv_h * g + h_loc0;
        let mut nh = g - h_loc0;
        if nh > 4 {
            nh = 4;
        }

        let mut q_reg = [[0.0f32; 8]; 4];
        dec_unroll4!(i, nh, {
            let qp = q.add((row * nqh + h0 + i) * hd + lane * epl);
            dec_unroll8!(e, epl, {
                q_reg[i][e] = *qp.add(e);
            });
        });

        // Per-row selection length (`min(n_sel, lens[r])`) and block table (batched decode).
        let n_s = if lens as usize == 0 {
            n_sel as usize
        } else {
            let lr = *lens.add(row) as usize;
            if lr < n_sel as usize {
                lr
            } else {
                n_sel as usize
            }
        };
        let block_table = block_table.add(row * bt_stride as usize);
        let per = (n_sel as usize).div_ceil(n_splits as usize);
        let k_lo = sp * per;
        let k_hi = if k_lo + per < n_s { k_lo + per } else { n_s };
        let sel_row = sel.add(row * sel_stride as usize);

        let mut m_r = [f32::NEG_INFINITY; 4];
        let mut l_r = [0.0f32; 4];
        let mut acc = [[0.0f32; 8]; 4];
        let fp8_vec = kv_dtype == 2 && epl == 8;

        let mut idx = k_lo;
        while idx < k_hi {
            let j = *sel_row.add(idx) as usize;
            let phys = *block_table.add(j / bs) as usize;
            let off = (phys * bs + j % bs) * kv_stride + kv_base;
            let mut kf = [0.0f32; 8];
            let mut vf = [0.0f32; 8];
            if fp8_vec {
                let kw = *(k_pool.add(off) as *const u64);
                let vw = *(v_pool.add(off) as *const u64);
                dec_unroll8!(e, 8, {
                    kf[e] = math::e4m3_to_f32(((kw >> (8 * e)) & 0xff) as u8);
                    vf[e] = math::e4m3_to_f32(((vw >> (8 * e)) & 0xff) as u8);
                });
            } else {
                dec_unroll8!(e, epl, {
                    kf[e] = math::read_kv_elem(k_pool, off + e, kv_dtype);
                    vf[e] = math::read_kv_elem(v_pool, off + e, kv_dtype);
                });
            }
            let mut part = [0.0f32; 4];
            dec_unroll4!(i, nh, {
                dec_unroll8!(e, epl, {
                    part[i] += q_reg[i][e] * kf[e];
                });
            });
            dec_unroll4!(i, nh, {
                let dot = warp_sum_f32(part[i]);
                let raw = dot * scale;
                let s = if softcap > 0.0 { math::softcap_one(raw, softcap) } else { raw };
                let m_new = if s > m_r[i] { s } else { m_r[i] };
                let corr = if l_r[i] > 0.0 { math::expf(m_r[i] - m_new) } else { 0.0 };
                let pv = if s.is_finite() { math::expf(s - m_new) } else { 0.0 };
                l_r[i] = l_r[i] * corr + pv;
                m_r[i] = m_new;
                dec_unroll8!(e, epl, {
                    acc[i][e] = acc[i][e] * corr + pv * vf[e];
                });
            });
            idx += 1;
        }

        if n_splits == 1 {
            dec_unroll4!(i, nh, {
                let inv = if l_r[i] > 0.0 { 1.0 / l_r[i] } else { 0.0 };
                let op = out.add((row * nqh + h0 + i) * hd + lane * epl);
                dec_unroll8!(e, epl, {
                    *op.add(e) = acc[i][e] * inv;
                });
            });
        } else {
            dec_unroll4!(i, nh, {
                let pi = (r * n_splits as usize + sp) * nqh + h0 + i;
                if lane == 0 {
                    *part_ml.add(pi * 2) = m_r[i];
                    *part_ml.add(pi * 2 + 1) = l_r[i];
                }
                let ap = part_acc.add(pi * hd + lane * epl);
                dec_unroll8!(e, epl, {
                    *ap.add(e) = acc[i][e];
                });
            });
        }
    }

    /// Merge the `n_splits` flash-decoding partials of [`paged_attn_dsa_sparse_rows_f32`].
    /// Launch: `grid = (n_rows, n_q_heads, 1)`, `block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn paged_attn_dsa_sparse_reduce_f32(
        out: *mut f32,
        part_ml: *const f32,
        part_acc: *const f32,
        row_off: u32,
        n_q_heads: u32,
        head_dim: u32,
        n_splits: u32,
    ) {
        let r = _block_idx_x() as usize;
        let h = _block_idx_y() as usize;
        let nqh = n_q_heads as usize;
        let hd = head_dim as usize;
        let ns = n_splits as usize;
        let mut m_max = f32::NEG_INFINITY;
        let mut sp = 0usize;
        while sp < ns {
            let pi = (r * ns + sp) * nqh + h;
            let mw = *part_ml.add(pi * 2);
            if *part_ml.add(pi * 2 + 1) > 0.0 && mw > m_max {
                m_max = mw;
            }
            sp += 1;
        }
        let op = out.add(((row_off as usize + r) * nqh + h) * hd);
        let mut d = _thread_idx_x() as usize;
        while d < hd {
            let mut l_tot = 0.0f32;
            let mut o = 0.0f32;
            if m_max.is_finite() {
                let mut sp = 0usize;
                while sp < ns {
                    let pi = (r * ns + sp) * nqh + h;
                    let lw = *part_ml.add(pi * 2 + 1);
                    if lw > 0.0 {
                        let wgt = math::expf(*part_ml.add(pi * 2) - m_max);
                        l_tot += lw * wgt;
                        o += *part_acc.add(pi * hd + d) * wgt;
                    }
                    sp += 1;
                }
            }
            *op.add(d) = if l_tot > 0.0 { o / l_tot } else { 0.0 };
            d += 256;
        }
    }

    /// Multi-head ReLU-weighted `FP8_E4M3` DSA Lightning Indexer scorer:
    /// `scores[j] = sum_{ih=0..idx_heads} w_vec[ih] * max(0.0, dot(q_all[ih], k_idx[j])) * w_scale`
    /// (with optional `pin_tail > 0` pinning attention sink `0` and `seq_len - pin_tail .. seq_len`
    /// to `f32::INFINITY`).
    /// Launch: `block = (128, 1, 1)` (4 warps = 4 tokens/CTA), `grid = (ceil(seq_len / 4), 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_index_multihead_score_fp8_f32(
        scores: *mut f32,
        q_all: *const f32,
        w_vec: *const f32,
        idx_pool: *const u8,
        block_table: *const u32,
        seq_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
        pin_tail: u32,
        row_idx: u32,
    ) {
        let q_tot = (idx_heads * idx_dim) as usize;
        dsa_mh_score_core(
            scores,
            q_all.add((row_idx as usize) * q_tot),
            w_vec.add((row_idx as usize) * idx_heads as usize),
            idx_pool,
            block_table,
            seq_len,
            block_size,
            idx_heads,
            idx_dim,
            w_scale,
            pin_tail,
        );
    }

    /// Multi-sequence [`dsa_index_multihead_score_fp8_f32`] (`TLLM_DSA_BATCHED` batched decode):
    /// grid row `b = blockIdx.y` scores its own `seq_lens[b]` keys through block table
    /// `block_table + b * bt_stride` into `scores[b * s_stride ..]` (rows with
    /// `seq_lens[b] <= min_len` are skipped). Launch: `grid = (ceil(max_len / 4), n_seqs, 1)`,
    /// `block = (128, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_index_score_seqs_fp8_f32(
        scores: *mut f32,
        q_all: *const f32,
        w_vec: *const f32,
        idx_pool: *const u8,
        block_table: *const u32,
        seq_lens: *const u32,
        bt_stride: u32,
        s_stride: u32,
        min_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
    ) {
        let b = _block_idx_y() as usize;
        let len = *seq_lens.add(b);
        if len <= min_len || _block_idx_x() as u32 * 4 >= len {
            return;
        }
        let q_tot = (idx_heads * idx_dim) as usize;
        dsa_mh_score_core(
            scores.add(b * s_stride as usize),
            q_all.add(b * q_tot),
            w_vec.add(b * idx_heads as usize),
            idx_pool,
            block_table.add(b * bt_stride as usize),
            len,
            block_size,
            idx_heads,
            idx_dim,
            w_scale,
            0,
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dsa_mh_score_core(
        scores: *mut f32,
        q_src: *const f32,
        w_src: *const f32,
        idx_pool: *const u8,
        block_table: *const u32,
        seq_len: u32,
        block_size: u32,
        idx_heads: u32,
        idx_dim: u32,
        w_scale: f32,
        pin_tail: u32,
    ) {
        let t = _thread_idx_x() as usize;
        let wid = t >> 5;
        let lane = t & 31;
        let ih_n = idx_heads as usize;
        let id_n = idx_dim as usize;
        let q_tot = ih_n * id_n;

        let q_sm = smem_f32();
        if q_tot <= 2048 {
            let mut i = t;
            while i < q_tot {
                *q_sm.add(i) = *q_src.add(i);
                i += 128;
            }
        }
        _syncthreads();

        let j = _block_idx_x() as u32 * 4 + (wid as u32);
        if j >= seq_len {
            return;
        }
        if pin_tail > 0 && (j == 0 || j + pin_tail >= seq_len) {
            if lane == 0 {
                *scores.add(j as usize) = f32::INFINITY;
            }
            return;
        }

        let phys_blk = *block_table.add((j / block_size) as usize) as usize;
        let blk_off = (j % block_size) as usize;
        let k_base = (phys_blk * (block_size as usize) + blk_off) * id_n;

        let mut tot = 0.0f32;
        if id_n <= 256 && ih_n <= 16 && q_tot <= 2048 {
            let mut k_reg = [0.0f32; 8];
            dec_unroll8!(c, 8, {
                let d = c * 32 + lane;
                if d < id_n {
                    k_reg[c] = math::e4m3_to_f32(*idx_pool.add(k_base + d));
                }
            });
            let mut ih = 0usize;
            while ih < ih_n {
                let wv = *w_src.add(ih) * w_scale;
                let q_row = q_sm.add(ih * id_n);
                let mut partial = 0.0f32;
                dec_unroll8!(c, 8, {
                    let d = c * 32 + lane;
                    if d < id_n {
                        partial += *q_row.add(d) * k_reg[c];
                    }
                });
                let dot = warp_sum_f32(partial);
                if dot > 0.0 {
                    tot += wv * dot;
                }
                ih += 1;
            }
        } else {
            let mut ih = 0usize;
            while ih < ih_n {
                let q_row = if q_tot <= 2048 { q_sm.add(ih * id_n) } else { q_src.add(ih * id_n) };
                let wv = *w_src.add(ih) * w_scale;
                let mut partial = 0.0f32;
                let mut d = lane;
                while d < id_n {
                    partial += *q_row.add(d) * math::e4m3_to_f32(*idx_pool.add(k_base + d));
                    d += 32;
                }
                let dot = warp_sum_f32(partial);
                if dot > 0.0 {
                    tot += wv * dot;
                }
                ih += 1;
            }
        }

        if lane == 0 {
            *scores.add(j as usize) = tot;
        }
    }

    /// Exact on-GPU DSA Top-K selector producing **sorted ascending** `u32` token indices:
    /// bisects the exact `k`-th threshold `tau` over `[min_ord, max_ord]` in `<= 32` `u32`
    /// ordered-float bit steps, then compacts `ord > tau` + first `k - cnt_gt` ties `ord == tau`
    /// in natural ascending index order `0..seq_len` with zero temporary global buffers.
    /// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_topk_select_u32(
        out_indices: *mut u32,
        scores: *const f32,
        seq_len: u32,
        topk: u32,
    ) {
        dsa_topk_select_core(out_indices, scores, seq_len, topk);
    }

    /// Row-batched [`dsa_topk_select_u32`] (`TLLM_DSA_BATCHED`): CTA `r` selects the top `topk` of
    /// causal row `scores[r * s_stride .. + len]` (`len = lens[r]` if `lens` is non-null, else
    /// `len_base + r`; local row `r`, global row `row_off + r`)
    /// into `out_indices[(row_off + r) * out_stride ..]` with the exact same algorithm.
    /// Launch: `grid = (n_rows, 1, 1)`, `block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn dsa_topk_select_rows_u32(
        out_indices: *mut u32,
        scores: *const f32,
        s_stride: u32,
        len_base: u32,
        topk: u32,
        out_stride: u32,
        row_off: u32,
        lens: *const u32,
    ) {
        let r = _block_idx_x() as u32;
        let len = if lens as usize == 0 { len_base + r } else { *lens.add(r as usize) };
        dsa_topk_select_core(
            out_indices.add(((row_off + r) as usize) * out_stride as usize),
            scores.add((r as usize) * s_stride as usize),
            len,
            topk,
        );
    }

    #[inline(always)]
    unsafe fn dsa_topk_select_core(out_indices: *mut u32, scores: *const f32, seq_len: u32, topk: u32) {
        let n = seq_len as usize;
        if n == 0 || topk == 0 {
            return;
        }
        let t = _thread_idx_x() as usize;
        let bd = 256usize;
        if seq_len <= topk {
            let mut j = t;
            while j < n {
                *out_indices.add(j) = j as u32;
                j += bd;
            }
            return;
        }

        let wid = t >> 5;
        let lane = t & 31;
        let k = topk;

        let sm_u32 = smem_f32() as *mut u32;
        let sm_min = sm_u32; // [8]
        let sm_max = sm_u32.add(8); // [8]
        let sm_cnt = sm_u32.add(16); // [8]
        let sm_state = sm_u32.add(24); // [8]: [lo, hi, 0, done, write_pos, eq_rem]
        let sm_eq = sm_u32.add(32); // [256]
        let sm_take = sm_u32.add(288); // [256]

        // 1-3. Exact `k`-th largest ordered key `tau` by a 4-pass MSB-first 8-bit radix select
        // (256-bin shared histograms), leaving the tie quota `eq_rem = k - |{ord > tau}|`.
        let hist = sm_u32.add(544); // [256]
        if t == 0 {
            *sm_state.add(0) = 0;
            *sm_state.add(1) = k;
        }
        let mut pass = 0u32;
        while pass < 4 {
            let shift = 24 - 8 * pass;
            *hist.add(t) = 0;
            _syncthreads();
            let prefix = *sm_state.add(0);
            let mask_hi = if pass == 0 { 0u32 } else { u32::MAX << (shift + 8) };
            let want = prefix & mask_hi;
            let mut j = t;
            while j < n {
                let u = math::f32_to_ord_u32(*scores.add(j));
                if u & mask_hi == want {
                    let c = hist.add(((u >> shift) & 0xff) as usize);
                    core::arch::asm!("red.add.u32 [{ptr}], 1;", ptr = in(reg64) c, options(nostack));
                }
                j += bd;
            }
            _syncthreads();
            if wid == 0 {
                // Lane `l` owns bins `255 - 8l - 7 ..= 255 - 8l`; descending inclusive scan over lanes.
                let k_rem = *sm_state.add(1);
                let top = 255 - 8 * lane;
                let mut bins = [0u32; 8];
                let mut lane_sum = 0u32;
                dec_unroll8!(i, 8, {
                    bins[i] = *hist.add(top - i);
                    lane_sum += bins[i];
                });
                let mut incl = lane_sum;
                let mut off = 1u32;
                while off < 32 {
                    let other: u32;
                    core::arch::asm!(
                        "shfl.sync.up.b32 {o}, {a}, {d}, 0, 0xffffffff;",
                        o = out(reg32) other,
                        a = in(reg32) incl,
                        d = in(reg32) off,
                    );
                    if lane as u32 >= off {
                        incl += other;
                    }
                    off <<= 1;
                }
                let excl = incl - lane_sum;
                if excl < k_rem && incl >= k_rem {
                    let mut cum = excl;
                    let mut found = usize::MAX;
                    dec_unroll8!(i, 8, {
                        if found == usize::MAX {
                            if cum + bins[i] >= k_rem {
                                found = top - i;
                            } else {
                                cum += bins[i];
                            }
                        }
                    });
                    *sm_state.add(0) = prefix | ((found as u32) << shift);
                    *sm_state.add(1) = k_rem - cum;
                }
            }
            _syncthreads();
            pass += 1;
        }
        let tau = *sm_state.add(0);
        if t == 0 {
            *sm_state.add(4) = 0;
            *sm_state.add(5) = *sm_state.add(1);
        }
        _syncthreads();
        let _ = (sm_min, sm_max);

        // 4. Single-pass ascending index compaction (`out_indices` emitted strictly sorted ascending!).
        let w_base = wid * 32;
        let mut tile = 0usize;
        while tile < n {
            if *sm_state.add(4) >= k {
                break;
            }
            let j = tile + t;
            let (is_gt, is_eq) = if j < n {
                let u = math::f32_to_ord_u32(*scores.add(j));
                (u > tau, u == tau)
            } else {
                (false, false)
            };
            let ge_u32 = u32::from(is_gt || is_eq);
            let w_ge = warp_sum_i32(ge_u32 as i32) as u32;
            if lane == 0 {
                *sm_cnt.add(wid) = w_ge;
            }
            _syncthreads();
            let tot_ge = *sm_cnt.add(0)
                + *sm_cnt.add(1)
                + *sm_cnt.add(2)
                + *sm_cnt.add(3)
                + *sm_cnt.add(4)
                + *sm_cnt.add(5)
                + *sm_cnt.add(6)
                + *sm_cnt.add(7);
            if tot_ge > 0 {
                let eq_u32 = u32::from(is_eq);
                *sm_eq.add(t) = eq_u32;
                let w_eq = warp_sum_i32(eq_u32 as i32) as u32;
                if lane == 0 {
                    *sm_min.add(wid) = w_eq;
                }
                _syncthreads();
                let mut eq_pref = 0u32;
                let mut w = 0usize;
                while w < wid {
                    eq_pref += *sm_min.add(w);
                    w += 1;
                }
                let mut l = 0usize;
                while l < lane {
                    eq_pref += *sm_eq.add(w_base + l);
                    l += 1;
                }
                let tile_eq_tot = *sm_min.add(0)
                    + *sm_min.add(1)
                    + *sm_min.add(2)
                    + *sm_min.add(3)
                    + *sm_min.add(4)
                    + *sm_min.add(5)
                    + *sm_min.add(6)
                    + *sm_min.add(7);
                let eq_rem = *sm_state.add(5);
                let take = is_gt || (is_eq && eq_pref < eq_rem);
                let take_u32 = u32::from(take);
                *sm_take.add(t) = take_u32;
                let w_take = warp_sum_i32(take_u32 as i32) as u32;
                if lane == 0 {
                    *sm_max.add(wid) = w_take;
                }
                _syncthreads();
                let mut take_pref = 0u32;
                let mut w = 0usize;
                while w < wid {
                    take_pref += *sm_max.add(w);
                    w += 1;
                }
                let mut l = 0usize;
                while l < lane {
                    take_pref += *sm_take.add(w_base + l);
                    l += 1;
                }
                let tile_take_tot = *sm_max.add(0)
                    + *sm_max.add(1)
                    + *sm_max.add(2)
                    + *sm_max.add(3)
                    + *sm_max.add(4)
                    + *sm_max.add(5)
                    + *sm_max.add(6)
                    + *sm_max.add(7);
                let write_pos = *sm_state.add(4);
                if take {
                    *out_indices.add((write_pos + take_pref) as usize) = j as u32;
                }
                _syncthreads();
                if t == 0 {
                    *sm_state.add(4) = write_pos + tile_take_tot;
                    *sm_state.add(5) = eq_rem.saturating_sub(tile_eq_tot);
                }
            }
            _syncthreads();
            tile += bd;
        }
    }

    /// Hyper-connection residual mixing (`NemoChonk`): `x[i] = alpha * x[i] + beta * branch[i]`.
    /// Launch `grid(n)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn hyper_connect_mix_f32(
        x: *mut f32,
        branch: *const f32,
        alpha: f32,
        beta: f32,
        n: u32,
    ) {
        let i = gid();
        if i < n {
            let idx = i as usize;
            *x.add(idx) = alpha * *x.add(idx) + beta * *branch.add(idx);
        }
    }

    // ==================================================================================
    // PCIe Zero-Copy Host-Mapped Shared-Memory All-Reduce + On-GPU MoE + PLE Kernels
    // ==================================================================================

    /// Coalesced PCIe write-through from GPU `src[src_off .. src_off + n]` into device-mapped
    /// pinned host slot `dst_u64` (`cuMemHostGetDevicePointer`), bypassing L2 write-back retention.
    /// Launch `grid(n)`.
    #[inline(always)]
    unsafe fn ld_cv_f32(ptr: *const f32) -> f32 {
        let bits: u32;
        core::arch::asm!(
            "ld.global.cv.b32 {out}, [{p}];",
            out = out(reg32) bits,
            p = in(reg64) ptr,
            options(readonly, nostack),
        );
        f32::from_bits(bits)
    }

    #[inline(always)]
    unsafe fn st_wt_f32(ptr: *mut f32, val: f32) {
        core::arch::asm!(
            "st.global.wt.b32 [{p}], {v};",
            p = in(reg64) ptr,
            v = in(reg32) val.to_bits(),
            options(nostack),
        );
    }

    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn shm_write_f32(dst_u64: u64, src: *const f32, src_off: u32, n: u32) {
        let i = gid();
        if i < n {
            let dst = (dst_u64 as *mut f32).add(i as usize);
            st_wt_f32(dst, *src.add((src_off + i) as usize));
        }
    }

    /// Single-pass PCIe zero-copy all-reduce sum from up to 8 device-mapped pinned host buffers
    /// `p0..p7` (`w` active ranks) directly into GPU `dst[dst_off .. dst_off + n]`.
    /// Uses `ld.global.cv.b32` so cached sysmem lines in GPU L1/L2 are always invalidated on slot reuse.
    /// Launch `grid(n)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn shm_allreduce_sum_f32(
        dst: *mut f32,
        dst_off: u32,
        p0: u64,
        p1: u64,
        p2: u64,
        p3: u64,
        p4: u64,
        p5: u64,
        p6: u64,
        p7: u64,
        w: u32,
        n: u32,
    ) {
        let i = gid();
        if i >= n {
            return;
        }
        let idx = i as usize;
        let mut s = ld_cv_f32((p0 as *const f32).add(idx));
        if w > 1 {
            s += ld_cv_f32((p1 as *const f32).add(idx));
        }
        if w > 2 {
            s += ld_cv_f32((p2 as *const f32).add(idx));
        }
        if w > 3 {
            s += ld_cv_f32((p3 as *const f32).add(idx));
        }
        if w > 4 {
            s += ld_cv_f32((p4 as *const f32).add(idx));
        }
        if w > 5 {
            s += ld_cv_f32((p5 as *const f32).add(idx));
        }
        if w > 6 {
            s += ld_cv_f32((p6 as *const f32).add(idx));
        }
        if w > 7 {
            s += ld_cv_f32((p7 as *const f32).add(idx));
        }
        *dst.add(dst_off as usize + idx) = s;
    }

    /// System-memory cache-volatile 32-bit load (`ld.global.cv.u32`): invalidates GPU L1/L2 lines
    /// so cross-GPU PCIe flag polling ALWAYS fetches fresh system host RAM (`cuMemHostAlloc`)!
    #[inline(always)]
    unsafe fn ld_sys_cv_u32(ptr: *const u32) -> u32 {
        let out: u32;
        core::arch::asm!(
            "ld.global.cv.u32 {o}, [{p}];",
            o = out(reg32) out,
            p = in(reg64) ptr,
            options(nostack),
        );
        out
    }

    /// System-memory write-through 32-bit store (`st.global.wt.u32`): writes directly through GPU L2
    /// out to PCIe system host RAM so peer GPUs observe published flags immediately!
    #[inline(always)]
    unsafe fn st_sys_wt_u32(ptr: *mut u32, val: u32) {
        core::arch::asm!(
            "st.global.wt.u32 [{p}], {v};",
            p = in(reg64) ptr,
            v = in(reg32) val,
            options(nostack),
        );
    }

    #[inline(always)]
    unsafe fn ld_nc_v4_f32(ptr: *const f32) -> [f32; 4] {
        let (b0, b1, b2, b3): (u32, u32, u32, u32);
        core::arch::asm!(
            "ld.global.nc.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
            r0 = out(reg32) b0, r1 = out(reg32) b1, r2 = out(reg32) b2, r3 = out(reg32) b3,
            p = in(reg64) ptr,
            options(readonly, nostack),
        );
        [f32::from_bits(b0), f32::from_bits(b1), f32::from_bits(b2), f32::from_bits(b3)]
    }

    #[inline(always)]
    unsafe fn ld_cv_v4_f32(ptr: *const f32) -> [f32; 4] {
        let (b0, b1, b2, b3): (u32, u32, u32, u32);
        core::arch::asm!(
            "ld.global.cv.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [{p}];",
            r0 = out(reg32) b0, r1 = out(reg32) b1, r2 = out(reg32) b2, r3 = out(reg32) b3,
            p = in(reg64) ptr,
            options(nostack),
        );
        [f32::from_bits(b0), f32::from_bits(b1), f32::from_bits(b2), f32::from_bits(b3)]
    }

    #[inline(always)]
    unsafe fn st_wt_v4_f32(ptr: *mut f32, v: [f32; 4]) {
        core::arch::asm!(
            "st.global.wt.v4.b32 [{p}], {{{r0}, {r1}, {r2}, {r3}}};",
            p = in(reg64) ptr,
            r0 = in(reg32) v[0].to_bits(), r1 = in(reg32) v[1].to_bits(),
            r2 = in(reg32) v[2].to_bits(), r3 = in(reg32) v[3].to_bits(),
            options(nostack),
        );
    }

    #[inline(always)]
    unsafe fn st_global_v4_f32(ptr: *mut f32, v: [f32; 4]) {
        core::arch::asm!(
            "st.global.v4.b32 [{p}], {{{r0}, {r1}, {r2}, {r3}}};",
            p = in(reg64) ptr,
            r0 = in(reg32) v[0].to_bits(), r1 = in(reg32) v[1].to_bits(),
            r2 = in(reg32) v[2].to_bits(), r3 = in(reg32) v[3].to_bits(),
            options(nostack),
        );
    }

    /// `vLLM` `custom_all_reduce.cuh`-style single-kernel 1-stage GPU-spinning PCIe all-reduce:
    /// Eliminates 100% of host OS `Barrier::wait()` calls, `cuEventRecord`, and `cuStreamWaitEvent`!
    ///
    /// Always launched with fixed `grid = (16, 1, 1), block = (128, 1, 1)` so all 16 CTAs are
    /// guaranteed concurrently resident on every GPU (`<= 0.25` CTA/SM) and advance per-`(slot, cta, rank)`
    /// `ready_flags` & `done_flags` monotonically (`epoch >= 1`). Uses `128-bit` `v4.b32` PCIe bursts!
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn custom_allreduce_1stage_f32(
        own_buf: *mut f32,
        buf_off: u32,
        p0: u64,
        p1: u64,
        p2: u64,
        p3: u64,
        p4: u64,
        p5: u64,
        p6: u64,
        p7: u64,
        ready_flags_u64: u64,
        done_flags_u64: u64,
        rank: u32,
        w: u32,
        n: u32,
        seq_u64: u64,
        slot_stride: u32,
        flag_slot_stride: u32,
    ) {
        let cta = _block_idx_x() as usize; // 0..16
        let tid = _thread_idx_x() as usize; // 0..128
        let n_ctas = _grid_dim_x() as usize;
        // Ring position comes from this rank's device counter `seq[0]` (advanced by the last CTA to
        // finish), so the kernel replays correctly inside a captured CUDA graph. `p0..p7` and the
        // flag pointers address slot 0; slot `s` is `s * slot_stride` floats / `s * flag_slot_stride`
        // u32s further. `seq[1]` counts finished CTAs.
        let seq_ptr = seq_u64 as *mut u32;
        let seq = ld_sys_cv_u32(seq_ptr);
        let slot = (seq & 7) as usize;
        let epoch = ((seq >> 3) + 1) * 2;
        let soff = slot * slot_stride as usize;
        let (p0, p1, p2, p3) = (p0 + 4 * soff as u64, p1 + 4 * soff as u64, p2 + 4 * soff as u64, p3 + 4 * soff as u64);
        let (p4, p5, p6, p7) = (p4 + 4 * soff as u64, p5 + 4 * soff as u64, p6 + 4 * soff as u64, p7 + 4 * soff as u64);
        let foff = slot * flag_slot_stride as usize;
        // Each `(cta, rank)` flag lives on its own isolated 128-byte (`32 u32`) cache line!
        let ready_base = (ready_flags_u64 as *mut u32).add(foff + cta * 8 * 32);
        let done_base = (done_flags_u64 as *mut u32).add(foff + cta * 8 * 32);

        // 1. Ensure peers finished reading this slot from previous ring wrap before overwriting.
        if seq >= 8 {
            if tid < (w as usize) {
                let prev = epoch - 2;
                let peer_done = done_base.add(tid * 32);
                while ld_sys_cv_u32(peer_done) < prev {
                    core::arch::asm!("nanosleep.u32 64;", options(nostack));
                }
                core::arch::asm!("membar.sys;", options(nostack));
            }
            _syncthreads();
        }

        // 2. Vectorized `128-bit` (`v4.b32`) PCIe write-through into our own host-mapped slot `p_own`.
        let own_u64 = match rank {
            0 => p0,
            1 => p1,
            2 => p2,
            3 => p3,
            4 => p4,
            5 => p5,
            6 => p6,
            _ => p7,
        };
        let own_shm = own_u64 as *mut f32;
        let buf_ptr = own_buf.add(buf_off as usize);
        let n_vec = (n as usize) >> 2;
        let total_threads = n_ctas * 128;
        let mut vid = cta * 128 + tid;
        while vid < n_vec {
            let off4 = vid * 4;
            let v = ld_nc_v4_f32(buf_ptr.add(off4));
            st_wt_v4_f32(own_shm.add(off4), v);
            vid += total_threads;
        }
        let rem = (n as usize) & 3;
        if cta == 0 && tid < rem {
            let ri = n_vec * 4 + tid;
            st_wt_f32(own_shm.add(ri), *buf_ptr.add(ri));
        }

        // 3. System-scope fence + PCIe write-through `ready_flags[cta, rank] = epoch`.
        _syncthreads();
        if tid == 0 {
            core::arch::asm!("membar.sys;", options(nostack));
            st_sys_wt_u32(ready_base.add((rank as usize) * 32), epoch);
            core::arch::asm!("membar.sys;", options(nostack));
        }

        // 4. Spin with `ld.global.cv.u32` (L2-bypassing fresh PCIe read) until all `w` ranks publish `epoch`.
        if tid < (w as usize) {
            let peer_ready = ready_base.add(tid * 32);
            while ld_sys_cv_u32(peer_ready) < epoch {
                core::arch::asm!("nanosleep.u32 64;", options(nostack));
            }
            core::arch::asm!("membar.sys;", options(nostack));
        }
        _syncthreads();

        // 5. Vectorized `128-bit` (`ld.global.cv.v4.b32`) PCIe read + register sum -> `own_buf`.
        let mut vid = cta * 128 + tid;
        while vid < n_vec {
            let off4 = vid * 4;
            let mut s = ld_cv_v4_f32((p0 as *const f32).add(off4));
            if w > 1 {
                let v = ld_cv_v4_f32((p1 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            if w > 2 {
                let v = ld_cv_v4_f32((p2 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            if w > 3 {
                let v = ld_cv_v4_f32((p3 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            if w > 4 {
                let v = ld_cv_v4_f32((p4 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            if w > 5 {
                let v = ld_cv_v4_f32((p5 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            if w > 6 {
                let v = ld_cv_v4_f32((p6 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            if w > 7 {
                let v = ld_cv_v4_f32((p7 as *const f32).add(off4));
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
                s[3] += v[3];
            }
            st_global_v4_f32(buf_ptr.add(off4), s);
            vid += total_threads;
        }
        if cta == 0 && tid < rem {
            let ri = n_vec * 4 + tid;
            let mut s = ld_cv_f32((p0 as *const f32).add(ri));
            if w > 1 {
                s += ld_cv_f32((p1 as *const f32).add(ri));
            }
            if w > 2 {
                s += ld_cv_f32((p2 as *const f32).add(ri));
            }
            if w > 3 {
                s += ld_cv_f32((p3 as *const f32).add(ri));
            }
            if w > 4 {
                s += ld_cv_f32((p4 as *const f32).add(ri));
            }
            if w > 5 {
                s += ld_cv_f32((p5 as *const f32).add(ri));
            }
            if w > 6 {
                s += ld_cv_f32((p6 as *const f32).add(ri));
            }
            if w > 7 {
                s += ld_cv_f32((p7 as *const f32).add(ri));
            }
            *buf_ptr.add(ri) = s;
        }

        // 6. Mark slot slice consumed via PCIe write-through + system fence!
        _syncthreads();
        if tid == 0 {
            core::arch::asm!("membar.sys;", options(nostack));
            st_sys_wt_u32(done_base.add((rank as usize) * 32), epoch);
            core::arch::asm!("membar.sys;", options(nostack));
            // 7. Last CTA out advances this rank's ring counter for the next launch.
            let fin_ptr = seq_ptr.add(1);
            let old: u32;
            core::arch::asm!(
                "atom.add.u32 {old}, [{ptr}], 1;",
                old = out(reg32) old,
                ptr = in(reg64) fin_ptr,
                options(nostack),
            );
            if old as usize == n_ctas - 1 {
                *fin_ptr = 0;
                core::arch::asm!("membar.gl;", options(nostack));
                st_sys_wt_u32(seq_ptr, seq + 1);
            }
        }
    }

    /// Multi-row (`1 <= rows <= 8`) 4-warp zero-smem hardware INT8 `dp4a` GEMM (`block = (32, 4, 1)`,
    /// `grid = (ceil(n_out / 4), 1, 1)`) for `Q8_0 (8)` and `MXFP4 (39)` against `ActQ8` `x_act`.
    /// Reads each weight row ONCE with 32-bit vector loads and fans `dp4a` across all `rows` in registers!
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gemm_dp4a_b8_f32(
        y: *mut f32,
        w: *const u8,
        x_act: *const u8,
        rows: u32,
        n_in: u32,
        n_out: u32,
        ty: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out || rows == 0 {
            return;
        }
        let rm = rows.min(8) as usize;
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let act_row_stride = (nblk as usize) * 40;
        let w_blk_bytes = if ty == 39 { 17usize } else { 34usize };
        let wrow = w.add(o as usize * (nblk as usize) * w_blk_bytes);
        let mut acc = [0.0f32; 8];

        let mut base_blk = 0u32;
        while base_blk < nblk {
            let blk = base_blk + sub;
            let (w4, dw) = if blk < nblk { dp4a_load_w4_scale(wrow, blk as usize, sub_lane, ty) } else { (0, 0.0) };
            let mut r = 0usize;
            while r < 8 {
                if r < rm {
                    let xrow = x_act.add(r * act_row_stride);
                    let dp = if blk < nblk {
                        dp4a_s32(w4, ld_nc_u32(xrow.add(blk as usize * 40 + 8 + sub_lane * 4)), 0)
                    } else {
                        0
                    };
                    let dp_blk = subwarp8_sum_i32(dp);
                    if sub_lane == 0 && blk < nblk {
                        let dx = ld_nc_f32(xrow.add(blk as usize * 40));
                        acc[r] += dw * dx * (dp_blk as f32);
                    }
                }
                r += 1;
            }
            base_blk += 4;
        }

        let mut r = 0usize;
        while r < 8 {
            if r < rm {
                finish_dp4a_warp_row(y.add(r * (n_out as usize)), o, lane, acc[r]);
            }
            r += 1;
        }
    }

    /// Fused (`1 <= rows <= 8`) 4-warp zero-smem `dp4a` gated FFN (`out[r, o] = act(<wgate[o], x[r]>) * <wup[o], x[r]>`)
    /// supporting heterogeneous `Q8_0 (8)` / `MXFP4 (39)` `gate_ty` & `up_ty` and `act_kind`:
    /// `0 = silu`, `1 = gelu_tanh`, `2 = sqrelu`.
    /// Launch: `block = (32, 4, 1)`, `grid = (ceil(n_out / 4), 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ffn_gate_up_dp4a_b8_f32(
        out: *mut f32,
        wgate: *const u8,
        wup: *const u8,
        x_act: *const u8,
        rows: u32,
        n_in: u32,
        n_out: u32,
        gate_ty: u32,
        up_ty: u32,
        act_kind: u32,
    ) {
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out || rows == 0 {
            return;
        }
        let rm = rows.min(8) as usize;
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let act_row_stride = (nblk as usize) * 40;
        let g_row = wgate.add(o as usize * (nblk as usize) * if gate_ty == 39 { 17 } else { 34 });
        let u_row = wup.add(o as usize * (nblk as usize) * if up_ty == 39 { 17 } else { 34 });
        let mut r0 = 0usize;
        while r0 < rm {
            let rc = (rm - r0).min(4);
            let xrow0 = x_act.add(r0 * act_row_stride);
            let xrow1 = x_act.add((r0 + 1) * act_row_stride);
            let xrow2 = x_act.add((r0 + 2) * act_row_stride);
            let xrow3 = x_act.add((r0 + 3) * act_row_stride);
            let (mut ag0, mut ag1, mut ag2, mut ag3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut au0, mut au1, mut au2, mut au3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            let mut base_blk = 0u32;
            while base_blk < nblk {
                let blk = base_blk + sub;
                let valid = blk < nblk;
                let (wg4, dg, wu4, du) = if valid {
                    let (wg, d_g) = dp4a_load_w4_scale(g_row, blk as usize, sub_lane, gate_ty);
                    let (wu, d_u) = dp4a_load_w4_scale(u_row, blk as usize, sub_lane, up_ty);
                    (wg, d_g, wu, d_u)
                } else {
                    (0, 0.0, 0, 0.0)
                };
                let b_off = blk as usize * 40;
                let q_off = b_off + 8 + sub_lane * 4;

                let x4_0 = if valid { ld_nc_u32(xrow0.add(q_off)) } else { 0 };
                let sg0 = subwarp8_sum_i32(dp4a_s32(wg4, x4_0, 0));
                let su0 = subwarp8_sum_i32(dp4a_s32(wu4, x4_0, 0));
                if sub_lane == 0 && valid {
                    let dx = ld_nc_f32(xrow0.add(b_off));
                    ag0 += dg * dx * (sg0 as f32);
                    au0 += du * dx * (su0 as f32);
                }

                if rc > 1 {
                    let x4_1 = if valid { ld_nc_u32(xrow1.add(q_off)) } else { 0 };
                    let sg1 = subwarp8_sum_i32(dp4a_s32(wg4, x4_1, 0));
                    let su1 = subwarp8_sum_i32(dp4a_s32(wu4, x4_1, 0));
                    if sub_lane == 0 && valid {
                        let dx = ld_nc_f32(xrow1.add(b_off));
                        ag1 += dg * dx * (sg1 as f32);
                        au1 += du * dx * (su1 as f32);
                    }
                }
                if rc > 2 {
                    let x4_2 = if valid { ld_nc_u32(xrow2.add(q_off)) } else { 0 };
                    let sg2 = subwarp8_sum_i32(dp4a_s32(wg4, x4_2, 0));
                    let su2 = subwarp8_sum_i32(dp4a_s32(wu4, x4_2, 0));
                    if sub_lane == 0 && valid {
                        let dx = ld_nc_f32(xrow2.add(b_off));
                        ag2 += dg * dx * (sg2 as f32);
                        au2 += du * dx * (su2 as f32);
                    }
                }
                if rc > 3 {
                    let x4_3 = if valid { ld_nc_u32(xrow3.add(q_off)) } else { 0 };
                    let sg3 = subwarp8_sum_i32(dp4a_s32(wg4, x4_3, 0));
                    let su3 = subwarp8_sum_i32(dp4a_s32(wu4, x4_3, 0));
                    if sub_lane == 0 && valid {
                        let dx = ld_nc_f32(xrow3.add(b_off));
                        ag3 += dg * dx * (sg3 as f32);
                        au3 += du * dx * (su3 as f32);
                    }
                }
                base_blk += 4;
            }

            let emit = |r_idx: usize, ag_v: f32, au_v: f32| {
                let g = finish_dp4a_warp_val(ag_v);
                let u = finish_dp4a_warp_val(au_v);
                if lane == 0 {
                    let act_g = match act_kind {
                        1 => math::gelu_tanh_one(g),
                        2 => math::squared_relu_clamped_one(g, 0.0),
                        _ => math::silu_one(g),
                    };
                    *out.add((r0 + r_idx) * (n_out as usize) + (o as usize)) = act_g * u;
                }
            };
            emit(0, ag0, au0);
            if rc > 1 {
                emit(1, ag1, au1);
            }
            if rc > 2 {
                emit(2, ag2, au2);
            }
            if rc > 3 {
                emit(3, ag3, au3);
            }
            r0 += 4;
        }
    }

    /// Extract layer `il` (`[t_n, n_ple]`) from `src` (`[t_n, n_layers, n_ple]`) on GPU.
    /// Launch `grid(t_n * n_ple)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ple_extract_layer_f32(
        dst: *mut f32,
        src: *const f32,
        t_n: u32,
        n_layers: u32,
        n_ple: u32,
        il: u32,
    ) {
        let i = gid();
        let total = t_n * n_ple;
        if i >= total {
            return;
        }
        let ti = i / n_ple;
        let d = i % n_ple;
        let src_idx = ((ti * n_layers + il) * n_ple + d) as usize;
        *dst.add(i as usize) = *src.add(src_idx);
    }

    /// Single-launch transpose of all PLE layers `[t_n, n_layers, n_ple]` -> `[n_layers, t_n, n_ple]`!
    /// Replaces `n_layers` (`35`) separate `ple_extract_layer_f32` launches with 1 launch.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn ple_transpose_f32(
        dst: *mut f32,
        src: *const f32,
        t_n: u32,
        n_layers: u32,
        n_ple: u32,
    ) {
        let i = gid();
        let total = t_n * n_layers * n_ple;
        if i >= total {
            return;
        }
        let d = i % n_ple;
        let rem = i / n_ple;
        let ti = rem % t_n;
        let il = rem / t_n;
        *dst.add(i as usize) = *src.add(((ti * n_layers + il) * n_ple + d) as usize);
    }

    /// Fused GDP output gate extraction + SiLU multiply:
    /// `v_out[ti * gate_dim + d] *= silu(qkvg[ti * total_qkvg + conv_dim + d])`.
    /// Launch `grid(t_n * gate_dim)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn gdp_gate_silu_mul_f32(
        v_out: *mut f32,
        qkvg: *const f32,
        t_n: u32,
        total_qkvg: u32,
        conv_dim: u32,
        gate_dim: u32,
    ) {
        let i = gid();
        let total = t_n * gate_dim;
        if i >= total {
            return;
        }
        let ti = i / gate_dim;
        let d = i % gate_dim;
        let g = *qkvg.add((ti * total_qkvg + conv_dim + d) as usize);
        let sg = g / (1.0 + math::expf(-g));
        let dst = v_out.add(i as usize);
        *dst *= sg;
    }

    /// Multiply each row `ti in 0..t_n` of `x[t_n, dim]` in place by `w[0..dim]`.
    /// Launch `grid(t_n * dim)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn mul_rows_f32(x: *mut f32, w: *const f32, t_n: u32, dim: u32) {
        let i = gid();
        let total = t_n * dim;
        if i < total {
            let d = (i % dim) as usize;
            let p = x.add(i as usize);
            *p *= *w.add(d);
        }
    }

    /// Copy strided sub-row `src[ti * src_stride + src_off .. + len]` -> `dst[ti * dst_stride + dst_off .. + len]`.
    /// Launch `grid(t_n * len)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn strided_copy_rows_f32(
        dst: *mut f32,
        src: *const f32,
        t_n: u32,
        len: u32,
        src_stride: u32,
        src_off: u32,
        dst_stride: u32,
        dst_off: u32,
    ) {
        let i = gid();
        let total = t_n * len;
        if i >= total {
            return;
        }
        let ti = i / len;
        let c = i % len;
        *dst.add((ti * dst_stride + dst_off + c) as usize) = *src.add((ti * src_stride + src_off + c) as usize);
    }

    /// On-GPU Mistral Large 5 (`NemoChonk`) MoE top-k router (`n_exp <= 1024`, `top_k <= 32`):
    /// exact match to `route_nc_experts` (sigmoid or softmax, `"logit"` or `"score"` bias space,
    /// deterministic lowest-index tie-break, optional normalization, and `routed_scale`).
    /// Launch: `grid = (t_n, 1, 1), block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_route_topk_f32(
        top_ids: *mut u32,
        top_weights: *mut f32,
        logits: *const f32,
        bias: *const f32,
        t_n: u32,
        n_exp: u32,
        top_k: u32,
        use_sigmoid: u32,
        norm_weights: u32,
        bias_on_logits: u32,
        routed_scale: f32,
    ) {
        let ti = _block_idx_x() as usize;
        if ti >= t_n as usize {
            return;
        }
        let t = _thread_idx_x() as usize;
        let bd = _block_dim_x() as usize;
        let ne = (n_exp as usize).min(1024);
        let tk = (top_k as usize).min(ne).min(32);
        let has_bias = (bias as usize) != 0;

        let sm = smem_f32(); // 2048 floats: [0..1024] = rank, [1024..2048] = raw_logit
        let sm_rank = sm;
        let sm_raw = sm.add(1024);
        let row = logits.add(ti * (n_exp as usize));

        let mut e = t;
        while e < ne {
            let l = *row.add(e);
            let b = if has_bias { *bias.add(e) } else { 0.0 };
            let rank = if use_sigmoid != 0 {
                if bias_on_logits != 0 {
                    l + b
                } else {
                    1.0 / (1.0 + math::expf(-l)) + b
                }
            } else {
                l + b
            };
            *sm_rank.add(e) = rank;
            *sm_raw.add(e) = l;
            e += bd;
        }
        _syncthreads();

        // Warp 0 selects `tk` winners with parallel 32-lane reductions (1024 / 32 = 32 iters/lane -> ~0.8 us!).
        if t < 32 {
            let lane = t;
            let mut sel_ids = [0u32; 32];
            let mut sel_raw = [0.0f32; 32];
            let mut ki = 0usize;
            while ki < tk {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = u32::MAX;
                let mut idx = lane;
                while idx < ne {
                    let rv = *sm_rank.add(idx);
                    if rv > best_v || (rv == best_v && (idx as u32) < best_i) {
                        best_v = rv;
                        best_i = idx as u32;
                    }
                    idx += 32;
                }
                // Butterfly reduction across all 32 lanes preserving lowest-index tie-break.
                let mut off = 16u32;
                while off > 0 {
                    let ov_bits: u32;
                    let oi: u32;
                    core::arch::asm!(
                        "shfl.sync.bfly.b32 {ov}, {iv}, {d}, 0x1f, 0xffffffff;",
                        "shfl.sync.bfly.b32 {oi}, {ii}, {d}, 0x1f, 0xffffffff;",
                        ov = out(reg32) ov_bits,
                        oi = out(reg32) oi,
                        iv = in(reg32) best_v.to_bits(),
                        ii = in(reg32) best_i,
                        d = in(reg32) off,
                    );
                    let ov = f32::from_bits(ov_bits);
                    if ov > best_v || (ov == best_v && oi < best_i) {
                        best_v = ov;
                        best_i = oi;
                    }
                    off >>= 1;
                }
                let win = if best_i < ne as u32 { best_i as usize } else { 0 };
                sel_ids[ki] = win as u32;
                sel_raw[ki] = *sm_raw.add(win);
                if lane == 0 {
                    *sm_rank.add(win) = f32::NEG_INFINITY;
                }
                core::arch::asm!("bar.warp.sync 0xffffffff;");
                ki += 1;
            }

            if lane == 0 {
                let out_id = top_ids.add(ti * tk);
                let out_w = top_weights.add(ti * tk);
                if use_sigmoid != 0 {
                    let mut sum = 0.0f32;
                    let mut k = 0usize;
                    while k < tk {
                        let w = 1.0 / (1.0 + math::expf(-sel_raw[k]));
                        sel_raw[k] = w;
                        sum += w;
                        k += 1;
                    }
                    let inv = if norm_weights != 0 {
                        let denom = if sum > 1e-12 { sum } else { 1e-12 };
                        routed_scale / denom
                    } else {
                        routed_scale
                    };
                    let mut k = 0usize;
                    while k < tk {
                        *out_id.add(k) = sel_ids[k];
                        *out_w.add(k) = sel_raw[k] * inv;
                        k += 1;
                    }
                } else {
                    let mut mx = f32::NEG_INFINITY;
                    let mut k = 0usize;
                    while k < tk {
                        if sel_raw[k] > mx {
                            mx = sel_raw[k];
                        }
                        k += 1;
                    }
                    let mut sum = 0.0f32;
                    let mut k = 0usize;
                    while k < tk {
                        let w = math::expf(sel_raw[k] - mx);
                        sel_raw[k] = w;
                        sum += w;
                        k += 1;
                    }
                    let inv = routed_scale / (if sum > 1e-12 { sum } else { 1e-12 });
                    let mut k = 0usize;
                    while k < tk {
                        *out_id.add(k) = sel_ids[k];
                        *out_w.add(k) = sel_raw[k] * inv;
                        k += 1;
                    }
                }
            }
        }
    }

    /// Cooperative 256-thread row dot product `<wrow, x_row>` using hardware INT8 `dp4a` for
    /// `MXFP4 (39)` and `Q8_0 (8)` when `x_act_row != null` (`n_in % 32 == 0`), or scalar GGUF
    /// fallback otherwise. Caller passes `red` (`>= 8` shared `f32`s) and returns total on `t == 0`.
    #[inline(always)]
    unsafe fn moe_dot_row_256(
        wrow: *const u8,
        x_row: *const f32,
        x_act_row: *const u8,
        n_in: u32,
        ty: u32,
        t: u32,
        wid: u32,
        lane: u32,
        red: *mut f32,
    ) -> f32 {
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let has_act = (x_act_row as usize) != 0 && (n_in & 31) == 0;

        if has_act && (ty == 39 || ty == 8) {
            let mut acc = 0.0f32;
            let mut base_blk = wid * 4;
            while base_blk < nblk {
                let blk = base_blk + sub;
                let (dp, dw) = if blk < nblk {
                    let (w4, d) = dp4a_load_w4_scale(wrow, blk as usize, sub_lane, ty);
                    let x4 = ld_nc_u32(x_act_row.add(blk as usize * 40 + 8 + sub_lane * 4));
                    (dp4a_s32(w4, x4, 0), d)
                } else {
                    (0, 0.0)
                };
                let dp_blk = subwarp8_sum_i32(dp);
                if sub_lane == 0 && blk < nblk {
                    let dx = ld_nc_f32(x_act_row.add(blk as usize * 40));
                    acc += dw * dx * (dp_blk as f32);
                }
                base_blk += 32;
            }
            let wsum = finish_dp4a_warp_val(acc);
            if lane == 0 {
                *red.add(wid as usize) = wsum;
            }
            _syncthreads();
            let mut tot = 0.0f32;
            if t == 0 {
                let mut i = 0usize;
                while i < 8 {
                    tot += *red.add(i);
                    i += 1;
                }
            }
            return tot;
        }

        let mut acc = 0.0f32;
        let mut e = t;
        while e < n_in {
            acc += math::dequant_gguf_elem(wrow, e as usize, ty) * *x_row.add(e as usize);
            e += 256;
        }
        let wsum = warp_sum_f32(acc);
        if lane == 0 {
            *red.add(wid as usize) = wsum;
        }
        _syncthreads();
        let mut tot = 0.0f32;
        if t == 0 {
            let mut i = 0usize;
            while i < 8 {
                tot += *red.add(i);
                i += 1;
            }
        }
        tot
    }

    /// On-GPU sharded MoE stage 1 (`up` + optional `gate` + `silu`/`sqrelu` activation) for all
    /// `(ti, k_slot)` pairs in `[0..t_n * top_k)`. Non-local experts exit immediately on instruction 3!
    /// Launch: `grid = (n_ff, t_n * top_k, 1), block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_sharded_up_act_f32(
        inter_out: *mut f32,
        z_lat: *const f32,
        z_lat_act: *const u8,
        up_ptrs: *const u64,
        gate_ptrs: *const u64,
        top_ids: *const u32,
        exp_start: u32,
        exp_count: u32,
        t_n: u32,
        top_k: u32,
        n_in: u32,
        n_ff: u32,
        up_ty: u32,
        gate_ty: u32,
        act_kind: u32,
        sqrelu_clamp: f32,
    ) {
        let pair = _block_idx_y() as u32;
        let o = _block_idx_x() as u32;
        if pair >= t_n * top_k || o >= n_ff {
            return;
        }
        let eid = *top_ids.add(pair as usize);
        if eid < exp_start || eid >= exp_start + exp_count {
            return;
        }
        let le = (eid - exp_start) as usize;
        let ti = (pair / top_k) as usize;
        let t = _thread_idx_x() as u32;
        let wid = t >> 5;
        let lane = t & 31;
        let red = smem_f32();

        let x_row = z_lat.add(ti * (n_in as usize));
        let act_row =
            if (z_lat_act as usize) != 0 { z_lat_act.add(ti * ((n_in as usize >> 5) * 40)) } else { core::ptr::null() };

        let up_base = *up_ptrs.add(le) as *const u8;
        let up_rb = math::gguf_row_bytes(n_in as usize, up_ty);
        let up_v = moe_dot_row_256(up_base.add(o as usize * up_rb), x_row, act_row, n_in, up_ty, t, wid, lane, red);

        let has_gate = (gate_ptrs as usize) != 0;
        let final_v = if has_gate {
            _syncthreads();
            let g_base = *gate_ptrs.add(le) as *const u8;
            let g_rb = math::gguf_row_bytes(n_in as usize, gate_ty);
            let gv = moe_dot_row_256(g_base.add(o as usize * g_rb), x_row, act_row, n_in, gate_ty, t, wid, lane, red);
            if t == 0 {
                let ag = if act_kind == 2 {
                    let r = if gv > 0.0 { gv } else { 0.0 };
                    let sq = r * r;
                    if sqrelu_clamp > 0.0 {
                        math::softcap_one(sq, sqrelu_clamp)
                    } else {
                        sq
                    }
                } else {
                    gv / (1.0 + math::expf(-gv))
                };
                ag * up_v
            } else {
                0.0
            }
        } else if t == 0 {
            if act_kind == 2 {
                let r = if up_v > 0.0 { up_v } else { 0.0 };
                let sq = r * r;
                if sqrelu_clamp > 0.0 {
                    math::softcap_one(sq, sqrelu_clamp)
                } else {
                    sq
                }
            } else {
                up_v / (1.0 + math::expf(-up_v))
            }
        } else {
            0.0
        };

        if t == 0 {
            *inter_out.add(pair as usize * (n_ff as usize) + (o as usize)) = final_v;
        }
    }

    /// Quantize `inter[pair, 0..n_ff]` to `ActQ8` ONLY for pairs whose `top_ids[pair]` is local!
    /// Launch: `grid = (ceil((n_ff / 32) / 8), t_n * top_k, 1), block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_quantize_inter_q8_f32(
        out_act: *mut u8,
        inter: *const f32,
        top_ids: *const u32,
        exp_start: u32,
        exp_count: u32,
        n_pairs: u32,
        n_ff: u32,
    ) {
        let pair = _block_idx_y() as u32;
        if pair >= n_pairs {
            return;
        }
        let eid = *top_ids.add(pair as usize);
        if eid < exp_start || eid >= exp_start + exp_count {
            return;
        }
        let t = _thread_idx_x() as u32;
        let wid = t >> 5;
        let lane = t & 31;
        let nblk_row = n_ff >> 5;
        let blk = _block_idx_x() as u32 * 8 + wid;
        if blk >= nblk_row {
            return;
        }
        let v = *inter.add(pair as usize * (n_ff as usize) + (blk * 32 + lane) as usize);
        let av = if v < 0.0 { -v } else { v };
        let amax = warp_max_f32(av);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = v * id;
        let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        if qi > 127 {
            qi = 127;
        } else if qi < -127 {
            qi = -127;
        }
        let sum_q = warp_sum_i32(qi);
        let dst = out_act.add((pair as usize * (nblk_row as usize) + (blk as usize)) * 40);
        if lane == 0 {
            *(dst as *mut f32) = d;
            *(dst.add(4) as *mut i32) = sum_q;
        }
        *dst.add(8 + lane as usize) = (qi as i8) as u8;
    }

    /// On-GPU sharded MoE stage 2 (`down` projection + weighted `atom.global.add.f32` into `lat_out`).
    /// Launch: `grid = (n_out, t_n * top_k, 1), block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_sharded_down_accum_f32(
        lat_out: *mut f32,
        inter_in: *const f32,
        inter_act: *const u8,
        down_ptrs: *const u64,
        top_ids: *const u32,
        top_weights: *const f32,
        exp_start: u32,
        exp_count: u32,
        t_n: u32,
        top_k: u32,
        n_ff: u32,
        n_out: u32,
        down_ty: u32,
    ) {
        let pair = _block_idx_y() as u32;
        let o = _block_idx_x() as u32;
        if pair >= t_n * top_k || o >= n_out {
            return;
        }
        let eid = *top_ids.add(pair as usize);
        if eid < exp_start || eid >= exp_start + exp_count {
            return;
        }
        let le = (eid - exp_start) as usize;
        let ti = (pair / top_k) as usize;
        let t = _thread_idx_x() as u32;
        let wid = t >> 5;
        let lane = t & 31;
        let red = smem_f32();

        let x_row = inter_in.add(pair as usize * (n_ff as usize));
        let act_row = if (inter_act as usize) != 0 {
            inter_act.add(pair as usize * ((n_ff as usize >> 5) * 40))
        } else {
            core::ptr::null()
        };
        let d_base = *down_ptrs.add(le) as *const u8;
        let d_rb = math::gguf_row_bytes(n_ff as usize, down_ty);
        let dot = moe_dot_row_256(d_base.add(o as usize * d_rb), x_row, act_row, n_ff, down_ty, t, wid, lane, red);

        if t == 0 {
            let w = *top_weights.add(pair as usize);
            let contrib = dot * w;
            let dst = lat_out.add(ti * (n_out as usize) + (o as usize));
            let _old: f32;
            core::arch::asm!(
                "atom.global.add.f32 {old}, [{ptr}], {val};",
                old = out(reg32) _old,
                ptr = in(reg64) dst,
                val = in(reg32) contrib,
            );
        }
    }

    /// `vLLM` `fused_moe`-style on-GPU local expert grouping (`exp_count <= 256`, `slice_tokens <= 64`):
    /// Groups all `(ti, k)` pairs in `[pair_start .. pair_start + n_slice_pairs)` whose `top_ids[pair]`
    /// belongs to `[exp_start .. exp_start + exp_count)` into per-expert buckets `exp_pairs[le * 64 + slot]`
    /// and `exp_counts[le]`. Because each token routes to `top_k` distinct experts, `cnt <= slice_tokens <= 64` ALWAYS!
    /// Launch: `grid = (1, 1, 1), block = (256, 1, 1)`.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_group_local_experts_u32(
        exp_counts: *mut u32,
        exp_pairs: *mut u32,
        top_ids: *const u32,
        pair_start: u32,
        n_slice_pairs: u32,
        exp_start: u32,
        exp_count: u32,
    ) {
        let tid = _thread_idx_x() as usize;
        let ec = (exp_count as usize).min(256);
        let sm_counts = smem_f32() as *mut u32;
        if tid < ec {
            *sm_counts.add(tid) = 0;
        }
        _syncthreads();

        let mut idx = tid as u32;
        while idx < n_slice_pairs {
            let pair = pair_start + idx;
            let eid = *top_ids.add(pair as usize);
            if eid >= exp_start && eid < exp_start + exp_count {
                let le = (eid - exp_start) as usize;
                let cnt_ptr = sm_counts.add(le);
                let slot: u32;
                core::arch::asm!(
                    "atom.add.u32 {old}, [{ptr}], 1;",
                    old = out(reg32) slot,
                    ptr = in(reg64) cnt_ptr,
                    options(nostack),
                );
                if slot < 64 {
                    *exp_pairs.add(le * 64 + slot as usize) = pair;
                }
            }
            idx += 256;
        }
        _syncthreads();

        if tid < ec {
            let c = *sm_counts.add(tid);
            *exp_counts.add(tid) = if c < 64 { c } else { 64 };
        }
    }

    /// `vLLM` `fused_moe`-style grouped local-expert stage 1 (`up` + optional `gate` + activation):
    /// 4-warp zero-smem `dp4a` (`block = (32, 4, 1)`, `grid = (ceil(n_ff / 4), exp_count, 1)`).
    /// Inactive local experts exit on instruction 1! Active experts load weight blocks ONCE per 8 routed
    /// tokens (`Q8_0 (8)` / `MXFP4 (39)`) and fan `dp4a` across all routed tokens in registers!
    ///
    /// `active` (nullable): compacted active local-expert list with its length at `*n_active`
    /// (`nc_moe_group_active_u32`); CTA row `y` then serves `active[y], active[y + gridDim.y], ..`
    /// so the grid only needs `min(exp_count, pairs)` rows instead of one per local expert.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_grouped_up_act_f32(
        inter_out: *mut f32,
        z_lat_act: *const u8,
        up_ptrs: *const u64,
        gate_ptrs: *const u64,
        exp_counts: *const u32,
        exp_pairs: *const u32,
        top_k: u32,
        n_in: u32,
        n_ff: u32,
        up_ty: u32,
        gate_ty: u32,
        act_kind: u32,
        sqrelu_clamp: f32,
        active: *const u32,
        n_active: *const u32,
    ) {
        let y = _block_idx_y() as usize;
        if active.is_null() {
            moe_grouped_up_one(
                y,
                inter_out,
                z_lat_act,
                up_ptrs,
                gate_ptrs,
                exp_counts,
                exp_pairs,
                top_k,
                n_in,
                n_ff,
                up_ty,
                gate_ty,
                act_kind,
                sqrelu_clamp,
            );
            return;
        }
        let na = *n_active as usize;
        let gy = _grid_dim_y() as usize;
        let mut i = y;
        while i < na {
            moe_grouped_up_one(
                *active.add(i) as usize,
                inter_out,
                z_lat_act,
                up_ptrs,
                gate_ptrs,
                exp_counts,
                exp_pairs,
                top_k,
                n_in,
                n_ff,
                up_ty,
                gate_ty,
                act_kind,
                sqrelu_clamp,
            );
            i += gy;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn moe_grouped_up_one(
        le: usize,
        inter_out: *mut f32,
        z_lat_act: *const u8,
        up_ptrs: *const u64,
        gate_ptrs: *const u64,
        exp_counts: *const u32,
        exp_pairs: *const u32,
        top_k: u32,
        n_in: u32,
        n_ff: u32,
        up_ty: u32,
        gate_ty: u32,
        act_kind: u32,
        sqrelu_clamp: f32,
    ) {
        let cnt = *exp_counts.add(le) as usize;
        if cnt == 0 {
            return;
        }
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_ff {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_in >> 5;
        let act_stride = (nblk as usize) * 40;
        let has_gate = (gate_ptrs as usize) != 0;

        let u_row =
            (*up_ptrs.add(le) as *const u8).add(o as usize * (nblk as usize) * if up_ty == 39 { 17 } else { 34 });
        let g_row = if has_gate {
            (*gate_ptrs.add(le) as *const u8).add(o as usize * (nblk as usize) * if gate_ty == 39 { 17 } else { 34 })
        } else {
            core::ptr::null()
        };
        let pairs_base = exp_pairs.add(le * 64);

        let mut p0 = 0usize;
        while p0 < cnt {
            let rm = (cnt - p0).min(4);
            let pr0 = *pairs_base.add(p0);
            let pr1 = if rm > 1 { *pairs_base.add(p0 + 1) } else { 0 };
            let pr2 = if rm > 2 { *pairs_base.add(p0 + 2) } else { 0 };
            let pr3 = if rm > 3 { *pairs_base.add(p0 + 3) } else { 0 };
            let xr0 = z_lat_act.add((pr0 / top_k) as usize * act_stride);
            let xr1 = z_lat_act.add((pr1 / top_k) as usize * act_stride);
            let xr2 = z_lat_act.add((pr2 / top_k) as usize * act_stride);
            let xr3 = z_lat_act.add((pr3 / top_k) as usize * act_stride);

            let (mut au0, mut au1, mut au2, mut au3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut ag0, mut ag1, mut ag2, mut ag3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut base_blk = 0u32;
            if has_gate {
                while base_blk < nblk {
                    let blk = base_blk + sub;
                    let valid = blk < nblk;
                    let (wu4, du, wg4, dg) = if valid {
                        let (wu, d_u) = dp4a_load_w4_scale(u_row, blk as usize, sub_lane, up_ty);
                        let (wg, d_g) = dp4a_load_w4_scale(g_row, blk as usize, sub_lane, gate_ty);
                        (wu, d_u, wg, d_g)
                    } else {
                        (0, 0.0, 0, 0.0)
                    };
                    let b_off = blk as usize * 40;
                    let q_off = b_off + 8 + sub_lane * 4;

                    let x4_0 = if valid { ld_nc_u32(xr0.add(q_off)) } else { 0 };
                    let su0 = subwarp8_sum_i32(dp4a_s32(wu4, x4_0, 0));
                    let sg0 = subwarp8_sum_i32(dp4a_s32(wg4, x4_0, 0));
                    if sub_lane == 0 && valid {
                        let dx = ld_nc_f32(xr0.add(b_off));
                        au0 += du * dx * (su0 as f32);
                        ag0 += dg * dx * (sg0 as f32);
                    }
                    if rm > 1 {
                        let x4_1 = if valid { ld_nc_u32(xr1.add(q_off)) } else { 0 };
                        let su1 = subwarp8_sum_i32(dp4a_s32(wu4, x4_1, 0));
                        let sg1 = subwarp8_sum_i32(dp4a_s32(wg4, x4_1, 0));
                        if sub_lane == 0 && valid {
                            let dx = ld_nc_f32(xr1.add(b_off));
                            au1 += du * dx * (su1 as f32);
                            ag1 += dg * dx * (sg1 as f32);
                        }
                    }
                    if rm > 2 {
                        let x4_2 = if valid { ld_nc_u32(xr2.add(q_off)) } else { 0 };
                        let su2 = subwarp8_sum_i32(dp4a_s32(wu4, x4_2, 0));
                        let sg2 = subwarp8_sum_i32(dp4a_s32(wg4, x4_2, 0));
                        if sub_lane == 0 && valid {
                            let dx = ld_nc_f32(xr2.add(b_off));
                            au2 += du * dx * (su2 as f32);
                            ag2 += dg * dx * (sg2 as f32);
                        }
                    }
                    if rm > 3 {
                        let x4_3 = if valid { ld_nc_u32(xr3.add(q_off)) } else { 0 };
                        let su3 = subwarp8_sum_i32(dp4a_s32(wu4, x4_3, 0));
                        let sg3 = subwarp8_sum_i32(dp4a_s32(wg4, x4_3, 0));
                        if sub_lane == 0 && valid {
                            let dx = ld_nc_f32(xr3.add(b_off));
                            au3 += du * dx * (su3 as f32);
                            ag3 += dg * dx * (sg3 as f32);
                        }
                    }
                    base_blk += 4;
                }
            } else {
                while base_blk < nblk {
                    let blk = base_blk + sub;
                    let valid = blk < nblk;
                    let (wu4, du) =
                        if valid { dp4a_load_w4_scale(u_row, blk as usize, sub_lane, up_ty) } else { (0, 0.0) };
                    let b_off = blk as usize * 40;
                    let q_off = b_off + 8 + sub_lane * 4;

                    let su0 = subwarp8_sum_i32(if valid { dp4a_s32(wu4, ld_nc_u32(xr0.add(q_off)), 0) } else { 0 });
                    if sub_lane == 0 && valid {
                        au0 += du * ld_nc_f32(xr0.add(b_off)) * (su0 as f32);
                    }
                    if rm > 1 {
                        let su1 = subwarp8_sum_i32(if valid { dp4a_s32(wu4, ld_nc_u32(xr1.add(q_off)), 0) } else { 0 });
                        if sub_lane == 0 && valid {
                            au1 += du * ld_nc_f32(xr1.add(b_off)) * (su1 as f32);
                        }
                    }
                    if rm > 2 {
                        let su2 = subwarp8_sum_i32(if valid { dp4a_s32(wu4, ld_nc_u32(xr2.add(q_off)), 0) } else { 0 });
                        if sub_lane == 0 && valid {
                            au2 += du * ld_nc_f32(xr2.add(b_off)) * (su2 as f32);
                        }
                    }
                    if rm > 3 {
                        let su3 = subwarp8_sum_i32(if valid { dp4a_s32(wu4, ld_nc_u32(xr3.add(q_off)), 0) } else { 0 });
                        if sub_lane == 0 && valid {
                            au3 += du * ld_nc_f32(xr3.add(b_off)) * (su3 as f32);
                        }
                    }
                    base_blk += 4;
                }
            }

            let emit = |pair_id: u32, au_v: f32, ag_v: f32| {
                let u = finish_dp4a_warp_val(au_v);
                let final_v = if has_gate {
                    let g = finish_dp4a_warp_val(ag_v);
                    if lane == 0 {
                        let act_g = if act_kind == 2 {
                            let rv = if g > 0.0 { g } else { 0.0 };
                            let sq = rv * rv;
                            if sqrelu_clamp > 0.0 {
                                math::softcap_one(sq, sqrelu_clamp)
                            } else {
                                sq
                            }
                        } else {
                            g / (1.0 + math::expf(-g))
                        };
                        act_g * u
                    } else {
                        0.0
                    }
                } else if lane == 0 {
                    if act_kind == 2 {
                        let rv = if u > 0.0 { u } else { 0.0 };
                        let sq = rv * rv;
                        if sqrelu_clamp > 0.0 {
                            math::softcap_one(sq, sqrelu_clamp)
                        } else {
                            sq
                        }
                    } else {
                        u / (1.0 + math::expf(-u))
                    }
                } else {
                    0.0
                };
                if lane == 0 {
                    *inter_out.add(pair_id as usize * (n_ff as usize) + (o as usize)) = final_v;
                }
            };
            emit(pr0, au0, ag0);
            if rm > 1 {
                emit(pr1, au1, ag1);
            }
            if rm > 2 {
                emit(pr2, au2, ag2);
            }
            if rm > 3 {
                emit(pr3, au3, ag3);
            }
            p0 += 4;
        }
    }

    /// `vLLM` `fused_moe`-style grouped local-expert stage 2 (`down` + weighted `atom.global.add.f32`):
    /// 4-warp zero-smem `dp4a` (`block = (32, 4, 1)`, `grid = (ceil(n_out / 4), exp_count, 1)`).
    /// `active` / `n_active`: optional compacted active-expert list (see `moe_grouped_up_act_f32`).
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn moe_grouped_down_accum_f32(
        lat_out: *mut f32,
        inter_act: *const u8,
        down_ptrs: *const u64,
        exp_counts: *const u32,
        exp_pairs: *const u32,
        top_weights: *const f32,
        top_k: u32,
        n_ff: u32,
        n_out: u32,
        down_ty: u32,
        active: *const u32,
        n_active: *const u32,
    ) {
        let y = _block_idx_y() as usize;
        if active.is_null() {
            moe_grouped_down_one(
                y,
                lat_out,
                inter_act,
                down_ptrs,
                exp_counts,
                exp_pairs,
                top_weights,
                top_k,
                n_ff,
                n_out,
                down_ty,
            );
            return;
        }
        let na = *n_active as usize;
        let gy = _grid_dim_y() as usize;
        let mut i = y;
        while i < na {
            moe_grouped_down_one(
                *active.add(i) as usize,
                lat_out,
                inter_act,
                down_ptrs,
                exp_counts,
                exp_pairs,
                top_weights,
                top_k,
                n_ff,
                n_out,
                down_ty,
            );
            i += gy;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn moe_grouped_down_one(
        le: usize,
        lat_out: *mut f32,
        inter_act: *const u8,
        down_ptrs: *const u64,
        exp_counts: *const u32,
        exp_pairs: *const u32,
        top_weights: *const f32,
        top_k: u32,
        n_ff: u32,
        n_out: u32,
        down_ty: u32,
    ) {
        let cnt = *exp_counts.add(le) as usize;
        if cnt == 0 {
            return;
        }
        let o = _block_idx_x() as u32 * 4 + _thread_idx_y() as u32;
        if o >= n_out {
            return;
        }
        let lane = _thread_idx_x() as u32;
        let sub = lane >> 3;
        let sub_lane = (lane & 7) as usize;
        let nblk = n_ff >> 5;
        let act_stride = (nblk as usize) * 40;
        let d_row =
            (*down_ptrs.add(le) as *const u8).add(o as usize * (nblk as usize) * if down_ty == 39 { 17 } else { 34 });
        let pairs_base = exp_pairs.add(le * 64);

        let mut p0 = 0usize;
        while p0 < cnt {
            let rm = (cnt - p0).min(8);
            let mut pairs = [0u32; 8];
            let mut xrows = [core::ptr::null::<u8>(); 8];
            let mut r = 0usize;
            while r < 8 {
                if r < rm {
                    let pr = *pairs_base.add(p0 + r);
                    pairs[r] = pr;
                    xrows[r] = inter_act.add((pr as usize) * act_stride);
                }
                r += 1;
            }

            let mut acc = [0.0f32; 8];
            let mut base_blk = 0u32;
            while base_blk < nblk {
                let blk = base_blk + sub;
                let (w4, dw) =
                    if blk < nblk { dp4a_load_w4_scale(d_row, blk as usize, sub_lane, down_ty) } else { (0, 0.0) };
                let mut r = 0usize;
                while r < 8 {
                    if r < rm {
                        let xr = xrows[r];
                        let dp = if blk < nblk {
                            dp4a_s32(w4, ld_nc_u32(xr.add(blk as usize * 40 + 8 + sub_lane * 4)), 0)
                        } else {
                            0
                        };
                        let s = subwarp8_sum_i32(dp);
                        if sub_lane == 0 && blk < nblk {
                            let dx = ld_nc_f32(xr.add(blk as usize * 40));
                            acc[r] += dw * dx * (s as f32);
                        }
                    }
                    r += 1;
                }
                base_blk += 4;
            }

            let mut r = 0usize;
            while r < 8 {
                if r < rm {
                    let dot = finish_dp4a_warp_val(acc[r]);
                    if lane == 0 {
                        let pr = pairs[r];
                        let ti = (pr / top_k) as usize;
                        let contrib = dot * *top_weights.add(pr as usize);
                        let dst = lat_out.add(ti * (n_out as usize) + (o as usize));
                        let _old: f32;
                        core::arch::asm!(
                            "atom.global.add.f32 {old}, [{ptr}], {val};",
                            old = out(reg32) _old,
                            ptr = in(reg64) dst,
                            val = in(reg32) contrib,
                        );
                    }
                }
                r += 1;
            }
            p0 += 8;
        }
    }
}
