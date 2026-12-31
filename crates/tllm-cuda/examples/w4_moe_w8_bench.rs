//! Correctness + A5000 roofline benchmark for `nvcc`-compiled `TLLM-W4` Grouped MoE
//! (`tllm_w4_moe.cu`) and `TLLM-W8` (`tllm_w8.cu`).
//!   w4_moe_w8_bench <w4_moe_ptx> <w8_ptx> <w4_repack_ptx>

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use half::f16;
use tllm_core::ops;
use tllm_core::w4w8::{W4LutKind, W4Shape};
use tllm_gguf::GgmlType;

fn bytemuck_f16(x: &[f16]) -> &[u8] {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — plain POD slice cast
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let moe_ptx = std::fs::read_to_string(args.first().context("missing moe ptx")?)?;
    let w8_ptx = std::fs::read_to_string(args.get(1).context("missing w8 ptx")?)?;
    let rep_ptx = std::fs::read_to_string(args.get(2).context("missing repack ptx")?)?;

    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let m_moe = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&moe_ptx))?;
    let m_w8 = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&w8_ptx))?;
    let m_rep = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&rep_ptx))?;

    let mut st = 0xcafe_babeu64;
    let mut rng = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 33) as u32
    };

    // 1. Verify TLLM-W4 Grouped MoE (Q4_K, n_exp=8, top_k=2, M=4 -> 8 pairs, accum_out=true).
    {
        let (n_in, n_out, n_exp, top_k, m_tok) = (512usize, 70usize, 8usize, 2usize, 4usize);
        let shape = W4Shape::new(W4LutKind::LinearAffine, n_in, n_out);
        let rep_q4k = m_rep.load_function("tllm_repack_q4_k_w4")?;
        let moe_acc = m_moe.load_function("tllm_w4_moe_aff_acc")?;
        let rb = GgmlType::Q4K.bytes_for(n_in as u64);
        let mut wdq_all = vec![vec![0f32; n_in * n_out]; n_exp];
        let mut q4_b = Vec::with_capacity(n_exp);
        let mut sc_b = Vec::with_capacity(n_exp);
        let mut mn_b = Vec::with_capacity(n_exp);
        let mut q_ptrs = Vec::with_capacity(n_exp);
        let mut s_ptrs = Vec::with_capacity(n_exp);
        let mut m_ptrs = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let mut raw = vec![0u8; n_out * rb];
            for b in raw.chunks_mut(144) {
                for x in b.iter_mut() {
                    *x = (rng() >> 3) as u8;
                }
                b[0..2].copy_from_slice(&f16::from_f32(0.01 + (rng() % 30) as f32 * 1e-4).to_le_bytes());
                b[2..4].copy_from_slice(&f16::from_f32(0.004 + (rng() % 15) as f32 * 1e-4).to_le_bytes());
            }
            for r in 0..n_out {
                ops::dequant_gguf_row(
                    GgmlType::Q4K,
                    &raw[r * rb..(r + 1) * rb],
                    &mut wdq_all[e][r * n_in..(r + 1) * n_in],
                )?;
            }
            let src_d = tllm_cuda::quant::upload_padded(&s, &raw)?;
            let mut q4 = s.alloc_zeros::<u8>(shape.q4_bytes)?;
            let mut sc = s.alloc_zeros::<u8>(shape.scales_bytes)?;
            let mut mn = s.alloc_zeros::<u8>(shape.mins_bytes)?;
            let total_slabs = ((n_in / 16) * (shape.n_pad / 64)) as u32;
            let cfg =
                LaunchConfig { grid_dim: (total_slabs.div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let (ki, nri, npi) = (n_in as i32, n_out as i32, shape.n_pad as i32);
            let mut lb = s.launch_builder(&rep_q4k);
            lb.arg(&mut q4).arg(&mut sc).arg(&mut mn).arg(&src_d).arg(&ki).arg(&nri).arg(&npi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { lb.launch(cfg) }?;
            q_ptrs.push(q4.device_ptr(&s).0);
            s_ptrs.push(sc.device_ptr(&s).0);
            m_ptrs.push(mn.device_ptr(&s).0);
            q4_b.push(q4);
            sc_b.push(sc);
            mn_b.push(mn);
        }
        let qp_d = s.clone_htod(&q_ptrs)?;
        let sp_d = s.clone_htod(&s_ptrs)?;
        let mp_d = s.clone_htod(&m_ptrs)?;
        let eids: Vec<u32> = (0..m_tok * top_k).map(|i| ((i * 3 + 1) % n_exp) as u32).collect();
        let rw: Vec<f32> = (0..m_tok * top_k).map(|i| 0.25 + (i % 4) as f32 * 0.2).collect();
        let eids_d = s.clone_htod(&eids)?;
        let rw_d = s.clone_htod(&rw)?;
        let a_f16: Vec<f16> = (0..m_tok * n_in).map(|_| f16::from_f32((rng() % 2001) as f32 / 1000.0 - 1.0)).collect();
        let a_d = s.clone_htod(bytemuck_f16(&a_f16))?;
        let mut y_d = s.alloc_zeros::<f32>(m_tok * n_out)?;
        let cfg = LaunchConfig {
            grid_dim: ((shape.n_pad / 64) as u32, (m_tok * top_k) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ki, ni, tki, xpp) = (n_in as i32, n_out as i32, top_k as i32, 0i32);
        let mut lb = s.launch_builder(&moe_acc);
        lb.arg(&mut y_d)
            .arg(&a_d)
            .arg(&qp_d)
            .arg(&sp_d)
            .arg(&mp_d)
            .arg(&eids_d)
            .arg(&rw_d)
            .arg(&ki)
            .arg(&ni)
            .arg(&tki)
            .arg(&xpp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
        let y = s.clone_dtoh(&y_d)?;
        let (mut e2, mut r2) = (0f64, 0f64);
        for tok in 0..m_tok {
            for c in 0..n_out {
                let mut want = 0f64;
                for sl in 0..top_k {
                    let e = eids[tok * top_k + sl] as usize;
                    let w = rw[tok * top_k + sl] as f64;
                    let dot: f64 =
                        (0..n_in).map(|k| a_f16[tok * n_in + k].to_f64() * wdq_all[e][c * n_in + k] as f64).sum();
                    want += w * dot;
                }
                let got = y[tok * n_out + c] as f64;
                e2 += (got - want).powi(2);
                r2 += want * want;
            }
        }
        let rel = (e2 / r2.max(1e-12)).sqrt();
        assert!(rel < 3e-3, "W4 MoE grouped Q4K: rel rms {rel:.3e}");
        println!("verify TLLM-W4 MoE pair Q4K (n_exp=8, top_k=2, m=4, n_out=70): OK (rel rms {rel:.3e})");

        // 1b. Verify true grouped-by-expert BM=16 Tensor-Core MoE (`tllm_w4_moe_sort` + `tllm_w4_moe_grp_aff_acc`).
        let moe_sort = m_moe.load_function("tllm_w4_moe_sort")?;
        let moe_grp = m_moe.load_function("tllm_w4_moe_grp_aff_acc")?;
        let n_pairs = m_tok * top_k;
        let max_tiles = n_exp + n_pairs.div_ceil(16) + 1;
        let mut perm_d = s.alloc_zeros::<u32>(n_pairs)?;
        let mut tiles_d = s.alloc_zeros::<u32>(max_tiles * 4)?;
        let mut tmeta_d = s.alloc_zeros::<u32>(1)?;
        let (nei, npi, tmi) = (n_exp as i32, n_pairs as i32, 16i32);
        let mut slb = s.launch_builder(&moe_sort);
        slb.arg(&mut perm_d).arg(&mut tiles_d).arg(&mut tmeta_d).arg(&eids_d).arg(&nei).arg(&npi).arg(&tmi);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { slb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        let mut yg_d = s.alloc_zeros::<f32>(m_tok * n_out)?;
        let gcfg = LaunchConfig {
            grid_dim: ((shape.n_pad / 64) as u32, max_tiles as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut glb = s.launch_builder(&moe_grp);
        glb.arg(&mut yg_d)
            .arg(&a_d)
            .arg(&tiles_d)
            .arg(&tmeta_d)
            .arg(&perm_d)
            .arg(&qp_d)
            .arg(&sp_d)
            .arg(&mp_d)
            .arg(&rw_d)
            .arg(&ki)
            .arg(&ni)
            .arg(&tki)
            .arg(&xpp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { glb.launch(gcfg) }?;
        let yg = s.clone_dtoh(&yg_d)?;
        let (mut ge2, mut gr2) = (0f64, 0f64);
        for i in 0..m_tok * n_out {
            let (got, want) = (yg[i] as f64, y[i] as f64);
            ge2 += (got - want).powi(2);
            gr2 += want * want;
        }
        let grel = (ge2 / gr2.max(1e-12)).sqrt();
        assert!(grel < 1e-4, "W4 MoE BM=16 grouped vs pair: rel rms {grel:.3e}");
        println!("verify TLLM-W4 MoE BM=16 grouped Q4K (vs pair ref): OK (rel rms {grel:.3e})");
    }

    // 2. Verify TLLM-W8 Tensor-Core (Q8_0 repack + m16_at, unaligned n_out=70, m=1, 4, 16, 32).
    {
        let (n_in, n_out) = (512usize, 70usize);
        let n_pad = n_out.div_ceil(64) * 64;
        let rep_w8 = m_w8.load_function("tllm_repack_q8_0_w8")?;
        let f_m16 = m_w8.load_function("tllm_w8a16_m16_at")?;
        let f_m32 = m_w8.load_function("tllm_w8a16_m32_at")?;
        let rb = GgmlType::Q8_0.bytes_for(n_in as u64);
        let mut raw = vec![0u8; n_out * rb];
        for b in raw.chunks_mut(34) {
            for x in b.iter_mut() {
                *x = (rng() >> 3) as u8;
            }
            b[0..2].copy_from_slice(&f16::from_f32(0.01 + (rng() % 50) as f32 * 1e-4).to_le_bytes());
        }
        let mut wdq = vec![0f32; n_in * n_out];
        for r in 0..n_out {
            ops::dequant_gguf_row(GgmlType::Q8_0, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
        }
        let src_d = tllm_cuda::quant::upload_padded(&s, &raw)?;
        let mut q8_d = s.alloc_zeros::<u8>((n_in / 16) * (n_pad / 64) * 64 * 16)?;
        let mut s_d = s.alloc_zeros::<u8>((n_in / 32) * (n_pad / 64) * 8 * 16)?;
        let total_slabs = ((n_in / 16) * (n_pad / 64)) as u32;
        let cfg =
            LaunchConfig { grid_dim: (total_slabs.div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (ki, nri, npi) = (n_in as i32, n_out as i32, n_pad as i32);
        let mut lb = s.launch_builder(&rep_w8);
        lb.arg(&mut q8_d).arg(&mut s_d).arg(&src_d).arg(&ki).arg(&nri).arg(&npi);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;

        for &m in &[1usize, 4, 16, 32] {
            let a_f16: Vec<f16> = (0..m * n_in).map(|_| f16::from_f32((rng() % 2001) as f32 / 1000.0 - 1.0)).collect();
            let a_d = s.clone_htod(bytemuck_f16(&a_f16))?;
            let mut y_d = s.alloc_zeros::<f32>(m * n_out)?;
            let f = if m <= 16 { &f_m16 } else { &f_m32 };
            let sk = 4usize;
            let kg = (n_in / 32).div_ceil(sk).div_ceil(4) * 4;
            let eff_sk = (n_in / 32).div_ceil(kg);
            let kcfg = LaunchConfig {
                grid_dim: ((n_pad / 64) as u32, eff_sk as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 16384,
            };
            let (mi, kgi) = (m as i32, kg as i32);
            let mut klb = s.launch_builder(f);
            klb.arg(&mut y_d).arg(&a_d).arg(&q8_d).arg(&s_d).arg(&mi).arg(&ki).arg(&nri).arg(&kgi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { klb.launch(kcfg) }?;
            let y = s.clone_dtoh(&y_d)?;
            let (mut e2, mut r2) = (0f64, 0f64);
            for r in 0..m {
                for c in 0..n_out {
                    let want: f64 = (0..n_in).map(|k| a_f16[r * n_in + k].to_f64() * wdq[c * n_in + k] as f64).sum();
                    let got = y[r * n_out + c] as f64;
                    e2 += (got - want).powi(2);
                    r2 += want * want;
                }
            }
            let rel = (e2 / r2.max(1e-12)).sqrt();
            assert!(rel < 3e-3, "W8 Q8_0 m={m}: rel rms {rel:.3e}");
        }
        println!("verify TLLM-W8 Tensor-Core Q8_0 (n_out=70, m=1..32): OK");
    }

    // 3. Benchmark Q8_0 TLLM-W8 bandwidth on representative 6656x19968 & 6656x4096 (Glimmer/Gemma/Ripple shapes).
    {
        let shapes = [(6656usize, 19968usize), (19968, 6656), (6656, 4096), (4096, 6656)];
        let f_m16 = m_w8.load_function("tllm_w8a16_m16_at")?;
        let mut bufs = Vec::new();
        let mut tot_bytes = 0usize;
        for &(k, n) in &shapes {
            let n_pad = n.div_ceil(64) * 64;
            let q8 = s.alloc_zeros::<u8>((k / 16) * (n_pad / 64) * 64 * 16)?;
            let sc = s.alloc_zeros::<u8>((k / 32) * (n_pad / 64) * 8 * 16)?;
            tot_bytes += q8.len() + sc.len();
            bufs.push((k, n, n_pad, q8, sc));
        }
        for &m in &[1usize, 4, 8, 16] {
            let a_d = s.alloc_zeros::<u8>(m * 19968 * 2)?;
            let mut y_d = s.alloc_zeros::<f32>(m * 19968)?;
            let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for (k, n, n_pad, q8, sc) in &bufs {
                let sk = if *n_pad >= 16384 { 2 } else { 4 };
                let kg = (*k / 32).div_ceil(sk).div_ceil(4) * 4;
                let eff_sk = (*k / 32).div_ceil(kg);
                let kcfg = LaunchConfig {
                    grid_dim: ((*n_pad / 64) as u32, eff_sk as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 16384,
                };
                let (mi, ki, ni, kgi) = (m as i32, *k as i32, *n as i32, kg as i32);
                let mut lb = s.launch_builder(&f_m16);
                lb.arg(&mut y_d).arg(&a_d).arg(q8).arg(sc).arg(&mi).arg(&ki).arg(&ni).arg(&kgi);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(kcfg) }?;
            }
            let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            e1.synchronize()?;
            let ms = e0.elapsed_ms(&e1)? as f64;
            println!(
                "bench TLLM-W8 m={m:2}: {:.1} MB in {:.3} ms => {:.0} GB/s ({:.1}% of 710)",
                tot_bytes as f64 / 1e6,
                ms,
                tot_bytes as f64 / ms / 1e6,
                (tot_bytes as f64 / ms / 1e6) / 710.0 * 100.0
            );
        }
    }
    Ok(())
}
