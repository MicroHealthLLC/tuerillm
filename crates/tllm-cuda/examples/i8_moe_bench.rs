//! Verify + benchmark `TLLM-INT8` Grouped-by-Expert Tensor-Core MoE (`tllm_int8_moe.cu`).
//!   i8_moe_bench <i8_marlin_ptx> <i8_moe_ptx>

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use half::f16;
use tllm_core::ops;
use tllm_cuda::ptx::Kernels;
use tllm_gguf::GgmlType;

fn act_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xb, ob) in x.chunks(32).zip(out.chunks_mut(32)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for (v, o) in xb.iter().zip(ob.iter_mut()) {
            let sc = v * id;
            let q = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 }.clamp(-127, 127);
            *o = q as f32 * d;
        }
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ptx_d = std::fs::read_to_string(args.first().context("usage: i8_moe_bench <marlin.ptx> <moe.ptx>")?)?;
    let ptx_m = std::fs::read_to_string(args.get(1).context("missing moe.ptx")?)?;
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    let mod_d = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&ptx_d))?;
    let mod_m = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&ptx_m))?;
    let f_sort = mod_m.load_function("tllm_i8_moe_sort")?;

    let mut st = 0x9e37_79b9u64;
    let mut rng = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 33) as u32
    };

    let cases = [
        (GgmlType::Q8_0, "tllm_repack_q8_0_i8tc", "tllm_i8_moe_q8_0_acc", 0usize),
        (GgmlType::Q4K, "tllm_repack_q4k_i8tc", "tllm_i8_moe_q4k_acc", 1),
        (GgmlType::IQ3S, "tllm_repack_iq3s_i8tc", "tllm_i8_moe_iq3s_acc", 2),
        (GgmlType::IQ3XXS, "tllm_repack_iq3xxs_i8tc", "tllm_i8_moe_iq3xxs_acc", 3),
        (GgmlType::IQ4XS, "tllm_repack_iq4xs_i8tc", "tllm_i8_moe_iq4xs_acc", 4),
        (GgmlType::IQ2XXS, "tllm_repack_iq2xxs_p3_i8tc", "tllm_i8_moe_iq2xxs_acc", 5),
        (GgmlType::IQ2XS, "tllm_repack_iq2xs_p3_i8tc", "tllm_i8_moe_iq2_acc", 6),
        (GgmlType::IQ2S, "tllm_repack_iq2s_p3_i8tc", "tllm_i8_moe_iq2_acc", 6),
        (GgmlType::Q2K, "tllm_repack_q2k_i8tc", "tllm_i8_moe_q2k_acc", 7),
        (GgmlType::Q3K, "tllm_repack_q3k_i8tc", "tllm_i8_moe_q3k_acc", 8),
        (GgmlType::IQ1S, "tllm_repack_iq1s_i8tc", "tllm_i8_moe_iq1s_acc", 9),
        (GgmlType::IQ1M, "tllm_repack_iq1m_i8tc", "tllm_i8_moe_iq1m_acc", 10),
        (GgmlType::Q2_0, "tllm_repack_q2_0_i8tc", "tllm_i8_moe_q2_0_acc", 11),
        (GgmlType::NVFP4, "tllm_repack_nvfp4_i8tc", "tllm_i8_moe_nvfp4_acc", 12),
        (GgmlType::Q5_0, "tllm_repack_q5_0_i8tc", "tllm_i8_moe_q5_0_acc", 13),
        (GgmlType::Q1_0, "tllm_repack_q1_0_i8tc", "tllm_i8_moe_q1_0_acc", 14),
        (GgmlType::Q5K, "tllm_repack_q5k_i8tc", "tllm_i8_moe_q5k_acc", 15),
        (GgmlType::Q6K, "tllm_repack_q6k_i8tc", "tllm_i8_moe_q6k_acc", 16),
        (GgmlType::Q4_0, "tllm_repack_q4_0_i8tc", "tllm_i8_moe_q4_0_acc", 17),
        (GgmlType::IQ4NL, "tllm_repack_iq4nl_i8tc", "tllm_i8_moe_iq4nl_acc", 18),
        (GgmlType::MXFP4, "tllm_repack_mxfp4_i8tc", "tllm_i8_moe_mxfp4_acc", 19),
    ];

    for (ty, rep_name, moe_name, kind) in cases {
        let (n_in, n_out, n_exp, top_k, m_tok) = (512usize, 70usize, 8usize, 2usize, 12usize);
        let n_pad = n_out.div_ceil(64) * 64;
        let (kg, sb, nb) = (n_in / 32, n_in / 256, n_pad / 64);
        let (b0, b1, b2) = match kind {
            0 => (kg * nb * 128 * 16, kg * nb * 8 * 16, 0),
            1 => (kg * nb * 64 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
            7 => (kg * nb * 32 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
            8 => (kg * nb * 32 * 16, kg * nb * 32 * 8, (kg + sb) * nb * 8 * 16),
            5 | 6 | 9 | 10 => (kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            11 => (kg * nb * 32 * 16, (kg / 2) * nb * 8 * 16, 0),
            12 => (kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            13 => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, 0),
            14 => (kg * nb * 32 * 8, (kg / 4) * nb * 8 * 16, 0),
            15 => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, sb * nb * 16 * 16),
            16 => (kg * nb * (64 * 16 + 32 * 16), kg * nb * 8 * 16, sb * nb * 8 * 16),
            17 | 18 => (kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            19 => (kg * nb * 64 * 16, kg * nb * 8 * 8, 0),
            _ => (kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
        };
        let f_rep = mod_d.load_function(rep_name)?;
        let f_moe = mod_m.load_function(moe_name)?;
        let (_, bb) = ty.block();
        let rb = ty.bytes_for(n_in as u64);
        let mut wdq_all = vec![vec![0f32; n_in * n_out]; n_exp];
        let (mut p0_v, mut p1_v, mut p2_v) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ptr0, mut ptr1, mut ptr2) = (Vec::new(), Vec::new(), Vec::new());
        let total_g = (kg * nb) as u32;
        let (ki, nri, npi) = (n_in as i32, n_out as i32, n_pad as i32);
        for e in 0..n_exp {
            let mut raw = vec![0u8; n_out * rb];
            for b in raw.chunks_mut(bb as usize) {
                for x in b.iter_mut() {
                    *x = (rng() >> 3) as u8;
                }
                if ty == GgmlType::NVFP4 {
                    for sb_b in &mut b[0..4] {
                        *sb_b = if (rng() & 15) == 0 { 0x7f } else { (0x20 + (rng() % 40)) as u8 };
                    }
                } else if ty != GgmlType::IQ1M {
                    b[0..2].copy_from_slice(&f16::from_f32(0.01 + (rng() % 40) as f32 * 1e-4).to_le_bytes());
                }
                if ty == GgmlType::Q4K || ty == GgmlType::Q5K {
                    b[2..4].copy_from_slice(&f16::from_f32(0.004 + (rng() % 15) as f32 * 1e-4).to_le_bytes());
                } else if ty == GgmlType::Q2K {
                    b[80..82].copy_from_slice(&f16::from_f32(0.01 + (rng() % 40) as f32 * 1e-4).to_le_bytes());
                    b[82..84].copy_from_slice(&f16::from_f32(0.004 + (rng() % 15) as f32 * 1e-4).to_le_bytes());
                } else if ty == GgmlType::Q3K {
                    b[108..110].copy_from_slice(&f16::from_f32(0.01 + (rng() % 40) as f32 * 1e-4).to_le_bytes());
                } else if ty == GgmlType::Q6K {
                    b[208..210].copy_from_slice(&f16::from_f32(0.01 + (rng() % 40) as f32 * 1e-4).to_le_bytes());
                } else if ty == GgmlType::MXFP4 {
                    b[0] = (120 + (rng() % 12)) as u8;
                } else if ty == GgmlType::IQ1M {
                    let db = f16::from_f32(0.01 + (rng() % 40) as f32 * 1e-4).to_bits();
                    for i in 0..4 {
                        let lo = u16::from_le_bytes([b[48 + i * 2], b[49 + i * 2]]) & 0x0FFF;
                        b[48 + i * 2..50 + i * 2]
                            .copy_from_slice(&(lo | (((db >> (i * 4)) & 0xF) << 12)).to_le_bytes());
                    }
                }
            }
            for r in 0..n_out {
                ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut wdq_all[e][r * n_in..(r + 1) * n_in])?;
            }
            let src_d = tllm_cuda::quant::upload_padded(&s, &raw)?;
            let mut p0 = s.alloc_zeros::<u8>(b0)?;
            let mut p1 = s.alloc_zeros::<u8>(b1)?;
            let mut p2 = (b2 > 0).then(|| s.alloc_zeros::<u8>(b2)).transpose()?;
            let mut lb = s.launch_builder(&f_rep);
            lb.arg(&mut p0).arg(&mut p1);
            if let Some(ref mut d) = p2 {
                lb.arg(d);
            }
            lb.arg(&src_d).arg(&ki).arg(&nri).arg(&npi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (total_g.div_ceil(4), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
            ptr0.push(p0.device_ptr(&s).0);
            ptr1.push(p1.device_ptr(&s).0);
            ptr2.push(p2.as_ref().map_or(0, |d| d.device_ptr(&s).0));
            p0_v.push(p0);
            p1_v.push(p1);
            p2_v.push(p2);
        }
        let d_ptr0 = s.clone_htod(&ptr0)?;
        let d_ptr1 = s.clone_htod(&ptr1)?;
        let d_ptr2 = s.clone_htod(&ptr2)?;
        let n_pairs = m_tok * top_k;
        // Skew routing so multiple tokens share experts across BM=16 tiles!
        let eids: Vec<u32> = (0..n_pairs).map(|i| ((i * 5 + 1) % n_exp) as u32).collect();
        let rw: Vec<f32> = (0..n_pairs).map(|i| 0.2 + (i % 5) as f32 * 0.15).collect();
        let d_eids = s.clone_htod(&eids)?;
        let d_rw = s.clone_htod(&rw)?;
        let mut d_perm = s.alloc_zeros::<u32>(n_pairs)?;
        let max_tiles = n_exp + n_pairs.div_ceil(16) + 1;
        let mut d_tiles = s.alloc_zeros::<u32>(max_tiles * 4)?;
        let mut d_tmeta = s.alloc_zeros::<u32>(4)?;
        let (nei, npi_s, tmi) = (n_exp as i32, n_pairs as i32, 16i32);
        let mut slb = s.launch_builder(&f_sort);
        slb.arg(&mut d_perm).arg(&mut d_tiles).arg(&mut d_tmeta).arg(&d_eids).arg(&nei).arg(&npi_s).arg(&tmi);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { slb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;

        let x: Vec<f32> = (0..m_tok * n_in).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect();
        let xd = s.clone_htod(&x)?;
        let mut act = s.alloc_zeros::<u8>(m_tok * (n_in / 32) * 40)?;
        k.quantize_act_q8(&mut act, &xd, (m_tok * (n_in / 32)) as u32)?;
        let mut yd = s.alloc_zeros::<f32>(m_tok * n_out)?;
        let (tki, xpp) = (top_k as i32, 0i32);
        let mut mlb = s.launch_builder(&f_moe);
        mlb.arg(&mut yd)
            .arg(&act)
            .arg(&d_tiles)
            .arg(&d_tmeta)
            .arg(&d_perm)
            .arg(&d_ptr0)
            .arg(&d_ptr1)
            .arg(&d_ptr2)
            .arg(&d_rw)
            .arg(&ki)
            .arg(&nri)
            .arg(&tki)
            .arg(&xpp);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe {
            mlb.launch(LaunchConfig {
                grid_dim: (nb as u32, max_tiles as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 1024 * 4,
            })
        }?;
        let y = s.clone_dtoh(&yd)?;
        let (mut e2, mut r2) = (0f64, 0f64);
        for tok in 0..m_tok {
            let xq = act_roundtrip(&x[tok * n_in..(tok + 1) * n_in]);
            for c in 0..n_out {
                let mut want = 0f64;
                for sl in 0..top_k {
                    let e = eids[tok * top_k + sl] as usize;
                    let w = rw[tok * top_k + sl] as f64;
                    let dot: f64 = (0..n_in).map(|kk| xq[kk] as f64 * wdq_all[e][c * n_in + kk] as f64).sum();
                    want += w * dot;
                }
                let got = y[tok * n_out + c] as f64;
                e2 += (got - want).powi(2);
                r2 += want * want;
            }
        }
        let rel = (e2 / r2.max(1e-12)).sqrt();
        assert!(rel < 1e-3, "i8_moe {ty:?}: rel rms {rel:.3e}");
        println!("verify TLLM-INT8-MoE {ty:<7?} (BM=16 grouped, n_out=70, 24 pairs, acc=true): OK (rel={rel:.2e})");
    }

    // Benchmark Q4_K / Q8_0 / IQ3_S realistic MoE layer (K=4096, N=1536, 128 experts, top_k=8, M=1..32).
    for (ty, kind, name) in [
        (GgmlType::Q4K, 1usize, "tllm_i8_moe_q4k"),
        (GgmlType::Q8_0, 0, "tllm_i8_moe_q8_0"),
        (GgmlType::IQ3S, 2, "tllm_i8_moe_iq3s"),
    ] {
        let (ni, no, n_exp, top_k) = (4096usize, 1536usize, 64usize, 8usize);
        let np = no.div_ceil(64) * 64;
        let (kg, sb, nb) = (ni / 32, ni / 256, np / 64);
        let (b0, b1, b2) = match kind {
            0 => (kg * nb * 128 * 16, kg * nb * 8 * 16, 0),
            1 => (kg * nb * 64 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
            7 => (kg * nb * 32 * 16, kg * nb * 8 * 16, sb * nb * 16 * 16),
            8 => (kg * nb * 32 * 16, kg * nb * 32 * 8, (kg + sb) * nb * 8 * 16),
            5 | 6 | 9 | 10 => (kg * nb * (32 * 16 + 32 * 8), kg * nb * 8 * 8, sb * nb * 8 * 16),
            11 => (kg * nb * 32 * 16, (kg / 2) * nb * 8 * 16, 0),
            12 => (kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            13 => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, 0),
            14 => (kg * nb * 32 * 8, (kg / 4) * nb * 8 * 16, 0),
            15 => (kg * nb * (64 * 16 + 32 * 8), kg * nb * 8 * 16, sb * nb * 16 * 16),
            16 => (kg * nb * (64 * 16 + 32 * 16), kg * nb * 8 * 16, sb * nb * 8 * 16),
            17 | 18 => (kg * nb * 64 * 16, kg * nb * 8 * 16, 0),
            19 => (kg * nb * 64 * 16, kg * nb * 8 * 8, 0),
            _ => (kg * nb * 64 * 16, kg * nb * 8 * 8, sb * nb * 8 * 16),
        };
        // Allocate distinct DRAM buffers per expert (zero L2 aliasing) for true cold-DRAM BW!
        let (mut p0_bufs, mut p1_bufs, mut p2_bufs) =
            (Vec::with_capacity(n_exp), Vec::with_capacity(n_exp), Vec::with_capacity(n_exp));
        let (mut ptr0, mut ptr1, mut ptr2) =
            (Vec::with_capacity(n_exp), Vec::with_capacity(n_exp), Vec::with_capacity(n_exp));
        for _ in 0..n_exp {
            let p0 = s.alloc_zeros::<u8>(b0)?;
            let p1 = s.alloc_zeros::<u8>(b1)?;
            let p2 = s.alloc_zeros::<u8>(b2.max(16))?;
            ptr0.push(p0.device_ptr(&s).0);
            ptr1.push(p1.device_ptr(&s).0);
            ptr2.push(p2.device_ptr(&s).0);
            p0_bufs.push(p0);
            p1_bufs.push(p1);
            p2_bufs.push(p2);
        }
        let d_ptr0 = s.clone_htod(&ptr0)?;
        let d_ptr1 = s.clone_htod(&ptr1)?;
        let d_ptr2 = s.clone_htod(&ptr2)?;
        let f_moe = mod_m.load_function(name)?;
        println!(
            "\nbench MoE {ty:?} (K={ni}, N={no}, E={n_exp}, top_k={top_k}, {:.2} MB/expert):",
            (b0 + b1 + b2) as f64 / 1e6
        );
        for &m_tok in &[1usize, 4, 16, 32] {
            let n_pairs = m_tok * top_k;
            let eids: Vec<u32> = (0..n_pairs).map(|i| ((i * 7) % n_exp) as u32).collect();
            let uniq = eids.iter().copied().collect::<std::collections::BTreeSet<_>>().len();
            let d_eids = s.clone_htod(&eids)?;
            let d_rw = s.alloc_zeros::<f32>(n_pairs)?;
            let mut d_perm = s.alloc_zeros::<u32>(n_pairs)?;
            let max_tiles = n_exp + n_pairs.div_ceil(16) + 1;
            let mut d_tiles = s.alloc_zeros::<u32>(max_tiles * 4)?;
            let mut d_tmeta = s.alloc_zeros::<u32>(4)?;
            let (nei, npi_s, tmi) = (n_exp as i32, n_pairs as i32, 16i32);
            let mut slb = s.launch_builder(&f_sort);
            slb.arg(&mut d_perm).arg(&mut d_tiles).arg(&mut d_tmeta).arg(&d_eids).arg(&nei).arg(&npi_s).arg(&tmi);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { slb.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
            let act = s.alloc_zeros::<u8>(m_tok * (ni / 32) * 40)?;
            let mut yd = s.alloc_zeros::<f32>(n_pairs * no)?;
            let (ki, nri, tki, xpp) = (ni as i32, no as i32, top_k as i32, 0i32);
            let cfg = LaunchConfig {
                grid_dim: (nb as u32, max_tiles as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 3 * 1024 * 4,
            };
            let mut w = s.launch_builder(&f_moe);
            w.arg(&mut yd)
                .arg(&act)
                .arg(&d_tiles)
                .arg(&d_tmeta)
                .arg(&d_perm)
                .arg(&d_ptr0)
                .arg(&d_ptr1)
                .arg(&d_ptr2)
                .arg(&d_rw)
                .arg(&ki)
                .arg(&nri)
                .arg(&tki)
                .arg(&xpp);
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
            unsafe { w.launch(cfg) }?;
            let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..16 {
                let mut lb = s.launch_builder(&f_moe);
                lb.arg(&mut yd)
                    .arg(&act)
                    .arg(&d_tiles)
                    .arg(&d_tmeta)
                    .arg(&d_perm)
                    .arg(&d_ptr0)
                    .arg(&d_ptr1)
                    .arg(&d_ptr2)
                    .arg(&d_rw)
                    .arg(&ki)
                    .arg(&nri)
                    .arg(&tki)
                    .arg(&xpp);
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                unsafe { lb.launch(cfg) }?;
            }
            let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            e1.synchronize()?;
            let ms = e0.elapsed_ms(&e1)? as f64 / 16.0;
            let eff_bytes = (uniq * (b0 + b1 + b2)) as f64 / 1e6;
            println!(
                "  M={m_tok:2} ({n_pairs:3} pairs, {uniq:2} uniq exp): {ms:.3} ms  (unique-expert BW {:.0} GB/s)",
                eff_bytes / ms
            );
        }
    }
    Ok(())
}
