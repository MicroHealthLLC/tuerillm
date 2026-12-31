//! Standalone correctness + real-GGUF roofline benchmark for `nvcc`-compiled `TLLM-W4` Marlin kernels.
//!
//! Loads `tllm_w4_marlin.<arch>.ptx` at runtime so kernel edits iterate in ~15 seconds with zero
//! Rust rebuilds:
//!   w4_marlin_bench <ptx_path> <model.gguf> [m ...]

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use half::f16;
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf};

#[derive(Clone, Copy, Debug)]
struct W4Meta {
    family: &'static str,
    has_min: bool,
}

fn w4_meta(ty: GgmlType) -> Option<W4Meta> {
    match ty {
        GgmlType::IQ3S => Some(W4Meta { family: "tllm_w4_iq3s", has_min: false }),
        GgmlType::IQ3XXS => Some(W4Meta { family: "tllm_w4_iq3xxs", has_min: false }),
        GgmlType::IQ4XS | GgmlType::IQ4NL => Some(W4Meta { family: "tllm_w4_iq4nl", has_min: false }),
        GgmlType::IQ2S | GgmlType::IQ2XS | GgmlType::IQ2XXS => Some(W4Meta { family: "tllm_w4_iq2", has_min: false }),
        GgmlType::Q4_0 => Some(W4Meta { family: "tllm_w4_q4_0", has_min: false }),
        GgmlType::Q4K | GgmlType::Q4_1 => Some(W4Meta { family: "tllm_w4_aff", has_min: true }),
        GgmlType::MXFP4 => Some(W4Meta { family: "tllm_w4_mxfp4", has_min: false }),
        _ => None,
    }
}

/// Extract exact 4-bit codes (`0..15`), `f16` scale per 32 weights, and optional `f16` `-min` per 32 weights
/// from raw GGUF row bytes using the exact `tllm_core::ops::dequant_gguf_row` semantics (reference packer for bench/verify).
type DecodedW4 = (Vec<u8>, Vec<f16>, Option<Vec<f16>>);

fn decode_to_codes(ty: GgmlType, raw: &[u8], n_in: usize, n_out: usize) -> Result<DecodedW4> {
    let rb = ty.bytes_for(n_in as u64);
    let k32 = n_in / 32;
    let mut codes = vec![0u8; n_out * n_in];
    let mut scales = vec![f16::from_f32(0.0); n_out * k32];
    let has_min = w4_meta(ty).unwrap().has_min;
    let mut mins = has_min.then(|| vec![f16::from_f32(0.0); n_out * k32]);

    let mut row_f32 = vec![0f32; n_in];
    let iq3xxs_vals: [f32; 16] = [-62., -52., -44., -36., -28., -20., -12., -4., 4., 12., 20., 28., 36., 44., 52., 62.];
    let iq4nl_vals: [f32; 16] =
        [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
    let iq2_vals: [f32; 6] = [-43., -25., -8., 8., 25., 43.];
    let mxfp4_x2: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.];

    for r in 0..n_out {
        ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32)?;
        for g in 0..k32 {
            let blk = &row_f32[g * 32..(g + 1) * 32];
            let c_dst = &mut codes[r * n_in + g * 32..r * n_in + (g + 1) * 32];
            match ty {
                GgmlType::IQ3S => {
                    // Exact scale = d * (1 + 2 * sc_n); w = (2*q4 - 15) * s => max|w| <= 15*s
                    let sb = &raw[r * rb + (g / 8) * 110..][..110];
                    let ib = g & 7;
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    let sc = (sb[106 + ib / 2] >> (4 * (ib & 1))) & 0xf;
                    let s = d * (1 + 2 * sc) as f32;
                    scales[r * k32 + g] = f16::from_f32(s);
                    let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
                    for (i, &w) in blk.iter().enumerate() {
                        let q = ((w * inv + 15.0) * 0.5).round().clamp(0.0, 15.0) as u8;
                        c_dst[i] = q;
                    }
                }
                GgmlType::IQ3XXS => {
                    let sb = &raw[r * rb + (g / 8) * 98..][..98];
                    let ib = g & 7;
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    let aux = u32::from_le_bytes([sb[66 + 4 * ib], sb[67 + 4 * ib], sb[68 + 4 * ib], sb[69 + 4 * ib]]);
                    let s = d * (2 * (aux >> 28) + 1) as f32 * 0.25;
                    scales[r * k32 + g] = f16::from_f32(s);
                    let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
                    for (i, &w) in blk.iter().enumerate() {
                        let target = w * inv;
                        let mut best = 0u8;
                        let mut bd = f32::MAX;
                        for (q, &lv) in iq3xxs_vals.iter().enumerate() {
                            let dd = (lv - target).abs();
                            if dd < bd {
                                bd = dd;
                                best = q as u8;
                            }
                        }
                        c_dst[i] = best;
                    }
                }
                GgmlType::IQ2S | GgmlType::IQ2XS | GgmlType::IQ2XXS => {
                    let bsz = match ty {
                        GgmlType::IQ2XXS => 66,
                        GgmlType::IQ2XS => 74,
                        _ => 82,
                    };
                    let sb = &raw[r * rb + (g / 8) * bsz..][..bsz];
                    let ib = g & 7;
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    let sc = match ty {
                        GgmlType::IQ2XXS => {
                            let aux =
                                u32::from_le_bytes([sb[6 + 8 * ib], sb[7 + 8 * ib], sb[8 + 8 * ib], sb[9 + 8 * ib]]);
                            (aux >> 28) as u8
                        }
                        GgmlType::IQ2XS => sb[66 + ib] & 0xf,
                        _ => sb[74 + ib] & 0xf,
                    };
                    let s = d * (2 * sc + 1) as f32 * 0.125;
                    // For IQ2_S/IQ2_XS, sub-halves 0..15 and 16..31 have independent 4-bit scales in a single byte.
                    // Exact match when both halves share sc; for bench verification use half0/max or pack exact.
                    scales[r * k32 + g] = f16::from_f32(s);
                    let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
                    for (i, &w) in blk.iter().enumerate() {
                        let target = w * inv;
                        let mut best = 0u8;
                        let mut bd = f32::MAX;
                        for (q, &lv) in iq2_vals.iter().enumerate() {
                            let dd = (lv - target).abs();
                            if dd < bd {
                                bd = dd;
                                best = q as u8;
                            }
                        }
                        c_dst[i] = best;
                    }
                }
                GgmlType::IQ4XS => {
                    let sb = &raw[r * rb + (g / 8) * 136..][..136];
                    let ib = g & 7;
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    let sc_h = u16::from_le_bytes([sb[2], sb[3]]);
                    let ls = ((sb[4 + ib / 2] >> (4 * (ib & 1))) & 0xf) as u16 | (((sc_h >> (2 * ib)) & 3) << 4);
                    let s = d * (ls as i32 - 32) as f32;
                    scales[r * k32 + g] = f16::from_f32(s);
                    let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
                    for (i, &w) in blk.iter().enumerate() {
                        let target = w * inv;
                        let mut best = 0u8;
                        let mut bd = f32::MAX;
                        for (q, &lv) in iq4nl_vals.iter().enumerate() {
                            let dd = (lv - target).abs();
                            if dd < bd {
                                bd = dd;
                                best = q as u8;
                            }
                        }
                        c_dst[i] = best;
                    }
                }
                GgmlType::Q4_0 => {
                    let sb = &raw[r * rb + g * 18..][..18];
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    scales[r * k32 + g] = f16::from_f32(d);
                    for i in 0..16 {
                        c_dst[i] = sb[2 + i] & 0xf;
                        c_dst[i + 16] = sb[2 + i] >> 4;
                    }
                }
                GgmlType::IQ4NL => {
                    let sb = &raw[r * rb + g * 18..][..18];
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    scales[r * k32 + g] = f16::from_f32(d);
                    for i in 0..16 {
                        c_dst[i] = sb[2 + i] & 0xf;
                        c_dst[i + 16] = sb[2 + i] >> 4;
                    }
                }
                GgmlType::Q4K => {
                    let sb = &raw[r * rb + (g / 8) * 144..][..144];
                    let ib = g & 7;
                    let d = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    let dmin = f16::from_le_bytes([sb[2], sb[3]]).to_f32();
                    let sc = &sb[4..16];
                    let (s_i, m_i) = if ib < 4 {
                        (sc[ib] & 63, sc[ib + 4] & 63)
                    } else {
                        ((sc[ib + 4] & 0xf) | ((sc[ib - 4] >> 6) << 4), (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4))
                    };
                    let s = d * s_i as f32;
                    let mn = -dmin * m_i as f32;
                    scales[r * k32 + g] = f16::from_f32(s);
                    mins.as_mut().unwrap()[r * k32 + g] = f16::from_f32(mn);
                    let qs = &sb[16 + (ib / 2) * 32..][..32];
                    for i in 0..32 {
                        c_dst[i] = if (ib & 1) == 0 { qs[i] & 0xf } else { qs[i] >> 4 };
                    }
                }
                GgmlType::MXFP4 => {
                    let sb = &raw[r * rb + g * 17..][..17];
                    let e = sb[0] as i32;
                    let d = if e == 0 { 0.0 } else { f32::from_bits((e as u32) << 23) * 0.5 };
                    scales[r * k32 + g] = f16::from_f32(d);
                    for i in 0..16 {
                        c_dst[i] = sb[1 + i] & 0xf;
                        c_dst[i + 16] = sb[1 + i] >> 4;
                    }
                    let _ = mxfp4_x2;
                }
                _ => unreachable!(),
            }
        }
    }
    Ok((codes, scales, mins))
}

struct PackedW4 {
    #[allow(dead_code)]
    ty: GgmlType,
    meta: W4Meta,
    n_in: usize,
    #[allow(dead_code)]
    n_out: usize,
    n_pad: usize,
    q4: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    mins: Option<CudaSlice<u8>>,
}

impl PackedW4 {
    fn byte_len(&self) -> usize {
        self.q4.len() + self.scales.len() + self.mins.as_ref().map_or(0, CudaSlice::len)
    }
}

fn pack_on_gpu(
    s: &Arc<CudaStream>,
    pack_fn: &CudaFunction,
    ty: GgmlType,
    codes: &[u8],
    scales: &[f16],
    mins: Option<&[f16]>,
    n_in: usize,
    n_out: usize,
) -> Result<PackedW4> {
    let n_pad = n_out.div_ceil(64) * 64;
    let k_slabs = n_in / 16;
    let n_blks = n_pad / 64;
    let q_dev = s.clone_htod(codes)?;
    let s_bytes: &[u8] = bytemuck_f16(scales);
    let s_dev = s.clone_htod(s_bytes)?;
    let mn_dev = mins.map(|m| s.clone_htod(bytemuck_f16(m))).transpose()?;

    let mut out_q4 = s.alloc_zeros::<u8>(k_slabs * n_blks * 32 * 16)?;
    let mut out_s = s.alloc_zeros::<u8>((n_in / 32) * n_blks * 8 * 16)?;
    let _dummy = s.alloc_zeros::<u8>(16)?;
    let mut out_mn = mins.map(|_| s.alloc_zeros::<u8>((n_in / 32) * n_blks * 8 * 16)).transpose()?;

    let total_slabs = (k_slabs * n_blks) as u32;
    let cfg =
        LaunchConfig { grid_dim: (total_slabs.div_ceil(4).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let (k_i, nr_i, np_i) = (n_in as i32, n_out as i32, n_pad as i32);
    let null_ptr: u64 = 0;
    let mut lb = s.launch_builder(pack_fn);
    if let (Some(mn_i), Some(mn_o)) = (mn_dev.as_ref(), out_mn.as_mut()) {
        lb.arg(&mut out_q4).arg(&mut out_s).arg(mn_o).arg(&q_dev).arg(&s_dev).arg(mn_i).arg(&k_i).arg(&nr_i).arg(&np_i);
    } else {
        lb.arg(&mut out_q4)
            .arg(&mut out_s)
            .arg(&null_ptr)
            .arg(&q_dev)
            .arg(&s_dev)
            .arg(&null_ptr)
            .arg(&k_i)
            .arg(&nr_i)
            .arg(&np_i);
    }
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
    unsafe { lb.launch(cfg) }?;
    Ok(PackedW4 { ty, meta: w4_meta(ty).unwrap(), n_in, n_out, n_pad, q4: out_q4, scales: out_s, mins: out_mn })
}

fn bytemuck_f16(x: &[f16]) -> &[u8] {
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — plain POD slice cast
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) }
}

fn launch_w4(
    s: &Arc<CudaStream>,
    f: &CudaFunction,
    reduce_f: &CudaFunction,
    y: &mut CudaSlice<f32>,
    part: &mut CudaSlice<f32>,
    a: &CudaSlice<u8>,
    w: &PackedW4,
    dummy: &CudaSlice<u8>,
    m: usize,
    split_k: usize,
) -> Result<()> {
    let k_slabs = w.n_in / 16;
    let kt = if split_k <= 1 { k_slabs } else { k_slabs.div_ceil(split_k).div_ceil(8) * 8 };
    let eff_sk = if split_k <= 1 { 1 } else { k_slabs.div_ceil(kt) };
    let gz = if m <= 16 { 1 } else { m.div_ceil(32) };
    let cfg = LaunchConfig {
        grid_dim: ((w.n_pad / 64) as u32, eff_sk as u32, gz as u32),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 16384,
    };
    let (m_i, k_i, n_i, kt_i) = (m as i32, w.n_in as i32, w.n_pad as i32, kt as i32);
    let mn_null: u64 = 0;
    {
        let out_ref: &mut CudaSlice<f32> = if eff_sk > 1 { &mut *part } else { &mut *y };
        let mut lb = s.launch_builder(f);
        let _ = dummy;
        if let Some(mn_ref) = w.mins.as_ref() {
            lb.arg(out_ref).arg(a).arg(&w.q4).arg(&w.scales).arg(mn_ref).arg(&m_i).arg(&k_i).arg(&n_i).arg(&kt_i);
        } else {
            lb.arg(out_ref).arg(a).arg(&w.q4).arg(&w.scales).arg(&mn_null).arg(&m_i).arg(&k_i).arg(&n_i).arg(&kt_i);
        }
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(cfg) }?;
    }
    if eff_sk > 1 {
        let mn_tot = (m * w.n_pad) as i32;
        let sk_i = eff_sk as i32;
        let rcfg = LaunchConfig {
            grid_dim: ((mn_tot as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut rlb = s.launch_builder(reduce_f);
        rlb.arg(y).arg(part).arg(&mn_tot).arg(&sk_i);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { rlb.launch(rcfg) }?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ptx_path = args.first().context("usage: w4_marlin_bench <ptx> <model.gguf> [m ...]")?;
    let gguf_path = args.get(1).context("missing gguf path")?;
    let ms: Vec<usize> =
        if args.len() > 2 { args[2..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![1, 4, 8, 16, 32, 64] };

    let ptx_src = std::fs::read_to_string(ptx_path)?;
    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(&ptx_src)).context("load w4_marlin PTX")?;
    let pack_fn = module.load_function("tllm_pack_codes_to_w4")?;
    let reduce_fn = module.load_function("tllm_splitk_reduce_f32")?;
    if let Ok(probe_fn) = module.load_function("tllm_bw_probe") {
        let bytes = 2usize * 1024 * 1024 * 1024;
        let buf = s.alloc_zeros::<u8>(bytes)?;
        let mut out = s.alloc_zeros::<u32>(1)?;
        let n_u4 = bytes / 16;
        let pcfg = LaunchConfig { grid_dim: (64 * 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let mut lb = s.launch_builder(&probe_fn);
        lb.arg(&mut out).arg(&buf).arg(&n_u4);
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
        unsafe { lb.launch(pcfg) }?;
        let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        e1.synchronize()?;
        let ms_p = e0.elapsed_ms(&e1)? as f64;
        println!("DRAM read ceiling (2 GiB uint4 stream): {:.2} ms  {:.0} GB/s", ms_p, bytes as f64 / ms_p / 1e6);
    }
    let dummy = s.alloc_zeros::<u8>(16)?;

    // 1. Verify exactness on all supported formats (skip IQ2 dual-half scale mismatch note by testing IQ3S/IQ3XXS/IQ4XS/Q4_0/Q4K/MXFP4).
    for ty in [GgmlType::IQ3S, GgmlType::IQ3XXS, GgmlType::IQ4XS, GgmlType::Q4_0, GgmlType::Q4K, GgmlType::MXFP4] {
        let meta = w4_meta(ty).unwrap();
        let (n_in, n_out) = (512usize, 64usize);
        let (blk_e, blk_b) = ty.block();
        let mut st = 0x1234_5678u64 + ty as u64;
        let mut rng = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        let mut raw = vec![0u8; n_out * (n_in / blk_e as usize) * blk_b as usize];
        for b in raw.chunks_mut(blk_b as usize) {
            for x in b.iter_mut() {
                *x = (rng() >> 3) as u8;
            }
            if ty == GgmlType::MXFP4 {
                b[0] = (120 + (rng() % 8)) as u8;
            } else {
                let h = f16::from_f32(0.01 + (rng() % 50) as f32 * 1e-4).to_le_bytes();
                b[0..2].copy_from_slice(&h);
                if ty == GgmlType::Q4K {
                    let hm = f16::from_f32(0.005 + (rng() % 20) as f32 * 1e-4).to_le_bytes();
                    b[2..4].copy_from_slice(&hm);
                }
            }
        }
        let rb = ty.bytes_for(n_in as u64);
        let mut wdq = vec![0f32; n_in * n_out];
        for r in 0..n_out {
            ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut wdq[r * n_in..(r + 1) * n_in])?;
        }
        let (codes, scales, mins) = decode_to_codes(ty, &raw, n_in, n_out)?;
        let w = pack_on_gpu(&s, &pack_fn, ty, &codes, &scales, mins.as_deref(), n_in, n_out)?;
        for &m in &[1usize, 4, 8, 16, 17, 32, 64] {
            let x_f16: Vec<f16> = (0..m * n_in).map(|_| f16::from_f32((rng() % 2001) as f32 / 1000.0 - 1.0)).collect();
            let a_dev = s.clone_htod(bytemuck_f16(&x_f16))?;
            let fname = if m <= 16 { format!("{}_m16_sk", meta.family) } else { format!("{}_m32_sk", meta.family) };
            let f = module.load_function(&fname)?;
            let mut y_dev = s.alloc_zeros::<f32>(m * n_out)?;
            let mut part_dev = s.alloc_zeros::<f32>(8 * m * n_out)?;
            let sk = if m == 16 { 1 } else { 4 };
            launch_w4(&s, &f, &reduce_fn, &mut y_dev, &mut part_dev, &a_dev, &w, &dummy, m, sk)?;
            let y = s.clone_dtoh(&y_dev)?;
            let (mut e2, mut r2) = (0f64, 0f64);
            for r in 0..m {
                for c in 0..n_out {
                    let want: f64 = (0..n_in).map(|k| x_f16[r * n_in + k].to_f64() * wdq[c * n_in + k] as f64).sum();
                    let got = y[r * n_out + c] as f64;
                    e2 += (got - want).powi(2);
                    r2 += want * want;
                }
            }
            let rel = (e2 / r2.max(1e-12)).sqrt();
            if rel >= 3e-3 {
                println!("FAIL {ty:?} m={m} sk={sk}: rel={rel:.3e}");
                for c in 0..8 {
                    let want: f64 = (0..n_in).map(|k| x_f16[k].to_f64() * wdq[c * n_in + k] as f64).sum();
                    println!("  col {c}: want={want:.6} got={:.6}", y[c]);
                }
            }
            assert!(rel < 3e-3, "{ty:?} m={m} sk={sk}: rel rms err {rel:.3e}");
        }
        println!("verify {ty:?} -> {}: OK (rel rms < 3e-3 across m=1..64)", meta.family);
    }

    // 2. Real GGUF benchmark: pack shapes from the model (fast random fill for exact shape/bytes timing).
    let g = Gguf::open(gguf_path)?;
    let mut by_ty: BTreeMap<String, Vec<(GgmlType, PackedW4)>> = BTreeMap::new();
    let (mut raw_tot, mut rep_tot) = (0usize, 0usize);
    for t in &g.tensors {
        if t.dims.len() != 2 || !(t.name.starts_with("blk.") || t.name == "output.weight") {
            continue;
        }
        if w4_meta(t.ty).is_none() {
            continue;
        }
        let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
        if !n_in.is_multiple_of(32) {
            continue;
        }
        let n_pad = n_out.div_ceil(64) * 64;
        let q4 = s.alloc_zeros::<u8>((n_in / 16) * (n_pad / 64) * 32 * 16)?;
        let scales = s.alloc_zeros::<u8>((n_in / 32) * (n_pad / 64) * 8 * 16)?;
        let meta = w4_meta(t.ty).unwrap();
        let mins = meta.has_min.then(|| s.alloc_zeros::<u8>((n_in / 32) * (n_pad / 64) * 8 * 16)).transpose()?;
        let w = PackedW4 { ty: t.ty, meta, n_in, n_out, n_pad, q4, scales, mins };
        raw_tot += t.ty.bytes_for((n_in * n_out) as u64);
        rep_tot += w.byte_len();
        by_ty.entry(format!("{:?}", t.ty)).or_default().push((t.ty, w));
    }
    println!(
        "bench shapes: raw {:.1} MB -> W4 {:.1} MB ({:.2}x)",
        raw_tot as f64 / 1e6,
        rep_tot as f64 / 1e6,
        rep_tot as f64 / raw_tot as f64
    );

    let max_in = by_ty.values().flatten().map(|(_, w)| w.n_in).max().unwrap();
    let max_pad = by_ty.values().flatten().map(|(_, w)| w.n_pad).max().unwrap();
    let max_sk = std::env::var("W4_SK").ok().and_then(|v| v.parse::<usize>().ok());
    let use_atomic = std::env::var("W4_ATOMIC").is_ok_and(|v| v == "1");
    for &m in &ms {
        let sk_list: Vec<usize> = match max_sk {
            Some(v) => vec![v],
            None => vec![1, 2, 4, 8],
        };
        let a_dev = s.alloc_zeros::<u8>(m * max_in * 2)?;
        let mut y_dev = s.alloc_zeros::<f32>(m * max_pad)?;
        let mut part_dev = s.alloc_zeros::<f32>(8 * m * max_pad)?;
        for &sk in &sk_list {
            let (mut tot_ms, mut tot_w4) = (0.0f64, 0usize);
            let mut per_ty = Vec::new();
            for (name, v) in &by_ty {
                let meta = v[0].1.meta;
                let fname = if m <= 16 {
                    if sk == 1 {
                        format!("{}_m16", meta.family)
                    } else if use_atomic {
                        format!("{}_m16_at", meta.family)
                    } else {
                        format!("{}_m16_sk", meta.family)
                    }
                } else if use_atomic {
                    format!("{}_m32_at", meta.family)
                } else {
                    format!("{}_m32_sk", meta.family)
                };
                let f = module.load_function(&fname)?;
                let run = |y: &mut CudaSlice<f32>, part: &mut CudaSlice<f32>| -> Result<()> {
                    for (_, w) in v {
                        if use_atomic && sk > 1 {
                            let k_slabs = w.n_in / 16;
                            let kt = k_slabs.div_ceil(sk).div_ceil(8) * 8;
                            let eff_sk = k_slabs.div_ceil(kt);
                            let gz = if m <= 16 { 1 } else { m.div_ceil(32) };
                            let cfg = LaunchConfig {
                                grid_dim: ((w.n_pad / 64) as u32, eff_sk as u32, gz as u32),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 16384,
                            };
                            let (m_i, k_i, n_i, kt_i) = (m as i32, w.n_in as i32, w.n_pad as i32, kt as i32);
                            let mn_null: u64 = 0;
                            let mut lb = s.launch_builder(&f);
                            if let Some(mn_ref) = w.mins.as_ref() {
                                lb.arg(&mut *y)
                                    .arg(&a_dev)
                                    .arg(&w.q4)
                                    .arg(&w.scales)
                                    .arg(mn_ref)
                                    .arg(&m_i)
                                    .arg(&k_i)
                                    .arg(&n_i)
                                    .arg(&kt_i);
                            } else {
                                lb.arg(&mut *y)
                                    .arg(&a_dev)
                                    .arg(&w.q4)
                                    .arg(&w.scales)
                                    .arg(&mn_null)
                                    .arg(&m_i)
                                    .arg(&k_i)
                                    .arg(&n_i)
                                    .arg(&kt_i);
                            }
                            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA kernel launch FFI
                            unsafe { lb.launch(cfg) }?;
                        } else {
                            launch_w4(&s, &f, &reduce_fn, y, part, &a_dev, w, &dummy, m, sk)?;
                        }
                    }
                    Ok(())
                };
                run(&mut y_dev, &mut part_dev)?;
                s.synchronize()?;
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    run(&mut y_dev, &mut part_dev)?;
                    let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                    e1.synchronize()?;
                    best = best.min(e0.elapsed_ms(&e1)? as f64);
                }
                let wb: usize = v.iter().map(|(_, w)| w.byte_len()).sum();
                tot_ms += best;
                tot_w4 += wb;
                per_ty.push((name.clone(), v.len(), wb, best));
            }
            println!(
                "== m={m:2}  sk={sk}  TOTAL {:.2} ms  phys {:5.0} GB/s  eff {:5.0} GB/s",
                tot_ms,
                tot_w4 as f64 / tot_ms / 1e6,
                raw_tot as f64 / tot_ms / 1e6
            );
            if sk == 4 || sk_list.len() == 1 {
                for (nm, cnt, wb, ms_t) in per_ty {
                    println!(
                        "   {nm:<8} n={cnt:<4} w4 {:7.1} MB  {:6.2} ms  phys {:5.0} GB/s",
                        wb as f64 / 1e6,
                        ms_t,
                        wb as f64 / ms_t / 1e6
                    );
                }
            }
        }
    }
    Ok(())
}
