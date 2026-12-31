//! GPU parity for every HF quantized format: random raw HF tensors -> shared loader -> device `QuantWeight`
//! -> GEMV (`m = 1`) and GEMM (`m = 5`) compared with a CPU matmul over the loader's own dequantization.
//! (The loader itself is verified against independent encoders in `tllm_core::hfquant`'s tests.)
//! Skips without an NVIDIA driver.

use anyhow::Result;
use half::f16;
use tllm_core::hfquant::{write_safetensors, HfQuant};
use tllm_core::safetensors::SafeTensorsBundle;

use crate::ptx::Kernels;
use crate::quant::QuantWeight;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 24) as u8).collect()
    }
}

type Ts = Vec<(String, &'static str, Vec<usize>, Vec<u8>)>;

fn f16s(r: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<u8> {
    (0..n).flat_map(|_| f16::from_f32(lo + (hi - lo) * (r.f() * 0.5 + 0.5)).to_le_bytes()).collect()
}

fn fp8_payload(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            let b = (r.next() >> 20) as u8;
            if b & 0x7f == 0x7f {
                0
            } else {
                b
            }
        })
        .collect()
}

/// `(config json, tensors)` for one format at `[n_out, n_in]`.
fn case(name: &str, n_out: usize, n_in: usize, r: &mut Rng) -> (String, Ts) {
    match name {
        "gptq4_sym" | "gptq4_asym" | "gptq4_actorder" => {
            let gs = 128;
            let ng = n_in / gs;
            let mut qz = r.bytes(ng * n_out / 8 * 4);
            if name == "gptq4_sym" {
                qz = vec![0x77; qz.len()]; // v1 stores zero - 1: 7 -> 8
            }
            let mut ts: Ts = vec![
                ("qweight".into(), "I32", vec![n_in / 8, n_out], r.bytes(n_in / 8 * n_out * 4)),
                ("qzeros".into(), "I32", vec![ng, n_out / 8], qz),
                ("scales".into(), "F16", vec![ng, n_out], f16s(r, ng * n_out, 0.001, 0.01)),
            ];
            if name == "gptq4_actorder" {
                let g_idx: Vec<u8> =
                    (0..n_in).map(|k| (((k * 7919) % n_in) / gs) as i32).flat_map(|v| v.to_le_bytes()).collect();
                ts.push(("g_idx".into(), "I32", vec![n_in], g_idx));
            }
            (r#"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":128}}"#.into(), ts)
        }
        "awq4" => {
            let ng = n_in / 128;
            (
                r#"{"quantization_config":{"quant_method":"awq","bits":4,"group_size":128}}"#.into(),
                vec![
                    ("qweight".into(), "I32", vec![n_in, n_out / 8], r.bytes(n_in * n_out / 8 * 4)),
                    ("qzeros".into(), "I32", vec![ng, n_out / 8], r.bytes(ng * n_out / 8 * 4)),
                    ("scales".into(), "F16", vec![ng, n_out], f16s(r, ng * n_out, 0.001, 0.01)),
                ],
            )
        }
        "ct_int4" => {
            let ng = n_in / 128;
            let shape: Vec<u8> = [n_out as i64, n_in as i64].iter().flat_map(|x| x.to_le_bytes()).collect();
            (
                r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{"g":{"weights":{"num_bits":4,"type":"int","symmetric":true,"group_size":128}}}}}"#.into(),
                vec![
                    ("weight_packed".into(), "I32", vec![n_out, n_in / 8], r.bytes(n_out * n_in / 8 * 4)),
                    ("weight_scale".into(), "F16", vec![n_out, ng], f16s(r, n_out * ng, 0.001, 0.01)),
                    ("weight_shape".into(), "I64", vec![2], shape),
                ],
            )
        }
        "int8_w8a8" => (
            r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"int-quantized"}}"#.into(),
            vec![
                (
                    "weight".into(),
                    "I8",
                    vec![n_out, n_in],
                    (0..n_out * n_in).map(|_| (r.next() % 255) as u8 + 1).collect(),
                ),
                ("weight_scale".into(), "F16", vec![n_out, 1], f16s(r, n_out, 0.0001, 0.001)),
            ],
        ),
        "fp8_block128" => (
            r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#.into(),
            vec![
                ("weight".into(), "F8_E4M3", vec![n_out, n_in], fp8_payload(r, n_out * n_in)),
                (
                    "weight_scale_inv".into(),
                    "F32",
                    vec![n_out.div_ceil(128), n_in / 128],
                    (0..n_out.div_ceil(128) * n_in / 128)
                        .flat_map(|_| (0.001 + 0.002 * (r.f() * 0.5 + 0.5)).to_le_bytes())
                        .collect(),
                ),
            ],
        ),
        "fp8_tensor" => (
            r#"{"quantization_config":{"quant_method":"fp8"}}"#.into(),
            vec![
                ("weight".into(), "F8_E4M3", vec![n_out, n_in], fp8_payload(r, n_out * n_in)),
                ("weight_scale".into(), "F32", vec![1], 0.002f32.to_le_bytes().to_vec()),
            ],
        ),
        "nvfp4_modelopt" | "nvfp4_ct" => {
            // finite e4m3 block scales
            let sc: Vec<u8> = (0..n_out * n_in / 16).map(|_| 0x28 + (r.next() % 0x20) as u8).collect();
            let (wn, gn, gv) = if name == "nvfp4_ct" {
                ("weight_packed", "weight_global_scale", 1.0f32 / 0.0007)
            } else {
                ("weight", "weight_scale_2", 0.0007f32)
            };
            (
                r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#.into(),
                vec![
                    (wn.into(), "U8", vec![n_out, n_in / 2], r.bytes(n_out * n_in / 2)),
                    ("weight_scale".into(), "F8_E4M3", vec![n_out, n_in / 16], sc),
                    (gn.into(), "F32", vec![1], gv.to_le_bytes().to_vec()),
                ],
            )
        }
        "mxfp4" => (
            r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"mxfp4-pack-quantized"}}"#.into(),
            vec![
                ("weight_packed".into(), "U8", vec![n_out, n_in / 2], r.bytes(n_out * n_in / 2)),
                (
                    "weight_scale".into(),
                    "U8",
                    vec![n_out, n_in / 32],
                    (0..n_out * n_in / 32).map(|_| 118 + (r.next() % 6) as u8).collect(),
                ),
            ],
        ),
        o => panic!("unknown case {o}"),
    }
}

#[test]
fn gpu_hf_quant_formats_match_cpu_reference() -> Result<()> {
    if !crate::driver_present() {
        eprintln!("skip gpu_hf_quant_formats_match_cpu_reference: no NVIDIA driver");
        return Ok(());
    }
    let ctx = cudarc::driver::CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = ctx.default_stream();
    let (n_out, n_in) = (512usize, 1024usize);
    k.reserve_gemm_pipe(n_out * n_in, 64 * n_in)?;
    let dir = std::env::temp_dir().join(format!("tllm-hfq-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    for name in [
        "gptq4_sym",
        "gptq4_asym",
        "gptq4_actorder",
        "awq4",
        "ct_int4",
        "int8_w8a8",
        "fp8_block128",
        "fp8_tensor",
        "nvfp4_modelopt",
        "nvfp4_ct",
        "mxfp4",
    ] {
        let mut r = Rng(0x9e3779b97f4a7c15 ^ (name.len() as u64) << 20);
        let (cfg_json, ts) = case(name, n_out, n_in, &mut r);
        let owned: Vec<(String, &str, Vec<usize>, Vec<u8>)> =
            ts.into_iter().map(|(n, d, sh, b)| (format!("l.{n}"), d, sh, b)).collect();
        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> =
            owned.iter().map(|(n, d, sh, b)| (n.as_str(), *d, sh.as_slice(), b.clone())).collect();
        let d = dir.join(name);
        std::fs::create_dir_all(&d)?;
        write_safetensors(&d.join("model.safetensors"), &refs)?;
        let st = SafeTensorsBundle::open(&d)?;
        let hf = HfQuant::from_config_json(&serde_json::from_str(&cfg_json)?);
        let hw = hf.load_linear(&st, "l")?.expect("quantized");
        assert_eq!((hw.n_out, hw.n_in), (n_out, n_in), "{name}");
        let qw = QuantWeight::from_host_weight(&hw, &s)?;
        let mut wref = vec![0.0f32; n_out * n_in];
        for row in 0..n_out {
            hw.dequant_row(row, &mut wref[row * n_in..(row + 1) * n_in])?;
        }
        for m in [1usize, 5, 8, 13, 48] {
            let x: Vec<f32> = (0..m * n_in).map(|_| r.f()).collect();
            let xd = s.clone_htod(&x)?;
            let mut yd = s.alloc_zeros::<f32>(m * n_out)?;
            qw.matmul(&k, &mut yd, &xd, None, m as u32)?;
            let y = s.clone_dtoh(&yd)?;
            let (mut max_rel, mut max_abs) = (0.0f32, 0.0f32);
            for t in 0..m {
                let yr: Vec<f32> =
                    (0..n_out).map(|o| (0..n_in).map(|i| wref[o * n_in + i] * x[t * n_in + i]).sum::<f32>()).collect();
                let amp = yr.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-9);
                for o in 0..n_out {
                    max_abs = max_abs.max((y[t * n_out + o] - yr[o]).abs());
                    max_rel = max_rel.max((y[t * n_out + o] - yr[o]).abs() / amp);
                }
            }
            eprintln!("{name:<16} {:?} m={m}: max |dy|/max|y| = {max_rel:.4} (max abs {max_abs:.4})", hw.ty);
            // int8 activation quantization (W8A8 path) dominates: ~1% of the row amplitude.
            assert!(max_rel < 0.03, "{name} m={m}: GPU vs CPU {max_rel}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
