//! Per-format tests: encode random weights with an independent test-side HF-format encoder, write a synthetic
//! safetensors checkpoint, load it through [`HfQuant`], and compare the repacked GGUF block weights with the
//! format's reference dequantization (computed straight from the stored integers / scales).

use super::*;
use half::bf16;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Approximately N(0, 1) (sum of 4 uniforms).
    fn gauss(&mut self) -> f32 {
        let mut s = 0.0;
        for _ in 0..4 {
            s += (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        }
        (s - 2.0) * 1.7320508
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }
}

fn weights(n_out: usize, n_in: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n_out * n_in).map(|_| r.gauss() * 0.04).collect()
}

fn tmpdir(tag: &str) -> std::path::PathBuf {
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test synthetic checkpoint
    let d = std::env::temp_dir().join(format!("tllm-hfq-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect()
}
fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect()
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

fn e4m3_encode(x: f32) -> u8 {
    let mut best = 0u8;
    let mut be = f32::INFINITY;
    for b in 0..=255u8 {
        if b & 0x7f == 0x7f {
            continue;
        }
        let e = (f8e4m3_to_f32(b) - x).abs();
        if e < be {
            be = e;
            best = b;
        }
    }
    best
}

type Ts = Vec<(String, &'static str, Vec<usize>, Vec<u8>)>;

/// Write a checkpoint holding `ts` under `<prefix>.` and open it.
fn open_named(tag: &str, prefix: &str, ts: Ts) -> SafeTensorsBundle {
    let owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> =
        ts.into_iter().map(|(n, d, s, b)| (format!("{prefix}.{n}"), d, s, b)).collect();
    let refs: Vec<(&str, &str, &[usize], Vec<u8>)> =
        owned.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.clone())).collect();
    let d = tmpdir(tag);
    write_safetensors(&d.join("model.safetensors"), &refs).unwrap();
    SafeTensorsBundle::open(&d).unwrap()
}

/// `(max |loaded - reference| / rms(reference), rms relative error)`.
fn compare(hw: &HostWeight, reference: &[f32]) -> (f32, f32) {
    let (n_out, n_in) = (hw.n_out, hw.n_in);
    assert_eq!(reference.len(), n_out * n_in);
    let mut row = vec![0.0f32; n_in];
    let (mut maxe, mut se, mut sr) = (0.0f32, 0.0f64, 0.0f64);
    for r in 0..n_out {
        hw.dequant_row(r, &mut row).unwrap();
        for k in 0..n_in {
            let want = reference[r * n_in + k];
            let e = (row[k] - want).abs();
            maxe = maxe.max(e);
            se += (e as f64).powi(2);
            sr += (want as f64).powi(2);
        }
    }
    let rms = (sr / reference.len() as f64).sqrt() as f32;
    (maxe / rms.max(1e-12), ((se / sr.max(1e-30)).sqrt()) as f32)
}

struct IntEnc {
    q: Vec<i32>, // [n_out, n_in] stored unsigned ints
    z: Vec<i32>, // [n_groups, n_out]
    s: Vec<f32>, // [n_groups, n_out] (f16-rounded)
    reference: Vec<f32>,
}

/// Quantize `w [n_out, n_in]` with group assignment `grp[k]` (`n_groups` groups).
fn int_quant(w: &[f32], n_out: usize, n_in: usize, grp: &[usize], n_groups: usize, bits: u32, sym: bool) -> IntEnc {
    let qmax = (1i32 << bits) - 1;
    let mut z = vec![0i32; n_groups * n_out];
    let mut s = vec![0f32; n_groups * n_out];
    for g in 0..n_groups {
        for n in 0..n_out {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for k in (0..n_in).filter(|&k| grp[k] == g) {
                lo = lo.min(w[n * n_in + k]);
                hi = hi.max(w[n * n_in + k]);
            }
            let (sc, zp) = if sym {
                let a = lo.abs().max(hi.abs()).max(1e-8);
                (a / ((qmax + 1) / 2 - 1) as f32, (qmax + 1) / 2)
            } else {
                let (lo, hi) = (lo.min(0.0), hi.max(0.0));
                let sc = ((hi - lo) / qmax as f32).max(1e-8);
                (sc, ((-lo / sc).round() as i32).clamp(0, qmax))
            };
            s[g * n_out + n] = f16::from_f32(sc).to_f32();
            z[g * n_out + n] = zp;
        }
    }
    let mut q = vec![0i32; n_out * n_in];
    let mut reference = vec![0f32; n_out * n_in];
    for n in 0..n_out {
        for k in 0..n_in {
            let g = grp[k];
            let (sc, zp) = (s[g * n_out + n], z[g * n_out + n]);
            let v = ((w[n * n_in + k] / sc).round() as i32 + zp).clamp(0, qmax);
            q[n * n_in + k] = v;
            reference[n * n_in + k] = (v - zp) as f32 * sc;
        }
    }
    IntEnc { q, z, s, reference }
}

fn gptq_tensors(e: &IntEnc, n_out: usize, n_in: usize, bits: u32, gs: usize, g_idx: Option<Vec<i32>>) -> Ts {
    let pack = (32 / bits) as usize;
    let ng = n_in / gs;
    let mut qw = vec![0i32; n_in / pack * n_out];
    for k in 0..n_in {
        for n in 0..n_out {
            qw[(k / pack) * n_out + n] |= e.q[n * n_in + k] << (bits as usize * (k % pack));
        }
    }
    let mut qz = vec![0i32; ng * (n_out / pack)];
    for g in 0..ng {
        for n in 0..n_out {
            // v1 format stores zero - 1
            let zv = (e.z[g * n_out + n] - 1) & ((1 << bits) - 1);
            qz[g * (n_out / pack) + n / pack] |= zv << (bits as usize * (n % pack));
        }
    }
    let mut v: Ts = vec![
        ("qweight".to_string(), "I32", vec![n_in / pack, n_out], i32_bytes(&qw)),
        ("qzeros".to_string(), "I32", vec![ng, n_out / pack], i32_bytes(&qz)),
        ("scales".to_string(), "F16", vec![ng, n_out], f16_bytes(&e.s)),
    ];
    if let Some(g) = g_idx {
        v.push(("g_idx".to_string(), "I32", vec![n_in], i32_bytes(&g)));
    }
    v
}

fn cfg(json: &str) -> HfQuant {
    HfQuant::from_config_json(&serde_json::from_str(json).unwrap())
}

#[test]
fn quant_config_parsing() {
    let c = QuantConfig::from_config_json(
        &serde_json::from_str(
            r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized","ignore":["lm_head"],
            "config_groups":{"group_0":{"weights":{"num_bits":4,"type":"int","symmetric":true,"strategy":"group","group_size":128}}}}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!((c.bits, c.group_size, c.sym), (Some(4), Some(128), Some(true)));
    assert_eq!(c.ct_format.as_deref(), Some("pack-quantized"));
    assert_eq!(c.ignore, vec!["lm_head"]);
    let f = QuantConfig::from_config_json(
        &serde_json::from_str(r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(f.block_size, Some((128, 128)));
    assert!(QuantConfig::from_config_json(&serde_json::json!({"hidden_size":4})).is_none());
}

#[test]
fn gptq_int4_sym_asym_and_act_order() {
    let (n_out, n_in, gs) = (48, 256, 128);
    let w = weights(n_out, n_in, 7);
    let hf = cfg(r#"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":128,"desc_act":false}}"#);
    for sym in [true, false] {
        let grp: Vec<usize> = (0..n_in).map(|k| k / gs).collect();
        let e = int_quant(&w, n_out, n_in, &grp, n_in / gs, 4, sym);
        let st = open_named(&format!("gptq{sym}"), "l", gptq_tensors(&e, n_out, n_in, 4, gs, None));
        assert_eq!(hf.detect(&st, "l").unwrap(), LinearKind::Gptq);
        let hw = hf.load_linear(&st, "l").unwrap().unwrap();
        assert_eq!(hw.ty, if sym { GgmlType::Q4_0 } else { GgmlType::Q4_1 });
        let (maxe, rms) = compare(&hw, &e.reference);
        eprintln!("gptq sym={sym}: max err / rms(w) = {maxe:.2e}, rms rel err = {rms:.2e}");
        assert!(maxe < 2e-3, "max err {maxe}");
    }
    // act-order: g_idx is a random group assignment with gs columns per group
    let mut perm: Vec<usize> = (0..n_in).collect();
    let mut r = Rng(99);
    for i in (1..n_in).rev() {
        perm.swap(i, r.below(i + 1));
    }
    let mut grp = vec![0usize; n_in];
    for (pos, &k) in perm.iter().enumerate() {
        grp[k] = pos / gs;
    }
    let e = int_quant(&w, n_out, n_in, &grp, n_in / gs, 4, false);
    let g_idx: Vec<i32> = grp.iter().map(|&g| g as i32).collect();
    let st = open_named("gptq_act", "l", gptq_tensors(&e, n_out, n_in, 4, gs, Some(g_idx)));
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    assert_eq!(hw.ty, GgmlType::Q8_0, "act-order falls back to Q8_0");
    let (maxe, rms) = compare(&hw, &e.reference);
    eprintln!("gptq act-order: max err / rms(w) = {maxe:.2e}, rms rel err = {rms:.2e}");
    assert!(maxe < 0.02 && rms < 5e-3);
}

#[test]
fn gptq_int8_and_v2_zero_points() {
    let (n_out, n_in, gs) = (32, 128, 64);
    let w = weights(n_out, n_in, 11);
    let grp: Vec<usize> = (0..n_in).map(|k| k / gs).collect();
    let e = int_quant(&w, n_out, n_in, &grp, n_in / gs, 8, false);
    let hf = cfg(r#"{"quantization_config":{"quant_method":"gptq","bits":8,"group_size":64}}"#);
    let st = open_named("gptq8", "l", gptq_tensors(&e, n_out, n_in, 8, gs, None));
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    let (maxe, _) = compare(&hw, &e.reference);
    assert!(maxe < 0.02, "int8 asym {maxe}");
    // gptq_v2 stores the true zero point
    let e = int_quant(&w, n_out, n_in, &grp, n_in / gs, 4, false);
    let mut ts = gptq_tensors(&e, n_out, n_in, 4, gs, None);
    let mut qz = vec![0i32; (n_in / gs) * (n_out / 8)];
    for g in 0..n_in / gs {
        for n in 0..n_out {
            qz[g * (n_out / 8) + n / 8] |= e.z[g * n_out + n] << (4 * (n % 8));
        }
    }
    ts[1].3 = i32_bytes(&qz);
    let hf2 = cfg(
        r#"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":64,"checkpoint_format":"gptq_v2"}}"#,
    );
    let st = open_named("gptqv2", "l", ts);
    let hw = hf2.load_linear(&st, "l").unwrap().unwrap();
    let (maxe, _) = compare(&hw, &e.reference);
    assert!(maxe < 2e-3, "gptq_v2 {maxe}");
}

#[test]
fn awq_int4() {
    let (n_out, n_in, gs) = (64, 256, 64);
    let w = weights(n_out, n_in, 5);
    let grp: Vec<usize> = (0..n_in).map(|k| k / gs).collect();
    let e = int_quant(&w, n_out, n_in, &grp, n_in / gs, 4, false);
    let ng = n_in / gs;
    // AWQ: pack along N in order [0,2,4,6,1,3,5,7]
    let order = [0usize, 2, 4, 6, 1, 3, 5, 7];
    let mut qw = vec![0i32; n_in * n_out / 8];
    for k in 0..n_in {
        for nb in 0..n_out / 8 {
            for (i, &c) in order.iter().enumerate() {
                qw[k * (n_out / 8) + nb] |= e.q[(nb * 8 + c) * n_in + k] << (4 * i);
            }
        }
    }
    let mut qz = vec![0i32; ng * n_out / 8];
    for g in 0..ng {
        for nb in 0..n_out / 8 {
            for (i, &c) in order.iter().enumerate() {
                qz[g * (n_out / 8) + nb] |= e.z[g * n_out + nb * 8 + c] << (4 * i);
            }
        }
    }
    let ts: Ts = vec![
        ("qweight".to_string(), "I32", vec![n_in, n_out / 8], i32_bytes(&qw)),
        ("qzeros".to_string(), "I32", vec![ng, n_out / 8], i32_bytes(&qz)),
        ("scales".to_string(), "F16", vec![ng, n_out], f16_bytes(&e.s)),
    ];
    let st = open_named("awq", "l", ts);
    let hf = cfg(
        r#"{"quantization_config":{"quant_method":"awq","bits":4,"group_size":64,"zero_point":true,"version":"gemm"}}"#,
    );
    assert_eq!(hf.detect(&st, "l").unwrap(), LinearKind::Awq);
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    assert_eq!(hw.ty, GgmlType::Q4_1);
    let (maxe, rms) = compare(&hw, &e.reference);
    eprintln!("awq: max err / rms(w) = {maxe:.2e}, rms rel err = {rms:.2e}");
    assert!(maxe < 2e-3);
}

#[test]
fn compressed_tensors_pack_quantized_and_int8() {
    let (n_out, n_in, gs) = (40, 256, 128);
    let w = weights(n_out, n_in, 21);
    let grp: Vec<usize> = (0..n_in).map(|k| k / gs).collect();
    let e = int_quant(&w, n_out, n_in, &grp, n_in / gs, 4, true);
    let ng = n_in / gs;
    let mut packed = vec![0i32; n_out * n_in / 8];
    let mut sc = vec![0f32; n_out * ng];
    for n in 0..n_out {
        for k in 0..n_in {
            packed[n * (n_in / 8) + k / 8] |= e.q[n * n_in + k] << (4 * (k % 8));
        }
        for g in 0..ng {
            sc[n * ng + g] = e.s[g * n_out + n];
        }
    }
    let shape: Vec<u8> = [n_out as i64, n_in as i64].iter().flat_map(|x| x.to_le_bytes()).collect();
    let ts: Ts = vec![
        ("weight_packed".to_string(), "I32", vec![n_out, n_in / 8], i32_bytes(&packed)),
        ("weight_scale".to_string(), "BF16", vec![n_out, ng], bf16_bytes(&sc)),
        ("weight_shape".to_string(), "I64", vec![2], shape),
    ];
    let st = open_named("ctp", "l", ts);
    let hf = cfg(
        r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{"g":{"weights":{"num_bits":4,"type":"int","symmetric":true,"group_size":128}}}}}"#,
    );
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    assert_eq!(hw.ty, GgmlType::Q4_0);
    // reference uses bf16-rounded scales
    let mut reference = e.reference.clone();
    for n in 0..n_out {
        for k in 0..n_in {
            let s_bf = bf16::from_f32(e.s[(k / gs) * n_out + n]).to_f32();
            reference[n * n_in + k] = (e.q[n * n_in + k] - 8) as f32 * s_bf;
        }
    }
    let (maxe, _) = compare(&hw, &reference);
    assert!(maxe < 4e-3, "ct int4 {maxe}");

    // INT8 W8A8 per-channel: exact int8 payload, scale in f16
    let mut r = Rng(3);
    let q8: Vec<u8> = (0..n_out * n_in).map(|_| ((r.below(255) as i32 - 127) as i8) as u8).collect();
    let scales: Vec<f32> = (0..n_out).map(|i| 0.0004 + 0.00001 * i as f32).collect();
    let ts: Ts = vec![
        ("weight".to_string(), "I8", vec![n_out, n_in], q8.clone()),
        ("weight_scale".to_string(), "F32", vec![n_out, 1], f32_bytes(&scales)),
    ];
    let st = open_named("ct8", "l", ts);
    let hf = cfg(r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"int-quantized"}}"#);
    assert_eq!(hf.detect(&st, "l").unwrap(), LinearKind::Int8);
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    assert_eq!(hw.ty, GgmlType::Q8_0);
    let reference: Vec<f32> =
        (0..n_out * n_in).map(|i| (q8[i] as i8) as f32 * f16::from_f32(scales[i / n_in]).to_f32()).collect();
    let (maxe, _) = compare(&hw, &reference);
    assert!(maxe < 1e-6, "int8 not exact: {maxe}");
    // against the true (f32-scale) weights the only error is the f16 rounding of the scale
    let true_ref: Vec<f32> = (0..n_out * n_in).map(|i| (q8[i] as i8) as f32 * scales[i / n_in]).collect();
    let (maxe, rms) = compare(&hw, &true_ref);
    eprintln!("int8 W8A8 vs f32-scale reference: max {maxe:.2e}, rms {rms:.2e}");
    assert!(rms < 6e-4);
}

#[test]
fn fp8_scale_layouts() {
    let (n_out, n_in) = (200, 256);
    let w = weights(n_out, n_in, 33);
    let amax = w.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let hf = cfg(r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#);
    let enc = |scale: &dyn Fn(usize, usize) -> f32| -> (Vec<u8>, Vec<f32>) {
        let mut b = vec![0u8; n_out * n_in];
        let mut rf = vec![0f32; n_out * n_in];
        for n in 0..n_out {
            for k in 0..n_in {
                let s = scale(n, k);
                b[n * n_in + k] = e4m3_encode(w[n * n_in + k] / s);
                rf[n * n_in + k] = f8e4m3_to_f32(b[n * n_in + k]) * s;
            }
        }
        (b, rf)
    };
    let mut report = Vec::new();
    // per-tensor
    {
        let s = amax / 448.0;
        let (b, rf) = enc(&|_, _| s);
        let ts: Ts = vec![
            ("weight".to_string(), "F8_E4M3", vec![n_out, n_in], b),
            ("weight_scale".to_string(), "F32", vec![1], f32_bytes(&[s])),
        ];
        let st = open_named("fp8t", "l", ts);
        assert_eq!(hf.detect(&st, "l").unwrap(), LinearKind::Fp8);
        let hw = hf.load_linear(&st, "l").unwrap().unwrap();
        report.push(("per-tensor", compare(&hw, &rf)));
    }
    // per-channel (bf16 scales)
    {
        let ch: Vec<f32> = (0..n_out)
            .map(|n| {
                bf16::from_f32(w[n * n_in..(n + 1) * n_in].iter().fold(1e-6f32, |m, &x| m.max(x.abs())) / 448.0)
                    .to_f32()
            })
            .collect();
        let (b, rf) = enc(&|n, _| ch[n]);
        let ts: Ts = vec![
            ("weight".to_string(), "F8_E4M3", vec![n_out, n_in], b),
            ("weight_scale".to_string(), "BF16", vec![n_out, 1], bf16_bytes(&ch)),
        ];
        let st = open_named("fp8c", "l", ts);
        let hw = hf.load_linear(&st, "l").unwrap().unwrap();
        report.push(("per-channel", compare(&hw, &rf)));
    }
    // block 128x128 (n_out = 200 -> 2 row blocks, the last one partial), `weight_scale_inv` naming
    {
        let (nbn, nbk) = (n_out.div_ceil(128), n_in.div_ceil(128));
        let mut bs = vec![0f32; nbn * nbk];
        for bn in 0..nbn {
            for bk in 0..nbk {
                let mut m = 1e-6f32;
                for n in bn * 128..((bn + 1) * 128).min(n_out) {
                    for k in bk * 128..(bk + 1) * 128 {
                        m = m.max(w[n * n_in + k].abs());
                    }
                }
                bs[bn * nbk + bk] = m / 448.0;
            }
        }
        let (b, rf) = enc(&|n, k| bs[(n / 128) * nbk + k / 128]);
        let ts: Ts = vec![
            ("weight".to_string(), "F8_E4M3", vec![n_out, n_in], b),
            ("weight_scale_inv".to_string(), "F32", vec![nbn, nbk], f32_bytes(&bs)),
        ];
        let st = open_named("fp8b", "l", ts);
        let hw = hf.load_linear(&st, "l").unwrap().unwrap();
        report.push(("block-128", compare(&hw, &rf)));
    }
    // MXFP8: E8M0 (U8) scales per 32
    {
        let ng = n_in / 32;
        let mut sb = vec![0u8; n_out * ng];
        for n in 0..n_out {
            for g in 0..ng {
                let m = w[n * n_in + g * 32..n * n_in + g * 32 + 32].iter().fold(1e-8f32, |m, &x| m.max(x.abs()));
                sb[n * ng + g] = ((m / 448.0).log2().ceil() as i32 + 127).clamp(1, 254) as u8;
            }
        }
        let (b, rf) = enc(&|n, k| ops::e8m0_to_f32(sb[n * ng + k / 32]));
        let ts: Ts = vec![
            ("weight".to_string(), "F8_E4M3", vec![n_out, n_in], b),
            ("weight_scale".to_string(), "U8", vec![n_out, ng], sb.clone()),
        ];
        let st = open_named("mxfp8", "l", ts);
        let hw = hf.load_linear(&st, "l").unwrap().unwrap();
        report.push(("mxfp8", compare(&hw, &rf)));
    }
    for (name, (maxe, rms)) in &report {
        eprintln!("fp8 {name}: Q8_0 requant error vs fp8 dequant: max/rms(w) {maxe:.2e}, rms rel {rms:.2e}");
        // int8 with a per-32 amax scale is finer than e4m3's 3-bit mantissa; the added error stays far below fp8's own.
        assert!(*rms < 6e-3 && *maxe < 0.03, "{name}: max {maxe} rms {rms}");
    }
}

fn fp4_val(c: u8) -> f32 {
    ops::MXFP4_VALUES[(c & 0xf) as usize]
}
fn fp4_encode(x: f32) -> u8 {
    (0..16u8).min_by(|&a, &b| (fp4_val(a) - x).abs().partial_cmp(&(fp4_val(b) - x).abs()).unwrap()).unwrap()
}

#[test]
fn nvfp4_modelopt_and_compressed_tensors() {
    let (n_out, n_in) = (24, 128);
    let w = weights(n_out, n_in, 41);
    let amax = w.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let ws2 = amax / (6.0 * 448.0);
    let mut packed = vec![0u8; n_out * n_in / 2];
    let mut sc = vec![0u8; n_out * n_in / 16];
    let mut reference = vec![0f32; n_out * n_in];
    for n in 0..n_out {
        for g in 0..n_in / 16 {
            let m = w[n * n_in + g * 16..n * n_in + g * 16 + 16].iter().fold(1e-9f32, |m, &x| m.max(x.abs()));
            let s = e4m3_encode(m / 6.0 / ws2);
            sc[n * n_in / 16 + g] = s;
            let sf = f8e4m3_to_f32(s) * ws2;
            for j in 0..16 {
                let k = g * 16 + j;
                let c = fp4_encode(w[n * n_in + k] / sf);
                reference[n * n_in + k] = fp4_val(c) * sf;
                packed[n * n_in / 2 + k / 2] |= c << (4 * (k % 2));
            }
        }
    }
    // modelopt: weight (U8) + weight_scale (F8) + weight_scale_2 (F32)
    let ts: Ts = vec![
        ("weight".to_string(), "U8", vec![n_out, n_in / 2], packed.clone()),
        ("weight_scale".to_string(), "F8_E4M3", vec![n_out, n_in / 16], sc.clone()),
        ("weight_scale_2".to_string(), "F32", vec![], f32_bytes(&[ws2])),
        ("input_scale".to_string(), "F32", vec![], f32_bytes(&[0.01])),
    ];
    let st = open_named("nvfp4mo", "l", ts);
    let hf = cfg(r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16}}"#);
    assert_eq!(hf.detect(&st, "l").unwrap(), LinearKind::Nvfp4);
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    assert_eq!(hw.ty, GgmlType::NVFP4);
    assert!((hw.out_scale - ws2).abs() < 1e-12);
    let (maxe, _) = compare(&hw, &reference);
    assert!(maxe < 1e-5, "nvfp4 modelopt not bit-exact: {maxe}");
    // compressed-tensors: weight_packed + weight_global_scale = 1/ws2
    let ts: Ts = vec![
        ("weight_packed".to_string(), "U8", vec![n_out, n_in / 2], packed),
        ("weight_scale".to_string(), "F8_E4M3", vec![n_out, n_in / 16], sc),
        ("weight_global_scale".to_string(), "F32", vec![1], f32_bytes(&[1.0 / ws2])),
    ];
    let st = open_named("nvfp4ct", "l", ts);
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    let (maxe, _) = compare(&hw, &reference);
    assert!(maxe < 1e-4, "nvfp4 CT: {maxe}");
    // folding the tensor scale into Q8_0 for backends that cannot apply it
    let folded = hw.clone().without_out_scale().unwrap();
    assert_eq!((folded.ty, folded.out_scale), (GgmlType::Q8_0, 1.0));
    let (maxe, rms) = compare(&folded, &reference);
    eprintln!("nvfp4 -> Q8_0 fold: max {maxe:.2e} rms {rms:.2e}");
    assert!(maxe < 0.02);
}

#[test]
fn mxfp4_repack_is_exact() {
    let (n_out, n_in) = (16, 128);
    let w = weights(n_out, n_in, 77);
    let mut packed = vec![0u8; n_out * n_in / 2];
    let mut sc = vec![0u8; n_out * n_in / 32];
    let mut reference = vec![0f32; n_out * n_in];
    for n in 0..n_out {
        for g in 0..n_in / 32 {
            let m = w[n * n_in + g * 32..n * n_in + g * 32 + 32].iter().fold(1e-9f32, |m, &x| m.max(x.abs()));
            let e = ((m / 6.0).log2().ceil() as i32 + 127).clamp(1, 254) as u8;
            sc[n * n_in / 32 + g] = e;
            let sf = ops::e8m0_to_f32(e);
            for j in 0..32 {
                let k = g * 32 + j;
                let c = fp4_encode(w[n * n_in + k] / sf);
                reference[n * n_in + k] = fp4_val(c) * sf;
                packed[n * n_in / 2 + k / 2] |= c << (4 * (k % 2));
            }
        }
    }
    let ts: Ts = vec![
        ("weight_packed".to_string(), "U8", vec![n_out, n_in / 2], packed),
        ("weight_scale".to_string(), "U8", vec![n_out, n_in / 32], sc),
    ];
    let st = open_named("mxfp4", "l", ts);
    let hf = cfg(r#"{"quantization_config":{"quant_method":"compressed-tensors","format":"mxfp4-pack-quantized"}}"#);
    assert_eq!(hf.detect(&st, "l").unwrap(), LinearKind::Mxfp4);
    let hw = hf.load_linear(&st, "l").unwrap().unwrap();
    assert_eq!(hw.ty, GgmlType::MXFP4);
    let (maxe, _) = compare(&hw, &reference);
    assert!(maxe < 1e-6, "mxfp4 not exact: {maxe}");
}

#[test]
fn float_linear_is_passed_through() {
    let w = weights(4, 32, 1);
    let ts: Ts = vec![("weight".to_string(), "BF16", vec![4, 32], bf16_bytes(&w))];
    let st = open_named("float", "l", ts);
    assert!(HfQuant::default().load_linear(&st, "l").unwrap().is_none());
}
