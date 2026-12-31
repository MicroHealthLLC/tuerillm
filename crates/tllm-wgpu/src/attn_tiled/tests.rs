use super::*;
use crate::shaders::iq_test_util::*;
use crate::shaders::WgpuComputePipelines;

#[allow(clippy::too_many_arguments)]
fn cpu_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_tokens: usize,
    start_pos: usize,
    n_qh: usize,
    n_kvh: usize,
    hd: usize,
    window: usize,
    scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let group = (n_qh / n_kvh).max(1);
    let kvd = n_kvh * hd;
    let mut out = vec![0.0f32; n_tokens * n_qh * hd];
    for t in 0..n_tokens {
        let abs = start_pos + t;
        let lo = if window > 0 && abs >= window { abs + 1 - window } else { 0 };
        for h in 0..n_qh {
            let kvh = (h / group).min(n_kvh - 1);
            let qv = &q[(t * n_qh + h) * hd..(t * n_qh + h + 1) * hd];
            let mut sc: Vec<f64> = Vec::new();
            for j in lo..=abs {
                let kr = &k[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                let mut s = qv.iter().zip(kr).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() * scale as f64;
                if softcap > 0.0 {
                    s = softcap as f64 * (s / softcap as f64).tanh();
                }
                sc.push(s);
            }
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let ws: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = ws.iter().sum();
            for d in 0..hd {
                let mut a = 0.0f64;
                for (i, j) in (lo..=abs).enumerate() {
                    a += ws[i] * v[j * kvd + kvh * hd + d] as f64;
                }
                out[(t * n_qh + h) * hd + d] = (a / z) as f32;
            }
        }
    }
    out
}

#[test]
fn tiled_attention_matches_cpu_reference() {
    let Some((device, queue)) = test_device() else {
        return;
    };
    let pipes = WgpuComputePipelines::compile(&device);
    let mut seed = 0xa77e_0001u64;
    // (n_tokens, start_pos, n_qh, n_kvh, hd, window, softcap)
    for (nt, sp, nqh, nkv, hd, win, cap) in [
        (37usize, 0usize, 4usize, 2usize, 64usize, 0usize, 0.0f32),
        (37, 70, 8, 2, 128, 0, 0.0),
        (33, 50, 4, 1, 128, 20, 0.0),
        (20, 130, 4, 2, 256, 0, 30.0),
        (17, 3, 2, 2, 72, 0, 0.0),
        (16, 0, 2, 1, 128, 0, 0.0),
        (1, 100, 4, 2, 128, 0, 0.0),
    ] {
        assert!(attn_tiled_supported(hd));
        let kv_len = (sp + nt) * nkv * hd;
        let q: Vec<f32> = (0..nt * nqh * hd).map(|_| rnd(&mut seed)).collect();
        let k: Vec<f32> = (0..kv_len).map(|_| rnd(&mut seed)).collect();
        let v: Vec<f32> = (0..kv_len).map(|_| rnd(&mut seed)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let gpu = pipes.causal_attention(&device, &queue, &q, &k, &v, nt, sp, nqh, nkv, hd, win, scale, cap).unwrap();
        let cpu = cpu_attention(&q, &k, &v, nt, sp, nqh, nkv, hd, win, scale, cap);
        let mut max_err = 0.0f32;
        for (g, c) in gpu.iter().zip(&cpu) {
            max_err = max_err.max((g - c).abs());
        }
        eprintln!("tiled attn nt={nt} sp={sp} qh={nqh} kvh={nkv} hd={hd} win={win} cap={cap}: max abs err {max_err:e}");
        assert!(max_err < 2e-4, "nt={nt} sp={sp} hd={hd} win={win}: max abs err {max_err}");
    }
}

#[test]
fn tiled_attention_kernels_validate_with_naga() {
    for hd in [128usize, 256] {
        let src = attn_prefill_tiled_wgsl(hd);
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("validation failed: {e:#?}"));
    }
}
