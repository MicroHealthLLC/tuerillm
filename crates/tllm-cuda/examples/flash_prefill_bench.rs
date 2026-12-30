//! Tensor-core FA2 prefill (`flash_prefill_mma_hd*`) vs the CUDA-core `paged_flash_prefill_f32`.
//!   [FA_ONLY=<shape substring>] flash_prefill_bench [iters] [chunk_len]
//! For each shape × KV dtype (FP8 E4M3, BF16) × start_pos (0, 30000) it builds a random
//! paged KV pool (shuffled block table) + random Q, runs both kernels through
//! `Kernels::paged_attn_prefill_impl`, reports max |new − old| / max |old|, checks a few rows
//! of both against an f64 CPU reference, and times both (ms + effective TFLOPS).

use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaContext;
use tllm_cuda::ptx::Kernels;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    s * if e == 0 { m / 512.0 } else { 2f32.powi(e - 7) * (1.0 + m / 8.0) }
}

fn f32_to_e4m3(v: f32) -> u8 {
    // Nearest representable by brute force over the 126 finite magnitudes (bench-only).
    let sign = if v < 0.0 { 0x80 } else { 0 };
    let a = v.abs().min(448.0);
    let mut best = 0u8;
    let mut bd = f32::MAX;
    for b in 0u8..0x7f {
        let d = (e4m3_to_f32(b) - a).abs();
        if d < bd {
            bd = d;
            best = b;
        }
    }
    best | sign
}

#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    n_q: u32,
    n_kv: u32,
    hd: u32,
    window: u32,
    softcap: f32,
}

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let iters: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(5);
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let chunk: u32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let ctx = CudaContext::new(0)?;
    let k = Kernels::load(&ctx)?;
    let s = k.stream().clone();
    println!("GPU: {}  CC {:?}", ctx.name()?, ctx.compute_capability()?);
    if let Ok(m) = ctx.load_module(cudarc::nvrtc::Ptx::from_src(tllm_cuda::ptx::KERNELS_PTX_SM80)) {
        for n in ["flash_prefill_mma_hd128_f32", "flash_prefill_mma_hd256_f32", "flash_prefill_mma_hd512_f32"] {
            if let Ok(f) = m.load_function(n) {
                println!(
                    "  {n}: regs {} smem {} B local {} B",
                    f.num_regs().unwrap_or(-1),
                    f.shared_size_bytes().unwrap_or(-1),
                    f.local_size_bytes().unwrap_or(-1)
                );
            }
        }
    }

    let shapes = [
        Shape { name: "gemma-swa hd256 w512", n_q: 8, n_kv: 2, hd: 256, window: 512, softcap: 0.0 },
        Shape { name: "gemma-glb hd512", n_q: 8, n_kv: 2, hd: 512, window: 0, softcap: 0.0 },
        Shape { name: "glimmer hd128", n_q: 8, n_kv: 1, hd: 128, window: 0, softcap: 0.0 },
        Shape { name: "hd128 softcap30 w1000", n_q: 8, n_kv: 2, hd: 128, window: 1000, softcap: 30.0 },
        Shape { name: "glimmer-tp1 g16 hd128", n_q: 32, n_kv: 2, hd: 128, window: 0, softcap: 0.0 },
        Shape { name: "glimmer-tp1 g16 hd128 w4096", n_q: 32, n_kv: 2, hd: 128, window: 4096, softcap: 0.0 },
        Shape { name: "g4 hd128", n_q: 16, n_kv: 4, hd: 128, window: 0, softcap: 0.0 },
    ];
    let bs = 16u32;
    println!(
        "{:<24} {:>4} {:>6} {:>9} {:>9} {:>7} {:>8} {:>8} {:>10} {:>10} {:>10}",
        "shape", "kv", "start", "old ms", "new ms", "speedup", "old TF", "new TF", "max|d|", "max|ref|", "cpu err o/n"
    );
    // FA_ONLY=<substring> restricts the run to matching shape names.
    let only = std::env::var("FA_ONLY").unwrap_or_default();
    for sh in shapes {
        if !sh.name.contains(only.as_str()) {
            continue;
        }
        if !k.has_flash_prefill_mma(sh.hd) {
            println!("{}: no tensor-core kernel on this GPU — skipped", sh.name);
            continue;
        }
        for dtype in [2u32, 1] {
            for start in [0u32, 30000] {
                if sh.softcap > 0.0 && start > 0 {
                    continue;
                }
                let hd = sh.hd as usize;
                let total = (start + chunk) as usize;
                let nblk = total.div_ceil(bs as usize) + 3;
                let row = sh.n_kv as usize * hd;
                let n_el = nblk * bs as usize * row;
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ ((sh.hd as u64) << 32) ^ start as u64 ^ dtype as u64);
                // Host-side decoded copies (f32) for the CPU reference + the encoded pools.
                let mut kf = vec![0f32; n_el];
                let mut vf = vec![0f32; n_el];
                let (kb, vb): (Vec<u8>, Vec<u8>) = if dtype == 2 {
                    let lut: Vec<u8> = (0..4096).map(|i| f32_to_e4m3((i as f32 / 4096.0) * 6.0 - 3.0)).collect();
                    let mut kb = vec![0u8; n_el];
                    let mut vb = vec![0u8; n_el];
                    for i in 0..n_el {
                        kb[i] = lut[(rng.next() >> 52) as usize];
                        vb[i] = lut[(rng.next() >> 52) as usize];
                        kf[i] = e4m3_to_f32(kb[i]);
                        vf[i] = e4m3_to_f32(vb[i]);
                    }
                    (kb, vb)
                } else {
                    let mut kb = Vec::with_capacity(n_el * 2);
                    let mut vb = Vec::with_capacity(n_el * 2);
                    for i in 0..n_el {
                        let a = half::bf16::from_f32(rng.f() * 3.0);
                        let b = half::bf16::from_f32(rng.f() * 3.0);
                        kf[i] = a.to_f32();
                        vf[i] = b.to_f32();
                        kb.extend_from_slice(&a.to_le_bytes());
                        vb.extend_from_slice(&b.to_le_bytes());
                    }
                    (kb, vb)
                };
                // Shuffled block table.
                let mut bt: Vec<u32> = (0..nblk as u32).collect();
                for i in (1..bt.len()).rev() {
                    let j = (rng.next() % (i as u64 + 1)) as usize;
                    bt.swap(i, j);
                }
                let qn = chunk as usize * sh.n_q as usize * hd;
                let qh: Vec<f32> = (0..qn).map(|_| rng.f()).collect();
                let scale = 1.0 / (hd as f32).sqrt();

                let dk = s.clone_htod(&kb)?;
                let dv = s.clone_htod(&vb)?;
                let dbt = s.clone_htod(&bt)?;
                let dq = s.clone_htod(&qh)?;
                let mut o_old = s.alloc_zeros::<f32>(qn)?;
                let mut o_new = s.alloc_zeros::<f32>(qn)?;
                let run = |o: &mut cudarc::driver::CudaSlice<f32>, mma: bool| {
                    k.paged_attn_prefill_impl(
                        o, &dq, &dk, &dv, &dbt, start, chunk, bs, sh.n_q, sh.n_kv, sh.hd, scale, sh.window, sh.softcap,
                        dtype, mma,
                    )
                };
                let time = |o: &mut cudarc::driver::CudaSlice<f32>, mma: bool| -> Result<f64> {
                    run(o, mma)?;
                    s.synchronize()?;
                    let mut best = f64::MAX;
                    for _ in 0..iters {
                        let t = Instant::now();
                        run(o, mma)?;
                        s.synchronize()?;
                        best = best.min(t.elapsed().as_secs_f64() * 1e3);
                    }
                    Ok(best)
                };
                let ms_old = time(&mut o_old, false)?;
                let ms_new = time(&mut o_new, true)?;
                let a = s.clone_dtoh(&o_old)?;
                let b = s.clone_dtoh(&o_new)?;
                let (mut maxd, mut maxr) = (0f32, 0f32);
                let mut nan = 0usize;
                for (x, y) in a.iter().zip(&b) {
                    if !y.is_finite() {
                        nan += 1;
                    }
                    maxd = maxd.max((x - y).abs());
                    maxr = maxr.max(x.abs());
                }
                // FLOPs: 4·hd per (query head, attended key).
                let mut pairs = 0f64;
                for i in 0..chunk {
                    let p = start + i;
                    let st = if sh.window > 0 && p + 1 > sh.window { p + 1 - sh.window } else { 0 };
                    pairs += (p + 1 - st) as f64;
                }
                let flop = 4.0 * hd as f64 * sh.n_q as f64 * pairs;
                let tf = |ms: f64| flop / (ms * 1e-3) / 1e12;

                // CPU f64 reference on a few rows (first, middle, last token; all heads).
                let (mut e_old, mut e_new) = (0f64, 0f64);
                for &ti in &[0u32, chunk / 2, chunk - 1] {
                    let p = start + ti;
                    let st = if sh.window > 0 && p + 1 > sh.window { p + 1 - sh.window } else { 0 };
                    for h in 0..sh.n_q {
                        let kvh = (h / (sh.n_q / sh.n_kv)) as usize;
                        let qo = (ti as usize * sh.n_q as usize + h as usize) * hd;
                        let mut sc = Vec::with_capacity((p + 1 - st) as usize);
                        for j in st..=p {
                            let phys = bt[(j / bs) as usize] as usize;
                            let ko = (phys * bs as usize + (j % bs) as usize) * row + kvh * hd;
                            let mut d = 0f64;
                            for x in 0..hd {
                                d += qh[qo + x] as f64 * kf[ko + x] as f64;
                            }
                            let mut z = d * scale as f64;
                            if sh.softcap > 0.0 {
                                z = sh.softcap as f64 * (z / sh.softcap as f64).tanh();
                            }
                            sc.push((z, ko));
                        }
                        let m = sc.iter().map(|x| x.0).fold(f64::MIN, f64::max);
                        let l: f64 = sc.iter().map(|x| (x.0 - m).exp()).sum();
                        for x in 0..hd {
                            let r: f64 = sc.iter().map(|&(z, ko)| (z - m).exp() * vf[ko + x] as f64).sum::<f64>() / l;
                            e_old = e_old.max((a[qo + x] as f64 - r).abs());
                            e_new = e_new.max((b[qo + x] as f64 - r).abs());
                        }
                    }
                }
                println!(
                    "{:<24} {:>4} {:>6} {:>9.3} {:>9.3} {:>6.2}x {:>8.2} {:>8.2} {:>10.2e} {:>10.3} {:.1e}/{:.1e}{}",
                    sh.name,
                    if dtype == 2 { "fp8" } else { "bf16" },
                    start,
                    ms_old,
                    ms_new,
                    ms_old / ms_new,
                    tf(ms_old),
                    tf(ms_new),
                    maxd,
                    maxr,
                    e_old,
                    e_new,
                    if nan > 0 { format!("  NONFINITE={nan}") } else { String::new() }
                );
            }
        }
    }
    Ok(())
}
