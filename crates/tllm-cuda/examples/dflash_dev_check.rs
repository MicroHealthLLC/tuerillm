//! DFlash2 on-device head merge + selector walk vs the host path, on ONE GPU.
//!
//!   dflash_dev_check <dflash.gguf> <target.gguf>
//!
//! Loads the drafter, the target `token_embd` and `W` vocab shards of `output.weight` (env `W`,
//! default 4, simulating the TP ranks on one card), ingests `N_CTX` pseudo-random feature rows,
//! then for every draft length in `KS` (default `7,15`) drafts `ITERS` times (default 6) with
//! (a) the host head (per-shard chunk top-k + host merge + host walk, as `glimmer_tp::dflash_head`)
//! and (b) the device head (`spec_k_pack_topk` per shard + `spec_k_merge_walk_q8`), printing
//! both drafts and median wall times. Exit code 1 if the drafts differ.

use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaSlice};
use tllm_cuda::dflash::{Dflash2Draft, IngestSeg, SpecK};
use tllm_cuda::ptx::Kernels;
use tllm_cuda::quant::{IsqMode, QuantWeight};
use tllm_gguf::Gguf;

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let df_path = a.get(1).context("usage: dflash_dev_check <dflash.gguf> <target.gguf>")?;
    let tgt_path = a.get(2).context("target gguf")?;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n_ctx, w, iters) = (env("N_CTX", 300), env("W", 4), env("ITERS", 6));
    let ks: Vec<usize> = std::env::var("KS")
        .unwrap_or_else(|_| "7,15".into())
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();

    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let k = Kernels::load(&ctx)?;
    let sk = SpecK::load(&ctx).context("spec_k kernels missing from the embedded PTX")?;
    let mut df = Dflash2Draft::load(df_path, &ctx, s.clone())?;
    anyhow::ensure!(df.has_dev_walk(), "drafter has no device walk");
    let cfg = df.config().clone();
    let g = Gguf::open(tgt_path)?;
    let embd = QuantWeight::load_2d(&g, &s, "token_embd.weight", IsqMode::None)?;
    let vocab = embd.n_out;
    anyhow::ensure!(vocab % w == 0, "vocab {vocab} % W {w} != 0");
    let vs = vocab / w;
    let shards: Vec<QuantWeight> = (0..w)
        .map(|gi| QuantWeight::load_2d_col_shard(&g, &s, "output.weight", IsqMode::None, gi * vs, vs))
        .collect::<Result<_>>()?;
    let (h, fw, top_k, blk) = (cfg.hidden, df.feat_width(), cfg.selector_top_k, cfg.block_size);
    // Same split rule as `MuseGlimmerTpBackend::attach_dflash`.
    let split = (1..=32usize).rev().find(|&d| vs.is_multiple_of(d) && vs / d >= 4 * top_k).unwrap_or(1);
    let chunk = vs / split;
    eprintln!("[dev-check] W {w} vocab_sh {vs} split {split} chunk {chunk} top_k {top_k} block {blk}");

    let mut st = 0x2545_f491_4f6c_dd1du64;
    let mut uni = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let feats: Vec<f32> = (0..n_ctx * fw).map(|_| (uni() + uni() + uni() + uni()) * 1.7).collect();
    let feats_dev = s.clone_htod(&feats)?;
    df.ingest(&feats_dev, n_ctx, &[IngestSeg { seq: 7, pos0: 0, row0: 0, n: n_ctx }])?;

    let mut logits: Vec<CudaSlice<f32>> = (0..w).map(|_| s.alloc_zeros::<f32>(blk * vs)).collect::<Result<_, _>>()?;
    let mut idx: Vec<CudaSlice<u32>> =
        (0..w).map(|_| s.alloc_zeros::<u32>(blk * split * top_k)).collect::<Result<_, _>>()?;
    let mut pk_i: Vec<CudaSlice<u32>> = (0..w).map(|_| s.alloc_zeros::<u32>(blk * top_k)).collect::<Result<_, _>>()?;
    let mut pk_v: Vec<CudaSlice<f32>> = (0..w).map(|_| s.alloc_zeros::<f32>(blk * top_k)).collect::<Result<_, _>>()?;
    let lens = s.clone_htod(&vec![chunk as u32; blk * split])?;
    let mut nrm = s.alloc_zeros::<f32>(blk * h)?;

    let mut bad = 0usize;
    let anchor = 1234u32;
    for &nd in &ks {
        let mut t_host = Vec::new();
        let mut t_dev = Vec::new();
        let (mut d_host, mut d_dev) = (Vec::new(), Vec::new());
        for _ in 0..iters {
            // (a) host: per-shard chunk top-k, host merge, host walk inside `draft`.
            let t0 = std::time::Instant::now();
            let mut head = |normed: &CudaSlice<f32>, rows: usize, tk: usize| -> Result<Vec<Vec<(u32, f32)>>> {
                let n_eff = rows - 1;
                s.memcpy_dtod(&normed.slice(h..rows * h), &mut nrm.slice_mut(0..n_eff * h))?;
                let mut cand: Vec<Vec<(u32, f32)>> = vec![Vec::new(); rows];
                for gi in 0..w {
                    shards[gi].matmul(&k, &mut logits[gi], &nrm, None, n_eff as u32)?;
                    k.dsa_topk_select_rows(
                        &mut idx[gi],
                        &logits[gi],
                        (n_eff * split) as u32,
                        chunk as u32,
                        0,
                        tk as u32,
                        tk as u32,
                        0,
                        Some(&lens),
                    )?;
                    let ih = s.clone_dtoh(&idx[gi].slice(0..n_eff * split * tk))?;
                    let lh = s.clone_dtoh(&logits[gi].slice(0..n_eff * vs))?;
                    for (i, &t) in ih.iter().enumerate() {
                        let cr = i / tk;
                        let (r, c) = (cr / split, cr % split);
                        let col = c * chunk + t as usize;
                        cand[1 + r].push(((gi * vs + col) as u32, lh[r * vs + col]));
                    }
                }
                let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
                for row in cand.iter_mut().skip(1) {
                    row.sort_by(cmp);
                    row.truncate(tk);
                }
                Ok(cand)
            };
            d_host = df.draft(7, anchor, n_ctx, nd, &embd, &mut head)?;
            t_host.push(t0.elapsed().as_secs_f64() * 1e3);

            // (b) device: pack per shard, lists into the drafter's buffers, walk on device.
            let t1 = std::time::Instant::now();
            let mut never = |_: &CudaSlice<f32>, _: usize, _: usize| -> Result<Vec<Vec<(u32, f32)>>> {
                anyhow::bail!("host head must not run on the device path")
            };
            let mut head_dev = |normed: &CudaSlice<f32>,
                                rows: usize,
                                tk: usize,
                                ci: &mut CudaSlice<u32>,
                                cv: &mut CudaSlice<f32>|
             -> Result<Option<usize>> {
                let n_eff = rows - 1;
                let list = n_eff * tk;
                s.memcpy_dtod(&normed.slice(h..rows * h), &mut nrm.slice_mut(0..n_eff * h))?;
                for gi in 0..w {
                    shards[gi].matmul(&k, &mut logits[gi], &nrm, None, n_eff as u32)?;
                    k.dsa_topk_select_rows(
                        &mut idx[gi],
                        &logits[gi],
                        (n_eff * split) as u32,
                        chunk as u32,
                        0,
                        tk as u32,
                        tk as u32,
                        0,
                        Some(&lens),
                    )?;
                    sk.pack_topk(
                        &s,
                        &mut pk_i[gi],
                        &mut pk_v[gi],
                        &idx[gi],
                        &logits[gi],
                        n_eff as u32,
                        split as u32,
                        chunk as u32,
                        vs as u32,
                        tk as u32,
                        (gi * vs) as u32,
                    )?;
                    s.memcpy_dtod(&pk_i[gi].slice(0..list), &mut ci.slice_mut(gi * list..(gi + 1) * list))?;
                    s.memcpy_dtod(&pk_v[gi].slice(0..list), &mut cv.slice_mut(gi * list..(gi + 1) * list))?;
                }
                Ok(Some(w))
            };
            d_dev = df.draft_dev(7, anchor, n_ctx, nd, &embd, &mut never, Some(&mut head_dev))?;
            t_dev.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let same = d_host == d_dev;
        if !same {
            bad += 1;
        }
        println!(
            "k {nd}: host {:.2} ms  device {:.2} ms  match {same}\n  host   {d_host:?}\n  device {d_dev:?}",
            med(&mut t_host),
            med(&mut t_dev)
        );
    }
    let _: Arc<_> = s;
    if bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}
