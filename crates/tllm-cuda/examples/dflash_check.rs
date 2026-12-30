//! DFlash2 drafter numerics check: feed deterministic pseudo-random target features into the
//! paged drafter, draft one block, and dump inputs/outputs for an offline reference.
//!
//!   dflash_check <dflash.gguf> <target.gguf> <out_dir>
//!
//! Env: `N_CTX` (context rows, default 40), `ANCHOR` (token, default 1234), `N_DRAFT` (default 15).
//! Writes `feats.f32` (`[N_CTX, n_taps * hidden]`), `normed.f32` (block rows after the draft's
//! final norm, `[N_DRAFT + 1, hidden]`), `cands.txt` (per-row top-k `id:logit`) and
//! `draft.txt` (drafted tokens), and prints them.

use std::io::Write;
use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::CudaContext;
use tllm_cuda::dflash::{Dflash2Draft, IngestSeg};
use tllm_cuda::ptx::Kernels;
use tllm_cuda::quant::{IsqMode, QuantWeight};
use tllm_gguf::Gguf;

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    let (df_path, tgt_path, out) = (
        a.get(1).context("usage: dflash_check <dflash.gguf> <target.gguf> <out_dir>")?,
        a.get(2).context("target gguf")?,
        std::path::PathBuf::from(a.get(3).context("out dir")?),
    );
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n_ctx, anchor, n_draft) = (env("N_CTX", 40), env("ANCHOR", 1234) as u32, env("N_DRAFT", 15));
    std::fs::create_dir_all(&out)?;

    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let k = Kernels::load(&ctx)?;
    let mut df = Dflash2Draft::load(df_path, &ctx, s.clone())?;
    let cfg = df.config().clone();
    let g = Gguf::open(tgt_path)?;
    let embd = QuantWeight::load_2d(&g, &s, "token_embd.weight", IsqMode::None)?;
    let lm = QuantWeight::load_2d(&g, &s, "output.weight", IsqMode::None)?;
    let vocab = lm.n_out;
    let (h, fw) = (cfg.hidden, df.feat_width());

    // Deterministic features ~ N(0, 1)-ish (sum of uniforms), scaled like residual-stream rows.
    let mut st = 0x2545_f491_4f6c_dd1du64;
    let mut uni = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let feats: Vec<f32> = (0..n_ctx * fw).map(|_| (uni() + uni() + uni() + uni()) * 1.7).collect();
    std::fs::File::create(out.join("feats.f32"))?.write_all(&f32_bytes(&feats))?;
    let feats_dev = s.clone_htod(&feats)?;
    // Two ingests (prefix, then the rest) to exercise appends.
    let split = n_ctx * 3 / 4;
    let mut a_dev = s.alloc_zeros::<f32>(split * fw)?;
    s.memcpy_dtod(&feats_dev.slice(0..split * fw), &mut a_dev)?;
    let mut b_dev = s.alloc_zeros::<f32>((n_ctx - split) * fw)?;
    s.memcpy_dtod(&feats_dev.slice(split * fw..n_ctx * fw), &mut b_dev)?;
    df.ingest(&a_dev, split, &[IngestSeg { seq: 7, pos0: 0, row0: 0, n: split }])?;
    df.ingest(&b_dev, n_ctx - split, &[IngestSeg { seq: 7, pos0: split, row0: 0, n: n_ctx - split }])?;

    let s2: Arc<_> = s.clone();
    let mut normed_h = Vec::new();
    let mut head =
        |normed: &cudarc::driver::CudaSlice<f32>, rows: usize, top_k: usize| -> Result<Vec<Vec<(u32, f32)>>> {
            normed_h = s2.clone_dtoh(&normed.slice(0..rows * h))?;
            let mut logits = s2.alloc_zeros::<f32>(rows * vocab)?;
            lm.matmul(&k, &mut logits, normed, None, rows as u32)?;
            let lg = s2.clone_dtoh(&logits)?;
            Ok((0..rows)
                .map(|r| {
                    let row = &lg[r * vocab..(r + 1) * vocab];
                    let mut idx: Vec<usize> = (0..vocab).collect();
                    idx.select_nth_unstable_by(top_k - 1, |&x, &y| row[y].total_cmp(&row[x]));
                    idx.truncate(top_k);
                    idx.sort_by(|&x, &y| row[y].total_cmp(&row[x]));
                    idx.into_iter().map(|i| (i as u32, row[i])).collect()
                })
                .collect())
        };
    let t0 = std::time::Instant::now();
    let mut cands_dump = Vec::new();
    let draft = {
        let mut wrapped = |n: &cudarc::driver::CudaSlice<f32>, rows: usize, top_k: usize| {
            let c = head(n, rows, top_k)?;
            cands_dump = c.clone();
            Ok(c)
        };
        df.draft(7, anchor, n_ctx, n_draft, &embd, &mut wrapped)?
    };
    eprintln!("draft {:.2} ms (incl. host top-k)", t0.elapsed().as_secs_f64() * 1e3);
    std::fs::File::create(out.join("normed.f32"))?.write_all(&f32_bytes(&normed_h))?;
    let mut cf = std::fs::File::create(out.join("cands.txt"))?;
    for row in &cands_dump {
        let line: Vec<String> = row.iter().map(|(t, l)| format!("{t}:{l:.4}")).collect();
        writeln!(cf, "{}", line.join(" "))?;
    }
    std::fs::write(out.join("draft.txt"), format!("{draft:?}\n"))?;
    println!("taps {:?} n_ctx {n_ctx} anchor {anchor}", cfg.target_layers);
    println!("normed[1][0..6] {:?}", &normed_h[h..h + 6]);
    println!("draft {draft:?}");
    Ok(())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
