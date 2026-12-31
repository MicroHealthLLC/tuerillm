//! Load-time tensor fix-ups for GGUF architectures that share a graph with a supported family but store a
//! projection differently.
//!
//! `qwen3next` (Qwen3-Coder-Next) is the Qwen3.5 Gated DeltaNet hybrid, except that its GGUF keeps the two
//! per-value-head scalars as ONE fused `ssm_ba` weight laid out per key head: for key head `h` the rows are
//! `[beta(g) | alpha(g)]` with `g = n_v_heads / n_k_heads` (llama.cpp `qwen3next.cpp`, `build_layer_attn_linear`).
//! The engine loads `ssm_beta` / `ssm_alpha` (value-head order `h * g + j`), so those are split out here
//! once, as in-memory tensors (rows of a quantized weight are independent, so this is a plain row gather).

use std::path::Path;

use anyhow::{Context, Result};
use tllm_gguf::Gguf;

/// Open a GGUF and apply the architecture fix-ups.
pub(crate) fn open_gguf(path: &Path) -> Result<Gguf> {
    let mut g = Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
    split_fused_ssm_ba(&mut g)?;
    Ok(g)
}

/// Split every `blk.N.ssm_ba.weight` into `ssm_beta.weight` + `ssm_alpha.weight` (no-op without fused tensors).
pub(crate) fn split_fused_ssm_ba(g: &mut Gguf) -> Result<()> {
    let Some(arch) = g.architecture().map(str::to_owned) else { return Ok(()) };
    let n_k = g.get_u64(&format!("{arch}.ssm.group_count")).unwrap_or(0) as usize;
    let n_v = g.get_u64(&format!("{arch}.ssm.time_step_rank")).unwrap_or(0) as usize;
    let fused: Vec<String> =
        g.tensors.iter().filter(|t| t.name.ends_with(".ssm_ba.weight")).map(|t| t.name.clone()).collect();
    if fused.is_empty() || n_k == 0 || n_v == 0 || n_v % n_k != 0 {
        return Ok(());
    }
    let grp = n_v / n_k;
    for name in fused {
        let t = g.tensor(&name)?.clone();
        let n_in = t.dims[0];
        let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
        anyhow::ensure!(rows == 2 * n_v, "{name}: {rows} rows != 2 * n_v_heads ({})", 2 * n_v);
        let row_bytes = t.ty.bytes_for(n_in);
        let src = g.tensor_bytes(&t)?;
        let (mut beta, mut alpha) = (Vec::with_capacity(n_v * row_bytes), Vec::with_capacity(n_v * row_bytes));
        for kh in 0..n_k {
            for j in 0..grp {
                let b = (kh * 2 * grp + j) * row_bytes;
                let a = (kh * 2 * grp + grp + j) * row_bytes;
                beta.extend_from_slice(&src[b..b + row_bytes]);
                alpha.extend_from_slice(&src[a..a + row_bytes]);
            }
        }
        let base = name.trim_end_matches(".ssm_ba.weight");
        g.add_owned_tensor(&format!("{base}.ssm_beta.weight"), vec![n_in, n_v as u64], t.ty, &beta)?;
        g.add_owned_tensor(&format!("{base}.ssm_alpha.weight"), vec![n_in, n_v as u64], t.ty, &alpha)?;
    }
    Ok(())
}
