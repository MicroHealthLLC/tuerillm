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
    if fused.is_empty() || n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) {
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

#[cfg(test)]
mod tests {
    use tllm_gguf::write::Builder;
    use tllm_gguf::{GgmlType, Value};

    /// `ssm_ba` rows `[beta(g) | alpha(g)]` per key head split into value-head-ordered beta / alpha weights.
    #[test]
    fn fused_ssm_ba_splits_per_key_head() {
        let (n_in, n_k, n_v) = (3usize, 2usize, 4usize);
        // Row r holds [r, r, r] so a row's origin is readable from its value.
        let data: Vec<u8> = (0..2 * n_v).flat_map(|r| (0..n_in).flat_map(move |_| (r as f32).to_le_bytes())).collect();
        let bytes = Builder::new()
            .kv("general.architecture", Value::String("qwen3next".into()))
            .kv("qwen3next.ssm.group_count", Value::U32(n_k as u32))
            .kv("qwen3next.ssm.time_step_rank", Value::U32(n_v as u32))
            .tensor("blk.0.ssm_ba.weight", &[n_in as u64, (2 * n_v) as u64], GgmlType::F32, data)
            .build();
        let dir = std::env::temp_dir().join(format!("tllm-wgpu-ssmba-{}", crate::test_uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        std::fs::write(&path, bytes).unwrap();
        let g = super::open_gguf(&path).unwrap();
        let rows = |name: &str| -> Vec<f32> {
            let t = g.tensor(name).unwrap();
            assert_eq!(t.dims, vec![n_in as u64, n_v as u64]);
            g.tensor_bytes(t)
                .unwrap()
                .chunks_exact(4 * n_in)
                .map(|r| f32::from_le_bytes(r[..4].try_into().unwrap()))
                .collect()
        };
        // Key head 0: beta rows 0,1 / alpha rows 2,3; key head 1: beta rows 4,5 / alpha rows 6,7.
        assert_eq!(rows("blk.0.ssm_beta.weight"), vec![0.0, 1.0, 4.0, 5.0]);
        assert_eq!(rows("blk.0.ssm_alpha.weight"), vec![2.0, 3.0, 6.0, 7.0]);
        let _ = std::fs::remove_dir_all(dir);
    }
}
