//! Multi-bit GGUF weight container (`QuantWeight`), per-tensor heterogeneous dispatch
//! (`UD-*` / `*_K_M` / `*_K_XL`), and optional In-Situ Quantization (`--isq`).

use std::sync::Arc;

use anyhow::{bail, Context, Result};
use cudarc::driver::{CudaSlice, CudaStream};
use tllm_core::ops;
use tllm_gguf::{GgmlType, Gguf, TensorInfo};

use crate::ptx::Kernels;

/// Optional In-Situ Quantization mode: converts unquantized (`F32`/`BF16`/`F16`) weights
/// into a compact block format on the fly during model load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IsqMode {
    #[default]
    None,
    Q8_0,
    Q4K,
    Q4_0,
}

impl IsqMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "auto" => Ok(Self::None),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_k" | "q4k" | "q4_k_m" | "q4_k_s" => Ok(Self::Q4K),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            other => bail!("unsupported ISQ format {other:?} (expected none, q8_0, q4_k, or q4_0)"),
        }
    }
}

/// Host-staged (and optionally ISQ-quantized) 2-D weight buffer (`[n_out, n_in]`).
/// Allows replicated tensors across multi-GPU TP groups (e.g. TP8) to be quantized ONCE
/// on the CPU via [`QuantWeight::prepare_2d_host`] and uploaded per GPU via [`Self::upload`].
#[derive(Debug, Clone)]
pub struct PreQuantizedHost {
    pub ty: GgmlType,
    pub bytes: Vec<u8>,
    pub n_in: usize,
    pub n_out: usize,
}

impl PreQuantizedHost {
    /// Prepare a host byte buffer from raw GGUF slice `raw`, applying `isq` once on CPU if applicable.
    pub fn from_raw_slice(ty: GgmlType, raw: &[u8], n_in: usize, n_out: usize, isq: IsqMode) -> Result<Self> {
        if !ty.has_gpu_kernel() {
            // IQ2/IQ3/IQ1/Q1_0: no native dequant kernel yet; requantize to Q8_0 (near-lossless, fast kernels).
            let packed = requant_to_q8_0(ty, raw, n_in, n_out)?;
            return Ok(Self { ty: GgmlType::Q8_0, bytes: packed, n_in, n_out });
        }
        if let Some((target_ty, packed)) = quantize_host_if_isq(ty, raw, n_in, n_out, isq)? {
            return Ok(Self { ty: target_ty, bytes: packed, n_in, n_out });
        }
        Ok(Self { ty, bytes: raw.to_vec(), n_in, n_out })
    }

    /// Upload the pre-quantized host buffer onto GPU stream `s`.
    pub fn upload(&self, s: &Arc<CudaStream>) -> Result<QuantWeight> {
        Ok(QuantWeight {
            bytes: upload_padded(s, &self.bytes)?,
            ty: self.ty,
            n_in: self.n_in,
            n_out: self.n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        })
    }
}

/// Re-quantize `n_out` rows of `n_in` weights of a type without a GPU kernel (IQ1/IQ2/IQ3, `Q1_0`, `Q2_0`)
/// to `Q8_0`. Costs ~8.5 bits/weight of VRAM (never BF16) and runs the tuned Q8_0 GEMV/GEMM/MoE kernels.
pub fn requant_to_q8_0(ty: GgmlType, raw: &[u8], n_in: usize, n_out: usize) -> Result<Vec<u8>> {
    if !n_in.is_multiple_of(32) {
        bail!("cannot re-quantize {ty:?} with n_in {n_in} (not a multiple of 32)");
    }
    let row_src = ty.bytes_for(n_in as u64);
    if raw.len() < row_src * n_out {
        bail!("short tensor data for {ty:?} [{n_in}, {n_out}]");
    }
    let mut row = vec![0.0f32; n_in];
    let mut packed = Vec::with_capacity(GgmlType::Q8_0.bytes_for((n_in * n_out) as u64));
    for r in 0..n_out {
        ops::dequant_gguf_row(ty, &raw[r * row_src..(r + 1) * row_src], &mut row)?;
        ops::quantize_q8_0(&row, &mut packed);
    }
    Ok(packed)
}

fn quantize_host_if_isq(
    ty: GgmlType,
    raw: &[u8],
    n_in: usize,
    n_out: usize,
    isq: IsqMode,
) -> Result<Option<(GgmlType, Vec<u8>)>> {
    let can_isq =
        isq != IsqMode::None && matches!(ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16) && n_in.is_multiple_of(32);
    if !can_isq {
        return Ok(None);
    }
    let row_src = ty.bytes_for(n_in as u64);
    let effective_isq = if isq == IsqMode::Q4K && !n_in.is_multiple_of(256) { IsqMode::Q4_0 } else { isq };
    let target_ty = match effective_isq {
        IsqMode::Q8_0 => GgmlType::Q8_0,
        IsqMode::Q4K => GgmlType::Q4K,
        IsqMode::Q4_0 => GgmlType::Q4_0,
        IsqMode::None => unreachable!(),
    };
    let mut packed = Vec::with_capacity(target_ty.bytes_for((n_in * n_out) as u64));
    let mut row_f32 = vec![0.0f32; n_in];
    for r in 0..n_out {
        ops::dequant_gguf_row(ty, &raw[r * row_src..(r + 1) * row_src], &mut row_f32)?;
        match effective_isq {
            IsqMode::Q8_0 => ops::quantize_q8_0(&row_f32, &mut packed),
            IsqMode::Q4K => ops::quantize_q4_k(&row_f32, &mut packed),
            IsqMode::Q4_0 => ops::quantize_q4_0(&row_f32, &mut packed),
            IsqMode::None => unreachable!(),
        }
    }
    Ok(Some((target_ty, packed)))
}

/// Device-resident weight matrix `[n_out, n_in]` stored in its native compressed GGUF format.
/// Supports mixed-precision GGUFs (e.g. Unsloth `UD-Q4_K_XL` where embeddings/attention are
/// `Q8_0`/`BF16`/`Q6_K` while FFN tensors are `Q4_K`/`Q5_K`/`MXFP4`).
pub struct QuantWeight {
    pub bytes: CudaSlice<u8>,
    pub ty: GgmlType,
    pub n_in: usize,
    pub n_out: usize,
    /// Tensor-level multiplier applied to the matmul output (`1.0` except NVFP4 HF checkpoints with a
    /// `weight_scale_2` / `weight_global_scale`). Fused kernels that bypass [`QuantWeight::matmul`] must
    /// check [`QuantWeight::has_out_scale`].
    pub out_scale: f32,
    /// Optional canonical `TLLM-W4` Marlin-tiled representation (`kernels/cuda/tllm_w4_marlin.cu`).
    /// When present, raw `bytes` is shrunk to a 16-byte stub to avoid double-buffering VRAM.
    pub w4: Option<Box<crate::w4_marlin::W4Weight>>,
    /// Optional canonical `TLLM-W8` Tensor-Core representation (`kernels/cuda/tllm_w8.cu`, `1.00×` `Q8_0`).
    /// When present, raw `bytes` is shrunk to a 16-byte stub to avoid double-buffering VRAM.
    pub w8: Option<Box<crate::w4_marlin::W8Weight>>,
    /// Optional `TLLM-Compact-U8 Q4_K` representation (`kernels/cuda/tllm_compact_q4k.cu`, `1.028×`).
    /// When present, raw `bytes` is shrunk to a 16-byte stub to avoid double-buffering VRAM.
    pub cu8: Option<Box<crate::w4_marlin::Cu8Q4kWeight>>,
    /// Optional canonical `TLLM-INT8` Tensor-Core representation (`kernels/cuda/tllm_int8_marlin.cu`).
    /// Boxed to keep `QuantWeight` compact.
    pub i8tc: Option<Box<crate::w4_marlin::I8tcWeight>>,
}

impl QuantWeight {
    /// Prepare (and optionally ISQ-quantize) a 2-D GGUF weight tensor once on the host CPU so it
    /// can be uploaded across multiple TP GPU streams via [`PreQuantizedHost::upload`].
    pub fn prepare_2d_host(g: &Gguf, name: &str, isq: IsqMode) -> Result<PreQuantizedHost> {
        let t = g.tensor(name)?;
        if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 2-D tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        PreQuantizedHost::from_raw_slice(t.ty, g.tensor_bytes(t)?, n_in, n_out, isq)
            .with_context(|| format!("preparing host weight {name} ({:?} [{n_in}, {n_out}])", t.ty))
    }

    /// Upload a weight repacked by the shared HF quant loader ([`tllm_core::hfquant`]), keeping its tensor-level
    /// `out_scale` (NVFP4) for [`Self::matmul`].
    pub fn from_host_weight(hw: &tllm_core::hfquant::HostWeight, stream: &Arc<CudaStream>) -> Result<Self> {
        let mut w = Self::from_raw_slice(hw.ty, &hw.bytes, hw.n_in, hw.n_out, stream, IsqMode::None)?;
        w.out_scale = hw.out_scale;
        Ok(w)
    }

    /// Upload a 2-D GGUF weight tensor (`dims = [n_in, n_out]` in ggml order, allowing trailing `1`s)
    /// onto `stream`, optionally applying In-Situ Quantization (`isq`) if the stored tensor is `F32`/`BF16`/`F16`.
    pub fn load_2d(g: &Gguf, stream: &Arc<CudaStream>, name: &str, isq: IsqMode) -> Result<Self> {
        let t = g.tensor(name)?;
        if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 2-D tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        let mut w = Self::from_raw_slice(t.ty, g.tensor_bytes(t)?, n_in, n_out, stream, isq)
            .with_context(|| format!("uploading {name} ({:?} [{n_in}, {n_out}])", t.ty))?;
        // HF-checkpoint adapter side channel: `<name>.oscale` = tensor-level output multiplier (NVFP4).
        if let Some(sc) = oscale_of(g, name)? {
            w.out_scale = sc;
        }
        Ok(w)
    }

    /// Upload a 2-D GGUF weight tensor converting `F32` to `BF16` (RNE) when `n_in` is even so
    /// prefill matmuls hit the coalesced `gemm_bf16_mma` Tensor-Core fast path (2x less VRAM and
    /// >10x faster than generic F32 decoding on MoE routers).
    pub fn load_2d_bf16(g: &Gguf, stream: &Arc<CudaStream>, name: &str) -> Result<Self> {
        let t = g.tensor(name)?;
        if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 2-D tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        let raw = g.tensor_bytes(t)?;
        if t.ty == GgmlType::F32 && n_in.is_multiple_of(2) && raw.len() == n_in * n_out * 4 {
            let mut bf16 = Vec::with_capacity(n_in * n_out * 2);
            for c in raw.as_chunks::<4>().0 {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let b: u16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let rb = 0x0000_7fff + ((bits >> 16) & 1);
                    (bits.wrapping_add(rb) >> 16) as u16
                };
                bf16.extend_from_slice(&b.to_le_bytes());
            }
            return Self::from_raw_slice(GgmlType::BF16, &bf16, n_in, n_out, stream, IsqMode::None)
                .with_context(|| format!("uploading bf16-converted {name} ([{n_in}, {n_out}])"));
        }
        Self::from_raw_slice(t.ty, raw, n_in, n_out, stream, IsqMode::None)
            .with_context(|| format!("uploading {name} ({:?} [{n_in}, {n_out}])", t.ty))
    }

    /// Upload a contiguous column-parallel output-row shard `[row_start .. row_start + row_count]`
    /// of a 2-D GGUF weight tensor (`dims = [n_in, n_out]`) onto `stream`.
    pub fn load_2d_col_shard(
        g: &Gguf,
        stream: &Arc<CudaStream>,
        name: &str,
        isq: IsqMode,
        row_start: usize,
        row_count: usize,
    ) -> Result<Self> {
        let t = g.tensor(name)?;
        if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 2-D tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        if row_start + row_count > n_out {
            bail!("{name}: col shard [{row_start}..{}] exceeds n_out {n_out}", row_start + row_count);
        }
        let row_bytes = t.ty.bytes_for(n_in as u64);
        let raw = g.tensor_bytes(t)?;
        let slice = &raw[row_start * row_bytes..(row_start + row_count) * row_bytes];
        Self::from_raw_slice(t.ty, slice, n_in, row_count, stream, isq)
            .with_context(|| format!("uploading col shard {name}[{row_start}..{}] ({:?})", row_start + row_count, t.ty))
    }

    /// Concatenate multiple output-row slices `(tensor_name, row_start, row_count)` that share the
    /// same `n_in` and `GgmlType` into a single fused column-parallel `QuantWeight` on `stream`.
    pub fn concat_2d_col_shards(
        g: &Gguf,
        stream: &Arc<CudaStream>,
        parts: &[(&str, usize, usize)],
        isq: IsqMode,
    ) -> Result<Self> {
        if parts.is_empty() {
            bail!("concat_2d_col_shards: empty parts");
        }
        let first_t = g.tensor(parts[0].0)?;
        if first_t.dims.len() < 2 || first_t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{}: expected 2-D tensor, got dims {:?}", parts[0].0, first_t.dims);
        }
        let n_in = first_t.dims[0] as usize;
        let ty = first_t.ty;
        let row_bytes = ty.bytes_for(n_in as u64);
        let total_rows: usize = parts.iter().map(|p| p.2).sum();
        let mut buf = Vec::with_capacity(total_rows * row_bytes);
        for &(name, r_start, r_cnt) in parts {
            let t = g.tensor(name)?;
            if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) || t.dims[0] as usize != n_in {
                bail!("{name}: incompatible dims {:?} for concat (expected n_in={n_in})", t.dims);
            }
            if t.ty != ty {
                bail!("{name}: incompatible type {:?} for concat (expected {:?})", t.ty, ty);
            }
            let n_out = t.dims[1] as usize;
            if r_start + r_cnt > n_out {
                bail!("{name}: slice [{r_start}..{}] exceeds n_out {n_out}", r_start + r_cnt);
            }
            let raw = g.tensor_bytes(t)?;
            buf.extend_from_slice(&raw[r_start * row_bytes..(r_start + r_cnt) * row_bytes]);
        }
        Self::from_raw_slice(ty, &buf, n_in, total_rows, stream, isq)
    }

    /// Try to concatenate full 2-D GGUF tensors `names` when they share `n_in` and `GgmlType`.
    /// Returns `Ok(None)` when types differ (heterogeneous mixed-quant layers) or `TLLM_FUSED_PROJ=0`.
    pub fn try_concat_2d(g: &Gguf, stream: &Arc<CudaStream>, names: &[&str], isq: IsqMode) -> Result<Option<Self>> {
        if names.len() < 2 || std::env::var("TLLM_FUSED_PROJ").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let mut parts = Vec::with_capacity(names.len());
        let first = g.tensor(names[0])?;
        if first.dims.len() < 2 || first.dims[2..].iter().any(|&d| d != 1) {
            return Ok(None);
        }
        let n_in = first.dims[0] as usize;
        let ty = first.ty;
        for &name in names {
            let Ok(t) = g.tensor(name) else { return Ok(None) };
            if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) || t.dims[0] as usize != n_in || t.ty != ty {
                return Ok(None);
            }
            parts.push((name, 0usize, t.dims[1] as usize));
        }
        Self::concat_2d_col_shards(g, stream, &parts, isq).map(Some)
    }

    /// Concatenate already-uploaded device `QuantWeight` slices when they share `(n_in, ty)`.
    /// Appends 16 bytes of zero slack so `gemv_q8_0_v4` 16-byte loads are always eligible.
    pub fn concat_device(stream: &Arc<CudaStream>, parts: &[&Self]) -> Result<Option<Self>> {
        if parts.len() < 2 || std::env::var("TLLM_FUSED_PROJ").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let n_in = parts[0].n_in;
        let ty = parts[0].ty;
        if parts.iter().any(|p| p.n_in != n_in || p.ty != ty) {
            return Ok(None);
        }
        let row_bytes = ty.bytes_for(n_in as u64);
        let total_rows: usize = parts.iter().map(|p| p.n_out).sum();
        let total_bytes = total_rows * row_bytes;
        let mut dst = stream.alloc_zeros::<u8>((total_bytes + 16).next_multiple_of(16))?;
        let mut off = 0usize;
        for p in parts {
            let nb = p.n_out * row_bytes;
            stream.memcpy_dtod(&p.bytes.slice(0..nb), &mut dst.slice_mut(off..off + nb))?;
            off += nb;
        }
        Ok(Some(Self {
            bytes: dst,
            ty,
            n_in,
            n_out: total_rows,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        }))
    }

    /// Upload a row-parallel input-column shard `[col_start .. col_start + col_count]`
    /// of a 2-D GGUF weight tensor (`dims = [n_in, n_out]`) onto `stream`.
    pub fn load_2d_row_shard(
        g: &Gguf,
        stream: &Arc<CudaStream>,
        name: &str,
        isq: IsqMode,
        col_start: usize,
        col_count: usize,
    ) -> Result<Self> {
        let t = g.tensor(name)?;
        if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 2-D tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        if col_start + col_count > n_in {
            bail!("{name}: row shard [{col_start}..{}] exceeds n_in {n_in}", col_start + col_count);
        }
        let raw = g.tensor_bytes(t)?;
        let full_row_bytes = t.ty.bytes_for(n_in as u64);
        let (blk_elems, blk_b) = t.ty.block();
        let blk = blk_elems as usize;
        if col_start.is_multiple_of(blk) && col_count.is_multiple_of(blk) {
            let blk_bytes = blk_b as usize;
            let off_bytes = (col_start / blk) * blk_bytes;
            let sh_row_bytes = (col_count / blk) * blk_bytes;
            let mut sliced = Vec::with_capacity(n_out * sh_row_bytes);
            for r in 0..n_out {
                let base = r * full_row_bytes + off_bytes;
                sliced.extend_from_slice(&raw[base..base + sh_row_bytes]);
            }
            return Self::from_raw_slice(t.ty, &sliced, col_count, n_out, stream, isq)
                .with_context(|| format!("uploading row shard {name}[..][{col_start}..{}]", col_start + col_count));
        }
        // Fallback when `col_start`/`col_count` splits a 256-elem K-quant super-block: dequantize row & repack as Q8_0.
        if !col_count.is_multiple_of(32) {
            bail!("{name}: row shard col_count {col_count} must be a multiple of 32");
        }
        let mut full_f32 = vec![0.0f32; n_in];
        let mut packed = Vec::with_capacity(GgmlType::Q8_0.bytes_for((col_count * n_out) as u64));
        for r in 0..n_out {
            ops::dequant_gguf_row(t.ty, &raw[r * full_row_bytes..(r + 1) * full_row_bytes], &mut full_f32)?;
            ops::quantize_q8_0(&full_f32[col_start..col_start + col_count], &mut packed);
        }
        Ok(Self {
            bytes: upload_padded(stream, &packed)?,
            ty: GgmlType::Q8_0,
            n_in: col_count,
            n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        })
    }

    /// Row-parallel shard whose natural boundary `valid_start..valid_start + valid_count` splits a
    /// 256-element K-quant super-block (`n_ff / world` not a multiple of 256, e.g. Glimmer TP4
    /// `4992 = 19.5 x 256`). Instead of dequantizing and re-quantizing to `Q8_0` (+89% weight bytes),
    /// ship the super-block-aligned window `win_start..win_start + win_count` bit-exactly and zero the
    /// per-sub-block scales outside the valid range ([`mask_window_row_bytes`]), so the extra columns
    /// contribute exactly `0`. The caller computes the matching activation columns (a few redundant
    /// gate/up rows) so the dot product equals the unsharded one up to f32 summation order.
    #[allow(clippy::too_many_arguments)]
    pub fn load_2d_row_shard_window(
        g: &Gguf,
        stream: &Arc<CudaStream>,
        name: &str,
        win_start: usize,
        win_count: usize,
        valid_start: usize,
        valid_count: usize,
    ) -> Result<Self> {
        let t = g.tensor(name)?;
        if t.dims.len() < 2 || t.dims[2..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 2-D tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        let bytes = mask_window_row_bytes(
            t.ty,
            g.tensor_bytes(t)?,
            n_in,
            n_out,
            win_start,
            win_count,
            valid_start,
            valid_start + valid_count,
        )
        .with_context(|| format!("window row shard {name}"))?;
        Ok(Self {
            bytes: upload_padded(stream, &bytes)?,
            ty: t.ty,
            n_in: win_count,
            n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        })
    }

    /// Upload each expert slice `[n_in, n_out]` from a 3-D GGUF MoE tensor (`dims = [n_in, n_out, n_experts]`).
    pub fn load_3d_experts(g: &Gguf, stream: &Arc<CudaStream>, name: &str, isq: IsqMode) -> Result<Vec<Self>> {
        let t = g.tensor(name)?;
        if t.dims.len() < 3 || t.dims[3..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 3-D expert tensor, got dims {:?}", t.dims);
        }
        let n_exp = t.dims[2] as usize;
        Self::load_3d_expert_range(g, stream, name, isq, 0, n_exp)
    }

    /// Upload a contiguous subset `[exp_start .. exp_start + exp_count]` of experts from a 3-D GGUF MoE tensor.
    pub fn load_3d_expert_range(
        g: &Gguf,
        stream: &Arc<CudaStream>,
        name: &str,
        isq: IsqMode,
        exp_start: usize,
        exp_count: usize,
    ) -> Result<Vec<Self>> {
        let t = g.tensor(name)?;
        if t.dims.len() < 3 || t.dims[3..].iter().any(|&d| d != 1) {
            bail!("{name}: expected 3-D expert tensor, got dims {:?}", t.dims);
        }
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1] as usize;
        let n_exp = t.dims[2] as usize;
        if exp_start + exp_count > n_exp {
            bail!("{name}: expert range [{exp_start}..{}] exceeds {n_exp}", exp_start + exp_count);
        }
        let raw = g.tensor_bytes(t)?;
        let per_exp = t.ty.bytes_for((n_in * n_out) as u64);
        if raw.len() != per_exp * n_exp {
            bail!("{name}: byte size {} != {} * {n_exp}", raw.len(), per_exp);
        }
        let mut out = Vec::with_capacity(exp_count);
        for e in exp_start..(exp_start + exp_count) {
            let slice = &raw[e * per_exp..(e + 1) * per_exp];
            out.push(Self::from_raw_slice(t.ty, slice, n_in, n_out, stream, isq)?);
        }
        Ok(out)
    }

    pub fn from_raw_slice(
        ty: GgmlType,
        raw: &[u8],
        n_in: usize,
        n_out: usize,
        stream: &Arc<CudaStream>,
        isq: IsqMode,
    ) -> Result<Self> {
        if !ty.has_gpu_kernel() {
            let packed = requant_to_q8_0(ty, raw, n_in, n_out)?;
            return Ok(Self {
                bytes: upload_padded(stream, &packed)?,
                ty: GgmlType::Q8_0,
                n_in,
                n_out,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            });
        }
        if let Some((target_ty, packed)) = quantize_host_if_isq(ty, raw, n_in, n_out, isq)? {
            return Ok(Self {
                bytes: upload_padded(stream, &packed)?,
                ty: target_ty,
                n_in,
                n_out,
                out_scale: 1.0,
                w4: None,
                w8: None,
                cu8: None,
                i8tc: None,
            });
        }
        Ok(Self {
            bytes: upload_padded(stream, raw)?,
            ty,
            n_in,
            n_out,
            out_scale: 1.0,
            w4: None,
            w8: None,
            cu8: None,
            i8tc: None,
        })
    }

    /// Execute `y[m, n_out] = x[m, n_in] · Wᵀ` using the optimal kernel for `(self.ty, m)`.
    #[inline]
    pub fn matmul(
        &self,
        k: &Kernels,
        y: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        x_act: Option<&CudaSlice<u8>>,
        m: u32,
    ) -> Result<()> {
        k.gemm_gguf(y, &self.bytes, x, x_act, m, self.n_in as u32, self.n_out as u32, self.ty)?;
        if self.out_scale != 1.0 {
            k.scale(y, self.out_scale, m * self.n_out as u32)?;
        }
        Ok(())
    }

    /// True when the matmul output needs the tensor-level [`Self::out_scale`] (fused kernels must not be used).
    #[inline]
    pub fn has_out_scale(&self) -> bool {
        self.out_scale != 1.0
    }

    /// Extra VRAM bytes required to repack this weight (`0` if unsupported/already repacked).
    pub fn w4_extra_bytes(&self) -> usize {
        if self.w4.is_some()
            || self.w8.is_some()
            || self.cu8.is_some()
            || self.i8tc.is_some()
            || !self.n_in.is_multiple_of(32)
        {
            return 0;
        }
        if crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
            && crate::w4_marlin::W4MarlinKernels::supports_i8tc(self.ty, self.n_in)
        {
            let need = if crate::w4_marlin::W4MarlinKernels::i8sb_enabled()
                && crate::w4_marlin::W4MarlinKernels::supports_i8sb(self.ty, self.n_in)
            {
                crate::w4_marlin::W4MarlinKernels::i8sb_bytes(self.ty, self.n_in, self.n_out)
            } else {
                crate::w4_marlin::W4MarlinKernels::i8tc_bytes(self.ty, self.n_in, self.n_out)
            };
            return need.saturating_sub(self.bytes.len());
        }
        if !crate::w4_marlin::W4MarlinKernels::supports_direct_repack(self.ty) {
            return 0;
        }
        if self.ty == GgmlType::Q4K && self.n_in.is_multiple_of(256) {
            let n_pad = self.n_out.div_ceil(64) * 64;
            let need = (self.n_in / 16) * (n_pad / 64) * 32 * 16
                + (self.n_in / 32) * (n_pad / 64) * 8 * 16
                + (self.n_in / 256) * (n_pad / 64) * 16 * 16;
            return need.saturating_sub(self.bytes.len());
        }
        let Some(lut) = tllm_core::w4w8::W4LutKind::for_gguf(self.ty) else { return 0 };
        let need = tllm_core::w4w8::W4Shape::new(lut, self.n_in, self.n_out).total_bytes();
        need.saturating_sub(self.bytes.len())
    }

    /// Repack this weight directly on GPU into canonical `TLLM-INT8` (default), `TLLM-W4`,
    /// `TLLM-Compact-U8 Q4_K`, or `TLLM-W8` (`Q8_0`), replacing `self.bytes` with a 16-byte stub.
    pub fn repack_to_w4(&mut self, w4k: &crate::w4_marlin::W4MarlinKernels, stream: &Arc<CudaStream>) -> Result<bool> {
        if self.w4.is_some()
            || self.w8.is_some()
            || self.cu8.is_some()
            || self.i8tc.is_some()
            || !self.n_in.is_multiple_of(32)
        {
            return Ok(false);
        }
        if crate::w4_marlin::W4MarlinKernels::i8tc_enabled()
            && crate::w4_marlin::W4MarlinKernels::supports_i8tc(self.ty, self.n_in)
        {
            // `I8sb` stores each weight in a single contiguous `p0 > raw` (`148 > 144` for `Q4_K`,
            // `180 > 176` for `Q5_K`, `212 > 210` for `Q6_K`), which cannot reuse freed raw slots in
            // the stream-ordered pool and causes ~3.8 GiB slab fragmentation on tight cards like
            // `Ripple-65B TP2` (64 vs 1,321 KV blocks). Auto-enable only with >= 6 GiB headroom unless
            // explicitly forced via `TLLM_I8TC_SB=force`.
            let sb_forced = std::env::var("TLLM_I8TC_SB").is_ok_and(|v| v == "force");
            let sb_headroom =
                sb_forced || stream.context().mem_get_info().is_ok_and(|(free, _)| free >= (6u64 << 30) as usize);
            let rep = if sb_headroom
                && crate::w4_marlin::W4MarlinKernels::i8sb_enabled()
                && crate::w4_marlin::W4MarlinKernels::supports_i8sb(self.ty, self.n_in)
            {
                w4k.repack_i8sb_dense(stream, self.ty, &self.bytes, self.n_in, self.n_out)?
            } else {
                w4k.repack_i8tc(stream, &self.bytes, self.ty, self.n_in, self.n_out)?
            };
            let old_len = self.bytes.len();
            let old_bytes = std::mem::replace(&mut self.bytes, stream.null::<u8>()?);
            self.i8tc = Some(Box::new(rep));
            let old_stream = old_bytes.stream().clone();
            let same_stream = Arc::ptr_eq(&old_stream, stream);
            if !same_stream {
                stream.synchronize()?;
            }
            drop(old_bytes);
            if old_len >= (1 << 20) && stream.context().mem_get_info().is_ok_and(|(free, _)| free < (1024 << 20)) {
                crate::w4_marlin::sync_and_trim_pool(stream);
                if !same_stream {
                    crate::w4_marlin::sync_and_trim_pool(&old_stream);
                }
            }
            return Ok(true);
        }
        if self.ty == GgmlType::Q8_0 {
            if std::env::var("TLLM_W8").is_ok_and(|v| v == "0") {
                return Ok(false);
            }
            let rep = w4k.repack_q8_0(stream, &self.bytes, self.n_in, self.n_out)?;
            self.bytes = stream.alloc_zeros::<u8>(16)?;
            self.w8 = Some(Box::new(rep));
            return Ok(true);
        }
        if self.ty == GgmlType::Q4K
            && self.n_in.is_multiple_of(256)
            && std::env::var("TLLM_CU8_Q4K").map_or(true, |v| v != "0")
        {
            let rep = w4k.repack_cu8_q4k(stream, &self.bytes, self.n_in, self.n_out)?;
            self.bytes = stream.alloc_zeros::<u8>(16)?;
            self.cu8 = Some(Box::new(rep));
            return Ok(true);
        }
        if !crate::w4_marlin::W4MarlinKernels::supports_direct_repack(self.ty) {
            return Ok(false);
        }
        let rep = w4k.repack_gguf(stream, &self.bytes, self.ty, self.n_in, self.n_out)?;
        self.bytes = stream.alloc_zeros::<u8>(16)?;
        self.w4 = Some(Box::new(rep));
        Ok(true)
    }

    /// Gather `n_ids` rows (`[n_ids, n_in]`) directly on GPU from an embedding `QuantWeight`.
    #[inline]
    pub fn gather(&self, k: &Kernels, out: &mut CudaSlice<f32>, ids: &CudaSlice<u32>, n_ids: u32) -> Result<()> {
        k.embed_gather_gguf(out, &self.bytes, ids, self.n_in as u32, n_ids, self.ty)
    }

    /// True for the IQ1/IQ2/IQ3/IQ4_XS weights served by the native `mmvq` kernels at `m <= 16` straight from a
    /// pre-quantized `ActQ8` activation (`Kernels::gemm_gguf` -> `gemv_mmvq`).
    #[inline]
    pub fn mmvq_native(&self) -> bool {
        use GgmlType::*;
        self.n_in.is_multiple_of(256)
            && matches!(self.ty, IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S | IQ4XS | Q5K)
    }

    /// True if `m == 1` matmul uses the `ActQ8` `dp4a` fast path when `x_act` is supplied.
    #[inline]
    pub fn uses_dp4a(&self) -> bool {
        (self.n_in.is_multiple_of(32)
            && matches!(self.ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::MXFP4))
            || (self.n_in.is_multiple_of(64) && self.ty == GgmlType::NVFP4)
            || (self.n_in.is_multiple_of(32) && self.ty == GgmlType::Q4_1)
            || (self.n_in.is_multiple_of(256) && matches!(self.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K))
            || crate::ptx::mmvq_block_elems(self.ty).is_some_and(|qk| self.n_in.is_multiple_of(qk as usize))
    }
}

/// Block types [`mask_window_row_bytes`] can zero at sub-block granularity.
pub fn window_mask_supported(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0)
}

/// Zero the 6-bit `(scale, min)` pair of sub-block `j` (`0..8`) in a `Q4_K` / `Q5_K` `scales[12]`
/// field (`get_scale_min_k4` packing), leaving every other sub-block untouched.
fn zero_k4_sub_block(sc: &mut [u8], j: usize) {
    if j < 4 {
        sc[j] &= 0xC0;
        sc[j + 4] &= 0xC0;
    } else {
        sc[j + 4] = 0;
        sc[j - 4] &= 0x3F;
        sc[j] &= 0x3F;
    }
}

/// Copy the columns `win_start..win_start + win_count` of every row of a `[n_out, n_in]` block-quantized
/// tensor and zero the scale of every sub-block that lies outside `valid_start..valid_end`, so that a
/// dot product over the window equals the dot product over the valid range exactly. `win_start` and
/// `win_count` must be whole blocks; the valid range must be whole sub-blocks (32 elements, or 16 for
/// `Q6_K`) inside the window.
#[allow(clippy::too_many_arguments)]
pub fn mask_window_row_bytes(
    ty: GgmlType,
    raw: &[u8],
    n_in: usize,
    n_out: usize,
    win_start: usize,
    win_count: usize,
    valid_start: usize,
    valid_end: usize,
) -> Result<Vec<u8>> {
    if !window_mask_supported(ty) {
        bail!("window mask: unsupported type {ty:?}");
    }
    let (blk_elems, blk_b) = ty.block();
    let (blk, blk_b) = (blk_elems as usize, blk_b as usize);
    let sg = if ty == GgmlType::Q6K { 16 } else { 32 };
    if !win_start.is_multiple_of(blk)
        || !win_count.is_multiple_of(blk)
        || win_start + win_count > n_in
        || valid_start < win_start
        || valid_end > win_start + win_count
        || valid_start > valid_end
        || !valid_start.is_multiple_of(sg)
        || !valid_end.is_multiple_of(sg)
    {
        bail!(
            "window mask: bad ranges (n_in {n_in}, window {win_start}+{win_count}, valid {valid_start}..{valid_end}, \
             block {blk}, sub-block {sg})"
        );
    }
    let full_row_bytes = ty.bytes_for(n_in as u64);
    if raw.len() < n_out * full_row_bytes {
        bail!("window mask: tensor has {} bytes, need {}", raw.len(), n_out * full_row_bytes);
    }
    let nblk = win_count / blk;
    let mut out = Vec::with_capacity(n_out * nblk * blk_b);
    for r in 0..n_out {
        let src = &raw[r * full_row_bytes + (win_start / blk) * blk_b..][..nblk * blk_b];
        let base = out.len();
        out.extend_from_slice(src);
        for bi in 0..nblk {
            let b = &mut out[base + bi * blk_b..base + (bi + 1) * blk_b];
            for s in 0..blk / sg {
                let e0 = win_start + bi * blk + s * sg;
                if e0 >= valid_start && e0 + sg <= valid_end {
                    continue;
                }
                match ty {
                    GgmlType::Q4K | GgmlType::Q5K => zero_k4_sub_block(&mut b[4..16], s),
                    GgmlType::Q6K => b[192 + s] = 0,
                    _ => {
                        b[0] = 0;
                        b[1] = 0;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Bytes of zero slack after every uploaded weight: vector-load kernels (`gemv_q8_0_v4`) may
/// read up to 15 bytes past the last row when rows are not 16-byte multiples.
pub const WEIGHT_PAD_BYTES: usize = 16;

/// Upload `bytes` followed by [`WEIGHT_PAD_BYTES`] zero bytes.
pub fn upload_padded(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u8>> {
    let mut dev = stream.alloc_zeros::<u8>(bytes.len() + WEIGHT_PAD_BYTES)?;
    stream.memcpy_htod(bytes, &mut dev.slice_mut(0..bytes.len()))?;
    Ok(dev)
}

/// Load a 1-D norm / bias / scale vector from GGUF (`F32`, `F16`, or `BF16`) as device `CudaSlice<f32>`.
pub fn load_f32_vec(g: &Gguf, stream: &Arc<CudaStream>, name: &str) -> Result<(CudaSlice<f32>, Vec<f32>)> {
    let t: &TensorInfo = g.tensor(name)?;
    let n: usize = t.dims.iter().product::<u64>() as usize;
    let mut host = vec![0.0f32; n];
    ops::dequant_gguf_row(t.ty, g.tensor_bytes(t)?, &mut host)
        .with_context(|| format!("{name}: expected F32/F16/BF16 vector, got {:?}", t.ty))?;
    let dev = stream.clone_htod(&host)?;
    Ok((dev, host))
}

/// Tensor-level output scale stored by the HF adapter (`<name>.oscale`, one f32).
pub fn oscale_of(g: &Gguf, name: &str) -> Result<Option<f32>> {
    let sn = format!("{name}.oscale");
    if !g.has_tensor(&sn) {
        return Ok(None);
    }
    let t = g.tensor(&sn)?;
    let b = g.tensor_bytes(t)?;
    Ok(Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
}

/// Optional 1-D vector loader (returns `Ok(None)` when the tensor is absent).
pub fn load_opt_f32_vec(g: &Gguf, stream: &Arc<CudaStream>, name: &str) -> Result<Option<CudaSlice<f32>>> {
    if !g.has_tensor(name) {
        return Ok(None);
    }
    Ok(Some(load_f32_vec(g, stream, name)?.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u8 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u8
    }

    /// Random block bytes with a finite small f16 `d` / `dmin` so dequantization is well defined.
    fn random_tensor(ty: GgmlType, n_in: usize, n_out: usize, seed: u64) -> Vec<u8> {
        let (blk, blk_b) = ty.block();
        let (blk, blk_b) = (blk as usize, blk_b as usize);
        let mut s = seed;
        let mut raw: Vec<u8> = (0..n_out * (n_in / blk) * blk_b).map(|_| lcg(&mut s)).collect();
        let d_off: &[usize] = match ty {
            GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[0],
        };
        for blk_bytes in raw.chunks_mut(blk_b) {
            for &o in d_off {
                let v = half::f16::from_f32(0.01 + (lcg(&mut s) as f32) * 1e-4);
                blk_bytes[o..o + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        raw
    }

    /// Every GGUF type without a GPU kernel must requantize to Q8_0 within the Q8_0 rounding error of the
    /// CPU dequant reference (so loading never errors and never expands to BF16/F32).
    #[test]
    fn requant_to_q8_0_matches_cpu_dequant() {
        use GgmlType::*;
        let (n_in, n_out) = (512usize, 3usize);
        for ty in [IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1S, IQ1M, Q1_0, Q2_0] {
            let raw = random_tensor(ty, n_in, n_out, 11 + ty as u64);
            let packed = requant_to_q8_0(ty, &raw, n_in, n_out).unwrap();
            assert_eq!(packed.len(), Q8_0.bytes_for((n_in * n_out) as u64), "{ty:?} size");
            let (rb, qb) = (ty.bytes_for(n_in as u64), Q8_0.bytes_for(n_in as u64));
            let (mut want, mut got) = (vec![0f32; n_in], vec![0f32; n_in]);
            let mut checked = 0;
            for r in 0..n_out {
                ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut want).unwrap();
                ops::dequant_gguf_row(Q8_0, &packed[r * qb..(r + 1) * qb], &mut got).unwrap();
                for (w, g) in want.chunks(32).zip(got.chunks(32)) {
                    if w.iter().any(|v| !v.is_finite()) {
                        continue;
                    }
                    let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let tol = amax / 127.0 * 0.51 * 1.01 + 1e-6 + amax * 2e-3; // Q8_0 step/2 + f16 scale rounding
                    for (a, b) in w.iter().zip(g) {
                        assert!((a - b).abs() <= tol, "{ty:?}: {a} vs {b} (tol {tol})");
                    }
                    checked += 1;
                }
            }
            assert!(checked > 0, "{ty:?}: no finite blocks sampled");
        }
        assert!(requant_to_q8_0(IQ2XS, &[0u8; 66], 100, 1).is_err());
    }

    /// For every rank `g` of a `world`-way row split, the masked window shard dequantizes to the
    /// original values inside the rank's valid range and to exactly `0` outside it, so the per-rank
    /// dot products sum to the unsharded dot product.
    fn check_window_shards(ty: GgmlType, n_in: usize, world: usize) {
        let n_out = 3;
        let raw = random_tensor(ty, n_in, n_out, 7 + ty as u64);
        let rb = ty.bytes_for(n_in as u64);
        let mut seed = 99u64;
        let x: Vec<f32> = (0..n_in).map(|_| (lcg(&mut seed) as f32 - 128.0) / 64.0).collect();
        let per = n_in / world;
        let mut full = vec![vec![0f32; n_in]; n_out];
        for r in 0..n_out {
            ops::dequant_gguf_row(ty, &raw[r * rb..(r + 1) * rb], &mut full[r]).unwrap();
        }
        let mut width = None;
        let mut sums = vec![0f64; n_out];
        for g in 0..world {
            let (vs, ve) = (g * per, (g + 1) * per);
            let ws = vs / 256 * 256;
            let we = ve.div_ceil(256) * 256;
            assert_eq!(*width.get_or_insert(we - ws), we - ws, "uniform window width");
            let bytes = mask_window_row_bytes(ty, &raw, n_in, n_out, ws, we - ws, vs, ve).unwrap();
            let wrb = ty.bytes_for((we - ws) as u64);
            assert_eq!(bytes.len(), n_out * wrb);
            for r in 0..n_out {
                let mut row = vec![0f32; we - ws];
                ops::dequant_gguf_row(ty, &bytes[r * wrb..(r + 1) * wrb], &mut row).unwrap();
                for (c, &w) in row.iter().enumerate() {
                    let col = ws + c;
                    let want = if col >= vs && col < ve { full[r][col] } else { 0.0 };
                    assert_eq!(w, want, "{ty:?} rank {g} row {r} col {col}");
                    sums[r] += (w * x[col]) as f64;
                }
            }
        }
        for r in 0..n_out {
            let want: f64 = (0..n_in).map(|c| (full[r][c] * x[c]) as f64).sum();
            assert!((sums[r] - want).abs() <= 1e-3 * want.abs().max(1.0), "{ty:?} row {r}: {} vs {want}", sums[r]);
        }
    }

    #[test]
    fn window_shard_is_exact_for_split_superblocks() {
        // Glimmer TP4 ffn_down: n_ff = 19968 -> 4992 per rank = 19.5 super-blocks.
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q5_0] {
            check_window_shards(ty, 19968, 4);
        }
        check_window_shards(GgmlType::Q4K, 3 * 1280, 3); // aligned shards: the window is a plain slice
    }

    #[test]
    fn window_mask_rejects_bad_ranges() {
        let raw = random_tensor(GgmlType::Q4K, 512, 1, 1);
        assert!(mask_window_row_bytes(GgmlType::Q4K, &raw, 512, 1, 0, 256, 0, 250).is_err());
        assert!(mask_window_row_bytes(GgmlType::Q4K, &raw, 512, 1, 16, 256, 16, 256).is_err());
        assert!(mask_window_row_bytes(GgmlType::F32, &[0u8; 2048], 512, 1, 0, 256, 0, 256).is_err());
    }
}
