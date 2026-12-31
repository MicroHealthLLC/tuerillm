//! Shared loader for quantized Hugging Face safetensors checkpoints.
//!
//! Every backend that opens an HF directory asks [`HfQuant::load_linear`] for a linear layer
//! (`<prefix>.weight` / `.qweight` / `.weight_packed` ...). The loader parses `quantization_config`,
//! detects the per-tensor format from the tensors that exist, and repacks it **on the host** into one of
//! the block formats the CUDA kernels already execute in-register ([`GgmlType`]):
//!
//! | HF format | target | exactness |
//! |---|---|---|
//! | FP8 E4M3 (per-tensor / per-channel / block-128 / MXFP8) | `Q8_0` | re-quantized per 32 (error measured in tests) |
//! | INT8 W8A8 / W8A16 (compressed-tensors `int-quantized`, `pack-quantized`) | `Q8_0` | exact up to the f16 scale |
//! | GPTQ / AWQ / compressed-tensors int4 (sym) | `Q4_0` | exact up to the f16 scale |
//! | GPTQ / AWQ / compressed-tensors int4 (asym) | `Q4_1` | exact up to the f16 scale / min |
//! | GPTQ / AWQ int8 | `Q8_0` | exact (sym) or re-quantized (asym) |
//! | GPTQ act-order (`g_idx`) | `Q8_0` | dequantized in natural K order, then re-quantized |
//! | NVFP4 (modelopt `weight_scale_2`, compressed-tensors `weight_global_scale`) | `NVFP4` + `out_scale` | bit-exact codes and block scales |
//! | MXFP4 | `MXFP4` | bit-exact |
//!
//! Matrices come back row-major `[n_out][n_in]`, exactly the layout of a GGUF 2-D tensor.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use half::f16;
use serde_json::Value;
use tllm_gguf::GgmlType;

use crate::ops;
use crate::safetensors::{f8e4m3_to_f32, Dtype, SafeTensorsBundle, TensorView};

/// Parsed `quantization_config` of a checkpoint's `config.json`.
#[derive(Debug, Clone, Default)]
pub struct QuantConfig {
    /// `fp8`, `compressed-tensors`, `gptq`, `awq`, `modelopt`, `mxfp4`, ...
    pub method: String,
    /// Weight bit width when the config states one (GPTQ/AWQ `bits`, compressed-tensors `num_bits`).
    pub bits: Option<u32>,
    /// Quantization group size (`-1` / `None` = per channel).
    pub group_size: Option<i64>,
    pub sym: Option<bool>,
    pub desc_act: bool,
    /// GPTQ `checkpoint_format = "gptq_v2"`: stored zero points are the real ones (v1 stores `z - 1`).
    pub gptq_v2: bool,
    /// FP8 `weight_block_size`.
    pub block_size: Option<(usize, usize)>,
    /// compressed-tensors `format` (`float-quantized`, `int-quantized`, `pack-quantized`, `nvfp4-pack-quantized`).
    pub ct_format: Option<String>,
    /// modelopt `quant_algo` (`NVFP4`, `FP8`, `W4A8_AWQ`, ...).
    pub quant_algo: Option<String>,
    /// Module name patterns that stay unquantized.
    pub ignore: Vec<String>,
    /// Weight bit width for float-typed compressed-tensors groups (`type: float`).
    pub weights_float: bool,
}

impl QuantConfig {
    /// Parse `config.json`'s `quantization_config` (or the legacy `compression_config`). `None` = unquantized.
    pub fn from_config_json(cfg: &Value) -> Option<Self> {
        let q = cfg
            .get("quantization_config")
            .or_else(|| cfg.get("compression_config"))
            .or_else(|| cfg.get("text_config").and_then(|t| t.get("quantization_config")))?;
        let method = q.get("quant_method").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
        let mut c = QuantConfig { method, ..Default::default() };
        c.bits = q.get("bits").and_then(Value::as_u64).map(|b| b as u32);
        c.group_size = q.get("group_size").and_then(Value::as_i64);
        c.sym = q.get("sym").and_then(Value::as_bool);
        c.desc_act = q.get("desc_act").and_then(Value::as_bool).unwrap_or(false);
        c.gptq_v2 =
            q.get("checkpoint_format").and_then(Value::as_str).is_some_and(|f| f.eq_ignore_ascii_case("gptq_v2"));
        c.quant_algo = q.get("quant_algo").and_then(Value::as_str).map(str::to_string);
        if let Some(a) = q.get("weight_block_size").and_then(Value::as_array) {
            if a.len() == 2 {
                if let (Some(x), Some(y)) = (a[0].as_u64(), a[1].as_u64()) {
                    c.block_size = Some((x as usize, y as usize));
                }
            }
        }
        for key in ["ignore", "modules_to_not_convert", "exclude_modules"] {
            if let Some(a) = q.get(key).and_then(Value::as_array) {
                c.ignore.extend(a.iter().filter_map(Value::as_str).map(str::to_string));
            }
        }
        c.ct_format = q.get("format").and_then(Value::as_str).map(str::to_string);
        if let Some(groups) = q.get("config_groups").and_then(Value::as_object) {
            for g in groups.values() {
                if c.ct_format.is_none() {
                    c.ct_format = g.get("format").and_then(Value::as_str).map(str::to_string);
                }
                if let Some(w) = g.get("weights") {
                    c.bits = c.bits.or(w.get("num_bits").and_then(Value::as_u64).map(|b| b as u32));
                    if c.group_size.is_none() {
                        c.group_size = w.get("group_size").and_then(Value::as_i64);
                    }
                    c.sym = c.sym.or(w.get("symmetric").and_then(Value::as_bool));
                    c.weights_float = w.get("type").and_then(Value::as_str).is_some_and(|t| t == "float");
                    if let Some(bs) = w.get("block_structure").and_then(Value::as_array).filter(|a| a.len() == 2) {
                        // block_structure may be [128, 128] or the string form "128x128"
                        if let (Some(x), Some(y)) = (bs[0].as_u64(), bs[1].as_u64()) {
                            c.block_size = Some((x as usize, y as usize));
                        }
                    }
                }
            }
        }
        Some(c)
    }

    /// Read `<dir>/config.json`.
    pub fn from_dir(dir: &Path) -> Result<Option<Self>> {
        let p = dir.join("config.json");
        let v: Value = serde_json::from_slice(&std::fs::read(&p).with_context(|| format!("read {}", p.display()))?)?;
        Ok(Self::from_config_json(&v))
    }

    /// One-line description for logs.
    pub fn describe(&self) -> String {
        format!(
            "{} (format {:?}, algo {:?}, bits {:?}, group {:?}, sym {:?}, desc_act {})",
            self.method, self.ct_format, self.quant_algo, self.bits, self.group_size, self.sym, self.desc_act
        )
    }
}

/// Which HF packing a linear layer uses (detected from the tensors present).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinearKind {
    /// Plain `F32`/`F16`/`BF16` `<p>.weight`.
    Float,
    Fp8,
    Int8,
    Nvfp4,
    Mxfp4,
    Gptq,
    Awq,
    /// compressed-tensors `weight_packed` int32 (int4/int8 `pack-quantized`).
    CtPacked,
}

/// A repacked linear weight `[n_out, n_in]` in a GGUF block format.
#[derive(Debug, Clone)]
pub struct HostWeight {
    pub ty: GgmlType,
    pub bytes: Vec<u8>,
    pub n_in: usize,
    pub n_out: usize,
    /// Multiply the matmul output by this (NVFP4 tensor-level scale); `1.0` for every other format.
    pub out_scale: f32,
    pub kind: LinearKind,
}

impl HostWeight {
    /// Fold `out_scale` into the weights (re-quantizing to `Q8_0`) for backends that do not apply it.
    pub fn without_out_scale(self) -> Result<Self> {
        if self.out_scale == 1.0 {
            return Ok(self);
        }
        let rb = self.ty.bytes_for(self.n_in as u64);
        let mut out = Vec::with_capacity(GgmlType::Q8_0.bytes_for((self.n_in * self.n_out) as u64));
        let mut row = vec![0.0f32; self.n_in];
        for r in 0..self.n_out {
            ops::dequant_gguf_row(self.ty, &self.bytes[r * rb..(r + 1) * rb], &mut row)?;
            for v in &mut row {
                *v *= self.out_scale;
            }
            ops::quantize_q8_0(&row, &mut out);
        }
        Ok(Self { ty: GgmlType::Q8_0, bytes: out, out_scale: 1.0, ..self })
    }

    /// Dequantized row `r` (CPU reference), with `out_scale` applied.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) -> Result<()> {
        let rb = self.ty.bytes_for(self.n_in as u64);
        ops::dequant_gguf_row(self.ty, &self.bytes[r * rb..(r + 1) * rb], out)?;
        if self.out_scale != 1.0 {
            for v in out.iter_mut() {
                *v *= self.out_scale;
            }
        }
        Ok(())
    }
}

/// Parallel row filler: `f(row, &mut out[row*row_bytes..])` over scoped threads.
fn par_rows(n_rows: usize, row_bytes: usize, out: &mut [u8], f: impl Fn(usize, &mut [u8]) + Sync) {
    debug_assert_eq!(out.len(), n_rows * row_bytes);
    if n_rows == 0 || row_bytes == 0 {
        return;
    }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(n_rows).max(1);
    let per = n_rows.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ti, chunk) in out.chunks_mut(per * row_bytes).enumerate() {
            let f = &f;
            sc.spawn(move || {
                for (i, row) in chunk.chunks_mut(row_bytes).enumerate() {
                    f(ti * per + i, row);
                }
            });
        }
    });
}

fn i32_vec(tv: &TensorView<'_>) -> Result<Vec<i32>> {
    ensure!(matches!(tv.dtype, Dtype::I32 | Dtype::U32), "expected int32 tensor, got {:?}", tv.dtype);
    Ok(tv.data.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect())
}

/// `E8M0` byte -> scale `2^(e-127)`.
#[inline]
fn e8m0(e: u8) -> f32 {
    ops::e8m0_to_f32(e)
}

// ---------------------------------------------------------------------------------------------
// FP8
// ---------------------------------------------------------------------------------------------

/// How the FP8 `weight_scale` tensor maps onto the `[n_out, n_in]` matrix (`w_real = fp8 * scale`).
#[derive(Debug, Clone)]
pub enum Fp8Scale {
    Tensor(f32),
    /// One scale per output row.
    Channel(Vec<f32>),
    /// `scales[(n / bn) * nbk + k / bk]`.
    Block {
        bn: usize,
        bk: usize,
        nbk: usize,
        scales: Vec<f32>,
    },
    /// `scales[n * ng + k / gs]` (per-row groups, e.g. MXFP8 `gs = 32`).
    Group {
        gs: usize,
        ng: usize,
        scales: Vec<f32>,
    },
}

impl Fp8Scale {
    #[inline]
    fn at(&self, n: usize, k: usize) -> f32 {
        match self {
            Fp8Scale::Tensor(s) => *s,
            Fp8Scale::Channel(v) => v[n],
            Fp8Scale::Block { bn, bk, nbk, scales } => scales[(n / bn) * nbk + k / bk],
            Fp8Scale::Group { gs, ng, scales } => scales[n * ng + k / gs],
        }
    }

    /// Infer the scale layout from the stored `weight_scale` tensor for a `[n_out, n_in]` weight.
    pub fn from_tensor(tv: &TensorView<'_>, n_out: usize, n_in: usize, block: Option<(usize, usize)>) -> Result<Self> {
        let is_e8m0 = matches!(tv.dtype, Dtype::F8E8M0)
            || (tv.dtype == Dtype::U8 && tv.shape.last().is_some_and(|&c| c > 1) && tv.numel() >= n_out);
        let vals: Vec<f32> = match tv.dtype {
            Dtype::F8E8M0 | Dtype::U8 if is_e8m0 => tv.data.iter().map(|&b| e8m0(b)).collect(),
            Dtype::F32 => tv.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            Dtype::F16 => tv.data.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
            Dtype::BF16 => tv.data.as_chunks::<2>().0.iter().map(|c| half::bf16::from_le_bytes(*c).to_f32()).collect(),
            Dtype::F8E4M3 => tv.data.iter().map(|&b| f8e4m3_to_f32(b)).collect(),
            d => bail!("unsupported FP8 weight_scale dtype {d:?}"),
        };
        let n = vals.len();
        if n == 1 {
            return Ok(Fp8Scale::Tensor(vals[0]));
        }
        let shape = &tv.shape;
        if shape.len() <= 1 || (shape.len() == 2 && shape[1] == 1) {
            ensure!(n == n_out, "FP8 weight_scale has {n} entries, expected 1 or {n_out}");
            return Ok(Fp8Scale::Channel(vals));
        }
        ensure!(shape.len() == 2, "FP8 weight_scale: unsupported shape {shape:?}");
        let (rows, cols) = (shape[0], shape[1]);
        if rows == n_out {
            ensure!(n_in.is_multiple_of(cols), "FP8 group scale cols {cols} do not divide n_in {n_in}");
            return Ok(Fp8Scale::Group { gs: n_in / cols, ng: cols, scales: vals });
        }
        let (bn, bk) = match block {
            Some(b) => b,
            None => (n_out.div_ceil(rows), n_in.div_ceil(cols)),
        };
        ensure!(
            rows == n_out.div_ceil(bn) && cols == n_in.div_ceil(bk),
            "FP8 block scale shape {shape:?} does not match block {bn}x{bk} of [{n_out}, {n_in}]"
        );
        Ok(Fp8Scale::Block { bn, bk, nbk: cols, scales: vals })
    }
}

/// FP8 E4M3 `[n_out, n_in]` (+ scale) -> `Q8_0` blocks.
pub fn fp8_to_q8_0(w: &[u8], scale: &Fp8Scale, n_out: usize, n_in: usize) -> Result<Vec<u8>> {
    ensure!(n_in.is_multiple_of(32), "FP8 weight n_in {n_in} is not a multiple of 32");
    ensure!(w.len() == n_out * n_in, "FP8 weight has {} bytes, expected {}", w.len(), n_out * n_in);
    let rb = GgmlType::Q8_0.bytes_for(n_in as u64);
    let mut out = vec![0u8; n_out * rb];
    // 256-entry decode table for the E4M3 payload.
    let lut: Vec<f32> = (0..=255u8).map(f8e4m3_to_f32).collect();
    par_rows(n_out, rb, &mut out, |r, dst| {
        let mut row = vec![0.0f32; n_in];
        let src = &w[r * n_in..(r + 1) * n_in];
        for (k, (o, &b)) in row.iter_mut().zip(src).enumerate() {
            *o = lut[b as usize] * scale.at(r, k);
        }
        let mut v = Vec::with_capacity(rb);
        ops::quantize_q8_0(&row, &mut v);
        dst.copy_from_slice(&v);
    });
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Integer weight-only / W8A8 (GPTQ, AWQ, compressed-tensors)
// ---------------------------------------------------------------------------------------------

/// Unsigned stored integers `q(n, k)` plus integer zero points / float scales per `(row, group)`.
trait IntSource: Sync {
    fn n_out(&self) -> usize;
    fn n_in(&self) -> usize;
    fn bits(&self) -> u32;
    /// Group size along K (== n_in for per-channel).
    fn group_size(&self) -> usize;
    /// Stored (unsigned) integer of element `(n, k)`.
    fn q(&self, n: usize, k: usize) -> i32;
    /// `(zero_point, scale)` for row `n`, group `g` (`g = group_of(k)`).
    fn zs(&self, n: usize, g: usize) -> (i32, f32);
    /// Group of column `k` (`k / gs`, or `g_idx[k]` for act-order).
    fn group_of(&self, k: usize) -> usize {
        k / self.group_size()
    }
    fn has_g_idx(&self) -> bool {
        false
    }
    /// True when every zero point equals `mid` (`2^(bits-1)`): symmetric.
    fn all_zero_points_are(&self, mid: i32) -> bool;
    /// Optional per-row extra multiplier (unused so far).
    fn dequant(&self, n: usize, k: usize) -> f32 {
        let (z, s) = self.zs(n, self.group_of(k));
        (self.q(n, k) - z) as f32 * s
    }
}

fn convert_int<S: IntSource>(src: &S) -> Result<(GgmlType, Vec<u8>)> {
    let (n_out, n_in, bits) = (src.n_out(), src.n_in(), src.bits());
    ensure!(n_in.is_multiple_of(32), "integer-quantized weight n_in {n_in} is not a multiple of 32");
    let gs = src.group_size();
    let blockwise = !src.has_g_idx() && gs.is_multiple_of(32) && (bits == 4 || bits == 8);
    let nb = n_in / 32;
    if blockwise && bits == 4 {
        let sym = src.all_zero_points_are(8);
        let (ty, bsz) = if sym { (GgmlType::Q4_0, 18) } else { (GgmlType::Q4_1, 20) };
        let rb = nb * bsz;
        let mut out = vec![0u8; n_out * rb];
        par_rows(n_out, rb, &mut out, |n, dst| {
            for b in 0..nb {
                let k0 = b * 32;
                let (z, s) = src.zs(n, src.group_of(k0));
                let blk = &mut dst[b * bsz..(b + 1) * bsz];
                blk[..2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
                let hdr = if sym {
                    2
                } else {
                    blk[2..4].copy_from_slice(&f16::from_f32(-(z as f32) * s).to_le_bytes());
                    4
                };
                for j in 0..16 {
                    let lo = src.q(n, k0 + j) as u8 & 0x0f;
                    let hi = src.q(n, k0 + 16 + j) as u8 & 0x0f;
                    blk[hdr + j] = lo | (hi << 4);
                }
            }
        });
        return Ok((ty, out));
    }
    if blockwise && bits == 8 && src.all_zero_points_are(128) {
        let rb = nb * 34;
        let mut out = vec![0u8; n_out * rb];
        par_rows(n_out, rb, &mut out, |n, dst| {
            for b in 0..nb {
                let k0 = b * 32;
                let (_, s) = src.zs(n, src.group_of(k0));
                let blk = &mut dst[b * 34..(b + 1) * 34];
                blk[..2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
                for j in 0..32 {
                    blk[2 + j] = (src.q(n, k0 + j) - 128).clamp(-128, 127) as i8 as u8;
                }
            }
        });
        return Ok((GgmlType::Q8_0, out));
    }
    // General path (act-order, asymmetric int8, odd group sizes): dequantize in natural K order and re-quantize.
    let rb = nb * 34;
    let mut out = vec![0u8; n_out * rb];
    par_rows(n_out, rb, &mut out, |n, dst| {
        let row: Vec<f32> = (0..n_in).map(|k| src.dequant(n, k)).collect();
        let mut v = Vec::with_capacity(rb);
        ops::quantize_q8_0(&row, &mut v);
        dst.copy_from_slice(&v);
    });
    Ok((GgmlType::Q8_0, out))
}

fn f32_vec(tv: &TensorView<'_>) -> Result<Vec<f32>> {
    Ok(match tv.dtype {
        Dtype::F32 => tv.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        Dtype::F16 => tv.data.as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32()).collect(),
        Dtype::BF16 => tv.data.as_chunks::<2>().0.iter().map(|c| half::bf16::from_le_bytes(*c).to_f32()).collect(),
        d => bail!("expected float scale tensor, got {d:?}"),
    })
}

/// GPTQ (`qweight [K/pack, N]` packed along K, `qzeros [K/gs, N/pack]`, `scales [K/gs, N]`, optional `g_idx [K]`).
pub struct GptqSource {
    pub qweight: Vec<i32>,
    pub qzeros: Vec<i32>,
    pub scales: Vec<f32>,
    pub g_idx: Option<Vec<i32>>,
    pub n_in: usize,
    pub n_out: usize,
    pub bits: u32,
    pub gs: usize,
    /// v1 checkpoints store `zero - 1`.
    pub zero_offset: i32,
    pub sym_all: bool,
}

impl GptqSource {
    pub fn new(
        qweight: &TensorView<'_>,
        qzeros: Option<&TensorView<'_>>,
        scales: &TensorView<'_>,
        g_idx: Option<&TensorView<'_>>,
        bits: u32,
        gptq_v2: bool,
    ) -> Result<Self> {
        ensure!(bits == 4 || bits == 8, "GPTQ bits={bits} is not supported (4 and 8 only)");
        ensure!(qweight.shape.len() == 2 && scales.shape.len() == 2, "GPTQ: bad qweight/scales shapes");
        let pack = (32 / bits) as usize;
        let n_in = qweight.shape[0] * pack;
        let n_out = qweight.shape[1];
        let n_groups = scales.shape[0];
        ensure!(scales.shape[1] == n_out, "GPTQ scales shape {:?} vs n_out {n_out}", scales.shape);
        ensure!(n_in.is_multiple_of(n_groups), "GPTQ: {n_groups} groups do not divide n_in {n_in}");
        let gs = n_in / n_groups;
        let qw = i32_vec(qweight)?;
        let sc = f32_vec(scales)?;
        let zero_offset = if gptq_v2 { 0 } else { 1 };
        let (qz, sym_all) = match qzeros {
            Some(z) => {
                ensure!(z.shape == [n_groups, n_out / pack], "GPTQ qzeros shape {:?}", z.shape);
                (i32_vec(z)?, false)
            }
            None => (Vec::new(), true),
        };
        let g_idx = match g_idx {
            Some(g) => {
                let v = i32_vec(g)?;
                // A monotone g_idx == k / gs is a plain grouped checkpoint (desc_act = false).
                let plain = v.iter().enumerate().all(|(k, &g)| g as usize == k / gs);
                (!plain).then_some(v)
            }
            None => None,
        };
        Ok(Self { qweight: qw, qzeros: qz, scales: sc, g_idx, n_in, n_out, bits, gs, zero_offset, sym_all })
    }
}

impl IntSource for GptqSource {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bits(&self) -> u32 {
        self.bits
    }
    fn group_size(&self) -> usize {
        self.gs
    }
    fn q(&self, n: usize, k: usize) -> i32 {
        let pack = (32 / self.bits) as usize;
        let w = self.qweight[(k / pack) * self.n_out + n] as u32;
        ((w >> (self.bits as usize * (k % pack))) & ((1u32 << self.bits) - 1)) as i32
    }
    fn zs(&self, n: usize, g: usize) -> (i32, f32) {
        let s = self.scales[g * self.n_out + n];
        if self.sym_all {
            return (1 << (self.bits - 1), s);
        }
        let pack = (32 / self.bits) as usize;
        let w = self.qzeros[g * (self.n_out / pack) + n / pack] as u32;
        let mask = (1i32 << self.bits) - 1;
        let z = ((w >> (self.bits as usize * (n % pack))) & mask as u32) as i32;
        ((z + self.zero_offset) & mask, s)
    }
    fn group_of(&self, k: usize) -> usize {
        match &self.g_idx {
            Some(g) => g[k] as usize,
            None => k / self.gs,
        }
    }
    fn has_g_idx(&self) -> bool {
        self.g_idx.is_some()
    }
    fn all_zero_points_are(&self, mid: i32) -> bool {
        if self.sym_all {
            return mid == 1 << (self.bits - 1);
        }
        let pack = (32 / self.bits) as usize;
        let mask = (1i32 << self.bits) - 1;
        self.qzeros.iter().all(|&w| {
            (0..pack).all(|i| {
                let z = (((w as u32) >> (self.bits as usize * i)) & mask as u32) as i32;
                ((z + self.zero_offset) & mask) == mid
            })
        })
    }
}

/// AutoAWQ GEMM layout (`qweight [K, N/pack]` packed along N in the interleaved `[0,2,4,6,1,3,5,7]` order,
/// `qzeros [K/gs, N/pack]` likewise, `scales [K/gs, N]`).
pub struct AwqSource {
    pub qweight: Vec<i32>,
    pub qzeros: Vec<i32>,
    pub scales: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
    pub bits: u32,
    pub gs: usize,
}

/// Position of logical column `c % 8` inside an AWQ-packed int32 (`order = [0,2,4,6,1,3,5,7]`).
const AWQ_REV: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

impl AwqSource {
    pub fn new(qweight: &TensorView<'_>, qzeros: &TensorView<'_>, scales: &TensorView<'_>, bits: u32) -> Result<Self> {
        ensure!(bits == 4, "AWQ bits={bits} is not supported (4 only)");
        ensure!(qweight.shape.len() == 2 && scales.shape.len() == 2, "AWQ: bad qweight/scales shapes");
        let n_in = qweight.shape[0];
        let n_out = qweight.shape[1] * 8;
        let n_groups = scales.shape[0];
        ensure!(scales.shape[1] == n_out, "AWQ scales shape {:?} vs n_out {n_out}", scales.shape);
        ensure!(n_in.is_multiple_of(n_groups), "AWQ: {n_groups} groups do not divide n_in {n_in}");
        ensure!(qzeros.shape == [n_groups, n_out / 8], "AWQ qzeros shape {:?}", qzeros.shape);
        Ok(Self {
            qweight: i32_vec(qweight)?,
            qzeros: i32_vec(qzeros)?,
            scales: f32_vec(scales)?,
            n_in,
            n_out,
            bits,
            gs: n_in / n_groups,
        })
    }
}

impl IntSource for AwqSource {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bits(&self) -> u32 {
        4
    }
    fn group_size(&self) -> usize {
        self.gs
    }
    fn q(&self, n: usize, k: usize) -> i32 {
        let w = self.qweight[k * (self.n_out / 8) + n / 8] as u32;
        ((w >> (4 * AWQ_REV[n % 8])) & 0xf) as i32
    }
    fn zs(&self, n: usize, g: usize) -> (i32, f32) {
        let w = self.qzeros[g * (self.n_out / 8) + n / 8] as u32;
        (((w >> (4 * AWQ_REV[n % 8])) & 0xf) as i32, self.scales[g * self.n_out + n])
    }
    fn all_zero_points_are(&self, mid: i32) -> bool {
        self.qzeros.iter().all(|&w| (0..8).all(|i| ((((w as u32) >> (4 * i)) & 0xf) as i32) == mid))
    }
}

/// compressed-tensors `pack-quantized`: `weight_packed [N, K/pack]` (offset-binary, packed along K, little-endian
/// nibbles), `weight_scale [N, K/gs]`, optional packed `weight_zero_point [N/pack, K/gs]`.
pub struct CtPackedSource {
    pub packed: Vec<i32>,
    pub scales: Vec<f32>,
    pub zeros: Option<Vec<i32>>,
    pub n_in: usize,
    pub n_out: usize,
    pub bits: u32,
    pub gs: usize,
    pub ng: usize,
}

impl CtPackedSource {
    pub fn new(
        packed: &TensorView<'_>,
        scale: &TensorView<'_>,
        zero: Option<&TensorView<'_>>,
        shape: Option<(usize, usize)>,
        bits_cfg: Option<u32>,
    ) -> Result<Self> {
        ensure!(packed.shape.len() == 2, "weight_packed must be 2-D");
        let n_out = packed.shape[0];
        let packed_cols = packed.shape[1];
        let n_in = match shape {
            Some((n, k)) => {
                ensure!(n == n_out, "weight_shape rows {n} != weight_packed rows {n_out}");
                k
            }
            None => packed_cols * 32 / bits_cfg.unwrap_or(4) as usize,
        };
        let bits = (packed_cols * 32 / n_in) as u32;
        ensure!(bits == 4 || bits == 8, "compressed-tensors pack-quantized bits={bits} unsupported (4 and 8 only)");
        if let Some(b) = bits_cfg {
            ensure!(b == bits, "config num_bits {b} != packed bits {bits}");
        }
        let sc = f32_vec(scale)?;
        ensure!(scale.shape.len() == 2 && scale.shape[0] == n_out, "weight_scale shape {:?}", scale.shape);
        let ng = scale.shape[1];
        ensure!(n_in.is_multiple_of(ng), "weight_scale groups {ng} do not divide n_in {n_in}");
        let zeros = match zero {
            Some(z) => Some(i32_vec(z)?),
            None => None,
        };
        Ok(Self { packed: i32_vec(packed)?, scales: sc, zeros, n_in, n_out, bits, gs: n_in / ng, ng })
    }
}

impl IntSource for CtPackedSource {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bits(&self) -> u32 {
        self.bits
    }
    fn group_size(&self) -> usize {
        self.gs
    }
    fn q(&self, n: usize, k: usize) -> i32 {
        let pack = (32 / self.bits) as usize;
        let w = self.packed[n * (self.n_in / pack) + k / pack] as u32;
        ((w >> (self.bits as usize * (k % pack))) & ((1u32 << self.bits) - 1)) as i32
    }
    fn zs(&self, n: usize, g: usize) -> (i32, f32) {
        let s = self.scales[n * self.ng + g];
        let mid = 1i32 << (self.bits - 1);
        match &self.zeros {
            None => (mid, s),
            Some(z) => {
                // zero points are stored offset-binary like the weights, packed along N: [N/pack, ng]
                let pack = (32 / self.bits) as usize;
                let w = z[(n / pack) * self.ng + g] as u32;
                let v = ((w >> (self.bits as usize * (n % pack))) & ((1u32 << self.bits) - 1)) as i32;
                (v, s)
            }
        }
    }
    fn all_zero_points_are(&self, mid: i32) -> bool {
        if mid != 1 << (self.bits - 1) {
            return false;
        }
        match &self.zeros {
            None => true,
            Some(z) => {
                let pack = (32 / self.bits) as usize;
                let mask = (1u32 << self.bits) - 1;
                z.iter().all(|&w| (0..pack).all(|i| (((w as u32) >> (self.bits as usize * i)) & mask) as i32 == mid))
            }
        }
    }
}

/// int8 `[N, K]` weights (`I8`) with per-channel / per-tensor / per-group float scales (compressed-tensors
/// `int-quantized`, SmoothQuant W8A8). `zero` (asymmetric) is rare and handled by the generic path.
pub struct Int8Source<'a> {
    pub w: &'a [u8],
    pub scales: Vec<f32>,
    pub zeros: Option<Vec<f32>>,
    pub n_in: usize,
    pub n_out: usize,
    /// 0 = per tensor, 1 = per channel, 2 = per group.
    pub mode: u8,
    pub gs: usize,
    pub ng: usize,
}

impl<'a> Int8Source<'a> {
    pub fn new(w: &TensorView<'a>, scale: &TensorView<'_>, zero: Option<&TensorView<'_>>) -> Result<Self> {
        ensure!(w.shape.len() == 2 && w.dtype == Dtype::I8, "int8 weight must be 2-D I8");
        let (n_out, n_in) = (w.shape[0], w.shape[1]);
        let sc = f32_vec(scale)?;
        let (mode, gs, ng) = if sc.len() == 1 {
            (0, n_in, 1)
        } else if sc.len() == n_out {
            (1, n_in, 1)
        } else {
            ensure!(sc.len().is_multiple_of(n_out), "int8 weight_scale has {} entries for {n_out} rows", sc.len());
            let ng = sc.len() / n_out;
            ensure!(n_in.is_multiple_of(ng), "int8 groups {ng} do not divide n_in {n_in}");
            (2, n_in / ng, ng)
        };
        let zeros = match zero {
            Some(z) if z.numel() > 0 => Some(match z.dtype {
                Dtype::I8 => z.data.iter().map(|&b| (b as i8) as f32).collect(),
                Dtype::I32 => i32_vec(z)?.into_iter().map(|v| v as f32).collect(),
                _ => f32_vec(z)?,
            }),
            _ => None,
        };
        let zeros = zeros.filter(|z: &Vec<f32>| z.iter().any(|&v| v != 0.0));
        Ok(Self { w: w.data, scales: sc, zeros, n_in, n_out, mode, gs, ng })
    }

    fn scale(&self, n: usize, g: usize) -> f32 {
        match self.mode {
            0 => self.scales[0],
            1 => self.scales[n],
            _ => self.scales[n * self.ng + g],
        }
    }
}

/// `Q8_0` from int8 weights: the int8 payload is kept verbatim, the block scale is the (f16) weight scale.
pub fn int8_to_q8_0(src: &Int8Source<'_>) -> Result<Vec<u8>> {
    let (n_out, n_in) = (src.n_out, src.n_in);
    ensure!(n_in.is_multiple_of(32), "int8 weight n_in {n_in} is not a multiple of 32");
    let nb = n_in / 32;
    let rb = nb * 34;
    let mut out = vec![0u8; n_out * rb];
    let exact = src.zeros.is_none() && (src.mode != 2 || src.gs.is_multiple_of(32));
    par_rows(n_out, rb, &mut out, |n, dst| {
        if exact {
            for b in 0..nb {
                let k0 = b * 32;
                let s = src.scale(n, k0 / src.gs);
                let blk = &mut dst[b * 34..(b + 1) * 34];
                blk[..2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
                blk[2..].copy_from_slice(&src.w[n * n_in + k0..n * n_in + k0 + 32]);
            }
        } else {
            let row: Vec<f32> = (0..n_in)
                .map(|k| {
                    let g = k / src.gs;
                    let z = src
                        .zeros
                        .as_ref()
                        .map_or(0.0, |z| z[if z.len() == 1 { 0 } else { n * src.ng + g }.min(z.len() - 1)]);
                    ((src.w[n * n_in + k] as i8) as f32 - z) * src.scale(n, g)
                })
                .collect();
            let mut v = Vec::with_capacity(rb);
            ops::quantize_q8_0(&row, &mut v);
            dst.copy_from_slice(&v);
        }
    });
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// FP4
// ---------------------------------------------------------------------------------------------

/// Repack an NVFP4 matrix (`w [n_out, n_in/2]` with `lo = elem 2j, hi = elem 2j+1`, E4M3 `s [n_out, n_in/16]`)
/// into GGML `NVFP4` blocks (36 B / 64 weights: 4 scales + 32 B where byte `j` of a 16-weight group holds
/// weights `j` and `j + 8`). Bit-exact.
pub fn nvfp4_to_ggml(w: &[u8], s: &[u8], n_out: usize, n_in: usize) -> Result<Vec<u8>> {
    ensure!(n_in.is_multiple_of(64), "NVFP4 n_in {n_in} is not a multiple of 64");
    ensure!(
        w.len() == n_out * n_in / 2 && s.len() == n_out * n_in / 16,
        "NVFP4 tensor sizes do not match [{n_out}, {n_in}]"
    );
    let nb = n_in / 64;
    let rb = nb * 36;
    let mut out = vec![0u8; n_out * rb];
    par_rows(n_out, rb, &mut out, |r, dst| {
        let wr = &w[r * n_in / 2..(r + 1) * n_in / 2];
        let sr = &s[r * n_in / 16..(r + 1) * n_in / 16];
        for b in 0..nb {
            let blk = &mut dst[b * 36..(b + 1) * 36];
            blk[..4].copy_from_slice(&sr[b * 4..b * 4 + 4]);
            for sb in 0..4 {
                let st = &wr[b * 32 + sb * 8..b * 32 + sb * 8 + 8];
                let gg = &mut blk[4 + sb * 8..4 + sb * 8 + 8];
                for i in 0..4 {
                    let (a, c) = (st[i], st[i + 4]);
                    gg[2 * i] = (a & 0x0f) | ((c & 0x0f) << 4);
                    gg[2 * i + 1] = (a >> 4) | (c & 0xf0);
                }
            }
        }
    });
    Ok(out)
}

/// MXFP4 matrix (`w [n_out, n_in/2]` lo = elem 2j, hi = elem 2j+1; `E8M0` `s [n_out, n_in/32]`) -> GGML `MXFP4`
/// blocks (17 B / 32 weights: scale + 16 B where byte `j` holds weights `j` and `j + 16`). Bit-exact.
pub fn mxfp4_to_ggml(w: &[u8], s: &[u8], n_out: usize, n_in: usize) -> Result<Vec<u8>> {
    ensure!(n_in.is_multiple_of(32), "MXFP4 n_in {n_in} is not a multiple of 32");
    ensure!(
        w.len() == n_out * n_in / 2 && s.len() == n_out * n_in / 32,
        "MXFP4 tensor sizes do not match [{n_out}, {n_in}]"
    );
    let nb = n_in / 32;
    let rb = nb * 17;
    let mut out = vec![0u8; n_out * rb];
    par_rows(n_out, rb, &mut out, |r, dst| {
        let wr = &w[r * n_in / 2..(r + 1) * n_in / 2];
        for b in 0..nb {
            let blk = &mut dst[b * 17..(b + 1) * 17];
            blk[0] = s[r * nb + b];
            let g = &wr[b * 16..(b + 1) * 16];
            let elem = |e: usize| (g[e / 2] >> (4 * (e % 2))) & 0xf;
            for j in 0..16 {
                blk[1 + j] = elem(j) | (elem(j + 16) << 4);
            }
        }
    });
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Detection + the shared entry point
// ---------------------------------------------------------------------------------------------

/// The shared HF quant loader: parsed config + per-tensor format detection.
#[derive(Debug, Clone, Default)]
pub struct HfQuant {
    pub cfg: Option<QuantConfig>,
}

impl HfQuant {
    pub fn from_config_json(cfg: &Value) -> Self {
        Self { cfg: QuantConfig::from_config_json(cfg) }
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        Ok(Self { cfg: QuantConfig::from_dir(dir)? })
    }

    pub fn is_quantized(&self) -> bool {
        self.cfg.is_some()
    }

    /// Detect how `<prefix>` (without `.weight`) is stored.
    pub fn detect(&self, st: &SafeTensorsBundle, prefix: &str) -> Result<LinearKind> {
        let has = |suffix: &str| st.contains(&format!("{prefix}.{suffix}"));
        if has("qweight") {
            let method = self.cfg.as_ref().map(|c| c.method.as_str()).unwrap_or("");
            let awq = method.contains("awq")
                || (!method.contains("gptq") && !has("g_idx") && {
                    // AWQ stores qweight [K, N/8] with scales [K/gs, N]; GPTQ qweight [K/8, N].
                    let q = st.tensor(&format!("{prefix}.qweight"))?;
                    let sc = st.tensor(&format!("{prefix}.scales"))?;
                    q.shape.len() == 2 && sc.shape.len() == 2 && q.shape[1] * 8 == sc.shape[1]
                });
            return Ok(if awq { LinearKind::Awq } else { LinearKind::Gptq });
        }
        if has("weight_packed") {
            let t = st.tensor(&format!("{prefix}.weight_packed"))?;
            return Ok(match t.dtype {
                Dtype::U8 => {
                    let sc = st.tensor(&format!("{prefix}.weight_scale"))?;
                    if sc.dtype == Dtype::F8E4M3 {
                        LinearKind::Nvfp4
                    } else {
                        LinearKind::Mxfp4
                    }
                }
                _ => LinearKind::CtPacked,
            });
        }
        if has("weight") {
            let t = st.tensor(&format!("{prefix}.weight"))?;
            let has_scale = has("weight_scale") || has("weight_scale_inv");
            match t.dtype {
                Dtype::F8E4M3 if has_scale => return Ok(LinearKind::Fp8),
                Dtype::I8 if has_scale => return Ok(LinearKind::Int8),
                Dtype::U8 if has("weight_scale") => {
                    let sc = st.tensor(&format!("{prefix}.weight_scale"))?;
                    return Ok(if sc.dtype == Dtype::F8E4M3 { LinearKind::Nvfp4 } else { LinearKind::Mxfp4 });
                }
                Dtype::F8E4M3 => bail!("{prefix}.weight is FP8 but has no weight_scale / weight_scale_inv tensor"),
                _ => {}
            }
        }
        Ok(LinearKind::Float)
    }

    /// Repack a quantized linear layer. Returns `Ok(None)` when `<prefix>.weight` is a plain float tensor
    /// (the caller's float path handles it) .
    pub fn load_linear(&self, st: &SafeTensorsBundle, prefix: &str) -> Result<Option<HostWeight>> {
        let kind = self.detect(st, prefix)?;
        let t = |s: &str| st.tensor(&format!("{prefix}.{s}"));
        let opt = |s: &str| -> Result<Option<TensorView<'_>>> {
            if st.contains(&format!("{prefix}.{s}")) {
                Ok(Some(st.tensor(&format!("{prefix}.{s}"))?))
            } else {
                Ok(None)
            }
        };
        let cfg_bits = self.cfg.as_ref().and_then(|c| c.bits);
        let hw = match kind {
            LinearKind::Float => return Ok(None),
            LinearKind::Fp8 => {
                let w = t("weight")?;
                ensure!(w.shape.len() == 2, "{prefix}.weight: expected 2-D, got {:?}", w.shape);
                let (n_out, n_in) = (w.shape[0], w.shape[1]);
                let sc = match opt("weight_scale")? {
                    Some(s) => s,
                    None => t("weight_scale_inv")?,
                };
                let bs = self.cfg.as_ref().and_then(|c| c.block_size);
                let scale =
                    Fp8Scale::from_tensor(&sc, n_out, n_in, bs).with_context(|| format!("{prefix}: FP8 scales"))?;
                let bytes =
                    fp8_to_q8_0(w.data, &scale, n_out, n_in).with_context(|| format!("{prefix}: FP8 -> Q8_0"))?;
                HostWeight { ty: GgmlType::Q8_0, bytes, n_in, n_out, out_scale: 1.0, kind }
            }
            LinearKind::Int8 => {
                let w = t("weight")?;
                let sc = t("weight_scale")?;
                let zp = opt("weight_zero_point")?;
                let src = Int8Source::new(&w, &sc, zp.as_ref())?;
                let bytes = int8_to_q8_0(&src).with_context(|| format!("{prefix}: INT8 -> Q8_0"))?;
                HostWeight { ty: GgmlType::Q8_0, bytes, n_in: src.n_in, n_out: src.n_out, out_scale: 1.0, kind }
            }
            LinearKind::Gptq => {
                let bits = cfg_bits.unwrap_or(4);
                let gv2 = self.cfg.as_ref().is_some_and(|c| c.gptq_v2);
                let qz = opt("qzeros")?;
                let gi = opt("g_idx")?;
                let src = GptqSource::new(&t("qweight")?, qz.as_ref(), &t("scales")?, gi.as_ref(), bits, gv2)?;
                let (ty, bytes) = convert_int(&src).with_context(|| format!("{prefix}: GPTQ"))?;
                HostWeight { ty, bytes, n_in: src.n_in, n_out: src.n_out, out_scale: 1.0, kind }
            }
            LinearKind::Awq => {
                let src = AwqSource::new(&t("qweight")?, &t("qzeros")?, &t("scales")?, cfg_bits.unwrap_or(4))?;
                let (ty, bytes) = convert_int(&src).with_context(|| format!("{prefix}: AWQ"))?;
                HostWeight { ty, bytes, n_in: src.n_in, n_out: src.n_out, out_scale: 1.0, kind }
            }
            LinearKind::CtPacked => {
                let shape = match opt("weight_shape")? {
                    Some(s) => {
                        let v: Vec<i64> = match s.dtype {
                            Dtype::I64 => s.data.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect(),
                            Dtype::I32 => i32_vec(&s)?.into_iter().map(i64::from).collect(),
                            d => bail!("{prefix}.weight_shape: dtype {d:?}"),
                        };
                        ensure!(v.len() == 2, "{prefix}.weight_shape: expected 2 entries");
                        Some((v[0] as usize, v[1] as usize))
                    }
                    None => None,
                };
                let zp = opt("weight_zero_point")?;
                let src = CtPackedSource::new(&t("weight_packed")?, &t("weight_scale")?, zp.as_ref(), shape, cfg_bits)?;
                let (ty, bytes) = convert_int(&src).with_context(|| format!("{prefix}: pack-quantized"))?;
                HostWeight { ty, bytes, n_in: src.n_in, n_out: src.n_out, out_scale: 1.0, kind }
            }
            LinearKind::Nvfp4 => {
                let (wn, w) = match opt("weight_packed")? {
                    Some(w) => ("weight_packed", w),
                    None => ("weight", t("weight")?),
                };
                let sc = t("weight_scale")?;
                ensure!(w.shape.len() == 2, "{prefix}.{wn}: expected 2-D, got {:?}", w.shape);
                let (n_out, n_in) = (w.shape[0], w.shape[1] * 2);
                // modelopt: dequant = fp4 * weight_scale * weight_scale_2; compressed-tensors: fp4 * weight_scale / weight_global_scale.
                let out_scale = if let Some(g) = opt("weight_scale_2")? {
                    f32_vec(&g)?.first().copied().unwrap_or(1.0)
                } else if let Some(g) = opt("weight_global_scale")? {
                    1.0 / f32_vec(&g)?.first().copied().unwrap_or(1.0)
                } else {
                    1.0
                };
                let bytes = nvfp4_to_ggml(w.data, sc.data, n_out, n_in).with_context(|| format!("{prefix}: NVFP4"))?;
                HostWeight { ty: GgmlType::NVFP4, bytes, n_in, n_out, out_scale, kind }
            }
            LinearKind::Mxfp4 => {
                let (wn, w) = match opt("weight_packed")? {
                    Some(w) => ("weight_packed", w),
                    None => ("weight", t("weight")?),
                };
                let sc = t("weight_scale")?;
                ensure!(w.shape.len() == 2, "{prefix}.{wn}: expected 2-D, got {:?}", w.shape);
                let (n_out, n_in) = (w.shape[0], w.shape[1] * 2);
                let bytes = mxfp4_to_ggml(w.data, sc.data, n_out, n_in).with_context(|| format!("{prefix}: MXFP4"))?;
                HostWeight { ty: GgmlType::MXFP4, bytes, n_in, n_out, out_scale: 1.0, kind }
            }
        };
        Ok(Some(hw))
    }
}

/// Minimal safetensors writer (tests and tooling): `(name, dtype string, shape, bytes)`.
pub fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dt, shape, data) in tensors {
        header.insert(
            (*name).to_string(),
            serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + data.len()]}),
        );
        off += data.len();
    }
    let h = serde_json::to_vec(&Value::Object(header))?;
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    for (_, _, _, d) in tensors {
        file.extend_from_slice(d);
    }
    std::fs::write(path, file).with_context(|| format!("write {}", path.display()))
}

#[cfg(test)]
mod tests;
