//! Test kit for NVIDIA Dory2.0-4B (arch `dory2`): a looped hybrid of gated delta product (GDP),
//! full attention and squared-ReLU MLP layers. Provides a tiny synthetic GGUF writer in the real
//! llama.cpp tensor layout and an independent, deliberately naive f32 CPU reference forward (a
//! transcription of the vLLM `dory2.py` model and its gated-delta-product layer/kernels).
//!
//! ```text
//! h = embed[tok]; input layers (single state each):   x += mixer(rms(x, attn_norm))
//! input_h = h; state = h
//! for loop in 0..K:
//!   loop_input = state + input_h; x = loop_input
//!   if loop > 0: x = entry_scale * rms(loop_input, loop_entry_norm) + entry_shift + input_mix * input_h
//!   for each recurrent layer (state/KV of THIS loop):
//!     n = scale * rms(x, attn_norm) + shift;  n += up(adapter_gate * down(n));  x += gate * mixer(n)
//!   new = state + sigmoid(W_su loop_input + b_su) * softplus(state_alpha) * (x - state)
//!   state = state + exit_gate * (new - state)
//! output layers (single state, conditioning of step K), output_norm, lm head
//! ```
//!
//! Layer kinds (`layer_pattern`): `M` gated delta product, `*` full attention (GQA, causal, no
//! RoPE / QK norm), `-` squared-ReLU MLP. Conditioning vectors (see [`Dory2Tables`]) are rows of
//! `build_loop_tables`: step `t` of a `K`-loop forward uses progress `(t+1)/K` (1.0 for `t == K`)
//! and budget `min(K, max_loops)/max_loops`; loop `L` uses step `L`, the output block step `K`.
//!
//! Matrices are streamed lazily from the mmapped GGUF (dequantized per row on every matmul)
//! unless small (see [`Dory2Ref::load_with`]), so the real 4B BF16 model never needs f32 copies.
//! Whole token batches go through each layer at once (equivalent to token by token, since every
//! recurrence/cache is causal), which lets each weight row be dequantized once per call.
//!
//! Used by the `tllm-cuda` GPU parity tests (which skip without an NVIDIA driver).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use tllm_gguf::write::Builder;
use tllm_gguf::{GgmlType, Gguf, TensorInfo, Value};

/// Dimensions of the (synthetic or loaded) model.
#[derive(Debug, Clone)]
pub struct Dory2Dims {
    pub hidden: usize,
    /// One char per layer: `M` gated delta product, `*` full attention, `-` squared-ReLU MLP.
    pub pattern: String,
    pub input_layers: usize,
    pub recurrent_layers: usize,
    pub output_layers: usize,
    /// Default / maximum loop count of the model (`dory2.num_loops`).
    pub num_loops: usize,
    /// GDP value heads and value head dim.
    pub v_heads: usize,
    pub v_dim: usize,
    /// GDP key groups and key head dim (state size K). `v_heads / k_heads` value heads share a group.
    pub k_heads: usize,
    pub k_dim: usize,
    /// Householder sub-steps per token.
    pub householder: usize,
    pub conv: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub attn_hd: usize,
    /// MLP width.
    pub ff: usize,
    /// Loop conditioner hidden size.
    pub cond: usize,
    pub cond_max_loops: usize,
    /// Loop adapter rank (0 = no adapter).
    pub rank: usize,
    pub input_mixing: bool,
    pub vocab: usize,
    pub eps: f32,
    /// `recurrent_kv_cache_mode == last_loop`: one KV cache per recurrent attention layer, overwritten by each loop.
    pub last_loop_kv: bool,
}

impl Dory2Dims {
    pub fn tiny() -> Self {
        Self {
            hidden: 64,
            pattern: "M*-M*M--M*".into(),
            input_layers: 3,
            recurrent_layers: 4,
            output_layers: 3,
            num_loops: 4,
            v_heads: 4,
            v_dim: 8,
            k_heads: 2,
            k_dim: 16,
            householder: 3,
            conv: 4,
            n_q: 4,
            n_kv: 2,
            attn_hd: 16,
            ff: 96,
            cond: 16,
            cond_max_loops: 4,
            rank: 8,
            input_mixing: true,
            vocab: 96,
            eps: 1e-5,
            last_loop_kv: false,
        }
    }
    pub fn n_layers(&self) -> usize {
        self.input_layers + self.recurrent_layers + self.output_layers
    }
    /// GDP value width `v_heads * v_dim`.
    pub fn v_total(&self) -> usize {
        self.v_heads * self.v_dim
    }
    /// GDP key width `k_heads * k_dim`.
    pub fn k_total(&self) -> usize {
        self.k_heads * self.k_dim
    }
    /// Conv channels `[v_0..v_{M-1} | k_0..k_{M-1} | q]`.
    pub fn conv_dim(&self) -> usize {
        self.householder * self.v_total() + (self.householder + 1) * self.k_total()
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * s).collect()
    }
    fn norm(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 1.0 + 0.1 * self.next()).collect()
    }
}

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Weight matrix bytes: Q8_0 when requested and rows are a multiple of 32, BF16 when requested, else F32.
fn mat_bytes(v: &[f32], n_in: usize, quant: GgmlType) -> (GgmlType, Vec<u8>) {
    if quant == GgmlType::Q8_0 && n_in.is_multiple_of(32) {
        let mut o = Vec::new();
        crate::ops::quantize_q8_0(v, &mut o);
        (GgmlType::Q8_0, o)
    } else if quant == GgmlType::BF16 {
        (GgmlType::BF16, v.iter().flat_map(|x| half::bf16::from_f32(*x).to_le_bytes()).collect())
    } else {
        (GgmlType::F32, f32b(v))
    }
}

/// Write a deterministic random-weight GGUF in the real `dory2` layout into `dir`.
/// `quant`: `F32`, `Q8_0` (weight matrices whose input width is a multiple of 32) or `BF16`;
/// norms, biases and SSM parameters stay F32.
pub fn write_dory2_gguf(d: &Dory2Dims, dir: &Path, quant: GgmlType) -> PathBuf {
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let (h, vd, kd, m) = (d.hidden, d.v_total(), d.k_total(), d.householder);
    let a = "dory2";
    let u = |x: usize| Value::U32(x as u32);
    let kinds: Vec<char> = d.pattern.chars().collect();
    assert_eq!(kinds.len(), d.n_layers());
    let mut b = Builder::new()
        .kv("general.architecture", Value::String(a.into()))
        .kv("general.name", Value::String("dory2-synthetic".into()))
        .kv(&format!("{a}.block_count"), u(kinds.len()))
        .kv(&format!("{a}.context_length"), u(4096))
        .kv(&format!("{a}.embedding_length"), u(h))
        .kv(&format!("{a}.feed_forward_length"), u(d.ff))
        .kv(&format!("{a}.attention.head_count"), u(d.n_q))
        .kv(&format!("{a}.attention.head_count_kv"), u(d.n_kv))
        .kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(d.eps))
        .kv(&format!("{a}.attention.key_length"), u(d.attn_hd))
        .kv(&format!("{a}.attention.value_length"), u(d.attn_hd))
        .kv(&format!("{a}.input_layer_count"), u(d.input_layers))
        .kv(&format!("{a}.recurrent_layer_count"), u(d.recurrent_layers))
        .kv(&format!("{a}.output_layer_count"), u(d.output_layers))
        .kv(&format!("{a}.num_loops"), u(d.num_loops))
        .kv(&format!("{a}.layer_pattern"), Value::String(d.pattern.clone()))
        .kv(
            &format!("{a}.recurrent_kv_cache_mode"),
            Value::String(if d.last_loop_kv { "last_loop" } else { "per_loop" }.into()),
        )
        .kv(&format!("{a}.loop_conditioning.hidden_size"), u(d.cond))
        .kv(&format!("{a}.loop_conditioning.max_loops"), u(d.cond_max_loops))
        .kv(&format!("{a}.loop_adapter_rank"), u(d.rank))
        .kv(&format!("{a}.loop_input_mixing"), Value::Bool(d.input_mixing))
        .kv(&format!("{a}.vocab_size"), u(d.vocab))
        .kv(&format!("{a}.ssm.conv_kernel"), u(d.conv))
        .kv(&format!("{a}.ssm.inner_size"), u(vd))
        .kv(&format!("{a}.ssm.state_size"), u(d.k_dim))
        .kv(&format!("{a}.ssm.time_step_rank"), u(d.v_heads))
        .kv(&format!("{a}.ssm.group_count"), u(d.k_heads))
        .kv(&format!("{a}.ssm.householder_count"), u(m));
    // Matrix with ggml dims (n_in, n_out); uniform +-gain*1.7/sqrt(n_in) keeps activations well conditioned.
    let w = |b: Builder, name: &str, n_in: usize, n_out: usize, r: &mut Rng, gain: f32| -> Builder {
        let v = r.vec(n_in * n_out, gain * 1.7 / (n_in as f32).sqrt());
        let (ty, bytes) = mat_bytes(&v, n_in, quant);
        b.tensor(name, &[n_in as u64, n_out as u64], ty, bytes)
    };
    let f = |b: Builder, name: &str, dims: &[u64], v: Vec<f32>| b.tensor(name, dims, GgmlType::F32, f32b(&v));
    // Linear with F32 bias.
    let lin = |b: Builder, p: &str, n_in: usize, n_out: usize, r: &mut Rng, gain: f32, bias: f32| -> Builder {
        let b = w(b, &format!("{p}.weight"), n_in, n_out, r, gain);
        f(b, &format!("{p}.bias"), &[n_out as u64], r.vec(n_out, bias))
    };
    let (c, rk) = (d.cond, d.rank);
    b = w(b, "token_embd.weight", h, d.vocab, &mut r, 1.0);
    b = f(b, "output_norm.weight", &[h as u64], r.norm(h));
    b = w(b, "output.weight", h, d.vocab, &mut r, 1.0);
    b = lin(b, "loop_cond_up", 2 * c, c, &mut r, 1.0, 0.1);
    b = lin(b, "loop_cond_down", c, c, &mut r, 1.0, 0.1);
    b = f(b, "loop_entry_norm.weight", &[h as u64], r.norm(h));
    b = lin(b, "loop_entry_gamma", c, h, &mut r, 0.3, 0.05);
    b = lin(b, "loop_entry_beta", c, h, &mut r, 0.3, 0.05);
    b = lin(b, "loop_exit_gate", c, h, &mut r, 0.3, 0.05);
    b = lin(b, "loop_input_mix", c, h, &mut r, 0.3, 0.05);
    b = lin(b, "state_update", h, h, &mut r, 1.0, 0.1);
    b = f(b, "state_alpha.weight", &[h as u64], r.vec(h, 0.5));
    for (i, &k) in kinds.iter().enumerate() {
        let p = format!("blk.{i}");
        b = f(b, &format!("{p}.attn_norm.weight"), &[h as u64], r.norm(h));
        match k {
            'M' => {
                b = w(b, &format!("{p}.attn_gate.weight"), h, vd, &mut r, 1.0);
                b = w(b, &format!("{p}.attn_v.weight"), h, m * vd, &mut r, 1.0);
                b = w(b, &format!("{p}.attn_k.weight"), h, m * kd, &mut r, 1.0);
                b = w(b, &format!("{p}.attn_q.weight"), h, kd, &mut r, 1.0);
                b = w(b, &format!("{p}.ssm_beta.weight"), h, m * d.v_heads, &mut r, 1.0);
                b = w(b, &format!("{p}.ssm_alpha.weight"), h, d.v_heads, &mut r, 1.0);
                let cd = d.conv_dim();
                b = f(b, &format!("{p}.ssm_conv1d.weight"), &[d.conv as u64, cd as u64], r.vec(d.conv * cd, 0.5));
                b = f(b, &format!("{p}.ssm_dt.bias"), &[d.v_heads as u64], r.vec(d.v_heads, 0.5));
                // A = -exp(A_log), already negated in the GGUF.
                let a_vals: Vec<f32> = (0..d.v_heads).map(|k| -(k as f32 + 1.0) * 0.25).collect();
                b = f(b, &format!("{p}.ssm_a"), &[d.v_heads as u64], a_vals);
                b = f(b, &format!("{p}.ssm_norm.weight"), &[vd as u64], r.norm(vd));
                b = w(b, &format!("{p}.ssm_out.weight"), vd, h, &mut r, 0.7);
            }
            '*' => {
                let (qd, kvd) = (d.n_q * d.attn_hd, d.n_kv * d.attn_hd);
                b = w(b, &format!("{p}.attn_q.weight"), h, qd, &mut r, 1.0);
                b = w(b, &format!("{p}.attn_k.weight"), h, kvd, &mut r, 1.0);
                b = w(b, &format!("{p}.attn_v.weight"), h, kvd, &mut r, 1.0);
                b = w(b, &format!("{p}.attn_output.weight"), qd, h, &mut r, 0.7);
            }
            _ => {
                b = w(b, &format!("{p}.ffn_up.weight"), h, d.ff, &mut r, 1.0);
                b = w(b, &format!("{p}.ffn_down.weight"), d.ff, h, &mut r, 0.7);
            }
        }
        if i >= d.input_layers {
            b = lin(b, &format!("{p}.loop_gamma"), c, h, &mut r, 0.3, 0.05);
            b = lin(b, &format!("{p}.loop_beta"), c, h, &mut r, 0.3, 0.05);
            b = lin(b, &format!("{p}.loop_gate"), c, h, &mut r, 0.3, 0.05);
            if rk > 0 {
                b = lin(b, &format!("{p}.loop_adapter_gate"), c, rk, &mut r, 0.5, 0.1);
                b = w(b, &format!("{p}.loop_adapter_up.weight"), rk, h, &mut r, 0.3);
                b = w(b, &format!("{p}.loop_adapter_down.weight"), h, rk, &mut r, 0.5);
            }
        }
    }
    std::fs::create_dir_all(dir).expect("create synthetic gguf dir");
    let path = dir.join("dory2-synthetic.gguf");
    std::fs::write(&path, b.build()).expect("write synthetic gguf");
    path
}

/// Tiny random-weight `dory2` GGUF (see [`Dory2Dims::tiny`], Q8_0 matrices where the row width
/// allows) in a fresh temp directory; the caller may remove `path.parent()`.
pub fn build_synthetic_dory2_gguf(tag: &str) -> PathBuf {
    build_synthetic_dory2_gguf_ex(tag, GgmlType::Q8_0)
}

/// Like [`build_synthetic_dory2_gguf`] with an explicit weight type (`F32`, `Q8_0` or `BF16`).
pub fn build_synthetic_dory2_gguf_ex(tag: &str, quant: GgmlType) -> PathBuf {
    build_synthetic_dory2_gguf_mode(tag, quant, false)
}

/// Like [`build_synthetic_dory2_gguf_ex`] with `recurrent_kv_cache_mode` `last_loop` (true) or `per_loop`.
pub fn build_synthetic_dory2_gguf_mode(tag: &str, quant: GgmlType, last_loop: bool) -> PathBuf {
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-dory2-{tag}-{}", std::process::id()));
    write_dory2_gguf(&Dory2Dims { last_loop_kv: last_loop, ..Dory2Dims::tiny() }, &dir, quant)
}

// ---------------------------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------------------------

enum Src {
    Dense(Vec<f32>),
    Raw { g: Arc<Gguf>, ti: TensorInfo },
}

/// `[n_out][n_in]` row-major matrix, dense f32 or streamed (dequantized per row) from the GGUF.
struct Mat {
    n_in: usize,
    n_out: usize,
    src: Src,
}

impl Mat {
    /// `x`: `[t][n_in]` -> `[t][n_out]`.
    fn matmul(&self, x: &[f32], t: usize) -> Vec<f32> {
        assert_eq!(x.len(), t * self.n_in);
        let (n_in, n_out) = (self.n_in, self.n_out);
        let bytes: Option<&[u8]> = match &self.src {
            Src::Raw { g, ti } => Some(g.tensor_bytes(ti).expect("tensor bytes")),
            Src::Dense(_) => None,
        };
        let rb = match &self.src {
            Src::Raw { ti, .. } => ti.ty.bytes_for(n_in as u64),
            Src::Dense(_) => 0,
        };
        let range = |r0: usize, r1: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; (r1 - r0) * t];
            let mut scratch = vec![0.0f32; if bytes.is_some() { n_in } else { 0 }];
            for r in r0..r1 {
                let row: &[f32] = match (&self.src, bytes) {
                    (Src::Dense(w), _) => &w[r * n_in..(r + 1) * n_in],
                    (Src::Raw { ti, .. }, Some(b)) => {
                        crate::ops::dequant_gguf_row(ti.ty, &b[r * rb..(r + 1) * rb], &mut scratch).expect("dequant");
                        &scratch
                    }
                    _ => unreachable!(),
                };
                for ti in 0..t {
                    out[(r - r0) * t + ti] = row.iter().zip(&x[ti * n_in..(ti + 1) * n_in]).map(|(a, b)| a * b).sum();
                }
            }
            out
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(n_out).max(1);
        let parts: Vec<(usize, Vec<f32>)> = if threads == 1 || n_out * n_in * t < (1 << 18) {
            vec![(0, range(0, n_out))]
        } else {
            let chunk = n_out.div_ceil(threads);
            std::thread::scope(|s| {
                let hs: Vec<_> = (0..n_out)
                    .step_by(chunk)
                    .map(|r0| {
                        let range = &range;
                        s.spawn(move || (r0, range(r0, (r0 + chunk).min(n_out))))
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().expect("matmul thread")).collect()
            })
        };
        let mut out = vec![0.0f32; t * n_out];
        for (r0, p) in parts {
            let rows = p.len() / t;
            for rr in 0..rows {
                for ti in 0..t {
                    out[ti * n_out + r0 + rr] = p[rr * t + ti];
                }
            }
        }
        out
    }

    /// Dequantize one row (embedding lookup).
    fn row(&self, r: usize) -> Vec<f32> {
        match &self.src {
            Src::Dense(w) => w[r * self.n_in..(r + 1) * self.n_in].to_vec(),
            Src::Raw { g, ti } => {
                let b = g.tensor_bytes(ti).expect("tensor bytes");
                let rb = ti.ty.bytes_for(self.n_in as u64);
                let mut o = vec![0.0; self.n_in];
                crate::ops::dequant_gguf_row(ti.ty, &b[r * rb..(r + 1) * rb], &mut o).expect("dequant");
                o
            }
        }
    }
}

/// Linear layer with bias.
struct Lin {
    w: Mat,
    b: Vec<f32>,
}

impl Lin {
    fn fwd(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = self.w.matmul(x, t);
        for row in y.chunks_mut(self.w.n_out) {
            for (a, b) in row.iter_mut().zip(&self.b) {
                *a += b;
            }
        }
        y
    }
    fn vec(&self, x: &[f32]) -> Vec<f32> {
        self.fwd(x, 1)
    }
}

struct Loader {
    g: Arc<Gguf>,
    dense_limit: usize,
}

impl Loader {
    fn mat(&self, name: &str) -> Result<Mat> {
        let ti = self.g.tensor(name).with_context(|| format!("missing tensor {name}"))?.clone();
        let n_in = ti.dims[0] as usize;
        let n_out: usize = ti.dims[1..].iter().map(|&x| x as usize).product();
        if n_in * n_out > self.dense_limit {
            return Ok(Mat { n_in, n_out, src: Src::Raw { g: self.g.clone(), ti } });
        }
        let raw = self.g.tensor_bytes(&ti)?;
        let rb = ti.ty.bytes_for(n_in as u64);
        let mut w = vec![0.0f32; n_in * n_out];
        for r in 0..n_out {
            crate::ops::dequant_gguf_row(ti.ty, &raw[r * rb..(r + 1) * rb], &mut w[r * n_in..(r + 1) * n_in])?;
        }
        Ok(Mat { n_in, n_out, src: Src::Dense(w) })
    }
    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        let ti = self.g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
        let n: usize = ti.dims.iter().map(|&x| x as usize).product();
        let raw = self.g.tensor_bytes(ti)?;
        let mut w = vec![0.0f32; n];
        // Vectors are dequantized as one flat row (F32/F16/BF16 are not block formats).
        crate::ops::dequant_gguf_row(ti.ty, &raw[..ti.ty.bytes_for(n as u64)], &mut w)?;
        Ok(w)
    }
    fn lin(&self, p: &str) -> Result<Lin> {
        Ok(Lin { w: self.mat(&format!("{p}.weight"))?, b: self.vec(&format!("{p}.bias"))? })
    }
}

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------

struct Gdp {
    z: Mat,
    v: Mat,
    k: Mat,
    q: Mat,
    b: Mat,
    a: Mat,
    conv_w: Vec<f32>, // [conv_dim][kernel]
    dt_bias: Vec<f32>,
    a_neg: Vec<f32>, // -exp(A_log)
    norm: Vec<f32>,
    out: Mat,
}

enum Mixer {
    Gdp(Box<Gdp>),
    Attn { q: Mat, k: Mat, v: Mat, o: Mat },
    Mlp { up: Mat, down: Mat },
}

struct Cond {
    gamma: Lin,
    beta: Lin,
    gate: Lin,
    adapter: Option<(Lin, Mat, Mat)>, // (adapter_gate, up, down)
}

struct Layer {
    norm: Vec<f32>,
    mixer: Mixer,
    cond: Option<Cond>,
}

/// Conditioning vectors of one sublayer at one step.
#[derive(Debug, Clone)]
pub struct Dory2Sublayer {
    /// `1 + gamma_head(c)`.
    pub scale: Vec<f32>,
    /// `beta_head(c)`.
    pub shift: Vec<f32>,
    /// `1 + gate_head(c)`.
    pub gate: Vec<f32>,
    /// `adapter_gate(c)` (empty when the model has no adapter).
    pub adapter_gate: Vec<f32>,
}

/// Loop seam conditioning at one step.
#[derive(Debug, Clone)]
pub struct Dory2Seam {
    /// `1 + entry_gamma(c)`.
    pub entry_scale: Vec<f32>,
    /// `entry_beta(c)`.
    pub entry_shift: Vec<f32>,
    /// `input_mix(c)` (None without `loop_input_mixing`).
    pub input_mix: Option<Vec<f32>>,
    /// `(1.0 if step == 0 else 0.0) + exit_gate(c)`.
    pub exit_gate: Vec<f32>,
}

/// Precomputed conditioning for a `loops`-loop forward (the `build_loop_tables` rows of that loop
/// count). Index `[step]` with `step` in `0..=loops`: loop `L` uses step `L`, the output block step `loops`.
#[derive(Debug, Clone)]
pub struct Dory2Tables {
    pub loops: usize,
    /// Conditioner output `c` per step.
    pub cond: Vec<Vec<f32>>,
    /// Seam vectors per step.
    pub seam: Vec<Dory2Seam>,
    /// `[step][layer]`: `Some` for layers with index >= `input_layers`.
    pub sublayer: Vec<Vec<Option<Dory2Sublayer>>>,
}

/// Naive f32 Dory2.
pub struct Dory2Ref {
    d: Dory2Dims,
    embd: Mat,
    out_norm: Vec<f32>,
    head: Mat,
    cond_up: Lin,
    cond_down: Lin,
    entry_norm: Vec<f32>,
    entry_gamma: Lin,
    entry_beta: Lin,
    exit_gate: Lin,
    input_mix: Option<Lin>,
    state_update: Lin,
    state_alpha: Vec<f32>,
    layers: Vec<Layer>,
}

/// State of one layer in one loop slot.
#[derive(Clone, Debug)]
pub enum Dory2LayerState {
    /// MLP layers.
    None,
    /// Gated delta product: `conv` = last `kernel-1` pre-conv inputs `[conv_dim][kernel-1]` (oldest
    /// first), `ssm` = delta-rule state `[v_heads][v_dim][k_dim]`.
    Gdp { conv: Vec<f32>, ssm: Vec<f32> },
    /// Attention: K and V rows `[len][n_kv*attn_hd]`.
    Attn { k: Vec<f32>, v: Vec<f32> },
}

/// Per-sequence recurrent + KV state. `Clone` = snapshot for speculative rollback.
#[derive(Clone, Debug)]
pub struct Dory2State {
    /// `layers[layer][slot]`: recurrent-block layers have `loops` slots (slot = loop index),
    /// input and output block layers a single slot 0.
    pub layers: Vec<Vec<Dory2LayerState>>,
    /// Maximum loop count this state supports.
    pub loops: usize,
    /// Tokens processed so far.
    pub len: usize,
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * s * w).collect()
}
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `cat(cos(args), sin(args))`, `args = v * exp(-ln(100) * i / (dim/2)) * 100`.
fn sinusoidal(v: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let args: Vec<f32> = (0..half).map(|i| v * (-(100.0f32).ln() * i as f32 / half as f32).exp() * 100.0).collect();
    args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).collect()
}

/// One token of the gated delta product recurrence for all value heads (the fused recurrent kernel).
///
/// `state`: `[v_heads][v_dim][k_dim]`; `conv_out`: post-conv row `[v_0..v_{M-1} | k_0..k_{M-1} | q]`;
/// `b`: `[M][v_heads]` (pre-sigmoid); `a`: `[v_heads]`; `a_neg` = `-exp(A_log)`. Returns `[v_heads*v_dim]`.
pub fn gdp_recurrent_step(
    d: &Dory2Dims,
    a_neg: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    conv_out: &[f32],
    b: &[f32],
    a: &[f32],
) -> Vec<f32> {
    let (m, hv_n, vn, kn) = (d.householder, d.v_heads, d.v_dim, d.k_dim);
    let (vd, kd) = (d.v_total(), d.k_total());
    let per = hv_n / d.k_heads;
    let l2 = |x: &[f32]| -> Vec<f32> {
        let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        x.iter().map(|v| v * s).collect()
    };
    let mut out = vec![0.0f32; vd];
    for hv in 0..hv_n {
        let g = hv / per;
        let s_h = &mut state[hv * vn * kn..(hv + 1) * vn * kn];
        let decay = (a_neg[hv] * softplus(a[hv] + dt_bias[hv])).exp();
        for s in s_h.iter_mut() {
            *s *= decay;
        }
        for st in 0..m {
            let mut v: Vec<f32> = conv_out[st * vd + hv * vn..st * vd + (hv + 1) * vn].to_vec();
            let ko = m * vd + st * kd + g * kn;
            let k = l2(&conv_out[ko..ko + kn]);
            let beta = sigmoid(b[st * hv_n + hv]);
            for (e, ve) in v.iter_mut().enumerate() {
                let sk: f32 = s_h[e * kn..(e + 1) * kn].iter().zip(&k).map(|(a, b)| a * b).sum();
                *ve = (*ve - sk) * beta;
            }
            for (e, ve) in v.iter().enumerate() {
                for (c, kc) in k.iter().enumerate() {
                    s_h[e * kn + c] += ve * kc;
                }
            }
        }
        let qo = m * vd + m * kd + g * kn;
        let q: Vec<f32> = l2(&conv_out[qo..qo + kn]).iter().map(|v| v * (kn as f32).powf(-0.5)).collect();
        for e in 0..vn {
            out[hv * vn + e] = s_h[e * kn..(e + 1) * kn].iter().zip(&q).map(|(a, b)| a * b).sum();
        }
    }
    out
}

fn gate_u(g: &Gguf, k: &str) -> Result<usize> {
    let v = g.get(&format!("dory2.{k}")).with_context(|| format!("missing dory2.{k}"))?;
    let n = match v {
        Value::Array(a) => a.iter().filter_map(Value::as_u64).find(|&x| x > 0),
        _ => v.as_u64(),
    };
    Ok(n.with_context(|| format!("bad dory2.{k}"))? as usize)
}

impl Dory2Ref {
    /// Load from a GGUF (`arch dory2`); matrices above 1M elements are streamed lazily.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with(path, 1 << 20)
    }

    /// Like [`load`](Self::load); matrices with at most `dense_limit` elements are dequantized to
    /// f32 up front, larger ones are dequantized per row at every use (`0` = everything lazy).
    pub fn load_with(path: &Path, dense_limit: usize) -> Result<Self> {
        let g = Arc::new(Gguf::open(path)?);
        if g.architecture() != Some("dory2") {
            bail!("not a dory2 GGUF: {:?}", g.architecture());
        }
        let u = |k: &str| gate_u(&g, k);
        let pattern = g.get_str("dory2.layer_pattern").context("missing dory2.layer_pattern")?.to_string();
        let v_total = u("ssm.inner_size")?;
        let v_heads = u("ssm.time_step_rank")?;
        let hidden = u("embedding_length")?;
        let mut d = Dory2Dims {
            hidden,
            input_layers: u("input_layer_count")?,
            recurrent_layers: u("recurrent_layer_count")?,
            output_layers: u("output_layer_count")?,
            num_loops: u("num_loops")?,
            v_heads,
            v_dim: v_total / v_heads,
            k_heads: u("ssm.group_count")?,
            k_dim: u("ssm.state_size")?,
            householder: u("ssm.householder_count")?,
            conv: u("ssm.conv_kernel")?,
            n_q: u("attention.head_count")?,
            n_kv: u("attention.head_count_kv")?,
            attn_hd: u("attention.key_length")?,
            ff: u("feed_forward_length")?,
            cond: u("loop_conditioning.hidden_size")?,
            cond_max_loops: u("loop_conditioning.max_loops")?,
            rank: u("loop_adapter_rank").unwrap_or(0),
            input_mixing: g.get("dory2.loop_input_mixing").and_then(Value::as_bool).unwrap_or(true),
            vocab: 0,
            eps: g.get_f64("dory2.attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            last_loop_kv: g.get_str("dory2.recurrent_kv_cache_mode") == Some("last_loop"),
            pattern,
        };
        if d.pattern.chars().count() != d.n_layers() || d.n_layers() != u("block_count")? {
            bail!("layer_pattern / layer counts disagree");
        }
        let ld = Loader { g: g.clone(), dense_limit };
        let embd = ld.mat("token_embd.weight")?;
        d.vocab = embd.n_out;
        let mut layers = Vec::new();
        for (i, c) in d.pattern.chars().enumerate() {
            let p = format!("blk.{i}");
            let m = |s: &str| ld.mat(&format!("{p}.{s}"));
            let v = |s: &str| ld.vec(&format!("{p}.{s}"));
            let mixer = match c {
                'M' => Mixer::Gdp(Box::new(Gdp {
                    z: m("attn_gate.weight")?,
                    v: m("attn_v.weight")?,
                    k: m("attn_k.weight")?,
                    q: m("attn_q.weight")?,
                    b: m("ssm_beta.weight")?,
                    a: m("ssm_alpha.weight")?,
                    conv_w: v("ssm_conv1d.weight")?,
                    dt_bias: v("ssm_dt.bias")?,
                    a_neg: v("ssm_a")?,
                    norm: v("ssm_norm.weight")?,
                    out: m("ssm_out.weight")?,
                })),
                '*' => Mixer::Attn {
                    q: m("attn_q.weight")?,
                    k: m("attn_k.weight")?,
                    v: m("attn_v.weight")?,
                    o: m("attn_output.weight")?,
                },
                '-' => Mixer::Mlp { up: m("ffn_up.weight")?, down: m("ffn_down.weight")? },
                c => bail!("unknown layer kind {c:?}"),
            };
            let cond = if i >= d.input_layers {
                let lin = |s: &str| ld.lin(&format!("{p}.{s}"));
                let adapter = if g.has_tensor(&format!("{p}.loop_adapter_up.weight")) {
                    Some((lin("loop_adapter_gate")?, m("loop_adapter_up.weight")?, m("loop_adapter_down.weight")?))
                } else {
                    None
                };
                Some(Cond { gamma: lin("loop_gamma")?, beta: lin("loop_beta")?, gate: lin("loop_gate")?, adapter })
            } else {
                None
            };
            layers.push(Layer { norm: v("attn_norm.weight")?, mixer, cond });
        }
        Ok(Self {
            embd,
            out_norm: ld.vec("output_norm.weight")?,
            head: ld.mat("output.weight")?,
            cond_up: ld.lin("loop_cond_up")?,
            cond_down: ld.lin("loop_cond_down")?,
            entry_norm: ld.vec("loop_entry_norm.weight")?,
            entry_gamma: ld.lin("loop_entry_gamma")?,
            entry_beta: ld.lin("loop_entry_beta")?,
            exit_gate: ld.lin("loop_exit_gate")?,
            input_mix: if g.has_tensor("loop_input_mix.weight") && d.input_mixing {
                Some(ld.lin("loop_input_mix")?)
            } else {
                None
            },
            state_update: ld.lin("state_update")?,
            state_alpha: ld.vec("state_alpha.weight")?,
            layers,
            d,
        })
    }

    pub fn dims(&self) -> &Dory2Dims {
        &self.d
    }

    pub fn n_vocab(&self) -> usize {
        self.d.vocab
    }

    /// Fresh state supporting forwards of up to `loops` loops.
    pub fn new_state(&self, loops: usize) -> Dory2State {
        let d = &self.d;
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let in_rec = i >= d.input_layers && i < d.input_layers + d.recurrent_layers;
                let shared = d.last_loop_kv && matches!(l.mixer, Mixer::Attn { .. });
                let slots = if in_rec && !shared { loops } else { 1 };
                let one = match l.mixer {
                    Mixer::Gdp(_) => Dory2LayerState::Gdp {
                        conv: vec![0.0; d.conv_dim() * (d.conv - 1)],
                        ssm: vec![0.0; d.v_heads * d.v_dim * d.k_dim],
                    },
                    Mixer::Attn { .. } => Dory2LayerState::Attn { k: vec![], v: vec![] },
                    Mixer::Mlp { .. } => Dory2LayerState::None,
                };
                vec![one; slots]
            })
            .collect();
        Dory2State { layers, loops, len: 0 }
    }

    /// Loop conditioner `c = Linear(SiLU(Linear(cat(sinusoidal(progress), sinusoidal(budget)))))`.
    pub fn conditioner(&self, progress: f32, budget: f32) -> Vec<f32> {
        let c = self.d.cond;
        let mut inp = sinusoidal(progress, c);
        inp.extend(sinusoidal(budget, c));
        let h: Vec<f32> = self.cond_up.vec(&inp).into_iter().map(silu).collect();
        self.cond_down.vec(&h)
    }

    /// Conditioning rows of a `loops`-loop forward (`build_loop_tables` for that loop count).
    pub fn loop_tables(&self, loops: usize) -> Dory2Tables {
        let d = &self.d;
        let budget = loops.min(d.cond_max_loops) as f32 / d.cond_max_loops as f32;
        let (mut cs, mut seams, mut subs) = (vec![], vec![], vec![]);
        for t in 0..=loops {
            let progress = if t < loops { (t + 1) as f32 / loops as f32 } else { 1.0 };
            let c = self.conditioner(progress, budget);
            let prior = if t == 0 { 1.0 } else { 0.0 };
            seams.push(Dory2Seam {
                entry_scale: self.entry_gamma.vec(&c).into_iter().map(|v| 1.0 + v).collect(),
                entry_shift: self.entry_beta.vec(&c),
                input_mix: self.input_mix.as_ref().map(|l| l.vec(&c)),
                exit_gate: self.exit_gate.vec(&c).into_iter().map(|v| prior + v).collect(),
            });
            subs.push(
                self.layers
                    .iter()
                    .map(|l| {
                        l.cond.as_ref().map(|cd| Dory2Sublayer {
                            scale: cd.gamma.vec(&c).into_iter().map(|v| 1.0 + v).collect(),
                            shift: cd.beta.vec(&c),
                            gate: cd.gate.vec(&c).into_iter().map(|v| 1.0 + v).collect(),
                            adapter_gate: cd.adapter.as_ref().map(|a| a.0.vec(&c)).unwrap_or_default(),
                        })
                    })
                    .collect(),
            );
            cs.push(c);
        }
        Dory2Tables { loops, cond: cs, seam: seams, sublayer: subs }
    }

    /// Logits of every row of `tokens` for a `loops`-loop forward (`1 <= loops <= st.loops`),
    /// continuing from (and updating) `st`.
    #[allow(clippy::needless_range_loop)]
    pub fn forward(&self, st: &mut Dory2State, tokens: &[u32], loops: usize) -> Vec<Vec<f32>> {
        let d = &self.d;
        assert!(loops >= 1 && loops <= st.loops, "loops {loops} outside 1..={}", st.loops);
        let t = tokens.len();
        if t == 0 {
            return vec![];
        }
        let h = d.hidden;
        let tables = self.loop_tables(loops);
        let mut x: Vec<f32> = tokens.iter().flat_map(|&tok| self.embd.row(tok as usize)).collect();
        for li in 0..d.input_layers {
            self.run_layer(li, &mut st.layers[li][0], &mut x, t, None);
        }
        let input_h = x.clone();
        let mut state = x;
        let rec = d.input_layers..d.input_layers + d.recurrent_layers;
        for lp in 0..loops {
            let loop_input: Vec<f32> = state.iter().zip(&input_h).map(|(a, b)| a + b).collect();
            let seam = &tables.seam[lp];
            let mut x = loop_input.clone();
            if lp > 0 {
                for ti in 0..t {
                    let n = rms(&loop_input[ti * h..(ti + 1) * h], &self.entry_norm, d.eps);
                    for i in 0..h {
                        let mix = seam.input_mix.as_ref().map_or(0.0, |m| m[i] * input_h[ti * h + i]);
                        x[ti * h + i] = seam.entry_scale[i] * n[i] + seam.entry_shift[i] + mix;
                    }
                }
            }
            for li in rec.clone() {
                let c = tables.sublayer[lp][li].as_ref();
                let mut slot = lp;
                if d.last_loop_kv {
                    if let Dory2LayerState::Attn { k, v } = &mut st.layers[li][0] {
                        // Shared cache: this loop overwrites the entries of the chunk the previous loop wrote.
                        let kvd = d.n_kv * d.attn_hd;
                        k.truncate(st.len * kvd);
                        v.truncate(st.len * kvd);
                        slot = 0;
                    }
                }
                self.run_layer(li, &mut st.layers[li][slot], &mut x, t, c);
            }
            let logits = self.state_update.fwd(&loop_input, t);
            let alpha: Vec<f32> = self.state_alpha.iter().map(|&a| softplus(a)).collect();
            for ti in 0..t {
                for i in 0..h {
                    let j = ti * h + i;
                    let new = state[j] + sigmoid(logits[j]) * alpha[i] * (x[j] - state[j]);
                    state[j] += seam.exit_gate[i] * (new - state[j]);
                }
            }
        }
        let mut x = state;
        for li in rec.end..d.n_layers() {
            let c = tables.sublayer[loops][li].as_ref();
            self.run_layer(li, &mut st.layers[li][0], &mut x, t, c);
        }
        let xn: Vec<f32> = (0..t).flat_map(|ti| rms(&x[ti * h..(ti + 1) * h], &self.out_norm, d.eps)).collect();
        st.len += t;
        let logits = self.head.matmul(&xn, t);
        logits.chunks(d.vocab).map(|c| c.to_vec()).collect()
    }

    /// `x += gate * mixer(modulate(rms(x, attn_norm)))` for all `t` rows.
    fn run_layer(&self, li: usize, ls: &mut Dory2LayerState, x: &mut [f32], t: usize, cond: Option<&Dory2Sublayer>) {
        let l = &self.layers[li];
        let h = self.d.hidden;
        let mut n: Vec<f32> = (0..t).flat_map(|ti| rms(&x[ti * h..(ti + 1) * h], &l.norm, self.d.eps)).collect();
        if let (Some(c), Some(cd)) = (cond, l.cond.as_ref()) {
            for row in n.chunks_mut(h) {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = c.scale[i] * *v + c.shift[i];
                }
            }
            if let Some((_, up, down)) = &cd.adapter {
                let mut lo = down.matmul(&n, t);
                for row in lo.chunks_mut(c.adapter_gate.len()) {
                    for (v, g) in row.iter_mut().zip(&c.adapter_gate) {
                        *v *= g;
                    }
                }
                let add = up.matmul(&lo, t);
                for (a, b) in n.iter_mut().zip(&add) {
                    *a += b;
                }
            }
        }
        let mut y = match (&l.mixer, ls) {
            (Mixer::Gdp(g), Dory2LayerState::Gdp { conv, ssm }) => self.gdp(g, conv, ssm, &n, t),
            (Mixer::Attn { q, k, v, o }, Dory2LayerState::Attn { k: kc, v: vc }) => {
                self.attn(q, k, v, o, kc, vc, &n, t)
            }
            (Mixer::Mlp { up, down }, _) => {
                let mut u = up.matmul(&n, t);
                for v in &mut u {
                    *v = v.max(0.0) * v.max(0.0);
                }
                down.matmul(&u, t)
            }
            _ => unreachable!("layer/state kind mismatch"),
        };
        if let Some(c) = cond {
            for row in y.chunks_mut(h) {
                for (v, g) in row.iter_mut().zip(&c.gate) {
                    *v *= g;
                }
            }
        }
        for (a, b) in x.iter_mut().zip(&y) {
            *a += b;
        }
    }

    fn gdp(&self, g: &Gdp, conv_st: &mut [f32], ssm: &mut [f32], n: &[f32], t: usize) -> Vec<f32> {
        let d = &self.d;
        let (vd, kd, m, hv) = (d.v_total(), d.k_total(), d.householder, d.v_heads);
        let (cd, ks) = (d.conv_dim(), d.conv);
        let z = g.z.matmul(n, t);
        let (pv, pk, pq) = (g.v.matmul(n, t), g.k.matmul(n, t), g.q.matmul(n, t));
        let (pb, pa) = (g.b.matmul(n, t), g.a.matmul(n, t));
        let mut core = vec![0.0f32; t * vd];
        for ti in 0..t {
            // Mixed row [v_0..v_{M-1} | k_0..k_{M-1} | q].
            let mut xbc = Vec::with_capacity(cd);
            xbc.extend_from_slice(&pv[ti * m * vd..(ti + 1) * m * vd]);
            xbc.extend_from_slice(&pk[ti * m * kd..(ti + 1) * m * kd]);
            xbc.extend_from_slice(&pq[ti * kd..(ti + 1) * kd]);
            // Causal depthwise conv (no bias) + SiLU over [state (k-1 inputs), current input].
            let mut conv = vec![0.0f32; cd];
            for c in 0..cd {
                let mut acc = 0.0;
                for j in 0..ks {
                    let xv = if j + 1 < ks { conv_st[c * (ks - 1) + j] } else { xbc[c] };
                    acc += g.conv_w[c * ks + j] * xv;
                }
                conv[c] = silu(acc);
                for j in 0..ks - 2 {
                    conv_st[c * (ks - 1) + j] = conv_st[c * (ks - 1) + j + 1];
                }
                conv_st[c * (ks - 1) + ks - 2] = xbc[c];
            }
            let o = gdp_recurrent_step(
                d,
                &g.a_neg,
                &g.dt_bias,
                ssm,
                &conv,
                &pb[ti * m * hv..(ti + 1) * m * hv],
                &pa[ti * hv..(ti + 1) * hv],
            );
            // Gated group RMSNorm: y = x * silu(z), groups of v_total / k_heads channels.
            let gs = vd / d.k_heads;
            let zr = &z[ti * vd..(ti + 1) * vd];
            for gi in 0..d.k_heads {
                let yv: Vec<f32> = (gi * gs..(gi + 1) * gs).map(|i| o[i] * silu(zr[i])).collect();
                let r = rms(&yv, &g.norm[gi * gs..(gi + 1) * gs], d.eps);
                core[ti * vd + gi * gs..ti * vd + (gi + 1) * gs].copy_from_slice(&r);
            }
        }
        g.out.matmul(&core, t)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        q: &Mat,
        k: &Mat,
        v: &Mat,
        o: &Mat,
        kc: &mut Vec<f32>,
        vc: &mut Vec<f32>,
        n: &[f32],
        t: usize,
    ) -> Vec<f32> {
        let d = &self.d;
        let (hd, kvd) = (d.attn_hd, d.n_kv * d.attn_hd);
        let (qa, ka, va) = (q.matmul(n, t), k.matmul(n, t), v.matmul(n, t));
        let rep = d.n_q / d.n_kv;
        let mut ctx = vec![0.0f32; t * d.n_q * hd];
        for ti in 0..t {
            kc.extend_from_slice(&ka[ti * kvd..(ti + 1) * kvd]);
            vc.extend_from_slice(&va[ti * kvd..(ti + 1) * kvd]);
            let len = kc.len() / kvd;
            for hq in 0..d.n_q {
                let kvh = hq / rep;
                let qh = &qa[ti * d.n_q * hd + hq * hd..ti * d.n_q * hd + (hq + 1) * hd];
                let mut sc: Vec<f32> = (0..len)
                    .map(|j| {
                        let kj = &kc[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                        qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in &mut sc {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for j in 0..len {
                    let vj = &vc[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                    for e in 0..hd {
                        ctx[ti * d.n_q * hd + hq * hd + e] += sc[j] / sum * vj[e];
                    }
                }
            }
        }
        o.matmul(&ctx, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs())))
    }

    const TOKS: [u32; 10] = [1, 5, 9, 3, 7, 2, 30, 11, 4, 4];

    #[test]
    fn loads_finite_and_deterministic() {
        for quant in [GgmlType::F32, GgmlType::Q8_0, GgmlType::BF16] {
            let path = build_synthetic_dory2_gguf_ex(&format!("det-{quant:?}"), quant);
            let m = Dory2Ref::load(&path).unwrap();
            assert_eq!(m.n_vocab(), 96);
            let a = m.forward(&mut m.new_state(4), &TOKS, 3);
            let b = m.forward(&mut m.new_state(4), &TOKS, 3);
            assert_eq!(a.len(), TOKS.len());
            assert!(a.iter().flatten().all(|v| v.is_finite()));
            assert_eq!(a, b);
            // Lazy (streamed) matrices give the same result as dense ones.
            let lazy = Dory2Ref::load_with(&path, 0).unwrap();
            let c = lazy.forward(&mut lazy.new_state(4), &TOKS, 3);
            for (x, y) in a.iter().zip(&c) {
                assert!(close(x, y, 1e-5), "{quant:?} lazy");
            }
            assert!(!close(&a[0], &a[5], 1e-3));
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }
    }

    #[test]
    fn last_loop_kv_shares_one_cache_and_changes_k_gt_1_only() {
        let pl = Dory2Ref::load(&build_synthetic_dory2_gguf_mode("kv-per", GgmlType::F32, false)).unwrap();
        let ll = Dory2Ref::load(&build_synthetic_dory2_gguf_mode("kv-last", GgmlType::F32, true)).unwrap();
        assert!(ll.dims().last_loop_kv && !pl.dims().last_loop_kv);
        let (mut sp, mut sl) = (pl.new_state(4), ll.new_state(4));
        let (a, b) = (pl.forward(&mut sp, &TOKS, 1), ll.forward(&mut sl, &TOKS, 1));
        assert_eq!(a, b, "K=1 is identical in both modes");
        // Prefill alone cannot tell the modes apart (loop L only ever reads its own writes); a decode step does:
        // per_loop reads the earlier tokens' loop-L entries, last_loop their final-loop entries.
        let (mut sp, mut sl) = (pl.new_state(4), ll.new_state(4));
        let (a, b) = (pl.forward(&mut sp, &TOKS, 4), ll.forward(&mut sl, &TOKS, 4));
        assert_eq!(a, b, "K=4 prefill is identical in both modes");
        let (a, b) = (pl.forward(&mut sp, &[17], 4), ll.forward(&mut sl, &[17], 4));
        let diff = a[0].iter().zip(&b[0]).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(diff > 1e-6, "K=4 decode differs between modes (max diff {diff})");
        let kv_len = |s: &Dory2State| {
            s.layers
                .iter()
                .flatten()
                .map(|l| if let Dory2LayerState::Attn { k, .. } = l { k.len() } else { 0 })
                .sum::<usize>()
        };
        assert_eq!(kv_len(&sl) * 2, kv_len(&sp), "shared cache: 3 of 6 attention caches (1 in + 1|4 rec + 1 out)");
    }

    #[test]
    fn incremental_matches_full() {
        let path = build_synthetic_dory2_gguf_ex("incr", GgmlType::F32);
        let m = Dory2Ref::load(&path).unwrap();
        for loops in 1..=4 {
            let all = m.forward(&mut m.new_state(4), &TOKS, loops);
            let mut s = m.new_state(4);
            let mut part = m.forward(&mut s, &TOKS[..4], loops);
            part.extend(m.forward(&mut s, &TOKS[4..5], loops));
            part.extend(m.forward(&mut s, &TOKS[5..], loops));
            let mut s2 = m.new_state(4);
            let mut stepped = Vec::new();
            for t in TOKS {
                stepped.extend(m.forward(&mut s2, &[t], loops));
            }
            assert_eq!(s.len, TOKS.len());
            for i in 0..TOKS.len() {
                assert!(close(&all[i], &part[i], 1e-4), "loops {loops} row {i}");
                assert!(close(&all[i], &stepped[i], 1e-4), "loops {loops} stepped row {i}");
            }
        }
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn state_clone_rollback() {
        let path = build_synthetic_dory2_gguf_ex("roll", GgmlType::F32);
        let m = Dory2Ref::load(&path).unwrap();
        let mut live = m.new_state(3);
        m.forward(&mut live, &TOKS[..6], 3);
        let snap = live.clone();
        let first = m.forward(&mut live, &TOKS[6..], 3);
        let _ = m.forward(&mut live, &[7, 7, 7], 3);
        let mut restored = snap;
        let again = m.forward(&mut restored, &TOKS[6..], 3);
        assert_eq!(first, again);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn loop_counts_differ() {
        let path = build_synthetic_dory2_gguf_ex("loops", GgmlType::F32);
        let m = Dory2Ref::load(&path).unwrap();
        let outs: Vec<_> = (1..=4).map(|k| m.forward(&mut m.new_state(4), &TOKS, k).pop().unwrap()).collect();
        for i in 0..4 {
            for j in i + 1..4 {
                assert!(!close(&outs[i], &outs[j], 1e-3), "loops {} vs {}", i + 1, j + 1);
            }
        }
        let t = m.loop_tables(3);
        assert_eq!(t.cond.len(), 4);
        assert_eq!(t.sublayer[0].iter().filter(|s| s.is_some()).count(), 7);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Explicit-matrix Householder form `S <- S (I - beta k k^T) + beta v k^T` in f64.
    #[test]
    fn gdp_step_matches_naive_matrices() {
        let d = Dory2Dims::tiny();
        let mut r = Rng(12345);
        let (vn, kn, m) = (d.v_dim, d.k_dim, d.householder);
        let a_neg: Vec<f32> = (0..d.v_heads).map(|i| -0.3 * (i as f32 + 1.0)).collect();
        let dt = r.vec(d.v_heads, 0.5);
        let mut st = r.vec(d.v_heads * vn * kn, 0.5);
        let st0 = st.clone();
        let conv = r.vec(d.conv_dim(), 2.0);
        let b = r.vec(m * d.v_heads, 2.0);
        let a = r.vec(d.v_heads, 2.0);
        let got = gdp_recurrent_step(&d, &a_neg, &dt, &mut st, &conv, &b, &a);
        let per = d.v_heads / d.k_heads;
        let (vd, kd) = (d.v_total(), d.k_total());
        let unit = |x: &[f32]| -> Vec<f64> {
            let n = (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
            x.iter().map(|v| *v as f64 / n).collect()
        };
        for hv in 0..d.v_heads {
            let g = hv / per;
            let sp = ((a[hv] + dt[hv]) as f64).exp().ln_1p();
            let decay = (a_neg[hv] as f64 * sp).exp();
            let mut s: Vec<Vec<f64>> =
                (0..vn).map(|e| (0..kn).map(|c| st0[hv * vn * kn + e * kn + c] as f64 * decay).collect()).collect();
            for step in 0..m {
                let k = unit(&conv[m * vd + step * kd + g * kn..m * vd + step * kd + (g + 1) * kn]);
                let beta = 1.0 / (1.0 + (-(b[step * d.v_heads + hv] as f64)).exp());
                let v = &conv[step * vd + hv * vn..step * vd + (hv + 1) * vn];
                // H = I - beta k k^T
                let h: Vec<Vec<f64>> =
                    (0..kn).map(|i| (0..kn).map(|j| (i == j) as u8 as f64 - beta * k[i] * k[j]).collect()).collect();
                s = (0..vn)
                    .map(|e| {
                        (0..kn)
                            .map(|j| (0..kn).map(|i| s[e][i] * h[i][j]).sum::<f64>() + beta * v[e] as f64 * k[j])
                            .collect()
                    })
                    .collect();
            }
            let q = unit(&conv[m * vd + m * kd + g * kn..m * vd + m * kd + (g + 1) * kn]);
            for e in 0..vn {
                let o: f64 = (0..kn).map(|j| s[e][j] * q[j]).sum::<f64>() * (kn as f64).powf(-0.5);
                assert!((o - got[hv * vn + e] as f64).abs() < 1e-4, "out hv {hv} e {e}: {o} vs {}", got[hv * vn + e]);
                for j in 0..kn {
                    assert!((s[e][j] - st[hv * vn * kn + e * kn + j] as f64).abs() < 1e-4, "state");
                }
            }
        }
    }
}
