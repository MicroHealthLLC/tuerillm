//! Test kit for NVIDIA Nemotron-H (`nemotron_h` / `nemotron_h_moe`, e.g. Nemotron-Cascade-3-30B-A3B):
//! a tiny synthetic GGUF writer in the real llama.cpp tensor layout and an independent, deliberately
//! naive f32 reference forward (a transcription of `modeling_nemotron_h.py`).
//!
//! ```text
//! x = embed[tok]
//! per layer:  x += mixer(rms(x, attn_norm))          (one block kind per layer)
//!   Mamba-2:  [z | xBC | dt] = W_in h
//!             xBC = silu(causal_conv1d(xBC, k=4, bias, per-sequence state of the last k-1 inputs))
//!             x, B, C = split(xBC) ; dt = softplus(dt + dt_bias)
//!             state[h,p,n] = state * exp(dt*A_h) + dt * x[h,p] * B[g,n] ; y[h,p] = sum_n state*C[g,n] + D_h x[h,p]
//!             y = group_rms(y * silu(z)) * ssm_norm ; out = W_out y
//!   Attention: GQA softmax, causal, NO positional encoding, no bias / qk-norm
//!   MoE:      sigmoid router, selection on score + bias, weights = score / sum * scale,
//!             expert = down(relu(up(x))^2), + shared expert (same shape, wider)
//! logits = W_out rms(x, output_norm)
//! ```
//!
//! Used by the `tllm-cuda` GPU parity tests (which skip without an NVIDIA driver).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use tllm_gguf::write::Builder;
use tllm_gguf::{GgmlType, Gguf, Value};

/// Dimensions of the synthetic model.
#[derive(Debug, Clone)]
pub struct NhDims {
    pub hidden: usize,
    /// One char per layer: `M` Mamba-2, `E` MoE, `*` attention.
    pub pattern: &'static str,
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state: usize,
    pub conv: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub attn_hd: usize,
    pub experts: usize,
    pub top_k: usize,
    pub ff: usize,
    pub shared_ff: usize,
    pub vocab: usize,
    pub eps: f32,
    pub scale: f32,
}

impl NhDims {
    pub fn tiny() -> Self {
        Self {
            hidden: 64,
            pattern: "MEM*EMEM",
            heads: 4,
            head_dim: 16,
            groups: 2,
            state: 16,
            conv: 4,
            n_q: 4,
            n_kv: 2,
            attn_hd: 16,
            experts: 8,
            top_k: 2,
            ff: 32,
            shared_ff: 48,
            vocab: 32,
            eps: 1e-5,
            scale: 2.5,
        }
    }
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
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

/// Weight matrix bytes: Q8_0 when requested and every row (length `n_in`) is a multiple of 32, else F32.
fn mat(v: &[f32], n_in: usize, quant: GgmlType) -> (GgmlType, Vec<u8>) {
    if quant == GgmlType::Q8_0 && n_in.is_multiple_of(32) {
        let mut o = Vec::new();
        crate::ops::quantize_q8_0(v, &mut o);
        (GgmlType::Q8_0, o)
    } else {
        (GgmlType::F32, f32b(v))
    }
}

/// Write a deterministic random-weight GGUF in the real `nemotron_h_moe` layout into `dir`.
/// `quant`: `F32` or `Q8_0` (applied to every weight matrix whose input width is a multiple of 32;
/// norms, biases, SSM parameters, the router and the shared-expert down projection stay F32).
pub fn write_nemotron_h_gguf(d: &NhDims, dir: &Path, quant: GgmlType) -> PathBuf {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (h, inner, cd) = (d.hidden, d.inner(), d.conv_dim());
    let a = "nemotron_h_moe";
    let u = |x: usize| Value::U32(x as u32);
    let arr = |v: Vec<u32>| Value::Array(v.into_iter().map(Value::U32).collect());
    let kinds: Vec<char> = d.pattern.chars().collect();
    let mut b = Builder::new()
        .kv("general.architecture", Value::String(a.into()))
        .kv("general.name", Value::String("nemotron-h-synthetic".into()))
        .kv(&format!("{a}.block_count"), u(kinds.len()))
        .kv(&format!("{a}.context_length"), u(4096))
        .kv(&format!("{a}.embedding_length"), u(h))
        .kv(&format!("{a}.vocab_size"), u(d.vocab))
        .kv(&format!("{a}.attention.head_count"), u(d.n_q))
        .kv(
            &format!("{a}.attention.head_count_kv"),
            arr(kinds.iter().map(|&c| if c == '*' { d.n_kv as u32 } else { 0 }).collect()),
        )
        .kv(&format!("{a}.attention.key_length"), u(d.attn_hd))
        .kv(&format!("{a}.attention.value_length"), u(d.attn_hd))
        .kv(
            &format!("{a}.feed_forward_length"),
            arr(kinds.iter().map(|&c| if c == 'E' { d.ff as u32 } else { 0 }).collect()),
        )
        .kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(d.eps))
        .kv(&format!("{a}.attention.layer_norm_epsilon"), Value::F32(d.eps))
        .kv(&format!("{a}.rope.freq_base"), Value::F32(10000.0))
        .kv(&format!("{a}.rope.dimension_count"), u(d.attn_hd))
        .kv(&format!("{a}.expert_count"), u(d.experts))
        .kv(&format!("{a}.expert_used_count"), u(d.top_k))
        .kv(&format!("{a}.expert_feed_forward_length"), u(d.ff))
        .kv(&format!("{a}.expert_shared_feed_forward_length"), u(d.shared_ff))
        .kv(&format!("{a}.expert_shared_count"), u(1))
        .kv(&format!("{a}.expert_weights_norm"), Value::Bool(true))
        .kv(&format!("{a}.expert_weights_scale"), Value::F32(d.scale))
        .kv(&format!("{a}.expert_group_count"), u(1))
        .kv(&format!("{a}.expert_group_used_count"), u(1))
        .kv(&format!("{a}.ssm.conv_kernel"), u(d.conv))
        .kv(&format!("{a}.ssm.state_size"), u(d.state))
        .kv(&format!("{a}.ssm.group_count"), u(d.groups))
        .kv(&format!("{a}.ssm.inner_size"), u(inner))
        .kv(&format!("{a}.ssm.time_step_rank"), u(d.heads));
    let w = |b: Builder, name: &str, n_in: usize, n_out: usize, n_exp: usize, r: &mut Rng, s: f32| -> Builder {
        let v = r.vec(n_in * n_out * n_exp.max(1), s);
        let (ty, bytes) = mat(&v, n_in, quant);
        let dims: Vec<u64> =
            if n_exp == 0 { vec![n_in as u64, n_out as u64] } else { vec![n_in as u64, n_out as u64, n_exp as u64] };
        b.tensor(name, &dims, ty, bytes)
    };
    let f = |b: Builder, name: &str, dims: &[u64], v: Vec<f32>| b.tensor(name, dims, GgmlType::F32, f32b(&v));
    b = w(b, "token_embd.weight", h, d.vocab, 0, &mut r, 0.5);
    b = f(b, "output_norm.weight", &[h as u64], r.norm(h));
    b = w(b, "output.weight", h, d.vocab, 0, &mut r, 0.3);
    for (i, &c) in kinds.iter().enumerate() {
        let p = format!("blk.{i}");
        b = f(b, &format!("{p}.attn_norm.weight"), &[h as u64], r.norm(h));
        match c {
            'M' => {
                let proj = inner + cd + d.heads;
                b = w(b, &format!("{p}.ssm_in.weight"), h, proj, 0, &mut r, 0.25);
                b = f(b, &format!("{p}.ssm_conv1d.weight"), &[d.conv as u64, cd as u64], r.vec(d.conv * cd, 0.5));
                b = f(b, &format!("{p}.ssm_conv1d.bias"), &[cd as u64], r.vec(cd, 0.1));
                b = f(b, &format!("{p}.ssm_dt.bias"), &[d.heads as u64], r.vec(d.heads, 0.7));
                // A = -exp(A_log), A_log = ln(1..=heads) in the HF init.
                let a_vals: Vec<f32> = (0..d.heads).map(|k| -(k as f32 + 1.0) * 0.3).collect();
                b = f(b, &format!("{p}.ssm_a"), &[1, d.heads as u64], a_vals);
                b = f(b, &format!("{p}.ssm_d"), &[1, d.heads as u64], r.norm(d.heads));
                b = f(b, &format!("{p}.ssm_norm.weight"), &[(inner / d.groups) as u64, d.groups as u64], r.norm(inner));
                b = w(b, &format!("{p}.ssm_out.weight"), inner, h, 0, &mut r, 0.25);
            }
            '*' => {
                let (qd, kd) = (d.n_q * d.attn_hd, d.n_kv * d.attn_hd);
                b = w(b, &format!("{p}.attn_q.weight"), h, qd, 0, &mut r, 0.3);
                b = w(b, &format!("{p}.attn_k.weight"), h, kd, 0, &mut r, 0.3);
                b = w(b, &format!("{p}.attn_v.weight"), h, kd, 0, &mut r, 0.3);
                b = w(b, &format!("{p}.attn_output.weight"), qd, h, 0, &mut r, 0.3);
            }
            _ => {
                b = f(b, &format!("{p}.ffn_gate_inp.weight"), &[h as u64, d.experts as u64], r.vec(h * d.experts, 0.5));
                b = f(b, &format!("{p}.exp_probs_b.bias"), &[d.experts as u64], r.vec(d.experts, 0.3));
                b = w(b, &format!("{p}.ffn_up_exps.weight"), h, d.ff, d.experts, &mut r, 0.3);
                b = w(b, &format!("{p}.ffn_down_exps.weight"), d.ff, h, d.experts, &mut r, 0.3);
                b = w(b, &format!("{p}.ffn_up_shexp.weight"), h, d.shared_ff, 0, &mut r, 0.3);
                b = w(b, &format!("{p}.ffn_down_shexp.weight"), d.shared_ff, h, 0, &mut r, 0.3);
            }
        }
    }
    std::fs::create_dir_all(dir).expect("create synthetic gguf dir");
    let path = dir.join("nemotron-h-synthetic.gguf");
    std::fs::write(&path, b.build()).expect("write synthetic gguf");
    path
}

/// Tiny random-weight `nemotron_h_moe` GGUF (see [`NhDims::tiny`], Q8_0 weight matrices where the
/// row width allows) in a fresh temp directory; the caller may remove `path.parent()`.
pub fn build_synthetic_nemotron_h_gguf(tag: &str) -> PathBuf {
    build_synthetic_nemotron_h_gguf_ex(tag, GgmlType::Q8_0)
}

/// Like [`build_synthetic_nemotron_h_gguf`] with an explicit weight type (`F32` or `Q8_0`).
pub fn build_synthetic_nemotron_h_gguf_ex(tag: &str, quant: GgmlType) -> PathBuf {
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-nh-{tag}-{}", std::process::id()));
    write_nemotron_h_gguf(&NhDims::tiny(), &dir, quant)
}

// ---------------------------------------------------------------------------------------------
// Reference forward
// ---------------------------------------------------------------------------------------------

struct Mat {
    n_in: usize,
    n_out: usize,
    w: Vec<f32>, // [n_out][n_in]
}

impl Mat {
    fn mv(&self, x: &[f32]) -> Vec<f32> {
        (0..self.n_out)
            .map(|o| self.w[o * self.n_in..(o + 1) * self.n_in].iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

enum Block {
    Mamba {
        inp: Mat,
        conv_w: Vec<f32>, // [conv_dim][k]
        conv_b: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        d: Vec<f32>,
        norm: Vec<f32>, // [inner]
        out: Mat,
    },
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
    },
    Moe {
        router: Mat,
        bias: Vec<f32>,
        up: Vec<Mat>,
        down: Vec<Mat>,
        sh_up: Mat,
        sh_down: Mat,
    },
}

struct RefLayer {
    norm: Vec<f32>,
    block: Block,
}

/// Naive f32 Nemotron-H.
pub struct NemotronHRef {
    d: NhDims,
    embd: Vec<f32>,
    out_norm: Vec<f32>,
    head: Mat,
    layers: Vec<RefLayer>,
}

/// Per-sequence recurrent + KV state. `Clone` = snapshot for speculative rollback.
#[derive(Clone, Debug)]
pub struct NhState {
    /// Per layer: last `k-1` conv inputs, `[conv_dim][k-1]` (empty for non-Mamba layers).
    conv: Vec<Vec<f32>>,
    /// Per layer: SSM state `[heads][head_dim][state]` (empty for non-Mamba layers).
    ssm: Vec<Vec<f32>>,
    /// Per layer: K and V rows `[len][n_kv*hd]` (empty for non-attention layers).
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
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
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn load_mat(g: &Gguf, name: &str) -> Result<Mat> {
    let t = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let n_in = t.dims[0] as usize;
    let rows: usize = t.dims[1..].iter().map(|&x| x as usize).product();
    let raw = g.tensor_bytes(t)?;
    let rb = t.ty.bytes_for(n_in as u64);
    let mut w = vec![0.0f32; n_in * rows];
    for r in 0..rows {
        crate::ops::dequant_gguf_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut w[r * n_in..(r + 1) * n_in])?;
    }
    Ok(Mat { n_in, n_out: rows, w })
}
fn load_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    Ok(load_mat(g, name)?.w)
}

impl NemotronHRef {
    pub fn load(path: &Path) -> Result<Self> {
        let g = Gguf::open(path)?;
        if g.architecture() != Some("nemotron_h_moe") && g.architecture() != Some("nemotron_h") {
            bail!("not a nemotron_h GGUF: {:?}", g.architecture());
        }
        let a = g.architecture().unwrap().to_string();
        let u = |k: &str| g.get(&format!("{a}.{k}")).and_then(Value::as_u64).with_context(|| format!("missing {k}"));
        let fl = |k: &str| g.get(&format!("{a}.{k}")).and_then(Value::as_f64);
        let n_layers = u("block_count")? as usize;
        let kv_arr: Vec<u64> = match g.get(&format!("{a}.attention.head_count_kv")) {
            Some(Value::Array(v)) => v.iter().map(|x| x.as_u64().unwrap_or(0)).collect(),
            _ => vec![0; n_layers],
        };
        let ff_arr: Vec<u64> = match g.get(&format!("{a}.feed_forward_length")) {
            Some(Value::Array(v)) => v.iter().map(|x| x.as_u64().unwrap_or(0)).collect(),
            _ => vec![0; n_layers],
        };
        let kinds: String = (0..n_layers)
            .map(|i| {
                if kv_arr[i] > 0 {
                    '*'
                } else if ff_arr[i] > 0 {
                    'E'
                } else {
                    'M'
                }
            })
            .collect();
        let d = NhDims {
            hidden: u("embedding_length")? as usize,
            pattern: Box::leak(kinds.clone().into_boxed_str()),
            heads: u("ssm.time_step_rank")? as usize,
            head_dim: (u("ssm.inner_size")? / u("ssm.time_step_rank")?) as usize,
            groups: u("ssm.group_count")? as usize,
            state: u("ssm.state_size")? as usize,
            conv: u("ssm.conv_kernel")? as usize,
            n_q: u("attention.head_count")? as usize,
            n_kv: kv_arr.iter().copied().find(|&x| x > 0).unwrap_or(0) as usize,
            attn_hd: u("attention.key_length").unwrap_or(0) as usize,
            experts: u("expert_count")? as usize,
            top_k: u("expert_used_count")? as usize,
            ff: u("expert_feed_forward_length")? as usize,
            shared_ff: u("expert_shared_feed_forward_length")? as usize,
            vocab: u("vocab_size")? as usize,
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            scale: fl("expert_weights_scale").unwrap_or(1.0) as f32,
        };
        let embd = load_mat(&g, "token_embd.weight")?.w;
        let head = load_mat(&g, "output.weight")?;
        let out_norm = load_vec(&g, "output_norm.weight")?;
        let mut layers = Vec::new();
        for (i, c) in kinds.chars().enumerate() {
            let p = format!("blk.{i}");
            let m = |s: &str| load_mat(&g, &format!("{p}.{s}"));
            let v = |s: &str| load_vec(&g, &format!("{p}.{s}"));
            let block = match c {
                'M' => Block::Mamba {
                    inp: m("ssm_in.weight")?,
                    conv_w: v("ssm_conv1d.weight")?,
                    conv_b: v("ssm_conv1d.bias")?,
                    dt_bias: v("ssm_dt.bias")?,
                    a: v("ssm_a")?,
                    d: v("ssm_d")?,
                    norm: v("ssm_norm.weight")?,
                    out: m("ssm_out.weight")?,
                },
                '*' => Block::Attn {
                    q: m("attn_q.weight")?,
                    k: m("attn_k.weight")?,
                    v: m("attn_v.weight")?,
                    o: m("attn_output.weight")?,
                },
                _ => {
                    let split = |name: &str| -> Result<Vec<Mat>> {
                        let t = m(name)?; // n_out = ff * experts rows
                        let per = t.n_out / d.experts;
                        Ok((0..d.experts)
                            .map(|e| Mat {
                                n_in: t.n_in,
                                n_out: per,
                                w: t.w[e * per * t.n_in..(e + 1) * per * t.n_in].to_vec(),
                            })
                            .collect())
                    };
                    Block::Moe {
                        router: m("ffn_gate_inp.weight")?,
                        bias: v("exp_probs_b.bias")?,
                        up: split("ffn_up_exps.weight")?,
                        down: split("ffn_down_exps.weight")?,
                        sh_up: m("ffn_up_shexp.weight")?,
                        sh_down: m("ffn_down_shexp.weight")?,
                    }
                }
            };
            layers.push(RefLayer { norm: v("attn_norm.weight")?, block });
        }
        Ok(Self { d, embd, out_norm, head, layers })
    }

    pub fn n_vocab(&self) -> usize {
        self.d.vocab
    }

    pub fn new_state(&self) -> NhState {
        let d = &self.d;
        let n = self.layers.len();
        let mut st =
            NhState { conv: vec![vec![]; n], ssm: vec![vec![]; n], k: vec![vec![]; n], v: vec![vec![]; n], len: 0 };
        for (i, l) in self.layers.iter().enumerate() {
            if matches!(l.block, Block::Mamba { .. }) {
                st.conv[i] = vec![0.0; d.conv_dim() * (d.conv - 1)];
                st.ssm[i] = vec![0.0; d.heads * d.head_dim * d.state];
            }
        }
        st
    }

    /// Logits of every row of `tokens`, continuing from (and updating) `st`.
    pub fn forward(&self, st: &mut NhState, tokens: &[u32]) -> Vec<Vec<f32>> {
        let d = &self.d;
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let mut x = self.embd[tok as usize * d.hidden..(tok as usize + 1) * d.hidden].to_vec();
            for (li, l) in self.layers.iter().enumerate() {
                let hn = rms(&x, &l.norm, d.eps);
                let y = match &l.block {
                    Block::Mamba { .. } => self.mamba(li, &l.block, st, &hn),
                    Block::Attn { .. } => self.attn(li, &l.block, st, &hn),
                    Block::Moe { .. } => self.moe(&l.block, &hn),
                };
                for (a, b) in x.iter_mut().zip(&y) {
                    *a += b;
                }
            }
            st.len += 1;
            let xn = rms(&x, &self.out_norm, d.eps);
            out.push(self.head.mv(&xn));
        }
        out
    }

    fn mamba(&self, li: usize, blk: &Block, st: &mut NhState, h: &[f32]) -> Vec<f32> {
        let Block::Mamba { inp, conv_w, conv_b, dt_bias, a, d: dd, norm, out } = blk else { unreachable!() };
        let d = &self.d;
        let (inner, cd, k) = (d.inner(), d.conv_dim(), d.conv);
        let proj = inp.mv(h);
        let z = &proj[..inner];
        let xbc = &proj[inner..inner + cd];
        let dt_raw = &proj[inner + cd..];
        // Causal depthwise conv over [state (k-1 inputs), current input].
        let cs = &mut st.conv[li];
        let mut conv = vec![0.0f32; cd];
        for c in 0..cd {
            let mut acc = conv_b[c];
            for j in 0..k {
                let xv = if j + 1 < k { cs[c * (k - 1) + j] } else { xbc[c] };
                acc += conv_w[c * k + j] * xv;
            }
            conv[c] = silu(acc);
            for j in 0..k - 2 {
                cs[c * (k - 1) + j] = cs[c * (k - 1) + j + 1];
            }
            cs[c * (k - 1) + k - 2] = xbc[c];
        }
        let (x, rest) = conv.split_at(inner);
        let (bm, cm) = rest.split_at(d.groups * d.state);
        let ss = &mut st.ssm[li];
        let mut y = vec![0.0f32; inner];
        for hh in 0..d.heads {
            let g = hh / (d.heads / d.groups);
            let dt = softplus(dt_raw[hh] + dt_bias[hh]);
            let da = (dt * a[hh]).exp();
            for p in 0..d.head_dim {
                let xv = x[hh * d.head_dim + p];
                let mut acc = 0.0f32;
                for n in 0..d.state {
                    let s = &mut ss[(hh * d.head_dim + p) * d.state + n];
                    *s = *s * da + dt * xv * bm[g * d.state + n];
                    acc += *s * cm[g * d.state + n];
                }
                y[hh * d.head_dim + p] = acc + dd[hh] * xv;
            }
        }
        // Gate first, then group RMSNorm (norm_before_gate = False).
        let gated: Vec<f32> = y.iter().zip(z).map(|(y, z)| y * silu(*z)).collect();
        let gs = inner / d.groups;
        let mut normed = Vec::with_capacity(inner);
        for g in 0..d.groups {
            normed.extend(rms(&gated[g * gs..(g + 1) * gs], &norm[g * gs..(g + 1) * gs], d.eps));
        }
        out.mv(&normed)
    }

    fn attn(&self, li: usize, blk: &Block, st: &mut NhState, h: &[f32]) -> Vec<f32> {
        let Block::Attn { q, k, v, o } = blk else { unreachable!() };
        let d = &self.d;
        let (hd, kvd) = (d.attn_hd, d.n_kv * d.attn_hd);
        let qv = q.mv(h);
        st.k[li].extend(k.mv(h));
        st.v[li].extend(v.mv(h));
        let t = st.k[li].len() / kvd;
        let rep = d.n_q / d.n_kv;
        let mut ctx = vec![0.0f32; d.n_q * hd];
        for hq in 0..d.n_q {
            let kvh = hq / rep;
            let qh = &qv[hq * hd..(hq + 1) * hd];
            let mut sc: Vec<f32> = (0..t)
                .map(|j| {
                    let kj = &st.k[li][j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                    qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                })
                .collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in &mut sc {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for j in 0..t {
                let vj = &st.v[li][j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                for e in 0..hd {
                    ctx[hq * hd + e] += sc[j] / sum * vj[e];
                }
            }
        }
        o.mv(&ctx)
    }

    fn moe(&self, blk: &Block, h: &[f32]) -> Vec<f32> {
        let Block::Moe { router, bias, up, down, sh_up, sh_down } = blk else { unreachable!() };
        let d = &self.d;
        let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
        let scores: Vec<f32> = router.mv(h).into_iter().map(sig).collect();
        let mut order: Vec<usize> = (0..d.experts).collect();
        order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])).then(a.cmp(&b)));
        let sel = &order[..d.top_k];
        let sum: f32 = sel.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
        let relu2 = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x.max(0.0) * x.max(0.0)).collect() };
        let mut y = vec![0.0f32; d.hidden];
        for &e in sel {
            let w = scores[e] / sum * d.scale;
            let ex = down[e].mv(&relu2(up[e].mv(h)));
            for (a, b) in y.iter_mut().zip(&ex) {
                *a += w * b;
            }
        }
        let sh = sh_down.mv(&relu2(sh_up.mv(h)));
        for (a, b) in y.iter_mut().zip(&sh) {
            *a += b;
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs())))
    }

    #[test]
    fn synthetic_gguf_spec_matches_layout() {
        let path = build_synthetic_nemotron_h_gguf("spec");
        let g = Gguf::open(&path).unwrap();
        let spec = crate::arch::ModelSpec::from_gguf(&g).unwrap();
        assert_eq!(spec.arch, crate::arch::Arch::NemotronH);
        assert_eq!(spec.layers.len(), 8);
        assert_eq!(spec.n_attention_layers(), 1);
        assert_eq!(spec.layers.iter().filter(|l| l.ffn == crate::arch::Ffn::Moe).count(), 3);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn full_sequence_equals_token_by_token_and_snapshot_restores() {
        for quant in [GgmlType::F32, GgmlType::Q8_0] {
            let path = build_synthetic_nemotron_h_gguf_ex(&format!("ref-{quant:?}"), quant);
            let m = NemotronHRef::load(&path).unwrap();
            let toks: Vec<u32> = vec![1, 5, 9, 3, 7, 2, 30, 11, 4, 4];
            let mut s1 = m.new_state();
            let all = m.forward(&mut s1, &toks);
            assert_eq!(all.len(), toks.len());
            assert!(all.iter().flatten().all(|v| v.is_finite()));
            // Chunked (4 + 3 + 3) matches one-token-at-a-time.
            let mut s2 = m.new_state();
            let mut stepped = Vec::new();
            for t in &toks {
                stepped.extend(m.forward(&mut s2, &[*t]));
            }
            let mut s3 = m.new_state();
            let mut chunked = Vec::new();
            for c in toks.chunks(4) {
                chunked.extend(m.forward(&mut s3, c));
            }
            for i in 0..toks.len() {
                assert!(close(&all[i], &stepped[i], 1e-5), "{quant:?} row {i}");
                assert!(close(&all[i], &chunked[i], 1e-5), "{quant:?} chunk row {i}");
            }
            // Rows differ (the model is not degenerate) and the SSM state matters.
            assert!(!close(&all[0], &all[5], 1e-3));
            // Snapshot, run a rejected draft, restore, continue == never having run the draft.
            let mut live = m.new_state();
            m.forward(&mut live, &toks[..6]);
            let snap = live.clone();
            let _ = m.forward(&mut live, &[7, 7, 7]);
            assert_eq!(live.len, 9);
            let mut restored = snap;
            let a = m.forward(&mut restored, &toks[6..]);
            for (i, row) in a.iter().enumerate() {
                assert!(close(row, &all[6 + i], 1e-5), "{quant:?} restore row {i}");
            }
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }
    }
}
