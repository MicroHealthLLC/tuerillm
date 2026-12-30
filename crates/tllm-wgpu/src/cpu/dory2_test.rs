//! Synthetic Dory2.0 GGUF builder, a literal llama.cpp-graph reference (`src/models/dory2.cpp`) and CPU tests
//! (the GPU parity tests live in `backend.rs`).

use super::*;
use tllm_gguf::write::Builder;
use tllm_gguf::Value;

pub(crate) const HIDDEN: usize = 64;
pub(crate) const VOCAB: usize = 24;
const N_COND: usize = 32;
const RANK: usize = 64;
const NK: usize = 2;
const NV: usize = 4;
const DK: usize = 16;
const DV: usize = 32;
const M: usize = 3;
const FF: usize = 128;
const N_Q: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
pub(crate) const PATTERN: &str = "M-*M*-M-*";
const N_IN: usize = 3;
const N_REC: usize = 3;
const N_OUT: usize = 3;
pub(crate) const N_LOOPS: usize = 4;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect()
}

/// Deterministic NVFP4 blocks (4 UE4M3 sub-block scales + 32 nibble bytes per 64 weights).
fn nvfp4_bytes(n_in: usize, n_out: usize, seed: usize) -> Vec<u8> {
    let nb = (n_in / 64) * n_out;
    let mut out = vec![0u8; nb * 36];
    for b in 0..nb {
        for s in 0..4 {
            out[b * 36 + s] = 0x20 + ((b + s + seed) % 8) as u8;
        }
        for j in 0..32 {
            out[b * 36 + 4 + j] = ((b * 29 + j * 17 + seed * 11) & 0xff) as u8;
        }
    }
    out
}

/// Synthetic `dory2` GGUF: 9 physical layers (`M-*` input, `M*-` recurrent, `M-*` output... see [`PATTERN`]), 3 loops.
/// With `quant`, the big projections are NVFP4 (with a per-tensor `.scale`, as in the NVIDIA GGUF) on even layers and
/// BF16 on odd ones, and the conditioning heads are BF16 -- the mixed layout of the real NVFP4 file.
/// `last_loop` selects `recurrent_kv_cache_mode`.
pub(crate) fn build_synthetic_dory2_gguf(tag: &str, quant: bool, last_loop: bool) -> std::path::PathBuf {
    let pat = |len: usize, seed: f32| -> Vec<f32> {
        (0..len).map(|i| (((i as f32 + seed) * 0.37).cos()) * 0.12 + 0.02 * ((i as f32 * seed).sin())).collect()
    };
    let mut b = Builder::new()
        .kv("general.architecture", Value::String("dory2".into()))
        .kv("dory2.block_count", Value::U32(PATTERN.len() as u32))
        .kv("dory2.embedding_length", Value::U32(HIDDEN as u32))
        .kv("dory2.feed_forward_length", Value::U32(FF as u32))
        .kv("dory2.attention.head_count", Value::U32(N_Q as u32))
        .kv("dory2.attention.head_count_kv", Value::U32(N_KV as u32))
        .kv("dory2.attention.key_length", Value::U32(HD as u32))
        .kv("dory2.attention.value_length", Value::U32(HD as u32))
        .kv("dory2.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
        .kv("dory2.context_length", Value::U32(256))
        .kv("dory2.vocab_size", Value::U32(VOCAB as u32))
        .kv("dory2.input_layer_count", Value::U32(N_IN as u32))
        .kv("dory2.recurrent_layer_count", Value::U32(N_REC as u32))
        .kv("dory2.output_layer_count", Value::U32(N_OUT as u32))
        .kv("dory2.num_loops", Value::U32(N_LOOPS as u32))
        .kv("dory2.layer_pattern", Value::String(PATTERN.into()))
        .kv("dory2.recurrent_kv_cache_mode", Value::String(if last_loop { "last_loop" } else { "per_loop" }.into()))
        .kv("dory2.loop_conditioning.hidden_size", Value::U32(N_COND as u32))
        .kv("dory2.loop_conditioning.max_loops", Value::U32(4))
        .kv("dory2.loop_adapter_rank", Value::U32(RANK as u32))
        .kv("dory2.loop_input_mixing", Value::Bool(true))
        .kv("dory2.ssm.conv_kernel", Value::U32(4))
        .kv("dory2.ssm.inner_size", Value::U32((NV * DV) as u32))
        .kv("dory2.ssm.state_size", Value::U32(DK as u32))
        .kv("dory2.ssm.time_step_rank", Value::U32(NV as u32))
        .kv("dory2.ssm.group_count", Value::U32(NK as u32))
        .kv("dory2.ssm.householder_count", Value::U32(M as u32));
    let mut seed = 1.0f32;
    // A big projection: F32, or (quant) NVFP4 + `.scale` / BF16 depending on the layer parity.
    let mut w = |b: Builder, name: &str, dims: &[u64], layer: usize| -> Builder {
        seed += 1.0;
        let n: usize = dims.iter().map(|&d| d as usize).product();
        if !quant {
            return b.tensor(name, dims, GgmlType::F32, f32_bytes(&pat(n, seed)));
        }
        if layer.is_multiple_of(2) && dims[0].is_multiple_of(64) {
            let base = name.strip_suffix(".weight").unwrap();
            b.tensor(name, dims, GgmlType::NVFP4, nvfp4_bytes(dims[0] as usize, dims[1] as usize, seed as usize))
                .tensor(&format!("{base}.scale"), &[1], GgmlType::F32, f32_bytes(&[0.6 + 0.15 * (seed % 5.0)]))
        } else {
            b.tensor(name, dims, GgmlType::BF16, bf16_bytes(&pat(n, seed)))
        }
    };
    let lin = |b: Builder, base: &str, n_in: usize, n_out: usize, seed: f32, quant: bool| -> Builder {
        let wt = pat(n_in * n_out, seed);
        let b = if quant {
            b.tensor(&format!("{base}.weight"), &[n_in as u64, n_out as u64], GgmlType::BF16, bf16_bytes(&wt))
        } else {
            b.tensor(&format!("{base}.weight"), &[n_in as u64, n_out as u64], GgmlType::F32, f32_bytes(&wt))
        };
        b.tensor(&format!("{base}.bias"), &[n_out as u64], GgmlType::F32, f32_bytes(&pat(n_out, seed + 0.5)))
    };
    b = b.tensor(
        "token_embd.weight",
        &[HIDDEN as u64, VOCAB as u64],
        GgmlType::F32,
        f32_bytes(&pat(HIDDEN * VOCAB, 3.0)),
    );
    b = lin(b, "loop_cond_up", 2 * N_COND, N_COND, 11.0, quant);
    b = lin(b, "loop_cond_down", N_COND, N_COND, 12.0, quant);
    b = lin(b, "loop_entry_gamma", N_COND, HIDDEN, 13.0, quant);
    b = lin(b, "loop_entry_beta", N_COND, HIDDEN, 14.0, quant);
    b = lin(b, "loop_exit_gate", N_COND, HIDDEN, 15.0, quant);
    b = lin(b, "loop_input_mix", N_COND, HIDDEN, 16.0, quant);
    b = lin(b, "state_update", HIDDEN, HIDDEN, 17.0, quant);
    b = b.tensor("loop_entry_norm.weight", &[HIDDEN as u64], GgmlType::F32, f32_bytes(&vec![1.0; HIDDEN])).tensor(
        "state_alpha.weight",
        &[HIDDEN as u64],
        GgmlType::F32,
        f32_bytes(&pat(HIDDEN, 18.0)),
    );
    for (p, kind) in PATTERN.chars().enumerate() {
        let n = format!("blk.{p}");
        let (h, hv) = (HIDDEN as u64, (NV * DV) as u64);
        b = b.tensor(
            &format!("{n}.attn_norm.weight"),
            &[h],
            GgmlType::F32,
            f32_bytes(&pat(HIDDEN, 30.0 + p as f32).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
        );
        match kind {
            'M' => {
                b = w(b, &format!("{n}.attn_q.weight"), &[h, (NK * DK) as u64], p);
                b = w(b, &format!("{n}.attn_k.weight"), &[h, (M * NK * DK) as u64], p);
                b = w(b, &format!("{n}.attn_v.weight"), &[h, M as u64 * hv], p);
                b = w(b, &format!("{n}.attn_gate.weight"), &[h, hv], p);
                b = w(b, &format!("{n}.ssm_alpha.weight"), &[h, NV as u64], p);
                b = w(b, &format!("{n}.ssm_beta.weight"), &[h, (M * NV) as u64], p);
                b = w(b, &format!("{n}.ssm_out.weight"), &[hv, h], p + 1);
                let conv_dim = M * NV * DV + (M + 1) * NK * DK;
                b = b
                    .tensor(
                        &format!("{n}.ssm_a"),
                        &[NV as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..NV).map(|i| -(0.3 + 0.25 * i as f32)).collect::<Vec<_>>()),
                    )
                    .tensor(
                        &format!("{n}.ssm_dt.bias"),
                        &[NV as u64],
                        GgmlType::F32,
                        f32_bytes(&(0..NV).map(|i| -0.5 + 0.2 * i as f32).collect::<Vec<_>>()),
                    )
                    .tensor(
                        &format!("{n}.ssm_conv1d.weight"),
                        &[4, conv_dim as u64],
                        GgmlType::F32,
                        f32_bytes(&pat(4 * conv_dim, 40.0 + p as f32)),
                    )
                    .tensor(
                        &format!("{n}.ssm_norm.weight"),
                        &[hv],
                        GgmlType::F32,
                        f32_bytes(&pat(hv as usize, 50.0 + p as f32).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
                    );
            }
            '*' => {
                b = w(b, &format!("{n}.attn_q.weight"), &[h, (N_Q * HD) as u64], p);
                b = w(b, &format!("{n}.attn_k.weight"), &[h, (N_KV * HD) as u64], p);
                b = w(b, &format!("{n}.attn_v.weight"), &[h, (N_KV * HD) as u64], p);
                b = w(b, &format!("{n}.attn_output.weight"), &[(N_Q * HD) as u64, h], p + 1);
            }
            _ => {
                b = w(b, &format!("{n}.ffn_up.weight"), &[h, FF as u64], p);
                b = w(b, &format!("{n}.ffn_down.weight"), &[FF as u64, h], p + 1);
            }
        }
        if p >= N_IN {
            let s = 60.0 + 7.0 * p as f32;
            b = lin(b, &format!("{n}.loop_gamma"), N_COND, HIDDEN, s, quant);
            b = lin(b, &format!("{n}.loop_beta"), N_COND, HIDDEN, s + 1.0, quant);
            b = lin(b, &format!("{n}.loop_gate"), N_COND, HIDDEN, s + 2.0, quant);
            b = lin(b, &format!("{n}.loop_adapter_gate"), N_COND, RANK, s + 3.0, quant);
            b = w(b, &format!("{n}.loop_adapter_up.weight"), &[RANK as u64, h], p);
            b = w(b, &format!("{n}.loop_adapter_down.weight"), &[h, RANK as u64], p);
        }
    }
    b = b.tensor("output_norm.weight", &[HIDDEN as u64], GgmlType::F32, f32_bytes(&vec![1.0; HIDDEN]));
    b = b.tensor("output.weight", &[HIDDEN as u64, VOCAB as u64], GgmlType::F32, f32_bytes(&pat(HIDDEN * VOCAB, 99.0)));
    // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
    let dir = std::env::temp_dir().join(format!("tllm-wgpu-dory2-{tag}-{}", crate::test_uid()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("dory2.gguf");
    std::fs::write(&path, b.build()).unwrap();
    path
}

pub(crate) fn item(seq: u64, tokens: Vec<u32>, start_pos: usize) -> ForwardItem {
    ForwardItem { seq, tokens, start_pos, block_table: vec![0], need_logits: true, embed_overrides: vec![] }
}

// ---------------------------------------------------------------------------------------------------------------
// Literal transcription of llama.cpp's `dory2.cpp` graph (ggml op by op, f32), independent of the backend code:
// the Householder steps are expanded into a `m * n_tokens` sequence exactly as `build_gdp` does.
// ---------------------------------------------------------------------------------------------------------------

struct Ref {
    g: Gguf,
    k_loops: usize,
    last_loop: bool,
}

type Mat = Vec<f32>;

impl Ref {
    fn t(&self, name: &str) -> Vec<f32> {
        load_f32_vec(&self.g, name).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
    /// ggml `mul_mat(W[n_in, n_out], x[n_in, rows])`, times the optional `.scale`.
    fn mm(&self, name: &str, x: &[f32], rows: usize) -> Mat {
        let t = self.g.tensor(name).unwrap();
        let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = self.t(name);
        let sc = name
            .strip_suffix(".weight")
            .and_then(|b| self.g.tensor(&format!("{b}.scale")).ok())
            .map_or(1.0, |_| self.t(&format!("{}.scale", name.strip_suffix(".weight").unwrap()))[0]);
        let mut out = vec![0.0; rows * n_out];
        for r in 0..rows {
            for o in 0..n_out {
                let mut a = 0.0f32;
                for i in 0..n_in {
                    a += w[o * n_in + i] * x[r * n_in + i];
                }
                out[r * n_out + o] = a * sc;
            }
        }
        out
    }
    fn lin(&self, base: &str, x: &[f32], rows: usize) -> Mat {
        let mut y = self.mm(&format!("{base}.weight"), x, rows);
        let b = self.t(&format!("{base}.bias"));
        let n = b.len();
        for r in 0..rows {
            for i in 0..n {
                y[r * n + i] += b[i];
            }
        }
        y
    }
    fn rms(&self, x: &[f32], w: &[f32], rows: usize) -> Mat {
        let d = w.len();
        let mut o = vec![0.0; x.len()];
        for r in 0..rows {
            let s: f32 = x[r * d..(r + 1) * d].iter().map(|v| v * v).sum::<f32>() / d as f32;
            let k = 1.0 / (s + 1e-5).sqrt();
            for i in 0..d {
                o[r * d + i] = x[r * d + i] * k * w[i];
            }
        }
        o
    }

    fn condition(&self, progress: f32, budget: f32) -> Vec<f32> {
        let half = N_COND / 2;
        let freq: Vec<f32> = (0..half).map(|i| (i as f32 * (-(100.0f32.ln()) / half as f32)).exp()).collect();
        let embed = |v: f32| -> Vec<f32> {
            let a: Vec<f32> = freq.iter().map(|f| f * 100.0 * v).collect();
            a.iter().map(|x| x.cos()).chain(a.iter().map(|x| x.sin())).collect()
        };
        let mut e = embed(progress);
        e.extend(embed(budget));
        let c = self.lin("loop_cond_up", &e, 1);
        let c: Vec<f32> = c.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        self.lin("loop_cond_down", &c, 1)
    }

    /// State carried across tokens: per virtual layer KV (attention) or (conv, delta state) (GDP).
    fn run(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let n_virtual = N_IN + N_REC * N_LOOPS + N_OUT;
        let phys = |v: usize| -> usize {
            if v < N_IN {
                v
            } else if v < N_IN + N_REC * N_LOOPS {
                N_IN + (v - N_IN) % N_REC
            } else {
                N_IN + N_REC + v - N_IN - N_REC * N_LOOPS
            }
        };
        let pat: Vec<char> = PATTERN.chars().collect();
        let cache_of = |v: usize| -> usize {
            if self.last_loop && (N_IN..N_IN + N_REC * N_LOOPS).contains(&v) && pat[phys(v)] == '*' {
                v - ((v - N_IN) / N_REC) * N_REC
            } else {
                v
            }
        };
        let conv_dim = M * NV * DV + (M + 1) * NK * DK;
        let mut kv: Vec<(Vec<f32>, Vec<f32>)> = vec![(vec![], vec![]); n_virtual];
        let mut conv: Vec<Vec<f32>> = vec![vec![0.0; 3 * conv_dim]; n_virtual];
        let mut sm: Vec<Vec<f32>> = vec![vec![0.0; NV * DK * DV]; n_virtual];
        let budget = self.k_loops.min(4) as f32 / 4.0;
        let conds: Vec<Vec<f32>> =
            (0..self.k_loops).map(|k| self.condition((k + 1) as f32 / self.k_loops as f32, budget)).collect();
        let alpha: Vec<f32> =
            self.t("state_alpha.weight").iter().map(|&v| if v > 20.0 { v } else { (1.0 + v.exp()).ln() }).collect();
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let silu = |v: f32| v * sig(v);
        let mut outs = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let emb = self.t("token_embd.weight");
            let mut cur: Vec<f32> = emb[tok as usize * HIDDEN..(tok as usize + 1) * HIDDEN].to_vec();
            let mut layer = |v: usize, cur: &mut Vec<f32>, cond: Option<&Vec<f32>>| {
                let p = phys(v);
                let n = format!("blk.{p}");
                let residual = cur.clone();
                let mut x = self.rms(cur, &self.t(&format!("{n}.attn_norm.weight")), 1);
                let mut gate: Option<Vec<f32>> = None;
                if let Some(c) = cond {
                    let scale: Vec<f32> = self.lin(&format!("{n}.loop_gamma"), c, 1).iter().map(|v| v + 1.0).collect();
                    let shift = self.lin(&format!("{n}.loop_beta"), c, 1);
                    x = (0..HIDDEN).map(|i| x[i] * scale[i] + shift[i]).collect();
                    gate = Some(self.lin(&format!("{n}.loop_gate"), c, 1).iter().map(|v| v + 1.0).collect());
                    let mut ad = self.mm(&format!("{n}.loop_adapter_down.weight"), &x, 1);
                    let ag = self.lin(&format!("{n}.loop_adapter_gate"), c, 1);
                    ad.iter_mut().zip(&ag).for_each(|(a, g)| *a *= g);
                    let up = self.mm(&format!("{n}.loop_adapter_up.weight"), &ad, 1);
                    x.iter_mut().zip(&up).for_each(|(a, b)| *a += b);
                }
                let mut o = match pat[p] {
                    '-' => {
                        let u = self.mm(&format!("{n}.ffn_up.weight"), &x, 1);
                        let u: Vec<f32> = u.iter().map(|&v| v.max(0.0).powi(2)).collect();
                        self.mm(&format!("{n}.ffn_down.weight"), &u, 1)
                    }
                    '*' => {
                        let q = self.mm(&format!("{n}.attn_q.weight"), &x, 1);
                        let k = self.mm(&format!("{n}.attn_k.weight"), &x, 1);
                        let vv = self.mm(&format!("{n}.attn_v.weight"), &x, 1);
                        let slot = cache_of(v);
                        let kvd = N_KV * HD;
                        let (kc, vc) = &mut kv[slot];
                        kc.truncate(pos * kvd);
                        vc.truncate(pos * kvd);
                        kc.extend_from_slice(&k);
                        vc.extend_from_slice(&vv);
                        let mut att = vec![0.0f32; N_Q * HD];
                        for h in 0..N_Q {
                            let kvh = h / (N_Q / N_KV);
                            let sc: Vec<f32> = (0..=pos)
                                .map(|t| {
                                    (0..HD).map(|d| q[h * HD + d] * kc[t * kvd + kvh * HD + d]).sum::<f32>()
                                        / (HD as f32).sqrt()
                                })
                                .collect();
                            let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                            let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                            let z: f32 = e.iter().sum();
                            for t in 0..=pos {
                                for d in 0..HD {
                                    att[h * HD + d] += e[t] / z * vc[t * kvd + kvh * HD + d];
                                }
                            }
                        }
                        self.mm(&format!("{n}.attn_output.weight"), &att, 1)
                    }
                    _ => {
                        // build_gdp for one token (nt = 1): expand to m sub-steps.
                        let (vd, kd) = (NV * DV, NK * DK);
                        let q = self.mm(&format!("{n}.attn_q.weight"), &x, 1);
                        let k = self.mm(&format!("{n}.attn_k.weight"), &x, 1);
                        let vv = self.mm(&format!("{n}.attn_v.weight"), &x, 1);
                        let z = self.mm(&format!("{n}.attn_gate.weight"), &x, 1);
                        let mixed: Vec<f32> = vv.iter().chain(&k).chain(&q).copied().collect();
                        let cw = self.t(&format!("{n}.ssm_conv1d.weight"));
                        let st = &mut conv[v];
                        let mut co = vec![0.0f32; conv_dim];
                        for c in 0..conv_dim {
                            let mut a = 0.0;
                            for j in 0..3 {
                                a += cw[c * 4 + j] * st[j * conv_dim + c];
                            }
                            a += cw[c * 4 + 3] * mixed[c];
                            co[c] = silu(a);
                        }
                        for j in 0..2 {
                            for c in 0..conv_dim {
                                st[j * conv_dim + c] = st[(j + 1) * conv_dim + c];
                            }
                        }
                        st[2 * conv_dim..].copy_from_slice(&mixed);
                        // sections: v (m*vd), k (m*kd), q (kd)
                        let l2 = |x: &[f32]| -> Vec<f32> {
                            let n = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                            x.iter().map(|v| v / n).collect()
                        };
                        let mut ks: Vec<Vec<f32>> = Vec::new(); // per sub-step, per value head (repeated)
                        for s in 0..M {
                            let mut per_head = Vec::new();
                            for hh in 0..NK {
                                per_head.push(l2(&co[M * vd + s * kd + hh * DK..M * vd + s * kd + (hh + 1) * DK]));
                            }
                            ks.push((0..NV).flat_map(|vh| per_head[vh / (NV / NK)].clone()).collect());
                        }
                        let qn: Vec<Vec<f32>> = (0..NK)
                            .map(|hh| l2(&co[M * vd + M * kd + hh * DK..M * vd + M * kd + (hh + 1) * DK]))
                            .collect();
                        let qs: Vec<f32> = (0..NV).flat_map(|vh| qn[vh / (NV / NK)].clone()).collect();
                        let a_raw = self.mm(&format!("{n}.ssm_alpha.weight"), &x, 1);
                        let a_neg = self.t(&format!("{n}.ssm_a"));
                        let dtb = self.t(&format!("{n}.ssm_dt.bias"));
                        let gdec: Vec<f32> = (0..NV)
                            .map(|h| {
                                let xa = a_raw[h] + dtb[h];
                                let sp = if xa > 20.0 { xa } else { (1.0 + xa.exp()).ln() };
                                sp * a_neg[h]
                            })
                            .collect();
                        let braw = self.mm(&format!("{n}.ssm_beta.weight"), &x, 1);
                        let s_mat = &mut sm[v];
                        let mut out = vec![0.0f32; vd];
                        // expanded sequence of m steps; g padded with zeros after the first, q only meaningful on the last
                        for s in 0..M {
                            for h in 0..NV {
                                let sg = if s == 0 { gdec[h].exp() } else { 1.0 };
                                let beta = sig(braw[s * NV + h]);
                                let st = &mut s_mat[h * DK * DV..(h + 1) * DK * DV];
                                st.iter_mut().for_each(|e| *e *= sg);
                                let kh = &ks[s][h * DK..(h + 1) * DK];
                                let vh = &co[s * vd + h * DV..s * vd + (h + 1) * DV];
                                let mut kvm = [0.0f32; DV];
                                for i in 0..DK {
                                    for j in 0..DV {
                                        kvm[j] += st[i * DV + j] * kh[i];
                                    }
                                }
                                for i in 0..DK {
                                    for j in 0..DV {
                                        st[i * DV + j] += kh[i] * beta * (vh[j] - kvm[j]);
                                    }
                                }
                                if s == M - 1 {
                                    for j in 0..DV {
                                        let mut a = 0.0;
                                        for i in 0..DK {
                                            a += st[i * DV + j] * qs[h * DK + i] / (DK as f32).sqrt();
                                        }
                                        out[h * DV + j] = a;
                                    }
                                }
                            }
                        }
                        let mut o2: Vec<f32> = out.iter().zip(&z).map(|(o, z)| o * silu(*z)).collect();
                        let gs = vd / NK;
                        let nw = self.t(&format!("{n}.ssm_norm.weight"));
                        for g in 0..NK {
                            let seg = &mut o2[g * gs..(g + 1) * gs];
                            let ms = seg.iter().map(|v| v * v).sum::<f32>() / gs as f32;
                            let k = 1.0 / (ms + 1e-5).sqrt();
                            seg.iter_mut().enumerate().for_each(|(i, v)| *v *= k * nw[g * gs + i]);
                        }
                        self.mm(&format!("{n}.ssm_out.weight"), &o2, 1)
                    }
                };
                if let Some(g) = gate {
                    o.iter_mut().zip(&g).for_each(|(a, b)| *a *= b);
                }
                *cur = residual.iter().zip(&o).map(|(a, b)| a + b).collect();
            };
            for v in 0..N_IN {
                layer(v, &mut cur, None);
            }
            let input_h = cur.clone();
            let mut state = cur.clone();
            for (k, c) in conds.iter().enumerate().take(self.k_loops) {
                let loop_input: Vec<f32> = state.iter().zip(&input_h).map(|(a, b)| a + b).collect();
                let mut x = loop_input.clone();
                if k > 0 {
                    let scale: Vec<f32> = self.lin("loop_entry_gamma", c, 1).iter().map(|v| v + 1.0).collect();
                    let shift = self.lin("loop_entry_beta", c, 1);
                    let mix = self.lin("loop_input_mix", c, 1);
                    let nx = self.rms(&x, &self.t("loop_entry_norm.weight"), 1);
                    x = (0..HIDDEN).map(|i| nx[i] * scale[i] + shift[i] + input_h[i] * mix[i]).collect();
                }
                for i in 0..N_REC {
                    layer(N_IN + k * N_REC + i, &mut x, Some(c));
                }
                let lg = self.lin("state_update", &loop_input, 1);
                let eg: Vec<f32> =
                    self.lin("loop_exit_gate", c, 1).iter().map(|v| v + if k == 0 { 1.0 } else { 0.0 }).collect();
                for i in 0..HIDDEN {
                    let beta = sig(lg[i]) * alpha[i];
                    let ns = state[i] + beta * (x[i] - state[i]);
                    state[i] += (ns - state[i]) * eg[i];
                }
            }
            cur = state;
            for j in 0..N_OUT {
                layer(N_IN + N_REC * N_LOOPS + j, &mut cur, Some(conds.last().unwrap()));
            }
            let xn = self.rms(&cur, &self.t("output_norm.weight"), 1);
            outs.push(self.mm("output.weight", &xn, 1));
        }
        outs
    }
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = a.iter().fold(1e-2f32, |m, v| m.max(v.abs()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * scale, "{what}[{i}]: {x} vs {y} (scale {scale})");
    }
}

#[test]
fn synthetic_dory2_config_and_layout() {
    let path = build_synthetic_dory2_gguf("cfg", true, false);
    let backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    let cfg = &backend.cfg;
    assert_eq!(cfg.family, Family::Dory2);
    assert_eq!(cfg.n_layers, 9);
    let d = cfg.dory.as_ref().unwrap();
    assert_eq!(d.n_virtual(), 3 + 12 + 3);
    assert_eq!(d.physical(3), 3);
    assert_eq!(d.physical(6), 3);
    assert_eq!(d.physical(15), 6);
    assert_eq!(d.physical(17), 8);
    // Per-loop KV: every virtual attention layer owns a cache; GDP layers carry recurrent state instead.
    let kvd: Vec<usize> = backend.kv_dims.clone();
    assert_eq!(kvd.len(), 18);
    assert_eq!(kvd[2], N_KV * HD);
    assert_eq!(kvd[4], N_KV * HD);
    assert_eq!(kvd[7], N_KV * HD);
    assert_eq!(kvd[13], N_KV * HD);
    assert_eq!(kvd[10], N_KV * HD);
    assert_eq!(kvd[0], 0);
    assert!(backend.initial_recurrent[0].is_some());
    // The NVFP4 per-tensor scale is picked up for dense weights.
    let w = HostWeight::load(&backend.gguf, "blk.0.attn_q.weight", &backend.plan).unwrap();
    assert_eq!(w.ty, GgmlType::NVFP4);
    assert!(w.scale != 1.0);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();

    let path = build_synthetic_dory2_gguf("cfg2", false, true);
    let backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    // Last-loop KV: loops share loop 0's cache, so only loop 0 (and the input / output blocks) own KV.
    assert_eq!(backend.kv_dims[4], N_KV * HD);
    assert_eq!(backend.kv_dims[7], 0);
    assert_eq!(backend.kv_dims[10], 0);
    assert_eq!(backend.kv_dims[13], 0);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

fn ref_check(quant: bool, last_loop: bool, k: usize) {
    let tag = format!("ref{}{}{k}", u8::from(quant), u8::from(last_loop));
    let path = build_synthetic_dory2_gguf(&tag, quant, last_loop);
    let mut backend = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    backend.dory_set_seq_loops(1, k);
    let prompt = [0u32, 3, 5, 7, 9, 4];
    let r = Ref { g: Gguf::open(&path).unwrap(), k_loops: k, last_loop };
    let want = r.run(&prompt);
    // Token by token (decode) ...
    for (pos, &t) in prompt.iter().enumerate() {
        let got = backend.forward(&[item(1, vec![t], pos)]).unwrap();
        close(&want[pos], &got[0], 2e-3, &format!("decode pos {pos} (quant={quant} last_loop={last_loop} K={k})"));
    }
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

#[test]
fn dory2_cpu_matches_llama_cpp_graph_reference() {
    for k in 1..=3 {
        ref_check(false, false, k);
    }
}

#[test]
fn dory2_cpu_matches_reference_with_nvfp4_scales_and_bf16() {
    ref_check(true, false, 3);
    ref_check(true, false, 2);
}

#[test]
fn dory2_cpu_last_loop_kv_matches_reference() {
    ref_check(false, true, 3);
    ref_check(false, true, 2);
}

#[test]
fn dory2_cpu_prefill_incremental_and_truncate_agree() {
    for quant in [false, true] {
        let path = build_synthetic_dory2_gguf(if quant { "incq" } else { "inc" }, quant, false);
        let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
        let prompt = vec![0u32, 3, 5, 7, 9, 4, 8];
        let full = be.forward(&[item(1, prompt.clone(), 0)]).unwrap();
        assert!(full[0].iter().all(|v| v.is_finite()));
        be.forward(&[item(2, prompt[..3].to_vec(), 0)]).unwrap();
        be.forward(&[item(2, prompt[3..5].to_vec(), 3)]).unwrap();
        let step = be.forward(&[item(2, prompt[5..].to_vec(), 5)]).unwrap();
        close(&full[0], &step[0], 2e-3, "prefill vs chunked");
        be.truncate_seq(2, 5);
        let rerun = be.forward(&[item(2, prompt[5..].to_vec(), 5)]).unwrap();
        close(&full[0], &rerun[0], 2e-3, "post-truncate");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}

#[test]
fn dory2_loop_count_changes_the_output_and_is_per_sequence() {
    let path = build_synthetic_dory2_gguf("perseq", false, false);
    let mut be = CpuGgufBackend::load(&path, TieredBudget::default()).unwrap();
    be.dory_set_seq_loops(1, 1);
    be.dory_set_seq_loops(2, 3);
    let a = be.forward(&[item(1, vec![0, 3, 5], 0)]).unwrap();
    let b = be.forward(&[item(2, vec![0, 3, 5], 0)]).unwrap();
    assert!(a[0].iter().zip(&b[0]).any(|(x, y)| (x - y).abs() > 1e-3), "K=1 and K=3 must differ");
    // A started sequence keeps its K.
    be.dory_set_seq_loops(1, 3);
    assert_eq!(be.dory_seq_loops(1), 1);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}
