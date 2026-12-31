//! Host-emulator checks of the MiMo-V2 kernels (`tllm_kernels::mimo`) against straightforward references.

use tllm_core::mimo2::route_token;
use tllm_kernels::ink::dev;
use tllm_kernels::math;
use tllm_kernels::mimo;

fn rnd(n: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..n).map(|i| (((i as f32 + seed) * 0.37).sin() + 0.3 * ((i as f32 * 1.7 + seed).cos())) * amp).collect()
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{what}[{i}]: got {x}, want {y}");
    }
}

const NQ: usize = 8;
const NKV: usize = 2;
const HDK: usize = 48;
const HDV: usize = 32;
const ROPE: usize = 16;
const BS: usize = 4;

fn rope_tables(pos: &[usize], base: f64) -> (Vec<f32>, Vec<f32>) {
    let half = ROPE / 2;
    let mut c = vec![0f32; pos.len() * half];
    let mut s = vec![0f32; pos.len() * half];
    for (t, &p) in pos.iter().enumerate() {
        for k in 0..half {
            let ang = p as f64 / base.powf((2 * k) as f64 / ROPE as f64);
            c[t * half + k] = ang.cos() as f32;
            s[t * half + k] = ang.sin() as f32;
        }
    }
    (c, s)
}

/// Prep: rotated q, and K / V rows scattered through a shuffled block table, vs a direct reference.
#[test]
fn prep_matches_reference() {
    let m = 5usize;
    let pos: Vec<usize> = (3..3 + m).collect();
    let stride = NQ * HDK + NKV * HDK + NKV * HDV;
    let qkv = rnd(m * stride, 1.0, 1.0);
    let (cos, sin) = rope_tables(&pos, 10_000.0);
    // physical slots: positions 3..8 land in blocks [2, 0, 1] of a 3-block pool (block 0 -> physical 2, ...).
    let table = [2u32, 0, 1];
    let slots: Vec<u32> = pos.iter().map(|&p| table[p / BS] * BS as u32 + (p % BS) as u32).collect();
    let n_slots = 3 * BS;
    for dtype in [0u32, 1] {
        let bpe = 2;
        let mut q_out = vec![0f32; m * NQ * HDK];
        let mut kp = vec![0u8; n_slots * NKV * HDK * bpe];
        let mut vp = vec![0u8; n_slots * NKV * HDV * bpe];
        let (qo, kpp, vpp, qk, cp, sp, sl) = (
            q_out.as_mut_ptr() as usize,
            kp.as_mut_ptr() as usize,
            vp.as_mut_ptr() as usize,
            qkv.as_ptr() as usize,
            cos.as_ptr() as usize,
            sin.as_ptr() as usize,
            slots.as_ptr() as usize,
        );
        dev::launch((m as u32, (NQ + 2 * NKV) as u32), 128, || unsafe {
            mimo::k_prep(
                qo as *mut f32,
                kpp as *mut u8,
                vpp as *mut u8,
                qk as *const f32,
                cp as *const f32,
                sp as *const f32,
                sl as *const u32,
                NQ as u32,
                NKV as u32,
                HDK as u32,
                HDV as u32,
                ROPE as u32,
                dtype,
            )
        });
        let half = ROPE / 2;
        let rot = |x: &[f32], t: usize| -> Vec<f32> {
            let mut o = x.to_vec();
            for k in 0..half {
                let (c, s) = (cos[t * half + k], sin[t * half + k]);
                o[k] = x[k] * c - x[k + half] * s;
                o[k + half] = x[k] * s + x[k + half] * c;
            }
            o
        };
        for t in 0..m {
            let row = &qkv[t * stride..(t + 1) * stride];
            for h in 0..NQ {
                let want = rot(&row[h * HDK..(h + 1) * HDK], t);
                close(&q_out[(t * NQ + h) * HDK..(t * NQ + h + 1) * HDK], &want, 1e-6, "q");
            }
            for g in 0..NKV {
                let kw = rot(&row[NQ * HDK + g * HDK..NQ * HDK + (g + 1) * HDK], t);
                let vw = &row[NQ * HDK + NKV * HDK + g * HDV..NQ * HDK + NKV * HDK + (g + 1) * HDV];
                let slot = slots[t] as usize;
                for d in 0..HDK {
                    let got = unsafe { math::read_kv_elem(kp.as_ptr(), slot * NKV * HDK + g * HDK + d, dtype) };
                    assert!((got - kw[d]).abs() <= 1e-2 * (1.0 + kw[d].abs()), "k t{t} g{g} d{d}: {got} vs {}", kw[d]);
                }
                for d in 0..HDV {
                    let got = unsafe { math::read_kv_elem(vp.as_ptr(), slot * NKV * HDV + g * HDV + d, dtype) };
                    assert!((got - vw[d]).abs() <= 1e-2 * (1.0 + vw[d].abs()), "v t{t} g{g} d{d}");
                }
            }
        }
    }
}

fn attn_reference(
    q: &[f32],
    kc: &[Vec<f32>],
    vc: &[Vec<f32>],
    sinks: Option<&[f32]>,
    pos: usize,
    window: usize,
    scale: f32,
) -> Vec<f32> {
    let k_start = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
    let mut out = vec![0f32; NQ * HDV];
    let gqa = NQ / NKV;
    for h in 0..NQ {
        let g = h / gqa;
        let qv = &q[h * HDK..(h + 1) * HDK];
        let sc: Vec<f32> = (k_start..=pos)
            .map(|j| qv.iter().zip(&kc[j][g * HDK..(g + 1) * HDK]).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        let mut mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if let Some(s) = sinks {
            mx = mx.max(s[h]);
        }
        let e: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
        let denom: f32 = e.iter().sum::<f32>() + sinks.map_or(0.0, |s| (s[h] - mx).exp());
        for d in 0..HDV {
            out[h * HDV + d] = (k_start..=pos).zip(&e).map(|(j, p)| p / denom * vc[j][g * HDV + d]).sum();
        }
    }
    out
}

/// Attention over a shuffled paged cache: global and sliding-window, with and without sinks, prefill (one block table,
/// several tokens) and decode (several items, one token each), past one 128-key tile.
#[test]
fn attention_matches_reference() {
    let len = 150usize; // spans two tiles
    let n_blocks = len.div_ceil(BS);
    let dtype = 1u32; // bf16
                      // Shuffled physical block order for the two sequences (item 0: even blocks reversed, item 1: identity offset).
    let phys: Vec<u32> = (0..2 * n_blocks as u32).rev().collect();
    let tables: Vec<Vec<u32>> = vec![phys[..n_blocks].to_vec(), phys[n_blocks..2 * n_blocks].to_vec()];
    let max_blocks = n_blocks;
    let pool_slots = 2 * n_blocks * BS;
    let mut kp = vec![0u8; pool_slots * NKV * HDK * 2];
    let mut vp = vec![0u8; pool_slots * NKV * HDV * 2];
    // Per item logical K / V values (rounded through the pool dtype so the reference sees what the kernel reads).
    let mut kc: Vec<Vec<Vec<f32>>> = vec![];
    let mut vc: Vec<Vec<Vec<f32>>> = vec![];
    for (it, table) in tables.iter().enumerate() {
        let mut kl = vec![];
        let mut vl = vec![];
        for j in 0..len {
            let kr = rnd(NKV * HDK, (j * 7 + it * 1000) as f32, 1.2);
            let vr = rnd(NKV * HDV, (j * 11 + it * 1000 + 5) as f32, 1.0);
            let slot = table[j / BS] as usize * BS + j % BS;
            for (d, &x) in kr.iter().enumerate() {
                unsafe { math::write_kv_elem(kp.as_mut_ptr(), slot * NKV * HDK + d, x, dtype) };
            }
            for (d, &x) in vr.iter().enumerate() {
                unsafe { math::write_kv_elem(vp.as_mut_ptr(), slot * NKV * HDV + d, x, dtype) };
            }
            kl.push(
                (0..NKV * HDK)
                    .map(|d| unsafe { math::read_kv_elem(kp.as_ptr(), slot * NKV * HDK + d, dtype) })
                    .collect(),
            );
            vl.push(
                (0..NKV * HDV)
                    .map(|d| unsafe { math::read_kv_elem(vp.as_ptr(), slot * NKV * HDV + d, dtype) })
                    .collect(),
            );
        }
        kc.push(kl);
        vc.push(vl);
    }
    let flat_tables: Vec<u32> = tables.iter().flatten().copied().collect();
    let sinks = rnd(NQ, 9.0, 1.5);
    let scale = 1.0 / (HDK as f32).sqrt();
    // tokens: item 0 positions 100..104 (prefill chunk), item 1 position 149 (decode), item 0 position 3 (short).
    let toks: Vec<(usize, usize)> = vec![(0, 100), (0, 101), (0, 102), (0, 103), (1, 149), (0, 3)];
    let tok_item: Vec<u32> = toks.iter().map(|t| t.0 as u32).collect();
    let tok_pos: Vec<u32> = toks.iter().map(|t| t.1 as u32).collect();
    let q = rnd(toks.len() * NQ * HDK, 4.0, 1.0);
    for (window, use_sinks) in [(0usize, true), (0, false), (128, true), (16, true)] {
        let mut out = vec![0f32; toks.len() * NQ * HDV];
        let (op, qp, sp, kpp, vpp, tp, ip, pp) = (
            out.as_mut_ptr() as usize,
            q.as_ptr() as usize,
            sinks.as_ptr() as usize,
            kp.as_ptr() as usize,
            vp.as_ptr() as usize,
            flat_tables.as_ptr() as usize,
            tok_item.as_ptr() as usize,
            tok_pos.as_ptr() as usize,
        );
        dev::launch((toks.len() as u32, NQ as u32), 128, || unsafe {
            mimo::k_attn(
                op as *mut f32,
                qp as *const f32,
                if use_sinks { sp as *const f32 } else { std::ptr::null() },
                kpp as *const u8,
                vpp as *const u8,
                tp as *const u32,
                ip as *const u32,
                pp as *const u32,
                max_blocks as u32,
                BS as u32,
                NQ as u32,
                NKV as u32,
                HDK as u32,
                HDV as u32,
                window as u32,
                scale,
                dtype,
            )
        });
        for (ti, &(it, pos)) in toks.iter().enumerate() {
            let want = attn_reference(
                &q[ti * NQ * HDK..(ti + 1) * NQ * HDK],
                &kc[it],
                &vc[it],
                use_sinks.then_some(&sinks[..]),
                pos,
                window,
                scale,
            );
            close(
                &out[ti * NQ * HDV..(ti + 1) * NQ * HDV],
                &want,
                2e-4,
                &format!("attn w{window} sink{use_sinks} t{ti}"),
            );
        }
    }
}

#[test]
fn route_matches_reference() {
    let (ne, top_k, rows) = (64usize, 8usize, 3usize);
    let logits = rnd(rows * ne, 2.0, 2.0);
    let bias = rnd(ne, 5.0, 0.3);
    for (sigmoid, norm) in [(1u32, 1u32), (0, 1), (1, 0)] {
        let mut ids = vec![0u32; rows * top_k];
        let mut wts = vec![0f32; rows * top_k];
        let (ip, wp, lp, bp) =
            (ids.as_mut_ptr() as usize, wts.as_mut_ptr() as usize, logits.as_ptr() as usize, bias.as_ptr() as usize);
        dev::launch((rows as u32, 1), 256, || unsafe {
            mimo::k_route(
                ip as *mut u32,
                wp as *mut f32,
                lp as *const f32,
                bp as *const f32,
                ne as u32,
                top_k as u32,
                sigmoid,
                norm,
                1.0,
            )
        });
        for r in 0..rows {
            let want = route_token(&logits[r * ne..(r + 1) * ne], Some(&bias), top_k, sigmoid != 0, norm != 0, 1.0);
            for (k, &(e, w)) in want.iter().enumerate() {
                assert_eq!(ids[r * top_k + k] as usize, e, "row {r} slot {k}");
                assert!((wts[r * top_k + k] - w).abs() < 1e-5, "row {r} slot {k}: {} vs {w}", wts[r * top_k + k]);
            }
        }
    }
}

#[test]
fn gather_scatter_roundtrip() {
    let (rows, dim) = (6usize, 40usize);
    let src = rnd(rows * dim, 1.0, 1.0);
    let idx = [4u32, 1, 5];
    let mut g = vec![0f32; 3 * dim];
    let (gp, sp, ip) = (g.as_mut_ptr() as usize, src.as_ptr() as usize, idx.as_ptr() as usize);
    dev::launch((3, 1), 128, || unsafe {
        mimo::k_gather_rows(gp as *mut f32, sp as *const f32, ip as *const u32, dim as u32)
    });
    for (r, &i) in idx.iter().enumerate() {
        assert_eq!(&g[r * dim..(r + 1) * dim], &src[i as usize * dim..(i as usize + 1) * dim]);
    }
    let w = [0.5f32, 2.0, -1.0];
    let mut dst = vec![1.0f32; rows * dim];
    let (dp, gp2, wp) = (dst.as_mut_ptr() as usize, g.as_ptr() as usize, w.as_ptr() as usize);
    dev::launch((3, 1), 128, || unsafe {
        mimo::k_scatter_add(dp as *mut f32, gp2 as *const f32, ip as *const u32, wp as *const f32, dim as u32)
    });
    for (r, &i) in idx.iter().enumerate() {
        for d in 0..dim {
            let want = 1.0 + w[r] * src[i as usize * dim + d];
            assert!((dst[i as usize * dim + d] - want).abs() < 1e-6);
        }
    }
    assert_eq!(dst[0], 1.0);
}
