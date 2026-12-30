//! Host-emulator checks of the Inkling-2 kernels (`tllm_kernels::ink`) against straightforward
//! references ported from the CPU model (`tllm-wgpu/src/cpu/inkling2.rs`).

use tllm_kernels::ink::{self, dev};
use tllm_kernels::math;

fn rnd(n: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..n).map(|i| (((i as f32 + seed) * 0.37).sin() + 0.3 * ((i as f32 * 1.7 + seed).cos())) * amp).collect()
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{what}[{i}]: got {x}, want {y}");
    }
}

fn rms_unit(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

#[test]
fn mix_matches_reference() {
    let (m, h, nb, nq) = (3usize, 40usize, 3usize, 2usize);
    let blocks = rnd(nb * m * h, 1.0, 1.5);
    let cur = rnd(m * h, 2.0, 1.0);
    let query = rnd(nq * h, 3.0, 0.8);
    let mut out = vec![0f32; nq * m * h];
    // Pointer table: the `nq` output tensors, then the `nb` block tensors (separate allocations).
    let block_bufs: Vec<Vec<f32>> = (0..nb).map(|s| blocks[s * m * h..(s + 1) * m * h].to_vec()).collect();
    let mut out_bufs: Vec<Vec<f32>> = (0..nq).map(|_| vec![0f32; m * h]).collect();
    let mut tab: Vec<u64> = out_bufs.iter_mut().map(|b| b.as_mut_ptr() as u64).collect();
    tab.extend(block_bufs.iter().map(|b| b.as_ptr() as u64));
    let (tp, cp, qp) = (tab.as_ptr() as usize, cur.as_ptr() as usize, query.as_ptr() as usize);
    dev::launch((m as u32, nq as u32), 256, || unsafe {
        ink::k_mix(tp as *const u64, nq as u32, nb as u32, cp as *const f32, qp as *const f32, m as u32, h as u32, 1e-6)
    });
    for q in 0..nq {
        out[q * m * h..(q + 1) * m * h].copy_from_slice(&out_bufs[q]);
    }
    let mut want = vec![0f32; nq * m * h];
    for q in 0..nq {
        for r in 0..m {
            let mut states: Vec<Vec<f32>> =
                (0..nb).rev().map(|s| rms_unit(&blocks[(s * m + r) * h..(s * m + r + 1) * h], 1e-6)).collect();
            states.push(rms_unit(&cur[r * h..(r + 1) * h], 1e-6));
            let qv = &query[q * h..(q + 1) * h];
            let sc: Vec<f32> =
                states.iter().map(|s| s.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() / (h as f32).sqrt()).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = e.iter().sum();
            for d in 0..h {
                want[(q * m + r) * h + d] = states.iter().zip(&e).map(|(s, p)| p / sum * s[d]).sum();
            }
        }
    }
    close(&out, &want, 2e-4, "mix");
}

#[test]
fn cat_norm2_and_ctrl_apply() {
    let (m, h) = (4usize, 36usize);
    let a = rnd(m * h, 1.0, 2.0);
    let b = rnd(m * h, 5.0, 0.5);
    let mut out = vec![0f32; m * 2 * h];
    let (ap, bp, op) = (a.as_ptr() as usize, b.as_ptr() as usize, out.as_mut_ptr() as usize);
    dev::launch((m as u32, 1), 256, || unsafe {
        ink::k_cat_norm2(op as *mut f32, ap as *const f32, bp as *const f32, m as u32, h as u32, 1e-6)
    });
    for r in 0..m {
        close(&out[r * 2 * h..r * 2 * h + h], &rms_unit(&a[r * h..(r + 1) * h], 1e-6), 2e-4, "cat a");
        close(&out[r * 2 * h + h..(r + 1) * 2 * h], &rms_unit(&b[r * h..(r + 1) * h], 1e-6), 2e-4, "cat b");
    }
    let n = m * h;
    let (gain, forget) = (rnd(n, 9.0, 1.2), rnd(n, 11.0, 1.2));
    let mut o = vec![0f32; n];
    for i in 0..n {
        unsafe { ink::e_ctrl_apply(i, o.as_mut_ptr(), a.as_ptr(), b.as_ptr(), gain.as_ptr(), forget.as_ptr()) };
    }
    let want: Vec<f32> = (0..n).map(|i| a[i] - forget[i].tanh() * a[i] + gain[i].tanh() * b[i]).collect();
    close(&o, &want, 1e-4, "ctrl");
}

/// CPU reference (`inkling2_convolve`).
fn conv_ref(
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<(&[f32], usize)>,
    hist: &mut [f32],
    m: usize,
    n_ch: usize,
    n_conv: usize,
) -> Vec<f32> {
    let past_len = n_conv - 1;
    let total_t = past_len + m;
    let mut out = vec![0.0f32; m * n_ch];
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    for c in 0..n_ch {
        let h_slice = &mut hist[c * past_len..(c + 1) * past_len];
        let w_row = &weight[c * n_conv..(c + 1) * n_conv];
        let mut x = Vec::new();
        x.extend_from_slice(h_slice);
        for t in 0..m {
            x.push(cur[t * n_ch + c]);
        }
        h_slice.copy_from_slice(&x[total_t - past_len..total_t]);
        for t in 0..m {
            let mut acc = 0.0f32;
            for k in 0..n_conv {
                acc += w_row[k] * x[t + k];
            }
            if let Some((dyn_buf, n_heads)) = dynamic {
                let head = c / (n_ch / n_heads);
                let d_base = (t * n_heads + head) * n_conv;
                for lag in 0..n_conv {
                    acc += dyn_buf[d_base + lag] * x[t + (n_conv - 1 - lag)];
                }
            }
            out[t * n_ch + c] = (cur[t * n_ch + c] + acc) * scale;
        }
    }
    out
}

#[test]
fn convolve_multi_item_with_and_without_dynamic_taps() {
    let (n_ch, n_conv, n_heads) = (150usize, 4usize, 3usize);
    let past = n_conv - 1;
    let lens = [5usize, 1, 3];
    let rows: usize = lens.iter().sum();
    let starts = [0u32, 5, 6];
    let weight = rnd(n_ch * n_conv, 4.0, 0.4);
    let dyn_buf = rnd(rows * n_heads * n_conv, 6.0, 0.3);
    let cur = rnd(rows * n_ch, 7.0, 1.0);
    for use_dyn in [false, true] {
        // Each item's state: a 17-float prefix (other sections) then the channel-major history.
        let hist_off = 17usize;
        let mut states: Vec<Vec<f32>> = (0..3).map(|i| rnd(hist_off + n_ch * past, 20.0 + i as f32, 0.5)).collect();
        let want_states = states.clone();
        let ptrs: Vec<u64> = states.iter_mut().map(|s| s.as_mut_ptr() as u64).collect();
        let item_len: Vec<u32> = lens.iter().map(|&l| l as u32).collect();
        let mut out = vec![0f32; rows * n_ch];
        let (op, cp, wp, dp, sp, ip, lp) = (
            out.as_mut_ptr() as usize,
            cur.as_ptr() as usize,
            weight.as_ptr() as usize,
            dyn_buf.as_ptr() as usize,
            ptrs.as_ptr() as usize,
            starts.as_ptr() as usize,
            item_len.as_ptr() as usize,
        );
        dev::launch((n_ch.div_ceil(128) as u32, 3), 128, || unsafe {
            ink::k_convolve(
                op as *mut f32,
                cp as *const f32,
                wp as *const f32,
                if use_dyn { dp as *const f32 } else { std::ptr::null() },
                sp as *const u64,
                hist_off as u32,
                ip as *const u32,
                lp as *const u32,
                n_ch as u32,
                n_conv as u32,
                if use_dyn { n_heads as u32 } else { 0 },
                0,
                1,
            )
        });
        for it in 0..3 {
            let (s, l) = (starts[it] as usize, lens[it]);
            let mut hist = want_states[it][hist_off..].to_vec();
            let dynarg = use_dyn.then(|| (&dyn_buf[s * n_heads * n_conv..(s + l) * n_heads * n_conv], n_heads));
            let want = conv_ref(&cur[s * n_ch..(s + l) * n_ch], &weight, dynarg, &mut hist, l, n_ch, n_conv);
            close(&out[s * n_ch..(s + l) * n_ch], &want, 1e-5, "conv out");
            close(&states[it][hist_off..], &hist, 1e-6, "conv hist");
            assert_eq!(states[it][..hist_off], want_states[it][..hist_off], "prefix untouched");
        }
    }
}

#[test]
fn l2_clip_scale_and_tau() {
    let (nt, nh, vd) = (3usize, 2usize, 20usize);
    let data0 = rnd(nt * nh * vd, 1.0, 6.0);
    let scale = rnd(nh * vd, 2.0, 1.0);
    let tau = [1.0f32, 1.25, 0.8];
    for (use_scale, use_tau) in [(false, false), (true, true), (true, false)] {
        let mut data = data0.clone();
        let (dp, sp, tp) = (data.as_mut_ptr() as usize, scale.as_ptr() as usize, tau.as_ptr() as usize);
        dev::launch(((nt * nh) as u32, 1), 128, || unsafe {
            ink::k_l2_clip(
                dp as *mut f32,
                if use_scale { sp as *const f32 } else { std::ptr::null() },
                if use_tau { tp as *const f32 } else { std::ptr::null() },
                nh as u32,
                vd as u32,
                5.0,
            )
        });
        let mut want = data0.clone();
        for t in 0..nt {
            for h in 0..nh {
                let row = &mut want[(t * nh + h) * vd..(t * nh + h + 1) * vd];
                if use_scale {
                    for (v, s) in row.iter_mut().zip(&scale[h * vd..(h + 1) * vd]) {
                        *v *= s;
                    }
                }
                let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 5.0 {
                    row.iter_mut().for_each(|v| *v *= 5.0 / norm);
                }
                if use_tau {
                    row.iter_mut().for_each(|v| *v *= tau[t]);
                }
            }
        }
        close(&data, &want, 1e-4, "l2_clip");
    }
}

#[test]
fn situ_gather_scatter() {
    let (rows, n_ff) = (3usize, 10usize);
    let gu = rnd(rows * 2 * n_ff, 1.0, 9.0);
    let mut mid = vec![0f32; rows * n_ff];
    for i in 0..rows * n_ff {
        unsafe { ink::e_situ(i, mid.as_mut_ptr(), gu.as_ptr(), n_ff as u32, 4.0, 25.0) };
    }
    for r in 0..rows {
        for c in 0..n_ff {
            let g = gu[r * 2 * n_ff + c];
            let u = gu[r * 2 * n_ff + n_ff + c];
            let want = 4.0 * (g / 4.0).tanh() * (1.0 / (1.0 + (-g).exp())) * (25.0 * (u / 25.0).tanh());
            assert!((mid[r * n_ff + c] - want).abs() < 1e-4 * (1.0 + want.abs()), "situ {r},{c}");
        }
    }
    let h = 6usize;
    let x = rnd(5 * h, 3.0, 1.0);
    let idx = [4u32, 0, 2];
    let mut g = vec![0f32; 3 * h];
    for i in 0..3 * h {
        unsafe { ink::e_gather_rows(i, g.as_mut_ptr(), x.as_ptr(), idx.as_ptr(), h as u32) };
    }
    for (r, &t) in idx.iter().enumerate() {
        assert_eq!(g[r * h..(r + 1) * h], x[t as usize * h..(t as usize + 1) * h]);
    }
    let w = [0.5f32, 2.0, -1.0];
    let mut out = vec![1f32; 5 * h];
    for i in 0..3 * h {
        unsafe { ink::e_scatter_add_w(i, out.as_mut_ptr(), g.as_ptr(), idx.as_ptr(), w.as_ptr(), h as u32) };
    }
    for (r, &t) in idx.iter().enumerate() {
        for c in 0..h {
            let want = 1.0 + w[r] * x[t as usize * h + c];
            assert!((out[t as usize * h + c] - want).abs() < 1e-6);
        }
    }
    assert_eq!(out[h], 1.0); // an untouched row
}

struct AttnCase<'a> {
    q: &'a [f32],
    r: &'a [f32],
    sinks: &'a [f32],
    rel_bias: &'a [f32],
    kp: &'a [u8],
    vp: &'a [u8],
    bts: &'a [u32],
    max_blocks: usize,
    bs: usize,
    items: &'a [u32],
    pos: &'a [u32],
    nq: usize,
    nkv: usize,
    hd: usize,
    n_rel: usize,
    n_ext: usize,
    window: usize,
    scale: f32,
}

fn attn_ref(c: &AttnCase) -> Vec<f32> {
    let (nq, nkv, hd, n_rel) = (c.nq, c.nkv, c.hd, c.n_rel);
    let kv_dim = nkv * hd;
    let gqa = (nq / nkv).max(1);
    let mut out = vec![0f32; c.items.len() * nq * hd];
    for t in 0..c.items.len() {
        let p = c.pos[t] as usize;
        let it = c.items[t] as usize;
        let k_start = if c.window > 0 { (p + 1).saturating_sub(c.window) } else { 0 };
        for qh in 0..nq {
            let kvh = (qh / gqa).min(nkv - 1);
            let qv = &c.q[(t * nq + qh) * hd..(t * nq + qh + 1) * hd];
            let rv = &c.r[(t * nq + qh) * n_rel..(t * nq + qh + 1) * n_rel];
            let slot = |j: usize| c.bts[it * c.max_blocks + j / c.bs] as usize * c.bs + j % c.bs;
            let mut sc = vec![];
            for j in k_start..=p {
                let kb = slot(j) * kv_dim + kvh * hd;
                let dot: f32 = (0..hd).map(|d| qv[d] * unsafe { math::read_kv_elem(c.kp.as_ptr(), kb + d, 0) }).sum();
                let dist = p - j;
                let rb = if dist < c.n_ext {
                    (0..n_rel).map(|x| c.rel_bias[dist * n_rel + x] * rv[x]).sum::<f32>()
                } else {
                    0.0
                };
                sc.push(dot * c.scale + rb - c.sinks[t * nq + qh]);
            }
            let mx = sc.iter().cloned().fold(0.0f32, f32::max);
            let mut den = (-mx).exp();
            let e: Vec<f32> = sc
                .iter()
                .map(|s| {
                    let v = (s - mx).exp();
                    den += v;
                    v
                })
                .collect();
            for d in 0..hd {
                let mut a = 0.0;
                for (i, j) in (k_start..=p).enumerate() {
                    a += e[i] / den * unsafe { math::read_kv_elem(c.vp.as_ptr(), slot(j) * kv_dim + kvh * hd + d, 0) };
                }
                out[(t * nq + qh) * hd + d] = a;
            }
        }
    }
    out
}

fn run_attn(c: &AttnCase) -> Vec<f32> {
    let nt = c.items.len();
    let mut out = vec![0f32; nt * c.nq * c.hd];
    let ptrs = [
        out.as_mut_ptr() as usize,
        c.q.as_ptr() as usize,
        c.r.as_ptr() as usize,
        c.sinks.as_ptr() as usize,
        c.rel_bias.as_ptr() as usize,
        c.kp.as_ptr() as usize,
        c.vp.as_ptr() as usize,
        c.bts.as_ptr() as usize,
        c.items.as_ptr() as usize,
        c.pos.as_ptr() as usize,
    ];
    dev::launch((nt as u32, c.nq as u32), ink::ATTN_TILE as u32, || unsafe {
        ink::k_attn(
            ptrs[0] as *mut f32,
            ptrs[1] as *const f32,
            ptrs[2] as *const f32,
            ptrs[3] as *const f32,
            ptrs[4] as *const f32,
            ptrs[5] as *const u8,
            ptrs[6] as *const u8,
            ptrs[7] as *const u32,
            ptrs[8] as *const u32,
            ptrs[9] as *const u32,
            c.max_blocks as u32,
            c.bs as u32,
            c.nq as u32,
            c.nkv as u32,
            c.hd as u32,
            c.n_rel as u32,
            c.n_ext as u32,
            c.window as u32,
            c.scale,
            0,
        )
    });
    out
}

fn f16_pool(src: &[f32]) -> Vec<u8> {
    let mut p = vec![0u8; src.len() * 2];
    for (i, &v) in src.iter().enumerate() {
        unsafe { math::write_kv_elem(p.as_mut_ptr(), i, v, 0) };
    }
    p
}

#[test]
fn attn_matches_reference() {
    // (n_q, n_kv, head_dim, window): GQA + sliding window, and a >128 head dim (second acc lane).
    for &(nq, nkv, hd, window) in &[(4usize, 2usize, 16usize, 0usize), (4, 2, 16, 6), (2, 1, 160, 0)] {
        let (n_rel, n_ext, bs, max_blocks) = (4usize, 7usize, 4usize, 8usize);
        let kv_dim = nkv * hd;
        let n = 6 * bs * kv_dim;
        let kp = f16_pool(&rnd(n, 1.0, 1.0));
        let vp = f16_pool(&rnd(n, 8.0, 1.0));
        // Two sequences with scrambled block tables; tokens: seq0 pos 5..7 (prefill tail), seq1 pos 9.
        let bts: Vec<u32> = vec![3, 1, 5, 0, 0, 0, 0, 0, 2, 4, 0, 1, 0, 0, 0, 0];
        let items = [0u32, 0, 0, 1];
        let pos = [5u32, 6, 7, 9];
        let nt = items.len();
        let q = rnd(nt * nq * hd, 2.0, 1.0);
        let r = rnd(nt * nq * n_rel, 3.0, 1.0);
        let sinks = rnd(nt * nq, 4.0, 0.5);
        let rel_bias = rnd(n_ext * n_rel, 5.0, 0.7);
        let c = AttnCase {
            q: &q,
            r: &r,
            sinks: &sinks,
            rel_bias: &rel_bias,
            kp: &kp,
            vp: &vp,
            bts: &bts,
            max_blocks,
            bs,
            items: &items,
            pos: &pos,
            nq,
            nkv,
            hd,
            n_rel,
            n_ext,
            window,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        close(&run_attn(&c), &attn_ref(&c), 3e-4, &format!("attn nq={nq} hd={hd} window={window}"));
    }
}

#[test]
fn attn_long_context_spans_several_tiles() {
    let (nq, nkv, hd, n_rel, n_ext, bs) = (2usize, 1usize, 8usize, 2usize, 300usize, 16usize);
    let ctx = 300usize; // > 2 tiles of 128
    let nblk = ctx.div_ceil(bs);
    let n = nblk * bs * nkv * hd;
    let kp = f16_pool(&rnd(n, 1.0, 1.0));
    let vp = f16_pool(&rnd(n, 2.0, 1.0));
    let bts: Vec<u32> = (0..nblk as u32).collect();
    let (items, pos) = ([0u32], [ctx as u32 - 1]);
    let q = rnd(nq * hd, 3.0, 2.0);
    let r = rnd(nq * n_rel, 4.0, 1.0);
    let sinks = [0.3f32, -0.4];
    let rel_bias = rnd(n_ext * n_rel, 5.0, 0.3);
    let c = AttnCase {
        q: &q,
        r: &r,
        sinks: &sinks,
        rel_bias: &rel_bias,
        kp: &kp,
        vp: &vp,
        bts: &bts,
        max_blocks: nblk,
        bs,
        items: &items,
        pos: &pos,
        nq,
        nkv,
        hd,
        n_rel,
        n_ext,
        window: 0,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    close(&run_attn(&c), &attn_ref(&c), 3e-4, "attn long");
}
