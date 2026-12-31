//! Qwen4-35B-A3B (`qwen4exp`) kernels (`q4_*`).
//!
//! Residual stream: `hc` parallel streams `[rows, hc, d]` (hyper-connections). Every sublayer reads a gated mean of
//! the RMS-normed streams and scatters its output back with per-stream weights:
//!   xn = rms_group(res) * gamma;   lo = silu(down(xn) / hc);   g = sigmoid(up(lo));   in = mean_s(xn_s * g_s)
//!   res_s += out * 2 * sigmoid(inject(xn)_s / hc)
//! plus the Gated-DeltaNet scan, the n-gram PLE gate / dilated conv, the softmax top-k router, the expert GEMVs
//! (gate / up experts addressed through device pointer tables, any GGUF type via `math::dequant_gguf_elem`), and
//! the gated GQA attention with an optional per-row list of selected key positions (QSA sparse attention).

#![allow(clippy::too_many_arguments)]

/// Fully unrolled constant-index loop (keeps the small fragment arrays in registers, not `.local`).
macro_rules! un {
    ($i:ident < $lim:expr => $body:block) => {
        un!(@go $i, $lim, $body; 0 1 2 3 4 5 6 7)
    };
    (@go $i:ident, $lim:expr, $body:block; $($n:literal)*) => {
        $( { let $i: usize = $n; if $i < $lim $body } )*
    };
}

use crate::math;
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn shfl_xor(v: f32, lane_mask: u32) -> f32 {
    let o: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {o}, {a}, {d}, 0x1f, 0xffffffff;",
        o = out(reg32) o,
        a = in(reg32) v.to_bits(),
        d = in(reg32) lane_mask,
    );
    f32::from_bits(o)
}

#[inline(always)]
unsafe fn warp_sum(mut v: f32) -> f32 {
    v += shfl_xor(v, 16);
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

#[inline(always)]
unsafe fn warp_max(mut v: f32) -> f32 {
    let mut o = 16;
    while o > 0 {
        let x = shfl_xor(v, o);
        if x > v {
            v = x;
        }
        o >>= 1;
    }
    v
}

#[inline(always)]
pub(super) unsafe fn smem_f32() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        ".shared .align 8 .b8 tllm_smem[8192];",
        "cvta.shared.u64 {0}, tllm_smem;",
        out(reg64) p,
    );
    p as *mut f32
}

/// Block-wide sum (all threads get the result). `red` needs >= 32 floats of shared memory.
#[inline(always)]
unsafe fn block_sum(v: f32, red: *mut f32) -> f32 {
    let t = _thread_idx_x() as u32;
    let nw = (_block_dim_x() as u32 + 31) >> 5;
    let w = warp_sum(v);
    _syncthreads();
    if t & 31 == 0 {
        *red.add((t >> 5) as usize) = w;
    }
    _syncthreads();
    let mut s = 0.0f32;
    let mut i = 0;
    while i < nw {
        s += *red.add(i as usize);
        i += 1;
    }
    s
}

#[inline(always)]
unsafe fn block_max(v: f32, red: *mut f32) -> f32 {
    let t = _thread_idx_x() as u32;
    let nw = (_block_dim_x() as u32 + 31) >> 5;
    let w = warp_max(v);
    _syncthreads();
    if t & 31 == 0 {
        *red.add((t >> 5) as usize) = w;
    }
    _syncthreads();
    let mut s = *red;
    let mut i = 1;
    while i < nw {
        let x = *red.add(i as usize);
        if x > s {
            s = x;
        }
        i += 1;
    }
    s
}

#[inline(always)]
pub(super) unsafe fn h2f(h: u16) -> f32 {
    let r: f32;
    core::arch::asm!("cvt.f32.f16 {r}, {h};", r = out(reg32) r, h = in(reg16) h);
    r
}

#[inline(always)]
unsafe fn f2h(v: f32) -> u16 {
    let r: u16;
    core::arch::asm!("cvt.rn.f16.f32 {r}, {v};", r = out(reg16) r, v = in(reg32) v);
    r
}

#[inline(always)]
fn inv_sqrt(x: f32) -> f32 {
    1.0 / math::sqrtf(x)
}

/// Quantize the 32 values held one per lane into the 40-byte `ActQ8` block `dst` (same layout and rounding as
/// `quantize_act_q8_f32`: `[d: f32, sum_q: i32, qs: [i8; 32]]`).
#[inline(always)]
pub(super) unsafe fn quant_warp(dst: *mut u8, v: f32, lane: u32) {
    let av = if v < 0.0 { -v } else { v };
    let amax = warp_max(av);
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let sc = v * id;
    let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
    if qi > 127 {
        qi = 127;
    } else if qi < -127 {
        qi = -127;
    }
    let sum_q = warp_sum(qi as f32) as i32;
    if lane == 0 {
        *(dst as *mut f32) = d;
        *(dst.add(4) as *mut i32) = sum_q;
    }
    *dst.add(8 + lane as usize) = (qi as i8) as u8;
}

// ------------------------------------------------------------------------------------------------
// Hyper-connections
// ------------------------------------------------------------------------------------------------

/// Group RMS norm of every `(row, stream)` of `x [rows, hc, d]` times `gamma [hc * d]`; also writes the `ActQ8`
/// quantization of `xn` to `xa` (`d` a multiple of 32). Launch: grid `(rows * hc)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_norm_f32(
    xn: *mut f32,
    xa: *mut u8,
    x: *const f32,
    gamma: *const f32,
    d: u32,
    hc: u32,
    eps: f32,
) {
    let red = smem_f32();
    let idx = _block_idx_x() as usize;
    let s = idx % hc as usize;
    let t = _thread_idx_x() as usize;
    let xp = x.add(idx * d as usize);
    let mut ss = 0.0f32;
    let mut i = t;
    while i < d as usize {
        let v = *xp.add(i);
        ss += v * v;
        i += 256;
    }
    let tot = block_sum(ss, red);
    let inv = inv_sqrt(tot / d as f32 + eps);
    // warp `w` handles the 32-element act blocks `w, w + 8, ...`, one element per lane
    let lane = (t & 31) as u32;
    let mut g = t >> 5;
    while g < d as usize / 32 {
        let i = g * 32 + lane as usize;
        let v = *xp.add(i) * inv * *gamma.add(s * d as usize + i);
        *xn.add(idx * d as usize + i) = v;
        quant_warp(xa.add((idx * (d as usize / 32) + g) * 40), v, lane);
        g += 8;
    }
}

/// `v` rows hold `[lo_dim | hc]` (`v_stride` floats): `lo = silu(v / hc)`, `injw = 2 sigmoid(v_inj / hc)`.
/// Launch: grid `(rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_act_f32(
    lo: *mut f32,
    la: *mut u8,
    injw: *mut f32,
    v: *const f32,
    lo_dim: u32,
    hc: u32,
    v_stride: u32,
    inv_hc: f32,
) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    // warp `w` quantizes the act blocks `w, w + 8, ...` (`lo_dim` a multiple of 32)
    let lane = (t & 31) as u32;
    let mut g = t >> 5;
    while g < lo_dim as usize / 32 {
        let i = g * 32 + lane as usize;
        let val = math::silu_one(*v.add(row * v_stride as usize + i) * inv_hc);
        *lo.add(row * lo_dim as usize + i) = val;
        quant_warp(la.add((row * (lo_dim as usize / 32) + g) * 40), val, lane);
        g += 8;
    }
    if t < hc as usize {
        let x = *v.add(row * v_stride as usize + lo_dim as usize + t) * inv_hc;
        *injw.add(row * hc as usize + t) = 2.0 * math::sigmoid_one(x);
    }
}

/// `out[row, i] = mean_s xn[row, s, i] * sigmoid(gate[row, s, i])`. Launch: grid `(ceil(d / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_mix_f32(
    out: *mut f32,
    oa: *mut u8,
    xn: *const f32,
    gate: *const f32,
    d: u32,
    hc: u32,
) {
    // `d` is a multiple of 32, so a warp is either fully inside or fully outside `d`
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= d as usize {
        return;
    }
    let row = _block_idx_y() as usize;
    let mut acc = 0.0f32;
    let mut s = 0usize;
    while s < hc as usize {
        let o = (row * hc as usize + s) * d as usize + i;
        acc += *xn.add(o) * math::sigmoid_one(*gate.add(o));
        s += 1;
    }
    let v = acc / hc as f32;
    *out.add(row * d as usize + i) = v;
    quant_warp(oa.add((row * (d as usize / 32) + i / 32) * 40), v, (_thread_idx_x() & 31) as u32);
}

/// `res[row, s, i] += blk[row, i] * w[row, s]`. Launch: grid `(ceil(d / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_combine_f32(res: *mut f32, blk: *const f32, w: *const f32, d: u32, hc: u32) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= d as usize {
        return;
    }
    let row = _block_idx_y() as usize;
    let b = *blk.add(row * d as usize + i);
    let mut s = 0usize;
    while s < hc as usize {
        *res.add((row * hc as usize + s) * d as usize + i) += b * *w.add(row * hc as usize + s);
        s += 1;
    }
}

/// [`q4_hc_combine_f32`] for the FFN branch: `blk` plus the gated shared expert, `res[row, s, i] += (blk[row, i] +
/// sigmoid(sg[row]) * sh[row, i]) * w[row, s]`. Launch: grid `(ceil(d / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_combine2_f32(
    res: *mut f32,
    blk: *const f32,
    sh: *const f32,
    sg: *const f32,
    w: *const f32,
    d: u32,
    hc: u32,
) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= d as usize {
        return;
    }
    let row = _block_idx_y() as usize;
    let b = *blk.add(row * d as usize + i) + math::sigmoid_one(*sg.add(row)) * *sh.add(row * d as usize + i);
    let mut s = 0usize;
    while s < hc as usize {
        *res.add((row * hc as usize + s) * d as usize + i) += b * *w.add(row * hc as usize + s);
        s += 1;
    }
}

/// `res[row, s, :] = emb[row, :]`. Launch: grid `(ceil(d / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_embed_rep_f32(res: *mut f32, emb: *const f32, d: u32, hc: u32) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= d as usize {
        return;
    }
    let row = _block_idx_y() as usize;
    let v = *emb.add(row * d as usize + i);
    let mut s = 0usize;
    while s < hc as usize {
        *res.add((row * hc as usize + s) * d as usize + i) = v;
        s += 1;
    }
}

// ------------------------------------------------------------------------------------------------
// PLE (n-gram embedding injection)
// ------------------------------------------------------------------------------------------------

/// Gate and norms of the PLE layer. `key [rows, hc*d]`, `value [rows, d]`, `hidden [rows, hc*d]`.
/// Writes `gated [rows, hc*d]` (`sigmoid(signed_sqrt(<knorm, qnorm> / sqrt(d))) * value`) and
/// `normed = group_rms(gated) * nc`. Launch: grid `(rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_ple_pre_f32(
    gated: *mut f32,
    normed: *mut f32,
    key: *const f32,
    value: *const f32,
    hidden: *const f32,
    nk: *const f32,
    nq: *const f32,
    nc: *const f32,
    d: u32,
    hc: u32,
    eps: f32,
) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let du = d as usize;
    let mut s = 0usize;
    while s < hc as usize {
        let kp = key.add(row * hc as usize * du + s * du);
        let hp = hidden.add(row * hc as usize * du + s * du);
        let mut sk = 0.0f32;
        let mut sq = 0.0f32;
        let mut i = t;
        while i < du {
            let a = *kp.add(i);
            let b = *hp.add(i);
            sk += a * a;
            sq += b * b;
            i += 256;
        }
        let sk = block_sum(sk, red);
        let sq = block_sum(sq, red);
        let ik = inv_sqrt(sk / d as f32 + eps);
        let iq = inv_sqrt(sq / d as f32 + eps);
        let mut dot = 0.0f32;
        i = t;
        while i < du {
            let a = *kp.add(i) * ik * *nk.add(s * du + i);
            let b = *hp.add(i) * iq * *nq.add(s * du + i);
            dot += a * b;
            i += 256;
        }
        let dot = block_sum(dot, red) * inv_sqrt(d as f32);
        let mag = math::sqrtf(if dot.abs() > 1e-6 { dot.abs() } else { 1e-6 });
        let sg = if dot > 0.0 {
            1.0
        } else if dot < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = math::sigmoid_one(sg * mag);
        let go = gated.add(row * hc as usize * du + s * du);
        let mut sg2 = 0.0f32;
        i = t;
        while i < du {
            let g = gate * *value.add(row * du + i);
            *go.add(i) = g;
            sg2 += g * g;
            i += 256;
        }
        let sg2 = block_sum(sg2, red);
        let ig = inv_sqrt(sg2 / d as f32 + eps);
        let no = normed.add(row * hc as usize * du + s * du);
        i = t;
        while i < du {
            *no.add(i) = *go.add(i) * ig * *nc.add(s * du + i);
            i += 256;
        }
        s += 1;
    }
}

/// Dilated depthwise causal conv (taps `w [c, k]`, dilation `dil`) over `normed` with history
/// `hist [(k-1)*dil, c]` (oldest first), silu, and the residual add `res += gated + conv`.
/// Launch: grid `(ceil(c / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_ple_conv_f32(
    res: *mut f32,
    gated: *const f32,
    normed: *const f32,
    hist: *const f32,
    w: *const f32,
    c_dim: u32,
    k: u32,
    dil: u32,
) {
    let c = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if c >= c_dim as usize {
        return;
    }
    let t = _block_idx_y() as isize;
    let hlen = ((k - 1) * dil) as isize;
    let mut acc = 0.0f32;
    let mut j = 0usize;
    while j < k as usize {
        let u = t - ((k as usize - 1 - j) as isize) * dil as isize;
        let x = if u >= 0 {
            *normed.add(u as usize * c_dim as usize + c)
        } else {
            *hist.add((hlen + u) as usize * c_dim as usize + c)
        };
        acc += *w.add(c * k as usize + j) * x;
        j += 1;
    }
    let o = t as usize * c_dim as usize + c;
    *res.add(o) += *gated.add(o) + math::silu_one(acc);
}

/// New PLE conv history: the last `(k-1)*dil` rows of `[hist; normed]`. Launch: grid `(ceil(c / 256))`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_ple_hist_f32(
    hist: *mut f32,
    normed: *const f32,
    rows: u32,
    c_dim: u32,
    hlen: u32,
) {
    let c = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if c >= c_dim as usize {
        return;
    }
    let mut r = 0isize;
    while r < hlen as isize {
        let u = rows as isize - hlen as isize + r;
        let v = if u >= 0 {
            *normed.add(u as usize * c_dim as usize + c)
        } else {
            *hist.add((hlen as isize + u) as usize * c_dim as usize + c)
        };
        *hist.add(r as usize * c_dim as usize + c) = v;
        r += 1;
    }
}

// ------------------------------------------------------------------------------------------------
// Gated DeltaNet
// ------------------------------------------------------------------------------------------------

/// Causal depthwise conv (k taps, `w [c, k]`) + silu over the first `c_dim` columns of `x` (row stride
/// `stride`), history `state [c, k-1]` (oldest first). Launch: grid `(ceil(c / 128), rows)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_gdn_conv_f32(
    out: *mut f32,
    x: *const f32,
    w: *const f32,
    state: *mut f32,
    c_dim: u32,
    k: u32,
    stride: u32,
    update: u32,
) {
    let c = _block_idx_x() as usize * 128 + _thread_idx_x() as usize;
    if c >= c_dim as usize {
        return;
    }
    let t = _block_idx_y() as isize;
    let hist = k as isize - 1;
    let mut acc = 0.0f32;
    let mut j = 0isize;
    while j < k as isize {
        let u = t - hist + j;
        let v = if u >= 0 {
            *x.add(u as usize * stride as usize + c)
        } else {
            *state.add(c * hist as usize + (hist + u) as usize)
        };
        acc += *w.add(c * k as usize + j as usize) * v;
        j += 1;
    }
    *out.add(t as usize * c_dim as usize + c) = math::silu_one(acc);
    if update != 0 {
        // single-row step (`update` = 1, grid `y = 1`): shift this channel's history in place. Only this thread
        // touches channel `c`, and it has already read all of it.
        let mut r = 0isize;
        while r < hist {
            let u = 1 - hist + r;
            let v = if u >= 0 {
                *x.add(u as usize * stride as usize + c)
            } else {
                *state.add(c * hist as usize + (hist + u) as usize)
            };
            *state.add(c * hist as usize + r as usize) = v;
            r += 1;
        }
    }
}

/// New conv state (the last `k-1` inputs). Launch: grid `(ceil(c / 128))`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_gdn_conv_state_f32(
    state: *mut f32,
    x: *const f32,
    rows: u32,
    c_dim: u32,
    k: u32,
    stride: u32,
) {
    let c = _block_idx_x() as usize * 128 + _thread_idx_x() as usize;
    if c >= c_dim as usize {
        return;
    }
    let hist = k as isize - 1;
    let mut r = 0isize;
    while r < hist {
        let u = rows as isize - hist + r;
        let v = if u >= 0 {
            *x.add(u as usize * stride as usize + c)
        } else {
            *state.add(c * hist as usize + (hist + u) as usize)
        };
        *state.add(c * hist as usize + r as usize) = v;
        r += 1;
    }
}

const GK: usize = 128;

/// Gated delta rule over `rows` tokens. `qkv` rows hold `[q (nk*128) | k (nk*128) | v (nv*128)]` after conv+silu
/// (`qkv_stride` floats), `ba` rows `[beta (nv) | alpha (nv)]` (`ba_stride`), `a_neg [nv]` (negative), `dt [nv]`.
/// State `[nv, 128 (v), 128 (k)]` f32 in place. Value head `hv` reads key head `hv % nk` (tiled, as the GGUF stores it).
/// Launch: grid `(nv, 128 / 32)`, block 32 (lane = value row within the chunk).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_gdn_scan_f32(
    y: *mut f32,
    qkv: *const f32,
    ba: *const f32,
    a_neg: *const f32,
    dt: *const f32,
    state: *mut f32,
    rows: u32,
    nk: u32,
    nv: u32,
    qkv_stride: u32,
    ba_stride: u32,
) {
    let hv = _block_idx_x() as usize;
    let vi = _block_idx_y() as usize * 32 + (_thread_idx_x() as usize & 31);
    // GGUF value heads are stored tiled (llama.cpp `iv % n_k_heads`), not interleaved.
    let kh = hv % nk as usize;
    let sp = state.add((hv * GK + vi) * GK);
    let mut s = [0.0f32; GK];
    let mut i = 0usize;
    while i < GK {
        s[i] = *sp.add(i);
        i += 1;
    }
    let key_off = nk as usize * GK;
    let val_off = 2 * key_off;
    let mut t = 0usize;
    while t < rows as usize {
        let base = qkv.add(t * qkv_stride as usize);
        let qp = base.add(kh * GK);
        let kp = base.add(key_off + kh * GK);
        let mut sq = 0.0f32;
        let mut sk = 0.0f32;
        i = 0;
        while i < GK {
            let a = *qp.add(i);
            let b = *kp.add(i);
            sq += a * a;
            sk += b * b;
            i += 1;
        }
        let qs = inv_sqrt(sq + 1e-6) * inv_sqrt(GK as f32);
        let ks = inv_sqrt(sk + 1e-6);
        let bap = ba.add(t * ba_stride as usize);
        let beta = math::sigmoid_one(*bap.add(hv));
        let g = *a_neg.add(hv) * math::softplus_one(*bap.add(nv as usize + hv) + *dt.add(hv));
        let decay = math::expf(g);
        let mut kv = 0.0f32;
        i = 0;
        while i < GK {
            kv += s[i] * *kp.add(i) * ks;
            i += 1;
        }
        let delta = (*base.add(val_off + hv * GK + vi) - decay * kv) * beta;
        let mut o = 0.0f32;
        i = 0;
        while i < GK {
            let kk = *kp.add(i) * ks;
            let ns = decay * s[i] + delta * kk;
            s[i] = ns;
            o += ns * *qp.add(i) * qs;
            i += 1;
        }
        *y.add(t * (nv as usize * GK) + hv * GK + vi) = o;
        t += 1;
    }
    i = 0;
    while i < GK {
        *sp.add(i) = s[i];
        i += 1;
    }
}

/// `out[row, h, :] = rms(y[row, h, :]) * w * sigmoid(z[row, h, :])`, `z` rows at `z_off` of `z_stride`.
/// Launch: grid `(rows * heads)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_gdn_norm_f32(
    out: *mut f32,
    oa: *mut u8,
    y: *const f32,
    z: *const f32,
    w: *const f32,
    heads: u32,
    z_stride: u32,
    z_off: u32,
    eps: f32,
) {
    let red = smem_f32();
    let idx = _block_idx_x() as usize;
    let row = idx / heads as usize;
    let h = idx % heads as usize;
    let t = _thread_idx_x() as usize;
    let v = *y.add(idx * 128 + t);
    let ss = block_sum(v * v, red);
    let inv = inv_sqrt(ss / 128.0 + eps);
    let zz = *z.add(row * z_stride as usize + z_off as usize + h * 128 + t);
    let o = v * inv * *w.add(t) * math::sigmoid_one(zz);
    *out.add(idx * 128 + t) = o;
    quant_warp(oa.add((idx * 4 + (t >> 5)) * 40), o, (t & 31) as u32);
}

// ------------------------------------------------------------------------------------------------
// MoE
// ------------------------------------------------------------------------------------------------

/// Softmax over `n_exp` logits, top-`top_k` (ties -> lowest index), renormalised. Launch: grid `(rows)`, block 256
/// (`n_exp <= 256`, `top_k <= 16`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_route_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    n_exp: u32,
    top_k: u32,
    sgl: *mut f32,
    x: *const f32,
    sgw: *const f32,
    n_in: u32,
) {
    let sm = smem_f32();
    let red = sm;
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let l = if t < n_exp as usize { *logits.add(row * n_exp as usize + t) } else { f32::NEG_INFINITY };
    let mx = block_max(l, red);
    let e = if t < n_exp as usize { math::expf(l - mx) } else { 0.0 };
    let sum = block_sum(e, red);
    let p = e / sum;
    // `sel` marks chosen experts (stored in shared memory as flags after the reduction scratch).
    let flags = sm.add(64);
    *flags.add(t) = 0.0;
    _syncthreads();
    let mut tot = 0.0f32;
    let mut k = 0u32;
    while k < top_k {
        let v = if *flags.add(t) != 0.0 { -1.0 } else { p };
        let best = block_max(v, red);
        // lowest index among the maxima
        let cand = if v == best { t as f32 } else { 1.0e9 };
        let neg = block_max(-cand, red);
        let idx = (-neg) as usize;
        if t == idx {
            *flags.add(t) = 1.0;
            *ids.add(row * top_k as usize + k as usize) = idx as u32;
            *wts.add(row * top_k as usize + k as usize) = p;
        }
        tot += best;
        _syncthreads();
        k += 1;
    }
    _syncthreads();
    if t < top_k as usize {
        *wts.add(row * top_k as usize + t) /= tot;
    }
    // shared-expert gate logit `<x, sgw>` rides along (one fewer launch per layer)
    let mut sdot = 0.0f32;
    let mut i = t;
    while i < n_in as usize {
        sdot += *x.add(row * n_in as usize + i) * *sgw.add(i);
        i += 256;
    }
    let tot_s = block_sum(sdot, red);
    if t == 0 {
        *sgl.add(row) = tot_s;
    }
}

#[inline(always)]
unsafe fn row_dot(row: *const u8, x: *const f32, n_in: u32, ty: u32, lane: u32) -> f32 {
    let mut acc = 0.0f32;
    let mut e = lane;
    while e < n_in {
        acc += *x.add(e as usize) * math::dequant_gguf_elem(row, e as usize, ty);
        e += 32;
    }
    warp_sum(acc)
}

/// `mid[pair, i] = silu(gate_e[i] . x) * (up_e[i] . x)` for every `(row, k)` pair. `gptrs[e]` / `uptrs[e]` are the
/// device pointers of expert `e`'s `[n_ff, n_in]` gate / up weights. Launch: grid `(ceil(n_ff / 8), rows * top_k)`,
/// block 256 (one warp per output index).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_up_f32(
    mid: *mut f32,
    x: *const f32,
    ids: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    let pair = _block_idx_y() as usize;
    let tok = pair / top_k as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let i = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if i >= n_ff as usize {
        return;
    }
    let e = *ids.add(pair) as usize;
    let xr = x.add(tok * n_in as usize);
    let g =
        row_dot((*gptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyg)), xr, n_in, tyg, lane);
    let u =
        row_dot((*uptrs.add(e) as *const u8).add(i * math::gguf_row_bytes(n_in as usize, tyu)), xr, n_in, tyu, lane);
    if lane == 0 {
        *mid.add(pair * n_ff as usize + i) = math::silu_one(g) * u;
    }
}

/// `out[row, r] = sum_k w_k * (down_e_k[r] . mid[row, k])`. Launch: grid `(ceil(h / 8), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_f32(
    out: *mut f32,
    mid: *const f32,
    ids: *const u32,
    wts: *const f32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    let tok = _block_idx_y() as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let r = _block_idx_x() as usize * 8 + (t >> 5) as usize;
    if r >= h as usize {
        return;
    }
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let mut total = 0.0f32;
    let mut k = 0usize;
    while k < top_k as usize {
        let pair = tok * top_k as usize + k;
        let e = *ids.add(pair) as usize;
        let d = row_dot((*dptrs.add(e) as *const u8).add(r * rb), mid.add(pair * n_in as usize), n_in, ty, lane);
        total += d * *wts.add(pair);
        k += 1;
    }
    if lane == 0 {
        *out.add(tok * h as usize + r) = total;
    }
}

/// `out[row, i] += sigmoid(g[row]) * sh[row, i]` where `g` is the shared-expert gate logit. Launch: grid
/// `(ceil(n / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_shared_add_f32(out: *mut f32, sh: *const f32, g: *const f32, n: u32) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= n as usize {
        return;
    }
    let row = _block_idx_y() as usize;
    *out.add(row * n as usize + i) += math::sigmoid_one(*g.add(row)) * *sh.add(row * n as usize + i);
}

/// `out[i] = silu(gate[i]) * up[i]` over `[rows, n]` with `gu` rows holding `[gate | up]`... (`gate` / `up` are
/// separate buffers). Launch: grid `(ceil(n / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_silu_mul_f32(out: *mut f32, gate: *const f32, up: *const f32, n: u32) {
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= n as usize {
        return;
    }
    let row = _block_idx_y() as usize;
    let o = row * n as usize + i;
    *out.add(o) = math::silu_one(*gate.add(o)) * *up.add(o);
}

/// Row dot product `out[row] = a[row] . b` (`b` a single vector). Launch: grid `(rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_rowdot_f32(out: *mut f32, a: *const f32, b: *const f32, n: u32) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let mut s = 0.0f32;
    let mut i = _thread_idx_x() as usize;
    while i < n as usize {
        s += *a.add(row * n as usize + i) * *b.add(i);
        i += 256;
    }
    let tot = block_sum(s, red);
    if _thread_idx_x() == 0 {
        *out.add(row) = tot;
    }
}

// ------------------------------------------------------------------------------------------------
// Attention
// ------------------------------------------------------------------------------------------------

/// Q/K RMS-norm + neox RoPE (first `rot` dims) + KV-cache write. `qfull` rows: `n_head * [q | gate]` (`2 * hd` per
/// head), `kproj` / `vproj` rows: `n_kv * hd`. `cs [rows, rot]` holds `cos[0..rot/2] | sin[0..rot/2]`.
/// K / V are stored as f16 at `kc/vc[(pos0 + row) * n_kv * hd + ...]`. Launch: grid `(rows, n_head + 2 * n_kv)`,
/// block 256 (`hd = 256`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_attn_prep_f32(
    qout: *mut f32,
    kc: *mut u16,
    vc: *mut u16,
    qfull: *const f32,
    kproj: *const f32,
    vproj: *const f32,
    qw: *const f32,
    kw: *const f32,
    cs: *const f32,
    dpos: *const u32,
    n_head: u32,
    n_kv: u32,
    hd: u32,
    rot: u32,
    eps: f32,
) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let hdu = hd as usize;
    let pos = *dpos as usize + row;
    if h >= (n_head + n_kv) as usize {
        // V head: plain copy to the cache
        let j = h - (n_head + n_kv) as usize;
        let v = *vproj.add(row * n_kv as usize * hdu + j * hdu + t);
        *vc.add(pos * n_kv as usize * hdu + j * hdu + t) = f2h(v);
        return;
    }
    let is_q = h < n_head as usize;
    let src = if is_q {
        qfull.add(row * n_head as usize * 2 * hdu + h * 2 * hdu)
    } else {
        kproj.add(row * n_kv as usize * hdu + (h - n_head as usize) * hdu)
    };
    let w = if is_q { qw } else { kw };
    let x = *src.add(t);
    let ss = block_sum(x * x, red);
    let inv = inv_sqrt(ss / hd as f32 + eps);
    let xn = x * inv * *w.add(t);
    // neox rope: pairs (i, i + rot/2) for i < rot/2
    let half = (rot / 2) as usize;
    let mut y = xn;
    let sm = red.add(32);
    *sm.add(t) = xn;
    _syncthreads();
    if t < rot as usize {
        let (c, s) = if t < half {
            (*cs.add(row * rot as usize + t), *cs.add(row * rot as usize + half + t))
        } else {
            (*cs.add(row * rot as usize + t - half), *cs.add(row * rot as usize + t))
        };
        if t < half {
            y = xn * c - *sm.add(t + half) * s;
        } else {
            y = xn * c + *sm.add(t - half) * s;
        }
    }
    if is_q {
        *qout.add(row * n_head as usize * hdu + h * hdu + t) = y;
    } else {
        let j = h - n_head as usize;
        *kc.add(pos * n_kv as usize * hdu + j * hdu + t) = f2h(y);
    }
}

/// Gated GQA attention, `hd = 256`: one block (4 warps, lane owns 8 dims) per `(row, head)`. Keys come from
/// `sel[row, 0..n_sel]` (position, `-1` = skip) when `sel` is non-null, else `0..=pos0+row`; `pos0 = *dpos + row0`
/// (the chunk start lives in device memory so decode steps can be CUDA-graph replayed).
/// `out[row, h, :] = softmax(q k^T / sqrt(hd)) v * sigmoid(gate)`. Launch: grid `(rows, n_head)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_attn_f32(
    out: *mut f32,
    q: *const f32,
    qfull: *const f32,
    kc: *const u16,
    vc: *const u16,
    sel: *const i32,
    n_sel: u32,
    dpos: *const u32,
    row0: u32,
    n_head: u32,
    n_kv: u32,
    scale: f32,
) {
    const HD: usize = 256;
    let sm = smem_f32();
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let j = h / (n_head / n_kv) as usize;
    let kv_stride = n_kv as usize * HD;
    let qp = q.add(row * n_head as usize * HD + h * HD + lane * 8);
    let mut qv = [0.0f32; 8];
    let mut i = 0;
    while i < 8 {
        qv[i] = *qp.add(i) * scale;
        i += 1;
    }
    let pos = (*dpos + row0) as usize + row;
    let nk = if sel.is_null() { pos + 1 } else { n_sel as usize };
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut acc = [0.0f32; 8];
    let mut idx = warp;
    while idx < nk {
        let kpos = if sel.is_null() { idx as i32 } else { *sel.add(row * n_sel as usize + idx) };
        if kpos >= 0 {
            let kb = kc.add(kpos as usize * kv_stride + j * HD + lane * 8);
            let mut d = 0.0f32;
            i = 0;
            while i < 8 {
                d += qv[i] * h2f(*kb.add(i));
                i += 1;
            }
            let s = warp_sum(d);
            let mn = if s > m { s } else { m };
            let corr = math::expf(m - mn);
            let p = math::expf(s - mn);
            l = l * corr + p;
            let vb = vc.add(kpos as usize * kv_stride + j * HD + lane * 8);
            i = 0;
            while i < 8 {
                acc[i] = acc[i] * corr + p * h2f(*vb.add(i));
                i += 1;
            }
            m = mn;
        }
        idx += 4;
    }
    // combine the 4 warps: smem layout [warp][m, l, acc[256]]
    let base = sm.add(warp * (HD + 2));
    if lane == 0 {
        *base = m;
        *base.add(1) = l;
    }
    i = 0;
    while i < 8 {
        *base.add(2 + lane * 8 + i) = acc[i];
        i += 1;
    }
    _syncthreads();
    let mut mm = f32::NEG_INFINITY;
    let mut w = 0;
    while w < 4 {
        let x = *sm.add(w * (HD + 2));
        if x > mm {
            mm = x;
        }
        w += 1;
    }
    let mut dd = tid;
    while dd < HD {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        w = 0;
        while w < 4 {
            let b = sm.add(w * (HD + 2));
            let wm = *b;
            if wm > f32::NEG_INFINITY {
                let c = math::expf(wm - mm);
                den += *b.add(1) * c;
                num += *b.add(2 + dd) * c;
            }
            w += 1;
        }
        let gate = *qfull.add(row * n_head as usize * 2 * HD + h * 2 * HD + HD + dd);
        *out.add(row * n_head as usize * HD + h * HD + dd) = num / den * math::sigmoid_one(gate);
        dd += 128;
    }
}

/// `out[row, h, :] *= sigmoid(gate)` where the gate lives in the packed `qfull[row, h, 0..2*256] = [q | gate]`.
/// Launch: grid `(rows, n_head)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_attn_gate_f32(out: *mut f32, qfull: *const f32, n_head: u32) {
    const HD: usize = 256;
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let g = *qfull.add(row * n_head as usize * 2 * HD + h * 2 * HD + HD + t);
    let o = out.add(row * n_head as usize * HD + h * HD + t);
    *o *= math::sigmoid_one(g);
}

// ------------------------------------------------------------------------------------------------
// LFM2 (`lfm2` / `lfm2moe`): gated short convolution, ungated qk-norm attention, sigmoid + bias top-k router
// ------------------------------------------------------------------------------------------------

/// LFM2 gated short conv over `rows` consecutive tokens of one sequence. `bcx` rows are `[B | C | X]` (`h` each);
/// `bx = B * X`; `y[t, d] = C[t, d] * (bias[d] + sum_j w[d, j] * bx[t - (L - 1) + j, d])` where the first `L - 1` taps of
/// the first rows come from `state [(L - 1), h]` (the previous `bx` values, oldest first). `w [h, L]`, `bias` may be null.
/// Launch: grid `(ceil(h / 256), rows)`, block 256. Run [`l2_shortconv_state_f32`] afterwards.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn l2_shortconv_f32(
    y: *mut f32,
    bcx: *const f32,
    w: *const f32,
    bias: *const f32,
    state: *const f32,
    h: u32,
    l_cache: u32,
) {
    let d = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize;
    let t = _block_idx_y() as i64;
    let hu = h as usize;
    if d >= hu {
        return;
    }
    let l = l_cache as i64;
    let mut acc = if bias.is_null() { 0.0f32 } else { *bias.add(d) };
    let mut j = 0i64;
    while j < l {
        let tau = t - (l - 1) + j;
        let bx = if tau >= 0 {
            let r = bcx.add(tau as usize * 3 * hu);
            *r.add(d) * *r.add(2 * hu + d)
        } else {
            *state.add((tau + l - 1) as usize * hu + d)
        };
        acc += *w.add(d * l as usize + j as usize) * bx;
        j += 1;
    }
    *y.add(t as usize * hu + d) = *bcx.add(t as usize * 3 * hu + hu + d) * acc;
}

/// Roll the short-conv history forward past `rows` tokens: `state[k]` becomes `bx` of token `rows - (L - 1) + k`
/// (or the old `state[k + rows]` when that token precedes the chunk). Launch: grid `(ceil(h / 256), 1)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn l2_shortconv_state_f32(
    state: *mut f32,
    bcx: *const f32,
    rows: u32,
    h: u32,
    l_cache: u32,
) {
    let d = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize;
    let hu = h as usize;
    if d >= hu {
        return;
    }
    let l1 = l_cache as i64 - 1;
    let mut k = 0i64;
    while k < l1 {
        let tau = rows as i64 - l1 + k;
        let v = if tau >= 0 {
            let r = bcx.add(tau as usize * 3 * hu);
            *r.add(d) * *r.add(2 * hu + d)
        } else {
            *state.add((k + rows as i64) as usize * hu + d)
        };
        *state.add(k as usize * hu + d) = v;
        k += 1;
    }
}

/// Ungated attention prep (`hd` = block size, e.g. 64): per-head Q/K RMS-norm + neox RoPE (first `rot` dims) + f16 KV
/// write at `kc/vc[(*dpos + row) * n_kv * hd + ..]`. `qp [rows, n_head * hd]`, `kproj` / `vproj [rows, n_kv * hd]`,
/// `cs [rows, rot]` = `cos | sin` halves. Launch: grid `(rows, n_head + 2 * n_kv)`, block `hd`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn l2_attn_prep_f32(
    qout: *mut f32,
    kc: *mut u16,
    vc: *mut u16,
    qp: *const f32,
    kproj: *const f32,
    vproj: *const f32,
    qw: *const f32,
    kw: *const f32,
    cs: *const f32,
    dpos: *const u32,
    n_head: u32,
    n_kv: u32,
    hd: u32,
    rot: u32,
    eps: f32,
) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let hdu = hd as usize;
    let pos = *dpos as usize + row;
    if h >= (n_head + n_kv) as usize {
        let j = h - (n_head + n_kv) as usize;
        let v = *vproj.add(row * n_kv as usize * hdu + j * hdu + t);
        *vc.add(pos * n_kv as usize * hdu + j * hdu + t) = f2h(v);
        return;
    }
    let is_q = h < n_head as usize;
    let src = if is_q {
        qp.add(row * n_head as usize * hdu + h * hdu)
    } else {
        kproj.add(row * n_kv as usize * hdu + (h - n_head as usize) * hdu)
    };
    let w = if is_q { qw } else { kw };
    let x = *src.add(t);
    let ss = block_sum(x * x, red);
    let inv = inv_sqrt(ss / hd as f32 + eps);
    let xn = x * inv * *w.add(t);
    let half = (rot / 2) as usize;
    let mut y = xn;
    let sm = red.add(32);
    *sm.add(t) = xn;
    _syncthreads();
    if t < rot as usize {
        let (c, s) = if t < half {
            (*cs.add(row * rot as usize + t), *cs.add(row * rot as usize + half + t))
        } else {
            (*cs.add(row * rot as usize + t - half), *cs.add(row * rot as usize + t))
        };
        if t < half {
            y = xn * c - *sm.add(t + half) * s;
        } else {
            y = xn * c + *sm.add(t - half) * s;
        }
    }
    if is_q {
        *qout.add(row * n_head as usize * hdu + h * hdu + t) = y;
    } else {
        let j = h - n_head as usize;
        *kc.add(pos * n_kv as usize * hdu + j * hdu + t) = f2h(y);
    }
}

/// Ungated GQA decode attention over the contiguous f16 cache for `hd` in {64, 128}: one block (4 warps, lane owns
/// `hd / 32` dims) per `(row, head)`; row `r` attends to positions `0..=*dpos + r`. No shared scratch buffers, so
/// several sequences can run it concurrently. `out[row, h, :] = softmax(q k^T * scale) v`.
/// Launch: grid `(rows, n_head)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn l2_attn_f32(
    out: *mut f32,
    q: *const f32,
    kc: *const u16,
    vc: *const u16,
    dpos: *const u32,
    n_head: u32,
    n_kv: u32,
    hd: u32,
    scale: f32,
) {
    let sm = smem_f32();
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let tid = _thread_idx_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let hdu = hd as usize;
    let dpl = hdu / 32;
    let j = h / (n_head / n_kv) as usize;
    let kv_stride = n_kv as usize * hdu;
    let qp = q.add(row * n_head as usize * hdu + h * hdu + lane * dpl);
    let mut qv = [0.0f32; 4];
    let mut i = 0;
    while i < dpl {
        qv[i] = *qp.add(i) * scale;
        i += 1;
    }
    let pos = *dpos as usize + row;
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut acc = [0.0f32; 4];
    let mut idx = warp;
    while idx <= pos {
        let kb = kc.add(idx * kv_stride + j * hdu + lane * dpl);
        let mut d = 0.0f32;
        i = 0;
        while i < dpl {
            d += qv[i] * h2f(*kb.add(i));
            i += 1;
        }
        let s = warp_sum(d);
        let mn = if s > m { s } else { m };
        let corr = math::expf(m - mn);
        let p = math::expf(s - mn);
        l = l * corr + p;
        let vb = vc.add(idx * kv_stride + j * hdu + lane * dpl);
        i = 0;
        while i < dpl {
            acc[i] = acc[i] * corr + p * h2f(*vb.add(i));
            i += 1;
        }
        m = mn;
        idx += 4;
    }
    let base = sm.add(warp * (hdu + 2));
    if lane == 0 {
        *base = m;
        *base.add(1) = l;
    }
    i = 0;
    while i < dpl {
        *base.add(2 + lane * dpl + i) = acc[i];
        i += 1;
    }
    _syncthreads();
    let mut mm = f32::NEG_INFINITY;
    let mut w = 0;
    while w < 4 {
        let x = *sm.add(w * (hdu + 2));
        if x > mm {
            mm = x;
        }
        w += 1;
    }
    let mut dd = tid;
    while dd < hdu {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        w = 0;
        while w < 4 {
            let b = sm.add(w * (hdu + 2));
            let wm = *b;
            if wm > f32::NEG_INFINITY {
                let c = math::expf(wm - mm);
                den += *b.add(1) * c;
                num += *b.add(2 + dd) * c;
            }
            w += 1;
        }
        *out.add(row * n_head as usize * hdu + h * hdu + dd) = num / den;
        dd += 128;
    }
}

/// Sigmoid router: `p = sigmoid(logit)`, experts are picked by `p + bias`, the weights are the unbiased `p`
/// (optionally normalised over the selected set, then multiplied by `scale` when non-zero). `bias` may be null,
/// `n_exp <= 256`. Launch: grid `(rows, 1)`, block 32.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn l2_route_f32(
    ids: *mut u32,
    wts: *mut f32,
    logits: *const f32,
    bias: *const f32,
    n_exp: u32,
    top_k: u32,
    norm: u32,
    scale: f32,
    sigmoid: u32,
) {
    let row = _block_idx_x() as usize;
    let lane = _thread_idx_x() as usize;
    let lg = logits.add(row * n_exp as usize);
    let mut p = [0.0f32; 8];
    let mut rk = [f32::NEG_INFINITY; 8];
    let mut i = 0usize;
    let mut mx = f32::NEG_INFINITY;
    if sigmoid == 0 {
        while i < 8 {
            let e = lane + 32 * i;
            if e < n_exp as usize {
                let l = *lg.add(e);
                if l > mx {
                    mx = l;
                }
            }
            i += 1;
        }
        mx = warp_max(mx);
        i = 0;
    }
    let mut den = 0.0f32;
    while i < 8 {
        let e = lane + 32 * i;
        if e < n_exp as usize {
            if sigmoid != 0 {
                p[i] = math::sigmoid_one(*lg.add(e));
            } else {
                p[i] = math::expf(*lg.add(e) - mx);
                den += p[i];
            }
            rk[i] = p[i] + if bias.is_null() { 0.0 } else { *bias.add(e) };
        }
        i += 1;
    }
    if sigmoid == 0 {
        let inv = 1.0 / warp_sum(den);
        i = 0;
        while i < 8 {
            p[i] *= inv;
            rk[i] *= inv;
            i += 1;
        }
    }
    let mut total = 0.0f32;
    let mut k = 0u32;
    while k < top_k {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = 1.0e9f32;
        i = 0;
        while i < 8 {
            if rk[i] > bv {
                bv = rk[i];
                bi = (lane + 32 * i) as f32;
            }
            i += 1;
        }
        let gm = warp_max(bv);
        let cand = if bv == gm { bi } else { 1.0e9f32 };
        let g = (-warp_max(-cand)) as usize;
        let (owner, slot) = (g & 31, g >> 5);
        let mut pv = 0.0f32;
        i = 0;
        while i < 8 {
            if lane == owner && i == slot {
                pv = p[i];
                rk[i] = f32::NEG_INFINITY;
            }
            i += 1;
        }
        let pv = warp_sum(pv);
        if lane == 0 {
            *ids.add(row * top_k as usize + k as usize) = g as u32;
            *wts.add(row * top_k as usize + k as usize) = pv;
        }
        total += pv;
        k += 1;
    }
    if lane == 0 {
        let denom = if norm != 0 {
            if total > 1e-12 {
                total
            } else {
                1e-12
            }
        } else {
            1.0
        };
        let mut k = 0usize;
        while k < top_k as usize {
            let mut wv = *wts.add(row * top_k as usize + k) / denom;
            if scale != 0.0 {
                wv *= scale;
            }
            *wts.add(row * top_k as usize + k) = wv;
            k += 1;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// QSA indexer
// ------------------------------------------------------------------------------------------------

/// Indexer query: `iq [rows, nh, 128]` RMS-normed with `qw` and roped (first `rot` dims, neox). Launch: grid
/// `(rows, nh)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_idx_q_f32(
    iq: *mut f32,
    qw: *const f32,
    cs: *const f32,
    nh: u32,
    rot: u32,
    eps: f32,
) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let p = iq.add(row * nh as usize * 128 + h * 128);
    let x = *p.add(t);
    let ss = block_sum(x * x, red);
    let xn = x * inv_sqrt(ss / 128.0 + eps) * *qw.add(t);
    let sm = red.add(32);
    *sm.add(t) = xn;
    _syncthreads();
    let half = (rot / 2) as usize;
    let mut y = xn;
    if t < rot as usize {
        if t < half {
            y = xn * *cs.add(row * rot as usize + t) - *sm.add(t + half) * *cs.add(row * rot as usize + half + t);
        } else {
            y = xn * *cs.add(row * rot as usize + t - half) + *sm.add(t - half) * *cs.add(row * rot as usize + t);
        }
    }
    *p.add(t) = y;
}

/// Store the raw indexer keys of `rows` tokens at `raw[(pos0 + row) * 128]`. Launch: grid `(rows)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_idx_store_f32(raw: *mut f32, k: *const f32, dpos: *const u32) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    *raw.add((*dpos as usize + row) * 128 + t) = *k.add(row * 128 + t);
}

/// Pooled key of group `g0 + b`: mean of `ratio` raw keys, RMS-normed with `kw`, roped at the group start position
/// (`cs` row `b`). Writes `pooled[(g0 + b) * 128]`. Launch: grid `(n_groups)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_idx_pool_f32(
    pooled: *mut f32,
    raw: *const f32,
    kw: *const f32,
    cs: *const f32,
    dpos: *const u32,
    m: u32,
    ratio: u32,
    rot: u32,
    eps: f32,
) {
    let red = smem_f32();
    let b = _block_idx_x() as usize;
    let p0 = *dpos as usize;
    // groups completed by the chunk `[p0, p0 + m)`; surplus blocks of a statically-sized grid exit
    let g0 = p0 / ratio as usize;
    if b >= (p0 + m as usize) / ratio as usize - g0 {
        return;
    }
    let g = g0 + b;
    let t = _thread_idx_x() as usize;
    let mut s = 0.0f32;
    let mut r = 0usize;
    while r < ratio as usize {
        s += *raw.add((g * ratio as usize + r) * 128 + t);
        r += 1;
    }
    let mean = s / ratio as f32;
    let ss = block_sum(mean * mean, red);
    let xn = mean * inv_sqrt(ss / 128.0 + eps) * *kw.add(t);
    let sm = red.add(32);
    *sm.add(t) = xn;
    _syncthreads();
    let half = (rot / 2) as usize;
    let mut y = xn;
    if t < rot as usize {
        if t < half {
            y = xn * *cs.add(b * rot as usize + t) - *sm.add(t + half) * *cs.add(b * rot as usize + half + t);
        } else {
            y = xn * *cs.add(b * rot as usize + t - half) + *sm.add(t - half) * *cs.add(b * rot as usize + t);
        }
    }
    *pooled.add(g * 128 + t) = y;
}

#[inline(always)]
unsafe fn ld_f4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    core::arch::asm!(
        "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) p,
        options(readonly, nostack),
    );
    [a, b, c, d]
}

/// Indexer scores for many rows at once: `scratch[row, g] = sum_h relu(iq[row, h] . pooled[g]) / sqrt(128)` for every
/// complete group `g < ng(row)`. One thread per group, the row's query heads staged in shared memory (`nh <= 8`).
/// Launch: grid `(ceil(ng_max_active / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_idx_score_f32(
    scratch: *mut f32,
    iq: *const f32,
    pooled: *const f32,
    dpos: *const u32,
    row0: u32,
    nh: u32,
    ng_max: u32,
    ratio: u32,
) {
    let sm = smem_f32();
    let row = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let pos = (*dpos + row0) as usize + row;
    let ng = (pos + 1) / ratio as usize;
    let gb = _block_idx_x() as usize * 256;
    if gb >= ng {
        return;
    }
    let nq = nh as usize * 128;
    let mut i = t;
    while i < nq {
        *sm.add(i) = *iq.add(row * nq + i);
        i += 256;
    }
    _syncthreads();
    let g = gb + t;
    if g < ng {
        let kp = pooled.add(g * 128);
        let mut acc = [0.0f32; 8];
        let mut d4 = 0usize;
        while d4 < 32 {
            let k = ld_f4(kp.add(d4 * 4));
            un!(h < nh as usize => {
                let q = sm.add(h * 128 + d4 * 4);
                acc[h] += *q * k[0] + *q.add(1) * k[1] + *q.add(2) * k[2] + *q.add(3) * k[3];
            });
            d4 += 1;
        }
        let mut sc = 0.0f32;
        un!(h < nh as usize => {
            if acc[h] > 0.0 {
                sc += acc[h];
            }
        });
        *scratch.add(row * ng_max as usize + g) = sc * inv_sqrt(128.0);
    }
}

/// Sparse selection for one query row per block: scores every complete group `g < ng` (`ng = (pos + 1) / ratio`)
/// with `sum_h relu(q_h . pooled_g) / sqrt(128)`, keeps the top `budget / ratio` groups, expands them to token
/// positions and appends the incomplete tail. `sel [rows, n_sel]` (i32, `-1` padded) with
/// `n_sel = budget + ratio - 1`. `scratch [rows, ng_max]` holds the scores. Rows with `ng <= budget / ratio` take
/// every complete group. Launch: grid `(rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_idx_select_f32(
    sel: *mut i32,
    scratch: *mut f32,
    iq: *const f32,
    pooled: *const f32,
    dpos: *const u32,
    row0: u32,
    nh: u32,
    ratio: u32,
    budget: u32,
    ng_max: u32,
    prescored: u32,
) {
    let sm = smem_f32();
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let pos = (*dpos + row0) as usize + row;
    let ng = (pos + 1) / ratio as usize;
    let kg = (budget / ratio) as usize;
    let n_sel = (budget + ratio - 1) as usize;
    let sp = scratch.add(row * ng_max as usize);
    let selp = sel.add(row * n_sel);
    // scores (`prescored != 0`: already written by `q4_idx_score_f32`)
    let mut g = if prescored != 0 { ng } else { t };
    while g < ng {
        let mut sc = 0.0f32;
        let mut hh = 0usize;
        while hh < nh as usize {
            let qp = iq.add(row * nh as usize * 128 + hh * 128);
            let kp = pooled.add(g * 128);
            let mut d = 0.0f32;
            let mut i = 0;
            while i < 128 {
                d += *qp.add(i) * *kp.add(i);
                i += 1;
            }
            if d > 0.0 {
                sc += d;
            }
            hh += 1;
        }
        *sp.add(g) = sc * inv_sqrt(128.0);
        g += 256;
    }
    _syncthreads();
    // threshold: the kg-th largest score (non-negative floats order like their bit patterns)
    let mut thr_bits = 0u32;
    if ng > kg {
        let mut bit = 31i32;
        while bit >= 0 {
            let cand = thr_bits | (1u32 << bit);
            let mut cnt = 0u32;
            g = t;
            while g < ng {
                if (*sp.add(g)).to_bits() >= cand {
                    cnt += 1;
                }
                g += 256;
            }
            // block-wide count via float sums (exact for counts below 2^24)
            let red = sm;
            let tot = block_sum(cnt as f32, red) as u32;
            if tot >= kg as u32 {
                thr_bits = cand;
            }
            bit -= 1;
        }
    }
    // emit: groups strictly above the threshold first, then ties by ascending index until kg groups are taken
    let cnt_ptr = sm.add(64) as *mut u32;
    if t == 0 {
        *cnt_ptr = 0;
    }
    _syncthreads();
    if ng <= kg {
        g = t;
        while g < ng {
            let mut r = 0;
            while r < ratio as usize {
                *selp.add(g * ratio as usize + r) = (g * ratio as usize + r) as i32;
                r += 1;
            }
            g += 256;
        }
        g = ng * ratio as usize + t;
        // pad
        let mut p = ng * ratio as usize + t;
        let _ = g;
        while p < n_sel {
            *selp.add(p) = -1;
            p += 256;
        }
    } else {
        // thread 0 does the ordered emit (kg is small relative to the scoring work)
        if t == 0 {
            let mut taken = 0usize;
            let mut gi = 0usize;
            while gi < ng {
                if (*sp.add(gi)).to_bits() > thr_bits && taken < kg {
                    let mut r = 0;
                    while r < ratio as usize {
                        *selp.add(taken * ratio as usize + r) = (gi * ratio as usize + r) as i32;
                        r += 1;
                    }
                    taken += 1;
                }
                gi += 1;
            }
            gi = 0;
            while gi < ng && taken < kg {
                if (*sp.add(gi)).to_bits() == thr_bits {
                    let mut r = 0;
                    while r < ratio as usize {
                        *selp.add(taken * ratio as usize + r) = (gi * ratio as usize + r) as i32;
                        r += 1;
                    }
                    taken += 1;
                }
                gi += 1;
            }
        }
    }
    _syncthreads();
    // tail: positions ng * ratio ..= pos
    let base = if ng <= kg { ng * ratio as usize } else { kg * ratio as usize };
    let mut r = t;
    while r < ratio as usize - 1 {
        let p = ng * ratio as usize + r;
        *selp.add(base + r) = if p <= pos { p as i32 } else { -1 };
        r += 256;
    }
    if ng > kg {
        let mut p = base + ratio as usize - 1 + t;
        while p < n_sel {
            *selp.add(p) = -1;
            p += 256;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// dp4a expert GEMV (Q2_K / Q3_K weights against an `ActQ8` int8 activation, see `quantize_act_q8_f32`)
// ------------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let out: i32;
    core::arch::asm!("dp4a.s32.s32 {d}, {a}, {b}, {c};", d = out(reg32) out, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c);
    out
}

/// Aligned 32-bit read of a 2-byte-aligned address (K-quant blocks are 84 / 110 bytes).
#[inline(always)]
pub(super) unsafe fn ld_u32_a2(p: *const u8) -> u32 {
    (*(p as *const u16) as u32) | ((*(p.add(2) as *const u16) as u32) << 16)
}

pub(super) const ONES4: u32 = 0x0101_0101;

#[inline(always)]
unsafe fn ld_u16_a2(p: *const u8) -> u16 {
    *(p as *const u16)
}

/// One lane's contribution of `Q2_K` super-block `blk` (lane layout of [`dot_q2k_lane`]); `xb` is the `ActQ8` run of the
/// super-block's 8 act blocks.
#[inline(always)]
unsafe fn q2k_blk(blk: *const u8, xb: *const u8, h: u32, part: u32) -> f32 {
    let d = h2f(*(blk.add(80) as *const u16));
    let dmin = h2f(*(blk.add(82) as *const u16));
    let qw = *(blk.add(16 + (h * 32 + part * 4) as usize) as *const u32);
    let mut acc = 0.0f32;
    let mut k = 0u32;
    while k < 4 {
        let w4 = (qw >> (2 * k)) & 0x0303_0303;
        let xk = xb.add((h * 4 + k) as usize * 40);
        let x4 = *(xk.add(8 + (part * 4) as usize) as *const u32);
        let dx = *(xk as *const f32);
        let sc = *blk.add((h * 8 + k * 2 + (part >> 2)) as usize) as u32;
        let dp = dp4a(w4, x4, 0);
        let sx = dp4a(x4, ONES4, 0);
        acc += dx * (d * (sc & 15) as f32 * dp as f32 - dmin * (sc >> 4) as f32 * sx as f32);
        k += 1;
    }
    acc
}

/// One lane's contribution of `Q3_K` super-block `blk` (lane layout of [`dot_q3k_lane`]).
#[inline(always)]
unsafe fn q3k_blk(blk: *const u8, xb: *const u8, h: u32, part: u32) -> f32 {
    let d = h2f(*(blk.add(108) as *const u16));
    let hw = ld_u32_a2(blk.add((part * 4) as usize));
    let qw = ld_u32_a2(blk.add(32 + (h * 32 + part * 4) as usize));
    let s0 = ld_u32_a2(blk.add(96));
    let s1 = ld_u32_a2(blk.add(100));
    let s2 = ld_u32_a2(blk.add(104));
    let a0 = (s0 & 0x0f0f_0f0f) | ((s2 & 0x0303_0303) << 4);
    let a1 = (s1 & 0x0f0f_0f0f) | (((s2 >> 2) & 0x0303_0303) << 4);
    let a2 = ((s0 >> 4) & 0x0f0f_0f0f) | (((s2 >> 4) & 0x0303_0303) << 4);
    let a3 = ((s1 >> 4) & 0x0f0f_0f0f) | (((s2 >> 6) & 0x0303_0303) << 4);
    let (wa, wb) = if h == 0 { (a0, a1) } else { (a2, a3) };
    let mut acc = 0.0f32;
    let mut k = 0u32;
    while k < 4 {
        let low = (qw >> (2 * k)) & 0x0303_0303;
        let hb = (hw >> (h * 4 + k)) & ONES4;
        let w4 = low | (hb << 2);
        let xk = xb.add((h * 4 + k) as usize * 40);
        let x4 = *(xk.add(8 + (part * 4) as usize) as *const u32);
        let dx = *(xk as *const f32);
        let word = if k < 2 { wa } else { wb };
        let sc = ((word >> (8 * (((k & 1) << 1) | (part >> 2)))) & 0xff) as i32 - 32;
        let dp = dp4a(w4, x4, 0);
        let sx = dp4a(x4, ONES4, 0);
        acc += d * dx * sc as f32 * (dp - 4 * sx) as f32;
        k += 1;
    }
    acc
}

/// `(scale, min)` of sub-block `j` (0..8) of a `Q4_K` / `Q5_K` `scales[12]` field.
#[inline(always)]
unsafe fn k4_scale_min(sc: *const u8, j: u32) -> (u32, u32) {
    if j < 4 {
        ((*sc.add(j as usize) & 63) as u32, (*sc.add(j as usize + 4) & 63) as u32)
    } else {
        (
            ((*sc.add(j as usize + 4) & 0xF) | ((*sc.add(j as usize - 4) >> 6) << 4)) as u32,
            ((*sc.add(j as usize + 4) >> 4) | ((*sc.add(j as usize) >> 6) << 4)) as u32,
        )
    }
}

/// One lane's contribution of `Q4_K` super-block `blk` (144 B): lane `(h, part)` owns the byte words `part` of the
/// 32-byte chunks `2h` and `2h + 1`, i.e. 4 values of each of the sub-blocks `4h .. 4h + 4`.
#[inline(always)]
unsafe fn q4k_blk(blk: *const u8, xb: *const u8, h: u32, part: u32) -> f32 {
    let d = h2f(*(blk as *const u16));
    let dmin = h2f(*(blk.add(2) as *const u16));
    let scales = blk.add(4);
    let mut acc = 0.0f32;
    let mut ci = 0u32;
    while ci < 2 {
        let c = 2 * h + ci;
        let qw = *(blk.add(16 + (c * 32 + part * 4) as usize) as *const u32);
        let mut nib = 0u32;
        while nib < 2 {
            let j = 2 * c + nib;
            let w4 = (qw >> (4 * nib)) & 0x0f0f_0f0f;
            let xk = xb.add(j as usize * 40);
            let x4 = *(xk.add(8 + (part * 4) as usize) as *const u32);
            let dx = *(xk as *const f32);
            let (sc, mn) = k4_scale_min(scales, j);
            let dp = dp4a(w4, x4, 0);
            let sx = dp4a(x4, ONES4, 0);
            acc += dx * (d * sc as f32 * dp as f32 - dmin * mn as f32 * sx as f32);
            nib += 1;
        }
        ci += 1;
    }
    acc
}

/// [`q4k_blk`] for `Q5_K` (176 B: `d, dmin, scales[12], qh[32], qs[128]`; value = nibble | bit `j` of `qh` << 4).
#[inline(always)]
unsafe fn q5k_blk(blk: *const u8, xb: *const u8, h: u32, part: u32) -> f32 {
    let d = h2f(*(blk as *const u16));
    let dmin = h2f(*(blk.add(2) as *const u16));
    let scales = blk.add(4);
    let hw = *(blk.add(16 + (part * 4) as usize) as *const u32);
    let mut acc = 0.0f32;
    let mut ci = 0u32;
    while ci < 2 {
        let c = 2 * h + ci;
        let qw = *(blk.add(48 + (c * 32 + part * 4) as usize) as *const u32);
        let mut nib = 0u32;
        while nib < 2 {
            let j = 2 * c + nib;
            let w4 = ((qw >> (4 * nib)) & 0x0f0f_0f0f) | (((hw >> j) & ONES4) << 4);
            let xk = xb.add(j as usize * 40);
            let x4 = *(xk.add(8 + (part * 4) as usize) as *const u32);
            let dx = *(xk as *const f32);
            let (sc, mn) = k4_scale_min(scales, j);
            let dp = dp4a(w4, x4, 0);
            let sx = dp4a(x4, ONES4, 0);
            acc += dx * (d * sc as f32 * dp as f32 - dmin * mn as f32 * sx as f32);
            nib += 1;
        }
        ci += 1;
    }
    acc
}

/// [`q4k_blk`] for `Q6_K` (210 B: `ql[128], qh[64], scales[16] i8, d`): lane `(h, part)` owns the values
/// `4 part .. 4 part + 4` of the four 32-value runs of half `h`.
#[inline(always)]
unsafe fn q6k_blk(blk: *const u8, xb: *const u8, h: u32, part: u32) -> f32 {
    let d = h2f(*(blk.add(208) as *const u16));
    let qla = ld_u32_a2(blk.add((64 * h + 4 * part) as usize));
    let qlb = ld_u32_a2(blk.add((64 * h + 32 + 4 * part) as usize));
    let qhw = ld_u32_a2(blk.add(128 + (32 * h + 4 * part) as usize));
    let sc = blk.add(192 + (8 * h + (part >> 2)) as usize) as *const i8;
    let m03 = 0x0303_0303u32;
    let m0f = 0x0f0f_0f0fu32;
    let w = [
        (qla & m0f) | ((qhw & m03) << 4),
        (qlb & m0f) | (((qhw >> 2) & m03) << 4),
        ((qla >> 4) & m0f) | (((qhw >> 4) & m03) << 4),
        ((qlb >> 4) & m0f) | (((qhw >> 6) & m03) << 4),
    ];
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k < 4 {
        let xk = xb.add((h as usize * 4 + k) * 40);
        let x4 = *(xk.add(8 + (part * 4) as usize) as *const u32);
        let dx = *(xk as *const f32);
        let dp = dp4a(w[k], x4, 0);
        let sx = dp4a(x4, ONES4, 0);
        acc += d * dx * (*sc.add(2 * k) as i32) as f32 * (dp - 32 * sx) as f32;
        k += 1;
    }
    acc
}

/// True for the GGUF types with a dp4a block routine (`Q2_K` .. `Q6_K`).
#[inline(always)]
fn dp_ty(ty: u32) -> bool {
    (10..=14).contains(&ty)
}

#[inline(always)]
fn dp_block_bytes(ty: u32) -> usize {
    match ty {
        10 => 84,
        11 => 110,
        12 => 144,
        13 => 176,
        _ => 210,
    }
}

#[inline(always)]
unsafe fn dp_blk(ty: u32, blk: *const u8, xb: *const u8, h: u32, part: u32) -> f32 {
    match ty {
        10 => q2k_blk(blk, xb, h, part),
        11 => q3k_blk(blk, xb, h, part),
        12 => q4k_blk(blk, xb, h, part),
        13 => q5k_blk(blk, xb, h, part),
        _ => q6k_blk(blk, xb, h, part),
    }
}

/// Warp-wide dot products of `NR` weight rows (types `tys`: dp4a-capable `Q2_K` / `Q3_K`, anything else through the
/// generic `row_dot` on the f32 activation `x`) against the activation; the loads of all rows of an iteration are
/// issued together. Every lane returns the totals.
#[inline(always)]
unsafe fn dot_rows_q<const NR: usize, const NAT: bool>(
    rows: [*const u8; NR],
    tys: [u32; NR],
    xa: *const u8,
    x: *const f32,
    n_in: u32,
    lane: u32,
) -> [f32; NR] {
    let nsb = n_in >> 8;
    let h = (lane >> 3) & 1;
    let part = lane & 7;
    let mut acc = [0.0f32; NR];
    let mut b = lane >> 4;
    while b < nsb {
        let xb = xa.add(b as usize * 8 * 40);
        un!(r < NR => {
            let ty = tys[r];
            if dp_ty(ty) {
                acc[r] += dp_blk(ty, rows[r].add(b as usize * dp_block_bytes(ty)), xb, h, part);
            }
        });
        b += 2;
    }
    let mut out = [0.0f32; NR];
    un!(r < NR => {
        out[r] = if dp_ty(tys[r]) {
            warp_sum(acc[r])
        } else if NAT && super::mmvq::dot_row_native(tys[r], n_in) {
            super::mmvq::dot_row_warp(tys[r], rows[r], xa, n_in, lane)
        } else {
            row_dot(rows[r], x, n_in, tys[r], lane)
        };
    });
    out
}

/// Gate + up expert GEMV, `silu(gate) * up`, and the `ActQ8` quantization of the result: one block (16 warps, 2 rows
/// each) per 32 consecutive rows of one `(token, k)` pair. Writes `mid` (f32, read by the generic down fallback) and
/// `ma [pair, n_ff / 32]`. Launch: grid `(n_ff / 32, rows * top_k)`, block 512.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_f32(
    mid: *mut f32,
    ma: *mut u8,
    xa: *const u8,
    x: *const f32,
    ids: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    q4_moe_upq_impl::<false>(mid, ma, xa, x, ids, gptrs, uptrs, n_in, n_ff, top_k, tyg, tyu);
}

/// [`q4_moe_upq_f32`] with the native `mmvq` warp dots for the non-K-quant expert types (IQ*, Q1_0, TQ*, ...). A
/// separate entry: inlining the whole `mmvq` type switch into the K-quant kernel cost it 25-70% decode throughput.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_nat_f32(
    mid: *mut f32,
    ma: *mut u8,
    xa: *const u8,
    x: *const f32,
    ids: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    q4_moe_upq_impl::<true>(mid, ma, xa, x, ids, gptrs, uptrs, n_in, n_ff, top_k, tyg, tyu);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_moe_upq_impl<const NAT: bool>(
    mid: *mut f32,
    ma: *mut u8,
    xa: *const u8,
    x: *const f32,
    ids: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    let sm = smem_f32();
    let pair = _block_idx_y() as usize;
    let tok = pair / top_k as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let e = *ids.add(pair) as usize;
    let xr = x.add(tok * n_in as usize);
    let xq = xa.add(tok * (n_in as usize / 32) * 40);
    let gb = *gptrs.add(e) as *const u8;
    let ub = *uptrs.add(e) as *const u8;
    let rbg = math::gguf_row_bytes(n_in as usize, tyg);
    let rbu = math::gguf_row_bytes(n_in as usize, tyu);
    let i0 = _block_idx_x() as usize * 32 + warp * 2;
    let r = dot_rows_q::<4, NAT>(
        [gb.add(i0 * rbg), ub.add(i0 * rbu), gb.add((i0 + 1) * rbg), ub.add((i0 + 1) * rbu)],
        [tyg, tyu, tyg, tyu],
        xq,
        xr,
        n_in,
        lane,
    );
    if lane == 0 {
        *sm.add(warp * 2) = math::silu_one(r[0]) * r[1];
        *sm.add(warp * 2 + 1) = math::silu_one(r[2]) * r[3];
    }
    _syncthreads();
    if warp == 0 {
        let v = *sm.add(lane as usize);
        let row = _block_idx_x() as usize * 32 + lane as usize;
        *mid.add(pair * n_ff as usize + row) = v;
        quant_warp(ma.add((pair * (n_ff as usize / 32) + _block_idx_x() as usize) * 40), v, lane);
    }
}

/// `out[row, r] = sum_k w_k * (down_e_k[r] . mid[row, k])` over int8-quantized `mid` (`ma [pair, n_in / 32]`): one block
/// per 4 output rows, warp `w` handles row `w / 2` and the experts `(w & 1) * top_k / 2 ..`, partials meet in shared
/// memory. Launch: grid `(h / 4, rows)`, block 256, `top_k` even and at most 16.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_q_f32(
    out: *mut f32,
    ma: *const u8,
    mid: *const f32,
    ids: *const u32,
    wts: *const f32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    q4_moe_down_q_impl::<false>(out, ma, mid, ids, wts, dptrs, n_in, h, top_k, ty);
}

/// [`q4_moe_down_q_f32`] with the native `mmvq` warp dot for the non-K-quant expert types (see `q4_moe_upq_nat_f32`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_q_nat_f32(
    out: *mut f32,
    ma: *const u8,
    mid: *const f32,
    ids: *const u32,
    wts: *const f32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    q4_moe_down_q_impl::<true>(out, ma, mid, ids, wts, dptrs, n_in, h, top_k, ty);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn q4_moe_down_q_impl<const NAT: bool>(
    out: *mut f32,
    ma: *const u8,
    mid: *const f32,
    ids: *const u32,
    wts: *const f32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    top_k: u32,
    ty: u32,
) {
    let sm = smem_f32();
    let tok = _block_idx_y() as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let r = _block_idx_x() as usize * 4 + (warp >> 1);
    let half = top_k as usize / 2;
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let mut total = 0.0f32;
    let mut k0 = (warp & 1) * half;
    let k_end = k0 + half;
    while k0 < k_end {
        let mut rows = [core::ptr::null::<u8>(); 4];
        let mut coef = [0.0f32; 4];
        let mut pairs = [0usize; 4];
        un!(j < 4 => {
            let kj = k0 + j;
            let kk = if kj < k_end { kj } else { k0 };
            let pair = tok * top_k as usize + kk;
            pairs[j] = pair;
            let e = *ids.add(pair) as usize;
            rows[j] = (*dptrs.add(e) as *const u8).add(r * rb);
            coef[j] = if kj < k_end { *wts.add(pair) } else { 0.0 };
        });
        if dp_ty(ty) {
            let nsb = n_in >> 8;
            let h2 = (lane >> 3) & 1;
            let part = lane & 7;
            let mut acc = [0.0f32; 4];
            let mut b = lane >> 4;
            while b < nsb {
                un!(j < 4 => {
                    let xb = ma.add(pairs[j] * (n_in as usize / 32) * 40 + b as usize * 8 * 40);
                    acc[j] += dp_blk(ty, rows[j].add(b as usize * dp_block_bytes(ty)), xb, h2, part);
                });
                b += 2;
            }
            total += warp_sum(acc[0]) * coef[0]
                + warp_sum(acc[1]) * coef[1]
                + warp_sum(acc[2]) * coef[2]
                + warp_sum(acc[3]) * coef[3];
        } else {
            un!(j < 4 => {
                if coef[j] != 0.0 {
                    total += if NAT && super::mmvq::dot_row_native(ty, n_in) {
                        super::mmvq::dot_row_warp(ty, rows[j], ma.add(pairs[j] * (n_in as usize / 32) * 40), n_in, lane)
                    } else {
                        row_dot(rows[j], mid.add(pairs[j] * n_in as usize), n_in, ty, lane)
                    } * coef[j];
                }
            });
        }
        k0 += 4;
    }
    if lane == 0 {
        *sm.add(warp) = total;
    }
    _syncthreads();
    if t < 4 {
        *out.add(tok * h as usize + _block_idx_x() as usize * 4 + t as usize) =
            *sm.add(t as usize * 2) + *sm.add(t as usize * 2 + 1);
    }
}

// ------------------------------------------------------------------------------------------------
// Router (GEMV + softmax + top-k in one launch), shared-expert GEMVs, fused Gated-DeltaNet scan
// ------------------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn fence_gpu() {
    core::arch::asm!("fence.acq_rel.gpu;");
}

#[inline(always)]
unsafe fn atomic_inc(p: *mut u32) -> u32 {
    let o: u32;
    core::arch::asm!("atom.global.add.u32 {o}, [{p}], 1;", o = out(reg32) o, p = in(reg64) p);
    o
}

#[inline(always)]
unsafe fn warp_min_u(mut v: u32) -> u32 {
    let mut o = 16;
    while o > 0 {
        let x = shfl_xor(f32::from_bits(v), o).to_bits();
        if x < v {
            v = x;
        }
        o >>= 1;
    }
    v
}

/// Single-token router: `logits = W x` over `n_exp` f32 rows (4 per block), then the **last block to finish** runs
/// softmax + top-`top_k` (ties -> lowest index, renormalised) and the shared-expert gate logit `<x, sgw>`.
/// `counter [rows]` must be zero on entry and is left zero. Launch: grid `(n_exp / 4, rows)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_router_f32(
    ids: *mut u32,
    wts: *mut f32,
    sgl: *mut f32,
    logits: *mut f32,
    counter: *mut u32,
    x: *const f32,
    rw: *const f32,
    sgw: *const f32,
    n_exp: u32,
    top_k: u32,
    n_in: u32,
) {
    let sm = smem_f32();
    let row = _block_idx_y() as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let e = _block_idx_x() as usize * 4 + warp;
    let xr = x.add(row * n_in as usize);
    if e < n_exp as usize {
        let wr = rw.add(e * n_in as usize);
        let mut acc = 0.0f32;
        let mut i = lane as usize * 4;
        while i < n_in as usize {
            let a = *(wr.add(i) as *const [f32; 4]);
            let b = *(xr.add(i) as *const [f32; 4]);
            acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            i += 128;
        }
        let tot = warp_sum(acc);
        if lane == 0 {
            *logits.add(row * n_exp as usize + e) = tot;
        }
    }
    fence_gpu();
    _syncthreads();
    let flag = sm.add(64) as *mut u32;
    if t == 0 {
        let prev = atomic_inc(counter.add(row));
        *flag = (prev == _grid_dim_x() as u32 - 1) as u32;
    }
    _syncthreads();
    if *flag == 0 {
        return;
    }
    fence_gpu();
    if t == 0 {
        *counter.add(row) = 0;
    }
    // shared-expert gate logit
    let mut sdot = 0.0f32;
    let mut i = t as usize;
    while i < n_in as usize {
        sdot += *xr.add(i) * *sgw.add(i);
        i += 128;
    }
    let tot_s = block_sum(sdot, sm);
    if t == 0 {
        *sgl.add(row) = tot_s;
    }
    if warp != 0 {
        return;
    }
    // softmax + top-k on warp 0: expert `lane + 32 j` lives in `p[j]` (n_exp <= 256)
    let lg = logits.add(row * n_exp as usize);
    let mut p = [f32::NEG_INFINITY; 8];
    un!(j < 8 => {
        let ei = lane as usize + 32 * j;
        if ei < n_exp as usize {
            p[j] = core::ptr::read_volatile(lg.add(ei));
        }
    });
    let mut mx = f32::NEG_INFINITY;
    un!(j < 8 => { if p[j] > mx { mx = p[j]; } });
    let mx = warp_max(mx);
    let mut sum = 0.0f32;
    un!(j < 8 => {
        let ex = if p[j] > f32::NEG_INFINITY { math::expf(p[j] - mx) } else { 0.0 };
        p[j] = ex;
        sum += ex;
    });
    let sum = warp_sum(sum);
    un!(j < 8 => { p[j] /= sum; });
    let mut tot = 0.0f32;
    let mut my_idx = 0u32;
    let mut my_w = 0.0f32;
    let mut k = 0u32;
    while k < top_k {
        let mut best = -1.0f32;
        let mut bi = 0xffff_ffffu32;
        un!(j < 8 => {
            if p[j] > best {
                best = p[j];
                bi = lane + 32 * j as u32;
            }
        });
        let gbest = warp_max(best);
        let cand = if best == gbest { bi } else { 0xffff_ffffu32 };
        let idx = warp_min_u(cand);
        if (idx & 31) == lane {
            let jj = (idx >> 5) as usize;
            un!(j < 8 => { if j == jj { p[j] = -1.0; } });
        }
        if lane == k {
            my_idx = idx;
            my_w = gbest;
        }
        tot += gbest;
        k += 1;
    }
    if lane < top_k {
        *ids.add(row * top_k as usize + lane as usize) = my_idx;
        *wts.add(row * top_k as usize + lane as usize) = my_w / tot;
    }
}

/// One `Q8_0` block (34 bytes) dot product against the matching `ActQ8` block.
#[inline(always)]
unsafe fn q8_blk(blk: *const u8, xk: *const u8) -> f32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < 8 {
        let w = ld_u32_a2(blk.add(2 + 4 * i));
        let xv = *(xk.add(8 + 4 * i) as *const u32);
        acc = dp4a(w, xv, acc);
        i += 1;
    }
    h2f(*(blk as *const u16)) * *(xk as *const f32) * acc as f32
}

/// Lane partial of a `Q8_0` row dot product (`n_in / 32` blocks strided over the 32 lanes).
#[inline(always)]
unsafe fn q8_row_lane(row: *const u8, xa: *const u8, n_in: u32, lane: u32) -> f32 {
    let nb = n_in >> 5;
    let mut acc = 0.0f32;
    let mut b = lane;
    while b < nb {
        acc += q8_blk(row.add(b as usize * 34), xa.add(b as usize * 40));
        b += 32;
    }
    acc
}

/// Shared-expert gate + up (`Q8_0`), `silu(gate) * up`, and the `ActQ8` quantization of the result: block (16 warps,
/// 2 rows each) per 32 rows. Single token. Launch: grid `(n_out / 32)`, block 512.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_sh_gu_f32(oa: *mut u8, wg: *const u8, wu: *const u8, xa: *const u8, n_in: u32) {
    let sm = smem_f32();
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let rb = (n_in as usize / 32) * 34;
    let i0 = _block_idx_x() as usize * 32 + warp * 2;
    let g0 = q8_row_lane(wg.add(i0 * rb), xa, n_in, lane);
    let u0 = q8_row_lane(wu.add(i0 * rb), xa, n_in, lane);
    let g1 = q8_row_lane(wg.add((i0 + 1) * rb), xa, n_in, lane);
    let u1 = q8_row_lane(wu.add((i0 + 1) * rb), xa, n_in, lane);
    let (g0, u0, g1, u1) = (warp_sum(g0), warp_sum(u0), warp_sum(g1), warp_sum(u1));
    if lane == 0 {
        *sm.add(warp * 2) = math::silu_one(g0) * u0;
        *sm.add(warp * 2 + 1) = math::silu_one(g1) * u1;
    }
    _syncthreads();
    if warp == 0 {
        quant_warp(oa.add(_block_idx_x() as usize * 40), *sm.add(lane as usize), lane);
    }
}

/// `y[r] = W[r] . x` for `Q8_0` rows against an `ActQ8` activation, one warp per row. Launch: grid `(ceil(n_out / 4))`,
/// block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_gemv_q8_0_f32(y: *mut f32, w: *const u8, xa: *const u8, n_in: u32, n_out: u32) {
    let t = _thread_idx_x() as u32;
    let r = _block_idx_x() as usize * 4 + (t >> 5) as usize;
    if r >= n_out as usize {
        return;
    }
    let rb = (n_in as usize / 32) * 34;
    let tot = warp_sum(q8_row_lane(w.add(r * rb), xa, n_in, t & 31));
    if t & 31 == 0 {
        *y.add(r) = tot;
    }
}

/// Gated delta rule for a chunk of `rows` tokens fused with the per-head RMS norm, `sigmoid(z)` gate and `ActQ8`
/// quantization of its output. One block (16 warps) per value head; warp `w` owns the state rows `8 w .. 8 w + 8`,
/// lane `l` the key columns `4 l .. 4 l + 4` of each (state row = `[128 (k)]` contiguous). Output rows `[rows, nv *
/// 128]`. Launch: grid `(nv)`, block 512.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_gdn_scan2_f32(
    out: *mut f32,
    oa: *mut u8,
    qkv: *const f32,
    ba: *const f32,
    a_neg: *const f32,
    dt: *const f32,
    state: *mut f32,
    z: *const f32,
    zw: *const f32,
    rows: u32,
    nk: u32,
    nv: u32,
    qkv_stride: u32,
    ba_stride: u32,
    z_stride: u32,
    z_off: u32,
    eps: f32,
) {
    let sm = smem_f32();
    let red = sm;
    let qn = sm.add(32);
    let kn = sm.add(160);
    let ys = sm.add(288);
    let hv = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let lane = (t & 31) as u32;
    let warp = t >> 5;
    let kh = hv % nk as usize;
    let key_off = nk as usize * 128;
    let val_off = 2 * key_off;
    let mut s = [[0.0f32; 4]; 8];
    un!(r < 8 => {
        let p = state.add((hv * 128 + warp * 8 + r) * 128 + lane as usize * 4);
        s[r] = *(p as *const [f32; 4]);
    });
    let mut tk = 0usize;
    while tk < rows as usize {
        let base = qkv.add(tk * qkv_stride as usize);
        let qv = if t < 128 { *base.add(kh * 128 + t) } else { 0.0 };
        let kv_ = if t < 128 { *base.add(key_off + kh * 128 + t) } else { 0.0 };
        let sq = block_sum(qv * qv, red);
        let sk = block_sum(kv_ * kv_, red);
        let qs = inv_sqrt(sq + 1e-6) * inv_sqrt(128.0);
        let ks = inv_sqrt(sk + 1e-6);
        if t < 128 {
            *qn.add(t) = qv * qs;
            *kn.add(t) = kv_ * ks;
        }
        _syncthreads();
        let bap = ba.add(tk * ba_stride as usize);
        let beta = math::sigmoid_one(*bap.add(hv));
        let g = *a_neg.add(hv) * math::softplus_one(*bap.add(nv as usize + hv) + *dt.add(hv));
        let decay = math::expf(g);
        let q4 = *(qn.add(lane as usize * 4) as *const [f32; 4]);
        let k4 = *(kn.add(lane as usize * 4) as *const [f32; 4]);
        un!(r < 8 => {
            let vi = warp * 8 + r;
            let kvd = warp_sum(s[r][0] * k4[0] + s[r][1] * k4[1] + s[r][2] * k4[2] + s[r][3] * k4[3]);
            let delta = (*base.add(val_off + hv * 128 + vi) - decay * kvd) * beta;
            let mut o = 0.0f32;
            let mut j = 0;
            while j < 4 {
                s[r][j] = decay * s[r][j] + delta * k4[j];
                o += s[r][j] * q4[j];
                j += 1;
            }
            let o = warp_sum(o);
            if lane == 0 {
                *ys.add(vi) = o;
            }
        });
        _syncthreads();
        let yv = if t < 128 { *ys.add(t) } else { 0.0 };
        let ss = block_sum(yv * yv, red);
        if t < 128 {
            let inv = inv_sqrt(ss / 128.0 + eps);
            let zz = *z.add(tk * z_stride as usize + z_off as usize + hv * 128 + t);
            let o = yv * inv * *zw.add(t) * math::sigmoid_one(zz);
            *out.add((tk * nv as usize + hv) * 128 + t) = o;
            quant_warp(oa.add(((tk * nv as usize + hv) * 4 + warp) * 40), o, lane);
        }
        _syncthreads();
        tk += 1;
    }
    un!(r < 8 => {
        let p = state.add((hv * 128 + warp * 8 + r) * 128 + lane as usize * 4);
        *(p as *mut [f32; 4]) = s[r];
    });
}

// ------------------------------------------------------------------------------------------------
// Expert-grouped prefill MoE: pairs sorted by expert, one weight pass per (expert, tile of <= 8 tokens)
// ------------------------------------------------------------------------------------------------

/// Tokens per grouped tile.
const GNT: usize = 8;

#[inline(always)]
unsafe fn atomic_add_gen(p: *mut u32, v: u32) -> u32 {
    let o: u32;
    core::arch::asm!("atom.add.u32 {o}, [{p}], {v};", o = out(reg32) o, p = in(reg64) p, v = in(reg32) v);
    o
}

/// Sort the `(token, k)` pairs by expert and cut every expert's run into tiles of at most `nt` pairs.
/// `perm[i]` is the pair index at sorted position `i`; tile `t` is `tiles[3t..3t+3] = [expert, start, count]` and
/// `meta[0]` the tile count. One block of up to 1024 threads, `n_exp <= 256`.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_sort_f32(
    perm: *mut u32,
    tiles: *mut u32,
    meta: *mut u32,
    ids: *const u32,
    n_exp: u32,
    pairs: u32,
    nt: u32,
) {
    let sm = smem_f32() as *mut u32;
    let cnt = sm;
    let cur = sm.add(256);
    let t = _thread_idx_x() as u32;
    let nth = _block_dim_x() as u32;
    if t < n_exp {
        *cnt.add(t as usize) = 0;
    }
    _syncthreads();
    let mut p = t;
    while p < pairs {
        atomic_add_gen(cnt.add(*ids.add(p as usize) as usize), 1);
        p += nth;
    }
    _syncthreads();
    if t == 0 {
        let mut run = 0u32;
        let mut nti = 0u32;
        let mut e = 0u32;
        while e < n_exp {
            let c = *cnt.add(e as usize);
            *cur.add(e as usize) = run;
            let mut s = 0u32;
            while s < c {
                let rem = c - s;
                *tiles.add(nti as usize * 3) = e;
                *tiles.add(nti as usize * 3 + 1) = run + s;
                *tiles.add(nti as usize * 3 + 2) = if rem < nt { rem } else { nt };
                nti += 1;
                s += nt;
            }
            run += c;
            e += 1;
        }
        *meta = nti;
    }
    _syncthreads();
    let mut p = t;
    while p < pairs {
        let pos = atomic_add_gen(cur.add(*ids.add(p as usize) as usize), 1);
        *perm.add(pos as usize) = p;
        p += nth;
    }
}

/// Per-lane decode of one Q2_K / Q3_K super-block (lane layout of [`q2k_blk`] / [`q3k_blk`]): the four 4-byte weight
/// words and the factors so that `dot += dx * (fs * dp4a(w, x) - fm * sum(x))` per act block `k`.
#[inline(always)]
pub(super) unsafe fn wdec(ty: u32, blk: *const u8, h: u32, part: u32) -> ([u32; 4], [f32; 4], [f32; 4]) {
    let mut w4 = [0u32; 4];
    let mut fs = [0.0f32; 4];
    let mut fm = [0.0f32; 4];
    if ty == 10 {
        let d = h2f(*(blk.add(80) as *const u16));
        let dmin = h2f(*(blk.add(82) as *const u16));
        let qw = *(blk.add(16 + (h * 32 + part * 4) as usize) as *const u32);
        un!(k < 4 => {
            w4[k] = (qw >> (2 * k as u32)) & 0x0303_0303;
            let sc = *blk.add((h * 8 + k as u32 * 2 + (part >> 2)) as usize) as u32;
            fs[k] = d * (sc & 15) as f32;
            fm[k] = dmin * (sc >> 4) as f32;
        });
    } else if ty == 12 || ty == 13 {
        // Q4_K / Q5_K: eight 32-blocks, block `kb` = nibble `kb & 1` of qs group `kb / 2`, 6-bit scale / min each
        let d = h2f(*(blk as *const u16));
        let dmin = h2f(*(blk.add(2) as *const u16));
        let qh = if ty == 13 { ld_u32_a2(blk.add(16 + (part * 4) as usize)) } else { 0 };
        let qs_base = if ty == 13 { 48 } else { 16 };
        un!(k < 4 => {
            let kb = h * 4 + k as u32;
            let qs = ld_u32_a2(blk.add(qs_base + ((kb >> 1) * 32 + part * 4) as usize));
            let mut w = (qs >> (4 * (kb & 1))) & 0x0f0f_0f0f;
            if ty == 13 {
                w |= ((qh >> kb) & ONES4) << 4;
            }
            w4[k] = w;
            let sp = blk.add(4);
            let (sc, mn) = if kb < 4 {
                (*sp.add(kb as usize) as u32 & 63, *sp.add(kb as usize + 4) as u32 & 63)
            } else {
                (
                    (*sp.add(kb as usize + 4) as u32 & 15) | ((*sp.add(kb as usize - 4) as u32 >> 6) << 4),
                    (*sp.add(kb as usize + 4) as u32 >> 4) | ((*sp.add(kb as usize) as u32 >> 6) << 4),
                )
            };
            fs[k] = d * sc as f32;
            fm[k] = dmin * mn as f32;
        });
    } else if ty == 14 {
        // Q6_K: ql[128] | qh[64] | scales[16] (i8) | d. 32-block `kb = h * 4 + k` = elements `h * 128 + k * 32 ..`: low nibble
        // (k < 2) / high nibble (k >= 2) of ql row `(k & 1) * 32`, 2 high bits `2 * k` of qh. Value `q - 32` -> min 32 * scale.
        let d = h2f(*(blk.add(208) as *const u16));
        let qh = ld_u32_a2(blk.add(128 + (h * 32 + part * 4) as usize));
        un!(k < 4 => {
            let ql = ld_u32_a2(blk.add((h * 64 + (k as u32 & 1) * 32 + part * 4) as usize));
            let lo = (ql >> (4 * (k as u32 >> 1))) & 0x0f0f_0f0f;
            w4[k] = lo | (((qh >> (2 * k as u32)) & 0x0303_0303) << 4);
            let sc = *(blk.add(192 + (h * 8 + k as u32 * 2 + (part >> 2)) as usize) as *const i8) as i32;
            fs[k] = d * sc as f32;
            fm[k] = 32.0 * d * sc as f32;
        });
    } else if ty == 8 {
        // Q8_0 viewed as eight 34-byte blocks per 256: signed bytes, no min
        un!(k < 4 => {
            let bp = blk.add((h * 4 + k as u32) as usize * 34);
            let d = h2f(*(bp as *const u16));
            w4[k] = ld_u32_a2(bp.add(2 + (part * 4) as usize));
            fs[k] = d;
            fm[k] = 0.0;
        });
    } else if ty == 42 {
        // Q2_0: four 64-element blocks (f16 d, qs[16]) per 256; value `(q - 1) * d`, q = 2-bit field `j % 4` of byte `j / 4`
        un!(k < 4 => {
            let kb = h * 4 + k as u32;
            let bp = blk.add((kb >> 1) as usize * 18);
            let d = h2f(*(bp as *const u16));
            let by = *bp.add(2 + ((kb & 1) * 8 + part) as usize) as u32;
            w4[k] = (by | (by << 6) | (by << 12) | (by << 18)) & 0x0303_0303;
            fs[k] = d;
            fm[k] = d;
        });
    } else {
        let d = h2f(*(blk.add(108) as *const u16));
        let hw = ld_u32_a2(blk.add((part * 4) as usize));
        let qw = ld_u32_a2(blk.add(32 + (h * 32 + part * 4) as usize));
        let s0 = ld_u32_a2(blk.add(96));
        let s1 = ld_u32_a2(blk.add(100));
        let s2 = ld_u32_a2(blk.add(104));
        let a0 = (s0 & 0x0f0f_0f0f) | ((s2 & 0x0303_0303) << 4);
        let a1 = (s1 & 0x0f0f_0f0f) | (((s2 >> 2) & 0x0303_0303) << 4);
        let a2 = ((s0 >> 4) & 0x0f0f_0f0f) | (((s2 >> 4) & 0x0303_0303) << 4);
        let a3 = ((s1 >> 4) & 0x0f0f_0f0f) | (((s2 >> 6) & 0x0303_0303) << 4);
        let (wa, wb) = if h == 0 { (a0, a1) } else { (a2, a3) };
        un!(k < 4 => {
            let low = (qw >> (2 * k as u32)) & 0x0303_0303;
            let hb = (hw >> (h * 4 + k as u32)) & ONES4;
            w4[k] = low | (hb << 2);
            let word = if k < 2 { wa } else { wb };
            let sc = ((word >> (8 * (((k as u32 & 1) << 1) | (part >> 2)))) & 0xff) as i32 - 32;
            fs[k] = d * sc as f32;
            fm[k] = 4.0 * d * sc as f32;
        });
    }
    (w4, fs, fm)
}

/// `NR` weight rows against up to [`GNT`] activations (`xs[j]` = byte offset of token `j`'s `ActQ8` row in `xa`):
/// every weight word is decoded once and reused for all tokens. Returns the warp-summed dots `[row][token]`.
#[inline(always)]
unsafe fn dot_rows_grouped<const NR: usize>(
    rows: [*const u8; NR],
    ty: [u32; NR],
    xa: *const u8,
    xs: [usize; GNT],
    cnt: usize,
    n_in: u32,
    lane: u32,
) -> [[f32; GNT]; NR] {
    let nsb = n_in >> 8;
    let h = (lane >> 3) & 1;
    let part = lane & 7;
    let mut acc = [[0.0f32; GNT]; NR];
    let mut b = lane >> 4;
    while b < nsb {
        let mut w4 = [[0u32; 4]; NR];
        let mut fs = [[0.0f32; 4]; NR];
        let mut fm = [[0.0f32; 4]; NR];
        un!(r < NR => {
            let rb = match ty[r] {
                10 => 84,
                11 => 110,
                12 => 144,
                13 => 176,
                14 => 210,
                8 => 272,
                _ => 72,
            };
            let (a, bb, c) = wdec(ty[r], rows[r].add(b as usize * rb), h, part);
            w4[r] = a;
            fs[r] = bb;
            fm[r] = c;
        });
        un!(k < 4 => {
            un!(j < cnt => {
                let xk = xa.add(xs[j] + b as usize * 8 * 40 + (h * 4 + k as u32) as usize * 40);
                let x4 = *(xk.add(8 + (part * 4) as usize) as *const u32);
                let dx = *(xk as *const f32);
                let sx = dp4a(x4, ONES4, 0) as f32;
                un!(r < NR => {
                    let dp = dp4a(w4[r][k], x4, 0) as f32;
                    acc[r][j] += dx * (fs[r][k] * dp - fm[r][k] * sx);
                });
            });
        });
        b += 2;
    }
    un!(r < NR => {
        un!(j < GNT => {
            acc[r][j] = warp_sum(acc[r][j]);
        });
    });
    acc
}

/// Grouped gate + up: `ma[pair] = ActQ8(silu(gate_e . x) * up_e . x)` for the pairs of one `(expert, tile)`. Launch: grid
/// `(n_ff / 32, tile_bound)`, block 256 (8 warps x 4 rows, two passes of 2 rows). Tiles past `meta[0]` exit.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_upq_grp_f32(
    ma: *mut u8,
    xa: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    gptrs: *const u64,
    uptrs: *const u64,
    n_in: u32,
    n_ff: u32,
    top_k: u32,
    tyg: u32,
    tyu: u32,
) {
    let tile = _block_idx_y() as u32;
    if tile >= *meta {
        return;
    }
    let sm = smem_f32();
    let e = *tiles.add(tile as usize * 3) as usize;
    let start = *tiles.add(tile as usize * 3 + 1) as usize;
    let cnt = *tiles.add(tile as usize * 3 + 2) as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let arow = (n_in as usize / 32) * 40;
    let mut xs = [0usize; GNT];
    un!(j < cnt => {
        let pr = *perm.add(start + j) as usize;
        xs[j] = (pr / top_k as usize) * arow;
    });
    let gb = *gptrs.add(e) as *const u8;
    let ub = *uptrs.add(e) as *const u8;
    let rbg = math::gguf_row_bytes(n_in as usize, tyg);
    let rbu = math::gguf_row_bytes(n_in as usize, tyu);
    let mut pass = 0usize;
    while pass < 2 {
        let i0 = _block_idx_x() as usize * 32 + warp * 4 + pass * 2;
        let r = dot_rows_grouped::<4>(
            [gb.add(i0 * rbg), ub.add(i0 * rbu), gb.add((i0 + 1) * rbg), ub.add((i0 + 1) * rbu)],
            [tyg, tyu, tyg, tyu],
            xa,
            xs,
            cnt,
            n_in,
            lane,
        );
        if lane == 0 {
            un!(j < cnt => {
                *sm.add(j * 32 + warp * 4 + pass * 2) = math::silu_one(r[0][j]) * r[1][j];
                *sm.add(j * 32 + warp * 4 + pass * 2 + 1) = math::silu_one(r[2][j]) * r[3][j];
            });
        }
        pass += 1;
    }
    _syncthreads();
    // warp `j` quantizes token `j`'s 32 results (one act block)
    if warp < cnt {
        let v = *sm.add(warp * 32 + lane as usize);
        let pr = *perm.add(start + warp) as usize;
        quant_warp(ma.add((pr * (n_ff as usize / 32) + _block_idx_x() as usize) * 40), v, lane);
    }
}

/// Grouped down projection: `po[pair, r] = down_e[r] . mid[pair]` (unweighted, one row per pair). Launch: grid
/// `(h / 16, tile_bound)`, block 256 (8 warps x 2 rows).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_down_grp_f32(
    po: *mut f32,
    ma: *const u8,
    perm: *const u32,
    tiles: *const u32,
    meta: *const u32,
    dptrs: *const u64,
    n_in: u32,
    h: u32,
    ty: u32,
) {
    let tile = _block_idx_y() as u32;
    if tile >= *meta {
        return;
    }
    let e = *tiles.add(tile as usize * 3) as usize;
    let start = *tiles.add(tile as usize * 3 + 1) as usize;
    let cnt = *tiles.add(tile as usize * 3 + 2) as usize;
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let arow = (n_in as usize / 32) * 40;
    let mut xs = [0usize; GNT];
    let mut pairs = [0usize; GNT];
    un!(j < cnt => {
        let pr = *perm.add(start + j) as usize;
        pairs[j] = pr;
        xs[j] = pr * arow;
    });
    let db = *dptrs.add(e) as *const u8;
    let rb = math::gguf_row_bytes(n_in as usize, ty);
    let r0 = _block_idx_x() as usize * 16 + warp * 2;
    let r = dot_rows_grouped::<2>([db.add(r0 * rb), db.add((r0 + 1) * rb)], [ty, ty], ma, xs, cnt, n_in, lane);
    if lane == 0 {
        un!(j < cnt => {
            *po.add(pairs[j] * h as usize + r0) = r[0][j];
            *po.add(pairs[j] * h as usize + r0 + 1) = r[1][j];
        });
    }
}

/// `out[tok, i] = sum_k wts[tok * top_k + k] * po[(tok * top_k + k) * h + i]`. Launch: grid `(ceil(h / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_moe_sum_f32(out: *mut f32, po: *const f32, wts: *const f32, h: u32, top_k: u32) {
    let tok = _block_idx_y() as usize;
    let i = _block_idx_x() as usize * 256 + _thread_idx_x() as usize;
    if i >= h as usize {
        return;
    }
    let mut s = 0.0f32;
    let mut k = 0usize;
    while k < top_k as usize {
        let pr = tok * top_k as usize + k;
        s += *wts.add(pr) * *po.add(pr * h as usize + i);
        k += 1;
    }
    *out.add(tok * h as usize + i) = s;
}

// Grouped (expert-sorted) gate + up for `Q2_K` experts: the `moe_mmvq_up_*_gate_l32` contract of `moe_grouped.rs`
// (`ActQ8` input / output, local-expert pointer tables, `exp_offs` null = 64-slot decode buckets) for MiMo-V2.
// ------------------------------------------------------------------------------------------------

/// `inter_act[pair, row / 32] = ActQ8(silu(gate_e . x) * (up_e . x))` for the pairs of every active local expert, `TP = 4`
/// pairs per weight pass. Launch: grid `(n_ff / 32, rows_y)`, block 512 (16 warps x 2 rows).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn moe_mmvq_up_q2k_gate(
    inter_act: *mut u8,
    z_act: *const u8,
    up_ptrs: *const u64,
    gate_ptrs: *const u64,
    exp_counts: *const u32,
    exp_pairs: *const u32,
    exp_offs: *const u32,
    active: *const u32,
    n_active: *const u32,
    top_k: u32,
    n_in: u32,
    n_ff: u32,
    _act_kind: u32,
    _clamp: f32,
) {
    let sm = smem_f32();
    let t = _thread_idx_x() as u32;
    let lane = t & 31;
    let warp = (t >> 5) as usize;
    let h = (lane >> 3) & 1;
    let part = lane & 7;
    let nsb = n_in >> 8;
    let nblk = (n_in >> 5) as usize;
    let nblk_ff = (n_ff >> 5) as usize;
    let rb = nsb as usize * 84;
    let bx = _block_idx_x() as usize;
    let i0 = bx * 32 + warp * 2;
    let na = *n_active as usize;
    let gy = _grid_dim_y() as usize;
    let mut yi = _block_idx_y() as usize;
    while yi < na {
        let le = *active.add(yi) as usize;
        yi += gy;
        let cnt = *exp_counts.add(le) as usize;
        let gb = *gate_ptrs.add(le) as *const u8;
        let ub = *up_ptrs.add(le) as *const u8;
        let pairs = if exp_offs.is_null() { exp_pairs.add(le * 64) } else { exp_pairs.add(*exp_offs.add(le) as usize) };
        let rows = [gb.add(i0 * rb), ub.add(i0 * rb), gb.add((i0 + 1) * rb), ub.add((i0 + 1) * rb)];
        let mut p0 = 0usize;
        while p0 < cnt {
            let tc = if cnt - p0 < 4 { cnt - p0 } else { 4 };
            let mut prs = [0u32; 4];
            let mut xs = [core::ptr::null::<u8>(); 4];
            un!(j < 4 => {
                if j < tc {
                    prs[j] = *pairs.add(p0 + j);
                    xs[j] = z_act.add((prs[j] / top_k) as usize * nblk * 40);
                }
            });
            let mut acc = [[0.0f32; 4]; 4];
            let mut b = lane >> 4;
            while b < nsb {
                un!(r < 4 => {
                    let blk = rows[r].add(b as usize * 84);
                    un!(j < 4 => {
                        if j < tc {
                            acc[r][j] += q2k_blk(blk, xs[j].add(b as usize * 8 * 40), h, part);
                        }
                    });
                });
                b += 2;
            }
            un!(j < 4 => {
                if j < tc {
                    let g0 = warp_sum(acc[0][j]);
                    let u0 = warp_sum(acc[1][j]);
                    let g1 = warp_sum(acc[2][j]);
                    let u1 = warp_sum(acc[3][j]);
                    if lane == 0 {
                        *sm.add(j * 32 + warp * 2) = math::silu_one(g0) * u0;
                        *sm.add(j * 32 + warp * 2 + 1) = math::silu_one(g1) * u1;
                    }
                }
            });
            _syncthreads();
            if warp < tc {
                let v = *sm.add(warp * 32 + lane as usize);
                let pr = match warp {
                    0 => prs[0],
                    1 => prs[1],
                    2 => prs[2],
                    _ => prs[3],
                };
                quant_warp(inter_act.add((pr as usize * nblk_ff + bx) * 40), v, lane);
            }
            _syncthreads();
            p0 += 4;
        }
    }
}

/// [`q4_gdn_scan2_f32`] with a selectable key-head mapping (see `blocked`) and the Qwen3.5 `silu(z)` output gate
/// (Qwen4 uses `sigmoid(z)`), for the Qwen3.5 / 3.6 / Next family.
/// Gated delta rule for a chunk of `rows` tokens fused with the per-head RMS norm, `sigmoid(z)` gate and `ActQ8`
/// quantization of its output. One block (16 warps) per value head; warp `w` owns the state rows `8 w .. 8 w + 8`,
/// lane `l` the key columns `4 l .. 4 l + 4` of each (state row = `[128 (k)]` contiguous). Output rows `[rows, nv *
/// 128]`. Launch: grid `(nv)`, block 512.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_gdn_scan_f32(
    out: *mut f32,
    oa: *mut u8,
    qkv: *const f32,
    ba: *const f32,
    a_neg: *const f32,
    dt: *const f32,
    state: *mut f32,
    z: *const f32,
    zw: *const f32,
    rows: u32,
    nk: u32,
    nv: u32,
    qkv_stride: u32,
    ba_stride: u32,
    z_stride: u32,
    z_off: u32,
    eps: f32,
    blocked: u32,
) {
    let sm = smem_f32();
    let red = sm;
    let qn = sm.add(32);
    let kn = sm.add(160);
    let ys = sm.add(288);
    let hv = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let lane = (t & 31) as u32;
    let warp = t >> 5;
    // Qwen3.5 / 3.6 GGUFs store the value heads tiled (`hv % nk`, llama.cpp broadcast), Qwen3-Next interleaved
    // (`hv / (nv / nk)`, llama.cpp `repeat interleave`): `blocked != 0` selects the latter.
    let kh = if blocked != 0 { hv / (nv / nk) as usize } else { hv % nk as usize };
    let key_off = nk as usize * 128;
    let val_off = 2 * key_off;
    let mut s = [[0.0f32; 4]; 8];
    un!(r < 8 => {
        let p = state.add((hv * 128 + warp * 8 + r) * 128 + lane as usize * 4);
        s[r] = *(p as *const [f32; 4]);
    });
    let mut tk = 0usize;
    while tk < rows as usize {
        let base = qkv.add(tk * qkv_stride as usize);
        let qv = if t < 128 { *base.add(kh * 128 + t) } else { 0.0 };
        let kv_ = if t < 128 { *base.add(key_off + kh * 128 + t) } else { 0.0 };
        let sq = block_sum(qv * qv, red);
        let sk = block_sum(kv_ * kv_, red);
        let qs = inv_sqrt(sq + 1e-6) * inv_sqrt(128.0);
        let ks = inv_sqrt(sk + 1e-6);
        if t < 128 {
            *qn.add(t) = qv * qs;
            *kn.add(t) = kv_ * ks;
        }
        _syncthreads();
        let bap = ba.add(tk * ba_stride as usize);
        let beta = math::sigmoid_one(*bap.add(hv));
        let g = *a_neg.add(hv) * math::softplus_one(*bap.add(nv as usize + hv) + *dt.add(hv));
        let decay = math::expf(g);
        let q4 = *(qn.add(lane as usize * 4) as *const [f32; 4]);
        let k4 = *(kn.add(lane as usize * 4) as *const [f32; 4]);
        un!(r < 8 => {
            let vi = warp * 8 + r;
            let kvd = warp_sum(s[r][0] * k4[0] + s[r][1] * k4[1] + s[r][2] * k4[2] + s[r][3] * k4[3]);
            let delta = (*base.add(val_off + hv * 128 + vi) - decay * kvd) * beta;
            let mut o = 0.0f32;
            let mut j = 0;
            while j < 4 {
                s[r][j] = decay * s[r][j] + delta * k4[j];
                o += s[r][j] * q4[j];
                j += 1;
            }
            let o = warp_sum(o);
            if lane == 0 {
                *ys.add(vi) = o;
            }
        });
        _syncthreads();
        let yv = if t < 128 { *ys.add(t) } else { 0.0 };
        let ss = block_sum(yv * yv, red);
        if t < 128 {
            let inv = inv_sqrt(ss / 128.0 + eps);
            let zz = *z.add(tk * z_stride as usize + z_off as usize + hv * 128 + t);
            let o = yv * inv * *zw.add(t) * math::silu_one(zz);
            *out.add((tk * nv as usize + hv) * 128 + t) = o;
            quant_warp(oa.add(((tk * nv as usize + hv) * 4 + warp) * 40), o, lane);
        }
        _syncthreads();
        tk += 1;
    }
    un!(r < 8 => {
        let p = state.add((hv * 128 + warp * 8 + r) * 128 + lane as usize * 4);
        *(p as *mut [f32; 4]) = s[r];
    });
}

/// Re-encode GGUF-typed expert matrices (any `dequant_gguf_elem` type) as `Q8_0` (34 B blocks: f16 scale + 32 int8),
/// so a prefill chunk can run on the int8 tensor-core grouped MoE GEMM (`moe_w8a8_*`) while the resident weights stay
/// in their native, smaller K-quant format. `src_ptrs[e]` / `dst_ptrs[e]` are the device pointers of expert `e`'s
/// `[n_rows, n_in]` matrix. One warp per 32-element block. Launch: grid `(ceil(n_rows * n_in / 32 / 8), n_exp)`,
/// block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_kq_to_q8_0(
    dst_ptrs: *const u64,
    src_ptrs: *const u64,
    n_in: u32,
    n_rows: u32,
    ty: u32,
) {
    let e = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = (t & 31) as u32;
    let nb = n_in as usize / 32;
    let bi = _block_idx_x() as usize * 8 + (t >> 5);
    if bi >= n_rows as usize * nb {
        return;
    }
    let row = bi / nb;
    let blk = bi % nb;
    let src = (*src_ptrs.add(e) as *const u8).add(row * math::gguf_row_bytes(n_in as usize, ty));
    let l = lane as usize;
    // direct decode of the K-quants (the generic per-element path re-derives the block scales for every element)
    let v = if ty == 12 || ty == 13 {
        let sbp = src.add(blk / 8 * if ty == 12 { 144 } else { 176 });
        let j = (blk & 7) as u32;
        let d = h2f(*(sbp as *const u16));
        let dmin = h2f(*(sbp.add(2) as *const u16));
        let (sc, mn) = k4_scale_min(sbp.add(4), j);
        let (b, hi) = if ty == 12 {
            (*sbp.add(16 + 32 * (j as usize >> 1) + l), 0u8)
        } else {
            (*sbp.add(48 + 32 * (j as usize >> 1) + l), (*sbp.add(16 + l) >> j) & 1)
        };
        let nib = if j & 1 != 0 { b >> 4 } else { b & 15 };
        let q = (nib | (hi << 4)) as f32;
        d * sc as f32 * q - dmin * mn as f32
    } else if ty == 14 {
        let sbp = src.add(blk / 8 * 210);
        let j = blk & 7;
        let (hf, k) = (j >> 2, j & 3);
        let d = h2f(ld_u16_a2(sbp.add(208)));
        let lb = *sbp.add(64 * hf + (k & 1) * 32 + l);
        let nib = if k >= 2 { lb >> 4 } else { lb & 15 };
        let hb = (*sbp.add(128 + 32 * hf + l) >> (2 * k)) & 3;
        let q = ((nib | (hb << 4)) as i32 - 32) as f32;
        let sc = *(sbp.add(192 + 8 * hf + (l >> 4) + 2 * k) as *const i8) as f32;
        d * sc * q
    } else {
        math::dequant_gguf_elem(src, blk * 32 + l, ty)
    };
    let av = if v < 0.0 { -v } else { v };
    let amax = warp_max(av);
    let d = amax / 127.0;
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let sc = v * id;
    let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
    if qi > 127 {
        qi = 127;
    } else if qi < -127 {
        qi = -127;
    }
    let dst = (*dst_ptrs.add(e) as *mut u8).add(bi * 34);
    if lane == 0 {
        *(dst as *mut u16) = f2h(d);
    }
    *dst.add(2 + lane as usize) = (qi as i8) as u8;
}

/// Superblock-per-warp variant of [`q35_kq_to_q8_0`] for Q4_K / Q5_K / Q6_K rows with `n_in % 256 == 0`: a warp decodes
/// one 256-element super-block (8 sub-blocks, lane `l` owns element `l` of every sub-block) with one set of header
/// loads, then re-quantizes the 8 sub-blocks to `Q8_0` with 8 independent warp reductions (ILP).
/// Launch: grid `(ceil(n_rows * n_in / 256 / 8), n_exp)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_kq_to_q8_0_sb(
    dst_ptrs: *const u64,
    src_ptrs: *const u64,
    n_in: u32,
    n_rows: u32,
    ty: u32,
) {
    let e = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let nsb = n_in as usize / 256;
    let sbi = _block_idx_x() as usize * 8 + (t >> 5);
    if sbi >= n_rows as usize * nsb {
        return;
    }
    let (row, sb) = (sbi / nsb, sbi % nsb);
    let sz = if ty == 12 {
        144
    } else if ty == 13 {
        176
    } else {
        210
    };
    let sbp = (*src_ptrs.add(e) as *const u8).add(row * math::gguf_row_bytes(n_in as usize, ty) + sb * sz);
    let mut v = [0.0f32; 8];
    if ty == 12 || ty == 13 {
        let d = h2f(*(sbp as *const u16));
        let dmin = h2f(*(sbp.add(2) as *const u16));
        let qs = sbp.add(if ty == 12 { 16 } else { 48 });
        let mut b = [0u8; 4];
        let mut p = 0usize;
        while p < 4 {
            b[p] = *qs.add(32 * p + lane);
            p += 1;
        }
        let qh = if ty == 13 { *sbp.add(16 + lane) } else { 0u8 };
        let mut j = 0usize;
        while j < 8 {
            let (sc, mn) = k4_scale_min(sbp.add(4), j as u32);
            let byte = b[j >> 1];
            let nib = if j & 1 != 0 { byte >> 4 } else { byte & 15 };
            let hi = (qh >> j) & 1;
            let q = (nib | (hi << 4)) as f32;
            v[j] = d * sc as f32 * q - dmin * mn as f32;
            j += 1;
        }
    } else {
        let d = h2f(ld_u16_a2(sbp.add(208)));
        let mut hf = 0usize;
        while hf < 2 {
            let l0 = *sbp.add(64 * hf + lane);
            let l1 = *sbp.add(64 * hf + 32 + lane);
            let h = *sbp.add(128 + 32 * hf + lane);
            let mut k = 0usize;
            while k < 4 {
                let lb = if k & 1 != 0 { l1 } else { l0 };
                let nib = if k >= 2 { lb >> 4 } else { lb & 15 };
                let hb = (h >> (2 * k)) & 3;
                let q = ((nib | (hb << 4)) as i32 - 32) as f32;
                let sc = *(sbp.add(192 + 8 * hf + (lane >> 4) + 2 * k) as *const i8) as f32;
                v[4 * hf + k] = d * sc * q;
                k += 1;
            }
            hf += 1;
        }
    }
    let dst = (*dst_ptrs.add(e) as *mut u8).add((row * (n_in as usize / 32) + sb * 8) * 34);
    let mut j = 0usize;
    while j < 8 {
        let x = v[j];
        let av = if x < 0.0 { -x } else { x };
        let amax = warp_max(av);
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let sc = x * id;
        let mut qi = if sc >= 0.0 { (sc + 0.5) as i32 } else { (sc - 0.5) as i32 };
        if qi > 127 {
            qi = 127;
        } else if qi < -127 {
            qi = -127;
        }
        let o = dst.add(j * 34);
        if lane == 0 {
            *(o as *mut u16) = f2h(amax / 127.0);
        }
        *o.add(2 + lane) = (qi as i8) as u8;
        j += 1;
    }
}

// ------------------------------------------------------------------------------------------------
// Qwen3.5 prefill Gated DeltaNet: parallel prep + warp-per-state-row scan (no block syncs in the recurrence)
// ------------------------------------------------------------------------------------------------

/// Per-token inputs of the delta rule, computed for every row in parallel: `qn[row, kh, :] = q / |q| / sqrt(128)`,
/// `kn[row, kh, :] = k / |k|` (key heads `kh < nk`) and `bd[row] = [beta (nv) | decay (nv)]` with
/// `beta = sigmoid(b)`, `decay = exp(a_neg * softplus(a + dt))`. `qkv` rows hold `[q | k | v]` after conv + silu.
/// Launch: grid `(rows, nk + 1)`, block 128 (the last y block does the per-value-head scalars).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_gdn_prep_f32(
    qn: *mut f32,
    kn: *mut f32,
    bd: *mut f32,
    qkv: *const f32,
    ba: *const f32,
    a_neg: *const f32,
    dt: *const f32,
    nk: u32,
    nv: u32,
    qkv_stride: u32,
    ba_stride: u32,
) {
    let red = smem_f32();
    let row = _block_idx_x() as usize;
    let h = _block_idx_y() as usize;
    let t = _thread_idx_x() as usize;
    if h == nk as usize {
        if t < nv as usize {
            let bap = ba.add(row * ba_stride as usize);
            let beta = math::sigmoid_one(*bap.add(t));
            let g = *a_neg.add(t) * math::softplus_one(*bap.add(nv as usize + t) + *dt.add(t));
            *bd.add(row * 2 * nv as usize + t) = beta;
            *bd.add(row * 2 * nv as usize + nv as usize + t) = math::expf(g);
        }
        return;
    }
    let base = qkv.add(row * qkv_stride as usize);
    let key_off = nk as usize * 128;
    let qv = *base.add(h * 128 + t);
    let kv = *base.add(key_off + h * 128 + t);
    let sq = block_sum(qv * qv, red);
    let sk = block_sum(kv * kv, red);
    let qs = inv_sqrt(sq + 1e-6) * inv_sqrt(128.0);
    let ks = inv_sqrt(sk + 1e-6);
    *qn.add((row * nk as usize + h) * 128 + t) = qv * qs;
    *kn.add((row * nk as usize + h) * 128 + t) = kv * ks;
}

/// Gated delta rule over `rows` tokens, one warp per state row (value index `vi`): lane `l` holds the key columns
/// `4 l .. 4 l + 4` of that row, so a token costs two warp reductions and no block-level synchronisation. State layout
/// as [`q4_gdn_scan2_f32`] (`[nv, 128 (v), 128 (k)]` f32, in place). `y[row, hv * 128 + vi]` is the un-normalised
/// output. `blocked != 0` selects the interleaved value-head -> key-head mapping. Launch: grid `(nv, 32)`, block 128
/// (warp `w` -> `vi = 4 * blockIdx.y + w`).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_gdn_scan_w_f32(
    y: *mut f32,
    qn: *const f32,
    kn: *const f32,
    bd: *const f32,
    qkv: *const f32,
    state: *mut f32,
    rows: u32,
    nk: u32,
    nv: u32,
    qkv_stride: u32,
    blocked: u32,
) {
    let hv = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let lane = t & 31;
    let vi = _block_idx_y() as usize * 4 + (t >> 5);
    let kh = if blocked != 0 { hv / (nv / nk) as usize } else { hv % nk as usize };
    let val_off = 2 * nk as usize * 128;
    let sp = state.add((hv * 128 + vi) * 128 + lane * 4);
    let mut s = *(sp as *const [f32; 4]);
    let n = rows as usize;
    if n == 0 {
        return;
    }
    // software-pipelined loads of the next token
    let mut q4 = *(qn.add(kh * 128 + lane * 4) as *const [f32; 4]);
    let mut k4 = *(kn.add(kh * 128 + lane * 4) as *const [f32; 4]);
    let mut vv = *qkv.add(val_off + hv * 128 + vi);
    let mut beta = *bd.add(hv);
    let mut decay = *bd.add(nv as usize + hv);
    let mut tk = 0usize;
    while tk < n {
        let nx = if tk + 1 < n { tk + 1 } else { tk };
        let nq4 = *(qn.add((nx * nk as usize + kh) * 128 + lane * 4) as *const [f32; 4]);
        let nk4 = *(kn.add((nx * nk as usize + kh) * 128 + lane * 4) as *const [f32; 4]);
        let nvv = *qkv.add(nx * qkv_stride as usize + val_off + hv * 128 + vi);
        let nbeta = *bd.add(nx * 2 * nv as usize + hv);
        let ndecay = *bd.add(nx * 2 * nv as usize + nv as usize + hv);
        let kvd = warp_sum(s[0] * k4[0] + s[1] * k4[1] + s[2] * k4[2] + s[3] * k4[3]);
        let delta = (vv - decay * kvd) * beta;
        s[0] = decay * s[0] + delta * k4[0];
        s[1] = decay * s[1] + delta * k4[1];
        s[2] = decay * s[2] + delta * k4[2];
        s[3] = decay * s[3] + delta * k4[3];
        let o = warp_sum(s[0] * q4[0] + s[1] * q4[1] + s[2] * q4[2] + s[3] * q4[3]);
        if lane == 0 {
            *y.add((tk * nv as usize + hv) * 128 + vi) = o;
        }
        q4 = nq4;
        k4 = nk4;
        vv = nvv;
        beta = nbeta;
        decay = ndecay;
        tk += 1;
    }
    *(sp as *mut [f32; 4]) = s;
}

/// `out[row, h, :] = rms(y[row, h, :]) * w * silu(z[row, h, :])` plus the `ActQ8` quantization of the result (Qwen3.5
/// gates with `silu`, unlike [`q4_gdn_norm_f32`]). `z` rows are `z_stride` floats apart. Launch: grid `(rows * heads)`,
/// block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q35_gdn_norm_f32(
    out: *mut f32,
    oa: *mut u8,
    y: *const f32,
    z: *const f32,
    w: *const f32,
    heads: u32,
    z_stride: u32,
    eps: f32,
) {
    let red = smem_f32();
    let idx = _block_idx_x() as usize;
    let row = idx / heads as usize;
    let h = idx % heads as usize;
    let t = _thread_idx_x() as usize;
    let v = *y.add(idx * 128 + t);
    let ss = block_sum(v * v, red);
    let inv = inv_sqrt(ss / 128.0 + eps);
    let zz = *z.add(row * z_stride as usize + h * 128 + t);
    let o = v * inv * *w.add(t) * math::silu_one(zz);
    *out.add(idx * 128 + t) = o;
    quant_warp(oa.add((idx * 4 + (t >> 5)) * 40), o, (t & 31) as u32);
}
