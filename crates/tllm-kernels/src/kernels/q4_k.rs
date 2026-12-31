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
unsafe fn smem_f32() -> *mut f32 {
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
unsafe fn h2f(h: u16) -> f32 {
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

// ------------------------------------------------------------------------------------------------
// Hyper-connections
// ------------------------------------------------------------------------------------------------

/// Group RMS norm of every `(row, stream)` of `x [rows, hc, d]` times `gamma [hc * d]`.
/// Launch: grid `(rows * hc)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_norm_f32(
    xn: *mut f32,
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
    i = t;
    while i < d as usize {
        *xn.add(idx * d as usize + i) = *xp.add(i) * inv * *gamma.add(s * d as usize + i);
        i += 256;
    }
}

/// `v` rows hold `[lo_dim | hc]` (`v_stride` floats): `lo = silu(v / hc)`, `injw = 2 sigmoid(v_inj / hc)`.
/// Launch: grid `(rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_act_f32(
    lo: *mut f32,
    injw: *mut f32,
    v: *const f32,
    lo_dim: u32,
    hc: u32,
    v_stride: u32,
    inv_hc: f32,
) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let mut i = t;
    while i < lo_dim as usize {
        *lo.add(row * lo_dim as usize + i) = math::silu_one(*v.add(row * v_stride as usize + i) * inv_hc);
        i += 256;
    }
    if t < hc as usize {
        let x = *v.add(row * v_stride as usize + lo_dim as usize + t) * inv_hc;
        *injw.add(row * hc as usize + t) = 2.0 * math::sigmoid_one(x);
    }
}

/// `out[row, i] = mean_s xn[row, s, i] * sigmoid(gate[row, s, i])`. Launch: grid `(ceil(d / 256), rows)`, block 256.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_hc_mix_f32(out: *mut f32, xn: *const f32, gate: *const f32, d: u32, hc: u32) {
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
    *out.add(row * d as usize + i) = acc / hc as f32;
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
    state: *const f32,
    c_dim: u32,
    k: u32,
    stride: u32,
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
    *out.add(idx * 128 + t) = v * inv * *w.add(t) * math::sigmoid_one(zz);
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
    pos0: u32,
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
    let pos = pos0 as usize + row;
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
/// `sel[row, 0..n_sel]` (position, `-1` = skip) when `sel` is non-null, else `0..=pos0+row`.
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
    pos0: u32,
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
    let pos = pos0 as usize + row;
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
pub unsafe extern "ptx-kernel" fn q4_idx_store_f32(raw: *mut f32, k: *const f32, pos0: u32) {
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    *raw.add((pos0 as usize + row) * 128 + t) = *k.add(row * 128 + t);
}

/// Pooled key of group `g0 + b`: mean of `ratio` raw keys, RMS-normed with `kw`, roped at the group start position
/// (`cs` row `b`). Writes `pooled[(g0 + b) * 128]`. Launch: grid `(n_groups)`, block 128.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn q4_idx_pool_f32(
    pooled: *mut f32,
    raw: *const f32,
    kw: *const f32,
    cs: *const f32,
    g0: u32,
    ratio: u32,
    rot: u32,
    eps: f32,
) {
    let red = smem_f32();
    let b = _block_idx_x() as usize;
    let g = g0 as usize + b;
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
    pos0: u32,
    nh: u32,
    ratio: u32,
    budget: u32,
    ng_max: u32,
) {
    let sm = smem_f32();
    let row = _block_idx_x() as usize;
    let t = _thread_idx_x() as usize;
    let pos = pos0 as usize + row;
    let ng = (pos + 1) / ratio as usize;
    let kg = (budget / ratio) as usize;
    let n_sel = (budget + ratio - 1) as usize;
    let sp = scratch.add(row * ng_max as usize);
    let selp = sel.add(row * n_sel);
    // scores
    let mut g = t;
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
