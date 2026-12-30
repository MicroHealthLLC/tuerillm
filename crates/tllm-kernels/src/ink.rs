//! Inkling-2 / Inkling-2-Mini / Inkling-2-Small device kernels, written once as portable Rust.
//!
//! The same function bodies are
//!   * compiled to PTX for `nvptx64` (thin `extern "ptx-kernel"` wrappers live in
//!     `kernels/ink_k.rs`; thread/block indices and shared memory come from [`dev`]), and
//!   * run on the host through the tiny CUDA emulator in [`dev`] (`std::thread` per CUDA thread,
//!     a `Barrier` for `__syncthreads`), which is what `tests/ink_emul.rs` uses to check every
//!     kernel against a straightforward reference ported from the CPU model
//!     (`tllm-wgpu/src/cpu/inkling2.rs`) on machines without a GPU.
//!
//! Numeric definitions follow `inkling2.cpp` (llama.cpp) as ported in the CPU reference:
//! depth-attention `mix`, causal short convolutions with optional dynamic per-head taps, L2 clip,
//! NoPE relative-position-bias attention with a per-query sink logit, SiTU-GLU.

#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use crate::math;

/// Largest causal-conv kernel width the conv kernel keeps in registers.
pub const MAX_CONV: usize = 8;
/// Keys per tile of the attention kernel (= its block size).
pub const ATTN_TILE: usize = 128;
/// Max depth-attention states per query (`blocks + 1`).
pub const MAX_MIX_STATES: usize = 512;
/// Largest head dim / relative-bias width the attention kernel stages in shared memory.
pub const MAX_HEAD_DIM: usize = 256;
pub const MAX_N_REL: usize = 64;

#[cfg(target_arch = "nvptx64")]
pub mod dev {
    use core::arch::nvptx::*;

    #[inline(always)]
    pub unsafe fn tid() -> u32 {
        _thread_idx_x() as u32
    }
    #[inline(always)]
    pub unsafe fn bid_x() -> u32 {
        _block_idx_x() as u32
    }
    #[inline(always)]
    pub unsafe fn bid_y() -> u32 {
        _block_idx_y() as u32
    }
    #[inline(always)]
    pub unsafe fn bdim() -> u32 {
        _block_dim_x() as u32
    }
    #[inline(always)]
    pub unsafe fn sync() {
        _syncthreads()
    }
    /// This block's static shared scratch (2048 f32). Call at most once per kernel (the asm
    /// declares the `.shared` symbol in the kernel body).
    #[inline(always)]
    pub unsafe fn smem() -> *mut f32 {
        let p: u64;
        core::arch::asm!(
            ".shared .align 8 .b8 tllm_smem[8192];",
            "cvta.shared.u64 {0}, tllm_smem;",
            out(reg64) p,
        );
        p as *mut f32
    }
}

/// Host-side CUDA emulator: just enough of the execution model (thread/block ids, per-block shared
/// memory, `__syncthreads`) to run the portable kernel bodies in unit tests.
#[cfg(not(target_arch = "nvptx64"))]
pub mod dev {
    use std::cell::{Cell, RefCell};
    use std::sync::{Arc, Barrier};

    thread_local! {
        static TID: Cell<u32> = const { Cell::new(0) };
        static BID: Cell<(u32, u32)> = const { Cell::new((0, 0)) };
        static BDIM: Cell<u32> = const { Cell::new(1) };
        static SMEM: Cell<usize> = const { Cell::new(0) };
        static BAR: RefCell<Option<Arc<Barrier>>> = const { RefCell::new(None) };
    }

    pub unsafe fn tid() -> u32 {
        TID.with(|c| c.get())
    }
    pub unsafe fn bid_x() -> u32 {
        BID.with(|c| c.get().0)
    }
    pub unsafe fn bid_y() -> u32 {
        BID.with(|c| c.get().1)
    }
    pub unsafe fn bdim() -> u32 {
        BDIM.with(|c| c.get())
    }
    pub unsafe fn sync() {
        BAR.with(|b| b.borrow().as_ref().expect("sync outside launch").wait());
    }
    pub unsafe fn smem() -> *mut f32 {
        SMEM.with(|c| c.get()) as *mut f32
    }

    /// Run `f` for every thread of every block of a `grid = (x, y)` launch, `block` threads per block.
    /// Blocks run one after another (like a one-SM GPU); threads of a block run concurrently.
    pub fn launch<F: Fn() + Sync>(grid: (u32, u32), block: u32, f: F) {
        for by in 0..grid.1 {
            for bx in 0..grid.0 {
                let mut smem = vec![0f32; 2048];
                let sp = smem.as_mut_ptr() as usize;
                let bar = Arc::new(Barrier::new(block as usize));
                std::thread::scope(|s| {
                    for t in 0..block {
                        let bar = bar.clone();
                        let f = &f;
                        s.spawn(move || {
                            TID.with(|c| c.set(t));
                            BID.with(|c| c.set((bx, by)));
                            BDIM.with(|c| c.set(block));
                            SMEM.with(|c| c.set(sp));
                            BAR.with(|b| *b.borrow_mut() = Some(bar));
                            f();
                        });
                    }
                });
            }
        }
    }
}

use dev::*;

/// Sum `v` over the block; `red` is `bdim` floats of shared scratch. All threads get the total.
#[inline(always)]
unsafe fn block_sum(red: *mut f32, v: f32) -> f32 {
    let t = tid();
    *red.add(t as usize) = v;
    sync();
    let mut step = bdim() >> 1;
    while step > 0 {
        if t < step {
            *red.add(t as usize) += *red.add((t + step) as usize);
        }
        sync();
        step >>= 1;
    }
    let r = *red;
    sync();
    r
}

/// Max of `v` over the block (see [`block_sum`]).
#[inline(always)]
unsafe fn block_max(red: *mut f32, v: f32) -> f32 {
    let t = tid();
    *red.add(t as usize) = v;
    sync();
    let mut step = bdim() >> 1;
    while step > 0 {
        if t < step {
            let o = *red.add((t + step) as usize);
            if o > *red.add(t as usize) {
                *red.add(t as usize) = o;
            }
        }
        sync();
        step >>= 1;
    }
    let r = *red;
    sync();
    r
}

/// Depth-attention mix (`inkling2.cpp::mix`). For each token row `r` and query `q`:
/// score every state (`n_blocks` block tensors then `cur`, each RMS-normalized without weight) against
/// `query[q]`, softmax with `1/sqrt(h)`, and write `sum_s p_s * norm(state_s)` to the `q`-th output tensor.
/// `ptrs` is a device table of `n_q + n_blocks` base pointers: the `n_q` output tensors `[m][h]`, then the
/// `n_blocks` block tensors `[m][h]` (they need not be contiguous). Launch: grid `(m, n_q)`, block 256.
#[inline(always)]
pub unsafe fn k_mix(
    ptrs: *const u64,
    n_q: u32,
    n_blocks: u32,
    cur: *const f32,
    query: *const f32,
    m: u32,
    h: u32,
    eps: f32,
) {
    let _ = m;
    let r = bid_x();
    let q = bid_y();
    let t = tid();
    let bd = bdim();
    let sm = smem();
    let red = sm;
    let sc = sm.add(256);
    let inv = sm.add(256 + MAX_MIX_STATES);
    let n_states = n_blocks + 1;
    let qv = query.add((q * h) as usize);
    let inv_sqrt_h = 1.0 / math::sqrtf(h as f32);
    let row_of = |s: u32| -> *const f32 {
        if s < n_blocks {
            (*ptrs.add((n_q + s) as usize) as *const f32).add((r * h) as usize)
        } else {
            cur.add((r * h) as usize)
        }
    };
    for s in 0..n_states {
        let row = row_of(s);
        let mut ss = 0.0f32;
        let mut dot = 0.0f32;
        let mut j = t;
        while j < h {
            let v = *row.add(j as usize);
            ss += v * v;
            dot += v * *qv.add(j as usize);
            j += bd;
        }
        let ss = block_sum(red, ss);
        let dot = block_sum(red, dot);
        let inv_rms = math::rms_scale(ss, h as f32, eps);
        if t == 0 {
            *sc.add(s as usize) = dot * inv_rms * inv_sqrt_h;
            *inv.add(s as usize) = inv_rms;
        }
    }
    sync();
    if t == 0 {
        let mut mx = f32::NEG_INFINITY;
        for s in 0..n_states {
            let v = *sc.add(s as usize);
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0.0f32;
        for s in 0..n_states {
            let e = math::expf(*sc.add(s as usize) - mx);
            *sc.add(s as usize) = e;
            sum += e;
        }
        let rinv = 1.0 / if sum > 1e-12 { sum } else { 1e-12 };
        for s in 0..n_states {
            // Fold the softmax denominator and the per-state RMS scale into one weight.
            *sc.add(s as usize) = *sc.add(s as usize) * rinv * *inv.add(s as usize);
        }
    }
    sync();
    let dst = (*ptrs.add(q as usize) as *mut f32).add((r * h) as usize);
    let mut j = t;
    while j < h {
        let mut acc = 0.0f32;
        for s in 0..n_states {
            acc += *sc.add(s as usize) * *row_of(s).add(j as usize);
        }
        *dst.add(j as usize) = acc;
        j += bd;
    }
}

/// `out[r] = [rms(a[r]), rms(b[r])]` (unweighted RMSNorm of each half), `out` is `[m, 2h]`.
/// Launch: grid `(m, 1)`, block 256.
#[inline(always)]
pub unsafe fn k_cat_norm2(out: *mut f32, a: *const f32, b: *const f32, m: u32, h: u32, eps: f32) {
    let r = bid_x();
    if r >= m {
        return;
    }
    let t = tid();
    let bd = bdim();
    let red = smem();
    let ra = a.add((r * h) as usize);
    let rb = b.add((r * h) as usize);
    let mut sa = 0.0f32;
    let mut sb = 0.0f32;
    let mut j = t;
    while j < h {
        let va = *ra.add(j as usize);
        let vb = *rb.add(j as usize);
        sa += va * va;
        sb += vb * vb;
        j += bd;
    }
    let sa = math::rms_scale(block_sum(red, sa), h as f32, eps);
    let sb = math::rms_scale(block_sum(red, sb), h as f32, eps);
    let dst = out.add((r * 2 * h) as usize);
    let mut j = t;
    while j < h {
        *dst.add(j as usize) = *ra.add(j as usize) * sa;
        *dst.add((h + j) as usize) = *rb.add(j as usize) * sb;
        j += bd;
    }
}

/// Loop-control gate (`run_inkling2_control`): `out = cur - tanh(forget)*cur + tanh(gain)*msg` at element `i`.
#[inline(always)]
pub unsafe fn e_ctrl_apply(
    i: usize,
    out: *mut f32,
    cur: *const f32,
    msg: *const f32,
    gain: *const f32,
    forget: *const f32,
) {
    let c = *cur.add(i);
    *out.add(i) = c - math::libm_tanhf(*forget.add(i)) * c + math::libm_tanhf(*gain.add(i)) * *msg.add(i);
}

/// SiTU-GLU at element `i` of `mid[rows, n_ff]` from `gu[rows, 2*n_ff]` (`[gate | up]` per row):
/// `beta*tanh(g/beta)*sigmoid(g) * (lb>0 ? lb*tanh(u/lb) : u)`.
#[inline(always)]
pub unsafe fn e_situ(i: usize, mid: *mut f32, gu: *const f32, n_ff: u32, beta: f32, lin_beta: f32) {
    let n_ff = n_ff as usize;
    let row = i / n_ff;
    let col = i % n_ff;
    let g = *gu.add(row * 2 * n_ff + col);
    let u = *gu.add(row * 2 * n_ff + n_ff + col);
    let act = beta * math::libm_tanhf(g / beta) * math::sigmoid_one(g);
    let uv = if lin_beta > 0.0 { lin_beta * math::libm_tanhf(u / lin_beta) } else { u };
    *mid.add(i) = act * uv;
}

/// `out[i] = x[idx[i / h] * h + i % h]` (row gather).
#[inline(always)]
pub unsafe fn e_gather_rows(i: usize, out: *mut f32, x: *const f32, idx: *const u32, h: u32) {
    let h = h as usize;
    *out.add(i) = *x.add(*idx.add(i / h) as usize * h + i % h);
}

/// `out[idx[i / h] * h + i % h] += w[i / h] * y[i]` (weighted row scatter-add; `idx` unique per launch).
#[inline(always)]
pub unsafe fn e_scatter_add_w(i: usize, out: *mut f32, y: *const f32, idx: *const u32, w: *const f32, h: u32) {
    let h = h as usize;
    let row = i / h;
    *out.add(*idx.add(row) as usize * h + i % h) += *w.add(row) * *y.add(i);
}

/// Causal short convolution with residual (`inkling2.cpp::convolve`), one thread per
/// `(channel, item)`. `cur`/`out` are `[rows, n_ch]` (item `i` owns rows `item_start[i] ..
/// +item_len[i]`); the per-sequence history of the `(n_conv-1)` previous inputs of every channel
/// lives at `state_ptrs[i] + hist_off + c*(n_conv-1)` (channel-major, oldest first) and is advanced
/// in place. `dyn_taps` (nullable) is `[rows, n_heads_dyn, n_conv]`, used by full-attention K/V.
/// Launch: grid `(ceil(n_ch / 128), n_items)`, block 128. `cur` and `out` must not alias.
#[inline(always)]
pub unsafe fn k_convolve(
    out: *mut f32,
    cur: *const f32,
    weight: *const f32,
    dyn_taps: *const f32,
    state_ptrs: *const u64,
    hist_off: u32,
    item_start: *const u32,
    item_len: *const u32,
    n_ch: u32,
    n_conv: u32,
    n_heads_dyn: u32,
    t_chunk: u32,
    n_slices: u32,
) {
    let c = bid_x() * bdim() + tid();
    if c >= n_ch {
        return;
    }
    let it = (bid_y() / n_slices) as usize;
    let slice = (bid_y() % n_slices) as usize;
    let past = (n_conv - 1) as usize;
    let nc = n_conv as usize;
    let start = *item_start.add(it) as usize;
    let len = *item_len.add(it) as usize;
    let hist = (*state_ptrs.add(it) as *mut f32).add(hist_off as usize + c as usize * past);
    let w = weight.add(c as usize * nc);
    let has_dyn = !dyn_taps.is_null() && n_heads_dyn > 0;
    let scale = 1.0 / math::sqrtf(((if has_dyn { 2 } else { 1 }) * nc + 1) as f32);
    let head = if has_dyn { (c / (n_ch / n_heads_dyn)) as usize } else { 0 };
    let mut old = [0.0f32; MAX_CONV];
    for k in 0..past {
        old[k] = *hist.add(k);
    }
    // x[u] for u in 0..past+len: old history, then the item's `cur` column.
    let xat = |u: usize| -> f32 {
        if u < past {
            old[u]
        } else {
            *cur.add((start + u - past) * n_ch as usize + c as usize)
        }
    };
    // `t_chunk > 0`: this CTA (grid z) covers one time slice; the history is advanced by `k_conv_hist`.
    let (t_lo, t_hi) = if t_chunk == 0 {
        (0, len)
    } else {
        let lo = slice * t_chunk as usize;
        (lo, if lo + (t_chunk as usize) < len { lo + t_chunk as usize } else { len })
    };
    for t in t_lo..t_hi {
        let mut acc = 0.0f32;
        for k in 0..nc {
            acc += *w.add(k) * xat(t + k);
        }
        if has_dyn {
            let d_base = ((start + t) * n_heads_dyn as usize + head) * nc;
            for lag in 0..nc {
                acc += *dyn_taps.add(d_base + lag) * xat(t + (nc - 1 - lag));
            }
        }
        let row = (start + t) * n_ch as usize + c as usize;
        *out.add(row) = (*cur.add(row) + acc) * scale;
    }
    if t_chunk != 0 {
        return;
    }
    // New history = the last `past` values of the concatenated series.
    let mut fresh = [0.0f32; MAX_CONV];
    for k in 0..past {
        fresh[k] = xat(len + k);
    }
    for k in 0..past {
        *hist.add(k) = fresh[k];
    }
}

/// Advance the conv history after a time-sliced `k_convolve` (`t_chunk > 0`). Grid `(ceil(n_ch / 128), n_items)`.
#[inline(always)]
pub unsafe fn k_conv_hist(
    cur: *const f32,
    state_ptrs: *const u64,
    hist_off: u32,
    item_start: *const u32,
    item_len: *const u32,
    n_ch: u32,
    n_conv: u32,
) {
    let c = bid_x() * bdim() + tid();
    if c >= n_ch {
        return;
    }
    let it = bid_y() as usize;
    let past = (n_conv - 1) as usize;
    let start = *item_start.add(it) as usize;
    let len = *item_len.add(it) as usize;
    let hist = (*state_ptrs.add(it) as *mut f32).add(hist_off as usize + c as usize * past);
    let mut old = [0.0f32; MAX_CONV];
    for k in 0..past {
        old[k] = *hist.add(k);
    }
    let mut fresh = [0.0f32; MAX_CONV];
    for k in 0..past {
        let u = len + k;
        fresh[k] = if u < past { old[u] } else { *cur.add((start + u - past) * n_ch as usize + c as usize) };
    }
    for k in 0..past {
        *hist.add(k) = fresh[k];
    }
}

/// Per-`(token, head)` L2 clip. Optionally multiplies by `scale[head*vec_dim + d]`, rescales the row
/// so its L2 norm is at most `thr`, then multiplies by `tau[token]` (nullable). In place on
/// `data[token][head][vec_dim]`. Launch: grid `(n_tokens * n_heads, 1)`, block 128.
#[inline(always)]
pub unsafe fn k_l2_clip(data: *mut f32, scale: *const f32, tau: *const f32, n_heads: u32, vec_dim: u32, thr: f32) {
    let row = bid_x();
    let t = tid();
    let bd = bdim();
    let red = smem();
    let tok = (row / n_heads) as usize;
    let head = (row % n_heads) as usize;
    let base = row as usize * vec_dim as usize;
    let sc = if scale.is_null() { core::ptr::null() } else { scale.add(head * vec_dim as usize) };
    let mut ss = 0.0f32;
    let mut j = t;
    while j < vec_dim {
        let mut v = *data.add(base + j as usize);
        if !sc.is_null() {
            v *= *sc.add(j as usize);
        }
        ss += v * v;
        j += bd;
    }
    let norm = math::sqrtf(block_sum(red, ss));
    let f = if norm > thr { thr / norm } else { 1.0 };
    let tf = if tau.is_null() { 1.0 } else { *tau.add(tok) };
    let mut j = t;
    while j < vec_dim {
        let mut v = *data.add(base + j as usize);
        if !sc.is_null() {
            v *= *sc.add(j as usize);
        }
        *data.add(base + j as usize) = v * f * tf;
        j += bd;
    }
}

/// Relative-position-bias NoPE attention with per-query sink logit over a paged KV pool, for
/// prefill chunks and batched decode alike (`tok_item[t]` selects the sequence's block table,
/// `tok_pos[t]` is the absolute position of token `t`; keys `[max(0, pos-window+1), pos]` are visible).
///
/// score(j) = q.k_j * scale + sum_r rel_bias[(pos-j)*n_rel + r] * r_cur[r] (if pos-j < n_extent) - sink,
/// softmax over the scores plus one implicit logit `0` (the sink), value of the sink is zero.
/// Online-softmax over tiles of [`ATTN_TILE`] keys, one thread per key for scores and one thread per
/// output dim for the value accumulation. Launch: grid `(n_tokens, n_q_heads)`, block 128.
#[inline(always)]
pub unsafe fn k_attn(
    out: *mut f32,
    q: *const f32,
    r_cur: *const f32,
    sinks: *const f32,
    rel_bias: *const f32,
    k_pool: *const u8,
    v_pool: *const u8,
    block_tables: *const u32,
    tok_item: *const u32,
    tok_pos: *const u32,
    max_blocks: u32,
    block_size: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_rel: u32,
    n_extent: u32,
    window: u32,
    scale: f32,
    kv_dtype: u32,
) {
    let tok = bid_x() as usize;
    let qh = bid_y() as usize;
    let t = tid();
    let bd = bdim();
    let sm = smem();
    let ps = sm; // [ATTN_TILE] scores / probabilities
    let red = sm.add(ATTN_TILE); // [ATTN_TILE]
    let qs = sm.add(2 * ATTN_TILE); // [MAX_HEAD_DIM]
    let rs = sm.add(2 * ATTN_TILE + MAX_HEAD_DIM); // [MAX_N_REL]
    let hd = head_dim as usize;
    let nq = n_q_heads as usize;
    let item = *tok_item.add(tok) as usize;
    let pos = *tok_pos.add(tok) as usize;
    let gqa = if n_q_heads / n_kv_heads > 1 { n_q_heads / n_kv_heads } else { 1 } as usize;
    let kvh = if qh / gqa < n_kv_heads as usize { qh / gqa } else { n_kv_heads as usize - 1 };
    let kv_dim = n_kv_heads as usize * hd;
    let window = window as usize;
    let k_start = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
    let k_end = pos + 1;
    let bt = block_tables.add(item * max_blocks as usize);

    let mut d = t as usize;
    while d < hd {
        *qs.add(d) = *q.add((tok * nq + qh) * hd + d);
        d += bd as usize;
    }
    let nr = n_rel as usize;
    let mut r = t as usize;
    while r < nr {
        *rs.add(r) = *r_cur.add((tok * nq + qh) * nr + r);
        r += bd as usize;
    }
    sync();
    let sink = *sinks.add(tok * nq + qh);

    // The implicit sink element: running max 0, running denominator exp(0 - 0) = 1.
    let mut m_run = 0.0f32;
    let mut l_run = 1.0f32;
    let mut acc = [0.0f32; 2];
    let mut base = k_start;
    while base < k_end {
        let tile_n = if k_end - base < bd as usize { k_end - base } else { bd as usize };
        let j = base + t as usize;
        let mut s = f32::NEG_INFINITY;
        if j < k_end {
            let slot = *bt.add(j / block_size as usize) as usize * block_size as usize + j % block_size as usize;
            let kb = slot * kv_dim + kvh * hd;
            let mut dot = 0.0f32;
            for dd in 0..hd {
                dot += *qs.add(dd) * math::read_kv_elem(k_pool, kb + dd, kv_dtype);
            }
            let dist = pos - j;
            let mut rb = 0.0f32;
            if dist < n_extent as usize {
                for rr in 0..nr {
                    rb += *rel_bias.add(dist * nr + rr) * *rs.add(rr);
                }
            }
            s = dot * scale + rb - sink;
        }
        let tmax = block_max(red, s);
        let m_new = if tmax > m_run { tmax } else { m_run };
        let corr = math::expf(m_run - m_new);
        let p = if j < k_end { math::expf(s - m_new) } else { 0.0 };
        *ps.add(t as usize) = p;
        let tsum = block_sum(red, p);
        l_run = l_run * corr + tsum;
        m_run = m_new;
        for i in 0..2usize {
            let dd = t as usize + i * bd as usize;
            if dd < hd {
                let mut a = acc[i] * corr;
                for jj in 0..tile_n {
                    let jp = base + jj;
                    let slot =
                        *bt.add(jp / block_size as usize) as usize * block_size as usize + jp % block_size as usize;
                    a += *ps.add(jj) * math::read_kv_elem(v_pool, slot * kv_dim + kvh * hd + dd, kv_dtype);
                }
                acc[i] = a;
            }
        }
        sync();
        base += bd as usize;
    }
    let inv = 1.0 / if l_run > 1e-12 { l_run } else { 1e-12 };
    for i in 0..2usize {
        let dd = t as usize + i * bd as usize;
        if dd < hd {
            *out.add((tok * nq + qh) * hd + dd) = acc[i] * inv;
        }
    }
}
