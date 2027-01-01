//! Zero-VRAM, 100% lossless suffix/prompt-lookup + polynomial numeric-progression drafter.
//!
//! Ported from Niko1221/Strata (MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors)
//! `engine/src/spec/suffix_drafter.cpp` & `engine/include/strata/spec/suffix_drafter.hpp`.
//!
//! Provides:
//! - **3-gram + 6-gram open-addressing hash index** (`WAYS = 8`) with an O(1) sequential cursor
//!   hint so common code trigrams (indentation, braces, semicolons) do not evict longer matches.
//! - **Optional 128K Incremental Suffix Automaton (`SamEngine`)** with O(1)-amortized updates,
//!   inline single-edge storage, O(1) longest-suffix lookup, and multi-branch Dirichlet-smoothed
//!   continuation probabilities.
//! - **Polynomial numeric-progression drafter** (degree 0..3 backward-difference tables across
//!   periodic columns `p = 1..=8`, preserving zero-padding and completing partial trailing numbers
//!   or separators).
//! - **Consensus mode** for repeated structured records (proposes only the continuation agreed upon
//!   by multiple occurrences, or a single occurrence meeting a minimum match threshold).
//! - **Confidence / hit tracking & silence tracker** so adaptive controllers can dynamically enable,
//!   pause, or disable speculative lookup.
//!
//! Pure Rust, zero `unsafe`, zero external dependencies.

const WAYS: usize = 8;
const NO_POS: u32 = u32::MAX;
const SAM_MAX_TOKENS: usize = 135_168;
const MAX_ONLINE_PROP_HOPS: usize = 64;
const MAX_BRANCH_SCAN: usize = 64;
const SAM_MAX_BRANCHES: usize = 3;
const SAM_MAX_CONT: usize = 28;
const SILENCE_WINDOW: usize = 8;
const SILENCE_ROUNDS: usize = 16;

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Which strategy produced a draft proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftSource {
    #[default]
    None,
    /// Raw suffix lookup (hash tables or incremental SAM).
    Suffix,
    /// Polynomial numeric-progression continuation.
    Numeric,
    /// Multi-occurrence consensus continuation.
    Consensus,
}

/// Cumulative hit/acceptance statistics for adaptive controller feedback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SuffixStats {
    pub total_proposals: u64,
    pub total_observed_rounds: u64,
    pub total_accepted_rounds: u64,
    pub total_proposed_tokens: u64,
    pub total_accepted_tokens: u64,
    pub suffix_proposals: u64,
    pub numeric_proposals: u64,
    pub consensus_proposals: u64,
}

impl SuffixStats {
    /// Fraction of proposed tokens accepted (`0.0` when none observed).
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_proposed_tokens == 0 {
            0.0
        } else {
            self.total_accepted_tokens as f64 / self.total_proposed_tokens as f64
        }
    }

    /// Fraction of observed rounds that accepted at least one drafted token (`0.0` when none observed).
    pub fn hit_rate(&self) -> f64 {
        if self.total_observed_rounds == 0 {
            0.0
        } else {
            self.total_accepted_rounds as f64 / self.total_observed_rounds as f64
        }
    }

    /// Mean accepted tokens per observed round (`0.0` when none observed).
    pub fn mean_accepted(&self) -> f64 {
        if self.total_observed_rounds == 0 {
            0.0
        } else {
            self.total_accepted_tokens as f64 / self.total_observed_rounds as f64
        }
    }
}

/// Sliding-window silence tracker to pause unproductive lookup rounds temporarily.
#[derive(Debug, Clone)]
pub struct SilenceTracker {
    ring: [u8; SILENCE_WINDOW],
    prop_ring: [u16; SILENCE_WINDOW],
    acc_ring: [u16; SILENCE_WINDOW],
    count: usize,
    pos: usize,
    silent_for: usize,
}

impl Default for SilenceTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl SilenceTracker {
    pub fn new() -> Self {
        Self {
            ring: [0; SILENCE_WINDOW],
            prop_ring: [0; SILENCE_WINDOW],
            acc_ring: [0; SILENCE_WINDOW],
            count: 0,
            pos: 0,
            silent_for: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn is_silenced(&self) -> bool {
        self.silent_for > 0
    }

    pub fn silent_remaining(&self) -> usize {
        self.silent_for
    }

    /// Returns `true` (and decrements the countdown) if currently silenced.
    pub fn check_and_tick(&mut self) -> bool {
        if self.silent_for > 0 {
            self.silent_for -= 1;
            true
        } else {
            false
        }
    }

    /// Record one verification round.
    ///
    /// When `yield_mode` is `false`, silences after 8 consecutive 0-accept rounds.
    /// When `yield_mode` is `true`, silences when yield `< 0.25` AND mean accepted `< 2.0`.
    pub fn observe(&mut self, proposed: usize, accepted: usize, yield_mode: bool) {
        if proposed == 0 {
            return;
        }
        let acc_clamped = accepted.min(proposed);
        self.ring[self.pos] = u8::from(acc_clamped > 0);
        self.prop_ring[self.pos] = proposed.min(u16::MAX as usize) as u16;
        self.acc_ring[self.pos] = acc_clamped.min(u16::MAX as usize) as u16;
        self.pos = (self.pos + 1) % SILENCE_WINDOW;
        if self.count < SILENCE_WINDOW {
            self.count += 1;
        }
        if self.count == SILENCE_WINDOW {
            let silence = if !yield_mode {
                self.ring.iter().all(|&h| h == 0)
            } else {
                let sum_prop: usize = self.prop_ring.iter().map(|&v| v as usize).sum();
                let sum_acc: usize = self.acc_ring.iter().map(|&v| v as usize).sum();
                sum_prop > 0 && sum_acc * 4 < sum_prop && sum_acc < 2 * SILENCE_WINDOW
            };
            if silence {
                self.silent_for = SILENCE_ROUNDS;
                self.ring = [0; SILENCE_WINDOW];
                self.prop_ring = [0; SILENCE_WINDOW];
                self.acc_ring = [0; SILENCE_WINDOW];
                self.count = 0;
                self.pos = 0;
            }
        }
    }
}

/// One distinct continuation branch following a matched suffix in the incremental SAM.
#[derive(Debug, Clone)]
pub struct SamBranch {
    pub next_tok: u32,
    pub source_pos: u32,
    pub count: u32,
    pub last_pos: u32,
    pub cont_toks: Vec<u32>,
    pub step_prob: Vec<f32>,
}

/// Multi-branch result from a 128K Incremental Suffix Automaton query.
#[derive(Debug, Clone)]
pub struct SamProposal {
    pub match_len: usize,
    pub occ_count: u32,
    pub most_recent_end_pos: u32,
    pub hist_len: usize,
    pub source: DraftSource,
    pub branches: Vec<SamBranch>,
}

/// Dirichlet-smoothed empirical SAM first-token continuation probability.
pub fn sam_calibrate_first_prob(
    match_len: usize,
    c_branch: u32,
    c_total: u32,
    hist_len: u32,
    last_pos: u32,
    is_dominant: bool,
) -> f32 {
    if match_len < 2 || c_total == 0 {
        return 0.0;
    }
    let pi = match match_len {
        2 => 0.16,
        3 => 0.24,
        4 => 0.44,
        5 => 0.68,
        6 => 0.82,
        7 => 0.90,
        8 => 0.95,
        _ => (0.95 + 0.008 * (match_len - 8) as f32).min(0.985),
    };
    let alpha0 = (1.40 / (match_len.saturating_sub(1).max(1)) as f32).max(0.20);
    let prior_share = if is_dominant { 0.65 } else { 0.15 };
    let q_dir = (c_branch as f32 + alpha0 * prior_share) / (c_total as f32 + alpha0);
    let mult_boost = if c_branch >= 2 && c_branch == c_total {
        if match_len <= 4 {
            1.20
        } else {
            1.08
        }
    } else {
        1.0
    };
    let dist = hist_len.saturating_sub(last_pos.saturating_add(1));
    let rec_exp = (-(dist as f32) / 2048.0).exp();
    let w_rec = if match_len >= 8 {
        0.96 + 0.05 * rec_exp
    } else if match_len >= 6 {
        0.86 + 0.18 * rec_exp
    } else {
        0.80 + 0.26 * rec_exp
    };
    (pi * q_dir * mult_boost * w_rec).clamp(0.04, 0.988)
}

/// Dirichlet-smoothed empirical SAM per-step continuation survival probability at step `k >= 1`.
pub fn sam_calibrate_step_prob(match_len: usize, c_step: u32, c_step_total: u32) -> f32 {
    let base = match match_len {
        0..=3 => 0.56,
        4 => 0.67,
        5 => 0.77,
        6 => 0.84,
        7 => 0.89,
        8..=9 => 0.935,
        10..=11 => 0.95,
        12..=15 => 0.97,
        _ => 0.984,
    };
    if c_step_total == 0 || c_step >= c_step_total {
        return base;
    }
    let alpha = (1.0 / (match_len.saturating_sub(2).max(1)) as f32).max(0.20);
    let q = (c_step as f32 + 0.5 * alpha) / (c_step_total as f32 + alpha);
    (base * q).clamp(0.10, 0.984)
}

// ---------------------------------------------------------------------------
// Polynomial numeric-progression drafter (degree 0..3 over periodic columns)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Seg {
    s: usize,
    e: usize,
    num: bool,
}

#[derive(Clone, Copy, Default)]
struct ColFit {
    ok: bool,
    deg: usize,
    at: usize,
    tab: [i64; 4],
}

impl ColFit {
    fn advance(&mut self) -> Option<i64> {
        for k in (0..self.deg).rev() {
            self.tab[k] = self.tab[k].checked_add(self.tab[k + 1])?;
        }
        Some(self.tab[0])
    }
}

fn fit_column(v: &[i64]) -> Option<ColFit> {
    let t = v.len();
    if !(3..=8).contains(&t) {
        return None;
    }
    let mut lvl = [[0i64; 8]; 4];
    let mut len = [0usize; 4];
    lvl[0][..t].copy_from_slice(v);
    len[0] = t;
    for k in 1..4 {
        len[k] = len[k - 1].saturating_sub(1);
        for i in 0..len[k] {
            lvl[k][i] = lvl[k - 1][i + 1].checked_sub(lvl[k - 1][i])?;
        }
    }
    for deg in 0..4 {
        let need = if deg == 0 { 3 } else { deg + 2 };
        if t < need || len[deg] < 2 {
            continue;
        }
        let first = lvl[deg][0];
        if lvl[deg][1..len[deg]].iter().all(|&x| x == first) {
            let mut fit = ColFit { ok: true, deg, at: 0, tab: [0; 4] };
            for k in 0..=deg {
                fit.tab[k] = lvl[k][len[k] - 1];
            }
            return Some(fit);
        }
    }
    None
}

/// Numeric progression drafter over contiguous decimal digit tokens `digit0 .. digit0 + 10`.
///
/// Detects periodic sequences (`p = 1..=8`) of decimal numbers separated by identical token spans,
/// fits a degree 0..3 backward-difference polynomial per column, preserves zero-padding width, and
/// completes both partial trailing numbers and partial trailing separators.
pub fn numeric_progression_draft(hist: &[u32], digit0: u32, max_k: usize) -> Vec<u32> {
    let n = hist.len();
    if n < 8 || max_k == 0 {
        return Vec::new();
    }
    let d_end = digit0.saturating_add(10);
    let is_digit = |t: u32| t >= digit0 && t < d_end;
    let w = n.min(400);
    let mut segs = Vec::with_capacity(96);
    let mut i = n - w;
    while i < n {
        let d = is_digit(hist[i]);
        let mut j = i + 1;
        while j < n && is_digit(hist[j]) == d {
            j += 1;
        }
        segs.push(Seg { s: i, e: j, num: d });
        i = j;
    }
    if segs.len() > 1 {
        segs.remove(0); // the first segment may be cut by the window boundary
    }
    let ns: Vec<usize> = segs.iter().enumerate().filter_map(|(k, g)| g.num.then_some(k)).collect();
    let m = ns.len();
    if m < 4 {
        return Vec::new();
    }
    let ends_num = segs[segs.len() - 1].num;
    let kn = if ends_num { m - 1 } else { m };
    let mut val = vec![-1i64; kn];
    for idx in 0..kn {
        let g = segs[ns[idx]];
        if g.e - g.s > 12 {
            continue;
        }
        let mut x = 0i64;
        for &tok in &hist[g.s..g.e] {
            x = x * 10 + (tok - digit0) as i64;
        }
        val[idx] = x;
    }
    let sep_slice = |idx: usize| -> &[u32] {
        let g = segs[ns[idx] + 1];
        &hist[g.s..g.e]
    };

    for p in 1..=8usize {
        if m < 3 * p + 1 {
            break;
        }
        let mut same = true;
        for idx in (m - 1 - 2 * p)..=(m - 2) {
            if sep_slice(idx) != sep_slice(idx - p) {
                same = false;
                break;
            }
        }
        if !same {
            continue;
        }
        let tsep = |c: usize| -> Option<usize> {
            let mut j = m - 2;
            loop {
                if j % p == c {
                    return Some(j);
                }
                if j == 0 {
                    return None;
                }
                j -= 1;
            }
        };

        let mut fits = [ColFit::default(); 8];
        let mut pad_width = [0usize; 8];
        for c in 0..p {
            let mut v = Vec::with_capacity(6);
            let mut last = None;
            let mut col_w = None;
            let mut same_w = true;
            let mut has_lz = false;
            for idx in (0..kn).rev() {
                if v.len() >= 6 {
                    break;
                }
                if idx % p != c {
                    continue;
                }
                if val[idx] < 0 {
                    v.clear();
                    break;
                }
                if last.is_none() {
                    last = Some(idx);
                }
                let g = segs[ns[idx]];
                let gw = g.e - g.s;
                match col_w {
                    None => col_w = Some(gw),
                    Some(prev_w) if prev_w != gw => same_w = false,
                    _ => {}
                }
                if gw > 1 && hist[g.s] == digit0 {
                    has_lz = true;
                }
                v.push(val[idx]);
            }
            v.reverse();
            if let (Some(last_idx), Some(mut fit)) = (last, fit_column(&v)) {
                fit.at = last_idx;
                fits[c] = fit;
                if same_w && has_lz {
                    if let Some(cw) = col_w {
                        if cw >= 2 {
                            pad_width[c] = cw;
                        }
                    }
                }
            }
        }

        let fmt_num = |c: usize, x: i64| -> String {
            let s = x.to_string();
            if pad_width[c] > s.len() {
                let mut padded = String::with_capacity(pad_width[c]);
                for _ in 0..(pad_width[c] - s.len()) {
                    padded.push('0');
                }
                padded.push_str(&s);
                padded
            } else {
                s
            }
        };

        let mut number_at = |idx: usize| -> Option<i64> {
            let c = idx % p;
            if !fits[c].ok {
                return None;
            }
            let f = &mut fits[c];
            let mut x = f.tab[0];
            while f.at < idx {
                x = f.advance()?;
                f.at += p;
            }
            (x >= 0).then_some(x)
        };

        let mut toks = Vec::with_capacity(max_k.min(64));
        let mut idx = m - 1;
        if ends_num {
            let Some(x) = number_at(idx) else { continue };
            let d = fmt_num(idx % p, x);
            let g = segs[segs.len() - 1];
            let lp = g.e - g.s;
            let bytes = d.as_bytes();
            if bytes.len() < lp {
                continue;
            }
            if !bytes[..lp].iter().enumerate().all(|(j, &b)| (b - b'0') as u32 == hist[g.s + j] - digit0) {
                continue;
            }
            for &b in &bytes[lp..] {
                toks.push(digit0 + (b - b'0') as u32);
            }
            let Some(t) = tsep(idx % p) else { continue };
            toks.extend_from_slice(sep_slice(t));
        } else {
            let Some(t) = tsep(idx % p) else { continue };
            let sep = sep_slice(t);
            let g = segs[segs.len() - 1];
            let partial = &hist[g.s..g.e];
            if partial.len() > sep.len() || &sep[..partial.len()] != partial {
                continue;
            }
            toks.extend_from_slice(&sep[partial.len()..]);
        }

        while toks.len() < max_k {
            idx += 1;
            let Some(x) = number_at(idx) else { break };
            let d = fmt_num(idx % p, x);
            for b in d.bytes() {
                toks.push(digit0 + (b - b'0') as u32);
            }
            let Some(t) = tsep(idx % p) else { break };
            toks.extend_from_slice(sep_slice(t));
        }

        if !toks.is_empty() {
            toks.truncate(max_k);
            return toks;
        }
    }

    Vec::new()
}

// ---------------------------------------------------------------------------
// 3-gram / 6-gram open-addressing hash slot table
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64, // hash | 1 (0 = empty)
    pos: [u32; WAYS],
    n: u8,
}

// ---------------------------------------------------------------------------
// O(1)-amortized 128K Incremental Suffix Automaton
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SamState {
    link: i32,
    len: i32,
    edge0_tok: u32,
    edge0_next: i32,
    head_edge: i32,
    last_end: u32,
    prev_end: u32,
    occ_count: u32,
}

impl Default for SamState {
    fn default() -> Self {
        Self {
            link: -1,
            len: 0,
            edge0_tok: 0,
            edge0_next: -1,
            head_edge: -1,
            last_end: NO_POS,
            prev_end: NO_POS,
            occ_count: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct SamEdge {
    state: i32,
    tok: u32,
    next: i32,
    next_from_state: i32,
}

impl Default for SamEdge {
    fn default() -> Self {
        Self { state: -1, tok: 0, next: -1, next_from_state: -1 }
    }
}

struct SamEngine {
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    used_slots: Vec<u32>,
    pos_to_state: Vec<i32>,
    cnt: Vec<i32>,
    order: Vec<i32>,
    clone_tmp: Vec<(u32, i32)>,
    edge_mask: usize,
    edge_count: usize,
    last: i32,
    stats_dirty: bool,
}

impl SamEngine {
    fn new() -> Self {
        let cap = 1usize << 14;
        Self {
            states: vec![SamState::default()],
            edges: vec![SamEdge::default(); cap],
            used_slots: Vec::new(),
            pos_to_state: Vec::new(),
            cnt: Vec::new(),
            order: Vec::new(),
            clone_tmp: Vec::new(),
            edge_mask: cap - 1,
            edge_count: 0,
            last: 0,
            stats_dirty: false,
        }
    }

    #[inline]
    fn edge_key(st: i32, tok: u32) -> u64 {
        ((st as u32 as u64) << 32) | (tok as u64)
    }

    #[inline]
    fn merge_pos(dst: &mut SamState, pos: u32) {
        if pos == NO_POS {
            return;
        }
        if dst.last_end == NO_POS {
            dst.last_end = pos;
        } else if pos > dst.last_end {
            dst.prev_end = dst.last_end;
            dst.last_end = pos;
        } else if pos < dst.last_end && (dst.prev_end == NO_POS || pos > dst.prev_end) {
            dst.prev_end = pos;
        }
    }

    fn reset(&mut self) {
        self.states.clear();
        self.states.push(SamState::default());
        self.pos_to_state.clear();
        if !self.edges.is_empty() {
            if self.used_slots.len() <= self.edges.len() / 4 {
                for &idx in &self.used_slots {
                    self.edges[idx as usize] = SamEdge::default();
                }
            } else {
                self.edges.fill(SamEdge::default());
            }
        }
        self.used_slots.clear();
        self.edge_count = 0;
        self.last = 0;
        self.stats_dirty = false;
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut c = 16usize;
        while c < new_cap {
            c <<= 1;
        }
        let mut ntab = vec![SamEdge::default(); c];
        let nmask = c - 1;
        self.used_slots.clear();
        for s in &mut self.states {
            s.head_edge = -1;
        }
        for e in &self.edges {
            if e.state < 0 {
                continue;
            }
            let mut idx = (mix(Self::edge_key(e.state, e.tok)) as usize) & nmask;
            while ntab[idx].state >= 0 {
                idx = (idx + 1) & nmask;
            }
            let st_idx = e.state as usize;
            ntab[idx] =
                SamEdge { state: e.state, tok: e.tok, next: e.next, next_from_state: self.states[st_idx].head_edge };
            self.states[st_idx].head_edge = idx as i32;
            self.used_slots.push(idx as u32);
        }
        self.edges = ntab;
        self.edge_mask = nmask;
    }

    #[inline]
    fn find_edge(&self, st: i32, tok: u32) -> i32 {
        let s = &self.states[st as usize];
        if s.edge0_next < 0 {
            return -1;
        }
        if s.edge0_tok == tok {
            return s.edge0_next;
        }
        if s.head_edge < 0 {
            return -1;
        }
        let mut idx = (mix(Self::edge_key(st, tok)) as usize) & self.edge_mask;
        while self.edges[idx].state >= 0 {
            if self.edges[idx].state == st && self.edges[idx].tok == tok {
                return self.edges[idx].next;
            }
            idx = (idx + 1) & self.edge_mask;
        }
        -1
    }

    #[inline]
    fn set_edge(&mut self, st: i32, tok: u32, target: i32) {
        let s = &mut self.states[st as usize];
        if s.edge0_next < 0 || s.edge0_tok == tok {
            s.edge0_tok = tok;
            s.edge0_next = target;
            return;
        }
        if (self.edge_count + 1) * 5 >= self.edges.len() * 3 {
            self.rehash(self.edges.len() * 2);
        }
        let mut idx = (mix(Self::edge_key(st, tok)) as usize) & self.edge_mask;
        while self.edges[idx].state >= 0 {
            if self.edges[idx].state == st && self.edges[idx].tok == tok {
                self.edges[idx].next = target;
                return;
            }
            idx = (idx + 1) & self.edge_mask;
        }
        let head = self.states[st as usize].head_edge;
        self.edges[idx] = SamEdge { state: st, tok, next: target, next_from_state: head };
        self.states[st as usize].head_edge = idx as i32;
        self.used_slots.push(idx as u32);
        self.edge_count += 1;
    }

    fn extend_one(&mut self, tok: u32, pos: u32, online_stats: bool) {
        let cur = self.states.len() as i32;
        let last_len = self.states[self.last as usize].len;
        self.states.push(SamState {
            len: last_len + 1,
            last_end: pos,
            prev_end: NO_POS,
            occ_count: 1,
            ..SamState::default()
        });
        self.pos_to_state.push(cur);

        let mut v = self.last;
        while v >= 0 && self.find_edge(v, tok) < 0 {
            self.set_edge(v, tok, cur);
            v = self.states[v as usize].link;
        }
        if v < 0 {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.find_edge(v, tok);
            if self.states[v as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as i32;
                let q_state = self.states[q as usize];
                let mut cst = SamState {
                    len: self.states[v as usize].len + 1,
                    link: q_state.link,
                    edge0_tok: q_state.edge0_tok,
                    edge0_next: q_state.edge0_next,
                    ..SamState::default()
                };
                if online_stats {
                    cst.last_end = q_state.last_end;
                    cst.prev_end = q_state.prev_end;
                    cst.occ_count = q_state.occ_count;
                }
                self.states.push(cst);
                if q_state.head_edge >= 0 {
                    self.clone_tmp.clear();
                    let mut e = q_state.head_edge;
                    while e >= 0 {
                        let edge = self.edges[e as usize];
                        self.clone_tmp.push((edge.tok, edge.next));
                        e = edge.next_from_state;
                    }
                    for i in 0..self.clone_tmp.len() {
                        let (etok, enext) = self.clone_tmp[i];
                        self.set_edge(clone, etok, enext);
                    }
                }
                while v >= 0 && self.find_edge(v, tok) == q {
                    self.set_edge(v, tok, clone);
                    v = self.states[v as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }
        self.last = cur;
        if online_stats && !self.stats_dirty {
            let mut u = self.states[cur as usize].link;
            let mut hops = 0;
            while u >= 0 && hops < MAX_ONLINE_PROP_HOPS {
                let su = &mut self.states[u as usize];
                su.occ_count += 1;
                Self::merge_pos(su, pos);
                u = su.link;
                hops += 1;
            }
        }
    }

    fn append_batch(&mut self, tokens: &[u32], base_pos: usize) {
        if tokens.is_empty() || base_pos >= SAM_MAX_TOKENS {
            return;
        }
        let take = tokens.len().min(SAM_MAX_TOKENS - base_pos);
        let final_n = base_pos + take;
        if self.states.capacity() < final_n * 2 + 16 {
            let want = (final_n * 2 + 64).min(SAM_MAX_TOKENS * 2 + 16);
            self.states.reserve(want - self.states.len());
        }
        if self.pos_to_state.capacity() < final_n {
            self.pos_to_state.reserve(final_n - self.pos_to_state.len());
        }
        if take >= 64 {
            let mut want_edges = 1usize << 14;
            while want_edges < final_n * 2 {
                want_edges <<= 1;
            }
            want_edges = want_edges.min(1usize << 20);
            if self.edges.len() < want_edges {
                self.rehash(want_edges);
            }
            self.stats_dirty = true;
            for (i, &tok) in tokens[..take].iter().enumerate() {
                self.extend_one(tok, (base_pos + i) as u32, false);
            }
            self.finalize_stats();
        } else {
            for (i, &tok) in tokens[..take].iter().enumerate() {
                self.extend_one(tok, (base_pos + i) as u32, true);
            }
        }
    }

    fn finalize_stats(&mut self) {
        let s_len = self.states.len();
        let n = self.pos_to_state.len();
        if s_len <= 1 || n == 0 {
            self.stats_dirty = false;
            return;
        }
        for s in &mut self.states {
            s.occ_count = 0;
            s.last_end = NO_POS;
            s.prev_end = NO_POS;
        }
        for p in 0..n {
            let st_idx = self.pos_to_state[p] as usize;
            let st = &mut self.states[st_idx];
            st.occ_count += 1;
            Self::merge_pos(st, p as u32);
        }
        self.cnt.clear();
        self.cnt.resize(n + 1, 0);
        for s in &self.states {
            self.cnt[s.len as usize] += 1;
        }
        for i in 1..=n {
            self.cnt[i] += self.cnt[i - 1];
        }
        self.order.resize(s_len, 0);
        for i in (0..s_len).rev() {
            let l = self.states[i].len as usize;
            self.cnt[l] -= 1;
            self.order[self.cnt[l] as usize] = i as i32;
        }
        for idx in (1..s_len).rev() {
            let u = self.order[idx] as usize;
            let su = self.states[u];
            if su.link >= 0 && su.occ_count > 0 {
                let sp = &mut self.states[su.link as usize];
                sp.occ_count += su.occ_count;
                if su.last_end != NO_POS {
                    Self::merge_pos(sp, su.last_end);
                }
                if su.prev_end != NO_POS {
                    Self::merge_pos(sp, su.prev_end);
                }
            }
        }
        self.stats_dirty = false;
    }

    fn state_outgoing_total(&self, st: i32) -> u32 {
        let s = &self.states[st as usize];
        if s.edge0_next < 0 {
            return 0;
        }
        let mut tot = self.states[s.edge0_next as usize].occ_count.max(1);
        if s.head_edge < 0 {
            return tot;
        }
        let mut scanned = 1usize;
        let mut e = s.head_edge;
        while e >= 0 && scanned < MAX_BRANCH_SCAN {
            let edge = self.edges[e as usize];
            tot += self.states[edge.next as usize].occ_count.max(1);
            e = edge.next_from_state;
            scanned += 1;
        }
        tot
    }

    fn query(&mut self, hist: &[u32], extra: &[u32], min_match: usize, max_k: usize) -> Option<SamProposal> {
        if self.stats_dirty {
            self.finalize_stats();
        }
        let n = self.pos_to_state.len();
        if n < min_match.max(2) + 1 || max_k == 0 {
            return None;
        }

        let (v, match_len) = if extra.is_empty() && n == hist.len() {
            let v = self.states[self.last as usize].link;
            let len = if v > 0 { self.states[v as usize].len as usize } else { 0 };
            (v, len)
        } else {
            let mut v = self.last;
            let mut cur_len = self.states[self.last as usize].len as usize;
            let mut step_tok = |tok: u32| {
                let mut nx = self.find_edge(v, tok);
                while v >= 0 && nx < 0 {
                    v = self.states[v as usize].link;
                    cur_len = if v >= 0 { self.states[v as usize].len as usize } else { 0 };
                    nx = if v >= 0 { self.find_edge(v, tok) } else { -1 };
                }
                if v < 0 {
                    v = 0;
                    cur_len = 0;
                } else {
                    v = nx;
                    cur_len += 1;
                }
            };
            for &tok in &hist[n..] {
                step_tok(tok);
            }
            for &tok in extra {
                step_tok(tok);
            }
            if v > 0 && self.states[v as usize].edge0_next < 0 {
                v = self.states[v as usize].link;
                cur_len = if v >= 0 { self.states[v as usize].len as usize } else { 0 };
            }
            (v, cur_len)
        };

        if v <= 0 || match_len < min_match {
            return None;
        }

        #[derive(Clone, Copy)]
        struct RawBr {
            tok: u32,
            target: i32,
            count: u32,
            eff_count: u32,
            last_end: u32,
            src_pos: u32,
        }

        let mut top: Vec<RawBr> = Vec::with_capacity(SAM_MAX_BRANCHES);
        let mut total_occ = 0u32;
        let mut total_eff = 0u32;
        let mut max_end_pos = 0u32;
        let cur_hist_len = (hist.len() + extra.len()) as u32;

        let mut consider_edge = |tok: u32, target: i32| {
            if target <= 0 {
                return;
            }
            let sw = self.states[target as usize];
            if sw.last_end == NO_POS || sw.last_end as usize >= n {
                return;
            }
            let cnt = sw.occ_count.max(1);
            total_occ += cnt;
            let end_before = sw.last_end.saturating_sub(1);
            if end_before > max_end_pos {
                max_end_pos = end_before;
            }

            let dist = cur_hist_len.saturating_sub(sw.last_end);
            let rw = if dist <= 4096 {
                4
            } else if dist <= 16_384 {
                2
            } else {
                1
            };
            let base_cnt = if match_len <= 6 && dist > 16_384 { cnt.min(3) } else { cnt };
            let eff_cnt = base_cnt * rw;
            total_eff += eff_cnt;

            let mut emit_pos = sw.last_end;
            if (emit_pos as usize) + 1 >= n && sw.prev_end != NO_POS && (sw.prev_end as usize) + 1 < n {
                emit_pos = sw.prev_end;
            }

            let cand = RawBr { tok, target, count: cnt, eff_count: eff_cnt, last_end: sw.last_end, src_pos: emit_pos };
            let better = |a: &RawBr, b: &RawBr| {
                a.eff_count > b.eff_count || (a.eff_count == b.eff_count && a.last_end > b.last_end)
            };
            if top.len() < SAM_MAX_BRANCHES {
                top.push(cand);
                let mut i = top.len() - 1;
                while i > 0 && better(&top[i], &top[i - 1]) {
                    top.swap(i, i - 1);
                    i -= 1;
                }
            } else if better(&cand, &top[SAM_MAX_BRANCHES - 1]) {
                top[SAM_MAX_BRANCHES - 1] = cand;
                let mut i = SAM_MAX_BRANCHES - 1;
                while i > 0 && better(&top[i], &top[i - 1]) {
                    top.swap(i, i - 1);
                    i -= 1;
                }
            }
        };

        let sv = self.states[v as usize];
        if sv.edge0_next >= 0 {
            consider_edge(sv.edge0_tok, sv.edge0_next);
        }
        let mut scanned = 1usize;
        let mut e = sv.head_edge;
        while e >= 0 && scanned < MAX_BRANCH_SCAN {
            let edge = self.edges[e as usize];
            consider_edge(edge.tok, edge.next);
            e = edge.next_from_state;
            scanned += 1;
        }

        if top.is_empty() || total_occ == 0 {
            return None;
        }

        let n_top = top.len();
        let k_lim = max_k.min(SAM_MAX_CONT);
        let mut branches = Vec::with_capacity(n_top);

        for (b, rb) in top.into_iter().enumerate() {
            let last_pos = rb.last_end.saturating_sub(1);
            let dir_b = if n_top == 1 { rb.count } else { rb.eff_count };
            let dir_t = if n_top == 1 { total_occ } else { total_eff.max(rb.eff_count) };
            let p0 = sam_calibrate_first_prob(match_len, dir_b, dir_t, cur_hist_len, last_pos, b == 0);
            let mut cont_toks = Vec::with_capacity(k_lim);
            let mut step_prob = Vec::with_capacity(k_lim);
            let mut cur_s = rb.target;

            for k in 0..k_lim {
                if k == 0 {
                    cont_toks.push(rb.tok);
                    step_prob.push(p0);
                    continue;
                }
                let qpos = rb.src_pos as usize + k;
                if qpos >= n {
                    break;
                }
                let tok = hist[qpos];
                let (c_step, c_tot) = if cur_s > 0 {
                    let nx = self.find_edge(cur_s, tok);
                    if nx > 0 {
                        let sc = &self.states[cur_s as usize];
                        let cs = self.states[nx as usize].occ_count.max(1);
                        let ct = if sc.head_edge < 0 { cs } else { self.state_outgoing_total(cur_s).max(cs) };
                        cur_s = nx;
                        (cs, ct)
                    } else {
                        cur_s = 0;
                        (1, 1)
                    }
                } else {
                    (1, 1)
                };
                cont_toks.push(tok);
                step_prob.push(sam_calibrate_step_prob(match_len, c_step, c_tot));
            }

            branches.push(SamBranch {
                next_tok: rb.tok,
                source_pos: rb.src_pos,
                count: rb.count,
                last_pos,
                cont_toks,
                step_prob,
            });
        }

        Some(SamProposal {
            match_len,
            occ_count: total_occ,
            most_recent_end_pos: max_end_pos,
            hist_len: cur_hist_len as usize,
            source: DraftSource::Suffix,
            branches,
        })
    }
}

// ---------------------------------------------------------------------------
// Public SuffixDrafter
// ---------------------------------------------------------------------------

/// Zero-VRAM, 100% lossless suffix-lookup and polynomial numeric-progression drafter.
pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    capacity_tokens: usize,
    v2: bool,
    sam_mode: bool,
    ways: usize,
    cons_single: usize,
    digit0: Option<u32>,
    yield_silence: bool,
    hist: Vec<u32>,
    table: Vec<Slot>,
    table6: Vec<Slot>,
    touched3: Vec<u32>,
    touched6: Vec<u32>,
    dense3: bool,
    dense6: bool,
    mask: usize,
    sam: Option<SamEngine>,
    last_match: usize,
    last_source: DraftSource,
    last_hit_end: usize,
    last_hit_cur: usize,
    has_cursor: bool,
    silence: SilenceTracker,
    stats: SuffixStats,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDrafter {
    /// Create a drafter with default parameters (`min_match = 3`, `max_match = 32`,
    /// `capacity_tokens = 1 << 19`, 3-gram + 6-gram 8-way tables).
    pub fn new() -> Self {
        Self::with_config(3, 32, 1 << 19)
    }

    /// Create a drafter with explicit match bounds and nominal token capacity.
    pub fn with_config(min_match: usize, max_match: usize, capacity_tokens: usize) -> Self {
        let min_match = min_match.max(3);
        let max_match = max_match.max(min_match);
        let capacity_tokens = capacity_tokens.max(16);
        let mut cap = 1usize;
        while cap < capacity_tokens.saturating_mul(2) {
            cap <<= 1;
        }
        Self {
            min_match,
            max_match,
            capacity_tokens,
            v2: true,
            sam_mode: false,
            ways: WAYS,
            cons_single: 0,
            digit0: None,
            yield_silence: false,
            hist: Vec::with_capacity(capacity_tokens.min(SAM_MAX_TOKENS + 4096)),
            table: vec![Slot::default(); cap],
            table6: vec![Slot::default(); cap],
            touched3: Vec::new(),
            touched6: Vec::new(),
            dense3: false,
            dense6: false,
            mask: cap - 1,
            sam: None,
            last_match: 0,
            last_source: DraftSource::None,
            last_hit_end: 0,
            last_hit_cur: 0,
            has_cursor: false,
            silence: SilenceTracker::new(),
            stats: SuffixStats::default(),
        }
    }

    /// Enable or disable the 6-gram table + 8-way buckets + cursor hint (default `true`).
    pub fn set_v2(&mut self, on: bool) {
        self.v2 = on;
        self.ways = if on { WAYS } else { 4 };
    }

    /// Enable or disable consensus mode (`0` = off). When `> 0`, multiple earlier occurrences
    /// propose only the continuation they agree on, and a single occurrence requires `single_min+`
    /// matched tokens.
    pub fn set_consensus(&mut self, single_min: usize) {
        self.cons_single = single_min;
    }

    /// Enable or disable polynomial numeric-progression continuation over contiguous digit tokens
    /// `digit0 .. digit0 + 10`.
    pub fn set_numeric(&mut self, digit0: Option<u32>) {
        self.digit0 = digit0;
    }

    /// Enable or disable yield-based silence tracking (`yield < 0.25 && mean_accepted < 2.0`).
    pub fn set_yield_silence(&mut self, on: bool) {
        self.yield_silence = on;
    }

    /// Enable or disable the O(1)-amortized 128K Incremental Suffix Automaton mode.
    pub fn set_sam_mode(&mut self, on: bool) {
        if self.sam_mode == on {
            return;
        }
        self.sam_mode = on;
        if on {
            let mut sam = self.sam.take().unwrap_or_else(SamEngine::new);
            sam.reset();
            if !self.hist.is_empty() {
                sam.append_batch(&self.hist, 0);
            }
            self.sam = Some(sam);
        } else if self.table.is_empty() {
            let mut cap = 1usize;
            while cap < self.capacity_tokens.saturating_mul(2) {
                cap <<= 1;
            }
            self.table = vec![Slot::default(); cap];
            if self.v2 {
                self.table6 = vec![Slot::default(); cap];
            }
            self.mask = cap - 1;
            self.touched3.clear();
            self.touched6.clear();
            self.dense3 = false;
            self.dense6 = false;
            for end in 0..self.hist.len() {
                self.index_at(end);
            }
        }
    }

    pub fn sam_mode(&self) -> bool {
        self.sam_mode
    }

    pub fn sam_state_count(&self) -> usize {
        self.sam.as_ref().map_or(0, |s| s.states.len())
    }

    /// Clear all indexed history, cursor state, silence state, and stats.
    pub fn reset(&mut self) {
        self.hist.clear();
        if !self.table.is_empty() {
            if !self.dense3 && self.touched3.len() < self.table.len() / 8 {
                for &idx in &self.touched3 {
                    self.table[idx as usize] = Slot::default();
                }
            } else {
                self.table.fill(Slot::default());
            }
        }
        self.touched3.clear();
        self.dense3 = false;
        if !self.table6.is_empty() {
            if !self.dense6 && self.touched6.len() < self.table6.len() / 8 {
                for &idx in &self.touched6 {
                    self.table6[idx as usize] = Slot::default();
                }
            } else {
                self.table6.fill(Slot::default());
            }
        }
        self.touched6.clear();
        self.dense6 = false;
        if let Some(sam) = &mut self.sam {
            sam.reset();
        }
        self.last_match = 0;
        self.last_source = DraftSource::None;
        self.last_hit_end = 0;
        self.last_hit_cur = 0;
        self.has_cursor = false;
        self.silence.reset();
        self.stats = SuffixStats::default();
    }

    /// Append a slice of tokens to the indexed history.
    pub fn append(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if self.sam_mode {
            let base = self.hist.len();
            self.hist.extend_from_slice(tokens);
            let sam = self.sam.get_or_insert_with(SamEngine::new);
            sam.append_batch(tokens, base);
            return;
        }
        for &tok in tokens {
            self.hist.push(tok);
            let end = self.hist.len() - 1;
            self.index_at(end);
        }
    }

    /// Append a single token to the indexed history.
    #[inline]
    pub fn push(&mut self, token: u32) {
        self.append(&[token]);
    }

    /// Record verification results for the last proposal to update stats and the silence tracker.
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        self.observe_source(proposed, accepted, self.last_source);
    }

    /// Record verification results attributed to an explicit `DraftSource`.
    pub fn observe_source(&mut self, proposed: usize, accepted: usize, _source: DraftSource) {
        if proposed == 0 {
            return;
        }
        let acc = accepted.min(proposed);
        self.stats.total_observed_rounds += 1;
        if acc > 0 {
            self.stats.total_accepted_rounds += 1;
        }
        self.stats.total_proposed_tokens += proposed as u64;
        self.stats.total_accepted_tokens += acc as u64;
        self.silence.observe(proposed, acc, self.yield_silence);
    }

    /// Synchronize internal history with `history` (incremental append when `history` extends
    /// the current buffer; reset + rebuild otherwise) and propose up to `max_draft` tokens.
    pub fn draft(&mut self, history: &[u32], max_draft: usize) -> Vec<u32> {
        self.sync_history(history);
        self.propose(max_draft)
    }

    /// Propose up to `max_draft` continuation tokens for the current indexed history.
    pub fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_draft.min(64));
        self.propose_into(max_draft, &mut out);
        out
    }

    /// Propose up to `max_draft` continuation tokens into `out`, returning the number emitted.
    pub fn propose_into(&mut self, max_draft: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        self.last_match = 0;
        self.last_source = DraftSource::None;
        if max_draft == 0 {
            return 0;
        }
        if self.silence.check_and_tick() {
            return 0;
        }
        let k = if self.sam_mode {
            if let Some(prop) = self.propose_sam(max_draft) {
                if let Some(b0) = prop.branches.first() {
                    let take = b0.cont_toks.len().min(max_draft);
                    out.extend_from_slice(&b0.cont_toks[..take]);
                    take
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            self.propose_impl(max_draft, out)
        };
        if k > 0 {
            self.stats.total_proposals += 1;
            match self.last_source {
                DraftSource::Suffix => self.stats.suffix_proposals += 1,
                DraftSource::Numeric => self.stats.numeric_proposals += 1,
                DraftSource::Consensus => self.stats.consensus_proposals += 1,
                DraftSource::None => {}
            }
        }
        k
    }

    /// Non-mutating lookup-chain: propose continuation tokens as if `extra` followed `history`.
    /// Preserves committed cursor, `last_match`, `last_source`, and silence state.
    pub fn propose_after(&mut self, extra: &[u32], max_draft: usize) -> (Vec<u32>, usize, DraftSource) {
        if extra.is_empty() {
            let toks = self.propose(max_draft);
            return (toks, self.last_match, self.last_source);
        }
        if self.sam_mode {
            let prev_match = self.last_match;
            let prev_source = self.last_source;
            let res = if let Some(prop) = self.propose_after_sam(extra, max_draft) {
                if let Some(b0) = prop.branches.first() {
                    let take = b0.cont_toks.len().min(max_draft);
                    (b0.cont_toks[..take].to_vec(), prop.match_len, prop.source)
                } else {
                    (Vec::new(), 0, DraftSource::None)
                }
            } else {
                (Vec::new(), 0, DraftSource::None)
            };
            self.last_match = prev_match;
            self.last_source = prev_source;
            return res;
        }
        let n0 = self.hist.len();
        let prev_has = self.has_cursor;
        let prev_end = self.last_hit_end;
        let prev_cur = self.last_hit_cur;
        let prev_match = self.last_match;
        let prev_source = self.last_source;

        self.hist.extend_from_slice(extra);
        let mut out = Vec::with_capacity(max_draft.min(64));
        self.last_match = 0;
        self.last_source = DraftSource::None;
        let _ = self.propose_impl(max_draft, &mut out);
        let probe_match = self.last_match;
        let probe_source = self.last_source;

        self.hist.truncate(n0);
        self.has_cursor = prev_has;
        self.last_hit_end = prev_end;
        self.last_hit_cur = prev_cur;
        self.last_match = prev_match;
        self.last_source = prev_source;

        (out, probe_match, probe_source)
    }

    /// Multi-branch 128K Incremental SAM query at the end of history.
    /// Falls back to a 1-branch wrapper around the hash-table index when `sam_mode` is off.
    pub fn propose_sam(&mut self, max_draft: usize) -> Option<SamProposal> {
        self.propose_sam_impl(&[], max_draft)
    }

    /// Non-mutating multi-branch SAM query as if `extra` followed history.
    pub fn propose_after_sam(&mut self, extra: &[u32], max_draft: usize) -> Option<SamProposal> {
        self.propose_sam_impl(extra, max_draft)
    }

    pub fn last_match(&self) -> usize {
        self.last_match
    }

    pub fn last_source(&self) -> DraftSource {
        self.last_source
    }

    pub fn stats(&self) -> SuffixStats {
        self.stats
    }

    pub fn is_silenced(&self) -> bool {
        self.silence.is_silenced()
    }

    pub fn silence_remaining(&self) -> usize {
        self.silence.silent_remaining()
    }

    pub fn acceptance_rate(&self) -> f64 {
        self.stats.acceptance_rate()
    }

    pub fn hit_rate(&self) -> f64 {
        self.stats.hit_rate()
    }

    pub fn len(&self) -> usize {
        self.hist.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }

    pub fn history(&self) -> &[u32] {
        &self.hist
    }

    /// Total occupied slots across the 3-gram and 6-gram hash tables.
    pub fn occupied_slots(&self) -> usize {
        let c3 = self.table.iter().filter(|s| s.key != 0).count();
        let c6 = self.table6.iter().filter(|s| s.key != 0).count();
        c3 + c6
    }

    // -----------------------------------------------------------------------
    // Internals
    // -----------------------------------------------------------------------

    fn sync_history(&mut self, history: &[u32]) {
        let cur_len = self.hist.len();
        if history.len() >= cur_len && history[..cur_len] == self.hist[..] {
            if history.len() > cur_len {
                self.append(&history[cur_len..]);
            }
        } else {
            self.reset();
            self.append(history);
        }
    }

    #[inline]
    fn key3_at(hist: &[u32], end: usize) -> u64 {
        let a = hist[end - 2] as u64;
        let b = hist[end - 1] as u64;
        let c = hist[end] as u64;
        mix(a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ mix(b.wrapping_add(0x632b_e59b_d9b4_e019)) ^ (c << 1)) | 1
    }

    #[inline]
    fn key6_at(hist: &[u32], end: usize) -> u64 {
        let mut h = 0x517c_c1b7_2722_0a95u64;
        for i in (0..6).rev() {
            h = mix(h ^ (hist[end - i] as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
        }
        h | 1
    }

    fn index_at(&mut self, end: usize) {
        if end >= 2 {
            let key = Self::key3_at(&self.hist, end);
            let ways = self.ways;
            if let Some(s) = find_slot_mut(&mut self.table, self.mask, key, &mut self.touched3, &mut self.dense3) {
                for w in (1..ways).rev() {
                    s.pos[w] = s.pos[w - 1];
                }
                s.pos[0] = end as u32;
                if (s.n as usize) < ways {
                    s.n += 1;
                }
            }
        }
        if self.v2 && end >= 5 {
            let key = Self::key6_at(&self.hist, end);
            if let Some(s6) = find_slot_mut(&mut self.table6, self.mask, key, &mut self.touched6, &mut self.dense6) {
                for w in (1..WAYS).rev() {
                    s6.pos[w] = s6.pos[w - 1];
                }
                s6.pos[0] = end as u32;
                if (s6.n as usize) < WAYS {
                    s6.n += 1;
                }
            }
        }
    }

    fn propose_plain(&mut self, max_k: usize, out: &mut Vec<u32>) -> usize {
        self.last_match = 0;
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return 0;
        }
        let cur = n - 1;
        let mut best_end = 0usize;
        let mut best_len = 0usize;

        let hist = &self.hist;
        let max_match = self.max_match;
        let eval_cand = |p: usize, best_len: &mut usize, best_end: &mut usize| {
            if p >= cur {
                return;
            }
            let mut len = 0usize;
            while len < max_match && len <= p && hist[p - len] == hist[cur - len] {
                len += 1;
            }
            // Longest match wins; on equal match length, most recent position (larger `p`) wins.
            if len > *best_len || (len == *best_len && len > 0 && p > *best_end) {
                *best_len = len;
                *best_end = p;
            }
        };

        // 1) O(1) sequential cursor hint.
        if self.v2 && self.has_cursor && cur > self.last_hit_cur {
            let adv = cur - self.last_hit_cur;
            if adv <= 256 && self.last_hit_end + adv < cur {
                eval_cand(self.last_hit_end + adv, &mut best_len, &mut best_end);
            }
        }

        // 2) 6-gram index (survives common code trigram collisions).
        if self.v2 && cur >= 5 && best_len < max_match {
            let k6 = Self::key6_at(hist, cur);
            if let Some(s6) = find_slot(&self.table6, self.mask, k6) {
                for &pos in s6.pos.iter().take(s6.n as usize) {
                    eval_cand(pos as usize, &mut best_len, &mut best_end);
                }
            }
        }

        // 3) 3-gram index fallback.
        if best_len < max_match {
            let k3 = Self::key3_at(hist, cur);
            if let Some(s) = find_slot(&self.table, self.mask, k3) {
                for &pos in s.pos.iter().take(s.n as usize) {
                    eval_cand(pos as usize, &mut best_len, &mut best_end);
                }
            }
        }

        if best_len < self.min_match {
            return 0;
        }
        self.last_match = best_len;
        self.last_hit_end = best_end;
        self.last_hit_cur = cur;
        self.has_cursor = true;
        let start = best_end + 1;
        let end = (start + max_k).min(cur + 1);
        out.extend_from_slice(&self.hist[start..end]);
        out.len()
    }

    fn propose_consensus(&mut self, max_k: usize, out: &mut Vec<u32>) -> usize {
        self.last_match = 0;
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return 0;
        }
        let cur = n - 1;
        const MAX_CANDS: usize = WAYS * 2 + 1;
        let mut ends = [0usize; MAX_CANDS];
        let mut lens = [0usize; MAX_CANDS];
        let mut m = 0usize;

        let mut add_cand = |p: usize| {
            if p >= cur || m >= MAX_CANDS || ends[..m].contains(&p) {
                return;
            }
            let mut len = 0usize;
            while len < self.max_match && len <= p && self.hist[p - len] == self.hist[cur - len] {
                len += 1;
            }
            if len >= self.min_match {
                ends[m] = p;
                lens[m] = len;
                m += 1;
            }
        };

        if self.v2 && self.has_cursor && cur > self.last_hit_cur {
            let adv = cur - self.last_hit_cur;
            if adv <= 256 && self.last_hit_end + adv < cur {
                add_cand(self.last_hit_end + adv);
            }
        }
        if self.v2 && cur >= 5 {
            let k6 = Self::key6_at(&self.hist, cur);
            if let Some(s6) = find_slot(&self.table6, self.mask, k6) {
                for &pos in s6.pos.iter().take(s6.n as usize) {
                    add_cand(pos as usize);
                }
            }
        }
        let k3 = Self::key3_at(&self.hist, cur);
        if let Some(s) = find_slot(&self.table, self.mask, k3) {
            for &pos in s.pos.iter().take(s.n as usize) {
                add_cand(pos as usize);
            }
        }
        if m == 0 {
            return 0;
        }

        let hist = &self.hist;
        let try_group = |idxs: &[usize]| -> (usize, Vec<u32>) {
            if idxs.len() < 2 {
                return (0, Vec::new());
            }
            let mut agreed = Vec::with_capacity(max_k.min(64));
            for k in 0..max_k {
                let a = ends[idxs[0]] + 1 + k;
                let b = ends[idxs[1]] + 1 + k;
                if a > cur || b > cur || hist[a] != hist[b] {
                    break;
                }
                let tok = hist[a];
                if idxs[2..].iter().any(|&j| {
                    let c = ends[j] + 1 + k;
                    c > cur || hist[c] != tok
                }) {
                    break;
                }
                agreed.push(tok);
            }
            let ml = lens[idxs[0]].min(lens[idxs[1]]);
            (ml, agreed)
        };

        if self.v2 {
            let idx6: Vec<usize> = (0..m).filter(|&j| lens[j] >= 6).collect();
            if idx6.len() >= 2 {
                let (ml, agreed) = try_group(&idx6);
                if !agreed.is_empty() {
                    self.last_match = ml;
                    self.last_hit_end = ends[idx6[0]];
                    self.last_hit_cur = cur;
                    self.has_cursor = true;
                    out.extend_from_slice(&agreed);
                    return out.len();
                }
            }
        }
        if m >= 2 {
            let all_idx: Vec<usize> = (0..m).collect();
            let (ml, agreed) = try_group(&all_idx);
            if !agreed.is_empty() {
                self.last_match = ml;
                self.last_hit_end = ends[0];
                self.last_hit_cur = cur;
                self.has_cursor = true;
                out.extend_from_slice(&agreed);
                return out.len();
            }
        }

        let mut best = 0usize;
        for j in 1..m {
            if lens[j] > lens[best] || (lens[j] == lens[best] && ends[j] > ends[best]) {
                best = j;
            }
        }
        if lens[best] < self.cons_single {
            return 0;
        }
        let start = ends[best] + 1;
        let end = (start + max_k).min(cur + 1);
        out.extend_from_slice(&self.hist[start..end]);
        self.last_match = lens[best];
        self.last_hit_end = ends[best];
        self.last_hit_cur = cur;
        self.has_cursor = true;
        out.len()
    }

    fn propose_impl(&mut self, max_k: usize, out: &mut Vec<u32>) -> usize {
        let num_toks = self.digit0.map(|d0| numeric_progression_draft(&self.hist, d0, max_k)).unwrap_or_default();
        let nl = if self.cons_single > 0 { self.propose_consensus(max_k, out) } else { self.propose_plain(max_k, out) };
        if !num_toks.is_empty() && num_toks.len() >= nl {
            out.clear();
            out.extend_from_slice(&num_toks);
            self.last_match = self.max_match;
            self.last_source = DraftSource::Numeric;
            num_toks.len()
        } else if nl > 0 {
            self.last_source = if self.cons_single > 0 { DraftSource::Consensus } else { DraftSource::Suffix };
            nl
        } else {
            0
        }
    }

    fn propose_sam_impl(&mut self, extra: &[u32], max_draft: usize) -> Option<SamProposal> {
        self.last_match = 0;
        self.last_source = DraftSource::None;
        if max_draft == 0 {
            return None;
        }
        let k_cap = max_draft.min(SAM_MAX_CONT);

        if !self.sam_mode || self.sam.is_none() {
            let (tmp, ml, src) = if !extra.is_empty() {
                self.propose_after(extra, k_cap)
            } else {
                let mut v = Vec::with_capacity(k_cap);
                let _ = self.propose_impl(k_cap, &mut v);
                (v, self.last_match, self.last_source)
            };
            if tmp.is_empty() {
                return None;
            }
            let hist_len = self.hist.len() + extra.len();
            let last_pos = self.last_hit_end as u32;
            let mut step_prob = Vec::with_capacity(tmp.len());
            step_prob.push(sam_calibrate_first_prob(ml, 1, 1, hist_len as u32, last_pos, true));
            for _ in 1..tmp.len() {
                step_prob.push(sam_calibrate_step_prob(ml, 1, 1));
            }
            return Some(SamProposal {
                match_len: ml,
                occ_count: 1,
                most_recent_end_pos: last_pos,
                hist_len,
                source: src,
                branches: vec![SamBranch {
                    next_tok: tmp[0],
                    source_pos: last_pos.saturating_add(1),
                    count: 1,
                    last_pos,
                    cont_toks: tmp,
                    step_prob,
                }],
            });
        }

        let mut prop = self.sam.as_mut().and_then(|s| s.query(&self.hist, extra, self.min_match, k_cap));

        if let Some(ref p) = prop {
            if self.cons_single > 0
                && (p.branches.len() >= 2 || (p.branches.len() == 1 && p.match_len < self.cons_single))
            {
                prop = None;
            }
        }
        if let Some(ref p) = prop {
            self.last_match = p.match_len;
            self.last_source = DraftSource::Suffix;
        }

        if extra.is_empty() {
            if let Some(d0) = self.digit0 {
                let nb = numeric_progression_draft(&self.hist, d0, k_cap.min(16));
                let cur_k = prop.as_ref().and_then(|p| p.branches.first()).map_or(0, |b| b.cont_toks.len());
                if !nb.is_empty() && nb.len() >= cur_k {
                    let mut step_prob = Vec::with_capacity(nb.len());
                    for i in 0..nb.len() {
                        step_prob.push(if i == 0 { 0.90 } else { 0.92 });
                    }
                    self.last_match = self.max_match;
                    self.last_source = DraftSource::Numeric;
                    return Some(SamProposal {
                        match_len: self.max_match,
                        occ_count: 1,
                        most_recent_end_pos: self.hist.len().saturating_sub(1) as u32,
                        hist_len: self.hist.len(),
                        source: DraftSource::Numeric,
                        branches: vec![SamBranch {
                            next_tok: nb[0],
                            source_pos: 0,
                            count: 1,
                            last_pos: 0,
                            cont_toks: nb,
                            step_prob,
                        }],
                    });
                }
            }
        }

        prop
    }
}

#[inline]
fn find_slot(tab: &[Slot], mask: usize, key: u64) -> Option<&Slot> {
    let mut i = (key as usize) & mask;
    for _ in 0..=mask {
        let s = &tab[i];
        if s.key == key {
            return Some(s);
        }
        if s.key == 0 {
            return None;
        }
        i = (i + 1) & mask;
    }
    None
}

#[inline]
fn find_slot_mut<'a>(
    tab: &'a mut [Slot],
    mask: usize,
    key: u64,
    touched: &mut Vec<u32>,
    dense: &mut bool,
) -> Option<&'a mut Slot> {
    let tab_len = tab.len();
    let mut i = (key as usize) & mask;
    for _ in 0..=mask {
        let k = tab[i].key;
        if k == key {
            return Some(&mut tab[i]);
        }
        if k == 0 {
            tab[i].key = key;
            if !*dense {
                if touched.len() < tab_len / 8 {
                    touched.push(i as u32);
                } else {
                    *dense = true;
                    touched.clear();
                }
            }
            return Some(&mut tab[i]);
        }
        i = (i + 1) & mask;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const DIGIT0: u32 = 1000;

    fn encode_ascii_with_digits(s: &str) -> Vec<u32> {
        s.bytes().map(|b| if b.is_ascii_digit() { DIGIT0 + (b - b'0') as u32 } else { 2000 + b as u32 }).collect()
    }

    fn decode_digits(toks: &[u32]) -> String {
        toks.iter()
            .map(|&t| {
                if (DIGIT0..DIGIT0 + 10).contains(&t) {
                    (b'0' + (t - DIGIT0) as u8) as char
                } else {
                    (t - 2000) as u8 as char
                }
            })
            .collect()
    }

    #[test]
    fn exact_multi_token_repetition() {
        let mut d = SuffixDrafter::new();
        let doc = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 11, 12];
        let out = d.draft(&doc, 5);
        assert_eq!(out, vec![13, 14, 15, 16, 17]);
        assert_eq!(d.last_match(), 3);
        assert_eq!(d.last_source(), DraftSource::Suffix);
    }

    #[test]
    fn longest_match_and_recency_tie_break() {
        // Longer match wins even if older.
        let mut d = SuffixDrafter::new();
        let doc = vec![7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3];
        assert_eq!(d.draft(&doc, 2), vec![100, 101]);
        assert_eq!(d.last_match(), 5);

        // Equal match length: most recent occurrence wins.
        d.reset();
        let tie = vec![91, 1, 2, 3, 4, 111, 222, 92, 1, 2, 3, 4, 333, 444, 93, 1, 2, 3, 4];
        assert_eq!(d.draft(&tie, 2), vec![333, 444]);
        assert_eq!(d.last_match(), 4);
    }

    #[test]
    fn numeric_progression_arithmetic_quadratic_and_padded() {
        // Linear counting with separator.
        let hist = encode_ascii_with_digits("item 1\nitem 2\nitem 3\nitem 4\nitem ");
        let out = numeric_progression_draft(&hist, DIGIT0, 12);
        assert_eq!(decode_digits(&out), "5\nitem 6\nite");

        // Zero-padded column.
        let hist = encode_ascii_with_digits("row_001, row_002, row_003, row_004, row_");
        let out = numeric_progression_draft(&hist, DIGIT0, 10);
        assert_eq!(decode_digits(&out), "005, row_0");

        // Quadratic progression: n^2 (1, 4, 9, 16 -> 25, 36).
        // Leading non-digit prefix ensures segment 0 (dropped as window boundary) is not the first number,
        // and degree-2 fitting requires 4 confirmed samples (deg + 2).
        let hist = encode_ascii_with_digits("s: 1; 4; 9; 16; ");
        let out = numeric_progression_draft(&hist, DIGIT0, 8);
        assert_eq!(decode_digits(&out), "25; 36; ");

        // Partial trailing number completion.
        let hist = encode_ascii_with_digits("s: 10, 20, 30, 40, 5");
        let out = numeric_progression_draft(&hist, DIGIT0, 6);
        assert_eq!(decode_digits(&out), "0, 60,");

        // Through SuffixDrafter with numeric mode enabled.
        let mut d = SuffixDrafter::new();
        d.set_numeric(Some(DIGIT0));
        let h = encode_ascii_with_digits("line 1\nline 2\nline 3\nline 4\nline ");
        let out = d.draft(&h, 6);
        assert_eq!(decode_digits(&out), "5\nline");
        assert_eq!(d.last_source(), DraftSource::Numeric);
    }

    #[test]
    fn reset_short_history_and_no_match_return_empty() {
        let mut d = SuffixDrafter::new();
        assert!(d.draft(&[], 8).is_empty());
        assert!(d.draft(&[1, 2], 8).is_empty());
        assert!(d.draft(&[1, 2, 3], 8).is_empty());
        assert!(d.draft(&[1, 2, 3, 4, 5, 6, 7], 4).is_empty());

        let rep = vec![10, 11, 12, 13, 14, 15, 10, 11, 12];
        assert!(!d.draft(&rep, 4).is_empty());
        assert!(d.occupied_slots() > 0);
        d.reset();
        assert!(d.is_empty());
        assert_eq!(d.occupied_slots(), 0);
        assert!(d.propose(4).is_empty());
    }

    #[test]
    fn propose_after_is_non_mutating() {
        let mut d = SuffixDrafter::with_config(3, 32, 256);
        let hist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2];
        d.append(&hist);
        assert!(d.propose(3).is_empty());
        let (toks, ml, src) = d.propose_after(&[3, 4], 3);
        assert_eq!(toks, vec![5, 6, 7]);
        assert!(ml >= 4);
        assert_eq!(src, DraftSource::Suffix);
        assert_eq!(d.len(), hist.len());
        assert_eq!(d.last_match(), 0);
        assert_eq!(d.last_source(), DraftSource::None);
    }

    #[test]
    fn consensus_mode_agrees_on_shared_structure() {
        let mut d = SuffixDrafter::with_config(3, 32, 4096);
        d.set_consensus(12);
        d.append(&[100, 101, 102, 103, 104, 105, 200, 201, 202, 901]);
        d.append(&[100, 101, 102, 103, 104, 105, 200, 201, 202, 902]);
        d.append(&[100, 101, 102, 103, 104, 105]);
        let out = d.propose(6);
        assert_eq!(out, vec![200, 201, 202]);
        assert_eq!(d.last_source(), DraftSource::Consensus);
    }

    #[test]
    fn confidence_and_silence_tracker() {
        let mut d = SuffixDrafter::new();
        let doc = vec![10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12];
        d.append(&doc);
        for _ in 0..SILENCE_WINDOW {
            let out = d.propose(4);
            assert!(!out.is_empty());
            d.observe(out.len(), 0);
        }
        assert!(d.is_silenced());
        assert_eq!(d.hit_rate(), 0.0);
        assert_eq!(d.acceptance_rate(), 0.0);
        for _ in 0..SILENCE_ROUNDS {
            assert!(d.propose(4).is_empty());
        }
        assert!(!d.is_silenced());
        let recovered = d.propose(4);
        assert_eq!(recovered, vec![13, 14, 15, 16]);
        d.observe(recovered.len(), 3);
        assert!(d.acceptance_rate() > 0.0);
        assert!(d.hit_rate() > 0.0);
    }

    #[test]
    fn sam_mode_multi_branch_and_recency() {
        let mut d = SuffixDrafter::with_config(3, 32, 4096);
        d.set_sam_mode(true);
        let doc = vec![1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4, 20, 21, 22, 88, 1, 2, 3, 4];
        d.append(&doc);
        let prop = d.propose_sam(4).expect("SAM should match 4-token suffix");
        assert_eq!(prop.match_len, 4);
        assert_eq!(prop.branches.len(), 2);
        // Most recent continuation (20, 21, 22, 88) ranks first on equal count.
        assert_eq!(prop.branches[0].next_tok, 20);
        assert_eq!(prop.branches[0].cont_toks, vec![20, 21, 22, 88]);
        assert!(prop.branches[0].step_prob[0] > 0.0 && prop.branches[0].step_prob[0] < 1.0);
    }

    #[test]
    fn long_context_64k_latency_under_1ms() {
        let n = 65_536usize;
        let mut hist = Vec::with_capacity(n + 16);
        // Deterministic pseudo-random tokens so the table sees realistic 64K diversity.
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            hist.push((rng % 32_000) as u32);
        }
        // Inject a repeated 12-token code block from offset 12_345 at the end.
        let block_start = 12_345usize;
        let block_len = 12usize;
        let expected: Vec<u32> = hist[block_start + block_len..block_start + block_len + 8].to_vec();
        let needle: Vec<u32> = hist[block_start..block_start + block_len].to_vec();
        hist.extend_from_slice(&needle);

        for sam in [false, true] {
            let mut d = SuffixDrafter::with_config(3, 32, 1 << 18);
            d.set_sam_mode(sam);
            d.append(&hist);

            let iters = 100;
            let t0 = Instant::now();
            let mut out = Vec::new();
            for _ in 0..iters {
                let k = d.propose_into(8, &mut out);
                assert_eq!(k, 8);
                assert_eq!(out, expected);
            }
            let per_draft = t0.elapsed() / iters;
            assert!(per_draft.as_micros() < 1000, "sam={sam}: draft took {:?}, expected < 1 ms", per_draft);
        }
    }
}
