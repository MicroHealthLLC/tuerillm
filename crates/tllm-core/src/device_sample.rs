//! Exact on-device sampling: the host half.
//!
//! Ported from the FlashInfer sampling kernels (`include/flashinfer/sampling.cuh`) and vLLM v1's
//! sampler (`vllm/v1/sample/ops/topk_topp_sampler.py`, `random_sample`: the exponential race
//! `argmax(p_i / E_i)`, `E_i ~ Exp(1)`, which is the Gumbel-max trick `argmax(l_i / T - ln E_i)`
//! and an exact sample of `softmax(l / T)`).
//!
//! A backend that implements [`crate::engine::Backend::forward_step_sampled`] runs one kernel per
//! decode step over the `[B, vocab]` logits that reduces every row to a [`SampleCandidates`]: the
//! row max, the two sum-exps (at the row's temperature and at `T = 1`), a sorted complete prefix of
//! the largest logits (`64..256` entries) and a Gumbel-max winner over the full vocabulary. Only
//! that `O(K)` record crosses PCIe instead of the full `vocab` floats.
//!
//! The host then samples with exactly the semantics of [`crate::sampler::sample`]:
//! * no filtering (`top_k = 0`, `top_p = 1`, `min_p = 0`): the device Gumbel winner is an exact
//!   sample of `softmax(l / T)`;
//! * `top_k` / `top_p` / `min_p` whose kept set provably lies inside the candidate prefix
//!   ([`plan`]): sample on the host from the candidates (same cut rules, same order of filters);
//! * anything else (penalties, `logit_bias`, grammar, `top_logprobs` beyond the prefix, or a
//!   proof that fails): the backend returns the full logits row as before.
//!
//! The decision is a pure function of the candidates and the request, so the backend makes it
//! right after the kernel and only downloads full rows that need the old path.

use crate::sampler::{Rng, Sampled, SamplingParams};

/// Most candidates a device row reduction returns.
pub const MAX_CANDIDATES: usize = 256;

/// Per-row device sampling request, passed alongside `fast_greedy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceSampling {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub logprobs: bool,
    pub top_logprobs: u32,
    /// Seed of the device Gumbel noise for this row and step; drawn from the request RNG each
    /// step, so a seeded request is reproducible.
    pub seed: u64,
}

impl DeviceSampling {
    /// The request for a row sampled with `p`, or `None` when the row needs the full-logits path
    /// (penalties / `logit_bias` rewrite logits on the host first, `top_logprobs` too large).
    /// Draws the step's noise seed from `rng` only when it returns `Some`.
    pub fn for_params(p: &SamplingParams, rng: &mut Rng) -> Option<Self> {
        let host_only = p.presence_penalty != 0.0
            || p.frequency_penalty != 0.0
            || p.repetition_penalty != 1.0
            || !p.logit_bias.is_empty()
            || p.top_logprobs as usize > MAX_CANDIDATES / 2;
        if host_only {
            return None;
        }
        Some(Self {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            logprobs: p.logprobs,
            top_logprobs: p.top_logprobs,
            seed: rng.next_u64(),
        })
    }

    fn greedy(&self) -> bool {
        self.temperature <= 1e-5 || self.top_k == 1
    }

    fn want_logprobs(&self) -> bool {
        self.logprobs || self.top_logprobs > 0
    }

    /// `1 / T` the device kernel scales logits by (1 for greedy rows, whose noise is unused).
    pub fn inv_temperature(&self) -> f32 {
        if self.greedy() {
            1.0
        } else {
            1.0 / self.temperature
        }
    }
}

/// One row's device reduction.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleCandidates {
    pub vocab: u32,
    /// Row max logit.
    pub max: f32,
    /// `sum_j exp((l_j - max) / T)` at the row's temperature.
    pub sum_exp_t: f32,
    /// `sum_j exp(l_j - max)` (logprobs are reported at `T = 1`, like [`crate::sampler::sample`]).
    pub sum_exp_1: f32,
    /// Gumbel-max winner `argmax_j l_j / T - ln E_j` over the whole row, and its logit.
    pub gumbel_token: u32,
    pub gumbel_logit: f32,
    /// The `n` largest logits, best first (ties by lower id). Every token not listed has a logit
    /// `<=` the last one listed. Empty when the device could not build a valid prefix.
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
}

/// How a row is sampled from its candidates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Plan {
    /// Argmax (`ids[0]`).
    Greedy,
    /// The device Gumbel winner (no filtering).
    Gumbel,
    /// Multinomial over the first `n` candidates with weights `exp((l_i - l_0) / T)`.
    Prefix { n: usize, total: f32 },
}

/// Whether the candidates suffice to sample `rs` exactly, and how. Mirrors the filter order of
/// [`crate::sampler::sample`]: top-k, then min-p (relative to the max), then top-p.
pub fn plan(c: &SampleCandidates, rs: &DeviceSampling) -> Option<Plan> {
    let n = c.ids.len();
    if rs.top_logprobs as usize > n.min(c.vocab as usize) {
        return None;
    }
    if rs.greedy() {
        return (n > 0).then_some(Plan::Greedy);
    }
    let top_k = (rs.top_k > 0 && (rs.top_k as usize) < c.vocab as usize).then_some(rs.top_k as usize);
    if top_k.is_none() && rs.top_p >= 1.0 && rs.min_p <= 0.0 {
        return Some(Plan::Gumbel);
    }
    if n == 0 {
        return None;
    }
    // `complete`: the first `len` candidates are exactly the kept set so far.
    let (mut len, mut complete) = match top_k {
        Some(k) if k <= n => (k, true),
        _ => (n, false),
    };
    let inv_t = 1.0 / rs.temperature;
    let l0 = c.logits[0];
    let q = |i: usize| ((c.logits[i] - l0) * inv_t).exp();
    if rs.min_p > 0.0 {
        let kept = (0..len).take_while(|&i| q(i) >= rs.min_p).count();
        if !complete && kept == len {
            // Every listed candidate passes: an unlisted one might too.
            return None;
        }
        // Unlisted tokens have logits <= the dropped candidate's, so they are dropped as well.
        len = kept;
        complete = true;
    }
    if rs.top_p < 1.0 {
        let total = if complete {
            (0..len).map(q).sum::<f32>()
        } else if top_k.is_none() {
            // Whole-vocab normalizer from the device (relative to the row max == `l0`).
            c.sum_exp_t * ((c.max - l0) * inv_t).exp()
        } else {
            return None;
        };
        let mut acc = 0.0f32;
        let mut cut = None;
        for i in 0..len {
            acc += q(i) / total;
            if acc >= rs.top_p {
                cut = Some(i + 1);
                break;
            }
        }
        match cut {
            Some(cn) => {
                len = cn;
                complete = true;
            }
            None if !complete => return None,
            None => {}
        }
    }
    if !complete || len == 0 {
        return None;
    }
    Some(Plan::Prefix { n: len, total: (0..len).map(q).sum() })
}

/// Sample a row from its candidates (`None` when [`plan`] says the full row is needed).
pub fn sample_candidates(c: &SampleCandidates, rs: &DeviceSampling, rng: &mut Rng) -> Option<Sampled> {
    let (token, logit) = match plan(c, rs)? {
        Plan::Greedy => (c.ids[0], c.logits[0]),
        Plan::Gumbel => (c.gumbel_token, c.gumbel_logit),
        Plan::Prefix { n, total } => {
            let inv_t = 1.0 / rs.temperature;
            let l0 = c.logits[0];
            let mut r = rng.next_f32() * total;
            let mut chosen = n - 1;
            for (i, &l) in c.logits[..n].iter().enumerate() {
                let q = ((l - l0) * inv_t).exp();
                if r < q {
                    chosen = i;
                    break;
                }
                r -= q;
            }
            (c.ids[chosen], c.logits[chosen])
        }
    };
    if !rs.want_logprobs() {
        return Some(Sampled { token, logprob: 0.0, top: vec![] });
    }
    let lse = c.sum_exp_1.ln();
    let lp = |l: f32| l - c.max - lse;
    let top = (0..rs.top_logprobs as usize).map(|i| (c.ids[i], lp(c.logits[i]))).collect();
    Some(Sampled { token, logprob: lp(logit), top })
}

/// CPU reference of the device row reduction (tests and backends without the kernel). `noise`
/// supplies `-ln E_j` per token; `n_max` caps the prefix.
pub fn reference_candidates(
    logits: &[f32],
    inv_t: f32,
    n_max: usize,
    mut noise: impl FnMut(usize) -> f32,
) -> SampleCandidates {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp_t = logits.iter().map(|&l| ((l - max) * inv_t).exp()).sum();
    let sum_exp_1 = logits.iter().map(|&l| (l - max).exp()).sum();
    let (mut gumbel_token, mut best) = (0u32, f32::NEG_INFINITY);
    for (j, &l) in logits.iter().enumerate() {
        let s = l * inv_t + noise(j);
        if s > best {
            best = s;
            gumbel_token = j as u32;
        }
    }
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    idx.truncate(n_max);
    SampleCandidates {
        vocab: logits.len() as u32,
        max,
        sum_exp_t,
        sum_exp_1,
        gumbel_token,
        gumbel_logit: logits[gumbel_token as usize],
        logits: idx.iter().map(|&i| logits[i as usize]).collect(),
        ids: idx,
    }
}

/// Exact merge of per-shard reductions of one row whose vocabulary is split across tensor-parallel
/// ranks (shard ids already global): log-sum-exp merge of the normalizers, a merged sorted prefix
/// cut where it stops being provably complete, and the best Gumbel score. `scores[s]` is shard
/// `s`'s winning Gumbel score (`l / T - ln E`).
pub fn merge_shards(shards: &[SampleCandidates], scores: &[f32], inv_t: f32) -> SampleCandidates {
    let max = shards.iter().map(|s| s.max).fold(f32::NEG_INFINITY, f32::max);
    let sum_exp_t = shards.iter().map(|s| s.sum_exp_t * ((s.max - max) * inv_t).exp()).sum();
    let sum_exp_1 = shards.iter().map(|s| s.sum_exp_1 * (s.max - max).exp()).sum();
    let win = (0..shards.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a))).unwrap_or(0);
    // A merged entry is provably in the global prefix only while it is >= every shard's last
    // listed logit (a shard's unlisted tokens are <= its last listed one).
    let floor = shards
        .iter()
        .map(|s| {
            if s.ids.len() as u32 == s.vocab {
                f32::NEG_INFINITY
            } else {
                s.logits.last().copied().unwrap_or(f32::INFINITY)
            }
        })
        .fold(f32::NEG_INFINITY, f32::max);
    let mut all: Vec<(u32, f32)> =
        shards.iter().flat_map(|s| s.ids.iter().copied().zip(s.logits.iter().copied())).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    // Strictly above the floor: a tie at the floor may hide an unlisted token with a lower id.
    all.retain(|&(_, l)| l > floor || floor == f32::NEG_INFINITY);
    all.truncate(MAX_CANDIDATES);
    SampleCandidates {
        vocab: shards.iter().map(|s| s.vocab).sum(),
        max,
        sum_exp_t,
        sum_exp_1,
        gumbel_token: shards.get(win).map_or(0, |s| s.gumbel_token),
        gumbel_logit: shards.get(win).map_or(0.0, |s| s.gumbel_logit),
        ids: all.iter().map(|x| x.0).collect(),
        logits: all.iter().map(|x| x.1).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::sample;

    /// Exact target distribution of `sampler::sample` (no penalties), by a full sort.
    fn exact_dist(logits: &[f32], p: &SamplingParams) -> Vec<f64> {
        let n = logits.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        if p.top_k > 0 && (p.top_k as usize) < n {
            idx.truncate(p.top_k as usize);
        }
        let m = logits[idx[0]] as f64;
        let t = p.temperature as f64;
        let mut q: Vec<(usize, f64)> = idx.iter().map(|&i| (i, ((logits[i] as f64 - m) / t).exp())).collect();
        if p.min_p > 0.0 {
            q.retain(|x| x.1 >= p.min_p as f64);
        }
        if p.top_p < 1.0 {
            let tot: f64 = q.iter().map(|x| x.1).sum();
            let mut acc = 0.0;
            let mut cut = q.len();
            for (i, x) in q.iter().enumerate() {
                acc += x.1 / tot;
                if acc >= p.top_p as f64 {
                    cut = i + 1;
                    break;
                }
            }
            q.truncate(cut);
        }
        let tot: f64 = q.iter().map(|x| x.1).sum();
        let mut d = vec![0.0; n];
        for (i, w) in q {
            d[i] = w / tot;
        }
        d
    }

    /// Pearson chi-square statistic of `counts` against `dist` (bins with expectation < 5 pooled).
    fn chi2(counts: &[u64], dist: &[f64]) -> (f64, usize) {
        let total: u64 = counts.iter().sum();
        let (mut stat, mut dof, mut pool_o, mut pool_e) = (0.0, 0usize, 0.0, 0.0);
        for (&o, &p) in counts.iter().zip(dist) {
            let e = p * total as f64;
            if p == 0.0 {
                assert_eq!(o, 0, "sampled a token with zero target probability");
                continue;
            }
            if e < 5.0 {
                pool_o += o as f64;
                pool_e += e;
                continue;
            }
            stat += (o as f64 - e).powi(2) / e;
            dof += 1;
        }
        if pool_e > 0.0 {
            stat += (pool_o - pool_e).powi(2) / pool_e.max(1e-9);
            dof += 1;
        }
        (stat, dof.saturating_sub(1))
    }

    fn gumbel_noise(rng: &mut Rng) -> f32 {
        let u = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        (-(-u.ln()).ln()) as f32
    }

    fn logits_for(case: usize, n: usize) -> Vec<f32> {
        let mut g = Rng::new(1000 + case as u64);
        let scale = [0.5f32, 2.0, 5.0][case % 3];
        (0..n).map(|_| (g.next_f32() * 4.0 - 2.0) * scale).collect()
    }

    #[test]
    fn candidate_path_matches_sampler_distribution() {
        let draws = 20_000;
        let configs = [
            SamplingParams { temperature: 0.7, ..Default::default() },
            SamplingParams { temperature: 1.0, top_k: 5, ..Default::default() },
            SamplingParams { temperature: 0.8, top_p: 0.9, ..Default::default() },
            SamplingParams { temperature: 1.3, top_k: 8, top_p: 0.7, ..Default::default() },
            SamplingParams { temperature: 1.0, min_p: 0.2, ..Default::default() },
            SamplingParams { temperature: 0.6, top_k: 12, min_p: 0.05, top_p: 0.95, ..Default::default() },
        ];
        for (ci, p) in configs.iter().enumerate() {
            for case in 0..3 {
                let n = 24;
                let logits = logits_for(ci * 3 + case, n);
                let want = exact_dist(&logits, p);
                let mut cand_counts = vec![0u64; n];
                let mut host_counts = vec![0u64; n];
                let mut rng = Rng::new(ci as u64 * 77 + case as u64);
                let mut noise_rng = Rng::new(99 + ci as u64);
                let mut used_cand = 0;
                for _ in 0..draws {
                    let rs = DeviceSampling::for_params(p, &mut rng).unwrap();
                    let c = reference_candidates(&logits, rs.inv_temperature(), 16, |_| gumbel_noise(&mut noise_rng));
                    match sample_candidates(&c, &rs, &mut rng) {
                        Some(s) => {
                            used_cand += 1;
                            cand_counts[s.token as usize] += 1;
                        }
                        None => cand_counts[sample(&mut logits.clone(), p, &[], &mut rng).token as usize] += 1,
                    }
                    host_counts[sample(&mut logits.clone(), p, &[], &mut rng).token as usize] += 1;
                }
                for (name, counts) in [("candidates", &cand_counts), ("sampler.rs", &host_counts)] {
                    let (stat, dof) = chi2(counts, &want);
                    // ~p = 1e-4 critical value bound for dof <= 24: dof + 6 sqrt(2 dof) + 10.
                    let crit = dof as f64 + 6.0 * (2.0 * dof as f64).sqrt() + 10.0;
                    assert!(stat < crit, "config {ci} case {case} {name}: chi2 {stat:.1} dof {dof} crit {crit:.1}");
                }
                if ci == 0 || ci == 1 || ci == 3 {
                    assert_eq!(used_cand, draws, "config {ci}: candidates must suffice");
                }
            }
        }
    }

    #[test]
    fn plan_fallback_decisions() {
        let logits: Vec<f32> = (0..100).map(|i| -(i as f32) * 0.01).collect(); // flat
        let mut rng = Rng::new(1);
        let mk = |p: SamplingParams, rng: &mut Rng| DeviceSampling::for_params(&p, rng).unwrap();
        let c = reference_candidates(&logits, 1.0, 16, |_| 0.0);
        // No filter -> Gumbel; greedy -> argmax.
        assert_eq!(plan(&c, &mk(SamplingParams::default(), &mut rng)), Some(Plan::Gumbel));
        assert_eq!(
            plan(&c, &mk(SamplingParams { temperature: 0.0, ..Default::default() }, &mut rng)),
            Some(Plan::Greedy)
        );
        // top_k inside the prefix -> exact; beyond it -> full row.
        assert!(matches!(
            plan(&c, &mk(SamplingParams { top_k: 16, ..Default::default() }, &mut rng)),
            Some(Plan::Prefix { n: 16, .. })
        ));
        assert_eq!(plan(&c, &mk(SamplingParams { top_k: 17, ..Default::default() }, &mut rng)), None);
        // top_k >= vocab means no top-k.
        assert_eq!(plan(&c, &mk(SamplingParams { top_k: 100, ..Default::default() }, &mut rng)), Some(Plan::Gumbel));
        // Flat row: top_p = 0.9 needs ~90 tokens -> full row; top_p = 0.1 fits in 16.
        assert_eq!(plan(&c, &mk(SamplingParams { top_p: 0.9, ..Default::default() }, &mut rng)), None);
        assert!(matches!(
            plan(&c, &mk(SamplingParams { top_p: 0.1, ..Default::default() }, &mut rng)),
            Some(Plan::Prefix { .. })
        ));
        // min_p: every listed candidate passes -> unproven; a dropped one proves it.
        assert_eq!(plan(&c, &mk(SamplingParams { min_p: 0.5, ..Default::default() }, &mut rng)), None);
        assert!(matches!(
            plan(&c, &mk(SamplingParams { min_p: 0.95, ..Default::default() }, &mut rng)),
            Some(Plan::Prefix { n: 6, .. })
        ));
        // top_logprobs beyond the prefix -> full row; penalties / bias never reach the device.
        assert_eq!(plan(&c, &mk(SamplingParams { top_logprobs: 17, ..Default::default() }, &mut rng)), None);
        assert!(DeviceSampling::for_params(&SamplingParams { presence_penalty: 0.1, ..Default::default() }, &mut rng)
            .is_none());
        let mut bias = SamplingParams::default();
        bias.logit_bias.insert(3, 1.0);
        assert!(DeviceSampling::for_params(&bias, &mut rng).is_none());
        // Invalid (empty) prefix: only the unfiltered Gumbel path survives.
        let empty = SampleCandidates { ids: vec![], logits: vec![], ..c.clone() };
        assert_eq!(plan(&empty, &mk(SamplingParams::default(), &mut rng)), Some(Plan::Gumbel));
        assert_eq!(plan(&empty, &mk(SamplingParams { temperature: 0.0, ..Default::default() }, &mut rng)), None);
    }

    #[test]
    fn logprobs_match_sampler() {
        let logits = logits_for(5, 50);
        let p = SamplingParams { temperature: 0.0, logprobs: true, top_logprobs: 5, ..Default::default() };
        let mut rng = Rng::new(3);
        let rs = DeviceSampling::for_params(&p, &mut rng).unwrap();
        let c = reference_candidates(&logits, rs.inv_temperature(), 16, |_| 0.0);
        let got = sample_candidates(&c, &rs, &mut rng).unwrap();
        let want = sample(&mut logits.clone(), &p, &[], &mut Rng::new(3));
        assert_eq!(got.token, want.token);
        assert!((got.logprob - want.logprob).abs() < 1e-5);
        for (a, b) in got.top.iter().zip(&want.top) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-5);
        }
    }

    #[test]
    fn shard_merge_is_exact() {
        let logits = logits_for(7, 64);
        let inv_t = 1.0 / 0.8;
        let noise: Vec<f32> = {
            let mut r = Rng::new(5);
            (0..64).map(|_| gumbel_noise(&mut r)).collect()
        };
        let whole = reference_candidates(&logits, inv_t, 64, |j| noise[j]);
        let mut shards = Vec::new();
        let mut scores = Vec::new();
        for s in 0..4 {
            let off = s * 16;
            let mut c = reference_candidates(&logits[off..off + 16], inv_t, 8, |j| noise[off + j]);
            c.ids.iter_mut().for_each(|i| *i += off as u32);
            c.gumbel_token += off as u32;
            scores.push(c.gumbel_logit * inv_t + noise[c.gumbel_token as usize]);
            shards.push(c);
        }
        let m = merge_shards(&shards, &scores, inv_t);
        assert_eq!(m.gumbel_token, whole.gumbel_token);
        assert!((m.max - whole.max).abs() < 1e-6);
        assert!((m.sum_exp_t / whole.sum_exp_t - 1.0).abs() < 1e-5);
        assert!((m.sum_exp_1 / whole.sum_exp_1 - 1.0).abs() < 1e-5);
        assert!(!m.ids.is_empty());
        assert_eq!(&m.ids[..], &whole.ids[..m.ids.len()]);
    }
}
