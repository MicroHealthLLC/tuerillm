//! Speculative-decoding verification math, ported from vLLM V1 rejection sampling
//! (`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`, `rejection_sample`).
//!
//! For draft token `d` proposed with draft distribution `q` and target distribution `p`:
//! accept with probability `min(1, p(d) / q(d))`; on rejection emit a token drawn from the
//! residual `normalize(max(p - q, 0))`; when every draft position is accepted, emit a bonus
//! token drawn from the next target row. The output is distributed exactly as `p`.
//!
//! Our drafters (`ngram`, greedy `MTP` / `DFlash`) are deterministic, i.e. `q` is one-hot at
//! `d` (vLLM's `draft_logits is None` path). Then the rule reduces to *sample-and-compare*:
//! draw `t ~ p`; accept iff `t == d`, otherwise emit `t` (which is distributed as `p`
//! restricted to `!= d`, the one-hot residual). That is what the engine runs for every row,
//! so it supports all sampling parameters (penalties, top-k/p, min-p) unchanged. The general
//! `q` form is here for drafters that expose probabilities, and both are tested for
//! distributional equality with `p` below.

use crate::sampler::Rng;

/// One draft position verified against target probabilities `p` and draft probabilities `q`
/// (both normalized over the vocabulary). Returns `(token, accepted)`.
pub fn rejection_sample(p: &[f32], q: &[f32], draft: u32, rng: &mut Rng) -> (u32, bool) {
    let d = draft as usize;
    let (pd, qd) = (p.get(d).copied().unwrap_or(0.0), q.get(d).copied().unwrap_or(0.0));
    if qd > 0.0 && rng.next_f32() < (pd / qd).min(1.0) {
        return (draft, true);
    }
    // Residual distribution max(p - q, 0).
    let total: f32 = p.iter().zip(q).map(|(a, b)| (a - b).max(0.0)).sum();
    if total <= 0.0 {
        return (sample_probs(p, rng), false);
    }
    let mut r = rng.next_f32() * total;
    let mut last = 0u32;
    for (i, (a, b)) in p.iter().zip(q).enumerate() {
        let w = (a - b).max(0.0);
        if w > 0.0 {
            last = i as u32;
            if r < w {
                return (i as u32, false);
            }
            r -= w;
        }
    }
    (last, false)
}

/// Sample-and-compare for a deterministic draft: `t ~ p`, accepted iff `t == draft`.
pub fn sample_and_compare(p: &[f32], draft: u32, rng: &mut Rng) -> (u32, bool) {
    let t = sample_probs(p, rng);
    (t, t == draft)
}

/// Greedy verification (vLLM `rejection_greedy_sample`): accepted prefix length of `draft`
/// against the target argmax tokens `target[0..=k]`, and the emitted tokens (accepted drafts,
/// then the first mismatching target token or the bonus token).
pub fn greedy_verify(draft: &[u32], target: &[u32]) -> (usize, Vec<u32>) {
    let mut out = Vec::with_capacity(draft.len() + 1);
    for (i, &d) in draft.iter().enumerate() {
        out.push(target[i]);
        if target[i] != d {
            return (i, out);
        }
    }
    if let Some(&b) = target.get(draft.len()) {
        out.push(b);
    }
    (draft.len(), out)
}

fn sample_probs(p: &[f32], rng: &mut Rng) -> u32 {
    let total: f32 = p.iter().sum();
    let mut r = rng.next_f32() * total;
    for (i, &w) in p.iter().enumerate() {
        if r < w {
            return i as u32;
        }
        r -= w;
    }
    p.len().saturating_sub(1) as u32
}

/// Dory2.0 `loop_draft`: the draft runs at `draft_loops` and the target verifies at the request's K, so a
/// sequence only drafts when `draft_loops < target_loops` (vLLM: "draft_loops must be below n_recurrent_loops").
/// A K=1 request therefore skips drafting and decodes plainly.
pub fn loop_draft_applies(target_loops: usize, draft_loops: usize) -> bool {
    draft_loops >= 1 && draft_loops < target_loops
}

#[cfg(test)]
mod tests {
    #[test]
    fn loop_draft_needs_draft_below_target() {
        use super::loop_draft_applies as a;
        assert!(!a(1, 1), "K=1 skips drafting");
        assert!(a(2, 1) && a(3, 1) && a(4, 1));
        assert!(!a(2, 2) && !a(1, 2) && !a(4, 0));
    }

    use super::*;

    fn hist(n: usize, mut f: impl FnMut() -> u32) -> Vec<f64> {
        let mut h = [0f64; 4];
        for _ in 0..n {
            h[f() as usize] += 1.0;
        }
        h.iter().map(|x| x / n as f64).collect()
    }

    fn assert_close(got: &[f64], want: &[f32]) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - *w as f64).abs() < 0.01, "distribution mismatch: got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn rejection_sampling_with_draft_probs_is_lossless() {
        let p = [0.1f32, 0.5, 0.3, 0.1];
        let q = [0.4f32, 0.1, 0.2, 0.3];
        let mut rng = Rng::new(7);
        let got = hist(400_000, || {
            let d = sample_probs(&q, &mut rng);
            rejection_sample(&p, &q, d, &mut rng).0
        });
        assert_close(&got, &p);
    }

    #[test]
    fn sample_and_compare_equals_one_hot_rejection_sampling() {
        let p = [0.2f32, 0.4, 0.3, 0.1];
        for d in 0..4u32 {
            let mut one_hot = [0f32; 4];
            one_hot[d as usize] = 1.0;
            let mut rng = Rng::new(11 + d as u64);
            let a = hist(200_000, || sample_and_compare(&p, d, &mut rng).0);
            let mut rng = Rng::new(99 + d as u64);
            let b = hist(200_000, || rejection_sample(&p, &one_hot, d, &mut rng).0);
            assert_close(&a, &p);
            assert_close(&b, &p);
            // Acceptance rate is p(d) in both formulations.
            let mut rng = Rng::new(5);
            let acc = (0..100_000).filter(|_| sample_and_compare(&p, d, &mut rng).1).count() as f32 / 1e5;
            assert!((acc - p[d as usize]).abs() < 0.01);
        }
    }

    #[test]
    fn greedy_verify_prefix_and_bonus() {
        assert_eq!(greedy_verify(&[1, 2, 3], &[1, 2, 3, 4]), (3, vec![1, 2, 3, 4]));
        assert_eq!(greedy_verify(&[1, 2, 3], &[1, 9, 3, 4]), (1, vec![1, 9]));
        assert_eq!(greedy_verify(&[], &[5]), (0, vec![5]));
    }
}
