//! Token sampling. The CUDA backend runs the same steps on-device for big batches
//! (top-k via radix select, no full sort); this CPU version is the reference and the
//! path for small batches where a logits copy is cheaper than a kernel launch.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub logit_bias: HashMap<u32, f32>,
    /// Whether token logprobs were requested.
    #[serde(default)]
    pub logprobs: bool,
    /// Number of top logprobs to return per token (0 = none).
    pub top_logprobs: u32,
    /// Recurrent loop count of a looped model (Dory2.0), `1..=4`; `None` = the engine default (`TLLM_LOOPS`, else 4).
    #[serde(default)]
    pub loops: Option<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            logit_bias: HashMap::new(),
            logprobs: false,
            top_logprobs: 0,
            loops: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampled {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// xoshiro256** — small, fast, reproducible per request seed.
#[derive(Debug, Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for x in &mut s {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut v = z;
            v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *x = v ^ (v >> 31);
        }
        Rng(s)
    }
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Apply penalties in place. `history` = generated tokens (and prompt, for repetition).
pub fn apply_penalties(logits: &mut [f32], p: &SamplingParams, history: &[u32]) {
    if p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 && p.repetition_penalty == 1.0 && p.logit_bias.is_empty()
    {
        return;
    }
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &t in history {
        *counts.entry(t).or_default() += 1;
    }
    for (&t, &c) in &counts {
        let Some(l) = logits.get_mut(t as usize) else { continue };
        if p.repetition_penalty != 1.0 {
            *l = if *l > 0.0 { *l / p.repetition_penalty } else { *l * p.repetition_penalty };
        }
        *l -= p.presence_penalty + p.frequency_penalty * c as f32;
    }
    for (&t, &b) in &p.logit_bias {
        if let Some(l) = logits.get_mut(t as usize) {
            *l += b;
        }
    }
}

fn log_softmax_at(logits: &[f32], idx: usize, max: f32, lse: f32) -> f32 {
    logits[idx] - max - lse
}

pub fn sample(logits: &mut [f32], p: &SamplingParams, history: &[u32], rng: &mut Rng) -> Sampled {
    apply_penalties(logits, p, history);
    let want_logprobs = p.logprobs || p.top_logprobs > 0;
    // Logprobs are reported from the penalized distribution at temperature 1, like OpenAI.
    let (max, lse, top) = if want_logprobs {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
        let top = if p.top_logprobs > 0 {
            let k = p.top_logprobs as usize;
            let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
            let k = k.min(idx.len());
            idx.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
            let mut v: Vec<(u32, f32)> =
                idx[..k].iter().map(|&i| (i, log_softmax_at(logits, i as usize, max, lse))).collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v
        } else {
            vec![]
        };
        (max, lse, top)
    } else {
        (0.0, 0.0, vec![])
    };

    let token = if p.temperature <= 1e-5 || p.top_k == 1 {
        argmax(logits)
    } else {
        // Candidate set after top-k (partial select, not a full sort).
        let mut cand: Vec<u32> = (0..logits.len() as u32).collect();
        if p.top_k > 0 && (p.top_k as usize) < cand.len() {
            let k = p.top_k as usize;
            cand.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
            cand.truncate(k);
        }
        let inv_t = 1.0 / p.temperature;
        let cmax = cand.iter().map(|&i| logits[i as usize]).fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> =
            cand.iter().map(|&i| (i, ((logits[i as usize] - cmax) * inv_t).exp())).collect();
        if p.min_p > 0.0 {
            // max prob is exp(0) = 1 before normalization.
            probs.retain(|&(_, q)| q >= p.min_p);
        }
        if p.top_p < 1.0 {
            // The nucleus is almost always a tiny prefix of the vocab: sort a partially selected
            // top-`m` prefix and grow `m` only when it does not reach `top_p`, instead of fully
            // sorting ~vocab candidates per sampled row (several ms per row on a 200k vocab).
            // Ties break by token id, i.e. exactly the order of the former stable full sort.
            let total: f32 = probs.iter().map(|x| x.1).sum();
            let by_prob = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            let len = probs.len();
            let mut m = len.min(64);
            loop {
                if m < len {
                    probs.select_nth_unstable_by(m - 1, by_prob);
                }
                probs[..m].sort_by(by_prob);
                let mut acc = 0.0;
                let mut cut = None;
                for (i, &(_, q)) in probs[..m].iter().enumerate() {
                    acc += q / total;
                    if acc >= p.top_p {
                        cut = Some(i + 1);
                        break;
                    }
                }
                if let Some(c) = cut {
                    probs.truncate(c);
                    break;
                }
                if m == len {
                    break;
                }
                m = (m * 8).min(len);
            }
        }
        let total: f32 = probs.iter().map(|x| x.1).sum();
        let mut r = rng.next_f32() * total;
        let mut chosen = probs.last().map(|x| x.0).unwrap_or(0);
        for &(t, q) in &probs {
            if r < q {
                chosen = t;
                break;
            }
            r -= q;
        }
        chosen
    };
    let logprob = if want_logprobs { log_softmax_at(logits, token as usize, max, lse) } else { 0.0 };
    Sampled { token, logprob, top }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy() {
        let mut l = vec![0.1, 3.0, 2.0];
        let p = SamplingParams { temperature: 0.0, top_logprobs: 2, ..Default::default() };
        let s = sample(&mut l, &p, &[], &mut Rng::new(1));
        assert_eq!(s.token, 1);
        assert_eq!(s.top[0].0, 1);
        assert_eq!(s.top.len(), 2);
        assert!(s.logprob < 0.0);
    }

    #[test]
    fn top_k_one_is_greedy_and_seed_reproducible() {
        let base: Vec<f32> = (0..100).map(|i| ((i * 37) % 11) as f32 * 0.3).collect();
        let p = SamplingParams { top_k: 1, ..Default::default() };
        assert_eq!(sample(&mut base.clone(), &p, &[], &mut Rng::new(9)).token, argmax(&base));
        let p = SamplingParams { temperature: 0.8, top_p: 0.9, ..Default::default() };
        let a: Vec<u32> = {
            let mut r = Rng::new(42);
            (0..20).map(|_| sample(&mut base.clone(), &p, &[], &mut r).token).collect()
        };
        let b: Vec<u32> = {
            let mut r = Rng::new(42);
            (0..20).map(|_| sample(&mut base.clone(), &p, &[], &mut r).token).collect()
        };
        assert_eq!(a, b);
    }

    #[test]
    fn top_p_partial_select_matches_full_sort() {
        // Reference: the former full stable sort + cut.
        fn reference(logits: &[f32], t: f32, top_p: f32, r: f32) -> u32 {
            let cmax = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(u32, f32)> =
                logits.iter().enumerate().map(|(i, &l)| (i as u32, ((l - cmax) * (1.0 / t)).exp())).collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let total: f32 = probs.iter().map(|x| x.1).sum();
            let (mut acc, mut cut) = (0.0, probs.len());
            for (i, &(_, q)) in probs.iter().enumerate() {
                acc += q / total;
                if acc >= top_p {
                    cut = i + 1;
                    break;
                }
            }
            probs.truncate(cut);
            let total: f32 = probs.iter().map(|x| x.1).sum();
            let mut r = r * total;
            for &(tok, q) in &probs {
                if r < q {
                    return tok;
                }
                r -= q;
            }
            probs.last().unwrap().0
        }
        let mut g = Rng::new(7);
        for case in 0..60 {
            let n = [3usize, 100, 5000][case % 3];
            // Flat (wide nucleus, forces the prefix to grow) to peaked, with ties.
            let scale = [0.01f32, 1.0, 8.0][(case / 3) % 3];
            let logits: Vec<f32> = (0..n).map(|_| (g.next_f32() * 20.0).floor() * scale).collect();
            for top_p in [0.5f32, 0.9, 0.999] {
                let p = SamplingParams { temperature: 0.7, top_p, ..Default::default() };
                let seed = case as u64 * 31 + 1;
                let got = sample(&mut logits.clone(), &p, &[], &mut Rng::new(seed)).token;
                let want = reference(&logits, 0.7, top_p, Rng::new(seed).next_f32());
                assert_eq!(got, want, "case {case} n {n} top_p {top_p}");
            }
        }
    }

    #[test]
    fn min_p_filters_tail() {
        let base = vec![10.0, 9.5, -10.0, -10.0];
        let p = SamplingParams { min_p: 0.1, ..Default::default() };
        let mut r = Rng::new(3);
        for _ in 0..200 {
            assert!(sample(&mut base.clone(), &p, &[], &mut r).token < 2);
        }
    }

    #[test]
    fn penalties() {
        let mut l = vec![1.0, 1.0];
        let p = SamplingParams { presence_penalty: 0.5, frequency_penalty: 0.25, ..Default::default() };
        apply_penalties(&mut l, &p, &[0, 0]);
        assert_eq!(l, vec![1.0 - 0.5 - 0.5, 1.0]);
    }

    #[test]
    fn greedy_skips_log_softmax_unless_requested() {
        let mut l = vec![0.1, 3.0, 2.0];
        let fast = sample(&mut l, &SamplingParams { temperature: 0.0, ..Default::default() }, &[], &mut Rng::new(1));
        assert_eq!(fast.token, 1);
        assert_eq!(fast.logprob, 0.0);
        assert!(fast.top.is_empty());

        let with_lp = sample(
            &mut l,
            &SamplingParams { temperature: 0.0, logprobs: true, top_logprobs: 0, ..Default::default() },
            &[],
            &mut Rng::new(1),
        );
        assert_eq!(with_lp.token, 1);
        assert!(with_lp.logprob < 0.0);
        assert!(with_lp.top.is_empty());
    }
}
