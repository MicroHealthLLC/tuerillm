//! Multi-layer routed-expert prediction for the Desktop engine (pure host logic, no GPU types).
//!
//! The GPU applies the routers of the next few MoE layers to the current layer's residual stream
//! (Pre-gated MoE / ProMoE observation: the residual changes slowly, so a later layer's router
//! scored on it still ranks that layer's experts well) and hands back each target's top
//! candidates with their gate probabilities. This module fuses those with two online priors and
//! decides how many experts to stage:
//!
//! * **per-sequence recency/frequency** (decayed use counts, MoE-Infinity request-level tracing,
//!   LocalMaxxer `gmodel.rs` decayed counts),
//! * **cross-layer co-activation** (expert `i` at MoE layer `a` -> expert `j` at layer `a + d`,
//!   learned online from the routing that was actually read back; fMoE / ExpertFlow trajectory
//!   statistics),
//!
//! and sizes the staged set by confidence (AdapMoE: stage more when the prediction is flat).
//! Lookahead counts **MoE layers**, so dense / Mamba / attention-only layers between two MoE
//! layers do not break the chain (Strata's `ahead()` only covers layer `l + 1`).
//!
//! `examples/expert_trace.rs` replays recorded routing through exactly this code.

/// Most MoE layers ahead that are predicted from one routing readback.
pub const MAX_LEAD: usize = 4;

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Process-wide parameters (env-driven, read once).
pub fn params() -> &'static PredictParams {
    static P: std::sync::OnceLock<PredictParams> = std::sync::OnceLock::new();
    P.get_or_init(PredictParams::from_env)
}

/// Predict from the residual stream through the target's own pre-FFN norm (`true`, default) or
/// from the current layer's already-normed FFN input (`TLLM_EXPERT_PRED_SRC=xn`, Strata's choice).
pub fn pred_from_residual() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("TLLM_EXPERT_PRED_SRC").map_or(true, |v| !v.eq_ignore_ascii_case("xn")))
}

/// Tunables of [`ExpertPredictor`]. Defaults come from the `expert_trace` harness grid.
#[derive(Clone, Debug)]
pub struct PredictParams {
    /// MoE layers predicted ahead of each readback (`TLLM_EXPERT_LOOKAHEAD`, 1 = Strata, 0 = off).
    pub lookahead: usize,
    /// Leads (in MoE layers) up to which a prediction may start a RAM -> VRAM copy
    /// (`TLLM_EXPERT_VRAM_LEAD`); the SSD -> RAM read-ahead uses every lead.
    pub vram_lead: usize,
    /// Gate candidates the GPU returns per target and row, in units of `top_k`.
    pub cand_mul: usize,
    /// Fewest experts staged for one row, in units of `top_k`.
    pub min_mul: f32,
    /// Most experts staged for one row, in units of `top_k` (`TLLM_EXPERT_PREFETCH` caps it).
    pub max_mul: f32,
    /// Stage experts until this share of the fused score mass is covered (confidence budget).
    pub tau: f32,
    /// Weight of the per-sequence frequency prior, per lead (index 0 unused).
    pub w_freq: [f32; MAX_LEAD + 1],
    /// Weight of the co-activation prior, per lead.
    pub w_co: [f32; MAX_LEAD + 1],
    /// Per-token decay of the frequency counts.
    pub freq_decay: f32,
    /// Per-token decay of the co-activation counts.
    pub co_decay: f32,
    /// Fuse the priors with the gate scores. `false` = pure gating (Strata-style ranking).
    pub fuse: bool,
    /// Size the staged set by confidence. `false` = fixed `1.5 x top_k`.
    pub adaptive: bool,
    /// Early VRAM copies are admitted when the predicted use probability beats the victim's
    /// per-token use rate by this margin (`None` = the count-credit rule).
    pub early_margin: Option<f32>,
    /// Steer `early_margin` from the measured waste of early copies (`MoeCache::adapt_margin`); `false` when the
    /// margin is pinned with `TLLM_EXPERT_EARLY_MARGIN`.
    pub adapt_margin: bool,
}

impl Default for PredictParams {
    fn default() -> Self {
        Self {
            lookahead: 3,
            vram_lead: 2,
            cand_mul: 3,
            min_mul: 1.0,
            max_mul: 2.0,
            tau: 0.7,
            // Harness grid (Qwen3-30B-A3B, LFM2-8B-A1B): frequency priors never helped, co-activation
            // helped weaker gates (LFM2) and cost nothing on strong ones, growing with the lead.
            w_freq: [0.0; MAX_LEAD + 1],
            w_co: [0.0, 0.05, 0.1, 0.15, 0.2],
            freq_decay: 0.995,
            co_decay: 0.999,
            fuse: true,
            adaptive: true,
            // GPU-only: a wrong early copy costs one future stall, a right one saves one now, so the
            // margin is small (measured on the Qwen3-30B-A3B trace at 25% slots: hit 80% -> 97%,
            // demand copies the GPU waits for 76 -> 13 per step). The CPU-overlap policy keeps 0.5.
            early_margin: Some(if crate::expert_arena::cpu_overlap() { 0.5 } else { 0.1 }),
            adapt_margin: true,
        }
    }
}

impl PredictParams {
    /// Defaults overridden by `TLLM_EXPERT_LOOKAHEAD`, `TLLM_EXPERT_VRAM_LEAD`, `TLLM_EXPERT_TAU`.
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Some(v) = env_usize("TLLM_EXPERT_LOOKAHEAD") {
            p.lookahead = v.min(MAX_LEAD);
        }
        if let Some(v) = env_usize("TLLM_EXPERT_VRAM_LEAD") {
            p.vram_lead = v.min(MAX_LEAD);
        }
        if env_usize("TLLM_EXPERT_PREFETCH") == Some(0) {
            p.lookahead = 0;
        }
        if let Some(v) = env_f32("TLLM_EXPERT_EARLY_MARGIN") {
            // Negative turns the probability rule off (count-credit rule).
            p.early_margin = (v >= 0.0).then_some(v);
            p.adapt_margin = false;
        }
        if let Some(v) = env_f32("TLLM_EXPERT_TAU") {
            p.tau = v.clamp(0.1, 1.0);
        }
        p
    }

    /// Strata `ahead()`: next layer only, pure gating, fixed `1.5 x top_k`, count-credit admission.
    pub fn strata() -> Self {
        Self {
            lookahead: 1,
            vram_lead: 1,
            fuse: false,
            adaptive: false,
            cand_mul: 2,
            early_margin: None,
            ..Self::default()
        }
    }
}

/// Prior state of one MoE layer.
struct LayerPrior {
    n_experts: usize,
    top_k: usize,
    /// Decayed use counts, stored scaled by `freq_scale` (lazy decay).
    freq: Vec<f32>,
    freq_scale: f32,
    /// `co[d - 1][src_expert * n + dst_expert]`: decayed counts, source layer = this layer - d.
    co: Vec<Vec<f32>>,
    co_scale: f32,
    /// Picks of this layer in the current step: `rows x top_k` (flat) and the step they belong to.
    picks: Vec<usize>,
    rows: usize,
    step: u64,
}

/// Online expert predictor over the MoE layers of one model (layer ordinals `0..n`).
pub struct ExpertPredictor {
    pub params: PredictParams,
    layers: Vec<LayerPrior>,
    step: u64,
    last_ord: usize,
}

/// Co-activation tables are kept only while `n_experts^2` stays small.
const CO_MAX_EXPERTS: usize = 512;

impl ExpertPredictor {
    /// `shapes[o] = (n_experts, top_k)` of the `o`-th MoE layer.
    pub fn new(shapes: &[(usize, usize)], params: PredictParams) -> Self {
        let layers = shapes
            .iter()
            .map(|&(n, k)| LayerPrior {
                n_experts: n,
                top_k: k.max(1),
                freq: vec![0.0; n],
                freq_scale: 1.0,
                co: if n <= CO_MAX_EXPERTS { (0..MAX_LEAD).map(|_| vec![0.0; n * n]).collect() } else { Vec::new() },
                co_scale: 1.0,
                picks: Vec::new(),
                rows: 0,
                step: 0,
            })
            .collect();
        Self { params, layers, step: 1, last_ord: usize::MAX }
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Forget every sequence-specific statistic (new request).
    pub fn reset_sequence(&mut self) {
        for l in &mut self.layers {
            l.freq.fill(0.0);
            l.freq_scale = 1.0;
            for t in &mut l.co {
                t.fill(0.0);
            }
            l.co_scale = 1.0;
            l.picks.clear();
            l.rows = 0;
        }
    }

    /// Record the routing that was actually read back for MoE layer `ord`: `picks` holds `rows`
    /// tokens of `top_k` experts each. Updates the frequency prior and, from the picks of the
    /// preceding layers of the same step, the co-activation tables.
    pub fn observe(&mut self, ord: usize, picks: &[usize], rows: usize) {
        if self.last_ord != usize::MAX && ord <= self.last_ord {
            self.step += 1;
        }
        self.last_ord = ord;
        let rows = rows.max(1);
        let step = self.step;
        let (fd, cd) = (self.params.freq_decay, self.params.co_decay);
        let n_layers = self.layers.len();
        if ord >= n_layers || picks.is_empty() {
            return;
        }
        // Lazy decay: grow the increment instead of shrinking every count.
        {
            let l = &mut self.layers[ord];
            let k = (picks.len() / rows).max(1);
            l.freq_scale /= fd.powi(rows as i32);
            let inc = l.freq_scale;
            for &e in picks {
                if e < l.n_experts {
                    l.freq[e] += inc;
                }
            }
            if l.freq_scale > 1e18 {
                let s = 1.0 / l.freq_scale;
                l.freq.iter_mut().for_each(|v| *v *= s);
                l.freq_scale = 1.0;
            }
            l.co_scale /= cd.powi(rows as i32);
            l.picks = picks.to_vec();
            l.rows = rows;
            l.step = step;
            debug_assert!(picks.len().is_multiple_of(rows) && k > 0);
        }
        let n = self.layers[ord].n_experts;
        if self.layers[ord].co.is_empty() {
            return;
        }
        for d in 1..=MAX_LEAD.min(ord) {
            let (src, dst) = {
                let (a, b) = self.layers.split_at_mut(ord);
                (&a[ord - d], &mut b[0])
            };
            if src.step != step || src.rows != rows || src.picks.is_empty() {
                continue;
            }
            let ks = src.picks.len() / rows;
            let kd = dst.picks.len() / rows;
            let inc = dst.co_scale;
            let table = &mut dst.co[d - 1];
            for r in 0..rows {
                for &ps in &src.picks[r * ks..(r + 1) * ks] {
                    if ps >= src.n_experts {
                        continue;
                    }
                    for &pd in &dst.picks[r * kd..(r + 1) * kd] {
                        if pd < n {
                            table[ps * n + pd] += inc;
                        }
                    }
                }
            }
            if dst.co_scale > 1e18 {
                let s = 1.0 / dst.co_scale;
                for t in &mut dst.co {
                    t.iter_mut().for_each(|v| *v *= s);
                }
                dst.co_scale = 1.0;
            }
        }
    }

    /// Fused scores for MoE layer `dst_ord`, predicted `lead` MoE layers ahead from the routing
    /// of layer `dst_ord - lead` (already passed to [`Self::observe`]). `gate` are the GPU's
    /// candidates `(expert, probability)` summed over the step's tokens. Returns `(expert, score)`
    /// best first; scores are a distribution (sum 1) when any signal is available.
    pub fn rank(&self, dst_ord: usize, lead: usize, gate: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let Some(dst) = self.layers.get(dst_ord) else { return Vec::new() };
        let n = dst.n_experts;
        let mut s = vec![0.0f32; n];
        let gsum: f32 = gate.iter().filter(|g| g.0 < n).map(|g| g.1).sum();
        if gsum > 0.0 {
            for &(e, p) in gate {
                if e < n {
                    s[e] += p / gsum;
                }
            }
        }
        let lead_i = lead.clamp(1, MAX_LEAD);
        if self.params.fuse {
            let wf = self.params.w_freq[lead_i];
            let fsum: f32 = dst.freq.iter().sum();
            if wf > 0.0 && fsum > 0.0 {
                for (e, &f) in dst.freq.iter().enumerate() {
                    s[e] += wf * f / fsum;
                }
            }
            let wc = self.params.w_co[lead_i];
            if wc > 0.0 && dst_ord >= lead && !dst.co.is_empty() {
                let src = &self.layers[dst_ord - lead];
                if src.step == self.step && !src.picks.is_empty() {
                    let mut co = vec![0.0f32; n];
                    for &ps in &src.picks {
                        if ps < src.n_experts {
                            let row = &dst.co[lead_i - 1][ps * n..(ps + 1) * n];
                            for (c, &v) in co.iter_mut().zip(row) {
                                *c += v;
                            }
                        }
                    }
                    let csum: f32 = co.iter().sum();
                    if csum > 0.0 {
                        for (e, &c) in co.iter().enumerate() {
                            s[e] += wc * c / csum;
                        }
                    }
                }
            }
        }
        let tot: f32 = s.iter().sum();
        let mut out: Vec<(usize, f32)> =
            s.iter().enumerate().filter(|(_, &v)| v > 0.0).map(|(e, &v)| (e, v / tot.max(1e-20))).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// How many of `ranked` to stage for layer `dst_ord` (`rows` tokens): at least `min_mul x top_k`
    /// per row, at most `max_mul x top_k`, growing until `tau` of the score mass is covered.
    /// `cap_mul` (`TLLM_EXPERT_PREFETCH`) lowers the maximum.
    pub fn budget(&self, dst_ord: usize, ranked: &[(usize, f32)], rows: usize, cap_mul: Option<f32>) -> usize {
        let Some(dst) = self.layers.get(dst_ord) else { return 0 };
        let tk = dst.top_k as f32;
        let r = rows.max(1) as f32;
        let hi = (self.params.max_mul.min(cap_mul.unwrap_or(f32::MAX)) * tk * r.sqrt()).ceil() as usize;
        if !self.params.adaptive {
            let k = ((1.5 * tk).ceil() as usize).min(hi.max(dst.top_k));
            return k.min(ranked.len()).min(dst.n_experts);
        }
        let lo = ((self.params.min_mul * tk * r.sqrt()).ceil() as usize).max(1);
        let hi = hi.max(lo);
        let mut mass = 0.0;
        let mut k = 0;
        for &(_, v) in ranked {
            if k >= hi || (k >= lo && mass >= self.params.tau) {
                break;
            }
            mass += v;
            k += 1;
        }
        k
    }
}

/// Recall of the true set `truth` in the first `k` of `ranked`.
pub fn recall_at(ranked: &[(usize, f32)], k: usize, truth: &[usize]) -> f32 {
    if truth.is_empty() {
        return 1.0;
    }
    let hit = truth.iter().filter(|t| ranked.iter().take(k).any(|r| r.0 == **t)).count();
    hit as f32 / truth.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pred(n: usize, k: usize, layers: usize) -> ExpertPredictor {
        ExpertPredictor::new(&vec![(n, k); layers], PredictParams::default())
    }

    #[test]
    fn gate_only_ranks_by_probability() {
        let p = ExpertPredictor::new(&[(8, 2), (8, 2)], PredictParams::strata());
        let r = p.rank(1, 1, &[(3, 0.5), (5, 0.3), (1, 0.2)]);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![3, 5, 1]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn frequency_prior_breaks_flat_gates() {
        let mut p = pred(16, 2, 3);
        // Experts 4 and 9 fire at layer 1 every token.
        for _ in 0..50 {
            p.observe(0, &[0, 1], 1);
            p.observe(1, &[4, 9], 1);
            p.observe(2, &[2, 3], 1);
        }
        // A flat gate over 6 experts: the frequent ones win.
        let gate: Vec<(usize, f32)> = (0..6).map(|e| (e + 4, 1.0 / 6.0)).collect();
        let r = p.rank(1, 1, &gate);
        assert!(r[0].0 == 4 || r[0].0 == 9);
        assert!(r[1].0 == 4 || r[1].0 == 9);
    }

    #[test]
    fn co_activation_learns_cross_layer_links() {
        let mut p = pred(16, 2, 4);
        // Source picks {0,1} at layer 0 -> {5,6} at layer 2 (lead 2); {2,3} -> {10,11}.
        for t in 0..60 {
            let (s, d) = if t % 2 == 0 { ([0, 1], [5, 6]) } else { ([2, 3], [10, 11]) };
            p.observe(0, &s, 1);
            p.observe(1, &[7, 8], 1);
            p.observe(2, &d, 1);
            p.observe(3, &[12, 13], 1);
        }
        // New step: layer 0 routes {0,1}; with no gate signal, co-activation predicts {5,6}.
        p.observe(0, &[0, 1], 1);
        let r = p.rank(2, 2, &[]);
        let top: Vec<usize> = r.iter().take(2).map(|x| x.0).collect();
        assert!(top.contains(&5) && top.contains(&6), "{r:?}");
    }

    #[test]
    fn budget_grows_when_flat_and_shrinks_when_sharp() {
        let p = pred(64, 8, 2);
        let sharp: Vec<(usize, f32)> = (0..16).map(|i| (i, if i < 8 { 0.12 } else { 0.0054 })).collect();
        let flat: Vec<(usize, f32)> = (0..16).map(|i| (i, 1.0 / 16.0)).collect();
        let ks = p.budget(1, &sharp, 1, None);
        let kf = p.budget(1, &flat, 1, None);
        assert_eq!(ks, 8, "sharp prediction stages exactly top_k");
        assert_eq!(kf, 12, "flat prediction stages up to tau mass: {kf}");
        assert!(p.budget(1, &flat, 1, Some(1.0)) == 8, "env cap lowers the maximum");
    }

    #[test]
    fn fixed_budget_is_one_and_a_half_top_k() {
        let p = ExpertPredictor::new(&[(64, 8)], PredictParams::strata());
        let r: Vec<(usize, f32)> = (0..16).map(|i| (i, 1.0 / 16.0)).collect();
        assert_eq!(p.budget(0, &r, 1, None), 12);
    }

    #[test]
    fn multi_row_steps_update_cross_layer_tables_per_row() {
        let mut p = pred(8, 1, 2);
        // Two rows: (0 -> 3) and (1 -> 4) in the same step.
        for _ in 0..20 {
            p.observe(0, &[0, 1], 2);
            p.observe(1, &[3, 4], 2);
        }
        p.observe(0, &[1], 1);
        let r = p.rank(1, 1, &[]);
        assert_eq!(r[0].0, 4);
    }

    #[test]
    fn reset_clears_state_and_recall_counts() {
        let mut p = pred(8, 2, 2);
        p.observe(0, &[1, 2], 1);
        p.observe(1, &[3, 4], 1);
        p.reset_sequence();
        assert!(p.rank(1, 1, &[]).is_empty());
        let ranked = vec![(3, 0.5), (9, 0.3), (4, 0.2)];
        assert_eq!(recall_at(&ranked, 2, &[3, 4]), 0.5);
        assert_eq!(recall_at(&ranked, 3, &[3, 4]), 1.0);
    }
}
