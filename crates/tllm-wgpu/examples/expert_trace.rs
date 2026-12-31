//! Expert-prediction harness: record real MoE routing on the CPU reference path, then replay
//! candidate predictors offline through the production slot policy (`ExpertSlots`) and predictor
//! (`ExpertPredictor`).
//!
//! ```text
//! cargo run --release -p tllm-wgpu --example expert_trace -- capture model.gguf out.trace [n_gen] [chatml]
//! cargo run --release -p tllm-wgpu --example expert_trace -- replay out.trace [slot_frac,..] [chunk]
//! cargo run --release -p tllm-wgpu --example expert_trace -- tune out.trace [slot_frac]
//! ```
//!
//! `capture` runs several diverse prompts token by token (decode-shaped steps) and stores, per
//! token and MoE layer: the routed top-k, and for each lead `d = 1..=4` MoE layers ahead the top
//! gate candidates of layer `+d` when its router is applied to (a) this layer's normed FFN input
//! (what Strata's `ahead()` does) and (b) this layer's residual passed through layer `+d`'s own
//! pre-FFN norm (Pre-gated MoE style). `replay` reports, per predictor and slot budget:
//! recall of the truly routed experts within the staged set, the VRAM-slot hit rate at routing
//! time, SSD stalls (needed, not in VRAM, not RAM-cached and not read ahead early enough) and the
//! mean lead of correct predictions in layers. `chunk > 1` replays prefill-shaped steps.
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

use std::collections::HashMap;
use std::io::{Read, Write};

use tllm_core::engine::{Backend, ForwardItem};
use tllm_core::tokenizer::Tokenizer;
use tllm_gguf::Gguf;
use tllm_wgpu::expert_arena::{ExpertSlots, SlotPolicy};
use tllm_wgpu::expert_predict::{ExpertPredictor, PredictParams, MAX_LEAD};
use tllm_wgpu::{CpuGgufBackend, TieredBudget};

const KC_MAX_MUL: usize = 3;

const PROMPTS: &[(&str, &str)] = &[
    (
        "code",
        "Write a Rust function that parses a CSV line into fields, handling quoted commas, and explain the edge cases:\n```rust\nfn parse_csv_line(line: &str) -> Vec<String> {",
    ),
    ("chat", "Hi! I just moved to a new city and I'm feeling a bit lonely. Can you give me some friendly advice on how to meet people and make friends?"),
    ("math", "Solve step by step: A train leaves a station at 60 km/h. Two hours later a second train leaves the same station at 90 km/h on the same track. How long after the second train departs does it catch up? Then compute the integral of x^2 * e^x dx."),
    (
        "long",
        "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable metal type, oil-based ink and a screw press adapted from wine making. Within fifty years presses had spread across Europe, and books that once took a scribe months to copy could be produced in days. This transformed religion, science and politics: the Reformation spread on pamphlets, scientific results could be checked by distant readers, and literacy rose steadily. In the following passage we continue the story with the rise of newspapers, the steam-powered press of the nineteenth century and the digital revolution that followed,",
    ),
    ("json", "Return a JSON object describing three fictional products with fields id, name, price, tags (array) and in_stock (boolean). Output only JSON:\n{"),
    ("multi", "Traduce al espanol y luego al frances: 'The weather today is lovely, and we are going to the market to buy fresh vegetables and bread for dinner.' Respuesta:"),
];

#[derive(Clone)]
struct LayerRow {
    picks: Vec<u16>,
    /// `gate[d - 1][variant]`: top candidates `(expert, prob)` of layer `+d`; variant 0 = FFN input, 1 = residual.
    gate: Vec<[Vec<(u16, f32)>; 2]>,
}

#[derive(Clone)]
struct Tok {
    prompt: u16,
    gen: bool,
    layers: Vec<LayerRow>,
}

struct Trace {
    abs: Vec<usize>,
    shapes: Vec<(usize, usize)>,
    toks: Vec<Tok>,
}

fn top_n(ranks: &[f32], probs: &[f32], n: usize) -> Vec<(u16, f32)> {
    let mut idx: Vec<usize> = (0..ranks.len()).collect();
    idx.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]).then(a.cmp(&b)));
    idx.into_iter().take(n).map(|i| (i as u16, probs[i])).collect()
}

fn capture(model: &str, out: &str, n_gen: usize, chatml: bool) -> anyhow::Result<()> {
    let path = std::path::PathBuf::from(model);
    let tok = Tokenizer::from_gguf(&Gguf::open(&path)?)?;
    let mut be =
        CpuGgufBackend::load(&path, TieredBudget { vram_bytes: 0, ram_bytes: 40 << 30, allow_mmap_stream: true })?;
    let shapes_all = be.moe_layer_shapes();
    let abs: Vec<usize> = shapes_all.iter().enumerate().filter(|(_, s)| s.is_some()).map(|(i, _)| i).collect();
    let shapes: Vec<(usize, usize)> = shapes_all.iter().flatten().copied().collect();
    eprintln!("MoE layers: {} of {} (n_experts {}, top_k {})", abs.len(), shapes_all.len(), shapes[0].0, shapes[0].1);
    let h = be.config().hidden;
    be.set_moe_trace(true);
    let mut toks: Vec<Tok> = Vec::new();
    for (pi, (name, prompt)) in PROMPTS.iter().enumerate() {
        let text = if chatml {
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        } else {
            (*prompt).to_string()
        };
        let ids = tok.encode_prompt(&text, true)?;
        let seq = 100 + pi as u64;
        let mut all = ids.clone();
        let mut feed = vec![ids[0]];
        let mut fed = 0usize;
        let t0 = std::time::Instant::now();
        let total_steps = ids.len() + n_gen;
        for step in 0..total_steps {
            let logits = be.forward(&[ForwardItem {
                seq,
                tokens: feed.clone(),
                start_pos: step,
                block_table: vec![],
                need_logits: true,
                embed_overrides: vec![],
            }])?;
            fed += 1;
            let recs = be.take_moe_trace();
            anyhow::ensure!(recs.len() == abs.len(), "trace has {} records, expected {}", recs.len(), abs.len());
            let mut layers = Vec::with_capacity(abs.len());
            for (o, rec) in recs.iter().enumerate() {
                let (ne, tk) = shapes[o];
                let (ranks, probs) = be.moe_router_scores(rec.layer, &rec.xn, 1)?;
                let picks: Vec<u16> = top_n(&ranks, &probs, tk).iter().map(|x| x.0).collect();
                let mut gate = Vec::new();
                for d in 1..=MAX_LEAD {
                    let mut pair: [Vec<(u16, f32)>; 2] = [Vec::new(), Vec::new()];
                    if o + d < abs.len() {
                        let dl = abs[o + d];
                        let kc = (KC_MAX_MUL * shapes[o + d].1).min(shapes[o + d].0);
                        let (r0, p0) = be.moe_router_scores(dl, &rec.xn, 1)?;
                        pair[0] = top_n(&r0, &p0, kc);
                        let rn = be.moe_ffn_norm(dl, &rec.resid, 1)?;
                        let (r1, p1) = be.moe_router_scores(dl, &rn, 1)?;
                        pair[1] = top_n(&r1, &p1, kc);
                    }
                    gate.push(pair);
                }
                let _ = (ne, h);
                layers.push(LayerRow { picks, gate });
            }
            toks.push(Tok { prompt: pi as u16, gen: fed > ids.len(), layers });
            if fed < ids.len() {
                feed = vec![ids[fed]];
            } else {
                let l = &logits[0];
                let next = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
                if tok.eos == Some(next) && step + 1 < total_steps {
                    break;
                }
                all.push(next);
                feed = vec![next];
            }
        }
        be.free_seq(seq);
        eprintln!(
            "{name}: {} prompt + {} generated tokens in {:.0}s: ...{:?}",
            ids.len(),
            all.len() - ids.len(),
            t0.elapsed().as_secs_f32(),
            &all[ids.len()..all.len().min(ids.len() + 12)]
        );
        eprintln!("   text: {}", tok.decode(&all[ids.len()..all.len().min(ids.len() + 40)], false).replace('\n', " "));
    }
    write_trace(out, &Trace { abs, shapes, toks })
}

fn w32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn write_trace(path: &str, t: &Trace) -> anyhow::Result<()> {
    let mut b = Vec::new();
    b.extend_from_slice(b"XTR1");
    w32(&mut b, t.abs.len() as u32);
    for (i, &a) in t.abs.iter().enumerate() {
        w32(&mut b, a as u32);
        w32(&mut b, t.shapes[i].0 as u32);
        w32(&mut b, t.shapes[i].1 as u32);
    }
    w32(&mut b, t.toks.len() as u32);
    for tk in &t.toks {
        w32(&mut b, tk.prompt as u32 | (u32::from(tk.gen) << 16));
        for l in &tk.layers {
            for &p in &l.picks {
                b.extend_from_slice(&p.to_le_bytes());
            }
            for pair in &l.gate {
                for v in pair {
                    w32(&mut b, v.len() as u32);
                    for &(e, p) in v {
                        b.extend_from_slice(&e.to_le_bytes());
                        b.extend_from_slice(&p.to_le_bytes());
                    }
                }
            }
        }
    }
    std::fs::File::create(path)?.write_all(&b)?;
    eprintln!("wrote {path}: {} tokens, {} MiB", t.toks.len(), b.len() >> 20);
    Ok(())
}

fn read_trace(path: &str) -> anyhow::Result<Trace> {
    let mut b = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut b)?;
    anyhow::ensure!(&b[..4] == b"XTR1", "bad trace");
    let mut at = 4usize;
    let r32 = |at: &mut usize| {
        let v = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap());
        *at += 4;
        v
    };
    let nl = r32(&mut at) as usize;
    let (mut abs, mut shapes) = (Vec::new(), Vec::new());
    for _ in 0..nl {
        abs.push(r32(&mut at) as usize);
        let n = r32(&mut at) as usize;
        let k = r32(&mut at) as usize;
        shapes.push((n, k));
    }
    let nt = r32(&mut at) as usize;
    let mut toks = Vec::with_capacity(nt);
    for _ in 0..nt {
        let hdr = r32(&mut at);
        let mut layers = Vec::with_capacity(nl);
        for sh in shapes.iter().take(nl) {
            let mut picks = Vec::new();
            for _ in 0..sh.1 {
                picks.push(u16::from_le_bytes(b[at..at + 2].try_into().unwrap()));
                at += 2;
            }
            let mut gate = Vec::new();
            for _ in 0..MAX_LEAD {
                let mut pair: [Vec<(u16, f32)>; 2] = [Vec::new(), Vec::new()];
                for v in &mut pair {
                    let n = r32(&mut at) as usize;
                    for _ in 0..n {
                        let e = u16::from_le_bytes(b[at..at + 2].try_into().unwrap());
                        let p = f32::from_le_bytes(b[at + 2..at + 6].try_into().unwrap());
                        at += 6;
                        v.push((e, p));
                    }
                }
                gate.push(pair);
            }
            layers.push(LayerRow { picks, gate });
        }
        toks.push(Tok { prompt: (hdr & 0xffff) as u16, gen: hdr >> 16 != 0, layers });
    }
    Ok(Trace { abs, shapes, toks })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// LocalMaxxer: decayed-count slot policy only, no prediction.
    None,
    /// Strata `ahead()`: next layer's router on this layer's FFN input, adjacent layers only.
    Strata,
    /// Multi-layer lookahead over MoE layers with the fused predictor.
    Ours,
    /// Upper bound: the next layer's true experts, staged through the same slot policy.
    Oracle,
}

#[derive(Clone)]
struct Cfg {
    name: String,
    mode: Mode,
    params: PredictParams,
    /// Gate source: 0 = FFN input, 1 = residual through the target's norm.
    variant: usize,
    slot_frac: f32,
    policy: SlotPolicy,
    ram_frac: f32,
    loads_cap: usize,
    /// Read-ahead needs this many layers (absolute) of lead to hide an SSD read.
    ssd_lead: usize,
    chunk: usize,
}

#[derive(Default, Clone)]
struct Stats {
    needed: u64,
    hit: u64,
    sync_loads: u64,
    cpu: u64,
    early_loads: u64,
    early_used: u64,
    ssd_needed: u64,
    ssd_stall: u64,
    /// Same, if one layer of lead were enough to hide an SSD read.
    ssd_stall1: u64,
    /// Over every (target, lead) prediction: experts staged, recall hits, truth size.
    staged: [u64; MAX_LEAD + 1],
    rec_hit: [u64; MAX_LEAD + 1],
    rec_truth: [u64; MAX_LEAD + 1],
    preds: [u64; MAX_LEAD + 1],
    /// Needed experts covered by any prediction, and the sum of their best abs leads.
    covered: u64,
    lead_sum: u64,
    routings: u64,
    routings_with_pred: u64,
}

struct Sim {
    cfg: Cfg,
    arenas: Vec<ExpertSlots>,
    /// RAM tier per layer: expert -> (last touch, abs lead of the read-ahead that brought it in; 0 = demand / used).
    ram: Vec<HashMap<usize, (u64, usize)>>,
    ram_cap: Vec<usize>,
    tick: u64,
    st: Stats,
}

impl Sim {
    fn new(cfg: Cfg, shapes: &[(usize, usize)]) -> Self {
        let arenas = shapes
            .iter()
            .map(|&(n, _)| {
                ExpertSlots::with_policy(n, ((n as f32 * cfg.slot_frac).round() as usize).clamp(1, n), cfg.policy)
            })
            .collect();
        let ram_cap = shapes.iter().map(|&(n, _)| ((n as f32 * cfg.ram_frac).round() as usize).max(1)).collect();
        Self { arenas, ram: vec![HashMap::new(); shapes.len()], ram_cap, tick: 0, st: Stats::default(), cfg }
    }

    /// An expert was used (demand-read if it was not cached): cached, read-ahead mark cleared.
    fn ram_touch(&mut self, o: usize, e: usize) {
        let t = self.tick;
        self.ram[o].insert(e, (t, 0));
        self.ram_evict(o);
    }

    /// Read-ahead of `e` with `abs_lead` layers of lead: only counts as hidden when it had enough lead.
    fn ram_prefetch(&mut self, o: usize, e: usize, abs_lead: usize) {
        let t = self.tick;
        let m = &mut self.ram[o];
        match m.get_mut(&e) {
            Some(v) => {
                v.0 = t;
                if v.1 > 0 {
                    v.1 = v.1.max(abs_lead);
                }
            }
            None => {
                m.insert(e, (t, abs_lead));
            }
        }
        self.ram_evict(o);
    }

    fn ram_evict(&mut self, o: usize) {
        let cap = self.ram_cap[o];
        let m = &mut self.ram[o];
        while m.len() > cap {
            let (&victim, _) = m.iter().min_by_key(|(_, v)| v.0).unwrap();
            m.remove(&victim);
        }
    }

    /// One sequence (prompt) of steps. `steps[s][o]` = rows of picks per layer.
    fn run(&mut self, tr: &Trace, steps: &[Vec<&Tok>]) {
        let shapes = &tr.shapes;
        let nl = shapes.len();
        let mut pred = ExpertPredictor::new(shapes, self.cfg.params.clone());
        for rows_toks in steps {
            let rows = rows_toks.len();
            // pending[o] = list of (lead_moe, abs_lead, selected set)
            let mut pending: Vec<Vec<(usize, usize, Vec<usize>)>> = vec![Vec::new(); nl];
            for o in 0..nl {
                self.tick += 1;
                let tick = self.tick;
                let picks: Vec<usize> =
                    rows_toks.iter().flat_map(|t| t.layers[o].picks.iter().map(|&p| p as usize)).collect();
                let mut needed = picks.clone();
                needed.sort_unstable();
                needed.dedup();
                let arena = &mut self.arenas[o];
                let before: Vec<usize> = needed.iter().copied().filter(|&e| arena.is_resident(e)).collect();
                let (_, early_used) = arena.consume_prediction(&needed);
                self.st.early_used += early_used;
                let loads = arena.plan(&picks, rows, tick);
                self.st.needed += needed.len() as u64;
                self.st.hit += before.len() as u64;
                self.st.sync_loads += loads.len() as u64;
                let left = (needed.len() - before.len() - loads.len()) as u64;
                if self.cfg.policy.gpu_only {
                    // GPU-only: what found no slot runs in a later wave on the GPU (one more copy the GPU waits for).
                    self.st.sync_loads += left;
                } else {
                    self.st.cpu += left;
                }
                self.st.routings += 1;
                // SSD tier accounting for the experts VRAM did not already hold.
                let pend = std::mem::take(&mut pending[o]);
                for &e in &needed {
                    if before.contains(&e) {
                        continue;
                    }
                    self.st.ssd_needed += 1;
                    let ent = self.ram[o].get(&e).copied();
                    self.st.ssd_stall += u64::from(!ent.is_some_and(|v| v.1 == 0 || v.1 >= self.cfg.ssd_lead));
                    self.st.ssd_stall1 += u64::from(ent.is_none());
                }
                for &e in &needed {
                    self.ram_touch(o, e);
                }
                // Settle the predictions made for this layer.
                if !pend.is_empty() {
                    self.st.routings_with_pred += 1;
                }
                for (lead, _, sel) in &pend {
                    self.st.preds[*lead] += 1;
                    self.st.staged[*lead] += sel.len() as u64;
                    self.st.rec_truth[*lead] += needed.len() as u64;
                    self.st.rec_hit[*lead] += needed.iter().filter(|e| sel.contains(e)).count() as u64;
                }
                for &e in &needed {
                    let best = pend.iter().filter(|(_, _, sel)| sel.contains(&e)).map(|p| p.1).max();
                    if let Some(l) = best {
                        self.st.covered += 1;
                        self.st.lead_sum += l as u64;
                    }
                }
                pred.observe(o, &picks, rows);
                if self.cfg.mode == Mode::None {
                    continue;
                }
                let la =
                    if matches!(self.cfg.mode, Mode::Strata | Mode::Oracle) { 1 } else { self.cfg.params.lookahead };
                for d in 1..=la.min(MAX_LEAD) {
                    let dst = o + d;
                    if dst >= nl {
                        break;
                    }
                    let abs_lead = tr.abs[dst] - tr.abs[o];
                    if self.cfg.mode == Mode::Strata && abs_lead != 1 {
                        continue;
                    }
                    // Union of the rows' gate candidates, probabilities summed.
                    let mut g: HashMap<usize, f32> = HashMap::new();
                    for t in rows_toks {
                        for &(e, p) in &t.layers[o].gate[d - 1][self.cfg.variant] {
                            *g.entry(e as usize).or_default() += p;
                        }
                    }
                    let kc = (self.cfg.params.cand_mul * shapes[dst].1).min(shapes[dst].0);
                    let mut gate: Vec<(usize, f32)> = g.into_iter().collect();
                    gate.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    gate.truncate(kc * rows.min(4));
                    let ranked = pred.rank(dst, d, &gate);
                    let k = pred.budget(dst, &ranked, rows, None);
                    let mut sel: Vec<usize> = ranked.iter().take(k).map(|r| r.0).collect();
                    if self.cfg.mode == Mode::Oracle {
                        sel = rows_toks.iter().flat_map(|t| t.layers[dst].picks.iter().map(|&p| p as usize)).collect();
                        sel.sort_unstable();
                        sel.dedup();
                    }
                    let mut loaded: Vec<usize> = Vec::new();
                    let tk = shapes[dst].1 as f32;
                    let scored: Vec<(usize, f32)> = if self.cfg.mode == Mode::Oracle {
                        sel.iter().map(|&e| (e, 1.0)).collect()
                    } else {
                        ranked.iter().take(k).map(|r| (r.0, (r.1 * tk).min(1.0))).collect()
                    };
                    // Predicted reuse feeds the eviction score; experts predicted within the protected lead are spared.
                    self.arenas[dst].note_reuse(&scored, d <= self.cfg.params.lookahead);
                    if d <= self.cfg.params.vram_lead {
                        let l = self.arenas[dst].plan_ahead_conf(&scored, self.cfg.loads_cap, tick);
                        self.st.early_loads += l.len() as u64;
                        loaded = l.iter().map(|x| x.0).collect();
                    }
                    for &e in &sel {
                        // Joint planning: nothing to read ahead for what VRAM already holds.
                        if !self.arenas[dst].is_resident(e) || loaded.contains(&e) {
                            self.ram_prefetch(dst, e, abs_lead);
                        }
                    }
                    pending[dst].push((d, abs_lead, sel));
                }
            }
        }
    }
}

fn evaluate(tr: &Trace, cfg: &Cfg, prompts: &[u16]) -> Stats {
    let mut sim = Sim::new(cfg.clone(), &tr.shapes);
    for &pi in prompts {
        let toks: Vec<&Tok> = tr.toks.iter().filter(|t| t.prompt == pi && (cfg.chunk <= 1 || !t.gen)).collect();
        let steps: Vec<Vec<&Tok>> = toks.chunks(cfg.chunk.max(1)).map(|c| c.to_vec()).collect();
        sim.run(tr, &steps);
    }
    sim.st
}

fn row(name: &str, s: &Stats, tokens: usize, chunk: usize, nl: usize) -> String {
    let hit = s.hit as f64 / s.needed.max(1) as f64;
    let eff = (s.hit + s.sync_loads) as f64 / s.needed.max(1) as f64;
    let stall = s.ssd_stall as f64 / s.ssd_needed.max(1) as f64;
    let stall1 = s.ssd_stall1 as f64 / s.ssd_needed.max(1) as f64;
    let rec: Vec<String> = (1..=3)
        .map(|d| {
            if s.preds[d] == 0 {
                "  -  ".into()
            } else {
                format!("{:4.1}%", 100.0 * s.rec_hit[d] as f64 / s.rec_truth[d] as f64)
            }
        })
        .collect();
    let avg_b: f64 = {
        let (a, n): (u64, u64) = (1..=MAX_LEAD).fold((0, 0), |acc, d| (acc.0 + s.staged[d], acc.1 + s.preds[d]));
        if n == 0 {
            0.0
        } else {
            a as f64 / n as f64
        }
    };
    let lead = if s.covered == 0 { 0.0 } else { s.lead_sum as f64 / s.covered as f64 };
    let cover = s.covered as f64 / s.needed.max(1) as f64;
    let early_waste = if s.early_loads == 0 { 0.0 } else { 1.0 - s.early_used as f64 / s.early_loads as f64 };
    let _ = (chunk, nl);
    format!(
        "{name:<26} | {} {} {} | {avg_b:5.1} | {:5.1}% | {:5.1}% | {:5.1}% {:5.1}% {:5.2}/t | {:5.1}% | {lead:4.2} | {:5.1}% | {:5.2} | {:4.1}%",
        rec[0],
        rec[1],
        rec[2],
        100.0 * hit,
        100.0 * eff,
        100.0 * stall,
        100.0 * stall1,
        s.ssd_stall as f64 / (tokens.max(1) as f64 / chunk.max(1) as f64),
        100.0 * cover,
        100.0 * s.routings_with_pred as f64 / s.routings.max(1) as f64,
        (s.sync_loads + s.early_loads) as f64 / (tokens.max(1) as f64 / chunk.max(1) as f64),
        100.0 * early_waste,
    ) + &format!(
        " | {:5.2} | {:5.2} | {:6.2}",
        s.sync_loads as f64 / (tokens.max(1) as f64 / chunk.max(1) as f64),
        s.cpu as f64 / (tokens.max(1) as f64 / chunk.max(1) as f64),
        (s.needed - s.hit) as f64 / (tokens.max(1) as f64 / chunk.max(1) as f64),
    )
}

fn configs(frac: f32, chunk: usize) -> Vec<Cfg> {
    let base = Cfg {
        name: String::new(),
        mode: Mode::Ours,
        params: PredictParams::default(),
        variant: 1,
        slot_frac: frac,
        policy: SlotPolicy::default(),
        ram_frac: 0.5,
        loads_cap: if chunk > 1 { 16 } else { 4 },
        ssd_lead: 2,
        chunk,
    };
    let mk = |name: &str, mode: Mode, params: PredictParams, variant: usize| Cfg {
        name: name.into(),
        mode,
        policy: SlotPolicy { early_margin: params.early_margin, ..SlotPolicy::default() },
        params,
        variant,
        ..base.clone()
    };
    let credit = PredictParams { early_margin: None, ..PredictParams::default() };
    let gate_only = PredictParams { fuse: false, adaptive: false, ..credit.clone() };
    let fused_fixed = PredictParams { adaptive: false, ..credit.clone() };
    let la1 = PredictParams { lookahead: 1, vram_lead: 1, ..credit.clone() };
    vec![
        mk("LocalMaxxer (counts only) = our host-tier decode policy", Mode::None, PredictParams::default(), 0),
        mk("oracle next layer", Mode::Oracle, PredictParams::strata(), 0),
        mk("Strata (next layer, gate)", Mode::Strata, PredictParams::strata(), 0),
        mk("gate, resid, next MoE", Mode::Ours, PredictParams { lookahead: 1, vram_lead: 1, ..gate_only.clone() }, 1),
        mk("gate, FFN-in, 3 ahead", Mode::Ours, gate_only.clone(), 0),
        mk("gate, resid, 3 ahead", Mode::Ours, gate_only, 1),
        mk("fused, 1 ahead", Mode::Ours, PredictParams { fuse: true, adaptive: false, ..la1.clone() }, 1),
        mk("fused, 3 ahead, fixed 1.5k", Mode::Ours, fused_fixed, 1),
        mk("ours (fused+adaptive, 3)", Mode::Ours, PredictParams::default(), 1),
        mk("ours, credit admission", Mode::Ours, PredictParams { early_margin: None, ..PredictParams::default() }, 1),
        mk("ours, 4 ahead, vram 2", Mode::Ours, PredictParams { lookahead: 4, ..PredictParams::default() }, 1),
        mk("ours, vram lead 1", Mode::Ours, PredictParams { vram_lead: 1, ..PredictParams::default() }, 1),
        mk("ours, vram lead 3", Mode::Ours, PredictParams { vram_lead: 3, ..PredictParams::default() }, 1),
        mk("ours, margin 0", Mode::Ours, PredictParams { early_margin: Some(0.0), ..PredictParams::default() }, 1),
        mk("ours, margin .1", Mode::Ours, PredictParams { early_margin: Some(0.1), ..PredictParams::default() }, 1),
        mk("ours, margin .2", Mode::Ours, PredictParams { early_margin: Some(0.2), ..PredictParams::default() }, 1),
        mk(
            "ours, margin 0, lead 3",
            Mode::Ours,
            PredictParams { early_margin: Some(0.0), vram_lead: 3, ..PredictParams::default() },
            1,
        ),
        Cfg {
            loads_cap: 16,
            ..mk(
                "ours, margin 0, lead 3, cap 16",
                Mode::Ours,
                PredictParams { early_margin: Some(0.0), vram_lead: 3, ..PredictParams::default() },
                1,
            )
        },
    ]
}

fn header() -> String {
    "predictor                  | recall@sel d=1/2/3 (MoE layers)| sel  | VRAM  | VRAM+ | SSD stall (lead>=2 / >=1 / per step) | cover | lead | w/pred | PCIe/ | early | GPU-wait copies/step | CPU experts/step | host-tier misses/step\n\
     (slot budget = fraction of experts per layer resident)       |                       | size | hit   | +sync |                           |       | (lay)|        | token | waste"
        .into()
}

fn replay(path: &str, fracs: &[f32], chunk: usize) -> anyhow::Result<()> {
    let tr = read_trace(path)?;
    let mut prompts: Vec<u16> = tr.toks.iter().map(|t| t.prompt).collect();
    prompts.dedup();
    let n_tok = tr.toks.iter().filter(|t| chunk <= 1 || !t.gen).count();
    println!(
        "trace {path}: {} MoE layers (n_experts {}, top_k {}), {} tokens, {} prompts, chunk {}",
        tr.shapes.len(),
        tr.shapes[0].0,
        tr.shapes[0].1,
        n_tok,
        prompts.len(),
        chunk
    );
    for &f in fracs {
        println!(
            "\nslot budget {:.0}% of experts per layer, RAM tier 50%, early-copy cap per layer {}",
            f * 100.0,
            if chunk > 1 { 16 } else { 4 }
        );
        println!("{}", header());
        for cfg in configs(f, chunk) {
            let s = evaluate(&tr, &cfg, &prompts);
            println!("{}", row(&cfg.name, &s, n_tok, chunk, tr.shapes.len()));
        }
    }
    Ok(())
}

/// Grid over the prior weights on half of the prompts, report both halves.
fn tune(path: &str, frac: f32) -> anyhow::Result<()> {
    let tr = read_trace(path)?;
    let mut prompts: Vec<u16> = tr.toks.iter().map(|t| t.prompt).collect();
    prompts.dedup();
    let train: Vec<u16> = prompts.iter().copied().filter(|p| p % 2 == 0).collect();
    let test: Vec<u16> = prompts.iter().copied().filter(|p| p % 2 == 1).collect();
    let mut best: Option<(f64, PredictParams)> = None;
    for &wf in &[0.0f32, 0.03, 0.1] {
        for &wc in &[0.0f32, 0.05, 0.1, 0.2, 0.4] {
            for &tau in &[0.7f32] {
                for &fd in &[0.95f32] {
                    let mut p = PredictParams { freq_decay: fd, ..PredictParams::default() };
                    // Priors matter more the further ahead the gate is extrapolated: weight grows with the lead.
                    for d in 1..=MAX_LEAD {
                        p.w_freq[d] = wf * d as f32 / 2.0;
                        p.w_co[d] = wc * d as f32 / 2.0;
                    }
                    p.tau = tau;
                    let cfg = Cfg { params: p.clone(), ..configs(frac, 1)[8].clone() };
                    let s = evaluate(&tr, &cfg, &train);
                    // Fewest SSD stalls, charged for staging more experts than top_k.
                    let n_p: u64 = s.preds.iter().sum();
                    let avg_sel = s.staged.iter().sum::<u64>() as f64 / n_p.max(1) as f64;
                    let stall = s.ssd_stall as f64 / s.ssd_needed.max(1) as f64;
                    let score = -stall - 0.004 * (avg_sel - tr.shapes[0].1 as f64).max(0.0);
                    let r = s.rec_hit[1] as f64 / s.rec_truth[1].max(1) as f64;
                    println!(
                    "wf {wf:.2} wc {wc:.2} tau {tau:.2} fd {fd}: recall@d1 {:.1}% sel {avg_sel:.1} ssd stall {:.1}% score {score:.4}",
                    100.0 * r,
                    100.0 * stall
                );
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        best = Some((score, p));
                    }
                }
            }
        }
    }
    let (sc, p) = best.unwrap();
    println!("best on train {train:?}: score {sc:.4} w_freq {:?} w_co {:?} tau {}", p.w_freq, p.w_co, p.tau);
    for (label, set) in [("train", &train), ("test", &test)] {
        for cfg in [
            configs(frac, 1)[0].clone(),
            configs(frac, 1)[2].clone(),
            Cfg { params: p.clone(), ..configs(frac, 1)[8].clone() },
        ] {
            let s = evaluate(&tr, &cfg, set);
            println!("{label} {}", row(&cfg.name, &s, 1, 1, 1));
        }
    }
    Ok(())
}

/// Hit rate vs PCIe copies per token for slot-policy sweeps of the counts-only policy and of ours.
fn pareto(path: &str, frac: f32) -> anyhow::Result<()> {
    let tr = read_trace(path)?;
    let mut prompts: Vec<u16> = tr.toks.iter().map(|t| t.prompt).collect();
    prompts.dedup();
    let n_tok = tr.toks.len() as f64;
    println!("system | decay hyst margin early | VRAM hit | copies/token | SSD stall (>=2 / >=1)");
    let base = configs(frac, 1);
    for (label, idx, early) in [
        ("LocalMaxxer", 0usize, None),
        ("Strata", 2, None),
        ("ours credit", 8, None),
        ("ours conf.25", 8, Some(0.25f32)),
        ("ours conf.5", 8, Some(0.5)),
        ("ours conf1", 8, Some(1.0)),
    ] {
        for &decay in &[0.98f32, 0.99, 0.995, 0.999] {
            for &(hyst, margin) in &[(1.0f32, 0.25f32), (1.5, 0.5), (2.5, 1.0)] {
                let mut cfg = base[idx].clone();
                cfg.policy = SlotPolicy { decay, hyst, margin, early_margin: early, ..SlotPolicy::default() };
                let s = evaluate(&tr, &cfg, &prompts);
                println!(
                    "{label} | {decay} {hyst} {margin} {} | {:.1}% | {:.2} | {:.1}% {:.1}%",
                    early.map_or("-".into(), |e| e.to_string()),
                    100.0 * s.hit as f64 / s.needed.max(1) as f64,
                    (s.sync_loads + s.early_loads) as f64 / n_tok,
                    100.0 * s.ssd_stall as f64 / s.ssd_needed.max(1) as f64,
                    100.0 * s.ssd_stall1 as f64 / s.ssd_needed.max(1) as f64,
                );
            }
        }
    }
    Ok(())
}

/// Host-tier decode (`host_tier.rs`): a missed expert is read in place over PCIe this token and may be promoted into a
/// VRAM slot afterwards, so what costs PCIe time per token is `misses + promotions` expert copies, never a stall.
/// Sweeps the slot policy (promote every miss = `gpu_only`, or the count-hysteresis rule) and prints the PCIe volume
/// next to the policies the other systems ship: LocalMaxxer's decayed counts with hysteresis, Strata's next-layer
/// prediction (early copies; its misses stall instead).
fn tier(path: &str, frac: f32, exp_mb: f64, gbps: f64) -> anyhow::Result<()> {
    let tr = read_trace(path)?;
    let mut prompts: Vec<u16> = tr.toks.iter().map(|t| t.prompt).collect();
    prompts.dedup();
    let n_tok = tr.toks.len() as f64;
    println!(
        "trace {path}: slot budget {:.0}%, expert {exp_mb} MB x3 banks, PCIe {gbps} GB/s; per token: misses = experts read in place, promo = copies into slots",
        frac * 100.0
    );
    println!("policy | hit | misses/tok | promo/tok | PCIe MB/tok | PCIe ms/tok | GPU stalls/tok");
    let base = configs(frac, 1);
    let mut rows: Vec<(f64, String)> = Vec::new();
    let mut add = |label: String, cfg: &Cfg, stalls_on_miss: bool| {
        let s = evaluate(&tr, cfg, &prompts);
        let miss = (s.needed - s.hit) as f64 / n_tok;
        let promo = (s.sync_loads + s.early_loads) as f64 / n_tok;
        // Tier: misses are read in place and promotions copied; the others copy each miss (stall) plus early copies.
        let copies = if stalls_on_miss { promo } else { miss + promo };
        let mb = copies * exp_mb;
        let stalls = if stalls_on_miss { s.sync_loads as f64 / n_tok } else { 0.0 };
        rows.push((
            mb,
            format!(
                "{label} | {:.1}% | {miss:.1} | {promo:.1} | {mb:.0} | {:.1} | {stalls:.1}",
                100.0 * s.hit as f64 / s.needed.max(1) as f64,
                mb / gbps
            ),
        ));
    };
    for (label, idx) in [
        ("LocalMaxxer (counts, demand copy)", 0usize),
        ("Strata (next layer, early copy)", 2),
        ("ours 3-ahead (early copy)", 8),
    ] {
        add(label.to_string(), &base[idx], true);
    }
    for &gpu_only in &[true, false] {
        for &decay in &[0.98f32, 0.995] {
            for &(hyst, margin) in &[(1.0f32, 0.25f32), (1.5, 0.5), (2.5, 1.0), (4.0, 2.0), (8.0, 4.0)] {
                if gpu_only && (hyst, margin) != (1.5, 0.5) {
                    continue;
                }
                let mut cfg = base[0].clone();
                cfg.policy = SlotPolicy { decay, hyst, margin, early_margin: None, gpu_only };
                add(
                    format!(
                        "tier counts promote={} decay {decay} hyst {hyst} margin {margin}",
                        if gpu_only { "every miss" } else { "hysteresis" }
                    ),
                    &cfg,
                    false,
                );
            }
        }
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, r) in rows {
        println!("{r}");
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("capture") => capture(
            &a[2],
            &a[3],
            a.get(4).and_then(|s| s.parse().ok()).unwrap_or(120),
            a.get(5).is_some_and(|s| s == "chatml"),
        ),
        Some("replay") => {
            let fracs: Vec<f32> = a
                .get(3)
                .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
                .unwrap_or_else(|| vec![0.25, 0.5]);
            replay(&a[2], &fracs, a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1))
        }
        Some("tier") => tier(
            &a[2],
            a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.44),
            a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.77),
            a.get(5).and_then(|s| s.parse().ok()).unwrap_or(11.3),
        ),
        Some("pareto") => pareto(&a[2], a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.25)),
        Some("tune") => tune(&a[2], a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.25)),
        _ => anyhow::bail!("usage: expert_trace capture|replay|tune ..."),
    }
}
