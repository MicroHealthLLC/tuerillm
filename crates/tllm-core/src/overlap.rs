//! Overlap (async) scheduling: the backend runs on its own GPU-worker thread so the engine
//! thread can schedule and prepare step `N+1` (and stream / stop-check / detokenize-feed step
//! `N-1`) while the GPU executes step `N`.
//!
//! Ported from SGLang's overlap scheduler (`python/sglang/srt/managers/scheduler.py`
//! `event_loop_overlap` + `tp_worker_overlap_thread.py`: a forward thread fed by a queue,
//! next-step input ids that reference "future" tokens resolved by the worker right before the
//! launch) and vLLM V1 async scheduling (`vllm/v1/core/sched/async_scheduler.py`
//! `num_output_placeholders`, `vllm/v1/engine/core.py` `step_with_batch_queue`).
//!
//! The engine commits a placeholder token for every sequence whose next token is still on the
//! GPU, and marks the next step's decode input for that sequence with
//! [`StepItem::resolve_prev`]. The worker processes jobs strictly in FIFO order, so when it
//! reaches step `N+1` it already holds step `N`'s sampled tokens and patches the inputs on
//! the host (no device round trip with the engine thread). Sampling of non-greedy rows runs
//! on the worker too (it owns each sequence's RNG while pipelining), like vLLM's model runner
//! owning the sampler.
//!
//! Every other backend call goes through [`BackendProxy`], which forwards it to the worker as a
//! closure on the same FIFO queue, so the existing synchronous engine paths (speculative rounds,
//! embeddings, grammar-constrained steps) run unchanged and stay correctly ordered behind any
//! in-flight step.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender};
use std::sync::Arc;

use anyhow::Result;

use crate::device_sample::{sample_candidates, DeviceSampling};
use crate::engine::{Backend, BackendInfo, ForwardItem, StepLogits, StepOutput};
use crate::kv::SeqId;
use crate::sampler::{argmax, sample, Rng, Sampled, SamplingParams};

/// Placeholder token committed for an in-flight output (never sent to a backend).
pub const PLACEHOLDER: u32 = u32::MAX;

/// Host sampling instructions for a logits row the backend returns as `StepLogits::Full`.
#[derive(Debug, Clone)]
pub struct SampleSpec {
    pub params: Arc<SamplingParams>,
    /// Generated-token history for penalties (only sent when the request uses penalties);
    /// the worker appends the resolved placeholder token itself.
    pub hist: Option<Vec<u32>>,
    /// The sequence's RNG, handed to the worker the first time it samples that sequence.
    pub rng_init: Option<Rng>,
}

#[derive(Debug, Clone)]
pub struct StepItem {
    pub item: ForwardItem,
    /// `item.tokens[0]` is this sequence's token sampled by the previous step job.
    pub resolve_prev: bool,
    pub greedy: bool,
    pub sample: Option<SampleSpec>,
}

#[derive(Debug, Default)]
pub struct StepJob {
    pub decode: Vec<StepItem>,
    pub prefill: Vec<StepItem>,
    /// Run decode rows and prefill chunks in one `forward_step` (see `Backend::mixed_batch`).
    pub mixed: bool,
}

pub struct StepOut {
    pub decode: Result<Vec<(SeqId, Sampled)>>,
    pub prefill: Result<Vec<(SeqId, Sampled)>>,
}

/// Worker-side state: the backend plus what it needs to resolve and sample pipelined steps.
pub struct Worker {
    pub backend: Box<dyn Backend>,
    last: HashMap<SeqId, u32>,
    rngs: HashMap<SeqId, Rng>,
}

impl Worker {
    fn forget(&mut self, seq: SeqId) {
        self.last.remove(&seq);
        self.rngs.remove(&seq);
    }

    fn run_step(&mut self, job: StepJob) -> StepOut {
        let StepJob { mut decode, prefill, mixed } = job;
        let mut resolve_err = None;
        for it in &mut decode {
            if it.resolve_prev {
                match self.last.get(&it.item.seq) {
                    Some(&t) => {
                        it.item.tokens[0] = t;
                        if let Some(h) = it.sample.as_mut().and_then(|s| s.hist.as_mut()) {
                            h.push(t);
                        }
                    }
                    None => resolve_err = Some(it.item.seq),
                }
            }
        }
        if let Some(seq) = resolve_err {
            let e = || Err(anyhow::anyhow!("async scheduling: no previous token for sequence {seq}"));
            return StepOut { decode: e(), prefill: if prefill.is_empty() { Ok(vec![]) } else { e() } };
        }
        if mixed && !decode.is_empty() && !prefill.is_empty() {
            let n_dec = decode.len();
            let mut all = decode;
            all.extend(prefill);
            return match self.forward(&all) {
                Ok(mut v) => {
                    let pre = v.split_off(n_dec.min(v.len()));
                    StepOut { decode: Ok(v), prefill: Ok(pre) }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    StepOut { decode: Err(e), prefill: Err(anyhow::anyhow!(msg)) }
                }
            };
        }
        let decode = if decode.is_empty() { Ok(vec![]) } else { self.forward(&decode) };
        let prefill = if prefill.is_empty() { Ok(vec![]) } else { self.forward(&prefill) };
        StepOut { decode, prefill }
    }

    fn forward(&mut self, items: &[StepItem]) -> Result<Vec<(SeqId, Sampled)>> {
        let fi: Vec<ForwardItem> = items.iter().map(|s| s.item.clone()).collect();
        let greedy: Vec<bool> = items.iter().map(|s| s.greedy).collect();
        // Device sampling requests for host-sampled rows without penalties (the seed comes from
        // the sequence's RNG, which the worker owns while pipelining).
        let mut sampling: Vec<Option<DeviceSampling>> = Vec::with_capacity(items.len());
        let device = self.backend.device_sampling();
        for it in items {
            let rs = match (&it.sample, it.greedy || !it.item.need_logits) {
                (Some(spec), false) if device && spec.hist.is_none() => {
                    let seq = it.item.seq;
                    let rng =
                        self.rngs.entry(seq).or_insert_with(|| spec.rng_init.clone().unwrap_or_else(|| Rng::new(seq)));
                    DeviceSampling::for_params(&spec.params, rng)
                }
                _ => None,
            };
            sampling.push(rs);
        }
        let out = self.backend.forward_step_sampled(&fi, &greedy, &sampling)?;
        let want: Vec<(&StepItem, Option<DeviceSampling>)> =
            items.iter().zip(sampling).filter(|(s, _)| s.item.need_logits).collect();
        anyhow::ensure!(out.len() == want.len(), "backend returned {} rows for {} items", out.len(), want.len());
        // Full rows are sampled on the host, in parallel when there are several (CPU sampling
        // over a 150k-260k vocabulary is ~0.3-1 ms per row).
        let mut jobs: Vec<(usize, Vec<f32>, Option<SampleSpec>, Rng)> = Vec::new();
        let mut res: Vec<Option<Sampled>> = vec![None; want.len()];
        for (i, ((it, rs), row)) in want.iter().zip(out).enumerate() {
            let seq = it.item.seq;
            let take_rng = |rngs: &mut HashMap<SeqId, Rng>| {
                rngs.remove(&seq).unwrap_or_else(|| {
                    it.sample.as_ref().and_then(|s| s.rng_init.clone()).unwrap_or_else(|| Rng::new(seq))
                })
            };
            match row {
                StepOutput::Logits(StepLogits::GreedyToken(t)) => {
                    res[i] = Some(Sampled { token: t, logprob: 0.0, top: vec![] })
                }
                StepOutput::Candidates(c) => {
                    let mut rng = take_rng(&mut self.rngs);
                    let s = rs.as_ref().and_then(|rs| sample_candidates(&c, rs, &mut rng));
                    self.rngs.insert(seq, rng);
                    res[i] = Some(s.ok_or_else(|| anyhow::anyhow!("backend returned unusable sampling candidates"))?);
                }
                StepOutput::Logits(StepLogits::Full(r)) => {
                    let rng = take_rng(&mut self.rngs);
                    jobs.push((i, r, it.sample.clone(), rng));
                }
            }
        }
        let run = |j: &mut (usize, Vec<f32>, Option<SampleSpec>, Rng)| -> Sampled {
            let (_, row, spec, rng) = j;
            match spec {
                Some(s) => sample(row, &s.params, s.hist.as_deref().unwrap_or(&[]), rng),
                None => Sampled { token: argmax(row), logprob: 0.0, top: vec![] },
            }
        };
        let sampled: Vec<Sampled> = if jobs.len() >= 4 {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
            let per = jobs.len().div_ceil(threads);
            std::thread::scope(|sc| {
                let hs: Vec<_> = jobs
                    .chunks_mut(per)
                    .map(|ch| sc.spawn(move || ch.iter_mut().map(run).collect::<Vec<_>>()))
                    .collect();
                hs.into_iter().flat_map(|h| h.join().expect("sampler thread")).collect()
            })
        } else {
            jobs.iter_mut().map(run).collect()
        };
        for (j, s) in jobs.into_iter().zip(sampled) {
            let (i, _, _, rng) = j;
            self.rngs.insert(want[i].0.item.seq, rng);
            res[i] = Some(s);
        }
        Ok(want
            .iter()
            .zip(res)
            .map(|((it, _), s)| {
                let s = s.expect("every row sampled");
                self.last.insert(it.item.seq, s.token);
                (it.item.seq, s)
            })
            .collect())
    }
}

type CallFn = Box<dyn FnOnce(&mut Worker) + Send>;

enum Job {
    Call(CallFn),
    Step(StepJob),
}

/// Counters the worker maintains (exported through `EngineStats`).
#[derive(Default, Debug)]
pub struct OverlapStats {
    /// Pipelined steps executed by the worker.
    pub steps: AtomicU64,
    /// Steps whose successor was already queued when they finished (the GPU went straight on
    /// to the next batch: one batch kept in flight).
    pub overlapped: AtomicU64,
    /// Host time between consecutive pipelined forwards on the worker, microseconds.
    pub gap_us: AtomicU64,
}

/// Engine-side handle: submit pipelined steps and collect their outputs in order.
pub struct Overlap {
    tx: Sender<Job>,
    out: Receiver<StepOut>,
    pub stats: Arc<OverlapStats>,
}

impl Overlap {
    /// Move `backend` onto a new worker thread. Returns the step handle and a [`BackendProxy`]
    /// that forwards every other backend call to the same FIFO queue.
    pub fn spawn(backend: Box<dyn Backend>, name: &str) -> (Overlap, BackendProxy) {
        let info = backend.info();
        let (tx, rx) = channel::<Job>();
        let (otx, orx) = channel::<StepOut>();
        let stats = Arc::new(OverlapStats::default());
        let wst = stats.clone();
        std::thread::Builder::new()
            .name(format!("tllm-gpu-{name}"))
            .spawn(move || {
                let mut w = Worker { backend, last: HashMap::new(), rngs: HashMap::new() };
                let mut pending: Option<Job> = None;
                let mut last_end: Option<std::time::Instant> = None;
                loop {
                    let job = match pending.take() {
                        Some(j) => j,
                        None => match rx.recv() {
                            Ok(j) => j,
                            Err(_) => return,
                        },
                    };
                    match job {
                        Job::Call(f) => {
                            f(&mut w);
                            last_end = None;
                        }
                        Job::Step(j) => {
                            if let Some(t) = last_end {
                                wst.gap_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                            }
                            let out = w.run_step(j);
                            last_end = Some(std::time::Instant::now());
                            pending = rx.try_recv().ok();
                            wst.steps.fetch_add(1, Ordering::Relaxed);
                            if matches!(pending, Some(Job::Step(_))) {
                                wst.overlapped.fetch_add(1, Ordering::Relaxed);
                            } else {
                                last_end = None;
                            }
                            if otx.send(out).is_err() {
                                return;
                            }
                        }
                    }
                }
            })
            .expect("spawn gpu worker thread");
        (Overlap { tx: tx.clone(), out: orx, stats }, BackendProxy { tx, info })
    }

    pub fn submit(&self, job: StepJob) {
        let _ = self.tx.send(Job::Step(job));
    }

    /// Block until the oldest submitted step finishes.
    pub fn recv(&self) -> StepOut {
        self.out.recv().unwrap_or_else(|_| StepOut {
            decode: Err(anyhow::anyhow!("gpu worker stopped")),
            prefill: Err(anyhow::anyhow!("gpu worker stopped")),
        })
    }

    /// Take back the RNGs of sequences the worker sampled (before falling back to the
    /// synchronous path, which samples on the engine thread).
    pub fn take_rngs(&self) -> HashMap<SeqId, Rng> {
        call(&self.tx, |w| std::mem::take(&mut w.rngs))
    }
}

fn call<R: Send + 'static>(tx: &Sender<Job>, f: impl FnOnce(&mut Worker) -> R + Send + 'static) -> R {
    let (rtx, rrx) = sync_channel(1);
    tx.send(Job::Call(Box::new(move |w| {
        let _ = rtx.send(f(w));
    })))
    .expect("gpu worker stopped");
    rrx.recv().expect("gpu worker stopped")
}

/// `Backend` implementation that runs every call on the GPU-worker thread, in FIFO order with
/// pipelined steps. Calls without a result (`release`, `truncate_seq`) do not wait.
pub struct BackendProxy {
    tx: Sender<Job>,
    info: BackendInfo,
}

impl Backend for BackendProxy {
    fn info(&self) -> BackendInfo {
        self.info
    }
    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let items = items.to_vec();
        call(&self.tx, move |w| w.backend.forward(&items))
    }
    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let (items, g) = (items.to_vec(), fast_greedy.to_vec());
        call(&self.tx, move |w| w.backend.forward_step(&items, &g))
    }
    fn forward_step_sampled(
        &mut self,
        items: &[ForwardItem],
        fast_greedy: &[bool],
        sampling: &[Option<DeviceSampling>],
    ) -> Result<Vec<StepOutput>> {
        let (items, g, sp) = (items.to_vec(), fast_greedy.to_vec(), sampling.to_vec());
        call(&self.tx, move |w| w.backend.forward_step_sampled(&items, &g, &sp))
    }
    fn device_sampling(&self) -> bool {
        call(&self.tx, |w| w.backend.device_sampling())
    }
    fn mixed_batch(&self) -> bool {
        call(&self.tx, |w| w.backend.mixed_batch())
    }
    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let inputs = inputs.to_vec();
        call(&self.tx, move |w| w.backend.embed(&inputs))
    }
    fn propose_draft(&mut self, seq: SeqId, tokens: &[u32], max_draft: usize) -> Result<Vec<u32>> {
        let tokens = tokens.to_vec();
        call(&self.tx, move |w| w.backend.propose_draft(seq, &tokens, max_draft))
    }
    fn propose_draft_batch(&mut self, reqs: &[(SeqId, &[u32], usize)]) -> Result<Vec<Vec<u32>>> {
        let owned: Vec<(SeqId, Vec<u32>, usize)> =
            reqs.iter().map(|&(seq, toks, md)| (seq, toks.to_vec(), md)).collect();
        call(&self.tx, move |w| {
            let refs: Vec<(SeqId, &[u32], usize)> =
                owned.iter().map(|(seq, toks, md)| (*seq, toks.as_slice(), *md)).collect();
            w.backend.propose_draft_batch(&refs)
        })
    }
    fn verify_draft(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let (t, b) = (tokens.to_vec(), block_table.to_vec());
        call(&self.tx, move |w| w.backend.verify_draft(seq, start_pos, &t, &b))
    }
    fn verify_draft_greedy(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        tokens: &[u32],
        block_table: &[u32],
    ) -> Result<Vec<u32>> {
        let (t, b) = (tokens.to_vec(), block_table.to_vec());
        call(&self.tx, move |w| w.backend.verify_draft_greedy(seq, start_pos, &t, &b))
    }
    fn verify_batch(&mut self, items: &[ForwardItem], greedy: bool) -> Result<Vec<Vec<StepLogits>>> {
        let items = items.to_vec();
        call(&self.tx, move |w| w.backend.verify_batch(&items, greedy))
    }
    fn batched_verify(&self) -> bool {
        call(&self.tx, |w| w.backend.batched_verify())
    }
    fn spec_max_batch_hint(&self) -> Option<usize> {
        call(&self.tx, |w| w.backend.spec_max_batch_hint())
    }
    fn truncate_seq(&mut self, seq: SeqId, new_computed_len: usize) {
        let _ = self.tx.send(Job::Call(Box::new(move |w| w.backend.truncate_seq(seq, new_computed_len))));
    }
    fn encode_image(&mut self, width: usize, height: usize, rgb: &[u8]) -> Result<Option<(usize, Vec<f32>)>> {
        let rgb = rgb.to_vec();
        call(&self.tx, move |w| w.backend.encode_image(width, height, &rgb))
    }
    fn classify(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<(String, f32)>>> {
        let inputs = inputs.to_vec();
        call(&self.tx, move |w| w.backend.classify(&inputs))
    }
    fn transcribe_audio(
        &mut self,
        samples_16k: &[f32],
        translate_to_en: bool,
        language: Option<&str>,
    ) -> Result<String> {
        let (s, l) = (samples_16k.to_vec(), language.map(str::to_string));
        call(&self.tx, move |w| w.backend.transcribe_audio(&s, translate_to_en, l.as_deref()))
    }
    fn synthesize_speech(&mut self, text: &str, voice: &str, speed: f32) -> Result<(u32, Vec<f32>)> {
        let (t, v) = (text.to_string(), voice.to_string());
        call(&self.tx, move |w| w.backend.synthesize_speech(&t, &v, speed))
    }
    fn generate_music(&mut self, prompt: &str, duration_secs: f32, bpm: f32) -> Result<(u32, Vec<f32>)> {
        let p = prompt.to_string();
        call(&self.tx, move |w| w.backend.generate_music(&p, duration_secs, bpm))
    }
    fn generate_video(&mut self, prompt: &str, width: u32, height: u32, fps: u32, num_frames: u32) -> Result<Vec<u8>> {
        let p = prompt.to_string();
        call(&self.tx, move |w| w.backend.generate_video(&p, width, height, fps, num_frames))
    }
    fn set_seq_loops(&mut self, seq: SeqId, loops: u32) {
        // Queued ahead of the sequence's first step job on the same channel, so it lands before the forward.
        let _ = self.tx.send(Job::Call(Box::new(move |w| w.backend.set_seq_loops(seq, loops))));
    }
    fn release(&mut self, seq: SeqId) {
        let _ = self.tx.send(Job::Call(Box::new(move |w| {
            w.backend.release(seq);
            w.forget(seq);
        })));
    }
}
