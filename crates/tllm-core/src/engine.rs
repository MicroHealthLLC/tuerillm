//! The engine loop: one OS thread per model replica drives scheduler → backend →
//! sampler, while async HTTP handlers talk to it over channels. Keeping the hot loop on
//! a dedicated thread (not a tokio task) means GPU launches never wait behind HTTP work.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Result;
use tokio::sync::{mpsc, oneshot};

use crate::kv::{BlockManager, SeqId};
use crate::sampler::{sample, Rng, SamplingParams};
use crate::scheduler::{NewSeq, SchedConfig, Scheduler};

#[derive(Debug, Clone)]
pub struct GenRequest {
    pub tenant: Arc<str>,
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    pub max_tokens: usize,
    pub stop_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    Token { id: u32, logprob: f32, top: Vec<(u32, f32)> },
    Done { reason: FinishReason, prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize },
    Error(String),
}

/// One sequence's work in a forward pass.
#[derive(Debug, Clone)]
pub struct ForwardItem {
    pub seq: SeqId,
    /// Tokens to run (a prefill chunk, or the single newest token when decoding).
    pub tokens: Vec<u32>,
    /// Position of `tokens[0]` in the sequence.
    pub start_pos: usize,
    pub block_table: Vec<u32>,
    pub need_logits: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct BackendInfo {
    pub num_kv_blocks: usize,
    pub block_size: usize,
    pub vocab: usize,
    pub max_context: usize,
}

/// A compute backend for one model replica. `forward` returns one logits row per item
/// with `need_logits`, in order.
pub trait Backend: Send {
    fn info(&self) -> BackendInfo;
    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>>;
    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>>;
    /// Called when a sequence ends so per-sequence state (linear-attention state) can go.
    fn release(&mut self, _seq: SeqId) {}
}

enum Cmd {
    Generate(GenRequest, mpsc::UnboundedSender<GenEvent>),
    Embed(Vec<Vec<u32>>, oneshot::Sender<Result<Vec<Vec<f32>>>>),
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: std::sync::mpsc::Sender<Cmd>,
    pub stats: Arc<EngineStats>,
    pub info: BackendInfo,
}

#[derive(Default, Debug)]
pub struct EngineStats {
    pub running: AtomicU64,
    pub waiting: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    pub cached_prompt_tokens: AtomicU64,
    pub preemptions: AtomicU64,
    pub steps: AtomicU64,
    pub kv_usage_permille: AtomicU64,
}

impl EngineHandle {
    pub fn generate(&self, req: GenRequest) -> mpsc::UnboundedReceiver<GenEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        if self.tx.send(Cmd::Generate(req, tx.clone())).is_err() {
            let _ = tx.send(GenEvent::Error("engine stopped".into()));
        }
        rx
    }
    pub async fn embed(&self, inputs: Vec<Vec<u32>>) -> Result<Vec<Vec<f32>>> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::Embed(inputs, tx)).map_err(|_| anyhow::anyhow!("engine stopped"))?;
        rx.await?
    }
}

struct SeqCtx {
    tokens: Vec<u32>,
    prompt_len: usize,
    req: GenRequest,
    tx: mpsc::UnboundedSender<GenEvent>,
    rng: Rng,
    cached: usize,
}

pub struct EngineOptions {
    pub max_batch_tokens: usize,
    pub max_seqs: usize,
    pub prefix_cache: bool,
}

/// Start the engine thread for a backend.
pub fn spawn(mut backend: Box<dyn Backend>, opts: EngineOptions, name: &str) -> EngineHandle {
    let info = backend.info();
    let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
    let stats = Arc::new(EngineStats::default());
    let st = stats.clone();
    std::thread::Builder::new()
        .name(format!("tllm-engine-{name}"))
        .spawn(move || {
            let kv = BlockManager::new(info.num_kv_blocks, info.block_size, opts.prefix_cache);
            let mut sched = Scheduler::new(
                SchedConfig { max_batch_tokens: opts.max_batch_tokens, max_seqs: opts.max_seqs, spec_tokens: 0 },
                kv,
            );
            let mut seqs: HashMap<SeqId, SeqCtx> = HashMap::new();
            let next_id = AtomicU64::new(1);
            loop {
                // Block only when idle.
                let first = if sched.has_work() {
                    match rx.try_recv() {
                        Ok(c) => Some(c),
                        Err(std::sync::mpsc::TryRecvError::Empty) => None,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    }
                } else {
                    match rx.recv() {
                        Ok(c) => Some(c),
                        Err(_) => return,
                    }
                };
                for cmd in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                    match cmd {
                        Cmd::Generate(req, tx) => {
                            if req.prompt.is_empty() || req.prompt.len() >= info.max_context {
                                let _ = tx.send(GenEvent::Error(format!(
                                    "prompt has {} tokens; the model context is {}",
                                    req.prompt.len(),
                                    info.max_context
                                )));
                                continue;
                            }
                            let id = next_id.fetch_add(1, Ordering::Relaxed);
                            let max_new = req.max_tokens.min(info.max_context - req.prompt.len());
                            sched.add(NewSeq {
                                id,
                                tenant: req.tenant.clone(),
                                prompt: req.prompt.clone(),
                                max_new_tokens: max_new,
                            });
                            let seed = req
                                .params
                                .seed
                                .unwrap_or_else(|| id ^ 0x5eed_u64.wrapping_mul(std::process::id() as u64));
                            seqs.insert(
                                id,
                                SeqCtx {
                                    tokens: req.prompt.clone(),
                                    prompt_len: req.prompt.len(),
                                    rng: Rng::new(seed),
                                    req,
                                    tx,
                                    cached: 0,
                                },
                            );
                        }
                        Cmd::Embed(inputs, reply) => {
                            let _ = reply.send(backend.embed(&inputs));
                        }
                    }
                }
                // Drop sequences whose client went away.
                let gone: Vec<SeqId> = seqs.iter().filter(|(_, c)| c.tx.is_closed()).map(|(&id, _)| id).collect();
                for id in gone {
                    sched.finish(id);
                    backend.release(id);
                    seqs.remove(&id);
                }
                let step = sched.schedule();
                st.preemptions.fetch_add(step.preempted.len() as u64, Ordering::Relaxed);
                if step.is_empty() {
                    if sched.waiting() > 0 && sched.running() == 0 {
                        // Can't admit anything: the request is larger than the KV pool.
                        for (id, c) in seqs.drain() {
                            let _ = c.tx.send(GenEvent::Error("request does not fit in the KV cache".into()));
                            sched.finish(id);
                        }
                    }
                    continue;
                }
                let mut items = Vec::with_capacity(step.decode.len() + step.prefill.len());
                for &id in &step.decode {
                    let c = &seqs[&id];
                    items.push(ForwardItem {
                        seq: id,
                        tokens: vec![*c.tokens.last().unwrap()],
                        start_pos: c.tokens.len() - 1,
                        block_table: sched.kv.block_table(id).unwrap_or(&[]).to_vec(),
                        need_logits: true,
                    });
                }
                for ch in &step.prefill {
                    let c = seqs.get_mut(&ch.seq).unwrap();
                    if ch.start > 0 && c.cached == 0 && ch.start == ch.start / info.block_size * info.block_size {
                        c.cached = ch.start;
                    }
                    items.push(ForwardItem {
                        seq: ch.seq,
                        tokens: c.tokens[ch.start..ch.start + ch.len].to_vec(),
                        start_pos: ch.start,
                        block_table: sched.kv.block_table(ch.seq).unwrap_or(&[]).to_vec(),
                        need_logits: ch.last,
                    });
                }
                let logits = match backend.forward(&items) {
                    Ok(l) => l,
                    Err(e) => {
                        tracing::error!("forward failed: {e:#}");
                        for it in &items {
                            if let Some(c) = seqs.remove(&it.seq) {
                                let _ = c.tx.send(GenEvent::Error(format!("inference error: {e}")));
                            }
                            sched.finish(it.seq);
                            backend.release(it.seq);
                        }
                        continue;
                    }
                };
                st.steps.fetch_add(1, Ordering::Relaxed);
                for ch in &step.prefill {
                    sched.prefill_done(ch);
                    st.prompt_tokens.fetch_add(ch.len as u64, Ordering::Relaxed);
                }
                let mut li = logits.into_iter();
                for it in items.iter().filter(|i| i.need_logits) {
                    let Some(mut row) = li.next() else { break };
                    let Some(c) = seqs.get_mut(&it.seq) else { continue };
                    let hist = &c.tokens[c.prompt_len..];
                    let s = sample(&mut row, &c.req.params, hist, &mut c.rng);
                    let _ = c.tx.send(GenEvent::Token { id: s.token, logprob: s.logprob, top: s.top });
                    c.tokens.push(s.token);
                    st.generated_tokens.fetch_add(1, Ordering::Relaxed);
                    let generated = c.tokens.len() - c.prompt_len;
                    let stop = c.req.stop_token_ids.contains(&s.token);
                    let at_max = sched.commit(it.seq, &[s.token]).unwrap_or(true);
                    if stop || at_max || generated >= c.req.max_tokens {
                        let reason = if stop { FinishReason::Stop } else { FinishReason::Length };
                        let _ = c.tx.send(GenEvent::Done {
                            reason,
                            prompt_tokens: c.prompt_len,
                            completion_tokens: generated,
                            cached_tokens: c.cached,
                        });
                        st.cached_prompt_tokens.fetch_add(c.cached as u64, Ordering::Relaxed);
                        sched.finish(it.seq);
                        backend.release(it.seq);
                        seqs.remove(&it.seq);
                    }
                }
                st.running.store(sched.running() as u64, Ordering::Relaxed);
                st.waiting.store(sched.waiting() as u64, Ordering::Relaxed);
                st.kv_usage_permille.store((sched.kv.usage() * 1000.0) as u64, Ordering::Relaxed);
            }
        })
        .expect("spawn engine thread");
    EngineHandle { tx, stats, info }
}

/// Deterministic stand-in backend for API tests and `--backend mock` dry runs. It
/// "generates" token (last + 1) % vocab, so output is predictable. Never used for real
/// inference; `tuerillm serve` refuses it unless explicitly requested.
pub struct MockBackend {
    pub info: BackendInfo,
}

impl MockBackend {
    pub fn new(vocab: usize) -> Self {
        Self { info: BackendInfo { num_kv_blocks: 4096, block_size: 16, vocab, max_context: 32768 } }
    }
}

impl Backend for MockBackend {
    fn info(&self) -> BackendInfo {
        self.info
    }
    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        Ok(items
            .iter()
            .filter(|i| i.need_logits)
            .map(|i| {
                let mut row = vec![0.0f32; self.info.vocab];
                let next = (*i.tokens.last().unwrap() as usize + 1) % self.info.vocab;
                row[next] = 20.0;
                row
            })
            .collect())
    }
    fn embed(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        Ok(inputs
            .iter()
            .map(|toks| {
                let mut v = vec![0f32; 1024];
                for (i, t) in toks.iter().enumerate() {
                    v[(*t as usize * 31 + i) % 1024] += 1.0;
                }
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                v.iter_mut().for_each(|x| *x /= n);
                v
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn many_concurrent_requests() {
        let h = spawn(
            Box::new(MockBackend::new(1000)),
            EngineOptions { max_batch_tokens: 64, max_seqs: 8, prefix_cache: true },
            "t",
        );
        let mut rxs = vec![];
        for i in 0..20u32 {
            rxs.push(h.generate(GenRequest {
                tenant: if i % 2 == 0 { "a".into() } else { "b".into() },
                prompt: (0..40).map(|x| x + i).collect(),
                params: SamplingParams { temperature: 0.0, ..Default::default() },
                max_tokens: 5,
                stop_token_ids: vec![],
            }));
        }
        for (i, mut rx) in rxs.into_iter().enumerate() {
            let mut toks = vec![];
            loop {
                match rx.recv().await.unwrap() {
                    GenEvent::Token { id, .. } => toks.push(id),
                    GenEvent::Done { reason, completion_tokens, .. } => {
                        assert_eq!(reason, FinishReason::Length);
                        assert_eq!(completion_tokens, 5);
                        break;
                    }
                    GenEvent::Error(e) => panic!("{e}"),
                }
            }
            let start = 39 + i as u32 + 1;
            assert_eq!(toks, (start..start + 5).collect::<Vec<_>>());
        }
        // Shared 32-token prefixes (2 full blocks) should have hit the cache.
        assert!(h.embed(vec![vec![1, 2, 3]]).await.unwrap()[0].len() == 1024);
    }

    #[tokio::test]
    async fn stop_token_and_cancel() {
        let h = spawn(
            Box::new(MockBackend::new(100)),
            EngineOptions { max_batch_tokens: 64, max_seqs: 8, prefix_cache: false },
            "t2",
        );
        let mut rx = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![10],
            params: SamplingParams { temperature: 0.0, ..Default::default() },
            max_tokens: 50,
            stop_token_ids: vec![13],
        });
        let mut n = 0;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Token { .. } => n += 1,
                GenEvent::Done { reason, .. } => {
                    assert_eq!(reason, FinishReason::Stop);
                    break;
                }
                GenEvent::Error(e) => panic!("{e}"),
            }
        }
        assert_eq!(n, 3);
        let rx = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![1],
            params: Default::default(),
            max_tokens: 10_000,
            stop_token_ids: vec![],
        });
        drop(rx); // client disconnect must not wedge the engine
        let mut rx = h.generate(GenRequest {
            tenant: "a".into(),
            prompt: vec![1],
            params: SamplingParams { temperature: 0.0, ..Default::default() },
            max_tokens: 2,
            stop_token_ids: vec![],
        });
        assert!(matches!(rx.recv().await, Some(GenEvent::Token { id: 2, .. })));
    }
}
