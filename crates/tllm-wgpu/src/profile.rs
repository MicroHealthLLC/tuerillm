//! Lightweight per-step profiler for desktop mode (`TLLM_WGPU_PROFILE=1`).
//!
//! Prints one line per forward call (one decoded token when `tokens=1`) splitting the wall time into
//! GPU command submission, blocking GPU waits (which include the final logits/sample readback), host turns
//! (split-MoE segment readbacks plus routing/arena work; always 0 on the file-view path), CPU expert
//! compute (inside the host turn), and everything else (encoding, host sampling). Counters are process-wide atomics: decode is
//! single-threaded, and the profiler is off (one cached env lookup) unless asked for.

//!
//! `TLLM_WGPU_PROFILE=kernels` additionally times every GPU dispatch with timestamp queries ([`GpuTimer`]) and prints
//! a compact per-kernel table (by group, then the top kernels) every `TLLM_WGPU_PROFILE_EVERY` forward calls.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// `TLLM_WGPU_PROFILE` is set and not `0`.
pub(crate) fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("TLLM_WGPU_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// `TLLM_WGPU_PROFILE=kernels` (or `2`): additionally time every GPU dispatch with timestamp queries (each dispatch
/// then runs in its own compute pass, so the totals include pass boundaries).
pub(crate) fn kernels_enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| {
        std::env::var("TLLM_WGPU_PROFILE").is_ok_and(|v| matches!(v.trim(), "kernels" | "kernel" | "2" | "gpu"))
    })
}

/// Per-kernel GPU time accumulated since the last table: `name -> (dispatches, ns)`.
#[derive(Default)]
struct KernelWindow {
    kernels: HashMap<String, (u64, u64)>,
    calls: u64,
    tokens: u64,
    wall_ms: f64,
    wait_ms: f64,
}

static WINDOW: Mutex<Option<KernelWindow>> = Mutex::new(None);
static LAST_KERNELS: Mutex<Option<serde_json::Value>> = Mutex::new(None);

fn add_kernel_times(times: &[(String, u64)]) {
    let mut g = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = g.get_or_insert_with(Default::default);
    for (n, ns) in times {
        let e = w.kernels.entry(n.clone()).or_default();
        e.0 += 1;
        e.1 += ns;
    }
}

fn every() -> u64 {
    static E: OnceLock<u64> = OnceLock::new();
    *E.get_or_init(|| {
        std::env::var("TLLM_WGPU_PROFILE_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(8)
    })
}

fn window_to_json(w: &KernelWindow) -> serde_json::Value {
    let toks = w.tokens.max(1) as f64;
    let total_ns: u64 = w.kernels.values().map(|v| v.1).sum();
    let total_n: u64 = w.kernels.values().map(|v| v.0).sum();
    let mut groups: HashMap<&str, (u64, u64)> = HashMap::new();
    for (n, v) in &w.kernels {
        let g = groups.entry(n.split('/').next().unwrap_or(n)).or_default();
        g.0 += v.0;
        g.1 += v.1;
    }
    let mut gv: Vec<_> = groups.into_iter().collect();
    gv.sort_by_key(|g| std::cmp::Reverse(g.1 .1));
    let pct = |ns: u64| 100.0 * ns as f64 / total_ns.max(1) as f64;
    let groups_json: Vec<serde_json::Value> = gv
        .iter()
        .map(|(g, (n, ns))| {
            serde_json::json!({
                "group": g,
                "ms_per_tok": *ns as f64 / 1e6 / toks,
                "dispatches_per_tok": *n as f64 / toks,
                "pct": pct(*ns),
            })
        })
        .collect();
    let mut kv: Vec<_> = w.kernels.iter().collect();
    kv.sort_by_key(|k| std::cmp::Reverse(k.1 .1));
    let top_json: Vec<serde_json::Value> = kv
        .into_iter()
        .take(15)
        .map(|(n, (cnt, ns))| {
            serde_json::json!({
                "kernel": n,
                "dispatches_per_tok": *cnt as f64 / toks,
                "ms_per_tok": *ns as f64 / 1e6 / toks,
                "pct": pct(*ns),
                "avg_us": *ns as f64 / 1e3 / (*cnt).max(1) as f64,
            })
        })
        .collect();
    serde_json::json!({
        "calls": w.calls,
        "tokens": w.tokens,
        "wall_ms_per_tok": w.wall_ms / toks,
        "tok_s": toks * 1e3 / w.wall_ms.max(1e-6),
        "gpu_wait_ms_per_tok": w.wait_ms / toks,
        "kernel_sum_ms_per_tok": total_ns as f64 / 1e6 / toks,
        "dispatches_per_tok": total_n as f64 / toks,
        "groups": groups_json,
        "top_kernels": top_json,
    })
}

/// Latest per-kernel timing snapshot (`null` when `TLLM_WGPU_PROFILE=kernels` is off or no step ran).
pub(crate) fn kernels_json() -> serde_json::Value {
    if !kernels_enabled() {
        return serde_json::Value::Null;
    }
    if let Some(j) = LAST_KERNELS.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return j;
    }
    let g = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().filter(|w| w.calls > 0).map(window_to_json).unwrap_or(serde_json::Value::Null)
}

fn flush_window(w: KernelWindow) {
    let j = window_to_json(&w);
    *LAST_KERNELS.lock().unwrap_or_else(|e| e.into_inner()) = Some(j);
    let toks = w.tokens.max(1) as f64;
    let total_ns: u64 = w.kernels.values().map(|v| v.1).sum();
    let total_n: u64 = w.kernels.values().map(|v| v.0).sum();
    let mut groups: HashMap<&str, (u64, u64)> = HashMap::new();
    for (n, v) in &w.kernels {
        let g = groups.entry(n.split('/').next().unwrap_or(n)).or_default();
        g.0 += v.0;
        g.1 += v.1;
    }
    let mut gv: Vec<_> = groups.into_iter().collect();
    gv.sort_by_key(|g| std::cmp::Reverse(g.1 .1));
    let pct = |ns: u64| 100.0 * ns as f64 / total_ns.max(1) as f64;
    let gs: Vec<String> = gv
        .iter()
        .map(|(g, (n, ns))| format!("{g} {:.1}ms/{:.0}x {:.0}%", *ns as f64 / 1e6 / toks, *n as f64 / toks, pct(*ns)))
        .collect();
    eprintln!(
        "tllm-kernels calls={} tokens={} wall={:.1}ms/tok ({:.1} tok/s, kernel-timed passes) gpu_wait={:.1}ms/tok | per-token \
         kernel sum={:.2}ms dispatches={:.0} | {}",
        w.calls,
        w.tokens,
        w.wall_ms / toks,
        toks * 1e3 / w.wall_ms.max(1e-6),
        w.wait_ms / toks,
        total_ns as f64 / 1e6 / toks,
        total_n as f64 / toks,
        gs.join(" | ")
    );
    let mut kv: Vec<_> = w.kernels.iter().collect();
    kv.sort_by_key(|k| std::cmp::Reverse(k.1 .1));
    for (n, (cnt, ns)) in
        kv.into_iter().take(std::env::var("TLLM_WGPU_PROFILE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(12))
    {
        eprintln!(
            "  {n:<28} {:>6.0}x/tok {:>8.3}ms/tok {:>5.1}%  avg {:>7.1}us",
            *cnt as f64 / toks,
            *ns as f64 / 1e6 / toks,
            pct(*ns),
            *ns as f64 / 1e3 / (*cnt).max(1) as f64
        );
    }
}

/// Per-dispatch GPU timer for one forward call: every dispatch gets its own compute pass whose begin/end
/// timestamps land in a query set (`Features::TIMESTAMP_QUERY`; Apple GPUs only sample at pass boundaries, so
/// this works where in-pass timestamps do not). Pipelines are named by address through `names` (`group/kernel`).
pub(crate) struct GpuTimer {
    sets: Vec<wgpu::QuerySet>,
    names: HashMap<usize, String>,
    labels: Vec<String>,
    period_ns: f32,
}

const QUERIES_PER_SET: u32 = 4096;

impl GpuTimer {
    /// `None` unless kernel profiling is on and the device has `TIMESTAMP_QUERY`.
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, names: HashMap<usize, String>) -> Option<Self> {
        (kernels_enabled() && device.features().contains(wgpu::Features::TIMESTAMP_QUERY)).then(|| Self {
            sets: Vec::new(),
            names,
            labels: Vec::new(),
            period_ns: queue.get_timestamp_period(),
        })
    }

    /// Reserve the next query pair for a dispatch of `pipeline`; returns `(set index, first query)`.
    pub(crate) fn next(&mut self, device: &wgpu::Device, pipeline: &wgpu::ComputePipeline) -> (usize, u32) {
        let i = self.labels.len() as u32;
        let (set, slot) = ((i / (QUERIES_PER_SET / 2)) as usize, (i % (QUERIES_PER_SET / 2)) * 2);
        while self.sets.len() <= set {
            self.sets.push(device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("tllm-profile"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES_PER_SET,
            }));
        }
        let addr = pipeline as *const wgpu::ComputePipeline as usize;
        self.labels.push(self.names.get(&addr).cloned().unwrap_or_else(|| "other/unnamed".to_owned()));
        (set, slot)
    }

    pub(crate) fn set(&self, i: usize) -> &wgpu::QuerySet {
        &self.sets[i]
    }

    /// Record the resolve + copy to a mappable buffer (call before `finish` of the command encoder).
    pub(crate) fn resolve(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder) -> Option<wgpu::Buffer> {
        if self.labels.is_empty() {
            return None;
        }
        let bytes = self.sets.len() as u64 * QUERIES_PER_SET as u64 * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tllm-profile-resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tllm-profile-read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (i, qs) in self.sets.iter().enumerate() {
            let used = (self.labels.len() as u32 * 2).saturating_sub(i as u32 * QUERIES_PER_SET).min(QUERIES_PER_SET);
            if used > 0 {
                enc.resolve_query_set(qs, 0..used, &resolve, i as u64 * QUERIES_PER_SET as u64 * 8);
            }
        }
        enc.copy_buffer_to_buffer(&resolve, 0, &out, 0, bytes);
        Some(out)
    }

    /// Map the resolved buffer (the queue has been submitted) and fold the times into the window.
    pub(crate) fn collect(self, device: &wgpu::Device, buf: &wgpu::Buffer) {
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if !matches!(rx.recv(), Ok(Ok(()))) {
            return;
        }
        let ticks: Vec<u64> = bytemuck::cast_slice(&buf.slice(..).get_mapped_range()).to_vec();
        buf.unmap();
        let half = QUERIES_PER_SET as usize / 2;
        let times: Vec<(String, u64)> = self
            .labels
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let base = (i / half) * QUERIES_PER_SET as usize + (i % half) * 2;
                let dt = ticks[base + 1].saturating_sub(ticks[base]);
                (l.clone(), (dt as f64 * self.period_ns as f64) as u64)
            })
            .collect();
        add_kernel_times(&times);
    }
}

static SUBMIT_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static HOST_NS: AtomicU64 = AtomicU64::new(0);
static CPU_NS: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static POLLS: AtomicU64 = AtomicU64::new(0);
static HOST_TURNS: AtomicU64 = AtomicU64::new(0);
static RECORD_NS: AtomicU64 = AtomicU64::new(0);
static BOOK_NS: AtomicU64 = AtomicU64::new(0);
static STEPS: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);

// Always-on lightweight step counters (for `/diag` and `/v1/tuerillm/status` with zero GPU overhead).
static DEC_STEPS: AtomicU64 = AtomicU64::new(0);
static DEC_WALL_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_WALL_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_SUBMITS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_POLLS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_SUBMIT_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_HOST_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_CPU_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_RECORD_NS: AtomicU64 = AtomicU64::new(0);
static DEC_LAST_BOOK_NS: AtomicU64 = AtomicU64::new(0);
static PF_STEPS: AtomicU64 = AtomicU64::new(0);
static PF_TOKENS: AtomicU64 = AtomicU64::new(0);
static PF_WALL_NS: AtomicU64 = AtomicU64::new(0);
static PF_LAST_TOKENS: AtomicU64 = AtomicU64::new(0);
static PF_LAST_WALL_NS: AtomicU64 = AtomicU64::new(0);

/// Always-on step timing summary for `/v1/tuerillm/status` and TUI `/diag`.
pub(crate) fn step_stats_json() -> serde_json::Value {
    let dec_steps = DEC_STEPS.load(Ordering::Relaxed);
    let dec_wall_ns = DEC_WALL_NS.load(Ordering::Relaxed);
    let pf_steps = PF_STEPS.load(Ordering::Relaxed);
    let pf_toks = PF_TOKENS.load(Ordering::Relaxed);
    let pf_wall_ns = PF_WALL_NS.load(Ordering::Relaxed);
    let pf_last_toks = PF_LAST_TOKENS.load(Ordering::Relaxed);
    let pf_last_ns = PF_LAST_WALL_NS.load(Ordering::Relaxed);
    let avg_dec_ms = if dec_steps > 0 { dec_wall_ns as f64 / 1e6 / dec_steps as f64 } else { 0.0 };
    let last_dec_ms = DEC_LAST_WALL_NS.load(Ordering::Relaxed) as f64 / 1e6;
    serde_json::json!({
        "profile_env": if kernels_enabled() { "kernels" } else if enabled() { "1" } else { "off" },
        "decode_steps": dec_steps,
        "decode_avg_ms": avg_dec_ms,
        "decode_avg_tok_s": if avg_dec_ms > 0.0 { 1e3 / avg_dec_ms } else { 0.0 },
        "decode_last_ms": last_dec_ms,
        "decode_last_dispatches": DEC_LAST_DISPATCHES.load(Ordering::Relaxed),
        "decode_last_submits": DEC_LAST_SUBMITS.load(Ordering::Relaxed),
        "decode_last_polls": DEC_LAST_POLLS.load(Ordering::Relaxed),
        "decode_last_submit_ms": DEC_LAST_SUBMIT_NS.load(Ordering::Relaxed) as f64 / 1e6,
        "decode_last_gpu_wait_ms": DEC_LAST_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6,
        "decode_last_host_turn_ms": DEC_LAST_HOST_NS.load(Ordering::Relaxed) as f64 / 1e6,
        "decode_last_cpu_experts_ms": DEC_LAST_CPU_NS.load(Ordering::Relaxed) as f64 / 1e6,
        "decode_last_record_ms": DEC_LAST_RECORD_NS.load(Ordering::Relaxed) as f64 / 1e6,
        "decode_last_bookkeep_ms": DEC_LAST_BOOK_NS.load(Ordering::Relaxed) as f64 / 1e6,
        "prefill_steps": pf_steps,
        "prefill_tokens": pf_toks,
        "prefill_avg_tok_s": if pf_wall_ns > 0 { pf_toks as f64 * 1e9 / pf_wall_ns as f64 } else { 0.0 },
        "prefill_last_tokens": pf_last_toks,
        "prefill_last_ms": pf_last_ns as f64 / 1e6,
        "prefill_last_tok_s": if pf_last_ns > 0 { pf_last_toks as f64 * 1e9 / pf_last_ns as f64 } else { 0.0 },
    })
}

/// Count `n` recorded dispatches (always-on relaxed atomic add for `/diag`).
pub(crate) fn note_dispatches(n: usize) {
    DISPATCHES.fetch_add(n as u64, Ordering::Relaxed);
}

fn add(c: &AtomicU64, t0: Instant) {
    c.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// `queue.submit` of one command buffer, timed.
pub(crate) fn submit(queue: &wgpu::Queue, cb: wgpu::CommandBuffer) {
    let t0 = Instant::now();
    queue.submit(Some(cb));
    add(&SUBMIT_NS, t0);
    SUBMITS.fetch_add(1, Ordering::Relaxed);
}

/// Blocking `device.poll(Wait)`, timed.
pub(crate) fn wait(device: &wgpu::Device) {
    let t0 = Instant::now();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    add(&WAIT_NS, t0);
    POLLS.fetch_add(1, Ordering::Relaxed);
}

/// Which bucket a [`scope`] feeds.
#[derive(Clone, Copy)]
pub(crate) enum Bucket {
    /// A split-MoE host turn (segment readback, routing, arena upkeep).
    HostTurn,
    /// CPU computing routed experts.
    CpuExperts,
    /// Encoding the GPU graph on the host (bind groups, parameter uploads); excludes submits, waits and host
    /// turns that happen while recording.
    Record,
    /// Host-side bookkeeping around a GPU graph step (KV mirror sync, embedding lookup, cache commits).
    Bookkeep,
}

pub(crate) struct Scope(Option<(Bucket, Instant, u64)>);

/// Submit + wait + host-turn nanoseconds so far (what a [`Bucket::Record`] scope must not count twice).
fn blocking_ns() -> u64 {
    SUBMIT_NS.load(Ordering::Relaxed) + WAIT_NS.load(Ordering::Relaxed) + HOST_NS.load(Ordering::Relaxed)
}

/// Time everything until the returned guard drops.
pub(crate) fn scope(b: Bucket) -> Scope {
    let base = if matches!(b, Bucket::Record) { blocking_ns() } else { 0 };
    Scope(Some((b, Instant::now(), base)))
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((b, t0, base)) = self.0.take() {
            match b {
                Bucket::HostTurn => {
                    add(&HOST_NS, t0);
                    HOST_TURNS.fetch_add(1, Ordering::Relaxed);
                }
                Bucket::CpuExperts => add(&CPU_NS, t0),
                Bucket::Bookkeep => add(&BOOK_NS, t0),
                Bucket::Record => {
                    let inner = blocking_ns().saturating_sub(base);
                    RECORD_NS.fetch_add((t0.elapsed().as_nanos() as u64).saturating_sub(inner), Ordering::Relaxed);
                }
            }
        }
    }
}

/// One forward call; prints its line when dropped.
pub(crate) struct Step {
    t0: Instant,
    tokens: usize,
    label: &'static str,
    base: [u64; 10],
}

fn snapshot() -> [u64; 10] {
    [&SUBMIT_NS, &WAIT_NS, &HOST_NS, &CPU_NS, &SUBMITS, &POLLS, &HOST_TURNS, &DISPATCHES, &RECORD_NS, &BOOK_NS]
        .map(|c| c.load(Ordering::Relaxed))
}

/// Start timing a forward call of `tokens` tokens (lightweight atomics always on; stderr only
/// when `TLLM_WGPU_PROFILE` is set).
pub(crate) fn step(label: &'static str, tokens: usize) -> Option<Step> {
    Some(Step { t0: Instant::now(), tokens, label, base: snapshot() })
}

impl Drop for Step {
    fn drop(&mut self) {
        let elapsed_ns = self.t0.elapsed().as_nanos() as u64;
        let wall = elapsed_ns as f64 / 1e6;
        let now = snapshot();
        let d = |i: usize| now[i].saturating_sub(self.base[i]);
        let ms = |i: usize| d(i) as f64 / 1e6;
        if self.tokens == 1 {
            DEC_STEPS.fetch_add(1, Ordering::Relaxed);
            DEC_WALL_NS.fetch_add(elapsed_ns, Ordering::Relaxed);
            DEC_LAST_WALL_NS.store(elapsed_ns, Ordering::Relaxed);
            DEC_LAST_DISPATCHES.store(d(7), Ordering::Relaxed);
            DEC_LAST_SUBMITS.store(d(4), Ordering::Relaxed);
            DEC_LAST_POLLS.store(d(5), Ordering::Relaxed);
            DEC_LAST_SUBMIT_NS.store(d(0), Ordering::Relaxed);
            DEC_LAST_WAIT_NS.store(d(1), Ordering::Relaxed);
            DEC_LAST_HOST_NS.store(d(2), Ordering::Relaxed);
            DEC_LAST_CPU_NS.store(d(3), Ordering::Relaxed);
            DEC_LAST_RECORD_NS.store(d(8), Ordering::Relaxed);
            DEC_LAST_BOOK_NS.store(d(9), Ordering::Relaxed);
        } else if self.tokens > 1 {
            PF_STEPS.fetch_add(1, Ordering::Relaxed);
            PF_TOKENS.fetch_add(self.tokens as u64, Ordering::Relaxed);
            PF_WALL_NS.fetch_add(elapsed_ns, Ordering::Relaxed);
            PF_LAST_TOKENS.store(self.tokens as u64, Ordering::Relaxed);
            PF_LAST_WALL_NS.store(elapsed_ns, Ordering::Relaxed);
        }
        if !enabled() {
            return;
        }
        let other = (wall - ms(0) - ms(1) - ms(2) - ms(8) - ms(9)).max(0.0);
        let n = STEPS.fetch_add(1, Ordering::Relaxed);
        if kernels_enabled() {
            // Kernel mode prints one table per window instead of a line per call.
            let mut g = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            let w = g.get_or_insert_with(Default::default);
            w.calls += 1;
            w.tokens += self.tokens as u64;
            w.wall_ms += wall;
            w.wait_ms += ms(1);
            if w.calls >= every() {
                let w = g.take().unwrap_or_default();
                drop(g);
                flush_window(w);
            }
            return;
        }
        eprintln!(
            "tllm-profile #{n} {} tokens={} wall={wall:.2}ms ({:.1} tok/s) dispatches={} gpu_submit={:.2}ms/{} \
             gpu_wait={:.2}ms/{} polls host_turns={:.2}ms/{} cpu_experts={:.2}ms record={:.2}ms bookkeep={:.2}ms \
             other={other:.2}ms",
            self.label,
            self.tokens,
            self.tokens as f64 * 1e3 / wall.max(1e-6),
            d(7),
            ms(0),
            d(4),
            ms(1),
            d(5),
            ms(2),
            d(6),
            ms(3),
            ms(8),
            ms(9),
        );
    }
}
