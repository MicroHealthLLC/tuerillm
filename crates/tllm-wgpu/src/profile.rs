//! Lightweight per-step profiler for desktop mode (`TLLM_WGPU_PROFILE=1`).
//!
//! Prints one line per forward call (one decoded token when `tokens=1`) splitting the wall time into
//! GPU command submission, blocking GPU waits (which include the final logits/sample readback), host turns
//! (split-MoE segment readbacks plus routing/arena work; always 0 on the file-view path), CPU expert
//! compute (inside the host turn), and everything else (encoding, host sampling). Counters are process-wide atomics: decode is
//! single-threaded, and the profiler is off (one cached env lookup) unless asked for.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// `TLLM_WGPU_PROFILE` is set and not `0`.
pub(crate) fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("TLLM_WGPU_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

static SUBMIT_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static HOST_NS: AtomicU64 = AtomicU64::new(0);
static CPU_NS: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static POLLS: AtomicU64 = AtomicU64::new(0);
static HOST_TURNS: AtomicU64 = AtomicU64::new(0);
static STEPS: AtomicU64 = AtomicU64::new(0);

fn add(c: &AtomicU64, t0: Instant) {
    c.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// `queue.submit` of one command buffer, timed.
pub(crate) fn submit(queue: &wgpu::Queue, cb: wgpu::CommandBuffer) {
    if !enabled() {
        queue.submit(Some(cb));
        return;
    }
    let t0 = Instant::now();
    queue.submit(Some(cb));
    add(&SUBMIT_NS, t0);
    SUBMITS.fetch_add(1, Ordering::Relaxed);
}

/// Blocking `device.poll(Wait)`, timed.
pub(crate) fn wait(device: &wgpu::Device) {
    if !enabled() {
        device.poll(wgpu::Maintain::Wait);
        return;
    }
    let t0 = Instant::now();
    device.poll(wgpu::Maintain::Wait);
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
}

pub(crate) struct Scope(Option<(Bucket, Instant)>);

/// Time everything until the returned guard drops.
pub(crate) fn scope(b: Bucket) -> Scope {
    Scope(enabled().then(|| (b, Instant::now())))
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((b, t0)) = self.0.take() {
            match b {
                Bucket::HostTurn => {
                    add(&HOST_NS, t0);
                    HOST_TURNS.fetch_add(1, Ordering::Relaxed);
                }
                Bucket::CpuExperts => add(&CPU_NS, t0),
            }
        }
    }
}

/// One forward call; prints its line when dropped.
pub(crate) struct Step {
    t0: Instant,
    tokens: usize,
    label: &'static str,
    base: [u64; 7],
}

fn snapshot() -> [u64; 7] {
    [&SUBMIT_NS, &WAIT_NS, &HOST_NS, &CPU_NS, &SUBMITS, &POLLS, &HOST_TURNS].map(|c| c.load(Ordering::Relaxed))
}

/// Start timing a forward call of `tokens` tokens (`None` when profiling is off).
pub(crate) fn step(label: &'static str, tokens: usize) -> Option<Step> {
    enabled().then(|| Step { t0: Instant::now(), tokens, label, base: snapshot() })
}

impl Drop for Step {
    fn drop(&mut self) {
        let wall = self.t0.elapsed().as_secs_f64() * 1e3;
        let now = snapshot();
        let d = |i: usize| now[i].saturating_sub(self.base[i]);
        let ms = |i: usize| d(i) as f64 / 1e6;
        let other = (wall - ms(0) - ms(1) - ms(2)).max(0.0);
        let n = STEPS.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "tllm-profile #{n} {} tokens={} wall={wall:.2}ms ({:.1} tok/s) gpu_submit={:.2}ms/{} gpu_wait={:.2}ms/{} polls \
             host_turns={:.2}ms/{} cpu_experts={:.2}ms other={other:.2}ms",
            self.label,
            self.tokens,
            self.tokens as f64 * 1e3 / wall.max(1e-6),
            ms(0),
            d(4),
            ms(1),
            d(5),
            ms(2),
            d(6),
            ms(3),
        );
    }
}
