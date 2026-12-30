//! Persistent work-stealing thread pool for the CPU tier.
//!
//! The previous implementation spawned `n_threads` OS threads for every matmul of every
//! token row (`std::thread::scope` inside the per-row loop), i.e. several hundred spawns per
//! decoded token and one full pass over the weights per prompt row. This pool keeps the workers
//! alive and hands out small tasks through an atomic counter, which also load-balances
//! heterogeneous cores (Apple P+E clusters) instead of waiting on the slowest static chunk.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

type TaskFn = dyn Fn(usize) + Sync;

struct Job {
    /// Lifetime-erased pointer to the caller's closure; valid until `run` returns.
    f: *const TaskFn,
    n_tasks: usize,
    next: AtomicUsize,
}

// SAFETY: `f` points to a `Sync` closure that outlives every access (see `ThreadPool::run`).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct State {
    job: Option<std::sync::Arc<Job>>,
    generation: u64,
    active: usize,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
}

pub struct ThreadPool {
    shared: std::sync::Arc<Shared>,
    n_workers: usize,
    /// Serializes `run` callers (a pool executes one parallel region at a time).
    call_lock: Mutex<()>,
}

fn drain(job: &Job) {
    loop {
        let i = job.next.fetch_add(1, Ordering::Relaxed);
        if i >= job.n_tasks {
            break;
        }
        // SAFETY: see `Job::f`.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — scoped worker-pool closure dispatch joined before returning
        unsafe { (*job.f)(i) };
    }
}

impl ThreadPool {
    fn new(n_workers: usize) -> Self {
        let shared = std::sync::Arc::new(Shared {
            state: Mutex::new(State { job: None, generation: 0, active: 0 }),
            wake: Condvar::new(),
            done: Condvar::new(),
        });
        let mut spawned = 0;
        for i in 0..n_workers {
            let sh = shared.clone();
            let ok = std::thread::Builder::new()
                .name(format!("tllm-cpu-{i}"))
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let job = {
                            let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if st.generation != seen {
                                    seen = st.generation;
                                    if let Some(j) = st.job.clone() {
                                        st.active += 1;
                                        break j;
                                    }
                                }
                                st = sh.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        // A panicking task must still count this worker out, or `run` waits forever.
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drain(&job)));
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.active -= 1;
                        if st.active == 0 {
                            sh.done.notify_all();
                        }
                    }
                })
                .is_ok();
            if ok {
                spawned += 1;
            }
        }
        Self { shared, n_workers: spawned, call_lock: Mutex::new(()) }
    }

    /// Number of threads that execute a parallel region (workers + the calling thread).
    pub fn parallelism(&self) -> usize {
        self.n_workers + 1
    }

    /// Run `f(0..n_tasks)` across the pool and the calling thread; returns when all tasks finished.
    pub fn run<F: Fn(usize) + Sync>(&self, n_tasks: usize, f: F) {
        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.n_workers == 0 {
            (0..n_tasks).for_each(f);
            return;
        }
        let _guard = self.call_lock.lock().unwrap_or_else(|e| e.into_inner());
        let fref: &(dyn Fn(usize) + Sync + '_) = &f;
        // SAFETY: the pointer is only dereferenced while `job` is published, and we do not return
        // before `job` is unpublished and `active == 0` (all workers left `drain`).
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — scoped worker-pool closure dispatch joined before returning
        let fptr: *const TaskFn = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(fref)
        };
        let job = std::sync::Arc::new(Job { f: fptr, n_tasks, next: AtomicUsize::new(0) });
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(job.clone());
            st.generation = st.generation.wrapping_add(1);
        }
        self.shared.wake.notify_all();
        // Never unwind out of here while workers may still call `f` (it borrows the caller's stack).
        let ours = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drain(&job)));
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        st.job = None;
        while st.active > 0 {
            st = self.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        drop(st);
        if let Err(p) = ours {
            std::panic::resume_unwind(p);
        }
    }
}

/// Process-wide CPU pool sized to the machine's available parallelism.
pub fn global_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        ThreadPool::new(n.saturating_sub(1))
    })
}

/// Raw pointer wrapper to write disjoint regions of one output buffer from pool tasks.
#[derive(Clone, Copy)]
pub struct SyncMutPtr<T>(pub *mut T);
impl<T> SyncMutPtr<T> {
    /// Accessor (forces closures to capture the whole `Sync` wrapper, not the raw field).
    #[inline(always)]
    pub fn ptr(self) -> *mut T {
        self.0
    }
}
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_runs_every_task_exactly_once_repeatedly() {
        let pool = global_pool();
        for round in 0..200 {
            let n = 1 + (round * 7) % 97;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, |i| {
                hits[i].fetch_add(1, Ordering::SeqCst);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::SeqCst) == 1), "round {round}");
        }
    }
}
