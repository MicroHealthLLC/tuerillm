//! Integrated-GPU (UMA) policy for the non-Metal backends: AMD APUs, Intel iGPUs, Qualcomm Snapdragon X on
//! Vulkan and DX12.
//!
//! Follows llama.cpp's ggml-vulkan UMA handling (`device->uma`, set when the device-local heap is also
//! host-visible; such devices prefer host-visible device-local memory and avoid staging copies). On UMA:
//!
//! * the model is never split between the GPU and the CPU: every weight becomes an offset view of the GGUF
//!   (see [`crate::file_views`]) and the whole resident graph runs on the GPU;
//! * the budget is the memory the OS lets the GPU address (Windows: shared GPU memory, about half of RAM;
//!   Linux amdgpu: the GTT size; otherwise the adapter estimate), not a dedicated-VRAM number;
//! * the file is uploaded once into device buffers and the page-cache copy of those bytes is dropped right
//!   away (`madvise(DONTNEED)`), so the model is not held in RAM twice. Importing the mmap itself
//!   (`VK_EXT_external_memory_host`, what llama.cpp does for pinned buffers) needs a device created with that
//!   extension, which wgpu does not expose; it is not implemented here.
//!
//! `TLLM_WGPU_FORCE_UMA=1` treats any adapter (e.g. lavapipe, which reports a CPU device) as UMA so the path
//! can be tested without an integrated GPU.

use crate::device::WgpuAdapterInfo;

thread_local! {
    /// Per-thread test overrides (tests run in parallel threads): force UMA, and a budget in bytes.
    static TEST_UMA: std::cell::Cell<(bool, Option<u64>)> = const { std::cell::Cell::new((false, None)) };
}

/// Run `f` with the adapter treated as UMA (and, if given, the UMA budget set to `budget`) on this thread.
#[cfg(test)]
pub(crate) fn with_uma<R>(budget: Option<u64>, f: impl FnOnce() -> R) -> R {
    let prev = TEST_UMA.with(|c| c.replace((true, budget)));
    let r = f();
    TEST_UMA.with(|c| c.set(prev));
    r
}

/// `TLLM_WGPU_FORCE_UMA` is set and not `0`.
pub(crate) fn forced() -> bool {
    TEST_UMA.with(|c| c.get().0) || std::env::var("TLLM_WGPU_FORCE_UMA").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The adapter shares its memory with the host (or is forced to).
pub(crate) fn is_uma(a: &WgpuAdapterInfo) -> bool {
    forced() || a.unified_memory
}

/// Parse the amdgpu sysfs `mem_info_gtt_total` (bytes) text.
pub(crate) fn parse_gtt_total(text: &str) -> Option<u64> {
    text.trim().parse::<u64>().ok().filter(|&v| v > 0)
}

/// Largest GTT size among the DRM cards (Linux amdgpu); `None` elsewhere.
#[cfg(target_os = "linux")]
fn linux_gtt_bytes() -> Option<u64> {
    let mut best = None::<u64>;
    for e in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let p = e.path().join("device/mem_info_gtt_total");
        if let Some(v) = std::fs::read_to_string(p).ok().and_then(|t| parse_gtt_total(&t)) {
            best = Some(best.map_or(v, |b| b.max(v)));
        }
    }
    best
}

#[cfg(not(target_os = "linux"))]
fn linux_gtt_bytes() -> Option<u64> {
    None
}

/// Bytes of weights the GPU may hold on a UMA adapter: `TLLM_WGPU_UMA_BUDGET_GIB` if set, else the shared
/// memory the OS exposes (Linux GTT; Windows half of RAM), else the caller's estimate `fallback`.
pub(crate) fn budget_bytes(fallback: u64) -> u64 {
    if let Some(b) = TEST_UMA.with(|c| c.get().1) {
        return b;
    }
    if let Some(g) = std::env::var("TLLM_WGPU_UMA_BUDGET_GIB").ok().and_then(|v| v.parse::<u64>().ok()) {
        return g << 30;
    }
    if let Some(gtt) = linux_gtt_bytes() {
        return gtt;
    }
    if cfg!(windows) {
        // Windows reports "shared GPU memory" as half of the installed RAM.
        let (total, _avail) = tllm_core::desktop::detect_ram_bytes();
        if total > 0 {
            return total / 2;
        }
    }
    fallback
}

/// [`budget_bytes`] for a live device: on Metal the OS's own `recommendedMaxWorkingSetSize` replaces the
/// caller's estimate (an explicit env / test budget still wins).
pub(crate) fn budget_for(device: &wgpu::Device, fallback: u64) -> u64 {
    let explicit = TEST_UMA.with(|c| c.get().1).is_some() || std::env::var("TLLM_WGPU_UMA_BUDGET_GIB").is_ok();
    if !explicit {
        if let Some(ws) = crate::metal_mem::recommended_working_set(device) {
            return ws;
        }
    }
    budget_bytes(fallback)
}

/// Bytes of the UMA budget kept free for the KV cache, scratch buffers and the compositor: weights (and arena
/// slots) get `budget - headroom`. `TLLM_WGPU_UMA_HEADROOM_MIB` overrides (tests use small models).
pub(crate) fn headroom_bytes(budget: u64) -> u64 {
    if let Some(m) = std::env::var("TLLM_WGPU_UMA_HEADROOM_MIB").ok().and_then(|v| v.parse::<u64>().ok()) {
        return m << 20;
    }
    // 1 GiB plus 6% (KV + scratch + graph arenas), never more than a quarter of the budget.
    ((1u64 << 30) + budget / 16).min(budget / 4)
}

/// Drop the page-cache copy of `len` bytes at `start` of a mapped file after they were uploaded to the GPU, so
/// a UMA machine does not hold the model twice. Best effort.
pub(crate) fn release_cached_pages(gguf: &tllm_gguf::Gguf, shard: usize, start: usize, len: usize) {
    gguf.release_range(shard, start, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gtt() {
        assert_eq!(parse_gtt_total("33554432000\n"), Some(33_554_432_000));
        assert_eq!(parse_gtt_total("0"), None);
        assert_eq!(parse_gtt_total("n/a"), None);
    }
}
