//! The GGUF file as a few big GPU buffers ("file views"), every weight an `(offset, len)` range of one.
//!
//! Port of llama.cpp's Metal weight path: `ggml_backend_metal_buffer_from_ptr` maps the mmapped model into
//! `newBufferWithBytesNoCopy` buffers of at most `maxBufferLength`, overlapping consecutive views by the
//! largest tensor so that every tensor lies fully inside one view (`ctx->buffers[]`, `max_tensor`), and
//! `ggml_metal_get_buffer` finds the view + offset of a tensor. Nothing is copied or wired: macOS pages the
//! file in from the SSD as the GPU touches it, so a model larger than RAM still runs entirely on the GPU.
//!
//! Where no-copy wrapping does not exist (every non-Metal backend), or when forced with
//! `TLLM_WGPU_FILE_VIEWS=1`, the same layout is built by uploading each chunk once (a copy). Kernels cannot tell
//! the difference, which is what lets lavapipe test the offset logic and graph coverage.

use crate::wview::WeightView;
use std::sync::Arc;
use tllm_gguf::{Gguf, TensorInfo};

/// Host page size the views are aligned to (Apple Silicon pages are 16 KiB; larger is always safe).
const PAGE: usize = 16 * 1024;

thread_local! {
    /// Per-thread override of [`enabled`] (tests run in parallel threads and cannot share an env var).
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread chunk-size override in KiB (test hook, see `TLLM_WGPU_FILE_VIEW_CHUNK_KIB`).
    static FORCED_CHUNK_KIB: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// `TLLM_WGPU_FILE_VIEWS`: `1` = always on, `0` = always off, unset = on for Metal unified memory.
pub(crate) fn enabled(is_metal_unified: bool) -> bool {
    if let Some(f) = FORCED.with(|c| c.get()) {
        return f;
    }
    match std::env::var("TLLM_WGPU_FILE_VIEWS").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => is_metal_unified,
    }
}

/// Views were requested explicitly (env or test override) rather than chosen by the UMA default.
pub(crate) fn explicit() -> bool {
    FORCED.with(|c| c.get()).is_some() || std::env::var("TLLM_WGPU_FILE_VIEWS").is_ok_and(|v| v == "1")
}

/// True when views are explicitly forced on (env or [`with_forced`]); tests use it to skip the budget-shrinking
/// cases, which only mean something for tiered placement.
#[cfg(test)]
pub(crate) fn forced_on() -> bool {
    enabled(false)
}

/// Run `f` with views forced `on`/off on this thread.
#[cfg(test)]
pub(crate) fn with_forced<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = FORCED.with(|c| c.replace(Some(on)));
    let r = f();
    FORCED.with(|c| c.set(prev));
    r
}

/// One mapped range of one shard.
struct Chunk {
    shard: usize,
    /// Absolute byte range inside the shard's mmap (`start` page aligned).
    start: usize,
    end: usize,
    buf: wgpu::Buffer,
}

pub(crate) struct FileViews {
    /// Keeps the mmap alive for as long as no-copy buffers alias it.
    _gguf: Arc<Gguf>,
    chunks: Vec<Chunk>,
    align: u64,
    /// Bytes spanned by all views (what the engine report calls "bytes mapped").
    pub(crate) mapped_bytes: u64,
    pub(crate) no_copy: bool,
}

/// Split the sorted, non-overlapping extents `(start, end)` into chunk ranges `(start, end)`:
/// page-aligned starts, each at most `max_chunk` long, every extent inside at least one chunk.
///
/// `overlap = true` follows llama.cpp exactly (fixed stride of `max_chunk - max_extent`, so consecutive
/// chunks overlap by the largest tensor). `overlap = false` cuts at tensor boundaries instead, so a copying
/// upload does not duplicate bytes.
pub(crate) fn plan_chunks(extents: &[(usize, usize)], max_chunk: usize, overlap: bool) -> Option<Vec<(usize, usize)>> {
    let first = extents.first()?.0 / PAGE * PAGE;
    let last = extents.iter().map(|e| e.1).max()?.div_ceil(PAGE) * PAGE;
    // A tensor may start up to a page after its page-aligned chunk start (cut-at-boundary chunks reserve one
    // page; overlapping chunks two, because the stride is rounded down to a page too).
    let max_ext = extents.iter().map(|e| e.1 - e.0).max()? + if overlap { 2 * PAGE } else { PAGE };
    if max_ext > max_chunk {
        return None;
    }
    let mut out = Vec::new();
    if overlap {
        let step = (max_chunk - max_ext) / PAGE * PAGE;
        let step = step.max(PAGE);
        let mut s = first;
        loop {
            let e = (s + max_chunk).min(last);
            out.push((s, e));
            if e >= last {
                break;
            }
            s += step;
        }
    } else {
        let mut i = 0;
        while i < extents.len() {
            let s = extents[i].0 / PAGE * PAGE;
            let mut e = extents[i].1.div_ceil(PAGE) * PAGE;
            i += 1;
            while i < extents.len() && extents[i].1.div_ceil(PAGE) * PAGE - s <= max_chunk {
                e = e.max(extents[i].1.div_ceil(PAGE) * PAGE);
                i += 1;
            }
            out.push((s, e));
        }
    }
    Some(out)
}

impl FileViews {
    /// Map/upload the data of every tensor in `tensors` (those that will run on the GPU).
    /// `max_chunk` is the device's `max_buffer_size`; `None` when a tensor cannot fit one chunk.
    pub(crate) fn build(
        device: &wgpu::Device,
        gguf: &Arc<Gguf>,
        tensors: &[&TensorInfo],
        max_chunk: u64,
    ) -> Option<Self> {
        let no_copy = crate::metal_mem::no_copy_available(device);
        let align = device.limits().min_storage_buffer_offset_alignment.max(4) as u64;
        // Test hook: a small chunk size exercises multi-chunk layouts on tiny models.
        let max_chunk = FORCED_CHUNK_KIB
            .with(|c| c.get())
            .or_else(|| std::env::var("TLLM_WGPU_FILE_VIEW_CHUNK_KIB").ok().and_then(|v| v.parse::<u64>().ok()))
            .map_or(max_chunk, |k| (k << 10).min(max_chunk)) as usize
            / PAGE
            * PAGE;
        let n_shards = tensors.iter().map(|t| t.shard).max()? + 1;
        let mut chunks = Vec::new();
        let mut mapped = 0u64;
        for shard in 0..n_shards {
            let Some(bytes) = gguf.shard_bytes(shard) else { continue };
            let mut ext: Vec<(usize, usize)> =
                tensors.iter().filter(|t| t.shard == shard).map(|t| (t.offset, t.offset + t.n_bytes())).collect();
            if ext.is_empty() {
                continue;
            }
            ext.sort_unstable();
            for (s, e) in plan_chunks(&ext, max_chunk, no_copy)? {
                let label = format!("gguf_view#{}.{}", shard, chunks.len());
                let buf = if no_copy {
                    // Whole pages of the mapping: the OS maps the file's last page fully.
                    let len = e - s;
                    crate::metal_mem::wrap_mmap_range(device, bytes[s..].as_ptr(), len, &label)?
                } else {
                    let e = e.min(bytes.len());
                    let b = crate::shaders::upload_packed_weight(device, &label, &bytes[s..e]);
                    // UMA: the device copy is the model now; do not keep the page-cache copy too.
                    crate::uma_mem::release_cached_pages(gguf, shard, s, e - s);
                    b
                };
                mapped += (e - s) as u64;
                chunks.push(Chunk { shard, start: s, end: e, buf });
            }
        }
        Some(Self { _gguf: gguf.clone(), chunks, align, mapped_bytes: mapped, no_copy })
    }

    pub(crate) fn n_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// The `len` bytes at `byte_start` inside tensor `t` as a view, if they lie inside one chunk and start on
    /// a word boundary.
    pub(crate) fn view(&self, t: &TensorInfo, byte_start: usize, len: usize) -> Option<WeightView> {
        let (a, b) = (t.offset + byte_start, t.offset + byte_start + len);
        if !a.is_multiple_of(4) {
            return None;
        }
        let c = self.chunks.iter().find(|c| c.shard == t.shard && c.start <= a && b <= c.end)?;
        Some(WeightView::at(c.buf.clone(), (a - c.start) as u64, len as u64, self.align))
    }

    /// The whole tensor `t`.
    pub(crate) fn tensor(&self, t: &TensorInfo) -> Option<WeightView> {
        self.view(t, 0, t.n_bytes())
    }
}

/// Run `f` with the view chunk size capped at `kib` KiB on this thread.
#[cfg(test)]
pub(crate) fn with_chunk_kib<R>(kib: u64, f: impl FnOnce() -> R) -> R {
    let prev = FORCED_CHUNK_KIB.with(|c| c.replace(Some(kib)));
    let r = f();
    FORCED_CHUNK_KIB.with(|c| c.set(prev));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_extent_lies_in_one_chunk_with_and_without_overlap() {
        // 40 tensors of varying size, 32-byte aligned like GGUF.
        let mut ext = Vec::new();
        let mut off = 4096usize + 96;
        for i in 0..40usize {
            let len = (20_000 + i * 7919) / 32 * 32;
            ext.push((off, off + len));
            off += len;
        }
        let max_ext = ext.iter().map(|e| e.1 - e.0).max().unwrap();
        for overlap in [true, false] {
            for max_chunk in [max_ext + 3 * PAGE, 4 * max_ext, 1 << 30] {
                let chunks = plan_chunks(&ext, max_chunk, overlap).unwrap();
                for c in &chunks {
                    assert_eq!(c.0 % PAGE, 0);
                    assert!(c.1 - c.0 <= max_chunk);
                }
                for e in &ext {
                    assert!(
                        chunks.iter().any(|c| c.0 <= e.0 && e.1 <= c.1),
                        "{e:?} not covered ({overlap}, {max_chunk})"
                    );
                }
            }
        }
        assert!(plan_chunks(&ext, max_ext, true).is_none());
    }
}
