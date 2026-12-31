//! Dispatch recorder of the Qwen4 graph.
//!
//! Same contract as [`crate::gpu_decode::Rec`] with two host-side savings for a graph that is re-recorded
//! identically for every decoded token (~1200 dispatches):
//!
//! - the per-dispatch uniform blocks are staged in one host buffer and uploaded with **one** `write_buffer`
//!   (instead of one per dispatch),
//! - bind groups are cached by (pipeline, parameter slot, bound buffers), so a steady-state decode token creates
//!   no bind groups at all.
//!
//! `TLLM_Q4_SKIP=a,b` skips every dispatch whose kernel name (the profiler's `q4/...`) matches, for marginal-cost
//! measurements (the output is garbage then).

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

use anyhow::{bail, Context, Result};

use crate::gpu_decode::{PARAM_SLOT, PARAM_SLOTS};
use crate::shaders::tiled_workgroups;

pub(crate) type BgCache = HashMap<(u64, u64), wgpu::BindGroup>;

/// Stale entries keep their buffers alive; the decoder clears the cache when it reallocates, this bounds the rest.
const BG_CACHE_MAX: usize = 24_000;

pub(crate) struct Q4Rec<'a> {
    pub(crate) device: &'a wgpu::Device,
    pub(crate) queue: &'a wgpu::Queue,
    pub(crate) params: &'a wgpu::Buffer,
    pub(crate) pass: Option<wgpu::ComputePass<'static>>,
    pub(crate) slot: usize,
    pub(crate) max_wg: u32,
    pub(crate) enc: Option<wgpu::CommandEncoder>,
    pub(crate) timer: Option<crate::profile::GpuTimer>,
    cache: &'a mut BgCache,
    /// Staged uniform bytes for slots `staged_slot0..slot`.
    staged: Vec<u8>,
    staged_slot0: usize,
    /// Pipeline addresses whose dispatches are skipped (`TLLM_Q4_SKIP`).
    skip: &'a HashSet<usize>,
}

fn hash_res(h1: &mut impl Hasher, h2: &mut impl Hasher, r: &wgpu::BindingResource<'_>) {
    if let wgpu::BindingResource::Buffer(b) = r {
        b.buffer.hash(h1);
        b.buffer.hash(h2);
        b.offset.hash(h1);
        b.size.hash(h2);
        b.offset.hash(h2);
    }
}

impl<'a> Q4Rec<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        params: &'a wgpu::Buffer,
        pass: wgpu::ComputePass<'static>,
        slot: usize,
        max_wg: u32,
        cache: &'a mut BgCache,
        skip: &'a HashSet<usize>,
    ) -> Self {
        if cache.len() > BG_CACHE_MAX {
            cache.clear();
        }
        Self {
            device,
            queue,
            params,
            pass: Some(pass),
            slot,
            max_wg,
            enc: None,
            timer: None,
            cache,
            staged: Vec::new(),
            staged_slot0: slot,
            skip,
        }
    }

    /// Upload the staged uniform blocks (call before every submit that contains recorded dispatches).
    pub(crate) fn write_params(&mut self) {
        if !self.staged.is_empty() {
            self.queue.write_buffer(self.params, self.staged_slot0 as u64 * PARAM_SLOT, &self.staged);
            self.staged.clear();
        }
        self.staged_slot0 = self.slot;
    }

    fn begin_timed_pass(&mut self, pipeline: &wgpu::ComputePipeline) {
        let (Some(timer), Some(enc)) = (self.timer.as_mut(), self.enc.as_mut()) else { return };
        if self.pass.is_none() {
            return;
        }
        self.pass = None;
        let (set, slot) = timer.next(self.device, pipeline);
        self.pass = Some(
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("q4_timed"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: timer.set(set),
                    beginning_of_pass_write_index: Some(slot),
                    end_of_pass_write_index: Some(slot + 1),
                }),
            })
            .forget_lifetime(),
        );
    }

    pub(crate) fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&dyn crate::wview::AsWeight],
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        let res: Vec<wgpu::BindingResource> = bufs.iter().map(|b| b.binding()).collect();
        self.dispatch_any(pipeline, layout, res, param, Some(groups), None)
    }

    pub(crate) fn dispatch_res(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: Vec<wgpu::BindingResource<'_>>,
        param: &[u8],
        groups: (u32, u32, u32),
    ) -> Result<()> {
        self.dispatch_any(pipeline, layout, bufs, param, Some(groups), None)
    }

    pub(crate) fn dispatch_indirect(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: &[&dyn crate::wview::AsWeight],
        param: &[u8],
        args: &wgpu::Buffer,
        offset: u64,
    ) -> Result<()> {
        let res: Vec<wgpu::BindingResource> = bufs.iter().map(|b| b.binding()).collect();
        self.dispatch_any(pipeline, layout, res, param, None, Some((args, offset)))
    }

    fn dispatch_any(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bufs: Vec<wgpu::BindingResource<'_>>,
        param: &[u8],
        direct: Option<(u32, u32, u32)>,
        indirect: Option<(&wgpu::Buffer, u64)>,
    ) -> Result<()> {
        if self.slot >= PARAM_SLOTS {
            bail!("decode graph exceeds the parameter ring ({PARAM_SLOTS} dispatches)");
        }
        if param.len() as u64 > PARAM_SLOT {
            bail!("dispatch parameter block larger than a slot");
        }
        if !self.skip.is_empty() && self.skip.contains(&(pipeline as *const wgpu::ComputePipeline as usize)) {
            return Ok(());
        }
        let slot = self.slot;
        let offset = slot as u64 * PARAM_SLOT;
        self.slot += 1;
        let at = (slot - self.staged_slot0) * PARAM_SLOT as usize;
        self.staged.resize(at + PARAM_SLOT as usize, 0);
        self.staged[at..at + param.len()].copy_from_slice(param);

        let mut h1 = std::collections::hash_map::DefaultHasher::new();
        let mut h2 = std::collections::hash_map::DefaultHasher::new();
        0x9e37_79b9_u32.hash(&mut h2);
        (pipeline as *const wgpu::ComputePipeline as usize).hash(&mut h1);
        (pipeline as *const wgpu::ComputePipeline as usize).hash(&mut h2);
        offset.hash(&mut h1);
        (param.len() as u64).hash(&mut h2);
        for b in &bufs {
            hash_res(&mut h1, &mut h2, b);
        }
        let key = (h1.finish(), h2.finish());
        if !self.cache.contains_key(&key) {
            let mut entries = Vec::with_capacity(bufs.len() + 1);
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: self.params,
                    offset,
                    size: NonZeroU64::new(param.len() as u64),
                }),
            });
            for (i, b) in bufs.into_iter().enumerate() {
                entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b });
            }
            let bg =
                self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries });
            self.cache.insert(key, bg);
        }
        if self.timer.is_some() {
            self.begin_timed_pass(pipeline);
        }
        let bg = &self.cache[&key];
        let pass = self.pass.as_mut().context("compute pass closed")?;
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        match (direct, indirect) {
            (Some(g), _) => pass.dispatch_workgroups(g.0, g.1, g.2),
            (None, Some((buf, off))) => pass.dispatch_workgroups_indirect(buf, off),
            (None, None) => {}
        }
        Ok(())
    }

    pub(crate) fn elem_groups(&self, len: usize) -> (u32, u32) {
        tiled_workgroups((len as u32).div_ceil(256), self.max_wg)
    }
}

/// Parse `TLLM_Q4_SKIP` into the set of pipeline addresses whose profiler name is listed.
pub(crate) fn skip_set(names: &HashMap<usize, String>) -> HashSet<usize> {
    let Ok(v) = std::env::var("TLLM_Q4_SKIP") else { return HashSet::new() };
    let want: Vec<&str> = v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    names.iter().filter(|(_, n)| want.iter().any(|w| n.as_str() == *w)).map(|(a, _)| *a).collect()
}
