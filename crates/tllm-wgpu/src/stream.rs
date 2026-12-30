//! Dense layers that do not fit VRAM stream through a GPU staging ring (llama.cpp / Strata layer
//! streaming) instead of running their matmuls on the CPU.
//!
//! The weights the plan left outside VRAM keep their place in the GGUF mapping. At load a ring of
//! `slots` buffer sets is allocated, one buffer per tensor *role* (the i-th streamed tensor of a
//! layer), sized for the largest layer. Streamed layer number `n` (in layer order) always owns slot
//! `n % slots`, so the resident graph binds fixed buffers; before layer `L` runs the graph copies
//! `L`'s tensors into its slot and, `k` layers ahead, the next layers' tensors into the other
//! slots. A slot is only overwritten by a write queued after the submit of the layer that last read
//! it, so the GPU queue order keeps the copy safe while the CPU memcpy of layer `L + k` overlaps the
//! GPU compute of layer `L`. `k` follows the measured upload time over the measured compute time
//! per layer (clamped to `slots - 1`). Layers whose upload the GPU had to wait for count as
//! stalls; nothing is ever computed on the CPU.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result};
use tllm_gguf::Gguf;

use crate::backend::{GpuWeightBuffer, WgpuAccel};
use crate::cpu::CpuGgufBackend;

/// Most slot sets in the ring (double buffering plus one in flight).
pub(crate) const RING_SLOTS: usize = 3;

/// Counters of the streamed layers (cumulative since load).
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct StreamStats {
    /// Layer uploads (demand + ahead).
    pub(crate) uploads: u64,
    /// Uploads the GPU waited for (the layer was not copied ahead) and the host time they took.
    pub(crate) stalls: u64,
    pub(crate) stall_ns: u64,
    pub(crate) bytes: u64,
    /// Current lookahead `k` in layers.
    pub(crate) lookahead: usize,
}

struct StreamTensor {
    name: String,
    buf: wgpu::Buffer,
}

struct StreamLayer {
    slot: usize,
    tensors: Vec<StreamTensor>,
}

struct RingState {
    occupant: Vec<Option<usize>>,
    /// Smoothed host time of one layer upload and of one layer's compute (ns).
    upload_ns: f64,
    compute_ns: f64,
    stats: StreamStats,
}

/// The staging ring and the layers streamed through it.
pub(crate) struct StreamRing {
    layers: HashMap<usize, StreamLayer>,
    /// Streamed physical layers in ascending order.
    order: Vec<usize>,
    slots: usize,
    /// VRAM the ring holds.
    pub(crate) bytes: u64,
    state: Mutex<RingState>,
}

fn pad4(n: usize) -> usize {
    n.div_ceil(4) * 4
}

/// Bytes of the dense weights per physical layer that a plan left outside VRAM and the GPU can
/// multiply (what [`build`] would stream); `0` when everything fits.
pub(crate) fn streamable_layer_bytes(gguf: &Gguf, on_gpu: impl Fn(&str) -> bool, max_single_buf: u64) -> (u64, bool) {
    let mut per_layer: HashMap<usize, u64> = HashMap::new();
    let mut any_off = false;
    for t in &gguf.tensors {
        if t.dims.len() != 2 || t.name.contains("_exps") {
            continue;
        }
        let Some(blk) =
            t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|s| s.parse::<usize>().ok())
        else {
            continue;
        };
        let bytes = t.n_bytes() as u64;
        if bytes > max_single_buf || !crate::shaders::has_wgsl_matvec_for(t.ty, t.dims[0] as usize) {
            continue;
        }
        *per_layer.entry(blk).or_default() += pad4(bytes as usize) as u64;
        any_off |= !on_gpu(&t.name);
    }
    (per_layer.values().copied().max().unwrap_or(0), any_off)
}

/// Build the staging ring for the dense weights of the resident graph that are not in
/// `accel.weights`, and bind them (`accel.streamed`). No-op when everything is resident, when the
/// CPU path is asked for (`TLLM_EXPERT_CPU_OVERLAP`), or when a missing tensor cannot be streamed.
pub(crate) fn build(accel: &mut WgpuAccel, inner: &CpuGgufBackend) {
    if crate::expert_arena::cpu_overlap() {
        return;
    }
    let Some(desc) = inner.decode_desc() else { return };
    let gguf = &inner.gguf;
    // Per layer: the tensors to stream (absent from `weights`).
    let mut per_layer: Vec<(usize, Vec<(String, usize)>)> = Vec::new();
    for (ph, l) in desc.layers.iter().enumerate() {
        let mut names: Vec<&str> = crate::gpu_decode::layer_dense_names(l);
        // Dory2.0 loop adapters of this physical layer.
        if let Some(Some((down, up))) = desc.dory.as_ref().and_then(|dy| dy.adapters.get(ph)) {
            names.extend([down.as_str(), up.as_str()]);
        }
        names.sort_unstable();
        names.dedup();
        let mut off = Vec::new();
        for n in names {
            if accel.weights.contains_key(n) {
                continue;
            }
            let Ok(t) = gguf.tensor(n) else { return };
            let ok = t.dims.len() == 2
                && t.n_bytes() as u64 <= accel.max_single_buf
                && crate::shaders::has_wgsl_matvec_for(t.ty, t.dims[0] as usize);
            if !ok {
                // No GPU kernel / too large for one buffer: the graph rejects the model for that reason.
                return;
            }
            off.push((n.to_owned(), pad4(t.n_bytes())));
        }
        if !off.is_empty() {
            per_layer.push((ph, off));
        }
    }
    if per_layer.is_empty() {
        return;
    }
    let n = per_layer.len();
    // Slot count: divides the layer count when possible so the lookahead wraps cleanly.
    let slots = if n <= 1 {
        1
    } else if n.is_multiple_of(RING_SLOTS) {
        RING_SLOTS
    } else if n.is_multiple_of(2) {
        2
    } else {
        RING_SLOTS
    };
    let roles = per_layer.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
    let mut role_size = vec![0usize; roles];
    for (_, v) in &per_layer {
        for (r, (_, b)) in v.iter().enumerate() {
            role_size[r] = role_size[r].max(*b);
        }
    }
    let mk = |slot: usize, role: usize| {
        accel.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("stream_ring_s{slot}_r{role}")),
            size: role_size[role].max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let ring: Vec<Vec<wgpu::Buffer>> = (0..slots).map(|s| (0..roles).map(|r| mk(s, r)).collect()).collect();
    let bytes = (role_size.iter().sum::<usize>() * slots) as u64;
    let mut layers = HashMap::new();
    let mut order = Vec::new();
    let mut bound = Vec::new();
    for (ord, (ph, v)) in per_layer.iter().enumerate() {
        let slot = ord % slots;
        let mut tensors = Vec::new();
        for (r, (name, _)) in v.iter().enumerate() {
            let buf = ring[slot][r].clone();
            let Ok(t) = gguf.tensor(name) else { return };
            let mut gw = GpuWeightBuffer::single(t.ty, buf.clone(), t.dims[1] as usize);
            gw.scale = crate::cpu::dense_weight_scale(gguf, name, t.ty);
            bound.push((name.clone(), gw));
            tensors.push(StreamTensor { name: name.clone(), buf });
        }
        layers.insert(*ph, StreamLayer { slot, tensors });
        order.push(*ph);
    }
    accel.streamed.extend(bound);
    tracing::info!(
        streamed_layers = n,
        slots,
        ring_mib = bytes / (1024 * 1024),
        "dense layers that do not fit VRAM stream through a GPU staging ring (no CPU matmul)"
    );
    accel.stream = Some(StreamRing {
        layers,
        order,
        slots,
        bytes,
        state: Mutex::new(RingState {
            occupant: vec![None; slots],
            upload_ns: 0.0,
            compute_ns: 0.0,
            stats: StreamStats { lookahead: usize::from(slots > 1), ..Default::default() },
        }),
    });
}

impl StreamRing {
    pub(crate) fn contains(&self, ph: usize) -> bool {
        self.layers.contains_key(&ph)
    }

    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }

    pub(crate) fn stats(&self) -> StreamStats {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).stats
    }

    /// Layers to copy before layer `ph` runs, `(layer, demand)`: `ph` itself when its slot holds
    /// something else (demand: the GPU waits), then the next `k` streamed layers (cyclic, so the
    /// next token's first layers are ready) whose slot differs from the ones already chosen.
    pub(crate) fn plan(&self, ph: usize) -> Vec<(usize, bool)> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pos) = self.order.iter().position(|&l| l == ph) else { return Vec::new() };
        let mut out = Vec::new();
        let mut used = vec![false; self.slots];
        let me = &self.layers[&ph];
        used[me.slot] = true;
        if st.occupant[me.slot] != Some(ph) {
            out.push((ph, true));
        }
        for j in 1..=st.stats.lookahead.min(self.order.len().saturating_sub(1)) {
            let nxt = self.order[(pos + j) % self.order.len()];
            let s = self.layers[&nxt].slot;
            if used[s] {
                continue;
            }
            used[s] = true;
            if st.occupant[s] != Some(nxt) {
                out.push((nxt, false));
            }
        }
        out
    }

    /// Copy the planned layers' tensors into their slots (call after the submit that covers every
    /// layer that last read those slots). Returns the host time spent.
    pub(crate) fn upload(&self, queue: &wgpu::Queue, gguf: &Gguf, todo: &[(usize, bool)]) -> Result<()> {
        for &(ph, demand) in todo {
            let t0 = Instant::now();
            let layer = &self.layers[&ph];
            let mut bytes = 0u64;
            for st in &layer.tensors {
                let t = gguf.tensor(&st.name)?;
                let data = gguf.tensor_bytes(t).with_context(|| format!("stream {}", st.name))?;
                if data.len().is_multiple_of(4) {
                    queue.write_buffer(&st.buf, 0, data);
                } else {
                    let mut v = data.to_vec();
                    v.resize(pad4(data.len()), 0);
                    queue.write_buffer(&st.buf, 0, &v);
                }
                bytes += data.len() as u64;
            }
            let ns = t0.elapsed().as_nanos() as u64;
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.occupant[layer.slot] = Some(ph);
            s.stats.uploads += 1;
            s.stats.bytes += bytes;
            if demand {
                s.stats.stalls += 1;
                s.stats.stall_ns += ns;
            }
            s.upload_ns = if s.upload_ns == 0.0 { ns as f64 } else { s.upload_ns * 0.8 + ns as f64 * 0.2 };
        }
        Ok(())
    }

    /// Start the SSD -> RAM read of the layers after the lookahead window.
    pub(crate) fn read_ahead(&self, gguf: &Gguf, ph: usize) {
        let Some(pos) = self.order.iter().position(|&l| l == ph) else { return };
        let k = self.state.lock().unwrap_or_else(|e| e.into_inner()).stats.lookahead;
        for j in (k + 1)..=(k + 2) {
            let l = &self.layers[&self.order[(pos + j) % self.order.len()]];
            for st in &l.tensors {
                if let Ok(t) = gguf.tensor(&st.name) {
                    gguf.prefetch(t, 0, t.n_bytes());
                }
            }
        }
    }

    /// One forward step took `elapsed_ns` in total: set the lookahead to the measured upload time
    /// over the compute time per layer (bounded by the slots the ring has).
    pub(crate) fn note_step(&self, elapsed_ns: u64) {
        if self.order.is_empty() || self.slots < 2 {
            return;
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let per_layer = elapsed_ns as f64 / self.order.len() as f64;
        s.compute_ns = if s.compute_ns == 0.0 { per_layer } else { s.compute_ns * 0.8 + per_layer * 0.2 };
        if s.upload_ns > 0.0 && s.compute_ns > 0.0 {
            s.stats.lookahead = ((s.upload_ns / s.compute_ns).ceil() as usize).clamp(1, self.slots - 1);
        }
    }
}
