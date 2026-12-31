//! GPU-side sampling of one logits row for the resident decode graph.
//!
//! A decode step normally reads the whole `[vocab]` logits row back (0.6-0.8 MB for a 150-250k
//! vocabulary) and scans it on the CPU. Here two dispatches reduce the row on the GPU instead and
//! only a small record crosses back: the greedy argmax is 4 bytes of payload, the sampling
//! reduction is the contract of [`tllm_core::device_sample`] (row max, the two sum-exps, a Gumbel
//! winner and a sorted exact top-`K` prefix).
//!
//! Ported from Strata `engine/metal/sample.metal` (two-stage `argmax_part` / `argmax_final`) and
//! llama.cpp `ggml-vulkan` `argmax.comp`, generalized from `k = 1` to `k <= 64` rounds of
//! "workgroup arg-max, retire the winner":
//!
//! * stage 1: one workgroup per 1024 logits extracts its `k` best `(logit desc, id asc)` entries,
//!   its max, the partial sum-exps rescaled to that max, and the local Gumbel winner;
//! * stage 2: one workgroup merges the per-part lists (each is sorted, so a head pointer per part
//!   is enough), combines the partial sums with log-sum-exp scaling and picks the Gumbel winner.
//!
//! Ties always resolve to the lowest token id, like `sampler::argmax` and the CUDA kernels.

#[cfg(test)]
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use tllm_core::device_sample::SampleCandidates;

/// Candidates a reduction returns at most (and the per-part list length).
pub(crate) const SAMPLE_K: usize = 64;
/// u32 words per part record / per output record: `K` values, `K` ids, 8 meta words.
pub(crate) const SAMPLE_STRIDE: usize = 2 * SAMPLE_K + 8;
/// Logits handled by one stage-1 workgroup (256 threads x 4).
pub(crate) const SAMPLE_CHUNK: usize = 1024;
/// Most stage-1 workgroups (stage 2 keeps a head pointer per part).
pub(crate) const SAMPLE_MAX_PARTS: usize = 512;

/// Sums (`sum_exp_t`, `sum_exp_1`) are wanted.
pub(crate) const FLAG_SUMS: u32 = 1;
/// The Gumbel-max winner is wanted.
pub(crate) const FLAG_GUMBEL: u32 = 2;

const COMMON: &str = r#"
struct Params {
    vocab: u32,
    k: u32,
    inv_t: f32,
    seed_lo: u32,
    seed_hi: u32,
    flags: u32,
    n_parts: u32,
    _p: u32,
};
const SENT: f32 = -3.0e38;
const VALID: f32 = -1.0e38;
const STRIDE: u32 = 136u;
const KMAX: u32 = 64u;
const NONE: u32 = 0xFFFFFFFFu;

fn better(av: f32, ai: u32, bv: f32, bi: u32) -> bool {
    return av > bv || (av == bv && ai < bi);
}

fn hash2(a: u32, b: u32) -> u32 {
    var x = (a * 0x9E3779B1u) ^ (b + 0x7F4A7C15u);
    x = x ^ (x >> 16u);
    x = x * 0x85EBCA6Bu;
    x = x ^ (x >> 13u);
    x = x * 0xC2B2AE35u;
    x = x ^ (x >> 16u);
    return x;
}

// Gumbel noise `-ln E`, `E = -ln U`, `U` counter-based in (0, 1) from (seed, token id).
fn gumbel_noise(idx: u32, lo: u32, hi: u32) -> f32 {
    let h = hash2(hash2(idx, lo), hi);
    let u = (f32(h >> 8u) + 0.5) * (1.0 / 16777216.0);
    return -log(-log(u));
}
"#;

const PART_BODY: &str = r#"
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> part: array<u32>;

var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;

struct Best { v: f32, i: u32 };

fn reduce_best(tid: u32, v: f32, i: u32) -> Best {
    rv[tid] = v;
    ri[tid] = i;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            if (better(rv[tid + s], ri[tid + s], rv[tid], ri[tid])) {
                rv[tid] = rv[tid + s];
                ri[tid] = ri[tid + s];
            }
        }
        workgroupBarrier();
    }
    let b = Best(rv[0], ri[0]);
    workgroupBarrier();
    return b;
}

fn reduce_sum(tid: u32, v: f32) -> f32 {
    rv[tid] = v;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            rv[tid] = rv[tid] + rv[tid + s];
        }
        workgroupBarrier();
    }
    let r = rv[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let base = wg.x * 1024u;
    let o = wg.x * STRIDE;
    var v: array<f32, 4>;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let gi = base + j * 256u + tid;
        var x = SENT;
        if (gi < params.vocab) {
            x = logits[gi];
        }
        v[j] = x;
    }
    for (var r: u32 = 0u; r < params.k; r = r + 1u) {
        var bv = SENT;
        var bi = NONE;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            if (v[j] > bv) {
                bv = v[j];
                bi = base + j * 256u + tid;
            }
        }
        let b = reduce_best(tid, bv, bi);
        if (tid == 0u) {
            part[o + r] = bitcast<u32>(b.v);
            part[o + KMAX + r] = b.i;
        }
        if (r == 0u) {
            // Meta words: [max, sum_t, sum_1, gumbel score, gumbel id, gumbel logit].
            var s1: f32 = 0.0;
            var st: f32 = 0.0;
            if ((params.flags & 1u) != 0u) {
                for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                    if (v[j] > VALID) {
                        let dl = v[j] - b.v;
                        s1 = s1 + exp(dl);
                        st = st + exp(dl * params.inv_t);
                    }
                }
            }
            let t1 = reduce_sum(tid, s1);
            let tt = reduce_sum(tid, st);
            var gs = SENT;
            var gi = NONE;
            if ((params.flags & 2u) != 0u) {
                for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                    if (v[j] > VALID) {
                        let id = base + j * 256u + tid;
                        let sc = v[j] * params.inv_t + gumbel_noise(id, params.seed_lo, params.seed_hi);
                        if (better(sc, id, gs, gi)) {
                            gs = sc;
                            gi = id;
                        }
                    }
                }
            }
            let g = reduce_best(tid, gs, gi);
            if (tid == 0u) {
                part[o + 2u * KMAX] = bitcast<u32>(b.v);
                part[o + 2u * KMAX + 1u] = bitcast<u32>(tt);
                part[o + 2u * KMAX + 2u] = bitcast<u32>(t1);
                part[o + 2u * KMAX + 3u] = bitcast<u32>(g.v);
                part[o + 2u * KMAX + 4u] = g.i;
                var gl: f32 = 0.0;
                if (g.i != NONE) {
                    gl = logits[g.i];
                }
                part[o + 2u * KMAX + 5u] = bitcast<u32>(gl);
            }
        }
        // Retire the winner so the next round finds the next best.
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            if (base + j * 256u + tid == b.i) {
                v[j] = SENT;
            }
        }
    }
}
"#;

const FINAL_BODY: &str = r#"
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> part: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
var<workgroup> re: array<u32, 256>;
var<workgroup> head: array<u32, 512>;

struct Best { v: f32, i: u32, e: u32 };

fn reduce_best(tid: u32, v: f32, i: u32, e: u32) -> Best {
    rv[tid] = v;
    ri[tid] = i;
    re[tid] = e;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            if (better(rv[tid + s], ri[tid + s], rv[tid], ri[tid])) {
                rv[tid] = rv[tid + s];
                ri[tid] = ri[tid + s];
                re[tid] = re[tid + s];
            }
        }
        workgroupBarrier();
    }
    let b = Best(rv[0], ri[0], re[0]);
    workgroupBarrier();
    return b;
}

fn reduce_sum(tid: u32, v: f32) -> f32 {
    rv[tid] = v;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            rv[tid] = rv[tid] + rv[tid + s];
        }
        workgroupBarrier();
    }
    let r = rv[0];
    workgroupBarrier();
    return r;
}

fn pmeta(w: u32, n: u32) -> u32 {
    return part[w * STRIDE + 2u * KMAX + n];
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let np = params.n_parts;
    head[tid] = 0u;
    head[tid + 256u] = 0u;
    var mx = SENT;
    for (var w: u32 = tid; w < np; w = w + 256u) {
        mx = max(mx, bitcast<f32>(pmeta(w, 0u)));
    }
    let gmax = reduce_best(tid, mx, 0u, 0u).v;
    var sum_t: f32 = 0.0;
    var sum_1: f32 = 0.0;
    if ((params.flags & 1u) != 0u) {
        var a: f32 = 0.0;
        var b: f32 = 0.0;
        for (var w: u32 = tid; w < np; w = w + 256u) {
            let dm = bitcast<f32>(pmeta(w, 0u)) - gmax;
            a = a + bitcast<f32>(pmeta(w, 1u)) * exp(dm * params.inv_t);
            b = b + bitcast<f32>(pmeta(w, 2u)) * exp(dm);
        }
        sum_t = reduce_sum(tid, a);
        sum_1 = reduce_sum(tid, b);
    }
    var g_score: f32 = 0.0;
    var g_id: u32 = 0u;
    var g_logit: f32 = 0.0;
    if ((params.flags & 2u) != 0u) {
        var gs = SENT;
        var gi = NONE;
        for (var w: u32 = tid; w < np; w = w + 256u) {
            let sc = bitcast<f32>(pmeta(w, 3u));
            let id = pmeta(w, 4u);
            if (id != NONE && better(sc, id, gs, gi)) {
                gs = sc;
                gi = id;
            }
        }
        let g = reduce_best(tid, gs, gi, 0u);
        g_score = g.v;
        g_id = g.i;
        if (g.i != NONE) {
            g_logit = logits[g.i];
        }
    }
    workgroupBarrier();
    var n_out: u32 = 0u;
    for (var r: u32 = 0u; r < params.k; r = r + 1u) {
        var bv = SENT;
        var bi = NONE;
        var be = 0u;
        for (var w: u32 = tid; w < np; w = w + 256u) {
            let p = head[w];
            if (p < params.k) {
                let v = bitcast<f32>(part[w * STRIDE + p]);
                let id = part[w * STRIDE + KMAX + p];
                if (v > VALID && better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                    be = w;
                }
            }
        }
        let b = reduce_best(tid, bv, bi, be);
        if (b.v > VALID) {
            if (tid == 0u) {
                out[8u + r] = b.i;
                out[8u + KMAX + r] = bitcast<u32>(b.v);
                head[b.e] = head[b.e] + 1u;
            }
            n_out = r + 1u;
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out[0] = bitcast<u32>(gmax);
        out[1] = bitcast<u32>(sum_t);
        out[2] = bitcast<u32>(sum_1);
        out[3] = g_id;
        out[4] = bitcast<u32>(g_logit);
        out[5] = n_out;
        out[6] = bitcast<u32>(g_score);
        out[7] = 0u;
    }
}
"#;

/// WGSL of the stage-1 (per-part) kernel.
pub(crate) fn part_wgsl() -> String {
    format!("{COMMON}{PART_BODY}")
}

/// WGSL of the stage-2 (merge) kernel.
pub(crate) fn final_wgsl() -> String {
    format!("{COMMON}{FINAL_BODY}")
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    vocab: u32,
    k: u32,
    inv_t: f32,
    seed_lo: u32,
    seed_hi: u32,
    flags: u32,
    n_parts: u32,
    _p: u32,
}

/// What to compute for one row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SampleReq {
    /// `1 / T` the Gumbel scores and `sum_exp_t` use.
    pub inv_t: f32,
    pub seed: u64,
    /// Candidates wanted (`1` = greedy argmax only), at most [`SAMPLE_K`].
    pub k: usize,
    pub sums: bool,
    pub gumbel: bool,
}

impl SampleReq {
    /// Greedy argmax: the best token only.
    pub(crate) fn greedy() -> Self {
        Self { inv_t: 1.0, seed: 0, k: 1, sums: false, gumbel: false }
    }

    /// Full reduction for a sampled row.
    pub(crate) fn sampled(inv_t: f32, seed: u64) -> Self {
        Self { inv_t, seed, k: SAMPLE_K, sums: true, gumbel: true }
    }
}

/// Counter-based Gumbel noise `-ln E` of token `idx` (CPU mirror of the kernel's `gumbel_noise`).
#[cfg(test)]
pub(crate) fn gumbel_noise_ref(idx: u32, seed: u64) -> f32 {
    let hash2 = |a: u32, b: u32| -> u32 {
        let mut x = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_add(0x7F4A_7C15);
        x ^= x >> 16;
        x = x.wrapping_mul(0x85EB_CA6B);
        x ^= x >> 13;
        x = x.wrapping_mul(0xC2B2_AE35);
        x ^ (x >> 16)
    };
    let h = hash2(hash2(idx, seed as u32), (seed >> 32) as u32);
    let u = ((h >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
    -(-u.ln()).ln()
}

/// Pipelines and buffers of the two-stage sampler for one vocabulary size.
pub(crate) struct GpuSampler {
    part_pipe: wgpu::ComputePipeline,
    final_pipe: wgpu::ComputePipeline,
    part_layout: wgpu::BindGroupLayout,
    final_layout: wgpu::BindGroupLayout,
    part: wgpu::Buffer,
    out: wgpu::Buffer,
    staging: wgpu::Buffer,
    p1: wgpu::Buffer,
    p2: wgpu::Buffer,
    vocab: usize,
}

impl GpuSampler {
    /// Whether a `vocab`-wide row can be reduced (parts fit the merge, row fits one binding).
    pub(crate) fn supports(vocab: usize, max_binding: u64) -> bool {
        vocab > 0 && vocab.div_ceil(SAMPLE_CHUNK) <= SAMPLE_MAX_PARTS && (vocab as u64) * 4 <= max_binding
    }

    pub(crate) fn new(device: &wgpu::Device, vocab: usize) -> Self {
        let entry = |b: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let part_layout =
            layout("samp-part", &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, rw)]);
        let final_layout = layout(
            "samp-final",
            &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro), entry(3, rw)],
        );
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = crate::device::create_module(
                device,
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) },
            );
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let storage = |label: &str, words: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (words * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            part_pipe: make("samp-part", &part_wgsl(), &part_layout),
            final_pipe: make("samp-final", &final_wgsl(), &final_layout),
            part_layout,
            final_layout,
            part: storage("samp_part", SAMPLE_MAX_PARTS * SAMPLE_STRIDE),
            out: storage("samp_out", SAMPLE_STRIDE),
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("samp_staging"),
                size: (SAMPLE_STRIDE * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            p1: uniform("samp_p1"),
            p2: uniform("samp_p2"),
            vocab,
        }
    }

    /// Record both stages into `pass`. `logits` holds the row at offset 0. The parameter buffers
    /// are rewritten here, so call this at most once per queue submission.
    pub(crate) fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::ComputePass<'_>,
        logits: &wgpu::Buffer,
        req: &SampleReq,
    ) {
        let n_parts = self.vocab.div_ceil(SAMPLE_CHUNK);
        let params = Params {
            vocab: self.vocab as u32,
            k: req.k.clamp(1, SAMPLE_K) as u32,
            inv_t: req.inv_t,
            seed_lo: req.seed as u32,
            seed_hi: (req.seed >> 32) as u32,
            flags: if req.sums { FLAG_SUMS } else { 0 } | if req.gumbel { FLAG_GUMBEL } else { 0 },
            n_parts: n_parts as u32,
            _p: 0,
        };
        queue.write_buffer(&self.p1, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.p2, 0, bytemuck::bytes_of(&params));
        let row = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: logits,
            offset: 0,
            size: std::num::NonZeroU64::new((self.vocab * 4) as u64),
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("samp-part"),
            layout: &self.part_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.p1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: row.clone() },
                wgpu::BindGroupEntry { binding: 2, resource: self.part.as_entire_binding() },
            ],
        });
        let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("samp-final"),
            layout: &self.final_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.p2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: row },
                wgpu::BindGroupEntry { binding: 2, resource: self.part.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.out.as_entire_binding() },
            ],
        });
        pass.set_pipeline(&self.part_pipe);
        pass.set_bind_group(0, &bg1, &[]);
        pass.dispatch_workgroups(n_parts as u32, 1, 1);
        pass.set_pipeline(&self.final_pipe);
        pass.set_bind_group(0, &bg2, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Copy the result record into the mappable staging buffer (after the pass ended).
    pub(crate) fn copy_out(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(&self.out, 0, &self.staging, 0, (SAMPLE_STRIDE * 4) as u64);
    }

    /// Start mapping the staging record; `done` receives the map result.
    pub(crate) fn map_async(&self, done: impl FnOnce(Result<(), wgpu::BufferAsyncError>) + Send + 'static) {
        self.staging.slice(..).map_async(wgpu::MapMode::Read, done);
    }

    /// Decode and unmap the staging record once mapped.
    pub(crate) fn finish_read(&self) -> SampleCandidates {
        let words: Vec<u32> = bytemuck::cast_slice(&self.staging.slice(..).get_mapped_range()).to_vec();
        self.staging.unmap();
        parse_record(&words, self.vocab)
    }

    /// Map and decode synchronously (tests; the decoder maps it together with its other readbacks).
    #[cfg(test)]
    pub(crate) fn read_blocking(&self, device: &wgpu::Device) -> Result<SampleCandidates> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.map_async(move |r| {
            let _ = tx.send(r);
        });
        crate::profile::wait(device);
        rx.recv().context("map channel closed")?.context("mapping sample record")?;
        Ok(self.finish_read())
    }
}

/// Decode one output record (layout in the module docs of the kernels).
pub(crate) fn parse_record(w: &[u32], vocab: usize) -> SampleCandidates {
    let n = (w[5] as usize).min(SAMPLE_K);
    let f = |i: usize| f32::from_bits(w[i]);
    SampleCandidates {
        vocab: vocab as u32,
        max: f(0),
        sum_exp_t: f(1),
        sum_exp_1: f(2),
        gumbel_token: w[3],
        gumbel_logit: f(4),
        ids: w[8..8 + n].to_vec(),
        logits: (0..n).map(|i| f(8 + SAMPLE_K + i)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tllm_core::device_sample::{plan, reference_candidates, sample_candidates, DeviceSampling, Plan};
    use tllm_core::sampler::{sample, Rng, SamplingParams};

    #[test]
    fn sample_kernels_parse_and_validate_with_naga() {
        for (name, src) in [("part", part_wgsl()), ("final", final_wgsl())] {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }

    fn logits_for(vocab: usize, case: u64) -> Vec<f32> {
        let mut g = Rng::new(7000 + case);
        let mut v: Vec<f32> = (0..vocab).map(|_| (g.next_f32() * 2.0 - 1.0) * 6.0).collect();
        // A few exact ties across part boundaries (lowest id must win) and a duplicated maximum.
        if vocab > 3000 {
            v[5] = 9.5;
            v[1500] = 9.5;
            v[2999] = 9.5;
            v[3000] = 9.25;
            v[1024] = 9.25;
        }
        v
    }

    fn run(
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        s: &GpuSampler,
        buf: &wgpu::Buffer,
        req: &SampleReq,
    ) -> SampleCandidates {
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            s.encode(dev, queue, &mut pass, buf, req);
        }
        s.copy_out(&mut enc);
        crate::profile::submit(queue, enc.finish());
        s.read_blocking(dev).unwrap()
    }

    #[test]
    fn gpu_argmax_and_topk_match_cpu() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_info, dev, queue) = crate::device::open_device(None).unwrap();
        for (case, vocab) in [(0u64, 5000usize), (1, 151_936), (2, 100), (3, 1024), (4, 70)] {
            let logits = logits_for(vocab, case);
            let buf = crate::gpu_decode::f32_buf(&dev, "logits", &logits);
            let s = GpuSampler::new(&dev, vocab);
            let seed = 0xDEAD_BEEF_1234_5678u64 ^ case;
            let inv_t = 1.0 / 0.8;

            // Greedy: argmax, ties to the lowest id.
            let g = run(&dev, &queue, &s, &buf, &SampleReq::greedy());
            let want = reference_candidates(&logits, 1.0, 1, |_| 0.0);
            assert_eq!(g.ids, want.ids, "greedy id (vocab {vocab})");
            assert_eq!(g.logits, want.logits, "greedy logit (vocab {vocab})");

            // Sampling reduction against the CPU reference with the same noise.
            let c = run(&dev, &queue, &s, &buf, &SampleReq::sampled(inv_t, seed));
            let n_ref = SAMPLE_K.min(vocab);
            let r = reference_candidates(&logits, inv_t, n_ref, |j| gumbel_noise_ref(j as u32, seed));
            assert_eq!(c.ids, r.ids, "top-k ids (vocab {vocab})");
            assert_eq!(c.logits, r.logits, "top-k logits (vocab {vocab})");
            assert_eq!(c.max, r.max);
            assert!((c.sum_exp_t / r.sum_exp_t - 1.0).abs() < 1e-3, "sum_exp_t {} vs {}", c.sum_exp_t, r.sum_exp_t);
            assert!((c.sum_exp_1 / r.sum_exp_1 - 1.0).abs() < 1e-3, "sum_exp_1 {} vs {}", c.sum_exp_1, r.sum_exp_1);
            // The Gumbel winner agrees unless two scores are within float noise of each other.
            if c.gumbel_token != r.gumbel_token {
                let sc = |j: u32| logits[j as usize] * inv_t + gumbel_noise_ref(j, seed);
                assert!(
                    (sc(c.gumbel_token) - sc(r.gumbel_token)).abs() < 1e-3,
                    "gumbel winner {} vs {}",
                    c.gumbel_token,
                    r.gumbel_token
                );
            }
            assert_eq!(c.gumbel_logit, logits[c.gumbel_token as usize]);
        }
    }

    /// Tokens sampled from GPU candidates equal tokens sampled from the full-logits row when the
    /// request is deterministic given the candidates (top-k prefix), and follow the same
    /// distribution support otherwise.
    #[test]
    fn gpu_candidates_sample_like_full_logits() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_info, dev, queue) = crate::device::open_device(None).unwrap();
        let vocab = 20_000usize;
        let logits = logits_for(vocab, 9);
        let buf = crate::gpu_decode::f32_buf(&dev, "logits", &logits);
        let s = GpuSampler::new(&dev, vocab);

        // Greedy rows: identical token.
        let p = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
        let mut rng = Rng::new(1);
        let full = sample(&mut logits.clone(), &p, &[], &mut rng);
        let c = run(&dev, &queue, &s, &buf, &SampleReq::greedy());
        assert_eq!(c.ids[0], full.token);

        // top_k = 1 with temperature is greedy too; top_k <= 64 draws inside the prefix and the
        // host has the same support as the full path.
        let p = SamplingParams { temperature: 0.7, top_k: 8, ..SamplingParams::default() };
        let mut rng = Rng::new(2);
        let ds = DeviceSampling::for_params(&p, &mut rng).expect("device sampling eligible");
        let c = run(&dev, &queue, &s, &buf, &SampleReq::sampled(ds.inv_temperature(), ds.seed));
        assert!(matches!(plan(&c, &ds), Some(Plan::Prefix { n: 8, .. })));
        let top8: Vec<u32> = c.ids[..8].to_vec();
        for i in 0..200 {
            let got = sample_candidates(&c, &ds, &mut Rng::new(100 + i)).unwrap();
            assert!(top8.contains(&got.token), "top-k sample {} outside the top 8", got.token);
            let full = sample(&mut logits.clone(), &p, &[], &mut Rng::new(100 + i));
            assert!(top8.contains(&full.token));
        }

        // Unfiltered sampling uses the device Gumbel winner, an exact sample of softmax(l / T):
        // different seeds give different tokens, concentrated on the high-logit region.
        let p = SamplingParams { temperature: 0.3, ..SamplingParams::default() };
        let mut seen = std::collections::HashSet::new();
        for i in 0..30u64 {
            let ds = DeviceSampling::for_params(&p, &mut Rng::new(i)).unwrap();
            let c = run(&dev, &queue, &s, &buf, &SampleReq::sampled(ds.inv_temperature(), ds.seed));
            let got = sample_candidates(&c, &ds, &mut Rng::new(0)).unwrap();
            assert_eq!(got.token, c.gumbel_token);
            seen.insert(got.token);
        }
        assert!(seen.len() > 1, "gumbel winner never varied with the seed");
    }
}
