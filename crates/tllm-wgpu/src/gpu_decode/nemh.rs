//! Nemotron-H decode/prefill fusions for the resident GPU graph (fewer dispatches per token; fewer bytes
//! moved per MoE layer). Everything here is specific to the hybrid Mamba-2 / attention / ungated
//! squared-ReLU MoE stack and is only used when the layer pattern allows it (see [`super::GpuDecoder`]).
//!
//! Techniques (all proven elsewhere, ported to WGSL):
//! - residual add fused into the next block's RMSNorm ([`NEMH_ADD_RMS_WGSL`]), as llama.cpp's
//!   `ggml_fuse_add_rms_norm` / the CUDA server's `add_rms` kernels;
//! - router + per-slot `MUL_MAT_ID` job tables in one dispatch ([`nemh_route_jobs_wgsl`]);
//! - expert-grouped job tables for batches with indirect dispatch ([`NEMH_GROUP_JOBS_WGSL`]): each expert's
//!   weights are read once per 4 rows instead of once per `(token, expert)` slot (llama.cpp `mul_mat_id`
//!   grouping; the server's `nemh_moe_*` "each expert read once" design);
//! - one squared-ReLU pass over the routed and shared expert activations ([`NEMH_RELU2_DUAL_WGSL`]);
//! - top-k weighted combine + shared expert add in one kernel ([`NEMH_MOE_FINISH_WGSL`]).

use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use super::Rec;
use crate::moe_shaders::{MoeRouteParams, MOE_ROUTE_WGSL};
use crate::shaders::{tiled_workgroups, RmsNormParams};

/// `x += o; out = rmsnorm(x) * w`, one workgroup per row. `x` is updated in place (it is the residual stream).
pub const NEMH_ADD_RMS_WGSL: &str = r#"
struct Params {
    n_rows: u32,
    dim: u32,
    eps: f32,
    wg_x: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> o: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * params.wg_x + wg.x;
    if (row >= params.n_rows) {
        return;
    }
    let tid = lid.x;
    let dim = params.dim;
    let base = row * dim;

    var sum_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        let v = x[base + i] + o[base + i];
        x[base + i] = v;
        sum_sq = sum_sq + v * v;
        i = i + 256u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(smem[0] / f32(dim) + params.eps);
    var j: u32 = tid;
    while (j < dim) {
        out[base + j] = x[base + j] * inv_rms * w[j];
        j = j + 256u;
    }
}
"#;

/// Squared ReLU over two buffers at once (`a[0..len_a]` and `b[0..len_b]`): the shared expert's and the routed
/// experts' activations.
pub const NEMH_RELU2_DUAL_WGSL: &str = r#"
struct Params {
    len_a: u32,
    len_b: u32,
    wg_x: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i < params.len_a) {
        let v = max(a[i], 0.0);
        a[i] = v * v;
    } else if (i - params.len_a < params.len_b) {
        let j = i - params.len_a;
        let v = max(b[j], 0.0);
        b[j] = v * v;
    }
}
"#;

/// `out[r, d] = sum_k w[r, k] * expert_out[r * top_k + k, d] + shared[r, d]` (routed combine and the ungated
/// shared expert in one pass; `has_shared == 0` skips the shared term).
pub const NEMH_MOE_FINISH_WGSL: &str = r#"
struct Params {
    n_tokens: u32,
    hidden: u32,
    top_k: u32,
    wg_x: u32,
    has_shared: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> expert_out: array<f32>;
@group(0) @binding(2) var<storage, read> route_out: array<u32>;
@group(0) @binding(3) var<storage, read> shared_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    let total = params.n_tokens * params.hidden;
    if (idx >= total) {
        return;
    }
    let r = idx / params.hidden;
    let d = idx % params.hidden;
    var acc: f32 = select(0.0, shared_out[idx], params.has_shared != 0u);
    let slot_base = r * params.top_k;
    for (var k: u32 = 0u; k < params.top_k; k = k + 1u) {
        let slot = slot_base + k;
        let w = bitcast<f32>(route_out[slot * 2u + 1u]);
        acc = acc + w * expert_out[slot * params.hidden + d];
    }
    out[idx] = acc;
}
"#;

/// Expert-grouped `MUL_MAT_ID` job tables for batches (prefill / verify): slots are counted per expert and
/// packed up to 4 rows per job, so each expert's weights are read once per 4 rows. Also writes the two indirect
/// dispatch records (`[gx, gy, groups]` for the up and the down bank). One workgroup.
pub const NEMH_GROUP_JOBS_WGSL: &str = r#"
struct Params {
    n_slots: u32,
    top_k: u32,
    n_exp: u32,
    gx_up: u32,
    gy_up: u32,
    gx_dn: u32,
    gy_dn: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> route: array<u32>;
@group(0) @binding(2) var<storage, read_write> jobs_up: array<u32>;
@group(0) @binding(3) var<storage, read_write> jobs_dn: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;

var<workgroup> cnt: array<atomic<u32>, 1024>;
var<workgroup> fill: array<atomic<u32>, 1024>;
var<workgroup> goff: array<u32, 1024>;
var<workgroup> total: u32;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_exp = min(p.n_exp, 1024u);
    for (var e: u32 = tid; e < n_exp; e = e + 256u) {
        atomicStore(&cnt[e], 0u);
        atomicStore(&fill[e], 0u);
    }
    workgroupBarrier();
    for (var s: u32 = tid; s < p.n_slots; s = s + 256u) {
        atomicAdd(&cnt[min(route[s * 2u], 1023u)], 1u);
    }
    workgroupBarrier();
    if (tid == 0u) {
        var g: u32 = 0u;
        for (var e: u32 = 0u; e < n_exp; e = e + 1u) {
            goff[e] = g;
            g = g + (atomicLoad(&cnt[e]) + 3u) / 4u;
        }
        total = g;
        args[0] = p.gx_up;
        args[1] = p.gy_up;
        args[2] = g;
        args[3] = 0u;
        args[4] = p.gx_dn;
        args[5] = p.gy_dn;
        args[6] = g;
        args[7] = 0u;
    }
    workgroupBarrier();
    let g_total = total;
    for (var j: u32 = tid; j < g_total; j = j + 256u) {
        for (var z: u32 = 0u; z < 10u; z = z + 1u) {
            jobs_up[j * 10u + z] = 0u;
            jobs_dn[j * 10u + z] = 0u;
        }
    }
    storageBarrier();
    workgroupBarrier();
    for (var s: u32 = tid; s < p.n_slots; s = s + 256u) {
        let e = min(route[s * 2u], 1023u);
        let k = atomicAdd(&fill[e], 1u);
        let jb = (goff[e] + k / 4u) * 10u;
        let lane = k % 4u;
        let nr = min(4u, atomicLoad(&cnt[e]) - (k / 4u) * 4u);
        jobs_up[jb] = e;
        jobs_up[jb + 1u] = nr;
        jobs_up[jb + 2u + lane] = s / p.top_k;
        jobs_up[jb + 6u + lane] = s;
        jobs_dn[jb] = e;
        jobs_dn[jb + 1u] = nr;
        jobs_dn[jb + 2u + lane] = s;
        jobs_dn[jb + 6u + lane] = s;
    }
}
"#;

/// [`MOE_ROUTE_WGSL`] plus one `MUL_MAT_ID` job per slot for both banks (up: `x_row = token`, down:
/// `x_row = slot`), so decode needs no separate job packing. Bindings: `uniform, logits, bias, route_out,
/// jobs_up, jobs_dn`.
pub fn nemh_route_jobs_wgsl() -> String {
    let decl = "@group(0) @binding(3) var<storage, read_write> route_out: array<u32>;";
    assert!(MOE_ROUTE_WGSL.contains(decl));
    let src = MOE_ROUTE_WGSL.replace(
        decl,
        &format!(
            "{decl}\n@group(0) @binding(4) var<storage, read_write> jobs_up: array<u32>;\n\
             @group(0) @binding(5) var<storage, read_write> jobs_dn: array<u32>;"
        ),
    );
    // The final top-k loop runs in the `tid == 0` block; append the job records at its end.
    let tail = "\n    }\n}\n";
    let at = src.rfind(tail).expect("route kernel tail");
    let jobs = r#"
        for (var k: u32 = 0u; k < top_k; k = k + 1u) {
            let slot = r * params.top_k + k;
            let e = route_out[out_base + k * 2u];
            let jb = slot * 10u;
            jobs_up[jb] = e;
            jobs_up[jb + 1u] = 1u;
            jobs_up[jb + 2u] = r;
            jobs_up[jb + 6u] = slot;
            jobs_dn[jb] = e;
            jobs_dn[jb + 1u] = 1u;
            jobs_dn[jb + 2u] = slot;
            jobs_dn[jb + 6u] = slot;
        }"#;
    format!("{}{}{}", &src[..at], jobs, &src[at..])
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Relu2DualParams {
    len_a: u32,
    len_b: u32,
    wg_x: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FinishParams {
    n_tokens: u32,
    hidden: u32,
    top_k: u32,
    wg_x: u32,
    has_shared: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Compiled Nemotron-H fusion pipelines.
pub(super) struct NemhPipes {
    add_rms: wgpu::ComputePipeline,
    relu2_dual: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    group_jobs: wgpu::ComputePipeline,
    route_jobs: wgpu::ComputePipeline,
    l_add_rms: wgpu::BindGroupLayout,
    l_relu2_dual: wgpu::BindGroupLayout,
    l_finish: wgpu::BindGroupLayout,
    l_group_jobs: wgpu::BindGroupLayout,
    l_route_jobs: wgpu::BindGroupLayout,
}

/// All sources by name (for the Naga validation test).
#[cfg(test)]
pub(super) fn all_sources() -> Vec<(&'static str, String)> {
    vec![
        ("NEMH_ADD_RMS_WGSL", NEMH_ADD_RMS_WGSL.to_owned()),
        ("NEMH_RELU2_DUAL_WGSL", NEMH_RELU2_DUAL_WGSL.to_owned()),
        ("NEMH_MOE_FINISH_WGSL", NEMH_MOE_FINISH_WGSL.to_owned()),
        ("NEMH_GROUP_JOBS_WGSL", NEMH_GROUP_JOBS_WGSL.to_owned()),
        ("nemh_route_jobs_wgsl", nemh_route_jobs_wgsl()),
    ]
}

impl NemhPipes {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        // `spec`: one char per binding after the uniform at 0: `r` read-only / `w` read-write storage.
        let layout = |label: &str, spec: &str| {
            let mut entries = vec![wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }];
            for (i, c) in spec.chars().enumerate() {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: i as u32 + 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: c == 'r' },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
        };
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
        let l_add_rms = layout("nemh-add-rms", "wrrw");
        let l_relu2_dual = layout("nemh-relu2-dual", "ww");
        let l_finish = layout("nemh-moe-finish", "rrrw");
        let l_group_jobs = layout("nemh-group-jobs", "rwww");
        let l_route_jobs = layout("nemh-route-jobs", "rrwww");
        Self {
            add_rms: make("nemh-add-rms", NEMH_ADD_RMS_WGSL, &l_add_rms),
            relu2_dual: make("nemh-relu2-dual", NEMH_RELU2_DUAL_WGSL, &l_relu2_dual),
            finish: make("nemh-moe-finish", NEMH_MOE_FINISH_WGSL, &l_finish),
            group_jobs: make("nemh-group-jobs", NEMH_GROUP_JOBS_WGSL, &l_group_jobs),
            route_jobs: make("nemh-route-jobs", &nemh_route_jobs_wgsl(), &l_route_jobs),
            l_add_rms,
            l_relu2_dual,
            l_finish,
            l_group_jobs,
            l_route_jobs,
        }
    }

    pub(super) fn names(&self, out: &mut std::collections::HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.add_rms, "norm/nemh_add_rms");
        add(&self.relu2_dual, "elem/nemh_relu2_dual");
        add(&self.finish, "moe/nemh_finish");
        add(&self.group_jobs, "moe/nemh_group_jobs");
        add(&self.route_jobs, "moe/nemh_route_jobs");
    }

    /// `x += o; out = rmsnorm(x) * w` for `rows` rows of `dim`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_rms(
        &self,
        r: &mut Rec,
        x: &wgpu::Buffer,
        o: &wgpu::Buffer,
        w: &wgpu::Buffer,
        out: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let (gx, gy) = tiled_workgroups(rows as u32, r.max_wg);
        let prm = RmsNormParams { n_rows: rows as u32, dim: dim as u32, eps, wg_x: gx };
        r.dispatch(&self.add_rms, &self.l_add_rms, &[x, o, w, out], bytemuck::bytes_of(&prm), (gx, gy, 1))
    }

    pub(super) fn relu2_dual(
        &self,
        r: &mut Rec,
        a: &wgpu::Buffer,
        len_a: usize,
        b: &wgpu::Buffer,
        len_b: usize,
    ) -> Result<()> {
        let g = r.elem_groups(len_a + len_b);
        let prm = Relu2DualParams { len_a: len_a as u32, len_b: len_b as u32, wg_x: g.0, _p: 0 };
        r.dispatch(&self.relu2_dual, &self.l_relu2_dual, &[a, b], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// Routed combine plus (optionally) the shared expert output, into `out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &self,
        r: &mut Rec,
        expert_out: &wgpu::Buffer,
        route: &wgpu::Buffer,
        shared: Option<&wgpu::Buffer>,
        dummy: &wgpu::Buffer,
        out: &wgpu::Buffer,
        m: usize,
        hidden: usize,
        top_k: usize,
    ) -> Result<()> {
        let g = r.elem_groups(m * hidden);
        let prm = FinishParams {
            n_tokens: m as u32,
            hidden: hidden as u32,
            top_k: top_k as u32,
            wg_x: g.0,
            has_shared: u32::from(shared.is_some()),
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        r.dispatch(
            &self.finish,
            &self.l_finish,
            &[expert_out, route, shared.unwrap_or(dummy), out],
            bytemuck::bytes_of(&prm),
            (g.0, g.1, 1),
        )
    }

    /// Expert-grouped job tables and indirect dispatch records (`args`: 2 x 4 words).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn group_jobs(
        &self,
        r: &mut Rec,
        route: &wgpu::Buffer,
        jobs_up: &wgpu::Buffer,
        jobs_dn: &wgpu::Buffer,
        args: &wgpu::Buffer,
        n_slots: usize,
        top_k: usize,
        n_experts: usize,
        up_groups: (u32, u32),
        dn_groups: (u32, u32),
    ) -> Result<()> {
        let prm =
            [n_slots as u32, top_k as u32, n_experts as u32, up_groups.0, up_groups.1, dn_groups.0, dn_groups.1, 0u32];
        r.dispatch(
            &self.group_jobs,
            &self.l_group_jobs,
            &[route, jobs_up, jobs_dn, args],
            bytemuck::bytes_of(&prm),
            (1, 1, 1),
        )
    }

    /// Router top-k plus per-slot job tables.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_jobs(
        &self,
        r: &mut Rec,
        prm: &MoeRouteParams,
        logits: &wgpu::Buffer,
        bias: &wgpu::Buffer,
        route: &wgpu::Buffer,
        jobs_up: &wgpu::Buffer,
        jobs_dn: &wgpu::Buffer,
        m: usize,
    ) -> Result<()> {
        r.dispatch(
            &self.route_jobs,
            &self.l_route_jobs,
            &[logits, bias, route, jobs_up, jobs_dn],
            bytemuck::bytes_of(prm),
            (m as u32, 1, 1),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_shaders::MoePackJobsParams;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 10000.0 - 1.0
        }
    }

    fn buf(device: &wgpu::Device, queue: &wgpu::Queue, words: &[u32]) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("t"),
            size: (words.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b, 0, bytemuck::cast_slice(words));
        b
    }

    fn fbuf(device: &wgpu::Device, queue: &wgpu::Queue, v: &[f32]) -> wgpu::Buffer {
        buf(device, queue, bytemuck::cast_slice(v))
    }

    fn read(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, n: usize) -> Vec<u32> {
        let st = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb"),
            size: (n * 4).max(4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &st, 0, (n * 4) as u64);
        queue.submit([enc.finish()]);
        st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let v: Vec<u32> = bytemuck::cast_slice(&st.slice(..).get_mapped_range()).to_vec();
        v
    }

    fn with_rec<F: FnOnce(&mut Rec)>(device: &wgpu::Device, queue: &wgpu::Queue, f: F) {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("p"),
            size: super::super::PARAM_SLOT * 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let pass = enc.begin_compute_pass(&Default::default()).forget_lifetime();
            let mut r = Rec {
                device,
                queue,
                params: &params,
                pass: Some(pass),
                slot: 0,
                max_wg: 65535,
                enc: None,
                timer: None,
            };
            f(&mut r);
        }
        queue.submit([enc.finish()]);
    }

    /// Fused router + jobs == router then `pack_jobs`; expert-grouped jobs cover every slot exactly once.
    #[test]
    fn route_jobs_and_group_jobs_cover_every_slot() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_, device, queue) = crate::device::open_device(None).unwrap();
        let nemh = NemhPipes::new(&device);
        let accel_pipes = crate::shaders::WgpuComputePipelines::compile_with(&device, false);
        let pl = &accel_pipes.moe;
        let (n_exp, top_k) = (23usize, 6usize);
        for m in [1usize, 2, 5, 17, 64] {
            let mut rng = Lcg(77 + m as u64);
            let logits: Vec<f32> = (0..m * n_exp).map(|_| rng.f() * 3.0).collect();
            let bias: Vec<f32> = (0..n_exp).map(|_| rng.f() * 0.1).collect();
            let n_slots = m * top_k;
            let (b_logits, b_bias) = (fbuf(&device, &queue, &logits), fbuf(&device, &queue, &bias));
            let b_route = buf(&device, &queue, &vec![0u32; n_slots * 2]);
            let b_up = buf(&device, &queue, &vec![0xdead_beefu32; n_slots * 10]);
            let b_dn = buf(&device, &queue, &vec![0xdead_beefu32; n_slots * 10]);
            let prm = MoeRouteParams {
                n_tokens: m as u32,
                n_experts: n_exp as u32,
                top_k: top_k as u32,
                use_sigmoid: 0,
                norm_weights: 1,
                has_bias: 1,
                weights_scale: 2.5,
                _p: 0,
            };
            with_rec(&device, &queue, |r| {
                nemh.route_jobs(r, &prm, &b_logits, &b_bias, &b_route, &b_up, &b_dn, m).unwrap();
            });
            let route = read(&device, &queue, &b_route, n_slots * 2);
            let up = read(&device, &queue, &b_up, n_slots * 10);
            let dn = read(&device, &queue, &b_dn, n_slots * 10);
            for slot in 0..n_slots {
                let e = route[slot * 2];
                assert!((e as usize) < n_exp);
                assert_eq!(&up[slot * 10..slot * 10 + 2], &[e, 1], "m={m} slot={slot}");
                assert_eq!((up[slot * 10 + 2], up[slot * 10 + 6]), ((slot / top_k) as u32, slot as u32));
                assert_eq!(&dn[slot * 10..slot * 10 + 2], &[e, 1]);
                assert_eq!((dn[slot * 10 + 2], dn[slot * 10 + 6]), (slot as u32, slot as u32));
            }
            // Same job table as the generic packer.
            let b_ref = buf(&device, &queue, &vec![0u32; n_slots * 10]);
            let pj = MoePackJobsParams { n_tokens: m as u32, top_k: top_k as u32, mode: 0, _p: 0 };
            with_rec(&device, &queue, |r| {
                r.dispatch(
                    &pl.pack_jobs,
                    &pl.layout_ro_rw,
                    &[&b_route, &b_ref],
                    bytemuck::bytes_of(&pj),
                    ((n_slots as u32).div_ceil(64), 1, 1),
                )
                .unwrap();
            });
            let refj = read(&device, &queue, &b_ref, n_slots * 10);
            for slot in 0..n_slots {
                assert_eq!(&refj[slot * 10..slot * 10 + 3], &up[slot * 10..slot * 10 + 3]);
                assert_eq!(refj[slot * 10 + 6], up[slot * 10 + 6]);
            }

            // Expert-grouped tables.
            let b_args = buf(&device, &queue, &[0u32; 8]);
            with_rec(&device, &queue, |r| {
                nemh.group_jobs(r, &b_route, &b_up, &b_dn, &b_args, n_slots, top_k, n_exp, (3, 5), (7, 11)).unwrap();
            });
            let args = read(&device, &queue, &b_args, 8);
            let groups = args[2] as usize;
            assert_eq!((args[0], args[1], args[4], args[5], args[6]), (3, 5, 7, 11, args[2]));
            assert!(groups >= 1 && groups <= n_slots);
            let up = read(&device, &queue, &b_up, n_slots * 10);
            let dn = read(&device, &queue, &b_dn, n_slots * 10);
            let mut seen = vec![false; n_slots];
            for g in 0..groups {
                let (e, nr) = (up[g * 10], up[g * 10 + 1] as usize);
                assert!((1..=4).contains(&nr));
                assert_eq!((dn[g * 10], dn[g * 10 + 1] as usize), (e, nr));
                for l in 0..nr {
                    let slot = up[g * 10 + 6 + l] as usize;
                    assert!(!seen[slot], "slot {slot} listed twice");
                    seen[slot] = true;
                    assert_eq!(route[slot * 2], e, "slot {slot} routed to a different expert");
                    assert_eq!(up[g * 10 + 2 + l] as usize, slot / top_k);
                    assert_eq!((dn[g * 10 + 2 + l] as usize, dn[g * 10 + 6 + l] as usize), (slot, slot));
                }
            }
            assert!(seen.iter().all(|&b| b), "m={m}: some slot missing from the grouped jobs");
        }
    }

    /// `add_rms`, `relu2_dual` and `finish` against scalar references.
    #[test]
    fn add_rms_relu2_dual_and_finish_match_cpu() {
        if crate::device::probe_adapters().is_empty() {
            return;
        }
        let (_, device, queue) = crate::device::open_device(None).unwrap();
        let nemh = NemhPipes::new(&device);
        let f = |u: Vec<u32>| -> Vec<f32> { bytemuck::cast_slice(&u).to_vec() };
        let mut rng = Lcg(5);
        let (rows, dim, eps) = (3usize, 2688usize, 1e-5f32);
        let x: Vec<f32> = (0..rows * dim).map(|_| rng.f()).collect();
        let o: Vec<f32> = (0..rows * dim).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..dim).map(|_| rng.f() + 1.5).collect();
        let (bx, bo, bw) = (fbuf(&device, &queue, &x), fbuf(&device, &queue, &o), fbuf(&device, &queue, &w));
        let bout = fbuf(&device, &queue, &vec![0f32; rows * dim]);
        with_rec(&device, &queue, |r| nemh.add_rms(r, &bx, &bo, &bw, &bout, rows, dim, eps).unwrap());
        let (gx, gout) = (f(read(&device, &queue, &bx, rows * dim)), f(read(&device, &queue, &bout, rows * dim)));
        for r in 0..rows {
            let xs: Vec<f32> = (0..dim).map(|i| x[r * dim + i] + o[r * dim + i]).collect();
            let inv = 1.0 / (xs.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps).sqrt();
            for i in 0..dim {
                assert!((gx[r * dim + i] - xs[i]).abs() < 1e-6);
                assert!((gout[r * dim + i] - xs[i] * inv * w[i]).abs() < 1e-4, "row {r} col {i}");
            }
        }
        let (la, lb) = (700usize, 1301usize);
        let a: Vec<f32> = (0..la).map(|_| rng.f()).collect();
        let b: Vec<f32> = (0..lb).map(|_| rng.f()).collect();
        let (ba, bb) = (fbuf(&device, &queue, &a), fbuf(&device, &queue, &b));
        with_rec(&device, &queue, |r| nemh.relu2_dual(r, &ba, la, &bb, lb).unwrap());
        let (ga, gb) = (f(read(&device, &queue, &ba, la)), f(read(&device, &queue, &bb, lb)));
        for (g, v) in ga.iter().zip(&a).chain(gb.iter().zip(&b)) {
            assert!((g - v.max(0.0).powi(2)).abs() < 1e-6);
        }
        let (m, hidden, top_k) = (3usize, 70usize, 4usize);
        let fd: Vec<f32> = (0..m * top_k * hidden).map(|_| rng.f()).collect();
        let sh: Vec<f32> = (0..m * hidden).map(|_| rng.f()).collect();
        let mut route = Vec::new();
        let mut ws = Vec::new();
        for s in 0..m * top_k {
            let wv = rng.f();
            ws.push(wv);
            route.extend([s as u32 % 5, wv.to_bits()]);
        }
        let (bfd, bsh, broute) = (fbuf(&device, &queue, &fd), fbuf(&device, &queue, &sh), buf(&device, &queue, &route));
        let bo2 = fbuf(&device, &queue, &vec![0f32; m * hidden]);
        for with_shared in [true, false] {
            with_rec(&device, &queue, |r| {
                nemh.finish(r, &bfd, &broute, with_shared.then_some(&bsh), &bsh, &bo2, m, hidden, top_k).unwrap()
            });
            let got = f(read(&device, &queue, &bo2, m * hidden));
            for t in 0..m {
                for d in 0..hidden {
                    let mut e = if with_shared { sh[t * hidden + d] } else { 0.0 };
                    for k in 0..top_k {
                        e += ws[t * top_k + k] * fd[(t * top_k + k) * hidden + d];
                    }
                    assert!((got[t * hidden + d] - e).abs() < 1e-5);
                }
            }
        }
    }
}
