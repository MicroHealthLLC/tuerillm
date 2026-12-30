//! Dory2.0 GPU kernels for the resident decode/prefill/verify graph: loop-conditioning FiLM / gate application, the
//! loop-seam state blend and the Gated DeltaProduct input gather. The delta-rule recurrence itself, its conv, L2 norm
//! and gated norm are the extended Gated DeltaNet kernels of `gpu_decode.rs` (`DN_*_WGSL`).
//!
//! The CPU reference is `cpu/dory2.rs`; conditioning vectors (`scale | shift | gate | adapter_gate` per layer and loop,
//! the loop seam vectors, `state_update` bias and `softplus(state_alpha)`) come from the same per-`K` table, uploaded
//! as one storage buffer that the kernels index by float offset.

use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use super::{Pipes, Rec};

/// Pack the three Gated DeltaProduct projections `v [t][m*vd]`, `k [t][m*kd]`, `q [t][kd]` into the conv input
/// `[t][v | k | q]` (`cd = m*vd + m*kd + kd` floats per token).
pub const DP_GATHER_WGSL: &str = r#"
struct Params {
    n_tok: u32,
    nv: u32,
    nk: u32,
    nq: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let cd = p.nv + p.nk + p.nq;
    let t = wg.y;
    let c = wg.x * 256u + lid.x;
    if (c >= cd || t >= p.n_tok) {
        return;
    }
    var x: f32;
    if (c < p.nv) {
        x = v[t * p.nv + c];
    } else if (c < p.nv + p.nk) {
        x = k[t * p.nk + (c - p.nv)];
    } else {
        x = q[t * p.nq + (c - p.nv - p.nk)];
    }
    o[t * cd + c] = x;
}
"#;

/// `y[t][i] = y[t][i] * tab[os + i] + tab[ob + i]` (either term skipped when its offset is `0xffffffff`): the FiLM
/// modulation, the adapter gate and the branch gate of the loop conditioning.
pub const FILM_WGSL: &str = r#"
struct Params {
    len: u32,
    dim: u32,
    os: u32,
    ob: u32,
    wg_x: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> tab: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let c = i % p.dim;
    var v = y[i];
    if (p.os != 0xffffffffu) {
        v = v * tab[p.os + c];
    }
    if (p.ob != 0xffffffffu) {
        v = v + tab[p.ob + c];
    }
    y[i] = v;
}
"#;

/// `y[t][i] += a[t][i] * tab[off + i]` (the loop-entry input mixing `input_h * input_mix(c)`).
pub const MULVEC_ADD_WGSL: &str = r#"
struct Params {
    len: u32,
    dim: u32,
    off: u32,
    wg_x: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> tab: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    y[i] = y[i] + a[i] * tab[p.off + (i % p.dim)];
}
"#;

/// Loop-exit state blend: `beta = sigmoid(lin + bias) * alpha_sp;  new = state + beta * (cur - state);
/// state += (new - state) * gate`, i.e. `state += gate * beta * (cur - state)`. `bias` / `alpha_sp` / `gate` are read
/// at `ob` / `oa` / `og` of `tab`.
pub const STATE_UPDATE_WGSL: &str = r#"
struct Params {
    len: u32,
    dim: u32,
    ob: u32,
    oa: u32,
    og: u32,
    wg_x: u32,
    _p0: u32,
    _p1: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read> cur: array<f32>;
@group(0) @binding(3) var<storage, read> lin: array<f32>;
@group(0) @binding(4) var<storage, read> tab: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * p.wg_x + wg.x) * 256u + lid.x;
    if (i >= p.len) {
        return;
    }
    let c = i % p.dim;
    let beta = (1.0 / (1.0 + exp(-(lin[i] + tab[p.ob + c])))) * tab[p.oa + c];
    let s = state[i];
    let ns = s + beta * (cur[i] - s);
    state[i] = s + (ns - s) * tab[p.og + c];
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    n_tok: u32,
    nv: u32,
    nk: u32,
    nq: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FilmParams {
    len: u32,
    dim: u32,
    os: u32,
    ob: u32,
    wg_x: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MulvecParams {
    len: u32,
    dim: u32,
    off: u32,
    wg_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StateParams {
    len: u32,
    dim: u32,
    ob: u32,
    oa: u32,
    og: u32,
    wg_x: u32,
    _p0: u32,
    _p1: u32,
}

/// "No term" offset of [`FILM_WGSL`].
pub(super) const NONE: u32 = u32::MAX;

pub(super) struct DoryPipes {
    gather: wgpu::ComputePipeline,
    film: wgpu::ComputePipeline,
    mulvec: wgpu::ComputePipeline,
    state: wgpu::ComputePipeline,
    l_gather: wgpu::BindGroupLayout,
    l_film: wgpu::BindGroupLayout,
    l_mulvec: wgpu::BindGroupLayout,
    l_state: wgpu::BindGroupLayout,
}

impl DoryPipes {
    /// Register the kernel names the profiler reports (`group/kernel`, keyed by pipeline address).
    pub(super) fn names(&self, out: &mut std::collections::HashMap<usize, String>) {
        let mut add = |p: &wgpu::ComputePipeline, n: &str| {
            out.insert(p as *const wgpu::ComputePipeline as usize, n.to_owned());
        };
        add(&self.gather, "gdp/gather");
        add(&self.film, "loop/film");
        add(&self.mulvec, "loop/mulvec_add");
        add(&self.state, "loop/state_update");
    }

    pub(super) fn new(device: &wgpu::Device, p: &Pipes) -> Self {
        let sto = |b, ro| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: ro },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uni = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let make = |label: &str, wgsl: &str, l: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[l],
                push_constant_ranges: &[],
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
        let _ = p;
        let l_gather = layout("dory-gather", &[uni, sto(1, true), sto(2, true), sto(3, true), sto(4, false)]);
        let l_film = layout("dory-film", &[uni, sto(1, false), sto(2, true)]);
        let l_mulvec = layout("dory-mulvec", &[uni, sto(1, false), sto(2, true), sto(3, true)]);
        let l_state = layout("dory-state", &[uni, sto(1, false), sto(2, true), sto(3, true), sto(4, true)]);
        Self {
            gather: make("dory-gather", DP_GATHER_WGSL, &l_gather),
            film: make("dory-film", FILM_WGSL, &l_film),
            mulvec: make("dory-mulvec", MULVEC_ADD_WGSL, &l_mulvec),
            state: make("dory-state", STATE_UPDATE_WGSL, &l_state),
            l_gather,
            l_film,
            l_mulvec,
            l_state,
        }
    }

    /// `[v | k | q]` gather for `n_tok` tokens (`nv`, `nk`, `nq` floats per token of each part).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gather(
        &self,
        r: &mut Rec,
        v: &wgpu::Buffer,
        k: &wgpu::Buffer,
        q: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_tok: usize,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (nv, nk, nq) = dims;
        let prm = GatherParams { n_tok: n_tok as u32, nv: nv as u32, nk: nk as u32, nq: nq as u32 };
        let cd = (nv + nk + nq) as u32;
        r.dispatch(
            &self.gather,
            &self.l_gather,
            &[v, k, q, out],
            bytemuck::bytes_of(&prm),
            (cd.div_ceil(256), n_tok as u32, 1),
        )
    }

    /// `y = y * tab[os..] + tab[ob..]` over `rows` rows of `dim` floats.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn film(
        &self,
        r: &mut Rec,
        y: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        os: Option<usize>,
        ob: Option<usize>,
    ) -> Result<()> {
        let len = rows * dim;
        let g = r.elem_groups(len);
        let prm = FilmParams {
            len: len as u32,
            dim: dim as u32,
            os: os.map_or(NONE, |o| o as u32),
            ob: ob.map_or(NONE, |o| o as u32),
            wg_x: g.0,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        r.dispatch(&self.film, &self.l_film, &[y, tab], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// `y += a * tab[off..]` over `rows` rows of `dim` floats.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mulvec_add(
        &self,
        r: &mut Rec,
        y: &wgpu::Buffer,
        a: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        off: usize,
    ) -> Result<()> {
        let len = rows * dim;
        let g = r.elem_groups(len);
        let prm = MulvecParams { len: len as u32, dim: dim as u32, off: off as u32, wg_x: g.0 };
        r.dispatch(&self.mulvec, &self.l_mulvec, &[y, a, tab], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }

    /// The loop-exit blend (see [`STATE_UPDATE_WGSL`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn state_update(
        &self,
        r: &mut Rec,
        state: &wgpu::Buffer,
        cur: &wgpu::Buffer,
        lin: &wgpu::Buffer,
        tab: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        offs: (usize, usize, usize),
    ) -> Result<()> {
        let len = rows * dim;
        let g = r.elem_groups(len);
        let prm = StateParams {
            len: len as u32,
            dim: dim as u32,
            ob: offs.0 as u32,
            oa: offs.1 as u32,
            og: offs.2 as u32,
            wg_x: g.0,
            _p0: 0,
            _p1: 0,
        };
        r.dispatch(&self.state, &self.l_state, &[state, cur, lin, tab], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dory_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("DP_GATHER_WGSL", DP_GATHER_WGSL),
            ("FILM_WGSL", FILM_WGSL),
            ("MULVEC_ADD_WGSL", MULVEC_ADD_WGSL),
            ("STATE_UPDATE_WGSL", STATE_UPDATE_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }
}
