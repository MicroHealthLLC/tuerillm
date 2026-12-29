//! Nemotron-H GPU kernels for the resident decode/prefill/verify graph: the Mamba-2 selective-scan
//! mixer (causal conv1d + SiLU, selective scan, gated grouped RMS-norm) and the squared-ReLU activation.
//!
//! Math: `src/models/mamba-base.cpp::build_mamba2_layer` and `ggml_compute_forward_ssm_scan_f32`
//! (llama.cpp, MIT; see `THIRD_PARTY.md`); parallelization follows ggml-vulkan `ssm_scan.comp` /
//! ggml-metal `kernel_ssm_scan_f32_group` (one lane group per state row, reduction over `d_state`).
//! The CPU reference is `cpu/nemotron_h.rs`; the two share the state layout:
//! conv `[(d_conv - 1), conv_dim]` oldest row first, SSM `[n_head, head_dim, d_state]` with `d_state` fastest.
//!
//! The recurrent state lives only on the GPU ([`super::DnSeq`]); per-token checkpoints written during
//! verify chunks (`ck_on`) make speculative rollback a single buffer copy, exactly as for Gated DeltaNet.

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};

use super::{LayerBufs, Pipes, Rec, Scratch};

/// Causal depthwise conv1d + SiLU over the `xBC` slice of the `in_proj` output `[t][in_stride]`
/// (`in_off` = start of `xBC` in a row). Same state/checkpoint protocol as `DN_CONV_WGSL`.
pub const MAMBA_CONV_WGSL: &str = r#"
struct Params {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    in_stride: u32,
    in_off: u32,
    _p: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ck: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = wg.x * 256u + lid.x;
    if (c >= p.ch) {
        return;
    }
    let hist = p.k - 1u;
    let st = hist * p.ch;
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let cur = inp[t * p.in_stride + p.in_off + c];
        var acc = select(0.0, b[c], p.has_bias != 0u);
        for (var j: u32 = 0u; j < hist; j = j + 1u) {
            acc = acc + w[c * p.k + j] * state[j * p.ch + c];
        }
        acc = acc + w[c * p.k + hist] * cur;
        for (var j: u32 = 0u; j + 1u < hist; j = j + 1u) {
            state[j * p.ch + c] = state[(j + 1u) * p.ch + c];
        }
        state[(hist - 1u) * p.ch + c] = cur;
        y[t * p.ch + c] = acc / (1.0 + exp(-acc));
        if (p.ck_on != 0u) {
            for (var j: u32 = 0u; j < hist; j = j + 1u) {
                ck[(t + 1u) * st + j * p.ch + c] = state[j * p.ch + c];
            }
        }
    }
}
"#;

/// Mamba-2 selective scan. One workgroup = 4 state rows `(head h, row i)` of one head, 32 lanes per row,
/// each lane owning `d_state / 32` state elements; the `C . s` contraction is reduced across the lanes.
///   dt = softplus(dt_raw + dt_bias[h]);  dA = exp(dt * A[h]);  s <- s * dA + B_g * (x * dt)
///   y = sum_n s[n] * C_g[n] + D[h] * x            (g = h / (n_head / n_group))
/// `zx` is the `in_proj` output (`dt` at `dt_off` of each `zx_stride` row); `cv` the conv output
/// `[t][x (d_inner) | B (G*N) | C (G*N)]`; `adt = [A (H) | dt_bias (H) | D (H)]`. With `ck_on` the state after
/// token `t` is also written to checkpoint slot `t + 1`.
pub const MAMBA_SCAN_WGSL: &str = r#"
struct Params {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> zx: array<f32>;
@group(0) @binding(2) var<storage, read> cv: array<f32>;
@group(0) @binding(3) var<storage, read> adt: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> ck: array<f32>;

var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let lane = lid & 31u;
    let row = wg.x * 4u + (lid >> 5u);
    let h = row / p.head_dim;
    let g = h / max(p.n_head / p.n_group, 1u);
    let ds = p.d_state;
    let npt = ds / 32u;
    let total = p.n_head * p.head_dim * ds;
    let a_h = adt[h];
    let dtb = adt[p.n_head + h];
    let d_h = adt[2u * p.n_head + h];
    var st: array<f32, 8>;
    for (var q: u32 = 0u; q < npt; q = q + 1u) {
        st[q] = state[row * ds + lane + 32u * q];
    }
    for (var t: u32 = 0u; t < p.n_tok; t = t + 1u) {
        let dt_raw = zx[t * p.zx_stride + p.dt_off + h] + dtb;
        let dt = select(log(1.0 + exp(dt_raw)), dt_raw, dt_raw > 20.0);
        let da = exp(dt * a_h);
        let cb = t * p.conv_dim;
        let xv = cv[cb + row];
        let xdt = xv * dt;
        let bb = cb + p.d_inner + g * ds;
        let cc = cb + p.d_inner + p.n_group * ds + g * ds;
        var sum = 0.0;
        for (var q: u32 = 0u; q < npt; q = q + 1u) {
            let n = lane + 32u * q;
            let s = st[q] * da + cv[bb + n] * xdt;
            st[q] = s;
            sum = sum + s * cv[cc + n];
        }
        red[lid] = sum;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) {
                red[lid] = red[lid] + red[lid + off];
            }
            workgroupBarrier();
        }
        if (lane == 0u) {
            y[t * p.d_inner + row] = red[lid] + d_h * xv;
        }
        if (p.ck_on != 0u) {
            for (var q: u32 = 0u; q < npt; q = q + 1u) {
                ck[(t + 1u) * total + row * ds + lane + 32u * q] = st[q];
            }
        }
    }
    for (var q: u32 = 0u; q < npt; q = q + 1u) {
        state[row * ds + lane + 32u * q] = st[q];
    }
}
"#;

/// `out = rms_norm_group(y * silu(z)) * w` per `(token, group)` of `gsz = d_inner / n_group` channels
/// (`z` = first `d_inner` columns of each `zx_stride` row of the `in_proj` output). One workgroup per
/// `(token, group)`.
pub const MAMBA_GNORM_WGSL: &str = r#"
struct Params {
    gsz: u32,
    ng: u32,
    d_inner: u32,
    zx_stride: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> zx: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x / p.ng;
    let g = wg.x % p.ng;
    let by = t * p.d_inner + g * p.gsz;
    let bz = t * p.zx_stride + g * p.gsz;
    var ss = 0.0;
    for (var i: u32 = lid.x; i < p.gsz; i = i + 128u) {
        let zv = zx[bz + i];
        let v = y[by + i] * (zv / (1.0 + exp(-zv)));
        ss = ss + v * v;
    }
    red[lid.x] = ss;
    workgroupBarrier();
    for (var off: u32 = 64u; off > 0u; off = off >> 1u) {
        if (lid.x < off) {
            red[lid.x] = red[lid.x] + red[lid.x + off];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.gsz) + p.eps);
    for (var i: u32 = lid.x; i < p.gsz; i = i + 128u) {
        let zv = zx[bz + i];
        let v = y[by + i] * (zv / (1.0 + exp(-zv)));
        out[by + i] = v * inv * w[g * p.gsz + i];
    }
}
"#;

/// In-place squared ReLU: `a = max(a, 0)^2` (Nemotron-H routed and shared experts).
pub const RELU2_WGSL: &str = r#"
struct Params {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = (wg.y * params.wg_x + wg.x) * 256u + lid.x;
    if (i >= params.len) {
        return;
    }
    let v = max(a[i], 0.0);
    a[i] = v * v;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    ch: u32,
    k: u32,
    n_tok: u32,
    has_bias: u32,
    ck_on: u32,
    in_stride: u32,
    in_off: u32,
    _p: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanParams {
    n_head: u32,
    head_dim: u32,
    d_state: u32,
    n_group: u32,
    n_tok: u32,
    d_inner: u32,
    conv_dim: u32,
    zx_stride: u32,
    dt_off: u32,
    ck_on: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GnormParams {
    gsz: u32,
    ng: u32,
    d_inner: u32,
    zx_stride: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams1 {
    len: u32,
    wg_x: u32,
    _p1: u32,
    _p2: u32,
}

/// Compiled Nemotron-H pipelines (bind-group layouts are shared with the DeltaNet kernels).
pub(super) struct SsmPipes {
    conv: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    gnorm: wgpu::ComputePipeline,
    relu2: wgpu::ComputePipeline,
}

impl SsmPipes {
    pub(super) fn new(device: &wgpu::Device, p: &Pipes) -> Self {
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
        Self {
            // `uni, ro, ro, ro, rw, rw, rw` (shared with the DeltaNet conv layout).
            conv: make("dec-mamba-conv", MAMBA_CONV_WGSL, &p.l_dn_conv),
            scan: make("dec-mamba-scan", MAMBA_SCAN_WGSL, &p.l_dn_conv),
            // `uni, ro, ro, ro, rw`.
            gnorm: make("dec-mamba-gnorm", MAMBA_GNORM_WGSL, &p.l_attn),
            relu2: make("dec-relu2", RELU2_WGSL, &p.l_rw),
        }
    }

    /// In-place squared ReLU over `len` floats of `buf`.
    pub(super) fn relu2(&self, r: &mut Rec, p: &Pipes, buf: &wgpu::Buffer, len: usize) -> Result<()> {
        let g = r.elem_groups(len);
        let prm = ElemParams1 { len: len as u32, wg_x: g.0, _p1: 0, _p2: 0 };
        r.dispatch(&self.relu2, &p.l_rw, &[buf], bytemuck::bytes_of(&prm), (g.0, g.1, 1))
    }
}

/// Geometry and weights of one Mamba-2 layer for [`encode_mamba2`].
pub(super) struct MambaGeom<'a> {
    pub in_proj: &'a str,
    pub out_proj: &'a str,
    pub d_conv: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub n_group: usize,
    pub n_head: usize,
}

/// The `matmul` closure of `run_chunk`: `(rec, weight name, x, out, n_in, n_out, rows)`.
pub(super) type MatmulFn<'f> =
    dyn Fn(&mut Rec<'_>, &str, &wgpu::Buffer, &wgpu::Buffer, usize, usize, usize) -> Result<()> + 'f;

/// Record one Mamba-2 mixer for `m` tokens: `s.xn -> s.o` (the caller adds `s.o` to the residual).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mamba2(
    r: &mut Rec,
    p: &Pipes,
    ssm: &SsmPipes,
    s: &Scratch,
    lb: &LayerBufs,
    g: &MambaGeom,
    st_conv: &wgpu::Buffer,
    st_ssm: &wgpu::Buffer,
    ck_conv: Option<&wgpu::Buffer>,
    ck_ssm: Option<&wgpu::Buffer>,
    dummy_bias: &wgpu::Buffer,
    dummy_rw: &wgpu::Buffer,
    hidden: usize,
    eps: f32,
    m: usize,
    matmul: &MatmulFn,
) -> Result<()> {
    let (di, ds, ng, nh) = (g.d_inner, g.d_state, g.n_group, g.n_head);
    let conv_dim = di + 2 * ng * ds;
    let d_in_proj = 2 * di + 2 * ng * ds + nh;
    let hd = di / nh;
    // zxbcdt = in_proj(xn)  ->  s.dn_qkv [m, d_in_proj]
    matmul(r, g.in_proj, &s.xn, &s.dn_qkv, hidden, d_in_proj, m)?;
    let conv_w = lb.conv_w.as_ref().context("missing Mamba-2 conv weight buffer")?;
    let conv_b = lb.conv_b.as_ref().unwrap_or(dummy_bias);
    let cprm = ConvParams {
        ch: conv_dim as u32,
        k: g.d_conv as u32,
        n_tok: m as u32,
        has_bias: u32::from(lb.conv_b.is_some()),
        ck_on: u32::from(ck_conv.is_some()),
        in_stride: d_in_proj as u32,
        in_off: di as u32,
        _p: 0,
    };
    r.dispatch(
        &ssm.conv,
        &p.l_dn_conv,
        &[&s.dn_qkv, conv_w, conv_b, st_conv, &s.dn_c, ck_conv.unwrap_or(dummy_rw)],
        bytemuck::bytes_of(&cprm),
        ((conv_dim as u32).div_ceil(256), 1, 1),
    )?;
    let adt = lb.dn_adt.as_ref().context("missing Mamba-2 A/dt/D buffer")?;
    let sprm = ScanParams {
        n_head: nh as u32,
        head_dim: hd as u32,
        d_state: ds as u32,
        n_group: ng as u32,
        n_tok: m as u32,
        d_inner: di as u32,
        conv_dim: conv_dim as u32,
        zx_stride: d_in_proj as u32,
        dt_off: (2 * di + 2 * ng * ds) as u32,
        ck_on: u32::from(ck_ssm.is_some()),
        _p0: 0,
        _p1: 0,
    };
    r.dispatch(
        &ssm.scan,
        &p.l_dn_conv,
        &[&s.dn_qkv, &s.dn_c, adt, st_ssm, &s.dn_o, ck_ssm.unwrap_or(dummy_rw)],
        bytemuck::bytes_of(&sprm),
        ((nh * hd / 4) as u32, 1, 1),
    )?;
    let norm_w = lb.dn_norm_w.as_ref().context("missing Mamba-2 norm weight")?;
    let nprm = GnormParams {
        gsz: (di / ng) as u32,
        ng: ng as u32,
        d_inner: di as u32,
        zx_stride: d_in_proj as u32,
        eps,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    r.dispatch(
        &ssm.gnorm,
        &p.l_attn,
        &[&s.dn_o, &s.dn_qkv, norm_w, &s.dn_y],
        bytemuck::bytes_of(&nprm),
        ((m * ng) as u32, 1, 1),
    )?;
    matmul(r, g.out_proj, &s.dn_y, &s.o, di, hidden, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemotron_kernels_parse_and_validate_with_naga() {
        for (name, src) in [
            ("MAMBA_CONV_WGSL", MAMBA_CONV_WGSL),
            ("MAMBA_SCAN_WGSL", MAMBA_SCAN_WGSL),
            ("MAMBA_GNORM_WGSL", MAMBA_GNORM_WGSL),
            ("RELU2_WGSL", RELU2_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}:\n{}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }
}
