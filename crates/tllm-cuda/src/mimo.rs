//! Xiaomi MiMo-V2.x (`mimo2`) CUDA backend.
//!
//! Model definition: [`tllm_core::mimo2::Mimo2Config`] (port of llama.cpp `models/mimo2.cpp`). Everything except the routed
//! experts lives in VRAM; the experts (the bulk of a 309B / 1T checkpoint) stay in host memory and are read by the
//! expert kernels through **device-mapped pinned memory** (`cuMemHostRegister` of the GGUF mmap, zero-copy over PCIe),
//! addressed through per-layer device pointer tables. The router runs on the device (`mimo_route_f32`), so a decode step
//! has no host synchronisation inside a layer.
//!
//! Kernels: `tllm-kernels` `mimo.rs` (fused QKV split + RoPE + paged KV write, sink / sliding-window attention, sigmoid
//! router) and the pointer-table expert GEMVs of `q4_k.rs` (`q4_moe_upq_f32` / `q4_moe_down_q_f32`: dp4a `Q2_K` / `Q3_K`
//! gate and up, generic dequant for any other expert type).

use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{sys as cu, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use tllm_core::engine::{Backend, BackendInfo, ForwardItem, StepLogits};
use tllm_core::gpu::ComputeCap;
use tllm_core::mimo2::Mimo2Config;
use tllm_gguf::Gguf;

use crate::paged_kv::KvDtype;
use crate::ptx::{Kernels, KERNELS_PTX};
use crate::quant::{load_f32_vec, IsqMode, QuantWeight};

pub struct MimoLoadOpts {
    pub ordinal: usize,
    pub cc: ComputeCap,
    pub kv_bytes_budget: u64,
    pub kv_cache_dtype: String,
    pub kv_block_size: usize,
    pub max_context: usize,
    /// Tokens per forward batch (prefill chunk).
    pub max_rows: usize,
}

struct MimoKernels {
    prep: CudaFunction,
    attn: CudaFunction,
    route: CudaFunction,
    scale_add: CudaFunction,
    moe_upq: CudaFunction,
    moe_down: CudaFunction,
}

impl MimoKernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        // `TLLM_MIMO_PTX=<file>` loads these kernels from a freshly built PTX (kernel development).
        let src = match std::env::var("TLLM_MIMO_PTX") {
            Ok(p) => std::fs::read_to_string(&p).with_context(|| format!("TLLM_MIMO_PTX {p}"))?,
            Err(_) => KERNELS_PTX.to_string(),
        };
        let module = s.context().load_module(Ptx::from_src(src)).context("JIT-load MiMo PTX")?;
        let f = |n: &str| {
            module.load_function(n).with_context(|| {
                format!(
                    "kernel `{n}` missing from the embedded PTX: regenerate it with `crates/tllm-kernels/build-ptx.sh`"
                )
            })
        };
        Ok(Self {
            prep: f("mimo_prep_f32")?,
            attn: f("mimo_attn_f32")?,
            route: f("mimo_route_f32")?,
            scale_add: f("mimo_scale_add_f32")?,
            moe_upq: f("q4_moe_upq_f32")?,
            moe_down: f("q4_moe_down_q_f32")?,
        })
    }
}

fn cfg1(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

// ---------------------------------------------------------------------------------------------
// Host-mapped (zero-copy) memory for the routed experts
// ---------------------------------------------------------------------------------------------

/// Device-mapped host memory holding the routed experts. File-backed mmaps are registered in place when the
/// driver allows it; otherwise the range is copied into driver-pinned allocations. Dropping releases both
/// (declare before the `Gguf`).
struct HostRegistry {
    chunks: Vec<HostChunk>,
}

struct HostChunk {
    /// Source address inside the GGUF mmap.
    src: usize,
    len: usize,
    /// Pinned copy (`cuMemHostAlloc`) when in-place registration was unsupported.
    pinned: Option<usize>,
}

impl HostRegistry {
    const CHUNK: usize = 1 << 30;
    const OVERLAP: usize = 64 << 20;

    fn register(&mut self, bytes: &[u8]) -> Result<()> {
        let page = 4096usize;
        let start = bytes.as_ptr() as usize;
        ensure!(start.is_multiple_of(page), "mmap base is not page aligned");
        let mut off = 0usize;
        while off < bytes.len() {
            let len = Self::CHUNK.min(bytes.len() - off);
            let rlen = len.next_multiple_of(page);
            let p = (start + off) as *mut std::ffi::c_void;
            // SAFETY: `p..p+rlen` lies inside the (page-rounded) file mapping; read-only registration.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host registration of the GGUF mmap
            let r = unsafe {
                cu::cuMemHostRegister_v2(
                    p,
                    rlen,
                    cu::CU_MEMHOSTREGISTER_DEVICEMAP
                        | cu::CU_MEMHOSTREGISTER_PORTABLE
                        | cu::CU_MEMHOSTREGISTER_READ_ONLY,
                )
            };
            if r == cu::CUresult::CUDA_SUCCESS {
                self.chunks.push(HostChunk { src: start + off, len: rlen, pinned: None });
            } else {
                // Pinned copies carry an overlap so an expert straddling a chunk boundary stays contiguous.
                let alen = (len + Self::OVERLAP).min(bytes.len() - off);
                let mut q: *mut std::ffi::c_void = std::ptr::null_mut();
                // SAFETY: plain pinned allocation; freed in `Drop`.
                // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host allocation for the routed experts
                let r2 = unsafe {
                    cu::cuMemHostAlloc(&mut q, alen, cu::CU_MEMHOSTALLOC_DEVICEMAP | cu::CU_MEMHOSTALLOC_PORTABLE)
                };
                if r2 != cu::CUresult::CUDA_SUCCESS {
                    bail!("cuMemHostRegister({len} bytes at +{off}) failed: {r:?}; cuMemHostAlloc fallback failed: {r2:?}");
                }
                // SAFETY: `q` holds `len` bytes; the source range is inside the mapping.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(off), q.cast::<u8>(), alen) };
                self.chunks.push(HostChunk { src: start + off, len, pinned: Some(q as usize) });
            }
            off += len;
        }
        Ok(())
    }

    /// Device address of mmap address `p`.
    fn dev_ptr(&self, p: *const u8) -> Result<u64> {
        let a = p as usize;
        let c = self
            .chunks
            .iter()
            .find(|c| a >= c.src && a < c.src + c.len)
            .context("pointer outside registered host memory")?;
        let host = c.pinned.unwrap_or(c.src);
        let mut d: cu::CUdeviceptr = 0;
        // SAFETY: `host` is a registered/pinned host pointer.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host registration of the GGUF mmap
        let r = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut d, host as *mut std::ffi::c_void, 0) };
        ensure!(r == cu::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer failed: {r:?}");
        Ok(d + (a - c.src) as u64)
    }
}

impl Drop for HostRegistry {
    fn drop(&mut self) {
        for c in &self.chunks {
            // SAFETY: each chunk was registered / allocated by `register`.
            // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA pinned host registration of the GGUF mmap
            unsafe {
                match c.pinned {
                    Some(q) => {
                        let _ = cu::cuMemFreeHost(q as *mut std::ffi::c_void);
                    }
                    None => {
                        let _ = cu::cuMemHostUnregister(c.src as *mut std::ffi::c_void);
                    }
                }
            }
        }
    }
}

/// One MoE layer's routed experts: device pointer tables into host-mapped (or, for hot experts, VRAM) weights.
struct ExpertTables {
    gate: CudaSlice<u64>,
    up: CudaSlice<u64>,
    down: CudaSlice<u64>,
    tyg: u32,
    tyu: u32,
    tyd: u32,
}

enum Ffn {
    Dense { gate: QuantWeight, up: QuantWeight, down: QuantWeight },
    Moe { router: QuantWeight, bias: CudaSlice<f32>, experts: Option<ExpertTables> },
}

struct Layer {
    attn_norm: CudaSlice<f32>,
    wqkv: QuantWeight,
    wo: QuantWeight,
    sinks: Option<CudaSlice<f32>>,
    ffn_norm: CudaSlice<f32>,
    ffn: Ffn,
}

struct Scratch {
    x: CudaSlice<f32>,
    x2: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    q: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    o: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    r_logits: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    xa: CudaSlice<u8>,
    mid: CudaSlice<f32>,
    ma: CudaSlice<u8>,
}

pub struct MimoBackend {
    cfg: Mimo2Config,
    k: Kernels,
    mk: MimoKernels,
    s: Arc<CudaStream>,
    token_embd: QuantWeight,
    output: QuantWeight,
    output_norm: CudaSlice<f32>,
    layers: Vec<Layer>,
    k_pools: Vec<CudaSlice<u8>>,
    v_pools: Vec<CudaSlice<u8>>,
    kv_dtype: KvDtype,
    block_size: usize,
    num_blocks: usize,
    max_rows: usize,
    sc: Scratch,
    max_context: usize,
    // Field order matters: the registration must drop before the mmap it covers.
    _registry: Option<HostRegistry>,
    _gguf: Arc<Gguf>,
}

fn tab(s: &Arc<CudaStream>, ptrs: &[u64]) -> Result<CudaSlice<u64>> {
    Ok(s.clone_htod(ptrs)?)
}

impl MimoBackend {
    pub fn load(path: impl AsRef<std::path::Path>, cfg: Mimo2Config, opts: MimoLoadOpts) -> Result<Self> {
        let ctx = CudaContext::new(opts.ordinal).context("create CUDA context")?;
        let k = Kernels::load(&ctx)?;
        let s = ctx.default_stream();
        let mk = MimoKernels::load(&s)?;
        let g = Arc::new(Gguf::open(&path)?);
        ensure!(g.architecture() == Some("mimo2"), "not a mimo2 GGUF");
        let t0 = std::time::Instant::now();

        let h = cfg.hidden;
        let token_embd = QuantWeight::load_2d(&g, &s, "token_embd.weight", IsqMode::None)?;
        let output = QuantWeight::load_2d(&g, &s, "output.weight", IsqMode::None)?;
        let output_norm = load_f32_vec(&g, &s, "output_norm.weight")?.0;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let p = format!("blk.{il}");
            let wqkv = QuantWeight::load_2d(&g, &s, &format!("{p}.attn_qkv.weight"), IsqMode::None)?;
            ensure!(wqkv.n_out == cfg.qkv_dim(il), "{p}.attn_qkv: {} rows, expected {}", wqkv.n_out, cfg.qkv_dim(il));
            let wo = QuantWeight::load_2d(&g, &s, &format!("{p}.attn_output.weight"), IsqMode::None)?;
            let sinks = if g.has_tensor(&format!("{p}.attn_sinks.weight")) {
                Some(load_f32_vec(&g, &s, &format!("{p}.attn_sinks.weight"))?.0)
            } else {
                None
            };
            let ffn = if g.has_tensor(&format!("{p}.ffn_gate_inp.weight")) {
                let router = QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_gate_inp.weight"), IsqMode::None)?;
                let bias = load_f32_vec(&g, &s, &format!("{p}.exp_probs_b.bias"))?.0;
                Ffn::Moe { router, bias, experts: None }
            } else {
                Ffn::Dense {
                    gate: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_gate.weight"), IsqMode::None)?,
                    up: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_up.weight"), IsqMode::None)?,
                    down: QuantWeight::load_2d(&g, &s, &format!("{p}.ffn_down.weight"), IsqMode::None)?,
                }
            };
            layers.push(Layer {
                attn_norm: load_f32_vec(&g, &s, &format!("{p}.attn_norm.weight"))?.0,
                wqkv,
                wo,
                sinks,
                ffn_norm: load_f32_vec(&g, &s, &format!("{p}.ffn_norm.weight"))?.0,
                ffn,
            });
        }
        // Register expert memory only now: DMA copies out of registered (read-only) ranges fail, and the dense
        // tensors share the shard with the experts.
        // Register the shard mmaps that hold routed experts for zero-copy access.
        let mut shards: Vec<usize> = Vec::new();
        for il in 0..cfg.n_layers {
            if let Ok(t) = g.tensor(&format!("blk.{il}.ffn_up_exps.weight")) {
                if !shards.contains(&t.shard) {
                    shards.push(t.shard);
                }
            }
        }
        let mut registry = HostRegistry { chunks: Vec::new() };
        for sh in shards {
            let bytes = g.shard_bytes(sh).context("shard has no mmap")?;
            // On failure `registry` drops and unregisters whatever was registered so far.
            registry.register(bytes).context("registering expert memory")?;
        }
        let registry: Option<HostRegistry> = (!registry.chunks.is_empty()).then_some(registry);
        tracing::info!("MiMo: registered expert host memory in {:.1}s", t0.elapsed().as_secs_f64());
        for (il, layer) in layers.iter_mut().enumerate() {
            let Ffn::Moe { experts, .. } = &mut layer.ffn else { continue };
            let reg = registry.as_ref().context("MoE layer without a host registry")?;
            let p = format!("blk.{il}");
            let mut tabs = Vec::new();
            let mut tys = Vec::new();
            for suf in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                let t = g.tensor(&format!("{p}.{suf}.weight"))?;
                ensure!(t.dims.len() == 3, "{p}.{suf}: expected 3-D");
                let n_exp = t.dims[2] as usize;
                let per = t.ty.bytes_for(t.dims[0] * t.dims[1]);
                let base = g.tensor_bytes(t)?.as_ptr();
                let mut v = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    // SAFETY: `e * per` stays inside the tensor.
                    v.push(reg.dev_ptr(unsafe { base.add(e * per) })?);
                }
                tabs.push(tab(&s, &v)?);
                tys.push(t.ty as u32);
            }
            let down = tabs.pop().unwrap();
            let up = tabs.pop().unwrap();
            let gate = tabs.pop().unwrap();
            *experts = Some(ExpertTables { gate, up, down, tyg: tys[0], tyu: tys[1], tyd: tys[2] });
        }
        s.synchronize()?;
        tracing::info!("MiMo: weights loaded in {:.1}s", t0.elapsed().as_secs_f64());

        // Scratch.
        let r = opts.max_rows.max(64);
        let max_qkv = (0..cfg.n_layers).map(|il| cfg.qkv_dim(il)).max().unwrap_or(0);
        let top_k = cfg.n_experts_used.max(1);
        let n_ff_exp = cfg.n_ff_exp.iter().copied().max().unwrap_or(0).max(32);
        let z = |n: usize| s.alloc_zeros::<f32>(n.max(1));
        let sc = Scratch {
            x: z(r * h)?,
            x2: z(r * h)?,
            normed: z(r * h)?,
            qkv: z(r * max_qkv)?,
            q: z(r * cfg.q_dim())?,
            attn: z(r * cfg.n_q_heads * cfg.head_dim_v)?,
            o: z(r * h)?,
            ffn_out: z(r * h)?,
            gate: z(r * cfg.n_ff.max(1))?,
            up: z(r * cfg.n_ff.max(1))?,
            r_logits: z(r * cfg.n_experts.max(1))?,
            ids: s.alloc_zeros::<u32>(r * top_k)?,
            wts: z(r * top_k)?,
            xa: s.alloc_zeros::<u8>(r * (h / 32) * 40 + 64)?,
            mid: z(r * top_k * n_ff_exp)?,
            ma: s.alloc_zeros::<u8>(r * top_k * (n_ff_exp / 32) * 40 + 64)?,
        };

        // Paged KV: K rows `n_kv * hd_k`, V rows `n_kv * hd_v` per layer.
        let kv_dtype = KvDtype::resolve(&opts.kv_cache_dtype, opts.cc)?;
        let bs = opts.kv_block_size.max(8);
        let bpe = kv_dtype.bytes_per_elem();
        let per_block: usize = (0..cfg.n_layers).map(|il| bs * (cfg.k_dim(il) + cfg.v_dim(il)) * bpe).sum();
        let (free, _) = ctx.mem_get_info().context("mem_get_info")?;
        let reserve = 768usize << 20;
        let cap_free = free.saturating_sub(reserve);
        let budget =
            if opts.kv_bytes_budget > 0 { (opts.kv_bytes_budget as usize).min(cap_free) } else { cap_free / 2 };
        let want_blocks = (opts.max_context / bs + 1).max(64);
        let num_blocks = (budget / per_block.max(1)).clamp(64, want_blocks.max(64) * 16).min(1 << 20);
        let mut k_pools = Vec::with_capacity(cfg.n_layers);
        let mut v_pools = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let phys = num_blocks + 1;
            k_pools.push(s.alloc_zeros::<u8>(phys * bs * cfg.k_dim(il) * bpe)?);
            v_pools.push(s.alloc_zeros::<u8>(phys * bs * cfg.v_dim(il) * bpe)?);
        }
        tracing::info!(
            "MiMo: KV pool {num_blocks} blocks x {bs} ({:.2} GiB, {:?}); free VRAM before KV {:.2} GiB",
            (num_blocks * per_block) as f64 / (1u64 << 30) as f64,
            kv_dtype,
            free as f64 / (1u64 << 30) as f64
        );
        let max_context = opts.max_context.min(cfg.max_context).max(1);
        Ok(Self {
            cfg,
            k,
            mk,
            s,
            token_embd,
            output,
            output_norm,
            layers,
            k_pools,
            v_pools,
            kv_dtype,
            block_size: bs,
            num_blocks,
            max_rows: r,
            sc,
            max_context,
            _registry: registry,
            _gguf: g,
        })
    }

    fn rope_tables(&self, pos: &[u32], base: f64) -> (Vec<f32>, Vec<f32>) {
        let half = self.cfg.rope_dim / 2;
        let mut cos = vec![0f32; pos.len() * half];
        let mut sin = vec![0f32; pos.len() * half];
        let inv: Vec<f64> = (0..half).map(|i| 1.0 / base.powf((2 * i) as f64 / self.cfg.rope_dim as f64)).collect();
        for (t, &p) in pos.iter().enumerate() {
            for (i, &f) in inv.iter().enumerate() {
                let a = p as f64 * f;
                cos[t * half + i] = a.cos() as f32;
                sin[t * half + i] = a.sin() as f32;
            }
        }
        (cos, sin)
    }

    /// Run one flat batch of `m <= max_rows` tokens (`pos`, `slots`, `item` per token; `tables` one row per item).
    /// Leaves the final hidden states in `sc.x`.
    fn run_layers(
        &mut self,
        tokens: &[u32],
        pos: &[u32],
        slots: &[u32],
        item: &[u32],
        tables: &[u32],
        max_blocks: usize,
    ) -> Result<()> {
        let m = tokens.len();
        let h = self.cfg.hidden;
        let (mu, hu) = (m as u32, h as u32);
        let s = self.s.clone();
        let ids_dev = s.clone_htod(tokens)?;
        let slots_dev = s.clone_htod(slots)?;
        let pos_dev = s.clone_htod(pos)?;
        let item_dev = s.clone_htod(item)?;
        let tab_dev = s.clone_htod(tables)?;
        let (cg, sg) = self.rope_tables(pos, self.cfg.rope_base);
        let (cs, ss) = self.rope_tables(pos, self.cfg.rope_base_swa);
        let (cos_g, sin_g, cos_s, sin_s) =
            (s.clone_htod(&cg)?, s.clone_htod(&sg)?, s.clone_htod(&cs)?, s.clone_htod(&ss)?);

        self.token_embd.gather(&self.k, &mut self.sc.x, &ids_dev, mu)?;
        let (nq, hdk, hdv, rope) = (
            self.cfg.n_q_heads as u32,
            self.cfg.head_dim_k as u32,
            self.cfg.head_dim_v as u32,
            self.cfg.rope_dim as u32,
        );
        let scale = self.cfg.attn_scale();
        let dt = self.kv_dtype.code();
        let (bs, mb) = (self.block_size as u32, max_blocks as u32);
        for il in 0..self.cfg.n_layers {
            let swa = self.cfg.is_swa[il];
            let nkv = self.cfg.n_kv_heads[il] as u32;
            let window = self.cfg.window(il) as u32;
            let (cos, sin) = if swa { (&cos_s, &sin_s) } else { (&cos_g, &sin_g) };
            let lw = &self.layers[il];
            let sc = &mut self.sc;
            self.k.rms_norm(&mut sc.normed, &sc.x, &lw.attn_norm, self.cfg.eps, mu, hu)?;
            lw.wqkv.matmul(&self.k, &mut sc.qkv, &sc.normed, None, mu)?;
            {
                let mut lb = s.launch_builder(&self.mk.prep);
                lb.arg(&mut sc.q).arg(&mut self.k_pools[il]).arg(&mut self.v_pools[il]).arg(&sc.qkv).arg(cos).arg(sin);
                lb.arg(&slots_dev).arg(&nq).arg(&nkv).arg(&hdk).arg(&hdv).arg(&rope).arg(&dt);
                // SAFETY: scratch sized for `max_rows`; slots index the pool.
                unsafe { lb.launch(cfg1((mu, nq + 2 * nkv), 128)) }?;
            }
            {
                let null = 0u64;
                let mut lb = s.launch_builder(&self.mk.attn);
                lb.arg(&mut sc.attn).arg(&sc.q);
                match &lw.sinks {
                    Some(sk) => lb.arg(sk),
                    None => lb.arg(&null),
                };
                lb.arg(&self.k_pools[il]).arg(&self.v_pools[il]).arg(&tab_dev).arg(&item_dev).arg(&pos_dev);
                lb.arg(&mb).arg(&bs).arg(&nq).arg(&nkv).arg(&hdk).arg(&hdv).arg(&window).arg(&scale).arg(&dt);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((mu, nq), 128)) }?;
            }
            lw.wo.matmul(&self.k, &mut sc.o, &sc.attn, None, mu)?;
            {
                let n = mu * hu;
                let vs = self.cfg.value_scale;
                let mut lb = s.launch_builder(&self.mk.scale_add);
                lb.arg(&mut sc.x2).arg(&sc.x).arg(&sc.o).arg(&vs).arg(&n);
                // SAFETY: as above.
                unsafe { lb.launch(cfg1((n.div_ceil(256), 1), 256)) }?;
            }
            self.k.rms_norm(&mut sc.normed, &sc.x2, &lw.ffn_norm, self.cfg.eps, mu, hu)?;
            match &lw.ffn {
                Ffn::Dense { gate, up, down } => {
                    let inter = down.n_in;
                    gate.matmul(&self.k, &mut sc.gate, &sc.normed, None, mu)?;
                    up.matmul(&self.k, &mut sc.up, &sc.normed, None, mu)?;
                    self.k.silu_inplace(&mut sc.gate, (m * inter) as u32)?;
                    self.k.mul_assign(&mut sc.gate, &sc.up, (m * inter) as u32)?;
                    down.matmul(&self.k, &mut sc.ffn_out, &sc.gate, None, mu)?;
                }
                Ffn::Moe { experts: None, .. } => bail!("MiMo experts not initialised"),
                Ffn::Moe { router, bias, experts: Some(experts) } => {
                    let (ne, tk, nff) =
                        (self.cfg.n_experts as u32, self.cfg.n_experts_used as u32, self.cfg.n_ff_exp[il] as u32);
                    router.matmul(&self.k, &mut sc.r_logits, &sc.normed, None, mu)?;
                    {
                        let (sig, norm, ws) = (
                            self.cfg.moe_sigmoid as u32,
                            self.cfg.moe_norm_weights as u32,
                            self.cfg.expert_weights_scale,
                        );
                        let mut lb = s.launch_builder(&self.mk.route);
                        lb.arg(&mut sc.ids)
                            .arg(&mut sc.wts)
                            .arg(&sc.r_logits)
                            .arg(bias)
                            .arg(&ne)
                            .arg(&tk)
                            .arg(&sig)
                            .arg(&norm)
                            .arg(&ws);
                        // SAFETY: as above.
                        unsafe { lb.launch(cfg1((mu, 1), 256)) }?;
                    }
                    self.k.quantize_act_q8(&mut sc.xa, &sc.normed, (m * h / 32) as u32)?;
                    {
                        let mut lb = s.launch_builder(&self.mk.moe_upq);
                        lb.arg(&mut sc.mid).arg(&mut sc.ma).arg(&sc.xa).arg(&sc.normed).arg(&sc.ids);
                        lb.arg(&experts.gate)
                            .arg(&experts.up)
                            .arg(&hu)
                            .arg(&nff)
                            .arg(&tk)
                            .arg(&experts.tyg)
                            .arg(&experts.tyu);
                        // SAFETY: pointer tables hold `n_experts` valid device-visible addresses.
                        unsafe { lb.launch(cfg1((nff / 32, mu * tk), 512)) }?;
                    }
                    {
                        let mut lb = s.launch_builder(&self.mk.moe_down);
                        lb.arg(&mut sc.ffn_out).arg(&sc.ma).arg(&sc.mid).arg(&sc.ids).arg(&sc.wts).arg(&experts.down);
                        lb.arg(&nff).arg(&hu).arg(&tk).arg(&experts.tyd);
                        // SAFETY: as above.
                        unsafe { lb.launch(cfg1((hu / 4, mu), 256)) }?;
                    }
                }
            }
            self.k.add(&mut sc.x, &sc.x2, &sc.ffn_out, mu * hu)?;
        }
        Ok(())
    }

    /// Final norm + LM head over the given rows of `sc.x`; returns `[rows.len() * vocab]` logits on the device.
    fn head(&mut self, rows: &[usize]) -> Result<CudaSlice<f32>> {
        let h = self.cfg.hidden;
        let n = rows.len();
        let mut xl = self.s.alloc_zeros::<f32>(n * h)?;
        for (i, &r) in rows.iter().enumerate() {
            self.s.memcpy_dtod(&self.sc.x.slice(r * h..(r + 1) * h), &mut xl.slice_mut(i * h..(i + 1) * h))?;
        }
        let mut xn = self.s.alloc_zeros::<f32>(n * h)?;
        self.k.rms_norm(&mut xn, &xl, &self.output_norm, self.cfg.eps, n as u32, h as u32)?;
        let mut logits = self.s.alloc_zeros::<f32>(n * self.cfg.vocab)?;
        self.output.matmul(&self.k, &mut logits, &xn, None, n as u32)?;
        Ok(logits)
    }

    fn run(&mut self, items: &[ForwardItem], greedy: &[bool]) -> Result<Vec<StepLogits>> {
        let mut out: Vec<Option<StepLogits>> = vec![None; items.len()];
        // Flat token stream: (item index, offset of token in item).
        let mut cursor: Vec<usize> = vec![0; items.len()];
        let bs = self.block_size;
        loop {
            // Build one batch of at most max_rows tokens.
            let mut tokens = Vec::new();
            let mut pos = Vec::new();
            let mut slots = Vec::new();
            let mut item_of = Vec::new();
            let mut batch_items: Vec<usize> = Vec::new();
            let mut last_rows: Vec<(usize, usize)> = Vec::new(); // (item, row in batch) for finished items needing logits
            for (ii, it) in items.iter().enumerate() {
                if cursor[ii] >= it.tokens.len() {
                    continue;
                }
                let room = self.max_rows - tokens.len();
                if room == 0 {
                    break;
                }
                let n = (it.tokens.len() - cursor[ii]).min(room);
                let bi = batch_items.len() as u32;
                batch_items.push(ii);
                for j in 0..n {
                    let p = it.start_pos + cursor[ii] + j;
                    let blk =
                        *it.block_table.get(p / bs).with_context(|| format!("block table too short for pos {p}"))?;
                    tokens.push(it.tokens[cursor[ii] + j]);
                    pos.push(p as u32);
                    slots.push(blk * bs as u32 + (p % bs) as u32);
                    item_of.push(bi);
                }
                cursor[ii] += n;
                if cursor[ii] == it.tokens.len() && it.need_logits {
                    last_rows.push((ii, tokens.len() - 1));
                }
            }
            if tokens.is_empty() {
                break;
            }
            let max_blocks = batch_items.iter().map(|&ii| items[ii].block_table.len()).max().unwrap_or(1).max(1);
            let mut tables = vec![0u32; batch_items.len() * max_blocks];
            for (bi, &ii) in batch_items.iter().enumerate() {
                let bt = &items[ii].block_table;
                tables[bi * max_blocks..bi * max_blocks + bt.len()].copy_from_slice(bt);
            }
            for &t in &tokens {
                ensure!((t as usize) < self.cfg.vocab, "token {t} >= vocab {}", self.cfg.vocab);
            }
            self.run_layers(&tokens, &pos, &slots, &item_of, &tables, max_blocks)?;
            if !last_rows.is_empty() {
                let rows: Vec<usize> = last_rows.iter().map(|r| r.1).collect();
                let v = self.cfg.vocab;
                let mut logits = self.head(&rows)?;
                let want_greedy: Vec<bool> =
                    last_rows.iter().map(|r| greedy.get(r.0).copied().unwrap_or(false)).collect();
                let mut am = self.s.alloc_zeros::<u32>(rows.len())?;
                self.k.argmax_rows(&mut am, &logits, rows.len() as u32, v as u32)?;
                let amh = self.s.clone_dtoh(&am)?;
                let all_greedy = want_greedy.iter().all(|&g| g);
                let host = if all_greedy { Vec::new() } else { self.s.clone_dtoh(&logits)? };
                for (i, &(ii, _)) in last_rows.iter().enumerate() {
                    out[ii] = Some(if want_greedy[i] {
                        StepLogits::GreedyToken(amh[i])
                    } else {
                        StepLogits::Full(host[i * v..(i + 1) * v].to_vec())
                    });
                }
                let _ = &mut logits;
            }
            self.s.synchronize()?;
        }
        let mut res = Vec::new();
        for (ii, it) in items.iter().enumerate() {
            if it.need_logits {
                res.push(out[ii].take().with_context(|| format!("item {ii} produced no logits"))?);
            }
        }
        Ok(res)
    }
}

impl Backend for MimoBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            num_kv_blocks: self.num_blocks,
            block_size: self.block_size,
            vocab: self.cfg.vocab,
            max_context: self.max_context,
        }
    }

    fn forward(&mut self, items: &[ForwardItem]) -> Result<Vec<Vec<f32>>> {
        let rows = self.run(items, &[])?;
        Ok(rows
            .into_iter()
            .map(|r| match r {
                StepLogits::Full(v) => v,
                StepLogits::GreedyToken(_) => unreachable!("full logits requested"),
            })
            .collect())
    }

    fn forward_step(&mut self, items: &[ForwardItem], fast_greedy: &[bool]) -> Result<Vec<StepLogits>> {
        self.run(items, fast_greedy)
    }

    fn embed(&mut self, _inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        bail!("MiMo is a chat/completion model; use /v1/chat/completions")
    }
}
