//! Absorbed multi-head latent attention (MLA) over a **paged latent KV pool** - the vLLM / llama.cpp layout - as a
//! reusable module (Ling-3.2-Air / 3.3-flash today; GLM-5.x, DeepSeek-V4.1 and Mistral-Large-4 share the cache and the
//! absorbed-attention kernels).
//!
//! Per token the pool stores ONE row `[rms_norm(kv_latent) (kv_lora) | rope(k_pe) (rope)]` shared by every head, in
//! `f16`, in fixed-size blocks (`[n_blocks, block_size, kv_lora + rope]`); a sequence owns a list of block ids. Decode
//! reads the row once per head from L2, the cache is ~(576 * 2 B) per token and layer regardless of the head count.
//!
//! Attention itself is `softmax(q_abs . row) . latent` with `q_abs = [k_b . q_nope | rope(q_pe)]`; the latent context is
//! expanded per head by `v_b` (and optionally multiplied by a per-head sigmoid gate, Ling's `attn_gate`).
//! Kernels: `tllm-kernels/src/kernels/ling_k.rs` (`mla_*`).

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

/// Shape of one absorbed-MLA layer family.
#[derive(Debug, Clone, Copy)]
pub struct MlaDims {
    pub n_heads: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_dim: usize,
}

impl MlaDims {
    /// Floats per cached row (`latent | k_pe`).
    pub fn row(&self) -> usize {
        self.kv_lora + self.qk_rope
    }

    /// Per-head query width (`nope | pe`).
    pub fn q_head(&self) -> usize {
        self.qk_nope + self.qk_rope
    }

    /// The attention kernels support `kv_lora == 512` with either `qk_rope == 64` (DeepSeek / Kimi / Ling / Hy4.1)
    /// or `qk_rope == 0` NoPE (GLM-5.3-Flash), any 4-aligned `qk_nope`, and any `v_dim`.
    pub fn kernel_supported(&self) -> bool {
        self.kv_lora == 512
            && (self.qk_rope == 64 || self.qk_rope == 0)
            && self.qk_nope > 0
            && self.qk_nope.is_multiple_of(4)
            && self.v_dim > 0
    }
}

/// Paged latent pool of one MLA layer: `[n_blocks, block_size, row]` `f16` (stored as `u16`).
pub struct MlaPool {
    pub data: CudaSlice<u16>,
    pub n_blocks: usize,
    pub block_size: usize,
    pub row: usize,
}

impl MlaPool {
    pub fn new(s: &Arc<CudaStream>, n_blocks: usize, block_size: usize, row: usize) -> Result<Self> {
        let data = s.alloc_zeros::<u16>(n_blocks * block_size * row)?;
        Ok(Self { data, n_blocks, block_size, row })
    }

    pub fn bytes_per_block(block_size: usize, row: usize) -> usize {
        block_size * row * 2
    }
}

/// Free list of pool block ids, shared by every layer (all layers of a family use identical block ids).
pub struct BlockAllocator {
    free: Vec<u32>,
    pub total: usize,
}

impl BlockAllocator {
    pub fn new(n_blocks: usize) -> Self {
        Self { free: (0..n_blocks as u32).rev().collect(), total: n_blocks }
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    /// Grow `table` to cover `tokens` tokens.
    pub fn ensure(&mut self, table: &mut Vec<u32>, tokens: usize, block_size: usize) -> Result<()> {
        let need = tokens.div_ceil(block_size);
        anyhow::ensure!(
            need.saturating_sub(table.len()) <= self.free.len(),
            "MLA latent KV pool exhausted (raise the KV budget or lower concurrency)"
        );
        while table.len() < need {
            table.push(
                self.free.pop().context("MLA latent KV pool exhausted (raise the KV budget or lower concurrency)")?,
            );
        }
        Ok(())
    }

    pub fn release(&mut self, table: &mut Vec<u32>) {
        self.free.extend(table.drain(..).rev());
    }
}

/// The four absorbed-MLA kernels.
/// Rows from which the batched prefill MLA kernels are used.
const PREFILL_ROWS: u32 = 16;

pub struct MlaKernels {
    store: CudaFunction,
    qabs: CudaFunction,
    attn: CudaFunction,
    attn_nope: CudaFunction,
    vb: CudaFunction,
    /// prefill variants (row / head batched)
    qabs8: CudaFunction,
    attn2: CudaFunction,
    attn2_nope: CudaFunction,
    vb8: CudaFunction,
}

/// Per-step inputs of the kernels (device arrays, filled by the host once per step).
pub struct MlaStep<'a> {
    pub rows: usize,
    /// `[rows, rot]` `cos | sin` tables.
    pub rope: &'a CudaSlice<f32>,
    pub row_seg: &'a CudaSlice<u32>,
    pub row_pos: &'a CudaSlice<u32>,
    /// `[n_seg, table_stride]` block ids.
    pub tables: &'a CudaSlice<u32>,
    pub table_stride: usize,
}

/// Dense (dequantised) per-layer weights of the absorbed projections.
pub struct MlaProj {
    /// `[n_heads][kv_lora][qk_nope]` f32.
    pub k_b: CudaSlice<f32>,
    /// `[n_heads][v_dim][kv_lora]` f32.
    pub v_b: CudaSlice<f32>,
    pub kv_norm: CudaSlice<f32>,
}

impl MlaKernels {
    pub fn load(module: &Arc<cudarc::driver::CudaModule>) -> Result<Self> {
        let f = |n: &str| module.load_function(n).with_context(|| format!("MLA kernel `{n}` missing from the PTX"));
        Ok(Self {
            store: f("mla_store_f32")?,
            qabs: f("mla_qabs_f32")?,
            attn: f("mla_attn_f32")?,
            attn_nope: f("mla_attn_nope_f32")?,
            vb: f("mla_vb_f32")?,
            qabs8: f("mla_qabs8_f32")?,
            attn2: f("mla_attn2_f32")?,
            attn2_nope: f("mla_attn2_nope_f32")?,
            vb8: f("mla_vb8_f32")?,
        })
    }

    /// Normalise + rotate + store the new latent rows (`kv [rows, ldkv]`) into `pool`.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        pool: &mut MlaPool,
        step: &MlaStep,
        kv: &CudaSlice<f32>,
        ldkv: usize,
        kv_norm: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<()> {
        let (lat, rot, tstride, bs) =
            (d.kv_lora as u32, d.qk_rope as u32, step.table_stride as u32, pool.block_size as u32);
        let ldkv = ldkv as u32;
        let mut lb = s.launch_builder(&self.store);
        lb.arg(&mut pool.data).arg(step.tables).arg(kv).arg(kv_norm).arg(step.rope).arg(step.row_seg).arg(step.row_pos);
        lb.arg(&lat).arg(&rot).arg(&ldkv).arg(&tstride).arg(&bs).arg(&eps);
        // SAFETY: buffers sized for `rows`; block tables cover every `row_pos`.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (step.rows as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }

    /// Absorbed attention of the queries `q [rows, n_heads, nope + rope]` against the pool; writes the per-head latent
    /// context into `ctx [rows, n_heads, kv_lora]` (`qv` is scratch for the absorbed queries).
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        pool: &mut MlaPool,
        step: &MlaStep,
        proj: &MlaProj,
        q: &CudaSlice<f32>,
        qv: &mut CudaSlice<f32>,
        ctx: &mut CudaSlice<f32>,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            d.kernel_supported(),
            "MLA kernels require kv_lora=512, qk_rope in {{0,64}}, 4-aligned qk_nope>0, v_dim>0 (got {:?})",
            d
        );
        let (nh, lat, nope, rot) = (d.n_heads as u32, d.kv_lora as u32, d.qk_nope as u32, d.qk_rope as u32);
        let rows = step.rows as u32;
        // prefill (many rows): row / head batched kernels that read each weight / latent row once per 8 rows / 16 heads
        // Note: `mla_qabs8_f32` is specialized to `qk_nope == 128` (`lane * 4` once per warp lane).
        let batched = rows >= PREFILL_ROWS && nh.is_multiple_of(16);
        if batched && d.qk_nope == 128 {
            let mut lb = s.launch_builder(&self.qabs8);
            lb.arg(&mut *qv).arg(q).arg(&proj.k_b).arg(step.rope).arg(&rows).arg(&nh).arg(&lat).arg(&nope).arg(&rot);
            // SAFETY: as above.
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(8), nh, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
        } else {
            let mut lb = s.launch_builder(&self.qabs);
            lb.arg(&mut *qv).arg(q).arg(&proj.k_b).arg(step.rope).arg(&nh).arg(&lat).arg(&nope).arg(&rot);
            // SAFETY: as above.
            unsafe {
                lb.launch(LaunchConfig { grid_dim: (rows, nh, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            }?;
        }
        {
            let (tstride, bs) = (step.table_stride as u32, pool.block_size as u32);
            let attn_fn = match (d.qk_rope == 0, batched) {
                (true, true) => &self.attn2_nope,
                (true, false) => &self.attn_nope,
                (false, true) => &self.attn2,
                (false, false) => &self.attn,
            };
            let mut lb = s.launch_builder(attn_fn);
            lb.arg(&mut *ctx).arg(&*qv).arg(&mut pool.data).arg(step.tables).arg(step.row_seg).arg(step.row_pos);
            lb.arg(&nh).arg(&tstride).arg(&bs).arg(&scale);
            // SAFETY: as above; static shared memory only.
            let grid = if batched { (rows, nh / 16, 1) } else { (rows, nh, 1) };
            unsafe { lb.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        Ok(())
    }

    /// `out[row, h, :] = sigmoid(gate[row, h]) * v_b[h] . ctx[row, h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn expand_v(
        &self,
        s: &Arc<CudaStream>,
        d: &MlaDims,
        rows: usize,
        proj: &MlaProj,
        ctx: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let (nh, lat, vd) = (d.n_heads as u32, d.kv_lora as u32, d.v_dim as u32);
        if rows as u32 >= PREFILL_ROWS {
            let r = rows as u32;
            let mut lb = s.launch_builder(&self.vb8);
            lb.arg(out).arg(ctx).arg(&proj.v_b).arg(gate).arg(&r).arg(&nh).arg(&lat).arg(&vd);
            // SAFETY: as above.
            unsafe {
                lb.launch(LaunchConfig {
                    grid_dim: (r.div_ceil(8), nh, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }?;
            return Ok(());
        }
        let mut lb = s.launch_builder(&self.vb);
        lb.arg(out).arg(ctx).arg(&proj.v_b).arg(gate).arg(&nh).arg(&lat).arg(&vd);
        // SAFETY: as above.
        unsafe {
            lb.launch(LaunchConfig { grid_dim: (rows as u32, nh, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }?;
        Ok(())
    }
}

/// `[rows, rot]` rows of `cos[rot/2] | sin[rot/2]` at arbitrary `positions` (NEOX half-split pairs, consecutive
/// frequencies `theta^(-2 i / rot)`).
pub fn rope_rows(positions: &[usize], rot: usize, theta: f64) -> Vec<f32> {
    let half = rot / 2;
    let mut out = vec![0.0f32; positions.len() * rot];
    for (r, &pos) in positions.iter().enumerate() {
        for i in 0..half {
            let a = pos as f64 * theta.powf(-(2.0 * i as f64) / rot as f64);
            out[r * rot + i] = a.cos() as f32;
            out[r * rot + half + i] = a.sin() as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_grows_and_recycles() {
        let mut a = BlockAllocator::new(4);
        let mut t = Vec::new();
        a.ensure(&mut t, 130, 64).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(a.free_blocks(), 1);
        assert!(a.ensure(&mut Vec::new(), 129, 64).is_err());
        a.release(&mut t);
        assert_eq!(a.free_blocks(), 4);
        assert!(t.is_empty());
    }

    #[test]
    fn rope_rows_first_pair_is_unit_at_pos0() {
        let t = rope_rows(&[0, 1], 64, 6.0e6);
        assert_eq!(t[0], 1.0);
        assert_eq!(t[32], 0.0);
        assert!((t[64] - 1.0f32.cos()).abs() < 1e-6);
        assert!((t[64 + 32] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn dims_row_and_support() {
        let ling = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 128, qk_rope: 64, v_dim: 128 };
        assert_eq!(ling.row(), 576);
        assert_eq!(ling.q_head(), 192);
        assert!(ling.kernel_supported());
        let hy4 = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 192, qk_rope: 64, v_dim: 256 };
        assert_eq!(hy4.row(), 576);
        assert!(hy4.kernel_supported());
        let glm5 = MlaDims { n_heads: 64, kv_lora: 512, qk_nope: 256, qk_rope: 0, v_dim: 256 };
        assert_eq!(glm5.row(), 512);
        assert!(glm5.kernel_supported());
        let bad = MlaDims { n_heads: 32, kv_lora: 512, qk_nope: 128, qk_rope: 32, v_dim: 128 };
        assert!(!bad.kernel_supported());
    }
}
