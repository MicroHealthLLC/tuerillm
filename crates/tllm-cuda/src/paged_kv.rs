//! GPU Paged KV Cache Pool (`F16`, `BF16`, `FP8_E4M3`), wired directly to `tllm_core::kv::BlockManager`.
//!
//! Eliminates contiguous per-sequence `f32` allocations (saving 2×–4× KV VRAM), removes memory
//! fragmentation, and enables zero-compute automatic prefix caching across multi-tenant requests.

use std::sync::Arc;

use anyhow::{bail, Result};
use cudarc::driver::{CudaSlice, CudaStream};
use tllm_core::gpu::{ComputeCap, HalfType};

use crate::ptx::Kernels;

/// Storage precision of physical KV cache pages on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F16 = 0,
    BF16 = 1,
    FP8E4M3 = 2,
}

impl KvDtype {
    pub fn resolve(cfg_str: &str, cc: ComputeCap) -> Result<Self> {
        match cfg_str.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => {
                let half = tllm_core::gpu::features(cc).map(|f| f.half_dtype).unwrap_or(HalfType::BF16);
                Ok(match half {
                    HalfType::F16 => Self::F16,
                    HalfType::BF16 => Self::BF16,
                })
            }
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(Self::FP8E4M3),
            other => bail!("unsupported kv_cache_dtype {other:?} (expected auto, f16, bf16, or fp8)"),
        }
    }

    #[inline]
    pub fn bytes_per_elem(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::FP8E4M3 => 1,
        }
    }

    #[inline]
    pub fn code(self) -> u32 {
        self as u32
    }
}

/// Physical paged KV cache across `n_layers` KV-owning transformer layers.
pub struct PagedKvPool {
    pub num_blocks: usize,
    pub block_size: usize,
    pub dtype: KvDtype,
    pub k_pools: Vec<CudaSlice<u8>>,
    pub v_pools: Vec<CudaSlice<u8>>,
    pub kv_dims: Vec<usize>,
}

impl PagedKvPool {
    /// Allocate a physical paged KV pool for `n_layers` (each layer `il` has `kv_dims[il] = n_kv_heads * head_dim`),
    /// plus 1 extra reserved sink block (`block_id == num_blocks`) so padded rows in bucketed
    /// batched CUDA graphs (`bi >= b`, `seq_len = 0`) can write K/V safely without touching live pages.
    pub fn allocate(
        stream: &Arc<CudaStream>,
        num_blocks: usize,
        block_size: usize,
        kv_dims: Vec<usize>,
        dtype: KvDtype,
    ) -> Result<Self> {
        let logical_blocks = num_blocks.max(1);
        let phys_blocks = logical_blocks + 1;
        let bpe = dtype.bytes_per_elem();
        let mut k_pools = Vec::with_capacity(kv_dims.len());
        let mut v_pools = Vec::with_capacity(kv_dims.len());
        for &kv_dim in &kv_dims {
            let bytes = phys_blocks * block_size * kv_dim * bpe;
            k_pools.push(stream.alloc_zeros::<u8>(bytes)?);
            v_pools.push(stream.alloc_zeros::<u8>(bytes)?);
        }
        Ok(Self { num_blocks: logical_blocks, block_size, dtype, k_pools, v_pools, kv_dims })
    }

    /// Reserved physical block ID (`== num_blocks`) never handed out by `BlockManager`.
    #[inline]
    pub fn sink_block(&self) -> u32 {
        self.num_blocks as u32
    }

    /// Reserved physical token slot (`sink_block * block_size`) for padded rows in bucketed CUDA graphs.
    #[inline]
    pub fn sink_slot(&self) -> u32 {
        (self.num_blocks * self.block_size) as u32
    }

    /// Build the physical token-slot index vector (`block_id * block_size + offset`) for `len` tokens
    /// starting at `start_pos` within `block_table`.
    pub fn build_slots(&self, block_table: &[u32], start_pos: usize, len: usize) -> Result<Vec<u32>> {
        let bs = self.block_size;
        let mut slots = Vec::with_capacity(len);
        for i in 0..len {
            let pos = start_pos + i;
            let blk_idx = pos / bs;
            let blk_off = pos % bs;
            let Some(&phys) = block_table.get(blk_idx) else {
                bail!("block_table too short for pos {pos} (len {}, block_size {bs})", block_table.len());
            };
            slots.push(phys * (bs as u32) + (blk_off as u32));
        }
        Ok(slots)
    }

    /// Scatter `n_tokens` new K/V rows (`[n_tokens, kv_dim]`) for layer `il` into its physical page pool.
    pub fn write_layer(
        &mut self,
        kernels: &Kernels,
        il: usize,
        src_k: &CudaSlice<f32>,
        src_v: &CudaSlice<f32>,
        slots_dev: &CudaSlice<u32>,
        n_tokens: u32,
    ) -> Result<()> {
        let kv_dim = self.kv_dims[il] as u32;
        kernels.paged_kv_write(
            &mut self.k_pools[il],
            &mut self.v_pools[il],
            src_k,
            src_v,
            slots_dev,
            n_tokens,
            kv_dim,
            self.dtype.code(),
        )
    }
}
