//! NVIDIA backend.
//!
//! `libcuda.so` is loaded at runtime (cudarc `dynamic-loading`), so the same binary
//! builds anywhere, runs on CPU-only machines for `pull`/`config`/`plan`, and picks up
//! the driver that the NVIDIA Container Toolkit or the host provides. No CUDA toolkit,
//! nvcc, cuBLAS or NCCL is needed at build or run time: kernels are TueriLLM's own,
//! shipped as PTX and JIT-compiled by the driver for the exact GPU (sm_75 … sm_120),
//! and multi-GPU collectives use peer-to-peer copies through the driver API.
// wgpu 29's `Buffer -> Dispatch -> CoreBuffer -> ContextWgpuCore -> Global -> hub` chain is deeper than the default
// 128 for the `Send`/`Sync` auto-trait proofs of the backend types (`future_incompatible` lint on nightly).
#![recursion_limit = "256"]

use anyhow::{Context, Result};
use cudarc::driver::{result, sys};
use tllm_core::gpu::{bandwidth_gbs, ComputeCap, GpuInfo};

pub mod backend;
pub mod dflash;
pub mod dory2;
pub mod dsv4;
pub mod embed;
pub mod expert_cache;
pub mod gemma;
pub mod gemma_vision;
pub mod glimmer;
pub mod glimmer_tp;
pub mod glm5;
#[cfg(test)]
mod hf_quant_gpu_tests;
pub mod hy4;
pub mod inkling;
mod io_uring;
pub mod iq_repack;
pub mod ling;
pub mod media_st;
pub mod mimo;
pub mod minimax_m3;
pub mod mla;
#[cfg(test)]
mod mmvq_bench;
#[cfg(test)]
mod mmvq_tests;
pub mod moe;
pub mod moe_cpu_avx2;
pub mod nemochonk;
pub mod nemotron_h;
pub mod paged_kv;
pub mod pixtral_vision;
pub mod ptx;
pub mod quant;
pub mod qwen35;
pub mod qwen4;
pub mod tp;
pub mod unified_moe;
pub mod universal;
pub mod w4_marlin;

/// Verify that the embedded sm_75 (and sm_80+ where supported) PTX modules JIT-compile cleanly on `ordinal`.
pub fn verify_ptx_jit(ordinal: usize) -> Result<()> {
    let ctx = cudarc::driver::CudaContext::new(ordinal).context("create CUDA context")?;
    let _ = crate::ptx::Kernels::load(&ctx)?;
    Ok(())
}
/// Is an NVIDIA driver present on this machine/container?
pub fn driver_present() -> bool {
    // SAFETY: only probes for the shared library.
    // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver library probe, device attribute query, or init env var
    unsafe { sys::is_culib_present() }
}

/// Enumerate visible GPUs (after CUDA_VISIBLE_DEVICES / NVIDIA_VISIBLE_DEVICES).
/// Returns an empty list, not an error, when there is no driver.
pub fn discover() -> Result<Vec<GpuInfo>> {
    if !driver_present() {
        return Ok(vec![]);
    }
    // Make CUDA ordinals follow PCI bus order, so our `ordinal` matches `nvidia-smi` and a
    // user's `CUDA_VISIBLE_DEVICES=5` selects GPU 5 — not CUDA's default FASTEST_FIRST
    // order, which silently lands on a different (often busy) card. Must be set before the
    // first CUDA call (this is it).
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }
    result::init().context("cuInit failed (driver present but unusable?)")?;
    let n = result::device::get_count()?;
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let dev = result::device::get(i)?;
        let name = result::device::get_name(dev)?;
        // SAFETY: valid device handle from cuDeviceGet.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — CUDA driver library probe, device attribute query, or init env var
        let (major, minor, total) = unsafe {
            (
                result::device::get_attribute(
                    dev,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                )?,
                result::device::get_attribute(
                    dev,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                )?,
                result::device::total_mem(dev)?,
            )
        };
        let cc = ComputeCap::new(major as u32, minor as u32);
        let free = cudarc::driver::CudaContext::new(i as usize)
            .and_then(|ctx| ctx.mem_get_info())
            .map(|(free, _)| free as u64)
            .unwrap_or(total as u64);
        out.push(GpuInfo {
            ordinal: i as u32,
            mem_bw_gbs: bandwidth_gbs(&name, cc),
            name,
            cc,
            total_bytes: total as u64,
            free_bytes: free,
            // The driver API doesn't expose the PCIe link; assume Gen4 x16 unless told.
            pcie_gen: std::env::var("TLLM_PCIE_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
            pcie_width: 16,
        });
    }
    Ok(out)
}
