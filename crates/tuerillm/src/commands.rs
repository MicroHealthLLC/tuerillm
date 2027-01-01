//! serve, pull, list, rm, show, plan, gpus, run.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tllm_core::arch::{ModelKind, ModelSpec};
use tllm_core::autotune::{autotune, AutoTuneRecommendation, HostHardware, TuneProfile};
use tllm_core::catalog;
use tllm_core::config::{default_write_path, write_atomic, Config, ModelEntry, RunMode};
use tllm_core::desktop::{
    assess_fit, desktop_models, find_desktop_model, find_pack_by_ref, recommend_models, resolve_desktop_source,
    validate_desktop_source, ComputeBackend, DesktopGpu, DesktopHardware, DesktopModel, FitTier,
    GpuVendor as DesktopGpuVendor,
};
use tllm_core::gpu::{self, ComputeCap, GpuInfo};
use tllm_core::planner::{self, PlanInput, Strategy};
use tllm_gguf::Gguf;
use tllm_hub::{Hub, HubConfig, ModelRef};

use crate::{CatalogArgs, DesktopServeArgs, PlanArgs, PullArgs, RunArgs, SearchArgs, ServeArgs, TuneArgs};

const GIB: f64 = (1u64 << 30) as f64;

pub fn hub(c: &Config, allow_low_bit: bool) -> Result<Hub> {
    let allow = allow_low_bit || c.engine.allow_low_bit || c.engine.quant_policy != "strict";
    Ok(Hub::new(HubConfig {
        endpoint: c.hub.endpoint.clone(),
        token: c.hf_token(),
        cache_dir: c.cache_dir(),
        allow_low_bit: allow,
        concurrency: c.hub.concurrency.max(1) as usize,
    })?)
}

fn init_logging(c: &Config) {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(&c.log.level));
    let b = tracing_subscriber::fmt().with_env_filter(filter).with_target(false);
    if c.log.format == "json" {
        b.json().flatten_event(true).init();
    } else {
        b.init();
    }
}

pub(crate) fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else {
        format!("{:.0} MiB", b / (1u64 << 20) as f64)
    }
}

/// Compact count: 1234567 -> "1.2M", 3400 -> "3.4k".
fn human_count(n: u64) -> String {
    match n {
        0..=999 => n.to_string(),
        1_000..=999_999 => format!("{:.1}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

/// A short, friendly model name from a repo id: `unsloth/Muse-Glimmer-1.5-30B-GGUF` -> `muse-glimmer-1.5-30b`.
fn short_model_name(repo: &str) -> String {
    let base = repo.split(':').next().unwrap_or(repo);
    let name = base.rsplit('/').next().unwrap_or(base);
    let name = name.strip_suffix("-GGUF").or_else(|| name.strip_suffix("-gguf")).unwrap_or(name);
    name.to_ascii_lowercase()
}

/// Convert a `tllm-wgpu` hardware adapter summary into a [`DesktopGpu`] for unified fit scoring.
pub(crate) fn wgpu_adapter_to_desktop_gpu(a: &tllm_wgpu::WgpuAdapterInfo) -> DesktopGpu {
    let vendor = match a.vendor {
        tllm_wgpu::GpuVendor::Nvidia => DesktopGpuVendor::Nvidia,
        tllm_wgpu::GpuVendor::Apple => DesktopGpuVendor::Apple,
        tllm_wgpu::GpuVendor::Amd => DesktopGpuVendor::Amd,
        tllm_wgpu::GpuVendor::Intel => DesktopGpuVendor::Intel,
        tllm_wgpu::GpuVendor::Other(_) => DesktopGpuVendor::Other,
    };
    let backend = match a.backend {
        tllm_wgpu::WgpuBackendKind::Metal => ComputeBackend::Metal,
        tllm_wgpu::WgpuBackendKind::Vulkan => ComputeBackend::Vulkan,
        tllm_wgpu::WgpuBackendKind::Dx12 => ComputeBackend::Dx12,
        tllm_wgpu::WgpuBackendKind::Other => ComputeBackend::Cpu,
    };
    DesktopGpu {
        name: a.name.clone(),
        vendor,
        backend,
        vram_bytes: a.estimated_vram_bytes,
        unified_memory: a.unified_memory,
        integrated: a.device_type == tllm_wgpu::WgpuDeviceKind::IntegratedGpu,
        est_bw_gbs: a.estimated_bandwidth_gbs,
    }
}

/// Detect local Desktop Mode hardware across all platforms (Linux, macOS, Windows):
/// - NVIDIA CUDA GPUs via `tllm-cuda` (when built with `cuda` on non-macOS)
/// - Apple Silicon (Metal), AMD (Vulkan/DX12), and Intel (Vulkan/DX12) GPUs/iGPUs via `tllm-wgpu`
/// - OS/Arch, CPU cores, total & available RAM, and free disk storage at `cache_dir`
pub(crate) fn detect_desktop_hardware(cache_dir: &Path) -> DesktopHardware {
    let mut extra_gpus: Vec<DesktopGpu> = Vec::new();
    let cuda_gpus = crate::cuda_discover().unwrap_or_default();
    let has_cuda_nvidia = !cuda_gpus.is_empty();
    for g in &cuda_gpus {
        extra_gpus.push(DesktopGpu::from(g));
    }
    for adapter in tllm_wgpu::probe_adapters() {
        // Avoid adding a duplicate Vulkan/DX12 entry for an NVIDIA card already discovered via CUDA.
        if has_cuda_nvidia && adapter.vendor == tllm_wgpu::GpuVendor::Nvidia {
            continue;
        }
        extra_gpus.push(wgpu_adapter_to_desktop_gpu(&adapter));
    }
    DesktopHardware::detect(cache_dir, extra_gpus)
}

/// Build a Strata/LocalMaxxer/Colibri [`tllm_wgpu::TieredBudget`] from detected [`DesktopHardware`].
pub(crate) fn build_desktop_tiered_budget(
    hw: &DesktopHardware,
    c: &Config,
    force_cpu: bool,
) -> tllm_wgpu::TieredBudget {
    let vram_bytes = if force_cpu {
        0
    } else {
        let raw_vram = hw.total_vram_bytes();
        let frac = c.engine.gpu_memory_fraction.clamp(0.1, 0.95);
        let apple = hw.gpus.iter().any(|g| g.vendor == tllm_core::desktop::GpuVendor::Apple);
        if apple && hw.has_unified_memory() {
            // Strata `arena_budget.h`: Metal's recommendedMaxWorkingSetSize (2/3 of RAM below
            // 36 GiB, 3/4 above) less a 2 GiB keep-free reserve on Macs under 32 GiB.
            const GIB: u64 = 1 << 30;
            let ram = hw.total_ram_bytes.max(raw_vram);
            let working_set = if ram < 36 * GIB { ram / 3 * 2 } else { ram / 4 * 3 };
            let reserve = if ram < 32 * GIB { 2 * GIB } else { 0 };
            working_set.saturating_sub(reserve).min(((raw_vram as f64) * frac) as u64)
        } else if hw.has_unified_memory() {
            // Preserve OS + compositor headroom on unified-memory machines (APUs / iGPUs).
            ((raw_vram as f64) * frac.min(0.75)) as u64
        } else {
            ((raw_vram as f64) * frac) as u64
        }
    };
    let ram_bytes = if c.engine.host_memory_gb > 0 {
        (c.engine.host_memory_gb as u64) << 30
    } else if hw.avail_ram_bytes > 0 {
        hw.avail_ram_bytes
    } else {
        (hw.total_ram_bytes * 3) / 4
    };
    tllm_wgpu::TieredBudget { vram_bytes, ram_bytes, allow_mmap_stream: true }
}

/// Strict Desktop Mode download guard:
/// - Existing local `.gguf` file paths / directories on disk are allowed untouched.
/// - Every Hugging Face repo or short ID is validated against the curated Strata/LocalMaxxer/Colibri
///   allowlist via [`validate_desktop_source`] and resolved via [`resolve_desktop_source`].
/// - When `check_storage` is true, rejects downloads that exceed available free disk space.
pub(crate) fn guard_and_resolve_desktop_source(
    source: &str,
    hw: &DesktopHardware,
    check_storage: bool,
) -> Result<(String, Option<&'static DesktopModel>)> {
    if Path::new(source).exists() {
        return Ok((source.to_string(), None));
    }
    let dm = validate_desktop_source(source)?;
    if check_storage {
        let fit = assess_fit(hw, dm);
        if fit.tier == FitTier::InsufficientStorage {
            bail!("Desktop Mode storage check failed for {}: {}", dm.label, fit.reason);
        }
    }
    let resolved = resolve_desktop_source(source, hw)?;
    Ok((resolved, Some(dm)))
}

/// Human-friendly fit tier badge (optionally ANSI color-coded for CLI/TUI).
pub(crate) fn fit_tier_badge(tier: FitTier, color: bool) -> &'static str {
    match (tier, color) {
        (FitTier::OptimalVram, true) => "\x1b[1;32m✓ Optimal VRAM\x1b[0m",
        (FitTier::OptimalVram, false) => "✓ Optimal VRAM",
        (FitTier::TieredRamVram, true) => "\x1b[1;33m⚡ Tiered RAM+VRAM\x1b[0m",
        (FitTier::TieredRamVram, false) => "⚡ Tiered RAM+VRAM",
        (FitTier::SsdStreaming, true) => "\x1b[1;36m💾 SSD Stream\x1b[0m",
        (FitTier::SsdStreaming, false) => "💾 SSD Stream",
        (FitTier::InsufficientStorage, true) => "\x1b[1;31m✗ Low Disk\x1b[0m",
        (FitTier::InsufficientStorage, false) => "✗ Low Disk",
        (FitTier::Incompatible, true) => "\x1b[1;31m✗ Too Large\x1b[0m",
        (FitTier::Incompatible, false) => "✗ Too Large",
    }
}

pub(crate) fn print_desktop_hardware_summary(hw: &DesktopHardware) {
    println!("TueriLLM Desktop Hardware (v{})", env!("CARGO_PKG_VERSION"));
    println!("  OS / Arch:     {}/{}  ({} CPU cores)", hw.os, hw.arch, hw.cpu_cores);
    println!(
        "  System RAM:    {} available / {} total",
        human(hw.avail_ram_bytes.max((hw.total_ram_bytes * 3) / 4)),
        human(hw.total_ram_bytes)
    );
    println!(
        "  Free Storage:  {} free / {} total  (cache: {})",
        human(hw.storage_free_bytes),
        human(hw.storage_total_bytes),
        hw.cache_dir.display()
    );
    if hw.gpus.is_empty() {
        println!("  GPUs / iGPUs:  None detected (multi-threaded pure-Rust tiered CPU + mmap backend active)");
    } else {
        println!("  GPUs / iGPUs:  {} detected", hw.gpus.len());
        for (i, g) in hw.gpus.iter().enumerate() {
            let mem_kind = if g.unified_memory { "unified" } else { "VRAM" };
            let form = if g.integrated { "iGPU" } else { "dGPU" };
            println!(
                "    [{i}] {}  [{}/{} · {}]  {} {}, ~{:.0} GB/s",
                g.name,
                g.vendor,
                g.backend,
                form,
                human(g.vram_bytes),
                mem_kind,
                g.est_bw_gbs
            );
        }
    }
}

pub(crate) fn print_desktop_models_table(hw: &DesktopHardware) {
    let recs = recommend_models(hw);
    println!(
        "\n{:<22} {:<19} {:<13} {:>8} {:>9}  {:<20}  NOTES",
        "MODEL ID", "FIT TIER", "BEST PACK", "SIZE", "EST TOK/S", "ORIGIN"
    );
    for rec in &recs {
        let m = find_desktop_model(rec.model_id);
        let origin = m.map(|x| x.origin.to_string()).unwrap_or_default();
        let pack_name = rec.best_pack.map(|p| p.name).unwrap_or("-");
        let tps = if rec.est_tps > 0.0 { format!("~{:.0} t/s", rec.est_tps) } else { "-".to_string() };
        let extras = m
            .map(|x| {
                let mut tags = Vec::new();
                if x.has_vision {
                    tags.push("+vision");
                }
                if x.has_speculative {
                    tags.push("+spec");
                }
                tags.join(" ")
            })
            .unwrap_or_default();
        let badge = fit_tier_badge(rec.tier, false);
        println!(
            "{:<22} {:<19} {:<13} {:>6.1}GB {:>9}  {:<20}  {}{}",
            rec.model_id,
            badge,
            pack_name,
            rec.download_gb,
            tps,
            origin,
            if extras.is_empty() { String::new() } else { format!("[{extras}] ") },
            rec.reason
        );
    }
}

/// Print every pack that has an exact file list (name, files, total download) so the user sees what each
/// `tuerillm desktop pull <id>:<variant>` will fetch.
pub(crate) fn print_desktop_variants(hw: &DesktopHardware) {
    let mut first = true;
    for m in desktop_models() {
        if !m.packs.iter().any(|p| !p.files.is_empty()) {
            continue;
        }
        let best = assess_fit(hw, m).best_pack.map(|p| p.name);
        if first {
            println!("\nVariants with exact downloads (pull with `tuerillm desktop pull <model-id>:<variant>`):");
            first = false;
        }
        for p in m.packs.iter().filter(|p| !p.files.is_empty()) {
            let (tier, _, _) = tllm_core::desktop::classify_pack_for(hw, m, p);
            let star = if Some(p.name) == best { "  <- auto-pick" } else { "" };
            println!("  {}:{}  [{}]{}", m.id, p.download_summary(), fit_tier_badge(tier, false), star);
            for l in p.download_lines() {
                println!("      {l}");
            }
        }
    }
}

/// Print the exact download plan of the pack `source_ref` resolves to (variant, files, sizes, total).
pub(crate) fn print_pack_plan(source_ref: &str) {
    if let Some((m, p)) = find_pack_by_ref(source_ref) {
        if p.files.is_empty() {
            return;
        }
        println!(
            "Variant {} of {}: {} file(s), {} total",
            p.name,
            m.id,
            p.files.len(),
            tllm_core::desktop::fmt_gb(p.download_bytes())
        );
        for l in p.download_lines() {
            println!("  {l}");
        }
        if p.ram_extra_gb > 0.0 {
            println!(
                "  (needs ~{:.1} GiB of system RAM for the n-gram table, looked up once per token)",
                p.ram_extra_gb
            );
        }
        if p.drafter_gb > 0.0 {
            println!("  (drafter takes ~{:.2} GiB of VRAM when speculative decoding is on)", p.drafter_gb);
        }
    }
}

/// `tuerillm desktop status` / `tuerillm desktop hardware`
pub fn desktop_status(explicit: Option<&Path>, as_json: bool) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let hw = detect_desktop_hardware(&c.cache_dir());
    let recs = recommend_models(&hw);
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "mode": c.server.mode,
                "hardware": hw,
                "recommendations": recs,
                "catalog": desktop_models(),
            }))?
        );
        return Ok(());
    }
    print_desktop_hardware_summary(&hw);
    print_desktop_models_table(&hw);
    println!("\nTip: `tuerillm desktop pull <model-id>` or `tuerillm desktop serve <model-id>` (native /v1/* API on 127.0.0.1:8080)");
    Ok(())
}

/// `tuerillm desktop models` — list all curated Strata, LocalMaxxer & Colibri models with fit tiers.
pub fn desktop_models_cmd(explicit: Option<&Path>, as_json: bool) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let hw = detect_desktop_hardware(&c.cache_dir());
    let recs = recommend_models(&hw);
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "catalog_count": desktop_models().len(),
                "hardware": {
                    "os": hw.os,
                    "arch": hw.arch,
                    "total_vram_gb": hw.total_vram_gb(),
                    "total_ram_gb": hw.total_ram_gb(),
                    "free_storage_gb": hw.free_storage_gb(),
                },
                "models": recs,
                "catalog": desktop_models(),
            }))?
        );
        return Ok(());
    }
    println!(
        "Strata, LocalMaxxer & Colibri Curated Desktop Catalog ({} models)  ·  VRAM {:.1} GiB  ·  RAM {:.1} GiB  ·  Free Disk {:.1} GiB",
        desktop_models().len(),
        hw.total_vram_gb(),
        hw.total_ram_gb(),
        hw.free_storage_gb()
    );
    print_desktop_models_table(&hw);
    print_desktop_variants(&hw);
    println!(
        "\nPull any model:   tuerillm desktop pull <model-id>   (or <model-id>:<pack>, e.g. qwen4-35b-a3b:3.5bpw, glimmer:3.1bpw)"
    );
    println!("Serve for IDE:    tuerillm desktop serve <model-id>   (native OpenAI /v1/* API on 127.0.0.1:8080)");
    Ok(())
}

/// `tuerillm desktop serve [MODEL] [--port 8080]`
pub async fn desktop_serve(explicit: Option<&Path>, a: DesktopServeArgs) -> Result<()> {
    let loaded = Config::load(explicit)?;
    // Default to loopback + standard port 8080 unless the caller or config explicitly overrode them.
    let host = a.host.unwrap_or_else(|| {
        if loaded.config.server.mode == RunMode::Desktop && !loaded.config.server.host.is_empty() {
            loaded.config.server.host.clone()
        } else {
            "127.0.0.1".to_string()
        }
    });
    let port = a.port.unwrap_or(loaded.config.server.port);
    serve(
        explicit,
        ServeArgs {
            model_pos: a.model,
            host: Some(host),
            port: Some(port),
            mcp_api_key: a.mcp_api_key,
            jwt_secret_file: a.jwt_secret_file,
            session_file: a.session_file,
            parent_pid: a.parent_pid,
            loops: a.loops,
            idle_timeout_secs: a.idle_timeout_secs,
            tls_cert: a.tls_cert,
            tls_key: a.tls_key,
            tls_self_signed: a.tls_self_signed,
            backend: a.backend,
            max_context: a.max_context,
            offline: a.offline,
            pull_only: a.pull_only,
            log_format: a.log_format,
            log_level: a.log_level,
            mode_override: Some(RunMode::Desktop),
            ..Default::default()
        },
    )
    .await
}

pub async fn serve(explicit: Option<&Path>, a: ServeArgs) -> Result<()> {
    let loaded = Config::load(explicit)?;
    let mut c = loaded.config;
    if let Some(mode) = a.mode_override {
        c.server.mode = mode;
    }
    if let Some(h) = a.host {
        c.server.host = h;
    }
    if let Some(p) = a.port {
        c.server.port = p;
    }
    if !a.api_keys.is_empty() {
        c.server.api_keys = a.api_keys;
    }
    if let Some(mk) = a.mcp_api_key {
        c.server.mcp_api_key = mk;
    }
    if let Some(jf) = a.jwt_secret_file {
        c.server.jwt_secret = format!("file:{jf}");
    }
    if let Some(idle) = a.idle_timeout_secs {
        c.server.idle_timeout_secs = idle;
    }
    if let Some(g) = a.gpus {
        c.engine.gpus = g;
    }
    if let Some(par) = a.parallel {
        c.engine.parallel = par;
    } else if let Some(tp) = a.tensor_parallel_size {
        c.engine.parallel = if tp <= 1 { "dp1".into() } else { format!("tp{tp}") };
    } else if let Some(dp) = a.data_parallel_size {
        c.engine.parallel = format!("dp{dp}");
    } else if let Some(ep) = a.expert_parallel_size {
        c.engine.parallel = if ep <= 1 { "dp1".into() } else { format!("ep{ep}") };
    } else if let Some(pp) = a.pipeline_parallel_size {
        c.engine.parallel = if pp <= 1 { "dp1".into() } else { format!("pp{pp}") };
    }
    if let Some(frac) = a.gpu_memory_utilization {
        c.engine.gpu_memory_fraction = frac;
    }
    if a.max_context {
        c.engine.default_context = 0;
    } else if let Some(ctx) = a.max_model_len {
        c.engine.default_context = ctx;
    }
    if let Some(seqs) = a.max_num_seqs {
        c.engine.max_seqs = seqs;
    }
    if let Some(bt) = a.max_num_batched_tokens {
        c.engine.max_batch_tokens = bt;
    }
    if let Some(cps) = a.chunked_prefill_size {
        c.engine.chunked_prefill_size = cps;
    }
    if a.enable_chunked_prefill || a.enable_mixed_chunk {
        c.engine.enable_mixed_chunk = true;
    }
    if a.no_enable_chunked_prefill {
        c.engine.enable_mixed_chunk = false;
    }
    if let Some(sp) = a.schedule_policy {
        c.engine.schedule_policy = sp.to_ascii_lowercase();
    }
    if a.async_scheduling {
        c.engine.async_scheduling = true;
    }
    if a.no_async_scheduling {
        c.engine.async_scheduling = false;
    }
    if let Some(t) = a.long_prefill_token_threshold {
        c.engine.long_prefill_token_threshold = t;
    }
    if let Some(kvd) = a.kv_cache_dtype {
        c.engine.kv_cache_dtype = tllm_core::config::normalize_kv_cache_dtype(&kvd);
    } else {
        c.engine.kv_cache_dtype = tllm_core::config::normalize_kv_cache_dtype(&c.engine.kv_cache_dtype);
    }
    if let Some(bs) = a.block_size {
        c.engine.kv_block_size = bs;
    }
    if let Some(isq) = a.isq {
        c.engine.isq = isq;
    }
    if let Some(qp) = a.quant_policy {
        c.engine.quant_policy = qp;
    }
    if a.allow_low_bit {
        c.engine.allow_low_bit = true;
    }
    if a.enable_prefix_caching {
        c.engine.prefix_cache = true;
    }
    if a.no_enable_prefix_caching {
        c.engine.prefix_cache = false;
    }
    if a.enforce_eager {
        c.engine.cuda_graphs = false;
    }
    if let Some(cg_bs) = a.cuda_graph_max_bs {
        c.engine.cuda_graph_max_bs = cg_bs;
    }
    if !a.cuda_graph_sizes.is_empty() {
        let mut sizes = a.cuda_graph_sizes.clone();
        sizes.sort_unstable();
        sizes.dedup();
        c.engine.cuda_graph_batch_sizes = sizes.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    }
    if a.disable_custom_all_reduce {
        c.engine.allreduce_strategy = "host".into();
    } else if let Some(ar) = a.allreduce_strategy {
        c.engine.allreduce_strategy = ar.to_ascii_lowercase();
    }
    if let Some(sc_json) = &a.speculative_config {
        let v: serde_json::Value =
            serde_json::from_str(sc_json).with_context(|| format!("invalid --speculative-config JSON: {sc_json}"))?;
        if let Some(m) = v.get("method").or_else(|| v.get("algorithm")).and_then(|x| x.as_str()) {
            c.engine.speculative = tllm_core::config::normalize_speculative_mode(m);
        }
        if let Some(nt) = v
            .get("num_speculative_tokens")
            .or_else(|| v.get("spec_tokens"))
            .or_else(|| v.get("prompt_lookup_max"))
            .and_then(|x| x.as_u64())
        {
            c.engine.spec_tokens = nt as u32;
        }
        if let Some(dm) = v.get("model").or_else(|| v.get("draft_model")).and_then(|x| x.as_str()) {
            c.engine.spec_draft_model = dm.to_string();
        }
        if let Some(mb) = v.get("max_batch_size").or_else(|| v.get("spec_max_batch")).and_then(|x| x.as_u64()) {
            c.engine.spec_max_batch = mb as u32;
        }
    }
    if let Some(spec_mode) = a.speculative {
        c.engine.speculative = tllm_core::config::normalize_speculative_mode(&spec_mode);
    } else {
        c.engine.speculative = tllm_core::config::normalize_speculative_mode(&c.engine.speculative);
    }
    if let Some(dm) = a.speculative_model {
        c.engine.spec_draft_model = dm;
    }
    if let Some(st) = a.spec_tokens {
        c.engine.spec_tokens = st;
    }
    if let Some(smb) = a.spec_max_batch {
        c.engine.spec_max_batch = smb;
    }
    if a.spec_in_step {
        c.engine.spec_in_step = true;
    }
    if a.no_spec_in_step {
        c.engine.spec_in_step = false;
    }
    if let Some(cert) = a.tls_cert {
        c.server.tls_cert = cert;
    }
    if let Some(key) = a.tls_key {
        c.server.tls_key = key;
    }
    if a.tls_self_signed {
        let (cert, key) = if !c.server.tls_cert.is_empty() && !c.server.tls_key.is_empty() {
            (PathBuf::from(&c.server.tls_cert), PathBuf::from(&c.server.tls_key))
        } else {
            let cfg_path = explicit.map(Path::to_path_buf).or(loaded.file.clone()).unwrap_or_else(default_write_path);
            crate::tls::self_signed_paths(&cfg_path)
        };
        if !(cert.exists() && key.exists()) {
            let hosts = crate::tls::default_san_hosts(&c);
            crate::tls::generate_self_signed(&cert, &key, &hosts)?;
            tracing::info!(cert = %cert.display(), ?hosts, "generated self-signed TLS certificate");
        }
        c.server.tls_cert = cert.to_string_lossy().into_owned();
        c.server.tls_key = key.to_string_lossy().into_owned();
        tracing::info!("HTTPS with a self-signed certificate; clients verify it with `--cacert {}`", c.server.tls_cert);
    }
    if let Some(f) = a.log_format {
        c.log.format = f;
    }
    if let Some(l) = a.log_level {
        c.log.level = l;
    }
    if a.offline {
        c.hub.offline = true;
    }
    if !a.models.is_empty() {
        let task_cli = a.task.clone().unwrap_or_default();
        c.models = a
            .models
            .iter()
            .map(|m| {
                if let Some((name, source)) = m.split_once('=') {
                    Ok(ModelEntry {
                        name: name.into(),
                        source: source.into(),
                        task: task_cli.clone(),
                        ..Default::default()
                    })
                } else {
                    let name = a.served_model_name.clone().unwrap_or_else(|| short_model_name(m));
                    Ok(ModelEntry {
                        name,
                        source: m.clone(),
                        task: task_cli.clone(),
                        default: true,
                        ..Default::default()
                    })
                }
            })
            .collect::<Result<_>>()?;
    } else if let Some(pos_src) = a.model_pos {
        let name = a.served_model_name.unwrap_or_else(|| short_model_name(&pos_src));
        c.models = vec![ModelEntry {
            name,
            source: pos_src,
            task: a.task.clone().unwrap_or_default(),
            default: true,
            ..Default::default()
        }];
    }
    let _ = (
        a.trust_remote_code,
        &a.dtype,
        a.enable_auto_tool_choice,
        &a.tool_call_parser,
        &a.reasoning_parser,
        a.no_enable_log_requests,
    ); // Compatibility flags accepted cleanly from vLLM / SGLang Helm charts.
    let chat_template_override = match &a.chat_template {
        Some(p) => {
            Some(std::fs::read_to_string(p).with_context(|| format!("reading --chat-template {}", p.display()))?)
        }
        None => None,
    };
    init_logging(&c);
    if let Some(f) = &loaded.file {
        tracing::info!("config: {}", f.display());
    }
    for p in c.validate() {
        if p.starts_with("warning") {
            tracing::warn!("{p}");
        } else {
            bail!("config error: {p}");
        }
    }
    if c.models.is_empty() {
        bail!("no models configured: run `tuerillm setup`, `tuerillm desktop`, `tuerillm config model add NAME SOURCE`, or pass --model NAME=SOURCE");
    }

    let backend_pref = if a.backend.is_empty() {
        std::env::var("TLLM_BACKEND").unwrap_or_else(|_| "auto".into())
    } else {
        a.backend.clone()
    }
    .trim()
    .to_ascii_lowercase();

    let desktop_hw = detect_desktop_hardware(&c.cache_dir());
    let is_desktop = c.server.mode == RunMode::Desktop;
    if is_desktop && backend_pref != "mock" {
        for m in &mut c.models {
            if !Path::new(&m.source).exists() {
                let (resolved, dm) = guard_and_resolve_desktop_source(&m.source, &desktop_hw, false)?;
                if let Some(dm) = dm {
                    tracing::info!(
                        model = %m.name,
                        catalog_id = %dm.id,
                        resolved = %resolved,
                        "Desktop Mode allowlist verified"
                    );
                }
                m.source = resolved;
            }
        }
    }

    // Make sure weights are on disk (also the whole job of an init container).
    let mut locals = vec![];
    if backend_pref != "mock" || a.pull_only {
        let h = hub(&c, is_desktop)?;
        for m in &c.models {
            // Safetensors embed models (e.g. Mistral Embed) are served from a local dir,
            // not pulled as GGUF; keep `locals` aligned with `c.models`.
            if let Some(dir) = embed_model_dir(m) {
                locals.push(HubResolvedPaths { main: dir.join("model.safetensors"), mmproj: None, draft: None });
                continue;
            }
            if let Some(dir) = hf_chat_model_dir(m) {
                locals.push(HubResolvedPaths { main: dir.join("config.json"), mmproj: None, draft: None });
                continue;
            }
            locals.push(ensure_local(&h, &c, m, is_desktop.then_some(&desktop_hw)).await?);
        }
    }
    if a.pull_only {
        println!("all {} model(s) present in {}", c.models.len(), c.cache_dir().display());
        return Ok(());
    }

    let mut runtimes = vec![];
    #[allow(unused_mut)]
    let mut discovered_gpus = Vec::new();
    if backend_pref == "mock" {
        tracing::warn!("MOCK backend: responses are synthetic; for API integration testing only");
        for m in &c.models {
            let kind = infer_mock_kind(m);
            let mut rt = tllm_server::mock_runtime(&m.name, kind, 1);
            rt.source = m.source.clone();
            runtimes.push(rt);
        }
    } else {
        let cuda_gpus = if matches!(backend_pref.as_str(), "wgpu" | "cpu") {
            vec![]
        } else {
            crate::cuda_discover().unwrap_or_default()
        };
        let use_cuda = cfg!(all(feature = "cuda", not(target_os = "macos")))
            && !cuda_gpus.is_empty()
            && !matches!(backend_pref.as_str(), "wgpu" | "cpu");

        if backend_pref == "cuda" && !use_cuda {
            bail!(
                "--backend cuda requested, but no NVIDIA CUDA GPU is available on this host/build \
                 (use `--backend auto`, `--backend wgpu`, or `--backend cpu`)"
            );
        }

        if use_cuda {
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            {
                let gpus_all = cuda_gpus;
                if a.autotune {
                    if let Some((m0, loc0)) = c.models.first().zip(locals.first()) {
                        let p0 = &loc0.main;
                        let task_h = (!m0.task.is_empty()).then_some(m0.task.as_str());
                        let spec0 = if p0.extension().and_then(|s| s.to_str()) == Some("gguf") {
                            ModelSpec::from_gguf(&Gguf::open(p0)?)?
                        } else {
                            ModelSpec::from_hf_dir(p0, task_h)?
                        };
                        let prof = TuneProfile::parse(&a.tune_profile);
                        let hw = HostHardware::detect(gpus_all.clone());
                        let rec = autotune(&hw, &spec0, prof);
                        tracing::info!(
                            "AutoTune ({:?}): layout={} kv={} isq={} ctx={} max_users={}",
                            prof,
                            rec.parallel,
                            rec.kv_cache_dtype,
                            rec.isq,
                            rec.recommended_context,
                            rec.max_simultaneous_users
                        );
                        rec.apply_to(&mut c);
                    }
                }
                for (m, loc) in c.models.iter().zip(&locals) {
                    let path = &loc.main;
                    if let Some(dir) = embed_model_dir(m) {
                        runtimes.push(hf_non_gguf_runtime(&c, m, &dir, &gpus_all)?);
                        continue;
                    }
                    if let Some(dir) = hf_chat_model_dir(m) {
                        runtimes.push(hf_chat_runtime(&c, m, &dir, &gpus_all)?);
                        continue;
                    }
                    if path.extension().and_then(|s| s.to_str()) != Some("gguf") {
                        runtimes.push(hf_non_gguf_runtime(&c, m, path, &gpus_all)?);
                        continue;
                    }
                    let mut spec = {
                        let g = Gguf::open(path)?;
                        ModelSpec::from_gguf(&g)?
                    };
                    if let Some(tk) = ModelKind::from_task_str(&m.task) {
                        spec.kind = tk;
                    }
                    let g = Gguf::open(path)?;
                    if !spec.supported() {
                        bail!(
                            "{}: architecture {:?} is not supported yet (see docs/VLLM_REPLACEMENT.md)",
                            m.name,
                            spec.arch.name()
                        );
                    }
                    if !spec.below_quality_floor.is_empty() && !is_desktop {
                        if c.engine.quant_policy == "strict" && !c.engine.allow_low_bit {
                            bail!(
                                "{}: weights use {:?}, below 4-bit quality floor under quant_policy=strict; pass --allow-low-bit or set engine.quant_policy = \"warn\"",
                                m.name,
                                spec.below_quality_floor
                            );
                        } else if c.engine.quant_policy == "warn" {
                            tracing::warn!(
                                "{}: serving sub-4-bit quantization {:?} — expect higher perplexity vs Q4_K/Q6_K/Q8_0",
                                m.name,
                                spec.below_quality_floor
                            );
                        }
                    }
                    let sel = gpu::select(&gpus_all, if m.gpus.is_empty() { &c.engine.gpus } else { &m.gpus });
                    let context = effective_context(&c, m, &spec);
                    let plan = planner::plan(&plan_input(
                        &c,
                        &spec,
                        &sel,
                        context,
                        if m.parallel.is_empty() { None } else { Some(m.parallel.as_str()) },
                    ))
                    .with_context(|| format!("placing {}", m.name))?;
                    tracing::info!(
                        "{}: {:?} ({} replica(s)) on GPUs {:?}, ~{:.0} tok/s single stream",
                        m.name,
                        plan.strategy,
                        plan.replicas,
                        plan.gpus_used,
                        plan.est_decode_tps
                    );
                    let n_reps = plan.replicas.max(1);
                    let gpus_per_rep = (plan.gpus_used.len() / n_reps).max(1);
                    let spec_mode_req = if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
                        "off".to_string()
                    } else if !m.speculative.is_empty() {
                        tllm_core::config::normalize_speculative_mode(&m.speculative)
                    } else {
                        c.engine.speculative.clone()
                    };
                    let eff_kv_dtype = if m.kv_cache_dtype.is_empty() {
                        c.engine.kv_cache_dtype.as_str()
                    } else {
                        m.kv_cache_dtype.as_str()
                    };
                    let eff_kv_norm = tllm_core::config::normalize_kv_cache_dtype(eff_kv_dtype);
                    let eff_isq = if m.isq.is_empty() { c.engine.isq.as_str() } else { m.isq.as_str() };
                    let explicit_draft = if !c.engine.spec_draft_model.is_empty() {
                        let raw = &c.engine.spec_draft_model;
                        let expanded = raw
                            .strip_prefix("~/")
                            .and_then(|rest| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(rest)))
                            .unwrap_or_else(|| PathBuf::from(raw));
                        expanded.is_file().then_some(expanded)
                    } else {
                        None
                    };
                    let mut backends = Vec::with_capacity(n_reps);
                    // An explicit capture list caps `cuda_graph_max_bs` at its largest size.
                    let graph_sizes = tllm_core::config::parse_batch_sizes(&c.engine.cuda_graph_batch_sizes)?;
                    for rep_idx in 0..n_reps {
                        let rep_ordinals = &plan.gpus_used
                            [rep_idx * gpus_per_rep..((rep_idx + 1) * gpus_per_rep).min(plan.gpus_used.len())];
                        let rep_gpus: Vec<GpuInfo> =
                            sel.iter().filter(|gpu_info| rep_ordinals.contains(&gpu_info.ordinal)).cloned().collect();
                        let slice_gpus = if rep_gpus.is_empty() { sel.as_slice() } else { rep_gpus.as_slice() };
                        backends.push(tllm_cuda::backend::load(tllm_cuda::backend::LoadRequest {
                            spec: &spec,
                            gguf: &g,
                            plan: &plan,
                            gpus: slice_gpus,
                            path: path.as_path(),
                            kv_cache_dtype: &eff_kv_norm,
                            kv_block_size: c.engine.kv_block_size as usize,
                            isq: eff_isq,
                            mmproj_override: loc.mmproj.clone(),
                            draft_override: explicit_draft.clone().or_else(|| loc.draft.clone()),
                            speculative: spec_mode_req.clone(),
                            gpu_memory_fraction: c.engine.gpu_memory_fraction as f32,
                            cuda_graphs: c.engine.cuda_graphs,
                            cuda_graph_max_bs: graph_sizes
                                .last()
                                .map_or(c.engine.cuda_graph_max_bs as usize, |&m| m as usize),
                            cuda_graph_batch_sizes: graph_sizes.iter().map(|&b| b as usize).collect(),
                            chunked_prefill_size: c.engine.chunked_prefill_size as usize,
                            allreduce_strategy: c.engine.allreduce_strategy.clone(),
                        })?);
                    }
                    runtimes.push(runtime_from(&c, m, &g, &spec, backends, chat_template_override.as_deref(), true)?);
                }
                discovered_gpus = gpus_all;
            }
        } else {
            // Non-NVIDIA cross-platform path: Apple Silicon (Metal), AMD/Intel (Vulkan/DX12), or tiered CPU via `tllm-wgpu`.
            let force_cpu = backend_pref == "cpu";
            let budget = build_desktop_tiered_budget(&desktop_hw, &c, force_cpu);
            let primary_label = if force_cpu {
                "CPU (forced via backend=cpu)".to_string()
            } else if let Some(pg) = desktop_hw.primary_gpu() {
                format!("{} [{}/{}]", pg.name, pg.vendor, pg.backend)
            } else {
                "CPU (no GPU adapter detected)".to_string()
            };
            tracing::info!(
                device = %primary_label,
                vram_budget = %human(budget.vram_bytes),
                ram_budget = %human(budget.ram_bytes),
                mmap_stream = budget.allow_mmap_stream,
                "using cross-platform tllm-wgpu / tiered CPU GGUF backend"
            );
            for (m, loc) in c.models.iter().zip(&locals) {
                let path = &loc.main;
                if path.extension().and_then(|s| s.to_str()) != Some("gguf") {
                    bail!(
                        "{}: non-GGUF model ({}) currently requires an NVIDIA CUDA GPU; use a GGUF pack on Apple/AMD/Intel/CPU",
                        m.name,
                        path.display()
                    );
                }
                let g = Gguf::open(path)?;
                let mut spec = ModelSpec::from_gguf(&g)?;
                if let Some(tk) = ModelKind::from_task_str(&m.task) {
                    spec.kind = tk;
                }
                if !spec.below_quality_floor.is_empty() && !is_desktop {
                    if c.engine.quant_policy == "strict" && !c.engine.allow_low_bit {
                        bail!(
                            "{}: weights use {:?}, below 4-bit quality floor under quant_policy=strict; pass --allow-low-bit or set engine.quant_policy = \"warn\"",
                            m.name,
                            spec.below_quality_floor
                        );
                    } else if c.engine.quant_policy == "warn" {
                        tracing::warn!(
                            "{}: serving sub-4-bit quantization {:?} — expect higher perplexity vs Q4_K/Q6_K/Q8_0",
                            m.name,
                            spec.below_quality_floor
                        );
                    }
                }
                let spec_mode_req = if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
                    "off".to_string()
                } else if !m.speculative.is_empty() {
                    tllm_core::config::normalize_speculative_mode(&m.speculative)
                } else {
                    tllm_core::config::normalize_speculative_mode(&c.engine.speculative)
                };
                let explicit_draft = if !c.engine.spec_draft_model.is_empty() {
                    let raw = &c.engine.spec_draft_model;
                    let expanded = raw
                        .strip_prefix("~/")
                        .and_then(|rest| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(rest)))
                        .unwrap_or_else(|| PathBuf::from(raw));
                    expanded.is_file().then_some(expanded)
                } else {
                    None
                };
                // Desktop `auto` loads only a drafter the user configured: a drafter GGUF that came with the
                // repo (DFlash-2 / dspark) runs on the CPU today, which the GPU-only desktop rule forbids and
                // which measured as a net loss (Glimmer Ora 3.1bpw: 0% acceptance, 1.9 tok/s). Opt in with
                // `speculative = "dflash"` / `"draft"`. GPU-native self-speculation (Dory2 loop_draft) and
                // n-gram lookup are unaffected.
                let draft_path = match spec_mode_req.as_str() {
                    "off" | "ngram" => None,
                    "auto" => explicit_draft,
                    _ => explicit_draft.or_else(|| loc.draft.clone()),
                };
                let backend = tllm_wgpu::load_desktop_backend_with_spec(
                    path,
                    budget,
                    None,
                    draft_path.as_deref(),
                    &spec_mode_req,
                )
                .with_context(|| format!("loading {} with tllm-wgpu desktop backend", m.name))?;
                // `tllm-wgpu` uses per-sequence contiguous KV storage, so disable block-level prefix sharing.
                runtimes.push(runtime_from(&c, m, &g, &spec, vec![backend], chat_template_override.as_deref(), false)?);
            }
        }
    }

    tracing::info!(
        mode = %c.server.mode,
        endpoint = %format!("{}://{}:{}", crate::tls::scheme(&c), c.server.host, c.server.port),
        "TueriLLM server ready"
    );

    let mcp = if c.mcp.iter().any(|m| m.enabled) {
        let cfgs: Vec<tllm_tools::McpServerConfig> = c
            .mcp
            .iter()
            .filter(|m| m.enabled)
            .map(|m| serde_json::from_value(serde_json::to_value(m).unwrap()).context("mcp entry"))
            .collect::<Result<_>>()?;
        let hub = tllm_tools::McpHub::start(cfgs).await;
        tracing::info!("MCP servers up: {:?}", hub.servers());
        Some(Arc::new(hub))
    } else {
        None
    };
    let session_file = a
        .session_file
        .map(PathBuf::from)
        .or_else(|| (c.server.mode == RunMode::Desktop).then(tllm_core::jwt::default_desktop_session_path));
    let state = tllm_server::build_state_with_runtime(
        c,
        loaded.file,
        discovered_gpus,
        runtimes,
        mcp,
        session_file,
        a.parent_pid,
        a.loops,
    )?;
    tllm_server::run(state).await
}

/// If a model's source is a local directory holding a safetensors embed model (model
/// weights + `tokenizer.json`), return that directory. Such models are served directly
/// rather than pulled/opened as GGUF.
fn embed_model_dir(m: &ModelEntry) -> Option<PathBuf> {
    let dir = PathBuf::from(&m.source);
    (dir.is_dir() && dir.join("model.safetensors").exists() && dir.join("tokenizer.json").exists()).then_some(dir)
}

fn infer_mock_kind(m: &ModelEntry) -> ModelKind {
    if let Some(k) = ModelKind::from_task_str(&m.task) {
        return k;
    }
    let l = format!("{} {}", m.name, m.source).to_ascii_lowercase();
    if l.contains("whisper") || l.contains("moonshine") || l.contains("parakeet") || l.contains("stt") {
        ModelKind::Stt
    } else if l.contains("kokoro")
        || l.contains("parler")
        || l.contains("orpheus")
        || l.contains("bark")
        || l.contains("tts")
    {
        ModelKind::Tts
    } else if l.contains("music") || l.contains("ace-step") || l.contains("stable-audio") {
        ModelKind::Music
    } else if l.contains("wan")
        || l.contains("ltx-video")
        || l.contains("cogvideo")
        || l.contains("hunyuan")
        || l.contains("video")
    {
        ModelKind::Video
    } else if l.contains("omni") || l.contains("ultravox") || l.contains("minicpm-o") {
        ModelKind::Omni
    } else if l.contains("rerank") {
        ModelKind::Reranker
    } else if l.contains("classif") || l.contains("sentiment") {
        ModelKind::Classifier
    } else if l.contains("embed") || l.contains("bge") || l.contains("bert") || l.contains("roberta") {
        ModelKind::Embedding
    } else {
        ModelKind::Chat
    }
}

/// A local Hugging Face directory holding a Nemotron-H checkpoint (`config.json` with
/// `model_type = nemotron_h`, sharded `model-*.safetensors`, `tokenizer.json`): served by the CUDA
/// Nemotron-H backend straight from the BF16 safetensors (quantized to `Q8_0` on load).
fn hf_chat_model_dir(m: &ModelEntry) -> Option<PathBuf> {
    let dir = PathBuf::from(&m.source);
    if !dir.is_dir() || !dir.join("tokenizer.json").is_file() {
        return None;
    }
    let cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let mt = cfg.get("model_type")?.as_str()?;
    (matches!(mt, "nemotron_h" | "dory2" | "inkling2" | "inkling2_loop")
        || tllm_core::hf_gguf::supported_model_type(mt))
    .then_some(dir)
}

/// Runtime for a Hugging Face Nemotron-H safetensors directory (see [`hf_chat_model_dir`]).
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn hf_chat_runtime(c: &Config, m: &ModelEntry, dir: &Path, gpus_all: &[GpuInfo]) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::engine::{spawn, Backend, EngineOptions};
    let spec = ModelSpec::from_hf_dir(dir, None)?;
    let cfg_json: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let is_dory2 = spec.arch == tllm_core::arch::Arch::Dory2;
    let is_universal =
        cfg_json.get("model_type").and_then(Value::as_str).is_some_and(tllm_core::hf_gguf::supported_model_type);
    let is_inkling = matches!(cfg_json.get("model_type").and_then(Value::as_str), Some("inkling2" | "inkling2_loop"));
    let tok = tllm_core::tokenizer::Tokenizer::from_hf_dir(dir)?;
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let bos = tok.bos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let eos = tok.eos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let tmpl_src = std::fs::read_to_string(dir.join("chat_template.jinja")).ok().or_else(|| {
        let tc: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json")).ok()?).ok()?;
        tc.get("chat_template")?.as_str().map(str::to_string)
    });
    let template = match tmpl_src {
        Some(src) => Some(tllm_core::template::ChatTemplate::new(&src, &bos, &eos)?),
        None => None,
    };
    let mut stop_ids: Vec<u32> = tok.eos.into_iter().collect();
    for s in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
        if let Some(id) = tok.token_id(s) {
            stop_ids.push(id);
        }
    }
    stop_ids.sort_unstable();
    stop_ids.dedup();

    let sel = gpu::select(gpus_all, if m.gpus.is_empty() { &c.engine.gpus } else { &m.gpus });
    let first = sel.first().or_else(|| gpus_all.first());
    let ordinal = first.map(|g| g.ordinal as usize).unwrap_or(0);
    let cc = first.map(|g| g.cc).unwrap_or_else(|| ComputeCap::new(8, 0));
    let context = effective_context(c, m, &spec) as usize;
    let kv_dtype =
        if m.kv_cache_dtype.is_empty() { c.engine.kv_cache_dtype.as_str() } else { m.kv_cache_dtype.as_str() };
    let max_rows = if c.engine.chunked_prefill_size > 0 { c.engine.chunked_prefill_size as usize } else { 2048 };
    let kv_cache_dtype = tllm_core::config::normalize_kv_cache_dtype(kv_dtype).to_string();
    let spec_mode = if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
        "off".to_string()
    } else if !m.speculative.is_empty() {
        tllm_core::config::normalize_speculative_mode(&m.speculative)
    } else {
        tllm_core::config::normalize_speculative_mode(&c.engine.speculative)
    };
    let (be, model_spec_tokens): (Box<dyn Backend>, usize) = if is_universal {
        let eff_isq = if m.isq.is_empty() { c.engine.isq.as_str() } else { m.isq.as_str() };
        let mut be = tllm_cuda::universal::UniversalBackend::load_hf(
            dir,
            tllm_cuda::universal::UniversalLoadOpts {
                ordinal,
                cc,
                kv_bytes_budget: 0,
                vram_expert_budget: None,
                kv_cache_dtype,
                kv_block_size: c.engine.kv_block_size as usize,
                max_context: context,
                isq: tllm_cuda::quant::IsqMode::parse(eff_isq)?,
            },
        )
        .with_context(|| format!("load HF safetensors model {}", m.name))?;
        let graph_sizes = tllm_core::config::parse_batch_sizes(&c.engine.cuda_graph_batch_sizes)?;
        be.configure_runtime(
            c.engine.cuda_graphs,
            graph_sizes.iter().max().map_or(c.engine.cuda_graph_max_bs as usize, |&m| m as usize),
            &graph_sizes.iter().map(|&b| b as usize).collect::<Vec<_>>(),
        );
        tracing::info!("{}: loaded from safetensors {} (shared HF quant loader)", m.name, dir.display());
        (Box::new(be), 0)
    } else if is_dory2 {
        let cfg = tllm_cuda::dory2::Dory2Config::from_hf_json(&cfg_json)?;
        let draft_loops = tllm_cuda::dory2::draft_loops_for(&spec_mode);
        let be = tllm_cuda::dory2::Dory2Backend::load_hf(
            dir,
            cfg,
            tllm_cuda::dory2::Dory2LoadOpts {
                ordinal,
                cc,
                kv_bytes_budget: 0,
                kv_cache_dtype,
                kv_block_size: c.engine.kv_block_size as usize,
                max_context: context,
                max_rows,
                max_seqs: tllm_cuda::dory2::default_max_seqs(),
                draft_loops,
            },
        )
        .with_context(|| format!("load Dory2 safetensors model {}", m.name))?;
        tracing::info!("{}: loaded Dory2 from safetensors {}", m.name, dir.display());
        let spec_tok = (if m.spec_tokens > 0 { m.spec_tokens } else { c.engine.spec_tokens }) as usize;
        (Box::new(be), if draft_loops > 0 { spec_tok.max(1) } else { 0 })
    } else if is_inkling {
        let cfg = tllm_cuda::inkling::InkConfig::from_hf_json(&cfg_json)?;
        let be = tllm_cuda::inkling::InklingBackend::load_hf(
            dir,
            cfg,
            tllm_cuda::inkling::InkLoadOpts {
                ordinal,
                cc,
                kv_bytes_budget: 0,
                kv_cache_dtype,
                kv_block_size: c.engine.kv_block_size as usize,
                max_context: context,
                max_rows,
            },
        )
        .with_context(|| format!("load Inkling-2 safetensors model {}", m.name))?;
        tracing::info!("{}: loaded Inkling-2 from safetensors {}", m.name, dir.display());
        (Box::new(be), 0)
    } else {
        let cfg = tllm_cuda::nemotron_h::NhConfig::from_hf_json(&cfg_json)?;
        let par = if m.parallel.is_empty() { c.engine.parallel.as_str() } else { m.parallel.as_str() };
        let par_lc = par.trim().to_ascii_lowercase();
        let tp_req = par_lc.strip_prefix("tp").or_else(|| par_lc.strip_prefix("ep"));
        let ordinals: Vec<usize> = if sel.len() > 1 && tp_req.is_some() {
            let want = tp_req.and_then(|s| s.parse::<usize>().ok()).unwrap_or(sel.len()).max(1);
            sel.iter().take(want).map(|g| g.ordinal as usize).collect()
        } else {
            vec![ordinal]
        };
        let be = tllm_cuda::nemotron_h::NemotronHBackend::load_hf(
            dir,
            cfg,
            tllm_cuda::nemotron_h::NhLoadOpts {
                ordinal,
                ordinals,
                cc,
                kv_bytes_budget: 0,
                kv_cache_dtype,
                kv_block_size: c.engine.kv_block_size as usize,
                max_context: context,
                max_rows,
                max_seqs: tllm_cuda::nemotron_h::default_max_seqs(),
                allreduce_strategy: c.engine.allreduce_strategy.clone(),
            },
        )
        .with_context(|| format!("load Nemotron-H safetensors model {}", m.name))?;
        tracing::info!("{}: loaded Nemotron-H TP{} from safetensors {}", m.name, be.world(), dir.display());
        (Box::new(be), 0)
    };
    let replica = spawn(
        be,
        EngineOptions {
            max_batch_tokens: (if m.max_batch_tokens > 0 { m.max_batch_tokens } else { c.engine.max_batch_tokens })
                as usize,
            max_seqs: (if m.max_seqs > 0 { m.max_seqs } else { c.engine.max_seqs }) as usize,
            prefix_cache: false,
            model_spec_tokens,
            fixed_spec_block: model_spec_tokens > 0,
            enable_mixed_chunk: c.engine.enable_mixed_chunk,
            schedule_policy: tllm_core::scheduler::SchedulePolicy::parse(&c.engine.schedule_policy),
            async_scheduling: c.engine.async_scheduling,
            long_prefill_token_threshold: c.engine.long_prefill_token_threshold as usize,
            ..Default::default()
        },
        &m.name,
    );
    Ok(tllm_server::ModelRuntime {
        name: m.name.clone(),
        arch: spec.arch.clone(),
        kind: spec.kind,
        tokenizer: Arc::new(tok),
        grammar_pieces,
        special_mask,
        template,
        replicas: vec![replica],
        stop_ids,
        max_context: context,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: m.source.clone(),
    })
}

/// Build a servable runtime for any non-GGUF Hugging Face model directory (`Safetensors`, `ONNX`, `BIN`):
/// Mistral Embed tower, BERT/RoBERTa/XLM-R/ModernBERT/BGE embeddings & rerankers & classifiers,
/// Whisper/Moonshine STT, Kokoro/Parler/Orpheus TTS, ACE-Step/MusicGen, and Wan2.1/LTX-Video!
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn hf_non_gguf_runtime(
    c: &Config,
    m: &ModelEntry,
    path_or_dir: &Path,
    gpus_all: &[GpuInfo],
) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::arch::Arch;
    use tllm_core::engine::{spawn, Backend, EngineOptions};
    let dir = if path_or_dir.is_file() { path_or_dir.parent().unwrap_or(path_or_dir) } else { path_or_dir };
    let task_hint = (!m.task.is_empty()).then_some(m.task.as_str());
    let spec = ModelSpec::from_hf_dir(dir, task_hint)?;
    let tok = Arc::new(tllm_core::tokenizer::Tokenizer::from_hf_dir(dir)?);
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let eos = tok.eos;

    let sel = gpu::select(gpus_all, if m.gpus.is_empty() { &c.engine.gpus } else { &m.gpus });
    let ordinal = sel.first().map(|g| g.ordinal as usize).unwrap_or(0);

    let (arch, kind, max_ctx, backend): (Arch, ModelKind, usize, Box<dyn Backend>) =
        if spec.arch == Arch::MistralContrastive && dir.join("model.safetensors").is_file() && !gpus_all.is_empty() {
            let be = tllm_cuda::embed::EmbedBackend::load(
                dir.join("model.safetensors"),
                ordinal,
                tllm_cuda::embed::EmbedConfig::default(),
            )
            .with_context(|| format!("load Mistral Embed model {}", m.name))?;
            (Arch::MistralContrastive, ModelKind::Embedding, 8192, Box::new(be))
        } else if spec.kind.is_bert_family() || spec.arch == Arch::GgufEmbed {
            let hint = ModelKind::from_task_str(&m.task).or(Some(spec.kind));
            let be = tllm_cuda::media_st::SafetensorsBertBackend::load(dir, hint)
                .with_context(|| format!("load Safetensors BERT model {}", m.name))?;
            let k = be.kind();
            let ctx = be.info().max_context;
            (Arch::GgufEmbed, k, ctx, Box::new(be))
        } else {
            let be = tllm_cuda::media_st::HfMediaBackend::load(dir, spec.kind, tok.clone())
                .with_context(|| format!("load HF media model {}", m.name))?;
            (spec.arch.clone(), spec.kind, spec.max_context as usize, Box::new(be))
        };

    tracing::info!("{}: loaded {} [{}] from {}", m.name, kind.as_str(), arch.name(), dir.display());
    let replica = spawn(
        backend,
        EngineOptions {
            max_batch_tokens: c.engine.max_batch_tokens as usize,
            max_seqs: c.engine.max_seqs as usize,
            prefix_cache: false,
            enable_mixed_chunk: c.engine.enable_mixed_chunk,
            schedule_policy: tllm_core::scheduler::SchedulePolicy::parse(&c.engine.schedule_policy),
            async_scheduling: c.engine.async_scheduling,
            long_prefill_token_threshold: c.engine.long_prefill_token_threshold as usize,
            ..Default::default()
        },
        &m.name,
    );
    Ok(tllm_server::ModelRuntime {
        name: m.name.clone(),
        arch,
        kind,
        tokenizer: tok,
        grammar_pieces,
        special_mask,
        template: None,
        replicas: vec![replica],
        stop_ids: eos.into_iter().collect(),
        max_context: max_ctx.max(512),
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: m.source.clone(),
    })
}

/// Wire a loaded backend (one per data-parallel replica) into a servable runtime.
fn runtime_from(
    c: &Config,
    m: &ModelEntry,
    g: &Gguf,
    spec: &ModelSpec,
    backends: Vec<Box<dyn tllm_core::engine::Backend>>,
    chat_template_override: Option<&str>,
    allow_prefix_cache: bool,
) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::engine::{spawn, EngineOptions};
    let tok = tllm_core::tokenizer::Tokenizer::from_gguf(g)?;
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let tid = |s: &str| tok.token_id(s);
    let bos = tok.bos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let eos = tok.eos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let template = match chat_template_override.or_else(|| g.get_str("tokenizer.chat_template")) {
        Some(src) => Some(tllm_core::template::ChatTemplate::new(src, &bos, &eos)?),
        None => None,
    };
    // End-of-turn markers across Llama-3, Qwen/ChatML, Mistral, Gemma, Glimmer, Command-R, DeepSeek.
    let mut stop_ids: Vec<u32> = tok.eos.into_iter().collect();
    for s in [
        "<|eot|>",
        "<|eot_id|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|call|>",
        "<|end|>",
        "<end_of_turn>",
        "<eos>",
        "<|tool_response>",
        "<|END_OF_TURN_TOKEN|>",
        "<｜end▁of▁sentence｜>",
        // Inkling 1 / 2: the assistant turn ends with this (each block ends with `<|end_message|>`).
        "<|content_model_end_sampling|>",
    ] {
        if let Some(id) = tid(s) {
            stop_ids.push(id);
        }
    }
    stop_ids.sort_unstable();
    stop_ids.dedup();
    // `UniversalBackend`, `GemmaBackend` (`enable_paged_kv`), and `MuseGlimmerTpBackend` (`enable_paged_kv`)
    // honor `block_table` through `PagedKvPool`, so automatic prefix caching works end-to-end!
    // Only recurrent-state `NemoChonk` / `Inkling2` / `Ling` (KDA state; causal-conv state; and single-GPU contiguous `MuseGlimmer` fallback) disable it.
    let single_gpu_glimmer = spec.arch == tllm_core::arch::Arch::MuseGlimmer && c.engine.parallel == "dp1";
    // Qwen3-MoE GGUFs run on the per-sequence contiguous-KV hybrid backend (`tllm-cuda::qwen35`), which cannot adopt
    // shared prefix blocks.
    let contiguous_kv_qwen3moe = spec.arch == tllm_core::arch::Arch::Qwen
        && g.architecture() == Some("qwen3moe")
        && std::env::var_os("TLLM_QWEN3MOE_UNIVERSAL").is_none();
    let prefix_cache = allow_prefix_cache
        && c.engine.prefix_cache
        && !matches!(
            spec.arch,
            tllm_core::arch::Arch::NemoChonk
                | tllm_core::arch::Arch::Inkling2
                | tllm_core::arch::Arch::NemotronH
                | tllm_core::arch::Arch::Dory2
                | tllm_core::arch::Arch::Qwen4
                | tllm_core::arch::Arch::Qwen35
                | tllm_core::arch::Arch::Lfm2
                | tllm_core::arch::Arch::Ling
                | tllm_core::arch::Arch::DeepSeek41
                | tllm_core::arch::Arch::Glm5
                | tllm_core::arch::Arch::Hy4
                | tllm_core::arch::Arch::MiniMaxM3
        )
        && !single_gpu_glimmer
        && !contiguous_kv_qwen3moe;
    let spec_mode_str = if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
        "off".to_string()
    } else if !m.speculative.is_empty() {
        tllm_core::config::normalize_speculative_mode(&m.speculative)
    } else {
        tllm_core::config::normalize_speculative_mode(&c.engine.speculative)
    };
    let spec_tok_cnt = (if m.spec_tokens > 0 { m.spec_tokens } else { c.engine.spec_tokens }) as usize;
    let is_desktop_runtime = !allow_prefix_cache && c.server.mode == RunMode::Desktop;
    // On Desktop Mode in `auto`/`on`, enable zero-VRAM n-gram prompt-lookup fallback alongside
    // neural drafters (`propose_draft` runs first; when no draft GGUF is loaded, `ngram` activates
    // automatically with adaptive-K shrinking and zero overhead when there is no n-gram match).
    // On Desktop Mode in `auto`/`on`, enable zero-VRAM lossless `SharedSuffixDrafter` prompt-lookup
    // fallback alongside neural drafters (`propose_draft` runs first; `TLLM_SUFFIX_DRAFT=0` falls
    // back to plain n-gram). On Server Mode, keep `ngram` opt-in (`--speculative ngram`, which
    // measured +56% JSON / +12% code on Gemma 4 Q8_0) so non-repetitive B=5 batches avoid
    // speculative verify probe overhead (measured -19% on Cascade-3 B=5).
    let ngram_spec_tokens = if spec_mode_str == "ngram" {
        spec_tok_cnt
    } else if is_desktop_runtime && matches!(spec_mode_str.as_str(), "auto" | "on") {
        spec_tok_cnt.clamp(4, 8)
    } else {
        0
    };
    let model_spec_tokens =
        if matches!(spec_mode_str.as_str(), "auto" | "on" | "dflash" | "mtp" | "draft" | "loop_draft") {
            spec_tok_cnt
        } else {
            0
        };
    // Model-native drafters (`DFlash2` block-diffusion on `MuseGlimmer` and 1-layer `MTP` on
    // `NemoChonk`) always propose their full `spec_tok_cnt` depth: `verify_draft` runs `K + 1`
    // rows in a single weight-bandwidth-bound `gemv_*_v4` pass, whereas adaptive shrinking is
    // reserved for zero-model `ngram` lookup.
    let is_fixed_model_spec = model_spec_tokens > 0 && ngram_spec_tokens == 0;
    let eff_max_batch = (if m.max_batch_tokens > 0 { m.max_batch_tokens } else { c.engine.max_batch_tokens }) as usize;
    let eff_max_seqs = (if m.max_seqs > 0 { m.max_seqs } else { c.engine.max_seqs }) as usize;
    let sched_policy = tllm_core::scheduler::SchedulePolicy::parse(&c.engine.schedule_policy);
    // TP `MuseGlimmer` + `DFlash2`: batched spec rounds inside the step by default. Its `AdaptiveK`
    // controller measures plain decode vs draft+verify per batch size and drafts nothing (plain
    // decode) when spec does not pay, so B = 2..spec_max_batch is safe; production always has
    // background sequences, so B = 1-only spec would never run. `TLLM_SPEC_IN_STEP=0` opts out.
    let spec_in_step = c.engine.spec_in_step
        || (matches!(spec.arch, tllm_core::arch::Arch::MuseGlimmer | tllm_core::arch::Arch::Ripple)
            && model_spec_tokens > 0
            && !single_gpu_glimmer);
    let replicas = backends
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            spawn(
                b,
                EngineOptions {
                    max_batch_tokens: eff_max_batch,
                    max_seqs: eff_max_seqs,
                    prefix_cache,
                    ngram_spec_tokens,
                    model_spec_tokens,
                    spec_max_batch: c.engine.spec_max_batch as usize,
                    enable_mixed_chunk: c.engine.enable_mixed_chunk,
                    schedule_policy: sched_policy,
                    fixed_spec_block: is_fixed_model_spec,
                    async_scheduling: c.engine.async_scheduling,
                    spec_in_step,
                    long_prefill_token_threshold: c.engine.long_prefill_token_threshold as usize,
                },
                &format!("{}-{i}", m.name),
            )
        })
        .collect::<Vec<_>>();
    Ok(tllm_server::ModelRuntime {
        name: m.name.clone(),
        arch: spec.arch.clone(),
        kind: spec.kind,
        tokenizer: Arc::new(tok),
        grammar_pieces,
        special_mask,
        template,
        max_context: effective_context(c, m, spec) as usize,
        replicas,
        stop_ids,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: m.source.clone(),
    })
}

fn effective_context(c: &Config, m: &ModelEntry, spec: &ModelSpec) -> u64 {
    let raw = if m.context > 0 { m.context as u64 } else { c.engine.default_context as u64 };
    if raw == 0 {
        spec.max_context
    } else {
        raw.min(spec.max_context)
    }
}

fn plan_input<'a>(
    c: &'a Config,
    spec: &'a ModelSpec,
    gpus: &'a [GpuInfo],
    context: u64,
    parallel: Option<&'a str>,
) -> PlanInput<'a> {
    let host =
        if c.engine.host_memory_gb > 0 { c.engine.host_memory_gb as u64 } else { host_ram_bytes() / 2 / (1 << 30) };
    PlanInput {
        spec,
        gpus,
        memory_fraction: c.engine.gpu_memory_fraction,
        parallel: parallel.unwrap_or(&c.engine.parallel),
        expert_offload: &c.engine.expert_offload,
        host_memory_bytes: host << 30,
        context,
        kv_dtype_bytes: if c.engine.kv_cache_dtype == "fp8" { 1 } else { 2 },
        max_seqs: c.engine.max_seqs as u64,
    }
}

fn host_ram_bytes() -> u64 {
    let ram = DesktopHardware::detect(Path::new("."), vec![]).total_ram_bytes;
    if ram > 0 {
        ram
    } else {
        64 << 30
    }
}

#[allow(dead_code)]
struct HubResolvedPaths {
    main: PathBuf,
    mmproj: Option<PathBuf>,
    draft: Option<PathBuf>,
}

async fn ensure_local(
    h: &Hub,
    c: &Config,
    m: &ModelEntry,
    desktop_hw: Option<&DesktopHardware>,
) -> Result<HubResolvedPaths> {
    let apply_entry_draft = |manifest_draft: Option<PathBuf>| -> Option<PathBuf> {
        if m.draft.is_empty() {
            manifest_draft
        } else if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
            None
        } else {
            let dp = Path::new(&m.draft);
            if dp.is_file() {
                Some(dp.to_path_buf())
            } else {
                manifest_draft
            }
        }
    };
    let p = Path::new(&m.source);
    if p.exists() {
        return Ok(HubResolvedPaths { main: p.to_path_buf(), mmproj: None, draft: apply_entry_draft(None) });
    }
    if let Some(hw) = desktop_hw {
        let _ = validate_desktop_source(&m.source)?;
        let r = ModelRef::parse(&m.source).with_context(|| {
            format!("model {}: source {:?} is neither a file nor a Hugging Face ref", m.name, m.source)
        })?;
        if let Some(l) = h.find_local(&r) {
            return Ok(HubResolvedPaths { main: l.main, mmproj: l.mmproj, draft: apply_entry_draft(l.draft) });
        }
        if let Ok(dm) = validate_desktop_source(&m.source) {
            let fit = assess_fit(hw, dm);
            if fit.tier == FitTier::InsufficientStorage {
                bail!("Desktop Mode storage check failed for {}: {}", dm.label, fit.reason);
            }
        }
        if c.hub.offline {
            bail!("model {} ({}) is not in {} and hub.offline is set", m.name, m.source, c.cache_dir().display());
        }
        tracing::info!("pulling {} for model {}", m.source, m.name);
        let l = h.pull(&r, progress_printer()).await?;
        return Ok(HubResolvedPaths { main: l.main, mmproj: l.mmproj, draft: apply_entry_draft(l.draft) });
    }
    let r = ModelRef::parse(&m.source)
        .with_context(|| format!("model {}: source {:?} is neither a file nor a Hugging Face ref", m.name, m.source))?;
    if let Some(l) = h.find_local(&r) {
        return Ok(HubResolvedPaths { main: l.main, mmproj: l.mmproj, draft: apply_entry_draft(l.draft) });
    }
    if c.hub.offline {
        bail!("model {} ({}) is not in {} and hub.offline is set", m.name, m.source, c.cache_dir().display());
    }
    tracing::info!("pulling {} for model {}", m.source, m.name);
    let l = h.pull(&r, progress_printer()).await?;
    Ok(HubResolvedPaths { main: l.main, mmproj: l.mmproj, draft: apply_entry_draft(l.draft) })
}

fn progress_printer() -> impl Fn(tllm_hub::Progress) + Send + Sync {
    let last = std::sync::Mutex::new(std::collections::HashMap::<String, u64>::new());
    move |p: tllm_hub::Progress| {
        let mut l = last.lock().unwrap();
        let pct = (p.downloaded * 100).checked_div(p.total).unwrap_or(0);
        let prev = l.entry(p.file.clone()).or_insert(u64::MAX);
        if *prev != pct && (pct.is_multiple_of(5) || p.downloaded == p.total) {
            *prev = pct;
            eprintln!("  {:>3}%  {} / {}  {}", pct, human(p.downloaded), human(p.total), p.file);
        }
    }
}

pub async fn pull(explicit: Option<&Path>, a: PullArgs) -> Result<()> {
    if a.model.contains('[') || a.model.contains(']') {
        let cleaned = a.model.replace(['[', ']'], "");
        bail!("invalid model reference `{}`: remove the square brackets (try `{cleaned}`)", a.model);
    }
    let c = Config::load(explicit)?.config;
    let eff_mode = a.mode_override.unwrap_or(c.server.mode);
    let (source_ref, allow_low_bit) = if eff_mode == RunMode::Desktop {
        let hw = detect_desktop_hardware(&c.cache_dir());
        let (resolved, dm) = guard_and_resolve_desktop_source(&a.model, &hw, !a.dry_run)?;
        if let Some(dm) = dm {
            let fit = assess_fit(&hw, dm);
            println!("Desktop Mode: {}  →  {}  [{}]", dm.label, resolved, fit_tier_badge(fit.tier, false));
        }
        (resolved, true)
    } else if ModelRef::parse(&a.model).is_ok() {
        (a.model, a.allow_low_bit)
    } else if let Some(entry) = tllm_core::catalog::find_by_id_or_source(&a.model) {
        println!("Catalog: {}  →  {}", entry.label, entry.source);
        (entry.source.to_string(), true)
    } else {
        let base = a.model.split(':').next().unwrap_or(&a.model).trim();
        if let Some(dm) = find_desktop_model(base) {
            let hw = detect_desktop_hardware(&c.cache_dir());
            let resolved = resolve_desktop_source(&a.model, &hw)?;
            println!("Curated model: {}  →  {}", dm.label, resolved);
            (resolved, true)
        } else {
            (a.model, a.allow_low_bit)
        }
    };
    print_pack_plan(&source_ref);
    let h = hub(&c, allow_low_bit)?;
    let r = ModelRef::parse(&source_ref)?;
    let mut res = h.resolve(&r).await?;
    if let Some((_, pack)) = find_pack_by_ref(&source_ref).filter(|(_, p)| !p.files.is_empty()) {
        // The catalog lists the exact download: check the live repo agrees (names and sizes), and skip the vision
        // projector, which the desktop GPU graphs do not use.
        res.mmproj = None;
        let want: Vec<(&str, u64)> = pack.files.iter().map(|f| (f.name, f.bytes)).collect();
        let have: Vec<(String, u64)> =
            res.files.iter().chain(res.draft.iter()).map(|f| (f.path.clone(), f.size)).collect();
        let ok = want.len() == have.len()
            && want.iter().all(|(n, b)| have.iter().any(|(hn, hb)| hn.rsplit('/').next() == Some(*n) && hb == b));
        if !ok {
            bail!(
                "Hugging Face lists different files for {source_ref} than the catalog (catalog: {want:?}, repo: {have:?}); \
                 update the catalog before pulling"
            );
        }
    }
    println!("{}  quant {}  ({} file(s), {})", res.model_ref, res.quant, res.files.len(), human(res.total_bytes()));
    if let Some(m) = &res.mmproj {
        println!("  vision projector: {}", m.path);
    }
    if let Some(d) = &res.draft {
        println!("  draft / MTP head: {} ({})", d.path, human(d.size));
    }
    for f in &res.files {
        println!("  file: {} ({})", f.path, human(f.size));
    }
    println!("  other variants: {}", res.variants.join(", "));
    if a.dry_run {
        return Ok(());
    }
    let l = h.pull_resolved(&res, progress_printer()).await?;
    println!("ready: {}", l.main.display());
    Ok(())
}

/// `tuerillm search <query>` — find GGUF repos on Hugging Face, then optionally pull one.
pub async fn search(explicit: Option<&Path>, a: SearchArgs) -> Result<()> {
    use std::io::IsTerminal;

    let c = Config::load(explicit)?.config;
    let eff_mode = a.mode_override.unwrap_or(c.server.mode);
    if eff_mode == RunMode::Desktop {
        println!(
            "Note: Desktop Mode restricts downloads to curated Strata, LocalMaxxer & Colibri models \
             (run `tuerillm desktop models`, or pass `--mode server` to pull arbitrary Hugging Face repos).\n"
        );
    }
    if c.hub.offline {
        bail!("hub.offline is set; search needs network access");
    }
    let h = hub(&c, true)?;
    let query = a.query.join(" ");
    let hf_filter: Option<&str> = match a.modality.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("all") => None,
        Some("gguf") => Some("gguf"),
        Some("stt") | Some("asr") | Some("whisper") => Some("automatic-speech-recognition"),
        Some("tts") | Some("speech") => Some("text-to-speech"),
        Some("music") | Some("audio") => Some("text-to-audio"),
        Some("video") => Some("text-to-video"),
        Some("bert") | Some("embed") | Some("embeddings") => Some("sentence-similarity"),
        Some("rerank") | Some("classify") => Some("text-classification"),
        Some("omni") => None,
        _ if a.all => None,
        _ => Some("gguf"),
    };
    let hits = h.search_filtered(&query, hf_filter, a.limit).await?;
    if hits.is_empty() {
        println!("no Hugging Face models found for {query:?}");
        println!("tip: pass `--all` to search Safetensors & ONNX as well as GGUF, or run `tuerillm catalog`");
        return Ok(());
    }
    println!("{:>3}  {:<54} {:>8} {:>6}", "#", "REPO", "PULLS", "LIKES");
    for (i, hit) in hits.iter().enumerate() {
        println!(
            "{:>3}  {:<54} {:>8} {:>6}{}",
            i + 1,
            hit.repo,
            human_count(hit.downloads),
            human_count(hit.likes),
            if hit.gated { "  (gated)" } else { "" },
        );
    }

    // Which one to pull? Explicit --pull N, else prompt on a terminal, else just print a hint.
    let interactive = a.pull.is_none() && std::io::stdin().is_terminal();
    let choice: Option<usize> = match a.pull {
        Some(n) => Some(n),
        None if interactive => prompt(&format!("\nPull which number? [1-{}, Enter to skip]: ", hits.len()))?
            .map(|t| t.parse::<usize>().with_context(|| format!("{t:?} is not a number")))
            .transpose()?,
        None => {
            println!("\npull one with:  tuerillm pull <repo>[:QUANT]     (list quants: tuerillm show <repo>)");
            None
        }
    };
    let Some(n) = choice else { return Ok(()) };
    let hit = hits.get(n.wrapping_sub(1)).with_context(|| format!("no result #{n}"))?;
    if eff_mode == RunMode::Desktop {
        let _ = validate_desktop_source(&hit.repo)?;
    }

    // Resolve the repo; on a terminal, let the user pick a quant from the available variants.
    let r = ModelRef::parse(&hit.repo)?;
    let mut res = h.resolve(&r).await?;
    if interactive && res.variants.len() > 1 {
        println!("\nquants for {}:", hit.repo);
        for (i, v) in res.variants.iter().enumerate() {
            println!("  {:>2}  {}{}", i + 1, v, if *v == res.quant { "  (default)" } else { "" });
        }
        if let Some(t) = prompt(&format!("Which quant? [1-{}, Enter for {}]: ", res.variants.len(), res.quant))? {
            let i: usize = t.parse().with_context(|| format!("{t:?} is not a number"))?;
            let v = res.variants.get(i.wrapping_sub(1)).with_context(|| format!("no quant #{i}"))?.clone();
            let mut chosen = r.clone();
            chosen.quant = Some(v);
            res = h.resolve(&chosen).await?;
        }
    }

    println!(
        "\npulling {}  quant {}  ({} file(s), {})",
        res.model_ref,
        res.quant,
        res.files.len(),
        human(res.total_bytes())
    );
    let l = h.pull_resolved(&res, progress_printer()).await?;
    println!("ready: {}", l.main.display());
    println!("serve it:  tuerillm serve --model {}={}", short_model_name(&hit.repo), res.model_ref);
    Ok(())
}

/// Print a prompt and read one trimmed line; `None` if the user just pressed Enter.
fn prompt(msg: &str) -> Result<Option<String>> {
    print!("{msg}");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let t = line.trim();
    Ok((!t.is_empty()).then(|| t.to_string()))
}

pub fn list(explicit: Option<&Path>, as_json: bool) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let h = hub(&c, true)?;
    let models = h.list_local()?;
    if as_json {
        let rows: Vec<Value> = models
            .iter()
            .map(|m| {
                json!({
                    "model_ref": m.model_ref,
                    "quant": m.quant,
                    "total_bytes": m.total_bytes,
                    "draft": m.draft.is_some(),
                    "vision": m.mmproj.is_some(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if models.is_empty() {
        println!("no models in {} (try `tuerillm pull <owner/repo:QUANT>`)", c.cache_dir().display());
    }
    for m in models {
        println!(
            "{:<60} {:<12} {:>10}{}{}",
            m.model_ref,
            m.quant,
            human(m.total_bytes),
            if m.draft.is_some() { "  +draft" } else { "" },
            if m.mmproj.is_some() { "  +vision" } else { "" }
        );
    }
    Ok(())
}

/// Delete a downloaded model and forget it. `model` may be a configured name (`inkling-2-mini`),
/// a curated desktop id or alias (`inkling`, `dory2`), or a source (`owner/repo[:quant]`). The
/// files are deleted and its `[[models]]` entries are removed from the config file, so it no
/// longer shows up in the model pickers.
pub fn rm(explicit: Option<&Path>, model: &str) -> Result<()> {
    let loaded = Config::load(explicit)?;
    let c = loaded.config;
    let h = hub(&c, true)?;
    let lc = model.to_ascii_lowercase();
    let repo_of = |s: &str| s.split(':').next().unwrap_or(s).to_ascii_lowercase();
    // Every source this name stands for.
    let mut sources: Vec<String> =
        c.models.iter().filter(|m| m.name.to_ascii_lowercase() == lc).map(|m| m.source.clone()).collect();
    let curated = tllm_core::desktop::find_desktop_model(model);
    if let Some(d) = curated {
        let repos: Vec<String> = d.allowlisted_repos.iter().map(|r| r.to_ascii_lowercase()).collect();
        for m in &c.models {
            if repos.contains(&repo_of(&m.source)) {
                sources.push(m.source.clone());
            }
        }
        for l in h.list_local().unwrap_or_default() {
            if repos.contains(&repo_of(&l.model_ref)) {
                sources.push(format!("{}:{}", l.model_ref, l.quant));
            }
        }
    }
    if sources.is_empty() {
        if ModelRef::parse(model).is_err() {
            let names: Vec<&str> = c.models.iter().map(|m| m.name.as_str()).collect();
            bail!(
                "no model called {model:?}. Configured: {}. Use `tuerillm list` for downloaded models.",
                if names.is_empty() { "none".to_owned() } else { names.join(", ") }
            );
        }
        sources.push(model.to_owned());
    }
    sources.sort();
    sources.dedup();
    let mut freed_total = 0u64;
    let mut any_files = false;
    for src in &sources {
        match ModelRef::parse(src).map_err(anyhow::Error::from).and_then(|r| h.remove(&r).map_err(Into::into)) {
            Ok(n) => {
                any_files = true;
                freed_total += n;
                println!("deleted {src} ({})", human(n));
            }
            Err(e)
                if e.downcast_ref::<tllm_hub::HubError>()
                    .is_some_and(|e| matches!(e, tllm_hub::HubError::NotFound(_))) => {}
            Err(e) => return Err(e),
        }
    }
    let mut forgotten = 0;
    if let Some(f) = &loaded.file {
        forgotten += forget_configured(f, model, &sources)?;
    }
    if !any_files && forgotten == 0 {
        bail!("{model} is neither downloaded nor configured");
    }
    if any_files {
        println!("freed {}", human(freed_total));
    } else {
        println!("{model} was not downloaded");
    }
    if forgotten > 0 {
        println!("removed {forgotten} config entr{} for {model}", if forgotten == 1 { "y" } else { "ies" });
    }
    Ok(())
}

/// Remove `[[models]]` entries named `name` or pointing at `source` from the config file itself
/// (environment overrides are not written back). Returns how many were removed.
fn forget_configured(file: &Path, name: &str, sources: &[String]) -> Result<usize> {
    let Ok(text) = std::fs::read_to_string(file) else { return Ok(0) };
    let mut on_disk = Config::from_toml_str(&text)?;
    let before = on_disk.models.len();
    let lc = name.to_ascii_lowercase();
    let repo = |s: &str| s.split(':').next().unwrap_or(s).to_ascii_lowercase();
    on_disk.models.retain(|m| {
        let ms = m.source.to_ascii_lowercase();
        let mr = repo(&m.source);
        !(m.name.to_ascii_lowercase() == lc
            || sources.iter().any(|src| {
                let sl = src.to_ascii_lowercase();
                ms == sl || (!sl.contains(':') && mr == sl)
            }))
    });
    let removed = before - on_disk.models.len();
    if removed > 0 {
        if !on_disk.models.iter().any(|m| m.default) {
            if let Some(first) = on_disk.models.first_mut() {
                first.default = true;
            }
        }
        tllm_core::config::write_atomic(file, &on_disk.to_toml_string()?)?;
    }
    Ok(removed)
}

/// Open a model for inspection: local file, cached model, or remote headers only.
pub(crate) async fn open_for_inspect(c: &Config, source: &str) -> Result<(Gguf, String)> {
    let p = Path::new(source);
    if p.exists() {
        return Ok((Gguf::open(p)?, p.display().to_string()));
    }
    let h = hub(c, true)?;
    let r = ModelRef::parse(source)?;
    if let Some(l) = h.find_local(&r) {
        return Ok((Gguf::open(&l.main)?, l.main.display().to_string()));
    }
    if c.hub.offline {
        bail!("{source} is not cached and hub.offline is set");
    }
    let res = h.resolve(&r).await?;
    eprintln!(
        "reading GGUF headers of {} ({} shard(s)) without downloading the weights…",
        res.model_ref,
        res.files.len()
    );
    let client = reqwest::Client::builder().user_agent("tuerillm").build()?;
    let mut headers = vec![];
    for f in &res.files {
        let url = format!(
            "{}/{}/resolve/{}/{}",
            c.hub.endpoint.trim_end_matches('/'),
            res.model_ref.repo,
            res.model_ref.revision,
            f.path
        );
        let mut size: u64 = 16 << 20;
        loop {
            let mut req = client.get(&url).header("Range", format!("bytes=0-{}", size - 1));
            if let Some(t) = c.hf_token() {
                req = req.bearer_auth(t);
            }
            let resp = req.send().await?.error_for_status()?;
            let buf = resp.bytes().await?.to_vec();
            match tllm_gguf::parse_header(&buf, Path::new(&f.path)) {
                Ok(_) => {
                    headers.push((f.path.clone(), buf));
                    break;
                }
                Err(tllm_gguf::GgufError::Truncated(_)) if size < (512 << 20) && (buf.len() as u64) >= size => {
                    size *= 4
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok((Gguf::from_header_bytes(&headers)?, format!("{} (remote)", res.model_ref)))
}

pub async fn show(explicit: Option<&Path>, model: &str) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let (s, from) = open_spec_any(&c, model, None).await?;
    println!("{}  [{}]  {}", s.name, s.arch.name(), from);
    println!("  supported        {}", if s.supported() { "yes" } else { "no" });
    println!("  kind             {}", s.kind.as_str());
    println!("  weights          {}  ({})", human(s.weight_bytes), s.weight_types.join(", "));
    if let Some(m) = &s.moe {
        println!(
            "  experts          {} routed (top-{}) + {} shared; routed weights {}",
            m.experts,
            m.used,
            m.shared,
            human(s.routed_expert_bytes)
        );
    }
    println!("  read per token   {}", human(s.active_bytes_per_token));
    println!(
        "  layers           {} ({} attention, {} linear-state)",
        s.layers.len(),
        s.n_attention_layers(),
        s.layers.len() - s.n_attention_layers()
    );
    println!("  max context      {}", s.max_context);
    println!(
        "  KV per token     {} B (f16)   per 32k-token sequence {}",
        s.kv_bytes_per_token(2),
        human(s.seq_cache_bytes(32768, 2))
    );
    if let Some(cap) = s.final_logit_softcap {
        println!("  logit softcap    {cap}");
    }
    if s.below_quality_floor.is_empty() {
        println!("  quality floor    ok");
    } else {
        println!("  quality floor    BELOW ({:?}); serving needs engine.allow_low_bit", s.below_quality_floor);
    }
    let ready = crate::cuda_kernels_ready(&s.arch);
    println!("  CUDA kernels     {}", if ready { "available" } else { "not in this build (or disabled on macOS)" });
    println!("  Desktop backend  available (tllm-wgpu Metal/Vulkan/DX12 + tiered CPU)");
    Ok(())
}

/// Known cards for `plan --simulate`: (match, name, GiB, cc, GB/s).
/// (match key, display name, GiB, compute capability, GB/s)
type Card = (&'static str, &'static str, u64, (u32, u32), f64);
const CARDS: &[Card] = &[
    ("t4", "Tesla T4", 16, (7, 5), 320.0),
    ("2080ti", "RTX 2080 Ti", 11, (7, 5), 616.0),
    ("rtx8000", "Quadro RTX 8000", 48, (7, 5), 672.0),
    ("a10", "A10", 24, (8, 6), 600.0),
    ("a40", "A40", 48, (8, 6), 696.0),
    ("a6000", "RTX A6000", 48, (8, 6), 768.0),
    ("3090", "RTX 3090", 24, (8, 6), 936.0),
    ("a100", "A100 80GB", 80, (8, 0), 2039.0),
    ("l4", "L4", 24, (8, 9), 300.0),
    ("l40s", "L40S", 48, (8, 9), 864.0),
    ("l40", "L40", 48, (8, 9), 864.0),
    ("4090", "RTX 4090", 24, (8, 9), 1008.0),
    ("rtx6000ada", "RTX 6000 Ada", 48, (8, 9), 960.0),
    ("h100", "H100 80GB", 80, (9, 0), 3350.0),
    ("h200", "H200", 141, (9, 0), 4800.0),
    ("5090", "RTX 5090", 32, (12, 0), 1792.0),
    ("rtxpro6000", "RTX PRO 6000 Blackwell", 96, (12, 0), 1792.0),
    ("b200", "B200", 180, (10, 0), 8000.0),
];

fn simulate(spec: &str) -> Result<Vec<GpuInfo>> {
    let mut out = vec![];
    for part in spec.split(',') {
        let part = part.trim().to_lowercase().replace([' ', '-', '_'], "");
        let (n, card) = match part.split_once('x') {
            Some((n, c)) if n.chars().all(|ch| ch.is_ascii_digit()) && !n.is_empty() => {
                (n.parse::<u32>()?, c.to_string())
            }
            _ => (1, part.clone()),
        };
        let card = card.trim_start_matches("rtx").to_string();
        let found = CARDS.iter().find(|c| c.0 == card || c.0.trim_start_matches("rtx") == card).with_context(|| {
            format!("unknown GPU {card:?}; known: {}", CARDS.iter().map(|c| c.0).collect::<Vec<_>>().join(", "))
        })?;
        for _ in 0..n {
            let total = found.2 << 30;
            out.push(GpuInfo {
                ordinal: out.len() as u32,
                name: found.1.into(),
                cc: ComputeCap::new(found.3 .0, found.3 .1),
                total_bytes: total,
                free_bytes: total - (600 << 20),
                mem_bw_gbs: found.4,
                pcie_gen: match found.3 .0 {
                    7 => 3,
                    8 => 4,
                    _ => 5,
                },
                pcie_width: 16,
            });
        }
    }
    Ok(out)
}

pub async fn plan(explicit: Option<&Path>, a: PlanArgs) -> Result<()> {
    let mut c = Config::load(explicit)?.config;
    if let Some(h) = a.host_memory_gb {
        c.engine.host_memory_gb = h as u32;
    }
    let (spec, from) = open_spec_any(&c, &a.model, None).await?;
    let gpus = match &a.simulate {
        Some(s) => simulate(s)?,
        None => {
            let found = crate::cuda_discover()?;
            if found.is_empty() {
                bail!("no NVIDIA GPU visible here; use --simulate, e.g. --simulate 2xL40S, or run `tuerillm desktop status`");
            }
            gpu::select(&found, a.gpus.as_deref().unwrap_or(&c.engine.gpus))
        }
    };
    let context = a.context.unwrap_or(c.engine.default_context as u64).min(spec.max_context);
    let p = planner::plan(&plan_input(&c, &spec, &gpus, context, a.parallel.as_deref()))?;
    if a.json {
        println!("{}", serde_json::to_string_pretty(&json!({"model": spec.name, "source": from, "plan": p}))?);
        return Ok(());
    }
    let card = gpus.first().map(|g| g.name.clone()).unwrap_or_default();
    println!("{}  on {} x {}  ({})", spec.name, gpus.len(), card, from);
    let layout = match &p.strategy {
        Strategy::DataParallel { replicas } => {
            format!("{replicas} independent replica(s), one per GPU (best multi-user throughput)")
        }
        Strategy::TensorParallel { degree } => format!("tensor parallel across {degree} GPUs{}", reps(p.replicas)),
        Strategy::ExpertParallel { degree } => format!(
            "expert parallel across {degree} GPUs (experts sharded, attention tensor-parallel){}",
            reps(p.replicas)
        ),
        Strategy::PipelineParallel { stages } => format!("pipeline across {stages} GPUs"),
        Strategy::TieredExperts { gpus, vram_expert_bytes, host_expert_bytes } => format!(
            "tiered experts on {gpus} GPU(s): {} of experts in VRAM, {} in pinned host RAM",
            human(*vram_expert_bytes),
            human(*host_expert_bytes)
        ),
    };
    println!("  layout           {layout}");
    println!("  GPUs used        {:?}", p.gpus_used);
    println!("  weights / GPU    {}", human(p.weights_per_gpu.first().copied().unwrap_or(0)));
    println!("  KV + state room  {} per replica", human(p.kv_bytes));
    println!(
        "  users @ {context} ctx  {}   users @ 4k ctx  {}   (all replicas; max_seqs caps each)",
        p.max_full_context_seqs * p.replicas as u64,
        p.seqs_at_4k * p.replicas as u64
    );
    println!(
        "  decode estimate  ~{:.0} tok/s per stream, ~{:.0} with MTP/draft speculation",
        p.est_decode_tps, p.est_decode_tps_spec
    );
    for n in &p.notes {
        println!("  note             {n}");
    }
    println!("  (estimates from memory bandwidth and published card specs; measure on real hardware)");
    Ok(())
}

fn reps(n: usize) -> String {
    if n > 1 {
        format!(", x{n} replicas")
    } else {
        String::new()
    }
}

pub(crate) async fn open_spec_any(c: &Config, source: &str, task_hint: Option<&str>) -> Result<(ModelSpec, String)> {
    let p = Path::new(source);
    if p.exists() {
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("gguf") {
            return Ok((ModelSpec::from_gguf(&Gguf::open(p)?)?, p.display().to_string()));
        }
        return Ok((ModelSpec::from_hf_dir(p, task_hint)?, p.display().to_string()));
    }
    let h = hub(c, true)?;
    if let Ok(r) = ModelRef::parse(source) {
        if let Some(l) = h.find_local(&r) {
            if l.main.extension().and_then(|s| s.to_str()) == Some("gguf") {
                return Ok((ModelSpec::from_gguf(&Gguf::open(&l.main)?)?, l.main.display().to_string()));
            }
            return Ok((ModelSpec::from_hf_dir(&l.main, task_hint)?, l.main.display().to_string()));
        }
    }
    let (g, from) = open_for_inspect(c, source).await?;
    Ok((ModelSpec::from_gguf(&g)?, from))
}

pub(crate) fn print_autotune_report(rec: &AutoTuneRecommendation) {
    println!("\nTueriLLM Detect & AutoTune — {} ({})", rec.model_name, rec.model_kind);
    println!("  Profile:                  {:?}", rec.profile);
    println!(
        "  GPU Placement:            {} (gpus = {}, replicas = {})",
        rec.parallel, rec.gpus_selected, rec.replicas
    );
    println!("  VRAM Fraction:            {:.2}", rec.gpu_memory_fraction);
    println!("  KV Cache Precision:       {} (block_size = {})", rec.kv_cache_dtype, rec.kv_block_size);
    println!("  In-Situ Quant (ISQ):      {}", rec.isq);
    println!("  Recommended Context:      {} tokens", rec.recommended_context);
    println!("  Max Simultaneous Users:   {}", rec.max_simultaneous_users);
    println!("  Max Batched Tokens/Step:  {}", rec.max_batch_tokens);
    println!(
        "  Prefix Cache:             {}  |  Speculative: {} ({} tokens)",
        rec.prefix_cache, rec.speculative, rec.spec_tokens
    );
    if rec.est_single_stream_tps > 0.0 {
        println!(
            "  Throughput Estimate:      ~{:.0} tok/s single stream  |  ~{:.0} tok/s aggregate multi-user",
            rec.est_single_stream_tps, rec.est_aggregate_tps
        );
    }
    for r in &rec.rationale {
        println!("  • {r}");
    }
}

/// `tuerillm tune [MODEL]` — 1-step GPU + model detect-and-autotune.
pub async fn tune(explicit: Option<&Path>, a: TuneArgs) -> Result<()> {
    let (mut c, cfg_path) = if let Some(exp) = explicit.filter(|p| !p.exists()) {
        (Config::default(), exp.to_path_buf())
    } else {
        let loaded = Config::load(explicit)?;
        let p = loaded.file.or_else(|| explicit.map(Path::to_path_buf)).unwrap_or_else(default_write_path);
        (loaded.config, p)
    };
    let target = a
        .model
        .or_else(|| c.models.first().map(|m| m.source.clone()))
        .context("specify a MODEL (e.g. `tuerillm tune Qwen/Qwen3-8B-GGUF`) or configure [[models]] first")?;
    let task_hint = a.task.as_deref().or_else(|| {
        c.models
            .iter()
            .find(|m| m.source == target || m.name == target)
            .and_then(|m| (!m.task.is_empty()).then_some(m.task.as_str()))
    });
    let (spec, _from) = open_spec_any(&c, &target, task_hint).await?;
    let gpus = match &a.simulate {
        Some(s) => simulate(s)?,
        None => crate::cuda_discover()?,
    };
    let hw = HostHardware::detect(gpus);
    let prof = TuneProfile::parse(&a.profile);
    let rec = autotune(&hw, &spec, prof);
    if a.apply {
        rec.apply_to(&mut c);
        write_atomic(&cfg_path, &c.to_toml_string()?)?;
    }
    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "applied": a.apply,
                "config_path": cfg_path.display().to_string(),
                "hardware": hw,
                "recommendation": rec,
            }))?
        );
        return Ok(());
    }
    print_autotune_report(&rec);
    if a.apply {
        println!("\n✓ Applied AutoTuned configuration to {}", cfg_path.display());
    } else {
        println!(
            "\nTip: re-run with `--apply` to save to {}, or pass `--autotune` to `tuerillm serve`.",
            cfg_path.display()
        );
    }
    Ok(())
}

/// `tuerillm catalog` — list or pull curated popular multimodal Hugging Face models.
pub async fn catalog_cmd(explicit: Option<&Path>, a: CatalogArgs) -> Result<()> {
    let entries = catalog::by_modality(&a.modality);
    if a.json {
        println!("{}", serde_json::to_string_pretty(&entries)?);
        return Ok(());
    }
    if entries.is_empty() {
        bail!("unknown modality {:?}; try all, chat, omni, stt, tts, music, video, or bert", a.modality);
    }
    println!("{:>3}  {:<10} {:<38} {:<12} {:>7}  REPO", "#", "MODALITY", "MODEL", "FORMAT", "SIZE");
    for (i, e) in entries.iter().enumerate() {
        println!(
            "{:>3}  {:<10} {:<38} {:<12} {:>5.1}GB  {}",
            i + 1,
            e.kind.as_str(),
            e.label,
            e.format,
            e.approx_gb,
            e.source
        );
    }
    if let Some(n) = a.pull {
        let chosen = entries.get(n.wrapping_sub(1)).with_context(|| format!("no catalog entry #{n}"))?;
        pull(
            explicit,
            PullArgs {
                model: chosen.source.to_string(),
                allow_low_bit: true,
                dry_run: false,
                mode_override: a.mode_override,
            },
        )
        .await?;
    } else {
        println!("\nPull any entry with:  tuerillm catalog -m {} --pull <#>   or launch `tuerillm ui`", a.modality);
    }
    Ok(())
}

pub fn gpus() -> Result<()> {
    let mut any_printed = false;
    if crate::cuda_driver_present() {
        let list = crate::cuda_discover()?;
        if !list.is_empty() {
            println!("NVIDIA CUDA GPUs:");
            any_printed = true;
            for g in list {
                let f = gpu::features(g.cc);
                let caps = match f {
                    Some(f) => {
                        let mut v = vec![format!("{:?}", f.family)];
                        if f.bf16 {
                            v.push("bf16".into())
                        }
                        if f.fp8 {
                            v.push("fp8".into())
                        }
                        if f.fp4 {
                            v.push("fp4".into())
                        }
                        if f.cp_async {
                            v.push("cp.async".into())
                        }
                        v.join(" ")
                    }
                    None => "UNSUPPORTED (needs Turing sm_75 or newer)".into(),
                };
                println!(
                    "  [{}] {:<28} {}  {} total, {} free, ~{:.0} GB/s  {}",
                    g.ordinal,
                    g.name,
                    g.cc,
                    human(g.total_bytes),
                    human(g.free_bytes),
                    g.mem_bw_gbs,
                    caps
                );
            }
        }
    }

    let wgpu_adapters = tllm_wgpu::probe_adapters();
    if !wgpu_adapters.is_empty() {
        if any_printed {
            println!();
        }
        println!("Cross-Platform GPU / iGPU Adapters (tllm-wgpu: Metal / Vulkan / DX12):");
        any_printed = true;
        for a in &wgpu_adapters {
            let dg = wgpu_adapter_to_desktop_gpu(a);
            let mem_kind = if dg.unified_memory { "unified" } else { "est. VRAM" };
            let form = if dg.integrated { "iGPU" } else { "dGPU" };
            println!(
                "  [{}] {:<28} {}/{} ({})  {} {}, ~{:.0} GB/s",
                a.index,
                a.name,
                dg.vendor,
                dg.backend,
                form,
                human(dg.vram_bytes),
                mem_kind,
                dg.est_bw_gbs
            );
        }
    }

    if !any_printed {
        println!("No NVIDIA CUDA or wgpu hardware GPU/iGPU adapters detected.");
        println!("  Desktop Mode automatically runs on the multi-threaded pure-Rust tiered CPU + mmap backend.");
        println!("  NVIDIA servers: install NVIDIA driver 535+, or run Docker with --gpus all.");
    }
    Ok(())
}

pub async fn run_chat(explicit: Option<&Path>, a: RunArgs) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let eff_mode = a.mode_override.unwrap_or(c.server.mode);
    if eff_mode == RunMode::Desktop {
        if let Some(ref m) = a.model {
            if !Path::new(m).exists() && m.contains('/') {
                let hw = detect_desktop_hardware(&c.cache_dir());
                let _ = guard_and_resolve_desktop_source(m, &hw, false)?;
            }
        }
    }
    let host = if c.server.host == "0.0.0.0" { "127.0.0.1".to_string() } else { c.server.host.clone() };
    let url = a.url.clone().unwrap_or_else(|| format!("{}://{host}:{}", crate::tls::scheme(&c), c.server.port));
    let key = a.api_key.clone().or_else(|| c.api_keys().ok().and_then(|k| k.keys().next().cloned()));
    let client = a.tls.client(&c)?;
    let mut messages: Vec<Value> = vec![];
    if let Some(s) = &a.system {
        messages.push(json!({"role": "system", "content": s}));
    }
    let one_shot = a.prompt.is_some();
    if !one_shot {
        eprintln!(
            "chatting with {} at {url}  (/bye to quit, /clear to reset)",
            a.model.as_deref().unwrap_or("default model")
        );
    }
    let mut pending = a.prompt.clone();
    loop {
        let line = match pending.take() {
            Some(p) => p,
            None => {
                eprint!(">>> ");
                std::io::stderr().flush().ok();
                let mut s = String::new();
                if std::io::stdin().read_line(&mut s)? == 0 {
                    break;
                }
                s.trim_end().to_string()
            }
        };
        match line.as_str() {
            "" => continue,
            "/bye" | "/exit" | "/quit" => break,
            "/clear" => {
                messages.retain(|m| m["role"] == "system");
                continue;
            }
            _ => {}
        }
        messages.push(json!({"role": "user", "content": line}));
        let mut body = json!({"messages": messages, "stream": true});
        if let Some(m) = &a.model {
            body["model"] = json!(m);
        }
        if let Some(t) = a.temperature {
            body["temperature"] = json!(t);
        }
        if a.mcp {
            body["tools"] = json!([{"type": "mcp", "server_label": "*"}]);
        }
        let mut req = client.post(format!("{url}/v1/chat/completions")).json(&body);
        if let Some(k) = &key {
            req = req.bearer_auth(k);
        }
        let resp = req.send().await.with_context(|| format!("cannot reach {url}; is `tuerillm serve` running?"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            bail!("{status}: {}", resp.text().await.unwrap_or_default());
        }
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut answer = String::new();
        let mut in_reasoning = false;
        while let Some(chunk) = stream.next().await {
            buf.push_str(&String::from_utf8_lossy(&chunk?));
            while let Some(nl) = buf.find('\n') {
                let line: String = buf.drain(..=nl).collect();
                let Some(data) = line.trim().strip_prefix("data: ") else { continue };
                if data == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(data).unwrap_or_default();
                if let Some(e) = v.get("error") {
                    eprintln!("\nerror: {}", e["message"]);
                }
                let d = &v["choices"][0]["delta"];
                if let Some(r) = d["reasoning_content"].as_str() {
                    if a.show_reasoning {
                        if !in_reasoning {
                            eprint!("\x1b[2m");
                            in_reasoning = true;
                        }
                        eprint!("{r}");
                    }
                }
                if let Some(t) = d["content"].as_str() {
                    if in_reasoning {
                        eprintln!("\x1b[0m");
                        in_reasoning = false;
                    }
                    print!("{t}");
                    answer.push_str(t);
                    std::io::stdout().flush().ok();
                }
                if let Some(calls) = d["tool_calls"].as_array() {
                    for call in calls {
                        println!(
                            "\n[tool call] {}({})",
                            call["function"]["name"].as_str().unwrap_or("?"),
                            call["function"]["arguments"].as_str().unwrap_or("")
                        );
                    }
                }
            }
        }
        println!();
        messages.push(json!({"role": "assistant", "content": answer}));
        if one_shot {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_parsing() {
        let g = simulate("4xL4").unwrap();
        assert_eq!(g.len(), 4);
        assert_eq!(g[0].cc, ComputeCap::new(8, 9));
        let g = simulate("2xL40S, 1xT4").unwrap();
        assert_eq!(g.len(), 3);
        assert_eq!(g[2].name, "Tesla T4");
        assert_eq!(simulate("RTX5090").unwrap()[0].cc, ComputeCap::new(12, 0));
        assert!(simulate("3xV100").is_err());
    }

    #[test]
    fn desktop_guard_and_tiered_budget() {
        let gib = |n: u64| n << 30;
        let hw = DesktopHardware {
            os: "macos".into(),
            arch: "aarch64".into(),
            cpu_cores: 12,
            total_ram_bytes: gib(24),
            avail_ram_bytes: gib(18),
            storage_free_bytes: gib(200),
            storage_total_bytes: gib(512),
            // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
            cache_dir: std::env::temp_dir(),
            gpus: vec![DesktopGpu {
                name: "Apple M4 Pro GPU".into(),
                vendor: DesktopGpuVendor::Apple,
                backend: ComputeBackend::Metal,
                vram_bytes: gib(24),
                unified_memory: true,
                integrated: true,
                est_bw_gbs: 273.0,
            }],
        };

        // Allowlisted short ID resolves to an exact Strata/LocalMaxxer HF pack.
        let (resolved, dm) = guard_and_resolve_desktop_source("qwen4-35b-a3b", &hw, true).unwrap();
        assert_eq!(dm.unwrap().id, "qwen4-35b-a3b");
        assert!(resolved.contains('/'));

        // Arbitrary non-allowlisted HF repo is strictly blocked in Desktop Mode.
        assert!(guard_and_resolve_desktop_source("meta-llama/Llama-3.3-70B-Instruct", &hw, true).is_err());

        // Existing local file path stays allowed in Desktop Mode.
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let tmp_file = std::env::temp_dir().join(format!("tllm-local-guard-{}.gguf", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp_file, b"GGUF").unwrap();
        let (local_res, local_dm) = guard_and_resolve_desktop_source(tmp_file.to_str().unwrap(), &hw, true).unwrap();
        assert_eq!(local_res, tmp_file.to_str().unwrap());
        assert!(local_dm.is_none());
        std::fs::remove_file(&tmp_file).ok();

        // Low-disk storage guard blocks downloads when free disk is insufficient.
        let mut low_disk = hw.clone();
        low_disk.storage_free_bytes = gib(2);
        assert!(guard_and_resolve_desktop_source("lfm2.5-8b-a1b", &low_disk, true).is_err());

        // Tiered budget respects unified memory cap and `--backend cpu` (vram_bytes = 0).
        let cfg = Config::default();
        let b_gpu = build_desktop_tiered_budget(&hw, &cfg, false);
        // Apple: recommendedMaxWorkingSetSize (2/3 of 24 GiB = 16 GiB) less the 2 GiB reserve.
        assert_eq!(b_gpu.vram_bytes, gib(14));
        assert_eq!(b_gpu.ram_bytes, gib(18));
        let mut mac16 = hw.clone();
        mac16.total_ram_bytes = gib(16);
        mac16.gpus[0].vram_bytes = gib(16);
        assert_eq!(build_desktop_tiered_budget(&mac16, &cfg, false).vram_bytes, gib(16) / 3 * 2 - gib(2));
        assert!(b_gpu.allow_mmap_stream);

        let b_cpu = build_desktop_tiered_budget(&hw, &cfg, true);
        assert_eq!(b_cpu.vram_bytes, 0);
        assert!(b_cpu.allow_mmap_stream);
    }
}
