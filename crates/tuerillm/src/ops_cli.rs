//! Operational & diagnostic CLI subcommands:
//! - `tuerillm inspect <MODEL>`: per-tensor GGUF bit-width, mixed-quant (`UD-*`), and KV curve breakdown.
//! - `tuerillm doctor`: driver, GPU matrix, PTX JIT check, host memlock, cache & security posture check.
//! - `tuerillm ps` / `tuerillm top`: live replica, queue, KV fill %, prefix-cache hit %, and tok/s monitor.
//! - `tuerillm bench`: built-in concurrent SSE benchmark (TTFT p50/p95/p99, TPOT/ITL, single & aggregate tok/s).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Args;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tllm_core::arch::ModelSpec;
use tllm_core::config::{Config, RunMode};
use tllm_core::gpu;

use crate::commands::{detect_desktop_hardware, human, open_for_inspect, wgpu_adapter_to_desktop_gpu};

#[derive(Args, Clone)]
pub struct TopArgs {
    /// Server URL (default: http(s)://127.0.0.1:<server.port>)
    #[arg(long, env = "TLLM_URL")]
    pub url: Option<String>,
    /// API key (default: TLLM_API_KEY or first plaintext key in config)
    #[arg(long, env = "TLLM_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    #[command(flatten)]
    pub tls: crate::tls::ClientTls,
    /// Refresh interval in milliseconds for `top`
    #[arg(long, default_value_t = 1000)]
    pub interval_ms: u64,
    /// Print once and exit (`tuerillm ps` implies `--once`)
    #[arg(long)]
    pub once: bool,
    /// Emit raw JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Clone)]
pub struct BenchArgs {
    /// Server URL (default: http(s)://127.0.0.1:<server.port>)
    #[arg(long, env = "TLLM_URL")]
    pub url: Option<String>,
    /// Model name (default: server's default model)
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// API key
    #[arg(long, env = "TLLM_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    #[command(flatten)]
    pub tls: crate::tls::ClientTls,
    /// Comma-separated concurrency levels to sweep, e.g. `1,4,16`
    #[arg(long, default_value = "1,4,16")]
    pub concurrency: String,
    /// Total requests per concurrency level (0 = 2 × concurrency, min 4)
    #[arg(long, short = 'n', default_value_t = 0)]
    pub requests: usize,
    /// Approximate prompt word length
    #[arg(long, default_value_t = 128)]
    pub prompt_words: usize,
    /// Max completion tokens per request
    #[arg(long, default_value_t = 128)]
    pub max_tokens: u32,
    /// Print results as JSON
    #[arg(long)]
    pub json: bool,
}

fn default_server_url(c: &Config, explicit: Option<&str>) -> String {
    if let Some(u) = explicit {
        return u.trim_end_matches('/').to_string();
    }
    let host = if c.server.host == "0.0.0.0" { "127.0.0.1" } else { c.server.host.as_str() };
    format!("{}://{host}:{}", crate::tls::scheme(c), c.server.port)
}

fn first_usable_key(c: &Config, explicit: Option<&str>) -> Option<String> {
    if let Some(k) = explicit {
        return Some(k.to_string());
    }
    c.resolved_key_policies()
        .ok()?
        .into_iter()
        .find(|p| !p.secret_or_hash.starts_with("sha256:"))
        .map(|p| p.secret_or_hash)
}

/// `tuerillm inspect <MODEL>` — deep per-tensor GGUF quantization & KV memory breakdown.
pub async fn inspect(explicit: Option<&Path>, model: &str) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let (g, from) = open_for_inspect(&c, model).await?;
    let spec = ModelSpec::from_gguf(&g)?;

    let mut by_type: BTreeMap<String, (usize, u64, u64)> = BTreeMap::new(); // type -> (count, bytes, elems)
    let mut by_role: BTreeMap<&'static str, (usize, u64, BTreeMap<String, usize>)> = BTreeMap::new();
    let mut unsupported = Vec::new();

    for t in &g.tensors {
        let bytes = t.n_bytes() as u64;
        let elems: u64 = t.dims.iter().product();
        let entry = by_type.entry(t.ty.name().to_string()).or_default();
        entry.0 += 1;
        entry.1 += bytes;
        entry.2 += elems;

        if !t.ty.has_gpu_kernel() {
            unsupported.push((t.name.clone(), t.ty.name().to_string()));
        }

        let role = if t.name.contains("token_embd") || t.name.contains("position_embd") {
            "embeddings"
        } else if t.name == "output.weight" {
            "lm_head"
        } else if t.name.contains("_exps") || t.name.contains("shexp") || t.name.contains("gate_inp") {
            "moe_experts"
        } else if t.name.contains("attn_q")
            || t.name.contains("attn_k")
            || t.name.contains("attn_v")
            || t.name.contains("attn_output")
        {
            "attention"
        } else if t.name.contains("ffn_") {
            "ffn_dense"
        } else if t.name.contains("norm") {
            "norms"
        } else {
            "other"
        };
        let r = by_role.entry(role).or_default();
        r.0 += 1;
        r.1 += bytes;
        *r.2.entry(t.ty.name().to_string()).or_default() += 1;
    }

    let total_elems: u64 = by_type.values().map(|x| x.2).sum::<u64>().max(1);
    let eff_bpw = (spec.weight_bytes as f64 * 8.0) / (total_elems as f64);

    println!("Model:       {}  [{}]", spec.name, spec.arch.name());
    println!("Source:      {from}");
    println!(
        "Shape:       hidden={}  layers={}  heads={}  vocab={}  max_ctx={}",
        spec.hidden,
        spec.layers.len(),
        spec.n_heads,
        spec.vocab,
        spec.max_context
    );
    println!(
        "Total Size:  {} across {} tensors (effective {:.2} bits/weight)",
        human(spec.weight_bytes),
        g.tensors.len(),
        eff_bpw
    );

    println!("\nQuantization Breakdown by GGUF Type:");
    println!("  {:<12} {:>8} {:>12} {:>8} {:>10}", "GGML TYPE", "TENSORS", "SIZE", "SHARE", "BITS/WT");
    for (ty_name, (cnt, bytes, elems)) in &by_type {
        let bpw = (*bytes as f64 * 8.0) / (*elems as f64).max(1.0);
        let pct = (*bytes as f64 * 100.0) / (spec.weight_bytes as f64).max(1.0);
        println!("  {:<12} {:>8} {:>12} {:>7.1}% {:>9.2}", ty_name, cnt, human(*bytes), pct, bpw);
    }

    println!("\nComponent Breakdown (Unsloth UD-* / Mixed-Quant Map):");
    println!("  {:<14} {:>8} {:>12}   TYPES PRESENT", "COMPONENT", "TENSORS", "SIZE");
    for (role, (cnt, bytes, tmap)) in &by_role {
        let summary: Vec<String> = tmap.iter().map(|(k, v)| format!("{k}×{v}")).collect();
        println!("  {:<14} {:>8} {:>12}   {}", role, cnt, human(*bytes), summary.join(", "));
    }

    println!("\nPaged KV Cache Memory Curve (1 sequence):");
    println!("  {:<10} {:>14} {:>14}", "CONTEXT", "FP16 / BF16", "FP8 (E4M3)");
    for ctx in [4096u64, 16384, 32768, 131072] {
        if ctx <= spec.max_context.max(4096) {
            println!(
                "  {:<10} {:>14} {:>14}",
                format!("{}k", ctx / 1024),
                human(spec.seq_cache_bytes(ctx, 2)),
                human(spec.seq_cache_bytes(ctx, 1))
            );
        }
    }

    if unsupported.is_empty() {
        println!("\nGPU Kernel Coverage: 100% of tensors natively supported in-register.");
    } else {
        println!(
            "\nUnsupported GPU tensor types ({}): {:?}",
            unsupported.len(),
            &unsupported[..unsupported.len().min(5)]
        );
    }
    Ok(())
}

/// `tuerillm doctor` — end-to-end environment, GPU/iGPU, RAM, storage, PTX JIT, and security health check.
pub fn doctor(explicit: Option<&Path>, mode_override: Option<RunMode>) -> Result<()> {
    println!("TueriLLM Doctor (v{})\n", env!("CARGO_PKG_VERSION"));
    let mut warnings = 0usize;
    let mut cache_dir = tllm_core::config::default_cache_dir();

    // 1. Config check
    match Config::load(explicit) {
        Ok(loaded) => {
            let src =
                loaded.file.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "(defaults + env)".into());
            let probs = loaded.config.validate();
            let errs: Vec<_> = probs.iter().filter(|p| !p.starts_with("warning")).collect();
            if errs.is_empty() {
                println!("  [OK]   Configuration valid: {src}");
            } else {
                println!("  [FAIL] Configuration errors in {src}: {:?}", errs);
                warnings += errs.len();
            }
            let eff_mode = mode_override.unwrap_or(loaded.config.server.mode);
            println!(
                "  [OK]   Mode: {}",
                if eff_mode == RunMode::Desktop {
                    "desktop (Strata/LocalMaxxer allowlist active · native /v1/* API)"
                } else {
                    "server (multi-user datacenter · native /v1/* API)"
                }
            );
            // 2. Security posture
            let pols = loaded.config.resolved_key_policies().unwrap_or_default();
            if pols.is_empty() {
                if loaded.config.server.host == "127.0.0.1" {
                    println!("  [OK]   Auth: optional (loopback-only 127.0.0.1, no API keys required)");
                } else {
                    println!(
                        "  [WARN] Auth: no API keys configured while bound to {} (anyone on network can query)",
                        loaded.config.server.host
                    );
                    warnings += 1;
                }
            } else {
                let hashed = pols.iter().filter(|p| p.secret_or_hash.starts_with("sha256:")).count();
                println!(
                    "  [OK]   Auth: {} key policy/policies configured ({hashed} SHA-256 hashed at rest)",
                    pols.len()
                );
            }
            if !loaded.config.server.mcp_api_key.is_empty() {
                let kind = if loaded.config.server.mcp_api_key.starts_with("sha256:") {
                    "SHA-256 hashed"
                } else {
                    "plaintext"
                };
                println!("  [OK]   MCP Auth: dedicated /mcp API key configured ({kind})");
            }
            if !loaded.config.server.tls_cert.is_empty() {
                println!("  [OK]   TLS: enabled ({})", loaded.config.server.tls_cert);
            } else {
                println!("  [INFO] TLS: plain HTTP (pass --tls-cert / --tls-key for native rustls HTTPS)");
            }
            // 3. Cache directory
            cache_dir = loaded.config.cache_dir();
            match std::fs::create_dir_all(&cache_dir) {
                Ok(_) => println!("  [OK]   Model cache writable: {}", cache_dir.display()),
                Err(e) => {
                    println!("  [WARN] Model cache {} not writable: {e}", cache_dir.display());
                    warnings += 1;
                }
            }
        }
        Err(e) => {
            println!("  [FAIL] Configuration load failed: {e:#}");
            warnings += 1;
        }
    }

    // 4. Cross-platform Host Hardware, RAM & Free Storage check
    let hw = detect_desktop_hardware(&cache_dir);
    println!(
        "  [OK]   Host: {}/{} · {} CPU cores · {} avail / {} total RAM",
        hw.os,
        hw.arch,
        hw.cpu_cores,
        human(hw.avail_ram_bytes.max((hw.total_ram_bytes * 3) / 4)),
        human(hw.total_ram_bytes)
    );
    if hw.storage_total_bytes > 0 {
        println!(
            "  [OK]   Storage ({}): {} free / {} total",
            hw.cache_dir.display(),
            human(hw.storage_free_bytes),
            human(hw.storage_total_bytes)
        );
    }

    // 5. Linux memlock check (pinned RAM for tiered MoE offload)
    #[cfg(target_os = "linux")]
    if let Ok(limits_txt) = std::fs::read_to_string("/proc/self/limits") {
        if let Some(line) = limits_txt.lines().find(|l| l.contains("Max locked memory")) {
            println!("  [INFO] Host pinned-RAM limit: {}", line.split_whitespace().collect::<Vec<_>>().join(" "));
        }
    }

    // 6. Cross-platform wgpu GPU / iGPU check (Apple Metal, AMD Vulkan/DX12, Intel Vulkan/DX12)
    let wgpu_adapters = tllm_wgpu::probe_adapters();
    if !wgpu_adapters.is_empty() {
        println!("  [OK]   wgpu desktop backend: {} hardware GPU/iGPU adapter(s) detected", wgpu_adapters.len());
        for a in &wgpu_adapters {
            let dg = wgpu_adapter_to_desktop_gpu(a);
            let mem_kind = if dg.unified_memory { "unified" } else { "est. VRAM" };
            println!(
                "         [{}] {} ({}/{}, {} {}, ~{:.0} GB/s)",
                a.index,
                a.name,
                dg.vendor,
                dg.backend,
                human(dg.vram_bytes),
                mem_kind,
                dg.est_bw_gbs
            );
        }
    }

    // 7. NVIDIA CUDA Driver & PTX JIT check
    if !crate::cuda_driver_present() {
        if wgpu_adapters.is_empty() {
            println!(
                "  [INFO] CUDA driver not detected — Desktop Mode will run via multi-threaded pure-Rust tiered CPU + mmap backend"
            );
        } else {
            println!(
                "  [INFO] CUDA driver not detected — using native wgpu ({}) + tiered RAM/mmap backend",
                wgpu_adapter_to_desktop_gpu(&wgpu_adapters[0]).backend
            );
        }
    } else {
        match crate::cuda_discover() {
            Ok(gpus) if gpus.is_empty() => {
                println!("  [WARN] CUDA driver loaded, but 0 GPUs visible (check CUDA_VISIBLE_DEVICES)");
                warnings += 1;
            }
            Ok(gpus) => {
                println!("  [OK]   CUDA driver loaded: {} GPU(s) visible", gpus.len());
                for g in &gpus {
                    let sup = if gpu::features(g.cc).is_some() { "supported" } else { "UNSUPPORTED (< sm_75)" };
                    println!(
                        "         [{}] {} ({}, {} free / {} total, ~{:.0} GB/s) — {sup}",
                        g.ordinal,
                        g.name,
                        g.cc,
                        human(g.free_bytes),
                        human(g.total_bytes),
                        g.mem_bw_gbs
                    );
                }
                if let Some(first) = gpus.first().filter(|g| g.supported()) {
                    match crate::cuda_verify_ptx_jit(first.ordinal as usize) {
                        Ok(_) => println!(
                            "  [OK]   PTX JIT verified: all embedded kernels compiled cleanly on GPU [{}]",
                            first.ordinal
                        ),
                        Err(e) => {
                            println!("  [FAIL] PTX JIT failed on GPU [{}]: {e:#}", first.ordinal);
                            warnings += 1;
                        }
                    }
                }
            }
            Err(e) => {
                println!("  [FAIL] GPU discovery error: {e:#}");
                warnings += 1;
            }
        }
    }

    println!(
        "\nSummary: {}",
        if warnings == 0 {
            "all checks healthy — ready to serve!".to_string()
        } else {
            format!("{warnings} warning(s)/issue(s) noted above")
        }
    );
    Ok(())
}

/// `tuerillm ps` / `tuerillm top` — inspect running server status, KV usage & live tok/s.
pub async fn top(explicit: Option<&Path>, a: TopArgs) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let url = default_server_url(&c, a.url.as_deref());
    let key = first_usable_key(&c, a.api_key.as_deref());
    let client = a.tls.builder(&c)?.timeout(Duration::from_secs(5)).build()?;

    let mut prev_gen: BTreeMap<String, (u64, Instant)> = BTreeMap::new();
    loop {
        let mut req = client.get(format!("{url}/v1/tuerillm/status"));
        if let Some(k) = &key {
            req = req.bearer_auth(k);
        }
        let st: Value = req
            .send()
            .await
            .with_context(|| format!("cannot reach {url}/v1/tuerillm/status; is `tuerillm serve` running?"))?
            .error_for_status()?
            .json()
            .await?;

        if a.json {
            println!("{}", serde_json::to_string_pretty(&st)?);
            if a.once {
                return Ok(());
            }
        } else {
            if !a.once {
                print!("\x1b[2J\x1b[H");
            }
            let now = Instant::now();
            println!(
                "TueriLLM v{}  @ {}   uptime={}s   ready={}",
                st["version"].as_str().unwrap_or("?"),
                url,
                st["uptime_secs"].as_u64().unwrap_or(0),
                st["ready"].as_bool().unwrap_or(false)
            );
            println!(
                "{:<22} {:<8} {:>7} {:>7} {:>9} {:>11} {:>12} {:>10}",
                "MODEL / REPLICA", "ARCH", "RUNNING", "WAITING", "KV USAGE", "PREFIX HIT", "GEN TOKENS", "TOK/S"
            );
            if let Some(models) = st["models"].as_array() {
                for m in models {
                    let mname = m["name"].as_str().unwrap_or("?");
                    let arch = m["arch"].as_str().unwrap_or("-");
                    if let Some(reps) = m["replicas"].as_array() {
                        for (ri, r) in reps.iter().enumerate() {
                            let label = if reps.len() > 1 { format!("{mname}#{ri}") } else { mname.to_string() };
                            let running = r["running"].as_u64().unwrap_or(0);
                            let waiting = r["waiting"].as_u64().unwrap_or(0);
                            let kv = r["kv_usage"].as_f64().unwrap_or(0.0) * 100.0;
                            let ptoks = r["prompt_tokens"].as_u64().unwrap_or(0);
                            let ctoks = r["cached_prompt_tokens"].as_u64().unwrap_or(0);
                            let gtoks = r["generated_tokens"].as_u64().unwrap_or(0);
                            let hit_pct =
                                if ptoks + ctoks > 0 { (ctoks as f64 * 100.0) / ((ptoks + ctoks) as f64) } else { 0.0 };
                            let tps = match prev_gen.get(&label) {
                                Some(&(old_g, old_t)) => {
                                    let dt = now.duration_since(old_t).as_secs_f64().max(1e-3);
                                    (gtoks.saturating_sub(old_g) as f64) / dt
                                }
                                None => 0.0,
                            };
                            prev_gen.insert(label.clone(), (gtoks, now));
                            println!(
                                "{:<22} {:<8} {:>7} {:>7} {:>8.1}% {:>10.1}% {:>12} {:>10.1}",
                                label, arch, running, waiting, kv, hit_pct, gtoks, tps
                            );
                        }
                    }
                }
            }
            std::io::stdout().flush().ok();
            if a.once {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(a.interval_ms.max(100))).await;
    }
}

/// `tuerillm bench` — built-in OpenAI SSE streaming latency & multi-user throughput benchmark.
pub async fn bench(explicit: Option<&Path>, a: BenchArgs) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let url = default_server_url(&c, a.url.as_deref());
    let key = first_usable_key(&c, a.api_key.as_deref());
    let client = a.tls.client(&c)?;

    let levels: Vec<usize> = a
        .concurrency
        .split(',')
        .map(|s| s.trim().parse::<usize>().with_context(|| format!("invalid concurrency {s:?}")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|&c| c > 0)
        .collect();
    if levels.is_empty() {
        bail!("--concurrency must specify at least one positive integer");
    }

    let prompt: String = (0..a.prompt_words.max(4))
        .map(|i| ["Explain", "distributed", "Rust", "GPU", "inference", "paging", "quantization", "systems"][i % 8])
        .collect::<Vec<_>>()
        .join(" ");

    let mut summary_rows = Vec::new();
    if !a.json {
        println!("Benchmarking {}  (prompt ~{} words, max_tokens={})\n", url, a.prompt_words, a.max_tokens);
        println!(
            "{:>6} {:>6} {:>10} {:>10} {:>10} {:>12} {:>14} {:>8}",
            "CONC", "REQS", "TTFT p50", "TTFT p95", "ITL avg", "STREAM tok/s", "TOTAL tok/s", "RPS"
        );
    }

    for &conc in &levels {
        let total_reqs = if a.requests > 0 { a.requests } else { (conc * 2).max(4) };
        let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(conc));
        let wall_start = Instant::now();
        let mut handles = Vec::with_capacity(total_reqs);

        for req_idx in 0..total_reqs {
            let permit = sem.clone().acquire_owned().await?;
            let cl = client.clone();
            let u = format!("{url}/v1/chat/completions");
            let k = key.clone();
            let m = a.model.clone();
            let p = format!("{prompt} [req {req_idx}]");
            let max_t = a.max_tokens;

            handles.push(tokio::spawn(async move {
                let _p = permit;
                let mut body = json!({
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": max_t,
                    "temperature": 0.0,
                    "stream": true,
                    "stream_options": {"include_usage": true}
                });
                if let Some(mname) = m {
                    body["model"] = json!(mname);
                }
                let t0 = Instant::now();
                let mut r = cl.post(&u).json(&body);
                if let Some(kval) = k {
                    r = r.bearer_auth(kval);
                }
                let resp = r.send().await?.error_for_status()?;
                let mut stream = resp.bytes_stream();
                let mut buf = String::new();
                let mut ttft: Option<f64> = None;
                let mut gen_toks = 0usize;

                while let Some(chunk) = stream.next().await {
                    buf.push_str(&String::from_utf8_lossy(&chunk?));
                    while let Some(nl) = buf.find('\n') {
                        let line: String = buf.drain(..=nl).collect();
                        let Some(data) = line.trim().strip_prefix("data: ") else { continue };
                        if data == "[DONE]" {
                            continue;
                        }
                        if let Ok(v) = serde_json::from_str::<Value>(data) {
                            if let Some(uobj) = v.get("usage").and_then(Value::as_object) {
                                if let Some(ct) = uobj.get("completion_tokens").and_then(Value::as_u64) {
                                    gen_toks = ct as usize;
                                }
                            }
                            let has_delta = v["choices"].get(0).and_then(|c| c.get("delta")).is_some_and(|d| {
                                d.get("content").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                                    || d.get("reasoning_content").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                            });
                            if has_delta {
                                if ttft.is_none() {
                                    ttft = Some(t0.elapsed().as_secs_f64() * 1000.0);
                                }
                                gen_toks += 1;
                            }
                        }
                    }
                }
                let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let ttft_ms = ttft.unwrap_or(total_ms);
                Ok::<(f64, f64, usize), anyhow::Error>((ttft_ms, total_ms, gen_toks.max(1)))
            }));
        }

        let mut ttfts = Vec::with_capacity(total_reqs);
        let mut itls = Vec::with_capacity(total_reqs);
        let mut stream_tps = Vec::with_capacity(total_reqs);
        let mut total_gen_tokens = 0usize;

        for h in handles {
            let (ttft_ms, total_ms, toks) = h.await??;
            ttfts.push(ttft_ms);
            let decode_ms = (total_ms - ttft_ms).max(0.001);
            if toks > 1 {
                itls.push(decode_ms / (toks - 1) as f64);
            }
            stream_tps.push((toks as f64) / (total_ms / 1000.0).max(1e-6));
            total_gen_tokens += toks;
        }
        let wall_secs = wall_start.elapsed().as_secs_f64().max(1e-6);
        ttfts.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&ttfts, 0.50);
        let p95 = percentile(&ttfts, 0.95);
        let p99 = percentile(&ttfts, 0.99);
        let avg_itl = if itls.is_empty() { 0.0 } else { itls.iter().sum::<f64>() / itls.len() as f64 };
        let avg_stream_tps = stream_tps.iter().sum::<f64>() / stream_tps.len().max(1) as f64;
        let agg_tps = total_gen_tokens as f64 / wall_secs;
        let rps = total_reqs as f64 / wall_secs;

        if !a.json {
            println!(
                "{:>6} {:>6} {:>8.1}ms {:>8.1}ms {:>8.2}ms {:>12.1} {:>14.1} {:>8.2}",
                conc, total_reqs, p50, p95, avg_itl, avg_stream_tps, agg_tps, rps
            );
        }
        summary_rows.push(json!({
            "concurrency": conc,
            "requests": total_reqs,
            "ttft_p50_ms": p50,
            "ttft_p95_ms": p95,
            "ttft_p99_ms": p99,
            "itl_avg_ms": avg_itl,
            "stream_tokens_per_sec": avg_stream_tps,
            "aggregate_tokens_per_sec": agg_tps,
            "requests_per_sec": rps,
        }));
    }

    if a.json {
        println!("{}", serde_json::to_string_pretty(&json!({"url": url, "results": summary_rows}))?);
    }
    Ok(())
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Debug, Args)]
pub struct StopArgs {
    /// Port of the server to stop (default: server.port from the config)
    #[arg(long)]
    pub port: Option<u16>,
    /// Stop every TueriLLM server process of this user, whatever port it listens on
    #[arg(long)]
    pub all: bool,
}

/// `tuerillm stop`: graceful terminate of the local TueriLLM server (it drains, unloads and exits).
pub async fn stop(explicit: Option<&Path>, a: StopArgs) -> Result<()> {
    use crate::screen::monitor::{is_tuerillm_process, pid_on_port, terminate, tuerillm_server_pids};
    let pids: Vec<(u32, String)> = if a.all {
        tuerillm_server_pids().into_iter().map(|p| (p, "any port".to_owned())).collect()
    } else {
        let port = match a.port {
            Some(p) => p,
            None => Config::load(explicit).map(|c| c.config.server.port).unwrap_or(8080),
        };
        match pid_on_port(port) {
            Some(pid) if is_tuerillm_process(pid) => vec![(pid, format!("port {port}"))],
            Some(pid) => bail!("port {port} is served by pid {pid}, which is not TueriLLM; not stopping it"),
            None => {
                println!("No server is listening on port {port}. (`tuerillm stop --all` stops every TueriLLM server.)");
                return Ok(());
            }
        }
    };
    if pids.is_empty() {
        println!("No TueriLLM server is running.");
        return Ok(());
    }
    for (pid, what) in &pids {
        terminate(*pid).with_context(|| format!("stopping pid {pid}"))?;
        println!("Stopping the TueriLLM server on {what} (pid {pid})…");
    }
    // Wait for the drain/unload to finish (the server's shutdown grace period bounds it).
    let deadline = Instant::now() + Duration::from_secs(40);
    let alive = |pid: u32| is_tuerillm_process(pid);
    while Instant::now() < deadline && pids.iter().any(|(p, _)| alive(*p)) {
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let left: Vec<u32> = pids.iter().map(|(p, _)| *p).filter(|p| alive(*p)).collect();
    if left.is_empty() {
        println!("✓ Stopped.");
        Ok(())
    } else {
        bail!("still running after 40 s: pid(s) {left:?} (check `tuerillm ps`)")
    }
}
