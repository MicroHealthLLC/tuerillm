//! Novice-Friendly Interactive TUI Control Center (`tuerillm` / `tuerillm ui`).
//!
//! Launches automatically when `tuerillm` is invoked with no arguments on a terminal,
//! or explicitly via `tuerillm ui` / `tuerillm menu`. Gives novices and power users a
//! single zero-memorization dashboard to:
//! - Browse popular Hugging Face models across Chat, Omni, STT, TTS, Music, Video, and BERT,
//! - Search & download GGUF, Safetensors, and ONNX models,
//! - Run 1-Step GPU + Model Detect & AutoTune for max context & max simultaneous users,
//! - Manage optional API keys & SHA-256 policies,
//! - Generate AI/MCP configuration snippets (`tuerillm mcp-serve` & `POST /mcp`), and
//! - Launch the server immediately.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use dialoguer::theme::ColorfulTheme;
use dialoguer::{Confirm, Input, Select};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tllm_core::arch::ModelSpec;
use tllm_core::autotune::{autotune, HostHardware, TuneProfile};
use tllm_core::catalog;
use tllm_core::config::{
    default_write_path, hash_api_key, write_atomic, Config, KeyPolicy, McpEntry, ModelEntry, RunMode,
};
use tllm_core::desktop::{
    assess_fit, find_desktop_model, recommend_models, resolve_desktop_source, validate_desktop_source, DesktopHardware,
    FitTier,
};
use tllm_gguf::Gguf;
use tllm_hub::ModelRef;

use crate::commands::{
    self, detect_desktop_hardware, fit_tier_badge, human, print_desktop_hardware_summary, print_desktop_models_table,
};
use crate::tls::{self, ClientTls};
use crate::ServeArgs;

fn theme() -> ColorfulTheme {
    ColorfulTheme::default()
}

pub(crate) fn resolve_cfg_path(explicit: Option<&Path>) -> PathBuf {
    explicit.map(Path::to_path_buf).unwrap_or_else(default_write_path)
}

fn short_alias(repo: &str) -> String {
    let base = repo.split(':').next().unwrap_or(repo);
    let tail = base.rsplit('/').next().unwrap_or(base);
    tail.strip_suffix("-GGUF").or_else(|| tail.strip_suffix("-gguf")).unwrap_or(tail).to_ascii_lowercase()
}

fn print_dashboard_banner(c: &Config, cfg_path: &Path, hw: &DesktopHardware, active_mode: RunMode) {
    let cuda_gpus = crate::cuda_discover().unwrap_or_default();
    let cached = commands::hub(c, true).and_then(|h| Ok(h.list_local()?)).unwrap_or_default();
    let cached_bytes: u64 = cached.iter().map(|m| m.total_bytes).sum();
    let pols = c.resolved_key_policies().unwrap_or_default();

    println!("\n\x1b[1;36m╭──────────────────────────────────────────────────────────────────────────────╮\x1b[0m");
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[1;37mTueriLLM Control Center\x1b[0m  v{:<10}  Pure-Rust Multimodal Inference Engine \x1b[1;36m│\x1b[0m",
        env!("CARGO_PKG_VERSION")
    );
    if active_mode == RunMode::Desktop {
        println!(
            "\x1b[1;36m│\x1b[0m  \x1b[1;32m🖥️  DESKTOP MODE\x1b[0m (Strata/LocalMaxxer/Colibri · Native /v1/* API · TueriDev Ready)"
        );
    } else {
        println!("\x1b[1;36m│\x1b[0m  \x1b[1;34m🏢  SERVER MODE\x1b[0m (Multi-User Datacenter)");
    }
    println!("\x1b[1;36m├──────────────────────────────────────────────────────────────────────────────┤\x1b[0m");

    if !cuda_gpus.is_empty() {
        for g in &cuda_gpus {
            println!(
                "\x1b[1;36m│\x1b[0m  \x1b[1;32mCUDA [{}]:\x1b[0m {} ({}, {} free / {} total, ~{:.0} GB/s)",
                g.ordinal,
                g.name,
                g.cc,
                human(g.free_bytes),
                human(g.total_bytes),
                g.mem_bw_gbs
            );
        }
    }
    let non_cuda_gpus: Vec<_> = hw
        .gpus
        .iter()
        .filter(|g| !(g.backend == tllm_core::desktop::ComputeBackend::Cuda && !cuda_gpus.is_empty()))
        .collect();
    if !non_cuda_gpus.is_empty() {
        for (i, g) in non_cuda_gpus.iter().enumerate() {
            let mem_kind = if g.unified_memory { "unified" } else { "VRAM" };
            let form = if g.integrated { "iGPU" } else { "dGPU" };
            println!(
                "\x1b[1;36m│\x1b[0m  \x1b[1;32mGPU  [{}]:\x1b[0m {} [{}/{} · {}] ({} {}, ~{:.0} GB/s)",
                i,
                g.name,
                g.vendor,
                g.backend,
                form,
                human(g.vram_bytes),
                mem_kind,
                g.est_bw_gbs
            );
        }
    } else if cuda_gpus.is_empty() {
        println!(
            "\x1b[1;36m│\x1b[0m  \x1b[1;33mGPU:\x1b[0m      No GPU detected — tiered pure-Rust CPU + mmap backend active"
        );
    }
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[1;34mHost:\x1b[0m     {}/{} · {} cores · {} RAM ({} avail) · {} free disk",
        hw.os,
        hw.arch,
        hw.cpu_cores,
        human(hw.total_ram_bytes),
        human(hw.avail_ram_bytes.max((hw.total_ram_bytes * 3) / 4)),
        human(hw.storage_free_bytes)
    );

    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[1;35mModels:\x1b[0m   {} downloaded ({}) · {} configured in server",
        cached.len(),
        human(cached_bytes),
        c.models.len()
    );
    let auth_str = if pols.is_empty() {
        "Open local mode (API key optional — 0 keys configured)".to_string()
    } else {
        format!("Protected ({} API key policy/policies active)", pols.len())
    };
    println!("\x1b[1;36m│\x1b[0m  \x1b[1;33mSecurity:\x1b[0m {auth_str}");
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[2mConfig:   {} · Listen {}://{}:{} (OpenAI /v1/*)\x1b[0m",
        cfg_path.display(),
        tls::scheme(c),
        c.server.host,
        c.server.port
    );
    println!("\x1b[1;36m╰──────────────────────────────────────────────────────────────────────────────╯\x1b[0m");
}

pub(crate) fn toggle_mode(c: &mut Config, cfg_path: &Path, session_mode: &mut Option<RunMode>) -> Result<()> {
    let cur = session_mode.unwrap_or(c.server.mode);
    let next = if cur == RunMode::Desktop { RunMode::Server } else { RunMode::Desktop };
    c.server.mode = next;
    match next {
        RunMode::Desktop => {
            if c.server.host == "0.0.0.0" {
                c.server.host = "127.0.0.1".into();
            }
            println!(
                "\n✓ Switched to \x1b[1;32mDESKTOP MODE\x1b[0m (Strata/LocalMaxxer/Colibri allowlist · {}:{}).",
                c.server.host, c.server.port
            );
        }
        RunMode::Server => {
            if c.server.host == "127.0.0.1" {
                c.server.host = "0.0.0.0".into();
            }
            println!(
                "\n✓ Switched to \x1b[1;34mSERVER MODE\x1b[0m (Multi-User Datacenter · full Hugging Face access · {}:{}).",
                c.server.host, c.server.port
            );
        }
    }
    write_atomic(cfg_path, &c.to_toml_string()?)?;
    *session_mode = Some(next);
    Ok(())
}

pub async fn run(explicit: Option<&Path>, mode_override: Option<RunMode>) -> Result<()> {
    let cfg_path = resolve_cfg_path(explicit);
    let mut session_mode = mode_override;
    let mut latest = crate::update::latest_cached(Duration::from_secs(3)).await;
    loop {
        let mut c = Config::load(explicit).map(|l| l.config).unwrap_or_default();
        let active_mode = session_mode.unwrap_or(c.server.mode);
        let hw = detect_desktop_hardware(&c.cache_dir());
        print_dashboard_banner(&c, &cfg_path, &hw, active_mode);
        if let Some(line) = latest.as_ref().and_then(crate::update::notice_line) {
            println!("{}", line.replace("Run `tuerillm update`", "Choose \"Update TueriLLM\" below"));
        }

        if active_mode == RunMode::Desktop {
            let items = [
                "🚀 Quick Launch Desktop Server (Native OpenAI /v1/* API for TueriDev)",
                "📦 Browse Strata / LocalMaxxer / Colibri (Fit tiers, pack sizes & est. tok/s)",
                "⬇️  Pull by Model ID / HF Repo  (Allowlist-enforced Desktop Mode download)",
                "💬 Chat & Test a Model         (Interactive chat, reasoning trace, live TTFT & tok/s)",
                "🖥️  Hardware & Model Fit Table  (GPUs/iGPUs, RAM, Free Storage & Ranked Fit)",
                "🔄 Switch Mode (Desktop ↔ Server) — Switch to Server Mode",
                "🎛️  Engine & Speculative Tune   (Speculative decoding, KV dtype, batching)",
                "🗂️  Manage Local Models         (Inspect, register, set default, or delete)",
                "🔐 Security & API Keys         (Optional keys, SHA-256 policies, TLS)",
                "🤖 AI / MCP Setup & API Keys    (Set MCP API key, outbound MCP servers & snippets)",
                "🩺 System Doctor & Wizard      (Run diagnostics or full config editor)",
                "⬆️  Update TueriLLM            (Check GitHub for a new release & install it)",
                "🚪 Exit",
            ];
            let Some(choice) = Select::with_theme(&theme())
                .with_prompt("Desktop Mode — Choose an action (↑/↓ arrows, Enter to select, Esc/q to exit)")
                .items(items)
                .default(0)
                .interact_opt()?
            else {
                break;
            };
            match choice {
                0 => {
                    if quick_launch(explicit, &mut c, &cfg_path, active_mode, &hw).await? {
                        return Ok(());
                    }
                }
                1 => browse_desktop_models(&mut c, &cfg_path, &hw).await?,
                2 => desktop_manual_pull(&mut c, &cfg_path, &hw, &mut session_mode).await?,
                3 => interactive_chat_tester(explicit, &mut c, &cfg_path, active_mode, &hw).await?,
                4 => {
                    println!();
                    print_desktop_hardware_summary(&hw);
                    print_desktop_models_table(&hw);
                    let _ = Input::<String>::with_theme(&theme())
                        .with_prompt("\nPress Enter to return to Control Center")
                        .allow_empty(true)
                        .interact_text();
                }
                5 => toggle_mode(&mut c, &cfg_path, &mut session_mode)?,
                6 => interactive_engine_flags(&mut c, &cfg_path)?,
                7 => manage_local_models(&mut c, &cfg_path).await?,
                8 => manage_security(&mut c, &cfg_path)?,
                9 => show_mcp_guide(&mut c, &cfg_path)?,
                10 => doctor_or_wizard(explicit, Some(active_mode)).await?,
                11 => {
                    if tui_update(&mut latest).await {
                        return Ok(());
                    }
                }
                _ => break,
            }
        } else {
            let items = [
                "🚀 Quick Launch Server       (Pick model → Tune flags → Start serving)",
                "💬 Chat & Test a Model       (Interactive chat, reasoning trace, live TTFT & tok/s)",
                "📦 Browse Popular Models     (Chat, Omni, STT, TTS, Music, Video, BERT)",
                "🔎 Search Hugging Face Hub   (Find & download GGUF, Safetensors, or ONNX)",
                "🔄 Switch Mode (Desktop ↔ Server) — Switch to Desktop Mode (Strata/LocalMaxxer/Colibri)",
                "⚡ 1-Step Detect & AutoTune  (Max context window + max simultaneous users)",
                "🎛️  Engine & Speculative Tune (Speculative decoding, KV dtype, CUDA graphs, batching)",
                "🗂️  Manage Local Models       (Inspect, register, set default, or delete)",
                "🔐 Security & API Keys       (Optional keys, SHA-256 policies, quotas)",
                "🤖 AI / MCP Setup & API Keys  (Set MCP API key, outbound MCP servers & snippets)",
                "🩺 System Doctor & Wizard    (Run diagnostics or full config editor)",
                "⬆️  Update TueriLLM            (Check GitHub for a new release & install it)",
                "🚪 Exit",
            ];

            let Some(choice) = Select::with_theme(&theme())
                .with_prompt("Server Mode — Choose an action (↑/↓ arrows, Enter to select, Esc/q to exit)")
                .items(items)
                .default(0)
                .interact_opt()?
            else {
                break;
            };

            match choice {
                0 => {
                    if quick_launch(explicit, &mut c, &cfg_path, active_mode, &hw).await? {
                        return Ok(());
                    }
                }
                1 => interactive_chat_tester(explicit, &mut c, &cfg_path, active_mode, &hw).await?,
                2 => browse_catalog(&mut c, &cfg_path).await?,
                3 => interactive_hf_search(&mut c, &cfg_path).await?,
                4 => toggle_mode(&mut c, &cfg_path, &mut session_mode)?,
                5 => interactive_autotune(&mut c, &cfg_path)?,
                6 => interactive_engine_flags(&mut c, &cfg_path)?,
                7 => manage_local_models(&mut c, &cfg_path).await?,
                8 => manage_security(&mut c, &cfg_path)?,
                9 => show_mcp_guide(&mut c, &cfg_path)?,
                10 => doctor_or_wizard(explicit, Some(active_mode)).await?,
                11 => {
                    if tui_update(&mut latest).await {
                        return Ok(());
                    }
                }
                _ => break,
            }
        }
    }
    Ok(())
}

/// TUI "Update TueriLLM" action. Returns `true` when a new version was installed, so the
/// Control Center exits and the user restarts into the new binary.
async fn tui_update(latest: &mut Option<crate::update::Release>) -> bool {
    println!();
    let installed = match crate::update::check_and_install(false, false).await {
        Ok(installed) => installed,
        Err(e) => {
            println!("  ✗ Update failed: {e:#}");
            false
        }
    };
    if !installed {
        *latest = crate::update::latest_cached(Duration::from_secs(3)).await;
    }
    let _ = Input::<String>::with_theme(&theme())
        .with_prompt(if installed {
            "\nPress Enter to exit, then run tuerillm again"
        } else {
            "\nPress Enter to return to Control Center"
        })
        .allow_empty(true)
        .interact_text();
    installed
}

async fn quick_launch(
    explicit: Option<&Path>,
    c: &mut Config,
    cfg_path: &Path,
    active_mode: RunMode,
    hw: &DesktopHardware,
) -> Result<bool> {
    let h = commands::hub(c, true)?;
    let local = h.list_local().unwrap_or_default();

    let mut choices: Vec<(String, String, String)> = Vec::new(); // (label, source, task)
    for m in &c.models {
        choices.push((
            format!("[Configured] {}  ←  {}{}", m.name, m.source, if m.default { " (default)" } else { "" }),
            m.source.clone(),
            m.task.clone(),
        ));
    }
    for lm in &local {
        let s = lm.model_ref.to_string();
        if !choices.iter().any(|(_, src, _)| src == &s) {
            choices.push((format!("[Downloaded] {}  ({})", s, human(lm.total_bytes)), s, String::new()));
        }
    }
    if active_mode == RunMode::Desktop {
        choices.push((
            "📦 Pick & download a Strata / LocalMaxxer / Colibri model first…".into(),
            "__catalog__".into(),
            String::new(),
        ));
    } else {
        choices.push((
            "📦 Pick & download a model from the Popular Catalog first…".into(),
            "__catalog__".into(),
            String::new(),
        ));
    }
    choices.push(("↩ Back".into(), "__back__".into(), String::new()));

    let labels: Vec<&str> = choices.iter().map(|(l, _, _)| l.as_str()).collect();
    let Some(idx) = Select::with_theme(&theme())
        .with_prompt("Which model would you like to launch?")
        .items(&labels)
        .default(0)
        .interact_opt()?
    else {
        return Ok(false);
    };

    let (_, source, task) = &choices[idx];
    if source == "__back__" {
        return Ok(false);
    }
    if source == "__catalog__" {
        if active_mode == RunMode::Desktop {
            browse_desktop_models(c, cfg_path, hw).await?;
        } else {
            browse_catalog(c, cfg_path).await?;
        }
        return Ok(false);
    }

    let auto = if active_mode == RunMode::Desktop {
        false
    } else {
        Confirm::with_theme(&theme())
            .with_prompt("Run 1-Step Detect & AutoTune automatically for your GPU + this model?")
            .default(true)
            .interact()?
    };

    let max_ctx = Confirm::with_theme(&theme())
        .with_prompt("Maximize context window to the model's full native context length?")
        .default(false)
        .interact()?;

    let port: u16 =
        Input::with_theme(&theme()).with_prompt("HTTP port to listen on").default(c.server.port).interact_text()?;
    let host_override = if active_mode == RunMode::Desktop && c.server.host == "0.0.0.0" {
        Some("127.0.0.1".to_string())
    } else {
        None
    };
    let eff_host = host_override.as_deref().unwrap_or(&c.server.host);

    let launch_modes = [
        "🌐 Start Server in Foreground (Ctrl+C to stop)",
        "💬 Start Server in Background & Open Interactive Chat Tester Now!",
    ];
    let mode_idx = Select::with_theme(&theme()).with_prompt("Launch mode").items(launch_modes).default(0).interact()?;

    let serve_args = ServeArgs {
        model_pos: Some(source.clone()),
        host: host_override.clone(),
        port: Some(port),
        autotune: auto,
        max_context: max_ctx,
        tune_profile: "balanced".into(),
        task: (!task.is_empty()).then(|| task.clone()),
        backend: "auto".into(),
        mode_override: Some(active_mode),
        ..Default::default()
    };

    if mode_idx == 1 {
        spawn_background_and_chat(explicit, c, port, serve_args).await?;
        return Ok(false);
    }

    println!("\nStarting TueriLLM on {}://{eff_host}:{port} … (Ctrl+C to stop)", tls::scheme(c));
    if active_mode == RunMode::Desktop {
        println!("  TueriDev / OpenAI API:  {}://{eff_host}:{port}/v1/chat/completions", tls::scheme(c));
    }
    println!();
    commands::serve(explicit, serve_args).await?;
    Ok(true)
}

pub(crate) fn default_local_url(c: &Config, port: u16) -> String {
    let host = if c.server.host == "0.0.0.0" { "127.0.0.1" } else { c.server.host.as_str() };
    format!("{}://{host}:{port}", tls::scheme(c))
}

pub(crate) fn default_plain_key(c: &Config) -> Option<String> {
    c.resolved_key_policies()
        .ok()?
        .into_iter()
        .find(|p| !p.secret_or_hash.starts_with("sha256:"))
        .map(|p| p.secret_or_hash)
}

pub(crate) async fn fetch_live_models(client: &reqwest::Client, url: &str, key: Option<&str>) -> Result<Vec<String>> {
    let mut req = client.get(format!("{}/v1/models", url.trim_end_matches('/')));
    if let Some(k) = key.filter(|s| !s.is_empty()) {
        req = req.bearer_auth(k);
    }
    let resp = req.timeout(Duration::from_millis(1200)).send().await?;
    if !resp.status().is_success() {
        bail!("HTTP {}", resp.status());
    }
    let v: Value = resp.json().await?;
    let mut out = Vec::new();
    if let Some(arr) = v["data"].as_array() {
        for item in arr {
            if let Some(id) = item["id"].as_str() {
                out.push(id.to_string());
            }
        }
    }
    Ok(out)
}

async fn spawn_background_and_chat(
    explicit: Option<&Path>,
    c: &Config,
    port: u16,
    serve_args: ServeArgs,
) -> Result<()> {
    let cfg_owned = explicit.map(Path::to_path_buf);
    let handle = tokio::spawn(async move {
        if let Err(e) = commands::serve(cfg_owned.as_deref(), serve_args).await {
            eprintln!("\n[server error] {e:#}");
        }
    });
    let url = default_local_url(c, port);
    let key = default_plain_key(c);
    let tls_opts = ClientTls::default();
    let client = tls_opts.client(c)?;
    print!("\nWaiting for TueriLLM to load weights on {url} ");
    std::io::stdout().flush().ok();
    let mut models = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(600);
    while Instant::now() < deadline {
        if handle.is_finished() {
            bail!("background server exited before becoming ready");
        }
        if let Ok(ms) = fetch_live_models(&client, &url, key.as_deref()).await {
            if !ms.is_empty() {
                models = ms;
                break;
            }
        }
        print!(".");
        std::io::stdout().flush().ok();
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    println!(" ready!");
    if models.is_empty() {
        handle.abort();
        bail!("timed out waiting for server at {url}");
    }
    let model = models[0].clone();
    chat_repl(&client, &tls_opts, &url, key, model, models).await?;
    let keep = Confirm::with_theme(&theme())
        .with_prompt(format!("Keep TueriLLM running on {url} until you exit the Control Center?"))
        .default(false)
        .interact()
        .unwrap_or(false);
    if !keep {
        handle.abort();
        println!("✓ Stopped background test server.");
    }
    Ok(())
}

/// A live secure Desktop Mode session (e.g. managed by TueriDev with TLS + HS256 JWT), so the
/// owner can chat with it using the owner-only 0600 session secret: (TLS, URL, bearer, badge).
pub(crate) async fn discover_desktop_session(c: &Config) -> Option<(ClientTls, String, Option<String>, String)> {
    let sess = tllm_core::jwt::read_session(&tllm_core::jwt::default_desktop_session_path())?;
    let mut sess_tls = ClientTls::default();
    if let Some(ref cert) = sess.tls_cert {
        sess_tls.cacert = Some(cert.clone());
    }
    let sess_key = if sess.auth == "jwt" {
        sess.jwt_secret_file.as_deref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|raw| {
            let claims = tllm_core::jwt::JwtClaims::new("tuerillm-tui", "tuerillm-tui", "inference", 3600);
            tllm_core::jwt::sign_hs256(raw.trim().as_bytes(), &claims).ok()
        })
    } else {
        default_plain_key(c)
    };
    let client = sess_tls.client(c).ok()?;
    let models = fetch_live_models(&client, &sess.url, sess_key.as_deref()).await.ok()?;
    if models.is_empty() {
        return None;
    }
    let badge = if sess.auth == "jwt" { " · TLS+JWT Desktop Session".into() } else { String::new() };
    Some((sess_tls, sess.url, sess_key, badge))
}

pub(crate) async fn interactive_chat_tester(
    explicit: Option<&Path>,
    c: &mut Config,
    cfg_path: &Path,
    active_mode: RunMode,
    hw: &DesktopHardware,
) -> Result<()> {
    let mut local_tls = ClientTls::default();
    let mut local_url = default_local_url(c, c.server.port);
    let mut key = default_plain_key(c);
    let mut session_badge = String::new();

    if let Some((sess_tls, sess_url, sess_key, badge)) = discover_desktop_session(c).await {
        local_tls = sess_tls;
        local_url = sess_url;
        key = sess_key;
        session_badge = badge;
    }

    let client = local_tls.client(c)?;
    let live_local = fetch_live_models(&client, &local_url, key.as_deref()).await.unwrap_or_default();

    let mut opts = Vec::new();
    if !live_local.is_empty() {
        opts.push(format!(
            "🟢 Chat with running local server at {local_url}{session_badge} ({} model(s): {})",
            live_local.len(),
            live_local.join(", ")
        ));
    }
    opts.push("🌐 Connect to a local or remote TueriLLM / OpenAI server URL…".to_string());
    opts.push("🚀 Launch a configured/downloaded model right now & start chatting…".to_string());
    opts.push("↩ Back".to_string());

    let Some(sel) = Select::with_theme(&theme())
        .with_prompt("Interactive Model Chat & Speed Tester")
        .items(&opts)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };

    let offset = usize::from(!live_local.is_empty());
    if !live_local.is_empty() && sel == 0 {
        let model = if live_local.len() == 1 {
            live_local[0].clone()
        } else {
            let mi = Select::with_theme(&theme())
                .with_prompt("Choose a live model to chat with")
                .items(&live_local)
                .default(0)
                .interact()?;
            live_local[mi].clone()
        };
        return chat_repl(&client, &local_tls, &local_url, key, model, live_local).await;
    }
    if sel == offset {
        let url_in: String = Input::with_theme(&theme())
            .with_prompt("Server URL (e.g. http://127.0.0.1:8080 or https://llm.example.org)")
            .default(local_url)
            .interact_text()?;
        let url = url_in.trim().trim_end_matches('/').to_string();
        let api_key_in: String = Input::with_theme(&theme())
            .with_prompt("Bearer API key (press Enter if open/unauthenticated)")
            .default(key.unwrap_or_default())
            .allow_empty(true)
            .interact_text()?;
        let eff_key = (!api_key_in.trim().is_empty()).then(|| api_key_in.trim().to_string());
        let mut remote_tls = ClientTls::default();
        if url.starts_with("https://") {
            let ca: String = Input::with_theme(&theme())
                .with_prompt("CA / server certificate PEM to trust (Enter = system trust store)")
                .allow_empty(true)
                .interact_text()?;
            if !ca.trim().is_empty() {
                remote_tls.cacert = Some(ca.trim().to_string());
            }
        }
        let mut client = remote_tls.client(c)?;
        let models = match fetch_live_models(&client, &url, eff_key.as_deref()).await {
            Ok(m) => m,
            Err(e) if url.starts_with("https://") && format!("{e:?}").to_lowercase().contains("certificate") => {
                println!("\n  ⚠ {url} presented a certificate this machine does not trust:\n    {e}");
                println!("    Prefer giving its cert.pem / CA file above (verified HTTPS).");
                let insecure = Confirm::with_theme(&theme())
                    .with_prompt("Connect anyway WITHOUT certificate verification (only on a network you trust)?")
                    .default(false)
                    .interact()?;
                if !insecure {
                    return Ok(());
                }
                remote_tls.insecure = true;
                client = remote_tls.client(c)?;
                fetch_live_models(&client, &url, eff_key.as_deref())
                    .await
                    .with_context(|| format!("could not reach {url}/v1/models"))?
            }
            Err(e) => bail!("could not reach {url}/v1/models: {e}"),
        };
        if models.is_empty() {
            bail!("server at {url} returned 0 models on /v1/models");
        }
        let model = if models.len() == 1 {
            models[0].clone()
        } else {
            let mi =
                Select::with_theme(&theme()).with_prompt("Select served model").items(&models).default(0).interact()?;
            models[mi].clone()
        };
        return chat_repl(&client, &remote_tls, &url, eff_key, model, models).await;
    }
    if sel == offset + 1 {
        let h = commands::hub(c, true)?;
        let local = h.list_local().unwrap_or_default();
        let mut sources: Vec<(String, String)> = Vec::new();
        for m in &c.models {
            sources.push((format!("[Configured] {} ({})", m.name, m.source), m.source.clone()));
        }
        for lm in &local {
            let s = lm.model_ref.to_string();
            if !sources.iter().any(|(_, src)| src == &s) {
                sources.push((format!("[Downloaded] {} ({})", s, human(lm.total_bytes)), s));
            }
        }
        if sources.is_empty() {
            if active_mode == RunMode::Desktop {
                println!("\nNo local models found yet — opening Strata, LocalMaxxer & Colibri catalog first.");
                browse_desktop_models(c, cfg_path, hw).await?;
            } else {
                println!("\nNo local models found yet — opening Popular Models catalog first.");
                browse_catalog(c, cfg_path).await?;
            }
            return Ok(());
        }
        let labels: Vec<&str> = sources.iter().map(|(l, _)| l.as_str()).collect();
        let Some(mi) = Select::with_theme(&theme())
            .with_prompt("Pick a model to launch & chat with")
            .items(&labels)
            .default(0)
            .interact_opt()?
        else {
            return Ok(());
        };
        let port: u16 =
            Input::with_theme(&theme()).with_prompt("Local test port").default(c.server.port).interact_text()?;
        let args = ServeArgs {
            model_pos: Some(sources[mi].1.clone()),
            port: Some(port),
            autotune: active_mode != RunMode::Desktop,
            tune_profile: "latency".into(),
            backend: "auto".into(),
            mode_override: Some(active_mode),
            ..Default::default()
        };
        spawn_background_and_chat(explicit, c, port, args).await?;
    }
    Ok(())
}

async fn chat_repl(
    client: &reqwest::Client,
    tls_opts: &ClientTls,
    url: &str,
    key: Option<String>,
    mut model: String,
    mut available_models: Vec<String>,
) -> Result<()> {
    let mut temperature: f32 = 0.0;
    let mut max_tokens: u32 = 1024;
    let mut show_reasoning = true;
    let mut use_mcp = false;
    let mut system_prompt = String::new();
    let mut messages: Vec<Value> = Vec::new();

    println!("\n\x1b[1;36m╭──────────────────────────────────────────────────────────────────────────────╮\x1b[0m");
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[1;37m💬 Interactive Model Chat & Tester\x1b[0m  ·  Model: \x1b[1;32m{model}\x1b[0m"
    );
    println!("\x1b[1;36m│\x1b[0m  Endpoint: {url}  ·  temp={temperature}  max_tokens={max_tokens}  think=on");
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[2mCommands: /help  /model  /temp <v>  /max <n>  /system <p>  /think  /bench  /status  /clear  /exit\x1b[0m"
    );
    println!("\x1b[1;36m╰──────────────────────────────────────────────────────────────────────────────╯\x1b[0m");

    loop {
        print!("\n\x1b[1;32mYou ›\x1b[0m ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "/bye" | "/back") {
            break;
        }
        if trimmed == "/help" {
            println!("  /model           Switch between models served on {url}");
            println!("  /temp <0.0..2.0> Set sampling temperature (current: {temperature})");
            println!("  /max <tokens>    Set max_tokens per reply (current: {max_tokens})");
            println!("  /system <text>   Set or clear system prompt");
            println!("  /think           Toggle reasoning trace display (current: {show_reasoning})");
            println!("  /mcp             Toggle server-side MCP tool execution (current: {use_mcp})");
            println!("  /status          Inspect live server KV cache, active streams & speculative stats");
            println!("  /bench           Run quick single-stream & 4-user decode speed test");
            println!("  /clear           Reset conversation history");
            println!("  /exit            Return to TUI Control Center");
            continue;
        }
        if trimmed == "/clear" {
            messages.clear();
            if !system_prompt.is_empty() {
                messages.push(json!({"role": "system", "content": system_prompt}));
            }
            println!("  ✓ Conversation cleared.");
            continue;
        }
        if trimmed == "/think" {
            show_reasoning = !show_reasoning;
            println!("  ✓ Reasoning display: {}", if show_reasoning { "ON" } else { "OFF" });
            continue;
        }
        if trimmed == "/mcp" {
            use_mcp = !use_mcp;
            println!("  ✓ MCP tools: {}", if use_mcp { "ON" } else { "OFF" });
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/temp") {
            match rest.trim().parse::<f32>() {
                Ok(v) if (0.0..=2.0).contains(&v) => {
                    temperature = v;
                    println!("  ✓ temperature = {temperature}");
                }
                _ => println!("  Usage: /temp 0.0 .. 2.0"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/max") {
            match rest.trim().parse::<u32>() {
                Ok(v) if v >= 1 => {
                    max_tokens = v;
                    println!("  ✓ max_tokens = {max_tokens}");
                }
                _ => println!("  Usage: /max <positive integer>"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/system") {
            system_prompt = rest.trim().to_string();
            messages.retain(|m| m["role"] != "system");
            if !system_prompt.is_empty() {
                messages.insert(0, json!({"role": "system", "content": system_prompt}));
                println!("  ✓ System prompt updated.");
            } else {
                println!("  ✓ System prompt cleared.");
            }
            continue;
        }
        if trimmed == "/model" {
            if let Ok(ms) = fetch_live_models(client, url, key.as_deref()).await {
                if !ms.is_empty() {
                    available_models = ms;
                }
            }
            if let Some(mi) = Select::with_theme(&theme())
                .with_prompt("Switch active model")
                .items(&available_models)
                .default(available_models.iter().position(|m| m == &model).unwrap_or(0))
                .interact_opt()?
            {
                model = available_models[mi].clone();
                println!("  ✓ Active model: {model}");
            }
            continue;
        }
        if trimmed == "/status" {
            let mut req = client.get(format!("{url}/v1/tuerillm/status"));
            if let Some(k) = key.as_deref() {
                req = req.bearer_auth(k);
            }
            match req.send().await {
                Ok(r) if r.status().is_success() => {
                    let st: Value = r.json().await.unwrap_or_default();
                    println!("{}", serde_json::to_string_pretty(&st)?);
                }
                Ok(r) => println!("  /v1/tuerillm/status returned {}", r.status()),
                Err(e) => println!("  Status check failed: {e}"),
            }
            continue;
        }
        if trimmed == "/bench" {
            println!("  Running quick benchmark against {model} at {url} (c=1,4 · 128 tokens)…");
            let bench_res = crate::ops_cli::bench(
                None,
                crate::ops_cli::BenchArgs {
                    url: Some(url.to_string()),
                    model: Some(model.clone()),
                    api_key: key.clone(),
                    tls: tls_opts.clone(),
                    concurrency: "1,4".into(),
                    requests: 0,
                    prompt_words: 64,
                    max_tokens: 128,
                    json: false,
                },
            )
            .await;
            if let Err(e) = bench_res {
                println!("  Bench error: {e:#}");
            }
            continue;
        }

        messages.push(json!({"role": "user", "content": trimmed}));
        let mut body = json!({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if use_mcp {
            body["tools"] = json!([{"type": "mcp", "server_label": "*"}]);
        }

        let t0 = Instant::now();
        let mut req = client.post(format!("{url}/v1/chat/completions")).json(&body);
        if let Some(k) = key.as_deref() {
            req = req.bearer_auth(k);
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                println!("  \x1b[1;31mRequest error:\x1b[0m {e}");
                messages.pop();
                continue;
            }
        };
        if !resp.status().is_success() {
            let st = resp.status();
            let err_txt = resp.text().await.unwrap_or_default();
            println!("  \x1b[1;31mHTTP {st}:\x1b[0m {err_txt}");
            messages.pop();
            continue;
        }

        print!("\x1b[1;36m{model} ›\x1b[0m ");
        std::io::stdout().flush().ok();

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut answer = String::new();
        let mut in_reasoning = false;
        let mut ttft: Option<Duration> = None;
        let mut streamed_chunks = 0usize;
        let mut usage: Option<Value> = None;

        while let Some(chunk_res) = stream.next().await {
            let Ok(chunk) = chunk_res else { break };
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let raw_line: String = buf.drain(..=nl).collect();
                let line_t = raw_line.trim();
                let Some(data) = line_t.strip_prefix("data:").map(str::trim) else { continue };
                if data == "[DONE]" {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
                if v.get("usage").is_some_and(|u| !u.is_null()) {
                    usage = v.get("usage").cloned();
                }
                if let Some(e) = v.get("error") {
                    println!("\n  \x1b[1;31mStream error:\x1b[0m {}", e["message"].as_str().unwrap_or("unknown"));
                }
                let Some(choice0) = v["choices"].get(0) else { continue };
                let d = &choice0["delta"];
                if let Some(r) = d["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed());
                    }
                    streamed_chunks += 1;
                    if show_reasoning {
                        if !in_reasoning {
                            print!("\n\x1b[2;36m💭 ");
                            in_reasoning = true;
                        }
                        print!("{r}");
                        std::io::stdout().flush().ok();
                    }
                }
                if let Some(t) = d["content"].as_str().filter(|s| !s.is_empty()) {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed());
                    }
                    streamed_chunks += 1;
                    if in_reasoning {
                        print!("\x1b[0m\n\n");
                        in_reasoning = false;
                    }
                    print!("{t}");
                    answer.push_str(t);
                    std::io::stdout().flush().ok();
                }
                if let Some(calls) = d["tool_calls"].as_array() {
                    for call in calls {
                        let fname = call["function"]["name"].as_str().unwrap_or("");
                        let fargs = call["function"]["arguments"].as_str().unwrap_or("");
                        if !fname.is_empty() || !fargs.is_empty() {
                            print!("\x1b[33m[tool:{fname}({fargs})]\x1b[0m");
                            std::io::stdout().flush().ok();
                        }
                    }
                }
            }
        }
        if in_reasoning {
            print!("\x1b[0m");
        }
        println!();

        let wall = t0.elapsed();
        let ttft_d = ttft.unwrap_or(wall);
        let comp_toks =
            usage.as_ref().and_then(|u| u["completion_tokens"].as_u64()).map(|n| n as usize).unwrap_or(streamed_chunks);
        let prompt_toks = usage.as_ref().and_then(|u| u["prompt_tokens"].as_u64()).unwrap_or(0);
        let cached_toks =
            usage.as_ref().and_then(|u| u["prompt_tokens_details"]["cached_tokens"].as_u64()).unwrap_or(0);
        let gen_secs = wall.saturating_sub(ttft_d).as_secs_f64();
        let decode_tps = if comp_toks > 1 && gen_secs > 1e-4 {
            (comp_toks - 1) as f64 / gen_secs
        } else if wall.as_secs_f64() > 1e-4 {
            comp_toks as f64 / wall.as_secs_f64()
        } else {
            0.0
        };
        println!(
            "  \x1b[2m⚡ TTFT: {:.0} ms  ·  Decode: {:.1} tok/s  ·  Tokens: {} prompt ({} cached) → {} out  ·  Wall: {:.2}s\x1b[0m",
            ttft_d.as_secs_f64() * 1e3,
            decode_tps,
            prompt_toks,
            cached_toks,
            comp_toks,
            wall.as_secs_f64()
        );

        messages.push(json!({"role": "assistant", "content": answer}));
    }
    Ok(())
}

pub(crate) fn interactive_engine_flags(c: &mut Config, cfg_path: &Path) -> Result<()> {
    loop {
        println!("\n\x1b[1;36m=== Engine & vLLM / SGLang Performance Tuning ===\x1b[0m");
        let items = [
            format!(
                "🐇 Speculative Decoding Mode : {}  (auto | off | dflash | mtp | ngram | draft)",
                c.engine.speculative
            ),
            format!("🔢 Speculative Draft Tokens  : {}  (e.g. 15 for DFlash-2, 3 for MTP)", c.engine.spec_tokens),
            format!(
                "📊 Speculative Max Batch     : {}  (concurrent decode limit for speculation)",
                c.engine.spec_max_batch
            ),
            format!("🧠 KV Cache Dtype            : {}  (auto | fp8 | bf16 | f16)", c.engine.kv_cache_dtype),
            format!(
                "📜 Default / Max Context     : {}  (0 = maximize to model native limit, e.g. 1M)",
                if c.engine.default_context == 0 {
                    "MAX (model native)".into()
                } else {
                    c.engine.default_context.to_string()
                }
            ),
            format!(
                "📈 CUDA Graphs               : {}  (max batch captured: {} · sizes: {})",
                c.engine.cuda_graphs,
                c.engine.cuda_graph_max_bs,
                if c.engine.cuda_graph_batch_sizes.is_empty() { "auto" } else { &c.engine.cuda_graph_batch_sizes }
            ),
            format!(
                "⚙️  Batching & Prefill        : max_seqs={} · max_batch_tokens={} · chunk={}",
                c.engine.max_seqs, c.engine.max_batch_tokens, c.engine.chunked_prefill_size
            ),
            format!(
                "🧭 Scheduler & TP Collectives : policy={} · mixed_chunk={} · allreduce={}",
                c.engine.schedule_policy, c.engine.enable_mixed_chunk, c.engine.allreduce_strategy
            ),
            format!(
                "⏩ Async / Overlap Scheduling : {}  (vLLM --async-scheduling: prep step N+1 while GPU runs N)",
                c.engine.async_scheduling
            ),
            format!(
                "🧪 Batched Spec In Step       : {}  (verify drafts inside the scheduler step at B>1)",
                c.engine.spec_in_step
            ),
            format!(
                "✂️  Long Prefill Threshold     : {}  (max prefill tokens per prompt per step; 0 = auto)",
                c.engine.long_prefill_token_threshold
            ),
            "💾 Save & Return to Control Center".to_string(),
            "↩ Cancel (discard unsaved edits)".to_string(),
        ];
        let Some(idx) = Select::with_theme(&theme())
            .with_prompt("Select a tuning setting to modify")
            .items(&items)
            .default(0)
            .interact_opt()?
        else {
            break;
        };
        match idx {
            0 => {
                let modes = ["auto", "off", "dflash", "mtp", "ngram", "draft"];
                let def = modes.iter().position(|&m| m == c.engine.speculative).unwrap_or(0);
                let mi = Select::with_theme(&theme())
                    .with_prompt("Speculative decoding algorithm")
                    .items(modes)
                    .default(def)
                    .interact()?;
                c.engine.speculative = modes[mi].into();
            }
            1 => {
                c.engine.spec_tokens = Input::with_theme(&theme())
                    .with_prompt("Number of speculative draft tokens (e.g. 15 for DFlash2, 3 for MTP, 5 for ngram)")
                    .default(c.engine.spec_tokens)
                    .interact_text()?;
            }
            2 => {
                c.engine.spec_max_batch = Input::with_theme(&theme())
                    .with_prompt("Max concurrent decode batch size for speculative rounds (0 = single-stream only)")
                    .default(c.engine.spec_max_batch)
                    .interact_text()?;
            }
            3 => {
                let dtypes = ["auto", "fp8", "bf16", "f16"];
                let def = dtypes.iter().position(|&d| d == c.engine.kv_cache_dtype).unwrap_or(0);
                let di = Select::with_theme(&theme())
                    .with_prompt("Paged KV cache dtype (fp8 doubles capacity & bandwidth)")
                    .items(dtypes)
                    .default(def)
                    .interact()?;
                c.engine.kv_cache_dtype = dtypes[di].into();
            }
            4 => {
                c.engine.default_context = Input::with_theme(&theme())
                    .with_prompt("Default/max context tokens (enter 0 to maximize to model's full native context)")
                    .default(c.engine.default_context)
                    .interact_text()?;
            }
            5 => {
                c.engine.cuda_graphs = Confirm::with_theme(&theme())
                    .with_prompt("Enable CUDA Graph capture for decode?")
                    .default(c.engine.cuda_graphs)
                    .interact()?;
                if c.engine.cuda_graphs {
                    c.engine.cuda_graph_max_bs = Input::with_theme(&theme())
                        .with_prompt("Largest decode batch size captured into CUDA graphs")
                        .default(c.engine.cuda_graph_max_bs)
                        .interact_text()?;
                    c.engine.cuda_graph_batch_sizes = Input::<String>::with_theme(&theme())
                        .with_prompt("Exact batch sizes to capture, e.g. 1,2,4,8,16,32 (empty = auto)")
                        .default(c.engine.cuda_graph_batch_sizes.clone())
                        .allow_empty(true)
                        .validate_with(|s: &String| {
                            tllm_core::config::parse_batch_sizes(s).map(|_| ()).map_err(|e| e.to_string())
                        })
                        .interact_text()?;
                }
            }
            6 => {
                c.engine.max_seqs = Input::with_theme(&theme())
                    .with_prompt("Max simultaneous sequences (max_seqs)")
                    .default(c.engine.max_seqs)
                    .interact_text()?;
                c.engine.max_batch_tokens = Input::with_theme(&theme())
                    .with_prompt("Max batched tokens per scheduler step")
                    .default(c.engine.max_batch_tokens)
                    .interact_text()?;
                c.engine.chunked_prefill_size = Input::with_theme(&theme())
                    .with_prompt("Chunked prefill slice size")
                    .default(c.engine.chunked_prefill_size)
                    .interact_text()?;
            }
            7 => {
                let pols = ["fair", "fcfs", "lpm"];
                let pi = Select::with_theme(&theme())
                    .with_prompt("Queue schedule policy (fair = tenant RR, fcfs = FIFO, lpm = longest cached prefix)")
                    .items(pols)
                    .default(pols.iter().position(|&p| p == c.engine.schedule_policy).unwrap_or(0))
                    .interact()?;
                c.engine.schedule_policy = pols[pi].into();
                c.engine.enable_mixed_chunk = Confirm::with_theme(&theme())
                    .with_prompt("Allow chunked prefill slices alongside active decodes (mixed chunk)?")
                    .default(c.engine.enable_mixed_chunk)
                    .interact()?;
                let ars = ["auto", "shm", "host", "p2p", "ring", "off"];
                let ai = Select::with_theme(&theme())
                    .with_prompt("TP all-reduce strategy")
                    .items(ars)
                    .default(ars.iter().position(|&a| a == c.engine.allreduce_strategy).unwrap_or(0))
                    .interact()?;
                c.engine.allreduce_strategy = ars[ai].into();
            }
            8 => {
                c.engine.async_scheduling = Confirm::with_theme(&theme())
                    .with_prompt(
                        "Enable async (overlap) scheduling? Pipelines plain steps; grammar/spec steps stay synchronous",
                    )
                    .default(c.engine.async_scheduling)
                    .interact()?;
            }
            9 => {
                c.engine.spec_in_step = Confirm::with_theme(&theme())
                    .with_prompt(
                        "Run batched speculative decoding inside the scheduler step (needs a batched-verify backend)?",
                    )
                    .default(c.engine.spec_in_step)
                    .interact()?;
            }
            10 => {
                c.engine.long_prefill_token_threshold = Input::with_theme(&theme())
                    .with_prompt("Long prefill token threshold (0 = auto: max_batch_tokens/4, 512..2048)")
                    .default(c.engine.long_prefill_token_threshold)
                    .interact_text()?;
            }
            11 => {
                write_atomic(cfg_path, &c.to_toml_string()?)?;
                println!("✓ Saved engine tuning settings to {}", cfg_path.display());
                break;
            }
            _ => break,
        }
    }
    Ok(())
}

pub(crate) async fn browse_desktop_models(c: &mut Config, cfg_path: &Path, hw: &DesktopHardware) -> Result<()> {
    let recs = recommend_models(hw);
    println!(
        "\n\x1b[1;36m=== Strata, LocalMaxxer & Colibri Curated Desktop Models ===\x1b[0m  (VRAM {:.1} GiB · RAM {:.1} GiB · Free Disk {:.1} GiB)\n",
        hw.total_vram_gb(),
        hw.total_ram_gb(),
        hw.free_storage_gb()
    );

    let mut labels: Vec<String> = recs
        .iter()
        .map(|rec| {
            let badge = fit_tier_badge(rec.tier, true);
            let pack = rec.best_pack.map(|p| p.name).unwrap_or("-");
            let tps = if rec.est_tps > 0.0 { format!("~{:.0} tok/s", rec.est_tps) } else { "n/a".into() };
            format!("{badge:<28}  {:<42}  [{:<12} · {:>5.1} GiB · {:>10}]", rec.model_label, pack, rec.download_gb, tps)
        })
        .collect();
    labels.push("↩ Back".into());

    let Some(mi) = Select::with_theme(&theme())
        .with_prompt("Select a Strata / LocalMaxxer / Colibri model to inspect & download")
        .items(&labels)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };
    if mi >= recs.len() {
        return Ok(());
    }
    let rec = &recs[mi];
    let Some(model) = find_desktop_model(rec.model_id) else {
        return Ok(());
    };

    println!("\n  Model:       {} ({})", model.label, model.params_label);
    println!("  Origin:      {}  |  Fit: {}", model.origin, fit_tier_badge(rec.tier, true));
    println!(
        "  Download:    {:.1} GiB  |  Free Disk: {:.1} GiB  |  Offload: {}  |  Est. Speed: {}",
        rec.download_gb,
        rec.free_storage_gb,
        rec.recommended_offload,
        if rec.est_tps > 0.0 { format!("~{:.0} tok/s", rec.est_tps) } else { "not runnable on this machine".into() }
    );
    println!("  Assessment:  {}", rec.reason);
    println!("  Summary:     {}\n", model.summary);

    if rec.tier == FitTier::InsufficientStorage {
        println!(
            "  \x1b[1;31m✗ Cannot download:\x1b[0m insufficient free disk space at {} (free up space or set `hub.cache_dir`).\n",
            hw.cache_dir.display()
        );
        return Ok(());
    }
    if rec.tier == FitTier::Incompatible {
        let cont = Confirm::with_theme(&theme())
            .with_prompt(
                "This model is flagged as Incompatible/Too Large for your detected hardware. Inspect packs anyway?",
            )
            .default(false)
            .interact()?;
        if !cont {
            return Ok(());
        }
    }

    let rec_pack_name = rec.best_pack.map(|p| p.name).unwrap_or("");
    let pack_labels: Vec<String> = model
        .packs
        .iter()
        .map(|p| {
            let star = if p.name == rec_pack_name { " ★ recommended" } else { "" };
            if p.files.is_empty() {
                format!(
                    "{:<14}  {:>5.1} GiB  (min {} GiB VRAM / {} GiB RAM)  {}{}",
                    p.name, p.size_gb, p.min_vram_gb, p.min_ram_gb, p.repo, star
                )
            } else {
                format!(
                    "{}  (min {} GiB VRAM / {} GiB RAM)  {}{}",
                    p.download_summary(),
                    p.min_vram_gb,
                    p.min_ram_gb,
                    p.repo,
                    star
                )
            }
        })
        .collect();
    let def_pack = model.packs.iter().position(|p| p.name == rec_pack_name).unwrap_or(0);
    let Some(pi) = Select::with_theme(&theme())
        .with_prompt(format!("Choose a curated pack for {}", model.id))
        .items(&pack_labels)
        .default(def_pack)
        .interact_opt()?
    else {
        return Ok(());
    };
    let chosen_pack = &model.packs[pi];
    let source_ref = chosen_pack.source_ref();
    commands::print_pack_plan(&source_ref);

    if !Confirm::with_theme(&theme())
        .with_prompt(if chosen_pack.files.is_empty() {
            format!("Download {} ({:.1} GiB) and register in config?", source_ref, chosen_pack.size_gb)
        } else {
            format!(
                "Download {} ({} files, {}) and register in config?",
                source_ref,
                chosen_pack.files.len(),
                tllm_core::desktop::fmt_gb(chosen_pack.download_bytes())
            )
        })
        .default(true)
        .interact()?
    {
        return Ok(());
    }

    commands::pull(
        Some(cfg_path),
        crate::PullArgs {
            model: source_ref.clone(),
            allow_low_bit: true,
            dry_run: false,
            mode_override: Some(RunMode::Desktop),
        },
    )
    .await?;

    let alias: String = Input::with_theme(&theme())
        .with_prompt("Served model name (TueriDev / OpenAI `model` field)")
        .default(model.id.to_string())
        .interact_text()?;
    let make_default =
        Confirm::with_theme(&theme()).with_prompt("Make this your default Desktop model?").default(true).interact()?;
    if make_default {
        for m in &mut c.models {
            m.default = false;
        }
    }
    c.models.retain(|m| m.name != alias);
    c.models.push(ModelEntry {
        name: alias.clone(),
        source: source_ref,
        vision: model.has_vision,
        default: make_default,
        ..Default::default()
    });
    write_atomic(cfg_path, &c.to_toml_string()?)?;
    println!("✓ Registered {:?} in {}", alias, cfg_path.display());
    Ok(())
}

pub(crate) async fn desktop_manual_pull(
    c: &mut Config,
    cfg_path: &Path,
    hw: &DesktopHardware,
    session_mode: &mut Option<RunMode>,
) -> Result<()> {
    let raw: String = Input::with_theme(&theme())
        .with_prompt("Enter Strata/LocalMaxxer/Colibri model ID or HF repo (e.g. 'qwen4-35b-a3b' or 'unsloth/GLM-5.3-Flash-GGUF:UD-IQ1_S')")
        .allow_empty(true)
        .interact_text()?;
    let input = raw.trim();
    if input.is_empty() {
        return Ok(());
    }

    let dm = match validate_desktop_source(input) {
        Ok(m) => m,
        Err(e) => {
            println!("\n  \x1b[1;31m✗ Blocked in Desktop Mode:\x1b[0m {e}\n");
            let sw = Confirm::with_theme(&theme())
                .with_prompt("Switch to Server Mode to search & download arbitrary Hugging Face repositories?")
                .default(false)
                .interact()?;
            if sw {
                toggle_mode(c, cfg_path, session_mode)?;
            }
            return Ok(());
        }
    };

    let fit = assess_fit(hw, dm);
    if fit.tier == FitTier::InsufficientStorage {
        println!("\n  \x1b[1;31m✗ Insufficient Disk Space:\x1b[0m {}\n", fit.reason);
        return Ok(());
    }
    let resolved = resolve_desktop_source(input, hw)?;
    commands::print_pack_plan(&resolved);
    println!(
        "\n  Resolved: {} → {}  [{} · ~{:.1} GiB]",
        dm.label,
        resolved,
        fit_tier_badge(fit.tier, true),
        fit.download_gb
    );
    if !Confirm::with_theme(&theme()).with_prompt("Download now?").default(true).interact()? {
        return Ok(());
    }

    commands::pull(
        Some(cfg_path),
        crate::PullArgs {
            model: resolved.clone(),
            allow_low_bit: true,
            dry_run: false,
            mode_override: Some(RunMode::Desktop),
        },
    )
    .await?;

    if Confirm::with_theme(&theme()).with_prompt("Register in config.toml?").default(true).interact()? {
        let alias: String =
            Input::with_theme(&theme()).with_prompt("Served model name").default(dm.id.to_string()).interact_text()?;
        let is_first = c.models.is_empty();
        c.models.retain(|m| m.name != alias);
        c.models.push(ModelEntry {
            name: alias.clone(),
            source: resolved,
            vision: dm.has_vision,
            default: is_first,
            ..Default::default()
        });
        write_atomic(cfg_path, &c.to_toml_string()?)?;
        println!("✓ Registered {:?} in {}", alias, cfg_path.display());
    }
    Ok(())
}

pub(crate) async fn browse_catalog(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let cats = [
        ("all", "🌟 All Curated Models (28 popular Hugging Face models)"),
        ("chat", "💬 Chat, Coding & Reasoning LLMs (Qwen 3, Llama 3.3, Gemma 4, DeepSeek R1)"),
        ("omni", "🌐 Omni Multimodal (Text + Vision + Audio In/Out: Qwen2.5-Omni, MiniCPM-o, Ultravox, Phi-4)"),
        ("stt", "🎙️  Speech-to-Text / ASR (Whisper Large v3 Turbo, Distil-Whisper, Moonshine, Parakeet)"),
        ("tts", "🔊 Text-to-Speech / Voice (Kokoro-82M, Orpheus-3B, Parler-TTS, OuteTTS, Bark)"),
        ("music", "🎵 Music & Audio Generation (ACE-Step, MusicGen Small/Medium, Stable Audio Open)"),
        ("video", "🎬 Video Generation (Wan 2.1 1.3B/14B, LTX-Video, CogVideoX, HunyuanVideo)"),
        ("bert", "🧬 BERT Encoder Family (BGE-M3, BGE-Reranker, ModernBERT, RoBERTa, XLM-R, DeBERTa)"),
        ("back", "↩ Back"),
    ];
    let labels: Vec<&str> = cats.iter().map(|(_, l)| *l).collect();
    let Some(ci) =
        Select::with_theme(&theme()).with_prompt("Select model modality").items(&labels).default(0).interact_opt()?
    else {
        return Ok(());
    };
    let (mod_key, _) = cats[ci];
    if mod_key == "back" {
        return Ok(());
    }

    let entries = catalog::by_modality(mod_key);
    let mut item_labels: Vec<String> = entries
        .iter()
        .map(|e| {
            format!(
                "[{}] {:<34} ({}, ~{:.1} GB, min {} GB VRAM) — {}",
                e.kind.as_str().to_uppercase(),
                e.label,
                e.format,
                e.approx_gb,
                e.min_vram_gb,
                e.summary
            )
        })
        .collect();
    item_labels.push("↩ Back".into());

    let Some(mi) = Select::with_theme(&theme())
        .with_prompt("Choose a model to download & configure")
        .items(&item_labels)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };
    if mi >= entries.len() {
        return Ok(());
    }
    let chosen = entries[mi];

    println!("\n  Selected:    {} ({})", chosen.label, chosen.source);
    println!(
        "  Modality:    {}  |  Format: {}  |  Size: ~{:.1} GB (min {} GB VRAM)",
        chosen.kind.as_str(),
        chosen.format,
        chosen.approx_gb,
        chosen.min_vram_gb
    );
    println!("  Summary:     {}\n", chosen.summary);

    if !Confirm::with_theme(&theme())
        .with_prompt(format!("Download {} now and add it to your config?", chosen.source))
        .default(true)
        .interact()?
    {
        return Ok(());
    }

    commands::pull(
        Some(cfg_path),
        crate::PullArgs {
            model: chosen.source.to_string(),
            allow_low_bit: true,
            dry_run: false,
            mode_override: Some(RunMode::Server),
        },
    )
    .await?;

    let alias: String = Input::with_theme(&theme())
        .with_prompt("Served model name (clients pass this in `model`)")
        .default(chosen.id.to_string())
        .interact_text()?;

    let make_default = Confirm::with_theme(&theme())
        .with_prompt("Make this the default model?")
        .default(c.models.is_empty())
        .interact()?;
    if make_default {
        for m in &mut c.models {
            m.default = false;
        }
    }
    c.models.retain(|m| m.name != alias);
    c.models.push(ModelEntry {
        name: alias.clone(),
        source: chosen.source.to_string(),
        task: chosen.kind.as_str().to_string(),
        vision: matches!(chosen.kind, tllm_core::arch::ModelKind::Omni),
        default: make_default,
        ..Default::default()
    });
    write_atomic(cfg_path, &c.to_toml_string()?)?;
    println!("✓ Registered {:?} in {}", alias, cfg_path.display());
    Ok(())
}

pub(crate) async fn interactive_hf_search(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let query: String = Input::with_theme(&theme())
        .with_prompt("Search Hugging Face (e.g. 'whisper', 'kokoro', 'wan2.1', 'bge-reranker', 'qwen3')")
        .interact_text()?;
    if query.trim().is_empty() {
        return Ok(());
    }

    let filters = [
        (None, "All Formats (GGUF + Safetensors + ONNX)"),
        (Some("gguf"), "GGUF Quantized Models Only"),
        (Some("automatic-speech-recognition"), "Speech-to-Text (ASR / Whisper)"),
        (Some("text-to-speech"), "Text-to-Speech (TTS)"),
        (Some("text-to-audio"), "Music & Audio Generation"),
        (Some("text-to-video"), "Video Generation"),
        (Some("sentence-similarity"), "BERT Embeddings / Similarity"),
        (Some("text-classification"), "BERT Rerankers & Classifiers"),
    ];
    let flabels: Vec<&str> = filters.iter().map(|(_, l)| *l).collect();
    let fi = Select::with_theme(&theme())
        .with_prompt("Filter Hugging Face results by format/task")
        .items(&flabels)
        .default(0)
        .interact()?;

    let h = commands::hub(c, true)?;
    let hits = h.search_filtered(&query, filters[fi].0, 15).await?;
    if hits.is_empty() {
        println!("No models matched {query:?}.");
        return Ok(());
    }

    let mut hlabels: Vec<String> =
        hits.iter().map(|hit| format!("{:<52}  ⬇ {}  ♥ {}", hit.repo, hit.downloads, hit.likes)).collect();
    hlabels.push("↩ Cancel".into());

    let Some(hi) = Select::with_theme(&theme())
        .with_prompt("Select a repository to inspect & download")
        .items(&hlabels)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };
    if hi >= hits.len() {
        return Ok(());
    }

    let mut mref = ModelRef::parse(&hits[hi].repo)?;
    let mut res = h.resolve(&mref).await?;
    if res.variants.len() > 1 {
        let def_idx = res.variants.iter().position(|v| *v == res.quant).unwrap_or(0);
        let vi = Select::with_theme(&theme())
            .with_prompt(format!("Choose quantization / format variant for {}", mref.repo))
            .items(&res.variants)
            .default(def_idx)
            .interact()?;
        mref.quant = Some(res.variants[vi].clone());
        res = h.resolve(&mref).await?;
    }

    println!(
        "\nResolved {} [{}]: {} file(s), total {}",
        res.model_ref,
        res.quant,
        res.files.len(),
        human(res.total_bytes())
    );
    if !Confirm::with_theme(&theme()).with_prompt("Download now?").default(true).interact()? {
        return Ok(());
    }
    commands::pull(
        Some(cfg_path),
        crate::PullArgs {
            model: res.model_ref.to_string(),
            allow_low_bit: true,
            dry_run: false,
            mode_override: Some(RunMode::Server),
        },
    )
    .await?;

    if Confirm::with_theme(&theme()).with_prompt("Register in config.toml?").default(true).interact()? {
        let alias: String = Input::with_theme(&theme())
            .with_prompt("Served model alias")
            .default(short_alias(&hits[hi].repo))
            .interact_text()?;
        c.models.retain(|m| m.name != alias);
        let is_first = c.models.is_empty();
        c.models.push(ModelEntry {
            name: alias,
            source: res.model_ref.to_string(),
            default: is_first,
            ..Default::default()
        });
        write_atomic(cfg_path, &c.to_toml_string()?)?;
    }
    Ok(())
}

pub(crate) fn interactive_autotune(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let h = commands::hub(c, true)?;
    let local = h.list_local().unwrap_or_default();
    let mut candidates: Vec<(String, PathBuf, Option<String>)> = Vec::new();
    for lm in &local {
        let task = c
            .models
            .iter()
            .find(|m| m.source == lm.model_ref)
            .and_then(|m| (!m.task.is_empty()).then(|| m.task.clone()));
        candidates.push((format!("{} ({})", lm.model_ref, human(lm.total_bytes)), lm.main.clone(), task));
    }
    for m in &c.models {
        let p = Path::new(&m.source);
        if p.exists() && !candidates.iter().any(|(_, cp, _)| cp == p) {
            candidates.push((
                format!("{} ({})", m.name, m.source),
                p.to_path_buf(),
                (!m.task.is_empty()).then(|| m.task.clone()),
            ));
        }
    }
    if candidates.is_empty() {
        println!("\nNo local models downloaded yet — download one from 'Browse Popular Models' first!");
        return Ok(());
    }

    let clabels: Vec<&str> = candidates.iter().map(|(l, _, _)| l.as_str()).collect();
    let Some(ci) = Select::with_theme(&theme())
        .with_prompt("Select model to AutoTune for your hardware")
        .items(&clabels)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };

    let profiles = [
        (TuneProfile::Balanced, "⚖️  Balanced (Recommended: large context + high simultaneous users + fast tok/s)"),
        (TuneProfile::MaxUsers, "👥 Max Simultaneous Users (Aggressive FP8 KV + max concurrency)"),
        (TuneProfile::MaxContext, "📜 Max Context Window (Stretch sequence length to the hardware limit)"),
        (TuneProfile::Latency, "⚡ Lowest Single-User Latency (Max single-stream tok/s + speculation)"),
    ];
    let plabels: Vec<&str> = profiles.iter().map(|(_, l)| *l).collect();
    let pi =
        Select::with_theme(&theme()).with_prompt("Choose optimization goal").items(&plabels).default(0).interact()?;

    let (_, ref mpath, ref task_hint) = candidates[ci];
    let spec = if mpath.extension().and_then(|s| s.to_str()) == Some("gguf") {
        ModelSpec::from_gguf(&Gguf::open(mpath)?)?
    } else {
        ModelSpec::from_hf_dir(mpath, task_hint.as_deref())?
    };

    let hw = HostHardware::detect(crate::cuda_discover().unwrap_or_default());
    let rec = autotune(&hw, &spec, profiles[pi].0);
    commands::print_autotune_report(&rec);

    if Confirm::with_theme(&theme())
        .with_prompt(format!("Apply these optimal settings to {}?", cfg_path.display()))
        .default(true)
        .interact()?
    {
        rec.apply_to(c);
        write_atomic(cfg_path, &c.to_toml_string()?)?;
        println!("✓ Saved AutoTuned configuration to {}", cfg_path.display());
    }
    Ok(())
}

pub(crate) async fn manage_local_models(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let h = commands::hub(c, true)?;
    let local = h.list_local()?;
    if local.is_empty() {
        println!("\nCache {} is empty.", c.cache_dir().display());
        return Ok(());
    }
    let mut labels: Vec<String> =
        local.iter().map(|m| format!("{:<52}  {:<12}  {}", m.model_ref, m.quant, human(m.total_bytes))).collect();
    labels.push("↩ Back".into());

    let Some(idx) =
        Select::with_theme(&theme()).with_prompt("Select a local model").items(&labels).default(0).interact_opt()?
    else {
        return Ok(());
    };
    if idx >= local.len() {
        return Ok(());
    }
    let chosen = &local[idx];
    let actions = [
        "🔍 Show architecture & memory details",
        "⭐ Register / Set as Default Model in config.toml",
        "🗑️  Delete from disk cache",
        "↩ Back",
    ];
    let Some(act) = Select::with_theme(&theme())
        .with_prompt(chosen.model_ref.to_string())
        .items(actions)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };
    match act {
        0 => commands::show(Some(cfg_path), &chosen.model_ref.to_string()).await?,
        1 => {
            let alias: String = Input::with_theme(&theme())
                .with_prompt("Served model name")
                .default(short_alias(&chosen.model_ref))
                .interact_text()?;
            for m in &mut c.models {
                m.default = false;
            }
            c.models.retain(|m| m.name != alias);
            c.models.push(ModelEntry {
                name: alias.clone(),
                source: chosen.model_ref.to_string(),
                default: true,
                ..Default::default()
            });
            write_atomic(cfg_path, &c.to_toml_string()?)?;
            println!("✓ Set {:?} as default model.", alias);
        }
        2 => {
            let confirmed = Confirm::with_theme(&theme())
                .with_prompt(format!("Delete {} ({})?", chosen.model_ref, human(chosen.total_bytes)))
                .default(false)
                .interact()?;
            if confirmed {
                let freed = h.remove(&ModelRef::parse(&chosen.model_ref)?)?;
                println!("✓ Freed {}", human(freed));
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn manage_security(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let pols = c.resolved_key_policies().unwrap_or_default();
    println!("\nCurrent Security Mode:");
    if pols.is_empty() {
        println!("  • Open Mode (No API keys required — ideal for local workstation use)");
    } else {
        for p in &pols {
            println!("  • Key {:?}  role={}  models={:?}  rpm={}", p.name, p.role, p.models, p.requests_per_minute);
        }
    }
    if !c.server.mcp_api_key.is_empty() {
        let kind = if c.server.mcp_api_key.starts_with("sha256:") { "SHA-256 hashed" } else { "plaintext" };
        println!("  • Dedicated MCP API key: configured ({kind}) for POST /mcp");
    }
    if tls::scheme(c) == "https" {
        println!("  • HTTPS on (cert {})", c.server.tls_cert);
    } else {
        println!("  • Plain HTTP (no TLS)");
    }

    let items = [
        "➕ Create a new SHA-256 hashed API key (sk-tllm-...)",
        "🔓 Switch to Open Local Mode (make API key optional / clear keys)",
        "🗑️  Remove a specific key policy",
        "🔒 HTTPS / TLS (self-signed, your own certificate, or off)",
        "↩ Back",
    ];
    let Some(sel) =
        Select::with_theme(&theme()).with_prompt("Security & Access Control").items(items).default(0).interact_opt()?
    else {
        return Ok(());
    };
    match sel {
        0 => {
            let name: String = Input::with_theme(&theme())
                .with_prompt("Key / tenant name (e.g. laptop, team-a, ai-admin)")
                .interact_text()?;
            let roles = ["inference (can call models)", "admin (can call models + configure via /mcp)"];
            let ri = Select::with_theme(&theme()).with_prompt("Role").items(roles).default(0).interact()?;
            let role = if ri == 1 { "admin" } else { "inference" };
            let raw = format!(
                "sk-tllm-{}{}",
                uuid::Uuid::new_v4().simple(),
                &uuid::Uuid::new_v4().simple().to_string()[..16]
            );
            let hashed = hash_api_key(&raw);
            c.key_policies.retain(|k| k.name != name);
            c.key_policies.push(KeyPolicy {
                name: name.clone(),
                key: hashed,
                role: role.into(),
                allow_mcp: true,
                ..Default::default()
            });
            write_atomic(cfg_path, &c.to_toml_string()?)?;
            println!("\n  ✓ Created key {:?} (role: {role})", name);
            println!("  \x1b[1;32mSave this secret now (only its SHA-256 hash is stored on disk):\x1b[0m");
            println!("    {raw}\n");
        }
        1 => {
            let confirmed = Confirm::with_theme(&theme())
                .with_prompt("Clear all API keys so clients can connect without a Bearer token?")
                .default(false)
                .interact()?;
            if confirmed {
                c.server.api_keys.clear();
                c.key_policies.clear();
                write_atomic(cfg_path, &c.to_toml_string()?)?;
                println!("✓ Open mode enabled (API keys optional).");
            }
        }
        2 => {
            if c.key_policies.is_empty() && c.server.api_keys.is_empty() {
                println!("No keys configured.");
                return Ok(());
            }
            let names: Vec<String> = c.key_policies.iter().map(|k| k.name.clone()).collect();
            if !names.is_empty() {
                if let Some(i) =
                    Select::with_theme(&theme()).with_prompt("Remove which key policy?").items(&names).interact_opt()?
                {
                    let removed = c.key_policies.remove(i);
                    write_atomic(cfg_path, &c.to_toml_string()?)?;
                    println!("✓ Removed key policy {:?}.", removed.name);
                }
            }
        }
        3 => manage_tls(c, cfg_path)?,
        _ => {}
    }
    Ok(())
}

/// Security menu → HTTPS / TLS: generate a self-signed pair, point at your own PEM files, or
/// turn TLS off. Saved to `server.tls_cert` / `server.tls_key`; takes effect on next start.
pub(crate) fn manage_tls(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let items = [
        "🪪 Generate a self-signed certificate & enable HTTPS (lab / internal use)",
        "📄 Use my own certificate chain + private key (PEM files)",
        "🔓 Turn HTTPS off (plain HTTP)",
        "↩ Back",
    ];
    let Some(sel) = Select::with_theme(&theme()).with_prompt("HTTPS / TLS").items(items).default(0).interact_opt()?
    else {
        return Ok(());
    };
    match sel {
        0 => {
            let hosts_in: String = Input::with_theme(&theme())
                .with_prompt("Host names / IPs clients will use (comma-separated)")
                .default(tls::default_san_hosts(c).join(","))
                .interact_text()?;
            let hosts: Vec<String> =
                hosts_in.split(',').map(|h| h.trim().to_string()).filter(|h| !h.is_empty()).collect();
            let (cert, key) = tls::self_signed_paths(cfg_path);
            if (cert.exists() || key.exists())
                && !Confirm::with_theme(&theme())
                    .with_prompt(format!(
                        "Replace the existing certificate in {}?",
                        cert.parent().unwrap_or(&cert).display()
                    ))
                    .default(false)
                    .interact()?
            {
                return Ok(());
            }
            tls::generate_self_signed(&cert, &key, &hosts)?;
            c.server.tls_cert = cert.to_string_lossy().into_owned();
            c.server.tls_key = key.to_string_lossy().into_owned();
            write_atomic(cfg_path, &c.to_toml_string()?)?;
            println!("\n  ✓ HTTPS enabled with a self-signed certificate for {hosts:?}");
            println!("    cert: {}\n    key:  {} (owner-only)", c.server.tls_cert, c.server.tls_key);
            println!("  Clients on other machines verify it with this cert, e.g.:");
            println!("    curl --cacert {} https://<host>:{}/v1/models", c.server.tls_cert, c.server.port);
            println!("    tuerillm bench --url https://<host>:{} --cacert {}", c.server.port, c.server.tls_cert);
            println!("  (This TUI and the local CLI trust it automatically.) Restart the server to apply.\n");
        }
        1 => {
            let cert: String = Input::with_theme(&theme())
                .with_prompt("Certificate chain PEM (server cert first, then intermediates)")
                .default(c.server.tls_cert.clone())
                .interact_text()?;
            let key: String = Input::with_theme(&theme())
                .with_prompt("Private key PEM")
                .default(c.server.tls_key.clone())
                .interact_text()?;
            let (cert, key) = (cert.trim().to_string(), key.trim().to_string());
            if let Err(e) = tls::validate_server_files(&cert, &key) {
                println!("\n  ✗ Not saved: {e:#}\n");
                return Ok(());
            }
            c.server.tls_cert = cert;
            c.server.tls_key = key;
            write_atomic(cfg_path, &c.to_toml_string()?)?;
            println!("\n  ✓ HTTPS enabled with {} (validated). Restart the server to apply.\n", c.server.tls_cert);
        }
        2 if Confirm::with_theme(&theme())
            .with_prompt("Serve plain HTTP (certificate files are kept on disk)?")
            .default(false)
            .interact()? =>
        {
            c.server.tls_cert.clear();
            c.server.tls_key.clear();
            write_atomic(cfg_path, &c.to_toml_string()?)?;
            println!("✓ HTTPS off. Restart the server to apply.");
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn show_mcp_guide(c: &mut Config, cfg_path: &Path) -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.current-exe.current-exe — displays binary path in MCP configuration guide text only
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("tuerillm"));
    loop {
        let host = if c.server.host == "0.0.0.0" { "127.0.0.1" } else { c.server.host.as_str() };
        let mcp_url = format!("{}://{host}:{}/mcp", tls::scheme(c), c.server.port);
        let pols = c.resolved_key_policies().unwrap_or_default();
        let has_dedicated = !c.server.mcp_api_key.is_empty();
        let needs_key = has_dedicated || !pols.is_empty();

        println!("\n\x1b[1;36m=== AI / MCP Configuration & API Keys ===\x1b[0m");
        if has_dedicated {
            let kind = if c.server.mcp_api_key.starts_with("sha256:") { "SHA-256 hashed" } else { "plaintext" };
            println!("  \x1b[1;32mPOST /mcp Auth:\x1b[0m Dedicated MCP API key active ({kind})");
        } else if !pols.is_empty() {
            println!(
                "  \x1b[1;33mPOST /mcp Auth:\x1b[0m Requires an admin API key policy ({} key(s) configured)",
                pols.len()
            );
        } else {
            println!("  \x1b[1;33mPOST /mcp Auth:\x1b[0m Open local mode (no MCP API key set yet)");
        }
        if !c.mcp.is_empty() {
            println!("  \x1b[1;35mOutbound MCP Tool Servers ({}):\x1b[0m", c.mcp.len());
            for m in &c.mcp {
                let key_badge = if !m.api_key.is_empty() {
                    " [api_key set]"
                } else if m.headers.keys().any(|k| k.eq_ignore_ascii_case("authorization")) {
                    " [auth header]"
                } else {
                    " [no key]"
                };
                let target = if m.kind == "http" { &m.url } else { &m.command };
                println!("    • {} [{}] {}{}", m.name, m.kind, target, key_badge);
            }
        }

        let stdio_snippet = json!({
            "mcpServers": {
                "tuerillm": {
                    "command": exe.display().to_string(),
                    "args": ["-c", cfg_path.display().to_string(), "mcp-serve"]
                }
            }
        });
        let http_snippet = if needs_key {
            json!({
                "mcpServers": {
                    "tuerillm-http": {
                        "url": mcp_url,
                        "headers": {
                            "Authorization": "Bearer <YOUR_MCP_API_KEY>"
                        }
                    }
                }
            })
        } else {
            json!({
                "mcpServers": {
                    "tuerillm-http": {
                        "url": mcp_url
                    }
                }
            })
        };

        println!("\n1) \x1b[1mStdio MCP Config\x1b[0m (claude_desktop_config.json / mcp_config.json):");
        println!("{}", serde_json::to_string_pretty(&stdio_snippet)?);
        println!("\n2) \x1b[1mStreamable HTTP MCP Config\x1b[0m (`POST {mcp_url}`):");
        println!("{}\n", serde_json::to_string_pretty(&http_snippet)?);

        let actions = [
            "🔑 Generate dedicated MCP Server API key (SHA-256 hashed for POST /mcp)",
            "✏️  Set custom MCP Server API key (POST /mcp)",
            "🔓 Clear dedicated MCP Server API key",
            "🔌 Manage outbound MCP tool servers & their API keys ([[mcp]])",
            "↩ Back",
        ];
        let Some(sel) = Select::with_theme(&theme())
            .with_prompt("MCP Setup & API Keys")
            .items(actions)
            .default(0)
            .interact_opt()?
        else {
            return Ok(());
        };
        match sel {
            0 => {
                let raw = format!(
                    "sk-tllm-mcp-{}{}",
                    uuid::Uuid::new_v4().simple(),
                    &uuid::Uuid::new_v4().simple().to_string()[..16]
                );
                c.server.mcp_api_key = hash_api_key(&raw);
                write_atomic(cfg_path, &c.to_toml_string()?)?;
                let ready_snippet = json!({
                    "mcpServers": {
                        "tuerillm-http": {
                            "url": mcp_url,
                            "headers": {
                                "Authorization": format!("Bearer {raw}")
                            }
                        }
                    }
                });
                println!("\n  ✓ Dedicated MCP Server API key saved (SHA-256 hash stored in {}).", cfg_path.display());
                println!("  \x1b[1;32mSave this secret now — it will not be shown again:\x1b[0m");
                println!("    {raw}\n");
                println!("  Ready-to-paste HTTP MCP client snippet:");
                println!("{}\n", serde_json::to_string_pretty(&ready_snippet)?);
                println!("  Restart `tuerillm serve` for the new MCP key to take effect.");
            }
            1 => {
                let raw: String = Input::with_theme(&theme())
                    .with_prompt("Enter MCP Server API key for POST /mcp (empty to cancel)")
                    .allow_empty(true)
                    .interact_text()?;
                let raw = raw.trim();
                if raw.is_empty() {
                    continue;
                }
                let store_hashed = Confirm::with_theme(&theme())
                    .with_prompt("Store as SHA-256 hash on disk? (recommended)")
                    .default(true)
                    .interact()?;
                c.server.mcp_api_key =
                    if store_hashed && !raw.starts_with("sha256:") { hash_api_key(raw) } else { raw.to_string() };
                write_atomic(cfg_path, &c.to_toml_string()?)?;
                println!(
                    "\n  ✓ Saved dedicated MCP Server API key ({}). Restart `tuerillm serve` to apply.",
                    if c.server.mcp_api_key.starts_with("sha256:") { "SHA-256 hashed" } else { "plaintext" }
                );
            }
            2 => {
                if c.server.mcp_api_key.is_empty() {
                    println!("\n  No dedicated MCP Server API key is currently set.");
                } else if Confirm::with_theme(&theme())
                    .with_prompt("Clear the dedicated MCP Server API key?")
                    .default(false)
                    .interact()?
                {
                    c.server.mcp_api_key.clear();
                    write_atomic(cfg_path, &c.to_toml_string()?)?;
                    println!("\n  ✓ Cleared dedicated MCP Server API key.");
                }
            }
            3 => manage_outbound_mcp_servers(c, cfg_path)?,
            _ => return Ok(()),
        }
    }
}

fn manage_outbound_mcp_servers(c: &mut Config, cfg_path: &Path) -> Result<()> {
    loop {
        let mut items: Vec<String> = c
            .mcp
            .iter()
            .map(|m| {
                let key_state = if !m.api_key.is_empty() {
                    "key set"
                } else if m.headers.keys().any(|k| k.eq_ignore_ascii_case("authorization")) {
                    "auth header"
                } else {
                    "no key"
                };
                let target =
                    if m.kind == "http" { m.url.clone() } else { format!("{} {}", m.command, m.args.join(" ")) };
                format!("{} [{} · {}] {}", m.name, m.kind, key_state, target)
            })
            .collect();
        let n = items.len();
        items.push("➕ Add HTTP MCP tool server (with API key)".into());
        items.push("↩ Back".into());

        let Some(sel) = Select::with_theme(&theme())
            .with_prompt("Outbound MCP Tool Servers ([[mcp]])")
            .items(&items)
            .default(n)
            .interact_opt()?
        else {
            return Ok(());
        };
        if sel < n {
            let mut opts = vec![if c.mcp[sel].enabled { "Disable" } else { "Enable" }];
            if c.mcp[sel].kind == "http" {
                opts.push("Set / update API key");
                opts.push("Clear API key");
            }
            opts.push("Remove");
            opts.push("↩ Back");
            let Some(act) = Select::with_theme(&theme())
                .with_prompt(format!("MCP server {:?}", c.mcp[sel].name))
                .items(&opts)
                .default(opts.len() - 1)
                .interact_opt()?
            else {
                continue;
            };
            match opts[act] {
                "Enable" | "Disable" => {
                    c.mcp[sel].enabled = !c.mcp[sel].enabled;
                    write_atomic(cfg_path, &c.to_toml_string()?)?;
                }
                "Set / update API key" => {
                    let key: String = Input::with_theme(&theme())
                        .with_prompt("API key (Bearer token or env:VAR_NAME)")
                        .interact_text()?;
                    c.mcp[sel].api_key = key.trim().to_string();
                    write_atomic(cfg_path, &c.to_toml_string()?)?;
                    println!("  ✓ Updated API key for MCP server {:?}.", c.mcp[sel].name);
                }
                "Clear API key" => {
                    c.mcp[sel].api_key.clear();
                    c.mcp[sel].headers.retain(|k, _| !k.eq_ignore_ascii_case("authorization"));
                    write_atomic(cfg_path, &c.to_toml_string()?)?;
                    println!("  ✓ Cleared API key for MCP server {:?}.", c.mcp[sel].name);
                }
                "Remove" => {
                    let removed = c.mcp.remove(sel);
                    write_atomic(cfg_path, &c.to_toml_string()?)?;
                    println!("  ✓ Removed MCP server {:?}.", removed.name);
                }
                _ => {}
            }
        } else if sel == n {
            let name: String =
                Input::with_theme(&theme()).with_prompt("Server name (e.g. github, jira)").interact_text()?;
            let url: String = Input::with_theme(&theme())
                .with_prompt("Streamable HTTP URL (e.g. https://.../mcp)")
                .interact_text()?;
            let key: String = Input::with_theme(&theme())
                .with_prompt("API key (sent as Bearer token; supports env:VAR_NAME; empty for none)")
                .allow_empty(true)
                .interact_text()?;
            c.mcp.retain(|m| m.name != name);
            c.mcp.push(McpEntry {
                name: name.clone(),
                kind: "http".into(),
                url: url.trim().to_string(),
                api_key: key.trim().to_string(),
                enabled: true,
                ..Default::default()
            });
            write_atomic(cfg_path, &c.to_toml_string()?)?;
            println!("  ✓ Added HTTP MCP server {:?}.", name);
        } else {
            return Ok(());
        }
    }
}

pub(crate) async fn doctor_or_wizard(explicit: Option<&Path>, mode_override: Option<RunMode>) -> Result<()> {
    let opts = [
        "🩺 Run System Doctor (check GPUs/iGPUs, RAM, storage, driver, PTX JIT & security)",
        "🧙 Open Full Settings Wizard (`tuerillm setup`)",
        "↩ Back",
    ];
    let Some(i) = Select::with_theme(&theme())
        .with_prompt("Diagnostics & Advanced Setup")
        .items(opts)
        .default(0)
        .interact_opt()?
    else {
        return Ok(());
    };
    match i {
        0 => crate::ops_cli::doctor(explicit, mode_override)?,
        1 => crate::wizard::run(explicit).await?,
        _ => {}
    }
    Ok(())
}
