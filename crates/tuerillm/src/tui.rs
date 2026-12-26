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

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use dialoguer::theme::ColorfulTheme;
use dialoguer::{Confirm, Input, Select};
use serde_json::json;
use tllm_core::arch::ModelSpec;
use tllm_core::autotune::{autotune, HostHardware, TuneProfile};
use tllm_core::catalog;
use tllm_core::config::{default_write_path, hash_api_key, write_atomic, Config, KeyPolicy, ModelEntry};
use tllm_gguf::Gguf;
use tllm_hub::ModelRef;

use crate::commands::{self, human};
use crate::ServeArgs;

fn theme() -> ColorfulTheme {
    ColorfulTheme::default()
}

fn resolve_cfg_path(explicit: Option<&Path>) -> PathBuf {
    explicit.map(Path::to_path_buf).unwrap_or_else(default_write_path)
}

fn short_alias(repo: &str) -> String {
    let base = repo.split(':').next().unwrap_or(repo);
    let tail = base.rsplit('/').next().unwrap_or(base);
    tail.strip_suffix("-GGUF").or_else(|| tail.strip_suffix("-gguf")).unwrap_or(tail).to_ascii_lowercase()
}

fn print_dashboard_banner(c: &Config, cfg_path: &Path) {
    let gpus = tllm_cuda::discover().unwrap_or_default();
    let hw = HostHardware::detect(gpus);
    let cached = commands::hub(c, true).and_then(|h| Ok(h.list_local()?)).unwrap_or_default();
    let cached_bytes: u64 = cached.iter().map(|m| m.total_bytes).sum();
    let pols = c.resolved_key_policies().unwrap_or_default();

    println!("\n\x1b[1;36m╭──────────────────────────────────────────────────────────────────────────────╮\x1b[0m");
    println!(
        "\x1b[1;36m│\x1b[0m  \x1b[1;37mTueriLLM Control Center\x1b[0m  v{:<10}  Pure-Rust Multimodal Inference Engine \x1b[1;36m│\x1b[0m",
        env!("CARGO_PKG_VERSION")
    );
    println!("\x1b[1;36m├──────────────────────────────────────────────────────────────────────────────┤\x1b[0m");

    if hw.gpus.is_empty() {
        println!(
            "\x1b[1;36m│\x1b[0m  \x1b[1;33mGPU:\x1b[0m      No CUDA GPU detected ({} CPU cores, {} host RAM)",
            hw.cpu_cores,
            human(hw.total_ram_bytes)
        );
    } else {
        for g in &hw.gpus {
            println!(
                "\x1b[1;36m│\x1b[0m  \x1b[1;32mGPU [{}]:\x1b[0m  {} ({}, {} free / {} total, ~{:.0} GB/s)",
                g.ordinal,
                g.name,
                g.cc,
                human(g.free_bytes),
                human(g.total_bytes),
                g.mem_bw_gbs
            );
        }
        println!(
            "\x1b[1;36m│\x1b[0m  \x1b[1;34mHost:\x1b[0m     {} RAM ({} avail) · {} CPU cores",
            human(hw.total_ram_bytes),
            human(hw.avail_ram_bytes),
            hw.cpu_cores
        );
    }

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
        "\x1b[1;36m│\x1b[0m  \x1b[2mConfig:   {} · Listen http://{}:{}\x1b[0m",
        cfg_path.display(),
        c.server.host,
        c.server.port
    );
    println!("\x1b[1;36m╰──────────────────────────────────────────────────────────────────────────────╯\x1b[0m");
}

pub async fn run(explicit: Option<&Path>) -> Result<()> {
    let cfg_path = resolve_cfg_path(explicit);
    loop {
        let mut c = Config::load(explicit).map(|l| l.config).unwrap_or_default();
        print_dashboard_banner(&c, &cfg_path);

        let items = [
            "🚀 Quick Launch Server       (Pick model → AutoTune → Start serving)",
            "📦 Browse Popular Models     (Chat, Omni, STT, TTS, Music, Video, BERT)",
            "🔎 Search Hugging Face Hub   (Find & download GGUF, Safetensors, or ONNX)",
            "⚡ 1-Step Detect & AutoTune  (Max context window + max simultaneous users)",
            "🗂️  Manage Local Models       (Inspect, register, set default, or delete)",
            "🔐 Security & API Keys       (Optional keys, SHA-256 policies, quotas)",
            "🤖 AI / MCP Setup Guide      (Let Claude / Cursor / Antigravity configure TueriLLM)",
            "🩺 System Doctor & Wizard    (Run diagnostics or full config editor)",
            "🚪 Exit",
        ];

        let Some(choice) = Select::with_theme(&theme())
            .with_prompt("Choose an action (↑/↓ arrows, Enter to select, Esc/q to exit)")
            .items(items)
            .default(0)
            .interact_opt()?
        else {
            break;
        };

        match choice {
            0 => {
                if quick_launch(explicit, &mut c, &cfg_path).await? {
                    return Ok(());
                }
            }
            1 => browse_catalog(&mut c, &cfg_path).await?,
            2 => interactive_hf_search(&mut c, &cfg_path).await?,
            3 => interactive_autotune(&mut c, &cfg_path)?,
            4 => manage_local_models(&mut c, &cfg_path).await?,
            5 => manage_security(&mut c, &cfg_path)?,
            6 => show_mcp_guide(&c, &cfg_path)?,
            7 => doctor_or_wizard(explicit).await?,
            _ => break,
        }
    }
    Ok(())
}

async fn quick_launch(explicit: Option<&Path>, c: &mut Config, cfg_path: &Path) -> Result<bool> {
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
    choices.push((
        "📦 Pick & download a model from the Popular Catalog first…".into(),
        "__catalog__".into(),
        String::new(),
    ));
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
        browse_catalog(c, cfg_path).await?;
        return Ok(false);
    }

    let auto = Confirm::with_theme(&theme())
        .with_prompt("Run 1-Step Detect & AutoTune automatically for your GPU + this model?")
        .default(true)
        .interact()?;

    let port: u16 =
        Input::with_theme(&theme()).with_prompt("HTTP port to listen on").default(c.server.port).interact_text()?;

    println!("\nStarting TueriLLM on http://{}:{port} … (Ctrl+C to stop)\n", c.server.host);
    commands::serve(
        explicit,
        ServeArgs {
            model_pos: Some(source.clone()),
            port: Some(port),
            autotune: auto,
            tune_profile: "balanced".into(),
            task: (!task.is_empty()).then(|| task.clone()),
            backend: "cuda".into(),
            ..Default::default()
        },
    )
    .await?;
    Ok(true)
}

async fn browse_catalog(c: &mut Config, cfg_path: &Path) -> Result<()> {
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
        crate::PullArgs { model: chosen.source.to_string(), allow_low_bit: true, dry_run: false },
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

async fn interactive_hf_search(c: &mut Config, cfg_path: &Path) -> Result<()> {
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
        crate::PullArgs { model: res.model_ref.to_string(), allow_low_bit: true, dry_run: false },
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

fn interactive_autotune(c: &mut Config, cfg_path: &Path) -> Result<()> {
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

    let hw = HostHardware::detect(tllm_cuda::discover().unwrap_or_default());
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

async fn manage_local_models(c: &mut Config, cfg_path: &Path) -> Result<()> {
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

fn manage_security(c: &mut Config, cfg_path: &Path) -> Result<()> {
    let pols = c.resolved_key_policies().unwrap_or_default();
    println!("\nCurrent Security Mode:");
    if pols.is_empty() {
        println!("  • Open Mode (No API keys required — ideal for local workstation use)");
    } else {
        for p in &pols {
            println!("  • Key {:?}  role={}  models={:?}  rpm={}", p.name, p.role, p.models, p.requests_per_minute);
        }
    }

    let items = [
        "➕ Create a new SHA-256 hashed API key (sk-tllm-...)",
        "🔓 Switch to Open Local Mode (make API key optional / clear keys)",
        "🗑️  Remove a specific key policy",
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
        _ => {}
    }
    Ok(())
}

fn show_mcp_guide(c: &Config, cfg_path: &Path) -> Result<()> {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("tuerillm"));
    let stdio_snippet = json!({
        "mcpServers": {
            "tuerillm": {
                "command": exe.display().to_string(),
                "args": ["-c", cfg_path.display().to_string(), "mcp-serve"]
            }
        }
    });
    let host = if c.server.host == "0.0.0.0" { "127.0.0.1" } else { c.server.host.as_str() };
    println!("\n\x1b[1;36m=== AI / MCP Configuration for TueriLLM ===\x1b[0m");
    println!("Any MCP-compatible AI agent (Claude Desktop, Cursor, Google Antigravity, Windsurf)");
    println!("can detect your GPUs, browse/pull models, run AutoTune, and edit settings for you!\n");
    println!("1) \x1b[1mStdio MCP Config\x1b[0m (add to claude_desktop_config.json / mcp_config.json):");
    println!("{}\n", serde_json::to_string_pretty(&stdio_snippet)?);
    println!("2) \x1b[1mStreamable HTTP MCP Endpoint\x1b[0m (when `tuerillm serve` is running):");
    println!(
        "   POST http://{host}:{}/mcp   (open in no-key mode; requires role=\"admin\" key when auth is enabled)\n",
        c.server.port
    );
    let _ = Input::<String>::with_theme(&theme())
        .with_prompt("Press Enter to return to Control Center")
        .allow_empty(true)
        .interact_text()
        .context("prompt")?;
    Ok(())
}

async fn doctor_or_wizard(explicit: Option<&Path>) -> Result<()> {
    let opts = [
        "🩺 Run System Doctor (check GPUs, driver, PTX JIT, security & cache)",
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
        0 => crate::ops_cli::doctor(explicit)?,
        1 => crate::wizard::run(explicit).await?,
        _ => {}
    }
    Ok(())
}
