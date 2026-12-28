//! `tuerillm setup`: menu-driven configuration.
//!
//! Quick start asks five questions and writes a working config. The full menu covers
//! every section; each screen shows the current value and a one-line explanation, and
//! nothing is written until "Save".

use std::path::Path;

use anyhow::Result;
use dialoguer::theme::ColorfulTheme;
use dialoguer::{Confirm, Input, MultiSelect, Select};
use tllm_core::config::{self, Config, McpEntry, ModelEntry};

use crate::cfgcmd::{generate_key, mask, write_path};

struct Preset {
    label: &'static str,
    name: &'static str,
    source: &'static str,
    note: &'static str,
}

const PRESETS: &[Preset] = &[
    Preset {
        label: "Qwen 3 8B Instruct (fast universal chat/coding/tools)",
        name: "qwen3-8b",
        source: "unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL",
        note: "~5.1 GB; fits any 8 GB+ RTX GPU",
    },
    Preset {
        label: "Llama 3.3 70B Instruct (production general + tool use)",
        name: "llama3-70b",
        source: "unsloth/Llama-3.3-70B-Instruct-GGUF:Q4_K_M",
        note: "~42 GB; one 48 GB card or 2 x 24 GB",
    },
    Preset {
        label: "Gemma 4 E4B Instruct (multimodal vision + 128K ctx)",
        name: "gemma4-e4b",
        source: "unsloth/gemma-4-E4B-it-GGUF:Q8_0",
        note: "~5.0 GB + mmproj; fast single-GPU multimodal",
    },
    Preset {
        label: "DeepSeek R1 / V3 (MLA + MoE reasoning)",
        name: "deepseek-r1",
        source: "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF:Q4_K_M",
        note: "~19.8 GB; fits a single 24 GB GPU",
    },
    Preset {
        label: "Muse Glimmer 1.5 30B (dense, vision, DFlash spec, 1M ctx)",
        name: "glimmer",
        source: "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0",
        note: "~31 GB; one 48 GB card, or 2 x 24 GB",
    },
    Preset {
        label: "NemoChonk Nano 95B-A7B (hybrid Gated-Delta + DSA + MXFP4 MoE)",
        name: "nemochonk-nano",
        source: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q8_K_XL",
        note: "~58 GB; 2 x 48 GB, or 1 GPU + Strata pinned host RAM",
    },
    Preset {
        label: "Nomic Embed Text v1.5 (GGUF embeddings)",
        name: "embed",
        source: "nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0",
        note: "~0.15 GB; shares a GPU with anything",
    },
];

fn theme() -> ColorfulTheme {
    ColorfulTheme::default()
}

pub async fn run(explicit: Option<&Path>) -> Result<()> {
    let path = write_path(explicit);
    let exists = path.exists();
    let mut c = if exists { Config::load(Some(&path))?.config } else { Config::default() };
    println!("TueriLLM setup — config file: {}{}", path.display(), if exists { " (editing)" } else { " (new)" });
    println!("Arrow keys to move, Enter to choose, Esc/q to go back. Nothing is saved until you choose Save.\n");

    let mode = Select::with_theme(&theme())
        .with_prompt("How do you want to set up?")
        .items(["Quick start (recommended): 5 questions", "Full menu: every setting", "Cancel"])
        .default(if exists { 1 } else { 0 })
        .interact_opt()?;
    match mode {
        Some(0) => quick(&mut c)?,
        Some(1) => {}
        _ => return Ok(()),
    }
    menu(&mut c, &path).await
}

fn quick(c: &mut Config) -> Result<()> {
    let t = theme();
    // 1. Where it runs → host, log format, cache dir.
    let target = Select::with_theme(&t)
        .with_prompt("Where will TueriLLM run?")
        .items(["VM or bare metal (systemd)", "Docker", "Kubernetes"])
        .default(0)
        .interact()?;
    c.server.host = "0.0.0.0".into();
    match target {
        0 => {
            c.log.format = "text".into();
        }
        1 => {
            c.log.format = "json".into();
            c.hub.cache_dir = "/models".into();
        }
        _ => {
            c.log.format = "json".into();
            c.hub.cache_dir = "/models".into();
            c.server.shutdown_grace_secs = 30;
        }
    }
    // 2. Models.
    let labels: Vec<String> = PRESETS.iter().map(|p| format!("{}  — {}", p.label, p.note)).collect();
    let picked = MultiSelect::with_theme(&t)
        .with_prompt("Which models? (Space to toggle, Enter to confirm)")
        .items(&labels)
        .defaults(&[true, false, false, false, false, false, true])
        .interact()?;
    for i in picked {
        let p = &PRESETS[i];
        if !c.models.iter().any(|m| m.name == p.name) {
            c.models.push(ModelEntry { name: p.name.into(), source: p.source.into(), ..Default::default() });
        }
    }
    if !c.models.iter().any(|m| m.default) {
        if let Some(first) = c.models.iter_mut().find(|m| !m.name.contains("embed")) {
            first.default = true;
        }
    }
    // 3. Port.
    c.server.port = Input::with_theme(&t).with_prompt("API port").default(c.server.port).interact_text()?;
    // 4. API keys.
    let keys = Select::with_theme(&t)
        .with_prompt("API keys")
        .items([
            "Generate a SHA-256 hashed key now (recommended: plaintext never stored on disk)",
            "Generate a standard key now",
            "Use a key file (e.g. mounted Kubernetes Secret)",
            "No keys (zero-friction local mode or behind an auth gateway)",
        ])
        .default(if target == 2 { 2 } else { 3 })
        .interact()?;
    match keys {
        0 => {
            let k = generate_key();
            let digest = config::hash_api_key(&k);
            c.server.api_keys.push(format!("default:{digest}"));
            println!("\n  Your API key: {k}\n  (SAVE IT NOW — only `{digest}` is written to disk!)\n");
        }
        1 => {
            let k = generate_key();
            c.server.api_keys.push(format!("default:{k}"));
            println!("\n  Your API key: {k}\n  (save it now; it is stored in the config file)\n");
        }
        2 => {
            c.server.api_keys_file = Input::with_theme(&t)
                .with_prompt("Key file path")
                .default("/etc/tuerillm/keys/api-keys".to_string())
                .interact_text()?;
        }
        _ => {}
    }
    // 5. Tools.
    c.ptc.enabled = Confirm::with_theme(&t)
        .with_prompt("Allow programmatic tool calls (models write sandboxed JS that calls MCP tools)?")
        .default(true)
        .interact()?;
    Ok(())
}

async fn menu(c: &mut Config, path: &Path) -> Result<()> {
    let t = theme();
    loop {
        let problems = c.validate();
        let errs = problems.iter().filter(|p| !p.starts_with("warning")).count();
        let items = vec![
            format!("Server        {}:{}  keys: {}", c.server.host, c.server.port, key_summary(c)),
            format!(
                "Models        {}",
                if c.models.is_empty() {
                    "none".into()
                } else {
                    c.models.iter().map(|m| m.name.clone()).collect::<Vec<_>>().join(", ")
                }
            ),
            format!(
                "GPUs & speed  gpus={} parallel={} spec={} kv={}",
                c.engine.gpus, c.engine.parallel, c.engine.speculative, c.engine.kv_cache_dtype
            ),
            format!("Tools         {} MCP server(s), run_code {}", c.mcp.len(), on(c.ptc.enabled)),
            format!(
                "Limits        rpm={} concurrent/key={} max_tokens={}",
                zero_unl(c.limits.requests_per_minute),
                zero_unl(c.limits.max_concurrent_per_key),
                c.limits.max_tokens_cap
            ),
            format!(
                "Deployment    logs={} metrics={} cache={}",
                c.log.format,
                on(c.server.metrics),
                c.cache_dir().display()
            ),
            format!(
                "Review        {}",
                if errs == 0 { format!("{} warning(s)", problems.len()) } else { format!("{errs} error(s)!") }
            ),
            "Save and exit".into(),
            "Exit without saving".into(),
        ];
        let Some(choice) =
            Select::with_theme(&t).with_prompt("TueriLLM configuration").items(&items).default(0).interact_opt()?
        else {
            if confirm_discard()? {
                return Ok(());
            }
            continue;
        };
        match choice {
            0 => server_menu(c)?,
            1 => models_menu(c).await?,
            2 => engine_menu(c)?,
            3 => tools_menu(c)?,
            4 => limits_menu(c)?,
            5 => deploy_menu(c)?,
            6 => review(c)?,
            7 => {
                if errs > 0 {
                    review(c)?;
                    if !Confirm::with_theme(&t)
                        .with_prompt("There are errors. Save anyway?")
                        .default(false)
                        .interact()?
                    {
                        continue;
                    }
                }
                config::write_atomic(path, &c.to_toml_string()?)?;
                println!("saved {}", path.display());
                println!("next: `tuerillm pull` is automatic on first `tuerillm serve`; check placement with `tuerillm plan <model>`.");
                return Ok(());
            }
            _ => {
                if confirm_discard()? {
                    return Ok(());
                }
            }
        }
    }
}

fn confirm_discard() -> Result<bool> {
    Ok(Confirm::with_theme(&theme()).with_prompt("Discard changes?").default(false).interact()?)
}

fn on(b: bool) -> &'static str {
    if b {
        "on"
    } else {
        "off"
    }
}
fn zero_unl(v: u32) -> String {
    if v == 0 {
        "unlimited".into()
    } else {
        v.to_string()
    }
}
fn key_summary(c: &Config) -> String {
    match (c.server.api_keys.len(), c.server.api_keys_file.is_empty()) {
        (0, true) => "none (open)".into(),
        (n, true) => format!("{n}"),
        (n, false) => format!("{n} + file"),
    }
}

/// Edit any scalar key with its help text and type-checked input.
fn edit_key(c: &mut Config, key: &str) -> Result<()> {
    let mut doc = toml::Value::try_from(&*c)?;
    let cur = config::get_path(&doc, key).cloned().unwrap_or(toml::Value::String(String::new()));
    println!("  {}", config::key_help(key));
    let new = match &cur {
        toml::Value::Boolean(b) => {
            toml::Value::Boolean(Confirm::with_theme(&theme()).with_prompt(key).default(*b).interact()?)
        }
        other => {
            let shown = match other {
                toml::Value::String(s) => s.clone(),
                toml::Value::Array(a) => a
                    .iter()
                    .map(|v| v.as_str().map(str::to_string).unwrap_or(v.to_string()))
                    .collect::<Vec<_>>()
                    .join(","),
                v => v.to_string(),
            };
            loop {
                let raw: String = Input::with_theme(&theme())
                    .with_prompt(key)
                    .default(shown.clone())
                    .allow_empty(true)
                    .interact_text()?;
                match config::coerce(&raw, other) {
                    Ok(v) => break v,
                    Err(e) => println!("  {e}"),
                }
            }
        }
    };
    config::set_path(&mut doc, key, new)?;
    match doc.try_into::<Config>() {
        Ok(n) => *c = n,
        Err(e) => println!("  not applied: {e}"),
    }
    Ok(())
}

fn section_menu(c: &mut Config, title: &str, keys: &[&str]) -> Result<()> {
    loop {
        let doc = toml::Value::try_from(&*c)?;
        let mut items: Vec<String> = keys
            .iter()
            .map(|k| {
                let v = config::get_path(&doc, k).map(|v| v.to_string()).unwrap_or_default();
                let v = if k.contains("api_keys") && !k.ends_with("file") {
                    format!("{} key(s)", c.server.api_keys.len())
                } else if k.ends_with("token") && v.len() > 2 {
                    "\"****\"".into()
                } else {
                    v
                };
                format!("{:<28} {}", k.split_once('.').map(|x| x.1).unwrap_or(k), v)
            })
            .collect();
        items.push("← Back".into());
        let Some(i) = Select::with_theme(&theme()).with_prompt(title).items(&items).default(0).interact_opt()? else {
            return Ok(());
        };
        if i == keys.len() {
            return Ok(());
        }
        edit_key(c, keys[i])?;
    }
}

fn server_menu(c: &mut Config) -> Result<()> {
    loop {
        let items = ["Address, port and timeouts", "API keys", "CORS origins", "← Back"];
        let Some(i) = Select::with_theme(&theme()).with_prompt("Server").items(items).default(0).interact_opt()? else {
            return Ok(());
        };
        match i {
            0 => section_menu(
                c,
                "Server",
                &[
                    "server.host",
                    "server.port",
                    "server.tls_cert",
                    "server.tls_key",
                    "server.request_timeout_secs",
                    "server.max_request_mb",
                    "server.shutdown_grace_secs",
                    "server.default_model",
                ],
            )?,
            1 => keys_menu(c)?,
            2 => edit_key(c, "server.cors_origins")?,
            _ => return Ok(()),
        }
    }
}

fn keys_menu(c: &mut Config) -> Result<()> {
    loop {
        let mut items: Vec<String> = c
            .server
            .api_keys
            .iter()
            .map(|k| match k.split_once(':') {
                Some((n, v)) => format!("remove {n:<16} {}", mask(v)),
                None => format!("remove {:<16} {}", "(unnamed)", mask(k)),
            })
            .collect();
        items.push("+ Generate a new key".into());
        items.push(format!(
            "Key file: {}",
            if c.server.api_keys_file.is_empty() { "(none)" } else { &c.server.api_keys_file }
        ));
        items.push("← Back".into());
        let n = c.server.api_keys.len();
        let Some(i) = Select::with_theme(&theme())
            .with_prompt("API keys (none = open server)")
            .items(&items)
            .default(n)
            .interact_opt()?
        else {
            return Ok(());
        };
        if i < n {
            if Confirm::with_theme(&theme()).with_prompt("Remove this key?").default(false).interact()? {
                c.server.api_keys.remove(i);
            }
        } else if i == n {
            let name: String = Input::with_theme(&theme())
                .with_prompt("Name for this key (shows in logs and metrics)")
                .default("default".to_string())
                .interact_text()?;
            let k = generate_key();
            c.server.api_keys.push(format!("{}:{k}", name.replace([':', ' '], "-")));
            println!("\n  New API key: {k}\n  (save it now)\n");
        } else if i == n + 1 {
            edit_key(c, "server.api_keys_file")?;
        } else {
            return Ok(());
        }
    }
}

async fn models_menu(c: &mut Config) -> Result<()> {
    loop {
        let mut items: Vec<String> = c
            .models
            .iter()
            .map(|m| format!("{}{}  {}", m.name, if m.default { " (default)" } else { "" }, m.source))
            .collect();
        items.push("+ Add a recommended model".into());
        items.push("+ Add from Hugging Face (pick a quantization)".into());
        items.push("+ Add a local .gguf file".into());
        items.push("← Back".into());
        let n = c.models.len();
        let Some(i) = Select::with_theme(&theme()).with_prompt("Models").items(&items).default(n).interact_opt()?
        else {
            return Ok(());
        };
        if i < n {
            model_detail(c, i)?;
        } else if i == n {
            let labels: Vec<String> = PRESETS.iter().map(|p| format!("{}  — {}", p.label, p.note)).collect();
            if let Some(p) = Select::with_theme(&theme()).items(&labels).default(0).interact_opt()? {
                let p = &PRESETS[p];
                add_model(c, p.name, p.source);
            }
        } else if i == n + 1 {
            add_from_hub(c).await?;
        } else if i == n + 2 {
            let path: String = Input::with_theme(&theme())
                .with_prompt("Path to .gguf (first shard for split files)")
                .interact_text()?;
            if !Path::new(&path).exists() {
                println!("  warning: {path} does not exist on this machine (fine if it exists where the server runs)");
            }
            let name: String = Input::with_theme(&theme()).with_prompt("Name clients will use").interact_text()?;
            add_model(c, &name, &path);
        } else {
            return Ok(());
        }
    }
}

fn add_model(c: &mut Config, name: &str, source: &str) {
    if c.models.iter().any(|m| m.name == name) {
        println!("  a model named {name} already exists");
        return;
    }
    let first_chat = !name.contains("embed") && !c.models.iter().any(|m| m.default);
    c.models.push(ModelEntry { name: name.into(), source: source.into(), default: first_chat, ..Default::default() });
}

async fn add_from_hub(c: &mut Config) -> Result<()> {
    let repo: String = Input::with_theme(&theme()).with_prompt("Repository (owner/repo)").interact_text()?;
    let hub = crate::commands::hub(c, true)?;
    let r = match tllm_hub::ModelRef::parse(&repo) {
        Ok(r) => r,
        Err(e) => {
            println!("  {e}");
            return Ok(());
        }
    };
    println!("  looking up {repo} …");
    let res = match hub.resolve(&r).await {
        Ok(x) => x,
        Err(e) => {
            println!("  {e}");
            return Ok(());
        }
    };
    let mut variants = res.variants.clone();
    variants.sort_by_key(|v| std::cmp::Reverse(tllm_hub::quant_bits(v)));
    let labels: Vec<String> = variants
        .iter()
        .map(|v| {
            format!(
                "{v}{}{}",
                if *v == res.quant { "  (recommended)" } else { "" },
                if tllm_hub::is_low_bit(v) { "  low-bit: lower quality" } else { "" }
            )
        })
        .collect();
    let def = variants.iter().position(|v| *v == res.quant).unwrap_or(0);
    let Some(i) =
        Select::with_theme(&theme()).with_prompt("Quantization").items(&labels).default(def).interact_opt()?
    else {
        return Ok(());
    };
    if tllm_hub::is_low_bit(&variants[i]) && !c.engine.allow_low_bit {
        if Confirm::with_theme(&theme())
            .with_prompt("This needs engine.allow_low_bit = true. Enable it?")
            .default(false)
            .interact()?
        {
            c.engine.allow_low_bit = true;
        } else {
            return Ok(());
        }
    }
    let default_name = r.repo.rsplit('/').next().unwrap_or("model").to_lowercase().replace("-gguf", "");
    let name: String =
        Input::with_theme(&theme()).with_prompt("Name clients will use").default(default_name).interact_text()?;
    add_model(c, &name, &format!("{}:{}", r.repo, variants[i]));
    Ok(())
}

fn model_detail(c: &mut Config, i: usize) -> Result<()> {
    loop {
        let m = &c.models[i];
        let items = vec![
            format!("Name          {}", m.name),
            format!("Source        {}", m.source),
            format!("Context       {}", if m.context == 0 { "engine default".into() } else { m.context.to_string() }),
            format!("GPUs          {}", if m.gpus.is_empty() { "engine default".into() } else { m.gpus.clone() }),
            format!(
                "Layout        {}",
                if m.parallel.is_empty() { "engine default".into() } else { m.parallel.clone() }
            ),
            format!("Vision        {}", on(m.vision)),
            format!("Default       {}", on(m.default)),
            "Remove this model".into(),
            "← Back".into(),
        ];
        let Some(k) =
            Select::with_theme(&theme()).with_prompt(&c.models[i].name).items(&items).default(0).interact_opt()?
        else {
            return Ok(());
        };
        let t = theme();
        let m = &mut c.models[i];
        match k {
            0 => m.name = Input::with_theme(&t).with_prompt("Name").default(m.name.clone()).interact_text()?,
            1 => m.source = Input::with_theme(&t).with_prompt("Source").default(m.source.clone()).interact_text()?,
            2 => {
                m.context = Input::with_theme(&t)
                    .with_prompt("Context tokens (0 = default)")
                    .default(m.context)
                    .interact_text()?
            }
            3 => {
                m.gpus = Input::with_theme(&t)
                    .with_prompt("GPUs (\"0,1\", empty = default)")
                    .default(m.gpus.clone())
                    .allow_empty(true)
                    .interact_text()?
            }
            4 => {
                let opts = ["", "auto", "dp", "tp", "ep", "pp"];
                if let Some(s) = Select::with_theme(&t)
                    .items([
                        "engine default",
                        "auto",
                        "dp: replicas",
                        "tp: tensor parallel",
                        "ep: expert parallel",
                        "pp: pipeline",
                    ])
                    .default(0)
                    .interact_opt()?
                {
                    m.parallel = opts[s].into();
                }
            }
            5 => m.vision = !m.vision,
            6 => {
                let now = !m.default;
                for x in c.models.iter_mut() {
                    x.default = false;
                }
                c.models[i].default = now;
            }
            7 => {
                if Confirm::with_theme(&t).with_prompt("Remove?").default(false).interact()? {
                    c.models.remove(i);
                    return Ok(());
                }
            }
            _ => return Ok(()),
        }
    }
}

fn engine_menu(c: &mut Config) -> Result<()> {
    if let Ok(g) = tllm_cuda::discover() {
        if g.is_empty() {
            println!("  (no NVIDIA GPU visible on this machine; settings still apply where the server runs)");
        }
        for x in g {
            println!("  GPU {}: {} {} {:.0} GiB", x.ordinal, x.name, x.cc, x.total_bytes as f64 / (1u64 << 30) as f64);
        }
    }
    section_menu(
        c,
        "GPUs & speed",
        &[
            "engine.gpus",
            "engine.gpu_memory_fraction",
            "engine.parallel",
            "engine.speculative",
            "engine.spec_tokens",
            "engine.kv_cache_dtype",
            "engine.default_context",
            "engine.max_seqs",
            "engine.max_batch_tokens",
            "engine.chunked_prefill_size",
            "engine.enable_mixed_chunk",
            "engine.long_prefill_token_threshold",
            "engine.schedule_policy",
            "engine.async_scheduling",
            "engine.spec_max_batch",
            "engine.spec_in_step",
            "engine.prefix_cache",
            "engine.cuda_graphs",
            "engine.cuda_graph_max_bs",
            "engine.cuda_graph_batch_sizes",
            "engine.expert_offload",
            "engine.host_memory_gb",
            "engine.kv_block_size",
            "engine.quant_policy",
            "engine.isq",
            "engine.allow_low_bit",
        ],
    )
}

fn tools_menu(c: &mut Config) -> Result<()> {
    loop {
        let mut items: Vec<String> = c
            .mcp
            .iter()
            .map(|m| {
                let key_badge =
                    if !m.api_key.is_empty() || m.headers.keys().any(|k| k.eq_ignore_ascii_case("authorization")) {
                        " [key set]"
                    } else {
                        ""
                    };
                format!(
                    "{} [{}] {}{}",
                    m.name,
                    m.kind,
                    if m.kind == "http" { m.url.clone() } else { format!("{} {}", m.command, m.args.join(" ")) },
                    key_badge
                )
            })
            .collect();
        items.push("+ Add MCP server (stdio command)".into());
        items.push("+ Add MCP server (HTTP URL)".into());
        items.push(format!("Programmatic tool calls (run_code): {}", on(c.ptc.enabled)));
        items.push("Sandbox limits".into());
        items.push("← Back".into());
        let n = c.mcp.len();
        let Some(i) = Select::with_theme(&theme()).with_prompt("Tools").items(&items).default(n).interact_opt()? else {
            return Ok(());
        };
        let t = theme();
        if i < n {
            if c.mcp[i].kind == "http" {
                let opts =
                    [if c.mcp[i].enabled { "Disable" } else { "Enable" }, "Set / clear API key", "Remove", "← Back"];
                match Select::with_theme(&t).items(opts).default(3).interact_opt()? {
                    Some(0) => c.mcp[i].enabled = !c.mcp[i].enabled,
                    Some(1) => {
                        let key: String = Input::with_theme(&t)
                            .with_prompt("API key (Bearer token or env:VAR_NAME; empty to clear)")
                            .allow_empty(true)
                            .interact_text()?;
                        c.mcp[i].api_key = key.trim().to_string();
                    }
                    Some(2) => {
                        c.mcp.remove(i);
                    }
                    _ => {}
                }
            } else {
                let opts = [if c.mcp[i].enabled { "Disable" } else { "Enable" }, "Remove", "← Back"];
                match Select::with_theme(&t).items(opts).default(2).interact_opt()? {
                    Some(0) => c.mcp[i].enabled = !c.mcp[i].enabled,
                    Some(1) => {
                        c.mcp.remove(i);
                    }
                    _ => {}
                }
            }
        } else if i == n {
            let name: String =
                Input::with_theme(&t).with_prompt("Name (tools appear as name__tool)").interact_text()?;
            let line: String = Input::with_theme(&t).with_prompt("Command and arguments").interact_text()?;
            let mut parts = line.split_whitespace().map(str::to_string);
            let command = parts.next().unwrap_or_default();
            c.mcp.push(McpEntry {
                name,
                kind: "stdio".into(),
                command,
                args: parts.collect(),
                enabled: true,
                ..Default::default()
            });
        } else if i == n + 1 {
            let name: String = Input::with_theme(&t).with_prompt("Name").interact_text()?;
            let url: String = Input::with_theme(&t).with_prompt("URL (Streamable HTTP endpoint)").interact_text()?;
            let key: String = Input::with_theme(&t)
                .with_prompt("API key (sent as Bearer token, supports env:VAR_NAME; empty for none)")
                .allow_empty(true)
                .interact_text()?;
            let e = McpEntry {
                name,
                kind: "http".into(),
                url,
                api_key: key.trim().to_string(),
                enabled: true,
                ..Default::default()
            };
            c.mcp.push(e);
        } else if i == n + 2 {
            c.ptc.enabled = !c.ptc.enabled;
        } else if i == n + 3 {
            section_menu(c, "Sandbox limits", &["ptc.timeout_ms", "ptc.max_tool_calls", "ptc.max_output_kb"])?;
        } else {
            return Ok(());
        }
    }
}

fn limits_menu(c: &mut Config) -> Result<()> {
    section_menu(
        c,
        "Limits & Quotas",
        &[
            "limits.requests_per_minute",
            "limits.tokens_per_minute",
            "limits.daily_token_budget",
            "limits.max_concurrent_per_key",
            "limits.max_tokens_cap",
            "limits.max_queue",
        ],
    )
}

fn deploy_menu(c: &mut Config) -> Result<()> {
    section_menu(
        c,
        "Deployment",
        &[
            "log.format",
            "log.level",
            "server.metrics",
            "server.admin_port",
            "hub.cache_dir",
            "hub.endpoint",
            "hub.token_file",
            "hub.offline",
            "hub.concurrency",
        ],
    )
}

fn review(c: &Config) -> Result<()> {
    let p = c.validate();
    if p.is_empty() {
        println!("\n  No problems found.\n");
    } else {
        println!();
        for x in p {
            println!("  {x}");
        }
        println!();
    }
    Ok(())
}
