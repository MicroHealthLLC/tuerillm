//! `tuerillm config …`: scriptable configuration.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use tllm_core::config::{self, Config};

#[derive(Subcommand)]
pub enum ConfigCmd {
    /// Print which config file is used (and the search order)
    Path,
    /// Print the effective configuration (file + environment) as TOML
    Show {
        /// Include secrets (API keys, tokens) instead of masking them
        #[arg(long)]
        reveal: bool,
    },
    /// List every key with its current value and where it came from
    List,
    /// List every key with its description and environment variable
    Keys,
    /// Print one value, e.g. `tuerillm config get server.port`
    Get { key: String },
    /// Set one value in the config file, e.g. `tuerillm config set engine.max_seqs 128`
    Set { key: String, value: String },
    /// Remove a value from the config file (falls back to the default)
    Unset { key: String },
    /// Check the configuration for mistakes
    Validate,
    /// Open the config file in $EDITOR, then validate it
    Edit,
    /// Write a fully commented starter config
    Init {
        /// Overwrite an existing file
        #[arg(long)]
        force: bool,
    },
    /// Manage served models
    #[command(subcommand)]
    Model(ModelCmd),
    /// Manage MCP tool servers
    #[command(subcommand)]
    Mcp(McpCmd),
    /// Manage API keys
    #[command(subcommand)]
    Key(KeyCmd),
}

#[derive(Subcommand)]
pub enum ModelCmd {
    /// List configured models
    List,
    /// Add a model: `tuerillm config model add glimmer unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0`
    Add {
        name: String,
        source: String,
        #[arg(long)]
        default: bool,
        /// Context length (0 = engine default)
        #[arg(long, default_value_t = 0)]
        context: u32,
        /// GPUs for this model ("0,1")
        #[arg(long, default_value = "")]
        gpus: String,
        /// Load the vision projector too
        #[arg(long)]
        vision: bool,
    },
    /// Remove a model by name
    Rm { name: String },
}

#[derive(Subcommand)]
pub enum McpCmd {
    /// List MCP servers
    List,
    /// Add a stdio MCP server: `tuerillm config mcp add-stdio fs mcp-server-filesystem /data`
    AddStdio { name: String, command: String, args: Vec<String> },
    /// Add a Streamable HTTP MCP server
    AddHttp {
        name: String,
        url: String,
        /// Optional API key sent as `Authorization: Bearer <key>` (supports `env:VAR_NAME`)
        #[arg(long = "api-key")]
        api_key: Option<String>,
        /// Header as Name=Value (repeatable), e.g. X-Custom=val
        #[arg(long = "header")]
        headers: Vec<String>,
    },
    /// Set or clear the API key on an existing HTTP MCP server (empty string clears it)
    SetKey {
        name: String,
        /// API key (Bearer token or `env:VAR_NAME`; pass `""` to clear)
        api_key: String,
    },
    /// Remove an MCP server
    Rm { name: String },
}

#[derive(Subcommand)]
pub enum KeyCmd {
    /// List key names (keys are masked)
    List,
    /// Generate a new random key, store it, and print it once
    Generate {
        /// Tenant name used in logs, limits and metrics
        #[arg(long, default_value = "default")]
        name: String,
        /// Store only `sha256:<hex>` in the config file instead of the raw secret
        #[arg(long)]
        hash: bool,
    },
    /// Add a key you already have
    Add { name: String, key: String },
    /// Remove a key by name
    Rm { name: String },
}

pub fn write_path(explicit: Option<&Path>) -> PathBuf {
    explicit.map(Path::to_path_buf).unwrap_or_else(config::default_write_path)
}

pub fn mask(s: &str) -> String {
    if s.len() <= 8 {
        "****".into()
    } else {
        format!("{}…{}", &s[..4], &s[s.len() - 2..])
    }
}

pub fn generate_key() -> String {
    let mut b = [0u8; 24];
    let ok = std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b)).is_ok();
    if !ok {
        let a = uuid::Uuid::new_v4();
        let c = uuid::Uuid::new_v4();
        b[..16].copy_from_slice(a.as_bytes());
        b[16..].copy_from_slice(&c.as_bytes()[..8]);
    }
    format!("tllm-{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>())
}

fn masked_config(c: &Config) -> Config {
    let mut c = c.clone();
    c.server.api_keys = c
        .server
        .api_keys
        .iter()
        .map(|k| match k.split_once(':') {
            Some((n, v)) => format!("{n}:{}", mask(v)),
            None => mask(k),
        })
        .collect();
    if !c.server.mcp_api_key.is_empty() {
        c.server.mcp_api_key = mask(&c.server.mcp_api_key);
    }
    if !c.server.jwt_secret.is_empty() {
        c.server.jwt_secret = mask(&c.server.jwt_secret);
    }
    if !c.hub.token.is_empty() {
        c.hub.token = mask(&c.hub.token);
    }
    for m in &mut c.mcp {
        if !m.api_key.is_empty() {
            m.api_key = mask(&m.api_key);
        }
        for v in m.headers.values_mut() {
            *v = mask(v);
        }
        for v in m.env.values_mut() {
            *v = mask(v);
        }
    }
    c
}

pub fn run(explicit: Option<&Path>, cmd: ConfigCmd) -> Result<()> {
    match cmd {
        ConfigCmd::Path => {
            let loaded = Config::load(explicit)?;
            match &loaded.file {
                Some(f) if f.exists() => println!("{}", f.display()),
                _ => println!(
                    "(no config file; defaults + environment)  `tuerillm setup` writes {}",
                    write_path(explicit).display()
                ),
            }
            println!("\nsearch order: $TLLM_CONFIG, then");
            for p in config::search_paths() {
                println!("  {}{}", p.display(), if p.exists() { "  (exists)" } else { "" });
            }
        }
        ConfigCmd::Show { reveal } => {
            let c = Config::load(explicit)?.config;
            let c = if reveal { c } else { masked_config(&c) };
            print!("{}", c.to_toml_string()?);
        }
        ConfigCmd::List => {
            let loaded = Config::load(explicit)?;
            let file_doc = loaded.file.as_deref().filter(|f| f.exists()).map(config::read_doc).transpose()?;
            let doc = toml::Value::try_from(masked_config(&loaded.config))?;
            println!("{:<34} {:<28} SOURCE", "KEY", "VALUE");
            for (k, _) in config::leaf_keys() {
                let v = config::get_path(&doc, &k).map(|v| v.to_string()).unwrap_or_default();
                let src = if loaded.env_overrides.iter().any(|(_, p)| p == &k) {
                    format!("env {}", config::env_name(&k))
                } else if file_doc.as_ref().and_then(|d| config::get_path(d, &k)).is_some() {
                    "file".into()
                } else {
                    "default".into()
                };
                println!("{k:<34} {:<28} {src}", truncate(&v, 28));
            }
            println!("\nmodels: {}   mcp servers: {}", loaded.config.models.len(), loaded.config.mcp.len());
        }
        ConfigCmd::Keys => {
            for (k, v) in config::leaf_keys() {
                println!("{k}\n    {}\n    env {}   default {}\n", config::key_help(&k), config::env_name(&k), v);
            }
            println!(
                "[[models]] and [[mcp]] lists: see `tuerillm config model --help` and `tuerillm config mcp --help`."
            );
        }
        ConfigCmd::Get { key } => {
            let c = Config::load(explicit)?.config;
            let doc = toml::Value::try_from(&c)?;
            let v = config::get_path(&doc, &key)
                .with_context(|| format!("unknown key {key:?} (see `tuerillm config keys`)"))?;
            match v {
                toml::Value::String(s) => println!("{s}"),
                other => println!("{other}"),
            }
        }
        ConfigCmd::Set { key, value } => {
            let p = write_path(explicit);
            let before = std::fs::read_to_string(&p).ok();
            config::file_set(&p, &key, &value)?;
            let errors: Vec<String> = Config::load(Some(&p))?
                .config
                .validate()
                .into_iter()
                .filter(|e| !e.starts_with("warning") && e.contains(key.as_str()))
                .collect();
            if !errors.is_empty() {
                match before {
                    Some(b) => config::write_atomic(&p, &b)?,
                    None => std::fs::remove_file(&p)?,
                }
                bail!("{} (not saved)", errors.join("; "));
            }
            println!("{key} = {value}   ({})", p.display());
            warn_problems(&p);
        }
        ConfigCmd::Unset { key } => {
            let p = write_path(explicit);
            if config::file_unset(&p, &key)? {
                println!("removed {key} from {}", p.display());
            } else {
                println!("{key} was not set in {}", p.display());
            }
        }
        ConfigCmd::Validate => {
            let loaded = Config::load(explicit)?;
            let problems = loaded.config.validate();
            if let Err(e) = loaded.config.api_keys() {
                println!("error: {e:#}");
            }
            if problems.is_empty() {
                println!(
                    "configuration OK ({})",
                    loaded.file.map(|f| f.display().to_string()).unwrap_or("defaults".into())
                );
            } else {
                for p in &problems {
                    println!("{p}");
                }
                if problems.iter().any(|p| !p.starts_with("warning")) {
                    bail!("configuration has errors");
                }
            }
        }
        ConfigCmd::Edit => {
            let p = write_path(explicit);
            if !p.exists() {
                config::write_atomic(&p, &starter_config())?;
            }
            let editor = std::env::var("VISUAL").or_else(|_| std::env::var("EDITOR")).unwrap_or_else(|_| "vi".into());
            let status =
                std::process::Command::new(&editor).arg(&p).status().with_context(|| format!("running {editor}"))?;
            if !status.success() {
                bail!("{editor} exited with {status}");
            }
            warn_problems(&p);
        }
        ConfigCmd::Init { force } => {
            let p = write_path(explicit);
            if p.exists() && !force {
                bail!("{} already exists (use --force to overwrite, or `tuerillm setup` to edit it)", p.display());
            }
            config::write_atomic(&p, &starter_config())?;
            println!("wrote {}", p.display());
        }
        ConfigCmd::Model(m) => model_cmd(&write_path(explicit), m)?,
        ConfigCmd::Mcp(m) => mcp_cmd(&write_path(explicit), m)?,
        ConfigCmd::Key(k) => key_cmd(&write_path(explicit), k)?,
    }
    Ok(())
}

fn warn_problems(p: &Path) {
    if let Ok(l) = Config::load(Some(p)) {
        for problem in l.config.validate() {
            eprintln!("{problem}");
        }
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}

fn array_mut<'a>(doc: &'a mut toml::Value, key: &str) -> Result<&'a mut Vec<toml::Value>> {
    let t = doc.as_table_mut().context("config root is not a table")?;
    t.entry(key)
        .or_insert_with(|| toml::Value::Array(vec![]))
        .as_array_mut()
        .with_context(|| format!("{key} is not a list"))
}

fn model_cmd(p: &Path, cmd: ModelCmd) -> Result<()> {
    let mut doc = config::read_doc(p)?;
    match cmd {
        ModelCmd::List => {
            let c = Config::load(Some(p))?.config;
            if c.models.is_empty() {
                println!("no models configured (add one: tuerillm config model add NAME SOURCE)");
            }
            for m in c.models {
                println!(
                    "{}{}  {}{}",
                    m.name,
                    if m.default { " (default)" } else { "" },
                    m.source,
                    if m.gpus.is_empty() { String::new() } else { format!("  gpus={}", m.gpus) }
                );
            }
            return Ok(());
        }
        ModelCmd::Add { name, source, default, context, gpus, vision } => {
            let arr = array_mut(&mut doc, "models")?;
            if arr.iter().any(|m| m.get("name").and_then(|v| v.as_str()) == Some(&name)) {
                bail!("a model named {name:?} already exists (remove it first)");
            }
            if default {
                for m in arr.iter_mut() {
                    if let Some(t) = m.as_table_mut() {
                        t.remove("default");
                    }
                }
            }
            let mut t = toml::Table::new();
            t.insert("name".into(), name.clone().into());
            t.insert("source".into(), source.into());
            if default {
                t.insert("default".into(), true.into());
            }
            if context > 0 {
                t.insert("context".into(), (context as i64).into());
            }
            if !gpus.is_empty() {
                t.insert("gpus".into(), gpus.into());
            }
            if vision {
                t.insert("vision".into(), true.into());
            }
            arr.push(toml::Value::Table(t));
            println!("added model {name}");
        }
        ModelCmd::Rm { name } => {
            let arr = array_mut(&mut doc, "models")?;
            let before = arr.len();
            arr.retain(|m| m.get("name").and_then(|v| v.as_str()) != Some(&name));
            if arr.len() == before {
                bail!("no model named {name:?}");
            }
            println!("removed model {name}");
        }
    }
    config::write_checked(p, &doc)
}

fn mcp_cmd(p: &Path, cmd: McpCmd) -> Result<()> {
    let mut doc = config::read_doc(p)?;
    match cmd {
        McpCmd::List => {
            for m in Config::load(Some(p))?.config.mcp {
                let target = if m.kind == "http" { m.url } else { format!("{} {}", m.command, m.args.join(" ")) };
                let key_tag = if !m.api_key.is_empty() {
                    format!("  [api_key={}]", mask(&m.api_key))
                } else if m.headers.keys().any(|k| k.eq_ignore_ascii_case("authorization")) {
                    "  [auth header]".to_string()
                } else {
                    String::new()
                };
                println!(
                    "{}  [{}]{}  {}{}",
                    m.name,
                    m.kind,
                    if m.enabled { "" } else { " (disabled)" },
                    target,
                    key_tag
                );
            }
            return Ok(());
        }
        McpCmd::AddStdio { name, command, args } => {
            let mut t = toml::Table::new();
            t.insert("name".into(), name.clone().into());
            t.insert("type".into(), "stdio".into());
            t.insert("command".into(), command.into());
            t.insert("args".into(), toml::Value::Array(args.into_iter().map(Into::into).collect()));
            push_unique(&mut doc, "mcp", &name, t)?;
            println!("added MCP server {name}");
        }
        McpCmd::AddHttp { name, url, api_key, headers } => {
            let mut t = toml::Table::new();
            t.insert("name".into(), name.clone().into());
            t.insert("type".into(), "http".into());
            t.insert("url".into(), url.into());
            if let Some(k) = api_key.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                t.insert("api_key".into(), k.into());
            }
            let mut h = toml::Table::new();
            for kv in headers {
                let (k, v) = kv.split_once('=').context("headers must be Name=Value")?;
                h.insert(k.trim().into(), v.trim().into());
            }
            if !h.is_empty() {
                t.insert("headers".into(), toml::Value::Table(h));
            }
            push_unique(&mut doc, "mcp", &name, t)?;
            println!("added MCP server {name}");
        }
        McpCmd::SetKey { name, api_key } => {
            let arr = array_mut(&mut doc, "mcp")?;
            let entry = arr
                .iter_mut()
                .find(|m| m.get("name").and_then(|v| v.as_str()) == Some(&name))
                .and_then(|v| v.as_table_mut())
                .with_context(|| format!("no MCP server named {name:?}"))?;
            let trimmed = api_key.trim();
            if trimmed.is_empty() {
                entry.remove("api_key");
                println!("cleared API key on MCP server {name}");
            } else {
                entry.insert("api_key".into(), trimmed.into());
                println!("updated API key on MCP server {name}");
            }
        }
        McpCmd::Rm { name } => {
            let arr = array_mut(&mut doc, "mcp")?;
            let before = arr.len();
            arr.retain(|m| m.get("name").and_then(|v| v.as_str()) != Some(&name));
            if arr.len() == before {
                bail!("no MCP server named {name:?}");
            }
            println!("removed MCP server {name}");
        }
    }
    config::write_checked(p, &doc)
}

fn push_unique(doc: &mut toml::Value, key: &str, name: &str, t: toml::Table) -> Result<()> {
    let arr = array_mut(doc, key)?;
    if arr.iter().any(|m| m.get("name").and_then(|v| v.as_str()) == Some(name)) {
        bail!("{name:?} already exists");
    }
    arr.push(toml::Value::Table(t));
    Ok(())
}

fn key_cmd(p: &Path, cmd: KeyCmd) -> Result<()> {
    let mut c = Config::load(Some(p))?.config;
    let mut doc = config::read_doc(p)?;
    let keys = &mut c.server.api_keys;
    match cmd {
        KeyCmd::List => {
            if keys.is_empty() && c.server.api_keys_file.is_empty() {
                println!("no API keys: the server accepts any request (fine on localhost or behind a gateway)");
            }
            for k in keys.iter() {
                match k.split_once(':') {
                    Some((n, v)) => println!("{n:<20} {}", mask(v)),
                    None => println!("{:<20} {}", "(unnamed)", mask(k)),
                }
            }
            if !c.server.api_keys_file.is_empty() {
                println!("plus keys from {}", c.server.api_keys_file);
            }
            return Ok(());
        }
        KeyCmd::Generate { name, hash } => {
            check_name(&name, keys)?;
            let k = generate_key();
            if hash {
                let digest = config::hash_api_key(&k);
                keys.push(format!("{name}:{digest}"));
                println!("{k}\n(save it now — only {digest} is stored in the config file!)");
            } else {
                keys.push(format!("{name}:{k}"));
                println!("{k}\n(store it now; `config key list` only shows it masked)");
            }
        }
        KeyCmd::Add { name, key } => {
            check_name(&name, keys)?;
            keys.push(format!("{name}:{key}"));
            println!("added key {name}");
        }
        KeyCmd::Rm { name } => {
            let before = keys.len();
            keys.retain(|k| k.split_once(':').map(|x| x.0) != Some(name.as_str()));
            if keys.len() == before {
                bail!("no key named {name:?}");
            }
            println!("removed key {name}");
        }
    }
    config::set_path(&mut doc, "server.api_keys", toml::Value::Array(keys.iter().cloned().map(Into::into).collect()))?;
    config::write_checked(p, &doc)
}

fn check_name(name: &str, keys: &[String]) -> Result<()> {
    if name.is_empty() || name.contains(':') || name.contains(char::is_whitespace) {
        bail!("key names can't be empty or contain ':' or spaces");
    }
    if keys.iter().any(|k| k.split_once(':').map(|x| x.0) == Some(name)) {
        bail!("a key named {name:?} exists (remove it first to rotate)");
    }
    Ok(())
}

/// Starter config: every key with its help text as a comment.
pub fn starter_config() -> String {
    let mut out = String::from("# TueriLLM configuration. Every key can also be set as an environment variable:\n# server.port -> TLLM_SERVER_PORT. `tuerillm config keys` lists them all.\n");
    let mut section = String::new();
    for (k, v) in config::leaf_keys() {
        let (sec, key) = k.split_once('.').unwrap_or(("", &k));
        if sec != section {
            out.push_str(&format!("\n[{sec}]\n"));
            section = sec.to_string();
        }
        out.push_str(&format!("# {}\n{key} = {v}\n", config::key_help(&k)));
    }
    out.push_str(
        "\n# Models. source = Hugging Face GGUF ref or local path.\n\
         # [[models]]\n# name = \"glimmer\"\n# source = \"unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0\"\n# default = true\n\
         #\n# [[models]]\n# name = \"nemochonk-nano\"\n# source = \"unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q8_K_XL\"\n\
         #\n# [[models]]\n# name = \"embed\"\n# source = \"AtomicChat/Mistral-Multimodal-Embed-1B-GGUF:Q8_0\"\n\
         \n# MCP tool servers, offered to models when a request includes {\"type\":\"mcp\",\"server_label\":\"fs\"}.\n\
         # [[mcp]]\n# name = \"fs\"\n# type = \"stdio\"\n# command = \"mcp-server-filesystem\"\n# args = [\"/data\"]\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_parses_and_validates() {
        let c = Config::from_toml_str(&starter_config()).unwrap();
        assert_eq!(c, Config::default());
    }

    #[test]
    fn model_and_key_commands() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-cli-{}", std::process::id()));
        let p = dir.join("c.toml");
        model_cmd(
            &p,
            ModelCmd::Add {
                name: "g".into(),
                source: "a/b:Q8_0".into(),
                default: true,
                context: 0,
                gpus: "".into(),
                vision: false,
            },
        )
        .unwrap();
        assert!(model_cmd(
            &p,
            ModelCmd::Add {
                name: "g".into(),
                source: "x".into(),
                default: false,
                context: 0,
                gpus: "".into(),
                vision: false
            }
        )
        .is_err());
        key_cmd(&p, KeyCmd::Generate { name: "ops".into(), hash: false }).unwrap();
        key_cmd(&p, KeyCmd::Generate { name: "hashed-ops".into(), hash: true }).unwrap();
        mcp_cmd(&p, McpCmd::AddStdio { name: "fs".into(), command: "mcp-fs".into(), args: vec!["/d".into()] }).unwrap();
        mcp_cmd(
            &p,
            McpCmd::AddHttp {
                name: "web".into(),
                url: "https://mcp.example/rpc".into(),
                api_key: Some("sk-ext-1".into()),
                headers: vec![],
            },
        )
        .unwrap();
        mcp_cmd(&p, McpCmd::SetKey { name: "web".into(), api_key: "sk-ext-2".into() }).unwrap();
        let c = Config::load(Some(&p)).unwrap().config;
        assert_eq!(c.models[0].name, "g");
        assert!(c.models[0].default);
        assert!(c.server.api_keys[0].starts_with("ops:tllm-"));
        assert!(c.server.api_keys[1].starts_with("hashed-ops:sha256:"));
        assert_eq!(c.mcp[0].command, "mcp-fs");
        assert_eq!(c.mcp[1].api_key, "sk-ext-2");
        assert_ne!(masked_config(&c).mcp[1].api_key, "sk-ext-2");
        key_cmd(&p, KeyCmd::Rm { name: "ops".into() }).unwrap();
        key_cmd(&p, KeyCmd::Rm { name: "hashed-ops".into() }).unwrap();
        model_cmd(&p, ModelCmd::Rm { name: "g".into() }).unwrap();
        assert!(Config::load(Some(&p)).unwrap().config.models.is_empty());
        std::fs::remove_dir_all(dir).ok();
    }
}
