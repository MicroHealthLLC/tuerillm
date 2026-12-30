//! THE SLASH COMMANDS the screen answers — typed in the input (`/doctor`) or
//! chosen from a menu. Each is one of three kinds:
//! - [`Run::Builtin`]: handled by the screen itself (chat settings, the server).
//! - [`Run::Cli`]: a `tuerillm …` subcommand run as a child process; its output
//!   (colors kept) streams into the transcript.
//! - [`Run::Guided`]: an interactive menu flow from the classic Control Center;
//!   the screen steps aside while it runs and comes back after.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Run {
    Builtin,
    /// The subcommand's leading words; what the user typed after the command is appended.
    Cli(&'static [&'static str]),
    Guided,
}

#[derive(Debug, Clone, Copy)]
pub struct Command {
    pub name: &'static str,
    pub args: &'static str,
    pub summary: &'static str,
    pub run: Run,
    /// Kept out of the menu-coverage check (aliases and power-user commands).
    pub hidden: bool,
}

const fn b(name: &'static str, args: &'static str, summary: &'static str) -> Command {
    Command { name, args, summary, run: Run::Builtin, hidden: false }
}
const fn cli(name: &'static str, args: &'static str, summary: &'static str, sub: &'static [&'static str]) -> Command {
    Command { name, args, summary, run: Run::Cli(sub), hidden: false }
}
const fn g(name: &'static str, summary: &'static str) -> Command {
    Command { name, args: "", summary, run: Run::Guided, hidden: false }
}
const fn hide(c: Command) -> Command {
    Command { hidden: true, ..c }
}

pub const COMMANDS: &[Command] = &[
    // Chat
    b("help", "", "Every command, and the keys"),
    b("clear", "", "Start a new conversation"),
    b("system", "<prompt>", "Set the system prompt (empty clears it)"),
    b("temp", "<0.0-2.0>", "Sampling temperature"),
    b("max", "<tokens>", "Max tokens per reply"),
    b("think", "", "Show the model's reasoning on or off"),
    b("expand", "", "Expand or collapse the model's thinking (Ctrl+O)"),
    b("tools", "", "Server-side MCP tool execution on or off"),
    b("export", "<file.md>", "Save the conversation as Markdown"),
    b("exit", "", "Quit (stops a server started here)"),
    hide(b("quit", "", "Quit")),
    // Server
    b("serve", "[model]", "Start a downloaded or configured model and chat with it"),
    b("stop", "", "Stop the local server (also one started earlier)"),
    b("connect", "<url> [api-key]", "Chat with a TueriLLM / OpenAI-compatible server"),
    b("model", "[name]", "Switch to another model the server serves"),
    b("status", "", "Live server status: KV cache, streams, speculative stats"),
    b("bench", "", "Quick TTFT and tok/s benchmark against the current model"),
    b("log", "", "The last lines of the server log"),
    b("monitor", "", "Live system monitor: CPU, RAM, GPU, server process and tok/s"),
    b("diag", "[save [file.md]]", "Copy-pasteable desktop performance & kernel diagnostic report"),
    hide(b("debug", "", "Alias for /diag")),
    hide(b("perf", "", "Alias for /diag")),
    // Models
    cli("models", "", "Curated desktop models with fit tier and est. tok/s", &["desktop", "models"]),
    cli("catalog", "[--modality chat|omni|stt|tts|music|video|bert]", "Popular models by modality", &["catalog"]),
    cli("search", "<words>", "Search Hugging Face for models", &["search"]),
    cli("pull", "<id or owner/repo:QUANT>", "Download a model", &["pull"]),
    cli("list", "", "Downloaded models", &["list"]),
    cli("show", "<model>", "A model's architecture, size and memory needs", &["show"]),
    cli("inspect", "<model>", "GGUF tensors, mixed quantization and KV cache", &["inspect"]),
    cli("plan", "<model> [--simulate 2xL40S]", "GPU placement, speed and user capacity", &["plan"]),
    cli("rm", "<model>", "Delete a downloaded model", &["rm"]),
    g("browse", "Browse curated models and pull one (guided)"),
    g("manage", "Inspect, register, set default or delete local models (guided)"),
    // Hardware
    cli("hw", "", "GPUs/iGPUs, RAM, storage and the ranked model fit table", &["desktop", "status"]),
    cli("gpus", "", "GPUs and what each supports", &["gpus"]),
    cli("doctor", "", "Diagnose driver, GPUs, PTX JIT, limits and security", &["doctor"]),
    cli(
        "tune",
        "[model] [--profile max_users|max_context|latency]",
        "AutoTune for speed, context and users",
        &["tune"],
    ),
    g("autotune", "AutoTune with menus (guided)"),
    // Config
    cli("config", "", "Every setting, its value and where it came from", &["config", "list"]),
    b("mode", "[desktop|server]", "Switch between Desktop and Server Mode"),
    g("setup", "The setup wizard"),
    g("uninstall", "Remove TueriLLM completely: programs, settings, logs and models (asks first)"),
    g("engine", "Engine and speculative decoding tuning"),
    g("security", "API keys and SHA-256 key policies"),
    g("tls", "HTTPS / TLS certificates"),
    g("mcp", "AI / MCP setup: MCP API key, outbound MCP servers, snippets"),
    // View / Help
    b("mouse", "", "Mouse on or off (off lets the terminal select text)"),
    g("classic", "The classic menu Control Center"),
    b("version", "", "This TueriLLM's version"),
    b("update", "[check]", "Check GitHub for a new release and install it"),
    b("install", "", "Add `tuerillm` and the short name `tllm` to your PATH"),
    hide(cli("cli", "<subcommand> [args]", "Run any tuerillm subcommand here", &[])),
];

/// The command a typed line names (`/pull foo` → `pull`), and the rest of the line.
pub fn parse(line: &str) -> Option<(&'static Command, &str)> {
    let rest = line.strip_prefix('/')?;
    let (name, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    COMMANDS.iter().find(|c| c.name == name).map(|c| (c, args.trim()))
}

/// The commands starting with what is typed after `/` (for the menu under the input).
pub fn matching(prefix: &str) -> Vec<&'static Command> {
    COMMANDS.iter().filter(|c| !c.hidden && c.name.starts_with(prefix)).collect()
}

/// Split arguments like a shell would for simple cases: whitespace, with `"…"` / `'…'` quoting.
pub fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut has = false;
    for c in s.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => cur.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                has = true;
            }
            (None, c) if c.is_whitespace() => {
                if has || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if has || !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The help text, as Markdown for the transcript: the commands under the menu
/// that holds them, then the keys.
pub fn help_markdown() -> String {
    let mut s = String::from("## Commands\n");
    for menu in super::menu_bar::MENUS {
        let mut section = String::new();
        for item in menu.items.iter().filter(|i| !i.is_separator()) {
            let (super::menu_bar::MenuRun::Command(line) | super::menu_bar::MenuRun::Compose(line)) = item.run else {
                continue;
            };
            let Some((c, _)) = parse(line.trim()) else { continue };
            let usage = if c.args.is_empty() { format!("/{}", c.name) } else { format!("/{} {}", c.name, c.args) };
            section.push_str(&format!("- `{usage}` — {}\n", c.summary));
        }
        if !section.is_empty() {
            s.push_str(&format!("\n### {}\n\n{section}", super::menu_bar::label(menu.title)));
        }
    }
    s.push_str(
        "\n### Keys\n\n\
         - **F10** or **Alt+letter** opens a menu; arrows move, **Enter** chooses, **Esc** closes\n\
         - **Enter** sends · **Alt+Enter** or **Ctrl+J** adds a line · **↑/↓** recall what you sent\n\
         - **Esc** stops a reply · **PgUp/PgDn** or the mouse wheel scroll · **Ctrl+D** quits\n\
         - **Ctrl+O** expands or collapses the model's thinking · `/monitor` shows the live system monitor\n\
         - Type `/` for the command list; **Tab** completes\n\
         - `/cli <subcommand> …` runs any `tuerillm` subcommand here\n",
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names_and_arguments() {
        let (c, rest) = parse("/pull unsloth/X-GGUF:Q4_K_M").unwrap();
        assert_eq!((c.name, rest), ("pull", "unsloth/X-GGUF:Q4_K_M"));
        assert_eq!(parse("/doctor").unwrap().0.name, "doctor");
        assert!(parse("/nope").is_none());
        assert!(parse("hello").is_none());
        assert!(matching("s").iter().any(|c| c.name == "serve"));
        assert!(matching("q").is_empty(), "hidden aliases stay out of the list");
    }

    #[test]
    fn splits_quoted_arguments() {
        assert_eq!(split_args(r#"search "qwen 3" --all"#), vec!["search", "qwen 3", "--all"]);
        assert_eq!(split_args("  a  b "), vec!["a", "b"]);
        assert_eq!(split_args("x ''"), vec!["x", ""]);
    }

    #[test]
    fn names_are_unique() {
        let mut names: Vec<_> = COMMANDS.iter().map(|c| c.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n);
    }
}
