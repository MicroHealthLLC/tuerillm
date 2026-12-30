//! THE FULL-SCREEN TueriLLM SESSION (`tuerillm`, `tuerillm ui`, `tuerillm desktop`),
//! on `ratatui` + `crossterm` — the same look and layout as TueriDev's
//! session: a menu bar on row one, the conversation (chat replies and command
//! output, well-formatted Markdown) in the middle, the input box, and a status
//! line at the bottom.
//!
//! Three parts, as in TueriDev: a pure state machine ([`state::App`]), one draw
//! function ([`view::draw`]), and this loop, which moves things between them
//! and the world — keys (read on a thread of their own), streamed chat
//! replies, the output of `tuerillm` subcommands run as child processes, and
//! the model server this screen starts.
//!
//! Guided flows (setup wizard, security, engine tuning, a sudo-backed update)
//! are the classic menus: the screen steps aside while they run and comes back.

mod ansi;
mod cells;
mod commands;
mod markdown;
mod menu_bar;
pub(crate) mod monitor;
mod state;
mod terminal;
mod view;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossterm::event::Event;
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::{Terminal, TerminalOptions, Viewport};
use serde_json::{json, Value};
use tllm_core::config::{write_atomic, Config, RunMode};
use tokio::io::AsyncReadExt;
use tokio::sync::{mpsc, oneshot};

use crate::tls::ClientTls;
use crate::tui::{default_local_url, default_plain_key, discover_desktop_session, fetch_live_models};
use commands::Run;
use state::{App, Busy, Effect, Entry, Level, Picker, Purpose, ThinkSplit};

type Term = Terminal<cells::Painter<CrosstermBackend<std::io::Stdout>>>;

/// What the background work tells the loop.
enum Msg {
    Reply {
        reasoning: bool,
        text: String,
    },
    ReplyDone {
        stats: String,
    },
    ReplyError(String),
    CmdOutput {
        entry: usize,
        text: String,
    },
    CmdDone {
        entry: usize,
        status: String,
    },
    ServerReady(Vec<String>),
    ServerLog(String),
    /// A server started here exited: (its PID, why).
    ServerExited(Option<u32>, String),
    Connected(Box<Conn>),
    Notice(Level, String),
    Markdown(String),
    Update(Option<String>),
    Pick(Picker),
    Monitor(monitor::Sample),
}

/// The server the chat talks to.
#[derive(Clone)]
struct Conn {
    tls: ClientTls,
    url: String,
    key: Option<String>,
    client: reqwest::Client,
    models: Vec<String>,
    label: String,
}

/// Chat settings and history.
struct Chat {
    model: String,
    messages: Vec<Value>,
    system: String,
    temperature: f32,
    max_tokens: u32,
    show_reasoning: bool,
    tools: bool,
    /// The reply being streamed: its entry, its task.
    live: Option<(usize, tokio::task::JoinHandle<()>)>,
    /// How the reply streaming now is going.
    progress: Option<Progress>,
}

/// The live reply's numbers, for the working line: what phase it is in and how fast it goes.
struct Progress {
    sent: Instant,
    first: Option<Instant>,
    /// When the answer (not the thinking) started.
    answer: Option<Instant>,
    chunks: usize,
    split: ThinkSplit,
}

impl Progress {
    fn new() -> Self {
        Self { sent: Instant::now(), first: None, answer: None, chunks: 0, split: ThinkSplit::default() }
    }

    /// The working line's tail: waiting for the first token, thinking, or writing, with the rate.
    fn activity(&self) -> String {
        let Some(first) = self.first else {
            let wait = self.sent.elapsed().as_secs();
            return if wait >= 15 {
                "waiting for the first token (prompt prefill) · Monitor ▸ System monitor shows the server's load".into()
            } else {
                "waiting for the first token (prompt prefill)".into()
            };
        };
        let phase = if self.answer.is_some() { "writing" } else { "thinking" };
        let gen = first.elapsed().as_secs_f64();
        let tps = if self.chunks > 1 && gen > 0.2 { (self.chunks - 1) as f64 / gen } else { 0.0 };
        format!(
            "{phase} · {} tokens · {tps:.1} tok/s · first token after {:.1}s",
            self.chunks,
            first.duration_since(self.sent).as_secs_f64()
        )
    }
}

/// What the monitor samples: the server the chat talks to, and its process.
#[derive(Clone, Default)]
struct MonitorTarget {
    conn: Option<(reqwest::Client, String, Option<String>)>,
    pid: Option<u32>,
}

/// The server this screen started.
struct Server {
    cancel: Option<oneshot::Sender<()>>,
    model: String,
    log: PathBuf,
    pid: Option<u32>,
}

/// Reads keys on its own thread; pauses (and stops reading stdin) while a guided flow runs.
struct Keys {
    paused: Arc<AtomicBool>,
    idle: Arc<AtomicBool>,
}

impl Keys {
    fn start(tx: mpsc::UnboundedSender<Event>) -> Self {
        let paused = Arc::new(AtomicBool::new(false));
        let idle = Arc::new(AtomicBool::new(false));
        let (p, i) = (paused.clone(), idle.clone());
        std::thread::spawn(move || loop {
            if p.load(Ordering::SeqCst) {
                i.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            i.store(false, Ordering::SeqCst);
            match crossterm::event::poll(Duration::from_millis(50)) {
                Ok(true) => match crossterm::event::read() {
                    Ok(ev) => {
                        if tx.send(ev).is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                },
                Ok(false) => {}
                Err(_) => return,
            }
        });
        Self { paused, idle }
    }

    fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
        while !self.idle.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }
}

struct Session {
    explicit: Option<PathBuf>,
    cfg_path: PathBuf,
    mode: RunMode,
    config: Config,
    app: App,
    tx: mpsc::UnboundedSender<Msg>,
    conn: Option<Conn>,
    chat: Chat,
    server: Option<Server>,
    /// The command running: its entry and how to stop it.
    command: Option<(usize, oneshot::Sender<()>)>,
    mouse: bool,
    quit: bool,
    /// The system monitor's sampling task, while the panel is on.
    monitor: Option<tokio::task::JoinHandle<()>>,
    monitor_target: Arc<Mutex<MonitorTarget>>,
}

fn data_dir() -> PathBuf {
    tllm_core::config::home_dir().join(".tuerillm")
}

pub async fn run(explicit: Option<&Path>, mode_override: Option<RunMode>) -> Result<()> {
    let config = Config::load(explicit).map(|l| l.config).unwrap_or_default();
    let mode = mode_override.unwrap_or(config.server.mode);
    let (tx, mut rx) = mpsc::unbounded_channel::<Msg>();
    let (key_tx, mut key_rx) = mpsc::unbounded_channel::<Event>();

    let size = terminal::current_size();
    let mut s = Session {
        explicit: explicit.map(Path::to_path_buf),
        cfg_path: crate::tui::resolve_cfg_path(explicit),
        mode,
        config,
        app: App::new(size),
        tx,
        conn: None,
        chat: Chat {
            model: String::new(),
            messages: Vec::new(),
            system: String::new(),
            temperature: 0.7,
            max_tokens: 2048,
            show_reasoning: true,
            tools: false,
            live: None,
            progress: None,
        },
        server: None,
        command: None,
        mouse: true,
        quit: false,
        monitor: None,
        monitor_target: Arc::new(Mutex::new(MonitorTarget::default())),
    };
    s.app.version = crate::update::CURRENT_VERSION.to_owned();
    s.refresh_status();
    s.welcome();
    if let Some(msg) = crate::install::auto_register() {
        s.app.notice(if msg.starts_with("Could not") { Level::Warn } else { Level::Ok }, msg);
    }
    s.spawn_startup_tasks();

    terminal::install_panic_hook();
    let _guard = terminal::Guard;
    crossterm::terminal::enable_raw_mode().context("enabling raw terminal mode")?;
    terminal::enter(&mut std::io::stdout(), s.mouse);
    let mut term: Term = Terminal::with_options(
        cells::Painter::new(CrosstermBackend::new(std::io::stdout())),
        TerminalOptions { viewport: Viewport::Fullscreen },
    )?;
    let keys = Keys::start(key_tx);
    let mut tick = tokio::time::interval(Duration::from_millis(view::SPINNER_MS as u64));
    let mut dirty = true;
    let mut urgent = true;
    let mut pacer = terminal::FramePacer::default();

    while !s.quit {
        // Streamed output is drawn a frame at a time; a key at once.
        let now = Instant::now();
        if dirty && pacer.ready(now, urgent) {
            term.draw(|f| view::draw(f, &s.app))?;
            pacer.drawn(now);
            dirty = false;
            urgent = false;
        }
        let wake = if dirty { pacer.next(now) } else { now + Duration::from_secs(3600) };
        tokio::select! {
            _ = tokio::time::sleep_until(wake.into()) => {}
            Some(ev) = key_rx.recv() => {
                let mut effects = vec![s.event(ev)];
                // Drain what is already waiting (a paste, fast typing) before drawing.
                while let Ok(ev) = key_rx.try_recv() {
                    effects.push(s.event(ev));
                }
                for e in effects.into_iter().flatten() {
                    s.effect(e, &mut term, &keys).await;
                }
                dirty = true;
                urgent = true;
            }
            Some(m) = rx.recv() => {
                s.message(m);
                while let Ok(m) = rx.try_recv() {
                    s.message(m);
                }
                dirty = true;
            }
            _ = tick.tick() => {
                s.tick();
                dirty |= s.app.busy.is_some();
            }
        }
    }
    s.shutdown().await;
    drop(term);
    terminal::restore(&mut std::io::stdout());
    Ok(())
}

impl Session {
    // ── Status ──────────────────────────────────────────────────────────────

    fn refresh_status(&mut self) {
        self.app.mode = match self.mode {
            RunMode::Desktop => "desktop".into(),
            RunMode::Server => "server".into(),
        };
        self.app.model = self.chat.model.clone();
        self.app.server = match (&self.conn, &self.server) {
            (Some(c), _) => format!("{}{}", c.url, c.label),
            (None, Some(s)) => format!("loading {}", s.model),
            (None, None) => String::new(),
        };
        if let Ok(mut t) = self.monitor_target.lock() {
            t.conn = self.conn.as_ref().map(|c| (c.client.clone(), c.url.clone(), c.key.clone()));
            t.pid = self.server.as_ref().and_then(|s| s.pid);
        }
    }

    /// Every spinner frame: the live reply's phase and rate on the working line.
    fn tick(&mut self) {
        if self.app.busy == Some(Busy::Reply) {
            if let Some(p) = &self.chat.progress {
                self.app.activity = p.activity();
            }
        }
    }

    /// Monitor ▸ System monitor and `/monitor`: the live panel on or off.
    fn toggle_monitor(&mut self) {
        if let Some(h) = self.monitor.take() {
            h.abort();
            self.app.monitor = None;
            self.app.notice(Level::Ok, "System monitor off.");
            return;
        }
        self.app.monitor = Some(monitor::Panel::default());
        let tx = self.tx.clone();
        let target = self.monitor_target.clone();
        self.monitor = Some(tokio::spawn(monitor_loop(target, tx)));
        self.app.notice(Level::Ok, "System monitor on: CPU, RAM, GPU, the server process and its tok/s, every second.");
    }

    fn welcome(&mut self) {
        let hw = crate::commands::detect_desktop_hardware(&self.config.cache_dir());
        let mut gpus: Vec<String> =
            hw.gpus.iter().map(|g| format!("{} ({})", g.name, crate::commands::human(g.vram_bytes))).collect();
        if gpus.is_empty() {
            gpus.push("none detected (CPU)".into());
        }
        let mode = match self.mode {
            RunMode::Desktop => {
                "Desktop Mode: curated Strata / LocalMaxxer / Colibri models, local `/v1/*` API for TueriDev"
            }
            RunMode::Server => "Server Mode: multi-user OpenAI / vLLM-compatible API, any Hugging Face model",
        };
        self.app.push(Entry::Markdown(format!(
            "# TueriLLM Control Center\n\n\
             **{mode}**\n\n\
             - **GPUs:** {}\n\
             - **RAM:** {} free of {} · **Storage:** {} free\n\
             - **Config:** `{}`\n\n\
             Open the menus with **F10** or **Alt+letter** (or click them). Type a message to chat, \
             or `/` for commands. Start with **Server ▸ Start a model**, or **Models ▸ Curated desktop models**.",
            gpus.join(", "),
            crate::commands::human(hw.avail_ram_bytes),
            crate::commands::human(hw.total_ram_bytes),
            crate::commands::human(hw.storage_free_bytes),
            self.cfg_path.display(),
        )));
    }

    fn spawn_startup_tasks(&self) {
        // A server already running (a TueriDev Desktop session, or one on the configured port).
        let tx = self.tx.clone();
        let c = self.config.clone();
        tokio::spawn(async move {
            if let Some(conn) = probe_server(&c).await {
                let _ = tx.send(Msg::Connected(Box::new(conn)));
            }
        });
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let rel = crate::update::latest_cached(Duration::from_secs(5)).await;
            let _ = tx.send(Msg::Update(rel.filter(|r| r.is_newer()).map(|r| r.version().to_owned())));
        });
    }

    // ── Input ───────────────────────────────────────────────────────────────

    fn event(&mut self, ev: Event) -> Option<Effect> {
        match ev {
            Event::Key(k) if k.kind != crossterm::event::KeyEventKind::Release => self.app.key(k),
            Event::Mouse(m) => self.app.mouse(m),
            Event::Paste(text) => {
                self.app.paste(&text);
                None
            }
            Event::Resize(w, h) => {
                self.app.size = terminal::sane_size(Some((w, h)), &|n| std::env::var(n).ok());
                None
            }
            _ => None,
        }
    }

    fn message(&mut self, m: Msg) {
        match m {
            Msg::Reply { reasoning, text } => self.reply_text(reasoning, &text),
            Msg::ReplyDone { stats } => self.finish_reply(stats),
            Msg::ReplyError(e) => {
                self.finish_reply(String::new());
                self.app.notice(Level::Error, e);
            }
            Msg::CmdOutput { entry, text } => self.app.output_append(entry, &text),
            Msg::CmdDone { entry, status } => {
                self.app.output_finish(entry, status);
                if self.command.as_ref().is_some_and(|(e, _)| *e == entry) {
                    self.command = None;
                    self.app.busy = None;
                }
            }
            Msg::ServerLog(line) => {
                if matches!(self.app.busy, Some(Busy::Loading(_))) {
                    self.app.activity = line;
                }
            }
            Msg::ServerReady(models) => {
                if matches!(self.app.busy, Some(Busy::Loading(_))) {
                    self.app.busy = None;
                    self.app.activity.clear();
                }
                let url = default_local_url(&self.config, self.config.server.port);
                match ClientTls::default().client(&self.config) {
                    Ok(client) => {
                        let conn = Conn {
                            tls: ClientTls::default(),
                            url,
                            key: default_plain_key(&self.config),
                            client,
                            models,
                            label: String::new(),
                        };
                        self.connected(conn, "Server is ready");
                    }
                    Err(e) => self.app.notice(Level::Error, format!("{e:#}")),
                }
            }
            Msg::ServerExited(exited_pid, why) => {
                // A model switch already replaced this server: ignore the old one's exit.
                if self.server.as_ref().is_some_and(|s| s.pid != exited_pid) {
                    return;
                }
                if matches!(self.app.busy, Some(Busy::Loading(_))) {
                    self.app.busy = None;
                    self.app.activity.clear();
                }
                let ours = self.server.take().is_some();
                if ours && self.conn.as_ref().is_some_and(|c| c.label.is_empty()) {
                    self.conn = None;
                    self.chat.model.clear();
                }
                if !why.is_empty() {
                    let clean: String = why
                        .lines()
                        .map(|line| {
                            ansi::parse_line(line, Default::default()).0.into_iter().map(|(_, t)| t).collect::<String>()
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    self.app.push(Entry::Notice(Level::Error, "The server stopped:".into()));
                    self.app.push(Entry::Markdown(format!("```\n{clean}\n```")));
                }
                self.refresh_status();
            }
            Msg::Connected(conn) => {
                if self.conn.is_none() {
                    self.connected(*conn, "Connected to a running server");
                }
            }
            Msg::Notice(level, text) => self.app.notice(level, text),
            Msg::Markdown(text) => {
                self.app.push(Entry::Markdown(text));
            }
            Msg::Update(v) => {
                if let Some(v) = &v {
                    self.app.notice(
                        Level::Warn,
                        format!(
                            "TueriLLM {v} is available (you have {}). Help ▸ Update TueriLLM installs it.",
                            crate::update::CURRENT_VERSION
                        ),
                    );
                }
                self.app.update = v;
            }
            Msg::Monitor(sample) => {
                if let Some(panel) = &mut self.app.monitor {
                    panel.update(sample);
                }
            }
            Msg::Pick(p) => {
                if p.items.is_empty() {
                    self.app.notice(Level::Warn, format!("{}: nothing to choose from.", p.title));
                } else {
                    self.app.picker = Some(p);
                }
            }
        }
        self.refresh_status();
    }

    fn connected(&mut self, conn: Conn, what: &str) {
        if !conn.models.contains(&self.chat.model) {
            self.chat.model = conn.models.first().cloned().unwrap_or_default();
        }
        self.app.notice(
            Level::Ok,
            format!("{what} at {}{} · model: {} · type a message to chat", conn.url, conn.label, self.chat.model),
        );
        self.conn = Some(conn);
        self.refresh_status();
    }

    /// A piece of the reply streaming in: the thinking (from the server, or
    /// split out of `<think>` tags here) or the answer.
    fn reply_text(&mut self, reasoning: bool, text: &str) {
        let Some((i, _)) = &self.chat.live else { return };
        let i = *i;
        let Some(p) = &mut self.chat.progress else { return };
        let now = Instant::now();
        p.first.get_or_insert(now);
        p.chunks += 1;
        let split = if reasoning {
            p.split.mark_answered();
            state::Split { reasoning: text.to_owned(), ..Default::default() }
        } else {
            p.split.push(text)
        };
        if !split.content.trim().is_empty() && p.answer.is_none() {
            p.answer = Some(now);
        }
        let started = p.first;
        let answer = p.answer;
        let show = self.chat.show_reasoning;
        self.app.edit(i, |e| {
            if let Entry::Assistant { reasoning: r, content, thought_for, .. } = e {
                if split.reclassify {
                    let moved = std::mem::take(content);
                    r.push_str(&moved);
                }
                if show {
                    r.push_str(&split.reasoning);
                }
                content.push_str(&split.content);
                if let (Some(a), Some(f), None, false) = (answer, started, *thought_for, r.trim().is_empty()) {
                    *thought_for = Some(a.duration_since(f));
                }
            }
        });
    }

    fn finish_reply(&mut self, stats: String) {
        let Some((i, handle)) = self.chat.live.take() else { return };
        handle.abort();
        let progress = self.chat.progress.take();
        let rest = progress.as_ref().map(|p| p.split.clone().finish()).unwrap_or_default();
        let show = self.chat.show_reasoning;
        let mut answer = String::new();
        self.app.edit(i, |e| {
            if let Entry::Assistant { content, reasoning, streaming, stats: st, thought_for, .. } = e {
                if show {
                    reasoning.push_str(&rest.reasoning);
                }
                content.push_str(&rest.content);
                if thought_for.is_none() && !reasoning.trim().is_empty() {
                    *thought_for = progress.as_ref().and_then(|p| p.first.map(|f| f.elapsed()));
                }
                *streaming = false;
                *st = stats.clone();
                answer = content.clone();
            }
        });
        if let Some(panel) = &mut self.app.monitor {
            if stats.starts_with('⚡') {
                panel.last_reply = stats.trim_start_matches('⚡').trim().to_owned();
            }
        }
        if !answer.is_empty() {
            self.chat.messages.push(json!({"role": "assistant", "content": answer}));
        } else if self.chat.messages.last().is_some_and(|m| m["role"] == "user") {
            self.chat.messages.pop();
        }
        if self.app.busy == Some(Busy::Reply) {
            self.app.busy = None;
            self.app.activity.clear();
        }
    }

    // ── Effects ─────────────────────────────────────────────────────────────

    async fn effect(&mut self, e: Effect, term: &mut Term, keys: &Keys) {
        match e {
            Effect::Quit => self.quit = true,
            Effect::Stop => self.stop(),
            Effect::Picked(Purpose::Serve, source) => self.start_server(&source).await,
            Effect::Picked(Purpose::Model, model) => {
                self.chat.model = model;
                self.app.notice(Level::Ok, format!("Chatting with {}", self.chat.model));
            }
            Effect::Submit(line) => {
                if line.starts_with('/') {
                    self.command_line(&line, term, keys).await;
                } else {
                    self.send_chat(line);
                }
            }
        }
        self.refresh_status();
    }

    fn stop(&mut self) {
        if self.chat.live.is_some() {
            self.finish_reply("(stopped)".into());
        } else if let Some((_, cancel)) = self.command.take() {
            let _ = cancel.send(());
        } else if matches!(self.app.busy, Some(Busy::Loading(_))) {
            self.stop_server();
        }
    }

    fn send_chat(&mut self, text: String) {
        if self.chat.live.is_some() {
            self.app.hint = "A reply is still streaming — Esc stops it".into();
            return;
        }
        let Some(conn) = self.conn.clone() else {
            self.app.push(Entry::User(text.clone()));
            let trimmed = text.trim();
            if trimmed.starts_with("tuerillm ") || trimmed.starts_with("tllm ") {
                self.app.notice(
                    Level::Warn,
                    "That looks like a shell command. Inside the TUI, use slash commands like /pull <id>, /serve <id>, /models, or /cli <subcommand>.",
                );
            } else {
                self.app.notice(
                    Level::Warn,
                    "No model is being served yet. Use Server ▸ Start a model (/serve), or /connect <url>.",
                );
            }
            return;
        };
        self.app.push(Entry::User(text.clone()));
        if self.chat.messages.is_empty() && !self.chat.system.is_empty() {
            self.chat.messages.push(json!({"role": "system", "content": self.chat.system}));
        }
        self.chat.messages.push(json!({"role": "user", "content": text}));
        let mut body = json!({
            "model": self.chat.model,
            "messages": self.chat.messages,
            "temperature": self.chat.temperature,
            "max_tokens": self.chat.max_tokens,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if self.chat.tools {
            body["tools"] = json!([{"type": "mcp", "server_label": "*"}]);
        }
        let entry = self.app.push(Entry::Assistant {
            model: self.chat.model.clone(),
            reasoning: String::new(),
            content: String::new(),
            streaming: true,
            stats: String::new(),
            thought_for: None,
        });
        let tx = self.tx.clone();
        let handle = tokio::spawn(stream_reply(conn, body, tx));
        self.chat.live = Some((entry, handle));
        self.chat.progress = Some(Progress::new());
        self.app.activity = "waiting for the first token (prompt prefill)".into();
        self.app.busy = Some(Busy::Reply);
        self.app.busy_since = Instant::now();
        self.app.anchor = None;
    }

    async fn command_line(&mut self, line: &str, term: &mut Term, keys: &Keys) {
        let Some((cmd, rest)) = commands::parse(line.trim()) else {
            let name = line.split_whitespace().next().unwrap_or(line);
            self.app.notice(Level::Warn, format!("Unknown command {name}. Type / to see them, or /help."));
            return;
        };
        if cmd.args.starts_with('<') && rest.is_empty() {
            self.app.set_input(&format!("/{} ", cmd.name));
            self.app.hint = format!("/{} {}", cmd.name, cmd.args);
            return;
        }
        match cmd.run {
            Run::Cli(sub) => {
                let mut args: Vec<String> = sub.iter().map(|s| s.to_string()).collect();
                args.extend(commands::split_args(rest));
                self.run_cli(line.trim().to_owned(), args, Vec::new());
            }
            Run::Guided => self.guided(cmd.name, term, keys).await,
            Run::Builtin => self.builtin(cmd.name, rest, term, keys).await,
        }
    }

    async fn builtin(&mut self, name: &str, rest: &str, term: &mut Term, keys: &Keys) {
        match name {
            "help" => {
                self.app.push(Entry::Markdown(commands::help_markdown()));
            }
            "clear" => {
                self.stop();
                self.chat.messages.clear();
                self.app.clear_transcript();
                self.app.notice(Level::Ok, "New conversation.");
            }
            "exit" | "quit" => self.quit = true,
            "system" => {
                self.chat.system = rest.to_owned();
                self.chat.messages.retain(|m| m["role"] != "system");
                if !rest.is_empty() {
                    self.chat.messages.insert(0, json!({"role": "system", "content": rest}));
                    self.app.notice(Level::Ok, "System prompt set.");
                } else {
                    self.app.notice(Level::Ok, "System prompt cleared.");
                }
            }
            "temp" => match rest.parse::<f32>() {
                Ok(v) if (0.0..=2.0).contains(&v) => {
                    self.chat.temperature = v;
                    self.app.notice(Level::Ok, format!("Temperature {v}"));
                }
                _ => self.app.notice(Level::Warn, format!("Usage: /temp 0.0-2.0 (now {})", self.chat.temperature)),
            },
            "max" => match rest.parse::<u32>() {
                Ok(v) if v > 0 => {
                    self.chat.max_tokens = v;
                    self.app.notice(Level::Ok, format!("Max tokens {v}"));
                }
                _ => self.app.notice(Level::Warn, format!("Usage: /max <tokens> (now {})", self.chat.max_tokens)),
            },
            "think" => {
                self.chat.show_reasoning = !self.chat.show_reasoning;
                self.app.notice(Level::Ok, format!("Reasoning shown: {}", on_off(self.chat.show_reasoning)));
            }
            "expand" => self.app.toggle_thinking(),
            "monitor" => self.toggle_monitor(),
            "tools" => {
                self.chat.tools = !self.chat.tools;
                self.app.notice(Level::Ok, format!("Server-side MCP tools: {}", on_off(self.chat.tools)));
            }
            "export" => self.export(rest),
            "serve" => {
                if rest.is_empty() {
                    self.pick_serve_model();
                } else {
                    self.start_server(rest).await;
                }
            }
            "stop" => self.stop_server(),
            "connect" => self.connect(rest).await,
            "model" => self.pick_model(rest).await,
            "status" => self.server_status(),
            "diag" | "debug" | "perf" => self.server_diag(rest),
            "bench" => {
                let Some(conn) = &self.conn else {
                    self.app.notice(Level::Warn, "Not connected to a server. /serve or /connect first.");
                    return;
                };
                let args = vec![
                    "bench".into(),
                    "--url".into(),
                    conn.url.clone(),
                    "--model".into(),
                    self.chat.model.clone(),
                    "--concurrency".into(),
                    "1,4".into(),
                ];
                let mut env = Vec::new();
                if let Some(k) = &conn.key {
                    env.push(("TLLM_API_KEY".to_owned(), k.clone()));
                }
                if let Some(ca) = &conn.tls.cacert {
                    env.push(("TLLM_CACERT".to_owned(), ca.clone()));
                }
                self.run_cli("/bench".into(), args, env);
            }
            "log" => self.show_log(),
            "mode" => self.switch_mode(rest),
            "mouse" => {
                self.mouse = !self.mouse;
                terminal::set_mouse(&mut std::io::stdout(), self.mouse);
                self.app.notice(
                    Level::Ok,
                    if self.mouse {
                        "Mouse on: click menus, wheel scrolls."
                    } else {
                        "Mouse off: the terminal selects text."
                    },
                );
            }
            "version" => self.app.notice(Level::Info, format!("TueriLLM {}", crate::update::CURRENT_VERSION)),
            "install" => match crate::install::install(&crate::install::InstallArgs::default()) {
                Ok(lines) => {
                    for l in lines {
                        self.app.notice(Level::Ok, l);
                    }
                }
                Err(e) => self.app.notice(Level::Error, format!("{e:#}")),
            },
            "update" => {
                if rest == "check" {
                    let tx = self.tx.clone();
                    self.app.notice(Level::Info, "Checking GitHub for the latest release…");
                    tokio::spawn(async move {
                        let msg = match crate::update::fetch_latest(None).await {
                            Ok(rel) if rel.is_newer() => {
                                let _ = tx.send(Msg::Update(Some(rel.version().to_owned())));
                                return;
                            }
                            Ok(rel) => Msg::Notice(
                                Level::Ok,
                                format!(
                                    "TueriLLM {} is up to date (latest release {}).",
                                    crate::update::CURRENT_VERSION,
                                    rel.tag_name
                                ),
                            ),
                            Err(e) => Msg::Notice(Level::Error, format!("Update check failed: {e:#}")),
                        };
                        let _ = tx.send(msg);
                    });
                } else {
                    self.guided("update", term, keys).await;
                }
            }
            _ => {}
        }
    }

    // ── Commands as child processes ─────────────────────────────────────────

    fn base_command(&self) -> Result<tokio::process::Command> {
        // noopengrep: mh.opengrep.rust.lang.security.current-exe.current-exe — re-invokes tuerillm child process from TUI with same user privileges
        let exe = std::env::current_exe().context("locating tuerillm")?;
        let mut c = tokio::process::Command::new(exe);
        if let Some(p) = &self.explicit {
            c.arg("--config").arg(p);
        }
        c.arg("--mode").arg(&self.app.mode);
        c.env("TLLM_NO_UPDATE_CHECK", "1");
        Ok(c)
    }

    fn run_cli(&mut self, title: String, args: Vec<String>, env: Vec<(String, String)>) {
        if self.command.is_some() {
            self.app.hint = "A command is still running — Esc stops it".into();
            return;
        }
        let mut cmd = match self.base_command() {
            Ok(c) => c,
            Err(e) => return self.app.notice(Level::Error, format!("{e:#}")),
        };
        let width = self.app.areas().conversation.width.saturating_sub(2).max(40);
        cmd.args(&args)
            .envs(env)
            .env("COLUMNS", width.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let entry = self.app.push(Entry::Output {
            title: title.clone(),
            lines: Vec::new(),
            partial: String::new(),
            carry: Default::default(),
            running: true,
            status: String::new(),
        });
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.app.output_finish(entry, format!("could not start: {e}"));
                return;
            }
        };
        let (cancel_tx, cancel_rx) = oneshot::channel();
        self.command = Some((entry, cancel_tx));
        self.app.busy = Some(Busy::Command(title));
        self.app.busy_since = Instant::now();
        self.app.anchor = None;
        let tx = self.tx.clone();
        let out = child.stdout.take();
        let err = child.stderr.take();
        tokio::spawn(async move {
            let pump = |r: Option<Box<dyn tokio::io::AsyncRead + Unpin + Send>>, tx: mpsc::UnboundedSender<Msg>| async move {
                let Some(mut r) = r else { return };
                let mut buf = vec![0u8; 8192];
                let mut pending: Vec<u8> = Vec::new();
                loop {
                    match r.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            pending.extend_from_slice(&buf[..n]);
                            // Keep an incomplete UTF-8 sequence for the next read.
                            let valid = match std::str::from_utf8(&pending) {
                                Ok(_) => pending.len(),
                                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                                Err(_) => pending.len(),
                            };
                            let text = String::from_utf8_lossy(&pending[..valid]).into_owned();
                            pending.drain(..valid);
                            let _ = tx.send(Msg::CmdOutput { entry, text });
                        }
                    }
                }
            };
            let o = tokio::spawn(pump(out.map(|x| Box::new(x) as _), tx.clone()));
            let e = tokio::spawn(pump(err.map(|x| Box::new(x) as _), tx.clone()));
            let status = tokio::select! {
                s = child.wait() => match s {
                    Ok(s) if s.success() => "ok".to_owned(),
                    Ok(s) => s.code().map_or_else(|| "stopped".to_owned(), |c| format!("exit {c}")),
                    Err(e) => e.to_string(),
                },
                _ = cancel_rx => {
                    let _ = child.kill().await;
                    "stopped".to_owned()
                }
            };
            let _ = o.await;
            let _ = e.await;
            let _ = tx.send(Msg::CmdDone { entry, status });
        });
    }

    // ── Guided flows (the screen steps aside) ───────────────────────────────

    async fn guided(&mut self, name: &str, term: &mut Term, keys: &Keys) {
        if self.chat.live.is_some() || self.command.is_some() {
            self.app.hint = "Wait for the reply or command to finish (Esc stops it)".into();
            return;
        }
        keys.pause();
        terminal::restore(&mut std::io::stdout());
        println!(
            "\x1b[2J\x1b[H\x1b[1;36m── TueriLLM · {name} ──\x1b[0m  (the full screen comes back when this finishes)\n"
        );
        let explicit = self.explicit.clone();
        let cfg_path = self.cfg_path.clone();
        let mut c = Config::load(explicit.as_deref()).map(|l| l.config).unwrap_or_default();
        let result: Result<()> = match name {
            "browse" if self.mode == RunMode::Desktop => {
                let hw = crate::commands::detect_desktop_hardware(&c.cache_dir());
                crate::tui::browse_desktop_models(&mut c, &cfg_path, &hw).await
            }
            "browse" => crate::tui::browse_catalog(&mut c, &cfg_path).await,
            "manage" => crate::tui::manage_local_models(&mut c, &cfg_path).await,
            "autotune" => crate::tui::interactive_autotune(&mut c, &cfg_path),
            "setup" => crate::wizard::run(explicit.as_deref()).await,
            "uninstall" => {
                crate::uninstall::run_interactive(crate::uninstall::UninstallArgs::default()).map(|removed| {
                    if removed {
                        self.quit = true;
                    }
                })
            }
            "engine" => crate::tui::interactive_engine_flags(&mut c, &cfg_path),
            "security" => crate::tui::manage_security(&mut c, &cfg_path),
            "tls" => crate::tui::manage_tls(&mut c, &cfg_path),
            "mcp" => crate::tui::show_mcp_guide(&mut c, &cfg_path),
            "classic" => crate::tui::run(explicit.as_deref(), Some(self.mode)).await,
            "update" => crate::update::check_and_install(false, false).await.map(|installed| {
                if installed {
                    self.quit = true;
                }
            }),
            _ => Ok(()),
        };
        if let Err(e) = &result {
            println!("\n\x1b[1;31m✗ {e:#}\x1b[0m");
        }
        print!("\n\x1b[2mPress Enter to return to the TueriLLM screen…\x1b[0m");
        let _ = std::io::stdout().flush();
        let mut s = String::new();
        let _ = std::io::stdin().read_line(&mut s);

        self.config = Config::load(explicit.as_deref()).map(|l| l.config).unwrap_or_default();
        let _ = crossterm::terminal::enable_raw_mode();
        terminal::enter(&mut std::io::stdout(), self.mouse);
        let _ = term.clear();
        keys.resume();
        match result {
            Ok(()) => self.app.notice(Level::Ok, format!("/{name} finished.")),
            Err(e) => self.app.notice(Level::Error, format!("/{name}: {e:#}")),
        }
        if self.quit {
            self.app.notice(Level::Ok, "Updated. Run tuerillm again to use the new version.");
        }
    }

    // ── The server ──────────────────────────────────────────────────────────

    fn pick_serve_model(&mut self) {
        // Re-read the config: /rm or another process may have changed it since the screen opened.
        if let Ok(l) = Config::load(self.explicit.as_deref()) {
            self.config = l.config;
        }
        let hub = crate::commands::hub(&self.config, true).ok();
        let mut items: Vec<(String, String, String)> = Vec::new();
        for m in &self.config.models {
            let local = hub.as_ref().and_then(|h| h.find_local(&tllm_hub::ModelRef::parse(&m.source).ok()?));
            let state = match &local {
                Some(l) => format!("downloaded · {}", crate::commands::human(l.total_bytes)),
                None => "not downloaded (downloads when started)".to_owned(),
            };
            let hint = if m.default { format!("{state} · default") } else { state };
            items.push((m.name.clone(), format!("{hint} · {}", m.source), m.source.clone()));
        }
        if let Some(hub) = &hub {
            for m in hub.list_local().unwrap_or_default() {
                let source = format!("{}:{}", m.model_ref, m.quant);
                if items.iter().any(|(_, _, s)| *s == source || *s == m.model_ref) {
                    continue;
                }
                items.push((source.clone(), format!("downloaded · {}", crate::commands::human(m.total_bytes)), source));
            }
        }
        if items.is_empty() {
            self.app.notice(
                Level::Warn,
                "No downloaded or configured models yet. Models ▸ Curated desktop models, then /pull <id>.",
            );
            return;
        }
        self.app.picker = Some(Picker { title: "Start which model?".into(), items, at: 0, purpose: Purpose::Serve });
    }

    async fn start_server(&mut self, source: &str) {
        let port = self.config.server.port;
        let url = default_local_url(&self.config, port);
        // Switching models: unload the running TueriLLM server (ours or one left by an earlier
        // session) and wait for the port to free up before loading the new model.
        if let Some(mut old) = self.server.take() {
            if let Some(cancel) = old.cancel.take() {
                let _ = cancel.send(());
            }
            self.app.notice(Level::Info, format!("Unloading {}…", old.model));
            self.server = Some(Server { cancel: None, model: old.model, log: old.log, pid: old.pid });
        } else if let Some(pid) = monitor::pid_on_port(port) {
            if !monitor::is_tuerillm_process(pid) {
                self.app.notice(
                    Level::Warn,
                    format!("Port {port} is used by pid {pid}, which is not TueriLLM. Stop it first."),
                );
                return;
            }
            if let Err(e) = monitor::terminate(pid) {
                return self.app.notice(Level::Error, format!("Stopping the running server (pid {pid}): {e}"));
            }
            self.app.notice(Level::Info, format!("Unloading the running server (pid {pid})…"));
        }
        let deadline = Instant::now() + Duration::from_secs(45);
        while monitor::pid_on_port(port).is_some() {
            if Instant::now() > deadline {
                return self
                    .app
                    .notice(Level::Error, format!("The old server is still on port {port} after 45 s; try /stop."));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        self.server = None;
        self.conn = None;
        if let Ok(client) = ClientTls::default().client(&self.config) {
            if fetch_live_models(&client, &url, default_plain_key(&self.config).as_deref()).await.is_ok() {
                self.app.notice(Level::Warn, format!("Something already serves {url}. Use /model, or stop it first."));
                return;
            }
        }
        let mut cmd = match self.base_command() {
            Ok(c) => c,
            Err(e) => return self.app.notice(Level::Error, format!("{e:#}")),
        };
        let log = data_dir().join("tui-server.log");
        let _ = std::fs::create_dir_all(data_dir());
        let (out, err) = match std::fs::File::create(&log).and_then(|f| Ok((f.try_clone()?, f))) {
            Ok(p) => p,
            Err(e) => return self.app.notice(Level::Error, format!("creating {}: {e}", log.display())),
        };
        match self.mode {
            RunMode::Desktop => cmd.args(["desktop", "serve", source, "--port", &port.to_string()]),
            RunMode::Server => cmd.args(["serve", source, "--port", &port.to_string(), "--autotune"]),
        };
        // The server watches this TUI's PID and unloads/exits when the TUI goes away, even if the
        // TUI is killed or its terminal closes before it can stop the child itself.
        cmd.arg("--parent-pid").arg(std::process::id().to_string());
        cmd.env("NO_COLOR", "1").stdin(Stdio::null()).stdout(out).stderr(err).kill_on_drop(true);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return self.app.notice(Level::Error, format!("starting the server: {e}")),
        };
        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        let pid = child.id();
        self.server = Some(Server { cancel: Some(cancel_tx), model: source.to_owned(), log: log.clone(), pid });
        self.app.notice(Level::Info, format!("Starting {source} on {url} (log: {})", log.display()));
        self.app.busy = Some(Busy::Loading(source.to_owned()));
        self.app.busy_since = Instant::now();
        let tx = self.tx.clone();
        let c = self.config.clone();
        tokio::spawn(async move {
            let client = ClientTls::default().client(&c).ok();
            let key = default_plain_key(&c);
            let mut ready = false;
            let mut ticker = tokio::time::interval(Duration::from_millis(500));
            loop {
                tokio::select! {
                    s = child.wait() => {
                        let why = if ready { String::new() } else { tail(&log, 15) };
                        let why = match s { Ok(s) if why.is_empty() && !s.success() => format!("{s}"), _ => why };
                        let _ = tx.send(Msg::ServerExited(pid, why));
                        return;
                    }
                    _ = &mut cancel_rx => {
                        let _ = child.kill().await;
                        let _ = tx.send(Msg::ServerExited(pid, String::new()));
                        return;
                    }
                    _ = ticker.tick() => {
                        if ready { continue; }
                        if let Some(line) = tail(&log, 1).lines().last() {
                            let clean: String = ansi::parse_line(line, Default::default()).0.into_iter().map(|(_, t)| t).collect();
                            let _ = tx.send(Msg::ServerLog(clean.trim().to_owned()));
                        }
                        if let Some(client) = &client {
                            if let Ok(models) = fetch_live_models(client, &default_local_url(&c, c.server.port), key.as_deref()).await {
                                if !models.is_empty() {
                                    ready = true;
                                    let _ = tx.send(Msg::ServerReady(models));
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    fn stop_server(&mut self) {
        match self.server.as_mut().and_then(|s| s.cancel.take()) {
            Some(cancel) => {
                let _ = cancel.send(());
                self.app.notice(Level::Ok, "Stopping the server…");
            }
            None => self.stop_external_server(),
        }
    }

    /// Stops the local TueriLLM server this screen is connected to but did not start (for example
    /// one left running by an earlier session): the process listening on the connection's local
    /// port gets a graceful terminate, which unloads the model and exits.
    fn stop_external_server(&mut self) {
        let port = self
            .conn
            .as_ref()
            .and_then(|c| reqwest::Url::parse(&c.url).ok())
            .filter(|u| matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "::1" | "[::1]")))
            .and_then(|u| u.port_or_known_default());
        let Some(port) = port else {
            return self.app.notice(Level::Info, "Not connected to a local server, so there is nothing to stop here.");
        };
        let Some(pid) = monitor::pid_on_port(port) else {
            return self.app.notice(Level::Warn, format!("Could not find the process listening on port {port}."));
        };
        if !monitor::is_tuerillm_process(pid) {
            return self.app.notice(
                Level::Warn,
                format!("Port {port} is served by pid {pid}, which is not TueriLLM; not stopping it."),
            );
        }
        match monitor::terminate(pid) {
            Ok(()) => {
                self.conn = None;
                self.refresh_status();
                self.app.notice(Level::Ok, format!("Stopping the server on port {port} (pid {pid})…"));
            }
            Err(e) => self.app.notice(Level::Error, format!("Stopping pid {pid}: {e}")),
        }
    }

    fn show_log(&mut self) {
        let log = self.server.as_ref().map(|s| s.log.clone()).unwrap_or_else(|| data_dir().join("tui-server.log"));
        let text = tail(&log, 60);
        if text.is_empty() {
            self.app.notice(Level::Info, format!("No server log yet ({}).", log.display()));
            return;
        }
        let i = self.app.push(Entry::Output {
            title: format!("server log · {}", log.display()),
            lines: Vec::new(),
            partial: String::new(),
            carry: Default::default(),
            running: false,
            status: "ok".into(),
        });
        self.app.output_append(i, &format!("{text}\n"));
    }

    async fn connect(&mut self, rest: &str) {
        let parts = commands::split_args(rest);
        let url = parts.first().cloned().unwrap_or_default().trim_end_matches('/').to_owned();
        let key = parts.get(1).cloned().or_else(|| default_plain_key(&self.config));
        let tls = ClientTls::default();
        let client = match tls.client(&self.config) {
            Ok(c) => c,
            Err(e) => return self.app.notice(Level::Error, format!("{e:#}")),
        };
        match fetch_live_models(&client, &url, key.as_deref()).await {
            Ok(models) if !models.is_empty() => {
                self.conn = None;
                let conn = Conn { tls, url, key, client, models, label: " (connected)".into() };
                self.connected(conn, "Connected");
            }
            Ok(_) => self.app.notice(Level::Warn, format!("{url} serves no models.")),
            Err(e) => self.app.notice(Level::Error, format!("Could not reach {url}/v1/models: {e:#}")),
        }
    }

    async fn pick_model(&mut self, rest: &str) {
        let Some(conn) = &mut self.conn else {
            self.app.notice(Level::Warn, "Not connected to a server. /serve or /connect first.");
            return;
        };
        if let Ok(models) = fetch_live_models(&conn.client, &conn.url, conn.key.as_deref()).await {
            if !models.is_empty() {
                conn.models = models;
            }
        }
        if !rest.is_empty() {
            if conn.models.iter().any(|m| m == rest) {
                self.chat.model = rest.to_owned();
                self.app.notice(Level::Ok, format!("Chatting with {rest}"));
            } else {
                self.app.notice(Level::Warn, format!("{rest} is not served. Served: {}", conn.models.join(", ")));
            }
            return;
        }
        let at = conn.models.iter().position(|m| *m == self.chat.model).unwrap_or(0);
        let items = conn.models.iter().map(|m| (m.clone(), String::new(), m.clone())).collect();
        let _ = self.tx.send(Msg::Pick(Picker {
            title: "Chat with which model?".into(),
            items,
            at,
            purpose: Purpose::Model,
        }));
    }

    fn server_status(&mut self) {
        let Some(conn) = self.conn.clone() else {
            self.app.notice(Level::Warn, "Not connected to a server. /serve or /connect first.");
            return;
        };
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let mut req = conn.client.get(format!("{}/v1/tuerillm/status", conn.url));
            if let Some(k) = &conn.key {
                req = req.bearer_auth(k);
            }
            let msg = match req.send().await {
                Ok(r) if r.status().is_success() => {
                    let v: Value = r.json().await.unwrap_or_default();
                    Msg::Markdown(format!(
                        "### Server status · {}\n\n```json\n{}\n```",
                        conn.url,
                        serde_json::to_string_pretty(&v).unwrap_or_default()
                    ))
                }
                Ok(r) => Msg::Notice(Level::Error, format!("/v1/tuerillm/status returned {}", r.status())),
                Err(e) => Msg::Notice(Level::Error, format!("Status check failed: {e}")),
            };
            let _ = tx.send(msg);
        });
    }

    fn server_diag(&mut self, rest: &str) {
        let Some(conn) = self.conn.clone() else {
            self.app.notice(Level::Warn, "Not connected to a server. /serve or /connect first.");
            return;
        };
        let save_path: Option<String> = rest.strip_prefix("save").map(|s| {
            let p = s.trim();
            if p.is_empty() {
                "tuerillm-diag.md".to_owned()
            } else {
                p.to_owned()
            }
        });
        let tx = self.tx.clone();
        let url = conn.url.clone();
        let model_name = self.chat.model.clone();
        tokio::spawn(async move {
            let mut req = conn.client.get(format!("{url}/v1/tuerillm/status"));
            if let Some(k) = &conn.key {
                req = req.bearer_auth(k);
            }
            let msg = match req.send().await {
                Ok(r) if r.status().is_success() => {
                    let v: Value = r.json().await.unwrap_or_default();
                    let md = format_diag_report(&url, &model_name, &v);
                    if let Some(path) = save_path {
                        match std::fs::write(&path, &md) {
                            Ok(()) => Msg::Markdown(format!("{md}\n\n*Saved diagnostic report to `{path}`.*")),
                            Err(e) => Msg::Markdown(format!("{md}\n\n*Failed to save to `{path}`: {e}*")),
                        }
                    } else {
                        Msg::Markdown(md)
                    }
                }
                Ok(r) => Msg::Notice(Level::Error, format!("/v1/tuerillm/status returned {}", r.status())),
                Err(e) => Msg::Notice(Level::Error, format!("Diagnostics failed: {e}")),
            };
            let _ = tx.send(msg);
        });
    }

    fn switch_mode(&mut self, rest: &str) {
        let next = match rest {
            "" => {
                if self.mode == RunMode::Desktop {
                    RunMode::Server
                } else {
                    RunMode::Desktop
                }
            }
            other => match RunMode::parse(other) {
                Ok(m) => m,
                Err(e) => return self.app.notice(Level::Warn, format!("{e}")),
            },
        };
        let mut c = Config::load(self.explicit.as_deref()).map(|l| l.config).unwrap_or_default();
        c.server.mode = next;
        match next {
            RunMode::Desktop if c.server.host == "0.0.0.0" => c.server.host = "127.0.0.1".into(),
            RunMode::Server if c.server.host == "127.0.0.1" => c.server.host = "0.0.0.0".into(),
            _ => {}
        }
        let saved = c.to_toml_string().and_then(|t| write_atomic(&self.cfg_path, &t));
        if let Err(e) = saved {
            return self.app.notice(Level::Error, format!("Saving {}: {e:#}", self.cfg_path.display()));
        }
        self.config = c;
        self.mode = next;
        let text = match next {
            RunMode::Desktop => "Desktop Mode: curated models, local API on 127.0.0.1 (saved to the config).",
            RunMode::Server => "Server Mode: multi-user API, any Hugging Face model (saved to the config).",
        };
        self.app.notice(Level::Ok, text);
    }

    fn export(&mut self, path: &str) {
        let path = if path.is_empty() { "tuerillm-chat.md" } else { path };
        let mut md = String::from("# TueriLLM conversation\n\n");
        for m in &self.chat.messages {
            let role = m["role"].as_str().unwrap_or("");
            let content = m["content"].as_str().unwrap_or("");
            md.push_str(&format!("## {role}\n\n{content}\n\n"));
        }
        match std::fs::write(path, md) {
            Ok(()) => self.app.notice(Level::Ok, format!("Saved {path}")),
            Err(e) => self.app.notice(Level::Error, format!("Saving {path}: {e}")),
        }
    }

    async fn shutdown(&mut self) {
        if let Some(h) = self.monitor.take() {
            h.abort();
        }
        if let Some((_, h)) = self.chat.live.take() {
            h.abort();
        }
        if let Some((_, cancel)) = self.command.take() {
            let _ = cancel.send(());
        }
        if let Some(cancel) = self.server.as_mut().and_then(|s| s.cancel.take()) {
            let _ = cancel.send(());
            // Give the server task a moment to kill the child before the runtime ends.
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }
}

fn on_off(b: bool) -> &'static str {
    if b {
        "on"
    } else {
        "off"
    }
}

/// The monitor's sampling loop: the OS numbers off the async threads, the
/// server's counters over HTTP, one [`monitor::Sample`] a second.
async fn monitor_loop(target: Arc<Mutex<MonitorTarget>>, tx: mpsc::UnboundedSender<Msg>) {
    let mut sampler = monitor::Sampler::default();
    // A server this screen did not start: its process, found once per URL.
    let mut found: Option<(String, Option<u32>)> = None;
    let mut last_url = String::new();
    loop {
        let t = target.lock().map(|t| t.clone()).unwrap_or_default();
        let url = t.conn.as_ref().map(|c| c.1.clone()).unwrap_or_default();
        if url != last_url {
            sampler.reset_server();
            last_url = url.clone();
        }
        let pid = match t.pid {
            Some(p) => Some(p),
            None if !url.is_empty() => match &found {
                Some((u, p)) if *u == url => *p,
                _ => {
                    let local = reqwest::Url::parse(&url)
                        .ok()
                        .filter(|u| matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "::1" | "[::1]")));
                    let port = local.and_then(|u| u.port_or_known_default());
                    let p = match port {
                        Some(port) => {
                            tokio::task::spawn_blocking(move || monitor::pid_on_port(port)).await.ok().flatten()
                        }
                        None => None,
                    };
                    found = Some((url.clone(), p));
                    p
                }
            },
            None => None,
        };
        let Ok((mut sample, back)) = tokio::task::spawn_blocking(move || {
            let s = sampler.system(pid);
            (s, sampler)
        })
        .await
        else {
            return;
        };
        sampler = back;
        if let Some((client, url, key)) = &t.conn {
            let mut req = client.get(format!("{url}/v1/tuerillm/status")).timeout(Duration::from_secs(2));
            if let Some(k) = key {
                req = req.bearer_auth(k);
            }
            if let Ok(r) = req.send().await {
                if let Ok(v) = r.json::<Value>().await {
                    if v.get("models").is_some() {
                        sample.server = Some(sampler.server(&v));
                    }
                }
            }
        }
        if tx.send(Msg::Monitor(sample)).is_err() {
            return;
        }
        tokio::time::sleep(monitor::PERIOD).await;
    }
}

/// The last `n` lines of a file (empty when it cannot be read).
fn tail(path: &Path, n: usize) -> String {
    let Ok(text) = std::fs::read(path) else { return String::new() };
    let text = String::from_utf8_lossy(&text);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// A server already running: a TueriDev Desktop session, else the configured local port.
async fn probe_server(c: &Config) -> Option<Conn> {
    if let Some((tls, url, key, label)) = discover_desktop_session(c).await {
        let client = tls.client(c).ok()?;
        let models = fetch_live_models(&client, &url, key.as_deref()).await.ok()?;
        return Some(Conn { tls, url, key, client, models, label });
    }
    let tls = ClientTls::default();
    let client = tls.client(c).ok()?;
    let url = default_local_url(c, c.server.port);
    let key = default_plain_key(c);
    let models = fetch_live_models(&client, &url, key.as_deref()).await.ok().filter(|m| !m.is_empty())?;
    Some(Conn { tls, url, key, client, models, label: String::new() })
}

/// Stream one chat reply into the loop.
async fn stream_reply(conn: Conn, body: Value, tx: mpsc::UnboundedSender<Msg>) {
    let t0 = Instant::now();
    let mut req = conn.client.post(format!("{}/v1/chat/completions", conn.url)).json(&body);
    if let Some(k) = &conn.key {
        req = req.bearer_auth(k);
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(Msg::ReplyError(format!("Request failed: {e}")));
            return;
        }
    };
    if !resp.status().is_success() {
        let st = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let _ = tx.send(Msg::ReplyError(format!("HTTP {st}: {text}")));
        return;
    }
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ttft: Option<Duration> = None;
    let mut chunks = 0usize;
    let mut usage: Option<Value> = None;
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else { break };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl) = buf.find('\n') {
            let line: String = buf.drain(..=nl).collect();
            let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
            if data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if v.get("usage").is_some_and(|u| !u.is_null()) {
                usage = v.get("usage").cloned();
            }
            if let Some(e) = v.get("error") {
                let _ =
                    tx.send(Msg::ReplyError(format!("Stream error: {}", e["message"].as_str().unwrap_or("unknown"))));
                return;
            }
            let Some(d) = v["choices"].get(0).map(|c| &c["delta"]) else { continue };
            let mut send = |reasoning: bool, text: &str| {
                ttft.get_or_insert_with(|| t0.elapsed());
                chunks += 1;
                let _ = tx.send(Msg::Reply { reasoning, text: text.to_owned() });
            };
            if let Some(r) = d["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
                send(true, r);
            }
            if let Some(t) = d["content"].as_str().filter(|s| !s.is_empty()) {
                send(false, t);
            }
            if let Some(calls) = d["tool_calls"].as_array() {
                for call in calls {
                    let name = call["function"]["name"].as_str().unwrap_or("");
                    if !name.is_empty() {
                        send(false, &format!("\n`⚙ tool: {name}`\n"));
                    }
                }
            }
        }
    }
    let wall = t0.elapsed();
    let ttft = ttft.unwrap_or(wall);
    let out = usage.as_ref().and_then(|u| u["completion_tokens"].as_u64()).map_or(chunks, |n| n as usize);
    let prompt = usage.as_ref().and_then(|u| u["prompt_tokens"].as_u64()).unwrap_or(0);
    let gen = wall.saturating_sub(ttft).as_secs_f64();
    let tps = if out > 1 && gen > 1e-4 { (out - 1) as f64 / gen } else { 0.0 };
    let stats = format!(
        "⚡ TTFT {:.0} ms · {:.1} tok/s · {prompt} → {out} tokens · {:.1}s",
        ttft.as_secs_f64() * 1e3,
        tps,
        wall.as_secs_f64()
    );
    let _ = tx.send(Msg::ReplyDone { stats });
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Format `/v1/tuerillm/status` into a copy-pasteable Desktop performance diagnostic report.
fn format_diag_report(url: &str, model_hint: &str, status: &Value) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(out, "### TueriLLM Desktop Diagnostics · `{}`", crate::update::CURRENT_VERSION);
    let _ = writeln!(out, "- **Server:** `{url}` · **OS/Arch:** `{}/{}`", std::env::consts::OS, std::env::consts::ARCH);
    let _ = writeln!(
        out,
        "- **Runtime:** running={} · waiting={} · kv={:.1}% · model=`{}`",
        status["running"].as_u64().unwrap_or(0),
        status["waiting"].as_u64().unwrap_or(0),
        status["kv_utilization"].as_f64().unwrap_or(0.0) * 100.0,
        if model_hint.is_empty() { "-" } else { model_hint },
    );

    let Some(engines) = status["engine"].as_object() else {
        let _ = writeln!(out, "\n*No engine report published yet.*");
        return out;
    };
    if engines.is_empty() {
        let _ = writeln!(out, "\n*No loaded backend reported.*");
        return out;
    }

    for (key, e) in engines {
        let _ = writeln!(out, "\n#### Engine: `{key}`");
        let path = e["path"].as_str().unwrap_or("-");
        let _ = writeln!(out, "- **Path:** `{path}`");
        let _ = writeln!(
            out,
            "- **Device:** `{}` ({}, UMA={}, budget={}, gpu={}, ram={}, ssd={})",
            e["device"].as_str().unwrap_or("-"),
            e["api"].as_str().unwrap_or("-"),
            e["uma"].as_bool().unwrap_or(false),
            format_gib(e["gpu_budget_bytes"].as_u64().unwrap_or(0)),
            format_gib(e["gpu_bytes"].as_u64().unwrap_or(0)),
            format_gib(e["ram_bytes"].as_u64().unwrap_or(0)),
            format_gib(e["ssd_bytes"].as_u64().unwrap_or(0)),
        );
        if let Some(note) = e["note"].as_str().filter(|s| !s.is_empty()) {
            let _ = writeln!(out, "- **Note:** {note}");
        }
        if let Some(fv) = e["file_views"].as_object() {
            let _ = writeln!(
                out,
                "- **File views:** chunks={} · mapped={} · no_copy={}",
                fv.get("chunks").and_then(Value::as_u64).unwrap_or(0),
                format_gib(fv.get("mapped_bytes").and_then(Value::as_u64).unwrap_or(0)),
                fv.get("no_copy").and_then(Value::as_bool).unwrap_or(false),
            );
        }
        if let Some(mm) = e["metal_mem"].as_object() {
            let _ = writeln!(
                out,
                "- **Metal mem:** no_copy={} · slab={} · wired={}",
                format_gib(mm.get("no_copy_bytes").and_then(Value::as_u64).unwrap_or(0)),
                format_gib(mm.get("slab_bytes").and_then(Value::as_u64).unwrap_or(0)),
                format_gib(mm.get("wired_bytes").and_then(Value::as_u64).unwrap_or(0)),
            );
        }
        if let Some(r) = e["residency"].as_object() {
            let _ = writeln!(
                out,
                "- **Residency:** {} · policy={} · stalls={} ({:.1} ms) · waves={} · cpu_experts={} · cpu_layers={}",
                r.get("plan").and_then(Value::as_str).unwrap_or("-"),
                r.get("policy").and_then(Value::as_str).unwrap_or("-"),
                r.get("stalls").and_then(Value::as_u64).unwrap_or(0),
                r.get("stall_ms").and_then(Value::as_f64).unwrap_or(0.0),
                r.get("waves").and_then(Value::as_u64).unwrap_or(0),
                r.get("cpu_experts").and_then(Value::as_u64).unwrap_or(0),
                r.get("cpu_layers").and_then(Value::as_u64).unwrap_or(0),
            );
            if let Some(hr) = r.get("hit_rate").and_then(Value::as_f64) {
                let _ = writeln!(
                    out,
                    "- **Expert cache:** hit_rate={:.1}% · pred_recall={:.1}% · uma_budget={}",
                    hr * 100.0,
                    r.get("pred_recall").and_then(Value::as_f64).unwrap_or(0.0) * 100.0,
                    format_gib(r.get("uma_budget_bytes").and_then(Value::as_u64).unwrap_or(0)),
                );
            }
        }

        let mut warnings: Vec<String> = Vec::new();
        if path.contains("per-op") || path == "CPU only" {
            warnings.push(format!("Engine is NOT on the single-command-buffer GPU graph (`{path}`)"));
        }
        if e["cpu_layers"].as_u64().unwrap_or(0) > 0 {
            warnings.push(format!("{} split MoE layer(s) have non-resident experts", e["cpu_layers"]));
        }

        if let Some(d) = e["diagnostics"].as_object() {
            if let Some(a) = d.get("adapter").and_then(Value::as_object) {
                let _ = writeln!(
                    out,
                    "- **Adapter limits:** driver=`{}` ({}) · max_buf={} · max_bind={} · est_bw={:.0} GB/s",
                    a.get("driver").and_then(Value::as_str).unwrap_or("-"),
                    a.get("driver_info").and_then(Value::as_str).unwrap_or("-"),
                    format_gib(a.get("max_buffer_size").and_then(Value::as_u64).unwrap_or(0)),
                    format_gib(a.get("max_storage_binding_size").and_then(Value::as_u64).unwrap_or(0)),
                    a.get("estimated_bandwidth_gbs").and_then(Value::as_f64).unwrap_or(0.0),
                );
            }
            if let Some(f) = d.get("features").and_then(Value::as_object) {
                let sg_sup = f.get("subgroups_supported").and_then(Value::as_bool).unwrap_or(false);
                let sg_act = f.get("subgroups_active").and_then(Value::as_bool).unwrap_or(false);
                let tq = f.get("timestamp_query").and_then(Value::as_bool).unwrap_or(false);
                let _ = writeln!(out, "- **Features:** subgroups={sg_act} (supported={sg_sup}) · timestamp_query={tq}");
                if !sg_act {
                    warnings.push(
                        "Subgroup (`subgroupAdd`) kernels are INACTIVE; decode uses slower barrier-tree fallback"
                            .into(),
                    );
                }
            }
            if let Some(m) = d.get("model").and_then(Value::as_object) {
                let _ = writeln!(
                    out,
                    "- **Model:** arch=`{}` · layers={} · hidden={} · experts={} (top-{}) · loops={} · ctx={} · vocab={}",
                    m.get("arch").and_then(Value::as_str).unwrap_or("-"),
                    m.get("n_layers").and_then(Value::as_u64).unwrap_or(0),
                    m.get("hidden").and_then(Value::as_u64).unwrap_or(0),
                    m.get("n_experts").and_then(Value::as_u64).unwrap_or(0),
                    m.get("top_k").and_then(Value::as_u64).unwrap_or(0),
                    m.get("n_loops").and_then(Value::as_u64).unwrap_or(1),
                    m.get("ctx_len").and_then(Value::as_u64).unwrap_or(0),
                    m.get("vocab").and_then(Value::as_u64).unwrap_or(0),
                );
            }
            if let Some(t) = d.get("tuning").and_then(Value::as_object) {
                let _ = writeln!(
                    out,
                    "- **Tuning:** prefill_chunk={} · loop_draft={} · drafter=`{}` · cpu_overlap={}",
                    t.get("prefill_chunk").and_then(Value::as_u64).unwrap_or(0),
                    t.get("loop_draft").and_then(Value::as_bool).unwrap_or(false),
                    t.get("drafter").and_then(Value::as_str).unwrap_or("none"),
                    t.get("cpu_overlap").and_then(Value::as_bool).unwrap_or(false),
                );
            }
            if let Some(p) = d.get("profile").and_then(Value::as_object) {
                let _ = writeln!(
                    out,
                    "\n**Step timing** (env=`{}`):",
                    p.get("profile_env").and_then(Value::as_str).unwrap_or("off")
                );
                let _ = writeln!(
                    out,
                    "- Decode: steps={} · avg={:.1} ms/tok ({:.1} tok/s) · last={:.1} ms · dispatches={} · submits={} · polls={} · gpu_wait={:.1} ms · host_turn={:.1} ms · cpu_experts={:.1} ms",
                    p.get("decode_steps").and_then(Value::as_u64).unwrap_or(0),
                    p.get("decode_avg_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("decode_avg_tok_s").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("decode_last_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("decode_last_dispatches").and_then(Value::as_u64).unwrap_or(0),
                    p.get("decode_last_submits").and_then(Value::as_u64).unwrap_or(0),
                    p.get("decode_last_polls").and_then(Value::as_u64).unwrap_or(0),
                    p.get("decode_last_gpu_wait_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("decode_last_host_turn_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("decode_last_cpu_experts_ms").and_then(Value::as_f64).unwrap_or(0.0),
                );
                let _ = writeln!(
                    out,
                    "- Prefill: steps={} · tokens={} · avg={:.1} tok/s · last={} tok in {:.1} ms ({:.1} tok/s)",
                    p.get("prefill_steps").and_then(Value::as_u64).unwrap_or(0),
                    p.get("prefill_tokens").and_then(Value::as_u64).unwrap_or(0),
                    p.get("prefill_avg_tok_s").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("prefill_last_tokens").and_then(Value::as_u64).unwrap_or(0),
                    p.get("prefill_last_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    p.get("prefill_last_tok_s").and_then(Value::as_f64).unwrap_or(0.0),
                );
                if p.get("decode_last_cpu_experts_ms").and_then(Value::as_f64).unwrap_or(0.0) > 1.0 {
                    warnings.push("Last decode step spent >1 ms running CPU experts".into());
                }
                if p.get("decode_last_host_turn_ms").and_then(Value::as_f64).unwrap_or(0.0) > 5.0 {
                    warnings.push("Last decode step spent >5 ms in host_turn/readback".into());
                }
                if p.get("decode_last_submits").and_then(Value::as_u64).unwrap_or(0) > 4 {
                    warnings.push(format!(
                        "High GPU submit count per decode step ({}); graph splitting or per-op fallback",
                        p["decode_last_submits"]
                    ));
                }
            }
            if let Some(qs) = d.get("quants").and_then(Value::as_array).filter(|a| !a.is_empty()) {
                let _ = writeln!(out, "\n| Quant | Tensors | Size | Kernel |");
                let _ = writeln!(out, "|---|---:|---:|---|");
                for q in qs {
                    let ty = q["type"].as_str().unwrap_or("-");
                    let k = q["kernel"].as_str().unwrap_or("-");
                    let cnt = q["tensors"].as_u64().unwrap_or(0);
                    let bytes = q["bytes"].as_u64().unwrap_or(0);
                    let _ = writeln!(out, "| `{ty}` | {cnt} | {} | `{k}` |", format_gib(bytes));
                    if k == "cpu" {
                        warnings.push(format!("`{ty}` ({cnt} tensors, {}) is running on CPU", format_gib(bytes)));
                    } else if k == "tree" && bytes >= (16u64 << 20) {
                        warnings.push(format!(
                            "`{ty}` ({cnt} tensors, {}) is using barrier-tree fallback instead of subgroup",
                            format_gib(bytes)
                        ));
                    }
                }
            }
            if let Some(ks) = d.get("kernels").and_then(Value::as_object) {
                let _ = writeln!(
                    out,
                    "\n**Kernel GPU timings** (calls={} · tokens={} · {:.1} ms/tok · dispatches={:.0}/tok):",
                    ks.get("calls").and_then(Value::as_u64).unwrap_or(0),
                    ks.get("tokens").and_then(Value::as_u64).unwrap_or(0),
                    ks.get("wall_ms_per_tok").and_then(Value::as_f64).unwrap_or(0.0),
                    ks.get("dispatches_per_tok").and_then(Value::as_f64).unwrap_or(0.0),
                );
                if let Some(top) = ks.get("top_kernels").and_then(Value::as_array) {
                    let _ = writeln!(out, "\n| Kernel | x/tok | ms/tok | % | avg us |");
                    let _ = writeln!(out, "|---|---:|---:|---:|---:|");
                    for row in top {
                        let _ = writeln!(
                            out,
                            "| `{}` | {:.0} | {:.3} | {:.1}% | {:.1} |",
                            row["kernel"].as_str().unwrap_or("-"),
                            row["dispatches_per_tok"].as_f64().unwrap_or(0.0),
                            row["ms_per_tok"].as_f64().unwrap_or(0.0),
                            row["pct"].as_f64().unwrap_or(0.0),
                            row["avg_us"].as_f64().unwrap_or(0.0),
                        );
                    }
                }
            } else {
                let _ = writeln!(
                    out,
                    "\n*Per-kernel GPU timestamps are off. For a full kernel table, restart with `TLLM_WGPU_PROFILE=kernels tllm`.*"
                );
            }
        }
        if !warnings.is_empty() {
            let _ = writeln!(out, "\n**Potential issues:**");
            for w in warnings {
                let _ = writeln!(out, "- {w}");
            }
        }
    }
    let _ = writeln!(out, "\n*Tip: run `/diag save` to write this report to `tuerillm-diag.md`.*");
    out
}

#[cfg(test)]
mod diag_tests {
    use super::*;

    #[test]
    fn diag_report_renders_sections_and_flags_issues() {
        let status = serde_json::json!({
            "running": 1,
            "waiting": 0,
            "kv_utilization": 0.12,
            "engine": {
                "inkling.gguf": {
                    "path": "GPU graph (file-mapped, unified memory)",
                    "device": "Apple M4",
                    "api": "Metal",
                    "uma": true,
                    "gpu_budget_bytes": 11u64 << 30,
                    "gpu_bytes": 9u64 << 30,
                    "ram_bytes": 1u64 << 30,
                    "ssd_bytes": 0u64,
                    "cpu_layers": 0,
                    "diagnostics": {
                        "adapter": { "driver": "Metal", "driver_info": "macOS", "max_buffer_size": 8u64 << 30, "max_storage_binding_size": 4u64 << 30, "estimated_bandwidth_gbs": 120.0 },
                        "features": { "subgroups_supported": true, "subgroups_active": false, "timestamp_query": true },
                        "model": { "arch": "inkling2_loop", "n_layers": 24, "hidden": 1536, "n_experts": 64, "top_k": 8, "n_loops": 1, "ctx_len": 32768, "vocab": 100000 },
                        "tuning": { "prefill_chunk": 128, "loop_draft": false, "drafter": "none", "cpu_overlap": false },
                        "quants": [
                            { "type": "IQ3S", "tensors": 48, "bytes": 6u64 << 30, "kernel": "tree" },
                            { "type": "Q2_0", "tensors": 48, "bytes": 3u64 << 30, "kernel": "subgroup" }
                        ],
                        "profile": {
                            "profile_env": "off",
                            "decode_steps": 100, "decode_avg_ms": 150.0, "decode_avg_tok_s": 6.7,
                            "decode_last_ms": 148.0, "decode_last_dispatches": 412, "decode_last_submits": 1, "decode_last_polls": 1,
                            "decode_last_gpu_wait_ms": 140.0, "decode_last_host_turn_ms": 0.0, "decode_last_cpu_experts_ms": 0.0,
                            "prefill_steps": 1, "prefill_tokens": 200, "prefill_avg_tok_s": 85.0,
                            "prefill_last_tokens": 200, "prefill_last_ms": 2350.0, "prefill_last_tok_s": 85.0
                        },
                        "kernels": null
                    }
                }
            }
        });
        let md = format_diag_report("http://127.0.0.1:8080", "inkling-2-mini", &status);
        assert!(md.contains("Apple M4"));
        assert!(md.contains("| `IQ3S` | 48 |"));
        assert!(md.contains("subgroups=false"));
        assert!(md.contains("barrier-tree fallback"));
        assert!(md.contains("TLLM_WGPU_PROFILE=kernels tllm"));
        assert!(md.contains("412"));
    }
}
