//! THE SCREEN'S STATE — a pure state machine, as in TueriDev's `tui/state.rs`:
//! keys go in, [`Effect`]s (what the session must do) come out, and the
//! transcript is laid out into rows for [`super::view::draw`]. Nothing here
//! touches the network, a process or the terminal.

use std::cell::RefCell;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};

use super::ansi::{self, Runs};
use super::cells;
use super::commands::{self, Command};
use super::markdown::{self, Emph};
use super::menu_bar::{self, MenuAction, MenuRun, MENUS};

/// How serious a notice is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Ok,
    Warn,
    Error,
}

/// One item of the transcript.
#[derive(Debug, Clone)]
pub enum Entry {
    /// What the person sent.
    User(String),
    /// A model's reply (streaming until `streaming` is false).
    Assistant {
        model: String,
        reasoning: String,
        content: String,
        streaming: bool,
        stats: String,
        /// How long the model thought (set once its answer starts, or when it ends).
        thought_for: Option<std::time::Duration>,
    },
    /// A command's output: finished lines, the unfinished last line (a progress bar), and how it ended.
    Output {
        title: String,
        lines: Vec<Runs>,
        partial: String,
        carry: Style,
        running: bool,
        status: String,
    },
    Notice(Level, String),
    /// Markdown the screen writes itself (help, welcome, status JSON).
    Markdown(String),
}

/// Rows as (style, text) runs.
pub type Row = Vec<(Style, String)>;

/// A list to choose from, drawn under the input.
#[derive(Debug, Clone)]
pub struct Picker {
    pub title: String,
    /// (label, hint, value)
    pub items: Vec<(String, String, String)>,
    pub at: usize,
    pub purpose: Purpose,
}

/// What a picker's choice is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// A model source to start a server with.
    Serve,
    /// A served model to chat with.
    Model,
}

/// What the session must do after a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    /// A line was sent: a slash command or a chat message.
    Submit(String),
    /// Stop the reply or command in progress.
    Stop,
    Quit,
    Picked(Purpose, String),
}

/// What is in progress (drawn as the working indicator).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Busy {
    Reply,
    Command(String),
    Loading(String),
}

/// Where each part of the screen is.
#[derive(Debug, Clone, Copy, Default)]
pub struct Areas {
    pub header: Rect,
    pub conversation: Rect,
    pub scroll_bar: Rect,
    pub monitor: Rect,
    pub activity: Rect,
    pub rule: Rect,
    pub input: Rect,
    pub rule_below: Rect,
    pub panel: Rect,
    pub status: Rect,
}

pub const MAX_INPUT_ROWS: usize = 6;
/// Lines of the thinking shown while it streams (collapsed view).
pub const THINKING_TAIL_ROWS: usize = 6;
pub const MAX_PANEL_ROWS: usize = 10;

pub struct Theme {
    pub user: Style,
    pub accent: Style,
    pub muted: Style,
    pub success: Style,
    pub warning: Style,
    pub error: Style,
    pub heading: Style,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            user: Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            accent: Style::default().fg(Color::Cyan),
            muted: Style::default().add_modifier(Modifier::DIM),
            success: Style::default().fg(Color::Green),
            warning: Style::default().fg(Color::Yellow),
            error: Style::default().fg(Color::Red),
            heading: Style::default().fg(Color::LightCyan).add_modifier(Modifier::BOLD),
        }
    }
}

/// The transcript laid out at one width, entry by entry, so a frame re-wraps
/// only what changed (the reply streaming in).
#[derive(Default)]
struct RowCache {
    width: usize,
    entries: Vec<(u64, Vec<Row>)>,
}

pub struct App {
    pub entries: Vec<Entry>,
    versions: Vec<u64>,
    next_version: u64,
    cache: RefCell<RowCache>,
    pub input: String,
    /// Char index into `input`.
    pub cursor: usize,
    history: Vec<String>,
    history_at: Option<usize>,
    /// The conversation's top row while scrolled back; `None` follows the newest output.
    pub anchor: Option<usize>,
    pub open_menu: Option<(usize, usize)>,
    pub picker: Option<Picker>,
    slash_at: usize,
    pub busy: Option<Busy>,
    pub busy_since: std::time::Instant,
    pub size: (u16, u16),
    pub theme: Theme,
    pub hint: String,
    // What the status line and the bar show.
    pub mode: String,
    pub model: String,
    pub server: String,
    pub version: String,
    pub update: Option<String>,
    pub activity: String,
    /// Ctrl+O: the model's thinking shown in full instead of one line.
    pub expand_thinking: bool,
    /// The live system monitor panel (Monitor ▸ System monitor), when on.
    pub monitor: Option<super::monitor::Panel>,
}

impl App {
    pub fn new(size: (u16, u16)) -> Self {
        Self {
            entries: Vec::new(),
            versions: Vec::new(),
            next_version: 1,
            cache: RefCell::new(RowCache::default()),
            input: String::new(),
            cursor: 0,
            history: Vec::new(),
            history_at: None,
            anchor: None,
            open_menu: None,
            picker: None,
            slash_at: 0,
            busy: None,
            busy_since: std::time::Instant::now(),
            size,
            theme: Theme::default(),
            hint: String::new(),
            mode: String::new(),
            model: String::new(),
            server: String::new(),
            version: String::new(),
            update: None,
            activity: String::new(),
            expand_thinking: false,
            monitor: None,
        }
    }

    /// Ctrl+O and `/expand`: thinking shown in full or folded to one line.
    pub fn toggle_thinking(&mut self) {
        self.expand_thinking = !self.expand_thinking;
        // How finished replies look changed: lay every entry out again.
        self.cache.borrow_mut().entries.clear();
        self.hint = if self.expand_thinking {
            "Thinking expanded · Ctrl+O to collapse".into()
        } else {
            "Thinking collapsed · Ctrl+O to expand".into()
        };
    }

    // ── The transcript ──────────────────────────────────────────────────────

    fn bump(&mut self) -> u64 {
        self.next_version += 1;
        self.next_version
    }

    /// Add an entry; returns its index.
    pub fn push(&mut self, entry: Entry) -> usize {
        let v = self.bump();
        self.entries.push(entry);
        self.versions.push(v);
        self.entries.len() - 1
    }

    pub fn notice(&mut self, level: Level, text: impl Into<String>) {
        self.push(Entry::Notice(level, text.into()));
    }

    /// Change entry `i` in place (it is laid out again on the next frame).
    pub fn edit(&mut self, i: usize, f: impl FnOnce(&mut Entry)) {
        if i < self.entries.len() {
            f(&mut self.entries[i]);
            self.versions[i] = self.bump();
        }
    }

    pub fn clear_transcript(&mut self) {
        self.entries.clear();
        self.versions.clear();
        self.anchor = None;
    }

    /// Append raw output text (may hold several lines, `\r` progress frames, ANSI colors).
    pub fn output_append(&mut self, i: usize, chunk: &str) {
        self.edit(i, |e| {
            if let Entry::Output { lines, partial, carry, .. } = e {
                partial.push_str(chunk);
                while let Some(nl) = partial.find('\n') {
                    let line: String = partial.drain(..=nl).collect();
                    let (runs, end) = ansi::parse_line(line.trim_end_matches('\n'), *carry);
                    *carry = end;
                    lines.push(runs);
                }
            }
        });
    }

    pub fn output_finish(&mut self, i: usize, status: String) {
        self.edit(i, |e| {
            if let Entry::Output { lines, partial, carry, running, status: st, .. } = e {
                if !partial.is_empty() {
                    let (runs, _) = ansi::parse_line(partial, *carry);
                    lines.push(runs);
                    partial.clear();
                }
                *running = false;
                *st = status;
            }
        });
    }

    fn emph_style(&self, emph: Emph) -> Style {
        let t = &self.theme;
        match emph {
            Emph::Plain => Style::default(),
            Emph::Bold => Style::default().add_modifier(Modifier::BOLD),
            Emph::Italic => Style::default().add_modifier(Modifier::ITALIC),
            Emph::Code => t.accent,
            Emph::Heading => t.heading,
            Emph::Fence | Emph::Quiet => t.muted,
            Emph::Link => Style::default().add_modifier(Modifier::UNDERLINED),
        }
    }

    /// Markdown as rows `width` wide, indented by `indent`.
    fn markdown_rows(&self, text: &str, streaming: bool, width: usize, indent: usize) -> Vec<Row> {
        let inner = width.saturating_sub(indent).max(10);
        let mut out = Vec::new();
        for line in markdown::render_at(text, streaming, inner) {
            let hang = list_hang(&line);
            let styled: Row = line.into_iter().map(|(e, t)| (self.emph_style(e), t)).collect();
            for mut row in markdown::wrap_styled(&styled, inner, hang, Style::default()) {
                if indent > 0 {
                    row.insert(0, (Style::default(), " ".repeat(indent)));
                }
                out.push(row);
            }
        }
        out
    }

    fn plain_rows(text: &str, style: Style, width: usize, first: &str, rest: &str, lead: Style) -> Vec<Row> {
        let inner = width.saturating_sub(cells::width(first)).max(10);
        let mut out = Vec::new();
        for (n, line) in text.split('\n').enumerate() {
            let runs: Row = vec![(style, line.to_owned())];
            for (m, row) in markdown::wrap_styled(&runs, inner, 0, Style::default()).into_iter().enumerate() {
                let prefix = if n == 0 && m == 0 { first } else { rest };
                let mut r = vec![(lead, prefix.to_owned())];
                r.extend(row);
                out.push(r);
            }
        }
        out
    }

    /// One entry's rows (a blank row before it, except the first).
    fn entry_rows(&self, i: usize, width: usize) -> Vec<Row> {
        let t = &self.theme;
        let mut rows: Vec<Row> = if i == 0 { Vec::new() } else { vec![Vec::new()] };
        match &self.entries[i] {
            Entry::User(text) => rows.extend(Self::plain_rows(text, Style::default(), width, "› ", "  ", t.user)),
            Entry::Assistant { model, reasoning, content, streaming, stats, thought_for } => {
                rows.push(vec![
                    (t.success, "● ".into()),
                    (Style::default().add_modifier(Modifier::BOLD), model.clone()),
                ]);
                let reasoning = reasoning.trim();
                if !reasoning.is_empty() {
                    rows.extend(self.thinking_rows(reasoning, *streaming && content.is_empty(), *thought_for, width));
                    if !content.is_empty() {
                        rows.push(Vec::new());
                    }
                }
                if !content.is_empty() {
                    rows.extend(self.markdown_rows(content, *streaming, width, 2));
                } else if *streaming && reasoning.is_empty() {
                    rows.push(vec![(t.muted, "  …".into())]);
                }
                if !stats.is_empty() {
                    rows.push(vec![(t.muted, format!("  {stats}"))]);
                }
            }
            Entry::Output { title, lines, partial, carry, running, status } => {
                let (dot, dot_style) = if *running {
                    ("⏺ ", t.accent)
                } else if status.is_empty() || status == "ok" {
                    ("⏺ ", t.success)
                } else {
                    ("⏺ ", t.error)
                };
                let mut head =
                    vec![(dot_style, dot.into()), (Style::default().add_modifier(Modifier::BOLD), title.clone())];
                if !status.is_empty() && status != "ok" {
                    head.push((t.error, format!("  ({status})")));
                }
                rows.push(head);
                let inner = width.saturating_sub(2).max(10);
                let live = (!partial.is_empty()).then(|| ansi::parse_line(partial, *carry).0);
                for line in lines.iter().chain(live.iter()) {
                    for mut row in markdown::wrap_styled(line, inner, 0, Style::default()) {
                        row.insert(0, (Style::default(), "  ".into()));
                        rows.push(row);
                    }
                }
            }
            Entry::Notice(level, text) => {
                let (lead, style) = match level {
                    Level::Info => ("· ", t.muted),
                    Level::Ok => ("✓ ", t.success),
                    Level::Warn => ("! ", t.warning),
                    Level::Error => ("✗ ", t.error),
                };
                rows.extend(Self::plain_rows(text, style, width, lead, "  ", style.add_modifier(Modifier::BOLD)));
            }
            Entry::Markdown(text) => rows.extend(self.markdown_rows(text, false, width, 0)),
        }
        rows
    }

    /// The thinking block, as TueriDev shows it: while the model is still
    /// thinking, a header and the newest lines streaming in; once it answers,
    /// one folded line (`Ctrl+O` shows it all).
    fn thinking_rows(
        &self,
        reasoning: &str,
        live: bool,
        thought_for: Option<std::time::Duration>,
        width: usize,
    ) -> Vec<Row> {
        let t = &self.theme;
        let body = t.muted.add_modifier(Modifier::ITALIC);
        let key = if self.expand_thinking { "Ctrl+O to collapse" } else { "Ctrl+O to expand" };
        let head = if live {
            format!("✻ Thinking… ({key})")
        } else {
            let secs = thought_for.map(|d| format!(" for {}", fmt_secs(d))).unwrap_or_default();
            let words = reasoning.split_whitespace().count();
            format!("✻ Thought{secs} · {words} words ({key})")
        };
        let mut out = vec![vec![(Style::default(), "  ".into()), (t.accent.add_modifier(Modifier::ITALIC), head)]];
        if self.expand_thinking {
            out.extend(Self::plain_rows(reasoning, body, width, "  │ ", "  │ ", t.muted));
        } else if live {
            let all = Self::plain_rows(reasoning, body, width, "  │ ", "  │ ", t.muted);
            let skip = all.len().saturating_sub(THINKING_TAIL_ROWS);
            out.extend(all.into_iter().skip(skip));
        }
        out
    }

    /// All rows at `width`, re-laying out only entries that changed.
    fn with_rows<R>(&self, width: usize, f: impl FnOnce(&[(u64, Vec<Row>)]) -> R) -> R {
        let mut cache = self.cache.borrow_mut();
        if cache.width != width {
            cache.width = width;
            cache.entries.clear();
        }
        cache.entries.truncate(self.entries.len());
        for i in 0..self.entries.len() {
            let v = self.versions[i];
            if cache.entries.get(i).is_some_and(|(cv, _)| *cv == v) {
                continue;
            }
            let rows = self.entry_rows(i, width);
            if i < cache.entries.len() {
                cache.entries[i] = (v, rows);
            } else {
                cache.entries.push((v, rows));
            }
        }
        f(&cache.entries)
    }

    pub fn row_count(&self, width: usize) -> usize {
        self.with_rows(width, |e| e.iter().map(|(_, r)| r.len()).sum())
    }

    /// The rows from `top`, at most `height`.
    pub fn visible_rows(&self, width: usize, top: usize, height: usize) -> Vec<Row> {
        self.with_rows(width, |entries| {
            entries.iter().flat_map(|(_, r)| r.iter()).skip(top).take(height).cloned().collect()
        })
    }

    /// The conversation's top row now.
    pub fn top(&self) -> usize {
        let a = self.areas();
        let total = self.row_count(usize::from(a.conversation.width));
        let max_top = total.saturating_sub(usize::from(a.conversation.height));
        self.anchor.map_or(max_top, |t| t.min(max_top))
    }

    fn scroll(&mut self, delta: isize) {
        let a = self.areas();
        let total = self.row_count(usize::from(a.conversation.width));
        let max_top = total.saturating_sub(usize::from(a.conversation.height));
        let top = self.top() as isize + delta;
        let top = top.clamp(0, max_top as isize) as usize;
        self.anchor = (top < max_top).then_some(top);
    }

    // ── Layout ──────────────────────────────────────────────────────────────

    /// The slash commands matching a `/word` being typed (none once a space is typed).
    pub fn slash_menu(&self) -> Vec<&'static Command> {
        match self.input.strip_prefix('/') {
            Some(word) if !word.contains(char::is_whitespace) && self.picker.is_none() => commands::matching(word),
            _ => Vec::new(),
        }
    }

    pub fn slash_selected(&self, len: usize) -> usize {
        self.slash_at.min(len.saturating_sub(1))
    }

    fn panel_rows(&self) -> usize {
        if let Some(p) = &self.picker {
            return (p.items.len() + 1).min(MAX_PANEL_ROWS);
        }
        self.slash_menu().len().min(MAX_PANEL_ROWS)
    }

    pub fn input_rows(&self) -> usize {
        let w = usize::from(self.size.0);
        input_view(&self.input, self.cursor, w, MAX_INPUT_ROWS).total.clamp(1, MAX_INPUT_ROWS)
    }

    pub fn areas(&self) -> Areas {
        let (w, h) = self.size;
        let mut y = h;
        let mut take = |n: u16| {
            let n = n.min(y.saturating_sub(1));
            y -= n;
            Rect::new(0, y, w, n)
        };
        let status = take(1);
        let panel = take(self.panel_rows() as u16);
        let rule_below = take(1);
        let input = take(self.input_rows() as u16);
        let rule = take(1);
        let activity = take(u16::from(self.busy.is_some()));
        let monitor = take(self.monitor.as_ref().map_or(0, |m| m.rows() as u16).min(h.saturating_sub(10)));
        let header = Rect::new(0, 0, w, 1.min(h));
        let conv_h = monitor.y.saturating_sub(1);
        let conversation = Rect::new(0, 1, w.saturating_sub(1), conv_h);
        let scroll_bar = Rect::new(w.saturating_sub(1), 1, 1.min(w), conv_h);
        Areas { header, conversation, scroll_bar, monitor, activity, rule, input, rule_below, panel, status }
    }

    // ── Input ───────────────────────────────────────────────────────────────

    fn byte_at(&self, char_idx: usize) -> usize {
        self.input.char_indices().nth(char_idx).map_or(self.input.len(), |(b, _)| b)
    }

    pub fn insert(&mut self, text: &str) {
        let at = self.byte_at(self.cursor);
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        self.input.insert_str(at, &text);
        self.cursor += text.chars().count();
        self.slash_at = 0;
    }

    pub fn set_input(&mut self, text: &str) {
        self.input = text.to_owned();
        self.cursor = text.chars().count();
        self.slash_at = 0;
    }

    fn take_input(&mut self) -> String {
        let line = std::mem::take(&mut self.input);
        self.cursor = 0;
        self.history_at = None;
        if !line.trim().is_empty() && self.history.last() != Some(&line) {
            self.history.push(line.clone());
        }
        line
    }

    fn recall(&mut self, step: isize) {
        if self.history.is_empty() {
            return;
        }
        let n = self.history.len();
        let at = match (self.history_at, step) {
            (None, s) if s < 0 => n - 1,
            (None, _) => return,
            (Some(i), s) if s < 0 => i.saturating_sub(1),
            (Some(i), _) if i + 1 >= n => {
                self.history_at = None;
                self.set_input("");
                return;
            }
            (Some(i), _) => i + 1,
        };
        self.history_at = Some(at);
        let text = self.history[at].clone();
        self.set_input(&text);
    }

    fn delete_word_back(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let mut i = self.cursor;
        while i > 0 && chars[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !chars[i - 1].is_whitespace() {
            i -= 1;
        }
        let (a, b) = (self.byte_at(i), self.byte_at(self.cursor));
        self.input.replace_range(a..b, "");
        self.cursor = i;
    }

    // ── Menus ───────────────────────────────────────────────────────────────

    fn choose_menu_item(&mut self, menu: usize, at: usize) -> Option<Effect> {
        self.open_menu = None;
        let item = MENUS[menu].items[at];
        match item.run {
            MenuRun::Command(line) => Some(Effect::Submit(line.to_owned())),
            MenuRun::Compose(line) => {
                self.set_input(line);
                None
            }
            MenuRun::Action(MenuAction::StopRun) => Some(Effect::Stop),
            MenuRun::Action(MenuAction::ScrollTop) => {
                self.anchor = Some(0);
                None
            }
            MenuRun::Action(MenuAction::ScrollBottom) => {
                self.anchor = None;
                None
            }
        }
    }

    fn first_item(menu: usize) -> usize {
        menu_bar::step_item(menu, MENUS[menu].items.len() - 1, 1)
    }

    fn menu_key(&mut self, key: &KeyEvent, menu: usize, at: usize) -> Option<Effect> {
        let n = MENUS.len();
        match key.code {
            KeyCode::Esc | KeyCode::F(10) => self.open_menu = None,
            KeyCode::Left => {
                let m = (menu + n - 1) % n;
                self.open_menu = Some((m, Self::first_item(m)));
            }
            KeyCode::Right => {
                let m = (menu + 1) % n;
                self.open_menu = Some((m, Self::first_item(m)));
            }
            KeyCode::Up => self.open_menu = Some((menu, menu_bar::step_item(menu, at, -1))),
            KeyCode::Down => self.open_menu = Some((menu, menu_bar::step_item(menu, at, 1))),
            KeyCode::Enter => return self.choose_menu_item(menu, at),
            KeyCode::Char(c) if key.modifiers.contains(KeyModifiers::ALT) => {
                self.open_by_letter(c);
            }
            KeyCode::Char(c) => {
                let c = c.to_ascii_lowercase();
                if let Some(i) = MENUS[menu]
                    .items
                    .iter()
                    .position(|it| !it.is_separator() && menu_bar::mnemonic(it.label) == Some(c))
                {
                    return self.choose_menu_item(menu, i);
                }
            }
            _ => {}
        }
        None
    }

    fn open_by_letter(&mut self, c: char) -> bool {
        let c = c.to_ascii_lowercase();
        if let Some(m) = MENUS.iter().position(|m| menu_bar::mnemonic(m.title) == Some(c)) {
            self.open_menu = Some((m, Self::first_item(m)));
            return true;
        }
        false
    }

    // ── Keys ────────────────────────────────────────────────────────────────

    pub fn key(&mut self, key: KeyEvent) -> Option<Effect> {
        self.hint.clear();
        if let Some((menu, at)) = self.open_menu {
            return self.menu_key(&key, menu, at);
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        if let Some(p) = &mut self.picker {
            let len = p.items.len();
            match key.code {
                KeyCode::Up => p.at = (p.at + len - 1) % len.max(1),
                KeyCode::Down => p.at = (p.at + 1) % len.max(1),
                KeyCode::PageUp => p.at = p.at.saturating_sub(MAX_PANEL_ROWS - 1),
                KeyCode::PageDown => p.at = (p.at + MAX_PANEL_ROWS - 1).min(len.saturating_sub(1)),
                KeyCode::Enter => {
                    let p = self.picker.take()?;
                    let value = p.items.get(p.at)?.2.clone();
                    return Some(Effect::Picked(p.purpose, value));
                }
                KeyCode::Esc => self.picker = None,
                KeyCode::Char('c') if ctrl => self.picker = None,
                _ => {}
            }
            return None;
        }

        match key.code {
            KeyCode::F(10) => {
                self.open_menu = Some((0, Self::first_item(0)));
            }
            KeyCode::Char(c) if alt && !ctrl => {
                if !self.open_by_letter(c) {
                    self.insert(&c.to_string());
                }
            }
            KeyCode::Char('d') if ctrl => {
                if self.input.is_empty() {
                    return Some(Effect::Quit);
                }
                let at = self.byte_at(self.cursor);
                if at < self.input.len() {
                    self.input.remove(at);
                }
            }
            KeyCode::Char('c') if ctrl => {
                if self.busy.is_some() {
                    return Some(Effect::Stop);
                }
                if self.input.is_empty() {
                    self.hint = "Ctrl+D or /exit quits".into();
                }
                self.set_input("");
            }
            KeyCode::Char('j') if ctrl => self.insert("\n"),
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Char('e') if ctrl => self.cursor = self.input.chars().count(),
            KeyCode::Char('u') if ctrl => {
                let at = self.byte_at(self.cursor);
                self.input.replace_range(..at, "");
                self.cursor = 0;
            }
            KeyCode::Char('k') if ctrl => {
                let at = self.byte_at(self.cursor);
                self.input.truncate(at);
            }
            KeyCode::Char('w') if ctrl => self.delete_word_back(),
            KeyCode::Char('l') if ctrl => self.anchor = None,
            KeyCode::Char('o') if ctrl => self.toggle_thinking(),
            KeyCode::Char(c) if !ctrl => self.insert(&c.to_string()),
            KeyCode::Enter if alt || key.modifiers.contains(KeyModifiers::SHIFT) => self.insert("\n"),
            KeyCode::Enter => {
                let menu = self.slash_menu();
                if !menu.is_empty() {
                    let c = menu[self.slash_selected(menu.len())];
                    // A command that needs arguments is completed (its usage in the hint); others run.
                    if c.args.starts_with('<') {
                        self.set_input(&format!("/{} ", c.name));
                        self.hint = format!("/{} {}", c.name, c.args);
                        return None;
                    }
                    self.set_input(&format!("/{}", c.name));
                }
                let line = self.take_input();
                if line.trim().is_empty() {
                    return None;
                }
                self.anchor = None;
                return Some(Effect::Submit(line));
            }
            KeyCode::Tab => {
                let menu = self.slash_menu();
                if !menu.is_empty() {
                    let c = menu[self.slash_selected(menu.len())];
                    let sep = if c.args.is_empty() { "" } else { " " };
                    self.set_input(&format!("/{}{sep}", c.name));
                }
            }
            KeyCode::Esc => {
                if self.busy.is_some() {
                    return Some(Effect::Stop);
                }
                if self.input.starts_with('/') {
                    self.set_input("");
                }
            }
            KeyCode::Backspace => {
                if alt || ctrl {
                    self.delete_word_back();
                } else if self.cursor > 0 {
                    let (a, b) = (self.byte_at(self.cursor - 1), self.byte_at(self.cursor));
                    self.input.replace_range(a..b, "");
                    self.cursor -= 1;
                }
                self.slash_at = 0;
            }
            KeyCode::Delete => {
                let at = self.byte_at(self.cursor);
                if at < self.input.len() {
                    self.input.remove(at);
                }
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.input.chars().count()),
            KeyCode::Home if ctrl => self.anchor = Some(0),
            KeyCode::End if ctrl => self.anchor = None,
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.chars().count(),
            KeyCode::Up => {
                let n = self.slash_menu().len();
                if n > 0 {
                    self.slash_at = (self.slash_selected(n) + n - 1) % n;
                } else if !self.input.contains('\n') {
                    self.recall(-1);
                }
            }
            KeyCode::Down => {
                let n = self.slash_menu().len();
                if n > 0 {
                    self.slash_at = (self.slash_selected(n) + 1) % n;
                } else if !self.input.contains('\n') {
                    self.recall(1);
                }
            }
            KeyCode::PageUp => {
                let h = self.areas().conversation.height as isize;
                self.scroll(-(h - 2).max(1));
            }
            KeyCode::PageDown => {
                let h = self.areas().conversation.height as isize;
                self.scroll((h - 2).max(1));
            }
            _ => {}
        }
        None
    }

    pub fn mouse(&mut self, m: MouseEvent) -> Option<Effect> {
        match m.kind {
            MouseEventKind::ScrollUp => self.scroll(-3),
            MouseEventKind::ScrollDown => self.scroll(3),
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some((menu, _)) = self.open_menu {
                    if let Some(i) = menu_bar::item_at(menu, self.size.0, self.size.1, m.column, m.row) {
                        return self.choose_menu_item(menu, i);
                    }
                }
                if m.row == 0 {
                    if let Some(t) = menu_bar::title_at(m.column) {
                        let same = self.open_menu.map(|(o, _)| o) == Some(t);
                        self.open_menu = (!same).then(|| (t, Self::first_item(t)));
                        return None;
                    }
                }
                self.open_menu = None;
            }
            _ => {}
        }
        None
    }

    pub fn paste(&mut self, text: &str) {
        if self.open_menu.is_none() && self.picker.is_none() {
            self.insert(text);
        }
    }
}

/// How far a list item's text sits in (`- `, `12. `), so its wrapped rows
/// line up under it; 0 for any other line. (TueriDev's `list_hang`.)
fn list_hang(line: &markdown::StyledLine) -> usize {
    let text: String = line.iter().take(2).map(|(_, t)| t.as_str()).collect();
    let indent = text.len() - text.trim_start().len();
    let rest = &text[indent..];
    if rest.starts_with("- ") {
        return indent + 2;
    }
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && rest[digits..].starts_with(". ") {
        return indent + digits + 2;
    }
    0
}

fn fmt_secs(d: std::time::Duration) -> String {
    let s = d.as_secs_f64();
    if s < 10.0 {
        format!("{s:.1}s")
    } else if s < 60.0 {
        format!("{s:.0}s")
    } else {
        format!("{}m {:02}s", d.as_secs() / 60, d.as_secs() % 60)
    }
}

/// Splits `<think>…</think>` out of streamed reply text, for servers (or chat
/// templates) that leave reasoning in `content`. Fed chunk by chunk; holds a
/// possibly-partial tag back until it can tell.
#[derive(Debug, Default, Clone)]
pub struct ThinkSplit {
    held: String,
    in_think: bool,
    /// Whether any visible answer text has been seen yet.
    answered: bool,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl ThinkSplit {
    /// Feed `text`; returns `(reasoning, content)` that can be shown now. A
    /// `</think>` with no `<think>` before it (the template opened it in the
    /// prompt) is reported by `reclassify`: everything shown as answer so far
    /// was thinking.
    pub fn push(&mut self, text: &str) -> Split {
        self.held.push_str(text);
        let mut out = Split::default();
        loop {
            // A bare close tag before any answer: the chat template opened the thinking in the prompt.
            if !self.in_think && !self.answered {
                let open = self.held.find(THINK_OPEN).unwrap_or(usize::MAX);
                if let Some(p) = self.held.find(THINK_CLOSE).filter(|&p| p < open) {
                    let before: String = self.held.drain(..p + THINK_CLOSE.len()).take(p).collect();
                    self.answered = true;
                    out.reclassify = true;
                    out.reasoning = std::mem::take(&mut out.content) + &out.reasoning + &before;
                    continue;
                }
            }
            let tag = if self.in_think { THINK_CLOSE } else { THINK_OPEN };
            if let Some(p) = self.held.find(tag) {
                let before: String = self.held.drain(..p + tag.len()).take(p).collect();
                if self.in_think {
                    out.reasoning.push_str(&before);
                } else {
                    out.content.push_str(&before);
                }
                self.in_think = !self.in_think;
                // Once a thinking block has opened or closed, a later `</think>` is only text.
                self.answered = true;
                continue;
            }
            let hold = [THINK_OPEN, THINK_CLOSE].iter().map(|t| partial_suffix(&self.held, t)).max().unwrap_or(0);
            let cut = self.held.len() - hold;
            let ready: String = self.held.drain(..cut).collect();
            if self.in_think {
                out.reasoning.push_str(&ready);
            } else {
                out.content.push_str(&ready);
            }
            return out;
        }
    }

    /// The rest, at the end of the reply.
    pub fn finish(&mut self) -> Split {
        let rest = std::mem::take(&mut self.held);
        let mut out = Split::default();
        if self.in_think {
            out.reasoning = rest;
        } else {
            out.content = rest;
        }
        out
    }

    /// The server already separates reasoning: a stray `</think>` is only text.
    pub fn mark_answered(&mut self) {
        self.answered = true;
    }
}

/// What [`ThinkSplit::push`] found.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Split {
    pub reasoning: String,
    pub content: String,
    /// Move the reply's content so far into its reasoning (a bare `</think>` came).
    pub reclassify: bool,
}

/// The longest suffix of `s` that is a proper prefix of `tag`.
fn partial_suffix(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&l| l <= s.len() && s.is_char_boundary(s.len() - l) && tag.starts_with(&s[s.len() - l..]))
        .unwrap_or(0)
}

/// The scroll bar's thumb: (first row, rows), or `None` when all fits.
pub fn scroll_bar_thumb(total: usize, height: usize, top: usize) -> Option<(usize, usize)> {
    if height == 0 || total <= height {
        return None;
    }
    let size = (height * height / total).clamp(1, height);
    let max_top = total - height;
    let start = (top.min(max_top) * (height - size)).div_ceil(max_top.max(1));
    Some((start.min(height - size), size))
}

/// `text` wrapped to `width` columns grapheme by grapheme, each line its own row.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.split('\n') {
        let mut row = String::new();
        let mut used = 0;
        for g in cells::graphemes(line) {
            let w = cells::grapheme_width(g);
            if used + w > width && !row.is_empty() {
                rows.push(std::mem::take(&mut row));
                used = 0;
            }
            row.push_str(g);
            used += w;
        }
        rows.push(row);
    }
    rows
}

/// The input box as drawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputView {
    pub rows: Vec<String>,
    pub cursor: (u16, u16),
    /// Rows the whole input takes.
    pub total: usize,
}

/// The input's rows and where the cursor goes (TueriDev's `input_view`): the
/// rows shown follow the cursor, one column kept free for it.
pub fn input_view(input: &str, cursor: usize, width: usize, height: usize) -> InputView {
    let wrap_w = width.saturating_sub(1).max(1);
    let height = height.max(1);
    let all = wrap(&format!("› {input}"), wrap_w);
    let before: String = input.chars().take(cursor).collect();
    let upto = wrap(&format!("› {before}"), wrap_w);
    let mut row = upto.len().saturating_sub(1);
    let mut col = upto.last().map_or(0, |last| cells::width(last));
    let after: String = input.chars().skip(cursor).collect();
    let next = cells::graphemes(&after).next().filter(|g| !g.starts_with('\n'));
    let next_w = next.map_or(0, cells::grapheme_width);
    if col > 0 && next.is_some() && col + next_w > wrap_w {
        row += 1;
        col = 0;
    }
    let total = all.len();
    let max_skip = total.saturating_sub(height);
    let skip = max_skip.min(row);
    let rows: Vec<String> = all.into_iter().skip(skip).take(height).collect();
    let col = col.min(wrap_w).min(width.saturating_sub(1));
    let row = (row - skip).min(height - 1);
    InputView { rows, cursor: (col as u16, row as u16), total }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn typed(app: &mut App, s: &str) {
        for c in s.chars() {
            app.key(key(KeyCode::Char(c)));
        }
    }

    #[test]
    fn typing_and_enter_sends_a_line_and_keeps_history() {
        let mut app = App::new((80, 24));
        typed(&mut app, "hello");
        assert_eq!(app.key(key(KeyCode::Enter)), Some(Effect::Submit("hello".into())));
        assert!(app.input.is_empty());
        app.key(key(KeyCode::Up));
        assert_eq!(app.input, "hello");
    }

    #[test]
    fn slash_menu_completes_and_runs() {
        let mut app = App::new((80, 24));
        typed(&mut app, "/doc");
        assert_eq!(app.slash_menu()[0].name, "doctor");
        assert_eq!(app.key(key(KeyCode::Enter)), Some(Effect::Submit("/doctor".into())));
        // A command that needs arguments is completed, not run.
        typed(&mut app, "/pul");
        assert_eq!(app.key(key(KeyCode::Enter)), None);
        assert_eq!(app.input, "/pull ");
    }

    #[test]
    fn alt_letter_opens_a_menu_and_enter_runs_its_item() {
        let mut app = App::new((100, 30));
        app.key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::ALT));
        let (m, at) = app.open_menu.expect("Hardware menu open");
        assert_eq!(menu_bar::label(MENUS[m].title), "Hardware");
        assert_eq!(at, 0);
        assert_eq!(app.key(key(KeyCode::Enter)), Some(Effect::Submit("/hw".into())));
        assert!(app.open_menu.is_none());
    }

    #[test]
    fn a_compose_item_fills_the_input() {
        let mut app = App::new((100, 30));
        app.key(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::ALT));
        assert_eq!(app.key(key(KeyCode::Char('u'))), None);
        assert_eq!(app.input, "/pull ");
    }

    #[test]
    fn output_keeps_colors_and_progress_frames() {
        let mut app = App::new((80, 24));
        let i = app.push(Entry::Output {
            title: "/pull".into(),
            lines: vec![],
            partial: String::new(),
            carry: Style::default(),
            running: true,
            status: String::new(),
        });
        app.output_append(i, "\x1b[32mstart\x1b[0m\n 10%\r 50%");
        app.output_append(i, "\r100%\n");
        app.output_finish(i, "ok".into());
        let Entry::Output { lines, .. } = &app.entries[i] else { panic!() };
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1][0].1, "100%");
        assert!(app.row_count(79) >= 3);
    }

    #[test]
    fn scrolling_back_anchors_and_follows_again_at_the_bottom() {
        let mut app = App::new((40, 12));
        for n in 0..50 {
            app.notice(Level::Info, format!("line {n}"));
        }
        assert!(app.anchor.is_none());
        app.key(key(KeyCode::PageUp));
        assert!(app.anchor.is_some());
        for _ in 0..40 {
            app.key(key(KeyCode::PageDown));
        }
        assert!(app.anchor.is_none());
    }

    #[test]
    fn layout_fills_the_screen_without_overlap() {
        let mut app = App::new((80, 24));
        app.busy = Some(Busy::Reply);
        let a = app.areas();
        assert_eq!(a.header.y, 0);
        assert_eq!(a.conversation.y, 1);
        assert_eq!(a.conversation.y + a.conversation.height, a.activity.y);
        assert_eq!(a.activity.y + 1, a.rule.y);
        assert_eq!(a.status.y, 23);
    }

    #[test]
    fn markdown_reply_is_wrapped_and_indented() {
        let mut app = App::new((40, 24));
        app.push(Entry::Assistant {
            model: "m".into(),
            reasoning: String::new(),
            content: "# Title\n\n- a long list item that has to wrap onto the next row\n\n```\ncode\n```".into(),
            streaming: false,
            stats: String::new(),
            thought_for: None,
        });
        let rows = app.visible_rows(39, 0, 50);
        let text: Vec<String> = rows.iter().map(|r| r.iter().map(|(_, t)| t.as_str()).collect()).collect();
        assert_eq!(text[0], "● m");
        assert!(text.iter().all(|t| cells::width(t) <= 39), "{text:?}");
        assert!(text.iter().any(|t| t.starts_with("    ")), "list rows hang under their text: {text:?}");
    }

    fn feed(split: &mut ThinkSplit, text: &str, chunk: usize) -> (String, String) {
        let (mut r, mut c) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(chunk) {
            let out = split.push(&piece.iter().collect::<String>());
            if out.reclassify {
                r.push_str(&std::mem::take(&mut c));
            }
            r.push_str(&out.reasoning);
            c.push_str(&out.content);
        }
        let out = split.finish();
        r.push_str(&out.reasoning);
        c.push_str(&out.content);
        (r, c)
    }

    #[test]
    fn think_tags_are_split_out_of_streamed_content() {
        for chunk in [1, 2, 5, 100] {
            let (r, c) = feed(&mut ThinkSplit::default(), "<think>weigh it</think>The answer.", chunk);
            assert_eq!((r.as_str(), c.as_str()), ("weigh it", "The answer."), "chunk {chunk}");
            // The template opened the thinking in the prompt: only the close tag streams.
            let (r, c) = feed(&mut ThinkSplit::default(), "weigh it\n</think>\n\nThe answer.", chunk);
            assert_eq!((r.trim(), c.trim()), ("weigh it", "The answer."), "chunk {chunk}");
            // No tags: all answer, nothing held back at the end.
            let (r, c) = feed(&mut ThinkSplit::default(), "a < b and <thin", chunk);
            assert_eq!((r.as_str(), c.as_str()), ("", "a < b and <thin"), "chunk {chunk}");
        }
        // Reasoning the server separated already: a later `</think>` is just text.
        let mut s = ThinkSplit::default();
        s.mark_answered();
        assert_eq!(feed(&mut s, "x</think>y", 3), (String::new(), "x</think>y".into()));
    }

    #[test]
    fn thinking_streams_its_tail_then_folds_and_ctrl_o_expands_it() {
        let mut app = App::new((60, 30));
        let thought: String = (1..=20).map(|n| format!("step {n}\n")).collect();
        let i = app.push(Entry::Assistant {
            model: "m".into(),
            reasoning: thought.clone(),
            content: String::new(),
            streaming: true,
            stats: String::new(),
            thought_for: None,
        });
        let text = |app: &App| -> Vec<String> {
            app.visible_rows(59, 0, 200).iter().map(|r| r.iter().map(|(_, t)| t.as_str()).collect()).collect()
        };
        let live = text(&app);
        assert!(live[1].contains("Thinking…"), "{live:?}");
        assert!(live.iter().any(|l| l.contains("step 20")), "the newest thinking streams: {live:?}");
        assert!(!live.iter().any(|l| l.contains("step 1\u{0}") || l.ends_with("step 1")), "only the tail: {live:?}");
        app.edit(i, |e| {
            if let Entry::Assistant { content, streaming, thought_for, .. } = e {
                *content = "Done.".into();
                *streaming = false;
                *thought_for = Some(std::time::Duration::from_secs(3));
            }
        });
        let folded = text(&app);
        assert!(folded[1].contains("Thought for 3.0s"), "{folded:?}");
        assert!(!folded.iter().any(|l| l.contains("step 20")), "folded: {folded:?}");
        app.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(app.expand_thinking);
        let open = text(&app);
        assert!(open.iter().any(|l| l.ends_with("step 1")) && open.iter().any(|l| l.contains("step 20")), "{open:?}");
        assert!(open.iter().any(|l| l.contains("Done.")));
    }
}
