//! THE MENU BAR — the first row of the full-screen TueriLLM screen: every
//! command, as menus you click (or open with F10 / Alt+letter), and on the
//! right the version (and an update badge when a newer release exists).
//!
//! Ported from TueriDev's `crates/tueridev-cli/src/tui/menu_bar.rs`. This file is the MODEL and the
//! ARITHMETIC: the menus, and where the titles and the open menu ARE on the
//! screen, so a click lands on what it looks like it lands on — the view
//! draws from the same numbers. An item never does the work itself: it is a
//! slash command to run, a command line put in the input for its arguments,
//! or one of the few keyboard actions with no command behind them.
//! [`missing_from_menus`] proves every slash command is in a menu.

use super::cells::TextWidth;
use ratatui::layout::Rect;

/// What choosing an item does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuRun {
    /// Run this line now, as if typed and sent.
    Command(&'static str),
    /// Put this line in the input, cursor at the end: it needs arguments.
    Compose(&'static str),
    /// A keyboard action with no command behind it.
    Action(MenuAction),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuAction {
    StopRun,
    ScrollTop,
    ScrollBottom,
}

/// One row of a menu; a label of `-` is a separator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuItem {
    /// The label, `&` before the letter that chooses it while the menu is open.
    pub label: &'static str,
    pub run: MenuRun,
    /// The key that does the same, drawn on the right of the row.
    pub key: &'static str,
}

impl MenuItem {
    pub fn is_separator(&self) -> bool {
        self.label == "-"
    }
}

pub struct Menu {
    /// The title, `&` before its Alt-key letter.
    pub title: &'static str,
    pub items: &'static [MenuItem],
}

const SEP: MenuItem = MenuItem { label: "-", run: MenuRun::Action(MenuAction::ScrollBottom), key: "" };

const fn run(label: &'static str, line: &'static str) -> MenuItem {
    MenuItem { label, run: MenuRun::Command(line), key: "" }
}

const fn keyed(label: &'static str, line: &'static str, key: &'static str) -> MenuItem {
    MenuItem { label, run: MenuRun::Command(line), key }
}

const fn ask(label: &'static str, line: &'static str) -> MenuItem {
    MenuItem { label, run: MenuRun::Compose(line), key: "" }
}

const fn act(label: &'static str, action: MenuAction, key: &'static str) -> MenuItem {
    MenuItem { label, run: MenuRun::Action(action), key }
}

/// THE BAR: what a person asks of a local inference server.
pub const MENUS: &[Menu] = &[
    Menu {
        title: "&Chat",
        items: &[
            run("&New conversation", "/clear"),
            ask("&System prompt…", "/system "),
            ask("&Temperature…", "/temp "),
            ask("&Max tokens…", "/max "),
            run("Show &reasoning on or off", "/think"),
            keyed("E&xpand or collapse thinking", "/expand", "Ctrl-O"),
            run("Server-side MCP t&ools on or off", "/tools"),
            ask("&Export to Markdown…", "/export "),
            SEP,
            act("Sto&p the reply", MenuAction::StopRun, "Esc"),
            keyed("&Quit", "/exit", "Ctrl-D"),
        ],
    },
    Menu {
        title: "&Server",
        items: &[
            run("&Start a model…", "/serve"),
            run("S&top the server", "/stop"),
            ask("&Connect to a URL…", "/connect "),
            run("Switch &model…", "/model"),
            SEP,
            run("Live st&atus (KV, streams, speculative)", "/status"),
            run("&Benchmark (TTFT, tok/s)", "/bench"),
            run("Server &log", "/log"),
        ],
    },
    Menu {
        title: "&Models",
        items: &[
            run("&Curated desktop models (fit and tok/s)", "/models"),
            run("&Popular catalog", "/catalog"),
            ask("&Search Hugging Face…", "/search "),
            ask("P&ull a model…", "/pull "),
            run("&Downloaded models", "/list"),
            SEP,
            ask("S&how a model…", "/show "),
            ask("&Inspect tensors and quantization…", "/inspect "),
            ask("P&lan GPU placement…", "/plan "),
            ask("&Remove a model…", "/rm "),
            SEP,
            run("&Browse and pull (guided)", "/browse"),
            run("Manage local models (&guided)", "/manage"),
        ],
    },
    Menu {
        title: "&Hardware",
        items: &[
            run("&Hardware and model fit table", "/hw"),
            run("&GPUs", "/gpus"),
            run("&Doctor", "/doctor"),
            ask("&AutoTune a model…", "/tune "),
            run("AutoTune (g&uided)", "/autotune"),
        ],
    },
    Menu {
        title: "Mo&nitor",
        items: &[
            run("&System monitor on or off (CPU, RAM, GPU, tok/s)", "/monitor"),
            run("Performance &diagnostics (debug report)", "/diag"),
            run("Live server st&atus (KV, streams, speculative)", "/status"),
            run("&Benchmark (TTFT, tok/s)", "/bench"),
            run("Server &log", "/log"),
            run("&GPUs", "/gpus"),
        ],
    },
    Menu {
        title: "C&onfig",
        items: &[
            run("&Settings", "/config"),
            run("Switch &mode (Desktop ↔ Server)", "/mode"),
            run("Setup &wizard", "/setup"),
            run("&Engine and speculative tuning", "/engine"),
            run("Security and API &keys", "/security"),
            run("HTTPS / &TLS", "/tls"),
            run("AI / M&CP setup", "/mcp"),
        ],
    },
    Menu {
        title: "&View",
        items: &[
            act("&First line of the conversation", MenuAction::ScrollTop, "Ctrl-Home"),
            act("Follow the &newest output", MenuAction::ScrollBottom, "Ctrl-End"),
            SEP,
            run("&Mouse on or off", "/mouse"),
            run("&Classic menu Control Center", "/classic"),
        ],
    },
    Menu {
        title: "Hel&p",
        items: &[
            run("&Commands", "/help"),
            run("&Version", "/version"),
            run("Check for &updates", "/update check"),
            run("Update &TueriLLM", "/update"),
            run("Add tuerillm and tllm to &PATH", "/install"),
            SEP,
            run("U&ninstall TueriLLM…", "/uninstall"),
        ],
    },
];

/// The text as drawn: the `&` markers gone.
pub fn label(text: &str) -> String {
    text.replace('&', "")
}

/// The mnemonic letter, lowercased, or `None`.
pub fn mnemonic(text: &str) -> Option<char> {
    let at = text.find('&')?;
    text[at + 1..].chars().next().map(|c| c.to_ascii_lowercase())
}

/// Where the mnemonic sits in the DRAWN label (in characters).
pub fn mnemonic_index(text: &str) -> Option<usize> {
    let at = text.find('&')?;
    (at + 1 < text.len()).then(|| text[..at].chars().count())
}

/// Each title's first column and width on the bar: ` Session  Agent …`.
pub fn title_spans() -> Vec<(u16, u16)> {
    let mut x = 1u16;
    MENUS
        .iter()
        .map(|menu| {
            let w = label(menu.title).text_width() as u16 + 2;
            let span = (x, w);
            x += w;
            span
        })
        .collect()
}

/// The menu whose title is at column `x` on the bar.
pub fn title_at(x: u16) -> Option<usize> {
    title_spans().iter().position(|&(start, w)| x >= start && x < start + w)
}

/// The open menu's box on a screen `width` × `height`: under its title, moved
/// left to stay on screen, as many rows as fit.
pub fn dropdown(menu: usize, width: u16, height: u16) -> Rect {
    let items = MENUS[menu].items;
    let label_w = items.iter().map(|i| label(i.label).text_width()).max().unwrap_or(0);
    let key_w = items.iter().map(|i| i.key.text_width()).max().unwrap_or(0);
    let inner = label_w + if key_w > 0 { key_w + 3 } else { 0 } + 2;
    let w = (inner as u16 + 2).min(width);
    let h = (items.len() as u16 + 2).min(height.saturating_sub(1));
    let x = title_spans()[menu].0.min(width.saturating_sub(w));
    Rect::new(x, 1, w, h)
}

/// The item under the screen cell (`x`, `y`) of the open `menu`, never a separator.
pub fn item_at(menu: usize, width: u16, height: u16, x: u16, y: u16) -> Option<usize> {
    let area = dropdown(menu, width, height);
    if x <= area.x || x + 1 >= area.x + area.width || y <= area.y || y + 1 >= area.y + area.height {
        return None;
    }
    let index = usize::from(y - area.y - 1);
    MENUS[menu].items.get(index).filter(|i| !i.is_separator()).map(|_| index)
}

/// The next item from `at` in direction `step` (±1), skipping separators.
pub fn step_item(menu: usize, at: usize, step: isize) -> usize {
    let items = MENUS[menu].items;
    let n = items.len() as isize;
    let mut i = at as isize;
    for _ in 0..n {
        i = (i + step).rem_euclid(n);
        if !items[i as usize].is_separator() {
            return i as usize;
        }
    }
    at
}

/// The slash commands no menu item reaches (help-only aliases excepted).
#[cfg(test)]
pub fn missing_from_menus() -> Vec<&'static str> {
    let lines: Vec<&str> = MENUS
        .iter()
        .flat_map(|m| m.items.iter())
        .filter_map(|i| match i.run {
            MenuRun::Command(line) | MenuRun::Compose(line) => Some(line),
            MenuRun::Action(_) => None,
        })
        .collect();
    super::commands::COMMANDS
        .iter()
        .filter(|c| !c.hidden)
        .filter(|c| !lines.iter().any(|line| line.trim_start_matches('/').split_whitespace().next() == Some(c.name)))
        .map(|c| c.name)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_slash_command_is_in_a_menu() {
        assert!(missing_from_menus().is_empty(), "not in any menu: {:?}", missing_from_menus());
    }

    #[test]
    fn a_label_has_one_mnemonic_marker_and_no_bare_ampersand() {
        for menu in MENUS {
            assert_eq!(menu.title.matches('&').count(), 1, "{}", menu.title);
            for item in menu.items.iter().filter(|i| !i.is_separator()) {
                assert_eq!(item.label.matches('&').count(), 1, "{} (write \"and\", not \"&\")", item.label);
            }
        }
    }

    #[test]
    fn every_menu_has_a_mnemonic_and_its_letters_are_unique() {
        let titles: Vec<char> = MENUS.iter().map(|m| mnemonic(m.title).expect("title letter")).collect();
        let mut sorted = titles.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), titles.len(), "{titles:?}");
        for menu in MENUS {
            let letters: Vec<char> = menu
                .items
                .iter()
                .filter(|i| !i.is_separator())
                .map(|i| mnemonic(i.label).unwrap_or_else(|| panic!("{} has no letter", i.label)))
                .collect();
            let mut unique = letters.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), letters.len(), "{}: {letters:?}", menu.title);
        }
    }

    #[test]
    fn a_click_lands_on_the_title_and_item_drawn_there() {
        let spans = title_spans();
        assert_eq!(title_at(spans[0].0), Some(0));
        assert_eq!(title_at(spans[2].0 + 1), Some(2));
        assert_eq!(title_at(0), None);
        let area = dropdown(0, 100, 40);
        assert_eq!(area.x, spans[0].0);
        // The first item is the row under the top border; the border is no item.
        assert_eq!(item_at(0, 100, 40, area.x + 2, area.y + 1), Some(0));
        assert_eq!(item_at(0, 100, 40, area.x + 2, area.y), None);
        // A separator row chooses nothing.
        let sep = MENUS[0].items.iter().position(MenuItem::is_separator).expect("a separator");
        assert_eq!(item_at(0, 100, 40, area.x + 2, area.y + 1 + sep as u16), None);
        // The last menu's box stays on a narrow screen.
        let last = MENUS.len() - 1;
        let narrow = dropdown(last, 40, 20);
        assert!(narrow.x + narrow.width <= 40);
    }

    #[test]
    fn arrows_skip_separators_and_wrap() {
        let sep = MENUS[0].items.iter().position(MenuItem::is_separator).expect("a separator");
        assert_eq!(step_item(0, sep - 1, 1), sep + 1);
        assert_eq!(step_item(0, 0, -1), MENUS[0].items.len() - 1);
    }
}
