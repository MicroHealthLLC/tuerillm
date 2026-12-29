//! THE TERMINAL'S MODES, ON AND OFF AGAIN (cli/tui/index.ts, frame-painter.ts,
//! mouse.ts). The full-screen layout switches the terminal into the alternate
//! screen, autowrap off, alternate scroll, mouse reporting and bracketed
//! paste — and every one of them must be switched back on EVERY way out: a
//! normal exit, a panic, SIGINT, SIGTERM, SIGHUP. A shell left with mouse
//! reporting on prints escape sequences at every click, so the mouse goes
//! back to the terminal FIRST.
//!
//! The sequences are written by this module, not by a library, so the exact
//! bytes are the Node CLI's and the tests can hold them.

use std::io::Write;
use std::sync::{Mutex, PoisonError};

pub const ENTER_ALT_SCREEN: &str = "\x1b[?1049h\x1b[H";
pub const LEAVE_ALT_SCREEN: &str = "\x1b[?1049l";
pub const CLEAR_SCREEN: &str = "\x1b[2J\x1b[3J\x1b[H";
/// Autowrap (DECAWM): a row wider than the terminal is cut, never wrapped
/// onto the next row — which would scroll the screen.
pub const AUTOWRAP_OFF: &str = "\x1b[?7l";
pub const AUTOWRAP_ON: &str = "\x1b[?7h";
pub const SHOW_CURSOR: &str = "\x1b[?25h";
/// Alternate scroll (xterm 1007): the wheel as ↑/↓ when reporting is off.
pub const ALTERNATE_SCROLL_ON: &str = "\x1b[?1007h";
pub const ALTERNATE_SCROLL_OFF: &str = "\x1b[?1007l";
/// Press/release, motion while held, SGR coordinates.
pub const MOUSE_TRACKING_ON: &str = "\x1b[?1000h\x1b[?1002h\x1b[?1006h";
pub const MOUSE_TRACKING_OFF: &str = "\x1b[?1006l\x1b[?1002l\x1b[?1000l";
pub const BRACKETED_PASTE_ON: &str = "\x1b[?2004h";
pub const BRACKETED_PASTE_OFF: &str = "\x1b[?2004l";

/// The size used when the terminal reports none.
pub const FALLBACK_SIZE: (u16, u16) = (80, 24);

/// The size to lay the screen out at, from what the terminal reported
/// (`None`: it could not be asked). A terminal still being laid out — a
/// phone's terminal often opens its PTY at 0×0 and sizes it a moment later —
/// reports 0 for a side; that side comes from `COLUMNS` / `LINES` when they
/// hold a number, else [`FALLBACK_SIZE`]. Never 0: a screen laid out at
/// width 0 wrapped every character onto its own row and put the cursor
/// nowhere near the prompt.
pub fn sane_size(reported: Option<(u16, u16)>, env: &dyn Fn(&str) -> Option<String>) -> (u16, u16) {
    let from_env = |name: &str, fallback: u16| {
        env(name).and_then(|v| v.trim().parse::<u16>().ok()).filter(|n| *n > 0).unwrap_or(fallback)
    };
    let (w, h) = reported.unwrap_or((0, 0));
    (
        if w > 0 { w } else { from_env("COLUMNS", FALLBACK_SIZE.0) },
        if h > 0 { h } else { from_env("LINES", FALLBACK_SIZE.1) },
    )
}

/// The terminal's size now, as [`sane_size`] reads it.
pub fn current_size() -> (u16, u16) {
    sane_size(crossterm::terminal::size().ok(), &|name| std::env::var(name).ok())
}

/// How often the screen is redrawn for the agent's output: streamed text
/// arrives a few characters at a time, and a frame per piece is a flood of
/// small writes over a slow link (a phone on a mobile network). A key the
/// person typed is drawn at once; output waits for the next frame.
pub const FRAME_MS: u64 = 50;

/// When the next frame may be drawn.
#[derive(Debug, Clone, Copy, Default)]
pub struct FramePacer {
    last: Option<std::time::Instant>,
}

impl FramePacer {
    /// Whether a frame may be drawn at `now` (`urgent`: the person typed).
    pub fn ready(&self, now: std::time::Instant, urgent: bool) -> bool {
        urgent || self.last.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_millis(FRAME_MS))
    }

    /// A frame was drawn at `now`.
    pub fn drawn(&mut self, now: std::time::Instant) {
        self.last = Some(now);
    }

    /// When a frame held back now may be drawn.
    pub fn next(&self, now: std::time::Instant) -> std::time::Instant {
        self.last.map_or(now, |last| last + std::time::Duration::from_millis(FRAME_MS)).max(now)
    }
}

/// Which modes this process switched on, so leaving undoes exactly those,
/// once.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Modes {
    pub on_alt_screen: bool,
    pub mouse: bool,
}

impl Modes {
    /// The bytes that enter the full-screen layout.
    pub fn enter(&mut self, mouse: bool) -> String {
        if self.on_alt_screen {
            return String::new();
        }
        self.on_alt_screen = true;
        self.mouse = mouse;
        let mut out = format!("{ENTER_ALT_SCREEN}{CLEAR_SCREEN}{AUTOWRAP_OFF}{ALTERNATE_SCROLL_ON}");
        if mouse {
            out.push_str(MOUSE_TRACKING_ON);
        }
        out.push_str(BRACKETED_PASTE_ON);
        out
    }

    /// The bytes that leave it: empty when it was never entered or has been
    /// left already, so a panic after a normal exit writes nothing twice.
    pub fn leave(&mut self) -> String {
        if !self.on_alt_screen {
            return String::new();
        }
        self.on_alt_screen = false;
        let mut out = String::from(BRACKETED_PASTE_OFF);
        if std::mem::take(&mut self.mouse) {
            out.push_str(MOUSE_TRACKING_OFF);
        }
        out.push_str(ALTERNATE_SCROLL_OFF);
        out.push_str(AUTOWRAP_ON);
        out.push_str(SHOW_CURSOR);
        out.push_str(LEAVE_ALT_SCREEN);
        out
    }
}

/// This process's terminal, shared with the panic hook and signal handlers.
static TERMINAL: Mutex<Modes> = Mutex::new(Modes { on_alt_screen: false, mouse: false });

/// Enter the full-screen layout on `out` (raw mode is the caller's).
pub fn enter(out: &mut dyn Write, mouse: bool) {
    let bytes = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner).enter(mouse);
    let _ = out.write_all(bytes.as_bytes());
    let _ = out.flush();
}

/// Turn mouse reporting on or off while the layout is up (`/mouse`).
pub fn set_mouse(out: &mut dyn Write, on: bool) {
    let mut modes = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
    if !modes.on_alt_screen || modes.mouse == on {
        return;
    }
    modes.mouse = on;
    let bytes = if on { MOUSE_TRACKING_ON } else { MOUSE_TRACKING_OFF };
    let _ = out.write_all(bytes.as_bytes());
    let _ = out.flush();
}

/// Leave it, and raw mode with it. Safe to call any number of times, from
/// any way out.
pub fn restore(out: &mut dyn Write) {
    let bytes = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner).leave();
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = out.write_all(bytes.as_bytes());
    let _ = out.flush();
}

/// A panic leaves the layout BEFORE its message is printed, or the message
/// vanishes with the alternate screen.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore(&mut std::io::stdout());
        previous(info);
    }));
}

/// Leaves the layout when dropped: the normal way out, and an unwinding panic.
pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        restore(&mut std::io::stdout());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_of_nothing_falls_back_and_never_reaches_zero() {
        let none = |_: &str| None;
        assert_eq!(sane_size(Some((52, 30)), &none), (52, 30));
        // A PTY opened at 0x0, or a terminal that cannot be asked.
        assert_eq!(sane_size(Some((0, 0)), &none), FALLBACK_SIZE);
        assert_eq!(sane_size(None, &none), FALLBACK_SIZE);
        let env = |name: &str| match name {
            "COLUMNS" => Some("44".to_owned()),
            "LINES" => Some(" 19 ".to_owned()),
            _ => None,
        };
        assert_eq!(sane_size(Some((0, 0)), &env), (44, 19));
        // Only the side that is missing comes from the environment.
        assert_eq!(sane_size(Some((40, 0)), &env), (40, 19));
        assert_eq!(sane_size(Some((0, 25)), &env), (44, 25));
        let junk = |name: &str| match name {
            "COLUMNS" => Some("0".to_owned()),
            "LINES" => Some("many".to_owned()),
            _ => None,
        };
        assert_eq!(sane_size(None, &junk), FALLBACK_SIZE);
    }

    #[test]
    fn output_is_drawn_a_frame_at_a_time_and_a_key_at_once() {
        let start = std::time::Instant::now();
        let mut pacer = FramePacer::default();
        assert!(pacer.ready(start, false), "the first frame is never held");
        pacer.drawn(start);
        let soon = start + std::time::Duration::from_millis(5);
        assert!(!pacer.ready(soon, false), "streamed output waits for the frame");
        assert!(pacer.ready(soon, true), "a key is drawn at once");
        assert_eq!(pacer.next(soon), start + std::time::Duration::from_millis(FRAME_MS));
        let later = start + std::time::Duration::from_millis(FRAME_MS);
        assert!(pacer.ready(later, false));
        assert_eq!(pacer.next(later + std::time::Duration::from_secs(1)), later + std::time::Duration::from_secs(1));
    }

    #[test]
    fn entering_switches_every_mode_on_in_the_node_clis_order() {
        let mut modes = Modes::default();
        assert_eq!(
            modes.enter(true),
            "\x1b[?1049h\x1b[H\x1b[2J\x1b[3J\x1b[H\x1b[?7l\x1b[?1007h\x1b[?1000h\x1b[?1002h\x1b[?1006h\x1b[?2004h"
        );
        // Already in: nothing again.
        assert_eq!(modes.enter(true), "");
    }

    #[test]
    fn leaving_gives_the_mouse_back_first_and_writes_it_once() {
        let mut modes = Modes::default();
        modes.enter(true);
        assert_eq!(
            modes.leave(),
            "\x1b[?2004l\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?1007l\x1b[?7h\x1b[?25h\x1b[?1049l"
        );
        // A panic or signal after the normal exit writes nothing.
        assert_eq!(modes.leave(), "");
    }

    #[test]
    fn without_mouse_reporting_leaving_turns_none_off() {
        let mut modes = Modes::default();
        assert_eq!(modes.leave(), "", "never entered: nothing to undo");
        let entered = modes.enter(false);
        assert!(!entered.contains(MOUSE_TRACKING_ON));
        assert_eq!(modes.leave(), "\x1b[?2004l\x1b[?1007l\x1b[?7h\x1b[?25h\x1b[?1049l");
    }
}
