//! Command output as styled runs: the `tuerillm` subcommands print with ANSI
//! SGR colors (`\x1b[1;32m…`); the transcript keeps those colors as ratatui
//! styles. Other escape sequences (cursor moves, erase-line) are dropped, and
//! a carriage return overwrites the line, as a progress bar expects.

use ratatui::style::{Color, Modifier, Style};

/// One output line as (style, text) runs.
pub type Runs = Vec<(Style, String)>;

/// What is left of a line after carriage returns: the text after the last `\r`
/// that is followed by more text (a trailing `\r` keeps the line as it was).
pub fn after_carriage_returns(line: &str) -> &str {
    let trimmed = line.trim_end_matches('\r');
    match trimmed.rfind('\r') {
        Some(i) => &trimmed[i + 1..],
        None => trimmed,
    }
}

fn basic(n: u16) -> Color {
    match n {
        0 => Color::Black,
        1 => Color::Red,
        2 => Color::Green,
        3 => Color::Yellow,
        4 => Color::Blue,
        5 => Color::Magenta,
        6 => Color::Cyan,
        _ => Color::Gray,
    }
}

fn bright(n: u16) -> Color {
    match n {
        0 => Color::DarkGray,
        1 => Color::LightRed,
        2 => Color::LightGreen,
        3 => Color::LightYellow,
        4 => Color::LightBlue,
        5 => Color::LightMagenta,
        6 => Color::LightCyan,
        _ => Color::White,
    }
}

fn apply_sgr(style: Style, params: &str) -> Style {
    let nums: Vec<u16> =
        if params.is_empty() { vec![0] } else { params.split(';').map(|p| p.parse().unwrap_or(0)).collect() };
    let mut s = style;
    let mut i = 0;
    while i < nums.len() {
        match nums[i] {
            0 => s = Style::default(),
            1 => s = s.add_modifier(Modifier::BOLD),
            2 => s = s.add_modifier(Modifier::DIM),
            3 => s = s.add_modifier(Modifier::ITALIC),
            4 => s = s.add_modifier(Modifier::UNDERLINED),
            7 => s = s.add_modifier(Modifier::REVERSED),
            22 => s = s.remove_modifier(Modifier::BOLD | Modifier::DIM),
            23 => s = s.remove_modifier(Modifier::ITALIC),
            24 => s = s.remove_modifier(Modifier::UNDERLINED),
            27 => s = s.remove_modifier(Modifier::REVERSED),
            n @ 30..=37 => s = s.fg(basic(n - 30)),
            39 => s.fg = None,
            n @ 40..=47 => s = s.bg(basic(n - 40)),
            49 => s.bg = None,
            n @ 90..=97 => s = s.fg(bright(n - 90)),
            n @ 100..=107 => s = s.bg(bright(n - 100)),
            n @ (38 | 48) => {
                let color = match nums.get(i + 1) {
                    Some(5) => {
                        let c = nums.get(i + 2).copied().unwrap_or(7);
                        i += 2;
                        Some(Color::Indexed(c as u8))
                    }
                    Some(2) => {
                        let at = |k: usize| nums.get(i + k).copied().unwrap_or(0) as u8;
                        let c = Color::Rgb(at(2), at(3), at(4));
                        i += 4;
                        Some(c)
                    }
                    _ => None,
                };
                if let Some(c) = color {
                    s = if n == 38 { s.fg(c) } else { s.bg(c) };
                }
            }
            _ => {}
        }
        i += 1;
    }
    s
}

/// Parse one line (no `\n`) into styled runs, starting from `style` (the style the
/// previous line ended in); returns the runs and the style it ends in.
pub fn parse_line(line: &str, mut style: Style) -> (Runs, Style) {
    let line = after_carriage_returns(line);
    let mut runs: Runs = Vec::new();
    let mut text = String::new();
    let mut chars = line.chars().peekable();
    let flush = |runs: &mut Runs, text: &mut String, style: Style| {
        if !text.is_empty() {
            runs.push((style, std::mem::take(text)));
        }
    };
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek() {
                Some('[') => {
                    chars.next();
                    let mut params = String::new();
                    let mut fin = None;
                    for d in chars.by_ref() {
                        if ('\x40'..='\x7e').contains(&d) {
                            fin = Some(d);
                            break;
                        }
                        params.push(d);
                    }
                    if fin == Some('m') {
                        flush(&mut runs, &mut text, style);
                        style = apply_sgr(style, &params);
                    }
                }
                Some(']') => {
                    // OSC (e.g. hyperlinks): skip to BEL or ST.
                    chars.next();
                    while let Some(d) = chars.next() {
                        if d == '\x07' || (d == '\x1b' && chars.peek() == Some(&'\\')) {
                            if d == '\x1b' {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                _ => {
                    chars.next();
                }
            }
        } else if c == '\t' {
            text.push_str("    ");
        } else if !c.is_control() {
            text.push(c);
        }
    }
    flush(&mut runs, &mut text, style);
    (runs, style)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colors_become_styles_and_reset() {
        let (runs, end) = parse_line("\x1b[1;32mok\x1b[0m done", Style::default());
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].1, "ok");
        assert_eq!(runs[0].0, Style::default().fg(Color::Green).add_modifier(Modifier::BOLD));
        assert_eq!(runs[1], (Style::default(), " done".into()));
        assert_eq!(end, Style::default());
    }

    #[test]
    fn style_carries_across_lines_and_cursor_codes_vanish() {
        let (_, end) = parse_line("\x1b[2mdim", Style::default());
        let (runs, _) = parse_line("\x1b[2Kstill", end);
        assert_eq!(runs, vec![(Style::default().add_modifier(Modifier::DIM), "still".into())]);
    }

    #[test]
    fn carriage_return_keeps_the_last_progress_frame() {
        assert_eq!(after_carriage_returns("10%\r50%\r100%"), "100%");
        assert_eq!(after_carriage_returns("done\r"), "done");
        let (runs, _) = parse_line("  1 MiB\r  2 MiB", Style::default());
        assert_eq!(runs[0].1, "  2 MiB");
    }
}
