use super::*;
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::{Terminal, TerminalOptions, Viewport};

/// What a terminal holds in one cell.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Slot {
    Glyph(String),
    /// Covered by the wide glyph to its left.
    Covered,
}

/// A small terminal: cursor moves, SGR ignored, autowrap off, and a glyph
/// written over either half of a wide glyph blanks all of it — as xterm,
/// iTerm2, kitty, WezTerm and VTE do. `glyph_width` is how wide THIS
/// terminal draws a grapheme.
struct Emulator {
    cols: usize,
    rows: Vec<Vec<Slot>>,
    cursor: (usize, usize),
    glyph_width: fn(&str) -> usize,
}

/// A terminal that draws an emoji-presentation sequence two cells wide.
fn wide_emoji(g: &str) -> usize {
    unicode_width::UnicodeWidthStr::width(g)
}

/// A terminal that ignores the variation selector and draws `⚠️` narrow.
fn narrow_emoji(g: &str) -> usize {
    g.chars().map(|c| unicode_width::UnicodeWidthChar::width(c).unwrap_or(0)).sum()
}

impl Emulator {
    fn new(cols: usize, rows: usize, glyph_width: fn(&str) -> usize) -> Self {
        Self { cols, rows: vec![vec![Slot::Glyph(" ".into()); cols]; rows], cursor: (0, 0), glyph_width }
    }

    fn blank_cluster(&mut self, y: usize, x: usize) {
        let mut head = x;
        while head > 0 && self.rows[y][head] == Slot::Covered {
            head -= 1;
        }
        self.rows[y][head] = Slot::Glyph(" ".into());
        let mut k = head + 1;
        while k < self.cols && self.rows[y][k] == Slot::Covered {
            self.rows[y][k] = Slot::Glyph(" ".into());
            k += 1;
        }
    }

    fn put(&mut self, g: &str) {
        let w = (self.glyph_width)(g);
        let (x, y) = self.cursor;
        if w == 0 || y >= self.rows.len() || x + w > self.cols {
            return;
        }
        for k in x..x + w {
            self.blank_cluster(y, k);
        }
        self.rows[y][x] = Slot::Glyph(g.to_owned());
        for slot in &mut self.rows[y][x + 1..x + w] {
            *slot = Slot::Covered;
        }
        self.cursor.0 += w;
    }

    fn feed(&mut self, bytes: &[u8]) {
        let text = std::str::from_utf8(bytes).expect("utf-8");
        let mut rest = text;
        while !rest.is_empty() {
            if let Some(after) = rest.strip_prefix("\x1b[") {
                let end = after.find(|c: char| ('\x40'..='\x7e').contains(&c)).expect("a final byte");
                let (params, final_byte) = (&after[..end], &after[end..=end]);
                if final_byte == "H" {
                    let mut it = params.split(';').map(|n| n.parse::<usize>().unwrap_or(1));
                    let row = it.next().unwrap_or(1);
                    let col = it.next().unwrap_or(1);
                    self.cursor = (col - 1, row - 1);
                }
                rest = &after[end + 1..];
                continue;
            }
            let next = rest.find('\x1b').unwrap_or(rest.len());
            for g in graphemes(&rest[..next]) {
                self.put(g);
            }
            rest = &rest[next..];
        }
    }
}

/// What the screen must show for ratatui's frame `buffer` on a terminal
/// that draws a grapheme `glyph_width` cells wide: a cell ratatui counts as
/// covered shows the glyph when the terminal drew it that wide, else the
/// blank ratatui keeps there.
fn expected(buffer: &Buffer, glyph_width: fn(&str) -> usize) -> Vec<Vec<Slot>> {
    let area = buffer.area;
    (0..area.height)
        .map(|y| {
            let mut row = Vec::new();
            let mut x = 0;
            while x < area.width {
                let cell = &buffer[(x, y)];
                let w = usize::from(cell.symbol().cell_width().max(1));
                row.push(Slot::Glyph(cell.symbol().to_owned()));
                for k in 1..w {
                    let covered = &buffer[(x + k as u16, y)];
                    row.push(if k < glyph_width(cell.symbol()) {
                        Slot::Covered
                    } else {
                        Slot::Glyph(covered.symbol().to_owned())
                    });
                }
                x += w as u16;
            }
            row
        })
        .collect()
}

fn shown(rows: &[Vec<Slot>]) -> Vec<String> {
    rows.iter()
        .map(|r| {
            r.iter()
                .map(|s| match s {
                    Slot::Glyph(g) => g.as_str(),
                    Slot::Covered => "",
                })
                .collect()
        })
        .collect()
}

/// The conversation as it streams and scrolls: plain rows, rows with emoji
/// (VS16 sequences among them), bold and coloured refusal text.
fn frames() -> Vec<Vec<Line<'static>>> {
    let warn = Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let all: Vec<Line<'static>> = vec![
        Line::from("Phase 1 edits as the first item; they don't collide"),
        Line::from(vec![
            Span::raw("⚠️ agy was refused 1 action: "),
            Span::styled("It comes back in 1 turn(s) if", warn),
        ]),
        Line::from("  ⎿ Read 6 files, ran 1 command (ctrl+o to expand)"),
        Line::from("🔀 plan_team: 3 items, 8 ranges"),
        Line::from("ℹ️ Updating a team works on the complex tier"),
        Line::from("🚫 refused ✻ ⇄ spot-check, commit, and push it"),
        Line::from("🗺️ the map; plain text after it 1 s s e t ;"),
        Line::from("pnpm run dialogs:check && npm run patterns:"),
    ];
    let mut out = Vec::new();
    // Plain text everywhere first, so any cell left behind is a letter.
    out.push((0..8).map(|n| Line::from(format!("{n}abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOP"))).collect());
    // Then the conversation scrolling a row at a time, and back.
    for top in 0..all.len() {
        out.push(all.iter().skip(top).chain(all.iter().take(top)).cloned().collect());
    }
    // The same rows shifted sideways under the emoji.
    out.push(
        all.iter()
            .map(|l| {
                let mut spans = vec![Span::raw("  ")];
                spans.extend(l.spans.iter().cloned());
                Line::from(spans)
            })
            .collect(),
    );
    out.push(all.clone());
    out
}

/// Draws every frame through `backend` and checks the emulator after each.
fn run<B>(mut term: Terminal<B>, out: &Shared, glyph_width: fn(&str) -> usize) -> Result<(), String>
where
    B: Backend,
    B::Error: std::fmt::Debug,
{
    let mut screen = Emulator::new(48, 8, glyph_width);
    for (n, lines) in frames().into_iter().enumerate() {
        let done = term.draw(|f| f.render_widget(Paragraph::new(lines.clone()), f.area())).expect("drawn");
        let want = expected(done.buffer, glyph_width);
        screen.feed(&out.take());
        if screen.rows != want {
            return Err(format!(
                "frame {n}: the screen shows\n{:#?}\nbut the frame is\n{:#?}",
                shown(&screen.rows),
                shown(&want)
            ));
        }
    }
    Ok(())
}

/// What the backend wrote, shared with the test.
#[derive(Clone, Default)]
struct Shared(std::rc::Rc<std::cell::RefCell<Vec<u8>>>);

impl Shared {
    fn take(&self) -> Vec<u8> {
        std::mem::take(&mut self.0.borrow_mut())
    }
}

impl std::io::Write for Shared {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn fixed() -> TerminalOptions {
    TerminalOptions { viewport: Viewport::Fixed(Rect::new(0, 0, 48, 8)) }
}

fn painted(glyph_width: fn(&str) -> usize) -> Result<(), String> {
    let out = Shared::default();
    let term = Terminal::with_options(Painter::new(CrosstermBackend::new(out.clone())), fixed()).expect("terminal");
    run(term, &out, glyph_width)
}

#[test]
fn no_cell_is_left_behind_on_a_terminal_that_draws_emoji_wide() {
    painted(wide_emoji).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn no_cell_is_left_behind_on_a_terminal_that_draws_emoji_narrow() {
    painted(narrow_emoji).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn the_bare_backend_left_letters_behind_where_an_emoji_was_drawn_wide() {
    // The bug this module fixes, kept visible: without the painter the cell
    // after `⚠️` is printed one column too far right, and so is the rest of
    // its run.
    let out = Shared::default();
    let term = Terminal::with_options(CrosstermBackend::new(out.clone()), fixed()).expect("terminal");
    let result = run(term, &out, wide_emoji);
    assert!(result.is_err(), "the emulator must catch the stale cells");
}

#[test]
fn formatting_still_reaches_the_terminal() {
    let out = Shared::default();
    let mut term = Terminal::with_options(Painter::new(CrosstermBackend::new(out.clone())), fixed()).expect("terminal");
    let lines = frames().remove(1);
    term.draw(|f| f.render_widget(Paragraph::new(lines.clone()), f.area())).expect("drawn");
    let out = String::from_utf8(out.take()).expect("utf-8");
    assert!(out.contains("\x1b[1m"), "bold is sent");
    assert!(out.contains("⚠\u{fe0f}"), "the emoji is sent whole, selector included");
    assert!(out.contains("🔀") && out.contains("ℹ\u{fe0f}") && out.contains("🗺\u{fe0f}"));
}

#[test]
fn one_width_for_emoji_and_plain_text() {
    assert_eq!(width("abc"), 3);
    assert_eq!(width("⚠️"), 2, "an emoji-presentation sequence is two cells");
    assert_eq!(width("ℹ️ note"), 7);
    assert_eq!(width("🔀"), 2);
    assert_eq!(width("⎿ ✻ ⇄"), 5);
    assert_eq!(width("👩‍💻"), 2, "a ZWJ sequence is one glyph");
    assert_eq!(width("a\u{7}b"), 2, "a control character takes no cell");
    // Clipping never cuts a grapheme and never overflows.
    assert_eq!(clip("⚠️ x", 1), "");
    assert_eq!(clip("⚠️ x", 2), "⚠️");
    assert_eq!(clip("a⚠️", 2), "a");
    assert_eq!(clip("plain", 3), "pla");
}

#[test]
fn a_wide_cell_is_painted_after_the_cells_it_covers_and_ends_its_run() {
    let a = Cell::new("a");
    let warn = Cell::new("⚠\u{fe0f}");
    let blank = Cell::new(" ");
    let b = Cell::new("b");
    let cells = [(0, 0, &a), (1, 0, &warn), (2, 0, &blank), (3, 0, &b), (4, 0, &b)];
    let runs = paint_runs(&cells);
    let order: Vec<Vec<u16>> = runs.iter().map(|r| r.iter().map(|(x, _, _)| *x).collect()).collect();
    assert_eq!(order, vec![vec![0], vec![2], vec![1], vec![3, 4]]);
}

#[test]
fn wrapping_counts_an_emoji_as_ratatui_draws_it_beside_plain_rows() {
    use crate::screen::markdown::{wrap_words, Emph};
    use crate::screen::state::wrap;
    // Plain rows and emoji rows wrap to the same width; no row overflows it
    // (an overflowing row lost its last letter at the edge) and no emoji is
    // split from its variation selector.
    let text = "plain row here\n⚠️ agy was refused\nℹ️ℹ️ℹ️ℹ️\n🔀 merge";
    let rows = wrap(text, 6);
    assert!(rows.iter().all(|r| width(r) <= 6), "{rows:?}");
    assert_eq!(rows.concat(), text.replace('\n', ""));
    assert!(rows.contains(&"ℹ️ℹ️ℹ️".to_owned()), "{rows:?}");
    assert!(rows.iter().all(|r| !r.starts_with('\u{fe0f}')), "{rows:?}");

    let bold = vec![(Emph::Plain, "⚠️ ".to_owned()), (Emph::Bold, "It comes back in 1 turn(s)".to_owned())];
    let wrapped = wrap_words(&bold, 10, 0);
    for row in &wrapped {
        let w: usize = row.iter().map(|(_, t)| width(t)).sum();
        assert!(w <= 10, "{wrapped:?}");
    }
    assert_eq!(wrapped[0][0], (Emph::Plain, "⚠️ ".to_owned()), "the emoji keeps its selector");
    assert!(wrapped.iter().skip(1).all(|r| r.iter().all(|(e, _)| *e == Emph::Bold)), "bold survives the wrap");
}
