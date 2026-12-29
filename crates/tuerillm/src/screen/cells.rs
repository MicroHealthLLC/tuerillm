//! TERMINAL CELLS: how wide a piece of text is on screen, and the painter that
//! puts ratatui's changed cells there without leaving any behind.
//!
//! ONE WIDTH, EVERYWHERE. ratatui lays a frame out GRAPHEME by grapheme
//! (`⚠️` is `U+26A0 U+FE0F`, one grapheme, two cells — the variation selector
//! asks for the emoji presentation, which terminals draw wide). Summing the
//! width of each CHAR instead (`1 + 0`) called the same text one cell
//! narrower, so a row wrapped or clipped here overflowed the row ratatui
//! drew. [`width`], [`graphemes`] and [`clip`] are the measure the wrap, the
//! clip and the painter all use, and they are ratatui's own.
//!
//! THE PAINTER ([`Painter`]) wraps the real backend. ratatui's diff sends,
//! after a changed emoji-presentation sequence, the cell it covers on the
//! right (so a terminal that drew the emoji narrow does not keep a stale
//! character there), and the crossterm backend then prints that cell WITHOUT
//! moving the cursor, because its column follows the emoji's. A terminal
//! that drew the emoji two cells wide has its cursor one column further on,
//! so that blank — and every changed cell after it in the run — landed one
//! column to the right. ratatui believed those cells were drawn where they
//! belong and never sent them again: letters stuck in fixed columns all over
//! the conversation while it streamed and scrolled, one more for every emoji
//! on the row. The painter sends the covered cells FIRST and the wide cell
//! after them, each from an explicit position, and starts a new run (a
//! cursor move) after every wide cell. A terminal that draws the emoji wide
//! paints it over the blanks; one that draws it narrow keeps the blanks.
//! Either way the screen is what ratatui thinks it is.

use ratatui::backend::{Backend, ClearType, WindowSize};
use ratatui::buffer::{Cell, CellWidth};
use ratatui::layout::{Position, Size};
use unicode_segmentation::UnicodeSegmentation;

/// `text` as the graphemes a terminal draws, each one cell or more.
pub fn graphemes(text: &str) -> impl Iterator<Item = &str> {
    text.graphemes(true)
}

/// How many cells one grapheme takes: ratatui's own measure, 0 for a
/// control character (ratatui drops those).
pub fn grapheme_width(grapheme: &str) -> usize {
    if grapheme.chars().any(char::is_control) {
        return 0;
    }
    usize::from(grapheme.cell_width())
}

/// How many cells `text` takes on screen.
pub fn width(text: &str) -> usize {
    graphemes(text).map(grapheme_width).sum()
}

/// [`width`] as a method, for `str` and `String` alike.
pub trait TextWidth {
    /// How many cells this text takes on screen.
    fn text_width(&self) -> usize;
}

impl TextWidth for str {
    fn text_width(&self) -> usize {
        width(self)
    }
}

/// `text` cut to `max` cells, never inside a grapheme.
pub fn clip(text: &str, max: usize) -> String {
    let mut out = String::new();
    let mut used = 0;
    for g in graphemes(text) {
        let w = grapheme_width(g);
        if used + w > max {
            break;
        }
        out.push_str(g);
        used += w;
    }
    out
}

/// The backend every frame is painted through (see the module's notes).
#[derive(Debug)]
pub struct Painter<B> {
    inner: B,
}

impl<B> Painter<B> {
    pub const fn new(inner: B) -> Self {
        Self { inner }
    }
}

/// The changed cells in the order they are painted, cut into runs: each run
/// starts with an explicit cursor move (the backend moves the cursor before
/// the first cell of every `draw`), so a column never depends on how wide
/// the terminal drew the cell before it. A wide cell's covered cells come in
/// runs before it, and the wide cell ends its run.
pub fn paint_runs<'a>(cells: &[(u16, u16, &'a Cell)]) -> Vec<Vec<(u16, u16, &'a Cell)>> {
    let mut runs: Vec<Vec<(u16, u16, &'a Cell)>> = Vec::new();
    let mut run: Vec<(u16, u16, &'a Cell)> = Vec::new();
    let mut i = 0;
    while i < cells.len() {
        let (x, y, cell) = cells[i];
        let w = cell.symbol().cell_width();
        if w <= 1 {
            run.push(cells[i]);
            i += 1;
            continue;
        }
        if !run.is_empty() {
            runs.push(std::mem::take(&mut run));
        }
        let end = x.saturating_add(w);
        let mut j = i + 1;
        while j < cells.len() && cells[j].1 == y && cells[j].0 > x && cells[j].0 < end {
            runs.push(vec![cells[j]]);
            j += 1;
        }
        runs.push(vec![(x, y, cell)]);
        i = j;
    }
    if !run.is_empty() {
        runs.push(run);
    }
    runs
}

impl<B: Backend> Backend for Painter<B> {
    type Error = B::Error;

    fn draw<'a, I>(&mut self, content: I) -> Result<(), Self::Error>
    where
        I: Iterator<Item = (u16, u16, &'a Cell)>,
    {
        let cells: Vec<(u16, u16, &'a Cell)> = content.collect();
        for run in paint_runs(&cells) {
            self.inner.draw(run.into_iter())?;
        }
        Ok(())
    }

    fn append_lines(&mut self, n: u16) -> Result<(), Self::Error> {
        self.inner.append_lines(n)
    }

    fn hide_cursor(&mut self) -> Result<(), Self::Error> {
        self.inner.hide_cursor()
    }

    fn show_cursor(&mut self) -> Result<(), Self::Error> {
        self.inner.show_cursor()
    }

    fn get_cursor_position(&mut self) -> Result<Position, Self::Error> {
        self.inner.get_cursor_position()
    }

    fn set_cursor_position<P: Into<Position>>(&mut self, position: P) -> Result<(), Self::Error> {
        self.inner.set_cursor_position(position)
    }

    fn clear(&mut self) -> Result<(), Self::Error> {
        self.inner.clear()
    }

    fn clear_region(&mut self, clear_type: ClearType) -> Result<(), Self::Error> {
        self.inner.clear_region(clear_type)
    }

    fn size(&self) -> Result<Size, Self::Error> {
        self.inner.size()
    }

    fn window_size(&mut self) -> Result<WindowSize, Self::Error> {
        self.inner.window_size()
    }

    fn flush(&mut self) -> Result<(), Self::Error> {
        self.inner.flush()
    }
}

#[cfg(test)]
#[path = "cells_tests.rs"]
mod tests;
