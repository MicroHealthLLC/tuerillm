//! THE ONE DRAW FUNCTION: the [`App`] onto a ratatui frame (TueriDev's
//! `tui/view.rs` layout). The menu bar is row one, the status line the last
//! row, and only the conversation scrolls, inside its own box.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;

use super::cells::TextWidth;
use super::menu_bar::{self, MENUS};
use super::state::{input_view, scroll_bar_thumb, App, Busy, MAX_INPUT_ROWS};

fn clip(text: &str, width: usize) -> String {
    super::cells::clip(text, width)
}

/// The glyphs the working indicator cycles through.
pub const SPINNER: [&str; 10] = ["·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢"];
pub const SPINNER_MS: u128 = 120;

fn format_elapsed(d: std::time::Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s}s")
    } else {
        format!("{}m {:02}s", s / 60, s % 60)
    }
}

fn status_text(app: &App) -> (String, String) {
    let model = if app.model.is_empty() { "no model" } else { app.model.as_str() };
    let left =
        format!(" ⏵⏵ {} · {} · {}", app.mode, model, if app.server.is_empty() { "not connected" } else { &app.server });
    let right = if app.picker.is_some() {
        "↑↓ choose · Enter select · Esc close "
    } else if app.open_menu.is_some() {
        "←→ menus · ↑↓ choose · Enter run · Esc close "
    } else if !app.slash_menu().is_empty() {
        "↑↓ choose · Tab complete · Enter run · Esc close "
    } else if app.busy.is_some() {
        "^O thinking · esc stop "
    } else {
        "F10 menus · / commands · ^O thinking · ^D exit "
    };
    (left, right.to_owned())
}

pub fn draw(frame: &mut Frame<'_>, app: &App) {
    let areas = app.areas();
    let width = usize::from(areas.header.width);
    let theme = &app.theme;

    frame.render_widget(menu_bar_line(app, width), areas.header);

    // The conversation.
    let text_w = usize::from(areas.conversation.width);
    let height = usize::from(areas.conversation.height);
    let total = app.row_count(text_w);
    let top = app.top();
    let shown: Vec<Line<'_>> = app
        .visible_rows(text_w, top, height)
        .into_iter()
        .map(|row| Line::from(row.into_iter().map(|(style, text)| Span::styled(text, style)).collect::<Vec<_>>()))
        .collect();
    frame.render_widget(Paragraph::new(shown), areas.conversation);

    if let Some((start, size)) = scroll_bar_thumb(total, height, top) {
        let bar: Vec<Line<'_>> = (0..height)
            .map(|row| {
                if row >= start && row < start + size {
                    Line::from("█")
                } else {
                    Line::from(Span::styled("│", theme.muted))
                }
            })
            .collect();
        frame.render_widget(Paragraph::new(bar), areas.scroll_bar);
    }

    // The system monitor.
    if areas.monitor.height > 0 {
        if let Some(panel) = &app.monitor {
            let lines: Vec<Line<'_>> = panel
                .lines(width, theme)
                .into_iter()
                .take(usize::from(areas.monitor.height))
                .map(|row| Line::from(row.into_iter().map(|(st, t)| Span::styled(t, st)).collect::<Vec<_>>()))
                .collect();
            frame.render_widget(Paragraph::new(lines), areas.monitor);
        }
    }

    // The working indicator.
    if areas.activity.height > 0 {
        if let Some(busy) = &app.busy {
            let elapsed = app.busy_since.elapsed();
            let glyph = SPINNER[((elapsed.as_millis() / SPINNER_MS) as usize) % SPINNER.len()];
            let what = match busy {
                Busy::Reply => format!("{} is replying…", if app.model.is_empty() { "The model" } else { &app.model }),
                Busy::Command(c) => format!("Running {c}…"),
                Busy::Loading(m) => format!("Loading {m}…"),
            };
            let tail = if app.activity.is_empty() { String::new() } else { format!(" · {}", app.activity) };
            let rest =
                clip(&format!(" {what} ({} · esc to stop){tail}", format_elapsed(elapsed)), width.saturating_sub(2));
            let line = Line::from(vec![
                Span::styled(glyph, theme.accent.add_modifier(Modifier::BOLD)),
                Span::styled(rest, theme.accent),
            ]);
            frame.render_widget(Paragraph::new(line), areas.activity);
        }
    }

    // The rule above the input, carrying the hint.
    let hint = if app.hint.is_empty() { String::new() } else { format!(" {} ", app.hint) };
    let rule = format!("{hint}{}", "─".repeat(width.saturating_sub(hint.text_width())));
    frame.render_widget(Paragraph::new(clip(&rule, width)).style(theme.muted), areas.rule);

    // The input.
    let input = input_view(&app.input, app.cursor, width, usize::from(areas.input.height).min(MAX_INPUT_ROWS));
    let lines: Vec<Line<'_>> = input
        .rows
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            if i == 0 && row.starts_with("› ") {
                Line::from(vec![Span::styled("› ", theme.user), Span::raw(row["› ".len()..].to_owned())])
            } else {
                Line::from(row)
            }
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), areas.input);
    if app.open_menu.is_none() && app.picker.is_none() {
        frame.set_cursor_position((areas.input.x + input.cursor.0, areas.input.y + input.cursor.1));
    }
    if areas.rule_below.height > 0 {
        frame.render_widget(Paragraph::new("─".repeat(width)).style(theme.muted), areas.rule_below);
    }

    // Under the box: a picker, or the slash menu.
    let rows = usize::from(areas.panel.height);
    let panel: Vec<Line<'_>> = if let Some(p) = &app.picker {
        let room = rows.saturating_sub(1);
        let first = if p.at >= room { p.at + 1 - room } else { 0 };
        let mut out = vec![Line::from(Span::styled(
            clip(&format!("? {}", p.title), width),
            Style::default().add_modifier(Modifier::BOLD),
        ))];
        for (i, (label, hint, _)) in p.items.iter().enumerate().skip(first).take(room) {
            let text =
                clip(&format!("  {label}{}", if hint.is_empty() { String::new() } else { format!("  {hint}") }), width);
            out.push(if i == p.at {
                Line::from(Span::styled(text, Style::default().add_modifier(Modifier::REVERSED)))
            } else {
                Line::from(vec![
                    Span::raw(clip(&format!("  {label}"), width)),
                    Span::styled(clip(&format!("  {hint}"), width.saturating_sub(label.text_width() + 2)), theme.muted),
                ])
            });
        }
        out
    } else {
        let menu = app.slash_menu();
        let selected = app.slash_selected(menu.len());
        let first = if selected >= rows { selected + 1 - rows } else { 0 };
        let label = |c: &super::commands::Command| {
            if c.args.is_empty() {
                format!("/{}", c.name)
            } else {
                format!("/{} {}", c.name, c.args)
            }
        };
        let col = menu.iter().map(|c| label(c).text_width()).max().unwrap_or(0).min(36).min(width / 2) + 2;
        menu.iter()
            .enumerate()
            .skip(first)
            .take(rows)
            .map(|(i, c)| {
                let full = label(c);
                let room = col.saturating_sub(2);
                let name =
                    if full.text_width() > room { format!("{}…", clip(&full, room.saturating_sub(1))) } else { full };
                let pad = " ".repeat(col.saturating_sub(name.text_width()));
                if i == selected {
                    Line::from(Span::styled(
                        clip(&format!("  {name}{pad}{}", c.summary), width),
                        Style::default().add_modifier(Modifier::REVERSED),
                    ))
                } else {
                    Line::from(vec![
                        Span::raw(clip(&format!("  {name}{pad}"), width)),
                        Span::styled(clip(c.summary, width.saturating_sub(col + 2)), theme.muted),
                    ])
                }
            })
            .collect()
    };
    frame.render_widget(Paragraph::new(panel), areas.panel);

    // The status line.
    let (left, right) = status_text(app);
    let status = if left.text_width() + right.text_width() < width {
        let gap = width - left.text_width() - right.text_width();
        format!("{left}{}{right}", " ".repeat(gap))
    } else if right.text_width() * 2 <= width {
        let room = width - right.text_width() - 2;
        format!("{}… {right}", clip(&left, room))
    } else {
        clip(&left, width)
    };
    frame.render_widget(Paragraph::new(status).style(Style::default().add_modifier(Modifier::REVERSED)), areas.status);

    if let Some((menu, at)) = app.open_menu {
        draw_menu(frame, menu, at, app.size);
    }
}

/// The bar: the menus on the left, the version (and an update badge) on the right.
fn menu_bar_line(app: &App, width: usize) -> Paragraph<'static> {
    let bar = Style::default().add_modifier(Modifier::REVERSED);
    let mut spans = vec![Span::styled(" ".to_owned(), bar)];
    let mut used = 1;
    for (i, menu) in MENUS.iter().enumerate() {
        let text = menu_bar::label(menu.title);
        if used + text.text_width() + 2 > width {
            break;
        }
        let style =
            if app.open_menu.map(|(m, _)| m) == Some(i) { Style::default().add_modifier(Modifier::BOLD) } else { bar };
        spans.push(Span::styled(" ".to_owned(), style));
        spans.extend(mnemonic_spans(menu.title, style));
        spans.push(Span::styled(" ".to_owned(), style));
        used += text.text_width() + 2;
    }
    let name = format!("TueriLLM {} ", app.version);
    let badge = app.update.as_ref().map(|v| format!(" ⬆ {v} available "));
    let need = name.text_width() + badge.as_ref().map_or(0, |b| b.text_width());
    if used + need < width {
        spans.push(Span::styled(" ".repeat(width - used - need), bar));
        if let Some(b) = badge {
            spans.push(Span::styled(b, app.theme.warning.add_modifier(Modifier::REVERSED | Modifier::BOLD)));
        }
        spans.push(Span::styled(name, bar.add_modifier(Modifier::BOLD)));
    } else {
        spans.push(Span::styled(" ".repeat(width.saturating_sub(used)), bar));
    }
    Paragraph::new(Line::from(spans))
}

fn mnemonic_spans(raw: &'static str, style: Style) -> Vec<Span<'static>> {
    let text = menu_bar::label(raw);
    let Some(at) = menu_bar::mnemonic_index(raw) else {
        return vec![Span::styled(text, style)];
    };
    let before: String = text.chars().take(at).collect();
    let letter: String = text.chars().skip(at).take(1).collect();
    let after: String = text.chars().skip(at + 1).collect();
    vec![
        Span::styled(before, style),
        Span::styled(letter, style.add_modifier(Modifier::UNDERLINED)),
        Span::styled(after, style),
    ]
}

/// The open menu: a bordered box under its title, the highlighted item reversed.
fn draw_menu(frame: &mut Frame<'_>, menu: usize, at: usize, size: (u16, u16)) {
    let area = menu_bar::dropdown(menu, size.0, size.1);
    if area.width < 4 || area.height < 3 {
        return;
    }
    frame.render_widget(Clear, area);
    let inner = usize::from(area.width) - 2;
    let items = MENUS[menu].items;
    let mut lines = vec![Line::from(format!("┌{}┐", "─".repeat(inner)))];
    for (i, item) in items.iter().enumerate().take(usize::from(area.height) - 2) {
        if item.is_separator() {
            lines.push(Line::from(format!("├{}┤", "─".repeat(inner))));
            continue;
        }
        let style = if i == at { Style::default().add_modifier(Modifier::REVERSED) } else { Style::default() };
        let text = menu_bar::label(item.label);
        let gap = inner.saturating_sub(text.text_width() + item.key.text_width() + 2);
        let mut spans = vec![Span::raw("│"), Span::styled(" ".to_owned(), style)];
        spans.extend(mnemonic_spans(item.label, style));
        spans.push(Span::styled(" ".repeat(gap), style));
        spans.push(Span::styled(item.key.to_owned(), style.add_modifier(Modifier::DIM)));
        spans.push(Span::styled(" ".to_owned(), style));
        spans.push(Span::raw("│"));
        lines.push(Line::from(spans));
    }
    lines.push(Line::from(format!("└{}┘", "─".repeat(inner))));
    frame.render_widget(Paragraph::new(lines), area);
}
