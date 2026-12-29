//! THE ASSISTANT'S MARKDOWN, ON A TERMINAL — and made stable while it streams.
//!
//! [`stabilize`] is the streaming markdown stabilizer: for the partial text
//! received so far it closes or hides what is half written at the TAIL, so a
//! renderer does not flicker between "raw characters" and "formatted" as
//! each chunk lands (the idea of opencode's `packages/patchmark`; our own
//! code). Ported from TueriDev's `crates/tueridev-cli/src/tui/markdown.rs`;
//! both are held to the same vectors, `tests/fixtures/streaming-markdown.json`.
//! Change them, and the fixture, together.
//!
//! - An unclosed ``` (or ~~~) fence is CLOSED, so it renders as an open code
//!   block rather than as raw text that turns into code later.
//! - A last line that is only the start of a fence (`` ` `` or ``` `` ```) is
//!   left out until it is one.
//! - On the last line (outside code), an emphasis or code-span opener that is
//!   not closed yet (`**`, `*`, `__`, `_`, `` ` ``) is hidden: the words show
//!   now, the emphasis when its closer arrives.
//! - A half link — `[text` or `[text](ur` — shows its text only.
//!
//! Only the tail is touched: a finished line is never rewritten, and a
//! finished answer is rendered as written ([`render`] with `streaming`
//! false).
//!
//! [`render`] then turns markdown into styled segments for the full-screen
//! session: headings, emphasis, inline code, fenced code, bullets and links.

/// How one run of text is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Emph {
    Plain,
    Bold,
    Italic,
    /// Inline code and the lines of a code block.
    Code,
    Heading,
    /// A fence line (```` ```rust ````), drawn quietly.
    Fence,
    /// A link's text.
    Link,
    /// A link's address, after its text.
    Quiet,
}

/// One line as segments.
pub type StyledLine = Vec<(Emph, String)>;

/// A fence line: at most three spaces, then three or more `` ` `` or `~`;
/// (char, run length, the rest of the line).
fn fence_of(line: &str) -> Option<(char, usize, &str)> {
    let rest = line.trim_start_matches(' ');
    if line.len() - rest.len() > 3 {
        return None;
    }
    let ch = rest.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let len = rest.chars().take_while(|c| *c == ch).count();
    if len < 3 {
        return None;
    }
    // `ch` is ASCII: `len` characters are `len` bytes.
    let info = &rest[len..];
    if ch == '`' && info.contains('`') {
        return None;
    }
    Some((ch, len, info))
}

/// The fence still open after `lines`, as (char, length).
fn open_fence<'a>(lines: impl Iterator<Item = &'a str>) -> Option<(char, usize)> {
    let mut open: Option<(char, usize)> = None;
    for line in lines {
        match (open, fence_of(line)) {
            (None, Some((ch, len, _))) => open = Some((ch, len)),
            (Some((och, olen)), Some((ch, len, info))) if ch == och && len >= olen && info.trim().is_empty() => {
                open = None;
            }
            _ => {}
        }
    }
    open
}

/// A line that is only the beginning of a fence: one or two `` ` `` or `~`
/// (after at most three spaces).
fn partial_fence(line: &str, ch: Option<char>) -> bool {
    let rest = line.trim_start_matches(' ');
    if line.len() - rest.len() > 3 || rest.is_empty() {
        return false;
    }
    let first = rest.chars().next().unwrap_or(' ');
    let wanted = ch.unwrap_or(first);
    (first == '`' || first == '~') && first == wanted && rest.chars().all(|c| c == first)
}

/// [`partial_fence`] while a fence of `len` is open: fewer of its characters
/// than would close it.
fn partial_closer(line: &str, (ch, len): (char, usize)) -> bool {
    partial_fence(line, Some(ch)) && line.trim_start_matches(' ').chars().count() < len
}

/// The stable form of a partial answer (see the module's head).
pub fn stabilize(text: &str) -> String {
    let (body, last) = match text.rfind('\n') {
        Some(at) => (&text[..=at], &text[at + 1..]),
        None => ("", text),
    };
    let body_lines = || body.strip_suffix('\n').into_iter().flat_map(|b| b.split('\n'));
    let before = open_fence(body_lines());
    match before {
        None if partial_fence(last, None) => return body.to_owned(),
        Some(open) if partial_closer(last, open) => return close_fence(body, open),
        _ => {}
    }
    if let Some(open) = open_fence(body_lines().chain(std::iter::once(last))) {
        return close_fence(text, open);
    }
    if before.is_some() || fence_of(last).is_some() {
        // The last line closed a fence (or is one): nothing inline to fix.
        return text.to_owned();
    }
    format!("{body}{}", stabilize_line(last))
}

fn close_fence(text: &str, (ch, len): (char, usize)) -> String {
    let mut out = text.to_owned();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.extend(std::iter::repeat_n(ch, len));
    out
}

/// The index of the first `want` at or after `from` that is not escaped.
fn find_unescaped(chars: &[char], from: usize, want: char) -> Option<usize> {
    let mut i = from;
    while i < chars.len() {
        if chars[i] == '\\' {
            i += 2;
            continue;
        }
        if chars[i] == want {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The start of a run of exactly `len` backticks at or after `from`.
fn find_backticks(chars: &[char], from: usize, len: usize) -> Option<usize> {
    let mut i = from;
    while i < chars.len() {
        if chars[i] == '`' {
            let run = chars[i..].iter().take_while(|c| **c == '`').count();
            if run == len {
                return Some(i);
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

fn blank(c: Option<char>) -> bool {
    c.is_none_or(char::is_whitespace)
}

/// The last line with its unclosed openers hidden.
fn stabilize_line(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut hide = vec![false; n];
    // Openers not closed yet: (index, char, size).
    let mut open: Vec<(usize, char, usize)> = Vec::new();
    // A complete link's `(address)`, skipped: (start, end inclusive).
    let mut skips: Vec<(usize, usize)> = Vec::new();
    let mut stop = n;
    let mut i = 0;
    while i < stop {
        if let Some(&(_, end)) = skips.iter().find(|(start, _)| *start == i) {
            i = end + 1;
            continue;
        }
        let c = chars[i];
        match c {
            '\\' => i += 2,
            '`' => {
                let run = chars[i..].iter().take_while(|c| **c == '`').count();
                if let Some(close) = find_backticks(&chars, i + run, run) {
                    i = close + run;
                } else {
                    // An unclosed code span: hide its opener; the rest is code.
                    hide[i..i + run].iter_mut().for_each(|h| *h = true);
                    break;
                }
            }
            '[' => {
                let bang = i > 0 && chars[i - 1] == '!';
                let mut half = false;
                match find_unescaped(&chars, i + 1, ']') {
                    None => half = true,
                    Some(close) if chars.get(close + 1) == Some(&'(') => {
                        match find_unescaped(&chars, close + 2, ')') {
                            Some(end) => skips.push((close + 1, end)),
                            None => {
                                // `[text](ur`: the text only.
                                half = true;
                                hide[close..].iter_mut().for_each(|h| *h = true);
                                stop = close;
                            }
                        }
                    }
                    Some(_) => {}
                }
                if half {
                    hide[i] = true;
                    if bang {
                        hide[i - 1] = true;
                    }
                }
                i += 1;
            }
            '*' | '_' => {
                let run = chars[i..].iter().take_while(|x| **x == c).count();
                let prev = i.checked_sub(1).map(|p| chars[p]);
                let next = chars.get(i + run).copied();
                let left = !blank(next);
                let right = !blank(prev);
                let (can_open, can_close) = if c == '_' {
                    (
                        left && !prev.is_some_and(char::is_alphanumeric),
                        right && !next.is_some_and(char::is_alphanumeric),
                    )
                } else {
                    (left, right)
                };
                // A run at the very end may still be an opener.
                let at_end = i + run >= stop;
                let (mut k, mut p) = (run, i);
                while k > 0 {
                    let closing =
                        if can_close { open.iter().rposition(|e| e.1 == c).filter(|&t| k >= open[t].2) } else { None };
                    if let Some(top) = closing {
                        let size = open[top].2;
                        open.truncate(top);
                        k -= size;
                        p += size;
                        continue;
                    }
                    if can_open || at_end {
                        let size = k.min(2);
                        open.push((p, c, size));
                        k -= size;
                        p += size;
                        continue;
                    }
                    break;
                }
                i += run;
            }
            _ => i += 1,
        }
    }
    for (at, _, size) in open {
        hide[at..at + size].iter_mut().for_each(|h| *h = true);
    }
    chars.iter().zip(hide).filter(|(_, hidden)| !hidden).map(|(c, _)| *c).collect()
}

// ── Rendering ────────────────────────────────────────────────────────────────

/// `text` as styled lines: stabilized first when it is still `streaming`.
/// Tables are drawn at their natural width.
#[cfg(test)]
pub fn render(text: &str, streaming: bool) -> Vec<StyledLine> {
    render_at(text, streaming, usize::MAX)
}

/// [`render`] for a screen `width` columns wide: a table is drawn with
/// borders and fitted to it, its cells wrapped by word.
pub fn render_at(text: &str, streaming: bool, width: usize) -> Vec<StyledLine> {
    let stable;
    let text = if streaming {
        stable = stabilize(text);
        stable.as_str()
    } else {
        text
    };
    let mut lines = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let source: Vec<&str> = text.split('\n').collect();
    let mut at = 0;
    while at < source.len() {
        let line = source[at];
        at += 1;
        if fence.is_none() && is_table_row(line) && source.get(at).is_some_and(|next| is_table_divider(next)) {
            let mut rows = vec![table_cells(line)];
            at += 1;
            while at < source.len() && is_table_row(source[at]) {
                rows.push(table_cells(source[at]));
                at += 1;
            }
            lines.extend(render_table(&rows, width));
            continue;
        }
        match (fence, fence_of(line)) {
            (None, Some((ch, len, _))) => {
                fence = Some((ch, len));
                lines.push(vec![(Emph::Fence, line.to_owned())]);
            }
            (Some((och, olen)), Some((ch, len, info))) if ch == och && len >= olen && info.trim().is_empty() => {
                fence = None;
                lines.push(vec![(Emph::Fence, line.to_owned())]);
            }
            (Some(_), _) => lines.push(vec![(Emph::Code, line.to_owned())]),
            (None, None) => lines.push(render_line(line)),
        }
    }
    lines
}

/// One line outside code.
fn render_line(line: &str) -> StyledLine {
    // `# Heading` … `###### Heading`.
    let hashes = line.chars().take_while(|c| *c == '#').count();
    if (1..=6).contains(&hashes) && line[hashes..].starts_with(' ') {
        return vec![(Emph::Heading, line[hashes..].trim().to_owned())];
    }
    // `- item`, `* item`, `+ item` → `- item`, keeping the indent (Claude Code's).
    let indent = line.len() - line.trim_start().len();
    let rest = &line[indent..];
    let mut out: StyledLine = Vec::new();
    let body = match rest.get(..2) {
        Some("- " | "* " | "+ ") => {
            out.push((Emph::Plain, format!("{}- ", &line[..indent])));
            &rest[2..]
        }
        _ => line,
    };
    inline(body, Emph::Plain, &mut out);
    if out.is_empty() {
        out.push((Emph::Plain, String::new()));
    }
    out
}

// ── Tables ───────────────────────────────────────────────────────────────────

/// A line of a pipe table: `| a | b |`.
fn is_table_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.len() > 1
}

/// The line under a table's header: `|---|:--:|`.
fn is_table_divider(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.contains('-') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

/// A row's cells, the outer pipes dropped and `\|` kept as a pipe.
fn table_cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').filter(|r| !r.ends_with('\\')).unwrap_or(t);
    let mut cells = vec![String::new()];
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cells.last_mut().expect("a cell").push('|');
                chars.next();
            }
            '|' => cells.push(String::new()),
            _ => cells.last_mut().expect("a cell").push(c),
        }
    }
    cells.into_iter().map(|c| c.trim().to_owned()).collect()
}

/// A table with box borders, fitted to `width`: the widest columns give way
/// first, and each cell wraps by word inside its column.
fn render_table(rows: &[Vec<String>], width: usize) -> Vec<StyledLine> {
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let cells: Vec<Vec<StyledLine>> = rows
        .iter()
        .enumerate()
        .map(|(r, row)| {
            (0..cols)
                .map(|c| {
                    let mut out = Vec::new();
                    inline(
                        row.get(c).map_or("", String::as_str),
                        if r == 0 { Emph::Bold } else { Emph::Plain },
                        &mut out,
                    );
                    out
                })
                .collect()
        })
        .collect();
    let mut widths: Vec<usize> =
        (0..cols).map(|c| cells.iter().map(|row| line_width(&row[c])).max().unwrap_or(0).max(1)).collect();
    let chrome = 3 * cols + 1;
    let room = width.saturating_sub(chrome).max(3 * cols);
    while widths.iter().sum::<usize>() > room {
        let (widest, w) = widths.iter().enumerate().max_by_key(|(_, w)| **w).map(|(i, w)| (i, *w)).expect("a column");
        if w <= 3 {
            break;
        }
        widths[widest] -= 1;
    }
    let border = |left: &str, mid: &str, right: &str| -> StyledLine {
        let bar: Vec<String> = widths.iter().map(|w| "─".repeat(w + 2)).collect();
        vec![(Emph::Plain, format!("{left}{}{right}", bar.join(mid)))]
    };
    let mut out = vec![border("┌", "┬", "┐")];
    for (r, row) in cells.iter().enumerate() {
        if r > 0 {
            out.push(border("├", "┼", "┤"));
        }
        let wrapped: Vec<Vec<StyledLine>> = row.iter().zip(&widths).map(|(cell, w)| wrap_words(cell, *w, 0)).collect();
        let height = wrapped.iter().map(Vec::len).max().unwrap_or(1);
        for n in 0..height {
            let mut line: StyledLine = vec![(Emph::Plain, "│".to_owned())];
            for (cell, w) in wrapped.iter().zip(&widths) {
                let part = cell.get(n).cloned().unwrap_or_default();
                let used = line_width(&part);
                // The header is centred, as Claude Code draws it.
                let (before, after) = if r == 0 {
                    let gap = w.saturating_sub(used);
                    (gap / 2, gap - gap / 2)
                } else {
                    (0, w.saturating_sub(used))
                };
                push(&mut line, Emph::Plain, &format!(" {}", " ".repeat(before)));
                for (emph, text) in part {
                    push(&mut line, emph, &text);
                }
                push(&mut line, Emph::Plain, &format!("{} │", " ".repeat(after)));
            }
            out.push(line);
        }
    }
    out.push(border("└", "┴", "┘"));
    out
}

// ── Wrapping ─────────────────────────────────────────────────────────────────

/// A styled line's width in terminal columns.
pub fn line_width(line: &StyledLine) -> usize {
    line.iter().map(|(_, t)| super::cells::width(t)).sum()
}

/// `line` wrapped to `width` columns BY WORD: a break falls at a space, the
/// spaces at a break are dropped, and only a word longer than a whole row is
/// cut. Rows after the first start with `hang` spaces (a list item's text
/// lines up under its first word).
pub fn wrap_words(line: &StyledLine, width: usize, hang: usize) -> Vec<StyledLine> {
    wrap_styled(line, width, hang, Emph::Plain)
}

/// [`wrap_words`] for any run style (the screen also wraps ANSI-colored command
/// output, styled with ratatui `Style`s); `plain` styles the hanging indent.
pub fn wrap_styled<T: Copy + PartialEq>(
    line: &[(T, String)],
    width: usize,
    hang: usize,
    plain: T,
) -> Vec<Vec<(T, String)>> {
    let width = width.max(1);
    let hang = if hang * 2 > width { 0 } else { hang };
    // The line as words and the spaces between them, each grapheme keeping its
    // style (`⚠️` is one unit, two cells, never split).
    let mut tokens: Vec<Vec<(T, &str)>> = Vec::new();
    for (emph, text) in line {
        for c in super::cells::graphemes(text) {
            let space = c == " ";
            match tokens.last_mut() {
                Some(t) if (t[0].1 == " ") == space => t.push((*emph, c)),
                _ => tokens.push(vec![(*emph, c)]),
            }
        }
    }
    let cw = super::cells::grapheme_width;
    let mut rows: Vec<Vec<(T, &str)>> = vec![Vec::new()];
    let mut used = 0;
    let room = |rows: &Vec<Vec<(T, &str)>>| if rows.len() == 1 { width } else { width - hang };
    let new_row = |rows: &mut Vec<Vec<(T, &str)>>, used: &mut usize| {
        while rows.last().is_some_and(|r| r.last().is_some_and(|(_, c)| *c == " ")) {
            rows.last_mut().expect("a row").pop();
        }
        rows.push(Vec::new());
        *used = 0;
    };
    for token in tokens {
        let w: usize = token.iter().map(|(_, c)| cw(c)).sum();
        let space = token[0].1 == " ";
        if used + w <= room(&rows) {
            rows.last_mut().expect("a row").extend(token);
            used += w;
            continue;
        }
        if space {
            // A break falls here; the spaces go with it.
            new_row(&mut rows, &mut used);
            continue;
        }
        if used > 0 {
            new_row(&mut rows, &mut used);
        }
        for (emph, c) in token {
            if used + cw(c) > room(&rows) && used > 0 {
                new_row(&mut rows, &mut used);
            }
            rows.last_mut().expect("a row").push((emph, c));
            used += cw(c);
        }
    }
    rows.into_iter()
        .enumerate()
        .map(|(n, row)| {
            let mut out: Vec<(T, String)> = Vec::new();
            if n > 0 && hang > 0 {
                out.push((plain, " ".repeat(hang)));
            }
            for (emph, c) in row {
                match out.last_mut() {
                    Some((last, run)) if *last == emph => run.push_str(c),
                    _ => out.push((emph, c.to_owned())),
                }
            }
            out
        })
        .collect()
}

fn push(out: &mut StyledLine, emph: Emph, text: &str) {
    if text.is_empty() {
        return;
    }
    match out.last_mut() {
        Some((last, run)) if *last == emph => run.push_str(text),
        _ => out.push((emph, text.to_owned())),
    }
}

/// The closing `marker` for an opener ending at `from`: right-flanking.
fn find_closer(chars: &[char], from: usize, marker: &[char]) -> Option<usize> {
    let mut i = from;
    while i + marker.len() <= chars.len() {
        if chars[i] == '\\' {
            i += 2;
            continue;
        }
        if chars[i..i + marker.len()] == *marker && i > from && !chars[i - 1].is_whitespace() {
            let after = chars.get(i + marker.len()).copied();
            if marker[0] != '_' || !after.is_some_and(char::is_alphanumeric) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Inline markdown in `text`, drawn as `base` where it is plain.
fn inline(text: &str, base: Emph, out: &mut StyledLine) {
    let chars: Vec<char> = text.chars().collect();
    let mut plain = String::new();
    let mut i = 0;
    let flush = |plain: &mut String, out: &mut StyledLine| {
        push(out, base, plain);
        plain.clear();
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && chars.get(i + 1).is_some_and(|n| n.is_ascii_punctuation()) {
            plain.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '`' {
            let run = chars[i..].iter().take_while(|c| **c == '`').count();
            if let Some(close) = find_backticks(&chars, i + run, run) {
                flush(&mut plain, out);
                let code: String = chars[i + run..close].iter().collect();
                let code = code.strip_prefix(' ').and_then(|c| c.strip_suffix(' ')).unwrap_or(&code);
                push(out, Emph::Code, code);
                i = close + run;
                continue;
            }
        }
        if (c == '*' || c == '_') && base == Emph::Plain {
            let prev = i.checked_sub(1).map(|p| chars[p]);
            let double = chars.get(i + 1) == Some(&c);
            let size = if double { 2 } else { 1 };
            let next = chars.get(i + size).copied();
            let opens = !blank(next) && (c == '*' || !prev.is_some_and(char::is_alphanumeric));
            let marker = &chars[i..i + size];
            if let Some(close) = if opens { find_closer(&chars, i + size, marker) } else { None } {
                flush(&mut plain, out);
                let inner: String = chars[i + size..close].iter().collect();
                inline(&inner, if double { Emph::Bold } else { Emph::Italic }, out);
                i = close + size;
                continue;
            }
        }
        if c == '[' || (c == '!' && chars.get(i + 1) == Some(&'[')) {
            let open = if c == '!' { i + 1 } else { i };
            let link = find_unescaped(&chars, open + 1, ']')
                .filter(|&close| chars.get(close + 1) == Some(&'('))
                .and_then(|close| find_unescaped(&chars, close + 2, ')').map(|end| (close, end)));
            if let Some((close, end)) = link {
                flush(&mut plain, out);
                let label: String = chars[open + 1..close].iter().collect();
                let address: String = chars[close + 2..end].iter().collect();
                push(out, Emph::Link, &label);
                if !address.is_empty() && address != label {
                    push(out, Emph::Quiet, &format!(" ({address})"));
                }
                i = end + 1;
                continue;
            }
        }
        plain.push(c);
        i += 1;
    }
    flush(&mut plain, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vectors the desktop's TypeScript copy is held to as well.
    #[test]
    fn the_shared_vectors_hold() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/streaming-markdown.json")).expect("fixture");
        let cases = fixture["cases"].as_array().expect("cases");
        assert!(cases.len() >= 20);
        for case in cases {
            let input = case["input"].as_str().expect("input");
            let expected = case["expected"].as_str().expect("expected");
            assert_eq!(stabilize(input), expected, "{}", case["name"]);
        }
    }

    #[test]
    fn stabilizing_twice_changes_nothing_more_and_a_finished_text_is_left_alone() {
        for text in ["Hello **wor", "```rust\nfn main() {", "see [the docs](https://exa"] {
            let once = stabilize(text);
            assert_eq!(stabilize(&once), once, "{text}");
        }
        for done in ["a **b** c\n", "```\nx\n```\n", "[a](b) and `c`\n"] {
            assert_eq!(stabilize(done), done);
        }
    }

    fn texts(lines: &[StyledLine]) -> Vec<String> {
        lines.iter().map(|l| l.iter().map(|(_, t)| t.as_str()).collect()).collect()
    }

    #[test]
    fn a_table_is_drawn_with_borders_and_fitted_by_word() {
        let lines = render_at(
            "Reboots\n\n| Host | Status |\n|---|:--|\n| llmnode2 | **up** on 7.0.14 and serving again |\n| pvenode1 | held |\nafter",
            false,
            30,
        );
        let t = texts(&lines);
        assert_eq!(t[0], "Reboots");
        assert_eq!(t[2], "┌──────────┬─────────────────┐");
        assert_eq!(t[3], "│   Host   │     Status      │");
        assert_eq!(t[4], "├──────────┼─────────────────┤");
        assert_eq!(t[5], "│ llmnode2 │ up on 7.0.14    │");
        assert_eq!(t[6], "│          │ and serving     │");
        assert_eq!(t[7], "│          │ again           │");
        assert_eq!(t.last().map(String::as_str), Some("after"));
        assert!(t.iter().all(|l| super::super::cells::width(l) <= 30), "{t:?}");
        // The header is bold and a cell keeps its emphasis.
        assert!(lines[3].contains(&(Emph::Bold, "Host".into())));
        assert!(lines[5].contains(&(Emph::Bold, "up".into())));
        // Not a table without the divider under the header.
        assert_eq!(texts(&render("| a | b |\nplain", false)), ["| a | b |", "plain"]);
    }

    #[test]
    fn wrapping_breaks_between_words_and_cuts_only_a_word_longer_than_a_row() {
        let line = vec![
            (Emph::Plain, "the quick brown ".to_owned()),
            (Emph::Code, "fox".to_owned()),
            (Emph::Plain, " jumps".to_owned()),
        ];
        let rows: Vec<String> =
            wrap_words(&line, 10, 0).iter().map(|r| r.iter().map(|(_, t)| t.as_str()).collect()).collect();
        assert_eq!(rows, ["the quick", "brown fox", "jumps"]);
        assert!(wrap_words(&line, 10, 0)[1].contains(&(Emph::Code, "fox".into())));
        let long = vec![(Emph::Plain, "a abcdefghijkl".to_owned())];
        let rows: Vec<String> =
            wrap_words(&long, 5, 0).iter().map(|r| r.iter().map(|(_, t)| t.as_str()).collect()).collect();
        assert_eq!(rows, ["a", "abcde", "fghij", "kl"]);
        // A list item's later rows line up under its text.
        let item = vec![(Emph::Plain, "- one two three".to_owned())];
        let rows: Vec<String> =
            wrap_words(&item, 9, 2).iter().map(|r| r.iter().map(|(_, t)| t.as_str()).collect()).collect();
        assert_eq!(rows, ["- one two", "  three"]);
    }

    #[test]
    fn markdown_is_drawn_without_its_markers() {
        let lines =
            render("# Title\nsome **bold**, *it*, `code` and [docs](https://d)\n- one\n```rs\nlet x = 1;\n```", false);
        assert_eq!(
            texts(&lines),
            ["Title", "some bold, it, code and docs (https://d)", "- one", "```rs", "let x = 1;", "```"]
        );
        assert_eq!(lines[0][0].0, Emph::Heading);
        assert!(lines[1].contains(&(Emph::Bold, "bold".into())));
        assert!(lines[1].contains(&(Emph::Italic, "it".into())));
        assert!(lines[1].contains(&(Emph::Code, "code".into())));
        assert!(lines[1].contains(&(Emph::Link, "docs".into())));
        assert_eq!(lines[4][0].0, Emph::Code);
        // snake_case, `2 * 3` and an escaped star stay as written.
        assert_eq!(texts(&render("snake_case 2 * 3 \\*x\\*", false)), ["snake_case 2 * 3 *x*"]);
    }

    #[test]
    fn a_streaming_answer_never_shows_a_half_written_construct() {
        assert_eq!(texts(&render("Now **impor", true)), ["Now impor"]);
        assert_eq!(texts(&render("Run `cargo te", true)), ["Run cargo te"]);
        let open = render("Here:\n```sh\ncargo test", true);
        assert_eq!(texts(&open), ["Here:", "```sh", "cargo test", "```"]);
        assert_eq!(open[2][0].0, Emph::Code);
        // Plain text is exactly the text.
        assert_eq!(texts(&render("an answer that streams in", true)), ["an answer that streams in"]);
    }
}
