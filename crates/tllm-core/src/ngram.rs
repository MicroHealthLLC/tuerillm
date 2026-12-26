//! Zero-VRAM Prompt-Lookup / N-Gram Speculative Drafter (inspired by vLLM & Strata).
//!
//! Scans the sequence's suffix (`n = 4` down to `2` tokens) against earlier positions in the
//! prompt and already-generated output, proposing up to `max_draft` continuation tokens when an
//! exact n-gram match is found. Costs zero GPU memory and works on ANY model architecture!

/// Propose up to `max_draft` speculative continuation tokens from `history` (prompt + output).
pub fn propose_ngram(history: &[u32], max_draft: usize) -> Vec<u32> {
    if max_draft == 0 || history.len() < 4 {
        return Vec::new();
    }
    for n in [4usize, 3, 2] {
        if history.len() <= n + 1 {
            continue;
        }
        let needle = &history[history.len() - n..];
        let search_end = history.len() - n;
        // Search from most recent occurrence backwards so latest context wins.
        for pos in (0..search_end).rev() {
            if &history[pos..pos + n] == needle {
                let start = pos + n;
                let end = (start + max_draft).min(history.len() - 1);
                if end > start {
                    return history[start..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_recent_ngram_continuation() {
        let hist = vec![10, 20, 30, 40, 50, 60, 99, 20, 30, 40];
        let draft = propose_ngram(&hist, 3);
        assert_eq!(draft, vec![50, 60, 99]);
    }
}
