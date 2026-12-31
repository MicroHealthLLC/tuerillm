//! Byte-level BPE tokenizer built straight from GGUF metadata (`tokenizer.ggml.*`), so
//! no tokenizer.json or Python is needed. Covers the `gpt2` model type used by both
//! NemoChonk (tekken) and Muse Glimmer.
//!
//! Special/control tokens (`[INST]`, `<|start|>`, ...) are matched literally in text
//! produced by the chat template. Pre-tokenizer regexes follow llama.cpp's table for the
//! `tokenizer.ggml.pre` names; golden-file tests against reference token ids are part of
//! the model bring-up checklist (docs/MODELS.md).

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use tllm_gguf::{Gguf, Value};

const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const STARCODER: &str = r"\p{N}|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub fn pretokenizer_regex(pre: &str) -> &'static str {
    match pre {
        "tekken" => TEKKEN,
        "tekken-num3" => TEKKEN_NUM3,
        "inkling2" | "llama4" | "o200k" | "gpt-4o" => O200K,
        "llama3" | "llama-bpe" | "llama-v3" | "falcon3" | "smollm" | "dbrx" => LLAMA3,
        "qwen2" | "qwen3" | "deepseek-llm" | "deepseek-r1-qwen" | "yi" | "command-r" => QWEN2,
        "starcoder" | "deepseek-coder" | "refact" => STARCODER,
        _ => GPT2,
    }
}

pub struct Tokenizer {
    tokens: Vec<Vec<u8>>,
    vocab: HashMap<Vec<u8>, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a,b) -> (rank, merged id)
    specials: Vec<(String, u32)>,
    special_ids: Vec<bool>,
    pre: Regex,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    cache: Mutex<HashMap<String, Vec<u32>>>,
    // --- SentencePiece (SPM / unigram) path, used by Gemma (`tokenizer.ggml.model` =
    // "gemma"/"gemma4"/"llama") and XLM-RoBERTa / BGE-M3. ---
    spm: bool,
    scores: Vec<f32>,        // unigram log-prob per id; merge priority
    byte_fallback: Vec<i32>, // 256 entries: id of the `<0xXX>` token, or -1
    add_space_prefix: bool,  // SPM prepends a leading space (→ `▁`)
    // --- WordPiece path, used by BERT / ModernBERT / Electra / DistilBERT / BGE. ---
    wordpiece: bool,
    wp_prefix: String,
    wp_lowercase: bool,
    unk_id: u32,
}

/// The SentencePiece whitespace marker `▁` (U+2581), used by Gemma/Llama SPM vocabs.
const SPM_SPACE: char = '\u{2581}';

/// GPT-2 byte <-> unicode mapping.
fn byte_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut fwd = ['\0'; 256];
    let mut inv = HashMap::new();
    for (b, c) in bs.iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        fwd[*b as usize] = ch;
        inv.insert(ch, *b as u8);
    }
    (fwd, inv)
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        match model {
            "gpt2" => {}
            // SentencePiece / WordPiece families: Gemma, Llama, BERT/Nomic/BGE.
            "gemma" | "gemma4" | "llama" | "bert" | "wp" | "wpm" => return Self::from_gguf_spm(g),
            other => bail!("tokenizer model {other:?} not supported yet (gpt2 BPE, gemma/llama SPM, or bert WPM)"),
        }
        let toks: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or_default().to_string())
            .collect();
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_default();
        let merges: Vec<String> = g
            .get("tokenizer.ggml.merges")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect())
            .unwrap_or_default();
        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
        let mut t = Self::new(&toks, &types, &merges, pretokenizer_regex(pre))?;
        t.bos = g.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        t.eos = g.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32);
        t.add_bos = g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(false);
        Ok(t)
    }

    /// Build a SentencePiece (SPM / unigram) tokenizer from GGUF metadata, as used by
    /// Gemma (`tokenizer.ggml.model` = "gemma4") and Llama. Unlike byte-level BPE, pieces
    /// are literal UTF-8 with the whitespace marker `▁` (U+2581); segmentation is the
    /// score-ranked symbol-bigram merge from `llama.cpp`'s `llm_tokenizer_spm`, with
    /// `<0xXX>` byte-fallback for anything outside the vocab. Matching llama.cpp's ids is a
    /// hard requirement (OpenAI compatibility + oracle validation).
    pub fn from_gguf_spm(g: &Gguf) -> Result<Tokenizer> {
        let toks: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("GGUF has no tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or_default().to_string())
            .collect();
        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_default();
        let scores: Vec<f32> = g
            .get("tokenizer.ggml.scores")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_else(|| vec![0.0; toks.len()]);

        let n = toks.len();
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut vocab: HashMap<Vec<u8>, u32> = HashMap::with_capacity(n);
        let mut specials: Vec<(String, u32)> = vec![];
        let mut special_ids = vec![false; n];
        let mut byte_fallback = vec![-1i32; 256];

        for (i, s) in toks.iter().enumerate() {
            let ty = types.get(i).copied().unwrap_or(1); // 1 normal,2 unk,3 control,4 user,6 byte
            match ty {
                6 => {
                    // BYTE token "<0xXX>": decode target is the raw byte; never a merge piece.
                    if let Some(b) = parse_byte_token(s) {
                        byte_fallback[b as usize] = i as i32;
                        tokens.push(vec![b]);
                    } else {
                        tokens.push(s.as_bytes().to_vec());
                    }
                }
                3 | 4 => {
                    // control / user-defined: matched literally in templated text.
                    if !s.is_empty() {
                        specials.push((s.clone(), i as u32));
                        special_ids[i] = true;
                    }
                    tokens.push(s.as_bytes().to_vec());
                }
                _ => {
                    let b = s.as_bytes().to_vec();
                    vocab.entry(b.clone()).or_insert(i as u32);
                    tokens.push(b);
                }
            }
        }
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));

        let mut t = Tokenizer {
            tokens,
            vocab,
            merges: HashMap::new(),
            specials,
            special_ids,
            pre: Regex::new(GPT2)?, // unused on the SPM path
            bos: g.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32),
            eos: g.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32),
            add_bos: g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(true),
            cache: Mutex::new(HashMap::new()),
            spm: true,
            scores,
            byte_fallback,
            add_space_prefix: g.get("tokenizer.ggml.add_space_prefix").and_then(Value::as_bool).unwrap_or(true),
            wordpiece: false,
            wp_prefix: String::new(),
            wp_lowercase: false,
            unk_id: 0,
        };
        t.scores.resize(t.tokens.len(), 0.0);
        Ok(t)
    }

    /// SentencePiece segmentation of one plain fragment (no special tokens): escape
    /// whitespace to `▁`, then greedily merge adjacent symbols by vocab score, emitting
    /// byte-fallback tokens for anything the vocab can't cover.
    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        // Escape every ' ' → '▁'. The leading-space prefix (add_space_prefix) is applied
        // once to the whole text in `encode`, before special-token splitting, so it is not
        // re-added per fragment here. Gemma keeps other whitespace as-is; byte-fallback
        // covers '\n' etc. via the byte tokens.
        let mut norm = String::new();
        for ch in text.chars() {
            if ch == ' ' {
                norm.push(SPM_SPACE);
            } else {
                norm.push(ch);
            }
        }
        let b = norm.as_bytes();

        // Symbols: one UTF-8 char each, as a doubly linked list over byte offsets.
        struct Sym {
            start: usize,
            len: usize,
            prev: i32,
            next: i32,
        }
        let mut syms: Vec<Sym> = Vec::new();
        {
            let mut i = 0usize;
            while i < b.len() {
                let clen = utf8_len(b[i]);
                let len = clen.min(b.len() - i);
                let idx = syms.len() as i32;
                syms.push(Sym { start: i, len, prev: idx - 1, next: idx + 1 });
                i += len;
            }
            if let Some(last) = syms.last_mut() {
                last.next = -1;
            }
        }

        // Max-heap of mergeable bigrams, ranked by score then earliest position.
        #[derive(PartialEq)]
        struct Bigram {
            left: i32,
            right: i32,
            score: f32,
            size: usize,
        }
        impl Eq for Bigram {}
        impl Ord for Bigram {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                // Higher score first; tie → lower left index first.
                self.score.partial_cmp(&o.score).unwrap_or(std::cmp::Ordering::Equal).then(o.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        type Heap = std::collections::BinaryHeap<Bigram>;
        fn try_bigram(
            heap: &mut Heap,
            syms: &[Sym],
            b: &[u8],
            vocab: &HashMap<Vec<u8>, u32>,
            scores: &[f32],
            l: i32,
            r: i32,
        ) {
            if l < 0 || r < 0 {
                return;
            }
            let (ls, rs) = (&syms[l as usize], &syms[r as usize]);
            let piece = &b[ls.start..rs.start + rs.len];
            if let Some(&id) = vocab.get(piece) {
                heap.push(Bigram { left: l, right: r, score: scores[id as usize], size: piece.len() });
            }
        }
        let mut heap: Heap = std::collections::BinaryHeap::new();
        for i in 1..syms.len() as i32 {
            try_bigram(&mut heap, &syms, b, &self.vocab, &self.scores, i - 1, i);
        }
        while let Some(bg) = heap.pop() {
            let (l, r) = (bg.left as usize, bg.right as usize);
            // Skip if either symbol was already merged away or the pair changed size.
            if syms[l].len == 0 || syms[r].len == 0 || syms[l].len + syms[r].len != bg.size {
                continue;
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            let rnext = syms[r].next;
            syms[l].next = rnext;
            if rnext >= 0 {
                syms[rnext as usize].prev = bg.left;
            }
            let (lp, ln) = (syms[l].prev, syms[l].next);
            try_bigram(&mut heap, &syms, b, &self.vocab, &self.scores, lp, bg.left);
            try_bigram(&mut heap, &syms, b, &self.vocab, &self.scores, bg.left, ln);
        }

        // Emit: whole-piece id if in vocab, else per-byte fallback.
        let mut i = 0i32;
        while i >= 0 {
            let s = &syms[i as usize];
            let piece = &b[s.start..s.start + s.len];
            if let Some(&id) = self.vocab.get(piece) {
                out.push(id);
            } else {
                for &byte in piece {
                    let fb = self.byte_fallback[byte as usize];
                    if fb >= 0 {
                        out.push(fb as u32);
                    }
                }
            }
            i = s.next;
        }
    }

    /// Build from a Hugging Face `tokenizer.json` (supporting **BPE**, **WordPiece** BERT,
    /// and **Unigram** SentencePiece / XLM-RoBERTa / BGE-M3 / DeBERTa).
    pub fn from_hf_json(v: &serde_json::Value) -> Result<Tokenizer> {
        use serde_json::Value as J;
        let model = v.get("model").context("tokenizer.json: no `model`")?;
        let model_type = model.get("type").and_then(J::as_str).unwrap_or("");
        let added = v.get("added_tokens").and_then(J::as_array);

        // 1. Unigram (`model.vocab` is an array of `[piece, score]`, e.g. XLM-RoBERTa, BGE-M3, DeBERTa, T5)
        if model_type == "Unigram" || model.get("vocab").and_then(J::as_array).is_some() {
            let arr = model.get("vocab").and_then(J::as_array).context("Unigram vocab array")?;
            let mut max_id = arr.len().saturating_sub(1);
            if let Some(a) = added {
                for t in a {
                    if let Some(id) = t.get("id").and_then(J::as_u64) {
                        max_id = max_id.max(id as usize);
                    }
                }
            }
            let n = max_id + 1;
            let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); n];
            let mut vocab: HashMap<Vec<u8>, u32> = HashMap::with_capacity(n);
            let mut scores = vec![-100.0f32; n];
            let mut specials = Vec::new();
            let mut special_ids = vec![false; n];
            let mut byte_fallback = vec![-1i32; 256];

            for (i, item) in arr.iter().enumerate() {
                if let Some(pair) = item.as_array() {
                    let piece = pair.first().and_then(J::as_str).unwrap_or("");
                    let sc = pair.get(1).and_then(J::as_f64).unwrap_or(0.0) as f32;
                    scores[i] = sc;
                    if let Some(b) = parse_byte_token(piece) {
                        byte_fallback[b as usize] = i as i32;
                        tokens[i] = vec![b];
                    } else {
                        let bytes = piece.as_bytes().to_vec();
                        vocab.entry(bytes.clone()).or_insert(i as u32);
                        tokens[i] = bytes;
                    }
                }
            }
            if let Some(a) = added {
                for t in a {
                    let (Some(id), Some(content)) =
                        (t.get("id").and_then(J::as_u64), t.get("content").and_then(J::as_str))
                    else {
                        continue;
                    };
                    let idx = id as usize;
                    tokens[idx] = content.as_bytes().to_vec();
                    if t.get("special").and_then(J::as_bool).unwrap_or(false) && !content.is_empty() {
                        specials.push((content.to_string(), id as u32));
                        special_ids[idx] = true;
                    } else {
                        vocab.entry(content.as_bytes().to_vec()).or_insert(id as u32);
                    }
                }
            }
            specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
            let find_sp = |s: &str| {
                specials.iter().find(|(t, _)| t == s).map(|x| x.1).or_else(|| vocab.get(s.as_bytes()).copied())
            };
            let bos = find_sp("<s>").or_else(|| find_sp("[CLS]"));
            let eos = find_sp("</s>").or_else(|| find_sp("[SEP]")).or_else(|| find_sp("<|endoftext|>"));
            let unk_id = model.get("unk_id").and_then(J::as_u64).unwrap_or(0) as u32;
            return Ok(Tokenizer {
                tokens,
                vocab,
                merges: HashMap::new(),
                specials,
                special_ids,
                pre: Regex::new(GPT2)?,
                bos,
                eos,
                add_bos: bos.is_some(),
                cache: Mutex::new(HashMap::new()),
                spm: true,
                scores,
                byte_fallback,
                add_space_prefix: true,
                wordpiece: false,
                wp_prefix: String::new(),
                wp_lowercase: false,
                unk_id,
            });
        }

        let vocab_obj = model.get("vocab").and_then(J::as_object).context("tokenizer.json: no model.vocab")?;
        let mut max_id = vocab_obj.values().filter_map(J::as_u64).max().unwrap_or(0);
        if let Some(a) = added {
            for t in a {
                if let Some(id) = t.get("id").and_then(J::as_u64) {
                    max_id = max_id.max(id);
                }
            }
        }
        let n = max_id as usize + 1;

        // 2. WordPiece (`model.type == "WordPiece"` or `continuing_subword_prefix` present, e.g. BERT, BGE, Electra)
        if model_type == "WordPiece"
            || (model_type != "BPE" && model.get("continuing_subword_prefix").and_then(J::as_str).is_some())
        {
            let wp_prefix = model.get("continuing_subword_prefix").and_then(J::as_str).unwrap_or("##").to_string();
            let unk_tok = model.get("unk_token").and_then(J::as_str).unwrap_or("[UNK]");
            let wp_lowercase = v
                .get("normalizer")
                .and_then(|norm| {
                    norm.get("lowercase")
                        .and_then(J::as_bool)
                        .or_else(|| norm.pointer("/normalizers/0/lowercase").and_then(J::as_bool))
                })
                .unwrap_or(false);

            let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); n];
            let mut vocab: HashMap<Vec<u8>, u32> = HashMap::with_capacity(n);
            let mut specials = Vec::new();
            let mut special_ids = vec![false; n];
            for (tok, id_val) in vocab_obj {
                if let Some(id) = id_val.as_u64() {
                    let idx = id as usize;
                    let clean = tok.strip_prefix(&wp_prefix).unwrap_or(tok);
                    tokens[idx] = clean.as_bytes().to_vec();
                    vocab.insert(tok.as_bytes().to_vec(), id as u32);
                }
            }
            if let Some(a) = added {
                for t in a {
                    let (Some(id), Some(content)) =
                        (t.get("id").and_then(J::as_u64), t.get("content").and_then(J::as_str))
                    else {
                        continue;
                    };
                    let idx = id as usize;
                    tokens[idx] = content.as_bytes().to_vec();
                    vocab.entry(content.as_bytes().to_vec()).or_insert(id as u32);
                    if t.get("special").and_then(J::as_bool).unwrap_or(false) && !content.is_empty() {
                        specials.push((content.to_string(), id as u32));
                        special_ids[idx] = true;
                    }
                }
            }
            specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
            let find = |s: &str| vocab.get(s.as_bytes()).copied();
            let bos = find("[CLS]").or_else(|| find("<s>"));
            let eos = find("[SEP]").or_else(|| find("</s>"));
            let unk_id = find(unk_tok).unwrap_or(100);
            return Ok(Tokenizer {
                tokens,
                vocab,
                merges: HashMap::new(),
                specials,
                special_ids,
                pre: Regex::new(GPT2)?,
                bos,
                eos,
                add_bos: bos.is_some(),
                cache: Mutex::new(HashMap::new()),
                spm: false,
                scores: vec![],
                byte_fallback: vec![-1; 256],
                add_space_prefix: false,
                wordpiece: true,
                wp_prefix,
                wp_lowercase,
                unk_id,
            });
        }

        // 3. Byte-level BPE (Mistral, RoBERTa, ModernBERT, Qwen, Whisper, Llama-3, Orpheus)
        let mut tokens = vec![String::new(); n];
        let mut types = vec![1u64; n];
        for (tok, id) in vocab_obj {
            if let Some(id) = id.as_u64() {
                tokens[id as usize] = tok.clone();
            }
        }
        if let Some(a) = added {
            for t in a {
                let (Some(id), Some(content)) = (t.get("id").and_then(J::as_u64), t.get("content").and_then(J::as_str))
                else {
                    continue;
                };
                tokens[id as usize] = content.to_string();
                if t.get("special").and_then(J::as_bool).unwrap_or(false) {
                    types[id as usize] = 3;
                }
            }
        }

        let merges: Vec<String> = model
            .get("merges")
            .and_then(J::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|m| match m {
                        J::String(s) => Some(s.clone()),
                        J::Array(p) if p.len() == 2 => Some(format!("{} {}", p[0].as_str()?, p[1].as_str()?)),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();

        let pre = v
            .pointer("/pre_tokenizer/pretokenizers/0/pattern/Regex")
            .or_else(|| v.pointer("/pre_tokenizer/pattern/Regex"))
            .and_then(J::as_str)
            .unwrap_or(TEKKEN)
            .to_string();

        let mut t = Self::new(&tokens, &types, &merges, &pre)?;
        let (bos, eos) = {
            let find = |s: &str| t.token_id(s).or_else(|| vocab_obj.get(s).and_then(J::as_u64).map(|v| v as u32));
            let bos = find("<s>").or_else(|| find("[CLS]")).or_else(|| find("<|bos|>"));
            let eos = find("</s>")
                .or_else(|| find("[SEP]"))
                .or_else(|| find("<|endoftext|>"))
                .or_else(|| find("<|im_end|>"))
                .or_else(|| find("<|eot_id|>"));
            (bos, eos)
        };
        t.bos = bos;
        t.eos = eos;
        t.add_bos = v
            .pointer("/post_processor/single/0/SpecialToken/id")
            .and_then(J::as_str)
            .map(|s| matches!(s, "<s>" | "[CLS]"))
            .unwrap_or(t.bos.is_some());
        Ok(t)
    }

    /// Build a WordPiece tokenizer from classic BERT `vocab.txt` (one token per line).
    pub fn from_vocab_txt(txt: &str, lowercase: bool) -> Result<Tokenizer> {
        let lines: Vec<&str> = txt.lines().collect();
        let n = lines.len();
        if n == 0 {
            bail!("empty vocab.txt");
        }
        let mut tokens = Vec::with_capacity(n);
        let mut vocab = HashMap::with_capacity(n);
        let mut specials = Vec::new();
        let mut special_ids = vec![false; n];
        for (i, &tok) in lines.iter().enumerate() {
            let clean = tok.strip_prefix("##").unwrap_or(tok);
            tokens.push(clean.as_bytes().to_vec());
            vocab.insert(tok.as_bytes().to_vec(), i as u32);
            if tok.starts_with('[') && tok.ends_with(']') && tok.len() >= 3 {
                specials.push((tok.to_string(), i as u32));
                special_ids[i] = true;
            }
        }
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let bos = vocab.get(b"[CLS]".as_slice()).copied();
        let eos = vocab.get(b"[SEP]".as_slice()).copied();
        let unk_id = vocab.get(b"[UNK]".as_slice()).copied().unwrap_or(100);
        Ok(Tokenizer {
            tokens,
            vocab,
            merges: HashMap::new(),
            specials,
            special_ids,
            pre: Regex::new(GPT2)?,
            bos,
            eos,
            add_bos: bos.is_some(),
            cache: Mutex::new(HashMap::new()),
            spm: false,
            scores: vec![],
            byte_fallback: vec![-1; 256],
            add_space_prefix: false,
            wordpiece: true,
            wp_prefix: "##".into(),
            wp_lowercase: lowercase,
            unk_id,
        })
    }

    /// Load a tokenizer from a Hugging Face model directory (`tokenizer.json`, `vocab.txt`,
    /// or byte-level fallback for pure audio/video models without text vocab files).
    pub fn from_hf_dir(dir: &std::path::Path) -> Result<Tokenizer> {
        let dir = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        let tj = dir.join("tokenizer.json");
        if tj.is_file() {
            let v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&tj).with_context(|| format!("read {}", tj.display()))?)
                    .context("parse tokenizer.json")?;
            return Self::from_hf_json(&v);
        }
        let vt = dir.join("vocab.txt");
        if vt.is_file() {
            let txt = std::fs::read_to_string(&vt)?;
            let lc = dir
                .join("tokenizer_config.json")
                .is_file()
                .then(|| std::fs::read_to_string(dir.join("tokenizer_config.json")).ok())
                .flatten()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .and_then(|v| v.get("do_lower_case").and_then(serde_json::Value::as_bool))
                .unwrap_or(true);
            return Self::from_vocab_txt(&txt, lc);
        }
        Ok(Self::bytes_only())
    }

    /// `types`: 1 normal, 3 control, 4 user-defined (both 3 and 4 are matched literally).
    pub fn new(tokens: &[String], types: &[u64], merges: &[String], pre: &str) -> Result<Tokenizer> {
        let (_, inv) = byte_unicode();
        let mut bytes_tokens = Vec::with_capacity(tokens.len());
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut specials = vec![];
        let mut special_ids = vec![false; tokens.len()];
        for (i, s) in tokens.iter().enumerate() {
            let ty = types.get(i).copied().unwrap_or(1);
            let b: Vec<u8> = if ty == 3 || ty == 4 {
                s.as_bytes().to_vec()
            } else {
                s.chars().map(|c| inv.get(&c).copied().unwrap_or(b'?')).collect()
            };
            if (ty == 3 || ty == 4) && !s.is_empty() {
                specials.push((s.clone(), i as u32));
                special_ids[i] = true;
            } else {
                vocab.entry(b.clone()).or_insert(i as u32);
            }
            bytes_tokens.push(b);
        }
        // Longest first so "<|start|>" wins over "<|".
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let Some((a, b)) = m.split_once(' ') else { continue };
            let enc = |s: &str| -> Vec<u8> { s.chars().map(|c| inv.get(&c).copied().unwrap_or(b'?')).collect() };
            let (ab, bb) = (enc(a), enc(b));
            let (Some(&ia), Some(&ib)) = (vocab.get(&ab), vocab.get(&bb)) else { continue };
            let mut cat = ab.clone();
            cat.extend_from_slice(&bb);
            if let Some(&im) = vocab.get(&cat) {
                merge_map.insert((ia, ib), (rank as u32, im));
            }
        }
        Ok(Tokenizer {
            tokens: bytes_tokens,
            vocab,
            merges: merge_map,
            specials,
            special_ids,
            pre: Regex::new(pre)?,
            bos: None,
            eos: None,
            add_bos: false,
            cache: Mutex::new(HashMap::new()),
            spm: false,
            scores: vec![],
            byte_fallback: vec![-1; 256],
            add_space_prefix: false,
            wordpiece: false,
            wp_prefix: String::new(),
            wp_lowercase: false,
            unk_id: 0,
        })
    }

    /// A byte-level tokenizer with no merges (ids 0..256 are bytes, 256 = `</s>`).
    /// Used by the mock backend and tests.
    pub fn bytes_only() -> Tokenizer {
        let (fwd, _) = byte_unicode();
        let mut toks: Vec<String> = (0..=255u8).map(|b| fwd[b as usize].to_string()).collect();
        toks.push("</s>".into());
        let mut types = vec![1u64; 257];
        types[256] = 3;
        let mut t = Tokenizer::new(&toks, &types, &[], GPT2).expect("static tokenizer");
        t.eos = Some(256);
        t
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.specials.iter().find(|(t, _)| t == s).map(|x| x.1).or_else(|| self.vocab.get(s.as_bytes()).copied())
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.get(id as usize).copied().unwrap_or(false)
    }

    /// Encode a raw prompt the way llama.cpp does: BOS only when the model asks for it (`tokenizer.ggml.add_bos_token`,
    /// false by default for byte-level BPE such as Qwen). Prepending BOS to a Qwen model that was not trained with it
    /// shifts every later token (greedy text degenerates into repetition versus llama.cpp), so harnesses must use this
    /// instead of hard-coding `add_bos = true`.
    pub fn encode_prompt(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        self.encode(text, self.add_bos, parse_special)
    }

    /// Encode text. With `parse_special`, control tokens in the text become single ids
    /// (use for template output; never for raw user input outside a template).
    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = vec![];
        if add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        // SPM applies the leading-space prefix once to the whole text (before special-token
        // splitting), so a leading space attaches to the first fragment only — matching
        // llama.cpp. For a text that starts with a special token this space becomes an empty
        // fragment and is dropped.
        let prefixed;
        let text = if self.spm && self.add_space_prefix {
            prefixed = format!(" {text}");
            prefixed.as_str()
        } else {
            text
        };
        let mut rest = text;
        while !rest.is_empty() {
            let next_special = if parse_special {
                self.specials
                    .iter()
                    .filter_map(|(s, id)| rest.find(s.as_str()).map(|pos| (pos, s.len(), *id)))
                    .min_by_key(|&(pos, len, _)| (pos, usize::MAX - len))
            } else {
                None
            };
            let (plain, after) = match next_special {
                Some((pos, len, id)) => {
                    self.encode_fragment(&rest[..pos], &mut out)?;
                    out.push(id);
                    ("", &rest[pos + len..])
                }
                None => (rest, ""),
            };
            self.encode_fragment(plain, &mut out)?;
            rest = after;
        }
        Ok(out)
    }

    /// Encode one fragment with no special tokens, via WordPiece, SPM, or byte-level BPE.
    fn encode_fragment(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if self.wordpiece {
            self.encode_wordpiece(text, out);
            Ok(())
        } else if self.spm {
            self.encode_spm(text, out);
            Ok(())
        } else {
            self.encode_plain(text, out)
        }
    }

    fn encode_wordpiece(&self, text: &str, out: &mut Vec<u32>) {
        let owned;
        let src = if self.wp_lowercase {
            owned = text.to_lowercase();
            owned.as_str()
        } else {
            text
        };
        // Split on whitespace and isolate punctuation characters (standard BERT BasicTokenizer).
        let mut words: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in src.chars() {
            if ch.is_whitespace() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            } else if ch.is_ascii_punctuation() || (!ch.is_alphanumeric() && ch > '\x7f') {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push(ch.to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            words.push(cur);
        }

        for w in words {
            if w.chars().count() > 200 {
                out.push(self.unk_id);
                continue;
            }
            let mut sub_ids = Vec::new();
            let mut start = 0usize;
            let mut is_bad = false;
            while start < w.len() {
                let mut end = w.len();
                let mut found = None;
                while start < end {
                    let sub = &w[start..end];
                    let cand = if start == 0 { sub.to_string() } else { format!("{}{sub}", self.wp_prefix) };
                    if let Some(&id) = self.vocab.get(cand.as_bytes()) {
                        found = Some(id);
                        break;
                    }
                    // Step back one UTF-8 character boundary.
                    end -= 1;
                    while end > start && !w.is_char_boundary(end) {
                        end -= 1;
                    }
                }
                if let Some(id) = found {
                    sub_ids.push(id);
                    start = end;
                } else {
                    is_bad = true;
                    break;
                }
            }
            if is_bad {
                out.push(self.unk_id);
            } else {
                out.extend_from_slice(&sub_ids);
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        for m in self.pre.find_iter(text) {
            let piece = m?.as_str();
            if let Some(ids) = self.cache.lock().unwrap().get(piece) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.bpe(piece.as_bytes());
            let mut c = self.cache.lock().unwrap();
            if c.len() > 200_000 {
                c.clear();
            }
            c.insert(piece.to_string(), ids.clone());
            out.extend(ids);
        }
        Ok(())
    }

    fn bpe(&self, bytes: &[u8]) -> Vec<u32> {
        if let Some(&id) = self.vocab.get(bytes) {
            return vec![id];
        }
        let mut parts: Vec<u32> =
            bytes.iter().map(|b| self.vocab.get(std::slice::from_ref(b)).copied().unwrap_or(0)).collect();
        loop {
            let best = parts
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, m)| (r, i, m)))
                .min();
            match best {
                Some((_, i, m)) => {
                    parts[i] = m;
                    parts.remove(i + 1);
                }
                None => break,
            }
        }
        parts
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut b = vec![];
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            b.extend_from_slice(self.token_bytes(id));
        }
        if self.spm {
            // `▁` (U+2581) → space; drop the single leading space the prefix added.
            let mut s = replace_spm_space(&b);
            if self.add_space_prefix && s.starts_with(' ') {
                s.remove(0);
            }
            s
        } else {
            String::from_utf8_lossy(&b).into_owned()
        }
    }

    /// True for a SentencePiece (Gemma/Llama) vocab. Callers that detokenize incrementally
    /// (streaming) use it to apply `▁`→space.
    pub fn is_spm(&self) -> bool {
        self.spm
    }

    /// Raw decoded byte piece per token ID (converting SentencePiece `▁` to ASCII space `' '`
    /// so byte-level grammar constraints like JSON Schema work identically across BPE & SPM).
    pub fn grammar_pieces(&self) -> Vec<Vec<u8>> {
        if !self.spm {
            return self.tokens.clone();
        }
        self.tokens
            .iter()
            .map(|b| {
                let mut out = Vec::with_capacity(b.len());
                let mut i = 0;
                while i < b.len() {
                    if i + 3 <= b.len() && b[i] == 0xE2 && b[i + 1] == 0x96 && b[i + 2] == 0x81 {
                        out.push(b' ');
                        i += 3;
                    } else {
                        out.push(b[i]);
                        i += 1;
                    }
                }
                out
            })
            .collect()
    }

    /// Per-token boolean mask indicating control/special tokens (`true` = special).
    pub fn special_mask(&self) -> &[bool] {
        &self.special_ids
    }
}

/// Replace the SentencePiece space marker `▁` (UTF-8 `E2 96 81`) with an ASCII space in a
/// raw byte stream, then lossily decode to UTF-8. Done on bytes so byte-fallback tokens
/// (raw bytes that may combine into a multi-byte char) reassemble correctly.
fn replace_spm_space(b: &[u8]) -> String {
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if i + 3 <= b.len() && b[i] == 0xE2 && b[i + 1] == 0x96 && b[i + 2] == 0x81 {
            out.push(b' ');
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parse a SentencePiece byte token `<0xXX>` to its byte value.
fn parse_byte_token(s: &str) -> Option<u8> {
    let hex = s.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

/// Length in bytes of the UTF-8 sequence that starts with lead byte `b`.
fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1, // continuation or invalid: treat as a single byte
    }
}

/// Incremental detokenizer for streaming: never emits half a UTF-8 character.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend_from_slice(tok.token_bytes(id));
        let out = match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_some() {
                    // Truly invalid bytes: flush lossily.
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    s
                } else {
                    let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                    self.pending.drain(..valid);
                    s
                }
            }
        };
        // SPM: `▁` is a complete 3-byte char once flushed, so a plain replace is safe.
        if tok.is_spm() {
            out.replace(SPM_SPACE, " ")
        } else {
            out
        }
    }
    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HF byte-level BPE files carry `"continuing_subword_prefix": null`; that must not select WordPiece.
    #[test]
    fn hf_bpe_with_null_subword_prefix_stays_byte_level() {
        let v = serde_json::json!({
            "model": {"type": "BPE", "continuing_subword_prefix": null, "vocab": {"a": 0, "\u{120}": 1, "\u{120}a": 2}, "merges": ["\u{120} a"]},
            "added_tokens": [],
        });
        let t = Tokenizer::from_hf_json(&v).unwrap();
        assert_eq!(t.token_bytes(2), b" a");
    }

    /// Regression: Qwen3.5/3.6 GGUFs have a BOS id but no `add_bos_token`; a prompt must not get a BOS prepended
    /// (the examples/benches used to hard-code `add_bos = true` and produced repetition loops vs llama.cpp).
    #[test]
    fn encode_prompt_honors_add_bos_flag() {
        let mut t = tiny();
        t.bos = Some(t.vocab_size() as u32 - 1);
        t.add_bos = false;
        let plain = t.encode("hello", false, true).unwrap();
        assert_eq!(t.encode_prompt("hello", true).unwrap(), plain);
        t.add_bos = true;
        let with = t.encode_prompt("hello", true).unwrap();
        assert_eq!(with[0], t.bos.unwrap());
        assert_eq!(&with[1..], &plain[..]);
    }

    fn tiny() -> Tokenizer {
        let (fwd, _) = byte_unicode();
        let mut toks: Vec<String> = (0..=255u8).map(|b| fwd[b as usize].to_string()).collect();
        let sp = fwd[b' ' as usize];
        for t in ["he", "ll", "hell", "hello", &format!("{sp}w"), &format!("{sp}wo")] {
            toks.push(t.to_string());
        }
        toks.push("<|start|>".into());
        let mut types = vec![1u64; toks.len()];
        *types.last_mut().unwrap() = 3;
        let merges = vec![
            "h e".to_string(),
            "l l".into(),
            "he ll".into(),
            "hell o".into(),
            format!("{sp} w"),
            format!("{sp}w o"),
        ];
        Tokenizer::new(&toks, &types, &merges, GPT2).unwrap()
    }

    #[test]
    fn bpe_and_specials() {
        let t = tiny();
        let ids = t.encode("hello world", false, false).unwrap();
        assert_eq!(t.decode(&ids, false), "hello world");
        assert_eq!(ids[0], t.token_id("hello").unwrap());
        let ids = t.encode("<|start|>hello", false, true).unwrap();
        assert_eq!(ids[0], t.token_id("<|start|>").unwrap());
        assert_eq!(ids.len(), 2);
        // Without parse_special the marker is plain text.
        assert!(t.encode("<|start|>", false, false).unwrap().len() > 1);
    }

    #[test]
    fn stream_decoder_holds_partial_utf8() {
        let t = tiny();
        let ids = t.encode("é!", false, false).unwrap(); // 0xC3 0xA9 as two byte tokens
        let mut d = StreamDecoder::default();
        let out: Vec<String> = ids.iter().map(|&i| d.push(&t, i)).collect();
        assert_eq!(out[0], "");
        assert_eq!(out.concat(), "é!");
    }

    #[test]
    fn regexes_compile() {
        for p in ["tekken", "tekken-num3", "inkling2", "default"] {
            let r = Regex::new(pretokenizer_regex(p)).unwrap();
            let n: Vec<_> = r.find_iter("Price: 12345 apples\n").map(|m| m.unwrap().as_str().to_string()).collect();
            assert!(!n.is_empty());
        }
        let r = Regex::new(TEKKEN_NUM3).unwrap();
        let n: Vec<_> = r.find_iter("12345").map(|m| m.unwrap().as_str().to_string()).collect();
        assert_eq!(n, vec!["123", "45"]);
    }
}
