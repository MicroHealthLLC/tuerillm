//! Encode/decode a line of text with a GGUF's own tokenizer, to diff against llama.cpp.
//!
//!   tok_check <model.gguf> [--special] < text
//!
//! Prints the token ids (one JSON array) and the round-tripped decode. With `--special`,
//! control tokens in the text (e.g. `<start_of_turn>`) are parsed to single ids, as the
//! chat path does; without it, text is treated as raw user input.

use std::io::Read;

use tllm_core::tokenizer::Tokenizer;
use tllm_gguf::Gguf;

fn main() -> anyhow::Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).expect("usage: tok_check <model.gguf> [--special] < text");
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let special = std::env::args().any(|a| a == "--special");
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let add_bos = std::env::args().any(|a| a == "--bos");
    let g = Gguf::open(&path)?;
    let t = Tokenizer::from_gguf(&g)?;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let text = input.strip_suffix('\n').unwrap_or(&input);

    let ids = t.encode(text, add_bos, special)?;
    let json: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
    println!("[{}]", json.join(", "));
    eprintln!("n={} bos={:?} eos={:?} add_bos={}", ids.len(), t.bos, t.eos, add_bos);
    eprintln!("decoded={:?}", t.decode(&ids, false));
    Ok(())
}
