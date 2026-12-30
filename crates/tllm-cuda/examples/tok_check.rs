//! Encode strings with TueriLLM's `tokenizer.json` loader and print the content token ids
//! (no bos/eos), for bit-exact comparison against HF `tokenizer(..., add_special_tokens=False)`.
//!
//!   tok_check <tokenizer.json> < strings.json   # strings.json: ["text", ...]
//!   output: [[id,...], ...]

use std::io::Read;

use anyhow::{Context, Result};
use tllm_core::tokenizer::Tokenizer;

fn main() -> Result<()> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).context("usage: tok_check <tokenizer.json> < strings.json")?;
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {path}"))?)?;
    let tok = Tokenizer::from_hf_json(&json)?;
    eprintln!("[tok_check] vocab {}, bos {:?}, eos {:?}, add_bos {}", tok.vocab_size(), tok.bos, tok.eos, tok.add_bos);

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let texts: Vec<String> = serde_json::from_str(input.trim())?;
    // Content only: add_bos=false, parse_special=false — matches add_special_tokens=False.
    let ids: Vec<Vec<u32>> = texts.iter().map(|s| tok.encode(s, false, false)).collect::<Result<_>>()?;
    println!("{}", serde_json::to_string(&ids)?);
    Ok(())
}
