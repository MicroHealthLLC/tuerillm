//! Dump a GGUF's metadata keys and tensor names/shapes/types.
//!   dump_meta <file.gguf>
use tllm_gguf::{Gguf, Value};

fn short(v: &Value) -> String {
    match v {
        Value::Array(a) => {
            let head: Vec<String> = a.iter().take(12).map(short).collect();
            format!("[{}{}] (len {})", head.join(", "), if a.len() > 12 { ", …" } else { "" }, a.len())
        }
        Value::String(s) => format!("{s:?}"),
        other => format!("{other:?}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // noopengrep: mh.opengrep.rust.lang.security.args.args — CLI argument parsing in standalone example/benchmark tool; not used for security decisions
    let path = std::env::args().nth(1).expect("usage: dump_meta <file.gguf>");
    let g = Gguf::open(&path)?;
    println!("== metadata ({} keys) ==", g.metadata.len());
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for k in keys {
        println!("  {k} = {}", short(&g.metadata[k]));
    }
    println!("\n== tensors ({}) ==", g.tensors.len());
    let mut ts: Vec<&tllm_gguf::TensorInfo> = g.tensors.iter().collect();
    ts.sort_by(|a, b| a.name.cmp(&b.name));
    for t in ts {
        println!("  {:<48} {:?} {:?}", t.name, t.dims, t.ty);
    }
    Ok(())
}
