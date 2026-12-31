//! Pure (network-free) logic: quant-tag extraction, file classification, variant grouping and
//! default / draft / mmproj selection.

use crate::{HubError, ModelRef, RemoteFile, Resolved, Result};

/// Default quant preference when the user did not ask for one.
pub const DEFAULT_PREFERENCE: &[&str] =
    &["Q8_0", "UD-Q8_K_XL", "Q8_K_XL", "UD-Q6_K_XL", "Q6_K", "UD-Q5_K_XL", "Q5_K_M", "BF16", "F16"];

const LOW_BIT_MARKERS: &[&str] = &["IQ1", "IQ2", "IQ3", "Q2_K", "Q3_K", "TQ1", "TQ2"];

pub(crate) fn basename(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

pub(crate) fn parent(p: &str) -> &str {
    p.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
}

fn strip_gguf(name: &str) -> &str {
    let n = name.len();
    match name.get(n.saturating_sub(5)..) {
        Some(ext) if n >= 5 && ext.eq_ignore_ascii_case(".gguf") => &name[..n - 5],
        _ => name,
    }
}

/// Split a `-00001-of-00002` shard suffix off a file stem.
pub(crate) fn split_shard(stem: &str) -> (&str, Option<(u32, u32)>) {
    let n = stem.len();
    if n < 15 {
        return (stem, None);
    }
    let Some(tail) = stem.get(n - 15..) else {
        return (stem, None);
    };
    let b = tail.as_bytes();
    let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
    if b[0] == b'-' && digits(1..6) && &tail[6..10] == "-of-" && digits(10..15) {
        let idx = tail[1..6].parse().unwrap_or(0);
        let total = tail[10..15].parse().unwrap_or(0);
        (&stem[..n - 15], Some((idx, total)))
    } else {
        (stem, None)
    }
}

fn is_quant_token(t: &str) -> bool {
    let u = t.to_ascii_uppercase();
    const EXACT: &[&str] = &["BF16", "F16", "F32", "FP16", "FP32", "F64", "FP8", "F8", "NVFP4", "MXFP4", "FP4"];
    if EXACT.contains(&u.as_str()) || u.starts_with("MXFP4_") || u.starts_with("NVFP4_") || u.starts_with("FP8_") {
        return true;
    }
    let b = u.as_bytes();
    let digit_at = |i: usize| b.len() > i && b[i].is_ascii_digit();
    (u.starts_with('Q') && digit_at(1)) || ((u.starts_with("IQ") || u.starts_with("TQ")) && digit_at(2))
}

/// Extract the quant tag (e.g. `UD-Q4_K_XL`, `Q8_0`, `BF16`) from a repo path, if any.
pub fn quant_tag(path: &str) -> Option<String> {
    let (stem, _) = split_shard(strip_gguf(basename(path)));
    if let Some(bpw) = bpw_tag(stem) {
        return Some(bpw);
    }
    let toks: Vec<&str> = stem.split(['-', '.']).collect();
    for i in (0..toks.len()).rev() {
        if is_quant_token(toks[i]) {
            if i > 0 && toks[i - 1].eq_ignore_ascii_case("UD") {
                return Some(format!("UD-{}", toks[i]));
            }
            return Some(toks[i].to_string());
        }
    }
    None
}

/// Ora-style mixed-type builds are named by their average bits per weight (`...-Ora-3.1bpw`): the tag is
/// `3.1bpw`.
fn bpw_tag(stem: &str) -> Option<String> {
    let b = stem.as_bytes();
    let n = b.len();
    if n < 6 || !stem.to_ascii_lowercase().ends_with("bpw") {
        return None;
    }
    // Walk back over `<digits>.<digits>` before the trailing `bpw`.
    let mut i = n - 3;
    while i > 0 && (b[i - 1].is_ascii_digit() || b[i - 1] == b'.') {
        i -= 1;
    }
    let num = &stem[i..n - 3];
    let ok = num.split_once('.').is_some_and(|(a, f)| {
        !a.is_empty() && !f.is_empty() && a.bytes().all(|c| c.is_ascii_digit()) && f.bytes().all(|c| c.is_ascii_digit())
    });
    (ok && (i == 0 || matches!(b[i - 1], b'-' | b'_'))).then(|| format!("{num}bpw"))
}

fn strip_ud(tag: &str) -> String {
    let u = tag.to_ascii_uppercase();
    u.strip_prefix("UD-").map(str::to_string).unwrap_or(u)
}

/// Case-insensitive quant equality; `Q8_K_XL` also matches `UD-Q8_K_XL`.
pub(crate) fn quant_eq(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b) || strip_ud(a) == strip_ud(b)
}

/// Approximate bits per weight of a quant tag (0 if unknown).
pub fn quant_bits(tag: &str) -> u32 {
    let u = strip_ud(tag);
    match u.as_str() {
        "F32" | "FP32" => 32,
        "BF16" | "F16" | "FP16" => 16,
        "FP8" | "F8" => 8,
        "NVFP4" | "MXFP4" | "FP4" => 4,
        _ if u.starts_with("FP8_") => 8,
        _ if u.starts_with("MXFP4_") || u.starts_with("NVFP4_") => 4,
        _ => u
            .strip_prefix("IQ")
            .or_else(|| u.strip_prefix("TQ"))
            .or_else(|| u.strip_prefix('Q'))
            .and_then(|r| r.chars().next())
            .and_then(|c| c.to_digit(10))
            .unwrap_or(0),
    }
}

/// True for 1–3-bit quants that are refused unless `allow_low_bit` is set.
pub fn is_low_bit(tag: &str) -> bool {
    let u = tag.to_ascii_uppercase();
    LOW_BIT_MARKERS.iter().any(|m| u.contains(m)) || (1..=3).contains(&quant_bits(tag))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Main,
    Mmproj,
    Mtp,
    Dflash,
    /// Qwen4 n-gram (PLE) embedding table, shared by every build in the repo.
    Ngram,
    Ignore,
}

fn classify(path: &str) -> Kind {
    let lower = path.to_ascii_lowercase();
    let base = basename(&lower);
    if !base.ends_with(".gguf") || base.starts_with("imatrix") {
        return Kind::Ignore;
    }
    let dirs: Vec<&str> = parent(&lower).split('/').collect();
    let has = |prefix: &str| {
        base.starts_with(&format!("{prefix}-")) || base.starts_with(&format!("{prefix}_")) || dirs.contains(&prefix)
    };
    if base.contains("-ngram-") && dirs.contains(&"ngram") {
        Kind::Ngram
    } else if base.starts_with("mmproj") || dirs.contains(&"mmproj") {
        Kind::Mmproj
    } else if has("mtp") {
        Kind::Mtp
    } else if has("dflash") || has("dspark") {
        Kind::Dflash
    } else {
        Kind::Main
    }
}

#[derive(Debug, Default)]
pub(crate) struct Layout {
    /// (quant tag, ordered shards), sorted best-first.
    pub variants: Vec<(String, Vec<RemoteFile>)>,
    pub mmproj: Vec<RemoteFile>,
    /// (0 = mtp, 1 = dflash, file)
    pub drafts: Vec<(u8, RemoteFile)>,
    /// n-gram (PLE) tables, e.g. `ngram/<model>-ngram-BF16.gguf` and `...-Q8_0.gguf`.
    pub ngrams: Vec<RemoteFile>,
}

pub(crate) fn analyze(files: &[RemoteFile]) -> Layout {
    let mut layout = Layout::default();
    for f in files {
        match classify(&f.path) {
            Kind::Ignore => {}
            Kind::Ngram => layout.ngrams.push(f.clone()),
            Kind::Mmproj => layout.mmproj.push(f.clone()),
            Kind::Mtp => layout.drafts.push((0, f.clone())),
            Kind::Dflash => layout.drafts.push((1, f.clone())),
            Kind::Main => {
                let tag =
                    quant_tag(&f.path).unwrap_or_else(|| split_shard(strip_gguf(basename(&f.path))).0.to_string());
                match layout.variants.iter_mut().find(|(t, _)| t.eq_ignore_ascii_case(&tag)) {
                    Some((_, v)) => v.push(f.clone()),
                    None => layout.variants.push((tag, vec![f.clone()])),
                }
            }
        }
    }
    for (tag, v) in &mut layout.variants {
        v.sort_by(|a, b| a.path.cmp(&b.path));
        if let Some((_, total)) = split_shard(strip_gguf(basename(&v[0].path))).1 {
            if v.len() != total as usize {
                tracing::warn!(quant = %tag, have = v.len(), total, "incomplete split GGUF in repo listing");
            }
        }
    }
    layout.variants.sort_by(|(a, _), (b, _)| {
        quant_bits(b).cmp(&quant_bits(a)).then_with(|| a.to_ascii_uppercase().cmp(&b.to_ascii_uppercase()))
    });
    layout
}

fn allowed_variants(layout: &Layout) -> Vec<String> {
    layout.variants.iter().filter(|(t, _)| !is_low_bit(t)).map(|(t, _)| t.clone()).collect()
}

pub(crate) fn select_variant(layout: &Layout, requested: Option<&str>, allow_low_bit: bool) -> Result<usize> {
    let all: Vec<String> = layout.variants.iter().map(|(t, _)| t.clone()).collect();
    if let Some(req) = requested {
        let idx = layout
            .variants
            .iter()
            .position(|(t, _)| t.eq_ignore_ascii_case(req))
            .or_else(|| {
                let m: Vec<usize> = (0..all.len()).filter(|&i| quant_eq(&all[i], req)).collect();
                (m.len() == 1).then(|| m[0])
            })
            .ok_or_else(|| HubError::NoVariant { requested: req.to_string(), available: all.clone() })?;
        if !allow_low_bit && is_low_bit(&all[idx]) {
            return Err(HubError::LowBit { quant: all[idx].clone(), allowed: allowed_variants(layout) });
        }
        return Ok(idx);
    }
    for pref in DEFAULT_PREFERENCE {
        if let Some(i) = all.iter().position(|t| t.eq_ignore_ascii_case(pref)) {
            return Ok(i);
        }
    }
    // Anything meeting the quality floor (variants are sorted best-first).
    if let Some(i) = all.iter().position(|t| !is_low_bit(t)) {
        return Ok(i);
    }
    if allow_low_bit && !all.is_empty() {
        return Ok(0);
    }
    Err(HubError::LowBit { quant: all.join(", "), allowed: Vec::new() })
}

fn quality_rank(tag: Option<&str>, order: &[&str]) -> u32 {
    let Some(tag) = tag else { return 500 };
    if let Some(i) = order.iter().position(|o| quant_eq(o, tag)) {
        return i as u32;
    }
    if is_low_bit(tag) {
        1000
    } else {
        100 - quant_bits(tag).min(99)
    }
}

pub(crate) fn choose_mmproj(layout: &Layout) -> Option<RemoteFile> {
    layout
        .mmproj
        .iter()
        .min_by_key(|f| {
            let t = quant_tag(&f.path);
            (quality_rank(t.as_deref(), &["BF16", "F16", "F32", "Q8_0"]), f.path.clone())
        })
        .cloned()
}

pub(crate) fn choose_draft(layout: &Layout) -> Option<RemoteFile> {
    layout
        .drafts
        .iter()
        .min_by_key(|(kind, f)| {
            let t = quant_tag(&f.path);
            let rank = quality_rank(t.as_deref(), &["Q8_0", "BF16", "F16", "F32"]);
            // High quality (Q8_0/BF16/F16/F32) first; within that prefer mtp over dflash.
            (rank >= 10, *kind, rank, f.path.clone())
        })
        .map(|(_, f)| f.clone())
}

fn is_companion_meta(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let base = basename(&lower);
    matches!(
        base,
        "config.json"
            | "generation_config.json"
            | "preprocessor_config.json"
            | "feature_extractor_config.json"
            | "processor_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "vocab.json"
            | "merges.txt"
            | "added_tokens.json"
            | "sentencepiece.bpe.model"
            | "spiece.model"
            | "model.safetensors.index.json"
            | "diffusion_pytorch_model.safetensors.index.json"
            | "model_index.json"
            | "voices.json"
    ) || (lower.starts_with("voices/") && (base.ends_with(".bin") || base.ends_with(".json")))
        || (base.ends_with("/config.json")
            || lower.ends_with("/config.json")
            || lower.ends_with("/scheduler_config.json"))
}

/// Resolve a non-GGUF Hugging Face repository (`SAFETENSORS`, `ONNX`, or `GGML`/`BIN` bundle)
/// for STT, TTS, Music, Video, Omni, and Safetensors BERT/Encoder models.
fn resolve_non_gguf(r: &ModelRef, files: &[RemoteFile]) -> Result<Resolved> {
    let mut safetensors: Vec<RemoteFile> =
        files.iter().filter(|f| f.path.to_ascii_lowercase().ends_with(".safetensors")).cloned().collect();
    let mut onnx: Vec<RemoteFile> = files
        .iter()
        .filter(|f| {
            let l = f.path.to_ascii_lowercase();
            l.ends_with(".onnx") || l.ends_with(".onnx_data")
        })
        .cloned()
        .collect();
    let mut ggml_bins: Vec<RemoteFile> = files
        .iter()
        .filter(|f| {
            let b = basename(&f.path).to_ascii_lowercase();
            b.ends_with(".bin") && (b.starts_with("ggml-") || b.starts_with("pytorch_model") || b == "model.bin")
        })
        .cloned()
        .collect();

    safetensors.sort_by(|a, b| a.path.cmp(&b.path));
    onnx.sort_by(|a, b| a.path.cmp(&b.path));
    ggml_bins.sort_by(|a, b| a.path.cmp(&b.path));

    let mut variants = Vec::new();
    if !safetensors.is_empty() {
        variants.push("SAFETENSORS".to_string());
    }
    if !onnx.is_empty() {
        variants.push("ONNX".to_string());
    }
    if !ggml_bins.is_empty() {
        variants.push("BIN".to_string());
    }
    if variants.is_empty() {
        return Err(HubError::NotFound(format!(
            "no GGUF, Safetensors, ONNX, or model.bin weights found in {}@{}",
            r.repo, r.revision
        )));
    }

    let req_upper = r.quant.as_deref().map(str::to_ascii_uppercase);
    let chosen = match req_upper.as_deref() {
        Some("ONNX") if !onnx.is_empty() => "ONNX",
        Some("BIN" | "GGML") if !ggml_bins.is_empty() => "BIN",
        Some("SAFETENSORS" | "BF16" | "FP16" | "F16" | "F32") if !safetensors.is_empty() => "SAFETENSORS",
        Some(other) => {
            // Check if `other` matches a specific filename stem (e.g. `ggml-large-v3-turbo` or `model_q8f16`).
            let stem_hits: Vec<RemoteFile> = files
                .iter()
                .filter(|f| {
                    let l = f.path.to_ascii_lowercase();
                    (l.ends_with(".safetensors") || l.ends_with(".onnx") || l.ends_with(".bin"))
                        && l.contains(&other.to_ascii_lowercase())
                })
                .cloned()
                .collect();
            if !stem_hits.is_empty() {
                let mut bundle = stem_hits;
                for f in files {
                    if is_companion_meta(&f.path) && !bundle.iter().any(|x| x.path == f.path) {
                        bundle.push(f.clone());
                    }
                }
                return Ok(Resolved {
                    model_ref: r.clone(),
                    quant: other.to_string(),
                    files: bundle,
                    mmproj: None,
                    draft: None,
                    variants,
                });
            }
            return Err(HubError::NoVariant { requested: other.to_string(), available: variants });
        }
        None => variants[0].as_str(),
    };

    let mut main_weights = match chosen {
        "SAFETENSORS" => {
            // Prefer root `model.safetensors` or sharded `model-00001-of-*.safetensors` first so `files[0]` is primary.
            safetensors.sort_by_key(|f| {
                let p = f.path.to_ascii_lowercase();
                let rank = if p == "model.safetensors" || p.starts_with("model-00001-of-") {
                    0
                } else if !p.contains('/') {
                    1
                } else {
                    2
                };
                (rank, p)
            });
            safetensors
        }
        "ONNX" => onnx,
        _ => ggml_bins,
    };

    for f in files {
        if is_companion_meta(&f.path) && !main_weights.iter().any(|x| x.path == f.path) {
            main_weights.push(f.clone());
        }
    }

    Ok(Resolved {
        model_ref: r.clone(),
        quant: chosen.to_string(),
        files: main_weights,
        mmproj: None,
        draft: None,
        variants,
    })
}

/// Pick the n-gram table: BF16 unless `small` (disk is short), then Q8_0 (falling back to the other).
pub(crate) fn choose_ngram(layout: &Layout, small: bool) -> Option<RemoteFile> {
    let order: &[&str] = if small { &["Q8_0", "BF16"] } else { &["BF16", "Q8_0"] };
    order
        .iter()
        .find_map(|want| {
            layout.ngrams.iter().find(|f| quant_tag(&f.path).is_some_and(|t| t.eq_ignore_ascii_case(want)))
        })
        .cloned()
}

/// Resolve a reference against a repo listing (no network).
#[cfg(test)]
pub(crate) fn resolve_listing(r: &ModelRef, files: &[RemoteFile], allow_low_bit: bool) -> Result<Resolved> {
    resolve_listing_ex(r, files, allow_low_bit, false)
}

/// Like [`resolve_listing`]; `small_ngram` prefers the Q8_0 n-gram table over BF16.
///
/// A build that is `...-00001-of-00002.gguf` with no sibling shard 2 in the repo gets the shared
/// n-gram table appended to `files` (the puller links it as the `-00002-of-00002` shard).
pub(crate) fn resolve_listing_ex(
    r: &ModelRef,
    files: &[RemoteFile],
    allow_low_bit: bool,
    small_ngram: bool,
) -> Result<Resolved> {
    let layout = analyze(files);
    let force_non_gguf = matches!(
        r.quant.as_deref().map(str::to_ascii_uppercase).as_deref(),
        Some("SAFETENSORS" | "ONNX" | "BIN" | "GGML")
    );
    if (layout.variants.is_empty() && r.file.is_none()) || force_non_gguf {
        return resolve_non_gguf(r, files);
    }
    let variants: Vec<String> = layout.variants.iter().map(|(t, _)| t.clone()).collect();

    let (quant, main_files) = if let Some(want) = &r.file {
        let f = files
            .iter()
            .find(|f| f.path == *want)
            .or_else(|| files.iter().find(|f| f.path.eq_ignore_ascii_case(want)))
            .ok_or_else(|| HubError::NotFound(format!("file `{want}` not found in {}", r.repo)))?;
        let (base, shard) = split_shard(strip_gguf(basename(&f.path)));
        let dir = parent(&f.path);
        let mut group: Vec<RemoteFile> = match shard {
            Some((_, total)) => files
                .iter()
                .filter(|g| {
                    let (b, s) = split_shard(strip_gguf(basename(&g.path)));
                    parent(&g.path) == dir && b == base && s.map(|x| x.1) == Some(total)
                })
                .cloned()
                .collect(),
            None => vec![f.clone()],
        };
        group.sort_by(|a, b| a.path.cmp(&b.path));
        let quant = quant_tag(&f.path).unwrap_or_else(|| base.to_string());
        if !allow_low_bit && is_low_bit(&quant) {
            return Err(HubError::LowBit { quant, allowed: allowed_variants(&layout) });
        }
        (quant, group)
    } else {
        if layout.variants.is_empty() {
            return Err(HubError::NotFound(format!("no GGUF model files found in {}@{}", r.repo, r.revision)));
        }
        let idx = select_variant(&layout, r.quant.as_deref(), allow_low_bit)?;
        layout.variants[idx].clone()
    };

    let mut main_files = main_files;
    if let Some(first) = main_files.first() {
        if let Some((1, 2)) = split_shard(strip_gguf(basename(&first.path))).1 {
            if main_files.len() == 1 {
                if let Some(n) = choose_ngram(&layout, small_ngram) {
                    main_files.push(n);
                }
            }
        }
    }
    Ok(Resolved {
        model_ref: r.clone(),
        quant,
        files: main_files,
        mmproj: choose_mmproj(&layout),
        draft: choose_draft(&layout),
        variants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(paths: &[&str]) -> Vec<RemoteFile> {
        paths
            .iter()
            .enumerate()
            .map(|(i, p)| RemoteFile { path: p.to_string(), size: 1000 + i as u64, sha256: Some(format!("{i:064x}")) })
            .collect()
    }

    const N: &str = "NemoChonk-Nano-95B-A7B-Preview";
    fn nano() -> Vec<RemoteFile> {
        let p = [
            format!("{N}-UD-IQ2_XXS.gguf"),
            format!("{N}-UD-IQ3_XXS.gguf"),
            format!("{N}-UD-Q2_K_XL.gguf"),
            format!("{N}-UD-Q3_K_XL.gguf"),
            format!("UD-Q4_K_XL/{N}-UD-Q4_K_XL-00001-of-00002.gguf"),
            format!("UD-Q4_K_XL/{N}-UD-Q4_K_XL-00002-of-00002.gguf"),
            format!("UD-Q8_K_XL/{N}-UD-Q8_K_XL-00002-of-00002.gguf"),
            format!("UD-Q8_K_XL/{N}-UD-Q8_K_XL-00001-of-00002.gguf"),
            "imatrix_unsloth.gguf_file".to_string(),
            "mmproj-BF16.gguf".to_string(),
            "mmproj-F16.gguf".to_string(),
            format!("mtp-{N}-Q8_0.gguf"),
            format!("mtp/mtp-{N}-BF16.gguf"),
            "README.md".to_string(),
            ".gitattributes".to_string(),
        ];
        listing(&p.iter().map(String::as_str).collect::<Vec<_>>())
    }

    const G: &str = "Muse-Glimmer-1.5-30B";
    fn glimmer() -> Vec<RemoteFile> {
        let p = [
            format!("{G}-BF16.gguf"),
            format!("{G}-NVFP4.gguf"),
            format!("{G}-Q8_0.gguf"),
            format!("{G}-UD-IQ2_M.gguf"),
            format!("{G}-UD-Q4_K_XL.gguf"),
            format!("{G}-UD-Q5_K_XL.gguf"),
            format!("{G}-UD-Q6_K_XL.gguf"),
            format!("dflash-{G}-Q4_K_M.gguf"),
            format!("dflash/dflash-{G}-BF16.gguf"),
            format!("dflash/dflash-{G}-Q8_0.gguf"),
            format!("mmproj-{G}-BF16.gguf"),
            format!("mmproj-{G}-Q8_0.gguf"),
        ];
        listing(&p.iter().map(String::as_str).collect::<Vec<_>>())
    }

    #[test]
    fn qwen4_ngram_companion() {
        let q = "Qwen4-35B-A3B-GSQ-RCO";
        let mut p: Vec<String> =
            ["IQ2_S", "IQ3_S", "Q3_K", "Q4_K_S"].iter().map(|t| format!("{q}-{t}-00001-of-00002.gguf")).collect();
        p.push("ngram/Qwen4-35B-A3B-ngram-BF16.gguf".into());
        p.push("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf".into());
        p.push("mmproj-Qwen4-35B-A3B-BF16.gguf".into());
        let l = listing(&p.iter().map(String::as_str).collect::<Vec<_>>());
        let mut r = ModelRef::parse("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:Q3_K").unwrap();
        r.quant = Some("Q3_K".into());
        let res = resolve_listing_ex(&r, &l, true, false).unwrap();
        assert_eq!(res.quant, "Q3_K");
        assert_eq!(res.files.len(), 2);
        assert!(res.files[0].path.ends_with("Q3_K-00001-of-00002.gguf"));
        assert!(res.files[1].path.ends_with("ngram-BF16.gguf"));
        let res = resolve_listing_ex(&r, &l, true, true).unwrap();
        assert!(res.files[1].path.ends_with("ngram-Q8_0.gguf"));
        assert!(!res.variants.iter().any(|v| v == "BF16"));
    }

    #[test]
    fn ora_bpw_layout() {
        let l = listing(&[
            "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf",
            "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf",
            "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        ]);
        let mut r = ModelRef::parse("oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF:3.1bpw").unwrap();
        r.quant = Some("3.1bpw".into());
        let res = resolve_listing_ex(&r, &l, true, false).unwrap();
        assert_eq!(res.quant, "3.1bpw");
        assert_eq!(res.files.len(), 1);
        assert!(res.files[0].path.ends_with("Ora-3.1bpw.gguf"));
        assert!(res.draft.as_ref().unwrap().path.starts_with("dflash-"));

        let l = listing(&[
            "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf",
            "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf",
            "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf",
            "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
        ]);
        let mut r = ModelRef::parse("oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw").unwrap();
        r.quant = Some("3.5bpw".into());
        let res = resolve_listing_ex(&r, &l, true, false).unwrap();
        assert_eq!(res.files.len(), 2);
        assert!(res.files[1].path.ends_with("3.5bpw-00002-of-00002.gguf"));

        let l = listing(&["Inkling-2-Mini-Ora-2.4bpw.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"]);
        let mut r = ModelRef::parse("oracomputing/Inkling-2-Mini-Ora-GGUF:2.4bpw").unwrap();
        r.quant = Some("2.4bpw".into());
        let res = resolve_listing_ex(&r, &l, true, false).unwrap();
        assert_eq!(res.files.len(), 1);
        assert!(res.draft.as_ref().unwrap().path.starts_with("dspark-"));
        assert_eq!(quant_tag("dspark-Inkling-2-Mini-Q8_0.gguf").unwrap(), "Q8_0");
    }

    #[test]
    fn quant_tags() {
        assert_eq!(quant_tag("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf").unwrap(), "2.5bpw");
        assert_eq!(quant_tag("Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf").unwrap(), "3.5bpw");
        assert_eq!(quant_tag(&format!("{N}-UD-Q8_K_XL.gguf")).unwrap(), "UD-Q8_K_XL");
        assert_eq!(quant_tag(&format!("UD-Q4_K_XL/{N}-UD-Q4_K_XL-00001-of-00002.gguf")).unwrap(), "UD-Q4_K_XL");
        assert_eq!(quant_tag(&format!("{N}-Q8_0.gguf")).unwrap(), "Q8_0");
        assert_eq!(quant_tag(&format!("{G}-BF16.gguf")).unwrap(), "BF16");
        assert_eq!(quant_tag("Model-MXFP4_MOE.gguf").unwrap(), "MXFP4_MOE");
        assert_eq!(quant_tag("Model-UD-MXFP4_MOE.gguf").unwrap(), "UD-MXFP4_MOE");
        assert_eq!(quant_tag("Model-NVFP4_Q8.gguf").unwrap(), "NVFP4_Q8");
        assert_eq!(quant_tag("Model-FP8_E4M3.gguf").unwrap(), "FP8_E4M3");
        assert_eq!(quant_tag("llama-2-7b.Q4_K_M.gguf").unwrap(), "Q4_K_M");
        assert_eq!(quant_tag("mmproj-F16.gguf").unwrap(), "F16");
        assert_eq!(quant_tag("model.gguf"), None);
        assert!(is_low_bit("UD-IQ2_XXS"));
        assert!(is_low_bit("ud-q3_k_xl"));
        assert!(is_low_bit("TQ1_0"));
        assert!(!is_low_bit("UD-Q4_K_XL"));
        assert!(!is_low_bit("NVFP4"));
        assert!(!is_low_bit("MXFP4_MOE"));
        assert!(!is_low_bit("FP8_E4M3"));
        assert!(!is_low_bit("BF16"));
    }

    #[test]
    fn nano_default() {
        let r = ModelRef::parse("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF").unwrap();
        let res = resolve_listing(&r, &nano(), false).unwrap();
        assert_eq!(res.quant, "UD-Q8_K_XL");
        assert_eq!(res.files.len(), 2);
        assert!(res.files[0].path.ends_with("-00001-of-00002.gguf"));
        assert!(res.files[1].path.ends_with("-00002-of-00002.gguf"));
        assert!(res.files.iter().all(|f| f.path.starts_with("UD-Q8_K_XL/")));
        assert_eq!(res.draft.unwrap().path, format!("mtp-{N}-Q8_0.gguf"));
        assert_eq!(res.mmproj.unwrap().path, "mmproj-BF16.gguf");
        for v in ["UD-IQ2_XXS", "UD-IQ3_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-Q8_K_XL"] {
            assert!(res.variants.iter().any(|x| x == v), "missing {v}: {:?}", res.variants);
        }
        assert_eq!(res.variants.len(), 6, "{:?}", res.variants);
        assert_eq!(res.variants[0], "UD-Q8_K_XL");
    }

    #[test]
    fn nano_explicit_and_low_bit() {
        let r = ModelRef::parse("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:ud-q4_k_xl").unwrap();
        let res = resolve_listing(&r, &nano(), false).unwrap();
        assert_eq!(res.quant, "UD-Q4_K_XL");
        assert_eq!(res.files.len(), 2);

        // Without the UD- prefix.
        let r = ModelRef::parse("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:Q8_K_XL").unwrap();
        assert_eq!(resolve_listing(&r, &nano(), false).unwrap().quant, "UD-Q8_K_XL");

        let r = ModelRef::parse("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-IQ2_XXS").unwrap();
        let err = resolve_listing(&r, &nano(), false).unwrap_err();
        match &err {
            HubError::LowBit { quant, allowed } => {
                assert_eq!(quant, "UD-IQ2_XXS");
                assert_eq!(allowed, &vec!["UD-Q8_K_XL".to_string(), "UD-Q4_K_XL".to_string()]);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(err.to_string().contains("UD-Q4_K_XL"));
        let res = resolve_listing(&r, &nano(), true).unwrap();
        assert_eq!(res.quant, "UD-IQ2_XXS");

        let r = ModelRef::parse("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:Q5_K_M").unwrap();
        assert!(matches!(resolve_listing(&r, &nano(), false), Err(HubError::NoVariant { .. })));
    }

    #[test]
    fn glimmer_default() {
        let r = ModelRef::parse("unsloth/Muse-Glimmer-1.5-30B-GGUF").unwrap();
        let res = resolve_listing(&r, &glimmer(), false).unwrap();
        assert_eq!(res.quant, "Q8_0");
        assert_eq!(res.files.len(), 1);
        assert_eq!(res.files[0].path, format!("{G}-Q8_0.gguf"));
        assert_eq!(res.draft.unwrap().path, format!("dflash/dflash-{G}-Q8_0.gguf"));
        assert_eq!(res.mmproj.unwrap().path, format!("mmproj-{G}-BF16.gguf"));
        assert_eq!(res.variants.len(), 7, "{:?}", res.variants);
        assert_eq!(res.variants[0], "BF16");
    }

    #[test]
    fn explicit_file_shards() {
        let r = ModelRef::parse(&format!("unsloth/x/UD-Q4_K_XL/{N}-UD-Q4_K_XL-00002-of-00002.gguf")).unwrap();
        let res = resolve_listing(&r, &nano(), false).unwrap();
        assert_eq!(res.quant, "UD-Q4_K_XL");
        assert_eq!(res.files.len(), 2);
        assert!(res.files[0].path.ends_with("00001-of-00002.gguf"));
    }

    #[test]
    fn default_falls_back_to_best_allowed() {
        let files = listing(&["M-UD-IQ2_M.gguf", "M-Q4_K_M.gguf", "M-NVFP4.gguf", "M-Q3_K_M.gguf"]);
        let r = ModelRef::new("a/b");
        let res = resolve_listing(&r, &files, false).unwrap();
        assert!(res.quant == "Q4_K_M" || res.quant == "NVFP4", "{}", res.quant);
        let only_low = listing(&["M-UD-IQ2_M.gguf"]);
        assert!(matches!(resolve_listing(&r, &only_low, false), Err(HubError::LowBit { .. })));
        assert_eq!(resolve_listing(&r, &only_low, true).unwrap().quant, "UD-IQ2_M");
    }

    #[test]
    fn resolves_safetensors_onnx_and_multicomponent_media_bundles() {
        let whisper_files =
            listing(&["README.md", "config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"]);
        let r = ModelRef::parse("openai/whisper-large-v3-turbo").unwrap();
        let res = resolve_listing(&r, &whisper_files, false).unwrap();
        assert_eq!(res.quant, "SAFETENSORS");
        assert_eq!(res.files[0].path, "model.safetensors");
        assert!(res.files.iter().any(|f| f.path == "config.json"));
        assert!(res.files.iter().any(|f| f.path == "preprocessor_config.json"));

        let kokoro_files = listing(&["config.json", "voices/af_heart.bin", "onnx/model.onnx"]);
        let r2 = ModelRef::parse("onnx-community/Kokoro-82M-v1.0-ONNX").unwrap();
        let res2 = resolve_listing(&r2, &kokoro_files, false).unwrap();
        assert_eq!(res2.quant, "ONNX");
        assert_eq!(res2.files[0].path, "onnx/model.onnx");
        assert!(res2.files.iter().any(|f| f.path == "voices/af_heart.bin"));
    }
}
