//! OpenAI multimodal `content` parsing for the chat API: pull `image_url` parts out of a
//! message's `content` array and decode data-URIs to raw image bytes. See
//! `docs/GEMMA4_VISION.md` §"Splicing into the text stream".
//!
//! The chat `content` may be a plain string (text only — the fast path) or an array of parts
//! like `{"type":"text","text":...}` and
//! `{"type":"image_url","image_url":{"url":"data:image/png;base64,..." | "http..."}}`.
//! This module extracts both without pulling in an image-codec dependency: PNG/JPEG decoding
//! to RGB pixels is the caller's job (the GPU vision backend), so here we only recover the
//! raw encoded bytes (base64 data-URIs) or the remote URL to fetch.

/// One image referenced by a chat message.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageRef {
    /// Decoded bytes of an inline `data:` URI (still PNG/JPEG/etc. — not yet pixels).
    Bytes { mime: String, data: Vec<u8> },
    /// A remote URL to fetch (`http(s)://...`).
    Url(String),
}

/// The text + images extracted from one message's `content` value.
#[derive(Debug, Default, Clone)]
pub struct ParsedContent {
    pub text: String,
    pub images: Vec<ImageRef>,
}

/// Parse a chat message `content` (string or array of parts) into text + image references.
pub fn parse_content(content: &serde_json::Value) -> ParsedContent {
    let mut out = ParsedContent::default();
    match content {
        serde_json::Value::String(s) => out.text = s.clone(),
        serde_json::Value::Array(parts) => {
            for p in parts {
                match p.get("type").and_then(|v| v.as_str()) {
                    Some("text") => {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            out.text.push_str(t);
                        }
                    }
                    Some("image_url") => {
                        if let Some(url) = p.get("image_url").and_then(|u| u.get("url")).and_then(|v| v.as_str()) {
                            if let Some(img) = parse_image_url(url) {
                                out.images.push(img);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    out
}

/// Does any message carry an image part? (Lets the handler keep text-only on the fast path.)
pub fn request_has_images(messages: &[serde_json::Value]) -> bool {
    messages.iter().any(|m| matches!(m.get("content"), Some(c) if !parse_content(c).images.is_empty()))
}

/// Parse an `image_url` url: a `data:[mime];base64,<b64>` data-URI → decoded bytes, else a
/// remote URL. Returns `None` for an unparseable data-URI.
pub fn parse_image_url(url: &str) -> Option<ImageRef> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, b64) = rest.split_once(',')?;
        if !meta.contains("base64") {
            return None; // only base64 data-URIs are supported
        }
        let mime = meta.split(';').next().unwrap_or("").to_string();
        let data = base64_decode(b64.trim())?;
        Some(ImageRef::Bytes { mime, data })
    } else if url.starts_with("http://") || url.starts_with("https://") {
        Some(ImageRef::Url(url.to_string()))
    } else {
        None
    }
}

/// Minimal standard-alphabet base64 decoder (RFC 4648), tolerant of whitespace and missing
/// padding. Returns `None` on an invalid character. Kept dependency-free on purpose.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    #[inline]
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for &c in s.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        let v = val(c)?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn base64_roundtrip_known_vectors() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9vYg==").unwrap(), b"foob");
        assert_eq!(base64_decode("Zm9vYmFy").unwrap(), b"foobar");
        // whitespace + missing padding tolerated
        assert!(base64_decode("Zm9v Ymar").is_some());
        assert_eq!(base64_decode("Zm8").unwrap(), b"fo");
        // invalid char rejected
        assert!(base64_decode("@@@@").is_none());
    }

    #[test]
    fn parses_data_uri_and_url() {
        let b64 = "iVBORw0KGgo="; // arbitrary bytes
        let data_uri = format!("data:image/png;base64,{b64}");
        match parse_image_url(&data_uri).unwrap() {
            ImageRef::Bytes { mime, data } => {
                assert_eq!(mime, "image/png");
                assert_eq!(data, base64_decode(b64).unwrap());
            }
            _ => panic!("expected bytes"),
        }
        assert_eq!(
            parse_image_url("https://example.com/cat.jpg"),
            Some(ImageRef::Url("https://example.com/cat.jpg".into()))
        );
        assert!(parse_image_url("ftp://nope").is_none());
    }

    #[test]
    fn parses_content_parts() {
        let content = json!([
            {"type": "text", "text": "what is in this image?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,Zm9v"}},
        ]);
        let p = parse_content(&content);
        assert_eq!(p.text, "what is in this image?");
        assert_eq!(p.images.len(), 1);
        assert_eq!(p.images[0], ImageRef::Bytes { mime: "image/jpeg".into(), data: b"foo".to_vec() });

        // plain string content → text only, no images (fast path)
        let plain = json!("hello");
        let p2 = parse_content(&plain);
        assert_eq!(p2.text, "hello");
        assert!(p2.images.is_empty());

        assert!(request_has_images(&[json!({"role":"user","content":content})]));
        assert!(!request_has_images(&[json!({"role":"user","content":"hi"})]));
    }
}
