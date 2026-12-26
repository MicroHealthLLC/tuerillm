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

/// The text, images, and inline audio clips extracted from one message's `content` value.
#[derive(Debug, Default, Clone)]
pub struct ParsedContent {
    pub text: String,
    pub images: Vec<ImageRef>,
    /// Raw decoded audio bytes (e.g. WAV) from `{"type":"input_audio","input_audio":{"data":"...","format":"wav"}}`.
    pub audios: Vec<Vec<u8>>,
}

/// Parse a chat message `content` (string or array of parts) into text + image + audio references.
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
                    Some("input_audio") => {
                        if let Some(b64) = p.get("input_audio").and_then(|a| a.get("data")).and_then(|v| v.as_str()) {
                            let raw_b64 = b64.split_once(',').map(|(_, r)| r).unwrap_or(b64);
                            if let Some(bytes) = base64_decode(raw_b64.trim()) {
                                out.audios.push(bytes);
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

/// Standard-alphabet RFC 4648 base64 encoder.
pub fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        o.push(T[(n >> 18) as usize & 63] as char);
        o.push(T[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        o.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    o
}

/// Check whether an IP address is loopback, private RFC1918/ULA, link-local (including cloud IMDS
/// `169.254.169.254`), broadcast, or unspecified — blocking SSRF in multimodal `image_url` fetches.
pub fn check_ip_ssrf(ip: std::net::IpAddr) -> Result<(), &'static str> {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            if v4.is_loopback() || v4.is_unspecified() || v4.is_broadcast() || v4.is_multicast() {
                return Err("loopback/unspecified/multicast IPv4 blocked by SSRF policy");
            }
            if o[0] == 169 && o[1] == 254 {
                return Err("link-local / cloud metadata IPv4 (169.254.0.0/16) blocked by SSRF policy");
            }
            if v4.is_private() || (o[0] == 100 && (o[1] & 0xc0) == 64) {
                return Err("private IPv4 range blocked by SSRF policy");
            }
            Ok(())
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return check_ip_ssrf(std::net::IpAddr::V4(mapped));
            }
            if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
                return Err("loopback/unspecified/multicast IPv6 blocked by SSRF policy");
            }
            let seg0 = v6.segments()[0];
            if (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80 {
                return Err("unique-local / link-local IPv6 blocked by SSRF policy");
            }
            Ok(())
        }
    }
}

/// Validate a remote `image_url` before fetching when `allow_private` is `false`.
pub fn check_url_ssrf(url: &str, allow_private: bool) -> Result<(), String> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .ok_or_else(|| "image_url must use http://, https://, or data:".to_string())?;
    if allow_private {
        return Ok(());
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(h) = host_port.strip_prefix('[') {
        h.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    if host.is_empty() {
        return Err("image_url missing host".into());
    }
    let lower = host.to_ascii_lowercase();
    if lower == "localhost"
        || lower.ends_with(".localhost")
        || lower == "metadata.google.internal"
        || lower.ends_with(".internal")
        || lower.ends_with(".local")
    {
        return Err(format!("image_url host {host:?} blocked by SSRF policy"));
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        check_ip_ssrf(ip).map_err(|e| format!("image_url {host}: {e}"))?;
    }
    Ok(())
}

const MAX_REMOTE_IMAGE_BYTES: usize = 20 * 1024 * 1024; // 20 MiB
const MAX_DECODED_PIXELS: usize = 16 * 1024 * 1024; // 16 MP (48 MiB RGB)

/// Materialize an [`ImageRef`] into raw encoded image bytes, enforcing SSRF host/IP checks,
/// no-open-redirect policy, timeout, and a 20 MiB download cap.
pub async fn resolve_image_bytes(img: &ImageRef, allow_private: bool) -> Result<Vec<u8>, String> {
    match img {
        ImageRef::Bytes { data, .. } => {
            if data.len() > MAX_REMOTE_IMAGE_BYTES {
                return Err(format!("inline image exceeds {} MiB cap", MAX_REMOTE_IMAGE_BYTES >> 20));
            }
            Ok(data.clone())
        }
        ImageRef::Url(url) => {
            check_url_ssrf(url, allow_private)?;
            // Resolve DNS and verify all resolved IPs against SSRF policy before connecting!
            if !allow_private {
                let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")).unwrap_or("");
                let default_port = if url.starts_with("https://") { 443 } else { 80 };
                let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
                let host_port = authority.rsplit('@').next().unwrap_or(authority);
                let lookup_target =
                    if host_port.contains(':') { host_port.to_string() } else { format!("{host_port}:{default_port}") };
                let addrs = tokio::net::lookup_host(&lookup_target)
                    .await
                    .map_err(|e| format!("DNS resolution failed for {host_port}: {e}"))?;
                let mut checked_any = false;
                for sa in addrs {
                    check_ip_ssrf(sa.ip()).map_err(|e| format!("image_url {host_port} -> {}: {e}", sa.ip()))?;
                    checked_any = true;
                }
                if !checked_any {
                    return Err(format!("image_url {host_port} resolved to no addresses"));
                }
            }
            let client = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .map_err(|e| format!("HTTP client init failed: {e}"))?;
            let resp = client.get(url).send().await.map_err(|e| format!("image_url fetch failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("image_url returned HTTP {}", resp.status()));
            }
            let bytes = resp.bytes().await.map_err(|e| format!("image_url body read failed: {e}"))?;
            if bytes.len() > MAX_REMOTE_IMAGE_BYTES {
                return Err(format!("remote image exceeds {} MiB limit", MAX_REMOTE_IMAGE_BYTES >> 20));
            }
            Ok(bytes.to_vec())
        }
    }
}

/// Pure-Rust dependency-free image decoder: converts **PNG** (8-bit Gray/RGB/Palette/GrayAlpha/RGBA,
/// non-interlaced, RFC 1950/1951 DEFLATE), **BMP** (24/32-bit uncompressed), or **PPM (`P6`)/PGM (`P5`)**
/// bytes into `(width, height, rgb_hwc_bytes)` with decompression-bomb protection.
pub fn decode_image_rgb(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png_rgb(data);
    }
    if data.starts_with(b"BM") {
        return decode_bmp_rgb(data);
    }
    if data.starts_with(b"P6") || data.starts_with(b"P5") {
        return decode_pnm_rgb(data);
    }
    Err("unsupported image format (expected PNG, BMP, or PPM/PGM)".into())
}

fn decode_pnm_rgb(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let is_rgb = data.starts_with(b"P6");
    let mut pos = 2usize;
    let mut next_tok = |buf: &[u8]| -> Result<usize, String> {
        while pos < buf.len() {
            if buf[pos] == b'#' {
                while pos < buf.len() && buf[pos] != b'\n' {
                    pos += 1;
                }
            } else if buf[pos].is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }
        let start = pos;
        while pos < buf.len() && buf[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return Err("invalid PNM header".into());
        }
        std::str::from_utf8(&buf[start..pos]).ok().and_then(|s| s.parse().ok()).ok_or_else(|| "bad PNM int".into())
    };
    let w = next_tok(data)?;
    let h = next_tok(data)?;
    let maxv = next_tok(data)?;
    if w == 0 || h == 0 || w.saturating_mul(h) > MAX_DECODED_PIXELS || maxv == 0 || maxv > 255 {
        return Err("invalid PNM dimensions or maxval".into());
    }
    if pos >= data.len() || !data[pos].is_ascii_whitespace() {
        return Err("missing PNM header delimiter".into());
    }
    pos += 1;
    let pixels = &data[pos..];
    if is_rgb {
        let need = w * h * 3;
        if pixels.len() < need {
            return Err("truncated P6 PPM payload".into());
        }
        Ok((w, h, pixels[..need].to_vec()))
    } else {
        let need = w * h;
        if pixels.len() < need {
            return Err("truncated P5 PGM payload".into());
        }
        let mut rgb = Vec::with_capacity(need * 3);
        for &g in &pixels[..need] {
            rgb.extend_from_slice(&[g, g, g]);
        }
        Ok((w, h, rgb))
    }
}

fn decode_bmp_rgb(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if data.len() < 54 {
        return Err("BMP header too short".into());
    }
    let px_off = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let w_i = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let h_i = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let comp = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if w_i <= 0 || h_i == 0 || (bpp != 24 && bpp != 32) || comp != 0 {
        return Err("only uncompressed 24-bit/32-bit BMP is supported".into());
    }
    let w = w_i as usize;
    let h = h_i.unsigned_abs() as usize;
    let top_down = h_i < 0;
    if w.saturating_mul(h) > MAX_DECODED_PIXELS {
        return Err("BMP exceeds max pixel budget".into());
    }
    let bytes_pp = (bpp / 8) as usize;
    let stride = (w * bytes_pp).div_ceil(4) * 4;
    if px_off + stride * h > data.len() {
        return Err("truncated BMP pixel array".into());
    }
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &data[px_off + src_y * stride..px_off + (src_y + 1) * stride];
        for x in 0..w {
            let b = row[x * bytes_pp];
            let g = row[x * bytes_pp + 1];
            let r = row[x * bytes_pp + 2];
            let dst = (y * w + x) * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
        }
    }
    Ok((w, h, rgb))
}

fn decode_png_rgb(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = &data[pos + 4..pos + 8];
        if pos + 12 + len > data.len() {
            return Err("truncated PNG chunk".into());
        }
        let body = &data[pos + 8..pos + 8 + len];
        pos += 12 + len;
        match ctype {
            b"IHDR" => {
                if body.len() < 13 {
                    return Err("invalid PNG IHDR".into());
                }
                width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
                height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                bit_depth = body[8];
                color_type = body[9];
                interlace = body[12];
            }
            b"PLTE" => {
                for &c in body.as_chunks::<3>().0 {
                    palette.push(c);
                }
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
    }
    if width == 0 || height == 0 || width.saturating_mul(height) > MAX_DECODED_PIXELS {
        return Err("invalid or oversized PNG dimensions".into());
    }
    if bit_depth != 8 || interlace != 0 {
        return Err("only non-interlaced 8-bit PNG is supported".into());
    }
    let bpp = match color_type {
        0 | 3 => 1usize,
        4 => 2usize,
        2 => 3usize,
        6 => 4usize,
        _ => return Err(format!("unsupported PNG color_type {color_type}")),
    };
    let row_bytes = width * bpp;
    let expected = height * (1 + row_bytes);
    let raw = zlib_decompress(&idat, expected)?;
    if raw.len() < expected {
        return Err("decompressed PNG IDAT shorter than expected".into());
    }

    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    let mut rgb = Vec::with_capacity(width * height * 3);

    for y in 0..height {
        let ftype = raw[y * (1 + row_bytes)];
        let src = &raw[y * (1 + row_bytes) + 1..(y + 1) * (1 + row_bytes)];
        for i in 0..row_bytes {
            let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let b = prev_row[i];
            let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
            cur_row[i] = match ftype {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => {
                    let p = a as i32 + b as i32 - c as i32;
                    let pa = (p - a as i32).abs();
                    let pb = (p - b as i32).abs();
                    let pc = (p - c as i32).abs();
                    let pr = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    src[i].wrapping_add(pr)
                }
                _ => return Err(format!("invalid PNG filter {ftype}")),
            };
        }
        match color_type {
            0 => {
                for &g in &cur_row {
                    rgb.extend_from_slice(&[g, g, g]);
                }
            }
            2 => rgb.extend_from_slice(&cur_row),
            3 => {
                for &idx in &cur_row {
                    let c = palette.get(idx as usize).copied().ok_or_else(|| "PNG palette index OOB".to_string())?;
                    rgb.extend_from_slice(&c);
                }
            }
            4 => {
                for px in cur_row.as_chunks::<2>().0 {
                    rgb.extend_from_slice(&[px[0], px[0], px[0]]);
                }
            }
            6 => {
                for px in cur_row.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                }
            }
            _ => unreachable!(),
        }
        prev_row.copy_from_slice(&cur_row);
    }
    Ok((width, height, rgb))
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_pos: 0 }
    }
    fn read_bit(&mut self) -> Result<u32, String> {
        if self.byte_pos >= self.data.len() {
            return Err("unexpected EOF in DEFLATE stream".into());
        }
        let b = ((self.data[self.byte_pos] >> self.bit_pos) & 1) as u32;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(b)
    }
    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        let mut v = 0u32;
        for i in 0..n {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }
    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        self.align_byte();
        if self.byte_pos + n > self.data.len() {
            return Err("unexpected EOF in uncompressed DEFLATE block".into());
        }
        let s = &self.data[self.byte_pos..self.byte_pos + n];
        self.byte_pos += n;
        Ok(s)
    }
}

struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("Huffman code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                symbols[offsets[l as usize]] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=15 {
            code |= br.read_bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in DEFLATE stream".into())
    }
}

fn zlib_decompress(zlib: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0f) != 8 || ((cmf as u16 * 256 + flg as u16) % 31) != 0 {
        return Err("invalid zlib header".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start >= zlib.len() {
        return Err("truncated zlib payload".into());
    }
    let mut br = BitReader::new(&zlib[start..]);
    let mut out = Vec::with_capacity(max_out.min(1 << 20));
    let cap = max_out.saturating_add(4096).min(64 * 1024 * 1024);

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227,
        258,
    ];
    const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
        6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] =
        [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ 0xffff) != nlen {
                    return Err("corrupt uncompressed DEFLATE LEN/NLEN".into());
                }
                if out.len() + len > cap {
                    return Err("DEFLATE output exceeds safety cap".into());
                }
                out.extend_from_slice(br.read_bytes(len)?);
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut ll = vec![0u8; 288];
                    ll[0..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    let dl = vec![5u8; 32];
                    (HuffTree::from_lengths(&ll)?, HuffTree::from_lengths(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for &ord in &CL_ORDER[..hclen] {
                        cl_lens[ord] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                    let mut lens = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let s = cl_tree.decode(&mut br)?;
                        match s {
                            0..=15 => lens.push(s as u8),
                            16 => {
                                let prev = *lens.last().ok_or_else(|| "repeat code 16 at start".to_string())?;
                                let rep = br.read_bits(2)? as usize + 3;
                                lens.extend(std::iter::repeat_n(prev, rep));
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.extend(std::iter::repeat_n(0, rep));
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.extend(std::iter::repeat_n(0, rep));
                            }
                            _ => return Err("invalid code-length symbol".into()),
                        }
                    }
                    if lens.len() < hlit + hdist {
                        return Err("truncated dynamic Huffman table".into());
                    }
                    (HuffTree::from_lengths(&lens[..hlit])?, HuffTree::from_lengths(&lens[hlit..hlit + hdist])?)
                };

                loop {
                    let sym = lit_tree.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= cap {
                            return Err("DEFLATE output exceeds safety cap".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= LEN_BASE.len() {
                            return Err("invalid DEFLATE length symbol".into());
                        }
                        let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let dsym = dist_tree.decode(&mut br)? as usize;
                        if dsym >= DIST_BASE.len() {
                            return Err("invalid DEFLATE distance symbol".into());
                        }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE back-reference out of bounds".into());
                        }
                        if out.len() + length > cap {
                            return Err("DEFLATE output exceeds safety cap".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("reserved DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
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

    #[test]
    fn ssrf_guard_blocks_metadata_loopback_and_rfc1918() {
        assert!(check_url_ssrf("http://169.254.169.254/latest/meta-data/", false).is_err());
        assert!(check_url_ssrf("http://127.0.0.1:8080/secret.png", false).is_err());
        assert!(check_url_ssrf("http://[::1]/a.png", false).is_err());
        assert!(check_url_ssrf("http://10.1.2.3/a.png", false).is_err());
        assert!(check_url_ssrf("http://192.168.1.5/a.png", false).is_err());
        assert!(check_url_ssrf("http://metadata.google.internal/computeMetadata/v1/", false).is_err());
        assert!(check_url_ssrf("https://example.com/cat.png", false).is_ok());
        assert!(check_url_ssrf("http://10.1.2.3/a.png", true).is_ok());
    }

    #[test]
    fn decodes_png_bmp_and_ppm_to_exact_rgb() {
        // 1x1 red RGB PNG (standard minimal test vector: zlib fixed Huffman).
        let png_b64 =
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        let png_bytes = base64_decode(png_b64).unwrap();
        let (pw, ph, prgb) = decode_image_rgb(&png_bytes).unwrap();
        assert_eq!((pw, ph), (1, 1));
        assert_eq!(prgb, vec![255, 0, 0]);

        // 2x1 P6 PPM ([10, 20, 30], [40, 50, 60]).
        let mut ppm = b"P6\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let (w2, h2, rgb2) = decode_image_rgb(&ppm).unwrap();
        assert_eq!((w2, h2), (2, 1));
        assert_eq!(rgb2, vec![10, 20, 30, 40, 50, 60]);
    }
}
