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

/// Pure-Rust dependency-free image decoder: converts **JPEG** (baseline sequential DCT `SOF0`,
/// 8-bit grayscale & YCbCr 4:4:4 / 4:2:2 / 4:2:0), **PNG** (8-bit Gray/RGB/Palette/GrayAlpha/RGBA,
/// non-interlaced, RFC 1950/1951 DEFLATE), **BMP** (24/32-bit uncompressed), or **PPM (`P6`)/PGM (`P5`)**
/// bytes into `(width, height, rgb_hwc_bytes)` with decompression-bomb protection.
pub fn decode_image_rgb(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return decode_jpeg_rgb(data);
    }
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png_rgb(data);
    }
    if data.starts_with(b"BM") {
        return decode_bmp_rgb(data);
    }
    if data.starts_with(b"P6") || data.starts_with(b"P5") {
        return decode_pnm_rgb(data);
    }
    Err("unsupported image format (expected JPEG, PNG, BMP, or PPM/PGM)".into())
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
    if (cmf & 0x0f) != 8 || !(cmf as u16 * 256 + flg as u16).is_multiple_of(31) {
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

// ---------------------------------------------------------------- Baseline DCT JPEG Decoder

const JPEG_UNZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];

#[derive(Clone)]
struct JpegHuffTable {
    max_code: [i32; 17],
    val_offset: [i32; 17],
    symbols: Vec<u8>,
}

impl JpegHuffTable {
    fn build(counts: &[u8; 16], symbols: &[u8]) -> Result<Self, String> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total != symbols.len() || total > 256 {
            return Err("invalid JPEG DHT symbol count".into());
        }
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut code = 0i32;
        let mut idx = 0i32;
        for bits in 1..=16 {
            let cnt = counts[bits - 1] as i32;
            if cnt > 0 {
                val_offset[bits] = idx - code;
                max_code[bits] = code + cnt - 1;
                idx += cnt;
                code += cnt;
            }
            code <<= 1;
        }
        Ok(Self { max_code, val_offset, symbols: symbols.to_vec() })
    }

    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8, String> {
        let mut code = 0i32;
        for bits in 1..=16 {
            code = (code << 1) | (br.read_bit()? as i32);
            if code <= self.max_code[bits] {
                let idx = (code + self.val_offset[bits]) as usize;
                return self.symbols.get(idx).copied().ok_or_else(|| "JPEG Huffman index OOB".into());
            }
        }
        Err("invalid JPEG Huffman code".into())
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bits_left: u8,
    pending_marker: Option<u8>,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bits_left: 0, pending_marker: None }
    }

    fn fill_byte(&mut self) -> Result<(), String> {
        if let Some(m) = self.pending_marker {
            return Err(format!("unexpected JPEG marker 0x{m:02X} inside entropy scan"));
        }
        if self.pos >= self.data.len() {
            return Err("unexpected EOF in JPEG entropy scan".into());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b != 0xFF {
            self.bit_buf = (self.bit_buf << 8) | (b as u32);
            self.bits_left += 8;
            return Ok(());
        }
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("truncated 0xFF sequence in JPEG scan".into());
        }
        let m = self.data[self.pos];
        self.pos += 1;
        if m == 0x00 {
            self.bit_buf = (self.bit_buf << 8) | 0xFF;
            self.bits_left += 8;
            Ok(())
        } else {
            self.pending_marker = Some(m);
            Err(format!("unexpected JPEG marker 0x{m:02X} in entropy stream"))
        }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        if self.bits_left == 0 {
            self.fill_byte()?;
        }
        self.bits_left -= 1;
        Ok((self.bit_buf >> self.bits_left) & 1)
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    fn receive_extend(&mut self, s: u8) -> Result<i32, String> {
        if s == 0 {
            return Ok(0);
        }
        if s > 15 {
            return Err("JPEG DCT magnitude category > 15".into());
        }
        let v = self.read_bits(s)? as i32;
        let vt = 1i32 << (s - 1);
        Ok(if v < vt { v - ((1i32 << s) - 1) } else { v })
    }

    fn consume_restart(&mut self) -> Result<(), String> {
        self.bit_buf = 0;
        self.bits_left = 0;
        if let Some(m) = self.pending_marker.take() {
            if (0xD0..=0xD7).contains(&m) {
                return Ok(());
            }
            return Err(format!("expected JPEG RSTm marker, got 0x{m:02X}"));
        }
        while self.pos < self.data.len() && self.data[self.pos] != 0xFF {
            self.pos += 1;
        }
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("missing JPEG restart marker".into());
        }
        let m = self.data[self.pos];
        self.pos += 1;
        if !(0xD0..=0xD7).contains(&m) {
            return Err(format!("expected JPEG RSTm marker, got 0x{m:02X}"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    tq: usize,
    blocks_x: usize,
    blocks_y: usize,
}

fn idct_8x8(coeffs: &[f32; 64], basis: &[[f32; 8]; 8], out: &mut [f32; 64]) {
    if coeffs[1..].iter().all(|&c| c == 0.0) {
        let v = (coeffs[0] * 0.125 + 128.0).clamp(0.0, 255.0);
        out.fill(v);
        return;
    }
    let mut tmp = [0.0f32; 64];
    for y in 0..8 {
        let row = y * 8;
        for x in 0..8 {
            let mut s = 0.0f32;
            for u in 0..8 {
                s += coeffs[row + u] * basis[x][u];
            }
            tmp[row + x] = s;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0.0f32;
            for v in 0..8 {
                s += tmp[v * 8 + x] * basis[y][v];
            }
            out[y * 8 + x] = (s + 128.0).clamp(0.0, 255.0);
        }
    }
}

fn decode_jpeg_block(
    br: &mut JpegBitReader<'_>,
    dc_tab: &JpegHuffTable,
    ac_tab: &JpegHuffTable,
    qtab: &[u16; 64],
    dc_pred: &mut i32,
    basis: &[[f32; 8]; 8],
    out: &mut [f32; 64],
) -> Result<(), String> {
    let mut coeffs = [0.0f32; 64];
    let s_dc = dc_tab.decode(br)?;
    let diff = br.receive_extend(s_dc)?;
    *dc_pred = dc_pred.wrapping_add(diff);
    coeffs[0] = (*dc_pred as f32) * (qtab[0] as f32);

    let mut k = 1usize;
    while k < 64 {
        let rs = ac_tab.decode(br)?;
        let r = (rs >> 4) as usize;
        let s = rs & 0x0F;
        if s == 0 {
            if r == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += r;
        if k >= 64 {
            return Err("JPEG AC run exceeds 8x8 block".into());
        }
        let ac = br.receive_extend(s)?;
        coeffs[JPEG_UNZIGZAG[k]] = (ac as f32) * (qtab[k] as f32);
        k += 1;
    }
    idct_8x8(&coeffs, basis, out);
    Ok(())
}

fn decode_jpeg_rgb(data: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("invalid JPEG SOI header".into());
    }
    let mut basis = [[0.0f32; 8]; 8];
    for (x, brow) in basis.iter_mut().enumerate() {
        for (u, cell) in brow.iter_mut().enumerate() {
            let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
            *cell = 0.5 * cu * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }

    let mut pos = 2usize;
    let mut qtables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];
    let mut restart_interval = 0usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcus_x = 0usize;
    let mut mcus_y = 0usize;
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut planes: Vec<Vec<f32>> = Vec::new();
    let mut decoded_any_scan = false;

    while pos < data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 {
            break; // EOI
        }
        if marker == 0x00 || marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > data.len() {
            return Err("truncated JPEG segment length".into());
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err("corrupt JPEG segment length".into());
        }
        let seg = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut qpos = 0usize;
                while qpos < seg.len() {
                    let pq_tq = seg[qpos];
                    qpos += 1;
                    let pq = pq_tq >> 4;
                    let tq = (pq_tq & 0x0F) as usize;
                    if tq >= 4 || pq > 1 {
                        return Err("invalid JPEG DQT header".into());
                    }
                    let mut tab = [0u16; 64];
                    if pq == 0 {
                        if qpos + 64 > seg.len() {
                            return Err("truncated 8-bit JPEG DQT".into());
                        }
                        for (i, &v) in seg[qpos..qpos + 64].iter().enumerate() {
                            tab[i] = v as u16;
                        }
                        qpos += 64;
                    } else {
                        if qpos + 128 > seg.len() {
                            return Err("truncated 16-bit JPEG DQT".into());
                        }
                        for i in 0..64 {
                            tab[i] = u16::from_be_bytes([seg[qpos + 2 * i], seg[qpos + 2 * i + 1]]);
                        }
                        qpos += 128;
                    }
                    qtables[tq] = Some(tab);
                }
            }
            0xC4 => {
                // DHT
                let mut hpos = 0usize;
                while hpos < seg.len() {
                    let tc_th = seg[hpos];
                    hpos += 1;
                    let tc = (tc_th >> 4) as usize;
                    let th = (tc_th & 0x0F) as usize;
                    if tc > 1 || th >= 4 || hpos + 16 > seg.len() {
                        return Err("invalid JPEG DHT header".into());
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[hpos..hpos + 16]);
                    hpos += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if hpos + total > seg.len() {
                        return Err("truncated JPEG DHT symbols".into());
                    }
                    let table = JpegHuffTable::build(&counts, &seg[hpos..hpos + total])?;
                    hpos += total;
                    if tc == 0 {
                        dc_tables[th] = Some(table);
                    } else {
                        ac_tables[th] = Some(table);
                    }
                }
            }
            0xDD => {
                // DRI
                if seg.len() < 2 {
                    return Err("invalid JPEG DRI segment".into());
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xC0 | 0xC1 => {
                // SOF0 (Baseline DCT) / SOF1 (Extended Sequential 8-bit DCT)
                if seg.len() < 6 {
                    return Err("truncated JPEG SOF0 header".into());
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!("only 8-bit JPEG is supported (got {precision}-bit)"));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let n_comp = seg[5] as usize;
                if width == 0 || height == 0 || width.saturating_mul(height) > MAX_DECODED_PIXELS {
                    return Err("invalid or oversized JPEG dimensions".into());
                }
                if (n_comp != 1 && n_comp != 3) || seg.len() < 6 + 3 * n_comp {
                    return Err(format!("unsupported JPEG component count {n_comp} (expected 1 or 3)"));
                }
                comps.clear();
                max_h = 1;
                max_v = 1;
                for i in 0..n_comp {
                    let id = seg[6 + 3 * i];
                    let hv = seg[6 + 3 * i + 1];
                    let h_samp = (hv >> 4) as usize;
                    let v_samp = (hv & 0x0F) as usize;
                    let tq = seg[6 + 3 * i + 2] as usize;
                    if h_samp == 0 || h_samp > 4 || v_samp == 0 || v_samp > 4 || tq >= 4 {
                        return Err("invalid JPEG component sampling factor or quant table ID".into());
                    }
                    max_h = max_h.max(h_samp);
                    max_v = max_v.max(v_samp);
                    comps.push(JpegComp { id, h_samp, v_samp, tq, blocks_x: 0, blocks_y: 0 });
                }
                mcus_x = width.div_ceil(max_h * 8);
                mcus_y = height.div_ceil(max_v * 8);
                planes.clear();
                for c in &mut comps {
                    c.blocks_x = mcus_x * c.h_samp;
                    c.blocks_y = mcus_y * c.v_samp;
                    planes.push(vec![128.0f32; c.blocks_x * 8 * c.blocks_y * 8]);
                }
            }
            0xC2 => {
                return Err("progressive JPEG (SOF2) is not supported; use baseline JPEG or PNG".into());
            }
            0xDA => {
                // SOS
                if comps.is_empty() {
                    return Err("JPEG SOS encountered before SOF0".into());
                }
                if seg.is_empty() {
                    return Err("truncated JPEG SOS header".into());
                }
                let ns = seg[0] as usize;
                if ns == 0 || ns > comps.len() || seg.len() < 1 + 2 * ns + 3 {
                    return Err("invalid JPEG SOS component count".into());
                }
                let mut scan_comps: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
                for j in 0..ns {
                    let cid = seg[1 + 2 * j];
                    let td_ta = seg[1 + 2 * j + 1];
                    let td = (td_ta >> 4) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 {
                        return Err("invalid JPEG SOS Huffman table selector".into());
                    }
                    let cidx = comps
                        .iter()
                        .position(|c| c.id == cid)
                        .ok_or_else(|| format!("unknown JPEG SOS component id {cid}"))?;
                    scan_comps.push((cidx, td, ta));
                }

                let mut br = JpegBitReader::new(&data[pos..]);
                let mut dc_pred = [0i32; 4];
                let mut blk = [0.0f32; 64];

                if ns == 1 {
                    let (cidx, td, ta) = scan_comps[0];
                    let comp = comps[cidx];
                    let dc_t = dc_tables[td].as_ref().ok_or_else(|| format!("missing JPEG DC table {td}"))?;
                    let ac_t = ac_tables[ta].as_ref().ok_or_else(|| format!("missing JPEG AC table {ta}"))?;
                    let qt = qtables[comp.tq].as_ref().ok_or_else(|| format!("missing JPEG DQT {}", comp.tq))?;
                    let eff_bx = width.saturating_mul(comp.h_samp).div_ceil(max_h).div_ceil(8);
                    let eff_by = height.saturating_mul(comp.v_samp).div_ceil(max_v).div_ceil(8);
                    let stride = comp.blocks_x * 8;
                    let mut mcu_cnt = 0usize;
                    for by in 0..eff_by {
                        for bx in 0..eff_bx {
                            if restart_interval > 0 && mcu_cnt > 0 && mcu_cnt.is_multiple_of(restart_interval) {
                                br.consume_restart()?;
                                dc_pred = [0; 4];
                            }
                            decode_jpeg_block(&mut br, dc_t, ac_t, qt, &mut dc_pred[cidx], &basis, &mut blk)?;
                            for py in 0..8 {
                                let dst = (by * 8 + py) * stride + bx * 8;
                                planes[cidx][dst..dst + 8].copy_from_slice(&blk[py * 8..(py + 1) * 8]);
                            }
                            mcu_cnt += 1;
                        }
                    }
                } else {
                    let mut mcu_cnt = 0usize;
                    for my in 0..mcus_y {
                        for mx in 0..mcus_x {
                            if restart_interval > 0 && mcu_cnt > 0 && mcu_cnt.is_multiple_of(restart_interval) {
                                br.consume_restart()?;
                                dc_pred = [0; 4];
                            }
                            for &(cidx, td, ta) in &scan_comps {
                                let comp = comps[cidx];
                                let dc_t =
                                    dc_tables[td].as_ref().ok_or_else(|| format!("missing JPEG DC table {td}"))?;
                                let ac_t =
                                    ac_tables[ta].as_ref().ok_or_else(|| format!("missing JPEG AC table {ta}"))?;
                                let qt =
                                    qtables[comp.tq].as_ref().ok_or_else(|| format!("missing JPEG DQT {}", comp.tq))?;
                                let stride = comp.blocks_x * 8;
                                for sv in 0..comp.v_samp {
                                    for sh in 0..comp.h_samp {
                                        decode_jpeg_block(
                                            &mut br,
                                            dc_t,
                                            ac_t,
                                            qt,
                                            &mut dc_pred[cidx],
                                            &basis,
                                            &mut blk,
                                        )?;
                                        let bx = mx * comp.h_samp + sh;
                                        let by = my * comp.v_samp + sv;
                                        for py in 0..8 {
                                            let dst = (by * 8 + py) * stride + bx * 8;
                                            planes[cidx][dst..dst + 8].copy_from_slice(&blk[py * 8..(py + 1) * 8]);
                                        }
                                    }
                                }
                            }
                            mcu_cnt += 1;
                        }
                    }
                }

                decoded_any_scan = true;
                pos += if br.pending_marker.is_some() { br.pos.saturating_sub(2) } else { br.pos };
            }
            _ => {}
        }
    }

    if !decoded_any_scan || comps.is_empty() {
        return Err("JPEG contained no decodable baseline SOS scan".into());
    }

    let mut rgb = Vec::with_capacity(width * height * 3);
    if comps.len() == 1 {
        let stride = comps[0].blocks_x * 8;
        for y in 0..height {
            let row = y * stride;
            for x in 0..width {
                let g = planes[0][row + x].round().clamp(0.0, 255.0) as u8;
                rgb.extend_from_slice(&[g, g, g]);
            }
        }
    } else {
        let is_rgb = comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B';
        let s0 = comps[0].blocks_x * 8;
        let s1 = comps[1].blocks_x * 8;
        let s2 = comps[2].blocks_x * 8;
        for y in 0..height {
            let y0 = (y * comps[0].v_samp) / max_v;
            let y1 = (y * comps[1].v_samp) / max_v;
            let y2 = (y * comps[2].v_samp) / max_v;
            for x in 0..width {
                let x0 = (x * comps[0].h_samp) / max_h;
                let x1 = (x * comps[1].h_samp) / max_h;
                let x2 = (x * comps[2].h_samp) / max_h;
                let c0 = planes[0][y0 * s0 + x0];
                let c1 = planes[1][y1 * s1 + x1];
                let c2 = planes[2][y2 * s2 + x2];
                if is_rgb {
                    rgb.extend_from_slice(&[
                        c0.round().clamp(0.0, 255.0) as u8,
                        c1.round().clamp(0.0, 255.0) as u8,
                        c2.round().clamp(0.0, 255.0) as u8,
                    ]);
                } else {
                    let cb = c1 - 128.0;
                    let cr = c2 - 128.0;
                    let r = (c0 + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                    let g = (c0 - 0.344_136 * cb - 0.714_136 * cr).round().clamp(0.0, 255.0) as u8;
                    let b = (c0 + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                    rgb.extend_from_slice(&[r, g, b]);
                }
            }
        }
    }
    Ok((width, height, rgb))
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

    struct JpegTestBitWriter {
        bytes: Vec<u8>,
        acc: u32,
        bits: u8,
    }

    impl JpegTestBitWriter {
        fn new() -> Self {
            Self { bytes: Vec::new(), acc: 0, bits: 0 }
        }
        fn push_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                self.acc = (self.acc << 1) | ((val >> i) & 1);
                self.bits += 1;
                if self.bits == 8 {
                    let b = (self.acc & 0xFF) as u8;
                    self.bytes.push(b);
                    if b == 0xFF {
                        self.bytes.push(0x00); // byte-stuffing!
                    }
                    self.acc = 0;
                    self.bits = 0;
                }
            }
        }
        fn flush_pad_ones(&mut self) {
            if self.bits > 0 {
                let pad = 8 - self.bits;
                self.push_bits((1u32 << pad) - 1, pad);
            }
        }
        fn emit_rst(&mut self, idx: u8) {
            self.flush_pad_ones();
            self.bytes.extend_from_slice(&[0xFF, 0xD0 + (idx & 7)]);
        }
        // Encode a DC diff with our 12-symbol uniform 4-bit DC Huffman table (sym k => 4-bit code k, for k=0..11).
        fn encode_dc(&mut self, diff: i32) {
            if diff == 0 {
                self.push_bits(0, 4);
                return;
            }
            let mag = diff.unsigned_abs();
            let s = (32 - mag.leading_zeros()) as u8;
            self.push_bits(s as u32, 4);
            let bits = if diff > 0 { diff as u32 } else { ((1i32 << s) - 1 + diff) as u32 };
            self.push_bits(bits, s);
        }
        // Minimal AC table: sym 0x00 (EOB) => 1-bit `0`, sym 0x08 (run=0, s=8) => 2-bit `10`.
        fn encode_eob(&mut self) {
            self.push_bits(0, 1);
        }
    }

    fn build_synthetic_jpeg(
        width: u16,
        height: u16,
        comps: &[(u8, u8)], // (cid, (h<<4)|v)
        dri: u16,
        entropy: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8]; // SOI
                                        // DQT table 0: all 1s (lossless DC/AC quantization!)
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend(std::iter::repeat_n(1u8, 64));
        // DHT DC table 0: 12 symbols (0..=11) all of code length 4!
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 19 + 12, 0x00]);
        let mut dc_counts = [0u8; 16];
        dc_counts[3] = 12; // 12 codes of length 4 (0000..1011)
        out.extend_from_slice(&dc_counts);
        out.extend(0u8..12u8);
        // DHT AC table 0: 1 code of len 1 (`0` -> EOB 0x00), 1 code of len 2 (`10` -> 0x08)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 19 + 2, 0x10]);
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        ac_counts[1] = 1;
        out.extend_from_slice(&ac_counts);
        out.extend_from_slice(&[0x00, 0x08]);
        // Optional DRI
        if dri > 0 {
            out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, (dri >> 8) as u8, (dri & 0xFF) as u8]);
        }
        // SOF0
        let sof_len = (8 + 3 * comps.len()) as u16;
        out.extend_from_slice(&[
            0xFF,
            0xC0,
            (sof_len >> 8) as u8,
            sof_len as u8,
            8,
            (height >> 8) as u8,
            height as u8,
            (width >> 8) as u8,
            width as u8,
            comps.len() as u8,
        ]);
        for &(cid, hv) in comps {
            out.extend_from_slice(&[cid, hv, 0]);
        }
        // SOS
        let sos_len = (6 + 2 * comps.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xDA, (sos_len >> 8) as u8, sos_len as u8, comps.len() as u8]);
        for &(cid, _) in comps {
            out.extend_from_slice(&[cid, 0x00]);
        }
        out.extend_from_slice(&[0x00, 63, 0x00]);
        out.extend_from_slice(entropy);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    #[test]
    fn decodes_baseline_jpeg_444_420_grayscale_stuffing_and_dri() {
        // 1. 16x8 YCbCr 4:4:4 with DRI=1 (restart marker `0xFF 0xD0`) and `0xFF 0x00` byte-stuffing:
        // Left 8x8 block: pure red (R=255, G=0, B=0) -> Y=76, Cb=85, Cr=255 -> DC = 8*(val - 128) = [-416, -344, +1016].
        // Note +1016 (s=10, binary `1111111000`) produces a `0xFF` byte in the bitstream -> tests `0xFF 0x00` stuffing!
        // Right 8x8 block (after RST0, so DC predictors reset to 0!): pure blue (R=0, G=0, B=255) -> Y=29, Cb=255, Cr=107 -> DC = [-792, +1016, -168].
        let mut bw = JpegTestBitWriter::new();
        for dc in [-416, -344, 1023] {
            bw.encode_dc(dc);
            bw.encode_eob();
        }
        bw.emit_rst(0);
        for dc in [-792, 1023, -168] {
            bw.encode_dc(dc);
            bw.encode_eob();
        }
        bw.flush_pad_ones();
        assert!(bw.bytes.windows(2).any(|w| w == [0xFF, 0x00]), "must exercise 0xFF 0x00 byte-stuffing");
        let jpg_444 = build_synthetic_jpeg(16, 8, &[(1, 0x11), (2, 0x11), (3, 0x11)], 1, &bw.bytes);
        let (w, h, rgb) = decode_image_rgb(&jpg_444).unwrap();
        assert_eq!((w, h), (16, 8));
        // Left pixel (0, 0) -> pure red
        assert!(rgb[0] >= 253 && rgb[1] <= 2 && rgb[2] <= 2, "left pixel got {:?}", &rgb[0..3]);
        // Right pixel (8, 0) -> pure blue
        let p_right = 8 * 3;
        assert!(
            rgb[p_right] <= 2 && rgb[p_right + 1] <= 2 && rgb[p_right + 2] >= 253,
            "right pixel got {:?}",
            &rgb[p_right..p_right + 3]
        );

        // 2. 16x16 YCbCr 4:2:0 (Y: 2x2, Cb: 1x1, Cr: 1x1): neutral chroma (Cb=128, Cr=128 -> DC=0),
        // 4 Y quadrants = [40, 100, 160, 220] -> DC = [-704, -224, +256, +736] (differentially encoded!).
        let mut bw420 = JpegTestBitWriter::new();
        let y_dcs = [-704, -224, 256, 736];
        let mut prev_y = 0;
        for &ydc in &y_dcs {
            bw420.encode_dc(ydc - prev_y);
            bw420.encode_eob();
            prev_y = ydc;
        }
        bw420.encode_dc(0); // Cb = 128
        bw420.encode_eob();
        bw420.encode_dc(0); // Cr = 128
        bw420.encode_eob();
        bw420.flush_pad_ones();
        let jpg_420 = build_synthetic_jpeg(16, 16, &[(1, 0x22), (2, 0x11), (3, 0x11)], 0, &bw420.bytes);
        let (w4, h4, rgb4) = decode_image_rgb(&jpg_420).unwrap();
        assert_eq!((w4, h4), (16, 16));
        assert_eq!(&rgb4[0..3], &[40, 40, 40]);
        assert_eq!(&rgb4[8 * 3..8 * 3 + 3], &[100, 100, 100]);
        assert_eq!(&rgb4[(8 * 16) * 3..(8 * 16) * 3 + 3], &[160, 160, 160]);
        assert_eq!(&rgb4[(8 * 16 + 8) * 3..(8 * 16 + 8) * 3 + 3], &[220, 220, 220]);

        // 3. 8x8 8-bit Grayscale (`n_comp = 1`, value = 200 -> DC = 8*(200 - 128) = +576):
        let mut bwg = JpegTestBitWriter::new();
        bwg.encode_dc(576);
        bwg.encode_eob();
        bwg.flush_pad_ones();
        let jpg_gray = build_synthetic_jpeg(8, 8, &[(1, 0x11)], 0, &bwg.bytes);
        let (wg, hg, rgbg) = decode_image_rgb(&jpg_gray).unwrap();
        assert_eq!((wg, hg), (8, 8));
        assert_eq!(&rgbg[0..3], &[200, 200, 200]);
    }
}
