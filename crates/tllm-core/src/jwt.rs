//! Pure-Rust HS256 JWT authentication and owner-only Desktop session metadata.
//!
//! Designed for mutually authenticated local `TueriDev <-> TueriLLM` Desktop Mode
//! communications (covering both `/v1/*` inference and `/mcp` administration) without
//! external crypto crates beyond `sha2` (already in `tllm-core`).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{ct_eq, home_dir};

/// Expected JWT `aud` claim for TueriLLM servers.
pub const JWT_AUDIENCE: &str = "tuerillm";
/// Accepted JWT `iss` claims for local Desktop Mode sessions.
pub const DEFAULT_ALLOWED_ISSUERS: &[&str] = &["tueridev", "tuerillm-tui", "tuerillm"];
/// Allowed clock skew (seconds) when checking `exp` and `nbf`.
const CLOCK_SKEW_SECS: u64 = 5;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JwtClaims {
    pub iss: String,
    pub aud: String,
    pub sub: String,
    /// `"inference"` (for `/v1/*`) or `"admin"` (for `/v1/*`, `/mcp`, `/v1/tuerillm/shutdown`).
    pub role: String,
    pub iat: u64,
    pub exp: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nbf: Option<u64>,
}

impl JwtClaims {
    pub fn new(iss: impl Into<String>, sub: impl Into<String>, role: impl Into<String>, ttl_secs: u64) -> Self {
        let now = unix_now_secs();
        Self {
            iss: iss.into(),
            aud: JWT_AUDIENCE.into(),
            sub: sub.into(),
            role: role.into(),
            iat: now,
            exp: now.saturating_add(ttl_secs.max(1)),
            nbf: None,
        }
    }
}

pub fn unix_now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// RFC 2104 HMAC-SHA256 using `sha2::Sha256`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut k = [0u8; BLOCK];
    if key.len() > BLOCK {
        let digest = Sha256::digest(key);
        k[..32].copy_from_slice(&digest);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

const B64URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub fn b64url_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64URL[((n >> 18) & 63) as usize] as char);
        out.push(B64URL[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64URL[((n >> 6) & 63) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(B64URL[(n & 63) as usize] as char);
        }
    }
    out
}

pub fn b64url_decode(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 == 1 {
        return None;
    }
    let mut vals = Vec::with_capacity(bytes.len());
    for &b in bytes {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return None,
        };
        vals.push(v);
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    for chunk in vals.chunks(4) {
        let n0 = (chunk[0] as u32) << 18;
        let n1 = (chunk[1] as u32) << 12;
        out.push(((n0 | n1) >> 16) as u8);
        if chunk.len() > 2 {
            let n2 = (chunk[2] as u32) << 6;
            out.push((((n0 | n1 | n2) >> 8) & 0xff) as u8);
            if chunk.len() > 3 {
                let n3 = chunk[3] as u32;
                out.push(((n0 | n1 | n2 | n3) & 0xff) as u8);
            }
        }
    }
    Some(out)
}

/// Sign `claims` as a compact HS256 JWT (`header.payload.signature`).
pub fn sign_hs256(secret: &[u8], claims: &JwtClaims) -> Result<String> {
    if secret.is_empty() {
        bail!("JWT secret must not be empty");
    }
    let header_b64 = b64url_encode(br#"{"alg":"HS256","typ":"JWT"}"#);
    let payload_json = serde_json::to_vec(claims)?;
    let payload_b64 = b64url_encode(&payload_json);
    let signing_input = format!("{header_b64}.{payload_b64}");
    let sig = hmac_sha256(secret, signing_input.as_bytes());
    let sig_b64 = b64url_encode(&sig);
    Ok(format!("{signing_input}.{sig_b64}"))
}

/// Verify an HS256 JWT in constant time and validate `alg`, `aud`, `iss`, `exp`, `nbf`, and `role`.
pub fn verify_hs256(secret: &[u8], token: &str, expected_aud: &str, allowed_issuers: &[&str]) -> Option<JwtClaims> {
    verify_hs256_at(secret, token, expected_aud, allowed_issuers, unix_now_secs())
}

pub fn verify_hs256_at(
    secret: &[u8],
    token: &str,
    expected_aud: &str,
    allowed_issuers: &[&str],
    now: u64,
) -> Option<JwtClaims> {
    if secret.is_empty() {
        return None;
    }
    let mut parts = token.trim().split('.');
    let header_b64 = parts.next()?;
    let payload_b64 = parts.next()?;
    let sig_b64 = parts.next()?;
    if parts.next().is_some() {
        return None;
    }

    let presented_sig = b64url_decode(sig_b64)?;
    if presented_sig.len() != 32 {
        return None;
    }
    let signing_input = format!("{header_b64}.{payload_b64}");
    let expected_sig = hmac_sha256(secret, signing_input.as_bytes());
    if !ct_eq(&expected_sig, &presented_sig) {
        return None;
    }

    let header_bytes = b64url_decode(header_b64)?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes).ok()?;
    if header.get("alg").and_then(|v| v.as_str()) != Some("HS256") {
        return None;
    }

    let payload_bytes = b64url_decode(payload_b64)?;
    let claims: JwtClaims = serde_json::from_slice(&payload_bytes).ok()?;
    if claims.aud != expected_aud {
        return None;
    }
    if !allowed_issuers.is_empty() && !allowed_issuers.iter().any(|&iss| iss == claims.iss) {
        return None;
    }
    if !matches!(claims.role.as_str(), "inference" | "admin") {
        return None;
    }
    if claims.exp.saturating_add(CLOCK_SKEW_SECS) < now {
        return None;
    }
    if let Some(nbf) = claims.nbf {
        if nbf > now.saturating_add(CLOCK_SKEW_SECS) {
            return None;
        }
    }
    Some(claims)
}

/// Resolve `server.jwt_secret` (literal secret or `file:/path/to/0600-keyfile`).
pub fn resolve_jwt_secret(spec: &str) -> Result<Option<(Vec<u8>, Option<PathBuf>)>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if let Some(path_str) = trimmed.strip_prefix("file:") {
        let path = PathBuf::from(path_str.trim());
        let raw =
            std::fs::read_to_string(&path).with_context(|| format!("reading JWT secret file {}", path.display()))?;
        let key = raw.trim().as_bytes().to_vec();
        if key.is_empty() {
            bail!("JWT secret file {} is empty", path.display());
        }
        return Ok(Some((key, Some(path))));
    }
    Ok(Some((trimmed.as_bytes().to_vec(), None)))
}

/// Owner-only runtime metadata written by Desktop Mode so the local TUI can seamlessly
/// connect to a TueriDev-managed secure TueriLLM instance without exposing it to other users.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DesktopSession {
    pub url: String,
    pub host: String,
    pub port: u16,
    pub tls: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls_cert: Option<String>,
    pub pid: u32,
    pub mode: String,
    pub auth: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jwt_secret_file: Option<String>,
    #[serde(default)]
    pub models: Vec<String>,
}

pub fn default_desktop_session_path() -> PathBuf {
    home_dir().join(".tuerillm").join("desktop-session.json")
}

/// Atomically write a `DesktopSession` JSON file with owner-only `0600` permissions on Unix.
pub fn write_session_0600(path: &Path, session: &DesktopSession) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let body = serde_json::to_vec_pretty(session)?;
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .with_context(|| format!("creating {}", tmp.display()))?;
        f.write_all(&body)?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&tmp, &body).with_context(|| format!("writing {}", tmp.display()))?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

/// Read a session file if present and return it (callers should verify liveness via `/healthz`).
pub fn read_session(path: &Path) -> Option<DesktopSession> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Remove `path` only if it still records `pid == expected_pid`.
pub fn remove_session_if_owned(path: &Path, expected_pid: u32) {
    if read_session(path).is_some_and(|s| s.pid == expected_pid) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hs256_sign_verify_and_rejects_bad_tokens() {
        let secret = b"0123456789abcdef0123456789abcdef";
        let claims = JwtClaims {
            iss: "tueridev".into(),
            aud: JWT_AUDIENCE.into(),
            sub: "tueridev-local".into(),
            role: "admin".into(),
            iat: 1_700_000_000,
            exp: 1_700_000_060,
            nbf: None,
        };
        let tok = sign_hs256(secret, &claims).unwrap();
        let verified =
            verify_hs256_at(secret, &tok, JWT_AUDIENCE, DEFAULT_ALLOWED_ISSUERS, 1_700_000_010).expect("valid");
        assert_eq!(verified, claims);

        // Wrong secret
        assert!(verify_hs256_at(b"wrong-secret", &tok, JWT_AUDIENCE, DEFAULT_ALLOWED_ISSUERS, 1_700_000_010).is_none());
        // Expired (past skew)
        assert!(verify_hs256_at(secret, &tok, JWT_AUDIENCE, DEFAULT_ALLOWED_ISSUERS, 1_700_000_070).is_none());
        // Wrong audience
        assert!(verify_hs256_at(secret, &tok, "other-aud", DEFAULT_ALLOWED_ISSUERS, 1_700_000_010).is_none());
        // Disallowed issuer
        let bad_iss = JwtClaims { iss: "rogue".into(), ..claims.clone() };
        let bad_tok = sign_hs256(secret, &bad_iss).unwrap();
        assert!(verify_hs256_at(secret, &bad_tok, JWT_AUDIENCE, DEFAULT_ALLOWED_ISSUERS, 1_700_000_010).is_none());
        // Tampered payload
        let parts: Vec<&str> = tok.split('.').collect();
        let tampered = format!("{}.{}.{}", parts[0], b64url_encode(b"{}"), parts[2]);
        assert!(verify_hs256_at(secret, &tampered, JWT_AUDIENCE, DEFAULT_ALLOWED_ISSUERS, 1_700_000_010).is_none());
    }

    #[test]
    fn resolve_jwt_secret_supports_file_and_session_roundtrip() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-jwt-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let key_file = dir.join("session.key");
        std::fs::write(&key_file, "  super-secret-256bit-key \n").unwrap();
        let (bytes, p) = resolve_jwt_secret(&format!("file:{}", key_file.display())).unwrap().unwrap();
        assert_eq!(bytes, b"super-secret-256bit-key");
        assert_eq!(p.as_deref(), Some(key_file.as_path()));

        let sess_path = dir.join("desktop-session.json");
        let sess = DesktopSession {
            url: "https://127.0.0.1:41234".into(),
            host: "127.0.0.1".into(),
            port: 41234,
            tls: true,
            tls_cert: Some("/tmp/cert.pem".into()),
            pid: 4242,
            mode: "desktop".into(),
            auth: "jwt".into(),
            jwt_secret_file: Some(key_file.display().to_string()),
            models: vec!["qwen4-35b-a3b".into()],
        };
        write_session_0600(&sess_path, &sess).unwrap();
        assert_eq!(read_session(&sess_path).as_ref(), Some(&sess));
        remove_session_if_owned(&sess_path, 9999);
        assert!(sess_path.exists());
        remove_session_if_owned(&sess_path, 4242);
        assert!(!sess_path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
