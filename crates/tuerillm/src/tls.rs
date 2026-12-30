//! HTTPS helpers shared by `serve --tls-self-signed`, the TUI's Security menu, and the client
//! commands (`top`, `ps`, `bench`, TUI chat).
//!
//! Clients always verify certificates. They trust the system roots, an explicit `--cacert`, and
//! this config's own `server.tls_cert` (so talking to your own self-signed server is verified,
//! not blindly accepted). `--insecure` is the explicit, opt-in escape hatch.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use tllm_core::config::Config;

/// Client-side TLS options, flattened into every command that talks to a server.
#[derive(Args, Clone, Debug, Default)]
pub struct ClientTls {
    /// Extra CA / server certificate (PEM) to trust for HTTPS, e.g. a self-signed server's cert.pem
    #[arg(long, env = "TLLM_CACERT", value_name = "PEM")]
    pub cacert: Option<String>,
    /// Skip HTTPS certificate verification (only on a network you trust; prefer --cacert)
    #[arg(long, short = 'k')]
    pub insecure: bool,
}

impl ClientTls {
    /// A `reqwest` client that verifies HTTPS against the system roots, `--cacert`, and the
    /// config's own `server.tls_cert`.
    pub fn client(&self, c: &Config) -> Result<reqwest::Client> {
        self.builder(c)?.build().context("building HTTP client")
    }

    pub fn builder(&self, c: &Config) -> Result<reqwest::ClientBuilder> {
        let mut b = reqwest::Client::builder();
        if self.insecure {
            b = b.danger_accept_invalid_certs(true);
        }
        if let Some(path) = self.cacert.as_deref().filter(|p| !p.is_empty()) {
            for cert in read_pem_bundle(Path::new(path))? {
                b = b.add_root_certificate(cert);
            }
        }
        // The config's own server certificate: lets local clients verify a self-signed server.
        // Best effort: a client machine's config may name a cert file that lives elsewhere.
        if !c.server.tls_cert.is_empty() {
            match read_pem_bundle(Path::new(&c.server.tls_cert)) {
                Ok(certs) => {
                    for cert in certs {
                        b = b.add_root_certificate(cert);
                    }
                }
                Err(e) => tracing::debug!("not trusting server.tls_cert for client calls: {e:#}"),
            }
        }
        Ok(b)
    }
}

fn read_pem_bundle(path: &Path) -> Result<Vec<reqwest::Certificate>> {
    let pem = std::fs::read(path).with_context(|| format!("reading certificate {}", path.display()))?;
    let certs = reqwest::Certificate::from_pem_bundle(&pem)
        .with_context(|| format!("parsing PEM certificates in {}", path.display()))?;
    if certs.is_empty() {
        bail!("no PEM certificates found in {}", path.display());
    }
    Ok(certs)
}

/// `http` or `https` for this config's listener.
pub fn scheme(c: &Config) -> &'static str {
    if !c.server.tls_cert.is_empty() && !c.server.tls_key.is_empty() {
        "https"
    } else {
        "http"
    }
}

/// Where a generated self-signed pair lives: `<config dir>/tls/{cert,key}.pem`.
pub fn self_signed_paths(cfg_path: &Path) -> (PathBuf, PathBuf) {
    let dir = cfg_path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from(".")).join("tls");
    (dir.join("cert.pem"), dir.join("key.pem"))
}

/// Names a self-signed cert should cover: localhost, loopback IPs, this host's name, and the
/// configured bind host when it is a concrete address.
pub fn default_san_hosts(c: &Config) -> Vec<String> {
    let mut v: Vec<String> = vec!["localhost".into(), "127.0.0.1".into(), "::1".into()];
    let host_name = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .map(|h| h.trim().to_string())
        .unwrap_or_default();
    let bind = c.server.host.trim().to_string();
    for h in [host_name, bind] {
        if !h.is_empty() && h != "0.0.0.0" && h != "::" && !v.contains(&h) {
            v.push(h);
        }
    }
    v
}

/// Generate a self-signed certificate + private key for `hosts` (DNS names or IP addresses).
/// The key is written owner-only (0600 on Unix).
pub fn generate_self_signed(cert_path: &Path, key_path: &Path, hosts: &[String]) -> Result<()> {
    if hosts.is_empty() {
        bail!("a self-signed certificate needs at least one host name or IP");
    }
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(hosts.to_vec()).context("generating self-signed certificate")?;
    for p in [cert_path, key_path] {
        if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
    }
    write_file(key_path, key_pair.serialize_pem().as_bytes(), 0o600)?;
    write_file(cert_path, cert.pem().as_bytes(), 0o644)?;
    Ok(())
}

fn write_file(path: &Path, data: &[u8], mode: u32) -> Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;
    let mut f = opts.open(path).with_context(|| format!("writing {}", path.display()))?;
    f.write_all(data).with_context(|| format!("writing {}", path.display()))?;
    #[cfg(unix)]
    {
        // `mode` only applies on create; tighten an existing file too.
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

/// Validate that `cert` / `key` load as a rustls server identity (same loader the server uses).
pub fn validate_server_files(cert: &str, key: &str) -> Result<()> {
    tllm_server::validate_tls_files(cert, key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_signed_pair_loads_as_server_identity_and_client_root() {
        // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
        let dir = std::env::temp_dir().join(format!("tllm-tls-test-{}", uuid::Uuid::new_v4().simple()));
        let (cert, key) = self_signed_paths(&dir.join("config.toml"));
        generate_self_signed(&cert, &key, &["localhost".into(), "127.0.0.1".into()]).unwrap();
        validate_server_files(cert.to_str().unwrap(), key.to_str().unwrap()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
        }
        let mut c = Config::default();
        c.server.tls_cert = cert.to_string_lossy().into_owned();
        c.server.tls_key = key.to_string_lossy().into_owned();
        assert_eq!(scheme(&c), "https");
        ClientTls::default().client(&c).unwrap();
        ClientTls { cacert: Some(c.server.tls_cert.clone()), insecure: false }.client(&c).unwrap();
        assert!(ClientTls { cacert: Some(dir.join("missing.pem").to_string_lossy().into()), insecure: false }
            .client(&c)
            .is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
