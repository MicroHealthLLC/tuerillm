//! Resumable, verified, retrying file downloads.

use crate::{Hub, HubError, Progress, RemoteFile, Result};
use futures_util::StreamExt;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncSeekExt, AsyncWriteExt, BufWriter};

pub(crate) const MAX_ATTEMPTS: u32 = 5;

pub(crate) fn backoff(attempt: u32) -> Duration {
    Duration::from_millis(500u64 << attempt.min(6))
}

/// Join a repo-relative path onto `base`, rejecting traversal.
pub(crate) fn safe_join(base: &Path, rel: &str) -> Result<PathBuf> {
    let mut out = base.to_path_buf();
    for comp in rel.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." || comp.contains('\\') {
            return Err(HubError::InvalidPath(rel.to_string()));
        }
        out.push(comp);
    }
    Ok(out)
}

pub(crate) fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Percent-encode a single URL path segment.
pub(crate) fn encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

async fn hash_file(path: PathBuf) -> Result<(Sha256, u64)> {
    tokio::task::spawn_blocking(move || -> std::io::Result<(Sha256, u64)> {
        use std::io::Read;
        let mut f = std::fs::File::open(&path)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0u64;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            total += n as u64;
        }
        Ok((h, total))
    })
    .await
    .map_err(|e| HubError::Io(std::io::Error::other(e)))?
    .map_err(HubError::from)
}

struct PartState {
    hasher: Sha256,
    have: u64,
}

impl PartState {
    fn reset(&mut self) {
        self.hasher = Sha256::new();
        self.have = 0;
    }
}

impl Hub {
    pub(crate) fn file_url(&self, repo: &str, revision: &str, path: &str) -> String {
        let p: Vec<String> = path.split('/').map(encode_segment).collect();
        format!("{}/{}/resolve/{}/{}", self.endpoint(), repo, encode_segment(revision), p.join("/"))
    }

    /// Download one file into `dir/<path>`; returns the final path.
    pub(crate) async fn fetch_file(
        &self,
        repo: &str,
        revision: &str,
        f: &RemoteFile,
        dir: &Path,
        progress: &(dyn Fn(Progress) + Send + Sync),
    ) -> Result<PathBuf> {
        let dest = safe_join(dir, &f.path)?;
        if let Some(p) = dest.parent() {
            tokio::fs::create_dir_all(p).await?;
        }
        let sidecar = with_suffix(&dest, ".sha256");
        let expected_sha = f.sha256.as_ref().map(|s| s.to_ascii_lowercase());

        if let Ok(meta) = tokio::fs::metadata(&dest).await {
            if meta.is_file() && meta.len() == f.size {
                let recorded = tokio::fs::read_to_string(&sidecar).await.ok().map(|s| s.trim().to_ascii_lowercase());
                let ok = match (&recorded, &expected_sha) {
                    (Some(r), Some(e)) => r == e,
                    _ => true,
                };
                if ok {
                    tracing::debug!(file = %f.path, "already present; skipping");
                    progress(Progress { file: f.path.clone(), downloaded: f.size, total: f.size });
                    return Ok(dest);
                }
                tracing::warn!(file = %f.path, "recorded sha256 differs from remote; re-downloading");
            }
        }

        let part = with_suffix(&dest, ".part");
        let url = self.file_url(repo, revision, &f.path);
        let mut st = PartState { hasher: Sha256::new(), have: 0 };
        let mut attempt = 0u32;
        loop {
            match self.attempt(&url, &part, f, &mut st, progress).await {
                Ok(()) => break,
                Err(e) if e.is_transient() && attempt + 1 < MAX_ATTEMPTS => {
                    attempt += 1;
                    tracing::warn!(file = %f.path, attempt, error = %e, "transient download error; retrying");
                    tokio::time::sleep(backoff(attempt)).await;
                }
                Err(e) => return Err(e),
            }
        }

        if st.have != f.size {
            let _ = tokio::fs::remove_file(&part).await;
            return Err(HubError::Size { file: f.path.clone(), expected: f.size, actual: st.have });
        }
        let actual = hex::encode(st.hasher.finalize());
        if let Some(e) = expected_sha {
            if e != actual {
                let _ = tokio::fs::remove_file(&part).await;
                return Err(HubError::Checksum { file: f.path.clone(), expected: e, actual });
            }
        }
        tokio::fs::rename(&part, &dest).await?;
        tokio::fs::write(&sidecar, format!("{actual}\n")).await?;
        tracing::info!(file = %f.path, bytes = f.size, "downloaded and verified");
        Ok(dest)
    }

    async fn attempt(
        &self,
        url: &str,
        part: &Path,
        f: &RemoteFile,
        st: &mut PartState,
        progress: &(dyn Fn(Progress) + Send + Sync),
    ) -> Result<()> {
        // Re-sync in-memory hash state with what is actually on disk.
        match tokio::fs::metadata(part).await {
            Ok(m) if m.len() == st.have => {}
            Ok(m) if m.len() <= f.size => {
                let (h, n) = hash_file(part.to_path_buf()).await?;
                st.hasher = h;
                st.have = n;
                tracing::info!(file = %f.path, offset = n, "resuming partial download");
            }
            Ok(_) => {
                tokio::fs::remove_file(part).await?;
                st.reset();
            }
            Err(_) => st.reset(),
        }
        if st.have == f.size {
            if st.have == 0 {
                tokio::fs::File::create(part).await?;
            }
            return Ok(());
        }

        let mut req = self.authed(self.client.get(url));
        if st.have > 0 {
            req = req.header(RANGE, format!("bytes={}-", st.have));
        }
        let resp = req.send().await.map_err(HubError::from_reqwest)?;
        let status = resp.status();
        let file = if status == StatusCode::PARTIAL_CONTENT && st.have > 0 {
            if let Some(cr) = resp.headers().get(CONTENT_RANGE).and_then(|v| v.to_str().ok()) {
                let start = cr
                    .strip_prefix("bytes ")
                    .and_then(|s| s.split('-').next())
                    .and_then(|s| s.trim().parse::<u64>().ok());
                if start != Some(st.have) {
                    let _ = tokio::fs::remove_file(part).await;
                    st.reset();
                    return Err(HubError::Http {
                        msg: format!("unexpected Content-Range `{cr}`; restarting"),
                        transient: true,
                    });
                }
            }
            let mut fh = tokio::fs::OpenOptions::new().write(true).open(part).await?;
            fh.set_len(st.have).await?;
            fh.seek(SeekFrom::Start(st.have)).await?;
            fh
        } else if status.is_success() {
            // Server ignored the Range (or fresh start): begin from zero.
            st.reset();
            tokio::fs::File::create(part).await?
        } else if status == StatusCode::RANGE_NOT_SATISFIABLE {
            let _ = tokio::fs::remove_file(part).await;
            st.reset();
            return Err(HubError::Http { msg: "range not satisfiable; restarting download".into(), transient: true });
        } else {
            return Err(HubError::status(status.as_u16(), url));
        };

        let mut w = BufWriter::with_capacity(1 << 20, file);
        let mut stream = resp.bytes_stream();
        let mut result = Ok(());
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    if st.have + bytes.len() as u64 > f.size {
                        result = Err(HubError::Size {
                            file: f.path.clone(),
                            expected: f.size,
                            actual: st.have + bytes.len() as u64,
                        });
                        break;
                    }
                    w.write_all(&bytes).await?;
                    st.hasher.update(&bytes);
                    st.have += bytes.len() as u64;
                    progress(Progress { file: f.path.clone(), downloaded: st.have, total: f.size });
                }
                Err(e) => {
                    result = Err(HubError::from_reqwest(e));
                    break;
                }
            }
        }
        w.flush().await?;
        let fh = w.into_inner();
        if let Err(e @ HubError::Size { .. }) = result {
            drop(fh);
            let _ = tokio::fs::remove_file(part).await;
            st.reset();
            return Err(e);
        }
        result?;
        fh.sync_all().await?;
        if st.have < f.size {
            return Err(HubError::Http {
                msg: format!("connection closed after {} of {} bytes", st.have, f.size),
                transient: true,
            });
        }
        Ok(())
    }
}
