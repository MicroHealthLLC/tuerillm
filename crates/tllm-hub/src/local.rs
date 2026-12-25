//! Local cache: manifests, listing, lookup and removal.

use crate::download::{safe_join, with_suffix};
use crate::select::{quant_eq, DEFAULT_PREFERENCE};
use crate::{Hub, HubError, LocalModel, ModelRef, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// One file recorded in a manifest (path is repo-relative).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// `tuerillm-manifest-<quant>.json`, written after a successful pull.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub model_ref: String,
    pub repo: String,
    pub revision: String,
    pub quant: String,
    pub files: Vec<ManifestFile>,
    #[serde(default)]
    pub mmproj: Option<ManifestFile>,
    #[serde(default)]
    pub draft: Option<ManifestFile>,
    pub pulled_at: u64,
}

pub(crate) const MANIFEST_PREFIX: &str = "tuerillm-manifest-";

pub(crate) fn manifest_name(quant: &str) -> String {
    let q: String = quant
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' })
        .collect();
    format!("{MANIFEST_PREFIX}{q}.json")
}

impl Manifest {
    /// Every file (shards, mmproj, draft).
    pub fn all_files(&self) -> impl Iterator<Item = &ManifestFile> {
        self.files.iter().chain(self.mmproj.iter()).chain(self.draft.iter())
    }

    pub(crate) fn to_local(&self, dir: &Path) -> Result<LocalModel> {
        let files = self.files.iter().map(|f| safe_join(dir, &f.path)).collect::<Result<Vec<_>>>()?;
        let main = files.first().cloned().ok_or_else(|| HubError::NotFound("manifest has no files".into()))?;
        let opt = |m: &Option<ManifestFile>| m.as_ref().map(|f| safe_join(dir, &f.path)).transpose();
        Ok(LocalModel {
            model_ref: self.model_ref.clone(),
            quant: self.quant.clone(),
            main,
            files,
            mmproj: opt(&self.mmproj)?,
            draft: opt(&self.draft)?,
            total_bytes: self.all_files().map(|f| f.size).sum(),
        })
    }

    fn matches(&self, r: &ModelRef) -> bool {
        if let Some(file) = &r.file {
            self.files.iter().any(|f| f.path.eq_ignore_ascii_case(file))
        } else if let Some(q) = &r.quant {
            quant_eq(&self.quant, q)
        } else {
            true
        }
    }
}

pub(crate) fn write_manifest(dir: &Path, m: &Manifest) -> Result<PathBuf> {
    let path = dir.join(manifest_name(&m.quant));
    let tmp = with_suffix(&path, ".tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(m)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// All parseable manifests directly inside `dir`.
pub(crate) fn read_manifests(dir: &Path) -> Vec<(PathBuf, Manifest)> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(PathBuf, Manifest)> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if !(name.starts_with(MANIFEST_PREFIX) && name.ends_with(".json")) {
                return None;
            }
            let bytes = std::fs::read(e.path()).ok()?;
            match serde_json::from_slice::<Manifest>(&bytes) {
                Ok(m) => Some((e.path(), m)),
                Err(err) => {
                    tracing::warn!(path = %e.path().display(), error = %err, "ignoring unreadable manifest");
                    None
                }
            }
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten().filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false)).map(|e| e.path()).collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Remove empty directories from `start` up to (excluding) `stop`.
fn prune_empty(start: &Path, stop: &Path) {
    let mut cur = start.to_path_buf();
    while cur.starts_with(stop) && cur != stop {
        if std::fs::remove_dir(&cur).is_err() {
            break;
        }
        if !cur.pop() {
            break;
        }
    }
}

fn pref_rank(quant: &str) -> usize {
    DEFAULT_PREFERENCE.iter().position(|p| p.eq_ignore_ascii_case(quant)).unwrap_or(usize::MAX)
}

impl Hub {
    /// All locally pulled models (scans manifests under the cache dir).
    pub fn list_local(&self) -> Result<Vec<LocalModel>> {
        let root = &self.cfg.cache_dir;
        match std::fs::metadata(root) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        }
        let mut out = Vec::new();
        for owner in subdirs(root) {
            for repo in subdirs(&owner) {
                for rev in subdirs(&repo) {
                    for (_, m) in read_manifests(&rev) {
                        match m.to_local(&rev) {
                            Ok(l) => out.push(l),
                            Err(e) => tracing::warn!(error = %e, "skipping invalid manifest"),
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// A complete local copy matching `r` (all files present), if any.
    pub fn find_local(&self, r: &ModelRef) -> Option<LocalModel> {
        let dir = self.model_dir(&r.repo, &r.revision);
        let mut cands: Vec<Manifest> =
            read_manifests(&dir).into_iter().map(|(_, m)| m).filter(|m| m.matches(r)).collect();
        cands.sort_by_key(|m| pref_rank(&m.quant));
        cands.into_iter().find_map(|m| {
            let l = m.to_local(&dir).ok()?;
            let complete = l.files.iter().chain(l.mmproj.iter()).chain(l.draft.iter()).all(|p| p.is_file());
            complete.then_some(l)
        })
    }

    /// Remove a pulled model. With a quant/file, only that variant (files shared with other
    /// pulled variants, e.g. mmproj/draft, are kept); without, every variant of the revision.
    /// Returns bytes freed.
    pub fn remove(&self, r: &ModelRef) -> Result<u64> {
        let dir = self.model_dir(&r.repo, &r.revision);
        let manifests = read_manifests(&dir);
        let (targets, keep): (Vec<_>, Vec<_>) = manifests.into_iter().partition(|(_, m)| m.matches(r));
        if targets.is_empty() {
            return Err(HubError::NotFound(format!("{r} is not in the local cache")));
        }
        let kept: HashSet<String> = keep.iter().flat_map(|(_, m)| m.all_files().map(|f| f.path.clone())).collect();
        let mut seen = HashSet::new();
        let mut freed = 0u64;
        for (mpath, m) in &targets {
            for f in m.all_files() {
                if kept.contains(&f.path) || !seen.insert(f.path.clone()) {
                    continue;
                }
                let Ok(p) = safe_join(&dir, &f.path) else { continue };
                for victim in [p.clone(), with_suffix(&p, ".part"), with_suffix(&p, ".sha256")] {
                    if let Ok(meta) = std::fs::metadata(&victim) {
                        std::fs::remove_file(&victim)?;
                        freed += meta.len();
                    }
                }
                if let Some(parent) = p.parent() {
                    prune_empty(parent, &dir);
                }
            }
            std::fs::remove_file(mpath)?;
        }
        if keep.is_empty() {
            prune_empty(&dir, &self.cfg.cache_dir);
        }
        tracing::info!(model = %r, bytes = freed, "removed");
        Ok(freed)
    }
}
