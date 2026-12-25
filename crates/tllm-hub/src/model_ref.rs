//! Parsing of user-facing model references (`owner/repo[@rev][:quant]`, explicit files, `hf.co/` URLs).

use crate::{HubError, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A reference to a GGUF model on the Hugging Face Hub.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelRef {
    /// `owner/repo`.
    pub repo: String,
    /// Git revision (branch, tag or commit). Defaults to `main`.
    pub revision: String,
    /// Requested quant tag (e.g. `UD-Q8_K_XL`, `Q8_0`); `None` = pick the default.
    pub quant: Option<String>,
    /// Explicit file path inside the repo (e.g. `sub/dir/model.gguf`).
    pub file: Option<String>,
}

fn invalid(input: &str, reason: impl Into<String>) -> HubError {
    HubError::InvalidRef { input: input.to_string(), reason: reason.into() }
}

fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

impl ModelRef {
    /// A reference to `owner/repo` at `main` with the default quant.
    pub fn new(repo: impl Into<String>) -> Self {
        Self { repo: repo.into(), revision: "main".to_string(), quant: None, file: None }
    }

    /// Parse a model reference.
    ///
    /// Accepted forms: `owner/repo`, `owner/repo:QUANT`, `hf.co/owner/repo:QUANT`,
    /// `huggingface.co/owner/repo:QUANT`, `https://huggingface.co/owner/repo`,
    /// `owner/repo@rev:QUANT`, `owner/repo/sub/dir/file.gguf`,
    /// `owner/repo/resolve/<rev>/file.gguf` (and `/blob/`).
    pub fn parse(input: &str) -> Result<ModelRef> {
        let mut s = input.trim();
        if s.is_empty() {
            return Err(invalid(input, "empty reference"));
        }
        for p in ["https://", "http://"] {
            if let Some(r) = s.strip_prefix(p) {
                s = r;
            }
        }
        for p in ["hf.co/", "huggingface.co/", "www.huggingface.co/"] {
            if s.len() >= p.len() && s[..p.len()].eq_ignore_ascii_case(p) {
                s = &s[p.len()..];
                break;
            }
        }
        let s = s.trim_end_matches('/');

        // `:quant` suffix (repo names and revisions never contain ':').
        let (rest, quant) = match s.rsplit_once(':') {
            Some((a, q)) => {
                let q = q.trim();
                if q.is_empty() || q.contains('/') || q.contains('@') {
                    return Err(invalid(input, "invalid quant tag after ':'"));
                }
                (a, Some(q.to_string()))
            }
            None => (s, None),
        };

        // `@revision`.
        let (path, mut revision) = match rest.split_once('@') {
            Some((p, r)) => {
                if r.is_empty() {
                    return Err(invalid(input, "empty revision after '@'"));
                }
                (p, r.to_string())
            }
            None => (rest, "main".to_string()),
        };

        let segs: Vec<&str> = path.split('/').collect();
        if segs.len() < 2 || segs.iter().any(|x| x.is_empty()) {
            return Err(invalid(input, "expected `owner/repo`"));
        }
        if !valid_name(segs[0]) || !valid_name(segs[1]) {
            return Err(invalid(input, "owner/repo may only contain [A-Za-z0-9._-]"));
        }
        let repo = format!("{}/{}", segs[0], segs[1]);

        let mut file = None;
        if segs.len() > 2 {
            let mut tail = &segs[2..];
            if (tail[0] == "resolve" || tail[0] == "blob") && tail.len() >= 3 {
                revision = tail[1].to_string();
                tail = &tail[2..];
            }
            if tail.iter().any(|c| *c == "." || *c == "..") {
                return Err(invalid(input, "file path may not contain '.' or '..'"));
            }
            let f = tail.join("/");
            if !f.to_ascii_lowercase().ends_with(".gguf") {
                return Err(invalid(input, "extra path segments must name a .gguf file (owner/repo/path/file.gguf)"));
            }
            file = Some(f);
        }
        if file.is_some() && quant.is_some() {
            return Err(invalid(input, "cannot combine an explicit file with a :quant tag"));
        }

        Ok(ModelRef { repo, revision, quant, file })
    }

    /// `(owner, repo)` halves of [`ModelRef::repo`].
    pub fn owner_and_name(&self) -> (&str, &str) {
        self.repo.split_once('/').unwrap_or(("", self.repo.as_str()))
    }
}

impl std::str::FromStr for ModelRef {
    type Err = HubError;
    fn from_str(s: &str) -> Result<Self> {
        ModelRef::parse(s)
    }
}

impl fmt::Display for ModelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repo)?;
        if self.revision != "main" {
            write!(f, "@{}", self.revision)?;
        }
        if let Some(file) = &self.file {
            write!(f, "/{file}")?;
        }
        if let Some(q) = &self.quant {
            write!(f, ":{q}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> ModelRef {
        ModelRef::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    #[test]
    fn plain_repo() {
        let r = p("unsloth/Muse-Glimmer-1.5-30B-GGUF");
        assert_eq!(r.repo, "unsloth/Muse-Glimmer-1.5-30B-GGUF");
        assert_eq!(r.revision, "main");
        assert_eq!(r.quant, None);
        assert_eq!(r.file, None);
        assert_eq!(r.to_string(), "unsloth/Muse-Glimmer-1.5-30B-GGUF");
    }

    #[test]
    fn with_quant() {
        let r = p("owner/repo:UD-Q8_K_XL");
        assert_eq!(r.repo, "owner/repo");
        assert_eq!(r.quant.as_deref(), Some("UD-Q8_K_XL"));
        assert_eq!(r.to_string(), "owner/repo:UD-Q8_K_XL");
    }

    #[test]
    fn host_prefixes() {
        for s in [
            "hf.co/owner/repo:Q8_0",
            "huggingface.co/owner/repo:Q8_0",
            "https://huggingface.co/owner/repo:Q8_0",
            "HF.co/owner/repo:Q8_0",
        ] {
            let r = p(s);
            assert_eq!(r.repo, "owner/repo", "{s}");
            assert_eq!(r.quant.as_deref(), Some("Q8_0"), "{s}");
            assert_eq!(r.to_string(), "owner/repo:Q8_0");
        }
    }

    #[test]
    fn revision() {
        let r = p("owner/repo@v1.2:Q6_K");
        assert_eq!(r.revision, "v1.2");
        assert_eq!(r.quant.as_deref(), Some("Q6_K"));
        assert_eq!(r.to_string(), "owner/repo@v1.2:Q6_K");
        let r = p("owner/repo@refs/pr/3");
        assert_eq!(r.revision, "refs/pr/3");
        assert_eq!(r.quant, None);
    }

    #[test]
    fn explicit_file() {
        let r = p("owner/repo/sub/dir/file.gguf");
        assert_eq!(r.repo, "owner/repo");
        assert_eq!(r.file.as_deref(), Some("sub/dir/file.gguf"));
        assert_eq!(r.quant, None);
        assert_eq!(r.to_string(), "owner/repo/sub/dir/file.gguf");

        let r = p("https://huggingface.co/owner/repo/resolve/dev/x/Model-Q8_0.gguf");
        assert_eq!(r.revision, "dev");
        assert_eq!(r.file.as_deref(), Some("x/Model-Q8_0.gguf"));
    }

    #[test]
    fn rejects_bad() {
        for s in [
            "",
            "justone",
            "owner/",
            "/repo",
            "owner/repo:",
            "owner/repo@:Q8_0",
            "owner/repo/notgguf.txt",
            "owner/repo/../x.gguf",
            "own er/repo",
            "owner/repo/f.gguf:Q8_0",
        ] {
            assert!(ModelRef::parse(s).is_err(), "should reject {s:?}");
        }
    }
}
