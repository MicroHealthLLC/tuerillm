//! Update notifications and self-update from GitHub Releases.
//!
//! Every push to `main` publishes a GitHub Release (see `.github/workflows/release.yml`)
//! with a raw binary per platform, Linux `.deb`/`.rpm`/AppImage, a macOS `.pkg`, and
//! `SHA256SUMS.txt`. This module:
//! - checks `releases/latest` at most once a day (cached in `~/.tuerillm/update-check.json`)
//!   and prints a one-line notice after interactive CLI commands and in the TUI banner,
//! - implements `tuerillm update` (alias `upgrade`): downloads the asset matching how this
//!   copy was installed, verifies its SHA-256 against `SHA256SUMS.txt`, and installs it.
//!
//! Set `TLLM_NO_UPDATE_CHECK=1` to disable the background check and notices (air-gapped
//! hosts, CI). `tuerillm update` itself always contacts GitHub.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::Args;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Version of this binary (stamped from the release tag by the release workflow).
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const REPO_URL: &str = env!("CARGO_PKG_REPOSITORY");
const CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
const DISABLE_ENV: &str = "TLLM_NO_UPDATE_CHECK";

#[derive(Args, Debug, Default)]
pub struct UpdateArgs {
    /// Only check whether a newer release exists; do not install it
    #[arg(long)]
    pub check: bool,
    /// Install without asking for confirmation
    #[arg(long, short = 'y')]
    pub yes: bool,
    /// Print the check result as JSON (implies --check)
    #[arg(long)]
    pub json: bool,
    /// Reinstall the latest release even if this copy is already up to date
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Release {
    pub tag_name: String,
    #[serde(default)]
    pub html_url: String,
    #[serde(default)]
    pub assets: Vec<Asset>,
}

impl Release {
    pub fn version(&self) -> &str {
        self.tag_name.trim_start_matches('v')
    }
    pub fn is_newer(&self) -> bool {
        is_newer(self.version(), CURRENT_VERSION)
    }
    fn asset(&self, name: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name == name)
    }
}

#[derive(Serialize, Deserialize)]
struct CheckCache {
    checked_at: u64,
    release: Release,
}

/// Parse `X.Y.Z` (leading `v` and any `-pre`/`+build` suffix ignored).
fn parse_version(v: &str) -> Option<(u64, u64, u64)> {
    let core = v.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let mut it = core.split('.').map(|p| p.parse::<u64>().ok());
    let v = (it.next()??, it.next()??, it.next().unwrap_or(Some(0))?);
    it.next().is_none().then_some(v)
}

pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (parse_version(candidate), parse_version(current)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

fn api_latest_url() -> String {
    let slug = REPO_URL.trim_end_matches('/').trim_start_matches("https://github.com/");
    format!("https://api.github.com/repos/{slug}/releases/latest")
}

fn client(timeout: Option<Duration>) -> Result<reqwest::Client> {
    let mut b = reqwest::Client::builder().user_agent(concat!("tuerillm/", env!("CARGO_PKG_VERSION")));
    if let Some(t) = timeout {
        b = b.timeout(t);
    }
    Ok(b.build()?)
}

/// Fetch the latest published (non-prerelease) release from GitHub.
///
/// With an explicit `timeout` (background checks) this makes one bounded attempt; without
/// one (`tuerillm update`, the TUI action) it retries a few times with a 15 s budget each so
/// a dropped connection does not fail the update.
pub async fn fetch_latest(timeout: Option<Duration>) -> Result<Release> {
    let attempts = if timeout.is_some() { 1 } else { 3 };
    let client = client(Some(timeout.unwrap_or(Duration::from_secs(15))))?;
    let mut last_err = None;
    for _ in 0..attempts {
        match fetch_latest_once(&client).await {
            Ok(rel) => {
                write_cache(&rel);
                return Ok(rel);
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.expect("at least one attempt"))
}

async fn fetch_latest_once(client: &reqwest::Client) -> Result<Release> {
    let resp = client
        .get(api_latest_url())
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .context("contacting GitHub Releases")?;
    let status = resp.status();
    if !status.is_success() {
        bail!("GitHub Releases returned HTTP {status} for {}", api_latest_url());
    }
    resp.json().await.context("parsing GitHub release JSON")
}

fn cache_path() -> PathBuf {
    crate::install::user_home().join(".tuerillm").join("update-check.json")
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn read_cache() -> Option<CheckCache> {
    serde_json::from_slice(&std::fs::read(cache_path()).ok()?).ok()
}

fn write_cache(rel: &Release) {
    let p = cache_path();
    if let Some(dir) = p.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let cache = CheckCache { checked_at: now_secs(), release: rel.clone() };
    if let Ok(bytes) = serde_json::to_vec(&cache) {
        let _ = std::fs::write(p, bytes);
    }
}

fn checks_disabled() -> bool {
    std::env::var(DISABLE_ENV).is_ok_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
}

/// The latest release from the daily cache, refreshing it (bounded by `timeout`) when stale.
/// Returns `None` when checks are disabled or GitHub cannot be reached.
pub async fn latest_cached(timeout: Duration) -> Option<Release> {
    if checks_disabled() {
        return None;
    }
    if let Some(c) = read_cache() {
        if now_secs().saturating_sub(c.checked_at) < CHECK_INTERVAL.as_secs() {
            return Some(c.release);
        }
    }
    fetch_latest(Some(timeout)).await.ok()
}

/// One-line, human-facing notice when `rel` is newer than this binary.
pub fn notice_line(rel: &Release) -> Option<String> {
    rel.is_newer().then(|| {
        format!(
            "\x1b[1;33m⬆  TueriLLM {} is available (you have {CURRENT_VERSION}). Run `tuerillm update` to install it.\x1b[0m",
            rel.version()
        )
    })
}

/// Start a background check for the post-command CLI notice (only on an interactive stderr).
pub fn spawn_background_check() -> Option<tokio::task::JoinHandle<Option<Release>>> {
    if checks_disabled() || !std::io::stderr().is_terminal() {
        return None;
    }
    Some(tokio::spawn(latest_cached(Duration::from_secs(5))))
}

/// Print the notice from a background check, waiting briefly if it is still running.
pub async fn print_background_notice(handle: Option<tokio::task::JoinHandle<Option<Release>>>) {
    let Some(h) = handle else { return };
    if let Ok(Ok(Some(rel))) = tokio::time::timeout(Duration::from_millis(1500), h).await {
        if let Some(line) = notice_line(&rel) {
            eprintln!("\n{line}");
        }
    }
}

// ---------------------------------------------------------------------------------------
// Installing
// ---------------------------------------------------------------------------------------

/// How this copy of TueriLLM was installed, which decides what we download and how.
#[derive(Debug, PartialEq, Eq)]
enum InstallKind {
    /// Debian package (`dpkg -i`).
    Deb,
    /// RPM package (`rpm -U`).
    Rpm,
    /// macOS installer package (`installer -pkg`).
    MacPkg,
    /// A Linux AppImage at this path (replaced in place).
    AppImage(PathBuf),
    /// A standalone binary at this path (replaced in place).
    Binary(PathBuf),
}

fn command_succeeds(cmd: &str, args: &[&str]) -> bool {
    Command::new(cmd)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn detect_install() -> Result<InstallKind> {
    if let Some(app) = std::env::var_os("APPIMAGE") {
        return Ok(InstallKind::AppImage(PathBuf::from(app)));
    }
    // noopengrep: mh.opengrep.rust.lang.security.current-exe.current-exe — only detects install kind (deb/rpm/AppImage/binary); downloaded artifact is SHA-256 verified
    let exe = std::env::current_exe().context("locating the running tuerillm binary")?;
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    let exe_s = exe.to_string_lossy().to_string();
    if cfg!(target_os = "linux") {
        if command_succeeds("dpkg", &["-S", &exe_s]) {
            return Ok(InstallKind::Deb);
        }
        if command_succeeds("rpm", &["-qf", &exe_s]) {
            return Ok(InstallKind::Rpm);
        }
    }
    if cfg!(target_os = "macos") && exe_s.contains(".app/Contents/") {
        // Running from inside TueriLLM.app. When `tuerillm install` registered a copy of its own
        // (~/.local/bin), update that one: no sudo, and the app launcher runs it.
        if let Some(bin) = crate::install::registered_binary() {
            return Ok(InstallKind::Binary(bin));
        }
        return Ok(InstallKind::MacPkg);
    }
    if cfg!(target_os = "macos") && exe_s.starts_with("/usr/local/tuerillm/") {
        return Ok(InstallKind::MacPkg);
    }
    Ok(InstallKind::Binary(exe))
}

fn linux_arch() -> Result<(&'static str, &'static str, &'static str)> {
    // (tarball/raw/AppImage/rpm arch, deb arch, rpm arch)
    match std::env::consts::ARCH {
        "x86_64" => Ok(("x86_64", "amd64", "x86_64")),
        "aarch64" => Ok(("aarch64", "arm64", "aarch64")),
        other => bail!("no TueriLLM release is published for Linux {other}"),
    }
}

/// Release asset name for this platform and install kind.
fn asset_name(kind: &InstallKind, version: &str) -> Result<String> {
    Ok(match kind {
        InstallKind::Deb => format!("tuerillm_{version}_{}.deb", linux_arch()?.1),
        InstallKind::Rpm => format!("tuerillm-{version}-1.{}.rpm", linux_arch()?.2),
        InstallKind::AppImage(_) => format!("TueriLLM-{version}-{}.AppImage", linux_arch()?.0),
        InstallKind::MacPkg => format!("TueriLLM-{version}-macos-universal.pkg"),
        InstallKind::Binary(_) => match std::env::consts::OS {
            "linux" => format!("tuerillm-linux-{}", linux_arch()?.0),
            "macos" => "tuerillm-macos-universal".into(),
            "windows" if std::env::consts::ARCH == "x86_64" => "tuerillm-windows-x86_64.exe".into(),
            os => bail!("no TueriLLM release is published for {os} {}", std::env::consts::ARCH),
        },
    })
}

/// Look up `name`'s expected SHA-256 in a `sha256sum`-format manifest.
fn expected_sha256(sums: &str, name: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let mut parts = l.split_whitespace();
        let hash = parts.next()?;
        let file = parts.next()?.trim_start_matches('*');
        (file == name && hash.len() == 64).then(|| hash.to_ascii_lowercase())
    })
}

async fn download(client: &reqwest::Client, asset: &Asset, dest: &Path) -> Result<String> {
    let resp = client.get(&asset.browser_download_url).send().await?.error_for_status()?;
    let total = resp.content_length().unwrap_or(asset.size);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(dest).with_context(|| format!("creating {}", dest.display()))?;
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    let mut stream = resp.bytes_stream();
    let show = std::io::stderr().is_terminal();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("downloading release asset")?;
        hasher.update(&chunk);
        file.write_all(&chunk)?;
        done += chunk.len() as u64;
        if show && total > 0 {
            eprint!(
                "\r  {} / {} ({:.0}%)",
                crate::commands::human(done),
                crate::commands::human(total),
                done as f64 * 100.0 / total as f64
            );
        }
    }
    if show {
        eprintln!();
    }
    file.sync_all()?;
    Ok(hex::encode(hasher.finalize()))
}

fn is_root() -> bool {
    cfg!(unix) && Command::new("id").arg("-u").output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "0")
}

/// Run a package installer, through `sudo` unless we are already root.
fn run_privileged(cmd: &str, args: &[&str]) -> Result<()> {
    let mut c = if is_root() {
        Command::new(cmd)
    } else {
        let mut s = Command::new("sudo");
        s.arg(cmd);
        s
    };
    c.args(args);
    println!("  Running: {}{cmd} {}", if is_root() { "" } else { "sudo " }, args.join(" "));
    let status = c.status().with_context(|| format!("running {cmd}"))?;
    if !status.success() {
        bail!("{cmd} exited with {status}");
    }
    Ok(())
}

/// Check that a downloaded binary runs and reports `version`.
fn verify_binary(path: &Path, version: &str) -> Result<()> {
    let out = Command::new(path).arg("--version").output().with_context(|| format!("running {}", path.display()))?;
    let got = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() || !got.contains(version) {
        bail!("downloaded binary did not report version {version} (got: {})", got.trim());
    }
    Ok(())
}

/// Atomically replace `target` with the verified file at `new`.
fn replace_file(new: &Path, target: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(new, std::fs::Permissions::from_mode(0o755))?;
        std::fs::rename(new, target).with_context(|| format!("replacing {}", target.display()))?;
    }
    #[cfg(windows)]
    {
        // A running .exe cannot be overwritten but can be renamed out of the way.
        let old = target.with_extension("exe.old");
        let _ = std::fs::remove_file(&old);
        std::fs::rename(target, &old).with_context(|| format!("moving aside {}", target.display()))?;
        if let Err(e) = std::fs::rename(new, target) {
            let _ = std::fs::rename(&old, target);
            return Err(e).with_context(|| format!("replacing {}", target.display()));
        }
    }
    Ok(())
}

fn dir_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".tuerillm-update-probe-{}", std::process::id()));
    let ok = std::fs::File::create(&probe).is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

/// Download, verify and install `rel` for this installation.
pub async fn install(rel: &Release) -> Result<()> {
    let kind = detect_install()?;
    let version = rel.version().to_string();
    let name = asset_name(&kind, &version)?;
    let asset = rel.asset(&name).with_context(|| format!("release {} has no asset named {name}", rel.tag_name))?;
    let sums_asset =
        rel.asset("SHA256SUMS.txt").with_context(|| format!("release {} has no SHA256SUMS.txt", rel.tag_name))?;

    // In-place replacements stage next to the target so the final rename stays on one filesystem.
    let (stage_dir, own_stage_dir, target) = match &kind {
        InstallKind::AppImage(p) | InstallKind::Binary(p) => {
            let dir = p.parent().context("binary has no parent directory")?.to_path_buf();
            if !dir_writable(&dir) {
                let hint = if cfg!(windows) { "an Administrator terminal" } else { "`sudo tuerillm update`" };
                bail!("{} is not writable by this user; re-run from {hint}", dir.display());
            }
            (dir, None, Some(p.clone()))
        }
        _ => {
            // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — creates a private mode-0700 UUID subdirectory and writes with O_CREAT|O_EXCL
            let dir = std::env::temp_dir().join(format!("tuerillm-update-{}", uuid::Uuid::new_v4().simple()));
            let mut db = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                db.mode(0o700);
            }
            db.create(&dir).with_context(|| format!("creating private staging dir {}", dir.display()))?;
            (dir.clone(), Some(dir), None)
        }
    };
    let staged = stage_dir.join(format!(".{name}.download-{}", uuid::Uuid::new_v4().simple()));

    let client = client(None)?;
    println!("  Downloading {name} …");
    let result = async {
        let sums = client.get(&sums_asset.browser_download_url).send().await?.error_for_status()?.text().await?;
        let want = expected_sha256(&sums, &name).with_context(|| format!("{name} is not listed in SHA256SUMS.txt"))?;
        let got = download(&client, asset, &staged).await?;
        if got != want {
            bail!("SHA-256 mismatch for {name}: expected {want}, got {got}");
        }
        println!("  ✓ SHA-256 verified");
        let staged_s = staged.to_string_lossy().to_string();
        match &kind {
            InstallKind::Deb => run_privileged("dpkg", &["-i", &staged_s]),
            InstallKind::Rpm => run_privileged("rpm", &["-U", "--replacepkgs", &staged_s]),
            InstallKind::MacPkg => run_privileged("installer", &["-pkg", &staged_s, "-target", "/"]),
            InstallKind::AppImage(_) | InstallKind::Binary(_) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o755))?;
                }
                if matches!(kind, InstallKind::Binary(_)) {
                    verify_binary(&staged, &version)?;
                }
                replace_file(&staged, target.as_deref().expect("in-place target"))
            }
        }
    }
    .await;
    let _ = std::fs::remove_file(&staged);
    if let Some(dir) = own_stage_dir {
        let _ = std::fs::remove_dir_all(&dir);
    }
    result?;
    write_cache(rel);
    Ok(())
}

/// Shared flow for the CLI and the TUI: check, show, confirm, install.
/// Returns `true` when a new version was installed (the caller should restart).
pub async fn check_and_install(force: bool, assume_yes: bool) -> Result<bool> {
    println!("  Checking {} for the latest release …", REPO_URL);
    let rel = fetch_latest(None).await?;
    if !rel.is_newer() && !force {
        println!("  ✓ TueriLLM {CURRENT_VERSION} is up to date (latest release: {}).", rel.tag_name);
        return Ok(false);
    }
    if rel.is_newer() {
        println!("  ⬆  TueriLLM {} is available (you have {CURRENT_VERSION}).", rel.version());
    } else {
        println!("  Reinstalling TueriLLM {} (--force).", rel.version());
    }
    if !rel.html_url.is_empty() {
        println!("     Release notes: {}", rel.html_url);
    }
    let kind = detect_install()?;
    let how = match &kind {
        InstallKind::Deb => "Debian package (dpkg, needs sudo)".to_string(),
        InstallKind::Rpm => "RPM package (rpm, needs sudo)".to_string(),
        InstallKind::MacPkg => "macOS installer package (needs sudo)".to_string(),
        InstallKind::AppImage(p) => format!("AppImage at {}", p.display()),
        InstallKind::Binary(p) => format!("binary at {}", p.display()),
    };
    println!("     Install method: {how}");
    if !assume_yes {
        if !std::io::stdin().is_terminal() {
            bail!("refusing to update without confirmation on a non-interactive terminal; pass --yes");
        }
        let ok = dialoguer::Confirm::with_theme(&dialoguer::theme::ColorfulTheme::default())
            .with_prompt(format!("Update to TueriLLM {} now?", rel.version()))
            .default(true)
            .interact()?;
        if !ok {
            println!("  Update cancelled.");
            return Ok(false);
        }
    }
    install(&rel).await?;
    println!("  ✓ Updated to TueriLLM {}. Restart tuerillm to use the new version.", rel.version());
    Ok(true)
}

/// `tuerillm update` / `tuerillm upgrade`.
pub async fn run(a: UpdateArgs) -> Result<()> {
    if a.json || a.check {
        let rel = fetch_latest(None).await?;
        if a.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "current_version": CURRENT_VERSION,
                    "latest_version": rel.version(),
                    "update_available": rel.is_newer(),
                    "release_url": rel.html_url,
                }))?
            );
        } else if rel.is_newer() {
            println!(
                "TueriLLM {} is available (you have {CURRENT_VERSION}). Run `tuerillm update` to install it.",
                rel.version()
            );
            println!("Release notes: {}", rel.html_url);
        } else {
            println!("TueriLLM {CURRENT_VERSION} is up to date (latest release: {}).", rel.tag_name);
        }
        return Ok(());
    }
    check_and_install(a.force, a.yes).await.map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_semver() {
        assert!(is_newer("v0.8.0", "0.7.1"));
        assert!(is_newer("0.7.10", "0.7.9"));
        assert!(is_newer("1.0.0", "0.99.99"));
        assert!(!is_newer("v0.7.1", "0.7.1"));
        assert!(!is_newer("0.7.0", "0.7.1"));
        assert!(!is_newer("garbage", "0.7.1"));
        assert!(is_newer("0.8.0-rc.1", "0.7.1"));
        assert_eq!(parse_version("v1.2"), Some((1, 2, 0)));
        assert_eq!(parse_version("1.2.3.4"), None);
    }

    #[test]
    fn finds_checksum_in_manifest() {
        let h = "a".repeat(64);
        let sums = format!("{h}  tuerillm-linux-x86_64\n{}  *tuerillm-windows-x86_64.exe\n", "b".repeat(64));
        assert_eq!(expected_sha256(&sums, "tuerillm-linux-x86_64"), Some(h));
        assert_eq!(expected_sha256(&sums, "tuerillm-windows-x86_64.exe"), Some("b".repeat(64)));
        assert_eq!(expected_sha256(&sums, "missing"), None);
    }

    #[test]
    fn asset_names_match_release_workflow() {
        // Names produced by scripts/package-{linux,macos,windows}.* for v0.7.1.
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(asset_name(&InstallKind::Deb, "0.7.1").unwrap(), "tuerillm_0.7.1_amd64.deb");
            assert_eq!(asset_name(&InstallKind::Rpm, "0.7.1").unwrap(), "tuerillm-0.7.1-1.x86_64.rpm");
            assert_eq!(
                asset_name(&InstallKind::AppImage("/x".into()), "0.7.1").unwrap(),
                "TueriLLM-0.7.1-x86_64.AppImage"
            );
            assert_eq!(asset_name(&InstallKind::Binary("/x".into()), "0.7.1").unwrap(), "tuerillm-linux-x86_64");
        }
        assert_eq!(asset_name(&InstallKind::MacPkg, "0.7.1").unwrap(), "TueriLLM-0.7.1-macos-universal.pkg");
    }

    #[test]
    fn api_url_comes_from_repository_field() {
        assert!(api_latest_url().starts_with("https://api.github.com/repos/"));
        assert!(api_latest_url().ends_with("/releases/latest"));
    }
}
