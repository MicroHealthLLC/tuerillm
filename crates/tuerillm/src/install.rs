//! Registering TueriLLM as a command — `tuerillm install` / `tuerillm uninstall`,
//! and the same thing done automatically the first time the TUI opens from a
//! copy that is not on PATH (the macOS app, an AppImage, a zip or tarball).
//!
//! The layout follows TueriDev's installer (`scripts/install.sh` / `install.ps1`):
//!
//! ```text
//!   <bin>/tuerillm[.exe]      a copy of this binary (or of the AppImage)
//!   <bin>/tllm                POSIX: a link to tuerillm (the short name)
//!   <bin>/tllm.cmd            Windows: a shim that runs tuerillm.exe
//!   "# >>> tuerillm >>>" … "# <<< tuerillm <<<"   PATH blocks in shell rc files
//!   Windows: <bin> appended to the user Path
//!   ~/.tuerillm/install.json  the receipt (paths only)
//! ```
//!
//! `<bin>` is `~/.local/bin` (`/usr/local/bin` for root) or, on Windows,
//! `%LOCALAPPDATA%\Programs\TueriLLM\bin`. `tuerillm update` then replaces
//! `<bin>/tuerillm` in place, and `tllm` follows it.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};

/// The short name for `tuerillm`.
pub const ALIAS: &str = "tllm";
const MARK_BEGIN: &str = "# >>> tuerillm >>>";
const MARK_END: &str = "# <<< tuerillm <<<";
const SHIM_OWNER: &str = "rem TueriLLM short name.";

#[derive(Args, Debug, Default, Clone)]
pub struct InstallArgs {
    /// Where `tuerillm` and `tllm` go (default: ~/.local/bin; Windows: %LOCALAPPDATA%\Programs\TueriLLM\bin)
    #[arg(long, value_name = "DIR")]
    pub bin_dir: Option<PathBuf>,
    /// Do not add the folder to PATH (shell rc files / the Windows user Path)
    #[arg(long)]
    pub no_modify_path: bool,
}

#[derive(Serialize, Deserialize, Default, Debug)]
struct Receipt {
    bin_dir: PathBuf,
    binary: PathBuf,
    #[serde(default)]
    alias: Option<PathBuf>,
    /// Files a PATH block was written to (empty on Windows, which uses the user Path).
    #[serde(default)]
    rc_files: Vec<PathBuf>,
    #[serde(default)]
    windows_path: bool,
    /// `tuerillm uninstall` ran: the TUI never registers again on its own.
    #[serde(default)]
    declined: bool,
}

/// The user's home (USERPROFILE on Windows).
pub fn user_home() -> PathBuf {
    if cfg!(windows) {
        if let Some(p) = std::env::var_os("USERPROFILE") {
            return PathBuf::from(p);
        }
    }
    tllm_core::config::home_dir()
}

fn receipt_path() -> PathBuf {
    user_home().join(".tuerillm").join("install.json")
}

fn read_receipt() -> Option<Receipt> {
    serde_json::from_slice(&std::fs::read(receipt_path()).ok()?).ok()
}

fn write_receipt(r: &Receipt) {
    let p = receipt_path();
    if let Some(d) = p.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if let Ok(b) = serde_json::to_vec_pretty(r) {
        let _ = std::fs::write(p, b);
    }
}

fn exe_name() -> &'static str {
    if cfg!(windows) {
        "tuerillm.exe"
    } else {
        "tuerillm"
    }
}

fn default_bin_dir() -> PathBuf {
    if cfg!(windows) {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| user_home().join("AppData").join("Local"));
        return base.join("Programs").join("TueriLLM").join("bin");
    }
    if is_root() {
        return PathBuf::from("/usr/local/bin");
    }
    user_home().join(".local").join("bin")
}

fn is_root() -> bool {
    cfg!(unix)
        && std::process::Command::new("id")
            .arg("-u")
            .output()
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "0")
}

fn canon(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// The file to copy: the AppImage when running from one, else this binary.
fn source_binary() -> Result<PathBuf> {
    if let Some(app) = std::env::var_os("APPIMAGE") {
        return Ok(PathBuf::from(app));
    }
    Ok(canon(&std::env::current_exe().context("locating the running tuerillm")?))
}

/// The first `name` on PATH, if any.
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let names: Vec<String> = if cfg!(windows) {
        vec![format!("{name}.exe"), format!("{name}.cmd"), format!("{name}.bat")]
    } else {
        vec![name.to_owned()]
    };
    std::env::split_paths(&path)
        .find_map(|dir| names.iter().map(|n| dir.join(n)).find(|p| p.is_file() && is_executable(p)))
}

fn is_executable(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        let _ = p;
        true
    }
}

fn dir_on_path(dir: &Path) -> bool {
    let dir = canon(dir);
    std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| canon(&d) == dir))
}

/// A development build (`target/{debug,release,fast}/tuerillm`) is never registered on its own.
fn is_dev_build(exe: &Path) -> bool {
    let parts: Vec<String> = exe.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    parts.windows(2).any(|w| w[0] == "target" && matches!(w[1].as_str(), "debug" | "release" | "fast"))
        || std::env::var_os("CARGO").is_some()
}

// ── The alias ──────────────────────────────────────────────────────────────

fn alias_path(bin_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        bin_dir.join(format!("{ALIAS}.cmd"))
    } else {
        bin_dir.join(ALIAS)
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn windows_shim() -> String {
    format!("@echo off\r\n{SHIM_OWNER} Written by tuerillm install.\r\n\"%~dp0tuerillm.exe\" %*\r\n")
}

/// Whether the file at `p` is a `tllm` this installer made (or a dangling link to a `tuerillm`).
fn alias_is_ours(p: &Path) -> bool {
    if cfg!(windows) {
        return std::fs::read_to_string(p).is_ok_and(|t| t.contains(SHIM_OWNER));
    }
    match std::fs::read_link(p) {
        Ok(target) => target.file_name().is_some_and(|n| n == "tuerillm"),
        Err(_) => false,
    }
}

/// Make `<bin>/tllm` run `<bin>/tuerillm`. Returns the path, or `None` with a reason
/// when a `tllm` that belongs to something else is already there.
fn ensure_alias(bin_dir: &Path, report: &mut Vec<String>) -> Result<Option<PathBuf>> {
    let p = alias_path(bin_dir);
    let exists = p.exists() || std::fs::symlink_metadata(&p).is_ok();
    if exists && !alias_is_ours(&p) {
        report.push(format!("{} already exists and is not TueriLLM's, so only `tuerillm` was installed.", p.display()));
        return Ok(None);
    }
    #[cfg(unix)]
    {
        if exists && std::fs::read_link(&p).is_ok_and(|t| t == Path::new("tuerillm")) && p.exists() {
            return Ok(Some(p));
        }
        let tmp = bin_dir.join(format!(".{ALIAS}.new-{}", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        std::os::unix::fs::symlink("tuerillm", &tmp).with_context(|| format!("linking {}", p.display()))?;
        std::fs::rename(&tmp, &p).with_context(|| format!("linking {}", p.display()))?;
    }
    #[cfg(windows)]
    {
        if !exists || std::fs::read_to_string(&p).ok().as_deref() != Some(windows_shim().as_str()) {
            std::fs::write(&p, windows_shim()).with_context(|| format!("writing {}", p.display()))?;
        }
    }
    Ok(Some(p))
}

// ── PATH ───────────────────────────────────────────────────────────────────

/// `$HOME/...` spelled with `$HOME` when it is under the home folder, so the line survives a moved home.
fn shell_dir(dir: &Path) -> String {
    let home = user_home();
    match dir.strip_prefix(&home) {
        Ok(rest) => format!("$HOME/{}", rest.display()),
        Err(_) => dir.display().to_string(),
    }
}

fn block_for(dir: &Path, fish: bool) -> String {
    let d = shell_dir(dir);
    let body = if fish {
        format!("if not contains -- \"{d}\" $PATH\n    set -gx PATH \"{d}\" $PATH\nend")
    } else {
        format!("case \":$PATH:\" in *\":{d}:\"*) ;; *) export PATH=\"{d}:$PATH\" ;; esac")
    };
    format!("{MARK_BEGIN}\n# Added by TueriLLM. `tuerillm uninstall` removes it.\n{body}\n{MARK_END}\n")
}

/// `text` without a TueriLLM block.
fn strip_block(text: &str) -> String {
    let mut out = String::new();
    let mut skip = false;
    for line in text.split_inclusive('\n') {
        let l = line.trim_end_matches(['\n', '\r']);
        if l == MARK_BEGIN {
            skip = true;
            continue;
        }
        if skip {
            if l == MARK_END {
                skip = false;
            }
            continue;
        }
        out.push_str(line);
    }
    out
}

/// Write (or refresh) the block in `file`; true when the file changed.
fn write_block(file: &Path, block: &str) -> Result<bool> {
    let old = std::fs::read_to_string(file).unwrap_or_default();
    let mut new = strip_block(&old);
    if !new.is_empty() && !new.ends_with('\n') {
        new.push('\n');
    }
    if !new.is_empty() {
        new.push('\n');
    }
    new.push_str(block);
    if new == old || old.contains(block) {
        return Ok(false);
    }
    if let Some(d) = file.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(file, new).with_context(|| format!("writing {}", file.display()))?;
    Ok(true)
}

/// The rc files a PATH block goes in, as TueriDev's install.sh picks them.
fn rc_files() -> Vec<(PathBuf, bool)> {
    let home = user_home();
    let shell = std::env::var("SHELL").unwrap_or_default();
    let login = shell.rsplit('/').next().unwrap_or("");
    let mut v = Vec::new();
    let bashrc = home.join(".bashrc");
    if bashrc.exists() || login == "bash" {
        v.push((bashrc, false));
    }
    let bash_profile = home.join(".bash_profile");
    if bash_profile.exists() {
        v.push((bash_profile, false));
    }
    let zshrc = home.join(".zshrc");
    // zsh is macOS's default shell: write .zshrc there even before it exists.
    if zshrc.exists() || login == "zsh" || cfg!(target_os = "macos") {
        v.push((zshrc, false));
    }
    v.push((home.join(".profile"), false));
    let fish_dir = home.join(".config").join("fish");
    if fish_dir.exists() || login == "fish" {
        v.push((fish_dir.join("conf.d").join("tuerillm.fish"), true));
    }
    v
}

#[cfg(windows)]
fn powershell(script: &str) -> Result<String> {
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
        .context("running PowerShell")?;
    if !out.status.success() {
        bail!("PowerShell failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Add (or, with `remove`, take out) `dir` in the Windows user Path. True when it changed.
#[cfg(windows)]
fn windows_user_path(dir: &Path, remove: bool) -> Result<bool> {
    let d = dir.display().to_string().replace('\'', "''");
    let script = format!(
        "$d = '{d}'; $p = [Environment]::GetEnvironmentVariable('Path','User'); if ($null -eq $p) {{ $p = '' }}; \
         $parts = @($p -split ';' | Where-Object {{ $_ -ne '' }}); \
         $has = $parts | Where-Object {{ $_.TrimEnd('\\') -ieq $d.TrimEnd('\\') }}; \
         if ({remove}) {{ if ($has) {{ $new = ($parts | Where-Object {{ $_.TrimEnd('\\') -ine $d.TrimEnd('\\') }}) -join ';'; \
           [Environment]::SetEnvironmentVariable('Path', $new, 'User'); 'changed' }} }} \
         else {{ if (-not $has) {{ [Environment]::SetEnvironmentVariable('Path', (($parts + $d) -join ';'), 'User'); 'changed' }} }}",
        remove = if remove { "$true" } else { "$false" },
    );
    Ok(powershell(&script)? == "changed")
}

// ── Install / uninstall ────────────────────────────────────────────────────

/// Copy this binary into `bin_dir`, add `tllm`, and put `bin_dir` on PATH.
/// Returns what it did, one line each.
pub fn install(a: &InstallArgs) -> Result<Vec<String>> {
    let mut report = Vec::new();
    let bin_dir = a.bin_dir.clone().unwrap_or_else(default_bin_dir);
    std::fs::create_dir_all(&bin_dir).with_context(|| format!("creating {}", bin_dir.display()))?;
    let target = bin_dir.join(exe_name());
    let source = source_binary()?;

    if canon(&source) != canon(&target) {
        let tmp = bin_dir.join(format!(".{}.new-{}", exe_name(), std::process::id()));
        std::fs::copy(&source, &tmp).with_context(|| format!("copying {} to {}", source.display(), tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))?;
        }
        if cfg!(target_os = "macos") {
            // A copy out of a downloaded disk image keeps its quarantine flag; the binary is signed.
            let _ = std::process::Command::new("xattr").args(["-d", "com.apple.quarantine"]).arg(&tmp).output();
        }
        #[cfg(windows)]
        if target.exists() {
            // A running tuerillm.exe can be renamed, not overwritten.
            let old = target.with_extension("exe.old");
            let _ = std::fs::remove_file(&old);
            let _ = std::fs::rename(&target, &old);
        }
        if let Err(e) = std::fs::rename(&tmp, &target) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("installing {}", target.display()));
        }
        report.push(format!("Installed {}", target.display()));
    } else {
        report.push(format!("{} is already this copy", target.display()));
    }

    let alias = ensure_alias(&bin_dir, &mut report)?;
    if let Some(p) = &alias {
        report.push(format!("Linked {} (the short name)", p.display()));
    }

    #[allow(unused_mut)]
    let mut rc = Vec::new();
    #[allow(unused_mut)]
    let mut windows_path = false;
    if a.no_modify_path {
        if !dir_on_path(&bin_dir) {
            report.push(format!("{} is not on PATH (--no-modify-path).", bin_dir.display()));
        }
    } else if dir_on_path(&bin_dir) {
        report.push(format!("{} is already on PATH", bin_dir.display()));
    } else {
        #[cfg(windows)]
        {
            if windows_user_path(&bin_dir, false)? {
                report.push(format!("Added {} to your user Path", bin_dir.display()));
            }
            windows_path = true;
        }
        #[cfg(not(windows))]
        for (file, fish) in rc_files() {
            if write_block(&file, &block_for(&bin_dir, fish))? {
                report.push(format!("Added {} to PATH in {}", bin_dir.display(), file.display()));
            }
            rc.push(file);
        }
        report.push("Open a new terminal, then run `tuerillm` or `tllm`.".into());
    }

    write_receipt(&Receipt { bin_dir, binary: target, alias, rc_files: rc, windows_path, declined: false });
    Ok(report)
}

/// Remove what [`install`] made: the copy, `tllm`, the PATH blocks.
pub fn uninstall() -> Result<Vec<String>> {
    let mut report = Vec::new();
    let r = read_receipt().unwrap_or_else(|| {
        let bin_dir = default_bin_dir();
        Receipt {
            binary: bin_dir.join(exe_name()),
            bin_dir,
            rc_files: rc_files().into_iter().map(|(f, _)| f).collect(),
            ..Default::default()
        }
    });
    let alias = r.alias.clone().unwrap_or_else(|| alias_path(&r.bin_dir));
    if alias_is_ours(&alias) && std::fs::remove_file(&alias).is_ok() {
        report.push(format!("Removed {}", alias.display()));
    }
    let running = std::env::current_exe().map(|p| canon(&p)).ok();
    if r.binary.exists() {
        let removed = if cfg!(windows) && running.as_deref() == Some(canon(&r.binary).as_path()) {
            let old = r.binary.with_extension("exe.old");
            let _ = std::fs::remove_file(&old);
            std::fs::rename(&r.binary, &old).is_ok()
        } else {
            std::fs::remove_file(&r.binary).is_ok()
        };
        if removed {
            report.push(format!("Removed {}", r.binary.display()));
        }
    }
    for f in &r.rc_files {
        if let Ok(text) = std::fs::read_to_string(f) {
            let stripped = strip_block(&text);
            if stripped != text {
                let body = stripped.trim_end_matches('\n');
                std::fs::write(f, if body.is_empty() { String::new() } else { format!("{body}\n") })?;
                report.push(format!("Removed the PATH block from {}", f.display()));
            }
        }
        if f.extension().is_some_and(|e| e == "fish") && std::fs::read_to_string(f).is_ok_and(|t| t.trim().is_empty()) {
            let _ = std::fs::remove_file(f);
        }
    }
    #[cfg(windows)]
    if r.windows_path && windows_user_path(&r.bin_dir, true)? {
        report.push(format!("Removed {} from your user Path", r.bin_dir.display()));
    }
    write_receipt(&Receipt { declined: true, ..r });
    if report.is_empty() {
        report.push("Nothing to remove: TueriLLM was not installed by `tuerillm install`.".into());
    }
    report.push("Models and settings in ~/.tuerillm were left in place.".into());
    Ok(report)
}

/// At TUI start: register this copy when `tuerillm` is not on PATH yet (the macOS
/// app, an AppImage, a zip or tarball), and make sure `tllm` sits next to an
/// install this module made. Returns what to tell the person, if anything.
pub fn auto_register() -> Option<String> {
    let exe = canon(&std::env::current_exe().ok()?);
    if is_dev_build(&exe) {
        return None;
    }
    let receipt = read_receipt();
    if receipt.as_ref().is_some_and(|r| r.declined) {
        return None;
    }
    if let Some(found) = which("tuerillm") {
        // Ours: keep the short name (an update or an older install may lack it).
        let dir = found.parent()?.to_path_buf();
        if receipt.as_ref().is_some_and(|r| canon(&r.bin_dir) == canon(&dir)) && !alias_path(&dir).exists() {
            let mut ignored = Vec::new();
            if let Ok(Some(p)) = ensure_alias(&dir, &mut ignored) {
                return Some(format!("Added the short name `tllm` ({}).", p.display()));
            }
        }
        return None;
    }
    match install(&InstallArgs::default()) {
        Ok(_) => Some(format!(
            "Registered TueriLLM as a command: `tuerillm` and `tllm` are in {}. Open a new terminal to use them \
             (`tuerillm uninstall` undoes this).",
            read_receipt().map(|r| r.bin_dir).unwrap_or_else(default_bin_dir).display()
        )),
        Err(e) => Some(format!("Could not add tuerillm to PATH: {e:#}. Run `tuerillm install` to retry.")),
    }
}

/// The copy `tuerillm install` made, while it is still there.
pub fn registered_binary() -> Option<PathBuf> {
    read_receipt().filter(|r| !r.declined && r.binary.is_file()).map(|r| r.binary)
}

/// `tuerillm install`.
pub fn run_install(a: InstallArgs) -> Result<()> {
    for line in install(&a)? {
        println!("  {line}");
    }
    Ok(())
}

/// `tuerillm uninstall`.
pub fn run_uninstall() -> Result<()> {
    if std::env::current_exe().is_ok_and(|e| e.starts_with("/usr/bin") || e.starts_with("/usr/local/tuerillm")) {
        bail!("this TueriLLM came from a package; remove it with your package manager (apt/dnf remove tuerillm, or sudo /usr/local/tuerillm/uninstall.sh on macOS)");
    }
    for line in uninstall()? {
        println!("  {line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_is_written_once_refreshed_in_place_and_removed() {
        let dir = std::env::temp_dir().join(format!("tllm-install-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rc = dir.join(".bashrc");
        std::fs::write(&rc, "alias ll='ls -l'\n").unwrap();
        let bin = PathBuf::from("/opt/x/bin");
        assert!(write_block(&rc, &block_for(&bin, false)).unwrap());
        assert!(!write_block(&rc, &block_for(&bin, false)).unwrap(), "idempotent");
        let text = std::fs::read_to_string(&rc).unwrap();
        assert_eq!(text.matches(MARK_BEGIN).count(), 1);
        assert!(text.starts_with("alias ll='ls -l'\n"));
        assert!(text.contains("export PATH=\"/opt/x/bin:$PATH\""));
        // A different folder replaces the block rather than adding a second.
        assert!(write_block(&rc, &block_for(Path::new("/opt/y/bin"), false)).unwrap());
        let text = std::fs::read_to_string(&rc).unwrap();
        assert_eq!(text.matches(MARK_BEGIN).count(), 1);
        assert!(!text.contains("/opt/x/bin"));
        assert_eq!(strip_block(&text).trim_end(), "alias ll='ls -l'");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fish_block_uses_fish_syntax() {
        let b = block_for(Path::new("/opt/x/bin"), true);
        assert!(b.contains("set -gx PATH \"/opt/x/bin\" $PATH"));
    }

    #[test]
    fn dev_builds_are_never_auto_registered() {
        assert!(is_dev_build(Path::new("/home/u/repos/tuerillm/target/debug/tuerillm")));
        assert!(is_dev_build(Path::new("/home/u/repos/tuerillm/target/release/tuerillm")));
        if std::env::var_os("CARGO").is_none() {
            assert!(!is_dev_build(Path::new("/Applications/TueriLLM.app/Contents/Resources/tuerillm")));
        }
    }

    #[cfg(unix)]
    #[test]
    fn alias_links_to_tuerillm_and_respects_foreign_files() {
        let dir = std::env::temp_dir().join(format!("tllm-alias-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut report = Vec::new();
        let p = ensure_alias(&dir, &mut report).unwrap().expect("linked");
        assert_eq!(std::fs::read_link(&p).unwrap(), PathBuf::from("tuerillm"));
        assert!(alias_is_ours(&p));
        // Someone else's tllm is left alone.
        std::fs::remove_file(&p).unwrap();
        std::fs::write(&p, "#!/bin/sh\necho other\n").unwrap();
        assert!(ensure_alias(&dir, &mut report).unwrap().is_none());
        assert!(report.last().unwrap().contains("not TueriLLM's"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn windows_shim_runs_the_exe_next_to_it() {
        let s = windows_shim();
        assert!(s.contains("\"%~dp0tuerillm.exe\" %*"));
        assert!(s.contains(SHIM_OWNER));
    }
}
