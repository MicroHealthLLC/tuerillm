//! `tuerillm uninstall` (alias `tllm uninstall`): remove TueriLLM completely, whatever way it
//! was installed: `tuerillm install`, the macOS .pkg / .app, a deb or rpm, an AppImage, or the
//! Windows zip / `install.ps1`.
//!
//! The work is split so it can be tested against a temp tree:
//! - [`Env`]: where things live (home, system root, PATH, OS). Real runs use [`Env::detect`].
//! - [`discover`]: every TueriLLM item found under an `Env`, with its size.
//! - [`execute`]: removes the items. Anything that needs root is removed by re-running this
//!   binary through `sudo` with `--remove-paths` (which re-validates each path), or by the
//!   package manager for a deb/rpm.
//!
//! Safety rule: nothing is deleted unless [`path_is_ours`] accepts it (the name says TueriLLM,
//! or it sits inside a TueriLLM folder, or it is a model folder holding a TueriLLM manifest).

use std::collections::HashSet;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use clap::Args;

use crate::install::{self, MARK_BEGIN};

const SHIM_OWNER: &str = "rem TueriLLM short name.";
const PKG_ID: &str = "com.microhealth.tuerillm";

#[derive(Args, Debug, Default, Clone)]
pub struct UninstallArgs {
    /// Do not ask: remove everything listed
    #[arg(short = 'y', long)]
    pub yes: bool,
    /// Keep downloaded models (everything else is removed)
    #[arg(long)]
    pub keep_models: bool,
    /// Only list what would be removed
    #[arg(long)]
    pub dry_run: bool,
    /// Internal: remove exactly these TueriLLM paths (used when re-run through sudo)
    #[arg(long, hide = true, num_args = 1.., value_name = "PATH")]
    pub remove_paths: Vec<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Os {
    Linux,
    Mac,
    Windows,
}

/// Where things live. Real runs: [`Env::detect`]; tests build one over a temp tree.
pub struct Env {
    pub os: Os,
    pub home: PathBuf,
    /// `/` for real runs; system paths (`/usr/local/tuerillm`, `/etc/tuerillm`) are joined onto it.
    pub root: PathBuf,
    pub path_dirs: Vec<PathBuf>,
    pub appimage: Option<PathBuf>,
    pub models_dir: PathBuf,
    pub extra_config_dirs: Vec<PathBuf>,
    pub bin_dirs: Vec<PathBuf>,
    pub rc_files: Vec<PathBuf>,
    pub running_exe: Option<PathBuf>,
    pub keep_models: bool,
    /// Which deb/rpm owns a file: `(manager, package)`. `None` for "no package".
    pub owner: fn(&Path) -> Option<(&'static str, String)>,
    pub appdata: PathBuf,
    pub local_appdata: PathBuf,
    pub program_files: PathBuf,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Remove,
    /// Take the `# >>> tuerillm >>>` block out of a shell rc file.
    RcBlock,
    /// Remove this folder from the Windows user Path.
    WinPath,
    /// Remove the Windows "Apps & features" entry.
    WinRegistry,
    /// `apt-get remove|purge` / `dnf remove` of a package.
    Package {
        manager: &'static str,
        name: String,
        purge: bool,
    },
    /// `pkgutil --forget` of the macOS pkg receipt.
    ForgetPkg,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub label: String,
    pub path: PathBuf,
    pub action: Action,
    pub size: u64,
    pub models: bool,
    /// Outside the user's home: may need root.
    pub system: bool,
    /// After removing, delete now-empty parents up to (not including) this folder.
    pub prune_to: Option<PathBuf>,
}

#[derive(Default, Debug)]
pub struct Plan {
    pub items: Vec<Item>,
    /// Things to tell the person that are not removals.
    pub notes: Vec<String>,
}

impl Plan {
    pub fn total(&self) -> u64 {
        self.items.iter().map(|i| i.size).sum()
    }
    pub fn model_bytes(&self) -> u64 {
        self.items.iter().filter(|i| i.models).map(|i| i.size).sum()
    }
}

// ── Safety ─────────────────────────────────────────────────────────────────

fn name_ok(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("tuerillm") || matches!(l.as_str(), "tllm" | "tllm.cmd" | "tllm.exe")
}

fn is_model_dir(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.is_dir())
        && std::fs::read_dir(p).is_ok_and(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.starts_with("tuerillm-manifest-") && n.ends_with(".json")
            })
        })
}

fn link_target_ok(p: &Path) -> bool {
    std::fs::read_link(p).is_ok_and(|t| t.components().any(|c| name_ok(&c.as_os_str().to_string_lossy())))
}

/// True when `p` may be deleted by an uninstall: absolute, no `..`, not a top-level folder, and
/// it is TueriLLM's (by its own name, a TueriLLM folder above it, or a model folder).
pub fn path_is_ours(p: &Path) -> bool {
    if !p.is_absolute() || p.components().any(|c| matches!(c, Component::ParentDir | Component::CurDir)) {
        return false;
    }
    let comps: Vec<String> = p.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    if comps.len() < 3 {
        return false;
    }
    let own = comps.last().map(String::as_str).unwrap_or("");
    let is_link = std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink());
    if is_link {
        // Removing a link never touches its target, but a link that merely is *called* tllm must
        // point at TueriLLM.
        return name_ok(own) && (own.to_ascii_lowercase().contains("tuerillm") || link_target_ok(p));
    }
    name_ok(own) || comps[1..comps.len() - 1].iter().any(|c| name_ok(c)) || is_model_dir(p)
}

// ── Sizes and names ────────────────────────────────────────────────────────

pub fn size_of(p: &Path) -> u64 {
    let Ok(m) = std::fs::symlink_metadata(p) else { return 0 };
    if m.is_dir() {
        std::fs::read_dir(p).map(|rd| rd.flatten().map(|e| size_of(&e.path())).sum()).unwrap_or(0)
    } else {
        m.len()
    }
}

pub fn human(n: u64) -> String {
    const U: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", U[i])
    }
}

fn exists(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok()
}

fn children(dir: &Path, pred: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().filter(|e| pred(&e.file_name().to_string_lossy())).map(|e| e.path()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn canon(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

// ── Discovery ──────────────────────────────────────────────────────────────

struct Builder<'a> {
    env: &'a Env,
    plan: Plan,
    seen: HashSet<PathBuf>,
}

impl Builder<'_> {
    fn sys(&self, abs: &str) -> PathBuf {
        self.env.root.join(abs.trim_start_matches('/'))
    }

    fn is_system(&self, p: &Path) -> bool {
        !p.starts_with(&self.env.home)
            && (self.env.local_appdata.as_os_str().is_empty() || !p.starts_with(&self.env.local_appdata))
            && (self.env.appdata.as_os_str().is_empty() || !p.starts_with(&self.env.appdata))
    }

    fn add(&mut self, label: &str, path: PathBuf, models: bool) {
        if !exists(&path) || !path_is_ours(&path) || !self.seen.insert(path.clone()) {
            return;
        }
        let size = size_of(&path);
        let system = self.is_system(&path);
        self.plan.items.push(Item {
            label: label.to_owned(),
            path,
            action: Action::Remove,
            size,
            models,
            system,
            prune_to: None,
        });
    }

    fn add_all(&mut self, label: &str, paths: Vec<PathBuf>) {
        for p in paths {
            self.add(label, p, false);
        }
    }

    fn special(&mut self, label: String, path: PathBuf, action: Action) {
        let system = self.is_system(&path);
        self.plan.items.push(Item { label, path, action, size: 0, models: false, system, prune_to: None });
    }

    fn alias_is_ours(&self, p: &Path) -> bool {
        if std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
            return link_target_ok(p);
        }
        if std::fs::metadata(p).is_ok_and(|m| m.len() < 4096)
            && std::fs::read_to_string(p).is_ok_and(|t| t.contains(SHIM_OWNER))
        {
            return true;
        }
        // A copy rather than a link: ours when a `tuerillm` of the same size sits beside it.
        let dir = p.parent().unwrap_or(Path::new("/"));
        let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX);
        ["tuerillm", "tuerillm.exe"].iter().any(|n| std::fs::metadata(dir.join(n)).is_ok_and(|m| m.len() == len))
    }

    fn binaries(&mut self) {
        let mut dirs: Vec<PathBuf> = self.env.bin_dirs.clone();
        dirs.extend(self.env.path_dirs.iter().cloned());
        let mut done = HashSet::new();
        let names = ["tuerillm", "tuerillm.exe", "tllm", "tllm.cmd", "tllm.exe"];
        let mut pkg_paths: Vec<PathBuf> = Vec::new();
        let mut pkg: Option<(&'static str, String)> = None;
        let (usr, bin) = (self.sys("/usr"), self.sys("/bin"));
        for dir in dirs {
            if !done.insert(dir.clone()) {
                continue;
            }
            for n in names {
                let p = dir.join(n);
                if !exists(&p) {
                    continue;
                }
                let parts: Vec<String> = p.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                if parts.windows(2).any(|w| w[0] == "target" && matches!(w[1].as_str(), "debug" | "release" | "fast")) {
                    continue; // a development build
                }
                if n.starts_with("tllm") && !self.alias_is_ours(&p) {
                    self.plan.notes.push(format!("{} is not TueriLLM's; left alone.", p.display()));
                    continue;
                }
                if self.env.os == Os::Linux && (p.starts_with(&usr) || p.starts_with(&bin)) {
                    if let Some(o) = (self.env.owner)(&p) {
                        pkg_paths.push(p.clone());
                        pkg = Some(o);
                        continue;
                    }
                }
                if let Ok(t) = std::fs::read_link(&p) {
                    let t = t.to_string_lossy();
                    if t.contains("/Cellar/") || t.contains("/homebrew/") {
                        self.plan.notes.push(format!(
                            "{} is managed by Homebrew; run `brew uninstall tuerillm` to remove it.",
                            p.display()
                        ));
                        continue;
                    }
                }
                self.add("command", p, false);
            }
        }
        if let Some((manager, name)) = pkg {
            let list = pkg_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
            let purge = manager == "apt" && !self.env.keep_models;
            let size = pkg_paths.iter().map(|p| size_of(p)).sum();
            self.plan.items.push(Item {
                label: format!("package `{name}` ({manager}): {list}, its service, completions and docs"),
                path: pkg_paths[0].clone(),
                action: Action::Package { manager, name, purge },
                size,
                models: false,
                system: true,
                prune_to: None,
            });
        }
    }

    fn shell(&mut self) {
        if self.env.os == Os::Windows {
            return;
        }
        let home = self.env.home.clone();
        let mut rcs: Vec<PathBuf> = self.env.rc_files.clone();
        for n in [".bashrc", ".bash_profile", ".profile", ".zshrc", ".zprofile", ".zshenv"] {
            rcs.push(home.join(n));
        }
        let mut seen = HashSet::new();
        for f in rcs {
            if seen.insert(f.clone()) && std::fs::read_to_string(&f).is_ok_and(|t| t.contains(MARK_BEGIN)) {
                self.special(format!("PATH block in {}", f.display()), f, Action::RcBlock);
            }
        }
        self.add("PATH block (fish)", home.join(".config/fish/conf.d/tuerillm.fish"), false);
    }

    fn completions_and_desktop(&mut self) {
        let e = self.env;
        if e.os == Os::Windows {
            return;
        }
        let (home, data) = (e.home.clone(), e.home.join(".local/share"));
        for d in [
            data.join("bash-completion/completions"),
            data.join("zsh/site-functions"),
            data.join("fish/vendor_completions.d"),
            home.join(".config/fish/completions"),
            home.join(".zfunc"),
            home.join(".oh-my-zsh/completions"),
        ] {
            self.add_all("shell completion", children(&d, name_ok));
        }
        if e.os == Os::Linux {
            self.add_all("desktop entry", children(&data.join("applications"), name_ok));
            self.add_all("autostart entry", children(&home.join(".config/autostart"), name_ok));
            self.add_all("icon", children(&data.join("pixmaps"), name_ok));
            for sz in children(&data.join("icons/hicolor"), |_| true) {
                self.add_all("icon", children(&sz.join("apps"), name_ok));
            }
            if let Some(a) = e.appimage.clone() {
                self.add("AppImage", a, false);
            }
            for d in [home.join("Applications"), home.join(".local/bin"), home.join("bin"), home.join("Downloads")] {
                self.add_all("AppImage", children(&d, |n| name_ok(n) && n.to_ascii_lowercase().ends_with(".appimage")));
            }
        }
    }

    fn user_dirs(&mut self) {
        let e = self.env;
        let home = e.home.clone();
        let mut dirs =
            vec![home.join(".config/tuerillm"), home.join(".local/share/tuerillm"), home.join(".cache/tuerillm")];
        dirs.extend(e.extra_config_dirs.iter().cloned());
        for d in dirs {
            self.add("settings and generated TLS certificates", d, false);
        }
        match e.os {
            Os::Mac => {
                for sub in [
                    "Application Support",
                    "Preferences",
                    "Caches",
                    "Logs",
                    "Saved Application State",
                    "HTTPStorages",
                    "WebKit",
                ] {
                    self.add_all("macOS app data", children(&home.join("Library").join(sub), name_ok));
                }
                self.add("app bundle", home.join("Applications/TueriLLM.app"), false);
                let sys_app = self.sys("/Applications/TueriLLM.app");
                self.add("app bundle", sys_app, false);
            }
            Os::Windows => {
                for base in [&e.appdata, &e.local_appdata] {
                    if !base.as_os_str().is_empty() {
                        self.add("settings and data", base.join("TueriLLM"), false);
                    }
                }
                if !e.local_appdata.as_os_str().is_empty() {
                    self.add("program folder", e.local_appdata.join("Programs").join("TueriLLM"), false);
                }
                if !e.program_files.as_os_str().is_empty() {
                    self.add("program folder", e.program_files.join("TueriLLM"), false);
                }
                if !e.appdata.as_os_str().is_empty() {
                    let sm = e.appdata.join("Microsoft/Windows/Start Menu/Programs");
                    self.add_all("Start menu shortcut", children(&sm, name_ok));
                }
                self.add_all("desktop shortcut", children(&home.join("Desktop"), name_ok));
                for d in e.bin_dirs.iter().filter(|d| exists(d)) {
                    self.special(format!("{} in your user Path", d.display()), d.clone(), Action::WinPath);
                }
                self.special("Apps & features entry".into(), PathBuf::from("HKCU\\TueriLLM"), Action::WinRegistry);
            }
            Os::Linux => {}
        }
    }

    fn data_dir(&mut self) {
        let e = self.env;
        let data = e.home.join(".tuerillm");
        let Ok(meta) = std::fs::symlink_metadata(&data) else { return };
        let models_inside = canon(&e.models_dir).starts_with(canon(&data));
        if meta.file_type().is_symlink() {
            // The link first, then what it points at when that is TueriLLM's.
            self.add("data folder (link)", data.clone(), false);
            let target = canon(&data);
            if path_is_ours(&target) {
                self.add("data folder", target, models_inside && !e.keep_models);
            } else {
                self.plan.notes.push(format!(
                    "{} points to {}, which is not a TueriLLM folder; only the link is removed.",
                    data.display(),
                    target.display()
                ));
            }
            return;
        }
        let mut listed = 0u64;
        for c in children(&data, |_| true) {
            let name = c.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let is_models = canon(&c) == canon(&e.models_dir);
            if is_models && e.keep_models {
                continue;
            }
            let label = match name.as_str() {
                "install.json" => "install receipt",
                "update-check.json" => "update-check cache",
                "desktop-session.json" => "desktop session and JWT secret",
                "models" => "downloaded models",
                n if n.ends_with(".log") => "log",
                _ => "TueriLLM data",
            };
            listed += size_of(&c);
            self.add(label, c, is_models);
        }
        if !e.keep_models {
            let rest = size_of(&data).saturating_sub(listed);
            self.add("the data folder itself", data.clone(), false);
            if let Some(i) = self.plan.items.iter_mut().find(|i| i.path == data) {
                i.size = rest;
            }
        }
    }

    fn custom_models(&mut self) {
        let e = self.env;
        let m = e.models_dir.clone();
        if e.keep_models || canon(&m).starts_with(canon(&e.home.join(".tuerillm"))) || !m.is_dir() {
            return;
        }
        // <models>/<owner>/<repo>/<revision>/tuerillm-manifest-*.json
        for owner in children(&m, |_| true) {
            for repo in children(&owner, |_| true) {
                for rev in children(&repo, |_| true) {
                    if !is_model_dir(&rev) {
                        continue;
                    }
                    let label = format!(
                        "model {}/{}",
                        owner.file_name().unwrap_or_default().to_string_lossy(),
                        repo.file_name().unwrap_or_default().to_string_lossy()
                    );
                    self.add(&label, rev.clone(), true);
                    if let Some(i) = self.plan.items.iter_mut().find(|i| i.path == rev) {
                        i.prune_to = Some(m.clone());
                    }
                }
            }
        }
    }

    fn system(&mut self) {
        let e = self.env;
        match e.os {
            Os::Mac => {
                let prefix = self.sys("/usr/local/tuerillm");
                if !exists(&prefix) {
                    return;
                }
                self.add("pkg install (binary, completions, uninstaller)", prefix.clone(), false);
                for l in [
                    "/usr/local/bin/tuerillm",
                    "/usr/local/bin/tllm",
                    "/usr/local/share/zsh/site-functions/_tuerillm",
                    "/usr/local/etc/bash_completion.d/tuerillm",
                    "/usr/local/share/fish/vendor_completions.d/tuerillm.fish",
                ] {
                    let p = self.sys(l);
                    self.add("pkg link", p, false);
                }
                self.special("macOS installer receipt".into(), prefix, Action::ForgetPkg);
            }
            Os::Linux => {
                let packaged = self.plan.items.iter().any(|i| matches!(i.action, Action::Package { .. }));
                for n in ["tuerillm", "tllm"] {
                    let p = self.sys("/usr/local/bin").join(n);
                    self.add("command", p, false);
                }
                if !packaged {
                    for (label, p) in [
                        ("command", "/usr/bin/tuerillm"),
                        ("command", "/usr/bin/tllm"),
                        ("systemd service", "/usr/lib/systemd/system/tuerillm.service"),
                        ("systemd service", "/etc/systemd/system/tuerillm.service"),
                        ("docs", "/usr/share/doc/tuerillm"),
                        ("completion", "/usr/share/bash-completion/completions/tuerillm"),
                        ("completion", "/usr/share/zsh/site-functions/_tuerillm"),
                        ("completion", "/usr/share/fish/vendor_completions.d/tuerillm.fish"),
                        ("desktop entry", "/usr/share/applications/tuerillm.desktop"),
                        ("icon", "/usr/share/icons/hicolor/scalable/apps/tuerillm.svg"),
                    ] {
                        let p = self.sys(p);
                        self.add(label, p, false);
                    }
                }
                // Left behind by a package removal: the system settings and the service's models.
                let etc = self.sys("/etc/tuerillm");
                self.add("system settings", etc, false);
                if !e.keep_models {
                    let var = self.sys("/var/lib/tuerillm");
                    self.add("service data and models", var, true);
                }
            }
            Os::Windows => {}
        }
    }
}

/// Everything TueriLLM put on this computer that `env` can see.
pub fn discover(env: &Env) -> Plan {
    let mut b = Builder { env, plan: Plan::default(), seen: HashSet::new() };
    b.binaries();
    b.shell();
    b.completions_and_desktop();
    b.user_dirs();
    b.data_dir();
    b.custom_models();
    b.system();
    // System paths first (they need root), the package manager last.
    b.plan.items.sort_by_key(|i| (matches!(i.action, Action::Package { .. }), !i.system));
    b.plan
}

// ── Environment ────────────────────────────────────────────────────────────

fn package_owner(p: &Path) -> Option<(&'static str, String)> {
    let run = |cmd: &str, args: &[&str]| {
        std::process::Command::new(cmd)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
    };
    let ps = p.to_string_lossy();
    if let Some(out) = run("dpkg", &["-S", &ps]) {
        let name = out.split(':').next()?.trim().to_owned();
        return (name == "tuerillm").then_some(("apt", name));
    }
    let name = run("rpm", &["-qf", "--qf", "%{NAME}", &ps])?;
    let manager = if install::which("dnf").is_some() {
        "dnf"
    } else if install::which("yum").is_some() {
        "yum"
    } else if install::which("zypper").is_some() {
        "zypper"
    } else {
        "rpm"
    };
    (name == "tuerillm").then_some((manager, name))
}

fn env_path(k: &str) -> PathBuf {
    std::env::var_os(k).map(PathBuf::from).unwrap_or_default()
}

impl Env {
    pub fn detect(keep_models: bool) -> Env {
        let home = install::user_home();
        let os = if cfg!(windows) {
            Os::Windows
        } else if cfg!(target_os = "macos") {
            Os::Mac
        } else {
            Os::Linux
        };
        let loaded = tllm_core::config::Config::load(None).ok();
        let models_dir =
            loaded.as_ref().map(|l| l.config.cache_dir()).unwrap_or_else(tllm_core::config::default_cache_dir);
        let mut extra_config_dirs = Vec::new();
        if let Some(dir) =
            loaded.as_ref().and_then(|l| l.file.as_ref()).and_then(|f| canon(f).parent().map(Path::to_path_buf))
        {
            if dir.file_name().is_some_and(|n| name_ok(&n.to_string_lossy())) {
                extra_config_dirs.push(dir);
            }
        }
        if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
            extra_config_dirs.push(PathBuf::from(x).join("tuerillm"));
        }
        let mut bin_dirs = vec![install::default_bin_dir()];
        let mut rc_files = Vec::new();
        if let Some(r) = install::read_receipt() {
            bin_dirs.push(r.bin_dir);
            rc_files.extend(r.rc_files);
        }
        Env {
            os,
            home,
            root: PathBuf::from(if cfg!(windows) { "C:\\" } else { "/" }),
            path_dirs: std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default(),
            appimage: std::env::var_os("APPIMAGE").map(PathBuf::from),
            models_dir,
            extra_config_dirs,
            bin_dirs,
            rc_files,
            // noopengrep: mh.opengrep.rust.lang.security.current-exe.current-exe — identifies running executable so uninstall can skip/warn before removing it
            running_exe: std::env::current_exe().ok().map(|p| canon(&p)),
            keep_models,
            owner: package_owner,
            appdata: env_path("APPDATA"),
            local_appdata: env_path("LOCALAPPDATA"),
            program_files: env_path("ProgramFiles"),
        }
    }
}

// ── Removal ────────────────────────────────────────────────────────────────

fn strip_rc(file: &Path) -> std::io::Result<()> {
    let text = std::fs::read_to_string(file)?;
    let stripped = install::strip_block(&text);
    if stripped != text {
        let body = stripped.trim_end_matches('\n');
        std::fs::write(file, if body.is_empty() { String::new() } else { format!("{body}\n") })?;
    }
    Ok(())
}

/// Delete a file, link or folder (a link is unlinked, never followed). Missing is fine.
pub fn remove_path(p: &Path) -> std::io::Result<()> {
    if !path_is_ours(p) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to remove {}: not a TueriLLM path", p.display()),
        ));
    }
    let Ok(m) = std::fs::symlink_metadata(p) else { return Ok(()) };
    if m.is_dir() {
        std::fs::remove_dir_all(p)
    } else {
        std::fs::remove_file(p).or_else(|e| if cfg!(windows) { std::fs::remove_dir(p) } else { Err(e) })
    }
}

fn prune(from: &Path, stop: &Path) {
    let mut cur = from.parent().map(Path::to_path_buf);
    while let Some(c) = cur {
        if !c.starts_with(stop) || c == stop || std::fs::remove_dir(&c).is_err() {
            break;
        }
        cur = c.parent().map(Path::to_path_buf);
    }
}

#[derive(Default, Debug)]
pub struct Outcome {
    pub removed: Vec<String>,
    pub failed: Vec<(String, String)>,
    /// Permission denied: needs root.
    pub elevate: Vec<PathBuf>,
    pub forget_pkg: bool,
    pub packages: Vec<(&'static str, String, bool)>,
    /// Windows: files in use (the running exe), deleted after this process exits.
    pub deferred: Vec<PathBuf>,
}

/// Remove the items that can be removed as this user; collect the rest in the outcome.
/// `only_system`: `Some(true)` for system items only, `Some(false)` for the user's own.
pub fn execute(env: &Env, plan: &Plan, only_system: Option<bool>) -> Outcome {
    let mut out = Outcome::default();
    for item in &plan.items {
        if only_system.is_some_and(|s| s != item.system) {
            continue;
        }
        let shown = item.path.display().to_string();
        let r: std::io::Result<()> = match &item.action {
            Action::Remove => remove_path(&item.path).inspect(|_| {
                if let Some(stop) = &item.prune_to {
                    prune(&item.path, stop);
                }
            }),
            Action::RcBlock => strip_rc(&item.path),
            Action::WinPath => windows_path(&item.path),
            Action::WinRegistry => windows_registry(),
            Action::ForgetPkg => {
                out.forget_pkg = true;
                continue;
            }
            Action::Package { manager, name, purge } => {
                out.packages.push((manager, name.clone(), *purge));
                continue;
            }
        };
        match r {
            Ok(()) => out.removed.push(shown),
            Err(e)
                if e.kind() == std::io::ErrorKind::PermissionDenied && cfg!(unix) && item.action == Action::Remove =>
            {
                out.elevate.push(item.path.clone())
            }
            Err(_) if cfg!(windows) && env.running_exe.as_ref().is_some_and(|x| x.starts_with(&item.path)) => {
                out.deferred.push(item.path.clone());
            }
            Err(e) => out.failed.push((shown, e.to_string())),
        }
    }
    out
}

#[cfg(windows)]
fn windows_path(dir: &Path) -> std::io::Result<()> {
    install::windows_user_path(dir, true).map(|_| ()).map_err(std::io::Error::other)
}
#[cfg(not(windows))]
fn windows_path(_: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(windows)]
fn windows_registry() -> std::io::Result<()> {
    let _ = std::process::Command::new("reg").args(["delete", install::WINDOWS_UNINSTALL_KEY, "/f"]).output();
    Ok(())
}
#[cfg(not(windows))]
fn windows_registry() -> std::io::Result<()> {
    Ok(())
}

/// Windows: remove what is still in use once this process has exited.
#[cfg(windows)]
fn delete_after_exit(paths: &[PathBuf]) {
    use std::os::windows::process::CommandExt;
    let mut cmd = String::from("/C ping -n 3 127.0.0.1 >nul");
    for p in paths {
        let q = p.display();
        if p.is_dir() {
            cmd.push_str(&format!(" & rmdir /s /q \"{q}\""));
        } else {
            cmd.push_str(&format!(" & del /f /q \"{q}\""));
        }
    }
    // CREATE_NO_WINDOW | DETACHED_PROCESS
    let _ = std::process::Command::new("cmd").raw_arg(cmd).creation_flags(0x0800_0000 | 0x0000_0008).spawn();
}
#[cfg(not(windows))]
fn delete_after_exit(_: &[PathBuf]) {}

fn is_root() -> bool {
    cfg!(unix)
        && std::process::Command::new("id")
            .arg("-u")
            .output()
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "0")
}

/// Run a command as root (through sudo unless already root), showing it first.
fn run_privileged(args: &[String]) -> bool {
    let mut full: Vec<String> = Vec::new();
    if !is_root() {
        if install::which("sudo").is_none() {
            println!("  sudo is not available. As an administrator, run: {}", args.join(" "));
            return false;
        }
        full.push("sudo".into());
    }
    full.extend(args.iter().cloned());
    println!("  $ {}", full.join(" "));
    std::process::Command::new(&full[0]).args(&full[1..]).status().is_ok_and(|s| s.success())
}

fn package_command(manager: &str, name: &str, purge: bool) -> Vec<String> {
    let v: &[&str] = match manager {
        "apt" if purge => &["apt-get", "purge", "-y"],
        "apt" => &["apt-get", "remove", "-y"],
        "dnf" => &["dnf", "remove", "-y"],
        "yum" => &["yum", "remove", "-y"],
        "zypper" => &["zypper", "--non-interactive", "remove"],
        _ => &["rpm", "-e"],
    };
    v.iter().map(|s| (*s).to_owned()).chain([name.to_owned()]).collect()
}

fn stop_servers() {
    use crate::screen::monitor::{is_tuerillm_process, terminate, tuerillm_server_pids};
    let pids = tuerillm_server_pids();
    for pid in &pids {
        println!("  Stopping the TueriLLM server (pid {pid})...");
        let _ = terminate(*pid);
    }
    let deadline = Instant::now() + Duration::from_secs(40);
    while Instant::now() < deadline && pids.iter().any(|p| is_tuerillm_process(*p)) {
        std::thread::sleep(Duration::from_millis(250));
    }
}

// ── Output ─────────────────────────────────────────────────────────────────

fn tilde(env: &Env, p: &Path) -> String {
    match p.strip_prefix(&env.home) {
        Ok(r) if !env.home.as_os_str().is_empty() => format!("~/{}", r.display()),
        _ => p.display().to_string(),
    }
}

pub fn render_plan(env: &Env, plan: &Plan) -> String {
    let mut s = String::from("TueriLLM will be removed from this computer:\n\n");
    for i in &plan.items {
        let what = match &i.action {
            Action::Remove => format!("{}  ({})", tilde(env, &i.path), i.label),
            _ => i.label.clone(),
        };
        let size = if i.size > 0 { human(i.size) } else { String::new() };
        s.push_str(&format!("  {size:>10}  {what}{}\n", if i.models { "  [model]" } else { "" }));
    }
    s.push_str(&format!("\n  {:>10}  total", human(plan.total())));
    if plan.model_bytes() > 0 {
        s.push_str(&format!(" ({} of it downloaded models; --keep-models keeps them)", human(plan.model_bytes())));
    }
    s.push('\n');
    for n in &plan.notes {
        s.push_str(&format!("  note: {n}\n"));
    }
    s
}

fn confirm(prompt: &str) -> bool {
    print!("{prompt} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).is_ok()
        && matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

// ── Entry points ───────────────────────────────────────────────────────────

/// `tuerillm uninstall`.
pub fn run(a: UninstallArgs) -> Result<()> {
    run_interactive(a).map(|_| ())
}

/// Like [`run`]; true when something was removed.
pub fn run_interactive(a: UninstallArgs) -> Result<bool> {
    if !a.remove_paths.is_empty() {
        return remove_listed(&a.remove_paths).map(|_| true);
    }
    let env = Env::detect(a.keep_models);
    run_with(&env, &a, std::io::stdin().is_terminal(), &|| confirm("Remove all of this?"), true)
}

/// The whole flow over an `env`: list, ask, stop servers, remove.
pub fn run_with(env: &Env, a: &UninstallArgs, tty: bool, ask: &dyn Fn() -> bool, stop: bool) -> Result<bool> {
    let plan = discover(env);
    if plan.items.is_empty() {
        println!("Nothing to remove: no TueriLLM files were found.");
        for n in &plan.notes {
            println!("  note: {n}");
        }
        return Ok(false);
    }
    print!("{}", render_plan(env, &plan));
    let servers = if stop { crate::screen::monitor::tuerillm_server_pids().len() } else { 0 };
    if servers > 0 {
        println!("  {servers} running TueriLLM server(s) will be stopped first.");
    }
    if a.dry_run {
        println!("\nDry run: nothing was removed.");
        return Ok(false);
    }
    if !a.yes {
        if !tty {
            bail!("not removing anything: stdin is not a terminal. Re-run with --yes to remove the items listed above");
        }
        println!();
        if !ask() {
            println!("Cancelled; nothing was removed.");
            return Ok(false);
        }
    }
    println!();
    if stop {
        stop_servers();
    }
    finish(env, &plan)?;
    Ok(true)
}

fn remove_listed(paths: &[PathBuf]) -> Result<()> {
    let mut bad = 0;
    for p in paths {
        match remove_path(p) {
            Ok(()) => println!("  Removed {}", p.display()),
            Err(e) => {
                bad += 1;
                eprintln!("  {e}");
            }
        }
    }
    if bad > 0 {
        bail!("{bad} path(s) were not removed");
    }
    Ok(())
}

fn finish(env: &Env, plan: &Plan) -> Result<()> {
    // 1. System paths as this user; whatever is denied goes through sudo (this binary is still in place).
    let mut out = execute(env, plan, Some(true));
    if !out.elevate.is_empty() {
        let exe = env.running_exe.clone().unwrap_or_else(|| PathBuf::from("tuerillm"));
        let mut args = vec![exe.display().to_string(), "uninstall".into(), "--remove-paths".into()];
        args.extend(out.elevate.iter().map(|p| p.display().to_string()));
        println!("  Some files need administrator rights.");
        if run_privileged(&args) {
            let done: Vec<String> = out.elevate.drain(..).map(|p| p.display().to_string()).collect();
            out.removed.extend(done);
        } else {
            for p in out.elevate.drain(..) {
                out.failed.push((p.display().to_string(), "needs root; run the command above".into()));
            }
        }
    }
    if out.forget_pkg {
        run_privileged(&["pkgutil".into(), "--forget".into(), PKG_ID.into()]);
    }
    // 2. The user's own files.
    let user = execute(env, plan, Some(false));
    out.removed.extend(user.removed);
    out.failed.extend(user.failed);
    out.deferred.extend(user.deferred);
    // 3. The package manager removes the rest of a deb / rpm install.
    for (manager, name, purge) in &out.packages {
        if !run_privileged(&package_command(manager, name, *purge)) {
            out.failed.push((format!("package {name}"), "the package manager did not finish".into()));
        }
    }
    if !out.deferred.is_empty() {
        delete_after_exit(&out.deferred);
    }
    println!("\nRemoved {} item(s).", out.removed.len());
    for (p, e) in &out.failed {
        println!("  Could not remove {p}: {e}");
    }
    if let Some(exe) = &env.running_exe {
        let listed = plan.items.iter().any(|i| exe.starts_with(&i.path));
        if !listed && !cfg!(windows) && exe.exists() && !install::is_dev_build(exe) {
            println!("  Note: this copy ({}) was not installed by TueriLLM; delete it yourself.", exe.display());
        }
    }
    let left: Vec<PathBuf> = ["tuerillm", "tllm"].iter().filter_map(|n| install::which(n)).collect();
    if left.is_empty() {
        println!(
            "`tuerillm` and `tllm` are gone from PATH. If this shell still finds them, run `hash -r` or open a new terminal."
        );
    } else {
        println!(
            "Still on PATH: {}. Run `hash -r` or open a new terminal; if it remains, remove it by hand.",
            left.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        );
    }
    if out.failed.is_empty() {
        println!("TueriLLM has been removed.");
        Ok(())
    } else {
        bail!("{} item(s) could not be removed", out.failed.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn none(_: &Path) -> Option<(&'static str, String)> {
        None
    }
    #[cfg(unix)]
    fn deb(_: &Path) -> Option<(&'static str, String)> {
        Some(("apt", "tuerillm".into()))
    }

    struct T {
        dir: PathBuf,
    }
    impl T {
        fn new(tag: &str) -> T {
            // noopengrep: mh.opengrep.rust.lang.security.temp-dir.temp-dir — unit test or synthetic test-fixture directory; not used for security-sensitive operations
            let dir = std::env::temp_dir().join(format!("tllm-un-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(dir.join("home")).unwrap();
            fs::create_dir_all(dir.join("root")).unwrap();
            T { dir: canon(&dir) }
        }
        fn home(&self) -> PathBuf {
            self.dir.join("home")
        }
        fn root(&self) -> PathBuf {
            self.dir.join("root")
        }
        fn put(&self, p: PathBuf, body: &str) -> PathBuf {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, body).unwrap();
            p
        }
        fn env(&self, os: Os) -> Env {
            Env {
                os,
                home: self.home(),
                root: self.root(),
                path_dirs: vec![
                    self.home().join(".local/bin"),
                    self.root().join("usr/local/bin"),
                    self.root().join("usr/bin"),
                ],
                appimage: None,
                models_dir: self.home().join(".tuerillm/models"),
                extra_config_dirs: vec![],
                bin_dirs: vec![self.home().join(".local/bin")],
                rc_files: vec![],
                running_exe: None,
                keep_models: false,
                owner: none,
                appdata: self.home().join("AppData/Roaming"),
                local_appdata: self.home().join("AppData/Local"),
                program_files: self.root().join("Program Files"),
            }
        }
    }
    impl Drop for T {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn paths(plan: &Plan) -> Vec<PathBuf> {
        plan.items.iter().map(|i| i.path.clone()).collect()
    }

    #[cfg(unix)]
    fn user_install(t: &T) {
        let bin = t.home().join(".local/bin");
        t.put(bin.join("tuerillm"), "ELF");
        std::os::unix::fs::symlink("tuerillm", bin.join("tllm")).unwrap();
        t.put(t.home().join(".bashrc"), &format!("alias a=b\n{MARK_BEGIN}\nexport PATH=x\n# <<< tuerillm <<<\n"));
        t.put(t.home().join(".tuerillm/install.json"), "{}");
        t.put(t.home().join(".tuerillm/tui-server.log"), "log");
        t.put(t.home().join(".tuerillm/desktop-session.json"), "{}");
        t.put(t.home().join(".tuerillm/models/o/r/main/tuerillm-manifest-q4.json"), "{}");
        t.put(t.home().join(".tuerillm/models/o/r/main/m.gguf"), &"x".repeat(5000));
        t.put(t.home().join(".config/tuerillm/config.toml"), "");
        t.put(t.home().join(".config/tuerillm/tls/cert.pem"), "");
        t.put(t.home().join(".cache/tuerillm/x"), "");
        t.put(t.home().join(".local/share/bash-completion/completions/tuerillm"), "");
        t.put(t.home().join(".local/share/applications/tuerillm.desktop"), "");
        t.put(t.home().join(".local/share/icons/hicolor/scalable/apps/tuerillm.svg"), "");
        t.put(t.home().join("Applications/TueriLLM-1.0-x86_64.AppImage"), "A");
    }

    #[cfg(unix)]
    #[test]
    fn a_user_install_is_found_and_removed_and_nothing_else_is_touched() {
        let t = T::new("user");
        user_install(&t);
        let keep = t.put(t.home().join("Documents/notes.txt"), "mine");
        let other = t.put(t.home().join(".local/bin/othertool"), "x");
        let env = t.env(Os::Linux);
        let plan = discover(&env);
        let p = paths(&plan);
        for want in [
            ".local/bin/tuerillm",
            ".local/bin/tllm",
            ".bashrc",
            ".tuerillm/install.json",
            ".tuerillm/tui-server.log",
            ".tuerillm/desktop-session.json",
            ".tuerillm/models",
            ".config/tuerillm",
            ".cache/tuerillm",
            ".local/share/bash-completion/completions/tuerillm",
            ".local/share/applications/tuerillm.desktop",
            ".local/share/icons/hicolor/scalable/apps/tuerillm.svg",
            "Applications/TueriLLM-1.0-x86_64.AppImage",
        ] {
            assert!(p.iter().any(|x| x.ends_with(want)), "missing {want}: {p:?}");
        }
        assert!(plan.total() > 5000 && plan.model_bytes() >= 5000);
        let out = execute(&env, &plan, None);
        assert!(out.failed.is_empty(), "{:?}", out.failed);
        assert!(!t.home().join(".tuerillm").exists(), "the data folder goes too");
        assert!(!exists(&t.home().join(".local/bin/tllm")));
        assert_eq!(fs::read_to_string(t.home().join(".bashrc")).unwrap(), "alias a=b\n");
        assert!(keep.exists() && other.exists());
    }

    #[cfg(unix)]
    #[test]
    fn keep_models_keeps_only_the_models() {
        let t = T::new("keep");
        user_install(&t);
        let mut env = t.env(Os::Linux);
        env.keep_models = true;
        let plan = discover(&env);
        assert_eq!(plan.model_bytes(), 0);
        let out = execute(&env, &plan, None);
        assert!(out.failed.is_empty());
        assert!(t.home().join(".tuerillm/models/o/r/main/m.gguf").exists());
        assert!(!t.home().join(".tuerillm/install.json").exists());
        assert!(!t.home().join(".tuerillm/tui-server.log").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_models_folder_outside_the_data_dir_loses_only_model_folders() {
        let t = T::new("custom");
        let models = t.dir.join("big/models");
        t.put(models.join("o/r/main/tuerillm-manifest-q4.json"), "{}");
        t.put(models.join("o/r/main/m.gguf"), "xx");
        let stranger = t.put(models.join("photos/me.jpg"), "p");
        let mut env = t.env(Os::Linux);
        env.models_dir = models.clone();
        let plan = discover(&env);
        assert_eq!(plan.items.len(), 1, "{:?}", paths(&plan));
        assert!(plan.items[0].models);
        execute(&env, &plan, None);
        assert!(!models.join("o").exists(), "empty parents are pruned");
        assert!(stranger.exists() && models.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_macos_pkg_and_app_install() {
        let t = T::new("mac");
        let r = t.root();
        t.put(r.join("usr/local/tuerillm/bin/tuerillm"), "ELF");
        t.put(r.join("usr/local/tuerillm/uninstall.sh"), "#!/bin/bash");
        fs::create_dir_all(r.join("usr/local/bin")).unwrap();
        std::os::unix::fs::symlink("/usr/local/tuerillm/bin/tuerillm", r.join("usr/local/bin/tuerillm")).unwrap();
        std::os::unix::fs::symlink("/usr/local/tuerillm/bin/tuerillm", r.join("usr/local/bin/tllm")).unwrap();
        t.put(r.join("Applications/TueriLLM.app/Contents/Resources/tuerillm"), "ELF");
        t.put(t.home().join("Applications/TueriLLM.app/Contents/Info.plist"), "");
        t.put(t.home().join("Library/Application Support/TueriLLM/x"), "");
        t.put(t.home().join("Library/Preferences/com.microhealth.tuerillm.plist"), "");
        t.put(t.home().join("Library/Caches/com.microhealth.tuerillm/c"), "");
        t.put(t.home().join("Library/Preferences/com.apple.finder.plist"), "");
        t.put(t.home().join(".zshrc"), &format!("{MARK_BEGIN}\nx\n# <<< tuerillm <<<\n"));
        let env = t.env(Os::Mac);
        let plan = discover(&env);
        let p = paths(&plan);
        for want in [
            "usr/local/tuerillm",
            "usr/local/bin/tllm",
            "Applications/TueriLLM.app",
            "Library/Application Support/TueriLLM",
            "com.microhealth.tuerillm.plist",
            "Library/Caches/com.microhealth.tuerillm",
            ".zshrc",
        ] {
            assert!(p.iter().any(|x| x.ends_with(want)), "missing {want}: {p:?}");
        }
        assert!(!p.iter().any(|x| x.ends_with("com.apple.finder.plist")));
        assert!(plan.items.iter().any(|i| i.action == Action::ForgetPkg));
        assert!(plan.items.iter().find(|i| i.path.ends_with("usr/local/tuerillm")).unwrap().system);
        // System items come first so root work happens while the binary still exists.
        assert!(plan.items[0].system);
        let out = execute(&env, &plan, None);
        assert!(out.failed.is_empty(), "{:?}", out.failed);
        assert!(!r.join("usr/local/tuerillm").exists() && !r.join("Applications/TueriLLM.app").exists());
        assert!(!exists(&r.join("usr/local/bin/tuerillm")));
        assert!(t.home().join("Library/Preferences/com.apple.finder.plist").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_deb_install_is_one_package_item_plus_leftover_data() {
        let t = T::new("deb");
        let r = t.root();
        t.put(r.join("usr/bin/tuerillm"), "ELF");
        std::os::unix::fs::symlink("/usr/bin/tuerillm", r.join("usr/bin/tllm")).unwrap();
        t.put(r.join("var/lib/tuerillm/models/m"), "x");
        t.put(r.join("etc/tuerillm/config.toml"), "");
        let mut env = t.env(Os::Linux);
        env.owner = deb;
        let plan = discover(&env);
        let pkg: Vec<_> = plan.items.iter().filter(|i| matches!(i.action, Action::Package { .. })).collect();
        assert_eq!(pkg.len(), 1);
        assert_eq!(pkg[0].action, Action::Package { manager: "apt", name: "tuerillm".into(), purge: true });
        assert!(plan.items.last().unwrap().action != Action::Remove, "package manager runs last");
        assert!(plan.items.iter().any(|i| i.path.ends_with("var/lib/tuerillm") && i.models));
        assert!(!plan.items.iter().any(|i| i.path.ends_with("usr/bin/tuerillm") && i.action == Action::Remove));
        assert_eq!(package_command("apt", "tuerillm", true), ["apt-get", "purge", "-y", "tuerillm"]);
        assert_eq!(package_command("dnf", "tuerillm", false), ["dnf", "remove", "-y", "tuerillm"]);
        // --keep-models: remove, not purge, and the service's models stay out of the plan.
        env.keep_models = true;
        let plan = discover(&env);
        assert!(plan
            .items
            .iter()
            .any(|i| i.action == Action::Package { manager: "apt", name: "tuerillm".into(), purge: false }));
        assert!(!plan.items.iter().any(|i| i.path.ends_with("var/lib/tuerillm")));
    }

    #[cfg(unix)]
    #[test]
    fn an_appimage_and_its_menu_entry() {
        let t = T::new("appimage");
        let app = t.put(t.dir.join("dl/TueriLLM-1.0-x86_64.AppImage"), "A");
        t.put(t.home().join(".local/share/applications/appimagekit_abc-TueriLLM.desktop"), "");
        let mut env = t.env(Os::Linux);
        env.appimage = Some(app.clone());
        let p = paths(&discover(&env));
        assert!(p.contains(&app));
        assert!(p.iter().any(|x| x.ends_with("appimagekit_abc-TueriLLM.desktop")));
    }

    #[test]
    fn a_windows_install_lists_folders_path_and_shortcuts() {
        let t = T::new("win");
        let local = t.home().join("AppData/Local");
        let bin = local.join("Programs/TueriLLM/bin");
        t.put(bin.join("tuerillm.exe"), "MZ");
        t.put(bin.join("tllm.cmd"), &format!("@echo off\r\n{SHIM_OWNER} Written by tuerillm install.\r\n"));
        t.put(local.join("TueriLLM/cache"), "c");
        t.put(t.home().join("AppData/Roaming/TueriLLM/settings.toml"), "");
        t.put(t.home().join("AppData/Roaming/Microsoft/Windows/Start Menu/Programs/TueriLLM.lnk"), "");
        let mut env = t.env(Os::Windows);
        env.bin_dirs = vec![bin.clone()];
        env.path_dirs = vec![bin.clone()];
        let plan = discover(&env);
        let p = paths(&plan);
        assert!(p.iter().any(|x| x.ends_with("Programs/TueriLLM")));
        assert!(p.iter().any(|x| x.ends_with("Roaming/TueriLLM")));
        assert!(p.iter().any(|x| x.ends_with("TueriLLM.lnk")));
        assert!(plan.items.iter().any(|i| i.action == Action::WinPath && i.path == bin));
        assert!(plan.items.iter().any(|i| i.action == Action::WinRegistry));
    }

    #[cfg(unix)]
    #[test]
    fn foreign_files_are_never_listed_or_removed() {
        let t = T::new("foreign");
        let bin = t.home().join(".local/bin");
        let theirs = t.put(bin.join("tllm"), "#!/bin/sh\necho other\n");
        let env = t.env(Os::Linux);
        let plan = discover(&env);
        assert!(plan.items.is_empty(), "{:?}", paths(&plan));
        assert!(plan.notes.iter().any(|n| n.contains("not TueriLLM's")));
        assert!(theirs.exists());
        fs::remove_file(&theirs).unwrap();
        std::os::unix::fs::symlink("/usr/bin/python3", bin.join("tllm")).unwrap();
        assert!(!path_is_ours(&bin.join("tllm")));
        for p in [
            t.home(),
            t.home().join("Documents"),
            PathBuf::from("/"),
            PathBuf::from("/usr/bin/ls"),
            PathBuf::from("/tuerillm"),
            t.home().join(".tuerillm/../Documents"),
            PathBuf::from("relative/tuerillm"),
        ] {
            assert!(!path_is_ours(&p), "{}", p.display());
            assert!(remove_path(&p).is_err());
        }
        assert!(t.home().exists());
        assert!(path_is_ours(&t.home().join(".tuerillm")));
        assert!(path_is_ours(&t.home().join(".tuerillm/models/x")));
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_data_dir_removes_the_link_and_its_tuerillm_target() {
        let t = T::new("symdata");
        let target = t.put(t.dir.join("mnt/tuerillm-data/install.json"), "{}");
        std::os::unix::fs::symlink(t.dir.join("mnt/tuerillm-data"), t.home().join(".tuerillm")).unwrap();
        let env = t.env(Os::Linux);
        let plan = discover(&env);
        assert_eq!(plan.items.len(), 2, "{:?}", paths(&plan));
        execute(&env, &plan, None);
        assert!(!target.exists() && !exists(&t.home().join(".tuerillm")));
        // A link to a folder that is not TueriLLM's: only the link goes.
        let other = t.put(t.dir.join("mnt/precious/file"), "keep");
        std::os::unix::fs::symlink(t.dir.join("mnt/precious"), t.home().join(".tuerillm")).unwrap();
        let plan = discover(&env);
        assert!(plan.notes.iter().any(|n| n.contains("not a TueriLLM folder")));
        execute(&env, &plan, None);
        assert!(other.exists() && !exists(&t.home().join(".tuerillm")));
    }

    #[cfg(unix)]
    #[test]
    fn dry_run_and_non_interactive_never_remove_and_yes_does() {
        let t = T::new("flow");
        user_install(&t);
        let env = t.env(Os::Linux);
        let text = render_plan(&env, &discover(&env));
        assert!(text.contains("~/.tuerillm/install.json") && text.contains("total") && text.contains("[model]"));
        let marker = t.home().join(".tuerillm/install.json");

        let dry = UninstallArgs { dry_run: true, ..Default::default() };
        assert!(!run_with(&env, &dry, false, &|| true, false).unwrap());
        assert!(marker.exists(), "dry run removes nothing");

        let plain = UninstallArgs::default();
        assert!(run_with(&env, &plain, false, &|| true, false).is_err(), "no tty and no --yes is an error");
        assert!(marker.exists());

        assert!(!run_with(&env, &plain, true, &|| false, false).unwrap(), "answering no cancels");
        assert!(marker.exists());

        let yes = UninstallArgs { yes: true, ..Default::default() };
        assert!(run_with(&env, &yes, false, &|| false, false).unwrap());
        assert!(!marker.exists() && !t.home().join(".tuerillm").exists());
    }

    #[test]
    fn sizes_read_well() {
        assert_eq!(human(512), "512 B");
        assert_eq!(human(1536), "1.5 KB");
        assert_eq!(human(5 * 1024 * 1024 * 1024), "5.0 GB");
    }
}
