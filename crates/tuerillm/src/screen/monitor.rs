//! THE SYSTEM MONITOR (Monitor ▸ System monitor, `/monitor`): a live panel
//! over the input showing how the machine and the model server are doing —
//! CPU, RAM, each GPU's load and memory, the server process, and the server's
//! own counters (streams running and waiting, KV cache use, generation and
//! prefill tok/s), with a short history as sparklines.
//!
//! [`Sampler`] gathers one [`Sample`] a second off the screen's thread (plain
//! OS sources: `/proc` and sysfs on Linux, `ps`, `sysctl`/`vm_stat` and
//! `ioreg` on macOS, `nvidia-smi` where it exists); [`Panel`] keeps the
//! newest sample and the history and lays it out as rows. Nothing here draws.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use ratatui::style::{Modifier, Style};
use serde_json::Value;

use super::state::{Row, Theme};

/// Samples kept for the sparklines.
pub const HISTORY: usize = 40;

/// One GPU's load and memory, as far as the OS reports it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuSample {
    pub name: String,
    pub util: Option<f32>,
    pub mem_used: Option<u64>,
    pub mem_total: Option<u64>,
}

/// The model server's own counters, as rates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ServerSample {
    pub running: u64,
    pub waiting: u64,
    pub kv_usage: f64,
    pub gen_tps: f64,
    pub prompt_tps: f64,
    pub uptime_secs: u64,
    /// What the engine runs on, one per loaded model (from the status `engine` report).
    pub engine: Vec<EngineReport>,
}

/// Where a model's weights sit and which compute path it takes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineReport {
    pub device: String,
    pub path: String,
    pub gpu_bytes: u64,
    pub ram_bytes: u64,
    pub ssd_bytes: u64,
    pub note: String,
    /// Bytes of the GGUF mapped as GPU buffers (file views), 0 when the weights are tiered.
    pub mapped_bytes: u64,
    /// MoE layers that still compute experts on the CPU.
    pub cpu_layers: u64,
    /// Routed expert uses on MoE layers larger than VRAM: (already on GPU, copied to GPU, on CPU).
    pub experts: Option<(u64, u64, u64)>,
    /// GPU-only residency counters (stalls, CPU-computed layers/experts); `None` when nothing is split.
    pub residency: Option<Residency>,
}

/// Prediction-driven residency counters since the model loaded (from the status `residency` report).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Residency {
    /// Residency plan ("all resident" / "experts streamed (arena N slots, predicted)").
    pub plan: String,
    pub tokens: u64,
    /// Times the GPU waited on an upload (expert copy or streamed dense layer) and the host time of those waits.
    pub stalls: u64,
    pub stall_ms: f64,
    /// Experts / layers computed on the CPU (target 0).
    pub cpu_experts: u64,
    pub cpu_layers: u64,
}

impl Residency {
    /// `stalls 0.40/tok (1.2 ms/tok) · CPU layers 0 · CPU experts 0`.
    pub fn summary(&self) -> String {
        let tok = self.tokens.max(1) as f64;
        format!(
            "stalls {:.2}/tok ({:.1} ms/tok) · CPU layers {} · CPU experts {}",
            self.stalls as f64 / tok,
            self.stall_ms / tok,
            self.cpu_layers,
            self.cpu_experts
        )
    }
}

/// One reading of everything.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sample {
    pub cpu_pct: Option<f32>,
    pub cores: usize,
    pub ram_total: u64,
    pub ram_avail: u64,
    /// The server process: pid, CPU % (100 = one core), resident bytes.
    pub process: Option<(u32, f32, u64)>,
    pub gpus: Vec<GpuSample>,
    pub server: Option<ServerSample>,
}

/// The panel: the newest sample, the history, the last reply's numbers.
#[derive(Debug, Clone, Default)]
pub struct Panel {
    pub sample: Sample,
    cpu: VecDeque<f32>,
    gpu: VecDeque<f32>,
    tps: VecDeque<f32>,
    /// The last chat reply's TTFT and tok/s, as the session measured it.
    pub last_reply: String,
}

impl Panel {
    pub fn update(&mut self, s: Sample) {
        push(&mut self.cpu, s.cpu_pct.unwrap_or(0.0));
        push(&mut self.gpu, s.gpus.iter().filter_map(|g| g.util).fold(0.0, f32::max));
        push(&mut self.tps, s.server.as_ref().map_or(0.0, |v| v.gen_tps as f32));
        self.sample = s;
    }

    /// Rows the panel takes: a title rule, CPU/RAM, one per GPU (at least one), the server.
    pub fn rows(&self) -> usize {
        3 + self.sample.gpus.len().clamp(1, 4) + self.engine_rows()
    }

    fn engine_rows(&self) -> usize {
        self.sample
            .server
            .as_ref()
            .map_or(0, |v| v.engine.iter().take(2).map(|e| 1 + usize::from(!e.note.is_empty())).sum())
    }

    /// The panel's rows at `width`.
    pub fn lines(&self, width: usize, t: &Theme) -> Vec<Row> {
        let s = &self.sample;
        let label = t.accent.add_modifier(Modifier::BOLD);
        let mut out: Vec<Row> = Vec::new();
        let title = " System monitor · /monitor hides it ";
        out.push(vec![
            (t.muted, "─".to_owned()),
            (t.heading, title.to_owned()),
            (t.muted, "─".repeat(width.saturating_sub(super::cells::width(title) + 1))),
        ]);

        // CPU and RAM.
        let cpu = s.cpu_pct.map_or("–".to_owned(), |c| format!("{c:>3.0}%"));
        let used = s.ram_total.saturating_sub(s.ram_avail);
        let ram_frac = if s.ram_total > 0 { used as f64 / s.ram_total as f64 } else { 0.0 };
        let mut row: Row = vec![
            (label, " CPU ".into()),
            (level_style(t, s.cpu_pct.unwrap_or(0.0) as f64 / 100.0), cpu),
            (t.accent, format!(" {}", spark(&self.cpu, 100.0, 12))),
            (t.muted, format!(" {} cores   ", s.cores)),
            (label, "RAM ".into()),
            (level_style(t, ram_frac), bar(ram_frac, 10)),
            (Style::default(), format!(" {} / {}", gib(used), gib(s.ram_total))),
        ];
        if let Some((pid, cpu, rss)) = s.process {
            row.push((label, "   Server ".into()));
            row.push((Style::default(), format!("pid {pid} · {cpu:.0}% CPU · {} RSS", gib(rss))));
        }
        out.push(row);

        // GPUs.
        if s.gpus.is_empty() {
            out.push(vec![(label, " GPU ".into()), (t.muted, "no load reading on this system".into())]);
        }
        for g in s.gpus.iter().take(4) {
            let mut row: Row = vec![(label, " GPU ".into()), (Style::default(), format!("{}  ", g.name))];
            match g.util {
                Some(u) => {
                    row.push((t.muted, "load ".into()));
                    row.push((level_style(t, u as f64 / 100.0), format!("{u:>3.0}%")));
                    row.push((t.accent, format!(" {}", spark(&self.gpu, 100.0, 12))));
                }
                None => row.push((t.muted, "load –".into())),
            }
            if let Some(used) = g.mem_used {
                row.push((t.muted, "   mem ".into()));
                match g.mem_total.filter(|&t| t > 0) {
                    Some(total) => {
                        let f = used as f64 / total as f64;
                        row.push((level_style(t, f), bar(f, 10)));
                        row.push((Style::default(), format!(" {} / {}", gib(used), gib(total))));
                    }
                    None => row.push((Style::default(), gib(used))),
                }
            }
            out.push(row);
        }

        // The server's counters.
        let mut row: Row = vec![(label, " Model ".into())];
        match &s.server {
            Some(v) => {
                row.push((Style::default(), format!("{} running · {} waiting · KV ", v.running, v.waiting)));
                row.push((level_style(t, v.kv_usage), format!("{:.0}%", v.kv_usage * 100.0)));
                row.push((t.muted, " · gen ".into()));
                row.push((t.success, format!("{:.1} tok/s", v.gen_tps)));
                row.push((t.accent, format!(" {}", spark(&self.tps, max_of(&self.tps).max(1.0), 12))));
                row.push((t.muted, format!(" · prefill {:.0} tok/s · up {}", v.prompt_tps, uptime(v.uptime_secs))));
            }
            None => row.push((t.muted, "not connected to a TueriLLM server".into())),
        }
        if !self.last_reply.is_empty() {
            row.push((t.muted, format!(" · last reply {}", self.last_reply)));
        }
        out.push(row);

        // Where the weights sit and which path a token takes: a model that is slow because it
        // runs on the CPU or streams from the SSD says so here.
        for e in s.server.iter().flat_map(|v| v.engine.iter().take(2)) {
            let on_gpu = e.path.starts_with("GPU graph") && e.ssd_bytes == 0;
            out.push(vec![
                (label, " Engine ".into()),
                (Style::default(), format!("{} · ", e.device)),
                (if on_gpu { t.success } else { t.warning }, e.path.clone()),
                (t.muted, " · on GPU ".into()),
                (Style::default(), gib(e.gpu_bytes)),
                (t.muted, if e.mapped_bytes > 0 { " · mapped ".into() } else { String::new() }),
                (Style::default(), if e.mapped_bytes > 0 { gib(e.mapped_bytes) } else { String::new() }),
                (t.muted, format!(" · CPU layers {}", e.cpu_layers)),
                (t.muted, " · RAM ".into()),
                (Style::default(), gib(e.ram_bytes)),
                (t.muted, " · mmap from SSD ".into()),
                (if e.ssd_bytes > 0 { t.warning } else { Style::default() }, gib(e.ssd_bytes)),
            ]);
            if let Some((hit, load, cpu)) = e.experts.filter(|&(a, b, c)| a + b + c > 0) {
                let tot = (hit + load + cpu) as f64;
                let pct = |v: u64| 100.0 * v as f64 / tot;
                if let Some(last) = out.last_mut() {
                    last.push((t.muted, " · experts ".into()));
                    last.push((
                        Style::default(),
                        format!("{:.0}% in VRAM, {:.0}% copied in, {:.0}% CPU", pct(hit), pct(load), pct(cpu)),
                    ));
                }
            }
            if let Some(rs) = e.residency.as_ref().filter(|r| r.tokens > 0 || !r.plan.is_empty()) {
                if let Some(last) = out.last_mut() {
                    last.push((t.muted, " · ".into()));
                    let cpu = rs.cpu_layers + rs.cpu_experts;
                    let text =
                        if rs.plan.is_empty() { rs.summary() } else { format!("{} · {}", rs.plan, rs.summary()) };
                    last.push((if cpu > 0 { t.warning } else { Style::default() }, text));
                }
            }
            if !e.note.is_empty() {
                out.push(vec![(label, "        ".into()), (t.warning, e.note.clone())]);
            }
        }
        out.into_iter().map(|r| clip_row(r, width)).collect()
    }
}

fn push(q: &mut VecDeque<f32>, v: f32) {
    if q.len() == HISTORY {
        q.pop_front();
    }
    q.push_back(v);
}

fn max_of(q: &VecDeque<f32>) -> f32 {
    q.iter().copied().fold(0.0, f32::max)
}

/// The newest `n` values as a sparkline scaled to `max`.
pub fn spark(q: &VecDeque<f32>, max: f32, n: usize) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let skip = q.len().saturating_sub(n);
    let mut s: String = " ".repeat(n.saturating_sub(q.len()));
    for &v in q.iter().skip(skip) {
        let f = if max > 0.0 { (v / max).clamp(0.0, 1.0) } else { 0.0 };
        s.push(BARS[((f * 7.0).round() as usize).min(7)]);
    }
    s
}

/// A meter `n` cells wide filled to `f` (0..1).
pub fn bar(f: f64, n: usize) -> String {
    let full = ((f.clamp(0.0, 1.0) * n as f64).round() as usize).min(n);
    format!("{}{}", "█".repeat(full), "░".repeat(n - full))
}

fn level_style(t: &Theme, f: f64) -> Style {
    if f >= 0.9 {
        t.error
    } else if f >= 0.7 {
        t.warning
    } else {
        t.success
    }
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

fn uptime(s: u64) -> String {
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m", s / 60),
        _ => format!("{}h {:02}m", s / 3600, (s % 3600) / 60),
    }
}

fn clip_row(row: Row, width: usize) -> Row {
    let mut used = 0;
    let mut out = Row::new();
    for (style, text) in row {
        if used >= width {
            break;
        }
        let w = super::cells::width(&text);
        if used + w <= width {
            used += w;
            out.push((style, text));
        } else {
            let t = super::cells::clip(&text, width - used);
            used = width;
            out.push((style, t));
        }
    }
    out
}

// ── Sampling ────────────────────────────────────────────────────────────────

/// Gathers samples; keeps what rates need (the previous counters).
pub struct Sampler {
    cores: usize,
    prev_cpu: Option<(u64, u64)>,
    prev_proc: Option<(u32, u64, Instant)>,
    prev_server: Option<(u64, u64, Instant)>,
    has_nvidia_smi: Option<bool>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            cores: std::thread::available_parallelism().map_or(1, |n| n.get()),
            prev_cpu: None,
            prev_proc: None,
            prev_server: None,
            has_nvidia_smi: None,
        }
    }
}

impl Sampler {
    /// The OS part of a sample (blocking: run it off the async threads).
    pub fn system(&mut self, pid: Option<u32>) -> Sample {
        let (ram_total, ram_avail) = tllm_core::desktop::detect_ram_bytes();
        let cpu_pct = self.cpu();
        let process = pid.and_then(|p| self.process(p));
        let gpus = self.gpus();
        Sample { cpu_pct, cores: self.cores, ram_total, ram_avail, process, gpus, server: None }
    }

    /// The server's counters from `/v1/tuerillm/status`, as rates since the last call.
    pub fn server(&mut self, status: &Value) -> ServerSample {
        let mut s = ServerSample { uptime_secs: status["uptime_secs"].as_u64().unwrap_or(0), ..Default::default() };
        let (mut gen, mut prompt) = (0u64, 0u64);
        for m in status["models"].as_array().into_iter().flatten() {
            for r in m["replicas"].as_array().into_iter().flatten() {
                s.running += r["running"].as_u64().unwrap_or(0);
                s.waiting += r["waiting"].as_u64().unwrap_or(0);
                s.kv_usage = s.kv_usage.max(r["kv_usage"].as_f64().unwrap_or(0.0));
                gen += r["generated_tokens"].as_u64().unwrap_or(0);
                prompt += r["prompt_tokens"].as_u64().unwrap_or(0);
            }
        }
        if let Some(map) = status["engine"].as_object() {
            for e in map.values() {
                s.engine.push(EngineReport {
                    device: e["device"].as_str().unwrap_or("").to_owned(),
                    path: e["path"].as_str().unwrap_or("").to_owned(),
                    gpu_bytes: e["gpu_bytes"].as_u64().unwrap_or(0),
                    ram_bytes: e["ram_bytes"].as_u64().unwrap_or(0),
                    ssd_bytes: e["ssd_bytes"].as_u64().unwrap_or(0),
                    note: e["note"].as_str().unwrap_or("").to_owned(),
                    mapped_bytes: e["file_views"]["mapped_bytes"].as_u64().unwrap_or(0),
                    cpu_layers: e["cpu_layers"].as_u64().unwrap_or(0),
                    experts: e["expert_cache"].as_object().map(|c| {
                        let n = |k: &str| c.get(k).and_then(Value::as_u64).unwrap_or(0);
                        (n("hits"), n("loads"), n("cpu"))
                    }),
                    residency: e["residency"].as_object().map(|c| {
                        let n = |k: &str| c.get(k).and_then(Value::as_u64).unwrap_or(0);
                        Residency {
                            plan: c.get("plan").and_then(Value::as_str).unwrap_or("").to_owned(),
                            tokens: n("tokens"),
                            stalls: n("stalls"),
                            stall_ms: c.get("stall_ms").and_then(Value::as_f64).unwrap_or(0.0),
                            cpu_experts: n("cpu_experts"),
                            cpu_layers: n("cpu_layers") + n("cpu_dense_layers"),
                        }
                    }),
                });
            }
        }
        let now = Instant::now();
        if let Some((pg, pp, at)) = self.prev_server {
            let dt = now.duration_since(at).as_secs_f64().max(1e-3);
            s.gen_tps = gen.saturating_sub(pg) as f64 / dt;
            s.prompt_tps = prompt.saturating_sub(pp) as f64 / dt;
        }
        self.prev_server = Some((gen, prompt, now));
        s
    }

    /// The server is gone or changed: rates start over.
    pub fn reset_server(&mut self) {
        self.prev_server = None;
    }

    fn cpu(&mut self) -> Option<f32> {
        #[cfg(target_os = "linux")]
        {
            let text = std::fs::read_to_string("/proc/stat").ok()?;
            let (idle, total) = parse_proc_stat(&text)?;
            let pct = self.prev_cpu.and_then(|(pi, pt)| {
                let dt = total.saturating_sub(pt);
                (dt > 0).then(|| 100.0 * (1.0 - idle.saturating_sub(pi) as f32 / dt as f32))
            });
            self.prev_cpu = Some((idle, total));
            pct.map(|p| p.clamp(0.0, 100.0))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = self.prev_cpu;
            // macOS `ps` reports a decaying recent average per process; their sum over the cores is the load.
            let out = run("ps", &["-A", "-o", "%cpu="])?;
            let sum: f32 = out.lines().filter_map(|l| l.trim().parse::<f32>().ok()).sum();
            Some((sum / self.cores as f32).clamp(0.0, 100.0))
        }
    }

    fn process(&mut self, pid: u32) -> Option<(u32, f32, u64)> {
        #[cfg(target_os = "linux")]
        {
            let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
            let ticks = parse_pid_stat_ticks(&stat)?;
            let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
            let rss = parse_vm_rss(&status).unwrap_or(0);
            let now = Instant::now();
            let cpu = match self.prev_proc {
                Some((p, t, at)) if p == pid => {
                    let dt = now.duration_since(at).as_secs_f64().max(1e-3);
                    // USER_HZ is 100 on every Linux the server supports.
                    (ticks.saturating_sub(t) as f64 / 100.0 / dt * 100.0) as f32
                }
                _ => 0.0,
            };
            self.prev_proc = Some((pid, ticks, now));
            Some((pid, cpu, rss))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = self.prev_proc;
            let out = run("ps", &["-o", "%cpu=,rss=", "-p", &pid.to_string()])?;
            let mut it = out.split_whitespace();
            let cpu = it.next()?.parse::<f32>().ok()?;
            let rss = it.next()?.parse::<u64>().ok()? * 1024;
            Some((pid, cpu, rss))
        }
    }

    fn gpus(&mut self) -> Vec<GpuSample> {
        if self.has_nvidia_smi != Some(false) {
            let out = run(
                "nvidia-smi",
                &["--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            );
            self.has_nvidia_smi = Some(out.is_some());
            if let Some(out) = out {
                let g = parse_nvidia_smi(&out);
                if !g.is_empty() {
                    return g;
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Some(out) = run("ioreg", &["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"]) {
                let g = parse_ioreg(&out, tllm_core::desktop::detect_ram_bytes().0);
                if !g.is_empty() {
                    return g;
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            return amd_sysfs();
        }
        #[allow(unreachable_code)]
        Vec::new()
    }
}

/// Run a program; its stdout when it succeeded.
fn run(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The process listening on `port` (a server this screen did not start), via `lsof`.
pub fn pid_on_port(port: u16) -> Option<u32> {
    let out = run("lsof", &["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN", "-t"])?;
    out.lines().next()?.trim().parse().ok()
}

/// True when `pid` runs the TueriLLM binary (so Stop never signals an unrelated process).
pub fn is_tuerillm_process(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    if let Ok(exe) = std::fs::read_link(format!("/proc/{pid}/exe")) {
        return exe.file_name().is_some_and(|n| n.to_string_lossy().starts_with("tuerillm"));
    }
    #[cfg(windows)]
    {
        return run("tasklist", &["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .is_some_and(|o| o.to_ascii_lowercase().contains("tuerillm"));
    }
    #[allow(unreachable_code)]
    run("ps", &["-o", "comm=", "-p", &pid.to_string()]).is_some_and(|o| {
        std::path::Path::new(o.trim()).file_name().is_some_and(|n| n.to_string_lossy().starts_with("tuerillm"))
    })
}

/// PIDs of this user's running `tuerillm` server processes (`serve` / `desktop serve`), excluding
/// this process.
pub fn tuerillm_server_pids() -> Vec<u32> {
    let me = std::process::id();
    #[cfg(windows)]
    let out = run("tasklist", &["/FI", "IMAGENAME eq tuerillm.exe", "/FO", "CSV", "/NH"]).unwrap_or_default();
    #[cfg(windows)]
    return out
        .lines()
        .filter_map(|l| l.split(',').nth(1))
        .filter_map(|p| p.trim_matches('"').parse().ok())
        .filter(|&p| p != me)
        .collect();
    #[cfg(not(windows))]
    {
        let user = std::env::var("USER").unwrap_or_default();
        let mut args = vec!["-o", "pid=,args="];
        if !user.is_empty() {
            args.extend(["-U", user.as_str()]);
        } else {
            args.push("-e");
        }
        run("ps", &args)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                let (pid, cmd) = l.split_once(char::is_whitespace)?;
                let pid: u32 = pid.parse().ok()?;
                let mut words = cmd.split_whitespace();
                let exe = words.next()?;
                let is_bin =
                    std::path::Path::new(exe).file_name().is_some_and(|n| n.to_string_lossy().starts_with("tuerillm"));
                let serving = cmd.split_whitespace().any(|w| w == "serve");
                (is_bin && serving && pid != me).then_some(pid)
            })
            .collect()
    }
}

/// Graceful terminate (SIGTERM on Unix: the server drains, unloads and exits; `taskkill` on Windows).
pub fn terminate(pid: u32) -> std::io::Result<()> {
    #[cfg(windows)]
    let st = std::process::Command::new("taskkill").args(["/PID", &pid.to_string()]).status()?;
    #[cfg(not(windows))]
    let st = std::process::Command::new("kill").args(["-TERM", &pid.to_string()]).status()?;
    if st.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(format!("exit status {st}")))
    }
}

/// How often the panel refreshes.
pub const PERIOD: Duration = Duration::from_secs(1);

/// `/proc/stat`'s first line as (idle + iowait, total) jiffies.
pub fn parse_proc_stat(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let v: Vec<u64> = line.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    if v.len() < 4 {
        return None;
    }
    // user nice system idle iowait irq softirq steal (guest time is already in user).
    let total: u64 = v.iter().take(8).sum();
    Some((v[3] + v.get(4).copied().unwrap_or(0), total))
}

/// `/proc/<pid>/stat`: utime + stime in clock ticks (fields 14 and 15, after the `(comm)`).
pub fn parse_pid_stat_ticks(text: &str) -> Option<u64> {
    let rest = &text[text.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    // After `)`: state is field 3, so utime (14) is index 11 and stime (15) index 12.
    Some(f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?)
}

/// `VmRSS:  123 kB` from `/proc/<pid>/status`, in bytes.
pub fn parse_vm_rss(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("VmRSS:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

/// `nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi(text: &str) -> Vec<GpuSample> {
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            (f.len() >= 4).then(|| GpuSample {
                name: f[0].to_owned(),
                util: f[1].parse().ok(),
                mem_used: f[2].parse::<u64>().ok().map(|m| m << 20),
                mem_total: f[3].parse::<u64>().ok().map(|m| m << 20),
            })
        })
        .collect()
}

/// macOS `ioreg -r -d 1 -w 0 -c IOAccelerator`: each accelerator's `"model"`
/// (when present), `"Device Utilization %"` and `"In use system memory"` (an
/// Apple GPU shares the system RAM, `ram_total`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn parse_ioreg(text: &str, ram_total: u64) -> Vec<GpuSample> {
    let mut out = Vec::new();
    for block in text.split("+-o ").skip(1) {
        let name = block.split_whitespace().next().unwrap_or("GPU").trim_end_matches(['<', ' ']);
        let num = |key: &str| -> Option<u64> {
            let at = block.find(&format!("\"{key}\"="))? + key.len() + 3;
            let digits: String = block[at..].chars().take_while(char::is_ascii_digit).collect();
            digits.parse().ok()
        };
        let util = num("Device Utilization %").map(|u| u as f32);
        let used = num("In use system memory");
        if util.is_none() && used.is_none() {
            continue;
        }
        let model = block.find("\"model\" = \"").and_then(|at| {
            let rest = &block[at + "\"model\" = \"".len()..];
            rest.find('"').map(|e| rest[..e].to_owned())
        });
        out.push(GpuSample {
            name: model.unwrap_or_else(|| name.to_owned()),
            util,
            mem_used: used,
            mem_total: (ram_total > 0).then_some(ram_total),
        });
    }
    out
}

/// AMD GPUs on Linux: `gpu_busy_percent` and the VRAM counters in sysfs.
#[cfg(target_os = "linux")]
fn amd_sysfs() -> Vec<GpuSample> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/drm") else { return out };
    let mut cards: Vec<_> = dir
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("card") && !n.contains('-')))
        .collect();
    cards.sort();
    for card in cards {
        let dev = card.join("device");
        let read = |f: &str| std::fs::read_to_string(dev.join(f)).ok().and_then(|s| s.trim().parse::<u64>().ok());
        let Some(util) = read("gpu_busy_percent") else { continue };
        out.push(GpuSample {
            name: format!("{} (amdgpu)", card.file_name().and_then(|n| n.to_str()).unwrap_or("card")),
            util: Some(util as f32),
            mem_used: read("mem_info_vram_used"),
            mem_total: read("mem_info_vram_total"),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_stat_and_pid_stat_parse() {
        let stat = "cpu  100 5 50 800 20 1 2 0 0 0\ncpu0 1 2 3 4\n";
        assert_eq!(parse_proc_stat(stat), Some((820, 978)));
        let pid = "1234 (tuerillm serve) S 1 1234 1234 0 -1 4194560 100 0 0 0 250 50 0 0 20 0 30 0";
        assert_eq!(parse_pid_stat_ticks(pid), Some(300));
        assert_eq!(parse_vm_rss("Name:\tx\nVmRSS:\t  2048 kB\n"), Some(2048 * 1024));
    }

    #[test]
    fn engine_residency_counters_parse_and_summarize() {
        let status = serde_json::json!({
            "uptime_secs": 5,
            "models": [],
            "engine": {"m.gguf": {
                "device": "Apple M4", "path": "GPU graph", "gpu_bytes": 1, "ram_bytes": 0, "ssd_bytes": 0,
                "residency": {"tokens": 10, "stalls": 4, "stall_ms": 12.0, "cpu_experts": 0, "cpu_layers": 0, "cpu_dense_layers": 0}
            }}
        });
        let s = Sampler::default().server(&status);
        let r = s.engine[0].residency.clone().expect("residency parsed");
        assert_eq!(r.stalls, 4);
        assert_eq!(r.summary(), "stalls 0.40/tok (1.2 ms/tok) · CPU layers 0 · CPU experts 0");
    }

    #[test]
    fn nvidia_smi_and_ioreg_parse() {
        let g = parse_nvidia_smi("NVIDIA L40S, 87, 20480, 46068\n");
        assert_eq!(g[0].name, "NVIDIA L40S");
        assert_eq!(g[0].util, Some(87.0));
        assert_eq!(g[0].mem_used, Some(20480 << 20));
        let io = r#"+-o AGXAcceleratorG15X  <class AGXAcceleratorG15X, id 0x1000>
    {
      "model" = "Apple M3 Max"
      "PerformanceStatistics" = {"In use system memory"=21474836480,"Device Utilization %"=64,"Renderer Utilization %"=60}
    }
"#;
        let g = parse_ioreg(io, 64 << 30);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].name, "Apple M3 Max");
        assert_eq!(g[0].util, Some(64.0));
        assert_eq!(g[0].mem_used, Some(21474836480));
        assert_eq!(g[0].mem_total, Some(64 << 30));
    }

    #[test]
    fn server_rates_come_from_counter_deltas() {
        let mut s = Sampler::default();
        let v = |gen: u64| {
            serde_json::json!({"uptime_secs": 90, "models": [{"replicas": [
                {"running": 1, "waiting": 2, "kv_usage": 0.25, "generated_tokens": gen, "prompt_tokens": 10}]}]})
        };
        let first = s.server(&v(100));
        assert_eq!((first.running, first.waiting, first.gen_tps), (1, 2, 0.0));
        s.prev_server = s.prev_server.map(|(g, p, at)| (g, p, at - Duration::from_secs(1)));
        let second = s.server(&v(150));
        assert!((second.gen_tps - 50.0).abs() < 5.0, "{}", second.gen_tps);
        assert!((second.kv_usage - 0.25).abs() < 1e-9);
    }

    #[test]
    fn panel_lines_fit_the_width() {
        let mut p = Panel::default();
        p.update(Sample {
            cpu_pct: Some(42.0),
            cores: 8,
            ram_total: 32 << 30,
            ram_avail: 16 << 30,
            process: Some((7, 310.0, 18 << 30)),
            gpus: vec![GpuSample {
                name: "Apple M3".into(),
                util: Some(80.0),
                mem_used: Some(8 << 30),
                mem_total: Some(32 << 30),
            }],
            server: Some(ServerSample { running: 1, gen_tps: 41.5, ..Default::default() }),
        });
        let rows = p.lines(60, &Theme::default());
        assert_eq!(rows.len(), p.rows());
        for r in &rows {
            let w: usize = r.iter().map(|(_, t)| super::super::cells::width(t)).sum();
            assert!(w <= 60, "{w}");
        }
        assert_eq!(spark(&VecDeque::from(vec![0.0, 50.0, 100.0]), 100.0, 3), "▁▅█");
        assert_eq!(bar(0.5, 4), "██░░");
    }
}
