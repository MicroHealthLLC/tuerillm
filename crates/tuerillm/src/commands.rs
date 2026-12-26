//! serve, pull, list, rm, show, plan, gpus, run.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tllm_core::arch::{ModelKind, ModelSpec};
use tllm_core::config::{Config, ModelEntry};
use tllm_core::gpu::{self, ComputeCap, GpuInfo};
use tllm_core::planner::{self, PlanInput, Strategy};
use tllm_gguf::Gguf;
use tllm_hub::{Hub, HubConfig, ModelRef};

use crate::{PlanArgs, PullArgs, RunArgs, SearchArgs, ServeArgs};

const GIB: f64 = (1u64 << 30) as f64;

pub fn hub(c: &Config, allow_low_bit: bool) -> Result<Hub> {
    Ok(Hub::new(HubConfig {
        endpoint: c.hub.endpoint.clone(),
        token: c.hf_token(),
        cache_dir: c.cache_dir(),
        allow_low_bit: allow_low_bit || c.engine.allow_low_bit,
        concurrency: c.hub.concurrency.max(1) as usize,
    })?)
}

fn init_logging(c: &Config) {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(&c.log.level));
    let b = tracing_subscriber::fmt().with_env_filter(filter).with_target(false);
    if c.log.format == "json" {
        b.json().flatten_event(true).init();
    } else {
        b.init();
    }
}

fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else {
        format!("{:.0} MiB", b / (1u64 << 20) as f64)
    }
}

/// Compact count: 1234567 -> "1.2M", 3400 -> "3.4k".
fn human_count(n: u64) -> String {
    match n {
        0..=999 => n.to_string(),
        1_000..=999_999 => format!("{:.1}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

/// A short, friendly model name from a repo id: `unsloth/Muse-Glimmer-1.5-30B-GGUF` -> `muse-glimmer-1.5-30b`.
fn short_model_name(repo: &str) -> String {
    let name = repo.rsplit('/').next().unwrap_or(repo);
    let name = name.strip_suffix("-GGUF").or_else(|| name.strip_suffix("-gguf")).unwrap_or(name);
    name.to_ascii_lowercase()
}

pub async fn serve(explicit: Option<&Path>, a: ServeArgs) -> Result<()> {
    let loaded = Config::load(explicit)?;
    let mut c = loaded.config;
    if let Some(h) = a.host {
        c.server.host = h;
    }
    if let Some(p) = a.port {
        c.server.port = p;
    }
    if !a.api_keys.is_empty() {
        c.server.api_keys = a.api_keys;
    }
    if let Some(g) = a.gpus {
        c.engine.gpus = g;
    }
    if let Some(par) = a.parallel {
        c.engine.parallel = par;
    }
    if let Some(f) = a.log_format {
        c.log.format = f;
    }
    if let Some(l) = a.log_level {
        c.log.level = l;
    }
    if a.offline {
        c.hub.offline = true;
    }
    if !a.models.is_empty() {
        c.models = a
            .models
            .iter()
            .map(|m| {
                let (name, source) =
                    m.split_once('=').with_context(|| format!("--model {m:?}: expected NAME=SOURCE"))?;
                Ok(ModelEntry { name: name.into(), source: source.into(), ..Default::default() })
            })
            .collect::<Result<_>>()?;
    }
    init_logging(&c);
    if let Some(f) = &loaded.file {
        tracing::info!("config: {}", f.display());
    }
    for p in c.validate() {
        if p.starts_with("warning") {
            tracing::warn!("{p}");
        } else {
            bail!("config error: {p}");
        }
    }
    if c.models.is_empty() {
        bail!("no models configured: run `tuerillm setup`, `tuerillm config model add NAME SOURCE`, or pass --model NAME=SOURCE");
    }

    // Make sure weights are on disk (also the whole job of an init container).
    let mut locals = vec![];
    if a.backend == "cuda" || a.pull_only {
        let h = hub(&c, false)?;
        for m in &c.models {
            // Safetensors embed models (e.g. Mistral Embed) are served from a local dir,
            // not pulled as GGUF; keep `locals` aligned with `c.models`.
            if let Some(dir) = embed_model_dir(m) {
                locals.push(dir.join("model.safetensors"));
                continue;
            }
            locals.push(ensure_local(&h, &c, m).await?);
        }
    }
    if a.pull_only {
        println!("all {} model(s) present in {}", c.models.len(), c.cache_dir().display());
        return Ok(());
    }

    let mut runtimes = vec![];
    if a.backend == "mock" {
        tracing::warn!("MOCK backend: responses are synthetic; for API integration testing only");
        for m in &c.models {
            let kind = if m.name.contains("embed") || m.source.to_lowercase().contains("embed") {
                ModelKind::Embedding
            } else {
                ModelKind::Chat
            };
            let mut rt = tllm_server::mock_runtime(&m.name, kind, 1);
            rt.source = m.source.clone();
            runtimes.push(rt);
        }
    } else {
        let gpus_all = tllm_cuda::discover()?;
        for (m, path) in c.models.iter().zip(&locals) {
            if let Some(dir) = embed_model_dir(m) {
                runtimes.push(embed_runtime(&c, m, &dir, &gpus_all)?);
                continue;
            }
            let g = Gguf::open(path)?;
            let spec = ModelSpec::from_gguf(&g)?;
            if !spec.supported() {
                bail!(
                    "{}: architecture {:?} is not supported (supported: nemochonk, muse-glimmer, mistral-contrastive)",
                    m.name,
                    spec.arch.name()
                );
            }
            if !spec.below_quality_floor.is_empty() && !c.engine.allow_low_bit {
                bail!("{}: weights use {:?}, below the quality floor; pick a Q8_0/Q6_K/Q5_K variant or set engine.allow_low_bit", m.name, spec.below_quality_floor);
            }
            let sel = gpu::select(&gpus_all, if m.gpus.is_empty() { &c.engine.gpus } else { &m.gpus });
            let context = effective_context(&c, m, &spec);
            let plan = planner::plan(&plan_input(
                &c,
                &spec,
                &sel,
                context,
                if m.parallel.is_empty() { None } else { Some(m.parallel.as_str()) },
            ))
            .with_context(|| format!("placing {}", m.name))?;
            tracing::info!(
                "{}: {:?} on GPUs {:?}, ~{:.0} tok/s single stream",
                m.name,
                plan.strategy,
                plan.gpus_used,
                plan.est_decode_tps
            );
            let backend = tllm_cuda::backend::load(tllm_cuda::backend::LoadRequest {
                spec: &spec,
                gguf: &g,
                plan: &plan,
                gpus: &sel,
                path: path.as_path(),
            })?;
            runtimes.push(runtime_from(&c, m, &g, &spec, vec![backend])?);
        }
    }

    let mcp = if c.mcp.iter().any(|m| m.enabled) {
        let cfgs: Vec<tllm_tools::McpServerConfig> = c
            .mcp
            .iter()
            .filter(|m| m.enabled)
            .map(|m| serde_json::from_value(serde_json::to_value(m).unwrap()).context("mcp entry"))
            .collect::<Result<_>>()?;
        let hub = tllm_tools::McpHub::start(cfgs).await;
        tracing::info!("MCP servers up: {:?}", hub.servers());
        Some(Arc::new(hub))
    } else {
        None
    };
    let state = tllm_server::build_state(c, runtimes, mcp)?;
    tllm_server::run(state).await
}

/// If a model's source is a local directory holding a safetensors embed model (model
/// weights + `tokenizer.json`), return that directory. Such models are served directly
/// rather than pulled/opened as GGUF.
fn embed_model_dir(m: &ModelEntry) -> Option<PathBuf> {
    let dir = PathBuf::from(&m.source);
    (dir.is_dir() && dir.join("model.safetensors").exists() && dir.join("tokenizer.json").exists()).then_some(dir)
}

/// Build a servable runtime for a safetensors embed model (Mistral Embed text tower):
/// load `tokenizer.json`, load the weights onto a GPU, and spawn the embed engine.
fn embed_runtime(c: &Config, m: &ModelEntry, dir: &Path, gpus_all: &[GpuInfo]) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::engine::{spawn, EngineOptions};
    let tok_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("tokenizer.json")).with_context(|| format!("read {}/tokenizer.json", dir.display()))?,
    )
    .context("parse tokenizer.json")?;
    let tok = tllm_core::tokenizer::Tokenizer::from_hf_json(&tok_json)?;
    let eos = tok.eos;

    let sel = gpu::select(gpus_all, if m.gpus.is_empty() { &c.engine.gpus } else { &m.gpus });
    let ordinal = sel.first().map(|g| g.ordinal as usize).unwrap_or(0);
    let be = tllm_cuda::embed::EmbedBackend::load(
        dir.join("model.safetensors"),
        ordinal,
        tllm_cuda::embed::EmbedConfig::default(),
    )
    .with_context(|| format!("load embed model {}", m.name))?;
    tracing::info!("{}: Mistral Embed text tower on GPU {ordinal}", m.name);

    let replica = spawn(
        Box::new(be),
        EngineOptions {
            max_batch_tokens: c.engine.max_batch_tokens as usize,
            max_seqs: c.engine.max_seqs as usize,
            prefix_cache: false,
        },
        &m.name,
    );
    Ok(tllm_server::ModelRuntime {
        name: m.name.clone(),
        arch: tllm_core::arch::Arch::MistralContrastive,
        kind: ModelKind::Embedding,
        tokenizer: Arc::new(tok),
        template: None,
        replicas: vec![replica],
        stop_ids: eos.into_iter().collect(),
        max_context: 8192,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: m.source.clone(),
    })
}

/// Wire a loaded backend (one per data-parallel replica) into a servable runtime.
fn runtime_from(
    c: &Config,
    m: &ModelEntry,
    g: &Gguf,
    spec: &ModelSpec,
    backends: Vec<Box<dyn tllm_core::engine::Backend>>,
) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::engine::{spawn, EngineOptions};
    let tok = tllm_core::tokenizer::Tokenizer::from_gguf(g)?;
    let tid = |s: &str| tok.token_id(s);
    let bos = tok.bos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let eos = tok.eos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let template = match g.get_str("tokenizer.chat_template") {
        Some(src) => Some(tllm_core::template::ChatTemplate::new(src, &bos, &eos)?),
        None => None,
    };
    // End-of-turn markers per family, plus EOS.
    let mut stop_ids: Vec<u32> = tok.eos.into_iter().collect();
    for s in ["<|eot|>", "<|call|>", "<|end|>", "<end_of_turn>", "<eos>", "<|tool_response>"] {
        if let Some(id) = tid(s) {
            stop_ids.push(id);
        }
    }
    stop_ids.sort_unstable();
    stop_ids.dedup();
    // No model backend keeps a paged KV cache yet: each holds a contiguous per-sequence
    // cache and must receive every token in order. Prefix caching skips the cached prefix
    // and starts decode at its length, which the backend cannot satisfy ("kv cache gap:
    // pos0 N > len 0"). Force it off for these families regardless of config until a
    // backend implements the engine's block table. (Config default is also off.)
    let prefix_cache = c.engine.prefix_cache
        && !matches!(spec.arch, tllm_core::arch::Arch::Gemma4 | tllm_core::arch::Arch::MuseGlimmer);
    let replicas = backends
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            spawn(
                b,
                EngineOptions {
                    max_batch_tokens: c.engine.max_batch_tokens as usize,
                    max_seqs: c.engine.max_seqs as usize,
                    prefix_cache,
                },
                &format!("{}-{i}", m.name),
            )
        })
        .collect::<Vec<_>>();
    Ok(tllm_server::ModelRuntime {
        name: m.name.clone(),
        arch: spec.arch.clone(),
        kind: spec.kind,
        tokenizer: Arc::new(tok),
        template,
        max_context: effective_context(c, m, spec) as usize,
        replicas,
        stop_ids,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: m.source.clone(),
    })
}

fn effective_context(c: &Config, m: &ModelEntry, spec: &ModelSpec) -> u64 {
    let want = if m.context > 0 { m.context } else { c.engine.default_context } as u64;
    want.min(spec.max_context)
}

fn plan_input<'a>(
    c: &'a Config,
    spec: &'a ModelSpec,
    gpus: &'a [GpuInfo],
    context: u64,
    parallel: Option<&'a str>,
) -> PlanInput<'a> {
    let host =
        if c.engine.host_memory_gb > 0 { c.engine.host_memory_gb as u64 } else { host_ram_bytes() / 2 / (1 << 30) };
    PlanInput {
        spec,
        gpus,
        memory_fraction: c.engine.gpu_memory_fraction,
        parallel: parallel.unwrap_or(&c.engine.parallel),
        expert_offload: &c.engine.expert_offload,
        host_memory_bytes: host << 30,
        context,
        kv_dtype_bytes: if c.engine.kv_cache_dtype == "fp8" { 1 } else { 2 },
        max_seqs: c.engine.max_seqs as u64,
    }
}

fn host_ram_bytes() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(64 << 30)
}

async fn ensure_local(h: &Hub, c: &Config, m: &ModelEntry) -> Result<std::path::PathBuf> {
    let p = Path::new(&m.source);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    let r = ModelRef::parse(&m.source)
        .with_context(|| format!("model {}: source {:?} is neither a file nor a Hugging Face ref", m.name, m.source))?;
    if let Some(l) = h.find_local(&r) {
        return Ok(l.main);
    }
    if c.hub.offline {
        bail!("model {} ({}) is not in {} and hub.offline is set", m.name, m.source, c.cache_dir().display());
    }
    tracing::info!("pulling {} for model {}", m.source, m.name);
    let l = h.pull(&r, progress_printer()).await?;
    Ok(l.main)
}

fn progress_printer() -> impl Fn(tllm_hub::Progress) + Send + Sync {
    let last = std::sync::Mutex::new(std::collections::HashMap::<String, u64>::new());
    move |p: tllm_hub::Progress| {
        let mut l = last.lock().unwrap();
        let pct = (p.downloaded * 100).checked_div(p.total).unwrap_or(0);
        let prev = l.entry(p.file.clone()).or_insert(u64::MAX);
        if *prev != pct && (pct.is_multiple_of(5) || p.downloaded == p.total) {
            *prev = pct;
            eprintln!("  {:>3}%  {} / {}  {}", pct, human(p.downloaded), human(p.total), p.file);
        }
    }
}

pub async fn pull(explicit: Option<&Path>, a: PullArgs) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let h = hub(&c, a.allow_low_bit)?;
    let r = ModelRef::parse(&a.model)?;
    let res = h.resolve(&r).await?;
    println!("{}  quant {}  ({} file(s), {})", res.model_ref, res.quant, res.files.len(), human(res.total_bytes()));
    if let Some(m) = &res.mmproj {
        println!("  vision projector: {}", m.path);
    }
    if let Some(d) = &res.draft {
        println!("  draft / MTP head: {}", d.path);
    }
    println!("  other variants: {}", res.variants.join(", "));
    if a.dry_run {
        return Ok(());
    }
    let l = h.pull_resolved(&res, progress_printer()).await?;
    println!("ready: {}", l.main.display());
    Ok(())
}

/// `tuerillm search <query>` — find GGUF repos on Hugging Face, then optionally pull one.
pub async fn search(explicit: Option<&Path>, a: SearchArgs) -> Result<()> {
    use std::io::IsTerminal;

    let c = Config::load(explicit)?.config;
    if c.hub.offline {
        bail!("hub.offline is set; search needs network access");
    }
    let h = hub(&c, true)?;
    let query = a.query.join(" ");
    let hits = h.search(&query, a.limit).await?;
    if hits.is_empty() {
        println!("no GGUF models found for {query:?}");
        println!("tip: try different words, or paste a link: tuerillm pull hf.co/owner/repo:QUANT");
        return Ok(());
    }
    println!("{:>3}  {:<54} {:>8} {:>6}", "#", "REPO", "PULLS", "LIKES");
    for (i, hit) in hits.iter().enumerate() {
        println!(
            "{:>3}  {:<54} {:>8} {:>6}{}",
            i + 1,
            hit.repo,
            human_count(hit.downloads),
            human_count(hit.likes),
            if hit.gated { "  (gated)" } else { "" },
        );
    }

    // Which one to pull? Explicit --pull N, else prompt on a terminal, else just print a hint.
    let interactive = a.pull.is_none() && std::io::stdin().is_terminal();
    let choice: Option<usize> = match a.pull {
        Some(n) => Some(n),
        None if interactive => prompt(&format!("\nPull which number? [1-{}, Enter to skip]: ", hits.len()))?
            .map(|t| t.parse::<usize>().with_context(|| format!("{t:?} is not a number")))
            .transpose()?,
        None => {
            println!("\npull one with:  tuerillm pull <repo>[:QUANT]     (list quants: tuerillm show <repo>)");
            None
        }
    };
    let Some(n) = choice else { return Ok(()) };
    let hit = hits.get(n.wrapping_sub(1)).with_context(|| format!("no result #{n}"))?;

    // Resolve the repo; on a terminal, let the user pick a quant from the available variants.
    let r = ModelRef::parse(&hit.repo)?;
    let mut res = h.resolve(&r).await?;
    if interactive && res.variants.len() > 1 {
        println!("\nquants for {}:", hit.repo);
        for (i, v) in res.variants.iter().enumerate() {
            println!("  {:>2}  {}{}", i + 1, v, if *v == res.quant { "  (default)" } else { "" });
        }
        if let Some(t) = prompt(&format!("Which quant? [1-{}, Enter for {}]: ", res.variants.len(), res.quant))? {
            let i: usize = t.parse().with_context(|| format!("{t:?} is not a number"))?;
            let v = res.variants.get(i.wrapping_sub(1)).with_context(|| format!("no quant #{i}"))?.clone();
            let mut chosen = r.clone();
            chosen.quant = Some(v);
            res = h.resolve(&chosen).await?;
        }
    }

    println!(
        "\npulling {}  quant {}  ({} file(s), {})",
        res.model_ref,
        res.quant,
        res.files.len(),
        human(res.total_bytes())
    );
    let l = h.pull_resolved(&res, progress_printer()).await?;
    println!("ready: {}", l.main.display());
    println!("serve it:  tuerillm serve --model {}={}", short_model_name(&hit.repo), res.model_ref);
    Ok(())
}

/// Print a prompt and read one trimmed line; `None` if the user just pressed Enter.
fn prompt(msg: &str) -> Result<Option<String>> {
    print!("{msg}");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let t = line.trim();
    Ok((!t.is_empty()).then(|| t.to_string()))
}

pub fn list(explicit: Option<&Path>) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let h = hub(&c, true)?;
    let models = h.list_local()?;
    if models.is_empty() {
        println!("no models in {} (try `tuerillm pull <owner/repo:QUANT>`)", c.cache_dir().display());
    }
    for m in models {
        println!(
            "{:<60} {:<12} {:>10}{}{}",
            m.model_ref,
            m.quant,
            human(m.total_bytes),
            if m.draft.is_some() { "  +draft" } else { "" },
            if m.mmproj.is_some() { "  +vision" } else { "" }
        );
    }
    Ok(())
}

pub fn rm(explicit: Option<&Path>, model: &str) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let freed = hub(&c, true)?.remove(&ModelRef::parse(model)?)?;
    println!("freed {}", human(freed));
    Ok(())
}

/// Open a model for inspection: local file, cached model, or remote headers only.
async fn open_for_inspect(c: &Config, source: &str) -> Result<(Gguf, String)> {
    let p = Path::new(source);
    if p.exists() {
        return Ok((Gguf::open(p)?, p.display().to_string()));
    }
    let h = hub(c, true)?;
    let r = ModelRef::parse(source)?;
    if let Some(l) = h.find_local(&r) {
        return Ok((Gguf::open(&l.main)?, l.main.display().to_string()));
    }
    if c.hub.offline {
        bail!("{source} is not cached and hub.offline is set");
    }
    let res = h.resolve(&r).await?;
    eprintln!(
        "reading GGUF headers of {} ({} shard(s)) without downloading the weights…",
        res.model_ref,
        res.files.len()
    );
    let client = reqwest::Client::builder().user_agent("tuerillm").build()?;
    let mut headers = vec![];
    for f in &res.files {
        let url = format!(
            "{}/{}/resolve/{}/{}",
            c.hub.endpoint.trim_end_matches('/'),
            res.model_ref.repo,
            res.model_ref.revision,
            f.path
        );
        let mut size: u64 = 16 << 20;
        loop {
            let mut req = client.get(&url).header("Range", format!("bytes=0-{}", size - 1));
            if let Some(t) = c.hf_token() {
                req = req.bearer_auth(t);
            }
            let resp = req.send().await?.error_for_status()?;
            let buf = resp.bytes().await?.to_vec();
            match tllm_gguf::parse_header(&buf, Path::new(&f.path)) {
                Ok(_) => {
                    headers.push((f.path.clone(), buf));
                    break;
                }
                Err(tllm_gguf::GgufError::Truncated(_)) if size < (512 << 20) && (buf.len() as u64) >= size => {
                    size *= 4
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok((Gguf::from_header_bytes(&headers)?, format!("{} (remote)", res.model_ref)))
}

pub async fn show(explicit: Option<&Path>, model: &str) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let (g, from) = open_for_inspect(&c, model).await?;
    let s = ModelSpec::from_gguf(&g)?;
    println!("{}  [{}]  {}", s.name, s.arch.name(), from);
    println!("  supported        {}", if s.supported() { "yes" } else { "no" });
    println!("  kind             {:?}", s.kind);
    println!("  weights          {}  ({})", human(s.weight_bytes), s.weight_types.join(", "));
    if let Some(m) = &s.moe {
        println!(
            "  experts          {} routed (top-{}) + {} shared; routed weights {}",
            m.experts,
            m.used,
            m.shared,
            human(s.routed_expert_bytes)
        );
    }
    println!("  read per token   {}", human(s.active_bytes_per_token));
    println!(
        "  layers           {} ({} attention, {} linear-state)",
        s.layers.len(),
        s.n_attention_layers(),
        s.layers.len() - s.n_attention_layers()
    );
    println!("  max context      {}", s.max_context);
    println!(
        "  KV per token     {} B (f16)   per 32k-token sequence {}",
        s.kv_bytes_per_token(2),
        human(s.seq_cache_bytes(32768, 2))
    );
    if let Some(cap) = s.final_logit_softcap {
        println!("  logit softcap    {cap}");
    }
    if s.below_quality_floor.is_empty() {
        println!("  quality floor    ok");
    } else {
        println!("  quality floor    BELOW ({:?}); serving needs engine.allow_low_bit", s.below_quality_floor);
    }
    let ready = tllm_cuda::backend::kernels_ready(&s.arch);
    println!("  CUDA kernels     {}", if ready { "available" } else { "not in this build yet (see docs/ROADMAP.md)" });
    Ok(())
}

/// Known cards for `plan --simulate`: (match, name, GiB, cc, GB/s).
/// (match key, display name, GiB, compute capability, GB/s)
type Card = (&'static str, &'static str, u64, (u32, u32), f64);
const CARDS: &[Card] = &[
    ("t4", "Tesla T4", 16, (7, 5), 320.0),
    ("2080ti", "RTX 2080 Ti", 11, (7, 5), 616.0),
    ("rtx8000", "Quadro RTX 8000", 48, (7, 5), 672.0),
    ("a10", "A10", 24, (8, 6), 600.0),
    ("a40", "A40", 48, (8, 6), 696.0),
    ("a6000", "RTX A6000", 48, (8, 6), 768.0),
    ("3090", "RTX 3090", 24, (8, 6), 936.0),
    ("a100", "A100 80GB", 80, (8, 0), 2039.0),
    ("l4", "L4", 24, (8, 9), 300.0),
    ("l40s", "L40S", 48, (8, 9), 864.0),
    ("l40", "L40", 48, (8, 9), 864.0),
    ("4090", "RTX 4090", 24, (8, 9), 1008.0),
    ("rtx6000ada", "RTX 6000 Ada", 48, (8, 9), 960.0),
    ("h100", "H100 80GB", 80, (9, 0), 3350.0),
    ("h200", "H200", 141, (9, 0), 4800.0),
    ("5090", "RTX 5090", 32, (12, 0), 1792.0),
    ("rtxpro6000", "RTX PRO 6000 Blackwell", 96, (12, 0), 1792.0),
    ("b200", "B200", 180, (10, 0), 8000.0),
];

fn simulate(spec: &str) -> Result<Vec<GpuInfo>> {
    let mut out = vec![];
    for part in spec.split(',') {
        let part = part.trim().to_lowercase().replace([' ', '-', '_'], "");
        let (n, card) = match part.split_once('x') {
            Some((n, c)) if n.chars().all(|ch| ch.is_ascii_digit()) && !n.is_empty() => {
                (n.parse::<u32>()?, c.to_string())
            }
            _ => (1, part.clone()),
        };
        let card = card.trim_start_matches("rtx").to_string();
        let found = CARDS.iter().find(|c| c.0 == card || c.0.trim_start_matches("rtx") == card).with_context(|| {
            format!("unknown GPU {card:?}; known: {}", CARDS.iter().map(|c| c.0).collect::<Vec<_>>().join(", "))
        })?;
        for _ in 0..n {
            let total = found.2 << 30;
            out.push(GpuInfo {
                ordinal: out.len() as u32,
                name: found.1.into(),
                cc: ComputeCap::new(found.3 .0, found.3 .1),
                total_bytes: total,
                free_bytes: total - (600 << 20),
                mem_bw_gbs: found.4,
                pcie_gen: match found.3 .0 {
                    7 => 3,
                    8 => 4,
                    _ => 5,
                },
                pcie_width: 16,
            });
        }
    }
    Ok(out)
}

pub async fn plan(explicit: Option<&Path>, a: PlanArgs) -> Result<()> {
    let mut c = Config::load(explicit)?.config;
    if let Some(h) = a.host_memory_gb {
        c.engine.host_memory_gb = h as u32;
    }
    let (g, from) = open_for_inspect(&c, &a.model).await?;
    let spec = ModelSpec::from_gguf(&g)?;
    let gpus = match &a.simulate {
        Some(s) => simulate(s)?,
        None => {
            let found = tllm_cuda::discover()?;
            if found.is_empty() {
                bail!("no NVIDIA GPU visible here; use --simulate, e.g. --simulate 2xL40S");
            }
            gpu::select(&found, a.gpus.as_deref().unwrap_or(&c.engine.gpus))
        }
    };
    let context = a.context.unwrap_or(c.engine.default_context as u64).min(spec.max_context);
    let p = planner::plan(&plan_input(&c, &spec, &gpus, context, a.parallel.as_deref()))?;
    if a.json {
        println!("{}", serde_json::to_string_pretty(&json!({"model": spec.name, "source": from, "plan": p}))?);
        return Ok(());
    }
    let card = gpus.first().map(|g| g.name.clone()).unwrap_or_default();
    println!("{}  on {} x {}  ({})", spec.name, gpus.len(), card, from);
    let layout = match &p.strategy {
        Strategy::DataParallel { replicas } => {
            format!("{replicas} independent replica(s), one per GPU (best multi-user throughput)")
        }
        Strategy::TensorParallel { degree } => format!("tensor parallel across {degree} GPUs{}", reps(p.replicas)),
        Strategy::ExpertParallel { degree } => format!(
            "expert parallel across {degree} GPUs (experts sharded, attention tensor-parallel){}",
            reps(p.replicas)
        ),
        Strategy::PipelineParallel { stages } => format!("pipeline across {stages} GPUs"),
        Strategy::TieredExperts { gpus, vram_expert_bytes, host_expert_bytes } => format!(
            "tiered experts on {gpus} GPU(s): {} of experts in VRAM, {} in pinned host RAM",
            human(*vram_expert_bytes),
            human(*host_expert_bytes)
        ),
    };
    println!("  layout           {layout}");
    println!("  GPUs used        {:?}", p.gpus_used);
    println!("  weights / GPU    {}", human(p.weights_per_gpu.first().copied().unwrap_or(0)));
    println!("  KV + state room  {} per replica", human(p.kv_bytes));
    println!(
        "  users @ {context} ctx  {}   users @ 4k ctx  {}   (all replicas; max_seqs caps each)",
        p.max_full_context_seqs * p.replicas as u64,
        p.seqs_at_4k * p.replicas as u64
    );
    println!(
        "  decode estimate  ~{:.0} tok/s per stream, ~{:.0} with MTP/draft speculation",
        p.est_decode_tps, p.est_decode_tps_spec
    );
    for n in &p.notes {
        println!("  note             {n}");
    }
    println!("  (estimates from memory bandwidth and published card specs; measure on real hardware)");
    Ok(())
}

fn reps(n: usize) -> String {
    if n > 1 {
        format!(", x{n} replicas")
    } else {
        String::new()
    }
}

pub fn gpus() -> Result<()> {
    if !tllm_cuda::driver_present() {
        println!("No NVIDIA driver found.");
        println!("  VM / bare metal: install the NVIDIA driver (535+).");
        println!("  Docker: run with --gpus all (NVIDIA Container Toolkit).");
        println!("  Kubernetes: request nvidia.com/gpu and use the NVIDIA device plugin / GPU Operator.");
        return Ok(());
    }
    let list = tllm_cuda::discover()?;
    if list.is_empty() {
        println!("driver present, but no GPUs are visible (check CUDA_VISIBLE_DEVICES / NVIDIA_VISIBLE_DEVICES)");
    }
    for g in list {
        let f = gpu::features(g.cc);
        let caps = match f {
            Some(f) => {
                let mut v = vec![format!("{:?}", f.family)];
                if f.bf16 {
                    v.push("bf16".into())
                }
                if f.fp8 {
                    v.push("fp8".into())
                }
                if f.fp4 {
                    v.push("fp4".into())
                }
                if f.cp_async {
                    v.push("cp.async".into())
                }
                v.join(" ")
            }
            None => "UNSUPPORTED (needs Turing sm_75 or newer)".into(),
        };
        println!(
            "[{}] {:<28} {}  {} total, {} free, ~{:.0} GB/s  {}",
            g.ordinal,
            g.name,
            g.cc,
            human(g.total_bytes),
            human(g.free_bytes),
            g.mem_bw_gbs,
            caps
        );
    }
    Ok(())
}

pub async fn run_chat(explicit: Option<&Path>, a: RunArgs) -> Result<()> {
    let c = Config::load(explicit)?.config;
    let host = if c.server.host == "0.0.0.0" { "127.0.0.1".to_string() } else { c.server.host.clone() };
    let url = a.url.clone().unwrap_or_else(|| format!("http://{host}:{}", c.server.port));
    let key = a.api_key.clone().or_else(|| c.api_keys().ok().and_then(|k| k.keys().next().cloned()));
    let client = reqwest::Client::new();
    let mut messages: Vec<Value> = vec![];
    if let Some(s) = &a.system {
        messages.push(json!({"role": "system", "content": s}));
    }
    let one_shot = a.prompt.is_some();
    if !one_shot {
        eprintln!(
            "chatting with {} at {url}  (/bye to quit, /clear to reset)",
            a.model.as_deref().unwrap_or("default model")
        );
    }
    let mut pending = a.prompt.clone();
    loop {
        let line = match pending.take() {
            Some(p) => p,
            None => {
                eprint!(">>> ");
                std::io::stderr().flush().ok();
                let mut s = String::new();
                if std::io::stdin().read_line(&mut s)? == 0 {
                    break;
                }
                s.trim_end().to_string()
            }
        };
        match line.as_str() {
            "" => continue,
            "/bye" | "/exit" | "/quit" => break,
            "/clear" => {
                messages.retain(|m| m["role"] == "system");
                continue;
            }
            _ => {}
        }
        messages.push(json!({"role": "user", "content": line}));
        let mut body = json!({"messages": messages, "stream": true});
        if let Some(m) = &a.model {
            body["model"] = json!(m);
        }
        if let Some(t) = a.temperature {
            body["temperature"] = json!(t);
        }
        if a.mcp {
            body["tools"] = json!([{"type": "mcp", "server_label": "*"}]);
        }
        let mut req = client.post(format!("{url}/v1/chat/completions")).json(&body);
        if let Some(k) = &key {
            req = req.bearer_auth(k);
        }
        let resp = req.send().await.with_context(|| format!("cannot reach {url}; is `tuerillm serve` running?"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            bail!("{status}: {}", resp.text().await.unwrap_or_default());
        }
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut answer = String::new();
        let mut in_reasoning = false;
        while let Some(chunk) = stream.next().await {
            buf.push_str(&String::from_utf8_lossy(&chunk?));
            while let Some(nl) = buf.find('\n') {
                let line: String = buf.drain(..=nl).collect();
                let Some(data) = line.trim().strip_prefix("data: ") else { continue };
                if data == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(data).unwrap_or_default();
                if let Some(e) = v.get("error") {
                    eprintln!("\nerror: {}", e["message"]);
                }
                let d = &v["choices"][0]["delta"];
                if let Some(r) = d["reasoning_content"].as_str() {
                    if a.show_reasoning {
                        if !in_reasoning {
                            eprint!("\x1b[2m");
                            in_reasoning = true;
                        }
                        eprint!("{r}");
                    }
                }
                if let Some(t) = d["content"].as_str() {
                    if in_reasoning {
                        eprintln!("\x1b[0m");
                        in_reasoning = false;
                    }
                    print!("{t}");
                    answer.push_str(t);
                    std::io::stdout().flush().ok();
                }
                if let Some(calls) = d["tool_calls"].as_array() {
                    for call in calls {
                        println!(
                            "\n[tool call] {}({})",
                            call["function"]["name"].as_str().unwrap_or("?"),
                            call["function"]["arguments"].as_str().unwrap_or("")
                        );
                    }
                }
            }
        }
        println!();
        messages.push(json!({"role": "assistant", "content": answer}));
        if one_shot {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_parsing() {
        let g = simulate("4xL4").unwrap();
        assert_eq!(g.len(), 4);
        assert_eq!(g[0].cc, ComputeCap::new(8, 9));
        let g = simulate("2xL40S, 1xT4").unwrap();
        assert_eq!(g.len(), 3);
        assert_eq!(g[2].name, "Tesla T4");
        assert_eq!(simulate("RTX5090").unwrap()[0].cc, ComputeCap::new(12, 0));
        assert!(simulate("3xV100").is_err());
    }
}
