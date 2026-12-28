//! serve, pull, list, rm, show, plan, gpus, run.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tllm_core::arch::{Arch, ModelKind, ModelSpec};
use tllm_core::autotune::{autotune, AutoTuneRecommendation, HostHardware, TuneProfile};
use tllm_core::catalog;
use tllm_core::config::{default_write_path, write_atomic, Config, ModelEntry};
use tllm_core::gpu::{self, ComputeCap, GpuInfo};
use tllm_core::planner::{self, PlanInput, Strategy};
use tllm_gguf::Gguf;
use tllm_hub::{Hub, HubConfig, ModelRef};

use crate::{CatalogArgs, PlanArgs, PullArgs, RunArgs, SearchArgs, ServeArgs, TuneArgs};

const GIB: f64 = (1u64 << 30) as f64;

pub fn hub(c: &Config, allow_low_bit: bool) -> Result<Hub> {
    let allow = allow_low_bit || c.engine.allow_low_bit || c.engine.quant_policy != "strict";
    Ok(Hub::new(HubConfig {
        endpoint: c.hub.endpoint.clone(),
        token: c.hf_token(),
        cache_dir: c.cache_dir(),
        allow_low_bit: allow,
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

pub(crate) fn human(bytes: u64) -> String {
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
    } else if let Some(tp) = a.tensor_parallel_size {
        c.engine.parallel = if tp <= 1 { "dp1".into() } else { format!("tp{tp}") };
    } else if let Some(dp) = a.data_parallel_size {
        c.engine.parallel = format!("dp{dp}");
    } else if let Some(ep) = a.expert_parallel_size {
        c.engine.parallel = if ep <= 1 { "dp1".into() } else { format!("ep{ep}") };
    } else if let Some(pp) = a.pipeline_parallel_size {
        c.engine.parallel = if pp <= 1 { "dp1".into() } else { format!("pp{pp}") };
    }
    if let Some(frac) = a.gpu_memory_utilization {
        c.engine.gpu_memory_fraction = frac;
    }
    if a.max_context {
        c.engine.default_context = 0;
    } else if let Some(ctx) = a.max_model_len {
        c.engine.default_context = ctx;
    }
    if let Some(seqs) = a.max_num_seqs {
        c.engine.max_seqs = seqs;
    }
    if let Some(bt) = a.max_num_batched_tokens {
        c.engine.max_batch_tokens = bt;
    }
    if let Some(cps) = a.chunked_prefill_size {
        c.engine.chunked_prefill_size = cps;
    }
    if a.enable_chunked_prefill || a.enable_mixed_chunk {
        c.engine.enable_mixed_chunk = true;
    }
    if a.no_enable_chunked_prefill {
        c.engine.enable_mixed_chunk = false;
    }
    if let Some(sp) = a.schedule_policy {
        c.engine.schedule_policy = sp.to_ascii_lowercase();
    }
    if a.async_scheduling {
        c.engine.async_scheduling = true;
    }
    if a.no_async_scheduling {
        c.engine.async_scheduling = false;
    }
    if let Some(t) = a.long_prefill_token_threshold {
        c.engine.long_prefill_token_threshold = t;
    }
    if let Some(kvd) = a.kv_cache_dtype {
        c.engine.kv_cache_dtype = tllm_core::config::normalize_kv_cache_dtype(&kvd);
    } else {
        c.engine.kv_cache_dtype = tllm_core::config::normalize_kv_cache_dtype(&c.engine.kv_cache_dtype);
    }
    if let Some(bs) = a.block_size {
        c.engine.kv_block_size = bs;
    }
    if let Some(isq) = a.isq {
        c.engine.isq = isq;
    }
    if let Some(qp) = a.quant_policy {
        c.engine.quant_policy = qp;
    }
    if a.allow_low_bit {
        c.engine.allow_low_bit = true;
    }
    if a.enable_prefix_caching {
        c.engine.prefix_cache = true;
    }
    if a.no_enable_prefix_caching {
        c.engine.prefix_cache = false;
    }
    if a.enforce_eager {
        c.engine.cuda_graphs = false;
    }
    if let Some(cg_bs) = a.cuda_graph_max_bs {
        c.engine.cuda_graph_max_bs = cg_bs;
    }
    if !a.cuda_graph_sizes.is_empty() {
        let mut sizes = a.cuda_graph_sizes.clone();
        sizes.sort_unstable();
        sizes.dedup();
        c.engine.cuda_graph_batch_sizes = sizes.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    }
    if a.disable_custom_all_reduce {
        c.engine.allreduce_strategy = "host".into();
    } else if let Some(ar) = a.allreduce_strategy {
        c.engine.allreduce_strategy = ar.to_ascii_lowercase();
    }
    if let Some(sc_json) = &a.speculative_config {
        let v: serde_json::Value =
            serde_json::from_str(sc_json).with_context(|| format!("invalid --speculative-config JSON: {sc_json}"))?;
        if let Some(m) = v.get("method").or_else(|| v.get("algorithm")).and_then(|x| x.as_str()) {
            c.engine.speculative = tllm_core::config::normalize_speculative_mode(m);
        }
        if let Some(nt) = v
            .get("num_speculative_tokens")
            .or_else(|| v.get("spec_tokens"))
            .or_else(|| v.get("prompt_lookup_max"))
            .and_then(|x| x.as_u64())
        {
            c.engine.spec_tokens = nt as u32;
        }
        if let Some(dm) = v.get("model").or_else(|| v.get("draft_model")).and_then(|x| x.as_str()) {
            c.engine.spec_draft_model = dm.to_string();
        }
        if let Some(mb) = v.get("max_batch_size").or_else(|| v.get("spec_max_batch")).and_then(|x| x.as_u64()) {
            c.engine.spec_max_batch = mb as u32;
        }
    }
    if let Some(spec_mode) = a.speculative {
        c.engine.speculative = tllm_core::config::normalize_speculative_mode(&spec_mode);
    } else {
        c.engine.speculative = tllm_core::config::normalize_speculative_mode(&c.engine.speculative);
    }
    if let Some(dm) = a.speculative_model {
        c.engine.spec_draft_model = dm;
    }
    if let Some(st) = a.spec_tokens {
        c.engine.spec_tokens = st;
    }
    if let Some(smb) = a.spec_max_batch {
        c.engine.spec_max_batch = smb;
    }
    if a.spec_in_step {
        c.engine.spec_in_step = true;
    }
    if a.no_spec_in_step {
        c.engine.spec_in_step = false;
    }
    if let Some(cert) = a.tls_cert {
        c.server.tls_cert = cert;
    }
    if let Some(key) = a.tls_key {
        c.server.tls_key = key;
    }
    if a.tls_self_signed && (c.server.tls_cert.is_empty() || c.server.tls_key.is_empty()) {
        let cfg_path = explicit.map(Path::to_path_buf).or(loaded.file.clone()).unwrap_or_else(default_write_path);
        let (cert, key) = crate::tls::self_signed_paths(&cfg_path);
        if !(cert.exists() && key.exists()) {
            let hosts = crate::tls::default_san_hosts(&c);
            crate::tls::generate_self_signed(&cert, &key, &hosts)?;
            tracing::info!(cert = %cert.display(), ?hosts, "generated self-signed TLS certificate");
        }
        c.server.tls_cert = cert.to_string_lossy().into_owned();
        c.server.tls_key = key.to_string_lossy().into_owned();
        tracing::info!("HTTPS with a self-signed certificate; clients verify it with `--cacert {}`", c.server.tls_cert);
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
        let task_cli = a.task.clone().unwrap_or_default();
        c.models = a
            .models
            .iter()
            .map(|m| {
                if let Some((name, source)) = m.split_once('=') {
                    Ok(ModelEntry {
                        name: name.into(),
                        source: source.into(),
                        task: task_cli.clone(),
                        ..Default::default()
                    })
                } else {
                    let name = a.served_model_name.clone().unwrap_or_else(|| short_model_name(m));
                    Ok(ModelEntry {
                        name,
                        source: m.clone(),
                        task: task_cli.clone(),
                        default: true,
                        ..Default::default()
                    })
                }
            })
            .collect::<Result<_>>()?;
    } else if let Some(pos_src) = a.model_pos {
        let name = a.served_model_name.unwrap_or_else(|| short_model_name(&pos_src));
        c.models = vec![ModelEntry {
            name,
            source: pos_src,
            task: a.task.clone().unwrap_or_default(),
            default: true,
            ..Default::default()
        }];
    }
    let _ = (
        a.trust_remote_code,
        &a.dtype,
        a.enable_auto_tool_choice,
        &a.tool_call_parser,
        &a.reasoning_parser,
        a.no_enable_log_requests,
    ); // Compatibility flags accepted cleanly from vLLM / SGLang Helm charts.
    let chat_template_override = match &a.chat_template {
        Some(p) => {
            Some(std::fs::read_to_string(p).with_context(|| format!("reading --chat-template {}", p.display()))?)
        }
        None => None,
    };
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
                locals.push(HubResolvedPaths { main: dir.join("model.safetensors"), mmproj: None, draft: None });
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
    let mut discovered_gpus = Vec::new();
    if a.backend == "mock" {
        tracing::warn!("MOCK backend: responses are synthetic; for API integration testing only");
        for m in &c.models {
            let kind = infer_mock_kind(m);
            let mut rt = tllm_server::mock_runtime(&m.name, kind, 1);
            rt.source = m.source.clone();
            runtimes.push(rt);
        }
    } else {
        let gpus_all = tllm_cuda::discover()?;
        if a.autotune {
            if let Some((m0, loc0)) = c.models.first().zip(locals.first()) {
                let p0 = &loc0.main;
                let task_h = (!m0.task.is_empty()).then_some(m0.task.as_str());
                let spec0 = if p0.extension().and_then(|s| s.to_str()) == Some("gguf") {
                    ModelSpec::from_gguf(&Gguf::open(p0)?)?
                } else {
                    ModelSpec::from_hf_dir(p0, task_h)?
                };
                let prof = TuneProfile::parse(&a.tune_profile);
                let hw = HostHardware::detect(gpus_all.clone());
                let rec = autotune(&hw, &spec0, prof);
                tracing::info!(
                    "AutoTune ({:?}): layout={} kv={} isq={} ctx={} max_users={}",
                    prof,
                    rec.parallel,
                    rec.kv_cache_dtype,
                    rec.isq,
                    rec.recommended_context,
                    rec.max_simultaneous_users
                );
                rec.apply_to(&mut c);
            }
        }
        for (m, loc) in c.models.iter().zip(&locals) {
            let path = &loc.main;
            if let Some(dir) = embed_model_dir(m) {
                runtimes.push(hf_non_gguf_runtime(&c, m, &dir, &gpus_all)?);
                continue;
            }
            if path.extension().and_then(|s| s.to_str()) != Some("gguf") {
                runtimes.push(hf_non_gguf_runtime(&c, m, path, &gpus_all)?);
                continue;
            }
            let mut spec = {
                let g = Gguf::open(path)?;
                ModelSpec::from_gguf(&g)?
            };
            if let Some(tk) = ModelKind::from_task_str(&m.task) {
                spec.kind = tk;
            }
            let g = Gguf::open(path)?;
            if !spec.supported() {
                bail!(
                    "{}: architecture {:?} is not supported yet (see docs/VLLM_REPLACEMENT.md)",
                    m.name,
                    spec.arch.name()
                );
            }
            if !spec.below_quality_floor.is_empty() {
                if c.engine.quant_policy == "strict" && !c.engine.allow_low_bit {
                    bail!(
                        "{}: weights use {:?}, below 4-bit quality floor under quant_policy=strict; pass --allow-low-bit or set engine.quant_policy = \"warn\"",
                        m.name,
                        spec.below_quality_floor
                    );
                } else if c.engine.quant_policy == "warn" {
                    tracing::warn!(
                        "{}: serving sub-4-bit quantization {:?} — expect higher perplexity vs Q4_K/Q6_K/Q8_0",
                        m.name,
                        spec.below_quality_floor
                    );
                }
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
                "{}: {:?} ({} replica(s)) on GPUs {:?}, ~{:.0} tok/s single stream",
                m.name,
                plan.strategy,
                plan.replicas,
                plan.gpus_used,
                plan.est_decode_tps
            );
            let n_reps = plan.replicas.max(1);
            let gpus_per_rep = (plan.gpus_used.len() / n_reps).max(1);
            let spec_mode_req = if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
                "off".to_string()
            } else if !m.speculative.is_empty() {
                tllm_core::config::normalize_speculative_mode(&m.speculative)
            } else {
                c.engine.speculative.clone()
            };
            let eff_kv_dtype =
                if m.kv_cache_dtype.is_empty() { c.engine.kv_cache_dtype.as_str() } else { m.kv_cache_dtype.as_str() };
            let eff_kv_norm = tllm_core::config::normalize_kv_cache_dtype(eff_kv_dtype);
            let eff_isq = if m.isq.is_empty() { c.engine.isq.as_str() } else { m.isq.as_str() };
            let explicit_draft = if !c.engine.spec_draft_model.is_empty() {
                let dp = Path::new(&c.engine.spec_draft_model);
                dp.is_file().then(|| dp.to_path_buf())
            } else {
                None
            };
            let mut backends = Vec::with_capacity(n_reps);
            // An explicit capture list caps `cuda_graph_max_bs` at its largest size.
            let graph_sizes = tllm_core::config::parse_batch_sizes(&c.engine.cuda_graph_batch_sizes)?;
            for rep_idx in 0..n_reps {
                let rep_ordinals =
                    &plan.gpus_used[rep_idx * gpus_per_rep..((rep_idx + 1) * gpus_per_rep).min(plan.gpus_used.len())];
                let rep_gpus: Vec<GpuInfo> =
                    sel.iter().filter(|gpu_info| rep_ordinals.contains(&gpu_info.ordinal)).cloned().collect();
                let slice_gpus = if rep_gpus.is_empty() { sel.as_slice() } else { rep_gpus.as_slice() };
                backends.push(tllm_cuda::backend::load(tllm_cuda::backend::LoadRequest {
                    spec: &spec,
                    gguf: &g,
                    plan: &plan,
                    gpus: slice_gpus,
                    path: path.as_path(),
                    kv_cache_dtype: &eff_kv_norm,
                    kv_block_size: c.engine.kv_block_size as usize,
                    isq: eff_isq,
                    mmproj_override: loc.mmproj.clone(),
                    draft_override: explicit_draft.clone().or_else(|| loc.draft.clone()),
                    speculative: spec_mode_req.clone(),
                    gpu_memory_fraction: c.engine.gpu_memory_fraction as f32,
                    cuda_graphs: c.engine.cuda_graphs,
                    cuda_graph_max_bs: graph_sizes.last().map_or(c.engine.cuda_graph_max_bs as usize, |&m| m as usize),
                    cuda_graph_batch_sizes: graph_sizes.iter().map(|&b| b as usize).collect(),
                    chunked_prefill_size: c.engine.chunked_prefill_size as usize,
                    allreduce_strategy: c.engine.allreduce_strategy.clone(),
                })?);
            }
            runtimes.push(runtime_from(&c, m, &g, &spec, backends, chat_template_override.as_deref())?);
        }
        discovered_gpus = gpus_all;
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
    let state = tllm_server::build_state_with_meta(c, loaded.file, discovered_gpus, runtimes, mcp)?;
    tllm_server::run(state).await
}

/// If a model's source is a local directory holding a safetensors embed model (model
/// weights + `tokenizer.json`), return that directory. Such models are served directly
/// rather than pulled/opened as GGUF.
fn embed_model_dir(m: &ModelEntry) -> Option<PathBuf> {
    let dir = PathBuf::from(&m.source);
    (dir.is_dir() && dir.join("model.safetensors").exists() && dir.join("tokenizer.json").exists()).then_some(dir)
}

fn infer_mock_kind(m: &ModelEntry) -> ModelKind {
    if let Some(k) = ModelKind::from_task_str(&m.task) {
        return k;
    }
    let l = format!("{} {}", m.name, m.source).to_ascii_lowercase();
    if l.contains("whisper") || l.contains("moonshine") || l.contains("parakeet") || l.contains("stt") {
        ModelKind::Stt
    } else if l.contains("kokoro")
        || l.contains("parler")
        || l.contains("orpheus")
        || l.contains("bark")
        || l.contains("tts")
    {
        ModelKind::Tts
    } else if l.contains("music") || l.contains("ace-step") || l.contains("stable-audio") {
        ModelKind::Music
    } else if l.contains("wan")
        || l.contains("ltx-video")
        || l.contains("cogvideo")
        || l.contains("hunyuan")
        || l.contains("video")
    {
        ModelKind::Video
    } else if l.contains("omni") || l.contains("ultravox") || l.contains("minicpm-o") {
        ModelKind::Omni
    } else if l.contains("rerank") {
        ModelKind::Reranker
    } else if l.contains("classif") || l.contains("sentiment") {
        ModelKind::Classifier
    } else if l.contains("embed") || l.contains("bge") || l.contains("bert") || l.contains("roberta") {
        ModelKind::Embedding
    } else {
        ModelKind::Chat
    }
}

/// Build a servable runtime for any non-GGUF Hugging Face model directory (`Safetensors`, `ONNX`, `BIN`):
/// Mistral Embed tower, BERT/RoBERTa/XLM-R/ModernBERT/BGE embeddings & rerankers & classifiers,
/// Whisper/Moonshine STT, Kokoro/Parler/Orpheus TTS, ACE-Step/MusicGen, and Wan2.1/LTX-Video!
fn hf_non_gguf_runtime(
    c: &Config,
    m: &ModelEntry,
    path_or_dir: &Path,
    gpus_all: &[GpuInfo],
) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::engine::{spawn, Backend, EngineOptions};
    let dir = if path_or_dir.is_file() { path_or_dir.parent().unwrap_or(path_or_dir) } else { path_or_dir };
    let task_hint = (!m.task.is_empty()).then_some(m.task.as_str());
    let spec = ModelSpec::from_hf_dir(dir, task_hint)?;
    let tok = Arc::new(tllm_core::tokenizer::Tokenizer::from_hf_dir(dir)?);
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let eos = tok.eos;

    let sel = gpu::select(gpus_all, if m.gpus.is_empty() { &c.engine.gpus } else { &m.gpus });
    let ordinal = sel.first().map(|g| g.ordinal as usize).unwrap_or(0);

    let (arch, kind, max_ctx, backend): (Arch, ModelKind, usize, Box<dyn Backend>) =
        if spec.arch == Arch::MistralContrastive && dir.join("model.safetensors").is_file() && !gpus_all.is_empty() {
            let be = tllm_cuda::embed::EmbedBackend::load(
                dir.join("model.safetensors"),
                ordinal,
                tllm_cuda::embed::EmbedConfig::default(),
            )
            .with_context(|| format!("load Mistral Embed model {}", m.name))?;
            (Arch::MistralContrastive, ModelKind::Embedding, 8192, Box::new(be))
        } else if spec.kind.is_bert_family() || spec.arch == Arch::GgufEmbed {
            let hint = ModelKind::from_task_str(&m.task).or(Some(spec.kind));
            let be = tllm_cuda::media_st::SafetensorsBertBackend::load(dir, hint)
                .with_context(|| format!("load Safetensors BERT model {}", m.name))?;
            let k = be.kind();
            let ctx = be.info().max_context;
            (Arch::GgufEmbed, k, ctx, Box::new(be))
        } else {
            let be = tllm_cuda::media_st::HfMediaBackend::load(dir, spec.kind, tok.clone())
                .with_context(|| format!("load HF media model {}", m.name))?;
            (spec.arch.clone(), spec.kind, spec.max_context as usize, Box::new(be))
        };

    tracing::info!("{}: loaded {} [{}] from {}", m.name, kind.as_str(), arch.name(), dir.display());
    let replica = spawn(
        backend,
        EngineOptions {
            max_batch_tokens: c.engine.max_batch_tokens as usize,
            max_seqs: c.engine.max_seqs as usize,
            prefix_cache: false,
            enable_mixed_chunk: c.engine.enable_mixed_chunk,
            schedule_policy: tllm_core::scheduler::SchedulePolicy::parse(&c.engine.schedule_policy),
            async_scheduling: c.engine.async_scheduling,
            long_prefill_token_threshold: c.engine.long_prefill_token_threshold as usize,
            ..Default::default()
        },
        &m.name,
    );
    Ok(tllm_server::ModelRuntime {
        name: m.name.clone(),
        arch,
        kind,
        tokenizer: tok,
        grammar_pieces,
        special_mask,
        template: None,
        replicas: vec![replica],
        stop_ids: eos.into_iter().collect(),
        max_context: max_ctx.max(512),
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
    chat_template_override: Option<&str>,
) -> Result<tllm_server::ModelRuntime> {
    use tllm_core::engine::{spawn, EngineOptions};
    let tok = tllm_core::tokenizer::Tokenizer::from_gguf(g)?;
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let tid = |s: &str| tok.token_id(s);
    let bos = tok.bos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let eos = tok.eos.map(|b| tok.decode(&[b], false)).unwrap_or_default();
    let template = match chat_template_override.or_else(|| g.get_str("tokenizer.chat_template")) {
        Some(src) => Some(tllm_core::template::ChatTemplate::new(src, &bos, &eos)?),
        None => None,
    };
    // End-of-turn markers across Llama-3, Qwen/ChatML, Mistral, Gemma, Glimmer, Command-R, DeepSeek.
    let mut stop_ids: Vec<u32> = tok.eos.into_iter().collect();
    for s in [
        "<|eot|>",
        "<|eot_id|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|call|>",
        "<|end|>",
        "<end_of_turn>",
        "<eos>",
        "<|tool_response>",
        "<|END_OF_TURN_TOKEN|>",
        "<｜end▁of▁sentence｜>",
    ] {
        if let Some(id) = tid(s) {
            stop_ids.push(id);
        }
    }
    stop_ids.sort_unstable();
    stop_ids.dedup();
    // `UniversalBackend`, `GemmaBackend` (`enable_paged_kv`), and `MuseGlimmerTpBackend` (`enable_paged_kv`)
    // honor `block_table` through `PagedKvPool`, so automatic prefix caching works end-to-end!
    // Only recurrent-SSM `NemoChonk` (and single-GPU contiguous `MuseGlimmer` fallback) disable it.
    let single_gpu_glimmer = spec.arch == tllm_core::arch::Arch::MuseGlimmer && c.engine.parallel == "dp1";
    let prefix_cache =
        c.engine.prefix_cache && !matches!(spec.arch, tllm_core::arch::Arch::NemoChonk) && !single_gpu_glimmer;
    let spec_mode_str = if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
        "off".to_string()
    } else if !m.speculative.is_empty() {
        tllm_core::config::normalize_speculative_mode(&m.speculative)
    } else {
        tllm_core::config::normalize_speculative_mode(&c.engine.speculative)
    };
    let spec_tok_cnt = (if m.spec_tokens > 0 { m.spec_tokens } else { c.engine.spec_tokens }) as usize;
    let ngram_spec_tokens = if spec_mode_str == "ngram" { spec_tok_cnt } else { 0 };
    let model_spec_tokens =
        if matches!(spec_mode_str.as_str(), "auto" | "on" | "dflash" | "mtp" | "draft") { spec_tok_cnt } else { 0 };
    // Model-native drafters (`DFlash2` block-diffusion on `MuseGlimmer` and 1-layer `MTP` on
    // `NemoChonk`) always propose their full `spec_tok_cnt` depth: `verify_draft` runs `K + 1`
    // rows in a single weight-bandwidth-bound `gemv_*_v4` pass, whereas adaptive shrinking is
    // reserved for zero-model `ngram` lookup.
    let is_fixed_model_spec = model_spec_tokens > 0;
    let eff_max_batch = (if m.max_batch_tokens > 0 { m.max_batch_tokens } else { c.engine.max_batch_tokens }) as usize;
    let eff_max_seqs = (if m.max_seqs > 0 { m.max_seqs } else { c.engine.max_seqs }) as usize;
    let sched_policy = tllm_core::scheduler::SchedulePolicy::parse(&c.engine.schedule_policy);
    // TP `MuseGlimmer` + `DFlash2`: batched spec rounds inside the step by default. Its `AdaptiveK`
    // controller measures plain decode vs draft+verify per batch size and drafts nothing (plain
    // decode) when spec does not pay, so B = 2..spec_max_batch is safe; production always has
    // background sequences, so B = 1-only spec would never run. `TLLM_SPEC_IN_STEP=0` opts out.
    let spec_in_step = c.engine.spec_in_step
        || (spec.arch == tllm_core::arch::Arch::MuseGlimmer && model_spec_tokens > 0 && !single_gpu_glimmer);
    let replicas = backends
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            spawn(
                b,
                EngineOptions {
                    max_batch_tokens: eff_max_batch,
                    max_seqs: eff_max_seqs,
                    prefix_cache,
                    ngram_spec_tokens,
                    model_spec_tokens,
                    spec_max_batch: c.engine.spec_max_batch as usize,
                    enable_mixed_chunk: c.engine.enable_mixed_chunk,
                    schedule_policy: sched_policy,
                    fixed_spec_block: is_fixed_model_spec,
                    async_scheduling: c.engine.async_scheduling,
                    spec_in_step,
                    long_prefill_token_threshold: c.engine.long_prefill_token_threshold as usize,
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
        grammar_pieces,
        special_mask,
        template,
        max_context: effective_context(c, m, spec) as usize,
        replicas,
        stop_ids,
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        source: m.source.clone(),
    })
}

fn effective_context(c: &Config, m: &ModelEntry, spec: &ModelSpec) -> u64 {
    let raw = if m.context > 0 { m.context as u64 } else { c.engine.default_context as u64 };
    if raw == 0 {
        spec.max_context
    } else {
        raw.min(spec.max_context)
    }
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

struct HubResolvedPaths {
    main: PathBuf,
    mmproj: Option<PathBuf>,
    draft: Option<PathBuf>,
}

async fn ensure_local(h: &Hub, c: &Config, m: &ModelEntry) -> Result<HubResolvedPaths> {
    let apply_entry_draft = |manifest_draft: Option<PathBuf>| -> Option<PathBuf> {
        if m.draft.is_empty() {
            manifest_draft
        } else if m.draft.eq_ignore_ascii_case("off") || m.draft.eq_ignore_ascii_case("none") {
            None
        } else {
            let dp = Path::new(&m.draft);
            if dp.is_file() {
                Some(dp.to_path_buf())
            } else {
                manifest_draft
            }
        }
    };
    let p = Path::new(&m.source);
    if p.exists() {
        return Ok(HubResolvedPaths { main: p.to_path_buf(), mmproj: None, draft: apply_entry_draft(None) });
    }
    let r = ModelRef::parse(&m.source)
        .with_context(|| format!("model {}: source {:?} is neither a file nor a Hugging Face ref", m.name, m.source))?;
    if let Some(l) = h.find_local(&r) {
        return Ok(HubResolvedPaths { main: l.main, mmproj: l.mmproj, draft: apply_entry_draft(l.draft) });
    }
    if c.hub.offline {
        bail!("model {} ({}) is not in {} and hub.offline is set", m.name, m.source, c.cache_dir().display());
    }
    tracing::info!("pulling {} for model {}", m.source, m.name);
    let l = h.pull(&r, progress_printer()).await?;
    Ok(HubResolvedPaths { main: l.main, mmproj: l.mmproj, draft: apply_entry_draft(l.draft) })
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
    let hf_filter: Option<&str> = match a.modality.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("all") => None,
        Some("gguf") => Some("gguf"),
        Some("stt") | Some("asr") | Some("whisper") => Some("automatic-speech-recognition"),
        Some("tts") | Some("speech") => Some("text-to-speech"),
        Some("music") | Some("audio") => Some("text-to-audio"),
        Some("video") => Some("text-to-video"),
        Some("bert") | Some("embed") | Some("embeddings") => Some("sentence-similarity"),
        Some("rerank") | Some("classify") => Some("text-classification"),
        Some("omni") => None,
        _ if a.all => None,
        _ => Some("gguf"),
    };
    let hits = h.search_filtered(&query, hf_filter, a.limit).await?;
    if hits.is_empty() {
        println!("no Hugging Face models found for {query:?}");
        println!("tip: pass `--all` to search Safetensors & ONNX as well as GGUF, or run `tuerillm catalog`");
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
pub(crate) async fn open_for_inspect(c: &Config, source: &str) -> Result<(Gguf, String)> {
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
    let (s, from) = open_spec_any(&c, model, None).await?;
    println!("{}  [{}]  {}", s.name, s.arch.name(), from);
    println!("  supported        {}", if s.supported() { "yes" } else { "no" });
    println!("  kind             {}", s.kind.as_str());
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
    let (spec, from) = open_spec_any(&c, &a.model, None).await?;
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

pub(crate) async fn open_spec_any(c: &Config, source: &str, task_hint: Option<&str>) -> Result<(ModelSpec, String)> {
    let p = Path::new(source);
    if p.exists() {
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("gguf") {
            return Ok((ModelSpec::from_gguf(&Gguf::open(p)?)?, p.display().to_string()));
        }
        return Ok((ModelSpec::from_hf_dir(p, task_hint)?, p.display().to_string()));
    }
    let h = hub(c, true)?;
    if let Ok(r) = ModelRef::parse(source) {
        if let Some(l) = h.find_local(&r) {
            if l.main.extension().and_then(|s| s.to_str()) == Some("gguf") {
                return Ok((ModelSpec::from_gguf(&Gguf::open(&l.main)?)?, l.main.display().to_string()));
            }
            return Ok((ModelSpec::from_hf_dir(&l.main, task_hint)?, l.main.display().to_string()));
        }
    }
    let (g, from) = open_for_inspect(c, source).await?;
    Ok((ModelSpec::from_gguf(&g)?, from))
}

pub(crate) fn print_autotune_report(rec: &AutoTuneRecommendation) {
    println!("\nTueriLLM Detect & AutoTune — {} ({})", rec.model_name, rec.model_kind);
    println!("  Profile:                  {:?}", rec.profile);
    println!(
        "  GPU Placement:            {} (gpus = {}, replicas = {})",
        rec.parallel, rec.gpus_selected, rec.replicas
    );
    println!("  VRAM Fraction:            {:.2}", rec.gpu_memory_fraction);
    println!("  KV Cache Precision:       {} (block_size = {})", rec.kv_cache_dtype, rec.kv_block_size);
    println!("  In-Situ Quant (ISQ):      {}", rec.isq);
    println!("  Recommended Context:      {} tokens", rec.recommended_context);
    println!("  Max Simultaneous Users:   {}", rec.max_simultaneous_users);
    println!("  Max Batched Tokens/Step:  {}", rec.max_batch_tokens);
    println!(
        "  Prefix Cache:             {}  |  Speculative: {} ({} tokens)",
        rec.prefix_cache, rec.speculative, rec.spec_tokens
    );
    if rec.est_single_stream_tps > 0.0 {
        println!(
            "  Throughput Estimate:      ~{:.0} tok/s single stream  |  ~{:.0} tok/s aggregate multi-user",
            rec.est_single_stream_tps, rec.est_aggregate_tps
        );
    }
    for r in &rec.rationale {
        println!("  • {r}");
    }
}

/// `tuerillm tune [MODEL]` — 1-step GPU + model detect-and-autotune.
pub async fn tune(explicit: Option<&Path>, a: TuneArgs) -> Result<()> {
    let (mut c, cfg_path) = if let Some(exp) = explicit.filter(|p| !p.exists()) {
        (Config::default(), exp.to_path_buf())
    } else {
        let loaded = Config::load(explicit)?;
        let p = loaded.file.or_else(|| explicit.map(Path::to_path_buf)).unwrap_or_else(default_write_path);
        (loaded.config, p)
    };
    let target = a
        .model
        .or_else(|| c.models.first().map(|m| m.source.clone()))
        .context("specify a MODEL (e.g. `tuerillm tune Qwen/Qwen3-8B-GGUF`) or configure [[models]] first")?;
    let task_hint = a.task.as_deref().or_else(|| {
        c.models
            .iter()
            .find(|m| m.source == target || m.name == target)
            .and_then(|m| (!m.task.is_empty()).then_some(m.task.as_str()))
    });
    let (spec, _from) = open_spec_any(&c, &target, task_hint).await?;
    let gpus = match &a.simulate {
        Some(s) => simulate(s)?,
        None => tllm_cuda::discover()?,
    };
    let hw = HostHardware::detect(gpus);
    let prof = TuneProfile::parse(&a.profile);
    let rec = autotune(&hw, &spec, prof);
    if a.apply {
        rec.apply_to(&mut c);
        write_atomic(&cfg_path, &c.to_toml_string()?)?;
    }
    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "applied": a.apply,
                "config_path": cfg_path.display().to_string(),
                "hardware": hw,
                "recommendation": rec,
            }))?
        );
        return Ok(());
    }
    print_autotune_report(&rec);
    if a.apply {
        println!("\n✓ Applied AutoTuned configuration to {}", cfg_path.display());
    } else {
        println!(
            "\nTip: re-run with `--apply` to save to {}, or pass `--autotune` to `tuerillm serve`.",
            cfg_path.display()
        );
    }
    Ok(())
}

/// `tuerillm catalog` — list or pull curated popular multimodal Hugging Face models.
pub async fn catalog_cmd(explicit: Option<&Path>, a: CatalogArgs) -> Result<()> {
    let entries = catalog::by_modality(&a.modality);
    if a.json {
        println!("{}", serde_json::to_string_pretty(&entries)?);
        return Ok(());
    }
    if entries.is_empty() {
        bail!("unknown modality {:?}; try all, chat, omni, stt, tts, music, video, or bert", a.modality);
    }
    println!("{:>3}  {:<10} {:<38} {:<12} {:>7}  REPO", "#", "MODALITY", "MODEL", "FORMAT", "SIZE");
    for (i, e) in entries.iter().enumerate() {
        println!(
            "{:>3}  {:<10} {:<38} {:<12} {:>5.1}GB  {}",
            i + 1,
            e.kind.as_str(),
            e.label,
            e.format,
            e.approx_gb,
            e.source
        );
    }
    if let Some(n) = a.pull {
        let chosen = entries.get(n.wrapping_sub(1)).with_context(|| format!("no catalog entry #{n}"))?;
        pull(explicit, PullArgs { model: chosen.source.to_string(), allow_low_bit: true, dry_run: false }).await?;
    } else {
        println!("\nPull any entry with:  tuerillm catalog -m {} --pull <#>   or launch `tuerillm ui`", a.modality);
    }
    Ok(())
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
    let url = a.url.clone().unwrap_or_else(|| format!("{}://{host}:{}", crate::tls::scheme(&c), c.server.port));
    let key = a.api_key.clone().or_else(|| c.api_keys().ok().and_then(|k| k.keys().next().cloned()));
    let client = a.tls.client(&c)?;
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
