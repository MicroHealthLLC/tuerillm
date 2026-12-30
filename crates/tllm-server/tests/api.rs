//! End-to-end HTTP tests on the mock backend.

use serde_json::{json, Value};
use tllm_core::arch::ModelKind;
use tllm_core::config::Config;
use tllm_server::{build_state, mock_runtime, mock_runtime_with, router};

async fn serve(cfg: Config) -> String {
    let models = vec![mock_runtime("chat", ModelKind::Chat, 2), mock_runtime("embed", ModelKind::Embedding, 1)];
    let mut cfg = cfg;
    cfg.server.default_model = "chat".into();
    let st = build_state(cfg, models, None).unwrap();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
    format!("http://{addr}")
}

#[tokio::test]
async fn chat_models_embeddings_metrics() {
    let base = serve(Config::default()).await;
    let c = reqwest::Client::new();
    let models: Value = c.get(format!("{base}/v1/models")).send().await.unwrap().json().await.unwrap();
    assert_eq!(models["data"].as_array().unwrap().len(), 2);

    let r: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "temperature": 0}))
        .send().await.unwrap().json().await.unwrap();
    // Mock "generates" successive bytes after the prompt's final ':'.
    assert_eq!(r["choices"][0]["message"]["content"], ";<=>?");
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 5);

    let r: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0, "stop": ["?@"]}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(r["choices"][0]["message"]["content"], ";<=>", "stop string trimmed");

    let e: Value = c
        .post(format!("{base}/v1/embeddings"))
        .json(&json!({"model": "embed", "input": ["a", "b"], "dimensions": 256}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(e["data"].as_array().unwrap().len(), 2);
    assert_eq!(e["data"][0]["embedding"].as_array().unwrap().len(), 256);

    // Wrong endpoint for the model's type is 404 model_not_found (not 400): OpenAI-compatible,
    // and capability-blind gateway warmup/health sweeps tolerate a 404 but flag a 400.
    let bad =
        c.post(format!("{base}/v1/embeddings")).json(&json!({"model": "chat", "input": "a"})).send().await.unwrap();
    assert_eq!(bad.status(), 404);
    let body: Value = bad.json().await.unwrap();
    assert_eq!(body["error"]["code"], "model_not_found");

    let m = c.get(format!("{base}/metrics")).send().await.unwrap().text().await.unwrap();
    assert!(m.contains("tuerillm_generated_tokens_total{model=\"chat\""));
    assert_eq!(c.get(format!("{base}/readyz")).send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn streaming_sse() {
    let base = serve(Config::default()).await;
    let body = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0, "stream": true, "stream_options": {"include_usage": true}}))
        .send().await.unwrap().text().await.unwrap();
    let events: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(*events.last().unwrap(), "[DONE]");
    let text: String = events
        .iter()
        .filter_map(|e| serde_json::from_str::<Value>(e).ok())
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect();
    assert_eq!(text, ";<=");
    assert!(body.contains("\"finish_reason\":\"length\""));
    assert!(body.contains("\"usage\""));
}

#[tokio::test]
async fn api_keys_and_rate_limit() {
    let mut cfg = Config::default();
    cfg.server.api_keys = vec!["team-a:sk-a".into()];
    cfg.limits.requests_per_minute = 2;
    let base = serve(cfg).await;
    let c = reqwest::Client::new();
    assert_eq!(c.get(format!("{base}/v1/models")).send().await.unwrap().status(), 401);
    assert_eq!(c.get(format!("{base}/v1/models")).bearer_auth("wrong").send().await.unwrap().status(), 401);
    assert_eq!(c.get(format!("{base}/v1/models")).bearer_auth("sk-a").send().await.unwrap().status(), 200);
    assert_eq!(c.get(format!("{base}/v1/models")).bearer_auth("sk-a").send().await.unwrap().status(), 200);
    let r = c.get(format!("{base}/v1/models")).bearer_auth("sk-a").send().await.unwrap();
    assert_eq!(r.status(), 429);
    assert!(r.headers().contains_key("retry-after"));
    // Health probes never need a key.
    assert_eq!(c.get(format!("{base}/healthz")).send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn hashed_keys_acls_token_quotas_and_ssrf() {
    use tllm_core::config::{hash_api_key, KeyPolicy};
    let mut cfg = Config::default();
    let secret_chat_only = "sk-chat-tenant-secret";
    cfg.key_policies.push(KeyPolicy {
        name: "chat-team".into(),
        key: hash_api_key(secret_chat_only),
        role: "inference".into(),
        models: vec!["chat".into()],
        allow_mcp: false,
        requests_per_minute: 0,
        tokens_per_minute: 10,
        daily_token_budget: 15,
        max_concurrent: 4,
    });
    let base = serve(cfg).await;
    let c = reqwest::Client::new();

    // Hashed key authenticates for allowed model `chat`, but is forbidden (403) on `embed`!
    let denied = c
        .post(format!("{base}/v1/embeddings"))
        .bearer_auth(secret_chat_only)
        .json(&json!({"model": "embed", "input": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(denied.status(), 403);

    // SSRF guard blocks cloud metadata & loopback image_url before reaching vision backend!
    let ssrf = c
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(secret_chat_only)
        .json(&json!({
            "model": "chat",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}}
            ]}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ssrf.status(), 403);

    // Allowed chat call consumes >10 total tokens -> next call hits TPM (429 tokens_per_minute_exceeded)!
    let ok = c
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(secret_chat_only)
        .json(&json!({"model": "chat", "messages": [{"role": "user", "content": "hello world"}], "max_tokens": 5, "temperature": 0}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 200);
    assert_eq!(ok.headers().get("x-content-type-options").unwrap(), "nosniff");

    let tpm_hit = c
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(secret_chat_only)
        .json(&json!({"model": "chat", "messages": [{"role": "user", "content": "again"}], "max_tokens": 2}))
        .send()
        .await
        .unwrap();
    assert_eq!(tpm_hit.status(), 429);
    let err_body: Value = tpm_hit.json().await.unwrap();
    assert_eq!(err_body["error"]["code"], "tokens_per_minute_exceeded");
}

#[tokio::test]
async fn vllm_tokenize_responses_multi_n_and_json_schema() {
    let base = serve(Config::default()).await;
    let c = reqwest::Client::new();

    // /version
    let ver: Value = c.get(format!("{base}/version")).send().await.unwrap().json().await.unwrap();
    assert_eq!(ver["engine"], "tuerillm");

    // /v1/tokenize -> /v1/detokenize roundtrip
    let tok: Value = c
        .post(format!("{base}/v1/tokenize"))
        .json(&json!({"model": "chat", "prompt": "Pure Rust GGUF"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids = tok["tokens"].as_array().unwrap();
    assert_eq!(tok["count"], ids.len());
    let detok: Value = c
        .post(format!("{base}/v1/detokenize"))
        .json(&json!({"model": "chat", "tokens": ids}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(detok["prompt"], "Pure Rust GGUF");

    // /v1/responses OpenAI Responses API
    let resp: Value = c
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "chat", "input": "hi", "max_output_tokens": 4, "temperature": 0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp["object"], "response");
    assert_eq!(resp["output_text"], ";<=>");

    // n = 3 multi-choice completions
    let multi: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "chat", "messages": [{"role": "user", "content": "hi"}], "n": 3, "max_tokens": 3, "temperature": 0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(multi["choices"].as_array().unwrap().len(), 3);

    // JSON-Schema structured output (`response_format`): forces valid schema-compliant JSON even on MockBackend!
    let structured: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "chat",
            "messages": [{"role": "user", "content": "give status"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status_obj",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "ok": { "type": "boolean" },
                            "mode": { "type": "string", "enum": ["fast"] }
                        },
                        "required": ["ok", "mode"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content = structured["choices"][0]["message"]["content"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(content).expect("grammar must force valid JSON");
    assert!(parsed["ok"].is_boolean());
    assert_eq!(parsed["mode"], "fast");
}

#[tokio::test]
async fn multimodal_png_vision_splice_end_to_end() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tllm_core::arch::Arch;
    use tllm_core::engine::{spawn, Backend, BackendInfo, EngineOptions, ForwardItem, MockBackend};
    use tllm_core::tokenizer::Tokenizer;
    use tllm_server::ModelRuntime;

    let seen_overrides = Arc::new(AtomicUsize::new(0));
    struct MockVisionBackend {
        inner: MockBackend,
        seen: Arc<AtomicUsize>,
    }
    impl Backend for MockVisionBackend {
        fn info(&self) -> BackendInfo {
            self.inner.info()
        }
        fn forward(&mut self, items: &[ForwardItem]) -> anyhow::Result<Vec<Vec<f32>>> {
            for it in items {
                self.seen.fetch_add(it.embed_overrides.len(), Ordering::Relaxed);
            }
            self.inner.forward(items)
        }
        fn embed(&mut self, inputs: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<f32>>> {
            self.inner.embed(inputs)
        }
        fn encode_image(
            &mut self,
            width: usize,
            height: usize,
            rgb: &[u8],
        ) -> anyhow::Result<Option<(usize, Vec<f32>)>> {
            assert_eq!((width, height), (1, 1));
            assert_eq!(rgb, &[255, 0, 0]);
            // Emit 4 soft tokens of hidden dim 16:
            Ok(Some((4, vec![0.5f32; 4 * 16])))
        }
    }

    let tok = Tokenizer::bytes_only();
    let grammar_pieces = Arc::new(tok.grammar_pieces());
    let special_mask = Arc::new(tok.special_mask().to_vec());
    let rep = spawn(
        Box::new(MockVisionBackend { inner: MockBackend::new(tok.vocab_size()), seen: seen_overrides.clone() }),
        EngineOptions { max_batch_tokens: 512, max_seqs: 16, prefix_cache: false, ..Default::default() },
        "vlm-0",
    );
    let vlm = ModelRuntime {
        name: "vlm".into(),
        arch: Arch::Gemma4,
        kind: ModelKind::Chat,
        stop_ids: vec![],
        tokenizer: Arc::new(tok),
        grammar_pieces,
        special_mask,
        template: None,
        replicas: vec![rep],
        max_context: 4096,
        created: 0,
        source: "mock-vlm".into(),
    };

    let mut cfg = Config::default();
    cfg.server.default_model = "vlm".into();
    let st = build_state(cfg, vec![vlm], None).unwrap();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
    let base = format!("http://{addr}");

    let c = reqwest::Client::new();
    let red_1x1_png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let r: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "vlm",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": red_1x1_png}}
                ]
            }],
            "max_tokens": 3,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r["usage"]["completion_tokens"], 3);
    assert_eq!(seen_overrides.load(Ordering::Relaxed), 4, "all 4 vision soft tokens must reach Backend::forward");
}

#[tokio::test]
async fn multimodal_stt_tts_music_video_omni_bert_and_mcp_admin() {
    use tllm_core::config::{hash_api_key, KeyPolicy};
    use tllm_core::media::{decode_wav_mono_f32, encode_wav_pcm16};
    use tllm_server::vision::{base64_decode, base64_encode};

    let models = vec![
        mock_runtime("omni", ModelKind::Omni, 1),
        mock_runtime("whisper", ModelKind::Stt, 1),
        mock_runtime("kokoro", ModelKind::Tts, 1),
        mock_runtime("musicgen", ModelKind::Music, 1),
        mock_runtime("wan", ModelKind::Video, 1),
        mock_runtime("bge-rerank", ModelKind::Reranker, 1),
    ];
    let mut cfg = Config::default();
    cfg.server.default_model = "omni".into();
    let st = build_state(cfg, models, None).unwrap();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
    let base = format!("http://{addr}");
    let c = reqwest::Client::new();

    // 1. TTS (`POST /v1/audio/speech`) -> playable 24 kHz WAV round-tripped via `decode_wav_mono_f32`
    let speech_resp = c
        .post(format!("{base}/v1/audio/speech"))
        .json(&json!({ "model": "kokoro", "input": "Hello world from TueriLLM", "voice": "alloy", "speed": 1.0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(speech_resp.status(), 200);
    let wav_bytes = speech_resp.bytes().await.unwrap().to_vec();
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    let decoded = decode_wav_mono_f32(&wav_bytes).unwrap();
    assert_eq!(decoded.sample_rate, 24_000);
    assert!(!decoded.samples_mono.is_empty());

    // 2. STT (`POST /v1/audio/transcriptions`) — both JSON base64 WAV and multipart/form-data!
    let sample_wav = encode_wav_pcm16(16_000, 1, &vec![0.1f32; 8_000]);
    let stt_json: Value = c
        .post(format!("{base}/v1/audio/transcriptions"))
        .json(&json!({
            "model": "whisper",
            "audio": base64_encode(&sample_wav),
            "language": "en",
            "response_format": "verbose_json"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stt_json["text"].as_str().unwrap().contains("mel frames"));
    assert!(stt_json["duration"].as_f64().unwrap() > 0.4);

    let boundary = "----tuerillmtestboundary";
    let mut mp_body = Vec::new();
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&sample_wav);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let stt_mp: Value = c
        .post(format!("{base}/v1/audio/transcriptions"))
        .header("content-type", format!("multipart/form-data; boundary={boundary}"))
        .body(mp_body)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stt_mp["text"].as_str().unwrap().contains("mel frames"));

    // 3. Music Generation (`POST /v1/music/generations`)
    let music_resp: Value = c
        .post(format!("{base}/v1/music/generations"))
        .json(&json!({ "model": "musicgen", "prompt": "upbeat synthwave arpeggio", "duration": 1.0, "bpm": 124.0, "response_format": "b64_json" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(music_resp["data"][0]["channels"], 2);
    assert_eq!(music_resp["data"][0]["sample_rate"], 32_000);
    let music_wav = base64_decode(music_resp["data"][0]["b64_json"].as_str().unwrap()).unwrap();
    assert_eq!(&music_wav[0..4], b"RIFF");

    // 4. Video Generation (`POST /v1/videos/generations`)
    let vid_bytes = c
        .post(format!("{base}/v1/videos/generations"))
        .json(&json!({ "model": "wan", "prompt": "aurora over mountains", "width": 64, "height": 48, "fps": 8, "num_frames": 4 }))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(&vid_bytes[0..4], b"RIFF");
    assert_eq!(&vid_bytes[8..12], b"AVI ");

    // 5. BERT Cross-Encoder Rerank (`POST /v1/rerank`) & Classify (`POST /v1/classify`)
    let rr: Value = c
        .post(format!("{base}/v1/rerank"))
        .json(&json!({
            "model": "bge-rerank",
            "query": "rust gpu inference",
            "documents": ["apple pie recipe", "pure rust cuda ptx inference engine", "gardening tips"],
            "top_n": 2
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rr["results"].as_array().unwrap().len(), 2);
    assert!(
        rr["results"][0]["relevance_score"].as_f64().unwrap() >= rr["results"][1]["relevance_score"].as_f64().unwrap()
    );

    let cls: Value = c
        .post(format!("{base}/v1/classify"))
        .json(&json!({ "model": "bge-rerank", "input": ["great speed!", "low latency"] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cls["data"].as_array().unwrap().len(), 2);
    assert!(cls["data"][0]["score"].as_f64().is_some());

    // 6. Omni Multimodal (`input_audio` in + `modalities: ["text", "audio"]` out)
    let omni_r: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "omni",
            "modalities": ["text", "audio"],
            "audio": {"voice": "nova", "format": "wav"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": base64_encode(&sample_wav), "format": "wav"}},
                    {"type": "text", "text": "reply"}
                ]
            }],
            "max_tokens": 4,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let audio_b64 = omni_r["choices"][0]["message"]["audio"]["data"].as_str().expect("Omni must emit audio.data");
    let omni_wav = base64_decode(audio_b64).unwrap();
    assert_eq!(&omni_wav[0..4], b"RIFF");

    // 7. MCP Administration (`POST /mcp` JSON-RPC 2.0): open in local no-key mode
    let mcp_init: Value = c
        .post(format!("{base}/mcp"))
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-03-26" } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_init["result"]["serverInfo"]["name"], "tuerillm-admin");

    let mcp_tools: Value = c
        .post(format!("{base}/mcp"))
        .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tool_names: Vec<&str> =
        mcp_tools["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert!(tool_names.contains(&"tuerillm_autotune"));
    assert!(tool_names.contains(&"tuerillm_catalog_list"));

    let mcp_call: Value = c
        .post(format!("{base}/mcp"))
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "tuerillm_catalog_list", "arguments": { "modality": "video" } }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_call["result"]["isError"], false);
    assert!(!mcp_call["result"]["structuredContent"].as_array().unwrap().is_empty());

    // 8. Verify `/mcp` requires `role = "admin"` when API keys are configured!
    let locked_cfg = Config {
        key_policies: vec![
            KeyPolicy {
                name: "inf-user".into(),
                key: hash_api_key("sk-inf"),
                role: "inference".into(),
                allow_mcp: true,
                ..Default::default()
            },
            KeyPolicy {
                name: "ops-admin".into(),
                key: hash_api_key("sk-admin"),
                role: "admin".into(),
                allow_mcp: true,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let st_locked = build_state(locked_cfg, vec![mock_runtime("chat", ModelKind::Chat, 1)], None).unwrap();
    let l2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = l2.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l2, router(st_locked)).await.unwrap() });

    let denied = c
        .post(format!("http://{addr2}/mcp"))
        .bearer_auth("sk-inf")
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
        .send()
        .await
        .unwrap();
    assert_eq!(denied.status(), 403);

    let allowed = c
        .post(format!("http://{addr2}/mcp"))
        .bearer_auth("sk-admin")
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
        .send()
        .await
        .unwrap();
    assert_eq!(allowed.status(), 200);

    // 7. Dedicated `server.mcp_api_key` protects `/mcp` even when `/v1/*` is open (no inference keys).
    let mut mcp_only_cfg = Config::default();
    mcp_only_cfg.server.mcp_api_key = hash_api_key("sk-mcp-only");
    let st_mcp = build_state(mcp_only_cfg, vec![mock_runtime("chat", ModelKind::Chat, 1)], None).unwrap();
    let l3 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr3 = l3.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l3, router(st_mcp)).await.unwrap() });

    // Inference stays open when api_keys is empty.
    assert_eq!(c.get(format!("http://{addr3}/v1/models")).send().await.unwrap().status(), 200);
    // /mcp rejects missing or wrong key with 401.
    assert_eq!(
        c.post(format!("http://{addr3}/mcp"))
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        c.post(format!("http://{addr3}/mcp"))
            .bearer_auth("wrong-key")
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    // /mcp accepts both Bearer and x-api-key with the dedicated MCP key.
    assert_eq!(
        c.post(format!("http://{addr3}/mcp"))
            .bearer_auth("sk-mcp-only")
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        c.post(format!("http://{addr3}/mcp"))
            .header("x-api-key", "sk-mcp-only")
            .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );

    // 8. HS256 JWT mutual-auth mode (TueriDev Desktop Mode): protects /v1/*, /mcp, and /v1/tuerillm/shutdown.
    use tllm_core::jwt::{sign_hs256, JwtClaims};
    let secret = b"tueridev-ephemeral-256bit-session-secret";
    let mut jwt_cfg = Config::default();
    jwt_cfg.server.jwt_secret = String::from_utf8(secret.to_vec()).unwrap();
    let st_jwt = build_state(jwt_cfg, vec![mock_runtime("chat", ModelKind::Chat, 1)], None).unwrap();
    let mut shutdown_rx = st_jwt.shutdown_tx.subscribe();
    let l4 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr4 = l4.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l4, router(st_jwt)).await.unwrap() });

    // Unauthenticated /v1/models and /mcp both rejected with 401; /healthz remains open.
    assert_eq!(c.get(format!("http://{addr4}/healthz")).send().await.unwrap().status(), 200);
    assert_eq!(c.get(format!("http://{addr4}/v1/models")).send().await.unwrap().status(), 401);
    assert_eq!(
        c.post(format!("http://{addr4}/mcp"))
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    // Inference JWT can call /v1/models (200) but is forbidden on /mcp and /v1/tuerillm/shutdown (403).
    let inf_jwt = sign_hs256(secret, &JwtClaims::new("tueridev", "tueridev-local", "inference", 60)).unwrap();
    assert_eq!(c.get(format!("http://{addr4}/v1/models")).bearer_auth(&inf_jwt).send().await.unwrap().status(), 200);
    assert_eq!(
        c.post(format!("http://{addr4}/mcp"))
            .bearer_auth(&inf_jwt)
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        c.post(format!("http://{addr4}/v1/tuerillm/shutdown")).bearer_auth(&inf_jwt).send().await.unwrap().status(),
        403
    );

    // Admin JWT can call /mcp (200) and /v1/tuerillm/shutdown (200, triggers watch channel).
    let admin_jwt = sign_hs256(secret, &JwtClaims::new("tueridev", "tueridev-local", "admin", 60)).unwrap();
    assert_eq!(
        c.post(format!("http://{addr4}/mcp"))
            .bearer_auth(&admin_jwt)
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        c.post(format!("http://{addr4}/v1/tuerillm/shutdown")).bearer_auth(&admin_jwt).send().await.unwrap().status(),
        200
    );
    assert!(*shutdown_rx.borrow_and_update());
}

#[tokio::test]
async fn ignore_eos_stop_usage_completions_stream_usage_and_jpeg_vision() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tllm_core::arch::Arch;
    use tllm_core::engine::{spawn, Backend, BackendInfo, EngineOptions, ForwardItem, MockBackend};
    use tllm_core::tokenizer::Tokenizer;
    use tllm_server::vision::base64_encode;
    use tllm_server::ModelRuntime;

    // Build a model whose stop_ids contains token 60 (`'<'`, emitted right after `';'` = 59)!
    let mut rt = mock_runtime("eos-chat", ModelKind::Chat, 1);
    rt.stop_ids = vec![b'<' as u32];
    let seen_jpg = Arc::new(AtomicUsize::new(0));
    struct MockJpegBackend {
        inner: MockBackend,
        seen: Arc<AtomicUsize>,
    }
    impl Backend for MockJpegBackend {
        fn info(&self) -> BackendInfo {
            self.inner.info()
        }
        fn forward(&mut self, items: &[ForwardItem]) -> anyhow::Result<Vec<Vec<f32>>> {
            for it in items {
                self.seen.fetch_add(it.embed_overrides.len(), Ordering::Relaxed);
            }
            self.inner.forward(items)
        }
        fn embed(&mut self, inputs: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<f32>>> {
            self.inner.embed(inputs)
        }
        fn encode_image(
            &mut self,
            width: usize,
            height: usize,
            rgb: &[u8],
        ) -> anyhow::Result<Option<(usize, Vec<f32>)>> {
            assert_eq!((width, height), (8, 8));
            assert_eq!(&rgb[0..3], &[200, 200, 200]);
            Ok(Some((2, vec![0.25f32; 2 * 16])))
        }
    }
    let tok = Tokenizer::bytes_only();
    let vlm = ModelRuntime {
        name: "vlm-jpg".into(),
        arch: Arch::NemoChonk,
        kind: ModelKind::Chat,
        stop_ids: vec![],
        grammar_pieces: Arc::new(tok.grammar_pieces()),
        special_mask: Arc::new(tok.special_mask().to_vec()),
        tokenizer: Arc::new(tok),
        template: None,
        replicas: vec![spawn(
            Box::new(MockJpegBackend { inner: MockBackend::new(256), seen: seen_jpg.clone() }),
            EngineOptions { max_batch_tokens: 512, max_seqs: 8, prefix_cache: true, ..Default::default() },
            "vlm-jpg-0",
        )],
        max_context: 4096,
        created: 0,
        source: "mock-vlm-jpg".into(),
    };

    let mut cfg = Config::default();
    cfg.server.default_model = "eos-chat".into();
    let st = build_state(cfg, vec![rt, vlm], None).unwrap();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
    let base = format!("http://{addr}");
    let c = reqwest::Client::new();

    assert_eq!(c.get(format!("{base}/health")).send().await.unwrap().status(), 200);

    // 1. Without `ignore_eos`, generation stops at token `'<'` (1 visible char `";"`, finish_reason = "stop").
    let normal: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "eos-chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(normal["choices"][0]["finish_reason"], "stop");
    assert_eq!(normal["choices"][0]["message"]["content"], ";");

    // 2. With `ignore_eos: true`, generation ignores `'<'` and generates all 6 tokens (`";<=>?@"`), finish_reason = "length"!
    let ignored: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "eos-chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0, "ignore_eos": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ignored["choices"][0]["finish_reason"], "length");
    assert_eq!(ignored["choices"][0]["message"]["content"], ";<=>?@");
    assert_eq!(ignored["usage"]["completion_tokens"], 6);

    // 3. String `stop` sequence reports accurate non-zero `usage`!
    let stopped: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "eos-chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "temperature": 0, "ignore_eos": true, "stop": ["?@"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stopped["choices"][0]["finish_reason"], "stop");
    assert_eq!(stopped["choices"][0]["message"]["content"], ";<=>");
    assert!(stopped["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(stopped["usage"]["completion_tokens"], 6);
    assert_eq!(stopped["usage"]["total_tokens"], stopped["usage"]["prompt_tokens"].as_u64().unwrap() + 6);

    // 4. `/v1/completions` streaming with `stream_options: {"include_usage": true}` + `ignore_eos: true`!
    let cmpl_sse = c
        .post(format!("{base}/v1/completions"))
        .json(&json!({
            "model": "eos-chat",
            "prompt": "user: hi\nassistant:",
            "max_tokens": 4,
            "temperature": 0,
            "ignore_eos": true,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let events: Vec<&str> = cmpl_sse.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(*events.last().unwrap(), "[DONE]");
    let usage_chunk: Value = serde_json::from_str(events[events.len() - 2]).unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 4);

    // 5. Multimodal baseline JPEG (`data:image/jpeg;base64,...`) end-to-end through `/v1/chat/completions`!
    // Minimal 8x8 grayscale JPEG (value = 200, DC = +576 -> s=10 `1010` + `1001000000` + EOB `0` + pad `1` = `0xA9, 0x01`):
    let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    jpg.extend(std::iter::repeat_n(1u8, 64));
    jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 31, 0x00, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    jpg.extend(0u8..12u8);
    jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 21, 0x10, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x08]);
    jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0, 0xA9, 0x01, 0xFF, 0xD9]);
    let jpg_uri = format!("data:image/jpeg;base64,{}", base64_encode(&jpg));
    let vr: Value = c
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "vlm-jpg",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": jpg_uri}}
            ]}],
            "max_tokens": 2,
            "temperature": 0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(vr["usage"]["completion_tokens"], 2);
    assert_eq!(seen_jpg.load(Ordering::Relaxed), 2);
}

/// Async (overlap) scheduling end to end: concurrent streamed and non-streamed completions are
/// byte-identical to the synchronous engine, SSE chunks arrive in order, and usage is exact.
#[tokio::test]
async fn async_scheduling_streams_identically_over_http() {
    async fn serve_with(async_scheduling: bool) -> String {
        let opts = tllm_core::engine::EngineOptions {
            max_batch_tokens: 64,
            max_seqs: 8,
            async_scheduling,
            ..Default::default()
        };
        let mut cfg = Config::default();
        cfg.server.default_model = "chat".into();
        let st = build_state(cfg, vec![mock_runtime_with("chat", ModelKind::Chat, 1, opts)], None).unwrap();
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
        format!("http://{addr}")
    }
    async fn run(base: &str) -> Vec<String> {
        let c = reqwest::Client::new();
        let futs = (0..6).map(|i| {
            let c = c.clone();
            let base = base.to_string();
            async move {
                let body = json!({
                    "messages": [{"role": "user", "content": format!("hello {i}")}],
                    "max_tokens": 6 + i,
                    "temperature": 0,
                    "stream": i % 2 == 0,
                    "stream_options": {"include_usage": true},
                });
                let r = c.post(format!("{base}/v1/chat/completions")).json(&body).send().await.unwrap();
                if i % 2 == 1 {
                    let v: Value = r.json().await.unwrap();
                    assert_eq!(v["usage"]["completion_tokens"], 6 + i);
                    return v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
                }
                let text = r.text().await.unwrap();
                let mut content = String::new();
                let mut usage = None;
                for line in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
                    if line == "[DONE]" {
                        break;
                    }
                    let v: Value = serde_json::from_str(line).unwrap();
                    if let Some(d) = v["choices"][0]["delta"]["content"].as_str() {
                        content.push_str(d);
                    }
                    if v["usage"].is_object() {
                        usage = Some(v["usage"]["completion_tokens"].clone());
                    }
                }
                assert_eq!(usage, Some(json!(6 + i)));
                content
            }
        });
        futures_util::future::join_all(futs).await
    }
    let want = run(&serve_with(false).await).await;
    let got = run(&serve_with(true).await).await;
    assert_eq!(got, want);
    assert!(want.iter().all(|s| !s.is_empty()));
}

/// Backend that records the loop count each sequence is given.
struct LoopSpy {
    inner: tllm_core::engine::MockBackend,
    seen: std::sync::Arc<std::sync::Mutex<Vec<u32>>>,
}

impl tllm_core::engine::Backend for LoopSpy {
    fn info(&self) -> tllm_core::engine::BackendInfo {
        self.inner.info()
    }
    fn forward(&mut self, items: &[tllm_core::engine::ForwardItem]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.inner.forward(items)
    }
    fn embed(&mut self, inputs: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.inner.embed(inputs)
    }
    fn set_seq_loops(&mut self, _seq: u64, loops: u32) {
        self.seen.lock().unwrap().push(loops);
    }
}

#[tokio::test]
async fn loop_count_routing_fields_aliases_and_reporting() {
    use tllm_core::engine::{spawn, EngineOptions, MockBackend};
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let tok = tllm_core::tokenizer::Tokenizer::bytes_only();
    let rep = spawn(
        Box::new(LoopSpy { inner: MockBackend::new(tok.vocab_size()), seen: seen.clone() }),
        EngineOptions::default(),
        "dory-0",
    );
    let looped = tllm_server::ModelRuntime {
        name: "dory".into(),
        arch: tllm_core::arch::Arch::Dory2,
        kind: ModelKind::Chat,
        stop_ids: vec![],
        grammar_pieces: std::sync::Arc::new(tok.grammar_pieces()),
        special_mask: std::sync::Arc::new(tok.special_mask().to_vec()),
        tokenizer: std::sync::Arc::new(tok),
        template: None,
        max_context: rep.info.max_context,
        replicas: vec![rep],
        created: 0,
        source: "mock".into(),
    };
    let mut cfg = Config::default();
    cfg.server.default_model = "dory".into();
    let models = vec![looped, mock_runtime("plain", ModelKind::Chat, 1)];
    let st = tllm_server::build_state_with_runtime(cfg, None, vec![], models, None, None, None, Some(3)).unwrap();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, router(st)).await.unwrap() });
    let c = reqwest::Client::new();

    // Aliases are listed for looped models only.
    let models: Value = c.get(format!("{base}/v1/models")).send().await.unwrap().json().await.unwrap();
    let ids: Vec<&str> = models["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["dory", "dory:k1", "dory:k2", "dory:k3", "dory:k4", "plain"]);

    let post = |body: Value| {
        let c = c.clone();
        let url = format!("{base}/v1/chat/completions");
        async move { c.post(url).json(&body).send().await.unwrap() }
    };
    let msg = json!([{"role": "user", "content": "hi"}]);
    // (request body, expected K): priority loops > vllm_xargs > alias > server default (3).
    let cases = [
        (json!({"model": "dory", "messages": msg, "max_tokens": 2}), 3),
        (json!({"model": "dory:k2", "messages": msg, "max_tokens": 2}), 2),
        (json!({"model": "dory@loops=1", "messages": msg, "max_tokens": 2}), 1),
        (json!({"model": "dory", "messages": msg, "max_tokens": 2, "vllm_xargs": {"num_loops": 4}}), 4),
        (json!({"model": "dory:k2", "messages": msg, "max_tokens": 2, "vllm_xargs": {"num_loops": "4"}}), 4),
        (json!({"model": "dory:k2", "messages": msg, "max_tokens": 2, "vllm_xargs": {"num_loops": 4}, "loops": 1}), 1),
    ];
    for (i, (body, k)) in cases.iter().enumerate() {
        let r = post(body.clone()).await;
        assert_eq!(r.headers()["x-tuerillm-loops"], k.to_string().as_str(), "case {i}");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["usage"]["loops"], *k, "case {i}");
        assert_eq!(*seen.lock().unwrap().last().unwrap(), *k as u32, "case {i}");
    }
    // /v1/completions and streaming also accept xargs and report K.
    let r = c
        .post(format!("{base}/v1/completions"))
        .json(&json!({"model": "dory", "prompt": "hi", "max_tokens": 2, "vllm_xargs": {"num_loops": 2}}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.headers()["x-tuerillm-loops"], "2");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["usage"]["loops"], 2);
    let r = post(json!({"model": "dory:k1", "messages": msg, "max_tokens": 2, "stream": true})).await;
    assert_eq!(r.headers()["x-tuerillm-loops"], "1");

    // Out of range is a clear 400.
    for body in [
        json!({"model": "dory", "messages": msg, "loops": 5}),
        json!({"model": "dory", "messages": msg, "vllm_xargs": {"num_loops": 0}}),
        json!({"model": "dory", "messages": msg, "vllm_xargs": {"num_loops": "x"}}),
        json!({"model": "dory:k9", "messages": msg}),
    ] {
        let r = post(body.clone()).await;
        assert_eq!(r.status(), 400, "{body}");
    }
    // Non-looped models: no alias, no K reporting; `loops` stays ignored.
    assert_eq!(post(json!({"model": "plain:k2", "messages": msg})).await.status(), 404);
    let r = post(json!({"model": "plain", "messages": msg, "max_tokens": 2, "loops": 2})).await;
    assert!(r.headers().get("x-tuerillm-loops").is_none());
    let v: Value = r.json().await.unwrap();
    assert!(v["usage"].get("loops").is_none());
}
