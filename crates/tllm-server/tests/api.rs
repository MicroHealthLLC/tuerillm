//! End-to-end HTTP tests on the mock backend.

use serde_json::{json, Value};
use tllm_core::arch::ModelKind;
use tllm_core::config::Config;
use tllm_server::{build_state, mock_runtime, router};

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
