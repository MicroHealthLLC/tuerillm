//! Multimodal & BERT Encoder HTTP Handlers:
//! - `POST /v1/rerank`: Cohere / Jina / vLLM compatible cross-encoder document reranking
//! - `POST /v1/classify`: BERT / RoBERTa / ModernBERT sequence classification
//! - `POST /v1/audio/transcriptions` & `POST /v1/audio/translations`: OpenAI Whisper STT (multipart & JSON)
//! - `POST /v1/audio/speech`: OpenAI TTS (`Kokoro`, `Orpheus`, `Parler-TTS`, `Bark`, `Omni`)
//! - `POST /v1/audio/generations` & `POST /v1/music/generations`: Stereo Music Generation (`ACE-Step`, `MusicGen`, `Stable Audio`)
//! - `POST /v1/videos/generations`: Video Generation (`Wan 2.1`, `LTX-Video`, `CogVideoX`, `HunyuanVideo`)

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use tllm_core::arch::ModelKind;
use tllm_core::media;

use crate::api::ApiError;
use crate::vision::{base64_decode, base64_encode};
use crate::{AppState, Tenant, TenantAuth};

fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// 1. Cross-Encoder Reranking (`POST /v1/rerank`) & Classification (`POST /v1/classify`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum RerankDoc {
    Text(String),
    Obj { text: String },
}

impl RerankDoc {
    fn as_text(&self) -> &str {
        match self {
            Self::Text(s) => s,
            Self::Obj { text } => text,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct RerankRequest {
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<RerankDoc>,
    #[serde(default)]
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: Option<bool>,
}

pub async fn rerank(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<RerankRequest>,
) -> Result<Json<Value>, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if !model.kind.is_bert_family() {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick a BERT/reranker model for /v1/rerank",
            model.name,
            model.kind.as_str()
        )));
    }
    if req.documents.is_empty() || req.documents.len() > 2048 {
        return Err(ApiError::bad_request("documents must contain between 1 and 2048 items"));
    }

    let sep = model.tokenizer.eos;
    let mut pairs = Vec::with_capacity(req.documents.len());
    let mut total_tokens = 0usize;
    for doc in &req.documents {
        let mut ids = model
            .tokenizer
            .encode(&req.query, model.tokenizer.add_bos, false)
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        if let Some(s) = sep {
            ids.push(s);
        } else {
            ids.extend_from_slice(&model.tokenizer.encode(" | ", false, false).unwrap_or_default());
        }
        let dids =
            model.tokenizer.encode(doc.as_text(), false, false).map_err(|e| ApiError::bad_request(e.to_string()))?;
        ids.extend_from_slice(&dids);
        if let Some(s) = sep {
            ids.push(s);
        }
        total_tokens += ids.len();
        pairs.push(ids);
    }
    st.record_tokens(&tenant.0, total_tokens as u64);

    let preds = model
        .pick_replica()
        .classify(pairs)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;

    let mut scored: Vec<(usize, f32)> = preds
        .into_iter()
        .enumerate()
        .map(|(idx, labels)| {
            // For binary/reranker heads prefer positive/relevant label or first score.
            let rel = labels
                .iter()
                .find(|(l, _)| l == "RELEVANT" || l == "LABEL_1" || l.eq_ignore_ascii_case("entailment"))
                .or_else(|| labels.first())
                .map(|(_, s)| *s)
                .unwrap_or(0.0);
            (idx, rel)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(n) = req.top_n {
        scored.truncate(n);
    }
    let ret_docs = req.return_documents.unwrap_or(true);
    let results: Vec<Value> = scored
        .into_iter()
        .map(|(index, relevance_score)| {
            if ret_docs {
                json!({
                    "index": index,
                    "relevance_score": relevance_score,
                    "document": { "text": req.documents[index].as_text() }
                })
            } else {
                json!({ "index": index, "relevance_score": relevance_score })
            }
        })
        .collect();

    Ok(Json(json!({
        "id": format!("rerank-{}", uuid::Uuid::new_v4().simple()),
        "model": model.name,
        "results": results,
        "usage": { "prompt_tokens": total_tokens, "total_tokens": total_tokens }
    })))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ClassifyInput {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub struct ClassifyRequest {
    pub model: Option<String>,
    pub input: ClassifyInput,
}

pub async fn classify(
    State(st): State<Arc<AppState>>,
    Extension(tenant): Extension<Tenant>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<ClassifyRequest>,
) -> Result<Json<Value>, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if !model.kind.is_bert_family() {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick a BERT/classifier model for /v1/classify",
            model.name,
            model.kind.as_str()
        )));
    }
    let texts: Vec<String> = match req.input {
        ClassifyInput::One(s) => vec![s],
        ClassifyInput::Many(v) => v,
    };
    if texts.is_empty() || texts.len() > 2048 {
        return Err(ApiError::bad_request("input must contain between 1 and 2048 items"));
    }

    let mut tokenized = Vec::with_capacity(texts.len());
    let mut total_tokens = 0usize;
    for t in &texts {
        let mut ids = model
            .tokenizer
            .encode(t, model.tokenizer.add_bos, false)
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        if let Some(eos) = model.tokenizer.eos {
            ids.push(eos);
        }
        total_tokens += ids.len();
        tokenized.push(ids);
    }
    st.record_tokens(&tenant.0, total_tokens as u64);

    let batch_preds = model
        .pick_replica()
        .classify(tokenized)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;

    let data: Vec<Value> = batch_preds
        .into_iter()
        .enumerate()
        .map(|(i, preds)| {
            let (top_label, top_score) = preds.first().cloned().unwrap_or_else(|| ("LABEL_0".into(), 0.0));
            let all: Vec<Value> = preds.into_iter().map(|(l, s)| json!({"label": l, "score": s})).collect();
            json!({
                "index": i,
                "object": "classification",
                "label": top_label,
                "score": top_score,
                "predictions": all
            })
        })
        .collect();

    Ok(Json(json!({
        "id": format!("cls-{}", uuid::Uuid::new_v4().simple()),
        "object": "list",
        "model": model.name,
        "data": data,
        "usage": { "prompt_tokens": total_tokens, "total_tokens": total_tokens }
    })))
}

// ---------------------------------------------------------------------------
// 2. Speech-to-Text (`POST /v1/audio/transcriptions` & `translations`)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct JsonAudioReq {
    model: Option<String>,
    audio: Option<String>,
    file: Option<String>,
    language: Option<String>,
    response_format: Option<String>,
}

type ParsedMultipartAudio = (Option<String>, Option<String>, Option<String>, Vec<u8>);

/// Minimal dependency-free `multipart/form-data` parser for OpenAI `/v1/audio/transcriptions`.
fn parse_multipart_audio(boundary: &str, body: &[u8]) -> Result<ParsedMultipartAudio, String> {
    let delim = format!("--{boundary}");
    let db = delim.as_bytes();
    let mut model = None;
    let mut language = None;
    let mut response_format = None;
    let mut file_bytes: Option<Vec<u8>> = None;

    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&body[pos..], db) {
        let part_start = pos + rel + db.len();
        if body.get(part_start..part_start + 2) == Some(b"--") {
            break;
        }
        let hdr_start = if body.get(part_start..part_start + 2) == Some(b"\r\n") {
            part_start + 2
        } else if body.get(part_start) == Some(&b'\n') {
            part_start + 1
        } else {
            part_start
        };
        let Some((hdr_len, sep_len)) = find_header_end(&body[hdr_start..]) else {
            pos = part_start;
            continue;
        };
        let hdr_str = String::from_utf8_lossy(&body[hdr_start..hdr_start + hdr_len]);
        let val_start = hdr_start + hdr_len + sep_len;
        let next_rel = find_subslice(&body[val_start..], db).unwrap_or(body.len() - val_start);
        let mut val_end = val_start + next_rel;
        if val_end >= val_start + 2 && &body[val_end - 2..val_end] == b"\r\n" {
            val_end -= 2;
        } else if val_end > val_start && body[val_end - 1] == b'\n' {
            val_end -= 1;
        }
        let val = &body[val_start..val_end];

        let field_name = extract_disposition_name(&hdr_str);
        match field_name.as_deref() {
            Some("file") | Some("audio") => file_bytes = Some(val.to_vec()),
            Some("model") => model = Some(String::from_utf8_lossy(val).trim().to_string()),
            Some("language") => language = Some(String::from_utf8_lossy(val).trim().to_string()),
            Some("response_format") => response_format = Some(String::from_utf8_lossy(val).trim().to_string()),
            _ => {}
        }
        pos = val_end;
    }

    let bytes = file_bytes.ok_or_else(|| "multipart form missing `file` field".to_string())?;
    Ok((model, language, response_format, bytes))
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if buf.get(i..i + 4) == Some(b"\r\n\r\n") {
            return Some((i, 4));
        }
        if buf.get(i..i + 2) == Some(b"\n\n") {
            return Some((i, 2));
        }
    }
    None
}

fn extract_disposition_name(hdrs: &str) -> Option<String> {
    for line in hdrs.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-disposition:") {
            if let Some(idx) = line.find("name=\"") {
                let rest = &line[idx + 6..];
                return rest.split('"').next().map(str::to_string);
            }
        }
    }
    None
}

async fn run_stt(
    st: Arc<AppState>,
    auth: TenantAuth,
    headers: HeaderMap,
    body: Bytes,
    translate_to_en: bool,
) -> Result<Response, ApiError> {
    let ctype = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    let (model_name, lang, resp_fmt, wav_bytes) = if let Some(b_idx) = ctype.find("boundary=") {
        let boundary = ctype[b_idx + 9..].split(';').next().unwrap_or("").trim().trim_matches('"');
        parse_multipart_audio(boundary, &body).map_err(ApiError::bad_request)?
    } else {
        let j: JsonAudioReq = serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON or multipart body: {e}")))?;
        let raw_s = j.audio.or(j.file).ok_or_else(|| ApiError::bad_request("missing `audio` (base64 WAV) field"))?;
        let b64 = raw_s.split_once(',').map(|(_, r)| r).unwrap_or(&raw_s);
        let bytes = base64_decode(b64.trim()).ok_or_else(|| ApiError::bad_request("invalid base64 in `audio`"))?;
        (j.model, j.language, j.response_format, bytes)
    };

    let model = st.model(model_name.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if !matches!(model.kind, ModelKind::Stt | ModelKind::Omni) && model.arch.name() != "mock" {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick an STT (Whisper/Moonshine) or Omni model",
            model.name,
            model.kind.as_str()
        )));
    }

    let decoded = media::decode_wav_mono_f32(&wav_bytes).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let duration_secs = decoded.samples_mono.len() as f32 / (decoded.sample_rate.max(1) as f32);
    let samples_16k = media::resample_mono(&decoded.samples_mono, decoded.sample_rate, 16_000);
    let text = model
        .pick_replica()
        .transcribe_audio(samples_16k, translate_to_en, lang.clone())
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;

    match resp_fmt.as_deref().unwrap_or("json") {
        "text" => Ok(([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response()),
        "verbose_json" => Ok(Json(json!({
            "task": if translate_to_en { "translate" } else { "transcribe" },
            "language": lang.unwrap_or_else(|| "en".into()),
            "duration": duration_secs,
            "text": text,
        }))
        .into_response()),
        _ => Ok(Json(json!({ "text": text })).into_response()),
    }
}

pub async fn audio_transcriptions(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    run_stt(st, auth, headers, body, false).await
}

pub async fn audio_translations(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    run_stt(st, auth, headers, body, true).await
}

// ---------------------------------------------------------------------------
// 3. Text-to-Speech (`POST /v1/audio/speech`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    pub model: Option<String>,
    pub input: String,
    #[serde(default = "default_voice")]
    pub voice: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default = "default_wav_fmt")]
    pub response_format: String,
}

fn default_voice() -> String {
    "alloy".into()
}
fn default_speed() -> f32 {
    1.0
}
fn default_wav_fmt() -> String {
    "wav".into()
}

pub async fn audio_speech(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if !matches!(model.kind, ModelKind::Tts | ModelKind::Omni) && model.arch.name() != "mock" {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick a TTS (Kokoro/Orpheus/Parler) or Omni model",
            model.name,
            model.kind.as_str()
        )));
    }
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request("input text must not be empty"));
    }
    let (sr, mono) = model
        .pick_replica()
        .synthesize_speech(req.input, req.voice, req.speed)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;

    match req.response_format.as_str() {
        "pcm" => {
            let pcm = media::encode_pcm_s16le(&mono);
            Ok(([(header::CONTENT_TYPE, "audio/pcm")], pcm).into_response())
        }
        "b64_json" => {
            let wav = media::encode_wav_pcm16(sr, 1, &mono);
            Ok(Json(json!({
                "created": now_unix(),
                "model": model.name,
                "format": "wav",
                "sample_rate": sr,
                "audio": base64_encode(&wav),
            }))
            .into_response())
        }
        _ => {
            let wav = media::encode_wav_pcm16(sr, 1, &mono);
            Ok(([(header::CONTENT_TYPE, "audio/wav")], wav).into_response())
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Music Generation (`POST /v1/music/generations` & `/v1/audio/generations`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct MusicRequest {
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default = "default_music_dur")]
    pub duration: f32,
    #[serde(default = "default_bpm")]
    pub bpm: f32,
    #[serde(default = "default_wav_fmt")]
    pub response_format: String,
}

fn default_music_dur() -> f32 {
    5.0
}
fn default_bpm() -> f32 {
    120.0
}

pub async fn music_generations(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<MusicRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if model.kind != ModelKind::Music && model.arch.name() != "mock" {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick a Music (ACE-Step/MusicGen/Stable-Audio) model",
            model.name,
            model.kind.as_str()
        )));
    }
    if req.prompt.trim().is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    let (sr, stereo) = model
        .pick_replica()
        .generate_music(req.prompt, req.duration, req.bpm)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;
    let wav = media::encode_wav_pcm16(sr, 2, &stereo);

    if req.response_format == "b64_json" {
        Ok(Json(json!({
            "created": now_unix(),
            "model": model.name,
            "data": [{
                "b64_json": base64_encode(&wav),
                "format": "wav",
                "channels": 2,
                "sample_rate": sr,
                "duration": req.duration,
            }]
        }))
        .into_response())
    } else {
        Ok(([(header::CONTENT_TYPE, "audio/wav")], wav).into_response())
    }
}

// ---------------------------------------------------------------------------
// 5. Video Generation (`POST /v1/videos/generations`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct VideoRequest {
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default = "default_vid_w")]
    pub width: u32,
    #[serde(default = "default_vid_h")]
    pub height: u32,
    #[serde(default = "default_vid_fps")]
    pub fps: u32,
    #[serde(default = "default_vid_frames")]
    pub num_frames: u32,
    #[serde(default = "default_avi_fmt")]
    pub response_format: String,
}

fn default_vid_w() -> u32 {
    320
}
fn default_vid_h() -> u32 {
    180
}
fn default_vid_fps() -> u32 {
    12
}
fn default_vid_frames() -> u32 {
    24
}
fn default_avi_fmt() -> String {
    "avi".into()
}

pub async fn video_generations(
    State(st): State<Arc<AppState>>,
    Extension(auth): Extension<TenantAuth>,
    Json(req): Json<VideoRequest>,
) -> Result<Response, ApiError> {
    let model = st.model(req.model.as_deref())?;
    if !auth.can_use_model(&model.name) {
        return Err(ApiError::forbidden("model_access_denied", "API key not authorized for model"));
    }
    if model.kind != ModelKind::Video && model.arch.name() != "mock" {
        return Err(ApiError::wrong_endpoint(format!(
            "{} is a {} model; pick a Video (Wan2.1/LTX-Video/CogVideoX/HunyuanVideo) model",
            model.name,
            model.kind.as_str()
        )));
    }
    if req.prompt.trim().is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    let avi = model
        .pick_replica()
        .generate_video(req.prompt, req.width, req.height, req.fps, req.num_frames)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;

    if req.response_format == "b64_json" {
        Ok(Json(json!({
            "created": now_unix(),
            "model": model.name,
            "data": [{
                "b64_json": base64_encode(&avi),
                "format": "avi",
                "width": req.width,
                "height": req.height,
                "fps": req.fps,
                "num_frames": req.num_frames,
            }]
        }))
        .into_response())
    } else {
        Ok(([(header::CONTENT_TYPE, "video/x-msvideo")], avi).into_response())
    }
}
