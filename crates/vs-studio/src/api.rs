use std::fs;
use std::io::SeekFrom;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use chrono::Utc;
use http_body_util::BodyExt;
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio_util::io::ReaderStream;
use tower_http::cors::CorsLayer;

use vs_adapters::ffmpeg_master::FfmpegMaster;
use vs_domain::audio_prep::decode_wav_bytes_mono_f32;
use vs_domain::error::DomainError;
use vs_domain::ports::{CaptionsDoc, VoicePatch, VoiceProfileRecord, VoiceStyleClip};
use vs_domain::punctuation::polish_spanish_script;
use vs_domain::subtitles::{captions_to_srt, captions_to_vtt};
use vs_domain::tags::{accent_catalog, audio_tag_catalog};
use vs_domain::text::strip_accents_lower;

use crate::app::{GenerateSpeechInput, RerollPhraseInput, StudioApp, VoiceDesignInput};

const INDEX_HTML: &str = include_str!("../web/index.html");
const STYLES_CSS: &str = include_str!("../web/styles.css");
const APP_JS: &str = include_str!("../web/app.js");
const MAX_STREAM_UPLOAD_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB

struct ApiError(StatusCode, String);

impl From<DomainError> for ApiError {
    fn from(err: DomainError) -> Self {
        let code = match &err {
            DomainError::UnknownNiche(_)
            | DomainError::UnknownEngine(_)
            | DomainError::EmptyScript
            | DomainError::Validation(_)
            | DomainError::Wav(_) => StatusCode::BAD_REQUEST,
            DomainError::Io(_) | DomainError::Adapter(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self(code, err.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.0,
            Json(serde_json::json!({
                "ok": false,
                "error": self.1,
            })),
        )
            .into_response()
    }
}

pub fn build_router(app: Arc<StudioApp>) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/styles.css", get(serve_css))
        .route("/app.js", get(serve_js))
        .route("/api/health", get(api_health))
        .route("/api/doctor", get(api_doctor))
        .route("/api/vram/evict", post(api_vram_evict))
        .route("/api/playbooks", get(api_playbooks))
        .route("/api/tags", get(api_tags))
        .route("/api/accents", get(api_accents))
        .route("/api/polish-script", post(api_polish_script))
        .route("/api/auto-tag", post(api_auto_tag))
        .route("/api/tts/preview-parse", post(api_tts_preview_parse))
        .route("/api/tts/generate", post(api_tts_generate))
        .route("/api/tts/jobs", get(api_tts_list_jobs))
        .route("/api/tts/jobs/{job_id}", get(api_tts_job_status))
        .route("/api/tts/jobs/{job_id}/cancel", post(api_tts_cancel_job))
        .route("/api/speeches", get(api_list_speeches))
        .route(
            "/api/speeches/{id}",
            get(api_get_speech).delete(api_delete_speech),
        )
        .route(
            "/api/speeches/{id}/export/{format}",
            get(api_export_speech),
        )
        .route(
            "/api/speeches/{id}/phrases/{phrase_index}/reroll",
            post(api_reroll_speech_phrase),
        )
        .route("/api/voices", get(api_list_voices).post(api_create_voice))
        .route("/api/voices/upload", post(api_upload_voice))
        .route(
            "/api/voices/upload-file",
            post(api_upload_voice_stream)
                .layer(DefaultBodyLimit::max(MAX_STREAM_UPLOAD_BYTES as usize)),
        )
        .route("/api/voices/design", post(api_design_voice))
        .route(
            "/api/voices/{id}",
            patch(api_update_voice).delete(api_delete_voice),
        )
        .route("/api/voices/{id}/preview", get(api_voice_preview))
        .route(
            "/api/voices/{id}/styles/{style_key}",
            post(api_upsert_voice_style).delete(api_delete_voice_style),
        )
        .route(
            "/api/voices/{id}/styles/{style_key}/upload-file",
            post(api_upsert_voice_style_stream)
                .layer(DefaultBodyLimit::max(MAX_STREAM_UPLOAD_BYTES as usize)),
        )
        .route(
            "/api/voices/{id}/styles/{style_key}/preview",
            get(api_voice_style_preview),
        )
        .route(
            "/api/voices/{id}/reactions/{reaction_key}",
            post(api_upsert_voice_reaction).delete(api_delete_voice_reaction),
        )
        .route(
            "/api/voices/{id}/reactions/{reaction_key}/upload-file",
            post(api_upsert_voice_reaction_stream)
                .layer(DefaultBodyLimit::max(MAX_STREAM_UPLOAD_BYTES as usize)),
        )
        .route(
            "/api/voices/{id}/reactions/{reaction_key}/preview",
            get(api_voice_reaction_preview),
        )
        .route("/api/voices/{id}/lora/train", post(api_train_voice_lora))
        .route(
            "/api/voices/{id}/lora/train-file",
            post(api_train_voice_lora_stream)
                .layer(DefaultBodyLimit::max(MAX_STREAM_UPLOAD_BYTES as usize)),
        )
        .route("/api/voices/{id}/lora", delete(api_delete_voice_lora))
        .route("/api/lora/jobs", get(api_list_lora_jobs))
        .route("/api/lora/jobs/{job_id}", get(api_get_lora_job))
        .route("/api/lora/jobs/{job_id}/cancel", post(api_cancel_lora_job))
        .route("/api/audio/{*path}", get(api_stream_audio))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(app)
}

async fn serve_index() -> impl IntoResponse {
    Html(INDEX_HTML)
}

async fn serve_css() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], STYLES_CSS)
}

async fn serve_js() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        APP_JS,
    )
}

async fn api_health() -> impl IntoResponse {
    Json(serde_json::json!({
        "ok": true,
        "service": "vs-studio",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn api_doctor(State(app): State<Arc<StudioApp>>) -> Result<impl IntoResponse, ApiError> {
    let report = tokio::task::spawn_blocking(move || app.doctor())
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok(Json(report))
}

async fn api_vram_evict(State(app): State<Arc<StudioApp>>) -> Result<impl IntoResponse, ApiError> {
    let (evicted, status) = tokio::task::spawn_blocking(move || {
        let count = app.evict_vram_now()?;
        let st = app.vram.status()?;
        Ok::<_, DomainError>((count, st))
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;

    Ok(Json(serde_json::json!({
        "ok": true,
        "evicted": evicted,
        "vram": status,
    })))
}

async fn api_playbooks(State(app): State<Arc<StudioApp>>) -> impl IntoResponse {
    let list: Vec<_> = app.playbooks.ordered().into_iter().cloned().collect();
    Json(list)
}

async fn api_tags() -> impl IntoResponse {
    Json(audio_tag_catalog())
}

async fn api_accents() -> impl IntoResponse {
    Json(accent_catalog())
}

#[derive(Debug, Deserialize)]
struct PolishScriptReq {
    text: String,
}

async fn api_polish_script(Json(req): Json<PolishScriptReq>) -> impl IntoResponse {
    Json(polish_spanish_script(&req.text))
}

#[derive(Debug, Deserialize)]
struct AutoTagReq {
    text: String,
    niche: Option<String>,
    polish: Option<bool>,
    #[serde(default)]
    pass_variant: u8,
}

async fn api_auto_tag(
    State(app): State<Arc<StudioApp>>,
    Json(req): Json<AutoTagReq>,
) -> Result<impl IntoResponse, ApiError> {
    let result = app.auto_tag_with_options(
        &req.text,
        req.niche.as_deref(),
        req.polish.unwrap_or(true),
        req.pass_variant,
    )?;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct PreviewParseReq {
    text: String,
    niche: Option<String>,
    voice_id: Option<String>,
    accent: Option<String>,
    engine: Option<String>,
    continuous_take: Option<bool>,
    reaction_sfx: Option<bool>,
}

async fn api_tts_preview_parse(
    State(app): State<Arc<StudioApp>>,
    Json(req): Json<PreviewParseReq>,
) -> Result<impl IntoResponse, ApiError> {
    let parsed = app.preview_parse_speech(
        &req.text,
        req.niche.as_deref(),
        req.voice_id.as_deref(),
        req.accent.as_deref(),
        req.engine.as_deref(),
        req.continuous_take,
        req.reaction_sfx,
    )?;
    Ok(Json(parsed))
}

async fn api_tts_generate(
    State(app): State<Arc<StudioApp>>,
    Json(req): Json<GenerateSpeechInput>,
) -> Result<impl IntoResponse, ApiError> {
    let job = app.start_speech_generation_job(req)?;
    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "job_id": job.job_id,
            "job": job,
        })),
    ))
}

async fn api_tts_list_jobs(State(app): State<Arc<StudioApp>>) -> impl IntoResponse {
    Json(app.list_jobs())
}

async fn api_tts_job_status(
    State(app): State<Arc<StudioApp>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let job = app
        .get_job(&job_id)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Job '{job_id}' no encontrado")))?;
    Ok(Json(job))
}

async fn api_tts_cancel_job(
    State(app): State<Arc<StudioApp>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let job = app
        .cancel_job(&job_id)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Job '{job_id}' no encontrado")))?;
    Ok(Json(job))
}

async fn api_list_speeches(
    State(app): State<Arc<StudioApp>>,
) -> Result<impl IntoResponse, ApiError> {
    let list = app.repo.list_speeches()?;
    Ok(Json(list))
}

async fn api_get_speech(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let speech = app
        .repo
        .get_speech(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Discurso '{id}' no encontrado")))?;
    Ok(Json(speech))
}

async fn api_delete_speech(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let deleted = app.delete_speech_with_files(&id)?;
    if !deleted {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("Discurso '{id}' no encontrado"),
        ));
    }
    Ok(Json(serde_json::json!({ "ok": true, "deleted": id })))
}

fn slugify_export_name(title: &str, fallback: &str) -> String {
    let mut slug = String::with_capacity(64);
    let mut prev_us = false;
    for ch in strip_accents_lower(title).chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_us = false;
        } else if !prev_us && !slug.is_empty() {
            slug.push('_');
            prev_us = true;
        }
        if slug.len() >= 60 {
            break;
        }
    }
    let clean = slug.trim_matches('_').to_string();
    if !clean.is_empty() {
        return clean;
    }
    let fb: String = fallback
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(40)
        .collect();
    if fb.is_empty() {
        "discurso".to_string()
    } else {
        fb
    }
}

fn attach_content_disposition(resp: &mut Response, filename: &str) {
    if let Ok(val) = HeaderValue::from_str(&format!("attachment; filename=\"{filename}\"")) {
        resp.headers_mut().insert(header::CONTENT_DISPOSITION, val);
    }
}

async fn api_export_speech(
    State(app): State<Arc<StudioApp>>,
    headers: HeaderMap,
    AxumPath((id, raw_format)): AxumPath<(String, String)>,
) -> Result<Response, ApiError> {
    let fmt = raw_format.trim().to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "srt" | "vtt" | "json") {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("Formato de exportación inválido '{raw_format}'. Permitidos: wav, mp3, srt, vtt, json."),
        ));
    }

    let speech = app
        .repo
        .get_speech(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Discurso '{id}' no encontrado")))?;

    let slug = slugify_export_name(&speech.title, &speech.id);
    let wav_path = app.paths.projects_dir.join(&speech.audio_path);
    let captions_path = app.paths.projects_dir.join(&speech.captions_path);

    match fmt.as_str() {
        "wav" => {
            let mut resp = serve_file_with_range(&headers, "audio/wav", &wav_path)
                .await
                .map_err(|_| ApiError(StatusCode::NOT_FOUND, "WAV de narración no encontrado".into()))?;
            attach_content_disposition(&mut resp, &format!("{slug}.wav"));
            Ok(resp)
        }
        "mp3" => {
            if !tokio::fs::try_exists(&wav_path).await.unwrap_or(false) {
                return Err(ApiError(
                    StatusCode::NOT_FOUND,
                    "WAV de narración no encontrado para exportar a MP3".into(),
                ));
            }
            let mp3_path = wav_path.with_file_name("narration.mp3");
            let needs_encode = match (
                tokio::fs::metadata(&wav_path).await,
                tokio::fs::metadata(&mp3_path).await,
            ) {
                (Ok(wm), Ok(mm)) if mm.is_file() && mm.len() > 256 => {
                    match (wm.modified(), mm.modified()) {
                        (Ok(wt), Ok(mt)) => mt < wt,
                        _ => false,
                    }
                }
                _ => true,
            };
            if needs_encode {
                let wav_for_task = wav_path.clone();
                let mp3_for_task = mp3_path.clone();
                tokio::task::spawn_blocking(move || {
                    FfmpegMaster::encode_mp3(&wav_for_task, &mp3_for_task, 192)
                })
                .await
                .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
            }
            let mut resp = serve_file_with_range(&headers, "audio/mpeg", &mp3_path)
                .await
                .map_err(|_| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "No se pudo leer MP3 exportado".into()))?;
            attach_content_disposition(&mut resp, &format!("{slug}.mp3"));
            Ok(resp)
        }
        "srt" => {
            let raw = tokio::fs::read_to_string(&captions_path)
                .await
                .map_err(|_| ApiError(StatusCode::NOT_FOUND, "captions.json no encontrado".into()))?;
            let doc: CaptionsDoc = serde_json::from_str(&raw).map_err(|e| {
                ApiError(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("captions.json inválido: {e}"),
                )
            })?;
            let srt = captions_to_srt(&doc);
            let mut resp = (StatusCode::OK, srt).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            );
            attach_content_disposition(&mut resp, &format!("{slug}.srt"));
            Ok(resp)
        }
        "vtt" => {
            let raw = tokio::fs::read_to_string(&captions_path)
                .await
                .map_err(|_| ApiError(StatusCode::NOT_FOUND, "captions.json no encontrado".into()))?;
            let doc: CaptionsDoc = serde_json::from_str(&raw).map_err(|e| {
                ApiError(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("captions.json inválido: {e}"),
                )
            })?;
            let vtt = captions_to_vtt(&doc);
            let mut resp = (StatusCode::OK, vtt).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/vtt; charset=utf-8"),
            );
            attach_content_disposition(&mut resp, &format!("{slug}.vtt"));
            Ok(resp)
        }
        "json" => {
            let bytes = tokio::fs::read(&captions_path)
                .await
                .map_err(|_| ApiError(StatusCode::NOT_FOUND, "captions.json no encontrado".into()))?;
            let mut resp = (StatusCode::OK, bytes).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json; charset=utf-8"),
            );
            attach_content_disposition(&mut resp, &format!("{slug}_captions.json"));
            Ok(resp)
        }
        _ => unreachable!(),
    }
}

async fn api_reroll_speech_phrase(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, phrase_index)): AxumPath<(String, usize)>,
    body: Option<Json<RerollPhraseInput>>,
) -> Result<impl IntoResponse, ApiError> {
    if app.repo.get_speech(&id)?.is_none() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("Discurso '{id}' no encontrado"),
        ));
    }
    let input = body.map(|Json(r)| r).unwrap_or_default();
    let result = tokio::task::spawn_blocking(move || {
        app.reroll_speech_phrase(&id, phrase_index, input)
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok(Json(result))
}

#[derive(Debug, Deserialize)]
struct UploadVoiceReq {
    id: Option<String>,
    name: String,
    filename: Option<String>,
    audio_base64: String,
    language: Option<String>,
    instruct: Option<String>,
    ref_text: Option<String>,
    description: Option<String>,
    #[serde(default)]
    train_lora: bool,
    #[serde(default)]
    denoise: bool,
}

async fn api_upload_voice(
    State(app): State<Arc<StudioApp>>,
    Json(req): Json<UploadVoiceReq>,
) -> Result<impl IntoResponse, ApiError> {
    if req.name.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El nombre de la voz es obligatorio.".into(),
        ));
    }
    if req.audio_base64.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El archivo de audio en base64 es obligatorio.".into(),
        ));
    }

    let base_slug = req
        .id
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&req.name);
    let id = app.unique_voice_id(base_slug)?;

    let raw_bytes = BASE64_STD.decode(req.audio_base64.trim()).map_err(|e| {
        ApiError(
            StatusCode::BAD_REQUEST,
            format!("Base64 de audio inválido: {e}"),
        )
    })?;

    let ext_hint = req
        .filename
        .as_deref()
        .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
        .unwrap_or("wav")
        .to_string();

    let custom_dir = app.paths.data_dir.join("voices_custom");
    fs::create_dir_all(&custom_dir)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let dst = custom_dir.join(format!("{id}.wav"));
    let dst_for_task = dst.clone();
    let language = req.language.unwrap_or_else(|| "es".to_string());
    let provided_ref_text = req
        .ref_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let app_for_task = Arc::clone(&app);
    let lang_for_task = language.clone();

    let raw_bytes_for_lora = if req.train_lora {
        Some(raw_bytes.clone())
    } else {
        None
    };
    let ext_for_lora = ext_hint.clone();
    let denoise = req.denoise;

    let (duration_sec, final_ref_text, auto_transcribed) = tokio::task::spawn_blocking(move || {
        let dur = FfmpegMaster::normalize_uploaded_voice_with_options(
            &raw_bytes,
            &ext_hint,
            &dst_for_task,
            denoise,
        )?;
        if let Some(manual) = provided_ref_text {
            Ok::<_, DomainError>((dur, Some(manual), false))
        } else if let Some(transcribed) =
            app_for_task.auto_transcribe_wav_for_icl(&dst_for_task, &lang_for_task)
        {
            Ok((dur, Some(transcribed), true))
        } else {
            Ok((dur, None, false))
        }
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;

    let record = VoiceProfileRecord {
        id,
        name: req.name.trim().to_string(),
        source: "uploaded".to_string(),
        ref_audio_path: dst.to_string_lossy().into_owned(),
        ref_text: final_ref_text.clone(),
        description: req.description.filter(|s| !s.trim().is_empty()),
        instruct: req.instruct.filter(|s| !s.trim().is_empty()),
        language,
        seed: None,
        created_at: Utc::now().to_rfc3339(),
        styles: Default::default(),
        reactions: Default::default(),
        lora_adapter_path: None,
    };
    app.repo.upsert_voice(&record)?;

    let mut lora_job = None;
    let mut lora_error = None;
    if let Some(lora_bytes) = raw_bytes_for_lora {
        match save_temp_lora_source(&app.paths.data_dir, &record.id, &ext_for_lora, &lora_bytes) {
            Ok(src_path) => match app.start_lora_training_job(&record.id, src_path.clone()) {
                Ok(job) => lora_job = Some(job),
                Err(err) => {
                    let _ = fs::remove_file(&src_path);
                    lora_error = Some(err.to_string());
                }
            },
            Err(err) => lora_error = Some(err.to_string()),
        }
    }

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "voice": record,
            "duration_sec": (duration_sec * 100.0).round() / 100.0,
            "auto_transcribed": auto_transcribed,
            "ref_text": final_ref_text,
            "lora_job": lora_job,
            "lora_error": lora_error,
        })),
    ))
}

async fn api_design_voice(
    State(app): State<Arc<StudioApp>>,
    Json(req): Json<VoiceDesignInput>,
) -> Result<impl IntoResponse, ApiError> {
    let (voice, duration_sec) =
        tokio::task::spawn_blocking(move || app.design_voice_offline(req))
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "voice": voice,
            "duration_sec": duration_sec,
        })),
    ))
}

async fn api_update_voice(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
    Json(patch): Json<VoicePatch>,
) -> Result<impl IntoResponse, ApiError> {
    let updated = app
        .repo
        .update_voice(&id, &patch)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    Ok(Json(updated))
}

async fn api_delete_voice(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let deleted = app
        .delete_voice_safe(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "deleted": deleted.id,
    })))
}

async fn api_list_voices(State(app): State<Arc<StudioApp>>) -> Result<impl IntoResponse, ApiError> {
    let voices = app.repo.list_voices()?;
    Ok(Json(voices))
}

#[derive(Debug, Deserialize)]
struct CreateVoiceReq {
    id: Option<String>,
    name: String,
    ref_audio_path: Option<String>,
    wav_base64: Option<String>,
    ref_text: Option<String>,
    description: Option<String>,
    instruct: Option<String>,
    language: Option<String>,
}

async fn api_create_voice(
    State(app): State<Arc<StudioApp>>,
    Json(req): Json<CreateVoiceReq>,
) -> Result<impl IntoResponse, ApiError> {
    if req.name.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El nombre de la voz es obligatorio.".into(),
        ));
    }

    let base_slug = req
        .id
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&req.name);
    let id = app.unique_voice_id(base_slug)?;

    let final_wav_path = if let Some(b64) = req.wav_base64.as_deref().filter(|s| !s.is_empty()) {
        let bytes = BASE64_STD.decode(b64).map_err(|e| {
            ApiError(
                StatusCode::BAD_REQUEST,
                format!("Base64 WAV inválido: {e}"),
            )
        })?;
        // Validate RIFF/WAVE header & supported PCM format
        decode_wav_bytes_mono_f32(&bytes)?;
        let custom_dir = app.paths.data_dir.join("voices_custom");
        fs::create_dir_all(&custom_dir)
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let dst = custom_dir.join(format!("{id}.wav"));
        fs::write(&dst, bytes)
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        dst
    } else if let Some(p_str) = req.ref_audio_path.as_deref().filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(p_str);
        if !p.is_file() {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                format!("No existe el archivo WAV: {}", p.display()),
            ));
        }
        p
    } else {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "Debés proveer ref_audio_path o wav_base64.".into(),
        ));
    };

    let record = VoiceProfileRecord {
        id,
        name: req.name.trim().to_string(),
        source: "custom".to_string(),
        ref_audio_path: final_wav_path.to_string_lossy().into_owned(),
        ref_text: req.ref_text.filter(|s| !s.trim().is_empty()),
        description: req.description.filter(|s| !s.trim().is_empty()),
        instruct: req.instruct.filter(|s| !s.trim().is_empty()),
        language: req.language.unwrap_or_else(|| "es".to_string()),
        seed: None,
        created_at: Utc::now().to_rfc3339(),
        styles: Default::default(),
        reactions: Default::default(),
        lora_adapter_path: None,
    };
    app.repo.upsert_voice(&record)?;
    Ok((StatusCode::CREATED, Json(record)))
}

fn parse_byte_range(range_header: &str, total_len: usize) -> Option<Result<(usize, usize), ()>> {
    let trimmed = range_header.trim();
    let spec = trimmed.strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;
    if total_len == 0 {
        return Some(Err(()));
    }
    if start_s.is_empty() {
        let suffix: usize = end_s.trim().parse().ok()?;
        if suffix == 0 {
            return Some(Err(()));
        }
        let start = total_len.saturating_sub(suffix);
        return Some(Ok((start, total_len - 1)));
    }
    let start: usize = start_s.trim().parse().ok()?;
    if start >= total_len {
        return Some(Err(()));
    }
    let end = if end_s.trim().is_empty() {
        total_len - 1
    } else {
        let parsed_end: usize = end_s.trim().parse().ok()?;
        if parsed_end < start {
            return Some(Err(()));
        }
        parsed_end.min(total_len - 1)
    };
    Some(Ok((start, end)))
}

async fn serve_file_with_range(
    headers: &HeaderMap,
    content_type: &'static str,
    path: &Path,
) -> Result<Response, std::io::Error> {
    let mut file = tokio::fs::File::open(path).await?;
    let total_u64 = file.metadata().await?.len();
    let total = total_u64 as usize;
    const STREAM_BUF: usize = 64 * 1024;

    if let Some(raw_range) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some(parsed) = parse_byte_range(raw_range, total) {
            match parsed {
                Ok((start, end)) => {
                    let len = (end - start + 1) as u64;
                    file.seek(SeekFrom::Start(start as u64)).await?;
                    let stream = ReaderStream::with_capacity(file.take(len), STREAM_BUF);
                    let mut resp = Response::new(Body::from_stream(stream));
                    *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
                    let h = resp.headers_mut();
                    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
                    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                    if let Ok(cl) = HeaderValue::from_str(&len.to_string()) {
                        h.insert(header::CONTENT_LENGTH, cl);
                    }
                    if let Ok(cr) =
                        HeaderValue::from_str(&format!("bytes {start}-{end}/{total}"))
                    {
                        h.insert(header::CONTENT_RANGE, cr);
                    }
                    return Ok(resp);
                }
                Err(()) => {
                    let mut resp = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
                    let h = resp.headers_mut();
                    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                    if let Ok(cr) = HeaderValue::from_str(&format!("bytes */{total}")) {
                        h.insert(header::CONTENT_RANGE, cr);
                    }
                    return Ok(resp);
                }
            }
        }
    }

    let stream = ReaderStream::with_capacity(file, STREAM_BUF);
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if let Ok(cl) = HeaderValue::from_str(&total_u64.to_string()) {
        h.insert(header::CONTENT_LENGTH, cl);
    }
    Ok(resp)
}

async fn api_voice_preview(
    State(app): State<Arc<StudioApp>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    let path = PathBuf::from(&voice.ref_audio_path);
    serve_file_with_range(&headers, "audio/wav", &path)
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "WAV de referencia no encontrado".into()))
}

fn validate_style_key(raw: &str) -> Result<&'static str, ApiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "default" => Ok("default"),
        "whisper" => Ok("whisper"),
        "dramatic" => Ok("dramatic"),
        "amused" => Ok("amused"),
        other => Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("Estilo inválido '{other}'. Permitidos: default, whisper, dramatic, amused."),
        )),
    }
}

fn validate_reaction_key(raw: &str) -> Result<&'static str, ApiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "sigh" => Ok("sigh"),
        "breath" => Ok("breath"),
        "chuckle" => Ok("chuckle"),
        other => Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("Reacción inválida '{other}'. Permitidas: sigh, breath, chuckle."),
        )),
    }
}

#[derive(Debug, Deserialize)]
struct UpsertVoiceStyleReq {
    filename: Option<String>,
    audio_base64: String,
    ref_text: Option<String>,
}

async fn api_upsert_voice_style(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
    Json(req): Json<UpsertVoiceStyleReq>,
) -> Result<impl IntoResponse, ApiError> {
    let style_key = validate_style_key(&raw_key)?;
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;

    if req.audio_base64.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El archivo de audio en base64 es obligatorio.".into(),
        ));
    }
    let raw_bytes = BASE64_STD.decode(req.audio_base64.trim()).map_err(|e| {
        ApiError(
            StatusCode::BAD_REQUEST,
            format!("Base64 de audio inválido: {e}"),
        )
    })?;
    let ext_hint = req
        .filename
        .as_deref()
        .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
        .unwrap_or("wav")
        .to_string();

    let pack_dir = app.paths.data_dir.join("voices_custom").join("packs").join(&id);
    fs::create_dir_all(&pack_dir)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let dst = pack_dir.join(format!("style_{style_key}.wav"));
    let dst_for_task = dst.clone();
    let provided_ref_text = req
        .ref_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let app_for_task = Arc::clone(&app);
    let lang_for_task = voice.language.clone();

    let (duration_sec, final_ref_text, auto_transcribed) = tokio::task::spawn_blocking(move || {
        let dur = FfmpegMaster::normalize_uploaded_voice(&raw_bytes, &ext_hint, &dst_for_task)?;
        if let Some(manual) = provided_ref_text {
            Ok::<_, DomainError>((dur, manual, false))
        } else if let Some(transcribed) =
            app_for_task.auto_transcribe_wav_for_icl(&dst_for_task, &lang_for_task)
        {
            Ok((dur, transcribed, true))
        } else {
            Ok((dur, String::new(), false))
        }
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;

    let clip = VoiceStyleClip {
        wav_path: dst.to_string_lossy().into_owned(),
        ref_text: final_ref_text.clone(),
    };
    app.repo.upsert_voice_style(&id, style_key, &clip)?;
    let updated = app.repo.get_voice(&id)?;

    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
        "style_key": style_key,
        "clip": clip,
        "duration_sec": (duration_sec * 100.0).round() / 100.0,
        "auto_transcribed": auto_transcribed,
        "ref_text": final_ref_text,
    })))
}

async fn api_delete_voice_style(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
) -> Result<impl IntoResponse, ApiError> {
    let style_key = validate_style_key(&raw_key)?;
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    if let Some(clip) = voice.styles.get(style_key) {
        app.remove_custom_file_if_owned(Path::new(&clip.wav_path));
    }
    app.repo.delete_voice_style(&id, style_key)?;
    let updated = app.repo.get_voice(&id)?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
        "deleted_style": style_key,
    })))
}

async fn api_voice_style_preview(
    State(app): State<Arc<StudioApp>>,
    headers: HeaderMap,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
) -> Result<Response, ApiError> {
    let style_key = validate_style_key(&raw_key)?;
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    let clip = voice.styles.get(style_key).ok_or_else(|| {
        ApiError(
            StatusCode::NOT_FOUND,
            format!("Estilo '{style_key}' no configurado en la voz '{id}'"),
        )
    })?;
    serve_file_with_range(&headers, "audio/wav", Path::new(&clip.wav_path))
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "WAV de estilo no encontrado".into()))
}

#[derive(Debug, Deserialize)]
struct UpsertVoiceReactionReq {
    filename: Option<String>,
    audio_base64: String,
}

async fn api_upsert_voice_reaction(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
    Json(req): Json<UpsertVoiceReactionReq>,
) -> Result<impl IntoResponse, ApiError> {
    let reaction_key = validate_reaction_key(&raw_key)?;
    let _voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;

    if req.audio_base64.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El archivo de audio en base64 es obligatorio.".into(),
        ));
    }
    let raw_bytes = BASE64_STD.decode(req.audio_base64.trim()).map_err(|e| {
        ApiError(
            StatusCode::BAD_REQUEST,
            format!("Base64 de audio inválido: {e}"),
        )
    })?;
    let ext_hint = req
        .filename
        .as_deref()
        .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
        .unwrap_or("wav")
        .to_string();

    let pack_dir = app.paths.data_dir.join("voices_custom").join("packs").join(&id);
    fs::create_dir_all(&pack_dir)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let dst = pack_dir.join(format!("react_{reaction_key}.wav"));
    let dst_for_task = dst.clone();

    let duration_sec = tokio::task::spawn_blocking(move || {
        FfmpegMaster::normalize_uploaded_reaction(&raw_bytes, &ext_hint, &dst_for_task)
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;

    let wav_str = dst.to_string_lossy().into_owned();
    app.repo.upsert_voice_reaction(&id, reaction_key, &wav_str)?;
    let updated = app.repo.get_voice(&id)?;

    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
        "reaction_key": reaction_key,
        "wav_path": wav_str,
        "duration_sec": (duration_sec * 100.0).round() / 100.0,
    })))
}

async fn api_delete_voice_reaction(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
) -> Result<impl IntoResponse, ApiError> {
    let reaction_key = validate_reaction_key(&raw_key)?;
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    if let Some(wav_path) = voice.reactions.get(reaction_key) {
        app.remove_custom_file_if_owned(Path::new(wav_path));
    }
    app.repo.delete_voice_reaction(&id, reaction_key)?;
    let updated = app.repo.get_voice(&id)?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
        "deleted_reaction": reaction_key,
    })))
}

async fn api_voice_reaction_preview(
    State(app): State<Arc<StudioApp>>,
    headers: HeaderMap,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
) -> Result<Response, ApiError> {
    let reaction_key = validate_reaction_key(&raw_key)?;
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    let wav_path = voice.reactions.get(reaction_key).ok_or_else(|| {
        ApiError(
            StatusCode::NOT_FOUND,
            format!("Reacción '{reaction_key}' no configurada en la voz '{id}'"),
        )
    })?;
    serve_file_with_range(&headers, "audio/wav", Path::new(wav_path))
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "WAV de reacción no encontrado".into()))
}

fn save_temp_lora_source(
    data_dir: &Path,
    voice_id: &str,
    ext_hint: &str,
    bytes: &[u8],
) -> Result<PathBuf, DomainError> {
    let dir = data_dir.join("voices_custom").join("lora_sources");
    fs::create_dir_all(&dir).map_err(|e| DomainError::Io(e.to_string()))?;
    let safe_ext: String = ext_hint
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    let ext = if safe_ext.is_empty() { "wav" } else { &safe_ext };
    let safe_id: String = voice_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let path = dir.join(format!(
        "{safe_id}_{}.{}",
        uuid::Uuid::new_v4().simple(),
        ext
    ));
    fs::write(&path, bytes).map_err(|e| DomainError::Io(e.to_string()))?;
    Ok(path)
}

#[derive(Debug, Deserialize)]
struct TrainVoiceLoraReq {
    filename: Option<String>,
    audio_base64: String,
}

async fn api_train_voice_lora(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<TrainVoiceLoraReq>,
) -> Result<impl IntoResponse, ApiError> {
    if app.repo.get_voice(&id)?.is_none() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("Voz '{id}' no encontrada"),
        ));
    }
    if req.audio_base64.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El archivo de audio en base64 es obligatorio.".into(),
        ));
    }
    let raw_bytes = BASE64_STD.decode(req.audio_base64.trim()).map_err(|e| {
        ApiError(
            StatusCode::BAD_REQUEST,
            format!("Base64 de audio inválido: {e}"),
        )
    })?;
    let ext_hint = req
        .filename
        .as_deref()
        .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
        .unwrap_or("wav");
    let src_path = save_temp_lora_source(&app.paths.data_dir, &id, ext_hint, &raw_bytes)?;
    match app.start_lora_training_job(&id, src_path.clone()) {
        Ok(job) => Ok((StatusCode::ACCEPTED, Json(job))),
        Err(err) => {
            let _ = fs::remove_file(&src_path);
            Err(ApiError::from(err))
        }
    }
}

async fn api_delete_voice_lora(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let updated = app
        .remove_voice_lora(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
    })))
}

async fn api_list_lora_jobs(State(app): State<Arc<StudioApp>>) -> impl IntoResponse {
    Json(app.list_active_lora_jobs())
}

async fn api_get_lora_job(
    State(app): State<Arc<StudioApp>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    app.get_lora_job(&job_id)
        .map(Json)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Job LoRA '{job_id}' no encontrado")))
}

async fn api_cancel_lora_job(
    State(app): State<Arc<StudioApp>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<impl IntoResponse, ApiError> {
    let cancelled = app.cancel_lora_job(&job_id)?;
    Ok(Json(serde_json::json!({
        "ok": cancelled,
        "job_id": job_id,
    })))
}

fn sanitize_upload_ext(filename: Option<&str>) -> String {
    let raw = filename
        .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
        .unwrap_or("bin");
    let clean: String = raw
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    if clean.is_empty() {
        "bin".to_string()
    } else {
        clean
    }
}

fn new_temp_media_path(data_dir: &Path, prefix: &str, filename: Option<&str>) -> Result<PathBuf, ApiError> {
    let dir = data_dir.join("voices_custom").join("lora_sources");
    fs::create_dir_all(&dir)
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let ext = sanitize_upload_ext(filename);
    let safe_prefix: String = prefix
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(40)
        .collect();
    let tag = if safe_prefix.is_empty() { "media" } else { &safe_prefix };
    Ok(dir.join(format!("{tag}_{}.{}", uuid::Uuid::new_v4().simple(), ext)))
}

async fn stream_body_to_file(
    mut body: Body,
    dst: &Path,
    max_bytes: u64,
) -> Result<u64, ApiError> {
    if let Some(parent) = dst.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }
    let mut file = tokio::fs::File::create(dst)
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut total: u64 = 0;

    while let Some(frame_res) = body.frame().await {
        let frame = match frame_res {
            Ok(f) => f,
            Err(e) => {
                drop(file);
                let _ = tokio::fs::remove_file(dst).await;
                return Err(ApiError(
                    StatusCode::BAD_REQUEST,
                    format!("Error recibiendo archivo: {e}"),
                ));
            }
        };
        if let Some(chunk) = frame.data_ref() {
            total = total.saturating_add(chunk.len() as u64);
            if total > max_bytes {
                drop(file);
                let _ = tokio::fs::remove_file(dst).await;
                return Err(ApiError(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "El archivo supera el límite de 1.5 GB.".into(),
                ));
            }
            if let Err(e) = file.write_all(chunk).await {
                drop(file);
                let _ = tokio::fs::remove_file(dst).await;
                return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
            }
        }
    }

    file.flush()
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    drop(file);

    if total == 0 {
        let _ = tokio::fs::remove_file(dst).await;
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El archivo subido está vacío.".into(),
        ));
    }
    Ok(total)
}

#[derive(Debug, Deserialize)]
struct UploadVoiceStreamQuery {
    id: Option<String>,
    name: String,
    filename: Option<String>,
    language: Option<String>,
    instruct: Option<String>,
    ref_text: Option<String>,
    description: Option<String>,
    #[serde(default)]
    train_lora: bool,
    #[serde(default)]
    denoise: bool,
}

async fn api_upload_voice_stream(
    State(app): State<Arc<StudioApp>>,
    Query(q): Query<UploadVoiceStreamQuery>,
    body: Body,
) -> Result<impl IntoResponse, ApiError> {
    if q.name.trim().is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "El nombre de la voz es obligatorio.".into(),
        ));
    }
    let base_slug = q
        .id
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&q.name);
    let id = app.unique_voice_id(base_slug)?;

    let temp_media = new_temp_media_path(&app.paths.data_dir, &id, q.filename.as_deref())?;
    stream_body_to_file(body, &temp_media, MAX_STREAM_UPLOAD_BYTES).await?;

    let custom_dir = app.paths.data_dir.join("voices_custom");
    fs::create_dir_all(&custom_dir).map_err(|e| {
        let _ = fs::remove_file(&temp_media);
        ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    })?;
    let dst = custom_dir.join(format!("{id}.wav"));
    let dst_for_task = dst.clone();
    let media_for_task = temp_media.clone();
    let language = q
        .language
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "es".to_string());
    let provided_ref_text = q
        .ref_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let app_for_task = Arc::clone(&app);
    let lang_for_task = language.clone();
    let denoise = q.denoise;

    let norm_res = tokio::task::spawn_blocking(move || {
        let dur = FfmpegMaster::normalize_uploaded_voice_file_with_options(
            &media_for_task,
            &dst_for_task,
            denoise,
        )?;
        if let Some(manual) = provided_ref_text {
            Ok::<_, DomainError>((dur, Some(manual), false))
        } else if let Some(transcribed) =
            app_for_task.auto_transcribe_wav_for_icl(&dst_for_task, &lang_for_task)
        {
            Ok((dur, Some(transcribed), true))
        } else {
            Ok((dur, None, false))
        }
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let (duration_sec, final_ref_text, auto_transcribed) = match norm_res {
        Ok(vals) => vals,
        Err(err) => {
            let _ = fs::remove_file(&temp_media);
            let _ = fs::remove_file(&dst);
            return Err(ApiError::from(err));
        }
    };

    let record = VoiceProfileRecord {
        id,
        name: q.name.trim().to_string(),
        source: "uploaded".to_string(),
        ref_audio_path: dst.to_string_lossy().into_owned(),
        ref_text: final_ref_text.clone(),
        description: q.description.filter(|s| !s.trim().is_empty()),
        instruct: q.instruct.filter(|s| !s.trim().is_empty()),
        language,
        seed: None,
        created_at: Utc::now().to_rfc3339(),
        styles: Default::default(),
        reactions: Default::default(),
        lora_adapter_path: None,
    };
    if let Err(err) = app.repo.upsert_voice(&record) {
        let _ = fs::remove_file(&temp_media);
        return Err(ApiError::from(err));
    }

    let mut lora_job = None;
    let mut lora_error = None;
    if q.train_lora {
        match app.start_lora_training_job(&record.id, temp_media.clone()) {
            Ok(job) => lora_job = Some(job),
            Err(err) => {
                let _ = fs::remove_file(&temp_media);
                lora_error = Some(err.to_string());
            }
        }
    } else {
        let _ = fs::remove_file(&temp_media);
    }

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "voice": record,
            "duration_sec": (duration_sec * 100.0).round() / 100.0,
            "auto_transcribed": auto_transcribed,
            "ref_text": final_ref_text,
            "lora_job": lora_job,
            "lora_error": lora_error,
        })),
    ))
}

#[derive(Debug, Deserialize)]
struct FilenameQuery {
    filename: Option<String>,
}

async fn api_train_voice_lora_stream(
    State(app): State<Arc<StudioApp>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<FilenameQuery>,
    body: Body,
) -> Result<impl IntoResponse, ApiError> {
    if app.repo.get_voice(&id)?.is_none() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("Voz '{id}' no encontrada"),
        ));
    }
    let src_path = new_temp_media_path(&app.paths.data_dir, &id, q.filename.as_deref())?;
    stream_body_to_file(body, &src_path, MAX_STREAM_UPLOAD_BYTES).await?;
    match app.start_lora_training_job(&id, src_path.clone()) {
        Ok(job) => Ok((StatusCode::ACCEPTED, Json(job))),
        Err(err) => {
            let _ = fs::remove_file(&src_path);
            Err(ApiError::from(err))
        }
    }
}

#[derive(Debug, Deserialize)]
struct UploadStyleStreamQuery {
    filename: Option<String>,
    ref_text: Option<String>,
    #[serde(default)]
    denoise: bool,
}

async fn api_upsert_voice_style_stream(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
    Query(q): Query<UploadStyleStreamQuery>,
    body: Body,
) -> Result<impl IntoResponse, ApiError> {
    let style_key = validate_style_key(&raw_key)?;
    let voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;

    let tmp_media = new_temp_media_path(&app.paths.data_dir, &format!("{id}_{style_key}"), q.filename.as_deref())?;
    stream_body_to_file(body, &tmp_media, MAX_STREAM_UPLOAD_BYTES).await?;

    let pack_dir = app.paths.data_dir.join("voices_custom").join("packs").join(&id);
    if let Err(e) = fs::create_dir_all(&pack_dir) {
        let _ = fs::remove_file(&tmp_media);
        return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
    }
    let dst = pack_dir.join(format!("style_{style_key}.wav"));
    let dst_for_task = dst.clone();
    let media_for_task = tmp_media.clone();
    let provided_ref_text = q
        .ref_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let app_for_task = Arc::clone(&app);
    let lang_for_task = voice.language.clone();
    let denoise = q.denoise;

    let norm_res = tokio::task::spawn_blocking(move || {
        let dur = FfmpegMaster::normalize_uploaded_voice_file_with_options(
            &media_for_task,
            &dst_for_task,
            denoise,
        )?;
        if let Some(manual) = provided_ref_text {
            Ok::<_, DomainError>((dur, manual, false))
        } else if let Some(transcribed) =
            app_for_task.auto_transcribe_wav_for_icl(&dst_for_task, &lang_for_task)
        {
            Ok((dur, transcribed, true))
        } else {
            Ok((dur, String::new(), false))
        }
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let _ = fs::remove_file(&tmp_media);
    let (duration_sec, final_ref_text, auto_transcribed) = norm_res?;

    let clip = VoiceStyleClip {
        wav_path: dst.to_string_lossy().into_owned(),
        ref_text: final_ref_text.clone(),
    };
    app.repo.upsert_voice_style(&id, style_key, &clip)?;
    let updated = app.repo.get_voice(&id)?;

    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
        "style_key": style_key,
        "clip": clip,
        "duration_sec": (duration_sec * 100.0).round() / 100.0,
        "auto_transcribed": auto_transcribed,
        "ref_text": final_ref_text,
    })))
}

async fn api_upsert_voice_reaction_stream(
    State(app): State<Arc<StudioApp>>,
    AxumPath((id, raw_key)): AxumPath<(String, String)>,
    Query(q): Query<FilenameQuery>,
    body: Body,
) -> Result<impl IntoResponse, ApiError> {
    let reaction_key = validate_reaction_key(&raw_key)?;
    let _voice = app
        .repo
        .get_voice(&id)?
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("Voz '{id}' no encontrada")))?;

    let tmp_media = new_temp_media_path(&app.paths.data_dir, &format!("{id}_{reaction_key}"), q.filename.as_deref())?;
    stream_body_to_file(body, &tmp_media, MAX_STREAM_UPLOAD_BYTES).await?;

    let pack_dir = app.paths.data_dir.join("voices_custom").join("packs").join(&id);
    if let Err(e) = fs::create_dir_all(&pack_dir) {
        let _ = fs::remove_file(&tmp_media);
        return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
    }
    let dst = pack_dir.join(format!("react_{reaction_key}.wav"));
    let dst_for_task = dst.clone();
    let media_for_task = tmp_media.clone();
    let kind = reaction_key.to_string();

    let norm_res = tokio::task::spawn_blocking(move || {
        FfmpegMaster::normalize_reaction_to_target(&media_for_task, &dst_for_task, &kind)
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let _ = fs::remove_file(&tmp_media);
    let duration_sec = norm_res?;

    let wav_str = dst.to_string_lossy().into_owned();
    app.repo.upsert_voice_reaction(&id, reaction_key, &wav_str)?;
    let updated = app.repo.get_voice(&id)?;

    Ok(Json(serde_json::json!({
        "ok": true,
        "voice": updated,
        "reaction_key": reaction_key,
        "wav_path": wav_str,
        "duration_sec": (duration_sec * 100.0).round() / 100.0,
    })))
}

fn sanitize_relative_subpath(raw: &str) -> Result<PathBuf, ApiError> {
    let trimmed = raw.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.contains('\\') || trimmed.contains("..") {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "Ruta de audio inválida o fuera del sandbox de proyectos.".into(),
        ));
    }
    let rel = Path::new(trimmed);
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            _ => {
                return Err(ApiError(
                    StatusCode::FORBIDDEN,
                    "Componente de ruta prohibido.".into(),
                ));
            }
        }
    }
    Ok(clean)
}

async fn api_stream_audio(
    State(app): State<Arc<StudioApp>>,
    headers: HeaderMap,
    AxumPath(rel_raw): AxumPath<String>,
) -> Result<Response, ApiError> {
    let clean_rel = sanitize_relative_subpath(&rel_raw)?;
    let base_canon = tokio::fs::canonicalize(&app.paths.projects_dir)
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "Directorio de proyectos vacío".into()))?;
    let candidate = app.paths.projects_dir.join(&clean_rel);
    let target_canon = tokio::fs::canonicalize(&candidate)
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "Archivo no encontrado".into()))?;

    if !target_canon.starts_with(&base_canon) {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "Acceso denegado fuera de studio_projects.".into(),
        ));
    }

    let content_type = match target_canon.extension().and_then(|s| s.to_str()) {
        Some("wav") => "audio/wav",
        Some("json") => "application/json; charset=utf-8",
        _ => "application/octet-stream",
    };

    serve_file_with_range(&headers, content_type, &target_canon)
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "No se pudo leer archivo".into()))
}
