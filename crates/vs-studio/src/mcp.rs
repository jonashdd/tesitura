use std::fs;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Mutex;

use vs_adapters::ffmpeg_master::FfmpegMaster;
use vs_domain::error::DomainError;
use vs_domain::ports::CaptionsDoc;
use vs_domain::subtitles::captions_to_srt;

use crate::app::{GenerateSpeechInput, JobStatus, StudioApp};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_MCP_TEXT_CHARS: usize = 8_000;
const HEALTH_TIMEOUT: Duration = Duration::from_millis(400);
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_JOB_POLL_ATTEMPTS: usize = 600; // up to ~5 min @ 500 ms

pub struct McpBackend {
    proxy_port: u16,
    force_standalone: bool,
    standalone: Mutex<Option<Arc<StudioApp>>>,
}

impl McpBackend {
    pub fn new(proxy_port: u16) -> Self {
        Self {
            proxy_port,
            force_standalone: false,
            standalone: Mutex::new(None),
        }
    }

    pub fn with_app(app: Arc<StudioApp>) -> Self {
        Self {
            proxy_port: 0,
            force_standalone: true,
            standalone: Mutex::new(Some(app)),
        }
    }

    async fn probe_proxy(&self) -> bool {
        if self.force_standalone || self.proxy_port == 0 {
            return false;
        }
        match tokio::time::timeout(
            HEALTH_TIMEOUT,
            http_request(self.proxy_port, "GET", "/api/health", None),
        )
        .await
        {
            Ok(Ok((status, _))) => (200..300).contains(&status),
            _ => false,
        }
    }

    async fn get_or_bootstrap_standalone(&self) -> Result<Arc<StudioApp>, DomainError> {
        let mut guard = self.standalone.lock().await;
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let app = tokio::task::spawn_blocking(StudioApp::bootstrap_default)
            .await
            .map_err(|e| DomainError::Io(format!("Error iniciando Tesitura standalone: {e}")))??;
        *guard = Some(Arc::clone(&app));
        Ok(app)
    }

    pub async fn shutdown(&self) {
        let app_opt = self.standalone.lock().await.clone();
        if let Some(app) = app_opt {
            let _ = tokio::task::spawn_blocking(move || app.evict_vram_now()).await;
        }
    }

    pub async fn handle_rpc_value(&self, req: Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no `id` and never receive a response.
        let req_id = id?;

        match method {
            "initialize" => Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "tesitura",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": "Tesitura local Spanish TTS (Qwen3-TTS 1.7B + per-voice LoRA). Ideal for short/medium audio clips (<= 8000 chars). Use tesitura_list_voices to pick a voice_id, optionally tesitura_auto_tag to add acting tags ([thoughtful], [tense], [whisper], [dramatic], [sighs], [chuckles], [sarcastic], [pause 400ms]), and tesitura_generate_audio to render WAV/MP3 (+ optional SRT). Automatically shares the running desktop app if open on 127.0.0.1:3950, otherwise runs standalone offline and frees VRAM on exit."
                }
            })),
            "ping" => Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {}
            })),
            "tools/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": { "tools": tool_definitions() }
            })),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let call_res = self.call_tool(name, &args).await;
                let result = match call_res {
                    Ok(payload) => json!({
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string())
                        }]
                    }),
                    Err(err_msg) => json!({
                        "isError": true,
                        "content": [{
                            "type": "text",
                            "text": err_msg
                        }]
                    }),
                };
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": result
                }))
            }
            other => Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {other}")
                }
            })),
        }
    }

    async fn call_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        match name {
            "tesitura_status" => self.tool_status().await,
            "tesitura_list_voices" => self.tool_list_voices().await,
            "tesitura_auto_tag" => self.tool_auto_tag(args).await,
            "tesitura_generate_audio" => self.tool_generate_audio(args).await,
            "tesitura_evict_vram" => self.tool_evict_vram().await,
            other => Err(format!("Unknown tool: {other}")),
        }
    }

    async fn tool_status(&self) -> Result<Value, String> {
        if self.probe_proxy().await {
            let doc = http_get_json(self.proxy_port, "/api/doctor").await?;
            return Ok(json!({
                "ok": true,
                "mode": "proxy",
                "port": self.proxy_port,
                "vram": doc.get("vram"),
                "qwen3_tts": doc.get("qwen3_tts"),
                "voices_count": doc.pointer("/voices/count"),
                "ffmpeg": doc.get("ffmpeg"),
            }));
        }
        let app = self
            .get_or_bootstrap_standalone()
            .await
            .map_err(|e| e.to_string())?;
        let doc = tokio::task::spawn_blocking(move || app.doctor())
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "ok": true,
            "mode": "standalone",
            "vram": doc.vram,
            "qwen3_tts": doc.qwen3_tts,
            "voices_count": doc.voices.count,
            "ffmpeg": doc.ffmpeg,
        }))
    }

    async fn tool_list_voices(&self) -> Result<Value, String> {
        let voices_val = if self.probe_proxy().await {
            http_get_json(self.proxy_port, "/api/voices").await?
        } else {
            let app = self
                .get_or_bootstrap_standalone()
                .await
                .map_err(|e| e.to_string())?;
            let list = app.repo.list_voices().map_err(|e| e.to_string())?;
            serde_json::to_value(list).map_err(|e| e.to_string())?
        };
        let arr = voices_val.as_array().cloned().unwrap_or_default();
        let concise: Vec<Value> = arr
            .into_iter()
            .map(|v| {
                let styles: Vec<String> = v
                    .get("styles")
                    .and_then(Value::as_object)
                    .map(|m| m.keys().cloned().collect())
                    .unwrap_or_default();
                let reactions: Vec<String> = v
                    .get("reactions")
                    .and_then(Value::as_object)
                    .map(|m| m.keys().cloned().collect())
                    .unwrap_or_default();
                let has_lora = v
                    .get("lora_adapter_path")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty());
                json!({
                    "id": v.get("id"),
                    "name": v.get("name"),
                    "language": v.get("language"),
                    "has_lora": has_lora,
                    "styles": styles,
                    "reactions": reactions,
                    "source": v.get("source"),
                })
            })
            .collect();
        Ok(json!({
            "count": concise.len(),
            "voices": concise,
        }))
    }

    async fn tool_auto_tag(&self, args: &Value) -> Result<Value, String> {
        let text = args
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "El campo 'text' es obligatorio.".to_string())?;
        let niche = args.get("niche").and_then(Value::as_str);
        let polish = args.get("polish").and_then(Value::as_bool).unwrap_or(true);

        if self.probe_proxy().await {
            let res = http_post_json(
                self.proxy_port,
                "/api/auto-tag",
                &json!({
                    "text": text,
                    "niche": niche,
                    "polish": polish,
                }),
            )
            .await?;
            return Ok(json!({
                "niche": res.get("niche"),
                "tagged_text": res.get("tagged_text"),
                "tags_inserted": res.get("tags_inserted"),
                "detected_phrases_count": res.get("detected_phrases_count"),
            }));
        }

        let app = self
            .get_or_bootstrap_standalone()
            .await
            .map_err(|e| e.to_string())?;
        let tagged = app
            .auto_tag_with_options(text, niche, polish, 0)
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "niche": tagged.niche,
            "tagged_text": tagged.tagged_text,
            "tags_inserted": tagged.tags_inserted,
            "detected_phrases_count": tagged.detected_phrases_count,
        }))
    }

    async fn tool_generate_audio(&self, args: &Value) -> Result<Value, String> {
        let raw_text = args
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "El campo 'text' es obligatorio.".to_string())?;
        let char_count = raw_text.chars().count();
        if char_count > MAX_MCP_TEXT_CHARS {
            return Err(format!(
                "El texto tiene {char_count} caracteres y el límite MCP es {MAX_MCP_TEXT_CHARS}. Usá la app de escritorio o dividilo en clips cortos."
            ));
        }

        let voice_id = args
            .get("voice_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let niche = args
            .get("niche")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let title = args
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let auto_tag = args.get("auto_tag").and_then(Value::as_bool).unwrap_or(false);
        let format = args
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or("wav")
            .trim()
            .to_ascii_lowercase();
        if !matches!(format.as_str(), "wav" | "mp3") {
            return Err(format!(
                "Formato inválido '{format}'. Permitidos: 'wav' o 'mp3'."
            ));
        }
        let output_path = args
            .get("output_path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let write_srt = args.get("write_srt").and_then(Value::as_bool).unwrap_or(false);
        let speed = args
            .get("speed")
            .and_then(Value::as_f64)
            .map(|v| (v as f32).clamp(0.75, 1.25))
            .unwrap_or(1.0);
        let temperature = args
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| (v as f32).clamp(0.3, 1.3));
        let seed = args.get("seed").and_then(Value::as_i64);
        let keep_warm = args.get("keep_warm").and_then(Value::as_bool).unwrap_or(true);

        if self.probe_proxy().await {
            return self
                .generate_via_proxy(
                    raw_text,
                    voice_id,
                    niche,
                    title,
                    auto_tag,
                    &format,
                    output_path,
                    write_srt,
                    speed,
                    temperature,
                    seed,
                    keep_warm,
                )
                .await;
        }

        self.generate_standalone(
            raw_text,
            voice_id,
            niche,
            title,
            auto_tag,
            &format,
            output_path,
            write_srt,
            speed,
            temperature,
            seed,
            keep_warm,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn generate_via_proxy(
        &self,
        raw_text: &str,
        voice_id: Option<String>,
        niche: Option<String>,
        title: Option<String>,
        auto_tag: bool,
        format: &str,
        output_path: Option<PathBuf>,
        write_srt: bool,
        speed: f32,
        temperature: Option<f32>,
        seed: Option<i64>,
        keep_warm: bool,
    ) -> Result<Value, String> {
        let final_text = if auto_tag {
            let tagged = http_post_json(
                self.proxy_port,
                "/api/auto-tag",
                &json!({ "text": raw_text, "niche": niche, "polish": true }),
            )
            .await?;
            tagged
                .get("tagged_text")
                .and_then(Value::as_str)
                .unwrap_or(raw_text)
                .to_string()
        } else {
            raw_text.to_string()
        };

        let gen_req = json!({
            "text": final_text,
            "title": title,
            "engine": "qwen3_tts",
            "voice_id": voice_id,
            "niche": niche,
            "speed": speed,
            "temperature": temperature,
            "seed": seed,
            "master_enabled": true,
            "keep_warm": keep_warm,
            "continuous_take": true,
            "reaction_sfx": true,
        });
        let start = http_post_json(self.proxy_port, "/api/tts/generate", &gen_req).await?;
        let job_id = start
            .get("job_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "Respuesta de /api/tts/generate sin job_id".to_string())?
            .to_string();

        let mut done = Value::Null;
        for _ in 0..MAX_JOB_POLL_ATTEMPTS {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let job = http_get_json(self.proxy_port, &format!("/api/tts/jobs/{job_id}")).await?;
            match job.get("status").and_then(Value::as_str) {
                Some("completed") => {
                    done = job;
                    break;
                }
                Some("failed") => {
                    let msg = job
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Error generando audio");
                    return Err(msg.to_string());
                }
                Some("cancelled") => {
                    return Err("La generación fue cancelada.".to_string());
                }
                _ => continue,
            }
        }
        if done.is_null() {
            return Err("Timeout esperando que termine la generación de audio.".to_string());
        }

        let speech = done
            .get("speech")
            .ok_or_else(|| "Job completado sin objeto 'speech'".to_string())?;
        let speech_id = speech
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "Speech sin id".to_string())?;
        let out_voice_id = speech.get("voice_id").and_then(Value::as_str).unwrap_or("");
        let duration_seconds = speech.get("duration_seconds").cloned().unwrap_or(json!(0));
        let wpm = speech.get("wpm").cloned().unwrap_or(json!(0));
        let lufs = speech.get("lufs").cloned().unwrap_or(json!(0));

        let (status, audio_bytes) = http_request(
            self.proxy_port,
            "GET",
            &format!("/api/speeches/{speech_id}/export/{format}"),
            None,
        )
        .await?;
        if !(200..300).contains(&status) {
            return Err(format!("Error exportando {format} (HTTP {status})"));
        }

        let final_audio_path = if let Some(ref dst) = output_path {
            if let Some(parent) = dst.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            fs::write(dst, &audio_bytes).map_err(|e| e.to_string())?;
            dst.clone()
        } else {
            let doc = http_get_json(self.proxy_port, "/api/doctor").await.ok();
            let root = doc
                .as_ref()
                .and_then(|d| d.get("studio_root"))
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let rel_audio = speech.get("audio_path").and_then(Value::as_str).unwrap_or("");
            let base_wav = root.join("data").join("studio_projects").join(rel_audio);
            if format == "mp3" {
                let mp3_dst = base_wav.with_extension("mp3");
                if let Some(parent) = mp3_dst.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                fs::write(&mp3_dst, &audio_bytes).map_err(|e| e.to_string())?;
                mp3_dst
            } else {
                base_wav
            }
        };

        let mut srt_out_path: Option<String> = None;
        if write_srt {
            if let Ok((st, srt_bytes)) = http_request(
                self.proxy_port,
                "GET",
                &format!("/api/speeches/{speech_id}/export/srt"),
                None,
            )
            .await
            {
                if (200..300).contains(&st) {
                    let srt_dst = final_audio_path.with_extension("srt");
                    fs::write(&srt_dst, &srt_bytes).map_err(|e| e.to_string())?;
                    srt_out_path = Some(srt_dst.to_string_lossy().into_owned());
                }
            }
        }

        let rel_wav = speech.get("audio_path").and_then(Value::as_str).unwrap_or("");
        let rel_cap = speech.get("captions_path").and_then(Value::as_str).unwrap_or("");

        Ok(json!({
            "ok": true,
            "mode": "proxy",
            "speech_id": speech_id,
            "voice_id": out_voice_id,
            "format": format,
            "audio_path": final_audio_path.to_string_lossy(),
            "wav_path": rel_wav,
            "captions_json_path": rel_cap,
            "srt_path": srt_out_path,
            "duration_seconds": duration_seconds,
            "wpm": wpm,
            "lufs": lufs,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    async fn generate_standalone(
        &self,
        raw_text: &str,
        voice_id: Option<String>,
        niche: Option<String>,
        title: Option<String>,
        auto_tag: bool,
        format: &str,
        output_path: Option<PathBuf>,
        write_srt: bool,
        speed: f32,
        temperature: Option<f32>,
        seed: Option<i64>,
        keep_warm: bool,
    ) -> Result<Value, String> {
        let app = self
            .get_or_bootstrap_standalone()
            .await
            .map_err(|e| e.to_string())?;

        let final_text = if auto_tag {
            app.auto_tag_with_options(raw_text, niche.as_deref(), true, 0)
                .map_err(|e| e.to_string())?
                .tagged_text
        } else {
            raw_text.to_string()
        };

        let gen_input = GenerateSpeechInput {
            text: final_text,
            title,
            engine: "qwen3_tts".to_string(),
            voice_id,
            niche,
            accent: None,
            temperature,
            batch_size: None,
            guidance_scale: None,
            expressiveness: None,
            stability: None,
            similarity: None,
            speed,
            seed,
            master_enabled: true,
            quality_mode: "studio".to_string(),
            force_regenerate: false,
            keep_warm,
            continuous_take: true,
            reaction_sfx: true,
            normalize_text: true,
            whisper_karaoke: true,
            voxcpm_mode: None,
            denoise: false,
        };

        let initial_job = app
            .start_speech_generation_job(gen_input)
            .map_err(|e| e.to_string())?;
        let job_id = initial_job.job_id;

        let mut finished = None;
        for _ in 0..MAX_JOB_POLL_ATTEMPTS {
            tokio::time::sleep(Duration::from_millis(120)).await;
            if let Some(j) = app.get_job(&job_id) {
                match j.status {
                    JobStatus::Completed => {
                        finished = Some(j);
                        break;
                    }
                    JobStatus::Failed => {
                        return Err(j
                            .error
                            .unwrap_or_else(|| "Error generando audio en modo standalone.".into()));
                    }
                    JobStatus::Cancelled => {
                        return Err("La generación fue cancelada.".to_string());
                    }
                    JobStatus::Queued | JobStatus::Running => continue,
                }
            }
        }
        let done = finished
            .ok_or_else(|| "Timeout esperando que termine la generación de audio.".to_string())?;
        let speech = done
            .speech
            .ok_or_else(|| "Job completado sin SpeechRecord.".to_string())?;

        let wav_path = app.paths.projects_dir.join(&speech.audio_path);
        let captions_path = app.paths.projects_dir.join(&speech.captions_path);

        let produced_path = if format == "mp3" {
            let mp3_dst = wav_path.with_extension("mp3");
            let w_clone = wav_path.clone();
            let m_clone = mp3_dst.clone();
            tokio::task::spawn_blocking(move || FfmpegMaster::encode_mp3(&w_clone, &m_clone, 192))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            mp3_dst
        } else {
            wav_path.clone()
        };

        let final_audio_path = if let Some(ref dst) = output_path {
            if let Some(parent) = dst.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            if dst != &produced_path {
                fs::copy(&produced_path, dst).map_err(|e| e.to_string())?;
            }
            dst.clone()
        } else {
            produced_path
        };

        let mut srt_out_path: Option<String> = None;
        if write_srt && captions_path.is_file() {
            let cap_raw = fs::read_to_string(&captions_path).map_err(|e| e.to_string())?;
            let cap_doc: CaptionsDoc = serde_json::from_str(&cap_raw).map_err(|e| e.to_string())?;
            let srt_text = captions_to_srt(&cap_doc);
            let srt_dst = final_audio_path.with_extension("srt");
            fs::write(&srt_dst, srt_text).map_err(|e| e.to_string())?;
            srt_out_path = Some(srt_dst.to_string_lossy().into_owned());
        }

        Ok(json!({
            "ok": true,
            "mode": "standalone",
            "speech_id": speech.id,
            "voice_id": speech.voice_id,
            "format": format,
            "audio_path": final_audio_path.to_string_lossy(),
            "wav_path": wav_path.to_string_lossy(),
            "captions_json_path": captions_path.to_string_lossy(),
            "srt_path": srt_out_path,
            "duration_seconds": speech.duration_seconds,
            "wpm": speech.wpm,
            "lufs": speech.lufs,
        }))
    }

    async fn tool_evict_vram(&self) -> Result<Value, String> {
        if self.probe_proxy().await {
            return http_post_json(self.proxy_port, "/api/vram/evict", &json!({})).await;
        }
        let app = self
            .get_or_bootstrap_standalone()
            .await
            .map_err(|e| e.to_string())?;
        let (evicted, status) = tokio::task::spawn_blocking(move || {
            let count = app.evict_vram_now()?;
            let vram = app.vram.status()?;
            Ok::<_, DomainError>((count, vram))
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

        Ok(json!({
            "ok": true,
            "evicted_count": evicted,
            "vram": status,
        }))
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "tesitura_status",
            "description": "Check Tesitura GPU VRAM status, Qwen3-TTS readiness, FFmpeg availability, voice count, and whether MCP is proxying the running desktop app or running standalone.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "tesitura_list_voices",
            "description": "List all available voices in Tesitura's vault including language, LoRA status, multi-style clips, and reaction clips.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "tesitura_auto_tag",
            "description": "Clean and auto-annotate a raw Spanish script with acting tags ([thoughtful], [tense], [whisper], [dramatic], [sighs], [chuckles], [sarcastic], [pause 400ms]).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Raw Spanish script text." },
                    "niche": {
                        "type": "string",
                        "enum": ["auto", "terror", "historia", "dilema", "curiosidad", "animado"]
                    },
                    "polish": { "type": "boolean", "default": true }
                },
                "required": ["text"],
                "additionalProperties": false
            }
        },
        {
            "name": "tesitura_generate_audio",
            "description": "Generate mastered local Spanish audio (WAV or MP3, optional SRT) with Tesitura (Qwen3-TTS 1.7B + per-voice LoRA). Best for short/medium clips up to 8000 characters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Script to narrate (<= 8000 chars). May include inline acting tags." },
                    "voice_id": { "type": "string", "description": "Voice id from tesitura_list_voices." },
                    "niche": {
                        "type": "string",
                        "enum": ["auto", "terror", "historia", "dilema", "curiosidad", "animado"]
                    },
                    "auto_tag": { "type": "boolean", "default": false },
                    "format": { "type": "string", "enum": ["wav", "mp3"], "default": "wav" },
                    "output_path": { "type": "string", "description": "Optional destination path to copy the final WAV/MP3." },
                    "write_srt": { "type": "boolean", "default": false, "description": "If true, writes a sibling .srt next to the audio output." },
                    "speed": { "type": "number", "minimum": 0.75, "maximum": 1.25, "default": 1.0 },
                    "temperature": { "type": "number", "minimum": 0.3, "maximum": 1.3 },
                    "seed": { "type": "integer" },
                    "keep_warm": { "type": "boolean", "default": true },
                    "title": { "type": "string" }
                },
                "required": ["text"],
                "additionalProperties": false
            }
        },
        {
            "name": "tesitura_evict_vram",
            "description": "Unload Tesitura's active TTS sidecar to free GPU VRAM immediately.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }
    ])
}

async fn http_get_json(port: u16, path: &str) -> Result<Value, String> {
    let (status, body) = http_request(port, "GET", path, None).await?;
    let val: Value = serde_json::from_slice(&body)
        .map_err(|e| format!("JSON inválido de {path} (HTTP {status}): {e}"))?;
    if !(200..300).contains(&status) {
        let err = val
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("error HTTP");
        return Err(format!("HTTP {status}: {err}"));
    }
    Ok(val)
}

async fn http_post_json(port: u16, path: &str, payload: &Value) -> Result<Value, String> {
    let body_bytes = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let (status, body) = http_request(port, "POST", path, Some(&body_bytes)).await?;
    let val: Value = serde_json::from_slice(&body)
        .map_err(|e| format!("JSON inválido de {path} (HTTP {status}): {e}"))?;
    if !(200..300).contains(&status) {
        let err = val
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("error HTTP");
        return Err(format!("HTTP {status}: {err}"));
    }
    Ok(val)
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let rel_crlf = raw[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "Chunked body truncado".to_string())?;
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_crlf])
            .map_err(|e| format!("Tamaño chunk inválido: {e}"))?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|e| format!("Hex chunk inválido '{size_hex}': {e}"))?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            break;
        }
        if pos + chunk_len > raw.len() {
            return Err("Chunk incompleto".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

async fn http_request(
    port: u16,
    method: &str,
    path: &str,
    json_body: Option<&[u8]>,
) -> Result<(u16, Vec<u8>), String> {
    let addr = format!("127.0.0.1:{port}");
    let mut stream = tokio::time::timeout(HTTP_IO_TIMEOUT, TcpStream::connect(&addr))
        .await
        .map_err(|_| format!("Timeout conectando a Tesitura en {addr}"))?
        .map_err(|e| format!("No se pudo conectar a {addr}: {e}"))?;

    let mut req = if let Some(body) = json_body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes()
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
            .into_bytes()
    };
    if let Some(body) = json_body {
        req.extend_from_slice(body);
    }

    tokio::time::timeout(HTTP_IO_TIMEOUT, stream.write_all(&req))
        .await
        .map_err(|_| "Timeout escribiendo HTTP local".to_string())?
        .map_err(|e| e.to_string())?;
    stream.flush().await.map_err(|e| e.to_string())?;

    let mut raw = Vec::new();
    tokio::time::timeout(HTTP_IO_TIMEOUT, stream.read_to_end(&mut raw))
        .await
        .map_err(|_| "Timeout leyendo respuesta HTTP local".to_string())?
        .map_err(|e| e.to_string())?;

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "Respuesta HTTP inválida (sin separador de headers)".to_string())?;
    let head = String::from_utf8_lossy(&raw[..header_end]);
    let body_raw = &raw[header_end + 4..];

    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Línea de estado HTTP inválida: {status_line}"))?;
    let is_chunked = lines.any(|l| {
        let lower = l.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let body = if is_chunked {
        decode_chunked_body(body_raw)?
    } else {
        body_raw.to_vec()
    };
    Ok((status, body))
}

pub async fn run_stdio_server(port: u16) -> Result<(), DomainError> {
    let backend = McpBackend::new(port);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let locked = stdin.lock();
        for line_res in std::io::BufReader::new(locked).lines() {
            match line_res {
                Ok(line) => {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    while let Some(line) = rx.recv().await {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Result<Value, _> = serde_json::from_str(trimmed);
        let resp_opt = match parsed {
            Ok(val) => backend.handle_rpc_value(val).await,
            Err(err) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": format!("Parse error: {err}")
                }
            })),
        };
        if let Some(resp) = resp_opt {
            let mut out = serde_json::to_vec(&resp).map_err(|e| DomainError::Io(e.to_string()))?;
            out.push(b'\n');
            let stdout = std::io::stdout();
            let mut locked = stdout.lock();
            locked
                .write_all(&out)
                .map_err(|e| DomainError::Io(e.to_string()))?;
            locked.flush().map_err(|e| DomainError::Io(e.to_string()))?;
        }
    }

    backend.shutdown().await;
    Ok(())
}
