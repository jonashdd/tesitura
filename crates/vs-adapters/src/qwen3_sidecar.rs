use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use tempfile::{Builder as TempBuilder, NamedTempFile};
use vs_domain::audio_prep::{
    read_wav_mono_f32, trim_reference_samples, trim_speech_edges_rms, write_wav_s16le,
};
use vs_domain::error::DomainError;
use vs_domain::ports::{SynthOutput, SynthRequest, TtsEnginePort};
use vs_domain::script::EngineId;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const MAX_OUTBOUND_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_INBOUND_FRAME_BYTES: usize = 128 * 1024 * 1024;
const STDERR_RING_CAP: usize = 40;
const READY_TIMEOUT: Duration = Duration::from_secs(60);
const PING_TIMEOUT: Duration = Duration::from_secs(15);
/// Silence limit between ANY two frames (worker heartbeats every 5s during downloads & CUDA).
const OP_IDLE_TIMEOUT: Duration = Duration::from_secs(180);

struct LiveSidecar {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Result<serde_json::Value, DomainError>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl LiveSidecar {
    fn recv_frame(&self, timeout: Duration) -> Result<serde_json::Value, DomainError> {
        match self.rx.recv_timeout(timeout) {
            Ok(res) => res,
            Err(RecvTimeoutError::Timeout) => Err(DomainError::Adapter(format!(
                "Timeout IPC de Qwen3-TTS ({} s sin respuesta ni heartbeat){}",
                timeout.as_secs(),
                format_stderr_tail(&self.stderr_tail)
            ))),
            Err(RecvTimeoutError::Disconnected) => Err(DomainError::Adapter(format!(
                "Sidecar Qwen3-TTS se desconectó inesperadamente{}",
                format_stderr_tail(&self.stderr_tail)
            ))),
        }
    }
}

struct PreparedRefEntry {
    temp_file: NamedTempFile,
    was_capped: bool,
}

pub struct Qwen3Sidecar {
    python_path: PathBuf,
    worker_script: PathBuf,
    models_dir: PathBuf,
    snapshot_dir: Option<PathBuf>,
    voice_design_script: Option<PathBuf>,
    voice_design_snapshot_dir: Option<PathBuf>,
    prompt_cache_dir: Option<PathBuf>,
    state: Mutex<Option<LiveSidecar>>,
    ref_cache: Mutex<HashMap<(PathBuf, u64, u64), PreparedRefEntry>>,
    prompt_cache_hits: AtomicUsize,
    rolling_hits: AtomicUsize,
    last_prompt_cache_hit: Mutex<Option<bool>>,
}

pub fn map_qwen3_language(raw: &str) -> &'static str {
    let norm = raw.trim().to_ascii_lowercase().replace('_', "-");
    if norm.is_empty() || norm == "auto" {
        return "Spanish";
    }
    match norm.as_str() {
        "es" | "es-mx" | "es-419" | "es-co" | "es-ar" | "es-es" | "spanish" | "espanol" => {
            "Spanish"
        }
        "en" | "en-us" | "en-gb" | "english" => "English",
        "fr" | "fr-fr" | "french" => "French",
        "pt" | "pt-br" | "pt-pt" | "portuguese" => "Portuguese",
        "de" | "de-de" | "german" => "German",
        "it" | "it-it" | "italian" => "Italian",
        "ja" | "jp" | "japanese" => "Japanese",
        "ko" | "kr" | "korean" => "Korean",
        "zh" | "zh-cn" | "zh-tw" | "chinese" => "Chinese",
        "ru" | "russian" => "Russian",
        _ => match norm.split('-').next().unwrap_or("") {
            "es" => "Spanish",
            "en" => "English",
            "fr" => "French",
            "pt" => "Portuguese",
            "de" => "German",
            "it" => "Italian",
            "ja" => "Japanese",
            "ko" => "Korean",
            "zh" => "Chinese",
            "ru" => "Russian",
            _ => "Spanish",
        },
    }
}

fn write_frame<W: Write>(writer: &mut W, payload: &serde_json::Value) -> Result<(), DomainError> {
    let body = serde_json::to_vec(payload)
        .map_err(|e| DomainError::Adapter(format!("Error serializando frame IPC Qwen3: {e}")))?;
    if body.len() > MAX_OUTBOUND_FRAME_BYTES {
        return Err(DomainError::Adapter(format!(
            "Frame IPC saliente Qwen3 excede 64 MiB ({} bytes)",
            body.len()
        )));
    }
    let header = (body.len() as u32).to_be_bytes();
    writer
        .write_all(&header)
        .and_then(|_| writer.write_all(&body))
        .and_then(|_| writer.flush())
        .map_err(|e| DomainError::Adapter(format!("Error escribiendo frame a Qwen3 sidecar: {e}")))
}

fn read_frame<R: Read>(reader: &mut R) -> Result<serde_json::Value, DomainError> {
    let mut header = [0u8; 4];
    reader
        .read_exact(&mut header)
        .map_err(|e| DomainError::Adapter(format!("EOF o error leyendo header IPC Qwen3: {e}")))?;
    let len = u32::from_be_bytes(header) as usize;
    if len > MAX_INBOUND_FRAME_BYTES {
        return Err(DomainError::Adapter(format!(
            "Frame IPC entrante Qwen3 excede 128 MiB ({len} bytes)"
        )));
    }
    let mut body = vec![0u8; len];
    reader
        .read_exact(&mut body)
        .map_err(|e| {
            DomainError::Adapter(format!("Lectura incompleta de body IPC Qwen3 ({len}B): {e}"))
        })?;
    serde_json::from_slice(&body)
        .map_err(|e| DomainError::Adapter(format!("JSON IPC inválido desde Qwen3 sidecar: {e}")))
}

fn format_stderr_tail(tail: &Arc<Mutex<VecDeque<String>>>) -> String {
    let Ok(guard) = tail.lock() else {
        return String::new();
    };
    if guard.is_empty() {
        String::new()
    } else {
        format!(
            " | stderr: {}",
            guard.iter().cloned().collect::<Vec<_>>().join(" // ")
        )
    }
}

fn decode_pcm_item(b64: &str, fmt: &str, sr: u32) -> Result<SynthOutput, DomainError> {
    let raw_bytes = BASE64_STD
        .decode(b64)
        .map_err(|e| DomainError::Adapter(format!("Base64 inválido en audio IPC Qwen3: {e}")))?;

    let raw_samples: Vec<f32> = if fmt == "s16le" {
        raw_bytes
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32) / 32768.0)
            .collect()
    } else {
        raw_bytes
            .chunks_exact(4)
            .map(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v.is_finite() {
                    v.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect()
    };

    let trimmed = trim_speech_edges_rms(&raw_samples, sr, 0.030, 0.070);
    let duration_sec = if sr > 0 {
        trimmed.len() as f32 / sr as f32
    } else {
        0.0
    };

    Ok(SynthOutput {
        samples: trimmed,
        sample_rate: sr,
        duration_sec,
    })
}

impl Qwen3Sidecar {
    pub fn new(
        python_path: PathBuf,
        worker_script: PathBuf,
        models_dir: PathBuf,
        snapshot_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            python_path,
            worker_script,
            models_dir,
            snapshot_dir,
            voice_design_script: None,
            voice_design_snapshot_dir: None,
            prompt_cache_dir: None,
            state: Mutex::new(None),
            ref_cache: Mutex::new(HashMap::new()),
            prompt_cache_hits: AtomicUsize::new(0),
            rolling_hits: AtomicUsize::new(0),
            last_prompt_cache_hit: Mutex::new(None),
        }
    }

    pub fn with_prompt_cache_dir(mut self, dir: PathBuf) -> Self {
        self.prompt_cache_dir = Some(dir);
        self
    }

    pub fn with_voice_design(
        mut self,
        script: PathBuf,
        snapshot_dir: Option<PathBuf>,
    ) -> Self {
        self.voice_design_script = Some(script);
        self.voice_design_snapshot_dir = snapshot_dir;
        self
    }

    fn run_voice_design_oneshot(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
        let script = self.voice_design_script.as_ref().ok_or_else(|| {
            DomainError::Adapter("Script de Qwen3 VoiceDesign no configurado.".into())
        })?;
        if !self.python_path.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe Python de Qwen3-TTS: {}",
                self.python_path.display()
            )));
        }
        if !script.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe worker Qwen3 VoiceDesign: {}",
                script.display()
            )));
        }
        let instruct = req
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                DomainError::Validation("Falta la descripción de voz para Qwen3 VoiceDesign.".into())
            })?;

        // Free any warm Base Qwen3 worker before loading VoiceDesign on 8 GB GPUs.
        let _ = self.shutdown();

        let tmp_wav = TempBuilder::new()
            .prefix("vs_qwen3_vd_")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear WAV temporal VoiceDesign: {e}")))?;
        let out_path = tmp_wav.path().to_path_buf();

        let lang = map_qwen3_language(&req.language);
        let mut cmd = Command::new(&self.python_path);
        cmd.arg(script)
            .arg("--text")
            .arg(&req.text)
            .arg("--instruct")
            .arg(instruct)
            .arg("--language")
            .arg(lang)
            .arg("--out")
            .arg(&out_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("PYTHONUNBUFFERED", "1")
            .env("HF_HUB_DISABLE_SYMLINKS", "1")
            .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            .env("HF_HUB_DISABLE_XET", "1")
            .env("HF_DEACTIVATE_ASYNC_LOAD", "1")
            .env("TORCH_COMPILE_DISABLE", "1")
            .env("TORCHDYNAMO_DISABLE", "1")
            .env("TORCHINDUCTOR_DISABLE", "1");

        if let Some(seed) = req.seed {
            cmd.arg("--seed").arg(seed.to_string());
        }
        if let Some(snap) = &self.voice_design_snapshot_dir {
            cmd.env("QWEN3_VOICE_DESIGN_MODEL", snap);
        }

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let output = cmd.output().map_err(|e| {
            DomainError::Adapter(format!("Fallo al ejecutar Qwen3 VoiceDesign: {e}"))
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let tail: String = stderr
                .lines()
                .rev()
                .take(12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join(" | ");
            return Err(DomainError::Adapter(format!(
                "Qwen3 VoiceDesign terminó con error ({:?}): {tail}",
                output.status.code()
            )));
        }

        let decoded = read_wav_mono_f32(&out_path)?;
        let trimmed = trim_speech_edges_rms(&decoded.samples, decoded.sample_rate, 0.030, 0.070);
        let duration_sec = if decoded.sample_rate > 0 {
            trimmed.len() as f32 / decoded.sample_rate as f32
        } else {
            0.0
        };
        Ok(SynthOutput {
            samples: trimmed,
            sample_rate: decoded.sample_rate,
            duration_sec,
        })
    }

    pub fn prompt_cache_hits(&self) -> usize {
        self.prompt_cache_hits.load(Ordering::Relaxed)
    }

    pub fn rolling_hits(&self) -> usize {
        self.rolling_hits.load(Ordering::Relaxed)
    }

    pub fn last_prompt_cache_hit(&self) -> Option<bool> {
        self.last_prompt_cache_hit.lock().ok().and_then(|g| *g)
    }

    pub fn prepared_ref_cache_len(&self) -> usize {
        self.ref_cache.lock().map(|g| g.len()).unwrap_or(0)
    }

    fn prepare_ref_cached(&self, ref_path: &Path) -> Result<(PathBuf, bool), DomainError> {
        let meta = fs::metadata(ref_path).map_err(|e| {
            DomainError::Io(format!(
                "No se pudo leer metadata del WAV de referencia '{}': {e}",
                ref_path.display()
            ))
        })?;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let key = (ref_path.to_path_buf(), mtime_ns, meta.len());

        if let Ok(cache) = self.ref_cache.lock() {
            if let Some(entry) = cache.get(&key) {
                if entry.temp_file.path().is_file() {
                    return Ok((entry.temp_file.path().to_path_buf(), entry.was_capped));
                }
            }
        }

        let decoded = read_wav_mono_f32(ref_path)?;
        let (trimmed, was_capped) = trim_reference_samples(&decoded.samples, decoded.sample_rate);
        let tmp = TempBuilder::new()
            .prefix("vs_qwen3_ref_")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear ref temp WAV Qwen3: {e}")))?;
        write_wav_s16le(tmp.path(), &trimmed, decoded.sample_rate)?;
        let cached_path = tmp.path().to_path_buf();

        if let Ok(mut cache) = self.ref_cache.lock() {
            if cache.len() >= 16 {
                if let Some(oldest_key) = cache.keys().next().cloned() {
                    cache.remove(&oldest_key);
                }
            }
            cache.insert(
                key,
                PreparedRefEntry {
                    temp_file: tmp,
                    was_capped,
                },
            );
        }

        Ok((cached_path, was_capped))
    }

    pub fn is_running(&self) -> bool {
        let Ok(mut guard) = self.state.lock() else {
            return false;
        };
        if let Some(live) = guard.as_mut() {
            match live.child.try_wait() {
                Ok(None) => true,
                _ => {
                    *guard = None;
                    false
                }
            }
        } else {
            false
        }
    }

    fn spawn_sidecar(&self) -> Result<LiveSidecar, DomainError> {
        if !self.python_path.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe el intérprete Python de Qwen3-TTS: {}",
                self.python_path.display()
            )));
        }
        if !self.worker_script.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe el worker de Qwen3-TTS: {}",
                self.worker_script.display()
            )));
        }

        let mut cmd = Command::new(&self.python_path);
        cmd.arg(&self.worker_script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("PYTHONUNBUFFERED", "1")
            .env("HF_HOME", &self.models_dir)
            .env("HF_HUB_CACHE", &self.models_dir)
            .env("TORCH_HOME", &self.models_dir)
            .env("HF_HUB_DISABLE_SYMLINKS", "1")
            .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            .env("HF_HUB_DISABLE_XET", "1")
            .env("TORCH_COMPILE_DISABLE", "1")
            .env("TORCHDYNAMO_DISABLE", "1")
            .env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            .env("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1");

        if let Some(snap) = &self.snapshot_dir {
            cmd.env("QWEN3_TTS_MODEL", snap);
            cmd.env("HF_HUB_OFFLINE", "1");
        }
        if let Some(cache_dir) = &self.prompt_cache_dir {
            let _ = fs::create_dir_all(cache_dir);
            cmd.env("QWEN3_PROMPT_CACHE_DIR", cache_dir);
        }

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd
            .spawn()
            .map_err(|e| DomainError::Adapter(format!("Fallo al iniciar sidecar Qwen3-TTS: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| DomainError::Adapter("Qwen3 sidecar sin stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DomainError::Adapter("Qwen3 sidecar sin stdout".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| DomainError::Adapter("Qwen3 sidecar sin stderr".into()))?;

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAP)));
        let tail_clone = Arc::clone(&stderr_tail);
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim().to_string();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(mut buf) = tail_clone.lock() {
                    if buf.len() >= STDERR_RING_CAP {
                        buf.pop_front();
                    }
                    buf.push_back(trimmed);
                }
            }
        });

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut buf_stdout = BufReader::new(stdout);
            loop {
                let res = read_frame(&mut buf_stdout);
                let is_err = res.is_err();
                if tx.send(res).is_err() || is_err {
                    break;
                }
            }
        });

        let ready = match rx.recv_timeout(READY_TIMEOUT) {
            Ok(Ok(frame)) => frame,
            Ok(Err(err)) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DomainError::Adapter(format!(
                    "Sidecar Qwen3-TTS no envió handshake ready: {err}{}",
                    format_stderr_tail(&stderr_tail)
                )));
            }
            Err(RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DomainError::Adapter(format!(
                    "Timeout iniciando Qwen3-TTS ({} s esperando ready){}",
                    READY_TIMEOUT.as_secs(),
                    format_stderr_tail(&stderr_tail)
                )));
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DomainError::Adapter(format!(
                    "Sidecar Qwen3-TTS cerró antes del handshake ready{}",
                    format_stderr_tail(&stderr_tail)
                )));
            }
        };

        if ready.get("op").and_then(|v| v.as_str()) != Some("ready") {
            let _ = child.kill();
            let _ = child.wait();
            return Err(DomainError::Adapter(format!(
                "Handshake inesperado de Qwen3-TTS: {ready}{}",
                format_stderr_tail(&stderr_tail)
            )));
        }

        Ok(LiveSidecar {
            child,
            stdin: Some(stdin),
            rx,
            stderr_tail,
        })
    }

    fn with_live<T, F>(&self, op: F) -> Result<T, DomainError>
    where
        F: FnOnce(&mut LiveSidecar) -> Result<T, DomainError>,
    {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de Qwen3-TTS envenenado".into()))?;

        let needs_spawn = match guard.as_mut() {
            Some(live) => !matches!(live.child.try_wait(), Ok(None)),
            None => true,
        };
        if needs_spawn {
            *guard = Some(self.spawn_sidecar()?);
        }

        let live = guard.as_mut().expect("qwen3 sidecar spawned");
        let res = op(live);
        if res.is_err() {
            let timed_out = matches!(
                &res,
                Err(DomainError::Adapter(msg)) if msg.contains("Timeout IPC")
            );
            if timed_out {
                let _ = live.child.kill();
                let _ = live.child.wait();
                *guard = None;
            } else if !matches!(live.child.try_wait(), Ok(None)) {
                *guard = None;
            }
        }
        res
    }

    pub fn ping(&self) -> Result<f64, DomainError> {
        self.with_live(|live| {
            let stdin = live
                .stdin
                .as_mut()
                .ok_or_else(|| DomainError::Adapter("stdin Qwen3 cerrado".into()))?;
            write_frame(stdin, &serde_json::json!({ "op": "ping" }))?;
            loop {
                let msg = live.recv_frame(PING_TIMEOUT).map_err(|e| {
                    DomainError::Adapter(format!("{e}{}", format_stderr_tail(&live.stderr_tail)))
                })?;
                match msg.get("op").and_then(|v| v.as_str()) {
                    Some("pong") => {
                        let vram = msg.get("vram_mb").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        return Ok(vram);
                    }
                    Some("progress") => continue,
                    Some("error") => {
                        let detail = msg
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("error desconocido");
                        return Err(DomainError::Adapter(format!(
                            "Qwen3-TTS ping error: {detail}{}",
                            format_stderr_tail(&live.stderr_tail)
                        )));
                    }
                    other => {
                        return Err(DomainError::Adapter(format!(
                            "Respuesta inesperada a ping Qwen3: {other:?}"
                        )));
                    }
                }
            }
        })
    }

    fn record_prompt_hit(&self, frame: &serde_json::Value) {
        if let Some(rh) = frame.get("rolling_hits").and_then(|v| v.as_u64()) {
            if rh > 0 {
                self.rolling_hits.fetch_add(rh as usize, Ordering::Relaxed);
            }
        }
        if let Some(hits) = frame.get("prompt_cache_hits").and_then(|v| v.as_u64()) {
            let hits_usize = hits as usize;
            if hits_usize > 0 {
                self.prompt_cache_hits
                    .fetch_add(hits_usize, Ordering::Relaxed);
            }
            if let Ok(mut last) = self.last_prompt_cache_hit.lock() {
                *last = Some(hits_usize > 0);
            }
            return;
        }
        if let Some(hit) = frame.get("prompt_cache_hit").and_then(|v| v.as_bool()) {
            if hit {
                self.prompt_cache_hits.fetch_add(1, Ordering::Relaxed);
            }
            if let Ok(mut last) = self.last_prompt_cache_hit.lock() {
                *last = Some(hit);
            }
        }
    }
}

impl TtsEnginePort for Qwen3Sidecar {
    fn engine_id(&self) -> EngineId {
        EngineId::Qwen3Tts
    }

    fn is_available(&self) -> bool {
        self.python_path.is_file() && self.worker_script.is_file()
    }

    fn supports_batch(&self) -> bool {
        true
    }

    fn prompt_cache_hits(&self) -> usize {
        self.prompt_cache_hits.load(Ordering::Relaxed)
    }

    fn rolling_hits(&self) -> usize {
        self.rolling_hits.load(Ordering::Relaxed)
    }

    fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
        if req.text.trim().is_empty() {
            return Err(DomainError::Validation(
                "Texto vacío en SynthRequest".into(),
            ));
        }

        if req.ref_audio.is_none()
            && req
                .description
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
        {
            return self.run_voice_design_oneshot(req);
        }

        let ref_path = req.ref_audio.as_deref().ok_or_else(|| {
            DomainError::Validation("Qwen3-TTS 1.7B requiere una voz de referencia (ref_audio).".into())
        })?;
        let (prepared_ref, was_capped) = self.prepare_ref_cached(ref_path)?;
        let effective_ref_text = if was_capped { None } else { req.ref_text.clone() };
        let prepared_anchor = match req.anchor_ref_audio.as_deref() {
            Some(anchor_path) if anchor_path != ref_path => {
                let (prep, _) = self.prepare_ref_cached(anchor_path)?;
                Some(prep)
            }
            _ => None,
        };

        let temperature = req.temperature.unwrap_or(0.70).clamp(0.3, 1.3);
        let top_p = req.top_p.unwrap_or(0.90).clamp(0.5, 1.0);
        let lang = map_qwen3_language(&req.language);

        let mut payload = serde_json::Map::new();
        payload.insert("op".into(), serde_json::Value::String("synthesize".into()));
        payload.insert("text".into(), serde_json::Value::String(req.text.clone()));
        payload.insert("language".into(), serde_json::Value::String(lang.into()));
        payload.insert(
            "ref_audio".into(),
            serde_json::Value::String(prepared_ref.to_string_lossy().into_owned()),
        );
        payload.insert(
            "lora_adapter_path".into(),
            match req.lora_adapter_path.as_deref() {
                Some(p) => serde_json::Value::String(p.to_string_lossy().into_owned()),
                None => serde_json::Value::Null,
            },
        );
        if let Some(sk) = req.style_key.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert("style_key".into(), serde_json::Value::String(sk.to_string()));
        }
        if let Some(anchor) = prepared_anchor {
            payload.insert(
                "anchor_ref_audio".into(),
                serde_json::Value::String(anchor.to_string_lossy().into_owned()),
            );
        }
        if let Some(rt) = effective_ref_text.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert("ref_text".into(), serde_json::Value::String(rt.to_string()));
        }
        payload.insert("temperature".into(), serde_json::json!(temperature));
        payload.insert("top_p".into(), serde_json::json!(top_p));
        payload.insert(
            "audio_format".into(),
            serde_json::Value::String("s16le".into()),
        );
        if let Some(seed) = req.seed {
            payload.insert("seed".into(), serde_json::json!(seed));
        }

        let req_json = serde_json::Value::Object(payload);

        self.with_live(|live| {
            let stdin = live
                .stdin
                .as_mut()
                .ok_or_else(|| DomainError::Adapter("stdin de Qwen3-TTS cerrado".into()))?;
            write_frame(stdin, &req_json)?;

            loop {
                let frame = live.recv_frame(OP_IDLE_TIMEOUT)?;

                match frame.get("op").and_then(|v| v.as_str()) {
                    Some("progress") => continue,
                    Some("error") => {
                        let stage = frame
                            .get("stage")
                            .and_then(|v| v.as_str())
                            .unwrap_or("synthesize");
                        let message = frame
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("error desconocido");
                        return Err(DomainError::Adapter(format!(
                            "Qwen3-TTS falló en etapa '{stage}': {message}{}",
                            format_stderr_tail(&live.stderr_tail)
                        )));
                    }
                    Some("audio") => {
                        self.record_prompt_hit(&frame);
                        let b64 = frame
                            .get("audio_pcm_b64")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                DomainError::Adapter("Frame audio Qwen3 sin audio_pcm_b64".into())
                            })?;
                        let fmt = frame
                            .get("audio_format")
                            .and_then(|v| v.as_str())
                            .unwrap_or("f32le");
                        let sr = frame
                            .get("sample_rate")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(24_000) as u32;
                        return decode_pcm_item(b64, fmt, sr);
                    }
                    other => {
                        return Err(DomainError::Adapter(format!(
                            "Frame desconocido de Qwen3-TTS: {other:?}"
                        )));
                    }
                }
            }
        })
    }

    fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            return Ok(vec![self.synthesize(&reqs[0])?]);
        }

        let first = &reqs[0];
        let same_voice = reqs
            .iter()
            .all(|r| r.ref_audio == first.ref_audio && r.anchor_ref_audio == first.anchor_ref_audio);

        let mut items_json = Vec::with_capacity(reqs.len());
        let mut texts = Vec::with_capacity(reqs.len());
        let mut first_prepared: Option<(PathBuf, Option<String>, Option<PathBuf>)> = None;

        for (idx, r) in reqs.iter().enumerate() {
            if r.text.trim().is_empty() {
                return Err(DomainError::Validation(
                    "Texto vacío en synthesize_batch".into(),
                ));
            }
            let ref_path = r.ref_audio.as_deref().ok_or_else(|| {
                DomainError::Validation(
                    "Qwen3-TTS 1.7B requiere una voz de referencia (ref_audio).".into(),
                )
            })?;
            let (prepared_ref, was_capped) = self.prepare_ref_cached(ref_path)?;
            let prepared_anchor = match r.anchor_ref_audio.as_deref() {
                Some(anchor_path) if anchor_path != ref_path => {
                    let (prep, _) = self.prepare_ref_cached(anchor_path)?;
                    Some(prep)
                }
                _ => None,
            };
            let effective_ref_text = if was_capped {
                None
            } else {
                r.ref_text
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            };

            if idx == 0 {
                first_prepared = Some((
                    prepared_ref.clone(),
                    effective_ref_text.clone(),
                    prepared_anchor.clone(),
                ));
            }

            let mut item_obj = serde_json::Map::new();
            item_obj.insert("text".into(), serde_json::Value::String(r.text.clone()));
            item_obj.insert(
                "ref_audio".into(),
                serde_json::Value::String(prepared_ref.to_string_lossy().into_owned()),
            );
            item_obj.insert(
                "ref_text".into(),
                serde_json::Value::String(effective_ref_text.unwrap_or_default()),
            );
            if let Some(sk) = r.style_key.as_deref().filter(|s| !s.trim().is_empty()) {
                item_obj.insert("style_key".into(), serde_json::Value::String(sk.to_string()));
            }
            if let Some(anchor) = prepared_anchor {
                item_obj.insert(
                    "anchor_ref_audio".into(),
                    serde_json::Value::String(anchor.to_string_lossy().into_owned()),
                );
            }
            item_obj.insert(
                "language".into(),
                serde_json::Value::String(map_qwen3_language(&r.language).into()),
            );
            if let Some(t) = r.temperature {
                item_obj.insert("temperature".into(), serde_json::json!(t.clamp(0.3, 1.3)));
            }
            if let Some(p) = r.top_p {
                item_obj.insert("top_p".into(), serde_json::json!(p.clamp(0.5, 1.0)));
            }
            items_json.push(serde_json::Value::Object(item_obj));
            texts.push(r.text.clone());
        }

        let temperature = first.temperature.unwrap_or(0.70).clamp(0.3, 1.3);
        let top_p = first.top_p.unwrap_or(0.90).clamp(0.5, 1.0);
        let lang = map_qwen3_language(&first.language);

        let mut payload = serde_json::Map::new();
        payload.insert(
            "op".into(),
            serde_json::Value::String("synthesize_batch".into()),
        );
        payload.insert("items".into(), serde_json::Value::Array(items_json));
        if same_voice {
            payload.insert("texts".into(), serde_json::json!(texts));
            if let Some((prep_ref, prep_txt, prep_anchor)) = first_prepared {
                payload.insert(
                    "ref_audio".into(),
                    serde_json::Value::String(prep_ref.to_string_lossy().into_owned()),
                );
                if let Some(rt) = prep_txt {
                    payload.insert("ref_text".into(), serde_json::Value::String(rt));
                }
                if let Some(anchor) = prep_anchor {
                    payload.insert(
                        "anchor_ref_audio".into(),
                        serde_json::Value::String(anchor.to_string_lossy().into_owned()),
                    );
                }
            }
        }
        payload.insert("language".into(), serde_json::Value::String(lang.into()));
        payload.insert(
            "lora_adapter_path".into(),
            match first.lora_adapter_path.as_deref() {
                Some(p) => serde_json::Value::String(p.to_string_lossy().into_owned()),
                None => serde_json::Value::Null,
            },
        );
        payload.insert("temperature".into(), serde_json::json!(temperature));
        payload.insert("top_p".into(), serde_json::json!(top_p));
        payload.insert(
            "audio_format".into(),
            serde_json::Value::String("s16le".into()),
        );
        if let Some(seed) = first.seed {
            payload.insert("seed".into(), serde_json::json!(seed));
        }

        let req_json = serde_json::Value::Object(payload);
        let expected_len = reqs.len();

        self.with_live(|live| {
            let stdin = live
                .stdin
                .as_mut()
                .ok_or_else(|| DomainError::Adapter("stdin de Qwen3-TTS cerrado".into()))?;
            write_frame(stdin, &req_json)?;

            loop {
                let frame = live.recv_frame(OP_IDLE_TIMEOUT)?;

                match frame.get("op").and_then(|v| v.as_str()) {
                    Some("progress") => continue,
                    Some("error") => {
                        let stage = frame
                            .get("stage")
                            .and_then(|v| v.as_str())
                            .unwrap_or("synthesize_batch");
                        let message = frame
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("error desconocido");
                        return Err(DomainError::Adapter(format!(
                            "Qwen3-TTS batch falló en etapa '{stage}': {message}{}",
                            format_stderr_tail(&live.stderr_tail)
                        )));
                    }
                    Some("audio_batch") => {
                        self.record_prompt_hit(&frame);
                        let fmt = frame
                            .get("audio_format")
                            .and_then(|v| v.as_str())
                            .unwrap_or("f32le");
                        let sr = frame
                            .get("sample_rate")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(24_000) as u32;
                        let items = frame
                            .get("items")
                            .and_then(|v| v.as_array())
                            .ok_or_else(|| {
                                DomainError::Adapter("Frame audio_batch sin lista 'items'".into())
                            })?;
                        if items.len() != expected_len {
                            return Err(DomainError::Adapter(format!(
                                "Qwen3-TTS devolvió {} audios para un lote de {}",
                                items.len(),
                                expected_len
                            )));
                        }

                        let mut outputs = Vec::with_capacity(items.len());
                        for (idx, item) in items.iter().enumerate() {
                            let b64 = item
                                .get("audio_pcm_b64")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| {
                                    DomainError::Adapter(format!(
                                        "Item {idx} de audio_batch sin audio_pcm_b64"
                                    ))
                                })?;
                            outputs.push(decode_pcm_item(b64, fmt, sr)?);
                        }
                        return Ok(outputs);
                    }
                    other => {
                        return Err(DomainError::Adapter(format!(
                            "Frame desconocido en batch Qwen3-TTS: {other:?}"
                        )));
                    }
                }
            }
        })
    }

    fn synthesize_continuous(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        let first = &reqs[0];
        let mut items_json = Vec::with_capacity(reqs.len());

        for r in reqs {
            if r.text.trim().is_empty() {
                return Err(DomainError::Validation(
                    "Texto vacío en synthesize_continuous".into(),
                ));
            }
            let ref_path = r.ref_audio.as_deref().ok_or_else(|| {
                DomainError::Validation(
                    "Qwen3-TTS 1.7B requiere una voz de referencia (ref_audio).".into(),
                )
            })?;
            let (prepared_ref, was_capped) = self.prepare_ref_cached(ref_path)?;
            let prepared_anchor = match r.anchor_ref_audio.as_deref() {
                Some(anchor_path) if anchor_path != ref_path => {
                    let (prep, _) = self.prepare_ref_cached(anchor_path)?;
                    Some(prep)
                }
                _ => None,
            };
            let effective_ref_text = if was_capped {
                None
            } else {
                r.ref_text
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            };

            let mut item_obj = serde_json::Map::new();
            item_obj.insert("text".into(), serde_json::Value::String(r.text.clone()));
            item_obj.insert(
                "language".into(),
                serde_json::Value::String(map_qwen3_language(&r.language).into()),
            );
            item_obj.insert(
                "ref_audio".into(),
                serde_json::Value::String(prepared_ref.to_string_lossy().into_owned()),
            );
            item_obj.insert(
                "ref_text".into(),
                serde_json::Value::String(effective_ref_text.unwrap_or_default()),
            );
            item_obj.insert(
                "style_key".into(),
                serde_json::Value::String(
                    r.style_key
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("default")
                        .to_string(),
                ),
            );
            if let Some(anchor) = prepared_anchor {
                item_obj.insert(
                    "anchor_ref_audio".into(),
                    serde_json::Value::String(anchor.to_string_lossy().into_owned()),
                );
            }
            item_obj.insert(
                "allow_rolling".into(),
                serde_json::Value::Bool(r.allow_rolling),
            );
            items_json.push(serde_json::Value::Object(item_obj));
        }

        let temperature = first.temperature.unwrap_or(0.70).clamp(0.3, 1.3);
        let top_p = first.top_p.unwrap_or(0.90).clamp(0.5, 1.0);
        let lang = map_qwen3_language(&first.language);

        let mut payload = serde_json::Map::new();
        payload.insert(
            "op".into(),
            serde_json::Value::String("synthesize_continuous".into()),
        );
        payload.insert("items".into(), serde_json::Value::Array(items_json));
        payload.insert("language".into(), serde_json::Value::String(lang.into()));
        payload.insert(
            "lora_adapter_path".into(),
            match first.lora_adapter_path.as_deref() {
                Some(p) => serde_json::Value::String(p.to_string_lossy().into_owned()),
                None => serde_json::Value::Null,
            },
        );
        payload.insert("temperature".into(), serde_json::json!(temperature));
        payload.insert("top_p".into(), serde_json::json!(top_p));
        payload.insert(
            "audio_format".into(),
            serde_json::Value::String("s16le".into()),
        );
        if let Some(seed) = first.seed {
            payload.insert("seed".into(), serde_json::json!(seed));
        }

        let req_json = serde_json::Value::Object(payload);
        let expected_len = reqs.len();

        self.with_live(|live| {
            let stdin = live
                .stdin
                .as_mut()
                .ok_or_else(|| DomainError::Adapter("stdin de Qwen3-TTS cerrado".into()))?;
            write_frame(stdin, &req_json)?;

            loop {
                let frame = live.recv_frame(OP_IDLE_TIMEOUT)?;

                match frame.get("op").and_then(|v| v.as_str()) {
                    Some("progress") => continue,
                    Some("error") => {
                        let stage = frame
                            .get("stage")
                            .and_then(|v| v.as_str())
                            .unwrap_or("synthesize_continuous");
                        let message = frame
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("error desconocido");
                        return Err(DomainError::Adapter(format!(
                            "Qwen3-TTS continuous falló en etapa '{stage}': {message}{}",
                            format_stderr_tail(&live.stderr_tail)
                        )));
                    }
                    Some("audio_batch") => {
                        self.record_prompt_hit(&frame);
                        let fmt = frame
                            .get("audio_format")
                            .and_then(|v| v.as_str())
                            .unwrap_or("f32le");
                        let sr = frame
                            .get("sample_rate")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(24_000) as u32;
                        let items = frame
                            .get("items")
                            .and_then(|v| v.as_array())
                            .ok_or_else(|| {
                                DomainError::Adapter(
                                    "Frame audio_batch (continuous) sin lista 'items'".into(),
                                )
                            })?;
                        if items.len() != expected_len {
                            return Err(DomainError::Adapter(format!(
                                "Qwen3-TTS continuous devolvió {} audios para {} tomas",
                                items.len(),
                                expected_len
                            )));
                        }

                        let mut outputs = Vec::with_capacity(items.len());
                        for (idx, item) in items.iter().enumerate() {
                            let b64 = item
                                .get("audio_pcm_b64")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| {
                                    DomainError::Adapter(format!(
                                        "Item {idx} de audio_batch (continuous) sin audio_pcm_b64"
                                    ))
                                })?;
                            outputs.push(decode_pcm_item(b64, fmt, sr)?);
                        }
                        return Ok(outputs);
                    }
                    other => {
                        return Err(DomainError::Adapter(format!(
                            "Frame desconocido en continuous Qwen3-TTS: {other:?}"
                        )));
                    }
                }
            }
        })
    }

    fn design_voice_pack(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let script = self.voice_design_script.as_ref().ok_or_else(|| {
            DomainError::Adapter("Script de Qwen3 VoiceDesign no configurado.".into())
        })?;
        if !self.python_path.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe Python de Qwen3-TTS: {}",
                self.python_path.display()
            )));
        }
        if !script.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe worker Qwen3 VoiceDesign: {}",
                script.display()
            )));
        }

        // Free warm Base worker once before loading VoiceDesign for the entire style pack.
        let _ = self.shutdown();

        let mut tmp_wavs: Vec<NamedTempFile> = Vec::with_capacity(reqs.len());
        let mut manifest: Vec<serde_json::Value> = Vec::with_capacity(reqs.len());
        for req in reqs {
            let instruct = req
                .description
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    DomainError::Validation("Falta la descripción de voz para Qwen3 VoiceDesign.".into())
                })?;
            let tmp_wav = TempBuilder::new()
                .prefix("vs_qwen3_vd_pack_")
                .suffix(".wav")
                .tempfile()
                .map_err(|e| {
                    DomainError::Io(format!("No se pudo crear WAV temporal VoiceDesign: {e}"))
                })?;
            let out_path = tmp_wav.path().to_string_lossy().into_owned();
            manifest.push(serde_json::json!({
                "key": req.style_key.as_deref().unwrap_or("default"),
                "text": req.text,
                "instruct": instruct,
                "language": map_qwen3_language(&req.language),
                "seed": req.seed,
                "out": out_path,
            }));
            tmp_wavs.push(tmp_wav);
        }

        let manifest_file = TempBuilder::new()
            .prefix("vs_qwen3_vd_manifest_")
            .suffix(".json")
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear manifest VoiceDesign: {e}")))?;
        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|e| DomainError::Adapter(format!("Error serializando manifest: {e}")))?;
        fs::write(manifest_file.path(), manifest_bytes)
            .map_err(|e| DomainError::Io(e.to_string()))?;

        let mut cmd = Command::new(&self.python_path);
        cmd.arg(script)
            .arg("--styles-json")
            .arg(manifest_file.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("PYTHONUNBUFFERED", "1")
            .env("HF_HUB_DISABLE_SYMLINKS", "1")
            .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            .env("HF_HUB_DISABLE_XET", "1")
            .env("HF_DEACTIVATE_ASYNC_LOAD", "1")
            .env("TORCH_COMPILE_DISABLE", "1")
            .env("TORCHDYNAMO_DISABLE", "1")
            .env("TORCHINDUCTOR_DISABLE", "1");
        if let Some(snap) = &self.voice_design_snapshot_dir {
            cmd.env("QWEN3_VOICE_DESIGN_MODEL", snap);
        }

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let output = cmd.output().map_err(|e| {
            DomainError::Adapter(format!("Fallo al ejecutar Qwen3 VoiceDesign pack: {e}"))
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let tail: String = stderr
                .lines()
                .rev()
                .take(12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join(" | ");
            return Err(DomainError::Adapter(format!(
                "Qwen3 VoiceDesign pack terminó con error ({:?}): {tail}",
                output.status.code()
            )));
        }

        let mut outputs = Vec::with_capacity(tmp_wavs.len());
        for tmp_wav in &tmp_wavs {
            let decoded = read_wav_mono_f32(tmp_wav.path())?;
            let trimmed = trim_speech_edges_rms(&decoded.samples, decoded.sample_rate, 0.030, 0.070);
            let duration_sec = if decoded.sample_rate > 0 {
                trimmed.len() as f32 / decoded.sample_rate as f32
            } else {
                0.0
            };
            outputs.push(SynthOutput {
                samples: trimmed,
                sample_rate: decoded.sample_rate,
                duration_sec,
            });
        }
        Ok(outputs)
    }

    fn shutdown(&self) -> Result<(), DomainError> {
        if let Ok(mut cache) = self.ref_cache.lock() {
            cache.clear();
        }
        let mut guard = self
            .state
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de Qwen3-TTS envenenado".into()))?;
        let Some(mut live) = guard.take() else {
            return Ok(());
        };

        if let Some(mut stdin) = live.stdin.take() {
            let _ = write_frame(&mut stdin, &serde_json::json!({ "op": "shutdown" }));
        }

        for _ in 0..25 {
            if let Ok(Some(_)) = live.child.try_wait() {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(40));
        }

        let _ = live.child.kill();
        let _ = live.child.wait();
        Ok(())
    }
}

impl Drop for Qwen3Sidecar {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
