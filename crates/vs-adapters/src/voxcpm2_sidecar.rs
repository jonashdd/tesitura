use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

struct LiveSidecar {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

struct PreparedRefEntry {
    temp_file: NamedTempFile,
    was_capped: bool,
}

pub struct VoxCpm2Sidecar {
    python_path: PathBuf,
    sidecar_script: PathBuf,
    models_dir: PathBuf,
    snapshot_dir: Option<PathBuf>,
    state: Mutex<Option<LiveSidecar>>,
    ref_cache: Mutex<HashMap<(PathBuf, u64, u64), PreparedRefEntry>>,
    prompt_cache_hits: AtomicUsize,
    last_prompt_cache_hit: Mutex<Option<bool>>,
    sdpa_kv_slice_patched: AtomicBool,
}

fn write_frame<W: Write>(writer: &mut W, payload: &serde_json::Value) -> Result<(), DomainError> {
    let body = serde_json::to_vec(payload)
        .map_err(|e| DomainError::Adapter(format!("Error serializando frame IPC: {e}")))?;
    if body.len() > MAX_OUTBOUND_FRAME_BYTES {
        return Err(DomainError::Adapter(format!(
            "Frame IPC saliente excede 64 MiB ({} bytes)",
            body.len()
        )));
    }
    let header = (body.len() as u32).to_be_bytes();
    writer
        .write_all(&header)
        .and_then(|_| writer.write_all(&body))
        .and_then(|_| writer.flush())
        .map_err(|e| DomainError::Adapter(format!("Error escribiendo frame a sidecar: {e}")))
}

fn read_frame<R: Read>(reader: &mut R) -> Result<serde_json::Value, DomainError> {
    let mut header = [0u8; 4];
    reader
        .read_exact(&mut header)
        .map_err(|e| DomainError::Adapter(format!("EOF o error leyendo header IPC: {e}")))?;
    let len = u32::from_be_bytes(header) as usize;
    if len > MAX_INBOUND_FRAME_BYTES {
        return Err(DomainError::Adapter(format!(
            "Frame IPC entrante excede 128 MiB ({len} bytes)"
        )));
    }
    let mut body = vec![0u8; len];
    reader
        .read_exact(&mut body)
        .map_err(|e| DomainError::Adapter(format!("Lectura incompleta de body IPC ({len}B): {e}")))?;
    serde_json::from_slice(&body)
        .map_err(|e| DomainError::Adapter(format!("JSON IPC inválido desde sidecar: {e}")))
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

impl VoxCpm2Sidecar {
    pub fn new(
        python_path: PathBuf,
        sidecar_script: PathBuf,
        models_dir: PathBuf,
        snapshot_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            python_path,
            sidecar_script,
            models_dir,
            snapshot_dir,
            state: Mutex::new(None),
            ref_cache: Mutex::new(HashMap::new()),
            prompt_cache_hits: AtomicUsize::new(0),
            last_prompt_cache_hit: Mutex::new(None),
            sdpa_kv_slice_patched: AtomicBool::new(false),
        }
    }

    pub fn sdpa_kv_slice_patched(&self) -> bool {
        self.sdpa_kv_slice_patched.load(Ordering::Relaxed)
    }

    pub fn prompt_cache_hits(&self) -> usize {
        self.prompt_cache_hits.load(Ordering::Relaxed)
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

        // Decode, trim, and materialize once outside the cache lock
        let decoded = read_wav_mono_f32(ref_path)?;
        let (trimmed, was_capped) =
            trim_reference_samples(&decoded.samples, decoded.sample_rate);
        let tmp = TempBuilder::new()
            .prefix("vs_voxcpm2_ref_")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear ref temp WAV: {e}")))?;
        write_wav_s16le(tmp.path(), &trimmed, decoded.sample_rate)?;
        let cached_path = tmp.path().to_path_buf();

        if let Ok(mut cache) = self.ref_cache.lock() {
            // Keep cache bounded to 8 reference clips
            if cache.len() >= 8 {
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
                "No existe el intérprete Python de VoxCPM2: {}",
                self.python_path.display()
            )));
        }
        if !self.sidecar_script.is_file() {
            return Err(DomainError::Adapter(format!(
                "No existe el script sidecar de VoxCPM2: {}",
                self.sidecar_script.display()
            )));
        }

        let mut cmd = Command::new(&self.python_path);
        cmd.arg(&self.sidecar_script)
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
            .env("HF_DEACTIVATE_ASYNC_LOAD", "1")
            .env("USE_HUB_KERNELS", "0")
            .env("TORCH_COMPILE_DISABLE", "1")
            .env("TORCHDYNAMO_DISABLE", "1")
            .env("TORCHINDUCTOR_DISABLE", "1")
            .env("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1");

        if let Some(snap) = &self.snapshot_dir {
            cmd.env("OMNIVOICE_VOXCPM_MODEL", snap);
        }

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| {
            DomainError::Adapter(format!("Fallo al iniciar sidecar VoxCPM2: {e}"))
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| DomainError::Adapter("Sidecar sin stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DomainError::Adapter("Sidecar sin stdout".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| DomainError::Adapter("Sidecar sin stderr".into()))?;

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

        let mut buf_stdout = BufReader::new(stdout);
        let ready = match read_frame(&mut buf_stdout) {
            Ok(frame) => frame,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DomainError::Adapter(format!(
                    "Sidecar VoxCPM2 no envió handshake ready: {err}{}",
                    format_stderr_tail(&stderr_tail)
                )));
            }
        };

        if ready.get("op").and_then(|v| v.as_str()) != Some("ready") {
            let _ = child.kill();
            let _ = child.wait();
            return Err(DomainError::Adapter(format!(
                "Handshake inesperado de VoxCPM2: {ready}{}",
                format_stderr_tail(&stderr_tail)
            )));
        }

        let sdpa_flag = ready
            .get("sdpa_kv_slice_patched")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        self.sdpa_kv_slice_patched
            .store(sdpa_flag, Ordering::Relaxed);

        Ok(LiveSidecar {
            child,
            stdin: Some(stdin),
            stdout: buf_stdout,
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
            .map_err(|_| DomainError::Adapter("Mutex de VoxCPM2 envenenado".into()))?;

        let needs_spawn = match guard.as_mut() {
            Some(live) => !matches!(live.child.try_wait(), Ok(None)),
            None => true,
        };
        if needs_spawn {
            *guard = Some(self.spawn_sidecar()?);
        }

        let live = guard.as_mut().expect("sidecar spawned");
        let res = op(live);
        if res.is_err() {
            // Check if process died; if so clean up state so next call can respawn cleanly
            if !matches!(live.child.try_wait(), Ok(None)) {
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
                .ok_or_else(|| DomainError::Adapter("stdin cerrado".into()))?;
            write_frame(stdin, &serde_json::json!({ "op": "ping" }))?;
            loop {
                let msg = read_frame(&mut live.stdout).map_err(|e| {
                    DomainError::Adapter(format!("{e}{}", format_stderr_tail(&live.stderr_tail)))
                })?;
                match msg.get("op").and_then(|v| v.as_str()) {
                    Some("pong") => {
                        if let Some(flag) = msg
                            .get("sdpa_kv_slice_patched")
                            .and_then(|v| v.as_bool())
                        {
                            self.sdpa_kv_slice_patched.store(flag, Ordering::Relaxed);
                        }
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
                            "VoxCPM2 ping error: {detail}{}",
                            format_stderr_tail(&live.stderr_tail)
                        )));
                    }
                    other => {
                        return Err(DomainError::Adapter(format!(
                            "Respuesta inesperada a ping: {other:?}"
                        )));
                    }
                }
            }
        })
    }
}

impl TtsEnginePort for VoxCpm2Sidecar {
    fn engine_id(&self) -> EngineId {
        EngineId::Voxcpm2
    }

    fn is_available(&self) -> bool {
        self.python_path.is_file() && self.sidecar_script.is_file()
    }

    fn prompt_cache_hits(&self) -> usize {
        self.prompt_cache_hits.load(Ordering::Relaxed)
    }

    fn sdpa_kv_slice_patched(&self) -> bool {
        self.sdpa_kv_slice_patched.load(Ordering::Relaxed)
    }

    fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
        if req.text.trim().is_empty() {
            return Err(DomainError::Validation(
                "Texto vacío en SynthRequest".into(),
            ));
        }

        // Reuse prepared trimmed reference WAV across phrases (eliminates redundant trims
        // and guarantees identical ref_audio path so worker GPU prompt_cache hits!)
        let mut prepared_ref_path = None;
        let mut effective_ref_text = req.ref_text.clone();
        if let Some(ref_path) = &req.ref_audio {
            let (cached_path, was_capped) = self.prepare_ref_cached(ref_path)?;
            if was_capped {
                // Critical rule: drop ref_text if reference was capped at 30.0s!
                effective_ref_text = None;
            }
            prepared_ref_path = Some(cached_path);
        }

        let guidance_scale = req.guidance_scale.unwrap_or(2.0).clamp(1.0, 4.0);
        let num_step = req.num_step.unwrap_or(10).clamp(4, 32);

        let mut payload = serde_json::Map::new();
        payload.insert("op".into(), serde_json::Value::String("synthesize".into()));
        payload.insert("text".into(), serde_json::Value::String(req.text.clone()));
        payload.insert(
            "audio_format".into(),
            serde_json::Value::String("f32le".into()),
        );
        payload.insert(
            "guidance_scale".into(),
            serde_json::json!(guidance_scale),
        );
        payload.insert("num_step".into(), serde_json::json!(num_step));

        if let Some(ref_p) = &prepared_ref_path {
            payload.insert(
                "ref_audio".into(),
                serde_json::Value::String(ref_p.to_string_lossy().into_owned()),
            );
        }
        if let Some(rt) = effective_ref_text.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert("ref_text".into(), serde_json::Value::String(rt.to_string()));
        }
        if let Some(inst) = req.instruct.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert(
                "instruct".into(),
                serde_json::Value::String(inst.to_string()),
            );
        }
        if let Some(desc) = req.description.as_deref().filter(|s| !s.trim().is_empty()) {
            payload.insert(
                "description".into(),
                serde_json::Value::String(desc.to_string()),
            );
        }
        if let Some(seed) = req.seed {
            payload.insert("seed".into(), serde_json::json!(seed));
        }
        if let Some(mode) = req
            .voxcpm_mode
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            payload.insert(
                "voxcpm_mode".into(),
                serde_json::Value::String(mode.to_string()),
            );
        }
        if req.denoise {
            payload.insert("denoise".into(), serde_json::Value::Bool(true));
        }

        let req_json = serde_json::Value::Object(payload);

        self.with_live(|live| {
            let stdin = live
                .stdin
                .as_mut()
                .ok_or_else(|| DomainError::Adapter("stdin de VoxCPM2 cerrado".into()))?;
            write_frame(stdin, &req_json)?;

            loop {
                let frame = read_frame(&mut live.stdout).map_err(|e| {
                    DomainError::Adapter(format!("{e}{}", format_stderr_tail(&live.stderr_tail)))
                })?;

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
                            "VoxCPM2 falló en etapa '{stage}': {message}{}",
                            format_stderr_tail(&live.stderr_tail)
                        )));
                    }
                    Some("audio") => {
                        if let Some(hit) = frame.get("prompt_cache_hit").and_then(|v| v.as_bool()) {
                            if hit {
                                self.prompt_cache_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            if let Ok(mut last) = self.last_prompt_cache_hit.lock() {
                                *last = Some(hit);
                            }
                        }
                        let b64 = frame
                            .get("audio_pcm_b64")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                DomainError::Adapter("Frame audio sin audio_pcm_b64".into())
                            })?;
                        let fmt = frame
                            .get("audio_format")
                            .and_then(|v| v.as_str())
                            .unwrap_or("f32le");
                        let sr = frame
                            .get("sample_rate")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(48_000) as u32;

                        let raw_bytes = BASE64_STD.decode(b64).map_err(|e| {
                            DomainError::Adapter(format!("Base64 inválido en audio IPC: {e}"))
                        })?;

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

                        return Ok(SynthOutput {
                            samples: trimmed,
                            sample_rate: sr,
                            duration_sec,
                        });
                    }
                    other => {
                        return Err(DomainError::Adapter(format!(
                            "Frame desconocido de VoxCPM2: {other:?}"
                        )));
                    }
                }
            }
        })
    }

    fn shutdown(&self) -> Result<(), DomainError> {
        // Clear cached prepared ref temp WAVs so disk stays clean after shutdown/evict
        if let Ok(mut cache) = self.ref_cache.lock() {
            cache.clear();
        }
        let mut guard = self
            .state
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de VoxCPM2 envenenado".into()))?;
        let Some(mut live) = guard.take() else {
            return Ok(());
        };

        if let Some(mut stdin) = live.stdin.take() {
            let _ = write_frame(&mut stdin, &serde_json::json!({ "op": "shutdown" }));
            // Dropping `stdin` closes the pipe cleanly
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

impl Drop for VoxCpm2Sidecar {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
