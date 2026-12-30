use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use vs_adapters::config::StudioPaths;
use vs_adapters::ffmpeg_master::FfmpegMaster;
use vs_adapters::qwen3_sidecar::Qwen3Sidecar;
use vs_adapters::sqlite_repo::SqliteProjectRepository;
use vs_adapters::voxcpm2_sidecar::VoxCpm2Sidecar;
use vs_adapters::vram_governor::NvidiaVramGovernor;
use vs_adapters::whisper_aligner::{transcribe_reference_wav, WhisperAligner};
use vs_domain::audio_prep::{trim_reference_samples, write_wav_s16le};
use vs_domain::compiler::{compile_render_plan, RenderPlan, VoiceLookupEntry};
use vs_domain::director::{classify_niche_heuristic, direct_script_heuristic};
use vs_domain::error::DomainError;
use vs_domain::playbook::{Playbook, PlaybookCatalog};
use vs_domain::ports::{
    AudioMasterPort, MasterReport, MasterRequest, MasterSegmentInput, ProjectRepositoryPort,
    SpeechRecord, SynthRequest, TtsEnginePort, VoiceProfileRecord, VramGovernorPort,
    VramLeaseOwner, VramStatus,
};
use vs_domain::script::EngineId;
use vs_domain::tags::{
    auto_tag_script_with_options, coalesce_for_continuous_take, parse_tagged_script, resolve_accent,
    strip_all_tags_preserve_paragraphs, AutoTagResult, ParsedTaggedScript, TaggedPhrase,
};
use vs_domain::text::strip_accents_lower;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3DoctorInfo {
    pub available: bool,
    pub offline_ready: bool,
    pub venv_python_exists: bool,
    pub venv_python_path: String,
    pub worker_script_exists: bool,
    pub worker_script_path: String,
    pub snapshot_dir: Option<String>,
    pub supports_batch: bool,
    #[serde(default)]
    pub voice_design_ready: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoxCpm2DoctorInfo {
    pub available: bool,
    pub venv_python_exists: bool,
    pub venv_python_path: String,
    pub sidecar_script_exists: bool,
    pub sidecar_script_path: String,
    pub fast_worker_active: bool,
    pub sdpa_kv_slice_patched: bool,
    pub snapshot_dir: Option<String>,
    pub offline_ready: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfmpegDoctorInfo {
    pub available: bool,
    pub rubberband: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhisperModelInfo {
    pub size: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhisperDoctorInfo {
    pub discovered_models: Vec<WhisperModelInfo>,
    pub cache_dirs_checked: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogCountInfo {
    pub count: usize,
    pub ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub studio_root: String,
    pub studio_db_path: String,
    pub vram: VramStatus,
    pub qwen3_tts: Qwen3DoctorInfo,
    pub voxcpm2: VoxCpm2DoctorInfo,
    pub ffmpeg: FfmpegDoctorInfo,
    pub faster_whisper: WhisperDoctorInfo,
    pub playbooks: CatalogCountInfo,
    pub voices: CatalogCountInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliRunOutcome {
    pub script_path: PathBuf,
    pub plan_path: PathBuf,
    pub plan: RenderPlan,
    pub master_report: Option<MasterReport>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QualityMode {
    Fast,
    Balanced,
    Studio,
    Ultra,
}

impl QualityMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" | "rapido" | "rápido" => Self::Fast,
            "balanced" | "equilibrado" => Self::Balanced,
            "studio" | "estudio" | "" => Self::Studio,
            "ultra" | "maxima" | "máxima" | "max" => Self::Ultra,
            _ => Self::Studio,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "balanced",
            Self::Balanced => "balanced",
            Self::Studio => "studio",
            Self::Ultra => "ultra",
        }
    }

    pub fn num_step(self) -> u32 {
        match self {
            // Muddy 6-step preset removed; legacy "fast" maps cleanly to 8 steps
            Self::Fast | Self::Balanced => 8,
            Self::Studio => 10,
            Self::Ultra => 14,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadySegment {
    pub index: usize,
    pub audio_url: String,
    pub duration_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationJob {
    pub job_id: String,
    pub status: JobStatus,
    pub phase: String,
    pub current_phrase: usize,
    pub total_phrases: usize,
    pub cache_hits: usize,
    pub synthesized_count: usize,
    pub prompt_cache_hits: usize,
    #[serde(default)]
    pub rolling_hits: usize,
    #[serde(default)]
    pub ready_segments: Vec<ReadySegment>,
    pub current_tag: Option<String>,
    pub percent: u8,
    pub speech: Option<SpeechRecord>,
    pub audio_url: Option<String>,
    pub captions_url: Option<String>,
    pub report: Option<MasterReport>,
    pub error: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraTrainingJob {
    pub job_id: String,
    pub voice_id: String,
    pub voice_name: String,
    pub status: JobStatus,
    pub stage: String,
    pub phase: String,
    pub percent: u8,
    pub clips_count: Option<usize>,
    pub audio_minutes: Option<f32>,
    pub current_epoch: Option<usize>,
    pub total_epochs: Option<usize>,
    pub adapter_path: Option<String>,
    pub error: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateSpeechInput {
    pub text: String,
    pub title: Option<String>,
    #[serde(default = "default_engine")]
    pub engine: String,
    pub voice_id: Option<String>,
    pub niche: Option<String>,
    pub accent: Option<String>,
    pub temperature: Option<f32>,
    pub batch_size: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub expressiveness: Option<f32>,
    #[serde(default)]
    pub stability: Option<f32>,
    #[serde(default)]
    pub similarity: Option<f32>,
    #[serde(default = "default_speed")]
    pub speed: f32,
    pub seed: Option<i64>,
    #[serde(default = "default_master_on")]
    pub master_enabled: bool,
    #[serde(default = "default_quality_mode")]
    pub quality_mode: String,
    #[serde(default)]
    pub force_regenerate: bool,
    #[serde(default = "default_keep_warm")]
    pub keep_warm: bool,
    #[serde(default = "default_continuous_take")]
    pub continuous_take: bool,
    #[serde(default)]
    pub reaction_sfx: bool,
    #[serde(default = "default_normalize_text")]
    pub normalize_text: bool,
    #[serde(default = "default_whisper_karaoke")]
    pub whisper_karaoke: bool,
    #[serde(default)]
    pub voxcpm_mode: Option<String>,
    #[serde(default)]
    pub denoise: bool,
}

impl GenerateSpeechInput {
    pub fn resolved_engine(&self) -> EngineId {
        match EngineId::resolve_alias(&self.engine) {
            Some(EngineId::Voxcpm2) => EngineId::Voxcpm2,
            _ => EngineId::Qwen3Tts,
        }
    }

    pub fn resolved_voxcpm_mode(&self) -> Option<String> {
        match self
            .voxcpm_mode
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("controllable") => Some("controllable".to_string()),
            Some("ultimate") => Some("ultimate".to_string()),
            _ => None,
        }
    }

    pub fn resolved_temperature(&self) -> f64 {
        self.temperature
            .filter(|v| v.is_finite())
            .map(|v| (v as f64).clamp(0.3, 1.3))
            .unwrap_or(0.62)
    }

    pub fn resolved_temperature_for(&self, niche: &str, voice_id: &str) -> f64 {
        if let Some(v) = self.temperature.filter(|v| v.is_finite()) {
            return (v as f64).clamp(0.3, 1.3);
        }
        if voice_id == "narrador_curiosidades_mx" || matches!(niche, "animado" | "curiosidad") {
            0.72
        } else {
            0.62
        }
    }

    pub fn resolved_batch_size(&self) -> usize {
        self.batch_size.unwrap_or(3).clamp(1, 4)
    }

    pub fn resolved_guidance_scale(&self) -> f64 {
        if let Some(gs) = self.guidance_scale.filter(|v| v.is_finite()) {
            return (gs as f64).clamp(1.3, 3.0);
        }
        if let Some(expr) = self.expressiveness.filter(|v| v.is_finite()) {
            return (1.3 + (expr.clamp(0.0, 1.0) as f64) * 1.7).clamp(1.3, 3.0);
        }
        if self.stability.is_some() || self.similarity.is_some() {
            let stab = self.stability.unwrap_or(0.50).clamp(0.0, 1.0) as f64;
            let sim = self.similarity.unwrap_or(0.75).clamp(0.0, 1.0) as f64;
            let cfg_norm = stab * 0.65 + sim * 0.35;
            return (1.4 + cfg_norm * 1.6).clamp(1.3, 3.0);
        }
        2.1
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct RerollPhraseInput {
    pub seed: Option<i64>,
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechDetailResult {
    pub speech: SpeechRecord,
    pub audio_url: String,
    pub captions_url: String,
    pub report: MasterReport,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoiceDesignInput {
    pub name: String,
    #[serde(default = "default_design_accent")]
    pub accent: String,
    #[serde(default = "default_design_gender")]
    pub gender: String,
    #[serde(default = "default_design_style")]
    pub style: String,
    #[serde(default)]
    pub description: String,
    pub sample_text: Option<String>,
    pub seed: Option<i64>,
    #[serde(default = "default_keep_warm")]
    pub keep_warm: bool,
    #[serde(default)]
    pub generate_style_pack: bool,
}

fn default_engine() -> String {
    "qwen3_tts".to_string()
}

fn default_speed() -> f32 {
    1.0
}

fn default_master_on() -> bool {
    true
}

fn default_quality_mode() -> String {
    "studio".to_string()
}

fn default_keep_warm() -> bool {
    true
}

fn default_continuous_take() -> bool {
    true
}

fn default_normalize_text() -> bool {
    true
}

fn default_whisper_karaoke() -> bool {
    true
}

fn resolve_voice_by_speaker_tag<'a>(
    voices: &'a [VoiceProfileRecord],
    default_voice: &'a VoiceProfileRecord,
    speaker_tag: Option<&str>,
) -> &'a VoiceProfileRecord {
    let Some(raw) = speaker_tag.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_voice;
    };
    let needle = vs_domain::text::strip_accents_lower(raw);
    if needle.is_empty()
        || matches!(
            needle.as_str(),
            "default" | "base" | "narrador" | "principal" | "reset"
        )
    {
        return default_voice;
    }

    // 1. Exact ID match
    if let Some(v) = voices
        .iter()
        .find(|v| vs_domain::text::strip_accents_lower(&v.id) == needle)
    {
        return v;
    }
    // 2. Exact display name match
    if let Some(v) = voices
        .iter()
        .find(|v| vs_domain::text::strip_accents_lower(&v.name) == needle)
    {
        return v;
    }
    // 3. Exact word-token match inside voice name (e.g. "David" -> "David — Narrador Misterio")
    if let Some(v) = voices.iter().find(|v| {
        let name_norm = vs_domain::text::strip_accents_lower(&v.name);
        name_norm
            .split(|c: char| !c.is_alphanumeric())
            .any(|tok| !tok.is_empty() && tok == needle)
    }) {
        return v;
    }
    // 4. Substring fallback on name or id
    if let Some(v) = voices.iter().find(|v| {
        vs_domain::text::strip_accents_lower(&v.name).contains(&needle)
            || vs_domain::text::strip_accents_lower(&v.id).contains(&needle)
    }) {
        return v;
    }
    default_voice
}

fn partition_misses_by_lora(
    miss_indices: &[usize],
    loras: &[Option<PathBuf>],
) -> Vec<(Option<PathBuf>, Vec<usize>)> {
    let mut groups: Vec<(Option<PathBuf>, Vec<usize>)> = Vec::new();
    for &idx in miss_indices {
        let lora = loras.get(idx).cloned().flatten();
        if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == lora) {
            list.push(idx);
        } else {
            groups.push((lora, vec![idx]));
        }
    }
    groups
}

fn default_design_accent() -> String {
    "es-MX".to_string()
}

fn default_design_gender() -> String {
    "male".to_string()
}

fn default_design_style() -> String {
    "commercial".to_string()
}

struct ActiveTtsGuard {
    counter: Arc<AtomicUsize>,
}

impl ActiveTtsGuard {
    fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self {
            counter: Arc::clone(counter),
        }
    }
}

impl Drop for ActiveTtsGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct StudioApp {
    pub paths: StudioPaths,
    pub playbooks: PlaybookCatalog,
    pub vram: Arc<dyn VramGovernorPort>,
    pub tts: Arc<dyn TtsEnginePort>,
    pub qwen3: Arc<dyn TtsEnginePort>,
    pub master: Arc<dyn AudioMasterPort>,
    pub repo: Arc<dyn ProjectRepositoryPort>,
    pub jobs: Arc<Mutex<HashMap<String, GenerationJob>>>,
    job_cancellers: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    pub lora_jobs: Arc<Mutex<HashMap<String, LoraTrainingJob>>>,
    lora_cancellers: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    lora_training_active: Arc<AtomicBool>,
    last_tts_activity: Arc<Mutex<Option<Instant>>>,
    active_tts_ops: Arc<AtomicUsize>,
    tts_lock: Arc<Mutex<()>>,
    ffmpeg_probe_ok: bool,
}

fn file_sha256_hex(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn generate_random_seed() -> i64 {
    let raw = Uuid::new_v4().as_u128();
    ((raw % 900_000) as i64) + 100
}

fn worker_script_has_sdpa_patch(path: &Path) -> bool {
    fs::read_to_string(path)
        .map(|src| src.contains("_patch_minicpm_sdpa") && src.contains("sdpa_kv_slice_patched"))
        .unwrap_or(false)
}

fn slugify_voice_id(raw: &str) -> String {
    let s: String = strip_accents_lower(raw)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = s.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "custom_voice".to_string()
    } else {
        trimmed
    }
}

fn default_voice_design_sample_text(accent_id: &str) -> &'static str {
    match accent_id {
        "es-MX" => "Bienvenidos a esta transmisión especial desde la Ciudad de México. Cuando cae la noche sobre el valle, cada historia cobra vida con una voz cálida, cercana y contundente.",
        "es-CO" => "Buenas noches y bienvenidos a este relato. Desde las montañas hasta la costa, cada palabra guarda un ritmo claro, amable y lleno de emoción para acompañarte.",
        "es-AR" => "Buenas noches, bienvenidos a esta historia desde Buenos Aires. A veces un solo detalle cambia el rumbo de todo, y vale la pena contarlo con calma y carácter.",
        "es-ES" => "Bienvenidos a esta crónica documental desde Madrid. Cuando observamos con atención lo que ocurre en silencio, descubrimos historias fascinantes contadas con precisión y claridad.",
        _ => "Bienvenidos a esta producción especial. Cada historia merece una voz clara, cálida y profesional que conecte desde el primer segundo con quien la escucha.",
    }
}

fn build_voice_design_prompt(input: &VoiceDesignInput, accent_id: &str) -> String {
    let accent_short = match accent_id {
        "es-MX" => "Mexican Spanish",
        "es-CO" => "Colombian Spanish",
        "es-AR" => "Argentinian Spanish",
        "es-ES" => "Castilian Spanish",
        _ => "Latin American Spanish",
    };
    let gender_en = match input.gender.trim().to_ascii_lowercase().as_str() {
        "female" | "femenina" | "mujer" => "female voice",
        "neutral" | "neutro" => "neutral voice",
        _ => "male voice",
    };
    let style_en = match input.style.trim().to_ascii_lowercase().as_str() {
        "mystery" | "misterio" | "terror" => "slow calm storytelling",
        "documentary" | "documental" | "shorts" => "clear documentary narrator",
        "energetic" | "animado" => "bright upbeat host",
        "warm_narrator" | "calido" | "cálido" => "warm audiobook narrator",
        _ => "warm clear announcer",
    };

    let custom_words: Vec<String> = input
        .description
        .replace('(', " ")
        .replace(')', " ")
        .split_whitespace()
        .take(7)
        .map(String::from)
        .collect();

    let mut parts: Vec<String> = Vec::new();
    if !custom_words.is_empty() {
        parts.push(custom_words.join(" "));
    }
    parts.push(gender_en.to_string());
    parts.push(accent_short.to_string());
    parts.push(style_en.to_string());
    parts.join(", ")
}

pub fn compute_phrase_cache_key(
    engine: EngineId,
    spoken_text: &str,
    compiled_instruct: &str,
    ref_wav_sha256: &str,
    param_a_millis: i64,
    param_b: u32,
    phrase_seed: i64,
) -> String {
    compute_phrase_cache_key_with_context(
        engine,
        spoken_text,
        compiled_instruct,
        ref_wav_sha256,
        param_a_millis,
        param_b,
        phrase_seed,
        "",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_phrase_cache_key_with_context(
    engine: EngineId,
    spoken_text: &str,
    compiled_instruct: &str,
    ref_wav_sha256: &str,
    param_a_millis: i64,
    param_b: u32,
    phrase_seed: i64,
    rolling_context_key: &str,
) -> String {
    let mut h = Sha256::new();
    let a_str = param_a_millis.to_string();
    let b_str = param_b.to_string();
    let seed_str = phrase_seed.to_string();
    for part in [
        "vs_phrase_v9",
        engine.as_str(),
        spoken_text,
        compiled_instruct,
        ref_wav_sha256,
        a_str.as_str(),
        b_str.as_str(),
        seed_str.as_str(),
        rolling_context_key,
    ] {
        h.update((part.len() as u64).to_be_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Canonical speaker-identity anchor blend weight per Qwen3-TTS style bucket.
/// Kept in lockstep with `_STYLE_ANCHOR_WEIGHTS` in `workers/qwen3_tts_worker.py`
/// and baked into `ref_cache_sig` so tuning a weight invalidates stale cached WAVs.
pub fn qwen3_anchor_weight(style_key: &str) -> f32 {
    match style_key.trim().to_ascii_lowercase().as_str() {
        "amused" => 0.25,
        "whisper" => 0.30,
        _ => 0.85,
    }
}

/// Builds the reference/style signature fed into `compute_phrase_cache_key`.
/// Includes the active `anchor_weight` (in millis) whenever a canonical anchor clip is active.
pub fn format_qwen3_ref_cache_sig(
    ref_sha: &str,
    style_key: &str,
    ref_text: &str,
    anchor_sha: &str,
) -> String {
    if anchor_sha.is_empty() {
        format!("{ref_sha}|{style_key}|{ref_text}|")
    } else {
        let w_millis = (qwen3_anchor_weight(style_key) * 1000.0).round() as u32;
        format!("{ref_sha}|{style_key}|{ref_text}|{anchor_sha}@{w_millis}")
    }
}

/// Resolves an existing LoRA adapter path (`adapter_model.safetensors` inside a dir or direct file).
pub fn resolve_voice_lora_path(raw: Option<&str>) -> Option<PathBuf> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    if p.is_dir() && p.join("adapter_model.safetensors").is_file() {
        Some(p)
    } else if p.is_file() {
        Some(p)
    } else {
        None
    }
}

/// Fast content fingerprint for a LoRA adapter directory/file (<1 ms, zero full-file RAM load).
/// Hashes `adapter_config.json` + safetensors size + first/middle/last 64 KB blocks.
pub fn qwen3_lora_cache_fingerprint(lora_path: Option<&Path>) -> String {
    let Some(raw) = lora_path else {
        return String::new();
    };
    let (sf_path, cfg_path) = if raw.is_dir() {
        (
            raw.join("adapter_model.safetensors"),
            raw.join("adapter_config.json"),
        )
    } else {
        let cfg = raw
            .parent()
            .map(|p| p.join("adapter_config.json"))
            .unwrap_or_else(|| PathBuf::from("adapter_config.json"));
        (raw.to_path_buf(), cfg)
    };
    if !sf_path.is_file() {
        return String::new();
    }
    let Ok(mut file) = fs::File::open(&sf_path) else {
        return String::new();
    };
    let Ok(meta) = file.metadata() else {
        return String::new();
    };
    let len = meta.len();
    let mut h = Sha256::new();
    h.update(b"lora_fp_v1\0");
    h.update(len.to_le_bytes());
    if cfg_path.is_file() {
        if let Ok(cfg_bytes) = fs::read(&cfg_path) {
            h.update(&cfg_bytes);
        }
    }
    h.update(b"\0");
    const CHUNK: usize = 64 * 1024;
    let mut buf = vec![0u8; CHUNK];
    let offsets = [0u64, len / 2, len.saturating_sub(CHUNK as u64)];
    for off in offsets {
        if file.seek(SeekFrom::Start(off)).is_ok() {
            if let Ok(n) = file.read(&mut buf) {
                if n > 0 {
                    h.update(&buf[..n]);
                }
            }
        }
    }
    let digest = h.finalize();
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// Extends `format_qwen3_ref_cache_sig` with the active LoRA adapter fingerprint when non-empty.
pub fn format_qwen3_ref_cache_sig_with_lora(
    ref_sha: &str,
    style_key: &str,
    ref_text: &str,
    anchor_sha: &str,
    lora_fp: &str,
) -> String {
    let base = format_qwen3_ref_cache_sig(ref_sha, style_key, ref_text, anchor_sha);
    if lora_fp.is_empty() {
        base
    } else {
        format!("{base}|lora:{lora_fp}")
    }
}

/// Resolves the canonical speaker-identity anchor clip for Qwen3-TTS styled phrases.
/// Returns `Some(canonical_default_ref)` for expressive non-default styles when a distinct
/// `default` clip exists (`whisper` uses 0.30 and `amused` uses 0.25 in the worker so
/// expressive takes keep their acting spread without drifting into another speaker).
pub fn resolve_qwen3_anchor_ref(
    style_key: &str,
    ref_audio: Option<&Path>,
    canonical_default_ref: Option<&Path>,
) -> Option<PathBuf> {
    if style_key == "default" {
        return None;
    }
    let ref_p = ref_audio?;
    let def_p = canonical_default_ref?;
    if ref_p == def_p {
        return None;
    }
    Some(def_p.to_path_buf())
}

/// For Qwen3-TTS, avoid FFmpeg `rubberband` phase-vocoder metallic artifacts on acting tags
/// (natural cadence already comes from the cloned style clip). Only apply per-phrase time-stretch
/// when the script explicitly uses `[slow]` or `[fast]`.
pub fn effective_qwen3_tempo_factor(phrase: &TaggedPhrase) -> f32 {
    if phrase.tags.iter().any(|t| t == "slow" || t == "fast") {
        phrase.tempo_factor
    } else {
        1.0
    }
}

/// Computes dynamic per-phrase `(temperature, top_p)` for Qwen3-TTS so 3rd-person
/// narration stays grounded and consistent while 1st-person dialogue and emotional peaks
/// receive naturally livelier cadence across ALL voices (0% timbre drift).
pub fn compute_phrase_sampling(
    base_temperature: f64,
    style_key: &str,
    is_dialogue: bool,
) -> (f64, f64) {
    let base = if base_temperature.is_finite() {
        base_temperature
    } else {
        0.62
    };
    let (raw_t, top_p) = match style_key {
        "whisper" => ((base - 0.02).clamp(0.45, 0.90), 0.86),
        "amused" => (
            (base + if is_dialogue { 0.14 } else { 0.10 }).clamp(0.55, 0.95),
            0.93,
        ),
        "dramatic" => (
            (base + if is_dialogue { 0.11 } else { 0.07 }).clamp(0.50, 0.92),
            0.91,
        ),
        _ if is_dialogue => ((base + 0.10).clamp(0.50, 0.92), 0.92),
        _ => ((base - 0.03).clamp(0.40, 1.05), 0.87),
    };
    let rounded_t = (raw_t * 100.0).round() / 100.0;
    (rounded_t, top_p)
}

/// Groups cache-miss phrase indices across ALL styles into balanced GPU batches sorted by
/// `(char_len, index)` to minimize left-padding waste while keeping per-item `ref_audio`,
/// `ref_text`, `style_key`, `anchor_ref_audio`, `temperature`, and `top_p` independent inside
/// each batch. Larger balanced chunks come first (e.g. 5 with `batch_size=4` -> `[3, 2]`), and
/// the batch containing the earliest script index always executes first for progressive playback.
pub fn group_indices_for_gpu_batches(
    indices: &[usize],
    char_lens: &[usize],
    batch_size: usize,
) -> Vec<Vec<usize>> {
    if indices.is_empty() {
        return Vec::new();
    }
    let chunk_cap = batch_size.max(1);
    let mut sorted = indices.to_vec();
    sorted.sort_by(|&a, &b| {
        char_lens
            .get(a)
            .copied()
            .unwrap_or(0)
            .cmp(&char_lens.get(b).copied().unwrap_or(0))
            .then_with(|| a.cmp(&b))
    });

    let num_batches = sorted.len().div_ceil(chunk_cap);
    let base = sorted.len() / num_batches;
    let rem = sorted.len() % num_batches;

    let mut batches = Vec::with_capacity(num_batches);
    let mut offset = 0usize;
    for i in 0..num_batches {
        let len = base + usize::from(i < rem);
        batches.push(sorted[offset..offset + len].to_vec());
        offset += len;
    }

    // Execute whichever batch contains the earliest phrase index first (so phrase #1
    // arrives in Batch 1 for in-order progressive playback while preserving char_len pairing).
    batches.sort_by_key(|b| b.iter().copied().min().unwrap_or(usize::MAX));
    batches
}

fn is_valid_cached_wav(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 44)
        .unwrap_or(false)
}

const PHRASE_CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;
const MAX_FINISHED_JOBS: usize = 30;

fn touch_cache_file(path: &Path) {
    if let Ok(f) = fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// Evicts oldest `.wav` entries from `cache_dir` until total size is `<= max_bytes`.
pub fn prune_phrase_cache_lru(cache_dir: &Path, max_bytes: u64) -> Result<usize, DomainError> {
    let entries = match fs::read_dir(cache_dir) {
        Ok(rd) => rd,
        Err(_) => return Ok(0),
    };

    let mut files: Vec<(PathBuf, u64, u128)> = Vec::new();
    let mut total_bytes: u64 = 0;

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("wav") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let ts = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        total_bytes = total_bytes.saturating_add(len);
        files.push((path, len, ts));
    }

    if total_bytes <= max_bytes {
        return Ok(0);
    }

    files.sort_by_key(|&(_, _, ts)| ts);
    let mut evicted = 0usize;
    for (path, len, _) in files {
        if total_bytes <= max_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            evicted += 1;
        }
    }
    Ok(evicted)
}

fn write_wav_atomic(dst: &Path, samples: &[f32], sample_rate: u32) -> Result<(), DomainError> {
    let tmp_name = format!(
        ".{}.{}.tmp",
        dst.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("phrase"),
        Uuid::new_v4().simple()
    );
    let tmp_path = dst
        .parent()
        .map(|p| p.join(&tmp_name))
        .unwrap_or_else(|| PathBuf::from(&tmp_name));
    write_wav_s16le(&tmp_path, samples, sample_rate)?;
    if fs::rename(&tmp_path, dst).is_err() {
        fs::copy(&tmp_path, dst).map_err(|e| DomainError::Io(e.to_string()))?;
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

impl StudioApp {
    pub fn bootstrap_default() -> Result<Arc<Self>, DomainError> {
        let paths = StudioPaths::discover();
        let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir)?;

        let vram_gov = Arc::new(NvidiaVramGovernor::new());
        let sidecar = Arc::new(VoxCpm2Sidecar::new(
            paths.voxcpm2_python.clone(),
            paths.voxcpm2_sidecar_script.clone(),
            paths.models_dir.clone(),
            paths.voxcpm2_snapshot_dir.clone(),
        ));
        let sidecar_for_evict = Arc::clone(&sidecar);
        vram_gov.register_evictor(Arc::new(move || sidecar_for_evict.shutdown()));

        let qwen3_sidecar = Arc::new(
            Qwen3Sidecar::new(
                paths.qwen3_python.clone(),
                paths.qwen3_worker_script.clone(),
                paths.models_dir.clone(),
                paths.qwen3_snapshot_dir.clone(),
            )
            .with_voice_design(
                paths.qwen3_voice_design_script.clone(),
                paths.qwen3_voice_design_snapshot_dir.clone(),
            )
            .with_prompt_cache_dir(paths.projects_dir.join("prompt_cache")),
        );
        let qwen3_for_evict = Arc::clone(&qwen3_sidecar);
        vram_gov.register_evictor(Arc::new(move || qwen3_for_evict.shutdown()));

        let ff = FfmpegMaster::new();
        let ff_ok = ff.ffmpeg_available();
        let master: Arc<dyn AudioMasterPort> = Arc::new(ff);

        let repo = Arc::new(SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )?);
        let _ = repo.bootstrap_voices()?;

        Ok(Arc::new(Self {
            paths,
            playbooks,
            vram: vram_gov,
            tts: sidecar,
            qwen3: qwen3_sidecar,
            master,
            repo,
            jobs: Arc::new(Mutex::new(HashMap::new())),
            job_cancellers: Arc::new(Mutex::new(HashMap::new())),
            lora_jobs: Arc::new(Mutex::new(HashMap::new())),
            lora_cancellers: Arc::new(Mutex::new(HashMap::new())),
            lora_training_active: Arc::new(AtomicBool::new(false)),
            last_tts_activity: Arc::new(Mutex::new(None)),
            active_tts_ops: Arc::new(AtomicUsize::new(0)),
            tts_lock: Arc::new(Mutex::new(())),
            ffmpeg_probe_ok: ff_ok,
        }))
    }

    pub fn with_components(
        paths: StudioPaths,
        playbooks: PlaybookCatalog,
        vram: Arc<dyn VramGovernorPort>,
        tts: Arc<dyn TtsEnginePort>,
        master: Arc<dyn AudioMasterPort>,
        repo: Arc<dyn ProjectRepositoryPort>,
    ) -> Result<Arc<Self>, DomainError> {
        let qwen3 = Arc::clone(&tts);
        Self::with_engines(paths, playbooks, vram, tts, qwen3, master, repo)
    }

    pub fn with_engines(
        paths: StudioPaths,
        playbooks: PlaybookCatalog,
        vram: Arc<dyn VramGovernorPort>,
        tts: Arc<dyn TtsEnginePort>,
        qwen3: Arc<dyn TtsEnginePort>,
        master: Arc<dyn AudioMasterPort>,
        repo: Arc<dyn ProjectRepositoryPort>,
    ) -> Result<Arc<Self>, DomainError> {
        fs::create_dir_all(&paths.projects_dir).map_err(|e| DomainError::Io(e.to_string()))?;
        let _ = repo.bootstrap_voices()?;
        Ok(Arc::new(Self {
            paths,
            playbooks,
            vram,
            tts,
            qwen3,
            master,
            repo,
            jobs: Arc::new(Mutex::new(HashMap::new())),
            job_cancellers: Arc::new(Mutex::new(HashMap::new())),
            lora_jobs: Arc::new(Mutex::new(HashMap::new())),
            lora_cancellers: Arc::new(Mutex::new(HashMap::new())),
            lora_training_active: Arc::new(AtomicBool::new(false)),
            last_tts_activity: Arc::new(Mutex::new(None)),
            active_tts_ops: Arc::new(AtomicUsize::new(0)),
            tts_lock: Arc::new(Mutex::new(())),
            ffmpeg_probe_ok: true,
        }))
    }

    pub fn touch_tts_activity(&self) {
        if let Ok(mut guard) = self.last_tts_activity.lock() {
            *guard = Some(Instant::now());
        }
    }

    pub fn evict_vram_now(&self) -> Result<usize, DomainError> {
        if let Ok(mut guard) = self.last_tts_activity.lock() {
            *guard = None;
        }
        self.vram.evict_all()
    }

    pub fn evict_if_idle(&self, max_idle: Duration) -> Result<bool, DomainError> {
        if self.active_tts_ops.load(Ordering::SeqCst) > 0 {
            return Ok(false);
        }
        let should_evict = {
            let guard = self
                .last_tts_activity
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex last_tts_activity envenenado".into()))?;
            match *guard {
                Some(ts) => ts.elapsed() >= max_idle,
                None => false,
            }
        };
        if should_evict {
            let _ = self.evict_vram_now()?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn unique_voice_id(&self, base_slug: &str) -> Result<String, DomainError> {
        let base = slugify_voice_id(base_slug);
        if self.repo.get_voice(&base)?.is_none() {
            return Ok(base);
        }
        for n in 2..=9999u32 {
            let candidate = format!("{base}_{n}");
            if self.repo.get_voice(&candidate)?.is_none() {
                return Ok(candidate);
            }
        }
        Ok(format!("{base}_{}", &Uuid::new_v4().simple().to_string()[..6]))
    }

    pub fn remove_custom_file_if_owned(&self, target: &Path) {
        let custom_dir = self.paths.data_dir.join("voices_custom");
        if let (Ok(custom_canon), Ok(target_canon)) =
            (fs::canonicalize(&custom_dir), fs::canonicalize(target))
        {
            if target_canon.starts_with(&custom_canon) && target_canon.is_file() {
                let _ = fs::remove_file(&target_canon);
            }
        }
    }

    pub fn auto_transcribe_wav_for_icl(&self, wav_path: &Path, language: &str) -> Option<String> {
        let model_dir = self.paths.preferred_faster_whisper_for_icl()?;
        match transcribe_reference_wav(&self.paths.runtime_python, &model_dir, wav_path, language) {
            Ok(txt) if !txt.trim().is_empty() => Some(txt.trim().to_string()),
            _ => None,
        }
    }

    pub fn delete_voice_safe(&self, id: &str) -> Result<Option<VoiceProfileRecord>, DomainError> {
        let deleted = match self.repo.delete_voice(id)? {
            Some(v) => v,
            None => return Ok(None),
        };
        // Only remove WAV files strictly owned under data/voices_custom/ — NEVER delete director/refs/, voices_starter/, or voices_packs/ originals!
        self.remove_custom_file_if_owned(Path::new(&deleted.ref_audio_path));
        for clip in deleted.styles.values() {
            self.remove_custom_file_if_owned(Path::new(&clip.wav_path));
        }
        for wav in deleted.reactions.values() {
            self.remove_custom_file_if_owned(Path::new(wav));
        }
        let custom_pack_dir = self.paths.data_dir.join("voices_custom").join("packs").join(id);
        let custom_dir = self.paths.data_dir.join("voices_custom");
        if let (Ok(custom_canon), Ok(pack_canon)) = (
            fs::canonicalize(&custom_dir),
            fs::canonicalize(&custom_pack_dir),
        ) {
            if pack_canon.starts_with(&custom_canon) && pack_canon.is_dir() {
                let _ = fs::remove_dir_all(&pack_canon);
            }
        }
        let custom_lora_dir = custom_dir.join("loras").join(id);
        if let (Ok(custom_canon), Ok(lora_canon)) = (
            fs::canonicalize(&custom_dir),
            fs::canonicalize(&custom_lora_dir),
        ) {
            if lora_canon.starts_with(&custom_canon) && lora_canon.is_dir() {
                let _ = fs::remove_dir_all(&lora_canon);
            }
        }
        Ok(Some(deleted))
    }

    pub fn design_voice_offline(
        &self,
        input: VoiceDesignInput,
    ) -> Result<(VoiceProfileRecord, f64), DomainError> {
        let name = input.name.trim().to_string();
        if name.is_empty() {
            return Err(DomainError::Validation(
                "El nombre de la voz es obligatorio.".into(),
            ));
        }

        let resolved_accent = resolve_accent(Some(&input.accent))
            .filter(|a| a.id != "auto")
            .or_else(|| resolve_accent(Some("es-MX")));
        let accent_id = resolved_accent.map(|a| a.id).unwrap_or("es-MX");
        let accent_instruct = resolved_accent.map(|a| a.instruct_en).unwrap_or("");

        let full_prompt = build_voice_design_prompt(&input, accent_id);
        let sample_text = input
            .sample_text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| default_voice_design_sample_text(accent_id).to_string());
        let seed = input.seed.unwrap_or_else(generate_random_seed);

        let _serial_guard = self
            .tts_lock
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de síntesis TTS envenenado".into()))?;
        let _active_guard = ActiveTtsGuard::acquire(&self.active_tts_ops);

        self.vram.acquire(VramLeaseOwner::Qwen3Sidecar)?;

        let style_specs: Vec<(&'static str, String, String, i64)> = if input.generate_style_pack {
            vec![
                ("default", sample_text.clone(), full_prompt.clone(), seed),
                (
                    "whisper",
                    "Escucha bien... nadie debe saber lo que vimos esa noche.".to_string(),
                    format!("{full_prompt}, hushed intimate whisper, soft breathy close mic"),
                    seed.wrapping_add(1),
                ),
                (
                    "dramatic",
                    "En ese instante, la puerta se abrió sola y el silencio lo cubrió todo."
                        .to_string(),
                    format!("{full_prompt}, slow tense dramatic delivery, deep gravity"),
                    seed.wrapping_add(2),
                ),
                (
                    "amused",
                    "¡Claro! Qué gran idea salir sin linterna a las tres de la mañana.".to_string(),
                    format!("{full_prompt}, warm playful amused tone, slight smile in voice"),
                    seed.wrapping_add(3),
                ),
            ]
        } else {
            vec![("default", sample_text.clone(), full_prompt.clone(), seed)]
        };

        let reqs: Vec<SynthRequest> = style_specs
            .iter()
            .map(|(style_key, txt, desc, s)| SynthRequest {
                text: txt.clone(),
                instruct: None,
                ref_audio: None,
                ref_text: None,
                anchor_ref_audio: None,
                style_key: Some((*style_key).to_string()),
                lora_adapter_path: None,
                allow_rolling: false,
                description: Some(desc.clone()),
                language: accent_id.to_string(),
                seed: Some(*s),
                guidance_scale: Some(2.0),
                num_step: Some(10),
                temperature: None,
                top_p: None,
                voxcpm_mode: None,
                denoise: false,
            })
            .collect();

        let synth_res = if input.generate_style_pack {
            self.qwen3.design_voice_pack(&reqs)
        } else {
            self.qwen3.synthesize(&reqs[0]).map(|o| vec![o])
        };

        let synth_outs = match synth_res {
            Ok(outs) => {
                if input.keep_warm {
                    self.touch_tts_activity();
                } else {
                    let _ = self.evict_vram_now();
                }
                outs
            }
            Err(err) => {
                let _ = self.evict_vram_now();
                return Err(err);
            }
        };

        let default_out = synth_outs.first().ok_or_else(|| {
            DomainError::Adapter("Qwen3 VoiceDesign devolvió audio vacío al diseñar la voz.".into())
        })?;
        let (trimmed, _) = trim_reference_samples(&default_out.samples, default_out.sample_rate);
        if trimmed.is_empty() {
            return Err(DomainError::Adapter(
                "Qwen3 VoiceDesign devolvió audio vacío al diseñar la voz.".into(),
            ));
        }

        let id = self.unique_voice_id(&name)?;
        let custom_dir = self.paths.data_dir.join("voices_custom");
        fs::create_dir_all(&custom_dir).map_err(|e| DomainError::Io(e.to_string()))?;
        let dst = custom_dir.join(format!("{id}.wav"));
        write_wav_s16le(&dst, &trimmed, default_out.sample_rate)?;

        let duration_sec = if default_out.sample_rate > 0 {
            trimmed.len() as f64 / default_out.sample_rate as f64
        } else {
            0.0
        };

        let mut styles_map = HashMap::new();
        if input.generate_style_pack && synth_outs.len() == style_specs.len() {
            let pack_dir = custom_dir.join("packs").join(&id);
            fs::create_dir_all(&pack_dir).map_err(|e| DomainError::Io(e.to_string()))?;
            for ((style_key, txt, _, _), out) in style_specs.iter().zip(synth_outs.iter()) {
                let (st_trim, _) = trim_reference_samples(&out.samples, out.sample_rate);
                if st_trim.is_empty() {
                    continue;
                }
                let st_path = pack_dir.join(format!("style_{style_key}.wav"));
                write_wav_s16le(&st_path, &st_trim, out.sample_rate)?;
                styles_map.insert(
                    (*style_key).to_string(),
                    vs_domain::ports::VoiceStyleClip {
                        wav_path: st_path.to_string_lossy().into_owned(),
                        ref_text: txt.clone(),
                    },
                );
            }
        }

        let record = VoiceProfileRecord {
            id: id.clone(),
            name,
            source: "ai_designed".to_string(),
            ref_audio_path: dst.to_string_lossy().into_owned(),
            ref_text: Some(sample_text),
            description: Some(full_prompt),
            instruct: if !accent_instruct.is_empty() {
                Some(accent_instruct.to_string())
            } else {
                None
            },
            language: accent_id.to_string(),
            seed: Some(seed),
            created_at: Utc::now().to_rfc3339(),
            styles: styles_map.clone(),
            reactions: HashMap::new(),
            lora_adapter_path: None,
        };
        self.repo.upsert_voice(&record)?;
        for (style_key, clip) in &styles_map {
            let _ = self.repo.upsert_voice_style(&id, style_key, clip);
        }
        let final_record = self.repo.get_voice(&id)?.unwrap_or(record);

        Ok((final_record, (duration_sec * 100.0).round() / 100.0))
    }

    pub fn doctor(&self) -> Result<DoctorReport, DomainError> {
        let vram = self.vram.status().unwrap_or(VramStatus {
            total_mb: 0,
            used_mb: 0,
            free_mb: 0,
            active_owner: None,
            safe_for_voxcpm2: false,
            warning: Some("nvidia-smi no disponible".into()),
            competing_apps: Vec::new(),
        });

        let py_ok = self.paths.voxcpm2_python.is_file();
        let sc_ok = self.paths.voxcpm2_sidecar_script.is_file();
        let snap_str = self
            .paths
            .voxcpm2_snapshot_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        let q3_py_ok = self.paths.qwen3_python.is_file();
        let q3_sc_ok = self.paths.qwen3_worker_script.is_file();
        let q3_snap_str = self
            .paths
            .qwen3_snapshot_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        let whisper_found = self
            .paths
            .discover_faster_whisper_models()
            .into_iter()
            .map(|(size, path)| WhisperModelInfo {
                size,
                path: path.to_string_lossy().into_owned(),
            })
            .collect();

        let pb_ids: Vec<String> = self.playbooks.ordered().into_iter().map(|p| p.id.clone()).collect();
        let voices = self.repo.list_voices()?;
        let voice_ids: Vec<String> = voices.iter().map(|v| v.id.clone()).collect();

        Ok(DoctorReport {
            studio_root: self.paths.studio_root.to_string_lossy().into_owned(),
            studio_db_path: self.paths.studio_db_path.to_string_lossy().into_owned(),
            vram,
            qwen3_tts: Qwen3DoctorInfo {
                available: self.qwen3.is_available(),
                offline_ready: q3_py_ok && q3_sc_ok && q3_snap_str.is_some(),
                venv_python_exists: q3_py_ok,
                venv_python_path: self.paths.qwen3_python.to_string_lossy().into_owned(),
                worker_script_exists: q3_sc_ok,
                worker_script_path: self
                    .paths
                    .qwen3_worker_script
                    .to_string_lossy()
                    .into_owned(),
                snapshot_dir: q3_snap_str,
                supports_batch: self.qwen3.supports_batch(),
                voice_design_ready: q3_py_ok
                    && self.paths.qwen3_voice_design_script.is_file()
                    && self.paths.qwen3_voice_design_snapshot_dir.is_some(),
            },
            voxcpm2: VoxCpm2DoctorInfo {
                available: self.tts.is_available(),
                venv_python_exists: py_ok,
                venv_python_path: self.paths.voxcpm2_python.to_string_lossy().into_owned(),
                sidecar_script_exists: sc_ok,
                sidecar_script_path: self
                    .paths
                    .voxcpm2_sidecar_script
                    .to_string_lossy()
                    .into_owned(),
                fast_worker_active: self.paths.voxcpm2_fast_worker_active,
                sdpa_kv_slice_patched: self.tts.sdpa_kv_slice_patched()
                    || (self.paths.voxcpm2_fast_worker_active
                        && worker_script_has_sdpa_patch(&self.paths.voxcpm2_sidecar_script)),
                offline_ready: py_ok && sc_ok && snap_str.is_some(),
                snapshot_dir: snap_str,
            },
            ffmpeg: FfmpegDoctorInfo {
                available: self.ffmpeg_probe_ok,
                rubberband: self.master.has_rubberband(),
            },
            faster_whisper: WhisperDoctorInfo {
                discovered_models: whisper_found,
                cache_dirs_checked: self
                    .paths
                    .whisper_cache_dirs
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect(),
            },
            playbooks: CatalogCountInfo {
                count: pb_ids.len(),
                ids: pb_ids,
            },
            voices: CatalogCountInfo {
                count: voice_ids.len(),
                ids: voice_ids,
            },
        })
    }

    pub fn voices_lookup(&self) -> Result<HashMap<String, VoiceLookupEntry>, DomainError> {
        let records = self.repo.list_voices()?;
        let mut map = HashMap::with_capacity(records.len());
        for rec in records {
            let p = PathBuf::from(&rec.ref_audio_path);
            let sha = file_sha256_hex(&p);
            map.insert(
                rec.id.clone(),
                VoiceLookupEntry {
                    id: rec.id,
                    ref_audio: Some(rec.ref_audio_path),
                    ref_text: rec.ref_text,
                    ref_sha256: sha,
                    instruct: rec.instruct,
                    language: Some(rec.language),
                    seed: rec.seed,
                },
            );
        }
        Ok(map)
    }

    pub fn pick_default_voice_for_niche(
        &self,
        niche: &str,
        requested_voice: Option<&str>,
    ) -> Result<Option<String>, DomainError> {
        if let Some(req) = requested_voice.map(str::trim).filter(|s| !s.is_empty()) {
            if self.repo.get_voice(req)?.is_some() {
                return Ok(Some(req.to_string()));
            }
        }
        // Prefer flagship Multi-Style Mexican narrator pack (David) first when present!
        if self.repo.get_voice("narrador_david_mx")?.is_some() {
            return Ok(Some("narrador_david_mx".to_string()));
        }
        // Fallback to authentic Mexican Spanish narrator (Jorge)
        if self.repo.get_voice("locutor_mx_jorge")?.is_some() {
            return Ok(Some("locutor_mx_jorge".to_string()));
        }
        let preferred = match niche {
            "terror" => "terror",
            "animado" => "animado",
            _ => "curiosidad",
        };
        if self.repo.get_voice(preferred)?.is_some() {
            return Ok(Some(preferred.to_string()));
        }
        let all = self.repo.list_voices()?;
        Ok(all.first().map(|v| v.id.clone()))
    }

    pub fn build_aligner(&self, accurate_timestamps: bool) -> WhisperAligner {
        if accurate_timestamps {
            let discovered = self.paths.discover_faster_whisper_models();
            if let Some((_, snap)) = discovered.first() {
                if self.paths.runtime_python.is_file() {
                    return WhisperAligner::with_faster_whisper(
                        self.paths.runtime_python.clone(),
                        snap.clone(),
                        Some(Arc::clone(&self.vram)),
                    );
                }
            }
        }
        WhisperAligner::proportional()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_cli_pipeline(
        &self,
        raw_text: &str,
        title: Option<&str>,
        niche: Option<&str>,
        voice_arg: Option<&str>,
        out_dir: &Path,
        skip_render: bool,
        fit_wpm: bool,
        seed: Option<i64>,
        whisper_align: bool,
    ) -> Result<CliRunOutcome, DomainError> {
        fs::create_dir_all(out_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        let mut script = direct_script_heuristic(
            raw_text,
            title,
            niche,
            Some(EngineId::Voxcpm2),
            None,
            &self.playbooks,
        )?;
        let chosen_voice = self.pick_default_voice_for_niche(&script.niche, voice_arg)?;
        script.voice.profile_id = chosen_voice;
        script.voice.seed = seed;

        let pb = self
            .playbooks
            .resolve(&script.niche)
            .ok_or_else(|| DomainError::UnknownNiche(script.niche.clone()))?;
        let lookup = self.voices_lookup()?;
        let plan = compile_render_plan(&script, pb, Some(EngineId::Voxcpm2), &lookup);

        let script_path = out_dir.join("voice_script.json");
        let plan_path = out_dir.join("render_plan.json");
        fs::write(
            &script_path,
            format!(
                "{}\n",
                serde_json::to_string_pretty(&script)
                    .map_err(|e| DomainError::Adapter(e.to_string()))?
            ),
        )
        .map_err(|e| DomainError::Io(e.to_string()))?;
        fs::write(
            &plan_path,
            format!(
                "{}\n",
                serde_json::to_string_pretty(&plan)
                    .map_err(|e| DomainError::Adapter(e.to_string()))?
            ),
        )
        .map_err(|e| DomainError::Io(e.to_string()))?;

        if skip_render {
            return Ok(CliRunOutcome {
                script_path,
                plan_path,
                plan,
                master_report: None,
            });
        }

        let seg_dir = out_dir.join("segments");
        fs::create_dir_all(&seg_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        self.vram.acquire(VramLeaseOwner::VoxCpm2Sidecar)?;
        let mut master_inputs = Vec::with_capacity(plan.calls.len());

        for call in &plan.calls {
            let wav_path = seg_dir.join(format!("seg_{:03}.wav", call.index));
            let meta_path = seg_dir.join(format!("seg_{:03}.json", call.index));

            let mut cache_hit = false;
            if wav_path.is_file() && meta_path.is_file() {
                if let Ok(raw_meta) = fs::read_to_string(&meta_path) {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_meta) {
                        if val.get("cache_key").and_then(|v| v.as_str()) == Some(&call.cache_key) {
                            cache_hit = true;
                        }
                    }
                }
            }

            if !cache_hit {
                let voice_desc = if let Some(vid) = &call.effective_voice.profile_id {
                    self.repo.get_voice(vid)?.and_then(|v| v.description)
                } else {
                    None
                };
                let out = self.tts.synthesize(&SynthRequest {
                    text: call.compiled_text.clone(),
                    instruct: call.instruct.clone(),
                    ref_audio: call.effective_voice.ref_audio.as_ref().map(PathBuf::from),
                    ref_text: call.effective_voice.ref_text.clone(),
                    anchor_ref_audio: None,
                    style_key: None,
                    lora_adapter_path: None,
                    allow_rolling: false,
                    description: voice_desc,
                    language: call.effective_voice.language.clone(),
                    seed: call.effective_voice.seed,
                    guidance_scale: Some(2.0),
                    num_step: Some(10),
                    temperature: None,
                    top_p: None,
                    voxcpm_mode: None,
                    denoise: false,
                })?;
                write_wav_s16le(&wav_path, &out.samples, out.sample_rate)?;
                let meta_doc = serde_json::json!({
                    "index": call.index,
                    "cache_key": call.cache_key,
                    "compiled_text": call.compiled_text,
                    "instruct": call.instruct,
                    "duration_sec": out.duration_sec,
                    "sample_rate": out.sample_rate,
                });
                fs::write(
                    &meta_path,
                    format!("{}\n", serde_json::to_string_pretty(&meta_doc).unwrap()),
                )
                .map_err(|e| DomainError::Io(e.to_string()))?;
            }

            master_inputs.push(MasterSegmentInput {
                id: call.index,
                wav_path,
                text: call.text_plain.clone(),
                pause_after_ms: call.pause_after_ms,
                emotion: call.meta.emotion,
                pace: call.meta.pace,
                whisper: call.meta.whisper,
                emphasis_words: call.meta.emphasis_words.clone(),
                speaker: call.meta.speaker.clone(),
                voice_id: call.meta.voice_id.clone(),
                gain_db: if call.meta.whisper { -3.0 } else { 0.0 },
                fade_ms: 12,
                tempo_factor: 1.0,
                intimate_eq: call.meta.whisper,
                pre_reaction_wav: None,
                has_explicit_pause: false,
                dialogue_eq: false,
            });
        }

        // Deterministically evict VoxCPM2 from VRAM before alignment & mastering!
        let _ = self.vram.evict_all()?;

        let aligner = self.build_aligner(whisper_align);
        let report = self.master.master(
            &MasterRequest {
                title: plan.title.clone(),
                language: plan.language.clone(),
                segments: master_inputs,
                out_dir: out_dir.to_path_buf(),
                target_wpm: plan.target_wpm,
                target_lufs: plan.loudness_lufs,
                target_true_peak_db: plan.true_peak_db,
                fit_wpm,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )?;

        Ok(CliRunOutcome {
            script_path,
            plan_path,
            plan,
            master_report: Some(report),
        })
    }

    fn resolve_playbook_for_text(
        &self,
        raw_text: &str,
        requested_niche: Option<&str>,
    ) -> Result<&Playbook, DomainError> {
        let niche_id = match requested_niche
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        {
            Some(req) => self
                .playbooks
                .resolve(req)
                .ok_or_else(|| DomainError::UnknownNiche(req.to_string()))?
                .id
                .clone(),
            None => {
                let clean = strip_all_tags_preserve_paragraphs(raw_text);
                if clean.is_empty() {
                    return Err(DomainError::EmptyScript);
                }
                classify_niche_heuristic(&clean, None, &self.playbooks)?.playbook_id
            }
        };
        self.playbooks
            .books
            .get(&niche_id)
            .ok_or_else(|| DomainError::UnknownNiche(niche_id))
    }

    pub fn auto_tag(
        &self,
        raw_text: &str,
        niche: Option<&str>,
    ) -> Result<AutoTagResult, DomainError> {
        self.auto_tag_with_options(raw_text, niche, true, 0)
    }

    pub fn auto_tag_with_options(
        &self,
        raw_text: &str,
        niche: Option<&str>,
        polish: bool,
        pass_variant: u8,
    ) -> Result<AutoTagResult, DomainError> {
        auto_tag_script_with_options(raw_text, niche, &self.playbooks, polish, pass_variant)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn preview_parse_speech(
        &self,
        raw_text: &str,
        niche: Option<&str>,
        voice_id: Option<&str>,
        accent: Option<&str>,
        engine: Option<&str>,
        continuous_take: Option<bool>,
        reaction_sfx: Option<bool>,
    ) -> Result<ParsedTaggedScript, DomainError> {
        let pb = self.resolve_playbook_for_text(raw_text, niche)?;
        let voice_instruct = if let Some(vid) = voice_id.map(str::trim).filter(|s| !s.is_empty()) {
            self.repo.get_voice(vid)?.and_then(|v| v.instruct)
        } else {
            None
        };
        let mut parsed = parse_tagged_script(raw_text, pb, voice_instruct.as_deref(), accent)?;
        let resolved_engine = engine
            .and_then(EngineId::resolve_alias)
            .unwrap_or(EngineId::Qwen3Tts);
        let use_continuous =
            resolved_engine == EngineId::Qwen3Tts && continuous_take.unwrap_or(true);
        if use_continuous {
            parsed.phrases =
                coalesce_for_continuous_take(parsed.phrases, 480, reaction_sfx.unwrap_or(false));
            let total_pause_ms: u64 = parsed.phrases.iter().map(|p| p.pause_after_ms as u64).sum();
            let mid_wpm = ((pb.target_wpm[0] + pb.target_wpm[1]) * 0.5).max(110.0);
            let speech_est = (parsed.total_words as f32 / mid_wpm) * 60.0;
            parsed.estimated_duration_sec =
                ((speech_est + (total_pause_ms as f32 / 1000.0)) * 10.0).round() / 10.0;
        }
        Ok(parsed)
    }

    pub fn get_job(&self, job_id: &str) -> Option<GenerationJob> {
        self.jobs.lock().ok()?.get(job_id).cloned()
    }

    pub fn list_jobs(&self) -> Vec<GenerationJob> {
        let Ok(guard) = self.jobs.lock() else {
            return Vec::new();
        };
        let mut list: Vec<GenerationJob> = guard.values().cloned().collect();
        list.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        list.truncate(20);
        list
    }

    pub fn cancel_job(&self, job_id: &str) -> Option<GenerationJob> {
        if let Ok(guard) = self.job_cancellers.lock() {
            if let Some(flag) = guard.get(job_id) {
                flag.store(true, Ordering::SeqCst);
            }
        }
        if let Ok(mut jobs) = self.jobs.lock() {
            if let Some(job) = jobs.get_mut(job_id) {
                match job.status {
                    JobStatus::Queued => {
                        job.status = JobStatus::Cancelled;
                        job.phase = "Cancelado por el usuario".to_string();
                    }
                    JobStatus::Running => {
                        job.phase = "Cancelando tras frase actual...".to_string();
                    }
                    _ => {}
                }
                return Some(job.clone());
            }
        }
        None
    }

    fn update_job<F>(&self, job_id: &str, updater: F)
    where
        F: FnOnce(&mut GenerationJob),
    {
        let mut is_terminal = false;
        if let Ok(mut guard) = self.jobs.lock() {
            if let Some(job) = guard.get_mut(job_id) {
                updater(job);
                is_terminal = matches!(
                    job.status,
                    JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
                );
            }
        }
        if is_terminal {
            self.prune_finished_jobs(MAX_FINISHED_JOBS);
        }
    }

    /// Prunes completed/failed/cancelled jobs in memory so at most `max_finished` are retained,
    /// keeping all active (`Queued` / `Running`) jobs untouched.
    pub fn prune_finished_jobs(&self, max_finished: usize) {
        let to_remove: Vec<String> = {
            let Ok(mut jobs) = self.jobs.lock() else {
                return;
            };
            let mut finished: Vec<(String, String)> = jobs
                .values()
                .filter(|j| {
                    matches!(
                        j.status,
                        JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
                    )
                })
                .map(|j| (j.job_id.clone(), j.created_at.clone()))
                .collect();
            if finished.len() <= max_finished {
                return;
            }
            finished.sort_by(|a, b| b.1.cmp(&a.1));
            let excess: Vec<String> = finished
                .into_iter()
                .skip(max_finished)
                .map(|(id, _)| id)
                .collect();
            for id in &excess {
                jobs.remove(id);
            }
            excess
        };
        if !to_remove.is_empty() {
            if let Ok(mut cancellers) = self.job_cancellers.lock() {
                for id in &to_remove {
                    cancellers.remove(id);
                }
            }
        }
    }

    pub fn start_speech_generation_job(
        self: &Arc<Self>,
        input: GenerateSpeechInput,
    ) -> Result<GenerationJob, DomainError> {
        if self.lora_training_active.load(Ordering::SeqCst) {
            return Err(DomainError::Validation(
                "Hay un entrenamiento LoRA en curso. Esperá a que termine o cancelalo antes de generar audio.".into(),
            ));
        }
        let pb = self.resolve_playbook_for_text(&input.text, input.niche.as_deref())?;
        let voice_id = self
            .pick_default_voice_for_niche(&pb.id, input.voice_id.as_deref())?
            .ok_or_else(|| {
                DomainError::Validation("No hay voces de referencia disponibles en el Vault.".into())
            })?;
        let voice = self.repo.get_voice(&voice_id)?.ok_or_else(|| {
            DomainError::Validation(format!("Voz '{voice_id}' no encontrada en el Vault."))
        })?;

        let accent_id = resolve_accent(input.accent.as_deref())
            .map(|a| a.id)
            .unwrap_or("auto");

        let mut parsed = parse_tagged_script(
            &input.text,
            pb,
            voice.instruct.as_deref(),
            Some(accent_id),
        )?;
        if input.resolved_engine() == EngineId::Qwen3Tts && input.continuous_take {
            parsed.phrases =
                coalesce_for_continuous_take(parsed.phrases, 480, input.reaction_sfx);
            let total_pause_ms: u64 = parsed.phrases.iter().map(|p| p.pause_after_ms as u64).sum();
            let mid_wpm = ((pb.target_wpm[0] + pb.target_wpm[1]) * 0.5).max(110.0);
            let speech_est = (parsed.total_words as f32 / mid_wpm) * 60.0;
            parsed.estimated_duration_sec =
                ((speech_est + (total_pause_ms as f32 / 1000.0)) * 10.0).round() / 10.0;
        }
        let total = parsed.phrases.len();

        let job_id = Uuid::new_v4().to_string();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let initial_job = GenerationJob {
            job_id: job_id.clone(),
            status: JobStatus::Queued,
            phase: "Preparando locución expresiva...".to_string(),
            current_phrase: 0,
            total_phrases: total,
            cache_hits: 0,
            synthesized_count: 0,
            prompt_cache_hits: 0,
            rolling_hits: 0,
            ready_segments: Vec::new(),
            current_tag: None,
            percent: 2,
            speech: None,
            audio_url: None,
            captions_url: None,
            report: None,
            error: None,
            created_at: Utc::now().to_rfc3339(),
        };

        {
            let mut guard = self
                .jobs
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex de jobs envenenado".into()))?;
            guard.insert(job_id.clone(), initial_job.clone());
        }
        {
            let mut cguard = self
                .job_cancellers
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex de cancellers envenenado".into()))?;
            cguard.insert(job_id.clone(), Arc::clone(&cancel_flag));
        }

        let app_clone = Arc::clone(self);
        let job_id_clone = job_id.clone();
        let pb_cloned = pb.clone();
        let accent_owned = accent_id.to_string();
        tokio::task::spawn_blocking(move || {
            if let Err(err) = app_clone.execute_speech_job(
                &job_id_clone,
                input,
                pb_cloned,
                voice,
                parsed,
                accent_owned,
                cancel_flag,
            ) {
                let _ = app_clone.evict_vram_now();
                app_clone.update_job(&job_id_clone, |j| {
                    j.status = JobStatus::Failed;
                    j.phase = "Error en generación".to_string();
                    j.error = Some(err.to_string());
                });
            }
        });

        Ok(initial_job)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_speech_job(
        &self,
        job_id: &str,
        input: GenerateSpeechInput,
        pb: Playbook,
        voice: VoiceProfileRecord,
        parsed: ParsedTaggedScript,
        accent_id: String,
        cancel_flag: Arc<AtomicBool>,
    ) -> Result<(), DomainError> {
        if cancel_flag.load(Ordering::SeqCst) {
            self.update_job(job_id, |j| {
                j.status = JobStatus::Cancelled;
                j.phase = "Cancelado por el usuario".to_string();
            });
            return Ok(());
        }

        let _serial_guard = self
            .tts_lock
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de síntesis TTS envenenado".into()))?;
        let _active_guard = ActiveTtsGuard::acquire(&self.active_tts_ops);

        if cancel_flag.load(Ordering::SeqCst) {
            self.update_job(job_id, |j| {
                j.status = JobStatus::Cancelled;
                j.phase = "Cancelado por el usuario".to_string();
            });
            return Ok(());
        }

        let total = parsed.phrases.len();
        let engine = input.resolved_engine();
        let temperature = input.resolved_temperature_for(&pb.id, &voice.id);
        let batch_size = input.resolved_batch_size();
        let guidance_scale = input.resolved_guidance_scale();
        let cfg_unit = (((guidance_scale - 1.3) / 1.7).clamp(0.0, 1.0)) as f32;
        let stability = input.stability.unwrap_or(cfg_unit).clamp(0.0, 1.0);
        let similarity = input.similarity.unwrap_or(cfg_unit).clamp(0.0, 1.0);
        let speed = input.speed.clamp(0.75, 1.25);

        let quality = QualityMode::parse(&input.quality_mode);
        let num_step = quality.num_step();
        let guidance_scale_millis = (guidance_scale * 1000.0).round() as i64;

        let seed = match input.seed {
            Some(explicit) => explicit,
            None if input.force_regenerate => generate_random_seed(),
            None => voice.seed.unwrap_or(42),
        };

        let speech_id = Uuid::new_v4().to_string();
        let speech_dir = self.paths.projects_dir.join("speeches").join(&speech_id);
        let seg_dir = speech_dir.join("segments");
        fs::create_dir_all(&seg_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        let phrase_cache_dir = self.paths.projects_dir.join("phrase_cache");
        fs::create_dir_all(&phrase_cache_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        let all_voices = self.repo.list_voices()?;

        struct ResolvedPhraseClip {
            voice_id: String,
            language: String,
            description: Option<String>,
            lora_adapter_path: Option<PathBuf>,
            style_key: String,
            ref_audio: Option<PathBuf>,
            ref_text: Option<String>,
            anchor_ref_audio: Option<PathBuf>,
            ref_cache_sig: String,
            reaction_key: Option<String>,
            pre_reaction_wav: Option<PathBuf>,
            effective_gain_db: f32,
            effective_intimate_eq: bool,
            phrase_temp: f64,
            phrase_top_p: f64,
            phrase_temp_millis: i64,
        }

        let mut sha_memo: HashMap<PathBuf, String> = HashMap::new();
        let mut resolve_sha = |p: &Path| -> String {
            if let Some(existing) = sha_memo.get(p) {
                return existing.clone();
            }
            let digest = file_sha256_hex(p).unwrap_or_default();
            sha_memo.insert(p.to_path_buf(), digest.clone());
            digest
        };

        let mut resolved_clips: Vec<ResolvedPhraseClip> = Vec::with_capacity(total);
        for phrase in &parsed.phrases {
            let p_voice = resolve_voice_by_speaker_tag(
                &all_voices,
                &voice,
                phrase.speaker.as_deref(),
            );
            let p_base_ref = if p_voice.ref_audio_path.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(&p_voice.ref_audio_path))
            };
            let p_canonical_default: Option<PathBuf> = p_voice
                .styles
                .get("default")
                .filter(|c| !c.wav_path.trim().is_empty())
                .map(|c| PathBuf::from(&c.wav_path))
                .or_else(|| p_base_ref.clone());
            let p_has_real_whisper = p_voice
                .styles
                .get("whisper")
                .is_some_and(|c| !c.wav_path.trim().is_empty());
            let p_lora_path = if engine == EngineId::Qwen3Tts {
                resolve_voice_lora_path(p_voice.lora_adapter_path.as_deref())
            } else {
                None
            };
            let p_lora_fp = qwen3_lora_cache_fingerprint(p_lora_path.as_deref());

            let bucket = phrase.style_bucket();
            let (style_key, ref_audio, ref_text) = if let Some(clip) = p_voice
                .styles
                .get(bucket)
                .filter(|c| !c.wav_path.trim().is_empty())
            {
                let rt = if clip.ref_text.trim().is_empty() {
                    None
                } else {
                    Some(clip.ref_text.clone())
                };
                (bucket.to_string(), Some(PathBuf::from(&clip.wav_path)), rt)
            } else if let Some(clip) = p_voice
                .styles
                .get("default")
                .filter(|c| !c.wav_path.trim().is_empty())
            {
                let rt = if clip.ref_text.trim().is_empty() {
                    p_voice.ref_text.clone()
                } else {
                    Some(clip.ref_text.clone())
                };
                (
                    "default".to_string(),
                    Some(PathBuf::from(&clip.wav_path)),
                    rt,
                )
            } else {
                (
                    "default".to_string(),
                    p_base_ref.clone(),
                    p_voice.ref_text.clone(),
                )
            };

            let anchor_ref_audio = if engine == EngineId::Qwen3Tts {
                resolve_qwen3_anchor_ref(
                    &style_key,
                    ref_audio.as_deref(),
                    p_canonical_default.as_deref(),
                )
            } else {
                None
            };

            let ref_sha = ref_audio
                .as_deref()
                .map(&mut resolve_sha)
                .unwrap_or_default();
            let anchor_sha = anchor_ref_audio
                .as_deref()
                .map(&mut resolve_sha)
                .unwrap_or_default();
            let ref_cache_sig = format_qwen3_ref_cache_sig_with_lora(
                &ref_sha,
                &style_key,
                ref_text.as_deref().unwrap_or(""),
                &anchor_sha,
                &p_lora_fp,
            );

            // Smart intimate_eq: when using a real human whisper style clip, let the natural cloned
            // whisper shine with gentle -1.2 dB attenuation instead of synthetic close-mic EQ!
            let (effective_gain_db, effective_intimate_eq) =
                if (bucket == "whisper" || phrase.whisper) && p_has_real_whisper {
                    (-1.2f32, false)
                } else {
                    (phrase.gain_db, phrase.intimate_eq)
                };

            let (reaction_key, pre_reaction_wav) = if input.reaction_sfx {
                match phrase.reaction_sound() {
                    Some(rk) => match p_voice.reactions.get(rk).filter(|s| !s.trim().is_empty()) {
                        Some(wav) => (Some(rk.to_string()), Some(PathBuf::from(wav))),
                        None => (None, None),
                    },
                    None => (None, None),
                }
            } else {
                (None, None)
            };

            let p_base_temp = if input.temperature.is_some() {
                temperature
            } else if p_voice.id == "narrador_curiosidades_mx"
                || matches!(pb.id.as_str(), "animado" | "curiosidad")
            {
                0.72
            } else {
                0.62
            };
            let (phrase_temp, phrase_top_p) = if engine == EngineId::Qwen3Tts {
                compute_phrase_sampling(p_base_temp, &style_key, phrase.is_dialogue)
            } else {
                (temperature, 0.88)
            };
            let phrase_temp_millis = (phrase_temp * 1000.0).round() as i64;

            resolved_clips.push(ResolvedPhraseClip {
                voice_id: p_voice.id.clone(),
                language: p_voice.language.clone(),
                description: p_voice.description.clone(),
                lora_adapter_path: p_lora_path,
                style_key,
                ref_audio,
                ref_text,
                anchor_ref_audio,
                ref_cache_sig,
                reaction_key,
                pre_reaction_wav,
                effective_gain_db,
                effective_intimate_eq,
                phrase_temp,
                phrase_top_p,
                phrase_temp_millis,
            });
        }

        let use_continuous = engine == EngineId::Qwen3Tts && input.continuous_take;
        let voxcpm_mode = if engine == EngineId::Voxcpm2 {
            input.resolved_voxcpm_mode()
        } else {
            None
        };
        let voxcpm_denoise = engine == EngineId::Voxcpm2 && input.denoise;
        let voxcpm_cache_ctx = if engine == EngineId::Voxcpm2
            && (voxcpm_mode.is_some() || voxcpm_denoise)
        {
            format!(
                "m={}|d={}",
                voxcpm_mode.as_deref().unwrap_or("auto"),
                if voxcpm_denoise { 1 } else { 0 }
            )
        } else {
            String::new()
        };

        // Pre-compute normalized spoken text for TTS only (keeps original readable text for SRT/VTT captions).
        let tts_texts: Vec<String> = parsed
            .phrases
            .iter()
            .map(|p| {
                if input.normalize_text {
                    vs_domain::text_norm::normalize_spanish_for_tts(&p.spoken_text)
                } else {
                    p.spoken_text.clone()
                }
            })
            .collect();

        // Pre-scan incremental phrase disk cache BEFORE acquiring VRAM or launching any engine!
        // In continuous mode, chain `prev_cache_key` into the cache key for consecutive same-style
        // takes (up to anti-drift depth 3) so Rolling Context outputs stay 100% deterministic!
        let mut plan_entries: Vec<(PathBuf, bool, bool)> = Vec::with_capacity(total);
        let mut cache_hits = 0usize;
        for ((phrase, tts_text), clip) in parsed
            .phrases
            .iter()
            .zip(tts_texts.iter())
            .zip(resolved_clips.iter())
        {
            // Keep every continuous take anchored directly to the pristine studio master
            // `ref_code` + `ref_spk_embedding` (no recursive talker_codes blurring/drift).
            let allow_rolling_here = false;
            let rolling_ctx = if engine == EngineId::Voxcpm2 {
                voxcpm_cache_ctx.as_str()
            } else {
                ""
            };
            let (inst_for_key, param_a, param_b) = match engine {
                EngineId::Qwen3Tts => ("", clip.phrase_temp_millis, 24_000u32),
                _ => (
                    if voxcpm_mode.as_deref() == Some("ultimate") {
                        ""
                    } else {
                        phrase.compiled_instruct.as_str()
                    },
                    guidance_scale_millis,
                    num_step,
                ),
            };
            let key = compute_phrase_cache_key_with_context(
                engine,
                tts_text,
                inst_for_key,
                &clip.ref_cache_sig,
                param_a,
                param_b,
                seed,
                rolling_ctx,
            );
            let cached_wav = phrase_cache_dir.join(format!("{key}.wav"));
            let is_hit = !input.force_regenerate && is_valid_cached_wav(&cached_wav);
            if is_hit {
                cache_hits += 1;
            }
            plan_entries.push((cached_wav, is_hit, allow_rolling_here));
        }
        let misses_total = total.saturating_sub(cache_hits);

        let engine_label = match engine {
            EngineId::Qwen3Tts => "Qwen3-TTS 1.7B",
            _ => "VoxCPM2 48kHz",
        };

        self.update_job(job_id, |j| {
            j.status = JobStatus::Running;
            j.cache_hits = cache_hits;
            j.synthesized_count = 0;
            j.phase = if misses_total == 0 {
                format!("Reutilizando {cache_hits}/{total} frases desde caché (0 VRAM)...")
            } else if cache_hits > 0 {
                format!(
                    "Preparando {engine_label} ({cache_hits} en caché · {misses_total} nuevas)..."
                )
            } else if engine == EngineId::Qwen3Tts && self.paths.qwen3_snapshot_dir.is_none() {
                "Primera vez: descargando Qwen3-TTS 1.7B (~3.5 GB) y cargando en GPU...".into()
            } else {
                format!("Cargando {engine_label} en GPU...")
            };
            j.percent = if misses_total == 0 { 65 } else { 6 };
        });

        let mut master_inputs = Vec::with_capacity(total);
        let mut was_cancelled = false;
        let mut wrote_new_cache = false;

        if misses_total == 0 {
            // ZERO-GPU FAST PATH: 100% cache hit -> skip vram.acquire() completely!
            for ((phrase, clip), (cached_wav, _, _)) in parsed
                .phrases
                .iter()
                .zip(resolved_clips.iter())
                .zip(plan_entries.iter())
            {
                if cancel_flag.load(Ordering::SeqCst) {
                    was_cancelled = true;
                    break;
                }
                touch_cache_file(cached_wav);
                let wav_path = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
                fs::copy(cached_wav, &wav_path).map_err(|e| DomainError::Io(e.to_string()))?;
                master_inputs.push(MasterSegmentInput {
                    id: phrase.index,
                    wav_path,
                    text: phrase.spoken_text.clone(),
                    pause_after_ms: phrase.pause_after_ms,
                    emotion: phrase.emotion,
                    pace: phrase.pace,
                    whisper: phrase.whisper,
                    emphasis_words: phrase.emphasis_words.clone(),
                    speaker: phrase.speaker.clone(),
                    voice_id: Some(clip.voice_id.clone()),
                    gain_db: clip.effective_gain_db,
                    fade_ms: 12,
                    tempo_factor: if engine == EngineId::Qwen3Tts {
                        effective_qwen3_tempo_factor(phrase)
                    } else {
                        phrase.tempo_factor
                    },
                    intimate_eq: clip.effective_intimate_eq,
                    pre_reaction_wav: clip.pre_reaction_wav.clone(),
                    has_explicit_pause: phrase.has_explicit_pause,
                    dialogue_eq: phrase.is_dialogue && !clip.effective_intimate_eq,
                });
            }
            if !was_cancelled {
                self.update_job(job_id, |j| {
                    j.current_phrase = total;
                    j.percent = 80;
                });
            }
        } else if engine == EngineId::Qwen3Tts {
            // Acquire Qwen3 lease -> automatically evicts VoxCPM2 if currently loaded in VRAM!
            self.vram.acquire(VramLeaseOwner::Qwen3Sidecar)?;

            let prompt_hits_before = self.qwen3.prompt_cache_hits();
            let miss_indices: Vec<usize> = plan_entries
                .iter()
                .enumerate()
                .filter_map(|(i, (_, is_hit, _))| if !*is_hit { Some(i) } else { None })
                .collect();
            let char_lens: Vec<usize> = parsed
                .phrases
                .iter()
                .map(|p| p.spoken_text.chars().count())
                .collect();
            // Partition misses by LoRA adapter (first-seen order keeps phrase #0 first),
            // then run cross-style length-sorted balanced batching inside each LoRA group
            // because Qwen3's batch IPC applies one LoRA adapter per batch.
            let phrase_loras: Vec<Option<PathBuf>> = resolved_clips
                .iter()
                .map(|c| c.lora_adapter_path.clone())
                .collect();
            let lora_groups = partition_misses_by_lora(&miss_indices, &phrase_loras);
            let mut gpu_batches: Vec<Vec<usize>> = Vec::new();
            for (_, group_indices) in lora_groups {
                gpu_batches.extend(group_indices_for_gpu_batches(
                    &group_indices,
                    &char_lens,
                    batch_size,
                ));
            }
            let total_batches = gpu_batches.len();
            let mut synth_done = 0usize;

            let synth_res: Result<bool, DomainError> = (|| {
                // Copy all cache hits immediately and publish them for progressive playback
                let mut hit_ready = Vec::new();
                for (phrase, (cached_wav, is_hit, _)) in
                    parsed.phrases.iter().zip(plan_entries.iter())
                {
                    if *is_hit {
                        touch_cache_file(cached_wav);
                        let wav_path = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
                        fs::copy(cached_wav, &wav_path)
                            .map_err(|e| DomainError::Io(e.to_string()))?;
                        let dur = vs_domain::audio_prep::wav_duration_seconds(&wav_path).unwrap_or(0.0) as f32;
                        hit_ready.push(ReadySegment {
                            index: phrase.index,
                            audio_url: format!("/api/audio/speeches/{speech_id}/segments/seg_{:03}.wav", phrase.index),
                            duration_sec: dur,
                        });
                    }
                }
                if !hit_ready.is_empty() {
                    self.update_job(job_id, |j| {
                        j.ready_segments.extend(hit_ready);
                        j.ready_segments.sort_by_key(|s| s.index);
                    });
                }

                // Synthesize cache-miss phrases/takes in balanced cross-style GPU batches of `batch_size`
                for (batch_idx, chunk_indices) in gpu_batches.iter().enumerate() {
                    if cancel_flag.load(Ordering::SeqCst) {
                        return Ok(true);
                    }
                    let done_start = (cache_hits + synth_done + 1).min(total);
                    let done_end = (cache_hits + synth_done + chunk_indices.len()).min(total);
                    let first_tag = parsed.phrases[chunk_indices[0]].tags.first().cloned();
                    let pct = 10u8 + (((synth_done * 70) / misses_total.max(1)) as u8);

                    self.update_job(job_id, |j| {
                        j.current_phrase = done_end;
                        j.current_tag = first_tag;
                        j.phase = if use_continuous {
                            if chunk_indices.len() > 1 {
                                format!(
                                    "Toma continua · lote GPU {}/{} (tomas {}–{} de {})...",
                                    batch_idx + 1,
                                    total_batches,
                                    done_start,
                                    done_end,
                                    total
                                )
                            } else {
                                format!("Toma continua {}/{}...", done_start, total)
                            }
                        } else if chunk_indices.len() > 1 {
                            format!(
                                "Lote GPU {}/{} (frases {}–{} de {})...",
                                batch_idx + 1,
                                total_batches,
                                done_start,
                                done_end,
                                total
                            )
                        } else {
                            format!(
                                "Lote GPU {}/{} (frase {} de {})...",
                                batch_idx + 1,
                                total_batches,
                                done_start,
                                total
                            )
                        };
                        j.percent = pct.min(80);
                    });

                    let reqs: Vec<SynthRequest> = chunk_indices
                        .iter()
                        .map(|&idx| {
                            let clip = &resolved_clips[idx];
                            SynthRequest {
                                text: tts_texts[idx].clone(),
                                instruct: None,
                                ref_audio: clip.ref_audio.clone(),
                                ref_text: clip.ref_text.clone(),
                                anchor_ref_audio: clip.anchor_ref_audio.clone(),
                                style_key: Some(clip.style_key.clone()),
                                lora_adapter_path: clip.lora_adapter_path.clone(),
                                allow_rolling: false,
                                description: None,
                                language: clip.language.clone(),
                                seed: Some(seed),
                                guidance_scale: None,
                                num_step: None,
                                temperature: Some(clip.phrase_temp),
                                top_p: Some(clip.phrase_top_p),
                                voxcpm_mode: None,
                                denoise: false,
                            }
                        })
                        .collect();

                    let outputs = self.qwen3.synthesize_batch(&reqs)?;
                    if outputs.len() != chunk_indices.len() {
                        return Err(DomainError::Adapter(format!(
                            "Qwen3-TTS devolvió {} audios para un lote de {}",
                            outputs.len(),
                            chunk_indices.len()
                        )));
                    }

                    let mut batch_ready = Vec::with_capacity(chunk_indices.len());
                    for (&idx, out) in chunk_indices.iter().zip(outputs.iter()) {
                        let phrase = &parsed.phrases[idx];
                        let (cached_wav, _, _) = &plan_entries[idx];
                        let wav_path = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
                        write_wav_atomic(cached_wav, &out.samples, out.sample_rate)?;
                        wrote_new_cache = true;
                        fs::copy(cached_wav, &wav_path)
                            .map_err(|e| DomainError::Io(e.to_string()))?;
                        batch_ready.push(ReadySegment {
                            index: phrase.index,
                            audio_url: format!("/api/audio/speeches/{speech_id}/segments/seg_{:03}.wav", phrase.index),
                            duration_sec: out.duration_sec,
                        });
                        synth_done += 1;
                    }

                    let pc_hits_delta = self
                        .qwen3
                        .prompt_cache_hits()
                        .saturating_sub(prompt_hits_before);
                    self.update_job(job_id, |j| {
                        j.synthesized_count = synth_done;
                        j.prompt_cache_hits = pc_hits_delta;
                        j.ready_segments.extend(batch_ready);
                        j.ready_segments.sort_by_key(|s| s.index);
                    });
                }

                // Assemble master inputs in exact script phrase order
                for (phrase, clip) in parsed.phrases.iter().zip(resolved_clips.iter()) {
                    let wav_path = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
                    master_inputs.push(MasterSegmentInput {
                        id: phrase.index,
                        wav_path,
                        text: phrase.spoken_text.clone(),
                        pause_after_ms: phrase.pause_after_ms,
                        emotion: phrase.emotion,
                        pace: phrase.pace,
                        whisper: phrase.whisper,
                        emphasis_words: phrase.emphasis_words.clone(),
                        speaker: phrase.speaker.clone(),
                        voice_id: Some(clip.voice_id.clone()),
                        gain_db: clip.effective_gain_db,
                        fade_ms: 12,
                        tempo_factor: effective_qwen3_tempo_factor(phrase),
                        intimate_eq: clip.effective_intimate_eq,
                        pre_reaction_wav: clip.pre_reaction_wav.clone(),
                        has_explicit_pause: phrase.has_explicit_pause,
                        dialogue_eq: phrase.is_dialogue && !clip.effective_intimate_eq,
                    });
                }
                Ok(false)
            })();

            match synth_res {
                Ok(cancelled) => {
                    was_cancelled = cancelled;
                    if input.keep_warm {
                        self.touch_tts_activity();
                    } else {
                        self.update_job(job_id, |j| {
                            j.phase = "Liberando VRAM de Qwen3-TTS...".to_string();
                            j.percent = 83;
                        });
                        let _ = self.evict_vram_now()?;
                    }
                }
                Err(err) => {
                    let _ = self.evict_vram_now();
                    let _ = fs::remove_dir_all(&speech_dir);
                    return Err(err);
                }
            }
        } else {
            // Acquire VoxCPM2 lease -> automatically evicts Qwen3-TTS if currently loaded in VRAM!
            self.vram.acquire(VramLeaseOwner::VoxCpm2Sidecar)?;

            let prompt_hits_before = self.tts.prompt_cache_hits();
            let mut synth_done = 0usize;
            let synth_res: Result<bool, DomainError> = (|| {
                for (idx, ((phrase, clip), (cached_wav, is_hit, _))) in parsed
                    .phrases
                    .iter()
                    .zip(resolved_clips.iter())
                    .zip(plan_entries.iter())
                    .enumerate()
                {
                    if cancel_flag.load(Ordering::SeqCst) {
                        return Ok(true);
                    }
                    let wav_path = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
                    if *is_hit {
                        touch_cache_file(cached_wav);
                        fs::copy(cached_wav, &wav_path)
                            .map_err(|e| DomainError::Io(e.to_string()))?;
                        let dur =
                            vs_domain::audio_prep::wav_duration_seconds(&wav_path).unwrap_or(0.0)
                                as f32;
                        self.update_job(job_id, |j| {
                            j.ready_segments.push(ReadySegment {
                                index: phrase.index,
                                audio_url: format!(
                                    "/api/audio/speeches/{speech_id}/segments/seg_{:03}.wav",
                                    phrase.index
                                ),
                                duration_sec: dur,
                            });
                            j.ready_segments.sort_by_key(|s| s.index);
                        });
                    } else {
                        let first_tag = phrase.tags.first().cloned();
                        let tag_label = first_tag
                            .as_deref()
                            .map(|t| format!(" [{t}]"))
                            .unwrap_or_default();
                        let pct = 10u8 + (((synth_done * 70) / misses_total.max(1)) as u8);
                        self.update_job(job_id, |j| {
                            j.current_phrase = idx + 1;
                            j.current_tag = first_tag;
                            j.phase = if cache_hits > 0 {
                                format!(
                                    "Locutando nueva {}/{} ({} en caché){}...",
                                    synth_done + 1,
                                    misses_total,
                                    cache_hits,
                                    tag_label
                                )
                            } else {
                                format!("Locutando frase {}/{}{}...", idx + 1, total, tag_label)
                            };
                            j.percent = pct.min(80);
                        });

                        // Pass instruct=None in ultimate continuation mode or when compiled_instruct is empty.
                        let eff_instruct = if voxcpm_mode.as_deref() == Some("ultimate")
                            || phrase.compiled_instruct.trim().is_empty()
                        {
                            None
                        } else {
                            Some(phrase.compiled_instruct.clone())
                        };

                        let out = self.tts.synthesize(&SynthRequest {
                            text: tts_texts[idx].clone(),
                            instruct: eff_instruct,
                            ref_audio: clip.ref_audio.clone(),
                            ref_text: clip.ref_text.clone(),
                            anchor_ref_audio: None,
                            style_key: None,
                            lora_adapter_path: None,
                            allow_rolling: false,
                            description: clip.description.clone(),
                            language: clip.language.clone(),
                            seed: Some(seed),
                            guidance_scale: Some(guidance_scale),
                            num_step: Some(num_step),
                            temperature: None,
                            top_p: None,
                            voxcpm_mode: voxcpm_mode.clone(),
                            denoise: voxcpm_denoise,
                        })?;

                        write_wav_atomic(cached_wav, &out.samples, out.sample_rate)?;
                        wrote_new_cache = true;
                        fs::copy(cached_wav, &wav_path)
                            .map_err(|e| DomainError::Io(e.to_string()))?;
                        synth_done += 1;
                        let pc_hits_delta = self
                            .tts
                            .prompt_cache_hits()
                            .saturating_sub(prompt_hits_before);
                        self.update_job(job_id, |j| {
                            j.synthesized_count = synth_done;
                            j.prompt_cache_hits = pc_hits_delta;
                            j.ready_segments.push(ReadySegment {
                                index: phrase.index,
                                audio_url: format!(
                                    "/api/audio/speeches/{speech_id}/segments/seg_{:03}.wav",
                                    phrase.index
                                ),
                                duration_sec: out.duration_sec,
                            });
                            j.ready_segments.sort_by_key(|s| s.index);
                        });
                    }

                    master_inputs.push(MasterSegmentInput {
                        id: phrase.index,
                        wav_path,
                        text: phrase.spoken_text.clone(),
                        pause_after_ms: phrase.pause_after_ms,
                        emotion: phrase.emotion,
                        pace: phrase.pace,
                        whisper: phrase.whisper,
                        emphasis_words: phrase.emphasis_words.clone(),
                        speaker: phrase.speaker.clone(),
                        voice_id: Some(clip.voice_id.clone()),
                        gain_db: clip.effective_gain_db,
                        fade_ms: 12,
                        tempo_factor: effective_qwen3_tempo_factor(phrase),
                        intimate_eq: clip.effective_intimate_eq,
                        pre_reaction_wav: clip.pre_reaction_wav.clone(),
                        has_explicit_pause: phrase.has_explicit_pause,
                        dialogue_eq: phrase.is_dialogue && !clip.effective_intimate_eq,
                    });
                }
                Ok(false)
            })();

            match synth_res {
                Ok(cancelled) => {
                    was_cancelled = cancelled;
                    if input.keep_warm {
                        self.touch_tts_activity();
                    } else {
                        self.update_job(job_id, |j| {
                            j.phase = "Liberando VRAM de VoxCPM2...".to_string();
                            j.percent = 83;
                        });
                        let _ = self.evict_vram_now()?;
                    }
                }
                Err(err) => {
                    let _ = self.evict_vram_now();
                    let _ = fs::remove_dir_all(&speech_dir);
                    return Err(err);
                }
            }
        }

        if wrote_new_cache {
            let _ = prune_phrase_cache_lru(&phrase_cache_dir, PHRASE_CACHE_MAX_BYTES);
        }

        if was_cancelled || cancel_flag.load(Ordering::SeqCst) {
            let _ = fs::remove_dir_all(&speech_dir);
            self.update_job(job_id, |j| {
                j.status = JobStatus::Cancelled;
                j.current_tag = None;
                j.phase = "Cancelado por el usuario".to_string();
            });
            return Ok(());
        }

        self.update_job(job_id, |j| {
            j.current_tag = None;
            j.phase = if input.master_enabled {
                format!("Masterizando audio ({:.1} LUFS)...", pb.loudness_lufs)
            } else {
                "Ensamblando audio 48 kHz...".to_string()
            };
            j.percent = 88;
        });

        let title = input
            .title
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                let first = &parsed.phrases[0].spoken_text;
                if first.chars().count() > 54 {
                    let head: String = first.chars().take(54).collect();
                    format!("{head}…")
                } else {
                    first.clone()
                }
            });

        let niche_pace_mult = match pb.id.as_str() {
            "terror" => 0.88f32,
            "historia_real" => 0.93f32,
            "dilema" => 0.97f32,
            "animado" => 1.03f32,
            _ => 1.00f32,
        };
        let effective_speed = (speed * niche_pace_mult).clamp(0.75, 1.25);
        let tempo_override = if (effective_speed - 1.0).abs() >= 0.01 {
            Some(effective_speed as f64)
        } else {
            None
        };

        let aligner = WhisperAligner::proportional();
        let mut report = self.master.master(
            &MasterRequest {
                title: title.clone(),
                language: voice.language.clone(),
                segments: master_inputs,
                out_dir: speech_dir,
                target_wpm: pb.target_wpm,
                target_lufs: pb.loudness_lufs,
                target_true_peak_db: pb.true_peak_db,
                fit_wpm: false,
                tempo_override,
                master_enabled: input.master_enabled,
            },
            &aligner,
        )?;

        // Optional single-pass CPU int8 Faster-Whisper karaoke alignment (0 VRAM).
        if input.whisper_karaoke {
            if let Some(model_dir) = self.paths.preferred_faster_whisper_for_icl() {
                self.update_job(job_id, |j| {
                    j.phase = "Alineando subtítulos karaoke (Whisper CPU · 0 VRAM)...".to_string();
                    j.percent = 94;
                });
                if let Ok(true) = vs_adapters::whisper_aligner::align_mastered_captions_cpu(
                    &self.paths.runtime_python,
                    &model_dir,
                    &report.narration_path,
                    &voice.language,
                    &mut report.captions.segments,
                ) {
                    report.captions.source = "faster-whisper-karaoke".to_string();
                    if let Ok(cj) = serde_json::to_string_pretty(&report.captions) {
                        let _ = fs::write(&report.captions_path, format!("{cj}\n"));
                    }
                    if let Ok(rj) = serde_json::to_string_pretty(&report) {
                        let _ = fs::write(&report.report_path, format!("{rj}\n"));
                    }
                }
            }
        }

        let rel_audio = format!("speeches/{speech_id}/narration.wav");
        let rel_captions = format!("speeches/{speech_id}/captions.json");
        let enriched_phrases: Vec<_> = parsed
            .phrases
            .iter()
            .zip(resolved_clips.iter())
            .map(|(p, clip)| {
                let mut cloned = p.clone();
                cloned.resolved_style = Some(clip.style_key.clone());
                cloned.resolved_reaction = clip.reaction_key.clone();
                cloned
            })
            .collect();
        let phrases_json =
            serde_json::to_string(&enriched_phrases).unwrap_or_else(|_| "[]".to_string());

        let saved_quality_mode = if engine == EngineId::Qwen3Tts {
            if use_continuous {
                if batch_size == 2 {
                    "continuous".to_string()
                } else {
                    format!("continuous_b{batch_size}")
                }
            } else {
                format!("batch_{batch_size}")
            }
        } else {
            quality.as_str().to_string()
        };
        let saved_guidance_or_temp = if engine == EngineId::Qwen3Tts {
            ((temperature * 100.0).round() / 100.0) as f32
        } else {
            ((guidance_scale * 100.0).round() / 100.0) as f32
        };

        let saved_speech = self.repo.save_speech(&SpeechRecord {
            id: speech_id,
            title,
            raw_tagged_text: input.text,
            voice_id: voice.id,
            engine: engine.as_str().to_string(),
            niche: pb.id,
            accent: accent_id,
            quality_mode: saved_quality_mode,
            guidance_scale: saved_guidance_or_temp,
            stability,
            similarity,
            speed,
            seed: Some(seed),
            master_enabled: input.master_enabled,
            audio_path: rel_audio.clone(),
            captions_path: rel_captions.clone(),
            duration_seconds: report.duration_seconds,
            wpm: report.wpm.total,
            lufs: report.loudness.measured_lufs,
            phrases_json,
            created_at: Utc::now().to_rfc3339(),
        })?;

        let audio_url = format!("/api/audio/{rel_audio}");
        let captions_url = format!("/api/audio/{rel_captions}");

        self.update_job(job_id, |j| {
            j.status = JobStatus::Completed;
            j.phase = "Listo".to_string();
            j.percent = 100;
            j.speech = Some(saved_speech);
            j.audio_url = Some(audio_url);
            j.captions_url = Some(captions_url);
            j.report = Some(report);
        });

        Ok(())
    }

    pub fn reroll_speech_phrase(
        &self,
        speech_id: &str,
        phrase_index: usize,
        input: RerollPhraseInput,
    ) -> Result<SpeechDetailResult, DomainError> {
        if self.lora_training_active.load(Ordering::SeqCst) {
            return Err(DomainError::Validation(
                "Hay un entrenamiento LoRA en curso. Esperá a que termine o cancelalo antes de re-tomar una frase.".into(),
            ));
        }
        let speech = self.repo.get_speech(speech_id)?.ok_or_else(|| {
            DomainError::Validation(format!("Discurso '{speech_id}' no encontrado."))
        })?;

        let mut phrases: Vec<TaggedPhrase> =
            serde_json::from_str(&speech.phrases_json).map_err(|e| {
                DomainError::Validation(format!(
                    "Desglose de frases inválido para '{speech_id}': {e}"
                ))
            })?;

        if phrase_index == 0 || phrase_index > phrases.len() {
            return Err(DomainError::Validation(format!(
                "Índice de frase {phrase_index} fuera de rango (1..={}).",
                phrases.len()
            )));
        }

        let target_pos = phrases
            .iter()
            .position(|p| p.index == phrase_index)
            .unwrap_or(phrase_index - 1);

        if let Some(new_text) = input
            .text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            phrases[target_pos].spoken_text = new_text.to_string();
        }

        if phrases[target_pos].spoken_text.trim().is_empty() {
            return Err(DomainError::Validation(
                "El texto de la frase a re-tomar no puede estar vacío.".into(),
            ));
        }

        let voice = self.repo.get_voice(&speech.voice_id)?.ok_or_else(|| {
            DomainError::Validation(format!(
                "La voz '{}' de este discurso ya no existe en la bóveda.",
                speech.voice_id
            ))
        })?;

        let pb = self
            .playbooks
            .resolve(&speech.niche)
            .or_else(|| self.playbooks.ordered().into_iter().next())
            .ok_or_else(|| DomainError::UnknownNiche(speech.niche.clone()))?
            .clone();

        let engine = match EngineId::resolve_alias(&speech.engine) {
            Some(EngineId::Voxcpm2) => EngineId::Voxcpm2,
            _ => EngineId::Qwen3Tts,
        };

        let speech_dir = self.paths.projects_dir.join("speeches").join(&speech.id);
        let seg_dir = speech_dir.join("segments");
        fs::create_dir_all(&seg_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        // Verify all OTHER N-1 segment WAVs exist on disk so re-mastering is fast & faithful
        for (pos, phrase) in phrases.iter().enumerate() {
            if pos != target_pos {
                let seg_wav = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
                if !seg_wav.is_file() {
                    return Err(DomainError::Validation(format!(
                        "Falta el segmento en disco '{}' para re-ensamblar el discurso.",
                        seg_wav.display()
                    )));
                }
            }
        }

        let target_phrase = phrases[target_pos].clone();
        let all_voices_rr = self.repo.list_voices().unwrap_or_default();
        let voice = resolve_voice_by_speaker_tag(
            &all_voices_rr,
            &voice,
            target_phrase.speaker.as_deref(),
        )
        .clone();

        let base_ref_audio_path = if voice.ref_audio_path.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(&voice.ref_audio_path))
        };
        let canonical_default_ref: Option<PathBuf> = voice
            .styles
            .get("default")
            .filter(|c| !c.wav_path.trim().is_empty())
            .map(|c| PathBuf::from(&c.wav_path))
            .or_else(|| base_ref_audio_path.clone());
        let has_real_whisper = voice
            .styles
            .get("whisper")
            .is_some_and(|c| !c.wav_path.trim().is_empty());

        let resolve_clip = |phrase: &TaggedPhrase| {
            let bucket = phrase.style_bucket();
            let (style_key, ref_audio, ref_text) = if let Some(clip) = voice
                .styles
                .get(bucket)
                .filter(|c| !c.wav_path.trim().is_empty())
            {
                let rt = if clip.ref_text.trim().is_empty() {
                    None
                } else {
                    Some(clip.ref_text.clone())
                };
                (bucket.to_string(), Some(PathBuf::from(&clip.wav_path)), rt)
            } else if let Some(clip) = voice
                .styles
                .get("default")
                .filter(|c| !c.wav_path.trim().is_empty())
            {
                let rt = if clip.ref_text.trim().is_empty() {
                    voice.ref_text.clone()
                } else {
                    Some(clip.ref_text.clone())
                };
                (
                    "default".to_string(),
                    Some(PathBuf::from(&clip.wav_path)),
                    rt,
                )
            } else {
                (
                    "default".to_string(),
                    base_ref_audio_path.clone(),
                    voice.ref_text.clone(),
                )
            };

            let (effective_gain_db, effective_intimate_eq) =
                if (bucket == "whisper" || phrase.whisper) && has_real_whisper {
                    (-1.2f32, false)
                } else {
                    (phrase.gain_db, phrase.intimate_eq)
                };

            let (reaction_key, pre_reaction_wav) = if phrase.resolved_reaction.is_some() {
                match phrase.reaction_sound() {
                    Some(rk) => match voice.reactions.get(rk).filter(|s| !s.trim().is_empty()) {
                        Some(wav) => (Some(rk.to_string()), Some(PathBuf::from(wav))),
                        None => (None, None),
                    },
                    None => (None, None),
                }
            } else {
                (None, None)
            };

            (
                style_key,
                ref_audio,
                ref_text,
                effective_gain_db,
                effective_intimate_eq,
                reaction_key,
                pre_reaction_wav,
            )
        };

        let prev_seed = speech.seed.unwrap_or(42);
        let new_seed = match input.seed {
            Some(explicit) => explicit,
            None => {
                let mut s = generate_random_seed();
                while s == prev_seed {
                    s = generate_random_seed();
                }
                s
            }
        };

        let (target_style_key, target_ref_audio, target_ref_text, _, _, target_reaction_key, _) =
            resolve_clip(&target_phrase);
        let target_anchor_ref_audio = if engine == EngineId::Qwen3Tts {
            resolve_qwen3_anchor_ref(
                &target_style_key,
                target_ref_audio.as_deref(),
                canonical_default_ref.as_deref(),
            )
        } else {
            None
        };
        let voice_lora_path = if engine == EngineId::Qwen3Tts {
            resolve_voice_lora_path(voice.lora_adapter_path.as_deref())
        } else {
            None
        };
        let voice_lora_fp = qwen3_lora_cache_fingerprint(voice_lora_path.as_deref());

        let phrase_cache_dir = self.paths.projects_dir.join("phrase_cache");
        fs::create_dir_all(&phrase_cache_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        let synth_out = {
            let _serial_guard = self
                .tts_lock
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex de síntesis TTS envenenado".into()))?;
            let _active_guard = ActiveTtsGuard::acquire(&self.active_tts_ops);

            let res = if engine == EngineId::Qwen3Tts {
                self.vram.acquire(VramLeaseOwner::Qwen3Sidecar)?;
                let base_temp = if speech.guidance_scale.is_finite()
                    && speech.guidance_scale >= 0.3
                    && speech.guidance_scale <= 1.3
                {
                    speech.guidance_scale as f64
                } else {
                    if voice.id == "narrador_curiosidades_mx"
                        || matches!(pb.id.as_str(), "animado" | "curiosidad")
                    {
                        0.72
                    } else {
                        0.62
                    }
                };
                let (phrase_temp, phrase_top_p) = compute_phrase_sampling(
                    base_temp,
                    &target_style_key,
                    target_phrase.is_dialogue,
                );
                self.qwen3.synthesize(&SynthRequest {
                    text: vs_domain::text_norm::normalize_spanish_for_tts(
                        &target_phrase.spoken_text,
                    ),
                    instruct: None,
                    ref_audio: target_ref_audio.clone(),
                    ref_text: target_ref_text.clone(),
                    anchor_ref_audio: target_anchor_ref_audio.clone(),
                    style_key: Some(target_style_key.clone()),
                    lora_adapter_path: voice_lora_path.clone(),
                    allow_rolling: false,
                    description: None,
                    language: voice.language.clone(),
                    seed: Some(new_seed),
                    guidance_scale: None,
                    num_step: None,
                    temperature: Some(phrase_temp),
                    top_p: Some(phrase_top_p),
                    voxcpm_mode: None,
                    denoise: false,
                })
            } else {
                self.vram.acquire(VramLeaseOwner::VoxCpm2Sidecar)?;
                let quality = QualityMode::parse(&speech.quality_mode);
                let num_step = quality.num_step();
                let gs = if speech.guidance_scale.is_finite() {
                    (speech.guidance_scale as f64).clamp(1.3, 3.0)
                } else {
                    2.1
                };
                let eff_instruct = if target_phrase.compiled_instruct.trim().is_empty() {
                    None
                } else {
                    Some(target_phrase.compiled_instruct.clone())
                };
                self.tts.synthesize(&SynthRequest {
                    text: target_phrase.spoken_text.clone(),
                    instruct: eff_instruct,
                    ref_audio: target_ref_audio.clone(),
                    ref_text: target_ref_text.clone(),
                    anchor_ref_audio: None,
                    style_key: None,
                    lora_adapter_path: None,
                    allow_rolling: false,
                    description: voice.description.clone(),
                    language: voice.language.clone(),
                    seed: Some(new_seed),
                    guidance_scale: Some(gs),
                    num_step: Some(num_step),
                    temperature: None,
                    top_p: None,
                    voxcpm_mode: None,
                    denoise: false,
                })
            };

            match res {
                Ok(out) => {
                    self.touch_tts_activity();
                    out
                }
                Err(err) => {
                    let _ = self.evict_vram_now();
                    return Err(err);
                }
            }
        };

        // Write updated segment WAV + populate phrase cache
        let target_seg_wav = seg_dir.join(format!("seg_{:03}.wav", target_phrase.index));
        write_wav_atomic(&target_seg_wav, &synth_out.samples, synth_out.sample_rate)?;

        let ref_sha = target_ref_audio
            .as_deref()
            .and_then(file_sha256_hex)
            .unwrap_or_default();
        let anchor_sha = target_anchor_ref_audio
            .as_deref()
            .and_then(file_sha256_hex)
            .unwrap_or_default();
        let ref_cache_sig = format_qwen3_ref_cache_sig_with_lora(
            &ref_sha,
            &target_style_key,
            target_ref_text.as_deref().unwrap_or(""),
            &anchor_sha,
            &voice_lora_fp,
        );
        let (inst_for_key, param_a, param_b) = match engine {
            EngineId::Qwen3Tts => {
                let base_temp = if speech.guidance_scale.is_finite()
                    && speech.guidance_scale >= 0.3
                    && speech.guidance_scale <= 1.3
                {
                    speech.guidance_scale as f64
                } else {
                    if voice.id == "narrador_curiosidades_mx"
                        || matches!(pb.id.as_str(), "animado" | "curiosidad")
                    {
                        0.72
                    } else {
                        0.62
                    }
                };
                let (phrase_temp, _) = compute_phrase_sampling(
                    base_temp,
                    &target_style_key,
                    target_phrase.is_dialogue,
                );
                ("", (phrase_temp * 1000.0).round() as i64, 24_000u32)
            }
            _ => {
                let quality = QualityMode::parse(&speech.quality_mode);
                let gs = if speech.guidance_scale.is_finite() {
                    (speech.guidance_scale as f64).clamp(1.3, 3.0)
                } else {
                    2.1
                };
                (
                    target_phrase.compiled_instruct.as_str(),
                    (gs * 1000.0).round() as i64,
                    quality.num_step(),
                )
            }
        };
        let cache_key = compute_phrase_cache_key(
            engine,
            &target_phrase.spoken_text,
            inst_for_key,
            &ref_cache_sig,
            param_a,
            param_b,
            new_seed,
        );
        let cached_wav = phrase_cache_dir.join(format!("{cache_key}.wav"));
        let _ = write_wav_atomic(&cached_wav, &synth_out.samples, synth_out.sample_rate);
        let _ = prune_phrase_cache_lru(&phrase_cache_dir, PHRASE_CACHE_MAX_BYTES);

        phrases[target_pos].resolved_style = Some(target_style_key);
        phrases[target_pos].resolved_reaction = target_reaction_key;

        // Re-master all N segments reusing existing N-1 segments from disk
        let mut master_inputs = Vec::with_capacity(phrases.len());
        for phrase in &phrases {
            let (_, _, _, effective_gain_db, effective_intimate_eq, _, pre_reaction_wav) =
                resolve_clip(phrase);
            let wav_path = seg_dir.join(format!("seg_{:03}.wav", phrase.index));
            master_inputs.push(MasterSegmentInput {
                id: phrase.index,
                wav_path,
                text: phrase.spoken_text.clone(),
                pause_after_ms: phrase.pause_after_ms,
                emotion: phrase.emotion,
                pace: phrase.pace,
                whisper: phrase.whisper,
                emphasis_words: phrase.emphasis_words.clone(),
                speaker: None,
                voice_id: Some(voice.id.clone()),
                gain_db: effective_gain_db,
                fade_ms: 12,
                tempo_factor: if engine == EngineId::Qwen3Tts {
                    effective_qwen3_tempo_factor(phrase)
                } else {
                    phrase.tempo_factor
                },
                intimate_eq: effective_intimate_eq,
                pre_reaction_wav,
                has_explicit_pause: phrase.has_explicit_pause,
                dialogue_eq: phrase.is_dialogue && !effective_intimate_eq,
            });
        }

        let speed = speech.speed.clamp(0.75, 1.25);
        let niche_pace_mult = match pb.id.as_str() {
            "terror" => 0.88f32,
            "historia_real" => 0.93f32,
            "dilema" => 0.97f32,
            "animado" => 1.03f32,
            _ => 1.00f32,
        };
        let effective_speed = (speed * niche_pace_mult).clamp(0.75, 1.25);
        let tempo_override = if (effective_speed - 1.0).abs() >= 0.01 {
            Some(effective_speed as f64)
        } else {
            None
        };

        let aligner = WhisperAligner::proportional();
        let report = self.master.master(
            &MasterRequest {
                title: speech.title.clone(),
                language: voice.language.clone(),
                segments: master_inputs,
                out_dir: speech_dir.clone(),
                target_wpm: pb.target_wpm,
                target_lufs: pb.loudness_lufs,
                target_true_peak_db: pb.true_peak_db,
                fit_wpm: false,
                tempo_override,
                master_enabled: speech.master_enabled,
            },
            &aligner,
        )?;

        // Delete any stale cached MP3 so the next MP3 export re-encodes fresh audio
        let stale_mp3 = speech_dir.join("narration.mp3");
        if stale_mp3.is_file() {
            let _ = fs::remove_file(&stale_mp3);
        }

        let updated_phrases_json =
            serde_json::to_string(&phrases).unwrap_or_else(|_| speech.phrases_json.clone());
        let mut updated_record = speech;
        updated_record.duration_seconds = report.duration_seconds;
        updated_record.wpm = report.wpm.total;
        updated_record.lufs = report.loudness.measured_lufs;
        updated_record.phrases_json = updated_phrases_json;

        let saved = self.repo.update_speech(&updated_record)?;
        let audio_url = format!("/api/audio/{}", saved.audio_path);
        let captions_url = format!("/api/audio/{}", saved.captions_path);

        Ok(SpeechDetailResult {
            speech: saved,
            audio_url,
            captions_url,
            report,
        })
    }

    pub fn delete_speech_with_files(&self, speech_id: &str) -> Result<bool, DomainError> {
        let deleted = self.repo.delete_speech(speech_id)?;
        if deleted {
            let dir = self.paths.projects_dir.join("speeches").join(speech_id);
            if dir.is_dir() {
                let _ = fs::remove_dir_all(&dir);
            }
        }
        Ok(deleted)
    }

    fn update_lora_job<F: FnOnce(&mut LoraTrainingJob)>(&self, job_id: &str, f: F) {
        if let Ok(mut guard) = self.lora_jobs.lock() {
            if let Some(job) = guard.get_mut(job_id) {
                f(job);
            }
        }
    }

    pub fn get_lora_job(&self, job_id: &str) -> Option<LoraTrainingJob> {
        self.lora_jobs
            .lock()
            .ok()
            .and_then(|g| g.get(job_id).cloned())
    }

    pub fn list_active_lora_jobs(&self) -> Vec<LoraTrainingJob> {
        let mut jobs: Vec<LoraTrainingJob> = self
            .lora_jobs
            .lock()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default();
        jobs.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        jobs
    }

    pub fn cancel_lora_job(&self, job_id: &str) -> Result<bool, DomainError> {
        let flag = self
            .lora_cancellers
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de canceladores LoRA envenenado".into()))?
            .get(job_id)
            .cloned();
        if let Some(flag) = flag {
            flag.store(true, Ordering::SeqCst);
            self.update_lora_job(job_id, |j| {
                if matches!(j.status, JobStatus::Queued | JobStatus::Running) {
                    j.phase = "Cancelando entrenamiento...".to_string();
                }
            });
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn remove_voice_lora(&self, voice_id: &str) -> Result<Option<VoiceProfileRecord>, DomainError> {
        let voice = match self.repo.get_voice(voice_id)? {
            Some(v) => v,
            None => return Ok(None),
        };
        if let Some(raw_lora) = voice.lora_adapter_path.as_deref() {
            let custom_dir = self.paths.data_dir.join("voices_custom");
            let target = Path::new(raw_lora);
            if let (Ok(custom_canon), Ok(target_canon)) =
                (fs::canonicalize(&custom_dir), fs::canonicalize(target))
            {
                if target_canon.starts_with(&custom_canon) {
                    if target_canon.is_dir() {
                        let _ = fs::remove_dir_all(&target_canon);
                    } else if target_canon.is_file() {
                        let _ = fs::remove_file(&target_canon);
                    }
                }
            }
        }
        self.repo.set_voice_lora(voice_id, None)?;
        self.repo.get_voice(voice_id)
    }

    pub fn start_lora_training_job(
        self: &Arc<Self>,
        voice_id: &str,
        source_audio_path: PathBuf,
    ) -> Result<LoraTrainingJob, DomainError> {
        let voice = self.repo.get_voice(voice_id)?.ok_or_else(|| {
            DomainError::Validation(format!("Voz '{voice_id}' no encontrada en la bóveda."))
        })?;
        if !source_audio_path.is_file() {
            return Err(DomainError::Validation(
                "No se encontró el archivo de audio para entrenar LoRA.".into(),
            ));
        }
        if !self.paths.qwen3_python.is_file() {
            return Err(DomainError::Validation(format!(
                "No existe el Python de Qwen3-TTS: {}",
                self.paths.qwen3_python.display()
            )));
        }
        if !self.paths.qwen3_lora_trainer_script.is_file() {
            return Err(DomainError::Validation(format!(
                "No existe el script de entrenamiento LoRA: {}",
                self.paths.qwen3_lora_trainer_script.display()
            )));
        }
        if self.active_tts_ops.load(Ordering::SeqCst) > 0 {
            return Err(DomainError::Validation(
                "Esperá a que termine la generación de audio actual antes de entrenar un LoRA.".into(),
            ));
        }
        if self
            .lora_training_active
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(DomainError::Validation(
                "Ya hay un entrenamiento LoRA en curso.".into(),
            ));
        }

        let job_id = Uuid::new_v4().to_string();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let job = LoraTrainingJob {
            job_id: job_id.clone(),
            voice_id: voice.id.clone(),
            voice_name: voice.name.clone(),
            status: JobStatus::Queued,
            stage: "queued".to_string(),
            phase: "Liberando GPU para entrenar LoRA...".to_string(),
            percent: 2,
            clips_count: None,
            audio_minutes: None,
            current_epoch: None,
            total_epochs: None,
            adapter_path: None,
            error: None,
            created_at: Utc::now().to_rfc3339(),
        };

        if let Ok(mut guard) = self.lora_jobs.lock() {
            guard.insert(job_id.clone(), job.clone());
        }
        if let Ok(mut cguard) = self.lora_cancellers.lock() {
            cguard.insert(job_id.clone(), Arc::clone(&cancel_flag));
        }

        let app_clone = Arc::clone(self);
        let job_id_clone = job_id.clone();
        let out_dir = self
            .paths
            .data_dir
            .join("voices_custom")
            .join("loras")
            .join(&voice.id);
        let whisper_dir = self.paths.preferred_faster_whisper_for_icl();

        tokio::task::spawn_blocking(move || {
            struct LoraRunGuard {
                active_flag: Arc<AtomicBool>,
                source_path: PathBuf,
            }
            impl Drop for LoraRunGuard {
                fn drop(&mut self) {
                    self.active_flag.store(false, Ordering::SeqCst);
                    let _ = fs::remove_file(&self.source_path);
                }
            }
            let _run_guard = LoraRunGuard {
                active_flag: Arc::clone(&app_clone.lora_training_active),
                source_path: source_audio_path.clone(),
            };

            let run_res: Result<(), DomainError> = (|| {
                let _serial_guard = app_clone
                    .tts_lock
                    .lock()
                    .map_err(|_| DomainError::Adapter("Mutex TTS envenenado".into()))?;
                let _ = app_clone.vram.evict_all();

                app_clone.update_lora_job(&job_id_clone, |j| {
                    j.status = JobStatus::Running;
                    j.stage = "preparing".to_string();
                    j.phase = "Iniciando entrenador LoRA...".to_string();
                    j.percent = 4;
                });

                let mut cmd = Command::new(&app_clone.paths.qwen3_python);
                cmd.arg(&app_clone.paths.qwen3_lora_trainer_script)
                    .arg("--audio")
                    .arg(&source_audio_path)
                    .arg("--ref-audio")
                    .arg(&voice.ref_audio_path)
                    .arg("--out-dir")
                    .arg(&out_dir)
                    .arg("--language")
                    .arg(&voice.language)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .env("PYTHONUNBUFFERED", "1")
                    .env("HF_HUB_DISABLE_SYMLINKS", "1")
                    .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                    .env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                    .env("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1");
                if let Some(ref snap) = app_clone.paths.qwen3_snapshot_dir {
                    cmd.arg("--model-dir").arg(snap);
                    cmd.env("QWEN3_TTS_MODEL", snap);
                    cmd.env("HF_HUB_OFFLINE", "1");
                }
                if let Some(ref wdir) = whisper_dir {
                    cmd.arg("--whisper-dir").arg(wdir);
                }
                #[cfg(windows)]
                cmd.creation_flags(CREATE_NO_WINDOW);

                let mut child: Child = cmd.spawn().map_err(|e| {
                    DomainError::Adapter(format!("No se pudo lanzar entrenador LoRA: {e}"))
                })?;

                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                let stderr_tail: Arc<Mutex<VecDeque<String>>> =
                    Arc::new(Mutex::new(VecDeque::with_capacity(30)));
                let stderr_tail_bg = Arc::clone(&stderr_tail);
                let stderr_handle = stderr.map(|s| {
                    std::thread::spawn(move || {
                        for line in BufReader::new(s).lines().map_while(Result::ok) {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if let Ok(mut buf) = stderr_tail_bg.lock() {
                                if buf.len() >= 30 {
                                    buf.pop_front();
                                }
                                buf.push_back(trimmed.to_string());
                            }
                        }
                    })
                });

                let (tx, rx) = std::sync::mpsc::channel::<String>();
                let stdout_handle = stdout.map(|s| {
                    std::thread::spawn(move || {
                        for line in BufReader::new(s).lines().map_while(Result::ok) {
                            if tx.send(line).is_err() {
                                break;
                            }
                        }
                    })
                });

                let mut trainer_error: Option<String> = None;
                let mut cancelled = false;
                loop {
                    if cancel_flag.load(Ordering::SeqCst) {
                        cancelled = true;
                        let _ = child.kill();
                        break;
                    }
                    match rx.recv_timeout(Duration::from_millis(250)) {
                        Ok(line) => {
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                                let stage = val
                                    .get("stage")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("training");
                                let pct = val
                                    .get("percent")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0)
                                    .min(100) as u8;
                                let msg = val
                                    .get("message")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let clips = val
                                    .get("clips_count")
                                    .and_then(|v| v.as_u64())
                                    .map(|n| n as usize);
                                let audio_min = val
                                    .get("audio_seconds")
                                    .and_then(|v| v.as_f64())
                                    .map(|s| ((s / 60.0) * 10.0).round() as f32 / 10.0);
                                let cur_ep = val
                                    .get("current_epoch")
                                    .and_then(|v| v.as_u64())
                                    .map(|n| n as usize);
                                let tot_ep = val
                                    .get("total_epochs")
                                    .and_then(|v| v.as_u64())
                                    .map(|n| n as usize);
                                if stage == "error" {
                                    trainer_error = Some(if !msg.is_empty() {
                                        msg.clone()
                                    } else {
                                        val.get("error")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("Error entrenando LoRA")
                                            .to_string()
                                    });
                                }
                                app_clone.update_lora_job(&job_id_clone, |j| {
                                    j.stage = stage.to_string();
                                    if !msg.is_empty() {
                                        j.phase = msg;
                                    }
                                    if stage != "error" {
                                        j.percent = pct.max(j.percent);
                                    }
                                    if clips.is_some() {
                                        j.clips_count = clips;
                                    }
                                    if audio_min.is_some() {
                                        j.audio_minutes = audio_min;
                                    }
                                    if cur_ep.is_some() {
                                        j.current_epoch = cur_ep;
                                    }
                                    if tot_ep.is_some() {
                                        j.total_epochs = tot_ep;
                                    }
                                });
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if let Ok(Some(_)) = child.try_wait() {
                                break;
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }

                let status = child.wait().map_err(|e| {
                    DomainError::Adapter(format!("Error esperando proceso LoRA: {e}"))
                })?;
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }

                if cancelled {
                    app_clone.update_lora_job(&job_id_clone, |j| {
                        j.status = JobStatus::Cancelled;
                        j.stage = "cancelled".to_string();
                        j.phase = "Entrenamiento cancelado".to_string();
                    });
                    return Ok(());
                }

                let sf_path = out_dir.join("adapter_model.safetensors");
                if !status.success() || trainer_error.is_some() || !sf_path.is_file() {
                    let tail = stderr_tail
                        .lock()
                        .ok()
                        .filter(|b| !b.is_empty())
                        .map(|b| b.iter().cloned().collect::<Vec<_>>().join(" // "))
                        .unwrap_or_default();
                    let err_msg = trainer_error.unwrap_or_else(|| {
                        if tail.is_empty() {
                            format!("Entrenador LoRA finalizó con código {status}")
                        } else {
                            format!("Entrenador LoRA falló: {tail}")
                        }
                    });
                    return Err(DomainError::Adapter(err_msg));
                }

                let out_str = out_dir.to_string_lossy().into_owned();
                app_clone.repo.set_voice_lora(&voice.id, Some(&out_str))?;
                app_clone.update_lora_job(&job_id_clone, |j| {
                    j.status = JobStatus::Completed;
                    j.stage = "done".to_string();
                    j.percent = 100;
                    j.adapter_path = Some(out_str);
                });
                Ok(())
            })();

            if let Err(err) = run_res {
                app_clone.update_lora_job(&job_id_clone, |j| {
                    j.status = JobStatus::Failed;
                    j.stage = "error".to_string();
                    j.phase = "Error entrenando LoRA".to_string();
                    j.error = Some(err.to_string());
                });
            }
            if let Ok(mut cguard) = app_clone.lora_cancellers.lock() {
                cguard.remove(&job_id_clone);
            }
        });

        Ok(job)
    }
}
