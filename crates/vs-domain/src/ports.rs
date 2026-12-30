use std::collections::HashMap;
use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use crate::error::DomainError;
use crate::script::{Emotion, EngineId, Pace};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum VramLeaseOwner {
    TtsSidecar,
    Qwen3Sidecar,
    VoxCpm2Sidecar,
    AsrAligner,
    ExternalLlm,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VramStatus {
    pub total_mb: u64,
    pub used_mb: u64,
    pub free_mb: u64,
    pub active_owner: Option<VramLeaseOwner>,
    pub safe_for_voxcpm2: bool,
    pub warning: Option<String>,
    #[serde(default)]
    pub competing_apps: Vec<String>,
}

pub trait VramGovernorPort: Send + Sync {
    fn status(&self) -> Result<VramStatus, DomainError>;
    fn acquire(&self, owner: VramLeaseOwner) -> Result<VramStatus, DomainError>;
    fn evict_all(&self) -> Result<usize, DomainError>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SynthRequest {
    pub text: String,
    pub instruct: Option<String>,
    pub ref_audio: Option<PathBuf>,
    pub ref_text: Option<String>,
    #[serde(default)]
    pub anchor_ref_audio: Option<PathBuf>,
    #[serde(default)]
    pub style_key: Option<String>,
    #[serde(default)]
    pub lora_adapter_path: Option<PathBuf>,
    #[serde(default)]
    pub allow_rolling: bool,
    pub description: Option<String>,
    pub language: String,
    pub seed: Option<i64>,
    pub guidance_scale: Option<f64>,
    pub num_step: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub voxcpm_mode: Option<String>,
    #[serde(default)]
    pub denoise: bool,
}

impl Default for SynthRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            instruct: None,
            ref_audio: None,
            ref_text: None,
            anchor_ref_audio: None,
            style_key: None,
            lora_adapter_path: None,
            allow_rolling: false,
            description: None,
            language: "es".to_string(),
            seed: None,
            guidance_scale: Some(2.0),
            num_step: Some(10),
            temperature: None,
            top_p: None,
            voxcpm_mode: None,
            denoise: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SynthOutput {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration_sec: f32,
}

pub trait TtsEnginePort: Send + Sync {
    fn engine_id(&self) -> EngineId;
    fn is_available(&self) -> bool;
    fn supports_batch(&self) -> bool {
        false
    }
    fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError>;
    fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            out.push(self.synthesize(req)?);
        }
        Ok(out)
    }
    fn synthesize_continuous(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
        self.synthesize_batch(reqs)
    }
    fn design_voice_pack(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            out.push(self.synthesize(req)?);
        }
        Ok(out)
    }
    fn shutdown(&self) -> Result<(), DomainError>;
    fn prompt_cache_hits(&self) -> usize {
        0
    }
    fn rolling_hits(&self) -> usize {
        0
    }
    fn sdpa_kv_slice_patched(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub emphasis: bool,
}

pub trait WordAlignerPort: Send + Sync {
    fn align_segment(
        &self,
        wav_path: &Path,
        text: &str,
        emphasis_words: &[String],
        start_offset_sec: f64,
    ) -> Result<Vec<WordTimestamp>, DomainError>;
}

fn default_fade_ms() -> u32 {
    12
}

fn default_tempo_factor() -> f32 {
    1.0
}

fn default_master_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MasterSegmentInput {
    pub id: usize,
    pub wav_path: PathBuf,
    pub text: String,
    pub pause_after_ms: u32,
    pub emotion: Emotion,
    pub pace: Pace,
    pub whisper: bool,
    pub emphasis_words: Vec<String>,
    pub speaker: Option<String>,
    pub voice_id: Option<String>,
    #[serde(default)]
    pub gain_db: f32,
    #[serde(default = "default_fade_ms")]
    pub fade_ms: u32,
    #[serde(default = "default_tempo_factor")]
    pub tempo_factor: f32,
    #[serde(default)]
    pub intimate_eq: bool,
    #[serde(default)]
    pub pre_reaction_wav: Option<PathBuf>,
    #[serde(default)]
    pub has_explicit_pause: bool,
    #[serde(default)]
    pub dialogue_eq: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MasterRequest {
    pub title: String,
    pub language: String,
    pub segments: Vec<MasterSegmentInput>,
    pub out_dir: PathBuf,
    pub target_wpm: [f32; 2],
    pub target_lufs: f32,
    pub target_true_peak_db: f32,
    pub fit_wpm: bool,
    #[serde(default)]
    pub tempo_override: Option<f64>,
    #[serde(default = "default_master_enabled")]
    pub master_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoudnessMetrics {
    pub target_lufs: f32,
    pub target_true_peak_db: f32,
    pub before_lufs: f32,
    pub measured_lufs: f32,
    pub measured_true_peak_db: f32,
    pub measured_lra: f32,
    pub pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WpmMetrics {
    pub total: f32,
    pub speech: f32,
    pub initial_total: f32,
    pub target: [f32; 2],
    pub in_range: bool,
    pub speech_in_range: bool,
    pub fit_ratio: f32,
    pub fit_filter: Option<String>,
    pub fit_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaptionSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    pub text: String,
    pub emotion: Emotion,
    pub pace: Pace,
    pub whisper: bool,
    pub emphasis_words: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<String>,
    pub words: Vec<WordTimestamp>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaptionsDoc {
    pub title: String,
    pub language: String,
    pub duration: f64,
    pub source: String,
    pub segments: Vec<CaptionSegment>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MasterReport {
    pub title: String,
    pub language: String,
    pub words: usize,
    pub segments_count: usize,
    pub duration_seconds: f64,
    pub speech_seconds: f64,
    pub wpm: WpmMetrics,
    pub loudness: LoudnessMetrics,
    pub narration_path: PathBuf,
    pub raw_path: PathBuf,
    pub captions_path: PathBuf,
    pub report_path: PathBuf,
    pub captions: CaptionsDoc,
}

pub trait AudioMasterPort: Send + Sync {
    fn has_rubberband(&self) -> bool;
    fn master(
        &self,
        req: &MasterRequest,
        aligner: &dyn WordAlignerPort,
    ) -> Result<MasterReport, DomainError>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VoiceStyleClip {
    pub wav_path: String,
    pub ref_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoiceProfileRecord {
    pub id: String,
    pub name: String,
    pub source: String,
    pub ref_audio_path: String,
    pub ref_text: Option<String>,
    pub description: Option<String>,
    pub instruct: Option<String>,
    pub language: String,
    pub seed: Option<i64>,
    pub created_at: String,
    #[serde(default)]
    pub styles: HashMap<String, VoiceStyleClip>,
    #[serde(default)]
    pub reactions: HashMap<String, String>,
    #[serde(default)]
    pub lora_adapter_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VoicePatch {
    pub name: Option<String>,
    pub language: Option<String>,
    pub description: Option<Option<String>>,
    pub instruct: Option<Option<String>>,
    pub ref_text: Option<Option<String>>,
}

fn default_speech_engine() -> String {
    "voxcpm2".to_string()
}

fn default_speech_accent() -> String {
    "auto".to_string()
}

fn default_speech_quality_mode() -> String {
    "studio".to_string()
}

fn default_speech_guidance_scale() -> f32 {
    2.1
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpeechRecord {
    pub id: String,
    pub title: String,
    pub raw_tagged_text: String,
    pub voice_id: String,
    #[serde(default = "default_speech_engine")]
    pub engine: String,
    pub niche: String,
    #[serde(default = "default_speech_accent")]
    pub accent: String,
    #[serde(default = "default_speech_quality_mode")]
    pub quality_mode: String,
    #[serde(default = "default_speech_guidance_scale")]
    pub guidance_scale: f32,
    pub stability: f32,
    pub similarity: f32,
    pub speed: f32,
    pub seed: Option<i64>,
    pub master_enabled: bool,
    pub audio_path: String,
    pub captions_path: String,
    pub duration_seconds: f64,
    pub wpm: f32,
    pub lufs: f32,
    pub phrases_json: String,
    pub created_at: String,
}

pub trait ProjectRepositoryPort: Send + Sync {
    fn bootstrap_voices(&self) -> Result<usize, DomainError>;
    fn list_voices(&self) -> Result<Vec<VoiceProfileRecord>, DomainError>;
    fn get_voice(&self, id: &str) -> Result<Option<VoiceProfileRecord>, DomainError>;
    fn upsert_voice(&self, voice: &VoiceProfileRecord) -> Result<(), DomainError>;
    fn update_voice(
        &self,
        id: &str,
        patch: &VoicePatch,
    ) -> Result<Option<VoiceProfileRecord>, DomainError>;
    fn delete_voice(&self, id: &str) -> Result<Option<VoiceProfileRecord>, DomainError>;
    fn upsert_voice_style(
        &self,
        voice_id: &str,
        style_key: &str,
        clip: &VoiceStyleClip,
    ) -> Result<(), DomainError>;
    fn delete_voice_style(&self, voice_id: &str, style_key: &str) -> Result<(), DomainError>;
    fn upsert_voice_reaction(
        &self,
        voice_id: &str,
        reaction_key: &str,
        wav_path: &str,
    ) -> Result<(), DomainError>;
    fn delete_voice_reaction(&self, voice_id: &str, reaction_key: &str) -> Result<(), DomainError>;
    fn set_voice_lora(&self, voice_id: &str, lora_path: Option<&str>) -> Result<(), DomainError>;

    fn save_speech(&self, speech: &SpeechRecord) -> Result<SpeechRecord, DomainError>;
    fn update_speech(&self, speech: &SpeechRecord) -> Result<SpeechRecord, DomainError>;
    fn list_speeches(&self) -> Result<Vec<SpeechRecord>, DomainError>;
    fn get_speech(&self, id: &str) -> Result<Option<SpeechRecord>, DomainError>;
    fn delete_speech(&self, id: &str) -> Result<bool, DomainError>;
}
