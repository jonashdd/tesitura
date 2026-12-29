use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::DomainError;
use crate::playbook::Playbook;
use crate::text::{count_words, filter_emphasis};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Emotion {
    Neutral,
    Calm,
    Happy,
    Angry,
    Sad,
    Afraid,
    Disgusted,
    Melancholic,
    Surprised,
    Tense,
    Mysterious,
    Curious,
    Excited,
    Amused,
}

impl Emotion {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Calm => "calm",
            Self::Happy => "happy",
            Self::Angry => "angry",
            Self::Sad => "sad",
            Self::Afraid => "afraid",
            Self::Disgusted => "disgusted",
            Self::Melancholic => "melancholic",
            Self::Surprised => "surprised",
            Self::Tense => "tense",
            Self::Mysterious => "mysterious",
            Self::Curious => "curious",
            Self::Excited => "excited",
            Self::Amused => "amused",
        }
    }

    pub fn english_phrase(&self) -> &'static str {
        match self {
            Self::Neutral => "",
            Self::Calm => "calm and composed",
            Self::Happy => "happy and warm",
            Self::Angry => "angry and forceful",
            Self::Sad => "sad and heavy",
            Self::Afraid => "fearful and shaky",
            Self::Disgusted => "disgusted",
            Self::Melancholic => "melancholic and wistful",
            Self::Surprised => "surprised",
            Self::Tense => "tense and suspenseful",
            Self::Mysterious => "mysterious and secretive",
            Self::Curious => "curious and intrigued",
            Self::Excited => "excited and energetic",
            Self::Amused => "amused and playful",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Pace {
    Slow,
    Normal,
    Fast,
}

impl Pace {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Slow => "slow",
            Self::Normal => "normal",
            Self::Fast => "fast",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ReactionType {
    Breath,
    Sigh,
    Laugh,
}

impl ReactionType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Breath => "breath",
            Self::Sigh => "sigh",
            Self::Laugh => "laugh",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ReactionPlacement {
    Start,
    End,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct Reaction {
    #[serde(rename = "type")]
    pub kind: ReactionType,
    pub placement: ReactionPlacement,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum EngineId {
    Qwen3Tts,
    Voxcpm2,
    Omnivoice,
    Cosyvoice3,
    Indextts2,
}

impl EngineId {
    pub fn resolve_alias(raw: &str) -> Option<Self> {
        let compact: String = raw
            .trim()
            .to_ascii_lowercase()
            .chars()
            .filter(|c| !matches!(c, ' ' | '.' | '_' | '-'))
            .collect();
        match compact.as_str() {
            "qwen3" | "qwen3tts" | "qwen" => Some(Self::Qwen3Tts),
            "voxcpm" | "voxcpm2" => Some(Self::Voxcpm2),
            "omnivoice" | "omni" | "voicestudio" | "default" | "omnivoicecpp" => {
                Some(Self::Omnivoice)
            }
            "cosyvoice" | "cosyvoice3" => Some(Self::Cosyvoice3),
            "indextts" | "indextts2" | "indextts25" => Some(Self::Indextts2),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Qwen3Tts => "qwen3_tts",
            Self::Voxcpm2 => "voxcpm2",
            Self::Omnivoice => "omnivoice",
            Self::Cosyvoice3 => "cosyvoice3",
            Self::Indextts2 => "indextts2",
        }
    }

    pub fn api_id(&self) -> &'static str {
        match self {
            Self::Qwen3Tts => "qwen3_tts",
            Self::Voxcpm2 => "voxcpm2",
            Self::Omnivoice => "omnivoice",
            Self::Cosyvoice3 => "cosyvoice",
            Self::Indextts2 => "indextts2",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Qwen3Tts => "Qwen3-TTS 1.7B",
            Self::Voxcpm2 => "VoxCPM2",
            Self::Omnivoice => "OmniVoice",
            Self::Cosyvoice3 => "CosyVoice 3",
            Self::Indextts2 => "IndexTTS 2.5",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoiceSpec {
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub ref_audio: Option<String>,
    #[serde(default)]
    pub ref_text: Option<String>,
    #[serde(default)]
    pub preset_voice: Option<String>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub instruct: Option<String>,
}

impl Default for VoiceSpec {
    fn default() -> Self {
        Self {
            profile_id: None,
            ref_audio: None,
            ref_text: None,
            preset_voice: None,
            seed: None,
            language: default_lang(),
            instruct: None,
        }
    }
}

fn default_lang() -> String {
    "es".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScriptWarning {
    pub segment: usize,
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Segment {
    pub id: usize,
    pub text: String,
    pub emotion: Emotion,
    pub intensity: f32,
    pub pace: Pace,
    #[serde(default)]
    pub whisper: bool,
    #[serde(default)]
    pub emphasis_words: Vec<String>,
    pub pause_after_ms: u32,
    #[serde(default)]
    pub reactions: Vec<Reaction>,
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ScriptSourceMeta {
    pub word_count: usize,
    pub segment_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoiceScript {
    #[serde(default = "default_version")]
    pub version: String,
    pub title: String,
    pub niche: String,
    #[serde(default)]
    pub niche_name: String,
    #[serde(default)]
    pub niche_confidence: f32,
    #[serde(default)]
    pub niche_evidence: Vec<String>,
    #[serde(default)]
    pub niche_reason: String,
    #[serde(default)]
    pub narrative_arc: String,
    #[serde(default)]
    pub delivery_brief: String,
    pub engine: EngineId,
    #[serde(default)]
    pub voice: VoiceSpec,
    pub target_wpm: [f32; 2],
    pub loudness_lufs: f32,
    pub true_peak_db: f32,
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub warnings: Vec<ScriptWarning>,
    #[serde(default)]
    pub source: ScriptSourceMeta,
}

fn default_version() -> String {
    "1.0".to_string()
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn clean_opt_string(opt: &Option<String>, max_chars: usize) -> Option<String> {
    let raw = opt.as_deref()?;
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(truncate_chars(&collapsed, max_chars))
    }
}

pub fn validate_voice_script(
    script: &mut VoiceScript,
    playbook: &Playbook,
) -> Result<(), DomainError> {
    if script.segments.is_empty() {
        return Err(DomainError::Validation(
            "VoiceScript necesita al menos un segmento.".into(),
        ));
    }

    script.version = "1.0".to_string();
    let title_collapsed = script.title.split_whitespace().collect::<Vec<_>>().join(" ");
    script.title = if title_collapsed.is_empty() {
        "Sin título".to_string()
    } else {
        truncate_chars(&title_collapsed, 160)
    };

    script.niche = playbook.id.clone();
    script.niche_name = playbook.name.clone();
    script.niche_confidence = round3(script.niche_confidence.clamp(0.0, 1.0));
    script.niche_evidence = script
        .niche_evidence
        .iter()
        .map(|s| truncate_chars(s, 160))
        .take(8)
        .collect();
    script.niche_reason = truncate_chars(&script.niche_reason, 600);
    script.narrative_arc = truncate_chars(&script.narrative_arc, 400);
    if script.delivery_brief.trim().is_empty() {
        script.delivery_brief = truncate_chars(&playbook.delivery_brief, 600);
    } else {
        script.delivery_brief = truncate_chars(&script.delivery_brief, 600);
    }

    let lo = script.target_wpm[0].min(script.target_wpm[1]);
    let hi = script.target_wpm[0].max(script.target_wpm[1]);
    script.target_wpm = [round1(lo), round1(hi)];
    script.loudness_lufs = round2(script.loudness_lufs.clamp(-24.0, -8.0));
    script.true_peak_db = round2(script.true_peak_db.clamp(-6.0, 0.0));

    if script.voice.language.trim().is_empty() {
        script.voice.language = playbook.language_hint.clone();
    }
    script.voice.profile_id = clean_opt_string(&script.voice.profile_id, 120);
    script.voice.preset_voice = clean_opt_string(&script.voice.preset_voice, 120);
    script.voice.instruct = clean_opt_string(&script.voice.instruct, 260);

    let allowed_reactions: HashSet<&str> = playbook
        .allowed_reactions
        .iter()
        .map(|s| s.as_str())
        .collect();
    let total_segments = script.segments.len();
    let mut total_words = 0usize;

    for (idx, seg) in script.segments.iter_mut().enumerate() {
        let seg_num = idx + 1;
        seg.id = seg_num;
        let cleaned_text = seg.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned_text.is_empty() {
            return Err(DomainError::Validation(format!(
                "Segmento {seg_num} sin texto."
            )));
        }
        total_words += count_words(&cleaned_text);
        seg.text = cleaned_text;
        seg.intensity = round3(seg.intensity.clamp(0.0, 1.0));

        if seg.whisper && !playbook.allows_whisper {
            seg.whisper = false;
            script.warnings.push(ScriptWarning {
                segment: seg_num,
                code: "whisper_not_in_playbook".to_string(),
                message: "Susurro no permitido en este nicho; se omite.".to_string(),
            });
        }

        seg.emphasis_words = filter_emphasis(&seg.text, &seg.emphasis_words, 3);

        if seg_num == total_segments {
            seg.pause_after_ms = 0;
        } else {
            seg.pause_after_ms = seg
                .pause_after_ms
                .clamp(playbook.min_pause_ms, playbook.max_pause_ms);
        }

        let mut valid_reactions = Vec::new();
        for reaction in seg.reactions.drain(..) {
            if !allowed_reactions.contains(reaction.kind.as_str()) {
                script.warnings.push(ScriptWarning {
                    segment: seg_num,
                    code: "reaction_not_in_playbook".to_string(),
                    message: format!(
                        "Reacción '{}' no permitida en este nicho; se omite.",
                        reaction.kind.as_str()
                    ),
                });
                continue;
            }
            if !valid_reactions.contains(&reaction) {
                valid_reactions.push(reaction);
            }
        }
        seg.reactions = valid_reactions;
        seg.direction = clean_opt_string(&seg.direction, 180);
        seg.voice_id = clean_opt_string(&seg.voice_id, 120);
        seg.speaker = clean_opt_string(&seg.speaker, 80);
    }

    script.source = ScriptSourceMeta {
        word_count: total_words,
        segment_count: total_segments,
    };

    Ok(())
}
