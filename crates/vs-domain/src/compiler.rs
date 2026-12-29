use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::playbook::Playbook;
use crate::script::{
    Emotion, EngineId, Pace, Reaction, ReactionPlacement, ReactionType, ScriptWarning, VoiceScript,
    VoiceSpec,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct VoiceLookupEntry {
    pub id: String,
    pub ref_audio: Option<String>,
    pub ref_text: Option<String>,
    pub ref_sha256: Option<String>,
    pub instruct: Option<String>,
    pub language: Option<String>,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct EngineControls {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruct: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo_vector: Option<[f32; 8]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emo_alpha: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reaction_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_reactions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RenderCallMeta {
    pub emotion: Emotion,
    pub intensity: f32,
    pub pace: Pace,
    pub whisper: bool,
    pub emphasis_words: Vec<String>,
    pub reactions: Vec<Reaction>,
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RenderCall {
    pub index: usize,
    pub engine: EngineId,
    pub text_plain: String,
    pub compiled_text: String,
    pub instruct: Option<String>,
    pub pause_after_ms: u32,
    pub effective_voice: VoiceSpec,
    pub cache_key: String,
    pub engine_controls: EngineControls,
    pub meta: RenderCallMeta,
    pub compile_warnings: Vec<ScriptWarning>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RenderPlan {
    pub version: String,
    pub title: String,
    pub niche: String,
    pub niche_name: String,
    pub engine: EngineId,
    pub api_engine: String,
    pub engine_display: String,
    pub voice: VoiceSpec,
    pub language: String,
    pub target_wpm: [f32; 2],
    pub loudness_lufs: f32,
    pub true_peak_db: f32,
    pub delivery_brief: String,
    pub warnings: Vec<ScriptWarning>,
    pub calls: Vec<RenderCall>,
}

#[derive(Debug, Clone, Copy)]
struct EngineCapabilities {
    supports_instruct: bool,
    whisper_via_instruct: bool,
    graded_emotion: bool,
    // CRITICAL INVARIANT: markup MUST BE FALSE for Voxcpm2 and Omnivoice (and direct engines)
    // so [emphasis], [slow], [fast] are NEVER emitted into compiled_text!
    markup: bool,
}

fn capabilities_for(engine: EngineId) -> EngineCapabilities {
    match engine {
        EngineId::Qwen3Tts => EngineCapabilities {
            supports_instruct: false,
            whisper_via_instruct: false,
            graded_emotion: false,
            markup: false,
        },
        EngineId::Voxcpm2 => EngineCapabilities {
            supports_instruct: true,
            whisper_via_instruct: true,
            graded_emotion: false,
            markup: false,
        },
        EngineId::Omnivoice => EngineCapabilities {
            supports_instruct: true, // omnivoice.cpp supports --instruct natively
            whisper_via_instruct: true,
            graded_emotion: false,
            markup: false,
        },
        EngineId::Cosyvoice3 => EngineCapabilities {
            supports_instruct: true,
            whisper_via_instruct: true,
            graded_emotion: false,
            markup: false,
        },
        EngineId::Indextts2 => EngineCapabilities {
            supports_instruct: false,
            whisper_via_instruct: false,
            graded_emotion: true,
            markup: false,
        },
    }
}

fn native_reaction_token(engine: EngineId, kind: ReactionType) -> Option<&'static str> {
    match (engine, kind) {
        (EngineId::Cosyvoice3, ReactionType::Breath) => Some("[breath]"),
        (EngineId::Cosyvoice3, ReactionType::Laugh) => Some("[laughter]"),
        (EngineId::Omnivoice, ReactionType::Sigh) => Some("[sigh]"),
        (EngineId::Omnivoice, ReactionType::Laugh) => Some("[laughter]"),
        _ => None,
    }
}

fn truncate_instruct_260(joined: &str) -> String {
    if joined.chars().count() <= 260 {
        return joined.to_string();
    }
    let truncated: String = joined.chars().take(260).collect();
    if let Some(comma) = truncated.rfind(',') {
        if comma >= 120 {
            return truncated[..comma].trim_end().to_string();
        }
    }
    truncated.trim_end().to_string()
}

pub fn build_direction_instruct(
    emotion: Emotion,
    intensity: f32,
    pace: Pace,
    whisper: bool,
    segment_direction: Option<&str>,
    voice_instruct: Option<&str>,
    default_direction: Option<&str>,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();

    if whisper {
        parts.push("whispering in a hushed voice".to_string());
    }
    match pace {
        Pace::Slow => parts.push("speaking slowly with a deliberate pace".to_string()),
        Pace::Fast => parts.push("speaking quickly with a fast, energetic pace".to_string()),
        Pace::Normal => {}
    }

    let emo_phrase = emotion.english_phrase();
    if !emo_phrase.is_empty() {
        if intensity >= 0.85 {
            parts.push(format!("very {emo_phrase}"));
        } else {
            parts.push(emo_phrase.to_string());
        }
    }

    if let Some(dir) = segment_direction {
        let cleaned = dir.trim().trim_end_matches('.');
        if !cleaned.is_empty() {
            parts.push(cleaned.to_string());
        }
    }

    if let Some(vi) = voice_instruct {
        let cleaned = vi.trim().trim_end_matches('.');
        if !cleaned.is_empty() {
            parts.push(cleaned.to_string());
        }
    }

    if let Some(def) = default_direction {
        let cleaned = def.trim().trim_end_matches('.');
        if !cleaned.is_empty() {
            parts.push(cleaned.to_string());
        }
    }

    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for part in parts {
        let key = part.to_lowercase();
        if !key.is_empty() && seen.insert(key) {
            unique.push(part);
        }
    }

    if unique.is_empty() {
        None
    } else {
        Some(truncate_instruct_260(&unique.join(", ")))
    }
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// IndexTTS 2.5 8-dim order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
fn indextts_emotion_controls(
    emotion: Emotion,
    intensity: f32,
) -> (Option<[f32; 8]>, Option<String>, Option<f32>) {
    let scale = intensity.clamp(0.05, 1.0);
    let mut vec8 = [0.0f32; 8];
    let is_vec = match emotion {
        Emotion::Neutral => return (None, None, None),
        Emotion::Happy => {
            vec8[0] = round3(scale);
            true
        }
        Emotion::Angry => {
            vec8[1] = round3(scale);
            true
        }
        Emotion::Sad => {
            vec8[2] = round3(scale);
            true
        }
        Emotion::Afraid => {
            vec8[3] = round3(scale);
            true
        }
        Emotion::Disgusted => {
            vec8[4] = round3(scale);
            true
        }
        Emotion::Melancholic => {
            vec8[5] = round3(scale);
            true
        }
        Emotion::Surprised => {
            vec8[6] = round3(scale);
            true
        }
        Emotion::Calm => {
            vec8[7] = round3(scale);
            true
        }
        Emotion::Excited => {
            vec8[0] = round3((0.75 * scale).min(1.0));
            vec8[6] = round3((0.35 * scale).min(1.0));
            true
        }
        Emotion::Amused => {
            vec8[0] = round3((0.70 * scale).min(1.0));
            true
        }
        Emotion::Tense | Emotion::Mysterious | Emotion::Curious => false,
    };

    if is_vec {
        (Some(vec8), None, None)
    } else {
        let alpha = round3((0.2 + 0.4 * intensity.clamp(0.0, 1.0)).clamp(0.15, 0.60));
        (None, Some(emotion.english_phrase().to_string()), Some(alpha))
    }
}

fn resolve_effective_voice(
    script_voice: &VoiceSpec,
    segment_voice_id: Option<&str>,
    voices_lookup: &HashMap<String, VoiceLookupEntry>,
) -> (VoiceSpec, String) {
    let mut eff = script_voice.clone();
    let target_id = segment_voice_id
        .filter(|s| !s.trim().is_empty())
        .or(script_voice.profile_id.as_deref());

    let voice_fingerprint;
    if let Some(vid) = target_id {
        eff.profile_id = Some(vid.to_string());
        if let Some(entry) = voices_lookup.get(vid) {
            if segment_voice_id.is_some() || eff.ref_audio.is_none() {
                eff.ref_audio = entry.ref_audio.clone();
            }
            if segment_voice_id.is_some() || eff.ref_text.is_none() {
                eff.ref_text = entry.ref_text.clone();
            }
            if segment_voice_id.is_some() || eff.instruct.is_none() {
                eff.instruct = entry.instruct.clone();
            }
            if eff.seed.is_none() {
                eff.seed = entry.seed;
            }
            if let Some(sha) = &entry.ref_sha256 {
                voice_fingerprint = sha.clone();
            } else if let Some(ra) = &entry.ref_audio {
                voice_fingerprint = ra.clone();
            } else {
                voice_fingerprint = vid.to_string();
            }
        } else {
            voice_fingerprint = eff
                .ref_audio
                .clone()
                .unwrap_or_else(|| vid.to_string());
        }
    } else if let Some(ra) = &eff.ref_audio {
        voice_fingerprint = ra.clone();
    } else if let Some(pv) = &eff.preset_voice {
        voice_fingerprint = format!("preset:{pv}");
    } else {
        voice_fingerprint = "default".to_string();
    }

    (eff, voice_fingerprint)
}

fn compute_cache_key(
    engine: EngineId,
    compiled_text: &str,
    instruct: Option<&str>,
    controls: &EngineControls,
    voice_fingerprint: &str,
    ref_text: Option<&str>,
    seed: Option<i64>,
    language: &str,
) -> String {
    let payload = serde_json::json!({
        "engine": engine.as_str(),
        "compiled_text": compiled_text,
        "instruct": instruct,
        "emo_vector": controls.emo_vector,
        "emo_text": controls.emo_text,
        "emo_alpha": controls.emo_alpha,
        "voice": voice_fingerprint,
        "ref_text": ref_text,
        "seed": seed,
        "language": language,
    });
    let mut hasher = Sha256::new();
    hasher.update(payload.to_string().as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn compile_render_plan(
    script: &VoiceScript,
    playbook: &Playbook,
    engine_override: Option<EngineId>,
    voices_lookup: &HashMap<String, VoiceLookupEntry>,
) -> RenderPlan {
    let target_engine = engine_override.unwrap_or(script.engine);
    let caps = capabilities_for(target_engine);
    debug_assert!(
        !caps.markup,
        "Direct TTS engines must NEVER emit SSML-lite [emphasis]/[slow]/[fast] tags"
    );

    let mut all_warnings = script.warnings.clone();
    let total = script.segments.len();
    let mut calls = Vec::with_capacity(total);

    for seg in &script.segments {
        let mut seg_warnings = Vec::new();
        let (eff_voice, voice_fp) =
            resolve_effective_voice(&script.voice, seg.voice_id.as_deref(), voices_lookup);

        let mut whisper_active = seg.whisper;
        let instruct = if caps.supports_instruct {
            build_direction_instruct(
                seg.emotion,
                seg.intensity,
                seg.pace,
                whisper_active,
                seg.direction.as_deref(),
                eff_voice.instruct.as_deref(),
                Some(&playbook.default_direction_en),
            )
        } else {
            if whisper_active && !caps.whisper_via_instruct {
                seg_warnings.push(ScriptWarning {
                    segment: seg.id,
                    code: "whisper_unsupported".to_string(),
                    message: format!(
                        "{} no acepta susurro inline; se omite.",
                        target_engine.display_name()
                    ),
                });
                whisper_active = false;
            }
            None
        };

        let (emo_vector, emo_text, emo_alpha) = if caps.graded_emotion {
            indextts_emotion_controls(seg.emotion, seg.intensity)
        } else {
            (None, None, None)
        };

        // Start from 100% clean natural prose — ZERO [emphasis], [slow], or [fast] tags!
        let mut compiled_text = seg.text.clone();
        let mut reaction_tags = Vec::new();
        let mut dropped_reactions = Vec::new();

        for reaction in &seg.reactions {
            if let Some(tag) = native_reaction_token(target_engine, reaction.kind) {
                match reaction.placement {
                    ReactionPlacement::Start => {
                        compiled_text = format!("{tag} {compiled_text}");
                    }
                    ReactionPlacement::End => {
                        compiled_text = format!("{compiled_text} {tag}");
                    }
                }
                reaction_tags.push(tag.to_string());
            } else {
                dropped_reactions.push(reaction.kind.as_str().to_string());
                seg_warnings.push(ScriptWarning {
                    segment: seg.id,
                    code: "reaction_unsupported".to_string(),
                    message: format!(
                        "Reacción '{}' no soportada nativamente por {}; se omite.",
                        reaction.kind.as_str(),
                        target_engine.display_name()
                    ),
                });
            }
        }

        let controls = EngineControls {
            instruct: instruct.clone(),
            emo_vector,
            emo_text,
            emo_alpha,
            reaction_tags,
            dropped_reactions,
        };

        let cache_key = compute_cache_key(
            target_engine,
            &compiled_text,
            instruct.as_deref(),
            &controls,
            &voice_fp,
            eff_voice.ref_text.as_deref(),
            eff_voice.seed,
            &eff_voice.language,
        );

        all_warnings.extend(seg_warnings.clone());

        calls.push(RenderCall {
            index: seg.id,
            engine: target_engine,
            text_plain: seg.text.clone(),
            compiled_text,
            instruct,
            pause_after_ms: if seg.id == total { 0 } else { seg.pause_after_ms },
            effective_voice: eff_voice,
            cache_key,
            engine_controls: controls,
            meta: RenderCallMeta {
                emotion: seg.emotion,
                intensity: seg.intensity,
                pace: seg.pace,
                whisper: whisper_active,
                emphasis_words: seg.emphasis_words.clone(),
                reactions: seg.reactions.clone(),
                direction: seg.direction.clone(),
                voice_id: seg.voice_id.clone(),
                speaker: seg.speaker.clone(),
            },
            compile_warnings: seg_warnings,
        });
    }

    RenderPlan {
        version: "1.0".to_string(),
        title: script.title.clone(),
        niche: script.niche.clone(),
        niche_name: script.niche_name.clone(),
        engine: target_engine,
        api_engine: target_engine.api_id().to_string(),
        engine_display: target_engine.display_name().to_string(),
        voice: script.voice.clone(),
        language: script.voice.language.clone(),
        target_wpm: script.target_wpm,
        loudness_lufs: script.loudness_lufs,
        true_peak_db: script.true_peak_db,
        delivery_brief: script.delivery_brief.clone(),
        warnings: all_warnings,
        calls,
    }
}
