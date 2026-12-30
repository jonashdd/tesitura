use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use serde::Deserialize;
use vs_domain::audio_prep::read_wav_mono_f32;
use vs_domain::error::DomainError;
use vs_domain::ports::{CaptionSegment, VramGovernorPort, WordAlignerPort, WordTimestamp};
use vs_domain::text::strip_accents_lower;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct FasterWhisperConfig {
    python_path: PathBuf,
    model_snapshot: PathBuf,
    governor: Option<Arc<dyn VramGovernorPort>>,
}

pub struct WhisperAligner {
    faster_whisper: Option<FasterWhisperConfig>,
}

#[derive(Debug, Deserialize)]
struct PyWordTs {
    word: String,
    start: f64,
    end: f64,
}

fn clean_token_for_match(tok: &str) -> String {
    let stripped = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '%');
    strip_accents_lower(stripped)
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

impl WhisperAligner {
    pub fn proportional() -> Self {
        Self {
            faster_whisper: None,
        }
    }

    pub fn with_faster_whisper(
        python_path: PathBuf,
        model_snapshot: PathBuf,
        governor: Option<Arc<dyn VramGovernorPort>>,
    ) -> Self {
        Self {
            faster_whisper: Some(FasterWhisperConfig {
                python_path,
                model_snapshot,
                governor,
            }),
        }
    }

    fn proportional_align(
        wav_path: &Path,
        text: &str,
        emphasis_set: &HashSet<String>,
        start_offset_sec: f64,
    ) -> Result<Vec<WordTimestamp>, DomainError> {
        let decoded = read_wav_mono_f32(wav_path)?;
        let duration = if decoded.sample_rate > 0 {
            decoded.samples.len() as f64 / decoded.sample_rate as f64
        } else {
            0.0
        };

        let tokens: Vec<&str> = text.split_whitespace().filter(|t| !t.is_empty()).collect();
        if tokens.is_empty() || duration <= 0.0 {
            return Ok(Vec::new());
        }

        let weights: Vec<f64> = tokens
            .iter()
            .map(|tok| {
                let alpha_len = tok.chars().filter(|c| c.is_alphanumeric()).count().max(1) as f64;
                let punct_bonus = if tok.ends_with(['.', '!', '?', '…']) {
                    2.5
                } else if tok.ends_with([',', ';', ':']) {
                    1.5
                } else {
                    0.0
                };
                alpha_len + punct_bonus
            })
            .collect();

        let total_weight: f64 = weights.iter().sum::<f64>().max(1.0);
        let mut cursor = start_offset_sec;
        let mut out = Vec::with_capacity(tokens.len());

        for (i, tok) in tokens.iter().enumerate() {
            let span = duration * (weights[i] / total_weight);
            let end = if i + 1 == tokens.len() {
                start_offset_sec + duration
            } else {
                cursor + span
            };
            let key = clean_token_for_match(tok);
            let is_emph = !key.is_empty() && emphasis_set.contains(&key);
            out.push(WordTimestamp {
                word: (*tok).to_string(),
                start: round4(cursor),
                end: round4(end),
                emphasis: is_emph,
            });
            cursor = end;
        }

        Ok(out)
    }

    fn try_faster_whisper(
        cfg: &FasterWhisperConfig,
        wav_path: &Path,
        emphasis_set: &HashSet<String>,
        start_offset_sec: f64,
    ) -> Result<Vec<WordTimestamp>, DomainError> {
        // faster-whisper runs with device="cpu", compute_type="int8" (0 MB VRAM);
        // never acquire a GPU VRAM lease here or warm TTS sidecars get evicted.
        let _ = &cfg.governor;

        let script = r#"import json, sys
from faster_whisper import WhisperModel
model_path, wav_path = sys.argv[1], sys.argv[2]
model = WhisperModel(model_path, device="cpu", compute_type="int8")
segments, _ = model.transcribe(wav_path, word_timestamps=True, vad_filter=False)
words = []
for s in segments:
    for w in (s.words or []):
        tok = w.word.strip()
        if tok:
            words.append({"word": tok, "start": float(w.start), "end": float(w.end)})
print(json.dumps(words, ensure_ascii=False))
"#;
        let mut cmd = Command::new(&cfg.python_path);
        cmd.arg("-c")
            .arg(script)
            .arg(&cfg.model_snapshot)
            .arg(wav_path);

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let out = cmd
            .output()
            .map_err(|e| DomainError::Adapter(format!("Error ejecutando faster-whisper: {e}")))?;
        if !out.status.success() {
            return Err(DomainError::Adapter(
                String::from_utf8_lossy(&out.stderr).into_owned(),
            ));
        }

        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .rev()
            .find(|l| l.trim_start().starts_with('['))
            .ok_or_else(|| DomainError::Adapter("Salida JSON vacía de faster-whisper".into()))?;
        let raw_words: Vec<PyWordTs> =
            serde_json::from_str(line).map_err(|e| DomainError::Adapter(e.to_string()))?;
        if raw_words.is_empty() {
            return Err(DomainError::Adapter("faster-whisper devolvió 0 palabras".into()));
        }

        Ok(raw_words
            .into_iter()
            .map(|w| {
                let key = clean_token_for_match(&w.word);
                let is_emph = !key.is_empty() && emphasis_set.contains(&key);
                WordTimestamp {
                    word: w.word,
                    start: round4(start_offset_sec + w.start),
                    end: round4(start_offset_sec + w.end),
                    emphasis: is_emph,
                }
            })
            .collect())
    }
}

impl WordAlignerPort for WhisperAligner {
    fn align_segment(
        &self,
        wav_path: &Path,
        text: &str,
        emphasis_words: &[String],
        start_offset_sec: f64,
    ) -> Result<Vec<WordTimestamp>, DomainError> {
        let emphasis_set: HashSet<String> = emphasis_words
            .iter()
            .map(|w| clean_token_for_match(w))
            .filter(|s| !s.is_empty())
            .collect();

        if let Some(cfg) = &self.faster_whisper {
            if cfg.python_path.is_file() && cfg.model_snapshot.is_dir() {
                if let Ok(aligned) =
                    Self::try_faster_whisper(cfg, wav_path, &emphasis_set, start_offset_sec)
                {
                    return Ok(aligned);
                }
            }
        }

        Self::proportional_align(wav_path, text, &emphasis_set, start_offset_sec)
    }
}

fn normalize_whisper_lang(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase().replace('_', "-");
    if trimmed.is_empty() || trimmed == "auto" {
        return String::new();
    }
    match trimmed.split('-').next().unwrap_or("") {
        "es" | "spanish" | "espanol" => "es".to_string(),
        "en" | "english" => "en".to_string(),
        "fr" | "french" => "fr".to_string(),
        "pt" | "portuguese" => "pt".to_string(),
        "de" | "german" => "de".to_string(),
        "it" | "italian" => "it".to_string(),
        "ja" | "jp" | "japanese" => "ja".to_string(),
        "ko" | "kr" | "korean" => "ko".to_string(),
        "zh" | "chinese" => "zh".to_string(),
        "ru" | "russian" => "ru".to_string(),
        other if other.len() == 2 => other.to_string(),
        _ => String::new(),
    }
}

#[derive(Debug, Deserialize)]
struct PyTranscriptOut {
    text: String,
}

/// Runs a zero-VRAM CPU `int8` one-shot `faster-whisper` transcription (`beam_size=3`)
/// on a voice reference WAV so uploaded voices and style clips automatically get exact
/// ICL prosody transcripts. Gracefully falls back to `Ok("")` if `faster-whisper` is unavailable.
pub fn transcribe_reference_wav(
    runtime_python: &Path,
    whisper_model_dir: &Path,
    wav_path: &Path,
    language: &str,
) -> Result<String, DomainError> {
    if !runtime_python.is_file() || !whisper_model_dir.is_dir() || !wav_path.is_file() {
        return Ok(String::new());
    }

    let lang_arg = normalize_whisper_lang(language);
    let script = r#"import json, sys
from faster_whisper import WhisperModel
model_dir, wav_path, lang = sys.argv[1], sys.argv[2], sys.argv[3]
model = WhisperModel(model_dir, device="cpu", compute_type="int8")
kw = {"beam_size": 3, "vad_filter": False}
if lang:
    kw["language"] = lang
segments, _ = model.transcribe(wav_path, **kw)
text = " ".join(s.text.strip() for s in segments if getattr(s, "text", None) and s.text.strip()).strip()
print(json.dumps({"text": text}, ensure_ascii=False))
"#;

    let mut cmd = Command::new(runtime_python);
    cmd.arg("-c")
        .arg(script)
        .arg(whisper_model_dir)
        .arg(wav_path)
        .arg(&lang_arg);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = match cmd.output() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("[vs-adapters] faster-whisper auto-ICL no disponible: {err}");
            return Ok(String::new());
        }
    };

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!(
            "[vs-adapters] faster-whisper auto-ICL fallo ({}): {}",
            out.status,
            stderr.trim()
        );
        return Ok(String::new());
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(line) = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
    else {
        return Ok(String::new());
    };

    match serde_json::from_str::<PyTranscriptOut>(line) {
        Ok(parsed) => Ok(parsed.text.trim().to_string()),
        Err(err) => {
            eprintln!("[vs-adapters] faster-whisper auto-ICL JSON invalido: {err}");
            Ok(String::new())
        }
    }
}

/// Aligns clean readable display tokens in each `CaptionSegment` monotonically onto
/// detected Whisper word timestamps (0 VRAM CPU pass output), keeping original readable
/// punctuation, currency symbols, abbreviations, and `emphasis` flags intact.
pub fn apply_whisper_words_to_segments(
    segments: &mut [CaptionSegment],
    raw_words: &[(String, f64, f64)],
) -> bool {
    if raw_words.is_empty() || segments.is_empty() {
        return false;
    }

    let mut cursor = 0usize;
    let mut aligned_any = false;

    for seg in segments.iter_mut() {
        let seg_start = seg.start;
        let seg_end = seg.end.max(seg_start + 0.05);

        while cursor < raw_words.len() {
            let mid = (raw_words[cursor].1 + raw_words[cursor].2) * 0.5;
            if mid < seg_start - 0.14 {
                cursor += 1;
            } else {
                break;
            }
        }
        let slice_start = cursor;
        while cursor < raw_words.len() {
            let mid = (raw_words[cursor].1 + raw_words[cursor].2) * 0.5;
            if mid <= seg_end + 0.14 {
                cursor += 1;
            } else {
                break;
            }
        }
        let w_slice = &raw_words[slice_start..cursor];
        if w_slice.is_empty() {
            continue;
        }

        let display_tokens: Vec<&str> = seg
            .text
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .collect();
        if display_tokens.is_empty() {
            continue;
        }

        let old_emph: HashSet<String> = seg
            .words
            .iter()
            .filter(|w| w.emphasis)
            .map(|w| clean_token_for_match(&w.word))
            .filter(|s| !s.is_empty())
            .collect();

        let dn = display_tokens.len();
        let wn = w_slice.len();
        let mut new_words: Vec<WordTimestamp> = Vec::with_capacity(dn);

        // Anchor monotonic display tokens onto matching Whisper words, interpolating gaps smoothly.
        let mut anchors: Vec<Option<usize>> = vec![None; dn];
        let mut w_pos = 0usize;
        for (di, tok) in display_tokens.iter().enumerate() {
            let d_key = clean_token_for_match(tok);
            if d_key.is_empty() {
                continue;
            }
            let max_look = (w_pos + 6).min(wn);
            let mut found = None;
            for wi in w_pos..max_look {
                let w_key = clean_token_for_match(&w_slice[wi].0);
                if !w_key.is_empty()
                    && (w_key == d_key
                        || (d_key.len() >= 4 && w_key.starts_with(&d_key[..4]))
                        || (w_key.len() >= 4 && d_key.starts_with(&w_key[..4])))
                {
                    found = Some(wi);
                    break;
                }
            }
            if let Some(wi) = found {
                anchors[di] = Some(wi);
                w_pos = wi + 1;
            }
        }

        let mut last_end = seg_start;
        let mut di = 0usize;
        while di < dn {
            if let Some(wi) = anchors[di] {
                let s = w_slice[wi].1.max(last_end).clamp(seg_start, seg_end);
                let e = w_slice[wi].2.max(s + 0.02).clamp(s, seg_end);
                let key = clean_token_for_match(display_tokens[di]);
                new_words.push(WordTimestamp {
                    word: display_tokens[di].to_string(),
                    start: round4(s),
                    end: round4(e),
                    emphasis: !key.is_empty() && old_emph.contains(&key),
                });
                last_end = e;
                di += 1;
            } else {
                // Find next anchored display token to bound the unanchored run cleanly.
                let mut next_di = di + 1;
                while next_di < dn && anchors[next_di].is_none() {
                    next_di += 1;
                }
                let run_end_t = if next_di < dn {
                    let next_wi = anchors[next_di].unwrap();
                    w_slice[next_wi].1.max(last_end).min(seg_end)
                } else {
                    w_slice[wn - 1].2.max(last_end).min(seg_end)
                };
                let count = (next_di - di) as f64;
                let span = (run_end_t - last_end).max(0.02 * count);
                let step = span / count;
                for k in 0..(next_di - di) {
                    let s = (last_end + (k as f64) * step).clamp(seg_start, seg_end);
                    let e = (s + step).max(s + 0.01).clamp(s, seg_end);
                    let tok = display_tokens[di + k];
                    let key = clean_token_for_match(tok);
                    new_words.push(WordTimestamp {
                        word: tok.to_string(),
                        start: round4(s),
                        end: round4(e),
                        emphasis: !key.is_empty() && old_emph.contains(&key),
                    });
                }
                last_end = new_words.last().map(|w| w.end).unwrap_or(last_end);
                di = next_di;
            }
        }

        if let Some(last) = new_words.last_mut() {
            if last.end < seg_end && (seg_end - last.end) <= 0.35 {
                last.end = round4(seg_end);
            }
        }
        seg.words = new_words;
        aligned_any = true;
    }

    aligned_any
}

/// Runs ONE zero-VRAM CPU `int8` `faster-whisper` pass over the mastered `narration.wav`
/// and maps exact word timestamps back onto `CaptionSegment`s while keeping readable text.
/// Gracefully returns `Ok(false)` when Whisper is missing or emits zero words.
pub fn align_mastered_captions_cpu(
    runtime_python: &Path,
    whisper_model_dir: &Path,
    mastered_wav: &Path,
    language: &str,
    segments: &mut [CaptionSegment],
) -> Result<bool, DomainError> {
    if !runtime_python.is_file() || !whisper_model_dir.is_dir() || !mastered_wav.is_file() {
        return Ok(false);
    }

    let lang_arg = normalize_whisper_lang(language);
    let script = r#"import json, sys
from faster_whisper import WhisperModel
model_dir, wav_path, lang = sys.argv[1], sys.argv[2], sys.argv[3]
model = WhisperModel(model_dir, device="cpu", compute_type="int8")
kw = {"beam_size": 1, "word_timestamps": True, "vad_filter": False}
if lang:
    kw["language"] = lang
segs, _ = model.transcribe(wav_path, **kw)
words = []
for s in segs:
    for w in (s.words or []):
        tok = w.word.strip()
        if tok:
            words.append({"word": tok, "start": float(w.start), "end": float(w.end)})
print(json.dumps(words, ensure_ascii=False))
"#;

    let mut cmd = Command::new(runtime_python);
    cmd.arg("-c")
        .arg(script)
        .arg(whisper_model_dir)
        .arg(mastered_wav)
        .arg(&lang_arg);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = match cmd.output() {
        Ok(o) => o,
        Err(err) => {
            eprintln!("[vs-adapters] faster-whisper karaoke no disponible: {err}");
            return Ok(false);
        }
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!(
            "[vs-adapters] faster-whisper karaoke fallo ({}): {}",
            out.status,
            stderr.trim()
        );
        return Ok(false);
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(line) = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('['))
    else {
        return Ok(false);
    };

    let parsed: Vec<PyWordTs> = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => return Ok(false),
    };
    let tuples: Vec<(String, f64, f64)> = parsed
        .into_iter()
        .map(|w| (w.word, w.start, w.end))
        .collect();
    Ok(apply_whisper_words_to_segments(segments, &tuples))
}
