use crate::ports::CaptionsDoc;

fn secs_to_ms_clamped(sec: f64) -> u64 {
    if !sec.is_finite() || sec <= 0.0 {
        return 0;
    }
    (sec * 1000.0).round() as u64
}

fn format_timestamp(total_ms: u64, ms_sep: char) -> String {
    let ms = total_ms % 1000;
    let total_sec = total_ms / 1000;
    let secs = total_sec % 60;
    let total_min = total_sec / 60;
    let mins = total_min % 60;
    let hours = total_min / 60;
    format!("{hours:02}:{mins:02}:{secs:02}{ms_sep}{ms:03}")
}

fn normalize_cue_text(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Converts a `CaptionsDoc` to standard SubRip (`.srt`) format (`HH:MM:SS,mmm`),
/// skipping empty cues and clamping `end > start`.
pub fn captions_to_srt(doc: &CaptionsDoc) -> String {
    let mut out = String::new();
    let mut cue_index = 1usize;

    for seg in &doc.segments {
        let text = normalize_cue_text(&seg.text);
        if text.is_empty() {
            continue;
        }
        let start_ms = secs_to_ms_clamped(seg.start);
        let end_ms = secs_to_ms_clamped(seg.end).max(start_ms.saturating_add(1));
        out.push_str(&format!(
            "{cue_index}\n{} --> {}\n{text}\n\n",
            format_timestamp(start_ms, ','),
            format_timestamp(end_ms, ',')
        ));
        cue_index += 1;
    }

    out
}

/// Converts a `CaptionsDoc` to standard WebVTT (`.vtt`) format (`HH:MM:SS.mmm`),
/// skipping empty cues and clamping `end > start`.
pub fn captions_to_vtt(doc: &CaptionsDoc) -> String {
    let mut out = String::from("WEBVTT\n\n");

    for seg in &doc.segments {
        let text = normalize_cue_text(&seg.text);
        if text.is_empty() {
            continue;
        }
        let start_ms = secs_to_ms_clamped(seg.start);
        let end_ms = secs_to_ms_clamped(seg.end).max(start_ms.saturating_add(1));
        out.push_str(&format!(
            "{} --> {}\n{text}\n\n",
            format_timestamp(start_ms, '.'),
            format_timestamp(end_ms, '.')
        ));
    }

    out
}
