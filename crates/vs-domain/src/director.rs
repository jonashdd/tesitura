use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;

use crate::error::DomainError;
use crate::playbook::{Playbook, PlaybookCatalog};
use crate::script::{
    validate_voice_script, Emotion, EngineId, Pace, Reaction, ReactionPlacement, ReactionType,
    ScriptSourceMeta, Segment, VoiceScript, VoiceSpec,
};
use crate::text::{count_words, pick_emphasis, split_script, strip_accents, strip_accents_lower};

const JITTER: [f32; 5] = [0.0, 0.05, -0.04, 0.04, -0.02];

const TWIST_TERROR: &[&str] = &[
    "susurr", "detras", "escuch", "silencio", "nadie", "mira", "miedo", "oscur",
];

fn year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(1[89]\d{2}|20\d{2})\b").expect("valid year regex"))
}

fn default_arc(niche: &str) -> &'static str {
    match niche {
        "terror" => "calma inquietante -> tensión creciente -> miedo -> susurro y remate seco",
        "animado" => "energía alta constante -> acciones y exageraciones -> remate divertido",
        "curiosidad" => {
            "curiosidad inicial -> dato que sorprende -> revelación -> cierre satisfactorio"
        }
        "dilema" => "hook directo -> reglas y escalada -> quiebre -> giro irónico y remate corto",
        "historia_real" => "contexto -> hechos que escalan -> clímax -> cierre reflexivo",
        _ => "",
    }
}

fn count_keyword_norm(hay_norm: &str, kw_norm: &str) -> usize {
    if kw_norm.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut search_from = 0usize;
    while let Some(rel) = hay_norm[search_from..].find(kw_norm) {
        let start = search_from + rel;
        let end = start + kw_norm.len();
        let prev_ok = hay_norm[..start]
            .chars()
            .last()
            .is_none_or(|c| !c.is_ascii_alphanumeric());
        let next_ok = hay_norm[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_ascii_alphanumeric());
        if prev_ok && next_ok {
            count += 1;
        }
        search_from = start + kw_norm.chars().next().map_or(1, char::len_utf8);
    }
    count
}

#[derive(Debug, Clone, PartialEq)]
pub struct NicheClassification {
    pub playbook_id: String,
    pub confidence: f32,
    pub evidence: Vec<String>,
    pub reason: String,
}

pub fn classify_niche_heuristic(
    text: &str,
    title: Option<&str>,
    playbooks: &PlaybookCatalog,
) -> Result<NicheClassification, DomainError> {
    if playbooks.books.is_empty() {
        return Err(DomainError::Validation(
            "Catálogo de playbooks vacío".into(),
        ));
    }

    let hay = strip_accents_lower(text);
    let title_norm = strip_accents_lower(title.unwrap_or(""));

    let mut scored: Vec<(String, f32, Vec<String>)> = Vec::new();
    for pb in playbooks.ordered() {
        let mut score = 0.0f32;
        let mut evidence = Vec::new();
        let mut seen_signals = HashSet::new();

        for kw in &pb.detection.keywords {
            let kn = strip_accents_lower(kw);
            if kn.is_empty() || !seen_signals.insert(kn.clone()) {
                continue;
            }
            let hits = count_keyword_norm(&hay, &kn);
            if hits > 0 {
                let in_title = count_keyword_norm(&title_norm, &kn) > 0;
                score += (hits.min(2) as f32) + if in_title { 0.5 } else { 0.0 };
                evidence.push(kw.clone());
            }
        }

        for pat in &pb.detection.patterns {
            let pn = strip_accents(pat);
            if pn.is_empty() || !seen_signals.insert(pn.clone()) {
                continue;
            }
            if let Ok(re) = Regex::new(&format!("(?i){pn}")) {
                if let Some(m) = re.find(&hay) {
                    score += 2.5;
                    evidence.push(m.as_str().to_string());
                }
            }
        }

        scored.push((pb.id.clone(), score, evidence));
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let (top_id, top_score, top_evidence) = &scored[0];
    let second_score = scored.get(1).map_or(0.0, |x| x.1);

    if *top_score <= 0.0 {
        let fallback = if playbooks.books.contains_key("curiosidad") {
            "curiosidad".to_string()
        } else {
            top_id.clone()
        };
        return Ok(NicheClassification {
            playbook_id: fallback,
            confidence: 0.2,
            evidence: Vec::new(),
            reason: "Sin señales de nicho claras; se usa el perfil genérico.".to_string(),
        });
    }

    let margin = if (*top_score + second_score) > 0.0 {
        (*top_score - second_score) / (*top_score + second_score)
    } else {
        0.0
    };
    let raw_conf = (0.48 + 0.42 * margin + 0.03 * top_score.min(5.0)).clamp(0.3, 0.97);
    let confidence = (raw_conf * 1000.0).round() / 1000.0;
    let ev: Vec<String> = top_evidence.iter().take(6).cloned().collect();
    let preview: Vec<String> = ev.iter().take(5).cloned().collect();
    let reason = format!("Señales en el guion: {}.", preview.join(", "));

    Ok(NicheClassification {
        playbook_id: top_id.clone(),
        confidence,
        evidence: ev,
        reason,
    })
}

fn has_question(s: &str) -> bool {
    s.contains('?')
}

fn has_exclaim(s: &str) -> bool {
    s.contains('!')
}

fn has_ellipsis(s: &str) -> bool {
    s.contains('…') || s.contains("...")
}

fn pause_for(i: usize, n: usize, seg: &str, book: &Playbook) -> u32 {
    if i + 1 == n {
        return 0;
    }
    let base = if i == 0 {
        book.hook_pause_ms
    } else {
        book.default_pause_ms
    };
    let mut pause = base as f32;
    if has_ellipsis(seg) {
        pause *= 1.35;
    } else if has_exclaim(seg) || has_question(seg) {
        pause *= 1.15;
    }
    if count_words(seg) <= 3 {
        pause *= 1.2;
    }
    (pause as u32).clamp(book.min_pause_ms, book.max_pause_ms)
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn annotate_terror(segs: &[String], book: &Playbook) -> Vec<Segment> {
    let n = segs.len();
    let twist = if n >= 3 {
        (0..n)
            .find(|&i| (i as f32 / (n - 1) as f32) >= 0.68)
            .or(Some(n - 1))
    } else {
        None
    };
    let mut whisper_used = 0usize;
    let mut out = Vec::with_capacity(n);

    for (i, seg) in segs.iter().enumerate() {
        let p = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            0.0
        };
        let (mut emo, mut inten) = if p < 0.25 {
            (Emotion::Calm, 0.45f32)
        } else if p < 0.55 {
            (Emotion::Tense, 0.62)
        } else if p < 0.82 {
            (Emotion::Afraid, 0.82)
        } else {
            (Emotion::Tense, 0.90)
        };
        if has_question(seg) {
            emo = Emotion::Mysterious;
            inten = inten.max(0.55);
        }
        if has_exclaim(seg) && p >= 0.5 {
            emo = Emotion::Afraid;
            inten = inten.max(0.85);
        }
        inten = round3((inten + JITTER[i % 5]).clamp(0.2, 1.0));
        let pace = if has_ellipsis(seg) || i + 1 == n {
            Pace::Slow
        } else {
            Pace::Normal
        };
        let norm = strip_accents_lower(seg);
        let whisper = if n == 1 {
            TWIST_TERROR.iter().any(|w| norm.contains(w))
        } else if i + 1 == n {
            true
        } else {
            p >= 0.5 && whisper_used < 1 && TWIST_TERROR.iter().any(|w| norm.contains(w))
        };
        if whisper {
            whisper_used += 1;
        }
        let mut reactions = Vec::new();
        if twist == Some(i) {
            reactions.push(Reaction {
                kind: ReactionType::Breath,
                placement: ReactionPlacement::Start,
            });
        }
        let mut pause = pause_for(i, n, seg, book);
        if let Some(tw) = twist {
            if tw > 0 && i == tw - 1 {
                pause = pause.max(((pause as f32 * 1.25) as u32).min(book.max_pause_ms));
            }
        }
        out.push(Segment {
            id: i + 1,
            text: seg.clone(),
            emotion: emo,
            intensity: inten,
            pace,
            whisper,
            emphasis_words: pick_emphasis(seg, "terror", 2),
            pause_after_ms: pause,
            reactions,
            direction: None,
            voice_id: None,
            speaker: None,
        });
    }
    out
}

fn annotate_animado(segs: &[String], book: &Playbook) -> Vec<Segment> {
    let n = segs.len();
    let cycle = [
        (Emotion::Excited, 0.90f32),
        (Emotion::Happy, 0.82),
        (Emotion::Amused, 0.86),
        (Emotion::Excited, 0.88),
    ];
    let mut laughs = 0usize;
    let mut out = Vec::with_capacity(n);

    for (i, seg) in segs.iter().enumerate() {
        let (mut emo, mut inten) = cycle[i % cycle.len()];
        if has_exclaim(seg) {
            emo = Emotion::Excited;
            inten = 0.95;
        } else if has_question(seg) {
            if emo != Emotion::Excited {
                emo = Emotion::Amused;
                inten = 0.85;
            } else {
                emo = Emotion::Excited;
                inten = 0.88;
            }
        }
        inten = round3((inten + JITTER[i % 5] * 0.8).clamp(0.4, 1.0));
        let wc = count_words(seg);
        let pace = if has_exclaim(seg) || (wc >= 8 && i % 3 == 1) || (i == 0 && wc >= 6) {
            Pace::Fast
        } else {
            Pace::Normal
        };
        let norm = strip_accents_lower(seg);
        let mut reactions = Vec::new();
        if laughs < 2 && (norm.contains("jaja") || norm.contains("risa")) {
            reactions.push(Reaction {
                kind: ReactionType::Laugh,
                placement: ReactionPlacement::Start,
            });
            laughs += 1;
        }
        out.push(Segment {
            id: i + 1,
            text: seg.clone(),
            emotion: emo,
            intensity: inten,
            pace,
            whisper: false,
            emphasis_words: pick_emphasis(seg, "animado", 2),
            pause_after_ms: pause_for(i, n, seg, book),
            reactions,
            direction: None,
            voice_id: None,
            speaker: None,
        });
    }
    out
}

fn annotate_curiosidad(segs: &[String], book: &Playbook) -> Vec<Segment> {
    let n = segs.len();
    let mut out = Vec::with_capacity(n);

    for (i, seg) in segs.iter().enumerate() {
        let p = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            0.0
        };
        let (mut emo, mut inten) = if p < 0.30 {
            (Emotion::Curious, 0.55f32)
        } else if p < 0.60 {
            (Emotion::Curious, 0.65)
        } else if p < 0.85 {
            (Emotion::Surprised, 0.72)
        } else {
            (Emotion::Happy, 0.70)
        };
        if has_question(seg) {
            emo = Emotion::Curious;
            inten = inten.max(0.60);
        }
        if has_exclaim(seg) {
            emo = Emotion::Surprised;
            inten = inten.max(0.72);
        }
        inten = round3((inten + JITTER[i % 5]).clamp(0.25, 1.0));
        let pace = if has_ellipsis(seg) {
            Pace::Slow
        } else {
            Pace::Normal
        };
        out.push(Segment {
            id: i + 1,
            text: seg.clone(),
            emotion: emo,
            intensity: inten,
            pace,
            whisper: false,
            emphasis_words: pick_emphasis(seg, "curiosidad", 2),
            pause_after_ms: pause_for(i, n, seg, book),
            reactions: Vec::new(),
            direction: None,
            voice_id: None,
            speaker: None,
        });
    }
    out
}

fn annotate_dilema(segs: &[String], book: &Playbook) -> Vec<Segment> {
    let n = segs.len();
    let twist = if n >= 2 {
        (((n - 1) as f32 * 0.68).round() as usize).clamp(1, n - 1)
    } else {
        0
    };
    let mut out = Vec::with_capacity(n);

    for (i, seg) in segs.iter().enumerate() {
        let p = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            0.0
        };
        let (mut emo, mut inten) = if p < 0.18 {
            (Emotion::Tense, 0.70f32)
        } else if p < 0.50 {
            (Emotion::Tense, 0.72)
        } else if p < 0.68 {
            (Emotion::Curious, 0.66)
        } else if p < 0.86 {
            (Emotion::Surprised, 0.80)
        } else {
            (Emotion::Calm, 0.60)
        };
        if i + 1 == n && has_exclaim(seg) {
            emo = Emotion::Amused;
            inten = 0.68;
        }
        if has_question(seg) && p < 0.60 {
            emo = Emotion::Curious;
            inten = inten.max(0.62);
        }
        inten = round3((inten + JITTER[i % 5]).clamp(0.25, 1.0));
        let pace = if has_ellipsis(seg) || i == twist || i == 0 {
            Pace::Slow
        } else {
            Pace::Normal
        };
        let mut reactions = Vec::new();
        if n >= 2 && i == twist {
            reactions.push(Reaction {
                kind: ReactionType::Breath,
                placement: ReactionPlacement::Start,
            });
        }
        let mut pause = pause_for(i, n, seg, book);
        if twist > 0 && i == twist - 1 {
            pause = pause.max(600.min(book.max_pause_ms));
        }
        out.push(Segment {
            id: i + 1,
            text: seg.clone(),
            emotion: emo,
            intensity: inten,
            pace,
            whisper: false,
            emphasis_words: pick_emphasis(seg, "dilema", 2),
            pause_after_ms: pause,
            reactions,
            direction: None,
            voice_id: None,
            speaker: None,
        });
    }
    out
}

fn annotate_historia_real(segs: &[String], book: &Playbook) -> Vec<Segment> {
    let n = segs.len();
    let mut out = Vec::with_capacity(n);

    for (i, seg) in segs.iter().enumerate() {
        let p = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            0.0
        };
        let (mut emo, mut inten) = if p < 0.25 {
            (Emotion::Curious, 0.50f32)
        } else if p < 0.55 {
            (Emotion::Calm, 0.55)
        } else if p < 0.80 {
            (Emotion::Tense, 0.70)
        } else if p < 0.90 {
            (Emotion::Surprised, 0.75)
        } else {
            (Emotion::Melancholic, 0.60)
        };
        if has_exclaim(seg) && p >= 0.40 {
            emo = Emotion::Afraid;
            inten = inten.max(0.78);
        }
        if has_question(seg) && p < 0.50 {
            emo = Emotion::Curious;
            inten = inten.max(0.58);
        }
        inten = round3((inten + JITTER[i % 5]).clamp(0.25, 1.0));
        let pace = if has_ellipsis(seg) || (year_re().is_match(seg) && count_words(seg) <= 12) {
            Pace::Slow
        } else {
            Pace::Normal
        };
        out.push(Segment {
            id: i + 1,
            text: seg.clone(),
            emotion: emo,
            intensity: inten,
            pace,
            whisper: false,
            emphasis_words: pick_emphasis(seg, "historia_real", 2),
            pause_after_ms: pause_for(i, n, seg, book),
            reactions: Vec::new(),
            direction: None,
            voice_id: None,
            speaker: None,
        });
    }
    out
}

pub fn direct_script_heuristic(
    raw_text: &str,
    title: Option<&str>,
    requested_niche: Option<&str>,
    engine: Option<EngineId>,
    voice: Option<VoiceSpec>,
    playbooks: &PlaybookCatalog,
) -> Result<VoiceScript, DomainError> {
    let seg_texts = split_script(raw_text, 240);
    if seg_texts.is_empty() {
        return Err(DomainError::EmptyScript);
    }

    let cls = match requested_niche
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        Some(req) => {
            let pb = playbooks
                .resolve(req)
                .ok_or_else(|| DomainError::UnknownNiche(req.to_string()))?;
            NicheClassification {
                playbook_id: pb.id.clone(),
                confidence: 1.0,
                evidence: Vec::new(),
                reason: format!("Nicho forzado por el usuario: {}.", pb.name),
            }
        }
        None => classify_niche_heuristic(raw_text, title, playbooks)?,
    };

    let book = playbooks
        .books
        .get(&cls.playbook_id)
        .ok_or_else(|| DomainError::UnknownNiche(cls.playbook_id.clone()))?;

    let segments = match book.id.as_str() {
        "terror" => annotate_terror(&seg_texts, book),
        "animado" => annotate_animado(&seg_texts, book),
        "curiosidad" => annotate_curiosidad(&seg_texts, book),
        "dilema" => annotate_dilema(&seg_texts, book),
        "historia_real" => annotate_historia_real(&seg_texts, book),
        _ => annotate_curiosidad(&seg_texts, book),
    };

    let resolved_engine = engine
        .or_else(|| EngineId::resolve_alias(&book.default_engine))
        .unwrap_or(EngineId::Voxcpm2);

    let effective_title = title
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(String::from)
        .unwrap_or_else(|| {
            let first = &seg_texts[0];
            if first.chars().count() > 60 {
                let head: String = first.chars().take(60).collect();
                format!("{head}…")
            } else {
                first.clone()
            }
        });

    let mut voice_spec = voice.unwrap_or_default();
    if voice_spec.language.trim().is_empty() {
        voice_spec.language = book.language_hint.clone();
    }

    let mut script = VoiceScript {
        version: "1.0".to_string(),
        title: effective_title,
        niche: book.id.clone(),
        niche_name: book.name.clone(),
        niche_confidence: cls.confidence,
        niche_evidence: cls.evidence,
        niche_reason: cls.reason,
        narrative_arc: default_arc(&book.id).to_string(),
        delivery_brief: book.delivery_brief.clone(),
        engine: resolved_engine,
        voice: voice_spec,
        target_wpm: book.target_wpm,
        loudness_lufs: book.loudness_lufs,
        true_peak_db: book.true_peak_db,
        segments,
        warnings: Vec::new(),
        source: ScriptSourceMeta::default(),
    };

    validate_voice_script(&mut script, book)?;
    Ok(script)
}
