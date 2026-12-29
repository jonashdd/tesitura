use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

const ABBREVIATIONS: &[&str] = &[
    "sr", "sra", "srta", "dr", "dra", "lic", "etc", "vs", "ee", "uu", "num", "nro", "pag", "ej",
    "aprox", "min", "seg", "hrs", "km", "kg", "cm", "mm", "mr", "mrs", "ms", "prof", "ing", "ud",
    "uds", "av", "avda", "gral", "cta",
];

fn word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[\p{L}]+(?:['’\-][\p{L}]+)*|\d+(?:[.,]\d+)*%?").expect("valid word regex")
    })
}

fn number_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[$€£]?\d[\d.,]*\s?%?").expect("valid number regex"))
}

fn allcaps_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b[A-ZÁÉÍÓÚÜÑ]{3,}\b").expect("valid allcaps regex"))
}

fn quoted_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"[“"«']([^”"»']{2,40})[”"»']"#).expect("valid quoted regex")
    })
}

fn alpha_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\p{L}]+").expect("valid alpha regex"))
}

pub fn strip_accents(text: &str) -> String {
    text.nfd().filter(|c| !is_combining_mark(*c)).collect()
}

pub fn strip_accents_lower(text: &str) -> String {
    strip_accents(text).to_lowercase()
}

pub fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn clean_text(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    normalized
        .split('\n')
        .map(normalize_ws)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub fn count_words(text: &str) -> usize {
    word_re().find_iter(text).count()
}

fn is_sentence_punct(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '…')
}

fn is_closer(ch: char) -> bool {
    matches!(ch, '"' | '»' | '”' | '’' | '\'' | ')' | ']' | '}')
}

fn is_opener(ch: char) -> bool {
    matches!(
        ch,
        '¿' | '¡' | '"' | '“' | '«' | '\'' | '‘' | '—' | '-' | '[' | '('
    )
}

fn is_boundary(text: &str, punct_start: usize, punct_end: usize, next_pos: usize) -> bool {
    let punct = &text[punct_start..punct_end];
    let before = &text[..punct_start];
    let prev_word: String = before
        .chars()
        .rev()
        .take_while(|c| c.is_alphabetic())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    if punct == "." {
        let prev_lower = prev_word.to_lowercase();
        let prev_plain = strip_accents_lower(&prev_word);
        if ABBREVIATIONS.contains(&prev_lower.as_str())
            || ABBREVIATIONS.contains(&prev_plain.as_str())
            || prev_word.chars().count() == 1
        {
            return false;
        }
        let prev_digit = before.chars().last().is_some_and(|c| c.is_ascii_digit());
        let next_digit = text[punct_end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit());
        if prev_digit && next_digit {
            return false;
        }
    }

    let rest = text[next_pos..].trim_start();
    if rest.is_empty() {
        return true;
    }
    let nxt = rest.chars().next().unwrap();
    if is_opener(nxt) || nxt.is_uppercase() || nxt.is_ascii_digit() {
        return true;
    }
    false
}

fn split_paragraph_sentences(paragraph: &str) -> Vec<String> {
    let text = normalize_ws(paragraph);
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut sentences = Vec::new();
    let mut start_byte = 0usize;
    let mut idx = 0usize;

    while idx < len {
        let (punct_start, ch) = chars[idx];
        if is_sentence_punct(ch) {
            let mut j = idx;
            while j < len && is_sentence_punct(chars[j].1) {
                j += 1;
            }
            let punct_end = if j < len { chars[j].0 } else { text.len() };

            let mut k = j;
            while k < len && is_closer(chars[k].1) {
                k += 1;
            }
            let close_end = if k < len { chars[k].0 } else { text.len() };

            if k == len || chars[k].1.is_whitespace() {
                if k == len || is_boundary(&text, punct_start, punct_end, close_end) {
                    let piece = text[start_byte..close_end].trim();
                    if !piece.is_empty() {
                        sentences.push(piece.to_string());
                    }
                    let mut m = k;
                    while m < len && chars[m].1.is_whitespace() {
                        m += 1;
                    }
                    start_byte = if m < len { chars[m].0 } else { text.len() };
                    idx = m;
                    continue;
                }
            }
            idx = j;
            continue;
        }
        idx += 1;
    }

    let tail = text[start_byte..].trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }
    sentences
}

fn byte_index_at_char(s: &str, max_chars: usize) -> usize {
    s.char_indices()
        .nth(max_chars)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn split_long(piece: &str, max_chars: usize) -> Vec<String> {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_chars {
        return vec![trimmed.to_string()];
    }

    let mut out = Vec::new();
    let mut remaining = trimmed;
    while remaining.chars().count() > max_chars {
        let win_end = byte_index_at_char(remaining, max_chars + 1);
        let window = &remaining[..win_end];
        let cut_clause = [", ", "; ", ": ", " — "]
            .iter()
            .filter_map(|sep| window.rfind(sep))
            .max();
        let min_clause_byte = byte_index_at_char(remaining, (max_chars * 2) / 5);
        let cut = match cut_clause {
            Some(pos) if pos >= min_clause_byte => Some(pos),
            _ => window.rfind(' '),
        };
        let Some(cut_pos) = cut.filter(|&p| p > 0) else {
            break;
        };
        let head = remaining[..cut_pos].trim();
        if !head.is_empty() {
            out.push(head.to_string());
        }
        let rest = &remaining[cut_pos..];
        let rest = rest
            .trim_start_matches(|c: char| matches!(c, ',' | ';' | ':' | '—') || c.is_whitespace());
        remaining = rest;
    }
    if !remaining.trim().is_empty() {
        out.push(remaining.trim().to_string());
    }
    out
}

pub fn split_script(text: &str, max_chars: usize) -> Vec<String> {
    let cleaned = clean_text(text);
    if cleaned.is_empty() {
        return Vec::new();
    }
    let effective_max = if max_chars == 0 { 240 } else { max_chars };
    let mut segments = Vec::new();
    for paragraph in cleaned.split("\n\n") {
        let pieces = split_paragraph_sentences(paragraph);
        if pieces.is_empty() {
            continue;
        }
        let mut merged: Vec<String> = Vec::new();
        for piece in pieces {
            let merge_prev = merged.last().is_some_and(|prev| {
                prev.trim_end()
                    .chars()
                    .last()
                    .is_some_and(|last_ch| !is_sentence_punct(last_ch) && !is_closer(last_ch))
            });
            if merge_prev {
                if let Some(last) = merged.last_mut() {
                    last.push(' ');
                    last.push_str(&piece);
                }
            } else {
                merged.push(piece);
            }
        }
        for piece in merged {
            segments.extend(split_long(&piece, effective_max));
        }
    }
    segments
        .into_iter()
        .filter(|seg| count_words(seg) > 0)
        .collect()
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

pub fn find_word_occurrences(text: &str, word: &str) -> Vec<(usize, usize)> {
    let needle = word.trim();
    if needle.is_empty() {
        return Vec::new();
    }
    let pattern = format!("(?i){}", regex::escape(needle));
    let Ok(re) = Regex::new(&pattern) else {
        return Vec::new();
    };
    let mut spans = Vec::new();
    for m in re.find_iter(text) {
        let start = m.start();
        let end = m.end();
        let prev_ok = text[..start]
            .chars()
            .last()
            .is_none_or(|c| !is_word_char(c));
        let next_ok = text[end..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_char(c));
        // Notice "95%" ends in '%', which is not alphanumeric so `next_ok` is true!
        if prev_ok && next_ok {
            spans.push((start, end));
        }
    }
    spans
}

pub fn filter_emphasis(text: &str, words: &[String], limit: usize) -> Vec<String> {
    let mut result = Vec::new();
    let mut seen = HashSet::new();
    for raw in words {
        let trimmed = raw
            .trim()
            .trim_matches(|c: char| {
                matches!(
                    c,
                    '.' | ',' | ';' | ':' | '!' | '?' | '¡' | '¿' | '"' | '\'' | '“' | '”' | '«'
                        | '»' | '(' | ')' | '[' | ']' | '…'
                )
            });
        if trimmed.is_empty() || trimmed.chars().count() > 40 {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.contains(&key) {
            continue;
        }
        if !find_word_occurrences(text, trimmed).is_empty() {
            seen.insert(key);
            result.push(trimmed.to_string());
            if result.len() >= limit {
                break;
            }
        }
    }
    result
}

fn niche_emphasis_keywords(niche: &str) -> &'static [&'static str] {
    match niche {
        "terror" => &[
            "nunca", "nadie", "nada", "miedo", "detras", "silencio", "muerto", "oscuridad",
            "sombra", "ultima", "solo",
        ],
        "animado" => &[
            "increible", "brutal", "gratis", "todo", "nunca", "mejor", "peor", "millones",
            "gigante", "epico", "literalmente", "obvio", "desastre",
        ],
        "curiosidad" => &[
            "secreto", "nadie", "todo", "nada", "nunca", "siempre", "realidad", "ciencia",
            "cerebro", "universo", "millones", "porcentaje",
        ],
        "dilema" => &[
            "nadie", "todo", "nada", "nunca", "siempre", "regla", "trampa", "condena", "elegir",
            "solo", "unico", "miedo", "familia", "secreto", "monedas",
        ],
        "historia_real" => &[
            "nadie", "todo", "nada", "nunca", "primera", "ultima", "verdad", "historia", "real",
            "record",
        ],
        _ => &["nadie", "nunca", "todo"],
    }
}

pub fn pick_emphasis(segment: &str, niche: &str, max_n: usize) -> Vec<String> {
    let mut candidates = Vec::new();

    for m in number_re().find_iter(segment) {
        let token = m.as_str().trim();
        if token.chars().any(|c| c.is_ascii_digit()) {
            candidates.push(token.to_string());
        }
    }

    for m in allcaps_re().find_iter(segment) {
        candidates.push(m.as_str().to_string());
    }

    for cap in quoted_re().captures_iter(segment) {
        if let Some(inner) = cap.get(1) {
            for wm in alpha_word_re().find_iter(inner.as_str()) {
                if wm.as_str().chars().count() >= 3 {
                    candidates.push(wm.as_str().to_string());
                    break;
                }
            }
        }
    }

    let words: Vec<&str> = alpha_word_re()
        .find_iter(segment)
        .map(|m| m.as_str())
        .collect();
    for &kw in niche_emphasis_keywords(niche) {
        if let Some(&found) = words.iter().find(|&&w| strip_accents_lower(w) == kw) {
            candidates.push(found.to_string());
        }
    }

    filter_emphasis(segment, &candidates, max_n)
}
