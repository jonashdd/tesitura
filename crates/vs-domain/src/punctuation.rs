use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::text::strip_accents_lower;

const PLACEHOLDER_START: char = '\u{E000}';
const PLACEHOLDER_END: char = '\u{E001}';
const PLACEHOLDER_DIGIT_BASE: u32 = 0xE010;

const SPANISH_ABBREVS: &[&str] = &[
    "sr", "sra", "srta", "dr", "dra", "lic", "etc", "vs", "ee", "uu", "rr", "hh", "ss", "mm",
    "aa", "vv", "num", "nro", "pag", "ej", "aprox", "min", "seg", "hrs", "km", "kg", "cm", "mm",
    "mr", "mrs", "ms", "prof", "ing", "ud", "uds", "av", "avda", "gral", "cta",
];

// Matched with exact accents (via `to_lowercase()`, NOT `strip_accents_lower()`)
// so stressed words like `él`, `mí`, `tú`, `sí`, `té`, `sé`, `dé`, `qué` are never treated as dangling.
const PROCLITICS_EXACT: &[&str] = &[
    "le", "les", "lo", "la", "los", "las", "me", "te", "se", "nos", "os",
];

const DANGLING_WORDS_EXACT: &[&str] = &[
    "le", "les", "lo", "la", "los", "las", "me", "te", "se", "nos", "os", "a", "el", "un", "una",
    "unos", "unas", "al", "del", "mi", "mis", "tu", "tus", "su", "sus", "de", "en", "con", "por",
    "para", "sin", "sobre", "entre", "hacia", "hasta", "desde", "contra", "tras", "bajo", "ante",
    "según", "segun", "durante", "mediante", "y", "e", "o", "u", "ni", "pero", "sino", "si",
    "aunque", "porque", "mientras", "cuando", "donde", "que", "cuyo", "cuya", "cuyos", "cuyas",
    "quien", "quienes", "muy", "tan",
];

const LOWERCASE_AFTER_DANGLING_EXACT: &[&str] = &[
    "le", "les", "lo", "la", "los", "las", "me", "te", "se", "nos", "os", "el", "un", "una",
    "unos", "unas", "al", "del", "mi", "mis", "tu", "tus", "su", "sus", "que", "quien",
    "quienes", "si", "y", "e", "o", "u", "ni", "pero", "sino", "aunque", "porque", "mientras",
    "cuando", "donde",
];

const CONTINUATION_COMMON_WORDS: &[&str] = &[
    "un", "una", "unos", "unas", "el", "la", "los", "las", "de", "del", "al", "en", "con", "por",
    "para", "sin", "antes", "después", "despues", "alguien", "nadie", "algo", "nada",
    "kilómetro", "kilómetros", "kilometro", "kilometros", "metro", "metros", "centímetro",
    "centímetros", "año", "años", "mes", "meses", "día", "días", "hora", "horas", "minuto",
    "minutos", "segundo", "segundos", "peso", "pesos", "dólar", "dólares", "paso", "pasos",
    "veces", "kilo", "kilos",
];

const EXISTENTIAL_OR_LINKING_VERBS: &[&str] = &[
    "había", "habia", "hay", "hubo", "habrá", "habra", "tenía", "tenia", "tenían", "tenian",
    "estaba", "estaban", "era", "eran", "quedaba", "quedaban", "venía", "venia", "venían",
    "venian",
];

const EXISTENTIAL_BLOCK_PREFIXES: &[&str] = &[
    "lo que", "la que", "el que", "cuánto", "cuanto",
];

const DETERMINER_START_WORDS: &[&str] = &[
    "un", "una", "unos", "unas", "el", "la", "los", "las", "alguien", "nadie", "algo", "nada",
];

const SPANISH_NUMBER_WORDS: &[&str] = &[
    "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once",
    "doce", "trece", "catorce", "quince", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta",
    "setenta", "ochenta", "noventa", "cien", "ciento", "doscientos", "trescientos", "mil",
];

const UNIT_WORDS: &[&str] = &[
    "kilómetro", "kilómetros", "kilometro", "kilometros", "metro", "metros", "centímetro",
    "centímetros", "año", "años", "mes", "meses", "día", "días", "hora", "horas", "minuto",
    "minutos", "segundo", "segundos", "peso", "pesos", "dólar", "dólares", "paso", "pasos",
    "veces", "kilo", "kilos",
];

const MANNER_ADVERBS: &[&str] = &[
    "bajito", "despacio", "suave", "suavemente", "fuerte", "lentamente", "silenciosamente",
    "callado", "quedito", "recio", "apenas",
];

const ENCLITIC_GERUND_SUFFIXES: &[&str] = &[
    "ándole", "iéndole", "yéndole", "ándose", "iéndose", "yéndose", "ándome", "iéndome",
    "ándote", "iéndote", "ándolos", "iéndolos", "ándolas", "iéndolas", "ándoles", "iéndoles",
    "andole", "iendole", "yendole", "andose", "iendose", "yendose",
];

const KNOWN_DOMAIN_OR_EXT: &[&str] = &[
    "com", "org", "net", "es", "mx", "io", "dev", "ai", "js", "ts", "rs", "py", "wav", "mp3",
    "srt", "json", "exe",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolishResult {
    pub polished_text: String,
    pub changes_applied: Vec<String>,
}

fn tag_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[[^\[\]]{1,64}\]").expect("valid tag regex"))
}

fn spaced_ellipsis_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\.(?:[ \t]+\.){2,}").expect("valid spaced ellipsis regex"))
}

fn multi_dot_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\.{2,}").expect("valid multi-dot regex"))
}

fn word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[\p{L}]+(?:['’\-][\p{L}]+)*|\d+(?:[.,]\d+)*%?").expect("valid word regex")
    })
}

fn is_placeholder_char(c: char) -> bool {
    c == PLACEHOLDER_START
        || c == PLACEHOLDER_END
        || ((PLACEHOLDER_DIGIT_BASE..=PLACEHOLDER_DIGIT_BASE + 15).contains(&(c as u32)))
}

fn encode_placeholder(idx: usize) -> String {
    let mut s = String::new();
    s.push(PLACEHOLDER_START);
    let mut n = idx;
    let mut nibbles = Vec::new();
    if n == 0 {
        nibbles.push(0u32);
    } else {
        while n > 0 {
            nibbles.push((n & 0xF) as u32);
            n >>= 4;
        }
        nibbles.reverse();
    }
    for nib in nibbles {
        s.push(char::from_u32(PLACEHOLDER_DIGIT_BASE + nib).expect("valid PUA nibble"));
    }
    s.push(PLACEHOLDER_END);
    s
}

fn protect_tags(raw: &str) -> (String, Vec<String>) {
    let re = tag_token_re();
    let mut tags = Vec::new();
    let mut out = String::with_capacity(raw.len());
    let mut last = 0usize;
    for m in re.find_iter(raw) {
        out.push_str(&raw[last..m.start()]);
        let idx = tags.len();
        tags.push(m.as_str().to_string());
        out.push_str(&encode_placeholder(idx));
        last = m.end();
    }
    out.push_str(&raw[last..]);
    (out, tags)
}

fn restore_tags(text: &str, tags: &[String]) -> String {
    if tags.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + tags.len() * 12);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == PLACEHOLDER_START {
            let mut idx = 0usize;
            let mut valid = false;
            while let Some(&nx) = chars.peek() {
                let u = nx as u32;
                if nx == PLACEHOLDER_END {
                    chars.next();
                    valid = true;
                    break;
                } else if (PLACEHOLDER_DIGIT_BASE..=PLACEHOLDER_DIGIT_BASE + 15).contains(&u) {
                    idx = (idx << 4) | ((u - PLACEHOLDER_DIGIT_BASE) as usize);
                    chars.next();
                } else {
                    break;
                }
            }
            if valid {
                if let Some(tok) = tags.get(idx) {
                    out.push_str(tok);
                    continue;
                }
            }
            out.push(c);
        } else {
            out.push(c);
        }
    }
    out
}

fn strip_placeholders(s: &str) -> String {
    s.chars().filter(|c| !is_placeholder_char(*c)).collect()
}

fn count_spoken_words(s: &str) -> usize {
    let clean = strip_placeholders(s);
    word_re().find_iter(&clean).count()
}

fn is_invisible_char(c: char) -> bool {
    matches!(
        c,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{00AD}'
    )
}

fn clean_line_whitespace(raw_line: &str) -> String {
    let mut collapsed = String::with_capacity(raw_line.len());
    let mut prev_ws = false;
    for ch in raw_line.chars() {
        if is_invisible_char(ch) {
            continue;
        }
        if ch.is_whitespace() {
            if !collapsed.is_empty() && !prev_ws {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    collapsed.trim().to_string()
}

fn visible_chars_with_indices(s: &str) -> Vec<(usize, char)> {
    s.char_indices()
        .filter(|&(_, c)| !is_placeholder_char(c))
        .collect()
}

fn trim_visible_end(vis: &[(usize, char)]) -> &[(usize, char)] {
    let mut end = vis.len();
    while end > 0 && vis[end - 1].1.is_whitespace() {
        end -= 1;
    }
    &vis[..end]
}

fn strip_trailing_single_dot(prev: &str) -> Option<(String, String, usize)> {
    let vis = visible_chars_with_indices(prev);
    let trimmed = trim_visible_end(&vis);
    if trimmed.is_empty() {
        return None;
    }
    let last_idx = trimmed.len() - 1;
    let (dot_byte, dot_ch) = trimmed[last_idx];
    if dot_ch != '.' {
        return None;
    }
    // Never touch ellipses `...` or `..`
    if last_idx > 0 && trimmed[last_idx - 1].1 == '.' {
        return None;
    }
    let mut w_start = last_idx;
    while w_start > 0 && trimmed[w_start - 1].1.is_alphanumeric() {
        w_start -= 1;
    }
    if w_start == last_idx {
        return None;
    }
    let token: String = trimmed[w_start..last_idx]
        .iter()
        .map(|&(_, c)| c)
        .collect();
    let token_start_byte = trimmed[w_start].0;
    let mut repaired = String::with_capacity(prev.len());
    repaired.push_str(&prev[..dot_byte]);
    repaired.push_str(&prev[dot_byte + 1..]);
    Some((repaired, token.to_lowercase(), token_start_byte))
}

fn first_visible_word(s: &str) -> Option<String> {
    let mut word = String::new();
    let mut started = false;
    for ch in s.chars() {
        if is_placeholder_char(ch) {
            continue;
        }
        if !started {
            if ch.is_whitespace() || is_opening_punct(ch) {
                continue;
            }
            if ch.is_alphabetic() {
                started = true;
                word.push(ch);
            } else {
                return None;
            }
        } else if ch.is_alphabetic() {
            word.push(ch);
        } else {
            break;
        }
    }
    if word.is_empty() {
        None
    } else {
        Some(word)
    }
}

fn is_likely_spanish_continuation_word(next_lower: &str) -> bool {
    if CONTINUATION_COMMON_WORDS.contains(&next_lower) {
        return true;
    }
    let len = next_lower.chars().count();
    if len >= 4
        && (next_lower.ends_with("ar")
            || next_lower.ends_with("er")
            || next_lower.ends_with("ir")
            || next_lower.ends_with("ír"))
    {
        return true;
    }
    next_lower.contains("ando") || next_lower.contains("iendo") || next_lower.contains("yendo")
}

fn should_lowercase_after_repair(
    prev_dangling_lower: Option<&str>,
    prev_ended_comma: bool,
    next_word: &str,
) -> bool {
    if prev_ended_comma {
        return true;
    }
    if let Some(dw) = prev_dangling_lower {
        if PROCLITICS_EXACT.contains(&dw) || LOWERCASE_AFTER_DANGLING_EXACT.contains(&dw) {
            return true;
        }
    }
    is_likely_spanish_continuation_word(&next_word.to_lowercase())
}

fn ends_with_comma_or_semicolon(prev: &str) -> bool {
    let vis = visible_chars_with_indices(prev);
    let trimmed = trim_visible_end(&vis);
    trimmed
        .last()
        .is_some_and(|&(_, c)| c == ',' || c == ';')
}

fn starts_with_dialogue_or_bullet(curr: &str) -> bool {
    let mut visible = curr
        .chars()
        .filter(|&c| !is_placeholder_char(c))
        .skip_while(|c| c.is_whitespace());
    match visible.next() {
        Some('—' | '•') => true,
        Some('-') => visible.next().is_some_and(|c| c.is_whitespace()),
        _ => false,
    }
}

fn is_existential_repair_candidate(prev: &str, last_word_lower: &str, token_start_byte: usize, next_lower: &str) -> bool {
    if !EXISTENTIAL_OR_LINKING_VERBS.contains(&last_word_lower) {
        return false;
    }
    if !DETERMINER_START_WORDS.contains(&next_lower) {
        return false;
    }
    let before_clean: String = prev[..token_start_byte]
        .chars()
        .filter(|&c| !is_placeholder_char(c))
        .collect::<String>()
        .to_lowercase();
    let before_norm = before_clean.split_whitespace().collect::<Vec<_>>().join(" ");
    !EXISTENTIAL_BLOCK_PREFIXES
        .iter()
        .any(|pfx| before_norm.ends_with(pfx))
}

fn is_number_unit_repair_candidate(last_token_lower: &str, next_lower: &str) -> bool {
    let is_num = last_token_lower.chars().all(|c| c.is_ascii_digit())
        || SPANISH_NUMBER_WORDS.contains(&last_token_lower);
    is_num && UNIT_WORDS.contains(&next_lower)
}

fn is_verbless_fragment_continuation(curr: &str, first_word_lower: &str) -> bool {
    if ENCLITIC_GERUND_SUFFIXES
        .iter()
        .any(|sfx| first_word_lower.ends_with(sfx))
    {
        return true;
    }

    let plain: String = curr
        .chars()
        .filter(|&c| !is_placeholder_char(c))
        .collect();
    let trimmed = plain.trim_start();
    let first_sent = trimmed
        .split(['.', '!', '?'])
        .next()
        .unwrap_or(trimmed)
        .trim();
    if first_sent.contains(',') {
        return false;
    }
    let wc = first_sent.split_whitespace().count();
    if wc == 0 || wc > 4 {
        return false;
    }
    let lower_sent = first_sent.to_lowercase();
    lower_sent.starts_with("de ")
        || lower_sent.starts_with("del ")
        || lower_sent.starts_with("antes de ")
        || lower_sent.starts_with("después de ")
        || lower_sent.starts_with("despues de ")
}

fn try_repair_corrupted_period_split(prev: &str, curr: &str) -> Option<String> {
    if !has_alphabetic_content(curr) {
        return None;
    }
    let (repaired_prev, last_tok_lower, token_start_byte) = strip_trailing_single_dot(prev)?;
    let next_word = first_visible_word(curr)?;
    let next_lower = next_word.to_lowercase();

    // 0a. Spurious period after dangling function word (proclitic, article, preposition, etc.)
    if DANGLING_WORDS_EXACT.contains(&last_tok_lower.as_str()) {
        let fixed_curr = if should_lowercase_after_repair(Some(&last_tok_lower), false, &next_word) {
            lowercase_leading_word_if_titlecase(curr)
        } else {
            curr.to_string()
        };
        return Some(format!("{} {}", repaired_prev.trim_end(), fixed_curr.trim_start()));
    }

    // 0b. Existential / linking verb + `.` followed by article/indefinite determiner
    if is_existential_repair_candidate(prev, &last_tok_lower, token_start_byte, &next_lower) {
        let fixed_curr = lowercase_leading_word_if_titlecase(curr);
        return Some(format!("{} {}", repaired_prev.trim_end(), fixed_curr.trim_start()));
    }

    // 0c. Number word or digits + `.` followed by unit word
    if is_number_unit_repair_candidate(&last_tok_lower, &next_lower) {
        let fixed_curr = lowercase_leading_word_if_titlecase(curr);
        return Some(format!("{} {}", repaired_prev.trim_end(), fixed_curr.trim_start()));
    }

    // 0d. Verbless micro prepositional fragment (`De la cría.`, `Del rancho.`, `Antes de arrancar.`)
    //     or enclitic gerund continuation (`Corriéndole por el hocico.`)
    if is_verbless_fragment_continuation(curr, &next_lower) {
        let fixed_curr = lowercase_leading_word_if_titlecase(curr);
        return Some(format!("{} {}", repaired_prev.trim_end(), fixed_curr.trim_start()));
    }

    // 0e. Gerund + `.` followed by manner-adverb fragment (`llorando.\n\nBajito para que...`)
    if (last_tok_lower.ends_with("ando")
        || last_tok_lower.ends_with("iendo")
        || last_tok_lower.ends_with("yendo"))
        && MANNER_ADVERBS.contains(&next_lower.as_str())
    {
        let fixed_curr = lowercase_leading_word_if_titlecase(curr);
        return Some(format!("{} {}", repaired_prev.trim_end(), fixed_curr.trim_start()));
    }

    None
}

fn ends_with_visible_colon(prev: &str) -> bool {
    let vis = visible_chars_with_indices(prev);
    let trimmed = trim_visible_end(&vis);
    trimmed.last().is_some_and(|&(_, c)| c == ':')
}

fn starts_with_opening_quote(curr: &str) -> bool {
    for ch in curr.chars() {
        if is_placeholder_char(ch) || ch.is_whitespace() {
            continue;
        }
        return matches!(ch, '«' | '“' | '"');
    }
    false
}

fn ends_with_sentence_terminal(prev: &str, next_is_lower: bool, had_blank: bool) -> bool {
    let vis = visible_chars_with_indices(prev);
    let mut trimmed = trim_visible_end(&vis);
    while let Some(&(_, c)) = trimmed.last() {
        if is_closing_quote_or_paren(c) {
            trimmed = trim_visible_end(&trimmed[..trimmed.len() - 1]);
        } else {
            break;
        }
    }
    let Some(&(_, last)) = trimmed.last() else {
        return false;
    };
    match last {
        '!' | '?' => true,
        '…' => had_blank || !next_is_lower,
        '.' => {
            if trimmed.len() >= 2 && trimmed[trimmed.len() - 2].1 == '.' {
                // Ellipsis `...`: treat as continuation on single-newline lowercase wrap
                return had_blank || !next_is_lower;
            }
            let plain: Vec<char> = trimmed.iter().map(|&(_, c)| c).collect();
            !is_abbreviation_before_dot(&plain, plain.len() - 1)
        }
        _ => false,
    }
}

fn ends_with_dangling_word(prev: &str) -> bool {
    let vis = visible_chars_with_indices(prev);
    let trimmed = trim_visible_end(&vis);
    if trimmed.is_empty() {
        return false;
    }
    let end = trimmed.len();
    if !trimmed[end - 1].1.is_alphabetic() {
        return false;
    }
    let mut start = end;
    while start > 0 && trimmed[start - 1].1.is_alphabetic() {
        start -= 1;
    }
    if start == end {
        return false;
    }
    // Guarantee clean word boundary before
    if start > 0 && trimmed[start - 1].1.is_alphanumeric() {
        return false;
    }
    let word: String = trimmed[start..end].iter().map(|&(_, c)| c).collect();
    DANGLING_WORDS_EXACT.contains(&word.to_lowercase().as_str())
}

fn ends_with_mid_clause_punct(prev: &str, next_is_lower: bool, had_blank: bool) -> bool {
    let vis = visible_chars_with_indices(prev);
    let trimmed = trim_visible_end(&vis);
    let Some(&(_, last)) = trimmed.last() else {
        return false;
    };
    matches!(last, ',' | ';' | '—' | '-') || (last == ':' && (!had_blank || next_is_lower))
}

fn has_unclosed_quote_or_opener(prev: &str) -> bool {
    let mut g_open = 0usize;
    let mut g_close = 0usize;
    let mut c_open = 0usize;
    let mut c_close = 0usize;
    let mut s_quote = 0usize;
    let mut p_open = 0usize;
    let mut p_close = 0usize;
    let mut q_open = 0usize;
    let mut q_close = 0usize;
    let mut e_open = 0usize;
    let mut e_close = 0usize;
    for ch in prev.chars() {
        if is_placeholder_char(ch) {
            continue;
        }
        match ch {
            '«' => g_open += 1,
            '»' => g_close += 1,
            '“' => c_open += 1,
            '”' => c_close += 1,
            '"' => s_quote += 1,
            '(' => p_open += 1,
            ')' => p_close += 1,
            '¿' => q_open += 1,
            '?' => q_close += 1,
            '¡' => e_open += 1,
            '!' => e_close += 1,
            _ => {}
        }
    }
    g_open > g_close
        || c_open > c_close
        || (s_quote % 2 == 1)
        || p_open > p_close
        || q_open > q_close
        || e_open > e_close
}

fn starts_with_lowercase_continuation(next: &str) -> bool {
    for ch in next.chars() {
        if is_placeholder_char(ch) || ch.is_whitespace() {
            continue;
        }
        return ch.is_lowercase();
    }
    false
}

fn has_any_uppercase(s: &str) -> bool {
    s.chars()
        .any(|c| !is_placeholder_char(c) && c.is_uppercase())
}

fn lowercase_leading_word_if_titlecase(next: &str) -> String {
    let chars: Vec<(usize, char)> = next.char_indices().collect();
    let mut first_idx = None;
    for (i, &(_, ch)) in chars.iter().enumerate() {
        if is_placeholder_char(ch) || ch.is_whitespace() {
            continue;
        }
        if ch.is_alphabetic() {
            first_idx = Some(i);
        }
        break;
    }
    let Some(idx) = first_idx else {
        return next.to_string();
    };
    let (byte_pos, ch) = chars[idx];
    if !ch.is_uppercase() {
        return next.to_string();
    }
    // Preserve ALLCAPS acronyms (e.g., `EE.UU.`, `ONU`)
    if idx + 1 < chars.len() && chars[idx + 1].1.is_uppercase() {
        return next.to_string();
    }
    let mut out = String::with_capacity(next.len());
    out.push_str(&next[..byte_pos]);
    for lc in ch.to_lowercase() {
        out.push(lc);
    }
    out.push_str(&next[byte_pos + ch.len_utf8()..]);
    out
}

fn has_alphabetic_content(s: &str) -> bool {
    s.chars()
        .any(|c| !is_placeholder_char(c) && c.is_alphabetic())
}

fn normalize_whitespace_and_breaks(text: &str) -> String {
    let unified = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut raw_lines: Vec<(String, bool)> = Vec::new();
    let mut saw_blank = false;

    for raw_line in unified.split('\n') {
        let cleaned = clean_line_whitespace(raw_line);
        if cleaned.is_empty() {
            if !raw_lines.is_empty() {
                saw_blank = true;
            }
        } else {
            raw_lines.push((cleaned, saw_blank));
            saw_blank = false;
        }
    }

    if raw_lines.is_empty() {
        return String::new();
    }

    let doc_has_blank_lines = raw_lines.iter().any(|(_, had_blank)| *had_blank);
    let mut paragraphs: Vec<String> = Vec::with_capacity(raw_lines.len());
    for (curr, had_blank) in raw_lines {
        if let Some(prev) = paragraphs.last_mut() {
            let next_is_lower = starts_with_lowercase_continuation(&curr);

            // Case 0: Repair already-corrupted `<fragment>.\n\nContinuation` splits
            // (dangling word, existential verb + determiner, number + unit, micro prepositional/gerund, gerund + adverb)
            if let Some(repaired) = try_repair_corrupted_period_split(prev, &curr) {
                *prev = repaired;
                continue;
            }

            // Join A: Speech verb / lead-in colon followed by quoted speech across blank line
            // (`le susurró:\n\n«Au... re... lio...»` -> `le susurró: «Au... re... lio...»`)
            if ends_with_visible_colon(prev) && starts_with_opening_quote(&curr) {
                *prev = format!("{} {}", prev.trim_end(), curr.trim_start());
                continue;
            }

            // Hard-wrapped single newline inside a blank-line-delimited document:
            // merge even after a period unless the next line opens dialogue/bullet.
            if doc_has_blank_lines && !had_blank && !starts_with_dialogue_or_bullet(&curr) {
                let prev_ended_comma = ends_with_comma_or_semicolon(prev);
                let fixed_curr = if prev_ended_comma {
                    lowercase_leading_word_if_titlecase(&curr)
                } else {
                    curr
                };
                *prev = format!("{} {}", prev.trim_end(), fixed_curr.trim_start());
                continue;
            }

            let is_terminal = ends_with_sentence_terminal(prev, next_is_lower, had_blank);
            let should_merge = if !is_terminal {
                if !had_blank {
                    // Case 1: Single newline wrap (single-newline-only document)
                    ends_with_dangling_word(prev)
                        || ends_with_mid_clause_punct(prev, next_is_lower, false)
                        || has_unclosed_quote_or_opener(prev)
                        || next_is_lower
                } else {
                    // Case 2: Blank line separating a broken mid-sentence fragment
                    ends_with_dangling_word(prev)
                        || ends_with_mid_clause_punct(prev, next_is_lower, true)
                        || has_unclosed_quote_or_opener(prev)
                        || (next_is_lower && has_any_uppercase(prev))
                }
            } else {
                false
            };

            if should_merge {
                let prev_ended_comma = ends_with_comma_or_semicolon(prev);
                let fixed_curr = if prev_ended_comma {
                    let next_word = first_visible_word(&curr).unwrap_or_default();
                    if should_lowercase_after_repair(None, true, &next_word) {
                        lowercase_leading_word_if_titlecase(&curr)
                    } else {
                        curr
                    }
                } else {
                    curr
                };
                *prev = format!("{} {}", prev.trim_end(), fixed_curr.trim_start());
                continue;
            }
        }
        paragraphs.push(curr);
    }

    paragraphs.join("\n\n")
}

/// Unwraps broken mid-sentence line breaks and scrubs invisible/excess whitespace
/// while keeping inline `[tag]` tokens untouched and preserving real paragraphs as `\n\n`.
pub fn unwrap_broken_lines_preserving_tags(raw: &str) -> String {
    if raw.trim().is_empty() {
        return String::new();
    }
    let (protected, tags) = protect_tags(raw);
    let unwrapped = normalize_whitespace_and_breaks(&protected);
    restore_tags(&unwrapped, &tags)
}

fn is_opening_punct(c: char) -> bool {
    matches!(c, '¿' | '¡' | '«' | '“' | '"' | '—' | '(' | '\'')
}

fn is_closing_quote_or_paren(c: char) -> bool {
    matches!(c, '»' | '”' | '"' | ')' | '’' | '\'')
}

fn normalize_ellipses_line(line: &str) -> String {
    // 1. Convert Unicode ellipsis, spaced dots `. . .`, `..`, and `....` -> `...`
    let step1 = line.replace('…', "...");
    let step2 = spaced_ellipsis_re().replace_all(&step1, "...");
    let step3 = multi_dot_re().replace_all(&step2, "...");

    // 2. Clean spaces immediately before `...` (when preceded by word/closing quote)
    //    and ensure trailing space after `...` when followed by text, opener, or tag placeholder
    let chars: Vec<char> = step3.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(step3.len() + 8);
    let mut i = 0usize;

    while i < len {
        if i + 2 < len && chars[i] == '.' && chars[i + 1] == '.' && chars[i + 2] == '.' {
            // Trim trailing spaces if preceded by a word or closing quote/paren (not tag/opener)
            let trimmed_len = out.trim_end_matches(' ').len();
            let char_before_spaces = out[..trimmed_len].chars().last();
            if char_before_spaces
                .is_some_and(|c| c.is_alphanumeric() || is_closing_quote_or_paren(c))
            {
                out.truncate(trimmed_len);
            }
            out.push_str("...");
            i += 3;

            // Ensure single space after `...` when followed by text, opener, or placeholder
            if i < len {
                let next = chars[i];
                if next.is_alphanumeric()
                    || is_opening_punct(next)
                    || next == PLACEHOLDER_START
                {
                    out.push(' ');
                }
            }
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }

    out
}

fn is_single_letter_acronym_dot(chars: &[char], dot_idx: usize) -> bool {
    // Protects patterns like `a.m.`, `p.m.`, `E.E.U.U.`, `U.S.A.`
    let prev_is_single_alpha = dot_idx >= 1
        && chars[dot_idx - 1].is_alphabetic()
        && (dot_idx < 2 || !chars[dot_idx - 2].is_alphabetic());
    let next_is_single_alpha_dot = dot_idx + 2 < chars.len()
        && chars[dot_idx + 1].is_alphabetic()
        && chars[dot_idx + 2] == '.';
    prev_is_single_alpha && next_is_single_alpha_dot
}

fn is_double_letter_acronym_mid_dot(chars: &[char], dot_idx: usize) -> bool {
    // Protects Spanish plural double-letter acronyms like `EE.UU.`, `RR.HH.`, `SS.MM.`, `AA.VV.`
    if dot_idx < 2 || dot_idx + 3 >= chars.len() {
        return false;
    }
    let before_boundary = dot_idx < 3 || !chars[dot_idx - 3].is_alphabetic();
    if !before_boundary {
        return false;
    }
    let a1 = chars[dot_idx - 2];
    let a2 = chars[dot_idx - 1];
    let b1 = chars[dot_idx + 1];
    let b2 = chars[dot_idx + 2];
    let end_dot = chars[dot_idx + 3] == '.';
    if !end_dot {
        return false;
    }
    a1.is_uppercase() && a2 == a1 && b1.is_uppercase() && b2 == b1
}

fn is_double_letter_acronym_end_dot(chars: &[char], dot_idx: usize) -> bool {
    dot_idx >= 5
        && chars[dot_idx - 3] == '.'
        && is_double_letter_acronym_mid_dot(chars, dot_idx - 3)
}

fn is_domain_or_ext_dot(chars: &[char], dot_idx: usize) -> bool {
    // Protects `youtube.com`, `Node.js`, `vs-studio.exe`, `report.json` without matching `viejos.Hasta` or `tarde.Es`
    if dot_idx == 0 || dot_idx + 1 >= chars.len() {
        return false;
    }
    if !chars[dot_idx - 1].is_alphanumeric() {
        return false;
    }
    let mut k = dot_idx + 1;
    while k < chars.len() && chars[k].is_alphanumeric() {
        k += 1;
    }
    if k == dot_idx + 1 {
        return false;
    }
    let ext_slice = &chars[dot_idx + 1..k];
    if !ext_slice
        .iter()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
    {
        return false;
    }
    let ext: String = ext_slice.iter().collect();
    KNOWN_DOMAIN_OR_EXT.contains(&ext.as_str())
}

fn is_decimal_comma(chars: &[char], comma_idx: usize) -> bool {
    comma_idx > 0
        && comma_idx + 1 < chars.len()
        && chars[comma_idx - 1].is_ascii_digit()
        && chars[comma_idx + 1].is_ascii_digit()
}

fn fix_punctuation_and_tag_spacing_line(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(line.len() + 16);
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];

        // Copy ellipses `...` untouched (already normalized in step 3)
        if ch == '.' && i + 2 < len && chars[i + 1] == '.' && chars[i + 2] == '.' {
            out.push_str("...");
            i += 3;
            continue;
        }

        // Tag placeholder: ensure clean spacing before & after
        if ch == PLACEHOLDER_START {
            if let Some(prev) = out.chars().last() {
                if !prev.is_whitespace() && !matches!(prev, '«' | '“' | '"' | '(' | '¿' | '¡' | '—')
                {
                    out.push(' ');
                }
            }
            while i < len {
                out.push(chars[i]);
                let done = chars[i] == PLACEHOLDER_END;
                i += 1;
                if done {
                    break;
                }
            }
            if i < len {
                let next = chars[i];
                if next.is_alphanumeric()
                    || is_opening_punct(next)
                    || next == PLACEHOLDER_START
                {
                    out.push(' ');
                }
            }
            continue;
        }

        // Remove stray space(s) immediately before `,`, `.`, `;`, `:`, `!`, `?`
        if matches!(ch, ',' | '.' | ';' | ':' | '!' | '?') {
            while out.ends_with(' ') {
                out.pop();
            }
            out.push(ch);

            let prev_char = if i > 0 { Some(chars[i - 1]) } else { None };
            let next_char = if i + 1 < len { Some(chars[i + 1]) } else { None };

            let need_space = match (ch, prev_char, next_char) {
                // Decimal `3.5`, `1.200`, `1,5` and times `3:00`, `02:30`
                ('.' | ',' | ':', Some(p), Some(n))
                    if p.is_ascii_digit() && n.is_ascii_digit() =>
                {
                    false
                }
                // URL scheme `http://`
                (':', _, Some('/')) => false,
                // Single-letter acronyms `a.m.`, `U.S.A.`, double-letter `EE.UU.`, and domains/exts `youtube.com`, `Node.js`
                ('.', _, Some(_))
                    if is_single_letter_acronym_dot(&chars, i)
                        || is_double_letter_acronym_mid_dot(&chars, i)
                        || is_domain_or_ext_dot(&chars, i) =>
                {
                    false
                }
                // Glued text / opener / tag after `,`, `.`, `;`, `:`
                (',' | '.' | ';' | ':', _, Some(n))
                    if n.is_alphanumeric() || is_opening_punct(n) || n == PLACEHOLDER_START =>
                {
                    true
                }
                // Glued text / opener / tag after `!`, `?` (not repeated `?!` or closing quotes)
                ('!' | '?', _, Some(n))
                    if n.is_alphanumeric() || is_opening_punct(n) || n == PLACEHOLDER_START =>
                {
                    true
                }
                _ => false,
            };

            if need_space {
                out.push(' ');
            }
            i += 1;
            continue;
        }

        // Remove stray space immediately after `¿`, `¡`, `«`, `“`, `(`
        if matches!(ch, '¿' | '¡') {
            out.push(ch);
            i += 1;
            while i < len && chars[i] == ' ' {
                i += 1;
            }
            continue;
        }

        if matches!(ch, '«' | '“' | '(') {
            if let Some(prev) = out.chars().last() {
                if prev.is_alphanumeric() || matches!(prev, '.' | ',' | ';' | ':' | '!' | '?') {
                    out.push(' ');
                }
            }
            out.push(ch);
            i += 1;
            while i < len && chars[i] == ' ' {
                i += 1;
            }
            continue;
        }

        // Remove stray space immediately before `»`, `”`, `)` and ensure space after before text/opener
        if matches!(ch, '»' | '”' | ')') {
            while out.ends_with(' ') {
                out.pop();
            }
            out.push(ch);
            if i + 1 < len {
                let next = chars[i + 1];
                if next.is_alphanumeric()
                    || is_opening_punct(next)
                    || next == PLACEHOLDER_START
                {
                    out.push(' ');
                }
            }
            i += 1;
            continue;
        }

        out.push(ch);
        i += 1;
    }

    // Collapse any double spaces introduced around tags/punctuation
    let mut collapsed = String::with_capacity(out.len());
    let mut prev_space = false;
    for ch in out.chars() {
        if ch == ' ' {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    collapsed.trim().to_string()
}

fn is_abbreviation_before_dot(chars: &[char], dot_idx: usize) -> bool {
    let mut k = dot_idx;
    while k > 0 && chars[k - 1].is_alphabetic() {
        k -= 1;
    }
    let word: String = chars[k..dot_idx].iter().collect();
    if word.is_empty() {
        return false;
    }
    if word.chars().count() == 1 {
        return true;
    }
    let norm = strip_accents_lower(&word);
    SPANISH_ABBREVS.contains(&norm.as_str())
}

fn is_decimal_dot(chars: &[char], dot_idx: usize) -> bool {
    dot_idx > 0
        && dot_idx + 1 < chars.len()
        && chars[dot_idx - 1].is_ascii_digit()
        && chars[dot_idx + 1].is_ascii_digit()
}

fn is_time_colon(chars: &[char], colon_idx: usize) -> bool {
    colon_idx > 0
        && colon_idx + 1 < chars.len()
        && chars[colon_idx - 1].is_ascii_digit()
        && chars[colon_idx + 1].is_ascii_digit()
}

fn is_ellipsis_dot(chars: &[char], dot_idx: usize) -> bool {
    let prev_dot = dot_idx > 0 && chars[dot_idx - 1] == '.';
    let next_dot = dot_idx + 1 < chars.len() && chars[dot_idx + 1] == '.';
    prev_dot || next_dot
}

fn restore_spanish_openers_line(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    if len == 0 {
        return String::new();
    }

    // Precompute which straight quotes `"` are opening vs closing
    let mut is_opening_straight_quote = vec![false; len];
    let mut in_straight = false;
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '"' {
            if !in_straight {
                is_opening_straight_quote[idx] = true;
                in_straight = true;
            } else {
                in_straight = false;
            }
        }
    }

    // Collect (insert_char_index, opener_char) for clauses ending in `?` / `!` missing `¿` / `¡`
    let mut insertions: Vec<(usize, char)> = Vec::new();
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];
        if ch == '?' || ch == '!' {
            let cluster_start = i;
            let mut has_q = false;
            let mut has_e = false;
            let first_mark = ch;
            while i < len && (chars[i] == '?' || chars[i] == '!') {
                if chars[i] == '?' {
                    has_q = true;
                }
                if chars[i] == '!' {
                    has_e = true;
                }
                i += 1;
            }

            let target_opener = if has_q && !has_e {
                '¿'
            } else if has_e && !has_q {
                '¡'
            } else if first_mark == '?' {
                '¿'
            } else {
                '¡'
            };

            // Scan backward to find:
            //  - `clause_start`: nearest hard boundary (`.`, `!`, `?`, `:`, `«`, `“`, opening `"`, `—`)
            //    or soft boundary (`[tag]`, `,`, `;`)
            //  - `already_open`: whether matching opener already exists before this mark (even before a tag/comma/ellipsis)
            let mut clause_start = 0usize;
            let mut found_soft_boundary = false;
            let mut already_open = false;

            let mut j = cluster_start;
            while j > 0 {
                j -= 1;
                let prev = chars[j];
                if prev == target_opener {
                    already_open = true;
                    break;
                }
                if prev == PLACEHOLDER_END {
                    if !found_soft_boundary {
                        clause_start = j + 1;
                        found_soft_boundary = true;
                    }
                    // Continue scanning past placeholder solely to check if opener already precedes the tag
                    continue;
                }
                if is_placeholder_char(prev) {
                    continue;
                }

                // Soft clause boundary: `,` (non-decimal) or `;` for Spanish vocatives & subordinate clauses
                // e.g. `Mateo, qué haces aquí?` -> `Mateo, ¿qué haces aquí?`, while keeping `¿Qué haces, Mateo?` intact!
                if (prev == ';' || (prev == ',' && !is_decimal_comma(&chars, j)))
                    && !found_soft_boundary
                    && chars[j + 1..cluster_start]
                        .iter()
                        .any(|c| c.is_alphanumeric())
                {
                    clause_start = j + 1;
                    found_soft_boundary = true;
                    continue;
                }

                let is_hard_boundary = match prev {
                    '!' | '?' | '«' | '“' | '—' => true,
                    '"' => is_opening_straight_quote[j],
                    ':' => !is_time_colon(&chars, j),
                    '.' => {
                        if is_ellipsis_dot(&chars, j)
                            || is_single_letter_acronym_dot(&chars, j)
                            || is_double_letter_acronym_mid_dot(&chars, j)
                            || is_double_letter_acronym_end_dot(&chars, j)
                            || is_domain_or_ext_dot(&chars, j)
                        {
                            false
                        } else {
                            !is_decimal_dot(&chars, j) && !is_abbreviation_before_dot(&chars, j)
                        }
                    }
                    _ => false,
                };

                if is_hard_boundary {
                    if !found_soft_boundary {
                        clause_start = j + 1;
                    }
                    break;
                }
            }

            if !already_open {
                // Advance past whitespace, closing quotes/parens (e.g. `?» ¡Corre!`),
                // and any leading placeholders to the first word/char of the clause
                let mut ins = clause_start;
                while ins < cluster_start {
                    let c = chars[ins];
                    let is_closing_straight = c == '"' && !is_opening_straight_quote[ins];
                    if c.is_whitespace()
                        || is_placeholder_char(c)
                        || matches!(c, '»' | '”' | ')' | '’')
                        || is_closing_straight
                    {
                        ins += 1;
                    } else {
                        break;
                    }
                }
                // Only insert if there is actual spoken content before the `?`/`!`
                if ins < cluster_start && chars[ins] != target_opener {
                    insertions.push((ins, target_opener));
                }
            }
            continue;
        }
        i += 1;
    }

    if insertions.is_empty() {
        return line.to_string();
    }

    insertions.sort_by_key(|&(pos, _)| pos);
    let mut out = String::with_capacity(line.len() + insertions.len() * 2);
    let mut next_ins = 0usize;
    for (idx, &ch) in chars.iter().enumerate() {
        while next_ins < insertions.len() && insertions[next_ins].0 == idx {
            out.push(insertions[next_ins].1);
            next_ins += 1;
        }
        out.push(ch);
    }
    out
}

fn smart_capitalize_line(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(line.len());
    let mut expect_cap = true;
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];

        // Skip tag placeholders without disturbing `expect_cap`
        if is_placeholder_char(ch) {
            out.push(ch);
            i += 1;
            continue;
        }

        // Ellipsis `...`: NEVER force capitalization after intentional continuation
        if ch == '.' && i + 2 < len && chars[i + 1] == '.' && chars[i + 2] == '.' {
            out.push_str("...");
            expect_cap = false;
            i += 3;
            continue;
        }

        // Colon `:`: NEVER force capitalization after continuation
        if ch == ':' {
            out.push(':');
            expect_cap = false;
            i += 1;
            continue;
        }

        if ch.is_alphabetic() {
            if expect_cap {
                for up in ch.to_uppercase() {
                    out.push(up);
                }
                expect_cap = false;
            } else {
                out.push(ch);
            }
            i += 1;
            continue;
        }

        if ch.is_ascii_digit() {
            out.push(ch);
            expect_cap = false;
            i += 1;
            continue;
        }

        if ch == '!' || ch == '?' {
            out.push(ch);
            // If immediately followed by `,` or `;` (e.g. `¡Hola!, dijo`), keep continuation lowercase
            let mut k = i + 1;
            while k < len && (chars[k] == '!' || chars[k] == '?' || is_closing_quote_or_paren(chars[k])) {
                k += 1;
            }
            if !(k < len && (chars[k] == ',' || chars[k] == ';')) {
                expect_cap = true;
            }
            i += 1;
            continue;
        }

        if ch == '.' {
            out.push('.');
            if !is_decimal_dot(&chars, i)
                && !is_abbreviation_before_dot(&chars, i)
                && !is_single_letter_acronym_dot(&chars, i)
                && !is_double_letter_acronym_mid_dot(&chars, i)
                && !is_double_letter_acronym_end_dot(&chars, i)
                && !is_domain_or_ext_dot(&chars, i)
            {
                expect_cap = true;
            }
            i += 1;
            continue;
        }

        // Whitespace and openers (`¿`, `¡`, `«`, `“`, `"`, `—`, `(`, `'`) keep `expect_cap`
        out.push(ch);
        i += 1;
    }

    out
}

fn find_sentence_spans(line: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let plain: Vec<char> = chars.iter().map(|&(_, c)| c).collect();
    let len = plain.len();
    let mut spans = Vec::new();
    let mut start_byte = 0usize;
    let mut i = 0usize;

    while i < len {
        let ch = plain[i];
        if ch == '.' && i + 2 < len && plain[i + 1] == '.' && plain[i + 2] == '.' {
            i += 3;
            continue;
        }
        let is_term = match ch {
            '!' | '?' => true,
            '.' => {
                !is_decimal_dot(&plain, i)
                    && !is_abbreviation_before_dot(&plain, i)
                    && !is_single_letter_acronym_dot(&plain, i)
                    && !is_double_letter_acronym_mid_dot(&plain, i)
                    && !is_double_letter_acronym_end_dot(&plain, i)
                    && !is_domain_or_ext_dot(&plain, i)
            }
            _ => false,
        };
        if is_term {
            let mut k = i + 1;
            while k < len && (matches!(plain[k], '!' | '?') || is_closing_quote_or_paren(plain[k]))
            {
                k += 1;
            }
            let end_byte = if k < len { chars[k].0 } else { line.len() };
            spans.push((start_byte, end_byte));
            start_byte = end_byte;
            i = k;
            continue;
        }
        i += 1;
    }

    if start_byte < line.len() {
        spans.push((start_byte, line.len()));
    }
    spans
}

fn breath_pivot_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i) (?:sin embargo|mientras tanto|hasta que|aunque|pero) ")
            .expect("valid breath pivot regex")
    })
}

fn insert_breath_commas_in_sentence(sentence: &str) -> String {
    if count_spoken_words(sentence) <= 20 {
        return sentence.to_string();
    }

    for m in breath_pivot_re().find_iter(sentence) {
        let pos = m.start();
        if pos == 0 {
            continue;
        }
        let before = &sentence[..pos];
        let before_trimmed = before.trim_end();
        let last_ok = before_trimmed
            .chars()
            .last()
            .is_some_and(|c| c.is_alphanumeric() || is_closing_quote_or_paren(c));
        let has_break = before.contains(',')
            || before.contains(';')
            || before.contains(':')
            || before.contains("...")
            || before.contains('…');
        if last_ok && !has_break && count_spoken_words(before) >= 8 {
            let mut out = String::with_capacity(sentence.len() + 1);
            out.push_str(before);
            out.push(',');
            out.push_str(&sentence[pos..]);
            return out;
        }
    }

    sentence.to_string()
}

fn add_breath_commas_line(line: &str) -> String {
    let spans = find_sentence_spans(line);
    if spans.is_empty() {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len() + 4);
    for (start, end) in spans {
        out.push_str(&insert_breath_commas_in_sentence(&line[start..end]));
    }
    out
}

fn ensure_terminal_punctuation_line(line: &str) -> String {
    let trimmed = line.trim_end();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(last) = trimmed.chars().last() {
        if last.is_alphanumeric() {
            return format!("{trimmed}.");
        }
    }
    trimmed.to_string()
}

pub fn polish_spanish_script(raw: &str) -> PolishResult {
    if raw.trim().is_empty() {
        return PolishResult {
            polished_text: String::new(),
            changes_applied: Vec::new(),
        };
    }

    let mut changes: Vec<String> = Vec::new();

    // 0. Editorial clutter stripping & explicit vocal-cue conversion BEFORE protecting `[tag]`s
    //    so newly converted tags like `[whisper]` are protected and spaced consistently.
    let editorial = crate::script_cleaner::clean_editorial_script(raw, true);
    changes.extend(editorial.changes);
    let (protected, tags) = protect_tags(&editorial.cleaned_text);

    // 1. Line breaks & whitespace
    let after_ws = normalize_whitespace_and_breaks(&protected);
    if after_ws != protected {
        changes.push("Espacios y saltos de línea normalizados".to_string());
    }

    // Process each non-empty line independently while preserving blank paragraph separators
    let mut ellipsis_changed = false;
    let mut punct_changed = false;
    let mut openers_changed = false;
    let mut caps_changed = false;
    let mut breath_changed = false;
    let mut terminal_changed = false;

    let mut out_lines: Vec<String> = Vec::new();
    for line in after_ws.split('\n') {
        if line.is_empty() {
            out_lines.push(String::new());
            continue;
        }

        let s_ell = normalize_ellipses_line(line);
        if s_ell != line {
            ellipsis_changed = true;
        }

        let s_punct = fix_punctuation_and_tag_spacing_line(&s_ell);
        if s_punct != s_ell {
            punct_changed = true;
        }

        let s_open = restore_spanish_openers_line(&s_punct);
        if s_open != s_punct {
            openers_changed = true;
        }

        let s_cap = smart_capitalize_line(&s_open);
        if s_cap != s_open {
            caps_changed = true;
        }

        let s_breath = add_breath_commas_line(&s_cap);
        if s_breath != s_cap {
            breath_changed = true;
        }

        let s_term = ensure_terminal_punctuation_line(&s_breath);
        if s_term != s_breath {
            terminal_changed = true;
        }

        out_lines.push(s_term);
    }

    if ellipsis_changed {
        changes.push("Puntos suspensivos normalizados (...)".to_string());
    }
    if punct_changed {
        changes.push("Puntuación pegada y espacios corregidos".to_string());
    }
    if openers_changed {
        changes.push("Signos de apertura españoles restaurados (¿ / ¡)".to_string());
    }
    if caps_changed {
        changes.push("Mayúsculas iniciales corregidas".to_string());
    }
    if breath_changed {
        changes.push("Comas prosódicas de respiración agregadas".to_string());
    }
    if terminal_changed {
        changes.push("Punto final añadido para cerrar cadencia".to_string());
    }

    let rejoined = out_lines.join("\n");
    let polished_text = restore_tags(&rejoined, &tags);

    PolishResult {
        polished_text,
        changes_applied: changes,
    }
}
