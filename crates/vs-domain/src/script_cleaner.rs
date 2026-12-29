use std::sync::OnceLock;

use regex::Regex;

use crate::text::strip_accents_lower;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanEditorialResult {
    pub cleaned_text: String,
    pub changes: Vec<String>,
}

const PREAMBLE_PREFIXES: &[&str] = &[
    "aqui tienes",
    "claro, aqui",
    "claro aqui",
    "por supuesto",
    "este es tu guion",
    "a continuacion",
    "guion optimizado",
    "guion para narracion",
    "guion de ",
    "perfecto, aqui",
    "perfecto aqui",
];

const OUTRO_PREFIXES: &[&str] = &[
    "quieres que",
    "¿quieres que",
    "si quieres puedo",
    "avisame si",
    "espero que te",
    "dime si necesitas",
    "te gustaria que",
    "¿te gustaria que",
    "puedo ajustarlo",
    "si deseas que",
];

const HEADER_PREFIXES: &[&str] = &[
    "escena ",
    "escena:",
    "parte ",
    "capitulo ",
    "acto ",
    "intro:",
    "introduccion:",
    "gancho:",
    "hook:",
    "desarrollo:",
    "climax:",
    "desenlace:",
    "cierre:",
    "final:",
    "outro:",
    "cta:",
    "titulo:",
    "subtitulo:",
    "notas de produccion:",
    "indicaciones:",
    "musica:",
    "efectos:",
    "visual:",
    "imagen:",
    "prompt:",
    "b-roll:",
    "broll:",
];

const PROD_KEYWORDS: &[&str] = &[
    "musica",
    "sfx",
    "sonido",
    "efecto",
    "plano",
    "camara",
    "corte",
    "fade",
    "zoom",
    "transicion",
    "imagen",
    "video",
    "escena",
    "de fondo",
    "b-roll",
    "broll",
    "subtitulo",
    "pantalla",
    "bgm",
    "ambiente",
    "golpe musical",
    "redoble",
    "volumen",
    "close up",
    "wide shot",
    "beat musical",
    "toma aerea",
    "paneo",
];

fn standalone_timestamp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^[\[(]?\d{1,2}:\d{2}(?::\d{2})?(?:\s*[-–—]\s*\d{1,2}:\d{2}(?::\d{2})?)?[\])]?$")
            .expect("valid standalone timestamp regex")
    })
}

fn leading_timestamp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:[\[(]\d{1,2}:\d{2}(?::\d{2})?(?:\s*[-–—]\s*\d{1,2}:\d{2}(?::\d{2})?)?[\])]\s*:?\s*|\d{1,2}:\d{2}(?::\d{2})?(?:\s*[-–—]\s*\d{1,2}:\d{2}(?::\d{2})?)?(?:\s*:\s+|\s+))",
        )
        .expect("valid leading timestamp regex")
    })
}

fn role_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:\*\*|__|\*)?\s*(?:narrador|locutor|voz en off|voz|voiceover|vo|texto|gui[oó]n)\s*(?:\*\*|__|\*)?\s*:\s*(?:\*\*|__|\*)?\s*")
            .expect("valid role prefix regex")
    })
}

fn url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"https?://\S+").expect("valid url regex"))
}

fn hashtag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(^|[\s\u{00A0}])#[\p{L}\p{N}_]+").expect("valid hashtag regex")
    })
}

fn paren_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\(([^()\n]{1,120})\)|\{([^{}\n]{1,120})\}").expect("valid paren cue regex"))
}

fn md_bold_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\*\*([^*\n]+?)\*\*|__([^_\n]+?)__|~~([^~\n]+?)~~|`([^`\n]+?)`").expect("valid md bold regex"))
}

fn md_italic_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\*([^*\s\n](?:[^*\n]*[^*\s\n])?)\*").expect("valid md italic regex"))
}

fn push_unique(changes: &mut Vec<String>, msg: &str) {
    if !changes.iter().any(|c| c == msg) {
        changes.push(msg.to_string());
    }
}

fn is_emoji_or_pictograph(ch: char) -> bool {
    let u = ch as u32;
    (0x1F300..=0x1FAFF).contains(&u)
        || (0x2600..=0x27BF).contains(&u)
        || ch == '\u{FE0F}'
        || ch == '\u{200D}'
}

fn is_divider_line(trimmed: &str) -> bool {
    if trimmed.chars().count() < 3 {
        return false;
    }
    let non_ws: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if non_ws.len() < 3 {
        return false;
    }
    let first = non_ws[0];
    matches!(first, '-' | '*' | '_' | '=' | '—' | '–') && non_ws.iter().all(|&c| c == first)
}

fn strip_outer_md_wrappers(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        if cur.starts_with("**") && cur.ends_with("**") && cur.len() > 4 {
            cur = cur[2..cur.len() - 2].trim();
        } else if cur.starts_with("__") && cur.ends_with("__") && cur.len() > 4 {
            cur = cur[2..cur.len() - 2].trim();
        } else if cur.starts_with('*') && cur.ends_with('*') && cur.len() > 2 {
            cur = cur[1..cur.len() - 1].trim();
        } else {
            break;
        }
    }
    cur
}

fn is_markdown_heading_line(trimmed: &str) -> bool {
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    (1..=6).contains(&hashes) && trimmed.chars().nth(hashes).is_some_and(|c| c.is_whitespace())
}

fn is_preamble_line(trimmed: &str) -> bool {
    let norm = strip_accents_lower(strip_outer_md_wrappers(trimmed));
    PREAMBLE_PREFIXES.iter().any(|p| norm.starts_with(p))
}

fn is_outro_line(trimmed: &str) -> bool {
    let norm = strip_accents_lower(strip_outer_md_wrappers(trimmed));
    OUTRO_PREFIXES.iter().any(|p| norm.starts_with(p))
}

fn is_scene_or_prod_header(trimmed: &str) -> bool {
    let unwrapped = strip_outer_md_wrappers(trimmed);
    if unwrapped.chars().count() > 90 || unwrapped.is_empty() {
        return false;
    }
    let norm = strip_accents_lower(unwrapped);
    HEADER_PREFIXES.iter().any(|p| norm.starts_with(p))
}

fn is_hashtag_only_line(trimmed: &str) -> bool {
    let mut saw_any = false;
    for tok in trimmed.split_whitespace() {
        if !tok.starts_with('#') || tok.len() < 2 {
            return false;
        }
        saw_any = true;
    }
    saw_any
}

fn has_production_keyword(inner_norm: &str) -> bool {
    PROD_KEYWORDS.iter().any(|kw| inner_norm.contains(kw))
}

fn map_vocal_cue_to_tag(inner_norm: &str) -> Option<&'static str> {
    let clean = inner_norm
        .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    match clean.as_str() {
        "susurrando" | "susurro" | "en voz baja" | "voz baja" | "bajando la voz" | "al oido" => {
            Some("[whisper]")
        }
        "riendose" | "risa burlona" | "burlon" | "sarcastico" | "con ironia" | "ironico" => {
            Some("[sarcastic]")
        }
        "pausa" | "pausa breve" | "pausa corta" => Some("[pause 400ms]"),
        "pausa larga" | "pausa dramatica" | "silencio" => Some("[pause 800ms]"),
        "tenso" | "con tension" | "suspenso" => Some("[tense]"),
        "dramatico" | "con enfasis" => Some("[dramatic]"),
        "triste" | "melancolico" => Some("[melancholic]"),
        "enojado" | "furioso" | "gritando" => Some("[angry]"),
        "urgente" | "rapido" | "acelerando" => Some("[urgent]"),
        "lento" | "despacio" => Some("[slow]"),
        _ => None,
    }
}

fn is_standalone_prod_direction_line(trimmed: &str) -> bool {
    let t = strip_outer_md_wrappers(trimmed);
    if t.len() < 3 {
        return false;
    }
    let wrapped = (t.starts_with('(') && t.ends_with(')'))
        || (t.starts_with('{') && t.ends_with('}'));
    if !wrapped {
        return false;
    }
    let inner = &t[1..t.len() - 1];
    // Never match nested pairs like `(a) texto (b)`
    if inner.contains('(') || inner.contains(')') || inner.contains('{') || inner.contains('}') {
        return false;
    }
    let inner_norm = strip_accents_lower(inner);
    has_production_keyword(&inner_norm)
}

fn strip_leading_md_or_bullet(line: &str) -> (String, bool) {
    let mut s = line.trim_start();
    let mut changed = false;
    loop {
        if let Some(rest) = s.strip_prefix("> ") {
            s = rest.trim_start();
            changed = true;
        } else if let Some(rest) = s.strip_prefix("- ") {
            s = rest.trim_start();
            changed = true;
        } else if let Some(rest) = s.strip_prefix("* ") {
            s = rest.trim_start();
            changed = true;
        } else if let Some(rest) = s.strip_prefix("• ") {
            s = rest.trim_start();
            changed = true;
        } else {
            break;
        }
    }
    (s.to_string(), changed)
}

fn clean_inline_editorial(
    line: &str,
    convert_vocal_cues: bool,
    changes: &mut Vec<String>,
) -> String {
    let (mut cur, bullet_changed) = strip_leading_md_or_bullet(line);
    if bullet_changed {
        push_unique(changes, "Formato Markdown y acotaciones limpiados");
    }

    let after_ts = leading_timestamp_re().replace(&cur, "").to_string();
    if after_ts != cur {
        cur = after_ts;
        push_unique(changes, "Timestamps no hablados eliminados");
    }

    let after_role = role_prefix_re().replace(&cur, "").to_string();
    if after_role != cur {
        cur = after_role;
        push_unique(changes, "Encabezados y prefijos de locutor eliminados");
    }

    // Inline Markdown formatting (keep spoken inner text)
    let after_bold = md_bold_re()
        .replace_all(&cur, |caps: &regex::Captures| {
            caps.get(1)
                .or_else(|| caps.get(2))
                .or_else(|| caps.get(3))
                .or_else(|| caps.get(4))
                .map_or("", |m| m.as_str())
                .to_string()
        })
        .to_string();
    let after_md = md_italic_re().replace_all(&after_bold, "$1").to_string();
    if after_md != cur {
        cur = after_md;
        push_unique(changes, "Formato Markdown y acotaciones limpiados");
    }

    // Smart parenthetical & curly-brace cues
    let mut converted_cue = false;
    let mut stripped_prod = false;
    let after_parens = paren_cue_re()
        .replace_all(&cur, |caps: &regex::Captures| {
            let inner = caps
                .get(1)
                .or_else(|| caps.get(2))
                .map_or("", |m| m.as_str())
                .trim();
            let norm = strip_accents_lower(inner);
            if inner.chars().count() <= 45 {
                if let Some(tag) = map_vocal_cue_to_tag(&norm) {
                    if convert_vocal_cues {
                        converted_cue = true;
                        return format!(" {tag} ");
                    } else {
                        stripped_prod = true;
                        return " ".to_string();
                    }
                }
            }
            if has_production_keyword(&norm) {
                stripped_prod = true;
                return " ".to_string();
            }
            caps.get(0).map_or("", |m| m.as_str()).to_string()
        })
        .to_string();
    if converted_cue {
        push_unique(changes, "Indicaciones vocales convertidas a etiquetas");
    }
    if stripped_prod {
        push_unique(changes, "Acotaciones de cámara/música/SFX eliminadas");
    }
    cur = after_parens;

    // Remove URLs (preserves bare domains like youtube.com / Node.js)
    let after_url = url_re().replace_all(&cur, " ").to_string();
    if after_url != cur {
        cur = after_url;
        push_unique(changes, "Enlaces, hashtags y emojis eliminados");
    }

    // Remove inline #hashtags (keeps surrounding whitespace)
    let after_hash = hashtag_re().replace_all(&cur, "$1").to_string();
    if after_hash != cur {
        cur = after_hash;
        push_unique(changes, "Enlaces, hashtags y emojis eliminados");
    }

    // Strip emojis & pictographs
    let after_emoji: String = cur.chars().filter(|&c| !is_emoji_or_pictograph(c)).collect();
    if after_emoji != cur {
        cur = after_emoji;
        push_unique(changes, "Enlaces, hashtags y emojis eliminados");
    }

    // Collapse excess horizontal spaces while leaving PUA placeholders untouched
    let mut collapsed = String::with_capacity(cur.len());
    let mut prev_ws = false;
    for ch in cur.chars() {
        if ch == ' ' || ch == '\t' || ch == '\u{00A0}' {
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

/// Strips non-spoken editorial/LLM/production clutter (ChatGPT preambles/outros,
/// scene headings, role prefixes, dividers, timestamps, Markdown, emojis, URLs,
/// hashtags, and camera/music/SFX directions) while preserving story text,
/// narrative parentheticals, bare domains, clock times, dialogue dashes, and PUA placeholders.
fn syllable_ellipsis_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|(?P<lead>[^\p{L}]))(?P<seq>(?:\p{L}{1,4}(?:\.{2,}|…)\s*){2,}\p{L}{1,4})(?P<trail>\.{2,}|…)?")
            .expect("valid syllable ellipsis regex")
    })
}

fn ellipsis_sep_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:\.{2,}|…)\s*").expect("valid ellipsis sep regex"))
}

fn is_standalone_short_spanish_word(tok: &str) -> bool {
    matches!(
        strip_accents_lower(tok).as_str(),
        "a" | "y" | "o" | "u" | "e"
            | "no" | "si" | "ya" | "yo" | "tu" | "el" | "la" | "lo" | "le"
            | "me" | "te" | "se" | "mi" | "su" | "es" | "ha" | "va" | "vi"
            | "di" | "ve" | "en" | "de" | "al" | "un"
            | "que" | "por" | "con" | "mas" | "sin" | "los" | "las" | "uno"
            | "una" | "dos" | "era" | "fue" | "voy" | "soy" | "son" | "hay"
            | "hoy" | "ahi" | "ver" | "ser" | "dar" | "tan" | "muy" | "mal"
            | "eso" | "esa" | "ese" | "fin" | "ven" | "sal" | "luz" | "voz"
            | "nos" | "les" | "sus" | "mis" | "tus" | "dia" | "vez" | "mil"
            | "sol" | "mar" | "rey" | "bien" | "pero" | "como" | "para"
            | "todo" | "nada" | "aqui" | "alla" | "esto" | "algo" | "solo"
    )
}

/// Collapses broken syllable-split words across ellipses (`«Au... re... lio...»` -> `«Aurelio...»`)
/// so TTS pronounces the word cleanly in one breath instead of three clipped pseudo-words.
/// Real dramatic pauses between common standalone words (`"no... sé... yo..."`) are preserved.
fn collapse_syllable_ellipses(line: &str, changes: &mut Vec<String>) -> String {
    let sep_re = ellipsis_sep_re();
    let mut changed = false;
    let out = syllable_ellipsis_re().replace_all(line, |caps: &regex::Captures<'_>| {
        let lead = caps.name("lead").map(|m| m.as_str()).unwrap_or("");
        let seq = caps.name("seq").map(|m| m.as_str()).unwrap_or("");
        let trail = caps.name("trail").map(|m| m.as_str()).unwrap_or("");
        let parts: Vec<&str> = sep_re.split(seq).filter(|p| !p.is_empty()).collect();
        if parts.len() < 3 {
            return caps[0].to_string();
        }
        // Only collapse when trailing syllables are lowercase, unaccented (unlike real verbs such as "pasó"),
        // and the majority of chunks aren't standalone Spanish words (protects "¿Qué... pasó... al final?").
        let tail_lower = parts[1..]
            .iter()
            .all(|p| p.chars().all(|c| c.is_lowercase()));
        let tail_has_accent = parts[1..]
            .iter()
            .any(|p| p.chars().any(|c| "áéíóúü".contains(c)));
        let non_stop_count = parts
            .iter()
            .filter(|p| !is_standalone_short_spanish_word(p))
            .count();
        if !tail_lower || tail_has_accent || non_stop_count * 2 < parts.len() {
            return caps[0].to_string();
        }
        changed = true;
        format!("{lead}{}{}", parts.concat(), trail)
    });
    if changed {
        push_unique(changes, "Sílabas partidas con puntos suspensivos unidas");
    }
    out.into_owned()
}

pub fn clean_editorial_script(raw: &str, convert_vocal_cues: bool) -> CleanEditorialResult {
    if raw.trim().is_empty() {
        return CleanEditorialResult {
            cleaned_text: String::new(),
            changes: Vec::new(),
        };
    }

    let unified = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut changes: Vec<String> = Vec::new();
    let mut kept_lines: Vec<String> = Vec::new();
    let mut saw_content = false;

    for raw_line in unified.split('\n') {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if saw_content && kept_lines.last().is_some_and(|l| !l.is_empty()) {
                kept_lines.push(String::new());
            }
            continue;
        }

        let trimmed_clean: String = trimmed
            .chars()
            .filter(|&c| !is_emoji_or_pictograph(c))
            .collect();
        let trimmed_no_emoji = trimmed_clean.trim();
        if trimmed_no_emoji.is_empty() {
            push_unique(&mut changes, "Enlaces, hashtags y emojis eliminados");
            continue;
        }

        if is_divider_line(trimmed_no_emoji) {
            push_unique(&mut changes, "Separadores decorativos eliminados");
            continue;
        }
        if is_markdown_heading_line(trimmed_no_emoji) {
            push_unique(&mut changes, "Encabezados y prefijos de locutor eliminados");
            continue;
        }
        if !saw_content && is_preamble_line(trimmed_no_emoji) {
            push_unique(&mut changes, "Intro/cierre de asistente eliminado");
            continue;
        }
        if is_scene_or_prod_header(trimmed_no_emoji) {
            push_unique(&mut changes, "Encabezados y prefijos de locutor eliminados");
            continue;
        }
        if standalone_timestamp_re().is_match(trimmed_no_emoji) {
            push_unique(&mut changes, "Timestamps no hablados eliminados");
            continue;
        }
        if is_hashtag_only_line(trimmed_no_emoji) {
            push_unique(&mut changes, "Enlaces, hashtags y emojis eliminados");
            continue;
        }
        if is_standalone_prod_direction_line(trimmed_no_emoji) {
            push_unique(&mut changes, "Acotaciones de cámara/música/SFX eliminadas");
            continue;
        }

        let cleaned = clean_inline_editorial(raw_line, convert_vocal_cues, &mut changes);
        let cleaned = collapse_syllable_ellipses(&cleaned, &mut changes);
        if cleaned.is_empty() {
            continue;
        }
        saw_content = true;
        kept_lines.push(cleaned);
    }

    // Trim trailing blank lines and assistant outro lines
    loop {
        while kept_lines.last().is_some_and(String::is_empty) {
            kept_lines.pop();
        }
        if kept_lines.last().is_some_and(|l| is_outro_line(l)) {
            kept_lines.pop();
            push_unique(&mut changes, "Intro/cierre de asistente eliminado");
            continue;
        }
        break;
    }

    CleanEditorialResult {
        cleaned_text: kept_lines.join("\n"),
        changes,
    }
}
