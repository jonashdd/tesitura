use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::director::classify_niche_heuristic;
use crate::error::DomainError;
use crate::playbook::{Playbook, PlaybookCatalog};
use crate::punctuation::{polish_spanish_script, unwrap_broken_lines_preserving_tags};
use crate::script::{Emotion, Pace};
use crate::text::{count_words, normalize_ws, pick_emphasis, strip_accents_lower};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TagCategory {
    Acting,
    Intimacy,
    Reaction,
    Pacing,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct AudioTagDef {
    pub canonical: &'static str,
    pub label_es: &'static str,
    pub description_es: &'static str,
    pub aliases: &'static [&'static str],
    pub category: TagCategory,
    pub style_bucket: &'static str,
    pub reaction_sound: Option<&'static str>,
    pub instruct_en: &'static str,
    pub tempo_factor: f32,
    pub gain_db: f32,
    pub pre_pause_ms: u32,
    pub example_token: &'static str,
}

pub const AUDIO_TAG_CATALOG: &[AudioTagDef] = &[
    // ── ACTUACIÓN Y EMOCIÓN (14 tags) ───────────────────────────────────────
    AudioTagDef {
        canonical: "thoughtful",
        label_es: "Pensativo",
        description_es: "Voz reflexiva de locutor con peso narrativo y calma profunda",
        aliases: &["pensativo", "pensativa", "reflexivo", "reflexiva", "narrador", "reflective"],
        category: TagCategory::Acting,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "calm reflective tone",
        tempo_factor: 0.97,
        gain_db: 0.0,
        pre_pause_ms: 0,
        example_token: "[thoughtful]",
    },
    AudioTagDef {
        canonical: "tense",
        label_es: "Tenso / Suspenso",
        description_es: "Suspenso contenido y ritmo medido de intriga creciente",
        aliases: &["tenso", "tensa", "suspenso", "tension", "suspense", "inquietante", "mysterious", "misterioso"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "low tense suspenseful tone",
        tempo_factor: 0.98,
        gain_db: 0.5,
        pre_pause_ms: 160,
        example_token: "[tense]",
    },
    AudioTagDef {
        canonical: "dramatic",
        label_es: "Dramático",
        description_es: "Locutor cinematográfico con resonancia grave y peso en el remate",
        aliases: &["dramatico", "dramatica", "epico", "epica", "solemne"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "deep dramatic resonant tone",
        tempo_factor: 0.95,
        gain_db: 1.0,
        pre_pause_ms: 180,
        example_token: "[dramatic]",
    },
    AudioTagDef {
        canonical: "menacing",
        label_es: "Amenazante",
        description_es: "Grave, frío y ominoso con quietud intimidante",
        aliases: &["amenazante", "oscuro", "oscura", "siniestro", "siniestra", "escalofrio", "ominous"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "low dark ominous tone",
        tempo_factor: 0.93,
        gain_db: 0.4,
        pre_pause_ms: 200,
        example_token: "[menacing]",
    },
    AudioTagDef {
        canonical: "urgent",
        label_es: "Urgente",
        description_es: "Impulso acelerado y presión dramática creciente",
        aliases: &["urgente", "apurado", "apurada", "alerta", "apremio", "desesperado", "desesperada"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "brisk urgent energetic tone",
        tempo_factor: 1.07,
        gain_db: 1.0,
        pre_pause_ms: 140,
        example_token: "[urgent]",
    },
    AudioTagDef {
        canonical: "angry",
        label_es: "Enojado / Intenso",
        description_es: "Fuerza cortante, rabia contenida y proyección intensa",
        aliases: &["enojado", "enojada", "furioso", "furiosa", "molesto", "molesta", "intenso", "intensa", "furious"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "firm intense angry tone",
        tempo_factor: 1.04,
        gain_db: 1.2,
        pre_pause_ms: 120,
        example_token: "[angry]",
    },
    AudioTagDef {
        canonical: "surprised",
        label_es: "Sorprendido",
        description_es: "Impacto súbito e inflexión ascendente de revelación",
        aliases: &["sorprendido", "sorprendida", "impacto", "impactado", "asombro", "shock"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "bright surprised lifted tone",
        tempo_factor: 1.03,
        gain_db: 0.8,
        pre_pause_ms: 140,
        example_token: "[surprised]",
    },
    AudioTagDef {
        canonical: "melancholic",
        label_es: "Melancólico",
        description_es: "Relato dolido, nostálgico y sombrío",
        aliases: &["melancolico", "melancolica", "nostalgico", "nostalgica", "dolido", "dolida"],
        category: TagCategory::Acting,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "soft somber wistful tone",
        tempo_factor: 0.94,
        gain_db: -1.0,
        pre_pause_ms: 160,
        example_token: "[melancholic]",
    },
    AudioTagDef {
        canonical: "sad",
        label_es: "Triste",
        description_es: "Entrega afligida, frágil y pausada por la pérdida",
        aliases: &["triste", "afligido", "afligida", "quebrado", "quebrada", "sorrow"],
        category: TagCategory::Acting,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "quiet heavy sad tone",
        tempo_factor: 0.92,
        gain_db: -1.4,
        pre_pause_ms: 180,
        example_token: "[sad]",
    },
    AudioTagDef {
        canonical: "warm",
        label_es: "Cálido / Cercano",
        description_es: "Locutor carismático, amable y envolvente",
        aliases: &["calido", "calida", "amable", "cercano", "cercana", "friendly", "amused", "divertido", "divertida", "jugueton", "juguetona"],
        category: TagCategory::Acting,
        style_bucket: "amused",
        reaction_sound: None,
        instruct_en: "warm friendly clear tone",
        tempo_factor: 1.00,
        gain_db: 0.0,
        pre_pause_ms: 0,
        example_token: "[warm]",
    },
    AudioTagDef {
        canonical: "curious",
        label_es: "Curioso",
        description_es: "Inflexión intrigada para datos sorprendentes y preguntas gancho",
        aliases: &["curioso", "curiosa", "intrigado", "intrigada", "pregunta"],
        category: TagCategory::Acting,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "curious intrigued lifted tone",
        tempo_factor: 1.01,
        gain_db: 0.2,
        pre_pause_ms: 0,
        example_token: "[curious]",
    },
    AudioTagDef {
        canonical: "confident",
        label_es: "Seguro / Locutor",
        description_es: "Presencia comercial firme, limpia y contundente",
        aliases: &["seguro", "segura", "firme", "locutor", "comercial", "bold"],
        category: TagCategory::Acting,
        style_bucket: "dramatic",
        reaction_sound: None,
        instruct_en: "confident firm broadcast tone",
        tempo_factor: 1.00,
        gain_db: 0.6,
        pre_pause_ms: 0,
        example_token: "[confident]",
    },
    AudioTagDef {
        canonical: "sarcastic",
        label_es: "Sarcástico",
        description_es: "Voz irónica, cínica y burlona con inflexión teatral",
        aliases: &["sarcastico", "sarcastica", "ironico", "ironica", "burlon", "burlona", "cinico", "cinica"],
        category: TagCategory::Acting,
        style_bucket: "amused",
        reaction_sound: None,
        instruct_en: "dry ironic playful tone",
        tempo_factor: 1.01,
        gain_db: 0.3,
        pre_pause_ms: 140,
        example_token: "[sarcastic]",
    },
    AudioTagDef {
        canonical: "excited",
        label_es: "Emocionado",
        description_es: "Energía alta, sonrisa vocal y ritmo entusiasta",
        aliases: &["emocionado", "emocionada", "animado", "animada", "entusiasta", "euforico", "euforica", "entusiasmado", "energetico", "alegre"],
        category: TagCategory::Acting,
        style_bucket: "amused",
        reaction_sound: None,
        instruct_en: "bright lively upbeat tone",
        tempo_factor: 1.06,
        gain_db: 0.9,
        pre_pause_ms: 120,
        example_token: "[excited]",
    },
    // ── SUSURRO E INTIMIDAD (4 tags) ────────────────────────────────────────
    AudioTagDef {
        canonical: "whisper",
        label_es: "Susurro real",
        description_es: "Susurro íntimo real (estilo whisper o -3 dB + EQ cercano)",
        aliases: &["whispers", "whispering", "susurro", "susurra", "susurrando", "bajito"],
        category: TagCategory::Intimacy,
        style_bucket: "whisper",
        reaction_sound: None,
        instruct_en: "soft hushed whisper",
        tempo_factor: 0.95,
        gain_db: -3.0,
        pre_pause_ms: 180,
        example_token: "[whisper]",
    },
    AudioTagDef {
        canonical: "softly",
        label_es: "Suave / Delicado",
        description_es: "Tono frágil, tierno y delicado con presencia suave",
        aliases: &["soft", "suave", "suavemente", "tierno", "tierna", "delicado", "delicada", "gentle"],
        category: TagCategory::Intimacy,
        style_bucket: "whisper",
        reaction_sound: None,
        instruct_en: "gentle quiet soft tone",
        tempo_factor: 0.96,
        gain_db: -1.5,
        pre_pause_ms: 120,
        example_token: "[softly]",
    },
    AudioTagDef {
        canonical: "intimate",
        label_es: "Íntimo / Al oído",
        description_es: "Confidencial y pegado al oído con cadencia baja",
        aliases: &["intimo", "intima", "oido", "confidencial", "close"],
        category: TagCategory::Intimacy,
        style_bucket: "whisper",
        reaction_sound: None,
        instruct_en: "warm close intimate tone",
        tempo_factor: 0.94,
        gain_db: -1.4,
        pre_pause_ms: 160,
        example_token: "[intimate]",
    },
    AudioTagDef {
        canonical: "awed",
        label_es: "Asombrado / Maravilla",
        description_es: "Maravilla contenida y resonancia atmosférica",
        aliases: &["asombrado", "asombrada", "maravillado", "maravillada", "boquiabierto", "fascinado", "wonder"],
        category: TagCategory::Intimacy,
        style_bucket: "whisper",
        reaction_sound: None,
        instruct_en: "quiet hushed amazed tone",
        tempo_factor: 0.94,
        gain_db: -0.8,
        pre_pause_ms: 160,
        example_token: "[awed]",
    },
    // ── REACCIONES HUMANAS REALES (5 tags) ──────────────────────────────────
    AudioTagDef {
        canonical: "sighs",
        label_es: "Suspiro real",
        description_es: "Suspiro real previo con entrega cansada o resignada",
        aliases: &["suspiro", "suspira", "suspirando", "sigh", "exhala"],
        category: TagCategory::Reaction,
        style_bucket: "default",
        reaction_sound: Some("sigh"),
        instruct_en: "tired quiet resigned tone",
        tempo_factor: 0.95,
        gain_db: -0.5,
        pre_pause_ms: 200,
        example_token: "[sighs]",
    },
    AudioTagDef {
        canonical: "chuckles",
        label_es: "Risa seca / Burla",
        description_es: "Risita seca y sonrisa vocal cómplice real",
        aliases: &["risa", "risita", "riendo", "riendose", "chuckle", "laughs", "laugh", "laughing", "rie"],
        category: TagCategory::Reaction,
        style_bucket: "amused",
        reaction_sound: Some("chuckle"),
        instruct_en: "light amused warm smile",
        tempo_factor: 1.02,
        gain_db: 0.3,
        pre_pause_ms: 140,
        example_token: "[chuckles]",
    },
    AudioTagDef {
        canonical: "nervous_laugh",
        label_es: "Risa nerviosa",
        description_es: "Risita incómoda y acelerada bajo tensión",
        aliases: &["risanerviosa", "nervios", "nervouslaugh", "nervous"],
        category: TagCategory::Reaction,
        style_bucket: "amused",
        reaction_sound: Some("chuckle"),
        instruct_en: "uneasy nervous amused tone",
        tempo_factor: 1.04,
        gain_db: 0.0,
        pre_pause_ms: 150,
        example_token: "[nervous_laugh]",
    },
    AudioTagDef {
        canonical: "breath",
        label_es: "Respiración tensa",
        description_es: "Inhalación tensa real antes de un giro o revelación",
        aliases: &["respiracion", "respira", "inhale"],
        category: TagCategory::Reaction,
        style_bucket: "dramatic",
        reaction_sound: Some("breath"),
        instruct_en: "quiet tense expectant tone",
        tempo_factor: 0.98,
        gain_db: 0.0,
        pre_pause_ms: 180,
        example_token: "[breath]",
    },
    AudioTagDef {
        canonical: "gasp",
        label_es: "Jadeo / Sobresalto",
        description_es: "Sobresalto agudo e impacto inmediato ante peligro",
        aliases: &["jadeo", "sobresalto", "susto", "gasps"],
        category: TagCategory::Reaction,
        style_bucket: "dramatic",
        reaction_sound: Some("breath"),
        instruct_en: "sharp startled shocked tone",
        tempo_factor: 1.03,
        gain_db: 0.8,
        pre_pause_ms: 160,
        example_token: "[gasp]",
    },
    // ── RITMO Y PAUSAS (5 tags) ─────────────────────────────────────────────
    AudioTagDef {
        canonical: "slow",
        label_es: "Lento / Pausado",
        description_es: "Habla pausada (0.90×) saboreando cada palabra",
        aliases: &["lento", "lenta", "despacio", "pausado", "pausada"],
        category: TagCategory::Pacing,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "slow deliberate measured pace",
        tempo_factor: 0.90,
        gain_db: 0.0,
        pre_pause_ms: 140,
        example_token: "[slow]",
    },
    AudioTagDef {
        canonical: "fast",
        label_es: "Rápido / Dinámico",
        description_es: "Entrega ágil y dinámica (1.09×)",
        aliases: &["rapido", "rapida", "veloz", "dinamico", "dinamica", "agil"],
        category: TagCategory::Pacing,
        style_bucket: "amused",
        reaction_sound: None,
        instruct_en: "brisk crisp lively pace",
        tempo_factor: 1.09,
        gain_db: 0.4,
        pre_pause_ms: 0,
        example_token: "[fast]",
    },
    AudioTagDef {
        canonical: "pause_short",
        label_es: "Pausa corta (300ms)",
        description_es: "Micro-respiro exacto de 300 ms entre cláusulas",
        aliases: &["pausacorta", "beatcorto", "shortpause"],
        category: TagCategory::Pacing,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "",
        tempo_factor: 1.00,
        gain_db: 0.0,
        pre_pause_ms: 300,
        example_token: "[pause 300ms]",
    },
    AudioTagDef {
        canonical: "pause",
        label_es: "Pausa media (600ms)",
        description_es: "Silencio exacto entre frases (ej. [pause 600ms] o [pausa 500ms])",
        aliases: &["pausa", "silencio", "beat"],
        category: TagCategory::Pacing,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "",
        tempo_factor: 1.00,
        gain_db: 0.0,
        pre_pause_ms: 600,
        example_token: "[pause 600ms]",
    },
    AudioTagDef {
        canonical: "pause_long",
        label_es: "Pausa dramática (1s)",
        description_es: "Silencio dramático de 1 segundo para remates y giros",
        aliases: &["pausalarga", "silenciodramatico", "longpause"],
        category: TagCategory::Pacing,
        style_bucket: "default",
        reaction_sound: None,
        instruct_en: "",
        tempo_factor: 1.00,
        gain_db: 0.0,
        pre_pause_ms: 1000,
        example_token: "[pause 1s]",
    },
];

fn find_tag_def(canonical: &str) -> Option<&'static AudioTagDef> {
    AUDIO_TAG_CATALOG
        .iter()
        .find(|def| def.canonical == canonical)
}

pub fn audio_tag_catalog() -> &'static [AudioTagDef] {
    AUDIO_TAG_CATALOG
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct AccentPreset {
    pub id: &'static str,
    pub label_es: &'static str,
    pub badge: &'static str,
    pub instruct_en: &'static str,
}

pub const ACCENT_CATALOG: &[AccentPreset] = &[
    AccentPreset {
        id: "auto",
        label_es: "Acento de la voz (Original)",
        badge: "Original",
        instruct_en: "",
    },
    AccentPreset {
        id: "es-MX",
        label_es: "Español Mexicano",
        badge: "MX",
        instruct_en: "natural Mexican Spanish accent, authentic Mexico City broadcaster diction and cadence",
    },
    AccentPreset {
        id: "es-419",
        label_es: "Latino Neutro (Comercial)",
        badge: "LATAM",
        instruct_en: "neutral Latin American Spanish commercial announcer accent, clear warm broadcast diction",
    },
    AccentPreset {
        id: "es-CO",
        label_es: "Español Colombiano",
        badge: "CO",
        instruct_en: "warm natural Colombian Spanish accent, clear melodious Latin American diction",
    },
    AccentPreset {
        id: "es-AR",
        label_es: "Español Rioplatense (AR)",
        badge: "AR",
        instruct_en: "natural Argentinian Rioplatense Spanish accent, expressive Buenos Aires storytelling cadence",
    },
    AccentPreset {
        id: "es-ES",
        label_es: "Español de España",
        badge: "ES",
        instruct_en: "natural Peninsular Castilian Spanish accent, crisp Madrid documentary narrator diction",
    },
];

pub fn accent_catalog() -> &'static [AccentPreset] {
    ACCENT_CATALOG
}

pub fn resolve_accent(raw: Option<&str>) -> Option<&'static AccentPreset> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    ACCENT_CATALOG
        .iter()
        .find(|a| a.id.eq_ignore_ascii_case(trimmed))
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedTag {
    Acting(&'static AudioTagDef),
    PauseMs(u32),
    Speaker(Option<String>),
}

fn tag_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[([^\[\]]{1,64})\]").expect("valid tag regex"))
}

fn pause_arg_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:pause|pausa|silencio|beat)(?:[\s:=]+(\d+(?:\.\d+)?)\s*(ms|s)?)?$")
            .expect("valid pause regex")
    })
}

fn compact_tag_key(raw: &str) -> String {
    strip_accents_lower(raw)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

pub fn resolve_tag(raw_inner: &str) -> Option<ResolvedTag> {
    let trimmed = raw_inner.trim();
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let p_norm = strip_accents_lower(prefix.trim());
        if matches!(
            p_norm.as_str(),
            "voz" | "voice" | "speaker" | "hablante" | "personaje"
        ) {
            let name = rest.trim();
            let n_norm = strip_accents_lower(name);
            if name.is_empty()
                || matches!(
                    n_norm.as_str(),
                    "default" | "base" | "narrador" | "principal" | "reset"
                )
            {
                return Some(ResolvedTag::Speaker(None));
            }
            return Some(ResolvedTag::Speaker(Some(name.to_string())));
        }
    }

    let norm = strip_accents_lower(trimmed);
    if norm.is_empty() {
        return None;
    }

    let key = compact_tag_key(&norm);
    if matches!(
        key.as_str(),
        "pauseshort" | "pausacorta" | "beatcorto" | "shortpause"
    ) {
        return Some(ResolvedTag::PauseMs(300));
    }
    if matches!(
        key.as_str(),
        "pauselong" | "pausalarga" | "silenciodramatico" | "longpause"
    ) {
        return Some(ResolvedTag::PauseMs(1000));
    }

    if let Some(caps) = pause_arg_re().captures(&norm) {
        let ms = match caps.get(1) {
            Some(num_m) => {
                let val: f64 = num_m.as_str().parse().ok()?;
                let unit = caps.get(2).map(|u| u.as_str()).unwrap_or("ms");
                let raw_ms = if unit == "s" { val * 1000.0 } else { val };
                raw_ms.round().clamp(0.0, 3000.0) as u32
            }
            None => 600,
        };
        return Some(ResolvedTag::PauseMs(ms));
    }

    for def in AUDIO_TAG_CATALOG {
        if matches!(def.canonical, "pause" | "pause_short" | "pause_long") {
            continue;
        }
        if compact_tag_key(def.canonical) == key {
            return Some(ResolvedTag::Acting(def));
        }
        if def.aliases.iter().any(|a| compact_tag_key(a) == key) {
            return Some(ResolvedTag::Acting(def));
        }
    }
    None
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    ClauseSwitch,
    SentenceEnd,
    ParagraphBreak,
    EndOfScript,
}

fn default_phrase_tempo_factor() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaggedPhrase {
    pub index: usize,
    pub paragraph_index: usize,
    pub spoken_text: String,
    pub tags: Vec<String>,
    pub compiled_instruct: String,
    pub emotion: Emotion,
    pub pace: Pace,
    pub whisper: bool,
    pub gain_db: f32,
    #[serde(default = "default_phrase_tempo_factor")]
    pub tempo_factor: f32,
    #[serde(default)]
    pub intimate_eq: bool,
    pub pause_after_ms: u32,
    pub boundary_kind: BoundaryKind,
    #[serde(default)]
    pub has_explicit_pause: bool,
    #[serde(default)]
    pub is_dialogue: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    pub emphasis_words: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_reaction: Option<String>,
}

impl TaggedPhrase {
    pub fn style_bucket(&self) -> &'static str {
        if self.whisper
            || self
                .tags
                .iter()
                .filter_map(|t| find_tag_def(t))
                .any(|d| d.style_bucket == "whisper")
        {
            "whisper"
        } else if self
            .tags
            .iter()
            .filter_map(|t| find_tag_def(t))
            .any(|d| d.style_bucket == "amused")
        {
            "amused"
        } else if self
            .tags
            .iter()
            .filter_map(|t| find_tag_def(t))
            .any(|d| d.style_bucket == "dramatic")
        {
            "dramatic"
        } else {
            "default"
        }
    }

    pub fn reaction_sound(&self) -> Option<&'static str> {
        for tag in &self.tags {
            if let Some(def) = find_tag_def(tag) {
                if let Some(sound) = def.reaction_sound {
                    return Some(sound);
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedTaggedScript {
    pub niche: String,
    pub niche_name: String,
    pub phrases: Vec<TaggedPhrase>,
    pub total_words: usize,
    pub estimated_duration_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AutoTagResult {
    pub tagged_text: String,
    pub niche: String,
    pub niche_name: String,
    #[serde(default)]
    pub pass_variant: u8,
    #[serde(default)]
    pub pass_label: String,
    pub tags_inserted: usize,
    pub detected_phrases_count: usize,
    #[serde(default)]
    pub polish_changes: Vec<String>,
    pub phrases: Vec<TaggedPhrase>,
}

fn clean_spoken_fragment(raw: &str) -> String {
    // Guarantee zero bracket characters survive into spoken_text
    let stripped = tag_token_re().replace_all(raw, " ");
    let no_brackets: String = stripped
        .chars()
        .filter(|&c| c != '[' && c != ']')
        .collect();
    let collapsed = normalize_ws(&no_brackets);
    collapsed
        .replace(" ,", ",")
        .replace(" .", ".")
        .replace(" ;", ";")
        .replace(" :", ":")
        .replace(" !", "!")
        .replace(" ?", "?")
        .trim()
        .to_string()
}

fn is_sentence_ender(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '…')
}

fn is_closing_quote_or_punct(ch: char) -> bool {
    matches!(ch, '"' | '»' | '”' | '’' | '\'' | ')' | '}')
}

fn ends_with_sentence_punct(s: &str) -> bool {
    let trimmed = s.trim_end();
    let mut chars = trimmed.chars().rev();
    while let Some(c) = chars.next() {
        if is_closing_quote_or_punct(c) {
            continue;
        }
        return is_sentence_ender(c);
    }
    false
}

fn ends_with_ellipsis(s: &str) -> bool {
    let trimmed = s.trim_end_matches(|c: char| is_closing_quote_or_punct(c) || c.is_whitespace());
    trimmed.ends_with("...") || trimmed.ends_with('…')
}

/// Splits a prose chunk into sentences while keeping quoted character speech
/// (`«...»`, `“...”`, `"..."`) intact as a cohesive acting beat.
fn split_sentences_quote_aware(text: &str) -> Vec<String> {
    let norm = normalize_ws(text);
    if norm.is_empty() {
        return Vec::new();
    }

    let chars: Vec<(usize, char)> = norm.char_indices().collect();
    let len = chars.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut idx = 0usize;
    let mut in_guillemet = false;
    let mut in_curly = false;
    let mut in_straight = false;

    const ABBREVS: &[&str] = &[
        "sr", "sra", "srta", "dr", "dra", "lic", "etc", "vs", "aprox", "min", "seg", "hrs",
        "prof", "ing", "ud", "uds", "av", "gral", "num", "nro",
    ];

    while idx < len {
        let (byte_pos, ch) = chars[idx];
        match ch {
            '«' => in_guillemet = true,
            '»' => in_guillemet = false,
            '“' => in_curly = true,
            '”' => in_curly = false,
            '"' => in_straight = !in_straight,
            _ => {}
        }

        let in_quote = in_guillemet || in_curly || in_straight;
        if !in_quote && is_sentence_ender(ch) {
            let mut j = idx;
            while j < len && is_sentence_ender(chars[j].1) {
                j += 1;
            }
            let punct_end = if j < len { chars[j].0 } else { norm.len() };
            let punct = &norm[byte_pos..punct_end];

            // Skip abbreviations and decimals for single '.'
            let mut skip_boundary = false;
            if punct == "." {
                let before = &norm[..byte_pos];
                let prev_word: String = before
                    .chars()
                    .rev()
                    .take_while(|c| c.is_alphabetic())
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let prev_norm = strip_accents_lower(&prev_word);
                if ABBREVS.contains(&prev_norm.as_str()) || prev_word.chars().count() == 1 {
                    skip_boundary = true;
                }
                let prev_digit = before.chars().last().is_some_and(|c| c.is_ascii_digit());
                let next_digit = norm[punct_end..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit());
                if prev_digit && next_digit {
                    skip_boundary = true;
                }
            }

            if !skip_boundary {
                let mut k = j;
                while k < len && is_closing_quote_or_punct(chars[k].1) {
                    match chars[k].1 {
                        '»' => in_guillemet = false,
                        '”' => in_curly = false,
                        '"' => in_straight = !in_straight,
                        _ => {}
                    }
                    k += 1;
                }
                let close_end = if k < len { chars[k].0 } else { norm.len() };

                // Only break if end of chunk OR whitespace followed by opener/uppercase/digit
                let is_end = k == len;
                let next_starts_sentence = if !is_end && chars[k].1.is_whitespace() {
                    let rest = norm[close_end..].trim_start();
                    rest.chars().next().is_some_and(|nx| {
                        nx.is_uppercase()
                            || nx.is_ascii_digit()
                            || matches!(nx, '¿' | '¡' | '«' | '“' | '"' | '—' | '[')
                    })
                } else {
                    false
                };

                if is_end || next_starts_sentence {
                    let piece = norm[start..close_end].trim();
                    if !piece.is_empty() {
                        out.push(piece.to_string());
                    }
                    let mut m = k;
                    while m < len && chars[m].1.is_whitespace() {
                        m += 1;
                    }
                    start = if m < len { chars[m].0 } else { norm.len() };
                    idx = m;
                    continue;
                }
            }
            idx = j;
            continue;
        }
        idx += 1;
    }

    let tail = norm[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn byte_index_at_char(s: &str, max_chars: usize) -> usize {
    s.char_indices()
        .nth(max_chars)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn split_long_phrase(piece: &str, max_chars: usize) -> Vec<String> {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_chars {
        return vec![trimmed.to_string()];
    }

    let mut out = Vec::new();
    let mut rem = trimmed;
    while rem.chars().count() > max_chars {
        let win_end = byte_index_at_char(rem, max_chars + 1);
        let window = &rem[..win_end];
        let cut_clause = [". ", "! ", "? ", ", ", "; ", ": ", " — "]
            .iter()
            .filter_map(|sep| window.rfind(sep).map(|p| (p, sep.len())))
            .max_by_key(|(p, _)| *p);
        let min_byte = byte_index_at_char(rem, (max_chars * 2) / 5);
        let cut = match cut_clause {
            Some((pos, sep_len)) if pos >= min_byte => {
                // Keep terminal punctuation on head if sentence punct
                if matches!(&rem[pos..pos + 1], "." | "!" | "?" | "," | ";" | ":") {
                    Some((pos + 1, pos + sep_len))
                } else {
                    Some((pos, pos + sep_len))
                }
            }
            _ => window.rfind(' ').map(|p| (p, p + 1)),
        };
        let Some((head_end, next_start)) = cut.filter(|(h, _)| *h > 0) else {
            break;
        };
        let head = rem[..head_end].trim();
        if !head.is_empty() {
            out.push(head.to_string());
        }
        rem = rem[next_start..].trim_start();
    }
    if !rem.trim().is_empty() {
        out.push(rem.trim().to_string());
    }
    out
}

fn map_tag_to_emotion_pace(tags: &[&AudioTagDef], text: &str, playbook: &Playbook) -> (Emotion, Pace) {
    let mut emo: Option<Emotion> = None;
    let mut pace: Option<Pace> = None;

    for t in tags {
        match t.canonical {
            "whisper" | "intimate" => {
                emo.get_or_insert(Emotion::Mysterious);
                pace.get_or_insert(Pace::Slow);
            }
            "sighs" => {
                emo.get_or_insert(Emotion::Melancholic);
                pace.get_or_insert(Pace::Slow);
            }
            "thoughtful" => {
                emo.get_or_insert(Emotion::Calm);
                pace.get_or_insert(Pace::Slow);
            }
            "chuckles" => {
                emo.get_or_insert(Emotion::Amused);
                pace.get_or_insert(Pace::Normal);
            }
            "nervous_laugh" => {
                emo.get_or_insert(Emotion::Amused);
                pace.get_or_insert(Pace::Fast);
            }
            "tense" => {
                emo.get_or_insert(Emotion::Tense);
                pace.get_or_insert(Pace::Normal);
            }
            "dramatic" => {
                emo.get_or_insert(Emotion::Tense);
                pace.get_or_insert(Pace::Slow);
            }
            "softly" => {
                emo.get_or_insert(Emotion::Calm);
                pace.get_or_insert(Pace::Slow);
            }
            "urgent" => {
                emo.get_or_insert(Emotion::Afraid);
                pace.get_or_insert(Pace::Fast);
            }
            "angry" => {
                emo.get_or_insert(Emotion::Angry);
                pace.get_or_insert(Pace::Fast);
            }
            "sarcastic" => {
                emo.get_or_insert(Emotion::Amused);
                pace.get_or_insert(Pace::Normal);
            }
            "menacing" => {
                emo.get_or_insert(Emotion::Angry);
                pace.get_or_insert(Pace::Slow);
            }
            "warm" => {
                emo.get_or_insert(Emotion::Happy);
                pace.get_or_insert(Pace::Normal);
            }
            "curious" => {
                emo.get_or_insert(Emotion::Curious);
                pace.get_or_insert(Pace::Normal);
            }
            "confident" => {
                emo.get_or_insert(Emotion::Calm);
                pace.get_or_insert(Pace::Normal);
            }
            "surprised" => {
                emo.get_or_insert(Emotion::Surprised);
                pace.get_or_insert(Pace::Normal);
            }
            "melancholic" => {
                emo.get_or_insert(Emotion::Melancholic);
                pace.get_or_insert(Pace::Slow);
            }
            "sad" => {
                emo.get_or_insert(Emotion::Sad);
                pace.get_or_insert(Pace::Slow);
            }
            "excited" => {
                emo.get_or_insert(Emotion::Excited);
                pace.get_or_insert(Pace::Fast);
            }
            "awed" => {
                emo.get_or_insert(Emotion::Curious);
                pace.get_or_insert(Pace::Slow);
            }
            "slow" => {
                pace = Some(Pace::Slow);
            }
            "fast" => {
                pace = Some(Pace::Fast);
            }
            "breath" => {
                emo.get_or_insert(Emotion::Tense);
                pace.get_or_insert(Pace::Slow);
            }
            "gasp" => {
                emo.get_or_insert(Emotion::Afraid);
                pace.get_or_insert(Pace::Fast);
            }
            _ => {}
        }
    }

    let final_emo = emo.unwrap_or_else(|| {
        if text.contains('?') {
            Emotion::Curious
        } else if text.contains('!') {
            match playbook.id.as_str() {
                "animado" => Emotion::Excited,
                "terror" => Emotion::Afraid,
                _ => Emotion::Surprised,
            }
        } else {
            match playbook.id.as_str() {
                "terror" => Emotion::Tense,
                "animado" => Emotion::Excited,
                "dilema" => Emotion::Tense,
                "historia_real" => Emotion::Calm,
                _ => Emotion::Curious,
            }
        }
    });

    let final_pace = pace.unwrap_or_else(|| {
        if ends_with_ellipsis(text) {
            Pace::Slow
        } else if playbook.id == "animado" {
            Pace::Fast
        } else {
            Pace::Normal
        }
    });

    (final_emo, final_pace)
}

fn sanitize_instruct_260(parts: Vec<String>) -> String {
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for raw in parts {
        let cleaned = raw
            .replace('(', " ")
            .replace(')', " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let trimmed = cleaned.trim().trim_end_matches('.');
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            unique.push(trimmed.to_string());
        }
    }
    let joined = unique.join(", ");
    if joined.chars().count() <= 260 {
        return joined;
    }
    let cut: String = joined.chars().take(260).collect();
    if let Some(comma) = cut.rfind(',') {
        if comma >= 120 {
            return cut[..comma].trim_end().to_string();
        }
    }
    cut.trim_end().to_string()
}

fn has_dialogue_quote(s: &str) -> bool {
    s.contains('«')
        || s.contains('»')
        || s.contains('“')
        || s.contains('”')
        || s.contains('"')
        || s.trim_start().starts_with('—')
}

fn compute_phrase_tempo_and_eq(tags: &[&AudioTagDef]) -> (f32, bool) {
    let mut tempo = 1.0f32;
    let mut intimate_eq = false;
    let mut has_explicit_pacing = false;

    for t in tags {
        if matches!(t.canonical, "slow" | "fast") {
            tempo = t.tempo_factor;
            has_explicit_pacing = true;
        } else if !has_explicit_pacing && (t.tempo_factor - 1.0).abs() > 0.001 {
            tempo = t.tempo_factor;
        }

        if matches!(t.canonical, "whisper" | "softly" | "intimate") {
            intimate_eq = true;
        }
    }
    (tempo, intimate_eq)
}

fn compile_phrase_instruct(
    tags: &[&AudioTagDef],
    spoken_text: &str,
    _paragraph_index: usize,
    _total_paragraphs: usize,
    _playbook: &Playbook,
    base_voice_instruct: Option<&str>,
    accent: Option<&str>,
) -> String {
    let explicit_accent = resolve_accent(accent)
        .filter(|preset| preset.id != "auto" && !preset.instruct_en.is_empty());

    // CRITICAL VoxCPM2 Speaker-Lock Fix:
    // When a narrative phrase has NO explicit acting tags AND accent is "auto" (original voice),
    // return an EMPTY compiled_instruct ("") so VoxCPM2 enters true `continuation` mode
    // (`prompt_wav_path + prompt_text`), locking speaker identity across paragraphs without drift!
    if tags.is_empty() && explicit_accent.is_none() {
        return String::new();
    }

    let mut parts: Vec<String> = Vec::new();

    if let Some(preset) = explicit_accent {
        parts.push(preset.instruct_en.to_string());
    }

    for t in tags {
        if !t.instruct_en.is_empty() {
            parts.push(t.instruct_en.to_string());
        }
    }

    // Subtle punctuation cue only when already in controlled-instruct mode
    if !tags.is_empty() {
        if spoken_text.contains('?') {
            parts.push("inquisitive lifted inflection".to_string());
        } else if spoken_text.contains('!') {
            parts.push("punchy emphatic delivery".to_string());
        }
    }

    if let Some(vi) = base_voice_instruct {
        let cleaned = vi.trim();
        if !cleaned.is_empty() {
            parts.push(cleaned.to_string());
        }
    }

    sanitize_instruct_260(parts)
}

struct DraftPhrase {
    paragraph_index: usize,
    spoken_text: String,
    tag_defs: Vec<&'static AudioTagDef>,
    boundary_kind: BoundaryKind,
    next_pre_pause_ms: u32,
    explicit_pause_ms: u32,
    broke_only_for_pause: bool,
    is_dialogue: bool,
    speaker: Option<String>,
}

fn starts_with_dialogue_opener(text: &str) -> bool {
    text.trim_start()
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '«' | '“' | '"' | '—'))
}

fn ends_with_dialogue_closer(text: &str) -> bool {
    let mut chars = text.trim_end().chars().rev();
    while let Some(c) = chars.next() {
        if matches!(c, '.' | '!' | '?' | '…' | ',' | ';' | ')') {
            continue;
        }
        return matches!(c, '»' | '”' | '"');
    }
    false
}

fn is_quoted_dialogue_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let total_w = count_words(trimmed);
    if total_w == 0 {
        return false;
    }
    if trimmed.starts_with('—') {
        return true;
    }
    if starts_with_dialogue_opener(trimmed) && total_w >= 2 {
        return true;
    }
    // Check matched quote pair covering >= 60% of words with >= 2 inner words
    let openers = [('«', '»'), ('“', '”'), ('"', '"')];
    for (op, cl) in openers {
        if let Some(s) = trimmed.find(op) {
            let after_op = &trimmed[s + op.len_utf8()..];
            if let Some(e) = after_op.find(cl) {
                let inner_w = count_words(&after_op[..e]);
                if inner_w >= 2 && (inner_w as f32 / total_w as f32) >= 0.60 {
                    return true;
                }
            }
        }
    }
    false
}

/// Conservatively splits 3rd-person narration from 1st-person quoted character dialogue
/// without ever creating tiny 1–2 word orphan attribution fragments (like `"murmuró."`).
fn split_dialogue_and_narration(sentence: &str) -> Vec<(String, bool)> {
    let trimmed = sentence.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Case A: Lead-in colon + quoted speech (`Don Roque dijo en silencio: «No lo agarres.»`)
    if let Some(colon_pos) = find_colon_before_quote(trimmed) {
        let head = trimmed[..=colon_pos].trim_end();
        let tail = trimmed[colon_pos + 1..].trim_start();
        if count_words(head) >= 3 && count_words(tail) >= 2 {
            return vec![(head.to_string(), false), (tail.to_string(), true)];
        }
    }

    // Case B: Opening quote + substantial trailing attribution (`«Quince días», soltó uno antes de arrancar.`)
    let first_ch = trimmed.chars().next();
    let close_ch = match first_ch {
        Some('«') => Some('»'),
        Some('“') => Some('”'),
        Some('"') => Some('"'),
        _ => None,
    };
    if let (Some(op), Some(cl)) = (first_ch, close_ch) {
        let after_op = &trimmed[op.len_utf8()..];
        if let Some(close_rel) = after_op.find(cl) {
            let inner = &after_op[..close_rel];
            let close_end = op.len_utf8() + close_rel + cl.len_utf8();
            let rest = trimmed[close_end..].trim_start();
            let attr = rest
                .trim_start_matches(|c: char| matches!(c, ',' | ';' | '—' | '-') || c.is_whitespace())
                .trim();
            if count_words(inner) >= 2 && count_words(attr) >= 3 {
                let quote_part = trimmed[..close_end].trim().to_string();
                let mut out = vec![(quote_part, true)];
                out.extend(split_dialogue_and_narration(attr));
                return out;
            }
        }
    }

    vec![(trimmed.to_string(), is_quoted_dialogue_text(trimmed))]
}

/// Coalesces consecutive same-tone sentences up to `max_chars` to eliminate
/// redundant tiny TTS calls while preserving 100% of acting tag boundaries,
/// explicit `[pause Xms]`, inline `ClauseSwitch`, and `ParagraphBreak` cues.
pub fn coalesce_tagged_phrases(phrases: Vec<TaggedPhrase>, max_chars: usize) -> Vec<TaggedPhrase> {
    if phrases.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<TaggedPhrase> = Vec::with_capacity(phrases.len());
    let mut iter = phrases.into_iter();
    let mut acc = iter.next().expect("non-empty phrases");

    for next in iter {
        let back_to_back_quotes = acc.is_dialogue
            && next.is_dialogue
            && ends_with_dialogue_closer(&acc.spoken_text)
            && starts_with_dialogue_opener(&next.spoken_text);
        let can_merge = acc.boundary_kind == BoundaryKind::SentenceEnd
            && !acc.has_explicit_pause
            && next.speaker == acc.speaker
            && next.is_dialogue == acc.is_dialogue
            && !back_to_back_quotes
            && next.tags == acc.tags
            && next.style_bucket() == acc.style_bucket()
            && next.reaction_sound().is_none()
            && next.compiled_instruct == acc.compiled_instruct
            && next.whisper == acc.whisper
            && next.intimate_eq == acc.intimate_eq
            && (next.tempo_factor - acc.tempo_factor).abs() < 0.005
            && (next.gain_db - acc.gain_db).abs() < 0.01
            && (acc.spoken_text.chars().count() + 1 + next.spoken_text.chars().count()
                <= max_chars);

        if can_merge {
            acc.spoken_text = format!("{} {}", acc.spoken_text, next.spoken_text);
            acc.pause_after_ms = next.pause_after_ms;
            acc.boundary_kind = next.boundary_kind;
            acc.has_explicit_pause = next.has_explicit_pause;
            for w in next.emphasis_words {
                if acc.emphasis_words.len() >= 4 {
                    break;
                }
                if !acc
                    .emphasis_words
                    .iter()
                    .any(|existing| existing.eq_ignore_ascii_case(&w))
                {
                    acc.emphasis_words.push(w);
                }
            }
        } else {
            out.push(acc);
            acc = next;
        }
    }
    out.push(acc);

    for (i, phrase) in out.iter_mut().enumerate() {
        phrase.index = i + 1;
    }

    out
}

fn join_continuous_text(left: &str, right: &str, boundary: BoundaryKind) -> String {
    let l = left.trim_end();
    let r = right.trim_start();
    if l.is_empty() {
        return r.to_string();
    }
    if r.is_empty() {
        return l.to_string();
    }
    if ends_with_sentence_punct(l)
        || l.ends_with(',')
        || l.ends_with(';')
        || l.ends_with(':')
        || l.ends_with('—')
    {
        format!("{l} {r}")
    } else if boundary == BoundaryKind::ParagraphBreak
        && l.chars().last().is_some_and(|c| c.is_alphanumeric())
    {
        format!("{l}. {r}")
    } else {
        format!("{l} {r}")
    }
}

/// Coalesces consecutive phrases within the SAME paragraph (`SentenceEnd` and `ClauseSwitch`)
/// into continuous takes (up to `max_chars`, default 480) whenever they share the same
/// acoustic `style_bucket()` and have no explicit `[pause Xms]`.
///
/// Always preserves `ParagraphBreak` boundaries and their natural playbook pauses (`520..=720 ms`),
/// while tightening non-explicit intra-paragraph pauses (`SentenceEnd`/`ClauseSwitch` <= 260ms)
/// and leaving explicit user pauses untouched.
pub fn coalesce_for_continuous_take(
    phrases: Vec<TaggedPhrase>,
    max_chars: usize,
    include_reaction_sfx: bool,
) -> Vec<TaggedPhrase> {
    if phrases.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<TaggedPhrase> = Vec::with_capacity(phrases.len());
    let mut iter = phrases.into_iter();
    let mut acc = iter.next().expect("non-empty phrases");

    for next in iter {
        let same_style = next.style_bucket() == acc.style_bucket();
        let whisper_compatible = next.whisper == acc.whisper || acc.style_bucket() == "whisper";
        let reaction_allows_merge = !include_reaction_sfx || next.reaction_sound().is_none();
        let same_speaker = next.speaker == acc.speaker;
        let same_voice_role = next.is_dialogue == acc.is_dialogue;
        let back_to_back_quotes = acc.is_dialogue
            && next.is_dialogue
            && ends_with_dialogue_closer(&acc.spoken_text)
            && starts_with_dialogue_opener(&next.spoken_text);
        let boundary_allows_merge = matches!(
            acc.boundary_kind,
            BoundaryKind::SentenceEnd | BoundaryKind::ClauseSwitch
        );

        let candidate_text = if boundary_allows_merge
            && !acc.has_explicit_pause
            && same_speaker
            && same_style
            && whisper_compatible
            && reaction_allows_merge
            && same_voice_role
            && !back_to_back_quotes
        {
            Some(join_continuous_text(
                &acc.spoken_text,
                &next.spoken_text,
                acc.boundary_kind,
            ))
        } else {
            None
        };

        if let Some(joined) = candidate_text.filter(|t| t.chars().count() <= max_chars) {
            let acc_len = acc.spoken_text.chars().count().max(1) as f32;
            let next_len = next.spoken_text.chars().count().max(1) as f32;
            let weighted_tempo =
                ((acc_len * acc.tempo_factor) + (next_len * next.tempo_factor)) / (acc_len + next_len);
            acc.tempo_factor = (weighted_tempo * 1000.0).round() / 1000.0;
            acc.spoken_text = joined;
            acc.pause_after_ms = next.pause_after_ms;
            acc.boundary_kind = next.boundary_kind;
            acc.has_explicit_pause = next.has_explicit_pause;
            acc.whisper = acc.whisper || next.whisper;
            acc.intimate_eq = acc.intimate_eq || next.intimate_eq;
            if acc.whisper {
                acc.gain_db = -3.0;
            }
            for tag in next.tags {
                let skip_reaction = !include_reaction_sfx
                    && find_tag_def(&tag).is_some_and(|d| d.reaction_sound.is_some());
                if !skip_reaction && !acc.tags.contains(&tag) {
                    acc.tags.push(tag);
                }
            }
            for w in next.emphasis_words {
                if acc.emphasis_words.len() >= 4 {
                    break;
                }
                if !acc
                    .emphasis_words
                    .iter()
                    .any(|existing| existing.eq_ignore_ascii_case(&w))
                {
                    acc.emphasis_words.push(w);
                }
            }
        } else {
            out.push(acc);
            acc = next;
        }
    }
    out.push(acc);

    let last_idx = out.len().saturating_sub(1);
    let mut transition_pauses: Vec<Option<u32>> = vec![None; out.len()];
    for i in 0..last_idx {
        let cur = &out[i];
        let nxt = &out[i + 1];
        if !cur.has_explicit_pause
            && matches!(
                cur.boundary_kind,
                BoundaryKind::SentenceEnd | BoundaryKind::ClauseSwitch
            )
        {
            if cur.is_dialogue != nxt.is_dialogue {
                transition_pauses[i] = Some(cur.pause_after_ms.clamp(150, 220));
            } else if cur.is_dialogue
                && nxt.is_dialogue
                && ends_with_dialogue_closer(&cur.spoken_text)
                && starts_with_dialogue_opener(&nxt.spoken_text)
            {
                transition_pauses[i] = Some(cur.pause_after_ms.clamp(180, 240));
            }
        }
    }
    for (i, phrase) in out.iter_mut().enumerate() {
        phrase.index = i + 1;
        if !include_reaction_sfx {
            phrase.resolved_reaction = None;
        }
        if i == last_idx {
            phrase.pause_after_ms = 0;
            phrase.boundary_kind = BoundaryKind::EndOfScript;
        } else if !phrase.has_explicit_pause {
            if let Some(tp) = transition_pauses[i] {
                phrase.pause_after_ms = tp;
            } else {
                match phrase.boundary_kind {
                    BoundaryKind::SentenceEnd | BoundaryKind::ClauseSwitch => {
                        phrase.pause_after_ms = phrase.pause_after_ms.min(260);
                    }
                    BoundaryKind::ParagraphBreak => {
                        phrase.pause_after_ms = phrase.pause_after_ms.clamp(520, 720);
                    }
                    BoundaryKind::EndOfScript => {
                        phrase.pause_after_ms = 0;
                    }
                }
            }
        }
    }

    out
}

pub fn parse_tagged_script(
    raw_text: &str,
    playbook: &Playbook,
    base_voice_instruct: Option<&str>,
    accent: Option<&str>,
) -> Result<ParsedTaggedScript, DomainError> {
    let unwrapped = unwrap_broken_lines_preserving_tags(raw_text);
    let paragraphs: Vec<String> = unwrapped
        .split("\n\n")
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(String::from)
        .collect();

    if paragraphs.is_empty() {
        return Err(DomainError::EmptyScript);
    }

    let re = tag_token_re();
    let mut drafts: Vec<DraftPhrase> = Vec::new();
    let mut active_speaker: Option<String> = None;

    for (para_idx, para) in paragraphs.iter().enumerate() {
        let mut pending_tags: Vec<&'static AudioTagDef> = Vec::new();
        let mut last_end = 0usize;
        let para_start_idx = drafts.len();

        let emit_text_chunk = |chunk: &str,
                               pending: &mut Vec<&'static AudioTagDef>,
                               drafts: &mut Vec<DraftPhrase>,
                               para_idx: usize,
                               trailing_boundary: BoundaryKind,
                               next_pre_pause: u32,
                               broke_only_for_pause: bool,
                               speaker: &Option<String>| {
            let cleaned = clean_spoken_fragment(chunk);
            if cleaned.is_empty() || count_words(&cleaned) == 0 {
                return;
            }
            let sentences = split_sentences_quote_aware(&cleaned);
            let mut pieces: Vec<(String, bool, bool)> = Vec::new();
            for s in sentences {
                let role_parts = split_dialogue_and_narration(&s);
                let role_count = role_parts.len();
                for (r_idx, (part, is_dial)) in role_parts.into_iter().enumerate() {
                    let sub_pieces = split_long_phrase(&part, 230);
                    let sub_len = sub_pieces.len();
                    for (sp_idx, sp) in sub_pieces.into_iter().enumerate() {
                        let is_role_switch = r_idx + 1 < role_count && sp_idx + 1 == sub_len;
                        pieces.push((sp, is_dial, is_role_switch));
                    }
                }
            }
            let count = pieces.len();
            if count == 0 {
                return;
            }

            let active_for_first = std::mem::take(pending);
            for (i, (piece, is_dialogue, is_role_switch)) in pieces.into_iter().enumerate() {
                let is_last_in_chunk = i + 1 == count;
                // Only apply pending tags to the first sentence (or whole split quote if split)
                let tag_defs = if i == 0 {
                    active_for_first.clone()
                } else {
                    Vec::new()
                };
                let bkind = if is_last_in_chunk {
                    trailing_boundary
                } else if is_role_switch {
                    BoundaryKind::ClauseSwitch
                } else if ends_with_sentence_punct(&piece) {
                    BoundaryKind::SentenceEnd
                } else {
                    BoundaryKind::ClauseSwitch
                };
                let pre = if is_last_in_chunk { next_pre_pause } else { 0 };
                let pause_only = is_last_in_chunk && broke_only_for_pause;

                drafts.push(DraftPhrase {
                    paragraph_index: para_idx,
                    spoken_text: piece,
                    tag_defs,
                    boundary_kind: bkind,
                    next_pre_pause_ms: pre,
                    explicit_pause_ms: 0,
                    broke_only_for_pause: pause_only,
                    is_dialogue,
                    speaker: speaker.clone(),
                });
            }
        };

        for m in re.find_iter(para) {
            let before = &para[last_end..m.start()];
            let inner = &para[m.start() + 1..m.end() - 1];
            let resolved = resolve_tag(inner);

            match resolved {
                Some(ResolvedTag::PauseMs(ms)) => {
                    let before_has_text = count_words(&clean_spoken_fragment(before)) > 0;
                    if before_has_text {
                        let bkind = if ends_with_sentence_punct(before.trim_end()) {
                            BoundaryKind::SentenceEnd
                        } else {
                            BoundaryKind::ClauseSwitch
                        };
                        emit_text_chunk(
                            before,
                            &mut pending_tags,
                            &mut drafts,
                            para_idx,
                            bkind,
                            0,
                            !ends_with_sentence_punct(before.trim_end()),
                            &active_speaker,
                        );
                    }
                    if let Some(prev) = drafts.last_mut() {
                        prev.explicit_pause_ms = prev.explicit_pause_ms.saturating_add(ms).min(3000);
                    }
                }
                Some(ResolvedTag::Speaker(next_speaker)) => {
                    let before_has_text = count_words(&clean_spoken_fragment(before)) > 0;
                    if before_has_text {
                        let bkind = if ends_with_sentence_punct(before.trim_end())
                            && !ends_with_ellipsis(before.trim_end())
                        {
                            BoundaryKind::SentenceEnd
                        } else {
                            BoundaryKind::ClauseSwitch
                        };
                        emit_text_chunk(
                            before,
                            &mut pending_tags,
                            &mut drafts,
                            para_idx,
                            bkind,
                            0,
                            false,
                            &active_speaker,
                        );
                    }
                    active_speaker = next_speaker;
                }
                Some(ResolvedTag::Acting(def)) => {
                    let before_has_text = count_words(&clean_spoken_fragment(before)) > 0;
                    if before_has_text {
                        let bkind = if ends_with_sentence_punct(before.trim_end())
                            && !ends_with_ellipsis(before.trim_end())
                        {
                            BoundaryKind::SentenceEnd
                        } else {
                            BoundaryKind::ClauseSwitch
                        };
                        emit_text_chunk(
                            before,
                            &mut pending_tags,
                            &mut drafts,
                            para_idx,
                            bkind,
                            def.pre_pause_ms,
                            false,
                            &active_speaker,
                        );
                    } else if drafts.len() > para_start_idx {
                        if let Some(prev) = drafts.last_mut() {
                            prev.next_pre_pause_ms = prev.next_pre_pause_ms.max(def.pre_pause_ms);
                        }
                    }
                    if !pending_tags.iter().any(|existing| existing.canonical == def.canonical) {
                        pending_tags.push(def);
                    }
                }
                None => {
                    // Unknown bracket token: strip it cleanly without breaking spoken sentence unless it has text before it
                    let before_has_text = count_words(&clean_spoken_fragment(before)) > 0;
                    if before_has_text {
                        let bkind = if ends_with_sentence_punct(before.trim_end()) {
                            BoundaryKind::SentenceEnd
                        } else {
                            BoundaryKind::ClauseSwitch
                        };
                        emit_text_chunk(
                            before,
                            &mut pending_tags,
                            &mut drafts,
                            para_idx,
                            bkind,
                            0,
                            false,
                            &active_speaker,
                        );
                    }
                }
            }
            last_end = m.end();
        }

        let tail = &para[last_end..];
        emit_text_chunk(
            tail,
            &mut pending_tags,
            &mut drafts,
            para_idx,
            BoundaryKind::ParagraphBreak,
            0,
            false,
            &active_speaker,
        );

        // Ensure the last phrase emitted in this paragraph carries ParagraphBreak
        if drafts.len() > para_start_idx {
            if let Some(last_in_para) = drafts.last_mut() {
                last_in_para.boundary_kind = BoundaryKind::ParagraphBreak;
            }
        }
    }

    if drafts.is_empty() {
        return Err(DomainError::EmptyScript);
    }

    let total = drafts.len();
    let total_paragraphs = paragraphs.len();
    let mut phrases = Vec::with_capacity(total);
    let mut total_words = 0usize;

    for (idx, draft) in drafts.into_iter().enumerate() {
        let is_last = idx + 1 == total;
        let boundary_kind = if is_last {
            BoundaryKind::EndOfScript
        } else {
            draft.boundary_kind
        };

        let base_pause_ms = if is_last {
            0
        } else if draft.broke_only_for_pause && draft.explicit_pause_ms > 0 {
            0
        } else {
            match boundary_kind {
                BoundaryKind::EndOfScript => 0,
                BoundaryKind::ClauseSwitch => {
                    let pre = if draft.next_pre_pause_ms > 0 {
                        draft.next_pre_pause_ms
                    } else if ends_with_ellipsis(&draft.spoken_text) {
                        240
                    } else {
                        180
                    };
                    pre.clamp(160, 240)
                }
                BoundaryKind::SentenceEnd => {
                    let mut p = playbook.default_pause_ms.clamp(260, 420);
                    if ends_with_ellipsis(&draft.spoken_text) {
                        p = ((p as f32) * 1.15).round() as u32;
                    }
                    p.clamp(260, 480)
                }
                BoundaryKind::ParagraphBreak => {
                    let target = if playbook.id == "terror" || playbook.id == "dilema" {
                        680u32
                    } else if playbook.id == "animado" {
                        580u32
                    } else {
                        620u32
                    };
                    let max_allowed = playbook.max_pause_ms.max(580);
                    target.clamp(580, 780).min(max_allowed)
                }
            }
        };

        let pause_after_ms = if is_last {
            0
        } else {
            base_pause_ms
                .saturating_add(draft.explicit_pause_ms)
                .min(3000)
        };

        let whisper = draft.tag_defs.iter().any(|t| t.canonical == "whisper");
        let (tempo_factor, intimate_eq) = compute_phrase_tempo_and_eq(&draft.tag_defs);
        let gain_db: f32 = if whisper {
            -3.0
        } else {
            let sum: f32 = draft.tag_defs.iter().map(|t| t.gain_db).sum();
            (sum.clamp(-3.0, 1.5) * 10.0).round() / 10.0
        };

        let (emotion, pace) = map_tag_to_emotion_pace(&draft.tag_defs, &draft.spoken_text, playbook);
        let compiled_instruct = compile_phrase_instruct(
            &draft.tag_defs,
            &draft.spoken_text,
            draft.paragraph_index,
            total_paragraphs,
            playbook,
            base_voice_instruct,
            accent,
        );
        let tags: Vec<String> = draft
            .tag_defs
            .iter()
            .map(|t| t.canonical.to_string())
            .collect();
        let emphasis_words = pick_emphasis(&draft.spoken_text, &playbook.id, 2);

        total_words += count_words(&draft.spoken_text);

        phrases.push(TaggedPhrase {
            index: idx + 1,
            paragraph_index: draft.paragraph_index,
            spoken_text: draft.spoken_text,
            tags,
            compiled_instruct,
            emotion,
            pace,
            whisper,
            gain_db,
            tempo_factor,
            intimate_eq,
            pause_after_ms,
            boundary_kind,
            has_explicit_pause: draft.explicit_pause_ms > 0,
            is_dialogue: draft.is_dialogue,
            speaker: draft.speaker,
            emphasis_words,
            resolved_style: None,
            resolved_reaction: None,
        });
    }

    let phrases = coalesce_tagged_phrases(phrases, 300);
    let total_pause_ms: u64 = phrases.iter().map(|p| p.pause_after_ms as u64).sum();

    let mid_wpm = ((playbook.target_wpm[0] + playbook.target_wpm[1]) * 0.5).max(110.0);
    let speech_est = (total_words as f32 / mid_wpm) * 60.0;
    let estimated_duration_sec = ((speech_est + (total_pause_ms as f32 / 1000.0)) * 10.0).round() / 10.0;

    Ok(ParsedTaggedScript {
        niche: playbook.id.clone(),
        niche_name: playbook.name.clone(),
        phrases,
        total_words,
        estimated_duration_sec,
    })
}

fn strip_tags_keep_raw_lines(raw_text: &str) -> String {
    let re = tag_token_re();
    let normalized = raw_text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = Vec::new();
    let mut saw_blank = false;
    for raw_line in normalized.split('\n') {
        if raw_line.trim().is_empty() {
            if !lines.is_empty() && !saw_blank {
                lines.push(String::new());
                saw_blank = true;
            }
            continue;
        }
        let stripped = re.replace_all(raw_line, " ");
        let no_stray_brackets: String = stripped
            .chars()
            .filter(|&c| c != '[' && c != ']')
            .collect();
        let cleaned = normalize_ws(&no_stray_brackets)
            .replace(" ,", ",")
            .replace(" .", ".")
            .replace(" ;", ";")
            .replace(" :", ":")
            .replace(" !", "!")
            .replace(" ?", "?")
            .trim()
            .to_string();
        if !cleaned.is_empty() {
            saw_blank = false;
            lines.push(cleaned);
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

pub fn strip_all_tags_preserve_paragraphs(raw_text: &str) -> String {
    unwrap_broken_lines_preserving_tags(&strip_tags_keep_raw_lines(raw_text))
}

fn contains_any(hay_norm: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hay_norm.contains(n))
}

fn find_mid_ellipsis_split(sentence: &str) -> Option<(usize, usize)> {
    // Only consider ellipsis outside of quotes so quoted speech keeps its own acting tag
    let chars: Vec<(usize, char)> = sentence.char_indices().collect();
    let mut in_quote = false;
    let mut i = 0usize;
    while i < chars.len() {
        let (bpos, ch) = chars[i];
        if matches!(ch, '«' | '“' | '"') {
            in_quote = !in_quote;
        } else if matches!(ch, '»' | '”') {
            in_quote = false;
        }
        if !in_quote {
            if ch == '…' {
                let end = bpos + ch.len_utf8();
                let after = sentence[end..].trim();
                if count_words(after) >= 2 {
                    return Some((bpos, end));
                }
            } else if ch == '.' && sentence[bpos..].starts_with("...") {
                let end = bpos + 3;
                let after = sentence[end..].trim();
                if count_words(after) >= 2 {
                    return Some((bpos, end));
                }
            }
        }
        i += 1;
    }
    None
}

fn find_unquoted_colon(sentence: &str) -> Option<usize> {
    let mut in_quote = false;
    for (bpos, ch) in sentence.char_indices() {
        if matches!(ch, '«' | '“' | '"') {
            in_quote = !in_quote;
        } else if matches!(ch, '»' | '”') {
            in_quote = false;
        }
        if !in_quote && ch == ':' {
            let prev_digit = sentence[..bpos]
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_digit());
            let next_raw = sentence[bpos + 1..].chars().next();
            if (prev_digit && next_raw.is_some_and(|c| c.is_ascii_digit()))
                || next_raw == Some('/')
            {
                continue;
            }
            let after = sentence[bpos + 1..].trim();
            if !after.is_empty()
                && !after.starts_with('«')
                && !after.starts_with('“')
                && !after.starts_with('"')
            {
                return Some(bpos);
            }
        }
    }
    None
}

fn contains_whole_word(hay_norm: &str, word: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = hay_norm[from..].find(word) {
        let start = from + rel;
        let end = start + word.len();
        let prev_ok = hay_norm[..start]
            .chars()
            .last()
            .is_none_or(|c| !c.is_alphanumeric());
        let next_ok = hay_norm[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if prev_ok && next_ok {
            return true;
        }
        from = start + word.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn contains_word_starting_with(hay_norm: &str, prefix: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = hay_norm[from..].find(prefix) {
        let start = from + rel;
        let prev_ok = hay_norm[..start]
            .chars()
            .last()
            .is_none_or(|c| !c.is_alphanumeric());
        if prev_ok {
            return true;
        }
        from = start + prefix.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn has_mocking_cue(norm: &str) -> bool {
    const SUBSTRINGS: &[&str] = &[
        "burla",
        "burlon",
        "carcaj",
        "chiste",
        "mentiras de pueblo",
        "sonrisa burlona",
        "risa seca",
        "risa nerviosa",
        "forzando una risa",
        "sonrisa ironica",
        "sonrisa torcida",
        "que brillante idea",
        "que gran idea",
        "que buena idea",
        "que genial idea",
        "que gracioso",
        "vaya idea",
        "sarcas",
        "ironic",
    ];
    const WHOLE_WORDS: &[&str] = &["risa", "risas", "risita", "reia", "reian", "rio", "rieron"];
    contains_any(norm, SUBSTRINGS)
        || contains_word_starting_with(norm, "riend")
        || WHOLE_WORDS.iter().any(|w| contains_whole_word(norm, w))
}

fn dedup_consecutive_tag(
    candidate: &'static str,
    last: Option<&'static str>,
    niche: &str,
) -> &'static str {
    if last != Some(candidate) {
        return candidate;
    }
    match candidate {
        "[dramatic]" => "[tense]",
        "[tense]" => {
            if niche == "animado" {
                "[excited]"
            } else {
                "[dramatic]"
            }
        }
        "[menacing]" => "[dramatic]",
        "[whisper]" => "[softly]",
        "[softly]" => "[intimate]",
        "[intimate]" => "[softly]",
        "[melancholic]" => "[sad]",
        "[sad]" => "[melancholic]",
        "[curious]" => "[confident]",
        "[confident]" => "[curious]",
        "[surprised]" => "[awed]",
        "[awed]" => "[surprised]",
        "[excited]" => "[amused]",
        "[amused]" => "[excited]",
        "[urgent]" => "[dramatic]",
        "[thoughtful]" => "[tense]",
        _ => candidate,
    }
}

fn find_colon_before_quote(sentence: &str) -> Option<usize> {
    let mut in_quote = false;
    for (bpos, ch) in sentence.char_indices() {
        if matches!(ch, '«' | '“' | '"') {
            in_quote = !in_quote;
        } else if matches!(ch, '»' | '”') {
            in_quote = false;
        }
        if !in_quote && ch == ':' {
            let prev_digit = sentence[..bpos]
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_digit());
            let next_raw = sentence[bpos + 1..].chars().next();
            if (prev_digit && next_raw.is_some_and(|c| c.is_ascii_digit()))
                || next_raw == Some('/')
            {
                continue;
            }
            let after = sentence[bpos + 1..].trim_start();
            if after.starts_with('«') || after.starts_with('“') || after.starts_with('"') {
                return Some(bpos);
            }
        }
    }
    None
}

fn has_speech_verb_question(norm: &str, raw: &str) -> bool {
    if !raw.contains(':') || !(raw.contains('?') || raw.contains('!')) {
        return false;
    }
    const SPEECH_VERBS: &[&str] = &[
        "dijo", "pregunto", "susurro", "grito", "respondio", "murmuro", "exclamo", "rio",
        "riendose", "advirtio", "contesto",
    ];
    contains_any(norm, SPEECH_VERBS)
}

pub fn auto_tag_pass_label(pass_variant: u8) -> &'static str {
    match pass_variant % 3 {
        1 => "Cinematográfico",
        2 => "Íntimo",
        _ => "Equilibrado",
    }
}

pub fn auto_tag_script(
    raw_text: &str,
    requested_niche: Option<&str>,
    playbooks: &PlaybookCatalog,
) -> Result<AutoTagResult, DomainError> {
    auto_tag_script_with_options(raw_text, requested_niche, playbooks, true, 0)
}

pub fn auto_tag_script_with_options(
    raw_text: &str,
    requested_niche: Option<&str>,
    playbooks: &PlaybookCatalog,
    polish: bool,
    pass_variant: u8,
) -> Result<AutoTagResult, DomainError> {
    let variant = pass_variant % 3;
    let pass_label = auto_tag_pass_label(variant).to_string();

    // ALWAYS strip ALL existing [...] tags first and re-read raw prose from scratch.
    // When `polish == true`, keep raw line boundaries so `clean_editorial_script` strips
    // assistant preambles/scene headings/role prefixes BEFORE broken-line unwrapping!
    let (clean, polish_changes) = if polish {
        let raw_no_tags = strip_tags_keep_raw_lines(raw_text);
        if raw_no_tags.is_empty() {
            return Err(DomainError::EmptyScript);
        }
        let res = polish_spanish_script(&raw_no_tags);
        (res.polished_text, res.changes_applied)
    } else {
        let stripped = strip_all_tags_preserve_paragraphs(raw_text);
        if stripped.is_empty() {
            return Err(DomainError::EmptyScript);
        }
        (stripped, Vec::new())
    };
    if clean.is_empty() {
        return Err(DomainError::EmptyScript);
    }

    let niche_id = match requested_niche
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        Some(req) => playbooks
            .resolve(req)
            .ok_or_else(|| DomainError::UnknownNiche(req.to_string()))?
            .id
            .clone(),
        None => classify_niche_heuristic(&clean, None, playbooks)?.playbook_id,
    };

    let playbook = playbooks
        .books
        .get(&niche_id)
        .ok_or_else(|| DomainError::UnknownNiche(niche_id.clone()))?;

    let paragraphs: Vec<&str> = clean
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    let para_sentences: Vec<Vec<String>> = paragraphs
        .iter()
        .map(|p| split_sentences_quote_aware(p))
        .collect();

    let total_sentences: usize = para_sentences.iter().map(Vec::len).sum();
    if total_sentences == 0 {
        return Err(DomainError::EmptyScript);
    }

    const OMINOUS_COLON_PREFIX: &[&str] = &[
        "regla", "advertencia", "condicion", "secreto", "leyenda", "prohibido", "trampa",
        "diablo", "ceniza", "raices", "no mires", "no abras", "no respondas", "al oido",
        "susurr",
    ];
    const OMINOUS_COLON_AFTER: &[&str] = &[
        "si caminas", "jamas", "nunca", "no mires", "no abras", "no toques", "no respondas",
    ];
    const IMPLICIT_WHISPER_QUOTE: &[&str] = &[
        "no apagues", "escucha bien", "escucha esto", "no mires", "no abras",
        "no te des vuelta", "no digas", "no hagas ruido", "quedate quieto", "quedate quieta",
        "no contestes", "no respondas", "mira detras", "cierra los ojos", "lo que dejaste",
        "no voltees", "baja la voz",
    ];
    const RESIGN_ELLIPSIS: &[&str] = &[
        "reclamar", "suyo", "tarde", "nunca", "solo", "murio", "vacia", "perdido", "nadie",
        "hambre", "olvido", "final", "deuda", "pacto", "demasiado", "volver", "cuenta",
    ];
    const DANGER_ELLIPSIS: &[&str] = &[
        "puerta", "pasos", "sombra", "sangre", "miraba", "detras", "oscuro", "ruido", "grito",
        "aparecio", "sotano", "ventana", "ojos", "cuchillo",
    ];
    const SHOCK_ELLIPSIS: &[&str] = &["aparecio", "grito", "sangre", "susto", "abrio de golpe"];
    const IRONIC_ELLIPSIS: &[&str] = &["perdiendo", "broma", "chiste", "tonto", "idiota", "gracia"];

    const GRIEF_STRONG: &[&str] = &[
        "llor", "dolor", "fiebre", "lagrima", "muerte", "moria", "triste", "quebr",
    ];
    const HARDSHIP_WORDS: &[&str] = &[
        "hambre", "sequia", "frio", "pobre", "agua con sal", "hueso", "sufr", "soledad",
        "cansado", "perdido",
    ];
    const CLIMAX_SHIFT: &[&str] = &[
        "pero al ", "pero cuando ", "al revisar", "al abrir", "al mirar", "al voltear",
        "de pronto", "de repente", "en ese instante", "en ese momento", "el miedo",
        "se volvio", "se congel", "se detuvo en seco", "estallo", "temblo", "azoto",
        "corrio", "rompio", "golpe", "grito", "ventana", "techo", "escalera",
    ];
    const TENSE_WORDS: &[&str] = &[
        "pasos", "sombra", "oscuridad", "sotano", "puerta", "detras", "tembl", "noche",
        "silencio", "lindero", "cuchillo", "peligro", "desaparec", "sangre", "madrugada",
        "respirando", "respiracion", "imposible", "vacia", "vacio", "pulso", "latido",
        "encendio solo", "encendio sola", "abrio sola", "abrio solo", "cerro sola",
        "cerro solo", "al otro lado", "sin nadie", "escalofrio", "miedo", "temor", "aterr",
        "inquiet", "helado", "espejo", "reflejo", "extrano", "misterio",
    ];
    const AWE_REVEAL: &[&str] = &[
        "asombro", "asombr", "estaba narrando", "palabra por palabra", "no estaba repitiendo",
        "en realidad", "descubrio", "descubrieron", "increible", "la verdad era",
        "se dio cuenta", "jamas imagin", "nunca imagin", "todo este tiempo",
        "siempre habia sido", "era su propia voz", "sorpresa", "millones", "universo",
        "resultado",
    ];
    const EXCITED_WORDS: &[&str] = &[
        "brutal", "locura", "epico", "legendario", "exploto", "volo", "truco", "reto",
        "gano", "premio", "wow", "absurdo", "ridiculo", "increible",
    ];
    const EERIE_CLOSING: &[&str] = &[
        "noche", "silencio", "sombra", "nadie", "nunca", "jamas", "oscuridad", "lindero",
        "puerta", "ceniza", "muerto", "diablo", "susurr", "detras", "ventana", "pasos",
        "secreto", "regla", "sotano", "cabina", "respir", "voz", "escribir",
    ];

    let mut global_sent_idx = 0usize;
    let mut tags_inserted = 0usize;
    let mut last_tagged_sent_idx: Option<usize> = None;
    let mut last_tagged_para_idx: Option<usize> = None;
    let mut last_emitted_tag: Option<&'static str> = None;
    let mut grief_toggle = false;
    let mut out_paragraphs: Vec<String> = Vec::with_capacity(para_sentences.len());

    // Scene-Arc Director v2: one primary acting beat per scene/paragraph that carries a
    // real emotional cue, plus an optional dramatic pause+twist beat in a multi-sentence
    // closing paragraph. ZERO auto-injected static .wav reaction SFX triggers!
    let para_count = para_sentences.len();
    let min_budget = if total_sentences >= 4 { 2 } else { 1 };
    let max_tags_budget = if para_count >= 3 {
        para_count + 1
    } else {
        ((total_sentences as f32 * 0.40).ceil() as usize).max(min_budget)
    };
    let twist_pause_tag = match variant {
        1 => "[pause 500ms]",
        2 => "[pause 350ms]",
        _ => "[pause 400ms]",
    };

    for (p_idx, sents) in para_sentences.iter().enumerate() {
        let mut tagged_sents: Vec<String> = Vec::with_capacity(sents.len());
        let mut para_tags_count = 0usize;

        for (s_in_para, s) in sents.iter().enumerate() {
            let norm = strip_accents_lower(s);
            let word_cnt = count_words(s);
            let is_first = global_sent_idx == 0;
            let is_last = global_sent_idx + 1 == total_sentences;
            let is_last_para = p_idx + 1 == para_count;
            let is_quoted = has_dialogue_quote(s) || has_speech_verb_question(&norm, s);
            let mut current = s.clone();
            let mut sentence_got_tag = false;
            // Paragraph breaks are scene boundaries: only enforce cooldown inside the same paragraph.
            let is_new_para_start = s_in_para == 0 && last_tagged_para_idx != Some(p_idx);
            let is_closing_twist_slot = is_last && is_last_para && sents.len() >= 2;
            let cooldown_active = !is_new_para_start
                && !is_closing_twist_slot
                && last_tagged_sent_idx
                    .is_some_and(|prev| global_sent_idx.saturating_sub(prev) < 2);

            // Preserve explicit vocal-cue tags converted by `clean_editorial_script` (e.g. `(susurrando)` -> `[whisper]`)
            if let Some(m) = tag_token_re().find(&current) {
                tags_inserted += 1;
                para_tags_count += 1;
                sentence_got_tag = true;
                let inner = &current[m.start() + 1..m.end() - 1];
                if let Some(ResolvedTag::Acting(def)) = resolve_tag(inner) {
                    last_emitted_tag = match def.canonical {
                        "whisper" => Some("[whisper]"),
                        "sarcastic" => Some("[sarcastic]"),
                        "dramatic" => Some("[dramatic]"),
                        "tense" => Some("[tense]"),
                        "softly" => Some("[softly]"),
                        "awed" => Some("[awed]"),
                        "menacing" => Some("[menacing]"),
                        "urgent" => Some("[urgent]"),
                        "intimate" => Some("[intimate]"),
                        "melancholic" => Some("[melancholic]"),
                        "sad" => Some("[sad]"),
                        "curious" => Some("[curious]"),
                        "confident" => Some("[confident]"),
                        "excited" => Some("[excited]"),
                        "amused" => Some("[amused]"),
                        "surprised" => Some("[surprised]"),
                        _ => last_emitted_tag,
                    };
                }
            }

            // Never tag < 3-word stubs (except explicit quoted speech or sole opening line)
            if !sentence_got_tag && word_cnt < 3 && !is_quoted && !is_first {
                tagged_sents.push(current);
                global_sent_idx += 1;
                continue;
            }

            // 1. Opening hook tag (varies cleanly per acting pass)
            if !sentence_got_tag && is_first && para_tags_count < 1 {
                let open_tag = match variant {
                    1 => match playbook.id.as_str() {
                        "animado" => "[excited]",
                        "curiosidad" => "[confident]",
                        "terror" => "[tense]",
                        _ => "[dramatic]",
                    },
                    2 => match playbook.id.as_str() {
                        "historia_real" => "[melancholic]",
                        "animado" | "curiosidad" => "[softly]",
                        _ => "[intimate]",
                    },
                    _ => match playbook.id.as_str() {
                        "animado" => "[excited]",
                        "curiosidad" => "[curious]",
                        _ => "[thoughtful]",
                    },
                };
                current = format!("{open_tag} {current}");
                tags_inserted += 1;
                para_tags_count += 1;
                sentence_got_tag = true;
                last_emitted_tag = Some(open_tag);
            }

            // 2. Ominous colon / explicit warning reveal (requires rule/warning cue before ':' or command after ':')
            if !sentence_got_tag && !is_quoted && para_tags_count < 1 {
                if let Some(colon_pos) = find_unquoted_colon(&current) {
                    let prefix_norm = strip_accents_lower(&current[..colon_pos]);
                    let after_norm = strip_accents_lower(&current[colon_pos + 1..]);
                    if contains_any(&prefix_norm, OMINOUS_COLON_PREFIX)
                        || contains_any(&after_norm, OMINOUS_COLON_AFTER)
                    {
                        let raw_reveal = match variant {
                            1 => match playbook.id.as_str() {
                                "terror" | "dilema" => "[menacing]",
                                "curiosidad" => "[surprised]",
                                _ => "[dramatic]",
                            },
                            2 => match playbook.id.as_str() {
                                "terror" | "dilema" => "[whisper]",
                                _ => "[intimate]",
                            },
                            _ => match playbook.id.as_str() {
                                "terror" | "dilema" | "historia_real" => "[whisper]",
                                "curiosidad" => "[curious]",
                                _ => "[dramatic]",
                            },
                        };
                        let reveal_tag =
                            dedup_consecutive_tag(raw_reveal, last_emitted_tag, &playbook.id);
                        let head = current[..=colon_pos].trim_end();
                        let tail = current[colon_pos + 1..].trim_start();
                        current = format!("{head} {reveal_tag} {tail}");
                        tags_inserted += 1;
                        para_tags_count += 1;
                        sentence_got_tag = true;
                        last_emitted_tag = Some(reveal_tag);
                    }
                }
            }

            // 3. Quoted character dialogue (ALWAYS tag & split right AFTER ':' before opening quote!)
            if !sentence_got_tag && is_quoted && para_tags_count < 1 {
                let mut is_priority_quote = true;
                let raw_char_tag = if has_mocking_cue(&norm)
                    || contains_any(&norm, &["idiota", "bonito", "sonri"])
                {
                    "[sarcastic]"
                } else if contains_any(
                    &norm,
                    &[
                        "grit", "furios", "maldit", "callate", "largo", "basta", "enojad", "rabia",
                    ],
                ) {
                    if variant == 2 {
                        "[tense]"
                    } else {
                        "[angry]"
                    }
                } else if contains_any(
                    &norm,
                    &[
                        "corre", "escapa", "rapido", "peligro", "ahora mismo", "huye", "auxilio",
                    ],
                ) {
                    "[urgent]"
                } else if contains_any(
                    &norm,
                    &[
                        "susurr", "murmur", "bajito", "quedito", "bajo", "voz baja", "al oido",
                        "temblando", "silencio",
                    ],
                ) {
                    "[whisper]"
                } else if matches!(playbook.id.as_str(), "terror" | "dilema" | "historia_real")
                    && contains_any(&norm, IMPLICIT_WHISPER_QUOTE)
                {
                    if variant == 1 {
                        "[menacing]"
                    } else {
                        "[whisper]"
                    }
                } else if contains_any(
                    &norm,
                    &["sereno", "serena", "tranquilo", "tranquila", "calma", "suave"],
                ) {
                    if variant == 1 {
                        "[confident]"
                    } else {
                        "[softly]"
                    }
                } else if contains_any(&norm, &["amenaz", "diablo", "sangre", "muert", "oscuro"]) {
                    if variant == 2 {
                        "[whisper]"
                    } else {
                        "[menacing]"
                    }
                } else if current.contains('!') && playbook.id == "animado" {
                    "[excited]"
                } else if current.contains('?') {
                    is_priority_quote = false;
                    if variant == 2 {
                        "[softly]"
                    } else {
                        "[curious]"
                    }
                } else {
                    is_priority_quote = false;
                    match variant {
                        1 => "[menacing]",
                        2 => "[softly]",
                        _ => "[dramatic]",
                    }
                };
                if is_priority_quote || !cooldown_active {
                    let char_tag = if is_priority_quote {
                        raw_char_tag
                    } else {
                        dedup_consecutive_tag(raw_char_tag, last_emitted_tag, &playbook.id)
                    };
                    if let Some(colon_pos) = find_colon_before_quote(&current) {
                        let head = current[..=colon_pos].trim_end();
                        let tail = current[colon_pos + 1..].trim_start();
                        current = format!("{head} {char_tag} {tail}");
                    } else {
                        current = format!("{char_tag} {current}");
                    }
                    tags_inserted += 1;
                    para_tags_count += 1;
                    sentence_got_tag = true;
                    last_emitted_tag = Some(char_tag);
                }
            }

            // 3B. Unquoted mocking/laughing cue (ALWAYS guarantee [sarcastic]!)
            if !sentence_got_tag
                && !is_quoted
                && para_tags_count < 1
                && has_mocking_cue(&norm)
            {
                if let Some(colon_pos) = find_unquoted_colon(&current) {
                    let head = current[..=colon_pos].trim_end();
                    let tail = current[colon_pos + 1..].trim_start();
                    current = format!("{head} [sarcastic] {tail}");
                } else {
                    current = format!("[sarcastic] {current}");
                }
                tags_inserted += 1;
                para_tags_count += 1;
                sentence_got_tag = true;
                last_emitted_tag = Some("[sarcastic]");
            }

            // 4. Mid-sentence ellipsis pivot (pure acting style tags — NO [sighs]/[breath]/[gasp]!)
            if !sentence_got_tag
                && !cooldown_active
                && para_tags_count < 1
                && tags_inserted < max_tags_budget
            {
                if let Some((_, ell_end)) = find_mid_ellipsis_split(&current) {
                    let after_norm = strip_accents_lower(&current[ell_end..]);
                    let raw_pivot = match variant {
                        1 => {
                            if contains_any(&after_norm, SHOCK_ELLIPSIS)
                                || contains_any(&after_norm, DANGER_ELLIPSIS)
                            {
                                "[dramatic]"
                            } else if contains_any(&after_norm, IRONIC_ELLIPSIS) {
                                "[sarcastic]"
                            } else {
                                "[tense]"
                            }
                        }
                        2 => {
                            if contains_any(&after_norm, RESIGN_ELLIPSIS) {
                                "[melancholic]"
                            } else {
                                "[softly]"
                            }
                        }
                        _ => {
                            if contains_any(&after_norm, RESIGN_ELLIPSIS) {
                                "[melancholic]"
                            } else if contains_any(&after_norm, SHOCK_ELLIPSIS)
                                || contains_any(&after_norm, DANGER_ELLIPSIS)
                            {
                                "[tense]"
                            } else if contains_any(&after_norm, IRONIC_ELLIPSIS) {
                                "[sarcastic]"
                            } else {
                                "[dramatic]"
                            }
                        }
                    };
                    let pivot_tag =
                        dedup_consecutive_tag(raw_pivot, last_emitted_tag, &playbook.id);
                    let head = current[..ell_end].trim_end();
                    let tail = current[ell_end..].trim_start();
                    current = format!("{head} {pivot_tag} {tail}");
                    tags_inserted += 1;
                    para_tags_count += 1;
                    sentence_got_tag = true;
                    last_emitted_tag = Some(pivot_tag);
                }
            }

            // 5. Closing beat & scene-level body mood transitions across all 5 niches
            if !sentence_got_tag && !cooldown_active && tags_inserted < max_tags_budget {
                let has_twist_cue = contains_any(&norm, AWE_REVEAL)
                    || contains_any(&norm, EERIE_CLOSING)
                    || find_unquoted_colon(&current).is_some()
                    || contains_any(&norm, &["no estaba", "pero ", "sin embargo"]);

                if is_last && total_sentences >= 3 && sents.len() >= 2 && para_tags_count == 1 && has_twist_cue {
                    let raw_closing = if contains_any(&norm, AWE_REVEAL) {
                        "[awed]"
                    } else {
                        match variant {
                            1 => match playbook.id.as_str() {
                                "terror" | "dilema" => {
                                    if contains_any(&norm, EERIE_CLOSING) {
                                        "[menacing]"
                                    } else {
                                        "[dramatic]"
                                    }
                                }
                                "animado" => "[excited]",
                                "curiosidad" => "[confident]",
                                _ => "[dramatic]",
                            },
                            2 => match playbook.id.as_str() {
                                "terror" | "dilema" => "[whisper]",
                                "historia_real" => "[melancholic]",
                                _ => "[intimate]",
                            },
                            _ => match playbook.id.as_str() {
                                "terror" | "dilema" => {
                                    if contains_any(&norm, EERIE_CLOSING) {
                                        "[whisper]"
                                    } else {
                                        "[dramatic]"
                                    }
                                }
                                "historia_real" => "[dramatic]",
                                "curiosidad" => "[confident]",
                                "animado" => "[excited]",
                                _ => "[confident]",
                            },
                        }
                    };
                    let closing_tag =
                        dedup_consecutive_tag(raw_closing, last_emitted_tag, &playbook.id);
                    current = format!("{twist_pause_tag} {closing_tag} {current}");
                    tags_inserted += 1;
                    para_tags_count += 1;
                    sentence_got_tag = true;
                    last_emitted_tag = Some(closing_tag);
                } else if is_last && total_sentences >= 3 && para_tags_count == 0 {
                    let raw_closing = if contains_any(&norm, AWE_REVEAL) {
                        "[awed]"
                    } else {
                        match variant {
                            1 => match playbook.id.as_str() {
                                "terror" | "dilema" => {
                                    if contains_any(&norm, EERIE_CLOSING) {
                                        "[menacing]"
                                    } else {
                                        "[dramatic]"
                                    }
                                }
                                "animado" => "[excited]",
                                "curiosidad" => "[confident]",
                                _ => "[dramatic]",
                            },
                            2 => match playbook.id.as_str() {
                                "terror" | "dilema" => "[whisper]",
                                "historia_real" => "[melancholic]",
                                _ => "[intimate]",
                            },
                            _ => match playbook.id.as_str() {
                                "terror" | "dilema" => {
                                    if contains_any(&norm, EERIE_CLOSING) {
                                        "[whisper]"
                                    } else {
                                        "[dramatic]"
                                    }
                                }
                                "historia_real" => "[dramatic]",
                                "curiosidad" => {
                                    if contains_any(&norm, AWE_REVEAL) {
                                        "[awed]"
                                    } else {
                                        "[confident]"
                                    }
                                }
                                "animado" => "[excited]",
                                _ => "[confident]",
                            },
                        }
                    };
                    let closing_tag =
                        dedup_consecutive_tag(raw_closing, last_emitted_tag, &playbook.id);
                    current = format!("{closing_tag} {current}");
                    tags_inserted += 1;
                    para_tags_count += 1;
                    sentence_got_tag = true;
                    last_emitted_tag = Some(closing_tag);
                } else if s_in_para == 0 && para_tags_count < 1 && (!is_last || sents.len() >= 2) {
                    let raw_body_tag = match variant {
                        1 => {
                            if contains_any(&norm, CLIMAX_SHIFT) {
                                if is_last_para && sents.len() >= 2 {
                                    Some("[dramatic]")
                                } else {
                                    Some("[urgent]")
                                }
                            } else if contains_any(&norm, TENSE_WORDS) {
                                Some("[tense]")
                            } else if contains_any(&norm, GRIEF_STRONG) {
                                Some("[dramatic]")
                            } else if contains_any(&norm, HARDSHIP_WORDS) {
                                Some("[tense]")
                            } else if contains_any(&norm, AWE_REVEAL) {
                                Some("[surprised]")
                            } else if contains_any(&norm, EXCITED_WORDS)
                                || (playbook.id == "animado" && current.contains('!'))
                            {
                                Some("[excited]")
                            } else if playbook.id == "curiosidad" && current.contains('?') {
                                Some("[curious]")
                            } else {
                                None
                            }
                        }
                        2 => {
                            if contains_any(&norm, GRIEF_STRONG)
                                || contains_any(&norm, HARDSHIP_WORDS)
                            {
                                Some("[melancholic]")
                            } else if contains_any(&norm, CLIMAX_SHIFT) {
                                Some("[intimate]")
                            } else if contains_any(&norm, TENSE_WORDS) {
                                Some("[softly]")
                            } else if contains_any(&norm, AWE_REVEAL) {
                                Some("[awed]")
                            } else if contains_any(&norm, EXCITED_WORDS) {
                                Some("[amused]")
                            } else if playbook.id == "curiosidad" && current.contains('?') {
                                Some("[thoughtful]")
                            } else {
                                None
                            }
                        }
                        _ => {
                            if contains_any(&norm, GRIEF_STRONG) {
                                grief_toggle = !grief_toggle;
                                Some(if grief_toggle { "[sad]" } else { "[melancholic]" })
                            } else if contains_any(&norm, HARDSHIP_WORDS) {
                                Some("[melancholic]")
                            } else if contains_any(&norm, CLIMAX_SHIFT) {
                                Some("[dramatic]")
                            } else if contains_any(&norm, AWE_REVEAL) {
                                Some(if current.contains('?') {
                                    "[curious]"
                                } else {
                                    "[awed]"
                                })
                            } else if contains_any(&norm, EXCITED_WORDS)
                                || (playbook.id == "animado" && current.contains('!'))
                            {
                                Some("[excited]")
                            } else if contains_any(&norm, TENSE_WORDS) {
                                Some("[tense]")
                            } else if playbook.id == "curiosidad" && current.contains('?') {
                                Some("[curious]")
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(raw_tag) = raw_body_tag {
                        let tag = dedup_consecutive_tag(raw_tag, last_emitted_tag, &playbook.id);
                        current = format!("{tag} {current}");
                        tags_inserted += 1;
                        para_tags_count += 1;
                        sentence_got_tag = true;
                        last_emitted_tag = Some(tag);
                    }
                }
            }

            if sentence_got_tag {
                last_tagged_sent_idx = Some(global_sent_idx);
                last_tagged_para_idx = Some(p_idx);
            }
            tagged_sents.push(current);
            global_sent_idx += 1;
        }

        out_paragraphs.push(tagged_sents.join(" "));
    }

    let tagged_text = out_paragraphs.join("\n\n");
    let parsed = parse_tagged_script(&tagged_text, playbook, None, None)?;

    Ok(AutoTagResult {
        tagged_text,
        niche: playbook.id.clone(),
        niche_name: playbook.name.clone(),
        pass_variant: variant,
        pass_label,
        tags_inserted,
        detected_phrases_count: parsed.phrases.len(),
        polish_changes,
        phrases: parsed.phrases,
    })
}
