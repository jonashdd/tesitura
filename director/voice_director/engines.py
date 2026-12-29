"""Matriz de capacidades por engine de VoiceStudio (qué control acepta cada uno).

Fuente: docs/expressive-speech.md, docs/engines/README.md y guías por engine
del repo debpalash/VoiceStudio (v0.6.1). El compilador nunca manda un tag
literal a un engine que no lo entiende: lo traduce o lo descarta con warning.
"""
from __future__ import annotations

from typing import Optional

ENGINE_IDS = ("omnivoice", "voxcpm2", "cosyvoice3", "indextts2")

ENGINE_ALIASES = {
    "omnivoice": "omnivoice",
    "omni": "omnivoice",
    "voicestudio": "omnivoice",
    "default": "omnivoice",
    "voxcpm": "voxcpm2",
    "voxcpm2": "voxcpm2",
    "vox-cpm2": "voxcpm2",
    "cosyvoice": "cosyvoice3",
    "cosyvoice3": "cosyvoice3",
    "cosy-voice3": "cosyvoice3",
    "cosyvoice-3": "cosyvoice3",
    "indextts": "indextts2",
    "indextts2": "indextts2",
    "indextts2.5": "indextts2",
    "indextts-2": "indextts2",
    "indextts-2.5": "indextts2",
    "index-tts2": "indextts2",
    "index-tts-2": "indextts2",
}

# Reacciones nativas inline: None = ese engine no tiene tag nativo para eso.
ENGINE_CAPABILITIES = {
    "omnivoice": {
        "display_name": "VoiceStudio (OmniVoice)",
        "api_id": "omnivoice",
        "emotion": "none",          # no acepta emoción inline
        "instruct": False,          # no acepta dirección escrita
        "whisper_inline": False,    # susurro = estilo de voz diseñada (voice design style=whisper)
        "reactions": {"breath": None, "sigh": "[sigh]", "laugh": "[laughter]"},
        "markup": True,             # [slow]/[fast]/[emphasis]/[spell] (SSML-lite del /generate)
        "min_vram_gb": 6.0,
        "notes": "Rápido y liviano; sin emoción inline. El susurro se logra diseñando una voz con estilo 'whisper'. No tiene [breath].",
    },
    "voxcpm2": {
        "display_name": "VoxCPM2",
        "api_id": "voxcpm2",
        "emotion": "direction",     # dirección escrita (campo instruct -> prefijo (…) del texto)
        "instruct": True,
        "whisper_inline": True,     # vía instrucción ("whispering, hushed voice")
        "reactions": {"breath": None, "sigh": None, "laugh": None},
        "markup": True,
        "min_vram_gb": 8.0,
        "notes": "48 kHz, clonado + diseño de voz; acepta dirección escrita. Sin tags de reacción nativos.",
    },
    "cosyvoice3": {
        "display_name": "CosyVoice 3",
        "api_id": "cosyvoice",   # id real en /engines/tts de VoiceStudio
        "emotion": "direction", 
        "instruct": True,
        "whisper_inline": True,
        "reactions": {"breath": "[breath]", "sigh": None, "laugh": "[laughter]"},
        "markup": True,
        "min_vram_gb": 6.0,
        "notes": "El único con [breath] real on-demand y [laughter]; dirección escrita natural.",
    },
    "indextts2": {
        "display_name": "IndexTTS 2.5",
        "api_id": "indextts2",
        "emotion": "graded",        # vector de 8 emociones o descripción con intensidad
        "instruct": False,
        "whisper_inline": False,    # susurro = referencia/identidad bloqueada susurrada
        "reactions": {"breath": None, "sigh": None, "laugh": None},
        "markup": True,
        "min_vram_gb": 6.0,
        "notes": "Emoción graduada (8 sliders o descripción + intensidad). Sin tags de reacción ni susurro inline.",
    },
}

INDEXTTS_EMOTION_ORDER = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]
INDEXTTS_VECTOR_EMOTIONS = {
    "happy": {"happy": 1.0},
    "sad": {"sad": 1.0},
    "angry": {"angry": 1.0},
    "afraid": {"afraid": 1.0},
    "disgusted": {"disgusted": 1.0},
    "melancholic": {"melancholic": 1.0},
    "surprised": {"surprised": 1.0},
    "calm": {"calm": 1.0},
    "excited": {"happy": 0.75, "surprised": 0.35},
    "amused": {"happy": 0.7},
}
INDEXTTS_TEXT_EMOTIONS = {
    "tense": "tense and suspenseful",
    "mysterious": "mysterious and secretive",
    "curious": "curious and intrigued",
}

EMOTION_PHRASES = {
    "neutral": "",
    "calm": "calm and composed",
    "happy": "happy and warm",
    "angry": "angry and forceful",
    "sad": "sad and heavy",
    "afraid": "fearful and shaky",
    "disgusted": "disgusted",
    "melancholic": "melancholic and wistful",
    "surprised": "surprised",
    "tense": "tense and suspenseful",
    "mysterious": "mysterious and secretive",
    "curious": "curious and intrigued",
    "excited": "excited and energetic",
    "amused": "amused and playful",
}


def _compact_alias(value: str) -> str:
    return "".join(ch for ch in value.strip().lower() if ch not in " ._-")

_ALIAS_LOOKUP = {_compact_alias(alias): engine for alias, engine in ENGINE_ALIASES.items()}


def resolve_engine(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return _ALIAS_LOOKUP.get(_compact_alias(str(value)))


def capabilities(engine_id: str) -> dict:
    return ENGINE_CAPABILITIES[engine_id]


def api_engine_id(engine_id: str) -> str:
    """Id que espera la API de VoiceStudio (/generate engine=..., /engines/tts)."""
    return ENGINE_CAPABILITIES.get(engine_id, {}).get("api_id", engine_id)


def engine_display(engine_id: str) -> str:
    return ENGINE_CAPABILITIES.get(engine_id, {}).get("display_name", engine_id)


def indextts_emotion_fields(emotion: str, intensity: float) -> dict:
    """Devuelve los campos de emoción para IndexTTS 2.5 (emo_vector o emo_text/emo_alpha)."""
    emotion = (emotion or "neutral").strip().lower()
    intensity = max(0.0, min(1.0, float(intensity)))
    if emotion in ("neutral", ""):
        return {}
    if emotion in INDEXTTS_VECTOR_EMOTIONS:
        weights = INDEXTTS_VECTOR_EMOTIONS[emotion]
        w_scale = max(0.05, min(1.0, intensity))
        vector = []
        for name in INDEXTTS_EMOTION_ORDER:
            vector.append(round(min(1.0, weights.get(name, 0.0) * w_scale), 3))
        return {"emo_vector": vector}
    text = INDEXTTS_TEXT_EMOTIONS.get(emotion) or EMOTION_PHRASES.get(emotion, "") or emotion
    alpha = round(min(0.6, max(0.15, 0.2 + 0.4 * intensity)), 3)
    return {"emo_text": text, "emo_alpha": alpha}


def direction_text(emotion: str, intensity: float, pace: str, whisper: bool,
                   segment_direction: Optional[str], default_direction: Optional[str]) -> str:
    """Construye la dirección escrita (inglés) para engines con instruct/direction."""
    parts: list[str] = []
    if whisper:
        parts.append("whispering in a hushed voice")
    pace = (pace or "normal").lower()
    if pace == "slow":
        parts.append("speaking slowly with a deliberate pace")
    elif pace == "fast":
        parts.append("speaking quickly with a fast, energetic pace")
    phrase = EMOTION_PHRASES.get((emotion or "neutral").lower(), "")
    if phrase:
        if intensity >= 0.85:
            phrase = f"very {phrase}"
        parts.append(phrase)
    if segment_direction:
        parts.append(segment_direction.strip().rstrip("."))
    if default_direction:
        parts.append(default_direction.strip().rstrip("."))
    # Deduplicar preservando orden y limitar longitud.
    seen: set[str] = set()
    unique: list[str] = []
    for part in parts:
        key = part.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(part)
    return ", ".join(unique)[:260]
