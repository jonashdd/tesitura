"""Modelo VoiceScript: vocabulario, defaults y validación/normalización."""
from __future__ import annotations

import copy
from typing import Any, Dict, Iterable

from .engines import ENGINE_IDS, resolve_engine
from .playbooks import load_playbooks, resolve_niche
from .text_utils import filter_emphasis

VOICE_SCRIPT_VERSION = "1.0"

# Emociones canónicas que el Director puede usar. Las 8 primeras son las que
# IndexTTS 2.5 entiende como vector; el resto se mapea a descripción/dirección.
EMOTIONS = [
    "neutral", "calm", "happy", "angry", "sad", "afraid", "disgusted",
    "melancholic", "surprised", "tense", "mysterious", "curious",
    "excited", "amused",
]

REACTIONS = ("breath", "sigh", "laugh")
REACTION_PLACEMENTS = ("start", "end")
PACES = ("slow", "normal", "fast")


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def as_float(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        return clamp(float(value), lo, hi)
    except (TypeError, ValueError):
        return default


def as_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(value)))))
    except (TypeError, ValueError):
        return default


def default_voice(playbook: dict, engine: str, language: str = "es") -> dict:
    return {
        "profile_id": None,
        "ref_audio": None,
        "ref_text": None,
        "preset_voice": None,
        "seed": None,
        "language": language or playbook.get("language_hint", "es"),
        "instruct": None,
    }


def normalize_reactions(raw: Any, allowed: Iterable[str], warnings: list, seg_index: int) -> list[dict]:
    allowed_set = set(allowed)
    result: list[dict] = []
    if not isinstance(raw, list):
        return result
    for item in raw:
        if isinstance(item, str):
            rtype, placement = item, "start"
        elif isinstance(item, dict):
            rtype = str(item.get("type", "")).strip().lower()
            placement = str(item.get("placement", "start")).strip().lower()
        else:
            continue
        if rtype not in REACTIONS:
            warnings.append({"segment": seg_index, "code": "reaction_unknown",
                             "message": f"Reacción desconocida '{rtype}' ignorada."})
            continue
        if rtype not in allowed_set:
            warnings.append({"segment": seg_index, "code": "reaction_not_in_playbook",
                             "message": f"Reacción '{rtype}' no permitida en este nicho; se omite."})
            continue
        if placement not in REACTION_PLACEMENTS:
            placement = "start"
        if any(r["type"] == rtype and r["placement"] == placement for r in result):
            continue
        result.append({"type": rtype, "placement": placement})
    return result


def normalize_direction(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    text = " ".join(raw.split()).strip()
    if not text:
        return None
    return text[:180]


def validate_voice_script(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normaliza un VoiceScript y garantiza que sea seguro de compilar."""
    if not isinstance(data, dict):
        raise ValueError("VoiceScript debe ser un objeto JSON.")
    books = load_playbooks()
    script = copy.deepcopy(data)
    warnings: list[dict] = list(script.get("warnings") or [])

    niche_raw = script.get("niche")
    niche = resolve_niche(niche_raw)
    if not niche:
        raise ValueError(f"Nicho desconocido: {niche_raw!r}. Válidos: {', '.join(books)}")
    book = books[niche]
    script["niche"] = niche
    script["niche_name"] = book.get("name", niche)
    script["niche_confidence"] = round(as_float(script.get("niche_confidence"), 0.0, 0.0, 1.0), 3)
    script["niche_evidence"] = [str(x)[:160] for x in (script.get("niche_evidence") or []) if isinstance(x, (str, int, float))][:8]
    script["niche_reason"] = str(script.get("niche_reason") or "")[:600]
    script["narrative_arc"] = str(script.get("narrative_arc") or "")[:400]
    script["delivery_brief"] = str(script.get("delivery_brief") or book.get("delivery_brief", ""))[:600]

    engine_raw = script.get("engine") or book.get("default_engine", "voxcpm2")
    engine = resolve_engine(engine_raw)
    if not engine:
        warnings.append({"segment": 0, "code": "engine_unknown",
                         "message": f"Engine desconocido '{engine_raw}'; se usa {book.get('default_engine', 'voxcpm2')}."})
        engine = resolve_engine(book.get("default_engine", "voxcpm2")) or "voxcpm2"
    script["engine"] = engine

    target = script.get("target_wpm")
    if isinstance(target, (list, tuple)) and len(target) == 2:
        try:
            lo, hi = sorted((float(target[0]), float(target[1])))
        except (TypeError, ValueError):
            lo, hi = book["target_wpm"]
    else:
        lo, hi = book["target_wpm"]
    script["target_wpm"] = [round(lo, 1), round(hi, 1)]
    script["loudness_lufs"] = round(as_float(script.get("loudness_lufs"), float(book["loudness_lufs"]), -24.0, -8.0), 2)
    script["true_peak_db"] = round(as_float(script.get("true_peak_db"), float(book["true_peak_db"]), -6.0, 0.0), 2)

    voice = default_voice(book, engine)
    if isinstance(script.get("voice"), dict):
        for key, value in script["voice"].items():
            if key in voice:
                voice[key] = value
    if voice.get("profile_id") == "":
        voice["profile_id"] = None
    if voice.get("seed") in ("", "null"):
        voice["seed"] = None
    if voice.get("seed") is not None:
        try:
            voice["seed"] = int(voice["seed"])
        except (TypeError, ValueError):
            voice["seed"] = None
    voice["language"] = str(voice.get("language") or "es")
    script["voice"] = voice

    segments_in = script.get("segments")
    if not isinstance(segments_in, list) or not segments_in:
        raise ValueError("VoiceScript necesita al menos un segmento.")
    min_pause = int(book.get("min_pause_ms", 100))
    max_pause = int(book.get("max_pause_ms", 1200))
    allowed_reactions = book.get("allowed_reactions", [])
    allows_whisper = bool(book.get("allows_whisper", False))
    segments: list[dict] = []
    for i, seg in enumerate(segments_in, start=1):
        if not isinstance(seg, dict):
            raise ValueError(f"Segmento {i} inválido.")
        text = " ".join(str(seg.get("text") or "").split()).strip()
        if not text:
            raise ValueError(f"Segmento {i} sin texto.")
        emotion = str(seg.get("emotion") or "neutral").strip().lower()
        if emotion not in EMOTIONS:
            warnings.append({"segment": i, "code": "emotion_unknown",
                             "message": f"Emoción '{emotion}' desconocida; se usa neutral."})
            emotion = "neutral"
        intensity = as_float(seg.get("intensity"), 0.5, 0.0, 1.0)
        pace = str(seg.get("pace") or "normal").strip().lower()
        if pace not in PACES:
            pace = "normal"
        whisper = bool(seg.get("whisper", False))
        if whisper and not allows_whisper:
            warnings.append({"segment": i, "code": "whisper_not_in_playbook",
                             "message": "Susurro no permitido en este nicho; se omite."})
            whisper = False
        pause_after = as_int(seg.get("pause_after_ms"), int(book.get("default_pause_ms", 300)), min_pause, max_pause)
        if i == len(segments_in):
            pause_after = 0
        segments.append({
            "id": i,
            "text": text,
            "emotion": emotion,
            "intensity": round(intensity, 3),
            "pace": pace,
            "whisper": whisper,
            "emphasis_words": filter_emphasis(text, seg.get("emphasis_words") or [], limit=3),
            "pause_after_ms": pause_after,
            "reactions": normalize_reactions(seg.get("reactions"), allowed_reactions, warnings, i),
            "direction": normalize_direction(seg.get("direction")),
        })
    script["segments"] = segments
    script["warnings"] = warnings
    script["version"] = VOICE_SCRIPT_VERSION
    script["title"] = str(script.get("title") or "Sin título")[:160]
    return script
