"""Director de voz: detecta nicho y dirige cada segmento (LLM u heurística offline)."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .engines import resolve_engine
from .llm import LLMConfig, LLMError, chat_completion, parse_json_object, resolve_config
from .models import (
    EMOTIONS, PACES, as_float, as_int, clamp, default_voice, normalize_direction,
    normalize_reactions, validate_voice_script,
)
from .playbooks import load_playbooks, playbook_summary, resolve_niche
from .text_utils import (
    count_words, filter_emphasis, normalize_for_match, split_script, strip_accents,
)

JITTER = [0.0, 0.05, -0.04, 0.04, -0.02]

DEFAULT_ARCS = {
    "terror": "calma inquietante -> tensión creciente -> miedo -> susurro y remate seco",
    "animado": "energía alta constante -> acciones y exageraciones -> remate divertido",
    "curiosidad": "curiosidad inicial -> dato que sorprende -> revelación -> cierre satisfactorio",
    "dilema": "hook directo -> reglas y escalada -> quiebre -> giro irónico y remate corto",
    "historia_real": "contexto -> hechos que escalan -> clímax -> cierre reflexivo",
}

EMPHASIS_KEYWORDS = {
    "terror": ["nunca", "nadie", "nada", "miedo", "detras", "detrás", "silencio", "muerto", "oscuridad", "sombra", "ultima", "última", "solo"],
    "animado": ["increible", "increíble", "brutal", "gratis", "todo", "nunca", "mejor", "peor", "millones", "gigante", "epico", "épico", "literalmente", "obvio", "desastre"],
    "curiosidad": ["secreto", "nadie", "todo", "nada", "nunca", "siempre", "realidad", "ciencia", "cerebro", "universo", "millones", "porcentaje"],
    "dilema": ["nadie", "todo", "nada", "nunca", "siempre", "regla", "trampa", "condena", "elegir", "solo", "unico", "único", "miedo", "familia", "secreto", "monedas"],
    "historia_real": ["nadie", "todo", "nada", "nunca", "primera", "ultima", "última", "verdad", "historia", "real", "record", "récord"],
}

_TWIST_TERROR = ("susurr", "detras", "detrás", "escuch", "silencio", "nadie", "mira", "miedo", "oscur")
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_QUOTED_RE = re.compile(r"[“\"«']([^”\"»']{2,40})[”\"»']")
_ALLCAPS_RE = re.compile(r"\b[A-ZÁÉÍÓÚÜÑ]{3,}\b")
_NUMBER_RE = re.compile(r"[$€£]?\d[\d.,]*\s?%?")


def _has_question(segment: str) -> bool:
    return "?" in segment


def _has_exclaim(segment: str) -> bool:
    return "!" in segment


def _has_ellipsis(segment: str) -> bool:
    return "…" in segment or "..." in segment


def _count_keyword(hay_norm: str, kw_norm: str) -> int:
    if not kw_norm:
        return 0
    return len(re.findall(rf"(?<![a-z0-9]){re.escape(kw_norm)}(?![a-z0-9])", hay_norm))


# ─────────────────────────── Clasificación heurística ───────────────────────────

def classify_heuristics(text: str, title: Optional[str], books: Optional[dict] = None,
                        forced_niche: Optional[str] = None) -> dict:
    books = books or load_playbooks()
    if forced_niche:
        book = books[forced_niche]
        return {
            "niche": forced_niche, "confidence": 1.0, "evidence": [],
            "reason": f"Nicho forzado por el usuario: {book.get('name', forced_niche)}.",
        }
    hay = normalize_for_match(text)
    title_norm = normalize_for_match(title or "")
    scores: dict[str, float] = {}
    details: dict[str, list[str]] = {}
    for pid, book in books.items():
        det = book.get("detection") or {}
        score = 0.0
        evidence: list[str] = []
        seen_signals: set[str] = set()
        for kw in det.get("keywords", []):
            kn = normalize_for_match(str(kw))
            if not kn or kn in seen_signals:
                continue
            seen_signals.add(kn)
            hits = _count_keyword(hay, kn)
            if hits:
                in_title = _count_keyword(title_norm, kn) > 0
                score += min(hits, 2) + (0.5 if in_title else 0.0)
                evidence.append(str(kw))
        for pat in det.get("patterns", []):
            pn = strip_accents(str(pat))
            if pn in seen_signals:
                continue
            seen_signals.add(pn)
            try:
                match = re.search(pn, hay, flags=re.IGNORECASE)
            except re.error:
                continue
            if match:
                score += 2.5
                evidence.append(match.group(0))
        scores[pid] = score
        details[pid] = evidence
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_id, top = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0.0
    if top <= 0:
        fallback = "curiosidad" if "curiosidad" in books else ordered[0][0]
        return {
            "niche": fallback, "confidence": 0.2, "evidence": [],
            "reason": "Sin señales de nicho claras; se usa el perfil genérico.",
        }
    margin = (top - second) / (top + second) if (top + second) > 0 else 0.0
    confidence = clamp(0.48 + 0.42 * margin + 0.03 * min(top, 5), 0.3, 0.97)
    evidence = details[top_id][:6]
    reason = f"Señales en el guion: {', '.join(evidence[:5])}."
    return {"niche": top_id, "confidence": round(confidence, 3), "evidence": evidence, "reason": reason}


# ─────────────────────────── Planner heurístico ───────────────────────────

def pick_emphasis(segment: str, niche: str, max_n: int = 2) -> list[str]:
    candidates: list[str] = []
    for match in _NUMBER_RE.finditer(segment):
        token = match.group(0).strip()
        if token and any(ch.isdigit() for ch in token):
            candidates.append(token)
    for match in _ALLCAPS_RE.finditer(segment):
        candidates.append(match.group(0))
    for match in _QUOTED_RE.finditer(segment):
        for word in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", match.group(1)):
            if len(word) >= 3:
                candidates.append(word)
                break
    words = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", segment)
    norm_words = {normalize_for_match(w) for w in words}
    for kw in EMPHASIS_KEYWORDS.get(niche, []):
        kw_norm = normalize_for_match(kw)
        if kw_norm in norm_words:
            for word in words:
                if normalize_for_match(word) == kw_norm:
                    candidates.append(word)
                    break
    return filter_emphasis(segment, candidates, limit=max_n)


def _pause_for(i: int, n: int, seg: str, book: dict, extra_ms: int = 0) -> int:
    if i == n - 1:
        return 0
    minp = int(book.get("min_pause_ms", 100))
    maxp = int(book.get("max_pause_ms", 1200))
    base = book.get("hook_pause_ms", book.get("default_pause_ms", 300)) if i == 0 else book.get("default_pause_ms", 300)
    pause = float(base)
    if _has_ellipsis(seg):
        pause *= 1.35
    elif _has_exclaim(seg) or _has_question(seg):
        pause *= 1.15
    if count_words(seg) <= 3:
        pause *= 1.2
    pause += extra_ms
    return int(clamp(pause, minp, maxp))


def _base_ann(seg: str, i: int, n: int, book: dict, niche: str, **kw) -> dict:
    return {
        "emotion": kw["emotion"],
        "intensity": kw["intensity"],
        "pace": kw["pace"],
        "whisper": kw.get("whisper", False),
        "emphasis_words": kw.get("emphasis_words", pick_emphasis(seg, niche)),
        "pause_after_ms": kw["pause_after_ms"],
        "reactions": kw.get("reactions", []),
        "direction": kw.get("direction"),
    }


def _annotate_terror(segs: list[str], book: dict) -> list[dict]:
    n = len(segs)
    out: list[dict] = []
    twist = None
    if n >= 3:
        twist = next((i for i in range(n) if (i / (n - 1)) >= 0.68), n - 1)
    whisper_used = 0
    for i, seg in enumerate(segs):
        p = i / (n - 1) if n > 1 else 0.0
        if p < 0.25:
            emo, inten = "calm", 0.45
        elif p < 0.55:
            emo, inten = "tense", 0.62
        elif p < 0.82:
            emo, inten = "afraid", 0.82
        else:
            emo, inten = "tense", 0.9
        if _has_question(seg):
            emo, inten = "mysterious", max(inten, 0.55)
        if _has_exclaim(seg) and p >= 0.5:
            emo, inten = "afraid", max(inten, 0.85)
        inten = round(clamp(inten + JITTER[i % 5], 0.2, 1.0), 3)
        pace = "slow" if (_has_ellipsis(seg) or i == n - 1) else "normal"
        norm = normalize_for_match(seg)
        whisper = False
        if n == 1:
            whisper = any(w in norm for w in _TWIST_TERROR)
        elif i == n - 1:
            whisper = True
        elif p >= 0.5 and whisper_used < 1 and any(w in norm for w in _TWIST_TERROR):
            whisper = True
        if whisper:
            whisper_used += 1
        reactions = []
        if twist is not None and i == twist:
            reactions.append({"type": "breath", "placement": "start"})
        pause = _pause_for(i, n, seg, book)
        if twist is not None and i == twist - 1:
            pause = max(pause, min(int(book.get("max_pause_ms", 1200)), int(pause * 1.25)))
        out.append(_base_ann(seg, i, n, book, "terror", emotion=emo, intensity=inten, pace=pace,
                             whisper=whisper, pause_after_ms=pause, reactions=reactions))
    return out


def _annotate_animado(segs: list[str], book: dict) -> list[dict]:
    n = len(segs)
    out: list[dict] = []
    cycle = [("excited", 0.9), ("happy", 0.82), ("amused", 0.86), ("excited", 0.88)]
    laughs = 0
    for i, seg in enumerate(segs):
        emo, inten = cycle[i % len(cycle)]
        if _has_exclaim(seg):
            emo, inten = "excited", 0.95
        elif _has_question(seg):
            emo, inten = ("amused", 0.85) if emo != "excited" else ("excited", 0.88)
        inten = round(clamp(inten + JITTER[i % 5] * 0.8, 0.4, 1.0), 3)
        wc = count_words(seg)
        pace = "fast" if (_has_exclaim(seg) or (wc >= 8 and i % 3 == 1) or (i == 0 and wc >= 6)) else "normal"
        norm = normalize_for_match(seg)
        reactions = []
        if laughs < 2 and any(k in norm for k in ("jaja", "risa")):
            reactions.append({"type": "laugh", "placement": "start"})
            laughs += 1
        out.append(_base_ann(seg, i, n, book, "animado", emotion=emo, intensity=inten, pace=pace,
                             whisper=False, pause_after_ms=_pause_for(i, n, seg, book), reactions=reactions))
    return out


def _annotate_curiosidad(segs: list[str], book: dict) -> list[dict]:
    n = len(segs)
    out: list[dict] = []
    for i, seg in enumerate(segs):
        p = i / (n - 1) if n > 1 else 0.0
        if p < 0.3:
            emo, inten = "curious", 0.55
        elif p < 0.6:
            emo, inten = "curious", 0.65
        elif p < 0.85:
            emo, inten = "surprised", 0.72
        else:
            emo, inten = "happy", 0.7
        if _has_question(seg):
            emo, inten = "curious", max(inten, 0.6)
        if _has_exclaim(seg):
            emo, inten = "surprised", max(inten, 0.72)
        inten = round(clamp(inten + JITTER[i % 5], 0.25, 1.0), 3)
        pace = "slow" if _has_ellipsis(seg) else "normal"
        out.append(_base_ann(seg, i, n, book, "curiosidad", emotion=emo, intensity=inten, pace=pace,
                             pause_after_ms=_pause_for(i, n, seg, book)))
    return out


def _annotate_dilema(segs: list[str], book: dict) -> list[dict]:
    n = len(segs)
    out: list[dict] = []
    twist = 0
    if n >= 2:
        twist = min(n - 1, max(1, round((n - 1) * 0.68)))
    for i, seg in enumerate(segs):
        p = i / (n - 1) if n > 1 else 0.0
        if p < 0.18:
            emo, inten = "tense", 0.7
        elif p < 0.5:
            emo, inten = "tense", 0.72
        elif p < 0.68:
            emo, inten = "curious", 0.66
        elif p < 0.86:
            emo, inten = "surprised", 0.8
        else:
            emo, inten = "calm", 0.6
        if i == n - 1 and _has_exclaim(seg):
            emo, inten = "amused", 0.68
        if _has_question(seg) and p < 0.6:
            emo, inten = "curious", max(inten, 0.62)
        inten = round(clamp(inten + JITTER[i % 5], 0.25, 1.0), 3)
        pace = "slow" if (_has_ellipsis(seg) or i == twist or i == 0) else "normal"
        reactions = []
        if n >= 2 and i == twist:
            reactions.append({"type": "breath", "placement": "start"})
        pause = _pause_for(i, n, seg, book)
        if twist > 0 and i == twist - 1:
            pause = max(pause, min(int(book.get("max_pause_ms", 1200)), 600))
        out.append(_base_ann(seg, i, n, book, "dilema", emotion=emo, intensity=inten, pace=pace,
                             pause_after_ms=pause, reactions=reactions))
    return out


def _annotate_historia_real(segs: list[str], book: dict) -> list[dict]:
    n = len(segs)
    out: list[dict] = []
    for i, seg in enumerate(segs):
        p = i / (n - 1) if n > 1 else 0.0
        if p < 0.25:
            emo, inten = "curious", 0.5
        elif p < 0.55:
            emo, inten = "calm", 0.55
        elif p < 0.8:
            emo, inten = "tense", 0.7
        elif p < 0.9:
            emo, inten = "surprised", 0.75
        else:
            emo, inten = "melancholic", 0.6
        if _has_exclaim(seg) and p >= 0.4:
            emo, inten = "afraid", max(inten, 0.78)
        if _has_question(seg) and p < 0.5:
            emo, inten = "curious", max(inten, 0.58)
        inten = round(clamp(inten + JITTER[i % 5], 0.25, 1.0), 3)
        pace = "slow" if (_has_ellipsis(seg) or (_YEAR_RE.search(seg) and count_words(seg) <= 12)) else "normal"
        out.append(_base_ann(seg, i, n, book, "historia_real", emotion=emo, intensity=inten, pace=pace,
                             pause_after_ms=_pause_for(i, n, seg, book)))
    return out


_PLANNERS = {
    "terror": _annotate_terror,
    "animado": _annotate_animado,
    "curiosidad": _annotate_curiosidad,
    "dilema": _annotate_dilema,
    "historia_real": _annotate_historia_real,
}


def plan_segments_heuristic(segments: list[str], book: dict) -> list[dict]:
    niche = book["id"]
    planner = _PLANNERS.get(niche, _annotate_curiosidad)
    return planner(segments, book)


# ─────────────────────────── Director LLM ───────────────────────────

_JSON_SHAPE = {
    "niche": "terror|animado|curiosidad|dilema|historia_real",
    "niche_confidence": 0.0,
    "niche_evidence": ["palabra o frase textual del guion"],
    "niche_reason": "por qué elegiste ese nicho (1-2 oraciones)",
    "narrative_arc": "arco emocional del guion en una línea",
    "delivery_brief": "indicaciones generales de entrega (1-2 oraciones, español)",
    "segments": [
        {
            "index": 1,
            "emotion": "una de: " + "|".join(EMOTIONS),
            "intensity": 0.0,
            "pace": "slow|normal|fast",
            "whisper": False,
            "emphasis_words": ["palabra exacta del segmento (0-3)"],
            "pause_after_ms": 300,
            "reactions": [{"type": "breath|sigh|laugh", "placement": "start|end"}],
            "direction": "frase corta en inglés con dirección extra (o vacío)",
        }
    ],
}


def build_llm_messages(script_text: str, segments: list[str], title: Optional[str],
                       context: Optional[dict], requested_niche: Optional[str]) -> list[dict]:
    books = load_playbooks()
    summary = playbook_summary()
    forced = requested_niche or ""
    context = context or {}
    lines = []
    for idx, seg in enumerate(segments, start=1):
        lines.append(f"[{idx}] {seg}")
    system = (
        "Sos el director de voz de un canal de Shorts para TikTok y Facebook en español. "
        "Recibís un guion ya dividido en segmentos numerados. Tu trabajo es (1) detectar el nicho del guion "
        "y (2) dirigir la narración segmento por segmento según el playbook del nicho. "
        "El texto NO se modifica: solo se anota. Respondés ÚNICAMENTE un objeto JSON válido, sin markdown, "
        "sin explicaciones fuera del JSON."
    )
    user = f"""## Contexto del video
- Título: {title or '(sin título)'}
- Plataforma: {context.get('platform', 'TikTok / Facebook Shorts')}
- Serie/canal: {context.get('series', '(no especificada)')}
- Público: {context.get('audience', '(general)')}
- Nicho forzado por el usuario: {forced or '(ninguno: detectalo vos)'}
- Duración objetivo: Short vertical de 40-75 s.

## Guion completo (contexto; el texto a anotar está en SEGMENTOS)
{script_text.strip()}

## SEGMENTOS a anotar ({len(segments)} segmentos, un objeto por cada índice)
{chr(10).join(lines)}

## Catálogo de nichos y playbooks
{json.dumps(summary, ensure_ascii=False, indent=1)}

## Reglas obligatorias
1. Elegí exactamente un nicho del catálogo (o respetá el forzado). En "niche_evidence" citá 2-5 palabras o frases textuales del guion que lo justifiquen.
2. Para cada segmento devolvé TODOS los campos del esquema: index (1..{len(segments)}), emotion, intensity (0.0-1.0), pace ("slow"|"normal"|"fast"), whisper (bool), emphasis_words (0-3 palabras exactas presentes en ese segmento), pause_after_ms (entero dentro de min_pause_ms..max_pause_ms del playbook; el último segmento SIEMPRE 0), reactions (lista de {{"type":"breath"|"sigh"|"laugh","placement":"start"|"end"}}, solo las permitidas por el playbook y con moderación), direction (frase corta en inglés con dirección extra de entrega, o "").
3. Emociones válidas: {', '.join(EMOTIONS)}.
4. Seguí la "guia" y el target_wpm del playbook elegido. El ritmo y las pausas deben ser coherentes con el nicho y con la duración de Short.
5. No cambies, resumas ni inventes el texto de los segmentos; solo anotación por índice.
6. Respondé SOLO JSON con esta forma exacta:
{json.dumps(_JSON_SHAPE, ensure_ascii=False, indent=1)}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _merge_llm_annotations(raw: dict, segments: list[str], book: dict,
                           heuristic_anns: list[dict]) -> tuple[list[dict], list[dict]]:
    n = len(segments)
    if not isinstance(raw, dict):
        raise LLMError("El LLM no devolvió un objeto JSON.")
    raw_segs = raw.get("segments")
    if not isinstance(raw_segs, list) or not raw_segs:
        raise LLMError("El LLM no devolvió la lista 'segments'.")
    by_index: dict[int, dict] = {}
    for pos, item in enumerate(raw_segs, start=1):
        if not isinstance(item, dict):
            continue
        idx_raw = item.get("index", item.get("id", item.get("n")))
        try:
            idx = int(idx_raw)
        except (TypeError, ValueError):
            idx = pos if len(raw_segs) == n else None
        if idx is not None and 1 <= idx <= n and idx not in by_index:
            by_index[idx] = item
    missing = [i for i in range(1, n + 1) if i not in by_index]
    if missing:
        raise LLMError(f"El LLM no anotó los segmentos {missing}.")
    warnings: list[dict] = []
    allowed_reactions = book.get("allowed_reactions", [])
    allows_whisper = bool(book.get("allows_whisper", False))
    minp = int(book.get("min_pause_ms", 100))
    maxp = int(book.get("max_pause_ms", 1200))
    merged: list[dict] = []
    for i in range(1, n + 1):
        item = by_index[i]
        heur = heuristic_anns[i - 1]
        text = segments[i - 1]
        emotion = str(item.get("emotion") or "").strip().lower()
        if emotion not in EMOTIONS:
            emotion = heur["emotion"]
        intensity = as_float(item.get("intensity"), heur["intensity"], 0.0, 1.0)
        pace = str(item.get("pace") or "").strip().lower()
        if pace not in PACES:
            pace = heur["pace"]
        whisper = bool(item.get("whisper", heur["whisper"])) and allows_whisper
        if "emphasis_words" in item and isinstance(item.get("emphasis_words"), list):
            emphasis = filter_emphasis(text, [str(w) for w in item["emphasis_words"]], limit=3)
        else:
            emphasis = heur["emphasis_words"]
        raw_emphasis = item.get("emphasis_words")
        if isinstance(raw_emphasis, list) and raw_emphasis and not emphasis:
            # El LLM citó palabras que no existen en el segmento: caer a heurística.
            emphasis = heur["emphasis_words"]
        if "reactions" in item:
            reactions = normalize_reactions(item.get("reactions"), allowed_reactions, warnings, i)
        else:
            reactions = heur["reactions"]
        pause_raw = item.get("pause_after_ms", item.get("pause_ms"))
        pause = as_int(pause_raw, heur["pause_after_ms"], minp, maxp)
        if i == n:
            pause = 0
        direction = normalize_direction(item.get("direction"))
        merged.append({
            "emotion": emotion, "intensity": round(intensity, 3), "pace": pace,
            "whisper": whisper, "emphasis_words": emphasis, "pause_after_ms": pause,
            "reactions": reactions, "direction": direction,
        })
    return merged, warnings


# ─────────────────────────── Orquestación ───────────────────────────

def create_voice_script(
    text: str,
    *,
    title: Optional[str] = None,
    niche: Optional[str] = None,
    director: str = "auto",
    engine: Optional[str] = None,
    language: str = "es",
    context: Optional[dict] = None,
    voice: Optional[dict] = None,
    llm_config: Optional[LLMConfig] = None,
) -> Dict[str, Any]:
    """Crea un VoiceScript validado a partir del guion."""
    books = load_playbooks()
    segments = split_script(text)
    if not segments:
        raise ValueError("El guion está vacío o no tiene texto hablable.")
    requested_niche = None
    if niche and str(niche).strip().lower() not in ("auto", ""):
        requested_niche = resolve_niche(niche)
        if not requested_niche:
            raise ValueError(f"Nicho desconocido: {niche!r}. Válidos: {', '.join(books)}")
    if engine:
        resolved_engine = resolve_engine(engine)
        if not resolved_engine:
            raise ValueError(f"Engine desconocido: {engine!r}. Válidos: omnivoice, voxcpm2, cosyvoice3, indextts2.")
    else:
        resolved_engine = None
    title = (title or "").strip() or (segments[0][:60] + ("…" if len(segments[0]) > 60 else ""))
    context = dict(context or {})
    director_mode = (director or "auto").strip().lower()
    if director_mode not in ("auto", "llm", "heuristic"):
        raise ValueError("director debe ser auto, llm o heuristic.")

    warnings: list[dict] = []
    director_meta: dict = {"mode": director_mode, "provider": "heuristic", "model": None, "used_llm": False}
    llm_raw: Optional[dict] = None
    llm_fallback_reason: Optional[str] = None

    if director_mode in ("auto", "llm"):
        try:
            cfg = llm_config or resolve_config()
            if cfg is None:
                raise LLMError("No hay LLM configurado (definí VOICE_DIRECTOR_LLM_BASE_URL/MODEL/KEY o abrí LM Studio).")
            messages = build_llm_messages(text, segments, title, context, requested_niche)
            content = chat_completion(messages, cfg, temperature=0.2)
            llm_raw = parse_json_object(content)
            director_meta.update({
                "provider": cfg.source, "model": cfg.model, "base_url": cfg.base_url,
                "used_llm": True,
            })
        except LLMError as exc:
            if director_mode == "llm":
                raise
            llm_fallback_reason = str(exc)
            warnings.append({"segment": 0, "code": "llm_fallback",
                             "message": f"Director LLM no disponible; se usó heurística offline. Detalle: {str(exc)[:240]}"})
            director_meta["fallback_reason"] = llm_fallback_reason

    if llm_raw is not None:
        # 1) Nicón y metadatos de clasificación.
        niche_raw = llm_raw.get("niche")
        llm_niche = resolve_niche(str(niche_raw)) if niche_raw else None
        heuristic_cls = classify_heuristics(text, title, books, requested_niche)
        if requested_niche:
            final_niche = requested_niche
            confidence = as_float(llm_raw.get("niche_confidence"), 0.7, 0.0, 1.0)
            if llm_niche != requested_niche:
                confidence = min(confidence, 0.6)
            reason = str(llm_raw.get("niche_reason") or "").strip()[:600] or heuristic_cls["reason"]
            evidence = [str(x)[:160] for x in (llm_raw.get("niche_evidence") or []) if isinstance(x, (str, int, float))][:6]
        elif llm_niche:
            final_niche = llm_niche
            cls_llm = classify_heuristics(text, title, books, final_niche)
            confidence = as_float(llm_raw.get("niche_confidence"), cls_llm["confidence"], 0.0, 1.0)
            reason = str(llm_raw.get("niche_reason") or "").strip()[:600] or cls_llm["reason"]
            evidence = [str(x)[:160] for x in (llm_raw.get("niche_evidence") or []) if isinstance(x, (str, int, float))][:6]
        else:
            final_niche = heuristic_cls["niche"]
            confidence = heuristic_cls["confidence"]
            reason = heuristic_cls["reason"]
            evidence = heuristic_cls["evidence"]
            warnings.append({"segment": 0, "code": "niche_fallback",
                             "message": f"El LLM devolvió un nicho desconocido ({niche_raw!r}); se clasificó por heurística."})
        book = books[final_niche]
        heuristic_anns = plan_segments_heuristic(segments, book)
        try:
            anns, merge_warnings = _merge_llm_annotations(llm_raw, segments, book, heuristic_anns)
            warnings.extend(merge_warnings)
        except LLMError as exc:
            if director_mode == "llm":
                raise
            # El LLM clasificó pero anotó mal: conservamos su nicho y anotamos con heurística.
            warnings.append({"segment": 0, "code": "llm_annotations_fallback",
                             "message": f"Anotación del LLM inválida ({str(exc)[:180]}); se usó el planner heurístico para los segmentos."})
            anns = heuristic_anns
            director_meta.update({"used_llm": False, "provider": "heuristic", "model": None})
            director_meta["fallback_reason"] = llm_fallback_reason or str(exc)
        if llm_niche or requested_niche:
            # Si el LLM clasificó bien pero falló la anotación, el nicho elegido sigue siendo válido.
            pass
        else:
            llm_raw = {"_meta_only": True}
    else:
        cls = classify_heuristics(text, title, books, requested_niche)
        final_niche = cls["niche"]
        confidence = cls["confidence"]
        reason = cls["reason"]
        evidence = cls["evidence"]
        book = books[final_niche]
        anns = plan_segments_heuristic(segments, book)

    # Si veníamos de LLM con anotación caída y no había nicio LLM, re-clasificar coherentemente.
    if llm_raw is not None and not director_meta.get("used_llm"):
        # Nos quedamos con final_niche (forzado o válido del LLM/heurística); ya está definido.
        pass

    # Metadatos generales desde LLM (si los hay y son válidos).
    narrative_arc = DEFAULT_ARCS.get(final_niche, "")
    delivery_brief = book.get("delivery_brief", "")
    if isinstance(llm_raw, dict):
        arc_raw = llm_raw.get("narrative_arc")
        brief_raw = llm_raw.get("delivery_brief")
        if isinstance(arc_raw, str) and arc_raw.strip():
            narrative_arc = arc_raw.strip()[:400]
        if isinstance(brief_raw, str) and brief_raw.strip():
            delivery_brief = brief_raw.strip()[:600]

    final_segments = [{"text": seg_text, **ann} for seg_text, ann in zip(segments, anns)]

    voice_out = default_voice(book, resolved_engine or book.get("default_engine", "voxcpm2"), language)
    if isinstance(voice, dict):
        for key, value in voice.items():
            if key in voice_out and value is not None:
                voice_out[key] = value
    if language:
        voice_out["language"] = language
    if context.get("ref_audio"):
        voice_out["ref_audio"] = context["ref_audio"]
    if context.get("ref_text"):
        voice_out["ref_text"] = context["ref_text"]
    if context.get("profile_id"):
        voice_out["profile_id"] = context["profile_id"]
    if context.get("seed") is not None:
        voice_out["seed"] = context["seed"]

    script: Dict[str, Any] = {
        "title": title,
        "niche": final_niche,
        "niche_confidence": round(float(confidence), 3),
        "niche_evidence": evidence,
        "niche_reason": reason,
        "narrative_arc": narrative_arc,
        "delivery_brief": delivery_brief,
        "engine": resolved_engine or book.get("default_engine", "voxcpm2"),
        "voice": voice_out,
        "target_wpm": list(book.get("target_wpm", [150, 170])),
        "loudness_lufs": float(book.get("loudness_lufs", -14.4)),
        "true_peak_db": float(book.get("true_peak_db", -1.0)),
        "segments": final_segments,
        "warnings": warnings,
        "source": {
            "word_count": count_words(" ".join(segments)),
            "segment_count": len(segments),
            "context": context,
        },
        "director": director_meta,
    }
    if requested_niche:
        script["requested_niche"] = requested_niche
    return validate_voice_script(script)
