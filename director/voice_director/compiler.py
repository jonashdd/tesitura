"""Compilador: VoiceScript -> RenderPlan concreto para un engine de VoiceStudio.

Reglas de oro:
- Un tag que el engine no entiende NUNCA se manda literal (se leería en voz alta).
- Las pausas se ensamblan como silencio real entre segmentos (no dependen del motor).
- Cada capacidad no soportada queda registrada en ``warnings`` con su alternativa.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .engines import (
    api_engine_id, capabilities, direction_text, engine_display, indextts_emotion_fields, resolve_engine,
)
from .models import validate_voice_script
from .playbooks import load_playbooks
from .text_utils import wrap_words

RENDER_PLAN_VERSION = "1.0"


def _apply_markup(text: str, emphasis_words: list[str], pace: str, caps: dict, engine: str,
                  warnings: list[dict], seg_id: int, source_direction: Optional[str]) -> tuple[str, bool]:
    """Devuelve (texto_compilado, whisper_fue_absorbido_por_direccion)."""
    compiled = text
    if caps.get("markup"):
        if emphasis_words:
            compiled = wrap_words(compiled, emphasis_words)
        if pace == "slow":
            compiled = f"[slow]{compiled}[/slow]"
        elif pace == "fast":
            compiled = f"[fast]{compiled}[/fast]"
    return compiled, False


def _prepend_reaction(text: str, tag: str) -> str:
    return f"{tag} {text}".strip()


def _append_reaction(text: str, tag: str) -> str:
    return f"{text} {tag}".strip()


def compile_plan(script: Dict[str, Any], engine: Optional[str] = None) -> Dict[str, Any]:
    """Compila un VoiceScript validado (o crudo) a un RenderPlan listo para renderizar."""
    script = validate_voice_script(script)
    books = load_playbooks()
    book = books[script["niche"]]

    target_engine_raw = engine or script.get("engine") or book.get("default_engine", "voxcpm2")
    target_engine = resolve_engine(target_engine_raw)
    if not target_engine:
        raise ValueError(f"Engine desconocido: {target_engine_raw!r}. Válidos: {', '.join(('omnivoice','voxcpm2','cosyvoice3','indextts2'))}")
    caps = capabilities(target_engine)
    display = engine_display(target_engine)

    warnings: list[dict] = [dict(w) for w in script.get("warnings", [])]
    called_reactions: set[str] = set()

    # Aviso agregado si el engine no acepta emoción inline y el guion la usa.
    emotional_segments = [s["id"] for s in script["segments"]
                          if s["emotion"] != "neutral" and s["intensity"] >= 0.2]
    if caps["emotion"] == "none" and emotional_segments:
        warnings.append({
            "segment": 0, "code": "engine_emotion_limited",
            "message": (f"{display} no acepta dirección emocional inline ({len(emotional_segments)} segmentos con emoción). "
                        "La emoción depende de la voz de referencia; para dirigir emoción usá voxcpm2, cosyvoice3 o indextts2."),
        })

    calls: list[dict] = []
    min_pause = int(book.get("min_pause_ms", 100))
    max_pause = int(book.get("max_pause_ms", 1200))
    for seg in script["segments"]:
        sid = seg["id"]
        text = seg["text"]
        pace = seg["pace"]
        whisper = bool(seg["whisper"])
        reactions = list(seg.get("reactions") or [])
        seg_warnings_before = len(warnings)

        # 1) Dirección / instruct (para engines con direction).
        instruct: Optional[str] = None
        if caps["instruct"]:
            instruct = direction_text(
                seg["emotion"], seg["intensity"], pace, whisper,
                seg.get("direction"), book.get("default_direction_en"),
            ) or None
            if whisper and not caps.get("whisper_inline"):
                whisper = False

        # 2) Emoción graduada (IndexTTS).
        emo_fields: dict = {}
        if caps["emotion"] == "graded":
            emo_fields = indextts_emotion_fields(seg["emotion"], seg["intensity"])

        # 3) Susurro no soportado inline -> warning y se omite.
        if whisper and not caps.get("whisper_inline") and not caps["instruct"]:
            if target_engine == "omnivoice":
                hint = "Diseñá una voz con Style=whisper y bloqueala como identidad, o usá voxcpm2/cosyvoice3."
            else:
                hint = "Usá una referencia/identidad susurrada bloqueada, o cambiá a voxcpm2/cosyvoice3."
            warnings.append({
                "segment": sid, "code": "whisper_unsupported",
                "message": f"{display} no acepta susurro inline; se omite. {hint}",
            })
            whisper = False

        # 4) Markup SSML-lite (slow/fast/emphasis).
        compiled_text, _ = _apply_markup(text, seg["emphasis_words"], pace, caps, target_engine,
                                         warnings, sid, seg.get("direction"))

        # 5) Reacciones nativas (se omiten o agregan según capacidad).
        added_tags: list[str] = []
        dropped_reactions: list[str] = []
        for reaction in reactions:
            rtype = reaction.get("type", "")
            placement = reaction.get("placement", "start")
            tag = caps["reactions"].get(rtype)
            called_reactions.add(rtype)
            if not tag:
                dropped_reactions.append(rtype)
                hint = ""
                if rtype == "breath":
                    hint = " Para respiración on-demand usá CosyVoice 3 ([breath])."
                elif target_engine == "voxcpm2":
                    hint = " VoxCPM2 no tiene tags de reacción: poné la respiración/risa en el clip de referencia o agregá la dirección en 'direction'."
                warnings.append({
                    "segment": sid, "code": "reaction_unsupported",
                    "message": f"Reacción '{rtype}' no soportada por {display}; se omite.{hint}",
                })
                continue
            if placement == "end":
                compiled_text = _append_reaction(compiled_text, tag)
            else:
                compiled_text = _prepend_reaction(compiled_text, tag)
            added_tags.append(tag)

        # 6) Form fields para POST /generate de VoiceStudio.
        language = script["voice"].get("language") or "es"
        form: dict = {
            "text": compiled_text,
            "engine": api_engine_id(target_engine),
            "language": language,
        }
        voice = script["voice"]
        if voice.get("profile_id"):
            form["profile_id"] = str(voice["profile_id"])
        elif voice.get("preset_voice"):
            form["preset_voice"] = str(voice["preset_voice"])
        if voice.get("ref_text"):
            form["ref_text"] = str(voice["ref_text"])
        if voice.get("seed") is not None:
            form["seed"] = int(voice["seed"])
        if instruct:
            form["instruct"] = instruct
        if emo_fields:
            if "emo_vector" in emo_fields:
                import json as _json
                form["emo_vector"] = _json.dumps(emo_fields["emo_vector"])
            if "emo_text" in emo_fields:
                form["emo_text"] = emo_fields["emo_text"]
                form["emo_alpha"] = emo_fields["emo_alpha"]

        engine_controls = {}
        if instruct:
            engine_controls["instruct"] = instruct
        if emo_fields:
            engine_controls.update(emo_fields)
        if added_tags:
            engine_controls["reaction_tags"] = added_tags
        if dropped_reactions:
            engine_controls["dropped_reactions"] = dropped_reactions
        if seg["emphasis_words"] and caps.get("markup"):
            engine_controls["emphasis_words"] = seg["emphasis_words"]
        if pace in ("slow", "fast"):
            engine_controls["pace_markup"] = pace
        if whisper:
            engine_controls["whisper"] = "instruct" if caps.get("whisper_inline") else "voice"

        calls.append({
            "index": sid,
            "engine": target_engine,
            "text_plain": text,
            "compiled_text": compiled_text,
            "pause_after_ms": 0 if sid == len(script["segments"]) else int(seg["pause_after_ms"]),
            "form": form,
            "engine_controls": engine_controls,
            "meta": {
                "emotion": seg["emotion"],
                "intensity": seg["intensity"],
                "pace": pace,
                "whisper": whisper,
                "emphasis_words": seg["emphasis_words"],
                "reactions": seg["reactions"],
                "direction": seg.get("direction"),
            },
            "compile_warnings": warnings[seg_warnings_before:],
        })

    return {
        "version": RENDER_PLAN_VERSION,
        "title": script.get("title") or "Sin título",
        "niche": script["niche"],
        "niche_name": script.get("niche_name"),
        "engine": target_engine,
        "api_engine": api_engine_id(target_engine),
        "engine_display": display,
        "voice": dict(script["voice"]),
        "language": script["voice"].get("language") or "es",
        "target_wpm": list(script["target_wpm"]),
        "loudness_lufs": float(script["loudness_lufs"]),
        "true_peak_db": float(script["true_peak_db"]),
        "delivery_brief": script.get("delivery_brief", ""),
        "warnings": warnings,
        "calls": calls,
    }


def summarize_plan_warnings(plan: Dict[str, Any]) -> list[str]:
    seen: set[tuple] = set()
    lines: list[str] = []
    for w in plan.get("warnings", []):
        key = (w.get("code"), w.get("message"))
        if key in seen:
            continue
        seen.add(key)
        prefix = f"seg {w.get('segment')}: " if w.get("segment") else ""
        lines.append(f"[{w.get('code')}] {prefix}{w.get('message')}")
    return lines
