"""Renderiza un RenderPlan con VoiceStudio local, ensambla, masteriza y reporta."""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, Optional

from .audio import (
    AudioError, apply_tempo, assemble_segments, master_loudness, probe_duration,
)
from .engines import api_engine_id, engine_display
from .text_utils import count_words
from .voicestudio import VoiceStudioClient, VoiceStudioError, engine_state


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def render_plan(
    plan: Dict[str, Any],
    out_dir: str | Path,
    *,
    client: Optional[VoiceStudioClient] = None,
    profile_id: Optional[str] = None,
    ref_audio: Optional[str] = None,
    ref_text: Optional[str] = None,
    seed: Optional[int] = None,
    preset_voice: Optional[str] = None,
    language: Optional[str] = None,
    force: bool = False,
    fit_wpm: bool = False,
) -> Dict[str, Any]:
    client = client or VoiceStudioClient()
    out_dir = Path(out_dir)
    seg_dir = out_dir / "segments"
    tmp_dir = out_dir / "tmp"
    seg_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    calls = plan.get("calls") or []
    if not calls:
        raise ValueError("El RenderPlan no tiene llamadas (calls).")
    engine = plan["engine"]

    health = client.health()
    if not health.get("ok"):
        raise VoiceStudioError(
            f"VoiceStudio no responde en {client.base_url}. Iniciá el backend/app y reintentá "
            "(o corré `python -m voice_director doctor`)."
        )
    try:
        live_engines = client.list_tts_engines()
    except VoiceStudioError:
        live_engines = {}
    state, detail = engine_state(live_engines, api_engine_id(engine))
    if state == "unavailable":
        raise VoiceStudioError(
            f"El engine '{engine}' no está disponible en VoiceStudio: {detail}. "
            "Instalalo desde Model Catalogue o volvé a compilar con otro --engine."
        )

    # Archivo de referencia opcional (override por CLI).
    ref_path: Optional[Path] = None
    ref_info: Optional[dict] = None
    if ref_audio:
        ref_path = Path(ref_audio).expanduser().resolve()
        if not ref_path.is_file():
            raise FileNotFoundError(f"No existe el audio de referencia: {ref_path}")
        ref_info = {
            "path": str(ref_path), "name": ref_path.name,
            "size": ref_path.stat().st_size, "sha256": _file_sha256(ref_path),
        }

    rendered: list[dict] = []
    for call in calls:
        index = int(call["index"])
        form = {k: v for k, v in (call.get("form") or {}).items() if v is not None}
        # Overrides de voz (precedencia: preset < ref_audio < profile_id).
        if ref_path is not None or ref_info is not None:
            form.pop("profile_id", None)
            form.pop("preset_voice", None)
            form.pop("ref_text", None)
            if ref_text:
                form["ref_text"] = ref_text
        if preset_voice:
            form.pop("profile_id", None)
            form.pop("ref_text", None)
            form["preset_voice"] = preset_voice
        if profile_id:
            form.pop("preset_voice", None)
            form.pop("ref_text", None)
            form["profile_id"] = profile_id
        if seed is not None:
            form["seed"] = int(seed)
        if language:
            form["language"] = language
        form["engine"] = api_engine_id(engine)

        hash_payload = json.dumps(form, sort_keys=True, ensure_ascii=False)
        if ref_info:
            hash_payload += "|ref:" + ref_info["sha256"]
        call_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

        wav_path = seg_dir / f"seg_{index:03d}.wav"
        meta_path = seg_dir / f"seg_{index:03d}.json"
        reused = False
        if not force and wav_path.is_file() and wav_path.stat().st_size > 44 and meta_path.is_file():
            try:
                previous = json.loads(meta_path.read_text(encoding="utf-8"))
                if previous.get("hash") == call_hash:
                    reused = True
            except Exception:  # noqa: BLE001
                reused = False
        if not reused:
            files = None
            if ref_path is not None:
                ctype = mimetypes.guess_type(ref_path.name)[0] or "application/octet-stream"
                files = {"ref_audio": (ref_path.name, ref_path.read_bytes(), ctype)}
            try:
                audio_bytes = client.generate_wav(form, files=files)
            except VoiceStudioError as exc:
                raise VoiceStudioError(f"Segmento {index}: {exc}") from exc
            wav_path.write_bytes(audio_bytes)
            _write_json(meta_path, {
                "hash": call_hash, "index": index, "text_plain": call["text_plain"],
                "compiled_text": form.get("text"), "form": form,
                "engine_controls": call.get("engine_controls"), "meta": call.get("meta"),
                "pause_after_ms": call.get("pause_after_ms", 0),
                "reused_cache": False,
            })
        else:
            meta_path.write_text(json.dumps({
                **json.loads(meta_path.read_text(encoding="utf-8")), "reused_cache": True,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rendered.append({
            "call": call, "form": form, "wav_path": wav_path, "reused_cache": reused,
            "meta": call.get("meta") or {},
        })

    # ── Ensamblado con pausas reales ─────────────────────────────────────────
    raw_path = out_dir / "narration_raw.wav"
    pauses = [int(r["call"].get("pause_after_ms", 0) or 0) for r in rendered]
    timeline = assemble_segments([r["wav_path"] for r in rendered], pauses, raw_path, tmp_dir)

    words = sum(count_words(r["call"]["text_plain"]) for r in rendered)
    target = list(plan.get("target_wpm") or [150, 170])
    lo, hi = float(target[0]), float(target[1])
    speech_seconds = sum(t["duration"] for t in timeline)
    total_seconds = probe_duration(raw_path)
    if total_seconds <= 0:
        raise AudioError("El audio ensamblado tiene duración 0.")

    def wpm(total_s: float, speech_s: float) -> dict:
        w_total = words / (total_s / 60.0) if total_s > 0 else 0.0
        w_speech = words / (speech_s / 60.0) if speech_s > 0 else 0.0
        return {
            "total": round(w_total, 1), "speech": round(w_speech, 1),
            "target": [lo, hi],
            "in_range": bool(lo <= w_total <= hi), "speech_in_range": bool(lo <= w_speech <= hi),
        }

    tempo_ratio = 1.0
    source_path = raw_path
    fit_note = None
    initial_wpm = wpm(total_seconds, speech_seconds)
    if fit_wpm and not initial_wpm["in_range"]:
        target_mid = (lo + hi) / 2.0
        desired_total = words / (target_mid / 60.0) if target_mid > 0 else total_seconds
        ratio = total_seconds / desired_total if desired_total > 0 else 1.0
        ratio = max(0.9, min(1.12, ratio))
        if abs(ratio - 1.0) >= 0.015:
            fitted = out_dir / "narration_fitted.wav"
            apply_tempo(raw_path, fitted, ratio)
            source_path = fitted
            tempo_ratio = ratio
            total_seconds = probe_duration(fitted)
            speech_seconds = speech_seconds / ratio
            factor = 1.0 / ratio
            for item in timeline:
                item["start"] = round(item["start"] * factor, 4)
                item["end"] = round(item["end"] * factor, 4)
                item["duration"] = round(item["duration"] * factor, 4)
            fit_note = f"atempo {ratio:.3f} aplicado para acercar WPM al objetivo {target_mid:.0f}"

    # ── Master de loudness ───────────────────────────────────────────────────
    final_path = out_dir / "narration.wav"
    loud = master_loudness(source_path, final_path, float(plan["loudness_lufs"]), float(plan["true_peak_db"]))
    after = loud["after"]
    wpm_final = wpm(total_seconds, speech_seconds)
    loudness_pass = (
        after.get("input_i") is not None and abs(after["input_i"] - float(plan["loudness_lufs"])) <= 0.6
        and after.get("input_tp") is not None and after["input_tp"] <= float(plan["true_peak_db"]) + 0.15
    )

    # ── Timeline/captions y reporte ──────────────────────────────────────────
    seg_report: list[dict] = []
    captions_segments: list[dict] = []
    for item, r in zip(timeline, rendered):
        call = r["call"]
        meta = r["meta"]
        seg_entry = {
            "index": int(call["index"]),
            "text": call["text_plain"],
            "compiled_text": r["form"].get("text"),
            "emotion": meta.get("emotion"), "intensity": meta.get("intensity"),
            "pace": meta.get("pace"), "whisper": meta.get("whisper"),
            "emphasis_words": meta.get("emphasis_words") or [],
            "reactions": meta.get("reactions") or [],
            "direction": meta.get("direction"),
            "start": item["start"], "end": item["end"], "duration": item["duration"],
            "pause_after_ms": int(call.get("pause_after_ms", 0) or 0),
            "reused_cache": r["reused_cache"],
            "engine_controls": call.get("engine_controls") or {},
        }
        seg_report.append(seg_entry)
        captions_segments.append({
            "id": seg_entry["index"], "start": item["start"], "end": item["end"],
            "text": seg_entry["text"], "emotion": seg_entry["emotion"],
            "pace": seg_entry["pace"], "whisper": seg_entry["whisper"],
        })

    captions_path = out_dir / "captions.json"
    _write_json(captions_path, {
        "title": plan.get("title"), "language": language or plan.get("language", "es"),
        "duration": round(total_seconds, 3), "source": "segment-timeline",
        "segments": captions_segments,
    })

    effective_voice = copy.deepcopy(plan.get("voice") or {})
    if preset_voice:
        effective_voice["preset_voice"] = preset_voice
    if ref_info:
        effective_voice["ref_audio"] = ref_info["path"]
        effective_voice["profile_id"] = None
        effective_voice["ref_text"] = ref_text
    if profile_id:
        effective_voice["profile_id"] = profile_id
    if seed is not None:
        effective_voice["seed"] = int(seed)
    if language:
        effective_voice["language"] = language

    report = {
        "title": plan.get("title"),
        "niche": plan.get("niche"),
        "niche_name": plan.get("niche_name"),
        "engine": engine,
        "engine_display": engine_display(engine),
        "language": language or plan.get("language", "es"),
        "voice": effective_voice,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "words": words,
        "segments_count": len(rendered),
        "duration_seconds": round(total_seconds, 3),
        "speech_seconds": round(speech_seconds, 3),
        "wpm": {**wpm_final, "initial_total": initial_wpm["total"], "fit_ratio": tempo_ratio, "fit_note": fit_note},
        "loudness": {
            "target_lufs": float(plan["loudness_lufs"]), "target_true_peak_db": float(plan["true_peak_db"]),
            "measured_lufs": after.get("input_i"), "measured_true_peak_db": after.get("input_tp"),
            "measured_lra": after.get("input_lra"), "before_lufs": loud["before"].get("input_i"),
            "pass": bool(loudness_pass),
        },
        "segments": seg_report,
        "warnings": list(plan.get("warnings") or []),
        "files": {
            "narration": str(final_path.resolve()),
            "captions": str(captions_path.resolve()),
            "raw": str(raw_path.resolve()),
            "report": str((out_dir / "report.json").resolve()),
            "segments_dir": str(seg_dir.resolve()),
        },
    }
    report_path = out_dir / "report.json"
    _write_json(report_path, report)
    return report
