"""CLI de voice-director."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .audio import AudioError, tool_available
from .compiler import compile_plan, summarize_plan_warnings
from .director import create_voice_script
from .engines import ENGINE_IDS, ENGINE_CAPABILITIES, api_engine_id, engine_display
from .llm import LLMError, discover_models, resolve_config
from .playbooks import PlaybookError, load_playbooks
from .renderer import render_plan
from .text_utils import slugify
from .voicestudio import VoiceStudioClient, VoiceStudioError, engine_state


def _reconfigure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _print_warnings(warnings: list[dict]) -> None:
    if not warnings:
        return
    lines = summarize_plan_warnings({"warnings": warnings})
    if lines:
        print("Avisos:")
        for line in lines:
            print(f"  - {line}")


def _print_script_summary(script: dict, path: Path) -> None:
    d = script.get("director") or {}
    print(f"Título: {script['title']}")
    print(f"Nicho: {script['niche']} ({script.get('niche_name', '')}) | confianza {script['niche_confidence']:.2f} | "
          f"director: {d.get('provider')}{'/' + d.get('model') if d.get('model') else ''} | usado LLM: {d.get('used_llm')}")
    if script.get("niche_reason"):
        print(f"Motivo: {script['niche_reason']}")
    if script.get("narrative_arc"):
        print(f"Arco: {script['narrative_arc']}")
    if script.get("delivery_brief"):
        print(f"Brief: {script['delivery_brief']}")
    src = script.get("source") or {}
    target = script.get("target_wpm") or []
    print(f"Segmentos: {src.get('segment_count')} | palabras: {src.get('word_count')} | "
          f"WPM objetivo: {target[0]}-{target[1]} | LUFS: {script.get('loudness_lufs')} | "
          f"engine: {script.get('engine')} ({engine_display(script.get('engine', ''))})")
    print(f"VoiceScript: {path}")
    _print_warnings(script.get("warnings") or [])


def _print_plan_summary(plan: dict, path: Path, preview: bool = True) -> None:
    calls = plan["calls"]
    print(f"RenderPlan: {path}")
    print(f"Engine: {plan['engine']} ({plan['engine_display']}) | segmentos: {len(calls)} | "
          f"WPM objetivo: {plan['target_wpm'][0]}-{plan['target_wpm'][1]} | LUFS objetivo: {plan['loudness_lufs']}")
    if preview:
        print("Llamadas compiladas:")
        for call in calls:
            meta = call["meta"]
            flags = []
            if meta.get("whisper"):
                flags.append("susurro")
            if meta.get("pace") in ("slow", "fast"):
                flags.append(meta["pace"])
            for reaction in meta.get("reactions") or []:
                flags.append(reaction.get("type", "?"))
            flag_text = f" [{', '.join(flags)}]" if flags else ""
            text = call["compiled_text"]
            if len(text) > 110:
                text = text[:107] + "..."
            print(f"  {call['index']:02d}. {meta.get('emotion')}({meta.get('intensity')}){flag_text} "
                  f"pausa {call['pause_after_ms']}ms :: {text}")
    _print_warnings(plan.get("warnings") or [])


def _print_report(report: dict) -> None:
    wpm = report["wpm"]
    loud = report["loudness"]
    print(f"Listo: {report['files']['narration']}")
    print(f"Engine: {report['engine']} ({report['engine_display']}) | nicho: {report.get('niche')} | "
          f"duración: {report['duration_seconds']:.1f}s | palabras: {report['words']}")
    print(f"WPM total: {wpm['total']} (habla: {wpm['speech']}) | objetivo {wpm['target'][0]}-{wpm['target'][1]} | "
          f"en rango: {'SÍ' if wpm['in_range'] else 'NO'}")
    if wpm.get("fit_note"):
        print(f"Ajuste WPM: {wpm['fit_note']}")
    print(f"Loudness: {loud['measured_lufs']} LUFS | True Peak: {loud['measured_true_peak_db']} dBTP | "
          f"objetivo {loud['target_lufs']} LUFS / {loud['target_true_peak_db']} dBTP | "
          f"ok: {'SÍ' if loud['pass'] else 'NO'}")
    print(f"Timeline: {report['files']['captions']} | reporte: {report['files']['report']}")
    _print_warnings(report.get("warnings") or [])


# ─────────────────────────── comandos ───────────────────────────

def cmd_doctor(args) -> int:
    print(f"voice-director {__version__}")
    print(f"Python: {sys.version.split()[0]}")
    ffmpeg_ok = tool_available("ffmpeg")
    ffprobe_ok = tool_available("ffprobe")
    print(f"ffmpeg: {'OK' if ffmpeg_ok else 'FALTA'} | ffprobe: {'OK' if ffprobe_ok else 'FALTA'}")
    client = VoiceStudioClient()
    print(f"VoiceStudio: {client.base_url}")
    health = client.health()
    if health.get("ok"):
        print(f"  backend: OK ({health.get('path')})")
        try:
            engines = client.list_tts_engines()
        except VoiceStudioError as exc:
            engines = {}
            print(f"  no se pudo leer /engines/tts: {exc}")
        if engines:
            for eid in ENGINE_IDS:
                state, detail = engine_state(engines, api_engine_id(eid))
                mark = {"available": "OK", "unavailable": "NO DISPONIBLE", "unknown": "DESCONOCIDO"}[state]
                extra = f" -- {detail[:120]}" if detail and state != "available" else ""
                print(f"  {eid:<11} {mark}{extra}")
                cap = ENGINE_CAPABILITIES[eid]
                print(f"              {cap['display_name']} | emoción: {cap['emotion']} | VRAM ~{cap['min_vram_gb']} GB | {cap['notes']}")
        else:
            print("  /engines/tts no devolvió engines.")
        profiles = client.list_profiles()
        print(f"  voces guardadas (perfiles): {len(profiles)}")
        for prof in profiles[:6]:
            pid = prof.get("id") or prof.get("profile_id") or prof.get("name")
            print(f"    - {pid}: {prof.get('name', '?')}")
    else:
        print("  backend: NO RESPONDE (iniciá VoiceStudio; el pipeline igual puede compilar en seco)")
    caps = client.capabilities()
    print(f"  capabilities doc: {'OK' if caps else 'no disponible'}")
    try:
        cfg = resolve_config(probe_lmstudio=True)
    except LLMError as exc:
        cfg = None
        print(f"LLM: config inválida -- {exc}")
    if cfg:
        models = discover_models(cfg.base_url, cfg.api_key, timeout=3.0)
        print(f"LLM: {cfg.source} | modelo: {cfg.model} | {cfg.base_url} | modelos visibles: {len(models)}")
    else:
        print("LLM: no configurado (se usará el director heurístico offline)")
    return 0 if ffmpeg_ok and ffprobe_ok else 1


def cmd_niches(args) -> int:
    for pid, book in load_playbooks().items():
        wpm = book.get("target_wpm", [0, 0])
        print(f"- {pid}: {book.get('name')} | WPM {wpm[0]}-{wpm[1]} | LUFS {book.get('loudness_lufs')} | "
              f"engine {book.get('default_engine')} | reacciones {', '.join(book.get('allowed_reactions', []))} | "
              f"susurro {'sí' if book.get('allows_whisper') else 'no'}")
        print(f"    {book.get('description')}")
    return 0


def _build_script_from_args(args) -> tuple[dict, Path, Path]:
    script_path = Path(args.script)
    text = script_path.read_text(encoding="utf-8")
    ico = Path(args.out) if args.out else Path("out") / slugify(args.title or script_path.stem)
    context = {}
    if getattr(args, "platform", None):
        context["platform"] = args.platform
    if getattr(args, "series", None):
        context["series"] = args.series
    if getattr(args, "audience", None):
        context["audience"] = args.audience
    voice = {}
    if getattr(args, "profile_id", None):
        voice["profile_id"] = args.profile_id
    if getattr(args, "ref_audio", None):
        voice["ref_audio"] = str(Path(args.ref_audio).expanduser().resolve())
    if getattr(args, "ref_text", None):
        voice["ref_text"] = args.ref_text
    if getattr(args, "seed", None) is not None:
        voice["seed"] = args.seed
    if getattr(args, "preset_voice", None):
        voice["preset_voice"] = args.preset_voice
    script = create_voice_script(
        text,
        title=args.title,
        niche=args.niche,
        director=args.director,
        engine=args.engine,
        language=args.language,
        context=context,
        voice=voice,
    )
    script_file = ico / "voice_script.json"
    _write_json(script_file, script)
    return script, script_file, ico


def cmd_direct(args) -> int:
    script, script_file, _ico = _build_script_from_args(args)
    if args.json:
        print(json.dumps(script, ensure_ascii=False, indent=2))
    else:
        _print_script_summary(script, script_file)
    return 0


def cmd_compile(args) -> int:
    script_path = Path(args.script)
    script = _load_json(script_path)
    plan = compile_plan(script, engine=args.engine)
    out = Path(args.out) if args.out else script_path.parent / "render_plan.json"
    _write_json(out, plan)
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        _print_plan_summary(plan, out, preview=not args.quiet)
    return 0


def cmd_render(args) -> int:
    plan_path = Path(args.plan)
    plan = _load_json(plan_path)
    out = Path(args.out) if args.out else plan_path.parent / "audio"
    report = render_plan(
        plan, out,
        profile_id=args.profile_id, ref_audio=args.ref_audio, ref_text=args.ref_text,
        seed=args.seed, preset_voice=args.preset_voice, language=args.language,
        force=args.force, fit_wpm=args.fit_wpm,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0


def cmd_run(args) -> int:
    script, script_file, ico = _build_script_from_args(args)
    plan = compile_plan(script, engine=args.engine)
    plan_file = ico / "render_plan.json"
    _write_json(plan_file, plan)
    if not args.json:
        _print_script_summary(script, script_file)
        _print_plan_summary(plan, plan_file, preview=False)
    if args.skip_render:
        if args.json:
            print(json.dumps({"script": str(script_file), "plan": str(plan_file)}, ensure_ascii=False, indent=2))
        else:
            print("Render omitido (--skip-render).")
        return 0
    audio_dir = ico / "audio"
    report = render_plan(
        plan, audio_dir,
        profile_id=args.profile_id, ref_audio=args.ref_audio, ref_text=args.ref_text,
        seed=args.seed, preset_voice=args.preset_voice, language=args.language,
        force=args.force, fit_wpm=args.fit_wpm,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0


def _add_script_args(p: argparse.ArgumentParser, *, include_voice: bool) -> None:
    p.add_argument("script", help="Archivo de texto con el guion.")
    p.add_argument("--out", help="Carpeta de salida (default: out/<slug>).")
    p.add_argument("--title", help="Título del video (contexto para el Director).")
    p.add_argument("--niche", default="auto", help="Nicho: auto|terror|animado|curiosidad|dilema|historia_real (o alias).")
    p.add_argument("--director", default="auto", choices=["auto", "llm", "heuristic"],
                   help="auto: LLM si hay proveedor, si no heurística; llm: exige LLM; heuristic: offline.")
    p.add_argument("--engine", help="Engine: omnivoice|voxcpm2|cosyvoice3|indextts2 (default: el del playbook).")
    p.add_argument("--language", default="es", help="Código de idioma (default: es).")
    p.add_argument("--platform", default="TikTok / Facebook Shorts", help="Contexto: plataforma.")
    p.add_argument("--series", help="Contexto: serie o canal.")
    p.add_argument("--audience", help="Contexto: público objetivo.")
    p.add_argument("--json", action="store_true", help="Imprimir JSON por stdout.")
    if include_voice:
        p.add_argument("--profile-id", help="Voz guardada en VoiceStudio (profile_id).")
        p.add_argument("--ref-audio", help="WAV/MP3 de referencia (8-15 s) para clonar en la llamada.")
        p.add_argument("--ref-text", help="Transcripción del audio de referencia (opcional).")
        p.add_argument("--seed", type=int, help="Seed fija para reproducibilidad.")
        p.add_argument("--preset-voice", help="Voz preset del engine (si aplica).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-director",
        description="Dirección de voz por nicho para Shorts + VoiceStudio local (TikTok/Facebook).",
    )
    parser.add_argument("--version", action="version", version=f"voice-director {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Chequea ffmpeg, VoiceStudio, engines y LLM.")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("niches", help="Lista playbooks de nicho.")
    p.set_defaults(func=cmd_niches)

    p = sub.add_parser("direct", help="Guion -> VoiceScript (nicho + dirección por segmento).")
    _add_script_args(p, include_voice=True)
    p.set_defaults(func=cmd_direct)

    p = sub.add_parser("compile", help="VoiceScript -> RenderPlan para un engine.")
    p.add_argument("script", help="voice_script.json")
    p.add_argument("--engine", help="Engine destino (override).")
    p.add_argument("--out", help="Salida (default: render_plan.json junto al script).")
    p.add_argument("--quiet", action="store_true", help="No mostrar preview de llamadas.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("render", help="RenderPlan -> audio masterizado + reporte + timeline.")
    p.add_argument("plan", help="render_plan.json")
    p.add_argument("--out", help="Carpeta de audio (default: audio junto al plan).")
    p.add_argument("--profile-id")
    p.add_argument("--ref-audio")
    p.add_argument("--ref-text")
    p.add_argument("--seed", type=int)
    p.add_argument("--preset-voice")
    p.add_argument("--language")
    p.add_argument("--force", action="store_true", help="Ignorar caché de segmentos.")
    p.add_argument("--fit-wpm", action="store_true", help="Ajuste suave de tempo (0.90-1.12) si el WPM queda fuera de rango.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("run", help="Todo: direct + compile + render.")
    _add_script_args(p, include_voice=True)
    p.add_argument("--skip-render", action="store_true", help="Solo generar voice_script.json y render_plan.json.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--fit-wpm", action="store_true")
    p.set_defaults(func=cmd_run)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    _reconfigure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (VoiceStudioError, AudioError, LLMError, PlaybookError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Cancelado.", file=sys.stderr)
        return 130
