"""Genera un clip de referencia por voice design (VoxCPM2) usando VoiceStudio local.

Ejemplo:
  python scripts/make_reference.py --out refs/terror.wav \
    --description "deep low male voice, Latin American Spanish, slow suspenseful storytelling, hushed and mysterious" \
    --text "Todo empezó una noche de invierno..."
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voice_director.voicestudio import VoiceStudioClient, VoiceStudioError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice design de referencia con VoxCPM2 (VoiceStudio local).")
    parser.add_argument("--out", required=True, help="WAV de salida (ej: refs/terror.wav)")
    parser.add_argument("--description", help="Descripción de la voz/entrega en inglés (estilo VoxCPM2).")
    parser.add_argument("--description-file", help="Archivo UTF-8 con la descripción (alternativa a --description).")
    parser.add_argument("--text", help="Texto que dirá el clip de referencia.")
    parser.add_argument("--text-file", help="Archivo UTF-8 con el texto (alternativa a --text; recomendado para acentos).")
    parser.add_argument("--language", default="es")
    parser.add_argument("--engine", default="voxcpm2")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args()
    description = args.description
    if args.description_file:
        description = Path(args.description_file).read_text(encoding="utf-8").strip()
    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    if not description or not text:
        parser.error("Faltan --description/--description-file o --text/--text-file.")
    client = VoiceStudioClient()
    form = {
        "text": text,
        "engine": args.engine,
        "language": args.language,
        "instruct": description,
    }
    try:
        data = client.generate_wav(form, timeout=args.timeout)
    except VoiceStudioError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"OK: {out} ({len(data) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
