"""Carga de playbooks de nicho (reglas de dirección por tipo de guion)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

from .text_utils import normalize_for_match

PLAYBOOKS_DIR = Path(__file__).resolve().parent.parent / "playbooks"


class PlaybookError(Exception):
    pass


@lru_cache(maxsize=1)
def load_playbooks() -> Dict[str, dict]:
    if not PLAYBOOKS_DIR.is_dir():
        raise PlaybookError(f"No existe la carpeta de playbooks: {PLAYBOOKS_DIR}")
    books: Dict[str, dict] = {}
    for path in sorted(PLAYBOOKS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise PlaybookError(f"Playbook inválido {path.name}: {exc}") from exc
        pid = data.get("id") or path.stem
        data["id"] = pid
        books[pid] = data
    if not books:
        raise PlaybookError(f"No hay playbooks en {PLAYBOOKS_DIR}")
    return books


def resolve_niche(value: Optional[str]) -> Optional[str]:
    """Acepta id o alias ('miedo', 'terror', 'sabías que', etc.) y devuelve el id."""
    if not value:
        return None
    books = load_playbooks()
    needle = normalize_for_match(value.strip())
    if needle in books:
        return needle
    for pid, book in books.items():
        candidates = [pid, book.get("name", "")] + list(book.get("aliases", []))
        for cand in candidates:
            if normalize_for_match(str(cand)) == needle:
                return pid
    return None


def niche_ids() -> list[str]:
    return list(load_playbooks().keys())


def playbook_summary() -> list[dict]:
    """Resumen compacto para prompts de LLM."""
    out = []
    for pid, b in load_playbooks().items():
        out.append({
            "id": pid,
            "nombre": b.get("name"),
            "descripcion": b.get("description"),
            "target_wpm": b.get("target_wpm"),
            "default_pause_ms": b.get("default_pause_ms"),
            "hook_pause_ms": b.get("hook_pause_ms"),
            "min_pause_ms": b.get("min_pause_ms"),
            "max_pause_ms": b.get("max_pause_ms"),
            "reacciones_permitidas": b.get("allowed_reactions", []),
            "permite_susurro": bool(b.get("allows_whisper")),
            "guia": b.get("llm_guidance", []),
        })
    return out
