"""Utilidades de texto: separar guion, contar palabras, normalizar acentos."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

_ABBREVIATIONS = {
    "sr", "sra", "srta", "dr", "dra", "lic", "etc", "vs", "ee", "uu", "num",
    "nro", "pag", "ej", "aprox", "min", "seg", "hrs", "km", "kg", "cm", "mm",
    "mr", "mrs", "ms", "prof", "ing", "ud", "uds", "av", "avda", "gral", "cta",
}

_WORD_RE = re.compile(
    r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+(?:['’\-][A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)*"
    r"|\d+(?:[.,]\d+)*%?"
)
_SENTENCE_PUNCT = ".!?…"
_CLOSERS = "\"»”’')]}"


def strip_accents(text: str) -> str:
    """Quita acentos/diacríticos preservando el resto de los caracteres."""
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def normalize_for_match(text: str) -> str:
    return strip_accents(text).lower()


def normalize_ws(text: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def clean_text(text: str) -> str:
    """Normaliza espacios por línea conservando saltos de párrafo simples."""
    lines = [normalize_ws(line) for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    paragraphs = [ln for ln in lines if ln]
    return "\n\n".join(paragraphs)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _is_boundary(text: str, punct_end: int, punct: str, next_pos: int) -> bool:
    """Decide si la puntuación que termina en ``punct_end`` cierra una oración."""
    # Buscar la palabra anterior para detectar abreviaturas o iniciales.
    before = text[:punct_end - len(punct)]
    word_match = re.search(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)$", before)
    prev_word = word_match.group(1) if word_match else ""
    if punct == ".":
        if prev_word.lower() in _ABBREVIATIONS or len(prev_word) == 1:
            return False
        # Decimales / miles ya no llegan acá (no hay espacio después), pero por las dudas.
        if punct_end >= 2 and punct_end < len(text) and text[punct_end - 2].isdigit() and text[punct_end].isdigit():
            return False
    # Después de la puntuación puede venir espacio y luego mayúscula, signo de apertura o cita.
    rest = text[next_pos:].lstrip()
    if not rest:
        return True
    nxt = rest[0]
    if nxt in "¿¡\"“«'‘—-[(":
        return True
    if nxt.isupper() or nxt.isdigit():
        return True
    if punct == "…":
        return False
    # Minúscula después de punto: probable abreviatura o continuación; no cortar.
    return False


def _split_long(piece: str, max_chars: int = 240) -> list[str]:
    """Parte una oración larguísima por comas/puntos y coma para que el motor respire."""
    piece = piece.strip()
    if len(piece) <= max_chars:
        return [piece] if piece else []
    out: list[str] = []
    remaining = piece
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "), window.rfind(" — "))
        if cut < max_chars * 0.4:
            cut = window.rfind(" ")
        if cut <= 0:
            break
        head = remaining[:cut].strip()
        if head:
            out.append(head)
        remaining = remaining[cut + 1 :].lstrip() if remaining[cut : cut + 1] in ",;: " else remaining[cut:].lstrip()
    if remaining.strip():
        out.append(remaining.strip())
    return out


def split_paragraph_sentences(paragraph: str) -> list[str]:
    """Divide un párrafo en oraciones conservando su puntuación original."""
    text = normalize_ws(paragraph)
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _SENTENCE_PUNCT:
            j = i
            while j < n and text[j] in _SENTENCE_PUNCT:
                j += 1
            # Incluir comillas/paréntesis de cierre pegados.
            k = j
            while k < n and text[k] in _CLOSERS:
                k += 1
            # Solo es candidato si lo que sigue es espacio o fin.
            if k == n or text[k].isspace():
                # Evitar cortar dentro de una URL o código raro: siguiente token con minúscula no corta.
                if k == n or _is_boundary(text, j, text[i:j], k):
                    piece = text[start:k].strip()
                    if piece:
                        sentences.append(piece)
                    # Saltar espacios
                    m = k
                    while m < n and text[m].isspace():
                        m += 1
                    start = m
                    i = m
                    continue
            i = j
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def split_script(text: str, max_chars: int = 240) -> list[str]:
    """Convierte un guion en segmentos (oraciones/párrafos) para dirigir por línea."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    segments: list[str] = []
    for paragraph in cleaned.split("\n\n"):
        pieces = split_paragraph_sentences(paragraph)
        if not pieces:
            continue
        # Unir piezas que quedaron sin puntuación final con la siguiente (raro, p.ej. cortes por comillas).
        merged: list[str] = []
        for idx, piece in enumerate(pieces):
            if merged and not merged[-1].rstrip()[-1:] in _SENTENCE_PUNCT + "\"»”’')]}":
                merged[-1] = merged[-1] + " " + piece
            else:
                merged.append(piece)
        for piece in merged:
            segments.extend(_split_long(piece, max_chars))
    # Sacar segmentos que sean solo puntuación / vacíos.
    return [seg for seg in segments if count_words(seg) > 0]


def find_word_occurrences(text: str, word: str) -> list[tuple[int, int]]:
    """Devuelve spans (inicio, fin) de ``word`` como palabra completa, sin distinguir mayúsculas."""
    word = word.strip()
    if not word:
        return []
    pattern = re.compile(rf"(?<![\wÁÉÍÓÚÜÑáéíóúüñ]){re.escape(word)}(?![\wÁÉÍÓÚÜÑáéíóúüñ])", re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def wrap_words(text: str, words: Iterable[str], open_tag: str = "[emphasis]", close_tag: str = "[/emphasis]") -> str:
    """Envuelve la primera aparición de cada palabra con tags, sin pisar spans ya marcados."""
    spans: list[tuple[int, int]] = []
    for word in words:
        for start, end in find_word_occurrences(text, word):
            if any(not (end <= s or start >= e) for s, e in spans):
                continue
            spans.append((start, end))
            break
    if not spans:
        return text
    spans.sort()
    out: list[str] = []
    cursor = 0
    for start, end in spans:
        out.append(text[cursor:start])
        out.append(open_tag)
        out.append(text[start:end])
        out.append(close_tag)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def filter_emphasis(text: str, words: Iterable[str], limit: int = 3) -> list[str]:
    """Deja solo palabras que existen en el texto (palabra completa) y sin duplicados."""
    result: list[str] = []
    seen: set[str] = set()
    for raw in words:
        if not isinstance(raw, str):
            continue
        word = raw.strip().strip(".,;:!?¡¿\"'“”«»()[]…")
        if not word or len(word) > 40:
            continue
        key = word.lower()
        if key in seen:
            continue
        if find_word_occurrences(text, word):
            seen.add(key)
            result.append(word)
            if len(result) >= limit:
                break
    return result


def slugify(text: str) -> str:
    base = normalize_for_match(text)
    base = re.sub(r"[^a-z0-9]+", "-", base).strip("-")
    return base[:48] or "voz"
