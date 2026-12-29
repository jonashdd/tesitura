"""Ensamblado y masterizado de audio con ffmpeg/ffprobe."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional


class AudioError(Exception):
    pass


def tool_available(name: str) -> bool:
    return shutil.which(name) is not None


def _run(cmd: list[str], timeout: float = 900.0) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise AudioError(f"No se encontró el ejecutable '{cmd[0]}'. Instalá ffmpeg y agregalo al PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioError(f"Timeout ejecutando {cmd[0]} ({timeout:.0f}s).") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise AudioError(f"{Path(cmd[0]).name} falló (exit {proc.returncode}): {tail}")
    return proc


def probe_duration(path: str | Path) -> float:
    proc = _run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(path),
    ], timeout=60)
    try:
        return float(proc.stdout.strip().splitlines()[0])
    except Exception as exc:  # noqa: BLE001
        raise AudioError(f"No se pudo leer la duración de {path}: {proc.stdout!r}") from exc


def normalize_wav(src: str | Path, dst: str | Path, sample_rate: int = 48000) -> None:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
        "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst),
    ], timeout=300)


def write_silence(dst: str | Path, ms: int, sample_rate: int = 48000) -> None:
    if ms <= 0:
        raise ValueError("write_silence requiere ms > 0")
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=mono",
        "-t", f"{ms / 1000.0:.3f}", "-c:a", "pcm_s16le", str(dst),
    ], timeout=120)


def _concat_line(path: Path) -> str:
    posix = path.resolve().as_posix().replace("'", "'\\''")
    return f"file '{posix}'"


def concat_wavs(paths: Iterable[Path], out: str | Path, workdir: str | Path) -> None:
    paths = list(paths)
    if not paths:
        raise AudioError("No hay archivos para concatenar.")
    list_file = Path(workdir) / "concat-list.txt"
    list_file.write_text("\n".join(_concat_line(p) for p in paths) + "\n", encoding="utf-8")
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-c:a", "pcm_s16le", str(out),
    ], timeout=600)


def assemble_segments(segment_paths: list[Path], pauses_ms: list[int], out_raw: str | Path,
                      workdir: str | Path, sample_rate: int = 48000) -> list[dict]:
    """Normaliza cada segmento, inserta silencios y concatena. Devuelve timeline por segmento."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pieces: list[Path] = []
    timeline: list[dict] = []
    cursor_ms = 0.0
    n = len(segment_paths)
    for i, src in enumerate(segment_paths):
        norm = workdir / f"seg_{i + 1:03d}_48k.wav"
        normalize_wav(src, norm, sample_rate)
        dur = probe_duration(norm)
        dur_ms = dur * 1000.0
        pieces.append(norm)
        timeline.append({
            "index": i + 1,
            "start": round(cursor_ms / 1000.0, 4),
            "end": round((cursor_ms + dur_ms) / 1000.0, 4),
            "duration": round(dur, 4),
        })
        cursor_ms += dur_ms
        pause = int(pauses_ms[i]) if i < len(pauses_ms) else 0
        if i < n - 1 and pause > 0:
            gap = workdir / f"gap_{i + 1:03d}_{pause}ms.wav"
            if not gap.exists():
                write_silence(gap, pause, sample_rate)
            pieces.append(gap)
            cursor_ms += pause
    concat_wavs(pieces, out_raw, workdir)
    return timeline


_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _parse_loudnorm_json(stderr: str) -> dict:
    matches = _JSON_BLOCK_RE.findall(stderr or "")
    if not matches:
        raise AudioError(f"No se pudo leer la medición de loudness de ffmpeg: {(stderr or '')[-400:]}")
    raw = json.loads(matches[-1])
    out: dict = {}
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        try:
            out[key] = float(raw.get(key))
        except (TypeError, ValueError):
            out[key] = None
    return out


def measure_loudness(path: str | Path, target_i: float = -14.4, target_tp: float = -1.0, lra: float = 7.0) -> dict:
    proc = _run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={lra}:print_format=json",
        "-f", "null", "-",
    ], timeout=300)
    return _parse_loudnorm_json(proc.stderr)


def master_loudness(src: str | Path, dst: str | Path, target_i: float, target_tp: float,
                    lra: float = 7.0) -> dict:
    """Normaliza loudness a target LUFS con true peak limit (2 pasadas loudnorm)."""
    first = measure_loudness(src, target_i, target_tp, lra)
    if first.get("input_i") is None or first["input_i"] <= -70:
        raise AudioError("El audio es silencioso o inválido para masterizar.")
    filt = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={lra}"
        f":measured_I={first['input_i']}:measured_TP={first['input_tp']}"
        f":measured_LRA={first['input_lra']}:measured_thresh={first['input_thresh']}"
        f":offset={first['target_offset']}:linear=true:print_format=json"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-nostats", "-i", str(src),
        "-af", filt, "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dst),
    ], timeout=600)
    after = measure_loudness(dst, target_i, target_tp, lra)
    return {"before": first, "after": after}


def apply_tempo(src: str | Path, dst: str | Path, ratio: float) -> None:
    if not (0.5 <= ratio <= 2.0):
        raise ValueError("atempo soporta ratios entre 0.5 y 2.0")
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
        "-filter:a", f"atempo={ratio:.5f}", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dst),
    ], timeout=300)
