"""Cliente HTTP para la API local de VoiceStudio (stdlib puro)."""
from __future__ import annotations

import json
import mimetypes
import os
import uuid
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

DEFAULT_BASE_URL = "http://127.0.0.1:3900"


class VoiceStudioError(Exception):
    pass


def default_base_url() -> str:
    return (os.environ.get("VOICESTUDIO_URL") or DEFAULT_BASE_URL).rstrip("/")


def encode_multipart(fields: dict, files: Optional[dict] = None) -> tuple[bytes, str]:
    boundary = "----voice-director-" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n".encode("utf-8"))
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for key, spec in (files or {}).items():
        if isinstance(spec, (str, Path)):
            spec = (Path(spec).name, Path(spec).read_bytes(), None)
        filename, content, ctype = spec
        if ctype is None:
            ctype = mimetypes.guess_type(str(filename))[0] or "application/octet-stream"
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
        )
        chunks.append(content if isinstance(content, (bytes, bytearray)) else bytes(content))
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _extract_error(body: bytes) -> str:
    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except Exception:  # noqa: BLE001
        return text[:500]
    if isinstance(payload, dict):
        detail = payload.get("detail", payload)
        if isinstance(detail, dict):
            msg = detail.get("message") or detail.get("error") or detail
            return str(msg)[:600]
        return str(detail)[:600]
    return text[:500]


class VoiceStudioClient:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 timeout: float = 30.0):
        self.base_url = (base_url or default_base_url()).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OMNIVOICE_API_KEY")
        self.timeout = timeout

    # ── transporte ──────────────────────────────────────────────────────────
    def _headers(self, extra: Optional[dict] = None) -> dict:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["xi-api-key"] = self.api_key
        if extra:
            headers.update(extra)
        return headers

    def _request(self, method: str, path: str, *, data: Optional[bytes] = None,
                 headers: Optional[dict] = None, timeout: Optional[float] = None,
                 raw: bool = False) -> Any:
        url = self.base_url + path if path.startswith("/") else path
        req = urllib.request.Request(url, data=data, headers=self._headers(headers), method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if raw:
                    return body, ctype, dict(resp.headers)
                if "json" in ctype or (not ctype and body[:1] in (b"{", b"[")):
                    return json.loads(body.decode("utf-8", errors="replace")) if body else None
                return body
        except urllib.error.HTTPError as exc:
            try:
                detail = _extract_error(exc.read())
            except Exception:  # noqa: BLE001
                detail = ""
            raise VoiceStudioError(f"VoiceStudio HTTP {exc.code} en {method} {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise VoiceStudioError(
                f"No se pudo conectar con VoiceStudio en {self.base_url} ({exc.reason}). "
                "¿Está corriendo el backend local? Probá `python -m voice_director doctor`."
            ) from exc
        except TimeoutError as exc:
            raise VoiceStudioError(f"Timeout hablando con VoiceStudio ({method} {path}).") from exc

    # ── API ─────────────────────────────────────────────────────────────────
    def get_json(self, path: str, timeout: Optional[float] = None) -> Any:
        return self._request("GET", path, timeout=timeout)

    def health(self) -> dict:
        for path in ("/health", "/.well-known/voicestudio-speech"):
            try:
                payload = self.get_json(path, timeout=4.0)
                if isinstance(payload, dict):
                    return {"ok": True, "path": path, "payload": payload}
                return {"ok": True, "path": path, "payload": {}}
            except VoiceStudioError:
                continue
        return {"ok": False}

    def capabilities(self) -> dict:
        try:
            payload = self.get_json("/.well-known/voicestudio-speech", timeout=6.0)
            return payload if isinstance(payload, dict) else {}
        except VoiceStudioError:
            return {}

    def list_tts_engines(self, timeout: float = 120.0) -> dict[str, dict]:
        # La primera consulta puede tardar: el backend sondea cada engine/sidecar.
        payload = self.get_json("/engines/tts", timeout=timeout)
        return normalize_engines_payload(payload)

    def list_profiles(self) -> list[dict]:
        try:
            payload = self.get_json("/profiles", timeout=8.0)
        except VoiceStudioError:
            return []
        if isinstance(payload, dict):
            for key in ("profiles", "items", "data"):
                if isinstance(payload.get(key), list):
                    return [p for p in payload[key] if isinstance(p, dict)]
            return []
        return [p for p in payload if isinstance(p, dict)] if isinstance(payload, list) else []

    def generate_wav(self, form: dict, files: Optional[dict] = None, timeout: float = 1800.0) -> bytes:
        body, ctype = encode_multipart(form, files)
        data, resp_type, _headers = self._request(
            "POST", "/generate", data=body,
            headers={"Content-Type": ctype, "Accept": "audio/wav, application/json"},
            timeout=timeout, raw=True,
        )
        if isinstance(data, (bytes, bytearray)):
            if not data:
                raise VoiceStudioError("VoiceStudio devolvió una respuesta vacía en /generate.")
            if "json" in resp_type or "text" in resp_type:
                raise VoiceStudioError(f"VoiceStudio devolvió {resp_type} en vez de audio: {_extract_error(bytes(data))}")
            if data[:4] != b"RIFF" and "wav" in resp_type:
                # Algunos engines devuelven otro contenedor; lo dejamos pasar y ffmpeg decide.
                pass
            return bytes(data)
        raise VoiceStudioError("Respuesta inesperada de VoiceStudio /generate.")


def normalize_engines_payload(payload: Any) -> dict[str, dict]:
    """Tolera listas o diccionarios; devuelve {id: {id, name, available, reason, raw}}."""
    items: list[Any] = []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        for key in ("engines", "items", "data", "tts", "backends"):
            value = payload.get(key)
            if isinstance(value, list):
                items = value
                break
            if isinstance(value, dict):
                items = [dict(v, id=k) if isinstance(v, dict) else {"id": k, "name": str(v)} for k, v in value.items()]
                break
        if not items and all(isinstance(v, dict) for v in payload.values()) and payload:
            items = [dict(v, id=k) for k, v in payload.items()]
    result: dict[str, dict] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        eid = str(entry.get("id") or entry.get("engine_id") or entry.get("key") or entry.get("name") or "").strip()
        if not eid:
            continue
        name = str(entry.get("display_name") or entry.get("label") or entry.get("name") or eid)
        available: Optional[bool] = None
        for key in ("available", "ready", "usable", "installed", "is_available", "ok"):
            if key in entry and isinstance(entry[key], bool):
                available = entry[key]
                break
        if available is None and isinstance(entry.get("availability"), dict):
            av = entry["availability"]
            for key in ("available", "ready", "usable", "ok"):
                if isinstance(av.get(key), bool):
                    available = av[key]
                    break
        if available is None and isinstance(entry.get("status"), str):
            available = entry["status"].strip().lower() in ("available", "ready", "ok", "installed", "usable")
        reason = entry.get("reason") or entry.get("message") or entry.get("detail") or entry.get("status") or ""
        if isinstance(reason, (dict, list)):
            reason = json.dumps(reason, ensure_ascii=False)[:300]
        result[eid] = {
            "id": eid, "name": name, "available": available,
            "reason": str(reason)[:400], "raw": entry,
        }
    return result


def engine_state(engines: dict[str, dict], engine_id: str) -> tuple[str, str]:
    """Devuelve ('available'|'unavailable'|'unknown', detalle)."""
    entry = engines.get(engine_id)
    if not entry:
        return "unknown", f"{engine_id} no figura en /engines/tts"
    if entry.get("available") is True:
        return "available", entry.get("reason") or ""
    if entry.get("available") is False:
        return "unavailable", entry.get("reason") or "no disponible"
    return "unknown", entry.get("reason") or "estado no informado"
