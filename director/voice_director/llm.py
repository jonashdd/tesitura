"""Cliente mínimo OpenAI-compatible (LM Studio local u OpenAI) en stdlib."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234/v1"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1"


class LLMError(Exception):
    pass


@dataclass
class LLMConfig:
    base_url: str
    api_key: Optional[str]
    model: str
    timeout: float = 300.0
    source: str = "env"
    probed: bool = False
    reasoning_effort: Optional[str] = None


def _env(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


def _headers(cfg_or_key, has_json: bool = True) -> dict:
    headers = {"Accept": "application/json"}
    if has_json:
        headers["Content-Type"] = "application/json"
    if isinstance(cfg_or_key, LLMConfig):
        key = cfg_or_key.api_key
    else:
        key = cfg_or_key
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def discover_models(base_url: str, api_key: Optional[str], timeout: float = 3.0) -> list[str]:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers=_headers(api_key, has_json=False), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return []
    items = payload.get("data") if isinstance(payload, dict) else payload
    models: list[str] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                mid = item.get("id") or item.get("model") or item.get("name")
            else:
                mid = str(item)
            if mid:
                models.append(str(mid))
    return models


def _pick_model(models: list[str]) -> Optional[str]:
    usable = [m for m in models if not any(x in m.lower() for x in ("embed", "whisper", "tts", "rerank", "dall-e", "moderation"))]
    pool = usable or models
    return pool[0] if pool else None


def resolve_config(probe_lmstudio: bool = True) -> Optional[LLMConfig]:
    """Resuelve configuración LLM desde entorno (o LM Studio local si está disponible)."""
    if (os.environ.get("VOICE_DIRECTOR_LLM") or "").strip().lower() in ("off", "0", "false", "none", "heuristic"):
        return None
    explicit_base = _env("VOICE_DIRECTOR_LLM_BASE_URL", "OPENAI_BASE_URL")
    key = _env("VOICE_DIRECTOR_LLM_API_KEY", "OPENAI_API_KEY")
    model = _env("VOICE_DIRECTOR_LLM_MODEL", "OPENAI_MODEL")
    timeout_raw = _env("VOICE_DIRECTOR_LLM_TIMEOUT")
    try:
        timeout = float(timeout_raw) if timeout_raw else 300.0
    except ValueError:
        timeout = 300.0
    effort_env = _env("VOICE_DIRECTOR_LLM_REASONING_EFFORT")

    if explicit_base:
        base = explicit_base.rstrip("/")
        source = "env"
    elif key:
        base = DEFAULT_OPENAI_URL
        source = "openai-env"
    else:
        if not probe_lmstudio:
            return None
        models = discover_models(DEFAULT_LMSTUDIO_URL, None, timeout=1.5)
        picked = _pick_model(models)
        if not picked:
            return None
        return LLMConfig(
            base_url=DEFAULT_LMSTUDIO_URL, api_key=None, model=model or picked,
            timeout=timeout, source="lmstudio", probed=True,
            reasoning_effort=effort_env or "none",
        )

    if not model:
        models = discover_models(base, key, timeout=5.0)
        model = _pick_model(models)
        if not model:
            raise LLMError(
                f"No se pudo autodetectar un modelo en {base}. "
                "Definí VOICE_DIRECTOR_LLM_MODEL (y VOICE_DIRECTOR_LLM_BASE_URL/VOICE_DIRECTOR_LLM_API_KEY si aplica)."
            )
    return LLMConfig(base_url=base, api_key=key, model=model, timeout=timeout, source=source,
                     reasoning_effort=effort_env)


def parse_json_object(text: str) -> dict:
    """Extrae el primer objeto JSON de una respuesta de modelo (tolera fences)."""
    if not isinstance(text, str) or not text.strip():
        raise LLMError("El modelo devolvió una respuesta vacía.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = cleaned.find("{", idx)
        if start < 0:
            break
        try:
            value, _ = decoder.raw_decode(cleaned[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        idx = start + 1
    raise LLMError(f"La respuesta del modelo no contiene un objeto JSON válido: {text[:300]!r}")


def chat_completion(
    messages: list[dict],
    cfg: LLMConfig,
    *,
    temperature: float = 0.2,
    json_mode: Optional[bool] = None,
) -> str:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    if json_mode is None:
        json_mode = (_env("VOICE_DIRECTOR_LLM_JSON_MODE") or "").strip().lower() in ("1", "true", "yes", "on")
    body: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if cfg.reasoning_effort:
        body["reasoning_effort"] = cfg.reasoning_effort
    max_tokens = _env("VOICE_DIRECTOR_LLM_MAX_TOKENS")
    if max_tokens:
        try:
            body["max_tokens"] = int(max_tokens)
        except ValueError:
            pass
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    def _post(payload: dict) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers=_headers(cfg), method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:600]
            except Exception:  # noqa: BLE001
                pass
            raise LLMHTTPError(exc.code, detail) from exc
        except urllib.error.URLError as exc:
            raise LLMError(
                f"No se pudo conectar con el LLM en {cfg.base_url}: {exc.reason}. "
                "Revisá VOICE_DIRECTOR_LLM_BASE_URL o usá --director heuristic."
            ) from exc
        except TimeoutError as exc:
            raise LLMError(
                f"El LLM no respondió en {cfg.timeout:.0f}s ({cfg.base_url}, modelo {cfg.model}). "
                "Probá un modelo más liviano, subí VOICE_DIRECTOR_LLM_TIMEOUT o usá --director heuristic."
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"Respuesta no-JSON del LLM: {exc}") from exc

    try:
        payload = _post(body)
    except LLMHTTPError as exc:
        detail_low = exc.detail.lower()
        retry = False
        # Algunos servidores locales no aceptan response_format o reasoning_effort; reintentar sin eso.
        if exc.status == 400 and json_mode and "response_format" in detail_low:
            body.pop("response_format", None)
            retry = True
        if exc.status == 400 and "reasoning_effort" in detail_low and "reasoning_effort" in body:
            body.pop("reasoning_effort", None)
            retry = True
        if retry:
            try:
                payload = _post(body)
            except LLMHTTPError as exc2:
                raise LLMError(f"Error del LLM (HTTP {exc2.status}): {exc2.detail}") from exc2
        elif exc.status in (401, 403):
            raise LLMError(f"El LLM rechazó las credenciales (HTTP {exc.status}): {exc.detail}") from exc
        else:
            raise LLMError(f"Error del LLM (HTTP {exc.status}): {exc.detail}") from exc

    try:
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if not content:
            reasoning = message.get("reasoning_content") or choice.get("text")
            if reasoning:
                raise LLMError("El modelo devolvió solo razonamiento sin contenido JSON final. Probá otro modelo o --director heuristic.")
            raise LLMError("El LLM devolvió una respuesta sin contenido.")
        return str(content)
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Respuesta inesperada del LLM: {str(payload)[:300]}") from exc


class LLMHTTPError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail
