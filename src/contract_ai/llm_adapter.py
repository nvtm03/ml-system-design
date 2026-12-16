"""Optional resilient LLM adapter (Google AI Studio / Router) with exponential retries."""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TRANSIENT_HTTP_CODES = (429, 500, 502, 503, 504)


class LLMUnavailableError(RuntimeError):
    """Raised when cloud LLM credentials are absent or all retries failed."""


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from .env without overriding already-set environment variables."""
    target = env_path or Path(".env")
    loaded: dict[str, str] = {}
    if not target.exists():
        return loaded
    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def is_llm_configured() -> bool:
    """Return True if GEMINI_API_KEY is present in environment or .env."""
    load_dotenv()
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def call_gemini_json(
    prompt: str,
    model: str | None = None,
    timeout_s: float = 30.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Call Google Gemini REST API v1beta with exponential backoff and JSON parsing."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LLMUnavailableError("GEMINI_API_KEY не настроен; используется локальный контур.")

    target_model = model or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    data = json.dumps(payload).encode("utf-8")
    ctx = ssl.create_default_context()

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(raw_text)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in TRANSIENT_HTTP_CODES and attempt < max_retries:
                time.sleep(2**attempt)
                continue
            raise LLMUnavailableError(f"Ошибка Gemini API HTTP {exc.code}") from exc
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2**attempt)
                continue
            raise LLMUnavailableError(f"Ошибка вызова Gemini API: {exc}") from exc

    raise LLMUnavailableError(f"Превышены попытки вызова LLM: {last_err}")
