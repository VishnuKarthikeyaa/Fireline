"""Lightweight Adaption AI HTTP client with strict automatic offline fallback."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_ADAPTION_BASE_URL = "https://api.prod.adaptionlabs.ai/api/v1"
DEFAULT_ADAPTION_MODEL = "qwen3.5-397b"


def _load_dotenv_into_environ() -> None:
    """Populate os.environ from root .env if variables are not already set."""
    root = Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


def generate_tactical_response(
    system_prompt: str,
    user_context: str,
    timeout: float = 6.0,
) -> str | None:
    """Query Adaption AI chat completions API; return None on missing key, timeout, or network error."""
    _load_dotenv_into_environ()
    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not api_key:
        return None

    base_url = os.getenv("ADAPTION_BASE_URL", DEFAULT_ADAPTION_BASE_URL).strip().rstrip("/")
    model = os.getenv("ADAPTION_MODEL", DEFAULT_ADAPTION_MODEL).strip()
    endpoint = f"{base_url}/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_context},
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "FIRELINE-TWIN/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        return None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.debug("Adaption AI unavailable (%s); falling back to offline engine.", exc)
        return None
