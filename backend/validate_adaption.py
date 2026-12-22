"""Live validation script for Adaption AI API connectivity and key status."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adaption_client import (  # noqa: E402
    DEFAULT_ADAPTION_BASE_URL,
    DEFAULT_ADAPTION_MODEL,
    _load_dotenv_into_environ,
)


def main() -> None:
    _load_dotenv_into_environ()
    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    base_url = os.getenv("ADAPTION_BASE_URL", DEFAULT_ADAPTION_BASE_URL).strip().rstrip("/")
    model = os.getenv("ADAPTION_MODEL", DEFAULT_ADAPTION_MODEL).strip()

    if not api_key or api_key == "pt_live_your_key_here":
        print("ADAPTION_API_KEY: NOT SET (or placeholder)")
        print("Key Status: INVALID / UNAUTHORIZED (no live key in .env)")
        return

    masked = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "***"
    print(f"Endpoint: {base_url}")
    print(f"Model:    {model}")
    print(f"Key:      {masked}")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "FIRELINE-TWIN/1.0",
    }

    # 1. GET /models
    models_status = 0
    models_count = 0
    try:
        req = urllib.request.Request(f"{base_url}/models", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            models_status = resp.status
            data = json.loads(resp.read().decode("utf-8"))
            models_list = data.get("data") if isinstance(data, dict) else data
            if isinstance(models_list, list):
                models_count = len(models_list)
    except urllib.error.HTTPError as exc:
        models_status = exc.code
    except Exception as exc:
        print(f"GET /models error: {exc}")

    print(f"GET /models HTTP Status: {models_status}")
    print(f"Available Models Count:  {models_count}")

    # 2. POST /chat/completions
    chat_status = 0
    chat_ok = False
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Respond in one short sentence."},
            {"role": "user", "content": "Confirm Fireline Twin telemetry link is online."},
        ],
        "max_tokens": 250,
        "temperature": 0.1,
    }
    try:
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            chat_status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            msg = choices[0].get("message") or {} if choices else {}
            chat_ok = bool(msg.get("content") or msg.get("reasoning_content"))
    except urllib.error.HTTPError as exc:
        chat_status = exc.code
    except Exception as exc:
        print(f"POST /chat/completions error: {exc}")

    print(f"POST /chat/completions HTTP Status: {chat_status}")
    if chat_status == 200 and chat_ok:
        print("Key Status: VALID (LIVE)")
    else:
        print("Key Status: INVALID / UNAUTHORIZED")


if __name__ == "__main__":
    main()
