"""Check the Gemini setup after adding GEMINI_API_KEY to .env.

    python scripts/check_gemini.py

1. lists the models the key can use and confirms GEMINI_MODEL and GEMINI_JUDGE_MODEL are among them;
2. sends one tiny structured (JSON) request through the same client the app uses.
Never prints the key.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pdfsum.config import get_settings  # noqa: E402
from pdfsum.llm import GeminiClient, LLMError, LLMUsage  # noqa: E402

MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def main() -> int:
    settings = get_settings()
    if not settings.gemini_api_key:
        print("GEMINI_API_KEY is not set in .env: nothing to check.")
        return 1
    print(f"Generator model: {settings.gemini_model}")
    print(f"Judge model:     {settings.gemini_judge_model}")

    available: set[str] = set()
    page_token = None
    try:
        while True:
            response = requests.get(MODELS_URL, headers={"x-goog-api-key": settings.gemini_api_key},
                                    params={"pageSize": 1000, **({"pageToken": page_token} if page_token else {})},
                                    timeout=30)
            if response.status_code != 200:
                print(f"Listing models failed: HTTP {response.status_code} (is the key valid?)")
                return 1
            data = response.json()
            available |= {m["name"].removeprefix("models/") for m in data.get("models", [])
                          if "generateContent" in m.get("supportedGenerationMethods", [])}
            page_token = data.get("nextPageToken")
            if not page_token:
                break
    except requests.RequestException as exc:
        print(f"Could not reach the Gemini API: {exc.__class__.__name__}")
        return 1

    ok = True
    for label, model in (("generator", settings.gemini_model), ("judge", settings.gemini_judge_model)):
        if model in available:
            print(f"  ok    {label} model is available")
        else:
            ok = False
            close = sorted(m for m in available if "flash" in m or "pro" in m)[:12]
            print(f"  FAIL  {label} model '{model}' is not available to this key. Some that are: {', '.join(close)}")

    client = GeminiClient(settings.gemini_api_key, settings.gemini_model, timeout=60, cache_dir=None, max_retries=1)
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
    usage = LLMUsage()
    try:
        reply = client.generate("What is 2 + 3?", schema=schema, usage=usage)
        json_mode = "native JSON mode" if client._json_mode_supported else "prompted JSON (JSON mode was rejected)"
        print(f"  ok    structured reply {reply.data} via {json_mode}; "
              f"{usage.prompt_tokens} prompt + {usage.output_tokens} output tokens, {usage.seconds:.1f} s")
    except LLMError as exc:
        ok = False
        print(f"  FAIL  test request: {exc}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
