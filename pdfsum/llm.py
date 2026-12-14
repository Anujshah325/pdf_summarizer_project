"""Gemini REST client with retries, token accounting, JSON validation and a disk cache.

Design notes
- Uses the documented generateContent endpoint and the x-goog-api-key header.
- JSON replies are requested with generationConfig.responseMimeType. The expected
  shape is also written into the prompt and every reply is validated locally, so
  the code does not depend on server-side schema enforcement. If the API rejects
  the JSON-mode field (HTTP 400), the call is retried once without it.
- Sampling parameters are not sent: Gemini 3.6+ models ignore them.
- Replies are cached on disk by a hash of (model, prompt, schema). Re-running an
  eval then costs nothing and gives identical results.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests

from .config import get_settings
from .errors import PDFSummarizerError

log = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
EMBED_BATCH = 100  # texts per batchEmbedContents request
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(PDFSummarizerError):
    """An LLM call failed; the message is safe to show a user."""

    code = "llm"


class LLMNotConfigured(LLMError):
    pass


@dataclass
class LLMUsage:
    """Accumulates cost-relevant numbers across the calls of one pipeline run."""

    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    seconds: float = 0.0
    models: list[str] = field(default_factory=list)

    def add(self, reply: "LLMReply") -> None:
        if reply.cached:
            self.cached_calls += 1
            return
        self.calls += 1
        self.prompt_tokens += reply.prompt_tokens
        self.output_tokens += reply.output_tokens
        self.seconds += reply.seconds
        if reply.model not in self.models:
            self.models.append(reply.model)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["seconds"] = round(self.seconds, 2)
        return data


@dataclass
class LLMReply:
    text: str
    data: Any
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    cached: bool = False


def validate(data: Any, schema: dict, path: str = "$") -> None:
    """Check data against the small JSON-Schema subset used in this project."""
    expected = schema.get("type")
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
    }
    if expected and not checks[expected](data):
        raise ValueError(f"{path}: expected {expected}, got {type(data).__name__}")
    if expected == "object":
        for key in schema.get("required", []):
            if key not in data:
                raise ValueError(f"{path}: missing '{key}'")
        for key, sub in schema.get("properties", {}).items():
            if key in data:
                validate(data[key], sub, f"{path}.{key}")
    elif expected == "array" and "items" in schema:
        for index, item in enumerate(data):
            validate(item, schema["items"], f"{path}[{index}]")
    if "enum" in schema and data not in schema["enum"]:
        raise ValueError(f"{path}: {data!r} not in {schema['enum']}")


def _extract_json(text: str) -> Any:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"[\[{].*[\]}]", text, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


class GeminiClient:
    def __init__(self, api_key: str, model: str, *, timeout: int = 120, cache_dir: Path | None = None,
                 max_retries: int = 4):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self._json_mode_supported = True
        self._lock = threading.Lock()
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    # --- cache -----------------------------------------------------------
    def _cache_path(self, model: str, prompt: str, schema: dict | None) -> Path | None:
        if not self.cache_dir:
            return None
        key = json.dumps({"m": model, "p": prompt, "s": schema}, sort_keys=True, ensure_ascii=False)
        return self.cache_dir / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"

    # --- HTTP --------------------------------------------------------------
    def _post(self, model: str, body: dict, url_template: str = API_URL) -> dict:
        url = url_template.format(model=model)
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise LLMError(f"Could not reach the Gemini API ({exc.__class__.__name__}).") from exc
                time.sleep(2**attempt + random.random())
                continue
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise LLMError("Gemini API returned invalid JSON.") from exc
            if response.status_code in RETRY_STATUS and attempt < self.max_retries:
                wait = response.headers.get("Retry-After")
                time.sleep(float(wait) if wait and wait.replace(".", "").isdigit() else 2**attempt + random.random())
                continue
            detail = ""
            try:
                detail = response.json().get("error", {}).get("message", "")[:200]
            except ValueError:
                pass
            raise _HTTPError(response.status_code, detail)
        raise LLMError("Gemini API kept failing; giving up.")

    @staticmethod
    def _parse(payload: dict) -> tuple[str, int, int]:
        candidates = payload.get("candidates") or []
        if not candidates:
            reason = (payload.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise LLMError(f"Gemini returned no answer ({reason}).")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip():
            raise LLMError(f"Gemini returned an empty answer ({candidate.get('finishReason', 'unknown')}).")
        usage = payload.get("usageMetadata") or {}
        output = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        return text, int(usage.get("promptTokenCount", 0)), output

    # --- public ----------------------------------------------------------------
    def generate(self, prompt: str, *, schema: dict | None = None, system: str | None = None,
                 model: str | None = None, usage: LLMUsage | None = None,
                 images: list[tuple[str, bytes]] | None = None) -> LLMReply:
        """Send one prompt. With schema, the reply is parsed and validated JSON (reply.data).
        images: [(mime type, bytes)] sent before the text (e.g. a photo to transcribe)."""
        model = model or self.model
        full_prompt = f"{system.strip()}\n\n{prompt}" if system else prompt
        if schema:
            full_prompt += (
                "\n\nReply with JSON only, no prose and no code fences, matching this JSON Schema:\n"
                + json.dumps(schema, ensure_ascii=False)
            )
        image_parts = [{"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}}
                       for mime, data in images or []]
        image_key = "".join(hashlib.sha256(data).hexdigest() for _, data in images or [])
        cache_path = self._cache_path(model, full_prompt + image_key, schema)
        if cache_path and cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            reply = LLMReply(cached["text"], cached.get("data"), model, cached.get("prompt_tokens", 0),
                             cached.get("output_tokens", 0), 0.0, cached=True)
            if usage:
                usage.add(reply)
            return reply

        last_error: Exception | None = None
        for attempt in range(2 if schema else 1):  # one re-ask if the JSON is malformed
            body: dict = {"contents": [{"role": "user", "parts": [*image_parts, {"text": full_prompt}]}]}
            if schema and self._json_mode_supported:
                body["generationConfig"] = {"responseMimeType": "application/json"}
            started = time.perf_counter()
            try:
                payload = self._post(model, body)
            except _HTTPError as exc:
                if exc.status == 400 and "generationConfig" in body:
                    log.warning("Gemini rejected JSON mode (%s); continuing without it", exc.detail)
                    self._json_mode_supported = False
                    body.pop("generationConfig")
                    payload = self._post(model, body)
                else:
                    raise LLMError(exc.user_message()) from exc
            text, prompt_tokens, output_tokens = self._parse(payload)
            reply = LLMReply(text, None, model, prompt_tokens, output_tokens, time.perf_counter() - started)
            if usage:
                usage.add(reply)
            if not schema:
                break
            try:
                reply.data = _extract_json(text)
                validate(reply.data, schema)
                break
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                log.warning("Invalid JSON from Gemini (attempt %d): %s", attempt + 1, exc)
        else:
            raise LLMError(f"Gemini did not return valid JSON ({last_error}).")

        if cache_path:
            cache_path.write_text(json.dumps({
                "model": model, "text": reply.text, "data": reply.data,
                "prompt_tokens": reply.prompt_tokens, "output_tokens": reply.output_tokens,
            }, ensure_ascii=False), encoding="utf-8")
        return reply


    def embed(self, texts: list[str], *, model: str, dimensions: int | None = None,
              task_type: str | None = None) -> list[list[float]]:
        """Embedding vectors for texts, in input order (batchEmbedContents, EMBED_BATCH at a time).
        Vectors are returned as the API sends them; callers normalise."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            requests_ = []
            for text in texts[start : start + EMBED_BATCH]:
                item: dict = {"model": f"models/{model}", "content": {"parts": [{"text": text}]}}
                if dimensions:
                    item["outputDimensionality"] = dimensions
                if task_type:
                    item["taskType"] = task_type
                requests_.append(item)
            try:
                payload = self._post(model, {"requests": requests_}, EMBED_URL)
            except _HTTPError as exc:
                raise LLMError(exc.user_message().replace("GEMINI_MODEL", "GEMINI_EMBEDDING_MODEL")) from exc
            embeddings = payload.get("embeddings") or []
            if len(embeddings) != len(requests_) or not all(e.get("values") for e in embeddings):
                raise LLMError("Gemini returned an incomplete embedding batch.")
            vectors.extend(e["values"] for e in embeddings)
        return vectors


class _HTTPError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail

    def user_message(self) -> str:
        if self.status in (401, 403):
            return "Gemini rejected the API key (check GEMINI_API_KEY)."
        if self.status == 404:
            return "Gemini model not found (check GEMINI_MODEL)."
        if self.status == 429:
            return "Gemini rate limit reached. Please wait and try again."
        return f"Gemini API returned HTTP {self.status}."


_client_lock = threading.Lock()
_clients: dict[tuple, GeminiClient] = {}


def get_client() -> GeminiClient:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise LLMNotConfigured("Gemini is not configured: set GEMINI_API_KEY in the .env file.")
    key = (settings.gemini_api_key, settings.gemini_model, settings.llm_cache)
    with _client_lock:
        if key not in _clients:
            _clients[key] = GeminiClient(
                settings.gemini_api_key,
                settings.gemini_model,
                timeout=settings.gemini_timeout,
                cache_dir=settings.var_dir / "cache" / "llm" if settings.llm_cache else None,
            )
        return _clients[key]
