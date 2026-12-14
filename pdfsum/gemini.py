"""Optional Gemini extras on a finished summary: expand it, or list its keywords.

Both use the shared client in llm.py (API key from GEMINI_API_KEY, retries, disk cache)
and give the model the source document, telling it to use only that material.
"""
from __future__ import annotations

from .llm import LLMError, LLMNotConfigured, get_client
from .safety import NEUTRAL, UNTRUSTED, wrap

SOURCE_EXCERPT_CHARS = 60000

# Kept for callers that imported the old names.
GeminiError = LLMError
GeminiNotConfigured = LLMNotConfigured

KEYWORDS_SCHEMA = {
    "type": "object",
    "properties": {"keywords": {"type": "array", "items": {"type": "string"}}},
    "required": ["keywords"],
}


def _call(prompt: str, schema: dict | None = None, model: str | None = None):
    reply = get_client().generate(prompt, schema=schema, model=model)
    return reply.data if schema else reply.text.strip()


def expand_summary(summary: str, source_text: str) -> str:
    prompt = (
        "You expand document summaries. Using ONLY facts stated in the source document below, "
        "rewrite the summary as a more detailed paragraph of 150-250 words. Do not add names, "
        "places, numbers or claims that are not in the source. " + NEUTRAL + "\n" + UNTRUSTED + "\n\n"
        f"SOURCE DOCUMENT (may be truncated):\n{wrap(source_text[:SOURCE_EXCERPT_CHARS])}\n\n"
        f"CURRENT SUMMARY:\n{summary}\n\nEXPANDED SUMMARY:"
    )
    return _call(prompt)


def extract_keywords(summary: str, source_text: str) -> str:
    prompt = (
        "List the 8-12 most important keywords or key phrases of this document. "
        "Only use terms that appear in or directly describe the source. " + UNTRUSTED + "\n\n"
        f"SOURCE DOCUMENT (may be truncated):\n{wrap(source_text[:SOURCE_EXCERPT_CHARS])}\n\n"
        f"SUMMARY:\n{summary}"
    )
    data = _call(prompt, KEYWORDS_SCHEMA)
    return ", ".join(k.strip() for k in data["keywords"] if k.strip())
