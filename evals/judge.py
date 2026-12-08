"""LLM-as-judge faithfulness check (Gemini, when GEMINI_API_KEY is set).

The judge lists each factual claim in the summary and says whether the source
supports it. Score = supported claims / all claims. It uses a different, stronger
model than the one that writes summaries (GEMINI_JUDGE_MODEL), so the generator is
not grading its own work.
"""
from __future__ import annotations

from pdfsum.config import get_settings
from pdfsum.llm import LLMUsage, get_client

PROMPT = """You are checking a summary for factual accuracy against its source document.
List every atomic factual claim made in the SUMMARY. For each claim decide whether the
SOURCE supports it. A claim is unsupported if it adds a name, place, number or fact that
the source does not state, or if it contradicts the source.

SOURCE:
{source}

SUMMARY:
{summary}
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
            },
        }
    },
    "required": ["claims"],
}


def judge_faithfulness(summary: str, source: str, usage: LLMUsage | None = None,
                       model: str | None = None) -> dict:
    reply = get_client().generate(
        PROMPT.format(source=source[:200_000], summary=summary), schema=SCHEMA,
        model=model or get_settings().gemini_judge_model, usage=usage,
    )
    claims = reply.data["claims"]
    supported = sum(1 for c in claims if c["supported"] is True)
    return {
        "score": supported / len(claims) if claims else 1.0,
        "claims": len(claims),
        "unsupported": [c["claim"] for c in claims if c["supported"] is not True],
    }
