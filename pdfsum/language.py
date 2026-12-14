"""Language detection with a fixed seed so results are reproducible."""
from __future__ import annotations

from dataclasses import dataclass

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # langdetect is random without a seed

MIN_CHARS = 20
SAMPLE_CHARS = 5000


@dataclass(frozen=True)
class LanguageResult:
    code: str  # ISO 639-1 code such as "en", or "unknown"
    confidence: float

    @property
    def is_known(self) -> bool:
        return self.code != "unknown"


UNKNOWN = LanguageResult("unknown", 0.0)


def detect_language(text: str) -> LanguageResult:
    """Detect the dominant language of text. Returns UNKNOWN for short or non-linguistic text."""
    sample = (text or "").strip()[:SAMPLE_CHARS]
    if len(sample) < MIN_CHARS:
        return UNKNOWN
    try:
        best = detect_langs(sample)[0]
    except LangDetectException:
        return UNKNOWN
    return LanguageResult(best.lang, round(best.prob, 3))
