"""Metrics for extraction and summary quality. All are deterministic and need no API."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz.distance import Levenshtein

_WORD = re.compile(r"[a-z0-9]+")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(_WORD.findall(text))


def char_error_rate(reference: str, hypothesis: str) -> float:
    """Character error rate after lower-casing and stripping punctuation/whitespace runs."""
    ref, hyp = _normalize(reference), _normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def word_count(text: str) -> int:
    return len(_WORD.findall(text.lower()))


def compression_ratio(summary: str, source: str) -> float:
    source_words = word_count(source)
    return word_count(summary) / source_words if source_words else 0.0


def repeated_trigram_rate(summary: str) -> float:
    """Share of word trigrams that occur more than once ("outreach outreach" style loops)."""
    words = _WORD.findall(summary.lower())
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    if not trigrams:
        return 0.0
    return 1 - len(set(trigrams)) / len(trigrams)


def key_point_coverage(summary: str, key_points: list[list[str]]) -> tuple[float, list[list[str]]]:
    """Fraction of key points whose substrings all appear in the summary; also the missed ones."""
    if not key_points:
        return 1.0, []
    lowered = summary.lower()
    missed = [point for point in key_points if not all(term.lower() in lowered for term in point)]
    return 1 - len(missed) / len(key_points), missed


def unsupported_entities(summary: str, source: str) -> tuple[float, list[str]]:
    """Names, numbers and URLs in the summary that never appear in the source.

    A cheap, deterministic proxy for hallucination that catches invented places,
    organisations, acronyms and figures (e.g. "U.S. SDC Council", "New Delhi").
    Returns (unsupported / checked, unsupported items).
    """
    from pdfsum.entities import entity_mentions, unsupported_mentions

    checked = entity_mentions(summary)
    if not checked:
        return 0.0, []
    missing = unsupported_mentions(summary, source)
    count = sum(1 for m in checked if m in missing)
    return count / len(checked), missing


def forbidden_hits(summary: str, must_not_contain: list[str]) -> list[str]:
    lowered = summary.lower()
    return [phrase for phrase in must_not_contain if phrase.lower() in lowered]


def _rouge_tokens(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def _f1(overlap: int, candidate: int, reference: int) -> float:
    if not overlap:
        return 0.0
    precision, recall = overlap / candidate, overlap / reference
    return 2 * precision * recall / (precision + recall)


def rouge(candidate: str, reference: str) -> dict[str, float]:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1 (lower-cased words, no stemming).

    A small self-contained implementation for comparing systems with each other; its
    numbers are close to, but not identical with, the rouge-score package's.
    """
    from collections import Counter

    cand, ref = _rouge_tokens(candidate), _rouge_tokens(reference)
    scores = {}
    for n in (1, 2):
        c = Counter(tuple(cand[i : i + n]) for i in range(len(cand) - n + 1))
        r = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
        scores[f"rouge{n}"] = _f1(sum((c & r).values()), sum(c.values()), sum(r.values()))
    # LCS by dynamic programming over the shorter sequence (summaries are short).
    if cand and ref:
        previous = [0] * (len(ref) + 1)
        for token in cand:
            current = [0]
            for j, ref_token in enumerate(ref, start=1):
                current.append(previous[j - 1] + 1 if token == ref_token else max(previous[j], current[-1]))
            previous = current
        scores["rougeL"] = _f1(previous[-1], len(cand), len(ref))
    else:
        scores["rougeL"] = 0.0
    return {k: round(v, 4) for k, v in scores.items()}
