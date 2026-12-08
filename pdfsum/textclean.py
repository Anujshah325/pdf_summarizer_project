"""Clean up text extracted from PDFs before it is summarized.

PDF text layers often contain letter-spaced headings ("p r e s e n t s"), words split
at line ends ("organi-\\nzation") and stray spaces before hyphens ("e -commerce").
Feeding those to the model leaks them into the summary, so they are repaired here.
"""
from __future__ import annotations

import re
import unicodedata

_LETTER_SPACED = re.compile(r"(?<![\w])((?:[A-Za-z] ){3,}[A-Za-z])(?![\w])")
_LINE_END_HYPHEN = re.compile(r"(\w)-\n\s*([a-z])")
_SPACE_BEFORE_HYPHEN = re.compile(r"(\w) -(\w)")
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.I)
_BULLETS = re.compile(r"^\s*[•●▪◦\-\*]\s+")
_MULTI_SPACE = re.compile(r"[ \t ]+")


# Page/section breaks become line breaks.
_BREAKS = {"\x0c": "\n\n", "\x0b": "\n", " ": "\n", " ": "\n\n", "\x85": "\n"}


def _strip_invisible(text: str) -> str:
    """Remove characters that are invisible but split or glue words: control characters
    (NUL, form feed, ...), zero-width spaces and joiners, soft hyphens and bidirectional
    marks (Unicode categories Cc and Cf). Newlines and tabs are kept."""
    for char, replacement in _BREAKS.items():
        text = text.replace(char, replacement)
    return "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf"))


def clean_text(text: str) -> str:
    """Return text with PDF extraction artifacts repaired and lines joined into paragraphs."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _strip_invisible(text)
    text = _LINE_END_HYPHEN.sub(r"\1\2", text)

    paragraphs: list[str] = []
    current: list[str] = []
    for raw_line in text.split("\n"):
        line = _MULTI_SPACE.sub(" ", raw_line).strip()
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if _PAGE_NUMBER_LINE.match(line):
            continue
        line = _BULLETS.sub("", line)
        line = _LETTER_SPACED.sub(lambda m: m.group(1).replace(" ", ""), line)
        current.append(line)
    if current:
        paragraphs.append(" ".join(current))

    cleaned = "\n\n".join(paragraphs)
    cleaned = _SPACE_BEFORE_HYPHEN.sub(r"\1-\2", cleaned)
    return cleaned.strip()


_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?%)])")
_SPACE_AFTER_OPEN = re.compile(r"([(])\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def tidy_summary(summary: str) -> str:
    """Fix model output spacing ("India ." -> "India.") and drop repeated sentences."""
    summary = _MULTI_SPACE.sub(" ", summary.replace("\n", " ")).strip()
    summary = _SPACE_BEFORE_PUNCT.sub(r"\1", summary)
    summary = _SPACE_AFTER_OPEN.sub(r"\1", summary)
    seen: set[str] = set()
    sentences = []
    for sentence in _SENTENCE_SPLIT.split(summary):
        key = re.sub(r"\W+", " ", sentence).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        sentences.append(sentence.strip())
    return " ".join(sentences)
