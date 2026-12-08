"""Find names, numbers and URLs in a sentence that do not appear in some evidence text.

Natural-language-inference models are weak at numbers and proper nouns ("410,000"
vs "41,000", "New Delhi" vs "IIT Delhi"), so this exact-match check complements them.
"""
from __future__ import annotations

import re

_NUMBER = re.compile(r"\d[\d,.]*\d|\d")
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z]+(?:[.-][A-Za-z]+)*\.?")
_URL = re.compile(r"\b(?:https?://)?[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|app|in|edu|gov)\b", re.I)
_SENTENCE_START = re.compile(r"(?:^|[.!?]\s+)([A-Z][A-Za-z]+)")
# Words that commonly start a sentence or that models use generically.
GENERIC = {
    "the", "a", "an", "this", "these", "that", "it", "its", "they", "their", "he", "she", "we", "our",
    "in", "on", "for", "by", "from", "with", "and", "but", "after", "before", "students", "study",
    "i", "you", "your", "there", "as", "at", "to", "of", "all", "new", "also", "page", "pages",
    "english",
}
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "twelve": "12", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "hundred": "100",
}


_SCALES = {"thousand": 10**3, "k": 10**3, "million": 10**6, "m": 10**6, "mn": 10**6,
           "billion": 10**9, "bn": 10**9, "b": 10**9, "trillion": 10**12}
_SCALED = re.compile(r"(\d[\d,.]*\d|\d)\s*(thousand|million|billion|trillion|bn|mn|k|m|b)\b", re.I)


def _norm_number(token: str) -> str:
    """'2,100,000' -> '2100000', '1.50' -> '1.5', '2.0' -> '2'."""
    token = token.replace(",", "").rstrip(".")
    if "." in token:
        token = token.rstrip("0").rstrip(".")
    return token


def _scaled(number: str, scale: str) -> str | None:
    try:
        value = float(_norm_number(number)) * _SCALES[scale.lower()]
    except (ValueError, KeyError):
        return None
    return _norm_number(f"{value:.6f}")


def _evidence_numbers(evidence: str) -> set[str]:
    numbers = {_norm_number(n) for n in _NUMBER.findall(evidence)}
    # "2.1 million" also counts as 2100000, so a sentence may write it either way.
    numbers.update(v for n, s in _SCALED.findall(evidence) if (v := _scaled(n, s)))
    lowered = evidence.lower()
    numbers.update(digit for word, digit in _NUMBER_WORDS.items() if re.search(rf"\b{word}\b", lowered))
    return numbers


_NAME_TOKEN = r"(?:(?:[A-Z]\.){2,}|[A-Z][A-Za-z]+(?:[.-][A-Za-z]+)*)"
_NAME_RUN = re.compile(rf"{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*")
# Only these may be stripped from the front of a name ("The Riverton..." -> "Riverton...").
LEADING = {"the", "a", "an", "in", "on", "for", "by", "from", "with", "and", "but", "after", "before",
           "at", "to", "of", "as", "this", "these", "that", "its", "their", "our", "his", "her"}


def entity_mentions(sentence: str) -> list[str]:
    """Numbers, URLs and capitalised names in a sentence.

    Runs of capitalised words are one name ("New Delhi"), so a source that only says
    "IIT Delhi" does not support it. A single capitalised word that merely starts a
    sentence is skipped.
    """
    starts = {m.start(1) for m in _SENTENCE_START.finditer(sentence)}
    urls = _URL.findall(sentence)
    found: list[str] = list(urls)
    found += _NUMBER.findall(sentence)
    for match in _NAME_RUN.finditer(sentence):
        words = match.group(0).split()
        offset = match.start()
        # Drop leading generic words ("The", "In") but keep the rest of the name.
        while words and words[0].lower() in LEADING:
            offset += len(words[0]) + 1
            words = words[1:]
        if not words:
            continue
        name = " ".join(words).rstrip(".")
        if len(words) == 1 and (offset in starts or name.lower() in GENERIC):
            continue
        if any(name in url or url in name for url in urls):
            continue
        found.append(name)
    return found


def unsupported_mentions(sentence: str, evidence: str) -> list[str]:
    """Mentions in the sentence that the evidence never states."""
    lowered = evidence.lower()
    numbers = _evidence_numbers(evidence)
    # Numbers the sentence writes with a scale word ("2 thousand"): either form may match.
    sentence_scaled = {}
    for number, scale in _SCALED.findall(sentence):
        if (value := _scaled(number, scale)):
            sentence_scaled.setdefault(number, set()).add(value)
    missing = []
    for mention in entity_mentions(sentence):
        if _NUMBER.fullmatch(mention):
            # Whole numbers only: "3" must not match inside "23" or "2023".
            forms = {_norm_number(mention)} | sentence_scaled.get(mention, set())
            if not forms & numbers:
                missing.append(mention)
        elif mention.lower() not in lowered:
            missing.append(mention)
    return sorted(set(missing))
