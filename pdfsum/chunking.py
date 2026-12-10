"""Split text into pieces that fit a model's input window, measured in real tokens."""
from __future__ import annotations

import re
from typing import Callable

# Split after sentence punctuation when the next word starts like a new sentence,
# and always at paragraph breaks.
# A closing quote or bracket after the punctuation stays with its sentence ('... meet." The').
_SENTENCE_BOUNDARY = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]”’]))\s+(?=[\"'(\[“‘]?[A-Z0-9])")


# A full stop after these usually does not end the sentence.
_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "mt", "vs", "etc", "e.g", "i.e", "cf", "al",
    "dept", "inc", "ltd", "co", "corp",
    "approx", "est", "u.s", "u.k", "u.n", "e.u", "ph.d", "gov", "rep", "sen",
}


# Abbreviations only when a number follows ("Fig. 3", "No. 5"); "the answer is no." ends a sentence.
_NUMBERED = {"fig", "figs", "no", "nos", "vol", "pp", "ch", "sec", "art", "p"}


def _ends_with_abbreviation(sentence: str, following: str = "") -> bool:
    last = sentence.rsplit(None, 1)[-1].rstrip(".").lstrip("(\"'")
    if last.lower() in _ABBREVIATIONS:
        return True
    if last.lower() in _NUMBERED:
        return following[:1].isdigit()
    # A single capital initial ("J. K. Rowling"). Not lower-case letters or digits.
    return len(last) == 1 and last.isupper()


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        merged: list[str] = []
        for piece in (s.strip() for s in _SENTENCE_BOUNDARY.split(paragraph)):
            if not piece:
                continue
            if merged and merged[-1].endswith(".") and _ends_with_abbreviation(merged[-1], piece):
                merged[-1] = f"{merged[-1]} {piece}"  # "Dr." + "Smith met ..." is one sentence
            else:
                merged.append(piece)
        sentences.extend(merged)
    return sentences


def _split_long(sentence: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    """Break a single over-long 'sentence' (tables, lists) into word groups that fit."""
    pieces: list[str] = []
    current: list[str] = []
    for word in sentence.split():
        candidate = " ".join(current + [word])
        if current and count_tokens(candidate) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_text(text: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    """Pack whole sentences into chunks of at most max_tokens tokens each."""
    if max_tokens < 8:
        raise ValueError("max_tokens is too small")
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in split_sentences(text):
        tokens = count_tokens(sentence)
        if tokens > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current, current_tokens = [], 0
            chunks.extend(_split_long(sentence, count_tokens, max_tokens))
            continue
        # +1 approximates the joining space; real counts are re-checked by the model's truncation.
        if current and current_tokens + tokens + 1 > max_tokens:
            chunks.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(sentence)
        current_tokens += tokens + 1
    if current:
        chunks.append(" ".join(current))
    return chunks
