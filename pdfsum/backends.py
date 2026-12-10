"""Summary generators. Each returns sentences with page citations (possibly empty).

local   distilbart (offline, free). It cannot cite, so the verifier attributes pages.
gemini  Gemini with structured, page-cited output. Strategies:
          stuff       the whole page-tagged document in one call (fits 1M-token context)
          map_reduce  page groups -> cited notes -> one cited summary
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .chunking import chunk_text, split_sentences
from .document import Document, Page
from .llm import GeminiClient, LLMUsage
from .safety import NEUTRAL, UNTRUSTED, wrap
from .textclean import tidy_summary
from .verify import DraftSentence


@dataclass
class Draft:
    sentences: list[DraftSentence]
    backend: str
    strategy: str
    chunks: int = 1
    was_summarized: bool = True
    notes: list[DraftSentence] = field(default_factory=list)  # map step output, for inspection


class Backend(Protocol):
    name: str

    def draft(self, document: Document, length: str, usage: LLMUsage) -> Draft: ...


# --- local --------------------------------------------------------------------------

class LocalBackend:
    """distilBART with page-aware, budget-balanced map-reduce.

    A news-trained model summarizing a whole document keeps mostly its beginning (lead
    bias). Measured: on a 4-page digest with one topic per page, a single pass kept only
    page 1 (key-point coverage 0.25). So a multi-page document is split along page
    boundaries into a few contiguous parts of similar size, and every part gets its
    share of the length budget. Long documents are first condensed part by part (map),
    then regrouped into that few parts (reduce). Each sentence cites its part's pages.
    """

    name = "local"
    MIN_PART_TOKENS = 40  # below this an abstractive model writes fragments

    def __init__(self, summarizer):
        self.summarizer = summarizer

    def draft(self, document: Document, length: str, usage: LLMUsage) -> Draft:
        from .summarizer import LENGTH_PRESETS, MAP_PRESET, LengthPreset

        preset = LENGTH_PRESETS[length]
        pages = [p for p in document.pages if p.text.strip()]
        count = getattr(self.summarizer, "count_tokens", None)
        window = getattr(self.summarizer, "max_input_tokens", None)
        max_parts = max(1, preset.max_tokens // self.MIN_PART_TOKENS)
        if len(pages) < 2 or count is None or window is None or not hasattr(self.summarizer, "_generate"):
            return self._whole(document, length)
        sizes = [count(p.text) for p in pages]
        total = sum(sizes)
        if total <= preset.min_tokens:
            return self._whole(document, length)
        if any(size > window for size in sizes):
            # A page longer than the model window would be cut off: split it into
            # window-sized pieces that keep its page number.
            pages, sizes = _fit_pages(pages, sizes, count, window)

        # Contiguous page groups of similar size, each within the model window.
        target = max(-(-total // window), min(max_parts, len(pages)))
        groups = _balanced_groups(pages, sizes, target, window)
        texts = ["\n\n".join(p.text for p in g) for g in groups]
        group_pages = [sorted({p.number for p in g}) for g in groups]
        chunks = len(groups)

        if len(groups) > max_parts:  # long document: condense each group, then regroup
            notes = [self.summarizer._generate(t, MAP_PRESET) for t in texts]
            note_sizes = [count(n) for n in notes]
            regrouped = _balanced_groups(list(range(len(notes))), note_sizes, max_parts, window)
            texts = ["\n\n".join(notes[i] for i in g) for g in regrouped]
            group_pages = [sorted({n for i in g for n in group_pages[i]}) for g in regrouped]

        budget = LengthPreset(max(10, preset.min_tokens // len(texts)), max(self.MIN_PART_TOKENS,
                                                                            preset.max_tokens // len(texts)))
        sentences: list[DraftSentence] = []
        for text, numbers in zip(texts, group_pages):
            part = split_sentences(tidy_summary(self.summarizer._generate(text, budget)))
            # The length budget can stop generation mid-sentence: drop that fragment
            # unless it is all this part produced.
            while len(part) > 1 and not part[-1].rstrip("\"')").endswith((".", "!", "?")):
                part.pop()
            sentences += [DraftSentence(s, list(numbers)) for s in part]
        return Draft(sentences, self.name, "sectioned" if chunks <= max_parts else "map_reduce",
                     chunks=chunks, was_summarized=True)

    def _whole(self, document: Document, length: str) -> Draft:
        output = self.summarizer.summarize(document.text, length=length)
        sentences = [DraftSentence(s) for s in split_sentences(output.text)]
        return Draft(sentences, self.name, "map_reduce" if output.chunks > 1 else "single",
                     chunks=output.chunks, was_summarized=output.was_summarized)


def _fit_pages(pages: list[Page], sizes: list[int], count, window: int) -> tuple[list[Page], list[int]]:
    fitted, fitted_sizes = [], []
    for page, size in zip(pages, sizes):
        pieces = chunk_text(page.text, count, window) if size > window else [page.text]
        for piece in pieces:
            fitted.append(Page(page.number, piece, page.method))
            fitted_sizes.append(size if len(pieces) == 1 else count(piece))
    return fitted, fitted_sizes


def _balanced_groups(items: list, sizes: list[int], target: int, window: int) -> list[list]:
    """Split items, in order, into about `target` contiguous groups of similar total size,
    never letting a group exceed `window` (an oversized single item stays alone)."""
    total = sum(sizes)
    goal = total / max(1, target)
    groups: list[list] = []
    current: list = []
    size = 0
    for item, item_size in zip(items, sizes):
        remaining_groups = target - len(groups)
        if current and (size + item_size > window or (size >= goal * 0.85 and remaining_groups > 1)
                        or size + item_size > goal * 1.35 and remaining_groups > 1):
            groups.append(current)
            current, size = [], 0
        current.append(item)
        size += item_size
    if current:
        groups.append(current)
    return groups


# --- gemini ---------------------------------------------------------------------------

LLM_LENGTHS = {
    "short": ("3 to 4 sentences", "about 70 words"),
    "medium": ("5 to 7 sentences", "about 130 words"),
    "detailed": ("9 to 12 sentences", "about 250 words"),
}

SENTENCES_SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "pages": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "pages"],
            },
        }
    },
    "required": ["sentences"],
}

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "pages": {"type": "array", "items": {"type": "integer"}}},
    "required": ["text", "pages"],
}

SYSTEM = (
    "You summarize documents faithfully. You use only information stated in the document: "
    "no outside knowledge, guesses or opinions. You keep names, numbers, dates and units exactly "
    "as written. Every sentence you write cites the page numbers, from the [Page N] markers, that support it.\n"
    + NEUTRAL + "\n" + UNTRUSTED
)

SUMMARY_PROMPT = """Summarize the document below for a reader who has not seen it.

- Cover the most important points: purpose or main finding, key figures, decisions, dates and next steps.
- Write {sentences} ({words}) in English, each a complete statement that makes sense on its own.
- For each sentence give the pages that support it. Cite only pages whose text states the fact.

DOCUMENT: {name}

{body}"""

MAP_PROMPT = """Below is one part of a longer document. Write up to {limit} short factual notes covering the
most important information in this part, in English. Each note is one sentence with the pages that support it.

DOCUMENT: {name} (part {part} of {parts})

{body}"""

REDUCE_PROMPT = """Below are page-cited notes taken from every part of a document. Write the final summary
from these notes only.

- Cover the most important points across the whole document, not just the beginning.
- Write {sentences} ({words}) in English, each a complete statement that makes sense on its own.
- Each sentence cites the pages of the notes it uses.

DOCUMENT: {name}

NOTES:
{notes}"""

REWRITE_PROMPT = """A summary of a document contains this sentence, but the document does not support it:

SENTENCE: {sentence}

Rewrite the sentence so that every fact in it is stated in the evidence below, keeping as much of its meaning
as the evidence allows. If the evidence supports no version of it, reply with an empty "text".
Cite the pages that support the rewritten sentence.

EVIDENCE:
{evidence}"""


def _sentences(data: dict, valid_pages: set[int]) -> list[DraftSentence]:
    result = []
    items = data.get("sentences") if isinstance(data, dict) else None
    for item in items if isinstance(items, list) else []:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text") or "").split())
        if text:
            pages = sorted({n for p in _as_list(item.get("pages")) if (n := _page_number(p)) in valid_pages})
            result.append(DraftSentence(text, pages))
    return result


def _as_list(value) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _page_number(value) -> int | None:
    """Read a page the model cited: 3, 3.0, "3", "p. 3" or "page 3"; anything else is None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else None
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else None


def group_pages(pages: list[Page], max_chars: int) -> list[list[Page]]:
    groups: list[list[Page]] = []
    current: list[Page] = []
    size = 0
    for page in pages:
        if not page.text:
            continue
        if current and size + len(page.text) > max_chars:
            groups.append(current)
            current, size = [], 0
        current.append(page)
        size += len(page.text)
    if current:
        groups.append(current)
    return groups


class GeminiBackend:
    name = "gemini"
    STUFF_LIMIT_CHARS = 1_500_000  # about 400k tokens: far below the 1M-token window
    MAP_CHARS = 12_000

    def __init__(self, client: GeminiClient, strategy: str = "auto", map_chars: int | None = None):
        if strategy not in {"auto", "stuff", "map_reduce"}:
            raise ValueError("strategy must be auto, stuff or map_reduce")
        self.client = client
        self.strategy = strategy
        self.map_chars = map_chars or self.MAP_CHARS

    def _choose(self, document: Document) -> str:
        if self.strategy != "auto":
            return self.strategy
        return "stuff" if len(document.text) <= self.STUFF_LIMIT_CHARS else "map_reduce"

    def draft(self, document: Document, length: str, usage: LLMUsage) -> Draft:
        sentences_hint, words_hint = LLM_LENGTHS[length]
        valid = set(document.page_numbers)
        strategy = self._choose(document)
        if strategy == "stuff":
            reply = self.client.generate(
                SUMMARY_PROMPT.format(sentences=sentences_hint, words=words_hint, name=document.name,
                                      body=wrap(document.tagged_text())),
                schema=SENTENCES_SCHEMA, system=SYSTEM, usage=usage,
            )
            return Draft(_sentences(reply.data, valid), self.name, strategy)

        groups = group_pages(document.pages, self.map_chars)
        notes: list[DraftSentence] = []
        for number, group in enumerate(groups, start=1):
            reply = self.client.generate(
                MAP_PROMPT.format(limit=8, name=document.name, part=number, parts=len(groups),
                                  body=wrap(document.tagged_text(group))),
                schema=SENTENCES_SCHEMA, system=SYSTEM, usage=usage,
            )
            notes.extend(_sentences(reply.data, {p.number for p in group}))
        note_lines = "\n".join(f"- {n.text} [pages {', '.join(map(str, n.pages)) or 'none'}]" for n in notes)
        reply = self.client.generate(
            REDUCE_PROMPT.format(sentences=sentences_hint, words=words_hint, name=document.name, notes=wrap(note_lines)),
            schema=SENTENCES_SCHEMA, system=SYSTEM, usage=usage,
        )
        return Draft(_sentences(reply.data, valid), self.name, strategy, chunks=len(groups), notes=notes)

    def rewrite(self, sentence: str, document: Document, pages: list[int], usage: LLMUsage) -> DraftSentence | None:
        chosen = [document.page(n) for n in pages if document.page(n)]
        evidence = document.tagged_text(chosen)[:16000]
        if not evidence:
            return None
        reply = self.client.generate(
            REWRITE_PROMPT.format(sentence=sentence, evidence=wrap(evidence)),
            schema=REWRITE_SCHEMA, system=SYSTEM, usage=usage,
        )
        text = " ".join(str(reply.data.get("text", "")).split())
        if not text:
            return None
        pages_out = sorted({int(p) for p in reply.data.get("pages", []) if int(p) in set(pages)})
        return DraftSentence(text, pages_out)
