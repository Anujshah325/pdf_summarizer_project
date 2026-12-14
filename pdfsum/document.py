"""A cleaned, page-aware view of a PDF, used for citations, verification and retrieval."""
from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import split_sentences
from .extraction import ExtractionResult
from .structure import Block
from .textclean import clean_text


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as printed in citations
    text: str
    method: str  # "native" or "ocr"
    blocks: tuple[Block, ...] = field(default=(), compare=False)  # headings, text, tables


@dataclass(frozen=True)
class Passage:
    """A few consecutive sentences from one page: the unit of evidence and retrieval."""

    page: int
    index: int  # position within the document
    text: str
    context: str = ""  # the section's headings ("Results > Ridership"), else the page's first sentence
    sentences: tuple[str, ...] = ()  # the sentences (or table rows) joined in text
    kind: str = "text"  # "text" or "table"

    @property
    def contextual_text(self) -> str:
        """Passage text with its page context, so a passage like 'Total revenue covered 78
        percent of costs' still says whose revenue it is."""
        if self.context and not self.text.startswith(self.context):
            return f"{self.context} ... {self.text}"
        return self.text


class Document:
    def __init__(self, name: str, pages: list[Page]):
        self.name = name
        self.pages = pages
        self._passages: list[Passage] | None = None

    @classmethod
    def from_extraction(cls, name: str, extraction: ExtractionResult) -> "Document":
        pages = [Page(p.number, clean_text(p.text), p.method, tuple(p.blocks)) for p in extraction.pages]
        return cls(name, pages)

    @classmethod
    def from_texts(cls, name: str, texts: list[str]) -> "Document":
        return cls(name, [Page(i + 1, clean_text(t), "native") for i, t in enumerate(texts)])

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def page_numbers(self) -> list[int]:
        return [p.number for p in self.pages if p.text]

    def page(self, number: int) -> Page | None:
        for page in self.pages:
            if page.number == number:
                return page
        return None

    def tagged_text(self, pages: list[Page] | None = None) -> str:
        """Text with [Page N] markers, for prompts that must cite pages."""
        return "\n\n".join(f"[Page {p.number}]\n{p.text}" for p in (pages or self.pages) if p.text)

    def passages(self, sentences_per_passage: int = 3, stride: int = 2, max_chars: int = 900) -> list[Passage]:
        """Retrieval units, never crossing a page boundary.

        Pages with structure (blocks): overlapping sentence windows within each section, the
        section's heading path as context; every table row is one passage, labelled with
        the column headers (a row is never cut or mixed with another row). Pages without structure:
        sentence windows over the page, its first sentence as context."""
        if self._passages is not None:
            return self._passages
        passages: list[Passage] = []

        def add(page: int, text: str, context: str, sentences: tuple[str, ...], kind: str = "text") -> None:
            passages.append(Passage(page, len(passages), text, context, sentences, kind))

        def windows(page: int, sentences: list[str], context: str) -> None:
            start = 0
            while sentences:
                group = tuple(sentences[start : start + sentences_per_passage])
                add(page, " ".join(group)[:max_chars], context, group)
                if start + sentences_per_passage >= len(sentences):
                    break
                start += stride

        headings: list[tuple[int, str]] = []  # the open section path; carries over to the next page
        for page in self.pages:
            if not page.blocks:
                sentences = split_sentences(page.text)
                if sentences:
                    windows(page.number, sentences, sentences[0][:200])
                continue
            pending: list[str] = []

            def path() -> str:
                return " > ".join(text for _, text in headings)[:200]

            def flush() -> None:
                if pending:
                    windows(page.number, pending, path() or pending[0][:200])
                    pending.clear()

            for block in page.blocks:
                if block.kind == "heading":
                    flush()
                    level = block.level or 3
                    headings[:] = [h for h in headings if h[0] < level] + [(level, block.text)]
                elif block.kind == "table":
                    # One passage per row, labelled with the column headers and the section
                    # path. Whole-table passages made the extractive reader answer from the
                    # wrong row (evals/structure_eval.py: 3/12 correct vs 12/12 per row).
                    flush()
                    context = path() or "Table"
                    for row in (line for line in block.text.split("\n") if line.strip()):
                        add(page.number, row[:max_chars], context, (row[:max_chars],), "table")
                else:
                    pending.extend(split_sentences(clean_text(block.text)))
            flush()
        self._passages = passages
        return passages
