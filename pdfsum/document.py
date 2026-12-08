"""A cleaned, page-aware view of a PDF, used for citations, verification and retrieval."""
from __future__ import annotations

from dataclasses import dataclass

from .chunking import split_sentences
from .extraction import ExtractionResult
from .textclean import clean_text


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as printed in citations
    text: str
    method: str  # "native" or "ocr"


@dataclass(frozen=True)
class Passage:
    """A few consecutive sentences from one page: the unit of evidence and retrieval."""

    page: int
    index: int  # position within the document
    text: str
    context: str = ""  # the page's opening sentence (usually its heading or topic)
    sentences: tuple[str, ...] = ()  # the sentences joined in text (a heading has no full stop)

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
        pages = [Page(p.number, clean_text(p.text), p.method) for p in extraction.pages]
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
        """Overlapping windows of sentences, never crossing a page boundary."""
        if self._passages is not None:
            return self._passages
        passages: list[Passage] = []
        for page in self.pages:
            sentences = split_sentences(page.text)
            if not sentences:
                continue
            context = sentences[0][:200]
            start = 0
            while True:
                group = tuple(sentences[start : start + sentences_per_passage])
                window = " ".join(group)[:max_chars]
                passages.append(Passage(page.number, len(passages), window, context, group))
                if start + sentences_per_passage >= len(sentences):
                    break
                start += stride
        self._passages = passages
        return passages
