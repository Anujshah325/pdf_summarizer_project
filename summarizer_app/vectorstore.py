"""Persistent passage embeddings for document Q&A (the Chunk table).

index_summary()  embeds a finished summary's passages once (at upload) and stores them.
retriever_for()  builds a Retriever whose dense search reads the stored vectors:
                 on PostgreSQL the ranking runs in the database (pgvector cosine distance,
                 exact, over this document's chunks only); on SQLite the stored vectors
                 are loaded and ranked in memory. Nothing is re-embedded after a restart.

Stored chunks are re-made when they no longer match the document (different passage
texts) or their embedder cannot be used any more (e.g. Gemini vectors, but the API key
was removed): a query must be embedded by the same model as the passages.
"""
from __future__ import annotations

import logging

from django.db import connection, transaction

from pdfsum.document import Document, Page
from pdfsum import qa

from .models import Chunk, Summary

log = logging.getLogger(__name__)


def document_for(record: Summary) -> Document:
    # Q&A models read English: a translated document is searched through its English pages.
    from pdfsum.structure import Block

    return Document(record.original_filename, [
        Page(p["number"], p.get("english") or p["text"], p["method"],
             () if p.get("english") else tuple(Block.from_dict(b) for b in p.get("blocks") or ()))
        for p in record.pages])


class PgDenseIndex:
    """rank() via pgvector: ORDER BY embedding <=> query, restricted to one summary."""

    def __init__(self, summary_id, embedder, key: str):
        self.summary_id = summary_id
        self.embedder = embedder
        self.key = key

    def rank(self, query: str) -> list[int]:
        from pgvector.django import CosineDistance

        vector = qa.encode_query(self.embedder, query).tolist()
        return list(Chunk.objects.filter(summary_id=self.summary_id, embedder=self.key)
                    .annotate(distance=CosineDistance("embedding", vector))
                    .order_by("distance", "index").values_list("index", flat=True))


def _questions(record: Summary, document: Document) -> dict[int, list[str]]:
    """Generated questions per passage, when Gemini is configured and generation is on."""
    from pdfsum.config import get_settings
    from pdfsum.llm import LLMError, get_client
    from pdfsum.questions import generate_questions

    settings = get_settings()
    if settings.question_generation == "off" or not settings.gemini_api_key:
        return {}
    try:
        return generate_questions(document.passages(), get_client(), name=record.original_filename)
    except LLMError as exc:
        log.warning("Question generation failed for %s: %s", record.pk, exc)
        return {}


def _store(record: Summary, document: Document):
    """Embed the document's passages (with their generated questions) and replace the
    summary's chunks. Returns (embedder, key)."""
    from pdfsum.questions import augmented_text

    passages = document.passages()
    texts = [p.contextual_text for p in passages]
    questions = _questions(record, document)
    embedder, vectors = qa.embed_passages([augmented_text(t, questions.get(i, [])) for i, t in enumerate(texts)])
    key = getattr(embedder, "key", "unknown")
    rows = [Chunk(summary=record, index=i, page=p.page, text=t, embedder=key, embedding=v.tolist(),
                  questions=questions.get(i, []))
            for i, (p, t, v) in enumerate(zip(passages, texts, vectors))]
    with transaction.atomic():
        Chunk.objects.filter(summary=record).delete()
        Chunk.objects.bulk_create(rows, batch_size=500)
    return embedder, key


def index_summary(record: Summary) -> int:
    """Store embeddings for a finished summary. Returns the number of chunks."""
    if not record.pages:
        return 0
    document = document_for(record)
    if not document.passages():
        return 0
    _store(record, document)
    return len(document.passages())


def _usable(key: str):
    try:
        embedder = qa.embedder_for_key(key)
    except Exception as exc:  # model gone or unknown key
        log.warning("Stored embedder %s cannot be loaded (%s); re-indexing.", key, exc)
        return None
    if key.startswith("gemini:"):
        from pdfsum.config import get_settings

        if not get_settings().gemini_api_key:
            return None
    return embedder


def retriever_for(record: Summary, **kwargs) -> qa.Retriever:
    document = document_for(record)
    passages = document.passages()
    texts = [p.contextual_text for p in passages]
    stored = list(Chunk.objects.filter(summary=record).order_by("index").values_list("text", "embedder"))
    keys = {key for _, key in stored}
    embedder = None
    if stored and len(keys) == 1 and [t for t, _ in stored] == texts:
        key = keys.pop()
        embedder = _usable(key)
    if embedder is None:
        if passages:
            embedder, key = _store(record, document)
        else:
            return qa.Retriever(document, **kwargs)
    if connection.vendor == "postgresql":
        dense = PgDenseIndex(record.pk, embedder, key)
    else:
        import torch

        vectors = Chunk.objects.filter(summary=record).order_by("index").values_list("embedding", flat=True)
        dense = qa.DenseIndex(embedder, torch.tensor([list(v) for v in vectors], dtype=torch.float32))
    return qa.Retriever(document, dense_index=dense, **kwargs)


def suggested_questions(record: Summary, limit: int = 4) -> list[str]:
    """A few generated questions spread over the document (one per page, in page order)."""
    seen_pages: set[int] = set()
    picks: list[str] = []
    for page, questions in Chunk.objects.filter(summary=record).order_by("index").values_list("page", "questions"):
        if questions and page not in seen_pages:
            seen_pages.add(page)
            picks.append(questions[0])
    if len(picks) > limit:  # spread over the document rather than the first pages
        step = len(picks) / limit
        picks = [picks[int(i * step)] for i in range(limit)]
    return picks
