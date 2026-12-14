"""Independent, model-based faithfulness and citation metrics for the evals.

The pipeline's own verifier uses MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli. Scoring
the systems with that same model would let a "+verify" system grade its own homework,
so the evals use a *different* NLI model (EVAL_NLI_MODEL, default
cross-encoder/nli-deberta-v3-small) with a simpler, SummaC-ZS-style procedure: a summary
sentence is supported if some source sentence, or pair of adjacent source sentences,
entails it. No entity check, no decomposition.

Why sentence-level premises: NLI models trained on single-sentence premises misread long
ones. Measured here: with the 3-sentence passage "Printed books ... can be returned for a
full refund ... E-books and audiobooks cannot be refunded once ... streamed", the small
model gave 0.01 entailment (and 0.97 contradiction) for the verbatim sentence "E-books and
audiobooks cannot be refunded once they have been downloaded or streamed".

Metrics per summary:
  nli_support_rate     share of sentences that some passage in the document entails
  citation_precision   share of cited sentences that their cited pages entail
  citation_rate        share of sentences that carry at least one page citation
"""
from __future__ import annotations

import os
from functools import lru_cache

from pdfsum.document import Document, Page
from pdfsum.retrieval import BM25

EVAL_NLI_MODEL = os.environ.get("EVAL_NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
THRESHOLD = 0.5
TOP_K = 5


@lru_cache(maxsize=1)
def _scorer():
    from pdfsum.verify import NLIScorer

    return NLIScorer(EVAL_NLI_MODEL)


def document_from_result(result) -> tuple[Document | None, bool]:
    """The English document the summary is judged against, and whether its page numbers
    match the PDF's (a translated document is checked as one block of text)."""
    if result.translated_text:
        return Document.from_texts(result.source_name, [result.translated_text]), False
    if result.language not in ("en", "unknown"):
        return None, False
    pages = [Page(p["number"], p["text"], p["method"]) for p in result.pages]
    return Document(result.source_name, pages), True


def score_sentences(sentences: list[dict], document: Document, pages_known: bool, scorer=None) -> dict:
    """sentences: [{"text", "pages"}]. Returns the three rates and per-sentence details."""
    scorer = scorer or _scorer()
    passages = document.passages()
    if not sentences or not passages:
        return {"nli_support_rate": None, "citation_precision": None, "citation_rate": None, "details": []}
    index = BM25([p.contextual_text for p in passages])
    details = []
    for sentence in sentences:
        text, cited = sentence["text"], [n for n in sentence.get("pages") or []]
        top = [passages[i] for i in index.top(text, TOP_K)]
        on_cited = [p for p in passages if p.page in cited] if pages_known else []
        units = premise_units(top + on_cited)
        scores = scorer.entailment([(premise, text) for premise, _ in units]) if units else []
        best = max(scores, default=0.0)
        cited_scores = [score for (_, page), score in zip(units, scores) if page in cited] if pages_known else []
        details.append({
            "text": text, "pages": cited, "support": round(best, 3),
            "cited_support": round(max(cited_scores), 3) if cited_scores else None,
        })

    supported = [d["support"] >= THRESHOLD for d in details]
    cited = [d for d in details if d["pages"]]
    with_cited_score = [d for d in cited if d["cited_support"] is not None]
    return {
        "nli_support_rate": round(sum(supported) / len(details), 4),
        "citation_rate": round(len(cited) / len(details), 4) if pages_known else None,
        "citation_precision": (round(sum(d["cited_support"] >= THRESHOLD for d in with_cited_score)
                                     / len(with_cited_score), 4) if with_cited_score else None),
        "details": details,
    }


def premise_units(passages) -> list[tuple[str, int]]:
    """Each source sentence and each adjacent pair, with its page, without duplicates."""
    units: dict[str, int] = {}
    for passage in passages:
        sentences = list(passage.sentences) or [passage.text]
        for i, sentence in enumerate(sentences):
            units.setdefault(sentence, passage.page)
            if i + 1 < len(sentences):
                units.setdefault(f"{sentence} {sentences[i + 1]}", passage.page)
    return list(units.items())


def citation_page_accuracy(sentences: list[dict], key_points: list[list[str]],
                           key_point_pages: list[int]) -> float | None:
    """For every key point a sentence states, does that sentence cite the page the fact is on?
    Ground truth comes from the multi-page eval document, so no model is involved."""
    hits = total = 0
    for point, page in zip(key_points, key_point_pages):
        for sentence in sentences:
            lowered = sentence["text"].lower()
            if all(term.lower() in lowered for term in point):
                total += 1
                hits += page in (sentence.get("pages") or [])
                break
    return round(hits / total, 4) if total else None
