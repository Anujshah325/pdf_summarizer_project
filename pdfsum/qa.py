"""Ask a question about a PDF and get an answer that cites its pages, or an honest "not found".

    retrieve:  BM25 (keywords) + dense embeddings (meaning), fused with reciprocal rank
               fusion, then re-ordered by a cross-encoder reranker
    answer:    gemini  -> the LLM answers from numbered passages and cites them; the answer
                          is restated as a self-contained claim and NLI-verified against
                          the cited pages; unsupported answers are withheld
               local   -> extractive: a SQuAD 2.0 reader picks the answer span in the top
                          passages, or says "no answer" (span score minus null score below
                          ABSTAIN_SCORE); the sentence holding the span is the citation
    abstain:   when retrieval finds nothing relevant, the LLM says the document does not
               answer, or verification fails
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)
from .chunking import split_sentences
from .document import Document, Passage
from .errors import ModelLoadError
from .llm import LLMUsage
from .retrieval import BM25

log = logging.getLogger(__name__)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge v1.5 query instruction
RRF_K = 60
ABSTAIN_SCORE = 0.0  # reader margin (best span - null answer); below it the reader abstains
MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")


# --- models ----------------------------------------------------------------------------

class Embedder:
    """Sentence embeddings (CLS pooling, L2-normalised), as bge models are trained."""

    def __init__(self, model_name: str):
        try:
            from transformers import AutoModel

            from .hf import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(model_name)
            self.model = load_model(AutoModel, model_name)
        except Exception as exc:
            raise ModelLoadError(f"Could not load embedding model '{model_name}': {exc}") from exc
        self._lock = threading.Lock()

    def encode(self, texts: list[str], batch_size: int = 32):
        import torch

        chunks = []
        for start in range(0, len(texts), batch_size):
            inputs = self.tokenizer(texts[start : start + batch_size], truncation=True, max_length=512,
                                    padding=True, return_tensors="pt")
            with self._lock, torch.inference_mode():
                cls = self.model(**inputs).last_hidden_state[:, 0]
            chunks.append(torch.nn.functional.normalize(cls, dim=-1))
        return torch.cat(chunks) if chunks else torch.empty(0)


class Reranker:
    """Cross-encoder relevance score for (query, passage) pairs; higher is more relevant."""

    def __init__(self, model_name: str):
        try:
            from transformers import AutoModelForSequenceClassification

            from .hf import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(model_name)
            self.model = load_model(AutoModelForSequenceClassification, model_name)
        except Exception as exc:
            raise ModelLoadError(f"Could not load reranker '{model_name}': {exc}") from exc
        self._lock = threading.Lock()

    def score(self, query: str, texts: list[str], batch_size: int = 32) -> list[float]:
        import torch

        scores: list[float] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer([query] * len(batch), batch, truncation="only_second", max_length=512,
                                    padding=True, return_tensors="pt")
            with self._lock, torch.inference_mode():
                scores.extend(self.model(**inputs).logits[:, 0].tolist())
        return scores


_models_lock = threading.Lock()
_embedder: Embedder | None = None
_reranker: Reranker | None = None


def get_embedder() -> Embedder:
    global _embedder
    with _models_lock:
        if _embedder is None:
            _embedder = Embedder(config.get_settings().embedding_model)
        return _embedder


def get_reranker() -> Reranker:
    global _reranker
    with _models_lock:
        if _reranker is None:
            _reranker = Reranker(config.get_settings().reranker_model)
        return _reranker


# --- retrieval -------------------------------------------------------------------------

@dataclass
class Hit:
    passage: Passage
    score: float  # fused score, or the reranker score after reranking
    ranks: dict = field(default_factory=dict)  # rank in each retriever, for analysis


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge ranked lists of ids: score(id) = sum over lists of 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)


class Retriever:
    """Index of one document's passages. Build once per document, then search many times."""

    def __init__(self, document: Document, *, mode: str = "hybrid+rerank", embedder=None, reranker=None,
                 pool: int = 20):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.document = document
        self.mode = mode
        self.pool = pool
        self.passages = document.passages()
        texts = [p.contextual_text for p in self.passages]
        self.bm25 = BM25(texts)
        self.embedder = self.vectors = None
        if mode != "bm25" and self.passages:
            self.embedder = embedder or get_embedder()
            self.vectors = self.embedder.encode(texts)
        self.reranker = (reranker or get_reranker()) if mode == "hybrid+rerank" else None

    def _dense_ranking(self, query: str) -> list[int]:
        query_vector = self.embedder.encode([QUERY_PREFIX + query])[0]
        similarities = (self.vectors @ query_vector).tolist()
        return sorted(range(len(similarities)), key=lambda i: similarities[i], reverse=True)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not self.passages:
            return []
        lexical = self.bm25.top(query, len(self.passages)) if self.mode != "dense" else []
        dense = self._dense_ranking(query) if self.mode != "bm25" else []
        if self.mode == "bm25":
            fused = [(i, 1.0 / (RRF_K + r)) for r, i in enumerate(lexical, start=1)]
        elif self.mode == "dense":
            fused = [(i, 1.0 / (RRF_K + r)) for r, i in enumerate(dense, start=1)]
        else:
            fused = reciprocal_rank_fusion([lexical, dense])
        lexical_rank = {i: r for r, i in enumerate(lexical, start=1)}
        dense_rank = {i: r for r, i in enumerate(dense, start=1)}
        hits = [Hit(self.passages[i], score, {"bm25": lexical_rank.get(i), "dense": dense_rank.get(i)})
                for i, score in fused[: self.pool]]
        if self.reranker and hits:
            scores = self.reranker.score(query, [h.passage.contextual_text for h in hits])
            for position, (hit, score) in enumerate(zip(hits, scores), start=1):
                hit.ranks["fused"] = position
                hit.score = score
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


# --- answering -------------------------------------------------------------------------

ANSWER_PROMPT = """Answer the QUESTION using only the numbered PASSAGES from one document.
- If the passages do not contain the answer, set "answerable" to false and leave "answer" empty.
  Do not guess and do not use outside knowledge.
- Otherwise give a short, direct answer, list the numbers of the passages that support it in
  "citations", and restate the answer as one complete, self-contained sentence in "claim"
  (for example, question "How many members?" -> claim "The service had 18,200 annual members.").

QUESTION: {question}

PASSAGES:
{passages}
"""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "claim": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answerable", "answer", "citations"],
}


@dataclass
class Answer:
    question: str
    answer: str
    answerable: bool
    citations: list[dict]  # [{page, quote}]
    backend: str
    confidence: float | None = None  # reranker score (local) or verifier entailment (gemini)
    reason: str = ""  # why the system abstained
    retrieved: list[dict] = field(default_factory=list)  # [{page, score}] top passages, for evals
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


NOT_FOUND = "The document does not appear to answer this question."


def _retrieved(hits: list[Hit]) -> list[dict]:
    return [{"page": h.passage.page, "index": h.passage.index, "score": round(h.score, 4)} for h in hits]


def _quote_for(passage: Passage, span: str) -> str:
    """The sentence of the passage that contains the answer span."""
    for sentence in passage.sentences or (passage.text,):
        if span in sentence:
            return sentence
    return passage.context if span in passage.context else passage.text


def _answer_reader(question: str, hits: list[Hit], reader, threshold: float) -> Answer:
    """Extractive span with a learned no-answer option (SQuAD 2.0 reader)."""
    spans = reader.read(question, [h.passage.contextual_text for h in hits])
    if not spans or not spans[0].text:
        return Answer(question, NOT_FOUND, False, [], "local", None, "no relevant passages", _retrieved(hits))
    best = spans[0]
    if best.margin < threshold:
        return Answer(question, NOT_FOUND, False, [], "local", round(best.margin, 3),
                      "the passages do not contain an answer", _retrieved(hits))
    passage = hits[best.context].passage
    return Answer(question, best.text, True, [{"page": passage.page, "quote": _quote_for(passage, best.text)}],
                  "local", round(best.margin, 3), "", _retrieved(hits))


def _answer_local(question: str, hits: list[Hit], reranker, threshold: float) -> Answer:
    """Fallback when the reader cannot load: quote the sentence the reranker scores highest."""
    candidates: list[tuple[str, int]] = []
    for hit in hits:
        for sentence in hit.passage.sentences or split_sentences(hit.passage.text):
            if len(sentence.split()) >= 4 and (sentence, hit.passage.page) not in candidates:
                candidates.append((sentence, hit.passage.page))
    if not candidates:
        return Answer(question, NOT_FOUND, False, [], "local", None, "no relevant passages", _retrieved(hits))
    scores = reranker.score(question, [s for s, _ in candidates])
    best = max(range(len(candidates)), key=lambda i: scores[i])
    sentence, page = candidates[best]
    if scores[best] < threshold:
        return Answer(question, NOT_FOUND, False, [], "local", round(scores[best], 3),
                      "no sentence is relevant enough", _retrieved(hits))
    return Answer(question, sentence, True, [{"page": page, "quote": sentence}], "local",
                  round(scores[best], 3), "", _retrieved(hits))


def _answer_gemini(question: str, hits: list[Hit], document: Document, client, verifier,
                   usage: LLMUsage) -> Answer:
    numbered = "\n\n".join(f"[{n}] (page {h.passage.page}) {h.passage.text}" for n, h in enumerate(hits, start=1))
    reply = client.generate(ANSWER_PROMPT.format(question=question, passages=numbered), schema=ANSWER_SCHEMA,
                            usage=usage)
    data = reply.data
    cited = [hits[n - 1] for n in dict.fromkeys(data.get("citations") or []) if 1 <= n <= len(hits)]
    answer = (data.get("answer") or "").strip()
    if not data.get("answerable") or not answer:
        return Answer(question, NOT_FOUND, False, [], "gemini", None, "the passages do not contain the answer",
                      _retrieved(hits))
    if not cited:
        return Answer(question, NOT_FOUND, False, [], "gemini", None, "the answer cited no passage",
                      _retrieved(hits))
    citations = [{"page": h.passage.page, "quote": h.passage.text} for h in cited]
    confidence = None
    if verifier is not None:
        from .verify import UNSUPPORTED, DraftSentence

        claim = (data.get("claim") or "").strip() or f"{question} {answer}"
        verdict = verifier.verify([DraftSentence(claim, sorted({h.passage.page for h in cited}))], document)[0]
        confidence = verdict.score
        if verdict.verdict == UNSUPPORTED:
            return Answer(question, NOT_FOUND, False, [], "gemini", confidence,
                          f"the drafted answer ({answer!r}) could not be verified against the document",
                          _retrieved(hits))
        citations = [{"page": p, "quote": next((h.passage.text for h in cited if h.passage.page == p),
                                               verdict.evidence)} for p in verdict.pages]
    return Answer(question, answer, True, citations, "gemini", confidence, "", _retrieved(hits))


def answer_question(question: str, document: Document | None = None, *, retriever: Retriever | None = None,
                    backend: str | None = None, k: int = 5, verify: bool = True, llm_client=None,
                    verifier=None, threshold: float = ABSTAIN_SCORE) -> Answer:
    """Answer from the document, citing pages, or abstain. backend: auto, local or gemini."""
    from .pipeline import resolve_backend

    question = " ".join(question.split())
    if not question:
        raise ValueError("Please type a question.")
    started = time.perf_counter()
    retriever = retriever or Retriever(document)
    document = retriever.document
    hits = retriever.search(question, k=k)
    usage = LLMUsage()
    name = resolve_backend(backend)
    if not hits:
        result = Answer(question, NOT_FOUND, False, [], name, None, "no relevant passages")
    elif name == "gemini":
        from .llm import get_client
        from .pipeline import get_verifier

        client = llm_client or get_client()
        result = _answer_gemini(question, hits, document, client,
                                (verifier or get_verifier()) if verify else None, usage)
    else:
        try:
            from .reader import get_reader

            reader = get_reader()
        except ModelLoadError as exc:
            log.warning("Reader unavailable, using the reranker fallback: %s", exc)
            reader = None
        if reader is not None:
            result = _answer_reader(question, hits, reader, threshold)
        else:
            result = _answer_local(question, hits, retriever.reranker or get_reranker(), threshold)
    result.usage = usage.to_dict()
    result.seconds = round(time.perf_counter() - started, 3)
    return result
