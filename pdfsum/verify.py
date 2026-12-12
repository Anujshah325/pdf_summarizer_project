"""Check every summary sentence against the document and repair or flag it.

For each sentence the verifier gathers evidence passages (those on the cited pages
plus the best lexical matches anywhere in the document) and asks a natural-language-
inference (NLI) model whether the evidence entails the sentence. Because NLI models
are weak at exact figures and names, an exact-match check on numbers, names and URLs
must also pass. Outcomes:

  supported      the cited pages entail the sentence
  misattributed  another page entails it: the citation is corrected
  unsupported    nothing in the document entails it, or the source sentence it restates
                 contradicts it

Aligned contradiction check: one passage read alone can seem to entail a false sentence
("the clinic will replace its telephone-only booking" -> "patients will not still be able
to book by phone") while the source sentence it restates says the opposite ("Patients
will still be able to book by phone"). So the closest source sentence (most of the same
content words, negations ignored) is tested for contradiction on its own. Contradiction
against *whole passages* is not used: NLI models label unrelated passages on the same
topic as contradictions (measured: "Electric bikes accounted for 35 percent of all
trips" -> "Riders made 410,000 trips" = 0.99 contradiction).
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import asdict, dataclass, field

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)
from .document import Document, Passage
from .entities import unsupported_mentions
from .errors import ModelLoadError
from .retrieval import BM25, tokenize

log = logging.getLogger(__name__)

SUPPORTED = "supported"
MISATTRIBUTED = "misattributed"
UNSUPPORTED = "unsupported"


_CLAUSE_SPLIT = re.compile(r";\s+|,?\s+(?:and|while|whereas|but)\s+(?=(?:the|a|an|it|they|its|their|this|[A-Z]))")


@dataclass
class DraftSentence:
    text: str
    pages: list[int] = field(default_factory=list)


@dataclass
class Verdict:
    text: str
    verdict: str
    pages: list[int]  # citations after repair
    cited_pages: list[int]  # citations the generator gave
    score: float  # best entailment probability found
    evidence_page: int | None = None
    evidence: str = ""
    missing: list[str] = field(default_factory=list)  # names/numbers not found in the evidence
    conflict: str = ""  # a passage that contradicts the sentence, if any
    action: str = "kept"  # kept, cited, recited, regenerated, dropped, flagged

    def to_dict(self) -> dict:
        return asdict(self)


class NLIScorer:
    """Probability that a premise entails a hypothesis, from a cross-encoder NLI model."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()
        try:
            from transformers import AutoModelForSequenceClassification

            from .hf import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(model_name)
            self.model = load_model(AutoModelForSequenceClassification, model_name).to(device)
        except Exception as exc:
            raise ModelLoadError(f"Could not load NLI model '{model_name}': {exc}") from exc
        labels = {int(i): str(name).lower() for i, name in self.model.config.id2label.items()}
        matches = [i for i, name in labels.items() if name.startswith("entail")]
        if not matches:
            raise ModelLoadError(f"'{model_name}' has no entailment label: {labels}")
        self.entail_index = matches[0]
        contra = [i for i, name in labels.items() if name.startswith("contradict")]
        self.contradiction_index = contra[0] if contra else None

    def probabilities(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[tuple[float, float]]:
        """(entailment, contradiction) probability for each (premise, hypothesis) pair."""
        import torch

        results: list[tuple[float, float]] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            inputs = self.tokenizer(
                [p for p, _ in batch], [h for _, h in batch],
                truncation="longest_first", max_length=512, padding=True, return_tensors="pt",
            ).to(self.device)
            with self._lock, torch.inference_mode():
                probs = torch.softmax(self.model(**inputs).logits, dim=-1)
            entail = probs[:, self.entail_index].tolist()
            contra = probs[:, self.contradiction_index].tolist() if self.contradiction_index is not None else [0.0] * len(batch)
            results.extend(zip(entail, contra))
        return results

    def entailment(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[float]:
        return [e for e, _ in self.probabilities(pairs, batch_size)]


class Verifier:
    def __init__(self, scorer: NLIScorer, threshold: float = 0.5, candidates: int = 6, max_cited: int = 8,
                 first_stage: int = 3, contradiction_threshold: float = 0.9):
        self.scorer = scorer
        self.threshold = threshold
        self.contradiction_threshold = contradiction_threshold
        self.align_overlap = 0.6  # share of the sentence's content words a source sentence must share
        self.candidates = candidates
        self.max_cited = max_cited
        self.first_stage = first_stage

    def verify(self, sentences: list[DraftSentence], document: Document) -> list[Verdict]:
        passages = document.passages()
        if not passages:
            return [Verdict(s.text, UNSUPPORTED, [], s.pages, 0.0) for s in sentences]
        index = BM25([p.contextual_text for p in passages])
        return [self._verify_one(sentence, passages, index, document) for sentence in sentences]

    def _score(self, sentence: str, evidence: list[tuple[list[int], str]]) -> list["Evidence"]:
        pairs = [(text, sentence) for _, text in evidence]
        if not pairs:
            return []
        if hasattr(self.scorer, "probabilities"):
            scores = self.scorer.probabilities(pairs)
        else:  # scorers that only report entailment
            scores = [(e, 0.0) for e in self.scorer.entailment(pairs)]
        return [Evidence(e, pages, text, c) for (pages, text), (e, c) in zip(evidence, scores)]

    def _aligned_conflict(self, sentence: DraftSentence, candidates: list[Passage]) -> Verdict | None:
        """Unsupported if the source sentence this one restates contradicts it."""
        words = set(tokenize(sentence.text))
        if len(words) < 3:
            return None
        aligned: dict[str, int] = {}
        for passage in candidates:
            for source in passage.sentences or (passage.text,):
                if len(words & set(tokenize(source))) / len(words) >= self.align_overlap:
                    aligned.setdefault(source, passage.page)
        if not aligned:
            return None
        pairs = [(source, sentence.text) for source in aligned]
        scores = (self.scorer.probabilities(pairs) if hasattr(self.scorer, "probabilities")
                  else [(e, 0.0) for e in self.scorer.entailment(pairs)])
        (source, page), (entail, contradiction) = max(zip(aligned.items(), scores), key=lambda z: z[1][1])
        if contradiction < self.contradiction_threshold:
            return None
        return Verdict(sentence.text, UNSUPPORTED, list(sentence.pages), list(sentence.pages), round(entail, 3),
                       page, source, conflict=f"contradicted by page {page} ({contradiction:.2f})")

    def _verify_one(self, sentence: DraftSentence, passages: list[Passage], index: BM25,
                    document: Document, depth: int = 0) -> Verdict:
        top = index.top(sentence.text, len(passages))
        ranked = [passages[i] for i in top] + [p for i, p in enumerate(passages) if i not in set(top)]
        cited = [p for p in ranked if p.page in sentence.pages][: self.max_cited]
        conflict = self._aligned_conflict(sentence, cited + ranked[: self.candidates])
        if conflict is not None:
            return conflict

        # Stage 1: the best few passages on the cited pages. Most sentences stop here.
        first = cited[: self.first_stage]
        scored = self._score(sentence.text, [([p.page], p.contextual_text) for p in first])
        verdict = self._decide(sentence, scored, document, final=False)
        if verdict is not None:
            return verdict

        # Stage 2: the remaining cited passages, the best matches anywhere, and the top two
        # combined (sentences often merge facts from two passages).
        seen = {p.index for p in first}
        more = [p for p in cited[self.first_stage :] if p.index not in seen]
        seen.update(p.index for p in more)
        more += [p for p in ranked[: self.candidates] if p.index not in seen]
        evidence = [([p.page], p.contextual_text) for p in more]
        top_two = sorted(ranked[:2], key=lambda p: p.index)
        if len(top_two) == 2:
            evidence.append(([top_two[0].page, top_two[1].page], " ".join(p.contextual_text for p in top_two)))
        # A sentence citing several pages may combine one fact from each: join the best
        # passage of every cited page into one premise.
        if len(set(sentence.pages)) > 1:
            best_per_page = []
            for number in sorted(set(sentence.pages))[:3]:
                match = next((p for p in cited if p.page == number), None)
                if match:
                    best_per_page.append(match)
            if len(best_per_page) > 1:
                evidence.append(([p.page for p in best_per_page], " ".join(p.contextual_text for p in best_per_page)))
        scored += self._score(sentence.text, evidence)
        verdict = self._decide(sentence, scored, document, final=True)
        if verdict.verdict == UNSUPPORTED and depth == 0:
            return self._decompose(sentence, verdict, passages, index, document) or verdict
        return verdict

    def _decompose(self, sentence: DraftSentence, verdict: Verdict, passages, index, document) -> Verdict | None:
        """Claim decomposition: a compound sentence is supported if each clause is.
        Only used after the whole sentence failed, so it can rescue, never condemn."""
        parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT.split(sentence.text)]
        parts = [p for p in parts if len(p.split()) >= 4]
        if len(parts) < 2:
            return None
        results = [self._verify_one(DraftSentence(part, sentence.pages), passages, index, document, depth=1)
                   for part in parts]
        if any(r.verdict == UNSUPPORTED for r in results):
            return None
        pages = sorted({p for r in results for p in r.pages})
        label = SUPPORTED if set(pages) <= set(sentence.pages) or not sentence.pages else MISATTRIBUTED
        return Verdict(sentence.text, label, pages, list(sentence.pages), round(min(r.score for r in results), 3),
                       results[0].evidence_page, " | ".join(r.evidence for r in results),
                       action="kept" if label == SUPPORTED and sentence.pages else ("cited" if not sentence.pages else "recited"))

    def _decide(self, sentence: DraftSentence, scored: list["Evidence"], document: Document,
                final: bool) -> Verdict | None:
        def missing_on(page_numbers: list[int]) -> list[str]:
            text = " ".join((document.page(n).text if document.page(n) else "") for n in sorted(set(page_numbers)))
            return unsupported_mentions(sentence.text, text)

        passing = sorted((e for e in scored if e.score >= self.threshold), key=lambda e: e.score, reverse=True)
        for e in passing:  # supported on the cited pages
            if set(e.pages) & set(sentence.pages) and not missing_on(sentence.pages + e.pages):
                # Cite where the evidence is, not every page cited: a summary part covering
                # pages 1-5 should not send the reader to an empty cover page.
                pages = sorted(set(e.pages) & set(sentence.pages))
                if missing_on(pages):  # the names/numbers need the wider set of pages
                    pages = list(sentence.pages)
                return Verdict(sentence.text, SUPPORTED, pages, list(sentence.pages),
                               round(e.score, 3), e.pages[0], e.text)
        if not final:
            return None
        for e in passing:  # supported elsewhere: fix the citation
            if not missing_on(e.pages):
                verdict = SUPPORTED if not sentence.pages else MISATTRIBUTED
                return Verdict(sentence.text, verdict, sorted(set(e.pages)), list(sentence.pages),
                               round(e.score, 3), e.pages[0], e.text,
                               action="cited" if not sentence.pages else "recited")
        best = max(scored, key=lambda e: e.score, default=None)
        reference = sentence.pages or (best.pages if best else [])
        return Verdict(
            sentence.text, UNSUPPORTED, list(sentence.pages), list(sentence.pages),
            round(best.score, 3) if best else 0.0, best.pages[0] if best else None,
            best.text if best else "", missing=missing_on(reference),
        )


@dataclass
class Evidence:
    score: float  # entailment probability
    pages: list[int]
    text: str
    contradiction: float = 0.0


_lock = threading.Lock()
_verifier: Verifier | None = None


def get_verifier() -> Verifier:
    global _verifier
    with _lock:
        if _verifier is None:
            settings = config.get_settings()
            if settings.cloud:  # Vertex AI Check Grounding instead of the local NLI model
                from .cloud import GroundingScorer

                scorer = GroundingScorer()
            else:
                scorer = NLIScorer(settings.verifier_model)
            _verifier = Verifier(scorer, threshold=settings.entail_threshold,
                                 contradiction_threshold=settings.contradiction_threshold)
        return _verifier
