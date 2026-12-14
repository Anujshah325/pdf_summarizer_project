"""Document Q&A with fake models: retrieval fusion, local extraction, Gemini answers, abstention."""
from unittest import mock

import pytest

from evals.qa_cases import ANSWERABLE, UNANSWERABLE, digest_document
from evals.qa_eval import contains_answer, threshold_sweep
from pdfsum.qa import NOT_FOUND, Retriever, answer_question, reciprocal_rank_fusion
from pdfsum.retrieval import tokenize

from .conftest import FakeEmbedder, FakeVerifier


class FakeReranker:
    """Score = number of shared content words minus 1 (so no overlap is negative)."""

    def score(self, query, texts):
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(t))) - 1) for t in texts]


@pytest.fixture
def retriever():
    return Retriever(digest_document(), embedder=FakeEmbedder(), reranker=FakeReranker())


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]]))
    assert max(fused, key=fused.get) == 1  # ranked 1st and 2nd beats 3rd and 1st
    assert set(fused) == {1, 2, 3, 4}


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid+rerank"])
def test_every_mode_finds_a_keyword_question(mode):
    r = Retriever(digest_document(), mode=mode, embedder=FakeEmbedder(), reranker=FakeReranker())
    hits = r.search("Which company sponsors the bike share Harbor Credit Union?", k=3)
    assert hits[0].passage.page == 1


def test_local_answer_quotes_a_sentence_and_cites_its_page(retriever, env_settings):
    env_settings(GEMINI_API_KEY=None)
    answer = answer_question("How many undergraduate students were followed?", retriever=retriever)
    assert answer.answerable and answer.backend == "local"
    assert "312" in answer.answer and answer.citations[0]["page"] == 3
    assert answer.citations[0]["quote"] == answer.answer


def test_local_answer_abstains_below_threshold(retriever, env_settings):
    env_settings(GEMINI_API_KEY=None)
    answer = answer_question("Who is the chief executive?", retriever=retriever, threshold=5.0)
    assert not answer.answerable and answer.answer == NOT_FOUND and answer.citations == []


def test_empty_question_is_rejected(retriever):
    with pytest.raises(ValueError):
        answer_question("   ", retriever=retriever)


class FakeLLM:
    def __init__(self, data):
        self.data = data
        self.prompts = []

    def generate(self, prompt, *, schema=None, system=None, model=None, usage=None):
        self.prompts.append(prompt)
        return mock.Mock(data=self.data)


def test_gemini_answer_is_verified_and_cited(retriever):
    llm = FakeLLM({"answerable": True, "answer": "312 students", "claim": "The study followed 312 students.",
                   "citations": [1, 99]})
    answer = answer_question("How many students took part in the study?", retriever=retriever,
                             backend="gemini", llm_client=llm, verifier=FakeVerifier())
    assert answer.answerable and answer.answer == "312 students"
    assert "[1] (page" in llm.prompts[0]
    assert len(answer.citations) == 1  # citation 99 does not exist


def test_gemini_unverifiable_answer_is_withheld(retriever):
    llm = FakeLLM({"answerable": True, "answer": "400", "claim": "An INVENTED number of 400 students.",
                   "citations": [1]})
    answer = answer_question("How many students?", retriever=retriever, backend="gemini", llm_client=llm,
                             verifier=FakeVerifier())
    assert not answer.answerable and "could not be verified" in answer.reason


def test_gemini_can_decline(retriever):
    llm = FakeLLM({"answerable": False, "answer": "", "citations": []})
    answer = answer_question("Who is the CEO?", retriever=retriever, backend="gemini", llm_client=llm,
                             verifier=FakeVerifier())
    assert not answer.answerable and answer.answer == NOT_FOUND


def test_eval_helpers():
    assert contains_answer("They had 120 stations.", ["120"])
    assert not contains_answer("They had 1200 stations.", ["120"])
    assert not contains_answer("It is now open.", ["no"])  # whole words only
    rows = [{"answerable": True, "correct": True, "confidence": 1.0},
            {"answerable": False, "confidence": -3.0}]
    sweep = {s["threshold"]: s for s in threshold_sweep(rows, thresholds=(-4, 0))}
    assert sweep[-4]["abstention_rate"] == 0.0 and sweep[0]["abstention_rate"] == 1.0
    assert sweep[0]["accuracy"] == 1.0


def test_qa_cases_point_at_real_pages():
    document = digest_document()
    for question, page, golds, _ in ANSWERABLE:
        text = document.page(page).text
        assert any(contains_answer(text, [g]) for g in golds) or golds[0] in ("cannot", "not", "no"), question
    assert len(UNANSWERABLE) >= 5


class FakeReader:
    """Finds the first number in the best context; margin -5 when there is none."""

    def read(self, question, contexts):
        import re

        from pdfsum.reader import Span

        spans = []
        for i, context in enumerate(contexts):
            m = re.search(r"\b\d[\d,]*\b", context)
            spans.append(Span(i, m.group(0), m.start(), m.end(), 5.0) if m else Span(i, "x", 0, 1, -5.0))
        return sorted(spans, key=lambda s: s.margin, reverse=True)


def test_reader_answer_is_a_span_with_its_sentence_as_quote(retriever, env_settings, monkeypatch):
    env_settings(GEMINI_API_KEY=None)
    monkeypatch.setattr("pdfsum.reader.get_reader", lambda: FakeReader())
    answer = answer_question("How many undergraduate students were followed?", retriever=retriever)
    assert answer.answerable and answer.answer.isdigit()
    quote = answer.citations[0]["quote"]
    assert answer.answer in quote and quote.endswith(".") and len(quote) > len(answer.answer)


def test_reader_abstains_on_negative_margin(env_settings, monkeypatch):
    from pdfsum.document import Document

    env_settings(GEMINI_API_KEY=None)
    monkeypatch.setattr("pdfsum.reader.get_reader", lambda: FakeReader())
    doc = Document.from_texts("d", ["The clinic is friendly. Staff are kind and helpful to everyone."])
    r = Retriever(doc, embedder=FakeEmbedder(), reranker=FakeReranker())
    answer = answer_question("Is the clinic friendly to staff?", retriever=r)
    assert not answer.answerable and answer.reason == "the passages do not contain an answer"


# --- embedding profiles ------------------------------------------------------------------

class _CharTokenizer:
    """Token id = character code; pads with 0 and returns an attention mask, like HF tokenizers."""

    def __call__(self, texts, truncation, max_length, padding, return_tensors):
        import torch

        ids = [[ord(c) for c in t[:max_length]] or [1] for t in texts]
        width = max(len(i) for i in ids)
        return {"input_ids": torch.tensor([i + [0] * (width - len(i)) for i in ids]),
                "attention_mask": torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids])}


class _EchoModel:
    """hidden state of token t = [len(text) at CLS position..., t]: easy to check pooling by hand."""

    def __call__(self, input_ids, attention_mask):
        import types

        import torch

        lengths = attention_mask.sum(1, keepdim=True).float()
        hidden = torch.stack([lengths.expand_as(input_ids.float()), input_ids.float()], dim=-1)
        return types.SimpleNamespace(last_hidden_state=hidden)


def _embedder(profile):
    import threading

    from pdfsum.qa import Embedder

    e = Embedder.__new__(Embedder)
    e.tokenizer, e.model, e.profile, e.name, e._lock = _CharTokenizer(), _EchoModel(), profile, "fake", threading.Lock()
    return e


def test_embedder_keeps_input_order_when_batching_by_length():
    from pdfsum.qa import EmbeddingProfile

    texts = ["a" * 9, "b", "c" * 4, "d" * 2]
    vectors = _embedder(EmbeddingProfile("cls")).encode(texts, batch_size=2)
    lengths = [9, 1, 4, 2]
    for row, (text, n) in enumerate(zip(texts, lengths)):
        expected = torch_normalize([n, ord(text[0])])
        assert vectors[row].tolist() == pytest.approx(expected)


def torch_normalize(values):
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def test_mean_pooling_ignores_padding():
    from pdfsum.qa import EmbeddingProfile

    vectors = _embedder(EmbeddingProfile("mean")).encode(["ab", "abcd"], batch_size=2)
    # "ab" padded to 4 tokens: the mean must use only its 2 real tokens (a=97, b=98)
    assert vectors[0].tolist() == pytest.approx(torch_normalize([2, 97.5]))


def test_profiles_add_the_right_prefixes():
    from pdfsum.qa import EmbeddingProfile, embedding_profile

    seen = []
    e = _embedder(EmbeddingProfile("mean", "query: ", "passage: "))
    e.encode = lambda texts, batch_size=32: seen.extend(texts)
    e.encode_queries(["q"]), e.encode_passages(["p"])
    assert seen == ["query: q", "passage: p"]
    assert embedding_profile("BAAI/bge-base-en-v1.5").query_prefix.startswith("Represent this sentence")
    assert embedding_profile("intfloat/e5-base-v2").pooling == "mean"
    assert embedding_profile("some/unknown-model").query_prefix == ""
