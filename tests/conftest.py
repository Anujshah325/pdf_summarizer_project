from __future__ import annotations

import os
from pathlib import Path

# Tests must never read or write the real LLM response cache.
os.environ["LLM_CACHE"] = "False"

import pytest

from evals import pdf_factory as pf
from evals.corpus import DOCUMENTS
from pdfsum.config import get_settings
from pdfsum.retrieval import tokenize
from pdfsum.summarizer import SummaryOutput

PROJECT = Path(__file__).resolve().parent.parent
needs_tesseract = pytest.mark.skipif(get_settings().tesseract_cmd is None, reason="Tesseract not installed")


class FakeSummarizer:
    """Stands in for the real model: returns the first sentence, records calls."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def summarize(self, text: str, length: str = "medium") -> SummaryOutput:
        self.calls.append((text, length))
        first = text.split(". ")[0].strip()
        return SummaryOutput(text=f"SUMMARY: {first}.", was_summarized=True, chunks=1, rounds=1)


class FakeTranslator:
    def __init__(self):
        self.calls: list[str] = []

    def translate(self, text: str) -> str:
        self.calls.append(text)
        return "The Valmont municipal library reopens on 4 March after renovation."


@pytest.fixture(scope="session")
def pdfs(tmp_path_factory) -> dict[str, Path]:
    """Every kind of test PDF, generated once per test session."""
    folder = tmp_path_factory.mktemp("pdfs")
    bike = DOCUMENTS["bikeshare_report"]
    native = pf.make_text_pdf(folder / "native.pdf", bike["title"], bike["body"])
    fr = DOCUMENTS["bibliotheque_fr"]
    french = pf.make_text_pdf(folder / "french.pdf", fr["title"], fr["body"])
    scanned = pf.make_scanned_pdf(native, folder / "scanned.pdf")
    return {
        "native": native,
        "french": french,
        "scanned": scanned,
        "mixed": pf.make_mixed_pdf(french, scanned, folder / "mixed.pdf"),
        "encrypted": pf.make_encrypted_pdf(native, folder / "encrypted.pdf"),
        "corrupted": pf.make_corrupted_pdf(folder / "corrupted.pdf"),
        "not_pdf": pf.make_not_a_pdf(folder / "not_pdf.pdf"),
        "blank": pf.make_blank_pdf(folder / "blank.pdf"),
        "many_pages": pf.make_many_pages_pdf(folder / "many.pdf", 5),
    }


class FakeEmbedder:
    """Bag-of-words vectors over a fixed vocabulary: a stand-in for a dense model."""

    key = "fake:bag-of-words"

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def encode(self, texts):
        import torch

        rows = []
        for text in texts:
            vector = torch.zeros(512)
            for token in tokenize(text.replace("Represent this sentence for searching relevant passages: ", "")):
                vector[self.vocab.setdefault(token, len(self.vocab) % 512)] += 1
            rows.append(torch.nn.functional.normalize(vector, dim=0))
        return torch.stack(rows)


class FakeVerifier:
    """Marks every sentence supported, citing page 1 when it has no citation,
    except sentences containing 'INVENTED', which are unsupported."""

    threshold = 0.5

    def __init__(self):
        self.calls = 0

    def verify(self, sentences, document):
        from pdfsum.verify import SUPPORTED, UNSUPPORTED, Verdict

        self.calls += 1
        out = []
        for s in sentences:
            if "INVENTED" in s.text:
                out.append(Verdict(s.text, UNSUPPORTED, list(s.pages), list(s.pages), 0.01, None))
            else:
                out.append(Verdict(s.text, SUPPORTED, list(s.pages) or [1], list(s.pages), 0.99, 1,
                                   action="kept" if s.pages else "cited"))
        return out


@pytest.fixture
def fake_models(monkeypatch, env_settings):
    """Replace model loading in the pipeline with fast fakes; no Gemini key."""
    env_settings(GEMINI_API_KEY=None)
    summarizer, translator, verifier = FakeSummarizer(), FakeTranslator(), FakeVerifier()
    monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: summarizer)
    monkeypatch.setattr("pdfsum.pipeline.get_translator", lambda: translator)
    monkeypatch.setattr("pdfsum.pipeline.get_verifier", lambda: verifier)
    return summarizer, translator


@pytest.fixture
def env_settings(monkeypatch):
    """Change environment-driven settings for one test."""

    def apply(**values):
        for key, value in values.items():
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, str(value))
        get_settings.cache_clear()

    yield apply
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def no_real_reader(request, monkeypatch):
    """Fast tests never load the real Q&A reader model: answers use the reranker fallback,
    unless a test installs a fake reader. Slow tests use the real one."""
    if request.node.get_closest_marker("slow"):
        return

    def unavailable():
        from pdfsum.errors import ModelLoadError

        raise ModelLoadError("reader disabled in fast tests")

    monkeypatch.setattr("pdfsum.reader.get_reader", unavailable)


@pytest.fixture(autouse=True)
def fake_embedder(request, monkeypatch):
    """Fast tests never load a real embedding model or call Gemini for embeddings: one shared
    bag-of-words embedder (shared, so passages and questions use the same vocabulary)."""
    if request.node.get_closest_marker("slow"):
        return None
    embedder = FakeEmbedder()
    monkeypatch.setattr("pdfsum.qa.get_embedder", lambda: embedder)
    monkeypatch.setattr("pdfsum.qa.embedder_for_key", lambda key: embedder)
    return embedder
