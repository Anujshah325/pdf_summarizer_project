"""MODEL_MODE=cloud: Vertex AI Ranking / Check Grounding stand-ins, Gemini OCR and translation,
and no local model (or torch) anywhere."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pdfsum import cloud
from pdfsum.document import Document, Page
from pdfsum.llm import LLMError, LLMNotConfigured
from pdfsum.verify import SUPPORTED, UNSUPPORTED, DraftSentence, Verifier

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cloud_mode(env_settings):
    env_settings(MODEL_MODE="cloud", GOOGLE_CLOUD_PROJECT="demo-project", GEMINI_API_KEY="test-key",
                 ENTAIL_THRESHOLD=None)


@pytest.fixture
def calls(monkeypatch):
    """Record Discovery Engine calls and answer them from a handler the test sets."""
    log = {"calls": [], "handler": None}

    def fake_post(path, body, **kwargs):
        log["calls"].append((path, body))
        return log["handler"](path, body)

    monkeypatch.setattr(cloud, "_post", fake_post)
    return log


def test_ranking_reranker_keeps_input_order(calls):
    calls["handler"] = lambda path, body: {"records": [{"id": "1", "score": 0.9}, {"id": "0", "score": 0.2}]}
    scores = cloud.RankingReranker().score("Where does Anuj live?", ["Priya lives in Kochi.",
                                                                     "Anuj lives in Pune.", "Unrelated."])
    assert scores == [0.2, 0.9, 0.0]  # a record the API leaves out scores 0
    path, body = calls["calls"][0]
    assert path.startswith("rankingConfigs/default_ranking_config:rank")
    assert body["topN"] == 3 and [r["id"] for r in body["records"]] == ["0", "1", "2"]


def test_grounding_scorer_one_call_per_sentence(calls):
    def handler(path, body):
        assert path.startswith("groundingConfigs/")
        supported = "Pune" in body["answerCandidate"]
        return {"supportScore": 0.97 if supported else 0.01,
                "claims": [{"claimText": body["answerCandidate"], "citationIndices": [1] if supported else []}]}

    calls["handler"] = handler
    pairs = [("Priya lives in Kochi.", "Anuj lives in Pune."), ("Anuj lives in Pune.", "Anuj lives in Pune."),
             ("Anuj lives in Pune.", "Anuj was born on Mars.")]
    assert cloud.GroundingScorer().probabilities(pairs) == [(0.0, 0.0), (0.97, 0.0), (0.0, 0.0)]
    assert len(calls["calls"]) == 2  # two distinct sentences


def test_verifier_with_grounding_scorer(calls):
    calls["handler"] = lambda path, body: {
        "supportScore": 0.99 if "Pune" in body["answerCandidate"] else 0.0,
        "claims": [{"citationIndices": list(range(len(body["facts"])))}]}
    document = Document("d.pdf", [Page(1, "Anuj lives in Pune, near the old fort. He works as a teacher.", "native")])
    verdicts = Verifier(cloud.GroundingScorer(), threshold=0.6).verify(
        [DraftSentence("Anuj lives in Pune.", [1]), DraftSentence("Anuj lives on the Moon.", [1])], document)
    assert [v.verdict for v in verdicts] == [SUPPORTED, UNSUPPORTED]


def test_cloud_mode_swaps_every_local_model(cloud_mode):
    from pdfsum import pipeline, qa, verify

    assert isinstance(qa.get_reranker(), cloud.RankingReranker)
    verify._verifier = None
    try:
        assert isinstance(verify.get_verifier().scorer, cloud.GroundingScorer)
        assert verify.get_verifier().threshold == 0.6
    finally:
        verify._verifier = None
    pipeline._translator = pipeline._translator_error = None
    try:
        assert isinstance(pipeline.get_translator(), cloud.GeminiTranslator)
    finally:
        pipeline._translator = None
    with pytest.raises(LLMNotConfigured):
        pipeline.get_summarizer()
    assert qa.active_embedder_key().startswith("gemini:")


def test_cloud_mode_does_not_fall_back_to_local_embeddings(cloud_mode, monkeypatch):
    from pdfsum import qa

    class Failing:
        key = "gemini:gemini-embedding-2@768"

        def encode_passages(self, texts):
            raise LLMError("quota")

    monkeypatch.setattr(qa, "get_embedder", lambda: Failing())
    with pytest.raises(LLMError):
        qa.embed_passages(["text"])


def test_scanned_page_is_read_by_gemini_without_tesseract(env_settings, monkeypatch):
    from PIL import Image

    from pdfsum import extraction

    env_settings(GEMINI_API_KEY="test-key", TESSERACT_CMD=None)
    monkeypatch.setattr(extraction, "get_settings", lambda: type("S", (), {
        "tesseract_cmd": None, "gemini_api_key": "test-key"})())
    monkeypatch.setattr("pdfsum.sources._gemini_transcribe", lambda image: "Text read by Gemini.")
    assert extraction._ocr_image(Image.new("L", (10, 10)), "eng") == "Text read by Gemini."


def test_gemini_translator(monkeypatch):
    class Client:
        def generate(self, prompt, **kwargs):
            assert "Bonjour" in prompt
            return type("R", (), {"text": " Hello \n"})()

    assert cloud.GeminiTranslator(Client()).translate("Bonjour") == "Hello"
    assert cloud.GeminiTranslator(Client()).translate("  ") == "  "


def test_auth_prefers_adc_and_falls_back_to_gcloud(monkeypatch, env_settings):
    env_settings(GOOGLE_CLOUD_PROJECT="demo-project")
    import google.auth

    def no_adc(scopes=None):
        raise google.auth.exceptions.DefaultCredentialsError("none")

    monkeypatch.setattr(google.auth, "default", no_adc)
    auth = cloud._Auth()
    monkeypatch.setattr(auth, "_gcloud_token", lambda: "cli-token")
    assert auth.headers() == {"Authorization": "Bearer cli-token", "x-goog-user-project": "demo-project"}

    class Credentials:
        valid, token = True, "sa-token"

    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (Credentials(), "demo-project"))
    auth = cloud._Auth()
    assert auth.headers() == {"Authorization": "Bearer sa-token"}  # a service account needs no quota header


def test_cloud_server_never_imports_local_model_libraries(tmp_path):
    """Load the whole Django app and every cloud code path with torch, transformers and pytesseract
    made unimportable, as in the cloud image (which does not install them)."""
    script = """
import sys
for name in ("torch", "transformers", "pytesseract", "sentencepiece", "sacremoses"):
    sys.modules[name] = None  # any import of these now raises ImportError
import django
django.setup()
from django.urls import get_resolver
get_resolver().url_patterns
import summarizer_app.views, summarizer_app.jobs, summarizer_app.vectorstore, summarizer_app.agents
from pdfsum import pipeline, qa, verify, cloud, embeddings, extraction, sources
assert type(qa.get_reranker()).__name__ == "RankingReranker"
assert type(verify.get_verifier().scorer).__name__ == "GroundingScorer"
assert type(pipeline.get_translator()).__name__ == "GeminiTranslator"
vectors = embeddings.GeminiEmbedder("gemini-embedding-2", 4, client=type("C", (), {
    "embed": lambda self, texts, **k: [[1.0, 2.0, 2.0, 0.0] for _ in texts]})()).encode_passages(["a"])
index = qa.DenseIndex(type("E", (), {"encode_queries": lambda self, t: vectors})(), vectors)
assert index.rank("q") == [0]
print("cloud-ok")
"""
    env = {**os.environ, "MODEL_MODE": "cloud", "GOOGLE_CLOUD_PROJECT": "demo-project", "GEMINI_API_KEY": "k",
           "DJANGO_SETTINGS_MODULE": "pdf_summarizer_web_app.settings", "DJANGO_SECRET_KEY": "test",
           "DATABASE_URL": "", "PDFSUM_VAR_DIR": str(tmp_path)}
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=300)
    assert "cloud-ok" in result.stdout, result.stderr[-2000:]
