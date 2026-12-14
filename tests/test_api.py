"""The JSON API that the React frontend calls."""
import json
import re
import uuid
from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
from django.urls import reverse

from summarizer_app.models import Summary

pytestmark = pytest.mark.django_db

KEY = "k" * 40
OTHER_KEY = "o" * 40


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    """Rate limits are counted per client key in the cache; every test starts at zero."""
    from django.core.cache import cache

    cache.clear()


@pytest.fixture
def client():
    """A browser with its own client key, as the frontend sends it."""
    return Client(HTTP_X_CLIENT_KEY=KEY)


@pytest.fixture
def stranger():
    return Client(HTTP_X_CLIENT_KEY=OTHER_KEY)


def upload(client, path, length="medium", name=None, **fields):
    with open(path, "rb") as fh:
        return client.post(reverse("summaries"), {
            "file": SimpleUploadedFile(name or path.name, fh.read(), content_type="application/pdf"),
            "length": length, **fields,
        })


def url(name, record, *args):
    return reverse(name, args=[record.pk, *args])


@pytest.fixture
def done_summary(client, pdfs, fake_models):
    response = upload(client, pdfs["native"], length="short")
    assert response.status_code == 201
    return Summary.objects.get()


class TestService:
    def test_health_and_index(self, db):
        assert Client().get(reverse("health")).json() == {"status": "ok"}
        assert Client().get("/").json()["api"] == "/api/"

    def test_config_needs_no_key(self, db):
        data = Client().get(reverse("config")).json()
        assert data["lengths"] == ["short", "medium", "detailed"] or set(data["lengths"]) == {"short", "medium", "detailed"}
        assert data["gemini_enabled"] is False and data["client_key_header"] == "X-Client-Key"
        assert data["max_upload_mb"] > 0 and data["max_question_chars"] == 500

    @pytest.mark.parametrize("key", [None, "", "short", "x" * 31, "bad key with spaces and more than 32 chars", "é" * 40])
    def test_missing_or_bad_client_key_is_401(self, db, key):
        headers = {} if key is None else {"HTTP_X_CLIENT_KEY": key}
        response = Client(**headers).get(reverse("summaries"))
        assert response.status_code == 401 and response.json()["code"] == "no_client_key"

    def test_wrong_method_is_json_405(self, client):
        response = client.delete(reverse("summaries"))
        assert response.status_code == 405 and response["Allow"] == "GET, POST"
        assert response.json()["code"] == "method_not_allowed"

    def test_cors_allows_the_frontend_origin_only(self, client):
        allowed = client.options(reverse("summaries"), HTTP_ORIGIN="http://localhost:5173",
                                 HTTP_ACCESS_CONTROL_REQUEST_METHOD="POST",
                                 HTTP_ACCESS_CONTROL_REQUEST_HEADERS="x-client-key")
        assert allowed["Access-Control-Allow-Origin"] == "http://localhost:5173"
        assert "x-client-key" in allowed["Access-Control-Allow-Headers"]
        denied = client.get(reverse("summaries"), HTTP_ORIGIN="https://evil.example")
        assert "Access-Control-Allow-Origin" not in denied

    def test_no_csrf_token_needed(self, pdfs, fake_models):
        strict = Client(enforce_csrf_checks=True, HTTP_X_CLIENT_KEY=KEY)
        assert upload(strict, pdfs["native"]).status_code == 201


class TestUpload:
    def test_no_file(self, client):
        response = client.post(reverse("summaries"), {})
        assert response.status_code == 400 and "Please choose a file" in response.json()["error"]

    def test_wrong_extension(self, client, pdfs):
        response = upload(client, pdfs["native"], name="notes.txt")
        assert response.status_code == 400 and "Supported files: PDF, Word" in response.json()["error"]

    def test_fake_pdf_content(self, client, pdfs):
        response = upload(client, pdfs["not_pdf"])
        assert response.status_code == 400 and "not a valid PDF file" in response.json()["error"]

    def test_pdf_renamed_to_docx_is_rejected(self, client, pdfs):
        response = upload(client, pdfs["native"], name="report.docx")
        assert response.status_code == 400 and response.json()["code"] == "unsupported_file"

    def test_too_large(self, client, pdfs, settings):
        settings.PDFSUM_MAX_UPLOAD_MB = 0
        assert upload(client, pdfs["native"]).status_code == 413

    def test_gemini_choice_without_key_is_rejected(self, client, pdfs, fake_models):
        response = upload(client, pdfs["native"], backend="gemini")
        assert response.status_code == 400 and "Gemini is not configured" in response.json()["error"]
        assert not Summary.objects.exists()

    def test_cloud_server_offers_no_local_model(self, client, pdfs, env_settings):
        env_settings(MODEL_MODE="cloud", GEMINI_API_KEY="test-key")
        data = Client().get(reverse("config")).json()
        assert "local" not in data["backends"] and data["model_mode"] == "cloud"
        response = upload(client, pdfs["native"], backend="local")
        assert response.status_code == 400 and response.json()["code"] == "local_off"
        assert not Summary.objects.exists()

    def test_successful_upload_flow(self, client, pdfs, fake_models):
        created = upload(client, pdfs["native"], length="short").json()
        assert created["status"] == "done" and created["filename"] == "native.pdf"  # tests run jobs inline
        record = Summary.objects.get()
        assert record.owner and record.owner != KEY  # only the hash is stored

        data = client.get(url("summary_detail", record)).json()
        assert data["summary"].startswith("SUMMARY: Riverton Bike Share")
        assert data["page_count"] == 1 and data["language"] == "en" and data["finished"] is True
        assert data["has_pages"] is True and "extracted_text" not in data

        download = client.get(url("summary_download", record))
        assert download["Content-Disposition"] == 'attachment; filename="native_summary.txt"'
        assert download.content.decode().startswith("SUMMARY:")

        history = client.get(reverse("summaries")).json()["results"]
        assert [h["filename"] for h in history] == ["native.pdf"] and "summary" not in history[0]

    def test_citations_verification_and_pages(self, client, done_summary):
        data = client.get(url("summary_detail", done_summary)).json()
        assert data["backend"] == "local" and data["sentences"][0]["pages"] == [1]
        assert data["verification"]["checked"] == 1 and data["verification"]["supported"] == 1
        page = client.get(url("page_text", done_summary, 1)).json()
        assert page["number"] == 1 and "410,000" in page["text"] and page["translated"] is False
        assert client.get(url("page_text", done_summary, 9)).status_code == 404
        assert client.get(url("summary_download", done_summary)).content.decode().rstrip().endswith("[p. 1]")

    def test_flagged_sentences_are_reported(self, client, pdfs, fake_models, monkeypatch):
        class Inventor:
            def summarize(self, text, length="medium"):
                from pdfsum.summarizer import SummaryOutput

                return SummaryOutput("An INVENTED claim.", True, 1, 1)

        monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: Inventor())
        data = upload(client, pdfs["native"]).json()
        # Local backend drops unsupported sentences; when nothing is left it shows them flagged.
        assert data["sentences"][0]["action"] == "flagged" and data["verification"]["flagged"] == 1

    def test_upload_is_deleted_after_processing(self, client, pdfs, fake_models, settings):
        before = set(settings.PDFSUM_UPLOAD_DIR.glob("*.pdf"))
        upload(client, pdfs["native"])
        assert set(settings.PDFSUM_UPLOAD_DIR.glob("*.pdf")) == before

    def test_failed_pdf_reports_error(self, client, pdfs, fake_models):
        data = upload(client, pdfs["encrypted"]).json()
        assert data["status"] == "failed" and data["error"]["code"] == "encrypted"
        # The message names the user's file, never the random name it is stored under.
        assert "'encrypted.pdf' is password-protected" in data["error"]["message"]
        assert not re.search(r"[0-9a-f]{32}\.pdf", data["error"]["message"])
        assert client.get(reverse("summary_download", args=[data["id"]])).status_code == 409

    def test_unexpected_exception_is_contained(self, client, pdfs, fake_models, monkeypatch):
        class Boom:
            def summarize(self, text, length="medium"):
                raise RuntimeError("model exploded")

        monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: Boom())
        data = upload(client, pdfs["native"]).json()
        assert data["status"] == "failed" and data["error"]["code"] == "internal"
        assert "model exploded" not in data["error"]["message"]

    def test_other_clients_cannot_see_a_summary(self, done_summary, stranger):
        for name in ("summary_detail", "summary_download"):
            assert stranger.get(url(name, done_summary)).status_code == 404
        assert stranger.get(url("page_text", done_summary, 1)).status_code == 404
        assert stranger.get(reverse("summaries")).json()["results"] == []

    def test_summary_text_is_returned_as_data_not_markup(self, client, pdfs, fake_models, monkeypatch):
        class Evil:
            def summarize(self, text, length="medium"):
                from pdfsum.summarizer import SummaryOutput

                return SummaryOutput("<script>alert(1)</script>", True, 1, 1)

        monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: Evil())
        response = upload(client, pdfs["native"])
        assert response["Content-Type"] == "application/json"  # the frontend renders it as text


def server_error():
    response = mock.Mock(status_code=500, headers={})
    response.json.return_value = {"error": {"message": "internal detail"}}
    return response


class TestGeminiEndpoints:
    @pytest.fixture(autouse=True)
    def no_retry_sleep(self, monkeypatch):
        monkeypatch.setattr("pdfsum.llm.time.sleep", lambda s: None)

    def test_get_not_allowed(self, client, done_summary):
        assert client.get(url("expand_summary", done_summary)).status_code == 405

    def test_not_configured(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY=None)
        response = client.post(url("expand_summary", done_summary))
        assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["error"]

    def test_unknown_summary(self, client):
        response = client.post(reverse("generate_keywords", args=[uuid.uuid4()]))
        assert response.status_code == 404 and response.json()["code"] == "not_found"

    def test_success_is_grounded_and_cached(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY="test-key")
        reply = mock.Mock(status_code=200, headers={})
        reply.json.return_value = {"candidates": [{"content": {"parts": [
            {"text": json.dumps({"keywords": ["bikes", " stations"]})}]}}]}
        with mock.patch("pdfsum.llm.requests.post", return_value=reply) as post:
            first = client.post(url("generate_keywords", done_summary))
            second = client.post(url("generate_keywords", done_summary))
        assert first.json() == {"result": "bikes, stations", "cached": False}
        assert second.json() == {"result": "bikes, stations", "cached": True}
        assert post.call_count == 1
        kwargs = post.call_args.kwargs
        assert kwargs["timeout"] > 0 and kwargs["headers"]["x-goog-api-key"] == "test-key"
        assert "test-key" not in post.call_args.args[0]  # key is not in the URL
        assert "Riverton Bike Share" in kwargs["json"]["contents"][0]["parts"][0]["text"]  # grounded in the source
        assert client.get(url("summary_detail", done_summary)).json()["keywords"] == "bikes, stations"

    def test_api_error(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY="test-key")
        with mock.patch("pdfsum.llm.requests.post", return_value=server_error()):
            response = client.post(url("expand_summary", done_summary))
        assert response.status_code == 502 and response.json()["error"] == "Gemini API returned HTTP 500."

    def test_network_error(self, client, done_summary, env_settings):
        import requests

        env_settings(GEMINI_API_KEY="test-key")
        with mock.patch("pdfsum.llm.requests.post", side_effect=requests.Timeout()):
            response = client.post(url("expand_summary", done_summary))
        assert response.status_code == 502 and "Could not reach" in response.json()["error"]

    def test_rate_limit_is_per_client_key(self, client, stranger, done_summary, env_settings, settings):
        settings.PDFSUM_GEMINI_RATE_PER_MIN = 2
        env_settings(GEMINI_API_KEY="test-key")
        with mock.patch("pdfsum.llm.requests.post", return_value=server_error()):
            codes = [client.post(url("expand_summary", done_summary)).status_code for _ in range(3)]
        assert codes == [502, 502, 429]

    def test_not_ready(self, client, done_summary):
        Summary.objects.filter(pk=done_summary.pk).update(status=Summary.Status.PROCESSING)
        assert client.post(url("expand_summary", done_summary)).status_code == 409


class TestAsk:
    @pytest.fixture(autouse=True)
    def fake_retrieval_models(self, monkeypatch):
        from summarizer_app import views

        from .test_qa import FakeReranker

        monkeypatch.setattr("pdfsum.qa.get_reranker", lambda: FakeReranker())
        views._retrievers.clear()

    def ask(self, client, record, question):
        return client.post(url("ask_question", record), data=json.dumps({"question": question}),
                           content_type="application/json")

    def test_answer_cites_a_page(self, client, done_summary):
        data = self.ask(client, done_summary, "How many trips did riders make in 2024?").json()
        assert data["answerable"] is True and data["backend"] == "local"
        assert "410,000" in data["answer"] and data["citations"][0]["page"] == 1

    def test_multi_part_question_returns_each_part(self, client, done_summary):
        data = self.ask(client, done_summary,
                        "How many trips did riders make in 2024 and when was the lighthouse painted?").json()
        trips, email = data["parts"]
        assert trips["answerable"] and "410,000" in trips["answer"] and trips["citations"][0]["page"] == 1
        assert email["answerable"] is False and email["answer"] == "Not found in the document."
        assert data["answerable"] is True and "lighthouse" in data["reason"]

    def test_single_question_has_no_parts(self, client, done_summary):
        assert self.ask(client, done_summary, "How many trips did riders make in 2024?").json()["parts"] == []

    def test_form_encoded_question_also_works(self, client, done_summary):
        response = client.post(url("ask_question", done_summary), {"question": "How many trips did riders make?"})
        assert response.status_code == 200

    def test_unrelated_question_is_declined(self, client, done_summary):
        data = self.ask(client, done_summary, "Quantum chromodynamics lattice?").json()
        assert data["answerable"] is False and data["citations"] == []

    def test_validation(self, client, done_summary, stranger):
        assert self.ask(client, done_summary, "   ").status_code == 400
        assert self.ask(client, done_summary, "x" * 501).status_code == 400
        assert client.post(url("ask_question", done_summary), data="{bad json",
                           content_type="application/json").status_code == 400
        assert client.get(url("ask_question", done_summary)).status_code == 405
        assert self.ask(stranger, done_summary, "hi").status_code == 404

    def test_old_summary_without_pages(self, client, done_summary):
        Summary.objects.filter(pk=done_summary.pk).update(pages=[])
        assert self.ask(client, done_summary, "anything?").status_code == 409

    def test_translated_document_is_searched_and_shown_in_english(self, client, done_summary):
        pages = [{"number": 1, "text": "Les cyclistes ont fait 410 000 trajets.", "method": "native",
                  "english": "Riders made 410,000 trips in 2024."}]
        Summary.objects.filter(pk=done_summary.pk).update(pages=pages)
        data = self.ask(client, done_summary, "How many trips did riders make in 2024?").json()
        assert data["answerable"] is True and "410,000" in data["answer"]
        page = client.get(url("page_text", done_summary, 1)).json()
        assert page["translated"] is True and page["text"].startswith("Riders made")
        assert page["original"].startswith("Les cyclistes")


def test_no_api_key_in_source_tree():
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")
    skip = {".venv", "var", "node_modules", ".git", "__pycache__", "results"}
    offenders = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]  # prune: never walk the model caches
        for name in files:
            p = Path(folder) / name
            if p.suffix in {".py", ".html", ".js", ".json", ".md", ".txt", ".ini", ".example", ".yml", ".toml"} \
                    and pattern.search(p.read_text(encoding="utf-8", errors="ignore")):
                offenders.append(str(p.relative_to(root)))
    assert offenders == []
