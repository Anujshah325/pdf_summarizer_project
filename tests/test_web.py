import json
import re
from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
from django.urls import reverse

from summarizer_app.models import Summary

pytestmark = pytest.mark.django_db


def upload(client, path, length="medium", name=None):
    with open(path, "rb") as fh:
        return client.post(
            reverse("upload_pdf"),
            {"pdf_file": SimpleUploadedFile(name or path.name, fh.read(), content_type="application/pdf"), "length": length},
        )


@pytest.fixture
def done_summary(client, pdfs, fake_models):
    response = upload(client, pdfs["native"], length="short")
    assert response.status_code == 302
    return Summary.objects.get()


def csrf_client_with(record_client):
    """A client that enforces CSRF, sharing the session of record_client."""
    strict = Client(enforce_csrf_checks=True)
    strict.cookies = record_client.cookies
    return strict


class TestUpload:
    def test_upload_page(self, client):
        response = client.get(reverse("upload_pdf"))
        assert response.status_code == 200
        assert b"Summarize a PDF" in response.content
        assert b"cdn.tailwindcss.com" not in response.content

    def test_no_file(self, client):
        response = client.post(reverse("upload_pdf"), {})
        assert response.status_code == 400
        assert b"Please choose a PDF file" in response.content

    def test_wrong_extension(self, client, pdfs):
        response = upload(client, pdfs["native"], name="notes.txt")
        assert response.status_code == 400
        assert b"Only .pdf files" in response.content

    def test_fake_pdf_content(self, client, pdfs):
        response = upload(client, pdfs["not_pdf"])
        assert response.status_code == 400
        assert b"not a valid PDF" in response.content

    def test_too_large(self, client, pdfs, settings):
        settings.PDFSUM_MAX_UPLOAD_MB = 0
        response = upload(client, pdfs["native"])
        assert response.status_code == 413

    def test_successful_upload_flow(self, client, done_summary, pdfs):
        record = done_summary
        assert record.status == Summary.Status.DONE
        assert record.length == "short"
        assert record.summary.startswith("SUMMARY: Riverton Bike Share")
        assert record.page_count == 1 and record.language == "en"

        page = client.get(reverse("summary_detail", args=[record.pk]))
        assert page.status_code == 200
        assert b"SUMMARY: Riverton Bike Share" in page.content

        status = client.get(reverse("summary_status", args=[record.pk])).json()
        assert status == {"status": "done", "progress": "", "finished": True}

        download = client.get(reverse("summary_download", args=[record.pk]))
        assert download.status_code == 200
        assert download["Content-Disposition"] == 'attachment; filename="native_summary.txt"'
        assert download.content.decode().startswith("SUMMARY:")

        history = client.get(reverse("upload_pdf"))
        assert b"native.pdf" in history.content

    def test_citations_and_verification_are_shown(self, client, done_summary):
        record = done_summary
        assert record.backend == "local"
        assert record.sentences[0]["pages"] == [1]
        assert record.verification["checked"] == 1 and record.verification["supported"] == 1
        page = client.get(reverse("summary_detail", args=[record.pk])).content.decode()
        assert 'class="cite" data-page="1"' in page
        assert "1 of 1 sentence supported as cited" in page
        assert 'id="page-viewer"' in page and 'id="ask-form"' in page
        page_json = client.get(reverse("page_text", args=[record.pk, 1])).json()
        assert page_json["number"] == 1 and "410,000" in page_json["text"]
        assert client.get(reverse("page_text", args=[record.pk, 9])).status_code == 404
        assert Client().get(reverse("page_text", args=[record.pk, 1])).status_code == 404  # other session
        download = client.get(reverse("summary_download", args=[record.pk])).content.decode()
        assert download.rstrip().endswith("[p. 1]")

    def test_gemini_choice_without_key_is_rejected(self, client, pdfs, fake_models):
        with open(pdfs["native"], "rb") as fh:
            response = client.post(reverse("upload_pdf"), {
                "pdf_file": SimpleUploadedFile("a.pdf", fh.read(), content_type="application/pdf"),
                "backend": "gemini",
            })
        assert response.status_code == 400
        assert b"Gemini is not configured" in response.content
        assert not Summary.objects.exists()

    def test_flagged_sentences_are_marked(self, client, pdfs, fake_models, monkeypatch):
        class Inventor:
            def summarize(self, text, length="medium"):
                from pdfsum.summarizer import SummaryOutput

                return SummaryOutput("An INVENTED claim.", True, 1, 1)

        monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: Inventor())
        response = upload(client, pdfs["native"])
        record = Summary.objects.get()
        # Local backend drops unsupported sentences; when nothing is left it shows them flagged.
        assert record.sentences[0]["action"] == "flagged"
        page = client.get(response["Location"]).content.decode()
        assert "action-flagged" in page and "could not be verified" in page

    def test_upload_is_deleted_after_processing(self, client, pdfs, fake_models, settings):
        before = set(settings.PDFSUM_UPLOAD_DIR.glob("*.pdf"))
        upload(client, pdfs["native"])
        assert Summary.objects.get().status == Summary.Status.DONE
        assert set(settings.PDFSUM_UPLOAD_DIR.glob("*.pdf")) == before

    def test_failed_pdf_shows_error(self, client, pdfs, fake_models):
        response = upload(client, pdfs["encrypted"])
        record = Summary.objects.get()
        assert record.status == Summary.Status.FAILED
        assert record.error_code == "encrypted"
        page = client.get(response["Location"])
        assert b"password-protected" in page.content
        # The message names the user's file, never the random name it is stored under.
        assert "'encrypted.pdf' is password-protected" in record.error_message
        assert not re.search(r"[0-9a-f]{32}\.pdf", record.error_message)
        assert client.get(reverse("summary_download", args=[record.pk])).status_code == 404

    def test_unexpected_exception_is_contained(self, client, pdfs, fake_models, monkeypatch):
        class Boom:
            def summarize(self, text, length="medium"):
                raise RuntimeError("model exploded")

        monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: Boom())
        upload(client, pdfs["native"])
        record = Summary.objects.get()
        assert record.status == Summary.Status.FAILED
        assert record.error_code == "internal"
        assert "model exploded" not in record.error_message

    def test_other_sessions_cannot_see_a_summary(self, done_summary):
        stranger = Client()
        for name in ("summary_detail", "summary_status", "summary_download"):
            assert stranger.get(reverse(name, args=[done_summary.pk])).status_code == 404

    def test_summary_html_is_escaped(self, client, pdfs, fake_models, monkeypatch):
        class Evil:
            def summarize(self, text, length="medium"):
                from pdfsum.summarizer import SummaryOutput

                return SummaryOutput("<script>alert(1)</script>", True, 1, 1)

        monkeypatch.setattr("pdfsum.pipeline.get_summarizer", lambda: Evil())
        response = upload(client, pdfs["native"])
        page = client.get(response["Location"])
        assert b"<script>alert(1)</script>" not in page.content
        assert b"&lt;script&gt;" in page.content


def server_error():
    response = mock.Mock(status_code=500, headers={})
    response.json.return_value = {"error": {"message": "internal detail"}}
    return response


class TestGeminiEndpoints:
    @pytest.fixture(autouse=True)
    def no_retry_sleep(self, monkeypatch):
        monkeypatch.setattr("pdfsum.llm.time.sleep", lambda s: None)

    def test_csrf_is_enforced(self, client, done_summary):
        strict = csrf_client_with(client)
        response = strict.post(reverse("expand_summary", args=[done_summary.pk]))
        assert response.status_code == 403

    def test_get_not_allowed(self, client, done_summary):
        assert client.get(reverse("expand_summary", args=[done_summary.pk])).status_code == 405

    def test_not_configured(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY=None)
        response = client.post(reverse("expand_summary", args=[done_summary.pk]))
        assert response.status_code == 503
        assert "GEMINI_API_KEY" in response.json()["error"]

    def test_bad_json_body_no_longer_crashes(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY=None)
        response = client.post(reverse("expand_summary", args=[done_summary.pk]), data="[]",
                               content_type="application/json")
        assert response.status_code == 503
        assert response["Content-Type"] == "application/json"

    def test_unknown_summary(self, client, db):
        import uuid

        response = client.post(reverse("generate_keywords", args=[uuid.uuid4()]))
        assert response.status_code == 404
        assert "error" in response.json()

    def test_success_is_grounded_and_cached(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY="test-key")
        reply = mock.Mock(status_code=200, headers={})
        reply.json.return_value = {"candidates": [{"content": {"parts": [
            {"text": json.dumps({"keywords": ["bikes", " stations"]})}]}}]}
        with mock.patch("pdfsum.llm.requests.post", return_value=reply) as post:
            first = client.post(reverse("generate_keywords", args=[done_summary.pk]))
            second = client.post(reverse("generate_keywords", args=[done_summary.pk]))
        assert first.json() == {"result": "bikes, stations", "cached": False}
        assert second.json() == {"result": "bikes, stations", "cached": True}
        assert post.call_count == 1
        kwargs = post.call_args.kwargs
        assert kwargs["timeout"] > 0
        assert kwargs["headers"]["x-goog-api-key"] == "test-key"
        assert "test-key" not in post.call_args.args[0]  # key is not in the URL
        prompt = kwargs["json"]["contents"][0]["parts"][0]["text"]
        assert "Riverton Bike Share" in prompt  # source text is included for grounding

    def test_api_error(self, client, done_summary, env_settings):
        env_settings(GEMINI_API_KEY="test-key")
        with mock.patch("pdfsum.llm.requests.post", return_value=server_error()):
            response = client.post(reverse("expand_summary", args=[done_summary.pk]))
        assert response.status_code == 502
        assert response.json()["error"] == "Gemini API returned HTTP 500."

    def test_network_error(self, client, done_summary, env_settings):
        import requests

        env_settings(GEMINI_API_KEY="test-key")
        with mock.patch("pdfsum.llm.requests.post", side_effect=requests.Timeout()):
            response = client.post(reverse("expand_summary", args=[done_summary.pk]))
        assert response.status_code == 502
        assert "Could not reach" in response.json()["error"]

    def test_rate_limit(self, client, done_summary, env_settings, settings):
        settings.PDFSUM_GEMINI_RATE_PER_MIN = 2
        env_settings(GEMINI_API_KEY="test-key")
        with mock.patch("pdfsum.llm.requests.post", return_value=server_error()):
            codes = [client.post(reverse("expand_summary", args=[done_summary.pk])).status_code for _ in range(3)]
        assert codes == [502, 502, 429]

    def test_not_ready(self, client, done_summary):
        Summary.objects.filter(pk=done_summary.pk).update(status=Summary.Status.PROCESSING)
        response = client.post(reverse("expand_summary", args=[done_summary.pk]))
        assert response.status_code == 409


def test_no_api_key_in_source_tree():
    from pathlib import Path

    import os

    root = Path(__file__).resolve().parent.parent
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")
    skip = {".venv", "var", "node_modules", ".git", "__pycache__", "results"}
    offenders = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]  # prune: never walk the model caches
        for name in files:
            p = Path(folder) / name
            if p.suffix in {".py", ".html", ".js", ".json", ".md", ".txt", ".ini", ".example", ".yml"} \
                    and pattern.search(p.read_text(encoding="utf-8", errors="ignore")):
                offenders.append(str(p.relative_to(root)))
    assert offenders == []


class TestAsk:
    @pytest.fixture(autouse=True)
    def fake_retrieval_models(self, monkeypatch):
        from .test_qa import FakeEmbedder, FakeReranker

        monkeypatch.setattr("pdfsum.qa.get_embedder", lambda: FakeEmbedder())
        monkeypatch.setattr("pdfsum.qa.get_reranker", lambda: FakeReranker())
        from summarizer_app import views

        views._retrievers.clear()

    def ask(self, client, record, question):
        return client.post(reverse("ask_question", args=[record.pk]), {"question": question})

    def test_answer_cites_a_page(self, client, done_summary):
        data = self.ask(client, done_summary, "How many trips did riders make in 2024?").json()
        assert data["answerable"] is True and data["backend"] == "local"
        assert "410,000" in data["answer"] and data["citations"][0]["page"] == 1

    def test_unrelated_question_is_declined(self, client, done_summary):
        data = self.ask(client, done_summary, "Quantum chromodynamics lattice?").json()
        assert data["answerable"] is False and data["citations"] == []

    def test_validation(self, client, done_summary):
        assert self.ask(client, done_summary, "   ").status_code == 400
        assert self.ask(client, done_summary, "x" * 501).status_code == 400
        assert client.get(reverse("ask_question", args=[done_summary.pk])).status_code == 405
        assert Client().post(reverse("ask_question", args=[done_summary.pk]), {"question": "hi"}).status_code == 404

    def test_csrf_is_enforced(self, client, done_summary):
        strict = csrf_client_with(client)
        assert strict.post(reverse("ask_question", args=[done_summary.pk]), {"question": "hi"}).status_code == 403

    def test_old_summary_without_pages(self, client, done_summary):
        Summary.objects.filter(pk=done_summary.pk).update(pages=[])
        assert self.ask(client, done_summary, "anything?").status_code == 409

    def test_translated_document_is_searched_and_shown_in_english(self, client, done_summary):
        pages = [{"number": 1, "text": "Les cyclistes ont fait 410 000 trajets.", "method": "native",
                  "english": "Riders made 410,000 trips in 2024."}]
        Summary.objects.filter(pk=done_summary.pk).update(pages=pages)
        data = self.ask(client, done_summary, "How many trips did riders make in 2024?").json()
        assert data["answerable"] is True and "410,000" in data["answer"]
        page = client.get(reverse("page_text", args=[done_summary.pk, 1])).json()
        assert page["translated"] is True and page["text"].startswith("Riders made")
        assert page["original"].startswith("Les cyclistes")
