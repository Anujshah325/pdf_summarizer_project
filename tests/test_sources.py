"""Word documents and images: type detection, structure, OCR / Gemini transcription, upload."""
import zipfile
from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from pdfsum.errors import CorruptedPDFError, NoTextExtractedError, OCRUnavailableError, UnsupportedFileError
from pdfsum.llm import GeminiClient
from pdfsum.sources import PSEUDO_PAGE_CHARS, detect_kind, extract_document, sniff
from pdfsum.structure import text_blocks
from summarizer_app.models import Chunk, Summary

from .test_api import client  # noqa: F401  (pytest fixture)

ROWS = [("District", "Stations", "Docks"), ("North", "28", "410"), ("East", "39", "620")]


def make_docx(path, page_break=True, paragraphs=1):
    from docx import Document
    from docx.enum.text import WD_BREAK

    doc = Document()
    doc.add_heading("Riverton Bike Share Report", level=0)  # the "Title" style
    doc.add_heading("Ridership", level=1)
    for _ in range(paragraphs):
        doc.add_paragraph("Riders made 410,000 trips in 2024. The network grew to 120 stations.")
    if page_break:
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading("Stations by District", level=2)
    table = doc.add_table(rows=0, cols=3)
    for values in ROWS:
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = value
    doc.save(str(path))
    return path


def make_png(path, text="Hello"):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (400, 120), "white")
    ImageDraw.Draw(image).text((10, 40), text, fill="black")
    image.save(path)
    return path


class TranscribingLLM:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate(self, prompt, *, images=None, **kwargs):
        self.calls.append((prompt, images))
        return mock.Mock(text=self.text)


# --- detection ------------------------------------------------------------------------------

def test_sniff_by_content():
    assert sniff(b"%PDF-1.7 ...") == "pdf"
    assert sniff(b"\x89PNG\r\n\x1a\nxxxx") == "image" and sniff(b"\xff\xd8\xff\xe0") == "image"
    assert sniff(b"PK\x03\x04....") == "docx" and sniff(b"hello") is None


def test_a_zip_that_is_not_word_is_unsupported(tmp_path):
    path = tmp_path / "fake.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "not a word file")
    with pytest.raises(UnsupportedFileError):
        detect_kind(path, "fake.docx")


def test_text_file_is_unsupported(tmp_path):
    path = tmp_path / "notes.pdf"
    path.write_text("just text")
    with pytest.raises(UnsupportedFileError):
        extract_document(path)


# --- Word -----------------------------------------------------------------------------------

def test_docx_headings_tables_and_page_breaks(tmp_path):
    result = extract_document(make_docx(tmp_path / "report.docx"))
    assert result.page_count == 2 and result.method == "native"
    first, second = result.pages
    assert [(b.kind, b.text, b.level) for b in first.blocks[:2]] == [
        ("heading", "Riverton Bike Share Report", 1), ("heading", "Ridership", 1)]
    assert [b.kind for b in second.blocks] == ["heading", "table"]
    assert second.blocks[1].rows == tuple(ROWS)
    assert "District: East; Stations: 39; Docks: 620" in second.text


def test_docx_without_page_breaks_gets_sections(tmp_path):
    result = extract_document(make_docx(tmp_path / "long.docx", page_break=False, paragraphs=80))
    assert result.page_count > 1
    assert all(len(p.text) < PSEUDO_PAGE_CHARS * 1.5 for p in result.pages)
    assert any("no page information" in w for w in result.warnings)


def test_broken_docx_is_reported_as_damaged(tmp_path):
    path = tmp_path / "broken.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", "<not xml")
    with pytest.raises(CorruptedPDFError):
        extract_document(path)


def test_empty_docx_has_no_text(tmp_path):
    from docx import Document

    path = tmp_path / "empty.docx"
    Document().save(str(path))
    with pytest.raises(NoTextExtractedError):
        extract_document(path)


# --- images ---------------------------------------------------------------------------------

def test_image_needs_tesseract_or_gemini(tmp_path, env_settings):
    env_settings(GEMINI_API_KEY=None, TESSERACT_CMD=str(tmp_path / "missing.exe"))
    with pytest.raises(OCRUnavailableError):
        extract_document(make_png(tmp_path / "a.png"))


def test_image_is_transcribed_by_gemini_without_tesseract(tmp_path, env_settings, monkeypatch):
    env_settings(GEMINI_API_KEY="k", TESSERACT_CMD=str(tmp_path / "missing.exe"))
    llm = TranscribingLLM("OPENING HOURS\nDay | Open | Close\n--- | --- | ---\nMonday | 9:00 | 17:00\nSunday | closed | closed")
    monkeypatch.setattr("pdfsum.llm.get_client", lambda: llm)
    result = extract_document(make_png(tmp_path / "hours.png"))
    page = result.pages[0]
    assert page.method == "ocr" and [b.kind for b in page.blocks] == ["heading", "table"]
    assert "Day: Monday; Open: 9:00; Close: 17:00" in page.blocks[1].text
    mime, data = llm.calls[0][1][0]
    assert mime == "image/png" and data.startswith(b"\x89PNG")
    assert any("Gemini" in w for w in result.warnings)


def test_truncated_image_is_damaged(tmp_path, env_settings):
    env_settings(GEMINI_API_KEY="k")
    path = make_png(tmp_path / "t.png")
    path.write_bytes(path.read_bytes()[:60])
    with pytest.raises(CorruptedPDFError):
        extract_document(path)


def test_gemini_request_carries_the_image():
    client = GeminiClient("key", "gemini-x")
    sent = []

    def post(model, body, url_template=None):
        sent.append(body)
        return {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}

    with mock.patch.object(client, "_post", side_effect=post):
        assert client.generate("Transcribe", images=[("image/png", b"\x89PNG-bytes")]).text == "Hello"
    parts = sent[0]["contents"][0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/png" and parts[-1]["text"] == "Transcribe"


def test_cache_key_depends_on_the_image(tmp_path):
    client = GeminiClient("key", "gemini-x", cache_dir=tmp_path)
    replies = iter(["first", "second"])

    def post(model, body, url_template=None):
        return {"candidates": [{"content": {"parts": [{"text": next(replies)}]}}]}

    with mock.patch.object(client, "_post", side_effect=post):
        assert client.generate("T", images=[("image/png", b"a")]).text == "first"
        assert client.generate("T", images=[("image/png", b"b")]).text == "second"
        assert client.generate("T", images=[("image/png", b"a")]).text == "first"  # cached


def test_pipe_tables_in_text():
    blocks = text_blocks("Intro line.\nA | B\n|---|---|\n1 | 2\n3 | 4\nAfter.")
    assert [b.kind for b in blocks] == ["text", "table", "text"]
    assert blocks[1].rows == (("A", "B"), ("1", "2"), ("3", "4"))
    # A single line with a pipe is just text.
    assert [b.kind for b in text_blocks("Price | 5 dollars\nThe end.")] == ["text"]


# --- through the API -------------------------------------------------------------------------

def post_file(client, path, content_type):
    with open(path, "rb") as fh:
        return client.post(reverse("summaries"), {
            "file": SimpleUploadedFile(path.name, fh.read(), content_type=content_type),
            "length": "short", "backend": "local"})


@pytest.mark.django_db
def test_docx_upload_is_summarized_and_its_table_answers_questions(client, tmp_path, fake_models, monkeypatch):  # noqa: F811
    from .test_qa import FakeReranker

    monkeypatch.setattr("pdfsum.qa.get_reranker", lambda: FakeReranker())
    path = make_docx(tmp_path / "report.docx")
    response = post_file(client, path, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    assert response.status_code == 201
    record = Summary.objects.get()
    assert record.status == Summary.Status.DONE, record.error_message
    assert record.page_count == 2 and any(p.get("blocks") for p in record.pages)
    assert Chunk.objects.filter(summary=record, text__contains="District: East").exists()
    answer = client.post(reverse("ask_question", args=[record.pk]), {"question": "How many docks does East have?"}).json()
    assert answer["answerable"] and "620" in answer["answer"] and answer["citations"][0]["page"] == 2


@pytest.mark.django_db
def test_image_upload_with_gemini_transcription(client, tmp_path, fake_models, env_settings, monkeypatch):  # noqa: F811
    env_settings(GEMINI_API_KEY="k", TESSERACT_CMD=str(tmp_path / "missing.exe"), QUESTION_GENERATION="off")
    monkeypatch.setattr("pdfsum.llm.get_client", lambda: TranscribingLLM("The library opens at 9:00 on Mondays."))
    response = post_file(client, make_png(tmp_path / "sign.png"), "image/png")
    assert response.status_code == 201
    record = Summary.objects.get()
    assert record.status == Summary.Status.DONE, record.error_message
    assert record.extraction_method == "ocr" and "library opens" in record.extracted_text


@pytest.mark.django_db
def test_upload_checks_content_against_extension(client, tmp_path):  # noqa: F811
    fake = tmp_path / "doc.docx"
    fake.write_bytes(b"%PDF-1.7 fake")  # PDF bytes named .docx
    response = post_file(client, fake, "application/octet-stream")
    assert response.status_code == 400 and response.json()["code"] == "unsupported_file"
    assert not Summary.objects.exists()


@pytest.mark.django_db
def test_image_without_any_reader_fails_with_a_clear_message(client, tmp_path, fake_models, env_settings):  # noqa: F811
    env_settings(GEMINI_API_KEY=None, TESSERACT_CMD=str(tmp_path / "missing.exe"))
    assert post_file(client, make_png(tmp_path / "a.png"), "image/png").status_code == 201
    record = Summary.objects.get()
    assert record.status == Summary.Status.FAILED and record.error_code == "ocr_unavailable"
    assert "Tesseract" in record.error_message and "Gemini" in record.error_message
