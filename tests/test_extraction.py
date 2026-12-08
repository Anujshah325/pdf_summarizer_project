import pytest

from evals.corpus import DOCUMENTS
from evals.metrics import char_error_rate
from pdfsum.errors import (
    CorruptedPDFError,
    EncryptedPDFError,
    NoTextExtractedError,
    NotAPDFError,
    OCRUnavailableError,
    PDFNotFoundError,
    TooManyPagesError,
)
from pdfsum.extraction import extract_text
from pdfsum.textclean import clean_text

from .conftest import needs_tesseract

BIKE = DOCUMENTS["bikeshare_report"]
BIKE_TEXT = BIKE["title"] + "\n\n" + BIKE["body"]


def test_native_pdf_text_matches_source(pdfs):
    result = extract_text(pdfs["native"])
    assert result.method == "native"
    assert result.ocr_pages == []
    assert char_error_rate(BIKE_TEXT, clean_text(result.text)) < 0.01


def test_missing_file(tmp_path):
    with pytest.raises(PDFNotFoundError):
        extract_text(tmp_path / "nope.pdf")


def test_not_a_pdf(pdfs):
    with pytest.raises(NotAPDFError):
        extract_text(pdfs["not_pdf"])


def test_password_protected_pdf_is_reported_as_encrypted(pdfs):
    with pytest.raises(EncryptedPDFError, match="password"):
        extract_text(pdfs["encrypted"])


def test_corrupted_pdf(pdfs):
    with pytest.raises(CorruptedPDFError):
        extract_text(pdfs["corrupted"])


def test_page_limit(pdfs, env_settings):
    env_settings(MAX_PAGES=3)
    with pytest.raises(TooManyPagesError):
        extract_text(pdfs["many_pages"])


def test_scanned_pdf_without_tesseract_gives_clear_error(pdfs, env_settings, monkeypatch):
    env_settings(TESSERACT_CMD=None)
    monkeypatch.setattr("pdfsum.config._find_tesseract", lambda: None)
    from pdfsum.config import get_settings

    get_settings.cache_clear()
    with pytest.raises(OCRUnavailableError, match="Tesseract"):
        extract_text(pdfs["scanned"])


def test_ocr_can_be_disabled(pdfs):
    with pytest.raises(NoTextExtractedError):
        extract_text(pdfs["scanned"], ocr=False)


@pytest.mark.ocr
@needs_tesseract
def test_scanned_pdf_is_read_with_ocr(pdfs):
    result = extract_text(pdfs["scanned"])
    assert result.method == "ocr"
    assert result.ocr_pages == [1]
    assert char_error_rate(BIKE_TEXT, clean_text(result.text)) < 0.08


@pytest.mark.ocr
@needs_tesseract
def test_mixed_pdf_uses_ocr_only_on_the_scanned_page(pdfs):
    result = extract_text(pdfs["mixed"])
    assert result.method == "mixed"
    assert result.ocr_pages == [2]
    assert "Valmont" in result.pages[0].text
    assert "Riverton" in result.pages[1].text


@pytest.mark.ocr
@needs_tesseract
def test_blank_pdf_has_no_text(pdfs):
    with pytest.raises(NoTextExtractedError):
        extract_text(pdfs["blank"])
