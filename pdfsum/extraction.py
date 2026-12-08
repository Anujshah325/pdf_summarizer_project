"""Extract text from PDFs, page by page, using OCR only for pages without a text layer.

Native text comes from pdfium (pypdfium2). Pages whose text layer is empty or nearly
empty are rendered by pdfium and read with Tesseract. pdfium ships inside the
pypdfium2 wheel, so Poppler is no longer needed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pypdfium2 as pdfium

from .config import get_settings
from .errors import (
    CorruptedPDFError,
    EncryptedPDFError,
    NoTextExtractedError,
    NotAPDFError,
    OCRUnavailableError,
    PDFNotFoundError,
    TooManyPagesError,
)

log = logging.getLogger(__name__)


@dataclass
class PageText:
    number: int  # 1-based
    text: str
    method: str  # "native" or "ocr"


@dataclass
class ExtractionResult:
    pages: list[PageText]
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def ocr_pages(self) -> list[int]:
        return [p.number for p in self.pages if p.method == "ocr"]

    @property
    def method(self) -> str:
        """'native', 'ocr' or 'mixed' for the document as a whole."""
        ocr = len(self.ocr_pages)
        if ocr == 0:
            return "native"
        return "ocr" if ocr == len(self.pages) else "mixed"


def _check_file(path: Path, name: str) -> None:
    if not path.is_file():
        raise PDFNotFoundError(f"File not found: {path}")
    with path.open("rb") as fh:
        header = fh.read(1024)
    if b"%PDF-" not in header:
        raise NotAPDFError(f"'{name}' is not a PDF file.")


def open_pdf(path: str | Path, display_name: str | None = None) -> pdfium.PdfDocument:
    """Open a PDF, mapping pdfium errors to the pipeline's exception types."""
    path = Path(path)
    name = display_name or path.name
    _check_file(path, name)
    try:
        return pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        message = str(exc).lower()
        if "password" in message:
            raise EncryptedPDFError(
                f"'{name}' is password-protected. Remove the password and try again."
            ) from exc
        raise CorruptedPDFError(f"'{name}' is damaged or not a valid PDF.") from exc


MAX_RENDER_PIXELS = 5000  # longest side of an OCR image; a poster-sized page would otherwise use gigabytes


def render_scale(width_pt: float, height_pt: float, dpi: int) -> float:
    """pdfium scale for OCR: the requested DPI, reduced so the longest side stays within MAX_RENDER_PIXELS."""
    scale = dpi / 72
    longest = max(width_pt, height_pt)
    if longest > 0:
        scale = min(scale, MAX_RENDER_PIXELS / longest)
    return max(scale, 0.01)


def _render(page, dpi: int):
    """Render one page at a time to keep memory flat on long scans."""
    width, height = page.get_size()
    bitmap = page.render(scale=render_scale(width, height, dpi), grayscale=True)
    try:
        return bitmap.to_pil()
    finally:
        bitmap.close()


def _ocr_image(image, langs: str) -> str:
    import pytesseract

    settings = get_settings()
    if not settings.tesseract_cmd:
        raise OCRUnavailableError(
            "This PDF needs OCR but Tesseract is not installed. Install it and set TESSERACT_CMD."
        )
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    try:
        return pytesseract.image_to_string(image, lang=langs)
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(f"Tesseract not found at '{settings.tesseract_cmd}'.") from exc
    except pytesseract.TesseractError as exc:
        raise OCRUnavailableError(f"Tesseract failed: {exc}") from exc


def extract_text(
    path: str | Path,
    *,
    ocr: bool = True,
    ocr_langs: str | None = None,
    progress: Callable[[str], None] | None = None,
    display_name: str | None = None,
) -> ExtractionResult:
    """Extract text from every page, falling back to OCR per page when needed."""
    settings = get_settings()
    langs = ocr_langs or settings.ocr_langs
    path = Path(path)
    name = display_name or path.name  # what users see in messages
    pdf = open_pdf(path, name)
    try:
        page_count = len(pdf)
        if page_count == 0:
            raise CorruptedPDFError(f"'{name}' has no pages.")
        if page_count > settings.max_pages:
            raise TooManyPagesError(
                f"'{name}' has {page_count} pages; the limit is {settings.max_pages}."
            )
        result = ExtractionResult(pages=[])
        ocr_failed: str | None = None
        for index in range(page_count):
            try:
                page = pdf[index]
            except Exception as exc:  # one damaged page must not lose the rest
                log.warning("page %s of %s could not be loaded: %s", index + 1, name, exc)
                result.warnings.append(f"Page {index + 1} could not be read and was skipped.")
                result.pages.append(PageText(index + 1, "", "native"))
                continue
            try:
                try:
                    textpage = page.get_textpage()
                    try:
                        native = textpage.get_text_range() or ""
                    finally:
                        textpage.close()
                except Exception as exc:
                    log.warning("text layer of page %s of %s failed: %s", index + 1, name, exc)
                    result.warnings.append(f"Page {index + 1} has a damaged text layer.")
                    native = ""
                native = native.replace("\r\n", "\n").replace("\r", "\n")
                if len(native.strip()) >= settings.ocr_min_chars_per_page or not ocr or ocr_failed:
                    result.pages.append(PageText(index + 1, native, "native"))
                    continue
                if progress:
                    progress(f"OCR page {index + 1}/{page_count}")
                try:
                    image = _render(page, settings.ocr_dpi)
                except Exception as exc:
                    log.warning("page %s of %s could not be rendered: %s", index + 1, name, exc)
                    result.warnings.append(f"Page {index + 1} could not be rendered for OCR.")
                    result.pages.append(PageText(index + 1, native, "native"))
                    continue
                try:
                    text = _ocr_image(image, langs)
                except Exception as exc:  # keep native text from other pages
                    ocr_failed = str(exc)
                    result.warnings.append(str(exc))
                    result.pages.append(PageText(index + 1, native, "native"))
                    continue
                result.pages.append(PageText(index + 1, text, "ocr"))
            finally:
                page.close()
    finally:
        pdf.close()

    if not result.text.strip():
        if ocr_failed:
            raise OCRUnavailableError(ocr_failed)
        raise NoTextExtractedError(f"No readable text was found in '{name}'.")
    return result
