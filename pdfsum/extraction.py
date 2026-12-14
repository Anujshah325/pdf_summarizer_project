"""Extract text from PDFs, page by page, using OCR only for pages without a text layer.

Native text comes from pdfium (pypdfium2). Pages whose text layer is empty or nearly
empty are rendered by pdfium and read with Tesseract. pdfium ships inside the
pypdfium2 wheel, so Poppler is no longer needed.
"""
from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw

from .config import get_settings
from .safety import HIDDEN_FONT_SIZE, looks_like_injection
from .structure import Line, PageLayout, build_blocks, text_blocks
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

_FONT_NAME = ctypes.create_string_buffer(256)


def _is_bold(textpage, index: int) -> bool:
    try:
        if pdfium_raw.FPDFText_GetFontWeight(textpage.raw, index) >= 600:
            return True
        flags = ctypes.c_int(0)
        size = pdfium_raw.FPDFText_GetFontInfo(textpage.raw, index, _FONT_NAME, 256, ctypes.byref(flags))
        name = _FONT_NAME.raw[: max(size - 1, 0)].decode("latin-1", "replace").lower()
        return any(word in name for word in ("bold", "black", "heavy", "semibold", "demi"))
    except Exception:
        return False


def _is_white(textpage, index: int) -> bool:
    r, g, b, a = (ctypes.c_uint(0) for _ in range(4))
    try:
        ok = pdfium_raw.FPDFText_GetFillColor(textpage.raw, index, ctypes.byref(r), ctypes.byref(g),
                                              ctypes.byref(b), ctypes.byref(a))
    except Exception:
        return False
    return bool(ok) and min(r.value, g.value, b.value) >= 245 or (bool(ok) and a.value == 0)


def page_layout(textpage, text: str, page_height: float, tables: list) -> PageLayout:
    """Lines of the page text with their font size and boldness (pdfium knows both for every
    character, and character i of get_text_range() is character i of the page), and the
    tables found on the page, each line marked when it lies inside a table's area."""
    layout = PageLayout(tables=[rows for _, rows in tables])
    count = textpage.count_chars()
    if count != len(text):  # the text and the character index disagree: no reliable layout
        layout.lines = [Line(line) for line in text.split("\n")]
        return layout
    start = 0
    for end in [i for i, ch in enumerate(text) if ch == "\n"] + [len(text)]:
        chars = [i for i in range(start, end) if not text[i].isspace()]
        line = Line(text[start:end].rstrip("\r"))
        if chars:
            sizes = sorted(pdfium_raw.FPDFText_GetFontSize(textpage.raw, i) for i in chars)
            line.size = round(sizes[len(sizes) // 2], 2)
            line.bold = _is_bold(textpage, chars[0]) and _is_bold(textpage, chars[-1])
            # Hidden from a human reader: microscopic text, or white text that addresses an AI
            # (white text alone is common in coloured table headers and banners).
            sample = chars[:: max(1, len(chars) // 8)]
            line.hidden = 0 < line.size < HIDDEN_FONT_SIZE or (
                all(_is_white(textpage, i) for i in sample) and looks_like_injection(line.text))
            if tables:
                boxes = [textpage.get_charbox(i) for i in chars[:: max(1, len(chars) // 8)]]
                x = sorted((b[0] + b[2]) / 2 for b in boxes)[len(boxes) // 2]
                y = page_height - sorted((b[1] + b[3]) / 2 for b in boxes)[len(boxes) // 2]  # top-based
                for index, ((x0, top, x1, bottom), _) in enumerate(tables):
                    if x0 - 2 <= x <= x1 + 2 and top - 2 <= y <= bottom + 2:
                        line.table = index
                        break
        layout.lines.append(line)
        start = end + 1
    return layout


def has_ruling_lines(page, minimum: int = 4) -> bool:
    """Whether the page draws at least `minimum` vector paths. pdfplumber's default table finder
    needs ruling lines, so pages without any are skipped (parsing a page costs ~0.3 s)."""
    count = 0
    try:
        for _ in page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_PATH], max_depth=3):
            count += 1
            if count >= minimum:
                return True
    except Exception:
        return True
    return False


def find_tables(plumber_pdf, index: int, page=None) -> list:
    """[(bbox, rows)] for the tables pdfplumber finds on a page; bbox is (x0, top, x1, bottom)."""
    if plumber_pdf is None or (page is not None and not has_ruling_lines(page)):
        return []
    try:
        found = plumber_pdf.pages[index].find_tables()
        return [(table.bbox, table.extract()) for table in found]
    except Exception as exc:  # table detection is an extra; never lose the page over it
        log.warning("table detection failed on page %s: %s", index + 1, exc)
        return []


def _open_plumber(path: Path):
    if not get_settings().detect_tables:
        return None
    try:
        import pdfplumber

        return pdfplumber.open(str(path))
    except Exception as exc:
        log.warning("pdfplumber could not open %s: %s", path.name, exc)
        return None


@dataclass
class PageText:
    number: int  # 1-based
    text: str
    method: str  # "native" or "ocr"
    blocks: list = field(default_factory=list)  # structure.Block: headings, text, tables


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
    """Text of a page image: Tesseract when installed, otherwise Gemini (e.g. MODEL_MODE=cloud)."""
    settings = get_settings()
    if not settings.tesseract_cmd and settings.gemini_api_key:
        from .llm import LLMError
        from .sources import _gemini_transcribe

        try:
            return _gemini_transcribe(image)
        except LLMError as exc:
            raise OCRUnavailableError(f"Gemini could not read the scanned page: {exc}") from exc
    import pytesseract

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
    plumber_pdf = None
    try:
        page_count = len(pdf)
        if page_count == 0:
            raise CorruptedPDFError(f"'{name}' has no pages.")
        if page_count > settings.max_pages:
            raise TooManyPagesError(
                f"'{name}' has {page_count} pages; the limit is {settings.max_pages}."
            )
        result = ExtractionResult(pages=[])
        layouts: dict[int, PageLayout] = {}
        plumber_pdf = _open_plumber(path)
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
                        if len(native.strip()) >= settings.ocr_min_chars_per_page:
                            try:
                                layout = page_layout(textpage, native, page.get_size()[1],
                                                     find_tables(plumber_pdf, index, page))
                                hidden = [line for line in layout.lines if line.hidden]
                                if hidden:
                                    layout.lines = [line for line in layout.lines if not line.hidden]
                                    native = "\n".join(line.text for line in layout.lines)
                                    result.warnings.append(
                                        f"Page {index + 1}: {len(hidden)} line(s) of hidden text (white or "
                                        "microscopic) were ignored.")
                                layouts[index] = layout
                            except Exception as exc:
                                log.warning("layout of page %s of %s failed: %s", index + 1, name, exc)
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
        if plumber_pdf is not None:
            plumber_pdf.close()
    _add_blocks(result, layouts)

    if not result.text.strip():
        if ocr_failed:
            raise OCRUnavailableError(ocr_failed)
        raise NoTextExtractedError(f"No readable text was found in '{name}'.")
    return result


def _add_blocks(result: ExtractionResult, layouts: dict) -> None:
    """Structure for every page: font-based for pages with a layout, text rules otherwise."""
    native = [(page, layouts[page.number - 1]) for page in result.pages
              if page.method == "native" and page.number - 1 in layouts]
    for (page, _), blocks in zip(native, build_blocks([layout for _, layout in native])):
        page.blocks = blocks
    for page in result.pages:
        if not page.blocks and page.text.strip():
            page.blocks = text_blocks(page.text)
