"""Read any supported file into pages of text and structure blocks.

    PDF          extraction.extract_text (native text layer, OCR per page when needed)
    Word (.docx) paragraphs and tables in document order; headings from the paragraph styles
                 (Title, Heading 1-9); pages follow Word's own page-break markers when the
                 file has them, otherwise sections of about PSEUDO_PAGE_CHARS characters
    PNG / JPEG   one page; Tesseract OCR, or Gemini reading the image when Tesseract is not
                 installed (or found no text) and GEMINI_API_KEY is set

The type is decided by the file's first bytes, never by its name.
"""
from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path
from typing import Callable

from .config import get_settings
from .errors import (
    CorruptedPDFError,
    NoTextExtractedError,
    OCRUnavailableError,
    PDFNotFoundError,
    TooManyPagesError,
    UnsupportedFileError,
)
from .extraction import MAX_RENDER_PIXELS, ExtractionResult, PageText, extract_text
from .structure import Block, blocks_text, table_block, text_blocks

log = logging.getLogger(__name__)

KINDS = ("pdf", "docx", "image")
EXTENSIONS = {".pdf": "pdf", ".docx": "docx", ".png": "image", ".jpg": "image", ".jpeg": "image"}
PSEUDO_PAGE_CHARS = 3000
GEMINI_IMAGE_SIDE = 3072  # longest side of an image sent to Gemini

TRANSCRIBE_PROMPT = """Transcribe ALL text in this image exactly as written, in reading order.
- Put each heading on its own line.
- Write each table row on its own line with cells separated by " | ", header row first.
- Do not describe the image, summarize, translate or add anything. Output only the text.
- If there is no text, output nothing."""


def sniff(head: bytes) -> str | None:
    """'pdf', 'docx', 'image' or None, from the first bytes of a file."""
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff"):
        return "image"
    if head.startswith(b"PK\x03\x04"):
        return "docx"  # a zip; confirmed as Word when opened
    return None


def detect_kind(path: Path, name: str) -> str:
    if not path.is_file():
        raise PDFNotFoundError(f"File not found: {path}")
    with path.open("rb") as fh:
        kind = sniff(fh.read(1024))
    if kind == "docx":
        try:
            with zipfile.ZipFile(path) as archive:
                if "word/document.xml" not in archive.namelist():
                    kind = None
        except zipfile.BadZipFile:
            kind = None
    if kind is None:
        raise UnsupportedFileError(f"'{name}' is not a PDF, Word (.docx), PNG or JPEG file.")
    return kind


def extract_document(path: str | Path, *, progress: Callable[[str], None] | None = None,
                     display_name: str | None = None) -> ExtractionResult:
    path = Path(path)
    name = display_name or path.name
    kind = detect_kind(path, name)
    if kind == "pdf":
        return extract_text(path, progress=progress, display_name=name)
    if kind == "docx":
        return extract_docx(path, name)
    return extract_image(path, name, progress)


# --- Word -----------------------------------------------------------------------------------

def _heading_level(style_name: str) -> int:
    name = (style_name or "").strip().lower()
    if name == "title":
        return 1
    if name.startswith("heading"):
        digits = "".join(ch for ch in name if ch.isdigit())
        return min(int(digits), 3) if digits else 1
    return 0


def _table_rows(table) -> list[list[str]]:
    """Cell texts row by row; a merged cell (repeated by python-docx) counts once."""
    rows = []
    for row in table.rows:
        cells, seen = [], set()
        for cell in row.cells:
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            cells.append(cell.text)
        rows.append(cells)
    return rows


def _starts_new_page(element) -> bool:
    return bool(element.xpath('.//w:br[@w:type="page"]') or element.xpath(".//w:lastRenderedPageBreak")
                or element.xpath(".//w:pPr/w:pageBreakBefore"))


def extract_docx(path: Path, name: str) -> ExtractionResult:
    try:
        from docx import Document as WordDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        word = WordDocument(str(path))
    except Exception as exc:
        raise CorruptedPDFError(f"'{name}' is damaged or not a valid Word document.") from exc

    pages: list[list[Block]] = [[]]
    had_breaks = False
    for element in word.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            if _starts_new_page(element) and pages[-1]:
                pages.append([])
                had_breaks = True
            paragraph = Paragraph(element, word)
            text = " ".join(paragraph.text.split())
            if not text:
                continue
            level = _heading_level(paragraph.style.name if paragraph.style is not None else "")
            pages[-1].append(Block("heading", text, level) if level else Block("text", text))
        elif tag == "tbl":
            block = table_block(_table_rows(Table(element, word)))
            if block:
                pages[-1].append(block)
    if not had_breaks:
        pages = _pseudo_pages([b for page in pages for b in page])
    pages = [p for p in pages if p]
    if len(pages) > get_settings().max_pages:
        raise TooManyPagesError(f"'{name}' has {len(pages)} pages; the limit is {get_settings().max_pages}.")
    result = ExtractionResult([PageText(i + 1, blocks_text(b), "native", b) for i, b in enumerate(pages)])
    if not result.text.strip():
        raise NoTextExtractedError(f"No readable text was found in '{name}'.")
    if not had_breaks and len(pages) > 1:
        result.warnings.append("This Word file has no page information; 'pages' are sections of the text.")
    return result


def _pseudo_pages(blocks: list[Block]) -> list[list[Block]]:
    pages: list[list[Block]] = [[]]
    size = 0
    for block in blocks:
        # Start a new page before a heading or once the page is full, never inside a block.
        if pages[-1] and (size >= PSEUDO_PAGE_CHARS or (block.kind == "heading" and size >= PSEUDO_PAGE_CHARS / 2)):
            pages.append([])
            size = 0
        pages[-1].append(block)
        size += len(block.text)
    return pages


# --- images ---------------------------------------------------------------------------------

def _load_image(path: Path, name: str):
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as probe:
            probe.verify()  # truncated / corrupt files fail here
        image = Image.open(path)
        image.load()
    except Image.DecompressionBombError as exc:
        raise CorruptedPDFError(f"'{name}' is too large an image to read.") from exc
    except Exception as exc:
        raise CorruptedPDFError(f"'{name}' is damaged or not a valid image.") from exc
    image = ImageOps.exif_transpose(image)  # phone photos are often stored rotated
    if max(image.size) > MAX_RENDER_PIXELS:
        image.thumbnail((MAX_RENDER_PIXELS, MAX_RENDER_PIXELS))
    return image


def _gemini_transcribe(image) -> str:
    from .llm import get_client

    copy = image.convert("RGB")
    copy.thumbnail((GEMINI_IMAGE_SIDE, GEMINI_IMAGE_SIDE))
    buffer = io.BytesIO()
    copy.save(buffer, format="PNG")
    reply = get_client().generate(TRANSCRIBE_PROMPT, images=[("image/png", buffer.getvalue())])
    return reply.text


def extract_image(path: Path, name: str, progress: Callable[[str], None] | None = None) -> ExtractionResult:
    from .extraction import _ocr_image
    from .llm import LLMError

    settings = get_settings()
    image = _load_image(path, name)
    warnings: list[str] = []
    text = ""
    if settings.tesseract_cmd:
        if progress:
            progress("Reading the image (OCR)")
        try:
            text = _ocr_image(image.convert("L"), settings.ocr_langs)
        except OCRUnavailableError as exc:
            warnings.append(str(exc))
    if not text.strip() and settings.gemini_api_key:
        if progress:
            progress("Reading the image with Gemini")
        try:
            text = _gemini_transcribe(image)
            warnings.append("The text was read from the image by Gemini.")
        except LLMError as exc:
            warnings.append(f"Gemini could not read the image: {exc}")
    if not text.strip():
        if not settings.tesseract_cmd and not settings.gemini_api_key:
            raise OCRUnavailableError("Reading text from images needs Tesseract (TESSERACT_CMD) or a Gemini API key.")
        raise NoTextExtractedError(f"No readable text was found in '{name}'.")
    return ExtractionResult([PageText(1, text, "ocr", text_blocks(text))], warnings)
