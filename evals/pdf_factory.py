"""Build test PDFs whose exact text is known: native, scanned (image-only), mixed,
encrypted, corrupted and blank. Used by both the pytest suite and the evals."""
from __future__ import annotations

import random
from pathlib import Path

from fpdf import FPDF
from PIL import Image, ImageFilter

_REPLACEMENTS = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}


def _latin1(text: str) -> str:
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def make_text_pdf(path: Path, title: str, body: str) -> Path:
    """A normal PDF with a real text layer."""
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.multi_cell(0, 9, _latin1(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", size=12)
    for paragraph in body.split("\n\n"):
        pdf.multi_cell(0, 6.5, _latin1(paragraph.strip()), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


def make_sections_pdf(path: Path, sections: list[tuple[str, str]]) -> Path:
    """One (title, body) section per page, so every fact's page number is known."""
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    for title, body in sections:
        pdf.add_page()
        pdf.set_font("Helvetica", style="B", size=16)
        pdf.multi_cell(0, 9, _latin1(title), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        pdf.set_font("Helvetica", size=12)
        for paragraph in body.split("\n\n"):
            pdf.multi_cell(0, 6.5, _latin1(paragraph.strip()), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


def _degrade(image: Image.Image, seed: int) -> Image.Image:
    """Make a clean render look like a photocopy: slight skew, blur and speckle noise."""
    rng = random.Random(seed)
    image = image.convert("L").rotate(rng.uniform(-0.8, 0.8), expand=True, fillcolor=255)
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    pixels = image.load()
    width, height = image.size
    for _ in range(width * height // 400):
        x, y = rng.randrange(width), rng.randrange(height)
        pixels[x, y] = rng.choice((0, 90, 200))
    return image


def make_scanned_pdf(source_pdf: Path, path: Path, dpi: int = 200, seed: int = 7) -> Path:
    """Render each page to an image and save an image-only PDF (no text layer)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(source_pdf))
    images = []
    try:
        for index in range(len(pdf)):
            bitmap = pdf[index].render(scale=dpi / 72)
            images.append(_degrade(bitmap.to_pil(), seed + index))
    finally:
        pdf.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, "PDF", resolution=dpi, save_all=True, append_images=images[1:])
    return path


def make_mixed_pdf(native_pdf: Path, scanned_pdf: Path, path: Path) -> Path:
    """Page 1 has a text layer, page 2 is image-only."""
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    writer.add_page(PdfReader(str(native_pdf)).pages[0])
    writer.add_page(PdfReader(str(scanned_pdf)).pages[0])
    with path.open("wb") as fh:
        writer.write(fh)
    return path


def make_encrypted_pdf(source_pdf: Path, path: Path, password: str = "secret") -> Path:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for page in PdfReader(str(source_pdf)).pages:
        writer.add_page(page)
    writer.encrypt(user_password=password, owner_password=password)
    with path.open("wb") as fh:
        writer.write(fh)
    return path


def make_corrupted_pdf(path: Path) -> Path:
    path.write_bytes(b"%PDF-1.7\n1 0 obj << /Type /Catalog >> this is not a real pdf body\n%%EOF")
    return path


def make_not_a_pdf(path: Path) -> Path:
    path.write_text("This is a plain text file with a .pdf extension.\n", encoding="utf-8")
    return path


def make_blank_pdf(path: Path) -> Path:
    pdf = FPDF(format="A4")
    pdf.add_page()
    pdf.output(str(path))
    return path


def make_many_pages_pdf(path: Path, pages: int) -> Path:
    pdf = FPDF(format="A4")
    pdf.set_font("Helvetica", size=12)
    for number in range(pages):
        pdf.add_page()
        pdf.cell(0, 10, f"Page {number + 1} of a long document with enough text to count.")
    pdf.output(str(path))
    return path
