"""PDF summarizer core: extraction (with per-page OCR), cleanup, language detection,
optional translation and map-reduce summarization."""
from .errors import PDFSummarizerError
from .pipeline import SummaryResult, summarize_pdf

summarize_document = summarize_pdf  # PDF, Word or image: the type is read from the file
from .summarizer import DEFAULT_LENGTH, LENGTH_PRESETS

__all__ = ["PDFSummarizerError", "SummaryResult", "summarize_pdf", "summarize_document", "DEFAULT_LENGTH", "LENGTH_PRESETS"]
