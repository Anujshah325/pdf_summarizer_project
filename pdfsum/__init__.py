"""PDF summarizer core: extraction (with per-page OCR), cleanup, language detection,
optional translation and map-reduce summarization."""
from .errors import PDFSummarizerError
from .pipeline import SummaryResult, summarize_pdf
from .summarizer import DEFAULT_LENGTH, LENGTH_PRESETS

__all__ = ["PDFSummarizerError", "SummaryResult", "summarize_pdf", "DEFAULT_LENGTH", "LENGTH_PRESETS"]
