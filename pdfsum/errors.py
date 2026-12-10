"""Exceptions raised by the pipeline. Each carries a message that is safe to show a user."""


class PDFSummarizerError(Exception):
    """Base class for every expected failure in the pipeline."""

    code = "error"


class PDFNotFoundError(PDFSummarizerError):
    code = "not_found"


class NotAPDFError(PDFSummarizerError):
    code = "not_a_pdf"


class EncryptedPDFError(PDFSummarizerError):
    code = "encrypted"


class CorruptedPDFError(PDFSummarizerError):
    code = "corrupted"


class TooManyPagesError(PDFSummarizerError):
    code = "too_many_pages"


class NoTextExtractedError(PDFSummarizerError):
    code = "no_text"


class OCRUnavailableError(PDFSummarizerError):
    code = "ocr_unavailable"


class ModelLoadError(PDFSummarizerError):
    code = "model_load"


class UnsupportedFileError(PDFSummarizerError):
    code = "unsupported_file"
