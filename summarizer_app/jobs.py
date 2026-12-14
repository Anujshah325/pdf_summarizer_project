"""Run summaries outside the request, so long PDFs and OCR do not time out the browser.

A daemon thread is enough for a single-process local server. For a multi-worker
deployment, replace start_job with a task queue (Celery, Django-Q, RQ).
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import close_old_connections, connection
from django.utils import timezone

from pdfsum import PDFSummarizerError, summarize_pdf

from .models import Summary

log = logging.getLogger(__name__)


def _run(summary_id, pdf_path: Path, in_thread: bool = False) -> None:
    if in_thread:
        close_old_connections()
    try:
        record = Summary.objects.get(pk=summary_id)
        record.status = Summary.Status.PROCESSING
        record.progress = "Starting"
        record.save(update_fields=["status", "progress"])

        def report(message: str) -> None:
            Summary.objects.filter(pk=summary_id).update(progress=message[:120])

        try:
            result = summarize_pdf(
                pdf_path, length=record.length, backend=record.backend, progress=report,
                display_name=record.original_filename,
            )
        except PDFSummarizerError as exc:
            record.status = Summary.Status.FAILED
            record.error_code = exc.code
            record.error_message = str(exc)
        except Exception as exc:  # unexpected: log it, show a generic message
            log.exception("Summary %s failed", summary_id)
            record.status = Summary.Status.FAILED
            record.error_code = "internal"
            record.error_message = f"Unexpected error while summarizing ({exc.__class__.__name__})."
        else:
            record.status = Summary.Status.DONE
            record.summary = result.summary
            record.extracted_text = result.extracted_text
            record.language = result.language
            record.language_confidence = result.language_confidence
            record.translated = result.translated
            record.page_count = result.page_count
            record.ocr_pages = result.ocr_pages
            record.extraction_method = result.extraction_method
            record.warnings = result.warnings
            record.timings = result.timings
            record.backend = result.backend
            record.strategy = result.strategy
            record.sentences = result.sentences
            record.verification = result.verification
            record.usage = result.usage
            record.pages = result.pages
            _index(record, report)
        record.progress = ""
        record.finished_at = timezone.now()
        record.save()
    finally:
        try:
            pdf_path.unlink(missing_ok=True)
        except OSError:
            log.warning("Could not delete upload %s", pdf_path)
        if in_thread:
            connection.close()  # each thread owns its own DB connection


def _index(record: Summary, report) -> None:
    """Embed the passages for Q&A now, so the first question is fast. Not fatal: on failure
    the document is indexed when it is first asked about."""
    from .vectorstore import index_summary

    report("Indexing for questions")
    started = time.perf_counter()
    try:
        chunks = index_summary(record)
    except Exception as exc:
        log.warning("Indexing summary %s failed: %s", record.pk, exc, exc_info=True)
        return
    record.timings = {**(record.timings or {}), "indexing_s": round(time.perf_counter() - started, 2),
                      "chunks": chunks}


def start_job(summary: Summary, pdf_path: Path) -> None:
    if settings.PDFSUM_RUN_SYNC:
        _run(summary.pk, pdf_path)
        return
    threading.Thread(
        target=_run, args=(summary.pk, pdf_path, True), daemon=True, name=f"summary-{summary.pk}"
    ).start()


STALE_AFTER = timedelta(minutes=30)


def fail_if_stale(record: Summary) -> None:
    """A job still unfinished after STALE_AFTER was lost (e.g. the server restarted)."""
    if not record.is_finished and timezone.now() - record.created_at > STALE_AFTER:
        record.status = Summary.Status.FAILED
        record.error_code = "interrupted"
        record.error_message = "This summary did not finish (the server may have restarted). Please upload the PDF again."
        record.progress = ""
        record.finished_at = timezone.now()
        record.save()
