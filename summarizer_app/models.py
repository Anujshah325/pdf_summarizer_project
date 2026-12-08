import uuid

from django.db import models


class Summary(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        PROCESSING = "processing", "Processing"
        DONE = "done", "Done"
        FAILED = "failed", "Failed"

    # A random id, so one visitor cannot guess the URL of another visitor's summary.
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    original_filename = models.CharField(max_length=255)
    length = models.CharField(max_length=16, default="medium")
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    progress = models.CharField(max_length=120, blank=True)
    summary = models.TextField(blank=True)
    extracted_text = models.TextField(blank=True)
    language = models.CharField(max_length=16, blank=True)
    language_confidence = models.FloatField(null=True, blank=True)
    translated = models.BooleanField(default=False)
    page_count = models.PositiveIntegerField(null=True, blank=True)
    ocr_pages = models.JSONField(default=list, blank=True)
    extraction_method = models.CharField(max_length=16, blank=True)
    warnings = models.JSONField(default=list, blank=True)
    timings = models.JSONField(default=dict, blank=True)
    error_code = models.CharField(max_length=32, blank=True)
    error_message = models.TextField(blank=True)
    # Grounding: which backend wrote the summary, and every sentence with its page
    # citations and fact-check verdict.
    backend = models.CharField(max_length=16, default="auto")
    strategy = models.CharField(max_length=16, blank=True)
    sentences = models.JSONField(default=list, blank=True)
    verification = models.JSONField(default=dict, blank=True)
    usage = models.JSONField(default=dict, blank=True)
    pages = models.JSONField(default=list, blank=True)  # [{number, text, method}] for the page viewer
    expanded_summary = models.TextField(blank=True)
    keywords = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "summaries"

    def __str__(self) -> str:
        return f"{self.original_filename} ({self.status})"

    @property
    def is_finished(self) -> bool:
        return self.status in {self.Status.DONE, self.Status.FAILED}

    @property
    def cited_pages(self) -> list[dict]:
        """Only the pages some sentence cites, for the evidence viewer."""
        cited = {n for s in self.sentences for n in s.get("pages") or []}
        return [p for p in self.pages if p.get("number") in cited]

    @property
    def download_text(self) -> str:
        """The summary with [p. N] citations, as it is downloaded."""
        if not self.sentences:
            return self.summary
        lines = []
        for s in self.sentences:
            pages = ", ".join(str(n) for n in s.get("pages") or [])
            flag = " [not verified]" if s.get("action") == "flagged" else ""
            lines.append(f"{s['text']}{f' [p. {pages}]' if pages else ''}{flag}")
        return "\n".join(lines)

    @property
    def download_name(self) -> str:
        stem = self.original_filename.rsplit(".", 1)[0] or "document"
        safe = "".join(c if c.isalnum() or c in "-_ ." else "_" for c in stem).strip() or "document"
        return f"{safe}_summary.txt"
