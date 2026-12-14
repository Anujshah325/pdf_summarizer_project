"""JSON API for the React frontend (a separate project). Every endpoint lives under /api/.

Who owns a summary: the browser creates a random secret ("client key"), keeps it in
localStorage and sends it as the X-Client-Key header. The server stores only its SHA-256
hash, so a stolen database does not reveal keys. Nothing relies on cookies, so the API
works across origins (frontend and backend on different domains) without CSRF tokens:
a custom header cannot be sent cross-site unless CORS allows it.
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import threading
import uuid
from pathlib import Path
from collections import OrderedDict

from django.conf import settings
from django.core.cache import cache
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt

from pdfsum import DEFAULT_LENGTH, LENGTH_PRESETS
from pdfsum import gemini
from pdfsum.config import get_settings
from pdfsum.pipeline import BACKENDS
from pdfsum.sources import EXTENSIONS, sniff

from .jobs import fail_if_stale, start_job
from .models import Summary

log = logging.getLogger(__name__)

CLIENT_KEY_HEADER = "X-Client-Key"
_CLIENT_KEY = re.compile(r"[A-Za-z0-9_-]{32,128}")
HISTORY_SIZE = 20
MAX_QUESTION_CHARS = 500


def error(message: str, status: int, code: str = "") -> JsonResponse:
    return JsonResponse({"error": message, "code": code or str(status)}, status=status)


def owner_of(request) -> str | None:
    """SHA-256 of the caller's client key, or None when the header is missing or malformed."""
    key = request.headers.get(CLIENT_KEY_HEADER, "")
    if not _CLIENT_KEY.fullmatch(key):
        return None
    return hashlib.sha256(key.encode()).hexdigest()


def api(methods: tuple[str, ...], owner: bool = True):
    """JSON endpoint: method check, client-key check, and no HTML error pages."""

    def decorate(view):
        @csrf_exempt  # no cookies are used for auth, so there is nothing for CSRF to protect
        @functools.wraps(view)
        def wrapper(request, *args, **kwargs):
            if request.method not in methods:
                response = error(f"Method {request.method} is not allowed.", 405, "method_not_allowed")
                response["Allow"] = ", ".join(methods)
                return response
            if owner:
                request.owner = owner_of(request)
                if request.owner is None:
                    return error(f"Missing or invalid {CLIENT_KEY_HEADER} header.", 401, "no_client_key")
            try:
                return view(request, *args, **kwargs)
            except Exception:
                log.exception("API error in %s", view.__name__)
                return error("Unexpected server error.", 500, "internal")

        return wrapper

    return decorate


def owned(request, summary_id) -> Summary | None:
    """The summary, only if the caller's client key uploaded it (else None, reported as 404)."""
    record = Summary.objects.filter(pk=summary_id, owner=request.owner).first()
    if record is not None:
        fail_if_stale(record)
    return record


def not_found() -> JsonResponse:
    return error("Summary not found.", 404, "not_found")


def summary_json(record: Summary, detail: bool = True) -> dict:
    data = {
        "id": str(record.pk),
        "filename": record.original_filename,
        "status": record.status,
        "progress": record.progress,
        "finished": record.is_finished,
        "length": record.length,
        "backend": record.backend,
        "created_at": record.created_at.isoformat(),
        "finished_at": record.finished_at.isoformat() if record.finished_at else None,
    }
    if not detail:
        return data
    if record.status == Summary.Status.FAILED:
        data["error"] = {"code": record.error_code, "message": record.error_message}
    if record.status == Summary.Status.DONE:
        data.update(
            summary=record.summary,
            sentences=record.sentences,
            verification=record.verification,
            strategy=record.strategy,
            page_count=record.page_count,
            ocr_pages=record.ocr_pages,
            extraction_method=record.extraction_method,
            language=record.language,
            language_confidence=record.language_confidence,
            translated=record.translated,
            warnings=record.warnings,
            timings=record.timings,
            has_pages=bool(record.pages),
            expanded_summary=record.expanded_summary,
            keywords=record.keywords,
            suggested_questions=_suggestions(record),
        )
    return data


def _suggestions(record: Summary) -> list[str]:
    from .vectorstore import suggested_questions

    return suggested_questions(record)


# --- service ------------------------------------------------------------------------------

@api(("GET",), owner=False)
def health(request):
    return JsonResponse({"status": "ok"})


@api(("GET",), owner=False)
def config(request):
    """What the frontend needs to build its upload form."""
    return JsonResponse({
        "lengths": list(LENGTH_PRESETS),
        "default_length": DEFAULT_LENGTH,
        # A cloud server (MODEL_MODE=cloud) has no local models to offer.
        "backends": [b for b in BACKENDS if not (get_settings().cloud and b == "local")],
        "model_mode": get_settings().model_mode,
        "gemini_enabled": bool(get_settings().gemini_api_key),
        "max_upload_mb": settings.PDFSUM_MAX_UPLOAD_MB,
        "max_question_chars": MAX_QUESTION_CHARS,
        "client_key_header": CLIENT_KEY_HEADER,
    })


# --- summaries ----------------------------------------------------------------------------

@api(("GET", "POST"))
def summaries(request):
    if request.method == "GET":
        records = Summary.objects.filter(owner=request.owner)[:HISTORY_SIZE]
        return JsonResponse({"results": [summary_json(r, detail=False) for r in records]})
    return _create(request)


def _create(request):
    uploaded = request.FILES.get("file") or request.FILES.get("pdf_file")
    if uploaded is None:
        return error("Please choose a file to upload.", 400, "no_file")
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in EXTENSIONS:
        return error("Supported files: PDF, Word (.docx), PNG and JPEG.", 400, "unsupported_file")
    if uploaded.size > settings.PDFSUM_MAX_UPLOAD_MB * 1024 * 1024:
        return error(f"The file is larger than {settings.PDFSUM_MAX_UPLOAD_MB} MB.", 413, "too_large")
    head = uploaded.read(1024)
    uploaded.seek(0)
    if sniff(head) != EXTENSIONS[suffix]:  # the content must match the name: never trust the extension
        return error(f"That file is not a valid {suffix[1:].upper()} file.", 400, "unsupported_file")
    length = request.POST.get("length", DEFAULT_LENGTH)
    if length not in LENGTH_PRESETS:
        length = DEFAULT_LENGTH
    backend = request.POST.get("backend", "auto")
    if backend not in BACKENDS:
        backend = "auto"
    if backend == "local" and get_settings().cloud:
        return error("This server has no local models. Choose Gemini.", 400, "local_off")
    if backend == "gemini" and not get_settings().gemini_api_key:
        return error("Gemini is not configured on this server. Choose the local model.", 400, "gemini_off")

    # Store under a random name: never trust the uploaded filename for paths.
    pdf_path = settings.PDFSUM_UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with pdf_path.open("wb") as destination:
        for chunk in uploaded.chunks():
            destination.write(chunk)

    record = Summary.objects.create(original_filename=uploaded.name[:255], length=length, backend=backend,
                                    owner=request.owner)
    start_job(record, pdf_path)
    record.refresh_from_db()
    return JsonResponse(summary_json(record), status=201)


@api(("GET",))
def summary_detail(request, summary_id):
    record = owned(request, summary_id)
    return JsonResponse(summary_json(record)) if record else not_found()


@api(("GET",))
def summary_download(request, summary_id):
    record = owned(request, summary_id)
    if record is None:
        return not_found()
    if record.status != Summary.Status.DONE:
        return error("The summary is not ready yet.", 409, "not_ready")
    response = HttpResponse(record.download_text, content_type="text/plain; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="{record.download_name}"'
    return response


@api(("GET",))
def page_text(request, summary_id, number):
    record = owned(request, summary_id)
    if record is None:
        return not_found()
    page = next((p for p in record.pages if p.get("number") == number), None)
    if page is None:
        return error("No such page.", 404, "no_page")
    # Citations quote the English text that was checked, so show it when the page was translated.
    english = page.get("english")
    return JsonResponse({"number": page["number"], "text": english or page["text"], "method": page["method"],
                         "translated": bool(english), "original": page["text"] if english else ""})


# --- Gemini extras ------------------------------------------------------------------------

def _rate_limited(owner: str) -> bool:
    key = f"rate:{owner}"
    cache.add(key, 0, timeout=60)
    try:
        count = cache.incr(key)
    except ValueError:  # expired between add and incr
        cache.set(key, 1, timeout=60)
        count = 1
    return count > settings.PDFSUM_GEMINI_RATE_PER_MIN


def _gemini_action(request, summary_id, field: str, action):
    record = owned(request, summary_id)
    if record is None:
        return not_found()
    if record.status != Summary.Status.DONE:
        return error("The summary is not ready yet.", 409, "not_ready")
    cached = getattr(record, field)
    if cached:
        return JsonResponse({"result": cached, "cached": True})
    if _rate_limited(request.owner):
        return error("Too many requests. Please wait a minute.", 429, "rate_limited")
    try:
        result = action(record.summary, record.extracted_text)
    except gemini.GeminiNotConfigured as exc:
        return error(str(exc), 503, "gemini_off")
    except gemini.GeminiError as exc:
        return error(str(exc), 502, "gemini_error")
    setattr(record, field, result)
    record.save(update_fields=[field])
    return JsonResponse({"result": result, "cached": False})


@api(("POST",))
def expand_summary(request, summary_id):
    return _gemini_action(request, summary_id, "expanded_summary", gemini.expand_summary)


@api(("POST",))
def generate_keywords(request, summary_id):
    return _gemini_action(request, summary_id, "keywords", gemini.extract_keywords)


# --- document Q&A -------------------------------------------------------------------------

_RETRIEVER_CACHE_SIZE = 8
_retrievers: "OrderedDict[str, object]" = OrderedDict()
_retrievers_lock = threading.Lock()


def _retriever_for(record: Summary):
    """Retriever over the stored embeddings, kept for the last few documents asked about."""
    from .vectorstore import retriever_for

    key = str(record.pk)
    with _retrievers_lock:
        if key in _retrievers:
            _retrievers.move_to_end(key)
            return _retrievers[key]
    retriever = retriever_for(record)
    with _retrievers_lock:
        _retrievers[key] = retriever
        while len(_retrievers) > _RETRIEVER_CACHE_SIZE:
            _retrievers.popitem(last=False)
    return retriever


def _question_from(request) -> str:
    if request.content_type == "application/json":
        try:
            body = json.loads(request.body or b"{}")
        except ValueError:
            return ""
        value = body.get("question") if isinstance(body, dict) else ""
    else:
        value = request.POST.get("question")
    return " ".join(str(value or "").split())


@api(("POST",))
def ask_question(request, summary_id):
    from pdfsum import PDFSummarizerError
    from pdfsum.qa import answer_question

    record = owned(request, summary_id)
    if record is None:
        return not_found()
    if record.status != Summary.Status.DONE:
        return error("The summary is not ready yet.", 409, "not_ready")
    question = _question_from(request)
    if not question:
        return error("Please type a question.", 400, "no_question")
    if len(question) > MAX_QUESTION_CHARS:
        return error(f"Questions are limited to {MAX_QUESTION_CHARS} characters.", 400, "too_long")
    if not record.pages:
        return error("This summary was made before Q&A existed. Please upload the PDF again.", 409, "no_pages")
    if _rate_limited(request.owner):
        return error("Too many requests. Please wait a minute.", 429, "rate_limited")
    backend = "local" if record.backend == "local" else "auto"
    try:
        answer = answer_question(question, retriever=_retriever_for(record), backend=backend)
    except PDFSummarizerError as exc:  # LLM or model-loading problems, with user-safe messages
        return error(str(exc), 502, "qa_error")
    data = answer.to_dict()
    return JsonResponse({k: data[k] for k in ("question", "answer", "answerable", "citations", "backend", "reason",
                                              "parts")})


# --- research agents (several documents) ----------------------------------------------------------

def _research_request(request) -> tuple[str, list[str]]:
    try:
        body = json.loads(request.body or b"{}") if request.content_type == "application/json" else request.POST
    except ValueError:
        return "", []
    if not hasattr(body, "get"):
        return "", []
    question = " ".join(str(body.get("question") or "").split())
    documents = body.get("documents") or []
    if not isinstance(documents, list):
        documents = [documents]
    return question, [str(d) for d in documents][:50]


@api(("POST",))
def research(request):
    """Answer across the caller's documents. The strategist sends a factual question about one
    document to the fast cited Q&A; anything else goes to the ADK agents (needs Gemini)."""
    from pdfsum import PDFSummarizerError
    from pdfsum.qa import answer_question

    from .agents import route, run_agents

    question, wanted = _research_request(request)
    if not question:
        return error("Please type a question.", 400, "no_question")
    if len(question) > MAX_QUESTION_CHARS:
        return error(f"Questions are limited to {MAX_QUESTION_CHARS} characters.", 400, "too_long")
    records = Summary.objects.filter(owner=request.owner, status=Summary.Status.DONE).exclude(pages=[])
    if wanted:
        try:
            ids = [uuid.UUID(d) for d in wanted]
        except ValueError:
            return error("Unknown document id.", 400, "bad_document")
        records = records.filter(pk__in=ids)
    records = list(records.order_by("-created_at")[:20])
    if not records:
        return error("There are no finished documents to search.", 404, "no_documents")
    if _rate_limited(request.owner):
        return error("Too many requests. Please wait a minute.", 429, "rate_limited")

    if route(question, len(records)) == "qa":
        record = records[0]
        backend = "local" if record.backend == "local" else "auto"
        try:
            answer = answer_question(question, retriever=_retriever_for(record), backend=backend)
        except PDFSummarizerError as exc:
            return error(str(exc), 502, "qa_error")
        def cites(citations):
            return [{"document": str(record.pk), "label": "D1", "page": c["page"]}
                    for c in dict((c["page"], c) for c in citations).values()]

        if answer.parts:  # a multi-part question: one sentence (and one step) per part
            sentences = [{"text": f"{p['question']} {p['answer']}",
                          "verdict": "supported" if p["answerable"] else "not_found",
                          "citations": cites(p["citations"])} for p in answer.parts]
            steps = [{"tool": "answer_question", "args": {"document": "D1", "question": p["question"]}}
                     for p in answer.parts]
        else:
            sentences = [{"text": answer.answer, "verdict": "supported",
                          "citations": cites(answer.citations)}] if answer.answerable else []
            steps = [{"tool": "answer_question", "args": {"document": "D1"}}]
        return JsonResponse({
            "question": question, "route": "qa", "answer": answer.answer, "answerable": answer.answerable,
            "sentences": sentences, "parts": answer.parts,
            "documents": [{"label": "D1", "id": str(record.pk), "filename": record.original_filename}],
            "steps": steps,
        })
    if not get_settings().gemini_api_key:
        return error("Questions across several documents need Gemini (set GEMINI_API_KEY). "
                     "Ask about one document at a time instead.", 400, "gemini_off")
    try:
        result = run_agents(question, records)
    except PDFSummarizerError as exc:
        return error(str(exc), 502, "agent_error")
    except Exception:  # ADK / network failures: log, answer with a safe message
        log.exception("research agents failed")
        return error("The research agents failed. Please try again.", 502, "agent_error")
    return JsonResponse(result.to_dict())
