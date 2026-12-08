import logging
import threading
import uuid
from collections import OrderedDict

from django.conf import settings
from django.core.cache import cache
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from pdfsum import DEFAULT_LENGTH, LENGTH_PRESETS
from pdfsum import gemini
from pdfsum.config import get_settings
from pdfsum.pipeline import BACKENDS

from .jobs import fail_if_stale, start_job
from .models import Summary

log = logging.getLogger(__name__)

SESSION_KEY = "summary_ids"
HISTORY_SIZE = 10


def _remember(request, summary_id) -> None:
    ids = [i for i in request.session.get(SESSION_KEY, []) if i != str(summary_id)]
    request.session[SESSION_KEY] = [str(summary_id)] + ids[: HISTORY_SIZE - 1]


def _owned_summary(request, summary_id) -> Summary:
    """Only the browser session that uploaded a PDF may see its summary."""
    if str(summary_id) not in request.session.get(SESSION_KEY, []):
        raise Http404("Summary not found")
    return get_object_or_404(Summary, pk=summary_id)


def _upload_error(request, message: str, status: int = 400):
    return render(request, "summarizer_app/upload.html", _upload_context(request, error=message), status=status)


def _upload_context(request, **extra):
    ids = request.session.get(SESSION_KEY, [])
    history = list(Summary.objects.filter(pk__in=ids)) if ids else []
    return {
        "lengths": list(LENGTH_PRESETS),
        "default_length": DEFAULT_LENGTH,
        "gemini_enabled": bool(get_settings().gemini_api_key),
        "max_upload_mb": settings.PDFSUM_MAX_UPLOAD_MB,
        "history": history,
        **extra,
    }


@require_http_methods(["GET", "POST"])
def upload_pdf(request):
    if request.method == "GET":
        return render(request, "summarizer_app/upload.html", _upload_context(request))

    uploaded = request.FILES.get("pdf_file")
    if uploaded is None:
        return _upload_error(request, "Please choose a PDF file to upload.")
    if not uploaded.name.lower().endswith(".pdf"):
        return _upload_error(request, "Only .pdf files are supported.")
    if uploaded.size > settings.PDFSUM_MAX_UPLOAD_MB * 1024 * 1024:
        return _upload_error(request, f"The file is larger than {settings.PDFSUM_MAX_UPLOAD_MB} MB.", status=413)
    head = uploaded.read(1024)
    uploaded.seek(0)
    if b"%PDF-" not in head:
        return _upload_error(request, "That file is not a valid PDF.")
    length = request.POST.get("length", DEFAULT_LENGTH)
    if length not in LENGTH_PRESETS:
        length = DEFAULT_LENGTH
    backend = request.POST.get("backend", "auto")
    if backend not in BACKENDS:
        backend = "auto"
    if backend == "gemini" and not get_settings().gemini_api_key:
        return _upload_error(request, "Gemini is not configured on this server. Choose the local model.")

    # Store under a random name: never trust the uploaded filename for paths.
    pdf_path = settings.PDFSUM_UPLOAD_DIR / f"{uuid.uuid4().hex}.pdf"
    with pdf_path.open("wb") as destination:
        for chunk in uploaded.chunks():
            destination.write(chunk)

    record = Summary.objects.create(original_filename=uploaded.name[:255], length=length, backend=backend)
    _remember(request, record.pk)
    start_job(record, pdf_path)
    return redirect("summary_detail", summary_id=record.pk)


@require_GET
def summary_detail(request, summary_id):
    record = _owned_summary(request, summary_id)
    fail_if_stale(record)
    return render(
        request,
        "summarizer_app/summary.html",
        {"record": record, "gemini_enabled": bool(get_settings().gemini_api_key)},
    )


@require_GET
def summary_status(request, summary_id):
    record = _owned_summary(request, summary_id)
    fail_if_stale(record)
    return JsonResponse({"status": record.status, "progress": record.progress, "finished": record.is_finished})


@require_GET
def summary_download(request, summary_id):
    record = _owned_summary(request, summary_id)
    if record.status != Summary.Status.DONE:
        raise Http404("Summary not ready")
    response = HttpResponse(record.download_text, content_type="text/plain; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="{record.download_name}"'
    return response


def _rate_limited(request) -> bool:
    if not request.session.session_key:
        request.session.save()
    key = f"gemini-rate:{request.session.session_key}"
    cache.add(key, 0, timeout=60)
    try:
        count = cache.incr(key)
    except ValueError:  # expired between add and incr
        cache.set(key, 1, timeout=60)
        count = 1
    return count > settings.PDFSUM_GEMINI_RATE_PER_MIN


def _gemini_action(request, summary_id, field: str, action):
    try:
        record = _owned_summary(request, summary_id)
    except Http404:
        return JsonResponse({"error": "Summary not found."}, status=404)
    if record.status != Summary.Status.DONE:
        return JsonResponse({"error": "The summary is not ready yet."}, status=409)
    cached = getattr(record, field)
    if cached:
        return JsonResponse({"result": cached, "cached": True})
    if _rate_limited(request):
        return JsonResponse({"error": "Too many requests. Please wait a minute."}, status=429)
    try:
        result = action(record.summary, record.extracted_text)
    except gemini.GeminiNotConfigured as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except gemini.GeminiError as exc:
        return JsonResponse({"error": str(exc)}, status=502)
    except Exception:
        log.exception("Gemini %s failed for %s", field, summary_id)
        return JsonResponse({"error": "Unexpected server error."}, status=500)
    setattr(record, field, result)
    record.save(update_fields=[field])
    return JsonResponse({"result": result, "cached": False})


@require_POST
def expand_summary(request, summary_id):
    return _gemini_action(request, summary_id, "expanded_summary", gemini.expand_summary)


@require_POST
def generate_keywords(request, summary_id):
    return _gemini_action(request, summary_id, "keywords", gemini.extract_keywords)


# --- document Q&A ------------------------------------------------------------------------

MAX_QUESTION_CHARS = 500
_RETRIEVER_CACHE_SIZE = 8
_retrievers: "OrderedDict[str, object]" = OrderedDict()
_retrievers_lock = threading.Lock()


def _retriever_for(record: Summary):
    """Passage index (embeddings) per summary, kept for the last few documents asked about."""
    from pdfsum.document import Document, Page
    from pdfsum.qa import Retriever

    key = str(record.pk)
    with _retrievers_lock:
        if key in _retrievers:
            _retrievers.move_to_end(key)
            return _retrievers[key]
    # Q&A models read English: a translated document is searched through its English pages.
    document = Document(record.original_filename,
                        [Page(p["number"], p.get("english") or p["text"], p["method"]) for p in record.pages])
    retriever = Retriever(document)
    with _retrievers_lock:
        _retrievers[key] = retriever
        while len(_retrievers) > _RETRIEVER_CACHE_SIZE:
            _retrievers.popitem(last=False)
    return retriever


@require_POST
def ask_question(request, summary_id):
    from pdfsum import PDFSummarizerError
    from pdfsum.qa import answer_question

    try:
        record = _owned_summary(request, summary_id)
    except Http404:
        return JsonResponse({"error": "Summary not found."}, status=404)
    if record.status != Summary.Status.DONE:
        return JsonResponse({"error": "The summary is not ready yet."}, status=409)
    question = " ".join((request.POST.get("question") or "").split())
    if not question:
        return JsonResponse({"error": "Please type a question."}, status=400)
    if len(question) > MAX_QUESTION_CHARS:
        return JsonResponse({"error": f"Questions are limited to {MAX_QUESTION_CHARS} characters."}, status=400)
    if not record.pages:
        return JsonResponse({"error": "This summary was made before Q&A existed. Please upload the PDF again."},
                            status=409)
    if _rate_limited(request):
        return JsonResponse({"error": "Too many requests. Please wait a minute."}, status=429)
    backend = "local" if record.backend == "local" else "auto"
    try:
        answer = answer_question(question, retriever=_retriever_for(record), backend=backend)
    except PDFSummarizerError as exc:  # LLM or model-loading problems, with user-safe messages
        return JsonResponse({"error": str(exc)}, status=502)
    except Exception:
        log.exception("Q&A failed for %s", summary_id)
        return JsonResponse({"error": "Unexpected server error."}, status=500)
    data = answer.to_dict()
    return JsonResponse({k: data[k] for k in ("question", "answer", "answerable", "citations", "backend", "reason")})


@require_GET
def page_text(request, summary_id, number):
    record = _owned_summary(request, summary_id)
    page = next((p for p in record.pages if p.get("number") == number), None)
    if page is None:
        raise Http404("No such page")
    # Citations quote the English text that was checked, so show it when the page was translated.
    english = page.get("english")
    return JsonResponse({"number": page["number"], "text": english or page["text"], "method": page["method"],
                         "translated": bool(english), "original": page["text"] if english else ""})
