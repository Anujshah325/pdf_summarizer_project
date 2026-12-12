"""The single PDF -> verified, cited summary pipeline used by the CLI, the web app and the evals.

    extract pages -> clean -> detect language -> (translate per page) ->
    draft with a backend -> verify each sentence -> correct -> result
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .config import get_settings
from .document import Document, Page
from .safety import OPINION_WARNING, find_injections, injection_warning, is_opinion
from .sources import extract_document
from .language import detect_language
from .llm import LLMNotConfigured, LLMUsage, get_client
from .summarizer import DEFAULT_LENGTH, LENGTH_PRESETS
from .verify import MISATTRIBUTED, SUPPORTED, UNSUPPORTED, DraftSentence, Verdict

log = logging.getLogger(__name__)

BACKENDS = ("auto", "local", "gemini")
STRATEGIES = ("auto", "stuff", "map_reduce")
CORRECTIONS = ("auto", "flag", "drop", "regenerate")


@dataclass
class SummaryResult:
    source_name: str
    summary: str
    length: str
    backend: str
    strategy: str
    was_summarized: bool
    page_count: int
    ocr_pages: list[int]
    extraction_method: str
    language: str
    language_confidence: float
    translated: bool
    extracted_text: str
    chunks: int
    sentences: list[dict] = field(default_factory=list)  # text, pages, verdict, score, action
    verification: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    pages: list[dict] = field(default_factory=list)  # number, text, method (for citations in the UI)
    translated_text: str = ""  # the English text that was checked, when translated
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --- shared, lazily loaded components ------------------------------------------------

_model_lock = threading.Lock()
_summarizer = None
_translator = None
_translator_error: str | None = None


def get_summarizer():
    """Load the local summarization model once per process."""
    global _summarizer
    _no_local_models()
    with _model_lock:
        if _summarizer is None:
            from .summarizer import Summarizer

            _summarizer = Summarizer(get_settings().summarizer_model)
        return _summarizer


def _page_records(document: Document, english: Document | None) -> list[dict]:
    """Pages for the viewer and Q&A; a translated document also keeps each page's English text."""
    english_by_number = {p.number: p.text for p in english.pages} if english else {}
    records = []
    for page in document.pages:
        record = {"number": page.number, "text": page.text, "method": page.method}
        if page.number in english_by_number:
            record["english"] = english_by_number[page.number]
        elif page.blocks:  # structure is in the original language; a translated page uses its English text
            record["blocks"] = [block.to_dict() for block in page.blocks]
        records.append(record)
    return records


def get_translator():
    """Load the translation model once per process; returns None if it cannot load."""
    global _translator, _translator_error
    with _model_lock:
        if _translator is None and _translator_error is None and get_settings().cloud:
            from .cloud import GeminiTranslator

            _translator = GeminiTranslator()
        if _translator is None and _translator_error is None:
            from .translator import Translator

            try:
                _translator = Translator(get_settings().translation_model)
            except Exception as exc:
                _translator_error = str(exc)
                log.warning("Translation disabled: %s", exc)
        return _translator


def _no_local_models() -> None:
    if get_settings().cloud:
        raise LLMNotConfigured("This server runs without local models (MODEL_MODE=cloud) and needs "
                               "Gemini: set GEMINI_API_KEY.")


def get_verifier():
    from .verify import get_verifier as _get

    return _get()


def resolve_backend(name: str | None) -> str:
    name = name or get_settings().default_backend
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if name == "auto":
        return "gemini" if get_settings().gemini_api_key else "local"
    return name


def make_backend(name: str, strategy: str = "auto", client=None):
    from .backends import GeminiBackend, LocalBackend

    if name == "local":
        return LocalBackend(get_summarizer())
    return GeminiBackend(client or get_client(), strategy=strategy)


# --- pipeline ----------------------------------------------------------------------------

def _correct(verdicts: list[Verdict], policy: str, backend, document: Document, verifier,
             usage: LLMUsage) -> list[Verdict]:
    kept: list[Verdict] = []
    for verdict in verdicts:
        if verdict.verdict != UNSUPPORTED:
            kept.append(verdict)
        elif policy == "flag":
            verdict.action = "flagged"
            kept.append(verdict)
        elif policy == "regenerate" and hasattr(backend, "rewrite"):
            pages = sorted(set(verdict.cited_pages) | ({verdict.evidence_page} if verdict.evidence_page else set()))
            rewritten = backend.rewrite(verdict.text, document, pages, usage) if pages else None
            if rewritten is not None:
                second = verifier.verify([rewritten], document)[0]
                if second.verdict in (SUPPORTED, MISATTRIBUTED):
                    second.action = "regenerated"
                    second.cited_pages = verdict.cited_pages
                    verdict.action = "rewritten"
                    kept.append(second)
                    continue
            verdict.action = "dropped"
        else:
            verdict.action = "dropped"
    return kept


def summarize_pdf(
    path: str | Path,
    *,
    length: str = DEFAULT_LENGTH,
    backend: str | None = None,
    strategy: str = "auto",
    verify: bool = True,
    correction: str = "auto",
    translate: bool | None = None,
    summarizer=None,
    translator=None,
    verifier=None,
    llm_client=None,
    progress: Callable[[str], None] | None = None,
    display_name: str | None = None,
) -> SummaryResult:
    """Extract, verify and summarize a PDF. Raises a PDFSummarizerError subclass on expected failures."""
    if length not in LENGTH_PRESETS:
        raise ValueError(f"length must be one of {sorted(LENGTH_PRESETS)}")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}")
    settings = get_settings()
    path = Path(path)
    name = display_name or path.name
    report = progress or (lambda message: None)
    timings: dict[str, float] = {}
    usage = LLMUsage()

    started = time.perf_counter()
    report("Extracting text")
    extraction = extract_document(path, progress=report, display_name=name)
    document = Document.from_extraction(name, extraction)
    timings["extract_s"] = round(time.perf_counter() - started, 3)

    language = detect_language(document.text)
    warnings = list(extraction.warnings)
    injections = find_injections(document.pages)
    if injections:
        warnings.append(injection_warning(injections))
    if is_opinion(document.text):
        warnings.append(OPINION_WARNING)
    backend_name = resolve_backend(backend)
    if summarizer is not None and backend_name == "local":
        from .backends import LocalBackend

        active_backend = LocalBackend(summarizer)
    else:
        try:
            active_backend = make_backend(backend_name, strategy, llm_client)
        except LLMNotConfigured:
            if (backend is not None and backend != "auto") or settings.cloud:
                raise
            backend_name, active_backend = "local", make_backend("local")

    # English text for the local model and for the English verification model.
    english_document = document
    translated = False
    if language.is_known and language.code != "en":
        want = settings.enable_translation if translate is None else translate
        active_translator = (translator or get_translator()) if want else None
        if active_translator is not None:
            report(f"Translating from '{language.code}'")
            step = time.perf_counter()
            pages = [Page(p.number, active_translator.translate(p.text) if p.text else "", p.method)
                     for p in document.pages]
            if any(p.text.strip() for p in pages):
                english_document, translated = Document(name, pages), True
            else:
                warnings.append("Translation returned no text; used the original.")
            timings["translate_s"] = round(time.perf_counter() - step, 3)
        elif want:
            warnings.append(f"Document language is '{language.code}' and the translator is unavailable.")
        else:
            warnings.append(f"Document language is '{language.code}'; translation is off.")

    report("Writing the summary")
    step = time.perf_counter()
    # Gemini reads the original language; the local model needs English.
    draft = active_backend.draft(document if backend_name == "gemini" else english_document, length, usage)
    timings["draft_s"] = round(time.perf_counter() - step, 3)
    if not draft.sentences:
        warnings.append("The summarizer returned no text for this document.")

    can_verify = verify and (language.code in ("en", "unknown") or translated)
    if verify and not can_verify:
        warnings.append("Summary sentences were not fact-checked: the verifier needs English text.")
    policy = correction if correction != "auto" else ("regenerate" if backend_name == "gemini" else "drop")

    if can_verify and draft.sentences:
        report("Fact-checking each sentence")
        step = time.perf_counter()
        active_verifier = verifier or get_verifier()
        verdicts = active_verifier.verify(draft.sentences, english_document)
        final = _correct(verdicts, policy, active_backend, english_document, active_verifier, usage)
        if not final:
            warnings.append("No sentence could be verified against the document; showing them flagged.")
            for verdict in verdicts:
                verdict.action = "flagged"
            final = verdicts
        timings["verify_s"] = round(time.perf_counter() - step, 3)
        counts = {k: sum(1 for v in verdicts if v.verdict == k) for k in (SUPPORTED, MISATTRIBUTED, UNSUPPORTED)}
        verification = {
            "checked": len(verdicts), **counts, "policy": policy,
            "dropped": sum(1 for v in verdicts if v.action == "dropped"),
            "regenerated": sum(1 for v in final if v.action == "regenerated"),
            "flagged": sum(1 for v in final if v.action == "flagged"),
            "threshold": getattr(active_verifier, "threshold", None),
        }
        sentences = [v.to_dict() for v in final]
    else:
        verification = {"checked": 0, "policy": "off"}
        sentences = [{"text": s.text, "pages": s.pages, "verdict": None, "score": None, "action": "kept"}
                     for s in draft.sentences]

    timings["total_s"] = round(time.perf_counter() - started, 3)
    summary = " ".join(s["text"] for s in sentences)

    return SummaryResult(
        source_name=name,
        summary=summary,
        length=length,
        backend=backend_name,
        strategy=draft.strategy,
        was_summarized=draft.was_summarized,
        page_count=extraction.page_count,
        ocr_pages=extraction.ocr_pages,
        extraction_method=extraction.method,
        language=language.code,
        language_confidence=language.confidence,
        translated=translated,
        extracted_text=document.text,
        chunks=draft.chunks,
        sentences=sentences,
        verification=verification,
        usage=usage.to_dict(),
        pages=_page_records(document, english_document if translated else None),
        translated_text=english_document.text if translated else "",
        timings=timings,
        warnings=warnings,
    )
