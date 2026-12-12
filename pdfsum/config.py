"""Central configuration, read from environment variables and an optional .env file.

Import this module before transformers/torch: it points the HuggingFace cache at a
project-local folder so downloaded models stay next to the project.
"""
from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
log = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:  # python-dotenv is optional at runtime
    pass


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """An integer setting; a blank, malformed or too-small value falls back to the default."""
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        number = int(float(value))
    except ValueError:
        log.warning("%s=%r is not a number; using %s", name, value, default)
        return default
    if number < minimum:
        log.warning("%s=%s is below %s; using %s", name, number, minimum, default)
        return default
    return number


def _env_float(name: str, default: float, low: float = 0.0, high: float = 1.0) -> float:
    """A probability-like setting in [low, high]; anything else falls back to the default."""
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        number = float(value)
    except ValueError:
        log.warning("%s=%r is not a number; using %s", name, value, default)
        return default
    if not low <= number <= high:
        log.warning("%s=%s is outside [%s, %s]; using %s", name, number, low, high, default)
        return default
    return number


def _choice(name: str, options: tuple[str, ...], default: str) -> str:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    if value not in options:
        log.warning("%s=%r is not one of %s; using %s", name, value, options, default)
        return default
    return value


VAR_DIR = Path(os.environ.get("PDFSUM_VAR_DIR", BASE_DIR / "var")).resolve()

# Keep model downloads inside the project folder unless the user says otherwise.
os.environ.setdefault("HF_HOME", str(VAR_DIR / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _find_tesseract() -> str | None:
    configured = os.environ.get("TESSERACT_CMD", "").strip().strip('"')
    if configured:
        # A configured path that does not exist means "not installed", not "broken".
        return configured if Path(configured).is_file() else None
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


@dataclass(frozen=True)
class Settings:
    summarizer_model: str
    translation_model: str
    enable_translation: bool
    tesseract_cmd: str | None
    ocr_langs: str
    ocr_dpi: int
    ocr_min_chars_per_page: int
    max_pages: int
    detect_tables: bool
    gemini_api_key: str | None
    gemini_model: str
    gemini_judge_model: str
    gemini_timeout: int
    llm_cache: bool
    default_backend: str
    verifier_model: str
    entail_threshold: float
    contradiction_threshold: float
    embedding_model: str
    embedding_backend: str
    gemini_embedding_model: str
    embedding_dimensions: int
    question_generation: str
    reranker_model: str
    reader_model: str
    var_dir: Path
    # local = Hugging Face models on this machine; cloud = no local models at all: Gemini (AI Studio
    # key) writes and answers, Vertex AI Ranking reranks and Check Grounding fact-checks.
    model_mode: str = "local"
    google_cloud_project: str | None = None

    @property
    def cloud(self) -> bool:
        return self.model_mode == "cloud"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    tesseract_cmd = _find_tesseract()
    if tesseract_cmd and not os.environ.get("TESSDATA_PREFIX"):
        tessdata = Path(tesseract_cmd).parent / "tessdata"
        if tessdata.is_dir():
            os.environ["TESSDATA_PREFIX"] = str(tessdata)
    model_mode = _choice("MODEL_MODE", ("local", "cloud"), "local")
    cloud = model_mode == "cloud"
    return Settings(
        summarizer_model=os.environ.get("SUMMARIZER_MODEL", "sshleifer/distilbart-cnn-12-6"),
        translation_model=os.environ.get("TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-mul-en"),
        enable_translation=_env_bool("ENABLE_TRANSLATION", True),
        tesseract_cmd=tesseract_cmd,
        ocr_langs=os.environ.get("OCR_LANGS", "eng"),
        ocr_dpi=_env_int("OCR_DPI", 300),
        ocr_min_chars_per_page=_env_int("OCR_MIN_CHARS_PER_PAGE", 25),
        max_pages=_env_int("MAX_PAGES", 300),
        # Find tables with pdfplumber so each one stays together as a Q&A passage.
        detect_tables=_env_bool("DETECT_TABLES", True),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip() or None,
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
        # A different, stronger model judges summaries, to limit self-preference bias.
        gemini_judge_model=os.environ.get("GEMINI_JUDGE_MODEL", "gemini-4-carbon"),
        gemini_timeout=_env_int("GEMINI_TIMEOUT", 120),
        llm_cache=_env_bool("LLM_CACHE", True),
        default_backend=os.environ.get("SUMMARY_BACKEND", "auto"),
        verifier_model=os.environ.get("VERIFIER_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"),
        # Check Grounding scores (cloud) sit near 0 or 1; a half-supported sentence scores about 0.5.
        entail_threshold=_env_float("ENTAIL_THRESHOLD", 0.6 if cloud else 0.5),
        contradiction_threshold=_env_float("CONTRADICTION_THRESHOLD", 0.9),
        embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        # auto = Gemini embeddings when GEMINI_API_KEY is set, otherwise EMBEDDING_MODEL (local).
        embedding_backend=_choice("EMBEDDING_BACKEND", ("auto", "gemini", "local"), "auto"),
        gemini_embedding_model=os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
        embedding_dimensions=_env_int("EMBEDDING_DIMENSIONS", 768, minimum=128),
        # auto = generate the questions each passage answers when Gemini is configured; or off.
        question_generation=_choice("QUESTION_GENERATION", ("auto", "off"), "auto"),
        reranker_model=os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"),
        reader_model=os.environ.get("READER_MODEL", "deepset/tinyroberta-squad2"),
        var_dir=VAR_DIR,
        model_mode=model_mode,
        google_cloud_project=(os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip() or None),
    )
