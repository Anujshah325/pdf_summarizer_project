"""Django settings for the PDF summarizer web app.

Everything machine-specific or secret is read from environment variables
(or the .env file next to manage.py). See .env.example.
"""
import os
import sys
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured

from pdfsum.config import VAR_DIR, _env_bool, _env_int  # also loads .env

BASE_DIR = Path(__file__).resolve().parent.parent

DEBUG = _env_bool("DJANGO_DEBUG", False)

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "").strip()
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured("Set DJANGO_SECRET_KEY (or DJANGO_DEBUG=True for local development).")
    SECRET_KEY = "dev-only-insecure-key-do-not-use-in-production"

ALLOWED_HOSTS = [h.strip() for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "corsheaders",
    "summarizer_app",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "pdf_summarizer_web_app.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "pdf_summarizer_web_app.wsgi.application"

# PostgreSQL (with the pgvector extension for passage embeddings) when DATABASE_URL is set,
# e.g. postgres://postgres:PASSWORD@localhost:5432/pdfsum ; otherwise a local SQLite file.
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
if DATABASE_URL:
    import dj_database_url

    DATABASES = {"default": dj_database_url.parse(DATABASE_URL, conn_max_age=60, conn_health_checks=True)}
else:
    # Said out loud: without this, documents silently went to SQLite instead of Postgres.
    if "pytest" not in sys.modules:
        sys.stderr.write("WARNING: DATABASE_URL is not set, so data is stored in SQLite (var/db.sqlite3), "
                         "not PostgreSQL/pgvector. Set DATABASE_URL in .env to use Postgres.\n")
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": VAR_DIR / "db.sqlite3",
            "OPTIONS": {"timeout": 20},
        }
    }

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = os.environ.get("TIME_ZONE", "UTC")
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = Path(os.environ.get("DJANGO_STATIC_ROOT", VAR_DIR / "staticfiles"))

# In the Docker image (DEBUG off) static files are served by WhiteNoise when it is installed.
try:
    import whitenoise  # noqa: F401

    MIDDLEWARE.insert(1, "whitenoise.middleware.WhiteNoiseMiddleware")
except ImportError:
    pass
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

CACHES = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}}

# --- The React frontend (separate project) ---
# Origins allowed to call /api/ from a browser, comma-separated. The Vite dev server
# proxies /api, so these only matter when the frontend is served from another origin.
CORS_ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get(
    "FRONTEND_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
).split(",") if o.strip()]
CORS_URLS_REGEX = r"^/api/.*$"
CORS_ALLOW_CREDENTIALS = False  # auth is the X-Client-Key header, never cookies
CORS_ALLOW_HEADERS = ["accept", "content-type", "x-client-key"]
CORS_EXPOSE_HEADERS = ["Content-Disposition"]
APPEND_SLASH = False

# --- Uploads ---
PDFSUM_UPLOAD_DIR = VAR_DIR / "uploads"
FILE_UPLOAD_TEMP_DIR = VAR_DIR / "tmp"
PDFSUM_MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)
# Reject oversized request bodies before Django reads them into memory.
DATA_UPLOAD_MAX_MEMORY_SIZE = 2_621_440
for _folder in (VAR_DIR, PDFSUM_UPLOAD_DIR, FILE_UPLOAD_TEMP_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# Run summaries in a background thread (default) or inline (tests).
PDFSUM_RUN_SYNC = _env_bool("PDFSUM_RUN_SYNC", False)
# Gemini and Q&A calls allowed per client key per minute.
PDFSUM_GEMINI_RATE_PER_MIN = _env_int("GEMINI_RATE_PER_MIN", 10)

# --- Security: set SECURE_COOKIES=True when the site is served over HTTPS ---
HTTPS_ONLY = _env_bool("SECURE_COOKIES", False)
SESSION_COOKIE_SECURE = HTTPS_ONLY
CSRF_COOKIE_SECURE = HTTPS_ONLY
SECURE_SSL_REDIRECT = HTTPS_ONLY
SECURE_HSTS_SECONDS = 3600 if HTTPS_ONLY else 0
# Behind a TLS-terminating proxy (Cloud Run, a load balancer) the app sees plain HTTP; trust the
# proxy's X-Forwarded-Proto header, or SECURE_SSL_REDIRECT would redirect forever.
if _env_bool("BEHIND_HTTPS_PROXY", False):
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SESSION_COOKIE_HTTPONLY = True
X_FRAME_OPTIONS = "DENY"
SECURE_CONTENT_TYPE_NOSNIFF = True

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "root": {"handlers": ["console"], "level": os.environ.get("LOG_LEVEL", "INFO")},
    "loggers": {"django": {"handlers": ["console"], "level": "INFO", "propagate": False}},
}
