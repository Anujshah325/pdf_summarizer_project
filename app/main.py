"""ASGI entry point for uvicorn.

    uv run uvicorn app.main:app --reload

This serves the same Django JSON API as `manage.py runserver` (all routes under /api/).
With DJANGO_DEBUG=True it also serves the admin's static files, as runserver does.
"""
import os

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "pdf_summarizer_web_app.settings")

from django.conf import settings  # noqa: E402
from django.core.asgi import get_asgi_application  # noqa: E402

app = get_asgi_application()

if settings.DEBUG:
    from django.contrib.staticfiles.handlers import ASGIStaticFilesHandler

    app = ASGIStaticFilesHandler(app)
