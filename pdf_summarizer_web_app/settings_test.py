"""Settings for the test suite: debug key, jobs run inline, no Gemini key."""
import os

os.environ["DJANGO_DEBUG"] = "True"
os.environ.setdefault("DJANGO_SECRET_KEY", "test-only-secret-key")
os.environ["GEMINI_API_KEY"] = ""

from .settings import *  # noqa: E402,F401,F403

PDFSUM_RUN_SYNC = True
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
