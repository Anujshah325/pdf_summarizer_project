# Demo image: the web app with OCR, the local models baked in, and Gemini optional.
#   docker build -t pdf-summarizer .
#   docker run -p 8000:8000 -e DJANGO_SECRET_KEY=change-me [-e GEMINI_API_KEY=...] pdf-summarizer
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra tesseract-ocr-deu \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PDFSUM_VAR_DIR=/data TESSERACT_CMD=/usr/bin/tesseract OCR_LANGS=eng+fra+deu \
    DJANGO_DEBUG=False DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1 DJANGO_STATIC_ROOT=/app/staticfiles

WORKDIR /app
COPY requirements.txt requirements-deploy.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-deploy.txt

COPY . .
# Download the models at build time so the first request is not a multi-minute wait.
# Models go to /opt/hf (outside the /data volume) so a mounted volume does not hide them.
ENV HF_HOME=/opt/hf
RUN DJANGO_SECRET_KEY=build python -c "from pdfsum.pipeline import get_summarizer, get_translator, get_verifier; \
from pdfsum.qa import get_embedder, get_reranker; get_summarizer(); get_translator(); get_verifier(); \
get_embedder(); get_reranker()" \
    && DJANGO_SECRET_KEY=build python manage.py collectstatic --noinput

VOLUME ["/data"]
EXPOSE 8000
# One worker process: the models are loaded once and summaries run in background threads.
CMD ["sh", "-c", "python manage.py migrate --noinput && gunicorn pdf_summarizer_web_app.wsgi --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 120"]
