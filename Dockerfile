FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# Non-root user that runs the service.
RUN useradd --create-home --uid 1000 app

# CPU-only PyTorch first (the default Linux wheel bundles GPU libraries and is several
# times larger), then the pinned requirements.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

# Download the embedding model at build time so the container starts without network access.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app ./app

# data/docs is mounted at run time; index/ is a volume. Both must be writable/owned by the app user.
RUN mkdir -p /app/data/docs /app/index \
    && chown -R app:app /app /opt/hf-cache

USER app
ENV HF_HUB_OFFLINE=1

EXPOSE 8000

# /health answers 200 even before an index exists ("degraded"), so this checks the process is up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
