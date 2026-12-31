# syntax=docker/dockerfile:1
# Perfect Offline Translator — Linux web UI + REST API server.
# The app itself never touches a cloud: it talks HTTP to a local Ollama engine.
# Ollama + models run in a separate container/service (see docker-compose.yml);
# this image stays small and model-agnostic.

FROM python:3.12-slim

# tesseract (+ Slovak) enables photo OCR, poppler enables PDF->image OCR.
# All three are optional at runtime (the server degrades gracefully), but they
# are cheap to ship and are the app's headline Linux features.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-slk poppler-utils ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Run the server so a container / pod can bind all interfaces.
    OFFLINETRANSLATOR_HOST=0.0.0.0 \
    OFFLINETRANSLATOR_PORT=8765 \
    OFFLINETRANSLATOR_DATA_DIR=/data \
    # A separate container/pod for Ollama is a non-loopback host by nature.
    OFFLINETRANSLATOR_ALLOW_REMOTE_OLLAMA=1

WORKDIR /app

# Install Python deps first for layer caching. We run from source (not `pip
# install .`) because the server resolves static/ and data/ relative to the
# repo root, so the layout must be preserved.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY offlinetranslator ./offlinetranslator
COPY static ./static
COPY run_desktop.py ./

# Persistent data: SQLite translation memory, glossary, presets, downloaded
# OCR/TTS/STT assets.
RUN groupadd --system app && useradd --system --gid app --home-dir /app app \
    && mkdir -p /data \
    && chown -R app:app /app /data
USER app

EXPOSE 8765

# /api/bootstrap returns 200 even when Ollama is down, so it is a safe health probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/api/bootstrap', timeout=3).status==200 else 1)"

CMD ["python", "-m", "offlinetranslator.cli", "--serve"]
