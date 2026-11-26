# ============================================================
# Synapsa Cloud API — Dockerfile
# Cloud-native VAT Invoice Auditor (FastAPI + LangGraph + RAG)
# Supports Groq/Pinecone (Render) and Azure OpenAI/Search (ACA).
# ============================================================

FROM python:3.12-slim AS builder

WORKDIR /build

# System dependencies for PDF/OCR
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc g++ \
        libgl1 libglib2.0-0 \
        tesseract-ocr \
        tesseract-ocr-pol \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Runtime stage ────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Copy only tesseract binaries and runtime OS deps
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
        tesseract-ocr \
        tesseract-ocr-pol \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages
COPY --from=builder /install /usr/local

# Copy application code
COPY api.py .
COPY config.py .
COPY schemas.py .
COPY pii_guard.py .
COPY audit_graph.py .
COPY document_parser.py .
COPY vat_validator.py .
COPY llm_service.py .
COPY rag_service.py .
COPY knowledge/ ./knowledge/

# Security: non-root user + writable data dir for SQLite checkpointer
RUN mkdir -p /app/data && \
    useradd --create-home --shell /bin/bash synapsa && \
    chown -R synapsa:synapsa /app
USER synapsa

# Environment
ENV PYTHONUNBUFFERED=1
ENV TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
ENV PORT=8000
ENV CHECKPOINT_DB_PATH=/app/data/audit_checkpoints.db

EXPOSE 8000
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://localhost:{port}/health')" || exit 1

CMD ["python", "api.py"]
