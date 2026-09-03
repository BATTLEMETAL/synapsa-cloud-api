"""
api.py
======
Synapsa Cloud — VAT Invoice Auditor REST API
FastAPI application exposing invoice audit endpoints.

Endpoints:
  GET  /health              — liveness probe
  GET  /info                — API metadata
  POST /audit/invoice       — full audit (rule-based + RAG + AI)
  POST /audit/rule-only     — fast rule-based audit (no AI, no API cost)

Swagger UI: /docs
ReDoc:      /redoc
"""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from document_parser import SUPPORTED_EXTENSIONS, extract_text_from_file
from llm_service import analyze_invoice_with_ai
from rag_service import get_rag_service
from vat_validator import run_audit

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("synapsa.api")

# ---------------------------------------------------------------------------
# Lifespan — warm up RAG on startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up Synapsa Cloud API...")
    try:
        get_rag_service()   # initialise Pinecone connection
        logger.info("RAG service ready.")
    except Exception as e:
        logger.warning("RAG service init failed (AI endpoints will degrade): %s", e)
    yield
    logger.info("Shutting down.")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Synapsa Cloud — VAT Invoice Auditor API",
    description=(
        "🇵🇱 **Production RAG API** for Polish VAT invoice auditing.\n\n"
        "Combines rule-based validation (NIP, MPP, KSeF arithmetic) with "
        "AI semantic analysis powered by **Groq Llama 3.3 70B** and "
        "**Pinecone** vector storage seeded with Polish tax law (2018-2026).\n\n"
        "Embeddings: **fastembed BAAI/bge-small-en-v1.5** (CPU, no API cost).\n\n"
        "**Source code:** [github.com/BATTLEMETAL/synapsa-cloud-api](https://github.com/BATTLEMETAL/synapsa-cloud-api)\n\n"
        "Built by Michał Zalewski — migrated from an offline GPU system "
        "(Qwen 2.5 + ChromaDB) to a cloud-native architecture."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "2.0.0"
    model: str = "llama-3.3-70b-versatile (Groq)"
    vector_db: str = "pinecone"
    index: str = "vat-norms-pl"
    embeddings: str = "BAAI/bge-small-en-v1.5 (fastembed)"


class InfoResponse(BaseModel):
    title: str
    description: str
    architecture: dict[str, str]
    supported_formats: list[str]
    knowledge_base: str


class RuleAuditResponse(BaseModel):
    audit_id: str = Field(description="Unique audit ID for this request")
    invoice_year: int
    legal_basis: str
    status: str = Field(description="OK | WARNINGS | ERRORS")
    formal_errors: list[str]
    calculation_errors: list[str]
    warnings: list[str]
    recommendations: list[str]
    summary: str
    detected_nips: list[str]
    detected_ksef: str | None
    line_items: list[dict[str, Any]]
    invoice_amount: float


class FullAuditResponse(RuleAuditResponse):
    ai_analysis: dict[str, Any] = Field(
        description="Groq Llama 3.3 70B semantic analysis with Pinecone RAG context"
    )
    rag_context_used: bool = Field(
        description="Whether Pinecone RAG context was successfully retrieved"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB — protects Railway 512MB RAM


def _validate_upload(file: UploadFile) -> str:
    """Return file extension or raise HTTPException."""
    filename = file.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file format: '{ext}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            ),
        )
    return ext


async def _save_upload(file: UploadFile, ext: str) -> str:
    """Save UploadFile to a temp path and return the path."""
    content = await file.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content) / 1024 / 1024:.1f} MB. Max allowed: 5 MB.",
        )
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp.write(content)
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root():
    """Redirect root path to interactive Swagger UI documentation."""
    return RedirectResponse(url="/docs")


@app.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse, tags=["System"])
async def health():
    """Liveness probe — returns service status and metadata."""
    return HealthResponse()


@app.get("/info", response_model=InfoResponse, tags=["System"])
async def info():
    """API capabilities and architecture overview."""
    return InfoResponse(
        title="Synapsa Cloud — VAT Invoice Auditor",
        description=(
            "AI-powered Polish VAT invoice auditing. "
            "Validates NIP, VAT rates, MPP split-payment, KSeF numbers, "
            "and arithmetic. Adds Groq Llama 3.3 70B semantic analysis with Pinecone RAG."
        ),
        architecture={
            "llm": "Groq — Llama 3.3 70B Versatile",
            "vector_db": "Pinecone (vat-norms-pl index)",
            "embeddings": "fastembed BAAI/bge-small-en-v1.5 (local, no API cost)",
            "ocr": "PyMuPDF + Tesseract (pol+eng)",
            "framework": "FastAPI (async)",
            "hosting": "Railway.app (Docker)",
        },
        supported_formats=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"],
        knowledge_base="Polish VAT regulations 2018-2026 (KSeF, MPP, SLIM VAT 3)",
    )


@app.post(
    "/audit/rule-only",
    response_model=RuleAuditResponse,
    tags=["Audit"],
    summary="Fast rule-based audit (no AI cost)",
)
async def audit_rule_only(
    file: Annotated[UploadFile, File(description="Invoice file: PDF, PNG, JPG, TIFF")],
    mpp_threshold: int = Query(default=15000, description="Split-payment threshold in PLN"),
    ksef_required: bool = Query(default=True, description="Enforce KSeF number check"),
):
    """
    Fast rule-based invoice audit — **no AI, no cost**.

    Validates:
    - NIP checksum (Polish tax ID algorithm)
    - VAT rates vs. year-specific legal norms
    - MPP (Mechanizm Podzielonej Płatności) threshold
    - KSeF number format (35-char)
    - Arithmetic: netto × (1 + VAT%) ≈ brutto
    - Line items consistency check
    """
    ext = _validate_upload(file)
    tmp_path = await _save_upload(file, ext)

    try:
        text = extract_text_from_file(tmp_path)
        if not text.strip():
            raise HTTPException(400, "Could not extract text from the file. Is it a valid invoice?")

        result = run_audit(text, mpp_threshold=mpp_threshold, ksef_required_override=ksef_required)
        return RuleAuditResponse(audit_id=str(uuid.uuid4()), **result)

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.post(
    "/audit/invoice",
    response_model=FullAuditResponse,
    tags=["Audit"],
    summary="Full audit: rule-based + Groq Llama 3.3 70B + Pinecone RAG",
)
async def audit_invoice_full(
    file: Annotated[UploadFile, File(description="Invoice file: PDF, PNG, JPG, TIFF")],
    mpp_threshold: int = Query(default=15000, description="Split-payment threshold in PLN"),
    ksef_required: bool = Query(default=True, description="Enforce KSeF number check"),
):
    """
    Full AI-powered invoice audit.

    **Pipeline:**
    1. Extract text (PyMuPDF → Tesseract OCR fallback)
    2. Rule-based audit (NIP, VAT rates, MPP, KSeF, arithmetic)
    3. Retrieve relevant VAT law from **Pinecone** (RAG)
    4. Semantic analysis via **Groq Llama 3.3 70B** with legal context

    **Cost:** ~$0 per invoice (Groq free tier; fastembed runs locally).
    """
    ext = _validate_upload(file)
    tmp_path = await _save_upload(file, ext)
    audit_id = str(uuid.uuid4())

    try:
        # Step 1 — Extract text
        text = extract_text_from_file(tmp_path)
        if not text.strip():
            raise HTTPException(400, "Could not extract text from the file.")

        logger.info("[%s] Extracted %d chars from %s", audit_id, len(text), file.filename)

        # Step 2 — Rule-based audit
        rule_result = run_audit(text, mpp_threshold=mpp_threshold, ksef_required_override=ksef_required)
        logger.info("[%s] Rule audit: %s", audit_id, rule_result["status"])

        # Step 3 — RAG context retrieval
        rag_context = "No RAG context available."
        rag_ok = False
        try:
            rag = get_rag_service()
            rag_context = await rag.get_context(
                query=text[:800],
                invoice_year=rule_result.get("invoice_year"),
            )
            rag_ok = True
            logger.info("[%s] RAG context retrieved (%d chars)", audit_id, len(rag_context))
        except Exception as e:
            logger.warning("[%s] RAG retrieval failed: %s", audit_id, e)

        # Step 4 — AI analysis
        ai_result = await analyze_invoice_with_ai(text, rag_context, rule_result)
        logger.info("[%s] AI analysis complete (confidence=%s)", audit_id, ai_result.get("confidence"))

        return FullAuditResponse(
            audit_id=audit_id,
            **rule_result,
            ai_analysis=ai_result,
            rag_context_used=rag_ok,
        )

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port, log_level="info")
