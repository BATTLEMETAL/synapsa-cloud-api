"""
api.py
======
Synapsa Cloud — VAT Invoice Auditor REST API (v3.0)
FastAPI application exposing LangGraph-orchestrated invoice audit endpoints.

Endpoints:
  GET  /health                  — liveness probe
  GET  /ready                   — readiness probe (SQLite checkpointer + config)
  GET  /info                    — API metadata and active architecture
  POST /audit/invoice           — full LangGraph audit (rule + PII guard + RAG + LLM + repair)
  POST /audit/rule-only         — fast deterministic rule-based audit (no AI, no API cost)
  GET  /audit/{audit_id}/trace  — persisted LangGraph execution trace for compliance audit

Swagger UI: /docs
ReDoc:      /redoc
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any

import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.security import APIKeyHeader

from audit_graph import AuditWorkflowRunner
from config import Settings, get_settings, hydrate_secrets_from_key_vault
from document_parser import SUPPORTED_EXTENSIONS, extract_text_from_file
from llm_service import BaseLLMClient
from rag_service import VATRagService, get_rag_service
from schemas import (
    AuditTraceResponse,
    FullAuditResponse,
    HealthResponse,
    InfoResponse,
    ReadinessResponse,
    RuleAuditResponse,
)
from vat_validator import run_audit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("synapsa.api")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _active_settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        settings = get_settings()
    return settings


async def verify_api_key(
    request: Request,
    provided_key: str | None = Security(_api_key_header),
) -> None:
    """
    Enforce X-API-Key when API_KEY is configured in environment / Key Vault.
    Leaves endpoints open for public Swagger demo when API_KEY is unset.
    """
    settings = _active_settings(request)
    if not settings.api_key:
        return
    if not provided_key or not hmac.compare_digest(provided_key, settings.api_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
        )


def _validate_upload(file: UploadFile) -> str:
    """Return lowercase extension or raise HTTP 400."""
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


async def _save_upload(file: UploadFile, ext: str, max_bytes: int) -> str:
    """Save UploadFile to a temporary file while enforcing size guard."""
    content = await file.read()
    if len(content) > max_bytes:
        max_mb = max_bytes / 1024 / 1024
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content) / 1024 / 1024:.1f} MB. Max allowed: {max_mb:.0f} MB.",
        )
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp.write(content)
    tmp.close()
    return tmp.name


def _llm_config_status(settings: Settings) -> str:
    if settings.llm_provider == "azure_openai":
        if not settings.azure_openai_endpoint:
            return "missing_azure_openai_endpoint"
        if settings.azure_use_managed_identity or settings.azure_openai_api_key:
            return "ok"
        return "missing_azure_openai_credentials"
    if settings.llm_provider == "groq":
        return "ok" if settings.groq_api_key else "missing_groq_api_key"
    return f"unsupported_provider:{settings.llm_provider}"


def create_app(
    settings: Settings | None = None,
    llm_client: BaseLLMClient | None = None,
    rag_service: VATRagService | None = None,
) -> FastAPI:
    """Application factory supporting clean dependency injection in tests."""
    boot_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        active_settings = settings or get_settings(reload=True)
        active_settings = hydrate_secrets_from_key_vault(active_settings)

        active_rag = rag_service
        if active_rag is None:
            try:
                active_rag = get_rag_service(active_settings)
                logger.info("RAG service ready (provider=%s).", active_settings.vector_store_provider)
            except Exception as exc:
                logger.warning("RAG service init degraded: %s", exc)
                active_rag = VATRagService(settings=active_settings)

        runner = AuditWorkflowRunner(
            settings=active_settings,
            llm_client=llm_client,
            rag_service=active_rag,
        )
        await runner.startup()

        application.state.settings = active_settings
        application.state.rag_service = active_rag
        application.state.workflow_runner = runner
        logger.info(
            "Synapsa Cloud API v3.0 ready (llm=%s, rag=%s, pii_guard=%s)",
            active_settings.llm_provider,
            active_settings.vector_store_provider,
            active_settings.pii_redaction_enabled,
        )
        try:
            yield
        finally:
            await runner.shutdown()
            logger.info("Synapsa Cloud API shutdown complete.")

    application = FastAPI(
        title="Synapsa Cloud — VAT Invoice Auditor API",
        description=(
            "🇵🇱 **Enterprise RAG + LangGraph API** for Polish VAT invoice auditing.\n\n"
            "Orchestrates deterministic rule validation (NIP, VAT, MPP, KSeF arithmetic), "
            "pre-LLM PII redaction & prompt-injection guardrails, RAG legal retrieval "
            "(Pinecone / Azure AI Search / local fallback), and structured LLM analysis "
            "(Groq Llama 3.3 70B or Azure OpenAI with Managed Identity) inside a stateful "
            "**LangGraph** workflow with SQLite checkpointing."
        ),
        version="3.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.state.settings = boot_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=boot_settings.cors_allow_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def security_and_request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/audit"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/", include_in_schema=False)
    async def root():
        """Redirect root path to interactive Swagger UI documentation."""
        return RedirectResponse(url="/docs")

    @application.api_route(
        "/health",
        methods=["GET", "HEAD"],
        response_model=HealthResponse,
        tags=["System"],
    )
    async def health(request: Request):
        """Liveness probe — returns service status and active provider metadata."""
        cfg = _active_settings(request)
        return HealthResponse(
            status="ok",
            version="3.0.0",
            model=cfg.active_model_label(),
            llm_provider=cfg.llm_provider,
            vector_db=cfg.vector_store_provider,
            index=cfg.active_index_name(),
            embeddings="BAAI/bge-small-en-v1.5 (fastembed)",
            orchestration="LangGraph StateGraph + AsyncSqliteSaver",
            pii_redaction=cfg.pii_redaction_enabled,
        )

    @application.get(
        "/ready",
        response_model=ReadinessResponse,
        tags=["System"],
    )
    async def ready(request: Request):
        """Readiness probe — verifies LangGraph SQLite checkpointer and provider config."""
        cfg = _active_settings(request)
        runner: AuditWorkflowRunner | None = getattr(request.app.state, "workflow_runner", None)
        runner_ready = bool(runner and runner.is_ready)
        llm_status = _llm_config_status(cfg)

        checks = {
            "checkpointer": "ok" if runner_ready else "not_initialized",
            "llm_config": llm_status,
            "pii_guard": "enabled" if cfg.pii_redaction_enabled else "disabled",
            "vector_backend": cfg.vector_store_provider,
        }
        if not runner_ready:
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(status="degraded", checks=checks).model_dump(),
            )

        overall = "ready" if llm_status == "ok" else "degraded"
        return ReadinessResponse(status=overall, checks=checks)

    @application.get("/info", response_model=InfoResponse, tags=["System"])
    async def info(request: Request):
        """API capabilities and active architecture overview."""
        cfg = _active_settings(request)
        return InfoResponse(
            title="Synapsa Cloud — VAT Invoice Auditor",
            description=(
                "AI-powered Polish VAT invoice auditing with LangGraph orchestration, "
                "PII redaction guardrails, RAG retrieval, and multi-provider LLM support."
            ),
            architecture={
                "orchestration": "LangGraph StateGraph + AsyncSqliteSaver checkpointer",
                "llm": cfg.active_model_label(),
                "vector_db": f"{cfg.vector_store_provider} ({cfg.active_index_name()})",
                "embeddings": "fastembed BAAI/bge-small-en-v1.5 (local CPU, no API cost)",
                "security": "Pre-LLM PII Redaction + Prompt Injection Guard + Optional X-API-Key",
                "ocr": "PyMuPDF + Tesseract (pol+eng)",
                "framework": "FastAPI (async)",
                "hosting": cfg.hosting_env,
            },
            supported_formats=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp", ".txt"],
            knowledge_base="Polish VAT regulations 2018-2026 (KSeF, MPP, SLIM VAT 3)",
        )

    @application.post(
        "/audit/rule-only",
        response_model=RuleAuditResponse,
        tags=["Audit"],
        summary="Fast rule-based audit (no AI cost)",
        dependencies=[Depends(verify_api_key)],
    )
    async def audit_rule_only(
        request: Request,
        file: Annotated[UploadFile, File(description="Invoice file: PDF, PNG, JPG, TIFF, TXT")],
        mpp_threshold: int = Query(default=15000, description="Split-payment threshold in PLN"),
        ksef_required: bool = Query(default=True, description="Enforce KSeF number check"),
    ):
        """Fast deterministic rule-based invoice audit — zero LLM cost."""
        cfg = _active_settings(request)
        ext = _validate_upload(file)
        tmp_path = await _save_upload(file, ext, cfg.max_file_size_bytes)

        try:
            text = await asyncio.to_thread(extract_text_from_file, tmp_path)
            if not text.strip():
                raise HTTPException(
                    400,
                    "Could not extract text from the file. Is it a valid invoice?",
                )

            result = run_audit(
                text,
                mpp_threshold=mpp_threshold,
                ksef_required_override=ksef_required,
            )
            return RuleAuditResponse(audit_id=str(uuid.uuid4()), **result)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @application.post(
        "/audit/invoice",
        response_model=FullAuditResponse,
        tags=["Audit"],
        summary="Full LangGraph audit: rules + PII guard + RAG + LLM + JSON repair",
        dependencies=[Depends(verify_api_key)],
    )
    async def audit_invoice_full(
        request: Request,
        file: Annotated[UploadFile, File(description="Invoice file: PDF, PNG, JPG, TIFF, TXT")],
        mpp_threshold: int = Query(default=15000, description="Split-payment threshold in PLN"),
        ksef_required: bool = Query(default=True, description="Enforce KSeF number check"),
    ):
        """Full AI-powered invoice audit orchestrated via LangGraph StateGraph."""
        cfg = _active_settings(request)
        runner: AuditWorkflowRunner | None = getattr(request.app.state, "workflow_runner", None)
        if runner is None or not runner.is_ready:
            raise HTTPException(status_code=503, detail="Audit workflow runner is not ready.")

        ext = _validate_upload(file)
        tmp_path = await _save_upload(file, ext, cfg.max_file_size_bytes)
        audit_id = str(uuid.uuid4())

        try:
            report = await runner.run_invoice_audit(
                audit_id=audit_id,
                file_path=tmp_path,
                mpp_threshold=mpp_threshold,
                ksef_required=ksef_required,
            )
            return FullAuditResponse(**report)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @application.get(
        "/audit/{audit_id}/trace",
        response_model=AuditTraceResponse,
        tags=["Audit"],
        summary="Retrieve persisted LangGraph execution trace for an audit",
        dependencies=[Depends(verify_api_key)],
    )
    async def get_audit_trace(request: Request, audit_id: str):
        """Return persisted LangGraph state-transition trace from SQLite checkpointer."""
        runner: AuditWorkflowRunner | None = getattr(request.app.state, "workflow_runner", None)
        if runner is None or not runner.is_ready:
            raise HTTPException(status_code=503, detail="Audit workflow runner is not ready.")

        trace = await runner.get_trace(audit_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Audit trace '{audit_id}' not found.")
        return AuditTraceResponse(**trace)

    return application


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port, log_level="info")
