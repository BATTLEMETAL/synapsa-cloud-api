"""
schemas.py
==========
Pydantic v2 contracts for Synapsa Cloud API responses and strict LLM output validation.
Maintains full backward compatibility with v2.0 clients while exposing v3.0
LangGraph auditability and banking/enterprise compliance fields.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AIAnalysisSchema(BaseModel):
    """Strict structured JSON schema enforced on LLM invoice audit responses."""

    model_config = ConfigDict(extra="allow")

    nip_assessment: str
    vat_compliance: str
    mpp_assessment: str
    ksef_assessment: str
    document_quality: Literal["HIGH", "MEDIUM", "LOW", "N/A"]
    additional_issues: list[str] = Field(default_factory=list)
    ai_recommendations: list[str] = Field(default_factory=list)
    confidence: Literal["HIGH", "MEDIUM", "LOW", "N/A"]
    ai_summary: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "3.0.0"
    model: str = "llama-3.3-70b-versatile (Groq)"
    llm_provider: str = "groq"
    vector_db: str = "pinecone"
    index: str = "vat-norms-pl"
    embeddings: str = "BAAI/bge-small-en-v1.5 (fastembed)"
    orchestration: str = "LangGraph StateGraph + AsyncSqliteSaver"
    pii_redaction: bool = True


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    checks: dict[str, str]
    version: str = "3.0.0"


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
        description="Validated LLM semantic analysis (Groq or Azure OpenAI) with RAG context"
    )
    rag_context_used: bool = Field(
        description="Whether RAG context was successfully retrieved"
    )
    workflow_trace: list[str] = Field(
        default_factory=list,
        description="Executed LangGraph state transitions in order",
    )
    llm_provider: str = Field(default="groq", description="Active LLM provider used for audit")
    rag_backend: str = Field(default="pinecone", description="RAG backend that supplied context")
    pii_redacted: dict[str, int] = Field(
        default_factory=dict,
        description="Counts of PII tokens masked prior to external LLM calls",
    )
    prompt_injection_detected: bool = Field(
        default=False,
        description="Whether prompt injection patterns were detected and neutralized",
    )
    fallback_used: bool = Field(
        default=False,
        description="Whether deterministic fallback replaced live LLM output",
    )
    requires_human_review: bool = Field(
        default=False,
        description="True when errors exceed MPP threshold, prompt injection occurs, or fallback was triggered",
    )
    repair_attempts: int = Field(
        default=0,
        description="Number of LangGraph JSON repair retries executed",
    )


class AuditTraceResponse(BaseModel):
    audit_id: str
    status: str
    llm_provider: str
    rag_backend: str
    workflow_trace: list[str] = Field(default_factory=list)
    pii_redacted: dict[str, int] = Field(default_factory=dict)
    prompt_injection_detected: bool = False
    fallback_used: bool = False
    requires_human_review: bool = False
    repair_attempts: int = 0
    llm_latency_ms: float | None = None
