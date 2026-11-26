"""
audit_graph.py
==============
Explicit LangGraph StateGraph orchestration for VAT invoice auditing with
SQLite state checkpointing (`AsyncSqliteSaver`), PII redaction guardrails,
conditional JSON repair loop, and deterministic fallback.

Graph topology:
  START -> parse_document -> rule_validate -> pii_redact -> rag_retrieve -> llm_audit
  llm_audit --(error)--> deterministic_fallback -> finalize_report -> END
  llm_audit --(ok)--> validate_ai_output
  validate_ai_output --(valid)--> finalize_report -> END
  validate_ai_output --(invalid & repairs left)--> repair_json -> (error->fallback | ok->validate_ai_output)
  validate_ai_output --(invalid & exhausted)--> deterministic_fallback -> finalize_report -> END
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, TypedDict

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from config import Settings, get_settings
from document_parser import extract_text_from_file
from llm_service import (
    BaseLLMClient,
    LLMRateLimitError,
    LLMTimeoutError,
    build_deterministic_fallback,
    call_llm_audit,
    call_llm_repair,
)
from pii_guard import redact_and_inspect
from rag_service import VATRagService, get_rag_service
from schemas import AIAnalysisSchema
from vat_validator import run_audit

logger = logging.getLogger("synapsa.graph")


class AuditGraphState(TypedDict, total=False):
    """Typed state flowing through the LangGraph audit pipeline."""

    audit_id: str
    file_path: str
    raw_text: str
    sanitized_text: str
    mpp_threshold: int
    ksef_required: bool
    rule_result: dict[str, Any]
    pii_redacted: dict[str, int]
    prompt_injection_flags: list[str]
    prompt_injection_detected: bool
    rag_context: str
    rag_ok: bool
    rag_backend: str
    rag_sources: list[str]
    llm_raw_output: str
    llm_provider: str
    llm_model: str
    llm_latency_ms: float | None
    llm_error_kind: str | None
    llm_error_message: str | None
    validation_error: str | None
    ai_analysis: dict[str, Any]
    repair_attempts: int
    max_repair_attempts: int
    fallback_used: bool
    requires_human_review: bool
    node_trace: list[str]
    final_report: dict[str, Any]


def _append_trace(state: AuditGraphState, node_name: str) -> list[str]:
    return [*list(state.get("node_trace") or []), node_name]


def _strip_json_fences(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def build_audit_graph(
    checkpointer: Any = None,
    settings: Settings | None = None,
    llm_client: BaseLLMClient | None = None,
    rag_service: VATRagService | None = None,
):
    """Build and compile the LangGraph StateGraph for VAT invoice auditing."""
    cfg = settings or get_settings()
    active_rag = rag_service or get_rag_service(cfg)

    async def parse_document(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "parse_document")
        raw_text = state.get("raw_text") or ""
        if not raw_text.strip():
            file_path = state.get("file_path") or ""
            if not file_path:
                raise ValueError("Either raw_text or file_path must be provided.")
            raw_text = await asyncio.to_thread(extract_text_from_file, file_path)
        if not raw_text or not raw_text.strip():
            raise ValueError("Could not extract text from the file.")
        return {"raw_text": raw_text, "node_trace": trace}

    async def rule_validate(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "rule_validate")
        result = run_audit(
            state["raw_text"],
            mpp_threshold=state.get("mpp_threshold", 15000),
            ksef_required_override=state.get("ksef_required", True),
        )
        return {"rule_result": result, "node_trace": trace}

    async def pii_redact(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "pii_redact")
        guard = redact_and_inspect(
            state["raw_text"],
            enabled=cfg.pii_redaction_enabled,
        )
        return {
            "sanitized_text": guard.sanitized_text,
            "pii_redacted": guard.redaction_counts,
            "prompt_injection_flags": guard.prompt_injection_flags,
            "prompt_injection_detected": guard.prompt_injection_detected,
            "node_trace": trace,
        }

    async def rag_retrieve(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "rag_retrieve")
        invoice_year = (state.get("rule_result") or {}).get("invoice_year")
        try:
            rag_res = await active_rag.retrieve(
                query=(state.get("sanitized_text") or "")[:800],
                invoice_year=invoice_year,
            )
            return {
                "rag_context": rag_res.context,
                "rag_ok": rag_res.rag_ok,
                "rag_backend": rag_res.backend,
                "rag_sources": rag_res.sources,
                "node_trace": trace,
            }
        except Exception as exc:
            logger.warning("[%s] RAG retrieval failed: %s", state.get("audit_id"), exc)
            return {
                "rag_context": "No RAG context available.",
                "rag_ok": False,
                "rag_backend": "unavailable",
                "rag_sources": [],
                "node_trace": trace,
            }

    async def llm_audit(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "llm_audit")
        try:
            res = await call_llm_audit(
                document_text=state.get("sanitized_text") or "",
                rag_context=state.get("rag_context") or "",
                rule_based_result=state.get("rule_result") or {},
                settings=cfg,
                client=llm_client,
            )
            return {
                "llm_raw_output": res.raw_text,
                "llm_provider": res.provider,
                "llm_model": res.model,
                "llm_latency_ms": res.latency_ms,
                "llm_error_kind": None,
                "llm_error_message": None,
                "node_trace": trace,
            }
        except LLMRateLimitError as exc:
            logger.warning("[%s] LLM rate limit: %s", state.get("audit_id"), exc)
            return {
                "llm_provider": cfg.llm_provider,
                "llm_error_kind": "rate_limit",
                "llm_error_message": str(exc),
                "node_trace": trace,
            }
        except LLMTimeoutError as exc:
            logger.warning("[%s] LLM timeout: %s", state.get("audit_id"), exc)
            return {
                "llm_provider": cfg.llm_provider,
                "llm_error_kind": "timeout",
                "llm_error_message": str(exc),
                "node_trace": trace,
            }
        except Exception as exc:
            logger.error("[%s] LLM provider error: %s", state.get("audit_id"), exc)
            return {
                "llm_provider": cfg.llm_provider,
                "llm_error_kind": "provider_error",
                "llm_error_message": str(exc),
                "node_trace": trace,
            }

    async def validate_ai_output(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "validate_ai_output")
        cleaned_raw = _strip_json_fences(state.get("llm_raw_output") or "")
        try:
            parsed = json.loads(cleaned_raw)
            if not isinstance(parsed, dict):
                raise ValueError("LLM response must be a JSON object.")
            validated = AIAnalysisSchema.model_validate(parsed)
            return {
                "ai_analysis": validated.model_dump(),
                "validation_error": None,
                "node_trace": trace,
            }
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            logger.warning("[%s] AI output validation failed: %s", state.get("audit_id"), exc)
            return {
                "validation_error": f"{type(exc).__name__}: {exc}",
                "node_trace": trace,
            }

    async def repair_json(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "repair_json")
        attempts = int(state.get("repair_attempts") or 0) + 1
        try:
            res = await call_llm_repair(
                raw_output=state.get("llm_raw_output") or "",
                validation_error=state.get("validation_error") or "Invalid JSON",
                rule_based_result=state.get("rule_result") or {},
                settings=cfg,
                client=llm_client,
            )
            prev_latency = float(state.get("llm_latency_ms") or 0.0)
            return {
                "repair_attempts": attempts,
                "llm_raw_output": res.raw_text,
                "llm_provider": res.provider,
                "llm_model": res.model,
                "llm_latency_ms": round(prev_latency + res.latency_ms, 2),
                "llm_error_kind": None,
                "llm_error_message": None,
                "node_trace": trace,
            }
        except LLMRateLimitError as exc:
            return {
                "repair_attempts": attempts,
                "llm_error_kind": "rate_limit",
                "llm_error_message": str(exc),
                "node_trace": trace,
            }
        except LLMTimeoutError as exc:
            return {
                "repair_attempts": attempts,
                "llm_error_kind": "timeout",
                "llm_error_message": str(exc),
                "node_trace": trace,
            }
        except Exception as exc:
            return {
                "repair_attempts": attempts,
                "llm_error_kind": "provider_error",
                "llm_error_message": str(exc),
                "node_trace": trace,
            }

    async def deterministic_fallback(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "deterministic_fallback")
        reason = (
            state.get("llm_error_message")
            or state.get("validation_error")
            or "LLM unavailable"
        )
        provider = state.get("llm_provider") or cfg.llm_provider
        fallback_ai = build_deterministic_fallback(
            rule_based_result=state.get("rule_result") or {},
            reason=reason,
            provider=provider,
        )
        return {
            "ai_analysis": fallback_ai,
            "fallback_used": True,
            "node_trace": trace,
        }

    async def finalize_report(state: AuditGraphState) -> AuditGraphState:
        trace = _append_trace(state, "finalize_report")
        rule_result = state.get("rule_result") or {}
        has_errors = (
            rule_result.get("status") == "ERRORS"
            or bool(rule_result.get("formal_errors"))
            or bool(rule_result.get("calculation_errors"))
        )
        mpp_threshold = float(state.get("mpp_threshold") or 15000)
        invoice_amount = float(rule_result.get("invoice_amount") or 0.0)
        high_value_error = has_errors and invoice_amount >= mpp_threshold

        injection_detected = bool(state.get("prompt_injection_detected"))
        fallback_used = bool(state.get("fallback_used"))
        requires_human_review = bool(
            high_value_error or injection_detected or fallback_used
        )

        final_report: dict[str, Any] = {
            "audit_id": state["audit_id"],
            **rule_result,
            "ai_analysis": state.get("ai_analysis") or {},
            "rag_context_used": bool(state.get("rag_ok")),
            "workflow_trace": trace,
            "llm_provider": state.get("llm_provider") or cfg.llm_provider,
            "rag_backend": state.get("rag_backend") or cfg.vector_store_provider,
            "pii_redacted": state.get("pii_redacted") or {},
            "prompt_injection_detected": injection_detected,
            "fallback_used": fallback_used,
            "requires_human_review": requires_human_review,
            "repair_attempts": int(state.get("repair_attempts") or 0),
            "llm_latency_ms": state.get("llm_latency_ms"),
        }
        return {
            "requires_human_review": requires_human_review,
            "node_trace": trace,
            "final_report": final_report,
        }

    def _route_after_llm(state: AuditGraphState) -> str:
        if state.get("llm_error_kind"):
            return "fallback"
        return "validate"

    def _route_after_validation(state: AuditGraphState) -> str:
        if not state.get("validation_error"):
            return "finalize"
        attempts = int(state.get("repair_attempts") or 0)
        max_attempts = int(state.get("max_repair_attempts") if state.get("max_repair_attempts") is not None else cfg.max_repair_attempts)
        if attempts < max_attempts:
            return "repair"
        return "fallback"

    builder = StateGraph(AuditGraphState)
    builder.add_node("parse_document", parse_document)
    builder.add_node("rule_validate", rule_validate)
    builder.add_node("pii_redact", pii_redact)
    builder.add_node("rag_retrieve", rag_retrieve)
    builder.add_node("llm_audit", llm_audit)
    builder.add_node("validate_ai_output", validate_ai_output)
    builder.add_node("repair_json", repair_json)
    builder.add_node("deterministic_fallback", deterministic_fallback)
    builder.add_node("finalize_report", finalize_report)

    builder.add_edge(START, "parse_document")
    builder.add_edge("parse_document", "rule_validate")
    builder.add_edge("rule_validate", "pii_redact")
    builder.add_edge("pii_redact", "rag_retrieve")
    builder.add_edge("rag_retrieve", "llm_audit")
    builder.add_conditional_edges(
        "llm_audit",
        _route_after_llm,
        {"fallback": "deterministic_fallback", "validate": "validate_ai_output"},
    )
    builder.add_conditional_edges(
        "validate_ai_output",
        _route_after_validation,
        {
            "finalize": "finalize_report",
            "repair": "repair_json",
            "fallback": "deterministic_fallback",
        },
    )
    builder.add_conditional_edges(
        "repair_json",
        _route_after_llm,
        {"fallback": "deterministic_fallback", "validate": "validate_ai_output"},
    )
    builder.add_edge("deterministic_fallback", "finalize_report")
    builder.add_edge("finalize_report", END)

    return builder.compile(checkpointer=checkpointer)


class AuditWorkflowRunner:
    """Manages LangGraph compilation and AsyncSqliteSaver lifecycle for FastAPI."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: BaseLLMClient | None = None,
        rag_service: VATRagService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client = llm_client
        self.rag_service = rag_service or get_rag_service(self.settings)
        self._conn: aiosqlite.Connection | None = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graph = None

    @property
    def is_ready(self) -> bool:
        return self._graph is not None and self._checkpointer is not None

    async def startup(self) -> None:
        """Open SQLite checkpointer connection, create tables, and compile graph."""
        db_path = self.settings.checkpoint_db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(db_path)
        self._checkpointer = AsyncSqliteSaver(self._conn)
        await self._checkpointer.setup()
        self._graph = build_audit_graph(
            checkpointer=self._checkpointer,
            settings=self.settings,
            llm_client=self.llm_client,
            rag_service=self.rag_service,
        )
        logger.info("AuditWorkflowRunner ready (checkpointer=%s)", db_path)

    async def shutdown(self) -> None:
        """Close SQLite checkpointer connection cleanly."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        self._checkpointer = None
        self._graph = None

    async def run_invoice_audit(
        self,
        *,
        audit_id: str,
        file_path: str | None = None,
        raw_text: str | None = None,
        mpp_threshold: int = 15000,
        ksef_required: bool = True,
    ) -> dict[str, Any]:
        """Execute the full invoice audit workflow for one request."""
        if self._graph is None:
            raise RuntimeError("AuditWorkflowRunner has not been started.")

        initial_state: AuditGraphState = {
            "audit_id": audit_id,
            "file_path": file_path or "",
            "raw_text": raw_text or "",
            "mpp_threshold": mpp_threshold,
            "ksef_required": ksef_required,
            "repair_attempts": 0,
            "max_repair_attempts": self.settings.max_repair_attempts,
            "fallback_used": False,
            "node_trace": [],
        }
        result_state = await self._graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": audit_id}},
        )
        return result_state["final_report"]

    async def get_trace(self, audit_id: str) -> dict[str, Any] | None:
        """Fetch persisted execution trace for audit_id from SQLite checkpointer."""
        if self._graph is None:
            return None
        snapshot = await self._graph.aget_state(
            config={"configurable": {"thread_id": audit_id}}
        )
        values = getattr(snapshot, "values", None)
        if not values:
            return None
        final_report = values.get("final_report") or {}
        rule_result = values.get("rule_result") or {}
        return {
            "audit_id": audit_id,
            "status": final_report.get("status") or rule_result.get("status") or "UNKNOWN",
            "llm_provider": values.get("llm_provider") or self.settings.llm_provider,
            "rag_backend": values.get("rag_backend") or self.settings.vector_store_provider,
            "workflow_trace": list(final_report.get("workflow_trace") or values.get("node_trace") or []),
            "pii_redacted": dict(values.get("pii_redacted") or {}),
            "prompt_injection_detected": bool(values.get("prompt_injection_detected")),
            "fallback_used": bool(values.get("fallback_used")),
            "requires_human_review": bool(values.get("requires_human_review")),
            "repair_attempts": int(values.get("repair_attempts") or 0),
            "llm_latency_ms": values.get("llm_latency_ms"),
        }
