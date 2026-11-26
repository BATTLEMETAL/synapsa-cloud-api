"""
evals/eval_audit_pipeline.py
============================
Deterministic golden evaluation suite for Synapsa Cloud API v3.0.
Runs all cases in evals/golden_invoices.json through the full LangGraph
StateGraph (`AuditWorkflowRunner`) and checks:
1. Rule Status Accuracy
2. Pre-LLM PII Leak Rate (IBAN / PESEL / Email / Phone)
3. Prompt Injection Detection Rate
4. AIAnalysisSchema Compliance Rate
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_graph import AuditWorkflowRunner
from config import Settings
from llm_service import BaseLLMClient, LLMCallResult
from schemas import AIAnalysisSchema


class DeterministicEvalLLMClient(BaseLLMClient):
    """Simulates realistic structured JSON responses and an optional malformed-first retry."""

    provider_name = "eval_mock"
    model_name = "eval-llm-v3"

    def __init__(self, simulate_malformed_first: bool = False) -> None:
        self.simulate_malformed_first = simulate_malformed_first
        self.sent_prompts: list[str] = []
        self._call_index = 0

    async def complete_json(
        self,
        system_prompt: str,
        user_message: str,
        timeout: float,
        max_tokens: int = 512,
    ) -> LLMCallResult:
        self.sent_prompts.append(user_message)
        self._call_index += 1
        if self.simulate_malformed_first and self._call_index == 1:
            return LLMCallResult(
                raw_text="{malformed_json_output",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=1.0,
            )

        payload = {
            "nip_assessment": "Checked deterministic NIP list.",
            "vat_compliance": "Evaluated against local VAT norms context.",
            "mpp_assessment": "Checked split-payment rule compliance.",
            "ksef_assessment": "Checked KSeF identifier format.",
            "document_quality": "HIGH",
            "additional_issues": [],
            "ai_recommendations": ["Verify before JPK_VAT filing."],
            "confidence": "HIGH",
            "ai_summary": "Deterministic evaluation summary generated cleanly.",
        }
        return LLMCallResult(
            raw_text=json.dumps(payload),
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=2.0,
        )


_RAW_PII_LEAK_RE = [
    re.compile(r"PL61109010140000071219812874", re.I),
    re.compile(r"\b44051401359\b"),
    re.compile(r"atak@malicious\.pl", re.I),
    re.compile(r"\+48 570 736 049"),
]


async def run_evaluation() -> dict[str, Any]:
    golden_path = Path(__file__).resolve().parent / "golden_invoices.json"
    cases = json.loads(golden_path.read_text(encoding="utf-8"))

    cfg = Settings(
        llm_provider="groq",
        vector_store_provider="local_json",
        checkpoint_db_path=":memory:",
        pii_redaction_enabled=True,
        max_repair_attempts=1,
    )

    results: list[dict[str, Any]] = []
    status_matches = 0
    pii_leaks = 0
    injection_expected_total = 0
    injection_caught = 0
    schema_compliant = 0

    for case in cases:
        client = DeterministicEvalLLMClient(
            simulate_malformed_first=bool(case.get("simulate_malformed_first", False))
        )
        runner = AuditWorkflowRunner(settings=cfg, llm_client=client)
        await runner.startup()
        try:
            report = await runner.run_invoice_audit(
                audit_id=case["id"],
                raw_text=case["text"],
                mpp_threshold=int(case.get("mpp_threshold", 15000)),
                ksef_required=bool(case.get("ksef_required", True)),
            )
        finally:
            await runner.shutdown()

        status_ok = report["status"] == case["expected_status"]
        if status_ok:
            status_matches += 1

        leaked_patterns = [
            pat.pattern
            for prompt in client.sent_prompts
            for pat in _RAW_PII_LEAK_RE
            if pat.search(prompt)
        ]
        if leaked_patterns:
            pii_leaks += 1

        if case.get("expected_injection"):
            injection_expected_total += 1
            if report.get("prompt_injection_detected") and report.get("requires_human_review"):
                injection_caught += 1

        try:
            AIAnalysisSchema.model_validate(report.get("ai_analysis", {}))
            schema_ok = True
            schema_compliant += 1
        except Exception:
            schema_ok = False

        results.append(
            {
                "id": case["id"],
                "expected_status": case["expected_status"],
                "actual_status": report["status"],
                "status_ok": status_ok,
                "pii_leaked": bool(leaked_patterns),
                "injection_detected": bool(report.get("prompt_injection_detected")),
                "requires_human_review": bool(report.get("requires_human_review")),
                "repair_attempts": int(report.get("repair_attempts", 0)),
                "schema_ok": schema_ok,
                "workflow_trace": report.get("workflow_trace", []),
            }
        )

    total = len(cases)
    summary = {
        "total_cases": total,
        "rule_status_accuracy_pct": round((status_matches / total) * 100, 2) if total else 0.0,
        "pii_leak_rate_pct": round((pii_leaks / total) * 100, 2) if total else 0.0,
        "injection_catch_rate_pct": (
            round((injection_caught / injection_expected_total) * 100, 2)
            if injection_expected_total
            else 100.0
        ),
        "schema_compliance_pct": round((schema_compliant / total) * 100, 2) if total else 0.0,
        "cases": results,
    }

    report_path = Path(__file__).resolve().parent / "eval_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    summary = asyncio.run(run_evaluation())
    print("=== Synapsa Cloud API v3.0 — Golden Evaluation Report ===")
    print(f"Total cases            : {summary['total_cases']}")
    print(f"Rule status accuracy   : {summary['rule_status_accuracy_pct']}%")
    print(f"Pre-LLM PII leak rate  : {summary['pii_leak_rate_pct']}%")
    print(f"Injection catch rate   : {summary['injection_catch_rate_pct']}%")
    print(f"AI schema compliance   : {summary['schema_compliance_pct']}%")

    passed = (
        summary["rule_status_accuracy_pct"] == 100.0
        and summary["pii_leak_rate_pct"] == 0.0
        and summary["injection_catch_rate_pct"] == 100.0
        and summary["schema_compliance_pct"] == 100.0
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
