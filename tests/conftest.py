"""Shared fixtures and deterministic fake clients for Synapsa Cloud API tests."""

from __future__ import annotations

import json
from typing import Any

from llm_service import (
    BaseLLMClient,
    LLMCallResult,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)


def valid_ai_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "nip_assessment": "Seller and buyer NIP checksums valid.",
        "vat_compliance": "VAT rate 23% compliant with 2026 norms.",
        "mpp_assessment": "Split payment threshold verified.",
        "ksef_assessment": "KSeF identifier validated.",
        "document_quality": "HIGH",
        "additional_issues": [],
        "ai_recommendations": ["Archive invoice in KSeF repository."],
        "confidence": "HIGH",
        "ai_summary": "Invoice audited cleanly with no semantic contradictions.",
    }
    payload.update(overrides)
    return payload


class FakeLLMClient(BaseLLMClient):
    """Deterministic async mock LLM recording every prompt sent to it."""

    def __init__(
        self,
        responses: list[str | Exception],
        provider_name: str = "groq",
        model_name: str = "fake-llm",
    ) -> None:
        self._responses = list(responses)
        self.provider_name = provider_name
        self.model_name = model_name
        self.calls: list[dict[str, Any]] = []

    async def complete_json(
        self,
        system_prompt: str,
        user_message: str,
        timeout: float,
        max_tokens: int = 512,
    ) -> LLMCallResult:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_message": user_message,
                "timeout": timeout,
                "max_tokens": max_tokens,
            }
        )
        item = self._responses.pop(0) if self._responses else json.dumps(valid_ai_payload())
        if isinstance(item, Exception):
            raise item
        return LLMCallResult(
            raw_text=item,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=12.5,
            usage={"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
        )


SAMPLE_VALID_2026_INVOICE = """FAKTURA VAT
Nr FV/2026/06/001
Data wystawienia: 18.06.2026
Data sprzedazy: 18.06.2026

Sprzedawca:
Firma Testowa Sp. z o.o.
NIP sprzedawcy: 5260304403

Nabywca:
Bank Polski S.A.
NIP nabywcy: 5260304403

KSeF: 5260304403-20260618-ABCDEF-123456-9A
Konto bankowe: PL61109010140000071219812874
Termin platnosci: 25.06.2026

Pozycje:
1. Usluga doradztwa IT  netto: 10 000,00  VAT 23%  vat: 2 300,00  brutto: 12 300,00

RAZEM: brutto 12 300,00 PLN
"""

__all__ = [
    "FakeLLMClient",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "SAMPLE_VALID_2026_INVOICE",
    "valid_ai_payload",
]
