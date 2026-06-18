"""
llm_service.py
==============
Groq API (Llama 3.3 70B) — FREE, replaces OpenAI GPT-4o-mini.
Same as the Groq fallback already used in Synapsa (Shortsyt pipeline).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from groq import AsyncGroq

logger = logging.getLogger("synapsa.llm")

_client: AsyncGroq | None = None


def _get_client() -> AsyncGroq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set.")
        _client = AsyncGroq(api_key=api_key)
    return _client


SYSTEM_PROMPT = """You are an expert Polish VAT invoice auditor with deep knowledge of Polish tax law.
You will receive:
1. Extracted invoice text
2. Relevant VAT regulation context retrieved from a knowledge base

Your task: Perform a semantic audit of the invoice and return a structured JSON analysis.

Return ONLY valid JSON with this exact structure:
{
  "nip_assessment": "string — assessment of NIP numbers found",
  "vat_compliance": "string — VAT rate compliance assessment",
  "mpp_assessment": "string — split payment (MPP) assessment",
  "ksef_assessment": "string — KSeF number assessment",
  "document_quality": "HIGH or MEDIUM or LOW",
  "additional_issues": ["list of any other issues found"],
  "ai_recommendations": ["list of specific recommendations"],
  "confidence": "HIGH or MEDIUM or LOW",
  "ai_summary": "2-3 sentence overall assessment"
}

Be specific. Reference actual values from the invoice text. Do not invent values not present in the text.
"""


async def analyze_invoice_with_ai(
    document_text: str,
    rag_context: str,
    rule_based_result: dict,
) -> dict[str, Any]:
    """
    Llama 3.3 70B semantic analysis of an invoice via Groq API.

    Args:
        document_text:      Raw extracted invoice text
        rag_context:        Relevant VAT law context from Pinecone RAG
        rule_based_result:  Result from vat_validator.run_audit()

    Returns:
        Parsed JSON dict with AI analysis
    """
    client = _get_client()

    rule_summary = (
        f"Rule-based pre-check:\n"
        f"- Status: {rule_based_result.get('status')}\n"
        f"- Formal errors: {rule_based_result.get('formal_errors', [])}\n"
        f"- Calculation errors: {rule_based_result.get('calculation_errors', [])}\n"
        f"- Invoice year: {rule_based_result.get('invoice_year')}\n"
    )

    user_message = (
        f"=== VAT REGULATIONS CONTEXT ===\n{rag_context}\n\n"
        f"=== RULE-BASED PRE-CHECK ===\n{rule_summary}\n\n"
        f"=== INVOICE TEXT ===\n{document_text[:3500]}"
    )

    try:
        response = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        return json.loads(raw)

    except json.JSONDecodeError as e:
        logger.error("JSON decode error from Groq response: %s", e)
        return {
            "error": "Failed to parse AI response as JSON",
            "ai_summary": "AI analysis failed — rule-based results are still valid.",
            "confidence": "LOW",
        }
    except Exception as e:
        logger.error("Groq API error: %s", e)
        return {
            "error": str(e),
            "ai_summary": "AI analysis unavailable — see rule-based results.",
            "confidence": "LOW",
        }
