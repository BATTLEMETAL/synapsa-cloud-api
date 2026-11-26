"""Unit tests for multi-provider LLM service (Groq, Azure OpenAI + Managed Identity, fallback)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from config import Settings
from llm_service import (
    AzureOpenAILLMClient,
    GroqLLMClient,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    build_deterministic_fallback,
    get_llm_client,
)
from schemas import AIAnalysisSchema


def test_get_llm_client_selects_groq_and_rejects_unknown():
    with patch("groq.AsyncGroq") as mock_groq:
        client = get_llm_client(Settings(llm_provider="groq", groq_api_key="gsk-test"))
        assert isinstance(client, GroqLLMClient)
        mock_groq.assert_called_once_with(api_key="gsk-test")

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        get_llm_client(Settings(llm_provider="unknown_vendor"))


def test_azure_openai_client_supports_api_key_and_managed_identity():
    with patch("openai.AsyncAzureOpenAI") as mock_azure:
        cfg_key = Settings(
            llm_provider="azure_openai",
            azure_openai_endpoint="https://demo.openai.azure.com/",
            azure_openai_api_key="az-key",
            azure_openai_deployment="gpt-4o-mini",
            azure_openai_api_version="2024-10-21",
            azure_use_managed_identity=False,
        )
        client = get_llm_client(cfg_key)
        assert isinstance(client, AzureOpenAILLMClient)
        mock_azure.assert_called_once_with(
            azure_endpoint="https://demo.openai.azure.com/",
            api_key="az-key",
            api_version="2024-10-21",
        )

    with (
        patch("openai.AsyncAzureOpenAI") as mock_azure_mi,
        patch("azure.identity.DefaultAzureCredential") as mock_cred,
        patch("azure.identity.get_bearer_token_provider", return_value="token_fn") as mock_provider,
    ):
        cfg_mi = Settings(
            llm_provider="azure_openai",
            azure_openai_endpoint="https://demo.openai.azure.com/",
            azure_openai_deployment="gpt-4o-mini",
            azure_openai_api_version="2024-10-21",
            azure_use_managed_identity=True,
        )
        client_mi = get_llm_client(cfg_mi)
        assert isinstance(client_mi, AzureOpenAILLMClient)
        mock_cred.assert_called_once()
        mock_provider.assert_called_once()
        mock_azure_mi.assert_called_once_with(
            azure_endpoint="https://demo.openai.azure.com/",
            azure_ad_token_provider="token_fn",
            api_version="2024-10-21",
        )


async def test_llm_error_classification_rate_limit_timeout_and_provider():
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create = AsyncMock(
        side_effect=RuntimeError("Error code: 429 rate_limit_exceeded")
    )
    with patch("groq.AsyncGroq", return_value=fake_sdk):
        client = GroqLLMClient(api_key="gsk-test")
        with pytest.raises(LLMRateLimitError):
            await client.complete_json("sys", "usr", timeout=5.0)

    fake_sdk.chat.completions.create = AsyncMock(side_effect=TimeoutError("Request timed out"))
    with patch("openai.AsyncAzureOpenAI", return_value=fake_sdk):
        az_client = AzureOpenAILLMClient(
            endpoint="https://demo.openai.azure.com/",
            deployment="gpt-4o-mini",
            api_key="secret",
        )
        with pytest.raises(LLMTimeoutError):
            await az_client.complete_json("sys", "usr", timeout=5.0)

    fake_sdk.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
    )
    with patch("openai.AsyncAzureOpenAI", return_value=fake_sdk):
        az_ok = AzureOpenAILLMClient(
            endpoint="https://demo.openai.azure.com/",
            deployment="gpt-4o-mini",
            api_key="secret",
        )
        res = await az_ok.complete_json("sys", "usr", timeout=5.0)
        assert res.provider == "azure_openai"
        assert res.usage["total_tokens"] == 15

    with pytest.raises(LLMProviderError):
        AzureOpenAILLMClient(endpoint="", deployment="gpt-4o-mini", api_key="secret")


def test_deterministic_fallback_validates_against_schema():
    fb = build_deterministic_fallback(
        {
            "status": "ERRORS",
            "detected_nips": ["5260304403"],
            "detected_ksef": None,
            "formal_errors": ["Missing mandatory KSeF number"],
            "calculation_errors": [],
            "warnings": [],
            "recommendations": ["Submit invoice to KSeF."],
        },
        reason="429 rate limit",
        provider="groq",
    )
    validated = AIAnalysisSchema.model_validate(fb)
    assert validated.confidence == "N/A"
    assert "429 rate limit" in validated.ai_summary
