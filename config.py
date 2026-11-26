"""
config.py
=========
Centralized environment configuration for Synapsa Cloud API.
Supports both Render free-tier (Groq + Pinecone) and Azure Enterprise
(Azure OpenAI + Azure AI Search + Managed Identity + Key Vault).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache

logger = logging.getLogger("synapsa.config")


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


def _parse_origins(value: str | None) -> list[str]:
    if not value or not value.strip():
        return ["*"]
    origins = [item.strip() for item in value.split(",") if item.strip()]
    return origins or ["*"]


@dataclass
class Settings:
    """Application runtime configuration resolved from environment variables."""

    llm_provider: str = "groq"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"

    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_deployment: str = "gpt-4o-mini"
    azure_openai_api_version: str = "2024-10-21"
    azure_use_managed_identity: bool = False

    azure_key_vault_url: str | None = None

    vector_store_provider: str = "pinecone"
    pinecone_api_key: str | None = None
    pinecone_index_name: str = "vat-norms-pl"

    azure_search_endpoint: str | None = None
    azure_search_index: str = "vat-norms-pl"
    azure_search_api_key: str | None = None
    azure_search_api_version: str = "2024-07-01"

    pii_redaction_enabled: bool = True
    api_key: str | None = None
    cors_allow_origins: list[str] = field(default_factory=lambda: ["*"])
    checkpoint_db_path: str = "data/audit_checkpoints.db"
    llm_timeout_seconds: float = 25.0
    max_repair_attempts: int = 1
    max_file_size_bytes: int = 5 * 1024 * 1024
    hosting_env: str = "Render.com (Docker)"

    @classmethod
    def from_env(cls) -> Settings:
        """Build a Settings instance from current OS environment variables."""
        env = os.environ
        return cls(
            llm_provider=env.get("LLM_PROVIDER", "groq").strip().lower() or "groq",
            groq_api_key=env.get("GROQ_API_KEY") or None,
            groq_model=env.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
            azure_openai_endpoint=env.get("AZURE_OPENAI_ENDPOINT") or None,
            azure_openai_api_key=env.get("AZURE_OPENAI_API_KEY") or None,
            azure_openai_deployment=env.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini").strip() or "gpt-4o-mini",
            azure_openai_api_version=env.get("AZURE_OPENAI_API_VERSION", "2024-10-21").strip() or "2024-10-21",
            azure_use_managed_identity=_parse_bool(env.get("AZURE_USE_MANAGED_IDENTITY"), False),
            azure_key_vault_url=env.get("AZURE_KEY_VAULT_URL") or None,
            vector_store_provider=env.get("VECTOR_STORE_PROVIDER", "pinecone").strip().lower() or "pinecone",
            pinecone_api_key=env.get("PINECONE_API_KEY") or None,
            pinecone_index_name=env.get("PINECONE_INDEX_NAME", "vat-norms-pl").strip() or "vat-norms-pl",
            azure_search_endpoint=env.get("AZURE_SEARCH_ENDPOINT") or None,
            azure_search_index=env.get("AZURE_SEARCH_INDEX", "vat-norms-pl").strip() or "vat-norms-pl",
            azure_search_api_key=env.get("AZURE_SEARCH_API_KEY") or None,
            azure_search_api_version=env.get("AZURE_SEARCH_API_VERSION", "2024-07-01").strip() or "2024-07-01",
            pii_redaction_enabled=_parse_bool(env.get("PII_REDACTION_ENABLED"), True),
            api_key=env.get("API_KEY") or None,
            cors_allow_origins=_parse_origins(env.get("CORS_ALLOW_ORIGINS")),
            checkpoint_db_path=env.get("CHECKPOINT_DB_PATH", "data/audit_checkpoints.db").strip() or "data/audit_checkpoints.db",
            llm_timeout_seconds=_parse_float(env.get("LLM_TIMEOUT_SECONDS"), 25.0),
            max_repair_attempts=max(0, _parse_int(env.get("MAX_REPAIR_ATTEMPTS"), 1)),
            max_file_size_bytes=_parse_int(env.get("MAX_FILE_SIZE_BYTES"), 5 * 1024 * 1024),
            hosting_env=env.get("HOSTING_ENV", "Render.com (Docker)").strip() or "Render.com (Docker)",
        )

    def active_model_label(self) -> str:
        """Return human-readable active LLM label for health/info endpoints."""
        if self.llm_provider == "azure_openai":
            return f"{self.azure_openai_deployment} (Azure OpenAI)"
        return f"{self.groq_model} (Groq)"

    def active_index_name(self) -> str:
        """Return active vector index name based on vector_store_provider."""
        if self.vector_store_provider == "azure_ai_search":
            return self.azure_search_index
        if self.vector_store_provider == "local_json":
            return "vat_norms.json"
        return self.pinecone_index_name


def hydrate_secrets_from_key_vault(settings: Settings) -> Settings:
    """
    Optionally hydrate missing API secrets from Azure Key Vault using Managed Identity.
    Degrades safely without crashing if Azure credentials are unavailable locally.
    """
    if not settings.azure_key_vault_url:
        return settings

    try:
        from azure.identity import DefaultAzureCredential
        from azure.keyvault.secrets import SecretClient

        credential = DefaultAzureCredential()
        client = SecretClient(vault_url=settings.azure_key_vault_url, credential=credential)

        secret_map = {
            "groq_api_key": "groq-api-key",
            "azure_openai_api_key": "azure-openai-api-key",
            "pinecone_api_key": "pinecone-api-key",
            "azure_search_api_key": "azure-search-api-key",
            "api_key": "synapsa-api-key",
        }
        for attr, secret_name in secret_map.items():
            if getattr(settings, attr):
                continue
            try:
                secret = client.get_secret(secret_name)
                if secret and secret.value:
                    setattr(settings, attr, secret.value)
            except Exception as exc:
                logger.debug("Optional Key Vault secret '%s' not loaded: %s", secret_name, exc)

        logger.info("Azure Key Vault secret hydration completed for %s", settings.azure_key_vault_url)
    except Exception as exc:
        logger.warning("Azure Key Vault hydration skipped due to error: %s", exc)

    return settings


@lru_cache(maxsize=1)
def _cached_settings() -> Settings:
    return Settings.from_env()


def get_settings(reload: bool = False) -> Settings:
    """Return cached Settings, optionally reloading from environment."""
    if reload:
        _cached_settings.cache_clear()
    return _cached_settings()
