"""
rag_service.py
==============
Multi-backend Retrieval-Augmented Generation service for Polish VAT law.

Backends (controlled by VECTOR_STORE_PROVIDER):
1. pinecone        — Pinecone Serverless index + local fastembed CPU embeddings (default)
2. azure_ai_search — Azure AI Search hybrid text+vector query (API key or Managed Identity)
3. local_json      — Deterministic offline retrieval from knowledge/vat_norms.json (0 cost)

Any network/auth failure on cloud backends automatically falls back to local_json
so VAT regulatory context remains available without crashing requests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any

import httpx

from config import Settings, get_settings

logger = logging.getLogger("synapsa.rag")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

_embedder = None
_embedder_lock = threading.Lock()


@dataclass
class RAGResult:
    """Structured RAG lookup output with backend provenance."""

    context: str
    backend: str
    rag_ok: bool
    sources: list[str] = field(default_factory=list)


def _get_embedder():
    """Lazy-load fastembed model (downloaded once, cached locally on CPU)."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDING_MODEL)


def _embed(text: str) -> list[float]:
    """Thread-safe synchronous fastembed encoding (called inside asyncio.to_thread)."""
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            logger.info("Loading fastembed model '%s'...", EMBEDDING_MODEL)
            _embedder = _get_embedder()
            logger.info("fastembed model loaded.")
    embeddings = list(_embedder.embed([text[:500]]))
    return embeddings[0].tolist()


def _load_vat_norms() -> dict[str, Any]:
    """Load bundled Polish VAT norms JSON."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "knowledge", "vat_norms.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_year_record(year_str: str, record: dict[str, Any]) -> str:
    notes = " ".join(record.get("important_notes", []))
    rates = ", ".join(str(r) for r in record.get("vat_rates", []))
    req_fields = ", ".join(record.get("required_fields", []))
    ksef_info = (
        "KSeF required"
        if record.get("ksef_required")
        else ("KSeF voluntary" if record.get("ksef_voluntary") else "No KSeF requirement")
    )
    mpp_thr = record.get("split_payment_threshold_pln")
    mpp_info = f"MPP mandatory above {mpp_thr} PLN" if mpp_thr else "No MPP requirement"
    return (
        f"Polish VAT regulations year {year_str}. "
        f"Description: {record.get('description', '')}. "
        f"VAT rates: {rates}%. "
        f"Required invoice fields: {req_fields}. "
        f"KSeF status: {ksef_info}. "
        f"Split payment MPP: {mpp_info}. "
        f"Important notes: {notes}"
    )


def _retrieve_local_json(query: str, invoice_year: int | None, backend_label: str) -> RAGResult:
    """Deterministic zero-cost retrieval directly from bundled vat_norms.json."""
    norms = _load_vat_norms()
    years_data = norms.get("years", {})
    if not years_data:
        return RAGResult(
            context="No specific VAT regulation context retrieved.",
            backend=backend_label,
            rag_ok=False,
            sources=[],
        )

    query_lower = (query or "").lower()
    available_years = sorted((int(y) for y in years_data if str(y).isdigit()), reverse=True)
    target_year = invoice_year if (invoice_year and str(invoice_year) in years_data) else (
        available_years[0] if available_years else None
    )

    candidate_years: list[int] = []
    if target_year is not None:
        for delta in (0, -1, 1):
            y = target_year + delta
            if str(y) in years_data and y not in candidate_years:
                candidate_years.append(y)

    # Boost years whose notes match query keywords (KSeF / MPP / SLIM / tarcza)
    keywords = [kw for kw in ("ksef", "podzielon", "mpp", "slim", "tarcza", "nip", "vat") if kw in query_lower]
    scored_years: list[tuple[int, int]] = []
    for y in available_years:
        if y in candidate_years:
            continue
        blob = json.dumps(years_data[str(y)], ensure_ascii=False).lower()
        score = sum(1 for kw in keywords if kw in blob)
        if score > 0:
            scored_years.append((score, y))
    scored_years.sort(reverse=True)
    for _, y in scored_years:
        if len(candidate_years) >= 3:
            break
        candidate_years.append(y)

    selected = candidate_years[:3] if candidate_years else available_years[:3]
    chunks = [_format_year_record(str(y), years_data[str(y)]) for y in selected]
    sources = [f"vat_year_{y}" for y in selected]
    return RAGResult(
        context="\n---\n".join(chunks),
        backend=backend_label,
        rag_ok=bool(chunks),
        sources=sources,
    )


class VATRagService:
    """
    Retrieval-Augmented Generation service for Polish VAT law.
    Supports Pinecone, Azure AI Search, and deterministic local_json fallback.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._pinecone_index = None

    def _get_pinecone_index(self):
        if self._pinecone_index is not None:
            return self._pinecone_index
        if not self.settings.pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY is not set.")
        from pinecone import Pinecone

        pc = Pinecone(api_key=self.settings.pinecone_api_key)
        self._pinecone_index = pc.Index(self.settings.pinecone_index_name)
        logger.info("Pinecone index initialised (index=%s)", self.settings.pinecone_index_name)
        return self._pinecone_index

    async def _query_pinecone(self, query: str, invoice_year: int | None) -> RAGResult:
        index = self._get_pinecone_index()
        vector = await asyncio.to_thread(_embed, query[:500])

        query_filter: dict[str, Any] | None = None
        if invoice_year:
            query_filter = {"year": {"$gte": invoice_year - 1, "$lte": invoice_year + 1}}

        results = await asyncio.to_thread(
            index.query,
            vector=vector,
            top_k=3,
            filter=query_filter,
            include_metadata=True,
        )
        matches = getattr(results, "matches", []) or []
        chunks: list[str] = []
        sources: list[str] = []
        for match in matches:
            meta = getattr(match, "metadata", None) or {}
            text_chunk = meta.get("text", "")
            if text_chunk:
                chunks.append(text_chunk)
                sources.append(str(getattr(match, "id", "pinecone_doc")))

        if chunks:
            return RAGResult(
                context="\n---\n".join(chunks),
                backend="pinecone",
                rag_ok=True,
                sources=sources,
            )
        raise RuntimeError("Pinecone returned zero matching chunks.")

    def _azure_search_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.azure_search_api_key and not self.settings.azure_use_managed_identity:
            headers["api-key"] = self.settings.azure_search_api_key
            return headers

        from azure.identity import DefaultAzureCredential

        token = DefaultAzureCredential().get_token("https://search.azure.com/.default")
        headers["Authorization"] = f"Bearer {token.token}"
        return headers

    async def _query_azure_ai_search(self, query: str, invoice_year: int | None) -> RAGResult:
        endpoint = (self.settings.azure_search_endpoint or "").rstrip("/")
        if not endpoint:
            raise RuntimeError("AZURE_SEARCH_ENDPOINT is not set.")

        vector = await asyncio.to_thread(_embed, query[:500])
        headers = await asyncio.to_thread(self._azure_search_headers)
        url = (
            f"{endpoint}/indexes/{self.settings.azure_search_index}/docs/search"
            f"?api-version={self.settings.azure_search_api_version}"
        )
        payload: dict[str, Any] = {
            "search": query[:200],
            "top": 3,
            "select": "id,year,text",
            "vectorQueries": [
                {
                    "kind": "vector",
                    "vector": vector,
                    "fields": "content_vector",
                    "k": 3,
                }
            ],
        }
        if invoice_year:
            payload["filter"] = f"year ge {invoice_year - 1} and year le {invoice_year + 1}"

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        docs = data.get("value", []) or []
        chunks = [str(doc.get("text", "")) for doc in docs if doc.get("text")]
        sources = [str(doc.get("id", "azure_search_doc")) for doc in docs if doc.get("text")]
        if chunks:
            return RAGResult(
                context="\n---\n".join(chunks),
                backend="azure_ai_search",
                rag_ok=True,
                sources=sources,
            )
        raise RuntimeError("Azure AI Search returned zero matching chunks.")

    async def retrieve(self, query: str, invoice_year: int | None = None) -> RAGResult:
        """Retrieve relevant VAT regulation context using the configured vector backend."""
        provider = self.settings.vector_store_provider

        if provider == "local_json":
            return _retrieve_local_json(query, invoice_year, backend_label="local_json")

        if provider == "azure_ai_search":
            try:
                return await self._query_azure_ai_search(query, invoice_year)
            except Exception as exc:
                logger.warning("Azure AI Search failed (%s) — falling back to local_json", exc)
                return _retrieve_local_json(query, invoice_year, backend_label="local_json_fallback")

        # Default: pinecone
        try:
            return await self._query_pinecone(query, invoice_year)
        except Exception as exc:
            logger.warning("Pinecone retrieval failed (%s) — falling back to local_json", exc)
            return _retrieve_local_json(query, invoice_year, backend_label="local_json_fallback")

    async def get_context(self, query: str, invoice_year: int | None = None) -> str:
        """Backward-compatible wrapper returning context text only."""
        result = await self.retrieve(query=query, invoice_year=invoice_year)
        return result.context


_rag_singleton: VATRagService | None = None


def get_rag_service(settings: Settings | None = None) -> VATRagService:
    """Return a VATRagService instance (cached singleton when settings is omitted)."""
    if settings is not None:
        return VATRagService(settings=settings)
    global _rag_singleton
    if _rag_singleton is None:
        _rag_singleton = VATRagService(settings=get_settings())
    return _rag_singleton
