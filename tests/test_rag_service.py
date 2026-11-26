"""Unit tests for multi-backend RAG service (local_json, Pinecone, Azure AI Search + fallback)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from config import Settings
from rag_service import VATRagService


async def test_rag_local_json_returns_relevant_year_and_ksef_notes():
    cfg = Settings(vector_store_provider="local_json")
    rag = VATRagService(settings=cfg)

    res = await rag.retrieve(query="Faktura VAT 2026 KSeF MPP", invoice_year=2026)

    assert res.rag_ok is True
    assert res.backend == "local_json"
    assert "2026" in res.context
    assert "KSeF" in res.context
    assert "vat_year_2026" in res.sources


async def test_rag_pinecone_success_and_fallback_on_error():
    cfg = Settings(
        vector_store_provider="pinecone",
        pinecone_api_key="pc-test-key",
        pinecone_index_name="vat-norms-pl",
    )
    rag = VATRagService(settings=cfg)

    mock_index = MagicMock()
    mock_index.query.return_value = SimpleNamespace(
        matches=[
            SimpleNamespace(
                id="vat_year_2026",
                metadata={"text": "Polish VAT 2026: KSeF mandatory from 01.04.2026."},
            )
        ]
    )
    mock_pc = MagicMock()
    mock_pc.Index.return_value = mock_index

    with (
        patch("rag_service._embed", return_value=[0.1] * 384),
        patch("pinecone.Pinecone", return_value=mock_pc),
    ):
        res = await rag.retrieve(query="Faktura KSeF", invoice_year=2026)

    assert res.rag_ok is True
    assert res.backend == "pinecone"
    assert "KSeF mandatory" in res.context
    mock_index.query.assert_called_once()

    # Now simulate Pinecone failure -> must fall back cleanly to local_json_fallback
    rag_fail = VATRagService(settings=cfg)
    mock_index_fail = MagicMock()
    mock_index_fail.query.side_effect = RuntimeError("Pinecone unreachable")
    mock_pc_fail = MagicMock()
    mock_pc_fail.Index.return_value = mock_index_fail

    with (
        patch("rag_service._embed", return_value=[0.1] * 384),
        patch("pinecone.Pinecone", return_value=mock_pc_fail),
    ):
        fb = await rag_fail.retrieve(query="Faktura KSeF", invoice_year=2026)

    assert fb.rag_ok is True
    assert fb.backend == "local_json_fallback"
    assert "2026" in fb.context


async def test_rag_azure_ai_search_hybrid_query_and_managed_identity():
    cfg = Settings(
        vector_store_provider="azure_ai_search",
        azure_search_endpoint="https://synapsa-search.search.windows.net",
        azure_search_index="vat-norms-pl",
        azure_search_api_version="2024-07-01",
        azure_use_managed_identity=True,
    )
    rag = VATRagService(settings=cfg)

    captured: dict = {}

    async def fake_post(url, json=None, headers=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return httpx.Response(
            200,
            json={
                "value": [
                    {
                        "id": "vat_year_2026",
                        "year": 2026,
                        "text": "Azure Search: KSeF required in 2026.",
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    mock_http = AsyncMock()
    mock_http.post = AsyncMock(side_effect=fake_post)
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=False)

    mock_cred = MagicMock()
    mock_cred.get_token.return_value = SimpleNamespace(token="az-bearer-token")

    with (
        patch("rag_service._embed", return_value=[0.2] * 384),
        patch("azure.identity.DefaultAzureCredential", return_value=mock_cred),
        patch("rag_service.httpx.AsyncClient", return_value=mock_http),
    ):
        res = await rag.retrieve(query="KSeF 2026", invoice_year=2026)

    assert res.rag_ok is True
    assert res.backend == "azure_ai_search"
    assert "Azure Search: KSeF required in 2026." in res.context
    assert captured["headers"]["Authorization"] == "Bearer az-bearer-token"
    assert captured["json"]["filter"] == "year ge 2025 and year le 2027"
    assert captured["json"]["vectorQueries"][0]["fields"] == "content_vector"
