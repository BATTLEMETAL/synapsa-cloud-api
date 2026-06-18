"""
rag_service.py
==============
Pinecone vector DB + sentence-transformers (CPU) for embeddings.
No paid API needed — sentence-transformers runs locally on CPU.

Model: all-MiniLM-L6-v2 (80MB, dimension=384, fast on CPU)
Same library already installed in Synapsa.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from pinecone import Pinecone

logger = logging.getLogger("synapsa.rag")

PINECONE_INDEX_NAME = "vat-norms-pl"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


def _get_embedder():
    """Lazy-load fastembed model (downloaded once, cached locally)."""
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=EMBEDDING_MODEL)


_embedder = None


def _embed(text: str) -> list[float]:
    """Embed text using fastembed (CPU, pre-built wheels, no Rust needed)."""
    global _embedder
    if _embedder is None:
        logger.info("Loading fastembed model '%s'...", EMBEDDING_MODEL)
        _embedder = _get_embedder()
        logger.info("Model loaded.")
    embeddings = list(_embedder.embed([text[:500]]))
    return embeddings[0].tolist()


class VATRagService:
    """
    Retrieval-Augmented Generation service for Polish VAT law.

    Knowledge base: vat_norms.json loaded into Pinecone.
    Embeddings: sentence-transformers all-MiniLM-L6-v2 (CPU, free).
    Retrieval: cosine similarity, top-3 matches.
    """

    def __init__(self) -> None:
        pinecone_key = os.environ.get("PINECONE_API_KEY")
        if not pinecone_key:
            raise RuntimeError("PINECONE_API_KEY is not set.")

        pc = Pinecone(api_key=pinecone_key)
        self._index = pc.Index(PINECONE_INDEX_NAME)
        logger.info("VATRagService initialised (index=%s)", PINECONE_INDEX_NAME)

    async def get_context(self, query: str, invoice_year: int | None = None) -> str:
        """
        Retrieve relevant VAT regulation context for the given query.

        Args:
            query:        Text snippet from the invoice
            invoice_year: Invoice year for year-proximity filtering

        Returns:
            Concatenated context string from top matching documents.
        """
        # Embed query (CPU, synchronous — fast enough for single requests)
        vector = _embed(query[:500])

        # Optional year filter
        query_filter: dict | None = None
        if invoice_year:
            query_filter = {
                "year": {"$gte": invoice_year - 1, "$lte": invoice_year + 1}
            }

        try:
            results = self._index.query(
                vector=vector,
                top_k=3,
                filter=query_filter,
                include_metadata=True,
            )
            chunks = [
                match.metadata.get("text", "")
                for match in results.matches
                if match.metadata
            ]
            if chunks:
                return "\n---\n".join(chunks)
        except Exception as e:
            logger.warning("Pinecone query failed: %s", e)

        return "No specific VAT regulation context retrieved."


@lru_cache(maxsize=1)
def get_rag_service() -> VATRagService:
    """Return a cached singleton VATRagService instance."""
    return VATRagService()
