"""
scripts/seed_pinecone.py
========================
One-time script: loads vat_norms.json into Pinecone.
Uses sentence-transformers (CPU, free) for embeddings.
Run this ONCE locally before deploying the API.

Usage:
    set PINECONE_API_KEY=...
    python scripts/seed_pinecone.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinecone import Pinecone, ServerlessSpec
from fastembed import TextEmbedding

INDEX_NAME = "vat-norms-pl"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


def main() -> None:
    pinecone_key = os.environ.get("PINECONE_API_KEY")
    if not pinecone_key:
        print("[ERROR] PINECONE_API_KEY not set.")
        sys.exit(1)

    # Load knowledge base
    knowledge_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "knowledge", "vat_norms.json"
    )
    if not os.path.exists(knowledge_path):
        print(f"[ERROR] Knowledge file not found: {knowledge_path}")
        sys.exit(1)

    with open(knowledge_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    years_data = data.get("years", {})
    print(f"[OK] Loaded {len(years_data)} year records from vat_norms.json")

    # Load embedding model (CPU, no API key needed)
    print(f"[LOAD] Loading fastembed model '{EMBEDDING_MODEL}'...")
    model = TextEmbedding(model_name=EMBEDDING_MODEL)
    print("[OK] Model loaded.")

    # Init Pinecone
    pc = Pinecone(api_key=pinecone_key)

    # Delete old index if wrong dimension, recreate
    existing = [idx.name for idx in pc.list_indexes()]
    if INDEX_NAME in existing:
        stats = pc.Index(INDEX_NAME).describe_index_stats()
        # Check if index exists with correct dimension
        print(f"[INFO] Index '{INDEX_NAME}' already exists — deleting to recreate with dim={EMBEDDING_DIM}")
        pc.delete_index(INDEX_NAME)
        time.sleep(5)

    print(f"[NEW] Creating Pinecone index '{INDEX_NAME}' (dim={EMBEDDING_DIM})...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print("[WAIT] Waiting for index to be ready...")
    time.sleep(12)

    index = pc.Index(INDEX_NAME)

    # Build and upsert vectors
    vectors = []
    for year_str, year_data in years_data.items():
        year = int(year_str)

        notes = " ".join(year_data.get("important_notes", []))
        rates = ", ".join(str(r) for r in year_data.get("vat_rates", []))
        required_fields = ", ".join(year_data.get("required_fields", []))
        ksef_info = (
            "KSeF required" if year_data.get("ksef_required")
            else ("KSeF voluntary" if year_data.get("ksef_voluntary") else "No KSeF requirement")
        )
        mpp_thr = year_data.get("split_payment_threshold_pln")
        mpp_info = f"MPP mandatory above {mpp_thr} PLN" if mpp_thr else "No MPP requirement"

        text = (
            f"Polish VAT regulations year {year}. "
            f"Description: {year_data.get('description', '')}. "
            f"VAT rates: {rates}%. "
            f"Required invoice fields: {required_fields}. "
            f"KSeF status: {ksef_info}. "
            f"Split payment MPP: {mpp_info}. "
            f"Important notes: {notes}"
        )

        print(f"  [EMB] Encoding year {year}...")
        embedding = list(model.embed([text]))[0].tolist()

        vectors.append({
            "id": f"vat_year_{year}",
            "values": embedding,
            "metadata": {
                "year": year,
                "text": text,
                "ksef_required": bool(year_data.get("ksef_required", False)),
                "mpp_threshold": mpp_thr or 0,
                "vat_rates": rates,
            },
        })

    print(f"\n[UPLOAD] Upserting {len(vectors)} vectors to Pinecone...")
    index.upsert(vectors=vectors)
    time.sleep(3)

    stats = index.describe_index_stats()
    print(f"\n[DONE] Pinecone seeded: {stats.total_vector_count} vectors in '{INDEX_NAME}'")
    print("[READY] Deploy the API now!")


if __name__ == "__main__":
    main()
