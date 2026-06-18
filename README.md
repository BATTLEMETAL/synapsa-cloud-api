# 🧾 Synapsa Cloud — VAT Invoice Auditor API

[![Live API](https://img.shields.io/badge/Live-API-brightgreen)](https://synapsa-cloud-api.railway.app/docs)
[![Python](https://img.shields.io/badge/Python-3.12-blue)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)]()
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-orange)]()
[![Pinecone](https://img.shields.io/badge/Vector_DB-Pinecone-6B3FA0)]()
[![Docker](https://img.shields.io/badge/Docker-Railway.app-0B0D0E)]()

> **Production-deployed REST API** for Polish VAT invoice auditing using RAG + LLM.
> Migrated from an offline GPU system (Qwen 2.5 + ChromaDB on RTX 3060) to a cloud-native architecture.

---

## 🚀 Live Demo

**Swagger UI:** [https://synapsa-cloud-api.railway.app/docs](https://synapsa-cloud-api.railway.app/docs)

Upload a Polish invoice (PDF/PNG/JPG) and receive a structured audit report in seconds.

---

## 🏗️ Architecture

```
Client (PDF/PNG invoice)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│              FastAPI (Railway.app)                   │
│                                                      │
│  1. Document Parser                                  │
│     PyMuPDF → text layer                            │
│     Tesseract OCR → fallback for scanned docs       │
│                                                      │
│  2. Rule-Based Validator (vat_validator.py)          │
│     NIP checksum · VAT rates · MPP · KSeF · Math    │
│                                                      │
│  3. RAG Retrieval (Pinecone)                        │
│     text-embedding-3-small → cosine similarity      │
│     Knowledge base: Polish VAT law 2018-2026         │
│                                                      │
│  4. AI Analysis (GPT-4o-mini)                       │
│     Semantic audit with legal context               │
└─────────────────────────────────────────────────────┘
        │
        ▼
  JSON audit report
  (errors · warnings · AI recommendations)
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe |
| `GET` | `/info` | Architecture metadata |
| `POST` | `/audit/rule-only` | Fast rule-based audit (no AI cost) |
| `POST` | `/audit/invoice` | Full audit: rule-based + GPT-4o-mini + Pinecone |

### Example response (`/audit/invoice`)

```json
{
  "audit_id": "3f8a2c1d-...",
  "invoice_year": 2026,
  "status": "ERRORS",
  "formal_errors": [
    "Missing mandatory KSeF number (required from 01.04.2026)"
  ],
  "calculation_errors": [],
  "warnings": ["Missing payment due date"],
  "detected_nips": ["5213003161"],
  "ai_analysis": {
    "vat_compliance": "VAT rate 23% is valid for 2026",
    "ksef_assessment": "KSeF number absent — legally required since 01.04.2026",
    "document_quality": "MEDIUM",
    "confidence": "HIGH",
    "ai_summary": "Invoice contains one critical error: missing KSeF number..."
  },
  "rag_context_used": true
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Framework** | FastAPI (async) + Pydantic v2 |
| **LLM** | OpenAI GPT-4o-mini |
| **Embeddings** | OpenAI text-embedding-3-small |
| **Vector DB** | Pinecone (serverless, `vat-norms-pl` index) |
| **OCR** | PyMuPDF + Tesseract (pol+eng) |
| **Hosting** | Railway.app (Docker container) |
| **Knowledge Base** | Polish VAT law 2018-2026 (KSeF, MPP, SLIM VAT 3) |

---

## 🔧 Local Setup

```bash
# Clone
git clone https://github.com/BATTLEMETAL/synapsa-cloud-api
cd synapsa-cloud-api

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your API keys

# Seed Pinecone (run ONCE)
python scripts/seed_pinecone.py

# Run
python api.py
# Open: http://localhost:8000/docs
```

---

## 🏠 Origin

This project is a **cloud migration** of [Synapsa](https://github.com/BATTLEMETAL) — a local multi-agent AI system built for Polish accounting firms with strict GDPR requirements.

The original system runs 100% offline on consumer hardware (RTX 3060 12GB):
- Local LLM: Qwen 2.5 7B (NF4 quantization via BitsAndBytes)
- Local vector DB: ChromaDB + sentence-transformers
- Custom Triton patches for Windows GPU compatibility

This version replaces the GPU stack with cloud APIs while keeping the domain logic (NIP validation, VAT rules, KSeF) unchanged.

---

*Built by Michał Zalewski | [github.com/BATTLEMETAL](https://github.com/BATTLEMETAL)*
