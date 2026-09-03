# Synapsa Cloud API

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Swagger_UI-46E3B7?logo=render&logoColor=white)](https://synapsa-cloud-api.onrender.com/docs)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)
[![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.3%2070B-F55036)](https://groq.com)
[![Pinecone](https://img.shields.io/badge/Vector_DB-Pinecone-6B3FA0)](https://www.pinecone.io)
[![Deploy](https://img.shields.io/badge/Deploy-Render.com-46E3B7?logo=render&logoColor=white)](https://synapsa-cloud-api.onrender.com/docs)

> **Production-grade REST API** for Polish VAT invoice auditing using RAG + LLM.  
> Cloud-native migration from an offline GPU system (Qwen 2.5 + ChromaDB on RTX 3060).

---

## 🚀 Live Demo & Deployment

### 🌐 Live Interactive Swagger UI
👉 **[synapsa-cloud-api.onrender.com/docs](https://synapsa-cloud-api.onrender.com/docs)**  
Liveness & metadata probe: **[`/health`](https://synapsa-cloud-api.onrender.com/health)**

> *Note: Hosted on Render Free Tier. The container spins down during inactivity — initial cold start may take ~30–50 seconds on first request.*

### 🐳 Run Locally via Docker

```bash
# 1. Build and run container
docker build -t synapsa-cloud-api .
docker run -p 8000:8000 --env-file .env synapsa-cloud-api

# 2. Open interactive Swagger UI
# http://localhost:8000/docs
```

Upload a Polish invoice (PDF/PNG/JPG/TXT) and receive a structured audit report in seconds.

---

## 🏗️ Architecture

```
Client (PDF/PNG/JPG invoice)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│              FastAPI (Render.com Docker)            │
│                                                      │
│  1. Document Parser                                  │
│     PyMuPDF → text layer                            │
│     Tesseract OCR → fallback for scanned docs       │
│     Max file size: 5 MB (RAM guard)                 │
│                                                      │
│  2. Rule-Based Validator (vat_validator.py)          │
│     NIP checksum · VAT rates · MPP · KSeF · Math    │
│                                                      │
│  3. RAG Retrieval (Pinecone)                        │
│     fastembed BAAI/bge-small-en-v1.5 → cosine sim  │
│     Knowledge base: Polish VAT law 2018–2026        │
│                                                      │
│  4. AI Analysis (Groq — Llama 3.3 70B)             │
│     Semantic audit with legal context               │
│     Graceful 429 fallback → returns rule-based only │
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
| `GET` | `/health` | Liveness probe + service metadata |
| `GET` | `/info` | Architecture info |
| `POST` | `/audit/rule-only` | Fast rule-based audit (no LLM cost) |
| `POST` | `/audit/invoice` | Full audit: rule-based + RAG + Llama 3.3 70B |

**Example response:**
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
  "rag_context_used": true,
  "ai_analysis": {
    "vat_compliance": "VAT rate 23% is valid for 2026",
    "ksef_assessment": "KSeF number absent — legally required since 01.04.2026",
    "confidence": "MEDIUM",
    "ai_summary": "Invoice contains one critical error: missing KSeF number..."
  }
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Framework** | FastAPI (async) + Pydantic v2 |
| **LLM** | Groq API — Llama 3.3 70B Versatile |
| **Embeddings** | fastembed — BAAI/bge-small-en-v1.5 (local, no API cost) |
| **Vector DB** | Pinecone serverless (`vat-norms-pl` index) |
| **OCR** | PyMuPDF + Tesseract (pol+eng) |
| **Hosting** | Render.com (Docker container) |
| **Rate limit protection** | Graceful 429 fallback, 25s timeout, 5MB file guard |
| **Knowledge Base** | Polish VAT law 2018–2026 (KSeF, MPP, SLIM VAT 3) |

---

## 🔧 Local Setup

```bash
git clone https://github.com/BATTLEMETAL/synapsa-cloud-api
cd synapsa-cloud-api

pip install -r requirements.txt

cp .env.example .env
# Add: GROQ_API_KEY, PINECONE_API_KEY, PINECONE_INDEX_NAME

# Seed vector DB (run ONCE)
python scripts/seed_pinecone.py

# Run locally
python api.py
# Open: http://localhost:8000/docs
```

---

## 🏠 Origin

Cloud migration of [Synapsa](https://github.com/BATTLEMETAL/Synapsa-Local-LLM-Agent) — a local multi-agent AI system for document auditing with strict offline/GDPR requirements.

The original system runs 100% offline on consumer hardware (RTX 3060 12GB):
- Local LLM: Qwen 2.5 7B (NF4 quantization via BitsAndBytes)
- Local vector DB: ChromaDB + sentence-transformers
- Custom Triton patches for Windows GPU compatibility

This version replaces the GPU stack with cloud APIs (Groq + Pinecone) while keeping the core domain logic unchanged.

---

*Built by Michał Zalewski | [github.com/BATTLEMETAL](https://github.com/BATTLEMETAL)*
