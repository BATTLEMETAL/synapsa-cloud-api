# Synapsa Cloud API

[![CI](https://github.com/BATTLEMETAL/synapsa-cloud-api/actions/workflows/ci.yml/badge.svg)](https://github.com/BATTLEMETAL/synapsa-cloud-api/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Swagger_UI-46E3B7?logo=render&logoColor=white)](https://synapsa-cloud-api.onrender.com/docs)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)
[![Azure Ready](https://img.shields.io/badge/Azure-Container_Apps_%2B_OpenAI-0078D4?logo=microsoftazure&logoColor=white)](./infra/azure/DEPLOY_AZURE.md)

> **Enterprise-ready REST API** for Polish VAT invoice auditing using **LangGraph**, **PII Guardrails**, **RAG**, and **multi-provider LLMs** (Groq Llama 3.3 70B / Azure OpenAI).  
> Cloud-native migration from an offline GPU system (Qwen 2.5 + ChromaDB on RTX 3060).

---

## Live Demo & Deployment Profiles

### 1. Live Public Demo (Render.com Free Tier — Groq + Pinecone)
- **Interactive Swagger UI:** **[synapsa-cloud-api.onrender.com/docs](https://synapsa-cloud-api.onrender.com/docs)**
- **Health / Readiness:** **`/health`** | **`/ready`**
- *Note: Hosted on Render Free Tier — cold start after inactivity takes ~30–50s.*

### 2. Azure Enterprise Profile (`infra/azure/`)
Ready-to-deploy IaC (`main.bicep`, `containerapp.yaml`, `DEPLOY_AZURE.md`) targeting **EU regions (`westeurope` / `swedencentral`)** with:
- **Azure OpenAI** (`LLM_PROVIDER=azure_openai`) authenticated via **System-Assigned Managed Identity** (`DefaultAzureCredential`, zero hardcoded keys)
- **Azure Key Vault** secret hydration
- **Azure AI Search** hybrid text + vector retrieval (`VECTOR_STORE_PROVIDER=azure_ai_search`) with automatic deterministic `local_json` fallback
- **Pre-LLM PII Redaction** (`pii_guard.py`: masks IBAN/NRB, PESEL, emails, phone numbers, and neutralizes prompt injection before any external API call)

---

## Architecture (LangGraph StateGraph + Dual Cloud)

```mermaid
flowchart TD
    IN["Invoice Upload (PDF / Image / TXT)"] --> PARSE["parse_document (PyMuPDF -> Tesseract OCR)"]
    PARSE --> RULES["rule_validate (NIP, VAT, MPP, KSeF 30/32/35, Math)"]
    RULES --> PII["pii_redact (Mask IBAN/NRB, PESEL, Email, Phone + Injection Guard)"]
    PII --> RAG["rag_retrieve (Pinecone / Azure AI Search / local_json fallback)"]
    RAG --> LLM["llm_audit (Groq Llama 3.3 70B or Azure OpenAI)"]

    LLM -- "429 / Timeout / Provider Error" --> FB["deterministic_fallback (Schema-valid)"]
    LLM -- "JSON Response" --> VAL["validate_ai_output (AIAnalysisSchema Pydantic v2)"]

    VAL -- "Valid" --> FIN["finalize_report (requires_human_review flag + SQLite checkpoint)"]
    VAL -- "Invalid JSON & attempts < max" --> REP["repair_json (1x LLM JSON Repair)"]
    VAL -- "Exhausted" --> FB

    REP -- "OK" --> VAL
    REP -- "Error" --> FB
    FB --> FIN
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness probe + active provider/index metadata |
| `GET` | `/ready` | Readiness probe (SQLite checkpointer + LLM config status) |
| `GET` | `/info` | Architecture overview |
| `POST` | `/audit/rule-only` | Fast deterministic audit (no LLM call, zero cost) |
| `POST` | `/audit/invoice` | Full LangGraph audit (`rule + PII guard + RAG + LLM + repair/fallback`) |
| `GET` | `/audit/{audit_id}/trace` | Persisted LangGraph state trace for compliance/auditability |

*Authentication:* Leave `API_KEY` unset for public demo mode, or set `API_KEY` to enforce `X-API-Key` header authentication on `/audit/*`.

---

## Run Locally & Test

```bash
git clone https://github.com/BATTLEMETAL/synapsa-cloud-api
cd synapsa-cloud-api

pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env

# Run unit & integration tests + golden benchmark
pytest -v
python evals/eval_audit_pipeline.py

# Run server locally
python api.py
# Open: http://localhost:8000/docs
```

### Run Locally via Docker
```bash
docker build -t synapsa-cloud-api .
docker run -p 8000:8000 --env-file .env synapsa-cloud-api
```

---

## Origin

Cloud migration of [Synapsa](https://github.com/BATTLEMETAL/Synapsa-Local-LLM-Agent) — a local multi-agent AI system for document auditing with strict offline/GDPR requirements on RTX 3060 12GB.

*Built by Michał Zalewski | [github.com/BATTLEMETAL](https://github.com/BATTLEMETAL)*
