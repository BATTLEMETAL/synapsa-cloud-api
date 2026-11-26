"""FastAPI integration tests covering health, readiness, audit endpoints, auth, and security headers."""

import json

from fastapi.testclient import TestClient

from api import create_app
from config import Settings
from conftest import FakeLLMClient, SAMPLE_VALID_2026_INVOICE, valid_ai_payload


def test_health_ready_info_and_rule_only(tmp_path):
    cfg = Settings(
        llm_provider="groq",
        groq_api_key="gsk-test",
        vector_store_provider="local_json",
        checkpoint_db_path=str(tmp_path / "api_test.db"),
    )
    fake_llm = FakeLLMClient([json.dumps(valid_ai_payload())], provider_name="groq")
    app = create_app(settings=cfg, llm_client=fake_llm)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["version"] == "3.0.0"
        assert h_json["llm_provider"] == "groq"
        assert h_json["pii_redaction"] is True
        assert h.headers["X-Content-Type-Options"] == "nosniff"
        assert h.headers["X-Frame-Options"] == "DENY"
        assert "X-Request-ID" in h.headers

        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["status"] == "ready"
        assert r.json()["checks"]["checkpointer"] == "ok"

        info = client.get("/info")
        assert info.status_code == 200
        assert "LangGraph" in info.json()["architecture"]["orchestration"]

        rule_resp = client.post(
            "/audit/rule-only?ksef_required=true",
            files={"file": ("faktura.txt", SAMPLE_VALID_2026_INVOICE.encode("utf-8"), "text/plain")},
        )
        assert rule_resp.status_code == 200
        rule_data = rule_resp.json()
        assert rule_data["status"] == "OK"
        assert rule_resp.headers["Cache-Control"] == "no-store"


def test_full_invoice_audit_and_trace_endpoint(tmp_path):
    cfg = Settings(
        llm_provider="azure_openai",
        azure_openai_endpoint="https://demo.openai.azure.com/",
        azure_use_managed_identity=True,
        vector_store_provider="local_json",
        checkpoint_db_path=str(tmp_path / "trace_api.db"),
    )
    fake_llm = FakeLLMClient([json.dumps(valid_ai_payload())], provider_name="azure_openai")
    app = create_app(settings=cfg, llm_client=fake_llm)

    with TestClient(app) as client:
        resp = client.post(
            "/audit/invoice?ksef_required=true",
            files={"file": ("faktura.txt", SAMPLE_VALID_2026_INVOICE.encode("utf-8"), "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        audit_id = data["audit_id"]
        assert data["status"] == "OK"
        assert data["llm_provider"] == "azure_openai"
        assert data["rag_context_used"] is True
        assert data["pii_redacted"]["iban"] == 1

        trace_resp = client.get(f"/audit/{audit_id}/trace")
        assert trace_resp.status_code == 200
        trace = trace_resp.json()
        assert trace["audit_id"] == audit_id
        assert trace["workflow_trace"] == data["workflow_trace"]

        missing = client.get("/audit/non-existent-id/trace")
        assert missing.status_code == 404


def test_api_key_auth_and_upload_validation(tmp_path):
    cfg = Settings(
        llm_provider="groq",
        groq_api_key="gsk-test",
        vector_store_provider="local_json",
        checkpoint_db_path=str(tmp_path / "auth_api.db"),
        api_key="super-secret-bank-key",
        max_file_size_bytes=1024,
    )
    fake_llm = FakeLLMClient([json.dumps(valid_ai_payload())])
    app = create_app(settings=cfg, llm_client=fake_llm)

    with TestClient(app) as client:
        # Health stays accessible without API key for container probes
        assert client.get("/health").status_code == 200

        # Audit endpoints enforce X-API-Key
        unauth = client.post(
            "/audit/rule-only",
            files={"file": ("f.txt", SAMPLE_VALID_2026_INVOICE.encode("utf-8"), "text/plain")},
        )
        assert unauth.status_code == 401

        wrong = client.post(
            "/audit/rule-only",
            headers={"X-API-Key": "wrong"},
            files={"file": ("f.txt", SAMPLE_VALID_2026_INVOICE.encode("utf-8"), "text/plain")},
        )
        assert wrong.status_code == 401

        # Unsupported extension -> 400
        bad_ext = client.post(
            "/audit/invoice",
            headers={"X-API-Key": "super-secret-bank-key"},
            files={"file": ("virus.exe", b"mz", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        # Too large -> 413
        too_big = client.post(
            "/audit/invoice",
            headers={"X-API-Key": "super-secret-bank-key"},
            files={"file": ("big.txt", b"A" * 2048, "text/plain")},
        )
        assert too_big.status_code == 413

        # Empty text -> 400
        empty = client.post(
            "/audit/invoice",
            headers={"X-API-Key": "super-secret-bank-key"},
            files={"file": ("empty.txt", b"   ", "text/plain")},
        )
        assert empty.status_code == 400
