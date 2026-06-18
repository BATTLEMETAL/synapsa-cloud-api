"""Quick integration test for both API endpoints."""
import json
import urllib.request

BASE = "http://localhost:8000"

# ── /health ──────────────────────────────────────────────────────────────────
print("=== /health ===")
resp = urllib.request.urlopen(f"{BASE}/health")
h = json.loads(resp.read())
for k, v in h.items():
    print(f"  {k}: {v}")

# ── /audit/rule-only ─────────────────────────────────────────────────────────
print("\n=== POST /audit/rule-only ===")

boundary = "boundary123"
with open("test_invoice.txt", "rb") as f:
    file_data = f.read()

part_header = (
    "--boundary123\r\n"
    'Content-Disposition: form-data; name="file"; filename="test_invoice.txt"\r\n'
    "Content-Type: text/plain\r\n\r\n"
).encode("utf-8")
part_footer = b"\r\n--boundary123--\r\n"
body = part_header + file_data + part_footer

req = urllib.request.Request(
    f"{BASE}/audit/rule-only?ksef_required=true",
    data=body,
    headers={"Content-Type": "multipart/form-data; boundary=boundary123"},
    method="POST",
)
resp = urllib.request.urlopen(req)
r = json.loads(resp.read())

print(f"  audit_id : {r['audit_id']}")
print(f"  status   : {r['status']}")
print(f"  year     : {r['invoice_year']}")
print(f"  NIPs     : {r['detected_nips']}")
print(f"  amount   : {r['invoice_amount']} PLN")
print(f"  errors   : {r['formal_errors']}")
print(f"  warnings : {r['warnings']}")
print(f"  items    : {len(r['line_items'])} line items found")
print(f"  summary  : {r['summary']}")

# ── /audit/invoice (full AI) ─────────────────────────────────────────────────
print("\n=== POST /audit/invoice (full AI + RAG) ===")

part_header2 = (
    "--boundary123\r\n"
    'Content-Disposition: form-data; name="file"; filename="test_invoice.txt"\r\n'
    "Content-Type: text/plain\r\n\r\n"
).encode("utf-8")
body2 = part_header2 + file_data + part_footer

req2 = urllib.request.Request(
    f"{BASE}/audit/invoice?ksef_required=true",
    data=body2,
    headers={"Content-Type": "multipart/form-data; boundary=boundary123"},
    method="POST",
)
resp2 = urllib.request.urlopen(req2)
r2 = json.loads(resp2.read())

print(f"  status          : {r2['status']}")
print(f"  rag_context_used: {r2['rag_context_used']}")
ai = r2.get("ai_analysis", {})
print(f"  ai confidence   : {ai.get('confidence')}")
print(f"  ai summary      : {ai.get('ai_summary', '')[:120]}")
print(f"  ai issues       : {ai.get('additional_issues', [])}")
print(f"  ai recommends   : {ai.get('ai_recommendations', [])[:2]}")

print("\n[ALL TESTS PASSED]")
