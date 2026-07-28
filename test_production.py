"""Test production live API on Railway."""
import json
import urllib.request

BASE = "https://synapsa-cloud-api-production.up.railway.app"

with open("test_invoice.txt", "rb") as f:
    file_data = f.read()

part_header = (
    "--boundary123\r\n"
    'Content-Disposition: form-data; name="file"; filename="test_invoice.txt"\r\n'
    "Content-Type: text/plain\r\n\r\n"
).encode("utf-8")
body = part_header + file_data + b"\r\n--boundary123--\r\n"

req = urllib.request.Request(
    BASE + "/audit/invoice?ksef_required=true",
    data=body,
    headers={"Content-Type": "multipart/form-data; boundary=boundary123"},
    method="POST",
)

print("Sending request to production...")
resp = urllib.request.urlopen(req, timeout=40)
r = json.loads(resp.read())

print("=== LIVE PRODUCTION AUDIT ===")
print(f"  status   : {r['status']}")
print(f"  year     : {r['invoice_year']}")
print(f"  NIPs     : {r['detected_nips']}")
print(f"  errors   : {r['formal_errors']}")
print(f"  RAG used : {r['rag_context_used']}")
ai = r.get("ai_analysis", {})
print(f"  AI conf  : {ai.get('confidence')}")
print(f"  AI       : {ai.get('ai_summary', '')[:120]}")
print()
print("PRODUCTION IS LIVE AND WORKING!")
