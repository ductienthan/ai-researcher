"""Smoke test — confirms the FastAPI app boots and /health responds.

Expand per-phase: test_discover.py (dedup on re-run), test_extract.py
(equation round-trip on fixture papers), test_ledger.py (cost calc matches
hand-computed examples from design doc §6.3), etc.
"""

from fastapi.testclient import TestClient

from arxiv_digest.api import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
