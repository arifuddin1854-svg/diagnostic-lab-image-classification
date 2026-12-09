"""Integration Tests for Durable Audit Export & Authenticated Frontend Client (Day 29)

Verifies:
1. GET /audit/feedback/export streams valid RFC 4180 CSV with Content-Disposition attachment header.
2. AXLERO_FEEDBACK_LOG_PATH persists submitted feedback entries as JSONL and reloads them on startup.
3. Optional AXLERO_API_KEY protects /audit/feedback/export with HTTP 401 vs 200.
4. Frontend index.html, style.css, and script.js include session X-API-Key client headers
   and Sign-Off CSV export wiring.
"""

import csv
import io
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_audit_feedback_csv_export_and_auth(client):
    """Verify /audit/feedback/export CSV schema, escaping, and API key enforcement."""
    backend_main.app_state["feedback_log"] = []

    client.post(
        "/audit/feedback",
        json={
            "filename": "ward_case_01.jpeg",
            "scan_sha256": "deadbeef1234",
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "AGREE",
            "final_clinical_label": "PNEUMONIA",
            "reviewer_id": "DR-SA-09",
            "notes": "Confirmed right lung opacity, focal.",
        },
    )

    r_csv = client.get("/audit/feedback/export")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert "axlero_clinician_signoff_audit.csv" in r_csv.headers["content-disposition"]

    rows = list(csv.DictReader(io.StringIO(r_csv.text)))
    assert len(rows) == 1
    assert rows[0]["filename"] == "ward_case_01.jpeg"
    assert rows[0]["scan_sha256"] == "deadbeef1234"
    assert rows[0]["clinician_verdict"] == "AGREE"
    assert rows[0]["reviewer_id"] == "DR-SA-09"
    assert "focal" in rows[0]["notes"]

    # When AXLERO_API_KEY is active, export requires valid X-API-Key
    with patch.dict("os.environ", {"AXLERO_API_KEY": "lab-audit-token"}):
        r_unauth = client.get("/audit/feedback/export")
        assert r_unauth.status_code == 401

        r_auth = client.get("/audit/feedback/export", headers={"X-API-Key": "lab-audit-token"})
        assert r_auth.status_code == 200


def test_durable_jsonl_feedback_persistence_and_reload(client):
    """Verify AXLERO_FEEDBACK_LOG_PATH appends JSONL and reloads entries cleanly."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        jsonl_path = Path(tmp_dir) / "signoffs.jsonl"
        backend_main.app_state["feedback_log"] = []

        with patch.dict("os.environ", {"AXLERO_FEEDBACK_LOG_PATH": str(jsonl_path)}):
            r_post = client.post(
                "/audit/feedback",
                json={
                    "filename": "persist_case.jpeg",
                    "scan_sha256": "cafebabe5678",
                    "ai_prediction": "NORMAL",
                    "clinician_verdict": "AGREE",
                    "final_clinical_label": "NORMAL",
                    "reviewer_id": "DR-PERSIST",
                    "notes": "Clear parenchyma.",
                },
            )
            assert r_post.status_code == 200
            assert jsonl_path.exists()

            # Simulate restart by clearing in-memory log and calling load_persisted_feedback_log()
            backend_main.app_state["feedback_log"] = []
            reloaded_count = backend_main.load_persisted_feedback_log()
            assert reloaded_count == 1
            assert len(backend_main.app_state["feedback_log"]) == 1
            assert backend_main.app_state["feedback_log"][0]["filename"] == "persist_case.jpeg"


def test_frontend_client_api_key_and_signoff_csv_hooks():
    """Verify frontend HTML/CSS/JS expose session X-API-Key controls and CSV export."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (base_dir / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="apiKeyInput"' in html
    assert 'id="btnSaveApiKey"' in html
    assert 'id="btnExportFeedbackCsv"' in html

    assert ".api-key-row" in css
    assert ".verification-header-actions" in css

    assert "getApiHeaders" in js
    assert "X-API-Key" in js
    assert "/audit/feedback/export" in js
    assert "axlero_api_key" in js
