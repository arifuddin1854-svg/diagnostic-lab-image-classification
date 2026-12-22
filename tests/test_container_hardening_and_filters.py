"""Unit & Integration Tests for Container Hardening, Audit Verdict & Queue Filters (Day 40)

Verifies:
1. Dockerfile configures non-root user 'axlero', writable /app/audit_logs, and /health/ready probe.
2. docker-compose.yml mounts persistent audit_logs volume, configures AXLERO_FEEDBACK_LOG_PATH,
   passes optional AXLERO_API_KEY, and checks /health/ready.
3. GET /audit/feedback?verdict=... filters clinician sign-offs cleanly (including combined
   scan_sha256 + verdict filtering) and rejects invalid verdicts with HTTP 400.
4. Frontend index.html, style.css, and script.js wire .btn-queue-filter (All/Urgent/Standard).
"""

from pathlib import Path

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_docker_and_compose_hardening_configuration():
    """Verify non-root user, persistent audit logs, and /health/ready probes in container files."""
    df_text = (BASE_DIR / "Dockerfile").read_text(encoding="utf-8")
    compose_text = (BASE_DIR / "docker-compose.yml").read_text(encoding="utf-8")

    assert "USER axlero" in df_text
    assert "/app/audit_logs" in df_text
    assert "http://localhost:8000/health/ready" in df_text

    assert "AXLERO_FEEDBACK_LOG_PATH=/app/audit_logs/clinician_signoff_audit.jsonl" in compose_text
    assert "AXLERO_API_KEY=" in compose_text
    assert "./audit_logs:/app/audit_logs" in compose_text
    assert "http://localhost:8000/health/ready" in compose_text


def test_audit_feedback_verdict_filter_and_validation(client):
    """Verify GET /audit/feedback?verdict=... filters entries cleanly and validates input."""
    sha_target = "d40" * 21 + "x"
    client.post(
        "/audit/feedback",
        json={
            "filename": "day40_agree.jpeg",
            "scan_sha256": sha_target,
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "AGREE",
            "final_clinical_label": "PNEUMONIA",
            "reviewer_id": "RAD-40A",
        },
    )
    client.post(
        "/audit/feedback",
        json={
            "filename": "day40_disagree.jpeg",
            "scan_sha256": sha_target,
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "DISAGREE",
            "final_clinical_label": "NORMAL",
            "reviewer_id": "RAD-40B",
        },
    )

    resp_disagree = client.get(f"/audit/feedback?scan_sha256={sha_target}&verdict=disagree")
    assert resp_disagree.status_code == 200
    body = resp_disagree.json()
    assert body["total_reviews"] == 1
    assert body["disagree_count"] == 1
    assert body["agree_count"] == 0
    assert body["recent_reviews"][0]["clinician_verdict"] == "DISAGREE"

    resp_invalid = client.get("/audit/feedback?verdict=BOGUS")
    assert resp_invalid.status_code == 400


def test_frontend_triage_queue_filter_controls():
    """Verify HTML, CSS, and JS expose Urgent/Standard/All triage queue filter buttons."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (BASE_DIR / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="queueFilterAll"' in html
    assert 'id="queueFilterUrgent"' in html
    assert 'id="queueFilterNormal"' in html
    assert ".queue-filter-bar" in css
    assert ".btn-queue-filter" in css
    assert "queueFilterButtons" in js
    assert "state.queueFilter" in js
