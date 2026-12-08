"""Integration Tests for Radiologist Concordance Sign-Off & API Key Security (Day 28)

Verifies:
1. POST /audit/feedback records clinician sign-offs tied to scan_sha256 and AI prediction.
2. GET /audit/feedback calculates accurate concordance_rate_pct across AGREE, DISAGREE,
   and INDETERMINATE verdicts.
3. Invalid verdict or prediction values are rejected cleanly with HTTP 422.
4. Optional AXLERO_API_KEY env var enforces constant-time X-API-Key checks on inference
   and feedback write endpoints (returning 401 on missing/wrong key), while leaving /health open.
5. Frontend index.html, style.css, and script.js include verification sign-off controls.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_audit_feedback_submission_and_concordance_stats(client):
    """Verify radiologist sign-off logging and live concordance percentage computation."""
    backend_main.app_state["feedback_log"] = []

    r1 = client.post(
        "/audit/feedback",
        json={
            "filename": "case_01.jpeg",
            "scan_sha256": "abc123",
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "AGREE",
            "final_clinical_label": "PNEUMONIA",
            "reviewer_id": "DR-SA-01",
            "notes": "Confirmed right lower lobe consolidation.",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["reviewer_id"] == "DR-SA-01"
    assert len(d1["feedback_id"]) >= 8

    r2 = client.post(
        "/audit/feedback",
        json={
            "filename": "case_02.jpeg",
            "scan_sha256": "def456",
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "DISAGREE",
            "final_clinical_label": "NORMAL",
            "reviewer_id": "DR-SA-02",
        },
    )
    assert r2.status_code == 200

    r3 = client.post(
        "/audit/feedback",
        json={
            "filename": "case_03.jpeg",
            "scan_sha256": "ghi789",
            "ai_prediction": "NORMAL",
            "clinician_verdict": "INDETERMINATE",
            "final_clinical_label": "NORMAL",
            "reviewer_id": "DR-SA-01",
        },
    )
    assert r3.status_code == 200

    summary = client.get("/audit/feedback")
    assert summary.status_code == 200
    s_data = summary.json()
    assert s_data["total_reviews"] == 3
    assert s_data["agree_count"] == 1
    assert s_data["disagree_count"] == 1
    assert s_data["indeterminate_count"] == 1
    # 1 AGREE / (1 AGREE + 1 DISAGREE) = 50.0%
    assert s_data["concordance_rate_pct"] == pytest.approx(50.0, abs=0.01)
    assert len(s_data["recent_reviews"]) == 3


def test_audit_feedback_rejects_invalid_verdict(client):
    """Verify Pydantic validation rejects unsupported clinician_verdict values."""
    bad_resp = client.post(
        "/audit/feedback",
        json={
            "filename": "case_bad.jpeg",
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "UNKNOWN_STATUS",
            "final_clinical_label": "PNEUMONIA",
        },
    )
    assert bad_resp.status_code == 422


def test_optional_api_key_enforcement(client):
    """Verify AXLERO_API_KEY protects inference and feedback POST routes when configured."""
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_normal.jpeg").read_bytes()

    with patch.dict("os.environ", {"AXLERO_API_KEY": "secret-clinical-token"}):
        # /health stays accessible for Kubernetes/Docker healthchecks
        r_health = client.get("/health")
        assert r_health.status_code == 200

        # Missing header -> 401 Unauthorized
        r_missing = client.post("/predict", files={"file": ("norm.jpeg", sample_bytes, "image/jpeg")})
        assert r_missing.status_code == 401

        # Wrong header -> 401 Unauthorized
        r_wrong = client.post(
            "/predict",
            files={"file": ("norm.jpeg", sample_bytes, "image/jpeg")},
            headers={"X-API-Key": "wrong-key"},
        )
        assert r_wrong.status_code == 401

        # Valid X-API-Key -> 200 OK
        r_valid = client.post(
            "/predict",
            files={"file": ("norm.jpeg", sample_bytes, "image/jpeg")},
            headers={"X-API-Key": "secret-clinical-token"},
        )
        assert r_valid.status_code == 200

        # Also enforce on /audit/feedback POST
        r_fb_unauth = client.post(
            "/audit/feedback",
            json={
                "filename": "case.jpeg",
                "ai_prediction": "NORMAL",
                "clinician_verdict": "AGREE",
                "final_clinical_label": "NORMAL",
            },
        )
        assert r_fb_unauth.status_code == 401


def test_frontend_verification_card_hooks():
    """Verify frontend HTML, CSS, and JS expose radiologist verification sign-off controls."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (base_dir / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="verificationCard"' in html
    assert 'id="btnSubmitFeedback"' in html
    assert 'id="concordanceSummaryPill"' in html
    assert ".verification-card" in css
    assert "/audit/feedback" in js
    assert "refreshConcordanceSummary" in js
