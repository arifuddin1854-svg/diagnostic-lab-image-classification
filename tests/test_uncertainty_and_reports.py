"""Unit & Integration Tests for Borderline Uncertainty, Dynamic Threshold & Case Audit (Day 25)

Verifies:
1. compute_uncertainty_advisory() flags probabilities within +/-0.08 of threshold.
2. POST /predict and POST /predict/batch support configurable ?threshold=... query parameter
   and reject invalid values (<0.05 or >0.95) with HTTP 422.
3. POST /report/clinical generates a downloadable clinical JSON audit report containing
   IQA diagnostics, model provenance, calibrated threshold, borderline advisory, and Grad-CAM.
4. Frontend UI includes borderlineBanner and btnDownloadCaseJson hooks.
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


def test_compute_uncertainty_advisory_bands():
    """Verify borderline margin detection inside and outside [threshold - 0.08, threshold + 0.08]."""
    is_b, dist, msg = backend_main.compute_uncertainty_advisory(0.54, threshold=0.57)
    assert is_b is True
    assert dist == pytest.approx(0.03, abs=1e-4)
    assert "BORDERLINE" in msg

    is_b_high, dist_high, msg_high = backend_main.compute_uncertainty_advisory(0.95, threshold=0.57)
    assert is_b_high is False
    assert dist_high == pytest.approx(0.38, abs=1e-4)
    assert "High-confidence" in msg_high


def test_predict_custom_threshold_parameter(client):
    """Verify custom ?threshold= query parameter alters prediction and rejects out-of-range cutoffs."""
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg").read_bytes()

    res_low = client.post(
        "/predict?threshold=0.05",
        files={"file": ("sample.jpeg", sample_bytes, "image/jpeg")},
    )
    assert res_low.status_code == 200
    assert res_low.json()["calibrated_threshold"] == 0.05
    assert "borderline_flag" in res_low.json()

    # Force a borderline scenario via mocked classifier probabilities near threshold=0.60
    with patch.object(
        backend_main,
        "classify_pil_image",
        return_value={
            "input_tensor": None,
            "prediction": "NORMAL",
            "pred_idx": 0,
            "confidence": 0.43,
            "prob_normal": 0.43,
            "prob_pneu": 0.57,
            "risk_tier": "STANDARD TRIAGE",
        },
    ):
        res_border = client.post(
            "/predict?threshold=0.60",
            files={"file": ("sample.jpeg", sample_bytes, "image/jpeg")},
        )
    assert res_border.status_code == 200
    b_data = res_border.json()
    assert b_data["borderline_flag"] is True
    assert b_data["distance_from_threshold"] == pytest.approx(0.03, abs=1e-4)

    # Out-of-bounds threshold triggers FastAPI validation error (422)
    res_invalid = client.post(
        "/predict?threshold=1.5",
        files={"file": ("sample.jpeg", sample_bytes, "image/jpeg")},
    )
    assert res_invalid.status_code == 422


def test_export_clinical_audit_report_endpoint(client):
    """Verify POST /report/clinical emits complete JSON audit with attachment header."""
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_normal.jpeg").read_bytes()

    resp = client.post(
        "/report/clinical",
        files={"file": ("patient_scan_01.jpeg", sample_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    assert "attachment;" in resp.headers.get("content-disposition", "")
    assert "clinical_audit_patient_scan_01.json" in resp.headers.get("content-disposition", "")

    payload = resp.json()
    assert payload["patient_scan"]["filename"] == "patient_scan_01.jpeg"
    assert "quality_assessment" in payload["patient_scan"]
    assert payload["model_provenance"]["architecture"] == "DenseNet-121"
    assert "triage_decision" in payload
    assert "borderline_flag" in payload["triage_decision"]
    assert payload["explainability"]["heatmap_base64"].startswith("data:image/png;base64,")
    assert payload["explainability"]["overlay_base64"].startswith("data:image/png;base64,")


def test_frontend_borderline_and_audit_export_hooks():
    """Verify frontend index.html and script.js include borderlineBanner and audit download."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="borderlineBanner"' in html
    assert 'id="btnDownloadCaseJson"' in html
    assert "borderlineBanner" in js
    assert "btnDownloadCaseJson" in js
    assert "borderline_flag" in js
