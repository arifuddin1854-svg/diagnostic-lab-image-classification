"""Unit & Integration Tests for Quantitative Saliency Analytics & Request Tracing (Day 27)

Verifies:
1. compute_saliency_metrics() accurately measures hotspot coverage, peak normalized coordinates,
   anatomical laterality (RIGHT_LUNG_DOMINANT, LEFT_LUNG_DOMINANT, BILATERAL), vertical zone
   (UPPER_ZONE, MID_ZONE, LOWER_ZONE), focus pattern, and minimal-activation fallback.
2. POST /gradcam and POST /report/clinical include saliency_metrics matching SaliencyMetrics schema.
3. HTTP responses include X-Request-ID and X-Process-Time-Ms audit trace headers (propagating
   caller-supplied X-Request-ID when present).
4. Frontend index.html, style.css, and script.js expose saliencyMetricsBar elements.
"""

from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.gradcam import compute_saliency_metrics

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_compute_saliency_metrics_anatomical_orientation():
    """Verify right-lung vs left-lung laterality, vertical zones, and focal vs diffuse patterns."""
    # Image-left lower region corresponds to patient's anatomical RIGHT LOWER lobe
    hmap_right_lower = np.zeros((100, 100), dtype=np.float32)
    hmap_right_lower[75:90, 15:30] = 0.90  # Focal coverage = (15*15)/10000 = 2.25%
    m_rl = compute_saliency_metrics(hmap_right_lower)
    assert m_rl["laterality"] == "RIGHT_LUNG_DOMINANT"
    assert m_rl["vertical_zone"] == "LOWER_ZONE"
    assert m_rl["focus_pattern"] == "FOCAL"
    assert m_rl["hotspot_coverage_pct"] == pytest.approx(2.25, abs=0.05)
    assert m_rl["right_lung_share_pct"] > 90.0

    # Image-right upper region corresponds to patient's anatomical LEFT UPPER lobe
    hmap_left_upper = np.zeros((100, 100), dtype=np.float32)
    hmap_left_upper[5:25, 65:95] = 0.85
    m_lu = compute_saliency_metrics(hmap_left_upper)
    assert m_lu["laterality"] == "LEFT_LUNG_DOMINANT"
    assert m_lu["vertical_zone"] == "UPPER_ZONE"
    assert m_lu["left_lung_share_pct"] > 90.0

    # Bilateral mid-zone diffuse activation
    hmap_bilateral = np.full((100, 100), 0.70, dtype=np.float32)
    m_bi = compute_saliency_metrics(hmap_bilateral)
    assert m_bi["laterality"] == "BILATERAL"
    assert m_bi["vertical_zone"] == "MID_ZONE"
    assert m_bi["focus_pattern"] == "DIFFUSE"

    # Zero-activation fallback
    m_zero = compute_saliency_metrics(np.zeros((50, 50), dtype=np.float32))
    assert m_zero["laterality"] == "MINIMAL_ACTIVATION"
    assert m_zero["focus_pattern"] == "MINIMAL"


def test_gradcam_and_report_include_saliency_metrics(client):
    """Verify /gradcam and /report/clinical emit full saliency_metrics payloads."""
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg").read_bytes()

    r_cam = client.post("/gradcam", files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")})
    assert r_cam.status_code == 200
    sm = r_cam.json()["saliency_metrics"]
    assert 0.0 <= sm["hotspot_coverage_pct"] <= 100.0
    assert len(sm["peak_coords_norm"]) == 2
    assert sm["laterality"] in {
        "RIGHT_LUNG_DOMINANT",
        "LEFT_LUNG_DOMINANT",
        "BILATERAL",
        "MINIMAL_ACTIVATION",
    }
    assert sm["vertical_zone"] in {"UPPER_ZONE", "MID_ZONE", "LOWER_ZONE", "UNLOCALIZED"}

    r_rep = client.post("/report/clinical", files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")})
    assert r_rep.status_code == 200
    assert "saliency_metrics" in r_rep.json()["explainability"]


def test_clinical_trace_headers_middleware(client):
    """Verify X-Request-ID generation/propagation and X-Process-Time-Ms headers."""
    r_auto = client.get("/health")
    assert r_auto.status_code == 200
    assert "x-request-id" in r_auto.headers
    assert len(r_auto.headers["x-request-id"]) >= 8
    assert float(r_auto.headers["x-process-time-ms"]) >= 0.0

    custom_id = "axlero-ward-trace-20261207"
    r_prop = client.get("/health", headers={"X-Request-ID": custom_id})
    assert r_prop.status_code == 200
    assert r_prop.headers["x-request-id"] == custom_id


def test_frontend_saliency_metrics_bar_hooks():
    """Verify frontend dashboard HTML/CSS/JS expose quantitative saliency telemetry bar."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (base_dir / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="saliencyMetricsBar"' in html
    assert 'id="salLaterality"' in html
    assert 'id="salZone"' in html
    assert ".saliency-chip" in css
    assert "saliency_metrics" in js
    assert "saliencyMetricsBar" in js
