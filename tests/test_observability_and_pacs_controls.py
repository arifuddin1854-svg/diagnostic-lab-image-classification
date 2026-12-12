"""Integration Tests for Kubernetes Probes, Prometheus Metrics & PACS Windowing (Day 31)

Verifies:
1. GET /health/live returns HTTP 200 alive probe.
2. GET /health/ready returns HTTP 200 when model/gradcam are initialized and HTTP 503 when uninitialized.
3. GET /metrics/prometheus returns OpenMetrics text/plain exposition with key clinical counters/gauges.
4. Frontend index.html, style.css, and script.js include PACS Brightness/Contrast/Invert Window/Level controls.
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


def test_liveness_and_readiness_probes(client):
    """Verify /health/live and /health/ready endpoints including 503 uninitialized state."""
    r_live = client.get("/health/live")
    assert r_live.status_code == 200
    assert r_live.json()["status"] == "alive"

    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"
    assert r_ready.json()["model_loaded"] is True

    # Simulate uninitialized model -> 503 Service Unavailable
    with patch.dict(backend_main.app_state, {"model": None}):
        r_not_ready = client.get("/health/ready")
        assert r_not_ready.status_code == 503


def test_prometheus_metrics_exposition_format(client):
    """Verify GET /metrics/prometheus emits valid Prometheus text metrics."""
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_normal.jpeg").read_bytes()
    client.post("/predict", files={"file": ("prom_norm.jpeg", sample_bytes, "image/jpeg")})

    r_prom = client.get("/metrics/prometheus")
    assert r_prom.status_code == 200
    assert r_prom.headers["content-type"].startswith("text/plain")

    body = r_prom.text
    assert "axlero_model_ready 1" in body
    assert "axlero_inferences_total" in body
    assert 'axlero_predictions_by_class_total{prediction="PNEUMONIA"}' in body
    assert 'axlero_predictions_by_class_total{prediction="NORMAL"}' in body
    assert "axlero_avg_latency_ms" in body
    assert "axlero_clinician_concordance_pct" in body


def test_frontend_pacs_windowing_controls():
    """Verify frontend HTML, CSS, and JS wire PACS brightness, contrast, and inversion filters."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (base_dir / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="pacsWindowBar"' in html
    assert 'id="pacsBrightnessSlider"' in html
    assert 'id="pacsContrastSlider"' in html
    assert 'id="btnInvertRadiograph"' in html
    assert 'id="btnResetPacsWindow"' in html

    assert ".pacs-window-bar" in css
    assert ".btn-toggle-active" in css

    assert "applyPacsWindowFilters" in js
    assert "pacsBrightnessSlider" in js
    assert "pacsContrastSlider" in js
