"""Unit & Integration Tests for Prior Audit Banner, Queue JSON Export & API Docs (Day 36)

Verifies:
1. GET /metadata exposes supported_colormaps and supported_formats under capabilities.
2. Frontend HTML, CSS, and JS wire up #priorScanAuditBanner, checkPriorScanAudit(),
   #btnExportQueueJson, exportQueueJson(), and dynamic #sbsHeatmapLabel text.
3. reports/backend_api_documentation.md is synchronized up to v1.6.0 (Kubernetes probes,
   Prometheus metrics, TTA, colormaps, HDR/TIFF formats, and scan_sha256 filtering).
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


def test_metadata_capabilities_list_colormaps_and_formats(client):
    """Verify /metadata advertises supported Grad-CAM colormaps and radiograph input formats."""
    resp = client.get("/metadata")
    assert resp.status_code == 200
    caps = resp.json()["capabilities"]
    assert caps["supported_colormaps"] == ["jet", "viridis", "inferno", "turbo"]
    assert "TIFF" in caps["supported_formats"]
    assert any("16-bit" in fmt for fmt in caps["supported_formats"])


def test_frontend_prior_audit_banner_and_queue_json_hooks():
    """Verify HTML, CSS, and JS implement prior audit lookup, queue JSON export, and dynamic labels."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (BASE_DIR / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="priorScanAuditBanner"' in html
    assert 'id="btnExportQueueJson"' in html
    assert 'id="sbsHeatmapLabel"' in html
    assert "Standalone Saliency" in html

    assert ".prior-audit-banner" in css

    assert "checkPriorScanAudit" in js
    assert "exportQueueJson" in js
    assert "priorScanAuditBanner" in js
    assert "btnExportQueueJson" in js
    assert "sbsHeatmapLabel" in js
    assert "scan_sha256=" in js


def test_backend_api_documentation_v16_synced():
    """Verify API specification reflects v1.6.0 endpoints and Day 31-36 query contracts."""
    doc = (BASE_DIR / "reports" / "backend_api_documentation.md").read_text(encoding="utf-8")
    for token in (
        "v1.6.0",
        "/health/live",
        "/health/ready",
        "/metrics/prometheus",
        "?tta=",
        "?colormap=",
        "scan_sha256",
        "TIFF",
    ):
        assert token in doc
