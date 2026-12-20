"""Unit & Integration Tests for 10-Stage System Verifier, PACS R/Z Hotkeys & Print CSS (Day 37)

Verifies:
1. src/system_test.py includes Stage 10/10 verification checks across K8s probes,
   Prometheus metrics, 2-view TTA, Viridis Grad-CAM, 16-bit HDR PNGs, and SHA-256 audit filtering.
2. All Stage 10 REST probes execute cleanly end-to-end against backend.main.app.
3. Frontend HTML, CSS, and JS expose PACS hotkeys ('z' zoom, 'r' re-run), #pacsHotkeysHint,
   and clean print suppression of interactive PACS/verification control bars.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PNEU = BASE_DIR / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_system_verifier_stage10_definitions():
    """Verify src/system_test.py implements all 10 stages including Days 31-37 checks."""
    src_text = (BASE_DIR / "src" / "system_test.py").read_text(encoding="utf-8")
    for token in (
        "[Stage 10/10]",
        "advanced_clinical_capabilities",
        "k8s_probes_operational",
        "prometheus_exposition_operational",
        "tta_pipeline_operational",
        "colormap_viridis_operational",
        "hdr_16bit_supported",
        "scan_audit_filter_operational",
    ):
        assert token in src_text


def test_stage10_advanced_capabilities_end_to_end(client):
    """Exercise all Stage 10 probes directly via FastAPI TestClient."""
    img_bytes = SAMPLE_PNEU.read_bytes()

    assert client.get("/health/live").json()["status"] == "alive"
    assert client.get("/health/ready").json()["status"] == "ready"

    prom_text = client.get("/metrics/prometheus").text
    assert "axlero_p95_latency_ms" in prom_text
    assert "axlero_tta_inferences_total" in prom_text

    r_tta = client.post("/predict?tta=true", files={"file": ("s10.jpeg", img_bytes, "image/jpeg")})
    assert r_tta.status_code == 200
    tta_json = r_tta.json()
    assert tta_json["tta_applied"] is True

    r_cmap = client.post("/gradcam?colormap=viridis", files={"file": ("s10.jpeg", img_bytes, "image/jpeg")})
    assert r_cmap.status_code == 200
    assert r_cmap.json()["colormap"] == "viridis"

    hdr_arr = np.linspace(0, 65535, 256 * 256, dtype=np.uint16).reshape(256, 256)
    hdr_buf = io.BytesIO()
    Image.fromarray(hdr_arr, mode="I;16").save(hdr_buf, format="PNG")
    r_hdr = client.post("/predict", files={"file": ("hdr.png", hdr_buf.getvalue(), "image/png")})
    assert r_hdr.status_code == 200
    assert r_hdr.json()["quality_assessment"]["quality_status"] == "OPTIMAL"

    r_audit = client.get(f"/audit/feedback?scan_sha256={tta_json['scan_sha256']}")
    assert r_audit.status_code == 200
    assert isinstance(r_audit.json()["total_reviews"], int)


def test_frontend_rz_hotkeys_and_print_stylesheet():
    """Verify HTML/CSS/JS expose PACS 'z' zoom, 'r' re-run hotkeys, legend, and clean print styles."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (BASE_DIR / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="pacsHotkeysHint"' in html
    assert ".pacs-hotkeys-hint" in css
    assert ".pacs-window-bar" in css and "@media print" in css
    assert ".threshold-control-card" in css

    assert 'key === "z"' in js
    assert 'key === "r"' in js
    assert "runDualAnalysis();" in js
