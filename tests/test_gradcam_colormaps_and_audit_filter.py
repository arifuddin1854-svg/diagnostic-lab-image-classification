"""Unit & Integration Tests for Grad-CAM Colormap Palettes & Case Audit Lookup (Day 35)

Verifies:
1. resolve_gradcam_colormap() and colorize_heatmap_rgb() support jet, viridis, inferno,
   and turbo palettes cleanly, rejecting unknown colormaps with ValueError.
2. POST /gradcam, /gradcam/image, and /report/clinical accept ?colormap=..., emit valid
   colorized outputs, and reject unsupported colormaps with HTTP 400.
3. GET /audit/feedback?scan_sha256=... filters sign-off history and concordance by scan digest.
4. Frontend index.html and script.js wire #gradcamColormapSelect and colormap params.
"""

from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.gradcam import colorize_heatmap_rgb, resolve_gradcam_colormap

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PNEU = BASE_DIR / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_gradcam_colormap_resolution_and_colorization():
    """Verify supported OpenCV colormaps resolve cleanly and render distinct RGB outputs."""
    heatmap = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)

    rendered = {}
    for cmap_name in ("jet", "viridis", "inferno", "turbo"):
        resolved_name, cmap_code = resolve_gradcam_colormap(f" {cmap_name.upper()} ")
        assert resolved_name == cmap_name
        rgb = colorize_heatmap_rgb(heatmap, colormap=cmap_code)
        assert rgb.shape == (64, 64, 3)
        assert rgb.dtype == np.uint8
        rendered[cmap_name] = rgb

    assert not np.array_equal(rendered["jet"], rendered["viridis"])
    assert not np.array_equal(rendered["viridis"], rendered["inferno"])

    with pytest.raises(ValueError, match="Unsupported colormap"):
        resolve_gradcam_colormap("plasma")


def test_api_gradcam_and_report_colormaps(client):
    """Verify /gradcam, /gradcam/image, and /report/clinical respect ?colormap= and validate input."""
    sample_bytes = SAMPLE_PNEU.read_bytes()

    g_resp = client.post(
        "/gradcam?colormap=viridis",
        files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")},
    )
    assert g_resp.status_code == 200
    assert g_resp.json()["colormap"] == "viridis"

    img_resp = client.post(
        "/gradcam/image?colormap=turbo",
        files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")},
    )
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"].startswith("image/png")

    rep_resp = client.post(
        "/report/clinical?colormap=inferno",
        files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")},
    )
    assert rep_resp.status_code == 200
    assert rep_resp.json()["explainability"]["colormap"] == "inferno"

    bad_resp = client.post(
        "/gradcam?colormap=unknown_palette",
        files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")},
    )
    assert bad_resp.status_code == 400


def test_audit_feedback_scan_sha256_filter(client):
    """Verify GET /audit/feedback?scan_sha256=... filters sign-offs cleanly to matching digest."""
    sha_a = "a" * 64
    sha_b = "b" * 64

    client.post(
        "/audit/feedback",
        json={
            "filename": "scan_a.jpeg",
            "scan_sha256": sha_a,
            "ai_prediction": "PNEUMONIA",
            "clinician_verdict": "AGREE",
            "final_clinical_label": "PNEUMONIA",
            "reviewer_id": "RAD-DAY35-A",
        },
    )
    client.post(
        "/audit/feedback",
        json={
            "filename": "scan_b.jpeg",
            "scan_sha256": sha_b,
            "ai_prediction": "NORMAL",
            "clinician_verdict": "DISAGREE",
            "final_clinical_label": "PNEUMONIA",
            "reviewer_id": "RAD-DAY35-B",
        },
    )

    filtered_a = client.get(f"/audit/feedback?scan_sha256={sha_a}")
    assert filtered_a.status_code == 200
    body_a = filtered_a.json()
    assert body_a["total_reviews"] >= 1
    assert all(item["scan_sha256"] == sha_a for item in body_a["recent_reviews"])
    assert body_a["concordance_rate_pct"] == pytest.approx(100.0, abs=1e-2)

    filtered_b = client.get(f"/audit/feedback?scan_sha256={sha_b}")
    assert filtered_b.status_code == 200
    body_b = filtered_b.json()
    assert body_b["total_reviews"] >= 1
    assert all(item["scan_sha256"] == sha_b for item in body_b["recent_reviews"])


def test_frontend_colormap_selector_hooks():
    """Verify frontend index.html and script.js include #gradcamColormapSelect and colormap params."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="gradcamColormapSelect"' in html
    assert 'value="viridis"' in html
    assert 'value="turbo"' in html
    assert "gradcamColormapSelect" in js
    assert '"colormap"' in js
