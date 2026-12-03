"""Unit & Integration Tests for Radiographic IQA, Telemetry & Grad-CAM Options (Day 23)

Verifies:
1. assess_radiograph_quality() detects OPTIMAL, LOW_RESOLUTION, LOW_CONTRAST,
   UNDEREXPOSED, OVEREXPOSED, and EXTREME_ASPECT_RATIO images cleanly.
2. /predict and /gradcam expose accurate quality_assessment objects.
3. GET /metrics increments counters, urgent rate, suboptimal counts, and avg latency.
4. POST /gradcam and POST /gradcam/image support explicit alpha and target_class overrides,
   and reject invalid target_class strings with HTTP 400.
5. Frontend HTML/JS contain qualityBadge integration hooks.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.preprocessing import assess_radiograph_quality

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def _img_to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_assess_radiograph_quality_optimal():
    """Verify genuine test chest X-ray passes quality checks as OPTIMAL."""
    sample_path = base_dir / "frontend" / "sample_images" / "sample_normal.jpeg"
    img = Image.open(sample_path).convert("RGB")
    qa = assess_radiograph_quality(img)

    assert qa["quality_status"] == "OPTIMAL"
    assert qa["warnings"] == []
    assert qa["resolution"][0] >= 150 and qa["resolution"][1] >= 150
    assert qa["std_contrast"] >= 18.0


def test_assess_radiograph_quality_suboptimal_conditions():
    """Verify low-res, flat-contrast, dark, overexposed, and skewed images flag warnings."""
    # Low resolution + flat contrast
    low_res_flat = Image.new("RGB", (64, 64), color=(128, 128, 128))
    qa_flat = assess_radiograph_quality(low_res_flat)
    assert qa_flat["quality_status"] == "SUBOPTIMAL"
    assert "LOW_RESOLUTION" in qa_flat["warnings"]
    assert "LOW_CONTRAST" in qa_flat["warnings"]

    # Dark underexposed with extreme aspect ratio
    dark_skewed = Image.new("RGB", (600, 180), color=(5, 5, 5))
    qa_dark = assess_radiograph_quality(dark_skewed)
    assert "UNDEREXPOSED" in qa_dark["warnings"]
    assert "EXTREME_ASPECT_RATIO" in qa_dark["warnings"]

    # Bright overexposed
    bright_img = Image.new("RGB", (300, 300), color=(250, 250, 250))
    qa_bright = assess_radiograph_quality(bright_img)
    assert "OVEREXPOSED" in qa_bright["warnings"]


def test_metrics_endpoint_tracks_inferences_and_iqa(client):
    """Verify GET /metrics tracks predictions, suboptimal counts, and latencies."""
    before = client.get("/metrics").json()

    # Send an optimal image
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_normal.jpeg").read_bytes()
    r_opt = client.post("/predict", files={"file": ("optimal.jpeg", sample_bytes, "image/jpeg")})
    assert r_opt.status_code == 200
    assert r_opt.json()["quality_assessment"]["quality_status"] == "OPTIMAL"

    # Send a suboptimal low-res flat image (still >=32x32 so accepted by validation)
    flat_bytes = _img_to_jpeg_bytes(Image.new("RGB", (64, 64), color=(120, 120, 120)))
    r_sub = client.post("/predict", files={"file": ("flat.jpeg", flat_bytes, "image/jpeg")})
    assert r_sub.status_code == 200
    assert r_sub.json()["quality_assessment"]["quality_status"] == "SUBOPTIMAL"
    assert "LOW_RESOLUTION" in r_sub.json()["quality_assessment"]["warnings"]

    after = client.get("/metrics").json()
    assert after["total_inferences"] >= before["total_inferences"] + 2
    assert after["single_predictions"] >= before["single_predictions"] + 2
    assert after["suboptimal_quality_count"] >= before["suboptimal_quality_count"] + 1
    assert after["avg_latency_ms"] > 0.0


def test_gradcam_custom_alpha_and_target_class_override(client):
    """Verify /gradcam and /gradcam/image support explicit alpha and target_class parameters."""
    sample_bytes = (base_dir / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg").read_bytes()

    res_normal_override = client.post(
        "/gradcam?alpha=0.70&target_class=normal",
        files={"file": ("xray.jpeg", sample_bytes, "image/jpeg")},
    )
    assert res_normal_override.status_code == 200
    data = res_normal_override.json()
    assert data["target_class_explained"] == "NORMAL"
    assert data["blend_alpha"] == 0.70
    assert "quality_assessment" in data

    # Test PNG streaming endpoint with query params
    res_stream = client.post(
        "/gradcam/image?alpha=0.35&target_class=PNEUMONIA",
        files={"file": ("xray.jpeg", sample_bytes, "image/jpeg")},
    )
    assert res_stream.status_code == 200
    assert res_stream.headers["content-type"] == "image/png"

    # Invalid target_class returns 400
    res_bad = client.post(
        "/gradcam?target_class=COVID19",
        files={"file": ("xray.jpeg", sample_bytes, "image/jpeg")},
    )
    assert res_bad.status_code == 400


def test_frontend_includes_quality_badge():
    """Verify frontend dashboard HTML and JS wire up the IQA badge."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="qualityBadge"' in html
    assert "qualityBadge" in js
    assert "quality_assessment" in js
