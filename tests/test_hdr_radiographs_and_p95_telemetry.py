"""Unit & Integration Tests for 16-Bit HDR / TIFF Radiographs & P95/TTA Telemetry (Day 34)

Verifies:
1. standardize_pil_to_rgb(), load_image(), preprocess_pil_image(), and assess_radiograph_quality()
   rescale 16-bit grayscale ('I;16') scans smoothly to [0, 255] without clipping.
2. src/cli_predict.py discovers and classifies .tiff radiographs cleanly.
3. FastAPI POST /predict accepts 16-bit PNG and TIFF uploads via ?tta=true.
4. GET /metrics and GET /metrics/prometheus report p95_latency_ms, tta_requests, and
   borderline_flagged counters accurately.
5. Frontend index.html and script.js support image/tiff and bind specP95Latency,
   specTtaRequests, and specBorderlineCases.
"""

import io
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.cli_predict import run_cli_triage
from src.preprocessing import (
    assess_radiograph_quality,
    load_image,
    preprocess_pil_image,
    standardize_pil_to_rgb,
)

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def _make_16bit_ramp_image(size=(256, 256), max_val=4095) -> Image.Image:
    """Create a synthetic 16-bit grayscale radiograph gradient in I;16 mode."""
    ramp = np.linspace(0, max_val, size[0] * size[1], dtype=np.uint16).reshape(size[1], size[0])
    return Image.fromarray(ramp, mode="I;16")


def test_16bit_hdr_normalization_and_iqa():
    """Verify 12-bit/16-bit I;16 images rescale cleanly to 8-bit RGB and pass balanced IQA."""
    hdr_img = _make_16bit_ramp_image(max_val=4095)
    rgb = standardize_pil_to_rgb(hdr_img)
    assert rgb.mode == "RGB"

    arr = np.asarray(rgb)
    assert arr.min() == 0
    assert arr.max() == 255

    iqa = assess_radiograph_quality(hdr_img)
    assert iqa["quality_status"] == "OPTIMAL"
    assert 120.0 <= iqa["mean_brightness"] <= 135.0
    assert iqa["std_contrast"] > 60.0

    tensor = preprocess_pil_image(hdr_img)
    assert tuple(tensor.shape) == (1, 3, 224, 224)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tiff_path = Path(tmp_dir) / "hdr_scan.tiff"
        hdr_img.save(tiff_path, format="TIFF")
        loaded = load_image(tiff_path)
        assert loaded.mode == "RGB"

        cli_summary = run_cli_triage(input_path=Path(tmp_dir), use_tta=False)
        assert cli_summary["processed_count"] == 1
        assert cli_summary["results"][0]["filename"] == "hdr_scan.tiff"
        assert cli_summary["results"][0]["quality_status"] == "OPTIMAL"


def test_api_16bit_png_tiff_and_extended_telemetry(client):
    """Verify /predict accepts 16-bit PNG & TIFF and updates /metrics & /metrics/prometheus."""
    hdr_img = _make_16bit_ramp_image(max_val=65535)

    png_buf = io.BytesIO()
    hdr_img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    tiff_buf = io.BytesIO()
    hdr_img.save(tiff_buf, format="TIFF")
    tiff_bytes = tiff_buf.getvalue()

    # Run 16-bit PNG with TTA enabled
    r_png = client.post(
        "/predict?tta=true",
        files={"file": ("scan_16bit.png", png_bytes, "image/png")},
    )
    assert r_png.status_code == 200
    assert r_png.json()["tta_applied"] is True
    assert r_png.json()["quality_assessment"]["quality_status"] == "OPTIMAL"

    # Run TIFF upload while forcing a borderline probability to test counter increment
    with patch.object(
        backend_main,
        "classify_pil_image",
        return_value={
            "input_tensor": None,
            "prediction": "PNEUMONIA",
            "pred_idx": 1,
            "confidence": 0.58,
            "prob_normal": 0.42,
            "prob_pneu": 0.58,
            "risk_tier": "HIGH RISK (URGENT REVIEW)",
            "borderline_flag": True,
            "distance_from_threshold": 0.01,
            "clinical_advisory": "Borderline test case",
            "tta_applied": True,
            "tta_pneumonia_spread": 0.02,
        },
    ):
        r_tiff = client.post(
            "/predict?tta=true",
            files={"file": ("scan_hdr.tiff", tiff_bytes, "image/tiff")},
        )
    assert r_tiff.status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["tta_requests"] >= 2
    assert m["borderline_flagged"] >= 1
    assert m["p95_latency_ms"] >= 0.0

    prom_resp = client.get("/metrics/prometheus")
    assert prom_resp.status_code == 200
    prom_text = prom_resp.text
    assert "axlero_tta_inferences_total" in prom_text
    assert "axlero_borderline_cases_total" in prom_text
    assert "axlero_p95_latency_ms" in prom_text


def test_frontend_hdr_tiff_and_extended_telemetry_hooks():
    """Verify frontend index.html and script.js include TIFF support and P95/TTA/borderline bindings."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert "image/tiff" in html
    assert 'id="specP95Latency"' in html
    assert 'id="specTtaRequests"' in html
    assert 'id="specBorderlineCases"' in html

    assert "image/tiff" in js
    assert "specP95Latency" in js
    assert "specTtaRequests" in js
    assert "specBorderlineCases" in js
