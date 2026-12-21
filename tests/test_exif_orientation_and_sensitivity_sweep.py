"""Unit & Integration Tests for EXIF Orientation Correction & Sensitivity Sweep (Day 38)

Verifies:
1. standardize_pil_to_rgb() automatically applies ImageOps.exif_transpose() so rotated
   JPEG/TIFF scans (e.g., EXIF Orientation=6) normalize upright before IQA/inference.
2. POST /predict/sensitivity evaluates a scan once (with optional ?tta=) and sweeps decisions
   across default or custom comma-separated thresholds, rejecting invalid ranges with HTTP 400.
3. Frontend HTML, CSS, and JS wire #btnThresholdSweep, #thresholdSweepResults, and TIFF batch accept.
"""

import io
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.preprocessing import standardize_pil_to_rgb

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PNEU = BASE_DIR / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_exif_orientation_auto_transposition():
    """Verify EXIF Orientation=6 (90 deg CW / 270 deg CCW) transposes non-square JPEG dimensions upright."""
    raw = Image.new("RGB", (120, 240), color=(90, 90, 90))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation tag: Rotate 90 CW -> 240x120 when transposed upright

    buf = io.BytesIO()
    raw.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)

    with Image.open(buf) as reopened:
        assert reopened.size == (120, 240)
        corrected = standardize_pil_to_rgb(reopened)
        assert corrected.size == (240, 120)
        assert corrected.mode == "RGB"


def test_predict_sensitivity_sweep_and_validation(client):
    """Verify single-pass /predict/sensitivity flips predictions accurately across cutoffs."""
    sample_bytes = SAMPLE_PNEU.read_bytes()

    with patch.object(
        backend_main,
        "classify_pil_image",
        return_value={
            "input_tensor": None,
            "prediction": "PNEUMONIA",
            "pred_idx": 1,
            "confidence": 0.62,
            "prob_normal": 0.38,
            "prob_pneu": 0.62,
            "risk_tier": "HIGH RISK (URGENT REVIEW)",
            "borderline_flag": True,
            "distance_from_threshold": 0.05,
            "clinical_advisory": "Mocked test advisory",
            "tta_applied": True,
            "tta_pneumonia_spread": 0.015,
        },
    ):
        resp = client.post(
            "/predict/sensitivity?thresholds=0.30,0.57,0.80&tta=true",
            files={"file": ("sweep.jpeg", sample_bytes, "image/jpeg")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tta_applied"] is True
    assert body["flip_threshold"] == pytest.approx(0.62, abs=1e-4)
    assert len(body["sweep"]) == 3

    by_cutoff = {pt["threshold"]: pt for pt in body["sweep"]}
    assert by_cutoff[0.30]["prediction"] == "PNEUMONIA"
    assert by_cutoff[0.30]["borderline_flag"] is False
    assert by_cutoff[0.57]["prediction"] == "PNEUMONIA"
    assert by_cutoff[0.57]["borderline_flag"] is True
    assert by_cutoff[0.80]["prediction"] == "NORMAL"

    bad_range = client.post(
        "/predict/sensitivity?thresholds=0.50,1.20",
        files={"file": ("sweep.jpeg", sample_bytes, "image/jpeg")},
    )
    assert bad_range.status_code == 400

    bad_syntax = client.post(
        "/predict/sensitivity?thresholds=abc",
        files={"file": ("sweep.jpeg", sample_bytes, "image/jpeg")},
    )
    assert bad_syntax.status_code == 400


def test_frontend_threshold_sweep_and_batch_tiff_hooks():
    """Verify UI HTML, CSS, and JS expose sensitivity sweep controls and TIFF batch support."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (BASE_DIR / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="btnThresholdSweep"' in html
    assert 'id="thresholdSweepResults"' in html
    assert "batchFileInput" in html and "image/tiff" in html

    assert ".threshold-sweep-row" in css
    assert ".sweep-chip" in css

    assert "btnThresholdSweep" in js
    assert "thresholdSweepResults" in js
    assert "/predict/sensitivity" in js
