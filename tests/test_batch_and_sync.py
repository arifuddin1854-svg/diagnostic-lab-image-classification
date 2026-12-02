"""Integration Tests for Batch Triage API & Grad-CAM Threshold Sync (Day 22)

Verifies:
1. /predict and /gradcam synchronization at the calibrated 0.57 threshold (including borderline [0.50, 0.57) cases).
2. POST /predict/batch processing multiple valid chest radiographs.
3. Priority urgency ordering (HIGH RISK PNEUMONIA sorted before STANDARD TRIAGE).
4. Partial failure resilience (corrupt image alongside valid images does not abort batch).
5. Batch validation boundaries (exceeding MAX_BATCH_FILES=20 returns HTTP 400).
6. Frontend UI batch queue and CSV export elements.
"""

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.preprocessing import DEFAULT_IMAGE_SIZE, preprocess_pil_image

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def _make_jpeg_bytes(seed: int = 42, size=(224, 224)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 230, (*size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def test_predict_and_gradcam_consistency_on_real_samples(client):
    """Verify /predict and /gradcam produce matching predictions and calibrated metadata."""
    sample_path = base_dir / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"
    img_bytes = sample_path.read_bytes()

    res_pred = client.post("/predict", files={"file": ("sample.jpeg", img_bytes, "image/jpeg")})
    res_cam = client.post("/gradcam", files={"file": ("sample.jpeg", img_bytes, "image/jpeg")})

    assert res_pred.status_code == 200
    assert res_cam.status_code == 200

    p_data = res_pred.json()
    c_data = res_cam.json()

    assert p_data["prediction"] == c_data["prediction"]
    assert p_data["risk_tier"] == c_data["risk_tier"]
    assert p_data["calibrated_threshold"] == c_data["calibrated_threshold"] == 0.57
    assert c_data["probabilities"] == p_data["probabilities"]


def test_gradcam_respects_borderline_calibrated_threshold(client):
    """Ensure [0.50, 0.57) borderline probabilities yield NORMAL in both /predict and /gradcam."""
    img_bytes = _make_jpeg_bytes(seed=7)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    real_tensor = preprocess_pil_image(pil_img, DEFAULT_IMAGE_SIZE).to(backend_main.app_state["device"])

    borderline_result = {
        "input_tensor": real_tensor,
        "prediction": "NORMAL",
        "pred_idx": 0,
        "confidence": 0.46,
        "prob_normal": 0.46,
        "prob_pneu": 0.54,  # > 0.50 argmax, but < 0.57 calibrated threshold
        "risk_tier": "STANDARD TRIAGE",
    }

    with patch.object(backend_main, "classify_pil_image", return_value=borderline_result):
        res_pred = client.post("/predict", files={"file": ("borderline.jpeg", img_bytes, "image/jpeg")})
        res_cam = client.post("/gradcam", files={"file": ("borderline.jpeg", img_bytes, "image/jpeg")})

    assert res_pred.status_code == 200
    assert res_cam.status_code == 200
    assert res_pred.json()["prediction"] == "NORMAL"
    assert res_cam.json()["prediction"] == "NORMAL"
    assert res_cam.json()["risk_tier"] == "STANDARD TRIAGE"


def test_batch_predict_urgency_sorting_and_partial_failure(client):
    """Test /predict/batch sorts HIGH RISK first and isolates invalid files safely."""
    valid_a = _make_jpeg_bytes(seed=1)
    valid_b = _make_jpeg_bytes(seed=2)

    mock_returns = [
        {
            "input_tensor": None,
            "prediction": "NORMAL",
            "pred_idx": 0,
            "confidence": 0.80,
            "prob_normal": 0.80,
            "prob_pneu": 0.20,
            "risk_tier": "STANDARD TRIAGE",
        },
        {
            "input_tensor": None,
            "prediction": "PNEUMONIA",
            "pred_idx": 1,
            "confidence": 0.91,
            "prob_normal": 0.09,
            "prob_pneu": 0.91,
            "risk_tier": "HIGH RISK (URGENT REVIEW)",
        },
    ]

    with patch.object(backend_main, "classify_pil_image", side_effect=mock_returns):
        files = [
            ("files", ("normal_case.jpeg", valid_a, "image/jpeg")),
            ("files", ("corrupt_case.jpeg", b"NOT_AN_IMAGE", "image/jpeg")),
            ("files", ("urgent_case.jpeg", valid_b, "image/jpeg")),
        ]
        resp = client.post("/predict/batch", files=files)

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_files"] == 3
    assert data["processed_count"] == 2
    assert data["failed_count"] == 1
    assert data["high_risk_count"] == 1
    assert data["standard_triage_count"] == 1

    # Verify urgent PNEUMONIA case was sorted to position 0
    assert data["results"][0]["filename"] == "urgent_case.jpeg"
    assert data["results"][0]["prediction"] == "PNEUMONIA"
    assert data["results"][1]["filename"] == "normal_case.jpeg"
    assert data["errors"][0]["filename"] == "corrupt_case.jpeg"


def test_batch_predict_rejects_oversized_batch(client):
    """Batch endpoint rejects requests exceeding MAX_BATCH_FILES (20)."""
    small_bytes = _make_jpeg_bytes(seed=9, size=(64, 64))
    files = [("files", (f"img_{i}.jpeg", small_bytes, "image/jpeg")) for i in range(21)]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 400
    assert "exceeds maximum limit" in resp.json()["detail"]


def test_frontend_batch_queue_and_csv_controls():
    """Verify frontend contains batch triage queue table and CSV export controls."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="batchCard"' in html
    assert 'id="batchFileInput"' in html
    assert 'id="btnBatchUpload"' in html
    assert 'id="triageQueueBody"' in html
    assert 'id="btnExportCsv"' in html

    assert "/predict/batch" in js
    assert "exportQueueCsv" in js
    assert "addToTriageQueue" in js
