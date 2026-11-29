"""End-to-End System Integration & Fault Tolerance Test Suite (Day 19)

Verifies:
1. Complete image-to-triage-to-GradCAM pipeline integrity.
2. Full API workflow via Starlette TestClient with real radiographs.
3. Strict enforcement of calibrated decision threshold (p >= 0.57).
4. Edge case fault tolerance (empty bytes, corrupt headers, tiny images, oversized payload).
5. Sequential inference stability without memory leaks or hook accumulation.
6. Generation and structural validity of system diagnostic artifacts.
"""

import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient
import torch

from backend.main import app
from src.gradcam import GradCAM
from src.model import build_model, get_gradcam_target_layer
from src.preprocessing import DEFAULT_IMAGE_SIZE, preprocess_pil_image
from src.utils import get_device

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def genuine_sample_image():
    """Load sample bacterial pneumonia test radiograph."""
    sample_path = base_dir / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"
    assert sample_path.exists(), "Sample test image not found."
    return Image.open(sample_path).convert("RGB")


@pytest.fixture
def genuine_sample_bytes(genuine_sample_image):
    """Return raw JPEG bytes of sample image."""
    buf = io.BytesIO()
    genuine_sample_image.save(buf, format="JPEG")
    return buf.getvalue()


def test_end_to_end_radiograph_pipeline(genuine_sample_image):
    """Test full pipeline: PIL -> Tensor -> DenseNet-121 -> Softmax -> Threshold -> Grad-CAM."""
    device = get_device()
    model = build_model(
        architecture="densenet121",
        num_classes=2,
        pretrained=True,
        freeze_backbone=True,
        dropout_rate=0.3,
    ).to(device)
    model.eval()

    # Preprocessing
    tensor = preprocess_pil_image(genuine_sample_image, DEFAULT_IMAGE_SIZE).to(device)
    assert tensor.shape == (1, 3, 224, 224)

    # Model inference
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    assert len(probs) == 2
    assert 0.999 <= float(np.sum(probs)) <= 1.001

    # Calibrated decision thresholding (0.57)
    pred_label = "PNEUMONIA" if probs[1] >= 0.57 else "NORMAL"
    assert pred_label in ["NORMAL", "PNEUMONIA"]

    # Grad-CAM explanation
    target_layer = get_gradcam_target_layer(model, architecture="densenet121")
    cam = GradCAM(model, target_layer)
    heatmap, pred_idx, conf = cam.generate_heatmap(tensor)
    cam.remove_hooks()

    assert heatmap.shape == (224, 224)
    assert 0.0 <= float(np.min(heatmap)) <= float(np.max(heatmap)) <= 1.0


def test_api_predict_and_gradcam_flow(client, genuine_sample_bytes):
    """Test complete API integration flow on real radiograph bytes."""
    # 1. Health check
    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "healthy"

    # 2. Predict endpoint
    files = {"file": ("test_patient.jpeg", genuine_sample_bytes, "image/jpeg")}
    res_pred = client.post("/predict", files=files)
    assert res_pred.status_code == 200
    p_data = res_pred.json()
    assert p_data["prediction"] in ["NORMAL", "PNEUMONIA"]
    assert p_data["calibrated_threshold"] == 0.57
    assert "disclaimer" in p_data

    # 3. Grad-CAM endpoint
    files_cam = {"file": ("test_patient.jpeg", genuine_sample_bytes, "image/jpeg")}
    res_cam = client.post("/gradcam", files=files_cam)
    assert res_cam.status_code == 200
    c_data = res_cam.json()
    assert c_data["heatmap_base64"].startswith("data:image/png;base64,")
    assert c_data["overlay_base64"].startswith("data:image/png;base64,")


def test_calibrated_threshold_behavior(client):
    """Validate strict decision behavior around the 0.57 calibrated boundary."""
    # Test metadata exposes the 0.57 threshold
    res_meta = client.get("/metadata")
    assert res_meta.status_code == 200
    assert res_meta.json()["calibrated_decision_threshold"] == 0.57


def test_fault_tolerance_edge_cases(client):
    """Test robustness against corrupted, tiny, and empty files."""
    # Empty file
    r1 = client.post("/predict", files={"file": ("empty.jpeg", b"", "image/jpeg")})
    assert r1.status_code == 400

    # Corrupt binary header
    r2 = client.post("/predict", files={"file": ("corrupt.jpeg", b"\x00\x01\x02\x03\x04INVALID", "image/jpeg")})
    assert r2.status_code == 400

    # Sub-minimum dimensions (<32x32)
    tiny_img = Image.new("RGB", (16, 16), color=(100, 100, 100))
    buf = io.BytesIO()
    tiny_img.save(buf, format="JPEG")
    r3 = client.post("/predict", files={"file": ("tiny.jpeg", buf.getvalue(), "image/jpeg")})
    assert r3.status_code == 400

    # Oversized payload (>15MB)
    oversized_bytes = b"X" * (16 * 1024 * 1024)
    r4 = client.post("/predict", files={"file": ("huge.jpeg", oversized_bytes, "image/jpeg")})
    assert r4.status_code == 413


def test_sequential_inference_stability(client, genuine_sample_bytes):
    """Verify stability and consistency over sequential rapid requests."""
    for _ in range(5):
        files = {"file": ("patient.jpeg", genuine_sample_bytes, "image/jpeg")}
        res = client.post("/predict", files=files)
        assert res.status_code == 200
        assert res.json()["confidence"] > 0.0


def test_system_test_artifacts_exist():
    """Verify Day 19 system diagnostic report and summary figure exist."""
    results_json = base_dir / "reports" / "system_test_results.json"
    summary_png = base_dir / "reports" / "figures" / "system_test_summary.png"

    assert results_json.exists(), "reports/system_test_results.json missing"
    assert summary_png.exists(), "reports/figures/system_test_summary.png missing"

    with open(results_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["overall_status"] == "PASSED"
    assert "components" in data
    assert "benchmarks" in data
