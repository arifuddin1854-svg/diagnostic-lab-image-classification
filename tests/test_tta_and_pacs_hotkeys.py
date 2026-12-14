"""Unit & Integration Tests for 2-View TTA Stabilization, PACS Zoom & Hotkeys (Day 32)

Verifies:
1. classify_pil_image(..., use_tta=True) runs batched (2, 3, 224, 224) inference over original
   and horizontally flipped scans, averages softmax probabilities, computes tta_pneumonia_spread,
   and keeps returned input_tensor at shape (1, 3, 224, 224) for Grad-CAM.
2. POST /predict, /predict/batch, /gradcam, and /report/clinical accept ?tta=true/false and
   report tta_applied and tta_pneumonia_spread accurately.
3. Frontend UI exposes #ttaToggle, #btnZoomToggle, .viewer-zoomed CSS transform, TTA Spread
   telemetry, and PACS keyboard shortcuts ('i' and '0').
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from PIL import Image
from starlette.testclient import TestClient

import backend.main as backend_main

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PNEU = BASE_DIR / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"
SAMPLE_NORM = BASE_DIR / "frontend" / "sample_images" / "sample_normal.jpeg"


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


class _TwoViewMockModel(nn.Module):
    """Deterministic model returning distinct logits for view 0 and view 1 in a batch."""

    def __init__(self):
        super().__init__()
        self.observed_shapes = []

    def forward(self, x):
        self.observed_shapes.append(tuple(x.shape))
        if x.shape[0] == 2:
            # View 0 softmax ~ [0.2689, 0.7311], View 1 softmax ~ [0.5000, 0.5000]
            return torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float32, device=x.device)
        return torch.tensor([[0.0, 1.0]], dtype=torch.float32, device=x.device)


def test_classify_pil_image_tta_math_and_batching(client):
    """Verify batched 2-view TTA probability averaging and spread computation."""
    dummy = _TwoViewMockModel()
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))

    with patch.dict(backend_main.app_state, {"model": dummy, "device": torch.device("cpu")}):
        single_res = backend_main.classify_pil_image(img, threshold=0.57, use_tta=False)
        assert dummy.observed_shapes[-1] == (1, 3, 224, 224)
        assert single_res["tta_applied"] is False
        assert single_res["tta_pneumonia_spread"] == 0.0

        tta_res = backend_main.classify_pil_image(img, threshold=0.57, use_tta=True)
        assert dummy.observed_shapes[-1] == (2, 3, 224, 224)
        assert tuple(tta_res["input_tensor"].shape) == (1, 3, 224, 224)
        assert tta_res["tta_applied"] is True

        p1 = float(torch.softmax(torch.tensor([0.0, 1.0]), dim=0)[1])
        p2 = float(torch.softmax(torch.tensor([0.0, 0.0]), dim=0)[1])
        expected_avg_pneu = (p1 + p2) / 2.0
        expected_spread = round(abs(p1 - p2), 4)

        assert tta_res["prob_pneu"] == pytest.approx(expected_avg_pneu, abs=1e-5)
        assert tta_res["tta_pneumonia_spread"] == pytest.approx(expected_spread, abs=1e-4)
        assert tta_res["prediction"] == "PNEUMONIA"


def test_predict_and_batch_with_tta(client):
    """Verify /predict and /predict/batch propagate tta=true and compute spread on real scans."""
    pneu_bytes = SAMPLE_PNEU.read_bytes()
    norm_bytes = SAMPLE_NORM.read_bytes()

    resp_off = client.post("/predict?tta=false", files={"file": ("pneu.jpeg", pneu_bytes, "image/jpeg")})
    assert resp_off.status_code == 200
    body_off = resp_off.json()
    assert body_off["tta_applied"] is False
    assert body_off["tta_pneumonia_spread"] == 0.0

    resp_on = client.post("/predict?tta=true", files={"file": ("pneu.jpeg", pneu_bytes, "image/jpeg")})
    assert resp_on.status_code == 200
    body_on = resp_on.json()
    assert body_on["tta_applied"] is True
    assert 0.0 <= body_on["tta_pneumonia_spread"] <= 1.0

    batch_resp = client.post(
        "/predict/batch?tta=true",
        files=[
            ("files", ("pneu.jpeg", pneu_bytes, "image/jpeg")),
            ("files", ("norm.jpeg", norm_bytes, "image/jpeg")),
        ],
    )
    assert batch_resp.status_code == 200
    batch_json = batch_resp.json()
    assert batch_json["processed_count"] == 2
    assert all(item["tta_applied"] is True for item in batch_json["results"])


def test_gradcam_and_clinical_report_with_tta(client):
    """Verify /gradcam and /report/clinical support ?tta=true telemetry fields."""
    sample_bytes = SAMPLE_PNEU.read_bytes()

    gcam_resp = client.post("/gradcam?tta=true", files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")})
    assert gcam_resp.status_code == 200
    gcam_json = gcam_resp.json()
    assert gcam_json["tta_applied"] is True
    assert 0.0 <= gcam_json["tta_pneumonia_spread"] <= 1.0
    assert gcam_json["heatmap_base64"].startswith("data:image/png;base64,")

    report_resp = client.post(
        "/report/clinical?tta=true",
        files={"file": ("pneu.jpeg", sample_bytes, "image/jpeg")},
    )
    assert report_resp.status_code == 200
    triage = report_resp.json()["triage_decision"]
    assert triage["tta_applied"] is True
    assert 0.0 <= triage["tta_pneumonia_spread"] <= 1.0


def test_frontend_tta_zoom_and_hotkeys_hooks():
    """Verify frontend HTML, CSS, and JS expose TTA toggle, PACS 1.5x zoom, and hotkeys."""
    html = (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (BASE_DIR / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="ttaToggle"' in html
    assert 'id="btnZoomToggle"' in html
    assert ".viewer-zoomed" in css
    assert "scale(1.5)" in css

    assert "ttaToggle" in js
    assert "btnZoomToggle" in js
    assert "TTA Spread" in js
    assert "viewer-zoomed" in js
    assert 'key === "i"' in js
    assert 'key === "0"' in js
