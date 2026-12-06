"""Integration Tests for Scan SHA-256 Provenance & Interactive Dashboard Controls (Day 26)

Verifies:
1. compute_scan_sha256() generates deterministic 64-char hex digests matching hashlib.sha256.
2. /predict, /predict/batch, /gradcam, and /report/clinical include identical scan_sha256 digests
   for the same radiograph byte payload.
3. Frontend HTML/CSS/JS expose thresholdSlider, btnResetThreshold, queuedFiles, and
   clickable queue-row inspection + scan_sha256 CSV column.
"""

import hashlib
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_compute_scan_sha256_consistency(client):
    """Verify SHA-256 provenance hash matches raw uploaded radiograph bytes across all endpoints."""
    sample_path = base_dir / "frontend" / "sample_images" / "sample_normal.jpeg"
    img_bytes = sample_path.read_bytes()
    expected_sha = hashlib.sha256(img_bytes).hexdigest()

    assert len(expected_sha) == 64
    assert backend_main.compute_scan_sha256(img_bytes) == expected_sha

    r_pred = client.post("/predict", files={"file": ("norm.jpeg", img_bytes, "image/jpeg")})
    assert r_pred.status_code == 200
    assert r_pred.json()["scan_sha256"] == expected_sha

    r_cam = client.post("/gradcam", files={"file": ("norm.jpeg", img_bytes, "image/jpeg")})
    assert r_cam.status_code == 200
    assert r_cam.json()["scan_sha256"] == expected_sha

    r_batch = client.post("/predict/batch", files=[("files", ("norm.jpeg", img_bytes, "image/jpeg"))])
    assert r_batch.status_code == 200
    assert r_batch.json()["results"][0]["scan_sha256"] == expected_sha

    r_rep = client.post("/report/clinical", files={"file": ("norm.jpeg", img_bytes, "image/jpeg")})
    assert r_rep.status_code == 200
    assert r_rep.json()["patient_scan"]["scan_sha256"] == expected_sha


def test_frontend_threshold_slider_and_clickable_queue_hooks():
    """Verify interactive threshold controls, queuedFiles cache, and SHA-256 CSV support."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (base_dir / "frontend" / "style.css").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="thresholdSlider"' in html
    assert 'id="thresholdValueDisplay"' in html
    assert 'id="btnResetThreshold"' in html

    assert ".threshold-pill.custom" in css
    assert ".queue-row.clickable" in css

    assert "operatingThreshold" in js
    assert "queuedFiles" in js
    assert "scan_sha256" in js
    assert "updateThresholdDisplay" in js
