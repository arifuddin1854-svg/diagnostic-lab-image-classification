"""Deployment, Containerization, CI/CD & Checkpoint Loading Tests (Day 21)

Verifies:
1. Production checkpoint loading in backend/main.py when .pth weights exist on disk.
2. Graceful ImageNet pretrained fallback when .pth checkpoint file is missing.
3. Extended /health and /metadata telemetry fields (checkpoint_loaded, weights_source).
4. Validity and completeness of Dockerfile, docker-compose.yml, .dockerignore, and CI workflow.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

base_dir = Path(__file__).resolve().parent.parent


def test_deployment_assets_exist_and_valid():
    """Verify containerization and CI configuration files exist and contain required directives."""
    dockerfile = base_dir / "Dockerfile"
    compose_file = base_dir / "docker-compose.yml"
    dockerignore = base_dir / ".dockerignore"
    ci_workflow = base_dir / ".github" / "workflows" / "ci.yml"

    assert dockerfile.exists(), "Dockerfile missing at repository root"
    assert compose_file.exists(), "docker-compose.yml missing at repository root"
    assert dockerignore.exists(), ".dockerignore missing at repository root"
    assert ci_workflow.exists(), ".github/workflows/ci.yml missing"

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:" in df_text
    assert "EXPOSE 8000" in df_text
    assert "HEALTHCHECK" in df_text
    assert "uvicorn" in df_text
    assert "backend.main:app" in df_text

    compose_text = compose_file.read_text(encoding="utf-8")
    assert "axlero-diagnostic-api" in compose_text
    assert "8000:8000" in compose_text
    assert "./models:/app/models:ro" in compose_text

    di_text = dockerignore.read_text(encoding="utf-8")
    assert "data/" in di_text
    assert "*.pth" in di_text

    ci_text = ci_workflow.read_text(encoding="utf-8")
    assert "Syed-Abdus-Sabur" in ci_text
    assert "pytest" in ci_text
    assert "backend/requirements.txt" in ci_text


def test_backend_requirements_include_headless_opencv():
    """Verify container requirements cover headless OpenCV and FastAPI dependencies."""
    req_text = (base_dir / "backend" / "requirements.txt").read_text(encoding="utf-8")
    assert "fastapi" in req_text
    assert "uvicorn" in req_text
    assert "opencv-python-headless" in req_text
    assert "torch" in req_text


def test_production_checkpoint_loading_behavior():
    """Verify load_production_model loads local checkpoint when available and reports telemetry."""
    with TestClient(backend_main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert "checkpoint_loaded" in h_data
        assert "weights_source" in h_data

        ckpt_exists = (base_dir / "models" / "densenet121_checkpoint.pth").exists()
        assert h_data["checkpoint_loaded"] is ckpt_exists
        if ckpt_exists:
            assert h_data["weights_source"] == "densenet121_checkpoint.pth"
        else:
            assert h_data["weights_source"] == "imagenet_pretrained_fallback"

        meta = client.get("/metadata")
        assert meta.status_code == 200
        m_data = meta.json()
        assert m_data["checkpoint_loaded"] is ckpt_exists
        assert m_data["weights_source"] == h_data["weights_source"]


def test_checkpoint_missing_fallback():
    """Verify graceful fallback to ImageNet weights if checkpoint file is absent."""
    orig_exists = Path.exists

    def fake_exists(path_obj: Path) -> bool:
        if path_obj.name.endswith(".pth"):
            return False
        return orig_exists(path_obj)

    with patch.object(Path, "exists", autospec=True, side_effect=fake_exists):
        model, gradcam, _ = backend_main.load_production_model()
        try:
            assert model is not None
            assert backend_main.app_state["checkpoint_loaded"] is False
            assert backend_main.app_state["weights_source"] == "imagenet_pretrained_fallback"
        finally:
            gradcam.remove_hooks()
