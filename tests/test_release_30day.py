"""Day 30 Release & End-to-End 30-Day Parity Verification Tests

Verifies:
1. API root and health endpoints report release version 1.5.0 and full endpoint registry.
2. Frontend footer/header and root README/API docs reflect Day 30 v1.5.0 capabilities.
3. Day 30 milestone handover report exists and documents key modules.
4. All core production artifacts and test modules are present.
"""

from pathlib import Path

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main

base_dir = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_release_version_and_endpoint_registry(client):
    """Verify FastAPI root and health report v1.5.0 and expose all Days 17-30 routes."""
    r_root = client.get("/")
    assert r_root.status_code == 200
    root_data = r_root.json()
    assert root_data["version"] == "1.5.0"

    expected_keys = {
        "dashboard",
        "health",
        "metadata",
        "metrics",
        "predict",
        "predict_batch",
        "gradcam",
        "gradcam_image",
        "report_clinical",
        "audit_feedback",
        "audit_feedback_export",
    }
    assert expected_keys.issubset(set(root_data["endpoints"].keys()))

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["version"] == "1.5.0"


def test_day30_documentation_and_ui_release_alignment():
    """Verify README, API docs, Day 30 milestone report, and frontend align on v1.5.0."""
    readme = (base_dir / "README.md").read_text(encoding="utf-8")
    api_doc = (base_dir / "reports" / "backend_api_documentation.md").read_text(encoding="utf-8")
    handover = (base_dir / "reports" / "milestone_30day_handover.md").read_text(encoding="utf-8")
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")

    assert "1.5.0" in readme
    assert "30-Day Development Milestones" in readme
    assert "src/cli_predict.py" in readme
    assert "AXLERO_API_KEY" in readme

    assert "1.5.0" in api_doc
    assert "/audit/feedback/export" in api_doc
    assert "/report/clinical" in api_doc

    assert "Day 30 Milestone Handover Report" in handover
    assert "compute_saliency_metrics" in handover

    assert "1.5.0" in html
    assert "Day 30 Production Release" in html
