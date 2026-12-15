"""Unit & Integration Tests for CLI-Backend Diagnostic Parity & Audit Sync (Day 33)

Verifies:
1. src/cli_predict.py supports --tta 2-view horizontal-flip averaging, computes
   scan_sha256 fingerprints, borderline_flag alerts, and quantitative Grad-CAM saliency
   metrics in both JSON summary and CSV queue outputs.
2. GET /metadata exposes capability flags for TTA, saliency, clinical audit export, and batch limit.
3. POST /report/clinical honors custom ?alpha= and ?target_class= counterfactual overrides
   alongside ?tta=true.
4. Frontend script.js auto-reruns dual analysis on TTA toggle change, exports full server
   /report/clinical JSON audits, and records TTA columns in triage queue CSV exports.
"""

import csv
import hashlib
import json
from pathlib import Path
import tempfile

import pytest
from starlette.testclient import TestClient

import backend.main as backend_main
from src.cli_predict import main as cli_main, run_cli_triage

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PNEU = BASE_DIR / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"


@pytest.fixture(scope="module")
def client():
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_cli_triage_tta_sha256_borderline_and_saliency():
    """Verify run_cli_triage with use_tta=True emits SHA-256, TTA spread, and saliency in JSON & CSV."""
    expected_sha = hashlib.sha256(SAMPLE_PNEU.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        gradcam_dir = tmp_path / "gradcams"
        json_out = tmp_path / "tta_summary.json"
        csv_out = tmp_path / "tta_queue.csv"

        summary = run_cli_triage(
            input_path=SAMPLE_PNEU,
            threshold=0.57,
            gradcam_dir=gradcam_dir,
            output_json=json_out,
            output_csv=csv_out,
            use_tta=True,
        )

        assert summary["tta_enabled"] is True
        assert summary["processed_count"] == 1
        item = summary["results"][0]
        assert item["scan_sha256"] == expected_sha
        assert item["tta_applied"] is True
        assert 0.0 <= item["tta_pneumonia_spread"] <= 1.0
        assert isinstance(item["borderline_flag"], bool)
        assert isinstance(item["saliency_metrics"], dict)
        assert "laterality" in item["saliency_metrics"]
        assert "vertical_zone" in item["saliency_metrics"]

        with open(csv_out, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["scan_sha256"] == expected_sha
        assert rows[0]["tta_applied"] == "True"
        assert rows[0]["saliency_laterality"] == item["saliency_metrics"]["laterality"]
        assert rows[0]["saliency_zone"] == item["saliency_metrics"]["vertical_zone"]


def test_cli_entrypoint_tta_flag():
    """Verify --tta CLI flag enables TTA inference cleanly via main()."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        json_out = Path(tmp_dir) / "cli_tta.json"
        rc = cli_main(["--input", str(SAMPLE_PNEU), "--tta", "--output-json", str(json_out)])
        assert rc == 0
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert data["tta_enabled"] is True
        assert data["results"][0]["tta_applied"] is True


def test_metadata_capabilities_and_clinical_report_overrides(client):
    """Verify /metadata capabilities and /report/clinical counterfactual target_class & alpha."""
    meta_resp = client.get("/metadata")
    assert meta_resp.status_code == 200
    caps = meta_resp.json()["capabilities"]
    assert caps["tta_2view_flip"] is True
    assert caps["gradcam_saliency"] is True
    assert caps["clinical_audit_export"] is True
    assert caps["batch_triage_max_files"] == 20

    sample_bytes = SAMPLE_PNEU.read_bytes()
    report_resp = client.post(
        "/report/clinical?tta=true&alpha=0.60&target_class=NORMAL",
        files={"file": ("audit_case.jpeg", sample_bytes, "image/jpeg")},
    )
    assert report_resp.status_code == 200
    body = report_resp.json()
    assert body["triage_decision"]["tta_applied"] is True
    assert body["explainability"]["target_class_explained"] == "NORMAL"
    assert body["explainability"]["blend_alpha"] == pytest.approx(0.60, abs=1e-4)
    assert "laterality" in body["explainability"]["saliency_metrics"]


def test_frontend_audit_sync_and_tta_rerun_hooks():
    """Verify frontend script.js syncs server audit export, TTA CSV columns, and live re-run."""
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")

    assert "/report/clinical?" in js
    assert "el.ttaToggle" in js
    assert '"tta_applied"' in js
    assert '"tta_pneumonia_spread"' in js
