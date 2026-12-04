"""Unit & Integration Tests for Headless CLI Triage & Frontend Counterfactual UI (Day 24)

Verifies:
1. discover_radiographs() resolves single files and image directories cleanly.
2. run_cli_triage() processes genuine sample chest X-rays with calibrated threshold (0.57),
   quality assessment (IQA), Grad-CAM overlay export, and urgency-sorted JSON/CSV output.
3. CLI handles missing paths cleanly with FileNotFoundError.
4. Frontend index.html and script.js wire up counterfactual Grad-CAM target class
   selection and live /metrics modal telemetry refresh.
"""

import csv
import json
from pathlib import Path
import tempfile

import pytest

from src.cli_predict import discover_radiographs, main as cli_main, run_cli_triage

base_dir = Path(__file__).resolve().parent.parent
sample_dir = base_dir / "frontend" / "sample_images"


def test_discover_radiographs_single_and_directory():
    """Verify radiograph discovery on single image file, folder, and invalid path."""
    single_file = sample_dir / "sample_normal.jpeg"
    found_single = discover_radiographs(single_file)
    assert found_single == [single_file]

    found_dir = discover_radiographs(sample_dir)
    assert len(found_dir) == 3

    with pytest.raises(FileNotFoundError):
        discover_radiographs(sample_dir / "non_existent_folder")


def test_run_cli_triage_exports_json_csv_and_gradcam():
    """Execute end-to-end CLI triage across sample_images and verify serialized outputs."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        gradcam_out = tmp_path / "gradcams"
        json_out = tmp_path / "triage_summary.json"
        csv_out = tmp_path / "triage_queue.csv"

        summary = run_cli_triage(
            input_path=sample_dir,
            threshold=0.57,
            gradcam_dir=gradcam_out,
            output_json=json_out,
            output_csv=csv_out,
        )

        assert summary["total_discovered"] == 3
        assert summary["processed_count"] == 3
        assert summary["failed_count"] == 0
        assert summary["calibrated_threshold"] == 0.57

        # Verify urgency ordering: all PNEUMONIA before NORMAL, descending prob_pneumonia
        preds = [r["prediction"] for r in summary["results"]]
        if "PNEUMONIA" in preds and "NORMAL" in preds:
            last_pneu = max(i for i, p in enumerate(preds) if p == "PNEUMONIA")
            first_norm = min(i for i, p in enumerate(preds) if p == "NORMAL")
            assert last_pneu < first_norm

        # Verify Grad-CAM overlay PNGs written
        for row in summary["results"]:
            assert row["quality_status"] == "OPTIMAL"
            assert row["gradcam_overlay_path"] is not None
            assert Path(row["gradcam_overlay_path"]).exists()

        # Verify JSON artifact
        assert json_out.exists()
        loaded_json = json.loads(json_out.read_text(encoding="utf-8"))
        assert loaded_json["processed_count"] == 3

        # Verify CSV artifact
        assert csv_out.exists()
        with open(csv_out, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3
        assert "prob_pneumonia" in rows[0]


def test_cli_entrypoint_single_image():
    """Verify CLI main() entrypoint exits cleanly with status code 0 on a single image."""
    single_file = sample_dir / "sample_pneumonia_bacteria.jpeg"
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_json = Path(tmp_dir) / "single.json"
        rc = cli_main(["--input", str(single_file), "--output-json", str(out_json)])
        assert rc == 0
        assert out_json.exists()


def test_frontend_counterfactual_target_and_live_metrics_hooks():
    """Verify frontend index.html and script.js include counterfactual selector and /metrics polling."""
    html = (base_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (base_dir / "frontend" / "script.js").read_text(encoding="utf-8")

    assert 'id="gradcamTargetSelect"' in html
    assert 'id="specTotalInferences"' in html
    assert 'id="specWeightsSource"' in html
    assert 'id="specSuboptimalIqa"' in html

    assert "gradcamTargetSelect" in js
    assert "fetchLiveMetrics" in js
    assert "/metrics" in js
    assert "target_class" in js
