"""Unit & Integration Tests for CLI Grad-CAM Colormap, Queue TTA Tag & README Sync (Day 39)

Verifies:
1. run_cli_triage(..., colormap="viridis") and cli_main(["--colormap", "turbo", ...])
   export colorized Grad-CAM overlays cleanly and reject invalid thresholds/colormaps.
2. Frontend triage queue displays [TTA] markers and TTA spread tooltip telemetry.
3. README.md reflects Days 31-39 milestones, 10-Stage System Verifier, and CLI flags.
"""

import json
from pathlib import Path
import tempfile

import pytest

from src.cli_predict import main as cli_main, run_cli_triage

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PNEU = BASE_DIR / "frontend" / "sample_images" / "sample_pneumonia_bacteria.jpeg"


def test_cli_triage_colormap_viridis_and_threshold_guard():
    """Verify CLI triage renders non-jet colormaps and rejects out-of-range thresholds."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        gradcam_dir = tmp_path / "gradcams"
        json_out = tmp_path / "cli_viridis.json"

        summary = run_cli_triage(
            input_path=SAMPLE_PNEU,
            threshold=0.57,
            gradcam_dir=gradcam_dir,
            output_json=json_out,
            use_tta=True,
            colormap="viridis",
        )
        assert summary["gradcam_colormap"] == "viridis"
        overlay_path = Path(summary["results"][0]["gradcam_overlay_path"])
        assert overlay_path.exists()

        loaded = json.loads(json_out.read_text(encoding="utf-8"))
        assert loaded["gradcam_colormap"] == "viridis"

        with pytest.raises(ValueError, match="must be within"):
            run_cli_triage(input_path=SAMPLE_PNEU, threshold=1.2)

        with pytest.raises(ValueError, match="Unsupported colormap"):
            run_cli_triage(input_path=SAMPLE_PNEU, colormap="rainbow")


def test_cli_entrypoint_colormap_argument():
    """Verify CLI main() accepts --colormap turbo cleanly."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        gradcam_dir = tmp_path / "gcam"
        json_out = tmp_path / "out.json"
        rc = cli_main([
            "--input", str(SAMPLE_PNEU),
            "--tta",
            "--colormap", "turbo",
            "--gradcam-dir", str(gradcam_dir),
            "--output-json", str(json_out),
        ])
        assert rc == 0
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["gradcam_colormap"] == "turbo"
        assert payload["tta_enabled"] is True


def test_frontend_queue_tta_marker_and_readme_sync():
    """Verify triage queue renders [TTA] markers and README documents Days 31-39 updates."""
    js = (BASE_DIR / "frontend" / "script.js").read_text(encoding="utf-8")
    readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")

    assert "[TTA]" in js
    assert "ttaTitle" in js

    for token in (
        "10-Stage End-to-End System Verifier",
        "--tta --colormap viridis",
        "/metrics/prometheus",
        "/predict/sensitivity",
        "ImageOps.exif_transpose",
        "32 test modules",
    ):
        assert token in readme
