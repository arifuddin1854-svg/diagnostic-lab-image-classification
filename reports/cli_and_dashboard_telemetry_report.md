# Day 24: Headless CLI Triage Tool & Dashboard Counterfactual / Telemetry Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** Standalone CLI Directory Triage (`src/cli_predict.py`) & PACS UI Telemetry / Counterfactual Grad-CAM  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 4, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 24, we bridged offline batch diagnostics with live clinical observability in the dashboard:

1. **Standalone CLI Radiograph Triage Utility (`src/cli_predict.py`):**
   - Enables headless automated triage from a terminal, hospital cron scheduler, or IT workflow script over either a single image or a whole radiograph folder (`--input <file_or_dir>`).
   - Reuses the production DenseNet-121 checkpoint loader (`densenet121_checkpoint.pth` with ImageNet fallback), the calibrated decision threshold (`--threshold 0.57`), and Radiographic Image Quality Assessment (`assess_radiograph_quality`).
   - Supports optional Grad-CAM overlay rendering (`--gradcam-dir`), JSON audit serialization (`--output-json`), and urgency-sorted CSV triage queue export (`--output-csv`).

2. **Dashboard Counterfactual Saliency Toggle & Live Metrics (`frontend/`):**
   - Added a **Saliency Target** selector (`#gradcamTargetSelect`) in the Grad-CAM visualizer allowing radiologists to inspect either the calibrated `0.57` prediction or explicitly force `PNEUMONIA` or `NORMAL` class gradient heatmaps (`?target_class=...`).
   - Connected the Model Specifications modal to live server telemetry (`GET /metrics` and `GET /metadata`), displaying active checkpoint provenance (`weights_source`), total session inferences, urgent triage rate %, average API latency, and suboptimal IQA count.

---

## 2. Verification Results

Added [`tests/test_cli_and_ui_sync.py`](../tests/test_cli_and_ui_sync.py) covering:
- `discover_radiographs()` single-file, directory recursion, and missing-path handling.
- End-to-end `run_cli_triage()` across `frontend/sample_images/` producing IQA checks, PNG Grad-CAM overlays, urgency-ordered JSON, and CSV queues.
- CLI entrypoint `main()` exit status verification.
- Frontend counterfactual selector and `/metrics` telemetry integration checks.
