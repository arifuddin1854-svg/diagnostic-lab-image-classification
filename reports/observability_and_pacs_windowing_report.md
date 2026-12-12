# Day 31: Kubernetes Health Probes, Prometheus Metrics & PACS Window/Level Controls Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** `/health/live` & `/health/ready` Probes, `/metrics/prometheus` Exposition & Frontend PACS Windowing  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 12, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 31, we added cloud-native observability probes, Prometheus monitoring integration, and radiologist PACS display window/level adjustment controls:

1. **Kubernetes Liveness & Readiness Probes (`backend/main.py`):**
   - `GET /health/live`: Lightweight process responsiveness endpoint (`{"status": "alive"}`).
   - `GET /health/ready`: Verifies both the DenseNet-121 model and Grad-CAM engine are loaded (`HTTP 200` when ready, `HTTP 503` when uninitialized).

2. **Prometheus / OpenMetrics Exposition (`GET /metrics/prometheus`):**
   - Streams standard `text/plain; version=0.0.4` telemetry covering `axlero_model_ready`, `axlero_checkpoint_loaded`, `axlero_inferences_total`, `axlero_predictions_by_class_total{prediction=...}`, `axlero_suboptimal_iqa_total`, `axlero_avg_latency_ms`, and `axlero_clinician_concordance_pct`.

3. **PACS Radiograph Window/Level & Film Inversion Controls (`frontend/`):**
   - Added `#pacsWindowBar` with **Brightness** (`50%`–`160%`), **Contrast** (`60%`–`200%`), **Invert Film** toggle, and **Reset W/L** button.
   - Applies non-destructive CSS filters exclusively to display images (`overlayBaseImage`, `sbsOriginal`, `imagePreview`) without altering raw tensor preprocessing.

---

## 2. Verification Results

Added [`tests/test_observability_and_pacs_controls.py`](../tests/test_observability_and_pacs_controls.py) validating:
- `/health/live` (`200`) and `/health/ready` (`200` when loaded, `503` when uninitialized).
- `/metrics/prometheus` exposition format and metric presence.
- Frontend HTML, CSS, and JS PACS Window/Level bindings.
