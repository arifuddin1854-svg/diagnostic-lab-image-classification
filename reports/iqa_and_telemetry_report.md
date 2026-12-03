# Day 23: Radiographic IQA, Operational Metrics Telemetry & Custom Grad-CAM Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** Clinical Image Quality Assessment (IQA), Live `/metrics` Telemetry & Interactive Grad-CAM Overrides  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 3, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 23, we enhanced clinical observability, pre-inference image quality verification, and radiologist explainability controls:

1. **Radiographic Image Quality Assessment (`assess_radiograph_quality` in `src/preprocessing.py`):**
   - Evaluates incoming chest radiographs for **resolution**, **exposure brightness**, **dynamic contrast**, and **aspect ratio** prior to neural network evaluation.
   - Flags `LOW_RESOLUTION` ($\min(W, H) < 150\text{px}$), `LOW_CONTRAST` ($\sigma < 18.0$), `UNDEREXPOSED` ($\mu < 30.0$), `OVEREXPOSED` ($\mu > 225.0$), and `EXTREME_ASPECT_RATIO` ($< 0.5$ or $> 2.2$) as `SUBOPTIMAL` warnings without blocking urgent clinical triage.
   - Embedded `quality_assessment` into both `PredictionResponse` and `GradCAMResponse` and surfaced live `Quality: OPTIMAL` / `SUBOPTIMAL` badges in the PACS dashboard UI.

2. **Operational Inference Telemetry (`GET /metrics` in `backend/main.py`):**
   - Tracks real-time inference counters (`total_inferences`, `single_predictions`, `batch_predictions`, `gradcam_requests`), urgent pneumonia flagging rates (`urgent_triage_rate_pct`), suboptimal image quality occurrences, and running average latency (`avg_latency_ms`).

3. **Customizable Grad-CAM Query Parameters (`POST /gradcam` & `POST /gradcam/image`):**
   - Added `alpha` (`0.0` to `1.0`) for server-rendered overlay blend transparency and `target_class` (`NORMAL` or `PNEUMONIA`) so radiologists can inspect counterfactual class activations alongside the calibrated `0.57` triage prediction.

---

## 2. Verification Results

Added [`tests/test_quality_and_telemetry.py`](../tests/test_quality_and_telemetry.py) testing:
- Real cohort image passing IQA as `OPTIMAL` and synthetic edge-case images triggering all 5 warning flags.
- `GET /metrics` live accumulation across optimal and suboptimal predictions.
- Custom `alpha` and `target_class` Grad-CAM overrides + invalid `target_class` HTTP 400 validation.
- Frontend `qualityBadge` DOM and controller integration.
