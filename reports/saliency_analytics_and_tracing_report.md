# Day 27: Quantitative Grad-CAM Saliency Analytics & Clinical Request Tracing Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** Saliency Spatial Biomarkers (`compute_saliency_metrics`), Request-ID Audit Middleware & UI Telemetry  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 7, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 27, we augmented visual Grad-CAM heatmaps with quantitative spatial biomarkers and added distributed clinical request tracing across the FastAPI service:

1. **Quantitative Grad-CAM Saliency Analytics (`compute_saliency_metrics` in `src/gradcam.py`):**
   - Computes activation hotspot coverage % ($\ge 0.50$ normalized threshold), normalized peak activation coordinates `[x, y]`, anatomical right-vs-left lung energy shares (`RIGHT_LUNG_DOMINANT`, `LEFT_LUNG_DOMINANT`, `BILATERAL`), vertical zone (`UPPER_ZONE`, `MID_ZONE`, `LOWER_ZONE`), and spatial concentration pattern (`FOCAL`, `MODERATE`, `DIFFUSE`).
   - Integrated `saliency_metrics` into `GradCAMResponse` (`POST /gradcam`) and `POST /report/clinical`, and rendered live spatial summary chips (`#saliencyMetricsBar`) inside the radiology workstation UI.

2. **Clinical Request Audit Tracing Middleware (`add_clinical_trace_headers` in `backend/main.py`):**
   - Attaches `X-Request-ID` (propagating caller-supplied correlation IDs or generating UUID4s) and `X-Process-Time-Ms` headers on all HTTP responses and exposes both in CORS configuration.

3. **Frontend Saliency Spatial Bar & Hygiene (`frontend/`):**
   - Displays real-time Laterality, Vertical Zone, Concentration Pattern, and Hotspot Coverage % chips inside the Grad-CAM visualizer card.

---

## 2. Verification Results

Added [`tests/test_saliency_metrics_and_tracing.py`](../tests/test_saliency_metrics_and_tracing.py) covering:
- Anatomical laterality orientation, vertical lung zone mapping, focal vs diffuse thresholding, and zero-activation fallback.
- Inclusion of `saliency_metrics` in `/gradcam` and `/report/clinical`.
- `X-Request-ID` generation/propagation and `X-Process-Time-Ms` response header verification.
- Frontend UI HTML/CSS/JS saliency chip bindings.
