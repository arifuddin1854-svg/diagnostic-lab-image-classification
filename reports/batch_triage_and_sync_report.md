# Day 22: Clinical Batch Triage Queue & Grad-CAM Threshold Sync Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** Threshold Synchronization (`/predict` ↔ `/gradcam`) & Ward Batch Multi-Radiograph Triage  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 2, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 22, we resolved a clinical decision consistency gap between the classification and explainability endpoints and introduced multi-radiograph batch triage capabilities for busy pediatric ward workflows:

1. **Calibrated Threshold Synchronization (`backend/main.py`):**
   - Previously, `POST /predict` evaluated pneumonia risk at the calibrated threshold ($p \ge 0.57$), whereas `POST /gradcam` invoked `GradCAM.generate_heatmap(..., target_class=None)`, which defaulted to softmax `argmax` ($p \ge 0.50$). On borderline radiographs where $0.50 \le P(\text{Pneumonia}) < 0.57$, `/predict` and `/gradcam` could emit conflicting predictions and target heatmaps.
   - Refactored inference into a single shared helper `classify_pil_image()`, and updated `/gradcam` and `/gradcam/image` to pass `target_class=clf["pred_idx"]` explicitly. Both endpoints now return identical predictions, probabilities, calibrated thresholds, and risk tiers.

2. **Batch Ward Triage Endpoint (`POST /predict/batch`):**
   - Accepts up to **20 chest radiographs** per multipart request.
   - Processes each scan using `classify_pil_image()`, isolates invalid or corrupted files into a structured `errors` list without failing valid scans in the same batch, and automatically sorts `results` by clinical urgency (`PNEUMONIA` / `HIGH RISK` first, ordered by descending pneumonia probability).

3. **Frontend Shift Triage Queue & CSV Export (`frontend/`):**
   - Added a **Ward Batch Triage Queue** card to [`frontend/index.html`](../frontend/index.html), styled in [`frontend/style.css`](../frontend/style.css), and wired in [`frontend/script.js`](../frontend/script.js).
   - Automatically logs single-scan and batch analyses during a clinician's shift, maintains live queue counts (`Queued`, `Urgent`, `Standard`), and exports a timestamped CSV audit sheet.

---

## 2. Verification Results

Added [`tests/test_batch_and_sync.py`](../tests/test_batch_and_sync.py) covering:
- End-to-end consistency between `/predict` and `/gradcam` on real sample radiographs.
- Borderline $[0.50, 0.57)$ probability testing confirming both endpoints agree on `NORMAL` (`STANDARD TRIAGE`).
- Batch urgency prioritization (`PNEUMONIA` ordered ahead of `NORMAL`) and partial-batch fault tolerance.
- Batch size guard rejecting >20 files with `HTTP 400`.
- Frontend DOM and JavaScript controller integration checks.
