# Day 26: Cryptographic Scan Provenance & Interactive Dashboard Controls Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** Radiograph SHA-256 Digest Provenance, Interactive Threshold Slider & Clickable Batch Triage Queue  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 6, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 26, we connected the diagnostic API to verifiable cryptographic radiograph provenance and upgraded the ward triage UI into an interactive clinical review workflow:

1. **Cryptographic Radiograph Provenance (`compute_scan_sha256` in `backend/main.py`):**
   - Computes the 64-character `SHA-256` digest of raw uploaded radiograph bytes on every request.
   - Emits `scan_sha256` across `PredictionResponse` (`/predict`, `/predict/batch`), `GradCAMResponse` (`/gradcam`), `POST /report/clinical` (`patient_scan.scan_sha256`), and frontend shift CSV exports—ensuring an immutable audit link between raw binary scans and AI triage recommendations.

2. **Interactive Operating Threshold Slider (`frontend/`):**
   - Added `#thresholdSlider` (`0.10`–`0.90`, defaulting to locked clinical `0.57`) and `#btnResetThreshold` ("Reset (0.57)") in the Clinical Decision Threshold Control card.
   - Passes `?threshold=` dynamically to `/predict`, `/predict/batch`, and `/gradcam` while highlighting non-default simulation states via `.threshold-pill.custom`.

3. **Clickable Ward Batch Triage Queue (`frontend/script.js`):**
   - Cached uploaded `File` objects in `state.queuedFiles` during single and batch triage runs.
   - Rendered clickable rows (`.queue-row.clickable`) so clinicians can click any prioritized urgent case in the queue to load the radiograph into the main PACS viewer and execute Grad-CAM explainability immediately.

---

## 2. Verification Results

Added [`tests/test_provenance_and_interactive_queue.py`](../tests/test_provenance_and_interactive_queue.py) validating:
- Exact SHA-256 digest consistency across `/predict`, `/gradcam`, `/predict/batch`, and `/report/clinical`.
- Frontend HTML, CSS, and JS integration for `#thresholdSlider`, `.threshold-pill.custom`, `.queue-row.clickable`, `queuedFiles`, and CSV `scan_sha256` export.
