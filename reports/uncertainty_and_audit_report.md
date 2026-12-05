# Day 25: Clinical Uncertainty Margin Flagging, Custom Threshold Query Support & Case Audit JSON

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** Borderline Uncertainty Review Band (`+/- 0.08`), Dynamic Threshold Support & Structured Case Audit Export  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** December 5, 2026  
**Status:** Completed & Verified  

---

## 1. Executive Summary

On Day 25, we strengthened clinical decision-safety guardrails around the `0.57` operating boundary and added structured case audit reporting:

1. **Borderline Uncertainty Margin Flagging (`compute_uncertainty_advisory` in `backend/main.py`):**
   - Evaluates $|P(\text{Pneumonia}) - \tau|$ on every single, batch, and Grad-CAM inference.
   - Cases within `BORDERLINE_MARGIN = 0.08` of the decision threshold trigger `borderline_flag = True`, exposing `distance_from_threshold` and a `BORDERLINE CONFIDENCE — Radiologist double-read recommended` clinical advisory.
   - Surfaced directly in [`frontend/index.html`](../frontend/index.html) via `#borderlineBanner`.

2. **Configurable Operating Threshold Query Parameter:**
   - Added optional `threshold: float = Query(0.57, ge=0.05, le=0.95)` to `POST /predict`, `POST /predict/batch`, `POST /gradcam`, `POST /gradcam/image`, and `POST /report/clinical` for sensitivity simulation while retaining `0.57` as the locked production default.

3. **Downloadable Clinical Case Audit JSON (`POST /report/clinical` & UI Export):**
   - Emits a structured attachment (`clinical_audit_<stem>.json`) combining patient IQA metrics, model checkpoint provenance, threshold & borderline margin telemetry, Grad-CAM base64 activation maps, and prototype disclaimer.
   - Wired `#btnDownloadCaseJson` into the PACS dashboard actions row.

---

## 2. Verification Results

Added [`tests/test_uncertainty_and_reports.py`](../tests/test_uncertainty_and_reports.py) validating:
- Uncertainty advisory calculations inside and outside the `+/- 0.08` threshold band.
- Configurable `?threshold=` behavior and HTTP `422` rejection on invalid thresholds.
- `POST /report/clinical` payload structure, `Content-Disposition` attachment header, and Grad-CAM data URIs.
- Frontend DOM/controller integration for `#borderlineBanner` and `#btnDownloadCaseJson`.
