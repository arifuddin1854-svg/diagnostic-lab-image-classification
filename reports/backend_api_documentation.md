# Backend REST API Technical Specification (v1.6.0 — Day 36 Updated)

**Project:** Healthcare & Medical – Diagnostic Lab Image Classification  
**Organization:** Axlero  
**Version:** `1.6.0` (Days 17–36 Evolution)  
**Framework:** FastAPI with Uvicorn ASGI Server  
**Default Host & Port:** `http://localhost:8000` (Interactive Swagger at `/docs`)  
**Production Model:** DenseNet-121 (Calibrated Decision Threshold: `0.57`, Test Recall: `97.9%`)

---

## 1. Architecture & Middleware Overview

The FastAPI backend encapsulates the fine-tuned **DenseNet-121** model (`densenet121_checkpoint.pth` with graceful ImageNet fallback), **Grad-CAM** saliency engine + quantitative spatial biomarkers, optional 2-view horizontal-flip **Test-Time Augmentation (TTA)**, **16-bit HDR & TIFF** normalization (`standardize_pil_to_rgb`), **Radiographic Image Quality Assessment (IQA)**, cryptographic `SHA-256` scan provenance, clinical audit traceability, Prometheus telemetry, and human-in-the-loop radiologist sign-off.

- **Trace Middleware (`add_clinical_trace_headers`):** Attaches `X-Request-ID` (propagated or generated UUID4) and `X-Process-Time-Ms` headers on all HTTP responses.
- **Optional Security (`AXLERO_API_KEY`):** When configured, write/inference/export endpoints enforce constant-time `X-API-Key` validation (`HTTP 401` on failure), while `/health*`, `/metrics*`, and static dashboard routes stay accessible for probes and scrapers.
- **Durable Feedback Trail (`AXLERO_FEEDBACK_LOG_PATH`):** When configured, clinician sign-off verdicts persist across restarts in JSONL format.

---

## 2. Endpoints Technical Specification

| Endpoint | Method | Auth Protected | Description |
| :--- | :---: | :---: | :--- |
| `/` | `GET` | No | Service overview, version (`1.5.0`), endpoint discovery index, and prototype disclaimer. |
| `/health` | `GET` | No | Health probe returning hardware device, checkpoint provenance (`checkpoint_loaded`, `weights_source`), and uptime. |
| `/health/live` | `GET` | No | Lightweight Kubernetes liveness check returning `{"status": "alive", "timestamp": ...}`. |
| `/health/ready` | `GET` | No | Kubernetes readiness probe returning `200` when DenseNet-121 and Grad-CAM are initialized (`503` otherwise). |
| `/metadata` | `GET` | No | Locked DenseNet-121 specs, capabilities (`tta_2view_flip`, `supported_colormaps`, `supported_formats`), and validation milestones. |
| `/metrics` | `GET` | No | Live request telemetry (`total_inferences`, `tta_requests`, `borderline_flagged`, `avg_latency_ms`, `p95_latency_ms`). |
| `/metrics/prometheus` | `GET` | No | Prometheus text exposition metrics (`axlero_inferences_total`, `axlero_p95_latency_ms`, `axlero_tta_inferences_total`, etc.). |
| `/predict` | `POST` | Optional | Classifies 1 scan with `?threshold=`, `?tta=true\|false`, borderline margin alerts (`±0.08`), IQA, and `scan_sha256`. |
| `/predict/batch` | `POST` | Optional | Batch triages up to 20 scans with `?threshold=` and `?tta=`, sorting `PNEUMONIA` cases first by urgency. |
| `/gradcam` | `POST` | Optional | Generates synchronized Grad-CAM heatmaps/overlays (`?alpha=`, `?target_class=`, `?threshold=`, `?tta=`, `?colormap=`) + `saliency_metrics`. |
| `/gradcam/image` | `POST` | Optional | Streams binary PNG blended Grad-CAM overlay directly (`?alpha=`, `?target_class=`, `?threshold=`, `?colormap=`). |
| `/report/clinical` | `POST` | Optional | Exports complete downloadable JSON clinical audit (`?threshold=`, `?tta=`, `?alpha=`, `?target_class=`, `?colormap=`). |
| `/audit/feedback` | `POST` | Optional | Records clinician concordance verdict (`AGREE` / `DISAGREE` / `INDETERMINATE`) tied to `scan_sha256`. |
| `/audit/feedback` | `GET` | No | Computes live human-AI concordance rate % and recent entries, optionally filtered via `?scan_sha256=`. |
| `/audit/feedback/export` | `GET` | Optional | Streams RFC 4180 CSV audit attachment (`axlero_clinician_signoff_audit.csv`). |
| `/app/` & `/dashboard` | `GET` | No | Serves the DICOM PACS-inspired clinical dashboard UI. |

---

## 3. Query Parameters & Validation Rules

### Threshold, TTA, Explainability & Colormap Logic
- `threshold`: Optional query float (`0.05`–`0.95`, default `0.57`). Values outside bounds return `HTTP 422`.
- `tta`: Optional boolean (`false` by default) enabling batched 2-view horizontal-flip averaging and `tta_pneumonia_spread`.
- `alpha`: Optional Grad-CAM overlay blend ratio (`0.0`–`1.0`, default `0.45`).
- `target_class`: Optional `"NORMAL"` or `"PNEUMONIA"` counterfactual override (`HTTP 400` on invalid value).
- `colormap`: Optional Grad-CAM palette (`"jet"`, `"viridis"`, `"inferno"`, or `"turbo"`; `HTTP 400` on unsupported palette).
- `scan_sha256`: Optional digest filter on `GET /audit/feedback` to retrieve case-specific verification history.
- **Borderline Advisory:** Probabilities within `±0.08` of `threshold` set `borderline_flag: true` recommending pediatric radiologist double-read.

### Input Validation & Error Handling

| Scenario | HTTP Status Code | Response Detail |
| :--- | :---: | :--- |
| Empty File (0 bytes) | `400 Bad Request` | `"Uploaded file is empty (0 bytes)."` |
| Corrupted / Unreadable Image | `400 Bad Request` | `"Invalid or corrupted image format. Please upload a valid JPEG, PNG, WebP, or TIFF image."` |
| Unsupported Grad-CAM Colormap / Target | `400 Bad Request` | `"Unsupported colormap '<name>'..."` or `"target_class must be 'NORMAL' or 'PNEUMONIA'."` |
| Image Dimensions < 32x32 px | `400 Bad Request` | `"Image dimensions are too small for clinical radiograph evaluation (minimum 32x32)."` |
| Batch Exceeds 20 Files | `400 Bad Request` | `"Batch size exceeds maximum limit of 20 radiographs per request."` |
| Invalid `X-API-Key` | `401 Unauthorized` | `"Invalid or missing X-API-Key header."` |
| Oversized File (> 15 MB) | `413 Content Too Large` | `"File exceeds maximum allowed size of 15 MB."` |
