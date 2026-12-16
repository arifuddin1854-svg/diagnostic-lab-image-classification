# Day 34: 16-Bit HDR Grayscale / TIFF Support & P95 / TTA / Borderline Telemetry

**Date:** 2026-12-16  
**Scope:** End-to-end support for high-bit-depth (`I;16` / `uint16`) grayscale PNG and TIFF radiographs plus rolling P95 latency, TTA usage, and borderline alert counters across FastAPI, Prometheus, CLI, and UI.

---

## 1. 16-Bit HDR & TIFF Radiograph Standardization (`src/preprocessing.py`, `backend/main.py`, `src/cli_predict.py`)

Clinical imaging equipment frequently exports 12-bit or 16-bit grayscale radiographs (`I;16` / `I` / `F` PIL modes). Converting high-bit-depth frames directly via `PIL.Image.convert("RGB")` clips pixel intensities above 255 and distorts exposure contrast. Day 34 resolves this across all pipelines:

1. **Dynamic Range Normalization (`standardize_pil_to_rgb`):** Rescales `I*` and `F` PIL modes monotonically from `[min, max]` to `[0, 255]` (`uint8`) before expanding to 3-channel RGB, preserving thoracic window contrast without clipping.
2. **Accurate IQA Evaluation:** `assess_radiograph_quality()` now evaluates brightness and contrast against `standardize_pil_to_rgb(img).convert("L")`, preventing false overexposure alerts on high-bit-depth inputs.
3. **TIFF Support Across Stack:** Added `"image/tiff"` and `.tif` / `.tiff` support across `backend/main.py` (`ALLOWED_MIME_TYPES`, `validate_uploaded_image`), `src/cli_predict.py` (`SUPPORTED_EXTENSIONS`), and `frontend/index.html` + `frontend/script.js`.

---

## 2. Rolling P95 Latency, TTA & Borderline Prometheus Telemetry (`backend/main.py` + UI)

1. **Latency Windowing (`compute_p95_latency`):** Tracks a bounded rolling window (`latency_samples`, max 200 recent requests) in `app_state["metrics"]` and computes the 95th-percentile inference latency (`p95_latency_ms`).
2. **Operational Counters:** Increments `tta_requests` and `borderline_flagged` at `/predict`, `/predict/batch`, and `/gradcam` telemetry hooks.
3. **API & Prometheus Exposition:**
   - `GET /metrics` returns `p95_latency_ms`, `tta_requests`, and `borderline_flagged`.
   - `GET /metrics/prometheus` exposes `axlero_p95_latency_ms`, `axlero_tta_inferences_total`, and `axlero_borderline_cases_total`.
4. **Live Telemetry Modal (`frontend/index.html`, `frontend/script.js`):** Displays Average / P95 latency (`#specP95Latency`), TTA request count (`#specTtaRequests`), and Borderline alert count (`#specBorderlineCases`).

---

## 3. Verification Summary

Covered in `tests/test_hdr_radiographs_and_p95_telemetry.py`:
- Verified `standardize_pil_to_rgb()`, `assess_radiograph_quality()`, `preprocess_pil_image()`, and `run_cli_triage()` on 12-bit (`0..4095`) and 16-bit (`0..65535`) grayscale TIFF/PNG scans.
- Verified `POST /predict?tta=true` with 16-bit PNG & TIFF uploads and checked `GET /metrics` and `GET /metrics/prometheus` metrics.
- Verified HTML/JS hooks for TIFF ingestion and extended telemetry bindings.
