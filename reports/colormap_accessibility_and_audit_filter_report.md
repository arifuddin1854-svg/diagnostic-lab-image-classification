# Day 35: Accessible Grad-CAM Colormap Palettes & Case Audit SHA-256 Lookup

**Date:** 2026-12-17  
**Scope:** Perceptually uniform/colorblind-safe Grad-CAM colormap selection (`jet`, `viridis`, `inferno`, `turbo`) across engine, REST API, and UI, plus case-specific audit filtering by `scan_sha256`.

---

## 1. Accessible Grad-CAM Colormap Support (`src/gradcam.py`, `backend/main.py`, `frontend`)

Rainbow `JET` colormaps are familiar in workstation prototypes but exhibit non-uniform luminance steps and reduced legibility for clinicians with red-green color vision deficiency. Day 35 introduces selectable colormaps while preserving `jet` as the backwards-compatible default:

1. **Shared Colormap Helpers (`src/gradcam.py`):**
   - `GRADCAM_COLORMAPS` registry mapping `"jet"`, `"viridis"`, `"inferno"`, and `"turbo"` to OpenCV colormap constants.
   - `resolve_gradcam_colormap()` and `colorize_heatmap_rgb()` shared between `GradCAM.overlay_heatmap()` and the FastAPI routes.
2. **REST API Overrides (`backend/main.py`):**
   - `POST /gradcam`, `POST /gradcam/image`, and `POST /report/clinical` accept `?colormap=jet|viridis|inferno|turbo`, returning HTTP `400` cleanly for unsupported palette names.
   - `GradCAMResponse` and `/report/clinical` `explainability` payloads record the selected `colormap`.
3. **Interactive UI Selector (`frontend/index.html`, `frontend/script.js`):**
   - Added `#gradcamColormapSelect` beside `#gradcamTargetSelect`; changing palettes live-regenerates Grad-CAM heatmaps/overlays and syncs with downloadable `/report/clinical` case audits.

---

## 2. Scan-Digest Audit Filtering (`backend/main.py`)

- Updated `build_feedback_summary(scan_sha256=...)` and `GET /audit/feedback?scan_sha256=...` to optionally filter verification entries and clinician concordance metrics to an exact SHA-256 scan fingerprint while preserving global telemetry when omitted.

---

## 3. Verification Summary

Covered in `tests/test_gradcam_colormaps_and_audit_filter.py`:
- Validated `resolve_gradcam_colormap()` & `colorize_heatmap_rgb()` across all 4 colormaps and error rejection.
- Tested `/gradcam?colormap=viridis`, `/gradcam/image?colormap=turbo`, `/report/clinical?colormap=inferno`, and `400` rejection on unknown palettes.
- Verified `/audit/feedback?scan_sha256=...` isolation across distinct radiograph digests and frontend `#gradcamColormapSelect` hooks.
