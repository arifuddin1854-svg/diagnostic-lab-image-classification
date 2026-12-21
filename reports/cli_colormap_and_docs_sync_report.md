# Day 39: CLI Colormap Selection, Queue `[TTA]` Markers & README Synchronization

**Date:** 2026-12-21  
**Scope:** Bringing Grad-CAM colormap selection (`jet`, `viridis`, `inferno`, `turbo`) and threshold validation to `src/cli_predict.py`, surfacing `[TTA]` indicators in the PACS queue table, and updating `README.md` with Post-Release Enhancements (Days 31–39).

---

## 1. CLI Grad-CAM Colormap Parity (`src/cli_predict.py`)

- Added `colormap: str = "jet"` to `run_cli_triage()` and `--colormap` (`jet|viridis|inferno|turbo`) to the CLI argument parser.
- Reused `resolve_gradcam_colormap()` from `src/gradcam.py` and recorded `gradcam_colormap` in CLI JSON summaries.
- Added upfront `threshold` bounds validation (`[0.05, 0.95]`) raising clear `ValueError` diagnostics prior to model loading.

---

## 2. Queue Table Telemetry & `README.md` Alignment

- **UI Queue `[TTA]` Tag (`frontend/script.js`):** Rows run under 2-view TTA display `[TTA]` alongside the filename and include `TTA Spread` in the hover tooltip.
- **`README.md` Synchronization:** Documented Days 31–39 features (K8s probes, Prometheus metrics, 2-view TTA, EXIF transposition, 16-bit HDR/TIFF, Grad-CAM colormaps, `/predict/sensitivity`, CLI flags, 10-Stage Verifier, and 32 test modules) while keeping Day 30 release badges and links intact.

---

## 3. Verification Summary

Covered in `tests/test_cli_colormap_and_docs_sync.py`:
- Verified `run_cli_triage(..., colormap="viridis")` and `cli_main(["--colormap", "turbo", ...])`, plus `ValueError` guards for invalid thresholds and colormaps.
- Verified `[TTA]` queue table tag and `README.md` coverage of all new features and CLI flags.
