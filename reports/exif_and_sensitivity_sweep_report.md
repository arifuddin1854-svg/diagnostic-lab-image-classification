# Day 38: EXIF Orientation Correction & Single-Pass Threshold Sensitivity Sweep

**Date:** 2026-12-21  
**Scope:** Automatic EXIF orientation transposition during image standardization (`src/preprocessing.py`), single-pass multi-cutoff threshold sweep API (`POST /predict/sensitivity`), and interactive cutoff sweep pills in the UI.

---

## 1. EXIF Orientation Auto-Transposition (`src/preprocessing.py`)

Bedside CR scanners and mobile/tablet medical viewers frequently store orientation via EXIF Orientation tags (`0x0112`, e.g., `6` or `8`) rather than rotating pixels on disk. Without transposition, rotated chest X-rays compromise lung-field spatial features and Grad-CAM left/right laterality biomarkers.
- Updated `standardize_pil_to_rgb()` to apply `PIL.ImageOps.exif_transpose()` cleanly before HDR scaling, quality metrics (`assess_radiograph_quality`), tensor preprocessing (`preprocess_pil_image`), FastAPI uploads (`validate_uploaded_image`), and headless CLI ingestion (`cli_predict.py`).

---

## 2. Single-Pass Multi-Threshold Sensitivity Sweep (`POST /predict/sensitivity`)

Clinicians evaluating borderline chest radiographs benefit from seeing exact cutoff sensitivity without executing redundant neural forward passes:
- **`POST /predict/sensitivity` (`backend/main.py`):** Evaluates DenseNet-121 once (with optional `?tta=false|true`) and returns decisions, risk tiers, and borderline flags across `[0.35, 0.45, 0.50, 0.57, 0.65, 0.75]` or custom comma-separated cutoffs (`?thresholds=...`), along with the exact `flip_threshold`.
- **`/metadata` Capability Registry:** Advertises `"threshold_sensitivity_sweep": True` and `/` registers `"predict_sensitivity": "/predict/sensitivity [POST]"`.
- **Dashboard Sweep Chips (`frontend/`):** Added `#btnThresholdSweep` (`Sweep Cutoffs`) and `#thresholdSweepResults` pills (`p≥0.45`, `p≥0.57`, `p≥0.70`, `p≥0.85`), plus synced `image/tiff` accept attribute on `#batchFileInput`.

---

## 3. Verification Summary

Covered in `tests/test_exif_orientation_and_sensitivity_sweep.py`:
- Verified EXIF Orientation=`6` JPEG transposition from `120x240` to upright `240x120`.
- Tested `/predict/sensitivity` decision transitions across `0.30, 0.57, 0.80` with `tta=true` and `400` validation errors on malformed/out-of-range thresholds.
- Verified HTML/CSS/JS hooks for `#btnThresholdSweep`, `#thresholdSweepResults`, and TIFF batch uploads.
