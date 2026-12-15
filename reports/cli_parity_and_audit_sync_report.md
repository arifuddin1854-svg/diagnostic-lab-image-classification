# Day 33: CLI-Backend Diagnostic Parity & Unified Clinical Audit Export

**Date:** 2026-12-15  
**Scope:** Feature parity between the headless CLI utility (`src/cli_predict.py`), FastAPI REST backend (`backend/main.py`), and interactive PACS frontend (`frontend/script.js`).

---

## 1. Headless CLI Diagnostic Parity (`src/cli_predict.py`)

Previously, `src/cli_predict.py` lacked several safeguards present in the REST API. Day 33 brings the CLI into full schema and inference parity:

1. **Optional 2-View TTA (`--tta` / `use_tta=True`):** Uses the same batched `(2, 3, 224, 224)` original + horizontal-flip forward pass as `backend/main.py`, averaging class softmax probabilities and computing `tta_pneumonia_spread`.
2. **Cryptographic Scan Integrity:** Computes `scan_sha256` per file using `hashlib.sha256` and propagates it into both JSON summaries and CSV triage queues.
3. **Borderline Uncertainty & Saliency Telemetry:** Flags predictions within `+/- 0.08` of `threshold` via `borderline_flag`, and attaches quantitative Grad-CAM localization (`saliency_metrics` in JSON, `saliency_laterality` & `saliency_zone` in CSV) whenever `--gradcam-dir` is enabled.

---

## 2. Server-Grade Clinical Audit & Capability Discovery (`backend/main.py` + `frontend/script.js`)

1. **`POST /report/clinical` Parameter Parity:** Now accepts optional `alpha` (`0.0–1.0`) and `target_class` (`NORMAL` / `PNEUMONIA`) query overrides alongside `threshold` and `tta`, recording `target_class_explained` and `blend_alpha` inside `explainability`.
2. **`GET /metadata` Capability Registry:** Exposes `capabilities` (`tta_2view_flip`, `gradcam_saliency`, `clinical_audit_export`, `batch_triage_max_files`) for programmatic clients and UI introspection.
3. **Frontend Clinical Audit & Queue Export Sync:**
   - **Download Case Audit JSON (`#btnDownloadCaseJson`):** Requests the full canonical `POST /report/clinical` audit from the server (with active threshold, TTA setting, opacity alpha, and target class override), gracefully falling back to local browser summary only if offline.
   - **Live TTA Re-Analysis & CSV Provenance:** Toggling `#ttaToggle` automatically re-runs dual analysis on the active scan, and CSV queue exports now include `tta_applied` and `tta_pneumonia_spread`.

---

## 3. Verification Summary

Covered in `tests/test_cli_tta_and_audit_parity.py`:
- End-to-end `run_cli_triage(..., use_tta=True)` and `cli_main(["--tta", ...])` validation against SHA-256 digests, TTA spread, borderline flags, and CSV/JSON saliency columns.
- `GET /metadata` capabilities and `POST /report/clinical?tta=true&alpha=0.60&target_class=NORMAL` verification.
- Frontend JS audit sync and TTA CSV hook checks.
