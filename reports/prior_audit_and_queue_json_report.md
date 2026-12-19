# Day 36: Scan-Specific Prior Audit Banner, Queue JSON Export & API Docs v1.6.0

**Date:** 2026-12-19  
**Scope:** Automatic prior sign-off lookup in the Verification Card, shift triage queue JSON export, dynamic colormap label synchronization, `/metadata` capability expansion, and API documentation synchronization.

---

## 1. Case-Level Prior Audit Banner (`frontend/index.html`, `frontend/style.css`, `frontend/script.js`)

When a chest radiograph finishes classification and computes `scan_sha256`:
- `checkPriorScanAudit(scanSha256)` queries `GET /audit/feedback?scan_sha256=...`.
- If prior clinician sign-offs exist for that scan digest, `#priorScanAuditBanner` surfaces review count and the most recent verdict/reviewer ID directly above the verification inputs, automatically refreshing after any new sign-off submission and clearing cleanly on `Reset`.

---

## 2. Batch Shift Queue JSON Export & Colormap Label Sync

- **Queue JSON Export (`#btnExportQueueJson` / `exportQueueJson()`):** Complements CSV export by downloading `axlero_triage_queue_YYYY-MM-DD.json` with urgency counts, timestamps, SHA-256 digests, TTA flags/spreads, and latencies.
- **Dynamic Saliency Labels:** Updated side-by-side label `#sbsHeatmapLabel` (`Activation Map (<COLORMAP>)`) and standalone tab text (`Standalone Saliency`) so non-Jet palettes (`viridis`, `inferno`, `turbo`) display accurate captions.

---

## 3. Metadata Capabilities & API Specification v1.6.0

- Expanded `GET /metadata` `capabilities` with `supported_colormaps` and `supported_formats`.
- Updated `reports/backend_api_documentation.md` from v1.5.0 (Day 30) to **v1.6.0 (Days 17–36)** covering Kubernetes health probes, Prometheus exposition, 2-view TTA, HDR/TIFF normalization, Grad-CAM colormaps, and `scan_sha256` audit lookup.

---

## 4. Verification Summary

Covered in `tests/test_prior_audit_queue_json_and_docs.py`:
- Verified `/metadata` `capabilities.supported_colormaps` and `capabilities.supported_formats`.
- Verified HTML/CSS/JS integration for `#priorScanAuditBanner`, `#btnExportQueueJson`, and `#sbsHeatmapLabel`.
- Verified `reports/backend_api_documentation.md` completeness against v1.6.0 endpoints and parameters.
