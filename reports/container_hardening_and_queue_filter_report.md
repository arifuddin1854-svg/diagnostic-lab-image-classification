# Day 40: Container Security Hardening, Audit Verdict Filter & Queue Filters

**Date:** 2026-12-22  
**Scope:** Non-root Docker execution with `/health/ready` readiness checks and durable audit volumes, `GET /audit/feedback?verdict=` filtering, and UI ward triage queue filtering (`All` / `Urgent` / `Standard`).

---

## 1. Container Security & Persistence (`Dockerfile`, `docker-compose.yml`)

- **Non-Root Principle of Least Privilege:** `Dockerfile` creates system user `axlero`, initializes `/app/audit_logs`, and drops privileges via `USER axlero` before exposing port `8000`.
- **Deep Readiness Healthchecks:** Updated both `Dockerfile` and `docker-compose.yml` healthchecks from `/health` to `/health/ready` so container orchestrators gate traffic until both DenseNet-121 and Grad-CAM hooks are loaded.
- **Persistent Audit Logs & Auth Passthrough:** Configured `./audit_logs:/app/audit_logs`, `AXLERO_FEEDBACK_LOG_PATH=/app/audit_logs/clinician_signoff_audit.jsonl`, and `AXLERO_API_KEY=${AXLERO_API_KEY:-}` in `docker-compose.yml`.

---

## 2. QA Verdict Audit Filtering & UI Queue Triage Filter

- **Verdict Filter (`backend/main.py`):** Added optional `?verdict=AGREE|DISAGREE|INDETERMINATE` query parameter on `GET /audit/feedback` (combinable with `?scan_sha256=`), rejecting invalid values with `HTTP 400`.
- **Ward Triage Queue Filters (`frontend/`):** Added `#queueFilterAll`, `#queueFilterUrgent`, and `#queueFilterNormal` filter pills above `#triageQueueBody`, letting radiologists isolate `PNEUMONIA` or `NORMAL` cases dynamically while keeping aggregate queue counts visible.

---

## 3. Verification Summary

Covered in `tests/test_container_hardening_and_filters.py`:
- Verified `Dockerfile` (`USER axlero`, `/app/audit_logs`, `/health/ready`) and `docker-compose.yml` volume/env/readiness configuration.
- Verified `GET /audit/feedback?scan_sha256=...&verdict=disagree` isolation and `400` validation rejection on invalid verdict strings.
- Verified HTML, CSS, and JS integration for `.btn-queue-filter` controls.
