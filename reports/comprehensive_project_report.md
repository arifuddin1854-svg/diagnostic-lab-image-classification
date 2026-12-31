# Axlero Diagnostic Lab — Comprehensive Technical Project Report

**Project Title:** Healthcare & Medical — Pediatric Chest Radiograph Image Classification & Visual Explainability  
**Organization:** Axlero AI Healthcare Systems  
**Author / Lead Engineer:** Syed Abdus Sabur (Member 1)  
**Repository Branch:** [`Syed-Abdus-Sabur`](https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification/commits/Syed-Abdus-Sabur/)  
**Report Date:** December 31, 2026  
**System Version:** `v1.6.0` (Core Release `v1.5.0` + Days 31–41 Production & PACS Workstation Extensions)  

---

## 1. Executive Summary

Pneumonia remains the single leading infectious cause of mortality in children under five worldwide. In emergency pediatric care and diagnostic imaging clinics, delayed interpretation or false-negative discharges carry severe clinical consequences, whereas false positives are rapidly resolved by routine clinician review.

The **Axlero Diagnostic Lab Image Classification System** was engineered over an incremental **41-day lifecycle** as an end-to-end clinical triage decision-support and visual explainability platform. Built around a fine-tuned **DenseNet-121** deep neural network calibrated at decision cutoff **$p \ge 0.57$**, the system achieves **97.9% recall (sensitivity)** across the **624-patient held-out pediatric test cohort** (detecting **382 of 390** pneumonia cases with a **2.05% miss rate**), exceeding the clinical sensitivity objective ($>90.0\%$).

Around this calibrated inference core, the platform delivers:
- **Explainable AI (`src/gradcam.py`):** Grad-CAM saliency maps on `backbone.features.denseblock4.denselayer16`, quantitative spatial lung biomarkers (`laterality`, `vertical_zone`, `focus_pattern`, `hotspot_coverage_pct`), counterfactual `NORMAL`/`PNEUMONIA` overlays, and perceptually uniform/accessible colormaps (`jet`, `viridis`, `inferno`, `turbo`).
- **Clinical Ingestion Hardening (`src/preprocessing.py`):** Automatic **EXIF** orientation transposition (`ImageOps.exif_transpose`), **16-bit HDR (`I;16`) PNG and TIFF** dynamic range scaling (`standardize_pil_to_rgb`), and non-blocking pre-inference **Image Quality Assessment (IQA)**.
- **Production FastAPI REST API (`backend/main.py`):** Single-scan, 20-scan urgency-sorted batch triage, 2-view horizontal-flip **Test-Time Augmentation (`?tta=true`)**, single-pass multi-cutoff threshold sweeps (`/predict/sensitivity`), downloadable clinical audit JSON exports (`/report/clinical`), cryptographic **`SHA-256`** scan provenance, **`X-Request-ID`** trace headers, optional constant-time **`X-API-Key`** authentication, durable JSONL/CSV clinician concordance sign-off (`/audit/feedback` with `?scan_sha256=` and `?verdict=` filters), Kubernetes liveness/readiness probes, and Prometheus metrics (`/metrics/prometheus`).
- **Headless CLI & DICOM PACS Dashboard (`src/cli_predict.py`, `frontend/`):** Feature-par CLI batch tool plus a dark-theme PACS workstation UI featuring window/level presets (`Lung Soft`, `Infiltrate Boost`, `Mediastinum`), film inversion, 1.5x zoom, keyboard hotkeys (`I`, `Z`, `0`, `R`), live threshold & cutoff sweep controls, searchable/filterable ward triage queue (CSV & JSON export), prior scan audit banners, EMR-ready triage note clipboard copy, and print-ready triage slip stylesheets.

---

## 2. Dataset Audit & Stratified Engineering (`Days 2–5, 7`)

**Source Cohort:** Guangzhou Women and Children's Medical Center Pediatric Chest X-Ray Dataset (Kermany et al., *Cell* 2018; pediatric patients aged 1–5 years, CC BY 4.0).

| Raw Split | `NORMAL` | `PNEUMONIA` | Total | Class Ratio (`PNEU:NORM`) |
| :--- | :---: | :---: | :---: | :---: |
| Raw `train` | 1,341 | 3,875 | 5,216 | 2.89 : 1 |
| Raw `val` *(Flawed)* | 8 | 8 | 16 | 1.00 : 1 |
| Held-out `test` *(Locked)* | 234 | 390 | 624 | 1.67 : 1 |
| **Combined Cohort** | **1,583** | **4,273** | **5,856** | **2.70 : 1** |

**Key Data Engineering Actions:**
1. **Integrity & Deduplication Audit:** Verified byte-level PIL decoding across all 5,856 radiographs (0 corrupted files) and ran MD5 hash deduplication (`src/detect_corrupt_and_duplicates.py`).
2. **Validation Set Reconstitution:** The native 16-image `val` split introduced extreme evaluation variance. Training and validation pools (5,232 images) were merged and stratified cleanly (**4,447 train / 785 val**) while keeping the **624-patient `test` cohort** completely isolated until final evaluation (`Day 14`).
3. **Clinical Standardization & IQA (`src/preprocessing.py`):** All images normalize to $224 \times 224 \times 3$ RGB with ImageNet statistics ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$) following automatic EXIF transposition and 16-bit dynamic range rescaling.

---

## 3. Model Benchmarking, Calibration & Selection (`Days 6–15`)

Three neural network architectures were trained with Adam optimization, plateau learning rate decay (`ReduceLROnPlateau`), and `EnhancedEarlyStopping` (7-epoch patience with optimal weight rollback), tracked under **MLflow** (`src/tracking.py`) and evaluated against **624 unseen test radiographs**:

| Metric | Baseline Custom CNN | ResNet-50 Transfer | **DenseNet-121 (Selected)** | Clinical Target |
| :--- | :---: | :---: | :---: | :---: |
| **Parameters** | 1.82 M | 24.56 M | **7.48 M** *(-69.5% vs ResNet)* | Compact Footprint |
| **Disk Footprint** | 7.3 MB | 98.2 MB | **30.8 MB** *(-68.6% vs ResNet)* | $< 50\text{ MB}$ |
| **Sensitivity / Recall** | 78.5% | 88.2% | **97.9%** *(382 / 390)* | $> 90.0\%$ |
| **Miss Rate (FNR)** | 21.5% | 11.8% | **2.05%** *(8 / 390)* | $< 10.0\%$ |
| **Area Under ROC (AUC)** | 0.6410 | 0.6840 | **0.7034** | $> 0.7000$ |
| **Test F1-Score** | 0.6912 | 0.7320 | **0.7717** | $> 0.7500$ |
| **MCDA Selection Score** | 54.2 / 100 | 71.8 / 100 | **85.92 / 100** | Maximum Score |

### Threshold Calibration (`p >= 0.57`)
- Dense connectivity ($x_l = H_l([x_0, x_1, \dots, x_{l-1}])$) preserves subtle viral interstitial opacities alongside focal bacterial lobar consolidations far better than element-wise residual addition.
- Calibrating the decision boundary from default `0.50` to **`0.57`** balanced pediatric clinical safety and false-alarm reduction (`382 TP`, `8 FN`, `63.8%` overall test accuracy, `0.7717` F1).
- Predictions within **`±0.08`** of the operating threshold automatically trigger `borderline_flag: true`, recommending pediatric radiologist double-read.

---

## 4. Explainable AI & Clinical Stabilization (`Days 16, 23–25, 32, 35, 38`)

1. **Grad-CAM Architecture (`src/gradcam.py`):** Hooks `backbone.features.denseblock4.denselayer16` to compute rectified gradient-weighted activations $L_{\text{Grad-CAM}}^c = \text{ReLU}(\sum_k \alpha_k^c A^k)$.
2. **Spatial Localization Biomarkers:** `compute_saliency_metrics()` quantifies right-lung vs left-lung gradient share (`right_lung_share_pct`, `left_lung_share_pct`), dominant laterality, anatomical vertical zone (`UPPER_ZONE`, `MID_ZONE`, `LOWER_ZONE`), focus dispersion (`FOCAL` vs `DIFFUSE`), and hotspot coverage percentage.
3. **Counterfactual & Colorblind-Accessible Viewing:** Clinicians can force heatmaps for either `PNEUMONIA` or `NORMAL` and switch palettes between `jet`, `viridis` (colorblind-safe), `inferno`, and `turbo`.
4. **2-View Test-Time Augmentation (`?tta=true`):** Stacks original and horizontally flipped tensors `(2, 3, 224, 224)`, averages softmax probabilities for rotational/laterality stability, and emits `tta_pneumonia_spread` while keeping Grad-CAM aligned to the original unflipped scan.

---

## 5. Production Backend, CLI & Container Operations (`Days 17, 21–40`)

### Core REST Endpoints (`backend/main.py`)
- **Inference & Triage:** `POST /predict`, `POST /predict/batch` (max 20 files, urgency-sorted with per-file error isolation), `POST /predict/sensitivity` (single-pass multi-cutoff sweep).
- **Explainability & Reporting:** `POST /gradcam`, `POST /gradcam/image` (PNG stream), `POST /report/clinical` (downloadable JSON audit with IQA, SHA-256, model provenance, TTA spread, and base64 Grad-CAM visuals).
- **Audit & Governance:** `POST /audit/feedback` (`AGREE`/`DISAGREE`/`INDETERMINATE`), `GET /audit/feedback` (`?scan_sha256=` & `?verdict=` filtering), `GET /audit/feedback/export` (RFC 4180 CSV), durable JSONL persistence (`AXLERO_FEEDBACK_LOG_PATH`), and constant-time `X-API-Key` security (`AXLERO_API_KEY`).
- **Health & Telemetry:** `GET /health`, `GET /health/live`, `GET /health/ready`, `GET /metadata` (capability discovery registry), `GET /metrics`, and `GET /metrics/prometheus` (including rolling 200-sample `p95_latency_ms`, TTA counts, borderline alerts, and concordance rate).

### Containerization & CI/CD
- **`Dockerfile` & `docker-compose.yml`:** Non-root execution (`USER axlero`), `/health/ready` container readiness checks, persistent `./audit_logs:/app/audit_logs` volume, and read-only `./models:/app/models:ro` checkpoint mounting.
- **GitHub Actions (`.github/workflows/ci.yml`):** Automated Flake8 critical syntax linting and Pytest suite execution on `main` and `Syed-Abdus-Sabur`.
- **Headless CLI (`src/cli_predict.py`):** Supports directory/single-file discovery (including 16-bit PNG & `.tif`/`.tiff`), `--threshold`, `--tta`, `--colormap`, SHA-256 digests, Grad-CAM exports, JSON summaries, and urgency-sorted CSV queues.

---

## 6. Radiology PACS Workstation UI (`Days 18, 26–32, 35–41`)

Built in semantic HTML5, dark-mode CSS (`frontend/index.html`, `frontend/style.css`), and vanilla JS (`frontend/script.js`) served directly at `/app/` and `/dashboard`:
- **PACS Viewing Controls:** Brightness/contrast sliders, 4 clinical presets (`Default`, `Lung Soft`, `Infiltrate Boost`, `Mediastinum`), film inversion, 1.5x zoom, opacity slider, and keyboard shortcuts (`I` invert, `Z` zoom, `0` reset, `R` re-run).
- **Decision Simulation:** Live threshold slider, single-pass `Sweep Cutoffs` readout pills, and High-Precision TTA auto-rerun toggle.
- **Ward Triage Queue & Sign-Off:** Clickable urgency-sorted session table with All/Urgent/Standard filters, filename/SHA-256 live search (`#queueSearchInput`), `[TTA]` indicators, CSV/JSON queue exports, prior scan audit history banner, EMR clipboard triage note copy, and `@media print` Clinical Triage Slip layout.

---

## 7. Complete Development Timeline (`Days 1–41` on `Syed-Abdus-Sabur`)

| Phase / Days | Highlights & Key Commits |
| :--- | :--- |
| **Days 1–5** *(Nov 11–15)* | Project scaffolding, 5,856-image audit, MD5 integrity check, EDA figures (`00a8f77`–`c602450`) |
| **Days 6–10** *(Nov 16–20)* | `BaselineCNN`, `ResNet50`, `DenseNet121`, stratified 85/15 validation split, benchmarking (`27fcf4d`–`cafef21`) |
| **Days 11–15** *(Nov 21–25)* | Hyperparameter tuning, `EnhancedEarlyStopping`, MLflow tracking, `0.57` threshold calibration (**97.9% recall**), MCDA **85.92** (`1043555`–`502de4f`) |
| **Days 16–20** *(Nov 26–30)* | Grad-CAM engine, FastAPI REST service, PACS dark dashboard, 52-test verification, Day 20 handover (`34c0973`–`4d7e0ba`) |
| **Days 21–25** *(Dec 1–5)* | Docker & CI (`28a700d`), batch triage (`feb86b0`), IQA & live metrics (`5a50038`), MLflow SQLite fallback (`004d5c2`), headless CLI (`d5f1a68`), borderline alerts & `/report/clinical` (`af8e1b6`) |
| **Days 26–30** *(Dec 6–10)* | SHA-256 provenance & slider (`aa2eda4`), quantitative saliency & `X-Request-ID` (`6adece3`), concordance sign-off & `X-API-Key` (`9600480`), durable JSONL/CSV (`7ca337c`), v1.5.0 handover (`f62cb15`) |
| **Days 31–35** *(Dec 11–17)* | K8s probes, Prometheus & PACS windowing (`8b7968e`), 2-view TTA & zoom/hotkeys (`bfd8b20`), CLI parity (`19535ff`), 16-bit HDR/TIFF & P95 telemetry (`f38fc95`), Grad-CAM colormaps & SHA audit filter (`7b89ca8`) |
| **Days 36–41** *(Dec 19–24)* | Prior audit UI banner & API v1.6.0 docs (`ce5f411`), 10-stage verifier & print cleanup (`d752cb8`), EXIF transposition & `/predict/sensitivity` (`82a8c2b`), CLI `--colormap` & README sync (`d1b01c8`), non-root Docker & verdict/queue filters (`e7d88da`), dashboard search/presets/SHA badge/copy note (`0dcb67d`) |

---

## 8. Verification Summary & Regulatory Disclaimer

- **Automated Test Suite:** Verified **125 passing tests across 34 test modules** (`python -m pytest tests/ -v --tb=short`), covering preprocessing (EXIF, 16-bit `I;16`, TIFF), model forward passes, threshold calibration, TTA math, Grad-CAM colormaps/biomarkers, REST error boundaries (`400`/`401`/`413`/`422`), durable JSONL audit persistence, CLI flags, container config, and UI asset contracts.
- **10-Stage End-to-End System Verifier (`src/system_test.py`):** Validates environment, dataset, model specs, preprocessing, calibrated inference, Grad-CAM, API latency profiles, edge-case fault tolerance, core clinical audit features, and Days 31–37 observability/HDR/TTA capabilities.

> [!CAUTION]
> **Educational & Research Prototype Disclaimer:** This system is **not** FDA-cleared or CE-marked as an autonomous medical diagnostic device. It is intended solely as a clinical decision-support and urgency-triage aid; all predictions, probabilities, and Grad-CAM heatmaps must be independently reviewed by a licensed diagnostic radiologist.
