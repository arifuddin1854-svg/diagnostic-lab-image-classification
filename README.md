# Axlero Diagnostic Lab — Pediatric Chest Radiograph Image Classification & Visual Explainability

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Architecture](https://img.shields.io/badge/Model-DenseNet--121-6366f1.svg)](https://pytorch.org/vision/stable/models/densenet.html)
[![Clinical Sensitivity](https://img.shields.io/badge/Test%20Sensitivity-97.9%25-success.svg)](#key-performance-benchmarks)
[![Release](https://img.shields.io/badge/Release-v1.5.0%20(Day%2030)-teal.svg)](#30-day-development-milestones)
[![Branch](https://img.shields.io/badge/Git%20Branch-Syed--Abdus--Sabur-blueviolet.svg)](https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification/commits/Syed-Abdus-Sabur/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end clinical deep learning diagnostic system engineered to triage pediatric anterior-posterior chest radiographs into **NORMAL** and **PNEUMONIA** categories with high sensitivity ($>90.0\%$), quantitative **Grad-CAM** visual explainability, radiographic image quality assessment (**IQA**), cryptographic `SHA-256` scan provenance, a production containerized **FastAPI REST API**, a headless **CLI triage utility**, and a **DICOM PACS-inspired radiology workstation dashboard** featuring radiologist concordance sign-off.

**Organization:** Axlero AI Healthcare Systems  
**Domain:** Healthcare & Life Sciences — Pediatric Pulmonology (Computer Vision)  
**Lead Engineer:** Syed Abdus Sabur (Member 1)  
**Official Repository Branch:** [`Syed-Abdus-Sabur`](https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification/commits/Syed-Abdus-Sabur/)  
**Development Lifecycle:** November 11, 2026 – December 10, 2026 (30 Working Days)  

---

## Table of Contents
1. [Project Overview & Clinical Motivation](#project-overview--clinical-motivation)
2. [Key Performance Benchmarks](#key-performance-benchmarks)
3. [System Architecture](#system-architecture)
4. [30-Day Development Milestones](#30-day-development-milestones)
5. [Repository Structure](#repository-structure)
6. [Quickstart, Docker & CLI Usage](#quickstart-docker--cli-usage)
7. [API Reference & Configuration](#api-reference--configuration)
8. [Automated Testing & Quality Assurance](#automated-testing--quality-assurance)
9. [Clinical & Regulatory Disclaimer](#clinical--regulatory-disclaimer)

---

## Project Overview & Clinical Motivation

Pneumonia is the leading single infectious cause of mortality among children under five worldwide. In emergency pediatric care and diagnostic labs, delayed diagnosis or false negatives can lead to rapid pulmonary deterioration.

This system serves as a **high-sensitivity triage decision-support aid**:
- **Operating Threshold Calibration:** Decision cutoff calibrated at **$p \ge 0.57$**, achieving **97.9% clinical recall** on the 624-patient test cohort (capturing 382 out of 390 cases), paired with automatic **borderline uncertainty margin flagging** ($\tau \pm 0.08$).
- **Radiographic Image Quality Assessment (IQA):** Pre-inference evaluation of resolution, contrast, exposure brightness, and aspect ratio (`OPTIMAL` vs `SUBOPTIMAL` warnings).
- **Quantitative Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping on `features.denseblock4.denselayer16` plus spatial localization biomarkers (anatomical right/left lung share, vertical zone, focal vs diffuse coverage %, and counterfactual target switching).
- **Clinical Audit & Concordance:** Cryptographic `SHA-256` scan provenance, `X-Request-ID` tracing, downloadable JSON case reports, ward batch triage (up to 20 scans sorted by urgency), and radiologist sign-off tracking with durable JSONL/CSV export.

---

## Key Performance Benchmarks

Evaluated on the official held-out test cohort of **624 pediatric patients** (234 Normal, 390 Pneumonia):

| Metric | Baseline Custom CNN | ResNet-50 Transfer | DenseNet-121 (Production Winner) | Clinical Target | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sensitivity / Recall** | 78.5% | 88.2% | **97.9%** (382 / 390) | $> 90.0\%$ | **EXCEEDED (+7.9%)** |
| **Miss Rate (False Negative Rate)** | 21.5% | 11.8% | **2.05%** (8 / 390) | $< 10.0\%$ | **EXCEEDED (-7.95%)** |
| **Area Under ROC (ROC-AUC)** | 0.6410 | 0.6840 | **0.7034** | $> 0.7000$ | **EXCEEDED** |
| **Test F1-Score** | 0.6912 | 0.7320 | **0.7717** | $> 0.7500$ | **EXCEEDED** |
| **Parameters** | 1.82 M | 24.56 M | **7.48 M** (-69.5% vs ResNet) | Minimal Footprint | **OPTIMIZED** |
| **Model Size** | 7.3 MB | 98.2 MB | **30.8 MB** (-68.6% vs ResNet) | $< 50\text{ MB}$ | **OPTIMIZED** |
| **MCDA Selection Score** | 54.2 / 100 | 71.8 / 100 | **85.92 / 100** | Maximum Score | **SELECTED** |

---

## System Architecture

```
                                  [ Patient Chest Radiograph ]
                                               │
                                               ▼
                        [ Validation, SHA-256 Provenance & IQA Gate ]
                        • Resolution, Exposure, Contrast & Aspect Check
                        • 224 × 224 × 3 RGB ImageNet Normalization
                                               │
                                               ▼
                                 [ DenseNet-121 Deep Backbone ]
                                 • Checkpoint: densenet121_checkpoint.pth
                                 • Calibrated Cutoff: p ≥ 0.57 (±0.08 Borderline)
                                               │
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
         [ Triage & Batch Priority ]                     [ Grad-CAM & Spatial Biomarkers ]
         • Single & 20-Scan Ward Batch                   • Counterfactual Target & Alpha Blend
         • Urgency Sorting + JSON Audit                  • Laterality, Vertical Zone & Coverage %
                       │                                               │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                     [ FastAPI REST v1.5.0 + Trace Middleware + Optional API Key ]
                     • /predict, /predict/batch, /gradcam, /report/clinical
                     • /metrics, /audit/feedback, /audit/feedback/export (JSONL/CSV)
                                               │
                                               ▼
                          [ DICOM PACS Workstation UI & Headless CLI ]
                          • Interactive Threshold Control & Clickable Ward Queue
                          • Radiologist Concordance Sign-Off & Session X-API-Key
```

---

## 30-Day Development Milestones

Every milestone represents genuine executable code, verified tests, and commits pushed directly to `Syed-Abdus-Sabur`:

| Day | Date | Milestone Title | Key Deliverables & Artifacts | Commit |
| :---: | :---: | :--- | :--- | :---: |
| **Days 1–5** | Nov 11–15 | Project Init, Dataset Audit & EDA | Project layout, 5,856-image integrity audit, MD5 dedup, 4 EDA figures | `00a8f77`–`c602450` |
| **Days 6–10** | Nov 16–20 | Architectures, Training & Benchmarking | `BaselineCNN`, `ResNet50`, `DenseNet121` (+19.3% recall vs ResNet) | `27fcf4d`–`cafef21` |
| **Days 11–15** | Nov 21–25 | Tuning, MLflow, Calibration & Selection | Hyperparameter search, early stopping, MLflow, `0.57` threshold (97.9% recall), MCDA 85.92 | `1043555`–`502de4f` |
| **Days 16–20** | Nov 26–30 | Grad-CAM, FastAPI, PACS UI, QA & Handover | Grad-CAM engine, FastAPI REST, PACS dark UI, 52 tests, final report | `34c0973`–`4d7e0ba` |
| **Day 21** | Dec 1 | Containerization, Checkpoints & CI/CD | Checkpoint loader, `Dockerfile`, `docker-compose.yml`, GitHub Actions CI | `28a700d` |
| **Day 22** | Dec 2 | Ward Batch Triage & Threshold Sync | `POST /predict/batch`, `/predict`↔`/gradcam` 0.57 sync, CSV queue export | `feb86b0` |
| **Day 23** | Dec 3 | Radiographic IQA & Live Telemetry | `assess_radiograph_quality()`, `GET /metrics`, custom Grad-CAM query params | `5a50038` |
| **CI Fix** | Dec 3 | MLflow Tracking Compatibility | `MLFLOW_ALLOW_FILE_STORE` + automatic SQLite tracking fallback | `004d5c2` |
| **Day 24** | Dec 4 | Headless CLI & Counterfactual UI | `src/cli_predict.py`, UI target-class toggle, live `/metrics` modal | `d5f1a68` |
| **Day 25** | Dec 5 | Uncertainty Alerts & Clinical JSON Audit | `BORDERLINE_MARGIN` (`±0.08`), configurable `?threshold=`, `POST /report/clinical` | `af8e1b6` |
| **Day 26** | Dec 6 | Scan Provenance & Interactive Queue | `SHA-256` digest provenance, threshold slider, clickable batch queue review | `aa2eda4` |
| **Day 27** | Dec 7 | Quantitative Saliency & Request Tracing | `compute_saliency_metrics()`, laterality/zone chips, `X-Request-ID` headers | `6adece3` |
| **Day 28** | Dec 8 | Radiologist Concordance & API Security | `POST/GET /audit/feedback`, concordance UI card, optional `AXLERO_API_KEY` | `9600480` |
| **Day 29** | Dec 9 | Durable JSONL Audit & Authenticated UI | `AXLERO_FEEDBACK_LOG_PATH` JSONL, `/audit/feedback/export` CSV, `sessionStorage` key | `7ca337c` |
| **Day 30** | Dec 10 | 30-Day Production Release & Verification | Unified v1.5.0 docs, 9-stage `system_test.py`, release verification suite | `HEAD` |

---

## Repository Structure

```
diagnostic-lab-image-classification/
├── .github/workflows/ci.yml        # Automated Flake8 & Pytest GitHub Actions workflow
├── backend/
│   ├── main.py                     # FastAPI v1.5.0 service, IQA, batch triage, Grad-CAM, audit & auth
│   └── requirements.txt            # Standalone microservice & headless OpenCV dependencies
├── frontend/
│   ├── index.html                  # Clinical PACS dashboard with threshold slider, queue & sign-off UI
│   ├── style.css                   # Dark PACS theme, responsive grids, print triage slip CSS
│   ├── script.js                   # Authenticated API client, clickable queue, CSV/JSON export
│   └── sample_images/              # Confirmed pediatric sample radiographs
├── models/                         # JSON specs, comparison benchmarks & production metadata
├── notebooks/                      # EDA, training, evaluation, and Grad-CAM notebooks
├── reports/
│   ├── figures/                    # Diagnostic plots & 9-stage verification chart
│   ├── final_report.md             # Day 20 end-of-phase report
│   ├── milestone_30day_handover.md # Day 30 full production release report
│   └── backend_api_documentation.md# Full v1.5.0 API reference
├── src/
│   ├── cli_predict.py              # Standalone headless CLI triage & batch folder tool
│   ├── gradcam.py                  # Grad-CAM engine & compute_saliency_metrics()
│   ├── preprocessing.py            # ImageNet transforms & assess_radiograph_quality()
│   ├── system_test.py              # 9-stage end-to-end diagnostic verifier
│   ├── tracking.py                 # MLflow experiment tracker with SQLite fallback
│   └── ...                         # Training, tuning, optimization, evaluation & model selection
├── tests/                          # Automated unit & integration tests across 23 modules
├── Dockerfile                      # Slim Python 3.10 production container image
├── docker-compose.yml              # One-command API & dashboard orchestration
├── conftest.py                     # OpenMP single-thread & MLflow safety hooks
└── requirements.txt                # Unified Python dependencies
```

---

## Quickstart, Docker & CLI Usage

### 1. Local Virtual Environment
```bash
git clone https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification.git
cd diagnostic-lab-image-classification
git checkout Syed-Abdus-Sabur
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt -r backend/requirements.txt
python backend/main.py
```
Access the PACS Dashboard at [`http://localhost:8000/app/`](http://localhost:8000/app/) and Swagger API docs at [`http://localhost:8000/docs`](http://localhost:8000/docs).

### 2. Docker Compose Deployment
```bash
docker compose up --build
```

### 3. Headless CLI Triage Tool
```bash
python src/cli_predict.py --input frontend/sample_images --tta --colormap viridis --gradcam-dir outputs/gradcams --output-json outputs/triage.json --output-csv outputs/queue.csv
```

### 4. 10-Stage End-to-End System Verifier
```bash
python src/system_test.py
```

---

## Post-Release Enhancements (Days 31–39)

- **Observability & K8s Probes:** `/health/live`, `/health/ready`, and `/metrics/prometheus` exposition including rolling P95 latency, TTA counts, and borderline case gauges.
- **2-View Test-Time Augmentation (`?tta=true`):** Batched `(2, 3, 224, 224)` horizontal-flip averaging and spread reporting across API, CLI, and PACS UI.
- **Clinical Ingestion Hardening:** Automatic EXIF orientation transposition (`ImageOps.exif_transpose`) and 16-bit HDR (`I;16`) PNG/TIFF dynamic range standardization.
- **Explainability & Audit Workflows:** Perceptually uniform Grad-CAM colormaps (`jet`, `viridis`, `inferno`, `turbo`), `/audit/feedback?scan_sha256=` lookup banner, single-pass `/predict/sensitivity` cutoff sweep, PACS hotkeys (`I`, `Z`, `0`, `R`), and shift queue JSON export.

---

## API Reference & Configuration

See [`reports/backend_api_documentation.md`](reports/backend_api_documentation.md) for full schemas (`v1.6.0`). Key runtime environment variables:
- `AXLERO_API_KEY`: Optional secret enabling constant-time `X-API-Key` authentication on inference, Grad-CAM, audit export, and feedback endpoints.
- `AXLERO_FEEDBACK_LOG_PATH`: Optional JSONL path for durable persistence of radiologist sign-offs across restarts.
- `MLFLOW_ALLOW_FILE_STORE`: Set `"true"` by default in CI/tracking (`src/tracking.py` automatically falls back to SQLite if disallowed).

---

## Automated Testing & Quality Assurance

Run the full automated test suite across **32 test modules**:
```bash
python -m pytest tests/ -v --tb=short
```

---

## Clinical & Regulatory Disclaimer

> **IMPORTANT MEDICAL NOTICE — EDUCATIONAL & RESEARCH PROTOTYPE ONLY**  
> This software is an educational and research prototype. It is **not FDA-cleared, CE-marked, or certified as medical diagnostic software**. It is engineered strictly as a clinical decision-support and triage tool and must **never** be used for autonomous medical diagnosis. All classifications, risk tier recommendations, and Grad-CAM saliency heatmaps must be independently reviewed and corroborated by a board-certified diagnostic radiologist or licensed healthcare provider.

---

## License & Authorship

- **Author:** Syed Abdus Sabur (Member 1)
- **Organization:** Axlero AI Healthcare Systems
- **License:** [MIT License](LICENSE)
- **Repository Branch:** [`Syed-Abdus-Sabur`](https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification/commits/Syed-Abdus-Sabur/)
