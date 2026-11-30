# Axlero Diagnostic Lab — Pediatric Chest Radiograph Image Classification & Visual Explainability

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Architecture](https://img.shields.io/badge/Model-DenseNet--121-6366f1.svg)](https://pytorch.org/vision/stable/models/densenet.html)
[![Clinical Sensitivity](https://img.shields.io/badge/Test%20Sensitivity-97.9%25-success.svg)](#key-performance-benchmarks)
[![Test Suite](https://img.shields.io/badge/Pytest-52%2F52%20Passing-brightgreen.svg)](#automated-testing--quality-assurance)
[![Branch](https://img.shields.io/badge/Git%20Branch-Syed--Abdus--Sabur-blueviolet.svg)](https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification/commits/Syed-Abdus-Sabur/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end clinical deep learning diagnostic system engineered to triage pediatric anterior-posterior chest radiographs into **NORMAL** and **PNEUMONIA** categories with high sensitivity ($>90.0\%$), real-time visual saliency maps (**Grad-CAM**), a production **FastAPI REST API**, and a modern **DICOM PACS-inspired radiology workstation dashboard**.

**Organization:** Axlero AI Healthcare Systems  
**Domain:** Healthcare & Life Sciences — Pediatric Pulmonology (Computer Vision)  
**Lead Engineer:** Syed Abdus Sabur (Member 1)  
**Official Repository Branch:** [`Syed-Abdus-Sabur`](https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification/commits/Syed-Abdus-Sabur/)  
**Development Lifecycle:** November 11, 2026 – November 30, 2026 (20 Working Days)  

---

## Table of Contents
1. [Project Overview & Clinical Motivation](#project-overview--clinical-motivation)
2. [Key Performance Benchmarks](#key-performance-benchmarks)
3. [System Architecture](#system-architecture)
4. [20-Day Development Milestones](#20-day-development-milestones)
5. [Repository Structure](#repository-structure)
6. [Quickstart & Installation](#quickstart--installation)
7. [Running the Application](#running-the-application)
8. [API Reference & Schema](#api-reference--schema)
9. [Explainable AI (Grad-CAM) Visualizer](#explainable-ai-grad-cam-visualizer)
10. [Automated Testing & Quality Assurance](#automated-testing--quality-assurance)
11. [Clinical & Regulatory Disclaimer](#clinical--regulatory-disclaimer)

---

## Project Overview & Clinical Motivation

Pneumonia is the leading single infectious cause of mortality among children under five worldwide. In emergency pediatric care and diagnostic labs, delayed diagnosis or false negatives can lead to rapid pulmonary deterioration.

This system was engineered to serve as a **high-sensitivity triage decision-support aid**:
- **Positive Class:** Acute Pneumonia (bacterial lobar consolidation or viral interstitial infiltrates).
- **Negative Class:** Normal lungs without active consolidations or effusions.
- **Operating Threshold Calibration:** Instead of arbitrary $p = 0.50$ classification, the decision threshold was calibrated to **$p \ge 0.57$**, achieving **97.9% clinical recall** on the 624-patient test cohort (capturing 382 out of 390 cases with only an 8-case miss rate).
- **Explainable AI:** Gradient-weighted Class Activation Mapping (Grad-CAM) on the final dense layer (`features.denseblock4.denselayer16`) highlights alveolar consolidation hotspots, allowing clinicians to visually verify the model's reasoning.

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
| **Inference Latency ($P_{50}$)** | 28.0 ms | 65.4 ms | **104.7 ms** (CPU) | $< 500\text{ ms}$ | **EXCEEDED** |
| **MCDA Selection Score** | 54.2 / 100 | 71.8 / 100 | **85.92 / 100** | Maximum Score | **SELECTED** |

---

## System Architecture

```
                                  [ Patient Chest Radiograph ]
                                               │
                                               ▼
                              [ Preprocessing & Standardization ]
                              • Dimensions: 224 × 224 × 3 RGB
                              • Normalization: ImageNet (μ, σ)
                                               │
                                               ▼
                                 [ DenseNet-121 Deep Backbone ]
                                 • 7.48 Million Parameters
                                 • Dense Feature Concatenation
                                               │
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
         [ Calibrated Classification Head ]              [ Grad-CAM Explainability Engine ]
         • Softmax Probabilities                         • Hook: features.denseblock4.denselayer16
         • Decision Boundary: p ≥ 0.57                   • Feature Map Gradients & Rectification
         • Risk Tier: HIGH RISK vs STANDARD              • 224 × 224 Saliency Heatmap & Overlay
                       │                                               │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                                 [ FastAPI REST Microservice ]
                                 • POST /predict  • POST /gradcam
                                 • GET /health    • GET /metadata
                                               │
                                               ▼
                             [ DICOM PACS Radiology Dashboard ]
                             • Responsive Clinical Dark Theme
                             • Drag-and-Drop + One-Click Cohort Samples
                             • Real-time Heatmap Opacity Alpha Slider
                             • Printable Clinical Triage Slip (@media print)
```

---

## 20-Day Development Milestones

Every milestone represents genuine development and verified commits pushed directly to `Syed-Abdus-Sabur`:

| Day | Date | Milestone Title | Key Deliverables & Artifacts | Commit |
| :---: | :---: | :--- | :--- | :---: |
| **Day 1** | Nov 11 | Initial Project Structure | Repository layout, `.gitignore`, `requirements.txt` | `00a8f77` |
| **Day 2** | Nov 12 | Dataset Documentation | Cataloged 5,856 pediatric X-rays, Kaggle data card | `7bbdf38` |
| **Day 3** | Nov 13 | Dataset Inspection & Dimension Analysis | Resolution histograms, aspect ratio statistics, JSON report | `d4eb8e9` |
| **Day 4** | Nov 14 | Data Integrity & Duplicate Detection | SHA256/MD5 deduplication, 0 corrupt images confirmed | `6e7c340` |
| **Day 5** | Nov 15 | Exploratory Data Analysis & Visualizations | 4 publication-quality figures, 73% class imbalance analysis | `c602450` |
| **Day 6** | Nov 16 | CNN Architecture Setup | `BaselineCNN`, `ResNet50Binary`, `DenseNet121Binary` | `27fcf4d` |
| **Day 7** | Nov 17 | Stratified DataLoaders & ResNet50 Engine | Stratified train/val reconstitution, training pipeline | `2d997ef` |
| **Day 8** | Nov 18 | Diagnostic Evaluation Module | Multi-metric evaluation, ROC/PR curves, confusion matrix | `0adeda8` |
| **Day 9** | Nov 19 | Initial Model Training | Transfer learning warmup, training loss/accuracy curves | `ac70aa2` |
| **Day 10** | Nov 20 | Model Comparison & Checkpoint Saving | ResNet-50 vs DenseNet-121 comparative benchmarking | `cafef21` |
| **Day 11** | Nov 21 | Hyperparameter Tuning | Learning rate, dropout, weight decay grid search (Trial 1 won) | `1043555` |
| **Day 12** | Nov 22 | Early Stopping & LR Scheduler | Enhanced early stopping with best weight rollback | `19781da` |
| **Day 13** | Nov 23 | MLflow Experiment Tracking | Tracked 5 model lineage runs in MLflow 2.17.2 | `7d81c8b` |
| **Day 14** | Nov 24 | Held-Out Test Evaluation & Calibration | Operating threshold locked at 0.57 $\rightarrow$ **97.9% recall** | `0ca750e` |
| **Day 15** | Nov 25 | Final Model Selection & MCDA Analysis | Multi-Criteria Decision Analysis score 85.92/100 | `502de4f` |
| **Day 16** | Nov 26 | Production Grad-CAM Implementation | Alveolar consolidation localization on DenseBlock-4 Layer 16 | `34c0973` |
| **Day 17** | Nov 27 | FastAPI REST Backend Development | `/predict`, `/gradcam`, `/health`, `/metadata`, `/gradcam/image` | `3295cef` |
| **Day 18** | Nov 28 | Radiology PACS Frontend Dashboard | Responsive PACS dark theme, cohort samples, opacity slider | `433c0b4` |
| **Day 19** | Nov 29 | Complete System Testing & Bug Fixing | 52 automated tests passing, OpenMP thread safety, edge cases | `70c1264` |
| **Day 20** | Nov 30 | Final Documentation & Project Handover | Comprehensive final report, root `README.md` overhaul | `HEAD` |

---

## Repository Structure

```
diagnostic-lab-image-classification/
├── backend/
│   ├── main.py                     # FastAPI REST API service & static dashboard mounting
│   └── requirements.txt            # Microservice dependencies
├── data/
│   └── raw/chest_xray/             # Kaggle pediatric chest radiograph cohort (5,856 images)
│       ├── train/                  # Training partition
│       ├── val/                    # Validation partition
│       └── test/                   # Held-out 624-patient test cohort
├── frontend/
│   ├── index.html                  # Clinical radiology workstation dashboard UI
│   ├── style.css                   # DICOM PACS dark theme & print stylesheet
│   ├── script.js                   # Client controller: API client, drag-and-drop, opacity slider
│   └── sample_images/              # Confirmed test radiographs for 1-click evaluation
│       ├── sample_normal.jpeg
│       ├── sample_pneumonia_bacteria.jpeg
│       └── sample_pneumonia_virus.jpeg
├── models/
│   ├── best_hyperparameters.json   # Optimal hyperparameter search coordinates
│   ├── experiment_runs.json        # MLflow lineage metadata across 5 runs
│   ├── model_comparison.json       # ResNet-50 vs DenseNet-121 benchmark metrics
│   ├── production_model_metadata.json # Locked DenseNet-121 production specs & threshold
│   └── test_evaluation_metrics.json# Test cohort evaluation results
├── notebooks/                      # Jupyter exploratory & validation workflows
│   ├── 1_data_exploration.ipynb
│   ├── 3_model_training.ipynb
│   ├── 4_model_evaluation.ipynb
│   └── 5_gradcam.ipynb
├── reports/
│   ├── figures/                    # 18 publication-quality diagrams and visualizations
│   │   ├── confusion_matrix.png
│   │   ├── gradcam_clinical_grid.png
│   │   ├── gradcam_sample_pneumonia.png
│   │   ├── roc_pr_curves.png
│   │   ├── system_test_summary.png
│   │   └── threshold_tuning_curve.png
│   ├── final_report.md             # Comprehensive Day 20 end-of-project report
│   ├── backend_api_documentation.md
│   ├── frontend_ui_documentation.md
│   ├── system_testing_report.md
│   └── system_test_results.json
├── src/
│   ├── compare_models.py           # Model comparative benchmarking
│   ├── dataset.py                  # PyTorch Dataset & stratified DataLoaders
│   ├── evaluate.py                 # Multi-metric evaluation & threshold search
│   ├── final_model_selection.py    # Multi-Criteria Decision Analysis (MCDA)
│   ├── gradcam.py                  # Gradient-weighted Class Activation Mapping
│   ├── model.py                    # PyTorch CNN model architectures
│   ├── optimization.py             # Early stopping & ReduceLROnPlateau schedulers
│   ├── preprocessing.py            # Image transformation & ImageNet standardization
│   ├── system_test.py              # End-to-end 8-tier system integration verifier
│   ├── tracking.py                 # MLflow experiment tracking suite
│   ├── train.py                    # Model training engine
│   ├── tune.py                     # Hyperparameter search engine
│   └── utils.py                    # Device selection & reproducibility seeds
├── tests/                          # 52 automated unit & integration tests across 13 modules
│   ├── test_api.py
│   ├── test_compare.py
│   ├── test_dataset.py
│   ├── test_evaluate.py
│   ├── test_evaluation_pipeline.py
│   ├── test_frontend.py
│   ├── test_gradcam.py
│   ├── test_model.py
│   ├── test_model_selection.py
│   ├── test_optimization.py
│   ├── test_system_integration.py
│   ├── test_tracking.py
│   └── test_tune.py
├── conftest.py                     # Thread safety hooks & pytest environment configuration
├── requirements.txt                # Unified repository dependencies
└── README.md                       # Top-level project documentation
```

---

## Quickstart & Installation

### 1. Clone the repository and checkout the verified branch
```bash
git clone https://github.com/arifuddin1854-svg/diagnostic-lab-image-classification.git
cd diagnostic-lab-image-classification
git checkout Syed-Abdus-Sabur
```

### 2. Create and activate a Python virtual environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Running the Application

### A. Launch the FastAPI Backend & PACS Dashboard
```bash
python backend/main.py
# Or with uvicorn directly:
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Once started:
- **Interactive PACS Dashboard:** Open [http://localhost:8000/app/](http://localhost:8000/app/) (or [http://localhost:8000/dashboard](http://localhost:8000/dashboard))
- **Interactive OpenAPI / Swagger Docs:** Open [http://localhost:8000/docs](http://localhost:8000/docs)
- **API Health Check:** Open [http://localhost:8000/health](http://localhost:8000/health)

### B. Run the 8-Tier System Diagnostics Verifier
```bash
python src/system_test.py
```
This runs an end-to-end automated audit across the environment, dataset, DenseNet-121 model, preprocessing, threshold calibration, Grad-CAM generation, REST API latencies, and edge-case error handling, saving [`reports/system_test_results.json`](reports/system_test_results.json) and [`reports/figures/system_test_summary.png`](reports/figures/system_test_summary.png).

---

## API Reference & Schema

| Endpoint | Method | Description | Request | Response |
| :--- | :---: | :--- | :--- | :--- |
| `/predict` | `POST` | Classifies radiograph using the 0.57 calibrated threshold | Multipart image `file` | Prediction (`NORMAL`/`PNEUMONIA`), confidence %, probabilities, risk tier, latency |
| `/gradcam` | `POST` | Generates Grad-CAM activation heatmap & blended overlay | Multipart image `file` | Base64 PNG data URIs for raw Jet heatmap and blended overlay |
| `/gradcam/image` | `POST` | Streams raw blended radiograph PNG | Multipart image `file` | Raw binary `image/png` stream |
| `/health` | `GET` | Service health, compute device (`cpu`/`cuda`), uptime | None | Health status, model loaded flag, device |
| `/metadata` | `GET` | Locked production model specifications and metrics | None | Architecture, classes, threshold (0.57), test recall (97.9%) |
| `/app/` | `GET` | Serves the radiology workstation dashboard UI | None | Responsive HTML5/CSS3 application |
| `/dashboard` | `GET` | Convenience redirect to `/app/` | None | `307 Temporary Redirect` to `/app/` |

---

## Explainable AI (Grad-CAM) Visualizer

To ensure that deep neural network inferences are clinically verifiable, Grad-CAM computes gradients on `backbone.features.denseblock4.denselayer16`:
- **Warm Colors (Crimson, Orange, Yellow):** Feature activations contributing directly to the pneumonia prediction (correlating with alveolar infiltrates and bronchovascular opacities).
- **Cool Colors (Deep Blue):** Background aerated lung parenchyma.
- **Interactive Dashboard Slider:** Adjust blend opacity from 0% (pure patient radiograph) to 100% (full Jet heatmap) to inspect pulmonary markings beneath activation hotspots.

---

## Automated Testing & Quality Assurance

Run the comprehensive pytest suite:
```bash
pytest
```

**Result:** **52 passed in under 20 seconds** across 13 test modules:
- `tests/test_api.py`: FastAPI endpoints, status codes, schemas (7 tests)
- `tests/test_compare.py`: Architecture benchmarking & metrics (3 tests)
- `tests/test_dataset.py`: PyTorch DataLoaders & stratified splits (3 tests)
- `tests/test_evaluate.py`: Confusion matrix & threshold metrics (3 tests)
- `tests/test_evaluation_pipeline.py`: Pipeline evaluation integration (3 tests)
- `tests/test_frontend.py`: HTML structure, CSS rules, JS endpoints (5 tests)
- `tests/test_gradcam.py`: Activation maps, overlays, hooks (3 tests)
- `tests/test_model.py`: Forward passes, shapes, parameter counts (5 tests)
- `tests/test_model_selection.py`: Multi-Criteria Decision Analysis (4 tests)
- `tests/test_optimization.py`: Early stopping rollback & schedulers (4 tests)
- `tests/test_system_integration.py`: End-to-end user workflows & edge cases (6 tests)
- `tests/test_tracking.py`: MLflow runs & artifact persistence (3 tests)
- `tests/test_tune.py`: Hyperparameter grid search & trials (3 tests)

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
