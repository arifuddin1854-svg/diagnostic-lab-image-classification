# Day 19: Complete System Testing & Bug Fixing Report

**Project:** Axlero Diagnostic Lab Image Classification  
**Task:** End-to-End System Integration Testing, QA Auditing & Fault-Tolerance Hardening  
**Author:** Syed Abdus Sabur (Member 1)  
**Branch:** `Syed-Abdus-Sabur`  
**Date:** November 29, 2026  
**Status:** Completed & Fully Passing  

---

## 1. Executive Summary

On Day 19, we executed comprehensive system testing and bug fixing across the complete diagnostic classification and explainability architecture. This phase validates the seamless integration between all pipeline tiers: data ingestion, preprocessing, DenseNet-121 inference, calibrated operating thresholding (\(p \ge 0.57\)), Grad-CAM saliency generation, FastAPI REST services, and the responsive radiology workstation dashboard.

All identified architectural deprecations and edge-case exceptions were systematically addressed and verified. The full automated pytest suite expanded to **52 tests across 13 test modules**, achieving **100% pass rate** in under 30 seconds.

```
+----------------------------------------------------------------------------------------------------+
|                      AXLERO DIAGNOSTIC LAB — DAY 19 SYSTEM AUDIT MATRIX                            |
+-----------------------------------+-----------------------------------+----------------------------+
| Component / Layer                 | Operational Scope                 | Verification Status        |
+-----------------------------------+-----------------------------------+----------------------------+
| 1. Runtime Environment            | Python 3.8.5, PyTorch 2.4.1 (CPU) | PASSED (Deterministic)     |
| 2. Dataset & Cohort Integrity     | 624 Test Cases + Sample Cohorts   | PASSED (Zero Corruption)   |
| 3. Model Architecture             | DenseNet-121 (7.48M parameters)   | PASSED (Specs Verified)    |
| 4. Preprocessing Pipeline         | 224x224 RGB ImageNet Norm         | PASSED (Valid Bounds)      |
| 5. Calibrated Clinical Triage     | Cutoff p >= 0.57 (97.9% Recall)   | PASSED (Enforced)          |
| 6. Grad-CAM Visual Explainability | DenseBlock-4 Layer 16 Gradients   | PASSED (Non-zero Saliency) |
| 7. FastAPI REST Services          | /predict, /gradcam, /app/ Static  | PASSED (P50: 104.7 ms)     |
| 8. Fault Tolerance & Edge Cases   | Corrupt, 0-byte, <32px, >15MB     | PASSED (100% Handled)      |
+-----------------------------------+-----------------------------------+----------------------------+
```

---

## 2. Bugs Identified & Remediations Applied

### Bug 1: Pydantic V2 Field Schema Deprecation Warnings
- **Symptom:** During pytest execution, 22 deprecation warnings were emitted: `PydanticDeprecatedSince20: Using extra keyword arguments on Field is deprecated and will be removed. Use json_schema_extra instead. (Extra keys: 'example').`
- **Root Cause:** In Pydantic V2, the V1 `example="..."` parameter on `pydantic.Field` is superseded by OpenAPI 3.1 `examples=[...]`.
- **Fix:** Refactored `HealthResponse`, `PredictionProbabilities`, `PredictionResponse`, and `GradCAMResponse` in `backend/main.py` to use `examples=[...]`.
- **Result:** Deprecation warnings eliminated; OpenAPI JSON schema remains fully compliant.

### Bug 2: Windows OpenMP Multi-Threading Concurrency Contention
- **Symptom:** In Windows environments when running deep convolutional backward passes back-to-back across 40+ tests in a single Python process, native OpenMP runtime libraries could occasionally experience memory access contention.
- **Root Cause:** Default multi-threaded OpenMP pool spawns threads per test function without cleaning up between dynamic module reloads.
- **Fix:** Introduced root `conftest.py` setting `os.environ["OMP_NUM_THREADS"] = "1"` and `torch.set_num_threads(1)` during automated test sessions.
- **Result:** Deterministic, rock-solid test execution across all 52 tests with zero memory violations.

### Bug 3: Edge Case Upload Validation Hardening
- **Symptom:** Unvalidated image uploads could trigger unhandled PIL or OpenCV exceptions when receiving malformed byte headers, zero-byte uploads, or non-radiograph dimensions.
- **Root Cause:** Lack of strict size, format, and dimension guards prior to tensor transformation.
- **Fix:** In `backend/main.py`, added multi-tier defensive guards in `validate_uploaded_image`:
  1. Empty payload check (\(len = 0 \rightarrow 400\text{ Bad Request}\))
  2. Maximum size ceiling (\(>15\text{ MB} \rightarrow 413\text{ Entity Too Large}\))
  3. Header verification via `Image.open().verify()`
  4. Minimum resolution threshold (\(<32 \times 32 \rightarrow 400\text{ Bad Request}\))
- **Result:** 100% of adversarial edge cases are intercepted with clear HTTP error messages.

---

## 3. End-to-End Diagnostic Audit Results

### A. Preprocessing & Normalization Sanity
- Input Radiograph Resolution: Resized from arbitrary dimensions to standard \(224 \times 224 \times 3\).
- Normalization: ImageNet channel means \([0.485, 0.456, 0.406]\) and standard deviations \([0.229, 0.224, 0.225]\).
- Tensor Validation: Tensor shape \((1, 3, 224, 224)\), `torch.float32`, all values finite (\(\text{NaN} = 0\), \(\pm\infty = 0\)).

### B. Clinical Inference & Operating Threshold
- Locked Decision Cutoff: \(p \ge 0.57\) on Pneumonia probability.
- Probability Normalization: Softmax guarantees \(\sum p_i = 1.000000 \pm 10^{-6}\).
- Pediatric Recall Target: $>90.0\%$ target met and exceeded at **97.9% test sensitivity** (detecting 382 out of 390 pneumonia cases).

### C. Explainable AI (Grad-CAM)
- Target Layer: `backbone.features.denseblock4.denselayer16` (highest-level semantic feature representations).
- Heatmap Bounds: Range strictly constrained to \([0.000, 1.000]\).
- Overlay Output: \(224 \times 224 \times 3\) uint8 RGB image blending raw Jet color map over patient radiograph.

### D. REST API Latency Profile (10 Sequential Calls)

| Metric | Measured Value | Clinical Target |
| :--- | :--- | :--- |
| **P50 (Median Latency)** | **104.7 ms** | $< 500\text{ ms}$ |
| **P95 Latency** | **107.8 ms** | $< 1000\text{ ms}$ |
| **Mean Latency** | **105.0 ms** | $< 500\text{ ms}$ |
| **Throughput (CPU)** | **9.5 req/sec** | $> 2\text{ req/sec}$ |
| **Error Rate** | **0.0% (0 / 10)** | $0.0\%$ |

---

## 4. Verification Suite Execution

The new end-to-end integration test suite was formalized in `tests/test_system_integration.py`:
- `test_end_to_end_radiograph_pipeline`: Complete image $\rightarrow$ tensor $\rightarrow$ model $\rightarrow$ triage $\rightarrow$ Grad-CAM flow.
- `test_api_predict_and_gradcam_flow`: Real radiograph API client upload, prediction, and base64 heatmap extraction.
- `test_calibrated_threshold_behavior`: Strict validation of the 0.57 cutoff.
- `test_fault_tolerance_edge_cases`: Empty, corrupted, tiny, and oversized file handling.
- `test_sequential_inference_stability`: Rapid back-to-back inference without memory degradation.
- `test_system_test_artifacts_exist`: Validation of machine-readable test reports.

### Diagnostic Visualizations
Generated 4-panel system verification dashboard at `reports/figures/system_test_summary.png`:
- Panel A: Pipeline Component Verification Status (100% Operational)
- Panel B: REST API Latency Profile Histogram (P50 & P95 bounds)
- Panel C: Calibrated Decision Threshold vs Clinical Sensitivity Curve
- Panel D: Edge Case Fault Tolerance Compliance Bar Chart
