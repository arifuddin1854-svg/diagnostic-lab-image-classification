# Day 32: Test-Time Augmentation (TTA) Stabilization & PACS Viewer Ergonomics

**Date:** 2026-12-14  
**Scope:** Batched 2-view horizontal-flip Test-Time Augmentation (`use_tta`), API spread telemetry, and client-side PACS zoom/keyboard shortcuts.

---

## 1. Test-Time Augmentation (TTA) Inference Architecture

Borderline chest radiographs positioned slightly off-center can exhibit minor logit sensitivity depending on thoracic orientation and lung field asymmetry. Day 32 introduces optional 2-view horizontal-flip TTA inside `classify_pil_image(pil_image, threshold, use_tta)` in `backend/main.py`:

1. **Single-Pass Standard Mode (`?tta=false`, default):** Runs standard 1x forward pass on `(1, 3, 224, 224)` with `tta_applied=False` and `tta_pneumonia_spread=0.0`.
2. **High-Precision TTA Mode (`?tta=true`):** Stacks original and `Image.FLIP_LEFT_RIGHT` tensors into a batched tensor of shape `(2, 3, 224, 224)`, runs a single batched `model(batch_tensor)` pass, averages both softmax class distributions (`prob_normal`, `prob_pneu`), and reports:
   - `tta_applied`: Boolean indicating whether multi-view averaging produced the triage probabilities.
   - `tta_pneumonia_spread`: Absolute probability divergence `|P_orig(PNEUMONIA) - P_flip(PNEUMONIA)|` rounded to 4 decimal places so clinicians can audit laterality sensitivity.
   - `input_tensor`: Retains the original `(1, 3, 224, 224)` tensor so anatomical Grad-CAM localization remains aligned to the unflipped chest orientation.

All triage endpoints (`POST /predict`, `POST /predict/batch`, `POST /gradcam`, `POST /report/clinical`) accept `?tta=true|false` and return TTA metadata consistently across JSON responses and downloadable clinical case audits.

---

## 2. PACS Viewer Zoom & Radiologist Keyboard Shortcuts

To streamline rapid diagnostic workstation review without server round-trips:

- **1.5x Radiograph Zoom (`#btnZoomToggle`):** Applies GPU-accelerated CSS `transform: scale(1.5)` via `.viewer-zoomed` inside the clipped `.viewer-container` viewport across both blended Grad-CAM overlays and standalone heatmaps.
- **Workstation Hotkeys (`frontend/script.js`):**
  - **`I`**: Toggles inverted film contrast display (`invert(100%)`).
  - **`0`**: Resets brightness (`100%`), contrast (`100%`), film inversion, and zoom (`1x`) in a single keystroke.
  - Events automatically ignore keystrokes while typing inside `<input>`, `<select>`, or `<textarea>` controls or when modifier keys (`Ctrl`/`Meta`/`Alt`) are held.

---

## 3. Verification Summary

Covered in `tests/test_tta_and_pacs_hotkeys.py`:
- Deterministic 2-view batched shape `(2, 3, 224, 224)` verification and exact softmax averaging / spread calculation.
- Live sample verification across `/predict`, `/predict/batch`, `/gradcam`, and `/report/clinical` with `?tta=true`.
- Structural verification of frontend DOM controls (`#ttaToggle`, `#btnZoomToggle`), CSS `.viewer-zoomed` scaling, TTA spread badge formatting, and `keydown` shortcut guards.
