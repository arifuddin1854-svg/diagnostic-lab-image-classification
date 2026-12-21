"""Production Standalone CLI Inference & Folder Triage Utility (Day 24)

Axlero Diagnostic Lab Image Classification
Supports headless triage across a single radiograph or directory of chest X-rays:
- Loads fine-tuned DenseNet-121 checkpoint (densenet121_checkpoint.pth) when present on disk,
  gracefully falling back to ImageNet initialization if checkpoints are absent.
- Applies calibrated clinical threshold (default p >= 0.57) for pneumonia sensitivity.
- Runs Radiographic Image Quality Assessment (IQA) per image.
- Optionally saves Grad-CAM overlays to disk (--gradcam-dir).
- Exports urgency-sorted JSON (--output-json) and CSV (--output-csv) triage queues.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

# Ensure single-thread safety on headless CPU environments
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from PIL import Image
import torch

from src.gradcam import GradCAM, compute_saliency_metrics, resolve_gradcam_colormap
from src.model import build_model, get_gradcam_target_layer
from src.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    assess_radiograph_quality,
    preprocess_pil_image,
    standardize_pil_to_rgb,
)
from src.utils import get_device

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
DEFAULT_CALIBRATED_THRESHOLD = 0.57


def discover_radiographs(input_path: Path) -> List[Path]:
    """Return sorted list of valid radiograph image paths from a file or directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]

    files = [
        p for p in sorted(input_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def load_cli_model(
    models_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, torch.device, str]:
    """Load production DenseNet-121 model from disk checkpoint if available."""
    resolved_device = device or get_device()
    resolved_models_dir = models_dir or (base_dir / "models")
    metadata_path = resolved_models_dir / "production_model_metadata.json"

    weights_filename = "densenet121_checkpoint.pth"
    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            weights_filename = meta.get("deployment_checkpoints", {}).get(
                "weights_filename", weights_filename
            )
        except Exception:
            pass

    checkpoint_path = resolved_models_dir / weights_filename
    model = build_model(
        architecture="densenet121",
        num_classes=2,
        pretrained=not checkpoint_path.exists(),
        freeze_backbone=True,
        dropout_rate=0.3,
    )

    weights_source = "imagenet_pretrained_fallback"
    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state_dict, strict=True)
            weights_source = weights_filename
        except Exception:
            model = build_model(
                architecture="densenet121",
                num_classes=2,
                pretrained=True,
                freeze_backbone=True,
                dropout_rate=0.3,
            )

    model = model.to(resolved_device)
    model.eval()
    return model, resolved_device, weights_source


def run_cli_triage(
    input_path: Path,
    threshold: float = DEFAULT_CALIBRATED_THRESHOLD,
    gradcam_dir: Optional[Path] = None,
    output_json: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    use_tta: bool = False,
    colormap: str = "jet",
) -> Dict[str, Any]:
    """Execute batch or single-file radiograph triage and return structured summary."""
    if not (0.05 <= threshold <= 0.95):
        raise ValueError(f"Threshold {threshold} must be within [0.05, 0.95].")
    cmap_name, cmap_code = resolve_gradcam_colormap(colormap)

    image_paths = discover_radiographs(input_path)
    if not image_paths:
        raise ValueError(f"No supported radiograph images found in: {input_path}")

    model, device, weights_source = load_cli_model(models_dir=models_dir)
    gradcam_engine: Optional[GradCAM] = None
    if gradcam_dir is not None:
        gradcam_dir.mkdir(parents=True, exist_ok=True)
        target_layer = get_gradcam_target_layer(model, architecture="densenet121")
        gradcam_engine = GradCAM(model=model, target_layer=target_layer)

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    t_start = time.perf_counter()

    try:
        for img_path in image_paths:
            t0 = time.perf_counter()
            try:
                scan_sha256 = hashlib.sha256(img_path.read_bytes()).hexdigest()
                with Image.open(img_path) as raw_img:
                    pil_img = standardize_pil_to_rgb(raw_img)
                quality = assess_radiograph_quality(pil_img)
                input_tensor = preprocess_pil_image(pil_img, DEFAULT_IMAGE_SIZE).to(device)

                if use_tta:
                    flipped_pil = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
                    flipped_tensor = preprocess_pil_image(flipped_pil, DEFAULT_IMAGE_SIZE).to(device)
                    batch_tensor = torch.cat([input_tensor, flipped_tensor], dim=0)
                    with torch.no_grad():
                        logits = model(batch_tensor)
                        batch_probs = torch.softmax(logits, dim=1).cpu().numpy()
                    prob_normal = float((batch_probs[0][0] + batch_probs[1][0]) / 2.0)
                    prob_pneu = float((batch_probs[0][1] + batch_probs[1][1]) / 2.0)
                    tta_spread = round(float(abs(batch_probs[0][1] - batch_probs[1][1])), 4)
                else:
                    with torch.no_grad():
                        logits = model(input_tensor)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    prob_normal = float(probs[0])
                    prob_pneu = float(probs[1])
                    tta_spread = 0.0

                is_pneumonia = prob_pneu >= threshold
                pred_label = "PNEUMONIA" if is_pneumonia else "NORMAL"
                pred_idx = 1 if is_pneumonia else 0
                conf = prob_pneu if is_pneumonia else prob_normal
                risk_tier = "HIGH RISK (URGENT REVIEW)" if is_pneumonia else "STANDARD TRIAGE"
                borderline_flag = abs(prob_pneu - threshold) <= 0.08

                gradcam_output_path: Optional[str] = None
                saliency_metrics: Optional[Dict[str, Any]] = None
                if gradcam_engine is not None and gradcam_dir is not None:
                    heatmap, _, _ = gradcam_engine.generate_heatmap(
                        input_tensor, target_class=pred_idx
                    )
                    saliency_metrics = compute_saliency_metrics(heatmap)
                    img_np = np.array(pil_img.resize(DEFAULT_IMAGE_SIZE))
                    overlay = gradcam_engine.overlay_heatmap(img_np, heatmap, colormap=cmap_code)
                    out_file = gradcam_dir / f"gradcam_{img_path.stem}.png"
                    cv2.imwrite(str(out_file), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                    gradcam_output_path = str(out_file)

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                results.append(
                    {
                        "filename": img_path.name,
                        "filepath": str(img_path),
                        "scan_sha256": scan_sha256,
                        "prediction": pred_label,
                        "risk_tier": risk_tier,
                        "confidence": round(conf, 4),
                        "prob_normal": round(prob_normal, 4),
                        "prob_pneumonia": round(prob_pneu, 4),
                        "calibrated_threshold": threshold,
                        "borderline_flag": borderline_flag,
                        "tta_applied": bool(use_tta),
                        "tta_pneumonia_spread": tta_spread,
                        "quality_status": quality["quality_status"],
                        "quality_warnings": quality["warnings"],
                        "saliency_metrics": saliency_metrics,
                        "gradcam_overlay_path": gradcam_output_path,
                        "inference_time_ms": latency_ms,
                    }
                )
            except Exception as exc:
                errors.append({"filepath": str(img_path), "error": str(exc)})
    finally:
        if gradcam_engine is not None:
            gradcam_engine.remove_hooks()

    # Sort urgently: HIGH RISK PNEUMONIA first, then descending pneumonia probability
    results.sort(
        key=lambda r: (r["prediction"] == "PNEUMONIA", r["prob_pneumonia"]),
        reverse=True,
    )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    high_risk_count = sum(1 for r in results if r["prediction"] == "PNEUMONIA")
    summary: Dict[str, Any] = {
        "weights_source": weights_source,
        "compute_device": str(device),
        "calibrated_threshold": threshold,
        "tta_enabled": bool(use_tta),
        "gradcam_colormap": cmap_name,
        "total_discovered": len(image_paths),
        "processed_count": len(results),
        "failed_count": len(errors),
        "high_risk_count": high_risk_count,
        "standard_triage_count": len(results) - high_risk_count,
        "total_elapsed_ms": total_ms,
        "results": results,
        "errors": errors,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "filename",
            "scan_sha256",
            "prediction",
            "risk_tier",
            "confidence",
            "prob_pneumonia",
            "prob_normal",
            "calibrated_threshold",
            "borderline_flag",
            "tta_applied",
            "tta_pneumonia_spread",
            "quality_status",
            "quality_warnings",
            "saliency_laterality",
            "saliency_zone",
            "inference_time_ms",
            "gradcam_overlay_path",
        ]
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                row = {k: r.get(k) for k in fieldnames}
                sal = r.get("saliency_metrics") or {}
                row["saliency_laterality"] = sal.get("laterality", "")
                row["saliency_zone"] = sal.get("vertical_zone", "")
                row["quality_warnings"] = ";".join(r.get("quality_warnings", []))
                writer.writerow(row)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Axlero Diagnostic Lab — Headless Chest Radiograph Triage CLI"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a single chest radiograph or directory of images.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CALIBRATED_THRESHOLD,
        help=f"Calibrated pneumonia decision threshold (default: {DEFAULT_CALIBRATED_THRESHOLD}).",
    )
    parser.add_argument(
        "--gradcam-dir",
        type=Path,
        default=None,
        help="Optional output directory to save Grad-CAM overlay PNGs.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save structured JSON triage results.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save urgency-sorted CSV triage queue.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable 2-view horizontal-flip Test-Time Augmentation averaging.",
    )
    parser.add_argument(
        "--colormap",
        type=str,
        default="jet",
        choices=["jet", "viridis", "inferno", "turbo"],
        help="Grad-CAM overlay colormap palette (default: jet).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_cli_triage(
        input_path=args.input,
        threshold=args.threshold,
        gradcam_dir=args.gradcam_dir,
        output_json=args.output_json,
        output_csv=args.output_csv,
        use_tta=args.tta,
        colormap=args.colormap,
    )
    print(
        f"[CLI TRIAGE] Processed {summary['processed_count']}/{summary['total_discovered']} "
        f"({summary['high_risk_count']} HIGH RISK, {summary['standard_triage_count']} STANDARD) "
        f"using {summary['weights_source']} in {summary['total_elapsed_ms']} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
