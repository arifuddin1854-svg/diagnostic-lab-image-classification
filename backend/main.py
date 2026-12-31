"""FastAPI Diagnostic Lab Inference & Explainability REST Service for Day 17

Axlero AI Diagnostic System
Implements:
1. POST /predict: Radiograph classification with calibrated thresholding and risk triage.
2. POST /gradcam: Explainable AI with base64 encoded activation heatmap and overlay.
3. POST /gradcam/image: Direct PNG streaming response for browser display.
4. GET /health: Service health, hardware acceleration, and model state.
5. GET /metadata: Production DenseNet-121 architectural specifications and calibration data.
6. CORS middleware and comprehensive input validation (MIME, size, image integrity).
"""

import base64
from contextlib import asynccontextmanager
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

import cv2
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch

from src.gradcam import (
    GradCAM,
    colorize_heatmap_rgb,
    compute_saliency_metrics,
    resolve_gradcam_colormap,
)
from src.model import build_model, get_gradcam_target_layer
from src.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    assess_radiograph_quality,
    load_image,
    preprocess_pil_image,
    standardize_pil_to_rgb,
)
from src.utils import get_device

MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_BATCH_FILES = 20
ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/jpg", "image/webp", "image/tiff"]
CALIBRATED_THRESHOLD = 0.57
BORDERLINE_MARGIN = 0.08
DISCLAIMER_TEXT = (
    "Educational & Research Prototype: This AI diagnostic tool is not FDA-cleared "
    "or CE-marked for autonomous medical diagnosis. All predictions and Grad-CAM heatmaps "
    "must be verified by a licensed radiologist."
)

# Global model state cache
app_state: Dict[str, Any] = {
    "model": None,
    "gradcam": None,
    "device": None,
    "start_time": None,
    "metadata": {},
    "checkpoint_loaded": False,
    "weights_source": "uninitialized",
    "metrics": {
        "total_inferences": 0,
        "single_predictions": 0,
        "batch_predictions": 0,
        "gradcam_requests": 0,
        "tta_requests": 0,
        "borderline_flagged": 0,
        "pneumonia_flagged": 0,
        "normal_flagged": 0,
        "suboptimal_quality_count": 0,
        "cumulative_latency_ms": 0.0,
        "latency_samples": [],
    },
    "feedback_log": [],
}


def compute_p95_latency(samples: List[float]) -> float:
    """Return 95th percentile inference latency (ms) over recent recorded samples."""
    if not samples:
        return 0.0
    return round(float(np.percentile(samples, 95)), 2)


def record_telemetry(
    kind: str,
    prediction: str,
    latency_ms: float,
    quality_status: str,
    tta_applied: bool = False,
    borderline_flag: bool = False,
) -> None:
    """Update operational service metrics in app_state."""
    metrics = app_state.setdefault(
        "metrics",
        {
            "total_inferences": 0,
            "single_predictions": 0,
            "batch_predictions": 0,
            "gradcam_requests": 0,
            "tta_requests": 0,
            "borderline_flagged": 0,
            "pneumonia_flagged": 0,
            "normal_flagged": 0,
            "suboptimal_quality_count": 0,
            "cumulative_latency_ms": 0.0,
            "latency_samples": [],
        },
    )
    metrics["total_inferences"] += 1
    if kind == "single":
        metrics["single_predictions"] += 1
    elif kind == "batch":
        metrics["batch_predictions"] += 1
    elif kind == "gradcam":
        metrics["gradcam_requests"] += 1

    if tta_applied:
        metrics["tta_requests"] = int(metrics.get("tta_requests", 0)) + 1
    if borderline_flag:
        metrics["borderline_flagged"] = int(metrics.get("borderline_flagged", 0)) + 1

    if prediction == "PNEUMONIA":
        metrics["pneumonia_flagged"] += 1
    else:
        metrics["normal_flagged"] += 1

    if quality_status == "SUBOPTIMAL":
        metrics["suboptimal_quality_count"] += 1

    metrics["cumulative_latency_ms"] += float(latency_ms)
    samples = metrics.setdefault("latency_samples", [])
    samples.append(float(latency_ms))
    if len(samples) > 200:
        del samples[:-200]


def load_production_model() -> Tuple[torch.nn.Module, GradCAM, torch.device]:
    """Initialize and cache the production DenseNet-121 model and Grad-CAM engine."""
    device = get_device()
    models_dir = base_dir / "models"
    metadata_path = models_dir / "production_model_metadata.json"

    # Default metadata if not found on disk
    metadata = {
        "selected_architecture": "densenet121",
        "calibrated_decision_threshold": CALIBRATED_THRESHOLD,
        "classes": ["NORMAL", "PNEUMONIA"],
        "input_dimensions": [3, 224, 224],
        "test_recall_sensitivity": 0.979,
    }
    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"[API WARNING] Failed to read metadata JSON: {e}")

    app_state["metadata"] = metadata

    weights_filename = metadata.get("deployment_checkpoints", {}).get(
        "weights_filename", "densenet121_checkpoint.pth"
    )
    checkpoint_path = models_dir / weights_filename

    print(f"[API] Loading DenseNet-121 on compute device: {device}")
    model = build_model(
        architecture="densenet121",
        num_classes=2,
        pretrained=not checkpoint_path.exists(),
        freeze_backbone=True,
        dropout_rate=0.3,
    )

    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state_dict = (
                checkpoint.get("model_state_dict", checkpoint)
                if isinstance(checkpoint, dict)
                else checkpoint
            )
            model.load_state_dict(state_dict, strict=True)
            app_state["checkpoint_loaded"] = True
            app_state["weights_source"] = weights_filename
            print(f"[API] Loaded fine-tuned checkpoint weights from {weights_filename}")
        except Exception as e:
            print(f"[API WARNING] Failed to load checkpoint {checkpoint_path}: {e}. Using ImageNet fallback.")
            model = build_model(
                architecture="densenet121",
                num_classes=2,
                pretrained=True,
                freeze_backbone=True,
                dropout_rate=0.3,
            )
            app_state["checkpoint_loaded"] = False
            app_state["weights_source"] = "imagenet_pretrained_fallback"
    else:
        app_state["checkpoint_loaded"] = False
        app_state["weights_source"] = "imagenet_pretrained_fallback"
        print(f"[API] Checkpoint {weights_filename} not found on disk; initialized with ImageNet pretrained fallback.")

    model = model.to(device)
    model.eval()

    target_layer = get_gradcam_target_layer(model, architecture="densenet121")
    gradcam = GradCAM(model=model, target_layer=target_layer)

    return model, gradcam, device


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager initializing model state on startup."""
    app_state["start_time"] = datetime.now().isoformat()
    model, gradcam, device = load_production_model()
    app_state["model"] = model
    app_state["gradcam"] = gradcam
    app_state["device"] = device
    load_persisted_feedback_log()
    print("[API] Model and Grad-CAM successfully cached and ready for inference.")
    yield
    # Shutdown cleanup
    if app_state["gradcam"]:
        app_state["gradcam"].remove_hooks()
    print("[API] Cleaned up model hooks. Shutdown complete.")


app = FastAPI(
    title="Axlero Diagnostic Lab Image Classification API",
    version="1.5.0",
    description="Computer Vision REST API for Pediatric Chest X-Ray Pneumonia Triage and Explainability (Grad-CAM).",
    lifespan=lifespan,
)

# Enable CORS for frontend dashboard communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


@app.middleware("http")
async def add_clinical_trace_headers(request: Request, call_next):
    """Attach unique X-Request-ID and server processing latency headers to all responses."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


# --- Pydantic Response Schemas ---

class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    model_loaded: bool = Field(..., examples=[True])
    checkpoint_loaded: bool = Field(False, examples=[True])
    weights_source: str = Field("imagenet_pretrained_fallback", examples=["densenet121_checkpoint.pth"])
    architecture: str = Field(..., examples=["DenseNet-121"])
    compute_device: str = Field(..., examples=["cpu"])
    uptime_since: str = Field(..., examples=["2026-11-27T16:00:00"])
    version: str = Field(..., examples=["1.0.0"])


class QualityAssessment(BaseModel):
    quality_status: str = Field("OPTIMAL", examples=["OPTIMAL"])
    warnings: List[str] = Field(default_factory=list, examples=[[]])
    resolution: List[int] = Field(..., examples=[[1024, 768]])
    mean_brightness: float = Field(..., examples=[128.5])
    std_contrast: float = Field(..., examples=[48.2])
    aspect_ratio: float = Field(..., examples=[1.333])


class MetricsResponse(BaseModel):
    uptime_since: str
    total_inferences: int
    single_predictions: int
    batch_predictions: int
    gradcam_requests: int
    tta_requests: int = 0
    borderline_flagged: int = 0
    pneumonia_flagged: int
    normal_flagged: int
    urgent_triage_rate_pct: float
    suboptimal_quality_count: int
    avg_latency_ms: float
    p95_latency_ms: float = 0.0


class PredictionProbabilities(BaseModel):
    NORMAL: float = Field(..., examples=[0.038])
    PNEUMONIA: float = Field(..., examples=[0.962])


class PredictionResponse(BaseModel):
    filename: str = Field(..., examples=["patient_xray.jpeg"])
    scan_sha256: str = Field("", examples=["a1b2c3d4e5f6..."])
    prediction: str = Field(..., examples=["PNEUMONIA"])
    confidence: float = Field(..., examples=[0.962])
    confidence_percentage: str = Field(..., examples=["96.2%"])
    probabilities: PredictionProbabilities
    calibrated_threshold: float = Field(..., examples=[0.57])
    risk_tier: str = Field(..., examples=["HIGH RISK (URGENT REVIEW)"])
    borderline_flag: bool = Field(False, examples=[False])
    distance_from_threshold: float = Field(0.0, examples=[0.392])
    clinical_advisory: str = Field(
        "Standard calibrated triage protocol.",
        examples=["High-confidence triage classification."],
    )
    tta_applied: bool = False
    tta_pneumonia_spread: float = Field(0.0, examples=[0.0124])
    quality_assessment: QualityAssessment
    inference_time_ms: float = Field(..., examples=[48.2])
    disclaimer: str = Field(..., examples=[DISCLAIMER_TEXT])


class SensitivityThresholdPoint(BaseModel):
    threshold: float
    prediction: str
    risk_tier: str
    borderline_flag: bool
    clinical_advisory: str


class ThresholdSensitivityResponse(BaseModel):
    filename: str
    scan_sha256: str = ""
    probabilities: PredictionProbabilities
    tta_applied: bool = False
    tta_pneumonia_spread: float = 0.0
    flip_threshold: float
    sweep: List[SensitivityThresholdPoint]
    quality_assessment: QualityAssessment
    inference_time_ms: float
    disclaimer: str


class SaliencyMetrics(BaseModel):
    hotspot_coverage_pct: float = Field(0.0, examples=[14.25])
    peak_coords_norm: List[float] = Field(default_factory=lambda: [0.5, 0.5], examples=[[0.312, 0.648]])
    right_lung_share_pct: float = Field(50.0, examples=[68.4])
    left_lung_share_pct: float = Field(50.0, examples=[31.6])
    laterality: str = Field("BILATERAL", examples=["RIGHT_LUNG_DOMINANT"])
    vertical_zone: str = Field("MID_ZONE", examples=["LOWER_ZONE"])
    focus_pattern: str = Field("FOCAL", examples=["FOCAL"])


class GradCAMResponse(BaseModel):
    filename: str = Field(..., examples=["patient_xray.jpeg"])
    scan_sha256: str = Field("", examples=["a1b2c3d4e5f6..."])
    prediction: str = Field(..., examples=["PNEUMONIA"])
    target_class_explained: str = Field("PNEUMONIA", examples=["PNEUMONIA"])
    blend_alpha: float = Field(0.45, examples=[0.45])
    colormap: str = Field("jet", examples=["jet"])
    confidence: float = Field(..., examples=[0.962])
    confidence_percentage: str = Field(..., examples=["96.2%"])
    probabilities: PredictionProbabilities
    calibrated_threshold: float = Field(..., examples=[0.57])
    risk_tier: str = Field(..., examples=["HIGH RISK (URGENT REVIEW)"])
    borderline_flag: bool = Field(False, examples=[False])
    distance_from_threshold: float = Field(0.0, examples=[0.392])
    clinical_advisory: str = Field(
        "Standard calibrated triage protocol.",
        examples=["High-confidence triage classification."],
    )
    tta_applied: bool = False
    tta_pneumonia_spread: float = Field(0.0, examples=[0.0124])
    quality_assessment: QualityAssessment
    saliency_metrics: SaliencyMetrics = Field(default_factory=SaliencyMetrics)
    heatmap_base64: str = Field(..., description="Data URI for raw Grad-CAM activation heatmap")
    overlay_base64: str = Field(..., description="Data URI for superimposed radiograph with heatmap")
    inference_time_ms: float = Field(..., examples=[92.5])
    disclaimer: str = Field(..., examples=[DISCLAIMER_TEXT])


class BatchErrorItem(BaseModel):
    filename: str = Field(..., examples=["corrupt.jpeg"])
    error: str = Field(..., examples=["Invalid or corrupted image format."])


class BatchPredictionResponse(BaseModel):
    total_files: int = Field(..., examples=[3])
    processed_count: int = Field(..., examples=[3])
    failed_count: int = Field(..., examples=[0])
    high_risk_count: int = Field(..., examples=[2])
    standard_triage_count: int = Field(..., examples=[1])
    calibrated_threshold: float = Field(..., examples=[0.57])
    total_inference_time_ms: float = Field(..., examples=[145.8])
    results: List[PredictionResponse]
    errors: List[BatchErrorItem]
    disclaimer: str = Field(..., examples=[DISCLAIMER_TEXT])


class AuditFeedbackRequest(BaseModel):
    filename: str = Field(..., min_length=1, examples=["patient_xray.jpeg"])
    scan_sha256: str = Field("", examples=["a1b2c3d4..."])
    ai_prediction: str = Field(..., pattern="^(NORMAL|PNEUMONIA)$", examples=["PNEUMONIA"])
    clinician_verdict: str = Field(..., pattern="^(AGREE|DISAGREE|INDETERMINATE)$", examples=["AGREE"])
    final_clinical_label: str = Field(..., pattern="^(NORMAL|PNEUMONIA)$", examples=["PNEUMONIA"])
    reviewer_id: str = Field("RAD-ON-CALL", min_length=1, max_length=64, examples=["DR-SA-01"])
    notes: str = Field("", max_length=500, examples=["Right lower lobe consolidation confirmed."])


class AuditFeedbackEntry(AuditFeedbackRequest):
    feedback_id: str
    recorded_at: str


class AuditFeedbackSummary(BaseModel):
    total_reviews: int
    agree_count: int
    disagree_count: int
    indeterminate_count: int
    concordance_rate_pct: float
    recent_reviews: List[AuditFeedbackEntry]


# --- Helper Utilities ---

def validate_uploaded_image(file: UploadFile, contents: bytes) -> Image.Image:
    """Validate image MIME type, file size, and decoding integrity."""
    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024*1024)} MB.",
        )

    # Validate image decoding
    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()  # Verify integrity
        # Reopen after verify and normalize 16-bit HDR or grayscale inputs
        image = standardize_pil_to_rgb(Image.open(io.BytesIO(contents)))
    except (UnidentifiedImageError, Exception) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image format. Please upload a valid JPEG, PNG, WebP, or TIFF image. Error: {str(e)}",
        )

    # Validate minimum dimensions
    w, h = image.size
    if w < 32 or h < 32:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image dimensions ({w}x{h}) are too small for clinical radiograph evaluation (minimum 32x32).",
        )

    return image


def compute_scan_sha256(contents: bytes) -> str:
    """Compute SHA-256 cryptographic digest of uploaded radiograph bytes for provenance."""
    return hashlib.sha256(contents).hexdigest()


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key authentication if AXLERO_API_KEY environment variable is configured."""
    expected_key = os.environ.get("AXLERO_API_KEY", "").strip()
    if not expected_key:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def image_array_to_base64(img_arr: np.ndarray) -> str:
    """Convert RGB numpy array to base64 PNG data URI string."""
    bgr_img = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".png", bgr_img)
    if not success:
        raise RuntimeError("Failed to encode image buffer to PNG format.")
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


# --- API Routes ---

@app.get("/", summary="Root API Index & Service Overview")
async def root():
    """Service overview, endpoint index, and clinical prototype disclaimer."""
    return {
        "service": "Axlero Diagnostic Lab Image Classification API",
        "organization": "Axlero",
        "version": "1.5.0",
        "status": "online",
        "endpoints": {
            "dashboard": "/app",
            "health": "/health",
            "health_live": "/health/live",
            "health_ready": "/health/ready",
            "metadata": "/metadata",
            "metrics": "/metrics",
            "metrics_prometheus": "/metrics/prometheus",
            "predict": "/predict [POST]",
            "predict_sensitivity": "/predict/sensitivity [POST]",
            "predict_batch": "/predict/batch [POST]",
            "gradcam": "/gradcam [POST]",
            "gradcam_image": "/gradcam/image [POST]",
            "report_clinical": "/report/clinical [POST]",
            "audit_feedback": "/audit/feedback [GET/POST]",
            "audit_feedback_export": "/audit/feedback/export [GET]",
            "docs": "/docs",
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/health", response_model=HealthResponse, summary="Service Health & State")
async def health():
    """Verify backend health, compute hardware, and model readiness."""
    return HealthResponse(
        status="healthy",
        model_loaded=app_state["model"] is not None,
        checkpoint_loaded=bool(app_state.get("checkpoint_loaded", False)),
        weights_source=str(app_state.get("weights_source", "uninitialized")),
        architecture="DenseNet-121",
        compute_device=str(app_state["device"] or "cpu"),
        uptime_since=app_state["start_time"] or datetime.now().isoformat(),
        version="1.5.0",
    )


@app.get("/health/live", summary="Kubernetes Liveness Probe")
async def health_live():
    """Lightweight liveness check confirming process responsiveness."""
    return {"status": "alive", "timestamp": datetime.now().isoformat()}


@app.get("/health/ready", summary="Kubernetes Readiness Probe")
async def health_ready():
    """Readiness probe verifying DenseNet-121 model and Grad-CAM engine are loaded."""
    if app_state.get("model") is None or app_state.get("gradcam") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference model or Grad-CAM engine not yet initialized.",
        )
    return {
        "status": "ready",
        "model_loaded": True,
        "weights_source": str(app_state.get("weights_source", "uninitialized")),
    }


@app.get("/metadata", summary="Production Model Specifications")
async def metadata():
    """Return locked production model metadata, calibration threshold, and validation metrics."""
    return {
        "model_architecture": "DenseNet-121",
        "classes": ["NORMAL", "PNEUMONIA"],
        "calibrated_decision_threshold": CALIBRATED_THRESHOLD,
        "checkpoint_loaded": bool(app_state.get("checkpoint_loaded", False)),
        "weights_source": str(app_state.get("weights_source", "uninitialized")),
        "input_resolution": [224, 224],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "performance_milestones": {
            "test_sensitivity_recall": "97.9%",
            "clinical_target": ">90.0%",
            "test_roc_auc": 0.7034,
            "test_f1_score": 0.7717,
        },
        "capabilities": {
            "tta_2view_flip": True,
            "gradcam_saliency": True,
            "clinical_audit_export": True,
            "threshold_sensitivity_sweep": True,
            "batch_triage_max_files": MAX_BATCH_FILES,
            "supported_colormaps": ["jet", "viridis", "inferno", "turbo"],
            "supported_formats": ["JPEG", "PNG (8/16-bit)", "TIFF", "WebP"],
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/metrics", response_model=MetricsResponse, summary="Live Inference & Quality Telemetry")
async def get_metrics():
    """Return operational request counters, triage distribution, IQA flags, and average latency."""
    metrics = app_state.get("metrics", {})
    total = int(metrics.get("total_inferences", 0))
    pneu = int(metrics.get("pneumonia_flagged", 0))
    cum_lat = float(metrics.get("cumulative_latency_ms", 0.0))

    urgent_rate = round((pneu / total) * 100.0, 2) if total > 0 else 0.0
    avg_lat = round(cum_lat / total, 2) if total > 0 else 0.0
    p95_lat = compute_p95_latency(metrics.get("latency_samples", []))

    return MetricsResponse(
        uptime_since=app_state["start_time"] or datetime.now().isoformat(),
        total_inferences=total,
        single_predictions=int(metrics.get("single_predictions", 0)),
        batch_predictions=int(metrics.get("batch_predictions", 0)),
        gradcam_requests=int(metrics.get("gradcam_requests", 0)),
        tta_requests=int(metrics.get("tta_requests", 0)),
        borderline_flagged=int(metrics.get("borderline_flagged", 0)),
        pneumonia_flagged=pneu,
        normal_flagged=int(metrics.get("normal_flagged", 0)),
        urgent_triage_rate_pct=urgent_rate,
        suboptimal_quality_count=int(metrics.get("suboptimal_quality_count", 0)),
        avg_latency_ms=avg_lat,
        p95_latency_ms=p95_lat,
    )


@app.get("/metrics/prometheus", summary="Prometheus Text Exposition Metrics")
async def get_prometheus_metrics():
    """Export clinical inference, IQA, and concordance telemetry in Prometheus exposition format."""
    metrics = app_state.get("metrics", {})
    total = int(metrics.get("total_inferences", 0))
    pneu = int(metrics.get("pneumonia_flagged", 0))
    norm = int(metrics.get("normal_flagged", 0))
    tta_count = int(metrics.get("tta_requests", 0))
    borderline_count = int(metrics.get("borderline_flagged", 0))
    subopt = int(metrics.get("suboptimal_quality_count", 0))
    cum_lat = float(metrics.get("cumulative_latency_ms", 0.0))
    avg_lat = round(cum_lat / total, 2) if total > 0 else 0.0
    p95_lat = compute_p95_latency(metrics.get("latency_samples", []))
    model_ready = 1 if (app_state.get("model") is not None and app_state.get("gradcam") is not None) else 0
    ckpt_loaded = 1 if app_state.get("checkpoint_loaded", False) else 0

    fb_summary = build_feedback_summary()
    lines = [
        "# HELP axlero_model_ready Whether the DenseNet-121 model and Grad-CAM engine are loaded.",
        "# TYPE axlero_model_ready gauge",
        f"axlero_model_ready {model_ready}",
        "# HELP axlero_checkpoint_loaded Whether fine-tuned checkpoint weights were loaded from disk.",
        "# TYPE axlero_checkpoint_loaded gauge",
        f"axlero_checkpoint_loaded {ckpt_loaded}",
        "# HELP axlero_inferences_total Total radiograph inferences served.",
        "# TYPE axlero_inferences_total counter",
        f"axlero_inferences_total {total}",
        "# HELP axlero_tta_inferences_total Total inferences run with 2-view TTA enabled.",
        "# TYPE axlero_tta_inferences_total counter",
        f"axlero_tta_inferences_total {tta_count}",
        "# HELP axlero_borderline_cases_total Total scans flagged within the borderline margin.",
        "# TYPE axlero_borderline_cases_total counter",
        f"axlero_borderline_cases_total {borderline_count}",
        "# HELP axlero_predictions_by_class_total Total predictions split by triage class.",
        "# TYPE axlero_predictions_by_class_total counter",
        f'axlero_predictions_by_class_total{{prediction="PNEUMONIA"}} {pneu}',
        f'axlero_predictions_by_class_total{{prediction="NORMAL"}} {norm}',
        "# HELP axlero_suboptimal_iqa_total Total suboptimal image quality warnings emitted.",
        "# TYPE axlero_suboptimal_iqa_total counter",
        f"axlero_suboptimal_iqa_total {subopt}",
        "# HELP axlero_avg_latency_ms Running average inference latency in milliseconds.",
        "# TYPE axlero_avg_latency_ms gauge",
        f"axlero_avg_latency_ms {avg_lat}",
        "# HELP axlero_p95_latency_ms 95th percentile recent inference latency in milliseconds.",
        "# TYPE axlero_p95_latency_ms gauge",
        f"axlero_p95_latency_ms {p95_lat}",
        "# HELP axlero_clinician_concordance_pct Clinician-AI agreement rate percentage.",
        "# TYPE axlero_clinician_concordance_pct gauge",
        f"axlero_clinician_concordance_pct {fb_summary.concordance_rate_pct}",
    ]
    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


def compute_uncertainty_advisory(
    prob_pneu: float,
    threshold: float = CALIBRATED_THRESHOLD,
) -> Tuple[bool, float, str]:
    """Compute distance from decision boundary and flag borderline uncertainty cases."""
    distance = round(abs(prob_pneu - threshold), 4)
    is_borderline = distance <= BORDERLINE_MARGIN
    if is_borderline:
        advisory = (
            f"BORDERLINE CONFIDENCE (margin {distance:.3f} <= {BORDERLINE_MARGIN:.2f} "
            f"from cutoff {threshold:.2f}) — Radiologist double-read recommended."
        )
    elif prob_pneu >= threshold:
        advisory = "High-confidence positive flag — prioritize for pediatric clinical review."
    else:
        advisory = "High-confidence standard triage — correlate with clinical symptoms."
    return is_borderline, distance, advisory


def classify_pil_image(
    pil_image: Image.Image,
    threshold: float = CALIBRATED_THRESHOLD,
    use_tta: bool = False,
) -> Dict[str, Any]:
    """Run standardized DenseNet-121 inference with optional 2-view horizontal-flip TTA."""
    model = app_state["model"]
    device = app_state["device"]
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded or currently initializing.",
        )

    input_tensor = preprocess_pil_image(pil_image, DEFAULT_IMAGE_SIZE).to(device)
    if use_tta:
        flipped_pil = pil_image.transpose(Image.FLIP_LEFT_RIGHT)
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

    if prob_pneu >= threshold:
        pred_label = "PNEUMONIA"
        pred_idx = 1
        conf = prob_pneu
        risk_tier = "HIGH RISK (URGENT REVIEW)"
    else:
        pred_label = "NORMAL"
        pred_idx = 0
        conf = prob_normal
        risk_tier = "STANDARD TRIAGE"

    borderline_flag, dist, advisory = compute_uncertainty_advisory(prob_pneu, threshold)

    return {
        "input_tensor": input_tensor,
        "prediction": pred_label,
        "pred_idx": pred_idx,
        "confidence": conf,
        "prob_normal": prob_normal,
        "prob_pneu": prob_pneu,
        "risk_tier": risk_tier,
        "borderline_flag": borderline_flag,
        "distance_from_threshold": dist,
        "clinical_advisory": advisory,
        "tta_applied": bool(use_tta),
        "tta_pneumonia_spread": tta_spread,
    }


def resolve_api_colormap(colormap: str) -> Tuple[str, int]:
    """Validate Grad-CAM colormap query parameter and map to OpenCV constant."""
    try:
        return resolve_gradcam_colormap(colormap)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )


def resolve_gradcam_target_index(
    default_pred_idx: int,
    target_class: Optional[str],
) -> Tuple[int, str]:
    """Resolve explicit query target_class override or fallback to calibrated prediction index."""
    if target_class is None:
        return default_pred_idx, ("PNEUMONIA" if default_pred_idx == 1 else "NORMAL")

    normalized = target_class.strip().upper()
    if normalized == "NORMAL":
        return 0, "NORMAL"
    if normalized == "PNEUMONIA":
        return 1, "PNEUMONIA"
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Invalid target_class '{target_class}'. Allowed values: NORMAL, PNEUMONIA.",
    )


@app.post("/predict", response_model=PredictionResponse, summary="Classify Chest Radiograph")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Query(CALIBRATED_THRESHOLD, ge=0.05, le=0.95, description="Operating decision threshold"),
    tta: bool = Query(False, description="Enable 2-view horizontal-flip Test-Time Augmentation averaging"),
    _: None = Depends(verify_api_key),
):
    """Accept a chest radiograph and return class prediction, confidence, and triage tier.

    Uses calibrated threshold (default 0.57) to guarantee clinical sensitivity on Pneumonia.
    """
    t0 = time.perf_counter()
    contents = await file.read()
    pil_image = validate_uploaded_image(file, contents)
    scan_hash = compute_scan_sha256(contents)
    quality_dict = assess_radiograph_quality(pil_image)
    result = classify_pil_image(pil_image, threshold=threshold, use_tta=tta)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    borderline_flag, dist, advisory = compute_uncertainty_advisory(result["prob_pneu"], threshold)
    effective_borderline = bool(result.get("borderline_flag", borderline_flag))
    effective_tta = bool(result.get("tta_applied", tta))
    record_telemetry(
        "single",
        result["prediction"],
        latency_ms,
        quality_dict["quality_status"],
        tta_applied=effective_tta,
        borderline_flag=effective_borderline,
    )

    return PredictionResponse(
        filename=file.filename or "uploaded_xray.jpeg",
        scan_sha256=scan_hash,
        prediction=result["prediction"],
        confidence=round(result["confidence"], 4),
        confidence_percentage=f"{result['confidence'] * 100.0:.1f}%",
        probabilities=PredictionProbabilities(
            NORMAL=round(result["prob_normal"], 4),
            PNEUMONIA=round(result["prob_pneu"], 4),
        ),
        calibrated_threshold=threshold,
        risk_tier=result["risk_tier"],
        borderline_flag=bool(result.get("borderline_flag", borderline_flag)),
        distance_from_threshold=float(result.get("distance_from_threshold", dist)),
        clinical_advisory=str(result.get("clinical_advisory", advisory)),
        tta_applied=bool(result.get("tta_applied", tta)),
        tta_pneumonia_spread=float(result.get("tta_pneumonia_spread", 0.0)),
        quality_assessment=QualityAssessment(**quality_dict),
        inference_time_ms=latency_ms,
        disclaimer=DISCLAIMER_TEXT,
    )


DEFAULT_SWEEP_THRESHOLDS = [0.35, 0.45, 0.50, 0.57, 0.65, 0.75]


def parse_threshold_sweep_list(raw: Optional[str]) -> List[float]:
    """Parse and validate comma-separated decision thresholds in [0.05, 0.95]."""
    if raw is None or not raw.strip():
        return list(DEFAULT_SWEEP_THRESHOLDS)
    parsed: List[float] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            val = round(float(cleaned), 4)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid threshold value '{cleaned}' in sweep list.",
            )
        if not (0.05 <= val <= 0.95):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Sweep threshold {val} outside allowed [0.05, 0.95] range.",
            )
        if val not in parsed:
            parsed.append(val)
    if not parsed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Threshold sweep list cannot be empty.",
        )
    return parsed


@app.post("/predict/sensitivity", response_model=ThresholdSensitivityResponse, summary="Single-Pass Multi-Threshold Sensitivity Sweep")
async def predict_sensitivity(
    file: UploadFile = File(...),
    thresholds: Optional[str] = Query(None, description="Comma-separated cutoffs in [0.05, 0.95], e.g. '0.45,0.57,0.70'"),
    tta: bool = Query(False, description="Enable 2-view horizontal-flip Test-Time Augmentation averaging"),
    _: None = Depends(verify_api_key),
):
    """Evaluate a single radiograph once and compute triage decisions across multiple candidate thresholds."""
    sweep_cutoffs = parse_threshold_sweep_list(thresholds)
    t0 = time.perf_counter()
    contents = await file.read()
    pil_image = validate_uploaded_image(file, contents)
    scan_hash = compute_scan_sha256(contents)

    quality_dict = assess_radiograph_quality(pil_image)
    result = classify_pil_image(pil_image, threshold=CALIBRATED_THRESHOLD, use_tta=tta)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    prob_pneu = float(result["prob_pneu"])
    sweep_points: List[SensitivityThresholdPoint] = []
    for cutoff in sweep_cutoffs:
        is_pneu = prob_pneu >= cutoff
        borderline_flag, _, advisory = compute_uncertainty_advisory(prob_pneu, cutoff)
        sweep_points.append(
            SensitivityThresholdPoint(
                threshold=cutoff,
                prediction="PNEUMONIA" if is_pneu else "NORMAL",
                risk_tier="HIGH RISK (URGENT REVIEW)" if is_pneu else "STANDARD TRIAGE",
                borderline_flag=borderline_flag,
                clinical_advisory=advisory,
            )
        )

    return ThresholdSensitivityResponse(
        filename=file.filename or "uploaded_xray.jpeg",
        scan_sha256=scan_hash,
        probabilities=PredictionProbabilities(
            NORMAL=round(result["prob_normal"], 4),
            PNEUMONIA=round(prob_pneu, 4),
        ),
        tta_applied=bool(result.get("tta_applied", tta)),
        tta_pneumonia_spread=float(result.get("tta_pneumonia_spread", 0.0)),
        flip_threshold=round(prob_pneu, 4),
        sweep=sweep_points,
        quality_assessment=QualityAssessment(**quality_dict),
        inference_time_ms=latency_ms,
        disclaimer=DISCLAIMER_TEXT,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, summary="Batch Triage Multiple Chest Radiographs")
async def predict_batch(
    files: List[UploadFile] = File(...),
    threshold: float = Query(CALIBRATED_THRESHOLD, ge=0.05, le=0.95, description="Operating decision threshold"),
    tta: bool = Query(False, description="Enable 2-view horizontal-flip Test-Time Augmentation averaging"),
    _: None = Depends(verify_api_key),
):
    """Classify up to 20 chest radiographs and return a risk-prioritized triage queue.

    Urgent HIGH RISK (PNEUMONIA) cases are sorted first by descending pneumonia probability.
    Invalid files are isolated into the `errors` list without failing valid scans in the batch.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided for batch triage.",
        )
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size ({len(files)}) exceeds maximum limit of {MAX_BATCH_FILES} radiographs per request.",
        )

    batch_t0 = time.perf_counter()
    results: List[PredictionResponse] = []
    errors: List[BatchErrorItem] = []

    for upload in files:
        fname = upload.filename or "uploaded_xray.jpeg"
        item_t0 = time.perf_counter()
        try:
            contents = await upload.read()
            pil_image = validate_uploaded_image(upload, contents)
            scan_hash = compute_scan_sha256(contents)
            quality_dict = assess_radiograph_quality(pil_image)
            res = classify_pil_image(pil_image, threshold=threshold, use_tta=tta)
            item_ms = round((time.perf_counter() - item_t0) * 1000.0, 2)
            borderline_flag, dist, advisory = compute_uncertainty_advisory(res["prob_pneu"], threshold)
            record_telemetry(
                "batch",
                res["prediction"],
                item_ms,
                quality_dict["quality_status"],
                tta_applied=bool(res.get("tta_applied", tta)),
                borderline_flag=bool(res.get("borderline_flag", borderline_flag)),
            )
            results.append(
                PredictionResponse(
                    filename=fname,
                    scan_sha256=scan_hash,
                    prediction=res["prediction"],
                    confidence=round(res["confidence"], 4),
                    confidence_percentage=f"{res['confidence'] * 100.0:.1f}%",
                    probabilities=PredictionProbabilities(
                        NORMAL=round(res["prob_normal"], 4),
                        PNEUMONIA=round(res["prob_pneu"], 4),
                    ),
                    calibrated_threshold=threshold,
                    risk_tier=res["risk_tier"],
                    borderline_flag=bool(res.get("borderline_flag", borderline_flag)),
                    distance_from_threshold=float(res.get("distance_from_threshold", dist)),
                    clinical_advisory=str(res.get("clinical_advisory", advisory)),
                    tta_applied=bool(res.get("tta_applied", tta)),
                    tta_pneumonia_spread=float(res.get("tta_pneumonia_spread", 0.0)),
                    quality_assessment=QualityAssessment(**quality_dict),
                    inference_time_ms=item_ms,
                    disclaimer=DISCLAIMER_TEXT,
                )
            )
        except HTTPException as exc:
            errors.append(BatchErrorItem(filename=fname, error=str(exc.detail)))
        except Exception as exc:
            errors.append(BatchErrorItem(filename=fname, error=str(exc)))

    # Sort urgently: PNEUMONIA cases first, then by descending pneumonia probability
    results.sort(
        key=lambda item: (item.prediction == "PNEUMONIA", item.probabilities.PNEUMONIA),
        reverse=True,
    )

    high_risk_count = sum(1 for item in results if item.prediction == "PNEUMONIA")
    standard_count = len(results) - high_risk_count
    total_ms = round((time.perf_counter() - batch_t0) * 1000.0, 2)

    return BatchPredictionResponse(
        total_files=len(files),
        processed_count=len(results),
        failed_count=len(errors),
        high_risk_count=high_risk_count,
        standard_triage_count=standard_count,
        calibrated_threshold=threshold,
        total_inference_time_ms=total_ms,
        results=results,
        errors=errors,
        disclaimer=DISCLAIMER_TEXT,
    )


@app.post("/gradcam", response_model=GradCAMResponse, summary="Generate Saliency Heatmap & Overlay")
async def gradcam(
    file: UploadFile = File(...),
    alpha: float = Query(0.45, ge=0.0, le=1.0, description="Blend intensity for Grad-CAM overlay"),
    target_class: Optional[str] = Query(None, description="Optional class override: NORMAL or PNEUMONIA"),
    threshold: float = Query(CALIBRATED_THRESHOLD, ge=0.05, le=0.95, description="Operating decision threshold"),
    tta: bool = Query(False, description="Enable 2-view horizontal-flip Test-Time Augmentation averaging"),
    colormap: str = Query("jet", description="Heatmap colormap: jet, viridis, inferno, or turbo"),
    _: None = Depends(verify_api_key),
):
    """Generate Grad-CAM activation heatmap synchronized with calibrated threshold."""
    cmap_name, cmap_code = resolve_api_colormap(colormap)
    t0 = time.perf_counter()
    contents = await file.read()
    pil_image = validate_uploaded_image(file, contents)
    scan_hash = compute_scan_sha256(contents)

    gradcam_engine: GradCAM = app_state["gradcam"]
    if gradcam_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Grad-CAM engine is not initialized.",
        )

    quality_dict = assess_radiograph_quality(pil_image)
    # Synchronize default target class with calibrated decision boundary
    clf = classify_pil_image(pil_image, threshold=threshold, use_tta=tta)
    explained_idx, explained_name = resolve_gradcam_target_index(clf["pred_idx"], target_class)

    img_np = np.array(pil_image.resize(DEFAULT_IMAGE_SIZE))

    heatmap, _, _ = gradcam_engine.generate_heatmap(
        clf["input_tensor"],
        target_class=explained_idx,
    )
    saliency_dict = compute_saliency_metrics(heatmap)
    overlay = gradcam_engine.overlay_heatmap(img_np, heatmap, alpha=alpha, colormap=cmap_code)
    heatmap_color_rgb = colorize_heatmap_rgb(heatmap, colormap=cmap_code)

    heatmap_b64 = image_array_to_base64(heatmap_color_rgb)
    overlay_b64 = image_array_to_base64(overlay)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    borderline_flag, dist, advisory = compute_uncertainty_advisory(clf["prob_pneu"], threshold)
    record_telemetry(
        "gradcam",
        clf["prediction"],
        latency_ms,
        quality_dict["quality_status"],
        tta_applied=bool(clf.get("tta_applied", tta)),
        borderline_flag=bool(clf.get("borderline_flag", borderline_flag)),
    )

    return GradCAMResponse(
        filename=file.filename or "uploaded_xray.jpeg",
        scan_sha256=scan_hash,
        prediction=clf["prediction"],
        target_class_explained=explained_name,
        blend_alpha=alpha,
        colormap=cmap_name,
        confidence=round(clf["confidence"], 4),
        confidence_percentage=f"{clf['confidence'] * 100.0:.1f}%",
        probabilities=PredictionProbabilities(
            NORMAL=round(clf["prob_normal"], 4),
            PNEUMONIA=round(clf["prob_pneu"], 4),
        ),
        calibrated_threshold=threshold,
        risk_tier=clf["risk_tier"],
        borderline_flag=bool(clf.get("borderline_flag", borderline_flag)),
        distance_from_threshold=float(clf.get("distance_from_threshold", dist)),
        clinical_advisory=str(clf.get("clinical_advisory", advisory)),
        tta_applied=bool(clf.get("tta_applied", tta)),
        tta_pneumonia_spread=float(clf.get("tta_pneumonia_spread", 0.0)),
        quality_assessment=QualityAssessment(**quality_dict),
        saliency_metrics=SaliencyMetrics(**saliency_dict),
        heatmap_base64=heatmap_b64,
        overlay_base64=overlay_b64,
        inference_time_ms=latency_ms,
        disclaimer=DISCLAIMER_TEXT,
    )


@app.post("/gradcam/image", summary="Stream Raw Grad-CAM Overlay PNG")
async def gradcam_image(
    file: UploadFile = File(...),
    alpha: float = Query(0.45, ge=0.0, le=1.0, description="Blend intensity for Grad-CAM overlay"),
    target_class: Optional[str] = Query(None, description="Optional class override: NORMAL or PNEUMONIA"),
    threshold: float = Query(CALIBRATED_THRESHOLD, ge=0.05, le=0.95, description="Operating decision threshold"),
    colormap: str = Query("jet", description="Heatmap colormap: jet, viridis, inferno, or turbo"),
    _: None = Depends(verify_api_key),
):
    """Return raw PNG binary streaming response of the superimposed Grad-CAM radiograph."""
    _, cmap_code = resolve_api_colormap(colormap)
    contents = await file.read()
    pil_image = validate_uploaded_image(file, contents)

    gradcam_engine: GradCAM = app_state["gradcam"]
    if gradcam_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Grad-CAM engine is not initialized.",
        )

    clf = classify_pil_image(pil_image, threshold=threshold)
    explained_idx, _ = resolve_gradcam_target_index(clf["pred_idx"], target_class)
    img_np = np.array(pil_image.resize(DEFAULT_IMAGE_SIZE))

    heatmap, _, _ = gradcam_engine.generate_heatmap(
        clf["input_tensor"],
        target_class=explained_idx,
    )
    overlay = gradcam_engine.overlay_heatmap(img_np, heatmap, alpha=alpha, colormap=cmap_code)

    bgr_overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".png", bgr_overlay)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode PNG stream.")

    return StreamingResponse(
        io.BytesIO(buffer.tobytes()),
        media_type="image/png",
        headers={"Content-Disposition": f"inline; filename=gradcam_{file.filename or 'overlay.png'}"},
    )


@app.post("/report/clinical", summary="Export Complete Clinical Case Audit JSON")
async def export_clinical_report(
    file: UploadFile = File(...),
    threshold: float = Query(CALIBRATED_THRESHOLD, ge=0.05, le=0.95, description="Operating decision threshold"),
    tta: bool = Query(False, description="Enable 2-view horizontal-flip Test-Time Augmentation averaging"),
    alpha: float = Query(0.45, ge=0.0, le=1.0, description="Blend intensity for Grad-CAM overlay"),
    target_class: Optional[str] = Query(None, description="Optional class override: NORMAL or PNEUMONIA"),
    colormap: str = Query("jet", description="Heatmap colormap: jet, viridis, inferno, or turbo"),
    _: None = Depends(verify_api_key),
):
    """Generate a structured, downloadable JSON clinical audit report with IQA and Grad-CAM."""
    cmap_name, cmap_code = resolve_api_colormap(colormap)
    t0 = time.perf_counter()
    contents = await file.read()
    pil_image = validate_uploaded_image(file, contents)
    scan_hash = compute_scan_sha256(contents)

    gradcam_engine: GradCAM = app_state["gradcam"]
    if gradcam_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Grad-CAM engine is not initialized.",
        )

    quality_dict = assess_radiograph_quality(pil_image)
    clf = classify_pil_image(pil_image, threshold=threshold, use_tta=tta)
    explained_idx, explained_name = resolve_gradcam_target_index(clf["pred_idx"], target_class)
    img_np = np.array(pil_image.resize(DEFAULT_IMAGE_SIZE))

    heatmap, _, _ = gradcam_engine.generate_heatmap(
        clf["input_tensor"],
        target_class=explained_idx,
    )
    saliency_dict = compute_saliency_metrics(heatmap)
    overlay = gradcam_engine.overlay_heatmap(img_np, heatmap, alpha=alpha, colormap=cmap_code)
    heatmap_color_rgb = colorize_heatmap_rgb(heatmap, colormap=cmap_code)
    borderline_flag, dist, advisory = compute_uncertainty_advisory(clf["prob_pneu"], threshold)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    audit_payload = {
        "report_version": "1.0.0",
        "generated_at": datetime.now().isoformat(),
        "patient_scan": {
            "filename": file.filename or "uploaded_xray.jpeg",
            "scan_sha256": scan_hash,
            "quality_assessment": quality_dict,
        },
        "model_provenance": {
            "architecture": "DenseNet-121",
            "weights_source": str(app_state.get("weights_source", "uninitialized")),
            "checkpoint_loaded": bool(app_state.get("checkpoint_loaded", False)),
            "compute_device": str(app_state.get("device") or "cpu"),
        },
        "triage_decision": {
            "prediction": clf["prediction"],
            "risk_tier": clf["risk_tier"],
            "confidence": round(clf["confidence"], 4),
            "confidence_percentage": f"{clf['confidence'] * 100.0:.1f}%",
            "probabilities": {
                "NORMAL": round(clf["prob_normal"], 4),
                "PNEUMONIA": round(clf["prob_pneu"], 4),
            },
            "calibrated_threshold": threshold,
            "borderline_flag": bool(clf.get("borderline_flag", borderline_flag)),
            "distance_from_threshold": float(clf.get("distance_from_threshold", dist)),
            "clinical_advisory": str(clf.get("clinical_advisory", advisory)),
            "tta_applied": bool(clf.get("tta_applied", tta)),
            "tta_pneumonia_spread": float(clf.get("tta_pneumonia_spread", 0.0)),
        },
        "explainability": {
            "method": "Grad-CAM",
            "target_layer": "backbone.features.denseblock4.denselayer16",
            "target_class_explained": explained_name,
            "blend_alpha": alpha,
            "colormap": cmap_name,
            "saliency_metrics": saliency_dict,
            "heatmap_base64": image_array_to_base64(heatmap_color_rgb),
            "overlay_base64": image_array_to_base64(overlay),
        },
        "inference_time_ms": latency_ms,
        "disclaimer": DISCLAIMER_TEXT,
    }

    stem = Path(file.filename or "radiograph").stem
    return JSONResponse(
        content=audit_payload,
        headers={"Content-Disposition": f"attachment; filename=clinical_audit_{stem}.json"},
    )


ALLOWED_AUDIT_VERDICTS = {"AGREE", "DISAGREE", "INDETERMINATE"}


def build_feedback_summary(
    scan_sha256: Optional[str] = None,
    verdict: Optional[str] = None,
) -> AuditFeedbackSummary:
    """Compute clinician concordance rates, optionally filtered by scan SHA-256 and/or verdict."""
    raw_log: List[Dict[str, Any]] = app_state.setdefault("feedback_log", [])
    log = raw_log
    if scan_sha256 and scan_sha256.strip():
        target_hash = scan_sha256.strip().lower()
        log = [item for item in log if str(item.get("scan_sha256", "")).strip().lower() == target_hash]
    if verdict and verdict.strip():
        normalized_verdict = verdict.strip().upper()
        if normalized_verdict not in ALLOWED_AUDIT_VERDICTS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid verdict filter '{verdict}'. Allowed values: AGREE, DISAGREE, INDETERMINATE.",
            )
        log = [item for item in log if str(item.get("clinician_verdict", "")).upper() == normalized_verdict]
    total = len(log)
    agree = sum(1 for item in log if item["clinician_verdict"] == "AGREE")
    disagree = sum(1 for item in log if item["clinician_verdict"] == "DISAGREE")
    indeterminate = sum(1 for item in log if item["clinician_verdict"] == "INDETERMINATE")
    decided = agree + disagree
    concordance = round((agree / decided) * 100.0, 2) if decided > 0 else 0.0
    recent = [AuditFeedbackEntry(**entry) for entry in reversed(log[-25:])]
    return AuditFeedbackSummary(
        total_reviews=total,
        agree_count=agree,
        disagree_count=disagree,
        indeterminate_count=indeterminate,
        concordance_rate_pct=concordance,
        recent_reviews=recent,
    )


def load_persisted_feedback_log() -> int:
    """Load persisted clinician sign-off entries from AXLERO_FEEDBACK_LOG_PATH if configured."""
    raw_path = os.environ.get("AXLERO_FEEDBACK_LOG_PATH", "").strip()
    if not raw_path:
        return 0
    log_path = Path(raw_path)
    if not log_path.exists():
        return 0

    loaded: List[Dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if text:
                    loaded.append(json.loads(text))
        app_state["feedback_log"] = loaded
    except Exception as e:
        print(f"[API WARNING] Failed to load persisted feedback JSONL: {e}")
        return 0
    return len(loaded)


def persist_feedback_entry(entry_dict: Dict[str, Any]) -> None:
    """Append a single feedback sign-off entry as JSONL when AXLERO_FEEDBACK_LOG_PATH is set."""
    raw_path = os.environ.get("AXLERO_FEEDBACK_LOG_PATH", "").strip()
    if not raw_path:
        return
    log_path = Path(raw_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry_dict) + "\n")


@app.post("/audit/feedback", response_model=AuditFeedbackEntry, summary="Record Radiologist Verification Sign-Off")
async def submit_audit_feedback(
    payload: AuditFeedbackRequest,
    _: None = Depends(verify_api_key),
):
    """Log clinician concordance verdict tied to the scan SHA-256 and AI prediction."""
    entry = AuditFeedbackEntry(
        feedback_id=str(uuid.uuid4()),
        recorded_at=datetime.now().isoformat(),
        **payload.model_dump(),
    )
    entry_dict = entry.model_dump()
    app_state.setdefault("feedback_log", []).append(entry_dict)
    persist_feedback_entry(entry_dict)
    return entry


@app.get("/audit/feedback", response_model=AuditFeedbackSummary, summary="Get Clinician Concordance Summary")
async def get_audit_feedback(
    scan_sha256: Optional[str] = Query(None, description="Optional SHA-256 scan digest filter"),
    verdict: Optional[str] = Query(None, description="Optional verdict filter: AGREE, DISAGREE, or INDETERMINATE"),
):
    """Return radiologist verification concordance metrics and recent sign-off entries."""
    return build_feedback_summary(scan_sha256=scan_sha256, verdict=verdict)


@app.get("/audit/feedback/export", summary="Export Radiologist Verification Sign-Off Audit CSV")
async def export_audit_feedback_csv(_: None = Depends(verify_api_key)):
    """Stream RFC 4180 CSV containing all logged radiologist verification sign-offs."""
    log: List[Dict[str, Any]] = app_state.setdefault("feedback_log", [])
    buf = io.StringIO()
    fieldnames = [
        "feedback_id",
        "recorded_at",
        "reviewer_id",
        "filename",
        "scan_sha256",
        "ai_prediction",
        "clinician_verdict",
        "final_clinical_label",
        "notes",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for item in log:
        writer.writerow({k: item.get(k, "") for k in fieldnames})

    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=axlero_clinician_signoff_audit.csv"},
    )


@app.get("/report/project-pdf", summary="Download Comprehensive Technical Project Report PDF")
async def download_project_report_pdf():
    """Serve the comprehensive technical project report PDF as a downloadable attachment."""
    pdf_path = base_dir / "reports" / "comprehensive_project_report.pdf"
    if not pdf_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Comprehensive project report PDF is not generated on disk.",
        )
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename="Axlero_Diagnostic_Lab_Project_Report.pdf",
    )


# --- Static Files & Dashboard UI Mounting ---
frontend_dir = base_dir / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend_app")


@app.get("/dashboard", include_in_schema=False)
async def dashboard_redirect():
    """Redirect /dashboard to the mounted frontend application."""
    return RedirectResponse(url="/app/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
