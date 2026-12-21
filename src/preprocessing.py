"""Image Preprocessing & Augmentation Pipeline

Axlero AI Diagnostic System
Implements:
1. Image loading and channel standardization (RGB conversion).
2. Resolution standardization (224x224 pixels).
3. Training-only dynamic data augmentation (rotation, horizontal flip, color jitter).
4. Deterministic validation and testing transformations.
5. ImageNet normalization and inverse normalization for Grad-CAM visualization.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision.transforms as T

# Standard ImageNet parameters for transfer learning backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = (224, 224)


def standardize_pil_to_rgb(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation transposition and convert any radiograph (incl. 16-bit 'I;16'/'F') to 8-bit RGB."""
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    if img.mode.startswith("I") or img.mode == "F":
        arr = np.asarray(img, dtype=np.float32)
        arr_min = float(np.min(arr))
        arr_max = float(np.max(arr))
        if arr_max > arr_min:
            scaled = ((arr - arr_min) / (arr_max - arr_min) * 255.0).clip(0, 255).astype(np.uint8)
        else:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        return Image.fromarray(scaled, mode="L").convert("RGB")
    return img.convert("RGB")


def load_image(image_path: Union[str, Path]) -> Image.Image:
    """Load an image from disk and standardize to 3-channel RGB.

    Handles 16-bit grayscale ('I;16'), single-channel grayscale ('L'), RGBA, and palette formats.
    """
    with Image.open(image_path) as img:
        img_rgb = standardize_pil_to_rgb(img)
    return img_rgb


def get_train_transforms(image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE) -> T.Compose:
    """Return PyTorch data augmentation pipeline for training data only.

    Includes clinical-safe spatial transformations:
    - Random Resized Crop (scale: 0.8 to 1.0)
    - Random Horizontal Flip (simulates symmetric anatomical projection)
    - Gentle Rotation (+/- 10 degrees, mimicking slight patient posture tilt)
    - Subtle Color Jitter (brightness & contrast variance in radiograph exposure)
    - Tensor conversion and ImageNet normalization
    """
    return T.Compose([
        T.Resize((int(image_size[0] * 1.1), int(image_size[1] * 1.1))),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE) -> T.Compose:
    """Return deterministic transformations for validation, testing, and production inference.

    Strictly applies NO random transformations to guarantee evaluation reproducibility.
    """
    return T.Compose([
        T.Resize(image_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Invert ImageNet normalization for Grad-CAM overlays and clinical visualization.

    Args:
        tensor: Normalized PyTorch tensor of shape (3, H, W) or (1, 3, H, W).

    Returns:
        numpy uint8 array of shape (H, W, 3) in range [0, 255].
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    t = tensor.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    t = t * std + mean
    t = torch.clamp(t, 0.0, 1.0)

    # Convert to (H, W, C) numpy array [0, 255]
    np_img = (t.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return np_img


def preprocess_pil_image(img: Image.Image, image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE) -> torch.Tensor:
    """Preprocess a single PIL Image for model inference.

    Returns:
        PyTorch tensor of shape (1, 3, H, W).
    """
    transform = get_eval_transforms(image_size)
    tensor = transform(standardize_pil_to_rgb(img))
    return tensor.unsqueeze(0)


def assess_radiograph_quality(img: Image.Image) -> Dict[str, Any]:
    """Evaluate technical image quality metrics for clinical radiograph triage.

    Checks native resolution, exposure brightness, dynamic contrast, and aspect ratio.
    Emits structured diagnostic warnings without blocking emergency triage inference.
    """
    width, height = img.size
    gray_arr = np.asarray(standardize_pil_to_rgb(img).convert("L"), dtype=np.float32)

    mean_brightness = float(np.mean(gray_arr))
    std_contrast = float(np.std(gray_arr))
    aspect_ratio = float(width / max(height, 1))

    warnings: List[str] = []
    if min(width, height) < 150:
        warnings.append("LOW_RESOLUTION")
    if std_contrast < 18.0:
        warnings.append("LOW_CONTRAST")
    if mean_brightness < 30.0:
        warnings.append("UNDEREXPOSED")
    elif mean_brightness > 225.0:
        warnings.append("OVEREXPOSED")
    if aspect_ratio < 0.5 or aspect_ratio > 2.2:
        warnings.append("EXTREME_ASPECT_RATIO")

    return {
        "quality_status": "OPTIMAL" if not warnings else "SUBOPTIMAL",
        "warnings": warnings,
        "resolution": [int(width), int(height)],
        "mean_brightness": round(mean_brightness, 2),
        "std_contrast": round(std_contrast, 2),
        "aspect_ratio": round(aspect_ratio, 3),
    }
