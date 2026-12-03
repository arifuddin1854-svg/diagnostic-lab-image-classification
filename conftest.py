"""Pytest Configuration and Thread Safety Hooks for Axlero Diagnostic Lab.

Ensures OpenMP thread safety and deterministic CPU/GPU behavior during
high-throughput convolutional network testing across Windows environments.
"""

import os
import sys
from pathlib import Path

# Enforce single-thread execution in OpenMP and MKL to prevent Windows access violations
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# Permit MLflow local filesystem tracking across MLflow >= 3.x CI environments
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# Ensure repository root is on sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import torch

# Limit PyTorch inter-op and intra-op threads during test sessions
try:
    torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(1)
except Exception:
    pass
