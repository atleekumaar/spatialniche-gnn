"""Hardware policy, reproducibility, and configuration utilities."""

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_config(config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_kaggle_environment() -> bool:
    """Detect whether execution is running inside a Kaggle kernel."""
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").exists()


def resolve_device(local_cpu_only: bool = True, requested_device: str | None = None) -> torch.device:
    """
    Enforce strict hardware policy:
    - Locally (outside Kaggle), when `local_cpu_only=True`, NEVER use discrete laptop GPU.
    - On Kaggle, allow CUDA GPU if available.
    """
    if requested_device == "cpu":
        return torch.device("cpu")

    if requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")

    if is_kaggle_environment():
        if requested_device in (None, "auto", "cuda") and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if local_cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and is_kaggle_environment():
        torch.cuda.manual_seed_all(seed)
