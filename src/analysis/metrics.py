"""Evaluation metrics: Macro-F1, ARI, Invasive Boundary Precision, and Hardware Benchmarks."""

import time
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, f1_score, precision_score

from src.data.graph_builder import SpatialGraphData
from src.models.spatial_niche_gnn import SpatialNicheModel


def compute_niche_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute classification + biological boundary metrics:
      - macro_f1: Balanced performance across all 4 niches
      - ari: Adjusted Rand Index for spatial domain clustering agreement
      - invasive_precision: Precision specifically on Class 1 (Invasive Interface)
      - invasive_f1: F1 score specifically on Class 1 (Invasive Interface)
    """
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ari = float(adjusted_rand_score(y_true, y_pred))

    # Class 1 = Invasive / Tumor-Niche Interface
    inv_prec = float(precision_score(y_true == 1, y_pred == 1, zero_division=0))
    inv_f1 = float(f1_score(y_true == 1, y_pred == 1, zero_division=0))
    return {
        "macro_f1": round(macro_f1, 4),
        "ari": round(ari, 4),
        "invasive_precision": round(inv_prec, 4),
        "invasive_f1": round(inv_f1, 4),
    }


def compute_calibration_and_uncertainty(
    probs: np.ndarray,
    y_true: np.ndarray,
    entropy: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Compute Expected Calibration Error (ECE) and verify whether predictive
    uncertainty (MC-Dropout entropy) peaks at the Invasive Interface.
    """
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float32)

    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += float(np.abs(accuracies[mask].mean() - confidences[mask].mean()) * mask.mean())

    inv_mask = y_true == 1
    inv_ent = float(entropy[inv_mask].mean()) if inv_mask.any() else 0.0
    non_inv_ent = float(entropy[~inv_mask].mean()) if (~inv_mask).any() else 0.0
    return {
        "ece": round(ece, 4),
        "invasive_entropy_mean": round(inv_ent, 4),
        "non_invasive_entropy_mean": round(non_inv_ent, 4),
    }


@torch.no_grad()
def benchmark_inference(
    model: SpatialNicheModel,
    data: SpatialGraphData,
    device: torch.device,
    runs: int = 10,
) -> Dict[str, float]:
    """Measure inference latency scaled to 10,000 spots and peak memory."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(data)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    latency_10k_ms = elapsed_ms * (10000.0 / max(1, data.num_nodes))

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "latency_ms": round(elapsed_ms, 2),
        "latency_10k_ms": round(latency_10k_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
