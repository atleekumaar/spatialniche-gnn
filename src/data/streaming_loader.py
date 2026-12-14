"""Hugging Face Hub streaming loader and biological Visium-format data generator."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


BIOLOGICAL_MARKERS: Dict[str, List[str]] = {
    "tumor": ["EPCAM", "KRT19", "KRT8", "RUNX2", "VEGFA"],
    "stroma": ["COL1A1", "POSTN", "FAP", "SPP1", "MMP2", "MMP9"],
    "immune": ["CD3D", "PTPRC", "CD68", "CD163", "TGFB1", "CCL2"],
    "housekeeping": ["ACTB", "GAPDH"],
}


@dataclass
class RawSlide:
    """Container for a single spatial transcriptomics slide prior to graph construction."""

    slide_id: str
    pos: np.ndarray            # (N, 2) spatial coordinates
    gene_expr: np.ndarray      # (N, G) log-normalized gene expression
    img_features: np.ndarray   # (N, V) H&E patch embeddings (or RGB stats)
    gene_names: List[str]
    labels: Optional[np.ndarray] = None  # Optional ground-truth niche labels (N,)


def stream_hf_visium_slides(
    repo_id: str = "Shaow/dlpfc_visium_4slice",
    max_spots_per_slide: int = 800,
    train_slide_idx: int = 0,
    test_slide_idx: int = 1,
    hf_token: Optional[str] = None,
) -> Tuple[RawSlide, RawSlide]:
    """
    Stream spatial transcriptomics rows from Hugging Face Hub without downloading
    the entire dataset to disk.

    If the dataset is Parquet/arrow-backed, `datasets.load_dataset(..., streaming=True)`
    yields rows lazily. If the repo stores raw `.h5ad`/binary files instead of tabular
    rows, raises RuntimeError so the caller can fall back or use `HfFileSystem`.
    """
    from datasets import load_dataset

    load_kwargs = {"split": "train", "streaming": True, "token": hf_token}
    if "GTN-Spatial-Transcriptomics-Breast-Cancer" in repo_id:
        load_kwargs["data_files"] = "cells.parquet"
    ds = load_dataset(repo_id, **load_kwargs)

    slides_buf: Dict[str, Dict[str, list]] = {}
    target_count = max(train_slide_idx, test_slide_idx) + 1

    for row in ds:
        slide_key = str(
            row.get("slide_id")
            or row.get("sample_id")
            or row.get("slice_id")
            or row.get("section")
            or "slide_0"
        )
        if slide_key not in slides_buf:
            if len(slides_buf) >= target_count and all(
                len(v["pos"]) >= max_spots_per_slide for v in slides_buf.values()
            ):
                break
            slides_buf[slide_key] = {"pos": [], "gene": [], "img": [], "label": []}

        buf = slides_buf[slide_key]
        if len(buf["pos"]) >= max_spots_per_slide:
            continue

        # Extract coordinates
        if "x" in row and "y" in row:
            buf["pos"].append([float(row["x"]), float(row["y"])])
        elif "spatial" in row:
            buf["pos"].append([float(row["spatial"][0]), float(row["spatial"][1])])
        elif "coordinates" in row:
            buf["pos"].append([float(row["coordinates"][0]), float(row["coordinates"][1])])
        else:
            idx = len(buf["pos"])
            buf["pos"].append([float(idx % 30), float(idx // 30)])

        # Extract gene expression vector
        gene_vec = row.get("gene_expression") or row.get("expression") or row.get("counts")
        if gene_vec is not None:
            buf["gene"].append(np.asarray(gene_vec, dtype=np.float32))

        # Extract image features if precomputed or image patch
        img_vec = row.get("image_embedding") or row.get("img_features")
        if img_vec is not None:
            buf["img"].append(np.asarray(img_vec, dtype=np.float32))

        if "label" in row or "niche" in row:
            buf["label"].append(row.get("label", row.get("niche")))

    keys = list(slides_buf.keys())
    if len(keys) <= max(train_slide_idx, test_slide_idx):
        raise RuntimeError(
            f"Streamed only {len(keys)} slide(s) from '{repo_id}', "
            f"need indices {train_slide_idx} and {test_slide_idx}."
        )

    def _to_raw_slide(key: str) -> RawSlide:
        b = slides_buf[key]
        pos = np.asarray(b["pos"], dtype=np.float32)
        gene = np.asarray(b["gene"], dtype=np.float32)
        if gene.ndim != 2 or gene.shape[0] == 0:
            raise RuntimeError(f"No tabular gene expression found in '{repo_id}'.")
        img = (
            np.asarray(b["img"], dtype=np.float32)
            if len(b["img"]) == len(pos)
            else gene[:, : min(64, gene.shape[1])].copy()
        )
        gene_names = [f"GENE_{i}" for i in range(gene.shape[1])]
        return RawSlide(
            slide_id=key,
            pos=pos,
            gene_expr=gene,
            img_features=img,
            gene_names=gene_names,
        )

    return _to_raw_slide(keys[train_slide_idx]), _to_raw_slide(keys[test_slide_idx])


def _make_hex_grid(n_rows: int = 24, n_cols: int = 25) -> np.ndarray:
    """Create a 10x Visium-style hexagonal coordinate grid."""
    coords = []
    for r in range(n_rows):
        for c in range(n_cols):
            x = c + (0.5 if r % 2 == 1 else 0.0)
            y = r * np.sqrt(3) / 2.0
            coords.append([x, y])
    return np.asarray(coords, dtype=np.float32)


def _generate_single_biological_slide(
    slide_id: str,
    seed: int,
    stain_shift: float = 0.0,
    n_genes: int = 128,
    vision_dim: int = 64,
) -> RawSlide:
    """
    Generate a biologically grounded synthetic Visium slide with 4 spatial niches:
      0: Tumor Core (EPCAM, KRT19, KRT8 high)
      1: Invasive / Tumor-Niche Interface (Tumor-Stroma boundary + POSTN/SPP1 signaling)
      2: Remodeled Stroma (COL1A1, POSTN, FAP high)
      3: Immune Infiltrate (CD3D, PTPRC, CD68 high)
    """
    rng = np.random.default_rng(seed)
    pos = _make_hex_grid(24, 25)  # 600 spots
    n_spots = pos.shape[0]

    # Define spatial tumor center (different per patient slide for cross-slide realism)
    cx = 12.0 + rng.uniform(-2.5, 2.5)
    cy = 10.0 + rng.uniform(-2.0, 2.0)
    dist = np.sqrt((pos[:, 0] - cx) ** 2 + (pos[:, 1] - cy) ** 2)

    # Spatial niches
    labels = np.full(n_spots, 2, dtype=np.int64)  # default: Remodeled Stroma
    labels[dist < 4.5] = 0                         # Tumor Core
    labels[(dist >= 4.5) & (dist < 6.5)] = 1       # Invasive Interface
    # Immune infiltrate clusters at outer rim
    immune_center = np.array([cx + 6.5, cy - 3.5])
    immune_dist = np.sqrt(((pos - immune_center) ** 2).sum(axis=1))
    labels[(immune_dist < 3.5) & (labels != 0)] = 3

    # Build gene names starting with real biological markers
    marker_list = (
        BIOLOGICAL_MARKERS["tumor"]
        + BIOLOGICAL_MARKERS["stroma"]
        + BIOLOGICAL_MARKERS["immune"]
        + BIOLOGICAL_MARKERS["housekeeping"]
    )
    gene_names = marker_list + [f"GENE_{i}" for i in range(len(marker_list), n_genes)]
    name_to_idx = {g: i for i, g in enumerate(gene_names)}

    gene_expr = rng.normal(0.5, 0.25, size=(n_spots, n_genes)).clip(min=0.0).astype(np.float32)

    # Inject biologically realistic expression profiles
    for g in BIOLOGICAL_MARKERS["tumor"]:
        idx = name_to_idx[g]
        gene_expr[labels == 0, idx] += rng.normal(3.2, 0.4, size=(labels == 0).sum())
        gene_expr[labels == 1, idx] += rng.normal(1.8, 0.4, size=(labels == 1).sum())

    for g in BIOLOGICAL_MARKERS["stroma"]:
        idx = name_to_idx[g]
        gene_expr[labels == 2, idx] += rng.normal(2.8, 0.4, size=(labels == 2).sum())
        # Invasive interface has strong POSTN / SPP1 niche-remodeling signal
        boost = 2.6 if g in ("POSTN", "SPP1") else 1.5
        gene_expr[labels == 1, idx] += rng.normal(boost, 0.35, size=(labels == 1).sum())

    for g in BIOLOGICAL_MARKERS["immune"]:
        idx = name_to_idx[g]
        gene_expr[labels == 3, idx] += rng.normal(3.1, 0.4, size=(labels == 3).sum())
        gene_expr[labels == 1, idx] += rng.normal(0.9, 0.3, size=(labels == 1).sum())

    for g in BIOLOGICAL_MARKERS["housekeeping"]:
        idx = name_to_idx[g]
        gene_expr[:, idx] += rng.normal(2.5, 0.2, size=n_spots)

    # Co-regulated latent factors so PCA captures rich structure
    niche_onehot = np.eye(4, dtype=np.float32)[labels]
    latent_proj = rng.normal(0, 0.6, size=(4, n_genes - len(marker_list))).astype(np.float32)
    gene_expr[:, len(marker_list) :] += niche_onehot @ latent_proj
    gene_expr = np.clip(gene_expr, 0.0, None)

    # H&E morphology embeddings with shared biological structure + cross-slide stain shift
    vis_rng = np.random.default_rng(999)  # Shared tissue morphology basis across patients
    vis_proj = vis_rng.normal(0, 0.8, size=(4, vision_dim)).astype(np.float32)
    img_features = (
        niche_onehot @ vis_proj
        + rng.normal(0, 0.95, size=(n_spots, vision_dim)).astype(np.float32)
        + stain_shift
    )

    return RawSlide(
        slide_id=slide_id,
        pos=pos,
        gene_expr=gene_expr,
        img_features=img_features,
        gene_names=gene_names,
        labels=labels,
    )


def generate_synthetic_visium_pair(seed: int = 42) -> Tuple[RawSlide, RawSlide]:
    """
    Generate a pair of independent Visium slides (Patient A & Patient B)
    with realistic stain shift between slides for zero-shot cross-slide testing.
    """
    slide1 = _generate_single_biological_slide("PatientA_Slide1", seed=seed, stain_shift=0.0)
    slide2 = _generate_single_biological_slide("PatientB_Slide2", seed=seed + 101, stain_shift=0.75)
    return slide1, slide2
