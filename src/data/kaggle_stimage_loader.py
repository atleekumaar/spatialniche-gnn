"""Kaggle-mounted STimage (GSE203612 + GSE213688) Breast Cancer Visium + H&E loader.

Reads real 10x Visium coordinates, gene counts, and full-resolution H&E tissue images
directly from `/kaggle/input/stimage-gse213688-gse203612/...` and extracts deep H&E
patch embeddings on GPU (no local dataset download).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.streaming_loader import BIOLOGICAL_MARKERS, RawSlide

STIMAGE_ROOT = Path("/kaggle/input/stimage-gse213688-gse203612/stimage_breast_router_v1/Visium")

BREAST_MARKERS = {
    "tumor": ["EPCAM", "KRT19", "KRT8", "ERBB2", "MKI67", "VEGFA"],
    "stroma": ["COL1A1", "POSTN", "FAP", "FN1", "SPP1", "MMP2", "MMP9"],
    "immune": ["CD3D", "PTPRC", "CD68", "CD163", "TGFB1", "CCL2"],
    "receptors": ["ITGAV", "ITGB1", "CD44", "TGFBR1", "TGFBR2", "CCR2", "SDC1", "KDR"],
    "housekeeping": ["ACTB", "GAPDH"],
}


def _find_count_csv(sample_id: str, root: Path = STIMAGE_ROOT) -> Path:
    """Handle Kaggle's nested `<sample>_count.csv/<sample>_count.csv` or flat layout."""
    p1 = root / "gene_exp" / f"{sample_id}_count.csv" / f"{sample_id}_count.csv"
    if p1.is_file():
        return p1
    p2 = root / "gene_exp" / f"{sample_id}_count.csv"
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Could not locate count CSV for {sample_id} under {root / 'gene_exp'}")


def _load_coord_csv(coord_path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Return (barcodes, spatial_xy, pixel_xy) from a Visium coord CSV."""
    barcodes: List[str] = []
    spatial_xy: List[List[float]] = []
    pixel_xy: List[List[float]] = []

    with coord_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        bc_col = cols[0]
        for c in ("barcode", "spot_barcode", "spot", "Unnamed: 0"):
            if c in cols:
                bc_col = c
                break

        # Pixel coordinates for H&E cropping
        px_x_col = next((c for c in ("pxl_col_in_fullres", "imagecol", "x_pixel", "x", "X") if c in cols), None)
        px_y_col = next((c for c in ("pxl_row_in_fullres", "imagerow", "y_pixel", "y", "Y") if c in cols), None)
        sp_x_col = next((c for c in ("array_col", "col", "x", "X", "pxl_col_in_fullres", "imagecol") if c in cols), None)
        sp_y_col = next((c for c in ("array_row", "row", "y", "Y", "pxl_row_in_fullres", "imagerow") if c in cols), None)

        if px_x_col is None or px_y_col is None:
            # Fallback to last two numeric columns
            px_x_col, px_y_col = cols[-2], cols[-1]
            sp_x_col, sp_y_col = cols[-2], cols[-1]

        for row in reader:
            bc = row[bc_col].strip().strip('"')
            barcodes.append(bc)
            pixel_xy.append([float(row[px_x_col]), float(row[px_y_col])])
            spatial_xy.append([float(row[sp_x_col]), float(row[sp_y_col])])

    return barcodes, np.asarray(spatial_xy, dtype=np.float32), np.asarray(pixel_xy, dtype=np.float32)


@torch.no_grad()
def _extract_he_embeddings(
    img_path: Path,
    pixel_xy: np.ndarray,
    device: torch.device,
    patch_half: int = 64,
    batch_size: int = 64,
) -> np.ndarray:
    """Crop real H&E patches around Visium spots and extract ResNet50 / ConvNeXt features on GPU."""
    import torchvision.models as models
    import torchvision.transforms.functional as TF

    Image.MAX_IMAGE_PIXELS = None
    wsi = Image.open(img_path).convert("RGB")
    w, h = wsi.size

    # Auto-detect if pixel_xy is normalized [0,1] or scaled differently
    px = pixel_xy.copy()
    if px[:, 0].max() <= 1.5 and px[:, 1].max() <= 1.5:
        px[:, 0] *= w
        px[:, 1] *= h

    try:
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        backbone.fc = nn.Identity()
    except Exception:
        backbone = models.resnet50(weights=None)
        backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    feats: List[np.ndarray] = []
    n = len(px)
    for start in range(0, n, batch_size):
        batch_tensors = []
        for cx, cy in px[start : start + batch_size]:
            x0 = max(0, int(round(cx)) - patch_half)
            y0 = max(0, int(round(cy)) - patch_half)
            x1 = min(w, x0 + 2 * patch_half)
            y1 = min(h, y0 + 2 * patch_half)
            if x1 <= x0 or y1 <= y0:
                crop = Image.new("RGB", (224, 224), (240, 240, 240))
            else:
                crop = wsi.crop((x0, y0, x1, y1)).resize((224, 224), Image.BILINEAR)
            t = TF.to_tensor(crop)
            batch_tensors.append(t)
        x_batch = torch.stack(batch_tensors, dim=0).to(device)
        x_batch = (x_batch - mean) / std
        emb = backbone(x_batch).cpu().numpy().astype(np.float32)
        feats.append(emb)

    return np.concatenate(feats, axis=0)


def load_stimage_slide(
    sample_id: str,
    device: torch.device,
    root: Path = STIMAGE_ROOT,
    max_spots: Optional[int] = 1200,
    selected_genes: Optional[List[str]] = None,
) -> RawSlide:
    """Load one real Breast Cancer Visium + H&E slide from Kaggle STimage dataset."""
    import pandas as pd

    coord_path = root / "coord" / f"{sample_id}_coord.csv"
    count_path = _find_count_csv(sample_id, root=root)
    img_path = root / "image" / f"{sample_id}.png"

    barcodes, spatial_xy, pixel_xy = _load_coord_csv(coord_path)
    df = pd.read_csv(count_path, index_col=0)

    # Orient matrix as (spots x genes)
    bc_set = set(barcodes)
    idx_overlap = len(bc_set.intersection(set(map(str, df.index))))
    col_overlap = len(bc_set.intersection(set(map(str, df.columns))))
    if col_overlap > idx_overlap:
        df = df.T
    df.index = df.index.astype(str)

    valid_bcs = [i for i, bc in enumerate(barcodes) if bc in df.index]
    if max_spots is not None and len(valid_bcs) > max_spots:
        valid_bcs = valid_bcs[:max_spots]

    sel_bcs = [barcodes[i] for i in valid_bcs]
    pos = spatial_xy[valid_bcs]
    px = pixel_xy[valid_bcs]

    sub_df = df.loc[sel_bcs]
    genes = [str(g) for g in sub_df.columns]
    raw_counts = sub_df.to_numpy(dtype=np.float32)
    lib_size = raw_counts.sum(axis=1, keepdims=True) + 1e-6
    expr = np.log1p((raw_counts / lib_size) * 1e4)

    gene_to_col = {g: j for j, g in enumerate(genes)}
    if selected_genes is not None:
        out_expr = np.zeros((len(sel_bcs), len(selected_genes)), dtype=np.float32)
        for j, g in enumerate(selected_genes):
            if g in gene_to_col:
                out_expr[:, j] = expr[:, gene_to_col[g]]
        out_genes = list(selected_genes)
    else:
        out_expr = expr
        out_genes = genes

    # Extract REAL deep H&E vision embeddings
    img_features = _extract_he_embeddings(img_path, px, device=device)

    return RawSlide(
        slide_id=sample_id,
        pos=pos,
        gene_expr=out_expr,
        img_features=img_features,
        gene_names=out_genes,
        labels=None,
    )


def load_stimage_pair(
    train_id: str,
    test_id: str,
    device: torch.device,
    max_spots: int = 1200,
    n_hvg: int = 512,
) -> Tuple[RawSlide, RawSlide]:
    """Load a cross-cohort Breast Cancer Visium + H&E pair with train-only HVG selection."""
    tr_full = load_stimage_slide(train_id, device=device, max_spots=max_spots)
    marker_flat = [g for grp in BREAST_MARKERS.values() for g in grp] + [
        g for grp in BIOLOGICAL_MARKERS.values() for g in grp
    ]
    gene_vars = tr_full.gene_expr.var(axis=0)
    top_idx = np.argsort(gene_vars)[::-1][:n_hvg]
    hvg_names = [tr_full.gene_names[i] for i in top_idx]

    tr_set = set(tr_full.gene_names)
    shared_genes: List[str] = []
    seen = set()
    for g in marker_flat + hvg_names:
        if g in tr_set and g not in seen:
            shared_genes.append(g)
            seen.add(g)

    tr_col = {g: i for i, g in enumerate(tr_full.gene_names)}
    sel_cols = [tr_col[g] for g in shared_genes]
    tr_aligned = RawSlide(
        slide_id=tr_full.slide_id,
        pos=tr_full.pos,
        gene_expr=tr_full.gene_expr[:, sel_cols],
        img_features=tr_full.img_features,
        gene_names=shared_genes,
        labels=None,
    )
    te_aligned = load_stimage_slide(
        test_id, device=device, max_spots=max_spots, selected_genes=shared_genes
    )
    return tr_aligned, te_aligned
