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


def stream_hf_luad_slide(
    slide_id: str,
    repo_id: str = "HarshaSrirangam/luadmil-processed-visium",
    max_spots: Optional[int] = 1500,
    selected_genes: Optional[List[str]] = None,
    hf_token: Optional[str] = None,
) -> RawSlide:
    """
    Stream a single real 10x Visium Human LUAD slide directly into memory from
    Hugging Face Hub via HfFileSystem without downloading the dataset to disk.
    """
    import csv
    import gzip
    import io
    from huggingface_hub import HfFileSystem
    from scipy.io import mmread

    fs = HfFileSystem(token=hf_token)
    base = f"datasets/{repo_id}/{slide_id}"

    with fs.open(f"{base}/barcodes.tsv", "r", encoding="utf-8") as f:
        barcodes = [line.strip().strip('"') for line in f if line.strip()]

    with fs.open(f"{base}/genes.tsv", "r", encoding="utf-8") as f:
        genes = [line.strip().split("\t")[0].strip('"') for line in f if line.strip()]

    with fs.open(f"{base}/expression_counts.mtx.gz", "rb") as f:
        raw_bytes = f.read()
    with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as gz:
        mat = mmread(gz).tocsr()  # typically (n_genes, n_spots) or (n_spots, n_genes)

    if mat.shape[0] == len(genes) and mat.shape[1] == len(barcodes):
        counts = mat.T.tocsr()
    elif mat.shape[0] == len(barcodes) and mat.shape[1] == len(genes):
        counts = mat
    else:
        raise RuntimeError(
            f"Matrix shape {mat.shape} does not match {len(barcodes)} barcodes x {len(genes)} genes."
        )

    # Spatial coordinates
    coord_map: Dict[str, Tuple[float, float]] = {}
    with fs.open(f"{base}/spatial_coordinates.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bc = row["spot_barcode"].strip('"')
            coord_map[bc] = (float(row["x"]), float(row["y"]))

    # CARD cell-type deconvolution proportions -> 4 biological niche classes
    prop_map: Dict[str, np.ndarray] = {}
    with fs.open(f"{base}/card_proportions.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bc = row["spot_barcode"].strip('"')
            epi = float(row.get("Epithelial", 0.0))
            mac = float(row.get("Macrophage", 0.0))
            tcell = float(row.get("T cell", 0.0))
            bcell = float(row.get("B cell", 0.0))
            fib = float(row.get("Fibroblast", 0.0))
            prop_map[bc] = np.array([epi, mac, tcell + bcell, fib], dtype=np.float32)

    valid_idx = [i for i, bc in enumerate(barcodes) if bc in coord_map and bc in prop_map]
    if max_spots is not None and len(valid_idx) > max_spots:
        valid_idx = valid_idx[:max_spots]

    pos = np.asarray([coord_map[barcodes[i]] for i in valid_idx], dtype=np.float32)
    props = np.asarray([prop_map[barcodes[i]] for i in valid_idx], dtype=np.float32)

    # 0: Tumor Core, 1: Invasive Interface (Epithelial + Fibroblast/Macrophage),
    # 2: Remodeled Stroma, 3: Immune Infiltrate
    epi_v, mac_v, lym_v, fib_v = props[:, 0], props[:, 1], props[:, 2], props[:, 3]
    imm_v = mac_v + lym_v
    labels = np.full(len(valid_idx), 2, dtype=np.int64)
    core_scores = np.stack([epi_v, fib_v, imm_v], axis=1)
    best_core = core_scores.argmax(axis=1)
    labels[best_core == 0] = 0
    labels[best_core == 1] = 2
    labels[best_core == 2] = 3
    invasive_mask = (epi_v >= 0.18) & ((fib_v >= 0.12) | (mac_v >= 0.12))
    labels[invasive_mask] = 1

    # Log1p CPM-like normalization
    sub = counts[valid_idx, :].toarray().astype(np.float32)
    lib_size = sub.sum(axis=1, keepdims=True) + 1e-6
    expr = np.log1p((sub / lib_size) * 1e4)

    # Align or select genes
    gene_to_col = {g: j for j, g in enumerate(genes)}
    if selected_genes is not None:
        aligned = np.zeros((len(valid_idx), len(selected_genes)), dtype=np.float32)
        for j, g in enumerate(selected_genes):
            if g in gene_to_col:
                aligned[:, j] = expr[:, gene_to_col[g]]
        out_expr = aligned
        out_genes = list(selected_genes)
    else:
        out_expr = expr
        out_genes = genes

    # Spatial microenvironment context: k=6 neighbor-averaged expression of top-64 dims
    from sklearn.neighbors import NearestNeighbors
    sub_64 = out_expr[:, : min(64, out_expr.shape[1])]
    k_ctx = min(7, len(pos))
    nbrs = NearestNeighbors(n_neighbors=k_ctx).fit(pos)
    _, nbr_idx = nbrs.kneighbors(pos)
    img_features = np.asarray(
        [sub_64[nbr_idx[i, 1:]].mean(axis=0) if k_ctx > 1 else sub_64[i] for i in range(len(pos))],
        dtype=np.float32,
    )

    return RawSlide(
        slide_id=slide_id,
        pos=pos,
        gene_expr=out_expr,
        img_features=img_features,
        gene_names=out_genes,
        labels=labels,
    )


def stream_hf_luad_pair(
    train_slide_id: str = "emtab_P10_T1",
    test_slide_id: str = "emtab_P15_T1",
    repo_id: str = "HarshaSrirangam/luadmil-processed-visium",
    max_spots: Optional[int] = 1500,
    n_hvg: int = 512,
    hf_token: Optional[str] = None,
) -> Tuple[RawSlide, RawSlide]:
    """
    Stream a cross-patient LUAD 10x Visium train/test pair with a shared gene vocabulary
    (all biological markers + top variable genes from the training slide only).
    """
    train_full = stream_hf_luad_slide(
        train_slide_id, repo_id=repo_id, max_spots=max_spots, hf_token=hf_token
    )
    # Select biological markers + receptors + top-variance HVGs on train slide ONLY (no test leakage)
    marker_flat = [g for grp in BIOLOGICAL_MARKERS.values() for g in grp] + [
        "ITGAV", "ITGB1", "CD44", "TGFBR1", "TGFBR2", "CCR2", "SDC1", "KDR"
    ]
    gene_vars = train_full.gene_expr.var(axis=0)
    top_idx = np.argsort(gene_vars)[::-1][:n_hvg]
    hvg_names = [train_full.gene_names[i] for i in top_idx]
    train_gene_set = set(train_full.gene_names)
    shared_genes = []
    seen = set()
    for g in marker_flat + hvg_names:
        if g in train_gene_set and g not in seen:
            shared_genes.append(g)
            seen.add(g)

    train_col = {g: i for i, g in enumerate(train_full.gene_names)}
    sel_cols = [train_col[g] for g in shared_genes]
    train_aligned = RawSlide(
        slide_id=train_full.slide_id,
        pos=train_full.pos,
        gene_expr=train_full.gene_expr[:, sel_cols],
        img_features=train_full.gene_expr[:, sel_cols[: min(64, len(sel_cols))]],
        gene_names=shared_genes,
        labels=train_full.labels,
    )
    test_aligned = stream_hf_luad_slide(
        test_slide_id,
        repo_id=repo_id,
        max_spots=max_spots,
        selected_genes=shared_genes,
        hf_token=hf_token,
    )
    return train_aligned, test_aligned
