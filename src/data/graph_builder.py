"""Spatial k-NN graph construction, leak-free PCA/stain normalization, and PyTorch data container."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data.streaming_loader import BIOLOGICAL_MARKERS, RawSlide


NICHE_NAMES: Dict[int, str] = {
    0: "Tumor Core",
    1: "Invasive Interface",
    2: "Remodeled Stroma",
    3: "Immune Infiltrate",
}


@dataclass
class SpatialGraphData:
    """Lightweight PyTorch graph container (compatible with both pure PyTorch and PyG)."""

    slide_id: str
    x_gene: torch.Tensor       # (N, D_g)
    x_img: torch.Tensor        # (N, D_v)
    y: torch.Tensor            # (N,) int64 niche labels
    pos: torch.Tensor          # (N, 2) spatial coordinates
    edge_index: torch.Tensor   # (2, E) [src, dst]
    edge_attr: torch.Tensor    # (E, 3) [norm_prox, gene_cos_sim, img_cos_sim]
    gene_names: List[str]
    raw_gene_expr: np.ndarray  # (N, G) retained for in-silico knock-out perturbation

    @property
    def num_nodes(self) -> int:
        return self.x_gene.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    def to(self, device: torch.device) -> "SpatialGraphData":
        return SpatialGraphData(
            slide_id=self.slide_id,
            x_gene=self.x_gene.to(device),
            x_img=self.x_img.to(device),
            y=self.y.to(device),
            pos=self.pos.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            gene_names=self.gene_names,
            raw_gene_expr=self.raw_gene_expr,
        )


def _cosine_sim_edges(feats: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute cosine similarity along directed graph edges."""
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    normed = feats / norms
    return np.sum(normed[src] * normed[dst], axis=1).astype(np.float32)


def build_visium_knn_graph(
    pos: np.ndarray,
    x_gene: np.ndarray,
    x_img: np.ndarray,
    k: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct a directed k-NN spatial graph (k=6 for Visium hexagonal grid)
    with 3 biological/spatial edge attributes:
      0: Normalized spatial proximity (1 - d_ij / d_max)
      1: Gene expression cosine similarity
      2: Histology morphology cosine similarity
    """
    n_spots = pos.shape[0]
    k_eff = min(k, max(1, n_spots - 1))
    tree = cKDTree(pos)
    dists, indices = tree.query(pos, k=k_eff + 1)

    # Exclude self-loop at column 0; add explicit self-loops later if needed
    nbr_dists = dists[:, 1:]
    nbr_idx = indices[:, 1:]

    src = np.repeat(np.arange(n_spots, dtype=np.int64), k_eff)
    dst = nbr_idx.reshape(-1).astype(np.int64)
    flat_dists = nbr_dists.reshape(-1).astype(np.float32)

    max_dist = float(flat_dists.max()) + 1e-8
    norm_prox = (1.0 - flat_dists / max_dist).astype(np.float32)
    gene_sim = _cosine_sim_edges(x_gene, src, dst)
    img_sim = _cosine_sim_edges(x_img, src, dst)

    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
    edge_attr = torch.tensor(np.stack([norm_prox, gene_sim, img_sim], axis=1), dtype=torch.float32)
    return edge_index, edge_attr


def infer_biological_labels(raw: RawSlide, k: int = 6) -> np.ndarray:
    """
    Assign 4 biological niche labels objectively using marker gene scoring
    and spatial neighborhood boundary detection (when labels are not provided).
    """
    if raw.labels is not None:
        return raw.labels.astype(np.int64)

    name_to_idx = {g: i for i, g in enumerate(raw.gene_names)}

    def _score(markers: List[str]) -> np.ndarray:
        cols = [name_to_idx[m] for m in markers if m in name_to_idx]
        if not cols:
            return np.zeros(raw.pos.shape[0], dtype=np.float32)
        return raw.gene_expr[:, cols].mean(axis=1)

    tumor_s = _score(BIOLOGICAL_MARKERS["tumor"])
    stroma_s = _score(BIOLOGICAL_MARKERS["stroma"])
    immune_s = _score(BIOLOGICAL_MARKERS["immune"])

    scores = np.stack([tumor_s, stroma_s, immune_s], axis=1)
    if np.allclose(scores, 0):
        # Fallback if dataset uses anonymized gene IDs: variance-based proxy
        q33, q66 = np.quantile(raw.gene_expr.mean(axis=1), [0.33, 0.66])
        m = raw.gene_expr.mean(axis=1)
        base = np.where(m > q66, 0, np.where(m > q33, 2, 3))
    else:
        dominant = np.argmax(scores, axis=1)
        base = np.where(dominant == 0, 0, np.where(dominant == 1, 2, 3))

    # Detect Invasive Interface (Class 1): Tumor or Stroma spots bordering the other compartment
    tree = cKDTree(raw.pos)
    _, nbrs = tree.query(raw.pos, k=min(k + 1, raw.pos.shape[0]))
    labels = base.copy()
    for i in range(len(base)):
        nbr_classes = set(base[nbrs[i, 1:]].tolist())
        if base[i] == 0 and (2 in nbr_classes or 3 in nbr_classes):
            labels[i] = 1
        elif base[i] in (2, 3) and (0 in nbr_classes):
            labels[i] = 1
    return labels.astype(np.int64)


class MultimodalFeatureProcessor:
    """
    Fits scalers and PCA strictly on the Training Slide (Slide 1)
    and transforms unseen Test Slides (Slide 2) without data leakage.
    """

    def __init__(self, gene_pca_dim: int = 64, vision_pca_dim: int = 64, use_stain_norm: bool = True, seed: int = 42):
        self.gene_pca_dim = gene_pca_dim
        self.vision_pca_dim = vision_pca_dim
        self.use_stain_norm = use_stain_norm
        self.seed = seed
        self.gene_scaler = StandardScaler()
        self.gene_pca: Optional[PCA] = None
        self.img_scaler = StandardScaler()
        self.img_pca: Optional[PCA] = None

    @staticmethod
    def _stain_normalize(img_feats: np.ndarray) -> np.ndarray:
        """Per-slide channel-wise z-score normalization to mitigate H&E stain shift."""
        mean = img_feats.mean(axis=0, keepdims=True)
        std = img_feats.std(axis=0, keepdims=True) + 1e-6
        return ((img_feats - mean) / std).astype(np.float32)

    def fit_transform_pair(
        self, train_slide: RawSlide, test_slide: RawSlide, k: int = 6
    ) -> Tuple[SpatialGraphData, SpatialGraphData]:
        """Fit on train_slide, transform both, and build spatial graphs."""
        # 1. Gene PCA (fit strictly on train_slide, clipped to [-4, 4] to avoid OOD KO shocks)
        g_train_scaled = np.clip(self.gene_scaler.fit_transform(train_slide.gene_expr), -4.0, 4.0)
        g_test_scaled = np.clip(self.gene_scaler.transform(test_slide.gene_expr), -4.0, 4.0)

        g_dim = min(self.gene_pca_dim, g_train_scaled.shape[0], g_train_scaled.shape[1])
        self.gene_pca = PCA(n_components=g_dim, random_state=self.seed)
        g_train_pca = self.gene_pca.fit_transform(g_train_scaled).astype(np.float32)
        g_test_pca = self.gene_pca.transform(g_test_scaled).astype(np.float32)

        # 2. Vision features + optional Stain Normalization
        v_train_in = self._stain_normalize(train_slide.img_features) if self.use_stain_norm else train_slide.img_features
        v_test_in = self._stain_normalize(test_slide.img_features) if self.use_stain_norm else test_slide.img_features

        v_train_scaled = self.img_scaler.fit_transform(v_train_in)
        v_test_scaled = self.img_scaler.transform(v_test_in)

        v_dim = min(self.vision_pca_dim, v_train_scaled.shape[0], v_train_scaled.shape[1])
        self.img_pca = PCA(n_components=v_dim, random_state=self.seed)
        v_train_pca = self.img_pca.fit_transform(v_train_scaled).astype(np.float32)
        v_test_pca = self.img_pca.transform(v_test_scaled).astype(np.float32)

        train_graph = self._build_graph_obj(train_slide, g_train_pca, v_train_pca, k=k)
        test_graph = self._build_graph_obj(test_slide, g_test_pca, v_test_pca, k=k)
        return train_graph, test_graph

    def transform_gene_only(self, raw_gene_expr: np.ndarray) -> torch.Tensor:
        """Transform perturbed gene expression using the frozen train-fitted scaler & PCA."""
        assert self.gene_pca is not None, "Processor must be fitted before transform_gene_only."
        scaled = np.clip(self.gene_scaler.transform(raw_gene_expr), -4.0, 4.0)
        pca_feats = self.gene_pca.transform(scaled).astype(np.float32)
        return torch.tensor(pca_feats, dtype=torch.float32)

    @staticmethod
    def _build_graph_obj(
        slide: RawSlide, x_gene: np.ndarray, x_img: np.ndarray, k: int
    ) -> SpatialGraphData:
        edge_index, edge_attr = build_visium_knn_graph(slide.pos, x_gene, x_img, k=k)
        labels = infer_biological_labels(slide, k=k)
        return SpatialGraphData(
            slide_id=slide.slide_id,
            x_gene=torch.tensor(x_gene, dtype=torch.float32),
            x_img=torch.tensor(x_img, dtype=torch.float32),
            y=torch.tensor(labels, dtype=torch.long),
            pos=torch.tensor(slide.pos, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=edge_attr,
            gene_names=slide.gene_names,
            raw_gene_expr=slide.gene_expr.copy(),
        )
