"""Pure-PyTorch implementations of published Spatial Transcriptomics SOTA baselines.

Implements:
  - STAGATEModel (Dong & Zhang, Nat. Commun. 2022): Spatial GAT Autoencoder
  - GraphSTModel (Long et al., Nat. Commun. 2023): Graph Self-Supervised Contrastive Learning
  - SpaGCNModel  (Hu et al., Nat. Methods 2021): Spatial + Morphology-Weighted GCN

All models expose the unified SpatialNicheModel interface:
  - forward(data) -> (logits, attn_weights_or_none)
  - compute_aux_loss(data) -> scalar auxiliary self-supervised/reconstruction loss
  - predict_with_uncertainty(data, mc_samples) -> (probs, entropy, attn)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.graph_builder import SpatialGraphData
from src.models.spatial_niche_gnn import GATv2Layer, GCNLayer


class _BaseSOTAModel(nn.Module):
    """Shared MC-Dropout uncertainty and auxiliary loss mixin."""

    def compute_aux_loss(self, data: SpatialGraphData) -> torch.Tensor:
        return torch.tensor(0.0, device=data.x_gene.device, dtype=data.x_gene.dtype)

    @torch.no_grad()
    def predict_with_uncertainty(
        self, data: SpatialGraphData, mc_samples: int = 15
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        was_training = self.training
        self.train()
        probs_list: List[torch.Tensor] = []
        attn_accum: Optional[torch.Tensor] = None

        for _ in range(mc_samples):
            logits, attn = self.forward(data)
            probs_list.append(F.softmax(logits, dim=-1))
            if attn is not None:
                attn_accum = attn if attn_accum is None else (attn_accum + attn)

        self.train(was_training)
        mean_probs = torch.stack(probs_list, dim=0).mean(dim=0)
        entropy = -(mean_probs * torch.log(mean_probs + 1e-9)).sum(dim=-1)
        mean_attn = attn_accum / mc_samples if attn_accum is not None else None
        return mean_probs, entropy, mean_attn


class STAGATEModel(_BaseSOTAModel):
    """STAGATE-style Spatial Graph Attention Autoencoder + Niche Classifier."""

    def __init__(
        self,
        gene_dim: int,
        hidden_dim: int = 64,
        edge_dim: int = 3,
        num_classes: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout_p = dropout
        self.enc1 = GATv2Layer(gene_dim, hidden_dim, heads=1, edge_dim=edge_dim, dropout=dropout)
        self.enc2 = GATv2Layer(hidden_dim, hidden_dim // 2, heads=1, edge_dim=edge_dim, dropout=dropout)
        self.dec1 = GATv2Layer(hidden_dim // 2, hidden_dim, heads=1, edge_dim=edge_dim, dropout=dropout)
        self.dec2 = nn.Linear(hidden_dim, gene_dim)
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

    def encode(self, data: SpatialGraphData) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.enc1(data.x_gene, data.edge_index, data.edge_attr)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout_p, training=self.training)
        z, attn = self.enc2(h, data.edge_index, data.edge_attr)
        return z, attn

    def forward(self, data: SpatialGraphData) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z, attn = self.encode(data)
        logits = self.classifier(F.dropout(z, p=self.dropout_p, training=self.training))
        return logits, attn

    def compute_aux_loss(self, data: SpatialGraphData) -> torch.Tensor:
        z, _ = self.encode(data)
        h_dec, _ = self.dec1(z, data.edge_index, data.edge_attr)
        recon = self.dec2(F.elu(h_dec))
        return 0.2 * F.mse_loss(recon, data.x_gene)


class GraphSTModel(_BaseSOTAModel):
    """GraphST-style Graph Self-Supervised Contrastive Learning (DGI) + Classifier."""

    def __init__(
        self,
        gene_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout_p = dropout
        self.gcn1 = GCNLayer(gene_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.disc = nn.Bilinear(hidden_dim, hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def encode_features(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gcn1(x, edge_index))
        h = F.dropout(h, p=self.dropout_p, training=self.training)
        return self.gcn2(h, edge_index)

    def forward(self, data: SpatialGraphData) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.encode_features(data.x_gene, data.edge_index)
        logits = self.classifier(F.dropout(z, p=self.dropout_p, training=self.training))
        return logits, None

    def compute_aux_loss(self, data: SpatialGraphData) -> torch.Tensor:
        z_pos = self.encode_features(data.x_gene, data.edge_index)
        perm = torch.randperm(data.x_gene.shape[0], device=data.x_gene.device)
        z_neg = self.encode_features(data.x_gene[perm], data.edge_index)
        summary = torch.sigmoid(z_pos.mean(dim=0, keepdim=True)).expand_as(z_pos)

        pos_score = self.disc(z_pos, summary).squeeze(-1)
        neg_score = self.disc(z_neg, summary).squeeze(-1)
        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        return 0.2 * (pos_loss + neg_loss)


class SpaGCNModel(_BaseSOTAModel):
    """SpaGCN-style Spatial + Morphology-Weighted Graph Convolutional Network."""

    def __init__(
        self,
        gene_dim: int,
        img_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout_p = dropout
        self.lin_in = nn.Linear(gene_dim, hidden_dim)
        self.lin1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def _weighted_agg(self, h: torch.Tensor, data: SpatialGraphData) -> torch.Tensor:
        src, dst = data.edge_index[0], data.edge_index[1]
        # Edge attr: [norm_dist, gene_cos, img_cos] -> combine spatial proximity & morphology similarity
        w = torch.exp(-data.edge_attr[:, 0]) * torch.clamp(data.edge_attr[:, 2] + 1.0, min=0.1)
        num_nodes = h.shape[0]
        deg = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        deg.scatter_add_(0, dst, w)
        norm_w = w / (deg[dst] + 1e-6)
        out = torch.zeros_like(h)
        out.scatter_add_(0, dst.unsqueeze(1).expand_as(h[src]), h[src] * norm_w.unsqueeze(1))
        return h + out

    def forward(self, data: SpatialGraphData) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = F.elu(self.lin_in(data.x_gene))
        h = self.norm1(F.elu(self.lin1(self._weighted_agg(h, data))))
        h = F.dropout(h, p=self.dropout_p, training=self.training)
        h = self.norm2(F.elu(self.lin2(self._weighted_agg(h, data))))
        logits = self.classifier(F.dropout(h, p=self.dropout_p, training=self.training))
        return logits, None


def build_sota_baseline(
    name: str,
    gene_dim: int,
    img_dim: int,
    hidden_dim: int = 64,
    edge_dim: int = 3,
    num_classes: int = 4,
    dropout: float = 0.2,
) -> _BaseSOTAModel:
    if name == "stagate":
        return STAGATEModel(gene_dim, hidden_dim, edge_dim, num_classes, dropout)
    if name == "graphst":
        return GraphSTModel(gene_dim, hidden_dim, num_classes, dropout)
    if name == "spagcn":
        return SpaGCNModel(gene_dim, img_dim, hidden_dim, num_classes, dropout)
    raise ValueError(f"Unknown SOTA baseline: {name}")
