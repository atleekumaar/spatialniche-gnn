"""CPU-safe and Kaggle-GPU-ready GATv2, GCN, and MLP models for SpatialNiche-GNN."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.graph_builder import SpatialGraphData


def _segment_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Numerically stable scatter-softmax over incoming edges for each target node `dst`.
    scores: (E, H)
    dst:    (E,)
    Returns alpha: (E, H) where sum_{e: dst[e] == i} alpha[e, h] == 1.0
    """
    heads = scores.shape[1]
    max_per_node = torch.full((num_nodes, heads), -1e9, device=scores.device, dtype=scores.dtype)
    max_per_node.scatter_reduce_(0, dst.unsqueeze(1).expand(-1, heads), scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - max_per_node[dst])
    sum_per_node = torch.zeros((num_nodes, heads), device=scores.device, dtype=scores.dtype)
    sum_per_node.scatter_add_(0, dst.unsqueeze(1).expand(-1, heads), exp_scores)
    return exp_scores / (sum_per_node[dst] + 1e-9)


class GATv2Layer(nn.Module):
    """
    Pure-PyTorch GATv2 layer (Brody et al., ICLR 2022) with edge attribute conditioning.
    Works identically on local CPU (Python 3.14 without C++ extensions) and Kaggle CUDA.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        edge_dim: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.lin_src = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, heads * out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(1, heads, out_dim))
        self.bias = nn.Parameter(torch.zeros(heads * out_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_nodes = x.shape[0]
        src, dst = edge_index[0], edge_index[1]

        # Add self-loops so isolated or boundary nodes always retain self-context
        self_loops = torch.arange(num_nodes, device=x.device, dtype=torch.long)
        src_all = torch.cat([src, self_loops], dim=0)
        dst_all = torch.cat([dst, self_loops], dim=0)
        self_attr = torch.ones((num_nodes, edge_attr.shape[1]), device=x.device, dtype=edge_attr.dtype)
        attr_all = torch.cat([edge_attr, self_attr], dim=0)

        h_src = self.lin_src(x).view(num_nodes, self.heads, self.out_dim)
        h_dst = self.lin_dst(x).view(num_nodes, self.heads, self.out_dim)
        h_edge = self.lin_edge(attr_all).view(-1, self.heads, self.out_dim)

        # GATv2 dynamic attention: a^T LeakyReLU(W_s x_j + W_d x_i + W_e e_ij)
        msg = F.leaky_relu(h_src[src_all] + h_dst[dst_all] + h_edge, negative_slope=0.2)
        scores = (msg * self.attn).sum(dim=-1)  # (E_total, H)
        alpha = _segment_softmax(scores, dst_all, num_nodes)
        alpha_drop = self.dropout(alpha)

        weighted = h_src[src_all] * alpha_drop.unsqueeze(-1)  # (E_total, H, out_dim)
        out = torch.zeros((num_nodes, self.heads, self.out_dim), device=x.device, dtype=x.dtype)
        out.scatter_add_(
            0,
            dst_all.view(-1, 1, 1).expand(-1, self.heads, self.out_dim),
            weighted,
        )
        out = out.reshape(num_nodes, self.heads * self.out_dim) + self.bias
        # Return attention weights for original edges (excluding self-loops)
        return out, alpha[: edge_index.shape[1]].mean(dim=1)


class GCNLayer(nn.Module):
    """Pure-PyTorch symmetric normalized GCN layer."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.shape[0]
        self_loops = torch.arange(num_nodes, device=x.device, dtype=torch.long)
        src = torch.cat([edge_index[0], self_loops])
        dst = torch.cat([edge_index[1], self_loops])

        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, dst, torch.ones(dst.shape[0], device=x.device, dtype=x.dtype))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]

        h = self.lin(x)
        out = torch.zeros_like(h)
        out.scatter_add_(0, dst.unsqueeze(1).expand_as(h[src]), h[src] * norm.unsqueeze(1))
        return out


class SpatialNicheModel(nn.Module):
    """
    Unified model supporting all 5 ablation variants:
      - 'mlp': Gene-only MLP (no spatial graph)
      - 'gcn': Gene-only 3-layer GCN
      - 'gatv2_gene': Gene-only 3-layer GATv2
      - 'gatv2_img': Histology-only 3-layer GATv2
      - 'spatial_niche_gnn': Multimodal Gated Fusion (Gene + H&E) + 3-layer GATv2
    """

    def __init__(
        self,
        variant: str,
        gene_dim: int,
        img_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        edge_dim: int = 3,
        num_classes: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.variant = variant
        self.dropout_p = dropout
        self.num_layers = num_layers

        if variant == "spatial_niche_gnn":
            half = hidden_dim // 2
            self.gene_enc = nn.Sequential(nn.Linear(gene_dim, half), nn.LayerNorm(half), nn.GELU())
            self.img_enc = nn.Sequential(nn.Linear(img_dim, half), nn.LayerNorm(half), nn.GELU())
            # Bidirectional Cross-Modal Attention Gate (Gene <-> H&E Morphology)
            self.cross_gv = nn.Sequential(nn.Linear(hidden_dim, half), nn.Sigmoid())
            self.cross_vg = nn.Sequential(nn.Linear(hidden_dim, half), nn.Sigmoid())
            self.interact = nn.Sequential(nn.Linear(half, half), nn.LayerNorm(half), nn.GELU())
            self.gate = nn.Sequential(nn.Linear(hidden_dim + half, hidden_dim), nn.Sigmoid())
            self.fusion_proj = nn.Sequential(nn.Linear(hidden_dim + half, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            in_proj_dim = hidden_dim
        elif variant == "gatv2_img":
            self.img_enc = nn.Sequential(nn.Linear(img_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            in_proj_dim = hidden_dim
        else:
            self.gene_enc = nn.Sequential(nn.Linear(gene_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            in_proj_dim = hidden_dim

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if variant == "mlp":
                self.layers.append(nn.Linear(in_proj_dim, hidden_dim))
            elif variant in ("gcn", "spagcn_style", "graphst_style"):
                self.layers.append(GCNLayer(in_proj_dim, hidden_dim))
            elif variant == "stagate_style":
                head_dim = max(4, hidden_dim)
                self.layers.append(
                    GATv2Layer(in_proj_dim, head_dim, heads=1, edge_dim=edge_dim, dropout=dropout)
                )
                in_proj_dim = head_dim
            else:
                head_dim = max(4, hidden_dim // heads)
                self.layers.append(
                    GATv2Layer(in_proj_dim, head_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
                )
                in_proj_dim = head_dim * heads
            self.norms.append(nn.LayerNorm(in_proj_dim))

        self.classifier = nn.Linear(in_proj_dim, num_classes)

    def _encode_inputs(self, data: SpatialGraphData) -> torch.Tensor:
        if self.variant == "spatial_niche_gnn":
            g = self.gene_enc(data.x_gene)
            v = self.img_enc(data.x_img)
            # Gentle modality dropout prevents collapsing onto a single modality
            if self.training and torch.rand(1, device=g.device).item() < 0.15:
                v = torch.zeros_like(v)
            gv_cat = torch.cat([g, v], dim=-1)
            g_cross = g + self.cross_gv(gv_cat) * v
            v_cross = v + self.cross_vg(gv_cat) * g
            inter = self.interact(g_cross * v_cross)
            fused_in = torch.cat([g_cross, v_cross, inter], dim=-1)
            return self.fusion_proj(fused_in) * (1.0 + self.gate(fused_in))[:, : g.shape[-1] * 2]
        if self.variant == "gatv2_img":
            return self.img_enc(data.x_img)
        return self.gene_enc(data.x_gene)

    def forward(
        self, data: SpatialGraphData
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self._encode_inputs(data)
        last_attn: Optional[torch.Tensor] = None

        for layer, norm in zip(self.layers, self.norms):
            residual = h
            if self.variant == "mlp":
                h = layer(h)
            elif self.variant in ("gcn", "spagcn_style", "graphst_style"):
                h = layer(h, data.edge_index)
            else:
                h, last_attn = layer(h, data.edge_index, data.edge_attr)

            h = norm(F.gelu(h))
            h = F.dropout(h, p=self.dropout_p, training=self.training)
            if h.shape == residual.shape:
                h = h + residual

        logits = self.classifier(h)
        return logits, last_attn

    @torch.no_grad()
    def predict_with_uncertainty(
        self, data: SpatialGraphData, mc_samples: int = 15
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Monte Carlo Dropout inference for predictive uncertainty (entropy).
        High entropy highlights biological transition zones (Invasive Margin).
        """
        was_training = self.training
        self.train()  # Enable dropout for MC sampling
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
