"""Causal-Invariant Counterfactual Graph Regularizer for SpatialNiche-GNN.

Enforces two domain-generalization properties across zero-shot patient slides:
1. Counterfactual Environment & Stain-Shift Invariance (KL consistency):
   Predictions remain invariant under simulated cross-slide stain shifts and
   technical expression noise, preventing overfitting to batch artifacts.
2. Invasive-Boundary Attention Sharpness:
   Prevents GATv2 attention collapse on boundary spots so directional
   Tumor -> Niche edges retain discriminative signal.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.graph_builder import SpatialGraphData


class CausalInvarianceRegularizer(nn.Module):
    """Computes counterfactual KL invariance + boundary attention sharpness loss."""

    def __init__(
        self,
        lambda_cf: float = 0.25,
        lambda_hk: float = 0.50,
        lambda_attn: float = 0.05,
        stain_sigma: float = 0.35,
        gene_noise_sigma: float = 0.08,
    ):
        super().__init__()
        self.lambda_cf = lambda_cf
        self.lambda_hk = lambda_hk
        self.lambda_attn = lambda_attn
        self.stain_sigma = stain_sigma
        self.gene_noise_sigma = gene_noise_sigma

    def make_counterfactual_env(self, data: SpatialGraphData) -> SpatialGraphData:
        """
        Construct a counterfactual technical-environment view of the training slide:
        - Global per-slide stain-shift perturbation on x_img
        - Mild technical measurement jitter on x_gene
        """
        global_stain_shift = torch.randn(
            (1, data.x_img.shape[1]), device=data.x_img.device, dtype=data.x_img.dtype
        ) * self.stain_sigma
        cf_img = data.x_img + global_stain_shift
        cf_gene = data.x_gene + torch.randn_like(data.x_gene) * self.gene_noise_sigma
        return SpatialGraphData(
            slide_id=f"{data.slide_id}_cf",
            x_gene=cf_gene,
            x_img=cf_img,
            y=data.y,
            pos=data.pos,
            edge_index=data.edge_index,
            edge_attr=data.edge_attr,
            gene_names=data.gene_names,
            raw_gene_expr=data.raw_gene_expr,
        )

    def forward(
        self,
        model: nn.Module,
        data: SpatialGraphData,
        base_logits: torch.Tensor,
        base_attn: torch.Tensor | None,
        x_gene_hk_ko: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cf_data = self.make_counterfactual_env(data)
        cf_logits, _ = model(cf_data)

        p_base = F.softmax(base_logits.detach(), dim=-1)
        log_p_cf = F.log_softmax(cf_logits, dim=-1)
        kl_inv = F.kl_div(log_p_cf, p_base, reduction="batchmean")

        # Explicit Counterfactual Housekeeping Invariance: do(ACTB=0, GAPDH=0)
        hk_inv = torch.tensor(0.0, device=base_logits.device, dtype=base_logits.dtype)
        if x_gene_hk_ko is not None:
            hk_data = SpatialGraphData(
                slide_id=f"{data.slide_id}_hk_ko",
                x_gene=x_gene_hk_ko,
                x_img=data.x_img,
                y=data.y,
                pos=data.pos,
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                gene_names=data.gene_names,
                raw_gene_expr=data.raw_gene_expr,
            )
            hk_logits, _ = model(hk_data)
            hk_inv = F.kl_div(F.log_softmax(hk_logits, dim=-1), p_base, reduction="batchmean")

        # Encourage non-degenerate, informative attention weights on Tumor->Niche edges
        attn_reg = torch.tensor(0.0, device=base_logits.device, dtype=base_logits.dtype)
        if base_attn is not None and base_attn.numel() > 0:
            # Penalize uniform collapse: maximize variance of attention across edges
            attn_reg = -base_attn.var(unbiased=False)

        return self.lambda_cf * kl_inv + self.lambda_hk * hk_inv + self.lambda_attn * attn_reg
