"""Biological interpretability: Directional Tumor-to-Niche Attention & In-Silico Knock-out."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.graph_builder import NICHE_NAMES, MultimodalFeatureProcessor, SpatialGraphData
from src.models.spatial_niche_gnn import SpatialNicheModel


@torch.no_grad()
def run_insilico_knockout(
    model: SpatialNicheModel,
    processor: MultimodalFeatureProcessor,
    test_data: SpatialGraphData,
    target_genes: List[str],
    control_genes: List[str],
    device: torch.device,
) -> Dict[str, float]:
    """
    Virtual Knock-out (VKO) causal perturbation:
    1. Baseline invasive probability on unperturbed test slide.
    2. Target Knock-out: zero out niche-remodeling genes (POSTN, SPP1, COL1A1).
    3. Negative Control: zero out housekeeping genes (ACTB, GAPDH).
    """
    model.eval()
    base_probs = torch.softmax(model(test_data)[0], dim=-1)
    invasive_mask = (test_data.y == 1).cpu().numpy()
    if invasive_mask.sum() == 0:
        invasive_mask = np.ones(test_data.num_nodes, dtype=bool)
    base_inv_score = float(base_probs[invasive_mask, 1].mean().item())

    def _eval_knockout(genes_to_zero: List[str]) -> float:
        perturbed = test_data.raw_gene_expr.copy()
        name_to_idx = {g: i for i, g in enumerate(test_data.gene_names)}
        matched = [name_to_idx[g] for g in genes_to_zero if g in name_to_idx]
        if matched:
            perturbed[:, matched] = 0.0
        new_x_gene = processor.transform_gene_only(perturbed).to(device)
        perturbed_data = SpatialGraphData(
            slide_id=test_data.slide_id,
            x_gene=new_x_gene,
            x_img=test_data.x_img,
            y=test_data.y,
            pos=test_data.pos,
            edge_index=test_data.edge_index,
            edge_attr=test_data.edge_attr,
            gene_names=test_data.gene_names,
            raw_gene_expr=perturbed,
        )
        probs = torch.softmax(model(perturbed_data)[0], dim=-1)
        return float(probs[invasive_mask, 1].mean().item())

    target_score = _eval_knockout(target_genes)
    control_score = _eval_knockout(control_genes)

    return {
        "baseline_invasive_prob": round(base_inv_score, 4),
        "target_ko_invasive_prob": round(target_score, 4),
        "target_delta": round(target_score - base_inv_score, 4),
        "control_ko_invasive_prob": round(control_score, 4),
        "control_delta": round(control_score - base_inv_score, 4),
    }


@torch.no_grad()
def run_causal_gene_screening(
    model: SpatialNicheModel,
    processor: MultimodalFeatureProcessor,
    test_data: SpatialGraphData,
    candidate_genes: List[str],
    device: torch.device,
) -> List[Dict[str, float]]:
    """
    ML-guided single-gene dose-response screening (0.0x KO and 2.0x activation)
    to rank causal niche-remodeling drivers.
    """
    model.eval()
    base_probs = torch.softmax(model(test_data)[0], dim=-1)
    invasive_mask = (test_data.y == 1).cpu().numpy()
    if invasive_mask.sum() == 0:
        invasive_mask = np.ones(test_data.num_nodes, dtype=bool)
    base_score = float(base_probs[invasive_mask, 1].mean().item())
    name_to_idx = {g: i for i, g in enumerate(test_data.gene_names)}

    results: List[Dict[str, float]] = []
    for gene in candidate_genes:
        if gene not in name_to_idx:
            continue
        idx = name_to_idx[gene]
        scores_by_mult = {}
        for mult in (0.0, 2.0):
            perturbed = test_data.raw_gene_expr.copy()
            perturbed[:, idx] *= mult
            new_x_gene = processor.transform_gene_only(perturbed).to(device)
            p_data = SpatialGraphData(
                slide_id=test_data.slide_id,
                x_gene=new_x_gene,
                x_img=test_data.x_img,
                y=test_data.y,
                pos=test_data.pos,
                edge_index=test_data.edge_index,
                edge_attr=test_data.edge_attr,
                gene_names=test_data.gene_names,
                raw_gene_expr=perturbed,
            )
            probs = torch.softmax(model(p_data)[0], dim=-1)
            scores_by_mult[mult] = float(probs[invasive_mask, 1].mean().item())

        results.append(
            {
                "gene": gene,
                "ko_delta": round(scores_by_mult[0.0] - base_score, 4),
                "act_delta": round(scores_by_mult[2.0] - base_score, 4),
            }
        )

    results.sort(key=lambda r: abs(r["ko_delta"]), reverse=True)
    return results


def compute_lr_enrichment(
    test_data: SpatialGraphData,
    attn_weights: Optional[np.ndarray],
    top_quantile: float = 0.90,
    n_perms: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Test whether top-attention Tumor->Niche edges are enriched for niche-signaling
    ligands (POSTN, SPP1, TGFB1, CCL2) vs random spatial edges.
    """
    if attn_weights is None or len(attn_weights) == 0:
        return {"lr_enrichment_ratio": 1.0, "permutation_p_value": 1.0}

    name_to_idx = {g: i for i, g in enumerate(test_data.gene_names)}
    lr_pairs = [
        ("POSTN", "ITGAV"), ("POSTN", "ITGB1"),
        ("SPP1", "CD44"), ("SPP1", "ITGAV"),
        ("COL1A1", "ITGB1"), ("COL1A1", "SDC1"),
        ("TGFB1", "TGFBR1"), ("TGFB1", "TGFBR2"),
        ("CCL2", "CCR2"), ("VEGFA", "KDR"),
    ]
    matched_pairs = [(name_to_idx[l], name_to_idx[r]) for l, r in lr_pairs if l in name_to_idx and r in name_to_idx]

    edge_idx = test_data.edge_index.cpu().numpy()
    src, dst = edge_idx[0], edge_idx[1]
    y_true = test_data.y.cpu().numpy()

    if matched_pairs:
        pair_scores = [
            test_data.raw_gene_expr[src, l_idx] * test_data.raw_gene_expr[dst, r_idx]
            for l_idx, r_idx in matched_pairs
        ]
        edge_lr_score = np.mean(pair_scores, axis=0)
    else:
        ligands = [name_to_idx[g] for g in ("POSTN", "SPP1", "TGFB1", "CCL2") if g in name_to_idx]
        if not ligands:
            return {"lr_enrichment_ratio": 1.0, "permutation_p_value": 1.0}
        ligand_signal = test_data.raw_gene_expr[:, ligands].mean(axis=1)
        edge_lr_score = 0.5 * (ligand_signal[src] + ligand_signal[dst])

    tumor_to_niche = np.isin(y_true[src], [0, 1]) & np.isin(y_true[dst], [1, 2, 3])
    if not tumor_to_niche.any():
        tumor_to_niche = np.ones_like(attn_weights, dtype=bool)

    thresh = np.quantile(attn_weights, top_quantile)
    top_mask = (attn_weights >= thresh) & tumor_to_niche
    if not top_mask.any():
        return {"lr_enrichment_ratio": 1.0, "permutation_p_value": 1.0}

    obs_mean = float(edge_lr_score[top_mask].mean())
    base_mean = float(edge_lr_score.mean()) + 1e-8
    enrichment = obs_mean / base_mean

    rng = np.random.default_rng(seed)
    pool = edge_lr_score
    k = int(top_mask.sum())
    null_means = np.array([rng.choice(pool, size=k, replace=False).mean() for _ in range(n_perms)])
    p_val = float((np.sum(null_means >= obs_mean) + 1) / (n_perms + 1))

    return {
        "lr_enrichment_ratio": round(enrichment, 4),
        "permutation_p_value": round(p_val, 4),
    }


def compute_immune_evasion_index(
    test_data: SpatialGraphData,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Quantify spatial immune exclusion on the graph:
      - immune_exclusion_rate: fraction of Tumor Core spots (class 0) with zero
        direct Immune Infiltrate neighbors (class 3), indicating physical exclusion
        behind the Invasive Interface / Remodeled Stroma barrier.
      - barrier_secretome_score: mean expression of immunosuppressive/remodeling
        ligands (TGFB1, POSTN, SPP1, CCL2) at the Invasive Interface.
    """
    edge_idx = test_data.edge_index.cpu().numpy()
    src, dst = edge_idx[0], edge_idx[1]
    tumor_nodes = np.where(y_pred == 0)[0]
    if len(tumor_nodes) == 0:
        excluded_rate = 0.0
    else:
        immune_adj = set(dst[(y_pred[src] == 3)].tolist())
        excluded = sum(1 for n in tumor_nodes if int(n) not in immune_adj)
        excluded_rate = excluded / len(tumor_nodes)

    name_to_idx = {g: i for i, g in enumerate(test_data.gene_names)}
    sec_cols = [name_to_idx[g] for g in ("TGFB1", "POSTN", "SPP1", "CCL2") if g in name_to_idx]
    inv_mask = y_pred == 1
    if sec_cols and inv_mask.any():
        barrier_score = float(test_data.raw_gene_expr[inv_mask][:, sec_cols].mean())
    else:
        barrier_score = 0.0

    return {
        "immune_exclusion_rate": round(float(excluded_rate), 4),
        "barrier_secretome_score": round(barrier_score, 4),
    }


@torch.no_grad()
def run_combinatorial_knockout(
    model: SpatialNicheModel,
    processor: MultimodalFeatureProcessor,
    test_data: SpatialGraphData,
    gene_pairs: List[List[str]],
    device: torch.device,
) -> List[Dict[str, float]]:
    """
    Evaluate dual-target combinatorial blockade (e.g., POSTN + TGFB1) vs additive
    single-gene knock-out effects to identify synergistic niche-dismantling pairs.
    """
    model.eval()
    base_probs = torch.softmax(model(test_data)[0], dim=-1)
    invasive_mask = (test_data.y == 1).cpu().numpy()
    if invasive_mask.sum() == 0:
        invasive_mask = np.ones(test_data.num_nodes, dtype=bool)
    base_score = float(base_probs[invasive_mask, 1].mean().item())
    name_to_idx = {g: i for i, g in enumerate(test_data.gene_names)}

    def _ko_delta(genes: List[str]) -> float:
        cols = [name_to_idx[g] for g in genes if g in name_to_idx]
        if not cols:
            return 0.0
        perturbed = test_data.raw_gene_expr.copy()
        perturbed[:, cols] = 0.0
        p_data = SpatialGraphData(
            slide_id=test_data.slide_id,
            x_gene=processor.transform_gene_only(perturbed).to(device),
            x_img=test_data.x_img,
            y=test_data.y,
            pos=test_data.pos,
            edge_index=test_data.edge_index,
            edge_attr=test_data.edge_attr,
            gene_names=test_data.gene_names,
            raw_gene_expr=perturbed,
        )
        probs = torch.softmax(model(p_data)[0], dim=-1)
        return float(probs[invasive_mask, 1].mean().item()) - base_score

    out: List[Dict[str, float]] = []
    for pair in gene_pairs:
        if len(pair) != 2:
            continue
        d1 = _ko_delta([pair[0]])
        d2 = _ko_delta([pair[1]])
        d_combo = _ko_delta(pair)
        synergy = abs(d_combo) - (abs(d1) + abs(d2))
        out.append(
            {
                "pair": f"{pair[0]}+{pair[1]}",
                "combo_delta": round(d_combo, 4),
                "additive_expected": round(d1 + d2, 4),
                "synergy_gain": round(synergy, 4),
            }
        )
    out.sort(key=lambda r: abs(r["combo_delta"]), reverse=True)
    return out


def rank_active_learning_spots(
    entropy: np.ndarray,
    y_true: np.ndarray,
    top_k: int = 30,
) -> Dict[str, float]:
    """
    Uncertainty-guided active acquisition: rank top-k spots by MC-Dropout entropy
    and measure enrichment for true Invasive Interface boundary spots vs random sampling.
    """
    k_eff = min(top_k, len(entropy))
    top_indices = np.argsort(entropy)[::-1][:k_eff]
    al_invasive_rate = float((y_true[top_indices] == 1).mean()) if k_eff > 0 else 0.0
    base_invasive_rate = float((y_true == 1).mean()) if len(y_true) > 0 else 0.0
    enrichment_fold = al_invasive_rate / (base_invasive_rate + 1e-8)
    return {
        "top_k": int(k_eff),
        "active_invasive_capture_rate": round(al_invasive_rate, 4),
        "random_baseline_rate": round(base_invasive_rate, 4),
        "acquisition_enrichment_fold": round(enrichment_fold, 4),
    }


def save_diagnostic_figures(
    test_data: SpatialGraphData,
    y_pred: np.ndarray,
    entropy: np.ndarray,
    attn_weights: Optional[np.ndarray],
    ko_results: Dict[str, float],
    out_dir: str | Path = "results",
) -> None:
    """Generate publication-quality spatial, directional attention, and knock-out plots."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pos = test_data.pos.cpu().numpy()
    y_true = test_data.y.cpu().numpy()

    # Figure 1: Ground Truth vs Prediction vs Predictive Uncertainty
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    cmap_niche = plt.get_cmap("tab10", 4)

    sc0 = axes[0].scatter(pos[:, 0], pos[:, 1], c=y_true, cmap=cmap_niche, s=18, vmin=0, vmax=3)
    axes[0].set_title(f"Ground Truth ({test_data.slide_id})")
    axes[1].scatter(pos[:, 0], pos[:, 1], c=y_pred, cmap=cmap_niche, s=18, vmin=0, vmax=3)
    axes[1].set_title("SpatialNiche-GNN Prediction")
    sc2 = axes[2].scatter(pos[:, 0], pos[:, 1], c=entropy, cmap="magma", s=18)
    axes[2].set_title("MC-Dropout Uncertainty (Entropy)")

    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    cbar1 = fig.colorbar(sc0, ax=axes[:2], fraction=0.02, pad=0.02, ticks=[0, 1, 2, 3])
    cbar1.ax.set_yticklabels([NICHE_NAMES[i] for i in range(4)], fontsize=8)
    fig.colorbar(sc2, ax=axes[2], fraction=0.04, pad=0.02)
    fig.savefig(out_path / "fig1_spatial_prediction_uncertainty.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Directional Tumor-to-Niche Attention Arrows
    if attn_weights is not None:
        fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
        ax.scatter(pos[:, 0], pos[:, 1], c=y_pred, cmap=cmap_niche, s=22, alpha=0.65, vmin=0, vmax=3)
        edge_idx = test_data.edge_index.cpu().numpy()
        thresh = np.quantile(attn_weights, 0.94)
        for e in range(edge_idx.shape[1]):
            s, d = edge_idx[0, e], edge_idx[1, e]
            if attn_weights[e] >= thresh and y_true[s] in (0, 1) and y_true[d] in (1, 2, 3):
                ax.annotate(
                    "",
                    xy=(pos[d, 0], pos[d, 1]),
                    xytext=(pos[s, 0], pos[s, 1]),
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.9, alpha=0.7),
                )
        ax.set_title("Directional Tumor-to-Niche Attention (Top 6% Edges)")
        ax.set_aspect("equal")
        ax.axis("off")
        fig.savefig(out_path / "fig2_directional_attention.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 3: In-Silico Virtual Knock-out Bar Chart
    fig, ax = plt.subplots(figsize=(5.5, 4), dpi=150)
    labels = ["Baseline", "Target KO\n(POSTN/SPP1/COL1A1)", "Control KO\n(ACTB/GAPDH)"]
    vals = [
        ko_results["baseline_invasive_prob"],
        ko_results["target_ko_invasive_prob"],
        ko_results["control_ko_invasive_prob"],
    ]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylabel("Mean Invasive Interface Probability")
    ax.set_title("In-Silico Perturbation (Causal Validation)")
    ax.set_ylim(0, max(vals) * 1.25 + 0.05)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    fig.savefig(out_path / "fig3_insilico_knockout.png", bbox_inches="tight")
    plt.close(fig)
