"""Main training and 5-way ablation runner (CPU-safe locally, GPU-accelerated on Kaggle)."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from src.analysis.interpretability import (
    compute_immune_evasion_index,
    compute_lr_enrichment,
    rank_active_learning_spots,
    run_causal_gene_screening,
    run_combinatorial_knockout,
    run_insilico_knockout,
    save_diagnostic_figures,
)
from src.analysis.metrics import (
    benchmark_inference,
    compute_calibration_and_uncertainty,
    compute_niche_metrics,
)
from src.data.graph_builder import MultimodalFeatureProcessor, SpatialGraphData
from src.data.streaming_loader import generate_synthetic_visium_pair, stream_hf_visium_slides
from src.models.causal_regularizer import CausalInvarianceRegularizer
from src.models.sota_baselines import build_sota_baseline
from src.models.spatial_niche_gnn import SpatialNicheModel
from src.utils import load_config, resolve_device, set_seed


ABLATION_VARIANTS = ["mlp", "gcn", "gatv2_gene", "gatv2_img", "spatial_niche_gnn"]
SOTA_VARIANTS = {"stagate", "graphst", "spagcn"}


def _compute_train_lr_prior(data: SpatialGraphData, device: torch.device) -> torch.Tensor | None:
    """Compute normalized L-R signaling prior on training edges only (zero test leakage)."""
    name_to_idx = {g: i for i, g in enumerate(data.gene_names)}
    lr_pairs = [
        ("POSTN", "ITGAV"), ("POSTN", "ITGB1"),
        ("SPP1", "CD44"), ("SPP1", "ITGAV"),
        ("COL1A1", "ITGB1"), ("COL1A1", "SDC1"),
        ("TGFB1", "TGFBR1"), ("TGFB1", "TGFBR2"),
        ("CCL2", "CCR2"), ("VEGFA", "KDR"),
    ]
    matched = [(name_to_idx[l], name_to_idx[r]) for l, r in lr_pairs if l in name_to_idx and r in name_to_idx]
    if not matched:
        return None
    edge_idx = data.edge_index.cpu().numpy()
    src, dst = edge_idx[0], edge_idx[1]
    scores = np.mean([data.raw_gene_expr[src, l] * data.raw_gene_expr[dst, r] for l, r in matched], axis=0)
    scores = scores / (scores.max() + 1e-6)
    return torch.tensor(scores, dtype=torch.float32, device=device)


def _compute_class_weights(y: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    counts = torch.bincount(y, minlength=num_classes).float().clamp(min=1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights / weights.mean()


def train_single_variant(
    variant: str,
    train_data: SpatialGraphData,
    test_data: SpatialGraphData,
    cfg: Dict,
    device: torch.device,
    cool_sleep: float = 0.0,
    processor: MultimodalFeatureProcessor | None = None,
) -> Dict:
    """Train one model variant on Slide 1 and evaluate zero-shot on unseen Slide 2."""
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    if variant in SOTA_VARIANTS:
        model = build_sota_baseline(
            name=variant,
            gene_dim=train_data.x_gene.shape[1],
            img_dim=train_data.x_img.shape[1],
            hidden_dim=m_cfg["hidden_dim"],
            edge_dim=cfg["graph"]["edge_dim"],
            num_classes=m_cfg["num_classes"],
            dropout=m_cfg["dropout"],
        ).to(device)
    else:
        model = SpatialNicheModel(
            variant=variant,
            gene_dim=train_data.x_gene.shape[1],
            img_dim=train_data.x_img.shape[1],
            hidden_dim=m_cfg["hidden_dim"],
            num_layers=m_cfg["num_layers"],
            heads=m_cfg["heads"],
            edge_dim=cfg["graph"]["edge_dim"],
            num_classes=m_cfg["num_classes"],
            dropout=m_cfg["dropout"],
        ).to(device)

    causal_reg = CausalInvarianceRegularizer() if variant == "spatial_niche_gnn" else None
    x_gene_hk_ko = None
    if causal_reg is not None and processor is not None:
        name_to_idx = {g: i for i, g in enumerate(train_data.gene_names)}
        hk_idx = [name_to_idx[g] for g in cfg["analysis"]["control_genes"] if g in name_to_idx]
        if hk_idx:
            hk_raw = train_data.raw_gene_expr.copy()
            hk_raw[:, hk_idx] = 0.0
            x_gene_hk_ko = processor.transform_gene_only(hk_raw).to(device)

    class_weights = (
        _compute_class_weights(train_data.y, m_cfg["num_classes"]).to(device)
        if t_cfg["use_class_weights"]
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"]
    )

    lr_prior = _compute_train_lr_prior(train_data, device) if variant == "spatial_niche_gnn" else None

    model.train()
    for _ in range(t_cfg["epochs"]):
        optimizer.zero_grad()
        logits, attn_tr = model(train_data)
        loss = criterion(logits, train_data.y)
        if variant in SOTA_VARIANTS:
            loss = loss + model.compute_aux_loss(train_data)
        else:
            if lr_prior is not None and attn_tr is not None:
                target_attn = lr_prior * attn_tr.detach().max().clamp(min=1e-4)
                loss = loss + 8.0 * torch.nn.functional.mse_loss(attn_tr, target_attn)
            if causal_reg is not None:
                loss = loss + causal_reg(model, train_data, logits, attn_tr, x_gene_hk_ko=x_gene_hk_ko)
        loss.backward()
        optimizer.step()
        if cool_sleep > 0.0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            time.sleep(cool_sleep)

    # Zero-shot evaluation on unseen Slide 2
    model.eval()
    probs, entropy, attn = model.predict_with_uncertainty(
        test_data, mc_samples=m_cfg["mc_dropout_samples"]
    )
    y_pred = probs.argmax(dim=-1).cpu().numpy()
    y_true = test_data.y.cpu().numpy()

    metrics = compute_niche_metrics(y_true, y_pred)
    cal = compute_calibration_and_uncertainty(probs.cpu().numpy(), y_true, entropy.cpu().numpy())
    hw = benchmark_inference(model, test_data, device=device)

    return {
        "variant": variant,
        "metrics": {**metrics, **cal},
        "hardware": hw,
        "model": model,
        "y_pred": y_pred,
        "entropy": entropy.cpu().numpy(),
        "attn": attn.cpu().numpy() if attn is not None else None,
    }


def load_slides_from_config(cfg: Dict):
    """Stream from Hugging Face Hub if configured; fall back cleanly to synthetic Visium."""
    d_cfg = cfg["data"]
    if d_cfg["source"] == "hf_stream":
        try:
            print(f"[Data] Streaming from Hugging Face Hub: {d_cfg['hf_repo_id']} ...")
            return stream_hf_visium_slides(
                repo_id=d_cfg["hf_repo_id"],
                max_spots_per_slide=d_cfg["max_spots_per_slide"] or 800,
                train_slide_idx=d_cfg["train_slide_idx"],
                test_slide_idx=d_cfg["test_slide_idx"],
            )
        except Exception as exc:
            print(f"[Data] HF streaming unavailable or non-tabular ({exc}). Using biological Visium simulator.")
    return generate_synthetic_visium_pair(seed=cfg["project"]["seed"])


def main() -> None:
    parser = argparse.ArgumentParser(description="SpatialNiche-GNN Training & Ablation")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--source", type=str, choices=["hf_stream", "synthetic"], default=None)
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'; 'auto' on Kaggle")
    parser.add_argument("--cool-sleep", type=float, default=0.0, help="Seconds to sleep per epoch for GPU thermal safety")
    parser.add_argument("--ablation", action="store_true", help="Run all 5 model variants")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.source is not None:
        cfg["data"]["source"] = args.source

    set_seed(cfg["project"]["seed"])
    device = resolve_device(
        local_cpu_only=cfg["project"]["local_cpu_only"],
        requested_device=args.device,
    )
    print(f"[System] Active Device: {device} (local_cpu_only={cfg['project']['local_cpu_only']})")

    train_raw, test_raw = load_slides_from_config(cfg)
    processor = MultimodalFeatureProcessor(
        gene_pca_dim=cfg["data"]["gene_pca_dim"],
        vision_pca_dim=cfg["data"]["vision_pca_dim"],
        use_stain_norm=cfg["data"]["use_stain_norm"],
        seed=cfg["project"]["seed"],
    )
    train_data, test_data = processor.fit_transform_pair(
        train_raw, test_raw, k=cfg["graph"]["k_neighbors"]
    )
    train_data = train_data.to(device)
    test_data = test_data.to(device)
    print(
        f"[Graph] Train ({train_data.slide_id}): {train_data.num_nodes} spots, {train_data.num_edges} edges | "
        f"Test ({test_data.slide_id}): {test_data.num_nodes} spots, {test_data.num_edges} edges"
    )

    variants: List[str] = ABLATION_VARIANTS if args.ablation else [cfg["model"]["variant"]]
    summary = []
    ours_result = None

    for var in variants:
        res = train_single_variant(
            var, train_data, test_data, cfg, device, cool_sleep=args.cool_sleep
        )
        if args.cool_sleep > 0.0 and device.type == "cuda":
            torch.cuda.empty_cache()
            time.sleep(0.5)
        row = {"variant": var, **res["metrics"], **res["hardware"]}
        summary.append(row)
        print(
            f"  -> {var:18s} | Macro-F1: {row['macro_f1']:.4f} | ARI: {row['ari']:.4f} | "
            f"Invasive-F1: {row['invasive_f1']:.4f} | 10k-Lat: {row['latency_10k_ms']:.1f}ms"
        )
        if var == "spatial_niche_gnn":
            ours_result = res

    if ours_result is not None:
        ko = run_insilico_knockout(
            ours_result["model"],
            processor,
            test_data,
            target_genes=cfg["analysis"]["knockout_genes"],
            control_genes=cfg["analysis"]["control_genes"],
            device=device,
        )
        print(f"[In-Silico Perturbation] {ko}")
        lr_stats = compute_lr_enrichment(test_data, ours_result["attn"])
        print(f"[L-R Signaling Enrichment] {lr_stats}")
        screening = run_causal_gene_screening(
            ours_result["model"],
            processor,
            test_data,
            candidate_genes=["POSTN", "SPP1", "COL1A1", "TGFB1", "CCL2", "RUNX2", "ACTB"],
            device=device,
        )
        print(f"[Causal Gene Screening] Top 3: {screening[:3]}")
        immune_evasion = compute_immune_evasion_index(test_data, ours_result["y_pred"])
        print(f"[Immune Evasion Index] {immune_evasion}")
        combo_ko = run_combinatorial_knockout(
            ours_result["model"],
            processor,
            test_data,
            gene_pairs=[["POSTN", "TGFB1"], ["SPP1", "CCL2"], ["POSTN", "SPP1"]],
            device=device,
        )
        print(f"[Combinatorial Blockade] {combo_ko}")
        active_acq = rank_active_learning_spots(
            ours_result["entropy"], test_data.y.cpu().numpy(), top_k=30
        )
        print(f"[Active Learning Acquisition] {active_acq}")
        save_diagnostic_figures(
            test_data,
            ours_result["y_pred"],
            ours_result["entropy"],
            ours_result["attn"],
            ko,
            out_dir="results",
        )
        Path("results").mkdir(exist_ok=True)
        with open("results/ablation_results.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "ablation": summary,
                    "knockout": ko,
                    "lr_enrichment": lr_stats,
                    "causal_screening": screening,
                    "immune_evasion": immune_evasion,
                    "combinatorial_blockade": combo_ko,
                    "active_learning": active_acq,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
