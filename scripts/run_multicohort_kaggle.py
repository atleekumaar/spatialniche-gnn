"""Multi-Cohort Cross-Slide Benchmark on Kaggle GPU:
  Cohort 1: Real Breast Cancer Visium + Real H&E ResNet50 Embeddings (GSE203612 -> GSE213688)
  Cohort 2: Real Lung Adenocarcinoma (LUAD) Visium Cross-Cohort (E-MTAB -> GSE, HF-streamed)
Compares MLP, GCN, SpaGCN-style, STAGATE-style, GraphST-style, GATv2-Gene, GATv2-H&E,
and Cross-Modal SpatialNiche-GNN across 5 random seeds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import ttest_rel

from src.analysis.interpretability import (
    compute_lr_enrichment,
    run_causal_gene_screening,
    run_insilico_knockout,
)
from src.data.graph_builder import MultimodalFeatureProcessor
from src.data.kaggle_stimage_loader import STIMAGE_ROOT, load_stimage_pair
from src.data.streaming_loader import stream_hf_luad_pair
from src.train import train_single_variant
from src.utils import load_config, resolve_device, set_seed

BREAST_PAIRS: List[Tuple[str, str]] = [
    ("GSE203612_GSM6177599", "GSE213688_GSM6592049"),
    ("GSE203612_GSM6177601", "GSE213688_GSM6592050"),
]
LUAD_PAIRS: List[Tuple[str, str]] = [
    ("emtab_P10_T1", "gse_P10_LUAD"),
    ("emtab_P15_T1", "gse_P11_LUAD"),
]
SEEDS = [42, 123, 777, 2024, 2025]

BREAST_VARIANTS = [
    "mlp", "gcn", "spagcn", "stagate", "graphst",
    "gatv2_gene", "gatv2_img", "spatial_niche_gnn",
]
LUAD_VARIANTS = [
    "mlp", "gcn", "spagcn", "stagate", "graphst",
    "gatv2_gene", "spatial_niche_gnn",
]


def _sig_vs_sota(records: List[Dict], baselines: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
    ours = [r for r in records if r["variant"] == "spatial_niche_gnn"]
    sig: Dict[str, Dict[str, float]] = {}
    for base in baselines:
        b_rows = [r for r in records if r["variant"] == base]
        if len(b_rows) == len(ours) and len(ours) > 1:
            t_f1, p_f1 = ttest_rel([r["macro_f1"] for r in ours], [r["macro_f1"] for r in b_rows])
            t_inv, p_inv = ttest_rel([r["invasive_f1"] for r in ours], [r["invasive_f1"] for r in b_rows])
            sig[base] = {
                "macro_f1_t": round(float(t_f1), 4),
                "macro_f1_p": round(float(p_f1), 6),
                "invasive_f1_t": round(float(t_inv), 4),
                "invasive_f1_p": round(float(p_inv), 6),
            }
    return sig


def _aggregate(records: List[Dict], variants: List[str]) -> List[Dict]:
    metric_keys = ["macro_f1", "ari", "invasive_f1", "ece", "invasive_entropy_mean", "non_invasive_entropy_mean"]
    summary = []
    for var in variants:
        rows = [r for r in records if r["variant"] == var]
        if not rows:
            continue
        agg = {"variant": var, "n_runs": len(rows)}
        for k in metric_keys:
            vals = [r[k] for r in rows]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals)), 4)
        summary.append(agg)
    return summary


def main() -> None:
    cfg = load_config("configs/default.yaml")
    device = resolve_device(local_cpu_only=False, requested_device="auto")
    print(f"[Multi-Cohort Benchmark] Active Device: {device}")

    out: Dict = {"seeds": SEEDS, "cohorts": {}}

    # --- COHORT 1: Breast Cancer (GSE203612 -> GSE213688) with REAL H&E Embeddings ---
    if STIMAGE_ROOT.exists():
        print("\n=== COHORT 1: Breast Cancer Visium + Real H&E (GSE203612 -> GSE213688) ===")
        b_records, b_ko, b_lr = [], [], []
        for tr_id, te_id in BREAST_PAIRS:
            print(f"[STimage] Loading {tr_id} -> {te_id} + extracting H&E ResNet50 embeddings...")
            tr_raw, te_raw = load_stimage_pair(tr_id, te_id, device=device, max_spots=1200, n_hvg=512)
            print(f"  Loaded {tr_raw.slide_id} ({len(tr_raw.pos)}) & {te_raw.slide_id} ({len(te_raw.pos)}), H&E dim={tr_raw.img_features.shape[1]}")

            for seed in SEEDS:
                set_seed(seed)
                proc = MultimodalFeatureProcessor(
                    gene_pca_dim=cfg["data"]["gene_pca_dim"],
                    vision_pca_dim=cfg["data"]["vision_pca_dim"],
                    use_stain_norm=cfg["data"]["use_stain_norm"],
                    seed=seed,
                )
                tr_data, te_data = proc.fit_transform_pair(tr_raw, te_raw, k=cfg["graph"]["k_neighbors"])
                tr_data, te_data = tr_data.to(device), te_data.to(device)
                for var in BREAST_VARIANTS:
                    res = train_single_variant(var, tr_data, te_data, cfg, device, processor=proc)
                    b_records.append({"pair": f"{tr_id}->{te_id}", "seed": seed, "variant": var, **res["metrics"]})
                    if var == "spatial_niche_gnn":
                        b_ko.append(run_insilico_knockout(res["model"], proc, te_data, cfg["analysis"]["knockout_genes"], cfg["analysis"]["control_genes"], device))
                        b_lr.append(compute_lr_enrichment(te_data, res["attn"], top_quantile=0.90, n_perms=200, seed=seed))

        b_sum = _aggregate(b_records, BREAST_VARIANTS)
        print("\n[Breast Cancer Summary (GSE203612 -> GSE213688, 10 runs/variant)]")
        for r in b_sum:
            print(f"  {r['variant']:18s} | Macro-F1: {r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} | Inv-F1: {r['invasive_f1_mean']:.4f}±{r['invasive_f1_std']:.4f} | ECE: {r['ece_mean']:.4f}")
        out["cohorts"]["breast_cancer_he"] = {
            "pairs": [f"{a}->{b}" for a, b in BREAST_PAIRS],
            "summary": b_sum,
            "significance_vs_sota": _sig_vs_sota(b_records, ("gatv2_gene", "gatv2_img", "stagate", "graphst", "spagcn")),
            "knockout_target_delta_mean": round(float(np.mean([x["target_delta"] for x in b_ko])), 4),
            "knockout_control_delta_mean": round(float(np.mean([x["control_delta"] for x in b_ko])), 4),
            "lr_enrichment_ratio_mean": round(float(np.mean([x["lr_enrichment_ratio"] for x in b_lr])), 4),
            "lr_p_value_mean": round(float(np.mean([x["permutation_p_value"] for x in b_lr])), 4),
        }
    else:
        print(f"[Warning] STIMAGE_ROOT not found at {STIMAGE_ROOT}; skipping Breast Cancer H&E cohort.")

    # --- COHORT 2: Human LUAD Cross-Cohort (E-MTAB -> GSE, HF-streamed) ---
    print("\n=== COHORT 2: Human LUAD Visium Cross-Cohort (E-MTAB -> GSE, HF-streamed) ===")
    l_records, l_ko, l_lr = [], [], []
    l_screen: Dict[str, List[Tuple[float, float]]] = {}
    for tr_id, te_id in LUAD_PAIRS:
        print(f"[HF Stream] Streaming {tr_id} -> {te_id} ...")
        tr_raw, te_raw = stream_hf_luad_pair(tr_id, te_id, max_spots=1200, n_hvg=512)
        for seed in SEEDS:
            set_seed(seed)
            proc = MultimodalFeatureProcessor(
                gene_pca_dim=cfg["data"]["gene_pca_dim"],
                vision_pca_dim=cfg["data"]["vision_pca_dim"],
                use_stain_norm=cfg["data"]["use_stain_norm"],
                seed=seed,
            )
            tr_data, te_data = proc.fit_transform_pair(tr_raw, te_raw, k=cfg["graph"]["k_neighbors"])
            tr_data, te_data = tr_data.to(device), te_data.to(device)
            for var in LUAD_VARIANTS:
                res = train_single_variant(var, tr_data, te_data, cfg, device, processor=proc)
                l_records.append({"pair": f"{tr_id}->{te_id}", "seed": seed, "variant": var, **res["metrics"]})
                if var == "spatial_niche_gnn":
                    l_ko.append(run_insilico_knockout(res["model"], proc, te_data, cfg["analysis"]["knockout_genes"], cfg["analysis"]["control_genes"], device))
                    l_lr.append(compute_lr_enrichment(te_data, res["attn"], top_quantile=0.90, n_perms=200, seed=seed))
                    for row in run_causal_gene_screening(res["model"], proc, te_data, ["POSTN", "SPP1", "COL1A1", "TGFB1", "CCL2", "ACTB", "GAPDH"], device):
                        l_screen.setdefault(row["gene"], []).append((row["ko_delta"], row["act_delta"]))

    l_sum = _aggregate(l_records, LUAD_VARIANTS)
    print("\n[LUAD Cross-Cohort Summary (E-MTAB -> GSE, 10 runs/variant)]")
    for r in l_sum:
        print(f"  {r['variant']:18s} | Macro-F1: {r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} | Inv-F1: {r['invasive_f1_mean']:.4f}±{r['invasive_f1_std']:.4f} | ECE: {r['ece_mean']:.4f}")
    out["cohorts"]["luad_cross_cohort"] = {
        "pairs": [f"{a}->{b}" for a, b in LUAD_PAIRS],
        "summary": l_sum,
        "significance_vs_sota": _sig_vs_sota(l_records, ("gatv2_gene", "stagate", "graphst", "spagcn")),
        "knockout_target_delta_mean": round(float(np.mean([x["target_delta"] for x in l_ko])), 4),
        "knockout_control_delta_mean": round(float(np.mean([x["control_delta"] for x in l_ko])), 4),
        "lr_enrichment_ratio_mean": round(float(np.mean([x["lr_enrichment_ratio"] for x in l_lr])), 4),
        "lr_p_value_mean": round(float(np.mean([x["permutation_p_value"] for x in l_lr])), 4),
        "causal_screening": [
            {
                "gene": g,
                "ko_delta_mean": round(float(np.mean([x[0] for x in v])), 4),
                "act_delta_mean": round(float(np.mean([x[1] for x in v])), 4),
            }
            for g, v in l_screen.items()
        ],
    }

    out_path = Path("results/multicohort_kaggle_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
