"""Multi-patient, multi-seed zero-shot benchmark on real 10x Visium LUAD slides
streamed directly into memory from Hugging Face Hub (no local dataset download).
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
from src.data.streaming_loader import stream_hf_luad_pair
from src.train import train_single_variant
from src.utils import load_config, resolve_device, set_seed

PATIENT_PAIRS: List[Tuple[str, str]] = [
    ("emtab_P10_T1", "emtab_P15_T1"),
    ("emtab_P16_T1", "emtab_P24_T1"),
    ("emtab_P25_T1", "emtab_P10_T2"),
    ("gse_P10_LUAD", "gse_P11_LUAD"),
]
SEEDS = [42, 123, 777]
VARIANTS = ["mlp", "gcn", "gatv2_gene", "stagate", "graphst", "spagcn", "spatial_niche_gnn"]


def main() -> None:
    cfg = load_config("configs/default.yaml")
    device = resolve_device(local_cpu_only=False, requested_device="auto")
    print(f"[Benchmark] Active Device: {device}")

    per_run_records: List[Dict] = []
    ko_records: List[Dict] = []
    lr_records: List[Dict] = []
    screening_accum: Dict[str, List[Tuple[float, float]]] = {}

    for tr_id, te_id in PATIENT_PAIRS:
        print(f"\n[HF Stream] Streaming real LUAD pair: {tr_id} -> {te_id} ...")
        train_raw, test_raw = stream_hf_luad_pair(
            train_slide_id=tr_id,
            test_slide_id=te_id,
            max_spots=1200,
            n_hvg=512,
        )
        print(
            f"  Streamed {train_raw.slide_id} ({len(train_raw.pos)} spots) & "
            f"{test_raw.slide_id} ({len(test_raw.pos)} spots), {len(train_raw.gene_names)} shared genes."
        )

        for seed in SEEDS:
            set_seed(seed)
            processor = MultimodalFeatureProcessor(
                gene_pca_dim=cfg["data"]["gene_pca_dim"],
                vision_pca_dim=cfg["data"]["vision_pca_dim"],
                use_stain_norm=cfg["data"]["use_stain_norm"],
                seed=seed,
            )
            train_data, test_data = processor.fit_transform_pair(
                train_raw, test_raw, k=cfg["graph"]["k_neighbors"]
            )
            train_data = train_data.to(device)
            test_data = test_data.to(device)

            for var in VARIANTS:
                res = train_single_variant(var, train_data, test_data, cfg, device, processor=processor)
                m = res["metrics"]
                per_run_records.append(
                    {
                        "pair": f"{tr_id}->{te_id}",
                        "seed": seed,
                        "variant": var,
                        **m,
                    }
                )
                if var == "spatial_niche_gnn":
                    ko = run_insilico_knockout(
                        res["model"],
                        processor,
                        test_data,
                        cfg["analysis"]["knockout_genes"],
                        cfg["analysis"]["control_genes"],
                        device,
                    )
                    ko_records.append(ko)
                    lr = compute_lr_enrichment(test_data, res["attn"], top_quantile=0.90, n_perms=200, seed=seed)
                    lr_records.append(lr)
                    scr = run_causal_gene_screening(
                        res["model"],
                        processor,
                        test_data,
                        ["POSTN", "SPP1", "COL1A1", "TGFB1", "CCL2", "ACTB", "GAPDH"],
                        device,
                    )
                    for row in scr:
                        screening_accum.setdefault(row["gene"], []).append((row["ko_delta"], row["act_delta"]))

    # Aggregate Mean +/- Std per variant
    summary = []
    metric_keys = ["macro_f1", "ari", "invasive_f1", "ece", "invasive_entropy_mean", "non_invasive_entropy_mean"]
    print("\n=== Real 10x Visium LUAD Cross-Patient Benchmark (Mean ± Std across 3 pairs x 3 seeds = 9 runs) ===")
    for var in VARIANTS:
        rows = [r for r in per_run_records if r["variant"] == var]
        agg = {"variant": var, "n_runs": len(rows)}
        for k in metric_keys:
            vals = [r[k] for r in rows]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals)), 4)
        summary.append(agg)
        print(
            f"  {var:18s} | Macro-F1: {agg['macro_f1_mean']:.4f}±{agg['macro_f1_std']:.4f} | "
            f"Inv-F1: {agg['invasive_f1_mean']:.4f}±{agg['invasive_f1_std']:.4f} | "
            f"ECE: {agg['ece_mean']:.4f}±{agg['ece_std']:.4f}"
        )

    ko_summary = {
        "target_delta_mean": round(float(np.mean([r["target_delta"] for r in ko_records])), 4),
        "target_delta_std": round(float(np.std([r["target_delta"] for r in ko_records])), 4),
        "control_delta_mean": round(float(np.mean([r["control_delta"] for r in ko_records])), 4),
        "control_delta_std": round(float(np.std([r["control_delta"] for r in ko_records])), 4),
    }
    lr_summary = {
        "lr_enrichment_ratio_mean": round(float(np.mean([r["lr_enrichment_ratio"] for r in lr_records])), 4),
        "permutation_p_value_mean": round(float(np.mean([r["permutation_p_value"] for r in lr_records])), 4),
    }
    screening_summary = [
        {
            "gene": g,
            "ko_delta_mean": round(float(np.mean([x[0] for x in vals])), 4),
            "act_delta_mean": round(float(np.mean([x[1] for x in vals])), 4),
        }
        for g, vals in screening_accum.items()
    ]
    screening_summary.sort(key=lambda r: abs(r["ko_delta_mean"]), reverse=True)

    # Paired significance tests: SpatialNiche-GNN vs SOTA baselines on Macro-F1 and Invasive-F1
    ours_rows = [r for r in per_run_records if r["variant"] == "spatial_niche_gnn"]
    sig_tests: Dict[str, Dict[str, float]] = {}
    for base in ("gatv2_gene", "stagate", "graphst", "spagcn"):
        base_rows = [r for r in per_run_records if r["variant"] == base]
        if len(base_rows) == len(ours_rows) and len(ours_rows) > 1:
            t_f1, p_f1 = ttest_rel([r["macro_f1"] for r in ours_rows], [r["macro_f1"] for r in base_rows])
            t_inv, p_inv = ttest_rel([r["invasive_f1"] for r in ours_rows], [r["invasive_f1"] for r in base_rows])
            sig_tests[base] = {
                "macro_f1_t": round(float(t_f1), 4),
                "macro_f1_p": round(float(p_f1), 6),
                "invasive_f1_t": round(float(t_inv), 4),
                "invasive_f1_p": round(float(p_inv), 6),
            }

    out = {
        "dataset": "HarshaSrirangam/luadmil-processed-visium (HF Streamed, 4 cross-patient cohorts x 3 seeds)",
        "pairs": [f"{a}->{b}" for a, b in PATIENT_PAIRS],
        "seeds": SEEDS,
        "summary": summary,
        "significance_vs_sota": sig_tests,
        "knockout_summary": ko_summary,
        "lr_enrichment_summary": lr_summary,
        "causal_screening_summary": screening_summary,
        "per_run_records": per_run_records,
    }
    out_path = Path("results/real_visium_luad_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
