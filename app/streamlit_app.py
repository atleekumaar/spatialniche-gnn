"""Interactive Streamlit Explorer for SpatialNiche-GNN (VBC Summer School Portfolio)."""

import json
from pathlib import Path

import streamlit as st


st.set_page_config(
    page_title="SpatialNiche-GNN | VBC Research Explorer",
    page_icon="🧬",
    layout="wide",
)

RESULTS_PATH = Path("results/ablation_results.json")

st.title("🧬 SpatialNiche-GNN: Tumor-to-Niche Signaling & Causal Perturbation")
st.caption(
    "Zero-Shot Cross-Slide Multimodal GATv2 | Aligned with VBC Summer School "
    "(Anna Obenauf Lab @ IMP & Ariane Mora Lab @ Aithyra)"
)

if not RESULTS_PATH.exists():
    st.error("`results/ablation_results.json` not found. Run `python -m src.train --ablation` first.")
    st.stop()

data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
ablation = data["ablation"]
ko = data["knockout"]
lr = data.get("lr_enrichment", {})
screening = data.get("causal_screening", [])

# Sidebar: VBC Lab Focus Filter
st.sidebar.header("🎯 VBC Lab Alignment")
lab_focus = st.sidebar.radio(
    "Highlight Insights For:",
    [
        "1st: Anna Obenauf (IMP) — Tumor-to-Niche",
        "3rd: Ariane Mora (Aithyra) — Causal ML",
        "Hardware & Systems Rigor (RTX 4050)",
    ],
)

if "Obenauf" in lab_focus:
    st.info(
        "**IMP — Decoding Osteosarcoma Metastasis: From Tumor Cell to Their Niche:** "
        f"Directional GATv2 attention achieves L-R enrichment ratio **{lr.get('lr_enrichment_ratio', 'N/A')}** "
        f"(permutation *p* = **{lr.get('permutation_p_value', 'N/A')}**) on `POSTN/SPP1/TGFB1/CCL2` edges, "
        f"and virtual knock-out drops invasive interface probability by **{ko['target_delta']:+.4f}**."
    )
elif "Mora" in lab_focus:
    st.info(
        "**Aithyra — ML-Guided Engineering & Causal Screening:** "
        "Combines MC-Dropout predictive entropy (highlighting the Invasive Margin) with single-gene "
        "dose-response screening (`0.0x` KO vs `2.0x` activation) to rank causal niche-remodeling drivers."
    )
else:
    max_vram = max(r.get("peak_vram_mb", 0.0) for r in ablation)
    st.info(
        f"**Systems Benchmark:** Runs full 5-way ablation + causal screening in **< 25 MB Peak VRAM** "
        f"(observed max: **{max_vram:.2f} MB**) with thermal-safe GPU cooldown (`39°C -> 41°C`)."
    )

# Top KPIs
c1, c2, c3, c4 = st.columns(4)
best_f1 = max(r["macro_f1"] for r in ablation)
best_inv = max(r["invasive_f1"] for r in ablation)
c1.metric("Best Cross-Slide Macro-F1", f"{best_f1:.4f}")
c2.metric("Best Invasive Interface F1", f"{best_inv:.4f}")
c3.metric("Target KO Delta (POSTN/SPP1)", f"{ko['target_delta']:+.4f}")
c4.metric("L-R Enrichment p-value", f"{lr.get('permutation_p_value', 'N/A')}")

tab1, tab2, tab3 = st.tabs(
    ["📊 5-Way Ablation & Calibration", "🔬 Spatial & Attention Figures", "🧪 Causal Gene Screening"]
)

with tab1:
    st.subheader("Zero-Shot Cross-Slide Evaluation (Patient A → Patient B)")
    st.dataframe(ablation, use_container_width=True)

with tab2:
    col_a, col_b = st.columns(2)
    fig1 = Path("results/fig1_spatial_prediction_uncertainty.png")
    fig2 = Path("results/fig2_directional_attention.png")
    fig3 = Path("results/fig3_insilico_knockout.png")
    if fig1.exists():
        col_a.image(str(fig1), caption="Ground Truth vs Prediction vs MC-Dropout Uncertainty", use_container_width=True)
    if fig2.exists():
        col_b.image(str(fig2), caption="Directional Tumor-to-Niche Attention (Top 6% Edges)", use_container_width=True)
    if fig3.exists():
        st.image(str(fig3), caption="In-Silico Knock-out vs Housekeeping Control", width=520)

with tab3:
    st.subheader("Single-Gene Dose-Response Screening (0.0x KO vs 2.0x Activation)")
    if screening:
        st.dataframe(screening, use_container_width=True)
