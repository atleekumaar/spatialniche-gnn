"""Build a standalone, 60 FPS interactive HTML5 Canvas SpatialNiche-GNN simulator.

Trains SpatialNicheModel on PatientA_Slide1, evaluates zero-shot on PatientB_Slide2,
extracts real per-spot logits, MC-Dropout entropy, top GATv2 directional attention edges,
and exact PyTorch causal perturbation sensitivities (0.0x KO and 2.0x activation),
then packages everything into results/spatial_simulator.html.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.data.graph_builder import MultimodalFeatureProcessor, NICHE_NAMES, SpatialGraphData
from src.data.streaming_loader import generate_synthetic_visium_pair
from src.models.spatial_niche_gnn import SpatialNicheModel
from src.train import train_single_variant
from src.utils import load_config, resolve_device, set_seed

PERTURB_GENES = ["POSTN", "SPP1", "COL1A1", "TGFB1", "CCL2", "ACTB"]
DISPLAY_GENES = ["POSTN", "SPP1", "COL1A1", "TGFB1", "CCL2", "EPCAM", "CD3D", "ACTB"]


@torch.no_grad()
def _extract_slide_payload(
    model: SpatialNicheModel,
    processor: MultimodalFeatureProcessor,
    slide_data: SpatialGraphData,
    device: torch.device,
    mc_samples: int = 16,
    top_edge_frac: float = 0.08,
) -> Dict:
    """Extract real model predictions, attention edges, and causal sensitivities for one slide."""
    model.eval()
    base_logits_t, base_attn_t = model(slide_data)
    _, entropy_t, _ = model.predict_with_uncertainty(slide_data, mc_samples=mc_samples)

    base_logits = base_logits_t.cpu().numpy()
    entropy = entropy_t.cpu().numpy()
    y_true = slide_data.y.cpu().numpy()
    pos = slide_data.pos.cpu().numpy()

    # Top directional GATv2 attention edges
    src_all = slide_data.edge_index[0].cpu().numpy()
    dst_all = slide_data.edge_index[1].cpu().numpy()
    attn_all = base_attn_t.cpu().numpy() if base_attn_t is not None else np.ones(len(src_all))
    k_keep = max(40, int(len(attn_all) * top_edge_frac))
    top_idx = np.argsort(attn_all)[-k_keep:]
    edges = [
        [int(src_all[i]), int(dst_all[i]), round(float(attn_all[i]), 4)]
        for i in top_idx
    ]

    # Marker gene expressions (normalized 0..1 per gene for clean visual display + raw)
    name_to_idx = {g: i for i, g in enumerate(slide_data.gene_names)}
    genes_raw: Dict[str, List[float]] = {}
    for g in DISPLAY_GENES:
        if g in name_to_idx:
            vals = slide_data.raw_gene_expr[:, name_to_idx[g]]
            genes_raw[g] = [round(float(v), 3) for v in vals]

    # Exact PyTorch per-spot causal delta logits for 0.0x KO and 2.0x Activation
    perturb_deltas: Dict[str, Dict[str, List[List[float]]]] = {}
    for g in PERTURB_GENES:
        if g not in name_to_idx:
            continue
        idx = name_to_idx[g]
        deltas_for_gene = {}
        for key, mult in (("ko", 0.0), ("act", 2.0)):
            perturbed = slide_data.raw_gene_expr.copy()
            perturbed[:, idx] *= mult
            new_x_gene = processor.transform_gene_only(perturbed).to(device)
            p_data = SpatialGraphData(
                slide_id=slide_data.slide_id,
                x_gene=new_x_gene,
                x_img=slide_data.x_img,
                y=slide_data.y,
                pos=slide_data.pos,
                edge_index=slide_data.edge_index,
                edge_attr=slide_data.edge_attr,
                gene_names=slide_data.gene_names,
                raw_gene_expr=perturbed,
            )
            p_logits = model(p_data)[0].cpu().numpy()
            delta = p_logits - base_logits
            deltas_for_gene[key] = [[round(float(x), 4) for x in row] for row in delta]
        perturb_deltas[g] = deltas_for_gene

    return {
        "slide_id": slide_data.slide_id,
        "n_spots": int(slide_data.num_nodes),
        "n_edges_total": int(slide_data.edge_index.shape[1]),
        "pos": [[round(float(x), 3), round(float(y), 3)] for x, y in pos],
        "y_true": [int(v) for v in y_true],
        "base_logits": [[round(float(x), 4) for x in row] for row in base_logits],
        "entropy": [round(float(v), 4) for v in entropy],
        "edges": edges,
        "genes": genes_raw,
        "perturb_deltas": perturb_deltas,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SpatialNiche-GNN | Interactive Tumor-to-Niche Simulator</title>
<style>
  :root {
    --bg: #060a12;
    --panel: rgba(13, 21, 38, 0.88);
    --panel-border: rgba(56, 189, 248, 0.16);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --tumor: #ff4d6d;
    --invasive: #ffb703;
    --stroma: #3a86ff;
    --immune: #06d6a0;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at 20% 20%, #0f1b33 0%, #060a12 65%);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  header {
    height: 54px;
    padding: 0 18px;
    border-bottom: 1px solid var(--panel-border);
    background: rgba(6, 10, 18, 0.92);
    backdrop-filter: blur(12px);
    display: flex;
    align-items: center;
    justify-content: space-between;
    z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--immune);
    box-shadow: 0 0 12px var(--immune);
    animation: pulse 2s infinite;
  }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.5; transform: scale(1.25); } }
  .brand h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.3px; }
  .brand span { font-size: 12px; color: var(--muted); font-weight: 400; margin-left: 6px; }
  .header-controls { display: flex; align-items: center; gap: 10px; }
  .pill-group {
    display: flex; background: rgba(15, 23, 42, 0.9); border: 1px solid var(--panel-border);
    border-radius: 8px; padding: 2px;
  }
  .pill {
    border: none; background: transparent; color: var(--muted); font-size: 12px; font-weight: 600;
    padding: 5px 10px; border-radius: 6px; cursor: pointer; transition: 0.15s;
  }
  .pill.active { background: rgba(56, 189, 248, 0.18); color: #fff; }
  .btn {
    border: 1px solid var(--panel-border); background: rgba(15, 23, 42, 0.9); color: var(--text);
    font-size: 12px; font-weight: 600; padding: 6px 12px; border-radius: 8px; cursor: pointer; transition: 0.15s;
  }
  .btn:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.12); }
  .btn-play { background: linear-gradient(135deg, #0ea5e9, #06d6a0); color: #04101c; border: none; }
  .btn-play.playing { background: linear-gradient(135deg, #f59e0b, #ef4444); color: #fff; }

  .workspace {
    flex: 1;
    display: grid;
    grid-template-columns: 300px 1fr 310px;
    min-height: 0;
  }
  aside {
    background: var(--panel);
    backdrop-filter: blur(14px);
    padding: 14px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  aside.left { border-right: 1px solid var(--panel-border); }
  aside.right { border-left: 1px solid var(--panel-border); }

  .section-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: var(--accent);
    font-weight: 700; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }
  .card {
    background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 10px; padding: 11px;
  }
  .mode-btn {
    width: 100%; text-align: left; padding: 8px 10px; border-radius: 8px; border: 1px solid transparent;
    background: rgba(15, 23, 42, 0.6); color: var(--muted); font-size: 12px; font-weight: 500;
    cursor: pointer; margin-bottom: 5px; display: flex; justify-content: space-between; align-items: center;
    transition: 0.15s;
  }
  .mode-btn:hover { color: #fff; border-color: rgba(56, 189, 248, 0.3); }
  .mode-btn.active {
    background: rgba(56, 189, 248, 0.14); color: #fff; border-color: rgba(56, 189, 248, 0.5); font-weight: 600;
  }

  .slider-row { margin-bottom: 9px; }
  .slider-header { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px; }
  .gene-name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; }
  .gene-role { font-size: 10px; color: var(--muted); margin-left: 4px; }
  .gene-val { font-family: ui-monospace, monospace; font-size: 11px; color: var(--accent); font-weight: 700; }
  input[type="range"] {
    width: 100%; accent-color: var(--accent); cursor: pointer; height: 4px;
  }
  .preset-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 6px; }
  .preset-btn {
    padding: 6px 8px; font-size: 11px; border-radius: 6px; border: 1px solid rgba(148, 163, 184, 0.2);
    background: rgba(30, 41, 59, 0.7); color: var(--text); cursor: pointer; text-align: center; transition: 0.15s;
  }
  .preset-btn:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.15); }

  .canvas-wrap { position: relative; overflow: hidden; background: #050810; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }

  .hud-top {
    position: absolute; top: 12px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; pointer-events: none;
  }
  .hud-badge {
    background: rgba(6, 10, 18, 0.82); backdrop-filter: blur(8px);
    border: 1px solid var(--panel-border); border-radius: 8px;
    padding: 6px 11px; font-size: 11px; color: var(--text); pointer-events: auto;
    display: flex; align-items: center; gap: 8px;
  }
  .hud-bottom {
    position: absolute; bottom: 14px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: flex-end; pointer-events: none;
  }
  .legend {
    background: rgba(6, 10, 18, 0.85); backdrop-filter: blur(8px);
    border: 1px solid var(--panel-border); border-radius: 10px;
    padding: 8px 12px; display: flex; gap: 14px; font-size: 11px; pointer-events: auto;
  }
  .legend-item { display: flex; align-items: center; gap: 6px; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; }
  .zoom-controls { display: flex; gap: 4px; pointer-events: auto; }

  .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kpi {
    background: rgba(15, 23, 42, 0.75); border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 8px; padding: 9px;
  }
  .kpi-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi-val { font-size: 18px; font-weight: 700; font-family: ui-monospace, monospace; margin-top: 2px; }
  .kpi-delta { font-size: 11px; font-family: ui-monospace, monospace; margin-top: 2px; }
  .pos { color: #06d6a0; }
  .neg { color: #ff4d6d; }
  .neu { color: var(--muted); }

  .comp-bar {
    height: 12px; border-radius: 6px; overflow: hidden; display: flex;
    background: #0f172a; margin: 6px 0;
  }
  .comp-seg { height: 100%; transition: width 0.2s ease; }

  .inspector-row { display: flex; justify-content: space-between; font-size: 12px; padding: 3px 0; border-bottom: 1px solid rgba(148, 163, 184, 0.08); }
  .mini-bar-row { display: flex; align-items: center; gap: 6px; font-size: 11px; margin-top: 4px; }
  .mini-bar-label { width: 54px; font-family: ui-monospace, monospace; color: var(--muted); }
  .mini-bar-track { flex: 1; height: 6px; background: rgba(148, 163, 184, 0.12); border-radius: 3px; overflow: hidden; }
  .mini-bar-fill { height: 100%; background: var(--accent); border-radius: 3px; }
  select {
    width: 100%; background: #0f172a; color: #fff; border: 1px solid var(--panel-border);
    border-radius: 6px; padding: 6px 8px; font-size: 12px; margin-top: 4px;
  }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="brand-dot"></div>
    <h1>SpatialNiche-GNN <span>Live Tumor-to-Niche &amp; Causal Perturbation Simulator</span></h1>
  </div>
  <div class="header-controls">
    <div class="pill-group" id="slideSelector">
      <button class="pill active" data-slide="test">Patient B (Zero-Shot)</button>
      <button class="pill" data-slide="train">Patient A (Train)</button>
    </div>
    <button class="btn btn-play" id="playBtn">▶ Simulate Dynamics</button>
    <button class="btn" id="resetBtn">↺ Reset</button>
  </div>
</header>

<div class="workspace">
  <!-- LEFT PANEL -->
  <aside class="left">
    <div class="card">
      <div class="section-title">1. Visualization Layer</div>
      <button class="mode-btn active" data-mode="niches"><span>🧬 GNN Predicted Niches</span><span>4 Classes</span></button>
      <button class="mode-btn" data-mode="uncertainty"><span>🎯 MC-Dropout Uncertainty</span><span>Entropy</span></button>
      <button class="mode-btn" data-mode="signaling"><span>⚡ Directional L-R Signaling</span><span>GATv2 Flow</span></button>
      <button class="mode-btn" data-mode="immune"><span>🛡️ Immune Exclusion Barrier</span><span>Infiltration</span></button>
      <button class="mode-btn" data-mode="gene"><span>🔬 Gene Expression Map</span><span>Marker</span></button>
      <div id="genePickerWrap" style="display:none; margin-top:6px;">
        <select id="geneSelect">
          <option value="POSTN">POSTN (Niche Remodeling)</option>
          <option value="SPP1">SPP1 (Tumor-Macrophage)</option>
          <option value="COL1A1">COL1A1 (Stroma Collagen)</option>
          <option value="TGFB1">TGFB1 (Immune Evasion)</option>
          <option value="CCL2">CCL2 (Monocyte Recruit)</option>
          <option value="EPCAM">EPCAM (Tumor Core)</option>
          <option value="CD3D">CD3D (T-Cell Infiltrate)</option>
          <option value="ACTB">ACTB (Housekeeping)</option>
        </select>
      </div>
    </div>

    <div class="card">
      <div class="section-title">
        <span>2. In-Silico Perturbation Lab</span>
        <span style="font-size:10px; color:var(--muted); font-weight:400;">0.0x KO ↔ 2.0x Act</span>
      </div>
      <div id="slidersContainer"></div>
      <div class="section-title" style="margin-top:10px;">Therapeutic Presets</div>
      <div class="preset-grid">
        <button class="preset-btn" data-preset="baseline">Baseline Tumor</button>
        <button class="preset-btn" data-preset="dual_ko">POSTN+SPP1 KO</button>
        <button class="preset-btn" data-preset="barrier_ko">TGFB1+CCL2 KO</button>
        <button class="preset-btn" data-preset="control_ko">ACTB Control KO</button>
      </div>
    </div>
  </aside>

  <!-- CENTER CANVAS -->
  <main class="canvas-wrap" id="canvasWrap">
    <canvas id="simCanvas"></canvas>
    <div class="hud-top">
      <div class="hud-badge" id="statusBadge">
        <strong style="color:var(--accent)">PatientB_Slide2</strong>
        <span>600 Visium Spots · 3,600 k=6 Edges · Real PyTorch GATv2 Sensitivities</span>
      </div>
      <div class="hud-badge" id="simTimeBadge">
        <span>Dynamics: <strong id="simStateText">Static Inference</strong> · t = <strong id="simStepText">0</strong></span>
      </div>
    </div>
    <div class="hud-bottom">
      <div class="legend">
        <div class="legend-item"><div class="swatch" style="background:var(--tumor)"></div>Tumor Core</div>
        <div class="legend-item"><div class="swatch" style="background:var(--invasive)"></div>Invasive Interface</div>
        <div class="legend-item"><div class="swatch" style="background:var(--stroma)"></div>Remodeled Stroma</div>
        <div class="legend-item"><div class="swatch" style="background:var(--immune)"></div>Immune Infiltrate</div>
      </div>
      <div class="zoom-controls">
        <button class="btn" id="zoomInBtn">+</button>
        <button class="btn" id="zoomOutBtn">−</button>
        <button class="btn" id="zoomFitBtn">Fit</button>
      </div>
    </div>
  </main>

  <!-- RIGHT PANEL -->
  <aside class="right">
    <div class="card">
      <div class="section-title">Live Perturbation Telemetry</div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Invasive Margin</div>
          <div class="kpi-val" id="kpiInvPct">0.0%</div>
          <div class="kpi-delta neu" id="kpiInvDelta">Δ 0.0%</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Mean Inv. Prob</div>
          <div class="kpi-val" id="kpiInvProb">0.000</div>
          <div class="kpi-delta neu" id="kpiProbDelta">Δ 0.000</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Immune Infiltrate</div>
          <div class="kpi-val" id="kpiImmPct">0.0%</div>
          <div class="kpi-delta neu" id="kpiImmDelta">Δ 0.0%</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">L-R Signal Flux</div>
          <div class="kpi-val" id="kpiFlux">1.00x</div>
          <div class="kpi-delta neu" id="kpiFluxNote">Baseline</div>
        </div>
      </div>
      <div style="margin-top:10px;">
        <div style="font-size:11px; color:var(--muted); display:flex; justify-content:space-between;">
          <span>Tissue Niche Composition</span>
          <span id="compSummary">600 spots</span>
        </div>
        <div class="comp-bar" id="compBar"></div>
      </div>
    </div>

    <div class="card" style="flex:1;">
      <div class="section-title">
        <span>Spot Inspector</span>
        <span style="font-size:10px; color:var(--muted); font-weight:400;" id="inspectorHint">Click any spot</span>
      </div>
      <div id="inspectorBody">
        <p style="font-size:12px; color:var(--muted); line-height:1.5;">
          Hover over the Visium tissue map to preview spots, or <strong>click any hexagonal spot</strong> to inspect its GNN probabilities, MC-Dropout uncertainty, and local gene expression.
        </p>
      </div>
    </div>
  </aside>
</div>

<script>
const SIM_DATA = __SIM_DATA_JSON__;

const NICHE_NAMES = ["Tumor Core", "Invasive Interface", "Remodeled Stroma", "Immune Infiltrate"];
const NICHE_COLORS = ["#ff4d6d", "#ffb703", "#3a86ff", "#06d6a0"];
const GENE_META = {
  POSTN: "Niche ECM",
  SPP1: "Macrophage",
  COL1A1: "Collagen",
  TGFB1: "Immune Evasion",
  CCL2: "Monocyte",
  ACTB: "Control"
};

let currentSlideKey = "test";
let viewMode = "niches";
let selectedGene = "POSTN";
let scales = { POSTN: 1.0, SPP1: 1.0, COL1A1: 1.0, TGFB1: 1.0, CCL2: 1.0, ACTB: 1.0 };
let isPlaying = false;
let simTime = 0;
let selectedSpot = null;
let hoverSpot = null;

// Camera state
let cam = { x: 0, y: 0, zoom: 1 };
let isDragging = false;
let dragStart = { x: 0, y: 0 };

const canvas = document.getElementById("simCanvas");
const ctx = canvas.getContext("2d");

// Particle system for directional GATv2 attention edges
let particles = [];
function initParticles() {
  const slide = SIM_DATA[currentSlideKey];
  particles = slide.edges.map((e, idx) => ({
    src: e[0],
    dst: e[1],
    w: e[2],
    t: (idx * 0.137) % 1.0,
    speed: 0.004 + Math.min(0.012, e[2] * 0.03),
  }));
}

function softmax(logits) {
  const m = Math.max(logits[0], logits[1], logits[2], logits[3]);
  const e0 = Math.exp(logits[0] - m);
  const e1 = Math.exp(logits[1] - m);
  const e2 = Math.exp(logits[2] - m);
  const e3 = Math.exp(logits[3] - m);
  const s = e0 + e1 + e2 + e3;
  return [e0 / s, e1 / s, e2 / s, e3 / s];
}

// Compute live perturbed probabilities for all spots using real PyTorch sensitivity deltas
function computeLiveState() {
  const slide = SIM_DATA[currentSlideKey];
  const n = slide.n_spots;
  const probs = new Array(n);
  const preds = new Array(n);
  const baseProbs = new Array(n);
  const basePreds = new Array(n);

  // Dynamic tissue remodeling modifier when playing
  const barrierBlock = ((1.0 - scales.POSTN) + (1.0 - scales.SPP1) + (1.0 - scales.TGFB1)) / 3.0;
  const dynPhase = isPlaying ? Math.sin(simTime * 0.04) * 0.5 + 0.5 : 0.0;
  const immBoost = isPlaying && barrierBlock > 0.2 ? barrierBlock * (0.6 + 0.4 * dynPhase) * 2.2 : 0.0;

  for (let i = 0; i < n; i++) {
    const bl = slide.base_logits[i];
    const bp = softmax(bl);
    baseProbs[i] = bp;
    basePreds[i] = bp.indexOf(Math.max(...bp));

    let l0 = bl[0], l1 = bl[1], l2 = bl[2], l3 = bl[3];
    for (const [g, s] of Object.entries(scales)) {
      const pd = slide.perturb_deltas[g];
      if (!pd) continue;
      if (s < 1.0) {
        const f = 1.0 - s;
        const d = pd.ko[i];
        l0 += f * d[0]; l1 += f * d[1]; l2 += f * d[2]; l3 += f * d[3];
      } else if (s > 1.0) {
        const f = s - 1.0;
        const d = pd.act[i];
        l0 += f * d[0]; l1 += f * d[1]; l2 += f * d[2]; l3 += f * d[3];
      }
    }

    // In live dynamics mode, breaching the secretome barrier recruits immune cells into the interface
    if (immBoost > 0 && (basePreds[i] === 1 || basePreds[i] === 2)) {
      l3 += immBoost;
      l1 -= immBoost * 0.7;
    }

    const p = softmax([l0, l1, l2, l3]);
    probs[i] = p;
    preds[i] = p.indexOf(Math.max(...p));
  }
  return { probs, preds, baseProbs, basePreds };
}

function fitCamera() {
  const slide = SIM_DATA[currentSlideKey];
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of slide.pos) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const spanX = maxX - minX + 2;
  const spanY = maxY - minY + 2;
  cam.zoom = Math.min(rect.width / spanX, rect.height / spanY) * 0.86;
  cam.x = rect.width / 2 - ((minX + maxX) / 2) * cam.zoom;
  cam.y = rect.height / 2 - ((minY + maxY) / 2) * cam.zoom;
}

function worldToScreen(wx, wy) {
  return [wx * cam.zoom + cam.x, wy * cam.zoom + cam.y];
}

function screenToWorld(sx, sy) {
  return [(sx - cam.x) / cam.zoom, (sy - cam.y) / cam.zoom];
}

function drawHex(x, y, r) {
  ctx.beginPath();
  for (let a = 0; a < 6; a++) {
    const ang = (Math.PI / 3) * a + Math.PI / 6;
    const px = x + r * Math.cos(ang);
    const py = y + r * Math.sin(ang);
    if (a === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function heatColor(t) {
  const v = Math.max(0, Math.min(1, t));
  // Viridis-like cyber heat: deep navy -> cyan -> amber -> magenta
  if (v < 0.33) {
    const k = v / 0.33;
    return `rgb(${Math.round(15 + k * 20)}, ${Math.round(25 + k * 140)}, ${Math.round(65 + k * 160)})`;
  } else if (v < 0.66) {
    const k = (v - 0.33) / 0.33;
    return `rgb(${Math.round(35 + k * 220)}, ${Math.round(165 + k * 20)}, ${Math.round(225 - k * 180)})`;
  } else {
    const k = (v - 0.66) / 0.34;
    return `rgb(255, ${Math.round(185 - k * 120)}, ${Math.round(45 + k * 70)})`;
  }
}

function render() {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    fitCamera();
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  const slide = SIM_DATA[currentSlideKey];
  const state = computeLiveState();
  const hexR = Math.max(4, cam.zoom * 0.48);

  // Subtle background grid
  ctx.strokeStyle = "rgba(56, 189, 248, 0.035)";
  ctx.lineWidth = 1;
  const step = 40;
  for (let gx = (cam.x % step); gx < rect.width; gx += step) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, rect.height); ctx.stroke();
  }
  for (let gy = (cam.y % step); gy < rect.height; gy += step) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(rect.width, gy); ctx.stroke();
  }

  // Gene range if in gene mode
  let gMin = 0, gMax = 1, gArr = null;
  if (viewMode === "gene") {
    gArr = slide.genes[selectedGene] || [];
    gMin = Math.min(...gArr);
    gMax = Math.max(...gArr) || 1;
  }
  const entMax = Math.max(...slide.entropy) || 1;
  const signalFlux = (scales.POSTN + scales.SPP1 + scales.TGFB1 + scales.CCL2) / 4.0;

  // Draw Spots
  for (let i = 0; i < slide.n_spots; i++) {
    const [sx, sy] = worldToScreen(slide.pos[i][0], slide.pos[i][1]);
    const pred = state.preds[i];
    const p = state.probs[i];

    let fill = NICHE_COLORS[pred];
    let alpha = 0.88;

    if (viewMode === "uncertainty") {
      fill = heatColor(slide.entropy[i] / entMax);
      alpha = 0.92;
    } else if (viewMode === "signaling") {
      fill = NICHE_COLORS[pred];
      alpha = pred === 1 ? 0.92 : 0.38;
    } else if (viewMode === "immune") {
      if (pred === 3) { fill = "#06d6a0"; alpha = 0.98; }
      else if (pred === 1) { fill = "#ffb703"; alpha = 0.85; }
      else if (pred === 0) { fill = "#ff4d6d"; alpha = 0.55; }
      else { fill = "#1e293b"; alpha = 0.45; }
    } else if (viewMode === "gene" && gArr) {
      const norm = (gArr[i] - gMin) / (gMax - gMin + 1e-6);
      fill = heatColor(norm);
      alpha = 0.92;
    }

    drawHex(sx, sy, hexR);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = fill;
    ctx.fill();

    // Subtle glow on Invasive Interface
    if (viewMode === "niches" && pred === 1 && p[1] > 0.45) {
      ctx.globalAlpha = 0.35;
      ctx.strokeStyle = "#ffb703";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    } else {
      ctx.globalAlpha = 0.22;
      ctx.strokeStyle = "#020617";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1.0;

  // Draw Directional GATv2 Attention Edges & Animated Signal Particles
  const showEdges = viewMode === "signaling" || viewMode === "niches" || isPlaying;
  if (showEdges && signalFlux > 0.05) {
    const edgeAlpha = viewMode === "signaling" ? 0.34 : 0.10;
    for (const e of slide.edges) {
      const [x1, y1] = worldToScreen(slide.pos[e[0]][0], slide.pos[e[0]][1]);
      const [x2, y2] = worldToScreen(slide.pos[e[1]][0], slide.pos[e[1]][1]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = `rgba(255, 183, 3, ${Math.min(0.6, edgeAlpha * signalFlux)})`;
      ctx.lineWidth = viewMode === "signaling" ? 1.4 : 0.8;
      ctx.stroke();
    }

    // Animated signal pulses
    for (const pt of particles) {
      pt.t = (pt.t + pt.speed * Math.max(0.2, signalFlux)) % 1.0;
      const [x1, y1] = worldToScreen(slide.pos[pt.src][0], slide.pos[pt.src][1]);
      const [x2, y2] = worldToScreen(slide.pos[pt.dst][0], slide.pos[pt.dst][1]);
      const px = x1 + (x2 - x1) * pt.t;
      const py = y1 + (y2 - y1) * pt.t;
      ctx.beginPath();
      ctx.arc(px, py, viewMode === "signaling" ? 2.6 : 1.7, 0, Math.PI * 2);
      ctx.fillStyle = state.preds[pt.src] === 0 ? "#ff4d6d" : "#ffd166";
      ctx.globalAlpha = Math.min(1.0, 0.5 + 0.5 * signalFlux);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;
  }

  // Highlight hovered & selected spots
  for (const [idx, color, lw] of [[hoverSpot, "#ffffff", 2], [selectedSpot, "#38bdf8", 3]]) {
    if (idx !== null && idx >= 0 && idx < slide.n_spots) {
      const [sx, sy] = worldToScreen(slide.pos[idx][0], slide.pos[idx][1]);
      drawHex(sx, sy, hexR + 2);
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.stroke();
    }
  }

  updateTelemetry(state);
  if (isPlaying) {
    simTime += 1;
    document.getElementById("simStepText").textContent = simTime;
  }
  requestAnimationFrame(render);
}

function updateTelemetry(state) {
  const n = state.preds.length;
  let invCount = 0, baseInvCount = 0, immCount = 0, baseImmCount = 0;
  let invProbSum = 0, baseInvProbSum = 0;
  const counts = [0, 0, 0, 0];

  for (let i = 0; i < n; i++) {
    counts[state.preds[i]]++;
    if (state.preds[i] === 1) invCount++;
    if (state.basePreds[i] === 1) baseInvCount++;
    if (state.preds[i] === 3) immCount++;
    if (state.basePreds[i] === 3) baseImmCount++;
    invProbSum += state.probs[i][1];
    baseInvProbSum += state.baseProbs[i][1];
  }

  const invPct = (invCount / n) * 100;
  const dInvPct = ((invCount - baseInvCount) / n) * 100;
  const invProb = invProbSum / n;
  const dInvProb = (invProbSum - baseInvProbSum) / n;
  const immPct = (immCount / n) * 100;
  const dImmPct = ((immCount - baseImmCount) / n) * 100;
  const flux = (scales.POSTN + scales.SPP1 + scales.TGFB1 + scales.CCL2) / 4.0;

  document.getElementById("kpiInvPct").textContent = invPct.toFixed(1) + "%";
  const elDInv = document.getElementById("kpiInvDelta");
  elDInv.textContent = `Δ ${dInvPct >= 0 ? "+" : ""}${dInvPct.toFixed(1)}%`;
  elDInv.className = "kpi-delta " + (dInvPct < -0.1 ? "pos" : dInvPct > 0.1 ? "neg" : "neu");

  document.getElementById("kpiInvProb").textContent = invProb.toFixed(3);
  const elDProb = document.getElementById("kpiProbDelta");
  elDProb.textContent = `Δ ${dInvProb >= 0 ? "+" : ""}${dInvProb.toFixed(4)}`;
  elDProb.className = "kpi-delta " + (dInvProb < -0.001 ? "pos" : dInvProb > 0.001 ? "neg" : "neu");

  document.getElementById("kpiImmPct").textContent = immPct.toFixed(1) + "%";
  const elDImm = document.getElementById("kpiImmDelta");
  elDImm.textContent = `Δ ${dImmPct >= 0 ? "+" : ""}${dImmPct.toFixed(1)}%`;
  elDImm.className = "kpi-delta " + (dImmPct > 0.1 ? "pos" : dImmPct < -0.1 ? "neg" : "neu");

  document.getElementById("kpiFlux").textContent = flux.toFixed(2) + "x";
  document.getElementById("kpiFluxNote").textContent = flux < 0.5 ? "Suppressed" : flux > 1.3 ? "Hyperactive" : "Baseline";

  const compBar = document.getElementById("compBar");
  compBar.innerHTML = counts.map((c, idx) =>
    `<div class="comp-seg" style="width:${(c / n) * 100}%; background:${NICHE_COLORS[idx]}" title="${NICHE_NAMES[idx]}: ${c}"></div>`
  ).join("");
  document.getElementById("compSummary").textContent = `${counts[0]}T · ${counts[1]}I · ${counts[2]}S · ${counts[3]}Im`;

  if (selectedSpot !== null) renderInspector(selectedSpot, state);
}

function renderInspector(idx, state) {
  const slide = SIM_DATA[currentSlideKey];
  const pred = state.preds[idx];
  const gt = slide.y_true[idx];
  const p = state.probs[idx];
  const ent = slide.entropy[idx];

  let html = `
    <div class="inspector-row"><span style="color:var(--muted)">Spot ID</span><strong>#${idx} (${slide.pos[idx][0].toFixed(1)}, ${slide.pos[idx][1].toFixed(1)})</strong></div>
    <div class="inspector-row"><span style="color:var(--muted)">GNN Prediction</span><strong style="color:${NICHE_COLORS[pred]}">${NICHE_NAMES[pred]}</strong></div>
    <div class="inspector-row"><span style="color:var(--muted)">Ground Truth</span><span>${NICHE_NAMES[gt]}</span></div>
    <div class="inspector-row"><span style="color:var(--muted)">Invasive Prob</span><strong>${(p[1] * 100).toFixed(1)}%</strong></div>
    <div class="inspector-row"><span style="color:var(--muted)">MC-Dropout Entropy</span><strong>${ent.toFixed(4)}</strong></div>
    <div style="font-size:11px; color:var(--accent); font-weight:700; margin:10px 0 4px;">Marker Expression</div>
  `;
  for (const g of ["POSTN", "SPP1", "TGFB1", "COL1A1", "EPCAM", "CD3D"]) {
    const arr = slide.genes[g];
    if (!arr) continue;
    const val = arr[idx] * (scales[g] !== undefined ? scales[g] : 1.0);
    const pct = Math.min(100, (val / 6.0) * 100);
    html += `
      <div class="mini-bar-row">
        <span class="mini-bar-label">${g}</span>
        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${pct}%"></div></div>
        <span style="width:32px; text-align:right; font-family:ui-monospace,monospace;">${val.toFixed(1)}</span>
      </div>
    `;
  }
  document.getElementById("inspectorBody").innerHTML = html;
}

// Build Perturbation Sliders
const slidersContainer = document.getElementById("slidersContainer");
for (const [gene, role] of Object.entries(GENE_META)) {
  const div = document.createElement("div");
  div.className = "slider-row";
  div.innerHTML = `
    <div class="slider-header">
      <span><span class="gene-name">${gene}</span><span class="gene-role">${role}</span></span>
      <span class="gene-val" id="val_${gene}">1.00x</span>
    </div>
    <input type="range" min="0" max="2" step="0.05" value="1" id="slider_${gene}" />
  `;
  slidersContainer.appendChild(div);
  const inp = div.querySelector("input");
  inp.addEventListener("input", () => {
    scales[gene] = parseFloat(inp.value);
    document.getElementById(`val_${gene}`).textContent = scales[gene].toFixed(2) + "x";
  });
}

function setPreset(name) {
  const presets = {
    baseline: { POSTN: 1, SPP1: 1, COL1A1: 1, TGFB1: 1, CCL2: 1, ACTB: 1 },
    dual_ko: { POSTN: 0, SPP1: 0, COL1A1: 0.5, TGFB1: 1, CCL2: 1, ACTB: 1 },
    barrier_ko: { POSTN: 0.3, SPP1: 0.3, COL1A1: 1, TGFB1: 0, CCL2: 0, ACTB: 1 },
    control_ko: { POSTN: 1, SPP1: 1, COL1A1: 1, TGFB1: 1, CCL2: 1, ACTB: 0 },
  };
  const target = presets[name];
  for (const [g, v] of Object.entries(target)) {
    scales[g] = v;
    document.getElementById(`slider_${g}`).value = v;
    document.getElementById(`val_${g}`).textContent = v.toFixed(2) + "x";
  }
}

document.querySelectorAll(".preset-btn").forEach(btn => {
  btn.addEventListener("click", () => setPreset(btn.dataset.preset));
});

document.querySelectorAll(".mode-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    viewMode = btn.dataset.mode;
    document.getElementById("genePickerWrap").style.display = viewMode === "gene" ? "block" : "none";
  });
});

document.getElementById("geneSelect").addEventListener("change", (e) => {
  selectedGene = e.target.value;
});

document.querySelectorAll("#slideSelector .pill").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#slideSelector .pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentSlideKey = btn.dataset.slide;
    selectedSpot = null;
    document.getElementById("statusBadge").innerHTML =
      `<strong style="color:var(--accent)">${SIM_DATA[currentSlideKey].slide_id}</strong>
       <span>600 Visium Spots · 3,600 k=6 Edges · Real PyTorch GATv2 Sensitivities</span>`;
    initParticles();
    fitCamera();
  });
});

document.getElementById("playBtn").addEventListener("click", () => {
  isPlaying = !isPlaying;
  const btn = document.getElementById("playBtn");
  btn.textContent = isPlaying ? "⏸ Pause Dynamics" : "▶ Simulate Dynamics";
  btn.classList.toggle("playing", isPlaying);
  document.getElementById("simStateText").textContent = isPlaying ? "Active Remodeling" : "Static Inference";
});

document.getElementById("resetBtn").addEventListener("click", () => {
  setPreset("baseline");
  simTime = 0;
  document.getElementById("simStepText").textContent = "0";
  fitCamera();
});

document.getElementById("zoomInBtn").addEventListener("click", () => { cam.zoom *= 1.2; });
document.getElementById("zoomOutBtn").addEventListener("click", () => { cam.zoom /= 1.2; });
document.getElementById("zoomFitBtn").addEventListener("click", fitCamera);

// Canvas interactions: pan, zoom, hover, click
function findNearestSpot(sx, sy) {
  const [wx, wy] = screenToWorld(sx, sy);
  const slide = SIM_DATA[currentSlideKey];
  let best = -1, bestDist = 0.65;
  for (let i = 0; i < slide.n_spots; i++) {
    const dx = slide.pos[i][0] - wx;
    const dy = slide.pos[i][1] - wy;
    const d = Math.hypot(dx, dy);
    if (d < bestDist) { bestDist = d; best = i; }
  }
  return best;
}

canvas.addEventListener("mousedown", (e) => {
  isDragging = true;
  dragStart = { x: e.clientX, y: e.clientY, camX: cam.x, camY: cam.y, moved: false };
});
window.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  if (isDragging) {
    const dx = e.clientX - dragStart.x;
    const dy = e.clientY - dragStart.y;
    if (Math.hypot(dx, dy) > 4) dragStart.moved = true;
    cam.x = dragStart.camX + dx;
    cam.y = dragStart.camY + dy;
  } else {
    const idx = findNearestSpot(e.clientX - rect.left, e.clientY - rect.top);
    hoverSpot = idx >= 0 ? idx : null;
  }
});
window.addEventListener("mouseup", (e) => {
  if (isDragging && !dragStart.moved) {
    const rect = canvas.getBoundingClientRect();
    const idx = findNearestSpot(e.clientX - rect.left, e.clientY - rect.top);
    if (idx >= 0) selectedSpot = idx;
  }
  isDragging = false;
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  cam.x = mx - (mx - cam.x) * factor;
  cam.y = my - (my - cam.y) * factor;
  cam.zoom *= factor;
}, { passive: false });

initParticles();
fitCamera();
requestAnimationFrame(render);
</script>
</body>
</html>
"""


def main() -> None:
    cfg = load_config("configs/default.yaml")
    set_seed(cfg["project"]["seed"])
    device = resolve_device(local_cpu_only=True, requested_device="cpu")

    print("[Simulator] Generating PatientA_Slide1 and PatientB_Slide2...")
    slide1, slide2 = generate_synthetic_visium_pair(seed=cfg["project"]["seed"])

    processor = MultimodalFeatureProcessor(
        gene_pca_dim=cfg["data"]["gene_pca_dim"],
        vision_pca_dim=cfg["data"]["vision_pca_dim"],
        use_stain_norm=cfg["data"]["use_stain_norm"],
        seed=cfg["project"]["seed"],
    )
    train_data, test_data = processor.fit_transform_pair(
        slide1, slide2, k=cfg["graph"]["k_neighbors"]
    )
    train_data = train_data.to(device)
    test_data = test_data.to(device)

    print("[Simulator] Training SpatialNiche-GNN (spatial_niche_gnn)...")
    res = train_single_variant("spatial_niche_gnn", train_data, test_data, cfg, device)
    model: SpatialNicheModel = res["model"]

    print("[Simulator] Extracting predictions, attention edges, and causal sensitivities...")
    payload = {
        "train": _extract_slide_payload(model, processor, train_data, device),
        "test": _extract_slide_payload(model, processor, test_data, device),
    }

    out_path = Path("results/spatial_simulator.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__SIM_DATA_JSON__", json.dumps(payload, separators=(",", ":")))
    out_path.write_text(html, encoding="utf-8")
    print(f"[Simulator] Built {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
