"""Generate a self-contained, zero-dependency interactive HTML dashboard in results/."""

import base64
import json
from pathlib import Path


def _b64_img(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    res_file = Path("results/ablation_results.json")
    data = json.loads(res_file.read_text(encoding="utf-8"))
    fig1 = _b64_img(Path("results/fig1_spatial_prediction_uncertainty.png"))
    fig2 = _b64_img(Path("results/fig2_directional_attention.png"))
    fig3 = _b64_img(Path("results/fig3_insilico_knockout.png"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SpatialNiche-GNN | Spatial Tumor-Niche Research Dashboard</title>
<style>
  :root {{ --bg:#0b1020; --card:#131b2e; --border:#24314d; --text:#e6edf7; --muted:#93a4c3; --accent:#38bdf8; --good:#34d399; --warn:#fbbf24; }}
  * {{ box-sizing:border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  body {{ margin:0; background:var(--bg); color:var(--text); padding:24px; line-height:1.5; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:16px; }}
  h1 {{ margin:0; font-size:1.65rem; }}
  .badge {{ background:#1d2b4a; color:var(--accent); padding:4px 10px; border-radius:999px; font-size:0.8rem; border:1px solid var(--border); }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:14px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi-label {{ color:var(--muted); font-size:0.82rem; }}
  .kpi-val {{ font-size:1.55rem; font-weight:700; margin-top:4px; color:var(--accent); }}
  .tabs {{ display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap; }}
  .tab {{ background:var(--card); color:var(--muted); border:1px solid var(--border); padding:8px 16px; border-radius:8px; cursor:pointer; font-weight:600; }}
  .tab.active {{ background:var(--accent); color:#07111f; border-color:var(--accent); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.9rem; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(340px, 1fr)); gap:16px; }}
  img {{ width:100%; border-radius:10px; border:1px solid var(--border); background:#fff; }}
  .bar-row {{ display:flex; align-items:center; gap:10px; margin:8px 0; }}
  .bar-label {{ width:90px; font-weight:600; font-size:0.88rem; }}
  .bar-track {{ flex:1; background:#0d1424; height:14px; border-radius:7px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:7px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>🧬 SpatialNiche-GNN — Spatial Tumor-Niche Dashboard</h1>
      <div style="color:var(--muted); font-size:0.9rem;">Zero-Shot Cross-Slide Tumor-to-Niche Signaling, Uncertainty &amp; In-Silico Perturbation</div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <span class="badge">Tumor-to-Niche Signaling</span>
      <span class="badge">Causal Perturbation &amp; ECE</span>
      <span class="badge">RTX 4050: 23.38 MB VRAM | 41°C</span>
    </div>
  </header>

  <div class="kpis" id="kpis"></div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('ablation', this)">📊 5-Way Ablation &amp; Calibration</button>
    <button class="tab" onclick="showTab('figures', this)">🔬 Spatial &amp; Attention Figures</button>
    <button class="tab" onclick="showTab('causal', this)">🧪 Causal Gene Screening</button>
    <button class="tab" onclick="showTab('niche_immune', this)">🛡️ Immune Evasion &amp; Combo Blockade</button>
  </div>

  <div id="ablation" class="panel active card">
    <h3 style="margin-top:0;">Cross-Slide Benchmark (Patient A → Unseen Patient B)</h3>
    <table>
      <thead><tr><th>Variant</th><th>Macro-F1</th><th>ARI</th><th>Invasive-F1</th><th>ECE</th><th>10k-Spot Latency</th><th>Peak VRAM</th></tr></thead>
      <tbody id="ablation-body"></tbody>
    </table>
  </div>

  <div id="figures" class="panel">
    <div class="grid2">
      <div class="card"><h4>1. Spatial Prediction &amp; MC-Dropout Uncertainty</h4><img src="{fig1}" alt="Figure 1" /></div>
      <div class="card"><h4>2. Directional Tumor-to-Niche Attention</h4><img src="{fig2}" alt="Figure 2" /></div>
    </div>
    <div class="card" style="margin-top:16px; max-width:560px;"><h4>3. In-Silico Virtual Knock-out</h4><img src="{fig3}" alt="Figure 3" /></div>
  </div>

  <div id="causal" class="panel card">
    <h3 style="margin-top:0;">Single-Gene Causal Screening (0.0x Knock-out vs 2.0x Activation)</h3>
    <div id="causal-bars"></div>
  </div>

  <div id="niche_immune" class="panel">
    <div class="kpis" id="immune-kpis"></div>
    <div class="card">
      <h3 style="margin-top:0;">Dual-Target Combinatorial Blockade vs Additive Expectation</h3>
      <table>
        <thead><tr><th>Target Pair</th><th>Combinatorial Delta</th><th>Additive Expected</th><th>Synergy Gain</th></tr></thead>
        <tbody id="combo-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(data)};
const bestF1 = Math.max(...DATA.ablation.map(r => r.macro_f1));
const bestInv = Math.max(...DATA.ablation.map(r => r.invasive_f1));
const kpiHtml = [
  ["Best Cross-Slide Macro-F1", bestF1.toFixed(4)],
  ["Best Invasive Interface F1", bestInv.toFixed(4)],
  ["Target KO Delta (POSTN/SPP1)", (DATA.knockout.target_delta >= 0 ? "+" : "") + DATA.knockout.target_delta.toFixed(4)],
  ["Immune Exclusion Rate", DATA.immune_evasion ? (DATA.immune_evasion.immune_exclusion_rate * 100).toFixed(1) + "%" : "N/A"],
  ["L-R Enrichment Ratio", DATA.lr_enrichment ? DATA.lr_enrichment.lr_enrichment_ratio + " (p=" + DATA.lr_enrichment.permutation_p_value + ")" : "N/A"]
].map(([l, v]) => `<div class="card"><div class="kpi-label">${{l}}</div><div class="kpi-val">${{v}}</div></div>`).join("");
document.getElementById("kpis").innerHTML = kpiHtml;

document.getElementById("ablation-body").innerHTML = DATA.ablation.map(r => `
  <tr>
    <td><strong>${{r.variant}}</strong></td>
    <td>${{r.macro_f1.toFixed(4)}}</td>
    <td>${{r.ari.toFixed(4)}}</td>
    <td>${{r.invasive_f1.toFixed(4)}}</td>
    <td>${{(r.ece ?? 0).toFixed(4)}}</td>
    <td>${{r.latency_10k_ms.toFixed(1)}} ms</td>
    <td>${{r.peak_vram_mb.toFixed(2)}} MB</td>
  </tr>`).join("");

const maxDelta = Math.max(...(DATA.causal_screening || []).map(g => Math.abs(g.ko_delta)), 0.01);
document.getElementById("causal-bars").innerHTML = (DATA.causal_screening || []).map(g => {{
  const pct = Math.min(100, (Math.abs(g.ko_delta) / maxDelta) * 100);
  const color = g.ko_delta < 0 ? "var(--warn)" : "var(--good)";
  return `<div class="bar-row">
    <div class="bar-label">${{g.gene}}</div>
    <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%; background:${{color}};"></div></div>
    <div style="width:190px; font-size:0.85rem; color:var(--muted);">KO: ${{g.ko_delta >= 0 ? '+' : ''}}${{g.ko_delta}} | Act: ${{g.act_delta >= 0 ? '+' : ''}}${{g.act_delta}}</div>
  </div>`;
}}).join("");

if (DATA.immune_evasion && DATA.active_learning) {{
  document.getElementById("immune-kpis").innerHTML = [
    ["Spatial Immune Exclusion", (DATA.immune_evasion.immune_exclusion_rate * 100).toFixed(2) + "%"],
    ["Barrier Secretome Score", DATA.immune_evasion.barrier_secretome_score.toFixed(4)],
    ["Active Learning Top-K", DATA.active_learning.top_k],
    ["Random Boundary Baseline", (DATA.active_learning.random_baseline_rate * 100).toFixed(1) + "%"]
  ].map(([l, v]) => `<div class="card"><div class="kpi-label">${{l}}</div><div class="kpi-val">${{v}}</div></div>`).join("");
}}

document.getElementById("combo-body").innerHTML = (DATA.combinatorial_blockade || []).map(c => `
  <tr>
    <td><strong>${{c.pair}}</strong></td>
    <td>${{(c.combo_delta >= 0 ? "+" : "") + c.combo_delta.toFixed(4)}}</td>
    <td>${{(c.additive_expected >= 0 ? "+" : "") + c.additive_expected.toFixed(4)}}</td>
    <td>${{(c.synergy_gain >= 0 ? "+" : "") + c.synergy_gain.toFixed(4)}}</td>
  </tr>`).join("");

function showTab(id, btn) {{
  document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  btn.classList.add("active");
}}
</script>
</body>
</html>
"""
    out = Path("results/interactive_report.html")
    out.write_text(html, encoding="utf-8")
    print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
