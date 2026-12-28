"""Package local SpatialNiche-GNN repo into a self-contained Kaggle GPU script."""

import base64
from pathlib import Path


FILES_TO_EMBED = [
    "configs/default.yaml",
    "src/__init__.py",
    "src/utils.py",
    "src/data/__init__.py",
    "src/data/streaming_loader.py",
    "src/data/kaggle_stimage_loader.py",
    "src/data/graph_builder.py",
    "src/models/__init__.py",
    "src/models/spatial_niche_gnn.py",
    "src/models/causal_regularizer.py",
    "src/models/sota_baselines.py",
    "src/analysis/__init__.py",
    "src/analysis/metrics.py",
    "src/analysis/interpretability.py",
    "src/train.py",
    "scripts/run_real_visium_benchmark.py",
    "scripts/run_multicohort_kaggle.py",
]


def main() -> None:
    encoded = {}
    for rel_path in FILES_TO_EMBED:
        content = Path(rel_path).read_bytes()
        encoded[rel_path] = base64.b64encode(content).decode("ascii")

    script_lines = [
        '"""Auto-generated Kaggle GPU runner for SpatialNiche-GNN."""',
        "import base64",
        "import os",
        "import subprocess",
        "import sys",
        "from pathlib import Path",
        "",
        "import torch",
        "",
        f"EMBEDDED_FILES = {encoded!r}",
        "",
        "def materialize_repo() -> None:",
        "    for rel, b64 in EMBEDDED_FILES.items():",
        "        p = Path(rel)",
        "        p.parent.mkdir(parents=True, exist_ok=True)",
        "        p.write_bytes(base64.b64decode(b64))",
        "",
        "if __name__ == '__main__':",
        "    print('=== SpatialNiche-GNN Kaggle GPU Run ===')",
        "    print('CUDA available:', torch.cuda.is_available())",
        "    if torch.cuda.is_available():",
        "        print('GPU:', torch.cuda.get_device_name(0))",
        "    materialize_repo()",
        "    cmd = [sys.executable, 'scripts/run_multicohort_kaggle.py']",
        "    subprocess.run(cmd, check=True)",
        "    print('=== Done! Outputs saved in results/multicohort_kaggle_results.json ===')",
    ]

    out_file = Path("kaggle_kernel/spatialniche_gnn_kaggle.py")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    print(f"Built {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
