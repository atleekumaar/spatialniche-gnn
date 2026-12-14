"""
Kaggle GPU Runner for SpatialNiche-GNN.
Upload this repo to Kaggle (or clone from GitHub) and run with GPU T4/P100 enabled:
    python kaggle_runner.py
"""

import os
import subprocess
import sys


def main() -> None:
    print("Running SpatialNiche-GNN on Kaggle environment...")
    print("CUDA available:", os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "local-check"))
    cmd = [
        sys.executable,
        "-m",
        "src.train",
        "--config",
        "configs/default.yaml",
        "--source",
        "hf_stream",
        "--device",
        "auto",
        "--ablation",
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
