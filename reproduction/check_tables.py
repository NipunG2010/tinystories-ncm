"""Offline numerical reproduction from released measurements. No model downloads."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    *[(f"reproduction/{name}.py", "--check") for name in (
        "main_table", "budget_table", "schedule_table", "medium_table", "scale_table",
        "xsum_table", "difficulty", "break_even")],
    ("reproduction/selection.py", "--check", "--binary", "reproduction/binary.npz"),
    ("reproduction/repeat_table.py",),
    ("reproduction/timing_sensitivity.py",),
    ("tests/check_forecast.py",),
    ("reproduction/predict_budget.py",),
    ("tests/check_matched_diversity.py",),
    ("reproduction/diversity.py",),
    ("reproduction/optimized_table.py",),
    ("reproduction/latent_quality.py",),
    ("reproduction/batch32_quality.py",),
    ("reproduction/quality_ranking.py",),
    ("reproduction/adaptive_width.py",),
    ("reproduction/xsum_widths.py",),
]


if __name__ == "__main__":
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
    for case in CASES:
        print("Running", *case, flush=True)
        subprocess.run([sys.executable, *case], cwd=ROOT, env=env, check=True)
    print("Completed", len(CASES), "archived measurement checks and analyses.")
