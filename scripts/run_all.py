"""Run the whole pipeline from the raw data to the final tables and figures.

Steps, in order:
    1  download_data.py           download and check the dataset
    2  prepare_data.py            remove duplicates, add features, 60/20/20 split
    3  notebooks/01_eda.ipynb     exploratory analysis (training split only)
    4  train_baseline.py          Logistic Regression
    5  train_random_forest.py     Random Forest (none, class weights, SMOTE)
    6  train_isolation_forest.py  Isolation Forest
    7  tune_threshold.py          validation thresholds, final test results
    8  mcnemar.py                 McNemar's test, LR vs RF
    9  ablation.py                feature sets, SMOTE ratio, Isolation Forest inputs
    10 cv_threshold.py            thresholds from CV predictions and a cost matrix
    11 feature_importance.py      impurity, permutation and LR coefficients
    12 error_analysis.py          which frauds are missed and why
    13 score.py                   scoring demo on 5 test frauds

The full run takes about 40 minutes on a laptop CPU (Random Forest training,
the ablation and the CV predictions take most of it). Stops at the first step
that fails.

Usage:
    python scripts/run_all.py              # everything
    python scripts/run_all.py --quick      # skip the ablation (about 25 min less)
    python scripts/run_all.py --from 8     # start at step 8 (models already trained)
    python scripts/run_all.py --fresh      # recompute the cached CV predictions too
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = [
    ("download data", [PY, "scripts/download_data.py"]),
    ("prepare data", [PY, "scripts/prepare_data.py"]),
    ("EDA notebook", None),  # filled in below, needs a temp folder
    ("Logistic Regression", [PY, "scripts/train_baseline.py"]),
    ("Random Forest", [PY, "scripts/train_random_forest.py"]),
    ("Isolation Forest", [PY, "scripts/train_isolation_forest.py"]),
    ("thresholds + final test", [PY, "scripts/tune_threshold.py"]),
    ("McNemar's test", [PY, "scripts/mcnemar.py"]),
    ("ablation", [PY, "scripts/ablation.py"]),
    ("CV + cost thresholds", [PY, "scripts/cv_threshold.py"]),
    ("feature importance", [PY, "scripts/feature_importance.py"]),
    ("error analysis", [PY, "scripts/error_analysis.py"]),
    ("scoring demo", [PY, "scripts/score.py", "--sample", "fraud", "--n", "5", "--seed", "42"]),
]
ABLATION_STEP = 9


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the full fraud detection pipeline.")
    p.add_argument("--from", dest="start", type=int, default=1, help="step to start at (1-13)")
    p.add_argument("--quick", action="store_true", help="skip the ablation study")
    p.add_argument("--fresh", action="store_true", help="delete models/oof_scores.joblib first")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.start <= len(STEPS):
        sys.exit(f"--from must be between 1 and {len(STEPS)}")

    if args.fresh:
        cache = ROOT / "models" / "oof_scores.joblib"
        if cache.exists():
            cache.unlink()
            print(f"deleted {cache.relative_to(ROOT)}")

    # Run the notebook into a temp folder so the tracked notebook is not rewritten.
    # The figures it saves still go to results/figures/.
    tmp = tempfile.mkdtemp(prefix="eda_")
    STEPS[2] = ("EDA notebook", [PY, "-m", "jupyter", "nbconvert", "--to", "notebook",
                                 "--execute", "--output-dir", tmp, "notebooks/01_eda.ipynb"])

    times = []
    total_start = time.time()
    for i, (name, cmd) in enumerate(STEPS, start=1):
        if i < args.start:
            continue
        if args.quick and i == ABLATION_STEP:
            print(f"\n[{i}/{len(STEPS)}] {name}: skipped (--quick)")
            continue
        print(f"\n[{i}/{len(STEPS)}] {name}", flush=True)
        start = time.time()
        result = subprocess.run(cmd, cwd=ROOT)
        took = time.time() - start
        if result.returncode != 0:
            sys.exit(f"\nstep {i} ({name}) failed after {took:.0f}s. "
                     f"Fix it, then rerun with --from {i}")
        times.append((i, name, took))

    print("\nDone. Time per step:")
    for i, name, took in times:
        print(f"  {i:>2}  {name:<26} {took / 60:5.1f} min")
    print(f"  total {(time.time() - total_start) / 60:.1f} min")
    print("Tables in results/tables/, figures in results/figures/")


if __name__ == "__main__":
    main()
