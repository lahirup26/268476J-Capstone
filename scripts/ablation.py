"""Ablation study: which parts of the pipeline really help?

1. Feature sets (LR and RF with SMOTE):
   - base        V1-V28, Time, Amount (the original columns)
   - + hour      base + hour, hour_sin, hour_cos
   - + rolling   base + the 7 rolling features
   - all         base + hour + rolling (the setup used so far)
2. SMOTE ratio for RF (all features): 0.05, 0.1 (used so far), 0.25, 0.5
3. Isolation Forest feature sets: all, V1-V28 + Amount, V1-V28 only

The imbalance methods (none / class weights / SMOTE) are already compared in
results/tables/baseline_cv.csv and random_forest_cv.csv, so they are not rerun.

Parts 1 and 2 use 5-fold stratified CV on the training split only.
Isolation Forest is fitted on the training split without labels and scored on
the validation split. The test split is NOT used here.

Runs for about 30 minutes on a laptop CPU (most of it is Random Forest).

Usage:
    python scripts/ablation.py
"""

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data, evaluate, features, models  # noqa: E402

BASE = features.PCA_FEATURES + features.SCALED_BASE
FEATURE_SETS = {
    "base": BASE,
    "+ hour": BASE + features.TIME_FEATURES,
    "+ rolling": BASE + features.ROLLING_FEATURES,
    "all": BASE + features.TIME_FEATURES + features.ROLLING_FEATURES,
}
SMOTE_RATIOS = [0.05, 0.1, 0.25, 0.5]
IF_FEATURE_SETS = {
    "all": FEATURE_SETS["all"],
    "V1-V28 + Amount": features.PCA_FEATURES + ["Amount"],
    "V1-V28 only": features.PCA_FEATURES,
}


def run_cv(name: str, pipe, X, y, n_jobs: int) -> dict:
    start = time.time()
    result = models.cross_validate_model(pipe, X, y, n_jobs=n_jobs)
    print(f"{name:<32} PR-AUC {result['cv_pr_auc_mean']:.4f} +/- {result['cv_pr_auc_std']:.4f} "
          f"| recall {result['cv_recall_mean']:.4f} | {time.time() - start:.0f}s", flush=True)
    return result


def main() -> None:
    train, val, _ = data.load_splits()
    X_train, y_train = features.split_xy(train)
    X_val, y_val = features.split_xy(val)

    print("== 1. Feature sets ==", flush=True)
    feature_rows = {}
    for set_name, cols in FEATURE_SETS.items():
        X = X_train[cols]
        feature_rows[f"LR | {set_name}"] = run_cv(
            f"LR | {set_name}", models.make_logreg(cols), X, y_train, n_jobs=-1)
        # the forest already uses all CPU cores, so the folds run one by one
        feature_rows[f"RF (SMOTE) | {set_name}"] = run_cv(
            f"RF (SMOTE) | {set_name}", models.make_random_forest(cols, smote=True), X, y_train, n_jobs=1)
    feature_table = pd.DataFrame(feature_rows).T.round(4)
    evaluate.save_table(feature_table, "ablation_features")

    print("\n== 2. SMOTE ratio (RF, all features) ==", flush=True)
    cols = FEATURE_SETS["all"]
    ratio_rows = {}
    for ratio in SMOTE_RATIOS:
        if ratio == models.SMOTE_RATIO:
            ratio_rows[f"SMOTE {ratio}"] = feature_rows["RF (SMOTE) | all"]  # same setup, already run
            continue
        pipe = models.make_random_forest(cols, smote=True, smote_ratio=ratio)
        ratio_rows[f"SMOTE {ratio}"] = run_cv(f"SMOTE {ratio}", pipe, X_train[cols], y_train, n_jobs=1)
    ratio_table = pd.DataFrame(ratio_rows).T.round(4)
    evaluate.save_table(ratio_table, "ablation_smote_ratio")

    print("\n== 3. Isolation Forest feature sets (validation) ==", flush=True)
    if_rows = {}
    for set_name, cols in IF_FEATURE_SETS.items():
        iso = models.make_isolation_forest(cols).fit(X_train[cols])  # no labels
        scores = models.anomaly_scores(iso, X_val[cols])
        if_rows[set_name] = {"n_features": len(cols),
                             "val_pr_auc": round(float(average_precision_score(y_val, scores)), 4)}
        print(f"{set_name:<20} val PR-AUC {if_rows[set_name]['val_pr_auc']:.4f}", flush=True)
    if_table = pd.DataFrame(if_rows).T.astype({"n_features": int})
    evaluate.save_table(if_table, "ablation_isolation_forest")

    print("\nFeature sets (5-fold CV, training split):")
    print(feature_table.to_string())
    print("\nSMOTE ratio (5-fold CV, training split):")
    print(ratio_table.to_string())
    print("\nIsolation Forest (validation split):")
    print(if_table.to_string())


if __name__ == "__main__":
    main()
