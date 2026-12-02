"""Choose the decision threshold from cross-validated predictions and a cost matrix.

Why: in M2 the thresholds were tuned on the validation split, which has only 94
frauds, and they did not transfer to the test split. Here the threshold is chosen
on out-of-fold (OOF) predictions for the whole training split (284 frauds), which
is a larger and more stable sample.

Cost matrix (cost of a false alarm = 1):
    missed fraud (FN)  -> cost = RATIO
    false alarm  (FP)  -> cost = 1
    correct            -> cost = 0
A missed fraud costs much more than a false alarm (lost money vs a manual review),
so several ratios are tried. MAIN_RATIO is the one used for the final numbers.

The threshold with the lowest total cost on the OOF predictions is chosen, then
checked on the validation split and reported on the test split.

Note for the report: this method was decided AFTER the test results in M2 were
seen (the validation thresholds did not transfer). The test numbers here are a
second look at the test split and are reported as such.

OOF scores are cached in models/oof_scores.joblib (RF takes about 4 minutes).

Usage:
    python scripts/cv_threshold.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data, evaluate, features, models  # noqa: E402

MODELS_DIR = config.ROOT / "models"
OOF_CACHE = MODELS_DIR / "oof_scores.joblib"
SAVED = {"LR": "lr.joblib", "RF (SMOTE)": "rf_smote.joblib"}
RATIOS = [1, 5, 10, 25, 50, 100]
MAIN_RATIO = 25
GRID = np.round(np.arange(0.005, 1.0, 0.005), 3)


def oof_scores(X, y) -> dict:
    """Out-of-fold fraud probabilities on the training split (same folds as the CV)."""
    if OOF_CACHE.exists():
        return joblib.load(OOF_CACHE)
    cols = list(X.columns)
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pipes = {"LR": (models.make_logreg(cols), -1),
             "RF (SMOTE)": (models.make_random_forest(cols, smote=True), 1)}
    out = {}
    for name, (pipe, n_jobs) in pipes.items():
        print(f"OOF predictions: {name}", flush=True)
        out[name] = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(out, OOF_CACHE)
    return out


def total_cost(y, scores, threshold: float, ratio: float) -> float:
    pred = scores >= threshold
    fn = np.sum((y == 1) & ~pred)
    fp = np.sum((y == 0) & pred)
    return float(ratio * fn + fp)


def cost_curve(y, scores, ratio: float) -> np.ndarray:
    return np.array([total_cost(y, scores, t, ratio) for t in GRID])


def plot_cost(y, scores_by_model: dict, ratio: float, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, scores in scores_by_model.items():
        curve = cost_curve(y, scores, ratio)
        best = GRID[np.argmin(curve)]
        line, = ax.plot(GRID, curve, label=f"{label} (lowest cost at {best:.3f})")
        ax.axvline(best, color=line.get_color(), linestyle=":")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel(f"Total cost (missed fraud = {ratio}, false alarm = 1)")
    ax.set_title(f"Cost vs threshold, out-of-fold predictions (ratio {ratio}:1)")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8)
    evaluate._save(fig, name)


def main() -> None:
    train, val, test = data.load_splits()
    X_train, y_train = features.split_xy(train)
    X_val, y_val = features.split_xy(val)
    X_test, y_test = features.split_xy(test)
    y_tr = y_train.to_numpy()

    oof = oof_scores(X_train, y_train)

    # 1. best threshold per model and cost ratio, chosen on OOF predictions only
    choice_rows = []
    chosen = {}
    for name, scores in oof.items():
        for ratio in RATIOS:
            curve = cost_curve(y_tr, scores, ratio)
            t = float(GRID[np.argmin(curve)])
            chosen[(name, ratio)] = t
            m = evaluate.metrics_at_threshold(y_tr, scores, t)
            choice_rows.append({"model": name, "cost_ratio": ratio, "threshold": t,
                                "oof_cost": curve.min(), "oof_precision": round(m["precision"], 4),
                                "oof_recall": round(m["recall"], 4), "oof_fp": m["fp"], "oof_fn": m["fn"]})
        t_f1 = evaluate.best_f1_threshold(y_tr, scores)
        chosen[(name, "best F1")] = t_f1
    choice_table = pd.DataFrame(choice_rows)
    evaluate.save_table(choice_table, "cv_threshold_choices")

    # 2. apply the chosen thresholds to the final models (trained on the full training split)
    val_rows, test_rows = {}, {}
    for name, file in SAVED.items():
        model = joblib.load(MODELS_DIR / file)
        s_val = model.predict_proba(X_val)[:, 1]
        s_test = model.predict_proba(X_test)[:, 1]
        rules = {"default 0.5": 0.5,
                 "OOF best F1": chosen[(name, "best F1")],
                 f"OOF cost {MAIN_RATIO}:1": chosen[(name, MAIN_RATIO)]}
        for rule, t in rules.items():
            val_rows[f"{name} | {rule}"] = evaluate.metrics_at_threshold(y_val, s_val, t)
            test_rows[f"{name} | {rule}"] = evaluate.metrics_at_threshold(y_test, s_test, t)
            for split, ys, ss, rows in (("val", y_val, s_val, val_rows), ("test", y_test, s_test, test_rows)):
                rows[f"{name} | {rule}"][f"cost_{MAIN_RATIO}"] = total_cost(ys.to_numpy(), ss, t, MAIN_RATIO)

    val_table = evaluate.results_table(val_rows)
    test_table = evaluate.results_table(test_rows)
    evaluate.save_table(val_table, "cv_threshold_val")
    evaluate.save_table(test_table, "cv_threshold_test")

    plot_cost(y_tr, oof, MAIN_RATIO, f"cost_curve_ratio_{MAIN_RATIO}")

    print("Thresholds chosen on out-of-fold predictions (training split):")
    print(choice_table.to_string(index=False))
    print("\nValidation split:")
    print(val_table.to_string())
    print("\nTest split (second look, see note in the docstring):")
    print(test_table.to_string())


if __name__ == "__main__":
    main()
