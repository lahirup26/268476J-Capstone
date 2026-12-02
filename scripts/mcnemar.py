"""McNemar's test: is Random Forest (SMOTE) really better than Logistic Regression?

Both models predict the same test transactions. McNemar's test only looks at
the transactions where the two models disagree:
- b = LR correct, RF wrong
- c = LR wrong,   RF correct
If the models were equally good, b and c should be about the same.

The thresholds are the ones already fixed on the validation split
(results/tables/thresholds_val.csv), so nothing is tuned on test here.
The exact (binomial) version is used because the number of disagreements is small.

Usage:
    python scripts/mcnemar.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data, evaluate, features  # noqa: E402

MODELS_DIR = config.ROOT / "models"


def val_threshold(model: str, rule: str) -> float:
    table = pd.read_csv(config.TABLES / "thresholds_val.csv", index_col=0)
    return float(table.loc[f"{model} | {rule}", "threshold"])


def compare(y, pred_a, pred_b, name_a: str, name_b: str, subset: str) -> dict:
    ok_a = pred_a == y
    ok_b = pred_b == y
    both = int(np.sum(ok_a & ok_b))
    only_a = int(np.sum(ok_a & ~ok_b))
    only_b = int(np.sum(~ok_a & ok_b))
    neither = int(np.sum(~ok_a & ~ok_b))
    result = mcnemar([[both, only_a], [only_b, neither]], exact=True)
    return {
        "subset": subset,
        "model_a": name_a,
        "model_b": name_b,
        "both_correct": both,
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_wrong": neither,
        "p_value": float(result.pvalue),
        "significant_5pct": bool(result.pvalue < 0.05),
    }


def main() -> None:
    _, _, test = data.load_splits()
    X_test, y_test = features.split_xy(test)
    y = y_test.to_numpy()

    lr = joblib.load(MODELS_DIR / "lr.joblib").predict_proba(X_test)[:, 1]
    rf = joblib.load(MODELS_DIR / "rf_smote.joblib").predict_proba(X_test)[:, 1]

    setups = {
        "LR (0.5)": (lr >= 0.5).astype(int),
        "LR (best F1)": (lr >= val_threshold("LR", "best F1")).astype(int),
        "RF (SMOTE) (0.5)": (rf >= 0.5).astype(int),
    }
    pairs = [("LR (0.5)", "RF (SMOTE) (0.5)"), ("LR (best F1)", "RF (SMOTE) (0.5)")]

    rows = []
    fraud = y == 1
    for a, b in pairs:
        rows.append(compare(y, setups[a], setups[b], a, b, "all test rows"))
        rows.append(compare(y[fraud], setups[a][fraud], setups[b][fraud], a, b, "fraud only"))

    table = pd.DataFrame(rows)
    table["p_value"] = table["p_value"].map(lambda p: float(f"{p:.3g}"))
    evaluate.save_table(table, "mcnemar_test")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
