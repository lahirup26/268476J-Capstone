"""Feature importance for the final models.

Random Forest (SMOTE):
- impurity importance   how much each feature reduces Gini impurity inside the
                        trees (fast, but it can favour features with many values)
- permutation importance how much validation PR-AUC drops when one feature is
                        shuffled (slower, but measured on data the model did
                        not train on)
Logistic Regression:
- absolute coefficients, for comparison (V1-V28 pass through unscaled, the
  other columns are RobustScaled, so the sizes are only roughly comparable)

Uses the validation split. The test split is NOT used here.

Usage:
    python scripts/feature_importance.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data, evaluate, features  # noqa: E402

MODELS_DIR = config.ROOT / "models"
TOP_N = 15
N_REPEATS = 5


def plot_bar(values: pd.Series, title: str, xlabel: str, name: str, err: pd.Series | None = None) -> None:
    top = values.head(TOP_N)[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top.index, top.values, xerr=None if err is None else err[top.index].values, color="tab:blue")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    evaluate._save(fig, name)


def main() -> None:
    _, val, _ = data.load_splits()
    X_val, y_val = features.split_xy(val)

    rf = joblib.load(MODELS_DIR / "rf_smote.joblib")
    lr = joblib.load(MODELS_DIR / "lr.joblib")

    # names after the ColumnTransformer (scaled columns first, then passthrough)
    names = rf.named_steps["prep"].get_feature_names_out()
    impurity = pd.Series(rf.named_steps["model"].feature_importances_, index=names)

    print(f"Permutation importance ({N_REPEATS} repeats, validation PR-AUC)...", flush=True)
    perm = permutation_importance(rf, X_val, y_val, scoring="average_precision",
                                  n_repeats=N_REPEATS, random_state=config.RANDOM_STATE, n_jobs=1)
    perm_mean = pd.Series(perm.importances_mean, index=X_val.columns)
    perm_std = pd.Series(perm.importances_std, index=X_val.columns)

    lr_names = lr.named_steps["prep"].get_feature_names_out()
    lr_coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr_names)

    table = pd.DataFrame({
        "rf_impurity": impurity,
        "rf_permutation_mean": perm_mean,
        "rf_permutation_std": perm_std,
        "lr_coef": lr_coef,
    })
    table["lr_abs_coef"] = table["lr_coef"].abs()
    for col in ("rf_impurity", "rf_permutation_mean", "lr_abs_coef"):
        table[f"rank_{col}"] = table[col].rank(ascending=False).astype(int)
    table = table.sort_values("rf_permutation_mean", ascending=False).round(5)
    evaluate.save_table(table, "feature_importance")

    plot_bar(impurity.sort_values(ascending=False), "RF (SMOTE): impurity importance",
             "Mean decrease in impurity", "feature_importance_rf_impurity")
    plot_bar(perm_mean.sort_values(ascending=False), "RF (SMOTE): permutation importance (validation)",
             "Drop in PR-AUC when shuffled", "feature_importance_rf_permutation", err=perm_std)
    plot_bar(table["lr_abs_coef"].sort_values(ascending=False), "Logistic Regression: |coefficient|",
             "Absolute coefficient", "feature_importance_lr_coef")

    engineered = features.TIME_FEATURES + features.ROLLING_FEATURES
    print(table.head(TOP_N).to_string())
    print("\nEngineered features:")
    print(table.loc[engineered, ["rf_permutation_mean", "rank_rf_permutation_mean",
                                 "rank_rf_impurity", "rank_lr_abs_coef"]].to_string())
    print(f"\nShare of RF impurity importance from engineered features: "
          f"{impurity[engineered].sum():.3f}")
    print(f"Features with permutation importance <= 0: {int(np.sum(perm_mean <= 0))} of {len(perm_mean)}")


if __name__ == "__main__":
    main()
