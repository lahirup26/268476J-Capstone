"""Error analysis: which frauds does the model miss, and why?

Main analysis on the out-of-fold (OOF) predictions of the training split
(284 frauds, from scripts/cv_threshold.py), so the test split is not needed
to find patterns. The same comparison is then shown for the test split at the
final threshold, as a check.

Compares:
- caught frauds vs missed frauds (false negatives)
- false alarms (false positives) vs normal transactions
on Amount, hour and the features most related to fraud (V14, V17, V12, V10).

Threshold: RF (SMOTE) at the cost 25:1 threshold chosen in cv_threshold.py.

Usage:
    python scripts/cv_threshold.py      (first, creates models/oof_scores.joblib)
    python scripts/error_analysis.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data, evaluate, features  # noqa: E402

MODELS_DIR = config.ROOT / "models"
MODEL = "RF (SMOTE)"
COLUMNS = ["Amount", "hour", "V14", "V17", "V12", "V10", "V4", "tx_count_600s", "amount_ratio_3600s"]
NIGHT = range(1, 7)  # hours 1-6, where the EDA showed a higher fraud rate


def final_threshold() -> float:
    table = pd.read_csv(config.TABLES / "cv_threshold_val.csv", index_col=0)
    row = [i for i in table.index if i.startswith(MODEL) and "cost" in i][0]
    return float(table.loc[row, "threshold"])


def label_groups(df: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.Series:
    pred = scores >= threshold
    fraud = df[config.TARGET].to_numpy() == 1
    return pd.Series(np.select(
        [fraud & pred, fraud & ~pred, ~fraud & pred],
        ["caught fraud", "missed fraud", "false alarm"],
        default="normal"), index=df.index)


def summary(df: pd.DataFrame, groups: pd.Series, scores: np.ndarray) -> pd.DataFrame:
    d = df[COLUMNS].copy()
    d["score"] = scores
    d["night"] = df["hour"].isin(NIGHT)
    d["amount_under_10"] = df["Amount"] < 10
    d["group"] = groups
    agg = {c: "median" for c in COLUMNS + ["score"]}
    agg.update({"night": "mean", "amount_under_10": "mean"})
    out = d.groupby("group").agg(agg)
    out.insert(0, "count", d.groupby("group").size())
    out = out.rename(columns={c: f"median_{c}" for c in COLUMNS + ["score"]})
    out = out.rename(columns={"night": "share_night", "amount_under_10": "share_amount_under_10"})
    order = ["caught fraud", "missed fraud", "false alarm", "normal"]
    return out.reindex([g for g in order if g in out.index]).round(3)


def plot_scatter(df: pd.DataFrame, groups: pd.Series, title: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    normal = df[groups == "normal"].sample(n=3000, random_state=config.RANDOM_STATE)
    ax.scatter(normal["V14"], normal["V17"], s=4, color="lightgrey", label="normal (sample)")
    styles = {"false alarm": ("tab:orange", "x"), "caught fraud": ("tab:blue", "o"),
              "missed fraud": ("tab:red", "^")}
    for g, (color, marker) in styles.items():
        part = df[groups == g]
        ax.scatter(part["V14"], part["V17"], s=22, color=color, marker=marker,
                   label=f"{g} ({len(part)})", alpha=0.8)
    ax.set_xlabel("V14")
    ax.set_ylabel("V17")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower left")
    evaluate._save(fig, name)


def plot_amount(df: pd.DataFrame, groups: pd.Series, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bins = np.logspace(-1, 4, 30)
    for g, color in (("caught fraud", "tab:blue"), ("missed fraud", "tab:red")):
        ax.hist(df.loc[groups == g, "Amount"].clip(lower=0.1), bins=bins, alpha=0.6,
                color=color, label=g)
    ax.set_xscale("log")
    ax.set_xlabel("Amount (log scale)")
    ax.set_ylabel("Number of frauds")
    ax.set_title("Amount of caught vs missed frauds (OOF, training split)")
    ax.legend()
    evaluate._save(fig, name)


def main() -> None:
    train, _, test = data.load_splits()
    t = final_threshold()
    print(f"{MODEL} threshold (cost 25:1): {t}")

    # 1. OOF on the training split
    oof = joblib.load(MODELS_DIR / "oof_scores.joblib")
    g_train = label_groups(train, oof[MODEL], t)
    s_train = summary(train, g_train, oof[MODEL])
    evaluate.save_table(s_train, "error_analysis_oof")
    plot_scatter(train, g_train, f"{MODEL} errors, OOF on training split (threshold {t})",
                 "error_analysis_v14_v17")
    plot_amount(train, g_train, "error_analysis_amount")

    # missed by both models (OOF, each at its own cost 25:1 threshold)
    val_table = pd.read_csv(config.TABLES / "cv_threshold_val.csv", index_col=0)
    t_lr = float(val_table.loc[[i for i in val_table.index if i.startswith("LR") and "cost" in i][0],
                               "threshold"])
    g_lr = label_groups(train, oof["LR"], t_lr)
    missed_rf = g_train == "missed fraud"
    missed_lr = g_lr == "missed fraud"
    overlap = pd.DataFrame({"count": {
        "missed by both": int((missed_rf & missed_lr).sum()),
        "missed by RF only": int((missed_rf & ~missed_lr).sum()),
        "missed by LR only": int((~missed_rf & missed_lr).sum()),
        "caught by both": int(((g_train == "caught fraud") & (g_lr == "caught fraud")).sum()),
    }})
    evaluate.save_table(overlap, "error_analysis_overlap")

    # 2. same summary on the test split, final model, as a check
    X_test, _ = features.split_xy(test)
    rf = joblib.load(MODELS_DIR / "rf_smote.joblib")
    s_test_scores = rf.predict_proba(X_test)[:, 1]
    g_test = label_groups(test, s_test_scores, t)
    s_test = summary(test, g_test, s_test_scores)
    evaluate.save_table(s_test, "error_analysis_test")

    pd.set_option("display.width", 200)
    print("\nOOF, training split:")
    print(s_train.to_string())
    print("\nOverlap of missed frauds (OOF):")
    print(overlap.to_string())
    print("\nTest split (check):")
    print(s_test.to_string())


if __name__ == "__main__":
    main()
