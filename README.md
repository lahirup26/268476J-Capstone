# Credit Card Fraud Detection under Extreme Class Imbalance

CS5998 Capstone Project - Perera A A L N - (268476J)

## Overview

Only 0.172% of the transactions in the dataset are fraud, so a model that always predicts
"not fraud" gets about 99.8% accuracy and catches nothing. This project builds a reproducible
pipeline that treats fraud detection as both a classification and an outlier-detection
problem, and judges models by precision, recall, F1 and PR-AUC instead of accuracy.

- **Baseline:** Logistic Regression
- **Improved:** Random Forest with class weights, SMOTE and decision-threshold tuning
- **Comparison:** Isolation Forest (unsupervised outlier detection)

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(ULB Machine Learning Group, Kaggle): 284,807 transactions, 492 fraud. The raw data is not
stored in this repository.

To get the data, either log in to Kaggle once with `kaggle auth login`, or download
`creditcard.csv` by hand into `data/raw/`. Then run:

```
python scripts/download_data.py
```

The script downloads the file if it is missing and checks its rows, columns and fraud count.

## System architecture

![System architecture](docs/architecture.png)

Regenerate with `python scripts/make_architecture_diagram.py`.

## How to run

Tested on Windows 11, Python 3.14.2, Intel Core Ultra 5 125H, 32 GB RAM, CPU only (no GPU).
All random seeds are fixed to 42 in `src/config.py`.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

To run everything in one go (about 40 minutes, see the timing table below):

```
python scripts/run_all.py            # all steps
python scripts/run_all.py --quick    # skip the ablation study
python scripts/run_all.py --from 8   # start at step 8 if the models are already trained
```

Or run the steps one at a time, in this order:

| Step | Command | What it does | Time* |
|---|---|---|---|
| 1 | `python scripts/download_data.py` | download and validate the dataset | < 1 min |
| 2 | `python scripts/prepare_data.py` | remove duplicates, add features, stratified 60/20/20 split | < 1 min |
| 3 | `notebooks/01_eda.ipynb` | exploratory data analysis (training split only) | < 1 min |
| 4 | `python scripts/train_baseline.py` | Logistic Regression, with and without class weights | < 1 min |
| 5 | `python scripts/train_random_forest.py` | Random Forest: no balancing, class weights, SMOTE | ~11 min |
| 6 | `python scripts/train_isolation_forest.py` | Isolation Forest (unsupervised) | < 1 min |
| 7 | `python scripts/tune_threshold.py` | choose thresholds on validation, final test evaluation | < 1 min |
| 8 | `python scripts/mcnemar.py` | McNemar's test, LR vs RF on the test split | < 1 min |
| 9 | `python scripts/ablation.py` | feature sets, SMOTE ratio, Isolation Forest inputs | ~25 min |
| 10 | `python scripts/cv_threshold.py` | thresholds from CV predictions and a cost matrix | ~4 min |
| 11 | `python scripts/feature_importance.py` | impurity, permutation importance, LR coefficients | ~1 min |
| 12 | `python scripts/error_analysis.py` | which frauds are missed and why | < 1 min |
| 13 | `python scripts/score.py --sample fraud --n 5` | scoring demo | seconds |

\*on the hardware above. Tables are saved to `results/tables/`, figures to `results/figures/`.
Step 10 caches its CV predictions in `models/oof_scores.joblib`; step 12 uses that file.
Delete it (or use `run_all.py --fresh`) to recompute.

## Method summary

- **Cleaning:** 1,081 exact duplicate rows removed before splitting (19 of them fraud).
- **Features:** hour of day (with sin/cos encoding) and rolling transaction counts and
  mean amounts over the previous 1 min / 10 min / 1 h. Rolling windows use past rows only.
- **Split:** stratified 60/20/20 train/validation/test (284 / 94 / 95 fraud).
- **Scaling:** RobustScaler on Time, Amount and engineered features, inside the model pipeline.
- **Imbalance:** class weights or SMOTE (fraud up to 10% of the normal class). SMOTE is a
  pipeline step, so it only sees training folds.
- **Evaluation:** 5-fold stratified CV on the training split, PR-AUC, precision, recall, F1.
  Thresholds are chosen on validation; the test split is used once for the final numbers.

## Results

### Final test results (thresholds fixed on validation)

Test split (95 fraud, 56,746 transactions):

| Model | PR-AUC | Precision | Recall | F1 | Fraud caught | False alarms |
|---|---|---|---|---|---|---|
| Logistic Regression (0.5) | 0.695 | 0.833 | 0.579 | 0.683 | 55 / 95 | 11 |
| Logistic Regression (best-F1 threshold) | 0.695 | 0.842 | 0.726 | 0.780 | 69 / 95 | 13 |
| **Random Forest + SMOTE (0.5)** | **0.826** | 0.947 | **0.758** | **0.842** | 72 / 95 | 4 |
| Isolation Forest (no labels) | 0.102 | 0.191 | 0.179 | 0.185 | 17 / 95 | 72 |

Random guessing gives PR-AUC 0.0017. Full tables are in `results/tables/`.

![PR curves on the test split](results/figures/final_test_pr_curves.png)

### Is RF really better than LR? (McNemar's test)

Exact McNemar test on the test split (`mcnemar_test.csv`):

| Comparison | All rows p | Fraud only p |
|---|---|---|
| LR (0.5) vs RF + SMOTE (0.5) | 8.1e-07 | 1.5e-05 |
| LR (best F1) vs RF + SMOTE (0.5) | 0.0018 | 0.25 (3 vs 0) |

RF is significantly better than LR at the default threshold. Once LR's threshold is tuned the
gap on fraud cases shrinks to 3 transactions, which is not significant; most of RF's advantage
there comes from fewer false alarms.

### Ablation (5-fold CV PR-AUC on the training split)

| Feature set | LR | RF + SMOTE |
|---|---|---|
| base (V1-V28, Time, Amount) | 0.732 | 0.840 |
| + hour features | 0.734 | 0.842 |
| + rolling features | 0.731 | 0.834 |
| all (used in the models) | 0.735 | 0.843 |

The engineered features change PR-AUC by less than 0.01, well inside the fold standard
deviation (about 0.06). The SMOTE ratio barely matters (0.836-0.843 for 0.05-0.5).
Isolation Forest does best on V1-V28 only (0.183 validation PR-AUC) and its result moves
with column order, so it is unstable.

### Thresholds from CV predictions and a cost matrix

Thresholds are chosen on out-of-fold predictions for the 284 training frauds, assuming a
missed fraud costs 25 times a false alarm (`cv_threshold_*.csv`, `cost_curve_ratio_25.png`).
These were decided after the M2 test results, so the test numbers below are a second look at
the test split, not a clean first evaluation.

| Model, threshold | Precision | Recall | Fraud caught | False alarms | Cost (25:1) |
|---|---|---|---|---|---|
| RF + SMOTE, 0.5 | 0.947 | 0.758 | 72 / 95 | 4 | 579 |
| RF + SMOTE, 0.30 (cost) | 0.792 | **0.800** | 76 / 95 | 20 | **495** |
| LR, 0.015 (cost) | 0.497 | 0.789 | 75 / 95 | 76 | 576 |

With the cost-based threshold RF reaches the 0.80 recall target.

### Feature importance

Permutation importance on validation puts V14 far ahead (PR-AUC drops 0.067 without it),
then V3, V4, V10, V12. V17 is 2nd by impurity but only 12th by permutation, probably because
it carries much the same signal as V14. The engineered features are 3.9% of RF impurity
importance and the best of them (hour) is 17th by permutation, which matches the ablation.
LR coefficients rank `hour_cos` and `amount_mean_3600s` near the top, but that comes from
feature scaling, not real importance.

### Error analysis

At the 0.30 threshold RF misses 44 of the 284 training frauds (out-of-fold). The missed ones
look like normal transactions: median V14 is -0.99 (caught: -7.3) and median V17 0.69
(caught: -6.7). 40 of the 44 are also missed by LR, so the problem is the data, not one
model. On test 19 frauds are missed, with a median amount of only 1.79.

![Missed vs caught fraud on V14 and V17](results/figures/error_analysis_v14_v17.png)

### Hypotheses

- **H1** (RF + SMOTE beats LR): supported, significant at the default threshold.
- **H2** (imbalance handling improves fraud detection): partly. Class weights and SMOTE move
  the threshold but do not improve PR-AUC much; threshold choice matters more.
- **H3** (Isolation Forest finds fraud without labels): weakly. It finds some, but is far
  behind the supervised models.

## Limitations

- Only 95 test frauds, so one transaction moves recall by about 1 percentage point.
- V1-V28 are anonymised PCA components, so the features cannot be explained in business terms.
- The data covers two days from 2013; no check of drift over time.
- The 25:1 cost ratio is an assumption, not a real bank figure.

## Repository structure

```
data/            raw and processed data (not tracked by git)
docs/            architecture diagram
notebooks/       exploratory analysis
src/             pipeline code (config, data, features, models, evaluation)
scripts/         command-line entry points (run in the order above)
results/         generated tables and figures
models/          trained models (not tracked, created by the training scripts)
report/          milestone reports
```
