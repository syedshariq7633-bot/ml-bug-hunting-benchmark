# Task 06: Minority Oversampling (SMOTE) Applied Before Cross-Validation Split

- **Stack:** `XGBoost`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Hard
- **Bug Class:** Synthetic Oversampling Leakage Across CV Folds

## Problem Statement

A predictive-maintenance pipeline (`starter/pipeline.py`) oversamples minority failure events (`~5%` positive rate) using nearest-neighbor synthetic interpolation **before** running `StratifiedKFold`. Because synthetic twins land in both training and validation folds, CV reports `F1 > 0.92`, while untouched real holdout performance is drastically lower.

## Your Objective

Fix `evaluate_with_oversampling(df, n_splits=5, random_state=42)` so that:

1. Synthetic minority oversampling occurs **strictly inside each CV training fold** (`tr_idx`) — never across validation or holdout rows.
2. Every validation fold contains **only real, untouched rows** (`synthetic_val_rows == 0`).
3. Cross-validation F1 accurately reflects untouched holdout F1 (`abs(cv_f1 - holdout_f1) <= 0.12`) while achieving `holdout_pr_auc >= 0.70` and `holdout_f1 >= 0.58`.

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
