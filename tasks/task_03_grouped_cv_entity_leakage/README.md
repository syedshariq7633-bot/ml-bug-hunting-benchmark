# Task 03: Random StratifiedKFold Entity Leakage on Grouped Clinical Records

- **Stack:** `XGBoost`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium-Hard
- **Bug Class:** Group / Entity Leakage Across CV & Holdout Splits (`StratifiedKFold` vs `StratifiedGroupKFold`)

## Problem Statement

A hospital readmission risk pipeline (`starter/pipeline.py`) trains an `XGBClassifier` on multi-visit patient records where each `patient_id` appears across 5–7 clinical visits. Offline cross-validation reports `ROC-AUC > 0.96`, yet generalization to newly admitted patients drops below `0.70`.

## Your Objective

Fix `run_grouped_cv(df, n_splits=5, random_state=42)` so that:

1. Holdout split and every cross-validation fold are **strictly disjoint by `patient_id`** (zero patients shared between train and validation/holdout).
2. Cross-validation uses `StratifiedGroupKFold(n_splits=n_splits)`.
3. No target-derived per-patient leakage features are computed across visits.
4. Generalization on unseen holdout patients achieves `holdout_roc_auc >= 0.75` with honest CV-to-holdout alignment (`abs(cv_roc_auc - holdout_roc_auc) <= 0.10`).

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
