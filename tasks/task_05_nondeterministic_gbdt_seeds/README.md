# Task 05: Non-Deterministic Seeds & Hash-Order Drift in XGBoost + LightGBM Ensemble

- **Stack:** `XGBoost`, `LightGBM`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium
- **Bug Class:** Non-Reproducible Training (Unpinned Seeds, Subsampling RNG, Multi-Thread Jitter, `PYTHONHASHSEED` Column Ordering)

## Problem Statement

A SaaS churn modeling ensemble (`starter/pipeline.py`) blends `XGBClassifier` and `LGBMClassifier` with row/column subsampling. Every CI run produces different validation metrics and different customer churn probabilities, breaking regression tests and regulatory auditability.

## Your Objective

Fix `train_churn_ensemble(df, seed=42)` so that:

1. Data splitting, XGBoost subsampling, LightGBM bagging/feature sampling, and thread execution are fully deterministic (`deterministic=True`, `force_col_wise=True`, pinned seeds, deterministic threading).
2. Feature column ordering is canonically sorted (immune to `PYTHONHASHSEED` randomization across subprocesses).
3. Repeated runs — including across separate Python subprocesses with different `PYTHONHASHSEED` values — yield **bit-for-bit identical** predictions and metrics (`roc_auc >= 0.80`).

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
