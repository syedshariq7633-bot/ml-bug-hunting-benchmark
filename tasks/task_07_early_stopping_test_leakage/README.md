# Task 07: Early Stopping & Hyperparameter Selection Directly on the Final Test Set

- **Stack:** `XGBoost`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium-Hard
- **Bug Class:** Holdout Test-Set Contamination via Early Stopping & Model Selection

## Problem Statement

An ad-conversion probability pipeline (`starter/pipeline.py`) passes `(X_test, y_test)` directly into XGBoost `early_stopping_rounds` and picks the best `(max_depth, learning_rate)` configuration by minimizing `log_loss` on `y_test`. Because test labels steer both tree count and hyperparameters, reported calibration and log-loss are optimistically biased.

## Your Objective

Fix `train_and_tune(dev_df, test_df, random_state=42)` so that:

1. `dev_df` is partitioned into an internal stratified `train / val` split; ONLY `(X_val, y_val)` is used for early stopping and hyperparameter selection.
2. `test_df["converted"]` is **never** accessed during fitting, early stopping, or hyperparameter selection.
3. Perturbing `test_df["converted"]` leaves `best_params`, `best_iteration`, and `test_probs` **100% bit-for-bit identical**.
4. Final holdout evaluation meets `test_log_loss <= 0.45`, `test_brier_score <= 0.14`, and `test_roc_auc >= 0.82`.

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
