# Task 01: Target & Preprocessing Data Leakage Before Train/Test Split

- **Stack:** `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium
- **Bug Class:** Target Encoding Leakage + Preprocessing Distribution Leakage

## Problem Statement

A credit risk team built `starter/pipeline.py` to predict consumer loan defaults (`default` ∈ `{0, 1}`). Their offline ROC-AUC looked suspiciously high, and when deployed to production, probability calibration drifted sharply.

## Your Objective

Inspect `starter/pipeline.py`, identify all sources of train/test data leakage, and fix `train_and_evaluate(df, random_state=42)` so that:

1. Data is split into stratified `train` and `test` sets **before** any statistics, imputers, scalers, or target/categorical encoders are fitted.
2. All preprocessing and modeling steps are encapsulated inside a `sklearn.pipeline.Pipeline` fitted strictly on the training split.
3. Perturbing test-split features or test-split labels has **zero effect** on the fitted pipeline parameters or predictions on unseen probe inputs.
4. Holdout performance meets `roc_auc >= 0.78` and `log_loss <= 0.55`.

## Running the Grader

```bash
# Grade starter (expected: FAIL)
pytest -v

# Grade reference solution (expected: PASS)
BENCH_TARGET=solution pytest -v
```
