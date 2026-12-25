# Task 08: Unseen Category Crash, Column Drift & Informative-NaN Zero-Fill Bug

- **Stack:** `LightGBM`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium-Hard
- **Bug Class:** Inference Schema Drift (`pd.get_dummies`), Unseen Categories, Reordered Columns & Informative Missingness Destruction

## Problem Statement

An insurance claims severity pipeline (`starter/pipeline.py`) calls `pd.get_dummies()` separately at training and inference time and fills missing numeric scores with `0.0`. In production, incoming batches with unseen regions/vehicle classes, reordered/extra columns, or `NaN` spikes either crash with feature-shape mismatch errors or silently corrupt claim cost predictions.

## Your Objective

Fix `fit_and_build_predictor(train_df, random_state=42)` so that:

1. Preprocessing uses a stateful `ColumnTransformer` + `Pipeline` (`SimpleImputer(strategy="median", add_indicator=True)` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categoricals) fitted strictly on `train_df`.
2. Missingness in `prior_inspection_score` (which is strongly informative / MNAR) is preserved rather than conflated with `0.0`.
3. Inference cleanly handles unseen categorical values, injected `NaN`s, reordered DataFrame columns, and extra metadata columns with zero exceptions and column-order-invariant outputs.
4. Holdout regression quality meets `r2 >= 0.80` and `rmse <= 1400.0`.

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
