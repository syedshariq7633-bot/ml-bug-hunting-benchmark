# Task 02: Random KFold & Look-Ahead Rolling Leakage on Time-Series Forecasting

- **Stack:** `LightGBM`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium-Hard
- **Bug Class:** Temporal Cross-Validation Leakage (`KFold` vs `TimeSeriesSplit`) + Non-Causal Rolling Feature Leakage

## Problem Statement

A retail demand forecasting pipeline (`starter/pipeline.py`) reports near-perfect cross-validation scores, yet live next-day forecasts miss demand spikes by huge margins.

## Your Objective

Fix `run_forecast_cv(df, n_splits=5)` so that:

1. Data is ordered chronologically by `date` before feature generation and splitting.
2. Every lag and rolling statistic is **strictly causal** (computed using past target values up to $t-1$ only — never centered or including $y_t$).
3. Cross-validation uses chronological expanding-window splits (`TimeSeriesSplit`) so `max(train_dates) < min(val_dates)` for every fold.
4. True future holdout performance meets `holdout_r2 >= 0.72` and `holdout_mae <= 18.0`.

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
