"""BROKEN STARTER CODE — Task 02: Random KFold & Look-Ahead Rolling Leakage on Time Series.

Contains deliberate real-world ML bugs:
1. Computes a centered 7-day rolling mean on `demand` (`center=True`), leaking y_t and future y_{t+1..t+3}.
2. Uses random shuffled `KFold` instead of `TimeSeriesSplit`, letting future observations train past folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["day_of_week"] = work["date"].dt.day_of_week
    work["month"] = work["date"].dt.month

    # BUG 1: Centered rolling window leaks BOTH current target y_t AND future values y_{t+1..t+3}!
    work["rolling_7d_demand"] = work["demand"].rolling(window=7, min_periods=1, center=True).mean()
    work["rolling_14d_demand"] = work["demand"].rolling(window=14, min_periods=1).mean()

    feature_cols = [
        "temp_c",
        "promo_active",
        "day_of_week",
        "month",
        "rolling_7d_demand",
        "rolling_14d_demand",
    ]
    return work, feature_cols


def run_forecast_cv(df: pd.DataFrame, n_splits: int = 5) -> dict[str, Any]:
    feat_df, feature_cols = build_features(df)

    # Hold out final 150 days for true chronological test evaluation
    split_point = len(feat_df) - 150
    train_pool = feat_df.iloc[:split_point].reset_index(drop=True)
    holdout_df = feat_df.iloc[split_point:].reset_index(drop=True)

    # BUG 2: Shuffled KFold mixes future dates into training folds for past validation dates!
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds: list[tuple[list[int], list[int]]] = []
    fold_maes: list[float] = []

    for tr_idx, val_idx in splitter.split(train_pool):
        folds.append((tr_idx.tolist(), val_idx.tolist()))
        model = LGBMRegressor(
            n_estimators=120,
            learning_rate=0.06,
            random_state=42,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(train_pool.iloc[tr_idx][feature_cols], train_pool.iloc[tr_idx]["demand"])
        preds = model.predict(train_pool.iloc[val_idx][feature_cols])
        fold_maes.append(float(mean_absolute_error(train_pool.iloc[val_idx]["demand"], preds)))

    final_model = LGBMRegressor(
        n_estimators=120,
        learning_rate=0.06,
        random_state=42,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
    )
    final_model.fit(train_pool[feature_cols], train_pool["demand"])
    holdout_preds = final_model.predict(holdout_df[feature_cols])

    return {
        "features_df": feat_df,
        "train_pool_dates": train_pool["date"].tolist(),
        "folds": folds,
        "feature_cols": feature_cols,
        "cv_mae": float(np.mean(fold_maes)),
        "holdout_mae": float(mean_absolute_error(holdout_df["demand"], holdout_preds)),
        "holdout_r2": float(r2_score(holdout_df["demand"], holdout_preds)),
    }
