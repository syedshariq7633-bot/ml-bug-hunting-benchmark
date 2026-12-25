"""REFERENCE SOLUTION — Task 02: Strictly Causal Lag Features + TimeSeriesSplit CV."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    work["day_of_week"] = work["date"].dt.day_of_week
    work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
    work["day_of_year"] = work["date"].dt.day_of_year
    work["month"] = work["date"].dt.month
    work["time_idx"] = np.arange(len(work), dtype=float)

    # Strictly causal shifted lags & rolling statistics (only information available up to t-1)
    shifted = work["demand"].shift(1)
    work["lag_1"] = shifted
    work["lag_7"] = work["demand"].shift(7)
    work["rolling_7d_mean"] = shifted.rolling(window=7, min_periods=1).mean()
    work["rolling_14d_mean"] = shifted.rolling(window=14, min_periods=1).mean()
    work["rolling_7d_std"] = shifted.rolling(window=7, min_periods=2).std()

    work = work.dropna().reset_index(drop=True)
    feature_cols = [
        "temp_c",
        "promo_active",
        "day_of_week",
        "is_weekend",
        "day_of_year",
        "month",
        "time_idx",
        "lag_1",
        "lag_7",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "rolling_7d_std",
    ]
    return work, feature_cols


def run_forecast_cv(df: pd.DataFrame, n_splits: int = 5) -> dict[str, Any]:
    feat_df, feature_cols = build_features(df)

    split_point = len(feat_df) - 150
    train_pool = feat_df.iloc[:split_point].reset_index(drop=True)
    holdout_df = feat_df.iloc[split_point:].reset_index(drop=True)

    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds: list[tuple[list[int], list[int]]] = []
    fold_maes: list[float] = []

    for tr_idx, val_idx in splitter.split(train_pool):
        folds.append((tr_idx.tolist(), val_idx.tolist()))
        model = LGBMRegressor(
            n_estimators=160,
            learning_rate=0.05,
            num_leaves=31,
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
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=31,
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
