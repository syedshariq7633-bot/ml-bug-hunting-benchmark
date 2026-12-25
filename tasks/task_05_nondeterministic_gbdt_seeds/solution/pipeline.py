"""REFERENCE SOLUTION — Task 05: Bit-for-Bit Reproducible XGBoost + LightGBM Ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

TARGET_COL = "churn"


def train_churn_ensemble(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    # Canonical sorted feature list is completely independent of PYTHONHASHSEED
    feature_cols = sorted(col for col in df.columns if col != TARGET_COL)

    x = df[feature_cols].copy()
    y = df[TARGET_COL].to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
        random_state=seed,
    )

    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.75,
        colsample_bytree=0.75,
        tree_method="hist",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    xgb_model.fit(x_train, y_train)

    lgb_model = LGBMClassifier(
        n_estimators=100,
        num_leaves=23,
        learning_rate=0.06,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.75,
        random_state=seed,
        data_random_seed=seed,
        feature_fraction_seed=seed,
        bagging_seed=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
    )
    lgb_model.fit(x_train, y_train)

    xgb_probs = xgb_model.predict_proba(x_test)[:, 1]
    lgb_probs = lgb_model.predict_proba(x_test)[:, 1]
    blend_probs = (0.5 * xgb_probs + 0.5 * lgb_probs).astype(np.float64)

    return {
        "feature_cols": feature_cols,
        "test_probs": blend_probs.tolist(),
        "metrics": {
            "roc_auc": float(roc_auc_score(y_test, blend_probs)),
            "log_loss": float(log_loss(y_test, blend_probs)),
        },
    }
