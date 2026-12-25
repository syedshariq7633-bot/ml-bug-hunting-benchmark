"""BROKEN STARTER CODE — Task 05: Non-Deterministic XGBoost + LightGBM Ensemble.

Contains deliberate real-world ML bugs:
1. Unsorted `set` iteration for feature columns (varies with PYTHONHASHSEED).
2. Unseeded `train_test_split(random_state=None)`.
3. Unseeded stochastic subsampling in `XGBClassifier` and `LGBMClassifier` with `n_jobs=-1`
   and missing `deterministic=True` / `force_col_wise=True`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

TARGET_COL = "churn"


def train_churn_ensemble(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    # BUG 1: Unsorted set iteration depends on PYTHONHASHSEED across processes!
    feature_cols = list(set(df.columns) - {TARGET_COL})

    x = df[feature_cols]
    y = df[TARGET_COL].to_numpy()

    # BUG 2: Missing random_state in train_test_split!
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
    )

    # BUG 3: Stochastic subsampling without fixed random_state & multi-thread jitter
    xgb_model = XGBClassifier(
        n_estimators=90,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.75,
        colsample_bytree=0.75,
        eval_metric="logloss",
        n_jobs=-1,
    )
    xgb_model.fit(x_train, y_train)

    # BUG 4: Unseeded bagging/feature sampling & missing deterministic=True in LightGBM
    lgb_model = LGBMClassifier(
        n_estimators=90,
        num_leaves=23,
        learning_rate=0.06,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.75,
        n_jobs=-1,
        verbosity=-1,
    )
    lgb_model.fit(x_train, y_train)

    xgb_probs = xgb_model.predict_proba(x_test)[:, 1]
    lgb_probs = lgb_model.predict_proba(x_test)[:, 1]
    blend_probs = 0.5 * xgb_probs + 0.5 * lgb_probs

    return {
        "feature_cols": feature_cols,
        "test_probs": blend_probs.tolist(),
        "metrics": {
            "roc_auc": float(roc_auc_score(y_test, blend_probs)),
            "log_loss": float(log_loss(y_test, blend_probs)),
        },
    }
