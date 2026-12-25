"""BROKEN STARTER CODE — Task 07: Early Stopping & Hyperparameter Selection on Final Test Set.

Contains deliberate real-world ML bugs:
1. Passes `(X_test, y_test)` directly into `eval_set` for XGBoost early stopping.
2. Selects the winning hyperparameter configuration by minimizing `log_loss` on `y_test`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

FEATURE_COLS = [
    "bid_price",
    "historical_ctr",
    "page_relevance",
    "user_session_depth",
    "ad_position",
    "is_mobile",
    "time_since_last_click_min",
]
TARGET_COL = "converted"


def train_and_tune(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    x_dev = dev_df[FEATURE_COLS]
    y_dev = dev_df[TARGET_COL].to_numpy()
    x_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL].to_numpy()

    grid = [
        {"max_depth": 3, "learning_rate": 0.05},
        {"max_depth": 5, "learning_rate": 0.08},
        {"max_depth": 7, "learning_rate": 0.12},
    ]

    best_loss = float("inf")
    best_model: XGBClassifier | None = None
    best_params: dict[str, Any] = {}

    for params in grid:
        model = XGBClassifier(
            n_estimators=250,
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            early_stopping_rounds=15,
            random_state=random_state,
            n_jobs=1,
        )
        # BUG 1: Early stopping uses final test set (x_test, y_test)!
        model.fit(x_dev, y_dev, eval_set=[(x_test, y_test)], verbose=False)

        # BUG 2: Hyperparameter selection evaluates directly on y_test!
        probs = model.predict_proba(x_test)[:, 1]
        loss = float(log_loss(y_test, probs))
        if loss < best_loss:
            best_loss = loss
            best_model = model
            best_params = params

    assert best_model is not None
    final_probs = best_model.predict_proba(x_test)[:, 1]

    return {
        "best_params": best_params,
        "best_iteration": int(best_model.best_iteration),
        "test_probs": final_probs.tolist(),
        "metrics": {
            "test_log_loss": float(log_loss(y_test, final_probs)),
            "test_brier_score": float(brier_score_loss(y_test, final_probs)),
            "test_roc_auc": float(roc_auc_score(y_test, final_probs)),
        },
    }
