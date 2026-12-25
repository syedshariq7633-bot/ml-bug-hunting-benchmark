"""REFERENCE SOLUTION — Task 07: Internal Train/Val Split for Early Stopping & Model Selection."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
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
    # Carve an internal stratified validation split strictly from dev_df; never touch test_df!
    x_train, x_val, y_train, y_val = train_test_split(
        dev_df[FEATURE_COLS],
        dev_df[TARGET_COL].to_numpy(),
        test_size=0.22,
        stratify=dev_df[TARGET_COL].to_numpy(),
        random_state=random_state,
    )

    grid = [
        {"max_depth": 3, "learning_rate": 0.05},
        {"max_depth": 4, "learning_rate": 0.06},
        {"max_depth": 6, "learning_rate": 0.08},
    ]

    best_val_loss = float("inf")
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
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        val_probs = model.predict_proba(x_val)[:, 1]
        val_loss = float(log_loss(y_val, val_probs))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model
            best_params = params

    assert best_model is not None

    # Only score untouched test_df after fitting, early stopping, and model selection are complete
    x_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL].to_numpy()
    final_probs = best_model.predict_proba(x_test)[:, 1]

    return {
        "best_params": best_params,
        "best_iteration": int(best_model.best_iteration),
        "val_log_loss": best_val_loss,
        "test_probs": final_probs.tolist(),
        "metrics": {
            "test_log_loss": float(log_loss(y_test, final_probs)),
            "test_brier_score": float(brier_score_loss(y_test, final_probs)),
            "test_roc_auc": float(roc_auc_score(y_test, final_probs)),
        },
    }
