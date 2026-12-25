"""BROKEN STARTER CODE — Task 04: Class-Imbalance Accuracy Trap & Uncalibrated Threshold.

Contains deliberate real-world ML bugs:
1. Optimizes `accuracy` on a ~1.8% fraud dataset using an unweighted overly-regularized classifier.
2. Uses a hardcoded `threshold = 0.50` without validation-split threshold tuning, collapsing recall & F1.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "amount",
    "tx_velocity_1h",
    "geo_distance_km",
    "device_age_days",
    "merchant_risk",
    "is_night_tx",
    "cvv_mismatch",
]
TARGET_COL = "is_fraud"


def train_fraud_detector(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    x = df[FEATURE_COLS]
    y = df[TARGET_COL].to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=random_state
    )

    # BUG 1: Over-regularized unweighted model chasing accuracy (~98%) on severe imbalance
    model = LGBMClassifier(
        n_estimators=25,
        max_depth=2,
        min_child_samples=150,
        learning_rate=0.05,
        random_state=random_state,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(x_train, y_train)

    # BUG 2: Hardcoded 0.50 threshold & accuracy reported as primary metric
    threshold = 0.50
    test_probs = model.predict_proba(x_test)[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    return {
        "primary_metric": "accuracy",
        "decision_threshold": threshold,
        "test_probs": test_probs,
        "test_indices": x_test.index.tolist(),
        "metrics": {
            "accuracy": float(accuracy_score(y_test, test_preds)),
            "pr_auc": float(average_precision_score(y_test, test_probs)),
            "f1": float(f1_score(y_test, test_preds, zero_division=0)),
            "precision": float(precision_score(y_test, test_preds, zero_division=0)),
            "recall": float(recall_score(y_test, test_preds, zero_division=0)),
        },
    }
