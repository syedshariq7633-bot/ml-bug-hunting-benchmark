"""REFERENCE SOLUTION — Task 04: Imbalance-Aware LightGBM + Validation-Tuned PR-AUC / F1 Threshold."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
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

    # Proper 3-way stratified split: train (60%) / val (15%) / test (25%)
    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=random_state
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=random_state
    )

    pos_count = max(int(y_train.sum()), 1)
    neg_count = int(len(y_train) - pos_count)
    # Moderated sqrt-damped pos weight preserves well-ranked probabilities under high imbalance
    scale_pos_weight = float(np.sqrt(neg_count / pos_count))

    model = LGBMClassifier(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(x_train, y_train)

    # Tune decision threshold strictly on validation split maximizing F1
    val_probs = model.predict_proba(x_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    f1_scores = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    test_probs = model.predict_proba(x_test)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)

    return {
        "primary_metric": "pr_auc",
        "decision_threshold": best_threshold,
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
