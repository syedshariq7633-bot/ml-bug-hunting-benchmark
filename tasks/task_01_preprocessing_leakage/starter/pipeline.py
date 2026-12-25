"""BROKEN STARTER CODE — Task 01: Target & Preprocessing Data Leakage.

Contains deliberate real-world ML bugs:
1. Computes segment-level target encoding on the ENTIRE dataset before splitting.
2. Fits SimpleImputer and StandardScaler on the ENTIRE dataset before splitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUMERIC_COLS = [
    "income",
    "debt_ratio",
    "credit_age_months",
    "utilization",
    "delinquencies",
]
TARGET_COL = "default"


def train_and_evaluate(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    work = df.copy()

    # BUG 1: Target encoding computed on the full dataset BEFORE train/test split!
    seg_means = work.groupby("segment")[TARGET_COL].mean().to_dict()
    work["segment_default_rate"] = work["segment"].map(seg_means)

    feature_cols = [*NUMERIC_COLS, "segment_default_rate"]

    # BUG 2: Imputer and StandardScaler fitted on the full dataset BEFORE train/test split!
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_all = scaler.fit_transform(imputer.fit_transform(work[feature_cols]))
    y_all = work[TARGET_COL].to_numpy()

    idx = np.arange(len(work))
    x_train, x_test, y_train, y_test, train_idx, test_idx = train_test_split(
        x_all,
        y_all,
        idx,
        test_size=0.25,
        stratify=y_all,
        random_state=random_state,
    )

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(x_train, y_train)

    test_probs = model.predict_proba(x_test)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probs)),
        "log_loss": float(log_loss(y_test, test_probs)),
    }

    def predict_proba_fn(new_df: pd.DataFrame) -> np.ndarray:
        frame = new_df.copy()
        frame["segment_default_rate"] = frame["segment"].map(seg_means).fillna(0.5)
        x_new = scaler.transform(imputer.transform(frame[feature_cols]))
        return model.predict_proba(x_new)[:, 1]

    return {
        "pipeline": model,
        "metrics": metrics,
        "split_indices": {"train": train_idx.tolist(), "test": test_idx.tolist()},
        "predict_proba_fn": predict_proba_fn,
    }
