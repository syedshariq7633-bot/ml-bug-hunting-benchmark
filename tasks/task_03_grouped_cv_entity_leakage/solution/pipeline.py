"""REFERENCE SOLUTION — Task 03: Entity-Disjoint Holdout + StratifiedGroupKFold."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from xgboost import XGBClassifier

FEATURE_COLS = [
    "visit_num",
    "age",
    "baseline_bmi",
    "heart_rate",
    "systolic_bp",
    "glucose",
    "lab_crp",
    "length_of_stay",
]
TARGET_COL = "readmitted"


def run_grouped_cv(df: pd.DataFrame, n_splits: int = 5, random_state: int = 42) -> dict[str, Any]:
    work = df.copy()
    groups = work["patient_id"].to_numpy()

    # Entity-disjoint outer train/holdout split keyed strictly on patient_id
    outer_splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
    train_idx, holdout_idx = next(
        outer_splitter.split(work[FEATURE_COLS], work[TARGET_COL], groups=groups)
    )

    train_df = work.iloc[train_idx].reset_index(drop=True)
    holdout_df = work.iloc[holdout_idx].reset_index(drop=True)

    # Inner CV using StratifiedGroupKFold so no patient appears in both train and validation
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: list[tuple[list[int], list[int]]] = []
    fold_aucs: list[float] = []

    for tr_i, val_i in splitter.split(
        train_df[FEATURE_COLS],
        train_df[TARGET_COL],
        groups=train_df["patient_id"],
    ):
        folds.append((tr_i.tolist(), val_i.tolist()))
        model = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(train_df.iloc[tr_i][FEATURE_COLS], train_df.iloc[tr_i][TARGET_COL])
        probs = model.predict_proba(train_df.iloc[val_i][FEATURE_COLS])[:, 1]
        fold_aucs.append(float(roc_auc_score(train_df.iloc[val_i][TARGET_COL], probs)))

    final_model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    final_model.fit(train_df[FEATURE_COLS], train_df[TARGET_COL])
    holdout_probs = final_model.predict_proba(holdout_df[FEATURE_COLS])[:, 1]

    return {
        "train_groups": train_df["patient_id"].tolist(),
        "holdout_groups": holdout_df["patient_id"].tolist(),
        "folds": folds,
        "feature_cols": list(FEATURE_COLS),
        "cv_roc_auc": float(np.mean(fold_aucs)),
        "holdout_roc_auc": float(roc_auc_score(holdout_df[TARGET_COL], holdout_probs)),
    }
