"""BROKEN STARTER CODE — Task 03: Entity Leakage via Random StratifiedKFold on Grouped Patients.

Contains deliberate real-world ML bugs:
1. Splits train and holdout randomly without grouping by `patient_id`.
2. Uses `StratifiedKFold(shuffle=True)` instead of `StratifiedGroupKFold`, placing the same
   patient's visits in both train and validation folds.
3. Computes `patient_readmit_rate` target aggregate across all visits before splitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

BASE_FEATURES = [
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

    # BUG 1: Target leak across all visits for the same patient
    work["patient_readmit_rate"] = work.groupby("patient_id")[TARGET_COL].transform("mean")
    feature_cols = [*BASE_FEATURES, "patient_readmit_rate"]

    # BUG 2: Random train/test split ignores `patient_id` entity boundaries
    idx = np.arange(len(work))
    train_idx, holdout_idx = train_test_split(
        idx,
        test_size=0.25,
        stratify=work[TARGET_COL],
        random_state=random_state,
    )

    train_df = work.iloc[train_idx].reset_index(drop=True)
    holdout_df = work.iloc[holdout_idx].reset_index(drop=True)

    # BUG 3: StratifiedKFold ignores patient groups!
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: list[tuple[list[int], list[int]]] = []
    fold_aucs: list[float] = []

    for tr_i, val_i in splitter.split(train_df[feature_cols], train_df[TARGET_COL]):
        folds.append((tr_i.tolist(), val_i.tolist()))
        model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.06,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(train_df.iloc[tr_i][feature_cols], train_df.iloc[tr_i][TARGET_COL])
        probs = model.predict_proba(train_df.iloc[val_i][feature_cols])[:, 1]
        fold_aucs.append(float(roc_auc_score(train_df.iloc[val_i][TARGET_COL], probs)))

    final_model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.06,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    final_model.fit(train_df[feature_cols], train_df[TARGET_COL])
    holdout_probs = final_model.predict_proba(holdout_df[feature_cols])[:, 1]

    return {
        "train_groups": train_df["patient_id"].tolist(),
        "holdout_groups": holdout_df["patient_id"].tolist(),
        "folds": folds,
        "feature_cols": feature_cols,
        "cv_roc_auc": float(np.mean(fold_aucs)),
        "holdout_roc_auc": float(roc_auc_score(holdout_df[TARGET_COL], holdout_probs)),
    }
