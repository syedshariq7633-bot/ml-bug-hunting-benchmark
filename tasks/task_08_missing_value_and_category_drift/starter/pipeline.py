"""BROKEN STARTER CODE — Task 08: Stateless pd.get_dummies Schema Drift & NaN Zero-Fill Bug.

Contains deliberate real-world production ML bugs:
1. Calls `pd.get_dummies()` separately at training and inference time, breaking on unseen
   categories, missing category subsets, reordered columns, or extra metadata columns.
2. Replaces missing `prior_inspection_score` with `0.0`, destroying informative missingness.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

TARGET_COL = "claim_cost"


def fit_and_build_predictor(train_df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    work = train_df.drop(columns=[TARGET_COL]).copy()
    y = train_df[TARGET_COL].to_numpy(dtype=float)

    # BUG 1: Zero-filling numeric NaNs conflates missing inspections with a score of 0
    work = work.fillna(0.0)

    # BUG 2: Stateless pd.get_dummies produces different columns on new production batches!
    x_encoded = pd.get_dummies(work, drop_first=False)

    model = LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        random_state=random_state,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(x_encoded, y)

    def predict_fn(inference_df: pd.DataFrame) -> np.ndarray:
        frame = inference_df.drop(columns=[TARGET_COL], errors="ignore").fillna(0.0)
        x_new = pd.get_dummies(frame, drop_first=False)
        return model.predict(x_new)

    return {
        "pipeline": model,
        "predict_fn": predict_fn,
    }
