"""BROKEN STARTER CODE — Task 06: SMOTE Oversampling Applied Before Cross-Validation Split.

Contains a classic ML bug:
Synthesizes minority-class samples across the ENTIRE development set BEFORE `StratifiedKFold`,
leaking near-duplicate interpolated twins into validation folds and inflating CV F1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier

FEATURE_COLS = [
    "vibration_rms",
    "bearing_temp_c",
    "oil_pressure_psi",
    "rpm_variance",
    "operating_hours",
    "voltage_ripple",
]
TARGET_COL = "failure"


def _smote_oversample(
    x: np.ndarray,
    y: np.ndarray,
    ratio: float = 0.5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate SMOTE-style linear interpolations among minority k-nearest neighbors."""
    rng = np.random.default_rng(random_state)
    pos_x = x[y == 1]
    neg_count = int((y == 0).sum())
    target_pos = max(len(pos_x), int(neg_count * ratio))
    n_synth = max(0, target_pos - len(pos_x))

    is_synthetic = np.zeros(len(x), dtype=bool)
    if n_synth == 0 or len(pos_x) < 2:
        return x, y, is_synthetic

    k = min(5, len(pos_x))
    nn = NearestNeighbors(n_neighbors=k).fit(pos_x)
    neighbors = nn.kneighbors(pos_x, return_distance=False)

    synth_rows = np.empty((n_synth, x.shape[1]), dtype=float)
    for i in range(n_synth):
        base_idx = int(rng.integers(0, len(pos_x)))
        nbr_idx = int(rng.choice(neighbors[base_idx, 1:] if k > 1 else neighbors[base_idx]))
        lam = float(rng.random())
        synth_rows[i] = pos_x[base_idx] + lam * (pos_x[nbr_idx] - pos_x[base_idx])

    x_out = np.vstack([x, synth_rows])
    y_out = np.concatenate([y, np.ones(n_synth, dtype=y.dtype)])
    synth_flags = np.concatenate([is_synthetic, np.ones(n_synth, dtype=bool)])
    return x_out, y_out, synth_flags


def evaluate_with_oversampling(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    dev_df, holdout_df = train_test_split(
        df, test_size=0.25, stratify=df[TARGET_COL], random_state=random_state
    )

    x_dev = dev_df[FEATURE_COLS].to_numpy(dtype=float)
    y_dev = dev_df[TARGET_COL].to_numpy(dtype=int)

    # BUG: Oversampling applied to the ENTIRE dev set BEFORE StratifiedKFold!
    x_res, y_res, is_synth = _smote_oversample(x_dev, y_dev, ratio=0.8, random_state=random_state)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_f1s: list[float] = []
    synthetic_val_rows = 0

    for tr_idx, val_idx in splitter.split(x_res, y_res):
        synthetic_val_rows += int(is_synth[val_idx].sum())
        model = XGBClassifier(
            n_estimators=110,
            max_depth=4,
            learning_rate=0.06,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(x_res[tr_idx], y_res[tr_idx])
        preds = (model.predict_proba(x_res[val_idx])[:, 1] >= 0.5).astype(int)
        fold_f1s.append(float(f1_score(y_res[val_idx], preds, zero_division=0)))

    final_model = XGBClassifier(
        n_estimators=110,
        max_depth=4,
        learning_rate=0.06,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    final_model.fit(x_res, y_res)
    holdout_probs = final_model.predict_proba(holdout_df[FEATURE_COLS].to_numpy(dtype=float))[:, 1]
    holdout_preds = (holdout_probs >= 0.5).astype(int)

    return {
        "synthetic_val_rows": synthetic_val_rows,
        "cv_f1": float(np.mean(fold_f1s)),
        "holdout_f1": float(f1_score(holdout_df[TARGET_COL], holdout_preds, zero_division=0)),
        "holdout_pr_auc": float(average_precision_score(holdout_df[TARGET_COL], holdout_probs)),
    }
