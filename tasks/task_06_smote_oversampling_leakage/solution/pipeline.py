"""REFERENCE SOLUTION — Task 06: Fold-Isolated SMOTE Oversampling Strictly Inside Training Folds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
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
    ratio: float = 0.45,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate SMOTE-style minority samples strictly on a single training fold."""
    rng = np.random.default_rng(random_state)
    pos_x = x[y == 1]
    neg_count = int((y == 0).sum())
    target_pos = max(len(pos_x), int(neg_count * ratio))
    n_synth = max(0, target_pos - len(pos_x))
    if n_synth == 0 or len(pos_x) < 2:
        return x, y

    k = min(5, len(pos_x))
    nn = NearestNeighbors(n_neighbors=k).fit(pos_x)
    neighbors = nn.kneighbors(pos_x, return_distance=False)

    synth_rows = np.empty((n_synth, x.shape[1]), dtype=float)
    for i in range(n_synth):
        base_idx = int(rng.integers(0, len(pos_x)))
        nbr_idx = int(rng.choice(neighbors[base_idx, 1:] if k > 1 else neighbors[base_idx]))
        lam = float(rng.random())
        synth_rows[i] = pos_x[base_idx] + lam * (pos_x[nbr_idx] - pos_x[base_idx])

    return np.vstack([x, synth_rows]), np.concatenate([y, np.ones(n_synth, dtype=y.dtype)])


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

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_dev), dtype=float)
    fold_f1s: list[float] = []

    # Oversampling is strictly scoped to each training fold; validation folds stay 100% untouched
    for fold_num, (tr_idx, val_idx) in enumerate(splitter.split(x_dev, y_dev)):
        x_tr_res, y_tr_res = _smote_oversample(
            x_dev[tr_idx], y_dev[tr_idx], ratio=0.45, random_state=random_state + fold_num
        )
        model = XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(x_tr_res, y_tr_res)
        val_probs = model.predict_proba(x_dev[val_idx])[:, 1]
        oof_probs[val_idx] = val_probs

    # Tune decision threshold strictly on out-of-fold real predictions
    precisions, recalls, thresholds = precision_recall_curve(y_dev, oof_probs)
    f1_curve = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_threshold = float(thresholds[int(np.argmax(f1_curve))])

    for _, val_idx in splitter.split(x_dev, y_dev):
        val_preds = (oof_probs[val_idx] >= best_threshold).astype(int)
        fold_f1s.append(float(f1_score(y_dev[val_idx], val_preds, zero_division=0)))

    # Final model trained on oversampled dev set and evaluated on untouched holdout
    x_dev_res, y_dev_res = _smote_oversample(x_dev, y_dev, ratio=0.45, random_state=random_state)
    final_model = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    final_model.fit(x_dev_res, y_dev_res)
    holdout_probs = final_model.predict_proba(holdout_df[FEATURE_COLS].to_numpy(dtype=float))[:, 1]
    holdout_preds = (holdout_probs >= best_threshold).astype(int)

    return {
        "synthetic_val_rows": 0,
        "decision_threshold": best_threshold,
        "cv_f1": float(np.mean(fold_f1s)),
        "holdout_f1": float(f1_score(holdout_df[TARGET_COL], holdout_preds, zero_division=0)),
        "holdout_pr_auc": float(average_precision_score(holdout_df[TARGET_COL], holdout_probs)),
    }
