"""Objective pytest grader for Task 02 (Time-Series CV & Causal Feature Leakage)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = TASK_DIR / "data" / "dataset.csv"


def _load_target_module() -> ModuleType:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    spec = importlib.util.spec_from_file_location(f"task02_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen02", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    return pd.read_csv(DATA_PATH)


def test_strict_chronological_cv_folds() -> None:
    """Every CV fold must train strictly on dates earlier than all validation dates."""
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.run_forecast_cv(df, n_splits=5)

    dates = result["train_pool_dates"]
    folds = result["folds"]
    assert len(folds) == 5

    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        max_train_date = max(dates[i] for i in tr_idx)
        min_val_date = min(dates[i] for i in val_idx)
        assert max_train_date < min_val_date, (
            f"Temporal CV leakage in fold {fold_idx}: max(train_date)={max_train_date} "
            f">= min(val_date)={min_val_date}. Use TimeSeriesSplit instead of random KFold."
        )


def test_features_are_strictly_causal_no_future_or_current_target_leakage() -> None:
    """Mutating demand at date t and future dates must NEVER alter features at date <= t."""
    mod = _load_target_module()
    df = _load_dataset()

    clean_feats, feature_cols = mod.build_features(df)
    pivot_date = pd.Timestamp("2024-06-01")

    df_future_corrupted = df.copy()
    mask_future_or_eq = pd.to_datetime(df_future_corrupted["date"]) >= pivot_date
    df_future_corrupted.loc[mask_future_or_eq, "demand"] += 5000.0

    corrupted_feats, _ = mod.build_features(df_future_corrupted)

    # Compare all rows up to AND INCLUDING pivot_date (features at t may only depend on demand < t)
    clean_prefix = clean_feats[pd.to_datetime(clean_feats["date"]) <= pivot_date][feature_cols]
    corrupted_prefix = corrupted_feats[pd.to_datetime(corrupted_feats["date"]) <= pivot_date][
        feature_cols
    ]

    assert len(clean_prefix) == len(corrupted_prefix) and len(clean_prefix) > 100
    assert np.allclose(clean_prefix.to_numpy(), corrupted_prefix.to_numpy(), equal_nan=True), (
        "Non-causal feature leakage detected! Modifying demand at date >= t altered features "
        "for dates <= t (check for centered or unshifted rolling windows)."
    )


def test_chronological_holdout_accuracy() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.run_forecast_cv(df, n_splits=5)

    assert result["holdout_r2"] >= 0.72, f"Holdout R2 too low: {result['holdout_r2']:.4f}"
    assert result["holdout_mae"] <= 18.0, f"Holdout MAE too high: {result['holdout_mae']:.4f}"
