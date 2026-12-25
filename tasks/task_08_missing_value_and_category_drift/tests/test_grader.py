"""Objective pytest grader for Task 08 (Unseen Category, Column Drift & Informative NaNs)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = TASK_DIR / "data" / "dataset.csv"


def _load_target_module() -> ModuleType:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    spec = importlib.util.spec_from_file_location(f"task08_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen08", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def test_inference_handles_unseen_categories_nans_and_schema_drift() -> None:
    mod = _load_target_module()
    train_df, _ = _load_splits()
    artifact = mod.fit_and_build_predictor(train_df, random_state=42)
    predict_fn = artifact["predict_fn"]

    assert isinstance(artifact["pipeline"], Pipeline), (
        "Stateful preprocessing + regressor must be encapsulated in an sklearn Pipeline."
    )

    # Production drift batch: unseen categories, NaNs in both numeric & categorical cols, extra metadata col
    drift_batch = pd.DataFrame(
        {
            "request_id": ["req-1", "req-2", "req-3"],
            "prior_inspection_score": [np.nan, 82.0, np.nan],
            "vehicle_class": ["ev_truck", "sedan", None],
            "annual_mileage_k": [16.5, np.nan, 11.2],
            "policy_tier": ["enterprise_ultra", "standard", "basic"],
            "driver_age": [34, 52, np.nan],
            "region": ["mountain_west", "west", "south"],
            "vehicle_age": [2, 6, 9],
        }
    )

    preds = predict_fn(drift_batch)
    assert len(preds) == 3
    assert np.all(np.isfinite(preds)), f"Non-finite predictions on drifted batch: {preds}"

    # Column-order invariance: reversing DataFrame columns must produce bit-for-bit identical predictions
    reversed_batch = drift_batch[list(reversed(drift_batch.columns))].copy()
    preds_rev = predict_fn(reversed_batch)
    assert np.allclose(preds, preds_rev, atol=1e-9), (
        "Predictions changed when input DataFrame columns were reordered!"
    )


def test_holdout_accuracy_preserves_informative_missingness() -> None:
    mod = _load_target_module()
    train_df, test_df = _load_splits()
    artifact = mod.fit_and_build_predictor(train_df, random_state=42)

    preds = artifact["predict_fn"](test_df.drop(columns=["claim_cost"]))
    y_true = test_df["claim_cost"].to_numpy(dtype=float)

    r2 = float(r2_score(y_true, preds))
    rmse = float(root_mean_squared_error(y_true, preds))

    assert r2 >= 0.80, f"Holdout R2 too low (check MNAR missingness handling): r2={r2:.4f}"
    assert rmse <= 1400.0, f"Holdout RMSE too high: rmse={rmse:.2f}"
