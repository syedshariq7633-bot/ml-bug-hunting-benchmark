"""Objective pytest grader for Task 07 (Early Stopping & Model Selection Test Leakage)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = TASK_DIR / "data" / "dataset.csv"


def _load_target_module() -> ModuleType:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    spec = importlib.util.spec_from_file_location(f"task07_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen07", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    df = pd.read_csv(DATA_PATH)
    dev_df, test_df = train_test_split(df, test_size=0.25, stratify=df["converted"], random_state=7)
    return dev_df.reset_index(drop=True), test_df.reset_index(drop=True)


def test_zero_test_label_leakage_into_early_stopping_or_tuning() -> None:
    """Flipping ALL test_df labels must produce identical best_params, best_iteration, and test_probs."""
    mod = _load_target_module()
    dev_df, test_df = _load_splits()

    clean = mod.train_and_tune(dev_df, test_df, random_state=42)

    test_flipped = test_df.copy()
    test_flipped["converted"] = 1 - test_flipped["converted"]
    flipped = mod.train_and_tune(dev_df, test_flipped, random_state=42)

    assert clean["best_params"] == flipped["best_params"], (
        f"Test-set leakage into hyperparameter selection! {clean['best_params']} != {flipped['best_params']}"
    )
    assert clean["best_iteration"] == flipped["best_iteration"], (
        f"Test-set leakage into early stopping! best_iteration shifted from "
        f"{clean['best_iteration']} to {flipped['best_iteration']} when y_test changed."
    )
    assert np.array_equal(np.asarray(clean["test_probs"]), np.asarray(flipped["test_probs"])), (
        "Model predictions on X_test changed when only y_test was modified!"
    )


def test_holdout_calibration_and_discrimination() -> None:
    mod = _load_target_module()
    dev_df, test_df = _load_splits()
    res = mod.train_and_tune(dev_df, test_df, random_state=42)
    m = res["metrics"]

    assert m["test_log_loss"] <= 0.45, f"Holdout log_loss too high: {m}"
    assert m["test_brier_score"] <= 0.14, f"Holdout Brier score too high: {m}"
    assert m["test_roc_auc"] >= 0.82, f"Holdout ROC-AUC too low: {m}"
