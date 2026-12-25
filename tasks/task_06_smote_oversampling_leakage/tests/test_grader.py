"""Objective pytest grader for Task 06 (SMOTE Oversampling Before CV Split)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = TASK_DIR / "data" / "dataset.csv"


def _load_target_module() -> ModuleType:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    spec = importlib.util.spec_from_file_location(f"task06_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen06", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    return pd.read_csv(DATA_PATH)


def test_zero_synthetic_rows_inside_validation_folds() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.evaluate_with_oversampling(df, n_splits=5, random_state=42)

    assert result["synthetic_val_rows"] == 0, (
        f"Oversampling leakage detected! {result['synthetic_val_rows']} synthetic samples "
        f"appeared inside CV validation folds. Resample strictly inside each training fold."
    )


def test_honest_cv_to_holdout_gap_and_predictive_quality() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.evaluate_with_oversampling(df, n_splits=5, random_state=42)

    gap = abs(result["cv_f1"] - result["holdout_f1"])
    assert gap <= 0.12, (
        f"Inflated CV F1 illusion! cv_f1={result['cv_f1']:.4f} vs holdout_f1={result['holdout_f1']:.4f} "
        f"(gap={gap:.4f} > 0.12)."
    )
    assert result["holdout_pr_auc"] >= 0.65, (
        f"Holdout PR-AUC too low: {result['holdout_pr_auc']:.4f}"
    )
    assert result["holdout_f1"] >= 0.55, f"Holdout F1 too low: {result['holdout_f1']:.4f}"
