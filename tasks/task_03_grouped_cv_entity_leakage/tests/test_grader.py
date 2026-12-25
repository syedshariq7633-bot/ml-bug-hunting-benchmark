"""Objective pytest grader for Task 03 (Grouped CV Entity Leakage)."""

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
    spec = importlib.util.spec_from_file_location(f"task03_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen03", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    return pd.read_csv(DATA_PATH)


def test_zero_patient_overlap_between_train_and_holdout() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.run_grouped_cv(df, n_splits=5, random_state=42)

    train_patients = set(result["train_groups"])
    holdout_patients = set(result["holdout_groups"])
    overlap = train_patients & holdout_patients
    assert not overlap, (
        f"Entity leakage between train and holdout! {len(overlap)} patient_ids appear in both splits."
    )


def test_zero_patient_overlap_across_every_cv_fold() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.run_grouped_cv(df, n_splits=5, random_state=42)

    train_groups = result["train_groups"]
    folds = result["folds"]
    assert len(folds) == 5

    for fold_idx, (tr_i, val_i) in enumerate(folds):
        tr_patients = {train_groups[i] for i in tr_i}
        val_patients = {train_groups[i] for i in val_i}
        overlap = tr_patients & val_patients
        assert not overlap, (
            f"Grouped CV leakage in fold {fold_idx}: {len(overlap)} patients appear in both train "
            f"and validation folds. Use StratifiedGroupKFold."
        )


def test_unseen_patient_generalization_and_no_target_leak_feature() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.run_grouped_cv(df, n_splits=5, random_state=42)

    assert "patient_readmit_rate" not in result["feature_cols"]
    assert result["holdout_roc_auc"] >= 0.75, (
        f"Holdout AUC too low: {result['holdout_roc_auc']:.4f}"
    )
    gap = abs(result["cv_roc_auc"] - result["holdout_roc_auc"])
    assert gap <= 0.10, f"CV-to-holdout AUC gap ({gap:.4f}) suggests leakage or unstable splits."
