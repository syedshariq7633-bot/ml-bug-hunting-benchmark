"""Objective pytest grader for Task 01 (Preprocessing & Target Leakage)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = TASK_DIR / "data" / "dataset.csv"


def _load_target_module() -> ModuleType:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Target pipeline not found: {module_path}")
    spec = importlib.util.spec_from_file_location(f"task01_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen01", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    return pd.read_csv(DATA_PATH)


def test_pipeline_encapsulation_and_split_disjointness() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.train_and_evaluate(df, random_state=42)

    assert isinstance(result["pipeline"], Pipeline), (
        "Model and preprocessing must be encapsulated inside a scikit-learn Pipeline."
    )
    train_idx = set(result["split_indices"]["train"])
    test_idx = set(result["split_indices"]["test"])
    assert train_idx.isdisjoint(test_idx), "Train and test split indices overlap."
    assert len(train_idx) + len(test_idx) == len(df)


def test_zero_test_set_leakage_via_canary_perturbation() -> None:
    """Mutating ONLY test-split features and labels must NOT alter predictions on fixed probe rows."""
    mod = _load_target_module()
    df = _load_dataset()

    baseline = mod.train_and_evaluate(df, random_state=42)
    test_idx = baseline["split_indices"]["test"]
    train_idx = baseline["split_indices"]["train"]

    probe_df = df.iloc[train_idx[:40]].drop(columns=["default"]).copy()
    preds_clean = baseline["predict_proba_fn"](probe_df)

    # Corrupt ONLY test rows while preserving y so stratified split indices stay identical:
    # 1. Extreme numeric feature shift (catches pre-split StandardScaler / SimpleImputer leakage)
    # 2. Invert segment-to-label correlation ONLY inside test rows (catches pre-split target encoding)
    df_perturbed = df.copy()
    df_perturbed.iloc[test_idx, df_perturbed.columns.get_loc("income")] = 5_000_000.0
    df_perturbed.iloc[test_idx, df_perturbed.columns.get_loc("debt_ratio")] = 0.99
    test_defaults = df_perturbed.iloc[test_idx]["default"].to_numpy()
    swapped_segments = np.where(test_defaults == 1, "prime", "subprime")
    df_perturbed.iloc[test_idx, df_perturbed.columns.get_loc("segment")] = swapped_segments

    perturbed = mod.train_and_evaluate(df_perturbed, random_state=42)
    assert perturbed["split_indices"]["train"] == baseline["split_indices"]["train"]
    preds_perturbed = perturbed["predict_proba_fn"](probe_df)

    max_diff = float(np.max(np.abs(preds_clean - preds_perturbed)))
    assert np.allclose(preds_clean, preds_perturbed, atol=1e-9), (
        f"Data/target leakage detected! Mutating ONLY test-split rows shifted predictions "
        f"on fixed probe inputs by max_diff={max_diff:.6f}."
    )


def test_holdout_predictive_quality_and_determinism() -> None:
    mod = _load_target_module()
    df = _load_dataset()

    r1 = mod.train_and_evaluate(df, random_state=42)
    r2 = mod.train_and_evaluate(df, random_state=42)

    assert r1["metrics"]["roc_auc"] >= 0.78, f"ROC-AUC too low: {r1['metrics']}"
    assert r1["metrics"]["log_loss"] <= 0.55, f"Log-loss too high: {r1['metrics']}"
    assert r1["metrics"]["roc_auc"] == r2["metrics"]["roc_auc"]
