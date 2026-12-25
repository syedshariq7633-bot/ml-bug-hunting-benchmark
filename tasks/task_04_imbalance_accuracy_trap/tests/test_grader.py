"""Objective pytest grader for Task 04 (Class-Imbalance Evaluation & Threshold Trap)."""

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
    spec = importlib.util.spec_from_file_location(f"task04_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen04", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    return pd.read_csv(DATA_PATH)


def test_primary_metric_is_imbalance_aware() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.train_fraud_detector(df, random_state=42)

    assert result["primary_metric"] in {"pr_auc", "average_precision", "f1"}, (
        f"Accuracy paradox trap! Primary metric `{result['primary_metric']}` is inappropriate "
        f"for a ~1.8% fraud-rate dataset; optimize PR-AUC and F1 instead."
    )


def test_threshold_not_leaked_from_test_set() -> None:
    """Permuting features on test rows must never alter the validation-tuned threshold."""
    mod = _load_target_module()
    df = _load_dataset()

    baseline = mod.train_fraud_detector(df, random_state=42)
    test_idx = baseline["test_indices"]

    df_mutated = df.copy()
    df_mutated.loc[test_idx, "amount"] = 99999.0
    df_mutated.loc[test_idx, "merchant_risk"] = 0.99

    mutated = mod.train_fraud_detector(df_mutated, random_state=42)
    assert np.isclose(baseline["decision_threshold"], mutated["decision_threshold"], atol=1e-12), (
        "Decision threshold changed when ONLY test-set features were modified (test-set leakage!)."
    )


def test_holdout_pr_auc_f1_and_recall_gates() -> None:
    mod = _load_target_module()
    df = _load_dataset()
    result = mod.train_fraud_detector(df, random_state=42)
    m = result["metrics"]

    assert m["pr_auc"] >= 0.65, f"Holdout PR-AUC too low: {m}"
    assert m["f1"] >= 0.58, f"Holdout F1 too low (likely accuracy trap / bad threshold): {m}"
    assert m["recall"] >= 0.55, f"Holdout Fraud Recall too low: {m}"
    assert m["precision"] >= 0.50, f"Holdout Fraud Precision too low: {m}"
