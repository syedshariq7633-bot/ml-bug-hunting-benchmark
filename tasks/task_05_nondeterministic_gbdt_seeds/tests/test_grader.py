"""Objective pytest grader for Task 05 (Bit-for-Bit GBDT Reproducibility)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = TASK_DIR / "data" / "dataset.csv"


def _ensure_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        spec = importlib.util.spec_from_file_location("gen05", TASK_DIR / "generate_data.py")
        assert spec and spec.loader
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        gen.main()
    return pd.read_csv(DATA_PATH)


def _load_target_module() -> ModuleType:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    spec = importlib.util.spec_from_file_location(f"task05_{target}", module_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_in_subprocess(hash_seed: str) -> dict[str, object]:
    target = os.environ.get("BENCH_TARGET", "starter").strip().lower()
    module_path = TASK_DIR / target / "pipeline.py"
    script = (
        "import importlib.util, json, pandas as pd; "
        f"spec = importlib.util.spec_from_file_location('m', r'{module_path}'); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        f"df = pd.read_csv(r'{DATA_PATH}'); "
        "out = mod.train_churn_ensemble(df, seed=42); "
        "print(json.dumps(out))"
    )
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_in_process_bit_for_bit_determinism() -> None:
    df = _ensure_dataset()
    mod = _load_target_module()

    r1 = mod.train_churn_ensemble(df, seed=42)
    r2 = mod.train_churn_ensemble(df, seed=42)

    assert np.array_equal(np.asarray(r1["test_probs"]), np.asarray(r2["test_probs"])), (
        "Non-deterministic predictions detected across repeated in-process runs with identical seed=42."
    )
    assert r1["metrics"]["roc_auc"] == r2["metrics"]["roc_auc"]
    assert r1["metrics"]["log_loss"] == r2["metrics"]["log_loss"]


def test_cross_process_determinism_under_different_pythonhashseed() -> None:
    _ensure_dataset()
    p1 = _run_in_subprocess("11")
    p2 = _run_in_subprocess("99")

    assert p1["feature_cols"] == p2["feature_cols"], (
        f"Feature column ordering drifted across PYTHONHASHSEED: {p1['feature_cols']} vs {p2['feature_cols']}"
    )
    assert np.array_equal(np.asarray(p1["test_probs"]), np.asarray(p2["test_probs"])), (
        "Non-deterministic probabilities across subprocesses with different PYTHONHASHSEED."
    )
    assert p1["metrics"]["roc_auc"] == p2["metrics"]["roc_auc"]


def test_ensemble_predictive_quality() -> None:
    df = _ensure_dataset()
    mod = _load_target_module()
    res = mod.train_churn_ensemble(df, seed=42)

    assert res["metrics"]["roc_auc"] >= 0.80, f"ROC-AUC too low: {res['metrics']}"
    assert res["metrics"]["log_loss"] <= 0.55, f"Log-loss too high: {res['metrics']}"
