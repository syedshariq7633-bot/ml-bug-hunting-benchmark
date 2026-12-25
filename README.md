# ML Bug-Hunting & Reproducible Benchmark Suite (scikit-learn + XGBoost + LightGBM + pytest)

[![CI](https://github.com/syedshariq7633-bot/ml-bug-hunting-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/syedshariq7633-bot/ml-bug-hunting-benchmark/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E.svg?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/GBDT-XGBoost-189FDD.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/GBDT-LightGBM-02569B.svg)](https://lightgbm.readthedocs.io/)
[![pytest](https://img.shields.io/badge/graders-pytest-0A9EDC.svg?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible, **containerized ML engineering bug-hunting benchmark suite** modeled directly on production AI-trainer evaluation workflows (such as micro1's ML coding and objective grader benchmarks).

The repository contains **8 realistic, self-contained ML tasks** across **scikit-learn**, **XGBoost**, and **LightGBM**. Every task ships with:
- Its own `Dockerfile` and pinned `requirements.txt`
- Deterministic synthetic dataset generator (`generate_data.py`) + checked-in CSV dataset (`data/dataset.csv`)
- Realistic broken starter code (`starter/pipeline.py`) containing subtle, high-impact production ML bugs
- Clean, reproducible reference solution (`solution/pipeline.py`)
- Behavioral, anti-leakage **objective `pytest` grader** (`tests/test_grader.py`) verified under a strict **dual-validation CI invariant** (**0/8 broken starters pass**; **8/8 reference solutions pass**)

---

## Task Catalog & Dual-Validation Verification Matrix

Generated via `python -m ml_bug_bench.runner --verify-dual --output-dir reports`:

| Task ID | Planted Real-World ML Bug(s) | Stack | Starter (`BENCH_TARGET=starter`) | Reference Solution (`BENCH_TARGET=solution`) | Sol Runtime |
| :--- | :--- | :--- | :---: | :---: | :---: |
| [`task_01_preprocessing_leakage`](tasks/task_01_preprocessing_leakage/README.md) | Target encoding + `SimpleImputer` / `StandardScaler` fitted before train/test split | `scikit-learn` | FAIL (Caught) | **PASS** | 3.65s |
| [`task_02_timeseries_cv_leakage`](tasks/task_02_timeseries_cv_leakage/README.md) | Random `KFold(shuffle=True)` + centered/unshifted rolling window leakage on daily demand forecasting | `LightGBM` + `scikit-learn` | FAIL (Caught) | **PASS** | 3.99s |
| [`task_03_grouped_cv_entity_leakage`](tasks/task_03_grouped_cv_entity_leakage/README.md) | Random `StratifiedKFold` & train/test split leaking `patient_id` across visits instead of `StratifiedGroupKFold` | `XGBoost` + `scikit-learn` | FAIL (Caught) | **PASS** | 5.82s |
| [`task_04_imbalance_accuracy_trap`](tasks/task_04_imbalance_accuracy_trap/README.md) | Optimizing `accuracy` at fixed `0.50` threshold on ~2% fraud data instead of `PR-AUC` / `F1` + val threshold tuning | `LightGBM` + `scikit-learn` | FAIL (Caught) | **PASS** | 3.68s |
| [`task_05_nondeterministic_gbdt_seeds`](tasks/task_05_nondeterministic_gbdt_seeds/README.md) | Unpinned split/XGBoost/LightGBM seeds, multi-thread jitter & `PYTHONHASHSEED` set-ordered feature columns | `XGBoost` + `LightGBM` | FAIL (Caught) | **PASS** | 11.18s |
| [`task_06_smote_oversampling_leakage`](tasks/task_06_smote_oversampling_leakage/README.md) | SMOTE minority oversampling applied to entire dev set **before** `StratifiedKFold`, leaking synthetic twins into val folds | `XGBoost` + `scikit-learn` | FAIL (Caught) | **PASS** | 5.17s |
| [`task_07_early_stopping_test_leakage`](tasks/task_07_early_stopping_test_leakage/README.md) | Passing `(X_test, y_test)` into XGBoost `early_stopping_rounds` & picking hyperparameters directly on `y_test` | `XGBoost` + `scikit-learn` | FAIL (Caught) | **PASS** | 5.45s |
| [`task_08_missing_value_and_category_drift`](tasks/task_08_missing_value_and_category_drift/README.md) | Stateless `pd.get_dummies()` inference crash on unseen categories/reordered columns + zero-filling MNAR missingness | `LightGBM` + `scikit-learn` | FAIL (Caught) | **PASS** | 3.75s |

- **Broken Starter Pass Rate:** `0/8` (100% of planted ML bugs caught objectively)
- **Reference Solution Pass Rate:** `8/8` (100% reproducible pass rate)

---

## Architecture & Objective Grader Philosophy

```mermaid
flowchart LR
    TASK["Self-Contained Task<br/>(Dockerfile + requirements.txt + CSV)"] --> ST["starter/pipeline.py<br/>(Planted ML Bug)"]
    TASK --> SOL["solution/pipeline.py<br/>(Reference Fix)"]

    ST -->|"BENCH_TARGET=starter"| GRADER["Objective pytest Grader<br/>Canary Perturbation · Chronology Check<br/>Entity Disjointness · Cross-Process Determinism"]
    SOL -->|"BENCH_TARGET=solution"| GRADER

    GRADER -->|"Must FAIL (0/8)"| CI["ml-bench --verify-dual<br/>Dual-Validation Gate & Report"]
    GRADER -->|"Must PASS (8/8)"| CI
```

Unlike brittle regex/AST checks or metric-only checks (which accidentally reward data leakage!), every grader uses **behavioral and mathematical invariance checks** — including canary test-set perturbation, future-target causality checks, entity overlap assertions, cross-subprocess `PYTHONHASHSEED` determinism checks, and production schema-drift stress tests.

See [docs/GRADER_DESIGN.md](docs/GRADER_DESIGN.md) for the full design rationale of all 8 graders.

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/syedshariq7633-bot/ml-bug-hunting-benchmark.git
cd ml-bug-hunting-benchmark

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### 2. Run the Full Dual-Validation Benchmark Suite

```bash
# Verify all 8 broken starters FAIL (0/8) and all 8 reference solutions PASS (8/8)
ml-bench --verify-dual --output-dir reports
```

Or grade a single target across all 8 tasks:

```bash
ml-bench --target starter    # Expected: 0/8 pass
ml-bench --target solution   # Expected: 8/8 pass
```

### 3. Run a Single Self-Contained Task Directly (Local or Docker)

**Local Python:**

```bash
cd tasks/task_01_preprocessing_leakage
pytest -v                        # Grades starter/pipeline.py (expected: FAIL)
BENCH_TARGET=solution pytest -v  # Grades solution/pipeline.py (expected: PASS)
```

**Isolated Docker Container:**

```bash
cd tasks/task_02_timeseries_cv_leakage
docker build -t task02 .
docker run --rm task02                         # Grades starter (FAIL)
docker run --rm -e BENCH_TARGET=solution task02 # Grades solution (PASS)
```

### 4. Regenerate All Deterministic Datasets

```bash
ml-bench --generate-data
```

---

## Project Structure

```text
ml-bug-hunting-benchmark/
├── .github/
│   ├── ISSUE_TEMPLATE/             # Bug report & new task proposal forms
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml            # Python 3.11-3.13 lint, integrity & dual-validation CI
├── docs/
│   └── GRADER_DESIGN.md            # Behavioral & mathematical invariance grader specs
├── reports/                        # Generated JSON & Markdown benchmark scorecards
├── src/ml_bug_bench/
│   ├── __init__.py
│   └── runner.py                   # Unified `ml-bench` orchestrator CLI
├── tasks/
│   ├── task_01_preprocessing_leakage/
│   │   ├── Dockerfile
│   │   ├── README.md
│   │   ├── requirements.txt
│   │   ├── generate_data.py
│   │   ├── data/dataset.csv
│   │   ├── starter/pipeline.py     # Deliberately broken ML pipeline
│   │   ├── solution/pipeline.py    # Clean reference fix
│   │   └── tests/test_grader.py    # Self-contained objective pytest grader
│   ├── task_02_timeseries_cv_leakage/
│   ├── task_03_grouped_cv_entity_leakage/
│   ├── task_04_imbalance_accuracy_trap/
│   ├── task_05_nondeterministic_gbdt_seeds/
│   ├── task_06_smote_oversampling_leakage/
│   ├── task_07_early_stopping_test_leakage/
│   └── task_08_missing_value_and_category_drift/
├── tests/
│   └── test_suite_integrity.py     # Verifies every task has all 8 required artifacts
├── Makefile
├── pyproject.toml
├── CHANGELOG.md
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
└── LICENSE                         # MIT License
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
