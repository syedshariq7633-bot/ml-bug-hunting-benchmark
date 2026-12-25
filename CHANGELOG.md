# Changelog

All notable changes to `ml-bug-hunting-benchmark` will be documented in this file.

## [0.1.0] - 2026-12-25

### Added
- 8 self-contained, realistic ML bug-hunting tasks across `scikit-learn`, `XGBoost`, and `LightGBM`, each packaged with a `Dockerfile`, pinned `requirements.txt`, deterministic dataset generator + CSV dataset, broken `starter/pipeline.py`, clean `solution/pipeline.py`, and objective `tests/test_grader.py`:
  1. `task_01_preprocessing_leakage` — Target & preprocessing pipeline leakage before train/test split
  2. `task_02_timeseries_cv_leakage` — Random KFold & non-causal rolling window leakage on time-series forecasting
  3. `task_03_grouped_cv_entity_leakage` — Random StratifiedKFold leaking patient entities across folds instead of `StratifiedGroupKFold`
  4. `task_04_imbalance_accuracy_trap` — Class-imbalance accuracy paradox & threshold selection trap on fraud detection
  5. `task_05_nondeterministic_gbdt_seeds` — Unpinned seeds & thread/feature-order nondeterminism across XGBoost + LightGBM
  6. `task_06_smote_oversampling_leakage` — Minority oversampling applied before cross-validation split
  7. `task_07_early_stopping_test_leakage` — Early stopping & hyperparameter selection directly on the final test set
  8. `task_08_missing_value_and_category_drift` — Silent `get_dummies` schema drift, unseen category crash, and informative-NaN zero-fill bug
- Unified `ml-bench` orchestrator CLI with dual-validation (`starter` must FAIL 8/8, `solution` must PASS 8/8) and JSON/Markdown reporting.
- GitHub Actions CI enforcing dual-validation and `ruff` lint/format gates across Python 3.11–3.13.
