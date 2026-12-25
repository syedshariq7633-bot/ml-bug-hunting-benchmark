# ML Bug-Hunting Benchmark — Verification Report

- **Broken Starter Pass Rate:** `0/8` (Expected: `0/8` — every planted bug caught)
- **Reference Solution Pass Rate:** `8/8` (Expected: `8/8` — every reference fix passes)

| Task | Bug Class | Stack | Starter (Expected FAIL) | Solution (Expected PASS) | Sol Time |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `task_01_preprocessing_leakage` | Target & Preprocessing Leakage Before Split | scikit-learn | FAIL (Caught) | **PASS** | 3.65s |
| `task_02_timeseries_cv_leakage` | Random KFold + Non-Causal Rolling Window on Time Series | LightGBM + scikit-learn | FAIL (Caught) | **PASS** | 3.99s |
| `task_03_grouped_cv_entity_leakage` | Random StratifiedKFold Entity Leakage (Patients) | XGBoost + scikit-learn | FAIL (Caught) | **PASS** | 5.82s |
| `task_04_imbalance_accuracy_trap` | Class-Imbalance Accuracy Paradox & Threshold Trap | LightGBM + scikit-learn | FAIL (Caught) | **PASS** | 3.68s |
| `task_05_nondeterministic_gbdt_seeds` | Non-Deterministic Seeds, Threads & PYTHONHASHSEED Drift | XGBoost + LightGBM | FAIL (Caught) | **PASS** | 11.18s |
| `task_06_smote_oversampling_leakage` | SMOTE Minority Oversampling Before CV Split | XGBoost + scikit-learn | FAIL (Caught) | **PASS** | 5.17s |
| `task_07_early_stopping_test_leakage` | Early Stopping & Model Selection Directly on Test Set | XGBoost + scikit-learn | FAIL (Caught) | **PASS** | 5.45s |
| `task_08_missing_value_and_category_drift` | Stateless get_dummies Drift, Unseen Categories & MNAR NaNs | LightGBM + scikit-learn | FAIL (Caught) | **PASS** | 3.75s |
