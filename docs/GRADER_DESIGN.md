# Objective Grader Design Principles

Most naive ML coding benchmarks fail in two predictable ways:
1. **Brittle AST / regex grading** (checking for `"TimeSeriesSplit"` in source text), which rejects valid alternative fixes and passes broken code that imports a class without using it correctly.
2. **Metric-only grading** (checking only `roc_auc >= 0.80`), which **rewards data leakage** because leaked pipelines routinely score higher offline than honest pipelines!

Every task in `ml-bug-hunting-benchmark` instead uses **behavioral & mathematical invariance graders**:

| Task | Invariance / Anti-Leakage Verification Technique |
| :--- | :--- |
| `task_01_preprocessing_leakage` | **Canary Test-Set Perturbation**: Extreme-scales numeric features and inverts `segment -> default` correlation strictly inside `test_idx` while holding `y` constant (preserving identical stratified split indices). Predictions on fixed probe inputs must be bit-for-bit identical (`atol=1e-9`). |
| `task_02_timeseries_cv_leakage` | **Fold Chronology + Future Target Perturbation**: Verifies `max(train_dates) < min(val_dates)` for every CV fold AND mutates `demand` for all dates `>= t` by `+5000`, asserting features for all dates `<= t` remain 100% invariant (catches both centered and unshifted rolling windows). |
| `task_03_grouped_cv_entity_leakage` | **Strict Entity Disjointness**: Asserts `set(train_patients).isdisjoint(set(holdout_patients))` AND zero `patient_id` overlap across every CV fold, plus CV-to-holdout AUC alignment (`gap <= 0.10`). |
| `task_04_imbalance_accuracy_trap` | **Imbalance Metric Gate + Threshold Leak Canary**: Rejects `"accuracy"` as primary metric, verifies perturbing test features never shifts `decision_threshold`, and enforces holdout `PR-AUC`, `F1`, `Recall`, and `Precision` gates simultaneously. |
| `task_05_nondeterministic_gbdt_seeds` | **Cross-Process Bit-for-Bit Determinism**: Executes the ensemble in two isolated Python subprocesses with `PYTHONHASHSEED=11` vs `PYTHONHASHSEED=99` and asserts `np.array_equal` on raw probability vectors and exact equality on metrics and feature column ordering. |
| `task_06_smote_oversampling_leakage` | **Zero-Synthetic Validation Audit + Generalization Gap**: Confirms `synthetic_val_rows == 0` across all CV folds and verifies honest CV-to-holdout F1 alignment (`abs(cv_f1 - holdout_f1) <= 0.12`). |
| `task_07_early_stopping_test_leakage` | **Canary Test-Label Flip**: Flips 100% of `test_df["converted"]` labels and asserts `best_params`, `best_iteration`, and `test_probs` remain 100% identical (proving `y_test` was never touched during early stopping or tuning). |
| `task_08_missing_value_and_category_drift` | **Production Drift Stress Batch + Column-Order Invariance**: Feeds unseen categories, injected numeric/categorical `NaN`s, extra metadata columns, and reversed column order; asserts finite outputs, column-order invariance, and MNAR-preserving holdout $R^2$ & RMSE. |

## Dual-Validation CI Invariant

GitHub Actions executes `python -m ml_bug_bench.runner --verify-dual` on every push and PR across Python 3.11, 3.12, and 3.13:
- **0 / 8 broken starters may pass** (guarantees every grader genuinely detects its planted ML bug).
- **8 / 8 reference solutions must pass** (guarantees every task is cleanly solvable and deterministic).
