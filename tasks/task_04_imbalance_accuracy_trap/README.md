# Task 04: Class-Imbalance Evaluation Trap (Accuracy Paradox vs. PR-AUC / F1)

- **Stack:** `LightGBM`, `scikit-learn`, `pandas`, `numpy`
- **Difficulty:** Medium
- **Bug Class:** Imbalanced Metric Selection (`accuracy` vs `PR-AUC` / `F1`) + Uncalibrated Decision Threshold

## Problem Statement

A payment fraud detection model (`starter/pipeline.py`) evaluates on a 1.8% fraud-rate dataset and reports **98.2% accuracy**, passing the team's naive dashboard check while missing the vast majority of real fraudulent transactions in production.

## Your Objective

Fix `train_fraud_detector(df, random_state=42)` so that:

1. Primary evaluation tracks **PR-AUC** (`average_precision_score`) and **F1**, never `accuracy`.
2. Training accounts for severe class imbalance (`class_weight="balanced"` or `scale_pos_weight`).
3. The binary decision threshold is tuned strictly on a separate **validation** split (never on the final test set!) to maximize F1.
4. On the untouched holdout test set, performance meets `pr_auc >= 0.70`, `f1 >= 0.62`, `recall >= 0.60`, and `precision >= 0.55`.

## Running the Grader

```bash
pytest -v
BENCH_TARGET=solution pytest -v
```
