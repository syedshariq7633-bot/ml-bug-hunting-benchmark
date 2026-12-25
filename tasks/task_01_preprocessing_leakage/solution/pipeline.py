"""REFERENCE SOLUTION — Task 01: Leak-Free sklearn Pipeline Fitted Strictly on Train Split."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

NUMERIC_COLS = [
    "income",
    "debt_ratio",
    "credit_age_months",
    "utilization",
    "delinquencies",
]
CATEGORICAL_COLS = ["segment"]
FEATURE_COLS = [*NUMERIC_COLS, *CATEGORICAL_COLS]
TARGET_COL = "default"


def train_and_evaluate(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    work = df.copy()
    x_df = work[FEATURE_COLS]
    y = work[TARGET_COL].to_numpy()
    idx = np.arange(len(work))

    # Split FIRST before fitting any imputer, scaler, or target encoder
    x_train, x_test, y_train, y_test, train_idx, test_idx = train_test_split(
        x_df,
        y,
        idx,
        test_size=0.25,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "target_enc",
                            TargetEncoder(
                                smooth="auto",
                                target_type="binary",
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    pipeline.fit(x_train, y_train)

    test_probs = pipeline.predict_proba(x_test)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probs)),
        "log_loss": float(log_loss(y_test, test_probs)),
    }

    def predict_proba_fn(new_df: pd.DataFrame) -> np.ndarray:
        return pipeline.predict_proba(new_df[FEATURE_COLS])[:, 1]

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "split_indices": {"train": train_idx.tolist(), "test": test_idx.tolist()},
        "predict_proba_fn": predict_proba_fn,
    }
