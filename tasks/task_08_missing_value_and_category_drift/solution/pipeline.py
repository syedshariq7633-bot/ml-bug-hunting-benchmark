"""REFERENCE SOLUTION — Task 08: Stateful ColumnTransformer Pipeline Resilient to Drift & MNAR NaNs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_COLS = [
    "vehicle_age",
    "driver_age",
    "annual_mileage_k",
    "prior_inspection_score",
]
CATEGORICAL_COLS = ["region", "policy_tier", "vehicle_class"]
FEATURE_COLS = [*NUMERIC_COLS, *CATEGORICAL_COLS]
TARGET_COL = "claim_cost"


def fit_and_build_predictor(train_df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    x_train = train_df[FEATURE_COLS].copy()
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median", add_indicator=True),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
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
            (
                "regressor",
                LGBMRegressor(
                    n_estimators=180,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=random_state,
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=1,
                    verbosity=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    def predict_fn(inference_df: pd.DataFrame) -> np.ndarray:
        # Strictly select canonical schema columns so extra or reordered columns never break inference
        x_new = inference_df.loc[:, FEATURE_COLS].copy()
        return np.asarray(pipeline.predict(x_new), dtype=float)

    return {
        "pipeline": pipeline,
        "predict_fn": predict_fn,
    }
