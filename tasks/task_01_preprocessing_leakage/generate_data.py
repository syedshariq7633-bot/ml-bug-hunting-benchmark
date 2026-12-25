"""Deterministic synthetic credit default dataset generator for Task 01."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEGMENTS = ["prime", "near_prime", "subprime", "thin_file", "new_to_credit"]
SEGMENT_EFFECT = {
    "prime": -1.1,
    "near_prime": -0.2,
    "subprime": 1.0,
    "thin_file": 0.45,
    "new_to_credit": 0.35,
}


def generate_dataset(n_samples: int = 1800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    segments = rng.choice(SEGMENTS, size=n_samples, p=[0.28, 0.25, 0.22, 0.15, 0.10])
    income = rng.lognormal(mean=10.8, sigma=0.45, size=n_samples).round(2)
    debt_ratio = np.clip(rng.normal(loc=0.36, scale=0.14, size=n_samples), 0.02, 0.95).round(4)
    credit_age_months = rng.integers(6, 240, size=n_samples)
    utilization = np.clip(rng.beta(2.2, 3.0, size=n_samples), 0.0, 1.0).round(4)
    delinquencies = rng.poisson(lam=0.45, size=n_samples)

    seg_shift = np.array([SEGMENT_EFFECT[s] for s in segments])
    logits = (
        -2.2
        + seg_shift
        - 0.000018 * (income - 55000.0)
        + 3.4 * debt_ratio
        + 2.1 * utilization
        + 0.75 * delinquencies
        - 0.008 * credit_age_months
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    default = rng.binomial(1, probs, size=n_samples)

    df = pd.DataFrame(
        {
            "income": income,
            "debt_ratio": debt_ratio,
            "credit_age_months": credit_age_months,
            "utilization": utilization,
            "delinquencies": delinquencies,
            "segment": segments,
            "default": default,
        }
    )

    # Inject realistic missing values (~7%)
    miss_income = rng.random(n_samples) < 0.07
    miss_util = rng.random(n_samples) < 0.07
    df.loc[miss_income, "income"] = np.nan
    df.loc[miss_util, "utilization"] = np.nan
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path} (default rate={df['default'].mean():.3f})")


if __name__ == "__main__":
    main()
