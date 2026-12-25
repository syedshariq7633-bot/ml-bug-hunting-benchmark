"""Deterministic daily retail demand time-series dataset generator for Task 02."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_days: int = 900, seed: int = 102) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")

    day_of_week = dates.dayofweek.to_numpy()
    day_of_year = dates.dayofyear.to_numpy()

    temp_c = 18.0 + 11.0 * np.sin(2.0 * np.pi * day_of_year / 365.25) + rng.normal(0.0, 2.5, n_days)
    promo_active = (rng.random(n_days) < 0.18).astype(int)

    # Stationary seasonal + weekly + promo + AR(1) demand process (well-suited for GBDT lags)
    demand = np.zeros(n_days, dtype=float)
    prev = 220.0
    for i in range(n_days):
        weekend_lift = 46.0 if day_of_week[i] >= 5 else 0.0
        seasonal = 34.0 * np.cos(2.0 * np.pi * day_of_year[i] / 365.25)
        baseline = (
            220.0 + weekend_lift + seasonal + 36.0 * promo_active[i] - 1.2 * (temp_c[i] - 18.0)
        )
        val = 0.35 * prev + 0.65 * baseline + rng.normal(0.0, 6.5)
        demand[i] = max(20.0, round(val, 2))
        prev = demand[i]

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "temp_c": temp_c.round(2),
            "promo_active": promo_active,
            "demand": demand,
        }
    )
    # Intentionally shuffle raw CSV row order slightly? Keep chronological so bugs are CV + rolling
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
