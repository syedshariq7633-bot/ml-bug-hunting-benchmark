"""Deterministic industrial equipment failure dataset (~5% positive rate) for Task 06."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 2400, seed: int = 106) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    vibration_rms = rng.gamma(shape=3.0, scale=1.4, size=n_samples)
    bearing_temp_c = rng.normal(loc=68.0, scale=11.0, size=n_samples)
    oil_pressure_psi = rng.normal(loc=44.0, scale=7.5, size=n_samples)
    rpm_variance = rng.exponential(scale=16.0, size=n_samples)
    operating_hours = rng.uniform(100, 9000, size=n_samples)
    voltage_ripple = rng.exponential(scale=0.8, size=n_samples)

    logits = (
        -11.4
        + 0.85 * vibration_rms
        + 0.16 * (bearing_temp_c - 65.0)
        - 0.18 * (oil_pressure_psi - 44.0)
        + 0.095 * rpm_variance
        + 0.00035 * operating_hours
        + 1.15 * voltage_ripple
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    failure = rng.binomial(1, probs, size=n_samples)

    return pd.DataFrame(
        {
            "row_id": np.arange(n_samples),
            "vibration_rms": vibration_rms.round(4),
            "bearing_temp_c": bearing_temp_c.round(2),
            "oil_pressure_psi": oil_pressure_psi.round(2),
            "rpm_variance": rpm_variance.round(3),
            "operating_hours": operating_hours.round(1),
            "voltage_ripple": voltage_ripple.round(4),
            "failure": failure,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} sensor rows to {out_path} (failure rate={df['failure'].mean():.4f})")


if __name__ == "__main__":
    main()
