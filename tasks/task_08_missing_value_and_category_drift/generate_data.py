"""Deterministic insurance claim severity dataset with informative MNAR missingness for Task 08."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["northeast", "midwest", "south", "west"]
POLICY_TIERS = ["basic", "standard", "premium"]
VEHICLE_CLASSES = ["sedan", "suv", "truck", "luxury"]

REGION_COST = {"northeast": 1200.0, "midwest": -400.0, "south": 300.0, "west": 950.0}
TIER_COST = {"basic": -300.0, "standard": 250.0, "premium": 1100.0}
VEH_COST = {"sedan": 0.0, "suv": 1150.0, "truck": 1650.0, "luxury": 3200.0}


def generate_dataset(n_samples: int = 2200, seed: int = 108) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    regions = rng.choice(REGIONS, size=n_samples, p=[0.25, 0.25, 0.28, 0.22])
    tiers = rng.choice(POLICY_TIERS, size=n_samples, p=[0.30, 0.45, 0.25])
    vehicles = rng.choice(VEHICLE_CLASSES, size=n_samples, p=[0.42, 0.30, 0.18, 0.10])

    vehicle_age = rng.integers(0, 16, size=n_samples)
    driver_age = rng.integers(19, 78, size=n_samples)
    annual_mileage_k = np.clip(rng.normal(14.0, 5.0, size=n_samples), 2.0, 40.0)
    prior_inspection_score = np.clip(rng.normal(72.0, 14.0, size=n_samples), 15.0, 100.0)

    # Informative missingness (MNAR): uninspected vehicles carry substantially higher claim severity
    missing_inspection = rng.random(n_samples) < 0.22

    reg_eff = np.array([REGION_COST[r] for r in regions])
    tier_eff = np.array([TIER_COST[t] for t in tiers])
    veh_eff = np.array([VEH_COST[v] for v in vehicles])

    claim_cost = (
        4200.0
        + reg_eff
        + tier_eff
        + veh_eff
        - 145.0 * vehicle_age
        - 22.0 * (driver_age - 35)
        + 115.0 * annual_mileage_k
        - 42.0 * np.where(missing_inspection, 72.0, prior_inspection_score)
        + np.where(missing_inspection, 4800.0, 0.0)
        + rng.normal(0.0, 620.0, size=n_samples)
    )
    claim_cost = np.clip(claim_cost, 300.0, 28000.0).round(2)

    df = pd.DataFrame(
        {
            "region": regions,
            "policy_tier": tiers,
            "vehicle_class": vehicles,
            "vehicle_age": vehicle_age,
            "driver_age": driver_age,
            "annual_mileage_k": annual_mileage_k.round(2),
            "prior_inspection_score": np.where(
                missing_inspection, np.nan, prior_inspection_score.round(2)
            ),
            "claim_cost": claim_cost,
        }
    )
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} claims to {out_path} (mean cost=${df['claim_cost'].mean():.2f})")


if __name__ == "__main__":
    main()
