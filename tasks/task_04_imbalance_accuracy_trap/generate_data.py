"""Deterministic imbalanced card-fraud dataset generator (~1.8% fraud rate) for Task 04."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 4500, seed: int = 104) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Realistic 2.2% fraud mixture: distinct anomaly signatures with overlap/noise
    is_fraud = (rng.random(n_samples) < 0.022).astype(int)
    n_fraud = int(is_fraud.sum())
    n_legit = n_samples - n_fraud

    amount = np.empty(n_samples)
    tx_velocity_1h = np.empty(n_samples, dtype=int)
    geo_distance_km = np.empty(n_samples)
    device_age_days = np.empty(n_samples)
    merchant_risk = np.empty(n_samples)
    is_night_tx = np.empty(n_samples, dtype=int)
    cvv_mismatch = np.empty(n_samples, dtype=int)

    legit_mask = is_fraud == 0
    fraud_mask = is_fraud == 1

    amount[legit_mask] = rng.lognormal(mean=3.8, sigma=0.95, size=n_legit)
    amount[fraud_mask] = rng.lognormal(mean=5.6, sigma=0.85, size=n_fraud)

    tx_velocity_1h[legit_mask] = rng.poisson(lam=1.2, size=n_legit)
    tx_velocity_1h[fraud_mask] = rng.poisson(lam=4.8, size=n_fraud)

    geo_distance_km[legit_mask] = rng.exponential(scale=18.0, size=n_legit)
    geo_distance_km[fraud_mask] = rng.exponential(scale=165.0, size=n_fraud)

    device_age_days[legit_mask] = rng.exponential(scale=190.0, size=n_legit)
    device_age_days[fraud_mask] = rng.exponential(scale=28.0, size=n_fraud)

    merchant_risk[legit_mask] = np.clip(rng.beta(1.5, 6.5, size=n_legit), 0.0, 1.0)
    merchant_risk[fraud_mask] = np.clip(rng.beta(4.5, 2.2, size=n_fraud), 0.0, 1.0)

    is_night_tx[legit_mask] = (rng.random(n_legit) < 0.14).astype(int)
    is_night_tx[fraud_mask] = (rng.random(n_fraud) < 0.58).astype(int)

    cvv_mismatch[legit_mask] = (rng.random(n_legit) < 0.015).astype(int)
    cvv_mismatch[fraud_mask] = (rng.random(n_fraud) < 0.42).astype(int)

    return pd.DataFrame(
        {
            "amount": amount.round(2),
            "tx_velocity_1h": tx_velocity_1h,
            "geo_distance_km": geo_distance_km.round(2),
            "device_age_days": device_age_days.round(1),
            "merchant_risk": merchant_risk.round(4),
            "is_night_tx": is_night_tx,
            "cvv_mismatch": cvv_mismatch,
            "is_fraud": is_fraud,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} txns to {out_path} (fraud rate={df['is_fraud'].mean():.4f})")


if __name__ == "__main__":
    main()
