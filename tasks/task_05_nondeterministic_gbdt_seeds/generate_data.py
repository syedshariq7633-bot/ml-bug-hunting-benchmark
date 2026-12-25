"""Deterministic synthetic SaaS churn dataset generator for Task 05."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 2200, seed: int = 105) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 60, size=n_samples)
    monthly_spend = rng.lognormal(mean=5.3, sigma=0.65, size=n_samples)
    weekly_active_seats = rng.poisson(lam=14, size=n_samples)
    support_tickets_30d = rng.poisson(lam=1.8, size=n_samples)
    nps_score = np.clip(rng.normal(loc=35, scale=28, size=n_samples), -100, 100)
    failed_payments = rng.poisson(lam=0.35, size=n_samples)
    api_calls_change_pct = rng.normal(loc=0.05, scale=0.35, size=n_samples)
    contract_annual = (rng.random(n_samples) < 0.48).astype(int)

    logits = (
        -0.6
        - 0.045 * tenure_months
        - 0.09 * weekly_active_seats
        + 0.42 * support_tickets_30d
        - 0.024 * nps_score
        + 0.95 * failed_payments
        - 2.1 * api_calls_change_pct
        - 1.15 * contract_annual
        + rng.normal(0.0, 0.7, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    churn = rng.binomial(1, probs, size=n_samples)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend.round(2),
            "weekly_active_seats": weekly_active_seats,
            "support_tickets_30d": support_tickets_30d,
            "nps_score": nps_score.round(1),
            "failed_payments": failed_payments,
            "api_calls_change_pct": api_calls_change_pct.round(4),
            "contract_annual": contract_annual,
            "churn": churn,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} accounts to {out_path} (churn rate={df['churn'].mean():.3f})")


if __name__ == "__main__":
    main()
