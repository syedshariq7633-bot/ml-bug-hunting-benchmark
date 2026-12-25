"""Deterministic ad conversion probability dataset generator for Task 07."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 2400, seed: int = 107) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    bid_price = rng.lognormal(mean=0.4, sigma=0.5, size=n_samples)
    historical_ctr = np.clip(rng.beta(2.0, 12.0, size=n_samples), 0.001, 0.8)
    page_relevance = np.clip(rng.normal(loc=0.55, scale=0.22, size=n_samples), 0.0, 1.0)
    user_session_depth = rng.poisson(lam=4.0, size=n_samples)
    ad_position = rng.integers(1, 8, size=n_samples)
    is_mobile = (rng.random(n_samples) < 0.62).astype(int)
    time_since_last_click_min = rng.exponential(scale=45.0, size=n_samples)

    logits = (
        -5.6
        + 1.05 * bid_price
        + 16.0 * historical_ctr
        + 7.4 * page_relevance
        + 0.55 * user_session_depth
        - 0.78 * ad_position
        - 0.55 * is_mobile
        - 0.028 * np.clip(time_since_last_click_min, 0, 180)
        + rng.normal(0.0, 0.25, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    converted = rng.binomial(1, probs, size=n_samples)

    return pd.DataFrame(
        {
            "bid_price": bid_price.round(4),
            "historical_ctr": historical_ctr.round(4),
            "page_relevance": page_relevance.round(4),
            "user_session_depth": user_session_depth,
            "ad_position": ad_position,
            "is_mobile": is_mobile,
            "time_since_last_click_min": time_since_last_click_min.round(2),
            "converted": converted,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} impressions to {out_path} (conv rate={df['converted'].mean():.3f})")


if __name__ == "__main__":
    main()
