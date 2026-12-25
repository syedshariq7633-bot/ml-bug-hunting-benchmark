"""Deterministic grouped multi-visit clinical readmission dataset generator for Task 03."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_patients: int = 340, seed: int = 103) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for pid in range(1, n_patients + 1):
        patient_code = f"PAT-{pid:04d}"
        n_visits = int(rng.integers(4, 8))
        age = int(rng.integers(24, 86))
        baseline_bmi = float(np.clip(rng.normal(27.5, 5.2), 17.0, 46.0))
        patient_latent_risk = float(rng.normal(0.0, 0.75))

        for visit_num in range(1, n_visits + 1):
            heart_rate = float(np.clip(rng.normal(76 + 8 * patient_latent_risk, 10.0), 48, 145))
            systolic_bp = float(np.clip(rng.normal(124 + 12 * patient_latent_risk, 15.0), 85, 200))
            glucose = float(np.clip(rng.normal(105 + 24 * patient_latent_risk, 22.0), 65, 310))
            lab_crp = float(
                np.clip(rng.exponential(scale=4.5 + max(0.0, 4.0 * patient_latent_risk)), 0.2, 60.0)
            )
            length_of_stay = int(rng.integers(1, 14))

            logit = (
                -4.1
                + 0.025 * (age - 50)
                + 0.032 * (heart_rate - 75)
                + 0.020 * (systolic_bp - 120)
                + 0.018 * (glucose - 100)
                + 0.14 * lab_crp
                + 0.11 * length_of_stay
                + 0.45 * patient_latent_risk
                + rng.normal(0.0, 0.55)
            )
            prob = 1.0 / (1.0 + np.exp(-logit))
            readmitted = int(rng.binomial(1, prob))

            rows.append(
                {
                    "patient_id": patient_code,
                    "visit_num": visit_num,
                    "age": age,
                    "baseline_bmi": round(baseline_bmi, 2),
                    "heart_rate": round(heart_rate, 1),
                    "systolic_bp": round(systolic_bp, 1),
                    "glucose": round(glucose, 1),
                    "lab_crp": round(lab_crp, 2),
                    "length_of_stay": length_of_stay,
                    "readmitted": readmitted,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    out_path = Path(__file__).resolve().parent / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(
        f"Wrote {len(df)} visits across {df['patient_id'].nunique()} patients "
        f"(readmit rate={df['readmitted'].mean():.3f})"
    )


if __name__ == "__main__":
    main()
