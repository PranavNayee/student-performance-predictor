"""Generate a synthetic student performance dataset.

    python generate_data.py              # 300 students -> data.csv
    python generate_data.py --rows 60    # the original small dataset
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study_hours = np.clip(rng.normal(3.5, 1.5, n), 0.5, 8).round(1)
    attendance = np.clip(rng.normal(75, 14, n), 35, 100).round(0)
    previous_score = np.clip(rng.normal(60, 16, n), 20, 100).round(0)

    # Pass probability rises with study hours, attendance and previous score (+ random noise)
    z = (
        0.6 * (study_hours - 3.5)
        + 0.05 * (attendance - 70)
        + 0.07 * (previous_score - 55)
        + rng.normal(0, 0.8, n)
    )
    result = np.where(z > 0, "Pass", "Fail")

    return pd.DataFrame(
        {
            "Student_ID": [f"S{i:03d}" for i in range(1, n + 1)],
            "Study_Hours": study_hours,
            "Attendance": attendance.astype(int),
            "Previous_Score": previous_score.astype(int),
            "Result": result,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=300, help="number of students (default 300)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data.csv")
    args = parser.parse_args()
    if args.rows < 20:
        parser.error("--rows must be at least 20")

    data = generate(args.rows, args.seed)
    data.to_csv(args.out, index=False)
    print(f"Wrote {len(data)} rows to {args.out}")
    print(data["Result"].value_counts().to_string())
