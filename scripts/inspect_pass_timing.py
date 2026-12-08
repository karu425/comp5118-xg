
from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/processed")

FILES = [
    "train",
    "calibration",
    "internal_test",
    "external_test",
]


def main():
    for name in FILES:
        df = pd.read_csv(DATA_DIR / f"{name}.csv")

        linked = df["pass_end_x"].notna()
        timing_available = df["pass_to_shot_seconds"].notna()

        linked_without_timing = (
            linked & ~timing_available
        ).sum()

        valid_times = df.loc[
            timing_available,
            "pass_to_shot_seconds"
        ]

        print(f"\n===== {name} =====")
        print("Total shots:", len(df))
        print("Linked passes:", linked.sum())
        print(
            "Linked passes without timing:",
            linked_without_timing
        )

        print(
            "Timing availability among linked passes:",
            f"{100 * timing_available[linked].mean():.1f}%"
        )

        print("Minimum time:", round(valid_times.min(), 3))
        print("Median time:", round(valid_times.median(), 3))
        print("Maximum time:", round(valid_times.max(), 3))


if __name__ == "__main__":
    main()
