from pathlib import Path

import pandas as pd

from xg_project.calibration import calibrate_model
from xg_project.dataset import (
    CORE_FEATURES,
    PASSING_FEATURES,
    FREEZE_FRAME_FEATURES,
)
from xg_project.logistic_model import build_logistic_model


DATA_DIR = Path("data/processed")


def fit_and_calibrate(name, features, train, calibration,
                      C, use_passing=False, use_freeze_frame=False):
    """Train Logistic Regression and calibrate it on separate data."""

    X_train = train[features]
    y_train = train["goal"]

    X_cal = calibration[features]
    y_cal = calibration["goal"]

    # Train only on the training partition.
    model = build_logistic_model(
        use_passing=use_passing,
        use_freeze_frame=use_freeze_frame,
        C=C,
    )

    model.fit(X_train, y_train)

    # Fit Platt calibration on the calibration partition.
    calibrated_model = calibrate_model(
        model,
        X_cal,
        y_cal,
    )

    # Inspect how calibration changes predicted probabilities.
    raw_probabilities = model.predict_proba(X_cal)[:, 1]
    calibrated_probabilities = (
        calibrated_model.predict_proba(X_cal)[:, 1]
    )

    print(f"\n===== {name} =====")
    print("Regularization C:", C)
    print("Training shots:", len(X_train))
    print("Calibration shots:", len(X_cal))

    print("\nFirst 5 calibration examples:")
    for raw, calibrated in zip(
        raw_probabilities[:5],
        calibrated_probabilities[:5],
    ):
        print(
            f"Raw: {raw:.4f} | "
            f"Calibrated: {calibrated:.4f}"
        )

    return model, calibrated_model


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    calibration = pd.read_csv(DATA_DIR / "calibration.csv")

    fit_and_calibrate(
        "LR-1: Core",
        CORE_FEATURES,
        train,
        calibration,
        C=1.0,
    )

    fit_and_calibrate(
        "LR-2: Core + Passing",
        CORE_FEATURES + PASSING_FEATURES,
        train,
        calibration,
        C=0.1,
        use_passing=True,
    )

    fit_and_calibrate(
        "LR-3: Core + Passing + Freeze Frame",
        CORE_FEATURES + PASSING_FEATURES + FREEZE_FRAME_FEATURES,
        train,
        calibration,
        C=0.1,
        use_passing=True,
        use_freeze_frame=True,
    )


if __name__ == "__main__":
    main()
