
import numpy as np
import pandas as pd

from xg_project.calibration import calibrate_model
from xg_project.logistic_model import build_logistic_model


def test_platt_calibration():
    """A calibrated classifier should return valid probabilities."""

    rng = np.random.default_rng(42)

    data = pd.DataFrame({
        "distance": rng.uniform(5, 35, 100),
        "angle": rng.uniform(10, 80, 100),
        "body_part": ["Right Foot"] * 100,
        "shot_type": ["Open Play"] * 100,
        "technique": ["Normal"] * 100,
        "play_pattern": ["Regular Play"] * 100,
        "first_time": [False] * 100,
        "under_pressure": [False] * 100,
    })

    labels = np.array([0] * 80 + [1] * 20)

    train_data = data.iloc[:60]
    train_labels = labels[:60]

    calibration_data = data.iloc[60:]
    calibration_labels = labels[60:]

    # Ensure training includes examples of both classes.
    train_labels = np.array([0] * 45 + [1] * 15)
    calibration_labels = np.array([0] * 35 + [1] * 5)

    model = build_logistic_model()
    model.fit(train_data, train_labels)

    calibrated = calibrate_model(
        model,
        calibration_data,
        calibration_labels,
    )

    predictions = calibrated.predict_proba(calibration_data)[:, 1]

    assert len(predictions) == len(calibration_data)
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)
