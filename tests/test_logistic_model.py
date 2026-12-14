
import numpy as np
import pandas as pd

from xg_project.dataset import CORE_FEATURES, FREEZE_FRAME_FEATURES
from xg_project.logistic_model import build_logistic_model


def test_logistic_model_training():
    """Train a basic model and check its probabilities."""

    data = pd.DataFrame([
        {
            "distance": 5.0,
            "angle": 60.0,
            "body_part": "Right Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "Regular Play",
            "first_time": False,
            "under_pressure": False,
        },
        {
            "distance": 30.0,
            "angle": 10.0,
            "body_part": "Left Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "Regular Play",
            "first_time": True,
            "under_pressure": True,
        },
        {
            "distance": 8.0,
            "angle": 48.0,
            "body_part": "Head",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "From Corner",
            "first_time": False,
            "under_pressure": False,
        },
        {
            "distance": 26.0,
            "angle": 13.0,
            "body_part": "Right Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "From Corner",
            "first_time": False,
            "under_pressure": True,
        },
    ])

    labels = [1, 0, 1, 0]

    model = build_logistic_model()
    model.fit(data, labels)

    probabilities = model.predict_proba(data)[:, 1]

    assert len(probabilities) == 4
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_logistic_regularization_parameter():
    """Check that Logistic Regression uses the requested C value."""

    model = build_logistic_model(
        use_passing=True,
        C=0.1,
    )

    classifier = model.named_steps["classifier"]

    assert classifier.C == 0.1


def test_freeze_frame_model_trains_without_passing_columns():
    shots = pd.DataFrame({name: [1, 2, 3, 4] for name in CORE_FEATURES + FREEZE_FRAME_FEATURES})
    model = build_logistic_model(use_freeze_frame=True)
    model.fit(shots, [0, 1, 0, 1])

    probabilities = model.predict_proba(shots)[:, 1]
    assert len(probabilities) == len(shots)
    assert np.all(np.isfinite(probabilities))
