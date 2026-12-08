import pandas as pd

from xg_project.preprocessing import build_core_preprocessor, build_full_preprocessor
from xg_project.preprocessing import build_passing_preprocessor


def test_core_preprocessing():
    """Core preprocessing converts shot features into numeric data."""
    """This test checks that the preprocessor can successfully transform two shot records into numerical features."""

    data = pd.DataFrame([
        {
            "distance": 12.5,
            "angle": 36.8,
            "body_part": "Right Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "Regular Play",
            "first_time": False,
            "under_pressure": True,
        },
        {
            "distance": 24.2,
            "angle": 18.4,
            "body_part": "Left Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "From Corner",
            "first_time": True,
            "under_pressure": False,
        },
    ])

    preprocessor = build_core_preprocessor()

    transformed = preprocessor.fit_transform(data)

    assert transformed.shape[0] == 2
    assert transformed.shape[1] > 2


def test_passing_preprocessing_with_missing_values():
    data = pd.DataFrame([
        {
            "distance": 12.0,
            "angle": 32.0,
            "body_part": "Right Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "Regular Play",
            "first_time": False,
            "under_pressure": False,
            "pass_height": "Ground Pass",
            "pass_cross": False,
            "pass_cutback": False,
            "pass_through_ball": True,
            "pass_end_x": 104.0,
            "pass_end_y": 39.0,
            "pass_to_shot_seconds": 0.8,
        },
        {
            "distance": 22.0,
            "angle": 17.0,
            "body_part": "Head",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "From Corner",
            "first_time": True,
            "under_pressure": False,
            "pass_height": None,
            "pass_cross": None,
            "pass_cutback": None,
            "pass_through_ball": None,
            "pass_end_x": None,
            "pass_end_y": None,
            "pass_to_shot_seconds": None,
        },
    ])

    result = build_passing_preprocessor().fit_transform(data)

    assert result.shape[0] == 2
    assert result.shape[1] > 5


def test_full_preprocessing_with_freeze_frame():
    data = pd.DataFrame([
        {
            "distance": 12.0,
            "angle": 32.0,
            "body_part": "Right Foot",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "Regular Play",
            "first_time": False,
            "under_pressure": False,
            "pass_height": "Ground Pass",
            "pass_cross": False,
            "pass_cutback": True,
            "pass_through_ball": False,
            "pass_end_x": 104.0,
            "pass_end_y": 39.0,
            "pass_to_shot_seconds": 0.8,
            "nearest_defender_distance": 2.5,
            "nearby_defenders": 3,
            "goalkeeper_distance": 4.2,
            "shooting_lane_defenders": 2,
        },
        {
            "distance": 22.0,
            "angle": 17.0,
            "body_part": "Head",
            "shot_type": "Open Play",
            "technique": "Normal",
            "play_pattern": "From Corner",
            "first_time": True,
            "under_pressure": False,
            "pass_height": None,
            "pass_cross": None,
            "pass_cutback": None,
            "pass_through_ball": None,
            "pass_end_x": None,
            "pass_end_y": None,
            "pass_to_shot_seconds": None,
            "nearest_defender_distance": 5.1,
            "nearby_defenders": 1,
            "goalkeeper_distance": None,
            "shooting_lane_defenders": 0,
        },
    ])

    result = build_full_preprocessor().fit_transform(data)

    assert result.shape[0] == 2
    assert result.shape[1] > 9
