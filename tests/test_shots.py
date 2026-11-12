import pytest
import json

from xg_project.shots import extract_shots
from xg_project.shots import calculate_shot_geometry
from xg_project.shots import calculate_nearest_defender_distance
from xg_project.shots import count_nearby_defenders
from xg_project.shots import calculate_goalkeeper_distance
from xg_project.shots import count_defenders_in_shooting_lane


def test_shot_distance():
    """A shot 12 units directly in front of goal."""
    distance, angle = calculate_shot_geometry(108, 40)

    assert distance == pytest.approx(12.0)


def test_shot_angle():
    """Check the opening angle directly in front of goal."""
    distance, angle = calculate_shot_geometry(108, 40)

    assert angle == pytest.approx(36.86989764584402)


def test_shot_closer_to_goal():
    """Closer central shots should have a wider angle."""
    far_distance, far_angle = calculate_shot_geometry(90, 40)
    near_distance, near_angle = calculate_shot_geometry(110, 40)

    assert near_distance < far_distance
    assert near_angle > far_angle


def test_nearest_defender_distance():
    """Find the closest opponent while excluding teammates and GK."""

    freeze_frame = [
        {
            "location": [103, 44],
            "teammate": False,
            "position": {"name": "Left Back"}
        },
        {
            "location": [101, 40],
            "teammate": True,
            "position": {"name": "Center Forward"}
        },
        {
            "location": [102, 40],
            "teammate": False,
            "position": {"name": "Goalkeeper"}
        }
    ]

    distance = calculate_nearest_defender_distance(
        100, 40, freeze_frame
    )

    assert distance == pytest.approx(5.0)


def test_missing_freeze_frame():
    """Missing freeze frames should not imply zero distance."""

    assert calculate_nearest_defender_distance(
        100, 40, None
    ) is None

    assert calculate_nearest_defender_distance(
        100, 40, []
    ) is None



def test_count_nearby_defenders():
    freeze_frame = [
        {
            "location": [103, 44],
            "teammate": False,
            "position": {"name": "Left Back"}
        },
        {
            "location": [106, 40],
            "teammate": False,
            "position": {"name": "Center Back"}
        },
        {
            "location": [115, 40],
            "teammate": False,
            "position": {"name": "Right Back"}
        },
        {
            "location": [102, 40],
            "teammate": True,
            "position": {"name": "Forward"}
        },
        {
            "location": [104, 40],
            "teammate": False,
            "position": {"name": "Goalkeeper"}
        }
    ]

    result = count_nearby_defenders(
        100, 40, freeze_frame, radius=10
    )

    assert result == 2


def test_nearby_defenders_missing_frame():
    assert count_nearby_defenders(100, 40, None) is None
    assert count_nearby_defenders(100, 40, []) is None


def test_goalkeeper_distance():
    """Calculate distance from opposing goalkeeper to goal center."""

    freeze_frame = [
        {
            "location": [116, 42],
            "teammate": False,
            "position": {"name": "Goalkeeper"}
        },
        {
            "location": [118, 40],
            "teammate": True,
            "position": {"name": "Goalkeeper"}
        },
        {
            "location": [110, 40],
            "teammate": False,
            "position": {"name": "Center Back"}
        }
    ]

    result = calculate_goalkeeper_distance(freeze_frame)

    assert result == pytest.approx(4.472135955)


def test_missing_goalkeeper():
    """Missing goalkeeper data should return None."""

    freeze_frame = [
        {
            "location": [110, 40],
            "teammate": False,
            "position": {"name": "Center Back"}
        }
    ]

    assert calculate_goalkeeper_distance(freeze_frame) is None
    assert calculate_goalkeeper_distance(None) is None


def test_defenders_in_shooting_lane():
    """Count opponents between the shooter and goal."""

    freeze_frame = [
        # Directly in the shooting lane.
        {
            "location": [105, 40],
            "teammate": False,
            "position": {"name": "Center Back"}
        },
        # Also in the shooting lane.
        {
            "location": [110, 41],
            "teammate": False,
            "position": {"name": "Left Back"}
        },
        # Too far from the shooting line.
        {
            "location": [108, 48],
            "teammate": False,
            "position": {"name": "Right Back"}
        },
        # Behind the shooter.
        {
            "location": [95, 40],
            "teammate": False,
            "position": {"name": "Defender"}
        },
        # Teammate: exclude.
        {
            "location": [108, 40],
            "teammate": True,
            "position": {"name": "Forward"}
        },
        # Goalkeeper: exclude.
        {
            "location": [118, 40],
            "teammate": False,
            "position": {"name": "Goalkeeper"}
        }
    ]

    result = count_defenders_in_shooting_lane(
        100, 40, freeze_frame
    )

    assert result == 2


def test_missing_shooting_lane_frame():
    assert count_defenders_in_shooting_lane(
        100, 40, None
    ) is None

    assert count_defenders_in_shooting_lane(
        100, 40, []
    ) is None



def test_missing_boolean_flags(tmp_path):
    """Missing true-only flags should be treated as False."""

    events = [
        {
            "id": "pass-1",
            "type": {"name": "Pass"},
            "pass": {
                "height": {"name": "Ground Pass"}
            }
        },
        {
            "id": "shot-1",
            "type": {"name": "Shot"},
            "location": [100, 40],
            "shot": {
                "type": {"name": "Open Play"},
                "outcome": {"name": "Saved"},
                "key_pass_id": "pass-1"
            }
        },
        {
            "id": "shot-2",
            "type": {"name": "Shot"},
            "location": [105, 40],
            "shot": {
                "type": {"name": "Open Play"},
                "outcome": {"name": "Goal"}
            }
        }
    ]

    path = tmp_path / "12345.json"
    path.write_text(json.dumps(events), encoding="utf-8")

    shots = extract_shots(path)

    assert len(shots) == 2

    # Missing shot flags become False.
    assert shots[0]["first_time"] is False
    assert shots[0]["under_pressure"] is False

    # Linked pass without cross flag means not a cross.
    assert shots[0]["pass_cross"] is False

    # No linked pass means passing context is unavailable.
    assert shots[1]["pass_height"] is None
    assert shots[1]["pass_cross"] is None
