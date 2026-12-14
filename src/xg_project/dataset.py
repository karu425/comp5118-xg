import json

from pathlib import Path
from xg_project.shots import extract_shots


def load_match_ids(data_root, competition_id, season_id):
    """Load match IDs for a specific StatsBomb competition and season."""

    data_root = Path(data_root)

    match_file = (
        data_root
        / "matches"
        / str(competition_id)
        / f"{season_id}.json"
    )

    with match_file.open("r", encoding="utf-8") as file:
        matches = json.load(file)

    return [match["match_id"] for match in matches]


def extract_dataset(data_root, match_ids):
    """Extract and combine shots from multiple StatsBomb matches.

    Args:
        data_root: Path to the StatsBomb data directory.
        match_ids: List of match IDs to process.

    Returns:
        List of shot dictionaries from all selected matches.
    """
    data_root = Path(data_root)
    all_shots = []

    for match_id in match_ids:
        event_file = data_root / "events" / f"{match_id}.json"

        if not event_file.is_file():
            raise FileNotFoundError(
                f"Missing event file: {event_file}"
            )

        shots = extract_shots(event_file)
        all_shots.extend(shots)

        print(
            f"Processed match {match_id}: "
            f"{len(shots)} shots"
        )

    return all_shots


# Features available at or before the shot.
CORE_FEATURES = [
    "distance",
    "angle",
    "body_part",
    "shot_type",
    "technique",
    "first_time",
    "play_pattern",
    "under_pressure",
]

PASSING_FEATURES = [
    "pass_height",
    "pass_cross",
    "pass_cutback",
    "pass_through_ball",
    "pass_end_x",
    "pass_end_y",
    "pass_to_shot_seconds",
]

FREEZE_FRAME_FEATURES = [
    "nearest_defender_distance",
    "nearby_defenders",
    "goalkeeper_distance",
    "shooting_lane_defenders",
]

GOALPOST_FEATURES = [
    "nearest_defender_distance", "nearby_defenders", "goalkeeper_depth",
    "goalkeeper_lateral_offset", "goalpost_cone_defenders",
]

# Never include these as model inputs.
EXCLUDED_FROM_FEATURES = [
    "shot_id",
    "match_id",
    "team",
    "player",
    "goal",
    "outcome",
    "statsbomb_xg",
    "key_pass_id",
    "has_freeze_frame",
]
