from collections import Counter
from pathlib import Path

from xg_project.dataset import extract_dataset, load_match_ids


DATA_ROOT = Path(r"C:\statsbomb-data\data")


def summarize_dataset(name, shots, expected_matches):
    """Print basic dataset and freeze-frame statistics."""

    total_shots = len(shots)
    goals = sum(shot["goal"] for shot in shots)

    unique_shots = len({shot["shot_id"] for shot in shots})
    unique_matches = len({shot["match_id"] for shot in shots})

    print(f"\n===== {name} =====")
    print(f"Matches: {unique_matches}/{expected_matches}")
    print(f"Shots: {total_shots}")
    print(f"Goals: {goals}")
    print(f"Unique shot IDs: {unique_shots}")

    print("\nFreeze-frame coverage:")

    features = [
        "has_freeze_frame",
        "nearest_defender_distance",
        "nearby_defenders",
        "goalkeeper_distance",
        "shooting_lane_defenders",
    ]

    for feature in features:
        if feature == "has_freeze_frame":
            available = sum(
                bool(shot[feature]) for shot in shots
            )
        else:
            available = sum(
                shot[feature] is not None for shot in shots
            )

        percentage = (
            100 * available / total_shots
            if total_shots else 0
        )

        print(
            f"{feature}: {available}/{total_shots} "
            f"({percentage:.1f}%)"
        )

    print("\nShot outcomes:")
    for outcome, count in Counter(
        shot["outcome"] for shot in shots
    ).most_common():
        print(f"  {outcome}: {count}")

    assert unique_shots == total_shots, (
        f"{name}: Duplicate shot IDs found"
    )

    assert unique_matches == expected_matches, (
        f"{name}: Unexpected number of matches"
    )

    assert all(shot["goal"] in (0, 1) for shot in shots)

    print("\nBasic validation: PASSED")


def inspect_feature_quality(name, shots):
    """Inspect feature completeness and basic value ranges."""

    features = [
        "statsbomb_xg",
        "distance",
        "angle",
        "nearest_defender_distance",
        "nearby_defenders",
        "goalkeeper_distance",
        "shooting_lane_defenders",
        "pass_height",
        "pass_cross",
        "body_part",
        "shot_type",
        "technique",
        "first_time",
        "play_pattern",
        "under_pressure",
    ]

    print(f"\n===== {name}: FEATURE QUALITY =====")

    for feature in features:
        values = [shot[feature] for shot in shots]

        missing = sum(value is None for value in values)
        percentage = 100 * missing / len(values)

        print(
            f"{feature:28} "
            f"missing={missing:5} "
            f"({percentage:5.1f}%)"
        )

    print("\nNumerical feature ranges:")

    numeric_features = [
        "statsbomb_xg",
        "distance",
        "angle",
        "nearest_defender_distance",
        "nearby_defenders",
        "goalkeeper_distance",
        "shooting_lane_defenders",
    ]

    for feature in numeric_features:
        values = [
            shot[feature]
            for shot in shots
            if shot[feature] is not None
        ]

        if values:
            print(
                f"{feature:28} "
                f"min={min(values):8.3f} "
                f"max={max(values):8.3f}"
            )


def inspect_unusual_shots(name, shots):
    """Display shots with unusual geometry or missing GK data."""

    print(f"\n===== {name}: UNUSUAL SHOTS =====")

    checks = {
        "Very large shot angle (over 90 degrees)": [
            s for s in shots if s["angle"] > 90
        ],
        "Goalkeeper far from goal (over 30 units)": [
            s for s in shots
            if s["goalkeeper_distance"] is not None
            and s["goalkeeper_distance"] > 30
        ],
        "Missing goalkeeper position": [
            s for s in shots
            if s["goalkeeper_distance"] is None
        ],
        "Near-zero provider xG (below 0.001)": [
            s for s in shots
            if s["statsbomb_xg"] < 0.001
        ],
    }

    for description, selected in checks.items():
        print(f"\n{description}: {len(selected)} shots")

        for shot in selected[:10]:
            print(
                f"  match={shot['match_id']} "
                f"shot={shot['shot_id']} "
                f"location=({shot['x']}, {shot['y']}) "
                f"angle={shot['angle']:.2f} "
                f"gk_distance={shot['goalkeeper_distance']} "
                f"xg={shot['statsbomb_xg']}"
            )


def main():
    pl_ids = load_match_ids(DATA_ROOT, 2, 27)
    wc_ids = load_match_ids(DATA_ROOT, 43, 106)

    print("Processing Premier League matches...")
    pl_shots = extract_dataset(DATA_ROOT, pl_ids)

    print("\nProcessing World Cup matches...")
    wc_shots = extract_dataset(DATA_ROOT, wc_ids)

    summarize_dataset(
        "Premier League 2015/16",
        pl_shots,
        len(pl_ids),
    )

    summarize_dataset(
        "World Cup 2022",
        wc_shots,
        len(wc_ids),
    )

    inspect_feature_quality(
        "Premier League 2015/16",
        pl_shots,
    )

    inspect_feature_quality(
        "World Cup 2022",
        wc_shots,
    )

    inspect_unusual_shots("Premier League", pl_shots)
    inspect_unusual_shots("World Cup", wc_shots)


if __name__ == "__main__":
    main()
