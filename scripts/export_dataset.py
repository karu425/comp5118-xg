import argparse
import csv
import json
from pathlib import Path
from subprocess import check_output

from xg_project.dataset import extract_dataset, load_match_ids
from xg_project.splits import split_match_ids


DATA_ROOT = Path(r"C:\statsbomb-data\data")
OUTPUT_DIR = Path("data/processed")
SEED = 42

COLUMNS = [
    "shot_id",
    "match_id",
    "team",
    "player",
    "x",
    "y",
    "goal",
    "outcome",
    "statsbomb_xg",
    "distance",
    "angle",
    "key_pass_id",
    "pass_height",
    "pass_cross",
    "pass_cutback",
    "pass_through_ball",
    "pass_end_x",
    "pass_end_y",
    "pass_to_shot_seconds",
    "body_part",
    "shot_type",
    "technique",
    "first_time",
    "play_pattern",
    "under_pressure",
    "has_freeze_frame",
    "nearest_defender_distance",
    "nearby_defenders",
    "goalkeeper_distance",
    "shooting_lane_defenders",
    "goalkeeper_depth",
    "goalkeeper_lateral_offset",
    "goalpost_cone_defenders",
]


def write_csv(path, shots):
    """Write shot records using a consistent column order."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()

        for shot in shots:
            writer.writerow({
                column: shot.get(column)
                for column in COLUMNS
            })


def main(data_root=None, output_dir=None):
    data_root = DATA_ROOT if data_root is None else data_root
    output_dir = OUTPUT_DIR if output_dir is None else output_dir
    source_revision = check_output(
        ["git", "-C", str(data_root), "rev-parse", "HEAD"], text=True,
    ).strip()
    output_dir.mkdir(parents=True, exist_ok=False)

    pl_ids = load_match_ids(data_root, 2, 27)
    wc_ids = load_match_ids(data_root, 43, 106)

    train_ids, calibration_ids, test_ids = split_match_ids(
        pl_ids, seed=SEED
    )

    partitions = {
        "train": train_ids,
        "calibration": calibration_ids,
        "internal_test": test_ids,
        "external_test": wc_ids,
    }

    for name, ids in partitions.items():
        print(f"\nExporting {name}...")
        shots = extract_dataset(data_root, ids)

        output_path = output_dir / f"{name}.csv"
        write_csv(output_path, shots)

        print(
            f"Saved {len(shots)} shots to {output_path}"
        )

    manifest = {
        "seed": SEED,
        "source": "StatsBomb Open Data",
        "source_git_revision": source_revision,
        "development_competition": {
            "competition_id": 2,
            "season_id": 27,
            "name": "Premier League 2015/16",
        },
        "external_competition": {
            "competition_id": 43,
            "season_id": 106,
            "name": "FIFA World Cup 2022",
        },
        "excluded": ["Penalty shots", "Penalty shootouts"],
        "partitions": partitions,
    }

    manifest_path = output_dir / "split_manifest.json"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print(f"\nSaved split manifest to {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the four match partitions from StatsBomb Open Data.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(args.data_root, args.output_dir)
