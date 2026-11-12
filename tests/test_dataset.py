import json
import pytest

from xg_project.dataset import extract_dataset
from xg_project.dataset import extract_dataset, load_match_ids

def test_extract_multiple_matches(tmp_path):
    """Combine shots from two match files."""

    events_dir = tmp_path / "events"
    events_dir.mkdir()

    for match_id in [100, 200]:
        events = [
            {
                "id": f"shot-{match_id}",
                "type": {"name": "Shot"},
                "location": [100, 40],
                "shot": {
                    "type": {"name": "Open Play"},
                    "outcome": {"name": "Goal"}
                }
            }
        ]

        file_path = events_dir / f"{match_id}.json"
        file_path.write_text(
            json.dumps(events),
            encoding="utf-8"
        )

    shots = extract_dataset(tmp_path, [100, 200])

    assert len(shots) == 2
    assert len({s["shot_id"] for s in shots}) == 2
    assert {s["match_id"] for s in shots} == {"100", "200"}


def test_missing_match_file(tmp_path):
    """Missing event files should produce a clear error."""

    with pytest.raises(FileNotFoundError):
        extract_dataset(tmp_path, [999])


def test_load_match_ids(tmp_path):
    """Load match IDs from competition metadata."""

    match_dir = tmp_path / "matches" / "2"
    match_dir.mkdir(parents=True)

    matches = [
        {"match_id": 100},
        {"match_id": 200},
        {"match_id": 300}
    ]

    match_file = match_dir / "27.json"
    match_file.write_text(
        json.dumps(matches),
        encoding="utf-8"
    )

    result = load_match_ids(tmp_path, 2, 27)

    assert result == [100, 200, 300]
