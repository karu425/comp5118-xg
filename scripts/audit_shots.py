"""Check exported shots against event files and describe missing key passes."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from xg_project.shots import timestamp_to_seconds


def event_type(event):
    return event["type"]["name"]


def no_pass_category(shot, prior):
    """Apply conservative, mutually exclusive event-sequence rules."""
    shot_type = shot["shot"]["type"]["name"]
    if shot_type in {"Free Kick", "Corner"}:
        return "direct_set_piece"
    now = timestamp_to_seconds(shot["timestamp"])
    for event in reversed(prior):
        if event["period"] != shot["period"] or event["possession"] != shot["possession"]:
            break
        elapsed = now - timestamp_to_seconds(event["timestamp"])
        if elapsed > 5:
            break
        if elapsed < 0 or event.get("team") != shot.get("team"):
            continue
        kind = event_type(event)
        if kind == "Pass":
            break
        if kind == "Shot":
            outcome = event.get("shot", {}).get("outcome", {}).get("name")
            if elapsed <= 3 and outcome in {"Blocked", "Post", "Saved", "Saved To Post"}:
                return "rebound_candidate"
            break
        if (kind == "Dribble" and event.get("player") == shot.get("player")
                and event.get("dribble", {}).get("outcome", {}).get("name") == "Complete"):
            return "same_shooter_dribble_candidate"
    if shot["play_pattern"]["name"] in {"From Free Kick", "From Corner", "From Throw In"}:
        return "other_set_piece_phase"
    return "unclassified"


def audit(root, export):
    manifest = json.loads((export / "split_manifest.json").read_text())
    report = {}
    seen = set()
    for split, ids in manifest["partitions"].items():
        counts = Counter()
        with (export / f"{split}.csv").open() as source:
            records = list(csv.DictReader(source))
        rows = {r["shot_id"]: r for r in records}
        assert len(rows) == len(records)
        actual = set()
        assert seen.isdisjoint(rows)
        seen.update(rows)
        for match in ids:
            events = json.loads((root / "events" / f"{match}.json").read_text())
            indexed = {e["id"]: e for e in events}
            for i, event in enumerate(events):
                if event_type(event) != "Shot":
                    continue
                shot = event["shot"]
                if event["period"] == 5:
                    counts["excluded_shootout"] += 1
                    continue
                if shot["type"]["name"] == "Penalty":
                    counts["excluded_penalty"] += 1
                    continue
                shot_id = event["id"]
                assert shot_id not in actual
                actual.add(shot_id)
                row = rows[shot_id]
                assert int(row["match_id"]) == match
                assert int(row["goal"]) == (shot["outcome"]["name"] == "Goal")
                x, y, angle, provider = map(float, (row["x"], row["y"], row["angle"], row["statsbomb_xg"]))
                assert all(map(math.isfinite, (x, y, angle, provider)))
                assert 0 <= angle <= 180 and 0 <= provider <= 1
                counts["outside_pitch"] += not (0 <= x <= 120 and 0 <= y <= 80)
                for field in ("goalpost_cone_defenders", "goalkeeper_depth"):
                    counts[f"missing_{field}"] += not row[field]
                link = shot.get("key_pass_id")
                assert (link or "") == row["key_pass_id"]
                if link:
                    p = indexed[link]
                    assert event_type(p) == "Pass" and p["index"] < event["index"]
                    assert p["team"] == event["team"] and p["period"] == event["period"]
                    assert timestamp_to_seconds(p["timestamp"]) <= timestamp_to_seconds(event["timestamp"])
                    counts["linked"] += 1
                    counts["missing_linked_timing"] += not row["pass_to_shot_seconds"]
                else:
                    category = no_pass_category(event, events[max(0, i - 30):i])
                    counts[category] += 1
                    counts["unlinked"] += 1
        assert actual == set(rows)
        report[split] = dict(counts, shots=len(actual), matches=len(ids))
    return report


def check_saved_predictions(export, run):
    """Recompute the two proper scores directly from shot-aligned CSVs."""
    with (run / "metrics.csv").open() as source:
        recorded = {(r["split"], r["model"]): r for r in csv.DictReader(source)}
    with (run / "subgroups.csv").open() as source:
        subgroups = {(r["split"], r["model"], r["subgroup"]): r for r in csv.DictReader(source)}
    checked = 0
    checked_subgroups = 0
    for split in ("internal_test", "external_test"):
        with (export / f"{split}.csv").open() as source:
            shots = list(csv.DictReader(source))
        with (run / f"predictions_{split}.csv").open() as source:
            predictions = list(csv.DictReader(source))
        keys = ("shot_id", "match_id", "goal", "statsbomb_xg")
        assert [tuple(r[k] for k in keys[:3]) for r in shots] == [
            tuple(r[k] for k in keys[:3]) for r in predictions
        ]
        goals = [int(row["goal"]) for row in shots]
        assert all(math.isclose(float(a["statsbomb_xg"]), float(b["statsbomb_xg"]), abs_tol=1e-14)
                   for a, b in zip(shots, predictions))
        for column in (predictions[0].keys() - set(keys)) | {"statsbomb_xg"}:
            values = [float(row[column]) for row in predictions]
            assert all(math.isfinite(p) and 0 <= p <= 1 for p in values)
            key = "statsbomb" if column == "statsbomb_xg" else column
            metric = recorded[split, key]
            assert int(metric["shots"]) == len(shots) and int(metric["goals"]) == sum(goals)
            brier = math.fsum((y - p) ** 2 for y, p in zip(goals, values)) / len(shots)
            eps = math.ulp(1.0)
            clipped = [min(1 - eps, max(eps, p)) for p in values]
            log_loss = -math.fsum(math.log(p) if y else math.log1p(-p)
                                  for y, p in zip(goals, clipped)) / len(shots)
            # CSV parsing and double-precision recomputation can differ from
            # scores originally computed on float32 XGBoost probabilities.
            assert math.isclose(brier, float(metric["brier"]), rel_tol=0, abs_tol=1e-8)
            assert math.isclose(log_loss, float(metric["log_loss"]), rel_tol=0, abs_tol=1e-8)
            checked += 1
            for group, field, label in (
                ("cross", "pass_cross", "True"), ("header", "body_part", "Head"),
                ("cutback", "pass_cutback", "True"),
            ):
                indices = [i for i, row in enumerate(shots) if row[field] == label]
                subgroup = subgroups[split, key, group]
                n = len(indices)
                scored = sum(goals[i] for i in indices)
                assert int(subgroup["shots"]) == n and int(subgroup["goals"]) == scored
                assert math.isclose(float(subgroup["goal_rate"]), scored / n, abs_tol=1e-12)
                assert math.isclose(
                    float(subgroup["mean_xg"]), math.fsum(values[i] for i in indices) / n,
                    rel_tol=0, abs_tol=2e-8,
                )
                checked_subgroups += 1
    return checked, checked_subgroups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--saved-run", type=Path)
    args = parser.parse_args()
    output = {"partitions": audit(args.data_root, args.export_dir)}
    if args.saved_run is not None:
        aggregate, subgroups = check_saved_predictions(args.export_dir, args.saved_run)
        output["verified_model_partition_scores"] = aggregate
        output["verified_subgroup_rows"] = subgroups
    print(json.dumps(output, indent=2))
