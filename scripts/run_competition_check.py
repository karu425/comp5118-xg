"""Repeat the passing comparison with one full 2015/16 league held out."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from subprocess import check_output

import pandas as pd
from sklearn.metrics import log_loss

from scripts.run_experiment import SEED, paired_intervals, tune
from xg_project.calibration import calibrate_model
from xg_project.dataset import CORE_FEATURES, GOALPOST_FEATURES, PASSING_FEATURES
from xg_project.dataset import extract_dataset, load_match_ids
from xg_project.splits import split_match_ids


LEAGUES = {"Premier League": 2, "La Liga": 11, "Serie A": 12}
SEASON = 27   # 2015/16 in all three leagues


def run(data_root):
    leagues = {}
    divisions = {}
    with redirect_stdout(io.StringIO()):
        for name, competition in LEAGUES.items():
            ids = load_match_ids(data_root, competition, SEASON)
            frame = pd.DataFrame(extract_dataset(data_root, ids))
            train, extra_train, calibration = split_match_ids(ids, SEED)
            divisions[name] = {"train": train + extra_train, "calibration": calibration}
            leagues[name] = frame
    assert pd.concat(leagues.values())["shot_id"].is_unique
    base = CORE_FEATURES + GOALPOST_FEATURES
    results = []
    for holdout, test in leagues.items():
        train, cal = [
            pd.concat([frame[frame["match_id"].astype(int).isin(divisions[name][split])]
                       for name, frame in leagues.items() if name != holdout], ignore_index=True)
            for split in ("train", "calibration")
        ]
        assert set(train["match_id"]).isdisjoint(set(cal["match_id"]) | set(test["match_id"]))
        assert set(cal["match_id"]).isdisjoint(test["match_id"])
        result = {
            "held_out": holdout, "matches": test["match_id"].nunique(),
            "training_shots": len(train), "calibration_shots": len(cal),
            "shots": len(test), "goals": int(test["goal"].sum()),
        }
        predictions = []
        for passing, features in [(False, base), (True, base + PASSING_FEATURES)]:
            model, cv = tune("logistic", passing, True, train, features, GOALPOST_FEATURES)
            model = calibrate_model(model, cal[features], cal["goal"])
            p = model.predict_proba(test[features])[:, 1]
            predictions.append(p)
            key = "with_passing" if passing else "without_passing"
            result[key] = {"log_loss": log_loss(test["goal"], p), **cv}
        result["statsbomb_log_loss"] = log_loss(test["goal"], test["statsbomb_xg"])
        result["paired_intervals"] = list(paired_intervals(test, *predictions))
        results.append(result)
    return {
        "source_git_revision": check_output(
            ["git", "-C", str(data_root), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "seed": SEED, "season_id": SEASON, "competitions": LEAGUES,
        "spatial_features": GOALPOST_FEATURES, "partitions_by_league": divisions,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.data_root), indent=2))
